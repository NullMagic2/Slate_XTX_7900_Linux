// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_state
 * Purpose: the DRM states that carry DC objects (the commit's DC state, each CRTC's
 * stream), the CRTC functions, and the bridge to Rust's validation arena (DP08).
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_crtc.c (dm_crtc_duplicate_state, dm_crtc_destroy_state,
 * dm_enable_vblank, amdgpu_dm_crtc_funcs) and amdgpu_dm.c (dm_atomic_state handling),
 * Linux 7.4-rc6.
 * Architecture: every DC reference a DRM state keeps is taken here and dropped when
 * the state is freed. Objects a check creates are also handed to the arena, which
 * Rust owns and empties when the check ends, so no failure path leaks one.
 */

#include <linux/slab.h>

#include <drm/drm_atomic.h>
#include <drm/drm_atomic_helper.h>
#include <drm/drm_vblank.h>

#include "dm.h"
#include "inc/core_types.h"
#include "inc/hw/timing_generator.h"

struct drm_atomic_state *slate_dm_atomic_state_alloc(struct drm_device *drm)
{
    struct slate_dm_atomic_state *state = kzalloc(sizeof(*state), GFP_KERNEL);

    if (!state || drm_atomic_state_init(drm, &state->base) < 0) {
        kfree(state);
        return NULL;
    }

    return &state->base;
}

/* Clearing drops the validated context too: a retried commit validates again. */
void slate_dm_atomic_state_clear(struct drm_atomic_state *base)
{
    struct slate_dm_atomic_state *state = to_slate_atomic_state(base);

    if (state->context)
        dc_state_release(state->context);

    state->context = NULL;
    drm_atomic_state_default_clear(base);
}

void slate_dm_atomic_state_free(struct drm_atomic_state *base)
{
    struct slate_dm_atomic_state *state = to_slate_atomic_state(base);

    if (state->context)
        dc_state_release(state->context);

    drm_atomic_state_default_release(base);
    kfree(state);
}

#ifdef SLATE_XTX_HAVE_ATOMIC_CREATE_STATE
/* 7.4 replaced the reset hook with a side-effect-free constructor. */
static struct drm_crtc_state *slate_dm_crtc_create_state(struct drm_crtc *crtc)
{
    struct slate_dm_crtc_state *state = kzalloc(sizeof(*state), GFP_KERNEL);

    if (!state)
        return ERR_PTR(-ENOMEM);

    __drm_atomic_helper_crtc_state_init(&state->base, crtc);
    return &state->base;
}
#else
static void slate_dm_crtc_reset(struct drm_crtc *crtc)
{
    struct slate_dm_crtc_state *state;

    if (crtc->state)
        crtc->funcs->atomic_destroy_state(crtc, crtc->state);

    crtc->state = NULL;
    state = kzalloc(sizeof(*state), GFP_KERNEL);

    if (state)
        __drm_atomic_helper_crtc_reset(crtc, &state->base);
}
#endif

static struct drm_crtc_state *slate_dm_crtc_duplicate_state(struct drm_crtc *crtc)
{
    struct slate_dm_crtc_state *old = to_slate_crtc_state(crtc->state);
    struct slate_dm_crtc_state *state = kzalloc(sizeof(*state), GFP_KERNEL);

    if (!state)
        return NULL;

    __drm_atomic_helper_crtc_duplicate_state(crtc, &state->base);
    state->stream = old->stream;
    state->freesync_config = old->freesync_config;
    state->vrr_supported = old->vrr_supported;
    state->cm_has_degamma = old->cm_has_degamma;
    state->cm_is_degamma_srgb = old->cm_is_degamma_srgb;

    if (state->stream)
        dc_stream_retain(state->stream);

    return &state->base;
}

static void slate_dm_crtc_destroy_state(struct drm_crtc *crtc, struct drm_crtc_state *base)
{
    struct slate_dm_crtc_state *state = to_slate_crtc_state(base);

    if (state->stream)
        dc_stream_release(state->stream);

    __drm_atomic_helper_crtc_destroy_state(base);
    kfree(state);
}

static void slate_dm_crtc_destroy(struct drm_crtc *crtc)
{
    slate_dm_set_irq_stream(to_slate_crtc(crtc), NULL);
    drm_crtc_cleanup(crtc);
    kfree(to_slate_crtc(crtc));
}

/* dm_enable_vblank: VBLANK drives the DRM counter, PFLIP sends flip events and
 * VUPDATE latches VRR changes; all three follow vblank's use count. */
static int slate_dm_crtc_set_vblank(struct drm_crtc *base, bool enable)
{
    struct slate_dm_crtc *crtc = to_slate_crtc(base);
    struct slate_dm *dm = crtc->dm;
    int otg = READ_ONCE(crtc->otg_inst);

    if (!dm->dc || dm->lost || otg < 0 || otg >= SLATE_DM_MAX_CRTCS)
        return enable ? -ENODEV : 0;

    slate_dm_irq_set(dm, DC_IRQ_SOURCE_VBLANK1 + otg, enable);
    slate_dm_irq_set(dm, DC_IRQ_SOURCE_PFLIP1 + otg, enable);
    slate_dm_irq_set(dm, DC_IRQ_SOURCE_VUPDATE1 + otg, enable);

    return 0;
}

static int slate_dm_crtc_enable_vblank(struct drm_crtc *crtc)
{
    return slate_dm_crtc_set_vblank(crtc, true);
}

static void slate_dm_crtc_disable_vblank(struct drm_crtc *crtc)
{
    slate_dm_crtc_set_vblank(crtc, false);
}

/* Atomic state is swapped before commit_tail. Keep the hardware stream alive
 * independently through the final drm_crtc_vblank_off sample, as amdgpu_dm
 * does with dm_irq_params.stream. Never release DC objects under a spinlock. */
void slate_dm_set_irq_stream(struct slate_dm_crtc *crtc, struct dc_stream_state *stream)
{
    struct dc_stream_state *old;
    struct timing_generator *tg = NULL;
    unsigned long flags;

    if (stream) {
        struct resource_pool *pool = crtc->dm->dc->res_pool;
        unsigned int i;

        /* The timing generator lives until DC teardown. Cache it under
         * dc_lock so timer/IRQ reads never walk a changing dc->current_state.
         * Fused-off pipes can make the pool index differ from the OTG ID. */
        for (i = 0; i < pool->timing_generator_count; i++) {
            if (pool->timing_generators[i]->inst == crtc->otg_inst) {
                tg = pool->timing_generators[i];
                break;
            }
        }
        dc_stream_retain(stream);
    }

    spin_lock_irqsave(&crtc->stream_lock, flags);
    old = crtc->irq_stream;
    crtc->irq_stream = stream;
    crtc->irq_tg = tg;
    spin_unlock_irqrestore(&crtc->stream_lock, flags);

    if (old)
        dc_stream_release(old);
}

static u32 slate_dm_crtc_get_vblank_counter(struct drm_crtc *base)
{
    struct slate_dm_crtc *crtc = to_slate_crtc(base);
    struct timing_generator *tg;
    unsigned long flags;
    u32 count = 0;

    spin_lock_irqsave(&crtc->stream_lock, flags);
    tg = crtc->irq_tg;
    if (tg) {
        u32 start, end, x, y;
        int tries = 3;

        /* Like amdgpu_get_vblank_counter_kms, count from blank start.
         * DCN increments at VSYNC (line zero), a few lines later. Retry
         * a sample crossing VSYNC, bounded because IRQs are disabled. */
        dc_exit_ips_for_hw_access(crtc->dm->dc);
        count = tg->funcs->get_frame_count(tg);
        while (tries--) {
            u32 previous = count;

            tg->funcs->get_scanoutpos(tg, &start, &end, &x, &y);
            count = tg->funcs->get_frame_count(tg);
            if (count == previous) {
                count = slate_xtx_rust_vblank_count(count, y, start, SLATE_DM_FRAME_MASK);
                break;
            }
        }
    }
    spin_unlock_irqrestore(&crtc->stream_lock, flags);

    return count;
}

const struct drm_crtc_funcs slate_dm_crtc_funcs = {
#ifdef SLATE_XTX_HAVE_ATOMIC_CREATE_STATE
    .atomic_create_state = slate_dm_crtc_create_state,
#else
    .reset = slate_dm_crtc_reset,
#endif
    .destroy = slate_dm_crtc_destroy,
    .set_config = drm_atomic_helper_set_config,
    .page_flip = drm_atomic_helper_page_flip,
    .atomic_duplicate_state = slate_dm_crtc_duplicate_state,
    .atomic_destroy_state = slate_dm_crtc_destroy_state,
    .enable_vblank = slate_dm_crtc_enable_vblank,
    .disable_vblank = slate_dm_crtc_disable_vblank,
    .get_vblank_counter = slate_dm_crtc_get_vblank_counter,
    .get_vblank_timestamp = drm_crtc_vblank_helper_get_vblank_timestamp,
};

/* The arena of one atomic check lives in Rust; these keep its use readable here. */
int slate_dm_arena_begin(struct slate_dm *dm)
{
    return slate_xtx_rust_display_arena_begin(dm->setup.cookie);
}

/* Hands one fresh reference to the arena. On failure the reference is already gone
 * (Rust released it) and the check must fail. */
int slate_dm_arena_hold(struct slate_dm *dm, int arena, u32 kind, void *object)
{
    if (!object)
        return -EINVAL;

    return slate_xtx_rust_display_arena_hold(dm->setup.cookie, arena, kind, (u64)(uintptr_t)object);
}

void slate_dm_arena_end(struct slate_dm *dm, int arena)
{
    if (arena >= 0)
        slate_xtx_rust_display_arena_end(dm->setup.cookie, arena);
}

/* The release for one arena or frozen-copy reference, by DC kind. */
void slate_dm_release_dc_object(u32 kind, void *object)
{
    switch (kind) {
    case SLATE_DM_DC_STATE:
        dc_state_release(object);
        break;
    case SLATE_DM_DC_STREAM:
        dc_stream_release(object);
        break;
    case SLATE_DM_DC_PLANE:
        dc_plane_state_release(object);
        break;
    case SLATE_DM_DC_TRANSFER_FUNC:
        dc_transfer_func_release(object);
        break;
    case SLATE_DM_DC_SINK:
        dc_sink_release(object);
        break;
    default:
        WARN_ONCE(1, "slate_xtx_7900: unknown DC object kind %u\n", kind);
        break;
    }
}
