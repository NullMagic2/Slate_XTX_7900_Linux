// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_kms
 * Purpose: the display manager's lifecycle and atomic modesetting: DC and DMUB bring-up,
 * KMS objects, atomic check with the validation arena, commit, S3 suspend and resume,
 * and the freeze and replay around a full reset.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm.c (amdgpu_dm_init, amdgpu_dm_fini, dm_hw_init, dm_suspend,
 * dm_resume, amdgpu_dm_commit_zero_streams, dm_gpureset_commit_state,
 * amdgpu_dm_initialize_drm_device, amdgpu_dm_atomic_check, amdgpu_dm_atomic_commit_tail,
 * amdgpu_dm_commit_planes) and amdgpu_dm_crtc.c, Linux 7.4-rc6, without PSR, Replay,
 * HDCP, writeback and CRC capture; MST and colour management have their own files.
 * Architecture: kms_bridge.c runs the lifecycle steps on dm->wq; DRM calls the atomic
 * hooks. A reset's freeze sets dm->frozen and commits wait on dm->thaw instead of a
 * lock being held across the reset (DP05); the frozen copy is owned by Rust.
 */

#include <linux/delay.h>
#include <linux/slab.h>

#include <drm/drm_atomic.h>
#include <drm/drm_atomic_helper.h>
#include <drm/drm_damage_helper.h>
#include <drm/drm_fourcc.h>
#include <drm/drm_gem.h>
#include <drm/drm_gem_framebuffer_helper.h>
#include <drm/drm_print.h>
#include <drm/drm_probe_helper.h>
#include <drm/drm_vblank.h>

#include <drm/drm_framebuffer.h>
#include <drm/drm_modeset_helper.h>

#include "../uapi/drm/amdgpu_drm.h"
#include "dm.h"
#include "inc/core_types.h"
#include "inc/hw/clk_mgr.h"
#include "inc/hw/timing_generator.h"
#include "dc_dmub_srv.h"
#include "inc/link_enc_cfg.h"
#include "modules/inc/mod_freesync.h"
#include "modules/inc/mod_info_packet.h"

/* amdgpu_device's family and revision constants DC decodes (amd_shared.h). */
#define SLATE_DM_FAMILY_GC_11_0_0 145

/* Colour LUT sizes: 4096-entry degamma and gamma, 256 for legacy gamma. */
#define SLATE_DM_COLOR_LUT 4096
#define SLATE_DM_LEGACY_GAMMA 256

/* Navi 31 reports this many streams; DCN 3.2 has four OTGs. */
#define SLATE_DM_STREAMS 4

extern const struct cgs_ops slate_dm_cgs_ops;

/* One surface update: the address always, everything else on a full update.
 * Transfer functions live in persistent commit scratch (under dc_lock) so DC's
 * update copies never mutate live dc->current_state in place, never self-alias
 * memcpy, and never allocate on 60+ Hz flips or live colour changes. */
struct slate_dm_surface {
    struct dc_surface_update update;
    struct dc_flip_addrs flip;
    struct dc_scaling_info scaling;
    struct dc_plane_info info;
    struct dc_transfer_func in_tf;
};

struct slate_dm_commit_scratch {
    struct slate_dm_surface surfaces[MAX_SURFACES];
    struct dc_surface_update updates[MAX_SURFACES];
    struct dc_stream_update stream_update;
    struct dc_transfer_func out_tf;
    struct colorspace_transform gamut_remap;
};

/* drm_device.dev_private carries the Rust cookie, which also names the manager. */
static struct slate_dm *slate_dm_of(struct drm_device *drm)
{
    return slate_dm_lookup((u64)(uintptr_t)drm->dev_private);
}

/* amdgpu_dm_init's dc_create, with the facts Rust gathered for DCN 3.2. */
static int slate_dm_create_dc(struct slate_dm *dm)
{
    struct dc_init_data init = { 0 };

    init.asic_id.chip_family = SLATE_DM_FAMILY_GC_11_0_0;
    init.asic_id.pci_revision_id = dm->setup.revision;
    init.asic_id.hw_internal_rev = dm->setup.external_rev_id;
    init.asic_id.chip_id = dm->setup.chip_id;
    init.asic_id.atombios_base_address = (void *)dm->bios;
    init.driver = &dm->adev;
    init.cgs_device = &dm->cgs;
    init.dce_environment = DCE_ENV_PRODUCTION_DRV;
    init.num_virtual_links = 1;
    init.flags.gpu_vm_support = false;
    init.flags.enable_mipi_converter_optimization = true;
    init.flags.disable_ips = DMUB_IPS_DISABLE_ALL;
    init.dcn_reg_offsets = dm->setup.dcn_bases;
    init.nbio_reg_offsets = dm->setup.nbio_bases;
    init.clk_reg_offsets = dm->setup.clk_bases;

    dm->dc = dc_create(&init);
    if (!dm->dc)
        return -ENODEV;

    /* As amdgpu_dm_init: stutter stays on, the cable id check is skipped. */
    dm->dc->debug.ignore_cable_id = true;
    dm->dc->debug.fams2_imm_restore_drr = true;

    return 0;
}

/* Decode GFX 11 GB_ADDR_CONFIG after PSP/GFX hw_init (RLC autoload). */
static void slate_dm_apply_gb_addr_config(struct slate_dm *dm, u32 gb_addr_config)
{
    if (!gb_addr_config)
        return;

    dm->setup.tiling.num_pipes = 1u << (gb_addr_config & 0x7u);
    dm->setup.tiling.pipe_interleave = 1u << (8u + ((gb_addr_config >> 3) & 0x7u));
    dm->setup.tiling.max_compress_frags = 1u << ((gb_addr_config >> 6) & 0x3u);
    dm->setup.tiling.num_pkrs = 1u << ((gb_addr_config >> 8) & 0x7u);
    dm->setup.tiling.num_se = 1u << ((gb_addr_config >> 19) & 0x3u);
    dm->setup.tiling.num_rb_per_se = 1u << ((gb_addr_config >> 26) & 0x3u);
}

/* dm_hw_init: DC, then DMUB, then DCN's own init, then hotplug interrupts. Links are
 * detected once connectors exist (slate_dm_kms_init), as amdgpu_dm does. */
int slate_dm_hw_init(struct slate_dm *dm, u32 gb_addr_config)
{
    int error;

    mutex_lock(&dm->dc_lock);
    slate_dm_apply_gb_addr_config(dm, gb_addr_config);

    if (!dm->dc) {
        error = slate_dm_create_dc(dm);
        if (error)
            goto out;
    }

    if (!dm->commit_scratch) {
        dm->commit_scratch = kvzalloc(sizeof(*dm->commit_scratch), GFP_KERNEL);
        if (!dm->commit_scratch) {
            error = -ENOMEM;
            goto out;
        }
    }

    slate_dm_color_init();

    error = slate_dm_dmub_hw_init(dm);
    if (error)
        goto out;

    dc_hardware_init(dm->dc);

    if (!dm->freesync)
        dm->freesync = mod_freesync_create(dm->dc);

    if (dc_is_dmub_outbox_supported(dm->dc))
        dc_enable_dmub_outbox(dm->dc);

    dm->hw_ready = true;
    slate_dm_hpd_init(dm);
    pr_info("slate_xtx_7900: Display Core v%s initialized on DCN 3.2 (GB_ADDR_CONFIG=%#x pipes=%u pkrs=%u interleave=%u)\n",
            DC_VER, gb_addr_config, dm->setup.tiling.num_pipes, dm->setup.tiling.num_pkrs,
            dm->setup.tiling.pipe_interleave);

out:
    mutex_unlock(&dm->dc_lock);
    return error;
}

/* amdgpu_dm_fini: everything that points into DC goes first, then DMUB's DC side,
 * then DC itself. DRM was unregistered and shut down before this runs. */
void slate_dm_hw_fini(struct slate_dm *dm)
{
    int index;

    for (index = 0; index < dm->num_connectors; index++) {
        if (dm->connectors[index])
            cancel_delayed_work_sync(&dm->connectors[index]->hdmi_work);
    }
    cancel_work_sync(&dm->hotplug_work);
    slate_dm_audio_fini(dm);
    /* MST managers talk through DC's AUX engines; they stop while DC is still up. */
    slate_dm_mst_teardown(dm);
    mutex_lock(&dm->dc_lock);

    if (dm->dc && dm->hw_ready)
        slate_dm_irq_suspend(dm);

    dm->hw_ready = false;

    for (index = 0; index < dm->num_crtcs; index++) {
        if (dm->crtcs[index])
            slate_dm_set_irq_stream(dm->crtcs[index], NULL);
    }

    for (index = 0; index < dm->num_connectors; index++) {
        struct slate_dm_connector *connector = dm->connectors[index];

        if (!connector)
            continue;

        slate_dm_ddc_fini(connector);

        if (connector->sink)
            dc_sink_release(connector->sink);

        connector->sink = NULL;
        connector->link = NULL;
        connector->dm = NULL;
    }

    if (dm->freesync)
        mod_freesync_destroy(dm->freesync);

    dm->freesync = NULL;

    if (dm->dc) {
        if (dm->dc->ctx->dmub_srv)
            dc_dmub_srv_destroy(&dm->dc->ctx->dmub_srv);

        dc_destroy(&dm->dc);
    }

    kvfree(dm->commit_scratch);
    dm->commit_scratch = NULL;

    mutex_unlock(&dm->dc_lock);
}

/* A DRM CRTC index is not a hardware timing generator number. DC can
 * choose another OTG when the active set of monitors changes. */
static bool slate_dm_bind_otg(struct slate_dm_crtc *display, struct dc_stream_state *stream,
                              struct dc_state *context)
{
    const struct dc_stream_status *status = dc_stream_get_status(stream);

    if (!status && context)
        status = dc_state_get_stream_status(context, stream);
    if (!status || status->primary_otg_inst < 0 || status->primary_otg_inst >= SLATE_DM_MAX_CRTCS)
        return false;

    WRITE_ONCE(display->otg_inst, status->primary_otg_inst);
    return true;
}

/* After the streams stop there is no longer an interrupt to complete
 * an armed flip. The IRQ handler uses the same event lock, so an IRQ that
 * won the race has already consumed the reference. Caller holds dc_lock. */
static void slate_dm_finish_stopped_flips(struct slate_dm *dm)
{
    int index;

    for (index = 0; dm->drm && index < dm->num_crtcs; index++) {
        if (dm->crtcs[index])
            slate_dm_flip_done(dm, dm->crtcs[index]);
    }
}

/* The DRM disable timer can run even after DC interrupts have stopped.
 * Take its final sample while scanout is live, then hide the OTG from
 * late IRQs. Keep only the stream reference to match it after reset. */
static void slate_dm_stop_vblank(struct slate_dm *dm)
{
    int i;

    for (i = 0; dm->drm && i < dm->num_crtcs; i++) {
        struct slate_dm_crtc *crtc = dm->crtcs[i];
        unsigned long flags;

        if (!crtc || !crtc->irq_stream || crtc->otg_inst < 0)
            continue;
        drm_crtc_vblank_off(&crtc->base);
        WRITE_ONCE(crtc->otg_inst, -1);
        spin_lock_irqsave(&crtc->stream_lock, flags);
        crtc->irq_tg = NULL;
        spin_unlock_irqrestore(&crtc->stream_lock, flags);
    }
}

/* The Rust replay step runs under dc_lock. Return -1 for inactive CRTCs
 * and zero for a missing generator. Use the committed mode, since the
 * next atomic commit may already have swapped crtc->state. */
int slate_xtx_bridge_replay_clock(u64 handle, u32 index)
{
    struct slate_dm *dm = (struct slate_dm *)(uintptr_t)handle;
    struct slate_dm_crtc *crtc = dm->crtcs[index];

    if (!crtc || !crtc->irq_stream)
        return -1;
    if (!slate_dm_bind_otg(crtc, crtc->irq_stream, NULL))
        return 0;
    return crtc->replay_mode.crtc_clock;
}

void slate_xtx_bridge_replay_timing(u64 handle, u32 index)
{
    struct slate_dm *dm = (struct slate_dm *)(uintptr_t)handle;
    struct slate_dm_crtc *crtc = dm->crtcs[index];

    slate_dm_set_irq_stream(crtc, crtc->irq_stream);
    drm_calc_timestamping_constants(&crtc->base, &crtc->replay_mode);
}

void slate_xtx_bridge_replay_enable(u64 handle, u32 index)
{
    struct slate_dm *dm = (struct slate_dm *)(uintptr_t)handle;

    drm_crtc_vblank_on(&dm->crtcs[index]->base);
}

/* amdgpu_dm_commit_zero_streams: every stream off, the planes with them. */
static void slate_dm_commit_zero_streams(struct slate_dm *dm)
{
    struct dc_commit_streams_params params = { 0 };

    params.streams = NULL;
    params.stream_count = 0;
    params.power_source = DC_POWER_SOURCE_AC;

    if (dc_commit_streams(dm->dc, &params) == DC_OK)
        slate_dm_finish_stopped_flips(dm);
    else
        drm_warn(dm->drm, "committing zero streams failed\n");
}

/* dm_suspend before a reset (DP05): copy DC's state, turn every stream off and the
 * interrupts with them. Commits wait on dm->thaw until replay or device loss. */
int slate_dm_freeze(struct slate_dm *dm, u64 *copy)
{
    struct dc_state *state;

    *copy = 0;
    mutex_lock(&dm->dc_lock);
    WRITE_ONCE(dm->frozen, true);

    if (!dm->dc || !dm->hw_ready) {
        mutex_unlock(&dm->dc_lock);
        return 0;
    }

    dc_allow_idle_optimizations(dm->dc, false);
    state = dc_state_create_copy(dm->dc->current_state);
    /* Even without a copy, quiesce the hardware before Mode1. */
    slate_dm_stop_vblank(dm);
    slate_dm_commit_zero_streams(dm);
    slate_dm_irq_suspend(dm);
    mutex_unlock(&dm->dc_lock);

    *copy = (u64)(uintptr_t)state;
    return state ? 0 : -ENOMEM;
}

/* dm_resume after a reset: restart DMUB and DC, commit the frozen streams again with
 * full updates for their planes (dm_gpureset_commit_state), then thaw. The copy stays
 * Rust's; Rust frees it once this returns, whatever the result. */
int slate_dm_replay(struct slate_dm *dm, u64 copy)
{
    struct dc_state *state = (struct dc_state *)(uintptr_t)copy;
    int error = 0;
    int index;

    mutex_lock(&dm->dc_lock);

    if (!dm->dc || dm->lost)
        goto thaw;

    /* The ASIC reset has now stopped even a stream that DC could not
     * disable. No new flips can be armed until thaw. */
    slate_dm_finish_stopped_flips(dm);

    /* Zero-stream commit cleared encoder assignments on the live state only. */
    if (state)
        link_enc_cfg_copy(dm->dc->current_state, state);

    error = slate_dm_dmub_hw_init(dm);
    if (error)
        goto thaw;

    /* dc_resume only resumes links. Like amdgpu_dm, reinitialize DCN and
     * synchronize clocks after the ASIC reset before programming any stream. */
    drm_info(dm->drm, "Mode1 display: restoring D0, streams=%u\n",
             state ? state->stream_count : 0);
    dc_dmub_srv_set_power_state(dm->dc->ctx->dmub_srv, DC_ACPI_CM_POWER_STATE_D0);
    dc_set_power_state(dm->dc, DC_ACPI_CM_POWER_STATE_D0);
    dc_resume(dm->dc);
    if (dc_is_dmub_outbox_supported(dm->dc))
        dc_enable_dmub_outbox(dm->dc);
    drm_info(dm->drm, "Mode1 display: DCN ready, restoring streams\n");

    if (state && state->stream_count) {
        struct dc_commit_streams_params params = { 0 };

        for (index = 0; index < state->stream_count; index++) {
            int plane;

            state->streams[index]->mode_changed = true;

            for (plane = 0; plane < state->stream_status[index].plane_count; plane++)
                dc_pipe_update_bits_set_full(&state->stream_status[index].plane_states[plane]->update_bits);
        }

        params.streams = state->streams;
        params.stream_count = state->stream_count;
        params.power_source = DC_POWER_SOURCE_AC;

        dc_exit_ips_for_hw_access(dm->dc);
        if (dc_commit_streams(dm->dc, &params) != DC_OK)
            error = -EIO;

        for (index = 0; !error && index < state->stream_count; index++) {
            struct dc_surface_update updates[MAX_SURFACES] = { 0 };
            struct dc_stream_status *status = &state->stream_status[index];
            struct dc_stream_update stream_update = { .stream = state->streams[index] };
            int plane;

            for (plane = 0; plane < status->plane_count && plane < MAX_SURFACES; plane++) {
                updates[plane].surface = status->plane_states[plane];
                updates[plane].surface->force_full_update = true;
            }

            if (status->plane_count > MAX_SURFACES ||
                !dc_update_planes_and_stream(dm->dc, updates, status->plane_count,
                                             state->streams[index], &stream_update))
                error = -EIO;
        }
    }

    if (!error && dm->drm)
        error = slate_xtx_rust_restart_vblank((u64)(uintptr_t)dm, dm->num_crtcs);
    if (!error) {
        slate_dm_irq_resume(dm, false);
        slate_dm_irq_resume(dm, true);
    }
thaw:
    drm_info(dm->drm, "Mode1 display: replay status=%d\n", error);
    WRITE_ONCE(dm->frozen, false);
    mutex_unlock(&dm->dc_lock);
    wake_up_all(&dm->thaw);

    if (dm->drm && !error)
        drm_kms_helper_hotplug_event(dm->drm);

    return error;
}

/* RC14: the device is lost. Nothing touches DCN again, so whatever it scans out stays
 * up; waiting commits wake and complete without programming anything. */
void slate_dm_hold_static(struct slate_dm *dm)
{
    mutex_lock(&dm->dc_lock);
    dm->lost = true;
    WRITE_ONCE(dm->frozen, false);
    mutex_unlock(&dm->dc_lock);
    wake_up_all(&dm->thaw);
}

/* dm_suspend for S3 (DP06): save the atomic state (which turns every CRTC off), then
 * interrupts off and DC to D3. The saved state is handed to Rust. */
int slate_dm_suspend(struct slate_dm *dm, u64 *saved)
{
    struct drm_atomic_state *state = NULL;
    int index;

    *saved = 0;

    if (dm->drm) {
        state = drm_atomic_helper_suspend(dm->drm);
        if (IS_ERR(state))
            return PTR_ERR(state);

        slate_dm_cec_suspend(dm, true);
        slate_dm_mst_suspend(dm);
    }

    /* The disable commit can queue a memory clock update. Drain it before
     * powering down. Hotplug and suspend share the ordered display queue. */
    cancel_delayed_work_sync(&dm->power_work);
    for (index = 0; index < dm->num_connectors; index++) {
        if (dm->connectors[index])
            cancel_delayed_work(&dm->connectors[index]->hdmi_work);
    }
    mutex_lock(&dm->dc_lock);

    if (dm->dc && dm->hw_ready) {
        slate_dm_irq_suspend(dm);
        WRITE_ONCE(dm->hw_ready, false);
        dc_set_power_state(dm->dc, DC_ACPI_CM_POWER_STATE_D3);
        dc_dmub_srv_set_power_state(dm->dc->ctx->dmub_srv, DC_ACPI_CM_POWER_STATE_D3);
    }

    mutex_unlock(&dm->dc_lock);

    *saved = (u64)(uintptr_t)state;
    return 0;
}

/* dm_destroy_cached_state: keep DRM framebuffer and mode references, but
 * recreate the DC objects against the newly detected sinks and hardware. */
static void slate_dm_prepare_resume(struct drm_atomic_state *state)
{
    struct drm_crtc_state *base;
    struct drm_plane_state *plane_base;
    struct drm_crtc *crtc;
    struct drm_plane *plane;
    int index;

    for_each_new_crtc_in_state(state, crtc, base, index) {
        struct slate_dm_crtc_state *saved = to_slate_crtc_state(base);

        base->active_changed = true;
        base->color_mgmt_changed = true;
        memset(&saved->freesync_config, 0, sizeof(saved->freesync_config));
        saved->vrr_supported = false;
        if (saved->stream) {
            dc_stream_release(saved->stream);
            saved->stream = NULL;
        }
    }

    for_each_new_plane_in_state(state, plane, plane_base, index) {
        struct slate_dm_plane_state *saved = to_slate_plane_state(plane_base);

        if (saved->dc_state) {
            dc_plane_state_release(saved->dc_state);
            saved->dc_state = NULL;
        }
    }
}

/* dm_resume for S3: DMUB and DC up again, every link re-detected (a monitor may have
 * changed while asleep), then the saved state committed back. */
int slate_dm_resume(struct slate_dm *dm, u64 saved)
{
    struct drm_atomic_state *state = (struct drm_atomic_state *)(uintptr_t)saved;
    int error;
    int index;

    mutex_lock(&dm->dc_lock);
    error = slate_dm_dmub_hw_init(dm);

    if (!error) {
        if (dc_is_dmub_outbox_supported(dm->dc))
            dc_enable_dmub_outbox(dm->dc);
        dc_dmub_srv_set_power_state(dm->dc->ctx->dmub_srv, DC_ACPI_CM_POWER_STATE_D0);
        dc_set_power_state(dm->dc, DC_ACPI_CM_POWER_STATE_D0);
        dc_resume(dm->dc);
        WRITE_ONCE(dm->hw_ready, true);
        slate_dm_irq_resume(dm, false);
    }
    mutex_unlock(&dm->dc_lock);

    if (error)
        return error;

    if (dm->drm) {
        slate_dm_cec_suspend(dm, false);
        slate_dm_mst_resume(dm);
    }

    for (index = 0; dm->drm && index < dm->num_connectors; index++) {
        struct slate_dm_connector *connector = dm->connectors[index];
        bool detected;

        if (!connector || !connector->link)
            continue;
        mutex_lock(&dm->dc_lock);
        dc_exit_ips_for_hw_access(dm->dc);
        detected = dc_link_detect(connector->link, DETECT_REASON_RESUMEFROMS3S4);
        mutex_unlock(&dm->dc_lock);
        if (!detected && connector->base.connector_type == DRM_MODE_CONNECTOR_HDMIA) {
            /* As on hotplug, don't publish a partially read EDID. */
            drm_warn(dm->drm, "%s: HDMI not ready at resume, reprobing\n", connector->base.name);
            set_bit(connector->link->link_index, &dm->hpd_pending);
            queue_work(dm->wq, &dm->hotplug_work);
            continue;
        }
        slate_dm_connector_update(connector);
    }

    /* drm_atomic_helper_resume puts the state; Rust's owner keeps its own reference. */
    if (dm->drm && state) {
        slate_dm_prepare_resume(state);
        drm_atomic_state_get(state);
        error = drm_atomic_helper_resume(dm->drm, state);
    }

    mutex_lock(&dm->dc_lock);
    slate_dm_irq_resume(dm, true);
    if (dm->drm)
        slate_dm_report_timings(dm);
    mutex_unlock(&dm->dc_lock);

    if (dm->drm)
        drm_kms_helper_hotplug_event(dm->drm);
    return error;
}

/* The primary plane must be on while its CRTC is active (amdgpu_dm_crtc_helper_atomic_check). */
static int slate_dm_crtc_check_state(struct drm_crtc *crtc, struct drm_crtc_state *state)
{
    if (state->active && !(state->plane_mask & drm_plane_mask(crtc->primary)))
        return -EINVAL;

    return slate_dm_color_verify(state);
}

#ifdef SLATE_XTX_HAVE_CRTC_HELPER_ATOMIC_STATE
static int slate_dm_crtc_atomic_check(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
    return slate_dm_crtc_check_state(crtc, drm_atomic_get_new_crtc_state(state, crtc));
}
#else
static int slate_dm_crtc_atomic_check(struct drm_crtc *crtc, struct drm_crtc_state *state)
{
    return slate_dm_crtc_check_state(crtc, state);
}
#endif

/* dm_crtc_get_scanoutpos and amdgpu_display_get_crtc_scanoutpos: negative lines count
 * down to the end of vblank, as DRM's timestamping expects. */
static bool slate_dm_crtc_scanout_position(struct drm_crtc *crtc, bool in_vblank_irq, int *vpos, int *hpos,
                                           ktime_t *stime, ktime_t *etime, const struct drm_display_mode *mode)
{
    struct slate_dm_crtc *display = to_slate_crtc(crtc);
    u32 v_blank_start, v_blank_end, h_position, v_position;
    unsigned long flags;
    struct timing_generator *tg;

    spin_lock_irqsave(&display->stream_lock, flags);
    tg = display->irq_tg;
    if (!tg) {
        spin_unlock_irqrestore(&display->stream_lock, flags);
        return false;
    }
    dc_exit_ips_for_hw_access(display->dm->dc);
    if (stime)
        *stime = ktime_get();
    tg->funcs->get_scanoutpos(tg, &v_blank_start, &v_blank_end, &h_position, &v_position);
    if (etime)
        *etime = ktime_get();
    spin_unlock_irqrestore(&display->stream_lock, flags);

    *vpos = slate_xtx_rust_scanout_line(v_position, v_blank_start, v_blank_end, mode->crtc_vtotal);
    *hpos = h_position;

    return true;
}

static const struct drm_crtc_helper_funcs slate_dm_crtc_helper_funcs = {
    .atomic_check = slate_dm_crtc_atomic_check,
    .get_scanout_position = slate_dm_crtc_scanout_position,
};

/* amdgpu_dm_get_freesync_config_for_crtc through Rust's rule (src/display/vrr.rs). */
static void slate_dm_vrr_config(struct slate_dm_crtc_state *state, struct slate_dm_connector *connector)
{
    struct slate_display_vrr_config config = { 0 };
    int mode_hz = drm_mode_vrefresh(&state->base.mode);
    u64 fixed_uhz = 0;

    memset(&state->freesync_config, 0, sizeof(state->freesync_config));
    state->vrr_supported = false;

    if (!connector || !connector->freesync_capable) {
        state->freesync_config.state = VRR_STATE_UNSUPPORTED;
        return;
    }

    /* A FreeSync video mode below the base rate asks for that rate, fixed. */
    if (slate_dm_is_freesync_video_mode(connector, &state->base.mode) &&
        !drm_mode_equal(&state->base.mode, &connector->fs_base))
        fixed_uhz = slate_xtx_rust_display_fixed_uhz(state->base.mode.clock, state->base.mode.htotal,
                                                     state->base.mode.vtotal);

    slate_xtx_rust_display_vrr(connector->min_vfreq, connector->max_vfreq, mode_hz, state->base.vrr_enabled,
                               fixed_uhz, &config);

    state->vrr_supported = config.supported;
    state->freesync_config.state = config.state;
    state->freesync_config.min_refresh_in_uhz = config.min_uhz;
    state->freesync_config.max_refresh_in_uhz = config.max_uhz;
    state->freesync_config.fixed_refresh_in_uhz = config.fixed_uhz;
    state->freesync_config.btr = config.btr;
    state->freesync_config.vsif_supported = config.vsif;

    if (state->stream) {
        state->stream->allow_freesync = config.supported;
        state->stream->ignore_msa_timing_param = config.supported;
    }
}

static struct slate_dm_connector *slate_dm_crtc_connector(struct drm_atomic_state *state, struct drm_crtc *crtc,
                                                          struct drm_connector_state **connector_state)
{
    struct drm_connector_state *new_state;
    struct drm_connector *connector;
    int index;

    for_each_new_connector_in_state(state, connector, new_state, index) {
        if (new_state->crtc == crtc) {
            *connector_state = new_state;
            return to_slate_connector(connector);
        }
    }

    return NULL;
}

/* A plane needs DC's global validation when anything but its address changes. */
static bool slate_dm_plane_changed(const struct drm_plane_state *old, const struct drm_plane_state *new)
{
    if (!old->fb != !new->fb || old->crtc != new->crtc || old->visible != new->visible)
        return true;

    if (!new->fb)
        return false;

    return old->fb->format != new->fb->format || old->fb->modifier != new->fb->modifier ||
           old->fb->width != new->fb->width || old->fb->height != new->fb->height ||
           old->fb->pitches[0] != new->fb->pitches[0] || old->fb->pitches[1] != new->fb->pitches[1] ||
           old->src_x != new->src_x || old->src_y != new->src_y ||
           old->src_w != new->src_w || old->src_h != new->src_h || old->crtc_x != new->crtc_x ||
           old->crtc_y != new->crtc_y || old->crtc_w != new->crtc_w || old->crtc_h != new->crtc_h ||
           old->alpha != new->alpha || old->pixel_blend_mode != new->pixel_blend_mode ||
           old->normalized_zpos != new->normalized_zpos;
}

/* Every CRTC and its planes join a commit that DC must validate as a whole. */
static int slate_dm_add_all(struct drm_device *drm, struct drm_atomic_state *state)
{
    struct drm_crtc *crtc;

    drm_for_each_crtc(crtc, drm) {
        struct drm_crtc_state *crtc_state = drm_atomic_get_crtc_state(state, crtc);
        int error;

        if (IS_ERR(crtc_state))
            return PTR_ERR(crtc_state);

        error = drm_atomic_add_affected_planes(state, crtc);
        if (error)
            return error;
    }

    return 0;
}

/* New streams for CRTCs needing a modeset; each fresh stream goes to the arena. */
static int slate_dm_check_streams(struct slate_dm *dm, struct drm_atomic_state *state, int arena)
{
    struct drm_crtc_state *old_base, *new_base;
    struct drm_crtc *crtc;
    int index;

    for_each_oldnew_crtc_in_state(state, crtc, old_base, new_base, index) {
        struct slate_dm_crtc_state *new_state = to_slate_crtc_state(new_base);
        struct drm_connector_state *connector_state = NULL;
        struct slate_dm_connector *connector = slate_dm_crtc_connector(state, crtc, &connector_state);
        struct dc_stream_state *stream;
        int error;

        /* amdgpu_dm_is_timing_unchanged_for_freesync: switching between FreeSync video
         * modes only moves the front porch, so the stream stays and VRR fixes the rate. */
        if (new_state->stream && connector && new_base->enable && new_base->active && old_base->active &&
            !new_base->active_changed && !new_base->connectors_changed &&
            slate_dm_is_freesync_video_mode(connector, &new_base->mode) &&
            slate_dm_is_freesync_video_mode(connector, &old_base->mode))
            new_base->mode_changed = false;

        if (drm_atomic_crtc_needs_modeset(new_base)) {
            if (new_state->stream)
                dc_stream_release(new_state->stream);

            new_state->stream = NULL;

            /* DPMS off leaves the mode enabled. Like modereset_required()
             * in amdgpu_dm, remove the stream until ACTIVE returns. */
            if (new_base->enable && new_base->active) {
                if (!connector)
                    return -EINVAL;

                stream = slate_dm_create_stream(connector, &new_base->mode, connector_state);
                if (!stream)
                    return -EINVAL;

                error = slate_dm_arena_hold(dm, arena, SLATE_DM_DC_STREAM, stream);
                if (error)
                    return error;

                if (dc_validate_stream(dm->dc, stream) != DC_OK)
                    return -EINVAL;

                dc_stream_retain(stream);
                new_state->stream = stream;

                /* A new stream is not shared yet: its colour is set here. */
                error = slate_dm_color_update_crtc(new_state);
                if (error)
                    return error;
            }
        } else if (new_base->color_mgmt_changed) {
            /* Update cm_has_degamma / cm_is_degamma_srgb without mutating shared stream. */
            slate_dm_color_classify_crtc(new_state);
        }

        if (new_state->stream)
            slate_dm_vrr_config(new_state, connector);
    }

    return 0;
}

/* New DC planes for primary planes whose attributes changed; flips keep theirs. */
static int slate_dm_check_planes(struct slate_dm *dm, struct drm_atomic_state *state, int arena, bool *changed)
{
    struct drm_plane_state *old_base, *new_base;
    struct drm_plane *plane;
    int index;

    for_each_oldnew_plane_in_state(state, plane, old_base, new_base, index) {
        struct slate_dm_plane_state *new_state = to_slate_plane_state(new_base);
        struct drm_crtc_state *crtc_state;
        struct dc_plane_state *dc_plane;
        int error;

        if (plane->type == DRM_PLANE_TYPE_CURSOR)
            continue;

        crtc_state = new_base->crtc ? drm_atomic_get_new_crtc_state(state, new_base->crtc) : NULL;

        if (!slate_dm_plane_changed(old_base, new_base) && new_state->dc_state &&
            !(crtc_state && drm_atomic_crtc_needs_modeset(crtc_state)))
            continue;

        *changed = true;

        if (new_state->dc_state)
            dc_plane_state_release(new_state->dc_state);

        new_state->dc_state = NULL;

        if (!new_base->fb || !new_base->visible || !crtc_state || !crtc_state->active)
            continue;

        dc_plane = dc_create_plane_state(dm->dc);
        if (!dc_plane)
            return -ENOMEM;

        error = slate_dm_arena_hold(dm, arena, SLATE_DM_DC_PLANE, dc_plane);
        if (error)
            return error;

        error = slate_dm_fill_plane(dm, new_state, dc_plane, to_slate_crtc_state(crtc_state));
        if (error)
            return error;

        if (dc_validate_plane(dm->dc, dc_plane) != DC_OK)
            return -EINVAL;

        dc_plane_state_retain(dc_plane);
        new_state->dc_state = dc_plane;
    }

    return 0;
}

/* The DC state of the whole commit: every enabled stream with its primary plane. */
static int slate_dm_check_context(struct slate_dm *dm, struct drm_atomic_state *state, int arena)
{
    struct slate_dm_atomic_state *dm_state = to_slate_atomic_state(state);
    struct drm_crtc_state *new_base;
    struct dc_state *context;
    struct drm_plane *plane;
    struct drm_crtc *crtc;
    int error;
    int index;

    context = dc_state_create(dm->dc, NULL);
    if (!context)
        return -ENOMEM;

    error = slate_dm_arena_hold(dm, arena, SLATE_DM_DC_STATE, context);
    if (error)
        return error;

    for_each_new_crtc_in_state(state, crtc, new_base, index) {
        struct slate_dm_crtc_state *crtc_state = to_slate_crtc_state(new_base);
        struct drm_plane_state *plane_state;

        if (!crtc_state->stream)
            continue;

        if (dc_state_add_stream(dm->dc, context, crtc_state->stream) != DC_OK)
            return -EINVAL;

        drm_for_each_plane_mask(plane, state->dev, new_base->plane_mask) {
            if (plane->type == DRM_PLANE_TYPE_CURSOR)
                continue;

            plane_state = drm_atomic_get_new_plane_state(state, plane);
            if (plane_state && to_slate_plane_state(plane_state)->dc_state &&
                !dc_state_add_plane(dm->dc, crtc_state->stream, to_slate_plane_state(plane_state)->dc_state, context))
                return -EINVAL;
        }
    }

    if (dc_validate_global_state(dm->dc, context, DC_VALIDATE_MODE_AND_PROGRAMMING) != DC_OK)
        return -EINVAL;

    dc_state_retain(context);
    dm_state->context = context;
    return 0;
}

/* amdgpu_dm_atomic_check, reduced: DRM's own checks, then streams, planes and DC's
 * global validation. Every DC object it creates is held by the arena, which Rust
 * releases at the end; the states keep their own references (DP08). */
static int slate_dm_atomic_check(struct drm_device *drm, struct drm_atomic_state *state)
{
    struct slate_dm *dm = slate_dm_of(drm);
    struct drm_crtc_state *new_base;
    struct drm_plane_state *old_plane, *new_plane;
    struct drm_plane *plane;
    struct drm_crtc *crtc;
    bool global = false;
    int arena;
    int error;
    int index;

    if (dm->lost)
        return -ENODEV;

    /* A commit from user space comes through a master file: the caller is the compositor. */
    if (current->mm)
        slate_xtx_rust_display_user((u64)(uintptr_t)drm->dev_private);

    error = drm_atomic_helper_check_modeset(drm, state);
    if (error)
        return error;

    error = slate_dm_mst_add_affected(dm, state);
    if (error)
        return error;

    for_each_new_crtc_in_state(state, crtc, new_base, index) {
        if (drm_atomic_crtc_needs_modeset(new_base))
            global = true;
    }

    for_each_oldnew_plane_in_state(state, plane, old_plane, new_plane, index) {
        if (plane->type != DRM_PLANE_TYPE_CURSOR && slate_dm_plane_changed(old_plane, new_plane))
            global = true;
    }

    if (global) {
        error = slate_dm_add_all(drm, state);
        if (error)
            return error;
    }

    error = drm_atomic_helper_check_planes(drm, state);
    if (error)
        return error;

    arena = slate_dm_arena_begin(dm);
    if (arena < 0)
        return arena;

    error = slate_dm_check_streams(dm, state, arena);

    /* MST time slots and DSC shares, then DRM's topology check, before DC's. */
    if (!error)
        error = slate_dm_mst_check(dm, state);

    if (!error)
        error = slate_dm_check_planes(dm, state, arena, &global);

    if (!error && global)
        error = slate_dm_check_context(dm, state, arena);

    slate_dm_arena_end(dm, arena);
    return error;
}

/* prepare_flip_isr: hands the commit's event to the flip interrupt. As in
 * amdgpu_dm_commit_planes this happens before DC programs the flip, because the
 * interrupt can arrive as soon as the new address is written; an event armed afterwards
 * could miss its interrupt and would never be sent. */
static bool slate_dm_arm_flip(struct slate_dm *dm, struct drm_crtc *base, struct drm_crtc_state *state)
{
    struct slate_dm_crtc *crtc = to_slate_crtc(base);
    unsigned long flags;

    if (!state->event || !state->active || dm->lost || drm_atomic_crtc_needs_modeset(state))
        return false;

    if (drm_crtc_vblank_get(base) != 0)
        return false;

    spin_lock_irqsave(&dm->drm->event_lock, flags);

    /* The flip before this one never saw its interrupt: its event goes out now, and
     * its vblank reference serves this flip. */
    if (drm_WARN_ON_ONCE(dm->drm, crtc->flip_pending)) {
        if (crtc->event)
            drm_crtc_send_vblank_event(base, crtc->event);
        drm_crtc_vblank_put(base);
    }

    crtc->event = state->event;
    crtc->flip_pending = true;
    state->event = NULL;
    spin_unlock_irqrestore(&dm->drm->event_lock, flags);

    return true;
}

/* An event no flip interrupt was armed for (a modeset, a disabled CRTC, a commit
 * without surfaces) is sent at once, as at the end of amdgpu_dm_atomic_commit_tail. */
static void slate_dm_send_event(struct slate_dm *dm, struct drm_crtc *base, struct drm_crtc_state *state)
{
    unsigned long flags;

    if (!state->event)
        return;

    spin_lock_irqsave(&dm->drm->event_lock, flags);
    drm_crtc_send_vblank_event(base, state->event);
    state->event = NULL;
    spin_unlock_irqrestore(&dm->drm->event_lock, flags);
}

/* amdgpu_dm_update_stream_irq_parameters: FreeSync parameters for the vblank handler. */
static void slate_dm_update_vrr(struct slate_dm *dm, struct slate_dm_crtc *crtc, struct slate_dm_crtc_state *state)
{
    struct slate_dm_connector *connector = state->stream ? state->stream->dm_stream_context : NULL;
    struct mod_vrr_params params;
    struct dc_info_packet packet = { 0 };
    struct dc_info_packet vtem = { 0 };
    unsigned long flags;

    if (!state->stream || !dm->freesync || !state->stream->timing.h_total || !state->stream->timing.v_total)
        return;

    spin_lock_irqsave(&crtc->stream_lock, flags);
    params = crtc->vrr_params;
    mod_freesync_build_vrr_params(dm->freesync, state->stream, &state->freesync_config, &params);
    mod_freesync_build_vrr_infopacket(dm->freesync, state->stream, &params, PACKET_TYPE_VRR, TRANSFER_FUNC_UNKNOWN,
                                      &packet, false);

    /* A sink with HDMI Forum VRR and no FreeSync gets a VTEM packet instead. */
    if (connector && connector->hdmi_vrr && dc_is_hdmi_signal(state->stream->signal)) {
        mod_build_infopacket_vtem(state->stream, &params, 0, &vtem);
        memset(&packet, 0, sizeof(packet));
    }

    state->stream->vtem_infopacket = vtem;
    crtc->vrr_params = params;
    crtc->freesync_config = state->freesync_config;
    state->stream->vrr_infopacket = packet;
    spin_unlock_irqrestore(&crtc->stream_lock, flags);

    dc_stream_adjust_vmin_vmax(dm->dc, state->stream, &params.adjust);
}

static bool slate_dm_fill_surface(struct slate_dm *dm, struct drm_plane_state *base,
                                  const struct slate_dm_crtc_state *crtc_state, struct slate_dm_surface *surface,
                                  bool full)
{
    struct slate_dm_plane_state *plane_state = to_slate_plane_state(base);
    struct dc_plane_state *plane = plane_state->dc_state;

    /* The address is only known once prepare_fb pinned the framebuffer. */
    if (!plane || !base->fb || !base->crtc)
        return false;

    memset(&surface->update, 0, sizeof(surface->update));
    memset(&surface->flip, 0, sizeof(surface->flip));
    slate_dm_fill_plane_addr(base->fb, plane_state->address, &surface->flip.address);
    surface->flip.flip_immediate = crtc_state->base.async_flip;
    surface->flip.flip_timestamp_in_us = ktime_to_us(ktime_get());
    surface->update.surface = plane;
    surface->update.flip_addr = &surface->flip;

    if (full) {
        if (slate_dm_fill_plane_info(dm, plane_state, crtc_state, &surface->info, &surface->scaling, &surface->in_tf))
            return false;

        surface->update.plane_info = &surface->info;
        surface->update.scaling_info = &surface->scaling;
        surface->update.in_transfer_func = &surface->in_tf;
    }

    return true;
}

/* amdgpu_dm_commit_planes for one CRTC: every plane on it (primary and overlays, MPO),
 * in z order, through dc_update_planes_and_stream, with the commit's event armed for
 * the flip interrupt first. After the state swap plane->state is the new state of
 * every plane, in the commit or not. Caller holds dm->dc_lock. */
static bool slate_dm_commit_planes(struct slate_dm *dm, struct drm_crtc *crtc, struct slate_dm_crtc_state *crtc_state,
                                   bool full)
{
    struct slate_dm_commit_scratch *scratch = dm->commit_scratch;
    struct dc_stream_update *stream_update = NULL;
    struct drm_plane *plane;
    bool owned = false;
    bool armed, applied = false;
    int count = 0;
    int index;

    if (!crtc_state->stream)
        return false;

    if (!scratch) {
        scratch = kvzalloc(sizeof(*scratch), GFP_KERNEL);
        if (!scratch)
            return false;
        owned = true;
    }

    if (full && crtc_state->base.color_mgmt_changed) {
        if (slate_dm_color_build_crtc(crtc_state, &scratch->out_tf, &scratch->gamut_remap))
            goto out;

        memset(&scratch->stream_update, 0, sizeof(scratch->stream_update));
        scratch->stream_update.stream = crtc_state->stream;
        scratch->stream_update.out_transfer_func = &scratch->out_tf;
        scratch->stream_update.gamut_remap = &scratch->gamut_remap;
        stream_update = &scratch->stream_update;
    }

    drm_for_each_plane_mask(plane, crtc->dev, crtc_state->base.plane_mask) {
        if (plane->type == DRM_PLANE_TYPE_CURSOR || !plane->state->visible)
            continue;

        if (count == MAX_SURFACES || !slate_dm_fill_surface(dm, plane->state, crtc_state, &scratch->surfaces[count], full))
            goto out;
        count++;
    }

    if (!count || !crtc->primary->state->visible)
        goto out;

    for (index = 0; index < count; index++)
        scratch->updates[index] = scratch->surfaces[index].update;

    if (dm->dc->optimized_required)
        dc_post_update_surfaces_to_stream(dm->dc);

    armed = slate_dm_arm_flip(dm, crtc, &crtc_state->base);
    applied = dc_update_planes_and_stream(dm->dc, scratch->updates, count, crtc_state->stream, stream_update);
    if (!applied && armed)
        slate_dm_flip_done(dm, to_slate_crtc(crtc));

out:
    if (owned)
        kvfree(scratch);
    return applied;
}

static bool slate_dm_crtc_has_plane_update(struct drm_atomic_state *state, struct drm_crtc *crtc)
{
    struct drm_plane_state *old_plane, *new_plane;
    struct drm_plane *plane;
    int index;

    for_each_oldnew_plane_in_state(state, plane, old_plane, new_plane, index) {
        if (plane->type != DRM_PLANE_TYPE_CURSOR && (new_plane->crtc == crtc || old_plane->crtc == crtc))
            return true;
    }

    return false;
}

/* Match amdgpu_dm_commit_planes' in-vblank flip guard so a second sync flip
 * cannot double-latch in the same vblank as the previous flip completion. */
static void slate_dm_wait_out_of_vblank(struct drm_crtc *crtc, const struct drm_crtc_state *new_base)
{
    struct slate_dm_crtc *display = to_slate_crtc(crtc);
    int vpos, hpos, tries;

    for (tries = 0; tries < 5; tries++) {
        if (!slate_dm_crtc_scanout_position(crtc, false, &vpos, &hpos, NULL, NULL, &new_base->adjusted_mode))
            return;
        if (vpos >= 0 && vpos < new_base->adjusted_mode.crtc_vdisplay)
            return;
        if (drm_crtc_vblank_count(crtc) != READ_ONCE(display->last_flip_vblank))
            return;
        usleep_range(1000, 1100);
    }
}

static bool slate_dm_cache_timing(struct slate_dm *dm, struct drm_crtc *crtc,
                                  struct drm_crtc_state *new_base);

/* A reset can begin between the wait and mutex acquisition. Test frozen
 * under the same lock that serializes freeze, stream programming and replay. */
static void slate_dm_lock_commit(struct slate_dm *dm)
{
    for (;;) {
        mutex_lock(&dm->dc_lock);
        if (!dm->frozen)
            return;
        mutex_unlock(&dm->dc_lock);
        wait_event(dm->thaw, !READ_ONCE(dm->frozen));
    }
}

/* amdgpu_dm_atomic_commit_tail, reduced: wait out a reset, commit the validated
 * streams, program planes with their flip events armed, cursors, send the remaining
 * events, then the helpers' bookkeeping. */
static void slate_dm_commit_tail(struct drm_atomic_state *state)
{
    struct drm_device *drm = state->dev;
    struct slate_dm *dm = slate_dm_of(drm);
    struct slate_dm_atomic_state *dm_state = to_slate_atomic_state(state);
    struct drm_crtc_state *old_base, *new_base;
    struct drm_plane_state *old_plane, *new_plane;
    struct drm_plane *plane;
    struct drm_crtc *crtc;
    unsigned long failed = 0;
    int index;
    bool committed = true;
    bool modeset_needed = false;

    /* As amdgpu_dm_atomic_commit_tail: the vblank code times each CRTC from the mode set here. */
    drm_atomic_helper_update_legacy_modeset_state(drm, state);

    slate_dm_mst_wait_for_dependencies(state);

    if (!dm_state->context) {
        for_each_oldnew_crtc_in_state(state, crtc, old_base, new_base, index) {
            if (new_base->active && !drm_atomic_crtc_needs_modeset(new_base) && !new_base->async_flip &&
                new_base->event && slate_dm_crtc_has_plane_update(state, crtc))
                slate_dm_wait_out_of_vblank(crtc, new_base);
        }
    }

    slate_dm_lock_commit(dm);

    for_each_oldnew_crtc_in_state(state, crtc, old_base, new_base, index) {
        if (drm_atomic_crtc_needs_modeset(new_base) || old_base->active != new_base->active)
            modeset_needed = true;
        if (old_base->active && (!new_base->active || drm_atomic_crtc_needs_modeset(new_base))) {
            drm_crtc_vblank_off(crtc);
            WRITE_ONCE(to_slate_crtc(crtc)->otg_inst, -1);
            slate_dm_set_irq_stream(to_slate_crtc(crtc), NULL);
        }
    }

    /* Finish sampling the outgoing mode before switching timing constants. */
    drm_atomic_helper_calc_timestamping_constants(state);

    if (!dm->lost && dm->hw_ready) {
        if (dm_state->context && modeset_needed) {
            struct dc_commit_streams_params params = { 0 };

            params.streams = dm_state->context->streams;
            params.stream_count = dm_state->context->stream_count;
            params.power_source = DC_POWER_SOURCE_AC;

            for_each_oldnew_crtc_in_state(state, crtc, old_base, new_base, index) {
                if (old_base->active != new_base->active)
                    drm_info(drm, "display CRTC %u active %d -> %d, streams=%u\n",
                             crtc->base.id, old_base->active, new_base->active, params.stream_count);
            }
            committed = dc_commit_streams(dm->dc, &params) == DC_OK;
            if (!committed)
                drm_err(drm, "DC refused the commit's streams\n");
        }

        for_each_oldnew_crtc_in_state(state, crtc, old_base, new_base, index) {
            struct slate_dm_crtc_state *crtc_state = to_slate_crtc_state(new_base);
            struct dc_stream_state *stream = crtc_state->stream;
            struct slate_dm_crtc *display = to_slate_crtc(crtc);
            bool modeset = drm_atomic_crtc_needs_modeset(new_base);
            bool plane_commit;

            if (!committed || !new_base->active || !stream)
                continue;

            if (modeset && !slate_dm_bind_otg(display, stream, dm_state->context)) {
                drm_err(drm, "CRTC %u: no timing generator after modeset\n", crtc->base.id);
                failed |= BIT(index);
                continue;
            }

            /* Skip primary/overlay programming on cursor-only commits so moving the
             * cursor never writes primary surface registers or arms spurious PFLIP IRQs. */
            plane_commit = modeset || dm_state->context || new_base->color_mgmt_changed ||
                           slate_dm_crtc_has_plane_update(state, crtc);
            if (plane_commit &&
                !slate_dm_commit_planes(dm, crtc, crtc_state, dm_state->context || new_base->color_mgmt_changed)) {
                dev_err_ratelimited(drm->dev, "CRTC %u: framebuffer update failed\n", crtc->base.id);
                failed |= BIT(index);
                continue;
            }
            if (modeset && dc_is_hdmi_signal(stream->signal))
                drm_info(drm, "HDMI CRTC %u OTG %d: pixel=%u kHz PHY=%d kHz bpc=%u encoding=%u SCDC=%d, planes applied\n",
                         crtc->base.id, display->otg_inst, stream->timing.pix_clk_100hz / 10, stream->phy_pix_clk,
                         slate_dm_bpc(stream->timing.display_color_depth), stream->timing.pixel_encoding,
                         stream->sink->edid_caps.scdc_present);
            if (modeset || new_base->vrr_enabled != old_base->vrr_enabled ||
                memcmp(&display->freesync_config, &crtc_state->freesync_config, sizeof(display->freesync_config)) != 0)
                slate_dm_update_vrr(dm, display, crtc_state);
        }

        if (committed) {
            bool timings_changed = dm_state->context != NULL;

            for_each_new_crtc_in_state(state, crtc, new_base, index)
                timings_changed |= slate_dm_cache_timing(dm, crtc, new_base);
            if (timings_changed)
                slate_dm_report_timings(dm);
        }
    }

    for_each_oldnew_crtc_in_state(state, crtc, old_base, new_base, index) {
        if (new_base->active && (!old_base->active || drm_atomic_crtc_needs_modeset(new_base))) {
            if (committed && !(failed & BIT(index)) && !dm->lost && dm->hw_ready)
                slate_dm_set_irq_stream(to_slate_crtc(crtc), to_slate_crtc_state(new_base)->stream);
            drm_crtc_vblank_on(crtc);
        }
    }

    for_each_oldnew_plane_in_state(state, plane, old_plane, new_plane, index) {
        if (plane->type == DRM_PLANE_TYPE_CURSOR && !dm->lost && dm->hw_ready && committed)
            slate_dm_cursor_update(dm, plane, old_plane);
    }
    mutex_unlock(&dm->dc_lock);

    for_each_new_crtc_in_state(state, crtc, new_base, index)
        slate_dm_send_event(dm, crtc, new_base);

    slate_dm_commit_audio(dm, state);
    drm_atomic_helper_commit_hw_done(state);
    drm_atomic_helper_wait_for_flip_done(drm, state);

    /* Lower DCN clocks and re-enable UCLK/FCLK P-state switching immediately after the
     * flip completes (amdgpu_dm_atomic_commit_tail), rather than leaving clocks raised
     * until a subsequent non-cursor flip if the desktop goes idle. */
    if (!dm->lost && dm->hw_ready && dm->dc && READ_ONCE(dm->dc->optimized_required)) {
        mutex_lock(&dm->dc_lock);
        if (!dm->lost && dm->hw_ready && dm->dc && dm->dc->optimized_required)
            dc_post_update_surfaces_to_stream(dm->dc);
        if (modeset_needed && dm->dc->clk_mgr) {
            const struct dc_clocks *clks = &dm->dc->clk_mgr->clks;

            drm_info(drm, "DCN clocks post-commit: pstate=%d fclk_pstate=%d dramclk=%d kHz dcfclk=%d kHz dispclk=%d kHz\n",
                     clks->p_state_change_support, clks->fclk_p_state_change_support,
                     clks->dramclk_khz, clks->dcfclk_khz, clks->dispclk_khz);
        }
        mutex_unlock(&dm->dc_lock);
    }

    drm_atomic_helper_cleanup_planes(drm, state);
}

static const struct drm_framebuffer_funcs slate_dm_fb_funcs = {
    .destroy = drm_gem_fb_destroy,
    .create_handle = drm_gem_fb_create_handle,
    .dirty = drm_atomic_helper_dirtyfb,
};

#ifdef SLATE_XTX_HAVE_GET_FORMAT_INFO_MOD
static const struct drm_format_info *slate_dm_get_format_info(u32 pixel_format, u64 modifier)
{
    return slate_dm_format_info(pixel_format, modifier);
}
#else
static const struct drm_format_info *slate_dm_get_format_info(const struct drm_mode_fb_cmd2 *cmd)
{
    return slate_dm_format_info(cmd->pixel_format, cmd->modifier[0]);
}
#endif

/* amdgpu_display_framebuffer_init for GFX 11 DCC: drm_gem_fb_create rejects
 * auxiliary DCC planes because meta_pitch is in pixels and offsets[1..] sit near
 * the end of the BO, so validate plane 0 normally and verify DCC planes against
 * the shared BO directly. */
static struct drm_framebuffer *slate_dm_dcc_fb_create(struct drm_device *drm, struct drm_file *file,
                                                      const struct drm_format_info *info,
                                                      const struct drm_mode_fb_cmd2 *cmd)
{
    struct drm_gem_object *objs[3] = { NULL, NULL, NULL };
    struct drm_framebuffer *fb;
    u64 min_pitch, min_size;
    int i, error;

    if (!info)
        info = slate_dm_format_info(cmd->pixel_format, cmd->modifier[0]);
    if (!info || info->num_planes < 2 || info->num_planes > 3 || !info->cpp[0] || !cmd->width || !cmd->height)
        return ERR_PTR(-EINVAL);

    for (i = 0; i < info->num_planes; i++) {
        objs[i] = drm_gem_object_lookup(file, cmd->handles[i]);
        if (!objs[i]) {
            error = -ENOENT;
            goto err_objs;
        }
        if (i > 0 && objs[i] != objs[0]) {
            error = -EINVAL;
            goto err_objs;
        }
    }

    min_pitch = (u64)cmd->width * info->cpp[0];
    if (cmd->pitches[0] < min_pitch) {
        error = -EINVAL;
        goto err_objs;
    }
    min_size = (u64)(cmd->height - 1) * cmd->pitches[0];
    if (min_size > U64_MAX - min_pitch || min_size + min_pitch > U64_MAX - cmd->offsets[0] ||
        objs[0]->size < min_size + min_pitch + cmd->offsets[0]) {
        error = -EINVAL;
        goto err_objs;
    }

    for (i = 1; i < info->num_planes; i++) {
        if (!cmd->pitches[i] || cmd->offsets[i] >= objs[i]->size || (cmd->offsets[i] & 0xffu)) {
            error = -EINVAL;
            goto err_objs;
        }
    }

    fb = kzalloc(sizeof(*fb), GFP_KERNEL);
    if (!fb) {
        error = -ENOMEM;
        goto err_objs;
    }

    for (i = 0; i < info->num_planes; i++)
        fb->obj[i] = objs[i];

#ifdef SLATE_XTX_HAVE_FILL_FB_STRUCT_INFO
    drm_helper_mode_fill_fb_struct(drm, fb, info, cmd);
#else
    drm_helper_mode_fill_fb_struct(drm, fb, cmd);
#endif
    error = drm_framebuffer_init(drm, fb, &slate_dm_fb_funcs);
    if (error) {
        kfree(fb);
        goto err_objs;
    }

    return fb;

err_objs:
    for (i = 0; i < 3; i++)
        if (objs[i])
            drm_gem_object_put(objs[i]);
    return ERR_PTR(error);
}

/* Resolve implicit tiling before DRM registers the framebuffer, and handle
 * multi-plane GFX 11 DCC framebuffers (both explicit-modifier and legacy). */
static struct drm_framebuffer *slate_dm_fb_create(struct drm_device *drm, struct drm_file *file,
#ifdef SLATE_XTX_HAVE_FB_CREATE_INFO
                                                  const struct drm_format_info *info,
#endif
                                                  const struct drm_mode_fb_cmd2 *cmd)
{
    const struct drm_format_info *fb_info =
#ifdef SLATE_XTX_HAVE_FB_CREATE_INFO
        info;
#else
        NULL;
#endif
    struct drm_mode_fb_cmd2 layout;
    struct drm_gem_object *object = NULL;
    struct drm_framebuffer *fb;
    u64 tiling, secondary_dcc_offset = 0;
    int error;

    if (!(cmd->flags & DRM_MODE_FB_MODIFIERS)) {
        struct slate_dm *dm = slate_dm_of(drm);
        u64 dcc_offset = 0;
        bool has_dcc, retile = false;

        if (!dm)
            return ERR_PTR(-ENODEV);
        object = drm_gem_object_lookup(file, cmd->handles[0]);
        if (!object)
            return ERR_PTR(-ENOENT);
        error = slate_xtx_scanout_tiling(object, &tiling, &secondary_dcc_offset);
        if (error) {
            drm_gem_object_put(object);
            return ERR_PTR(error);
        }

        layout = *cmd;
        has_dcc = AMDGPU_TILING_GET(tiling, DCC_OFFSET_256B) != 0;
        if (has_dcc) {
            dcc_offset = (AMDGPU_TILING_GET(tiling, DCC_OFFSET_256B) << 8) + layout.offsets[0];
            retile = secondary_dcc_offset != 0 && secondary_dcc_offset != dcc_offset &&
                     secondary_dcc_offset <= U32_MAX - 1;
        }
        layout.modifier[0] = slate_dm_legacy_modifier(dm, tiling, retile);
        if (layout.modifier[0] == DRM_FORMAT_MOD_INVALID) {
            drm_gem_object_put(object);
            return ERR_PTR(-EINVAL);
        }
        if (IS_AMD_FMT_MOD(layout.modifier[0]) && AMD_FMT_MOD_GET(DCC, layout.modifier[0])) {
            u32 dcc_pitch_max = AMDGPU_TILING_GET(tiling, DCC_PITCH_MAX);
            const struct drm_format_info *dcc_info = slate_dm_format_info(layout.pixel_format, layout.modifier[0]);

            if (!dcc_info || !dcc_pitch_max || dcc_offset > U32_MAX) {
                drm_gem_object_put(object);
                return ERR_PTR(-EINVAL);
            }
            layout.handles[1] = layout.handles[0];
            layout.offsets[1] = (u32)dcc_offset;
            layout.pitches[1] = dcc_pitch_max + 1;
            layout.modifier[1] = layout.modifier[0];
            if (retile) {
                u32 pipe_xor_bits = AMD_FMT_MOD_GET(PIPE_XOR_BITS, layout.modifier[0]);
                u32 pkrs = AMD_FMT_MOD_GET(PACKERS, layout.modifier[0]);
                u32 extra = (pkrs == pipe_xor_bits && pipe_xor_bits > 1) ? 1u : 0u;
                u32 log2_block = max_t(u32, 20u, 16u + pipe_xor_bits + extra);
                u32 pitch_align = 1u << ((log2_block + 1u - ilog2(dcc_info->cpp[0])) >> 1);

                layout.handles[2] = layout.handles[0];
                layout.offsets[2] = (u32)secondary_dcc_offset;
                layout.pitches[2] = ALIGN(layout.width, pitch_align);
                layout.modifier[2] = layout.modifier[0];
            }
            fb_info = dcc_info;
        }
        layout.flags |= DRM_MODE_FB_MODIFIERS;
        cmd = &layout;
    }

    if (IS_AMD_FMT_MOD(cmd->modifier[0]) && AMD_FMT_MOD_GET(DCC, cmd->modifier[0])) {
        fb = slate_dm_dcc_fb_create(drm, file, fb_info, cmd);
    } else {
#ifdef SLATE_XTX_HAVE_FB_CREATE_INFO
        fb = drm_gem_fb_create(drm, file, fb_info, cmd);
#else
        fb = drm_gem_fb_create(drm, file, cmd);
#endif
    }
    if (object) {
        /* A concurrent close and handle reuse must not mix two BOs' layouts. */
        if (!IS_ERR(fb) && drm_gem_fb_get_obj(fb, 0) != object) {
            drm_framebuffer_put(fb);
            fb = ERR_PTR(-ENOENT);
        }
        drm_gem_object_put(object);
    }
    return fb;
}

static const struct drm_mode_config_funcs slate_dm_mode_funcs = {
    .fb_create = slate_dm_fb_create,
    .get_format_info = slate_dm_get_format_info,
    .atomic_check = slate_dm_atomic_check,
    .atomic_commit = drm_atomic_helper_commit,
    .atomic_state_alloc = slate_dm_atomic_state_alloc,
    .atomic_state_clear = slate_dm_atomic_state_clear,
    .atomic_state_free = slate_dm_atomic_state_free,
};

static const struct drm_mode_config_helper_funcs slate_dm_mode_helpers = {
    .atomic_commit_tail = slate_dm_commit_tail,
    .atomic_commit_setup = slate_dm_mst_setup_commit,
};

/* One CRTC with its primary and cursor planes (amdgpu_dm_crtc_init). */
static int slate_dm_crtc_init(struct slate_dm *dm, int index)
{
    struct drm_plane *primary, *cursor;
    struct slate_dm_crtc *crtc;
    int error;

    primary = slate_dm_plane_create(dm, DRM_PLANE_TYPE_PRIMARY, BIT(index));
    if (IS_ERR(primary))
        return PTR_ERR(primary);

    cursor = slate_dm_plane_create(dm, DRM_PLANE_TYPE_CURSOR, BIT(index));
    if (IS_ERR(cursor))
        return PTR_ERR(cursor);

    crtc = kzalloc(sizeof(*crtc), GFP_KERNEL);
    if (!crtc)
        return -ENOMEM;

    crtc->dm = dm;
    crtc->otg_inst = -1;
    spin_lock_init(&crtc->stream_lock);

    error = drm_crtc_init_with_planes(dm->drm, &crtc->base, primary, cursor, &slate_dm_crtc_funcs, NULL);
    if (error) {
        kfree(crtc);
        return error;
    }

    drm_crtc_helper_add(&crtc->base, &slate_dm_crtc_helper_funcs);
    drm_mode_crtc_set_gamma_size(&crtc->base, SLATE_DM_LEGACY_GAMMA);
    drm_crtc_enable_color_mgmt(&crtc->base, SLATE_DM_COLOR_LUT, true, SLATE_DM_COLOR_LUT);
    dm->crtcs[index] = crtc;

    return 0;
}

/* amdgpu_dm_initialize_drm_device: CRTCs, planes, connectors, the mode config, vblank;
 * then every physical link is detected on the display thread. */
int slate_dm_kms_init(struct slate_dm *dm, struct drm_device *drm)
{
    int index;
    int error;

    dm->drm = drm;
    dm->adev.ddev = drm;
    slate_dm_color_init();
    dm->num_crtcs = min_t(int, dm->dc->caps.max_streams, SLATE_DM_MAX_CRTCS);
    dm->num_crtcs = min_t(int, dm->num_crtcs, SLATE_DM_STREAMS);

    drm->mode_config.funcs = &slate_dm_mode_funcs;
    drm->mode_config.helper_private = &slate_dm_mode_helpers;
    drm->mode_config.cursor_width = SLATE_DM_CURSOR_SIZE;
    drm->mode_config.cursor_height = SLATE_DM_CURSOR_SIZE;
#ifdef SLATE_XTX_HAVE_ALLOW_FB_MODIFIERS
    drm->mode_config.allow_fb_modifiers = true;
#endif

    for (index = 0; index < dm->num_crtcs; index++) {
        error = slate_dm_crtc_init(dm, index);
        if (error)
            return error;
    }

    /* The DPMST encoders streams behind a hub use, one per CRTC. */
    error = slate_dm_mst_encoders_init(dm);
    if (error)
        return error;

    /* Overlay planes for MPO, as many as DCN 3.2 blends under a primary (max_slave_planes),
     * usable on any CRTC; zpos orders them and DC validates each combination. */
    drm->mode_config.normalize_zpos = true;

    for (index = 0; index < min_t(int, dm->dc->caps.max_slave_planes, SLATE_DM_MAX_OVERLAYS); index++) {
        struct drm_plane *overlay = slate_dm_plane_create(dm, DRM_PLANE_TYPE_OVERLAY, GENMASK(dm->num_crtcs - 1, 0));

        if (IS_ERR(overlay))
            return PTR_ERR(overlay);
    }

    for (index = 0; index < dm->dc->link_count && dm->num_connectors < SLATE_DM_MAX_LINKS; index++) {
        struct dc_link *link = dc_get_link_at_index(dm->dc, index);

        if (!link || link->ep_type != DISPLAY_ENDPOINT_PHY || link->connector_signal == SIGNAL_TYPE_VIRTUAL)
            continue;

        error = slate_dm_connector_init(dm, link, dm->num_connectors);
        if (error)
            return error;

        dm->num_connectors++;
    }

    /* DCN 3.2 OTG_STATUS_FRAME_COUNT is a wrapping 24-bit counter. */
    drm->max_vblank_count = SLATE_DM_FRAME_MASK;
    error = drm_vblank_init(drm, dm->num_crtcs);
    if (error)
        return error;

    drm_mode_config_reset(drm);
    return 0;
}

/* Boot detection of every connector's link (amdgpu_dm_initialize_drm_device's loop). */
void slate_dm_detect_boot(struct slate_dm *dm)
{
    int index;

    mutex_lock(&dm->dc_lock);

    for (index = 0; index < dm->num_connectors; index++) {
        struct slate_dm_connector *connector = dm->connectors[index];

        if (connector && connector->link)
            dc_link_detect(connector->link, DETECT_REASON_BOOT);
    }

    mutex_unlock(&dm->dc_lock);
    slate_dm_connector_detect_all(dm);
}

u32 slate_dm_bpc(enum dc_color_depth depth)
{
    switch (depth) {
    case COLOR_DEPTH_666:
        return 6;
    case COLOR_DEPTH_101010:
        return 10;
    case COLOR_DEPTH_121212:
        return 12;
    case COLOR_DEPTH_141414:
        return 14;
    case COLOR_DEPTH_161616:
        return 16;
    default:
        return 8;
    }
}

/* The commit owns new_base until commit_hw_done. Hotplug must never chase
 * crtc->state, which a nonblocking commit can replace and free concurrently. */
static bool slate_dm_cache_timing(struct slate_dm *dm, struct drm_crtc *crtc,
                                  struct drm_crtc_state *new_base)
{
    struct slate_dm_crtc_state *state = to_slate_crtc_state(new_base);
    struct slate_display_output_timing *output = &dm->timings[drm_crtc_index(crtc)];
    struct slate_display_output_timing next = { 0 };
    struct dc_stream_state *stream = state->stream;
    struct slate_dm_connector *connector;
    bool changed;

    if (new_base->active && stream) {
        drm_mode_copy(&to_slate_crtc(crtc)->replay_mode, &new_base->adjusted_mode);
        connector = stream->dm_stream_context;
        next.active = 1;
        next.h_active = stream->timing.h_addressable;
        next.v_active = stream->timing.v_addressable;
        next.h_total = stream->timing.h_total;
        next.v_total = stream->timing.v_total;
        next.pixel_clock_khz = stream->timing.pix_clk_100hz / 10;
        next.bpc = slate_dm_bpc(stream->timing.display_color_depth);
        next.vrr_state = state->freesync_config.state;
        next.vrr_min_hz = connector ? connector->min_vfreq : 0;
        next.vrr_max_hz = connector ? connector->max_vfreq : 0;
    }

    changed = memcmp(output, &next, sizeof(*output)) != 0;
    *output = next;
    return changed;
}

void slate_dm_report_timings(struct slate_dm *dm)
{
    struct slate_display_output_timing outputs[SLATE_XTX_DISPLAY_MAX_OUTPUTS] = { 0 };
    u32 connected = 0;
    int count = 0;
    int index;

    lockdep_assert_held(&dm->dc_lock);
    for (index = 0; index < dm->num_crtcs && count < SLATE_XTX_DISPLAY_MAX_OUTPUTS; index++) {
        if (dm->timings[index].active)
            outputs[count++] = dm->timings[index];
    }

    for (index = 0; index < dm->num_connectors; index++) {
        if (dm->connectors[index] && dm->connectors[index]->sink)
            connected++;
    }

    slate_xtx_rust_display_timings(dm->setup.cookie, outputs, count, connected);
    schedule_delayed_work(&dm->power_work, 0);
}
