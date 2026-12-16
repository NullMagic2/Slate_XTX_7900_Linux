// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_irq
 * Purpose: display interrupts (DP03 and the vblank and flip events of DP02): DC's
 * sources on and off, each vector Rust routes from IH, and the hotplug work.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_irq.c (amdgpu_dm_irq_handler, amdgpu_dm_irq_suspend and
 * resume, amdgpu_dm_hpd_init) and amdgpu_dm.c (dm_crtc_high_irq, dm_pflip_high_irq,
 * handle_hpd_irq, handle_hpd_rx_irq), Linux 7.4-rc6.
 * Architecture: src/display/irq.rs queues DCE vectors while IH drains; after the
 * device lock is dropped the kernel layer calls slate_xtx_bridge_display_irq for
 * each, which lands in slate_dm_irq. DC decodes and acknowledges the source; link
 * detection runs on the display thread, never in the interrupt path.
 */

#include <drm/drm_drv.h>
#include <drm/drm_print.h>
#include <drm/drm_probe_helper.h>
#include <drm/drm_vblank.h>

#include "dm.h"

/* Turns one DC interrupt source on or off and remembers it for suspend and resume. */
bool slate_dm_irq_set(struct slate_dm *dm, enum dc_irq_source source, bool enable)
{
    unsigned long flags;
    bool result;

    if (!dm->dc || source <= DC_IRQ_SOURCE_INVALID || source >= DAL_IRQ_SOURCES_NUMBER)
        return false;

    spin_lock_irqsave(&dm->irq_lock, flags);
    dm->irq_enabled[source] = enable;
    spin_unlock_irqrestore(&dm->irq_lock, flags);

    result = dc_interrupt_set(dm->dc, source, enable);
    return result;
}

/* amdgpu_dm_irq_suspend: sources go quiet in hardware but stay remembered. */
void slate_dm_irq_suspend(struct slate_dm *dm)
{
    int source;

    for (source = DC_IRQ_SOURCE_INVALID + 1; source < DAL_IRQ_SOURCES_NUMBER; source++) {
        if (dm->irq_enabled[source])
            dc_interrupt_set(dm->dc, source, false);
    }
}

/* Short pulses are needed for MST before restoring the modes. Long HPD
 * interrupts must wait until the saved connector state has been replayed. */
void slate_dm_irq_resume(struct slate_dm *dm, bool late)
{
    int source;

    for (source = DC_IRQ_SOURCE_INVALID + 1; source < DAL_IRQ_SOURCES_NUMBER; source++) {
        bool hpd = source >= DC_IRQ_SOURCE_HPD1 && source <= DC_IRQ_SOURCE_HPD6;

        if (hpd == late && READ_ONCE(dm->irq_enabled[source]))
            dc_interrupt_set(dm->dc, source, true);
    }
}

/* amdgpu_dm_hpd_init: hotplug and short-pulse interrupts for every connector. */
void slate_dm_hpd_init(struct slate_dm *dm)
{
    int index;

    for (index = 0; index < dm->dc->link_count && index < SLATE_DM_MAX_LINKS; index++) {
        struct dc_link *link = dc_get_link_at_index(dm->dc, index);

        if (!link || link->ep_type != DISPLAY_ENDPOINT_PHY)
            continue;

        if (link->irq_source_hpd != DC_IRQ_SOURCE_INVALID)
            slate_dm_irq_set(dm, link->irq_source_hpd, true);

        if (link->irq_source_hpd_rx != DC_IRQ_SOURCE_INVALID)
            slate_dm_irq_set(dm, link->irq_source_hpd_rx, true);
    }

    slate_dm_irq_set(dm, DC_IRQ_SOURCE_DMCUB_OUTBOX, true);
}

static struct slate_dm_crtc *slate_dm_crtc_at(struct slate_dm *dm, int index)
{
    int i;

    for (i = 0; i < dm->num_crtcs; i++) {
        struct slate_dm_crtc *crtc = dm->crtcs[i];

        if (crtc && READ_ONCE(crtc->otg_inst) == index)
            return crtc;
    }
    return NULL;
}

/* dm_crtc_high_irq: count the vblank and, while VRR is active, let the freesync
 * module stretch the front porch (below-the-range compensation). */
static void slate_dm_vblank(struct slate_dm *dm, struct slate_dm_crtc *crtc)
{
    unsigned long flags;

    drm_crtc_handle_vblank(&crtc->base);

    spin_lock_irqsave(&crtc->stream_lock, flags);

    if (crtc->irq_stream && dm->freesync &&
        (crtc->vrr_params.state == VRR_STATE_ACTIVE_VARIABLE || crtc->vrr_params.state == VRR_STATE_ACTIVE_FIXED)) {
        mod_freesync_handle_v_update(dm->freesync, crtc->irq_stream, &crtc->vrr_params);
        dc_stream_adjust_vmin_vmax(dm->dc, crtc->irq_stream, &crtc->vrr_params.adjust);
    }

    spin_unlock_irqrestore(&crtc->stream_lock, flags);
}

/* Retire the event and its vblank reference exactly once. The flip IRQ,
 * a rejected plane update and reset after scanout stops share this path. */
void slate_dm_flip_done(struct slate_dm *dm, struct slate_dm_crtc *crtc)
{
    unsigned long flags;

    spin_lock_irqsave(&dm->drm->event_lock, flags);

    if (crtc->flip_pending) {
        crtc->flip_pending = false;
        drm_crtc_accurate_vblank_count(&crtc->base);
        WRITE_ONCE(crtc->last_flip_vblank, drm_crtc_vblank_count(&crtc->base));

        if (crtc->event) {
            drm_crtc_send_vblank_event(&crtc->base, crtc->event);
            crtc->event = NULL;
        }

        drm_crtc_vblank_put(&crtc->base);
    }

    spin_unlock_irqrestore(&dm->drm->event_lock, flags);
}

static int slate_dm_link_for_hpd(struct slate_dm *dm, enum dc_irq_source source, bool rx)
{
    int index;

    for (index = 0; index < dm->dc->link_count && index < SLATE_DM_MAX_LINKS; index++) {
        struct dc_link *link = dc_get_link_at_index(dm->dc, index);

        if (link && (rx ? link->irq_source_hpd_rx : link->irq_source_hpd) == source)
            return index;
    }

    return -1;
}

/* amdgpu_dm_irq_handler for one vector: DC maps the IH ids to its source and
 * acknowledges it; frame events are handled here, link events on the thread. */
void slate_dm_irq(struct slate_dm *dm, u32 src_id, u32 context)
{
    enum dc_irq_source source;
    struct slate_dm_crtc *crtc;
    int link;

    if (!dm->dc || !dm->hw_ready || dm->lost)
        return;

    source = dc_interrupt_to_irq_source(dm->dc, src_id, context);
    if (source == DC_IRQ_SOURCE_INVALID)
        return;

    dc_interrupt_ack(dm->dc, source);

    if (source >= DC_IRQ_SOURCE_VBLANK1 && source <= DC_IRQ_SOURCE_VBLANK6) {
        crtc = slate_dm_crtc_at(dm, source - DC_IRQ_SOURCE_VBLANK1);

        if (crtc && dm->drm)
            slate_dm_vblank(dm, crtc);
    } else if (source >= DC_IRQ_SOURCE_PFLIP1 && source <= DC_IRQ_SOURCE_PFLIP6) {
        crtc = slate_dm_crtc_at(dm, source - DC_IRQ_SOURCE_PFLIP1);

        if (crtc && dm->drm)
            slate_dm_flip_done(dm, crtc);
    } else if (source >= DC_IRQ_SOURCE_HPD1 && source <= DC_IRQ_SOURCE_HPD6) {
        link = slate_dm_link_for_hpd(dm, source, false);

        if (link >= 0) {
            set_bit(link, &dm->hpd_pending);
            queue_work(dm->wq, &dm->hotplug_work);
        }
    } else if (source >= DC_IRQ_SOURCE_HPD1RX && source <= DC_IRQ_SOURCE_HPD6RX) {
        link = slate_dm_link_for_hpd(dm, source, true);

        if (link >= 0) {
            set_bit(link, &dm->hpd_rx_pending);
            queue_work(dm->wq, &dm->hotplug_work);
        }
    } else if (source == DC_IRQ_SOURCE_DMCUB_OUTBOX) {
        slate_dm_dmub_outbox(dm);
    }
}

/* Like amdgpu_dm's dm_restore_drm_connector_state. A monitor can return
 * on the same port before the compositor disables the old stream. In that
 * case even an identical mode needs a new stream for the replacement sink.
 * Called with the modeset locks held, outside dc_lock. */
static int slate_dm_restore_hdmi(struct slate_dm_connector *connector,
                                 struct drm_modeset_acquire_ctx *ctx)
{
    struct drm_connector *base = &connector->base;
    struct drm_crtc *crtc = base->state ? base->state->crtc : NULL;
    struct dc_stream_state *stream;
    struct drm_atomic_state *state;
    struct drm_connector_state *conn_state;
    struct drm_crtc_state *crtc_state;
    int error;

    if (!connector->sink || !crtc || !crtc->state || !crtc->state->enable || !crtc->state->active)
        return 0;

    stream = to_slate_crtc_state(crtc->state)->stream;
    /* DC can reuse the sink on identical EDID while invalidating the
     * physical link. In that case the receiver still needs reprogramming. */
    if (!stream || (stream->sink == connector->sink && READ_ONCE(connector->link->link_state_valid)))
        return 0;

    state = drm_atomic_state_alloc(base->dev);
    if (!state)
        return -ENOMEM;

    state->acquire_ctx = ctx;
    conn_state = drm_atomic_get_connector_state(state, base);
    if (IS_ERR(conn_state)) {
        error = PTR_ERR(conn_state);
        goto out;
    }

    crtc_state = drm_atomic_get_crtc_state(state, crtc);
    if (IS_ERR(crtc_state)) {
        error = PTR_ERR(crtc_state);
        goto out;
    }

    /* The normal DRM commit waits for earlier flips and buffer fences.
     * A nonblocking commit can reject this one-shot restore with -EBUSY
     * whenever a compositor flip is in flight. */
    crtc_state->connectors_changed = true;
    dev_info_ratelimited(base->dev->dev, "%s: restoring HDMI stream, pending flip=%d\n",
                         base->name, crtc->state->commit && !completion_done(&crtc->state->commit->flip_done));
    error = drm_atomic_commit(state);
    if (!error) {
        struct slate_dm_crtc *display = to_slate_crtc(crtc);
        unsigned long flags;

        /* commit_tail cannot return a DC programming failure to DRM. Check
         * the stream published to the IRQ handler before reporting success. */
        spin_lock_irqsave(&display->stream_lock, flags);
        if (!display->irq_stream || display->irq_stream != to_slate_crtc_state(crtc->state)->stream ||
            display->irq_stream->sink != connector->sink)
            error = -EIO;
        spin_unlock_irqrestore(&display->stream_lock, flags);
        if (!error)
            dev_info_ratelimited(base->dev->dev, "%s: HDMI stream programmed\n", base->name);
    }
out:
    drm_atomic_state_put(state);
    return error;
}

/* The ordered DC thread runs reset and thaw. A blocking commit on that
 * same thread could wait for its own recovery. Read the current attachment
 * under the modeset locks here, never queue a borrowed state or sink. */
void slate_dm_restore_work(struct work_struct *work)
{
    struct slate_dm_connector *connector = container_of(work, struct slate_dm_connector, restore_work);
    struct slate_dm *dm = connector->dm;
    struct drm_device *drm = connector->base.dev;
    struct drm_modeset_acquire_ctx ctx;
    int error;

    DRM_MODESET_LOCK_ALL_BEGIN(drm, ctx, 0, error);
    if (READ_ONCE(dm->hw_ready) && !READ_ONCE(dm->lost) && !READ_ONCE(dm->frozen) &&
        !delayed_work_pending(&connector->hdmi_work))
        error = slate_dm_restore_hdmi(connector, &ctx);
    DRM_MODESET_LOCK_ALL_END(drm, ctx, error);

    if (error) {
        dev_warn_ratelimited(drm->dev, "%s: HDMI restore failed (%d)\n", connector->base.name, error);
        drm_kms_helper_hotplug_event(drm);
    }
}

/* A powered-up HDMI receiver can toggle HPD several times before it is
 * ready. Keep the last valid connector visible while the signal settles.
 * All work is serialized on dm->wq, without delaying other ports or reset. */
#define SLATE_HDMI_SETTLE_MS 1500

void slate_dm_hdmi_work(struct work_struct *work)
{
    struct slate_dm_connector *connector = container_of(to_delayed_work(work), struct slate_dm_connector, hdmi_work);
    struct slate_dm *dm = connector->dm;

    set_bit(connector->link->link_index, &dm->hdmi_ready);
    queue_work(dm->wq, &dm->hotplug_work);
}

static bool slate_dm_same_monitor(const struct dc_sink *a, const struct dc_sink *b)
{
    return a && b && a->sink_signal == b->sink_signal && a->dc_edid.length &&
           a->dc_edid.length == b->dc_edid.length &&
           !memcmp(a->dc_edid.raw_edid, b->dc_edid.raw_edid, a->dc_edid.length);
}

/* handle_hpd_irq and handle_hpd_rx_irq on the display thread: detect the link
 * again, update its connector and tell userspace. A short pulse only redetects
 * when DC reports the downstream port changed or the link was lost. */
void slate_dm_hotplug_work(struct work_struct *work)
{
    struct slate_dm *dm = container_of(work, struct slate_dm, hotplug_work);
    bool changed = false;
    int index;

    for (index = 0; index < SLATE_DM_MAX_LINKS; index++) {
        bool hpd = test_and_clear_bit(index, &dm->hpd_pending);
        bool settled = test_and_clear_bit(index, &dm->hdmi_ready);
        bool rx = test_and_clear_bit(index, &dm->hpd_rx_pending);
        struct dc_link *link;
        bool detect = hpd || settled;

        if (!detect && !rx)
            continue;

        /* A short pulse on a link in MST mode usually carries sideband messages; DRM
         * handles them here, outside dc_lock, and DC's handler is not needed. */
        link = rx && !detect && dm->hw_ready && !dm->lost ? dc_get_link_at_index(dm->dc, index) : NULL;
        if (link && slate_dm_mst_handle_irq(link->priv))
            continue;

        mutex_lock(&dm->dc_lock);

        link = dm->hw_ready && !dm->lost && !dm->frozen ? dc_get_link_at_index(dm->dc, index) : NULL;

        if (link && rx && !detect) {
            bool link_loss = false;

            detect = dc_link_handle_hpd_rx_irq(link, NULL, &link_loss, false, NULL);

            if (link_loss)
                dc_link_dp_handle_link_loss(link);
        }

        if (link && hpd && link->priv) {
            struct slate_dm_connector *connector = link->priv;

            if (connector->base.connector_type == DRM_MODE_CONNECTOR_HDMIA &&
                (settled || delayed_work_pending(&connector->hdmi_work))) {
                mod_delayed_work(dm->wq, &connector->hdmi_work, msecs_to_jiffies(SLATE_HDMI_SETTLE_MS));
                mutex_unlock(&dm->dc_lock);
                continue;
            }
        }

        if (link && detect) {
            dc_exit_ips_for_hw_access(dm->dc);
            detect = dc_link_detect(link, DETECT_REASON_HPD);
        }

        mutex_unlock(&dm->dc_lock);

        if (link && link->priv) {
            struct slate_dm_connector *connector = link->priv;
            struct drm_connector *base = &connector->base;
            bool hdmi = (hpd || settled) && base->connector_type == DRM_MODE_CONNECTOR_HDMIA;
            bool same = hdmi && settled && slate_dm_same_monitor(connector->sink, link->local_sink);

            if (hdmi && !settled && (!detect || (connector->sink && !link->local_sink))) {
                dev_info_ratelimited(base->dev->dev, "%s: waiting for HDMI signal to settle\n", base->name);
                mod_delayed_work(dm->wq, &connector->hdmi_work, msecs_to_jiffies(SLATE_HDMI_SETTLE_MS));
                continue;
            }

            /* An unresponsive HDMI EDID can leave a partially probed sink.
             * Keep the last good connector state until detection succeeds. */
            if (hdmi && !detect) {
                dev_warn_ratelimited(base->dev->dev, "%s: HDMI detection failed\n", base->name);
                continue;
            }

            slate_dm_connector_update(connector);
            if (hdmi) {
                unsigned long flags;

                dev_info_ratelimited(base->dev->dev, "%s: HDMI hotplug %s\n", base->name,
                                     connector->sink ? "connected" : "disconnected");
                spin_lock_irqsave(&dm->irq_lock, flags);
                if (connector->sink && dm->restore_enabled)
                    queue_work(system_unbound_wq, &connector->restore_work);
                spin_unlock_irqrestore(&dm->irq_lock, flags);
            }
            changed |= !same;
        }
    }

    if (changed && dm->drm) {
        mutex_lock(&dm->dc_lock);
        slate_dm_report_timings(dm);
        mutex_unlock(&dm->dc_lock);
        drm_kms_helper_hotplug_event(dm->drm);
    }
}
