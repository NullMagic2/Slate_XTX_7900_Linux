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

/* amdgpu_dm_irq_resume_early and late in one: every remembered source comes back. */
void slate_dm_irq_resume(struct slate_dm *dm)
{
    int source;

    for (source = DC_IRQ_SOURCE_INVALID + 1; source < DAL_IRQ_SOURCES_NUMBER; source++) {
        if (dm->irq_enabled[source])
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
    if (index < 0 || index >= dm->num_crtcs)
        return NULL;

    return dm->crtcs[index];
}

/* dm_crtc_high_irq: count the vblank and, while VRR is active, let the freesync
 * module stretch the front porch (below-the-range compensation). */
static void slate_dm_vblank(struct slate_dm *dm, struct slate_dm_crtc *crtc)
{
    unsigned long flags;

    drm_crtc_handle_vblank(&crtc->base);

    spin_lock_irqsave(&dm->drm->event_lock, flags);

    if (crtc->irq_stream && dm->freesync &&
        (crtc->vrr_params.state == VRR_STATE_ACTIVE_VARIABLE || crtc->vrr_params.state == VRR_STATE_ACTIVE_FIXED)) {
        mod_freesync_handle_v_update(dm->freesync, crtc->irq_stream, &crtc->vrr_params);
        dc_stream_adjust_vmin_vmax(dm->dc, crtc->irq_stream, &crtc->vrr_params.adjust);
    }

    spin_unlock_irqrestore(&dm->drm->event_lock, flags);
}

/* dm_pflip_high_irq: DC latched the new address; the page flip event goes out. */
static void slate_dm_flip_done(struct slate_dm *dm, struct slate_dm_crtc *crtc)
{
    unsigned long flags;

    spin_lock_irqsave(&dm->drm->event_lock, flags);

    if (crtc->flip_pending) {
        crtc->flip_pending = false;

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
        bool rx = test_and_clear_bit(index, &dm->hpd_rx_pending);
        struct dc_link *link;
        bool detect = hpd;

        if (!hpd && !rx)
            continue;

        /* A short pulse on a link in MST mode usually carries sideband messages; DRM
         * handles them here, outside dc_lock, and DC's handler is not needed. */
        link = rx && !hpd && dm->hw_ready && !dm->lost ? dc_get_link_at_index(dm->dc, index) : NULL;
        if (link && slate_dm_mst_handle_irq(link->priv))
            continue;

        mutex_lock(&dm->dc_lock);

        link = dm->hw_ready && !dm->lost && !dm->frozen ? dc_get_link_at_index(dm->dc, index) : NULL;

        if (link && rx && !hpd) {
            bool link_loss = false;

            detect = dc_link_handle_hpd_rx_irq(link, NULL, &link_loss, false, NULL);

            if (link_loss)
                dc_link_dp_handle_link_loss(link);
        }

        if (link && detect)
            detect = dc_link_detect(link, DETECT_REASON_HPD);

        mutex_unlock(&dm->dc_lock);

        if (link && link->priv) {
            slate_dm_connector_update(link->priv);
            changed = true;
        }
    }

    if (changed && dm->drm) {
        mutex_lock(&dm->dc_lock);
        slate_dm_report_timings(dm);
        mutex_unlock(&dm->dc_lock);
        drm_kms_helper_hotplug_event(dm->drm);
    }
}
