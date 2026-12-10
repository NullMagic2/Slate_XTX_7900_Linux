// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_mst
 * Purpose: DisplayPort MST (DP03, DP02): a topology manager per DP connector, one
 * DRM connector per display behind a hub, sideband message handling, the payload
 * table DC programs, PBN and time slots in atomic check, and DSC over MST.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_mst_types.c (dm_dp_add_mst_connector, dm_dp_mst_get_modes,
 * dm_dp_mst_detect, dm_dp_mst_atomic_check, dm_dp_create_fake_mst_encoders,
 * dm_handle_mst_sideband_msg_ready_event, amdgpu_dm_initialize_dp_connector,
 * validate_dsc_caps_on_connector, needs_dsc_aux_workaround,
 * compute_mst_dsc_configs_for_state), amdgpu_dm_helpers.c (the dm_helpers_dp_mst_*
 * callbacks, fill_dc_mst_payload_table_from_drm, dm_helpers_construct_old_payload),
 * amdgpu_dm_connector.c (dm_encoder_helper_atomic_check) and amdgpu_dm.c
 * (s3_handle_mst, dm_update_mst_vcpi_slots_for_dsc), Linux 7.4-rc6; the 5.15, 6.1
 * and 6.6 payload paths follow those kernels' amdgpu_dm_helpers.c.
 * Architecture: DRM's drm_dp_mst helpers run the topology; their payload API has four
 * shapes across the supported kernels (5.15 VCPI, 6.1 add/remove, 6.6 remove with the
 * old payload, 6.8+ two-part remove), chosen by kernel_api.h probes below. The
 * bandwidth rules (PBN, slots, the DSC fairness plan) are Rust's (src/display/mst.rs);
 * drm_dp_mst_atomic_check stays the final judge. DC calls from here take dc_lock; the
 * lock order is DRM modeset locks, then dc_lock, as everywhere in kernel/dm.
 * Not included: Synaptics hub quirks (FIFO reset, cascaded hubs), DSC debugfs
 * overrides and HDMI FRL behind MST converters.
 */

#include <linux/slab.h>

#include <drm/drm_atomic.h>
#include <drm/drm_atomic_helper.h>
#include <drm/drm_edid.h>
#include <drm/drm_fixed.h>
#include <drm/drm_print.h>
#include <drm/drm_probe_helper.h>

#include "dm.h"
#include "dm_helpers.h"
#include "dc_dsc.h"
#include "inc/core_types.h"

/* amdgpu_dm_mst_types.h. */
#define SLATE_DM_BRANCH_DEVICE_ID_90CC24 0x90CC24
#define SLATE_DM_MST_MAX_PAYLOADS 4
#define SLATE_DM_MST_DPCD_TRANSACTION_BYTES 16
#define SLATE_DM_MST_MSG_LOOPS 30
#define SLATE_DM_MST_ACK_RETRIES 3

/* DP_DSC_ENABLE values (dm_helpers_dp_write_dsc_enable's DSC_DECODING, DSC_PASSTHROUGH). */
#define SLATE_DM_DSC_DECODING 0x01
#define SLATE_DM_DSC_PASSTHROUGH 0x02

/* The four payload APIs, newest first. */
#if defined(SLATE_XTX_HAVE_MST_REMOVE_PAYLOAD_PART2)
#define SLATE_DM_MST_API_SPLIT_REMOVE 1
#elif defined(SLATE_XTX_HAVE_MST_REMOVE_PAYLOAD_OLD_NEW)
#define SLATE_DM_MST_API_OLD_NEW 1
#elif defined(SLATE_XTX_HAVE_MST_ATOMIC_PAYLOAD)
#define SLATE_DM_MST_API_PAYLOAD 1
#else
#define SLATE_DM_MST_API_VCPI 1
#endif

/* The PBN divisor lives in the topology state from 6.1, as fixed 20.12 from 6.9. */
#ifdef SLATE_XTX_HAVE_MST_PBN_DIV_FIXED
#define SLATE_DM_MST_SET_PBN_DIV(state, fixed) ((state)->pbn_div.full = (fixed))
#define SLATE_DM_MST_PBN_PER_SLOT(state) dfixed_trunc((state)->pbn_div)
#else
#define SLATE_DM_MST_SET_PBN_DIV(state, fixed) ((state)->pbn_div = (fixed) >> 12)
#define SLATE_DM_MST_PBN_PER_SLOT(state) ((state)->pbn_div)
#endif

static struct slate_dm_connector *slate_dm_mst_root_of(struct drm_dp_mst_topology_mgr *mgr)
{
    return container_of(mgr, struct slate_dm_connector, mst_mgr);
}

/* dm_mst_get_pbn_divider, through Rust: PBN per slot of the link's verified rate. */
static u32 slate_dm_mst_pbn_div(struct dc_link *link)
{
    if (!link)
        return 0;

    return slate_xtx_rust_display_mst_pbn_div(dc_link_bandwidth_kbps(link, dc_link_get_link_cap(link)));
}

static bool slate_dm_mst_uhbr(struct dc_link *link)
{
    return dc_link_dp_mst_decide_link_encoding_format(link) == DP_128b_132b_ENCODING;
}

bool slate_dm_mst_active(const struct slate_dm_connector *connector)
{
    return connector->mst_mgr_ready && connector->link && connector->link->type == dc_connection_mst_branch;
}

/* drm_dp_atomic_find_time_slots, or 5.15's VCPI form that takes the divisor. */
static int slate_dm_mst_find_slots(struct drm_atomic_state *state, struct drm_dp_mst_topology_mgr *mgr,
                                   struct drm_dp_mst_port *port, int pbn, u32 pbn_div)
{
#ifdef SLATE_DM_MST_API_VCPI
    return drm_dp_atomic_find_vcpi_slots(state, mgr, port, pbn, pbn_div >> 12);
#else
    return drm_dp_atomic_find_time_slots(state, mgr, port, pbn);
#endif
}

static int slate_dm_mst_release_slots(struct drm_atomic_state *state, struct drm_dp_mst_topology_mgr *mgr,
                                      struct drm_dp_mst_port *port)
{
#ifdef SLATE_DM_MST_API_VCPI
    return drm_dp_atomic_release_vcpi_slots(state, mgr, port);
#else
    return drm_dp_atomic_release_time_slots(state, mgr, port);
#endif
}

static int slate_dm_mst_enable_dsc(struct drm_atomic_state *state, struct drm_dp_mst_port *port, int pbn, u32 pbn_div,
                                   bool enable)
{
#ifdef SLATE_XTX_HAVE_MST_ENABLE_DSC_PBN_DIV
    return drm_dp_mst_atomic_enable_dsc(state, port, pbn, pbn_div >> 12, enable);
#else
    return drm_dp_mst_atomic_enable_dsc(state, port, pbn, enable);
#endif
}

/* ---- Connectors behind a hub ---------------------------------------------------- */

/* Drop the remote sink of a port that left the topology (or whose display went). */
static void slate_dm_mst_drop_sink(struct slate_dm_connector *connector)
{
    struct slate_dm *dm = connector->dm;

    if (!connector->sink)
        return;

    if (dm && connector->link) {
        mutex_lock(&dm->dc_lock);

        if (connector->link->sink_count)
            dc_link_remove_remote_sink(connector->link, connector->sink);

        mutex_unlock(&dm->dc_lock);
    }

    dc_sink_release(connector->sink);
    connector->sink = NULL;
    kfree(connector->mst_edid);
    connector->mst_edid = NULL;
    connector->dsc_aux = NULL;
#ifdef SLATE_XTX_HAVE_MST_PASSTHROUGH_AUX
    connector->mst_port->passthrough_aux = NULL;
#endif
}

static void slate_dm_mst_connector_destroy(struct drm_connector *base)
{
    struct slate_dm_connector *connector = to_slate_connector(base);

    slate_dm_mst_drop_sink(connector);
    kfree(connector->mst_edid);
    drm_connector_cleanup(base);
    drm_dp_mst_put_port_malloc(connector->mst_port);
    kfree(connector);
}

static int slate_dm_mst_late_register(struct drm_connector *base)
{
    return drm_dp_mst_connector_late_register(base, to_slate_connector(base)->mst_port);
}

static void slate_dm_mst_early_unregister(struct drm_connector *base)
{
    struct slate_dm_connector *connector = to_slate_connector(base);

    drm_dp_mst_connector_early_unregister(base, connector->mst_port);

    /* The port left the topology: its sink goes with it (under the topology's lock). */
    drm_modeset_lock(&connector->mst_root->mst_mgr.base.lock, NULL);
    slate_dm_mst_drop_sink(connector);
    drm_modeset_unlock(&connector->mst_root->mst_mgr.base.lock);
}

static const struct drm_connector_funcs slate_dm_mst_connector_funcs = {
    .fill_modes = drm_helper_probe_single_connector_modes,
    .destroy = slate_dm_mst_connector_destroy,
    .reset = slate_dm_connector_reset,
    .atomic_duplicate_state = slate_dm_connector_duplicate_state,
    .atomic_destroy_state = slate_dm_connector_destroy_state,
    .late_register = slate_dm_mst_late_register,
    .early_unregister = slate_dm_mst_early_unregister,
};

/* needs_dsc_aux_workaround: some 90CC24 hubs keep no virtual DPCD for their first port. */
static bool slate_dm_mst_dsc_aux_workaround(const struct dc_link *link)
{
    return link->dpcd_caps.branch_dev_id == SLATE_DM_BRANCH_DEVICE_ID_90CC24 &&
           (link->dpcd_caps.dpcd_rev.raw == DP_DPCD_REV_14 || link->dpcd_caps.dpcd_rev.raw == DP_DPCD_REV_12) &&
           link->dpcd_caps.sink_count.bits.SINK_COUNT >= 2;
}

/* validate_dsc_caps_on_connector: the DSC decoder behind this port, if any, and the
 * AUX that enables it. */
static void slate_dm_mst_dsc_caps(struct slate_dm_connector *connector)
{
    struct drm_dp_mst_port *port = connector->mst_port;
    struct dc_sink *sink = connector->sink;
    u8 branch[3] = { 0 };
    u8 caps[16] = { 0 };
    u8 *branch_caps = NULL;

    memset(&sink->dsc_caps, 0, sizeof(sink->dsc_caps));
    connector->dsc_aux = drm_dp_mst_dsc_aux_for_port(port);

    if (!connector->dsc_aux && !port->parent->port_parent && slate_dm_mst_dsc_aux_workaround(connector->link))
        connector->dsc_aux = &connector->mst_root->aux;

    if (!connector->dsc_aux || drm_dp_dpcd_read(connector->dsc_aux, DP_DSC_SUPPORT, caps, sizeof(caps)) < 0)
        return;

    if (drm_dp_dpcd_read(connector->dsc_aux, DP_DSC_BRANCH_OVERALL_THROUGHPUT_0, branch, sizeof(branch)) ==
        sizeof(branch))
        branch_caps = branch;

    if (!dc_dsc_parse_dsc_dpcd(connector->dm->dc, caps, branch_caps, &sink->dsc_caps.dsc_dec_caps))
        memset(&sink->dsc_caps, 0, sizeof(sink->dsc_caps));
}

/* A remote sink on the root's link for this port, from its EDID (or none). */
static bool slate_dm_mst_add_sink(struct slate_dm_connector *connector, const struct edid *edid)
{
    struct dc_sink_init_data init = { .link = connector->link, .sink_signal = SIGNAL_TYPE_DISPLAY_PORT_MST };
    struct slate_dm *dm = connector->dm;
    struct dc_sink *sink;

    if (!dm || !connector->link)
        return false;

    mutex_lock(&dm->dc_lock);
    sink = dc_link_add_remote_sink(connector->link, (const u8 *)edid, edid ? (edid->extensions + 1) * EDID_LENGTH : 0,
                                   &init);
    mutex_unlock(&dm->dc_lock);

    if (!sink) {
        drm_err(connector->base.dev, "%s: no remote sink for the MST port\n", connector->base.name);
        return false;
    }

    /* dc_link_add_remote_sink returns a new reference, which the connector keeps. */
    sink->priv = connector;
    connector->sink = sink;
    return true;
}

/* dm_dp_mst_get_modes: the EDID through the hub, a remote sink for it, its FreeSync
 * range and DSC decoder, then its modes. */
static int slate_dm_mst_get_modes(struct drm_connector *base)
{
    struct slate_dm_connector *connector = to_slate_connector(base);
    struct edid *edid;

    if (!connector->mst_edid) {
        edid = drm_dp_mst_get_edid(base, &connector->mst_root->mst_mgr, connector->mst_port);

        if (!edid) {
            drm_connector_update_edid_property(base, NULL);

            if (!connector->sink)
                slate_dm_mst_add_sink(connector, NULL);

            return 0;
        }

        connector->mst_edid = edid;
    }

    /* A sink added without an EDID is replaced by one built from it. */
    if (connector->sink && !connector->sink->dc_edid.length) {
        slate_dm_mst_drop_sink(connector);
        connector->mst_edid = drm_dp_mst_get_edid(base, &connector->mst_root->mst_mgr, connector->mst_port);

        if (!connector->mst_edid)
            return 0;
    }

    if (!connector->sink) {
        if (!slate_dm_mst_add_sink(connector, connector->mst_edid))
            return 0;

        drm_connector_update_edid_property(base, connector->mst_edid);
        slate_dm_set_freesync_caps(connector, connector->mst_edid, SIGNAL_TYPE_DISPLAY_PORT_MST);
        slate_dm_mst_dsc_caps(connector);
    }

    return slate_dm_connector_get_modes_edid(connector, connector->mst_edid);
}

/* The mode also needs the bandwidth of the port it leaves the hub through; with a DSC
 * decoder behind the port, atomic check decides with compression. */
enum drm_mode_status slate_dm_mst_mode_fits(struct slate_dm_connector *connector, struct dc_stream_state *stream)
{
    struct dc_link *link = connector->link;
    u32 kbps = dc_bandwidth_in_kbps_from_timing(&stream->timing, dc_link_get_highest_encoding_format(link));
    u32 fec = slate_dm_mst_uhbr(link) ? 1000 : 1031;
    u32 pbn = slate_xtx_rust_display_mst_peak_pbn(kbps, fec);
    u32 full_pbn = connector->mst_port->full_pbn;

    if (!full_pbn || pbn <= full_pbn)
        return MODE_OK;

    return connector->sink && connector->sink->dsc_caps.dsc_dec_caps.is_dsc_supported ? MODE_OK : MODE_CLOCK_HIGH;
}

static enum drm_mode_status slate_dm_mst_mode_valid(struct drm_connector *base,
#ifdef SLATE_XTX_HAVE_CONNECTOR_MODE_VALID_CONST
                                                    const
#endif
                                                    struct drm_display_mode *mode)
{
    return slate_dm_connector_mode_check(base, mode);
}

/* dm_mst_atomic_best_encoder: the fake MST encoder of the CRTC the connector takes. */
#ifdef SLATE_XTX_HAVE_ATOMIC_BEST_ENCODER_STATE
static struct drm_encoder *slate_dm_mst_best_encoder(struct drm_connector *base, struct drm_atomic_state *state)
{
    struct drm_connector_state *connector_state = drm_atomic_get_new_connector_state(state, base);
#else
static struct drm_encoder *slate_dm_mst_best_encoder(struct drm_connector *base,
                                                     struct drm_connector_state *connector_state)
{
#endif
    struct slate_dm *dm = to_slate_connector(base)->mst_root->dm;

    if (!dm || !connector_state || !connector_state->crtc)
        return NULL;

    return &dm->mst_encoders[to_slate_crtc(connector_state->crtc)->otg_inst];
}

/* dm_dp_mst_detect: the port's state from the topology; a port whose display went
 * loses its remote sink here (connection status notify). */
static int slate_dm_mst_detect(struct drm_connector *base, struct drm_modeset_acquire_ctx *ctx, bool force)
{
    struct slate_dm_connector *connector = to_slate_connector(base);
    struct drm_dp_mst_port *port = connector->mst_port;
    int status;

    if (drm_connector_is_unregistered(base))
        return connector_status_disconnected;

    status = drm_dp_mst_detect_port(base, ctx, &connector->mst_root->mst_mgr, port);

    if (port->pdt != DP_PEER_DEVICE_NONE && !port->dpcd_rev) {
        u8 revision = 0;

        /* DP 1.4 sinks report at 0x2200; DP 1.2 ones only at 0x0. */
        if (drm_dp_dpcd_readb(&port->aux, DP_DP13_DPCD_REV, &revision) == 1 && !revision)
            drm_dp_dpcd_readb(&port->aux, DP_DPCD_REV, &revision);

        port->dpcd_rev = revision;
    } else if (port->pdt == DP_PEER_DEVICE_NONE) {
        port->dpcd_rev = 0;
    }

    if (status == connector_status_disconnected)
        slate_dm_mst_drop_sink(connector);

    return status;
}

/* dm_dp_mst_atomic_check: a port whose CRTC this state turns off gives back its slots. */
static int slate_dm_mst_connector_check(struct drm_connector *base, struct drm_atomic_state *state)
{
    struct slate_dm_connector *connector = to_slate_connector(base);
    struct drm_connector_state *old_state = drm_atomic_get_old_connector_state(state, base);
    struct drm_connector_state *new_state = drm_atomic_get_new_connector_state(state, base);

    if (!old_state || !old_state->crtc)
        return 0;

    if (new_state && new_state->crtc) {
        struct drm_crtc_state *crtc_state = drm_atomic_get_new_crtc_state(state, new_state->crtc);

        if (!crtc_state || !drm_atomic_crtc_needs_modeset(crtc_state) || crtc_state->enable)
            return 0;
    }

    return slate_dm_mst_release_slots(state, &connector->mst_root->mst_mgr, connector->mst_port);
}

static const struct drm_connector_helper_funcs slate_dm_mst_connector_helpers = {
    .get_modes = slate_dm_mst_get_modes,
    .mode_valid = slate_dm_mst_mode_valid,
    .atomic_best_encoder = slate_dm_mst_best_encoder,
    .detect_ctx = slate_dm_mst_detect,
    .atomic_check = slate_dm_mst_connector_check,
};

/* dm_dp_add_mst_connector: DRM found a port that can carry a stream. */
static struct drm_connector *slate_dm_mst_add_connector(struct drm_dp_mst_topology_mgr *mgr,
                                                        struct drm_dp_mst_port *port, const char *path)
{
    struct slate_dm_connector *root = slate_dm_mst_root_of(mgr);
    struct drm_device *drm = root->base.dev;
    struct slate_dm *dm = root->dm;
    struct slate_dm_connector *connector;
    int index;
    int error;

    if (!dm)
        return NULL;

    connector = kzalloc(sizeof(*connector), GFP_KERNEL);
    if (!connector)
        return NULL;

    connector->dm = dm;
    connector->link = root->link;
    connector->mst_root = root;
    connector->mst_port = port;
    connector->audio_inst = -1;

#ifdef SLATE_XTX_HAVE_CONNECTOR_DYNAMIC_INIT
    error = drm_connector_dynamic_init(drm, &connector->base, &slate_dm_mst_connector_funcs,
                                       DRM_MODE_CONNECTOR_DisplayPort, NULL);
#else
    error = drm_connector_init(drm, &connector->base, &slate_dm_mst_connector_funcs, DRM_MODE_CONNECTOR_DisplayPort);
#endif
    if (error) {
        kfree(connector);
        return NULL;
    }

    drm_connector_helper_add(&connector->base, &slate_dm_mst_connector_helpers);
    connector->base.interlace_allowed = false;
    connector->base.doublescan_allowed = false;

    for (index = 0; index < dm->num_crtcs; index++)
        drm_connector_attach_encoder(&connector->base, &dm->mst_encoders[index]);

    /* The state first, so the properties below can set their defaults in it. */
    slate_dm_connector_reset(&connector->base);

    /* The root's property objects: no new properties appear after registration. */
    connector->base.max_bpc_property = root->base.max_bpc_property;
    if (connector->base.max_bpc_property)
        drm_connector_attach_max_bpc_property(&connector->base, 8, 16);

    connector->base.vrr_capable_property = root->base.vrr_capable_property;
    if (connector->base.vrr_capable_property)
        drm_connector_attach_vrr_capable_property(&connector->base);

    drm_object_attach_property(&connector->base.base, drm->mode_config.path_property, 0);
    drm_object_attach_property(&connector->base.base, drm->mode_config.tile_property, 0);
    drm_connector_set_path_property(&connector->base, path);

    drm_dp_mst_get_port_malloc(port);
    return &connector->base;
}

/* dm_handle_mst_sideband_msg_ready_event: read the ESI vector, hand sideband messages to
 * DRM, acknowledge what it handled; repeat while the hub has more. */
static bool slate_dm_mst_msg_ready(struct slate_dm_connector *root, u8 mask)
{
    u8 esi[DP_PSR_ERROR_STATUS - DP_SINK_COUNT_ESI] = { 0 };
    bool handled_any = false;
    unsigned int address;
    u8 bytes;
    int loop;

    if (root->link->dpcd_caps.dpcd_rev.raw < DP_DPCD_REV_12) {
        address = DP_SINK_COUNT;
        bytes = DP_LANE0_1_STATUS - DP_SINK_COUNT;
    } else {
        address = DP_SINK_COUNT_ESI;
        bytes = DP_PSR_ERROR_STATUS - DP_SINK_COUNT_ESI;
    }

    mutex_lock(&root->mst_msg_lock);

    for (loop = 0; loop < SLATE_DM_MST_MSG_LOOPS; loop++) {
        u8 ack[DP_PSR_ERROR_STATUS - DP_SINK_COUNT_ESI] = { 0 };
        bool handled = false;
        int retry;

        if (drm_dp_dpcd_read(&root->aux, address, esi, bytes) != bytes)
            break;

        esi[1] &= mask;
        if (!esi[1] || !root->mst_mgr.mst_state)
            break;

#ifdef SLATE_XTX_HAVE_MST_HPD_IRQ_HANDLE_EVENT
        drm_dp_mst_hpd_irq_handle_event(&root->mst_mgr, esi, ack, &handled);
#else
        drm_dp_mst_hpd_irq(&root->mst_mgr, esi, &handled);
        ack[1] = esi[1];
#endif
        if (!handled)
            break;

        for (retry = 0; retry < SLATE_DM_MST_ACK_RETRIES; retry++) {
            if (drm_dp_dpcd_writeb(&root->aux, address + 1, ack[1]) == 1)
                break;
        }

        if (retry == SLATE_DM_MST_ACK_RETRIES) {
            drm_err(root->base.dev, "%s: MST event not acknowledged\n", root->base.name);
            break;
        }

#ifdef SLATE_XTX_HAVE_MST_HPD_IRQ_HANDLE_EVENT
        drm_dp_mst_hpd_irq_send_new_request(&root->mst_mgr);
#endif
        handled_any = true;
    }

    mutex_unlock(&root->mst_msg_lock);
    return handled_any;
}

/* poll_hpd_irq: a thread waiting for a down reply reads it itself, so a commit that
 * holds dc_lock never waits on the display thread for its own reply. */
static void slate_dm_mst_poll_hpd_irq(struct drm_dp_mst_topology_mgr *mgr)
{
    slate_dm_mst_msg_ready(slate_dm_mst_root_of(mgr), DP_DOWN_REP_MSG_RDY);
}

static const struct drm_dp_mst_topology_cbs slate_dm_mst_cbs = {
    .add_connector = slate_dm_mst_add_connector,
    .poll_hpd_irq = slate_dm_mst_poll_hpd_irq,
};

/* HPD RX on a link in MST mode: sideband messages first; true when any were handled,
 * in which case the short pulse was for them (handle_hpd_rx_irq). */
bool slate_dm_mst_handle_irq(struct slate_dm_connector *connector)
{
    if (!connector || !connector->mst_mgr_ready || !connector->mst_mgr.mst_state)
        return false;

    return slate_dm_mst_msg_ready(connector, DP_DOWN_REP_MSG_RDY | DP_UP_REQ_MSG_RDY);
}

/* amdgpu_dm_initialize_dp_connector's MST half: the topology manager of a DP link. */
int slate_dm_mst_init(struct slate_dm_connector *connector)
{
    struct drm_device *drm = connector->base.dev;
    int error;

    mutex_init(&connector->mst_msg_lock);
    connector->mst_mgr.cbs = &slate_dm_mst_cbs;

#ifdef SLATE_XTX_HAVE_MST_MGR_INIT_LINK_CAPS
    {
        struct dc_link_settings cap = { 0 };

        dc_link_dp_get_max_link_enc_cap(connector->link, &cap);
        error = drm_dp_mst_topology_mgr_init(&connector->mst_mgr, drm, &connector->aux,
                                             SLATE_DM_MST_DPCD_TRANSACTION_BYTES, SLATE_DM_MST_MAX_PAYLOADS,
                                             cap.lane_count, drm_dp_bw_code_to_link_rate(cap.link_rate),
                                             connector->base.base.id);
    }
#else
    error = drm_dp_mst_topology_mgr_init(&connector->mst_mgr, drm, &connector->aux, SLATE_DM_MST_DPCD_TRANSACTION_BYTES,
                                         SLATE_DM_MST_MAX_PAYLOADS, connector->base.base.id);
#endif
    if (error)
        return error;

    connector->mst_mgr_ready = true;
    return 0;
}

void slate_dm_mst_fini(struct slate_dm_connector *connector)
{
    if (!connector->mst_mgr_ready)
        return;

    connector->mst_mgr_ready = false;
    drm_dp_mst_topology_mgr_destroy(&connector->mst_mgr);
}

/* Before DC goes: every manager stops (its ports' connectors go with it), and MST
 * connectors that userspace still holds no longer point at DC. */
void slate_dm_mst_teardown(struct slate_dm *dm)
{
    struct drm_connector_list_iter iter;
    struct drm_connector *base;
    int index;

    cancel_work_sync(&dm->mst_start_work);

    for (index = 0; index < dm->num_connectors; index++) {
        if (dm->connectors[index])
            slate_dm_mst_fini(dm->connectors[index]);
    }

    if (!dm->drm)
        return;

    drm_connector_list_iter_begin(dm->drm, &iter);
    drm_for_each_connector_iter(base, &iter) {
        struct slate_dm_connector *connector = to_slate_connector(base);

        if (base->funcs != &slate_dm_mst_connector_funcs)
            continue;

        if (connector->sink)
            dc_sink_release(connector->sink);

        connector->sink = NULL;
        connector->link = NULL;
        connector->dm = NULL;
    }
    drm_connector_list_iter_end(&iter);
}

/* ---- Fake MST encoders and the atomic check -------------------------------------- */

/* dm_encoder_helper_atomic_check for MST: the payload of the new mode in PBN and the
 * time slots it takes; DSC, if needed, revises both in slate_dm_mst_check. */
static int slate_dm_mst_encoder_check(struct drm_encoder *encoder, struct drm_crtc_state *crtc_state,
                                      struct drm_connector_state *connector_state)
{
    struct drm_atomic_state *state = crtc_state->state;
    struct slate_dm_connector *connector = to_slate_connector(connector_state->connector);
    struct slate_dm_connector_state *dm_state = to_slate_connector_state(connector_state);
    struct slate_dm_connector *root = connector->mst_root;
    u32 pbn_div;
    int slots;

    if (!root || !connector->mst_port)
        return 0;

    if (!crtc_state->connectors_changed && !crtc_state->mode_changed)
        return 0;

    pbn_div = slate_dm_mst_pbn_div(connector->link);
    if (!pbn_div)
        return -EINVAL;

#ifndef SLATE_DM_MST_API_VCPI
    {
        struct drm_dp_mst_topology_state *mst_state = drm_atomic_get_mst_topology_state(state, &root->mst_mgr);

        if (IS_ERR(mst_state))
            return PTR_ERR(mst_state);

        SLATE_DM_MST_SET_PBN_DIV(mst_state, pbn_div);
    }
#endif

    if (!state->duplicated) {
        u32 bpc = slate_dm_bpc(slate_dm_color_depth(&connector->base, false, connector_state->max_requested_bpc));

        dm_state->pbn = slate_xtx_rust_display_mst_mode_pbn(crtc_state->adjusted_mode.clock, bpc * 3 * 16);
    }

    slots = slate_dm_mst_find_slots(state, &root->mst_mgr, connector->mst_port, dm_state->pbn, pbn_div);
    if (slots < 0)
        return slots;

    dm_state->vcpi_slots = slots;
    return 0;
}

static const struct drm_encoder_helper_funcs slate_dm_mst_encoder_helpers = {
    .atomic_check = slate_dm_mst_encoder_check,
};

static const struct drm_encoder_funcs slate_dm_mst_encoder_funcs = {
    .destroy = drm_encoder_cleanup,
};

/* dm_dp_create_fake_mst_encoders: one DPMST encoder per CRTC. */
int slate_dm_mst_encoders_init(struct slate_dm *dm)
{
    int index;
    int error;

    for (index = 0; index < dm->num_crtcs; index++) {
        struct drm_encoder *encoder = &dm->mst_encoders[index];

        error = drm_encoder_init(dm->drm, encoder, &slate_dm_mst_encoder_funcs, DRM_MODE_ENCODER_DPMST, NULL);
        if (error)
            return error;

        encoder->possible_crtcs = GENMASK(dm->num_crtcs - 1, 0);
        drm_encoder_helper_add(encoder, &slate_dm_mst_encoder_helpers);
    }

    dm->mst_encoders_ready = true;
    return 0;
}

/* The physical DP connector's check while its link runs MST (6.1+). */
int slate_dm_mst_root_check(struct drm_connector *base, struct drm_atomic_state *state)
{
#ifndef SLATE_DM_MST_API_VCPI
    struct slate_dm_connector *connector = to_slate_connector(base);
    struct drm_connector_state *new_state = drm_atomic_get_new_connector_state(state, base);

    if (connector->mst_mgr_ready && new_state)
        return drm_dp_mst_root_conn_atomic_check(new_state, &connector->mst_mgr);
#endif
    return 0;
}

/* add_affected_mst_dsc_crtcs: a modeset behind a hub may change the DSC share of every
 * stream on that link, so CRTCs with DSC payloads there join as modesets too. */
int slate_dm_mst_add_affected(struct slate_dm *dm, struct drm_atomic_state *state)
{
    struct drm_connector_state *connector_state;
    struct drm_crtc_state *crtc_state;
    struct drm_connector *base;
    struct drm_crtc *crtc;
    int error;
    int index;

    if (!dc_resource_is_dsc_encoding_supported(dm->dc))
        return 0;

    for_each_new_connector_in_state(state, base, connector_state, index) {
        struct slate_dm_connector *connector = to_slate_connector(base);

        if (!connector->mst_root || !connector_state->crtc)
            continue;

        crtc_state = drm_atomic_get_new_crtc_state(state, connector_state->crtc);
        if (!crtc_state || !drm_atomic_crtc_needs_modeset(crtc_state))
            continue;

        error = drm_dp_mst_add_affected_dsc_crtcs(state, &connector->mst_root->mst_mgr);
        if (error)
            return error;
    }

    for_each_new_crtc_in_state(state, crtc, crtc_state, index) {
        if (!drm_atomic_crtc_needs_modeset(crtc_state) || !crtc_state->enable)
            continue;

        error = drm_atomic_add_affected_connectors(state, crtc);
        if (error)
            return error;
    }

    return 0;
}

/* One stream of an MST link, as the DSC plan sees it. */
struct slate_dm_mst_member {
    struct slate_dm_connector *connector;
    struct dc_stream_state *stream;
    bool adjustable;
};

/* The PBN an untouched stream holds in the topology now. */
static u32 slate_dm_mst_current_pbn(struct drm_atomic_state *state, struct slate_dm_connector *connector)
{
#ifndef SLATE_DM_MST_API_VCPI
    struct drm_dp_mst_topology_state *mst_state =
        drm_atomic_get_mst_topology_state(state, &connector->mst_root->mst_mgr);

    if (!IS_ERR(mst_state)) {
        struct drm_dp_mst_atomic_payload *payload = drm_atomic_get_mst_payload_state(mst_state, connector->mst_port);

        if (payload && payload->pbn)
            return payload->pbn;
    }
#endif
    return connector->base.state ? to_slate_connector_state(connector->base.state)->pbn : 0;
}

/* compute_mst_dsc_configs_for_link's inputs: bandwidth ranges from DC's DSC policy. */
static void slate_dm_mst_describe(struct slate_dm *dm, struct drm_atomic_state *state,
                                  const struct slate_dm_mst_member *member, u32 fec,
                                  struct slate_display_mst_stream *out)
{
    struct dc_stream_state *stream = member->stream;
    struct dc_link *link = stream->link;
    enum dc_link_encoding_format encoding = dc_link_get_highest_encoding_format(link);
    struct dc_dsc_policy policy = { 0 };
    struct dc_dsc_bw_range range = { 0 };

    memset(out, 0, sizeof(*out));
    out->port_full_pbn = member->connector->mst_port->full_pbn;
    out->stream_kbps = dc_bandwidth_in_kbps_from_timing(&stream->timing, encoding);

    if (!member->adjustable) {
        out->fixed_pbn = slate_dm_mst_current_pbn(state, member->connector);

        if (!out->fixed_pbn)
            out->fixed_pbn = slate_xtx_rust_display_mst_peak_pbn(out->stream_kbps, fec);

        return;
    }

    if (!stream->sink || !stream->sink->dsc_caps.dsc_dec_caps.is_dsc_supported || !dm->dc->res_pool->dscs[0])
        return;

    dc_dsc_get_policy_for_timing(&stream->timing, 0, &policy, encoding);

    if (!dc_dsc_compute_bandwidth_range(dm->dc->res_pool->dscs[0], dm->dc->debug.dsc_min_slice_height_override,
                                        policy.min_target_bpp * 16, policy.max_target_bpp * 16,
                                        &stream->sink->dsc_caps.dsc_dec_caps, &stream->timing, encoding, &range))
        return;

    out->stream_kbps = range.stream_kbps;
    out->min_kbps = range.min_kbps;
    out->max_kbps = range.max_kbps;
    out->min_bpp_x16 = range.min_target_bpp_x16;
    out->max_bpp_x16 = range.max_target_bpp_x16;
    out->compressible = 1;
}

/* set_dsc_configs_from_fairness_vars and dm_update_mst_vcpi_slots_for_dsc for one
 * stream: its payload in DRM's MST state and its DSC config in the DC timing. */
static int slate_dm_mst_apply(struct slate_dm *dm, struct drm_atomic_state *state,
                              const struct slate_dm_mst_member *member, const struct slate_display_mst_choice *choice,
                              u32 pbn_div)
{
    struct slate_dm_connector *connector = member->connector;
    struct dc_stream_state *stream = member->stream;
    struct drm_connector_state *base_state = drm_atomic_get_new_connector_state(state, &connector->base);
    struct dc_dsc_config_options options = { 0 };
    int slots;

    if (!base_state)
        return -EINVAL;

    slots = slate_dm_mst_find_slots(state, &connector->mst_root->mst_mgr, connector->mst_port, choice->pbn, pbn_div);
    if (slots < 0)
        return slots;

    slots = slate_dm_mst_enable_dsc(state, connector->mst_port, choice->pbn, pbn_div, choice->dsc);
    if (slots < 0)
        return slots;

    to_slate_connector_state(base_state)->pbn = choice->pbn;
    to_slate_connector_state(base_state)->vcpi_slots = slots;

    memset(&stream->timing.dsc_cfg, 0, sizeof(stream->timing.dsc_cfg));
    stream->timing.flags.DSC = 0;

    if (choice->dsc) {
        dc_dsc_get_default_config_option(dm->dc, &options);
#ifdef SLATE_XTX_HAVE_MAX_DSC_BPP
        options.max_target_bpp_limit_override_x16 = connector->base.display_info.max_dsc_bpp * 16;
#endif
        if (!dc_dsc_compute_config(dm->dc->res_pool->dscs[0], &stream->sink->dsc_caps.dsc_dec_caps, &options,
                                   choice->bpp_x16 ? 0 : slate_xtx_rust_display_mst_kbps_for_pbn(choice->pbn),
                                   &stream->timing, dc_link_get_highest_encoding_format(stream->link),
                                   &stream->timing.dsc_cfg))
            return -EINVAL;

        stream->timing.flags.DSC = 1;

        if (choice->bpp_x16)
            stream->timing.dsc_cfg.bits_per_pixel = choice->bpp_x16;
    }

    stream->timing.dsc_cfg.mst_pbn = choice->pbn;
    return 0;
}

/* compute_mst_dsc_configs_for_link: Rust's plan for one MST link, written into the
 * state; when DRM's check finds no room for it, the highest compression is tried. */
static int slate_dm_mst_dsc_link(struct slate_dm *dm, struct drm_atomic_state *state,
                                 const struct slate_dm_mst_member *members, int count)
{
    struct slate_display_mst_stream streams[SLATE_XTX_DISPLAY_MST_STREAMS];
    struct slate_display_mst_choice choices[SLATE_XTX_DISPLAY_MST_STREAMS];
    struct slate_display_mst_link link = { 0 };
    struct dc_link *dc_link = members[0].stream->link;
    bool compressible = false;
    u32 attempt;
    int index;
    int error;

    link.pbn_div = slate_dm_mst_pbn_div(dc_link);
    link.slots = slate_dm_mst_uhbr(dc_link) ? 64 : 63;
    link.fec_x1000 = slate_dm_mst_uhbr(dc_link) ? 1000 : 1031;

    if (!link.pbn_div)
        return -EINVAL;

    for (index = 0; index < count; index++) {
        slate_dm_mst_describe(dm, state, &members[index], link.fec_x1000, &streams[index]);
        compressible |= streams[index].compressible != 0;
    }

    /* Without a DSC decoder anywhere, the encoder check's payloads stand. */
    if (!compressible)
        return 0;

    for (attempt = 0; attempt < 2; attempt++) {
        error = slate_xtx_rust_display_mst_plan(&link, streams, count, choices, attempt);
        if (error)
            return -EINVAL;

        for (index = 0; index < count && !error; index++) {
            if (members[index].adjustable)
                error = slate_dm_mst_apply(dm, state, &members[index], &choices[index], link.pbn_div);
        }

        if (error)
            return error;

        error = drm_dp_mst_atomic_check(state);
        if (error != -ENOSPC)
            return error;
    }

    return -EINVAL;
}

/* The streams of each MST link with a modeset in this state, then the DSC plan. */
static int slate_dm_mst_dsc(struct slate_dm *dm, struct drm_atomic_state *state)
{
    int root_index;

    for (root_index = 0; root_index < dm->num_connectors; root_index++) {
        struct slate_dm_mst_member members[SLATE_XTX_DISPLAY_MST_STREAMS];
        struct slate_dm_connector *root = dm->connectors[root_index];
        struct drm_crtc_state *crtc_state;
        struct drm_crtc *crtc;
        bool modeset = false;
        int count = 0;
        int index;
        int error;

        if (!root || !slate_dm_mst_active(root))
            continue;

        for_each_new_crtc_in_state(state, crtc, crtc_state, index) {
            struct dc_stream_state *stream = to_slate_crtc_state(crtc_state)->stream;
            struct slate_dm_connector *connector = stream ? stream->dm_stream_context : NULL;

            if (!connector || connector->mst_root != root || count == SLATE_XTX_DISPLAY_MST_STREAMS)
                continue;

            members[count].connector = connector;
            members[count].stream = stream;
            members[count].adjustable = drm_atomic_crtc_needs_modeset(crtc_state);
            modeset |= members[count].adjustable;
            count++;
        }

        if (!count || !modeset)
            continue;

        error = slate_dm_mst_dsc_link(dm, state, members, count);
        if (error)
            return error;
    }

    return 0;
}

/* amdgpu_dm_atomic_check's MST part: each topology's slot count and divisor, DSC
 * over MST where needed, then DRM's topology check before DC's global validation. */
int slate_dm_mst_check(struct slate_dm *dm, struct drm_atomic_state *state)
{
    int error;

#ifndef SLATE_DM_MST_API_VCPI
    struct drm_dp_mst_topology_state *mst_state;
    struct drm_dp_mst_topology_mgr *mgr;
    int index;

    for_each_new_mst_mgr_in_state(state, mgr, mst_state, index) {
        struct slate_dm_connector *root = slate_dm_mst_root_of(mgr);

        if (!root->link)
            continue;

        drm_dp_mst_update_slots(mst_state, dc_link_dp_mst_decide_link_encoding_format(root->link));
        SLATE_DM_MST_SET_PBN_DIV(mst_state, slate_dm_mst_pbn_div(root->link));
    }
#endif

    if (dc_resource_is_dsc_encoding_supported(dm->dc)) {
        error = slate_dm_mst_dsc(dm, state);
        if (error)
            return error;
    }

    return drm_dp_mst_atomic_check(state);
}

int slate_dm_mst_setup_commit(struct drm_atomic_state *state)
{
#ifndef SLATE_DM_MST_API_VCPI
    return drm_dp_mst_atomic_setup_commit(state);
#else
    return 0;
#endif
}

void slate_dm_mst_wait_for_dependencies(struct drm_atomic_state *state)
{
#ifndef SLATE_DM_MST_API_VCPI
    drm_dp_mst_atomic_wait_for_dependencies(state);
#endif
}

/* ---- Start, stop, suspend and resume --------------------------------------------- */

/* dm_late_init's detect_mst_link_for_all_connectors: managers boot detection deferred
 * start once DRM is registered, on the display thread. */
void slate_dm_mst_start_work(struct work_struct *work)
{
    struct slate_dm *dm = container_of(work, struct slate_dm, mst_start_work);
    int index;

    for (index = 0; index < dm->num_connectors; index++) {
        struct slate_dm_connector *connector = dm->connectors[index];

        if (!connector || !connector->mst_start_pending || !connector->mst_mgr_ready)
            continue;

        connector->mst_start_pending = false;

        if (drm_dp_mst_topology_mgr_set_mst(&connector->mst_mgr, true) < 0)
            drm_err(dm->drm, "%s: hub did not enter MST mode\n", connector->base.name);
    }
}

/* s3_handle_mst (suspend): every running topology stops its sideband traffic. */
void slate_dm_mst_suspend(struct slate_dm *dm)
{
    int index;

    for (index = 0; index < dm->num_connectors; index++) {
        struct slate_dm_connector *connector = dm->connectors[index];

        if (connector && connector->mst_mgr_ready && connector->mst_mgr.mst_state)
            drm_dp_mst_topology_mgr_suspend(&connector->mst_mgr);
    }
}

/* s3_handle_mst (resume) and dm_resume's topology probe: a hub still there resumes
 * its topology; one that went is stopped; a hub that appeared starts. */
void slate_dm_mst_resume(struct slate_dm *dm)
{
    int index;

    for (index = 0; index < dm->num_connectors; index++) {
        struct slate_dm_connector *connector = dm->connectors[index];

        if (!connector || !connector->mst_mgr_ready)
            continue;

        if (connector->mst_mgr.mst_state) {
            if (drm_dp_mst_topology_mgr_resume(&connector->mst_mgr, true) < 0)
                drm_dp_mst_topology_mgr_set_mst(&connector->mst_mgr, false);
        } else if (slate_dm_mst_active(connector)) {
            drm_dp_mst_topology_mgr_set_mst(&connector->mst_mgr, true);
        }
    }
}

/* ---- DC's MST callbacks (dm_helpers.h) ------------------------------------------- */

bool dm_helpers_dp_mst_start_top_mgr(struct dc_context *ctx, const struct dc_link *link, bool boot)
{
    struct slate_dm_connector *connector = link->priv;

    if (!connector || !connector->mst_mgr_ready)
        return false;

    /* At boot DRM is not registered yet; the start waits for slate_dm_mst_start_work. */
    if (boot) {
        connector->mst_start_pending = true;
        return true;
    }

    return drm_dp_mst_topology_mgr_set_mst(&connector->mst_mgr, true) >= 0;
}

bool dm_helpers_dp_mst_stop_top_mgr(struct dc_context *ctx, struct dc_link *link)
{
    struct slate_dm_connector *connector = link->priv;

    if (!connector || !connector->mst_mgr_ready)
        return false;

    connector->mst_start_pending = false;

    if (connector->mst_mgr.mst_state) {
        drm_dp_mst_topology_mgr_set_mst(&connector->mst_mgr, false);
        link->cur_link_settings.lane_count = 0;
    }

    return true;
}

static struct slate_dm_connector *slate_dm_mst_stream_connector(const struct dc_stream_state *stream)
{
    struct slate_dm_connector *connector = stream ? stream->dm_stream_context : NULL;

    return connector && connector->mst_root && connector->mst_root->mst_mgr_ready ? connector : NULL;
}

#ifdef SLATE_DM_MST_API_VCPI
/* 5.15's get_payload_table: DC's table from the manager's proposed VCPIs. */
static void slate_dm_mst_table_from_mgr(struct drm_dp_mst_topology_mgr *mgr,
                                        struct dc_dp_mst_stream_allocation_table *table)
{
    int index;

    mutex_lock(&mgr->payload_lock);
    table->stream_count = 0;

    for (index = 0; index < mgr->max_payloads && table->stream_count < MAX_CONTROLLER_NUM; index++) {
        struct drm_dp_payload *payload = &mgr->payloads[index];
        struct dc_dp_mst_stream_allocation *allocation;

        if (payload->num_slots == 0)
            break;

        allocation = &table->stream_allocations[table->stream_count++];
        allocation->slot_count = payload->num_slots;
        allocation->vcp_id = mgr->proposed_vcpis[index]->vcpi;
    }

    mutex_unlock(&mgr->payload_lock);
}
#else
/* fill_dc_mst_payload_table_from_drm: DC's table after adding or removing a payload. */
static void slate_dm_mst_table_from_drm(struct dc_link *link, bool enable, struct drm_dp_mst_atomic_payload *target,
                                        struct dc_dp_mst_stream_allocation_table *table)
{
    struct link_mst_stream_allocation_table copy = link->mst_stream_alloc_table;
    struct dc_dp_mst_stream_allocation_table fresh = { 0 };
    struct link_mst_stream_allocation *allocation;
    int index;

    if (enable && copy.stream_count < MAX_CONTROLLER_NUM) {
        allocation = &copy.stream_allocations[copy.stream_count];
        allocation->vcp_id = target->vcpi;
        allocation->slot_count = target->time_slots;
    } else if (!enable) {
        for (index = 0; index < copy.stream_count; index++) {
            allocation = &copy.stream_allocations[index];

            if (allocation->vcp_id == target->vcpi) {
                allocation->vcp_id = 0;
                allocation->slot_count = 0;
                break;
            }
        }
    }

    for (index = 0; index < MAX_CONTROLLER_NUM; index++) {
        allocation = &copy.stream_allocations[index];

        if (allocation->vcp_id > 0 && allocation->slot_count > 0) {
            fresh.stream_allocations[fresh.stream_count].slot_count = allocation->slot_count;
            fresh.stream_allocations[fresh.stream_count].vcp_id = allocation->vcp_id;
            fresh.stream_count++;
        }
    }

    *table = fresh;
}

/* dm_helpers_construct_old_payload: the payload as allocated, from the start slot of the
 * next one, since the new state's payload may already carry the new size. */
static void slate_dm_mst_old_payload(struct drm_dp_mst_topology_mgr *mgr, struct drm_dp_mst_topology_state *mst_state,
                                     struct drm_dp_mst_atomic_payload *new_payload,
                                     struct drm_dp_mst_atomic_payload *old_payload)
{
    struct drm_dp_mst_atomic_payload *position;
    u8 next_start = mgr->next_start_slot;
    u8 slots;

    *old_payload = *new_payload;

    list_for_each_entry(position, &mst_state->payloads, next) {
        if (position != new_payload && position->vc_start_slot > new_payload->vc_start_slot &&
            position->vc_start_slot < next_start)
            next_start = position->vc_start_slot;
    }

    slots = next_start - new_payload->vc_start_slot;
    old_payload->time_slots = slots;
    old_payload->pbn = slots * SLATE_DM_MST_PBN_PER_SLOT(mst_state);
}
#endif

/* Writes the payload allocation table of the immediate downstream device and gives DC
 * the table to program (dm_helpers_dp_mst_write_payload_allocation_table). */
bool dm_helpers_dp_mst_write_payload_allocation_table(struct dc_context *ctx, const struct dc_stream_state *stream,
                                                      struct dc_dp_mst_stream_allocation_table *proposed_table,
                                                      bool enable)
{
    struct slate_dm_connector *connector = slate_dm_mst_stream_connector(stream);
    struct drm_dp_mst_topology_mgr *mgr;

    if (!connector)
        return false;

    mgr = &connector->mst_root->mst_mgr;

#ifdef SLATE_DM_MST_API_VCPI
    if (enable) {
        struct slate_dm_connector_state *state = to_slate_connector_state(connector->base.state);

        if (!drm_dp_mst_allocate_vcpi(mgr, connector->mst_port, state->pbn, state->vcpi_slots))
            return false;
    } else {
        drm_dp_mst_reset_vcpi_slots(mgr, connector->mst_port);
    }

    /* It is fine for this to fail; DC programs what the table holds. */
    drm_dp_update_payload_part1(mgr);
    slate_dm_mst_table_from_mgr(mgr, proposed_table);
#else
    {
        struct drm_dp_mst_topology_state *mst_state = to_drm_dp_mst_topology_state(mgr->base.state);
        struct drm_dp_mst_atomic_payload *payload = drm_atomic_get_mst_payload_state(mst_state, connector->mst_port);
        struct drm_dp_mst_atomic_payload old_payload;

        if (!payload)
            return false;

        if (enable) {
            /* It is fine for this to fail; the payload then stays unallocated. */
            drm_dp_add_payload_part1(mgr, mst_state, payload);
            slate_dm_mst_table_from_drm(stream->link, true, payload, proposed_table);
        } else {
            slate_dm_mst_old_payload(mgr, mst_state, payload, &old_payload);
#if defined(SLATE_DM_MST_API_SPLIT_REMOVE)
            drm_dp_remove_payload_part1(mgr, mst_state, payload);
#elif defined(SLATE_DM_MST_API_OLD_NEW)
            drm_dp_remove_payload(mgr, mst_state, &old_payload, payload);
#else
            drm_dp_remove_payload(mgr, mst_state, &old_payload);
            payload->vc_start_slot = -1;
#endif
            slate_dm_mst_table_from_drm(stream->link, false, &old_payload, proposed_table);
        }
    }
#endif

    return true;
}

void dm_helpers_dp_mst_poll_pending_down_reply(struct dc_context *ctx, const struct dc_link *link)
{
}

void dm_helpers_dp_mst_clear_payload_allocation_table(struct dc_context *ctx, const struct dc_link *link)
{
}

/* Polls for the allocation change trigger the branch sends back. */
enum act_return_status dm_helpers_dp_mst_poll_for_allocation_change_trigger(struct dc_context *ctx,
                                                                           const struct dc_stream_state *stream)
{
    struct slate_dm_connector *connector = slate_dm_mst_stream_connector(stream);
    struct drm_dp_mst_topology_mgr *mgr;

    if (!connector)
        return ACT_FAILED;

    mgr = &connector->mst_root->mst_mgr;

    if (!mgr->mst_state || drm_dp_check_act_status(mgr))
        return ACT_FAILED;

    return ACT_SUCCESS;
}

/* Sends ALLOCATE_PAYLOAD for a stream DC just enabled. */
void dm_helpers_dp_mst_send_payload_allocation(struct dc_context *ctx, const struct dc_stream_state *stream)
{
    struct slate_dm_connector *connector = slate_dm_mst_stream_connector(stream);
    struct drm_dp_mst_topology_mgr *mgr;

    if (!connector)
        return;

    mgr = &connector->mst_root->mst_mgr;

#ifdef SLATE_DM_MST_API_VCPI
    drm_dp_update_payload_part2(mgr);
#else
    {
        struct drm_dp_mst_topology_state *mst_state = to_drm_dp_mst_topology_state(mgr->base.state);
        struct drm_dp_mst_atomic_payload *payload = drm_atomic_get_mst_payload_state(mst_state, connector->mst_port);

        if (!payload)
            return;

#ifdef SLATE_XTX_HAVE_MST_ADD_PAYLOAD_PART2_STATE
        drm_dp_add_payload_part2(mgr, mst_state->base.state, payload);
#else
        drm_dp_add_payload_part2(mgr, payload);
#endif
    }
#endif
}

/* Brings DRM's bookkeeping in line after DC removed a stream's payload. */
void dm_helpers_dp_mst_update_mst_mgr_for_deallocation(struct dc_context *ctx, const struct dc_stream_state *stream)
{
    struct slate_dm_connector *connector = slate_dm_mst_stream_connector(stream);
    struct drm_dp_mst_topology_mgr *mgr;

    if (!connector)
        return;

    mgr = &connector->mst_root->mst_mgr;

#if defined(SLATE_DM_MST_API_VCPI)
    drm_dp_update_payload_part2(mgr);
    drm_dp_mst_deallocate_vcpi(mgr, connector->mst_port);
#elif defined(SLATE_DM_MST_API_SPLIT_REMOVE)
    {
        struct drm_dp_mst_topology_state *mst_state = to_drm_dp_mst_topology_state(mgr->base.state);
        struct drm_dp_mst_atomic_payload *payload = drm_atomic_get_mst_payload_state(mst_state, connector->mst_port);
        struct drm_dp_mst_atomic_payload old_payload;

        if (!payload)
            return;

        slate_dm_mst_old_payload(mgr, mst_state, payload, &old_payload);
        drm_dp_remove_payload_part2(mgr, mst_state, &old_payload, payload);
    }
#endif
}

void dm_helpers_dp_mst_update_branch_bandwidth(struct dc_context *ctx, struct dc_link *link)
{
}

/* dm_helpers_dp_write_dsc_enable for a stream behind a hub: the decoder's AUX (and the
 * pass-through port's, when the hub forwards the compressed stream). */
bool slate_dm_mst_write_dsc_enable(const struct dc_stream_state *stream, bool enable)
{
    struct slate_dm_connector *connector = stream->dm_stream_context;
    u8 decode = enable ? SLATE_DM_DSC_DECODING : 0;
    bool done;

    if (!connector || !connector->dsc_aux)
        return false;

#ifdef SLATE_XTX_HAVE_MST_PASSTHROUGH_AUX
    if (enable && connector->mst_port->passthrough_aux) {
        u8 passthrough = SLATE_DM_DSC_PASSTHROUGH;

        drm_dp_dpcd_write(connector->mst_port->passthrough_aux, DP_DSC_ENABLE, &passthrough, 1);
    }
#endif

    done = drm_dp_dpcd_write(connector->dsc_aux, DP_DSC_ENABLE, &decode, 1) == 1;

#ifdef SLATE_XTX_HAVE_MST_PASSTHROUGH_AUX
    if (!enable && connector->mst_port->passthrough_aux) {
        u8 off = 0;

        drm_dp_dpcd_write(connector->mst_port->passthrough_aux, DP_DSC_ENABLE, &off, 1);
    }
#endif

    return done;
}
