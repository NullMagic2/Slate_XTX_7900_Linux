// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_connector
 * Purpose: one DRM connector and encoder per DC link (DP03): detection results,
 * EDID modes, FreeSync range (DP07) and the DC stream for a mode.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_connector.c (amdgpu_dm_connector_init_helper,
 * amdgpu_dm_update_connector_after_detect, amdgpu_dm_connector_get_modes,
 * amdgpu_dm_connector_mode_valid, create_stream_for_sink,
 * fill_stream_properties_from_drm_display_mode, amdgpu_dm_fill_audio_info,
 * update_stream_signal, amdgpu_dm_update_freesync_caps), Linux 7.4-rc6.
 * Architecture: dm_kms.c creates connectors at KMS attach and the display thread
 * detects links; DC reads the EDID through dm_helpers.c into the link's sink, and
 * this file turns that sink into DRM state. The FreeSync rule is Rust's.
 */

#include <linux/slab.h>

#include <drm/drm_atomic_helper.h>
#include <drm/drm_edid.h>
#include <drm/drm_modes.h>
#include <drm/drm_print.h>
#include <drm/drm_probe_helper.h>
#include <media/cec.h>
#include <media/cec-notifier.h>

#include "dm.h"
#include "dc_dsc.h"
#include "inc/core_types.h"
#include "inc/hw/link_encoder.h"
#include "modules/inc/mod_info_packet.h"

/* The TMDS clock above which DVI needs both links (update_stream_signal), in kHz. */
#define SLATE_DM_TMDS_MAX_PIXEL_CLOCK_KHZ 165000

/* Colour depth from the sink's EDID, capped at what the connector state asks for. */
enum dc_color_depth slate_dm_color_depth(const struct drm_connector *connector, bool y420, int requested_bpc)
{
    u8 bpc = connector->display_info.bpc ? connector->display_info.bpc : 8;

    if (y420) {
        u8 modes = connector->display_info.hdmi.y420_dc_modes;

        if (modes & DRM_EDID_YCBCR420_DC_48)
            bpc = 16;
        else if (modes & DRM_EDID_YCBCR420_DC_36)
            bpc = 12;
        else if (modes & DRM_EDID_YCBCR420_DC_30)
            bpc = 10;
        else
            bpc = 8;
    }

    if (requested_bpc > 0) {
        bpc = min_t(u8, bpc, requested_bpc);
        bpc -= bpc & 1;
    }

    switch (bpc) {
    case 6:
        return COLOR_DEPTH_666;
    case 10:
        return COLOR_DEPTH_101010;
    case 12:
        return COLOR_DEPTH_121212;
    case 14:
        return COLOR_DEPTH_141414;
    case 16:
        return COLOR_DEPTH_161616;
    default:
        return COLOR_DEPTH_888;
    }
}

/* As in adjust_colour_depth_from_display_info, fit the TMDS character
 * clock, including deep colour and subsampling. Slate uses TMDS, not FRL. */
static bool slate_dm_fit_hdmi(struct dc_crtc_timing *timing, const struct drm_display_info *info)
{
    u32 limit = info->hdmi.scdc.supported ? 600000 : 340000;
    u32 clock = timing->pix_clk_100hz / 10;
    int depth;

    if (info->max_tmds_clock > 0)
        limit = min_t(u32, limit, info->max_tmds_clock);
    if (timing->pixel_encoding == PIXEL_ENCODING_YCBCR420)
        clock /= 2;

    for (depth = timing->display_color_depth; depth >= COLOR_DEPTH_888; depth--) {
        if (depth != COLOR_DEPTH_141414 && clock * slate_dm_bpc(depth) <= limit * 8) {
            timing->display_color_depth = depth;
            return true;
        }
    }
    return false;
}

static enum dc_color_space slate_dm_color_space(const struct dc_crtc_timing *timing)
{
    if (timing->pixel_encoding != PIXEL_ENCODING_RGB)
        return timing->pix_clk_100hz > 270300 ? COLOR_SPACE_YCBCR709 : COLOR_SPACE_YCBCR601;

    return COLOR_SPACE_SRGB;
}

/* fill_stream_properties_from_drm_display_mode for a new stream (no old stream). */
static bool slate_dm_fill_timing(struct dc_stream_state *stream, const struct drm_display_mode *mode,
                                 struct drm_connector *connector, int requested_bpc)
{
    struct dc_crtc_timing *timing = &stream->timing;
    const struct drm_display_info *info = &connector->display_info;
    bool hdmi = stream->signal == SIGNAL_TYPE_HDMI_TYPE_A;
    bool y420 = drm_mode_is_420_only(info, mode);

    if (hdmi && y420 && !connector->ycbcr_420_allowed)
        return false;

    timing->h_border_left = 0;
    timing->h_border_right = 0;
    timing->v_border_top = 0;
    timing->v_border_bottom = 0;
    timing->pixel_encoding = y420 ? PIXEL_ENCODING_YCBCR420 : PIXEL_ENCODING_RGB;
    if (hdmi && !y420 && (info->color_formats & DRM_COLOR_FORMAT_YCBCR444))
        timing->pixel_encoding = PIXEL_ENCODING_YCBCR444;
    timing->timing_3d_format = TIMING_3D_FORMAT_NONE;
    timing->display_color_depth = slate_dm_color_depth(connector, y420, requested_bpc);
    timing->scan_type = SCANNING_TYPE_NODATA;
    timing->hdmi_vic = 0;
    timing->vic = drm_match_cea_mode(mode);
    timing->flags.HSYNC_POSITIVE_POLARITY = !!(mode->flags & DRM_MODE_FLAG_PHSYNC);
    timing->flags.VSYNC_POSITIVE_POLARITY = !!(mode->flags & DRM_MODE_FLAG_PVSYNC);
    timing->h_addressable = mode->crtc_hdisplay;
    timing->h_total = mode->crtc_htotal;
    timing->h_sync_width = mode->crtc_hsync_end - mode->crtc_hsync_start;
    timing->h_front_porch = mode->crtc_hsync_start - mode->crtc_hdisplay;
    timing->v_total = mode->crtc_vtotal;
    timing->v_addressable = mode->crtc_vdisplay;
    timing->v_front_porch = mode->crtc_vsync_start - mode->crtc_vdisplay;
    timing->v_sync_width = mode->crtc_vsync_end - mode->crtc_vsync_start;
    timing->pix_clk_100hz = mode->crtc_clock * 10;
    timing->aspect_ratio = (enum dc_aspect_ratio)mode->picture_aspect_ratio;

    if (hdmi) {
        struct hdmi_avi_infoframe avi = { 0 };
        struct hdmi_vendor_infoframe vendor = { 0 };

        if (!drm_hdmi_avi_infoframe_from_display_mode(&avi, connector, mode))
            timing->vic = avi.video_code;
        if (!drm_hdmi_vendor_infoframe_from_display_mode(&vendor, connector, mode))
            timing->hdmi_vic = vendor.vic;

        if (!slate_dm_fit_hdmi(timing, info)) {
            if (y420 || !connector->ycbcr_420_allowed || !drm_mode_is_420_also(info, mode))
                return false;
            timing->pixel_encoding = PIXEL_ENCODING_YCBCR420;
            timing->display_color_depth = slate_dm_color_depth(connector, true, requested_bpc);
            if (!slate_dm_fit_hdmi(timing, info))
                return false;
        }
    }

    stream->out_transfer_func.type = TF_TYPE_PREDEFINED;
    stream->out_transfer_func.tf = TRANSFER_FUNCTION_SRGB;
    stream->output_color_space = slate_dm_color_space(timing);
    return true;
}

/* update_dsc_caps and apply_dsc_policy_for_stream for a DP sink without a converter:
 * DC picks a DSC configuration when the link cannot carry the timing uncompressed
 * (DP02, the 4K at 240 Hz class of modes). Converters and HDMI FRL keep DSC off. */
static void slate_dm_apply_dsc(struct slate_dm_connector *connector, struct dc_stream_state *stream)
{
    struct dc_link *link = connector->link;
    struct dc_sink *sink = connector->sink;
    struct dsc_dec_dpcd_caps caps = { 0 };
    struct dc_dsc_config_options options = { 0 };
    struct dc *dc = connector->dm->dc;
    u32 link_kbps;

    stream->timing.flags.DSC = 0;

    if (sink->sink_signal != SIGNAL_TYPE_DISPLAY_PORT || link->dpcd_caps.dongle_type != DISPLAY_DONGLE_NONE ||
        !dc->res_pool->dscs[0])
        return;

    if (!dc_dsc_parse_dsc_dpcd(dc, link->dpcd_caps.dsc_caps.dsc_basic_caps.raw,
                               link->dpcd_caps.dsc_caps.dsc_branch_decoder_caps.raw, &caps) ||
        !caps.is_dsc_supported)
        return;

    dc_dsc_get_default_config_option(dc, &options);
#ifdef SLATE_XTX_HAVE_MAX_DSC_BPP
    options.max_target_bpp_limit_override_x16 = connector->base.display_info.max_dsc_bpp * 16;
#endif
    dc_dsc_policy_set_enable_dsc_when_not_needed(false);
    link_kbps = dc_link_bandwidth_kbps(link, dc_link_get_link_cap(link));

    if (dc_dsc_compute_config(dc->res_pool->dscs[0], &caps, &options, link_kbps, &stream->timing,
                              dc_link_get_highest_encoding_format(link), &stream->timing.dsc_cfg))
        stream->timing.flags.DSC = 1;
}

/* amdgpu_dm_fill_audio_info: DC programs the audio endpoint from these. */
static void slate_dm_fill_audio(struct audio_info *audio, const struct drm_connector *connector,
                                const struct dc_sink *sink)
{
    const struct dc_edid_caps *caps = &sink->edid_caps;
    int index;

    audio->manufacture_id = caps->manufacturer_id;
    audio->product_id = caps->product_id;
    strscpy(audio->display_name, caps->display_name, AUDIO_INFO_DISPLAY_NAME_SIZE_IN_CHARS);

    if (connector->display_info.cea_rev >= 3) {
        audio->mode_count = caps->audio_mode_count;

        for (index = 0; index < audio->mode_count; index++) {
            audio->modes[index].format_code = (enum audio_format_code)caps->audio_modes[index].format_code;
            audio->modes[index].channel_count = caps->audio_modes[index].channel_count;
            audio->modes[index].sample_rates.all = caps->audio_modes[index].sample_rate;
            audio->modes[index].sample_size = caps->audio_modes[index].sample_size;
        }
    }

    audio->flags.all = caps->speaker_flags;

    if (connector->latency_present[0]) {
        audio->video_latency = connector->video_latency[0];
        audio->audio_latency = connector->audio_latency[0];
    }
}

/* create_stream_for_sink without scaling: the stream runs the mode as given (or the
 * FreeSync video base), with HDMI format negotiation and DSC when the link needs it. */
struct dc_stream_state *slate_dm_create_stream(struct slate_dm_connector *connector,
                                               const struct drm_display_mode *drm_mode,
                                               const struct drm_connector_state *state)
{
    struct dc_stream_state *stream;
    struct drm_display_mode mode;
    int requested_bpc = state && state->max_requested_bpc ? state->max_requested_bpc : 8;

    if (!connector->sink)
        return NULL;

    /* A FreeSync video mode runs the base raster; the rate comes from VRR (fixed). */
    if (slate_dm_is_freesync_video_mode(connector, drm_mode))
        drm_mode_copy(&mode, &connector->fs_base);
    else
        drm_mode_copy(&mode, drm_mode);

    drm_mode_set_crtcinfo(&mode, 0);

    stream = dc_create_stream_for_sink(connector->sink);
    if (!stream)
        return NULL;

    stream->dm_stream_context = connector;
    stream->timing.flags.LTE_340MCSC_SCRAMBLE = connector->base.display_info.hdmi.scdc.scrambling.low_rates;
    if (!slate_dm_fill_timing(stream, &mode, &connector->base, requested_bpc)) {
        dc_stream_release(stream);
        return NULL;
    }

    stream->src.x = 0;
    stream->src.y = 0;
    stream->src.width = mode.hdisplay;
    stream->src.height = mode.vdisplay;
    stream->dst = stream->src;

    slate_dm_apply_dsc(connector, stream);
    slate_dm_fill_audio(&stream->audio_info, &connector->base, connector->sink);

    if (dc_is_dvi_signal(stream->signal)) {
        bool dual = connector->dm->dc->caps.dual_link_dvi &&
                    stream->timing.pix_clk_100hz / 10 > SLATE_DM_TMDS_MAX_PIXEL_CLOCK_KHZ &&
                    connector->sink->sink_signal != SIGNAL_TYPE_DVI_SINGLE_LINK;

        stream->signal = dual ? SIGNAL_TYPE_DVI_DUAL_LINK : SIGNAL_TYPE_DVI_SINGLE_LINK;
    }

    if (dc_is_hdmi_signal(stream->signal))
        mod_build_hf_vsif_infopacket(stream, &stream->vsp_infopacket, false, false);

    if (dc_is_dp_signal(stream->signal)) {
        stream->use_vsc_sdp_for_colorimetry =
            stream->link->dpcd_caps.dpcd_rev.raw >= 0x14 &&
            stream->link->dpcd_caps.dprx_feature.bits.VSC_SDP_COLORIMETRY_SUPPORTED &&
            !connector->sink->edid_caps.panel_patch.disable_colorimetry;
        mod_build_vsc_infopacket(stream, &stream->vsc_infopacket, stream->output_color_space,
                                 TRANSFER_FUNC_UNKNOWN);
    }

    return stream;
}

/* The CEC physical address from the sink's EDID: HDMI through the notifier, DP
 * through the AUX channel's CEC tunnel (hdmi_cec_set_edid, drm_dp_cec_attach). */
static void slate_dm_cec_set_edid(struct slate_dm_connector *connector)
{
    struct dc_sink *sink = connector->sink;

    if (!sink || !sink->dc_edid.length) {
        if (connector->cec)
            cec_notifier_phys_addr_invalidate(connector->cec);

        if (connector->dp_cec_registered)
            drm_dp_cec_unset_edid(&connector->aux);
        return;
    }

    if (connector->cec)
        cec_notifier_set_phys_addr(connector->cec,
                                   cec_get_edid_phys_addr(sink->dc_edid.raw_edid, sink->dc_edid.length, NULL));

    if (connector->dp_cec_registered)
        drm_dp_cec_set_edid(&connector->aux, (const struct edid *)sink->dc_edid.raw_edid);
}

/* amdgpu_dm_s3_handle_hdmi_cec (DP06): CEC loses its address across S3 and gets it
 * back from the re-detected sink. */
void slate_dm_cec_suspend(struct slate_dm *dm, bool suspend)
{
    int index;

    for (index = 0; index < dm->num_connectors; index++) {
        struct slate_dm_connector *connector = dm->connectors[index];

        if (!connector)
            continue;

        if (suspend && connector->cec)
            cec_notifier_phys_addr_invalidate(connector->cec);
        else if (!suspend)
            slate_dm_cec_set_edid(connector);
    }
}

/* amdgpu_dm_update_freesync_caps: the range comes from the AMD vendor block when the
 * EDID has one, else from its monitor range. DP sinks are capable when they accept
 * timings that ignore the MSA; HDMI sinks need FreeSync in the AMD block, or else the
 * HDMI Forum VRR range. Rust's rule decides the span (src/display/vrr.rs). Sinks behind
 * MST hubs are not capable, as upstream. */
void slate_dm_set_freesync_caps(struct slate_dm_connector *connector, const struct edid *edid,
                                enum signal_type signal)
{
    struct slate_display_amd_vsdb vsdb = { 0 };
    bool capable = false;
    bool has_vsdb;
    u32 bytes;

    connector->hdmi_vrr = false;
    connector->min_vfreq = 0;
    connector->max_vfreq = 0;

    if (!edid)
        goto out;

    bytes = (edid->extensions + 1) * EDID_LENGTH;
    has_vsdb = !slate_xtx_rust_display_amd_vsdb((const u8 *)edid, bytes, &vsdb);

    if (has_vsdb && vsdb.freesync) {
        connector->min_vfreq = vsdb.min_hz;
        connector->max_vfreq = vsdb.max_hz;
    } else if (!has_vsdb) {
        connector->min_vfreq = connector->base.display_info.monitor_range.min_vfreq;
        connector->max_vfreq = connector->base.display_info.monitor_range.max_vfreq;
    }

    if (signal == SIGNAL_TYPE_DISPLAY_PORT || signal == SIGNAL_TYPE_EDP) {
        capable = connector->link && connector->link->dpcd_caps.allow_invalid_MSA_timing_param &&
                  slate_xtx_rust_display_vrr_capable(connector->min_vfreq, connector->max_vfreq);
    } else if (dc_is_hdmi_signal(signal) && has_vsdb && vsdb.freesync) {
        capable = slate_xtx_rust_display_vrr_capable(connector->min_vfreq, connector->max_vfreq);
    }

    /* Without a FreeSync range, an HDMI sink may still declare HDMI Forum VRR. */
    if (!capable && dc_is_hdmi_signal(signal)) {
        u32 min_hz = 0;
        u32 max_hz = 0;

        if (!slate_xtx_rust_display_hdmi_vrr((const u8 *)edid, bytes, &min_hz, &max_hz)) {
            if (!max_hz)
                max_hz = connector->base.display_info.monitor_range.max_vfreq;

            if (slate_xtx_rust_display_vrr_capable(min_hz, max_hz)) {
                connector->min_vfreq = min_hz;
                connector->max_vfreq = max_hz;
                connector->hdmi_vrr = true;
                capable = true;
            }
        }
    }

out:
    connector->freesync_capable = capable;
    drm_connector_set_vrr_capable_property(&connector->base, capable);
}

/* amdgpu_dm_update_connector_after_detect: take the link's sink, publish its EDID
 * and FreeSync range. Runs on the display thread or at KMS attach. A link that
 * became an MST branch shows no sink here: its displays appear as MST connectors. */
void slate_dm_connector_update(struct slate_dm_connector *connector)
{
    struct drm_device *drm = connector->base.dev;
    struct dc_sink *sink = connector->link ? connector->link->local_sink : NULL;
    const struct edid *edid = NULL;

    if (slate_dm_mst_active(connector))
        sink = NULL;

    mutex_lock(&drm->mode_config.mutex);

    /* Atomic stream creation reads the sink under the connection lock.
     * Keep its reference valid across a concurrent hotplug update. */
    drm_modeset_lock(&drm->mode_config.connection_mutex, NULL);
    if (connector->sink != sink) {
        if (connector->sink)
            dc_sink_release(connector->sink);

        connector->sink = sink;

        if (sink)
            dc_sink_retain(sink);
    }

    connector->fs_base_valid = false;

    if (sink && sink->dc_edid.length)
        edid = (const struct edid *)sink->dc_edid.raw_edid;

    drm_connector_update_edid_property(&connector->base, edid);
    slate_dm_set_freesync_caps(connector, edid, sink ? sink->sink_signal : SIGNAL_TYPE_NONE);
    slate_dm_cec_set_edid(connector);
    connector->base.status = sink ? connector_status_connected : connector_status_disconnected;
    drm_modeset_unlock(&drm->mode_config.connection_mutex);

    mutex_unlock(&drm->mode_config.mutex);
}

static enum drm_connector_status slate_dm_connector_detect(struct drm_connector *base, bool force)
{
    struct slate_dm_connector *connector = to_slate_connector(base);

    return connector->sink ? connector_status_connected : connector_status_disconnected;
}

/* amdgpu_dm_get_highest_refresh_rate_mode: the preferred resolution at its highest
 * refresh, from the modes just probed; kept as the FreeSync video base. */
static bool slate_dm_find_fs_base(struct slate_dm_connector *connector)
{
    struct drm_display_mode *mode, *best = NULL;

    list_for_each_entry(mode, &connector->base.probed_modes, head) {
        if (mode->type & DRM_MODE_TYPE_PREFERRED) {
            best = mode;
            break;
        }
    }

    if (!best)
        best = list_first_entry_or_null(&connector->base.probed_modes, struct drm_display_mode, head);

    if (!best)
        return false;

    list_for_each_entry(mode, &connector->base.probed_modes, head) {
        if (mode->hdisplay == best->hdisplay && mode->vdisplay == best->vdisplay &&
            drm_mode_vrefresh(mode) > drm_mode_vrefresh(best))
            best = mode;
    }

    drm_mode_copy(&connector->fs_base, best);
    connector->fs_base_valid = true;
    return true;
}

static bool slate_dm_is_duplicate_mode(struct slate_dm_connector *connector, const struct drm_display_mode *mode)
{
    struct drm_display_mode *existing;

    list_for_each_entry(existing, &connector->base.probed_modes, head) {
        if (drm_mode_equal(existing, mode))
            return true;
    }

    return false;
}

/* add_fs_modes: the base raster at each standard video rate the range allows; Rust
 * picks the rates and the stretched vertical totals (src/display/vrr.rs). */
static int slate_dm_add_fs_modes(struct slate_dm_connector *connector)
{
    u32 vtotals[SLATE_XTX_DISPLAY_VIDEO_RATES];
    struct slate_display_raster raster;
    const struct drm_display_mode *base;
    u32 count, index;
    int added = 0;

    if (!slate_dm_freesync_video || !connector->freesync_capable || !slate_dm_find_fs_base(connector))
        return 0;

    base = &connector->fs_base;
    raster.clock_khz = base->clock;
    raster.htotal = base->htotal;
    raster.vdisplay = base->vdisplay;
    raster.vsync_start = base->vsync_start;
    raster.vsync_end = base->vsync_end;
    raster.vtotal = base->vtotal;
    count = slate_xtx_rust_display_fs_modes(&raster, connector->min_vfreq, connector->max_vfreq, vtotals);

    for (index = 0; index < count; index++) {
        struct drm_display_mode *mode = drm_mode_duplicate(connector->base.dev, base);
        u32 grow = vtotals[index] - base->vtotal;

        if (!mode)
            break;

        mode->vtotal += grow;
        mode->vsync_start += grow;
        mode->vsync_end += grow;
        mode->type &= ~DRM_MODE_TYPE_PREFERRED;
        mode->type |= DRM_MODE_TYPE_DRIVER;

        if (slate_dm_is_duplicate_mode(connector, mode)) {
            drm_mode_destroy(connector->base.dev, mode);
            continue;
        }

        drm_mode_probed_add(&connector->base, mode);
        added++;
    }

    return added;
}

/* amdgpu_dm_is_freesync_video_mode: the base raster with only the front porch grown. */
bool slate_dm_is_freesync_video_mode(struct slate_dm_connector *connector, const struct drm_display_mode *mode)
{
    const struct drm_display_mode *high = &connector->fs_base;
    int diff;

    if (!slate_dm_freesync_video || !connector->fs_base_valid || !mode)
        return false;

    diff = high->vtotal - mode->vtotal;

    return high->clock && high->clock == mode->clock && high->hdisplay == mode->hdisplay &&
           high->vdisplay == mode->vdisplay && high->hsync_start == mode->hsync_start &&
           high->hsync_end == mode->hsync_end && high->htotal == mode->htotal && high->hskew == mode->hskew &&
           high->vscan == mode->vscan && high->vsync_start - mode->vsync_start == diff &&
           high->vsync_end - mode->vsync_end == diff;
}

/* The modes of an EDID plus FreeSync video modes; with no EDID, the safe VGA list. */
int slate_dm_connector_get_modes_edid(struct slate_dm_connector *connector, const struct edid *edid)
{
    if (!edid)
        return drm_add_modes_noedid(&connector->base, 640, 480);

    drm_connector_update_edid_property(&connector->base, edid);
    return drm_add_edid_modes(&connector->base, (struct edid *)edid) + slate_dm_add_fs_modes(connector);
}

static int slate_dm_connector_get_modes(struct drm_connector *base)
{
    struct slate_dm_connector *connector = to_slate_connector(base);
    const struct edid *edid = NULL;

    if (connector->sink && connector->sink->dc_edid.length)
        edid = (const struct edid *)connector->sink->dc_edid.raw_edid;

    return slate_dm_connector_get_modes_edid(connector, edid);
}

/* amdgpu_dm_connector_mode_valid: a mode is offered only when DC validates a
 * stream for it on this link. */
/* The mode became const in the connector helper vtable after 5.15. */
#ifdef SLATE_XTX_HAVE_CONNECTOR_MODE_VALID_CONST
#define SLATE_DM_MODE_VALID_CONST const
#else
#define SLATE_DM_MODE_VALID_CONST
#endif

/* A mode is offered only when DC validates a stream for it on the link and, behind
 * an MST hub, the port has the bandwidth (dm_dp_mst_is_port_support_mode). */
enum drm_mode_status slate_dm_connector_mode_check(struct drm_connector *base, const struct drm_display_mode *mode)
{
    struct slate_dm_connector *connector = to_slate_connector(base);
    struct dc_stream_state *stream;
    enum drm_mode_status result;

    if (mode->flags & DRM_MODE_FLAG_INTERLACE || mode->flags & DRM_MODE_FLAG_DBLSCAN)
        return MODE_NO_INTERLACE;

    if (!connector->dm || !connector->dm->dc || !connector->sink)
        return MODE_ERROR;

    stream = slate_dm_create_stream(connector, mode, base->state);
    if (!stream)
        return MODE_ERROR;

    result = dc_validate_stream(connector->dm->dc, stream) == DC_OK ? MODE_OK : MODE_BAD;

    if (result == MODE_OK && connector->mst_port)
        result = slate_dm_mst_mode_fits(connector, stream);

    dc_stream_release(stream);
    return result;
}

static enum drm_mode_status slate_dm_connector_mode_valid(struct drm_connector *base,
                                                          SLATE_DM_MODE_VALID_CONST struct drm_display_mode *mode)
{
    return slate_dm_connector_mode_check(base, mode);
}

static struct drm_encoder *slate_dm_connector_best_encoder(struct drm_connector *base)
{
    return &to_slate_connector(base)->encoder;
}

/* The AUX channel's chardev and i2c bus appear with the connector, as upstream. */
static int slate_dm_connector_late_register(struct drm_connector *base)
{
    struct slate_dm_connector *connector = to_slate_connector(base);
    int error;

    if (!connector->aux.transfer || connector->aux_registered)
        return 0;

    error = drm_dp_aux_register(&connector->aux);
    if (error)
        return error;

    connector->aux_registered = true;

    /* DP CEC tunnelling over AUX, for sinks and adapters that offer it. */
    drm_dp_cec_register_connector(&connector->aux, base);
    connector->dp_cec_registered = true;
    slate_dm_cec_set_edid(connector);
    return 0;
}

static void slate_dm_connector_early_unregister(struct drm_connector *base)
{
    struct slate_dm_connector *connector = to_slate_connector(base);

    if (connector->dp_cec_registered)
        drm_dp_cec_unregister_connector(&connector->aux);

    if (connector->aux_registered)
        drm_dp_aux_unregister(&connector->aux);

    connector->dp_cec_registered = false;
    connector->aux_registered = false;
}

/* The display manager may be gone when the last DRM reference drops; everything
 * that pointed into DC was dropped at hw_fini (slate_dm_hw_fini). */
static void slate_dm_connector_destroy(struct drm_connector *base)
{
    struct slate_dm_connector *connector = to_slate_connector(base);

    if (connector->sink)
        dc_sink_release(connector->sink);

    if (connector->cec)
        cec_notifier_conn_unregister(connector->cec);

    slate_dm_mst_fini(connector);
    connector->cec = NULL;
    connector->sink = NULL;
    drm_connector_unregister(base);
    drm_connector_cleanup(base);
    kfree(connector);
}

/* amdgpu_dm_connector_funcs_reset and its duplicate and destroy: the state carries
 * the MST payload (pbn, slots) on top of DRM's. */
void slate_dm_connector_reset(struct drm_connector *connector)
{
    struct slate_dm_connector_state *state = kzalloc(sizeof(*state), GFP_KERNEL);

    if (connector->state)
        slate_dm_connector_destroy_state(connector, connector->state);

    connector->state = NULL;

    if (state) {
        state->base.max_requested_bpc = 8;
        __drm_atomic_helper_connector_reset(connector, &state->base);
    }
}

struct drm_connector_state *slate_dm_connector_duplicate_state(struct drm_connector *connector)
{
    struct slate_dm_connector_state *old = to_slate_connector_state(connector->state);
    struct slate_dm_connector_state *state = kmemdup(old, sizeof(*old), GFP_KERNEL);

    if (!state)
        return NULL;

    __drm_atomic_helper_connector_duplicate_state(connector, &state->base);
    return &state->base;
}

void slate_dm_connector_destroy_state(struct drm_connector *connector, struct drm_connector_state *state)
{
    __drm_atomic_helper_connector_destroy_state(state);
    kfree(to_slate_connector_state(state));
}

static const struct drm_connector_funcs slate_dm_connector_funcs = {
    .detect = slate_dm_connector_detect,
    .fill_modes = drm_helper_probe_single_connector_modes,
    .destroy = slate_dm_connector_destroy,
    .reset = slate_dm_connector_reset,
    .atomic_duplicate_state = slate_dm_connector_duplicate_state,
    .atomic_destroy_state = slate_dm_connector_destroy_state,
    .late_register = slate_dm_connector_late_register,
    .early_unregister = slate_dm_connector_early_unregister,
};

static const struct drm_connector_helper_funcs slate_dm_connector_helper_funcs = {
    .get_modes = slate_dm_connector_get_modes,
    .mode_valid = slate_dm_connector_mode_valid,
    .best_encoder = slate_dm_connector_best_encoder,
    .atomic_check = slate_dm_mst_root_check,
};

static const struct drm_encoder_funcs slate_dm_encoder_funcs = {
    .destroy = drm_encoder_cleanup,
};

static int slate_dm_connector_type(enum signal_type signal)
{
    switch (signal) {
    case SIGNAL_TYPE_DISPLAY_PORT:
    case SIGNAL_TYPE_DISPLAY_PORT_MST:
        return DRM_MODE_CONNECTOR_DisplayPort;
    case SIGNAL_TYPE_EDP:
        return DRM_MODE_CONNECTOR_eDP;
    case SIGNAL_TYPE_HDMI_TYPE_A:
    case SIGNAL_TYPE_HDMI_FRL:
        return DRM_MODE_CONNECTOR_HDMIA;
    case SIGNAL_TYPE_DVI_SINGLE_LINK:
    case SIGNAL_TYPE_DVI_DUAL_LINK:
        return DRM_MODE_CONNECTOR_DVID;
    default:
        return DRM_MODE_CONNECTOR_Unknown;
    }
}

/* amdgpu_dm_connector_init: connector, TMDS encoder (as amdgpu names every digital
 * one), the DDC paths and the properties compositors look for. */
int slate_dm_connector_init(struct slate_dm *dm, struct dc_link *link, int index)
{
    struct slate_dm_connector *connector;
    struct drm_device *drm = dm->drm;
    int type = slate_dm_connector_type(link->connector_signal);
    int error;

    connector = kzalloc(sizeof(*connector), GFP_KERNEL);
    if (!connector)
        return -ENOMEM;

    connector->dm = dm;
    connector->link = link;
    connector->audio_inst = -1;
    INIT_DELAYED_WORK(&connector->hdmi_work, slate_dm_hdmi_work);
    INIT_WORK(&connector->restore_work, slate_dm_restore_work);

    error = drm_encoder_init(drm, &connector->encoder, &slate_dm_encoder_funcs, DRM_MODE_ENCODER_TMDS, NULL);
    if (error) {
        kfree(connector);
        return error;
    }

    connector->encoder.possible_crtcs = GENMASK(dm->num_crtcs - 1, 0);

    error = drm_connector_init_with_ddc(drm, &connector->base, &slate_dm_connector_funcs, type, &connector->i2c);
    if (error) {
        drm_encoder_cleanup(&connector->encoder);
        kfree(connector);
        return error;
    }

    drm_connector_helper_add(&connector->base, &slate_dm_connector_helper_funcs);
    connector->base.polled = DRM_CONNECTOR_POLL_HPD;
    if (type == DRM_MODE_CONNECTOR_HDMIA && link->link_enc)
        connector->base.ycbcr_420_allowed = link->link_enc->features.hdmi_ycbcr420_supported;
    connector->base.interlace_allowed = false;
    connector->base.doublescan_allowed = false;
    drm_connector_attach_encoder(&connector->base, &connector->encoder);
    /* amdgpu_dm_connector_init_helper: max bpc writes the connector state, so the
     * reset helper allocates the initial state first. */
    slate_dm_connector_reset(&connector->base);
    if (!connector->base.state) {
        drm_connector_cleanup(&connector->base);
        drm_encoder_cleanup(&connector->encoder);
        kfree(connector);
        return -ENOMEM;
    }
    drm_connector_attach_max_bpc_property(&connector->base, 8, 16);
    drm_connector_attach_vrr_capable_property(&connector->base);

    /* amdgpu_dm_initialize_hdmi_connector: a CEC notifier for HDMI connectors. */
    if (type == DRM_MODE_CONNECTOR_HDMIA) {
        struct cec_connector_info info;

        cec_fill_conn_info_from_drm(&info, &connector->base);
        connector->cec = cec_notifier_conn_register(&dm->pdev->dev, NULL, &info);
        if (!connector->cec)
            drm_warn(drm, "connector %s: no CEC notifier\n", connector->base.name);
    }

    link->priv = connector;
    dm->connectors[index] = connector;

    error = slate_dm_ddc_init(connector);
    if (error)
        drm_warn(drm, "connector %s: DDC setup failed (%d)\n", connector->base.name, error);

    /* amdgpu_dm_initialize_dp_connector: every DP connector can lead to an MST hub. */
    if (type == DRM_MODE_CONNECTOR_DisplayPort && !error) {
        error = slate_dm_mst_init(connector);
        if (error)
            drm_warn(drm, "connector %s: no MST topology manager (%d)\n", connector->base.name, error);
    }

    return 0;
}

/* Every link's sink after detection, without a hotplug event (attach and resume). */
void slate_dm_connector_detect_all(struct slate_dm *dm)
{
    int index;

    for (index = 0; index < dm->num_connectors; index++) {
        if (dm->connectors[index])
            slate_dm_connector_update(dm->connectors[index]);
    }
}
