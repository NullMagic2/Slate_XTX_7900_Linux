/* SPDX-License-Identifier: MIT OR GPL-2.0-only */
/*
 * Module: kernel.dm.dm
 * Purpose: the display manager's types: one slate_dm per card, its CRTCs, planes and
 * connectors, and the functions the dm files share.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm.h, amdgpu_dm_crtc.h, amdgpu_dm_plane.h and
 * amdgpu_dm_connector.h, Linux 7.4-rc6, reduced to what Slate's DM keeps.
 * Architecture: kms_bridge.c creates a slate_dm when Rust's display block asks and
 * runs every lifecycle step on dm->wq; drm_bridge.c attaches the KMS objects before
 * drm_dev_register. DC sees the embedded amdgpu_device as its driver context.
 */

#ifndef SLATE_XTX_DM_H
#define SLATE_XTX_DM_H

#include <linux/completion.h>
#include <linux/firmware.h>
#include <linux/i2c.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/spinlock.h>
#include <linux/wait.h>
#include <linux/workqueue.h>

#include <drm/drm_atomic.h>
#include <drm/drm_connector.h>
#include <drm/drm_crtc.h>
#include <drm/drm_encoder.h>
#include <drm/drm_plane.h>
#include <drm/display/drm_dp_helper.h>
#ifdef SLATE_XTX_HAVE_DRM_DISPLAY_DIR
#include <drm/display/drm_dp_mst_helper.h>
#else
#include <drm/drm_dp_mst_helper.h>
#endif

#include "amdgpu.h"
#include "dc.h"
#include "dc_state.h"
#include "dmub/dmub_srv.h"
#include "modules/inc/mod_freesync.h"

#include "../bridge.h"

/* DCN 3.2 on Navi 31: four OTGs and pipes, up to six DIG links. */
#define SLATE_DM_MAX_CRTCS 4
#define SLATE_DM_FRAME_MASK 0x00ffffffu
#define SLATE_DM_MAX_LINKS 6

/* Overlay planes offered for MPO; DCN 3.2 reports two (dc->caps.max_slave_planes). */
#define SLATE_DM_MAX_OVERLAYS 3

/* Cursor size DCN 3.2 scans out (dc->caps.max_cursor_size). */
#define SLATE_DM_CURSOR_SIZE 256

/* Kinds the arena and the release callback use; mirror src/display/arena.rs. */
#define SLATE_DM_DC_STATE 1
#define SLATE_DM_DC_STREAM 2
#define SLATE_DM_DC_PLANE 3
#define SLATE_DM_DC_TRANSFER_FUNC 4
#define SLATE_DM_DC_SINK 5

struct slate_dm;
struct cec_notifier;
struct drm_audio_component;

struct slate_dm_crtc {
    struct drm_crtc base;
    /* Last committed mode, stable under dc_lock across reset and replay. */
    struct drm_display_mode replay_mode;
    struct slate_dm *dm;
    /* Timing generator assigned by DC, or -1 while the CRTC is off. */
    int otg_inst;
    /* Protected by drm->event_lock: the event of a flip DC accepted, sent on its IRQ. */
    struct drm_pending_vblank_event *event;
    bool flip_pending;
    u32 last_flip_vblank;
    /* DRM may already hold event_lock when it reads the frame counter.
     * Protect the programmed stream and its FreeSync state separately. */
    spinlock_t stream_lock;
    struct mod_vrr_params vrr_params;
    struct mod_freesync_config freesync_config;
    struct dc_stream_state *irq_stream;
    struct timing_generator *irq_tg;
};

struct slate_dm_crtc_state {
    struct drm_crtc_state base;
    /* The stream this CRTC scans out; the state holds one reference. */
    struct dc_stream_state *stream;
    struct mod_freesync_config freesync_config;
    bool vrr_supported;
    /* Colour management: a CRTC degamma LUT, or the implicit sRGB degamma legacy
     * gamma needs; both go to the planes' DPP degamma. */
    bool cm_has_degamma;
    bool cm_is_degamma_srgb;
};

struct slate_dm_plane_state {
    struct drm_plane_state base;
    /* The DC plane this plane state programs; the state holds one reference. */
    struct dc_plane_state *dc_state;
    /* MC address of the pinned framebuffer, valid between prepare_fb and cleanup_fb. */
    u64 address;
    bool pinned;
};

struct slate_dm_connector {
    struct drm_connector base;
    struct drm_encoder encoder;
    struct slate_dm *dm;
    struct dc_link *link;
    /* The sink detection found, with one reference held; NULL when unplugged. */
    struct dc_sink *sink;
    /* Only physical HDMI connectors use this work, on dm->wq. */
    struct delayed_work hdmi_work;
    /* A blocking modeset must leave dm->wq available for GPU recovery. */
    struct work_struct restore_work;
    struct i2c_adapter i2c;
    struct drm_dp_aux aux;
    bool i2c_registered;
    bool aux_registered;
    int min_vfreq;
    int max_vfreq;
    bool freesync_capable;
    /* The range came from the HDMI Forum VRR block, so VRR is signalled with VTEM. */
    bool hdmi_vrr;
    /* The highest-refresh mode FreeSync video modes stretch (freesync_vid_base). */
    struct drm_display_mode fs_base;
    bool fs_base_valid;
    /* HDMI CEC: the notifier a CEC adapter listens on; DP CEC lives on the AUX channel. */
    struct cec_notifier *cec;
    bool dp_cec_registered;
    /* The DC audio instance (HDA pin) this connector's stream uses, or -1. */
    int audio_inst;

    /* DP MST (dm_mst.c). A physical DP connector owns its link's topology manager;
     * a connector for a port behind a hub has mst_root and mst_port set, shares the
     * root's link and holds a remote sink. */
    struct drm_dp_mst_topology_mgr mst_mgr;
    bool mst_mgr_ready;
    bool mst_start_pending;
    struct mutex mst_msg_lock;
    struct slate_dm_connector *mst_root;
    struct drm_dp_mst_port *mst_port;
    /* The EDID read through the hub (kmalloc'd), and the AUX that takes DSC writes. */
    struct edid *mst_edid;
    struct drm_dp_aux *dsc_aux;
};

/* The connector state: MST payload size and slots, which 5.15's VCPI API needs at
 * commit; later kernels keep them in DRM's MST state as well. */
struct slate_dm_connector_state {
    struct drm_connector_state base;
    int pbn;
    int vcpi_slots;
};

struct slate_dm_atomic_state {
    struct drm_atomic_state base;
    /* The validated DC state of this commit, or NULL when only planes flipped. */
    struct dc_state *context;
};

struct slate_dm {
    /* DC casts dc_context.driver_context to this; it stays first. */
    struct amdgpu_device adev;
    struct cgs_device cgs;
    struct slate_xtx_display_setup setup;
    struct pci_dev *pdev;
    struct drm_device *drm;
    void __iomem *mmio;
    resource_size_t mmio_bytes;
    void __iomem *vram;
    resource_size_t vram_bytes;
    const struct firmware *dmub_fw;
    const u8 *bios;
    u32 bios_size;

    struct dc *dc;
    struct dmub_srv *dmub_srv;
    struct dmub_srv_fb_info *dmub_fb_info;
    u64 dmub_fb_offset;
    bool dmub_fb_allocated;
    struct mod_freesync *freesync;

    /* Serialises every call into DC, as amdgpu_dm's dc_lock. */
    struct mutex dc_lock;
    /* The display thread: lifecycle steps and hotplug run here, one at a time. */
    struct workqueue_struct *wq;
    /* A reset froze the display; commits wait on thaw until replay or loss. */
    wait_queue_head_t thaw;
    bool frozen;
    bool lost;
    bool hw_ready;

    struct slate_dm_crtc *crtcs[SLATE_DM_MAX_CRTCS];
    int num_crtcs;
    struct slate_dm_connector *connectors[SLATE_DM_MAX_LINKS];
    int num_connectors;

    /* DP MST: one encoder per CRTC that streams behind a hub use (fake MST encoders). */
    struct drm_encoder mst_encoders[SLATE_DM_MAX_CRTCS];
    bool mst_encoders_ready;
    /* MST managers boot detection found start here, once DRM is registered. */
    struct work_struct mst_start_work;
    /* The fbdev console starts here after registration (kms_bridge.c). */
    struct work_struct fbdev_work;

    /* Interrupt sources DC has enabled, so a freeze can restore them (dm_irq.c). */
    spinlock_t irq_lock;
    bool restore_enabled; /* Under irq_lock, from registration to unplug. */
    bool irq_enabled[DAL_IRQ_SOURCES_NUMBER];

    /* The HDA audio component bound to this card (dm_audio.c), under audio_lock. */
    struct drm_audio_component *audio_component;
    struct mutex audio_lock;
    bool audio_registered;

    /* Power gets each commit's outputs from deferred work, retried while busy. */
    struct delayed_work power_work;
    /* Committed values only. No borrowed DRM state survives commit_hw_done. */
    struct slate_display_output_timing timings[SLATE_DM_MAX_CRTCS];

    /* Hotplug work: bits are link indices whose HPD or HPD RX fired. */
    struct work_struct hotplug_work;
    unsigned long hdmi_ready;
    unsigned long hpd_pending;
    unsigned long hpd_rx_pending;

    /* Persistent per-commit scratch under dc_lock: zero allocations on flips or live color updates. */
    struct slate_dm_commit_scratch *commit_scratch;
};

static inline struct slate_dm *slate_dm_from_ctx(const struct dc_context *ctx)
{
    return container_of((struct amdgpu_device *)ctx->driver_context, struct slate_dm, adev);
}

#define to_slate_crtc(crtc) container_of(crtc, struct slate_dm_crtc, base)
#define to_slate_crtc_state(state) container_of(state, struct slate_dm_crtc_state, base)
#define to_slate_plane_state(state) container_of(state, struct slate_dm_plane_state, base)
#define to_slate_connector(connector) container_of(connector, struct slate_dm_connector, base)
#define to_slate_connector_state(state) container_of(state, struct slate_dm_connector_state, base)
#define to_slate_atomic_state(state) container_of(state, struct slate_dm_atomic_state, base)

/* dm_kms.c: lifecycle steps, the KMS objects and atomic modesetting. */
int slate_dm_hw_init(struct slate_dm *dm, u32 gb_addr_config);
void slate_dm_hw_fini(struct slate_dm *dm);
int slate_dm_suspend(struct slate_dm *dm, u64 *saved);
int slate_dm_resume(struct slate_dm *dm, u64 saved);
int slate_dm_freeze(struct slate_dm *dm, u64 *copy);
int slate_dm_replay(struct slate_dm *dm, u64 copy);
void slate_dm_hold_static(struct slate_dm *dm);
int slate_dm_kms_init(struct slate_dm *dm, struct drm_device *drm);
void slate_dm_detect_boot(struct slate_dm *dm);

/* kms_bridge.c: the freesync_video module parameter (amdgpu's, default off). */
extern unsigned int slate_dm_freesync_video;

/* dm_connector.c: FreeSync video modes (DP07). */
bool slate_dm_is_freesync_video_mode(struct slate_dm_connector *connector, const struct drm_display_mode *mode);
void slate_dm_cec_suspend(struct slate_dm *dm, bool suspend);

/* kms_bridge.c: the manager of a device, by its Rust cookie. */
struct slate_dm *slate_dm_lookup(u64 cookie);
struct slate_dm *slate_dm_lookup_device(struct device *device);

/* dm_audio.c: the HDMI and DP audio component. */
int slate_dm_audio_init(struct slate_dm *dm);
void slate_dm_audio_fini(struct slate_dm *dm);
void slate_dm_commit_audio(struct slate_dm *dm, struct drm_atomic_state *state);
void slate_dm_report_timings(struct slate_dm *dm);

/* dm_dmub.c: the DMUB service and its windows. */
int slate_dm_dmub_sw_init(struct slate_dm *dm);
void slate_dm_dmub_sw_fini(struct slate_dm *dm);
int slate_dm_dmub_hw_init(struct slate_dm *dm);
void slate_dm_dmub_outbox(struct slate_dm *dm);

/* dm_irq.c: interrupt sources and hotplug. */
void slate_dm_irq(struct slate_dm *dm, u32 src_id, u32 context);
bool slate_dm_irq_set(struct slate_dm *dm, enum dc_irq_source source, bool enable);
void slate_dm_flip_done(struct slate_dm *dm, struct slate_dm_crtc *crtc);
void slate_dm_irq_suspend(struct slate_dm *dm);
void slate_dm_irq_resume(struct slate_dm *dm, bool late);
void slate_dm_hpd_init(struct slate_dm *dm);
void slate_dm_hotplug_work(struct work_struct *work);
void slate_dm_hdmi_work(struct work_struct *work);
void slate_dm_restore_work(struct work_struct *work);
void slate_dm_set_irq_stream(struct slate_dm_crtc *crtc, struct dc_stream_state *stream);

/* dm_connector.c: links, sinks and streams. */
int slate_dm_connector_init(struct slate_dm *dm, struct dc_link *link, int index);
void slate_dm_connector_update(struct slate_dm_connector *connector);
struct dc_stream_state *slate_dm_create_stream(struct slate_dm_connector *connector,
                                               const struct drm_display_mode *mode,
                                               const struct drm_connector_state *state);
void slate_dm_connector_detect_all(struct slate_dm *dm);

/* dm_plane.c: primary and cursor planes. */
const struct drm_format_info *slate_dm_format_info(u32 format, u64 modifier);
u64 slate_dm_legacy_modifier(const struct slate_dm *dm, u64 tiling, bool retile);
struct drm_plane *slate_dm_plane_create(struct slate_dm *dm, enum drm_plane_type type, u32 possible_crtcs);
void slate_dm_fill_plane_addr(const struct drm_framebuffer *fb, u64 fb_addr, struct dc_plane_address *addr);
int slate_dm_fill_plane_info(struct slate_dm *dm, const struct slate_dm_plane_state *state,
                             const struct slate_dm_crtc_state *crtc, struct dc_plane_info *info,
                             struct dc_scaling_info *scaling, struct dc_transfer_func *in_tf);
int slate_dm_fill_plane(struct slate_dm *dm, struct slate_dm_plane_state *state, struct dc_plane_state *plane,
                        const struct slate_dm_crtc_state *crtc);

/* dm_color.c: degamma, CTM and gamma. */
void slate_dm_color_init(void);
int slate_dm_color_verify(const struct drm_crtc_state *state);
void slate_dm_color_classify_crtc(struct slate_dm_crtc_state *state);
int slate_dm_color_build_crtc(struct slate_dm_crtc_state *state, struct dc_transfer_func *out_tf,
                              struct colorspace_transform *gamut_remap);
int slate_dm_color_update_crtc(struct slate_dm_crtc_state *state);
int slate_dm_color_build_plane_tf(const struct slate_dm_crtc_state *crtc, struct dc_color_caps *caps,
                                  struct dc_transfer_func *in_tf);
int slate_dm_color_update_plane(const struct slate_dm_crtc_state *crtc, struct dc_plane_state *plane);
void slate_dm_cursor_update(struct slate_dm *dm, struct drm_plane *plane, struct drm_plane_state *old_state);

/* dm_state.c: subclassed DRM states and the validation arena. */
struct drm_atomic_state *slate_dm_atomic_state_alloc(struct drm_device *drm);
void slate_dm_atomic_state_clear(struct drm_atomic_state *state);
void slate_dm_atomic_state_free(struct drm_atomic_state *state);
extern const struct drm_crtc_funcs slate_dm_crtc_funcs;
int slate_dm_arena_begin(struct slate_dm *dm);
int slate_dm_arena_hold(struct slate_dm *dm, int arena, u32 kind, void *object);
void slate_dm_arena_end(struct slate_dm *dm, int arena);
void slate_dm_release_dc_object(u32 kind, void *object);

/* dm_connector.c: the subclassed connector state. */
void slate_dm_connector_reset(struct drm_connector *connector);
struct drm_connector_state *slate_dm_connector_duplicate_state(struct drm_connector *connector);
void slate_dm_connector_destroy_state(struct drm_connector *connector, struct drm_connector_state *state);
enum dc_color_depth slate_dm_color_depth(const struct drm_connector *connector, bool y420, int requested_bpc);
u32 slate_dm_bpc(enum dc_color_depth depth);
void slate_dm_set_freesync_caps(struct slate_dm_connector *connector, const struct edid *edid,
                                enum signal_type signal);
enum drm_mode_status slate_dm_connector_mode_check(struct drm_connector *connector,
                                                   const struct drm_display_mode *mode);
int slate_dm_connector_get_modes_edid(struct slate_dm_connector *connector, const struct edid *edid);

/* dm_mst.c: DisplayPort MST topology managers, their connectors and bandwidth. */
int slate_dm_mst_init(struct slate_dm_connector *connector);
void slate_dm_mst_fini(struct slate_dm_connector *connector);
int slate_dm_mst_encoders_init(struct slate_dm *dm);
bool slate_dm_mst_active(const struct slate_dm_connector *connector);
bool slate_dm_mst_handle_irq(struct slate_dm_connector *connector);
enum drm_mode_status slate_dm_mst_mode_fits(struct slate_dm_connector *connector, struct dc_stream_state *stream);
void slate_dm_mst_start_work(struct work_struct *work);
void slate_dm_mst_suspend(struct slate_dm *dm);
void slate_dm_mst_resume(struct slate_dm *dm);
void slate_dm_mst_teardown(struct slate_dm *dm);
int slate_dm_mst_root_check(struct drm_connector *connector, struct drm_atomic_state *state);
int slate_dm_mst_add_affected(struct slate_dm *dm, struct drm_atomic_state *state);
int slate_dm_mst_check(struct slate_dm *dm, struct drm_atomic_state *state);
int slate_dm_mst_setup_commit(struct drm_atomic_state *state);
void slate_dm_mst_wait_for_dependencies(struct drm_atomic_state *state);
bool slate_dm_mst_write_dsc_enable(const struct dc_stream_state *stream, bool enable);

/* dm_helpers.c: DDC, AUX and the EDID. */
int slate_dm_ddc_init(struct slate_dm_connector *connector);
void slate_dm_ddc_fini(struct slate_dm_connector *connector);

#endif
