"""Verify live KMS colour, CTM, DCC flip and opacity commits never alias live DC state."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
color_c = (root / "kernel/dm/dm_color.c").read_text()
plane_c = (root / "kernel/dm/dm_plane.c").read_text()
kms_c = (root / "kernel/dm/dm_kms.c").read_text()

assert "dm_state->context && modeset_needed" in kms_c
assert "slate_dm_color_init();" in kms_c

color_body = color_c[color_c.index("#define SLATE_DM_LUT_ENTRIES"):]
plane_body = plane_c[plane_c.index("static int slate_dm_fill_tiling_attrs("):plane_c.index("struct slate_dm_plane {")]
scratch_body = kms_c[kms_c.index("struct slate_dm_surface {"):kms_c.index("/* drm_device.dev_private")]
kms_body = scratch_body + "\n" + kms_c[kms_c.index("static bool slate_dm_fill_surface("):kms_c.index("static bool slate_dm_crtc_has_plane_update(")]

program = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;

#define BIT_ULL(n) (1ULL << (n))
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define GFP_KERNEL 0
static int scratch_allocs;
static void *test_kvzalloc(size_t sz) { scratch_allocs++; return calloc(1, sz); }
#define kvzalloc(sz, f) test_kvzalloc((sz))
#define kvfree(p) free(p)
#define kzalloc(sz, f) calloc(1, (sz))
#define kfree(p) free(p)
#define lower_32_bits(v) ((u32)((u64)(v) & 0xffffffffULL))
#define upper_32_bits(v) ((u32)((u64)(v) >> 32))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define ilog2(x) (31 - __builtin_clz(x))
#define ktime_get() 42000ULL
#define ktime_to_us(t) (t)

#define MAX_SURFACES 4
#define DRM_PLANE_TYPE_PRIMARY 1
#define DRM_PLANE_TYPE_CURSOR 2
#define DRM_MODE_BLEND_PREMULTI 0
#define DRM_MODE_BLEND_COVERAGE 1
#define DRM_MODE_BLEND_PIXEL_NONE 2
#define DRM_FORMAT_MOD_LINEAR 0ULL
#define DRM_FORMAT_MOD_INVALID 0x00ffffffffffffffULL
#define AMD_FMT_MOD_TILE_VER_GFX11 4
#define AMD_FMT_MOD_TILE_GFX9_4K_D_X 22
#define IS_AMD_FMT_MOD(m) (((m) >> 56) == 0x02)
#define AMD_FMT_MOD_TILE_VERSION_SHIFT 0
#define AMD_FMT_MOD_TILE_VERSION_MASK 0xff
#define AMD_FMT_MOD_TILE_SHIFT 8
#define AMD_FMT_MOD_TILE_MASK 0x1f
#define AMD_FMT_MOD_DCC_SHIFT 13
#define AMD_FMT_MOD_DCC_MASK 0x1
#define AMD_FMT_MOD_DCC_RETILE_SHIFT 14
#define AMD_FMT_MOD_DCC_RETILE_MASK 0x1
#define AMD_FMT_MOD_DCC_PIPE_ALIGN_SHIFT 15
#define AMD_FMT_MOD_DCC_PIPE_ALIGN_MASK 0x1
#define AMD_FMT_MOD_DCC_INDEPENDENT_64B_SHIFT 16
#define AMD_FMT_MOD_DCC_INDEPENDENT_64B_MASK 0x1
#define AMD_FMT_MOD_DCC_INDEPENDENT_128B_SHIFT 17
#define AMD_FMT_MOD_DCC_INDEPENDENT_128B_MASK 0x1
#define AMD_FMT_MOD_PIPE_XOR_BITS_SHIFT 21
#define AMD_FMT_MOD_PIPE_XOR_BITS_MASK 0x7
#define AMD_FMT_MOD_PACKERS_SHIFT 27
#define AMD_FMT_MOD_PACKERS_MASK 0x7
#define AMD_FMT_MOD_GET(field, value) \
    (((value) >> AMD_FMT_MOD_##field##_SHIFT) & AMD_FMT_MOD_##field##_MASK)

struct fixed31_32 { s64 value; };
static const struct fixed31_32 dc_fixpt_zero = { 0 };
static struct fixed31_32 dc_fixpt_from_int(int v) { return (struct fixed31_32){ (s64)v << 32 }; }
static struct fixed31_32 dc_fixpt_from_fraction(s64 n, s64 d) { return (struct fixed31_32){ (n << 32) / d }; }

struct drm_color_lut { u16 red, green, blue, reserved; };
struct drm_color_ctm { u64 matrix[9]; };
struct drm_property_blob { void *data; size_t length; };
static size_t drm_color_lut_size(const struct drm_property_blob *b) {
    return b->length / sizeof(struct drm_color_lut);
}
static u32 drm_color_lut_extract(u32 user_input, int bit_precision) {
    (void)bit_precision;
    return user_input;
}

enum dc_transfer_func_type { TF_TYPE_PREDEFINED = 0, TF_TYPE_DISTRIBUTED_POINTS = 1, TF_TYPE_BYPASS = 2 };
enum dc_transfer_func_predefined { TRANSFER_FUNCTION_SRGB = 0, TRANSFER_FUNCTION_LINEAR = 1 };
enum dc_gamma_type { GAMMA_RGB_256 = 0, GAMMA_CUSTOM = 1 };
enum surface_pixel_format {
    SURFACE_PIXEL_FORMAT_GRPH_ARGB8888 = 1,
    SURFACE_PIXEL_FORMAT_VIDEO_BEGIN = 16,
};
enum dc_rotation_angle { ROTATION_ANGLE_0 = 0, ROTATION_ANGLE_180 = 2 };
enum dc_scan_direction { SCAN_DIRECTION_HORIZONTAL = 1, SCAN_DIRECTION_VERTICAL = 2 };
enum plane_stereo_format { PLANE_STEREO_FORMAT_NONE = 0 };
enum dc_color_space { COLOR_SPACE_SRGB = 1 };
enum dc_plane_addr_type { PLN_ADDR_TYPE_GRAPHICS = 0 };
enum dc_gfx_version { DcGfxVersion9 = 1 };
enum hubp_ind_block_size {
    hubp_ind_block_unconstrained = 0,
    hubp_ind_block_64b = 1,
    hubp_ind_block_128b = 2,
    hubp_ind_block_64b_no_128bcl = 3,
};

struct dc_transfer_func_distributed_points {
    struct fixed31_32 red[16];
    struct fixed31_32 green[16];
    struct fixed31_32 blue[16];
};
struct dc_transfer_func {
    enum dc_transfer_func_type type;
    enum dc_transfer_func_predefined tf;
    u32 sdr_ref_white_level;
    struct dc_transfer_func_distributed_points tf_pts;
};
struct colorspace_transform {
    struct fixed31_32 matrix[12];
    bool enable_remap;
};
struct dc_csc_transform {
    u16 matrix[12];
    bool enable_adjustment;
};
struct dc_gamma_entries {
    struct fixed31_32 red[4096];
    struct fixed31_32 green[4096];
    struct fixed31_32 blue[4096];
};
struct dc_gamma {
    enum dc_gamma_type type;
    u32 num_entries;
    struct dc_gamma_entries entries;
};
struct calculate_buffer { int buffer_index; };
struct dc_color_caps { int dpp_dgam; };
struct dc_caps { struct dc_color_caps color; };
struct dc_dcc_surface_param {
    struct { int width, height; } surface_size;
    enum surface_pixel_format format;
    u32 swizzle_mode;
    enum dc_scan_direction scan;
};
struct dc_surface_dcc_cap {
    struct { struct { bool independent_64b_blks; } rgb; } grph;
    bool capable;
};
struct dc;
struct dc_cap_funcs {
    bool (*get_dcc_compression_cap)(const struct dc *dc, const struct dc_dcc_surface_param *in,
                                    struct dc_surface_dcc_cap *out);
};
struct dc {
    struct dc_caps caps;
    struct dc_cap_funcs cap_funcs;
    bool optimized_required;
};
struct dc_context { struct dc *dc; };
static int dcc_cap_calls;
static bool stub_dcc_capable = true;
static bool stub_dcc_require_64b;
static bool stub_get_dcc_cap(const struct dc *dc, const struct dc_dcc_surface_param *in,
                             struct dc_surface_dcc_cap *out)
{
    (void)dc;
    assert(in->surface_size.width > 0 && in->surface_size.height > 0);
    assert(in->scan == SCAN_DIRECTION_HORIZONTAL);
    dcc_cap_calls++;
    out->capable = stub_dcc_capable;
    out->grph.rgb.independent_64b_blks = stub_dcc_require_64b;
    return true;
}
static int post_update_calls;
static void dc_post_update_surfaces_to_stream(struct dc *dc)
{
    assert(dc->optimized_required);
    dc->optimized_required = false;
    post_update_calls++;
}

static int x_points_init_calls;
static void setup_x_points_distribution(void) { x_points_init_calls++; }
static struct dc_gamma *dc_create_gamma(void) { return calloc(1, sizeof(struct dc_gamma)); }
static void dc_gamma_release(struct dc_gamma **g) { free(*g); *g = NULL; }
static bool mod_color_calculate_regamma_params(struct dc_transfer_func *tf, const struct dc_gamma *g,
                                               bool map, bool srgb, const void *hdr, struct calculate_buffer *buf)
{
    assert(x_points_init_calls > 0);
    (void)map; (void)srgb; (void)hdr; (void)buf;
    tf->tf_pts.red[0] = g->entries.red[g->num_entries - 1];
    tf->tf_pts.green[0] = g->entries.green[g->num_entries - 1];
    tf->tf_pts.blue[0] = g->entries.blue[g->num_entries - 1];
    return true;
}
static bool mod_color_calculate_degamma_params(struct dc_color_caps *caps, struct dc_transfer_func *tf,
                                               const struct dc_gamma *g, bool map)
{
    assert(x_points_init_calls > 0);
    assert(caps != NULL);
    (void)map;
    tf->tf_pts.red[0] = g->entries.red[g->num_entries - 1];
    tf->tf_pts.green[0] = g->entries.green[g->num_entries - 1];
    tf->tf_pts.blue[0] = g->entries.blue[g->num_entries - 1];
    return true;
}

struct rect { int x, y, width, height; };
struct dc_plane_address {
    enum dc_plane_addr_type type;
    struct {
        struct { u32 low_part, high_part; } addr;
        struct { u32 low_part, high_part; } meta_addr;
    } grph;
};
struct plane_size {
    struct { int width, height; } surface_size;
    int surface_pitch;
};
struct dc_tiling_info {
    enum dc_gfx_version gfxversion;
    struct {
        u32 num_pipes, pipe_interleave, num_shader_engines, max_compressed_frags;
        u32 num_rb_per_se, num_pkrs, shaderEnable, swizzle, pipe_aligned;
    } gfx9;
};
struct dc_plane_dcc_param {
    u32 enable, meta_pitch;
    bool independent_64b_blks;
    enum hubp_ind_block_size dcc_ind_blk;
};
struct dc_plane_info {
    struct plane_size plane_size;
    struct dc_tiling_info tiling_info;
    struct dc_plane_dcc_param dcc;
    enum surface_pixel_format format;
    enum dc_rotation_angle rotation;
    enum plane_stereo_format stereo_format;
    enum dc_color_space color_space;
    bool horizontal_mirror, visible, per_pixel_alpha, pre_multiplied_alpha, global_alpha;
    u32 global_alpha_value, layer_index;
};
struct dc_scaling_info { struct rect src_rect, dst_rect, clip_rect; };
struct dc_flip_addrs { struct dc_plane_address address; u64 flip_timestamp_in_us; bool flip_immediate; };

struct dc_plane_state {
    struct dc_context *ctx;
    struct dc_plane_address address;
    struct plane_size plane_size;
    struct dc_tiling_info tiling_info;
    struct dc_plane_dcc_param dcc;
    enum surface_pixel_format format;
    enum dc_rotation_angle rotation;
    enum plane_stereo_format stereo_format;
    enum dc_color_space color_space;
    bool horizontal_mirror, visible, per_pixel_alpha, pre_multiplied_alpha, global_alpha;
    u32 global_alpha_value, layer_index;
    struct rect src_rect, dst_rect, clip_rect;
    struct dc_transfer_func in_transfer_func;
    struct colorspace_transform gamut_remap_matrix;
    struct dc_csc_transform input_csc_color_matrix;
};
struct dc_stream_state {
    struct dc_context *ctx;
    struct dc_transfer_func out_transfer_func;
    struct colorspace_transform gamut_remap_matrix;
    struct dc_csc_transform csc_color_matrix;
};
struct dc_surface_update {
    struct dc_plane_state *surface;
    struct dc_flip_addrs *flip_addr;
    struct dc_scaling_info *scaling_info;
    struct dc_plane_info *plane_info;
    struct dc_transfer_func *in_transfer_func;
};
struct dc_stream_update {
    struct dc_stream_state *stream;
    struct dc_transfer_func *out_transfer_func;
    struct colorspace_transform *gamut_remap;
};

struct drm_format_info { u32 format; u8 cpp[1]; bool has_alpha; };
struct drm_framebuffer {
    const struct drm_format_info *format;
    u64 modifier;
    u32 width, height, pitches[2], offsets[2];
};
struct drm_crtc_state {
    u32 plane_mask;
    bool color_mgmt_changed;
    bool async_flip;
    struct drm_property_blob *degamma_lut;
    struct drm_property_blob *gamma_lut;
    struct drm_property_blob *ctm;
};
struct slate_dm_crtc_state {
    struct drm_crtc_state base;
    struct dc_stream_state *stream;
    bool cm_has_degamma;
    bool cm_is_degamma_srgb;
};
struct drm_plane_state {
    struct drm_framebuffer *fb;
    struct drm_crtc *crtc;
    bool visible;
    u16 alpha, pixel_blend_mode;
    u32 normalized_zpos, src_x, src_y, src_w, src_h;
    int crtc_x, crtc_y;
    u32 crtc_w, crtc_h;
};
struct slate_dm_plane_state {
    struct drm_plane_state base;
    struct dc_plane_state *dc_state;
    u64 address;
};
struct drm_plane { int type; struct drm_plane_state *state; };
struct drm_device { struct drm_plane *planes[2]; };
struct slate_dm_crtc { int dummy; };
struct drm_crtc { struct drm_device *dev; struct drm_plane *primary; struct slate_dm_crtc impl; };
struct slate_dm_commit_scratch;
struct slate_dm {
    struct dc *dc;
    struct slate_dm_commit_scratch *commit_scratch;
    struct {
        struct {
            u32 num_pipes, pipe_interleave, num_se, max_compress_frags, num_rb_per_se, num_pkrs;
        } tiling;
    } setup;
};

#define to_slate_plane_state(p) ((struct slate_dm_plane_state *)(p))
#define to_slate_crtc(c) (&(c)->impl)
#define drm_for_each_plane_mask(plane, dev, mask) \
    for (int _pi = 0; _pi < 2 && ((plane) = (dev)->planes[_pi], 1); ++_pi) \
        if ((mask) & (1u << _pi))

static int slate_dm_surface_format(u32 fourcc, enum surface_pixel_format *out) {
    (void)fourcc;
    *out = SURFACE_PIXEL_FORMAT_GRPH_ARGB8888;
    return 0;
}
static bool slate_dm_arm_flip(struct slate_dm *dm, struct drm_crtc *c, struct drm_crtc_state *s) {
    (void)dm; (void)c; (void)s;
    return true;
}
static void slate_dm_flip_done(struct slate_dm *dm, struct slate_dm_crtc *c) {
    (void)dm; (void)c;
}

static int dc_updates_seen;
static bool last_flip_immediate;
static bool expect_live_unchanged_before_dc;
static enum dc_transfer_func_type expected_old_out_type;
static u32 expected_old_alpha;

/* Enforce FORTIFY_SOURCE non-overlapping memcpy contract (dst != src) and prove DC sees
 * untouched live stream/plane state before copying updates across. */
static void strict_memcpy(void *dst, const void *src, size_t len) {
    uintptr_t d = (uintptr_t)dst;
    uintptr_t s = (uintptr_t)src;
    assert(d + len <= s || s + len <= d);
    memcpy(dst, src, len);
}

static bool dc_update_planes_and_stream(struct dc *dc, struct dc_surface_update *srf_updates,
                                        int surface_count, struct dc_stream_state *stream,
                                        struct dc_stream_update *stream_update)
{
    (void)dc;
    assert(surface_count == 1);
    dc_updates_seen++;

    if (expect_live_unchanged_before_dc) {
        assert(stream->out_transfer_func.type == expected_old_out_type);
        assert(srf_updates[0].surface->global_alpha_value == expected_old_alpha);
    }

    if (stream_update) {
        assert(stream_update->stream == stream);
        if (stream_update->out_transfer_func) {
            assert(stream_update->out_transfer_func != &stream->out_transfer_func);
            stream->out_transfer_func.type = stream_update->out_transfer_func->type;
            stream->out_transfer_func.tf = stream_update->out_transfer_func->tf;
            strict_memcpy(&stream->out_transfer_func.tf_pts,
                          &stream_update->out_transfer_func->tf_pts,
                          sizeof(struct dc_transfer_func_distributed_points));
        }
        if (stream_update->gamut_remap) {
            assert(stream_update->gamut_remap != &stream->gamut_remap_matrix);
            stream->gamut_remap_matrix = *stream_update->gamut_remap;
        }
    }

    for (int i = 0; i < surface_count; ++i) {
        struct dc_plane_state *plane = srf_updates[i].surface;
        assert(srf_updates[i].flip_addr != NULL);
        last_flip_immediate = srf_updates[i].flip_addr->flip_immediate;
        plane->address = srf_updates[i].flip_addr->address;
        if (srf_updates[i].plane_info) {
            assert(srf_updates[i].plane_info != (const void *)plane);
            plane->per_pixel_alpha = srf_updates[i].plane_info->per_pixel_alpha;
            plane->pre_multiplied_alpha = srf_updates[i].plane_info->pre_multiplied_alpha;
            plane->global_alpha = srf_updates[i].plane_info->global_alpha;
            plane->global_alpha_value = srf_updates[i].plane_info->global_alpha_value;
            plane->dcc = srf_updates[i].plane_info->dcc;
        }
        if (srf_updates[i].in_transfer_func) {
            assert(srf_updates[i].in_transfer_func != &plane->in_transfer_func);
            plane->in_transfer_func.type = srf_updates[i].in_transfer_func->type;
            plane->in_transfer_func.tf = srf_updates[i].in_transfer_func->tf;
            strict_memcpy(&plane->in_transfer_func.tf_pts,
                          &srf_updates[i].in_transfer_func->tf_pts,
                          sizeof(struct dc_transfer_func_distributed_points));
        }
    }
    return true;
}

int slate_dm_color_build_plane_tf(const struct slate_dm_crtc_state *crtc, struct dc_color_caps *caps,
                                  struct dc_transfer_func *in_tf);
""" + color_body + "\n" + plane_body + "\n" + kms_body + r"""

int main(void)
{
    struct dc dc = {
        .caps = { .color = { .dpp_dgam = 1 } },
        .cap_funcs = { .get_dcc_compression_cap = stub_get_dcc_cap },
    };
    struct dc_context ctx = { .dc = &dc };
    struct slate_dm dm = { .dc = &dc };
    struct dc_stream_state live_stream = {
        .ctx = &ctx,
        .out_transfer_func = { .type = TF_TYPE_BYPASS, .tf = TRANSFER_FUNCTION_LINEAR },
    };
    struct dc_plane_state live_plane = {
        .ctx = &ctx,
        .visible = true,
        .global_alpha_value = 0xff,
        .in_transfer_func = { .type = TF_TYPE_BYPASS, .tf = TRANSFER_FUNCTION_LINEAR },
    };
    struct drm_format_info fmt = { .format = 1, .cpp = { 4 }, .has_alpha = true };
    u64 dcc_mod = (0x02ULL << 56) | AMD_FMT_MOD_TILE_VER_GFX11 | (1ULL << 13) | (1ULL << 17);
    struct drm_framebuffer fb = {
        .format = &fmt,
        .modifier = dcc_mod,
        .width = 3840,
        .height = 2160,
        .pitches = { 3840 * 4, 3840 },
        .offsets = { 0, 0x2000000 },
    };
    struct drm_device dev = { 0 };
    struct drm_crtc crtc = { .dev = &dev };
    struct slate_dm_plane_state pstate = {
        .base = {
            .fb = &fb,
            .crtc = &crtc,
            .visible = true,
            .alpha = 0xffff,
            .pixel_blend_mode = DRM_MODE_BLEND_PREMULTI,
            .src_w = 3840u << 16,
            .src_h = 2160u << 16,
            .crtc_w = 3840,
            .crtc_h = 2160,
        },
        .dc_state = &live_plane,
        .address = 0x100000000ULL,
    };
    struct drm_plane primary = { .type = DRM_PLANE_TYPE_PRIMARY, .state = &pstate.base };
    dev.planes[0] = &primary;
    crtc.primary = &primary;

    /* 1. Red-slider live 256-entry gamma update (SetCrtcGamma) + CTM: must NOT mutate live
     *    stream/plane before dc_update_planes_and_stream and must NEVER overlap memcpy! */
    struct drm_color_lut legacy_lut[256];
    for (int i = 0; i < 256; ++i) {
        legacy_lut[i].red = (u16)((i * 65535) / 255 * 80 / 100);
        legacy_lut[i].green = (u16)((i * 65535) / 255);
        legacy_lut[i].blue = (u16)((i * 65535) / 255);
    }
    struct drm_property_blob gamma_blob = { .data = legacy_lut, .length = sizeof(legacy_lut) };
    struct drm_color_ctm ctm_data = { .matrix = { 1ULL << 32, 0, 0, 0, 1ULL << 32, 0, 0, 0, 1ULL << 32 } };
    struct drm_property_blob ctm_blob = { .data = &ctm_data, .length = sizeof(ctm_data) };
    struct slate_dm_crtc_state cstate = {
        .base = {
            .plane_mask = 1u,
            .color_mgmt_changed = true,
            .gamma_lut = &gamma_blob,
            .ctm = &ctm_blob,
        },
        .stream = &live_stream,
    };

    struct slate_dm_commit_scratch persistent_scratch = { 0 };
    dm.commit_scratch = &persistent_scratch;

    slate_dm_color_classify_crtc(&cstate);
    assert(cstate.cm_is_degamma_srgb && !cstate.cm_has_degamma);
    expect_live_unchanged_before_dc = true;
    expected_old_out_type = TF_TYPE_BYPASS;
    expected_old_alpha = 0xff;
    assert(slate_dm_commit_planes(&dm, &crtc, &cstate, true));
    assert(x_points_init_calls == 1);
    assert(scratch_allocs == 0);
    assert(dc_updates_seen == 1);
    assert(live_stream.out_transfer_func.type == TF_TYPE_DISTRIBUTED_POINTS);
    assert(live_stream.out_transfer_func.tf == TRANSFER_FUNCTION_SRGB);
    assert(live_stream.out_transfer_func.tf_pts.red[0].value < live_stream.out_transfer_func.tf_pts.green[0].value);
    assert(live_stream.gamut_remap_matrix.enable_remap);
    assert(live_plane.in_transfer_func.type == TF_TYPE_PREDEFINED);
    assert(live_plane.in_transfer_func.tf == TRANSFER_FUNCTION_SRGB);
    assert(live_plane.address.grph.meta_addr.low_part == 0x02000000u);
    assert(live_plane.address.grph.meta_addr.high_part == 1u);

    /* 2. Live 4096-entry degamma + regamma + live plane opacity (alpha=50%) + coverage blend. */
    struct drm_color_lut atomic_lut[4096];
    for (int i = 0; i < 4096; ++i) {
        u16 v = (u16)((i * i * 65535ULL) / (4095ULL * 4095ULL));
        atomic_lut[i].red = v;
        atomic_lut[i].green = v;
        atomic_lut[i].blue = v;
    }
    struct drm_property_blob atomic_blob = { .data = atomic_lut, .length = sizeof(atomic_lut) };
    cstate.base.degamma_lut = &atomic_blob;
    cstate.base.gamma_lut = &atomic_blob;
    cstate.base.ctm = NULL;
    pstate.base.alpha = 0x8000;
    pstate.base.pixel_blend_mode = DRM_MODE_BLEND_COVERAGE;

    slate_dm_color_classify_crtc(&cstate);
    assert(cstate.cm_has_degamma && !cstate.cm_is_degamma_srgb);
    expected_old_out_type = TF_TYPE_DISTRIBUTED_POINTS;
    expected_old_alpha = 0xff;
    assert(slate_dm_commit_planes(&dm, &crtc, &cstate, true));
    assert(dc_updates_seen == 2);
    assert(!live_stream.gamut_remap_matrix.enable_remap);
    assert(live_plane.in_transfer_func.type == TF_TYPE_DISTRIBUTED_POINTS);
    assert(live_plane.global_alpha && live_plane.global_alpha_value == 0x80);
    assert(live_plane.per_pixel_alpha && !live_plane.pre_multiplied_alpha);

    /* 3. Fast DCC page flip (full=false): updates data + DCC meta address without touching LUTs,
     *    propagates async_flip -> flip_immediate, and runs dc_post_update_surfaces_to_stream when needed. */
    expect_live_unchanged_before_dc = false;
    pstate.address = 0x200000000ULL;
    cstate.base.color_mgmt_changed = false;
    cstate.base.async_flip = true;
    dc.optimized_required = true;
    assert(slate_dm_commit_planes(&dm, &crtc, &cstate, false));
    assert(dc_updates_seen == 3);
    assert(post_update_calls == 1);
    assert(last_flip_immediate == true);
    assert(dcc_cap_calls == 2);
    assert(x_points_init_calls == 1);
    assert(scratch_allocs == 0);
    assert(live_plane.address.grph.addr.high_part == 2u);
    assert(live_plane.address.grph.meta_addr.high_part == 2u);
    assert(live_plane.address.grph.meta_addr.low_part == 0x02000000u);

    /* 4. DCN DCC capability validation rejects incompatible 128B-only DCC when 64B is required. */
    stub_dcc_require_64b = true;
    assert(!slate_dm_commit_planes(&dm, &crtc, &cstate, true));
    stub_dcc_require_64b = false;
    return 0;
}
"""

with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "color_commit"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-x", "c", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
print("PASS live legacy/atomic gamma LUT, CTM, opacity/blend and DCC flip non-aliasing commits")
