// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_plane
 * Purpose: primary and cursor planes (DP02): formats and GFX 11 modifiers, scanout
 * pinning in the reserve's window, DC plane attributes and the hardware cursor.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_plane.c (amdgpu_dm_plane_init, add_gfx11_modifiers,
 * fill_plane_buffer_attributes, fill_gfx9_attrs_from_modifiers, helper_prepare_fb,
 * fill_dc_scaling_info, handle_cursor_update) and amdgpu_dm.c
 * (fill_dc_plane_info_and_addr), Linux 7.4-rc6.
 * Architecture: prepare_fb pins the framebuffer through memory_bridge.c, which asks
 * Rust's reserve for a place in the scanout window (RS02); the DC plane state is
 * built in dm_kms.c's atomic check from what this file fills in.
 */

#include <linux/slab.h>

#include <drm/drm_atomic.h>
#include <drm/drm_atomic_helper.h>
#include <drm/drm_blend.h>
#include <drm/drm_fourcc.h>
#include <drm/drm_framebuffer.h>
#include <drm/drm_gem.h>
#include <drm/drm_gem_atomic_helper.h>
#include <drm/drm_gem_framebuffer_helper.h>
#include <drm/drm_plane_helper.h>
#include <drm/drm_print.h>

#include "../uapi/drm/amdgpu_drm.h"
#include "dm.h"
#include "hw/hubp.h"

/* DRM_PLANE_HELPER_NO_SCALING was renamed in 6.0. */
#ifndef DRM_PLANE_NO_SCALING
#define DRM_PLANE_NO_SCALING DRM_PLANE_HELPER_NO_SCALING
#endif

/* GFX 11 modifier fields added to drm_fourcc.h after 5.15. */
#ifndef AMD_FMT_MOD_TILE_VER_GFX11
#define AMD_FMT_MOD_TILE_VER_GFX11 4
#endif
#ifndef AMD_FMT_MOD_TILE_GFX9_64K_R_X
#define AMD_FMT_MOD_TILE_GFX9_64K_R_X 27
#endif
#ifndef AMD_FMT_MOD_TILE_GFX11_256K_R_X
#define AMD_FMT_MOD_TILE_GFX11_256K_R_X 31
#endif
#ifndef AMD_FMT_MOD_DCC_BLOCK_64B
#define AMD_FMT_MOD_DCC_BLOCK_64B 0
#endif
#ifndef AMD_FMT_MOD_DCC_BLOCK_128B
#define AMD_FMT_MOD_DCC_BLOCK_128B 1
#endif

/* The formats amdgpu_dm offers on DCN primary planes, video formats aside. */
static const u32 slate_dm_primary_formats[] = {
    DRM_FORMAT_XRGB8888,
    DRM_FORMAT_ARGB8888,
    DRM_FORMAT_RGBA8888,
    DRM_FORMAT_XRGB2101010,
    DRM_FORMAT_XBGR2101010,
    DRM_FORMAT_ARGB2101010,
    DRM_FORMAT_ABGR2101010,
    DRM_FORMAT_XBGR8888,
    DRM_FORMAT_ABGR8888,
    DRM_FORMAT_RGB565,
    DRM_FORMAT_XRGB16161616F,
    DRM_FORMAT_ARGB16161616F,
    DRM_FORMAT_XBGR16161616F,
    DRM_FORMAT_ABGR16161616F,
};

static const u32 slate_dm_cursor_formats[] = {
    DRM_FORMAT_ARGB8888,
};

/* GFX 11 modifiers, best first; amdgpu_dm_plane_add_gfx11_modifiers. Three R_X tiles
 * with and without DCC per swizzle, the 64K_D fallback, then linear. */
#define SLATE_DM_MAX_MODIFIERS 16

static int slate_dm_gfx11_modifiers(const struct slate_dm *dm, u64 *mods)
{
    int pipes = dm->setup.tiling.num_pipes;
    int pipe_xor_bits = ilog2(pipes);
    int pkrs = ilog2(dm->setup.tiling.num_pkrs);
    int count = 0;
    int round;

    for (round = 0; round < 2; round++) {
        unsigned int swizzle;
        u64 r_x, dcc_best, dcc_4k;

        if (pipes > 16)
            swizzle = !round ? AMD_FMT_MOD_TILE_GFX11_256K_R_X : AMD_FMT_MOD_TILE_GFX9_64K_R_X;
        else
            swizzle = !round ? AMD_FMT_MOD_TILE_GFX9_64K_R_X : AMD_FMT_MOD_TILE_GFX11_256K_R_X;

        r_x = AMD_FMT_MOD | AMD_FMT_MOD_SET(TILE_VERSION, AMD_FMT_MOD_TILE_VER_GFX11) |
              AMD_FMT_MOD_SET(PIPE_XOR_BITS, pipe_xor_bits) | AMD_FMT_MOD_SET(TILE, swizzle) |
              AMD_FMT_MOD_SET(PACKERS, pkrs);
        dcc_best = r_x | AMD_FMT_MOD_SET(DCC, 1) | AMD_FMT_MOD_SET(DCC_INDEPENDENT_64B, 0) |
                   AMD_FMT_MOD_SET(DCC_INDEPENDENT_128B, 1) |
                   AMD_FMT_MOD_SET(DCC_MAX_COMPRESSED_BLOCK, AMD_FMT_MOD_DCC_BLOCK_128B);
        dcc_4k = r_x | AMD_FMT_MOD_SET(DCC, 1) | AMD_FMT_MOD_SET(DCC_INDEPENDENT_64B, 1) |
                 AMD_FMT_MOD_SET(DCC_INDEPENDENT_128B, 1) |
                 AMD_FMT_MOD_SET(DCC_MAX_COMPRESSED_BLOCK, AMD_FMT_MOD_DCC_BLOCK_64B);

        mods[count++] = dcc_best;
        mods[count++] = dcc_4k;
        mods[count++] = dcc_best | AMD_FMT_MOD_SET(DCC_RETILE, 1);
        mods[count++] = dcc_4k | AMD_FMT_MOD_SET(DCC_RETILE, 1);
        mods[count++] = r_x;
    }

    mods[count++] = AMD_FMT_MOD | AMD_FMT_MOD_SET(TILE_VERSION, AMD_FMT_MOD_TILE_VER_GFX11) |
                    AMD_FMT_MOD_SET(TILE, AMD_FMT_MOD_TILE_GFX9_64K_D);
    mods[count++] = DRM_FORMAT_MOD_LINEAR;
    mods[count++] = DRM_FORMAT_MOD_INVALID;

    return count;
}

/* 32-bpp primary formats with auxiliary GFX 11 DCC planes (amdgpu_display.c).
 * Setting cpp[1..2] = 0 lets DRM core allow driver-defined meta pitches while
 * still requiring valid handles and non-zero pitches on every DCC plane. */
#define SLATE_DM_DCC_FORMAT(fourcc, d, planes, alpha) \
    { .format = (fourcc), .depth = (d), .num_planes = (planes), .cpp = { 4, 0, 0 }, .hsub = 1, .vsub = 1, \
      .has_alpha = (alpha) }

static const struct drm_format_info slate_dm_dcc_formats[] = {
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_XRGB8888, 24, 2, false),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_ARGB8888, 32, 2, true),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_RGBA8888, 0, 2, true),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_XBGR8888, 0, 2, false),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_ABGR8888, 0, 2, true),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_XRGB2101010, 30, 2, false),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_ARGB2101010, 30, 2, true),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_XBGR2101010, 0, 2, false),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_ABGR2101010, 0, 2, true),
};

static const struct drm_format_info slate_dm_dcc_retile_formats[] = {
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_XRGB8888, 24, 3, false),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_ARGB8888, 32, 3, true),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_RGBA8888, 0, 3, true),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_XBGR8888, 0, 3, false),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_ABGR8888, 0, 3, true),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_XRGB2101010, 30, 3, false),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_ARGB2101010, 30, 3, true),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_XBGR2101010, 0, 3, false),
    SLATE_DM_DCC_FORMAT(DRM_FORMAT_ABGR2101010, 0, 3, true),
};

/* amdgpu_lookup_format_info: supply multi-plane format info for GFX 11 DCC so
 * drmModeAddFB2WithModifiers accepts 2-plane DCC and 3-plane DCC_RETILE FBs. */
const struct drm_format_info *slate_dm_format_info(u32 format, u64 modifier)
{
    const struct drm_format_info *table;
    size_t count, i;

    if (!IS_AMD_FMT_MOD(modifier) || !AMD_FMT_MOD_GET(DCC, modifier))
        return NULL;

    if (AMD_FMT_MOD_GET(DCC_RETILE, modifier)) {
        table = slate_dm_dcc_retile_formats;
        count = ARRAY_SIZE(slate_dm_dcc_retile_formats);
    } else {
        table = slate_dm_dcc_formats;
        count = ARRAY_SIZE(slate_dm_dcc_formats);
    }

    for (i = 0; i < count; i++) {
        if (table[i].format == format)
            return &table[i];
    }

    return NULL;
}

/* Xorg's drmModeAddFB has no modifier argument. Mesa records the layout in
 * GEM_METADATA instead. Use the same pipe/packer/DCC bits we advertise to KMS. */
u64 slate_dm_legacy_modifier(const struct slate_dm *dm, u64 tiling, bool retile)
{
    u32 tile = AMDGPU_TILING_GET(tiling, SWIZZLE_MODE);
    u64 dcc_offset = AMDGPU_TILING_GET(tiling, DCC_OFFSET_256B);
    u64 mods[SLATE_DM_MAX_MODIFIERS];
    int i, count;

    if (!tile)
        return dcc_offset ? DRM_FORMAT_MOD_INVALID : DRM_FORMAT_MOD_LINEAR;

    count = slate_dm_gfx11_modifiers(dm, mods);
    if (dcc_offset) {
        u32 ind_64b = AMDGPU_TILING_GET(tiling, DCC_INDEPENDENT_64B);
        /* GFX11 always forces DCC_INDEPENDENT_128B in convert_tiling_flags_to_modifier. */
        u32 ind_128b = 1;

        if (!AMDGPU_TILING_GET(tiling, DCC_PITCH_MAX))
            return DRM_FORMAT_MOD_INVALID;

        for (i = 0; i < count; i++) {
            if (IS_AMD_FMT_MOD(mods[i]) && AMD_FMT_MOD_GET(DCC, mods[i]) &&
                !!AMD_FMT_MOD_GET(DCC_RETILE, mods[i]) == retile &&
                AMD_FMT_MOD_GET(TILE, mods[i]) == tile &&
                AMD_FMT_MOD_GET(DCC_INDEPENDENT_64B, mods[i]) == ind_64b &&
                AMD_FMT_MOD_GET(DCC_INDEPENDENT_128B, mods[i]) == ind_128b)
                return mods[i];
        }
        return DRM_FORMAT_MOD_INVALID;
    }

    for (i = 0; i < count; i++) {
        if (IS_AMD_FMT_MOD(mods[i]) && !AMD_FMT_MOD_GET(DCC, mods[i]) &&
            AMD_FMT_MOD_GET(TILE, mods[i]) == tile)
            return mods[i];
    }
    return DRM_FORMAT_MOD_INVALID;
}

/* amdgpu_dm_plane_format_mod_supported: cursors are linear; DCC needs a 32-bpp
 * format covered by slate_dm_format_info; everything else in the GFX 11 list goes. */
static bool slate_dm_format_mod_supported(struct drm_plane *plane, u32 format, u64 modifier)
{
    if (modifier == DRM_FORMAT_MOD_LINEAR)
        return true;

    if (plane->type == DRM_PLANE_TYPE_CURSOR || !IS_AMD_FMT_MOD(modifier) ||
        AMD_FMT_MOD_GET(TILE_VERSION, modifier) != AMD_FMT_MOD_TILE_VER_GFX11)
        return false;

    if (AMD_FMT_MOD_GET(DCC, modifier))
        return slate_dm_format_info(format, modifier) != NULL;

    return true;
}

/* The surface format DC scans out for a DRM fourcc, or -EINVAL. */
static int slate_dm_surface_format(u32 fourcc, enum surface_pixel_format *format)
{
    switch (fourcc) {
    case DRM_FORMAT_RGB565:
        *format = SURFACE_PIXEL_FORMAT_GRPH_RGB565;
        return 0;
    case DRM_FORMAT_XRGB8888:
    case DRM_FORMAT_ARGB8888:
        *format = SURFACE_PIXEL_FORMAT_GRPH_ARGB8888;
        return 0;
    case DRM_FORMAT_RGBA8888:
        *format = SURFACE_PIXEL_FORMAT_GRPH_RGBA8888;
        return 0;
    case DRM_FORMAT_XRGB2101010:
    case DRM_FORMAT_ARGB2101010:
        *format = SURFACE_PIXEL_FORMAT_GRPH_ARGB2101010;
        return 0;
    case DRM_FORMAT_XBGR2101010:
    case DRM_FORMAT_ABGR2101010:
        *format = SURFACE_PIXEL_FORMAT_GRPH_ABGR2101010;
        return 0;
    case DRM_FORMAT_XBGR8888:
    case DRM_FORMAT_ABGR8888:
        *format = SURFACE_PIXEL_FORMAT_GRPH_ABGR8888;
        return 0;
    case DRM_FORMAT_XRGB16161616F:
    case DRM_FORMAT_ARGB16161616F:
        *format = SURFACE_PIXEL_FORMAT_GRPH_ARGB16161616F;
        return 0;
    case DRM_FORMAT_XBGR16161616F:
    case DRM_FORMAT_ABGR16161616F:
        *format = SURFACE_PIXEL_FORMAT_GRPH_ABGR16161616F;
        return 0;
    default:
        return -EINVAL;
    }
}

/* fill_gfx9_attrs_from_modifiers for GFX 11 surfaces. */
static int slate_dm_fill_tiling_attrs(struct slate_dm *dm, const struct drm_framebuffer *fb,
                                      struct dc_tiling_info *tiling, struct dc_plane_dcc_param *dcc)
{
    const u64 modifier = fb->modifier;

    memset(tiling, 0, sizeof(*tiling));
    memset(dcc, 0, sizeof(*dcc));

    tiling->gfxversion = DcGfxVersion9;
    tiling->gfx9.num_pipes = dm->setup.tiling.num_pipes;
    tiling->gfx9.pipe_interleave = dm->setup.tiling.pipe_interleave >= 256 ?
                                   ilog2(dm->setup.tiling.pipe_interleave) - 8 : 0;
    tiling->gfx9.num_shader_engines = dm->setup.tiling.num_se;
    tiling->gfx9.max_compressed_frags = dm->setup.tiling.max_compress_frags;
    tiling->gfx9.num_rb_per_se = dm->setup.tiling.num_rb_per_se;
    tiling->gfx9.num_pkrs = dm->setup.tiling.num_pkrs;
    tiling->gfx9.shaderEnable = 1;

    if (modifier == DRM_FORMAT_MOD_LINEAR || modifier == DRM_FORMAT_MOD_INVALID)
        return 0;

    if (!IS_AMD_FMT_MOD(modifier) || AMD_FMT_MOD_GET(TILE_VERSION, modifier) != AMD_FMT_MOD_TILE_VER_GFX11)
        return -EINVAL;

    {
        unsigned int swizzle = AMD_FMT_MOD_GET(TILE, modifier);

        tiling->gfx9.swizzle = swizzle;
        if (swizzle >= AMD_FMT_MOD_TILE_GFX9_4K_D_X) {
            unsigned int pipe_xor_bits = AMD_FMT_MOD_GET(PIPE_XOR_BITS, modifier);
            unsigned int pipes_log2 = min(5u, pipe_xor_bits);

            tiling->gfx9.num_pipes = 1u << pipes_log2;
            tiling->gfx9.num_shader_engines = 1u << (pipe_xor_bits - pipes_log2);
            tiling->gfx9.num_pkrs = 1u << AMD_FMT_MOD_GET(PACKERS, modifier);
        }
    }

    if (AMD_FMT_MOD_GET(DCC, modifier)) {
        bool ind_64b = AMD_FMT_MOD_GET(DCC_INDEPENDENT_64B, modifier);
        bool ind_128b = AMD_FMT_MOD_GET(DCC_INDEPENDENT_128B, modifier);

        tiling->gfx9.pipe_aligned = !AMD_FMT_MOD_GET(DCC_RETILE, modifier) &&
                                    AMD_FMT_MOD_GET(DCC_PIPE_ALIGN, modifier);
        dcc->enable = 1;
        dcc->meta_pitch = fb->pitches[1];
        dcc->independent_64b_blks = ind_64b;

        if (ind_64b && ind_128b)
            dcc->dcc_ind_blk = hubp_ind_block_64b_no_128bcl;
        else if (ind_128b)
            dcc->dcc_ind_blk = hubp_ind_block_128b;
        else if (ind_64b)
            dcc->dcc_ind_blk = hubp_ind_block_64b;
        else
            dcc->dcc_ind_blk = hubp_ind_block_unconstrained;
    }

    return 0;
}

void slate_dm_fill_plane_addr(const struct drm_framebuffer *fb, u64 fb_addr, struct dc_plane_address *addr)
{
    u64 data = fb_addr + fb->offsets[0];

    memset(addr, 0, sizeof(*addr));
    addr->type = PLN_ADDR_TYPE_GRAPHICS;
    addr->grph.addr.low_part = lower_32_bits(data);
    addr->grph.addr.high_part = upper_32_bits(data);

    if (IS_AMD_FMT_MOD(fb->modifier) && AMD_FMT_MOD_GET(DCC, fb->modifier)) {
        u64 meta = fb_addr + fb->offsets[1];

        addr->grph.meta_addr.low_part = lower_32_bits(meta);
        addr->grph.meta_addr.high_part = upper_32_bits(meta);
    }
}

/* amdgpu_dm_plane_validate_dcc: verify DCN's DCC surface capabilities before programming. */
static int slate_dm_validate_dcc(struct slate_dm *dm, enum surface_pixel_format format,
                                 enum dc_rotation_angle rotation,
                                 const struct dc_tiling_info *tiling,
                                 const struct dc_plane_dcc_param *dcc,
                                 const struct plane_size *plane_size)
{
    struct dc_dcc_surface_param input = { 0 };
    struct dc_surface_dcc_cap cap = { 0 };

    if (!dcc->enable)
        return 0;

    if (format >= SURFACE_PIXEL_FORMAT_VIDEO_BEGIN)
        return -EINVAL;

    if (!dm->dc || !dm->dc->cap_funcs.get_dcc_compression_cap)
        return -EINVAL;

    input.format = format;
    input.surface_size.width = plane_size->surface_size.width;
    input.surface_size.height = plane_size->surface_size.height;
    input.swizzle_mode = tiling->gfx9.swizzle;
    input.scan = (rotation == ROTATION_ANGLE_0 || rotation == ROTATION_ANGLE_180) ?
                 SCAN_DIRECTION_HORIZONTAL : SCAN_DIRECTION_VERTICAL;

    if (!dm->dc->cap_funcs.get_dcc_compression_cap(dm->dc, &input, &cap))
        return -EINVAL;

    if (!cap.capable)
        return -EINVAL;

    if (!dcc->independent_64b_blks && cap.grph.rgb.independent_64b_blks)
        return -EINVAL;

    return 0;
}

/* Populate surface update structs without mutating a live shared dc_plane_state. */
int slate_dm_fill_plane_info(struct slate_dm *dm, const struct slate_dm_plane_state *state,
                             const struct slate_dm_crtc_state *crtc, struct dc_plane_info *info,
                             struct dc_scaling_info *scaling, struct dc_transfer_func *in_tf)
{
    const struct drm_plane_state *base = &state->base;
    const struct drm_framebuffer *fb = base->fb;
    int error;

    memset(info, 0, sizeof(*info));
    memset(scaling, 0, sizeof(*scaling));

    error = slate_dm_surface_format(fb->format->format, &info->format);
    if (error)
        return error;

    info->rotation = ROTATION_ANGLE_0;
    info->horizontal_mirror = false;
    info->visible = true;
    info->stereo_format = PLANE_STEREO_FORMAT_NONE;
    info->layer_index = base->normalized_zpos;
    info->color_space = COLOR_SPACE_SRGB;

    info->plane_size.surface_size.width = fb->width;
    info->plane_size.surface_size.height = fb->height;
    info->plane_size.surface_pitch = fb->pitches[0] / fb->format->cpp[0];

    error = slate_dm_fill_tiling_attrs(dm, fb, &info->tiling_info, &info->dcc);
    if (error)
        return error;

    error = slate_dm_validate_dcc(dm, info->format, info->rotation, &info->tiling_info, &info->dcc, &info->plane_size);
    if (error)
        return error;

    info->per_pixel_alpha = false;
    info->pre_multiplied_alpha = true;
    info->global_alpha = false;
    info->global_alpha_value = 0xff;

    if (base->pixel_blend_mode != DRM_MODE_BLEND_PIXEL_NONE && fb->format->has_alpha) {
        info->per_pixel_alpha = true;
        info->pre_multiplied_alpha = base->pixel_blend_mode != DRM_MODE_BLEND_COVERAGE;
    }

    if (base->alpha < 0xffff) {
        info->global_alpha = true;
        info->global_alpha_value = base->alpha >> 8;
    }

    scaling->src_rect.x = base->src_x >> 16;
    scaling->src_rect.y = base->src_y >> 16;
    scaling->src_rect.width = base->src_w >> 16;
    scaling->src_rect.height = base->src_h >> 16;
    scaling->dst_rect.x = base->crtc_x;
    scaling->dst_rect.y = base->crtc_y;
    scaling->dst_rect.width = base->crtc_w;
    scaling->dst_rect.height = base->crtc_h;
    scaling->clip_rect = scaling->dst_rect;

    if (!scaling->src_rect.width || !scaling->src_rect.height || !scaling->dst_rect.width || !scaling->dst_rect.height)
        return -EINVAL;

    return slate_dm_color_build_plane_tf(crtc, &dm->dc->caps.color, in_tf);
}

/* fill_dc_plane_info_and_addr and fill_dc_scaling_info for a newly-created, unshared
 * dc_plane_state during atomic_check: format, size, tiling, address, blending and rects. */
int slate_dm_fill_plane(struct slate_dm *dm, struct slate_dm_plane_state *state, struct dc_plane_state *plane,
                        const struct slate_dm_crtc_state *crtc)
{
    struct dc_plane_info info;
    struct dc_scaling_info scaling;
    int error;

    plane->gamut_remap_matrix.enable_remap = false;
    plane->input_csc_color_matrix.enable_adjustment = false;
    error = slate_dm_fill_plane_info(dm, state, crtc, &info, &scaling, &plane->in_transfer_func);
    if (error)
        return error;

    slate_dm_fill_plane_addr(state->base.fb, state->address, &plane->address);
    plane->format = info.format;
    plane->rotation = info.rotation;
    plane->horizontal_mirror = info.horizontal_mirror;
    plane->visible = info.visible;
    plane->stereo_format = info.stereo_format;
    plane->layer_index = info.layer_index;
    plane->color_space = info.color_space;
    plane->plane_size = info.plane_size;
    plane->tiling_info = info.tiling_info;
    plane->dcc = info.dcc;
    plane->per_pixel_alpha = info.per_pixel_alpha;
    plane->pre_multiplied_alpha = info.pre_multiplied_alpha;
    plane->global_alpha = info.global_alpha;
    plane->global_alpha_value = info.global_alpha_value;
    plane->src_rect = scaling.src_rect;
    plane->dst_rect = scaling.dst_rect;
    plane->clip_rect = scaling.clip_rect;
    return 0;
}

struct slate_dm_plane {
    struct drm_plane base;
    struct slate_dm *dm;
};

#define to_slate_plane(plane) container_of(plane, struct slate_dm_plane, base)

/* amdgpu_dm_plane_helper_prepare_fb: the framebuffer goes into the scanout window and
 * its MC address is kept with the state; imported buffers cannot be scanned out. */
static int slate_dm_prepare_fb(struct drm_plane *plane, struct drm_plane_state *new_state)
{
    struct slate_dm_plane_state *state = to_slate_plane_state(new_state);
    struct slate_dm *dm = to_slate_plane(plane)->dm;
    struct drm_gem_object *object;
    u64 offset;
    int error;

    if (!new_state->fb)
        return 0;

    object = drm_gem_fb_get_obj(new_state->fb, 0);
    if (!object)
        return -EINVAL;

    error = slate_xtx_scanout_pin(object, &offset);
    if (error)
        return error;

    state->address = dm->setup.fb_start + offset;
    state->pinned = true;

    error = drm_gem_plane_helper_prepare_fb(plane, new_state);
    if (error) {
        /* DRM cleans up earlier planes only when prepare_fb fails here. */
        slate_xtx_scanout_unpin(object);
        state->pinned = false;
    }
    return error;
}

static void slate_dm_cleanup_fb(struct drm_plane *plane, struct drm_plane_state *old_state)
{
    struct slate_dm_plane_state *state = to_slate_plane_state(old_state);
    struct drm_gem_object *object;

    if (!old_state->fb || !state->pinned)
        return;

    object = drm_gem_fb_get_obj(old_state->fb, 0);
    if (object)
        slate_xtx_scanout_unpin(object);

    state->pinned = false;
}

/* amdgpu_dm_plane_atomic_check's limits: DCN scales 1/4x to 16x on primary planes;
 * the cursor is never scaled and at most 256x256. */
#define SLATE_DM_SCALE_MIN (DRM_PLANE_NO_SCALING / 16)
#define SLATE_DM_SCALE_MAX (DRM_PLANE_NO_SCALING * 4)

static int slate_dm_plane_atomic_check_state(struct drm_plane *plane, struct drm_plane_state *new_state)
{
    struct drm_crtc_state *crtc_state;
    struct drm_gem_object *object;

    if (!new_state->crtc || !new_state->fb)
        return 0;

    /* Imported cross-GPU buffers cannot be pinned into our scanout window; reject
     * during atomic_check so TEST_ONLY direct scanout falls back cleanly to compositing. */
    object = drm_gem_fb_get_obj(new_state->fb, 0);
    if (!object || object->import_attach)
        return -EINVAL;

    crtc_state = drm_atomic_get_new_crtc_state(new_state->state, new_state->crtc);
    if (!crtc_state)
        return -EINVAL;

    if (plane->type == DRM_PLANE_TYPE_CURSOR) {
        if (new_state->crtc_w > SLATE_DM_CURSOR_SIZE || new_state->crtc_h > SLATE_DM_CURSOR_SIZE)
            return -EINVAL;

        return drm_atomic_helper_check_plane_state(new_state, crtc_state, DRM_PLANE_NO_SCALING,
                                                   DRM_PLANE_NO_SCALING, true, true);
    }

    return drm_atomic_helper_check_plane_state(new_state, crtc_state, SLATE_DM_SCALE_MIN, SLATE_DM_SCALE_MAX,
                                               true, true);
}

#ifdef SLATE_XTX_HAVE_PLANE_HELPER_ATOMIC_STATE
static int slate_dm_plane_atomic_check(struct drm_plane *plane, struct drm_atomic_state *state)
{
    return slate_dm_plane_atomic_check_state(plane, drm_atomic_get_new_plane_state(state, plane));
}
#else
static int slate_dm_plane_atomic_check(struct drm_plane *plane, struct drm_plane_state *new_state)
{
    return slate_dm_plane_atomic_check_state(plane, new_state);
}
#endif

static const struct drm_plane_helper_funcs slate_dm_plane_helper_funcs = {
    .prepare_fb = slate_dm_prepare_fb,
    .cleanup_fb = slate_dm_cleanup_fb,
    .atomic_check = slate_dm_plane_atomic_check,
};

#ifdef SLATE_XTX_HAVE_ATOMIC_CREATE_STATE
/* 7.4 replaced the reset hook with a side-effect-free constructor. */
static struct drm_plane_state *slate_dm_plane_create_state(struct drm_plane *plane)
{
    struct slate_dm_plane_state *state = kzalloc(sizeof(*state), GFP_KERNEL);

    if (!state)
        return ERR_PTR(-ENOMEM);

    __drm_atomic_helper_plane_state_init(&state->base, plane);
    return &state->base;
}
#else
static void slate_dm_plane_reset(struct drm_plane *plane)
{
    struct slate_dm_plane_state *state;

    if (plane->state)
        plane->funcs->atomic_destroy_state(plane, plane->state);

    plane->state = NULL;
    state = kzalloc(sizeof(*state), GFP_KERNEL);

    if (state)
        __drm_atomic_helper_plane_reset(plane, &state->base);
}
#endif

/* The DC plane is shared by the copy: each state keeps one reference. */
static struct drm_plane_state *slate_dm_plane_duplicate_state(struct drm_plane *plane)
{
    struct slate_dm_plane_state *old = to_slate_plane_state(plane->state);
    struct slate_dm_plane_state *state = kzalloc(sizeof(*state), GFP_KERNEL);

    if (!state)
        return NULL;

    __drm_atomic_helper_plane_duplicate_state(plane, &state->base);
    state->dc_state = old->dc_state;
    state->address = old->address;
    state->pinned = false;

    if (state->dc_state)
        dc_plane_state_retain(state->dc_state);

    return &state->base;
}

static void slate_dm_plane_destroy_state(struct drm_plane *plane, struct drm_plane_state *base)
{
    struct slate_dm_plane_state *state = to_slate_plane_state(base);

    if (state->dc_state)
        dc_plane_state_release(state->dc_state);

    __drm_atomic_helper_plane_destroy_state(base);
    kfree(state);
}

static void slate_dm_plane_destroy(struct drm_plane *plane)
{
    drm_plane_cleanup(plane);
    kfree(to_slate_plane(plane));
}

static const struct drm_plane_funcs slate_dm_plane_funcs = {
    .update_plane = drm_atomic_helper_update_plane,
    .disable_plane = drm_atomic_helper_disable_plane,
    .destroy = slate_dm_plane_destroy,
#ifdef SLATE_XTX_HAVE_ATOMIC_CREATE_STATE
    .atomic_create_state = slate_dm_plane_create_state,
#else
    .reset = slate_dm_plane_reset,
#endif
    .atomic_duplicate_state = slate_dm_plane_duplicate_state,
    .atomic_destroy_state = slate_dm_plane_destroy_state,
    .format_mod_supported = slate_dm_format_mod_supported,
};

/* amdgpu_dm_plane_init: a primary plane per CRTC with the GFX 11 modifiers, or a
 * linear ARGB cursor. Primaries get alpha, blend mode and zpos as upstream. */
struct drm_plane *slate_dm_plane_create(struct slate_dm *dm, enum drm_plane_type type, u32 possible_crtcs)
{
    u64 modifiers[SLATE_DM_MAX_MODIFIERS];
    struct slate_dm_plane *plane;
    const u32 *formats;
    int format_count;
    int error;

    plane = kzalloc(sizeof(*plane), GFP_KERNEL);
    if (!plane)
        return ERR_PTR(-ENOMEM);

    plane->dm = dm;

    if (type == DRM_PLANE_TYPE_CURSOR) {
        formats = slate_dm_cursor_formats;
        format_count = ARRAY_SIZE(slate_dm_cursor_formats);
        modifiers[0] = DRM_FORMAT_MOD_LINEAR;
        modifiers[1] = DRM_FORMAT_MOD_INVALID;
    } else {
        formats = slate_dm_primary_formats;
        format_count = ARRAY_SIZE(slate_dm_primary_formats);
        slate_dm_gfx11_modifiers(dm, modifiers);
    }

    error = drm_universal_plane_init(dm->drm, &plane->base, possible_crtcs, &slate_dm_plane_funcs, formats,
                                     format_count, modifiers, type, NULL);
    if (error) {
        kfree(plane);
        return ERR_PTR(error);
    }

    drm_plane_helper_add(&plane->base, &slate_dm_plane_helper_funcs);

    if (type == DRM_PLANE_TYPE_PRIMARY) {
        drm_plane_create_alpha_property(&plane->base);
        drm_plane_create_blend_mode_property(&plane->base, BIT(DRM_MODE_BLEND_PIXEL_NONE) |
                                                               BIT(DRM_MODE_BLEND_PREMULTI) |
                                                               BIT(DRM_MODE_BLEND_COVERAGE));
        drm_plane_create_zpos_immutable_property(&plane->base, 0);
    } else if (type == DRM_PLANE_TYPE_OVERLAY) {
        drm_plane_create_alpha_property(&plane->base);
        drm_plane_create_blend_mode_property(&plane->base, BIT(DRM_MODE_BLEND_PIXEL_NONE) |
                                                               BIT(DRM_MODE_BLEND_PREMULTI) |
                                                               BIT(DRM_MODE_BLEND_COVERAGE));
        drm_plane_create_zpos_property(&plane->base, 1, 1, 254);
    } else {
        drm_plane_create_zpos_immutable_property(&plane->base, 255);
    }

    return &plane->base;
}

/* amdgpu_dm_plane_get_cursor_position: a cursor partly off the top or left edge
 * moves its hotspot instead of its position. */
static bool slate_dm_cursor_position(const struct drm_plane_state *state, struct dc_cursor_position *position)
{
    int x = state->crtc_x;
    int y = state->crtc_y;
    int x_origin = 0;
    int y_origin = 0;

    memset(position, 0, sizeof(*position));

    if (!state->fb || x <= -SLATE_DM_CURSOR_SIZE || y <= -SLATE_DM_CURSOR_SIZE)
        return false;

    if (x < 0) {
        x_origin = min(-x, SLATE_DM_CURSOR_SIZE - 1);
        x = 0;
    }

    if (y < 0) {
        y_origin = min(-y, SLATE_DM_CURSOR_SIZE - 1);
        y = 0;
    }

    position->enable = true;
    position->x = x;
    position->y = y;
    position->x_hotspot = x_origin;
    position->y_hotspot = y_origin;
    position->translate_by_source = true;

    return true;
}

/* amdgpu_dm_plane_handle_cursor_update: the cursor is a stream attribute in DC. */
void slate_dm_cursor_update(struct slate_dm *dm, struct drm_plane *plane, struct drm_plane_state *old_state)
{
    struct drm_plane_state *state = plane->state;
    struct drm_crtc *crtc = state->fb ? state->crtc : old_state->crtc;
    struct slate_dm_crtc_state *crtc_state = crtc ? to_slate_crtc_state(crtc->state) : NULL;
    struct dc_cursor_attributes attributes = { 0 };
    struct dc_cursor_position position;
    bool visible;

    if ((!state->fb && !old_state->fb) || !crtc_state || !crtc_state->stream)
        return;

    visible = slate_dm_cursor_position(state, &position);

    lockdep_assert_held(&dm->dc_lock);

    if (visible) {
        u64 address = to_slate_plane_state(state)->address + state->fb->offsets[0];

        attributes.address.high_part = upper_32_bits(address);
        attributes.address.low_part = lower_32_bits(address);
        attributes.width = state->crtc_w;
        attributes.height = state->crtc_h;
        attributes.color_format = CURSOR_MODE_COLOR_PRE_MULTIPLIED_ALPHA;
        attributes.pitch = state->fb->pitches[0] / state->fb->format->cpp[0];

        if (!dc_stream_program_cursor_attributes(crtc_state->stream, &attributes))
            drm_err(dm->drm, "DC refused the cursor attributes\n");
    }

    if (!dc_stream_program_cursor_position(crtc_state->stream, &position))
        drm_err(dm->drm, "DC refused the cursor position\n");
}
