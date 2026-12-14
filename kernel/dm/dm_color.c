// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_color
 * Purpose: CRTC colour management: degamma, CTM and gamma LUTs (atomic and legacy)
 * mapped onto DC's plane degamma, MPC gamut remap and stream regamma.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_color.c (amdgpu_dm_verify_lut_sizes, __is_lut_linear,
 * __drm_lut_to_dc_gamma, __drm_ctm_to_dc_matrix, __set_legacy_tf, __set_output_tf,
 * __set_input_tf, amdgpu_dm_check_crtc_color_mgmt, amdgpu_dm_update_crtc_color_mgmt,
 * map_crtc_degamma_to_dc_plane), Linux 7.4-rc6, without per-plane LUTs and colorops.
 * Architecture: dm_kms.c calls these from atomic check (new streams) and commit
 * (colour-only changes, as a stream update); dm_plane.c applies the degamma part.
 * With no LUT the pipeline is bypass end to end, so pixels reach the sink unchanged.
 */

#include <drm/drm_color_mgmt.h>

#include "dm.h"
#include "basics/conversion.h"
#include "modules/color/color_gamma.h"

/* MAX_COLOR_LUT_ENTRIES, MAX_COLOR_LEGACY_LUT_ENTRIES and MAX_DRM_LUT_VALUE. */
#define SLATE_DM_LUT_ENTRIES 4096
#define SLATE_DM_LEGACY_LUT_ENTRIES 256
#define SLATE_DM_LUT_MAX 0xffff

static bool slate_dm_x_points_ready;

/* amdgpu_dm_init_color_mod: populates DC's global coordinates_x table before any
 * gamma/degamma curve is computed; without it every LUT point samples x=0 (black). */
void slate_dm_color_init(void)
{
    if (!READ_ONCE(slate_dm_x_points_ready)) {
        setup_x_points_distribution();
        WRITE_ONCE(slate_dm_x_points_ready, true);
    }
}

static const struct drm_color_lut *slate_dm_blob_lut(const struct drm_property_blob *blob, u32 *size)
{
    *size = blob ? drm_color_lut_size(blob) : 0;
    return blob ? (const struct drm_color_lut *)blob->data : NULL;
}

/* __is_lut_linear: an identity LUT (within one step) is the same as no LUT. */
static bool slate_dm_lut_linear(const struct drm_color_lut *lut, u32 size)
{
    u32 index;

    if (size < 2)
        return false;

    for (index = 0; index < size; index++) {
        int delta = (int)lut[index].red - (int)(index * SLATE_DM_LUT_MAX / (size - 1));

        if (lut[index].red != lut[index].green || lut[index].green != lut[index].blue || delta < -1 || delta > 1)
            return false;
    }

    return true;
}

static void slate_dm_lut_to_gamma(const struct drm_color_lut *lut, struct dc_gamma *gamma, bool legacy)
{
    u32 count = legacy ? SLATE_DM_LEGACY_LUT_ENTRIES : SLATE_DM_LUT_ENTRIES;
    u32 index;

    for (index = 0; index < count; index++) {
        u32 red = drm_color_lut_extract(lut[index].red, 16);
        u32 green = drm_color_lut_extract(lut[index].green, 16);
        u32 blue = drm_color_lut_extract(lut[index].blue, 16);

        if (legacy) {
            gamma->entries.red[index] = dc_fixpt_from_int(red);
            gamma->entries.green[index] = dc_fixpt_from_int(green);
            gamma->entries.blue[index] = dc_fixpt_from_int(blue);
        } else {
            gamma->entries.red[index] = dc_fixpt_from_fraction(red, SLATE_DM_LUT_MAX);
            gamma->entries.green[index] = dc_fixpt_from_fraction(green, SLATE_DM_LUT_MAX);
            gamma->entries.blue[index] = dc_fixpt_from_fraction(blue, SLATE_DM_LUT_MAX);
        }
    }
}

/* DRM's S31.32 is sign-magnitude; DC's fixed31_32 is two's complement. */
static struct fixed31_32 slate_dm_fixpt_from_s3132(u64 value)
{
    struct fixed31_32 result;

    if (value & BIT_ULL(63))
        value = -(s64)(value & ~BIT_ULL(63));

    result.value = value;
    return result;
}

/* __drm_ctm_to_dc_matrix: the 3x3 CTM as DC's 3x4 gamut remap, fourth column zero. */
static void slate_dm_ctm_to_matrix(const struct drm_color_ctm *ctm, struct fixed31_32 *matrix)
{
    int index;

    for (index = 0; index < 12; index++)
        matrix[index] = index % 4 == 3 ? dc_fixpt_zero : slate_dm_fixpt_from_s3132(ctm->matrix[index - index / 4]);
}

/* amdgpu_dm_verify_lut_sizes: degamma takes 4096 entries, gamma 4096 or legacy 256. */
int slate_dm_color_verify(const struct drm_crtc_state *state)
{
    u32 size;

    slate_dm_blob_lut(state->degamma_lut, &size);
    if (state->degamma_lut && size != SLATE_DM_LUT_ENTRIES)
        return -EINVAL;

    slate_dm_blob_lut(state->gamma_lut, &size);
    if (state->gamma_lut && size != SLATE_DM_LUT_ENTRIES && size != SLATE_DM_LEGACY_LUT_ENTRIES)
        return -EINVAL;

    return 0;
}

/* __set_legacy_tf and __set_output_tf: a gamma LUT on an sRGB base, as DC's regamma. */
static int slate_dm_output_tf(struct dc_color_caps *caps, struct dc_transfer_func *tf,
                              const struct drm_color_lut *lut, u32 size, bool legacy)
{
    struct calculate_buffer buffer = { 0 };
    struct dc_gamma *gamma = dc_create_gamma();
    bool done;

    if (!gamma)
        return -ENOMEM;

    slate_dm_color_init();
    buffer.buffer_index = -1;
    gamma->type = legacy ? GAMMA_RGB_256 : GAMMA_CUSTOM;
    gamma->num_entries = size;
    slate_dm_lut_to_gamma(lut, gamma, legacy);

    if (legacy) {
        tf->type = TF_TYPE_DISTRIBUTED_POINTS;
        tf->tf = TRANSFER_FUNCTION_SRGB;
        done = mod_color_calculate_regamma_params(tf, gamma, true, false, NULL, &buffer);
    } else {
        /* A linear base: the colour module builds the curve with its degamma path. */
        tf->type = TF_TYPE_DISTRIBUTED_POINTS;
        tf->tf = TRANSFER_FUNCTION_LINEAR;
        done = mod_color_calculate_degamma_params(caps, tf, gamma, true);
    }

    dc_gamma_release(&gamma);
    return done ? 0 : -ENOMEM;
}

/* Classify whether planes on this CRTC need custom DPP degamma or implicit sRGB degamma
 * without mutating a live shared dc_stream_state during atomic_check. */
void slate_dm_color_classify_crtc(struct slate_dm_crtc_state *state)
{
    const struct drm_color_lut *degamma, *regamma;
    u32 degamma_size, regamma_size;

    degamma = slate_dm_blob_lut(state->base.degamma_lut, &degamma_size);
    regamma = slate_dm_blob_lut(state->base.gamma_lut, &regamma_size);
    state->cm_has_degamma = degamma && !slate_dm_lut_linear(degamma, degamma_size);
    state->cm_is_degamma_srgb = regamma && regamma_size == SLATE_DM_LEGACY_LUT_ENTRIES;
}

/* Build output transfer function and CTM gamut remap into distinct destination structs so
 * live colour updates never mutate dc->current_state in place or self-alias memcpy. */
int slate_dm_color_build_crtc(struct slate_dm_crtc_state *state, struct dc_transfer_func *out_tf,
                              struct colorspace_transform *gamut_remap)
{
    struct dc_color_caps *caps = state->stream ? &state->stream->ctx->dc->caps.color : NULL;
    const struct drm_color_lut *regamma;
    u32 regamma_size;
    int error = 0;

    memset(out_tf, 0, sizeof(*out_tf));
    memset(gamut_remap, 0, sizeof(*gamut_remap));
    slate_dm_color_classify_crtc(state);
    regamma = slate_dm_blob_lut(state->base.gamma_lut, &regamma_size);

    if (regamma && regamma_size == SLATE_DM_LEGACY_LUT_ENTRIES) {
        error = slate_dm_output_tf(caps, out_tf, regamma, regamma_size, true);
    } else if (regamma && !slate_dm_lut_linear(regamma, regamma_size)) {
        error = slate_dm_output_tf(caps, out_tf, regamma, regamma_size, false);
    } else {
        out_tf->type = TF_TYPE_BYPASS;
        out_tf->tf = TRANSFER_FUNCTION_LINEAR;
    }

    if (state->base.ctm) {
        slate_dm_ctm_to_matrix(state->base.ctm->data, gamut_remap->matrix);
        gamut_remap->enable_remap = true;
    } else {
        gamut_remap->enable_remap = false;
    }

    return error;
}

/* amdgpu_dm_check_crtc_color_mgmt on a newly-created, unshared stream during modeset. */
int slate_dm_color_update_crtc(struct slate_dm_crtc_state *state)
{
    struct dc_stream_state *stream = state->stream;
    int error;

    if (!stream)
        return 0;

    error = slate_dm_color_build_crtc(state, &stream->out_transfer_func, &stream->gamut_remap_matrix);
    stream->csc_color_matrix.enable_adjustment = false;
    return error;
}

/* Build a plane's DPP degamma transfer function into a distinct destination struct. */
int slate_dm_color_build_plane_tf(const struct slate_dm_crtc_state *crtc, struct dc_color_caps *caps,
                                  struct dc_transfer_func *in_tf)
{
    const struct drm_color_lut *lut;
    struct dc_gamma *gamma;
    u32 size;
    bool done;

    memset(in_tf, 0, sizeof(*in_tf));
    in_tf->type = TF_TYPE_BYPASS;
    in_tf->tf = TRANSFER_FUNCTION_LINEAR;

    if (!crtc || (!crtc->cm_has_degamma && !crtc->cm_is_degamma_srgb))
        return 0;

    if (!crtc->cm_has_degamma) {
        in_tf->type = TF_TYPE_PREDEFINED;
        in_tf->tf = TRANSFER_FUNCTION_SRGB;
        return 0;
    }

    lut = slate_dm_blob_lut(crtc->base.degamma_lut, &size);
    gamma = dc_create_gamma();
    if (!gamma)
        return -ENOMEM;

    slate_dm_color_init();
    gamma->type = GAMMA_CUSTOM;
    gamma->num_entries = size;
    slate_dm_lut_to_gamma(lut, gamma, false);
    in_tf->type = TF_TYPE_DISTRIBUTED_POINTS;
    in_tf->tf = crtc->cm_is_degamma_srgb ? TRANSFER_FUNCTION_SRGB : TRANSFER_FUNCTION_LINEAR;
    done = mod_color_calculate_degamma_params(caps, in_tf, gamma, true);
    dc_gamma_release(&gamma);

    return done ? 0 : -ENOMEM;
}

/* map_crtc_degamma_to_dc_plane on a newly-created, unshared dc_plane_state. */
int slate_dm_color_update_plane(const struct slate_dm_crtc_state *crtc, struct dc_plane_state *plane)
{
    plane->gamut_remap_matrix.enable_remap = false;
    plane->input_csc_color_matrix.enable_adjustment = false;
    return slate_dm_color_build_plane_tf(crtc, &plane->ctx->dc->caps.color, &plane->in_transfer_func);
}
