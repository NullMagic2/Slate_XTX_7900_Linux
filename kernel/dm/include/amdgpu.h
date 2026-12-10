/* SPDX-License-Identifier: MIT OR GPL-2.0-only */
/*
 * Module: kernel.dm.include.amdgpu
 * Purpose: the two amdgpu facts vendored DC reads: the DRM device and the ATOM context.
 * Created: 2026-12-09
 * Architecture: DC's dc.c and bios command tables cast dc_context.driver_context to
 * struct amdgpu_device; kernel/dm points it at this struct, and the ATOM calls run
 * Slate's Rust interpreter through kernel/dm/dm_services.c.
 */

#ifndef SLATE_XTX_DM_AMDGPU_H
#define SLATE_XTX_DM_AMDGPU_H

#include <linux/types.h>
#include <drm/drm_device.h>

struct atom_context;

struct amdgpu_mode_info {
    struct atom_context *atom_context;
};

struct amdgpu_device {
    struct drm_device *ddev;
    struct amdgpu_mode_info mode_info;
};

static inline struct drm_device *adev_to_drm(struct amdgpu_device *adev)
{
    return adev->ddev;
}

int amdgpu_atom_execute_table(struct atom_context *ctx, int index, uint32_t *params, int params_size);
bool amdgpu_atom_parse_cmd_header(struct atom_context *ctx, int index, uint8_t *frev, uint8_t *crev);

#endif
