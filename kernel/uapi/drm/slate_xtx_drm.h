/* SPDX-License-Identifier: MIT OR GPL-2.0-only WITH Linux-syscall-note */
/*
 * Module: kernel.uapi.slate_xtx_drm
 * Purpose: Slate's own ioctl beside the unchanged amdgpu UAPI: the VRAM reserve.
 * Created: 2026-12-09
 * Architecture: drm_bridge.c registers DRM_IOCTL_SLATE_XTX_RESERVE far above the
 * amdgpu numbers; src/uapi/reserve.rs mirrors the layout and runs it, and
 * tools/slate-xtx-ctl uses it. Mesa never sees it.
 */

#ifndef SLATE_XTX_DRM_H
#define SLATE_XTX_DRM_H

#include "amdgpu_drm.h"

/* Relative to DRM_COMMAND_BASE; amdgpu ends at 0x1B, so upstream growth cannot collide soon. */
#define DRM_SLATE_XTX_RESERVE 0x40

/* Only fill in the ledger figures. */
#define SLATE_XTX_RESERVE_OP_QUERY 0
/* Set the calling process's application reservation to bytes; 0 clears it. */
#define SLATE_XTX_RESERVE_OP_SET_APP 1
/* Mark the calling process as a desktop client (DRM master or CAP_SYS_ADMIN). */
#define SLATE_XTX_RESERVE_OP_REGISTER_DESKTOP 2
/* Set the reserved VRAM minimum to bytes, at least 512 MiB (CAP_SYS_ADMIN). */
#define SLATE_XTX_RESERVE_OP_SET_RESERVED_VRAM 3
/* Set a per-file power plan while this DRM fd stays open (0=clear, 1=saver, 2=balanced, 3=gaming, 4=compute). */
#define SLATE_XTX_RESERVE_OP_SET_APP_POWER 4

/*
 * A reservation belongs to the process (thread group) and ends when its last file
 * on the device closes. Every call, also a refused one, returns the figures below.
 */
struct drm_slate_xtx_reserve {
    __u32 op;
    __u32 flags;
    __u64 bytes;
    __u64 vram_bytes;
    __u64 kernel_floor;
    __u64 reserved_vram;
    __u64 app_reserved;
    __u64 protected_total;
    __u64 client_reserved;
};

#define DRM_IOCTL_SLATE_XTX_RESERVE \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_SLATE_XTX_RESERVE, struct drm_slate_xtx_reserve)

#endif
