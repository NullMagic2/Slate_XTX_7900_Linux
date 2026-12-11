// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.drm_bridge
 * Purpose: register the DRM device as amdgpu and forward every ioctl to Rust.
 * Created: 2026-12-09
 * Ported from: amdgpu_drv.c amdgpu_kms_driver and amdgpu_ioctls_kms, Linux 7.4-rc6.
 * Architecture: Rust asks for registration through slate_xtx_bridge_drm_register
 * once it has claimed the device; each ioctl is forwarded to slate_xtx_rust_ioctl
 * inside drm_dev_enter, so unplug waits for Rust handlers to leave.
 */

#include <linux/pci.h>

#include <drm/drm_atomic_helper.h>
#include <drm/drm_device.h>
#include <drm/drm_drv.h>
#include <drm/drm_file.h>
#include <drm/drm_gem.h>
#include <drm/drm_gem_framebuffer_helper.h>
#include <drm/drm_mode_config.h>
#include <drm/drm_ioctl.h>
#include <drm/drm_prime.h>

/* The vendored reference UAPI, not the possibly older copy in the kernel tree. */
#include "uapi/drm/amdgpu_drm.h"
#include "uapi/drm/slate_xtx_drm.h"

#include "bridge.h"
#include "kernel_api.h"

/* From 6.13 the fbdev console is a DRM client whose probe the driver names. */
#ifdef SLATE_XTX_HAVE_DRM_CLIENT_SETUP
#include <drm/drm_fbdev_ttm.h>
#endif

/* Date string upstream reported before drm_driver.date was removed in 6.14. */
#define SLATE_XTX_DRM_DATE "20150101"

/* Mode limits amdgpu_dm_initialize_drm_device sets for DCN 3.2. */
#define SLATE_XTX_MAX_FB_DIMENSION 16384
#define SLATE_XTX_PREFERRED_DEPTH 24

/* drm_file driver_priv holds the Rust file id plus one, so zero means "not opened". */
static u32 slate_xtx_file_id(struct drm_file *file)
{
    return (u32)((u64)(uintptr_t)file->driver_priv - 1);
}

static int slate_xtx_forward(struct drm_device *drm, struct drm_file *file, u32 number, void *data, u32 size)
{
    int result;
    int index;

    if (!file->driver_priv)
        return -ENODEV;

    if (!drm_dev_enter(drm, &index))
        return -ENODEV;

    result = slate_xtx_rust_ioctl((u64)(uintptr_t)drm->dev_private, slate_xtx_file_id(file), (u64)(uintptr_t)file,
                                  number, data, size);

    drm_dev_exit(index);
    return result;
}

/* One wrapper per ioctl, because DRM handlers do not receive the ioctl number. */
#define SLATE_XTX_FORWARDER(name, ioctl)                                          \
    static int slate_xtx_ioctl_##name(struct drm_device *drm, void *data,         \
                                      struct drm_file *file)                      \
    {                                                                             \
        return slate_xtx_forward(drm, file, DRM_##ioctl, data,                    \
                                 _IOC_SIZE(DRM_IOCTL_##ioctl));                   \
    }

SLATE_XTX_FORWARDER(gem_create, AMDGPU_GEM_CREATE)
SLATE_XTX_FORWARDER(gem_mmap, AMDGPU_GEM_MMAP)
SLATE_XTX_FORWARDER(ctx, AMDGPU_CTX)
SLATE_XTX_FORWARDER(bo_list, AMDGPU_BO_LIST)
SLATE_XTX_FORWARDER(cs, AMDGPU_CS)
SLATE_XTX_FORWARDER(info, AMDGPU_INFO)
SLATE_XTX_FORWARDER(gem_metadata, AMDGPU_GEM_METADATA)
SLATE_XTX_FORWARDER(gem_wait_idle, AMDGPU_GEM_WAIT_IDLE)
SLATE_XTX_FORWARDER(gem_va, AMDGPU_GEM_VA)
SLATE_XTX_FORWARDER(wait_cs, AMDGPU_WAIT_CS)
SLATE_XTX_FORWARDER(gem_op, AMDGPU_GEM_OP)
SLATE_XTX_FORWARDER(gem_userptr, AMDGPU_GEM_USERPTR)
SLATE_XTX_FORWARDER(wait_fences, AMDGPU_WAIT_FENCES)
SLATE_XTX_FORWARDER(vm, AMDGPU_VM)
SLATE_XTX_FORWARDER(fence_to_handle, AMDGPU_FENCE_TO_HANDLE)
SLATE_XTX_FORWARDER(sched, AMDGPU_SCHED)
SLATE_XTX_FORWARDER(userq, AMDGPU_USERQ)
SLATE_XTX_FORWARDER(userq_signal, AMDGPU_USERQ_SIGNAL)
SLATE_XTX_FORWARDER(userq_wait, AMDGPU_USERQ_WAIT)
SLATE_XTX_FORWARDER(gem_list_handles, AMDGPU_GEM_LIST_HANDLES)
SLATE_XTX_FORWARDER(proc_options, AMDGPU_PROC_OPTIONS)
SLATE_XTX_FORWARDER(ualink_handle, AMDGPU_UALINK_HANDLE)
SLATE_XTX_FORWARDER(slate_reserve, SLATE_XTX_RESERVE)

/* Flags match upstream: only SCHED needs the master; every other ioctl renders. */
#define SLATE_XTX_RENDER (DRM_AUTH | DRM_RENDER_ALLOW)

static const struct drm_ioctl_desc slate_xtx_ioctls[] = {
    DRM_IOCTL_DEF_DRV(AMDGPU_GEM_CREATE, slate_xtx_ioctl_gem_create, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_CTX, slate_xtx_ioctl_ctx, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_VM, slate_xtx_ioctl_vm, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_SCHED, slate_xtx_ioctl_sched, DRM_MASTER),
    DRM_IOCTL_DEF_DRV(AMDGPU_BO_LIST, slate_xtx_ioctl_bo_list, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_FENCE_TO_HANDLE, slate_xtx_ioctl_fence_to_handle, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_GEM_MMAP, slate_xtx_ioctl_gem_mmap, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_GEM_WAIT_IDLE, slate_xtx_ioctl_gem_wait_idle, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_CS, slate_xtx_ioctl_cs, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_INFO, slate_xtx_ioctl_info, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_WAIT_CS, slate_xtx_ioctl_wait_cs, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_WAIT_FENCES, slate_xtx_ioctl_wait_fences, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_GEM_METADATA, slate_xtx_ioctl_gem_metadata, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_GEM_VA, slate_xtx_ioctl_gem_va, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_GEM_OP, slate_xtx_ioctl_gem_op, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_GEM_USERPTR, slate_xtx_ioctl_gem_userptr, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_USERQ, slate_xtx_ioctl_userq, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_USERQ_SIGNAL, slate_xtx_ioctl_userq_signal, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_USERQ_WAIT, slate_xtx_ioctl_userq_wait, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_GEM_LIST_HANDLES, slate_xtx_ioctl_gem_list_handles, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_PROC_OPTIONS, slate_xtx_ioctl_proc_options, SLATE_XTX_RENDER),
    DRM_IOCTL_DEF_DRV(AMDGPU_UALINK_HANDLE, slate_xtx_ioctl_ualink_handle, SLATE_XTX_RENDER),
    /* Slate's VRAM reserve (M06); render nodes may set their own reservation. */
    DRM_IOCTL_DEF_DRV(SLATE_XTX_RESERVE, slate_xtx_ioctl_slate_reserve, SLATE_XTX_RENDER),
};

/* Every file gets a Rust id with its own VM (amdgpu_driver_open_kms). */
static int slate_xtx_drm_open(struct drm_device *drm, struct drm_file *file)
{
    int index;
    s64 id;

    /* Pair with drm_dev_unplug: drain a VM creation already in progress and
     * reject a late open before it can look up a retired device slot. */
    if (!drm_dev_enter(drm, &index))
        return -ENODEV;

    id = slate_xtx_rust_file_open((u64)(uintptr_t)drm->dev_private, (u64)(uintptr_t)file);
    if (id < 0)
        dev_warn_ratelimited(drm->dev, "open by %s[%d] failed: %lld\n", current->comm, task_tgid_nr(current), id);
    else
        file->driver_priv = (void *)(uintptr_t)(id + 1);

    drm_dev_exit(index);
    return id < 0 ? (int)id : 0;
}

/* Runs after the DRM core closed every GEM handle of the file. */
static void slate_xtx_drm_postclose(struct drm_device *drm, struct drm_file *file)
{
    if (file->driver_priv)
        slate_xtx_rust_file_close((u64)(uintptr_t)drm->dev_private, slate_xtx_file_id(file));

    file->driver_priv = NULL;
}

/* DRM master marks the compositor: its process becomes a desktop client of the reserve. */
static void slate_xtx_drm_master_set(struct drm_device *drm, struct drm_file *file, bool from_open)
{
    if (file->driver_priv)
        slate_xtx_rust_master_changed((u64)(uintptr_t)drm->dev_private, slate_xtx_file_id(file), 1);
}

static void slate_xtx_drm_master_drop(struct drm_device *drm, struct drm_file *file)
{
    if (file->driver_priv)
        slate_xtx_rust_master_changed((u64)(uintptr_t)drm->dev_private, slate_xtx_file_id(file), 0);
}

/*
 * amdgpu_mode_dumb_create: a linear, CPU-visible VRAM buffer made through the same
 * GEM_CREATE path Mesa uses; Rust picks the pitch and size (slate_xtx_rust_dumb_layout).
 */
static int slate_xtx_dumb_create(struct drm_file *file, struct drm_device *drm, struct drm_mode_create_dumb *args)
{
    union drm_amdgpu_gem_create create = { 0 };
    struct drm_gem_object *object;
    u64 size = 0;
    u32 pitch = 0;
    int error;

    error = slate_xtx_rust_dumb_layout(args->width, args->height, args->bpp, &pitch, &size);
    if (error)
        return error;

    create.in.bo_size = size;
    create.in.alignment = PAGE_SIZE;
    create.in.domains = AMDGPU_GEM_DOMAIN_VRAM;
    /* Unlike amdgpu_mode_dumb_create's internal allocation, this goes through
     * GEM_CREATE's user flag mask. pin_scanout requires contiguous VRAM when
     * moving the buffer into the display window, before vmap or scanout. */
    create.in.domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | AMDGPU_GEM_CREATE_CPU_GTT_USWC;

    error = slate_xtx_forward(drm, file, DRM_AMDGPU_GEM_CREATE, &create, sizeof(create));
    if (error)
        return error;

    /* Kernel maps of a dumb buffer (the fbdev console) go through the VRAM BAR. */
    object = drm_gem_object_lookup(file, create.out.handle);
    if (object) {
        slate_xtx_ugem_set_dumb(object);
        drm_gem_object_put(object);
    }

    args->pitch = pitch;
    args->size = size;
    args->handle = create.out.handle;
    return 0;
}

/* fops.owner pins the module while any file is open, so rmmod waits for clients. */
DEFINE_DRM_GEM_FOPS(slate_xtx_fops);

/*
 * Atomic modesetting through the DRM helpers, as amdgpu_dm does. Until display
 * (M10) adds CRTCs, planes and connectors the card offers KMS with no outputs.
 */
static const struct drm_mode_config_funcs slate_xtx_mode_funcs = {
    .fb_create = drm_gem_fb_create,
    .atomic_check = drm_atomic_helper_check,
    .atomic_commit = drm_atomic_helper_commit,
};

/* The mode config is DRM-managed, so drm_dev_put frees it with the device. */
static int slate_xtx_mode_config_init(struct drm_device *drm)
{
    int error = drmm_mode_config_init(drm);

    if (error)
        return error;

    drm->mode_config.funcs = &slate_xtx_mode_funcs;
    drm->mode_config.min_width = 0;
    drm->mode_config.min_height = 0;
    drm->mode_config.max_width = SLATE_XTX_MAX_FB_DIMENSION;
    drm->mode_config.max_height = SLATE_XTX_MAX_FB_DIMENSION;
    drm->mode_config.preferred_depth = SLATE_XTX_PREFERRED_DEPTH;
    drm->mode_config.async_page_flip = true;
    drm_mode_config_reset(drm);
    return 0;
}

/* The feature flags of amdgpu_kms_driver. */
const struct drm_driver slate_xtx_drm_driver = {
    .driver_features = DRIVER_ATOMIC | DRIVER_GEM | DRIVER_RENDER | DRIVER_MODESET | DRIVER_SYNCOBJ |
                       DRIVER_SYNCOBJ_TIMELINE,
    .gem_prime_import = slate_xtx_gem_prime_import,
    .gem_prime_import_sg_table = slate_xtx_gem_import_sg_table,
    .open = slate_xtx_drm_open,
    .debugfs_init = slate_xtx_observe_debugfs_init,
    .postclose = slate_xtx_drm_postclose,
    .master_set = slate_xtx_drm_master_set,
    .master_drop = slate_xtx_drm_master_drop,
    .dumb_create = slate_xtx_dumb_create,
    .fops = &slate_xtx_fops,
#ifdef SLATE_XTX_HAVE_PRIME_FD_HELPERS
    /* Before 6.6 GEM drivers had no PRIME default; 6.6 unexported these helpers. */
    .prime_handle_to_fd = drm_gem_prime_handle_to_fd,
    .prime_fd_to_handle = drm_gem_prime_fd_to_handle,
#endif
    .ioctls = slate_xtx_ioctls,
    .num_ioctls = ARRAY_SIZE(slate_xtx_ioctls),
    .name = SLATE_XTX_DRM_NAME,
    .desc = SLATE_XTX_DRM_DESC,
#ifdef SLATE_XTX_HAVE_DRM_DRIVER_DATE
    .date = SLATE_XTX_DRM_DATE,
#endif
    .major = SLATE_XTX_KMS_MAJOR,
    .minor = SLATE_XTX_KMS_MINOR,
    .patchlevel = SLATE_XTX_KMS_PATCHLEVEL,
#ifdef SLATE_XTX_HAVE_DRM_CLIENT_SETUP
    DRM_FBDEV_TTM_DRIVER_OPS,
#endif
};

int slate_xtx_bridge_drm_register(u64 pdev, u64 cookie, u64 *handle)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct drm_device *drm;
    int error;

    drm = drm_dev_alloc(&slate_xtx_drm_driver, &device->dev);
    if (IS_ERR(drm))
        return PTR_ERR(drm);

    drm->dev_private = (void *)(uintptr_t)cookie;

    error = slate_xtx_mode_config_init(drm);
    if (error) {
        drm_dev_put(drm);
        return error;
    }

    /* Display (M10) adds its CRTCs, planes and connectors before userspace sees the device. */
    error = slate_xtx_kms_attach(drm, cookie);
    if (error) {
        drm_dev_put(drm);
        return error;
    }

    *handle = (u64)(uintptr_t)drm;
    return 0;
}

/*
 * amdgpu_pci_probe's drm_dev_register and the fbdev client after it: the device nodes
 * appear only once the memory manager, reserve, interrupts and recovery are attached,
 * so the first open (the fbdev client's own, or userspace's) finds them ready.
 */
int slate_xtx_bridge_drm_publish(u64 handle, u64 cookie)
{
    struct drm_device *drm = (struct drm_device *)(uintptr_t)handle;
    int error;

    error = drm_dev_register(drm, 0);
    if (error)
        return error;

    slate_xtx_kms_registered(drm, cookie);
    return 0;
}

/*
 * TD03, amdgpu_pci_remove: the first step of remove. Display's late work (MST start,
 * fbdev console) must not race the unplug; unplug waits for every forwarded ioctl to
 * leave drm_dev_enter, and later ones fail. Open files stay valid until closed.
 */
void slate_xtx_bridge_drm_unplug(u64 handle)
{
    struct drm_device *drm = (struct drm_device *)(uintptr_t)handle;

    if (!drm->registered || drm->unplugged)
        return;

    slate_xtx_kms_unregistering(drm);
    drm_dev_unplug(drm);
}

void slate_xtx_bridge_drm_unregister(u64 handle)
{
    struct drm_device *drm = (struct drm_device *)(uintptr_t)handle;

    /* Unplugged first if remove did not already; then the atomic state is shut down
     * before the device and its mode config are freed. */
    slate_xtx_bridge_drm_unplug(handle);
    drm_atomic_helper_shutdown(drm);
    slate_xtx_bridge_ugem_report_leaks(drm);
    drm_dev_put(drm);
}
