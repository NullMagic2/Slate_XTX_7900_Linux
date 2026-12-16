// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.kms_bridge
 * Purpose: the display bridge (M10): creates and frees the display manager for Rust,
 * runs its lifecycle steps on the display thread, passes display interrupts in and
 * attaches the KMS objects to the DRM device.
 * Created: 2026-12-09
 * Architecture: src/display asks through slate_xtx_bridge_display_*; each step runs on
 * the manager's ordered workqueue, so DC starts on a fresh kernel stack whatever depth
 * the Rust caller is at, and steps never overlap with hotplug work. drm_bridge.c calls
 * slate_xtx_kms_attach between drm_dev_alloc and drm_dev_register.
 */

#include <linux/completion.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/slab.h>
#include <linux/workqueue.h>

#include <drm/drm_atomic.h>
#include <drm/drm_device.h>
#include <drm/drm_print.h>
#if defined(SLATE_XTX_HAVE_DRM_CLIENT_SETUP)
#include <drm/clients/drm_client_setup.h>
#elif defined(SLATE_XTX_HAVE_DRM_FBDEV_TTM)
#include <drm/drm_fbdev_ttm.h>
#elif defined(SLATE_XTX_HAVE_DRM_FBDEV_GENERIC)
#include <drm/drm_fbdev_generic.h>
#elif defined(SLATE_XTX_HAVE_FB_HELPER_GENERIC)
#include <drm/drm_fb_helper.h>
#endif

#include "bridge.h"
#include "dm/dm.h"

/* One manager per bound card, by Rust cookie (cookie - 1 indexes Rust's slots). */
#define SLATE_XTX_DISPLAY_DEVICES 4

/* Steps only the bridge itself asks for, on top of the SLATE_XTX_DISPLAY_OP_* ones. */
#define SLATE_XTX_DISPLAY_OP_SW_INIT 100
#define SLATE_XTX_DISPLAY_OP_DETECT_BOOT 101

/* How long a power update waits before retrying a busy device. */
#define SLATE_XTX_DISPLAY_POWER_RETRY_MS 100

/* DC kinds travel in the top byte of an arena handle; kernel addresses have 0xff there. */
#define SLATE_XTX_DC_KIND_SHIFT 56
#define SLATE_XTX_DC_POINTER_MASK ((1ULL << SLATE_XTX_DC_KIND_SHIFT) - 1)
#define SLATE_XTX_KERNEL_TOP_BYTE (0xffULL << SLATE_XTX_DC_KIND_SHIFT)

static struct slate_dm *slate_xtx_display_managers[SLATE_XTX_DISPLAY_DEVICES];

/* amdgpu's freesync_video: offer FreeSync video modes (fixed rates below the highest
 * refresh at the same raster) and switch between them without a modeset. */
unsigned int slate_dm_freesync_video;
module_param_named(freesync_video, slate_dm_freesync_video, uint, 0444);
MODULE_PARM_DESC(freesync_video, "Offer FreeSync video modes for media playback (0 = off, the default; 1 = on)");

static void slate_dm_fbdev_work(struct work_struct *work);

struct slate_dm *slate_dm_lookup(u64 cookie)
{
    if (cookie == 0 || cookie > SLATE_XTX_DISPLAY_DEVICES)
        return NULL;

    return READ_ONCE(slate_xtx_display_managers[cookie - 1]);
}

/* The manager whose card is this device, for callbacks keyed by struct device. */
struct slate_dm *slate_dm_lookup_device(struct device *device)
{
    int index;

    for (index = 0; index < SLATE_XTX_DISPLAY_DEVICES; index++) {
        struct slate_dm *dm = READ_ONCE(slate_xtx_display_managers[index]);

        if (dm && &dm->pdev->dev == device)
            return dm;
    }

    return NULL;
}

struct slate_dm_job {
    struct work_struct work;
    struct slate_dm *dm;
    u32 op;
    u64 argument;
    u64 result;
    int status;
    struct completion done;
};

static void slate_dm_job_run(struct work_struct *work)
{
    struct slate_dm_job *job = container_of(work, struct slate_dm_job, work);
    struct slate_dm *dm = job->dm;

    switch (job->op) {
    case SLATE_XTX_DISPLAY_OP_SW_INIT:
        job->status = slate_dm_dmub_sw_init(dm);
        break;
    case SLATE_XTX_DISPLAY_OP_DETECT_BOOT:
        slate_dm_detect_boot(dm);
        job->status = 0;
        break;
    case SLATE_XTX_DISPLAY_OP_HW_INIT:
        job->status = slate_dm_hw_init(dm, (u32)job->argument);
        break;
    case SLATE_XTX_DISPLAY_OP_HW_FINI:
        slate_dm_hw_fini(dm);
        job->status = 0;
        break;
    case SLATE_XTX_DISPLAY_OP_SUSPEND:
        job->status = slate_dm_suspend(dm, &job->result);
        break;
    case SLATE_XTX_DISPLAY_OP_RESUME:
        job->status = slate_dm_resume(dm, job->argument);
        break;
    case SLATE_XTX_DISPLAY_OP_FREEZE:
        job->status = slate_dm_freeze(dm, &job->result);
        break;
    case SLATE_XTX_DISPLAY_OP_REPLAY:
        job->status = slate_dm_replay(dm, job->argument);
        break;
    case SLATE_XTX_DISPLAY_OP_HOLD_STATIC:
        slate_dm_hold_static(dm);
        job->status = 0;
        break;
    default:
        job->status = -EINVAL;
        break;
    }

    complete(&job->done);
}

/* Runs one step on the display thread and waits for it; the caller's stack only
 * holds this frame while DC works on its own. */
static int slate_dm_run(struct slate_dm *dm, u32 op, u64 argument, u64 *result)
{
    struct slate_dm_job job = { 0 };

    job.dm = dm;
    job.op = op;
    job.argument = argument;
    init_completion(&job.done);
    INIT_WORK_ONSTACK(&job.work, slate_dm_job_run);
    queue_work(dm->wq, &job.work);
    wait_for_completion(&job.done);
    destroy_work_on_stack(&job.work);

    if (result)
        *result = job.result;

    return job.status;
}

/* Applies the outputs to power (PM05, PM10); the device lock may be held by a thread
 * waiting on the display, so a busy device retries later instead of waiting. */
static void slate_dm_power_work(struct work_struct *work)
{
    struct slate_dm *dm = container_of(to_delayed_work(work), struct slate_dm, power_work);

    if (slate_xtx_rust_display_apply_power(dm->setup.cookie) == -EBUSY)
        schedule_delayed_work(&dm->power_work, msecs_to_jiffies(SLATE_XTX_DISPLAY_POWER_RETRY_MS));
}

static void slate_dm_destroy(struct slate_dm *dm)
{
    u64 cookie = dm->setup.cookie;

    if (cookie && cookie <= SLATE_XTX_DISPLAY_DEVICES && slate_xtx_display_managers[cookie - 1] == dm)
        WRITE_ONCE(slate_xtx_display_managers[cookie - 1], NULL);

    if (dm->wq) {
        if (dm->dc)
            slate_dm_run(dm, SLATE_XTX_DISPLAY_OP_HW_FINI, 0, NULL);

        cancel_work_sync(&dm->hotplug_work);
        destroy_workqueue(dm->wq);
    }

    if (dm->power_work.work.func) {
        cancel_delayed_work_sync(&dm->power_work);
    }

    slate_dm_dmub_sw_fini(dm);
    kfree(dm);
}

/* dm_sw_init: the manager, its thread and the DMUB service's windows. */
int slate_xtx_bridge_display_create(const struct slate_xtx_display_setup *setup, u64 *handle)
{
    extern const struct cgs_ops slate_dm_cgs_ops;
    struct slate_dm *dm;
    u64 bios_address = 0;
    u64 bios_bytes = 0;
    int error;

    if (!setup->cookie || setup->cookie > SLATE_XTX_DISPLAY_DEVICES)
        return -EINVAL;

    dm = kzalloc(sizeof(*dm), GFP_KERNEL);
    if (!dm)
        return -ENOMEM;

    dm->setup = *setup;
    dm->pdev = (struct pci_dev *)(uintptr_t)setup->pdev;
    dm->mmio = slate_xtx_bar_base(setup->registers, &dm->mmio_bytes);
    dm->vram = slate_xtx_bar_base(setup->vram_bar, &dm->vram_bytes);
    dm->dmub_fw = (const struct firmware *)(uintptr_t)setup->dmcub_firmware;
    dm->adev.mode_info.atom_context = (struct atom_context *)dm;
    dm->cgs.ops = &slate_dm_cgs_ops;
    mutex_init(&dm->dc_lock);
    mutex_init(&dm->audio_lock);
    spin_lock_init(&dm->irq_lock);
    init_waitqueue_head(&dm->thaw);
    INIT_WORK(&dm->hotplug_work, slate_dm_hotplug_work);
    INIT_WORK(&dm->mst_start_work, slate_dm_mst_start_work);
    INIT_WORK(&dm->fbdev_work, slate_dm_fbdev_work);
    INIT_DELAYED_WORK(&dm->power_work, slate_dm_power_work);

    error = slate_xtx_bridge_buffer_view(setup->vbios, &bios_address, &bios_bytes);
    if (error || !dm->mmio || !dm->vram || !dm->dmub_fw || setup->vbios_offset + setup->vbios_length > bios_bytes ||
        setup->pool_offset + setup->pool_bytes > dm->vram_bytes) {
        kfree(dm);
        return error ? error : -EINVAL;
    }

    dm->bios = (const u8 *)(uintptr_t)bios_address + setup->vbios_offset;
    dm->bios_size = setup->vbios_length;

    dm->wq = alloc_ordered_workqueue("slate_xtx_dc%llu", WQ_MEM_RECLAIM, setup->cookie);
    if (!dm->wq) {
        kfree(dm);
        return -ENOMEM;
    }

    error = slate_dm_run(dm, SLATE_XTX_DISPLAY_OP_SW_INIT, 0, NULL);
    if (error) {
        slate_dm_destroy(dm);
        return error;
    }

    WRITE_ONCE(slate_xtx_display_managers[setup->cookie - 1], dm);
    *handle = (u64)(uintptr_t)dm;
    return 0;
}

int slate_xtx_bridge_display_op(u64 handle, u32 op, u64 argument, u64 *result)
{
    struct slate_dm *dm = (struct slate_dm *)(uintptr_t)handle;

    if (!dm || op < SLATE_XTX_DISPLAY_OP_HW_INIT || op > SLATE_XTX_DISPLAY_OP_HOLD_STATIC)
        return -EINVAL;

    return slate_dm_run(dm, op, argument, result);
}

/* Frees what one Rust owner held: the manager, a frozen DC state, a saved atomic
 * state, or one arena reference to a DC object. */
void slate_xtx_bridge_display_release(u32 kind, u64 handle)
{
    switch (kind) {
    case SLATE_XTX_DISPLAY_KIND_MANAGER:
        slate_dm_destroy((struct slate_dm *)(uintptr_t)handle);
        break;
    case SLATE_XTX_DISPLAY_KIND_STATE:
        dc_state_release((struct dc_state *)(uintptr_t)handle);
        break;
    case SLATE_XTX_DISPLAY_KIND_ATOMIC_STATE:
        drm_atomic_state_put((struct drm_atomic_state *)(uintptr_t)handle);
        break;
    case SLATE_XTX_DISPLAY_KIND_DC_OBJECT:
        slate_dm_release_dc_object((u32)(handle >> SLATE_XTX_DC_KIND_SHIFT),
                                   (void *)(uintptr_t)((handle & SLATE_XTX_DC_POINTER_MASK) | SLATE_XTX_KERNEL_TOP_BYTE));
        break;
    default:
        WARN_ONCE(1, "slate_xtx_7900: unknown display object kind %u\n", kind);
        break;
    }
}

void slate_xtx_bridge_display_irq(u64 handle, u32 src_id, u32 context)
{
    struct slate_dm *dm = (struct slate_dm *)(uintptr_t)handle;

    if (dm)
        slate_dm_irq(dm, src_id, context);
}

/* Between drm_dev_alloc and drm_dev_register: CRTCs, planes and connectors, then the
 * boot detection on the display thread. A card without display stays headless. */
int slate_xtx_kms_attach(struct drm_device *drm, u64 cookie)
{
    struct slate_dm *dm = slate_dm_lookup(cookie);
    int error;

    if (!dm || !dm->hw_ready)
        return 0;

    error = slate_dm_kms_init(dm, drm);
    if (error)
        return error;

    /* Audio is best effort, as upstream: a card without it still displays. */
    if (slate_dm_audio_init(dm))
        drm_warn(drm, "HDMI/DP audio component not registered\n");

    return slate_dm_run(dm, SLATE_XTX_DISPLAY_OP_DETECT_BOOT, 0, NULL);
}

/* The fbdev console (amdgpu_fbdev setup in amdgpu_pci_probe): DRM's generic fbdev
 * emulation draws into a shadow buffer and copies damage into the dumb framebuffer,
 * which memory_bridge.c maps through the VRAM BAR while it sits pinned in the scanout
 * window. The emulation's first modeset runs here, on the display thread. */
static void slate_dm_fbdev_work(struct work_struct *work)
{
    struct slate_dm *dm = container_of(work, struct slate_dm, fbdev_work);

    if (!dm->drm || !dm->num_crtcs)
        return;

#if defined(SLATE_XTX_HAVE_DRM_CLIENT_SETUP)
    drm_client_setup(dm->drm, NULL);
#elif defined(SLATE_XTX_HAVE_DRM_FBDEV_TTM)
    drm_fbdev_ttm_setup(dm->drm, 32);
#elif defined(SLATE_XTX_HAVE_DRM_FBDEV_GENERIC)
    drm_fbdev_generic_setup(dm->drm, 32);
#elif defined(SLATE_XTX_HAVE_FB_HELPER_GENERIC)
    /* Before 6.4 the shadow is optional; without it fbcon would draw over the BAR. */
    dm->drm->mode_config.prefer_shadow_fbdev = true;
    drm_fbdev_generic_setup(dm->drm, 32);
#endif
}

/* After drm_dev_register, on the display thread: MST hubs boot detection found enter
 * MST mode, so their displays appear as connectors, then the fbdev console starts. */
void slate_xtx_kms_registered(struct drm_device *drm, u64 cookie)
{
    struct slate_dm *dm = slate_dm_lookup(cookie);
    unsigned long flags;

    if (!dm || dm->drm != drm)
        return;

    spin_lock_irqsave(&dm->irq_lock, flags);
    dm->restore_enabled = true;
    spin_unlock_irqrestore(&dm->irq_lock, flags);

    queue_work(dm->wq, &dm->mst_start_work);
    queue_work(dm->wq, &dm->fbdev_work);
}

/* Before drm_dev_unplug: late work either ran or never will. */
void slate_xtx_kms_unregistering(struct drm_device *drm)
{
    struct slate_dm *dm = slate_dm_lookup((u64)(uintptr_t)drm->dev_private);
    unsigned long flags;
    int i;

    if (!dm || dm->drm != drm)
        return;

    /* Close the enqueue gate before draining the independent HDMI workers.
     * Recovery can still run on dm->wq while a modeset finishes. */
    spin_lock_irqsave(&dm->irq_lock, flags);
    dm->restore_enabled = false;
    spin_unlock_irqrestore(&dm->irq_lock, flags);
    for (i = 0; i < dm->num_connectors; i++) {
        if (dm->connectors[i])
            cancel_work_sync(&dm->connectors[i]->restore_work);
    }

    cancel_work_sync(&dm->fbdev_work);
    cancel_work_sync(&dm->mst_start_work);
}

/* The VRAM BAR mapping of a card with display, for dumb-buffer kernel maps. */
void __iomem *slate_xtx_kms_vram(struct drm_device *drm, resource_size_t *bytes)
{
    struct slate_dm *dm = slate_dm_lookup((u64)(uintptr_t)drm->dev_private);

    if (!dm || dm->drm != drm || !dm->hw_ready || dm->lost)
        return NULL;

    *bytes = dm->vram_bytes;
    return dm->vram;
}
