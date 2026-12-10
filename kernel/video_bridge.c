// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.video_bridge
 * Purpose: kernel services of M11: the per-device delayed work that gates idle VCN and
 * JPEG instances, the vcnfw_log parameter and its debugfs log files, and the DRM CRTC
 * lookup of AMDGPU_INFO_CRTC_FROM_ID.
 * Created: 2026-12-09
 * Architecture: kernel/video.rs arms and cancels the work and does the gating under the
 * device lock; this file only owns the work items and calls back into Rust by slot
 * index, as the power bridge's GFXOFF work does. kernel/info.rs asks for CRTC indices.
 */

#include <linux/debugfs.h>
#include <linux/fs.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/workqueue.h>

#include <drm/drm_crtc.h>
#include <drm/drm_device.h>
#include <drm/drm_file.h>

#include "bridge.h"

/* One idle work per device slot (mirrors MAX_DEVICES). */
#define SLATE_XTX_VIDEO_SLOTS 4

static void slate_xtx_video_work_run(struct work_struct *work);

static struct delayed_work slate_xtx_video_works[SLATE_XTX_VIDEO_SLOTS] = {
    __DELAYED_WORK_INITIALIZER(slate_xtx_video_works[0], slate_xtx_video_work_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_video_works[1], slate_xtx_video_work_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_video_works[2], slate_xtx_video_work_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_video_works[3], slate_xtx_video_work_run, 0),
};

static void slate_xtx_video_work_run(struct work_struct *work)
{
    struct delayed_work *delayed = to_delayed_work(work);

    slate_xtx_rust_video_work((u32)(delayed - slate_xtx_video_works));
}

/* A newer use moves the deadline, as end_use's cancel and schedule pair does upstream. */
void slate_xtx_bridge_video_work_schedule(u32 index, u64 delay_ms)
{
    if (index >= SLATE_XTX_VIDEO_SLOTS)
        return;

    mod_delayed_work(system_wq, &slate_xtx_video_works[index], msecs_to_jiffies(delay_ms));
}

void slate_xtx_bridge_video_work_cancel(u32 index)
{
    if (index >= SLATE_XTX_VIDEO_SLOTS)
        return;

    cancel_delayed_work_sync(&slate_xtx_video_works[index]);
}

/* AMDGPU_INFO_CRTC_FROM_ID: the CRTC's index, which is amdgpu_crtc->crtc_id because
 * display creates the CRTCs in OTG order. */
int slate_xtx_bridge_crtc_index(u64 drm_file, u32 object_id, u32 *index)
{
    struct drm_file *file = (struct drm_file *)(uintptr_t)drm_file;
    struct drm_crtc *crtc;

    crtc = drm_crtc_find(file->minor->dev, file, object_id);
    if (!crtc)
        return -EINVAL;

    *index = drm_crtc_index(crtc);
    return 0;
}

/* amdgpu's vcnfw_log: the VCN firmware writes a log readable from debugfs (off by default). */
static int slate_xtx_vcnfw_log;
module_param_named(vcnfw_log, slate_xtx_vcnfw_log, int, 0444);
MODULE_PARM_DESC(vcnfw_log, "Enable vcnfw log(0 = disable (default value), 1 = enable)");

u32 slate_xtx_bridge_param_vcnfw_log(void)
{
    return slate_xtx_vcnfw_log != 0;
}

/* AMDGPU_VCNFW_LOG_SIZE, and the two VCN instances of Navi 31. */
#define SLATE_XTX_VCNFW_LOG_SIZE (32 * 1024)
#define SLATE_XTX_VCN_INSTANCES 2

static struct dentry *slate_xtx_vcn_fwlog_files[SLATE_XTX_VIDEO_SLOTS][SLATE_XTX_VCN_INSTANCES];

/* amdgpu_debugfs_vcn_fwlog_read: Rust reads the log under the device lock and moves its
 * read pointer; the copy to userspace happens here, after the lock. */
static ssize_t slate_xtx_vcn_fwlog_read(struct file *file, char __user *buf, size_t size, loff_t *pos)
{
    uintptr_t key = (uintptr_t)file_inode(file)->i_private;
    size_t capacity = min_t(size_t, size, SLATE_XTX_VCNFW_LOG_SIZE);
    s64 read;
    u8 *buffer;

    if (!capacity)
        return 0;

    buffer = kmalloc(capacity, GFP_KERNEL);
    if (!buffer)
        return -ENOMEM;

    read = slate_xtx_rust_vcn_fwlog_read(key / SLATE_XTX_VCN_INSTANCES, key % SLATE_XTX_VCN_INSTANCES, buffer,
                                         capacity);
    if (read > 0 && copy_to_user(buf, buffer, read))
        read = -EFAULT;
    kfree(buffer);

    if (read > 0)
        *pos += read;
    return read;
}

static const struct file_operations slate_xtx_vcn_fwlog_fops = {
    .owner = THIS_MODULE,
    .read = slate_xtx_vcn_fwlog_read,
    .llseek = default_llseek,
};

/* amdgpu_debugfs_vcn_fwlog_init, in Slate's debugfs directory: amdgpu_vcn_N_fwlog for the
 * first card, with a slot prefix for the others. */
int slate_xtx_bridge_vcn_fwlog_create(u32 index, u32 instance)
{
    struct dentry *root, *file;
    char name[48];

    if (index >= SLATE_XTX_VIDEO_SLOTS || instance >= SLATE_XTX_VCN_INSTANCES)
        return -EINVAL;

    root = debugfs_lookup(SLATE_XTX_MODULE_NAME, NULL);
    if (IS_ERR_OR_NULL(root))
        return -ENOENT;

    if (index == 0)
        snprintf(name, sizeof(name), "amdgpu_vcn_%u_fwlog", instance);
    else
        snprintf(name, sizeof(name), "slot%u_amdgpu_vcn_%u_fwlog", index, instance);

    /* debugfs_create_file_size returns nothing on newer kernels; its size is set here. */
    file = debugfs_create_file(name, 0444, root, (void *)(uintptr_t)(index * SLATE_XTX_VCN_INSTANCES + instance),
                               &slate_xtx_vcn_fwlog_fops);
    dput(root);
    if (IS_ERR_OR_NULL(file))
        return -ENOMEM;
    d_inode(file)->i_size = SLATE_XTX_VCNFW_LOG_SIZE;

    slate_xtx_vcn_fwlog_files[index][instance] = file;
    return 0;
}

void slate_xtx_bridge_vcn_fwlog_remove(u32 index)
{
    u32 instance;

    if (index >= SLATE_XTX_VIDEO_SLOTS)
        return;

    for (instance = 0; instance < SLATE_XTX_VCN_INSTANCES; instance++) {
        debugfs_remove(slate_xtx_vcn_fwlog_files[index][instance]);
        slate_xtx_vcn_fwlog_files[index][instance] = NULL;
    }
}
