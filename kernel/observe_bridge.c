// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.observe_bridge
 * Purpose: the files of M14: amdgpu_firmware_info, amdgpu_fence_info, amdgpu_gpu_recover,
 * amdgpu_ring_, amdgpu_mqd_ and amdgpu_error_NAME and the ras/ control directory in the
 * DRM minor's debugfs, the reset_mask and ras/ sysfs files, and the RAS parameters.
 * Created: 2026-12-09
 * Architecture: kernel/observe.rs asks for the files after probe and removes them first
 * at remove; every read is forwarded to Rust, which formats under its locks, and the copy
 * to userspace happens here afterwards. No policy lives here.
 */

#include <linux/debugfs.h>
#include <linux/device.h>
#include <linux/fs.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/pci.h>
#include <linux/seq_file.h>
#include <linux/slab.h>
#include <linux/sysfs.h>
#include <linux/timekeeping.h>
#include <linux/uaccess.h>
#include <linux/workqueue.h>

#include <drm/drm_device.h>
#include <drm/drm_file.h>

#include "bridge.h"

/* Device slots (MAX_DEVICES) and the rings of one device (NUM_RINGS, with room). */
#define SLATE_XTX_OBSERVE_SLOTS 4
#define SLATE_XTX_OBSERVE_RINGS 64

/* The text files kernel/observe.rs formats (its TEXT_* ids) and their buffer sizes. */
#define SLATE_XTX_OBSERVE_FIRMWARE_INFO 0
#define SLATE_XTX_OBSERVE_FENCE_INFO 1
#define SLATE_XTX_OBSERVE_RAS_REPORT 2
#define SLATE_XTX_OBSERVE_TEXT_FILES 3
#define SLATE_XTX_OBSERVE_BAD_PAGE_CNT_THRESHOLD 3
#define SLATE_XTX_OBSERVE_RAS_HW_ENABLED 4
#define SLATE_XTX_OBSERVE_RAS_ENABLED 5

/* The writable ras/ files (kernel/observe.rs WRITE_*); a command is at most a whole
 * struct ras_debug_if (80 bytes); the text form uses its first 64. */
#define SLATE_XTX_OBSERVE_RAS_CTRL 0
#define SLATE_XTX_OBSERVE_RAS_EEPROM_RESET 1
#define SLATE_XTX_OBSERVE_COMMAND_BYTES 80

/* Ring file kinds of kernel/observe.rs: the ring dump, the MQD and the error file. */
#define SLATE_XTX_OBSERVE_RING_DUMP 0
#define SLATE_XTX_OBSERVE_RING_MQD 1
#define SLATE_XTX_OBSERVE_RING_ERROR 2
#define SLATE_XTX_OBSERVE_ERROR_BYTES 32
#define SLATE_XTX_OBSERVE_TEXT_BYTES (4 * PAGE_SIZE)

/* Ring dumps are copied out one bounded chunk at a time. */
#define SLATE_XTX_OBSERVE_RING_CHUNK PAGE_SIZE

/* Sysfs attribute ids of kernel/observe.rs: reset masks 0 to 4, then the ras/ files. */
#define SLATE_XTX_OBSERVE_ENGINES 5
#define SLATE_XTX_OBSERVE_RAS_FEATURES 16
#define SLATE_XTX_OBSERVE_RAS_UMC_ERR_COUNT 17
#define SLATE_XTX_OBSERVE_RAS_BAD_PAGES 18

/* amdgpu's ras_enable, ras_mask and bad_page_threshold; Slate never reads amdgpu's. */
static int slate_xtx_ras_enable = -1;
module_param_named(ras_enable, slate_xtx_ras_enable, int, 0444);
MODULE_PARM_DESC(ras_enable, "Enable RAS features on the GPU (0 = disable, 1 = enable, -1 = auto (default))");

static uint slate_xtx_ras_mask = 0xffffffff;
module_param_named(ras_mask, slate_xtx_ras_mask, uint, 0444);
MODULE_PARM_DESC(ras_mask, "Mask of RAS features to enable (default 0xffffffff), only valid when ras_enable == 1");

static int slate_xtx_bad_page_threshold = -1;
module_param_named(bad_page_threshold, slate_xtx_bad_page_threshold, int, 0444);
MODULE_PARM_DESC(bad_page_threshold,
                 "Bad page threshold (-1 = ignore threshold (default value), 0 = disable bad page retirement, "
                 "-2 = threshold determined by a formula, 0 < threshold < max records, user-defined threshold)");

int slate_xtx_bridge_param_ras_enable(void)
{
    return slate_xtx_ras_enable;
}

u32 slate_xtx_bridge_param_ras_mask(void)
{
    return slate_xtx_ras_mask;
}

int slate_xtx_bridge_param_bad_page_threshold(void)
{
    return slate_xtx_bad_page_threshold;
}

/* A ring file asked for before the DRM debugfs directory existed. */
struct slate_xtx_observe_ring_request {
    u64 key;
    u64 size;
    u32 kind;
    char name[48];
};

/* The files of one device. Those under the DRM device directory are created by DRM's
 * debugfs_init hook (when the primary minor registers) and removed by DRM. */
struct slate_xtx_observe_slot {
    struct device *dev;
    u64 cookie;
    bool ras;
    struct dentry *root;
    struct slate_xtx_observe_ring_request requests[SLATE_XTX_OBSERVE_RINGS];
    u32 request_count;
    struct dentry *text[SLATE_XTX_OBSERVE_TEXT_FILES];
    struct dentry *gpu_recover;
    struct dentry *ras_dir;
    struct dentry *rings[SLATE_XTX_OBSERVE_RINGS];
    u32 ring_count;
    u32 engines;
    bool ras_group;
};

static struct slate_xtx_observe_slot slate_xtx_observe_slots[SLATE_XTX_OBSERVE_SLOTS];

/* ---- debugfs text files: the key holds the cookie above the file id. */

#define SLATE_XTX_OBSERVE_TEXT_SHIFT 8

static int slate_xtx_observe_text_show(struct seq_file *file, void *unused)
{
    u64 key = (u64)(uintptr_t)file->private;
    u8 *report = kmalloc(SLATE_XTX_OBSERVE_TEXT_BYTES, GFP_KERNEL);
    s64 length;

    if (!report)
        return -ENOMEM;

    length = slate_xtx_rust_observe_text(key >> SLATE_XTX_OBSERVE_TEXT_SHIFT,
                                         (u32)(key & ((1 << SLATE_XTX_OBSERVE_TEXT_SHIFT) - 1)), report,
                                         SLATE_XTX_OBSERVE_TEXT_BYTES);
    if (length > 0)
        seq_write(file, report, length);

    kfree(report);
    return length < 0 ? (int)length : 0;
}
DEFINE_SHOW_ATTRIBUTE(slate_xtx_observe_text);

/* ---- amdgpu_gpu_recover: reading it runs a full reset and prints its result. */

static int slate_xtx_observe_gpu_recover_get(void *data, u64 *value)
{
    s64 result = 0;
    int error = slate_xtx_rust_observe_gpu_recover((u64)(uintptr_t)data, &result);

    *value = (u64)result;
    return error;
}
DEFINE_DEBUGFS_ATTRIBUTE(slate_xtx_observe_gpu_recover_fops, slate_xtx_observe_gpu_recover_get, NULL, "%lld\n");

/* ---- amdgpu_ring_NAME: rptr, wptr, driver wptr, then the ring dwords. */

static ssize_t slate_xtx_observe_ring_read(struct file *file, char __user *buf, size_t size, loff_t *position)
{
    u64 key = (u64)(uintptr_t)file_inode(file)->i_private;
    size_t length = min_t(size_t, size, SLATE_XTX_OBSERVE_RING_CHUNK);
    s64 read;
    u8 *buffer;

    if (*position < 0 || (*position & 3) || (size & 3))
        return -EINVAL;
    if (!length)
        return 0;

    buffer = kmalloc(length, GFP_KERNEL);
    if (!buffer)
        return -ENOMEM;

    read = slate_xtx_rust_observe_ring_read(key, (u64)*position, buffer, length);
    if (read > 0 && copy_to_user(buf, buffer, read))
        read = -EFAULT;
    kfree(buffer);

    if (read > 0)
        *position += read;
    return read;
}

static const struct file_operations slate_xtx_observe_ring_fops = {
    .owner = THIS_MODULE,
    .read = slate_xtx_observe_ring_read,
    .llseek = default_llseek,
};

/* ---- amdgpu_mqd_NAME: the MQD bytes, any alignment (amdgpu_debugfs_mqd_read). */

static ssize_t slate_xtx_observe_mqd_read(struct file *file, char __user *buf, size_t size, loff_t *position)
{
    u64 key = (u64)(uintptr_t)file_inode(file)->i_private;
    size_t length = min_t(size_t, size, SLATE_XTX_OBSERVE_RING_CHUNK);
    s64 read;
    u8 *buffer;

    if (*position < 0)
        return -EINVAL;
    if (!length)
        return 0;

    buffer = kmalloc(length, GFP_KERNEL);
    if (!buffer)
        return -ENOMEM;

    read = slate_xtx_rust_observe_ring_read(key, (u64)*position, buffer, length);
    if (read > 0 && copy_to_user(buf, buffer, read))
        read = -EFAULT;
    kfree(buffer);

    if (read > 0)
        *position += read;
    return read;
}

static const struct file_operations slate_xtx_observe_mqd_fops = {
    .owner = THIS_MODULE,
    .read = slate_xtx_observe_mqd_read,
    .llseek = default_llseek,
};

/* ---- amdgpu_error_NAME: a signed value (base 0, as simple_attr) sets pending fences' error. */

static ssize_t slate_xtx_observe_error_write(struct file *file, const char __user *buf, size_t size,
                                             loff_t *position)
{
    u64 key = (u64)(uintptr_t)file_inode(file)->i_private;
    char text[SLATE_XTX_OBSERVE_ERROR_BYTES];
    size_t length = min_t(size_t, size, sizeof(text) - 1);
    long long value;
    int error;

    if (copy_from_user(text, buf, length))
        return -EFAULT;
    text[length] = 0;
    error = kstrtoll(strim(text), 0, &value);
    if (error)
        return error;

    error = slate_xtx_rust_observe_ring_error(key, value);
    return error ? error : (ssize_t)size;
}

static const struct file_operations slate_xtx_observe_error_fops = {
    .owner = THIS_MODULE,
    .write = slate_xtx_observe_error_write,
    .llseek = default_llseek,
};

/* ---- ras/ras_ctrl and ras/ras_eeprom_reset: the first 80 bytes of one write, at 0. */

#define SLATE_XTX_OBSERVE_WRITE_SHIFT 8

static ssize_t slate_xtx_observe_ras_write(struct file *file, const char __user *buf, size_t size, loff_t *position)
{
    u64 key = (u64)(uintptr_t)file_inode(file)->i_private;
    u8 text[SLATE_XTX_OBSERVE_COMMAND_BYTES + 1];
    size_t length = min_t(size_t, size, SLATE_XTX_OBSERVE_COMMAND_BYTES);
    s64 result;

    if (*position)
        return -EINVAL;
    memset(text, 0, sizeof(text));
    if (copy_from_user(text, buf, length))
        return -EINVAL;

    /* Upstream moves the position to the end before acting on the command. */
    *position = size;
    result = slate_xtx_rust_observe_write(key >> SLATE_XTX_OBSERVE_WRITE_SHIFT,
                                          (u32)(key & ((1 << SLATE_XTX_OBSERVE_WRITE_SHIFT) - 1)), text, length);
    if (result < 0)
        return result;
    return result > 0 ? (ssize_t)result : (ssize_t)size;
}

static const struct file_operations slate_xtx_observe_ras_write_fops = {
    .owner = THIS_MODULE,
    .write = slate_xtx_observe_ras_write,
    .llseek = default_llseek,
};

/* One RAS work item per device slot: the UMC ECC interrupt's query and page retirement
 * (the RAS IH work upstream), run outside interrupt service. */
static void slate_xtx_observe_work_run(struct work_struct *work);

static struct work_struct slate_xtx_observe_works[SLATE_XTX_OBSERVE_SLOTS] = {
    __WORK_INITIALIZER(slate_xtx_observe_works[0], slate_xtx_observe_work_run),
    __WORK_INITIALIZER(slate_xtx_observe_works[1], slate_xtx_observe_work_run),
    __WORK_INITIALIZER(slate_xtx_observe_works[2], slate_xtx_observe_work_run),
    __WORK_INITIALIZER(slate_xtx_observe_works[3], slate_xtx_observe_work_run),
};

static void slate_xtx_observe_work_run(struct work_struct *work)
{
    slate_xtx_rust_observe_work((u32)(work - slate_xtx_observe_works));
}

void slate_xtx_bridge_observe_work_queue(u32 index)
{
    if (index < SLATE_XTX_OBSERVE_SLOTS)
        queue_work(system_wq, &slate_xtx_observe_works[index]);
}

void slate_xtx_bridge_observe_work_cancel(u32 index)
{
    if (index < SLATE_XTX_OBSERVE_SLOTS)
        cancel_work_sync(&slate_xtx_observe_works[index]);
}

/* ktime_get_real_seconds for the timestamp of a saved bad-page record. */
u64 slate_xtx_bridge_real_seconds(void)
{
    return (u64)ktime_get_real_seconds();
}

/* amdgpu_ras_debugfs_create_ctrl_node: dri/N/ras with the control files and counters. */
static struct dentry *slate_xtx_observe_ras_dir(struct dentry *root, u64 cookie)
{
    struct dentry *dir = debugfs_create_dir("ras", root);
    void *ctrl = (void *)(uintptr_t)(cookie << SLATE_XTX_OBSERVE_WRITE_SHIFT | SLATE_XTX_OBSERVE_RAS_CTRL);
    void *reset = (void *)(uintptr_t)(cookie << SLATE_XTX_OBSERVE_WRITE_SHIFT | SLATE_XTX_OBSERVE_RAS_EEPROM_RESET);
    u64 text = cookie << SLATE_XTX_OBSERVE_TEXT_SHIFT;

    if (IS_ERR_OR_NULL(dir))
        return NULL;

    debugfs_create_file("ras_ctrl", 0600, dir, ctrl, &slate_xtx_observe_ras_write_fops);
    debugfs_create_file("ras_eeprom_reset", 0600, dir, reset, &slate_xtx_observe_ras_write_fops);
    debugfs_create_file("bad_page_cnt_threshold", 0444, dir,
                        (void *)(uintptr_t)(text | SLATE_XTX_OBSERVE_BAD_PAGE_CNT_THRESHOLD),
                        &slate_xtx_observe_text_fops);
    debugfs_create_file("ras_hw_enabled", 0444, dir, (void *)(uintptr_t)(text | SLATE_XTX_OBSERVE_RAS_HW_ENABLED),
                        &slate_xtx_observe_text_fops);
    debugfs_create_file("ras_enabled", 0444, dir, (void *)(uintptr_t)(text | SLATE_XTX_OBSERVE_RAS_ENABLED),
                        &slate_xtx_observe_text_fops);
    return dir;
}

/* ---- sysfs: reset masks on the PCI device and the ras/ group. */

struct slate_xtx_observe_attr {
    struct device_attribute attr;
    u32 index;
};

static ssize_t slate_xtx_observe_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    struct slate_xtx_observe_attr *entry = container_of(attr, struct slate_xtx_observe_attr, attr);

    return slate_xtx_rust_observe_show((u64)(uintptr_t)dev_get_drvdata(dev), entry->index, (u8 *)buf, PAGE_SIZE);
}

#define SLATE_XTX_OBSERVE_ATTR(file, number)                                                \
    static struct slate_xtx_observe_attr slate_xtx_observe_attr_##file = {                  \
        .attr = __ATTR(file, 0444, slate_xtx_observe_show, NULL),                           \
        .index = number,                                                                    \
    }

SLATE_XTX_OBSERVE_ATTR(gfx_reset_mask, 0);
SLATE_XTX_OBSERVE_ATTR(compute_reset_mask, 1);
SLATE_XTX_OBSERVE_ATTR(sdma_reset_mask, 2);
SLATE_XTX_OBSERVE_ATTR(vcn_reset_mask, 3);
SLATE_XTX_OBSERVE_ATTR(jpeg_reset_mask, 4);
SLATE_XTX_OBSERVE_ATTR(features, SLATE_XTX_OBSERVE_RAS_FEATURES);
SLATE_XTX_OBSERVE_ATTR(umc_err_count, SLATE_XTX_OBSERVE_RAS_UMC_ERR_COUNT);
SLATE_XTX_OBSERVE_ATTR(gpu_vram_bad_pages, SLATE_XTX_OBSERVE_RAS_BAD_PAGES);

/* In Engine order (kernel/observe.rs mask_engines bits). */
static struct device_attribute *slate_xtx_observe_masks[SLATE_XTX_OBSERVE_ENGINES] = {
    &slate_xtx_observe_attr_gfx_reset_mask.attr,  &slate_xtx_observe_attr_compute_reset_mask.attr,
    &slate_xtx_observe_attr_sdma_reset_mask.attr, &slate_xtx_observe_attr_vcn_reset_mask.attr,
    &slate_xtx_observe_attr_jpeg_reset_mask.attr,
};

static struct attribute *slate_xtx_ras_attrs[] = {
    &slate_xtx_observe_attr_features.attr.attr,
    &slate_xtx_observe_attr_umc_err_count.attr.attr,
    &slate_xtx_observe_attr_gpu_vram_bad_pages.attr.attr,
    NULL,
};

static const struct attribute_group slate_xtx_ras_group = {
    .name = "ras",
    .attrs = slate_xtx_ras_attrs,
};

/* The Slate debugfs file holding the RAS decision: ras for the first card, slotN_ras after. */
static struct dentry *slate_xtx_observe_ras_report(u32 index, u64 cookie)
{
    struct dentry *root = debugfs_lookup(SLATE_XTX_MODULE_NAME, NULL);
    struct dentry *file;
    char name[24];

    if (IS_ERR_OR_NULL(root))
        return NULL;

    if (index == 0)
        snprintf(name, sizeof(name), "ras");
    else
        snprintf(name, sizeof(name), "slot%u_ras", index);

    file = debugfs_create_file(name, 0444, root,
                               (void *)(uintptr_t)(cookie << SLATE_XTX_OBSERVE_TEXT_SHIFT | SLATE_XTX_OBSERVE_RAS_REPORT),
                               &slate_xtx_observe_text_fops);
    dput(root);
    return IS_ERR(file) ? NULL : file;
}

static struct dentry *slate_xtx_observe_ring_dentry(struct dentry *root, const struct slate_xtx_observe_ring_request *request);

/* The files under the DRM device directory (amdgpu_debugfs_init's): created once the
 * primary minor's directory exists, from the debugfs_init hook below. */
static void slate_xtx_observe_create_drm_files(struct slate_xtx_observe_slot *slot, struct dentry *root)
{
    u64 cookie = slot->cookie;
    u32 request;

    if (IS_ERR_OR_NULL(root) || slot->root)
        return;

    slot->root = root;
    slot->text[SLATE_XTX_OBSERVE_FIRMWARE_INFO] = debugfs_create_file(
        "amdgpu_firmware_info", 0444, root,
        (void *)(uintptr_t)(cookie << SLATE_XTX_OBSERVE_TEXT_SHIFT | SLATE_XTX_OBSERVE_FIRMWARE_INFO),
        &slate_xtx_observe_text_fops);
    slot->text[SLATE_XTX_OBSERVE_FENCE_INFO] = debugfs_create_file(
        "amdgpu_fence_info", 0444, root,
        (void *)(uintptr_t)(cookie << SLATE_XTX_OBSERVE_TEXT_SHIFT | SLATE_XTX_OBSERVE_FENCE_INFO),
        &slate_xtx_observe_text_fops);
    slot->gpu_recover = debugfs_create_file_unsafe("amdgpu_gpu_recover", 0444, root, (void *)(uintptr_t)cookie,
                                                   &slate_xtx_observe_gpu_recover_fops);
    if (slot->ras)
        slot->ras_dir = slate_xtx_observe_ras_dir(root, cookie);

    for (request = 0; request < slot->request_count; request++)
        slot->rings[slot->ring_count++] = slate_xtx_observe_ring_dentry(root, &slot->requests[request]);
}

/* drm_driver.debugfs_init: DRM calls it with the primary minor's directory. */
void slate_xtx_observe_debugfs_init(struct drm_minor *minor)
{
    u64 cookie = (u64)(uintptr_t)minor->dev->dev_private;
    u32 index;

    for (index = 0; index < SLATE_XTX_OBSERVE_SLOTS; index++)
        if (slate_xtx_observe_slots[index].dev && slate_xtx_observe_slots[index].cookie == cookie)
            slate_xtx_observe_create_drm_files(&slate_xtx_observe_slots[index], minor->debugfs_root);
}

/* amdgpu_debugfs_firmware_init, amdgpu_debugfs_fence_init and the reset_mask_init calls.
 * debugfs failures are not fatal, by kernel convention; sysfs failures are reported. */
int slate_xtx_bridge_observe_attach(u32 index, u64 drm_handle, u64 cookie, u32 engines, u32 ras)
{
    struct drm_device *drm = (struct drm_device *)(uintptr_t)drm_handle;
    struct slate_xtx_observe_slot *slot;
    int error = 0, status;
    u32 engine;

    if (index >= SLATE_XTX_OBSERVE_SLOTS || !drm || !drm->primary)
        return -EINVAL;

    slot = &slate_xtx_observe_slots[index];
    memset(slot, 0, sizeof(*slot));
    slot->dev = drm->dev;

    slot->cookie = cookie;
    slot->ras = ras;
    /* Already registered (attach after drm_dev_register): DRM's hook has run. */
    if (drm->registered)
        slate_xtx_observe_create_drm_files(slot, drm->primary->debugfs_root);
    slot->text[SLATE_XTX_OBSERVE_RAS_REPORT] = slate_xtx_observe_ras_report(index, cookie);

    for (engine = 0; engine < SLATE_XTX_OBSERVE_ENGINES; engine++) {
        if (!(engines & (1u << engine)))
            continue;
        status = device_create_file(slot->dev, slate_xtx_observe_masks[engine]);
        if (status)
            error = status;
        else
            slot->engines |= 1u << engine;
    }

    /* amdgpu_ras_fs_init: the ras/ directory exists only when the SKU has RAS on. */
    if (ras) {
        status = sysfs_create_group(&slot->dev->kobj, &slate_xtx_ras_group);
        if (status)
            error = status;
        else
            slot->ras_group = true;
    }

    return error;
}

/* amdgpu_debugfs_ring_init: the ring dump (ring_size + 12 bytes), the MQD and the
 * write-only error file of one ring. */
int slate_xtx_bridge_observe_ring_file(u32 index, u64 key, u32 kind, const u8 *name, u64 length, u64 size)
{
    static const char *const prefixes[] = { "amdgpu_ring_", "amdgpu_mqd_", "amdgpu_error_" };
    struct slate_xtx_observe_ring_request *request;
    struct slate_xtx_observe_slot *slot;

    if (index >= SLATE_XTX_OBSERVE_SLOTS || kind > SLATE_XTX_OBSERVE_RING_ERROR)
        return -EINVAL;
    slot = &slate_xtx_observe_slots[index];
    if (!slot->dev || slot->ring_count >= SLATE_XTX_OBSERVE_RINGS)
        return -ENOSPC;

    if (slot->request_count >= SLATE_XTX_OBSERVE_RINGS)
        return -ENOSPC;

    request = &slot->requests[slot->request_count++];
    request->key = key;
    request->kind = kind;
    request->size = kind == SLATE_XTX_OBSERVE_RING_ERROR ? 0 : size;
    /* The name is not NUL terminated; snprintf truncates it to the buffer. */
    snprintf(request->name, sizeof(request->name), "%s%.*s", prefixes[kind],
             (int)min_t(u64, length, sizeof(request->name)), (const char *)name);

    /* Already registered (a ring added later): create it now. */
    if (slot->root)
        slot->rings[slot->ring_count++] = slate_xtx_observe_ring_dentry(slot->root, request);
    return 0;
}

static struct dentry *slate_xtx_observe_ring_dentry(struct dentry *root, const struct slate_xtx_observe_ring_request *request)
{
    const struct file_operations *fops;
    umode_t mode = 0444;
    struct dentry *file;

    switch (request->kind) {
    case SLATE_XTX_OBSERVE_RING_MQD:
        fops = &slate_xtx_observe_mqd_fops;
        break;
    case SLATE_XTX_OBSERVE_RING_ERROR:
        fops = &slate_xtx_observe_error_fops;
        mode = 0200;
        break;
    default:
        fops = &slate_xtx_observe_ring_fops;
        break;
    }

    /* debugfs_create_file_size returns nothing on newer kernels; its size is set here. */
    file = debugfs_create_file(request->name, mode, root, (void *)(uintptr_t)request->key, fops);
    if (!IS_ERR_OR_NULL(file))
        d_inode(file)->i_size = request->size;
    return file;
}

void slate_xtx_bridge_observe_detach(u32 index)
{
    struct slate_xtx_observe_slot *slot;
    u32 engine, text;

    if (index >= SLATE_XTX_OBSERVE_SLOTS)
        return;
    slot = &slate_xtx_observe_slots[index];

    /* Files under the DRM device directory belong to DRM's removal (drm_dev_unregister
     * takes the directory recursively, and may already have run); removing them here
     * again would touch freed dentries. Only the RAS report, in the module's own
     * directory, is ours to remove. */
    for (text = 0; text < SLATE_XTX_OBSERVE_TEXT_FILES; text++)
        if (text == SLATE_XTX_OBSERVE_RAS_REPORT)
            debugfs_remove(slot->text[text]);

    if (slot->dev) {
        for (engine = 0; engine < SLATE_XTX_OBSERVE_ENGINES; engine++)
            if (slot->engines & (1u << engine))
                device_remove_file(slot->dev, slate_xtx_observe_masks[engine]);
        if (slot->ras_group)
            sysfs_remove_group(&slot->dev->kobj, &slate_xtx_ras_group);
    }

    memset(slot, 0, sizeof(*slot));
}
