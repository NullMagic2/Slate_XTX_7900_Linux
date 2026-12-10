// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.sys_bridge
 * Purpose: firmware images for Rust owners, the debugfs reports and module services.
 * Created: 2026-12-09
 * Architecture: pci_bridge.c calls slate_xtx_services_init and _exit around PCI
 * driver registration; they bring up the workqueue in async_bridge.c and the
 * debugfs directory. The owners and firmware files print what the Rust report
 * exports format; Rust owns the counters, the PSP state and the format.
 */

#include <linux/debugfs.h>
#include <linux/firmware.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/seq_file.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/uaccess.h>

#include "bridge.h"

/* Room for the owner report; one short line per owner kind. */
#define SLATE_XTX_OWNER_REPORT_BYTES PAGE_SIZE

/* debugfs file holding the live and created count of every owner kind. */
#define SLATE_XTX_OWNERS_FILE "owners"
#define SLATE_XTX_OWNERS_MODE 0444

/* debugfs file with firmware files, ucode table, PSP state and version gates; the
 * report is about 6 KiB, so four pages leave room. */
#define SLATE_XTX_FIRMWARE_FILE "firmware"
#define SLATE_XTX_FIRMWARE_MODE 0444
#define SLATE_XTX_FIRMWARE_REPORT_BYTES (4 * PAGE_SIZE)

/* debugfs file with recovery status, counters, timeout config and last reset trace; root
 * writes one fault-injection command (reset, reset-psp, halt-mes, hang-gfx, hang-compute,
 * hang-sdma) for the recovery suites. Rust parses it (src/recovery/inject.rs). */
#define SLATE_XTX_RECOVERY_FILE "recovery"
#define SLATE_XTX_RECOVERY_MODE 0644
#define SLATE_XTX_RECOVERY_REPORT_BYTES PAGE_SIZE
#define SLATE_XTX_RECOVERY_COMMAND_BYTES 32

static struct dentry *slate_xtx_debugfs_root;

int slate_xtx_bridge_firmware_request(u64 pdev, const u8 *name, u64 length, u64 *handle, u64 *size)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    const struct firmware *image;
    char *path;
    int error;

    path = kmemdup_nul((const char *)name, length, GFP_KERNEL);
    if (!path)
        return -ENOMEM;

    /* Missing optional blobs are normal (tracker FW05), so no warning is printed. */
    error = firmware_request_nowarn(&image, path, &device->dev);
    kfree(path);
    if (error)
        return error;

    *handle = (u64)(uintptr_t)image;
    *size = image->size;
    return 0;
}

int slate_xtx_bridge_firmware_copy(u64 handle, u64 offset, u8 *destination, u64 length)
{
    const struct firmware *image = (const struct firmware *)(uintptr_t)handle;

    if (offset > image->size || length > image->size - offset)
        return -EINVAL;

    memcpy(destination, image->data + offset, length);
    return 0;
}

void slate_xtx_bridge_firmware_release(u64 handle)
{
    release_firmware((const struct firmware *)(uintptr_t)handle);
}

static int slate_xtx_owners_show(struct seq_file *file, void *unused)
{
    u8 *report = kmalloc(SLATE_XTX_OWNER_REPORT_BYTES, GFP_KERNEL);
    s64 length;

    if (!report)
        return -ENOMEM;

    length = slate_xtx_rust_owner_report(report, SLATE_XTX_OWNER_REPORT_BYTES);
    if (length > 0)
        seq_write(file, report, length);

    kfree(report);
    return 0;
}
DEFINE_SHOW_ATTRIBUTE(slate_xtx_owners);

/* debugfs file with SMU state, clocks, sensors, profile, OverDrive, GFXOFF, runtime PM
 * and the idle memory-clock policy (M09); root only. */
#define SLATE_XTX_POWER_FILE "power"
#define SLATE_XTX_POWER_MODE 0400
#define SLATE_XTX_POWER_REPORT_BYTES 8192

static int slate_xtx_power_show(struct seq_file *file, void *unused)
{
    u8 *report = kmalloc(SLATE_XTX_POWER_REPORT_BYTES, GFP_KERNEL);
    s64 length;

    if (!report)
        return -ENOMEM;

    length = slate_xtx_rust_power_report(report, SLATE_XTX_POWER_REPORT_BYTES);
    if (length > 0)
        seq_write(file, report, length);

    kfree(report);
    return 0;
}
DEFINE_SHOW_ATTRIBUTE(slate_xtx_power);

/* debugfs file with the display pool, validation arenas and active outputs (M10). */
#define SLATE_XTX_DISPLAY_FILE "display"
#define SLATE_XTX_DISPLAY_MODE 0444
#define SLATE_XTX_DISPLAY_REPORT_BYTES PAGE_SIZE

static int slate_xtx_display_show(struct seq_file *file, void *unused)
{
    u8 *report = kmalloc(SLATE_XTX_DISPLAY_REPORT_BYTES, GFP_KERNEL);
    s64 length;

    if (!report)
        return -ENOMEM;

    length = slate_xtx_rust_display_report(report, SLATE_XTX_DISPLAY_REPORT_BYTES);
    if (length > 0)
        seq_write(file, report, length);

    kfree(report);
    return 0;
}
DEFINE_SHOW_ATTRIBUTE(slate_xtx_display);

static int slate_xtx_firmware_show(struct seq_file *file, void *unused)
{
    u8 *report = kmalloc(SLATE_XTX_FIRMWARE_REPORT_BYTES, GFP_KERNEL);
    s64 length;

    if (!report)
        return -ENOMEM;

    length = slate_xtx_rust_firmware_report(report, SLATE_XTX_FIRMWARE_REPORT_BYTES);
    if (length > 0)
        seq_write(file, report, length);

    kfree(report);
    return 0;
}
DEFINE_SHOW_ATTRIBUTE(slate_xtx_firmware);

static int slate_xtx_recovery_show(struct seq_file *file, void *unused)
{
    u8 *report = kmalloc(SLATE_XTX_RECOVERY_REPORT_BYTES, GFP_KERNEL);
    s64 length;

    if (!report)
        return -ENOMEM;

    length = slate_xtx_rust_recovery_report(report, SLATE_XTX_RECOVERY_REPORT_BYTES);
    if (length > 0)
        seq_write(file, report, length);

    kfree(report);
    return 0;
}
static int slate_xtx_recovery_open(struct inode *inode, struct file *file)
{
    return single_open(file, slate_xtx_recovery_show, inode->i_private);
}

static ssize_t slate_xtx_recovery_write(struct file *file, const char __user *buffer, size_t count, loff_t *position)
{
    u8 command[SLATE_XTX_RECOVERY_COMMAND_BYTES];
    int error;

    if (count > sizeof(command))
        return -EINVAL;
    if (copy_from_user(command, buffer, count))
        return -EFAULT;

    error = slate_xtx_rust_recovery_inject(command, count);
    return error ? error : (ssize_t)count;
}

static const struct file_operations slate_xtx_recovery_fops = {
    .owner = THIS_MODULE,
    .open = slate_xtx_recovery_open,
    .read = seq_read,
    .write = slate_xtx_recovery_write,
    .llseek = seq_lseek,
    .release = single_release,
};

/* debugfs failures are not fatal, by kernel convention; the driver works without it. */
int slate_xtx_services_init(void)
{
    int error = slate_xtx_async_init();

    if (error)
        return error;

    slate_xtx_debugfs_root = debugfs_create_dir(SLATE_XTX_MODULE_NAME, NULL);
    debugfs_create_file(SLATE_XTX_POWER_FILE, SLATE_XTX_POWER_MODE, slate_xtx_debugfs_root, NULL,
                        &slate_xtx_power_fops);
    debugfs_create_file(SLATE_XTX_OWNERS_FILE, SLATE_XTX_OWNERS_MODE, slate_xtx_debugfs_root, NULL,
                        &slate_xtx_owners_fops);
    debugfs_create_file(SLATE_XTX_FIRMWARE_FILE, SLATE_XTX_FIRMWARE_MODE, slate_xtx_debugfs_root, NULL,
                        &slate_xtx_firmware_fops);
    debugfs_create_file(SLATE_XTX_RECOVERY_FILE, SLATE_XTX_RECOVERY_MODE, slate_xtx_debugfs_root, NULL,
                        &slate_xtx_recovery_fops);
    debugfs_create_file(SLATE_XTX_DISPLAY_FILE, SLATE_XTX_DISPLAY_MODE, slate_xtx_debugfs_root, NULL,
                        &slate_xtx_display_fops);
    return 0;
}

void slate_xtx_services_exit(void)
{
    debugfs_remove_recursive(slate_xtx_debugfs_root);
    slate_xtx_debugfs_root = NULL;
    slate_xtx_async_exit();
}
