// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.reserve_bridge
 * Purpose: kernel services of the reserve (M06): its module parameters, the sysfs
 * attribute group, dmem cgroup regions and charges, and caller identity.
 * Created: 2026-12-09
 * Architecture: kernel/reserve.rs calls these one action at a time; pci_bridge.c
 * hands slate_xtx_reserve_groups to the driver core, which creates the files after
 * probe and removes them before remove. Show and store forward to Rust, which owns
 * every value and every check.
 */

#include <linux/capability.h>
#include <linux/device.h>
#include <linux/err.h>
#include <linux/kernel.h>
#include <linux/moduleparam.h>
#include <linux/pci.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/sysfs.h>

#include <drm/drm_auth.h>
#include <drm/drm_file.h>

#include "bridge.h"
#include "kernel_api.h"

#ifdef SLATE_XTX_HAVE_DMEM_CGROUP
#include <linux/cgroup_dmem.h>
#endif

/* Defaults mirrored in src/reserve: ledger::DEFAULT_RESERVED_VRAM_MB, pool::DEFAULT_RESERVE_MB. */
static unsigned int slate_xtx_reserved_vram_mb = 2048;
module_param_named(reserved_vram_mb, slate_xtx_reserved_vram_mb, uint, 0444);
MODULE_PARM_DESC(reserved_vram_mb, "VRAM in MiB ordinary apps never get (default 2048, at least 512); "
                                   "change at runtime through the device's reserve/reserved_vram_mb");

static unsigned int slate_xtx_reserve_sysram_mb = 96;
module_param_named(reserve_sysram_mb, slate_xtx_reserve_sysram_mb, uint, 0444);
MODULE_PARM_DESC(reserve_sysram_mb, "System RAM emergency pool in MiB (default 96, 16 to 1024)");

u32 slate_xtx_bridge_param_reserved_vram_mb(void)
{
    return slate_xtx_reserved_vram_mb;
}

u32 slate_xtx_bridge_param_reserve_sysram_mb(void)
{
    return slate_xtx_reserve_sysram_mb;
}

u64 slate_xtx_bridge_current_tgid(void)
{
    return (u64)task_tgid_nr(current);
}

/* Bits mirrored in src/uapi/reserve.rs privilege. */
#define SLATE_XTX_PRIVILEGE_MASTER (1u << 0)
#define SLATE_XTX_PRIVILEGE_SYS_ADMIN (1u << 1)

u32 slate_xtx_bridge_reserve_privileges(u64 drm_file)
{
    struct drm_file *file = (struct drm_file *)(uintptr_t)drm_file;
    u32 bits = 0;

    if (drm_is_current_master(file))
        bits |= SLATE_XTX_PRIVILEGE_MASTER;

    if (capable(CAP_SYS_ADMIN))
        bits |= SLATE_XTX_PRIVILEGE_SYS_ADMIN;

    return bits;
}

/* ---- dmem cgroup: present from 6.14 when CONFIG_CGROUP_DMEM is set */

#if defined(SLATE_XTX_HAVE_DMEM_CGROUP) && IS_ENABLED(CONFIG_CGROUP_DMEM)

struct slate_xtx_dmem_charge {
    struct dmem_cgroup_pool_state *pool;
    u64 bytes;
};

/* The region is named as TTM names it (drmm_cgroup_register_region), "drm/<device>/vram0". */
int slate_xtx_bridge_dmem_register(u64 pdev, u64 bytes, u64 *handle)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct dmem_cgroup_region *region;
#ifdef SLATE_XTX_HAVE_DMEM_CGROUP_INIT
    /* 7.4 takes a parameter block; Slate offers no reclaim callback for dmem.max. */
    struct dmem_cgroup_init init = { .size = bytes };

    region = dmem_cgroup_register_region(&init, "drm/%s/vram0", pci_name(device));
#else
    region = dmem_cgroup_register_region(bytes, "drm/%s/vram0", pci_name(device));
#endif

    if (IS_ERR(region))
        return PTR_ERR(region);

    if (!region)
        return -ENODEV;

    *handle = (u64)(uintptr_t)region;
    return 0;
}

void slate_xtx_bridge_dmem_unregister(u64 handle)
{
    dmem_cgroup_unregister_region((struct dmem_cgroup_region *)(uintptr_t)handle);
}

/* Charges the current task's cgroup; -ENOSPC at its dmem.max, 0 with no handle when
 * there is no region. */
int slate_xtx_bridge_dmem_charge(u64 region, u64 bytes, u64 *handle)
{
    struct dmem_cgroup_pool_state *pool = NULL;
    struct dmem_cgroup_pool_state *limit = NULL;
    struct slate_xtx_dmem_charge *charge;
    int error;

    *handle = 0;
    if (!region)
        return 0;

    charge = kmalloc(sizeof(*charge), GFP_KERNEL);
    if (!charge)
        return -ENOMEM;

    error = dmem_cgroup_try_charge((struct dmem_cgroup_region *)(uintptr_t)region, bytes, &pool, &limit);
    if (limit)
        dmem_cgroup_pool_state_put(limit);

    if (error) {
        kfree(charge);
        return -ENOSPC;
    }

    charge->pool = pool;
    charge->bytes = bytes;
    *handle = (u64)(uintptr_t)charge;
    return 0;
}

void slate_xtx_bridge_dmem_uncharge(u64 handle)
{
    struct slate_xtx_dmem_charge *charge = (struct slate_xtx_dmem_charge *)(uintptr_t)handle;

    dmem_cgroup_uncharge(charge->pool, charge->bytes);
    kfree(charge);
}

/* Not evictable for others while the cgroup is under its dmem.min or dmem.low
 * (ttm_bo_evict_valuable's first pass, which honours low). */
u32 slate_xtx_bridge_dmem_protected(u64 handle)
{
    struct slate_xtx_dmem_charge *charge = (struct slate_xtx_dmem_charge *)(uintptr_t)handle;
    bool hit_low = false;

    return !dmem_cgroup_state_evict_valuable(NULL, charge->pool, false, &hit_low);
}

#else

int slate_xtx_bridge_dmem_register(u64 pdev, u64 bytes, u64 *handle)
{
    *handle = 0;
    return -ENODEV;
}

void slate_xtx_bridge_dmem_unregister(u64 handle)
{
}

int slate_xtx_bridge_dmem_charge(u64 region, u64 bytes, u64 *handle)
{
    *handle = 0;
    return 0;
}

void slate_xtx_bridge_dmem_uncharge(u64 handle)
{
}

u32 slate_xtx_bridge_dmem_protected(u64 handle)
{
    return 0;
}

#endif

/* ---- sysfs: the device's reserve/ directory (RS06) */

/* Attribute numbers mirrored in src/reserve/telemetry.rs Attribute, in that order. */
enum slate_xtx_reserve_attribute {
    SLATE_XTX_RESERVE_SYSRAM_MB,
    SLATE_XTX_RESERVE_POOL_USED_KB,
    SLATE_XTX_RESERVE_POOL,
    SLATE_XTX_KERNEL_FLOOR_MB,
    SLATE_XTX_KERNEL_FLOOR,
    SLATE_XTX_RESERVED_VRAM_MB,
    SLATE_XTX_DESKTOP_FLOOR_MB,
    SLATE_XTX_APP_RESERVED_MB,
    SLATE_XTX_PROTECTED_TOTAL_MB,
    SLATE_XTX_RESERVE_CLIENTS,
    SLATE_XTX_VRAM_MOVES,
    SLATE_XTX_MEM_INFO_VRAM_TOTAL,
    SLATE_XTX_MEM_INFO_VRAM_USED,
    SLATE_XTX_MEM_INFO_VIS_VRAM_TOTAL,
    SLATE_XTX_MEM_INFO_VIS_VRAM_USED,
    SLATE_XTX_MEM_INFO_GTT_TOTAL,
    SLATE_XTX_MEM_INFO_GTT_USED,
    SLATE_XTX_SHARED_GUI_MB,
};

struct slate_xtx_reserve_attr {
    struct device_attribute attr;
    u32 index;
};

static u64 slate_xtx_reserve_cookie(struct device *dev)
{
    return (u64)(uintptr_t)dev_get_drvdata(dev);
}

static ssize_t slate_xtx_reserve_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    struct slate_xtx_reserve_attr *entry = container_of(attr, struct slate_xtx_reserve_attr, attr);

    return slate_xtx_rust_reserve_show(slate_xtx_reserve_cookie(dev), entry->index, (u8 *)buf, PAGE_SIZE);
}

static ssize_t slate_xtx_reserve_store(struct device *dev, struct device_attribute *attr, const char *buf,
                                       size_t count)
{
    struct slate_xtx_reserve_attr *entry = container_of(attr, struct slate_xtx_reserve_attr, attr);
    u64 value;
    int error = kstrtou64(buf, 0, &value);

    if (error)
        return error;

    error = slate_xtx_rust_reserve_store(slate_xtx_reserve_cookie(dev), entry->index, value);
    return error ? error : (ssize_t)count;
}

#define SLATE_XTX_RESERVE_RO(file, number)                                                \
    static struct slate_xtx_reserve_attr slate_xtx_attr_##file = {                        \
        .attr = __ATTR(file, 0444, slate_xtx_reserve_show, NULL),                         \
        .index = number,                                                                  \
    }

#define SLATE_XTX_RESERVE_RW(file, number)                                                \
    static struct slate_xtx_reserve_attr slate_xtx_attr_##file = {                        \
        .attr = __ATTR(file, 0644, slate_xtx_reserve_show, slate_xtx_reserve_store),      \
        .index = number,                                                                  \
    }

SLATE_XTX_RESERVE_RO(reserve_sysram_mb, SLATE_XTX_RESERVE_SYSRAM_MB);
SLATE_XTX_RESERVE_RO(reserve_pool_used_kb, SLATE_XTX_RESERVE_POOL_USED_KB);
SLATE_XTX_RESERVE_RO(reserve_pool, SLATE_XTX_RESERVE_POOL);
SLATE_XTX_RESERVE_RO(kernel_floor_mb, SLATE_XTX_KERNEL_FLOOR_MB);
SLATE_XTX_RESERVE_RO(kernel_floor, SLATE_XTX_KERNEL_FLOOR);
SLATE_XTX_RESERVE_RW(reserved_vram_mb, SLATE_XTX_RESERVED_VRAM_MB);
SLATE_XTX_RESERVE_RW(shared_gui_mb, SLATE_XTX_SHARED_GUI_MB);
SLATE_XTX_RESERVE_RO(desktop_floor_mb, SLATE_XTX_DESKTOP_FLOOR_MB);
SLATE_XTX_RESERVE_RO(app_reserved_mb, SLATE_XTX_APP_RESERVED_MB);
SLATE_XTX_RESERVE_RO(protected_total_mb, SLATE_XTX_PROTECTED_TOTAL_MB);
SLATE_XTX_RESERVE_RO(reserve_clients, SLATE_XTX_RESERVE_CLIENTS);
SLATE_XTX_RESERVE_RO(vram_moves, SLATE_XTX_VRAM_MOVES);
SLATE_XTX_RESERVE_RO(mem_info_vram_total, SLATE_XTX_MEM_INFO_VRAM_TOTAL);
SLATE_XTX_RESERVE_RO(mem_info_vram_used, SLATE_XTX_MEM_INFO_VRAM_USED);
SLATE_XTX_RESERVE_RO(mem_info_vis_vram_total, SLATE_XTX_MEM_INFO_VIS_VRAM_TOTAL);
SLATE_XTX_RESERVE_RO(mem_info_vis_vram_used, SLATE_XTX_MEM_INFO_VIS_VRAM_USED);
SLATE_XTX_RESERVE_RO(mem_info_gtt_total, SLATE_XTX_MEM_INFO_GTT_TOTAL);
SLATE_XTX_RESERVE_RO(mem_info_gtt_used, SLATE_XTX_MEM_INFO_GTT_USED);

static struct attribute *slate_xtx_reserve_attrs[] = {
    &slate_xtx_attr_reserve_sysram_mb.attr.attr,
    &slate_xtx_attr_reserve_pool_used_kb.attr.attr,
    &slate_xtx_attr_reserve_pool.attr.attr,
    &slate_xtx_attr_kernel_floor_mb.attr.attr,
    &slate_xtx_attr_kernel_floor.attr.attr,
    &slate_xtx_attr_reserved_vram_mb.attr.attr,
    &slate_xtx_attr_shared_gui_mb.attr.attr,
    &slate_xtx_attr_desktop_floor_mb.attr.attr,
    &slate_xtx_attr_app_reserved_mb.attr.attr,
    &slate_xtx_attr_protected_total_mb.attr.attr,
    &slate_xtx_attr_reserve_clients.attr.attr,
    &slate_xtx_attr_vram_moves.attr.attr,
    NULL,
};

static const struct attribute_group slate_xtx_reserve_group = {
    .name = "reserve",
    .attrs = slate_xtx_reserve_attrs,
};

/* amdgpu's mem_info_* files, directly in the device directory where tools look for them. */
static struct attribute *slate_xtx_mem_info_attrs[] = {
    &slate_xtx_attr_mem_info_vram_total.attr.attr,
    &slate_xtx_attr_mem_info_vram_used.attr.attr,
    &slate_xtx_attr_mem_info_vis_vram_total.attr.attr,
    &slate_xtx_attr_mem_info_vis_vram_used.attr.attr,
    &slate_xtx_attr_mem_info_gtt_total.attr.attr,
    &slate_xtx_attr_mem_info_gtt_used.attr.attr,
    NULL,
};

static const struct attribute_group slate_xtx_mem_info_group = {
    .attrs = slate_xtx_mem_info_attrs,
};

const struct attribute_group *slate_xtx_reserve_groups[] = {
    &slate_xtx_reserve_group,
    &slate_xtx_mem_info_group,
    NULL,
};
