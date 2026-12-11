// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.power_bridge
 * Purpose: the power module parameters, the power sysfs files (with gpu_od/fan_ctrl),
 * hwmon, runtime PM helpers, the GFXOFF delayed work and the platform facts for M09.
 * Created: 2026-12-09
 * Ported from: amdgpu_pm.c (sysfs, od_kobj and hwmon), amdgpu_drv.c runtime PM and
 * amdgpu_device.c amdgpu_device_partner_bandwidth, Linux 7.4-rc6.
 * Architecture: every callback forwards into kernel/power.rs; nothing here decides
 * policy. Files are visible as Rust reported at attach.
 */

#include <linux/device.h>
#include <linux/err.h>
#include <linux/hwmon.h>
#include <linux/jiffies.h>
#include <linux/kernel.h>
#include <linux/kobject.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/pm_runtime.h>
#include <linux/power_supply.h>
#include <linux/sysfs.h>
#include <linux/workqueue.h>

#include "bridge.h"

/* amdgpu's power parameters, under this module's name so amdgpu's stay untouched. */
static int slate_xtx_runpm = -1;
module_param_named(runpm, slate_xtx_runpm, int, 0444);
MODULE_PARM_DESC(runpm, "Runtime PM (-2 = auto ignoring displays, -1 = auto, 0 = off, 1 = BACO, 2 = BAMACO)");

static bool slate_xtx_trace_runpm;
module_param_named(trace_runpm, slate_xtx_trace_runpm, bool, 0444);
MODULE_PARM_DESC(trace_runpm, "Log suspend and wake checkpoints without extra device reads");

u32 slate_xtx_bridge_trace_runpm(void)
{
    return slate_xtx_trace_runpm;
}

static unsigned int slate_xtx_ppfeaturemask = 0xfff7bfff;
module_param_named(ppfeaturemask, slate_xtx_ppfeaturemask, uint, 0444);
MODULE_PARM_DESC(ppfeaturemask, "Powerplay feature mask (default 0xfff7bfff; 0x4000 enables OverDrive)");

static unsigned long long slate_xtx_cg_mask = ~0ULL;
module_param_named(cg_mask, slate_xtx_cg_mask, ullong, 0444);
MODULE_PARM_DESC(cg_mask, "Clock gating mask (default all supported)");

static unsigned int slate_xtx_pg_mask = ~0U;
module_param_named(pg_mask, slate_xtx_pg_mask, uint, 0444);
MODULE_PARM_DESC(pg_mask, "Power gating mask (default all supported)");

s32 slate_xtx_bridge_param_runpm(void)
{
    return slate_xtx_runpm;
}

u32 slate_xtx_bridge_param_ppfeaturemask(void)
{
    return slate_xtx_ppfeaturemask;
}

u64 slate_xtx_bridge_param_cg_mask(void)
{
    return (u64)slate_xtx_cg_mask;
}

u32 slate_xtx_bridge_param_pg_mask(void)
{
    return slate_xtx_pg_mask;
}

/* power_supply_is_system_supplied: 1 on AC (or with no power supply class). */
u32 slate_xtx_bridge_ac_power(void)
{
    return power_supply_is_system_supplied() > 0 ? 1U : 0U;
}

/* Link speed and width codes smu_smc_hw_setup passes to PMFW (GEN1 = 0, x16 = 6). */
static u32 slate_xtx_speed_index(enum pci_bus_speed speed)
{
    switch (speed) {
    case PCIE_SPEED_64_0GT:
    case PCIE_SPEED_32_0GT:
        return 4;
    case PCIE_SPEED_16_0GT:
        return 3;
    case PCIE_SPEED_8_0GT:
        return 2;
    case PCIE_SPEED_5_0GT:
        return 1;
    default:
        return 0;
    }
}

static u32 slate_xtx_width_code(enum pcie_link_width width)
{
    switch (width) {
    case PCIE_LNK_X32:
        return 7;
    case PCIE_LNK_X16:
        return 6;
    case PCIE_LNK_X12:
        return 5;
    case PCIE_LNK_X8:
        return 4;
    case PCIE_LNK_X4:
        return 3;
    case PCIE_LNK_X2:
        return 2;
    default:
        return 1;
    }
}

/*
 * amdgpu_device_partner_bandwidth: Navi 31 sits behind its own switch, so the platform
 * limit is the first upstream port that is not AMD's; the card's own caps cap it too.
 */
void slate_xtx_bridge_pcie_link_caps(u64 pdev, u32 *gen, u32 *width)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct pci_dev *partner = device;
    enum pci_bus_speed speed;
    enum pcie_link_width lanes;

    while (partner && partner->vendor == PCI_VENDOR_ID_ATI)
        partner = pci_upstream_bridge(partner);

    speed = pcie_get_speed_cap(device);
    lanes = pcie_get_width_cap(device);
    if (partner) {
        speed = min(speed, pcie_get_speed_cap(partner));
        lanes = min(lanes, pcie_get_width_cap(partner));
    }

    *gen = slate_xtx_speed_index(speed);
    *width = slate_xtx_width_code(lanes);
}

/* ---- Runtime PM (amdgpu_driver_load_kms and amdgpu_drm_ioctl) */

/* smu_cmn_is_audio_func_enabled: missing audio also selects ArmD3. */
u32 slate_xtx_bridge_audio_enabled(u64 pdev)
{
    struct pci_dev *gpu = (struct pci_dev *)(uintptr_t)pdev;
    struct pci_dev *audio = pci_get_slot(gpu->bus, PCI_DEVFN(PCI_SLOT(gpu->devfn), 1));
    bool enabled = !audio || pci_is_enabled(audio);

    pci_dev_put(audio);
    return enabled;
}

void slate_xtx_bridge_runpm_init(u64 pdev, u32 autosuspend_ms)
{
    struct pci_dev *gpu = (struct pci_dev *)(uintptr_t)pdev;
    struct device *dev = &gpu->dev;
    unsigned int function;

    pm_runtime_use_autosuspend(dev);
    pm_runtime_set_autosuspend_delay(dev, (int)autosuspend_ms);
    pm_runtime_allow(dev);
    pm_runtime_mark_last_busy(dev);
    pm_runtime_put_autosuspend(dev);
    pci_wake_from_d3(gpu, true);

    /* BACO firmware starts with the GPU and companion functions in D0.
     * Resuming each present sibling makes its next D0-to-D3 transition visible. */
    for (function = 1; function <= 3; function++) {
        struct pci_dev *sibling = pci_get_slot(gpu->bus, PCI_DEVFN(PCI_SLOT(gpu->devfn), function));

        if (!sibling)
            continue;
        if (pm_runtime_resume_and_get(&sibling->dev) >= 0)
            pm_runtime_put_autosuspend(&sibling->dev);
        pci_dev_put(sibling);
    }
}

/* amdgpu_driver_unload_kms: the device is resumed and held before remove runs. */
void slate_xtx_bridge_runpm_fini(u64 pdev)
{
    struct device *dev = &((struct pci_dev *)(uintptr_t)pdev)->dev;

    pm_runtime_get_sync(dev);
    pm_runtime_forbid(dev);
    pm_runtime_dont_use_autosuspend(dev);
}

int slate_xtx_bridge_runpm_get(u64 pdev)
{
    struct device *dev = &((struct pci_dev *)(uintptr_t)pdev)->dev;
    int error = pm_runtime_get_sync(dev);

    if (error < 0 && error != -EACCES) {
        pm_runtime_put_autosuspend(dev);
        return error;
    }
    return 0;
}

/* Like amdgpu_pm_get_access_if_active, never wake a sleeping GPU to read sensors. */
int slate_xtx_bridge_runpm_get_if_active(u64 pdev)
{
    return pm_runtime_get_if_active(&((struct pci_dev *)(uintptr_t)pdev)->dev);
}

void slate_xtx_bridge_runpm_put(u64 pdev)
{
    struct device *dev = &((struct pci_dev *)(uintptr_t)pdev)->dev;

    pm_runtime_mark_last_busy(dev);
    pm_runtime_put_autosuspend(dev);
}

/* ---- The GFXOFF delayed enable, one per device slot (mirrors MAX_DEVICES). */

#define SLATE_XTX_POWER_SLOTS 4

static void slate_xtx_power_work_run(struct work_struct *work);

static struct delayed_work slate_xtx_power_works[SLATE_XTX_POWER_SLOTS] = {
    __DELAYED_WORK_INITIALIZER(slate_xtx_power_works[0], slate_xtx_power_work_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_power_works[1], slate_xtx_power_work_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_power_works[2], slate_xtx_power_work_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_power_works[3], slate_xtx_power_work_run, 0),
};

static void slate_xtx_power_work_run(struct work_struct *work)
{
    struct delayed_work *delayed = to_delayed_work(work);

    slate_xtx_rust_power_work((u32)(delayed - slate_xtx_power_works));
}

/* A newer release moves the deadline, as schedule_delayed_work on a pending work does not. */
void slate_xtx_bridge_power_work_schedule(u32 index, u64 delay_ms)
{
    if (index >= SLATE_XTX_POWER_SLOTS)
        return;

    mod_delayed_work(system_wq, &slate_xtx_power_works[index], msecs_to_jiffies(delay_ms));
}

void slate_xtx_bridge_power_work_cancel(u32 index)
{
    if (index >= SLATE_XTX_POWER_SLOTS)
        return;

    cancel_delayed_work_sync(&slate_xtx_power_works[index]);
}

/* ---- Power sysfs files on the PCI device; numbers mirror PowerSysfsAttr. */

enum slate_xtx_power_number {
    SLATE_XTX_POWER_FORCE_LEVEL = 0,
    SLATE_XTX_POWER_DPM_SCLK = 1,
    SLATE_XTX_POWER_DPM_MCLK = 2,
    SLATE_XTX_POWER_DPM_SOCCLK = 3,
    SLATE_XTX_POWER_DPM_FCLK = 4,
    SLATE_XTX_POWER_DPM_VCLK = 5,
    SLATE_XTX_POWER_DPM_VCLK1 = 6,
    SLATE_XTX_POWER_DPM_DCLK = 7,
    SLATE_XTX_POWER_DPM_DCLK1 = 8,
    SLATE_XTX_POWER_DPM_DCEFCLK = 9,
    SLATE_XTX_POWER_DPM_PCIE = 10,
    SLATE_XTX_POWER_PROFILE_MODE = 11,
    SLATE_XTX_POWER_OD_CLK_VOLTAGE = 12,
    SLATE_XTX_POWER_GPU_BUSY = 13,
    SLATE_XTX_POWER_MEM_BUSY = 14,
    SLATE_XTX_POWER_VCN_BUSY = 15,
    SLATE_XTX_POWER_FEATURES = 16,
    SLATE_XTX_POWER_UNIQUE_ID = 17,
    SLATE_XTX_POWER_FAN_CURVE = 18,
    SLATE_XTX_POWER_ACOUSTIC_LIMIT = 19,
    SLATE_XTX_POWER_ACOUSTIC_TARGET = 20,
    SLATE_XTX_POWER_FAN_TARGET_TEMPERATURE = 21,
    SLATE_XTX_POWER_FAN_MINIMUM_PWM = 22,
    SLATE_XTX_POWER_FAN_ZERO_RPM_ENABLE = 23,
    SLATE_XTX_POWER_FAN_ZERO_RPM_STOP_TEMP = 24,
};

struct slate_xtx_power_attr {
    struct device_attribute attr;
    u32 index;
};

static ssize_t slate_xtx_power_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    struct slate_xtx_power_attr *entry = container_of(attr, struct slate_xtx_power_attr, attr);
    u64 cookie = (u64)(uintptr_t)dev_get_drvdata(dev);

    return (ssize_t)slate_xtx_rust_power_show(cookie, entry->index, (u8 *)buf, PAGE_SIZE);
}

static ssize_t slate_xtx_power_store(struct device *dev, struct device_attribute *attr, const char *buf, size_t count)
{
    struct slate_xtx_power_attr *entry = container_of(attr, struct slate_xtx_power_attr, attr);
    u64 cookie = (u64)(uintptr_t)dev_get_drvdata(dev);
    int error = slate_xtx_rust_power_store(cookie, entry->index, (const u8 *)buf, (u64)count);

    return error ? error : (ssize_t)count;
}

#define SLATE_XTX_POWER_FILE(file, mode, number)                                                       \
    static struct slate_xtx_power_attr slate_xtx_pattr_##file = {                                      \
        .attr = __ATTR(file, mode, slate_xtx_power_show, slate_xtx_power_store),                       \
        .index = number,                                                                               \
    }

SLATE_XTX_POWER_FILE(power_dpm_force_performance_level, 0644, SLATE_XTX_POWER_FORCE_LEVEL);
SLATE_XTX_POWER_FILE(pp_dpm_sclk, 0644, SLATE_XTX_POWER_DPM_SCLK);
SLATE_XTX_POWER_FILE(pp_dpm_mclk, 0644, SLATE_XTX_POWER_DPM_MCLK);
SLATE_XTX_POWER_FILE(pp_dpm_socclk, 0644, SLATE_XTX_POWER_DPM_SOCCLK);
SLATE_XTX_POWER_FILE(pp_dpm_fclk, 0644, SLATE_XTX_POWER_DPM_FCLK);
SLATE_XTX_POWER_FILE(pp_dpm_vclk, 0644, SLATE_XTX_POWER_DPM_VCLK);
SLATE_XTX_POWER_FILE(pp_dpm_vclk1, 0644, SLATE_XTX_POWER_DPM_VCLK1);
SLATE_XTX_POWER_FILE(pp_dpm_dclk, 0644, SLATE_XTX_POWER_DPM_DCLK);
SLATE_XTX_POWER_FILE(pp_dpm_dclk1, 0644, SLATE_XTX_POWER_DPM_DCLK1);
SLATE_XTX_POWER_FILE(pp_dpm_dcefclk, 0644, SLATE_XTX_POWER_DPM_DCEFCLK);
SLATE_XTX_POWER_FILE(pp_dpm_pcie, 0644, SLATE_XTX_POWER_DPM_PCIE);
SLATE_XTX_POWER_FILE(pp_power_profile_mode, 0644, SLATE_XTX_POWER_PROFILE_MODE);
SLATE_XTX_POWER_FILE(pp_od_clk_voltage, 0644, SLATE_XTX_POWER_OD_CLK_VOLTAGE);
SLATE_XTX_POWER_FILE(gpu_busy_percent, 0444, SLATE_XTX_POWER_GPU_BUSY);
SLATE_XTX_POWER_FILE(mem_busy_percent, 0444, SLATE_XTX_POWER_MEM_BUSY);
SLATE_XTX_POWER_FILE(vcn_busy_percent, 0444, SLATE_XTX_POWER_VCN_BUSY);
SLATE_XTX_POWER_FILE(pp_features, 0644, SLATE_XTX_POWER_FEATURES);
SLATE_XTX_POWER_FILE(unique_id, 0444, SLATE_XTX_POWER_UNIQUE_ID);

static struct attribute *slate_xtx_power_attrs[] = {
    &slate_xtx_pattr_power_dpm_force_performance_level.attr.attr,
    &slate_xtx_pattr_pp_dpm_sclk.attr.attr,
    &slate_xtx_pattr_pp_dpm_mclk.attr.attr,
    &slate_xtx_pattr_pp_dpm_socclk.attr.attr,
    &slate_xtx_pattr_pp_dpm_fclk.attr.attr,
    &slate_xtx_pattr_pp_dpm_vclk.attr.attr,
    &slate_xtx_pattr_pp_dpm_vclk1.attr.attr,
    &slate_xtx_pattr_pp_dpm_dclk.attr.attr,
    &slate_xtx_pattr_pp_dpm_dclk1.attr.attr,
    &slate_xtx_pattr_pp_dpm_dcefclk.attr.attr,
    &slate_xtx_pattr_pp_dpm_pcie.attr.attr,
    &slate_xtx_pattr_pp_power_profile_mode.attr.attr,
    &slate_xtx_pattr_pp_od_clk_voltage.attr.attr,
    &slate_xtx_pattr_gpu_busy_percent.attr.attr,
    &slate_xtx_pattr_mem_busy_percent.attr.attr,
    &slate_xtx_pattr_vcn_busy_percent.attr.attr,
    &slate_xtx_pattr_pp_features.attr.attr,
    &slate_xtx_pattr_unique_id.attr.attr,
    NULL,
};

/* The cookie of the device whose group is being created; drvdata is set only later. */
static DEFINE_MUTEX(slate_xtx_power_add_lock);
static u64 slate_xtx_power_adding_cookie;

static umode_t slate_xtx_power_is_visible(struct kobject *kobj, struct attribute *attr, int n)
{
    struct slate_xtx_power_attr *entry = container_of(attr, struct slate_xtx_power_attr, attr.attr);

    (void)kobj;
    (void)n;
    return slate_xtx_rust_power_visible(slate_xtx_power_adding_cookie, entry->index) ? attr->mode : 0;
}

static const struct attribute_group slate_xtx_power_group = {
    .attrs = slate_xtx_power_attrs,
    .is_visible = slate_xtx_power_is_visible,
};

/* gpu_od/fan_ctrl (od_kobj in amdgpu_pm.c): one kobject attribute per fan file. */
struct slate_xtx_fan_attr {
    struct kobj_attribute attr;
    u32 index;
};

static u64 slate_xtx_fan_cookie(struct kobject *kobj)
{
    /* fan_ctrl's parent is gpu_od, whose parent is the PCI device. */
    return (u64)(uintptr_t)dev_get_drvdata(kobj_to_dev(kobj->parent->parent));
}

static ssize_t slate_xtx_fan_show(struct kobject *kobj, struct kobj_attribute *attr, char *buf)
{
    struct slate_xtx_fan_attr *entry = container_of(attr, struct slate_xtx_fan_attr, attr);

    return (ssize_t)slate_xtx_rust_power_show(slate_xtx_fan_cookie(kobj), entry->index, (u8 *)buf, PAGE_SIZE);
}

static ssize_t slate_xtx_fan_store(struct kobject *kobj, struct kobj_attribute *attr, const char *buf, size_t count)
{
    struct slate_xtx_fan_attr *entry = container_of(attr, struct slate_xtx_fan_attr, attr);
    int error = slate_xtx_rust_power_store(slate_xtx_fan_cookie(kobj), entry->index, (const u8 *)buf, (u64)count);

    return error ? error : (ssize_t)count;
}

#define SLATE_XTX_FAN_FILE(file, number)                                                              \
    static struct slate_xtx_fan_attr slate_xtx_fattr_##file = {                                       \
        .attr = __ATTR(file, 0644, slate_xtx_fan_show, slate_xtx_fan_store),                          \
        .index = number,                                                                              \
    }

SLATE_XTX_FAN_FILE(fan_curve, SLATE_XTX_POWER_FAN_CURVE);
SLATE_XTX_FAN_FILE(acoustic_limit_rpm_threshold, SLATE_XTX_POWER_ACOUSTIC_LIMIT);
SLATE_XTX_FAN_FILE(acoustic_target_rpm_threshold, SLATE_XTX_POWER_ACOUSTIC_TARGET);
SLATE_XTX_FAN_FILE(fan_target_temperature, SLATE_XTX_POWER_FAN_TARGET_TEMPERATURE);
SLATE_XTX_FAN_FILE(fan_minimum_pwm, SLATE_XTX_POWER_FAN_MINIMUM_PWM);
SLATE_XTX_FAN_FILE(fan_zero_rpm_enable, SLATE_XTX_POWER_FAN_ZERO_RPM_ENABLE);
SLATE_XTX_FAN_FILE(fan_zero_rpm_stop_temperature, SLATE_XTX_POWER_FAN_ZERO_RPM_STOP_TEMP);

static struct attribute *slate_xtx_fan_attrs[] = {
    &slate_xtx_fattr_fan_curve.attr.attr,
    &slate_xtx_fattr_acoustic_limit_rpm_threshold.attr.attr,
    &slate_xtx_fattr_acoustic_target_rpm_threshold.attr.attr,
    &slate_xtx_fattr_fan_target_temperature.attr.attr,
    &slate_xtx_fattr_fan_minimum_pwm.attr.attr,
    &slate_xtx_fattr_fan_zero_rpm_enable.attr.attr,
    &slate_xtx_fattr_fan_zero_rpm_stop_temperature.attr.attr,
    NULL,
};

static umode_t slate_xtx_fan_is_visible(struct kobject *kobj, struct attribute *attr, int n)
{
    struct slate_xtx_fan_attr *entry = container_of(attr, struct slate_xtx_fan_attr, attr.attr);

    (void)kobj;
    (void)n;
    return slate_xtx_rust_power_visible(slate_xtx_power_adding_cookie, entry->index) ? attr->mode : 0;
}

static const struct attribute_group slate_xtx_fan_group = {
    .attrs = slate_xtx_fan_attrs,
    .is_visible = slate_xtx_fan_is_visible,
};

/* The gpu_od and fan_ctrl kobjects of each slot, removed with the group. */
static struct kobject *slate_xtx_gpu_od[SLATE_XTX_POWER_SLOTS];
static struct kobject *slate_xtx_fan_ctrl[SLATE_XTX_POWER_SLOTS];

static void slate_xtx_power_od_remove(u32 slot)
{
    if (slate_xtx_fan_ctrl[slot]) {
        sysfs_remove_group(slate_xtx_fan_ctrl[slot], &slate_xtx_fan_group);
        kobject_put(slate_xtx_fan_ctrl[slot]);
        slate_xtx_fan_ctrl[slot] = NULL;
    }
    if (slate_xtx_gpu_od[slot]) {
        kobject_put(slate_xtx_gpu_od[slot]);
        slate_xtx_gpu_od[slot] = NULL;
    }
}

/* The OverDrive fan directory exists only when a fan file is visible. */
static int slate_xtx_power_od_add(struct device *dev, u64 cookie, u32 slot)
{
    int error;

    if (!slate_xtx_rust_power_visible(cookie, SLATE_XTX_POWER_FAN_CURVE) &&
        !slate_xtx_rust_power_visible(cookie, SLATE_XTX_POWER_FAN_ZERO_RPM_ENABLE))
        return 0;

    slate_xtx_gpu_od[slot] = kobject_create_and_add("gpu_od", &dev->kobj);
    if (!slate_xtx_gpu_od[slot])
        return -ENOMEM;
    slate_xtx_fan_ctrl[slot] = kobject_create_and_add("fan_ctrl", slate_xtx_gpu_od[slot]);
    if (!slate_xtx_fan_ctrl[slot]) {
        slate_xtx_power_od_remove(slot);
        return -ENOMEM;
    }
    error = sysfs_create_group(slate_xtx_fan_ctrl[slot], &slate_xtx_fan_group);
    if (error) {
        kobject_put(slate_xtx_fan_ctrl[slot]);
        slate_xtx_fan_ctrl[slot] = NULL;
        slate_xtx_power_od_remove(slot);
    }
    return error;
}

int slate_xtx_bridge_power_sysfs_add(u64 pdev, u64 cookie)
{
    struct device *dev = &((struct pci_dev *)(uintptr_t)pdev)->dev;
    u32 slot = (u32)(cookie - 1);
    int error;

    if (cookie == 0 || slot >= SLATE_XTX_POWER_SLOTS)
        return -EINVAL;

    mutex_lock(&slate_xtx_power_add_lock);
    slate_xtx_power_adding_cookie = cookie;
    error = sysfs_create_group(&dev->kobj, &slate_xtx_power_group);
    if (!error) {
        error = slate_xtx_power_od_add(dev, cookie, slot);
        if (error)
            sysfs_remove_group(&dev->kobj, &slate_xtx_power_group);
    }
    slate_xtx_power_adding_cookie = 0;
    mutex_unlock(&slate_xtx_power_add_lock);

    return error;
}

void slate_xtx_bridge_power_sysfs_remove(u64 pdev)
{
    struct device *dev = &((struct pci_dev *)(uintptr_t)pdev)->dev;
    u32 slot;

    for (slot = 0; slot < SLATE_XTX_POWER_SLOTS; slot++) {
        if (slate_xtx_gpu_od[slot] && slate_xtx_gpu_od[slot]->parent == &dev->kobj)
            slate_xtx_power_od_remove(slot);
    }
    sysfs_remove_group(&dev->kobj, &slate_xtx_power_group);
}

/* ---- hwmon (amdgpu_hwmon_attributes); attribute numbers mirror HwmonAttr. */

#if IS_REACHABLE(CONFIG_HWMON)

/* hwmon attribute numbers; mirrored in src/power/sensors.rs HwmonAttr. */
enum slate_xtx_hwmon_number {
    SLATE_XTX_HWMON_TEMP_FIRST = 0,
    SLATE_XTX_HWMON_TEMP_STRIDE = 4,
    SLATE_XTX_HWMON_PWM1 = 12,
    SLATE_XTX_HWMON_PWM1_ENABLE = 13,
    SLATE_XTX_HWMON_PWM1_MIN = 14,
    SLATE_XTX_HWMON_PWM1_MAX = 15,
    SLATE_XTX_HWMON_FAN1_INPUT = 16,
    SLATE_XTX_HWMON_FAN1_MIN = 17,
    SLATE_XTX_HWMON_FAN1_MAX = 18,
    SLATE_XTX_HWMON_FAN1_TARGET = 19,
    SLATE_XTX_HWMON_FAN1_ENABLE = 20,
    SLATE_XTX_HWMON_IN0_INPUT = 21,
    SLATE_XTX_HWMON_POWER1_AVERAGE = 22,
    SLATE_XTX_HWMON_POWER1_CAP = 23,
    SLATE_XTX_HWMON_POWER1_CAP_MAX = 24,
    SLATE_XTX_HWMON_POWER1_CAP_MIN = 25,
    SLATE_XTX_HWMON_POWER1_CAP_DEFAULT = 26,
    SLATE_XTX_HWMON_FREQ1_INPUT = 27,
    SLATE_XTX_HWMON_FREQ2_INPUT = 28,
};

/* Offsets of crit, crit_hyst and emergency within one temperature channel. */
#define SLATE_XTX_HWMON_TEMP_CRIT 1
#define SLATE_XTX_HWMON_TEMP_CRIT_HYST 2
#define SLATE_XTX_HWMON_TEMP_EMERGENCY 3


static const char *const slate_xtx_temp_labels[3] = { "edge", "junction", "mem" };

static int slate_xtx_hwmon_number(enum hwmon_sensor_types type, u32 attr, int channel, u32 *number)
{
    switch (type) {
    case hwmon_temp:
        if (channel < 0 || channel > 2)
            return -EOPNOTSUPP;
        switch (attr) {
        case hwmon_temp_input:
            *number = SLATE_XTX_HWMON_TEMP_FIRST + (u32)channel * SLATE_XTX_HWMON_TEMP_STRIDE;
            return 0;
        case hwmon_temp_crit:
            *number = (u32)channel * SLATE_XTX_HWMON_TEMP_STRIDE + SLATE_XTX_HWMON_TEMP_CRIT;
            return 0;
        case hwmon_temp_crit_hyst:
            *number = (u32)channel * SLATE_XTX_HWMON_TEMP_STRIDE + SLATE_XTX_HWMON_TEMP_CRIT_HYST;
            return 0;
        case hwmon_temp_emergency:
            *number = (u32)channel * SLATE_XTX_HWMON_TEMP_STRIDE + SLATE_XTX_HWMON_TEMP_EMERGENCY;
            return 0;
        default:
            return -EOPNOTSUPP;
        }
    case hwmon_pwm:
        if (attr == hwmon_pwm_input)
            *number = SLATE_XTX_HWMON_PWM1;
        else if (attr == hwmon_pwm_enable)
            *number = SLATE_XTX_HWMON_PWM1_ENABLE;
        else
            return -EOPNOTSUPP;
        return 0;
    case hwmon_fan:
        switch (attr) {
        case hwmon_fan_input:
            *number = SLATE_XTX_HWMON_FAN1_INPUT;
            return 0;
        case hwmon_fan_min:
            *number = SLATE_XTX_HWMON_FAN1_MIN;
            return 0;
        case hwmon_fan_max:
            *number = SLATE_XTX_HWMON_FAN1_MAX;
            return 0;
        case hwmon_fan_target:
            *number = SLATE_XTX_HWMON_FAN1_TARGET;
            return 0;
        case hwmon_fan_enable:
            *number = SLATE_XTX_HWMON_FAN1_ENABLE;
            return 0;
        default:
            return -EOPNOTSUPP;
        }
    case hwmon_in:
        if (channel != 0 || attr != hwmon_in_input)
            return -EOPNOTSUPP;
        *number = SLATE_XTX_HWMON_IN0_INPUT;
        return 0;
    case hwmon_power:
        switch (attr) {
        case hwmon_power_average:
            *number = SLATE_XTX_HWMON_POWER1_AVERAGE;
            return 0;
        case hwmon_power_cap:
            *number = SLATE_XTX_HWMON_POWER1_CAP;
            return 0;
        case hwmon_power_cap_max:
            *number = SLATE_XTX_HWMON_POWER1_CAP_MAX;
            return 0;
        case hwmon_power_cap_min:
            *number = SLATE_XTX_HWMON_POWER1_CAP_MIN;
            return 0;
        default:
            return -EOPNOTSUPP;
        }
    default:
        return -EOPNOTSUPP;
    }
}

static umode_t slate_xtx_hwmon_is_visible(const void *drvdata, enum hwmon_sensor_types type, u32 attr, int channel)
{
    u64 cookie = (u64)(uintptr_t)drvdata;
    u32 number;

    if (type == hwmon_temp && attr == hwmon_temp_label)
        return 0444;
    if (type == hwmon_in && attr == hwmon_in_label)
        return 0444;
    if (slate_xtx_hwmon_number(type, attr, channel, &number))
        return 0;
    if (!slate_xtx_rust_hwmon_visible(cookie, number))
        return 0;
    if (number == SLATE_XTX_HWMON_PWM1 || number == SLATE_XTX_HWMON_PWM1_ENABLE || number == SLATE_XTX_HWMON_FAN1_TARGET ||
        number == SLATE_XTX_HWMON_FAN1_ENABLE || number == SLATE_XTX_HWMON_POWER1_CAP)
        return 0644;
    return 0444;
}

static int slate_xtx_hwmon_read(struct device *dev, enum hwmon_sensor_types type, u32 attr, int channel, long *val)
{
    u64 cookie = (u64)(uintptr_t)dev_get_drvdata(dev);
    s64 value = 0;
    u32 number;
    int error = slate_xtx_hwmon_number(type, attr, channel, &number);

    if (error)
        return error;
    error = slate_xtx_rust_hwmon_read(cookie, number, &value);
    if (error)
        return error;
    *val = (long)value;
    return 0;
}

static int slate_xtx_hwmon_read_string(struct device *dev, enum hwmon_sensor_types type, u32 attr, int channel,
                                       const char **str)
{
    (void)dev;
    if (type == hwmon_temp && attr == hwmon_temp_label && channel >= 0 && channel < 3) {
        *str = slate_xtx_temp_labels[channel];
        return 0;
    }
    if (type == hwmon_in && attr == hwmon_in_label && channel == 0) {
        *str = "vddgfx";
        return 0;
    }
    return -EOPNOTSUPP;
}

static int slate_xtx_hwmon_write(struct device *dev, enum hwmon_sensor_types type, u32 attr, int channel, long val)
{
    u64 cookie = (u64)(uintptr_t)dev_get_drvdata(dev);
    u32 number;
    int error = slate_xtx_hwmon_number(type, attr, channel, &number);

    if (error)
        return error;
    return slate_xtx_rust_hwmon_write(cookie, number, (s64)val);
}

static const struct hwmon_ops slate_xtx_hwmon_ops = {
    .is_visible = slate_xtx_hwmon_is_visible,
    .read = slate_xtx_hwmon_read,
    .read_string = slate_xtx_hwmon_read_string,
    .write = slate_xtx_hwmon_write,
};

/* Not a const array: before 6.4 hwmon_chip_info.info points to non-const entries. */
static const struct hwmon_channel_info *slate_xtx_hwmon_info[] = {
    HWMON_CHANNEL_INFO(temp,
                       HWMON_T_INPUT | HWMON_T_LABEL | HWMON_T_CRIT | HWMON_T_CRIT_HYST | HWMON_T_EMERGENCY,
                       HWMON_T_INPUT | HWMON_T_LABEL | HWMON_T_CRIT | HWMON_T_CRIT_HYST | HWMON_T_EMERGENCY,
                       HWMON_T_INPUT | HWMON_T_LABEL | HWMON_T_CRIT | HWMON_T_CRIT_HYST | HWMON_T_EMERGENCY),
    HWMON_CHANNEL_INFO(pwm, HWMON_PWM_INPUT | HWMON_PWM_ENABLE),
    HWMON_CHANNEL_INFO(fan, HWMON_F_INPUT | HWMON_F_MIN | HWMON_F_MAX | HWMON_F_TARGET | HWMON_F_ENABLE),
    HWMON_CHANNEL_INFO(in, HWMON_I_INPUT | HWMON_I_LABEL),
    HWMON_CHANNEL_INFO(power, HWMON_P_AVERAGE | HWMON_P_CAP | HWMON_P_CAP_MAX | HWMON_P_CAP_MIN),
    NULL,
};

static const struct hwmon_chip_info slate_xtx_hwmon_chip = {
    .ops = &slate_xtx_hwmon_ops,
    .info = slate_xtx_hwmon_info,
};

/* The amdgpu files hwmon_chip_info has no type for. */
struct slate_xtx_hwmon_extra {
    struct device_attribute attr;
    u32 number;
    const char *label;
};

static ssize_t slate_xtx_hwmon_extra_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    struct slate_xtx_hwmon_extra *entry = container_of(attr, struct slate_xtx_hwmon_extra, attr);
    s64 value = 0;
    int error;

    if (entry->label)
        return sysfs_emit(buf, "%s\n", entry->label);
    error = slate_xtx_rust_hwmon_read((u64)(uintptr_t)dev_get_drvdata(dev), entry->number, &value);
    if (error)
        return error;
    return sysfs_emit(buf, "%lld\n", value);
}

#define SLATE_XTX_HWMON_EXTRA(file, attribute_number, text)                                            \
    static struct slate_xtx_hwmon_extra slate_xtx_hextra_##file = {                                    \
        .attr = __ATTR(file, 0444, slate_xtx_hwmon_extra_show, NULL),                                  \
        .number = attribute_number,                                                                    \
        .label = text,                                                                                 \
    }

SLATE_XTX_HWMON_EXTRA(pwm1_min, SLATE_XTX_HWMON_PWM1_MIN, NULL);
SLATE_XTX_HWMON_EXTRA(pwm1_max, SLATE_XTX_HWMON_PWM1_MAX, NULL);
SLATE_XTX_HWMON_EXTRA(power1_cap_default, SLATE_XTX_HWMON_POWER1_CAP_DEFAULT, NULL);
SLATE_XTX_HWMON_EXTRA(power1_label, 0, "PPT");
SLATE_XTX_HWMON_EXTRA(freq1_input, SLATE_XTX_HWMON_FREQ1_INPUT, NULL);
SLATE_XTX_HWMON_EXTRA(freq1_label, 0, "sclk");
SLATE_XTX_HWMON_EXTRA(freq2_input, SLATE_XTX_HWMON_FREQ2_INPUT, NULL);
SLATE_XTX_HWMON_EXTRA(freq2_label, 0, "mclk");

static struct attribute *slate_xtx_hwmon_extra_attrs[] = {
    &slate_xtx_hextra_pwm1_min.attr.attr,
    &slate_xtx_hextra_pwm1_max.attr.attr,
    &slate_xtx_hextra_power1_cap_default.attr.attr,
    &slate_xtx_hextra_power1_label.attr.attr,
    &slate_xtx_hextra_freq1_input.attr.attr,
    &slate_xtx_hextra_freq1_label.attr.attr,
    &slate_xtx_hextra_freq2_input.attr.attr,
    &slate_xtx_hextra_freq2_label.attr.attr,
    NULL,
};

static umode_t slate_xtx_hwmon_extra_visible(struct kobject *kobj, struct attribute *attr, int n)
{
    struct device *dev = kobj_to_dev(kobj);
    struct slate_xtx_hwmon_extra *entry = container_of(attr, struct slate_xtx_hwmon_extra, attr.attr);

    (void)n;
    if (entry->label)
        return attr->mode;
    return slate_xtx_rust_hwmon_visible((u64)(uintptr_t)dev_get_drvdata(dev), entry->number) ? attr->mode : 0;
}

static const struct attribute_group slate_xtx_hwmon_extra_group = {
    .attrs = slate_xtx_hwmon_extra_attrs,
    .is_visible = slate_xtx_hwmon_extra_visible,
};

static const struct attribute_group *slate_xtx_hwmon_extra_groups[] = {
    &slate_xtx_hwmon_extra_group,
    NULL,
};

int slate_xtx_bridge_hwmon_register(u64 pdev, u64 cookie, u64 *handle)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct device *hwmon;

    hwmon = hwmon_device_register_with_info(&device->dev, SLATE_XTX_DRM_NAME, (void *)(uintptr_t)cookie,
                                            &slate_xtx_hwmon_chip, slate_xtx_hwmon_extra_groups);
    if (IS_ERR(hwmon))
        return (int)PTR_ERR(hwmon);

    *handle = (u64)(uintptr_t)hwmon;
    return 0;
}

void slate_xtx_bridge_hwmon_unregister(u64 handle)
{
    if (handle)
        hwmon_device_unregister((struct device *)(uintptr_t)handle);
}

#else

int slate_xtx_bridge_hwmon_register(u64 pdev, u64 cookie, u64 *handle)
{
    (void)pdev;
    (void)cookie;
    *handle = 0;
    return -ENODEV;
}

void slate_xtx_bridge_hwmon_unregister(u64 handle)
{
    (void)handle;
}

#endif
