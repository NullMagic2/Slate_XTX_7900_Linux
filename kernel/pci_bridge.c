// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.pci_bridge
 * Purpose: module entry, the Navi 31 PCI driver and the PCI and BAR callbacks.
 * Created: 2026-12-09
 * Architecture: forwards module init, exit, probe and remove to the Rust core
 * and performs the PCI calls Rust requests. Rust decides whether to claim the
 * device; this file never inspects IP versions or chooses a recovery step.
 */

#include <linux/bug.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/ktime.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/pm_runtime.h>
#include <linux/printk.h>
#include <linux/slab.h>

#include <asm/processor.h>

#include "bridge.h"
#include "compat.h"
#include "core_fingerprint.h"
#include "kernel_api.h"

/*
 * Slate's own parameter, independent of amdgpu's: 1 reads the IP discovery table from
 * amdgpu/ip_discovery.bin instead of VRAM, as amdgpu.discovery=2 does upstream.
 */
static bool slate_xtx_discovery_file;
module_param_named(discovery_file, slate_xtx_discovery_file, bool, 0444);
MODULE_PARM_DESC(discovery_file, "Read IP discovery from amdgpu/ip_discovery.bin (default: VRAM)");

u32 slate_xtx_bridge_param_discovery_file(void)
{
    return slate_xtx_discovery_file;
}

/* Below this, usleep_range costs more than it saves (Documentation/timers/delay_sleep_functions.rst). */
#define SLATE_XTX_SPIN_LIMIT_US 10
/* GART fills yield the CPU every 4096 entries. */
#define SLATE_XTX_FILL_RESCHED_MASK 0xFFF

/* Owner of one requested and mapped BAR; freed by slate_xtx_bridge_unmap_bar. */
struct slate_xtx_bar {
    struct pci_dev *pdev;
    void __iomem *base;
    resource_size_t length;
    u32 bar;
    /* amdgpu_device_indirect_rreg/wreg: registers past the end of the register BAR
     * (the NBIO PCIE and strap blocks on Navi 31) go through the RSMU index/data pair,
     * as amdgpu_device_rreg does. Zero until slate_xtx_bridge_mmio_set_indirect. */
    u32 pcie_index;
    u32 pcie_data;
    spinlock_t pcie_lock;
};

static struct pci_dev *slate_xtx_pdev(u64 pdev)
{
    return (struct pci_dev *)(uintptr_t)pdev;
}

void __noreturn slate_xtx_bridge_panic(void)
{
    /* A Rust panic means a broken invariant; stop here rather than continue. */
    BUG();
}

void slate_xtx_bridge_log(u32 level, const u8 *message, u64 length)
{
    int printable = (int)min_t(u64, length, INT_MAX);

    switch (level) {
    case SLATE_XTX_LOG_ERROR:
        pr_err(SLATE_XTX_MODULE_NAME ": %.*s\n", printable, message);
        break;
    case SLATE_XTX_LOG_WARNING:
        pr_warn(SLATE_XTX_MODULE_NAME ": %.*s\n", printable, message);
        break;
    default:
        pr_info(SLATE_XTX_MODULE_NAME ": %.*s\n", printable, message);
        break;
    }
}

void slate_xtx_bridge_pci_set_cookie(u64 pdev, u64 cookie)
{
    pci_set_drvdata((struct pci_dev *)(uintptr_t)pdev, (void *)(uintptr_t)cookie);
}

int slate_xtx_bridge_pci_enable(u64 pdev, u64 *handle)
{
    struct pci_dev *device = slate_xtx_pdev(pdev);
    int streaming_bits = fls64(dma_get_mask(&device->dev));
    int coherent_bits = fls64(device->dev.coherent_dma_mask);
    int error = pci_enable_device(device);

    if (error)
        return error;

    /* gmc_v11_0_sw_init: establish Navi 31's DMA reach before mapping any pages. */
    error = dma_set_mask_and_coherent(&device->dev, DMA_BIT_MASK(44));
    if (error) {
        dev_err(&device->dev, "cannot set the Navi 31 DMA mask: %d\n", error);
        pci_disable_device(device);
        return error;
    }
    dev_info(&device->dev, "DMA mask bits: streaming %d -> %d, coherent %d -> %d\n",
             streaming_bits, fls64(dma_get_mask(&device->dev)),
             coherent_bits, fls64(device->dev.coherent_dma_mask));

    /* amdgpu_device_init: AtomicOp requests to the root complex, which KFD's signals
     * and the CP's atomics on system memory need; without them those atomics are lost. */
    if (pci_enable_atomic_ops_to_root(device, PCI_EXP_DEVCAP2_ATOMIC_COMP32 | PCI_EXP_DEVCAP2_ATOMIC_COMP64))
        dev_info(&device->dev, "PCIE atomic ops is not supported\n");

    *handle = pdev;
    return 0;
}

void slate_xtx_bridge_pci_disable(u64 handle)
{
    pci_disable_device(slate_xtx_pdev(handle));
}

int slate_xtx_bridge_pci_save_state(u64 pdev)
{
    return pci_save_state(slate_xtx_pdev(pdev));
}

void slate_xtx_bridge_pci_restore_state(u64 pdev)
{
    struct pci_dev *device = slate_xtx_pdev(pdev);

    pci_restore_state(device);
    pci_set_master(device);
}

int slate_xtx_bridge_map_bar(u64 pdev, u32 bar, u32 write_combined, u64 *handle)
{
    struct pci_dev *device = slate_xtx_pdev(pdev);
    struct slate_xtx_bar *mapping;
    int error;

    mapping = kzalloc(sizeof(*mapping), GFP_KERNEL);
    if (!mapping)
        return -ENOMEM;

    error = pci_request_region(device, bar, SLATE_XTX_MODULE_NAME);
    if (error)
        goto free_mapping;

    mapping->base = write_combined ? pci_iomap_wc(device, bar, 0) : pci_iomap(device, bar, 0);
    if (!mapping->base) {
        error = -ENOMEM;
        goto release_region;
    }

    mapping->pdev = device;
    spin_lock_init(&mapping->pcie_lock);
    mapping->length = pci_resource_len(device, bar);
    mapping->bar = bar;
    *handle = (u64)(uintptr_t)mapping;
    return 0;

release_region:
    pci_release_region(device, bar);
free_mapping:
    kfree(mapping);
    return error;
}

void slate_xtx_bridge_unmap_bar(u64 handle)
{
    struct slate_xtx_bar *mapping = (struct slate_xtx_bar *)(uintptr_t)handle;

    pci_iounmap(mapping->pdev, mapping->base);
    pci_release_region(mapping->pdev, mapping->bar);
    kfree(mapping);
}

int slate_xtx_bridge_vram_bar_facts(u64 pdev, u64 *length, u64 *possible_sizes, u32 *root_window_above_4g)
{
    struct pci_dev *device = slate_xtx_pdev(pdev);
    struct pci_bus *root = device->bus;
    struct resource *resource;
    unsigned int index;

    *length = pci_resource_len(device, SLATE_XTX_VRAM_BAR);
    *possible_sizes = pci_rebar_get_possible_sizes(device, SLATE_XTX_VRAM_BAR);
    *root_window_above_4g = 0;

    while (root->parent)
        root = root->parent;

    pci_bus_for_each_resource(root, resource, index) {
        if (resource && (resource->flags & (IORESOURCE_MEM | IORESOURCE_MEM_64)) &&
            resource->start > U32_MAX) {
            *root_window_above_4g = 1;
            break;
        }
    }

    return 0;
}

/*
 * The upstream resize sequence: memory decoding off, resize (which releases and
 * reassigns the VRAM and doorbell BARs), then refuse if either BAR ended unassigned.
 */
int slate_xtx_bridge_resize_vram_bar(u64 pdev, u32 size_index)
{
    struct pci_dev *device = slate_xtx_pdev(pdev);
    int error;
    u16 command;

    pci_read_config_word(device, PCI_COMMAND, &command);
    pci_write_config_word(device, PCI_COMMAND, command & ~PCI_COMMAND_MEMORY);

    error = slate_xtx_pci_resize_vram_bar(device, SLATE_XTX_VRAM_BAR, SLATE_XTX_DOORBELL_BAR,
                                          SLATE_XTX_REGISTER_BAR, size_index);

    if ((pci_resource_flags(device, SLATE_XTX_VRAM_BAR) & IORESOURCE_UNSET) ||
        (pci_resource_flags(device, SLATE_XTX_DOORBELL_BAR) & IORESOURCE_UNSET))
        error = -ENODEV;

    pci_write_config_word(device, PCI_COMMAND, command);
    return error;
}

int slate_xtx_bridge_pci_location(u64 pdev, u32 *firmware_bus, u32 *slot, u32 *function)
{
    struct pci_dev *device = slate_xtx_pdev(pdev);
    struct pci_dev *upstream = pci_upstream_bridge(device);

    /* The bus number firmware recorded at boot, which VFCT entries use. */
#ifdef SLATE_XTX_HAVE_FW_SEC_BUSNR
    *firmware_bus = upstream ? upstream->fw_sec_busnr : device->bus->number;
#else
    (void)upstream;
    *firmware_bus = device->bus->number;
#endif
    *slot = PCI_SLOT(device->devfn);
    *function = PCI_FUNC(device->devfn);
    return 0;
}

/* Short waits spin; longer ones sleep, as the kernel's delay guidance asks. */
void slate_xtx_bridge_delay_us(u32 microseconds)
{
    if (microseconds < SLATE_XTX_SPIN_LIMIT_US)
        udelay(microseconds);
    else
        usleep_range(microseconds, microseconds + microseconds / 4);
}

void slate_xtx_bridge_sleep_ms(u32 milliseconds)
{
    msleep(milliseconds);
}

u64 slate_xtx_bridge_monotonic_ms(void)
{
    return ktime_to_ms(ktime_get());
}

/* Bounds-checks a dword register offset against the mapped BAR. */
static void __iomem *slate_xtx_register(u64 handle, u32 dword)
{
    struct slate_xtx_bar *mapping = (struct slate_xtx_bar *)(uintptr_t)handle;
    u64 offset = (u64)dword * sizeof(u32);

    if (offset + sizeof(u32) > mapping->length)
        return NULL;

    return mapping->base + offset;
}

/* The mapping of a BAR for kernel/dm, which DC and DMUB access directly (M10). */
void __iomem *slate_xtx_bar_base(u64 handle, resource_size_t *bytes)
{
    struct slate_xtx_bar *mapping = (struct slate_xtx_bar *)(uintptr_t)handle;

    if (!mapping)
        return NULL;

    *bytes = mapping->length;
    return mapping->base;
}

/* TD03: false once the device no longer answers config reads (surprise removal). */
u32 slate_xtx_bridge_pci_present(u64 pdev)
{
    return pci_device_is_present((struct pci_dev *)(uintptr_t)pdev);
}

int slate_xtx_bridge_mmio_set_indirect(u64 handle, u32 index_dword, u32 data_dword)
{
    struct slate_xtx_bar *mapping = (struct slate_xtx_bar *)(uintptr_t)handle;

    if (!slate_xtx_register(handle, index_dword) || !slate_xtx_register(handle, data_dword))
        return -EINVAL;

    mapping->pcie_index = index_dword;
    mapping->pcie_data = data_dword;
    return 0;
}

/* The byte address goes in the index register; it must fit the 32-bit index (Navi 31
 * has no PCIE_INDEX_HI user in nbio_v4_3). The index read-back posts the write. */
static int slate_xtx_indirect(struct slate_xtx_bar *mapping, u32 dword, u32 *value, bool write)
{
    void __iomem *index;
    void __iomem *data;
    unsigned long flags;
    u64 address = (u64)dword * sizeof(u32);

    if (!mapping->pcie_index || address > U32_MAX)
        return -EINVAL;

    index = mapping->base + (u64)mapping->pcie_index * sizeof(u32);
    data = mapping->base + (u64)mapping->pcie_data * sizeof(u32);
    spin_lock_irqsave(&mapping->pcie_lock, flags);
    writel((u32)address, index);
    readl(index);
    if (write) {
        writel(*value, data);
        readl(data);
    } else {
        *value = readl(data);
    }
    spin_unlock_irqrestore(&mapping->pcie_lock, flags);
    return 0;
}

int slate_xtx_bridge_mmio_read32(u64 handle, u32 dword, u32 *value)
{
    void __iomem *address = slate_xtx_register(handle, dword);

    if (!address)
        return slate_xtx_indirect((struct slate_xtx_bar *)(uintptr_t)handle, dword, value, false);

    *value = readl(address);
    return 0;
}

int slate_xtx_bridge_mmio_write32(u64 handle, u32 dword, u32 value)
{
    void __iomem *address = slate_xtx_register(handle, dword);

    if (!address)
        return slate_xtx_indirect((struct slate_xtx_bar *)(uintptr_t)handle, dword, &value, true);

    writel(value, address);
    return 0;
}

/* Bus address where a BAR starts, as adev->doorbell.base takes for the doorbell BAR. */
int slate_xtx_bridge_bar_start(u64 pdev, u32 bar, u64 *start)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;

    if (bar >= PCI_STD_NUM_BARS)
        return -EINVAL;

    *start = pci_resource_start(device, bar);
    return 0;
}

/* The host-facing link: the card, or the upstream port of a switch inside the card
 * (amdgpu_device_init_pcie_links). */
static struct pci_dev *slate_xtx_link_dev(struct pci_dev *device)
{
    struct pci_dev *swds = pci_upstream_bridge(device);
    struct pci_dev *swus;

    if (!swds || swds->vendor != PCI_VENDOR_ID_ATI || pci_pcie_type(swds) != PCI_EXP_TYPE_DOWNSTREAM)
        return device;

    swus = pci_upstream_bridge(swds);
    if (!swus || (swus->vendor != PCI_VENDOR_ID_ATI && swus->vendor != PCI_VENDOR_ID_AMD) ||
        pci_pcie_type(swus) != PCI_EXP_TYPE_UPSTREAM)
        return device;

    return swus;
}

/* Facts amdgpu_device_should_use_aspm and nbio_v4_3_program_ltr decide from; the
 * policy itself is in Rust. */
int slate_xtx_bridge_aspm_facts(u64 pdev, u32 *link_enabled, u32 *ltr_path, u32 *cpu_intel, u32 *cpu_model)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct pci_dev *link = slate_xtx_link_dev(device);

    *link_enabled = pci_upstream_bridge(link) && pcie_aspm_enabled(link);
#ifdef CONFIG_PCIEASPM
    *ltr_path = device->ltr_path;
#else
    *ltr_path = 0;
#endif
    *cpu_intel = boot_cpu_data.x86_vendor == X86_VENDOR_INTEL;
    *cpu_model = boot_cpu_data.x86_model;
    return 0;
}

/* Fills count 64-bit words at a byte offset of a BAR, yielding the CPU now and then. */
int slate_xtx_bridge_mmio_fill64(u64 handle, u64 offset, u64 value, u64 count)
{
    struct slate_xtx_bar *mapping = (struct slate_xtx_bar *)(uintptr_t)handle;
    u64 i;

    if (offset % sizeof(u64) || count > mapping->length / sizeof(u64) ||
        offset > mapping->length - count * sizeof(u64))
        return -EINVAL;

    for (i = 0; i < count; i++) {
        writeq(value, mapping->base + offset + i * sizeof(u64));
        if ((i & SLATE_XTX_FILL_RESCHED_MASK) == SLATE_XTX_FILL_RESCHED_MASK)
            cond_resched();
    }

    return 0;
}

/* Byte copies to and from a BAR mapping at a byte offset; PSP stages firmware in VRAM
 * through these. The whole range must lie inside the mapping. */
int slate_xtx_bridge_mmio_copy_to(u64 handle, u64 offset, const u8 *source, u64 length)
{
    struct slate_xtx_bar *mapping = (struct slate_xtx_bar *)(uintptr_t)handle;

    if (offset > mapping->length || length > mapping->length - offset)
        return -EINVAL;

    memcpy_toio(mapping->base + offset, source, length);
    return 0;
}

int slate_xtx_bridge_mmio_copy_from(u64 handle, u64 offset, u8 *destination, u64 length)
{
    struct slate_xtx_bar *mapping = (struct slate_xtx_bar *)(uintptr_t)handle;

    if (offset > mapping->length || length > mapping->length - offset)
        return -EINVAL;

    memcpy_fromio(destination, mapping->base + offset, length);
    return 0;
}

/* Order write-combined BAR stores before the HDP flush, as in amdgpu_vm_cpu_commit. */
void slate_xtx_bridge_memory_barrier(void)
{
    mb();
}

/* Writes a doorbell after a write barrier, so ring contents written through the
 * write-combined VRAM mapping reach the GPU before the doorbell does. */
int slate_xtx_bridge_doorbell_write(u64 handle, u32 index, u64 value, u32 wide)
{
    struct slate_xtx_bar *mapping = (struct slate_xtx_bar *)(uintptr_t)handle;
    u64 offset = (u64)index * sizeof(u32);
    u64 width = wide ? sizeof(u64) : sizeof(u32);

    if (offset + width > mapping->length)
        return -EINVAL;

    wmb();
    if (wide)
        writeq(value, mapping->base + offset);
    else
        writel((u32)value, mapping->base + offset);
    return 0;
}

/* pci_set_master, which IH init does before enabling interrupts. */
int slate_xtx_bridge_pci_set_master(u64 pdev)
{
    pci_set_master((struct pci_dev *)(uintptr_t)pdev);
    return 0;
}

static int slate_xtx_pci_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
    s64 cookie;
    int error;

    /* Retire the firmware framebuffer before the boot GPU's first reset. */
    error = slate_xtx_remove_firmware_fb(pdev, &slate_xtx_drm_driver);
    if (error)
        return error;

    cookie = slate_xtx_rust_probe((u64)(uintptr_t)pdev, pdev->vendor, pdev->device, pdev->revision);
    if (cookie < 0) {
        pci_set_drvdata(pdev, NULL);
        return (int)cookie;
    }
    return 0;
}

static void slate_xtx_pci_remove(struct pci_dev *pdev)
{
    slate_xtx_rust_remove((u64)(uintptr_t)pci_get_drvdata(pdev));
    pci_set_drvdata(pdev, NULL);
}

static u64 slate_xtx_pm_cookie(struct device *dev)
{
    return (u64)(uintptr_t)pci_get_drvdata(to_pci_dev(dev));
}

/* prepare: VRAM is evicted to RAM, or the suspend is refused when RAM is short (MM10). */
static int slate_xtx_pm_prepare(struct device *dev)
{
    int error;

    /* The PCI core holds a runtime usage reference across system sleep.
     * Wake a GPU already in BACO before eviction touches VRAM. */
    if (pm_runtime_suspended(dev)) {
        error = pm_runtime_resume(dev);
        if (error < 0)
            return error;
    }
    return slate_xtx_rust_pm_prepare(slate_xtx_pm_cookie(dev));
}

static void slate_xtx_pm_complete(struct device *dev)
{
    slate_xtx_rust_pm_complete(slate_xtx_pm_cookie(dev));
}

static int slate_xtx_sleep(struct device *dev, const char *phase)
{
    u64 cookie = slate_xtx_pm_cookie(dev);
    int error;

    dev_info(dev, "%s: saving pinned VRAM\n", phase);
    error = slate_xtx_rust_pm_freeze(cookie);
    if (!error)
        error = slate_xtx_rust_pm_suspend(cookie);
    /* PM does not call resume on the device whose suspend failed. A later
     * attempt must take fresh copies, including after a partial allocation. */
    if (error)
        slate_xtx_rust_pm_thaw(cookie);
    dev_info(dev, "%s: suspend result %d\n", phase, error);
    return error;
}

static int slate_xtx_pm_freeze(struct device *dev)
{
    return slate_xtx_sleep(dev, "hibernate freeze");
}

static int slate_xtx_pm_suspend(struct device *dev)
{
    return slate_xtx_sleep(dev, "system sleep");
}

static int slate_xtx_wake(struct device *dev, const char *phase, bool from_s3)
{
    int error;

    dev_info(dev, "%s: resuming IP blocks, memory and queues\n", phase);
    error = slate_xtx_rust_pm_resume(slate_xtx_pm_cookie(dev), from_s3);
    dev_info(dev, "%s: resume result %d\n", phase, error);
    return error;
}

static int slate_xtx_pm_thaw(struct device *dev)
{
    /* Thaw runs before image write. The snapshot retains its own copy. */
    slate_xtx_rust_pm_thaw(slate_xtx_pm_cookie(dev));
    return slate_xtx_wake(dev, "hibernate thaw", false);
}

static int slate_xtx_pm_resume(struct device *dev)
{
    return slate_xtx_wake(dev, "system wake", true);
}

static int slate_xtx_pm_restore(struct device *dev)
{
    return slate_xtx_wake(dev, "hibernate restore", false);
}

/* As in amdgpu_pci_shutdown, prepare memory and suspend before firmware
 * regains control. The PCI core has already requested runtime resume. */
static void slate_xtx_pci_shutdown(struct pci_dev *pdev)
{
    u64 cookie = slate_xtx_pm_cookie(&pdev->dev);
    int error;

    if (!cookie || pdev->current_state != PCI_D0 || pdev->dev.power.is_suspended ||
        pm_runtime_status_suspended(&pdev->dev) || pci_channel_offline(pdev) || !pci_device_is_present(pdev))
        return;

    error = slate_xtx_rust_pm_prepare(cookie);
    if (error)
        dev_warn(&pdev->dev, "shutdown memory preparation failed (%d)\n", error);
    error = slate_xtx_rust_shutdown(cookie, !boot_cpu_has(X86_FEATURE_HYPERVISOR));
    if (error)
        dev_warn(&pdev->dev, "shutdown suspend failed (%d)\n", error);
}

/* Runtime PM through BACO or BAMACO (amdgpu_pmops_runtime_*, PM05). */
static int slate_xtx_pm_runtime_idle(struct device *dev)
{
    int error = slate_xtx_rust_runtime_idle(slate_xtx_pm_cookie(dev));

    pm_runtime_autosuspend(dev);
    return error;
}

static int slate_xtx_pm_runtime_suspend(struct device *dev)
{
    return slate_xtx_rust_runtime_suspend(slate_xtx_pm_cookie(dev));
}

static int slate_xtx_pm_runtime_resume(struct device *dev)
{
    return slate_xtx_rust_runtime_resume(slate_xtx_pm_cookie(dev));
}

/* Memory phases (MM10) and the hardware phases (PM06) in dev_pm_ops order. */
static const struct dev_pm_ops slate_xtx_pm_ops = {
    .prepare = slate_xtx_pm_prepare,
    .complete = slate_xtx_pm_complete,
    .suspend = slate_xtx_pm_suspend,
    .resume = slate_xtx_pm_resume,
    .freeze = slate_xtx_pm_freeze,
    .thaw = slate_xtx_pm_thaw,
    .poweroff = slate_xtx_pm_suspend,
    .restore = slate_xtx_pm_restore,
    .runtime_suspend = slate_xtx_pm_runtime_suspend,
    .runtime_resume = slate_xtx_pm_runtime_resume,
    .runtime_idle = slate_xtx_pm_runtime_idle,
};

/*
 * No MODULE_DEVICE_TABLE. The Slate boot entry reserves just the selected
 * function before udev starts. Other entries leave matching to amdgpu.
 */
static const struct pci_device_id slate_xtx_pci_ids[] = {
    { PCI_DEVICE(SLATE_XTX_PCI_VENDOR_ATI, SLATE_XTX_PCI_DEVICE_NAVI31) },
    { }
};

static struct pci_driver slate_xtx_pci_driver = {
    .name = SLATE_XTX_MODULE_NAME,
    .id_table = slate_xtx_pci_ids,
    .probe = slate_xtx_pci_probe,
    .remove = slate_xtx_pci_remove,
    .shutdown = slate_xtx_pci_shutdown,
    .driver.pm = &slate_xtx_pm_ops,
    /* The reserve's sysfs files appear after probe and go before remove (M06). The PCI core
     * copies pci_driver.dev_groups over driver.dev_groups at registration, so it goes here. */
    .dev_groups = slate_xtx_reserve_groups,
};

static int __init slate_xtx_init(void)
{
    int error = slate_xtx_rust_init();

    if (error)
        return error;

    error = slate_xtx_services_init();
    if (error) {
        slate_xtx_rust_exit();
        return error;
    }

    error = pci_register_driver(&slate_xtx_pci_driver);
    if (error) {
        slate_xtx_rust_exit();
        slate_xtx_services_exit();
    }

    return error;
}

static void __exit slate_xtx_exit(void)
{
    /* Unregistering runs remove for every bound device before Rust reports leaks. */
    pci_unregister_driver(&slate_xtx_pci_driver);
    slate_xtx_kfd_pgmaps_fini();
    slate_xtx_rust_exit();
    slate_xtx_services_exit();
}

module_init(slate_xtx_init);
module_exit(slate_xtx_exit);

MODULE_DESCRIPTION("Slate XTX 7900: Rust driver for the AMD Radeon RX 7900 XT and XTX");
MODULE_LICENSE("Dual MIT/GPL");
MODULE_VERSION(SLATE_XTX_VERSION);
MODULE_INFO(slate_xtx_core, SLATE_XTX_CORE_HASH);
