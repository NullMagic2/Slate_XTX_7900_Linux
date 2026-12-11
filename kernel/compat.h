/* SPDX-License-Identifier: MIT OR GPL-2.0-only */
/*
 * Module: kernel.compat
 * Purpose: one stable C interface over kernel APIs that changed between 5.15 and mainline.
 * Created: 2026-12-09
 * Architecture: bridge files call these wrappers instead of the kernel APIs; each
 * branch is chosen by a SLATE_XTX_HAVE_* define from kernel_api.h (probe_api.sh).
 * Every compatibility branch lives here, so Rust and the other bridge files never
 * see a kernel version difference. The wrappers make no policy decisions.
 */

#ifndef SLATE_XTX_COMPAT_H
#define SLATE_XTX_COMPAT_H

#include <linux/device.h>
#include <linux/dma-resv.h>
#include <linux/hrtimer.h>
#include <linux/kobject.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/shrinker.h>
#include <linux/slab.h>
#include <linux/timer.h>
#include <linux/workqueue.h>

#include <drm/drm_device.h>
#include <drm/drm_drv.h>
#include <drm/drm_file.h>

#include "kernel_api.h"

#ifdef SLATE_XTX_HAVE_PCI_APERTURE
#include <linux/aperture.h>
#else
#include <drm/drm_aperture.h>
#endif

static inline int slate_xtx_remove_firmware_fb(struct pci_dev *pdev, const struct drm_driver *driver)
{
#ifdef SLATE_XTX_HAVE_PCI_APERTURE
    return aperture_remove_conflicting_pci_devices(pdev, driver->name);
#else
    return drm_aperture_remove_conflicting_pci_framebuffers(pdev, driver);
#endif
}

#ifdef SLATE_XTX_HAVE_IOSYS_MAP
#include <linux/iosys-map.h>
typedef struct iosys_map slate_xtx_map;
#else
#include <linux/dma-buf-map.h>
typedef struct dma_buf_map slate_xtx_map;
#endif

/* Namespace imports take a string literal since 6.13 and a bare token before. */
#ifdef SLATE_XTX_HAVE_IMPORT_NS_STRING
#define SLATE_XTX_IMPORT_NS(ns) MODULE_IMPORT_NS(#ns)
#else
#define SLATE_XTX_IMPORT_NS(ns) MODULE_IMPORT_NS(ns)
#endif

/*
 * A Rust-owned shrinker. Before 6.7 there is no shrinker_alloc or private_data,
 * so the shrinker is embedded and its owner found with container_of.
 */
struct slate_xtx_shrinker {
    struct shrinker *shrinker;
    void *owner;
#ifndef SLATE_XTX_HAVE_SHRINKER_ALLOC
    struct shrinker legacy;
#endif
};

typedef unsigned long (*slate_xtx_shrink_fn)(struct shrinker *, struct shrink_control *);

static inline int slate_xtx_shrinker_register(struct slate_xtx_shrinker *wrapper, slate_xtx_shrink_fn count,
                                              slate_xtx_shrink_fn scan, void *owner, const char *name)
{
    struct shrinker *shrinker;

#ifdef SLATE_XTX_HAVE_SHRINKER_ALLOC
    shrinker = shrinker_alloc(0, "%s", name);
    if (!shrinker)
        return -ENOMEM;
    shrinker->private_data = owner;
#else
    shrinker = &wrapper->legacy;
    memset(shrinker, 0, sizeof(*shrinker));
#endif

    shrinker->count_objects = count;
    shrinker->scan_objects = scan;
    shrinker->seeks = DEFAULT_SEEKS;
    wrapper->shrinker = shrinker;
    wrapper->owner = owner;

#if defined(SLATE_XTX_HAVE_SHRINKER_ALLOC)
    shrinker_register(shrinker);
    return 0;
#elif defined(SLATE_XTX_HAVE_REGISTER_SHRINKER_NAME)
    return register_shrinker(shrinker, "%s", name);
#else
    return register_shrinker(shrinker);
#endif
}

static inline void slate_xtx_shrinker_unregister(struct slate_xtx_shrinker *wrapper)
{
    if (!wrapper->shrinker)
        return;

#ifdef SLATE_XTX_HAVE_SHRINKER_ALLOC
    shrinker_free(wrapper->shrinker);
#else
    unregister_shrinker(wrapper->shrinker);
#endif
    wrapper->shrinker = NULL;
}

static inline void *slate_xtx_shrinker_owner(struct shrinker *shrinker)
{
#ifdef SLATE_XTX_HAVE_SHRINKER_ALLOC
    return shrinker->private_data;
#else
    return container_of(shrinker, struct slate_xtx_shrinker, legacy)->owner;
#endif
}

/* del_timer_sync became timer_delete_sync in 6.2 and was removed in 6.15. */
static inline int slate_xtx_timer_delete_sync(struct timer_list *timer)
{
#ifdef SLATE_XTX_HAVE_TIMER_DELETE_SYNC
    return timer_delete_sync(timer);
#else
    return del_timer_sync(timer);
#endif
}

/* from_timer became timer_container_of in 6.16. */
#ifdef SLATE_XTX_HAVE_TIMER_CONTAINER_OF
#define slate_xtx_timer_container_of(var, timer, field) timer_container_of(var, timer, field)
#else
#define slate_xtx_timer_container_of(var, timer, field) from_timer(var, timer, field)
#endif

/* hrtimer_setup replaced hrtimer_init plus a function assignment in 6.13. */
static inline void slate_xtx_hrtimer_setup(struct hrtimer *timer, enum hrtimer_restart (*function)(struct hrtimer *),
                                           clockid_t clock, enum hrtimer_mode mode)
{
#ifdef SLATE_XTX_HAVE_HRTIMER_SETUP
    hrtimer_setup(timer, function, clock, mode);
#else
    hrtimer_init(timer, clock, mode);
    timer->function = function;
#endif
}

/*
 * disable_work_sync (6.10) also blocks re-queueing. Older kernels only cancel,
 * so callers must stop re-arming before teardown; the Rust work owner does.
 */
static inline bool slate_xtx_disable_work_sync(struct work_struct *work)
{
#ifdef SLATE_XTX_HAVE_DISABLE_WORK_SYNC
    return disable_work_sync(work);
#else
    return cancel_work_sync(work);
#endif
}

/* disable_delayed_work_sync (6.10) also blocks re-queueing; older kernels cancel. */
static inline bool slate_xtx_disable_delayed_work_sync(struct delayed_work *work)
{
#ifdef SLATE_XTX_HAVE_DISABLE_DELAYED_WORK_SYNC
    return disable_delayed_work_sync(work);
#else
    return cancel_delayed_work_sync(work);
#endif
}

/* dma_resv moved from shared and exclusive slots to usage classes in 5.19. */
static inline int slate_xtx_resv_reserve(struct dma_resv *resv, unsigned int count)
{
#ifdef SLATE_XTX_HAVE_DMA_RESV_USAGE
    return dma_resv_reserve_fences(resv, count);
#else
    return dma_resv_reserve_shared(resv, count);
#endif
}

static inline int slate_xtx_resv_input(struct dma_resv *resv, bool explicit_sync, struct dma_fence **fence)
{
#ifdef SLATE_XTX_HAVE_DMA_RESV_SINGLETON
    return dma_resv_get_singleton(resv, explicit_sync ? DMA_RESV_USAGE_KERNEL : DMA_RESV_USAGE_READ, fence);
#else
    long ret;

#ifdef SLATE_XTX_HAVE_DMA_RESV_USAGE
    ret = dma_resv_wait_timeout(resv, explicit_sync ? DMA_RESV_USAGE_KERNEL : DMA_RESV_USAGE_READ,
                                true, MAX_SCHEDULE_TIMEOUT);
#else
    ret = explicit_sync ? 1 : dma_resv_wait_timeout_rcu(resv, true, true, MAX_SCHEDULE_TIMEOUT);
#endif
    return ret < 0 ? (int)ret : 0;
#endif
}

static inline void slate_xtx_resv_add_fence(struct dma_resv *resv, struct dma_fence *fence, bool write)
{
#ifdef SLATE_XTX_HAVE_DMA_RESV_USAGE
    dma_resv_add_fence(resv, fence, write ? DMA_RESV_USAGE_WRITE : DMA_RESV_USAGE_READ);
#else
    if (write)
        dma_resv_add_excl_fence(resv, fence);
    else
        dma_resv_add_shared_fence(resv, fence);
#endif
}

/* Kernel-address helpers of the map type, renamed from dma_buf_map in 5.18. */
static inline void slate_xtx_map_set_vaddr(slate_xtx_map *map, void *vaddr)
{
#ifdef SLATE_XTX_HAVE_IOSYS_MAP
    iosys_map_set_vaddr(map, vaddr);
#else
    dma_buf_map_set_vaddr(map, vaddr);
#endif
}

static inline void slate_xtx_map_set_vaddr_iomem(slate_xtx_map *map, void __iomem *vaddr)
{
#ifdef SLATE_XTX_HAVE_IOSYS_MAP
    iosys_map_set_vaddr_iomem(map, vaddr);
#else
    dma_buf_map_set_vaddr_iomem(map, vaddr);
#endif
}

static inline void *slate_xtx_map_vaddr(const slate_xtx_map *map)
{
    return map->is_iomem ? NULL : map->vaddr;
}

/* vm_flags became read-only behind helpers in 6.3. */
static inline void slate_xtx_vm_flags_set(struct vm_area_struct *vma, vm_flags_t flags)
{
#ifdef SLATE_XTX_HAVE_VM_FLAGS_SET
    vm_flags_set(vma, flags);
#else
    vma->vm_flags |= flags;
#endif
}

/*
 * Resizes the VRAM BAR with memory decoding already off. Newer kernels release and
 * reassign every BAR not in the exclude mask; older ones need it done by hand.
 */
static inline int slate_xtx_pci_resize_vram_bar(struct pci_dev *pdev, int vram_bar, int doorbell_bar,
                                                int register_bar, int size)
{
#ifdef SLATE_XTX_HAVE_PCI_RESIZE_EXCLUDE
    return pci_resize_resource(pdev, vram_bar, size, BIT(register_bar));
#else
    int error;

    pci_release_resource(pdev, doorbell_bar);
    pci_release_resource(pdev, vram_bar);
    error = pci_resize_resource(pdev, vram_bar, size);
    pci_assign_unassigned_bus_resources(pdev->bus);
    return error;
#endif
}

/* Next display-class PCI device after from; pci_get_base_class appeared in 6.0. */
static inline struct pci_dev *slate_xtx_next_display(struct pci_dev *from)
{
#ifdef SLATE_XTX_HAVE_PCI_GET_BASE_CLASS
    return pci_get_base_class(PCI_BASE_CLASS_DISPLAY, from);
#else
    struct pci_dev *device = from;

    while ((device = pci_get_device(PCI_ANY_ID, PCI_ANY_ID, device)))
        if ((device->class >> 16) == PCI_BASE_CLASS_DISPLAY)
            return device;

    return NULL;
#endif
}

/* Wedged-event method names, as the DRM core writes them into the uevent. */
#define SLATE_XTX_WEDGE_NONE "none"
#define SLATE_XTX_WEDGE_REBIND "rebind"

/*
 * drm_dev_wedged_event appeared in 6.14 and later took the guilty task (pid and comm);
 * older kernels get the same WEDGED, PID and TASK keys in a plain change uevent.
 */
static inline int slate_xtx_send_wedged(struct drm_device *drm, bool needs_rebind, u64 pid, const char *comm)
{
#if defined(SLATE_XTX_HAVE_WEDGED_EVENT_TASK)
    struct drm_wedge_task_info info;

    if (pid) {
        memset(&info, 0, sizeof(info));
        info.pid = (pid_t)pid;
        strscpy(info.comm, comm, sizeof(info.comm));
        return drm_dev_wedged_event(drm, needs_rebind ? DRM_WEDGE_RECOVERY_REBIND : DRM_WEDGE_RECOVERY_NONE, &info);
    }
    return drm_dev_wedged_event(drm, needs_rebind ? DRM_WEDGE_RECOVERY_REBIND : DRM_WEDGE_RECOVERY_NONE, NULL);
#elif defined(SLATE_XTX_HAVE_WEDGED_EVENT)
    (void)pid;
    (void)comm;
    return drm_dev_wedged_event(drm, needs_rebind ? DRM_WEDGE_RECOVERY_REBIND : DRM_WEDGE_RECOVERY_NONE);
#else
    char event[] = "WEDGED=" SLATE_XTX_WEDGE_NONE;
    char rebind[] = "WEDGED=" SLATE_XTX_WEDGE_REBIND;
    char pid_key[32];
    char task_key[32];
    char *envp[] = { needs_rebind ? rebind : event, NULL, NULL, NULL };

    if (pid) {
        snprintf(pid_key, sizeof(pid_key), "PID=%llu", (unsigned long long)pid);
        snprintf(task_key, sizeof(task_key), "TASK=%s", comm);
        envp[1] = pid_key;
        envp[2] = task_key;
    }

    return kobject_uevent_env(&drm->primary->kdev->kobj, KOBJ_CHANGE, envp);
#endif
}

#ifdef CONFIG_DEVICE_PRIVATE
#include <linux/memremap.h>
#include <linux/migrate.h>
#include <linux/pagemap.h>

/*
 * A free device-private page becomes a migration target (KFD SVM VRAM pages, M15):
 * referenced and locked. 6.1 added zone_device_page_init, later kernels gave it the pagemap and
 * an order; 5.15 takes the reference and lock by hand, as amdgpu did then.
 */
static inline void slate_xtx_zone_device_page_init(struct page *page, struct dev_pagemap *pgmap)
{
#if defined(SLATE_XTX_HAVE_ZONE_DEVICE_PAGE_INIT_ORDER)
    zone_device_page_init(page, pgmap, 0);
#elif defined(SLATE_XTX_HAVE_ZONE_DEVICE_PAGE_INIT)
    zone_device_page_init(page);
#else
    get_page(page);
    lock_page(page);
#endif
}

/* Whether a device-private page is still in use: idle pages rest at 0 references since
 * zone_device_page_init exists, at 1 before. */
static inline bool slate_xtx_zone_device_page_busy(struct page *page)
{
#if defined(SLATE_XTX_HAVE_ZONE_DEVICE_PAGE_INIT_ORDER) || defined(SLATE_XTX_HAVE_ZONE_DEVICE_PAGE_INIT)
    return page_ref_count(page) != 0;
#else
    return page_ref_count(page) != 1;
#endif
}

/* A migration destination; before 5.18 the driver also marked it locked. */
static inline unsigned long slate_xtx_migrate_dst(struct page *page)
{
#ifdef MIGRATE_PFN_LOCKED
    return migrate_pfn(page_to_pfn(page)) | MIGRATE_PFN_LOCKED;
#else
    return migrate_pfn(page_to_pfn(page));
#endif
}

/* migrate_vma's fault_page (6.1): the page a CPU fault is migrating back. */
static inline void slate_xtx_migrate_set_fault_page(struct migrate_vma *migrate, struct page *page)
{
#ifdef SLATE_XTX_HAVE_MIGRATE_FAULT_PAGE
    migrate->fault_page = page;
#endif
}
#endif

/* class_create lost its module argument in 6.4 (KFD's /dev/slate_kfd class, M15). */
static inline struct class *slate_xtx_class_create(const char *name)
{
#ifdef SLATE_XTX_HAVE_CLASS_CREATE_NAME_ONLY
    return class_create(name);
#else
    return class_create(THIS_MODULE, name);
#endif
}

#endif
