// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: tests.bridge.compat_check
 * Purpose: compile every kernel/compat.h wrapper against one kernel tree.
 * Created: 2026-12-09
 * Architecture: built as a throwaway module by tests/bridge/run_compat.sh and
 * never loaded. A wrapper whose branch does not match the tree's API fails to
 * compile here, before any bridge file depends on it.
 */

#include <linux/module.h>

#include "compat.h"

SLATE_XTX_IMPORT_NS(DMA_BUF);

struct compat_owner {
    struct timer_list timer;
};

static unsigned long compat_shrink(struct shrinker *shrinker, struct shrink_control *control)
{
    return slate_xtx_shrinker_owner(shrinker) ? 0 : SHRINK_STOP;
}

static void compat_timer(struct timer_list *timer)
{
    struct compat_owner *owner = slate_xtx_timer_container_of(owner, timer, timer);

    (void)owner;
}

static enum hrtimer_restart compat_hrtimer(struct hrtimer *timer)
{
    return HRTIMER_NORESTART;
}

int slate_xtx_compat_check(struct pci_dev *pdev, struct drm_device *drm, struct dma_resv *resv,
                           struct dma_fence *fence, struct vm_area_struct *vma, struct work_struct *work);

/* Exported so the compiler keeps and fully checks every wrapper call below. */
int slate_xtx_compat_check(struct pci_dev *pdev, struct drm_device *drm, struct dma_resv *resv,
                           struct dma_fence *fence, struct vm_area_struct *vma, struct work_struct *work)
{
    static struct slate_xtx_shrinker shrinker;
    static struct compat_owner owner;
    static struct hrtimer hrtimer;
    static struct delayed_work delayed;
    slate_xtx_map map;
    int result;

    memset(&map, 0, sizeof(map));
    timer_setup(&owner.timer, compat_timer, 0);
    slate_xtx_hrtimer_setup(&hrtimer, compat_hrtimer, CLOCK_MONOTONIC, HRTIMER_MODE_REL);

    result = slate_xtx_shrinker_register(&shrinker, compat_shrink, compat_shrink, &owner, "slate-xtx-compat");
    slate_xtx_shrinker_unregister(&shrinker);
    result |= slate_xtx_timer_delete_sync(&owner.timer);
    result |= slate_xtx_disable_work_sync(work);
    result |= slate_xtx_disable_delayed_work_sync(&delayed);
    result |= slate_xtx_resv_reserve(resv, 1);
    slate_xtx_resv_add_fence(resv, fence, true);
    slate_xtx_vm_flags_set(vma, VM_DONTEXPAND);
    result |= slate_xtx_pci_resize_vram_bar(pdev, 0, 2, 5, 0);
    result |= slate_xtx_send_wedged(drm, false, 0, "");
    pci_dev_put(slate_xtx_next_display(NULL));
#ifdef CONFIG_DEVICE_PRIVATE
    {
        struct migrate_vma migrate = { 0 };
        struct page *page = virt_to_page(vma);

        slate_xtx_zone_device_page_init(page, NULL);
        result |= slate_xtx_zone_device_page_busy(page);
        result |= (int)slate_xtx_migrate_dst(page);
        slate_xtx_migrate_set_fault_page(&migrate, page);
    }
#endif

    return result;
}
EXPORT_SYMBOL_GPL(slate_xtx_compat_check);

MODULE_DESCRIPTION("Slate XTX 7900 compat.h compile check (never loaded)");
MODULE_LICENSE("Dual MIT/GPL");
