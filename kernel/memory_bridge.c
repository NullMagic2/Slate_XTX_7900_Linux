// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.memory_bridge
 * Purpose: user GEM objects, system page arrays, mmap faults, the memory locks,
 * user copies and sync objects for the Rust memory manager.
 * Created: 2026-12-09
 * Ported from: amdgpu_gem.c (object funcs, fault), ttm_pool.c (page arrays) and
 * amdgpu_gem.c amdgpu_gem_add_input_fence and timeline handling, Linux 7.4-rc6.
 * Architecture: kernel/memory.rs calls these for slate_xtx::memory; every function
 * performs one kernel action. Placement, moves and every policy stay in Rust.
 */

#include <linux/atomic.h>
#include <linux/dma-buf.h>
#include <linux/dma-fence-chain.h>
#include <linux/dma-mapping.h>
#include <linux/file.h>
#include <linux/highmem.h>
#include <linux/hmm.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/mmu_notifier.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/pci-p2pdma.h>
#include <linux/sched/mm.h>
#include <linux/slab.h>
#include <linux/sort.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>
#include <asm/set_memory.h>

#include <drm/drm_device.h>
#include <drm/drm_drv.h>
#include <drm/drm_file.h>
#include <drm/drm_gem.h>
#include <drm/ttm/ttm_bo.h>
#include <drm/drm_prime.h>
#include <drm/drm_syncobj.h>
#include <drm/drm_vma_manager.h>

#include "bridge.h"
#include "compat.h"

/* One memory lock per device slot; mirrors MAX_DEVICES in kernel/freestanding.rs. */
#define SLATE_XTX_MEMORY_LOCKS 4

/* User GEM state bits: the GEM part was released, and Rust let go of the object. */
#define SLATE_XTX_UGEM_RELEASED 1
#define SLATE_XTX_UGEM_DETACHED 2
/* Rust still holds the reference slate_xtx_bridge_ugem_create returned: the object never
 * got a userspace handle (a kernel page, an SVM buffer). Dropped with the Rust owner, as
 * amdgpu_bo_free_kernel drops the only reference of a kernel BO. */
#define SLATE_XTX_UGEM_CREATION 4

/* dma_buf_vmap, dma_buf_vunmap and dma_buf_mmap live in the DMA_BUF namespace. */
SLATE_XTX_IMPORT_NS(DMA_BUF);

static struct mutex slate_xtx_memory_locks[SLATE_XTX_MEMORY_LOCKS] = {
    __MUTEX_INITIALIZER(slate_xtx_memory_locks[0]),
    __MUTEX_INITIALIZER(slate_xtx_memory_locks[1]),
    __MUTEX_INITIALIZER(slate_xtx_memory_locks[2]),
    __MUTEX_INITIALIZER(slate_xtx_memory_locks[3]),
};

/* A user buffer. Rust owns placement; this holds the GEM part and the id. */
struct slate_xtx_ugem {
    struct drm_gem_object base;
    u64 cookie;
    u64 rust_id;
    atomic_t state;
    /* The attachment's sg table of an imported dma-buf, for drm_prime_gem_destroy. */
    struct sg_table *sgt;
    /* A dumb buffer (drm_bridge.c): kernel maps go through the VRAM BAR (fbdev, M10). */
    bool dumb;
    bool exported;
    /* On slate_xtx_ugem_live while it has an mmap offset, so teardown can name objects
     * whose last reference never went (drm_mm_takedown would only warn). */
    struct list_head live;
};

static LIST_HEAD(slate_xtx_ugem_live);
static DEFINE_SPINLOCK(slate_xtx_ugem_live_lock);
static atomic_t slate_xtx_export_seq = ATOMIC_INIT(0);

/* System pages backing a GTT buffer, each mapped for the device. Pages come from the
 * Rust pool or fresh from the page allocator; filled counts the ones in place. */
struct slate_xtx_pages {
    struct device *dev;
    u64 cookie;
    u64 count;
    u64 filled;
    bool cached;
    /* Bus addresses of another device's dma-buf; the attachment owns the mapping. */
    bool imported;
    /* Pages of a KFD SVM range or userptr buffer HMM faulted in: not pinned, so only
     * unmapped when dropped. */
    bool hmm;
    struct page **pages;
    dma_addr_t *dma;
    /* Pages left over from a high-order allocation, handed out before new ones. */
    struct page *spare;
    u32 spare_count;
    bool huge_failed;
    bool big256_failed;
    bool big64_failed;
};

/* Fresh pages come in 2 MiB, 256 KiB, or 64 KiB physically contiguous blocks while an
 * array needs that many and stays aligned (ttm_pool's high orders): one allocation, one
 * caching change, and aligned runs that let VM PTEs use PDE_PTE / BIGK fragments. */
#define SLATE_XTX_HUGE_ORDER 9
#define SLATE_XTX_HUGE_PAGES (1u << SLATE_XTX_HUGE_ORDER)
#define SLATE_XTX_BIG256_ORDER 6
#define SLATE_XTX_BIG256_PAGES (1u << SLATE_XTX_BIG256_ORDER)
#define SLATE_XTX_BIG64_ORDER 4
#define SLATE_XTX_BIG64_PAGES (1u << SLATE_XTX_BIG64_ORDER)

/* GTT size in MiB; -1 keeps the default of half of system RAM (amdgpu.gttsize). */
static int slate_xtx_gtt_size_mb = -1;
module_param_named(gtt_size_mb, slate_xtx_gtt_size_mb, int, 0444);
MODULE_PARM_DESC(gtt_size_mb, "GTT size in MiB for Slate XTX 7900 (-1 = half of system RAM)");

s64 slate_xtx_bridge_param_gtt_size_mb(void)
{
    return slate_xtx_gtt_size_mb;
}

/*
 * Splits a high-order allocation into pages and makes them write-combined when needed, in
 * one set_pages_array_wc call so PAT tracks each page as later frees expect. Frees the
 * pages and returns false when that fails.
 */
static bool slate_xtx_block_caching(struct page *page, unsigned int order, bool cached)
{
    u32 count = 1u << order;
    struct page **list;
    bool done = false;
    u32 i;

    split_page(page, order);
    if (cached)
        return true;

    list = kmalloc_array(count, sizeof(*list), GFP_KERNEL);
    if (list) {
        for (i = 0; i < count; i++)
            list[i] = page + i;
        done = !set_pages_array_wc(list, count);
        kfree(list);
    }

    if (!done)
        for (i = 0; i < count; i++)
            __free_page(page + i);
    return done;
}

/* Pages batched per PAT cache-attribute change on allocation and release. */
#define SLATE_XTX_WC_BATCH 32

/* Gives a page back to the page allocator, write-back again if it was write-combined. */
static void slate_xtx_free_page(struct page *page, bool cached)
{
    if (!cached)
        set_pages_array_wb(&page, 1);
    __free_page(page);
}

/* Restores write-back PAT in one batch and frees count pages. */
static void slate_xtx_free_batch(struct page **batch, u64 count, bool cached)
{
    bool wb = cached;
    u64 i;

    if (!count)
        return;
    if (!cached)
        wb = !set_pages_array_wb(batch, count);
    for (i = 0; i < count; i++)
        slate_xtx_free_page(batch[i], wb);
}

/* Attempts one aligned high-order block (2 MiB / 256 KiB / 64 KiB) without stalling on
 * direct reclaim while the device memory lock is held. */
static bool slate_xtx_try_high_order(struct slate_xtx_pages *pages, int node, gfp_t gfp,
                                     unsigned int order, u64 pos, u64 remaining, bool *failed)
{
    u32 count = 1u << order;
    struct page *page;

    if (*failed || pages->spare_count || remaining < count || (pos & (count - 1)))
        return false;

    page = alloc_pages_node(node, (gfp & ~__GFP_DIRECT_RECLAIM) | __GFP_NORETRY, order);
    if (page && slate_xtx_block_caching(page, order, pages->cached)) {
        pages->spare = page;
        pages->spare_count = count;
        return true;
    }

    *failed = true;
    return false;
}

/* One fresh page on the device's NUMA node (ttm_pool allocates with dev_to_node).
 * Sets *needs_wc when a single 4 KiB page still needs write-combined PAT. */
static struct page *slate_xtx_fresh_page(struct slate_xtx_pages *pages, u64 pos, u64 remaining, bool *needs_wc)
{
    const gfp_t gfp = GFP_HIGHUSER | __GFP_ZERO | __GFP_NOWARN;
    int node = dev_to_node(pages->dev);
    struct page *page;

    *needs_wc = false;
    if (!pages->spare_count) {
        if (!slate_xtx_try_high_order(pages, node, gfp, SLATE_XTX_HUGE_ORDER, pos, remaining, &pages->huge_failed)) {
            if (!slate_xtx_try_high_order(pages, node, gfp, SLATE_XTX_BIG256_ORDER, pos, remaining, &pages->big256_failed))
                slate_xtx_try_high_order(pages, node, gfp, SLATE_XTX_BIG64_ORDER, pos, remaining, &pages->big64_failed);
        }
    }

    if (pages->spare_count) {
        page = pages->spare++;
        pages->spare_count--;
        return page;
    }

    page = alloc_pages_node(node, gfp | __GFP_RETRY_MAYFAIL, 0);
    if (page && !pages->cached)
        *needs_wc = true;

    return page;
}

/* Pages of a 2 MiB allocation the array did not use go back to the allocator. */
static void slate_xtx_drop_spare(struct slate_xtx_pages *pages)
{
    struct page *batch[SLATE_XTX_WC_BATCH];

    while (pages->spare_count) {
        u32 count = min_t(u32, pages->spare_count, ARRAY_SIZE(batch));
        u32 i;

        for (i = 0; i < count; i++)
            batch[i] = pages->spare++;
        pages->spare_count -= count;
        slate_xtx_free_batch(batch, count, pages->cached);
    }
}

/* The shrinker of one device's page pool; Rust answers count and scan. */
struct slate_xtx_pool_shrinker {
    struct slate_xtx_shrinker shrinker;
    u64 cookie;
};

static struct slate_xtx_ugem *slate_xtx_to_ugem(struct drm_gem_object *object)
{
    return container_of(object, struct slate_xtx_ugem, base);
}

static void slate_xtx_mark_shared(struct drm_gem_object *object)
{
    struct slate_xtx_ugem *bo;

    if (!object)
        return;
    bo = slate_xtx_to_ugem(object);
    if (READ_ONCE(bo->exported))
        return;
    WRITE_ONCE(bo->exported, true);
    /* Order exported=true before export_seq increment and Rust fence sync. */
    atomic_inc_return(&slate_xtx_export_seq);
    slate_xtx_rust_gem_sync_export(bo->cookie, bo->rust_id);
}

/* The page pool of each device has its own lock: reclaim takes it, never the memory lock. */
static struct mutex slate_xtx_pool_locks[SLATE_XTX_MEMORY_LOCKS] = {
    __MUTEX_INITIALIZER(slate_xtx_pool_locks[0]),
    __MUTEX_INITIALIZER(slate_xtx_pool_locks[1]),
    __MUTEX_INITIALIZER(slate_xtx_pool_locks[2]),
    __MUTEX_INITIALIZER(slate_xtx_pool_locks[3]),
};

int slate_xtx_bridge_pool_lock(u32 index)
{
    if (index >= SLATE_XTX_MEMORY_LOCKS)
        return -EINVAL;

    mutex_lock(&slate_xtx_pool_locks[index]);
    return 0;
}

void slate_xtx_bridge_pool_unlock(u32 index)
{
    if (index < SLATE_XTX_MEMORY_LOCKS)
        mutex_unlock(&slate_xtx_pool_locks[index]);
}

/* One work item per device slot runs GEM frees that no locked call picked up. */
struct slate_xtx_memory_work {
    struct work_struct work;
    u64 cookie;
};

static void slate_xtx_memory_work_run(struct work_struct *work)
{
    slate_xtx_rust_memory_work(container_of(work, struct slate_xtx_memory_work, work)->cookie);
}

#define SLATE_XTX_MEMORY_WORK(n) \
    { .work = __WORK_INITIALIZER(slate_xtx_memory_works[n].work, slate_xtx_memory_work_run), .cookie = (n) + 1 }

static struct slate_xtx_memory_work slate_xtx_memory_works[SLATE_XTX_MEMORY_LOCKS] = {
    SLATE_XTX_MEMORY_WORK(0),
    SLATE_XTX_MEMORY_WORK(1),
    SLATE_XTX_MEMORY_WORK(2),
    SLATE_XTX_MEMORY_WORK(3),
};

void slate_xtx_bridge_memory_work_queue(u32 index)
{
    if (index < SLATE_XTX_MEMORY_LOCKS)
        queue_work(system_unbound_wq, &slate_xtx_memory_works[index].work);
}

/* Returns once the work is neither queued nor running. */
void slate_xtx_bridge_memory_work_cancel(u32 index)
{
    if (index < SLATE_XTX_MEMORY_LOCKS)
        cancel_work_sync(&slate_xtx_memory_works[index].work);
}

int slate_xtx_bridge_memory_trylock(u32 index)
{
    if (index >= SLATE_XTX_MEMORY_LOCKS)
        return -EINVAL;
    return mutex_trylock(&slate_xtx_memory_locks[index]) ? 0 : -EBUSY;
}

int slate_xtx_bridge_memory_lock(u32 index)
{
    if (index >= SLATE_XTX_MEMORY_LOCKS)
        return -EINVAL;

    mutex_lock(&slate_xtx_memory_locks[index]);
    return 0;
}

void slate_xtx_bridge_memory_unlock(u32 index)
{
    if (index < SLATE_XTX_MEMORY_LOCKS)
        mutex_unlock(&slate_xtx_memory_locks[index]);
}

u64 slate_xtx_bridge_total_ram_bytes(void)
{
    return (u64)totalram_pages() << PAGE_SHIFT;
}

u64 slate_xtx_bridge_available_ram_bytes(void)
{
    return (u64)si_mem_available() << PAGE_SHIFT;
}

u64 slate_xtx_bridge_monotonic_ns(void)
{
    return ktime_get_ns();
}

/* ---- system page arrays */

int slate_xtx_bridge_pages_create(u64 pdev, u64 cookie, u64 count, u32 cached, u64 *handle)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct slate_xtx_pages *pages;

    if (!count || count > totalram_pages())
        return -EINVAL;

    pages = kzalloc(sizeof(*pages), GFP_KERNEL);
    if (!pages)
        return -ENOMEM;

    pages->dev = &device->dev;
    pages->cookie = cookie;
    pages->count = count;
    pages->cached = cached;
    pages->pages = kvcalloc(count, sizeof(*pages->pages), GFP_KERNEL);
    pages->dma = kvcalloc(count, sizeof(*pages->dma), GFP_KERNEL);
    if (!pages->pages || !pages->dma) {
        kvfree(pages->dma);
        kvfree(pages->pages);
        kfree(pages);
        return -ENOMEM;
    }

    *handle = (u64)(uintptr_t)pages;
    return 0;
}

/*
 * Appends n pages: a non-zero entry of reuse is a pooled page of the right caching,
 * cleared here; zero means a fresh page. Fresh 4 KiB write-combined pages change PAT
 * in batches so a fallback from 2 MiB pages never stalls on per-page cache flushes.
 */
int slate_xtx_bridge_pages_fill(u64 handle, const u64 *reuse, u64 n)
{
    struct slate_xtx_pages *pages = (struct slate_xtx_pages *)(uintptr_t)handle;
    struct page *batch[SLATE_XTX_WC_BATCH];
    struct page *wc_list[SLATE_XTX_WC_BATCH];
    u64 base = 0;
    u64 fail_index = 0;

    if (n > pages->count - pages->filled)
        return -EINVAL;

    while (base < n) {
        u64 chunk = min_t(u64, n - base, ARRAY_SIZE(batch));
        u64 got = 0;
        u64 wc_count = 0;
        u64 ready_count = 0;
        u64 j;

        for (j = 0; j < chunk; j++) {
            struct page *page = (struct page *)(uintptr_t)reuse[base + j];
            bool needs_wc = false;

            if (page) {
                clear_highpage(page);
            } else {
                u64 pos = pages->filled + j;
                page = slate_xtx_fresh_page(pages, pos, pages->count - pos, &needs_wc);
                if (!page) {
                    fail_index = base + j + 1;
                    goto fail_chunk;
                }
            }

            batch[got++] = page;
            if (needs_wc)
                wc_list[wc_count++] = page;
        }

        if (wc_count && set_pages_array_wc(wc_list, wc_count)) {
            fail_index = base + chunk;
            goto fail_chunk;
        }

        for (j = 0; j < chunk; j++) {
            dma_addr_t bus = dma_map_page(pages->dev, batch[j], 0, PAGE_SIZE, DMA_BIDIRECTIONAL);

            if (dma_mapping_error(pages->dev, bus)) {
                slate_xtx_free_batch(&batch[j], chunk - j, pages->cached);
                fail_index = base + chunk;
                goto fail_reuse;
            }

            pages->pages[pages->filled] = batch[j];
            pages->dma[pages->filled] = bus;
            pages->filled++;
        }

        base += chunk;
        continue;

    fail_chunk:
        /* Fresh 4 KiB pages are still WB; pooled and split-huge pages match pages->cached. */
        for (j = 0; j < got; j++) {
            u64 k;
            bool is_wb = false;

            for (k = 0; k < wc_count; k++) {
                if (wc_list[k] == batch[j]) {
                    is_wb = true;
                    break;
                }
            }
            if (is_wb)
                __free_page(batch[j]);
            else
                batch[ready_count++] = batch[j];
        }
        slate_xtx_free_batch(batch, ready_count, pages->cached);
        goto fail_reuse;
    }

    if (!pages->cached)
        wmb();
    if (pages->filled == pages->count)
        slate_xtx_drop_spare(pages);

    return 0;

fail_reuse:
    /* Pooled pages not yet placed go back to the allocator, not to a leak. */
    for (; fail_index < n; fail_index++)
        if (reuse[fail_index])
            slate_xtx_free_page((struct page *)(uintptr_t)reuse[fail_index], pages->cached);
    slate_xtx_drop_spare(pages);
    return -ENOMEM;
}

/* Unmaps and removes up to capacity pages from the end, for the pool or the allocator. */
u64 slate_xtx_bridge_pages_drain(u64 handle, u64 *out, u64 capacity)
{
    struct slate_xtx_pages *pages = (struct slate_xtx_pages *)(uintptr_t)handle;
    u64 taken = 0;

    /* HMM pages stay the process's; its notifier keeps the GPU off them once they change. */
    if (pages->hmm) {
        while (pages->filled) {
            pages->filled--;
            dma_unmap_page(pages->dev, pages->dma[pages->filled], PAGE_SIZE, DMA_BIDIRECTIONAL);
        }
        return 0;
    }

    /* Imported pages belong to the exporter; dropping the bus addresses is enough. */
    if (pages->imported) {
        pages->filled = 0;
        return 0;
    }

    while (taken < capacity && pages->filled) {
        pages->filled--;
        dma_unmap_page(pages->dev, pages->dma[pages->filled], PAGE_SIZE, DMA_BIDIRECTIONAL);
        out[taken++] = (u64)(uintptr_t)pages->pages[pages->filled];
    }

    return taken;
}

void slate_xtx_bridge_pages_facts(u64 handle, u64 *cookie, u32 *cached)
{
    struct slate_xtx_pages *pages = (struct slate_xtx_pages *)(uintptr_t)handle;

    *cookie = pages->cookie;
    *cached = pages->cached;
}

/* Frees the array; pages still in it go back to the page allocator in batches. */
void slate_xtx_bridge_pages_free(u64 handle)
{
    struct slate_xtx_pages *pages = (struct slate_xtx_pages *)(uintptr_t)handle;
    u64 raw[SLATE_XTX_WC_BATCH];
    u64 taken;

    while ((taken = slate_xtx_bridge_pages_drain(handle, raw, ARRAY_SIZE(raw))) != 0)
        slate_xtx_bridge_pages_release_raw(raw, taken, pages->cached);
    slate_xtx_drop_spare(pages);

    kvfree(pages->dma);
    kvfree(pages->pages);
    kfree(pages);
}

void slate_xtx_bridge_pages_release_raw(const u64 *list, u64 n, u32 cached)
{
    struct page *batch[64];
    u64 i;

    /* The pool has already unmapped these pages. Restore PAT in batches, as on
     * allocation, instead of a separate cache/TLB change for every 4 KiB. */
    while (n) {
        u64 count = min_t(u64, n, ARRAY_SIZE(batch));

        for (i = 0; i < count; i++)
            batch[i] = (struct page *)(uintptr_t)list[i];
        slate_xtx_free_batch(batch, count, cached);
        list += count;
        n -= count;
    }
}

/* ---- the pool shrinker: counts and frees run in Rust under the pool lock */

static unsigned long slate_xtx_pool_count(struct shrinker *shrinker, struct shrink_control *control)
{
    struct slate_xtx_pool_shrinker *pool = slate_xtx_shrinker_owner(shrinker);
    u64 count = slate_xtx_rust_pool_count(pool->cookie);

    return count ? count : SHRINK_EMPTY;
}

static unsigned long slate_xtx_pool_scan(struct shrinker *shrinker, struct shrink_control *control)
{
    struct slate_xtx_pool_shrinker *pool = slate_xtx_shrinker_owner(shrinker);
    u64 freed = slate_xtx_rust_pool_scan(pool->cookie, control->nr_to_scan);

    return freed ? freed : SHRINK_STOP;
}

int slate_xtx_bridge_pool_shrinker_register(u64 cookie, u64 *handle)
{
    struct slate_xtx_pool_shrinker *pool = kzalloc(sizeof(*pool), GFP_KERNEL);
    int error;

    if (!pool)
        return -ENOMEM;

    pool->cookie = cookie;
    error = slate_xtx_shrinker_register(&pool->shrinker, slate_xtx_pool_count, slate_xtx_pool_scan, pool,
                                        SLATE_XTX_MODULE_NAME "-pool");
    if (error) {
        kfree(pool);
        return error;
    }

    *handle = (u64)(uintptr_t)pool;
    return 0;
}

/* Returns once no count or scan callback runs any more. */
void slate_xtx_bridge_pool_shrinker_unregister(u64 handle)
{
    struct slate_xtx_pool_shrinker *pool = (struct slate_xtx_pool_shrinker *)(uintptr_t)handle;

    slate_xtx_shrinker_unregister(&pool->shrinker);
    kfree(pool);
}

int slate_xtx_bridge_pages_bus(u64 handle, u64 first, u64 *out, u64 count)
{
    struct slate_xtx_pages *pages = (struct slate_xtx_pages *)(uintptr_t)handle;
    u64 i;

    if (first > pages->filled || count > pages->filled - first)
        return -EINVAL;

    for (i = 0; i < count; i++)
        out[i] = pages->dma[first + i];

    return 0;
}

/* Copies between a kernel buffer and the pages, one page at a time through kmap. */
static int slate_xtx_pages_copy(struct slate_xtx_pages *pages, u64 offset, u8 *buffer, u64 length, bool to_pages)
{
    if (offset > pages->filled << PAGE_SHIFT || length > (pages->filled << PAGE_SHIFT) - offset)
        return -EINVAL;

    while (length) {
        u64 index = offset >> PAGE_SHIFT;
        u64 within = offset & ~PAGE_MASK;
        u64 chunk = min_t(u64, length, PAGE_SIZE - within);
        struct page *page = pages->pages[index];
        u8 *mapped;

        /* Imported DMA mappings can have a bus address without a CPU page. */
        if (!page)
            return -EOPNOTSUPP;
        mapped = kmap_local_page(page);
        if (to_pages)
            memcpy(mapped + within, buffer, chunk);
        else
            memcpy(buffer, mapped + within, chunk);

        kunmap_local(mapped);
        offset += chunk;
        buffer += chunk;
        length -= chunk;
    }

    return 0;
}

int slate_xtx_bridge_pages_copy_to(u64 handle, u64 offset, const u8 *source, u64 length)
{
    return slate_xtx_pages_copy((struct slate_xtx_pages *)(uintptr_t)handle, offset, (u8 *)source, length, true);
}

int slate_xtx_bridge_pages_copy_from(u64 handle, u64 offset, u8 *destination, u64 length)
{
    return slate_xtx_pages_copy((struct slate_xtx_pages *)(uintptr_t)handle, offset, destination, length, false);
}

/* ---- user GEM objects */

/*
 * The last reference is gone. The GEM part is released here; the struct is freed by
 * whichever of this function and slate_xtx_bridge_ugem_detach runs second, decided by
 * one atomic or, so neither touches it after the other frees it.
 */
static void slate_xtx_ugem_free(struct drm_gem_object *object)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);
    u64 cookie = bo->cookie;
    u64 id = bo->rust_id;

    if (object->import_attach)
        drm_prime_gem_destroy(object, bo->sgt);
    if (bo->live.next) {
        spin_lock(&slate_xtx_ugem_live_lock);
        list_del(&bo->live);
        spin_unlock(&slate_xtx_ugem_live_lock);
    }
    drm_gem_object_release(object);

    if (atomic_fetch_or(SLATE_XTX_UGEM_RELEASED, &bo->state) & SLATE_XTX_UGEM_DETACHED) {
        kfree(bo);
        return;
    }

    slate_xtx_rust_gem_free(cookie, id);
}

/* A file got a handle (creation, PRIME import, flink open). Rust notes a holder other
 * than the creator: a display server holding an application's window. Handles are
 * created outside the memory lock. */
static int slate_xtx_ugem_open(struct drm_gem_object *object, struct drm_file *file)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);
    u64 file_id = (u64)(uintptr_t)file->driver_priv;

    if (file_id && bo->rust_id && !(atomic_read(&bo->state) & SLATE_XTX_UGEM_DETACHED))
        slate_xtx_rust_gem_open(bo->cookie, (u32)(file_id - 1), bo->rust_id);
    return 0;
}

/* A handle of one file was closed; Rust drops that file's mappings of the buffer. */
static void slate_xtx_ugem_close(struct drm_gem_object *object, struct drm_file *file)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);
    u64 file_id = (u64)(uintptr_t)file->driver_priv;

    if (file_id && !(atomic_read(&bo->state) & SLATE_XTX_UGEM_DETACHED))
        slate_xtx_rust_gem_close(bo->cookie, (u32)(file_id - 1), bo->rust_id);
}

/* CPU access to a page: Rust picks the backing under the memory lock and calls back
 * into slate_xtx_bridge_fault_insert_*, so a concurrent move cannot free it first. */
static vm_fault_t slate_xtx_ugem_fault(struct vm_fault *vmf)
{
    struct vm_area_struct *vma = vmf->vma;
    struct drm_gem_object *object = vma->vm_private_data;
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);
    u64 page = (vmf->address - vma->vm_start) >> PAGE_SHIFT;
    int result;
    int index;

    if (atomic_read(&bo->state) & SLATE_XTX_UGEM_DETACHED)
        return VM_FAULT_SIGBUS;

    if (!drm_dev_enter(object->dev, &index))
        return VM_FAULT_SIGBUS;

    page += vma->vm_pgoff - drm_vma_node_start(&object->vma_node);
    result = slate_xtx_rust_gem_fault(bo->cookie, bo->rust_id, page, (u64)(uintptr_t)vmf);
    drm_dev_exit(index);

    /* Non-negative results are the vm_fault_t of the insert; errors become signals. */
    if (result == -ENOMEM)
        return VM_FAULT_OOM;
    if (result < 0)
        return VM_FAULT_SIGBUS;
    return (vm_fault_t)result;
}

static const struct vm_operations_struct slate_xtx_ugem_vm_ops = {
    .fault = slate_xtx_ugem_fault,
    .open = drm_gem_vm_open,
    .close = drm_gem_vm_close,
};

/* dma-buf export: attachments pin the buffer in GTT; the sg table lists its pages. */
static int slate_xtx_ugem_pin(struct drm_gem_object *object)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);

    return slate_xtx_rust_gem_pin(bo->cookie, bo->rust_id);
}

static void slate_xtx_ugem_unpin(struct drm_gem_object *object)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);

    slate_xtx_rust_gem_unpin(bo->cookie, bo->rust_id);
}

int slate_xtx_scanout_tiling(struct drm_gem_object *object, u64 *tiling, u64 *secondary_dcc_offset)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);

    *tiling = 0;
    *secondary_dcc_offset = 0;
    if (object->import_attach || bo->dumb)
        return 0;
    return slate_xtx_rust_gem_tiling(bo->cookie, bo->rust_id, tiling, secondary_dcc_offset);
}

/* Display (M10) pins a framebuffer's buffer for scanout in the kernel floor's window. */
int slate_xtx_scanout_pin(struct drm_gem_object *object, u64 *vram_offset)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);

    if (object->import_attach)
        return -EINVAL;

    slate_xtx_mark_shared(object);
    return slate_xtx_rust_gem_pin_scanout(bo->cookie, bo->rust_id, vram_offset);
}

void slate_xtx_scanout_unpin(struct drm_gem_object *object)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);

    if (!object->import_attach)
        slate_xtx_rust_gem_unpin_scanout(bo->cookie, bo->rust_id);
}

static struct sg_table *slate_xtx_ugem_get_sg_table(struct drm_gem_object *object)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);
    struct slate_xtx_pages *pages;
    struct sg_table *sgt;
    u64 handle = 0;
    int error;

    error = slate_xtx_rust_gem_export_pages(bo->cookie, bo->rust_id, &handle);
    if (error)
        return ERR_PTR(error);

    pages = (struct slate_xtx_pages *)(uintptr_t)handle;
    sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
    if (!sgt)
        return ERR_PTR(-ENOMEM);

    error = sg_alloc_table_from_pages(sgt, pages->pages, pages->filled, 0, pages->filled << PAGE_SHIFT, GFP_KERNEL);
    if (error) {
        kfree(sgt);
        return ERR_PTR(error);
    }

    return sgt;
}

void slate_xtx_ugem_set_dumb(struct drm_gem_object *object)
{
    if (!object->import_attach)
        slate_xtx_to_ugem(object)->dumb = true;
}

/*
 * A dumb buffer's kernel mapping (the fbdev console's, M10) is where it is scanned out:
 * pinned in the scanout window of the kernel floor, which sits in CPU-visible VRAM, and
 * reached through the VRAM BAR, as amdgpu's fbdev maps its VRAM buffer. Pinning it in
 * GTT instead would keep the display from pinning it in VRAM. -ENODEV without display.
 */
static int slate_xtx_ugem_vmap_vram(struct drm_gem_object *object, slate_xtx_map *map)
{
    resource_size_t bytes = 0;
    void __iomem *base = slate_xtx_kms_vram(object->dev, &bytes);
    u64 offset = 0;
    int error;

    if (!base)
        return -ENODEV;

    error = slate_xtx_scanout_pin(object, &offset);
    if (error)
        return error;

    if (offset + object->size > bytes) {
        slate_xtx_scanout_unpin(object);
        return -ENOSPC;
    }

    slate_xtx_map_set_vaddr_iomem(map, (u8 __iomem *)base + offset);
    return 0;
}

/*
 * Kernel mapping (amdgpu_dma_buf_vmap): an import maps through its exporter; a dumb
 * buffer maps in VRAM (above); any other buffer is pinned in GTT, as for an attachment,
 * and its pages are vmapped.
 */
static int slate_xtx_ugem_vmap(struct drm_gem_object *object, slate_xtx_map *map)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);
    struct slate_xtx_pages *pages;
    u64 handle = 0;
    void *address;
    int error;

    if (object->import_attach)
        return dma_buf_vmap(object->import_attach->dmabuf, map);

    if (bo->dumb) {
        error = slate_xtx_ugem_vmap_vram(object, map);
        if (error != -ENODEV)
            return error;
    }

    error = slate_xtx_rust_gem_pin(bo->cookie, bo->rust_id);
    if (error)
        return error;

    error = slate_xtx_rust_gem_export_pages(bo->cookie, bo->rust_id, &handle);
    if (error)
        goto unpin;

    pages = (struct slate_xtx_pages *)(uintptr_t)handle;
    address = vmap(pages->pages, pages->filled, VM_MAP, pages->cached ? PAGE_KERNEL : pgprot_writecombine(PAGE_KERNEL));
    if (!address) {
        error = -ENOMEM;
        goto unpin;
    }

    slate_xtx_map_set_vaddr(map, address);
    return 0;

unpin:
    slate_xtx_rust_gem_unpin(bo->cookie, bo->rust_id);
    return error;
}

static void slate_xtx_ugem_vunmap(struct drm_gem_object *object, slate_xtx_map *map)
{
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);

    if (object->import_attach) {
        dma_buf_vunmap(object->import_attach->dmabuf, map);
        return;
    }

    if (map->is_iomem) {
        slate_xtx_scanout_unpin(object);
        return;
    }

    vunmap(slate_xtx_map_vaddr(map));
    slate_xtx_rust_gem_unpin(bo->cookie, bo->rust_id);
}

/*
 * mmap of a GEM handle: an import is forwarded to its exporter (drm_gem_shmem_mmap
 * does the same); our own buffers get the flags drm_gem_mmap_obj sets and fault in
 * through slate_xtx_ugem_vm_ops.
 */
static int slate_xtx_ugem_mmap(struct drm_gem_object *object, struct vm_area_struct *vma)
{
    if (object->import_attach) {
        int error;

        vma->vm_private_data = NULL;
        vma->vm_ops = NULL;
        error = dma_buf_mmap(object->import_attach->dmabuf, vma, 0);

        /* The exporter's mapping holds its own reference; drop the one DRM took. */
        if (!error)
            drm_gem_object_put(object);
        return error;
    }

    slate_xtx_vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
    vma->vm_page_prot = pgprot_writecombine(vm_get_page_prot(vma->vm_flags));
    vma->vm_page_prot = pgprot_decrypted(vma->vm_page_prot);
    return 0;
}

/*
 * dma-buf export (amdgpu_dma_buf.c): drm_gem_prime_export builds the dma-buf, then our
 * attach, detach, map and unmap replace the GEM defaults so that a peer which reaches
 * our BAR over PCIe (amdgpu_dma_buf_attach) maps a VRAM buffer in place. The exporter
 * stays non-dynamic: buffers are pinned at attach, as drm_gem_map_attach does.
 */
#define SLATE_XTX_P2P_SEGMENT (1ULL << 30)

static int slate_xtx_dmabuf_attach(struct dma_buf *dmabuf, struct dma_buf_attachment *attach)
{
    struct drm_gem_object *object = dmabuf->priv;
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);
    struct pci_dev *pdev = to_pci_dev(object->dev->dev);
    struct device *client = attach->dev;

    if (attach->peer2peer && pci_p2pdma_distance_many(pdev, &client, 1, true) < 0)
        attach->peer2peer = false;

    if (attach->peer2peer)
        return slate_xtx_rust_gem_pin_peer(bo->cookie, bo->rust_id);
    return slate_xtx_rust_gem_pin(bo->cookie, bo->rust_id);
}

static void slate_xtx_dmabuf_detach(struct dma_buf *dmabuf, struct dma_buf_attachment *attach)
{
    struct drm_gem_object *object = dmabuf->priv;
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);

    slate_xtx_rust_gem_unpin(bo->cookie, bo->rust_id);
}

/* A VRAM table has no struct pages: each entry is a dma_map_resource of a BAR range. */
static void slate_xtx_unmap_vram_sgt(struct dma_buf_attachment *attach, struct sg_table *sgt,
                                     enum dma_data_direction dir, unsigned int mapped)
{
    struct scatterlist *sg;
    unsigned int i;

    for_each_sgtable_dma_sg(sgt, sg, i) {
        if (i == mapped)
            break;
        dma_unmap_resource(attach->dev, sg_dma_address(sg), sg_dma_len(sg), dir, DMA_ATTR_SKIP_CPU_SYNC);
    }
}

static struct sg_table *slate_xtx_map_vram_sgt(struct dma_buf_attachment *attach, struct slate_xtx_ugem *bo,
                                               enum dma_data_direction dir)
{
    struct drm_gem_object *object = attach->dmabuf->priv;
    struct pci_dev *pdev = to_pci_dev(object->dev->dev);
    resource_size_t bar = pci_resource_start(pdev, 0);
    u64 size = object->size, offset, bar_offset, bytes;
    struct scatterlist *sg;
    struct sg_table *sgt;
    unsigned int count = 0, mapped = 0;
    int error;

    /* amdgpu_vram_mgr_alloc_sgt: count the segments, then map each one. */
    for (offset = 0; offset < size; offset += bytes) {
        error = slate_xtx_rust_gem_export_run(bo->cookie, bo->rust_id, offset, &bar_offset, &bytes);
        if (error != 1)
            return ERR_PTR(error < 0 ? error : -EINVAL);
        bytes = min3(bytes, size - offset, (u64)SLATE_XTX_P2P_SEGMENT);
        count++;
    }

    sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
    if (!sgt)
        return ERR_PTR(-ENOMEM);

    error = sg_alloc_table(sgt, count, GFP_KERNEL);
    if (error)
        goto free;

    sg = sgt->sgl;
    for (offset = 0; offset < size; offset += bytes, sg = sg_next(sg)) {
        dma_addr_t address;

        error = slate_xtx_rust_gem_export_run(bo->cookie, bo->rust_id, offset, &bar_offset, &bytes);
        if (error != 1) {
            error = error < 0 ? error : -EINVAL;
            goto unmap;
        }
        bytes = min3(bytes, size - offset, (u64)SLATE_XTX_P2P_SEGMENT);

        address = dma_map_resource(attach->dev, bar + bar_offset, bytes, dir, DMA_ATTR_SKIP_CPU_SYNC);
        error = dma_mapping_error(attach->dev, address);
        if (error)
            goto unmap;

        sg_set_page(sg, NULL, bytes, 0);
        sg_dma_address(sg) = address;
        sg_dma_len(sg) = bytes;
        mapped++;
    }

    return sgt;

unmap:
    slate_xtx_unmap_vram_sgt(attach, sgt, dir, mapped);
    sg_free_table(sgt);
free:
    kfree(sgt);
    return ERR_PTR(error);
}

static struct sg_table *slate_xtx_dmabuf_map(struct dma_buf_attachment *attach, enum dma_data_direction dir)
{
    struct drm_gem_object *object = attach->dmabuf->priv;
    struct slate_xtx_ugem *bo = slate_xtx_to_ugem(object);
    u64 bar_offset = 0, bytes = 0;
    struct sg_table *sgt;
    int error;

    error = slate_xtx_rust_gem_export_run(bo->cookie, bo->rust_id, 0, &bar_offset, &bytes);
    if (error < 0)
        return ERR_PTR(error);
    if (error == 1)
        return slate_xtx_map_vram_sgt(attach, bo, dir);

    sgt = slate_xtx_ugem_get_sg_table(object);
    if (IS_ERR(sgt))
        return sgt;

    error = dma_map_sgtable(attach->dev, sgt, dir, DMA_ATTR_SKIP_CPU_SYNC);
    if (error) {
        sg_free_table(sgt);
        kfree(sgt);
        return ERR_PTR(error);
    }

    return sgt;
}

static void slate_xtx_dmabuf_unmap(struct dma_buf_attachment *attach, struct sg_table *sgt,
                                   enum dma_data_direction dir)
{
    if (sgt->sgl && !sg_page(sgt->sgl))
        slate_xtx_unmap_vram_sgt(attach, sgt, dir, sgt->nents);
    else
        dma_unmap_sgtable(attach->dev, sgt, dir, DMA_ATTR_SKIP_CPU_SYNC);

    sg_free_table(sgt);
    kfree(sgt);
}

static const struct dma_buf_ops slate_xtx_dmabuf_ops = {
    .attach = slate_xtx_dmabuf_attach,
    .detach = slate_xtx_dmabuf_detach,
    .map_dma_buf = slate_xtx_dmabuf_map,
    .unmap_dma_buf = slate_xtx_dmabuf_unmap,
    .release = drm_gem_dmabuf_release,
    .mmap = drm_gem_dmabuf_mmap,
    .vmap = drm_gem_dmabuf_vmap,
    .vunmap = drm_gem_dmabuf_vunmap,
};

static struct dma_buf *slate_xtx_ugem_export(struct drm_gem_object *object, int flags)
{
    struct dma_buf *dmabuf = drm_gem_prime_export(object, flags);

    if (!IS_ERR(dmabuf)) {
        slate_xtx_mark_shared(object);
        dmabuf->ops = &slate_xtx_dmabuf_ops;
    }
    return dmabuf;
}

static const struct drm_gem_object_funcs slate_xtx_ugem_funcs = {
    .free = slate_xtx_ugem_free,
    .open = slate_xtx_ugem_open,
    .close = slate_xtx_ugem_close,
    .pin = slate_xtx_ugem_pin,
    .unpin = slate_xtx_ugem_unpin,
    .get_sg_table = slate_xtx_ugem_get_sg_table,
    .export = slate_xtx_ugem_export,
    .vmap = slate_xtx_ugem_vmap,
    .vunmap = slate_xtx_ugem_vunmap,
    .mmap = slate_xtx_ugem_mmap,
    .vm_ops = &slate_xtx_ugem_vm_ops,
};

/* drm_gem_prime_import only recognizes the generic export operations. Like
 * amdgpu, recognize our own exports before attaching or migrating their backing. */
struct drm_gem_object *slate_xtx_gem_prime_import(struct drm_device *drm, struct dma_buf *dmabuf)
{
    if (dmabuf->ops == &slate_xtx_dmabuf_ops) {
        struct drm_gem_object *object = dmabuf->priv;

        if (object->dev == drm) {
            drm_gem_object_get(object);
            return object;
        }
    }

    return drm_gem_prime_import(drm, dmabuf);
}

/*
 * drm_driver.gem_prime_import_sg_table: another device's buffer becomes a GTT buffer
 * whose page array holds the attachment's bus addresses (amdgpu_dma_buf_create_obj).
 */
struct drm_gem_object *slate_xtx_gem_import_sg_table(struct drm_device *drm, struct dma_buf_attachment *attach,
                                                     struct sg_table *sgt)
{
    u64 size = attach->dmabuf->size;
    u64 cookie = (u64)(uintptr_t)drm->dev_private;
    struct slate_xtx_pages *pages;
    struct slate_xtx_ugem *bo;
    struct sg_dma_page_iter iter;
    u64 id = 0;
    int error;

    if (!size || !PAGE_ALIGNED(size))
        return ERR_PTR(-EINVAL);

    pages = kzalloc(sizeof(*pages), GFP_KERNEL);
    bo = kzalloc(sizeof(*bo), GFP_KERNEL);
    if (!pages || !bo)
        goto no_memory;

    pages->count = size >> PAGE_SHIFT;
    pages->cookie = cookie;
    pages->cached = true;
    pages->imported = true;
    pages->dma = kvcalloc(pages->count, sizeof(*pages->dma), GFP_KERNEL);
    pages->pages = kvcalloc(pages->count, sizeof(*pages->pages), GFP_KERNEL);
    if (!pages->dma || !pages->pages)
        goto no_memory;

    for_each_sgtable_dma_page(sgt, &iter, 0) {
        if (pages->filled == pages->count)
            break;
        pages->dma[pages->filled++] = sg_page_iter_dma_address(&iter);
    }

    bo->cookie = cookie;
    bo->sgt = sgt;
    atomic_set(&bo->state, 0);
    bo->base.funcs = &slate_xtx_ugem_funcs;
    drm_gem_private_object_init(drm, &bo->base, size);

    /* On success Rust owns both objects; on failure it adopted neither. */
    error = slate_xtx_rust_gem_import(cookie, (u64)(uintptr_t)bo, (u64)(uintptr_t)pages, size, &id);
    if (error) {
        drm_gem_object_release(&bo->base);
        kfree(bo);
        kvfree(pages->dma);
        kvfree(pages->pages);
        kfree(pages);
        return ERR_PTR(error);
    }

    bo->rust_id = id;
    return &bo->base;

no_memory:
    if (pages) {
        kvfree(pages->dma);
        kvfree(pages->pages);
    }
    kfree(pages);
    kfree(bo);
    return ERR_PTR(-ENOMEM);
}

/* ---- KFD (M15): userptr buffers and dma-buf sharing */

/*
 * KFD SVM migration (kfd_bridge.c): the system side of one migrate_vma chunk as a page
 * array Rust can bind into a GART window for the copy. The pages belong to migrate_vma,
 * so dropping the array only unmaps them. Returns the handle, 0 when out of memory.
 */
u64 slate_xtx_kfd_pages_wrap(struct drm_device *drm, struct page **list, u64 count)
{
    struct slate_xtx_pages *pages = kzalloc(sizeof(*pages), GFP_KERNEL);
    u64 i;

    if (!pages)
        return 0;
    pages->dev = drm->dev;
    pages->cookie = (u64)(uintptr_t)drm->dev_private;
    pages->count = count;
    pages->cached = true;
    pages->hmm = true;
    pages->dma = kvcalloc(count, sizeof(*pages->dma), GFP_KERNEL);
    pages->pages = kvcalloc(count, sizeof(*pages->pages), GFP_KERNEL);
    if (!pages->dma || !pages->pages)
        goto fail;

    for (i = 0; i < count; i++) {
        pages->pages[i] = list[i];
        pages->dma[i] = dma_map_page(pages->dev, list[i], 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
        if (dma_mapping_error(pages->dev, pages->dma[i])) {
            pages->filled = i;
            slate_xtx_bridge_pages_drain((u64)(uintptr_t)pages, NULL, 0);
            goto fail;
        }
    }
    pages->filled = count;
    return (u64)(uintptr_t)pages;

fail:
    kvfree(pages->dma);
    kvfree(pages->pages);
    kfree(pages);
    return 0;
}

#ifdef CONFIG_HMM_MIRROR
/*
 * A mixed range's first run: the pages from the start that are all in system memory,
 * or all in one run of the SVM VRAM buffer page 0 is in. Rust splits the range there.
 */
static u32 slate_kfd_hmm_first_run(u32 device_index, const unsigned long *pfns, u64 count)
{
    u32 slot = 0, page_slot;
    u64 first = 0, index, i;
    bool vram = slate_xtx_kfd_svm_page_info(device_index, hmm_pfn_to_page(pfns[0]), &slot, &first);

    for (i = 1; i < count && i < U32_MAX; i++) {
        bool device = slate_xtx_kfd_svm_page_info(device_index, hmm_pfn_to_page(pfns[i]), &page_slot, &index);

        if (device != vram || (device && (page_slot != slot || index != first + i)))
            break;
    }
    return (u32)i;
}
#endif

/* Per-chunk HMM fault timeout and 64 MiB chunk size so multi-tens-of-GiB MADV_HUGEPAGE
 * arenas yield smoothly without 1-second -EBUSY aborts or mmap_lock stalls. */
#define SLATE_KFD_HMM_TIMEOUT_MS 10000
#define SLATE_KFD_HMM_CHUNK_PAGES 16384ULL
#define SLATE_KFD_HMM_MAX_RETRIES 16

/*
 * Faults the range in through HMM (amdgpu_hmm_range_get_pages) without pinning, with
 * the device's own VRAM pages returned as they are. All in system memory: the pages,
 * DMA mapped and wrapped like a userptr buffer for Rust to adopt. All in one run of a
 * device SVM buffer: that run. Mixed: neither. writable is 0 when a VMA is read-only.
 */
int slate_xtx_bridge_kfd_hmm_get(u64 drm, u64 tgid, u32 device_index, u64 notifier, u64 user, u64 size,
                                 struct slate_kfd_hmm *out)
{
#ifdef CONFIG_HMM_MIRROR
    struct drm_device *device = (struct drm_device *)(uintptr_t)drm;
    struct mmu_interval_notifier *mni = slate_xtx_kfd_svm_mni(notifier);
    u32 hmm_dev = slate_xtx_kfd_svm_device(notifier);
    struct hmm_range range = { 0 };
    struct slate_xtx_pages *pages = NULL;
    struct slate_xtx_ugem *bo = NULL;
    unsigned long *pfns = NULL;
    struct vm_area_struct *vma = NULL;
    struct mm_struct *mm;
    bool write = true;
    unsigned long address;
    u64 count = size >> PAGE_SHIFT;
    u64 device_pages = 0, first = 0, index;
    u32 slot = 0, page_slot;
    u64 i;
    int tries;
    int error;

    memset(out, 0, sizeof(*out));
    if (!size || !PAGE_ALIGNED(size) || !PAGE_ALIGNED(user))
        return -EINVAL;

    mm = tgid ? slate_xtx_kfd_mm_get(tgid) : (mmget_not_zero(current->mm) ? current->mm : NULL);
    if (!mm)
        return -ESRCH;

    error = -ENOMEM;
    pfns = kvcalloc(count, sizeof(*pfns), GFP_KERNEL);
    if (!pfns)
        goto out;

    range.notifier = mni;
    range.dev_private_owner = slate_xtx_kfd_pgmap_owner(device_index);
    error = -EBUSY;
    for (tries = 0; tries < SLATE_KFD_HMM_MAX_RETRIES; tries++) {
        unsigned long seq;
        u64 offset;

        mmap_read_lock(mm);
        /* A VMA without write access is faulted and mapped read-only. */
        write = true;
        for (address = user; address < user + size; address = vma->vm_end) {
            vma = vma_lookup(mm, address);
            if (!vma)
                break;
            if (!(vma->vm_flags & VM_WRITE))
                write = false;
        }
        if (!vma) {
            mmap_read_unlock(mm);
            error = -EFAULT;
            break;
        }
        seq = mmu_interval_read_begin(mni);
        mmap_read_unlock(mm);

        error = 0;
        for (offset = 0; offset < count; offset += SLATE_KFD_HMM_CHUNK_PAGES) {
            u64 chunk = min_t(u64, SLATE_KFD_HMM_CHUNK_PAGES, count - offset);
            unsigned long deadline = jiffies + msecs_to_jiffies(SLATE_KFD_HMM_TIMEOUT_MS);

            range.start = user + (offset << PAGE_SHIFT);
            range.end = range.start + (chunk << PAGE_SHIFT);
            range.hmm_pfns = pfns + offset;
            range.default_flags = HMM_PFN_REQ_FAULT | (write ? HMM_PFN_REQ_WRITE : 0);
            range.notifier_seq = seq;

            do {
                mmap_read_lock(mm);
                error = hmm_range_fault(&range);
                mmap_read_unlock(mm);
                if (error == -EBUSY && mmu_interval_check_retry(mni, seq))
                    break;
            } while (error == -EBUSY && time_before(jiffies, deadline));

            if (error)
                break;
            cond_resched();
        }
        if (error == -EBUSY) {
            cond_resched();
            continue;
        }
        if (error)
            break;

        /*
         * Inspect pfns[] under hmm_rwsem after verifying mmu_interval_read_retry(),
         * so no concurrent invalidation can free or split the pages while we inspect them.
         */
        slate_xtx_bridge_kfd_hmm_read_lock(hmm_dev);
        if (mmu_interval_read_retry(mni, seq)) {
            slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);
            error = -EBUSY;
            cond_resched();
            continue;
        }

        device_pages = 0;
        slot = 0;
        first = 0;
        for (i = 0; i < count; i++) {
            unsigned long pfn = pfns[i];

            if ((pfn & HMM_PFN_ERROR) || !(pfn & HMM_PFN_VALID)) {
                slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);
                error = -EFAULT;
                goto out;
            }
            if (write && !(pfn & HMM_PFN_WRITE))
                write = false;
            if ((i & 0x3fff) == 0x3fff)
                cond_resched();
            if (!slate_xtx_kfd_svm_page_info(device_index, hmm_pfn_to_page(pfn), &page_slot, &index))
                continue;
            if (device_pages == 0) {
                slot = page_slot;
                first = index - i;
            }
            if (page_slot != slot || index != first + i)
                device_pages = count + 1;
            device_pages++;
        }
        if (device_pages == count) {
            slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);
            out->seq = seq;
            out->writable = write;
            out->kind = SLATE_KFD_HMM_VRAM;
            out->vram_slot = slot;
            out->vram_first = first;
            error = 0;
            goto out;
        }
        if (device_pages) {
            u32 first_run = slate_kfd_hmm_first_run(device_index, pfns, count);
            slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);
            out->seq = seq;
            out->writable = write;
            out->kind = SLATE_KFD_HMM_MIXED;
            out->first_run = first_run;
            error = 0;
            goto out;
        }
        slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);

        /* Allocate metadata outside hmm_rwsem so direct reclaim cannot deadlock. */
        if (!pages) {
            error = -ENOMEM;
            pages = kzalloc(sizeof(*pages), GFP_KERNEL);
            bo = kzalloc(sizeof(*bo), GFP_KERNEL);
            if (!pages || !bo)
                goto out;
            pages->dma = kvcalloc(count, sizeof(*pages->dma), GFP_KERNEL);
            pages->pages = kvcalloc(count, sizeof(*pages->pages), GFP_KERNEL);
            if (!pages->dma || !pages->pages)
                goto out;
            pages->dev = device->dev;
            pages->cookie = (u64)(uintptr_t)device->dev_private;
            pages->count = count;
            pages->cached = true;
            pages->hmm = true;
        }

        /*
         * Re-check mmu_interval_read_retry() under hmm_rwsem and DMA-map every page
         * while invalidation is blocked, ensuring no freed or reallocated struct page
         * is ever passed to dma_map_page().
         */
        slate_xtx_bridge_kfd_hmm_read_lock(hmm_dev);
        if (mmu_interval_read_retry(mni, seq)) {
            slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);
            error = -EBUSY;
            cond_resched();
            continue;
        }
        for (i = 0; i < count; i++) {
            unsigned long pfn = pfns[i];

            if ((pfn & HMM_PFN_ERROR) || !(pfn & HMM_PFN_VALID)) {
                pages->filled = i;
                slate_xtx_bridge_pages_drain((u64)(uintptr_t)pages, NULL, 0);
                slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);
                error = -EFAULT;
                goto out;
            }
            pages->pages[i] = hmm_pfn_to_page(pfn);
            pages->dma[i] = dma_map_page(pages->dev, pages->pages[i], 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
            if (dma_mapping_error(pages->dev, pages->dma[i])) {
                pages->filled = i;
                slate_xtx_bridge_pages_drain((u64)(uintptr_t)pages, NULL, 0);
                slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);
                error = -ENOMEM;
                goto out;
            }
            if ((i & 0x3fff) == 0x3fff)
                cond_resched();
        }
        pages->filled = count;
        slate_xtx_bridge_kfd_hmm_read_unlock(hmm_dev);

        bo->cookie = pages->cookie;
        atomic_set(&bo->state, 0);
        bo->base.funcs = &slate_xtx_ugem_funcs;
        drm_gem_private_object_init(device, &bo->base, size);

        out->seq = seq;
        out->writable = write;
        out->kind = SLATE_KFD_HMM_SYSTEM;
        out->gem = (u64)(uintptr_t)bo;
        out->pages = (u64)(uintptr_t)pages;
        pages = NULL;
        bo = NULL;
        error = 0;
        break;
    }

out:
    if (pages) {
        kvfree(pages->dma);
        kvfree(pages->pages);
    }
    kfree(pages);
    kfree(bo);
    kvfree(pfns);
    mmput(mm);
    return error;
#else
    return -EOPNOTSUPP;
#endif
}

/* No device: an HMM fault brings device-private pages back to system memory. */
#define SLATE_KFD_HMM_NO_DEVICE U32_MAX

/*
 * KFD USERPTR (amdgpu_ttm_tt_get_user_pages): the range's pages through HMM under the
 * buffer's notifier, unpinned, with VRAM-resident SVM pages migrated back first. The GEM
 * object is made only when with_gem asks (a new buffer); a restore needs the pages alone.
 */
int slate_xtx_bridge_kfd_userptr_get(u64 drm, u64 tgid, u64 notifier, u64 user, u64 size, u32 with_gem,
                                     struct slate_kfd_hmm *out)
{
    struct slate_xtx_ugem *bo;
    int error;

    error = slate_xtx_bridge_kfd_hmm_get(drm, tgid, SLATE_KFD_HMM_NO_DEVICE, notifier, user, size, out);
    if (error)
        return error;
    if (out->kind != SLATE_KFD_HMM_SYSTEM)
        return -EFAULT;

    if (!with_gem) {
        bo = (struct slate_xtx_ugem *)(uintptr_t)out->gem;
        drm_gem_object_release(&bo->base);
        kfree(bo);
        out->gem = 0;
    }
    return 0;
}

/*
 * KFD MMIO_REMAP: the HDP flush page of the register BAR as a one-page buffer the GPU
 * maps by bus address (AMDGPU_PL_MMIO_REMAP), with no struct page behind it; it is
 * adopted like an import and never moves.
 */
int slate_xtx_bridge_kfd_mmio_pin(u64 drm, u64 pdev, u32 bar, u64 offset, u64 *gem, u64 *handle)
{
    struct drm_device *device = (struct drm_device *)(uintptr_t)drm;
    struct slate_xtx_pages *pages = kzalloc(sizeof(*pages), GFP_KERNEL);
    struct slate_xtx_ugem *bo = kzalloc(sizeof(*bo), GFP_KERNEL);

    if (!pages || !bo)
        goto no_memory;

    pages->dev = device->dev;
    pages->cookie = (u64)(uintptr_t)device->dev_private;
    pages->count = 1;
    pages->imported = true;
    pages->dma = kvcalloc(1, sizeof(*pages->dma), GFP_KERNEL);
    pages->pages = kvcalloc(1, sizeof(*pages->pages), GFP_KERNEL);
    if (!pages->dma || !pages->pages)
        goto no_memory;

    pages->dma[0] = pci_resource_start((struct pci_dev *)(uintptr_t)pdev, bar) + offset;
    pages->filled = 1;

    bo->cookie = pages->cookie;
    atomic_set(&bo->state, 0);
    bo->base.funcs = &slate_xtx_ugem_funcs;
    drm_gem_private_object_init(device, &bo->base, PAGE_SIZE);

    *gem = (u64)(uintptr_t)bo;
    *handle = (u64)(uintptr_t)pages;
    return 0;

no_memory:
    if (pages) {
        kvfree(pages->dma);
        kvfree(pages->pages);
    }
    kfree(pages);
    kfree(bo);
    return -ENOMEM;
}

/* Rust did not adopt a userptr or MMIO buffer: both objects are freed. */
void slate_xtx_bridge_kfd_userptr_abort(u64 gem, u64 handle)
{
    struct slate_xtx_ugem *bo = (struct slate_xtx_ugem *)(uintptr_t)gem;

    drm_gem_object_release(&bo->base);
    kfree(bo);
    slate_xtx_bridge_pages_free(handle);
}

/* After adoption of a userptr or MMIO buffer: its id, a handle in the acquiring file,
 * and the creation reference handed to that handle. */
int slate_xtx_bridge_kfd_userptr_publish(u64 gem, u64 id, u64 drm_file, u32 *handle)
{
    struct slate_xtx_ugem *bo = (struct slate_xtx_ugem *)(uintptr_t)gem;
    int error;

    bo->rust_id = id;
    error = drm_gem_handle_create((struct drm_file *)(uintptr_t)drm_file, &bo->base, handle);
    drm_gem_object_put(&bo->base);
    return error;
}

/*
 * EXPORT_DMABUF: a dma-buf for the allocation's GEM handle, as the GEM export hook makes
 * it (PRIME's handle-to-fd helpers are not exported on every supported kernel), and an
 * fd for the caller. The dma-buf holds its own GEM reference.
 */
int slate_xtx_bridge_kfd_dmabuf_export(u64 drm_file, u32 handle, u32 flags)
{
    struct drm_gem_object *object = drm_gem_object_lookup((struct drm_file *)(uintptr_t)drm_file, handle);
    struct dma_buf *dmabuf;
    int fd;

    if (!object)
        return -ENOENT;

    dmabuf = object->funcs->export(object, (int)flags);
    drm_gem_object_put(object);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    fd = dma_buf_fd(dmabuf, (int)flags);
    if (fd < 0)
        dma_buf_put(dmabuf);
    return fd;
}

/*
 * CRIU (criu_get_prime_handle): a dma-buf for the handle and an fd reserved for it but
 * not installed, so a checkpoint or restore that fails later leaves no fd behind;
 * slate_xtx_bridge_kfd_fd_commit installs or drops it. Returns the fd.
 */
int slate_xtx_bridge_kfd_criu_dmabuf(u64 drm_file, u32 handle, u32 flags, u64 *file)
{
    struct drm_gem_object *object = drm_gem_object_lookup((struct drm_file *)(uintptr_t)drm_file, handle);
    struct dma_buf *dmabuf;
    int fd;

    if (!object)
        return -ENOENT;

    dmabuf = object->funcs->export(object, (int)flags);
    drm_gem_object_put(object);
    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    fd = get_unused_fd_flags(flags);
    if (fd < 0) {
        dma_buf_put(dmabuf);
        return fd;
    }

    *file = (u64)(uintptr_t)dmabuf->file;
    return fd;
}

/*
 * IMPORT_DMABUF: Slate's own export comes back as its GEM object; anything else is
 * imported through PRIME (gem_prime_import_sg_table). Either way the acquiring file gets
 * a handle.
 */
int slate_xtx_bridge_kfd_dmabuf_import(u64 drm, u64 drm_file, u32 fd, u32 *handle)
{
    struct drm_device *device = (struct drm_device *)(uintptr_t)drm;
    struct dma_buf *dmabuf = dma_buf_get((int)fd);
    struct drm_gem_object *object;
    int error;

    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    object = slate_xtx_gem_prime_import(device, dmabuf);
    dma_buf_put(dmabuf);
    if (IS_ERR(object))
        return PTR_ERR(object);

    error = drm_gem_handle_create((struct drm_file *)(uintptr_t)drm_file, object, handle);
    drm_gem_object_put(object);
    return error;
}

/* GET_DMABUF_INFO: only a dma-buf Slate exported from this device names a buffer. */
int slate_xtx_bridge_kfd_dmabuf_info(u64 drm, u32 fd, u64 *id, u64 *size)
{
    struct dma_buf *dmabuf = dma_buf_get((int)fd);
    struct drm_gem_object *object;
    int error = -EINVAL;

    if (IS_ERR(dmabuf))
        return PTR_ERR(dmabuf);

    object = dmabuf->priv;
    if (dmabuf->ops == &slate_xtx_dmabuf_ops && object && object->dev == (struct drm_device *)(uintptr_t)drm) {
        *id = slate_xtx_to_ugem(object)->rust_id;
        *size = object->size;
        error = 0;
    }

    dma_buf_put(dmabuf);
    return error;
}

int slate_xtx_bridge_ugem_create(u64 drm, u64 cookie, u64 size, u64 id, u64 *handle)
{
    struct drm_device *device = (struct drm_device *)(uintptr_t)drm;
    struct slate_xtx_ugem *bo;
    int error;

    if (!size || !PAGE_ALIGNED(size))
        return -EINVAL;

    bo = kzalloc(sizeof(*bo), GFP_KERNEL);
    if (!bo)
        return -ENOMEM;

    bo->cookie = cookie;
    bo->rust_id = id;
    atomic_set(&bo->state, SLATE_XTX_UGEM_CREATION);
    bo->base.funcs = &slate_xtx_ugem_funcs;
    drm_gem_private_object_init(device, &bo->base, size);

    error = drm_gem_create_mmap_offset(&bo->base);
    if (error) {
        drm_gem_object_release(&bo->base);
        kfree(bo);
        return error;
    }

    spin_lock(&slate_xtx_ugem_live_lock);
    list_add_tail(&bo->live, &slate_xtx_ugem_live);
    spin_unlock(&slate_xtx_ugem_live_lock);
    *handle = (u64)(uintptr_t)bo;
    return 0;
}

/* Before the last drm_dev_put: names every GEM object of this device still alive, which
 * would leave its mmap offset behind. Each is a reference someone failed to drop. */
void slate_xtx_bridge_ugem_report_leaks(struct drm_device *drm)
{
    struct slate_xtx_ugem *bo;
    unsigned int count = 0;

    spin_lock(&slate_xtx_ugem_live_lock);
    list_for_each_entry(bo, &slate_xtx_ugem_live, live) {
        if (bo->base.dev != drm)
            continue;
        if (count++ < 16)
            dev_warn(drm->dev, "GEM object %llu (%zu bytes) still has %u references at teardown (state %#x, handles %u, dma-buf %s)\n",
                     bo->rust_id, bo->base.size, kref_read(&bo->base.refcount), atomic_read(&bo->state),
                     bo->base.handle_count, bo->base.dma_buf ? "yes" : "no");
    }
    spin_unlock(&slate_xtx_ugem_live_lock);
    if (count)
        dev_warn(drm->dev, "%u GEM objects outlive the device\n", count);
}

int slate_xtx_bridge_ugem_handle_create(u64 drm_file, u64 gem, u32 *handle)
{
    struct slate_xtx_ugem *bo = (struct slate_xtx_ugem *)(uintptr_t)gem;

    return drm_gem_handle_create((struct drm_file *)(uintptr_t)drm_file, &bo->base, handle);
}

/* Once transferred, only the pending publisher may drop the GEM reference. */
void slate_xtx_bridge_ugem_take_creation(u64 gem)
{
    struct slate_xtx_ugem *bo = (struct slate_xtx_ugem *)(uintptr_t)gem;

    atomic_andnot(SLATE_XTX_UGEM_CREATION, &bo->state);
}

void slate_xtx_bridge_ugem_put(u64 gem)
{
    struct slate_xtx_ugem *bo = (struct slate_xtx_ugem *)(uintptr_t)gem;

    atomic_andnot(SLATE_XTX_UGEM_CREATION, &bo->state);
    drm_gem_object_put(&bo->base);
}

/* Keep references in lookup order, with a second, deduplicated list for ww locking.
 * Distinct imports may share one reservation object. */
struct slate_cs_batch {
    struct ww_acquire_ctx acquire;
    u32 capacity, count, unique;
    int export_seq;
    bool locked;
    struct drm_gem_object *objects[];
};

u64 slate_xtx_bridge_cs_batch_create(u32 capacity)
{
    size_t bytes = struct_size((struct slate_cs_batch *)NULL, objects, (size_t)capacity * 2);
    struct slate_cs_batch *batch = bytes <= PAGE_SIZE ? kmalloc(bytes, GFP_KERNEL) : kvmalloc(bytes, GFP_KERNEL);

    if (batch) {
        batch->capacity = capacity;
        batch->count = 0;
        batch->unique = 0;
        batch->export_seq = 0;
        batch->locked = false;
    }
    return (u64)(uintptr_t)batch;
}

static int slate_ugem_id(struct drm_gem_object *object, u64 *id)
{
    if (object->funcs != &slate_xtx_ugem_funcs ||
        (atomic_read(&slate_xtx_to_ugem(object)->state) & SLATE_XTX_UGEM_DETACHED))
        return -ENOENT;

    *id = slate_xtx_to_ugem(object)->rust_id;
    return 0;
}

/* Transfer the lookup reference directly to the submission. Even on a later
 * validation error the caller drops the batch outside the memory mutex. */
int slate_xtx_bridge_cs_batch_lookup(u64 handle, u64 drm_file, u32 name, u64 *id)
{
    struct slate_cs_batch *batch = (void *)(uintptr_t)handle;
    struct drm_gem_object *object;

    if (batch->count >= batch->capacity)
        return -EINVAL;
    object = drm_gem_object_lookup((struct drm_file *)(uintptr_t)drm_file, name);
    if (!object)
        return -ENOENT;

    batch->objects[batch->count++] = object;
    return slate_ugem_id(object, id);
}

int slate_xtx_bridge_cs_batch_hold(u64 handle, u64 gem)
{
    struct slate_cs_batch *batch = (void *)(uintptr_t)handle;
    struct slate_xtx_ugem *bo = (void *)(uintptr_t)gem;

    if (batch->count >= batch->capacity || !kref_get_unless_zero(&bo->base.refcount))
        return -ENOENT;
    batch->objects[batch->count++] = &bo->base;
    return 0;
}

static int slate_resv_cmp(const void *a, const void *b)
{
    struct drm_gem_object *const *left = a, *const *right = b;
    unsigned long x = (unsigned long)(*left)->resv, y = (unsigned long)(*right)->resv;

    return (x > y) - (x < y);
}

int slate_xtx_bridge_cs_batch_lock(u64 handle, u32 slots)
{
    struct slate_cs_batch *batch = (void *)(uintptr_t)handle;
    struct drm_gem_object **locks = batch->objects + batch->capacity;
    unsigned int i, j, shared = 0;
    int ret;

    batch->export_seq = atomic_read(&slate_xtx_export_seq);
    smp_rmb();
    batch->unique = 0;
    batch->locked = false;

    if (!batch->count)
        return 0;

    /* Only imported, PRIME-exported, or scanout-pinned buffers have external dma_resv
     * readers; private rendering BOs track fences inside Slate's Rust memory manager. */
    for (i = 0; i < batch->count; i++) {
        struct drm_gem_object *obj = batch->objects[i];

        if (obj->import_attach || READ_ONCE(slate_xtx_to_ugem(obj)->exported))
            locks[shared++] = obj;
    }

    if (!shared)
        return 0;

    if (shared == 1) {
        batch->unique = 1;
    } else {
        if (shared <= 16) {
            for (i = 1; i < shared; i++) {
                struct drm_gem_object *key = locks[i];
                unsigned long key_resv = (unsigned long)key->resv;

                j = i;
                while (j > 0 && (unsigned long)locks[j - 1]->resv > key_resv) {
                    locks[j] = locks[j - 1];
                    j--;
                }
                locks[j] = key;
            }
        } else {
            sort(locks, shared, sizeof(*locks), slate_resv_cmp, NULL);
        }
        for (i = 0; i < shared; i++) {
            if (!batch->unique || locks[i]->resv != locks[batch->unique - 1]->resv)
                locks[batch->unique++] = locks[i];
        }
    }

    ret = drm_gem_lock_reservations(locks, batch->unique, &batch->acquire);
    if (ret)
        return ret;
    batch->locked = true;
    for (i = 0; i < batch->unique; i++) {
        ret = slate_xtx_resv_reserve(locks[i]->resv, slots);
        if (ret)
            return ret;
    }
    return (int)batch->unique;
}

u32 slate_xtx_bridge_cs_batch_needs_relock(u64 handle)
{
    struct slate_cs_batch *batch = (void *)(uintptr_t)handle;
    struct drm_gem_object **locks = batch->objects + batch->capacity;
    unsigned int i, j;

    if (likely(atomic_read(&slate_xtx_export_seq) == batch->export_seq))
        return 0;

    for (i = 0; i < batch->count; i++) {
        struct drm_gem_object *obj = batch->objects[i];
        bool found = false;

        if (!obj->import_attach && !READ_ONCE(slate_xtx_to_ugem(obj)->exported))
            continue;
        for (j = 0; j < batch->unique; j++) {
            if (locks[j]->resv == obj->resv) {
                found = true;
                break;
            }
        }
        if (!found)
            return 1;
    }
    return 0;
}

void slate_xtx_bridge_cs_batch_unlock(u64 handle)
{
    struct slate_cs_batch *batch = (void *)(uintptr_t)handle;

    if (batch->locked) {
        drm_gem_unlock_reservations(batch->objects + batch->capacity, batch->unique, &batch->acquire);
        batch->locked = false;
    }
    batch->unique = 0;
}

int slate_xtx_bridge_cs_batch_input(u64 handle, u32 index, u32 explicit_sync, u64 *out)
{
    struct slate_cs_batch *batch = (void *)(uintptr_t)handle;
    struct drm_gem_object *obj = batch->objects[index];
    struct dma_fence *fence = NULL;
    int ret;

    *out = 0;
    if (!obj->import_attach && !READ_ONCE(slate_xtx_to_ugem(obj)->exported))
        return 0;
    ret = slate_xtx_resv_input(obj->resv, explicit_sync, &fence);
    if (!ret)
        *out = (u64)(uintptr_t)fence;
    return ret;
}

void slate_xtx_bridge_cs_batch_publish(u64 handle, u64 fence, u32 write)
{
    struct slate_cs_batch *batch = (void *)(uintptr_t)handle;
    struct drm_gem_object **locks = batch->objects + batch->capacity;
    unsigned int i;

    if (batch->unique)
        slate_xtx_hold_fence_module((struct dma_fence *)(uintptr_t)fence);
    for (i = 0; i < batch->unique; i++)
        slate_xtx_resv_add_fence(locks[i]->resv, (struct dma_fence *)(uintptr_t)fence, write);
}

void slate_xtx_bridge_cs_batch_free(u64 handle)
{
    struct slate_cs_batch *batch = (void *)(uintptr_t)handle;
    unsigned int i;

    if (batch->locked)
        drm_gem_unlock_reservations(batch->objects + batch->capacity, batch->unique, &batch->acquire);
    for (i = 0; i < batch->count; i++)
        drm_gem_object_put(batch->objects[i]);
    kvfree(batch);
}

/* Resolves a handle to the Rust id; an object of another driver or a detached one is ENOENT. */
int slate_xtx_bridge_ugem_lookup(u64 drm_file, u32 handle, u64 *id)
{
    struct drm_gem_object *object = drm_gem_object_lookup((struct drm_file *)(uintptr_t)drm_file, handle);
    int error = 0;

    if (!object)
        return -ENOENT;

    error = slate_ugem_id(object, id);
    drm_gem_object_put(object);
    return error;
}

int slate_xtx_bridge_ugem_mmap_offset(u64 gem, u64 *offset)
{
    struct slate_xtx_ugem *bo = (struct slate_xtx_ugem *)(uintptr_t)gem;

    *offset = drm_vma_node_offset_addr(&bo->base.vma_node);
    return 0;
}

/* Zaps CPU mappings before a move. A released object has no mappings left: each
 * mapping holds a reference, so release only happens after the last one closed. */
void slate_xtx_bridge_ugem_unmap_cpu(u64 gem)
{
    struct slate_xtx_ugem *bo = (struct slate_xtx_ugem *)(uintptr_t)gem;

    if (!(atomic_read(&bo->state) & SLATE_XTX_UGEM_RELEASED))
        drm_vma_node_unmap(&bo->base.vma_node, bo->base.dev->anon_inode->i_mapping);
}

/* Rust drops its owner: free now when the GEM part is gone, else at release. */
void slate_xtx_bridge_ugem_detach(u64 gem)
{
    struct slate_xtx_ugem *bo = (struct slate_xtx_ugem *)(uintptr_t)gem;

    int state = atomic_fetch_or(SLATE_XTX_UGEM_DETACHED, &bo->state);

    if (state & SLATE_XTX_UGEM_RELEASED) {
        kfree(bo);
        return;
    }
    /* The creation reference was never handed on: it is the last one Rust owns. Its
     * release now sees DETACHED and frees the struct without calling back into Rust. */
    if (state & SLATE_XTX_UGEM_CREATION)
        drm_gem_object_put(&bo->base);
}

/* As in ttm_bo_vm_fault_reserved, install a bounded group under the backing
 * lock. Only the requested page determines the result returned to the VM. */
static vm_fault_t slate_xtx_prefault(struct vm_fault *fault, u64 available, struct page **pages,
                                     unsigned long first_pfn, pgprot_t prot)
{
    unsigned long addr = fault->address;
    u64 count = min_t(u64, available, TTM_BO_VM_NUM_PREFAULT);
    u64 i;

    count = min_t(u64, count, (fault->vma->vm_end - addr) >> PAGE_SHIFT);
    if (!count)
        return VM_FAULT_SIGBUS;

    for (i = 0; i < count; i++, addr += PAGE_SIZE) {
        unsigned long pfn = first_pfn + i;
        vm_fault_t result;

        if (pages) {
            if (!pages[i])
                return i ? VM_FAULT_NOPAGE : VM_FAULT_SIGBUS;
            pfn = page_to_pfn(pages[i]);
        }
        result = vmf_insert_pfn_prot(fault->vma, addr, pfn, prot);
        if (result != VM_FAULT_NOPAGE)
            return i ? VM_FAULT_NOPAGE : result;
    }
    return VM_FAULT_NOPAGE;
}

int slate_xtx_bridge_fault_insert_vram(u64 vmf, u64 pdev, u64 bar_offset, u64 run_pages)
{
    struct vm_fault *fault = (struct vm_fault *)(uintptr_t)vmf;
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    unsigned long pfn = (pci_resource_start(device, SLATE_XTX_VRAM_BAR) + bar_offset) >> PAGE_SHIFT;
    pgprot_t protection = pgprot_writecombine(vm_get_page_prot(fault->vma->vm_flags));

    u64 length = pci_resource_len(device, SLATE_XTX_VRAM_BAR);

    if (bar_offset >= length)
        return VM_FAULT_SIGBUS;
    run_pages = min_t(u64, run_pages, (length - bar_offset) >> PAGE_SHIFT);
    return slate_xtx_prefault(fault, run_pages, NULL, pfn, protection);
}

/* Bus address and length of the doorbell BAR, for DOORBELL-domain buffers. */
void slate_xtx_bridge_doorbell_facts(u64 pdev, u64 *start, u64 *length)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;

    *start = pci_resource_start(device, SLATE_XTX_DOORBELL_BAR);
    *length = pci_resource_len(device, SLATE_XTX_DOORBELL_BAR);
}

/* A doorbell page: BAR 2, uncached, as amdgpu maps AMDGPU_PL_DOORBELL. */
int slate_xtx_bridge_fault_insert_doorbell(u64 vmf, u64 pdev, u64 bar_offset)
{
    struct vm_fault *fault = (struct vm_fault *)(uintptr_t)vmf;
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    unsigned long pfn = (pci_resource_start(device, SLATE_XTX_DOORBELL_BAR) + bar_offset) >> PAGE_SHIFT;

    if (bar_offset >= pci_resource_len(device, SLATE_XTX_DOORBELL_BAR))
        return VM_FAULT_SIGBUS;

    return vmf_insert_pfn_prot(fault->vma, fault->address, pfn, pgprot_noncached(vm_get_page_prot(fault->vma->vm_flags)));
}

int slate_xtx_bridge_fault_insert_page(u64 vmf, u64 handle, u64 index)
{
    struct vm_fault *fault = (struct vm_fault *)(uintptr_t)vmf;
    struct slate_xtx_pages *pages = (struct slate_xtx_pages *)(uintptr_t)handle;
    pgprot_t protection = vm_get_page_prot(fault->vma->vm_flags);

    struct drm_gem_object *object = fault->vma->vm_private_data;
    u64 limit = min_t(u64, pages->filled, object->size >> PAGE_SHIFT);

    if (index >= limit || !pages->pages)
        return VM_FAULT_SIGBUS;

    if (!pages->cached)
        protection = pgprot_writecombine(protection);

    return slate_xtx_prefault(fault, limit - index, &pages->pages[index], 0, protection);
}

/* ---- user copies and sync objects */

int slate_xtx_bridge_copy_to_user(u64 user, const u8 *source, u64 length)
{
    return copy_to_user(u64_to_user_ptr(user), source, length) ? -EFAULT : 0;
}

int slate_xtx_bridge_copy_from_user(u64 user, u8 *destination, u64 length)
{
    return copy_from_user(destination, u64_to_user_ptr(user), length) ? -EFAULT : 0;
}

int slate_xtx_bridge_syncobj_check(u64 drm_file, u32 handle)
{
    struct drm_syncobj *syncobj = drm_syncobj_find((struct drm_file *)(uintptr_t)drm_file, handle);

    if (!syncobj)
        return -ENOENT;

    drm_syncobj_put(syncobj);
    return 0;
}

int slate_xtx_bridge_syncobj_wait(u64 drm_file, u32 handle)
{
    struct dma_fence *fence;
    int error = drm_syncobj_find_fence((struct drm_file *)(uintptr_t)drm_file, handle, 0, 0, &fence);

    if (error)
        return error;

    dma_fence_wait(fence, false);
    dma_fence_put(fence);
    return 0;
}

/* Page tables were written by CPU, so the update fence is the signalled stub. */
int slate_xtx_bridge_syncobj_signal(u64 drm_file, u32 handle, u64 point)
{
    struct drm_syncobj *syncobj = drm_syncobj_find((struct drm_file *)(uintptr_t)drm_file, handle);
    struct dma_fence *stub;

    if (!syncobj)
        return -ENOENT;

    stub = dma_fence_get_stub();

    if (point) {
        struct dma_fence_chain *chain = dma_fence_chain_alloc();

        if (!chain) {
            dma_fence_put(stub);
            drm_syncobj_put(syncobj);
            return -ENOMEM;
        }

        drm_syncobj_add_point(syncobj, chain, stub, point);
    } else {
        drm_syncobj_replace_fence(syncobj, stub);
    }

    dma_fence_put(stub);
    drm_syncobj_put(syncobj);
    return 0;
}
