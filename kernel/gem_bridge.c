// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.gem_bridge
 * Purpose: dma_fence and GEM buffer-object glue for Rust owners.
 * Created: 2026-12-09
 * Ported from: amdgpu_fence.c amdgpu_fence_ops and amdgpu_gem.c object funcs, Linux 7.4-rc6.
 * Architecture: kernel/objects.rs calls these for the Fence and BufferObject owners;
 * each Rust owner holds one reference and its drop puts it. Rust decides when and
 * with which error a fence signals; this file only takes the fence lock and signals.
 */

#include <linux/dma-fence.h>
#include <linux/dma-fence-array.h>
#include <linux/dma-fence-chain.h>
#include <linux/mempool.h>
#include <linux/module.h>
#include <linux/rcupdate.h>
#include <linux/slab.h>
#include <linux/spinlock.h>

#include <drm/drm_device.h>
#include <drm/drm_gem.h>

#include "bridge.h"

/* Timeline name reported to sync_file and dma-buf debugfs readers. */
#define SLATE_XTX_FENCE_TIMELINE "slate_xtx"

/*
 * The dma_fence stays the first member, so the allocation starts at the fence. pooled
 * marks a fence from the reserve mempool (M06 RS01), which release returns there.
 */
struct slate_xtx_fence {
    struct dma_fence base;
    spinlock_t lock;
    u64 owner;
    bool pooled;
    bool published;
};

/* Fences kept back for allocations under memory pressure; NULL before Rust sizes it. */
static mempool_t *slate_xtx_fence_pool;

/* A GEM object; VRAM and GTT placement are owned by the Rust memory manager. */
struct slate_xtx_bo {
    struct drm_gem_object base;
};

static const char *slate_xtx_fence_driver_name(struct dma_fence *fence)
{
    return SLATE_XTX_DRM_NAME;
}

static const char *slate_xtx_fence_timeline_name(struct dma_fence *fence)
{
    return SLATE_XTX_FENCE_TIMELINE;
}

static void slate_xtx_fence_free_rcu(struct rcu_head *head)
{
    struct slate_xtx_fence *fence = container_of(head, struct slate_xtx_fence, base.rcu);
    mempool_t *pool = READ_ONCE(slate_xtx_fence_pool);

    /* Pool elements are kmalloc objects, so kfree is right once the pool is gone. */
    if (fence->pooled && pool)
        mempool_free(fence, pool);
    else
        kfree(fence);
}

/* The default release, kfree_rcu, with the pool's elements going back to the pool. */
static void slate_xtx_fence_release(struct dma_fence *base)
{
    struct slate_xtx_fence *fence = container_of(base, struct slate_xtx_fence, base);
    bool published = fence->published;

    call_rcu(&base->rcu, slate_xtx_fence_free_rcu);
    if (published)
        module_put(THIS_MODULE);
}

/* A PRIME consumer can retain this fence after the last Slate file closes.
 * Publication is serialized by the scheduler lock and holds a live reference.
 * Module exit drains queued RCU callbacks before destroying the pool. */
void slate_xtx_hold_fence_module(struct dma_fence *base)
{
    struct slate_xtx_fence *fence = container_of(base, struct slate_xtx_fence, base);

    if (!fence->published) {
        __module_get(THIS_MODULE);
        fence->published = true;
    }
}

static const struct dma_fence_ops slate_xtx_fence_ops = {
    .get_driver_name = slate_xtx_fence_driver_name,
    .get_timeline_name = slate_xtx_fence_timeline_name,
    .release = slate_xtx_fence_release,
};

int slate_xtx_bridge_fence_reserve_create(u64 count)
{
    if (slate_xtx_fence_pool)
        return 0;

    slate_xtx_fence_pool = mempool_create_kmalloc_pool(count, sizeof(struct slate_xtx_fence));
    return slate_xtx_fence_pool ? 0 : -ENOMEM;
}

/* Fences released before this point are freed first; later ones use kfree. */
void slate_xtx_bridge_fence_reserve_destroy(void)
{
    mempool_t *pool = slate_xtx_fence_pool;

    WRITE_ONCE(slate_xtx_fence_pool, NULL);
    rcu_barrier();
    mempool_destroy(pool);
}

u64 slate_xtx_bridge_fence_reserve_available(void)
{
    mempool_t *pool = READ_ONCE(slate_xtx_fence_pool);

    return pool ? (u64)READ_ONCE(pool->curr_nr) : 0;
}

u64 slate_xtx_bridge_fence_context_alloc(void)
{
    return dma_fence_context_alloc(1);
}

int slate_xtx_bridge_fence_create(u64 owner, u64 context, u64 seqno, u64 *handle)
{
    mempool_t *pool = READ_ONCE(slate_xtx_fence_pool);
    struct slate_xtx_fence *fence = NULL;
    bool pooled = false;

    /* First without reclaim, from the slab or the pool's reserved fences; only when
     * both are empty may the allocation wait for reclaim. */
    if (pool) {
        fence = mempool_alloc(pool, GFP_NOWAIT | __GFP_NOWARN);
        pooled = fence != NULL;
    }

    if (!fence)
        fence = kmalloc(sizeof(*fence), GFP_KERNEL);

    if (!fence)
        return -ENOMEM;

    memset(fence, 0, sizeof(*fence));
    fence->owner = owner;
    fence->pooled = pooled;
    spin_lock_init(&fence->lock);
    dma_fence_init(&fence->base, &slate_xtx_fence_ops, &fence->lock, context, seqno);
    *handle = (u64)(uintptr_t)fence;
    return 0;
}

/*
 * True when handle is the kernel's pre-signaled global stub fence (no GPU producer),
 * e.g. from an already-satisfied syncobj or CPU-written GEM_VA timeline signal.
 */
u32 slate_xtx_bridge_fence_is_stub(u64 handle)
{
    struct dma_fence *f = (struct dma_fence *)(uintptr_t)handle;
    struct dma_fence *stub;
    bool is_stub;

    if (!f)
        return 0;
    stub = dma_fence_get_stub();
    is_stub = (f == stub) || (f->ops == stub->ops);
    dma_fence_put(stub);
    return is_stub ? 1 : 0;
}

/*
 * Recognises a single fence, single-context dma_fence_chain, or single-context
 * dma_fence_array created by this Slate device (ignoring pre-signaled stub entries)
 * so same-queue Vulkan timeline/binary syncobjs and shared-BO reservations can pipeline
 * without an IRQ bubble or redundant L2 cache wipe, and cross-entity same-ring syncobjs
 * can pipeline in hardware. Returns 1 and fills (*context, *seqno) on a match.
 */
u32 slate_xtx_bridge_fence_own(u64 handle, u64 owner, u64 *context, u64 *seqno)
{
    struct dma_fence *f = (struct dma_fence *)(uintptr_t)handle;
    struct dma_fence *stub;
    const struct dma_fence_ops *stub_ops;

    if (!f || !owner)
        return 0;

    if (f->ops == &slate_xtx_fence_ops) {
        struct slate_xtx_fence *sf = container_of(f, struct slate_xtx_fence, base);

        if (sf->owner != owner)
            return 0;
        *context = f->context;
        *seqno = f->seqno;
        return 1;
    }

    stub = dma_fence_get_stub();
    stub_ops = stub->ops;
    dma_fence_put(stub);

    if (dma_fence_is_chain(f)) {
        struct dma_fence *iter;
        u64 ctx = 0, max_seq = 0;
        bool seen = false;

        dma_fence_chain_for_each(iter, f) {
            struct dma_fence *c = dma_fence_chain_contained(iter);
            struct slate_xtx_fence *sf;

            if (!c || c->ops == stub_ops)
                continue;
            if (c->ops != &slate_xtx_fence_ops) {
                dma_fence_put(iter);
                return 0;
            }
            sf = container_of(c, struct slate_xtx_fence, base);
            if (sf->owner != owner || (seen && c->context != ctx)) {
                dma_fence_put(iter);
                return 0;
            }
            if (!seen || c->seqno > max_seq)
                max_seq = c->seqno;
            ctx = c->context;
            seen = true;
        }
        if (seen) {
            *context = ctx;
            *seqno = max_seq;
            return 1;
        }
        return 0;
    }

    if (dma_fence_is_array(f)) {
        struct dma_fence_array *array = to_dma_fence_array(f);
        u64 ctx = 0, max_seq = 0;
        bool seen = false;
        unsigned int i;

        for (i = 0; i < array->num_fences; i++) {
            struct dma_fence *c = array->fences[i];
            struct slate_xtx_fence *sf;

            if (!c || c->ops == stub_ops)
                continue;
            if (c->ops != &slate_xtx_fence_ops)
                return 0;
            sf = container_of(c, struct slate_xtx_fence, base);
            if (sf->owner != owner || (seen && c->context != ctx))
                return 0;
            if (!seen || c->seqno > max_seq)
                max_seq = c->seqno;
            ctx = c->context;
            seen = true;
        }
        if (seen) {
            *context = ctx;
            *seqno = max_seq;
            return 1;
        }
    }

    return 0;
}

/*
 * Signals once under the fence lock. Setting an error on a signalled fence warns,
 * so the signalled bit is tested under the same lock that signalling takes.
 */
void slate_xtx_bridge_fence_signal(u64 handle, s32 error)
{
    struct slate_xtx_fence *fence = (struct slate_xtx_fence *)(uintptr_t)handle;
    unsigned long flags;

    spin_lock_irqsave(&fence->lock, flags);
    if (!test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->base.flags)) {
        if (error)
            dma_fence_set_error(&fence->base, error);
        dma_fence_signal_locked(&fence->base);
    }
    spin_unlock_irqrestore(&fence->lock, flags);
}

/* amdgpu_fence_driver_set_error for one fence: only an unsignalled fence takes it. */
void slate_xtx_bridge_fence_set_error(u64 handle, s32 error)
{
    struct slate_xtx_fence *fence = (struct slate_xtx_fence *)(uintptr_t)handle;
    unsigned long flags;

    spin_lock_irqsave(&fence->lock, flags);
    if (!test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->base.flags))
        dma_fence_set_error(&fence->base, error);
    spin_unlock_irqrestore(&fence->lock, flags);
}

u32 slate_xtx_bridge_fence_signaled(u64 handle)
{
    struct slate_xtx_fence *fence = (struct slate_xtx_fence *)(uintptr_t)handle;

    return dma_fence_is_signaled(&fence->base);
}

void slate_xtx_bridge_fence_put(u64 handle)
{
    struct slate_xtx_fence *fence = (struct slate_xtx_fence *)(uintptr_t)handle;

    dma_fence_put(&fence->base);
}

static void slate_xtx_bo_free(struct drm_gem_object *object)
{
    struct slate_xtx_bo *bo = container_of(object, struct slate_xtx_bo, base);

    drm_gem_object_release(object);
    kfree(bo);
}

static const struct drm_gem_object_funcs slate_xtx_bo_funcs = {
    .free = slate_xtx_bo_free,
};

int slate_xtx_bridge_bo_create(u64 drm, u64 size, u64 *handle)
{
    struct drm_device *device = (struct drm_device *)(uintptr_t)drm;
    struct slate_xtx_bo *bo;

    if (!size || !PAGE_ALIGNED(size))
        return -EINVAL;

    bo = kzalloc(sizeof(*bo), GFP_KERNEL);
    if (!bo)
        return -ENOMEM;

    /* Private init: no shmem backing; the Rust memory manager places the pages. */
    bo->base.funcs = &slate_xtx_bo_funcs;
    drm_gem_private_object_init(device, &bo->base, size);
    *handle = (u64)(uintptr_t)bo;
    return 0;
}

void slate_xtx_bridge_bo_put(u64 handle)
{
    struct slate_xtx_bo *bo = (struct slate_xtx_bo *)(uintptr_t)handle;

    drm_gem_object_put(&bo->base);
}
