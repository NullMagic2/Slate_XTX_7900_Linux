// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.userq_bridge
 * Purpose: fence identity and unwrapping for the user-queue WAIT ioctl, and the
 * per-device user-queue hang and resume work.
 * Created: 2026-12-09
 * Ported from: amdgpu_userq_fence.c amdgpu_userq_wait_ioctl (to_amdgpu_userq_fence and
 * dma_fence_unwrap_for_each), Linux 7.4-rc6.
 * Architecture: kernel/userq.rs asks which timeline a fence from a syncobj belongs to,
 * so Rust can tell its own user-queue fences apart; every fence returned carries one
 * reference that Rust puts through slate_xtx_bridge_fence_ref_put.
 */

#include <linux/dma-fence.h>
#include <linux/jiffies.h>
#include <linux/workqueue.h>

#include "bridge.h"
#include "compat.h"

/* compat.h brings in kernel_api.h, whose probe says whether the unwrap helper exists. */
#ifdef SLATE_XTX_HAVE_DMA_FENCE_UNWRAP
#include <linux/dma-fence-unwrap.h>
#endif

static struct dma_fence *slate_xtx_userq_fence(u64 handle)
{
    return (struct dma_fence *)(uintptr_t)handle;
}

void slate_xtx_bridge_fence_info(u64 fence, u64 *context, u64 *seqno)
{
    struct dma_fence *f = slate_xtx_userq_fence(fence);

    *context = f->context;
    *seqno = f->seqno;
}

/*
 * dma_fence_unwrap_for_each: one reference to each fence a chain or array holds, at most
 * capacity of them; returns how many there are in all. Before 5.19 (no unwrap helper) a
 * timeline point stays one fence, which the caller waits for as a foreign fence.
 */
u32 slate_xtx_bridge_fence_unwrap(u64 fence, u64 *out, u32 capacity)
{
    struct dma_fence *head = slate_xtx_userq_fence(fence);
    u32 count = 0;
#ifdef SLATE_XTX_HAVE_DMA_FENCE_UNWRAP
    struct dma_fence_unwrap cursor;
    struct dma_fence *leaf;

    dma_fence_unwrap_for_each(leaf, &cursor, head) {
        if (count < capacity)
            out[count] = (u64)(uintptr_t)dma_fence_get(leaf);
        count++;
    }
#else
    if (capacity > 0)
        out[0] = (u64)(uintptr_t)dma_fence_get(head);
    count = 1;
#endif
    return count;
}

/* Matches MAX_DEVICES in kernel/freestanding.rs. */
#define SLATE_XTX_USERQ_DEVICES 4

/*
 * One pre-built hang work (delayed) and resume work per device slot. They call Rust
 * directly, so no Rust callback is address-taken and the stack checker keeps the memory
 * paths these works reach off every indirect call.
 */
struct slate_xtx_userq_works {
    struct delayed_work hang;
    struct delayed_work resume;
    u64 cookie;
};

static void slate_xtx_userq_hang_run(struct work_struct *work)
{
    struct slate_xtx_userq_works *works = container_of(to_delayed_work(work), struct slate_xtx_userq_works, hang);

    slate_xtx_rust_userq_hang_work(works->cookie);
}

static void slate_xtx_userq_resume_run(struct work_struct *work)
{
    struct slate_xtx_userq_works *works = container_of(to_delayed_work(work), struct slate_xtx_userq_works, resume);

    slate_xtx_rust_userq_resume_work(works->cookie);
}

#define SLATE_XTX_USERQ_WORKS(n)                                                                          \
    {                                                                                                     \
        .hang = __DELAYED_WORK_INITIALIZER(slate_xtx_userq_works[n].hang, slate_xtx_userq_hang_run, 0),   \
        .resume = __DELAYED_WORK_INITIALIZER(slate_xtx_userq_works[n].resume, slate_xtx_userq_resume_run, 0), \
        .cookie = (n) + 1,                                                                                \
    }

static struct slate_xtx_userq_works slate_xtx_userq_works[SLATE_XTX_USERQ_DEVICES] = {
    SLATE_XTX_USERQ_WORKS(0),
    SLATE_XTX_USERQ_WORKS(1),
    SLATE_XTX_USERQ_WORKS(2),
    SLATE_XTX_USERQ_WORKS(3),
};

/* mod_delayed_work: the hang work runs after delay_ms, moving an earlier pending run. */
void slate_xtx_bridge_userq_hang_arm(u32 index, u64 delay_ms)
{
    if (index < SLATE_XTX_USERQ_DEVICES)
        mod_delayed_work(system_unbound_wq, &slate_xtx_userq_works[index].hang,
                         msecs_to_jiffies(min_t(u64, delay_ms, UINT_MAX)));
}

/* The evict-and-restore work runs after delay_ms (mod_delayed_work, an earlier wins only
 * when asked for again). */
void slate_xtx_bridge_userq_resume_arm(u32 index, u64 delay_ms)
{
    if (index < SLATE_XTX_USERQ_DEVICES)
        mod_delayed_work(system_unbound_wq, &slate_xtx_userq_works[index].resume,
                         msecs_to_jiffies(min_t(u64, delay_ms, UINT_MAX)));
}

/* amdgpu_userq_ensure_ev_fence's flush_delayed_work; called with no driver lock held. */
void slate_xtx_bridge_userq_resume_flush(u32 index)
{
    if (index < SLATE_XTX_USERQ_DEVICES)
        flush_delayed_work(&slate_xtx_userq_works[index].resume);
}

/* Remove: both works are cancelled and waited for (TD04); attach queues them again. */
void slate_xtx_bridge_userq_works_cancel(u32 index)
{
    if (index < SLATE_XTX_USERQ_DEVICES) {
        cancel_delayed_work_sync(&slate_xtx_userq_works[index].hang);
        cancel_delayed_work_sync(&slate_xtx_userq_works[index].resume);
    }
}
