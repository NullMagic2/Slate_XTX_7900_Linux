// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.sync_bridge
 * Purpose: device locks, sync objects, fence references, waits, wakeup callbacks and
 * fence exports (syncobj handles and fds, sync_file fds) for command submission.
 * Created: 2026-12-09
 * Ported from: amdgpu_cs.c syncobj handling and fence_to_handle, Linux 7.4-rc6.
 * Architecture: kernel/submit.rs calls these for slate_xtx::submit; every fence handed
 * back carries one reference that Rust owns and puts through slate_xtx_bridge_fence_ref_put.
 */

#include <linux/capability.h>
#include <linux/dma-fence.h>
#include <linux/dma-fence-chain.h>
#include <linux/fcntl.h>
#include <linux/file.h>
#include <linux/jiffies.h>
#include <linux/mutex.h>
#include <linux/sched.h>
#include <linux/sched/mm.h>
#include <linux/slab.h>
#include <linux/sync_file.h>

#include <drm/drm_auth.h>
#include <drm/drm_file.h>
#include <drm/drm_syncobj.h>

#include "bridge.h"

/* One device lock per device slot; mirrors MAX_DEVICES in kernel/freestanding.rs. */
#define SLATE_XTX_DEVICE_LOCKS 4

static struct mutex slate_xtx_device_locks[SLATE_XTX_DEVICE_LOCKS] = {
    __MUTEX_INITIALIZER(slate_xtx_device_locks[0]),
    __MUTEX_INITIALIZER(slate_xtx_device_locks[1]),
    __MUTEX_INITIALIZER(slate_xtx_device_locks[2]),
    __MUTEX_INITIALIZER(slate_xtx_device_locks[3]),
};

/*
 * Holders of a device lock never enter direct reclaim (as amdgpu's dqm_lock): reclaim
 * can invalidate a KFD SVM range, whose notifier takes this lock to stop the queues.
 * One holder at a time, so one saved flag word per lock.
 */
static unsigned int slate_xtx_device_noreclaim[SLATE_XTX_DEVICE_LOCKS];

/* A callback on a fence that wakes the device's scheduler when the fence signals. */
struct slate_xtx_watch {
    struct dma_fence_cb cb;
    struct dma_fence *fence;
    u64 token;
};

int slate_xtx_bridge_device_lock(u32 index)
{
    if (index >= SLATE_XTX_DEVICE_LOCKS)
        return -EINVAL;

    mutex_lock(&slate_xtx_device_locks[index]);
    slate_xtx_device_noreclaim[index] = memalloc_noreclaim_save();
    return 0;
}

/* For deferred work that must not wait on a thread that may be waiting on it. */
int slate_xtx_bridge_device_trylock(u32 index)
{
    if (index >= SLATE_XTX_DEVICE_LOCKS)
        return -EINVAL;

    if (!mutex_trylock(&slate_xtx_device_locks[index]))
        return -EBUSY;
    slate_xtx_device_noreclaim[index] = memalloc_noreclaim_save();
    return 0;
}

void slate_xtx_bridge_device_unlock(u32 index)
{
    if (index < SLATE_XTX_DEVICE_LOCKS) {
        memalloc_noreclaim_restore(slate_xtx_device_noreclaim[index]);
        mutex_unlock(&slate_xtx_device_locks[index]);
    }
}

static struct drm_file *slate_xtx_file(u64 drm_file)
{
    return (struct drm_file *)(uintptr_t)drm_file;
}

static struct dma_fence *slate_xtx_fence(u64 fence)
{
    return (struct dma_fence *)(uintptr_t)fence;
}

int slate_xtx_bridge_syncobj_fence(u64 drm_file, u32 handle, u64 point, u32 flags, u64 *fence)
{
    struct dma_fence *found = NULL;
    int error = drm_syncobj_find_fence(slate_xtx_file(drm_file), handle, point, flags, &found);

    if (error)
        return error;

    *fence = (u64)(uintptr_t)(found ? found : dma_fence_get_stub());
    return 0;
}

int slate_xtx_bridge_syncobj_replace(u64 drm_file, u32 handle, u64 fence)
{
    struct drm_syncobj *syncobj = drm_syncobj_find(slate_xtx_file(drm_file), handle);

    if (!syncobj)
        return -EINVAL;

    drm_syncobj_replace_fence(syncobj, slate_xtx_fence(fence));
    drm_syncobj_put(syncobj);
    return 0;
}

int slate_xtx_bridge_syncobj_add_point(u64 drm_file, u32 handle, u64 point, u64 fence)
{
    struct drm_syncobj *syncobj = drm_syncobj_find(slate_xtx_file(drm_file), handle);
    struct dma_fence_chain *chain;

    if (!syncobj)
        return -EINVAL;

    chain = dma_fence_chain_alloc();
    if (!chain) {
        drm_syncobj_put(syncobj);
        return -ENOMEM;
    }

    /* add_point takes its own fence reference and owns the chain. */
    drm_syncobj_add_point(syncobj, chain, slate_xtx_fence(fence), point);
    drm_syncobj_put(syncobj);
    return 0;
}

u64 slate_xtx_bridge_fence_get(u64 fence)
{
    return (u64)(uintptr_t)dma_fence_get(slate_xtx_fence(fence));
}

u64 slate_xtx_bridge_fence_stub(void)
{
    return (u64)(uintptr_t)dma_fence_get_stub();
}

void slate_xtx_bridge_fence_ref_put(u64 fence)
{
    dma_fence_put(slate_xtx_fence(fence));
}

u32 slate_xtx_bridge_fence_is_signaled(u64 fence)
{
    return dma_fence_is_signaled(slate_xtx_fence(fence));
}

s32 slate_xtx_bridge_fence_error(u64 fence)
{
    int status = dma_fence_get_status(slate_xtx_fence(fence));

    return status < 0 ? status : 0;
}

/* Returns 1 when signalled, 0 on timeout, or a negative errno such as -ERESTARTSYS. */
int slate_xtx_bridge_fence_wait(u64 fence, u64 timeout_ns, u32 interruptible)
{
    long timeout;
    long result;

    if (timeout_ns == U64_MAX) {
        timeout = MAX_SCHEDULE_TIMEOUT;
    } else {
        timeout = (long)min_t(u64, nsecs_to_jiffies(timeout_ns), MAX_SCHEDULE_TIMEOUT - 1);
        if (timeout_ns && !timeout)
            timeout = 1;
    }

    result = dma_fence_wait_timeout(slate_xtx_fence(fence), interruptible != 0, timeout);
    if (result < 0)
        return (int)result;

    return result > 0 ? 1 : 0;
}

static void slate_xtx_watch_signaled(struct dma_fence *fence, struct dma_fence_cb *cb)
{
    struct slate_xtx_watch *watch = container_of(cb, struct slate_xtx_watch, cb);

    slate_xtx_rust_fence_wakeup(watch->token);
}

/* *watch stays zero when the fence already signalled, so nothing needs freeing. */
int slate_xtx_bridge_fence_watch(u64 fence, u64 token, u64 *watch)
{
    struct slate_xtx_watch *entry = kzalloc(sizeof(*entry), GFP_KERNEL);
    int error;

    *watch = 0;
    if (!entry)
        return -ENOMEM;

    entry->fence = dma_fence_get(slate_xtx_fence(fence));
    entry->token = token;

    error = dma_fence_add_callback(entry->fence, &entry->cb, slate_xtx_watch_signaled);
    if (error) {
        dma_fence_put(entry->fence);
        kfree(entry);
        return error == -ENOENT ? 0 : error;
    }

    *watch = (u64)(uintptr_t)entry;
    return 0;
}

/*
 * Removing the callback takes the fence lock that signalling holds while callbacks
 * run, so once this returns the callback is not running and never will.
 */
void slate_xtx_bridge_fence_unwatch(u64 watch)
{
    struct slate_xtx_watch *entry = (struct slate_xtx_watch *)(uintptr_t)watch;

    dma_fence_remove_callback(entry->fence, &entry->cb);
    dma_fence_put(entry->fence);
    kfree(entry);
}

int slate_xtx_bridge_syncobj_create_handle(u64 drm_file, u64 fence, u32 *handle)
{
    struct drm_syncobj *syncobj;
    int error = drm_syncobj_create(&syncobj, 0, slate_xtx_fence(fence));

    if (error)
        return error;

    error = drm_syncobj_get_handle(slate_xtx_file(drm_file), syncobj, handle);
    drm_syncobj_put(syncobj);
    return error;
}

int slate_xtx_bridge_syncobj_create_fd(u64 fence, u32 *fd)
{
    struct drm_syncobj *syncobj;
    int error = drm_syncobj_create(&syncobj, 0, slate_xtx_fence(fence));

    if (error)
        return error;

    error = drm_syncobj_get_fd(syncobj, (int *)fd);
    drm_syncobj_put(syncobj);
    return error;
}

int slate_xtx_bridge_sync_file_fd(u64 fence, u32 *fd)
{
    struct sync_file *sync_file;
    int unused = get_unused_fd_flags(O_CLOEXEC);

    if (unused < 0)
        return unused;

    sync_file = sync_file_create(slate_xtx_fence(fence));
    if (!sync_file) {
        put_unused_fd(unused);
        return -ENOMEM;
    }

    fd_install(unused, sync_file->file);
    *fd = (u32)unused;
    return 0;
}

/* amdgpu_ctx_priority_permit: CAP_SYS_NICE or the DRM master may raise priority. */
u32 slate_xtx_bridge_may_raise_priority(u64 drm_file)
{
    return capable(CAP_SYS_NICE) || drm_is_current_master(slate_xtx_file(drm_file));
}
