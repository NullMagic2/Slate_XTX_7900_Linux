// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.async_bridge
 * Purpose: MSI vectors, IRQ handlers, work items, delayed work and timers that call
 * back into Rust.
 * Created: 2026-12-09
 * Architecture: kernel/objects.rs creates these for the IrqVectors, IrqHandler,
 * WorkItem, DelayedWork and Timer owners and passes a token; the kernel callback hands the token
 * to slate_xtx_rust_irq or slate_xtx_rust_deferred. Each destroy call waits for a running
 * callback before it returns the token, so Rust can free the token safely.
 */

#include <linux/hrtimer.h>
#include <linux/interrupt.h>
#include <linux/ktime.h>
#include <linux/pci.h>
#include <linux/slab.h>
#include <linux/workqueue.h>

#include "bridge.h"
#include "compat.h"

/* Module workqueue: unbound, and independent of system_wq, which 7.x is retiring. */
static struct workqueue_struct *slate_xtx_workqueue;

struct slate_xtx_irq_vectors {
    struct pci_dev *pdev;
    unsigned int count;
};

struct slate_xtx_irq {
    struct pci_dev *pdev;
    int irq;
    u64 token;
};

struct slate_xtx_work {
    struct work_struct work;
    u64 token;
};

struct slate_xtx_delayed_work {
    struct delayed_work work;
    u64 token;
};

struct slate_xtx_timer {
    struct hrtimer timer;
    u64 token;
};

int slate_xtx_async_init(void)
{
    slate_xtx_workqueue = alloc_workqueue(SLATE_XTX_MODULE_NAME, WQ_UNBOUND, 0);

    return slate_xtx_workqueue ? 0 : -ENOMEM;
}

void slate_xtx_async_exit(void)
{
    /* Every WorkItem owner has dropped by now; destroying also drains the queue. */
    if (slate_xtx_workqueue)
        destroy_workqueue(slate_xtx_workqueue);
    slate_xtx_workqueue = NULL;
}

int slate_xtx_bridge_irq_vectors_alloc(u64 pdev, u32 minimum, u32 maximum, u64 *handle, u32 *count)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct slate_xtx_irq_vectors *vectors;
    int granted;

    vectors = kzalloc(sizeof(*vectors), GFP_KERNEL);
    if (!vectors)
        return -ENOMEM;

    granted = pci_alloc_irq_vectors(device, minimum, maximum, PCI_IRQ_MSI | PCI_IRQ_MSIX);
    if (granted < 0) {
        kfree(vectors);
        return granted;
    }

    vectors->pdev = device;
    vectors->count = granted;
    *handle = (u64)(uintptr_t)vectors;
    *count = granted;
    return 0;
}

void slate_xtx_bridge_irq_vectors_free(u64 handle)
{
    struct slate_xtx_irq_vectors *vectors = (struct slate_xtx_irq_vectors *)(uintptr_t)handle;

    pci_free_irq_vectors(vectors->pdev);
    kfree(vectors);
}

/*
 * The interrupt thread: the handler takes the device mutex, so it runs in process
 * context, woken straight from the interrupt on the CPU that took it.
 */
static irqreturn_t slate_xtx_irq_thread(int irq, void *data)
{
    struct slate_xtx_irq *handler = data;

    /* The MSI vector is this device's alone, so every interrupt on it is ours. */
    slate_xtx_rust_irq(handler->token);
    return IRQ_HANDLED;
}

int slate_xtx_bridge_irq_request(u64 vectors, u32 index, u64 token, u64 *handle)
{
    struct slate_xtx_irq_vectors *owner = (struct slate_xtx_irq_vectors *)(uintptr_t)vectors;
    struct slate_xtx_irq *handler;
    int irq;
    int error;

    if (index >= owner->count)
        return -EINVAL;

    irq = pci_irq_vector(owner->pdev, index);
    if (irq < 0)
        return irq;

    handler = kzalloc(sizeof(*handler), GFP_KERNEL);
    if (!handler)
        return -ENOMEM;

    handler->pdev = owner->pdev;
    handler->irq = irq;
    handler->token = token;

    error = request_threaded_irq(irq, NULL, slate_xtx_irq_thread, IRQF_ONESHOT, SLATE_XTX_MODULE_NAME, handler);
    if (error) {
        kfree(handler);
        return error;
    }

    *handle = (u64)(uintptr_t)handler;
    return 0;
}

/* free_irq waits for the running thread, so the token is unused once this returns. */
u64 slate_xtx_bridge_irq_free(u64 handle)
{
    struct slate_xtx_irq *handler = (struct slate_xtx_irq *)(uintptr_t)handle;
    u64 token = handler->token;

    free_irq(handler->irq, handler);
    kfree(handler);
    return token;
}

static void slate_xtx_work_run(struct work_struct *work)
{
    struct slate_xtx_work *item = container_of(work, struct slate_xtx_work, work);

    slate_xtx_rust_deferred(item->token);
}

int slate_xtx_bridge_work_create(u64 token, u64 *handle)
{
    struct slate_xtx_work *item = kzalloc(sizeof(*item), GFP_KERNEL);

    if (!item)
        return -ENOMEM;

    INIT_WORK(&item->work, slate_xtx_work_run);
    item->token = token;
    *handle = (u64)(uintptr_t)item;
    return 0;
}

u32 slate_xtx_bridge_work_queue(u64 handle)
{
    struct slate_xtx_work *item = (struct slate_xtx_work *)(uintptr_t)handle;

    return queue_work(slate_xtx_workqueue, &item->work);
}

/* Disables and cancels synchronously before freeing (tracker TD04). */
u64 slate_xtx_bridge_work_destroy(u64 handle)
{
    struct slate_xtx_work *item = (struct slate_xtx_work *)(uintptr_t)handle;
    u64 token = item->token;

    slate_xtx_disable_work_sync(&item->work);
    kfree(item);
    return token;
}

static void slate_xtx_delayed_work_run(struct work_struct *work)
{
    struct slate_xtx_delayed_work *item = container_of(to_delayed_work(work), struct slate_xtx_delayed_work, work);

    slate_xtx_rust_deferred(item->token);
}

int slate_xtx_bridge_delayed_work_create(u64 token, u64 *handle)
{
    struct slate_xtx_delayed_work *item = kzalloc(sizeof(*item), GFP_KERNEL);

    if (!item)
        return -ENOMEM;

    INIT_DELAYED_WORK(&item->work, slate_xtx_delayed_work_run);
    item->token = token;
    *handle = (u64)(uintptr_t)item;
    return 0;
}

/* mod_delayed_work: queues the work, or moves a pending one, to run after delay_ms. */
void slate_xtx_bridge_delayed_work_arm(u64 handle, u64 delay_ms)
{
    struct slate_xtx_delayed_work *item = (struct slate_xtx_delayed_work *)(uintptr_t)handle;
    unsigned long delay = msecs_to_jiffies(min_t(u64, delay_ms, UINT_MAX));

    mod_delayed_work(slate_xtx_workqueue, &item->work, delay);
}

/* cancel_delayed_work: may run from any context and does not wait for a running one. */
u32 slate_xtx_bridge_delayed_work_cancel(u64 handle)
{
    struct slate_xtx_delayed_work *item = (struct slate_xtx_delayed_work *)(uintptr_t)handle;

    return cancel_delayed_work(&item->work);
}

/* Disables and cancels synchronously, timer included, before freeing (tracker TD04). */
u64 slate_xtx_bridge_delayed_work_destroy(u64 handle)
{
    struct slate_xtx_delayed_work *item = (struct slate_xtx_delayed_work *)(uintptr_t)handle;
    u64 token = item->token;

    slate_xtx_disable_delayed_work_sync(&item->work);
    kfree(item);
    return token;
}

static enum hrtimer_restart slate_xtx_timer_fire(struct hrtimer *timer)
{
    struct slate_xtx_timer *owner = container_of(timer, struct slate_xtx_timer, timer);

    slate_xtx_rust_deferred(owner->token);
    return HRTIMER_NORESTART;
}

/* Soft mode runs the callback in softirq context rather than hard IRQ context. */
int slate_xtx_bridge_timer_create(u64 token, u64 *handle)
{
    struct slate_xtx_timer *owner = kzalloc(sizeof(*owner), GFP_KERNEL);

    if (!owner)
        return -ENOMEM;

    slate_xtx_hrtimer_setup(&owner->timer, slate_xtx_timer_fire, CLOCK_MONOTONIC, HRTIMER_MODE_REL_SOFT);
    owner->token = token;
    *handle = (u64)(uintptr_t)owner;
    return 0;
}

void slate_xtx_bridge_timer_arm(u64 handle, u64 delay_ns)
{
    struct slate_xtx_timer *owner = (struct slate_xtx_timer *)(uintptr_t)handle;
    u64 bounded = min_t(u64, delay_ns, KTIME_MAX);

    hrtimer_start(&owner->timer, ns_to_ktime(bounded), HRTIMER_MODE_REL_SOFT);
}

u32 slate_xtx_bridge_timer_cancel(u64 handle)
{
    struct slate_xtx_timer *owner = (struct slate_xtx_timer *)(uintptr_t)handle;

    return hrtimer_cancel(&owner->timer);
}

/* hrtimer_cancel waits for a running callback, so the token is unused after it. */
u64 slate_xtx_bridge_timer_destroy(u64 handle)
{
    struct slate_xtx_timer *owner = (struct slate_xtx_timer *)(uintptr_t)handle;
    u64 token = owner->token;

    hrtimer_cancel(&owner->timer);
    kfree(owner);
    return token;
}
