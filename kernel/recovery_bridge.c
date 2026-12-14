// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.recovery_bridge
 * Purpose: CPU mapping revocation, wedged uevent, lockup_timeout
 * parameter and reserve-backed devcoredump handoff for the Rust recovery state machine.
 * Created: 2026-12-09
 * Ported from: amdgpu_device.c (unmap), amdgpu_dev_coredump.c
 * and drm_dev_wedged_event, Linux 7.4-rc6.
 * Architecture: every function performs one kernel action Rust asks for; no policy or
 * general allocation runs on the recovery path (coredump slots are fixed per device).
 */

#include <linux/atomic.h>
#include <linux/devcoredump.h>
#include <linux/fs.h>
#include <linux/highmem.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/pid.h>
#include <linux/sched.h>
#include <linux/sched/signal.h>
#include <linux/sched/task.h>
#include <linux/string.h>
#include <linux/workqueue.h>

#include <drm/drm_device.h>

#include "bridge.h"
#include "compat.h"

/* Matches MAX_DEVICES in kernel/freestanding.rs and COREDUMP_BUDGET_PAGES in Rust. */
#define SLATE_XTX_MAX_DEVICES 4
#define SLATE_XTX_COREDUMP_MAX_PAGES 16

/*
 * Slate's own job timeout parameter, independent of amdgpu's: comma-separated ms per
 * class (gfx, compute, sdma, video); default 2,000 ms everywhere, negative = infinite.
 */
static char *slate_xtx_lockup_timeout = "2000";
module_param_named(lockup_timeout, slate_xtx_lockup_timeout, charp, 0444);
MODULE_PARM_DESC(lockup_timeout, "Job timeout in ms (gfx,compute,sdma,video; default 2000; <0 = infinite)");

/* Serialize only the pending fault record, including timer producers. */
static DEFINE_SPINLOCK(slate_pending_lock);

u64 slate_xtx_bridge_pending_lock(void)
{
    unsigned long flags;

    spin_lock_irqsave(&slate_pending_lock, flags);
    return flags;
}

void slate_xtx_bridge_pending_unlock(u64 flags)
{
    spin_unlock_irqrestore(&slate_pending_lock, (unsigned long)flags);
}

u64 slate_xtx_bridge_param_lockup_timeout(u8 *buffer, u64 capacity)
{
    const char *spec = slate_xtx_lockup_timeout ? slate_xtx_lockup_timeout : "";
    size_t length = strlen(spec);

    if (!buffer || !capacity)
        return 0;

    if (length > capacity)
        length = capacity;

    memcpy(buffer, spec, length);
    return length;
}

/*
 * amdgpu's user_queue parameter, same values: -1 auto (default) and 0 keep user queues
 * off, 1 enables them beside kernel queues, 2 enables them without kernel queues. Slate
 * has no user queue manager until M12, so it only records what the engines would allow.
 */
static int slate_xtx_user_queue = -1;
module_param_named(user_queue, slate_xtx_user_queue, int, 0444);
MODULE_PARM_DESC(user_queue, "Enable user queues (-1 = auto (default), 0 = disable, 1 = enable, 2 = enable UQs and disable KQs)");

int slate_xtx_bridge_param_user_queue(void)
{
    return slate_xtx_user_queue;
}

/* Revokes every userspace CPU mapping of the DRM device's address space (RC15). */
void slate_xtx_bridge_drm_unmap_cpu(u64 drm_handle)
{
    struct drm_device *drm = (struct drm_device *)(uintptr_t)drm_handle;

    if (drm && drm->anon_inode && drm->anon_inode->i_mapping)
        unmap_mapping_range(drm->anon_inode->i_mapping, 0, 0, 1);
}

static void slate_timeout_comm(u64 pid, char (*comm)[TASK_COMM_LEN])
{
    struct task_struct *task = NULL;
    struct pid *task_pid = NULL;

    if (pid) {
        task_pid = find_get_pid((pid_t)pid);
        task = task_pid ? get_pid_task(task_pid, PIDTYPE_TGID) : NULL;
        if (task) {
            get_task_comm(*comm, task);
            put_task_struct(task);
        }
        put_pid(task_pid);
    }
}

/* Record the context owner before attempting recovery. An open context can
 * outlive the submitting process, and does not itself establish fault. */
void slate_xtx_bridge_log_timeout_owner(u64 pid)
{
    char comm[TASK_COMM_LEN] = "";

    slate_timeout_comm(pid, &comm);
    if (!comm[0])
        strscpy(comm, "unknown", sizeof(comm));
    pr_warn("slate_xtx_7900: GPU timeout context owner pid=%llu comm=%*pE\n",
            pid, (int)strnlen(comm, sizeof(comm)), comm);
}

/* Sends the DRM wedged uevent, or a WEDGED change uevent on kernels before 6.14 (RC13). */
int slate_xtx_bridge_drm_wedged(u64 drm_handle, u32 needs_rebind, u64 pid)
{
    struct drm_device *drm = (struct drm_device *)(uintptr_t)drm_handle;

    char comm[TASK_COMM_LEN] = "";

    if (!drm)
        return -ENODEV;

    slate_timeout_comm(pid, &comm);
    return slate_xtx_send_wedged(drm, needs_rebind != 0, pid, comm);
}

static bool slate_is_protected_desktop_comm(const char *comm)
{
    static const char *const protected_comms[] = {
        "gnome-shell",
        "Xorg",
        "Xwayland",
        "kwin_wayland",
        "kwin_x11",
        "sway",
        "Hyprland",
        "mutter",
        "weston",
        "systemd",
        "dbus-daemon",
        "gdm",
        "gdm-wayland-ses",
        "gdm3",
    };
    size_t i;

    for (i = 0; i < ARRAY_SIZE(protected_comms); i++) {
        if (!strcmp(comm, protected_comms[i]))
            return true;
    }
    return false;
}

/* Last-resort containment: terminate a misbehaving non-desktop user process
 * so its GPU queues and VRAM are released before it can wedge the desktop. */
int slate_xtx_bridge_kill_process(u64 pid)
{
    struct pid *task_pid;
    struct task_struct *task;
    char comm[TASK_COMM_LEN] = "";
    int rc = -ESRCH;

    if (pid <= 1)
        return -EPERM;

    task_pid = find_get_pid((pid_t)pid);
    if (!task_pid)
        return -ESRCH;

    task = get_pid_task(task_pid, PIDTYPE_TGID);
    put_pid(task_pid);
    if (!task)
        return -ESRCH;

    get_task_comm(comm, task);
    if ((task->flags & (PF_KTHREAD | PF_EXITING)) || slate_is_protected_desktop_comm(comm)) {
        pr_warn("slate_xtx_7900: refusing last-resort kill of protected process pid=%llu comm=%*pE\n",
                pid, (int)strnlen(comm, sizeof(comm)), comm);
        put_task_struct(task);
        return -EPERM;
    }

    rc = send_sig_info(SIGKILL, SEND_SIG_PRIV, task);
    if (!rc)
        pr_warn("slate_xtx_7900: last-resort SIGKILL sent to misbehaving GPU process pid=%llu comm=%*pE\n",
                pid, (int)strnlen(comm, sizeof(comm)), comm);
    put_task_struct(task);
    return rc;
}

/* Fixed per-device devcoredump slot backed by RS01 reserve pages (zero kmalloc, RC17). */
struct slate_xtx_coredump_slot {
    atomic_t active;
    u64 cookie;
    u64 page_count;
    u64 bytes;
    struct page *pages[SLATE_XTX_COREDUMP_MAX_PAGES];
};

static struct slate_xtx_coredump_slot slate_xtx_coredumps[SLATE_XTX_MAX_DEVICES];

int slate_xtx_bridge_coredump_write_page(u64 page_handle, u64 offset, const u8 *source, u64 length)
{
    struct page *page = (struct page *)(uintptr_t)page_handle;
    u8 *mapped;

    if (!page || !source || offset > PAGE_SIZE || length > PAGE_SIZE - offset)
        return -EINVAL;

    mapped = kmap_local_page(page);
    memcpy(mapped + offset, source, length);
    kunmap_local(mapped);
    return 0;
}

static ssize_t slate_xtx_coredump_read(char *buffer, loff_t offset, size_t count, void *data, size_t datalen)
{
    struct slate_xtx_coredump_slot *slot = data;
    size_t done = 0;

    if (!slot || offset < 0 || (u64)offset >= slot->bytes)
        return 0;

    if ((u64)offset + count > slot->bytes)
        count = (size_t)(slot->bytes - (u64)offset);

    while (done < count) {
        u64 pos = (u64)offset + done;
        u64 page_idx = pos >> PAGE_SHIFT;
        size_t page_off = pos & (PAGE_SIZE - 1);
        size_t chunk = min_t(size_t, count - done, PAGE_SIZE - page_off);
        u8 *mapped;

        if (page_idx >= slot->page_count)
            break;

        mapped = kmap_local_page(slot->pages[page_idx]);
        memcpy(buffer + done, mapped + page_off, chunk);
        kunmap_local(mapped);
        done += chunk;
    }

    return (ssize_t)done;
}

static void slate_xtx_coredump_free(void *data)
{
    struct slate_xtx_coredump_slot *slot = data;
    u64 cookie;
    u64 i;

    if (!slot)
        return;

    cookie = slot->cookie;
    for (i = 0; i < slot->page_count; i++) {
        if (slot->pages[i]) {
            __free_page(slot->pages[i]);
            slot->pages[i] = NULL;
        }
    }
    slot->page_count = 0;
    slot->bytes = 0;
    atomic_set(&slot->active, 0);
    slate_xtx_rust_coredump_freed(cookie);
}

/* Hands reserve-backed snapshot pages to devcoredump using GFP_NOWAIT (RC02, RC17). */
int slate_xtx_bridge_coredump_submit(u64 pdev, u64 cookie, const u64 *pages, u64 page_count, u64 bytes)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;
    struct slate_xtx_coredump_slot *slot;
    u64 index;
    u64 i;

    if (!device || !pages || cookie == 0 || cookie > SLATE_XTX_MAX_DEVICES)
        return -EINVAL;

    if (page_count == 0 || page_count > SLATE_XTX_COREDUMP_MAX_PAGES || bytes > page_count * PAGE_SIZE)
        return -EINVAL;

    index = cookie - 1;
    slot = &slate_xtx_coredumps[index];
    if (atomic_cmpxchg(&slot->active, 0, 1) != 0)
        return -EBUSY;

    slot->cookie = cookie;
    slot->page_count = page_count;
    slot->bytes = bytes;
    for (i = 0; i < page_count; i++)
        slot->pages[i] = (struct page *)(uintptr_t)pages[i];

    dev_coredumpm(&device->dev, THIS_MODULE, slot, (size_t)bytes, GFP_NOWAIT, slate_xtx_coredump_read,
                  slate_xtx_coredump_free);
    return 0;
}

/* One pre-allocated work item per device slot runs GPU recovery (zero alloc, RC17). */
struct slate_xtx_recovery_work {
    struct work_struct work;
    u64 cookie;
};

static void slate_xtx_recovery_work_run(struct work_struct *work)
{
    slate_xtx_rust_recovery_work(container_of(work, struct slate_xtx_recovery_work, work)->cookie);
}

#define SLATE_XTX_RECOVERY_WORK(n)                                                                       \
    {                                                                                                    \
        .work = __WORK_INITIALIZER(slate_xtx_recovery_works[n].work, slate_xtx_recovery_work_run),       \
        .cookie = (n) + 1,                                                                               \
    }

static struct slate_xtx_recovery_work slate_xtx_recovery_works[SLATE_XTX_MAX_DEVICES] = {
    SLATE_XTX_RECOVERY_WORK(0),
    SLATE_XTX_RECOVERY_WORK(1),
    SLATE_XTX_RECOVERY_WORK(2),
    SLATE_XTX_RECOVERY_WORK(3),
};

void slate_xtx_bridge_recovery_work_queue(u32 index)
{
    if (index < SLATE_XTX_MAX_DEVICES)
        queue_work(system_unbound_wq, &slate_xtx_recovery_works[index].work);
}

void slate_xtx_bridge_recovery_work_cancel(u32 index)
{
    if (index < SLATE_XTX_MAX_DEVICES)
        cancel_work_sync(&slate_xtx_recovery_works[index].work);
}
