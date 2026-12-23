// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.kfd_bridge
 * Purpose: the KFD character device, its topology sysfs tree, the KFD lock, event
 * waits, the KFD interrupt work and the kernel lookups KFD ioctls need (M15).
 * Created: 2026-12-09
 * Ported from: kfd_chardev.c (kfd_chardev_init, kfd_open, kfd_release, kfd_ioctl,
 * kfd_mmap, kfd_doorbell_mmap, kfd_mmio_mmap) and kfd_topology.c (the sysfs tree),
 * Linux 7.4-rc6.
 * Architecture: kernel/kfd.rs decides everything: which commands exist and their size,
 * what a sysfs file shows, where an mmap points. amdgpu keeps /dev/kfd for other GPUs.
 */

#include <linux/acpi.h>
#include <linux/anon_inodes.h>
#include <linux/capability.h>
#include <linux/compat.h>
#include <linux/cpufreq.h>
#include <linux/device.h>
#include <linux/dmi.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/kfifo.h>
#include <linux/ioport.h>
#include <linux/kobject.h>
#include <linux/llist.h>
#include <linux/mm.h>
#include <linux/namei.h>
#include <linux/pagemap.h>
#include <linux/sizes.h>
#include <linux/memremap.h>
#include <linux/migrate.h>
#include <linux/mmu_notifier.h>
#include <linux/refcount.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/rwsem.h>
#include <linux/pci.h>
#include <linux/pid.h>
#include <linux/pid_namespace.h>
#include <linux/poll.h>
#include <linux/ptrace.h>
#include <linux/sched/mm.h>
#include <linux/sched/task.h>
#include <linux/rculist.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/sysfs.h>
#include <linux/uaccess.h>
#include <linux/wait.h>
#include <linux/workqueue.h>

#include <drm/drm_device.h>
#include <drm/drm_file.h>
#include <drm/drm_gem.h>

#include "bridge.h"
#include "compat.h"

/*
 * kfd_name: the device and class name. amdgpu, which keeps driving the other GPUs,
 * owns "kfd" whenever it is loaded; "auto" (the default) takes "kfd" when nobody holds
 * it, so ROCm finds the device at /dev/kfd directly, and "slate_kfd" otherwise.
 */
static char *slate_kfd_name = "auto";
module_param_named(kfd_name, slate_kfd_name, charp, 0444);
MODULE_PARM_DESC(kfd_name, "KFD device and sysfs class name (auto: kfd when free, else slate_kfd)");

/* The name this load registered under. */
static const char *slate_kfd_registered_name;

/* Matches MAX_DEVICES in kernel/freestanding.rs. */
#define SLATE_KFD_DEVICES 4
/* Arguments up to this size are staged on the stack, as kfd_ioctl does with 128. */
#define SLATE_KFD_STACK_ARG 128
/* The largest argument any KFD command takes (src/uapi/kfd.rs MAX_ARG_BYTES). */
#define SLATE_KFD_MAX_ARG 4096

static DEFINE_MUTEX(slate_kfd_mutex);
static DECLARE_WAIT_QUEUE_HEAD(slate_kfd_wq);
static atomic64_t slate_kfd_generation = ATOMIC64_INIT(0);

static int slate_kfd_major = -1;
static struct class *slate_kfd_class;
static struct device *slate_kfd_device;

/* ---- topology sysfs */

struct slate_kfd_dir {
    struct kobject kobj;
    u32 node;
    u32 index;
};

struct slate_kfd_attr {
    struct attribute attr;
    u32 kind;
};

/* File kinds; mirrored in src/kfd/topology.rs TopologyFile. */
#define SLATE_KFD_FILE(var, fname, k) static struct slate_kfd_attr var = { .attr = { .name = fname, .mode = 0444 }, .kind = k }
SLATE_KFD_FILE(slate_kfd_generation_attr, "generation_id", 0);
SLATE_KFD_FILE(slate_kfd_system_attr, "system_properties", 1);
SLATE_KFD_FILE(slate_kfd_gpu_id_attr, "gpu_id", 2);
SLATE_KFD_FILE(slate_kfd_name_attr, "name", 3);
SLATE_KFD_FILE(slate_kfd_node_attr, "properties", 4);
SLATE_KFD_FILE(slate_kfd_mem_attr, "properties", 5);
SLATE_KFD_FILE(slate_kfd_cache_attr, "properties", 6);
SLATE_KFD_FILE(slate_kfd_iolink_attr, "properties", 7);

static ssize_t slate_kfd_show(struct kobject *kobj, struct attribute *attr, char *buffer)
{
    struct slate_kfd_dir *dir = container_of(kobj, struct slate_kfd_dir, kobj);
    struct slate_kfd_attr *file = container_of(attr, struct slate_kfd_attr, attr);

    return (ssize_t)slate_xtx_rust_kfd_topology_show(file->kind, dir->node, dir->index, (u8 *)buffer, PAGE_SIZE);
}

static void slate_kfd_dir_release(struct kobject *kobj)
{
    kfree(container_of(kobj, struct slate_kfd_dir, kobj));
}

static const struct sysfs_ops slate_kfd_sysfs_ops = {
    .show = slate_kfd_show,
};

/* Not const: kobject_init_and_add took a non-const kobj_type before 6.2. */
static struct kobj_type slate_kfd_ktype = {
    .release = slate_kfd_dir_release,
    .sysfs_ops = &slate_kfd_sysfs_ops,
};

/* Every directory made, newest last, so teardown removes children first. */
static struct slate_kfd_dir **slate_kfd_dirs;
static u32 slate_kfd_dir_count;
static u32 slate_kfd_dir_capacity;

static struct slate_kfd_dir *slate_kfd_mkdir(struct kobject *parent, u32 node, u32 index, const char *fmt, u32 number)
{
    struct slate_kfd_dir *dir;

    if (slate_kfd_dir_count == slate_kfd_dir_capacity)
        return NULL;

    dir = kzalloc(sizeof(*dir), GFP_KERNEL);
    if (!dir)
        return NULL;

    dir->node = node;
    dir->index = index;
    if (kobject_init_and_add(&dir->kobj, &slate_kfd_ktype, parent, fmt, number)) {
        kobject_put(&dir->kobj);
        return NULL;
    }

    slate_kfd_dirs[slate_kfd_dir_count++] = dir;
    return dir;
}

static void slate_kfd_topology_remove(void)
{
    while (slate_kfd_dir_count > 0) {
        struct slate_kfd_dir *dir = slate_kfd_dirs[--slate_kfd_dir_count];

        kobject_del(&dir->kobj);
        kobject_put(&dir->kobj);
    }

    kfree(slate_kfd_dirs);
    slate_kfd_dirs = NULL;
    slate_kfd_dir_capacity = 0;
}

/* One node: gpu_id, name, properties and the mem_banks, caches, io_links, p2p_links
 * and perf directories (kfd_build_sysfs_node_entry). */
static int slate_kfd_node_add(struct slate_kfd_dir *nodes, u32 node)
{
    struct slate_kfd_dir *dir = slate_kfd_mkdir(&nodes->kobj, node, 0, "%u", node);
    struct slate_kfd_dir *group;
    struct slate_kfd_dir *entry;
    u32 caches = slate_xtx_rust_kfd_topology_count(6, node);
    u32 index;

    if (!dir)
        return -ENOMEM;

    if (sysfs_create_file(&dir->kobj, &slate_kfd_gpu_id_attr.attr) ||
        sysfs_create_file(&dir->kobj, &slate_kfd_name_attr.attr) ||
        sysfs_create_file(&dir->kobj, &slate_kfd_node_attr.attr))
        return -ENOMEM;

    group = slate_kfd_mkdir(&dir->kobj, node, 0, "mem_banks", 0);
    entry = group ? slate_kfd_mkdir(&group->kobj, node, 0, "%u", 0) : NULL;
    if (!entry || sysfs_create_file(&entry->kobj, &slate_kfd_mem_attr.attr))
        return -ENOMEM;

    group = slate_kfd_mkdir(&dir->kobj, node, 0, "caches", 0);
    if (!group)
        return -ENOMEM;
    for (index = 0; index < caches; index++) {
        entry = slate_kfd_mkdir(&group->kobj, node, index, "%u", index);
        if (!entry || sysfs_create_file(&entry->kobj, &slate_kfd_cache_attr.attr))
            return -ENOMEM;
    }

    group = slate_kfd_mkdir(&dir->kobj, node, 0, "io_links", 0);
    entry = group ? slate_kfd_mkdir(&group->kobj, node, 0, "%u", 0) : NULL;
    if (!entry || sysfs_create_file(&entry->kobj, &slate_kfd_iolink_attr.attr))
        return -ENOMEM;

    if (!slate_kfd_mkdir(&dir->kobj, node, 0, "p2p_links", 0) || !slate_kfd_mkdir(&dir->kobj, node, 0, "perf", 0))
        return -ENOMEM;

    return 0;
}

/* Directories: topology, nodes, then per node the node, four groups, perf, one mem
 * bank, one IO link and every cache. */
#define SLATE_KFD_DIRS_PER_NODE 8

static int slate_kfd_topology_add(u32 nodes)
{
    struct slate_kfd_dir *topology;
    struct slate_kfd_dir *node_dir;
    u32 node;
    u32 capacity = 2;
    int error;

    for (node = 0; node < nodes; node++)
        capacity += SLATE_KFD_DIRS_PER_NODE + slate_xtx_rust_kfd_topology_count(6, node);

    slate_kfd_dirs = kcalloc(capacity, sizeof(*slate_kfd_dirs), GFP_KERNEL);
    if (!slate_kfd_dirs)
        return -ENOMEM;
    slate_kfd_dir_capacity = capacity;

    topology = slate_kfd_mkdir(&slate_kfd_device->kobj, 0, 0, "topology", 0);
    if (!topology || sysfs_create_file(&topology->kobj, &slate_kfd_generation_attr.attr) ||
        sysfs_create_file(&topology->kobj, &slate_kfd_system_attr.attr))
        goto fail;

    node_dir = slate_kfd_mkdir(&topology->kobj, 0, 0, "nodes", 0);
    if (!node_dir)
        goto fail;

    for (node = 0; node < nodes; node++) {
        error = slate_kfd_node_add(node_dir, node);
        if (error)
            goto fail;
    }

    return 0;

fail:
    slate_kfd_topology_remove();
    return -ENOMEM;
}

/* ---- per-process files (kfd_procfs: proc/<pid>), KF03 */

/*
 * The proc directory under the device, one directory per process (context_<n> under
 * the primary for a secondary process) with pasid, vram_<gpu>, sdma_<gpu>,
 * stats_<gpu>/{evicted_ms,cu_occupancy}, counters_<gpu>/{faults,page_in,page_out} and
 * queues/<id>/{size,type,gpuid}. Rust writes every value from lock-free statistics, so
 * a read never waits for the KFD lock and removal under it cannot deadlock.
 */
static struct kobject *slate_kfd_proc_root;

/* File kinds; mirrored in src/kfd/procfs.rs ProcFile. */
#define SLATE_KFD_PROC_FILES 8

struct slate_kfd_proc_attr {
    struct attribute attr;
    u32 kind;
    char name[24];
};

/* One directory: the process it reports on and, for a queue, the queue id. */
struct slate_kfd_proc_dir {
    struct kobject kobj;
    u64 owner;
    u32 queue_id;
};

struct slate_kfd_proc {
    struct slate_kfd_proc_dir *dir;
    struct slate_kfd_proc_dir *stats;
    struct slate_kfd_proc_dir *counters;
    struct kobject *queues;
    struct slate_kfd_proc_attr attrs[SLATE_KFD_PROC_FILES];
    bool created[SLATE_KFD_PROC_FILES];
};

static ssize_t slate_kfd_proc_show(struct kobject *kobj, struct attribute *attr, char *buffer)
{
    struct slate_kfd_proc_dir *dir = container_of(kobj, struct slate_kfd_proc_dir, kobj);
    struct slate_kfd_proc_attr *file = container_of(attr, struct slate_kfd_proc_attr, attr);

    return (ssize_t)slate_xtx_rust_kfd_proc_show(dir->owner, file->kind, dir->queue_id, (u8 *)buffer, PAGE_SIZE);
}

static void slate_kfd_proc_dir_release(struct kobject *kobj)
{
    kfree(container_of(kobj, struct slate_kfd_proc_dir, kobj));
}

static const struct sysfs_ops slate_kfd_proc_ops = {
    .show = slate_kfd_proc_show,
};

/* The queue files are the same for every queue (kinds 8, 9, 10). */
static struct slate_kfd_proc_attr slate_kfd_queue_size = { .attr = { .name = "size", .mode = 0444 }, .kind = 8 };
static struct slate_kfd_proc_attr slate_kfd_queue_type = { .attr = { .name = "type", .mode = 0444 }, .kind = 9 };
static struct slate_kfd_proc_attr slate_kfd_queue_gpuid = { .attr = { .name = "gpuid", .mode = 0444 }, .kind = 10 };
static struct attribute *slate_kfd_queue_attrs[] = {
    &slate_kfd_queue_size.attr,
    &slate_kfd_queue_type.attr,
    &slate_kfd_queue_gpuid.attr,
    NULL,
};
ATTRIBUTE_GROUPS(slate_kfd_queue);

/* Not const: kobject_init_and_add took a non-const kobj_type before 6.2. */
static struct kobj_type slate_kfd_proc_ktype = {
    .release = slate_kfd_proc_dir_release,
    .sysfs_ops = &slate_kfd_proc_ops,
};

static struct kobj_type slate_kfd_queue_ktype = {
    .release = slate_kfd_proc_dir_release,
    .sysfs_ops = &slate_kfd_proc_ops,
    .default_groups = slate_kfd_queue_groups,
};

static struct slate_kfd_proc_dir *slate_kfd_proc_mkdir(struct kobject *parent, struct kobj_type *type, u64 owner,
                                                      u32 queue_id, const char *fmt, u32 number)
{
    struct slate_kfd_proc_dir *dir = kzalloc(sizeof(*dir), GFP_KERNEL);

    if (!dir)
        return NULL;
    dir->owner = owner;
    dir->queue_id = queue_id;
    if (kobject_init_and_add(&dir->kobj, type, parent, fmt, number)) {
        kobject_put(&dir->kobj);
        return NULL;
    }
    return dir;
}

static void slate_kfd_proc_rmdir(struct slate_kfd_proc_dir *dir)
{
    if (dir) {
        kobject_del(&dir->kobj);
        kobject_put(&dir->kobj);
    }
}

static void slate_kfd_proc_file(struct slate_kfd_proc *proc, u32 kind, struct kobject *parent, const char *fmt,
                                u32 gpu_id)
{
    struct slate_kfd_proc_attr *file = &proc->attrs[kind];

    snprintf(file->name, sizeof(file->name), fmt, gpu_id);
    sysfs_attr_init(&file->attr);
    file->attr.name = file->name;
    file->attr.mode = 0444;
    file->kind = kind;
    proc->created[kind] = !sysfs_create_file(parent, &file->attr);
}

/* kfd_procfs_init and kfd_procfs_shutdown, with the device. */
static void slate_kfd_proc_init(void)
{
    slate_kfd_proc_root = kobject_create_and_add("proc", &slate_kfd_device->kobj);
}

static void slate_kfd_proc_shutdown(void)
{
    if (slate_kfd_proc_root) {
        kobject_del(slate_kfd_proc_root);
        kobject_put(slate_kfd_proc_root);
        slate_kfd_proc_root = NULL;
    }
}

/*
 * kfd_create_process_sysfs: proc/<pid> (parent 0) or <parent>/context_<context>, and
 * the per-GPU files when the process has a GPU (gpu_id not 0). Failures leave out the
 * files, as upstream only warns. Returns the handle Rust keeps, 0 when nothing exists.
 */
u64 slate_xtx_bridge_kfd_proc_add(u64 owner, u64 parent, u32 pid, u32 context, u32 gpu_id)
{
    struct slate_kfd_proc *proc;
    struct kobject *under;

    if (!slate_kfd_proc_root)
        return 0;
    proc = kzalloc(sizeof(*proc), GFP_KERNEL);
    if (!proc)
        return 0;

    if (parent) {
        under = &((struct slate_kfd_proc *)(uintptr_t)parent)->dir->kobj;
        proc->dir = slate_kfd_proc_mkdir(under, &slate_kfd_proc_ktype, owner, 0, "context_%u", context);
    } else {
        proc->dir = slate_kfd_proc_mkdir(slate_kfd_proc_root, &slate_kfd_proc_ktype, owner, 0, "%u", pid);
    }
    if (!proc->dir) {
        kfree(proc);
        return 0;
    }

    slate_kfd_proc_file(proc, 0, &proc->dir->kobj, "pasid", 0);
    proc->queues = kobject_create_and_add("queues", &proc->dir->kobj);
    if (gpu_id) {
        proc->stats = slate_kfd_proc_mkdir(&proc->dir->kobj, &slate_kfd_proc_ktype, owner, 0, "stats_%u", gpu_id);
        if (proc->stats) {
            slate_kfd_proc_file(proc, 3, &proc->stats->kobj, "evicted_ms", 0);
            slate_kfd_proc_file(proc, 4, &proc->stats->kobj, "cu_occupancy", 0);
        }
        slate_kfd_proc_file(proc, 1, &proc->dir->kobj, "vram_%u", gpu_id);
        slate_kfd_proc_file(proc, 2, &proc->dir->kobj, "sdma_%u", gpu_id);
        proc->counters =
            slate_kfd_proc_mkdir(&proc->dir->kobj, &slate_kfd_proc_ktype, owner, 0, "counters_%u", gpu_id);
        if (proc->counters) {
            slate_kfd_proc_file(proc, 5, &proc->counters->kobj, "faults", 0);
            slate_kfd_proc_file(proc, 6, &proc->counters->kobj, "page_in", 0);
            slate_kfd_proc_file(proc, 7, &proc->counters->kobj, "page_out", 0);
        }
    }
    return (u64)(uintptr_t)proc;
}

/* kfd_process_remove_sysfs: files first (removal waits for their readers), then the
 * directories, children before parents. */
void slate_xtx_bridge_kfd_proc_remove(u64 handle)
{
    struct slate_kfd_proc *proc = (struct slate_kfd_proc *)(uintptr_t)handle;
    static const u8 parent_of[SLATE_KFD_PROC_FILES] = { 0, 0, 0, 1, 1, 2, 2, 2 };
    u32 kind;

    if (!proc)
        return;
    for (kind = 0; kind < SLATE_KFD_PROC_FILES; kind++) {
        struct slate_kfd_proc_dir *dir = parent_of[kind] == 1 ? proc->stats :
                                         parent_of[kind] == 2 ? proc->counters : proc->dir;

        if (proc->created[kind] && dir)
            sysfs_remove_file(&dir->kobj, &proc->attrs[kind].attr);
    }
    slate_kfd_proc_rmdir(proc->stats);
    slate_kfd_proc_rmdir(proc->counters);
    if (proc->queues) {
        kobject_del(proc->queues);
        kobject_put(proc->queues);
    }
    slate_kfd_proc_rmdir(proc->dir);
    kfree(proc);
}

/* kfd_procfs_add_queue: queues/<id> with size, type and gpuid. */
u64 slate_xtx_bridge_kfd_proc_queue_add(u64 handle, u64 owner, u32 queue_id)
{
    struct slate_kfd_proc *proc = (struct slate_kfd_proc *)(uintptr_t)handle;
    struct slate_kfd_proc_dir *dir;

    if (!proc || !proc->queues)
        return 0;
    dir = slate_kfd_proc_mkdir(proc->queues, &slate_kfd_queue_ktype, owner, queue_id, "%u", queue_id);
    return (u64)(uintptr_t)dir;
}

/* kfd_procfs_del_queue. */
void slate_xtx_bridge_kfd_proc_queue_remove(u64 handle)
{
    slate_kfd_proc_rmdir((struct slate_kfd_proc_dir *)(uintptr_t)handle);
}

/* ---- the character device */

static int slate_kfd_open(struct inode *inode, struct file *filp)
{
    s64 handle;

    if (iminor(inode) != 0)
        return -ENODEV;

    /* kfd_open: 32-bit processes are not supported by KFD. */
    if (in_compat_syscall())
        return -EPERM;

    handle = slate_xtx_rust_kfd_open((u64)(uintptr_t)current->mm, (u64)current->tgid);
    if (handle < 0)
        return (int)handle;

    filp->private_data = (void *)(uintptr_t)handle;
    return 0;
}

/* SVM munmap works still queued; a release waits for them (the module may go next). */
static atomic_t slate_kfd_svm_pending = ATOMIC_INIT(0);
static DECLARE_WAIT_QUEUE_HEAD(slate_kfd_svm_idle);
static struct work_struct slate_kfd_retire_work;

static int slate_kfd_release(struct inode *inode, struct file *filp)
{
    slate_xtx_rust_kfd_release((u64)(uintptr_t)filp->private_data);
    flush_work(&slate_kfd_retire_work);
    wait_event(slate_kfd_svm_idle, atomic_read(&slate_kfd_svm_pending) == 0);
    return 0;
}

/*
 * kfd_ioctl: the table entry Rust names fixes the copy directions and the kernel size
 * (at least the user's), the user's size is what is copied; out-arguments are copied
 * back even when the command fails, as upstream does.
 */
static long slate_kfd_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    u8 stack[SLATE_KFD_STACK_ARG];
    u32 shape = slate_xtx_rust_kfd_ioctl_shape(_IOC_NR(cmd));
    u32 usize = _IOC_SIZE(cmd);
    u32 asize = max_t(u32, usize, shape & SLATE_XTX_KFD_SIZE_MASK);
    u32 dir = shape >> SLATE_XTX_KFD_DIR_SHIFT;
    u8 *data = stack;
    long result;

    if (!(shape & SLATE_XTX_KFD_VALID))
        return -EINVAL;
    if (asize > SLATE_KFD_MAX_ARG)
        return -EINVAL;

    /* CREATE_PROCESS has no argument; it hands this file a new process (Rust's handle). */
    if (_IOC_NR(cmd) == SLATE_XTX_KFD_CREATE_PROCESS) {
        s64 handle = slate_xtx_rust_kfd_create_process((u64)(uintptr_t)filp->private_data,
                                                       (u64)(uintptr_t)current->mm);

        if (handle < 0)
            return handle;
        filp->private_data = (void *)(uintptr_t)handle;
        return 0;
    }

    if (asize > sizeof(stack)) {
        data = kmalloc(asize, GFP_KERNEL);
        if (!data)
            return -ENOMEM;
    }

    memset(data, 0, asize);
    if ((dir & SLATE_XTX_KFD_DIR_IN) && copy_from_user(data, (void __user *)arg, usize)) {
        result = -EFAULT;
        goto out;
    }

    result = slate_xtx_rust_kfd_ioctl((u64)(uintptr_t)filp->private_data, (u64)(uintptr_t)current->mm,
                                      _IOC_NR(cmd), data, asize);

    if ((dir & SLATE_XTX_KFD_DIR_OUT) && copy_to_user((void __user *)arg, data, usize))
        result = -EFAULT;

out:
    if (data != stack)
        kfree(data);
    return result;
}

/* kfd_doorbell_mmap and kfd_mmio_mmap: Rust picks the BAR range, mapped uncached. */
static int slate_kfd_mmap(struct file *filp, struct vm_area_struct *vma)
{
    struct slate_kfd_mapping map = { 0 };
    u64 offset = (u64)vma->vm_pgoff << PAGE_SHIFT;
    u64 size = vma->vm_end - vma->vm_start;
    struct pci_dev *pdev;
    int error;

    error = slate_xtx_rust_kfd_mmap((u64)(uintptr_t)filp->private_data, (u64)(uintptr_t)current->mm, offset, size,
                                    &map);
    if (error)
        return error;

    pdev = (struct pci_dev *)(uintptr_t)map.pdev;
    slate_xtx_vm_flags_set(vma, VM_IO | VM_DONTCOPY | VM_DONTEXPAND | VM_NORESERVE | VM_DONTDUMP | VM_PFNMAP);
    vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);

    return io_remap_pfn_range(vma, vma->vm_start, (pci_resource_start(pdev, map.bar) + map.offset) >> PAGE_SHIFT,
                              size, vma->vm_page_prot);
}

static const struct file_operations slate_kfd_fops = {
    .owner = THIS_MODULE,
    .unlocked_ioctl = slate_kfd_ioctl,
    .compat_ioctl = compat_ptr_ioctl,
    .open = slate_kfd_open,
    .release = slate_kfd_release,
    .mmap = slate_kfd_mmap,
};

/* kfd_chardev_init plus the topology: called when the first device attaches. */
/* Whether kfd_name is "auto" (Rust then tries "kfd" first). */
u32 slate_xtx_bridge_kfd_name_auto(void)
{
    return !strcmp(slate_kfd_name, "auto");
}

int slate_xtx_bridge_kfd_register(u32 nodes, u32 kfd_name)
{
    const char *name = kfd_name ? "kfd" : (strcmp(slate_kfd_name, "auto") ? slate_kfd_name : "slate_kfd");
    char class_path[64];
    struct path existing;
    int error;

    /* A class of this name already registered (amdgpu's KFD driving another GPU) would
     * make class creation fail with a sysfs duplicate warning; report it as taken up
     * front so "auto" falls back to slate_kfd quietly. */
    snprintf(class_path, sizeof(class_path), "/sys/class/%s", name);
    if (!kern_path(class_path, LOOKUP_FOLLOW, &existing)) {
        path_put(&existing);
        return -EEXIST;
    }

    slate_kfd_registered_name = name;
    slate_kfd_major = register_chrdev(0, name, &slate_kfd_fops);
    if (slate_kfd_major < 0)
        return slate_kfd_major;

    slate_kfd_class = slate_xtx_class_create(name);
    if (IS_ERR(slate_kfd_class)) {
        error = PTR_ERR(slate_kfd_class);
        goto unregister;
    }

    slate_kfd_device = device_create(slate_kfd_class, NULL, MKDEV(slate_kfd_major, 0), NULL, "%s", name);
    if (IS_ERR(slate_kfd_device)) {
        error = PTR_ERR(slate_kfd_device);
        goto destroy_class;
    }

    error = slate_kfd_topology_add(nodes);
    if (error)
        goto destroy_device;

    slate_kfd_proc_init();
    return 0;

destroy_device:
    device_destroy(slate_kfd_class, MKDEV(slate_kfd_major, 0));
destroy_class:
    class_destroy(slate_kfd_class);
unregister:
    unregister_chrdev(slate_kfd_major, slate_kfd_registered_name);
    slate_kfd_major = -1;
    return error;
}

/* kfd_chardev_exit; open files keep the module, so none are left by now. */
void slate_xtx_bridge_kfd_unregister(void)
{
    if (slate_kfd_major < 0)
        return;

    flush_work(&slate_kfd_retire_work);
    wait_event(slate_kfd_svm_idle, atomic_read(&slate_kfd_svm_pending) == 0);
    slate_kfd_proc_shutdown();
    slate_kfd_topology_remove();
    device_destroy(slate_kfd_class, MKDEV(slate_kfd_major, 0));
    class_destroy(slate_kfd_class);
    unregister_chrdev(slate_kfd_major, slate_kfd_registered_name);
    slate_kfd_major = -1;
}

/* ---- the KFD lock and event waits */

void slate_xtx_bridge_kfd_lock(void)
{
    mutex_lock(&slate_kfd_mutex);
}

void slate_xtx_bridge_kfd_unlock(void)
{
    mutex_unlock(&slate_kfd_mutex);
}

u64 slate_xtx_bridge_kfd_generation(void)
{
    return (u64)atomic64_read(&slate_kfd_generation);
}

/* set_event's wake_up_all: every waiter re-checks its events under the KFD lock. */
void slate_xtx_bridge_kfd_wake(void)
{
    atomic64_inc(&slate_kfd_generation);
    wake_up_all(&slate_kfd_wq);
}

/*
 * Sleeps until the generation moves past seen, a signal arrives or timeout_ms passes
 * (U64_MAX waits forever). Returns 1 when woken (left_ms holds the rest), 0 on timeout
 * and -ERESTARTSYS on a signal.
 */
int slate_xtx_bridge_kfd_wait(u64 seen, u64 timeout_ms, u64 *left_ms)
{
    long timeout = timeout_ms == U64_MAX ? MAX_SCHEDULE_TIMEOUT : (long)msecs_to_jiffies(min_t(u64, timeout_ms, INT_MAX)) + 1;
    long result = wait_event_interruptible_timeout(slate_kfd_wq, (u64)atomic64_read(&slate_kfd_generation) != seen,
                                                   timeout);

    if (result < 0)
        return -ERESTARTSYS;

    *left_ms = timeout_ms == U64_MAX ? U64_MAX : jiffies_to_msecs(result);
    return result > 0 ? 1 : 0;
}

/* ---- the KFD interrupt work, one static work per device (no Rust callback pointer) */

struct slate_kfd_irq_work {
    struct work_struct work;
    u32 index;
};

static void slate_kfd_irq_run(struct work_struct *work)
{
    slate_xtx_rust_kfd_irq_work(container_of(work, struct slate_kfd_irq_work, work)->index);
}

#define SLATE_KFD_IRQ_WORK(n) { .work = __WORK_INITIALIZER(slate_kfd_irq_works[n].work, slate_kfd_irq_run), .index = (n) }

static struct slate_kfd_irq_work slate_kfd_irq_works[SLATE_KFD_DEVICES] = {
    SLATE_KFD_IRQ_WORK(0),
    SLATE_KFD_IRQ_WORK(1),
    SLATE_KFD_IRQ_WORK(2),
    SLATE_KFD_IRQ_WORK(3),
};

void slate_xtx_bridge_kfd_irq_queue(u32 index)
{
    if (index < SLATE_KFD_DEVICES)
        queue_work(system_highpri_wq, &slate_kfd_irq_works[index].work);
}

void slate_xtx_bridge_kfd_irq_cancel(u32 index)
{
    if (index < SLATE_KFD_DEVICES)
        cancel_work_sync(&slate_kfd_irq_works[index].work);
}

/* The SVM buffer work: frees VRAM buffers no device page or mapping uses any more
 * (svm_range_bo_release), queued from page_free, which may not sleep. */
struct slate_kfd_gc_work {
    struct work_struct work;
    u32 index;
};

static void slate_kfd_gc_run(struct work_struct *work)
{
    slate_xtx_rust_kfd_svm_gc_work(container_of(work, struct slate_kfd_gc_work, work)->index);
}

#define SLATE_KFD_GC_WORK(n) { .work = __WORK_INITIALIZER(slate_kfd_gc_works[n].work, slate_kfd_gc_run), .index = (n) }

static struct slate_kfd_gc_work slate_kfd_gc_works[SLATE_KFD_DEVICES] = {
    SLATE_KFD_GC_WORK(0),
    SLATE_KFD_GC_WORK(1),
    SLATE_KFD_GC_WORK(2),
    SLATE_KFD_GC_WORK(3),
};

void slate_xtx_bridge_kfd_svm_gc_queue(u32 index)
{
    if (index < SLATE_KFD_DEVICES)
        queue_work(system_unbound_wq, &slate_kfd_gc_works[index].work);
}

void slate_xtx_bridge_kfd_svm_gc_cancel(u32 index)
{
    if (index < SLATE_KFD_DEVICES)
        cancel_work_sync(&slate_kfd_gc_works[index].work);
}

/*
 * Module unload (svm_migrate_fini): a pagemap whose device went while a process held
 * pages of it is unmapped now, waiting for those pages, so no callback outlives us.
 */
void slate_xtx_kfd_pgmaps_fini(void)
{
    u32 index;

    for (index = 0; index < SLATE_KFD_DEVICES; index++)
        slate_xtx_bridge_kfd_pgmap_unregister(index);
    flush_work(&slate_kfd_retire_work);
    for (index = 0; index < SLATE_KFD_DEVICES; index++)
        cancel_work_sync(&slate_kfd_gc_works[index].work);
}

/* The attach work: KFD builds its view of a device on a fresh stack after probe. */
struct slate_kfd_attach_work {
    struct work_struct work;
    u32 index;
};

static void slate_kfd_attach_run(struct work_struct *work)
{
    slate_xtx_rust_kfd_attach_work(container_of(work, struct slate_kfd_attach_work, work)->index);
}

#define SLATE_KFD_ATTACH_WORK(n) { .work = __WORK_INITIALIZER(slate_kfd_attach_works[n].work, slate_kfd_attach_run), .index = (n) }

static struct slate_kfd_attach_work slate_kfd_attach_works[SLATE_KFD_DEVICES] = {
    SLATE_KFD_ATTACH_WORK(0),
    SLATE_KFD_ATTACH_WORK(1),
    SLATE_KFD_ATTACH_WORK(2),
    SLATE_KFD_ATTACH_WORK(3),
};

void slate_xtx_bridge_kfd_attach_queue(u32 index)
{
    if (index < SLATE_KFD_DEVICES)
        queue_work(system_unbound_wq, &slate_kfd_attach_works[index].work);
}

/* Remove waits for a pending attach before KFD lets the device go. */
void slate_xtx_bridge_kfd_attach_cancel(u32 index)
{
    if (index < SLATE_KFD_DEVICES)
        cancel_work_sync(&slate_kfd_attach_works[index].work);
}

/* ---- SMI events (kfd_smi_events.c): one fifo per reader, filled with Rust's lines */

/* KFD_MAX_KFIFO_SIZE and KFD_SMI_EVENT_ALL_PROCESS of the reference kernel. */
#define SLATE_KFD_SMI_FIFO 8192
#define SLATE_KFD_SMI_ALL_PROCESS 64

struct slate_kfd_smi_client {
    struct list_head list;
    struct kfifo fifo;
    wait_queue_head_t wait;
    spinlock_t lock;
    u64 events;
    u32 tgid;
    bool suser;
    struct rcu_head rcu;
};

static LIST_HEAD(slate_kfd_smi_clients);
static DEFINE_SPINLOCK(slate_kfd_smi_lock);

static __poll_t slate_kfd_smi_poll(struct file *filp, struct poll_table_struct *wait)
{
    struct slate_kfd_smi_client *client = filp->private_data;
    __poll_t mask = 0;

    poll_wait(filp, &client->wait, wait);
    spin_lock(&client->lock);
    if (!kfifo_is_empty(&client->fifo))
        mask = EPOLLIN | EPOLLRDNORM;
    spin_unlock(&client->lock);
    return mask;
}

static ssize_t slate_kfd_smi_read(struct file *filp, char __user *user, size_t size, loff_t *offset)
{
    struct slate_kfd_smi_client *client = filp->private_data;
    unsigned char *buffer;
    size_t length;
    ssize_t result;

    size = min_t(size_t, size, SLATE_KFD_SMI_FIFO);
    buffer = kmalloc(size, GFP_KERNEL);
    if (!buffer)
        return -ENOMEM;

    /* kfifo_to_user can sleep, so the lines come out under the lock and go out after. */
    spin_lock(&client->lock);
    length = kfifo_out(&client->fifo, buffer, min_t(size_t, size, kfifo_len(&client->fifo)));
    spin_unlock(&client->lock);

    if (!length)
        result = -EAGAIN;
    else
        result = copy_to_user(user, buffer, length) ? -EFAULT : (ssize_t)length;
    kfree(buffer);
    return result;
}

/* The reader's event mask (KFD_SMI_EVENT_MASK_FROM_INDEX bits), eight bytes. */
static ssize_t slate_kfd_smi_write(struct file *filp, const char __user *user, size_t size, loff_t *offset)
{
    struct slate_kfd_smi_client *client = filp->private_data;
    u64 events;

    if (size < sizeof(events) || copy_from_user(&events, user, sizeof(events)))
        return -EFAULT;

    WRITE_ONCE(client->events, events);
    return sizeof(events);
}

static void slate_kfd_smi_free(struct rcu_head *head)
{
    struct slate_kfd_smi_client *client = container_of(head, struct slate_kfd_smi_client, rcu);

    kfifo_free(&client->fifo);
    kfree(client);
}

static int slate_kfd_smi_release(struct inode *inode, struct file *filp)
{
    struct slate_kfd_smi_client *client = filp->private_data;

    spin_lock(&slate_kfd_smi_lock);
    list_del_rcu(&client->list);
    spin_unlock(&slate_kfd_smi_lock);
    call_rcu(&client->rcu, slate_kfd_smi_free);
    return 0;
}

static const struct file_operations slate_kfd_smi_fops = {
    .owner = THIS_MODULE,
    .poll = slate_kfd_smi_poll,
    .read = slate_kfd_smi_read,
    .write = slate_kfd_smi_write,
    .release = slate_kfd_smi_release,
};

/* kfd_smi_event_open: a reader for the caller; CAP_SYS_ADMIN may see every process. */
int slate_xtx_bridge_kfd_smi_open(void)
{
    struct slate_kfd_smi_client *client = kzalloc(sizeof(*client), GFP_KERNEL);
    int fd;

    if (!client)
        return -ENOMEM;

    fd = kfifo_alloc(&client->fifo, SLATE_KFD_SMI_FIFO, GFP_KERNEL);
    if (fd) {
        kfree(client);
        return fd;
    }

    INIT_LIST_HEAD(&client->list);
    init_waitqueue_head(&client->wait);
    spin_lock_init(&client->lock);
    client->tgid = current->tgid;
    client->suser = capable(CAP_SYS_ADMIN);

    spin_lock(&slate_kfd_smi_lock);
    list_add_rcu(&client->list, &slate_kfd_smi_clients);
    spin_unlock(&slate_kfd_smi_lock);

    fd = anon_inode_getfd("kfd_smi_ev", &slate_kfd_smi_fops, client, O_RDWR);
    if (fd < 0) {
        spin_lock(&slate_kfd_smi_lock);
        list_del_rcu(&client->list);
        spin_unlock(&slate_kfd_smi_lock);
        synchronize_rcu();
        kfifo_free(&client->fifo);
        kfree(client);
    }
    return fd;
}

/* add_event_to_kfifo: Rust wrote the line; readers that asked for the event and may
 * see the process (tgid 0 means every reader) get it, if their fifo has room. */
void slate_xtx_bridge_kfd_smi_emit(u32 event, u32 tgid, const u8 *line, u32 length)
{
    struct slate_kfd_smi_client *client;

    if (list_empty(&slate_kfd_smi_clients) || !event || event >= SLATE_KFD_SMI_ALL_PROCESS)
        return;

    rcu_read_lock();
    list_for_each_entry_rcu(client, &slate_kfd_smi_clients, list) {
        u64 events = READ_ONCE(client->events);

        if (tgid && client->tgid != tgid && !client->suser)
            continue;
        if (!(events & (1ULL << (event - 1))))
            continue;

        spin_lock(&client->lock);
        if (kfifo_avail(&client->fifo) >= length) {
            kfifo_in(&client->fifo, line, length);
            wake_up_all(&client->wait);
        }
        spin_unlock(&client->lock);
    }
    rcu_read_unlock();
}

/* The caller's command name, for SMI's process lines. */
void slate_xtx_bridge_kfd_current_comm(u8 *out)
{
    strscpy((char *)out, current->comm, TASK_COMM_LEN);
}

/* ---- the debugger (KF12) */

/*
 * kfd_ioctl_set_debug_trap's target: the task with this pid in the caller's namespace,
 * its global tgid, its mm (compared, never dereferenced, by Rust) and whether the caller
 * ptraces it. traced: bit 0 for the thread itself (kfd_create_process's test, which
 * also needs thread != current), bit 1 for its group leader (the permission test).
 */
int slate_xtx_bridge_kfd_pid_lookup(u32 pid_nr, u64 *tgid, u64 *mm_out, u32 *traced, u8 *comm)
{
    struct task_struct *thread;
    struct mm_struct *mm;
    struct pid *pid;

    pid = find_get_pid(pid_nr);
    if (!pid)
        return -ESRCH;

    thread = get_pid_task(pid, PIDTYPE_PID);
    put_pid(pid);
    if (!thread)
        return -ESRCH;

    mm = get_task_mm(thread);
    if (!mm) {
        put_task_struct(thread);
        return -ESRCH;
    }

    *tgid = (u64)thread->tgid;
    *mm_out = (u64)(uintptr_t)mm;
    *traced = 0;
    rcu_read_lock();
    if (thread != current && ptrace_parent(thread) == current)
        *traced |= 1;
    if (ptrace_parent(thread->group_leader) == current)
        *traced |= 2;
    rcu_read_unlock();
    strscpy((char *)comm, thread->comm, TASK_COMM_LEN);

    mmput(mm);
    put_task_struct(thread);
    return 0;
}

/* The debugger's event fd (dbg_fd): a struct file reference kept for the session. */
int slate_xtx_bridge_kfd_event_file_get(u32 fd, u64 *filp)
{
    struct file *file = fget(fd);

    if (!file)
        return -EBADF;
    *filp = (u64)(uintptr_t)file;
    return 0;
}

/* Another reference on a held file, so a write can happen after the KFD lock drops. */
void slate_xtx_bridge_kfd_event_file_hold(u64 filp)
{
    get_file((struct file *)(uintptr_t)filp);
}

/* kfd_dbg_ev_raise's write: one byte tells the debugger an exception is pending. */
void slate_xtx_bridge_kfd_event_file_write(u64 filp)
{
    static const char data = '.';
    loff_t pos = 0;

    kernel_write((struct file *)(uintptr_t)filp, &data, 1, &pos);
}

/* The task whose global pid is tgid (a KFD process's lead thread), referenced, or NULL. */
static struct task_struct *slate_kfd_task_get(u64 tgid)
{
    struct task_struct *task = NULL;
    struct pid *pid;

    rcu_read_lock();
    pid = find_pid_ns((pid_t)tgid, &init_pid_ns);
    if (pid)
        task = pid_task(pid, PIDTYPE_PID);
    if (task)
        get_task_struct(task);
    rcu_read_unlock();
    return task;
}

/* The address space of the process with that global tgid, with an mmget, or NULL. */
struct mm_struct *slate_xtx_kfd_mm_get(u64 tgid)
{
    struct task_struct *task = slate_kfd_task_get(tgid);
    struct mm_struct *mm;

    if (!task)
        return NULL;
    mm = get_task_mm(task);
    put_task_struct(task);
    return mm;
}

/*
 * kfd_send_exception_to_runtime's user accesses go to the target's memory, which the
 * caller (often the debugger) does not share: access_process_vm on the task whose global
 * tgid KFD recorded. Returns 0 or -EFAULT / -ESRCH.
 */
int slate_xtx_bridge_kfd_remote_access(u64 tgid, u64 address, u8 *buffer, u32 length, u32 write)
{
    struct task_struct *task = slate_kfd_task_get(tgid);
    int done;

    if (!task)
        return -ESRCH;

    done = access_process_vm(task, (unsigned long)address, buffer, (int)length, FOLL_FORCE | (write ? FOLL_WRITE : 0));
    put_task_struct(task);
    return done == (int)length ? 0 : -EFAULT;
}

/* ---- CRIU (KF13) */

/* kfd_ioctl's CRIU exception: the caller ptraces the process's lead thread. */
u32 slate_xtx_bridge_kfd_traced_by_current(u64 tgid)
{
    struct task_struct *task = slate_kfd_task_get(tgid);
    u32 traced;

    if (!task)
        return 0;
    rcu_read_lock();
    traced = ptrace_parent(task) == current;
    rcu_read_unlock();
    put_task_struct(task);
    return traced;
}

/* The profiler's PMC lock needs perfmon_capable (CAP_PERFMON or CAP_SYS_ADMIN). */
u32 slate_xtx_bridge_kfd_perfmon_capable(void)
{
    return perfmon_capable();
}

/* CRIU ioctls need CAP_CHECKPOINT_RESTORE, or CAP_SYS_ADMIN, which container runtimes
 * without the newer capability grant instead. */
u32 slate_xtx_bridge_kfd_checkpoint_capable(void)
{
    return capable(CAP_CHECKPOINT_RESTORE) || capable(CAP_SYS_ADMIN);
}

/* PROCESS_INFO's pid: the lead thread's pid in its own namespace (0 when it is gone). */
u32 slate_xtx_bridge_kfd_task_pid(u64 tgid)
{
    struct task_struct *task = slate_kfd_task_get(tgid);
    u32 pid;

    if (!task)
        return 0;
    pid = (u32)task_pid_nr_ns(task, task_active_pid_ns(task));
    put_task_struct(task);
    return pid;
}

/* commit_files: a reserved dma-buf fd is installed, or the dma-buf and fd are dropped. */
void slate_xtx_bridge_kfd_fd_commit(u32 fd, u64 file, u32 install)
{
    if (install) {
        fd_install(fd, (struct file *)(uintptr_t)file);
    } else {
        fput((struct file *)(uintptr_t)file);
        put_unused_fd(fd);
    }
}

/* ---- SVM (KF11) and userptr (KF08): interval notifiers and munmap reports */

/*
 * Per-device HMM notifier rwsem (Documentation/mm/hmm.rst driver lock):
 *   - Taken for WRITE in slate_kfd_svm_invalidate() around mmu_interval_set_seq()
 *     and queue eviction, so no DMA-map, PTE install, or queue restore can observe
 *     a stale sequence or map freed pages concurrently with invalidation.
 *   - Taken for READ in HMM DMA-map, userptr/SVM PTE installation, and user-queue
 *     map/restore paths (strictly without GFP_KERNEL allocation, mmap_lock,
 *     slate_kfd_mutex, or memory_mutex acquisition inside the read section).
 * Lock order: mmap_lock -> slate_kfd_mutex -> memory_mutex -> hmm_rwsem -> device_mutex.
 */
static struct rw_semaphore slate_kfd_hmm_rwsem[SLATE_KFD_DEVICES] = {
    __RWSEM_INITIALIZER(slate_kfd_hmm_rwsem[0]),
    __RWSEM_INITIALIZER(slate_kfd_hmm_rwsem[1]),
    __RWSEM_INITIALIZER(slate_kfd_hmm_rwsem[2]),
    __RWSEM_INITIALIZER(slate_kfd_hmm_rwsem[3]),
};

void slate_xtx_bridge_kfd_hmm_read_lock(u32 index)
{
    if (index < SLATE_KFD_DEVICES)
        down_read(&slate_kfd_hmm_rwsem[index]);
}

void slate_xtx_bridge_kfd_hmm_read_unlock(u32 index)
{
    if (index < SLATE_KFD_DEVICES)
        up_read(&slate_kfd_hmm_rwsem[index]);
}

/*
 * One notifier per mapped SVM range or userptr buffer (HMM pages, unpinned). Invalidation
 * bumps the sequence and has Rust take the queues off first (svm_range_evict, XNACK off);
 * an SVM munmap is reported from a work, never taking the KFD lock here. The notifier and
 * its work share a reference count, so neither waits for the other.
 */
struct slate_kfd_svm_notifier {
    struct mmu_interval_notifier mni;
    struct work_struct work;
    struct llist_node retire;
    refcount_t refs;
    spinlock_t lock;
    bool retired;
    u64 owner;
    u32 device;
    u32 file;
    u64 start;
    u64 last;
    u64 low;
    u64 high;
};

static LLIST_HEAD(slate_kfd_retired_notifiers);

static void slate_kfd_svm_put(struct slate_kfd_svm_notifier *notifier)
{
    if (refcount_dec_and_test(&notifier->refs))
        kfree(notifier);
}

static void slate_kfd_retire_run(struct work_struct *work)
{
    struct llist_node *list = llist_del_all(&slate_kfd_retired_notifiers);
    struct slate_kfd_svm_notifier *notifier, *next;

    llist_for_each_entry_safe(notifier, next, list, retire) {
        mmu_interval_notifier_remove(&notifier->mni);
        slate_kfd_svm_put(notifier);
    }
}

static DECLARE_WORK(slate_kfd_retire_work, slate_kfd_retire_run);

static void slate_kfd_svm_work(struct work_struct *work)
{
    struct slate_kfd_svm_notifier *notifier = container_of(work, struct slate_kfd_svm_notifier, work);
    u64 low, high;

    spin_lock(&notifier->lock);
    low = notifier->low;
    high = notifier->high;
    notifier->low = U64_MAX;
    notifier->high = 0;
    spin_unlock(&notifier->lock);

    if (low <= high)
        slate_xtx_rust_kfd_svm_unmapped(notifier->owner, (u64)(uintptr_t)notifier, low, high);

    slate_kfd_svm_put(notifier);
    if (atomic_dec_and_test(&slate_kfd_svm_pending))
        wake_up_all(&slate_kfd_svm_idle);
}

static bool slate_kfd_svm_invalidate(struct mmu_interval_notifier *mni, const struct mmu_notifier_range *range,
                                     unsigned long cur_seq)
{
    struct slate_kfd_svm_notifier *notifier = container_of(mni, struct slate_kfd_svm_notifier, mni);
    bool release = range->event == MMU_NOTIFY_RELEASE;
    u64 low, high;

    /* Retired notifiers already had their GPU PTEs cleared and TLBs flushed; do not
     * take hmm_rwsem or schedule munmap work while async removal is in flight. */
    if (READ_ONCE(notifier->retired)) {
        mmu_interval_set_seq(mni, cur_seq);
        return true;
    }

    /* Taking the queues off sleeps; only the OOM reaper asks without blocking. */
    if (!mmu_notifier_range_blockable(range))
        return false;

    /*
     * Hold hmm_rwsem for write across mmu_interval_set_seq() and queue eviction
     * (including MMU_NOTIFY_RELEASE, which runs in exit_mm() BEFORE exit_files()
     * closes /dev/kfd). This ensures no DMA-map, PTE write, or queue restore can
     * race with invalidation and leaves all queues off hardware before Linux frees
     * the unpinned user pages.
     */
    if (notifier->device < SLATE_KFD_DEVICES)
        down_write(&slate_kfd_hmm_rwsem[notifier->device]);

    mmu_interval_set_seq(mni, cur_seq);
    /* A userptr buffer's notifier has no SVM owner. */
    slate_xtx_rust_kfd_svm_invalidate(notifier->device, notifier->file, notifier->owner == 0, release ? 1 : 0);

    if (notifier->device < SLATE_KFD_DEVICES)
        up_write(&slate_kfd_hmm_rwsem[notifier->device]);

    if (release || range->event != MMU_NOTIFY_UNMAP)
        return true;

    low = max_t(u64, range->start >> PAGE_SHIFT, notifier->start);
    high = min_t(u64, (range->end - 1) >> PAGE_SHIFT, notifier->last);
    if (low > high)
        return true;

    spin_lock(&notifier->lock);
    notifier->low = min(notifier->low, low);
    notifier->high = max(notifier->high, high);
    spin_unlock(&notifier->lock);

    refcount_inc(&notifier->refs);
    atomic_inc(&slate_kfd_svm_pending);
    if (!schedule_work(&notifier->work)) {
        atomic_dec(&slate_kfd_svm_pending);
        slate_kfd_svm_put(notifier);
    }
    return true;
}

static const struct mmu_interval_notifier_ops slate_kfd_svm_ops = {
    .invalidate = slate_kfd_svm_invalidate,
};

/*
 * A notifier over pages start..=last of the caller's address space (tgid 0) or of the
 * process with that global tgid (a CRIU resume or a restore); device and file name the
 * render-node file whose queues an invalidation takes off. No lock is held.
 */
int slate_xtx_bridge_kfd_svm_notifier_insert(u64 owner, u64 tgid, u32 device, u32 file, u64 start, u64 last,
                                             u64 *out)
{
    struct slate_kfd_svm_notifier *notifier;
    struct mm_struct *mm = tgid ? slate_xtx_kfd_mm_get(tgid) : current->mm;
    int error;

    if (!mm)
        return -ESRCH;
    notifier = kzalloc(sizeof(*notifier), GFP_KERNEL);
    if (!notifier) {
        if (tgid)
            mmput(mm);
        return -ENOMEM;
    }

    refcount_set(&notifier->refs, 1);
    spin_lock_init(&notifier->lock);
    INIT_WORK(&notifier->work, slate_kfd_svm_work);
    notifier->owner = owner;
    notifier->device = device;
    notifier->file = file;
    notifier->start = start;
    notifier->last = last;
    notifier->low = U64_MAX;

    error = mmu_interval_notifier_insert(&notifier->mni, mm, start << PAGE_SHIFT, (last - start + 1) << PAGE_SHIFT,
                                         &slate_kfd_svm_ops);
    if (tgid)
        mmput(mm);
    if (error) {
        kfree(notifier);
        return error;
    }

    *out = (u64)(uintptr_t)notifier;
    return 0;
}

/* Whether the range's pages may have changed since a fault that read sequence seq. */
u32 slate_xtx_bridge_kfd_svm_stale(u64 handle, u64 seq)
{
    struct slate_kfd_svm_notifier *notifier = (struct slate_kfd_svm_notifier *)(uintptr_t)handle;

    return mmu_interval_check_retry(&notifier->mni, (unsigned long)seq);
}

/* The interval notifier HMM faults through (memory_bridge.c). */
struct mmu_interval_notifier *slate_xtx_kfd_svm_mni(u64 handle)
{
    return &((struct slate_kfd_svm_notifier *)(uintptr_t)handle)->mni;
}

/* The device slot whose hmm_rwsem guards this notifier (memory_bridge.c). */
u32 slate_xtx_kfd_svm_device(u64 handle)
{
    return ((struct slate_kfd_svm_notifier *)(uintptr_t)handle)->device;
}

/* The range's notifier goes; a queued work keeps it alive until it has run. */
void slate_xtx_bridge_kfd_svm_notifier_remove(u64 handle)
{
    struct slate_kfd_svm_notifier *notifier = (struct slate_kfd_svm_notifier *)(uintptr_t)handle;

    WRITE_ONCE(notifier->retired, true);
    mmu_interval_notifier_remove(&notifier->mni);
    slate_kfd_svm_put(notifier);
}

/*
 * Retires a notifier safely while holding slate_kfd_mutex: calling
 * mmu_interval_notifier_remove() synchronously under slate_kfd_mutex would invert
 * lock order against mmap_lock (which holds mmu_notifier invalidation while
 * slate_kfd_mmap takes slate_kfd_mutex). Defer removal to system_unbound_wq.
 */
void slate_xtx_bridge_kfd_svm_notifier_retire(u64 handle)
{
    struct slate_kfd_svm_notifier *notifier = (struct slate_kfd_svm_notifier *)(uintptr_t)handle;

    if (!notifier)
        return;
    WRITE_ONCE(notifier->retired, true);
    llist_add(&notifier->retire, &slate_kfd_retired_notifiers);
    queue_work(system_unbound_wq, &slate_kfd_retire_work);
}

/* ---- SVM VRAM migration (KF11): device-private pages over VRAM */

#ifdef CONFIG_DEVICE_PRIVATE
/*
 * Reserve one PFN interval per device. Populate MEMORY_DEVICE_PRIVATE metadata
 * only for sections reached by migration. PFN base_pfn + n is VRAM page n.
 * Each page stores its SVM buffer slot + 1 in zone_device_data above
 * SLATE_KFD_SVM_SLOT_SHIFT and its index in that buffer below. Rust tracks
 * the number of outstanding pages in each buffer.
 */
#define SLATE_KFD_SVM_SLOT_SHIFT 40

struct slate_kfd_pgmap {
    struct dev_pagemap **sections;
    struct resource *res;
    struct drm_device *drm;
    u64 base_pfn;
    u64 pages;
    u32 index;
    bool live;
};

static struct slate_kfd_pgmap slate_kfd_pgmaps[SLATE_KFD_DEVICES];
static DEFINE_MUTEX(slate_kfd_pgmap_mutex);

/* The pagemap a page of ours belongs to, by its pfn; NULL for anyone else's page. */
static struct slate_kfd_pgmap *slate_kfd_pgmap_of(struct page *page)
{
    unsigned long pfn = page_to_pfn(page);
    u32 i;

    for (i = 0; i < SLATE_KFD_DEVICES; i++) {
        struct slate_kfd_pgmap *map = &slate_kfd_pgmaps[i];

        if (READ_ONCE(map->live) && pfn >= map->base_pfn && pfn < map->base_pfn + map->pages)
            return map;
    }
    return NULL;
}

/* The last reference to a device page went: its buffer has one page fewer out. */
static void slate_kfd_page_free(struct page *page)
{
    struct slate_kfd_pgmap *map = slate_kfd_pgmap_of(page);
    u64 data = (u64)(uintptr_t)page->zone_device_data;

    page->zone_device_data = NULL;
    if (map && data)
        slate_xtx_rust_kfd_svm_page_free(map->index, (u32)(data >> SLATE_KFD_SVM_SLOT_SHIFT) - 1);
}

#ifdef SLATE_XTX_HAVE_PAGEMAP_FOLIO_FREE
static void slate_kfd_folio_free(struct folio *folio)
{
    slate_kfd_page_free(&folio->page);
}
#endif

/* svm_migrate_to_ram: the CPU touched a page in VRAM; Rust migrates its window back. */
static vm_fault_t slate_kfd_migrate_to_ram(struct vm_fault *vmf)
{
    struct slate_kfd_pgmap *map = slate_kfd_pgmap_of(vmf->page);

    if (!map)
        return VM_FAULT_SIGBUS;
    return slate_xtx_rust_kfd_svm_cpu_fault(map->index, (u64)(uintptr_t)vmf, vmf->address, vmf->vma->vm_start,
                                            vmf->vma->vm_end, (u64)(uintptr_t)vmf->vma->vm_mm) ? VM_FAULT_SIGBUS : 0;
}

static const struct dev_pagemap_ops slate_kfd_pgmap_ops = {
#ifdef SLATE_XTX_HAVE_PAGEMAP_FOLIO_FREE
    .folio_free = slate_kfd_folio_free,
#else
    .page_free = slate_kfd_page_free,
#endif
    .migrate_to_ram = slate_kfd_migrate_to_ram,
};

/* Reserve the full aperture so VRAM offsets and the HMM owner stay stable. */
int slate_xtx_bridge_kfd_pgmap_register(u32 index, u64 drm, u64 bytes, u64 *base_pfn)
{
    struct slate_kfd_pgmap *map;
    struct drm_device *device = (struct drm_device *)(uintptr_t)drm;
    struct resource *res;
    int error = 0;

    if (index >= SLATE_KFD_DEVICES || !bytes || !PAGE_ALIGNED(bytes))
        return -EINVAL;
    map = &slate_kfd_pgmaps[index];

    mutex_lock(&slate_kfd_pgmap_mutex);
    if (!map->live) {
        res = request_free_mem_region(&iomem_resource, ALIGN(bytes, 1ULL << PA_SECTION_SHIFT), "slate_xtx_svm");
        if (IS_ERR(res)) {
            error = PTR_ERR(res);
            goto out;
        }

        map->sections = kcalloc(resource_size(res) >> PA_SECTION_SHIFT, sizeof(*map->sections), GFP_KERNEL);
        if (!map->sections) {
            release_mem_region(res->start, resource_size(res));
            error = -ENOMEM;
            goto out;
        }

        map->res = res;
        map->drm = device;
        map->base_pfn = res->start >> PAGE_SHIFT;
        map->pages = bytes >> PAGE_SHIFT;
        map->index = index;
        WRITE_ONCE(map->live, true);
    }
    *base_pfn = map->base_pfn;

out:
    mutex_unlock(&slate_kfd_pgmap_mutex);
    return error;
}

/* Called before taking the mmap lock. The buffer reference pins all installed
 * sections until migration finishes. Keep earlier successes if a later one fails.
 */
static int slate_kfd_prepare_vram(struct slate_kfd_pgmap *map, const u64 *vram, u64 count)
{
    u64 i;
    int error = 0;

    mutex_lock(&slate_kfd_pgmap_mutex);
    if (!map->live) {
        error = -ENODEV;
        goto out;
    }
    for (i = 0; i < count; ++i) {
        u64 section = vram[i] >> PFN_SECTION_SHIFT;
        struct dev_pagemap *pgmap;
        void *mapped;

        if (vram[i] >= map->pages) {
            error = -EINVAL;
            break;
        }
        if (map->sections[section])
            continue;

        pgmap = kzalloc(sizeof(*pgmap), GFP_KERNEL);
        if (!pgmap) {
            error = -ENOMEM;
            break;
        }
        pgmap->type = MEMORY_DEVICE_PRIVATE;
        pgmap->range.start = map->res->start + (section << PA_SECTION_SHIFT);
        pgmap->range.end = pgmap->range.start + (1ULL << PA_SECTION_SHIFT) - 1;
        pgmap->nr_range = 1;
        pgmap->ops = &slate_kfd_pgmap_ops;
        pgmap->owner = map;
        mapped = memremap_pages(pgmap, dev_to_node(map->drm->dev));
        if (IS_ERR(mapped)) {
            error = PTR_ERR(mapped);
            kfree(pgmap);
            break;
        }
        map->sections[section] = pgmap;
    }
out:
    mutex_unlock(&slate_kfd_pgmap_mutex);
    return error;
}

/* svm_migrate_fini: Rust calls this once no page of the device is out any more. */
void slate_xtx_bridge_kfd_pgmap_unregister(u32 index)
{
    struct slate_kfd_pgmap *map;

    if (index >= SLATE_KFD_DEVICES)
        return;
    map = &slate_kfd_pgmaps[index];

    mutex_lock(&slate_kfd_pgmap_mutex);
    if (map->live) {
        unsigned long i;

        WRITE_ONCE(map->live, false);
        for (i = 0; i < (resource_size(map->res) >> PA_SECTION_SHIFT); ++i) {
            if (!map->sections[i])
                continue;
            memunmap_pages(map->sections[i]);
            kfree(map->sections[i]);
        }
        kfree(map->sections);
        map->sections = NULL;
        release_mem_region(map->res->start, resource_size(map->res));
        map->res = NULL;
    }
    mutex_unlock(&slate_kfd_pgmap_mutex);
}

/* HMM's dev_private_owner for a device: its pages come back as they are. */
void *slate_xtx_kfd_pgmap_owner(u32 index)
{
    return index < SLATE_KFD_DEVICES && READ_ONCE(slate_kfd_pgmaps[index].live) ? &slate_kfd_pgmaps[index] : NULL;
}

/* Whether page is one of the device's VRAM pages; if so its buffer slot and index. */
bool slate_xtx_kfd_svm_page_info(u32 index, struct page *page, u32 *slot, u64 *page_index)
{
    struct slate_kfd_pgmap *map = slate_kfd_pgmap_of(page);
    u64 data;

    if (!map || map->index != index || !is_device_private_page(page))
        return false;
    data = (u64)(uintptr_t)page->zone_device_data;
    if (!data)
        return false;
    *slot = (u32)(data >> SLATE_KFD_SVM_SLOT_SHIFT) - 1;
    *page_index = data & ((1ULL << SLATE_KFD_SVM_SLOT_SHIFT) - 1);
    return true;
}

/*
 * One migrate_vma chunk inside a VMA (svm_migrate_vma_to_vram, svm_migrate_vma_to_ram).
 * To VRAM, system pages go to device pages slot's buffer pages first.. (VRAM pages
 * vram[]); absent pages keep the pre-cleared contents. To RAM, our device pages go to fresh pages.
 * Rust copies between collection and finalize. Returns the pages migrated.
 */
static long slate_kfd_migrate_chunk(struct slate_kfd_pgmap *map, struct vm_area_struct *vma, struct page *fault_page,
                                    unsigned long start, unsigned long count, u64 *vram, u32 slot, u64 first,
                                    bool to_vram)
{
    struct migrate_vma migrate = { 0 };
    struct page **copy;
    unsigned long *buffer;
    unsigned long i, used = 0, moved = 0;
    u64 handle;
    int error;

    buffer = kvcalloc(count, 2 * sizeof(unsigned long) + sizeof(struct page *), GFP_KERNEL);
    if (!buffer)
        return -ENOMEM;
    migrate.src = buffer;
    migrate.dst = buffer + count;
    copy = (struct page **)(buffer + 2 * count);
    migrate.vma = vma;
    migrate.start = start;
    migrate.end = start + (count << PAGE_SHIFT);
    migrate.pgmap_owner = map;
    migrate.flags = to_vram ? MIGRATE_VMA_SELECT_SYSTEM : MIGRATE_VMA_SELECT_DEVICE_PRIVATE;
    slate_xtx_migrate_set_fault_page(&migrate, fault_page);

    error = migrate_vma_setup(&migrate);
    if (error)
        goto out;

    for (i = 0; i < count; i++) {
        struct page *source = migrate_pfn_to_page(migrate.src[i]);
        u32 owner_slot;
        u64 owner_index;

        if (!(migrate.src[i] & MIGRATE_PFN_MIGRATE))
            continue;

        if (to_vram) {
            struct page *target = pfn_to_page(map->base_pfn + vram[i]);

            /* A page a CPU fault still holds stays where it is (svm_migrate_copy_to_vram). */
            if (slate_xtx_zone_device_page_busy(target))
                continue;
            slate_xtx_zone_device_page_init(target, map->sections[vram[i] >> PFN_SECTION_SHIFT]);
            target->zone_device_data =
                (void *)(uintptr_t)(((u64)(slot + 1) << SLATE_KFD_SVM_SLOT_SHIFT) | (first + i));
            slate_xtx_rust_kfd_svm_page_get(map->index, slot);
            migrate.dst[i] = slate_xtx_migrate_dst(target);
            /* Keep migrate.src/dst indexed by VA. Compact only the copy
             * list, so holes and zero pages consume no DMA mappings. */
            if (!source || source == ZERO_PAGE(0))
                continue;
            vram[used] = vram[i];
            copy[used] = source;
        } else {
            struct page *target;

            if (!source || !slate_xtx_kfd_svm_page_info(map->index, source, &owner_slot, &owner_index))
                continue;
            target = alloc_page(GFP_HIGHUSER);
            if (!target)
                continue;
            lock_page(target);
            vram[used] = page_to_pfn(source) - map->base_pfn;
            migrate.dst[i] = slate_xtx_migrate_dst(target);
            copy[used] = target;
        }
        used++;
    }

    if (used) {
        handle = slate_xtx_kfd_pages_wrap(map->drm, copy, used);
        error = handle ? slate_xtx_rust_kfd_svm_copy(map->index, vram, used, handle, to_vram) : -ENOMEM;
        if (error == -ENODEV && handle)
            slate_xtx_bridge_pages_free(handle);
        if (error) {
            /* Nothing moves: the targets go back (device pages are freed to Rust). */
            for (i = 0; i < count; i++) {
                struct page *target = migrate_pfn_to_page(migrate.dst[i]);

                if (!target)
                    continue;
                migrate.dst[i] = 0;
                unlock_page(target);
                put_page(target);
            }
        }
    }

    migrate_vma_pages(&migrate);
    for (i = 0; i < count; i++)
        if (migrate.dst[i] && (migrate.src[i] & MIGRATE_PFN_MIGRATE))
            moved++;
    migrate_vma_finalize(&migrate);

out:
    kvfree(buffer);
    return error ? error : (long)moved;
}

/*
 * svm_migrate_ram_to_vram and svm_migrate_vram_to_ram over pages start..+count of an
 * address space: tgid's (0: the caller's), or the faulting VMA's when fault is a
 * struct vm_fault (whose mmap_lock is held). VMA by VMA, so a range across several
 * migrates piece by piece. vram[] holds one VRAM page per page (to VRAM: the targets
 * in slot's buffer from page first; to RAM: scratch). Returns the pages migrated.
 */
long slate_xtx_bridge_kfd_migrate(u32 index, u64 tgid, u64 fault, u64 start, u64 count, u64 *vram, u32 slot,
                                  u64 first, u32 to_vram)
{
    struct vm_fault *vmf = (struct vm_fault *)(uintptr_t)fault;
    struct slate_kfd_pgmap *map;
    struct mm_struct *mm;
    unsigned long address = start, end = start + (count << PAGE_SHIFT);
    long moved = 0;

    if (index >= SLATE_KFD_DEVICES || !READ_ONCE(slate_kfd_pgmaps[index].live))
        return -ENODEV;
    map = &slate_kfd_pgmaps[index];

    if (to_vram) {
        int error = slate_kfd_prepare_vram(map, vram, count);

        if (error)
            return error;
    }

    if (vmf) {
        if (start < vmf->vma->vm_start || end > vmf->vma->vm_end)
            return -EINVAL;
        return slate_kfd_migrate_chunk(map, vmf->vma, vmf->page, start, count, vram, slot, first, to_vram);
    }

    mm = tgid ? slate_xtx_kfd_mm_get(tgid) : (mmget_not_zero(current->mm) ? current->mm : NULL);
    if (!mm)
        return -ESRCH;
    mmap_read_lock(mm);
    while (address < end) {
        struct vm_area_struct *vma = vma_lookup(mm, address);
        unsigned long next, pages;
        long done;

        if (!vma)
            break;
        next = min(vma->vm_end, end);
        pages = (next - address) >> PAGE_SHIFT;
        done = slate_kfd_migrate_chunk(map, vma, NULL, address, pages, vram + ((address - start) >> PAGE_SHIFT),
                                       slot, first + ((address - start) >> PAGE_SHIFT), to_vram);
        if (done < 0) {
            moved = moved ? moved : done;
            break;
        }
        moved += done;
        address = next;
    }
    mmap_read_unlock(mm);
    mmput(mm);
    return moved;
}

#else
/* Without device-private memory the pages stay in system memory (KF11). */
int slate_xtx_bridge_kfd_pgmap_register(u32 index, u64 drm, u64 bytes, u64 *base_pfn)
{
    return -EOPNOTSUPP;
}

void slate_xtx_bridge_kfd_pgmap_unregister(u32 index)
{
}

void *slate_xtx_kfd_pgmap_owner(u32 index)
{
    return NULL;
}

bool slate_xtx_kfd_svm_page_info(u32 index, struct page *page, u32 *slot, u64 *page_index)
{
    return false;
}

long slate_xtx_bridge_kfd_migrate(u32 index, u64 tgid, u64 fault, u64 start, u64 count, u64 *vram, u32 slot,
                                  u64 first, u32 to_vram)
{
    return -EOPNOTSUPP;
}
#endif

/* ---- lookups */

/*
 * ACQUIRE_VM: the DRM file behind fd. It must be a DRM file (its open is drm_open);
 * Rust then checks the drm_device is Slate's. The struct file reference is kept until
 * slate_xtx_bridge_kfd_file_put, so the render-node file outlives the KFD process.
 */
int slate_xtx_bridge_kfd_drm_file_get(u32 fd, u64 *drm, u64 *drm_file, u32 *file_id, u64 *filp)
{
    struct file *file = fget(fd);
    struct drm_file *priv;

    if (!file)
        return -EINVAL;

    if (!file->f_op || file->f_op->open != drm_open || !file->private_data) {
        fput(file);
        return -EINVAL;
    }

    priv = file->private_data;
    if (!priv->minor || !priv->driver_priv) {
        fput(file);
        return -EINVAL;
    }

    *drm = (u64)(uintptr_t)priv->minor->dev;
    *drm_file = (u64)(uintptr_t)priv;
    *file_id = (u32)((u64)(uintptr_t)priv->driver_priv - 1);
    *filp = (u64)(uintptr_t)file;
    return 0;
}

void slate_xtx_bridge_kfd_file_put(u64 filp)
{
    fput((struct file *)(uintptr_t)filp);
}

/* FREE_MEMORY_OF_GPU: the allocation's GEM handle in the acquired file goes; the GEM
 * close callback then gives the buffer back to Rust's memory manager. */
int slate_xtx_bridge_kfd_handle_delete(u64 drm_file, u32 handle)
{
    return drm_gem_handle_delete((struct drm_file *)(uintptr_t)drm_file, handle);
}

/* The render node minor KFD topology names (drm_render_minor). */
u32 slate_xtx_bridge_kfd_render_minor(u64 drm)
{
    struct drm_device *device = (struct drm_device *)(uintptr_t)drm;

    return device && device->render ? (u32)device->render->index : 0;
}

void slate_xtx_bridge_kfd_pci_facts(u64 pdev, struct slate_kfd_pci *out)
{
    struct pci_dev *device = (struct pci_dev *)(uintptr_t)pdev;

    out->devfn = device->devfn;
    out->bus = device->bus->number;
    out->domain = pci_domain_nr(device->bus);
    out->vendor = device->vendor;
    out->device = device->device;
    out->subsystem_vendor = device->subsystem_vendor;
    out->subsystem_device = device->subsystem_device;
    out->revision = device->revision;
    {
        u16 control = 0;

        pcie_capability_read_word(device, PCI_EXP_DEVCTL2, &control);
        out->atomics = !!(control & PCI_EXP_DEVCTL2_ATOMIC_REQ);
    }
}

/* SMBIOS type 17 as kfd_topology.c find_system_memory reads it. */
struct slate_kfd_dmi_mem_device {
    struct dmi_header header;
    u16 physical_handle;
    u16 error_handle;
    u16 total_width;
    u16 data_width;
    u16 size;
    u8 form_factor;
    u8 device_set;
    u8 device_locator;
    u8 bank_locator;
    u8 memory_type;
    u16 type_detail;
    u16 speed;
} __packed;

static void slate_kfd_dmi_memory(const struct dmi_header *header, void *private)
{
    const struct slate_kfd_dmi_mem_device *memdev = (const void *)header;
    struct slate_kfd_cpu *out = private;

    if (header->type != DMI_ENTRY_MEM_DEVICE || header->length < sizeof(*memdev))
        return;

    if (memdev->total_width != 0xFFFF && memdev->total_width != 0)
        out->mem_width = memdev->total_width;
    if (memdev->speed != 0)
        out->mem_clock_mhz = memdev->speed;
}

/* kfd_create_vcrat_image_cpu's CRAT header: the DSDT's OEM id, table id and revision,
 * copied as they are (zero without ACPI). */
static void slate_kfd_acpi_oem(struct slate_kfd_cpu *out)
{
#ifdef CONFIG_ACPI
    struct acpi_table_header *table;

    if (ACPI_FAILURE(acpi_get_table("DSDT", 0, &table)))
        return;
    memcpy(&out->oem_id, table->oem_id, sizeof(table->oem_id));
    memcpy(&out->oem_table_id, table->oem_table_id, sizeof(table->oem_table_id));
    out->oem_revision = table->revision;
    acpi_put_table(table);
#endif
}

/* kfd_create_vcrat_image_cpu's inputs: CPUs, RAM, the CPU clock and the DMI memory. */
void slate_xtx_bridge_kfd_cpu_facts(struct slate_kfd_cpu *out)
{
    struct sysinfo info;

    si_meminfo(&info);
    out->cores = num_online_cpus();
    out->ram_bytes = (u64)info.totalram * info.mem_unit;
    out->max_clock_mhz = cpufreq_quick_get_max(0) / 1000;
    dmi_walk(slate_kfd_dmi_memory, out);
    slate_kfd_acpi_oem(out);
}
