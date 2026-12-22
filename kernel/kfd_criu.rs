//! Module: slate_xtx_kernel::kfd::criu
//! Purpose: checkpoint and restore of KFD processes (KF13): the five CRIU operations,
//! the ptrace and capability gate, and the restore steps RESUME finishes.
//! Created: 2026-12-10
//! Ported from: kfd_chardev.c (kfd_ioctl_criu, criu_*), kfd_process_queue_manager.c,
//! kfd_events.c and kfd_svm.c (their CRIU halves), Linux 7.4-rc6.
//! Architecture: a child of kernel/kfd.rs. State is gathered under the KFD lock into
//! kernel buffers and copied out after it; dma-buf fds are installed only on success.
//! Userptr buffers, queues and SVM ranges need the restored memory, so RESTORE keeps
//! their records and RESUME (from the CRIU process) makes them on the target's mm.

use slate_xtx::device::probe::with_user_queues;
use slate_xtx::error::{Error, Result};
use slate_xtx::kfd::criu::{
    self as layout, BoBucket, BoPriv, Counts, CriuArgs, Cursor, DeviceBucket, EventPriv, QueuePriv, SvmPriv,
    BO_BUCKET_BYTES, BO_PRIV_BYTES, DEVICE_BUCKET_BYTES, DEVICE_PRIV_BYTES, EVENT_PRIV_BYTES, INVALID_FD,
    PROCESS_PRIV_BYTES, QUEUE_PRIV_BYTES, SVM_PRIV_BYTES,
};
use slate_xtx::kfd::debug as dbg;
use slate_xtx::kfd::events;
use slate_xtx::kfd::mqd::{COMPUTE_MQD_BYTES, SDMA_MQD_BYTES};
use slate_xtx::kfd::process::{self, Allocation, ProcessQueue, DOORBELL_SLICE_BYTES, MAX_ALLOCATIONS};
use slate_xtx::kfd::smi;
use slate_xtx::kfd::smi::COMM_BYTES;
use slate_xtx::kfd::svm::{self as svm_table, SvmTable};
use slate_xtx::kfd::topology;
use slate_xtx::memory::bridge::UserBridge;
use slate_xtx::uapi::kfd::{alloc_flags, mmap_gpu_id, QueueArgs, QueueKind, MMAP_TYPE_DOORBELL, MMAP_TYPE_MMIO};

use super::{
    adopt_pinned, bind_locked, debug, device_by_gpu_id, ensure_doorbells, event_page, pin_mmio, queue_shape,
    remap_queue, set_event_page, status, userptr, with_kfd, Bound, KfdState, NoPage, PageSlots, ProcessRef, RenderFile,
    GPU_PAGE_BYTES, MES_GWS_REVISION, MES_REVISION_MASK,
};
use crate::memory::{with_memory, KernelSlice, KernelUser};
use crate::with_device;
use crate::{
    slate_xtx_bridge_kfd_checkpoint_capable, slate_xtx_bridge_kfd_criu_dmabuf, slate_xtx_bridge_kfd_fd_commit,
    slate_xtx_bridge_kfd_pid_lookup, slate_xtx_bridge_kfd_task_pid, slate_xtx_bridge_kfd_traced_by_current,
};

/// DRM_RDWR (O_RDWR): the dma-buf of a writable buffer is opened read-write.
const DMABUF_READ_WRITE: u32 = 0o2;
const DMABUF_READ_ONLY: u32 = 0;
/// Bits in one word of the restore's handle bitmap.
const BITMAP_WORD_BITS: usize = u64::BITS as usize;

/// One process's CRIU state.
pub(super) struct CriuState {
    /// PROCESS_INFO paused the queues (queues_paused); UNPAUSE brings them back.
    paused: bool,
    /// What RESTORE left for RESUME.
    restore: Option<Restored>,
}

impl CriuState {
    pub(super) const EMPTY: CriuState = CriuState { paused: false, restore: None };
}

/// RESTORE's copies of the private data and BO buckets, kept until RESUME.
struct Restored {
    priv_data: KernelSlice<u8>,
    buckets: KernelSlice<u8>,
    num_bos: usize,
    num_objects: u32,
    /// Where the BO records and the object records start in the private data.
    bo_offset: usize,
    objects_offset: usize,
}

/// kfd_ioctl's CRIU exception: the caller ptraces the process's lead thread.
pub(super) fn traced_by_caller(tgid: u64) -> bool {
    // SAFETY: looks the task up by its global pid and drops the reference.
    unsafe { slate_xtx_bridge_kfd_traced_by_current(tgid) != 0 }
}

/// KFD_IOC_FLAG_CHECKPOINT_RESTORE: CAP_CHECKPOINT_RESTORE or CAP_SYS_ADMIN.
pub(super) fn caller_may_checkpoint() -> bool {
    // SAFETY: a capability check of the caller.
    unsafe { slate_xtx_bridge_kfd_checkpoint_capable() != 0 }
}

/// kfd_ioctl_criu.
pub(super) fn criu_ioctl(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let args = CriuArgs::parse(arg)?;
    match args.op {
        layout::OP_PROCESS_INFO => process_info(process, arg),
        layout::OP_CHECKPOINT => checkpoint(process, &args),
        layout::OP_UNPAUSE => unpause(process),
        layout::OP_RESTORE => restore(process, &args),
        layout::OP_RESUME => resume(&args),
        _ => Err(Error::InvalidArgument),
    }
}

// ---- pause

/// kfd_process_evict_queues (with its trigger) and kfd_process_restore_queues for CRIU:
/// the user-queue table keeps the process's KFD queues off MES while it is paused, and
/// SMI readers hear of both. A process with no render-node file has no queues to pause.
fn set_paused_locked(kfd: &mut KfdState, process: ProcessRef, pause: Option<u32>) -> Result<()> {
    let bound = match process.bound_any(kfd) {
        Ok(bound) => bound,
        Err(Error::NoProcess) | Err(Error::InvalidArgument) => return Ok(()),
        Err(error) => return Err(error),
    };
    let file = bound.file.0;
    super::criu_queues_line(bound.index, bound.file, pause);

    let mut defer_resume = false;
    let result = {
        let _hmm = if pause.is_some() { None } else { Some(super::HmmReadGuard::lock(bound.index)) };
        let stale = pause.is_none() && crate::userq::is_svm_stale(bound.index, bound.file);
        with_device(bound.index, |bridge, device| {
            with_user_queues(bridge, device, |hw, s, userq, _, _| {
                if pause.is_some() {
                    userq.kfd_pause(hw, s, file)
                } else {
                    if stale {
                        if let Some(process) = userq.process_mut(file) {
                            process.restore_pending = true;
                            let _ = process.eviction.signal();
                            defer_resume = true;
                        }
                    }
                    userq.kfd_unpause(hw, s, file)
                }
            })
        })
        .ok_or(Error::NoDevice)?
        .and_then(|result| result)
    };
    if defer_resume {
        crate::userq::sync_armed(bound.index, bound.file);
        crate::userq::arm_resume(bound.index, 0);
    }
    result
}

/// criu_process_info: the queues are paused once (UNPAUSE restores them once), then the
/// counts and the lead thread's pid in its own namespace are reported.
#[inline(never)]
fn process_info(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let slot = process.slot;
    let (counts, tgid) = with_kfd(|kfd| -> Result<(Counts, u64)> {
        let entry = kfd.processes.get(slot, process.generation).ok_or(Error::BadFile)?;
        let tgid = entry.tgid;
        if entry.pdd.is_none() {
            return Err(Error::NoDevice);
        }

        let paused_here = !kfd.criu[slot].paused;
        if paused_here {
            set_paused_locked(kfd, process, Some(smi::EVICTION_CRIU_CHECKPOINT))?;
            kfd.criu[slot].paused = true;
        }
        match counts(kfd, process) {
            Ok(counts) => Ok((counts, tgid)),
            Err(error) => {
                if paused_here {
                    let _ = set_paused_locked(kfd, process, None);
                    kfd.criu[slot].paused = false;
                }
                Err(error)
            }
        }
    })?;

    // SAFETY: looks the task up by its global pid and drops the reference.
    let pid = unsafe { slate_xtx_bridge_kfd_task_pid(tgid) };
    CriuArgs::write_info(arg, &counts, pid)
}

/// criu_unpause: only after PROCESS_INFO paused the queues.
#[inline(never)]
fn unpause(process: ProcessRef) -> Result<()> {
    with_kfd(|kfd| {
        kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
        if !kfd.criu[process.slot].paused {
            return Err(Error::InvalidArgument);
        }
        set_paused_locked(kfd, process, None)?;
        kfd.criu[process.slot].paused = false;
        Ok(())
    })
}

/// The MQD image size of a queue's engine.
fn mqd_size_of(kind: QueueKind) -> u32 {
    match kind {
        QueueKind::Compute => COMPUTE_MQD_BYTES,
        _ => SDMA_MQD_BYTES,
    }
}

/// criu_get_process_object_info: one device, every allocation, every queue with its
/// MQD (GFX 11 records no control stack), every event but the reserved id, every range.
fn counts(kfd: &KfdState, process: ProcessRef) -> Result<Counts> {
    let slot = process.slot;
    let mut counts = Counts { devices: layout::DEVICES as u32, ..Counts::default() };

    counts.bos =
        kfd.allocations[slot].as_ref().map_or(0, |table| table.iter().filter(|entry| entry.used).count()) as u32;
    for queue in kfd.queues[slot].entries.iter().filter(|queue| queue.used) {
        if queue.kind == QueueKind::SdmaXgmi {
            return Err(Error::NotSupported);
        }
        counts.queues += 1;
        counts.queue_bytes += layout::queue_record_bytes(mqd_size_of(queue.kind), 0);
    }
    counts.events = kfd.events[slot].as_ref().map_or(0, |table| events::checkpointed(table).count()) as u32;
    counts.svm_ranges =
        kfd.svm[slot].as_ref().map_or(0, |table| table.iter().take_while(|range| range.used).count()) as u32;
    Ok(counts)
}

// ---- dma-buf fds

/// A dma-buf fd reserved but not installed yet.
#[derive(Clone, Copy, Default)]
struct ReservedFd {
    fd: u32,
    file: u64,
}

/// The fds one operation reserved; commit installs them all or drops them all.
struct Fds {
    slots: KernelSlice<ReservedFd>,
    count: usize,
}

impl Fds {
    fn new(capacity: usize) -> Result<Fds> {
        Ok(Fds { slots: KernelSlice::new(capacity.max(1))?, count: 0 })
    }

    /// criu_get_prime_handle for the buffer behind a GEM handle of the render file.
    fn reserve(&mut self, drm_file: u64, handle: u32, flags: u32) -> Result<u32> {
        let slot = self.slots.get_mut(self.count).ok_or(Error::InvalidArgument)?;
        let mut file = 0;
        // SAFETY: drm_file is held by the process; the bridge keeps the dma-buf on file.
        let fd = unsafe { slate_xtx_bridge_kfd_criu_dmabuf(drm_file, handle, flags, &mut file) };
        status(fd)?;
        *slot = ReservedFd { fd: fd as u32, file };
        self.count += 1;
        Ok(fd as u32)
    }

    /// commit_files.
    fn commit(self, install: bool) {
        for reserved in self.slots.iter().take(self.count) {
            // SAFETY: each fd and file was reserved above and is handed over once.
            unsafe { slate_xtx_bridge_kfd_fd_commit(reserved.fd, reserved.file, install as u32) };
        }
    }
}

// ---- checkpoint

/// criu_checkpoint: the paused process with the counts PROCESS_INFO reported. Buffer
/// records come last so their fds are the last thing that can fail.
#[inline(never)]
fn checkpoint(process: ProcessRef, args: &CriuArgs) -> Result<()> {
    if args.devices == 0 || args.bos == 0 || args.priv_data == 0 {
        return Err(Error::InvalidArgument);
    }
    let size = usize::try_from(args.priv_data_size).map_err(|_| Error::InvalidArgument)?;
    let bucket_bytes = args.num_bos as usize * BO_BUCKET_BYTES;
    let mut priv_data = KernelSlice::<u8>::new(size.max(1))?;
    let mut buckets = KernelSlice::<u8>::new(bucket_bytes.max(1))?;
    let mut device = [0u8; DEVICE_BUCKET_BYTES];
    let mut fds = Fds::new(args.num_bos as usize)?;

    let gathered = with_kfd(|kfd| {
        let out = Out { priv_data: &mut priv_data[..size], buckets: &mut buckets[..bucket_bytes], device: &mut device };
        gather(kfd, process, args, out, &mut fds)
    });

    let copied = gathered.and_then(|()| {
        KernelUser.copy_to_user(args.devices, &device)?;
        if bucket_bytes > 0 {
            KernelUser.copy_to_user(args.bos, &buckets[..bucket_bytes])?;
        }
        KernelUser.copy_to_user(args.priv_data, &priv_data[..size])
    });
    fds.commit(copied.is_ok());
    copied
}

/// Where a checkpoint writes.
struct Out<'a> {
    priv_data: &'a mut [u8],
    buckets: &'a mut [u8],
    device: &'a mut [u8; DEVICE_BUCKET_BYTES],
}

#[inline(never)]
fn gather(kfd: &mut KfdState, process: ProcessRef, args: &CriuArgs, out: Out, fds: &mut Fds) -> Result<()> {
    kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
    if !kfd.criu[process.slot].paused {
        return Err(Error::InvalidArgument);
    }
    let counts = counts(kfd, process)?;
    if !counts.matches(args) {
        return Err(Error::InvalidArgument);
    }

    let pdd = *process.pdd(kfd).map_err(|_| Error::NoDevice)?;
    let device_gpu_id = kfd.devices.get(pdd.device).and_then(Option::as_ref).ok_or(Error::NoDevice)?.gpu_id;
    layout::write_process(&mut out.priv_data[..PROCESS_PRIV_BYTES])?;
    DeviceBucket { user_gpu_id: pdd.gpu_id, actual_gpu_id: device_gpu_id, drm_fd: 0 }.write(out.device)?;

    // The device record is reserved and zero; the BO records follow it.
    let bo_offset = counts.bo_priv_offset();
    let mut offset = bo_offset + counts.bos as usize * BO_PRIV_BYTES;
    offset = checkpoint_queues(kfd, process, pdd.gpu_id, out.priv_data, offset)?;
    offset = checkpoint_events(kfd, process, out.priv_data, offset)?;
    offset = checkpoint_svm(kfd, process, pdd.gpu_id, out.priv_data, offset)?;
    if offset != out.priv_data.len() {
        return Err(Error::InvalidArgument);
    }

    let ids = (pdd.gpu_id, device_gpu_id);
    checkpoint_bos(kfd, process, ids, out.buckets, &mut out.priv_data[bo_offset..], fds)
}

/// kfd_criu_checkpoint_queues: each queue's properties and its MQD image, read while it
/// is off MES.
#[inline(never)]
fn checkpoint_queues(
    kfd: &mut KfdState,
    process: ProcessRef,
    gpu_id: u32,
    out: &mut [u8],
    mut offset: usize,
) -> Result<usize> {
    if kfd.queues[process.slot].count() == 0 {
        return Ok(offset);
    }
    let bound = process.bound_any(kfd)?;

    for index in 0..kfd.queues[process.slot].entries.len() {
        let queue = kfd.queues[process.slot].entries[index];
        if !queue.used {
            continue;
        }
        let mqd_size = mqd_size_of(queue.kind);
        let end = offset + layout::queue_record_bytes(mqd_size, 0) as usize;
        let record = out.get_mut(offset..end).ok_or(Error::InvalidArgument)?;
        let shape = queue.shape;
        let entry = QueuePriv {
            q_address: shape.ring_base,
            q_size: shape.ring_size,
            read_ptr_addr: shape.read_ptr,
            write_ptr_addr: shape.write_ptr,
            doorbell_off: 0,
            eop_ring_buffer_address: shape.eop_address,
            ctx_save_restore_area_address: shape.ctx_save_restore_address,
            gpu_id,
            queue_type: layout::queue_type_of(queue.kind),
            format: if shape.aql { layout::QUEUE_FORMAT_AQL } else { layout::QUEUE_FORMAT_PM4 },
            q_id: queue.queue_id,
            priority: shape.priority,
            q_percent: shape.percent,
            doorbell_id: queue.doorbell_id,
            gws: queue.gws as u32,
            sdma_id: queue.sdma.map_or(0, |(engine, sdma_queue)| process::SdmaSlots::id_of(engine, sdma_queue)),
            eop_ring_buffer_size: shape.eop_size as u32,
            ctx_save_restore_area_size: shape.ctx_save_restore_size,
            ctl_stack_size: 0,
            mqd_size,
        };
        entry.write(record)?;

        let image = &mut record[QUEUE_PRIV_BYTES..];
        with_device(bound.index, |bridge, device| {
            with_user_queues(bridge, device, |hw, _, userq, _, _| {
                userq.kfd_checkpoint_mqd(hw, bound.file.0, queue.userq_id, image)
            })
        })
        .ok_or(Error::NoDevice)?
        .and_then(|result| result)?;
        offset = end;
    }
    Ok(offset)
}

/// kfd_criu_checkpoint_events: the event page's handle travels with the first event.
fn checkpoint_events(kfd: &mut KfdState, process: ProcessRef, out: &mut [u8], mut offset: usize) -> Result<usize> {
    let page = kfd.event_states[process.slot].page_handle;
    let Some(table) = kfd.events[process.slot].as_ref() else {
        return Ok(offset);
    };

    let mut first = true;
    for (id, event) in events::checkpointed(table) {
        let end = offset + EVENT_PRIV_BYTES;
        let record = out.get_mut(offset..end).ok_or(Error::InvalidArgument)?;
        let exception = event.event_type == slate_xtx::uapi::kfd::EVENT_MEMORY
            || event.event_type == slate_xtx::uapi::kfd::EVENT_HW_EXCEPTION;
        let entry = EventPriv {
            user_handle: if first { page.unwrap_or(0) } else { 0 },
            event_id: id,
            auto_reset: event.auto_reset,
            event_type: event.event_type,
            signaled: event.signaled,
            data: if exception { event.data } else { [0; events::EXCEPTION_DATA_BYTES] },
        };
        entry.write(record)?;
        first = false;
        offset = end;
    }
    Ok(offset)
}

/// kfd_criu_checkpoint_svm: each range with what get_attr reports for it.
fn checkpoint_svm(
    kfd: &mut KfdState,
    process: ProcessRef,
    gpu_id: u32,
    out: &mut [u8],
    mut offset: usize,
) -> Result<usize> {
    let Some(table) = kfd.svm[process.slot].as_mut() else {
        return Ok(offset);
    };

    let count = table.iter().take_while(|range| range.used).count();
    for index in 0..count {
        let range = table[index];
        let mut entry = SvmPriv::query(range.start, range.pages(), gpu_id);
        SvmTable { ranges: &mut table[..] }.get_attr(range.start, range.pages(), gpu_id, &mut entry.attrs)?;
        let end = offset + SVM_PRIV_BYTES;
        entry.write(out.get_mut(offset..end).ok_or(Error::InvalidArgument)?)?;
        offset = end;
    }
    Ok(offset)
}

/// criu_checkpoint_bos: every allocation, VRAM and GTT ones with a dma-buf fd for the
/// plugin to copy their contents through. ids: the process's and the device's GPU id.
fn checkpoint_bos(
    kfd: &mut KfdState,
    process: ProcessRef,
    ids: (u32, u32),
    buckets: &mut [u8],
    privs: &mut [u8],
    fds: &mut Fds,
) -> Result<()> {
    let (gpu_id, device_gpu_id) = ids;
    let Some(table) = kfd.allocations[process.slot].as_ref() else {
        return Ok(());
    };
    let pdd = kfd.processes.processes[process.slot].pdd.ok_or(Error::NoDevice)?;

    for (done, (index, entry)) in table.iter().enumerate().filter(|(_, entry)| entry.used).enumerate() {
        let flags = entry.flags;
        let offset = if flags & alloc_flags::DOORBELL != 0 {
            MMAP_TYPE_DOORBELL | mmap_gpu_id(device_gpu_id)
        } else if flags & alloc_flags::MMIO_REMAP != 0 {
            MMAP_TYPE_MMIO | mmap_gpu_id(device_gpu_id)
        } else {
            let found = with_memory(pdd.device, |state| state.manager.kfd_mmap_offset(&mut state.bridge, entry.bo))
                .ok_or(Error::NoDevice)?;
            // A userptr buffer's render-node offset is never used to find it.
            if flags & alloc_flags::USERPTR != 0 {
                found.unwrap_or(0)
            } else {
                found?
            }
        };

        let mut bucket = BoBucket {
            addr: entry.va,
            size: entry.size.next_multiple_of(GPU_PAGE_BYTES),
            offset,
            restored_offset: 0,
            gpu_id,
            alloc_flags: flags,
            dmabuf_fd: INVALID_FD,
        };
        if bucket.has_dmabuf() {
            let access = if flags & alloc_flags::WRITABLE != 0 { DMABUF_READ_WRITE } else { DMABUF_READ_ONLY };
            bucket.dmabuf_fd = fds.reserve(pdd.drm_file, entry.gem_handle, access)?;
        }
        let record = BoPriv {
            user_addr: entry.user_addr,
            idr_handle: index as u32,
            mapped_gpu_id: if entry.mapped { gpu_id } else { 0 },
        };

        let bucket_out = buckets.get_mut(done * BO_BUCKET_BYTES..).ok_or(Error::InvalidArgument)?;
        bucket.write(bucket_out)?;
        record.write(privs.get_mut(done * BO_PRIV_BYTES..).ok_or(Error::InvalidArgument)?)?;
    }
    Ok(())
}

// ---- restore

/// criu_restore, run by the restored process on its fresh KFD file: the process and
/// device records, the buffers (but userptrs), the events, and checks of the queue and
/// SVM records RESUME applies. The queues stay paused until RESUME.
#[inline(never)]
fn restore(process: ProcessRef, args: &CriuArgs) -> Result<()> {
    let missing_bos = args.num_bos > 0 && args.bos == 0;
    if missing_bos || args.devices == 0 || args.priv_data == 0 || args.priv_data_size == 0 || args.num_devices == 0 {
        return Err(Error::InvalidArgument);
    }
    if args.num_devices as usize != layout::DEVICES {
        return Err(Error::InvalidArgument);
    }

    let size = usize::try_from(args.priv_data_size).map_err(|_| Error::InvalidArgument)?;
    let num_bos = args.num_bos as usize;
    let bucket_bytes = num_bos * BO_BUCKET_BYTES;
    let mut priv_data = KernelSlice::<u8>::new(size)?;
    let mut buckets = KernelSlice::<u8>::new(bucket_bytes.max(1))?;
    let mut device = [0u8; DEVICE_BUCKET_BYTES];
    KernelUser.copy_from_user(args.priv_data, &mut priv_data[..size])?;
    if bucket_bytes > 0 {
        KernelUser.copy_from_user(args.bos, &mut buckets[..bucket_bytes])?;
    }
    KernelUser.copy_from_user(args.devices, &mut device)?;
    let mut fds = Fds::new(num_bos)?;
    let mut seen = KernelSlice::<u64>::new(MAX_ALLOCATIONS / BITMAP_WORD_BITS)?;

    let restored = with_kfd(|kfd| {
        let input =
            RestoreInput { priv_data: &priv_data[..size], buckets: &mut buckets[..bucket_bytes], device: &device };
        restore_locked(kfd, process, args, input, &mut fds, &mut seen)
    });
    let copied = restored.and_then(|objects_offset| {
        if bucket_bytes > 0 {
            KernelUser.copy_to_user(args.bos, &buckets[..bucket_bytes])?;
        }
        Ok(objects_offset)
    });
    fds.commit(copied.is_ok());
    let objects_offset = copied?;

    let bo_offset = PROCESS_PRIV_BYTES + layout::DEVICES * DEVICE_PRIV_BYTES;
    let kept = Restored { priv_data, buckets, num_bos, num_objects: args.num_objects, bo_offset, objects_offset };
    with_kfd(|kfd| {
        if kfd.processes.get(process.slot, process.generation).is_some() {
            kfd.criu[process.slot].restore = Some(kept);
        }
    });
    Ok(())
}

/// What a restore reads (the buckets also get the restored offsets and fds).
struct RestoreInput<'a> {
    priv_data: &'a [u8],
    buckets: &'a mut [u8],
    device: &'a [u8; DEVICE_BUCKET_BYTES],
}

/// The restore under the KFD lock. Returns where the object records start.
#[inline(never)]
fn restore_locked(
    kfd: &mut KfdState,
    process: ProcessRef,
    args: &CriuArgs,
    input: RestoreInput,
    fds: &mut Fds,
    seen: &mut [u64],
) -> Result<usize> {
    kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
    if kfd.criu[process.slot].restore.is_some() {
        return Err(Error::Busy);
    }

    let data = input.priv_data;
    let mut cursor = Cursor::new(data.len());
    let at = cursor.take(PROCESS_PRIV_BYTES)?;
    layout::check_process(&data[at..at + PROCESS_PRIV_BYTES])?;

    // criu_restore_devices; the device records are reserved and not read.
    restore_device(kfd, process, &DeviceBucket::read(input.device)?)?;
    cursor.take(layout::DEVICES * DEVICE_PRIV_BYTES)?;

    let num_bos = args.num_bos as usize;
    let bo_offset = cursor.take(num_bos * BO_PRIV_BYTES)?;
    restore_bos(kfd, process, input.buckets, &data[bo_offset..bo_offset + num_bos * BO_PRIV_BYTES], fds, seen)?;

    let objects_offset = cursor.offset;
    for _ in 0..args.num_objects {
        match layout::object_type(data, &cursor)? {
            layout::OBJECT_QUEUE => check_queue(kfd, process, data, &mut cursor)?,
            layout::OBJECT_EVENT => restore_event(kfd, process, data, &mut cursor)?,
            layout::OBJECT_SVM_RANGE => check_svm(kfd, process, data, &mut cursor)?,
            _ => return Err(Error::InvalidArgument),
        }
    }
    if !cursor.at_end() {
        return Err(Error::InvalidArgument);
    }
    Ok(objects_offset)
}

/// criu_restore_devices for the one device: the plugin's render-node file becomes the
/// process's VM, the process keeps the GPU id it had, and its queues start paused.
fn restore_device(kfd: &mut KfdState, process: ProcessRef, bucket: &DeviceBucket) -> Result<()> {
    if bucket.user_gpu_id == 0 {
        return Err(Error::InvalidArgument);
    }
    let entry = kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
    if entry.pdd.is_some_and(|pdd| pdd.file.is_some()) {
        return Err(Error::InvalidArgument);
    }
    device_by_gpu_id(kfd, bucket.actual_gpu_id).ok_or(Error::InvalidArgument)?;

    let render = RenderFile::get(bucket.drm_fd).map_err(|_| Error::InvalidArgument)?;
    match bind_locked(kfd, process, bucket.actual_gpu_id, &render) {
        Ok(true) => {}
        _ => {
            render.put();
            return Err(Error::InvalidArgument);
        }
    }

    process.pdd(kfd)?.gpu_id = bucket.user_gpu_id;
    let bound = process.bound_any(kfd)?;
    ensure_doorbells(kfd, process, &bound)?;
    set_paused_locked(kfd, process, Some(smi::EVICTION_CRIU_RESTORE))
}

/// criu_restore_bos: the records are checked first (unique handles inside the table,
/// this GPU), then each buffer is made, mapped and exported. Userptr buffers wait for
/// RESUME, when the restored address space has their pages.
fn restore_bos(
    kfd: &mut KfdState,
    process: ProcessRef,
    buckets: &mut [u8],
    privs: &[u8],
    fds: &mut Fds,
    seen: &mut [u64],
) -> Result<()> {
    let count = buckets.len() / BO_BUCKET_BYTES;
    if count == 0 {
        return Ok(());
    }
    let bound = process.bound_any(kfd)?;
    let table = kfd.allocations[process.slot].as_ref().ok_or(Error::NoProcess)?;

    seen.fill(0);
    for index in 0..count {
        let bucket = BoBucket::read(&buckets[index * BO_BUCKET_BYTES..])?;
        let record = BoPriv::read(&privs[index * BO_PRIV_BYTES..])?;
        let handle = record.idr_handle as usize;
        let (word, bit) = (handle / BITMAP_WORD_BITS, 1u64 << (handle % BITMAP_WORD_BITS));
        if handle >= MAX_ALLOCATIONS || seen[word] & bit != 0 || table[handle].used {
            return Err(Error::InvalidArgument);
        }
        seen[word] |= bit;
        if bucket.gpu_id != bound.gpu_id || (record.mapped_gpu_id != 0 && record.mapped_gpu_id != bound.gpu_id) {
            return Err(Error::InvalidArgument);
        }
    }

    for index in 0..count {
        let mut bucket = BoBucket::read(&buckets[index * BO_BUCKET_BYTES..])?;
        let record = BoPriv::read(&privs[index * BO_PRIV_BYTES..])?;
        if bucket.is_userptr() {
            bucket.restored_offset = 0;
            bucket.dmabuf_fd = INVALID_FD;
        } else {
            restore_bo(kfd, process, &bound, &mut bucket, &record, fds)?;
        }
        bucket.write(&mut buckets[index * BO_BUCKET_BYTES..])?;
    }
    Ok(())
}

/// criu_restore_memory_of_gpu and criu_restore_bo for one buffer.
#[inline(never)]
fn restore_bo(
    kfd: &mut KfdState,
    process: ProcessRef,
    bound: &Bound,
    bucket: &mut BoBucket,
    record: &BoPriv,
    fds: &mut Fds,
) -> Result<()> {
    let flags = bucket.alloc_flags;
    let (bo, gem_handle, offset) = if flags & alloc_flags::DOORBELL != 0 {
        if bucket.size != DOORBELL_SLICE_BYTES {
            return Err(Error::InvalidArgument);
        }
        let doorbells = ensure_doorbells(kfd, process, bound)?;
        (doorbells.bo, doorbells.gem_handle, MMAP_TYPE_DOORBELL | mmap_gpu_id(bound.device_gpu_id))
    } else if flags & alloc_flags::MMIO_REMAP != 0 {
        if bucket.size != GPU_PAGE_BYTES {
            return Err(Error::InvalidArgument);
        }
        let device = kfd.devices[bound.index].as_ref().ok_or(Error::NoDevice)?;
        let pinned = pin_mmio(device.drm, device.pdev)?;
        let (bo, handle) = adopt_pinned(bound, pinned)?;
        (bo, handle, MMAP_TYPE_MMIO | mmap_gpu_id(bound.device_gpu_id))
    } else {
        let plan = process::gem_plan(flags)?;
        let (bo, pending, offset) = with_memory(bound.index, |state| {
            let bytes = super::buffer_size(flags, bucket.size)?;
            state.manager.kfd_create(&mut state.bridge, &mut state.fences, bound.file, bytes, plan.domain, plan.flags)
        })
        .ok_or(Error::NoDevice)??;
        (bo, pending.publish(&mut KernelUser)?, offset)
    };

    let index = record.idr_handle as usize;
    let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
    table[index] =
        Allocation { used: true, bo, gem_handle, va: bucket.addr, size: bucket.size, flags, ..Allocation::default() };
    if flags & alloc_flags::VRAM != 0 {
        super::proc_files::vram_changed(process.slot, bucket.size, true);
    }
    bucket.restored_offset = offset;

    if record.mapped_gpu_id != 0 {
        map_entry(kfd, process, bound, index)?;
    }
    bucket.dmabuf_fd =
        if bucket.has_dmabuf() { fds.reserve(bound.drm_file, gem_handle, DMABUF_READ_WRITE)? } else { INVALID_FD };
    Ok(())
}

/// amdgpu_amdkfd_gpuvm_map_memory_to_gpu for a restored allocation.
fn map_entry(kfd: &mut KfdState, process: ProcessRef, bound: &Bound, index: usize) -> Result<()> {
    let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
    let entry = table.get_mut(index).filter(|entry| entry.used).ok_or(Error::InvalidArgument)?;
    let held = *entry;

    with_memory(bound.index, |state| super::map_allocation(state, bound.file, &held, true))
        .ok_or(Error::NoDevice)??;
    entry.mapped = true;
    Ok(())
}

/// kfd_criu_restore_queue's checks; the queue itself is made at RESUME.
fn check_queue(kfd: &mut KfdState, process: ProcessRef, data: &[u8], cursor: &mut Cursor) -> Result<()> {
    let at = cursor.take(QUEUE_PRIV_BYTES)?;
    let record = QueuePriv::read(&data[at..at + QUEUE_PRIV_BYTES])?;
    let bound = process.bound_any(kfd)?;
    let active_cu = kfd.devices[bound.index].as_ref().ok_or(Error::NoDevice)?.facts.active_cu;
    let (kind, _) = record.kind()?;
    let ctl_stack_size = topology::cwsr_sizes(active_cu).ctl_stack_size;

    record.check(bound.gpu_id, mqd_size_of(kind), ctl_stack_size)?;
    cursor.take(usize::try_from(record.extra_bytes()).map_err(|_| Error::InvalidArgument)?)?;
    Ok(())
}

/// kfd_criu_restore_event: the first event brings the event page back.
fn restore_event(kfd: &mut KfdState, process: ProcessRef, data: &[u8], cursor: &mut Cursor) -> Result<()> {
    let at = cursor.take(EVENT_PRIV_BYTES)?;
    let record = EventPriv::read(&data[at..at + EVENT_PRIV_BYTES])?;
    if record.user_handle != 0 {
        set_event_page(kfd, process, record.user_handle)?;
    }

    let page = event_page(kfd, process);
    let (table, state) = (kfd.events[process.slot].as_mut(), &mut kfd.event_states[process.slot]);
    let table = table.ok_or(Error::NoProcess)?;
    let restore = |page: &mut dyn events::SignalPage, table: &mut [events::Event], state: &mut events::EventState| {
        state.restore(table, page, record.event_id, record.event_type, record.auto_reset, record.signaled, &record.data)
    };
    match page {
        Some((index, bo)) => with_memory(index, |memory| restore(&mut PageSlots { state: memory, bo }, table, state))
            .ok_or(Error::NoDevice)?,
        None => restore(&mut NoPage, table, state),
    }
}

/// kfd_criu_restore_svm's checks; the range is set at RESUME.
fn check_svm(kfd: &mut KfdState, process: ProcessRef, data: &[u8], cursor: &mut Cursor) -> Result<()> {
    let at = cursor.take(SVM_PRIV_BYTES)?;
    let record = SvmPriv::read(&data[at..at + SVM_PRIV_BYTES])?;
    let gpu_id = process.pdd(kfd)?.gpu_id;
    svm_table::check_attrs(&record.resume_attrs(), gpu_id)
}

// ---- resume

/// criu_resume, from the CRIU process for the restored one named by pid: its userptr
/// buffers, SVM ranges and queues are made on its address space, then its queues run.
#[inline(never)]
fn resume(args: &CriuArgs) -> Result<()> {
    let (mut tgid, mut mm, mut traced) = (0u64, 0u64, 0u32);
    let mut comm = [0u8; COMM_BYTES];
    // SAFETY: fills locals; the bridge takes and drops its own task references.
    status(unsafe { slate_xtx_bridge_kfd_pid_lookup(args.pid, &mut tgid, &mut mm, &mut traced, comm.as_mut_ptr()) })?;

    let (target, restored) = with_kfd(|kfd| -> Result<(ProcessRef, Restored)> {
        let slot = kfd
            .processes
            .processes
            .iter()
            .position(|entry| entry.used && !entry.secondary && entry.mm == mm)
            .ok_or(Error::NoProcess)?;
        let target = ProcessRef { slot, generation: kfd.processes.processes[slot].generation };
        // amdgpu_amdkfd_criu_resume: only a restored process may resume.
        let restored = kfd.criu[slot].restore.take().ok_or(Error::InvalidArgument)?;
        Ok((target, restored))
    })?;

    resume_userptrs(target, tgid, &restored)?;
    // SVM ranges before queues: a queue's buffers may live in them.
    for wanted in [layout::OBJECT_SVM_RANGE, layout::OBJECT_QUEUE] {
        let mut cursor = Cursor { offset: restored.objects_offset, size: restored.priv_data.len() };
        for _ in 0..restored.num_objects {
            let (kind, at, bytes) = next_object(&restored, &mut cursor)?;
            let record = &restored.priv_data[at..at + bytes];
            match kind {
                _ if kind != wanted => {}
                layout::OBJECT_SVM_RANGE => resume_range(target, tgid, record)?,
                _ => resume_queue(target, record)?,
            }
        }
    }

    with_kfd(|kfd| set_paused_locked(kfd, target, None))
}

/// The next object record RESTORE kept: its type, start and length.
#[inline(never)]
fn next_object(restored: &Restored, cursor: &mut Cursor) -> Result<(u32, usize, usize)> {
    let data = &restored.priv_data[..];
    let kind = layout::object_type(data, cursor)?;
    let bytes = match kind {
        layout::OBJECT_QUEUE => {
            let header = data.get(cursor.offset..cursor.offset + QUEUE_PRIV_BYTES).ok_or(Error::InvalidArgument)?;
            QUEUE_PRIV_BYTES + QueuePriv::read(header)?.extra_bytes() as usize
        }
        layout::OBJECT_EVENT => EVENT_PRIV_BYTES,
        layout::OBJECT_SVM_RANGE => SVM_PRIV_BYTES,
        _ => return Err(Error::InvalidArgument),
    };
    let at = cursor.take(bytes)?;
    Ok((kind, at, bytes))
}

/// kfd_criu_resume_svm for one range, on the restored address space.
#[inline(never)]
fn resume_range(target: ProcessRef, tgid: u64, record: &[u8]) -> Result<()> {
    let range = SvmPriv::read(record)?;
    super::svm::set_attr(target, range.start, range.pages, &range.resume_attrs(), tgid)
}

/// The userptr half of criu_restore_bos: the pages are faulted in the restored address
/// space under a new notifier with no lock held, then adopted, entered at their handle
/// and mapped.
#[inline(never)]
fn resume_userptrs(target: ProcessRef, tgid: u64, restored: &Restored) -> Result<()> {
    for index in 0..restored.num_bos {
        let bucket = BoBucket::read(&restored.buckets[index * BO_BUCKET_BYTES..])?;
        if !bucket.is_userptr() {
            continue;
        }
        let record = BoPriv::read(&restored.priv_data[restored.bo_offset + index * BO_PRIV_BYTES..])?;
        let (bound, drm) = with_kfd(|kfd| -> Result<(Bound, u64)> {
            let bound = target.bound_any(kfd)?;
            Ok((bound, kfd.devices[bound.index].ok_or(Error::NoDevice)?.drm))
        })?;

        let user = userptr::get(&bound, drm, tgid, record.user_addr, bucket.size)?;
        let mut left = Some(user);
        let result = with_kfd(|kfd| -> Result<()> {
            let bound = target.bound_any(kfd)?;
            let handle = record.idr_handle as usize;
            if kfd.allocations[target.slot].as_ref().is_none_or(|table| table[handle].used) {
                return Err(Error::InvalidArgument);
            }

            let taken = left.take().ok_or(Error::InvalidArgument)?;
            let adopted = adopt_pinned(&bound, taken.pinned);
            let (bo, gem_handle) = adopted.inspect_err(|_| userptr::release(taken.notifier))?;
            let table = kfd.allocations[target.slot].as_mut().ok_or(Error::NoProcess)?;
            table[handle] = Allocation {
                used: true,
                bo,
                gem_handle,
                va: bucket.addr,
                size: bucket.size,
                flags: bucket.alloc_flags,
                user_addr: record.user_addr,
                notifier: taken.notifier,
                seq: taken.seq,
                ..Allocation::default()
            };
            if record.mapped_gpu_id != 0 {
                map_entry(kfd, target, &bound, handle)?;
            }
            Ok(())
        });
        if let Some(user) = left {
            user.abort();
        }
        result?;
    }
    Ok(())
}

/// kfd_criu_restore_queue's creation half: the queue takes its old id, doorbell and
/// SDMA slot, is made off MES (the process is paused), and gets its MQD image back.
#[inline(never)]
fn resume_queue(target: ProcessRef, bytes: &[u8]) -> Result<()> {
    let record = QueuePriv::read(bytes)?;
    // The MQD image; a control stack after it is part of the save area on GFX 11.
    let image =
        bytes.get(QUEUE_PRIV_BYTES..QUEUE_PRIV_BYTES + record.mqd_size as usize).ok_or(Error::InvalidArgument)?;
    let notify = with_kfd(|kfd| resume_queue_locked(kfd, target, &record, image))?;
    notify.send();
    Ok(())
}

fn resume_queue_locked(
    kfd: &mut KfdState,
    target: ProcessRef,
    record: &QueuePriv,
    image: &[u8],
) -> Result<debug::Notify> {
    let slot = target.slot;
    let bound = target.bound(kfd, record.gpu_id)?;
    let active_cu = kfd.devices[bound.index].as_ref().ok_or(Error::NoDevice)?.facts.active_cu;
    let (kind, format) = record.kind()?;
    kfd.queues[slot].check_queue_id(record.q_id)?;
    let free_slot = kfd.queues[slot].free_entry()?;
    let doorbells = ensure_doorbells(kfd, target, &bound)?;
    let compute = kind == QueueKind::Compute;

    // allocate_doorbell and allocate_sdma_queue with the record's ids.
    let mut sdma = None;
    if compute {
        target.pdd(kfd)?.doorbells.as_mut().ok_or(Error::NoDevice)?.take_cp(record.doorbell_id)?;
    } else {
        let slots = &mut kfd.devices[bound.index].as_mut().ok_or(Error::NoDevice)?.sdma;
        let (engine, queue) = slots.take(record.sdma_id)?;
        if process::sdma_doorbell_id(engine, queue) != Ok(record.doorbell_id) {
            slots.free(engine, queue);
            return Err(Error::InvalidArgument);
        }
        sdma = Some((engine, queue));
    }
    let release_ids = |kfd: &mut KfdState| {
        if let Some(doorbells) = target.pdd(kfd).ok().and_then(|pdd| pdd.doorbells.as_mut()) {
            doorbells.free(record.doorbell_id, kind);
        }
        if let (Some((engine, queue)), Some(device)) = (sdma, kfd.devices[bound.index].as_mut()) {
            device.sdma.free(engine, queue);
        }
    };

    let sizes = topology::cwsr_sizes(active_cu);
    let args = QueueArgs {
        gpu_id: record.gpu_id,
        kind,
        format,
        queue_percent: record.q_percent,
        priority: record.priority,
        queue_address: record.q_address,
        queue_size: record.q_size,
        read_ptr: record.read_ptr_addr,
        write_ptr: record.write_ptr_addr,
        eop_address: record.eop_ring_buffer_address,
        eop_size: record.eop_ring_buffer_size as u64,
        ctx_save_restore_address: record.ctx_save_restore_area_address,
        ctx_save_restore_size: record.ctx_save_restore_area_size,
        ctl_stack_size: if compute { sizes.ctl_stack_size } else { 0 },
        ..QueueArgs::default()
    };
    let trap = {
        let pdd = target.pdd(kfd)?;
        (pdd.tba_addr, pdd.tma_addr)
    };
    let dbg_wa = debug::queue_needs_workaround(kfd, slot) && compute;
    let index = doorbells.dword_index(record.doorbell_id);
    let device = kfd.devices[bound.index].as_ref().ok_or(Error::NoDevice)?;
    let created = super::create_queue_hw(&bound, device, doorbells.bo, trap, &args, index, sdma, dbg_wa);
    let userq_id = match created {
        Ok(id) => id,
        Err(error) => {
            release_ids(kfd);
            return Err(error);
        }
    };

    kfd.queues[slot].entries[free_slot] = ProcessQueue {
        used: true,
        queue_id: record.q_id,
        kind,
        doorbell_id: record.doorbell_id,
        slot: 0,
        userq_id,
        sdma,
        gws: false,
        exception_status: dbg::ec_mask(dbg::EC_QUEUE_NEW),
        suspended: false,
        shape: queue_shape(&args),
    };
    let info = super::proc_files::QueueInfo {
        queue_id: record.q_id,
        kind: record.queue_type,
        size: record.q_size,
        sdma_rptr: if compute { 0 } else { record.read_ptr_addr },
        doorbell: index,
    };
    super::proc_files::queue_added(slot, target.generation, free_slot, &info);

    // pqm_set_gws before the image goes back: the remap rewrites the MQD.
    if record.gws != 0 {
        restore_gws(kfd, target, &bound, record.q_id, userq_id)?;
    }
    let ctl_stack_size = args.ctl_stack_size;
    with_device(bound.index, |bridge, device| {
        with_user_queues(bridge, device, |hw, _, userq, _, _| {
            userq.kfd_restore_mqd(hw, bound.file.0, userq_id, image, ctl_stack_size)
        })
    })
    .ok_or(Error::NoDevice)?
    .and_then(|result| result)?;

    Ok(debug::queue_created(kfd, slot, record.q_id))
}

/// pqm_set_gws for a restored queue that held the device's GWS.
#[inline(never)]
fn restore_gws(kfd: &mut KfdState, target: ProcessRef, bound: &Bound, queue_id: u32, userq_id: u32) -> Result<()> {
    let device = kfd.devices[bound.index].as_ref().ok_or(Error::NoDevice)?;
    if device.mes_version & MES_REVISION_MASK < MES_GWS_REVISION {
        return Err(Error::NoDevice);
    }
    if device.gws_holder.is_some() {
        return Err(Error::Busy);
    }

    remap_queue(bound, userq_id, |desc| {
        desc.kfd.as_mut().ok_or(Error::InvalidArgument)?.gws = true;
        Ok(())
    })?;
    if let Some(device) = kfd.devices[bound.index].as_mut() {
        device.gws_holder = Some((target.slot, queue_id));
    }
    if let Some(entry) = kfd.queues[target.slot].queue_mut(queue_id) {
        entry.gws = true;
    }
    Ok(())
}
