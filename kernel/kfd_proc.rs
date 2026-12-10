//! Module: slate_xtx_kernel::kfd::proc
//! Purpose: the per-process KFD sysfs files (proc/<pid>, KF03): their directories and
//! the statistics behind them (VRAM in use, SDMA activity, time evicted, CU occupancy,
//! migrated pages, queues).
//! Created: 2026-12-10
//! Ported from: kfd_process.c (kfd_create_process_sysfs, kfd_procfs_add_queue,
//! kfd_procfs_show and the stats and counters files, kfd_sdma_activity_worker) and
//! kfd_device_queue_manager.c (evict_duration_counter, sdma_past_activity_counter), 7.4-rc6.
//! Architecture: a child of kernel/kfd.rs. The statistics are atomics the KFD paths update
//! under the KFD lock, so a file read never takes that lock (kernel/kfd_bridge.c files).

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use slate_xtx::device::probe::{gfxoff_control, with_user_queues};
use slate_xtx::error::Error;
use slate_xtx::kfd::process::{MAX_KFD_PROCESSES, MAX_PROCESS_QUEUES};
use slate_xtx::kfd::procfs::{self, ProcFile, SDMA_ACTIVITY_DIVISOR, SDMA_COUNTER_OFFSET};
use slate_xtx::kfd::topology::SIMD_PER_CU;
use slate_xtx::memory::bridge::UserBridge;
use slate_xtx::uapi::file::FileId;

use super::{debug, decode_handle, encode_handle, migrate, KfdState};
use crate::memory::KernelUser;
use crate::objects::format_report;
use crate::{
    slate_xtx_bridge_kfd_proc_add, slate_xtx_bridge_kfd_proc_queue_add, slate_xtx_bridge_kfd_proc_queue_remove,
};
use crate::{slate_xtx_bridge_kfd_proc_remove, with_device, MAX_DEVICES};

const NS_PER_MS: u64 = 1_000_000;

/// One queue's files (queues/<id>): its id + 1 (0: free), type, size, SDMA read pointer
/// (0 for compute), doorbell dword and directory.
struct QueueStat {
    id: AtomicU32,
    kind: AtomicU32,
    size: AtomicU64,
    rptr: AtomicU64,
    doorbell: AtomicU32,
    sysfs: AtomicU64,
}

impl QueueStat {
    const fn new() -> QueueStat {
        QueueStat {
            id: AtomicU32::new(0),
            kind: AtomicU32::new(0),
            size: AtomicU64::new(0),
            rptr: AtomicU64::new(0),
            doorbell: AtomicU32::new(0),
            sysfs: AtomicU64::new(0),
        }
    }
}

/// One process's files: the generation its owner handle carries, its tgid, device
/// (index + 1) and that device's GPU id, the counters and its directory.
struct ProcStat {
    generation: AtomicU32,
    tgid: AtomicU64,
    device: AtomicU32,
    gpu_id: AtomicU32,
    vram: AtomicU64,
    sdma_past: AtomicU64,
    evicted_ms: AtomicU64,
    evict_start_ms: AtomicU64,
    sysfs: AtomicU64,
    parent: AtomicU32,
    queues: [QueueStat; MAX_PROCESS_QUEUES],
}

impl ProcStat {
    const fn new() -> ProcStat {
        ProcStat {
            generation: AtomicU32::new(0),
            tgid: AtomicU64::new(0),
            device: AtomicU32::new(0),
            gpu_id: AtomicU32::new(0),
            vram: AtomicU64::new(0),
            sdma_past: AtomicU64::new(0),
            evicted_ms: AtomicU64::new(0),
            evict_start_ms: AtomicU64::new(0),
            sysfs: AtomicU64::new(0),
            parent: AtomicU32::new(0),
            queues: [const { QueueStat::new() }; MAX_PROCESS_QUEUES],
        }
    }
}

static STATS: [ProcStat; MAX_KFD_PROCESSES] = [const { ProcStat::new() }; MAX_KFD_PROCESSES];

/// Per device and render-node file: the KFD process slot + 1 bound to it, for the
/// lock-free eviction timing (note_queues).
static FILE_SLOTS: [[AtomicU32; slate_xtx::memory::manager::FILE_CAPACITY]; MAX_DEVICES] =
    [const { [const { AtomicU32::new(0) }; slate_xtx::memory::manager::FILE_CAPACITY] }; MAX_DEVICES];

/// Per device: shader engines and the waves a CU holds, for cu_occupancy.
static SHADER_ENGINES: [AtomicU32; MAX_DEVICES] = [const { AtomicU32::new(0) }; MAX_DEVICES];
static WAVES_PER_CU: [AtomicU32; MAX_DEVICES] = [const { AtomicU32::new(0) }; MAX_DEVICES];

fn now_ms() -> u64 {
    KernelUser.monotonic_ns() / NS_PER_MS
}

/// The attach work: the facts cu_occupancy needs from the device.
pub(super) fn attach(index: usize, shader_engines: u32, max_waves_per_simd: u32) {
    if let (Some(engines), Some(waves)) = (SHADER_ENGINES.get(index), WAVES_PER_CU.get(index)) {
        engines.store(shader_engines, Ordering::Relaxed);
        waves.store(SIMD_PER_CU * max_waves_per_simd, Ordering::Relaxed);
    }
}

/// kfd_create_process_sysfs for a new process: proc/<pid>, or context_<slot> under the
/// primary's directory for a secondary one, with the files of its GPU.
pub(super) fn created(kfd: &KfdState, slot: usize, parent: Option<usize>) {
    let Some(stat) = STATS.get(slot) else {
        return;
    };
    let entry = &kfd.processes.processes[slot];
    let device = kfd.devices.iter().position(Option::is_some);
    let gpu_id = device.and_then(|index| kfd.devices[index].map(|device| device.gpu_id)).unwrap_or(0);

    stat.generation.store(entry.generation, Ordering::Release);
    stat.tgid.store(entry.tgid, Ordering::Relaxed);
    stat.device.store(device.map_or(0, |index| index as u32 + 1), Ordering::Relaxed);
    stat.gpu_id.store(gpu_id, Ordering::Relaxed);
    for counter in [&stat.vram, &stat.sdma_past, &stat.evicted_ms, &stat.evict_start_ms] {
        counter.store(0, Ordering::Relaxed);
    }
    migrate::reset_counters(slot);

    let parent_sysfs =
        parent.and_then(|parent| STATS.get(parent)).map_or(0, |parent| parent.sysfs.load(Ordering::Acquire));
    stat.parent.store(parent.map_or(0, |parent| parent as u32 + 1), Ordering::Relaxed);
    if parent.is_some() && parent_sysfs == 0 {
        return;
    }
    let owner = encode_handle(slot, entry.generation);
    // SAFETY: creates the directory and files; the owner handle is only reported back.
    let sysfs = unsafe { slate_xtx_bridge_kfd_proc_add(owner, parent_sysfs, entry.tgid as u32, slot as u32, gpu_id) };
    stat.sysfs.store(sysfs, Ordering::Release);
}

/// kfd_process_remove_sysfs: the queue directories, then the process's; secondaries
/// nested in it lose theirs first.
pub(super) fn removed(slot: usize) {
    let Some(stat) = STATS.get(slot) else {
        return;
    };
    for (child, other) in STATS.iter().enumerate() {
        if child != slot && other.parent.load(Ordering::Acquire) == slot as u32 + 1 {
            remove_dirs(other);
            other.parent.store(0, Ordering::Release);
        }
    }
    remove_dirs(stat);
    stat.generation.store(0, Ordering::Release);
    stat.device.store(0, Ordering::Relaxed);
}

fn remove_dirs(stat: &ProcStat) {
    for queue in stat.queues.iter() {
        let sysfs = queue.sysfs.swap(0, Ordering::AcqRel);
        if sysfs != 0 {
            // SAFETY: the directory was made for this queue and is removed once.
            unsafe { slate_xtx_bridge_kfd_proc_queue_remove(sysfs) };
        }
        queue.id.store(0, Ordering::Release);
    }
    let sysfs = stat.sysfs.swap(0, Ordering::AcqRel);
    if sysfs != 0 {
        // SAFETY: the directory was made for this process and is removed once.
        unsafe { slate_xtx_bridge_kfd_proc_remove(sysfs) };
    }
}

/// ACQUIRE_VM bound the process to a render-node file (or a teardown let it go).
pub(super) fn set_file(index: usize, file: FileId, slot: Option<usize>) {
    if let Some(cell) = FILE_SLOTS.get(index).and_then(|files| files.get(file.index())) {
        cell.store(slot.map_or(0, |slot| slot as u32 + 1), Ordering::Release);
    }
}

/// The queues of the file a KFD process acquired came off or back (evict_duration_counter).
pub(super) fn note_eviction(index: usize, file: FileId, evicted: bool) {
    let slot =
        FILE_SLOTS.get(index).and_then(|files| files.get(file.index())).map_or(0, |cell| cell.load(Ordering::Acquire));
    let Some(stat) = (slot as usize).checked_sub(1).and_then(|slot| STATS.get(slot)) else {
        return;
    };
    if evicted {
        let _ = stat.evict_start_ms.compare_exchange(0, now_ms().max(1), Ordering::AcqRel, Ordering::Acquire);
    } else {
        let start = stat.evict_start_ms.swap(0, Ordering::AcqRel);
        if start != 0 {
            stat.evicted_ms.fetch_add(now_ms().saturating_sub(start), Ordering::Relaxed);
        }
    }
}

/// A VRAM allocation of the process came or went (pdd->vram_usage).
pub(super) fn vram_changed(slot: usize, bytes: u64, added: bool) {
    if let Some(stat) = STATS.get(slot) {
        if added {
            stat.vram.fetch_add(bytes, Ordering::Relaxed);
        } else {
            let mut held = stat.vram.load(Ordering::Acquire);
            while let Err(now) =
                stat.vram.compare_exchange_weak(held, held.saturating_sub(bytes), Ordering::AcqRel, Ordering::Acquire)
            {
                held = now;
            }
        }
    }
}

/// What a queue's files report.
pub(super) struct QueueInfo {
    pub queue_id: u32,
    pub kind: u32,
    pub size: u64,
    pub sdma_rptr: u64,
    pub doorbell: u32,
}

/// kfd_procfs_add_queue: the queue's entry (the process queue table's index) and its
/// directory.
pub(super) fn queue_added(slot: usize, generation: u32, entry: usize, info: &QueueInfo) {
    let Some(stat) = STATS.get(slot) else {
        return;
    };
    let Some(queue) = stat.queues.get(entry) else {
        return;
    };
    queue.kind.store(info.kind, Ordering::Relaxed);
    queue.size.store(info.size, Ordering::Relaxed);
    queue.rptr.store(info.sdma_rptr, Ordering::Relaxed);
    queue.doorbell.store(info.doorbell, Ordering::Relaxed);
    queue.id.store(info.queue_id + 1, Ordering::Release);

    let parent = stat.sysfs.load(Ordering::Acquire);
    if parent != 0 {
        let owner = encode_handle(slot, generation);
        // SAFETY: parent is the process's live directory.
        let sysfs = unsafe { slate_xtx_bridge_kfd_proc_queue_add(parent, owner, info.queue_id) };
        queue.sysfs.store(sysfs, Ordering::Release);
    }
}

/// kfd_procfs_del_queue. Returns the SDMA read pointer whose activity counter the caller
/// adds to the past activity once no lock is held (it reads the process's memory).
pub(super) fn queue_removed(slot: usize, entry: usize) -> u64 {
    let Some(queue) = STATS.get(slot).and_then(|stat| stat.queues.get(entry)) else {
        return 0;
    };
    let sysfs = queue.sysfs.swap(0, Ordering::AcqRel);
    if sysfs != 0 {
        // SAFETY: the directory was made for this queue and is removed once.
        unsafe { slate_xtx_bridge_kfd_proc_queue_remove(sysfs) };
    }
    queue.id.store(0, Ordering::Release);
    queue.rptr.swap(0, Ordering::AcqRel)
}

/// A destroyed SDMA queue's activity joins the past activity (sdma_past_activity_counter).
pub(super) fn sdma_retired(slot: usize, tgid: u64, rptr: u64) {
    if rptr == 0 {
        return;
    }
    if let (Some(stat), Some(value)) = (STATS.get(slot), sdma_counter(tgid, rptr)) {
        stat.sdma_past.fetch_add(value, Ordering::Relaxed);
    }
}

/// read_sdma_queue_counter: the u64 after the queue's read pointer, in the process.
fn sdma_counter(tgid: u64, rptr: u64) -> Option<u64> {
    let mut bytes = [0u8; 8];
    debug::remote(tgid, rptr + SDMA_COUNTER_OFFSET, &mut bytes, false).ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// One file's text into the sysfs page; negative errno on failure.
pub(super) fn show(owner: u64, kind: u32, queue_id: u32, page: &mut [u8]) -> i64 {
    let (Some(file), Some((slot, generation))) = (ProcFile::from_raw(kind), decode_handle(owner)) else {
        return Error::InvalidArgument.to_errno() as i64;
    };
    let Some(stat) = STATS.get(slot).filter(|stat| stat.generation.load(Ordering::Acquire) == generation) else {
        return Error::NoEntry.to_errno() as i64;
    };

    let value = match file {
        ProcFile::Pasid | ProcFile::Faults => 0,
        ProcFile::Vram => stat.vram.load(Ordering::Relaxed),
        ProcFile::Sdma => sdma_activity(stat) / SDMA_ACTIVITY_DIVISOR,
        ProcFile::EvictedMs => stat.evicted_ms.load(Ordering::Relaxed),
        ProcFile::CuOccupancy => match cu_occupancy(stat) {
            Ok(count) => count as u64,
            Err(error) => return error.to_errno() as i64,
        },
        ProcFile::PageIn => migrate::counters(slot).0,
        ProcFile::PageOut => migrate::counters(slot).1,
        ProcFile::QueueSize | ProcFile::QueueType | ProcFile::QueueGpuId => {
            let Some(queue) = stat.queues.iter().find(|queue| queue.id.load(Ordering::Acquire) == queue_id + 1) else {
                return Error::NoEntry.to_errno() as i64;
            };
            match file {
                ProcFile::QueueSize => queue.size.load(Ordering::Relaxed),
                ProcFile::QueueType => queue.kind.load(Ordering::Relaxed) as u64,
                _ => stat.gpu_id.load(Ordering::Relaxed) as u64,
            }
        }
    };

    format_report(page, |out| if file.newline() { writeln!(out, "{value}") } else { write!(out, "{value}") }) as i64
}

/// kfd_sdma_activity_worker: the past activity plus every live SDMA queue's counter.
fn sdma_activity(stat: &ProcStat) -> u64 {
    let tgid = stat.tgid.load(Ordering::Relaxed);
    let live: u64 = stat
        .queues
        .iter()
        .filter(|queue| queue.id.load(Ordering::Acquire) != 0)
        .map(|queue| queue.rptr.load(Ordering::Relaxed))
        .filter(|rptr| *rptr != 0)
        .filter_map(|rptr| sdma_counter(tgid, rptr))
        .sum();
    stat.sdma_past.load(Ordering::Relaxed) + live
}

/// kfd_get_cu_occupancy: no queue, no waves; otherwise the waves on the process's
/// doorbells, with GFXOFF held off around the register reads.
fn cu_occupancy(stat: &ProcStat) -> Result<u32, Error> {
    let mut doorbells = [0u32; MAX_PROCESS_QUEUES];
    let mut count = 0;
    for queue in stat.queues.iter().filter(|queue| queue.id.load(Ordering::Acquire) != 0) {
        doorbells[count] = queue.doorbell.load(Ordering::Relaxed);
        count += 1;
    }
    let index = (stat.device.load(Ordering::Relaxed) as usize).checked_sub(1).ok_or(Error::InvalidArgument)?;
    if count == 0 {
        return Ok(0);
    }
    let engines = SHADER_ENGINES[index].load(Ordering::Relaxed);
    let waves = WAVES_PER_CU[index].load(Ordering::Relaxed);

    with_device(index, |bridge, device| {
        let _ = gfxoff_control(bridge, device, false);
        let occupancy = with_user_queues(bridge, device, |hw, _, _, _, _| {
            procfs::cu_occupancy(hw, engines, &doorbells[..count], waves)
        });
        let _ = gfxoff_control(bridge, device, true);
        crate::power::poll(index, device);
        occupancy.and_then(|result| result)
    })
    .ok_or(Error::NoDevice)?
}
