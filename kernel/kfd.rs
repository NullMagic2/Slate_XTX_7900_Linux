//! Module: slate_xtx_kernel::kfd
//! Purpose: kernel side of KFD (M15): /dev/slate_kfd open, release, ioctls and mmap,
//! the topology files, the KFD interrupt work, and attach, detach and reset hooks.
//! Created: 2026-12-09
//! Ported from: kfd_chardev.c (the ioctl handlers), kfd_process.c, kfd_events.c (waits),
//! kfd_interrupt.c, kfd_device.c (kgd2kfd_device_init, pre and post reset), 7.4-rc6.
//! Architecture: one KFD lock (kernel/kfd_bridge.c) guards the process table; lock
//! order is KFD, memory, device. A process acts through the render-node file it
//! acquired: memory goes through slate_xtx::memory::kfd, queues through kernel/userq.rs.

#[path = "kfd_criu.rs"]
mod criu;
#[path = "kfd_debug.rs"]
mod debug;
#[path = "kfd_migrate.rs"]
mod migrate;
#[path = "kfd_proc.rs"]
mod proc_files;
#[path = "kfd_svm.rs"]
mod svm;
#[path = "kfd_userptr.rs"]
mod userptr;

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use slate_xtx::device::bars::{DOORBELL_BAR_INDEX, REGISTER_BAR_INDEX};
use slate_xtx::device::probe::{with_user_queues, ProbeStage};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::mes11::VMID_UQ_MASK;
use slate_xtx::ip::soc21::MMIO_REG_HOLE_OFFSET;
use slate_xtx::kfd::cwsr_gfx11::CWSR_TRAP_GFX11;
use slate_xtx::kfd::debug::{self as dbg, DebugState};
use slate_xtx::kfd::events::{self, Event, EventState, SignalPage, Waiter, EVENT_TABLE_ENTRIES};
use slate_xtx::kfd::interrupt::{KfdIrq, KfdIrqKind, KFD_IRQ_QUEUE};
use slate_xtx::kfd::mqd::{self as kfd_mqd, CuLayout, MqdQueue, ALL_CUS};
use slate_xtx::kfd::process::{
    self, Allocation, Doorbells, KfdProcesses, ProcessDevice, ProcessQueue, ProcessQueues, QueueShape, SdmaSlots,
    CWSR_TBA_TMA_SIZE, CWSR_TMA_OFFSET, DOORBELL_SLICE_BYTES, MAX_ALLOCATIONS, MAX_KFD_PROCESSES, MAX_PROCESS_QUEUES,
};
use slate_xtx::kfd::topology::{self, CpuFacts, GpuIdInputs, TopologyFacts, TopologyFile};
use slate_xtx::memory::bo::{BoId, Domain};
use slate_xtx::memory::bridge::{MemoryBridge, UserBridge};
use slate_xtx::memory::manager::FILE_CAPACITY;
use slate_xtx::memory::pte::{VM_MTYPE_UC, VM_PAGE_EXECUTABLE, VM_PAGE_READABLE};
use slate_xtx::submit::ctx::{HW_IP_COMPUTE, HW_IP_DMA};
use slate_xtx::uapi::file::FileId;
use slate_xtx::uapi::info::DeviceFacts;
use slate_xtx::uapi::kfd::{
    self as uapi, alloc_flags, command_of, event_data, handle_gpu_id, handle_index, make_handle, mmap_gpu_id, read_u32,
    read_u64, write_u32, write_u64, AllocArgs, CreateEventArgs, KfdIoctl, MapArgs, QueueArgs, QueueFormat, QueueKind,
    UpdateQueueArgs, WaitArgs, APERTURES_BYTES, EVENT_DATA_BYTES,
};
use slate_xtx::userq::manager::{KernelPage, KfdQueueDesc, QueueDesc, QueueVas};

use crate::memory::{with_memory, KernelSlice, KernelUser, MemoryState};
use crate::objects::format_report;
use crate::slate_xtx_bridge_kfd_perfmon_capable;
use crate::{log, with_device, LOG_INFO, LOG_WARNING, MAX_DEVICES};
use crate::{
    slate_xtx_bridge_kfd_attach_cancel, slate_xtx_bridge_kfd_attach_queue, slate_xtx_bridge_kfd_cpu_facts,
    slate_xtx_bridge_kfd_drm_file_get, slate_xtx_bridge_kfd_file_put, slate_xtx_bridge_kfd_generation,
    slate_xtx_bridge_kfd_handle_delete, slate_xtx_bridge_kfd_irq_cancel, slate_xtx_bridge_kfd_irq_queue,
    slate_xtx_bridge_kfd_lock, slate_xtx_bridge_kfd_name_auto, slate_xtx_bridge_kfd_pci_facts,
    slate_xtx_bridge_kfd_register, slate_xtx_bridge_kfd_render_minor, slate_xtx_bridge_kfd_unlock,
    slate_xtx_bridge_kfd_unregister, slate_xtx_bridge_kfd_wait, slate_xtx_bridge_kfd_wake,
};
use crate::{slate_xtx_bridge_kfd_current_comm, slate_xtx_bridge_kfd_smi_emit, slate_xtx_bridge_kfd_smi_open};
use crate::{
    slate_xtx_bridge_kfd_dmabuf_export, slate_xtx_bridge_kfd_dmabuf_import, slate_xtx_bridge_kfd_dmabuf_info,
    slate_xtx_bridge_kfd_hmm_read_lock, slate_xtx_bridge_kfd_hmm_read_unlock, slate_xtx_bridge_kfd_mmio_pin,
    slate_xtx_bridge_kfd_userptr_abort, slate_xtx_bridge_kfd_userptr_publish,
};
use slate_xtx::kfd::smi::{self, Line};

/// Read-side guard on the per-device HMM notifier rwsem (`slate_kfd_hmm_rwsem`).
/// Serializes PTE installation and user-queue mapping/restoration against
/// `slate_kfd_svm_invalidate()` (which takes the write lock around
/// `mmu_interval_set_seq()` and queue eviction).
///
/// Lock order: `mmap_lock` -> `slate_kfd_mutex` -> `memory_mutex` -> `hmm_rwsem` -> `device_mutex`.
/// Never allocate with `GFP_KERNEL` or acquire higher locks while holding this guard.
pub(crate) struct HmmReadGuard(u32);

impl HmmReadGuard {
    pub(crate) fn lock(index: usize) -> Self {
        // SAFETY: index is validated in C (< SLATE_KFD_DEVICES); paired with Drop.
        unsafe { slate_xtx_bridge_kfd_hmm_read_lock(index as u32) };
        Self(index as u32)
    }
}

impl Drop for HmmReadGuard {
    fn drop(&mut self) {
        // SAFETY: paired with lock() above.
        unsafe { slate_xtx_bridge_kfd_hmm_read_unlock(self.0) };
    }
}

/// struct slate_kfd_mapping in bridge.h.
#[repr(C)]
pub struct KfdMapping {
    pub pdev: u64,
    pub bar: u32,
    pub pad: u32,
    pub offset: u64,
}

/// struct slate_kfd_hmm in bridge.h: what an HMM fault of an SVM range found.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KfdHmm {
    pub gem: u64,
    pub pages: u64,
    pub seq: u64,
    pub vram_first: u64,
    pub writable: u32,
    pub kind: u32,
    pub vram_slot: u32,
    /// HMM_MIXED: the pages from the start that share one residency.
    pub first_run: u32,
}

/// SLATE_KFD_HMM_*: the range's pages are all in system memory, all in one run of an
/// SVM VRAM buffer, or some of each.
pub const HMM_SYSTEM: u32 = 0;
pub const HMM_VRAM: u32 = 1;
pub const HMM_MIXED: u32 = 2;

/// struct slate_kfd_pci in bridge.h.
#[repr(C)]
#[derive(Default)]
pub struct KfdPci {
    devfn: u32,
    bus: u32,
    domain: u32,
    vendor: u32,
    device: u32,
    subsystem_vendor: u32,
    subsystem_device: u32,
    revision: u32,
    atomics: u32,
}

/// struct slate_kfd_cpu in bridge.h.
#[repr(C)]
#[derive(Default)]
pub struct KfdCpu {
    cores: u32,
    max_clock_mhz: u32,
    ram_bytes: u64,
    mem_width: u32,
    mem_clock_mhz: u32,
    oem_id: u64,
    oem_table_id: u64,
    oem_revision: u32,
    pad: u32,
}

/// The TBA/TMA and MQD pages are GPU pages; a gang context is one page.
const GPU_PAGE_BYTES: u64 = 4096;
/// The topology generation (generation_count): one GPU, added once.
const TOPOLOGY_GENERATION: u32 = 1;
/// SET_CU_MASK takes whole 32-bit words, at most the node's CUs (four words cover 96).
const CU_MASK_WORD_BITS: u32 = 32;
const MAX_CU_MASK_WORDS: usize = 4;
/// Tile config entries GFX 11 reports (tile_mode_array and macrotile, all zero).
const TILE_CONFIGS: u32 = 32;
const MACRO_TILE_CONFIGS: u32 = 16;
/// MES 11 runs GWS queues from revision 68 (kfd_gws_init).
const MES_GWS_REVISION: u32 = 68;
const MES_REVISION_MASK: u32 = 0xfff;
/// TLB_FLUSH_HEAVYWEIGHT, after an unmap.
pub(crate) const TLB_FLUSH_HEAVYWEIGHT: u32 = 2;
/// The wave state header GET_QUEUE_WAVE_STATE writes (kfd_context_save_area_header
/// wave_state: four u32).
const WAVE_STATE_HEADER_BYTES: usize = 16;
/// Nanoseconds per second, the system clock frequency GET_CLOCK_COUNTERS reports.
const NS_PER_SECOND: u64 = 1_000_000_000;

/// One device as KFD sees it (struct kfd_node).
#[derive(Clone, Copy)]
struct KfdDevice {
    gpu_id: u32,
    facts: TopologyFacts,
    pdev: u64,
    drm: u64,
    max_pfn: u64,
    mec_fw_version: u32,
    mes_version: u32,
    cu_layout: CuLayout,
    sdma: SdmaSlots,
    /// The queue holding the GWS (process slot, queue id): one at a time.
    gws_holder: Option<(usize, u32)>,
    /// alloc_watch_ids: the address watch registers in use on the device.
    watch_ids: u32,
    /// The PCI subsystem vendor and device, for debugger device snapshots.
    subsystem: (u32, u32),
    /// The process that holds the device for profiling (kfd->profiler_process).
    profiler: Option<(usize, u32)>,
}

/// Everything the KFD lock guards.
struct KfdState {
    processes: KfdProcesses,
    allocations: [Option<KernelSlice<Allocation>>; MAX_KFD_PROCESSES],
    events: [Option<KernelSlice<Event>>; MAX_KFD_PROCESSES],
    event_states: [EventState; MAX_KFD_PROCESSES],
    queues: [ProcessQueues; MAX_KFD_PROCESSES],
    /// The debug half of each process (KF12).
    debug: [DebugState; MAX_KFD_PROCESSES],
    /// Each process's SVM ranges (KF11), made with its first SVM call.
    svm: [Option<KernelSlice<slate_xtx::kfd::svm::SvmRange>>; MAX_KFD_PROCESSES],
    /// Each process's checkpoint and restore state (KF13).
    criu: [criu::CriuState; MAX_KFD_PROCESSES],
    /// Each device's SVM VRAM buffers (KF11 migration).
    svm_buffers: [[Option<migrate::SvmBuffer>; migrate::MAX_SVM_BUFFERS]; MAX_DEVICES],
    devices: [Option<KfdDevice>; MAX_DEVICES],
    registered: bool,
}

struct KfdCell(UnsafeCell<KfdState>);

// SAFETY: the cell is reached only through with_kfd, which holds the bridge's KFD mutex.
unsafe impl Sync for KfdCell {}

const EMPTY_EVENT_STATE: EventState =
    EventState { page_handle: None, mapped_size: 0, signal_count: 0, limit_reached: false, next_serial: 0 };

static KFD: KfdCell = KfdCell(UnsafeCell::new(KfdState {
    processes: KfdProcesses::EMPTY,
    allocations: [const { None }; MAX_KFD_PROCESSES],
    events: [const { None }; MAX_KFD_PROCESSES],
    event_states: [EMPTY_EVENT_STATE; MAX_KFD_PROCESSES],
    queues: [ProcessQueues::EMPTY; MAX_KFD_PROCESSES],
    debug: [DebugState::EMPTY; MAX_KFD_PROCESSES],
    svm: [const { None }; MAX_KFD_PROCESSES],
    criu: [const { criu::CriuState::EMPTY }; MAX_KFD_PROCESSES],
    svm_buffers: [[None; migrate::MAX_SVM_BUFFERS]; MAX_DEVICES],
    devices: [None; MAX_DEVICES],
    registered: false,
}));

/// Per device and file: the KFD process bound to it, as tgid << 16 | gpu_id (0: none),
/// so the user-queue works can report evictions without the KFD lock.
static FILE_OWNERS: [[core::sync::atomic::AtomicU64; FILE_CAPACITY]; MAX_DEVICES] =
    [const { [const { core::sync::atomic::AtomicU64::new(0) }; FILE_CAPACITY] }; MAX_DEVICES];

fn set_file_owner(index: usize, file: FileId, value: u64) {
    if let Some(cell) = FILE_OWNERS.get(index).and_then(|files| files.get(file.index())) {
        cell.store(value, Ordering::Release);
    }
}

/// Per device and file: why the next eviction of its queues happens (trigger + 1; 0 is
/// a TTM move, the eviction fence's own cause), taken by the eviction's SMI line.
static EVICT_TRIGGERS: [[AtomicU32; FILE_CAPACITY]; MAX_DEVICES] =
    [const { [const { AtomicU32::new(0) }; FILE_CAPACITY] }; MAX_DEVICES];

fn trigger_cell(index: usize, file: FileId) -> Option<&'static AtomicU32> {
    EVICT_TRIGGERS.get(index).and_then(|files| files.get(file.index()))
}

/// The KFD process bound to a file: its tgid and GPU id (lock-free; None for DRM files).
fn file_owner(index: usize, file: FileId) -> Option<(u64, u32)> {
    let cell = FILE_OWNERS.get(index).and_then(|files| files.get(file.index()))?;
    let owner = cell.load(Ordering::Acquire);
    (owner != 0).then_some((owner >> 16, (owner & 0xffff) as u32))
}

/// The tgid of the KFD process bound to a file, 0 for none (a reset's guilty pid).
pub fn file_tgid(index: usize, file: FileId) -> u64 {
    file_owner(index, file).map_or(0, |(tgid, _)| tgid)
}

/// kfd_smi_event_queue_eviction and _restore for a file a KFD process acquired, with the
/// trigger its cause left (kfd_process_evict_queues); DRM files say nothing. No lock.
pub fn note_queues(index: usize, file: FileId, evicted: bool) {
    proc_files::note_eviction(index, file, evicted);
    let trigger = match trigger_cell(index, file).map(|cell| cell.swap(0, Ordering::AcqRel)) {
        Some(stored) if evicted && stored != 0 => stored - 1,
        _ => smi::EVICTION_TRIGGER_TTM,
    };
    queues_line(index, file, evicted.then_some(trigger), false);
}

/// One eviction (with its trigger) or restore line for a file's KFD process.
fn queues_line(index: usize, file: FileId, trigger: Option<u32>, rescheduled: bool) {
    let Some((tgid, gpu_id)) = file_owner(index, file) else {
        return;
    };
    let ns = KernelUser.monotonic_ns();
    let line = match trigger {
        Some(trigger) => smi::queue_eviction(ns, tgid as u32, gpu_id, trigger),
        None => smi::queue_restore(ns, tgid as u32, gpu_id, rescheduled),
    };
    smi_emit(tgid, &line);
}

/// CRIU's pause (with its trigger) or restore of a process's queues (kernel/kfd_criu.rs).
fn criu_queues_line(index: usize, file: FileId, trigger: Option<u32>) {
    queues_line(index, file, trigger, false);
}

/// kfd_smi_event_queue_restore_rescheduled: the restore of a file's queues was put off
/// because its SVM ranges or userptr buffers could not all be mapped yet.
pub fn note_rescheduled(index: usize, file: FileId) {
    queues_line(index, file, None, true);
}

/// kgd2kfd_suspend and kgd2kfd_resume: every KFD process on the device hears its queues
/// leave for the suspend (KFD_QUEUE_EVICTION_TRIGGER_SUSPEND) and come back.
pub fn note_suspend(index: usize, suspended: bool) {
    for file in 0..FILE_CAPACITY {
        let trigger = suspended.then_some(smi::EVICTION_TRIGGER_SUSPEND);
        queues_line(index, FileId(file as u32), trigger, false);
    }
}

/// Per device and file: KFD queues MES reset on their own, not yet reported.
static QUEUES_RESET: [[AtomicBool; FILE_CAPACITY]; MAX_DEVICES] =
    [const { [const { AtomicBool::new(false) }; FILE_CAPACITY] }; MAX_DEVICES];

/// Whether a device's KFD interrupt work may run.
static IRQ_READY: [AtomicBool; MAX_DEVICES] = [const { AtomicBool::new(false) }; MAX_DEVICES];

/// Runs f with the KFD lock held. Never called with the memory or device lock held.
fn with_kfd<R>(f: impl FnOnce(&mut KfdState) -> R) -> R {
    // SAFETY: a sleeping mutex taken in process context.
    unsafe { slate_xtx_bridge_kfd_lock() };
    // SAFETY: the mutex is held, so this thread alone reaches the state.
    let result = f(unsafe { &mut *KFD.0.get() });
    // SAFETY: releases the mutex taken above.
    unsafe { slate_xtx_bridge_kfd_unlock() };
    result
}

fn wake_waiters() {
    // SAFETY: bumps the generation and wakes every event waiter; never sleeps.
    unsafe { slate_xtx_bridge_kfd_wake() };
}

use crate::status;

/// A process handle: slot + 1 in the low half, the generation in the high half.
fn encode_handle(slot: usize, generation: u32) -> u64 {
    (slot as u64 + 1) | (generation as u64) << 32
}

fn decode_handle(handle: u64) -> Option<(usize, u32)> {
    let slot = (handle as u32 as usize).checked_sub(1)?;
    Some((slot, (handle >> 32) as u32))
}

// ---- attach and detach

/// Probe, once the slot is bound: the KFD view of the device is built on the attach
/// work's own stack (the probe entry has little room left).
pub fn attach(index: usize) {
    // SAFETY: queues a static work; never sleeps.
    unsafe { slate_xtx_bridge_kfd_attach_queue(index as u32) };
}

/// The attach work (kgd2kfd_device_init and kfd_topology_add_device): the device's
/// facts, then the character device and topology with the first device.
#[inline(never)]
pub fn attach_work(index: usize) {
    let device = match build_device(index) {
        Some(Ok(device)) => device,
        Some(Err(error)) => {
            log(LOG_WARNING, format_args!("KFD not started: {:?}", error));
            return;
        }
        None => return,
    };

    proc_files::attach(index, device.facts.gc.max_shader_engines, device.facts.gc.max_waves_per_simd);
    let registered = with_kfd(|kfd| {
        if let Some(slot) = kfd.devices.get_mut(index) {
            *slot = Some(device);
        }
        kfd.registered
    });

    if !registered {
        match register_chardev() {
            Ok(()) => with_kfd(|kfd| kfd.registered = true),
            Err(error) => log(LOG_WARNING, format_args!("KFD device not registered: {:?}", error)),
        }
    }

    crate::userq::enable_works(index);
    if let Some(ready) = IRQ_READY.get(index) {
        ready.store(true, Ordering::Release);
    }
}

/// kfd_chardev_init under the kfd_name parameter: "auto" takes /dev/kfd when nobody
/// holds that name (amdgpu not loaded) and falls back to Slate's own name otherwise.
fn register_chardev() -> Result<()> {
    // SAFETY: reads a module parameter.
    let auto = unsafe { slate_xtx_bridge_kfd_name_auto() } != 0;
    // SAFETY: process context; the bridge reads the topology through Rust exports.
    let first = status(unsafe { slate_xtx_bridge_kfd_register(topology::NODE_COUNT, auto as u32) });
    match first {
        // SAFETY: as above, under Slate's own name this time.
        Err(Error::Exists) if auto => status(unsafe { slate_xtx_bridge_kfd_register(topology::NODE_COUNT, 0) }),
        other => other,
    }
}

/// kgd2kfd_device_init's facts: gpu_id, the topology node and the queue limits.
#[inline(never)]
fn build_device(index: usize) -> Option<Result<KfdDevice>> {
    let mut facts = DeviceFacts::default();
    let mut cpu = KfdCpu::default();
    // SAFETY: fills a local structure; reads only kernel facts.
    unsafe { slate_xtx_bridge_kfd_cpu_facts(&mut cpu) };

    let local = with_memory(index, |state| (state.manager.kfd_local_vram(), state.manager.max_pfn()))?;
    let (pdev, drm, large_bar) = with_device(index, |bridge, device| {
        slate_xtx::device::info::snapshot(bridge, device, &mut facts);
        (
            device.objects.handle(ProbeStage::PciEnabled).unwrap_or(0),
            device.objects.handle(ProbeStage::DrmRegistered).unwrap_or(0),
            device.visible_vram_size >= device.vram_size,
        )
    })?;

    let mut pci = KfdPci::default();
    // SAFETY: pdev is the bound device's pci_dev; out is a local.
    unsafe { slate_xtx_bridge_kfd_pci_facts(pdev, &mut pci) };
    // SAFETY: drm is the bound device's registered drm_device.
    let render_minor = unsafe { slate_xtx_bridge_kfd_render_minor(drm) };

    let gpu_id = topology::generate_gpu_id(&GpuIdInputs {
        devfn: pci.devfn,
        subsystem_vendor: pci.subsystem_vendor,
        subsystem_device: pci.subsystem_device,
        domain: pci.domain,
        device: pci.device,
        bus: pci.bus,
        local_mem_size: local.0,
    });
    let mes_version = facts.firmware.mes_sched_version;
    // The debugger (KF12) and SVM (KF11, system memory) are served; per-queue reset is
    // not advertised.
    let debug_firmware = dbg::debug_firmware(mes_version);
    let (capability, debug_prop) = topology::capabilities(facts.pci_rev, true, true, true, debug_firmware);

    let topology_facts = TopologyFacts {
        gpu_id,
        gc: facts.gc,
        caches: facts.caches,
        cu_bitmap: facts.cu_bitmap,
        active_cu: facts.cu_active_number,
        mall_size: facts.mall_size,
        vendor_id: pci.vendor,
        device_id: pci.device,
        rev_id: facts.pci_rev,
        location_id: pci.bus << 8 | pci.devfn,
        domain: pci.domain,
        drm_render_minor: render_minor,
        max_engine_clk_mhz: facts.sclk_mhz.1,
        local_mem_bytes: local.0,
        large_bar,
        vram_width: facts.vram_width,
        mem_clk_max_mhz: facts.mclk_mhz.1,
        mec_fw_version: facts.firmware.files.mec,
        sdma_fw_version: facts.firmware.files.sdma,
        capability,
        capability2: 0,
        debug_prop,
        unique_id: 0,
        pcie_max_bandwidth: topology::pcie_bandwidth_mbytes(facts.pcie_gen, facts.pcie_lanes),
        pcie_atomics: pci.atomics != 0,
        cpu: CpuFacts {
            cores: cpu.cores,
            ram_bytes: cpu.ram_bytes,
            max_clock_mhz: cpu.max_clock_mhz,
            mem_width: cpu.mem_width,
            mem_clock_mhz: cpu.mem_clock_mhz,
            // kfd_update_system_properties: the virtual CRAT carries the DSDT's OEM fields.
            platform_oem: cpu.oem_table_id,
            platform_id: cpu.oem_id,
            platform_rev: cpu.oem_revision as u64,
        },
    };

    Some(Ok(KfdDevice {
        gpu_id,
        facts: topology_facts,
        pdev,
        drm,
        max_pfn: local.1,
        mec_fw_version: facts.firmware.files.mec,
        mes_version,
        cu_layout: CuLayout {
            shader_engines: facts.gc.max_shader_engines,
            sh_per_se: facts.gc.max_sh_per_se,
            active_cus: facts.cu_active_number,
            cu_bitmap: facts.cu_bitmap,
        },
        sdma: SdmaSlots::default(),
        gws_holder: None,
        watch_ids: 0,
        subsystem: (pci.subsystem_vendor, pci.subsystem_device),
        profiler: None,
    }))
}

/// Remove, before user queues and memory go: every process bound to the device lets
/// it go (its queues and buffers are freed by userq and memory detach right after),
/// and the character device goes with the last device.
pub fn detach(index: usize) {
    // SAFETY: waits for a pending attach work; no KFD lock is held.
    unsafe { slate_xtx_bridge_kfd_attach_cancel(index as u32) };
    if let Some(ready) = IRQ_READY.get(index) {
        ready.store(false, Ordering::Release);
    }
    // SAFETY: waits for the static work; no KFD lock is held.
    unsafe { slate_xtx_bridge_kfd_irq_cancel(index as u32) };
    migrate::cancel_gc(index);

    let unregister = with_kfd(|kfd| {
        for slot in 0..MAX_KFD_PROCESSES {
            let bound = kfd.processes.processes[slot].used
                && kfd.processes.processes[slot].pdd.as_ref().is_some_and(|pdd| pdd.device == index);
            if bound {
                forget_device_locked(kfd, slot);
            }
        }

        migrate::detach_locked(kfd, index);
        if let Some(device) = kfd.devices.get_mut(index) {
            *device = None;
        }

        let last = kfd.devices.iter().all(Option::is_none) && kfd.registered;
        if last {
            kfd.registered = false;
        }
        last
    });

    if unregister {
        // SAFETY: process context; open files hold the module, not the device.
        unsafe { slate_xtx_bridge_kfd_unregister() };
    }
    wake_waiters();
}

// ---- open and release

/// kfd_open: one process per address space.
pub fn open(mm: u64, tgid: u64) -> i64 {
    with_kfd(|kfd| match kfd.processes.open(mm, tgid) {
        Ok((slot, created)) => {
            if created {
                match KernelSlice::<Event>::new(EVENT_TABLE_ENTRIES) {
                    Ok(mut table) => {
                        kfd.event_states[slot] = EventState::init(&mut table);
                        kfd.events[slot] = Some(table);
                    }
                    Err(error) => {
                        kfd.processes.forget(slot);
                        return error.to_errno() as i64;
                    }
                }
            }
            if created {
                // SAFETY: copies the caller's command name into the process record.
                unsafe { slate_xtx_bridge_kfd_current_comm(kfd.processes.processes[slot].comm.as_mut_ptr()) };
                proc_files::created(kfd, slot, None);
            }
            let generation = kfd.processes.processes[slot].generation;
            encode_handle(slot, generation) as i64
        }
        Err(error) => error.to_errno() as i64,
    })
}

/// kfd_release: the last close tears the process down (kfd_process_wq_release).
pub fn release(handle: u64) {
    let Some((slot, generation)) = decode_handle(handle) else {
        return;
    };

    with_kfd(|kfd| {
        if kfd.processes.get(slot, generation).is_none() {
            return;
        }

        if kfd.processes.close(slot) {
            destroy_process_locked(kfd, slot);
        }
    });
    wake_waiters();
}

/// kfd_process_wq_release: the process's device half, tables and slot go.
/// A debugger going away can end the processes it held: those are torn down in the
/// same loop, never by recursion.
fn destroy_process_locked(kfd: &mut KfdState, slot: usize) {
    let mut pending = 1u64 << slot;
    while pending != 0 {
        let slot = pending.trailing_zeros() as usize;
        pending &= !(1 << slot);
        pending |= debug::release_locked(kfd, slot);
        release_device_locked(kfd, slot);
        proc_files::removed(slot);
        kfd.criu[slot] = criu::CriuState::EMPTY;
        kfd.events[slot] = None;
        kfd.allocations[slot] = None;
        kfd.event_states[slot] = EMPTY_EVENT_STATE;
        kfd.processes.forget(slot);
    }
}

/// kfd_ioctl_create_process: the calling file stops being the address space's primary
/// process and becomes a new secondary one with its own event table (and, after its own
/// ACQUIRE_VM, its own VM). Returns the file's new handle for the bridge to keep.
pub fn create_process(handle: u64, mm: u64) -> i64 {
    let Some((slot, generation)) = decode_handle(handle) else {
        return Error::InvalidArgument.to_errno() as i64;
    };

    let result = with_kfd(|kfd| -> Result<u64> {
        if kfd.processes.get(slot, generation).map(|process| process.mm) != Some(mm) {
            return Err(Error::InvalidArgument);
        }

        let table = KernelSlice::<Event>::new(EVENT_TABLE_ENTRIES)?;
        let (created, primary_gone) = kfd.processes.create_secondary(slot, generation)?;
        let mut table = table;
        kfd.event_states[created] = EventState::init(&mut table);
        kfd.events[created] = Some(table);
        proc_files::created(kfd, created, Some(slot));
        if primary_gone {
            destroy_process_locked(kfd, slot);
        }

        Ok(encode_handle(created, kfd.processes.processes[created].generation))
    });

    match result {
        Ok(handle) => handle as i64,
        Err(error) => error.to_errno() as i64,
    }
}

/// Remove's half of the teardown: the device is going, so the process only lets go of
/// the render-node file and forgets its buffers, queues and event page; userq and memory
/// detach free them right after. It never reaches MES or the memory manager, which keeps
/// remove's stack where it was before KFD.
#[inline(never)]
fn forget_device_locked(kfd: &mut KfdState, slot: usize) {
    proc_files::removed(slot);
    let Some(pdd) = kfd.processes.processes[slot].pdd.take() else {
        return;
    };
    if let Some(file) = pdd.file {
        set_file_owner(pdd.device, file, 0);
        proc_files::set_file(pdd.device, file, None);
    }

    svm::forget_locked(kfd, slot);
    kfd.criu[slot] = criu::CriuState::EMPTY;
    if let Some(table) = kfd.allocations[slot].as_mut() {
        for entry in table.iter().filter(|entry| entry.used) {
            userptr::retire(entry.notifier);
        }
        table.fill(Allocation::default());
    }
    kfd.queues[slot] = ProcessQueues::EMPTY;
    kfd.event_states[slot].page_handle = None;

    if pdd.filp != 0 {
        // SAFETY: drops the struct file reference ACQUIRE_VM took.
        unsafe { slate_xtx_bridge_kfd_file_put(pdd.filp) };
    }
}

/// kfd_process_destroy_pdds for one process: queues are destroyed (through MES when
/// the device is up), buffers unmapped and their handles closed, the trap handler page
/// freed and the render-node file let go. Called with the KFD lock held.
fn release_device_locked(kfd: &mut KfdState, slot: usize) {
    if kfd.processes.processes[slot].pdd.is_some_and(|pdd| pdd.file.is_some()) {
        smi_process(kfd, slot, false);
    }
    let Some(pdd) = kfd.processes.processes[slot].pdd.take() else {
        return;
    };
    if let Some(file) = pdd.file {
        set_file_owner(pdd.device, file, 0);
        proc_files::set_file(pdd.device, file, None);
    }
    let index = pdd.device;

    if let Some(file) = pdd.file {
        // Destroy all hardware queues FIRST so no running queue can DMA into
        // SVM or allocation pages while their mappings and buffers are torn down.
        for queue in kfd.queues[slot].entries.iter().filter(|queue| queue.used) {
            let _ = crate::userq::destroy(index, file, queue.userq_id);
        }

        // SVM ranges go next: their buffers are not in the allocation table.
        kfd.processes.processes[slot].pdd = Some(pdd);
        svm::release_locked(kfd, slot);
        kfd.processes.processes[slot].pdd = None;

        if let Some(table) = kfd.allocations[slot].as_mut() {
            for entry in table.iter_mut().filter(|entry| entry.used) {
                release_allocation(index, file, pdd.drm_file, entry, pdd.doorbells.map(|doorbells| doorbells.bo));
                *entry = Allocation::default();
            }
        }

        if let Some(doorbells) = pdd.doorbells {
            // SAFETY: drm_file is held by filp; no memory or device lock is held here.
            let _ = unsafe { slate_xtx_bridge_kfd_handle_delete(pdd.drm_file, doorbells.gem_handle) };
        }

        if let Some(bo) = pdd.cwsr_bo {
            let _ =
                with_memory(index, |state| state.manager.free_kernel_page(&mut state.bridge, &mut state.fences, bo));
        }
    }

    let mut profiler_gone = false;
    if let Some(device) = kfd.devices.get_mut(index).and_then(Option::as_mut) {
        for queue in kfd.queues[slot].entries.iter().filter(|queue| queue.used) {
            if let Some((engine, sdma_queue)) = queue.sdma {
                device.sdma.free(engine, sdma_queue);
            }
        }
        if device.gws_holder.is_some_and(|(holder, _)| holder == slot) {
            device.gws_holder = None;
        }
        // kfd_process_destroy_pdds: a profiler going away lets the device go.
        if device.profiler.is_some_and(|(holder, _)| holder == slot) {
            device.profiler = None;
            profiler_gone = true;
        }
    }
    kfd.queues[slot] = ProcessQueues::EMPTY;
    if profiler_gone {
        set_perfcount(kfd, index, false);
    }

    if pdd.filp != 0 {
        // SAFETY: drops the struct file reference ACQUIRE_VM took.
        unsafe { slate_xtx_bridge_kfd_file_put(pdd.filp) };
    }
}

/// The buffer size behind an allocation: an AQL queue buffer is mapped twice in a row
/// (amdgpu's AQL wraparound workaround), so its buffer is half the size asked for.
fn buffer_size(flags: u32, size: u64) -> Result<u64> {
    if flags & alloc_flags::AQL_QUEUE_MEM == 0 {
        return Ok(size);
    }
    match (size >> 1).next_multiple_of(GPU_PAGE_BYTES) {
        0 => Err(Error::InvalidArgument),
        half => Ok(half),
    }
}

/// map_bo_to_gpuvm or unmap_bo_from_gpuvm for each VA of an allocation (two for an AQL
/// queue buffer: its VA and right after the buffer).
fn map_allocation(state: &mut MemoryState, file: FileId, entry: &Allocation, map: bool) -> Result<()> {
    let second = if entry.flags & alloc_flags::AQL_QUEUE_MEM != 0 { 2 } else { 1 };
    let step = buffer_size(entry.flags, entry.size)?;
    let page_flags = process::map_flags(entry.flags);
    for copy in 0..second {
        let va = entry.va + copy * step;
        let done = if map {
            state.manager.kfd_map(&mut state.bridge, &mut state.fences, file, entry.bo, va, page_flags)
        } else {
            state.manager.kfd_unmap(&mut state.bridge, &mut state.fences, file, entry.bo, va)
        };
        if let Err(error) = done {
            if map && copy > 0 {
                let _ = state.manager.kfd_unmap(&mut state.bridge, &mut state.fences, file, entry.bo, entry.va);
            }
            return Err(error);
        }
    }
    Ok(())
}

/// One allocation's teardown: unmapped, unpinned, its GEM handle closed (the close
/// reaches memory through the GEM callbacks, so no memory lock is held then).
fn release_allocation(index: usize, file: FileId, drm_file: u64, entry: &Allocation, doorbell_bo: Option<BoId>) {
    let shared_doorbell = doorbell_bo == Some(entry.bo);

    let _ = with_memory(index, |state| {
        if entry.mapped {
            let _ = map_allocation(state, file, entry, false);
        }
        if entry.kernel_pinned {
            state.manager.kfd_unpin_kernel(entry.bo);
        }
    });

    if entry.mapped {
        let _ = flush_user_tlbs(index);
    }

    if !shared_doorbell {
        // SAFETY: drm_file is held by the process's file reference.
        let _ = unsafe { slate_xtx_bridge_kfd_handle_delete(drm_file, entry.gem_handle) };
    }
    userptr::retire(entry.notifier);
}

// ---- ioctls

/// The table shape of a command number for the bridge's copies.
pub fn ioctl_shape(number: u32) -> u32 {
    uapi::shape(number)
}

/// kfd_ioctl after the bridge copied the argument in: the caller must be the process
/// that opened the file (EBADF otherwise, as after a fork), or, for CRIU, the process
/// ptracing it; CRIU also needs CAP_CHECKPOINT_RESTORE or CAP_SYS_ADMIN (EACCES).
#[inline(never)]
pub fn ioctl(handle: u64, mm: u64, number: u32, arg: &mut [u8]) -> i32 {
    let Some(command) = command_of(number) else {
        return Error::InvalidArgument.to_errno();
    };
    let Some((slot, generation)) = decode_handle(handle) else {
        return Error::BadFile.to_errno();
    };

    let checkpoint_restore = command.ioctl == KfdIoctl::CriuOp;
    let owner = with_kfd(|kfd| {
        kfd.processes
            .get(slot, generation)
            .map(|process| (process.mm, process.tgid, process.pdd.as_ref().map(|pdd| pdd.device)))
    });
    let device = match owner {
        Some((owner_mm, tgid, device)) if owner_mm == mm || (checkpoint_restore && criu::traced_by_caller(tgid)) => {
            device
        }
        _ => return Error::BadFile.to_errno(),
    };
    if checkpoint_restore && !criu::caller_may_checkpoint() {
        return Error::PermissionDenied.to_errno();
    }

    // The device stays awake for the ioctl (runtime PM), as DRM ioctls keep it.
    let awake = match device.map(crate::power::AwakeGuard::take) {
        Some(Err(error)) => return error.to_errno(),
        Some(Ok(guard)) => guard,
        None => None,
    };
    if device.is_some_and(crate::recovery::is_device_lost) {
        return Error::NoDevice.to_errno();
    }

    let process = ProcessRef { slot, generation };
    let mut value = 0;
    let result = match command.ioctl {
        KfdIoctl::GetVersion => get_version(arg),
        KfdIoctl::AcquireVm => acquire_vm(process, arg),
        KfdIoctl::GetProcessApertures => get_apertures(process, arg),
        KfdIoctl::GetProcessAperturesNew => get_apertures_new(process, arg),
        KfdIoctl::SetMemoryPolicy => set_memory_policy(process, arg),
        KfdIoctl::SetXnackMode => set_xnack_mode(process, arg),
        KfdIoctl::RuntimeEnable => debug::runtime_enable(process, arg),
        KfdIoctl::GetClockCounters => get_clock_counters(process, arg),
        KfdIoctl::GetTileConfig => get_tile_config(process, arg),
        KfdIoctl::AvailableMemory => available_memory(process, arg),
        KfdIoctl::AllocMemoryOfGpu => alloc_memory(process, arg),
        KfdIoctl::FreeMemoryOfGpu => free_memory(process, arg),
        KfdIoctl::MapMemoryToGpu => map_memory(process, arg, true),
        KfdIoctl::UnmapMemoryFromGpu => map_memory(process, arg, false),
        KfdIoctl::CreateQueue => create_queue(process, arg),
        KfdIoctl::DestroyQueue => destroy_queue(process, arg),
        KfdIoctl::UpdateQueue => update_queue(process, arg),
        KfdIoctl::SetCuMask => set_cu_mask(process, arg),
        KfdIoctl::GetQueueWaveState => get_wave_state(process, arg),
        KfdIoctl::AllocQueueGws => alloc_queue_gws(process, arg),
        KfdIoctl::CreateEvent => create_event(process, arg),
        KfdIoctl::DestroyEvent => event_op(process, arg, EventOp::Destroy),
        KfdIoctl::SetEvent => event_op(process, arg, EventOp::Set),
        KfdIoctl::ResetEvent => event_op(process, arg, EventOp::Reset),
        KfdIoctl::WaitEvents => wait_events(process, arg),
        KfdIoctl::SetScratchBackingVa => set_scratch_backing_va(process, arg),
        KfdIoctl::SetTrapHandler => set_trap_handler(process, arg),
        KfdIoctl::Profiler => profiler(process, arg),
        KfdIoctl::SmiEvents => smi_events(process, arg),
        KfdIoctl::GetDmabufInfo => get_dmabuf_info(arg),
        KfdIoctl::ImportDmabuf => import_dmabuf(process, arg),
        KfdIoctl::ExportDmabuf => export_dmabuf(process, arg),
        KfdIoctl::Svm => svm::svm_ioctl(process, arg),
        // SUSPEND_QUEUES and RESUME_QUEUES return how many queues they moved.
        KfdIoctl::DbgTrap => debug::dbg_trap(process, arg).map(|count| value = count),
        KfdIoctl::CriuOp => criu::criu_ioctl(process, arg),
        // The deprecated debugger ioctls, and CREATE_PROCESS (the bridge serves it
        // before Rust sees the argument).
        KfdIoctl::DbgRegisterDeprecated
        | KfdIoctl::DbgUnregisterDeprecated
        | KfdIoctl::DbgAddressWatchDeprecated
        | KfdIoctl::DbgWaveControlDeprecated
        | KfdIoctl::CreateProcess => Err(Error::InvalidArgument),
    };

    drop(awake);
    match result {
        Ok(()) => value,
        Err(error) => error.to_errno(),
    }
}

/// A process named by its open file.
#[derive(Clone, Copy)]
struct ProcessRef {
    slot: usize,
    generation: u32,
}

/// The device half of a live process, bound to a device that is still attached.
#[derive(Clone, Copy)]
struct Bound {
    index: usize,
    /// The GPU id the process uses, and the device's own (they differ only after a CRIU
    /// restore onto another GPU; mmap offsets carry the device's).
    gpu_id: u32,
    device_gpu_id: u32,
    file: FileId,
    drm_file: u64,
}

impl ProcessRef {
    fn pdd<'a>(&self, kfd: &'a mut KfdState) -> Result<&'a mut ProcessDevice> {
        kfd.processes
            .get_mut(self.slot, self.generation)
            .ok_or(Error::BadFile)?
            .pdd
            .as_mut()
            .ok_or(Error::InvalidArgument)
    }

    /// kfd_process_device_data_by_id plus kfd_bind_process_to_device: the GPU id must
    /// be the process's and its VM acquired (ESRCH otherwise, as create_queue reports).
    fn bound(&self, kfd: &mut KfdState, gpu_id: u32) -> Result<Bound> {
        let pdd = self.pdd(kfd)?;
        if pdd.gpu_id != gpu_id {
            return Err(Error::InvalidArgument);
        }
        let file = pdd.file.ok_or(Error::NoProcess)?;
        let (index, drm_file) = (pdd.device, pdd.drm_file);

        let device_gpu_id = kfd.devices.get(index).and_then(Option::as_ref).ok_or(Error::NoDevice)?.gpu_id;

        Ok(Bound { index, gpu_id, device_gpu_id, file, drm_file })
    }

    /// The bound device half whatever the GPU id (the process has one device).
    fn bound_any(&self, kfd: &mut KfdState) -> Result<Bound> {
        let gpu_id = self.pdd(kfd)?.gpu_id;
        self.bound(kfd, gpu_id)
    }

    /// The bound device half by the device's own GPU id, which mmap offsets carry.
    fn bound_device(&self, kfd: &mut KfdState, device_gpu_id: u32) -> Result<Bound> {
        let bound = self.bound_any(kfd)?;
        if bound.device_gpu_id != device_gpu_id {
            return Err(Error::InvalidArgument);
        }
        Ok(bound)
    }
}

/// The device a GPU id names for a process (kfd_process_device_data_by_id): its own
/// device under the id it uses, else the device with that id.
fn device_index_for(kfd: &KfdState, process: ProcessRef, gpu_id: u32) -> Option<usize> {
    let pdd = kfd.processes.get(process.slot, process.generation).and_then(|entry| entry.pdd);
    match pdd {
        Some(pdd) if pdd.gpu_id == gpu_id => Some(pdd.device),
        _ => device_by_gpu_id(kfd, gpu_id).map(|(index, _)| index),
    }
}

/// The device with a GPU id.
fn device_by_gpu_id(kfd: &KfdState, gpu_id: u32) -> Option<(usize, KfdDevice)> {
    kfd.devices.iter().enumerate().find_map(|(index, device)| match device {
        Some(device) if device.gpu_id == gpu_id => Some((index, *device)),
        _ => None,
    })
}

/// The process's device half, made on first use for the only attached device
/// (kfd_create_process makes one pdd per node).
fn ensure_pdd(kfd: &mut KfdState, process: ProcessRef, gpu_id: u32) -> Result<()> {
    let (index, _) = device_by_gpu_id(kfd, gpu_id).ok_or(Error::InvalidArgument)?;
    let entry = kfd.processes.get_mut(process.slot, process.generation).ok_or(Error::BadFile)?;

    match entry.pdd.as_ref() {
        Some(pdd) if pdd.gpu_id == gpu_id => Ok(()),
        Some(_) => Err(Error::InvalidArgument),
        None => {
            entry.pdd = Some(ProcessDevice::new(index, gpu_id));
            Ok(())
        }
    }
}

fn get_version(arg: &mut [u8]) -> Result<()> {
    write_u32(arg, 0, uapi::IOCTL_MAJOR_VERSION)?;
    write_u32(arg, 4, uapi::IOCTL_MINOR_VERSION)
}

/// kfd_ioctl_acquire_vm and kfd_process_device_init_vm: the render-node file's VM
/// becomes the process's; its PASID, process context and the CWSR trap handler pages
/// are set up there (kfd_process_device_init_cwsr_dgpu).
#[inline(never)]
fn acquire_vm(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let fd = read_u32(arg, 0)?;
    let gpu_id = read_u32(arg, 4)?;
    let file = RenderFile::get(fd)?;

    let result = with_kfd(|kfd| bind_locked(kfd, process, gpu_id, &file));
    if result != Ok(true) {
        // The process did not keep the reference.
        file.put();
    }
    result.map(|_| ())
}

/// A render-node file an fd names, with a struct file reference taken.
struct RenderFile {
    drm: u64,
    drm_file: u64,
    file_id: u32,
    filp: u64,
}

impl RenderFile {
    fn get(fd: u32) -> Result<RenderFile> {
        let mut file = RenderFile { drm: 0, drm_file: 0, file_id: 0, filp: 0 };
        // SAFETY: looks the fd up in the caller's table and takes a reference on success.
        status(unsafe {
            slate_xtx_bridge_kfd_drm_file_get(fd, &mut file.drm, &mut file.drm_file, &mut file.file_id, &mut file.filp)
        })?;
        Ok(file)
    }

    fn put(&self) {
        // SAFETY: drops the reference get took, which nobody kept.
        unsafe { slate_xtx_bridge_kfd_file_put(self.filp) };
    }
}

/// Binds the process to the render-node file on the device with gpu_id (the device's
/// own id). Ok(true) when the process kept the file reference; Ok(false) when it had
/// already acquired the same file; EBUSY for another file.
fn bind_locked(kfd: &mut KfdState, process: ProcessRef, gpu_id: u32, render: &RenderFile) -> Result<bool> {
    ensure_pdd(kfd, process, gpu_id)?;
    let (index, device) = device_by_gpu_id(kfd, gpu_id).ok_or(Error::InvalidArgument)?;
    if device.drm != render.drm {
        return Err(Error::InvalidArgument);
    }

    let pdd = process.pdd(kfd)?;
    if pdd.file.is_some() {
        return if pdd.drm_file == render.drm_file { Ok(false) } else { Err(Error::Busy) };
    }

    // The allocation table first: nothing may fail once the process holds the file.
    if kfd.allocations[process.slot].is_none() {
        kfd.allocations[process.slot] = Some(KernelSlice::new(MAX_ALLOCATIONS)?);
    }
    let file = FileId(render.file_id);
    let cwsr = init_vm(index, file, device.max_pfn)?;
    let pdd = process.pdd(kfd)?;
    pdd.file = Some(file);
    pdd.drm_file = render.drm_file;
    pdd.filp = render.filp;
    pdd.cwsr_bo = Some(cwsr.bo);
    pdd.cwsr_vram = cwsr.vram_offset;
    pdd.tba_addr = process::cwsr_base(device.max_pfn);
    pdd.tma_addr = pdd.tba_addr + CWSR_TMA_OFFSET;

    smi_process(kfd, process.slot, true);
    let tgid = kfd.processes.processes[process.slot].tgid;
    set_file_owner(index, file, tgid << 16 | gpu_id as u64);
    proc_files::set_file(index, file, Some(process.slot));
    // kfd_process_device_init_cwsr_dgpu: the TMA says whether a debugger is attached.
    let debugged = kfd.debug[process.slot].enabled;
    debug::set_trap_debug_flag(kfd, process, debugged);
    Ok(true)
}

/// The per-process state in the file's VM: the user-queue process record (PASID,
/// process context page) and the trap handler pages at cwsr_base, read-only and
/// executable, the handler copied in.
fn init_vm(index: usize, file: FileId, max_pfn: u64) -> Result<KernelPage> {
    with_memory(index, |state| -> Result<KernelPage> {
        state.manager.kfd_acquire_vm(&mut state.bridge, file)?;
        ensure_proc_ctx(index, state, file).inspect_err(fail("process context"))?;

        let page = crate::userq::kernel_page(state, file, CWSR_TBA_TMA_SIZE)?;
        let mut words = [0u8; 4];
        let mut result = Ok(());
        for (word, value) in CWSR_TRAP_GFX11.iter().enumerate() {
            words.copy_from_slice(&value.to_le_bytes());
            if let Err(error) = state.bridge.vram_write(page.vram_offset + word as u64 * 4, &words) {
                result = Err(error);
                break;
            }
        }

        let va = process::cwsr_base(max_pfn);
        let flags = VM_PAGE_READABLE | VM_PAGE_EXECUTABLE | VM_MTYPE_UC;
        result = result.and_then(|()| {
            state.manager.userq_map_kernel_page(&mut state.bridge, &mut state.fences, file, page.bo, va, flags)
        });

        match result {
            Ok(()) => Ok(page),
            Err(error) => {
                state.manager.free_kernel_page(&mut state.bridge, &mut state.fences, page.bo);
                Err(error)
            }
        }
    })
    .ok_or(Error::NoDevice)?
}

/// amdgpu_userq_mgr_init's PASID and process context for the file, shared with any
/// DRM user queues the same file has.
fn ensure_proc_ctx(index: usize, state: &mut MemoryState, file: FileId) -> Result<()> {
    let has_ctx =
        with_device(index, |_, device| -> Result<bool> { Ok(device.userq.open_process(file.0)?.proc_ctx.is_some()) })
            .ok_or(Error::NoDevice)??;

    if has_ctx {
        return Ok(());
    }

    let page = crate::userq::mes_page(index, state, crate::userq::MesPageKind::ProcCtx)?;
    let pd_addr = state.manager.vm(file)?.pd_address();
    let kept = with_device(index, |_, device| match device.userq.process_mut(file.0) {
        Some(process) if process.proc_ctx.is_none() => {
            process.proc_ctx = Some(page);
            process.pd_addr = pd_addr;
            true
        }
        _ => false,
    });

    if kept != Some(true) {
        crate::userq::recycle_mes_page(index, crate::userq::MesPageKind::ProcCtx, page);
    }
    Ok(())
}

/// The process's apertures for each of its devices.
fn apertures_of(kfd: &mut KfdState, process: ProcessRef) -> Result<Option<uapi::Apertures>> {
    let pdd = kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?.pdd;
    Ok(pdd.and_then(|pdd| {
        kfd.devices
            .get(pdd.device)
            .and_then(|device| device.as_ref())
            .map(|device| process::apertures(pdd.gpu_id, device.max_pfn))
    }))
}

/// kfd_ioctl_get_process_apertures (deprecated, at most seven nodes in the argument).
fn get_apertures(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let found = with_kfd(|kfd| apertures_of(kfd, process))?;
    let count = found.is_some() as u32;

    if let Some(apertures) = found {
        apertures.write(&mut arg[..APERTURES_BYTES])?;
    }
    write_u32(arg, uapi::NUM_OF_SUPPORTED_GPUS * APERTURES_BYTES, count)
}

/// kfd_ioctl_get_process_apertures_new: num_of_nodes 0 asks for the count; otherwise up
/// to that many entries are copied to the user array.
fn get_apertures_new(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let pointer = read_u64(arg, 0)?;
    let wanted = read_u32(arg, 8)?;
    let found = with_kfd(|kfd| -> Result<Option<uapi::Apertures>> {
        if let Some(gpu_id) = kfd.devices.iter().flatten().map(|device| device.gpu_id).next() {
            ensure_pdd(kfd, process, gpu_id)?;
        }
        apertures_of(kfd, process)
    })?;
    let count = found.is_some() as u32;

    if wanted == 0 || count == 0 {
        return write_u32(arg, 8, count);
    }

    let mut entry = [0u8; APERTURES_BYTES];
    if let Some(apertures) = found {
        apertures.write(&mut entry)?;
    }
    KernelUser.copy_to_user(pointer, &entry)?;
    write_u32(arg, 8, count.min(wanted))
}

/// kfd_ioctl_set_memory_policy: GFX 11 under MES keeps only the default policy, which
/// MES applies from the process's sh_mem_config.
fn set_memory_policy(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let gpu_id = read_u32(arg, 16)?;
    let default_policy = read_u32(arg, 20)?;
    let alternate_policy = read_u32(arg, 24)?;
    let valid = |policy: u32| policy == uapi::CACHE_POLICY_COHERENT || policy == uapi::CACHE_POLICY_NONCOHERENT;

    if !valid(default_policy) || !valid(alternate_policy) {
        return Err(Error::InvalidArgument);
    }

    with_kfd(|kfd| {
        let pdd = process.pdd(kfd)?;
        if pdd.gpu_id != gpu_id {
            return Err(Error::InvalidArgument);
        }
        pdd.default_policy_coherent = default_policy == uapi::CACHE_POLICY_COHERENT;
        Ok(())
    })
}

/// kfd_ioctl_set_xnack_mode: GFX 11.0.0 runs without XNACK, so only 0 is accepted; a
/// negative value queries.
fn set_xnack_mode(_process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let requested = read_u32(arg, 0)? as i32;

    if requested > 0 {
        return Err(Error::NotPermitted);
    }
    write_u32(arg, 0, 0)
}

/// kfd_ioctl_get_clock_counters: the GPU's golden TSC, the CPU's raw monotonic clock
/// and its frequency in nanoseconds.
fn get_clock_counters(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let gpu_id = read_u32(arg, 32)?;
    let index = with_kfd(|kfd| -> Result<usize> {
        kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
        device_index_for(kfd, process, gpu_id).ok_or(Error::InvalidArgument)
    })?;

    let gpu = with_device(index, |bridge, device| {
        with_user_queues(bridge, device, |hw, _, _, _, _| slate_xtx::device::info::golden_tsc(hw))
    })
    .and_then(|read| read.ok())
    .and_then(|read| read.ok())
    .unwrap_or(0);
    let cpu = KernelUser.monotonic_ns();

    write_u64(arg, 0, gpu)?;
    write_u64(arg, 8, cpu)?;
    write_u64(arg, 16, cpu)?;
    write_u64(arg, 24, NS_PER_SECOND)
}

/// kfd_ioctl_get_tile_config: GFX 11 has no tile mode tables; the arrays come back
/// zero and the address config is reported.
fn get_tile_config(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let tile_pointer = read_u64(arg, 0)?;
    let macro_pointer = read_u64(arg, 8)?;
    let tiles = read_u32(arg, 16)?.min(TILE_CONFIGS);
    let macros = read_u32(arg, 20)?.min(MACRO_TILE_CONFIGS);
    let gpu_id = read_u32(arg, 24)?;
    let index = with_kfd(|kfd| {
        kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
        device_index_for(kfd, process, gpu_id).ok_or(Error::InvalidArgument)
    })?;
    let gb_addr = with_device(index, |_, device| device.gfx.config.gb_addr_config).unwrap_or(0);

    let zeros = [0u8; TILE_CONFIGS as usize * 4];
    if tiles > 0 {
        KernelUser.copy_to_user(tile_pointer, &zeros[..tiles as usize * 4])?;
    }
    if macros > 0 {
        KernelUser.copy_to_user(macro_pointer, &zeros[..macros as usize * 4])?;
    }

    write_u32(arg, 16, tiles)?;
    write_u32(arg, 20, macros)?;
    write_u32(arg, 28, gb_addr)?;
    write_u32(arg, 32, 0)?;
    write_u32(arg, 36, 0)
}

/// kfd_ioctl_get_available_memory with the reserve: what the process may still place
/// in VRAM without touching the desktop's or other reservations.
fn available_memory(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let gpu_id = read_u32(arg, 8)?;
    let bound = with_kfd(|kfd| process.bound(kfd, gpu_id))?;
    let available =
        with_memory(bound.index, |state| state.manager.kfd_available_vram(bound.file)).ok_or(Error::NoDevice)?;

    write_u64(arg, 0, available)
}

// ---- memory

/// kfd_ioctl_alloc_memory_of_gpu. VRAM and GTT become GEM buffers of the bound file;
/// the doorbell slice is the process's own. Userptr pages come through HMM under a
/// notifier (kernel/kfd_userptr.rs), the MMIO remap page from the register BAR.
#[inline(never)]
fn alloc_memory(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let args = AllocArgs::parse(arg)?;
    let external = args.flags & (alloc_flags::USERPTR | alloc_flags::MMIO_REMAP) != 0;
    if args.flags & alloc_flags::MMIO_REMAP != 0 && args.size != GPU_PAGE_BYTES {
        return Err(Error::InvalidArgument);
    }

    // Userptr and MMIO pages are got before the KFD lock: faulting takes mmap_lock, and
    // mmap of /dev/slate_kfd takes the KFD lock under it.
    let mut pinned = None;
    let mut watch = None;
    if external {
        let (device, bound) = with_kfd(|kfd| -> Result<(KfdDevice, Bound)> {
            let bound = process.bound(kfd, args.gpu_id)?;
            Ok((kfd.devices[bound.index].ok_or(Error::NoDevice)?, bound))
        })?;
        if args.flags & alloc_flags::USERPTR != 0 {
            let user = userptr::get(&bound, device.drm, 0, args.user_address, args.size)?;
            pinned = Some(user.pinned);
            watch = Some((user.notifier, user.seq));
        } else {
            pinned = Some(pin_mmio(device.drm, device.pdev)?);
        }
    }

    let result = with_kfd(|kfd| {
        let bound = process.bound(kfd, args.gpu_id)?;
        let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
        let index = process::free_allocation(table)?;

        let entry = if let Some(taken) = pinned.take() {
            let (bo, handle) = adopt_pinned(&bound, taken)?;
            let offset = if args.flags & alloc_flags::MMIO_REMAP != 0 {
                uapi::MMAP_TYPE_MMIO | mmap_gpu_id(bound.device_gpu_id)
            } else {
                args.user_address
            };
            (
                Allocation {
                    used: true,
                    bo,
                    gem_handle: handle,
                    va: args.va_addr,
                    size: args.size,
                    flags: args.flags,
                    user_addr: if args.flags & alloc_flags::USERPTR != 0 { args.user_address } else { 0 },
                    notifier: watch.map_or(0, |(notifier, _)| notifier),
                    seq: watch.take().map_or(0, |(_, seq)| seq),
                    ..Allocation::default()
                },
                offset,
            )
        } else if args.flags & alloc_flags::DOORBELL != 0 {
            if args.size != DOORBELL_SLICE_BYTES {
                return Err(Error::InvalidArgument);
            }
            let doorbells = ensure_doorbells(kfd, process, &bound)?;
            let mmap = uapi::MMAP_TYPE_DOORBELL | mmap_gpu_id(bound.device_gpu_id);
            (
                Allocation {
                    used: true,
                    bo: doorbells.bo,
                    gem_handle: doorbells.gem_handle,
                    va: args.va_addr,
                    size: args.size,
                    flags: args.flags,
                    ..Allocation::default()
                },
                mmap,
            )
        } else {
            let plan = process::gem_plan(args.flags)?;
            let bytes = buffer_size(args.flags, args.size)?;
            let (bo, pending, offset) = with_memory(bound.index, |state| {
                state.manager.kfd_create(
                    &mut state.bridge,
                    &mut state.fences,
                    bound.file,
                    bytes,
                    plan.domain,
                    plan.flags,
                )
            })
            .ok_or(Error::NoDevice)??;
            let handle = pending.publish(&mut KernelUser)?;
            (
                Allocation {
                    used: true,
                    bo,
                    gem_handle: handle,
                    va: args.va_addr,
                    size: args.size,
                    flags: args.flags,
                    ..Allocation::default()
                },
                offset,
            )
        };

        let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
        table[index] = entry.0;
        if entry.0.flags & alloc_flags::VRAM != 0 {
            proc_files::vram_changed(process.slot, entry.0.size, true);
        }
        uapi::write_alloc_result(arg, make_handle(bound.gpu_id, index as u32), entry.1)
    });

    // Pages the call did not get as far as adopting go back, with their notifier.
    if let Some(left) = pinned {
        left.abort();
    }
    if let Some((notifier, _)) = watch {
        userptr::release(notifier);
    }
    result
}

/// Outside memory not yet adopted (userptr pages HMM faulted in, or the MMIO page): the
/// bridge's GEM object and page array.
#[derive(Clone, Copy)]
struct Pinned {
    gem: u64,
    pages: u64,
    size: u64,
}

impl Pinned {
    /// Gives pages nobody adopted back to the bridge.
    fn abort(self) {
        // SAFETY: nothing adopted the objects, so they are still the bridge's.
        unsafe { slate_xtx_bridge_kfd_userptr_abort(self.gem, self.pages) };
    }
}

/// The MMIO_REMAP half of amdgpu_amdkfd_gpuvm_alloc_memory_of_gpu: the HDP flush page
/// of the register BAR.
fn pin_mmio(drm: u64, pdev: u64) -> Result<Pinned> {
    let (mut gem, mut pages) = (0u64, 0u64);
    let offset = MMIO_REG_HOLE_OFFSET as u64;
    // SAFETY: pdev is the bound device's pci_dev; outputs are locals.
    status(unsafe { slate_xtx_bridge_kfd_mmio_pin(drm, pdev, REGISTER_BAR_INDEX, offset, &mut gem, &mut pages) })?;
    Ok(Pinned { gem, pages, size: GPU_PAGE_BYTES })
}

/// The adopting half: the memory manager takes the pages as a GTT buffer that never
/// moves (charged to GTT), and the bound file gets a handle. On failure the pages go
/// back to the bridge. Returns the buffer and the handle.
fn adopt_pinned(bound: &Bound, pinned: Pinned) -> Result<(BoId, u32)> {
    let adopted = with_memory(bound.index, |state| {
        state.manager.import_with_flags(
            &mut state.bridge,
            pinned.gem,
            pinned.pages,
            pinned.size,
            slate_xtx::memory::bo::create::PREEMPTIBLE,
        )
    });
    let id = match adopted {
        Some(Ok(id)) => id,
        other => {
            pinned.abort();
            return Err(other.map_or(Error::NoDevice, |result| result.err().unwrap_or(Error::NoDevice)));
        }
    };

    let mut handle = 0;
    // SAFETY: gem is the adopted object; drm_file is held by the process.
    status(unsafe { slate_xtx_bridge_kfd_userptr_publish(pinned.gem, id.to_raw(), bound.drm_file, &mut handle) })?;
    Ok((id, handle))
}

/// The KFD flags a buffer found by dma-buf gets (import_obj_create): its domain,
/// writable and executable.
fn imported_flags(domain: Domain) -> u32 {
    let memory = if domain == Domain::Vram { alloc_flags::VRAM } else { alloc_flags::GTT };
    memory | alloc_flags::WRITABLE | alloc_flags::EXECUTABLE
}

/// kfd_ioctl_get_dmabuf_info: size, GPU, flags and metadata of a dma-buf this device
/// exported; any other dma-buf is EINVAL, as for a non-amdgpu exporter upstream.
fn get_dmabuf_info(arg: &mut [u8]) -> Result<()> {
    let metadata_pointer = read_u64(arg, 8)?;
    let room = read_u32(arg, 16)?;
    let fd = read_u32(arg, 28)?;
    let device = with_kfd(|kfd| kfd.devices.iter().flatten().next().copied()).ok_or(Error::InvalidArgument)?;
    let index = with_kfd(|kfd| kfd.devices.iter().position(Option::is_some)).ok_or(Error::NoDevice)?;
    let (mut raw, mut size) = (0u64, 0u64);

    // SAFETY: looks the fd up and drops the reference before returning.
    status(unsafe { slate_xtx_bridge_kfd_dmabuf_info(device.drm, fd, &mut raw, &mut size) })?;
    let id = BoId::from_raw(raw).ok_or(Error::InvalidArgument)?;
    let (domain, metadata) =
        with_memory(index, |state| -> Result<_> { Ok((state.manager.kfd_domain(id)?, state.manager.metadata(id)?.1)) })
            .ok_or(Error::NoDevice)??;

    let used = metadata.size_bytes;
    if metadata_pointer != 0 && room >= used && used > 0 {
        for (word, value) in metadata.data.iter().enumerate().take((used as usize).div_ceil(4)) {
            let bytes = value.to_le_bytes();
            let length = (used as usize - word * 4).min(4);
            KernelUser.copy_to_user(metadata_pointer + word as u64 * 4, &bytes[..length])?;
        }
    }

    write_u64(arg, 0, size)?;
    write_u32(arg, 16, used)?;
    write_u32(arg, 20, device.gpu_id)?;
    write_u32(arg, 24, imported_flags(domain))
}

/// kfd_ioctl_import_dmabuf: the dma-buf's buffer gets a handle in the bound file and a
/// KFD handle at the asked VA (mapped later, as any allocation).
fn import_dmabuf(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let va = read_u64(arg, 0)?;
    let gpu_id = read_u32(arg, 16)?;
    let fd = read_u32(arg, 20)?;

    with_kfd(|kfd| {
        let bound = process.bound(kfd, gpu_id)?;
        let device = kfd.devices[bound.index].ok_or(Error::NoDevice)?;
        let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
        let index = process::free_allocation(table)?;
        let mut gem_handle = 0;

        // SAFETY: drm_file is held by the process; the bridge takes its own references.
        status(unsafe { slate_xtx_bridge_kfd_dmabuf_import(device.drm, bound.drm_file, fd, &mut gem_handle) })?;
        let found = with_memory(bound.index, |state| -> Result<(BoId, u64, Domain)> {
            let bo = state.manager.lookup(&mut state.bridge, bound.file, gem_handle)?;
            Ok((bo.id, bo.size(), state.manager.kfd_domain(bo.id)?))
        })
        .ok_or(Error::NoDevice)?;

        let (bo, size, domain) = match found {
            Ok(found) => found,
            Err(error) => {
                // SAFETY: the handle was just made in the held file.
                let _ = unsafe { slate_xtx_bridge_kfd_handle_delete(bound.drm_file, gem_handle) };
                return Err(error);
            }
        };

        let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
        table[index] =
            Allocation { used: true, bo, gem_handle, va, size, flags: imported_flags(domain), ..Allocation::default() };
        write_u64(arg, 8, make_handle(gpu_id, index as u32))
    })
}

/// kfd_ioctl_export_dmabuf: a dma-buf fd for one of the process's allocations.
fn export_dmabuf(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let handle = read_u64(arg, 0)?;
    let flags = read_u32(arg, 8)?;

    let fd = with_kfd(|kfd| -> Result<i32> {
        let bound = process.bound(kfd, handle_gpu_id(handle))?;
        let table = kfd.allocations[process.slot].as_ref().ok_or(Error::NoProcess)?;
        let entry =
            table.get(handle_index(handle) as usize).filter(|entry| entry.used).ok_or(Error::InvalidArgument)?;
        if entry.flags & (alloc_flags::DOORBELL | alloc_flags::MMIO_REMAP | alloc_flags::USERPTR) != 0 {
            return Err(Error::InvalidArgument);
        }

        // SAFETY: drm_file is held by the process; the new fd owns the dma-buf.
        let fd = unsafe { slate_xtx_bridge_kfd_dmabuf_export(bound.drm_file, entry.gem_handle, flags) };
        status(fd)?;
        Ok(fd)
    })?;

    write_u32(arg, 12, fd as u32)
}

/// kfd_ioctl_free_memory_of_gpu: a mapped buffer, or the event page, cannot be freed.
fn free_memory(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let handle = read_u64(arg, 0)?;

    with_kfd(|kfd| {
        if kfd.event_states[process.slot].page_handle == Some(handle) {
            return Err(Error::InvalidArgument);
        }

        let bound = process.bound(kfd, handle_gpu_id(handle))?;
        let doorbell_bo = process.pdd(kfd)?.doorbells.map(|doorbells| doorbells.bo);
        let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
        let entry =
            table.get_mut(handle_index(handle) as usize).filter(|entry| entry.used).ok_or(Error::InvalidArgument)?;

        if entry.mapped {
            return Err(Error::Busy);
        }

        let taken = *entry;
        *entry = Allocation::default();
        if taken.flags & alloc_flags::VRAM != 0 {
            proc_files::vram_changed(process.slot, taken.size, false);
        }
        release_allocation(bound.index, bound.file, bound.drm_file, &taken, doorbell_bo);
        Ok(())
    })
}

/// kfd_ioctl_map_memory_to_gpu and kfd_ioctl_unmap_memory_from_gpu: the device ids
/// must all be this process's GPU; the buffer is mapped (once) at its VA or unmapped,
/// and the TLBs of the user VMIDs flushed after an unmap.
#[inline(never)]
fn map_memory(process: ProcessRef, arg: &mut [u8], map: bool) -> Result<()> {
    let args = MapArgs::parse(arg)?;
    let mut ids = [0u8; uapi::MAX_MAP_DEVICES as usize * 4];
    let bytes = args.n_devices as usize * 4;
    KernelUser.copy_from_user(args.device_ids, &mut ids[..bytes])?;

    let mut result = Err(Error::Busy);
    for _ in 0..4 {
        enum Step {
            Done(u32, Option<(usize, u32)>),
            Revalidate(usize, usize),
        }

        let step = with_kfd(|kfd| -> Result<Step> {
            let gpu_id = handle_gpu_id(args.handle);
            for id in 0..args.n_devices as usize {
                if read_u32(&ids, id * 4)? != gpu_id {
                    return Err(Error::InvalidArgument);
                }
            }

            let bound = process.bound(kfd, gpu_id)?;
            let entry_index = handle_index(args.handle) as usize;
            let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
            let entry = table.get_mut(entry_index).filter(|entry| entry.used).ok_or(Error::InvalidArgument)?;

            let mut flush = None;
            if entry.mapped != map {
                let held = *entry;
                let is_userptr = map && held.flags & alloc_flags::USERPTR != 0 && held.notifier != 0;
                let mapped = with_memory(bound.index, |state| {
                    if is_userptr {
                        let _hmm = HmmReadGuard::lock(bound.index);
                        if userptr::stale(held.notifier, held.seq) {
                            return Err(Error::Again);
                        }
                        map_allocation(state, bound.file, &held, true)
                    } else {
                        map_allocation(state, bound.file, &held, map)
                    }
                })
                .ok_or(Error::NoDevice)?;
                match mapped {
                    Ok(()) => {
                        if !map {
                            // Flush GPU TLBs before releasing slate_kfd_mutex and marking
                            // entry.mapped = false so a concurrent free_memory cannot
                            // free backing pages before UTCL2 is invalidated.
                            let _ = flush_user_tlbs_with(bound.index, TLB_FLUSH_HEAVYWEIGHT);
                        } else {
                            flush = Some((bound.index, slate_xtx::ip::gmc11::FLUSH_TYPE_LEGACY));
                        }
                        entry.mapped = map;
                    }
                    Err(Error::Again) if is_userptr => return Ok(Step::Revalidate(bound.index, entry_index)),
                    Err(error) => return Err(error),
                }
            }

            Ok(Step::Done(args.n_devices, flush))
        })?;

        match step {
            Step::Done(done, flush_device) => {
                if let Some((index, flush_type)) = flush_device {
                    let _ = flush_user_tlbs_with(index, flush_type);
                }
                result = uapi::write_n_success(arg, done);
                break;
            }
            Step::Revalidate(index, entry_index) => {
                userptr::revalidate_entry(process, index, entry_index)?;
            }
        }
    }
    result
}

/// MES assigns user VMIDs dynamically (VMIDs 8..15). Always invalidate all user VMIDs
/// on both hubs — never skip when `active_count() == 0`, because evicted queues still
/// leave stale UTCL2 entries cached for their PASID/VMID across restore.
/// Prefers MES when ready and not in backoff, and falls back to direct MMHUB+GFXHUB
/// register invalidation (with GFXOFF disallowed) so TLB invalidation never silently skips.
#[inline(never)]
pub(crate) fn flush_user_tlbs_locked(
    index: usize,
    bridge: &mut crate::KernelProbe,
    device: &mut slate_xtx::device::probe::ProbedDevice,
    flush_type: u32,
) -> Result<()> {
    if device.recovery.device_lost {
        return Err(Error::NoDevice);
    }

    if device.submit.mes.sched_ready && !crate::recovery::mes_backoff_active(index) {
        let mes_result = with_user_queues(bridge, device, |hw, s, _, _, _| {
            let mut pending = VMID_UQ_MASK;
            while pending != 0 {
                let vmid = pending.trailing_zeros();
                slate_xtx::ip::mes11::flush_tlb(hw, s, vmid, flush_type)?;
                pending &= pending - 1;
            }
            Ok(())
        })
        .flatten();
        match mes_result {
            Ok(()) => return Ok(()),
            Err(error) => {
                if error == Error::TimedOut {
                    crate::recovery::note_mes_timeout(index);
                }
                log(
                    LOG_WARNING,
                    format_args!("KFD MES TLB flush failed ({:?}), falling back to direct hub flush", error),
                );
            }
        }
    }

    let _ = slate_xtx::device::probe::gfxoff_control(bridge, device, false);
    let direct = with_user_queues(bridge, device, |hw, _, _, _, _| {
        let mut pending = VMID_UQ_MASK;
        while pending != 0 {
            let vmid = pending.trailing_zeros();
            slate_xtx::ip::vmhub::flush_tlb(hw, &slate_xtx::ip::vmhub::MMHUB_REGS, vmid, flush_type)?;
            slate_xtx::ip::vmhub::flush_tlb(hw, &slate_xtx::ip::vmhub::GFXHUB_REGS, vmid, flush_type)?;
            pending &= pending - 1;
        }
        Ok(())
    })
    .flatten();
    let _ = slate_xtx::device::probe::gfxoff_control(bridge, device, true);
    crate::power::poll(index, device);
    direct
}

#[inline(never)]
fn flush_user_tlbs(index: usize) -> bool {
    flush_user_tlbs_with(index, TLB_FLUSH_HEAVYWEIGHT)
}

#[inline(never)]
fn flush_user_tlbs_with(index: usize, flush_type: u32) -> bool {
    match with_device(index, |bridge, device| flush_user_tlbs_locked(index, bridge, device, flush_type)) {
        Some(Ok(())) => true,
        Some(Err(error)) => {
            log(LOG_WARNING, format_args!("KFD TLB flush failed: {:?}", error));
            false
        }
        None => false,
    }
}

/// kfd_alloc_process_doorbells: the two-page slice, a doorbell buffer of the file.
fn ensure_doorbells(kfd: &mut KfdState, process: ProcessRef, bound: &Bound) -> Result<Doorbells> {
    if let Some(doorbells) = process.pdd(kfd)?.doorbells {
        return Ok(doorbells);
    }

    let (bo, pending, first) = with_memory(bound.index, |state| {
        state.manager.kfd_create_doorbells(&mut state.bridge, bound.file, DOORBELL_SLICE_BYTES)
    })
    .ok_or(Error::NoDevice)??;

    let doorbells = Doorbells::new(bo, pending.publish(&mut KernelUser)?, first);
    process.pdd(kfd)?.doorbells = Some(doorbells);
    Ok(doorbells)
}

// ---- queues

/// kfd_ioctl_create_queue's pr_debug of a failing step, as a warning.
fn fail(step: &'static str) -> impl Fn(&Error) {
    move |error: &Error| log(LOG_WARNING, format_args!("kfd: create queue: {} failed: {:?}", step, error))
}

/// kfd_ioctl_create_queue through pqm_create_queue and add_queue_mes.
#[inline(never)]
fn create_queue(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let args = QueueArgs::parse(arg).inspect_err(fail("arguments"))?;

    let notify = with_kfd(|kfd| -> Result<debug::Notify> {
        let bound = process.bound(kfd, args.gpu_id).inspect_err(fail("gpu id"))?;
        let device = kfd.devices[bound.index].ok_or(Error::NoDevice)?;
        let doorbells = ensure_doorbells(kfd, process, &bound).inspect_err(fail("doorbells"))?;
        let queue_id = kfd.queues[process.slot].free_queue_id()?;
        let free_slot = kfd.queues[process.slot].free_entry()?;

        // allocate_sdma_queue and allocate_doorbell.
        let mut sdma = None;
        let doorbell_id = match args.kind {
            QueueKind::Compute => process.pdd(kfd)?.doorbells.as_mut().ok_or(Error::NoDevice)?.alloc_cp()?,
            QueueKind::SdmaXgmi => return Err(Error::InvalidArgument),
            QueueKind::Sdma | QueueKind::SdmaByEngineId => {
                let engine = (args.kind == QueueKind::SdmaByEngineId).then_some(args.sdma_engine_id);
                if engine.is_some_and(|engine| engine >= process::SDMA_ENGINES) {
                    return Err(Error::InvalidArgument);
                }
                let device = kfd.devices[bound.index].as_mut().ok_or(Error::NoDevice)?;
                let (engine, queue) = device.sdma.alloc(engine)?;
                sdma = Some((engine, queue));
                process::sdma_doorbell_id(engine, queue)?
            }
        };

        let release_ids = |kfd: &mut KfdState| {
            if let Ok(pdd) = process.pdd(kfd) {
                if let Some(doorbells) = pdd.doorbells.as_mut() {
                    doorbells.free(doorbell_id, args.kind);
                }
            }
            if let (Some((engine, queue)), Some(device)) = (sdma, kfd.devices[bound.index].as_mut()) {
                device.sdma.free(engine, queue);
            }
        };

        let trap = {
            let pdd = process.pdd(kfd)?;
            (pdd.tba_addr, pdd.tma_addr)
        };
        let dbg_wa = debug::queue_needs_workaround(kfd, process.slot) && args.kind == QueueKind::Compute;
        let created = create_queue_hw(
            &bound,
            &device,
            doorbells.bo,
            trap,
            &args,
            doorbells.dword_index(doorbell_id),
            sdma,
            dbg_wa,
        );
        let userq_id = match created {
            Ok(id) => id,
            Err(error) => {
                fail("hardware queue")(&error);
                release_ids(kfd);
                return Err(error);
            }
        };

        kfd.queues[process.slot].entries[free_slot] = ProcessQueue {
            used: true,
            queue_id,
            kind: args.kind,
            doorbell_id,
            slot: 0,
            userq_id,
            sdma,
            gws: false,
            // pqm_create_queue: a new queue waits for the debugger to see it.
            exception_status: dbg::ec_mask(dbg::EC_QUEUE_NEW),
            suspended: false,
            shape: queue_shape(&args),
        };
        let info = proc_files::QueueInfo {
            queue_id,
            kind: slate_xtx::kfd::criu::queue_type_of(args.kind),
            size: args.queue_size,
            sdma_rptr: if sdma.is_some() { args.read_ptr } else { 0 },
            doorbell: doorbells.dword_index(doorbell_id),
        };
        proc_files::queue_added(process.slot, process.generation, free_slot, &info);

        let doorbell_offset = uapi::MMAP_TYPE_DOORBELL
            | mmap_gpu_id(bound.device_gpu_id)
            | (doorbell_id * process::DOORBELL_BYTES) as u64;
        uapi::write_queue_created(arg, queue_id, doorbell_offset)?;
        Ok(debug::queue_created(kfd, process.slot, queue_id))
    })?;

    notify.send();
    Ok(())
}

/// What a queue was made with (struct queue_properties), for snapshots and CRIU.
fn queue_shape(args: &QueueArgs) -> QueueShape {
    QueueShape {
        ring_base: args.queue_address,
        ring_size: args.queue_size,
        write_ptr: args.write_ptr,
        read_ptr: args.read_ptr,
        eop_address: args.eop_address,
        eop_size: args.eop_size,
        ctx_save_restore_address: args.ctx_save_restore_address,
        ctx_save_restore_size: args.ctx_save_restore_size,
        ctl_stack_size: args.ctl_stack_size,
        priority: args.priority,
        percent: args.queue_percent,
        aql: args.format == QueueFormat::Aql,
    }
}

/// kfd_queue_acquire_buffers, the MQD and gang pages and the MES map, under the
/// memory and device locks. Returns the queue's id in the user-queue table.
#[allow(clippy::too_many_arguments)]
fn create_queue_hw(
    bound: &Bound,
    device: &KfdDevice,
    doorbell_bo: BoId,
    trap: (u64, u64),
    args: &QueueArgs,
    doorbell_index: u32,
    sdma: Option<(u32, u32)>,
    dbg_wa: bool,
) -> Result<u32> {
    let sizes = topology::cwsr_sizes(device.facts.active_cu);
    let compute = args.kind == QueueKind::Compute;
    let hw_ip = if compute { HW_IP_COMPUTE } else { HW_IP_DMA };
    let file = bound.file;
    let index = bound.index;

    let created = with_memory(index, |state| -> Result<(u32, bool)> {
        let manager = &state.manager;
        // kfd_queue_buffer_get: the pointers' pages, the ring, the EOP and the save area;
        // its pr_debug on a mismatch is a warning here.
        let buffer = |what: &str, va: u64, size: u64| {
            manager.kfd_queue_buffer(file, va, size).inspect_err(|error| {
                log(LOG_WARNING, format_args!("kfd: queue {} at {:#x} ({} bytes) not one mapping: {:?}", what, va, size, error))
            })
        };
        let wptr_bo = buffer("write pointer", args.write_ptr, GPU_PAGE_BYTES)?;
        buffer("read pointer", args.read_ptr, GPU_PAGE_BYTES)?;
        let ring_bytes = (args.queue_size + args.metadata_queue_size).next_multiple_of(GPU_PAGE_BYTES);
        buffer("ring", args.queue_address, ring_bytes)?;

        let mut vas =
            QueueVas { queue: args.queue_address, wptr: args.write_ptr, rptr: args.read_ptr, ..QueueVas::default() };
        if compute {
            if args.eop_address != 0 {
                if args.eop_size < sizes.eop_buffer_size as u64 {
                    log(LOG_WARNING, format_args!("kfd: queue EOP {} < {}", args.eop_size, sizes.eop_buffer_size));
                    return Err(Error::InvalidArgument);
                }
                buffer("EOP", args.eop_address, args.eop_size.next_multiple_of(GPU_PAGE_BYTES))?;
                vas.eop = args.eop_address;
            }
            if args.ctl_stack_size != sizes.ctl_stack_size || args.ctx_save_restore_size < sizes.cwsr_size {
                // kfd_queue_acquire_buffers' pr_debug, as a warning: the sizes must match topology.
                log(
                    LOG_WARNING,
                    format_args!(
                        "kfd: queue save area: ctl stack {} (topology {}), size {} (topology {})",
                        args.ctl_stack_size, sizes.ctl_stack_size, args.ctx_save_restore_size, sizes.cwsr_size
                    ),
                );
                return Err(Error::InvalidArgument);
            }
            let total =
                (args.ctx_save_restore_size as u64 + sizes.debug_memory_size as u64).next_multiple_of(GPU_PAGE_BYTES);
            buffer("save area", args.ctx_save_restore_address, total)?;
            vas.csa = args.ctx_save_restore_address;
        }

        // add_queue_mes: the write pointer's MC address is its buffer's plus the offset.
        let wptr_mc = state
            .manager
            .kfd_wptr_address(&mut state.bridge, &mut state.fences, wptr_bo)
            .inspect_err(fail("write pointer GART mapping"))?
            + (args.write_ptr & (GPU_PAGE_BYTES - 1));
        let pd_addr = state.manager.vm(file)?.pd_address();
        let max_pfn = state.manager.max_pfn();
        ensure_proc_ctx(index, state, file)?;

        let mqd_page =
            crate::userq::mes_page(index, state, crate::userq::MesPageKind::Mqd).inspect_err(fail("MQD page"))?;
        let gang_ctx = match crate::userq::mes_page(index, state, crate::userq::MesPageKind::GangCtx) {
            Ok(page) => page,
            Err(error) => {
                crate::userq::recycle_mes_page(index, crate::userq::MesPageKind::Mqd, mqd_page);
                return Err(error);
            }
        };

        let inserted = insert_kfd_queue(
            index,
            file,
            hw_ip,
            doorbell_bo,
            doorbell_index,
            mqd_page,
            gang_ctx,
            wptr_bo,
            wptr_mc,
            vas,
            trap,
            device,
            args,
            sdma,
            dbg_wa,
            max_pfn,
            pd_addr,
        );

        match inserted {
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                crate::userq::recycle_mes_page(index, crate::userq::MesPageKind::Mqd, mqd_page);
                crate::userq::recycle_mes_page(index, crate::userq::MesPageKind::GangCtx, gang_ctx);
                Err(error)
            }
        }
    })
    .ok_or(Error::NoDevice)??;

    let (created, defer_resume) = created;
    crate::userq::sync_armed(index, file);
    if defer_resume {
        crate::userq::arm_resume(index, 0);
    }
    crate::userq::report_runtime(index);
    Ok(created)
}

/// Out-of-line queue descriptor build and MES insert so `QueueDesc`/`MqdQueue` stay off
/// `create_queue_hw`'s stack while `ensure_proc_ctx` and `mes_page` run.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn insert_kfd_queue(
    index: usize,
    file: FileId,
    hw_ip: u32,
    doorbell_bo: BoId,
    doorbell_index: u32,
    mqd_page: KernelPage,
    gang_ctx: KernelPage,
    wptr_bo: BoId,
    wptr_mc: u64,
    vas: QueueVas,
    trap: (u64, u64),
    device: &KfdDevice,
    args: &QueueArgs,
    sdma: Option<(u32, u32)>,
    dbg_wa: bool,
    max_pfn: u64,
    pd_addr: u64,
) -> Result<(u32, bool)> {
    let mqd = MqdQueue {
        aql: args.format == QueueFormat::Aql,
        queue_address: args.queue_address,
        queue_size: args.queue_size,
        read_ptr: args.read_ptr,
        write_ptr: args.write_ptr,
        doorbell_index,
        eop_address: args.eop_address,
        eop_size: args.eop_size,
        ctx_save_restore_address: args.ctx_save_restore_address,
        ctx_save_restore_size: args.ctx_save_restore_size,
        ctl_stack_size: args.ctl_stack_size,
        priority: args.priority,
        se_mask: ALL_CUS,
        sdma_engine_id: sdma.map_or(0, |(engine, _)| engine),
        sdma_queue_id: sdma.map_or(0, |(_, queue)| queue),
        perfcount: device.profiler.is_some(),
    };
    log(
        LOG_INFO,
        format_args!(
            "kfd: queue doorbell {:#x} ring {:#x}+{:#x} wptr {:#x} (mc {:#x}) rptr {:#x} eop {:#x}",
            doorbell_index, args.queue_address, args.queue_size, args.write_ptr, wptr_mc, args.read_ptr, args.eop_address
        ),
    );
    let desc = QueueDesc {
        file: file.0,
        hw_ip,
        priority: 0,
        secure: false,
        queue_va: args.queue_address,
        queue_size: args.queue_size,
        rptr_va: args.read_ptr,
        wptr_va: args.write_ptr,
        doorbell_index,
        doorbell_offset: 0,
        doorbell_bo,
        mqd: mqd_page,
        gang_ctx,
        wptr_bo,
        wptr_mc_addr: wptr_mc,
        vas,
        eop_va: args.eop_address,
        shadow_va: 0,
        csa_va: args.ctx_save_restore_address,
        // SAFETY: reads the current task's tgid for KFD queue ownership tracking.
        owner_pid: unsafe { crate::slate_xtx_bridge_current_tgid() },
        kfd: Some(KfdQueueDesc {
            mqd,
            tba_addr: trap.0,
            tma_addr: trap.1,
            mec_fw_version: device.mec_fw_version,
            gws: false,
            trap_en: !dbg::CWSR_WORKAROUND,
            suspended: false,
            dbg_wa,
            reset: false,
        }),
    };

    let mut defer_resume = false;
    let _hmm = HmmReadGuard::lock(index);
    if crate::userq::is_mm_released(index, file) {
        return Err(Error::NoProcess);
    }
    let stale = crate::userq::is_svm_stale(index, file);
    let (_, queue_id) = with_device(index, |bridge, device| {
        if !stale && !device.userq.process(file.0).is_some_and(|p| p.restore_pending) {
            flush_user_tlbs_locked(index, bridge, device, TLB_FLUSH_HEAVYWEIGHT)?;
        }
        with_user_queues(bridge, device, |hw, s, userq, _, objects| {
            userq.max_pfn = max_pfn;
            if let Some(process) = userq.process_mut(file.0) {
                process.pd_addr = pd_addr;
                if stale {
                    process.restore_pending = true;
                    let _ = process.eviction.signal();
                    defer_resume = true;
                }
            }
            let inserted = userq.insert(hw, s, objects, desc);
            if let (Err(err), Some((step, error))) = (&inserted, userq.stats.last_insert_failure) {
                if *err == Error::TimedOut || error == Error::TimedOut {
                    crate::recovery::note_mes_timeout(index);
                }
                log(LOG_WARNING, format_args!("kfd: user queue insert failed at {}: {:?}", step, error));
            }
            inserted
        })
        .flatten()
    })
    .ok_or(Error::NoDevice)??;

    Ok((queue_id, defer_resume))
}

/// kfd_ioctl_destroy_queue: MES removes the queue; ids and GWS go back.
fn destroy_queue(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let queue_id = read_u32(arg, 0)?;
    debug::wait_until_resumed(process, queue_id)?;

    let (notify, sdma_rptr, tgid) = with_kfd(|kfd| -> Result<(debug::Notify, u64, u64)> {
        let bound = process.bound_any(kfd)?;
        let queue = *kfd.queues[process.slot].queue(queue_id).ok_or(Error::InvalidArgument)?;

        crate::userq::destroy(bound.index, bound.file, queue.userq_id)?;
        let entry = kfd.queues[process.slot].entries.iter().position(|entry| entry.used && entry.queue_id == queue_id);
        let sdma_rptr = entry.map_or(0, |entry| proc_files::queue_removed(process.slot, entry));
        let tgid = kfd.processes.processes[process.slot].tgid;

        if let Some(doorbells) = process.pdd(kfd)?.doorbells.as_mut() {
            doorbells.free(queue.doorbell_id, queue.kind);
        }
        if let Some(entry) = kfd.queues[process.slot].queue_mut(queue_id) {
            *entry = ProcessQueue::default();
        }
        if let Some(device) = kfd.devices[bound.index].as_mut() {
            if let Some((engine, sdma_queue)) = queue.sdma {
                device.sdma.free(engine, sdma_queue);
            }
            if device.gws_holder == Some((process.slot, queue_id)) {
                device.gws_holder = None;
            }
        }
        Ok((debug::queue_destroyed(kfd, process.slot), sdma_rptr, tgid))
    })?;

    notify.send();
    // The queue's SDMA activity joins the past activity, read with no lock held.
    proc_files::sdma_retired(process.slot, tgid, sdma_rptr);
    Ok(())
}

/// Unmaps a KFD queue from MES, lets change edit its MQD inputs and rewrites the MQD,
/// then maps it again (dqm update_queue under MES: remove, update, add).
fn remap_queue(bound: &Bound, userq_id: u32, change: impl FnOnce(&mut QueueDesc) -> Result<()>) -> Result<()> {
    let mut defer_resume = false;
    let result = {
        let _hmm = HmmReadGuard::lock(bound.index);
        if crate::userq::is_mm_released(bound.index, bound.file) {
            Err(Error::NoProcess)
        } else {
            let stale = crate::userq::is_svm_stale(bound.index, bound.file);
            with_device(bound.index, |bridge, device| {
                with_user_queues(bridge, device, |hw, s, userq, _, _| {
                    if stale {
                        if let Some(process) = userq.process_mut(bound.file.0) {
                            process.restore_pending = true;
                            let _ = process.eviction.signal();
                            defer_resume = true;
                        }
                    }
                    userq.kfd_update(hw, s, bound.file.0, userq_id, change)
                })
            })
            .ok_or(Error::NoDevice)?
            .and_then(|result| result)
        }
    };
    if defer_resume {
        crate::userq::sync_armed(bound.index, bound.file);
        crate::userq::arm_resume(bound.index, 0);
    }
    result
}

/// kfd_ioctl_update_queue: a new ring, percentage or priority.
fn update_queue(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let args = UpdateQueueArgs::parse(arg)?;

    with_kfd(|kfd| {
        let bound = process.bound_any(kfd)?;
        let queue = *kfd.queues[process.slot].queue(args.queue_id).ok_or(Error::InvalidArgument)?;

        remap_queue(&bound, queue.userq_id, |desc| {
            let kfd_desc = desc.kfd.as_mut().ok_or(Error::InvalidArgument)?;
            kfd_desc.mqd.queue_address = args.queue_address;
            kfd_desc.mqd.queue_size = args.queue_size;
            kfd_desc.mqd.priority = args.priority;
            desc.queue_va = args.queue_address;
            desc.queue_size = args.queue_size;
            desc.vas.queue = args.queue_address;
            Ok(())
        })
    })
}

/// kfd_ioctl_set_cu_mask: whole words, at most the node's CUs; spread symmetrically.
fn set_cu_mask(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let queue_id = read_u32(arg, 0)?;
    let mut bits = read_u32(arg, 4)?;
    let pointer = read_u64(arg, 8)?;

    if bits == 0 || bits % CU_MASK_WORD_BITS != 0 {
        return Err(Error::InvalidArgument);
    }
    bits = bits.min(MAX_CU_MASK_WORDS as u32 * CU_MASK_WORD_BITS);

    let mut bytes = [0u8; MAX_CU_MASK_WORDS * 4];
    let words = (bits / CU_MASK_WORD_BITS) as usize;
    KernelUser.copy_from_user(pointer, &mut bytes[..words * 4])?;
    let mut mask = [0u32; MAX_CU_MASK_WORDS];
    for (word, value) in mask.iter_mut().enumerate().take(words) {
        *value = read_u32(&bytes, word * 4)?;
    }

    with_kfd(|kfd| {
        let bound = process.bound_any(kfd)?;
        let device = kfd.devices[bound.index].ok_or(Error::NoDevice)?;
        let queue = *kfd.queues[process.slot].queue(queue_id).ok_or(Error::InvalidArgument)?;
        if queue.kind != QueueKind::Compute {
            return Err(Error::InvalidArgument);
        }
        let se_mask = kfd_mqd::map_cu_mask(&device.cu_layout, &mask[..words], bits);

        remap_queue(&bound, queue.userq_id, |desc| {
            desc.kfd.as_mut().ok_or(Error::InvalidArgument)?.mqd.se_mask = se_mask;
            Ok(())
        })
    })
}

/// kfd_ioctl_get_queue_wave_state: the queue must be inactive (its waves saved by a
/// preemption); the header goes to the control stack address.
fn get_wave_state(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let pointer = read_u64(arg, 0)?;
    let queue_id = read_u32(arg, 16)?;

    let state = with_kfd(|kfd| -> Result<kfd_mqd::WaveState> {
        let bound = process.bound_any(kfd)?;
        let queue = *kfd.queues[process.slot].queue(queue_id).ok_or(Error::InvalidArgument)?;
        if queue.kind != QueueKind::Compute {
            return Err(Error::InvalidArgument);
        }

        with_device(bound.index, |bridge, device| {
            with_user_queues(bridge, device, |hw, _, userq, _, _| {
                userq.kfd_wave_state(hw, bound.file.0, queue.userq_id)
            })
        })
        .ok_or(Error::NoDevice)?
        .and_then(|result| result)
    })?;

    let mut header = [0u8; WAVE_STATE_HEADER_BYTES];
    write_u32(&mut header, 0, state.ctl_stack_used_size)?;
    write_u32(&mut header, 4, state.save_area_used_size)?;
    write_u32(&mut header, 8, state.wave_state_offset)?;
    write_u32(&mut header, 12, state.control_stack_offset)?;
    KernelUser.copy_to_user(pointer, &header)?;

    write_u32(arg, 8, state.ctl_stack_used_size)?;
    write_u32(arg, 12, state.save_area_used_size)
}

/// kfd_ioctl_alloc_queue_gws: the node's whole GWS goes to one queue, which MES then
/// schedules alone; num_gws 0 gives it back.
fn alloc_queue_gws(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let queue_id = read_u32(arg, 0)?;
    let num_gws = read_u32(arg, 4)?;

    with_kfd(|kfd| {
        let bound = process.bound_any(kfd)?;
        let device = kfd.devices[bound.index].ok_or(Error::NoDevice)?;
        if device.mes_version & MES_REVISION_MASK < MES_GWS_REVISION {
            return Err(Error::NoDevice);
        }

        let queue = *kfd.queues[process.slot].queue(queue_id).ok_or(Error::InvalidArgument)?;
        let want = num_gws != 0;
        if want && device.gws_holder.is_some_and(|holder| holder != (process.slot, queue_id)) {
            return Err(Error::Busy);
        }

        remap_queue(&bound, queue.userq_id, |desc| {
            desc.kfd.as_mut().ok_or(Error::InvalidArgument)?.gws = want;
            Ok(())
        })?;

        if let Some(device) = kfd.devices[bound.index].as_mut() {
            device.gws_holder = if want { Some((process.slot, queue_id)) } else { None };
        }
        if let Some(entry) = kfd.queues[process.slot].queue_mut(queue_id) {
            entry.gws = want;
        }
        write_u32(arg, 8, 0)
    })
}

/// kfd_ioctl_set_scratch_backing_va: MES reads the scratch base from the process's
/// sh_hidden_private_base, kept here for the next map.
fn set_scratch_backing_va(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let va = read_u64(arg, 0)?;
    let gpu_id = read_u32(arg, 8)?;

    with_kfd(|kfd| {
        process.bound(kfd, gpu_id)?;
        process.pdd(kfd)?.scratch_va = va;
        Ok(())
    })
}

/// kfd_process_set_trap_handler: the second-level handler's TBA and TMA go into the
/// first two words of the TMA the CWSR handler reads.
fn set_trap_handler(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let tba = read_u64(arg, 0)?;
    let tma = read_u64(arg, 8)?;
    let gpu_id = read_u32(arg, 16)?;

    with_kfd(|kfd| {
        let bound = process.bound(kfd, gpu_id)?;
        let vram = process.pdd(kfd)?.cwsr_vram;
        let mut words = [0u8; 16];
        write_u64(&mut words, 0, tba)?;
        write_u64(&mut words, 8, tma)?;

        with_memory(bound.index, |state| state.bridge.vram_write(vram + CWSR_TMA_OFFSET, &words))
            .ok_or(Error::NoDevice)?
    })
}

/// Queues one SMI line on the readers that asked for it (tgid 0: every reader).
fn smi_emit(event_tgid: u64, line: &Line) {
    let bytes = line.as_bytes();
    // SAFETY: the bridge copies the line under its own locks; never sleeps.
    unsafe { slate_xtx_bridge_kfd_smi_emit(line_event(bytes), event_tgid as u32, bytes.as_ptr(), bytes.len() as u32) };
}

/// The event number a line starts with ("%x ").
fn line_event(bytes: &[u8]) -> u32 {
    let mut event = 0;
    for byte in bytes.iter().take_while(|byte| byte.is_ascii_hexdigit()) {
        event = event * 16 + (*byte as char).to_digit(16).unwrap_or(0);
    }
    event
}

/// kfd_smi_event_process for a process of the device.
fn smi_process(kfd: &KfdState, slot: usize, start: bool) {
    let process = &kfd.processes.processes[slot];
    smi_emit(process.tgid, &smi::process(start, process.tgid as u32, &process.comm));
}

/// kfd_ioctl_smi_events: a reader fd for the caller.
fn smi_events(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let gpu_id = read_u32(arg, 0)?;
    with_kfd(|kfd| {
        kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
        device_index_for(kfd, process, gpu_id).map(|_| ()).ok_or(Error::InvalidArgument)
    })?;

    // SAFETY: makes an anonymous-inode fd in the caller's table.
    let fd = unsafe { slate_xtx_bridge_kfd_smi_open() };
    status(fd)?;
    write_u32(arg, 4, fd as u32)
}

/// kfd_ioctl_profiler: the version, PMC (the profiler lock on the device and the
/// queues' perfcount bit) and PTL control, which needs PSP PTL support Navi 31 lacks.
fn profiler(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    match read_u32(arg, 0)? {
        uapi::PROFILER_VERSION => write_u32(arg, 4, uapi::PROFILER_VERSION_NUM),
        uapi::PROFILER_PMC => profiler_pmc(process, read_u32(arg, 4)?, read_u32(arg, 8)?, read_u32(arg, 12)?),
        uapi::PROFILER_PTL_CONTROL => {
            with_kfd(|kfd| device_index_for(kfd, process, read_u32(arg, 4)?).ok_or(Error::InvalidArgument))?;
            // amdgpu_ptl hw_supported_state: PSP performance-monitor PTL is an MI300 feature.
            Err(Error::NotSupported)
        }
        _ => Err(Error::InvalidArgument),
    }
}

/// kfd_profiler_pmc: perfmon_capable, then profile_lock_device (lock 1 takes the
/// device, EALREADY when the caller holds it, EBUSY for another; lock 0 gives it back),
/// then every KFD queue of the device gets the perfcount bit asked for.
#[inline(never)]
fn profiler_pmc(process: ProcessRef, gpu_id: u32, lock: u32, perfcount: u32) -> Result<()> {
    // SAFETY: a capability check of the caller.
    if unsafe { slate_xtx_bridge_kfd_perfmon_capable() } == 0 {
        return Err(Error::NotPermitted);
    }

    with_kfd(|kfd| {
        let index = device_index_for(kfd, process, gpu_id).ok_or(Error::InvalidArgument)?;
        let device = kfd.devices[index].as_mut().ok_or(Error::InvalidArgument)?;
        let me = (process.slot, process.generation);
        match (lock, device.profiler) {
            (1, None) => device.profiler = Some(me),
            (1, Some(holder)) if holder == me => return Err(Error::Already),
            (1, Some(_)) => return Err(Error::Busy),
            (0, Some(holder)) if holder == me => device.profiler = None,
            _ => return Err(Error::InvalidArgument),
        }
        set_perfcount(kfd, index, perfcount == 1);
        Ok(())
    })
}

/// set_perfcount: every KFD queue on the device is written again with the bit
/// (pqm_update_mqd with UPDATE_FLAG_PERFCOUNT_ENABLE or _DISABLE).
fn set_perfcount(kfd: &mut KfdState, index: usize, enable: bool) {
    for slot in 0..MAX_KFD_PROCESSES {
        let generation = kfd.processes.processes[slot].generation;
        let Ok(bound) = (ProcessRef { slot, generation }).bound_any(kfd) else {
            continue;
        };
        if bound.index != index {
            continue;
        }
        for entry in 0..MAX_PROCESS_QUEUES {
            let queue = kfd.queues[slot].entries[entry];
            if queue.used && queue.kind == QueueKind::Compute {
                let _ = remap_queue(&bound, queue.userq_id, |desc| {
                    desc.kfd.as_mut().ok_or(Error::InvalidArgument)?.mqd.perfcount = enable;
                    Ok(())
                });
            }
        }
    }
}

// ---- events

/// The event page of a process, reached through its pinned GTT buffer.
struct PageSlots<'a> {
    state: &'a mut MemoryState,
    bo: BoId,
}

impl SignalPage for PageSlots<'_> {
    fn read_slot(&mut self, id: u32) -> Result<u64> {
        self.state.manager.kfd_access_u64(&mut self.state.bridge, self.bo, id as u64 * 8, None)
    }

    fn write_slot(&mut self, id: u32, value: u64) -> Result<()> {
        self.state.manager.kfd_access_u64(&mut self.state.bridge, self.bo, id as u64 * 8, Some(value)).map(|_| ())
    }
}

/// A page that is not there yet: only events without slots can be made.
struct NoPage;

impl SignalPage for NoPage {
    fn read_slot(&mut self, _id: u32) -> Result<u64> {
        Err(Error::OutOfMemory)
    }

    fn write_slot(&mut self, _id: u32, _value: u64) -> Result<()> {
        Err(Error::OutOfMemory)
    }
}

/// The event page's buffer and device, when the process set one.
fn event_page(kfd: &mut KfdState, process: ProcessRef) -> Option<(usize, BoId)> {
    let handle = kfd.event_states[process.slot].page_handle?;
    let index = process.pdd(kfd).ok()?.device;
    let table = kfd.allocations[process.slot].as_ref()?;
    let entry = table.get(handle_index(handle) as usize).filter(|entry| entry.used)?;
    Some((index, entry.bo))
}

/// kfd_ioctl_create_event, with kfd_kmap_event_page for the first signal event's page.
#[inline(never)]
fn create_event(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let args = CreateEventArgs::parse(arg)?;

    with_kfd(|kfd| {
        if args.event_page_offset != 0 {
            set_event_page(kfd, process, args.event_page_offset)?;
        }

        let created = match event_page(kfd, process) {
            Some((index, bo)) => {
                let (table, state) = (kfd.events[process.slot].as_mut(), &mut kfd.event_states[process.slot]);
                let table = table.ok_or(Error::NoProcess)?;
                with_memory(index, |memory| {
                    let mut page = PageSlots { state: memory, bo };
                    state.create(table, &mut page, args.event_type, args.auto_reset)
                })
                .ok_or(Error::NoDevice)??
            }
            None => {
                let table = kfd.events[process.slot].as_mut().ok_or(Error::NoProcess)?;
                kfd.event_states[process.slot].create(table, &mut NoPage, args.event_type, args.auto_reset)?
            }
        };

        uapi::write_event_created(arg, created.page_offset, created.trigger, created.id, created.slot)
    })
}

/// kfd_kmap_event_page: the GTT buffer behind the handle is pinned for the kernel and
/// becomes the signal page (all slots unsignalled).
fn set_event_page(kfd: &mut KfdState, process: ProcessRef, handle: u64) -> Result<()> {
    if kfd.event_states[process.slot].page_handle.is_some() {
        return Err(Error::InvalidArgument);
    }

    let bound = process.bound(kfd, handle_gpu_id(handle))?;
    let table = kfd.allocations[process.slot].as_mut().ok_or(Error::NoProcess)?;
    let entry =
        table.get_mut(handle_index(handle) as usize).filter(|entry| entry.used).ok_or(Error::InvalidArgument)?;
    let bo = entry.bo;
    let state = &mut kfd.event_states[process.slot];

    let pinned = with_memory(bound.index, |memory| -> Result<()> {
        let size = memory.manager.kfd_pin_kernel(bo)?;
        let mut page = PageSlots { state: memory, bo };
        let set = state.set_page(&mut page, handle, size);
        if set.is_err() {
            page.state.manager.kfd_unpin_kernel(bo);
        }
        set
    })
    .ok_or(Error::NoDevice)?;

    if pinned.is_ok() {
        entry.kernel_pinned = true;
    }
    pinned
}

#[derive(Clone, Copy)]
enum EventOp {
    Destroy,
    Set,
    Reset,
}

/// kfd_ioctl_destroy_event, set_event and reset_event.
fn event_op(process: ProcessRef, arg: &mut [u8], op: EventOp) -> Result<()> {
    let id = read_u32(arg, 0)?;

    let result = with_kfd(|kfd| {
        kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
        let table = kfd.events[process.slot].as_mut().ok_or(Error::NoProcess)?;
        match op {
            EventOp::Destroy => kfd.event_states[process.slot].destroy(table, id),
            EventOp::Set => events::cpu_set(table, id),
            EventOp::Reset => events::cpu_reset(table, id),
        }
    });

    if result.is_ok() && !matches!(op, EventOp::Reset) {
        wake_waiters();
    }
    result
}

/// kfd_wait_on_events: the waiters are set up under the KFD lock, the lock is dropped
/// to sleep, and the condition is checked again after every wake. Out data is copied
/// back under no lock.
#[inline(never)]
fn wait_events(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let args = WaitArgs::parse(arg)?;
    let count = args.num_events as usize;

    if count > uapi::SIGNAL_EVENT_LIMIT as usize {
        uapi::write_wait_result(arg, uapi::WAIT_FAIL)?;
        return Err(Error::OutOfMemory);
    }

    let mut data = KernelSlice::<u8>::new((count * EVENT_DATA_BYTES).max(1))?;
    let mut waiters = KernelSlice::<Waiter>::new(count.max(1))?;
    KernelUser.copy_from_user(args.events_ptr, &mut data[..count * EVENT_DATA_BYTES])?;
    let waiters = &mut waiters[..count];

    let init = with_kfd(|kfd| -> Result<(u32, u64)> {
        let generation = generation();
        let table = kfd.events[process.slot].as_mut().ok_or(Error::NoProcess)?;
        for (index, waiter) in waiters.iter_mut().enumerate() {
            let entry = &data[index * EVENT_DATA_BYTES..(index + 1) * EVENT_DATA_BYTES];
            let id = read_u32(entry, event_data::EVENT_ID)?;
            let age = read_u64(entry, event_data::LAST_EVENT_AGE)?;
            match events::init_waiter(table, id, age) {
                Ok(started) => *waiter = started,
                Err(error) => {
                    events::release_waiters(table, &waiters[..index], false);
                    return Err(error);
                }
            }
        }
        Ok((events::test_condition(table, waiters, args.wait_for_all), generation))
    });

    let (mut result, mut seen) = match init {
        Ok(found) => found,
        Err(error) => {
            uapi::write_wait_result(arg, uapi::WAIT_FAIL)?;
            return Err(error);
        }
    };

    let mut remaining = match args.timeout_ms {
        uapi::EVENT_TIMEOUT_INFINITE => u64::MAX,
        ms => ms as u64,
    };
    let mut outcome = Ok(());

    while result == uapi::WAIT_TIMEOUT && remaining > 0 {
        let mut left = 0;
        // SAFETY: sleeps on the KFD wait queue with no driver lock held.
        let woke = unsafe { slate_xtx_bridge_kfd_wait(seen, remaining, &mut left) };
        if woke < 0 {
            outcome = Err(Error::Interrupted);
            break;
        }
        remaining = if woke == 0 { 0 } else { left };

        let checked = with_kfd(|kfd| -> Result<(u32, u64)> {
            let generation = generation();
            let table = kfd.events[process.slot].as_mut().ok_or(Error::NoProcess)?;
            events::refresh(table, waiters);
            Ok((events::test_condition(table, waiters, args.wait_for_all), generation))
        });
        match checked {
            Ok((now, generation)) => {
                result = now;
                seen = generation;
            }
            Err(error) => {
                outcome = Err(error);
                break;
            }
        }
    }

    // copy_signaled_event_data and free_waiters, then the result.
    let copied = with_kfd(|kfd| -> Result<()> {
        let table = kfd.events[process.slot].as_mut().ok_or(Error::NoProcess)?;
        events::refresh(table, waiters);
        let mut copied = Ok(());
        if outcome.is_ok() && result == uapi::WAIT_COMPLETE {
            for (index, waiter) in waiters.iter().enumerate() {
                let mut source = [0u8; EVENT_DATA_BYTES];
                match events::signaled_data(table, waiter, &mut source) {
                    Ok(Some((offset, length))) => {
                        let base = index * EVENT_DATA_BYTES + offset;
                        data[base..base + length].copy_from_slice(&source[..length]);
                    }
                    Ok(None) => {}
                    Err(error) => copied = Err(error),
                }
            }
        }
        events::release_waiters(table, waiters, outcome == Err(Error::Interrupted));
        copied
    });

    if outcome.is_ok() && copied.is_ok() && result == uapi::WAIT_COMPLETE {
        outcome = KernelUser.copy_to_user(args.events_ptr, &data[..count * EVENT_DATA_BYTES]);
    } else if outcome.is_ok() {
        outcome = copied;
    }

    match outcome {
        Err(error) => {
            uapi::write_wait_result(arg, uapi::WAIT_FAIL)?;
            Err(error)
        }
        Ok(()) if result == uapi::WAIT_FAIL => {
            uapi::write_wait_result(arg, result)?;
            Err(Error::Io)
        }
        Ok(()) => uapi::write_wait_result(arg, result),
    }
}

fn generation() -> u64 {
    // SAFETY: an atomic read.
    unsafe { slate_xtx_bridge_kfd_generation() }
}

// ---- interrupts

/// After interrupt service, with the device lock held: KFD vectors wait for the KFD
/// work, which runs without the device lock (it needs the KFD and memory locks first).
pub fn irq_pending(index: usize, pending: bool) {
    if pending && IRQ_READY.get(index).is_some_and(|ready| ready.load(Ordering::Acquire)) {
        // SAFETY: queues a static work; never sleeps.
        unsafe { slate_xtx_bridge_kfd_irq_queue(index as u32) };
    }
}

/// The KFD interrupt work (kfd_interrupt_wq and event_interrupt_wq_v11).
#[inline(never)]
pub fn irq_work(index: usize) {
    if !IRQ_READY.get(index).is_some_and(|ready| ready.load(Ordering::Acquire)) {
        return;
    }

    let mut irqs = [None; KFD_IRQ_QUEUE];
    let mut files = [None; KFD_IRQ_QUEUE];
    let overflow = with_device(index, |_, device| {
        let overflow = device.irq_stats.kfd.drain(&mut irqs);
        for (irq, file) in irqs.iter().zip(files.iter_mut()) {
            *file = irq.and_then(|irq: KfdIrq| device.userq.file_of_pasid(irq.pasid)).map(FileId);
        }
        overflow
    })
    .unwrap_or(false);

    let mut woke = false;
    let mut out = IrqOut::EMPTY;
    with_kfd(|kfd| {
        for (irq, file) in irqs.iter().zip(files.iter()) {
            if let (Some(irq), Some(file)) = (irq, file) {
                if let Some(slot) = kfd.processes.by_file(index, *file) {
                    woke |= handle_irq(kfd, index, slot, irq, &mut out);
                }
            }
        }

        // A lost vector may have been a signal: every process scans its page.
        if overflow {
            for slot in 0..MAX_KFD_PROCESSES {
                let bound = kfd.processes.processes[slot].pdd.as_ref().is_some_and(|pdd| pdd.device == index);
                if kfd.processes.processes[slot].used && bound {
                    let signal = KfdIrq { pasid: 0, kind: KfdIrqKind::Signal { partial_id: 0, valid_bits: 0 } };
                    woke |= handle_irq(kfd, index, slot, &signal, &mut out);
                }
            }
        }
    });

    if woke {
        wake_waiters();
    }
    // The debugger's bytes and the runtime's exceptions, with no lock held.
    for notify in out.notifies.iter_mut() {
        core::mem::replace(notify, debug::Notify::NONE).send();
    }
    for exception in out.exceptions.iter().take(out.exception_count) {
        let _ = debug::send_runtime_exception(exception);
    }
}

/// What the interrupt work does after the KFD lock drops.
struct IrqOut {
    notifies: [debug::Notify; KFD_IRQ_QUEUE],
    notify_count: usize,
    exceptions: [debug::RuntimeException; debug::DEFERRED_EXCEPTIONS],
    exception_count: usize,
}

impl IrqOut {
    const EMPTY: IrqOut = IrqOut {
        notifies: [const { debug::Notify::NONE }; KFD_IRQ_QUEUE],
        notify_count: 0,
        exceptions: [debug::RuntimeException::EMPTY; debug::DEFERRED_EXCEPTIONS],
        exception_count: 0,
    };

    fn notify(&mut self, notify: debug::Notify) {
        match self.notifies.get_mut(self.notify_count) {
            Some(slot) => {
                *slot = notify;
                self.notify_count += 1;
            }
            // One byte is enough to wake the debugger; the rest are dropped.
            None => notify.drop_reference(),
        }
    }

    fn exception(&mut self, exception: Option<debug::RuntimeException>) {
        if let (Some(exception), Some(slot)) = (exception, self.exceptions.get_mut(self.exception_count)) {
            *slot = exception;
            self.exception_count += 1;
        }
    }
}

/// One vector for one process. Returns whether an event was set.
fn handle_irq(kfd: &mut KfdState, index: usize, slot: usize, irq: &KfdIrq, out: &mut IrqOut) -> bool {
    let generation = kfd.processes.processes[slot].generation;
    let process = ProcessRef { slot, generation };
    let gpu_id = process.pdd(kfd).map(|pdd| pdd.gpu_id).unwrap_or(0);

    match irq.kind {
        KfdIrqKind::Signal { partial_id, valid_bits } => signal_irq(kfd, process, partial_id, valid_bits),
        KfdIrqKind::VmFault { va, not_present, write } => {
            let entry = &kfd.processes.processes[slot];
            smi_emit(entry.tgid, &smi::vm_fault(entry.tgid as u32, &entry.comm));
            let data = events::memory_exception(va, gpu_id, not_present, write);
            // kfd_set_dbg_ev_from_interrupt: a subscribed debugger takes the fault and the
            // queues keep their state for it; otherwise they stop and the memory
            // exception events carry the fault (kfd_signal_vm_fault_event).
            let mask = dbg::ec_mask(dbg::EC_DEVICE_MEMORY_VIOLATION);
            let (raised, notify) = debug::raise(kfd, slot, mask, u32::MAX, Some(&data));
            out.notify(notify);
            if raised == dbg::Raised::Notify {
                return false;
            }
            stop_queues(kfd, process, index);
            kfd.events[slot]
                .as_mut()
                .is_some_and(|table| events::signal_by_type(table, uapi::EVENT_MEMORY, Some(&data)))
        }
        KfdIrqKind::BadOpcode { doorbell_id, ecode } => {
            let (taken, notify, exception) =
                debug::queue_exception_from_interrupt(kfd, process, doorbell_id, dbg::ec_mask(ecode));
            out.notify(notify);
            out.exception(exception);
            // kfd_dqm_suspend_bad_queue_mes: the queues come off MES either way.
            stop_queues(kfd, process, index);
            if taken {
                return false;
            }
            let data = events::hw_exception(gpu_id, false);
            kfd.events[slot]
                .as_mut()
                .is_some_and(|table| events::signal_by_type(table, uapi::EVENT_HW_EXCEPTION, Some(&data)))
        }
        KfdIrqKind::WaveTrap { doorbell_id, trap_mask, partial_id } => {
            let (taken, notify, exception) =
                debug::queue_exception_from_interrupt(kfd, process, doorbell_id, trap_mask);
            out.notify(notify);
            out.exception(exception);
            !taken && signal_irq(kfd, process, partial_id, SQ_SIGNAL_BITS)
        }
        KfdIrqKind::Poison => {
            stop_queues(kfd, process, index);
            let data = events::hw_exception(gpu_id, false);
            kfd.events[slot]
                .as_mut()
                .is_some_and(|table| events::signal_by_type(table, uapi::EVENT_HW_EXCEPTION, Some(&data)))
        }
    }
}

/// The id bits an SQ message carries (kfd_signal_event_interrupt's 24).
const SQ_SIGNAL_BITS: u32 = 24;

/// kfd_signal_event_interrupt for one process.
fn signal_irq(kfd: &mut KfdState, process: ProcessRef, partial_id: u32, valid_bits: u32) -> bool {
    let slot = process.slot;
    let Some((device, bo)) = event_page(kfd, process) else {
        return false;
    };
    let (Some(table), state) = (kfd.events[slot].as_mut(), &kfd.event_states[slot]) else {
        return false;
    };
    with_memory(device, |memory| {
        let mut page = PageSlots { state: memory, bo };
        events::signal_interrupt(state, table, &mut page, partial_id, valid_bits).unwrap_or(0) > 0
    })
    .unwrap_or(false)
}

/// kfd_dqm_evict_pasid for a faulting process: its queues come off MES and stay off.
fn stop_queues(kfd: &mut KfdState, process: ProcessRef, index: usize) {
    let Ok(bound) = process.bound_any(kfd) else {
        return;
    };
    let _ = with_device(index, |bridge, device| {
        with_user_queues(bridge, device, |hw, s, userq, _, _| userq.kfd_stop_file(hw, s, bound.file.0))
    });
}

// ---- reset

/// The recovery work, under the device lock, reset a KFD queue of a file through MES.
pub fn note_queue_reset(index: usize, file: FileId) {
    if let Some(cell) = QUEUES_RESET.get(index).and_then(|files| files.get(file.index())) {
        cell.store(true, Ordering::Release);
    }
}

/// kfd_signal_reset_event after reset_queues_mes (detect_hang_count set): only the
/// processes whose queues were reset get their hardware exception events, with
/// memory_lost set as upstream sets it. Called after the device lock dropped.
pub fn queues_reset(index: usize) {
    let Some(files) = QUEUES_RESET.get(index) else {
        return;
    };
    let mut any = false;
    let mut reset = [false; FILE_CAPACITY];
    for (file, cell) in files.iter().enumerate() {
        reset[file] = cell.swap(false, Ordering::AcqRel);
        any |= reset[file];
    }
    if any {
        signal_reset(index, true, |file| reset.get(file.index()).copied().unwrap_or(false));
    }
}

/// kfd_signal_reset_event's loop: the HW_EXCEPTION events of every process on the device
/// whose render-node file wanted passes.
fn signal_reset(index: usize, memory_lost: bool, wanted: impl Fn(FileId) -> bool) {
    let woke = with_kfd(|kfd| {
        let mut woke = false;
        for slot in 0..MAX_KFD_PROCESSES {
            let process = &kfd.processes.processes[slot];
            let Some(pdd) = process.pdd.as_ref().filter(|pdd| process.used && pdd.device == index) else {
                continue;
            };
            if !pdd.file.is_some_and(&wanted) {
                continue;
            }
            let data = events::hw_exception(pdd.gpu_id, memory_lost);
            if let Some(table) = kfd.events[slot].as_mut() {
                woke |= events::signal_by_type(table, uapi::EVENT_HW_EXCEPTION, Some(&data));
            }
        }
        woke
    });

    if woke {
        wake_waiters();
    }
}

// ---- mmap

/// kfd_mmap: the doorbell slice of the process (two pages) or the HDP flush page, both
/// uncached BAR ranges. Event pages and reserved memory are APU paths ROCr does not
/// take on a dGPU.
pub fn mmap(handle: u64, mm: u64, offset: u64, size: u64, out: &mut KfdMapping) -> i32 {
    let Some((slot, generation)) = decode_handle(handle) else {
        return Error::BadFile.to_errno();
    };
    let process = ProcessRef { slot, generation };

    let result = with_kfd(|kfd| -> Result<()> {
        if kfd.processes.get(slot, generation).map(|entry| entry.mm) != Some(mm) {
            return Err(Error::BadFile);
        }
        let gpu_id = uapi::mmap_get_gpu_id(offset);
        let bound = process.bound_device(kfd, gpu_id)?;
        let pdev = kfd.devices[bound.index].ok_or(Error::NoDevice)?.pdev;

        match offset & uapi::MMAP_TYPE_MASK {
            uapi::MMAP_TYPE_DOORBELL => {
                if size != DOORBELL_SLICE_BYTES {
                    return Err(Error::InvalidArgument);
                }
                let doorbells = ensure_doorbells(kfd, process, &bound)?;
                *out =
                    KfdMapping { pdev, bar: DOORBELL_BAR_INDEX, pad: 0, offset: doorbells.dword_index(0) as u64 * 4 };
                Ok(())
            }
            uapi::MMAP_TYPE_MMIO => {
                if size != GPU_PAGE_BYTES {
                    return Err(Error::InvalidArgument);
                }
                *out = KfdMapping { pdev, bar: REGISTER_BAR_INDEX, pad: 0, offset: MMIO_REG_HOLE_OFFSET as u64 };
                Ok(())
            }
            _ => Err(Error::InvalidArgument),
        }
    });

    match result {
        Ok(()) => 0,
        Err(error) => error.to_errno(),
    }
}

// ---- topology files

/// The text of one topology file into the sysfs page; negative errno on failure.
pub fn topology_show(kind: u32, node: u32, index: u32, buffer: &mut [u8]) -> i64 {
    let Some(file) = TopologyFile::from_raw(kind) else {
        return Error::InvalidArgument.to_errno() as i64;
    };
    let found = with_kfd(|kfd| {
        kfd.devices.iter().enumerate().find_map(|(dev_index, slot)| slot.map(|device| (dev_index, device.facts)))
    });
    let Some((dev_index, mut facts)) = found else {
        return Error::NoDevice.to_errno() as i64;
    };
    if file == TopologyFile::MemBank {
        if let Some(local) = with_memory(dev_index, |state| state.manager.kfd_local_vram()) {
            facts.local_mem_bytes = local;
        }
    }

    let mut failed = false;
    let length = format_report(buffer, |out| {
        let shown = topology::show(out, &facts, TOPOLOGY_GENERATION, file, node, index);
        failed = shown.is_err();
        shown
    });

    if failed {
        Error::InvalidArgument.to_errno() as i64
    } else {
        length as i64
    }
}

/// How many entries a node has of a kind (caches; the rest have one).
pub fn topology_count(kind: u32, node: u32) -> u32 {
    let facts = with_kfd(|kfd| kfd.devices.iter().flatten().next().map(|device| device.facts));

    match (TopologyFile::from_raw(kind), facts) {
        (Some(TopologyFile::Cache), Some(facts)) => topology::cache_count(&facts, node),
        _ => 0,
    }
}

/// The notifier of an SVM range or a userptr buffer saw its pages change, maybe in
/// reclaim: no KFD lock here. The eviction's SMI line names which (quiesce_mm's trigger).
pub fn svm_invalidate(index: usize, file: FileId, userptr: bool, release: bool) {
    let trigger = if userptr { smi::EVICTION_TRIGGER_USERPTR } else { smi::EVICTION_TRIGGER_SVM };
    let cell = trigger_cell(index, file);
    if let Some(cell) = cell {
        cell.store(trigger + 1, Ordering::Release);
    }
    crate::userq::svm_invalidated(index, file, release);
    // Queues already off took no line; the cause must not reach a later eviction.
    if let Some(cell) = cell {
        cell.store(0, Ordering::Release);
    }
}

/// The resume work, before a file's queues return: its SVM ranges are mapped again and
/// its changed userptr buffers faulted again. False when it should try again later.
pub fn svm_revalidate(index: usize, file: FileId) -> bool {
    let ranges = svm::revalidate(index, file);
    userptr::revalidate(index, file) && ranges
}

/// A VRAM page of an SVM buffer came into use, or went (kernel/kfd_bridge.c).
pub fn svm_page_get(index: usize, slot: u32) {
    migrate::get(index, slot);
}

pub fn svm_page_free(index: usize, slot: u32) {
    migrate::put(index, slot);
}

/// The CPU faulted on a page in VRAM (migrate_to_ram).
pub fn svm_cpu_fault(index: usize, fault: u64, address: u64, vma: (u64, u64), mm: u64) -> i32 {
    migrate::cpu_fault(index, fault, address, vma, mm)
}

/// A migration's copy between collection and finalize.
pub fn svm_copy(index: usize, vram: &[u64], pages: u64, to_vram: bool) -> i32 {
    migrate::copy(index, vram, pages, to_vram)
}

/// One per-process sysfs file (proc/<pid>).
pub fn proc_show(owner: u64, kind: u32, queue_id: u32, page: &mut [u8]) -> i64 {
    proc_files::show(owner, kind, queue_id, page)
}

/// The SVM buffer release work.
pub fn svm_gc_work(index: usize) {
    migrate::gc_work(index);
}

/// The SVM munmap work's report (kernel/kfd_bridge.c).
pub fn svm_unmapped(owner: u64, notifier: u64, start: u64, last: u64) {
    svm::unmapped(owner, notifier, start, last);
}

/// Teardown accounting: processes still open, for the owners report.
pub fn live_processes() -> usize {
    with_kfd(|kfd| kfd.processes.count())
}

const _: () = assert!(MAX_PROCESS_QUEUES <= slate_xtx::userq::manager::MAX_USER_QUEUES);
const _: () = assert!(MAX_KFD_PROCESSES <= u64::BITS as usize);
