//! Module: slate_xtx::kfd::process
//! Purpose: the KFD process table: one process per address space, its binding to a
//! render-node file, apertures, doorbell slice, memory handles and queue ids.
//! Created: 2026-12-09
//! Ported from: kfd_process.c (kfd_create_process, kfd_process_device_init_vm,
//! kfd_process_device_create_obj_handle), kfd_flat_memory.c (kfd_init_apertures_v9),
//! kfd_doorbell.c (init_doorbell_bitmap), kfd_device_queue_manager.c (allocate_doorbell,
//! allocate_sdma_queue) and amdgpu_amdkfd_gpuvm.c (alloc flags), Linux 7.4-rc6.
//! Architecture: kernel/kfd.rs owns the table under the KFD lock and keeps per-process
//! allocation and event tables in kernel buffers; memory and queues stay with the memory
//! manager and src/userq, which a process reaches through its bound file.

use crate::error::{Error, Result};
use crate::memory::bo::BoId;
use crate::memory::bo::{create, DOMAIN_GTT, DOMAIN_VRAM};
use crate::memory::vm::{VA_RESERVED_BOTTOM, VA_RESERVED_CSA_SIZE, VA_RESERVED_SEQ64_SIZE, VA_RESERVED_TRAP_SIZE};
use crate::uapi::file::FileId;
use crate::uapi::kfd::{alloc_flags as flag, Apertures, QueueKind};

/// Processes that may have /dev/slate_kfd open at once (one per address space).
pub const MAX_KFD_PROCESSES: usize = 32;
/// Memory handles one process may hold (upstream's idr is unbounded; the table is a
/// kernel buffer of this many entries, made at the first ACQUIRE_VM).
pub const MAX_ALLOCATIONS: usize = 8192;
/// KFD_MAX_NUM_OF_QUEUES_PER_PROCESS: doorbells in a process's slice and queue ids.
pub const MAX_QUEUES_PER_PROCESS: u32 = 1024;
/// Queues one process may have on the device, pqm_create_queue's HWS limit (ENOSPC
/// past it); Slate keeps them in the user-queue table.
pub const MAX_PROCESS_QUEUES: usize = 127;
/// KFD_QUEUE_DOORBELL_MIRROR_OFFSET: the second SDMA queue of a pair rings 512 up.
pub const DOORBELL_MIRROR_OFFSET: u32 = 512;
/// adev->doorbell_index.first_non_cp and last_non_cp on SOC21 (SDMA, IH, VCN).
pub const NON_CP_DOORBELLS_START: u32 = 0x100;
pub const NON_CP_DOORBELLS_END: u32 = 0x18f;
/// adev->doorbell_index.sdma_engine for the two SDMA 6 engines.
pub const SDMA_DOORBELL_INDEX: [u32; 2] = [0x100, 0x10a];
/// device_info.doorbell_size on SOC15: 64-bit doorbells.
pub const DOORBELL_BYTES: u32 = 8;
/// kfd_doorbell_process_slice: every queue id's doorbell, page aligned (two pages).
pub const DOORBELL_SLICE_BYTES: u64 = (MAX_QUEUES_PER_PROCESS * DOORBELL_BYTES) as u64;
/// KFD_CWSR_TBA_TMA_SIZE and KFD_CWSR_TMA_OFFSET: the trap handler page and, after it,
/// the TMA where SET_TRAP_HANDLER writes the second-level handler's addresses.
pub const CWSR_TBA_TMA_SIZE: u64 = 2 * 4096;
pub const CWSR_TMA_OFFSET: u64 = 4096 + 2048;
/// SDMA queues per engine KFD may use (8 less the gfx and paging ones).
pub const SDMA_QUEUES_PER_ENGINE: u32 = 6;
pub const SDMA_ENGINES: u32 = 2;

/// MAKE_LDS_APP_BASE_V9 and MAKE_SCRATCH_APP_BASE_V9: high 16 bits in the VA hole.
pub const LDS_APP_BASE: u64 = 0x1 << 48;
pub const SCRATCH_APP_BASE: u64 = 0x2 << 48;
const APP_LIMIT_LOW_MASK: u64 = 0xffff_ffff;
const APP_BASE_HIGH_MASK: u64 = 0xffff_ffff_0000_0000;
/// AMDGPU_GMC_HOLE_START: gpuvm_size is min(max_pfn << 12, the hole).
const GMC_HOLE_START: u64 = 0x0000_8000_0000_0000;

/// kfd_init_apertures_v9 for a VM of max_pfn GPU pages.
pub fn apertures(gpu_id: u32, max_pfn: u64) -> Apertures {
    let gpuvm_size = (max_pfn << 12).min(GMC_HOLE_START);

    Apertures {
        lds_base: LDS_APP_BASE,
        lds_limit: (LDS_APP_BASE & APP_BASE_HIGH_MASK) | APP_LIMIT_LOW_MASK,
        scratch_base: SCRATCH_APP_BASE,
        scratch_limit: (SCRATCH_APP_BASE & APP_BASE_HIGH_MASK) | APP_LIMIT_LOW_MASK,
        gpuvm_base: VA_RESERVED_BOTTOM,
        gpuvm_limit: gpuvm_size - 1,
        gpu_id,
    }
}

/// AMDGPU_VA_RESERVED_TRAP_START: the TBA/TMA pages sit past the hole, below seq64.
pub fn cwsr_base(max_pfn: u64) -> u64 {
    (max_pfn << 12) - VA_RESERVED_CSA_SIZE - VA_RESERVED_SEQ64_SIZE - VA_RESERVED_TRAP_SIZE
}

/// What one KFD allocation became in the memory manager (struct kgd_mem).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Allocation {
    pub used: bool,
    pub bo: BoId,
    /// The GEM handle in the bound file, closed when the allocation is freed.
    pub gem_handle: u32,
    pub va: u64,
    pub size: u64,
    pub flags: u32,
    pub mapped: bool,
    /// Pinned for the kernel (the event page), unpinned before free.
    pub kernel_pinned: bool,
    /// A userptr allocation's CPU address, which a CRIU checkpoint records.
    pub user_addr: u64,
    /// A userptr allocation's MMU interval notifier (0 for others) and the notifier
    /// sequence its pages were faulted at; a newer sequence means they may be stale.
    pub notifier: u64,
    pub seq: u64,
}

/// The GEM create of an allocation (amdgpu_amdkfd_gpuvm_alloc_memory_of_gpu).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemPlan {
    pub domain: u32,
    pub flags: u64,
}

/// The domain and create flags for KFD allocation flags. VRAM never falls back to GTT,
/// and is wiped on release so another process never sees it; doorbell, MMIO and userptr
/// allocations are made by their own paths.
pub fn gem_plan(flags: u32) -> Result<GemPlan> {
    let mut gem_flags = 0;

    if flags & flag::UNCACHED != 0 {
        gem_flags |= create::UNCACHED;
    }
    if flags & flag::COHERENT != 0 {
        gem_flags |= create::COHERENT;
    }
    if flags & flag::EXT_COHERENT != 0 {
        gem_flags |= create::EXT_COHERENT;
    }

    if flags & flag::VRAM != 0 {
        gem_flags |= create::VRAM_WIPE_ON_RELEASE;
        gem_flags |= if flags & flag::PUBLIC != 0 { create::CPU_ACCESS_REQUIRED } else { create::NO_CPU_ACCESS };
        if flags & flag::CONTIGUOUS != 0 {
            gem_flags |= create::VRAM_CONTIGUOUS;
        }
        return Ok(GemPlan { domain: DOMAIN_VRAM, flags: gem_flags });
    }

    if flags & flag::GTT != 0 {
        return Ok(GemPlan { domain: DOMAIN_GTT, flags: gem_flags });
    }

    Err(Error::InvalidArgument)
}

/// The page flags a mapping gets (get_pte_flags for GC 11 without XGMI): readable,
/// writable unless the allocation is read-only, executable when asked.
pub fn map_flags(flags: u32) -> u32 {
    use crate::memory::pte::{VM_PAGE_EXECUTABLE, VM_PAGE_READABLE, VM_PAGE_WRITEABLE};

    let mut page = VM_PAGE_READABLE;
    if flags & flag::WRITABLE != 0 {
        page |= VM_PAGE_WRITEABLE;
    }
    if flags & flag::EXECUTABLE != 0 {
        page |= VM_PAGE_EXECUTABLE;
    }
    // USERPTR imports bypass gem_plan, so carry their cache policy in the mapping.
    let coherent_userptr = flags & flag::USERPTR != 0
        && flags & (flag::COHERENT | flag::EXT_COHERENT | flag::UNCACHED) != 0;
    if coherent_userptr || flags & (flag::DOORBELL | flag::MMIO_REMAP) != 0 {
        page |= crate::memory::pte::VM_MTYPE_UC;
    }

    page
}

/// A process's doorbell slice and which ids its queues took (qpd->doorbell_bitmap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Doorbells {
    pub bo: BoId,
    pub gem_handle: u32,
    /// The slice's first dword index on the doorbell BAR.
    pub first_dword: u32,
    pub bitmap: [u64; (MAX_QUEUES_PER_PROCESS / 64) as usize],
}

impl Doorbells {
    /// init_doorbell_bitmap: SDMA, IH and VCN doorbells and their mirrors are reserved.
    pub fn new(bo: BoId, gem_handle: u32, first_dword: u32) -> Doorbells {
        let mut doorbells =
            Doorbells { bo, gem_handle, first_dword, bitmap: [0; (MAX_QUEUES_PER_PROCESS / 64) as usize] };

        for id in NON_CP_DOORBELLS_START..=NON_CP_DOORBELLS_END {
            doorbells.set(id, true);
            doorbells.set(id + DOORBELL_MIRROR_OFFSET, true);
        }

        doorbells
    }

    fn set(&mut self, id: u32, on: bool) {
        let word = &mut self.bitmap[(id / 64) as usize];
        if on {
            *word |= 1 << (id % 64);
        } else {
            *word &= !(1 << (id % 64));
        }
    }

    fn test(&self, id: u32) -> bool {
        self.bitmap[(id / 64) as usize] & (1 << (id % 64)) != 0
    }

    /// allocate_doorbell with a CRIU restore id for a CP queue: that id, if it is free.
    pub fn take_cp(&mut self, id: u32) -> Result<()> {
        if id >= MAX_QUEUES_PER_PROCESS || self.test(id) {
            return Err(Error::InvalidArgument);
        }
        self.set(id, true);
        Ok(())
    }

    /// allocate_doorbell for a CP queue: the first free id.
    pub fn alloc_cp(&mut self) -> Result<u32> {
        let id = (0..MAX_QUEUES_PER_PROCESS).find(|id| !self.test(*id)).ok_or(Error::Busy)?;
        self.set(id, true);
        Ok(id)
    }

    /// deallocate_doorbell; SDMA ids are static and stay reserved.
    pub fn free(&mut self, id: u32, kind: QueueKind) {
        if kind == QueueKind::Compute && id < MAX_QUEUES_PER_PROCESS {
            self.set(id, false);
        }
    }

    /// amdgpu_doorbell_index_on_bar: the absolute dword index of a doorbell id.
    pub fn dword_index(&self, id: u32) -> u32 {
        self.first_dword + id * (DOORBELL_BYTES / 4)
    }
}

/// allocate_doorbell's static SDMA id: engine base, the mirror for odd queues, then
/// the pair number.
pub fn sdma_doorbell_id(engine: u32, queue: u32) -> Result<u32> {
    let base = *SDMA_DOORBELL_INDEX.get(engine as usize).ok_or(Error::InvalidArgument)?;
    Ok(base + (queue & 1) * DOORBELL_MIRROR_OFFSET + (queue >> 1))
}

/// The device's SDMA queue slots for KFD (dqm->sdma_bitmap): bit = engine + queue * 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SdmaSlots {
    used: u32,
}

impl SdmaSlots {
    /// allocate_sdma_queue: the first free slot, or the asked engine's first free queue.
    pub fn alloc(&mut self, engine: Option<u32>) -> Result<(u32, u32)> {
        let total = SDMA_ENGINES * SDMA_QUEUES_PER_ENGINE;
        let bit = (0..total)
            .filter(|bit| engine.is_none_or(|engine| bit % SDMA_ENGINES == engine))
            .find(|bit| self.used & (1 << bit) == 0)
            .ok_or(Error::NoSpace)?;

        self.used |= 1 << bit;
        Ok((bit % SDMA_ENGINES, bit / SDMA_ENGINES))
    }

    /// allocate_sdma_queue with a CRIU restore id (the slot bit, sdma_id upstream):
    /// EINVAL past the slots, EBUSY when another queue holds it.
    pub fn take(&mut self, sdma_id: u32) -> Result<(u32, u32)> {
        if sdma_id >= SDMA_ENGINES * SDMA_QUEUES_PER_ENGINE {
            return Err(Error::InvalidArgument);
        }
        if self.used & (1 << sdma_id) != 0 {
            return Err(Error::Busy);
        }
        self.used |= 1 << sdma_id;
        Ok((sdma_id % SDMA_ENGINES, sdma_id / SDMA_ENGINES))
    }

    /// The slot bit of an engine's queue (q->sdma_id).
    pub fn id_of(engine: u32, queue: u32) -> u32 {
        engine + queue * SDMA_ENGINES
    }

    pub fn free(&mut self, engine: u32, queue: u32) {
        let bit = engine + queue * SDMA_ENGINES;
        if bit < u32::BITS {
            self.used &= !(1 << bit);
        }
    }
}

/// The runtime state ROCr enables (kfd_runtime_info.runtime_state,
/// DEBUG_RUNTIME_STATE_*): the busy and error states record a debug activation that
/// could not be applied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum RuntimeState {
    #[default]
    Disabled = 0,
    Enabled = 1,
    EnabledBusy = 2,
    EnabledError = 3,
}

/// What a queue looked like when it was made, for debugger snapshots and CRIU
/// (struct queue_properties).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueShape {
    pub ring_base: u64,
    pub ring_size: u64,
    pub write_ptr: u64,
    pub read_ptr: u64,
    pub eop_address: u64,
    pub eop_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub priority: u32,
    pub percent: u32,
    pub aql: bool,
}

impl QueueShape {
    pub const EMPTY: QueueShape = QueueShape {
        ring_base: 0,
        ring_size: 0,
        write_ptr: 0,
        read_ptr: 0,
        eop_address: 0,
        eop_size: 0,
        ctx_save_restore_address: 0,
        ctx_save_restore_size: 0,
        ctl_stack_size: 0,
        priority: 0,
        percent: 0,
        aql: false,
    };
}

/// One KFD queue of a process: its id, engine and where the user-queue table keeps it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessQueue {
    pub used: bool,
    pub queue_id: u32,
    pub kind: QueueKind,
    pub doorbell_id: u32,
    /// The slot and generation in userq::manager's table.
    pub slot: usize,
    pub userq_id: u32,
    pub sdma: Option<(u32, u32)>,
    pub gws: bool,
    /// The queue's exceptions for the debugger (exception_status, KFD_EC_MASK bits).
    pub exception_status: u64,
    /// Suspended by the debugger.
    pub suspended: bool,
    pub shape: QueueShape,
}

/// The device half of a process (struct kfd_process_device).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessDevice {
    pub device: usize,
    /// The GPU id the process uses (user_gpu_id): the device's own, unless a CRIU
    /// restore kept the one the process had when it was checkpointed.
    pub gpu_id: u32,
    /// ACQUIRE_VM: the render-node file whose VM KFD uses, its drm_file and the struct
    /// file reference held until the process goes.
    pub file: Option<FileId>,
    pub drm_file: u64,
    pub filp: u64,
    pub doorbells: Option<Doorbells>,
    /// The TBA/TMA pages (kernel buffer mapped at cwsr_base) and their GPU VA.
    pub cwsr_bo: Option<BoId>,
    pub cwsr_vram: u64,
    pub tba_addr: u64,
    pub tma_addr: u64,
    pub scratch_va: u64,
    pub default_policy_coherent: bool,
}

impl ProcessDevice {
    pub const fn new(device: usize, gpu_id: u32) -> ProcessDevice {
        ProcessDevice {
            device,
            gpu_id,
            file: None,
            drm_file: 0,
            filp: 0,
            doorbells: None,
            cwsr_bo: None,
            cwsr_vram: 0,
            tba_addr: 0,
            tma_addr: 0,
            scratch_va: 0,
            default_policy_coherent: true,
        }
    }
}

/// A process's queues (the process queue manager's list), kept apart from the device
/// half so that small copies of it stay small.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessQueues {
    pub entries: [ProcessQueue; MAX_PROCESS_QUEUES],
}

impl ProcessQueues {
    pub const EMPTY: ProcessQueues = ProcessQueues {
        entries: [ProcessQueue {
            used: false,
            queue_id: 0,
            kind: QueueKind::Compute,
            doorbell_id: 0,
            slot: 0,
            userq_id: 0,
            sdma: None,
            gws: false,
            exception_status: 0,
            suspended: false,
            shape: QueueShape::EMPTY,
        }; MAX_PROCESS_QUEUES],
    };

    /// pqm's queue id bitmap: the lowest id no queue holds.
    pub fn free_queue_id(&self) -> Result<u32> {
        (0..MAX_QUEUES_PER_PROCESS)
            .find(|id| !self.entries.iter().any(|queue| queue.used && queue.queue_id == *id))
            .ok_or(Error::NoSpace)
    }

    /// assign_queue_slot_by_qid for a CRIU restore: the id must be free.
    pub fn check_queue_id(&self, queue_id: u32) -> Result<()> {
        if queue_id >= MAX_QUEUES_PER_PROCESS || self.queue(queue_id).is_some() {
            return Err(Error::InvalidArgument);
        }
        Ok(())
    }

    pub fn free_entry(&self) -> Result<usize> {
        self.entries.iter().position(|queue| !queue.used).ok_or(Error::NoSpace)
    }

    pub fn queue(&self, queue_id: u32) -> Option<&ProcessQueue> {
        self.entries.iter().find(|queue| queue.used && queue.queue_id == queue_id)
    }

    pub fn queue_mut(&mut self, queue_id: u32) -> Option<&mut ProcessQueue> {
        self.entries.iter_mut().find(|queue| queue.used && queue.queue_id == queue_id)
    }

    pub fn count(&self) -> usize {
        self.entries.iter().filter(|queue| queue.used).count()
    }
}

/// One process (struct kfd_process). The address space is the key: one open from the
/// same mm shares it, as kfd_create_process does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KfdProcess {
    pub used: bool,
    pub mm: u64,
    pub tgid: u64,
    pub opens: u32,
    pub generation: u32,
    /// A secondary context of the address space (AMDKFD_IOC_CREATE_PROCESS, 1.19): it
    /// belongs to one file only and never matches an open.
    pub secondary: bool,
    /// The opener's command name, for SMI process lines.
    pub comm: [u8; crate::kfd::smi::COMM_BYTES],
    pub pdd: Option<ProcessDevice>,
}

impl KfdProcess {
    pub const EMPTY: KfdProcess = KfdProcess {
        used: false,
        mm: 0,
        tgid: 0,
        opens: 0,
        generation: 0,
        secondary: false,
        comm: [0; crate::kfd::smi::COMM_BYTES],
        pdd: None,
    };
}

/// The global table (kfd_processes_table).
#[derive(Debug)]
pub struct KfdProcesses {
    pub processes: [KfdProcess; MAX_KFD_PROCESSES],
    next_generation: u32,
}

impl KfdProcesses {
    pub const EMPTY: KfdProcesses =
        KfdProcesses { processes: [KfdProcess::EMPTY; MAX_KFD_PROCESSES], next_generation: 1 };

    /// kfd_create_process: the slot of mm's process, made on its first open. Returns
    /// (slot, created).
    pub fn open(&mut self, mm: u64, tgid: u64) -> Result<(usize, bool)> {
        if let Some(slot) =
            self.processes.iter().position(|process| process.used && !process.secondary && process.mm == mm)
        {
            self.processes[slot].opens += 1;
            return Ok((slot, false));
        }

        let slot = self.processes.iter().position(|process| !process.used).ok_or(Error::NoSpace)?;
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        self.processes[slot] = KfdProcess { used: true, mm, tgid, opens: 1, generation, ..KfdProcess::EMPTY };

        Ok((slot, true))
    }

    /// kfd_ioctl_create_process: a secondary context of the primary at slot, which gives
    /// up the calling file's open. Returns the new slot and whether the primary must be
    /// torn down (that file was its last).
    pub fn create_secondary(&mut self, slot: usize, generation: u32) -> Result<(usize, bool)> {
        let primary = *self.get(slot, generation).ok_or(Error::InvalidArgument)?;
        if primary.secondary {
            return Err(Error::InvalidArgument);
        }

        let free = self.processes.iter().position(|process| !process.used).ok_or(Error::NoSpace)?;
        let next = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        self.processes[free] = KfdProcess {
            used: true,
            mm: primary.mm,
            tgid: primary.tgid,
            opens: 1,
            generation: next,
            secondary: true,
            comm: primary.comm,
            pdd: None,
        };

        Ok((free, self.close(slot)))
    }

    /// kfd_release: true when the last open went and the process must be torn down.
    pub fn close(&mut self, slot: usize) -> bool {
        match self.processes.get_mut(slot) {
            Some(process) if process.used => {
                process.opens = process.opens.saturating_sub(1);
                process.opens == 0
            }
            _ => false,
        }
    }

    pub fn get(&self, slot: usize, generation: u32) -> Option<&KfdProcess> {
        self.processes.get(slot).filter(|process| process.used && process.generation == generation)
    }

    pub fn get_mut(&mut self, slot: usize, generation: u32) -> Option<&mut KfdProcess> {
        self.processes.get_mut(slot).filter(|process| process.used && process.generation == generation)
    }

    /// The process whose bound file has this user-queue PASID owner.
    pub fn by_file(&self, device: usize, file: FileId) -> Option<usize> {
        self.processes.iter().position(|process| {
            process.used && process.pdd.is_some_and(|pdd| pdd.device == device && pdd.file == Some(file))
        })
    }

    pub fn forget(&mut self, slot: usize) {
        if let Some(process) = self.processes.get_mut(slot) {
            *process = KfdProcess::EMPTY;
        }
    }

    pub fn count(&self) -> usize {
        self.processes.iter().filter(|process| process.used).count()
    }
}

/// The allocation index of a free table entry (idr_alloc from 0).
pub fn free_allocation(table: &[Allocation]) -> Result<usize> {
    table.iter().position(|entry| !entry.used).ok_or(Error::NoSpace)
}
