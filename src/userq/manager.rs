//! Module: slate_xtx::userq::manager
//! Purpose: the device's user queues and the processes that own them: MQDs, MES map,
//! unmap, preempt, restore and reset, hang deadlines, eviction and reset hooks.
//! Created: 2026-12-09
//! Ported from: amdgpu_userq.c (create, destroy, the map/unmap/preempt/restore helpers,
//! evict_all, restore_all, hang_detect_work, process_fence_irq, suspend, resume,
//! pre_reset, post_reset, mgr_fini) and mes_userqueue.c, Linux 7.4-rc6.
//! Architecture: ProbedDevice holds one UserQueues, used under the device lock. The
//! kernel layer (kernel/userq.rs) prepares buffers under the memory lock first (see
//! resources.rs), then calls insert; every MES frame goes through ip::mes11.

use crate::error::{Error, Result};
use crate::ip::gfx11::{Gfx11, PIPE_PRIO_NORMAL, QUEUE_PRIORITY_MINIMUM};
use crate::ip::mes11::{self, AddQueue};
use crate::ip::{sdma6, Hardware};
use crate::kfd::mqd::{self as kfd_mqd, MqdQueue, WaveState};
use crate::memory::bo::BoId;
use crate::owners::objects::ObjectBridge;
use crate::recovery::userq::UserQueuePolicy;
use crate::submit::ctx::{HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX};
use crate::submit::ring::{MqdProps, RingType};
use crate::submit::sched::TimeoutConfig;
use crate::submit::state::SubmitState;
use crate::submit::{read_vram64, write_vram64, GpuMemory};

use super::eviction::EvictionFence;

/// UPDATE_FLAG_DBG_WA_ENABLE's static thread mask: half the CUs of every SE.
const DBG_WA_SE_MASK: u32 = 0xffff;
use super::fence::{Created, FenceDrivers, MAX_WAIT_REFS, NO_DRIVER};
use super::state::{transition, Operation, QueueState, StateTrace, TraceEntry};

/// User queues per device, DRM and KFD together; room for one KFD process at the HWS
/// limit of 127 queues. Each holds a pinned MQD and gang context page.
pub const MAX_USER_QUEUES: usize = 128;
/// Processes (open files) with user queues per device; the index gives the PASID.
pub const MAX_USERQ_PROCESSES: usize = 32;
/// AMDGPU_MAX_USERQ_COUNT: queue ids per file run from 1 to this.
pub const MAX_USERQ_COUNT: u32 = 512;

/// mes_userq_map: process quantum 10 ms and gang quantum 1 ms, in 100 ns units.
const PROCESS_QUANTUM: u64 = 100_000;
const GANG_QUANTUM: u64 = 10_000;
/// AMDGPU_MES_PRIORITY_LEVEL_*.
const MES_PRIORITY_LOW: u32 = 0;
const MES_PRIORITY_NORMAL: u32 = 1;
const MES_PRIORITY_MEDIUM: u32 = 2;
const MES_PRIORITY_HIGH: u32 = 3;
const MES_PRIORITY_REALTIME: u32 = 4;
/// AMDGPU_USERQ_CREATE_FLAGS_QUEUE_PRIORITY_*.
pub const PRIORITY_NORMAL_LOW: u32 = 0;
pub const PRIORITY_LOW: u32 = 1;
pub const PRIORITY_NORMAL_HIGH: u32 = 2;
pub const PRIORITY_HIGH: u32 = 3;

/// mes_userq_preempt waits 2100 ms for the suspend fence, polling every microsecond.
const PREEMPT_TIMEOUT_US: u32 = 2_100_000;
const PREEMPT_POLL_US: u32 = 1;

/// The first PASID; zero means none (amdgpu_pasid_alloc never hands it out).
const FIRST_PASID: u32 = 1;

/// A kernel buffer a queue or process owns: a pinned, contiguous, CPU-visible VRAM
/// buffer of the memory manager, written through BAR 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelPage {
    pub bo: BoId,
    pub vram_offset: u64,
    pub gpu_addr: u64,
}

/// userq_vas: the user buffers a queue needs mapped, checked again before restore.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueVas {
    pub queue: u64,
    pub wptr: u64,
    pub rptr: u64,
    pub eop: u64,
    pub shadow: u64,
    pub csa: u64,
}

impl QueueVas {
    /// The VAs set, as amdgpu_userq_buffer_vas_mapped walks va_array.
    pub fn each(&self) -> [u64; 6] {
        [self.queue, self.wptr, self.rptr, self.eop, self.shadow, self.csa]
    }
}

/// Everything create prepared under the memory lock for one queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueDesc {
    pub file: u32,
    pub hw_ip: u32,
    pub priority: u32,
    pub secure: bool,
    pub queue_va: u64,
    pub queue_size: u64,
    pub rptr_va: u64,
    pub wptr_va: u64,
    /// The doorbell's absolute dword index on the BAR, the user's offset, and its buffer.
    pub doorbell_index: u32,
    pub doorbell_offset: u32,
    pub doorbell_bo: BoId,
    pub mqd: KernelPage,
    pub gang_ctx: KernelPage,
    /// The write pointer's buffer and the MC address MES polls.
    pub wptr_bo: BoId,
    pub wptr_mc_addr: u64,
    pub vas: QueueVas,
    /// The IP-specific MQD inputs (drm_amdgpu_userq_mqd_*): compute EOP, gfx shadow
    /// and CSA, SDMA CSA.
    pub eop_va: u64,
    pub shadow_va: u64,
    pub csa_va: u64,
    pub owner_pid: u64,
    /// Set for a KFD queue (M15): its MQD comes from kfd::mqd and MES maps it as a KFD
    /// process's queue; it has no user fences and needs no user-queue firmware.
    pub kfd: Option<KfdQueueDesc>,
}

/// What a KFD queue adds to a user queue (struct queue_properties and qpd's trap state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdQueueDesc {
    pub mqd: MqdQueue,
    pub tba_addr: u64,
    pub tma_addr: u64,
    pub mec_fw_version: u32,
    /// GWS holders run alone on their pipe (exclusively_scheduled).
    pub gws: bool,
    /// add_queue_mes's trap_en: off on GC 11.0.0-11.0.3 (kfd_dbg_has_cwsr_workaround).
    pub trap_en: bool,
    /// Suspended by the debugger (KFD_IOC_DBG_TRAP_SUSPEND_QUEUES): no map, not even
    /// a restore after eviction, brings it back until it is resumed.
    pub suspended: bool,
    /// The CWSR debug workaround of GC 11.0.0-11.0.3: waves are kept to half the CUs
    /// of each SE (UPDATE_FLAG_DBG_WA_ENABLE).
    pub dbg_wa: bool,
    /// set_queue_as_reset: MES reset the queue after a hang; it never goes back on MES,
    /// not even after a full reset (is_reset).
    pub reset: bool,
}

/// struct amdgpu_usermode_queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UserQueue {
    pub used: bool,
    pub generation: u32,
    pub queue_id: u32,
    pub state: QueueState,
    pub desc: QueueDesc,
    pub driver: u16,
    /// The seqno of the newest fence SIGNAL created (last_fence).
    pub last_fence: Option<u64>,
    /// Other queues' drivers WAIT gave this queue, moved onto its next fence.
    pub wait_refs: [u16; MAX_WAIT_REFS],
    /// When the hang work checks this queue (amdgpu_userq_start_hang_detect_work).
    pub hang_deadline_ms: Option<u64>,
    /// One preempt/resume attempt per stalled head, renewed only by a fence.
    retried: bool,
    /// MES has not confirmed release of this queue for a memory move.
    release_pending: bool,
}

/// One process with user queues (struct amdgpu_userq_mgr and the eviction fence).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Process {
    pub used: bool,
    pub file: u32,
    pub pasid: u32,
    /// The MES process context page (proc_ctx_obj), made with the first queue.
    pub proc_ctx: Option<KernelPage>,
    /// amdgpu_gmc_pd_addr of the VM's root, refreshed before every map.
    pub pd_addr: u64,
    pub seq64_mapped: bool,
    pub eviction: EvictionFence,
    /// The queues are unmapped for a move and the resume work must bring them back.
    pub restore_pending: bool,
    /// When they were unmapped, so the restore leaves memory a moment to move.
    pub evicted_ms: u64,
    pub queues: u32,
    /// A debugged KFD runtime: ADD_QUEUE keeps the process context SET_SHADER_DEBUGGER
    /// filled (skip_process_ctx_clear).
    pub kfd_skip_ctx_clear: bool,
    /// A KFD process CRIU paused (queues_paused) or is restoring: its KFD queues stay
    /// off MES, through eviction and restore too, until UNPAUSE or RESUME.
    pub kfd_paused: bool,
    /// True once MMU_NOTIFY_RELEASE fired for this process's mm: its userptr/SVM pages
    /// are being freed by exit_mm() before /dev/kfd closes, so its queues must stay off
    /// hardware permanently and never be mapped or restored again.
    pub kfd_mm_released: bool,
    /// True once a queue unmap failed; keep proc_ctx pinned so live MES cannot DMA
    /// into a recycled VRAM page before a full GPU reset.
    pub ctx_pinned: bool,
}

/// What the hang work found for one queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HangOutcome {
    /// MES reset the queue; its fences completed with ECANCELED.
    Reset { file: u32, queue_id: u32, owner_pid: u64 },
    /// The reset failed or MES is wedged: a full reset with source USERQ follows.
    Escalate { file: u32, queue_id: u32, owner_pid: u64 },
}

/// Counters for debugfs and leak checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UserQueueStats {
    pub created: u64,
    pub destroyed: u64,
    pub queue_resets: u64,
    pub escalations: u64,
    pub evictions: u64,
    pub restores: u64,
    pub invalid_va: u64,
    /// The step and error of the latest failed insert, for the kernel log.
    pub last_insert_failure: Option<(&'static str, Error)>,
}

/// Buffers a destroyed queue or closed process leaves to the memory manager.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Released {
    pub pages: [Option<KernelPage>; 3],
    pub doorbell_bo: Option<BoId>,
    pub wptr_bo: Option<BoId>,
    /// True when MES could not remove the queue and a full reset should follow.
    pub reset_needed: bool,
}

/// The device's user queues (adev->userq_doorbell_xa and every userq_mgr).
#[derive(Debug)]
pub struct UserQueues {
    pub policy: UserQueuePolicy,
    queues: [UserQueue; MAX_USER_QUEUES],
    processes: [Process; MAX_USERQ_PROCESSES],
    pub fences: FenceDrivers,
    pub trace: StateTrace,
    pub stats: UserQueueStats,
    /// The doorbell and error of the last queue MES would not unmap for an eviction.
    pub last_evict_failure: Option<(u32, Error)>,
    /// vm_manager.max_pfn, for each queue's VA range.
    pub max_pfn: u64,
    next_generation: u32,
    suspend_seq: u32,
}

const EMPTY_QUEUE: UserQueue = UserQueue {
    used: false,
    generation: 0,
    queue_id: 0,
    state: QueueState::Unmapped,
    desc: QueueDesc {
        file: 0,
        hw_ip: 0,
        priority: 0,
        secure: false,
        queue_va: 0,
        queue_size: 0,
        rptr_va: 0,
        wptr_va: 0,
        doorbell_index: 0,
        doorbell_offset: 0,
        doorbell_bo: BoId { slot: 0, generation: 0 },
        mqd: KernelPage { bo: BoId { slot: 0, generation: 0 }, vram_offset: 0, gpu_addr: 0 },
        gang_ctx: KernelPage { bo: BoId { slot: 0, generation: 0 }, vram_offset: 0, gpu_addr: 0 },
        wptr_bo: BoId { slot: 0, generation: 0 },
        wptr_mc_addr: 0,
        vas: QueueVas { queue: 0, wptr: 0, rptr: 0, eop: 0, shadow: 0, csa: 0 },
        eop_va: 0,
        shadow_va: 0,
        csa_va: 0,
        owner_pid: 0,
        kfd: None,
    },
    driver: NO_DRIVER,
    last_fence: None,
    wait_refs: [NO_DRIVER; MAX_WAIT_REFS],
    hang_deadline_ms: None,
    retried: false,
    release_pending: false,
};

const EMPTY_PROCESS: Process = Process {
    used: false,
    file: 0,
    pasid: 0,
    proc_ctx: None,
    pd_addr: 0,
    seq64_mapped: false,
    eviction: EvictionFence::INITIAL,
    restore_pending: false,
    evicted_ms: 0,
    queues: 0,
    kfd_skip_ctx_clear: false,
    kfd_paused: false,
    kfd_mm_released: false,
    ctx_pinned: false,
};

/// amdgpu_userq_start_hang_detect_work's timeout for a queue type: the gfx, compute
/// or sdma lockup timeout; an infinite one never fires.
pub fn hang_timeout_ms(timeouts: &TimeoutConfig, hw_ip: u32) -> u64 {
    let ring_type = match hw_ip {
        HW_IP_COMPUTE => RingType::Compute,
        HW_IP_DMA => RingType::Sdma,
        _ => RingType::Gfx,
    };

    timeouts.for_ring_type(ring_type).unwrap_or(u64::MAX)
}

/// mes_v11_0 convert_to_mes_priority_level preserves levels through REALTIME
/// within the process. The global gang priority stays NORMAL.
pub const fn kfd_inprocess_priority(priority: u32) -> u32 {
    match priority {
        MES_PRIORITY_LOW..=MES_PRIORITY_REALTIME => priority,
        _ => MES_PRIORITY_NORMAL,
    }
}

/// init_mqd_sdma clears a whole page under MES.
const KFD_SDMA_MQD_BYTES: u64 = 4096;

/// convert_to_mes_priority.
pub const fn mes_priority(priority: u32) -> u32 {
    match priority {
        PRIORITY_LOW => MES_PRIORITY_LOW,
        PRIORITY_NORMAL_HIGH => MES_PRIORITY_MEDIUM,
        PRIORITY_HIGH => MES_PRIORITY_HIGH,
        _ => MES_PRIORITY_NORMAL,
    }
}

impl UserQueues {
    pub const EMPTY: UserQueues = UserQueues {
        policy: UserQueuePolicy::DEFAULT,
        queues: [EMPTY_QUEUE; MAX_USER_QUEUES],
        processes: [EMPTY_PROCESS; MAX_USERQ_PROCESSES],
        fences: FenceDrivers::EMPTY,
        trace: StateTrace::EMPTY,
        last_evict_failure: None,
        stats: UserQueueStats {
            created: 0,
            destroyed: 0,
            queue_resets: 0,
            escalations: 0,
            evictions: 0,
            restores: 0,
            invalid_va: 0,
            last_insert_failure: None,
        },
        max_pfn: 0,
        next_generation: 1,
        suspend_seq: 0,
    };

    /// Clears the slot in place (remove); the kernel layer already returned the buffers.
    pub fn clear(&mut self) {
        for queue in self.queues.iter_mut() {
            *queue = EMPTY_QUEUE;
        }

        for process in self.processes.iter_mut() {
            *process = EMPTY_PROCESS;
        }

        self.fences.forget();
        self.trace.clear();
        self.stats = UserQueueStats::default();
        self.policy = UserQueuePolicy::DEFAULT;
        self.max_pfn = 0;
        self.next_generation = 1;
        self.suspend_seq = 0;
        self.last_evict_failure = None;
    }

    /// amdgpu_userq_get_supported_ip_mask: the AMDGPU_HW_IP bits that take user queues,
    /// which INFO reports as dev_info.userq_ip_mask.
    pub fn supported_ip_mask(&self) -> u32 {
        let mut mask = 0;

        if self.policy.gfx_compute {
            mask |= (1 << HW_IP_GFX) | (1 << HW_IP_COMPUTE);
        }
        if self.policy.sdma {
            mask |= 1 << HW_IP_DMA;
        }

        mask
    }

    /// amdgpu_userq_enabled.
    pub fn enabled(&self) -> bool {
        self.supported_ip_mask() != 0
    }

    /// True when the engine takes user queues (adev->userq_funcs[ip] is set).
    pub fn supports(&self, hw_ip: u32) -> bool {
        hw_ip < u32::BITS && self.supported_ip_mask() & (1 << hw_ip) != 0
    }

    // ---- processes

    pub fn process(&self, file: u32) -> Option<&Process> {
        self.processes.iter().find(|process| process.used && process.file == file)
    }

    pub fn process_mut(&mut self, file: u32) -> Option<&mut Process> {
        self.processes.iter_mut().find(|process| process.used && process.file == file)
    }

    /// amdgpu_userq_mgr_init on first use: a PASID for MES's process_id.
    pub fn open_process(&mut self, file: u32) -> Result<&mut Process> {
        if let Some(index) = self.processes.iter().position(|process| process.used && process.file == file) {
            return Ok(&mut self.processes[index]);
        }

        let index = self.processes.iter().position(|process| !process.used).ok_or(Error::NoSpace)?;
        self.processes[index] = Process { used: true, file, pasid: FIRST_PASID + index as u32, ..EMPTY_PROCESS };

        Ok(&mut self.processes[index])
    }

    /// The file of a PASID, for user-queue VM faults.
    pub fn file_of_pasid(&self, pasid: u32) -> Option<u32> {
        self.processes.iter().find(|process| process.used && process.pasid == pasid).map(|process| process.file)
    }

    /// Processes that wait for the resume work.
    pub fn restore_pending(&self) -> impl Iterator<Item = u32> + '_ {
        self.processes.iter()
            .filter(|p| p.used && p.restore_pending && !p.kfd_mm_released && p.eviction.is_signaled())
            .map(|p| p.file)
    }

    /// True if any queue of `file` may still be active on hardware or awaiting MES release.
    pub fn file_has_live_hw_queues(&self, file: u32) -> bool {
        self.queues.iter().any(|q| {
            q.used
                && q.desc.file == file
                && (matches!(q.state, QueueState::Mapped | QueueState::Preempted) || q.release_pending)
        })
    }

    // ---- queues

    /// amdgpu_userq_get: the slot of a file's queue id.
    pub fn find(&self, file: u32, queue_id: u32) -> Option<usize> {
        self.queues.iter().position(|queue| queue.used && queue.desc.file == file && queue.queue_id == queue_id)
    }

    pub fn queue(&self, slot: usize) -> Option<&UserQueue> {
        self.queues.get(slot).filter(|queue| queue.used)
    }

    /// The slots of a file's queues.
    pub fn slots_of(&self, file: u32) -> impl Iterator<Item = usize> + '_ {
        self.queues
            .iter()
            .enumerate()
            .filter(move |(_, queue)| queue.used && queue.desc.file == file)
            .map(|(slot, _)| slot)
    }

    pub fn active_count(&self) -> usize {
        self.queues.iter().filter(|queue| queue.used).count()
    }

    /// KFD's workload follows registered queues, including temporarily evicted
    /// or suspended queues. Ordinary DRM user queues do not count.
    pub fn has_kfd_queues(&self) -> bool {
        self.queues.iter().any(|queue| queue.used && queue.desc.kfd.is_some())
    }

    /// True while any queue may run, for the runtime PM check (power::report_runtime_facts).
    pub fn any_mapped(&self) -> bool {
        self.queues.iter().any(|queue| queue.used && queue.state == QueueState::Mapped)
    }

    /// The slot of the queue on a doorbell (adev->userq_doorbell_xa).
    pub fn by_doorbell(&self, doorbell_index: u32) -> Option<usize> {
        self.queues.iter().position(|queue| queue.used && queue.desc.doorbell_index == doorbell_index)
    }

    /// A free slot and queue id for a file (xa_alloc over 1..=AMDGPU_MAX_USERQ_COUNT).
    fn reserve_slot(&self, file: u32) -> Result<(usize, u32)> {
        let slot = self.queues.iter().position(|queue| !queue.used).ok_or(Error::NoSpace)?;
        let queue_id = (1..=MAX_USERQ_COUNT).find(|id| self.find(file, *id).is_none()).ok_or(Error::NoSpace)?;

        Ok((slot, queue_id))
    }

    fn record(&mut self, slot: usize, op: Operation, ok: bool) -> QueueState {
        let queue = &mut self.queues[slot];
        let from = queue.state;

        if let Some(to) = transition(from, op, ok) {
            queue.state = to;
            if to != from {
                self.trace.record(TraceEntry {
                    file: queue.desc.file,
                    queue_id: queue.queue_id,
                    from,
                    to,
                    op: Some(op),
                });
            }
        }

        self.queues[slot].state
    }

    /// The second half of amdgpu_userq_create, under the device lock: the fence driver,
    /// the MQD (mes_userq_mqd_create), the doorbell entry and the first map. On error
    /// nothing is left here and the caller gives the prepared buffers back.
    pub fn insert<H: Hardware + GpuMemory, B: ObjectBridge>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        bridge: &mut B,
        desc: QueueDesc,
    ) -> Result<(usize, u32)> {
        let mut step = "start";
        let result = self.insert_steps(hw, s, bridge, desc, &mut step);
        if let Err(error) = result {
            self.stats.last_insert_failure = Some((step, error));
        }
        result
    }

    fn insert_steps<H: Hardware + GpuMemory, B: ObjectBridge>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        bridge: &mut B,
        desc: QueueDesc,
        step: &mut &'static str,
    ) -> Result<(usize, u32)> {
        // KFD queues need only MES, not the user-queue firmware gates (M15).
        if !self.supports(desc.hw_ip) && desc.kfd.is_none() {
            return Err(Error::InvalidArgument);
        }

        if self.by_doorbell(desc.doorbell_index).is_some() {
            return Err(Error::Busy);
        }

        *step = "slot";
        let (slot, queue_id) = self.reserve_slot(desc.file)?;
        *step = "process context";
        let process = self.process(desc.file).ok_or(Error::NoEntry)?;
        if process.kfd_mm_released {
            return Err(Error::NoProcess);
        }
        process.proc_ctx.ok_or(Error::NoDevice)?;
        // KFD queues signal through events, so they take no fence driver.
        let driver = if desc.kfd.is_some() { NO_DRIVER } else { self.fences.alloc(hw, bridge)? };

        *step = "mqd";
        if let Err(error) = self.write_mqd(hw, &desc, driver) {
            self.fences.put(bridge, driver);
            return Err(error);
        }

        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        self.queues[slot] = UserQueue { used: true, generation, queue_id, desc, driver, ..EMPTY_QUEUE };

        // amdgpu_userq_ensure_ev_fence: the queue only runs under an armed fence.
        if let Some(process) = self.process_mut(desc.file) {
            if process.eviction.is_signaled() && !process.restore_pending {
                process.eviction.rearm();
            }
            process.queues += 1;
        }

        // A process whose queues are evicted gets the new one mapped by its restore.
        let evicted = self.process(desc.file).is_some_and(|process| process.restore_pending);
        if !evicted {
            *step = "map";
            if let Err(error) = self.map(hw, s, slot) {
                self.forget(bridge, slot);
                return Err(error);
            }
        }

        self.stats.created += 1;
        Ok((slot, queue_id))
    }

    /// mes_userq_mqd_create's MQD: the generic MQD writer of the engine with the
    /// queue's properties (the MQD of a user queue is unprivileged).
    fn write_mqd<H: Hardware + GpuMemory>(&self, hw: &mut H, desc: &QueueDesc, driver: u16) -> Result<()> {
        if let Some(kfd) = desc.kfd {
            return match desc.hw_ip {
                HW_IP_COMPUTE => {
                    let mut mqd = kfd.mqd;
                    if kfd.dbg_wa {
                        mqd.se_mask = [DBG_WA_SE_MASK; kfd_mqd::MAX_SE];
                    }
                    kfd_mqd::write_compute(hw, desc.mqd.vram_offset, desc.mqd.gpu_addr, &mqd, kfd.mec_fw_version)
                }
                HW_IP_DMA => kfd_mqd::write_sdma(hw, desc.mqd.vram_offset, KFD_SDMA_MQD_BYTES, &kfd.mqd),
                _ => Err(Error::InvalidArgument),
            };
        }

        let fence_address = self.fences.gpu_addr(driver).ok_or(Error::NoDevice)?;
        let mut props = MqdProps {
            mqd_vram: desc.mqd.vram_offset,
            mqd_gpu_addr: desc.mqd.gpu_addr,
            hqd_base_gpu_addr: desc.queue_va,
            queue_size: desc.queue_size as u32,
            rptr_gpu_addr: desc.rptr_va,
            wptr_gpu_addr: desc.wptr_va,
            doorbell_index: Some(desc.doorbell_index),
            fence_address,
            ..MqdProps::default()
        };

        match desc.hw_ip {
            HW_IP_COMPUTE => {
                props.eop_gpu_addr = desc.eop_va;
                props.hqd_pipe_priority = PIPE_PRIO_NORMAL;
                props.hqd_queue_priority = QUEUE_PRIORITY_MINIMUM;
                props.tmz_queue = desc.secure;
                Gfx11::compute_mqd_init(hw, &props)
            }
            HW_IP_GFX => {
                props.shadow_addr = desc.shadow_va;
                props.csa_addr = desc.csa_va;
                props.tmz_queue = desc.secure;
                Gfx11::gfx_mqd_init(hw, &props)
            }
            HW_IP_DMA => {
                props.csa_addr = desc.csa_va;
                sdma6::user_mqd_init(hw, &props)
            }
            _ => Err(Error::InvalidArgument),
        }
    }

    // ---- MES operations (userq_mes_funcs)

    /// mes_userq_map through amdgpu_userq_map_helper: only an unmapped queue is added.
    pub fn map<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, slot: usize) -> Result<()> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        if transition(queue.state, Operation::Map, true).is_none() {
            return Ok(());
        }
        // QUEUE_IS_ACTIVE: a queue the debugger suspended or MES reset stays off MES, and
        // so do the queues of a process CRIU paused or whose mm has been released.
        if queue.desc.kfd.is_some_and(|kfd| kfd.suspended || kfd.reset) {
            return Ok(());
        }
        if self.process(queue.desc.file).is_some_and(|process| process.kfd_mm_released) {
            return Ok(());
        }
        if queue.desc.kfd.is_some() && self.process(queue.desc.file).is_some_and(|process| process.kfd_paused) {
            return Ok(());
        }

        let result = self.add_queue(hw, s, slot);
        self.record(slot, Operation::Map, result.is_ok());
        result
    }

    /// mes_userq_map's ADD_QUEUE frame for a queue, whatever its state.
    fn add_queue<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, slot: usize) -> Result<()> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        let process = *self.process(queue.desc.file).ok_or(Error::NoEntry)?;
        let proc_ctx = process.proc_ctx.ok_or(Error::NoDevice)?;
        let kfd = queue.desc.kfd;
        // add_queue_mes: a KFD queue's in-process priority is its queue priority, its
        // gang runs at the normal level, and it carries the CWSR trap handler.
        let (inprocess_priority, global_priority) = match kfd {
            Some(kfd) => (kfd_inprocess_priority(kfd.mqd.priority), MES_PRIORITY_NORMAL),
            None => (MES_PRIORITY_NORMAL, mes_priority(queue.desc.priority)),
        };
        let input = AddQueue {
            process_id: process.pasid,
            page_table_base_addr: process.pd_addr,
            process_va_start: 0,
            process_va_end: self.max_pfn.saturating_sub(1),
            process_quantum: PROCESS_QUANTUM,
            process_context_addr: proc_ctx.gpu_addr,
            gang_quantum: GANG_QUANTUM,
            gang_context_addr: queue.desc.gang_ctx.gpu_addr,
            inprocess_gang_priority: inprocess_priority,
            gang_global_priority_level: global_priority,
            doorbell_offset: queue.desc.doorbell_index,
            mqd_addr: queue.desc.mqd.gpu_addr,
            wptr_addr: queue.desc.wptr_va,
            wptr_mc_addr: queue.desc.wptr_mc_addr,
            hw_ip: queue.desc.hw_ip,
            queue_size_dw: (queue.desc.queue_size >> 2) as u32,
            is_kfd_process: kfd.is_some(),
            is_aql_queue: kfd.is_some_and(|kfd| kfd.mqd.aql),
            trap_handler_addr: kfd.map_or(0, |kfd| kfd.tba_addr),
            tma_addr: kfd.map_or(0, |kfd| kfd.tma_addr),
            trap_en: kfd.is_some_and(|kfd| kfd.trap_en),
            skip_process_ctx_clear: kfd.is_some() && process.kfd_skip_ctx_clear,
            exclusively_scheduled: kfd.is_some_and(|kfd| kfd.gws),
        };

        mes11::add_hw_queue(hw, s, &input)
    }

    /// mes_userq_unmap through amdgpu_userq_unmap_helper: a mapped or preempted queue
    /// is removed; a failure leaves it hung.
    pub fn unmap<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, slot: usize) -> Result<()> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        if queue.release_pending {
            return Err(Error::Busy);
        }
        if transition(queue.state, Operation::Unmap, true).is_none() {
            return Ok(());
        }

        let result = mes11::remove_hw_queue(hw, s, queue.desc.doorbell_index, queue.desc.gang_ctx.gpu_addr);
        self.record(slot, Operation::Unmap, result.is_ok());
        result
    }

    /// mes_userq_preempt through the preempt helper: SUSPEND of the gang, then a poll
    /// of the suspend fence in a writeback slot for up to 2100 ms.
    pub fn preempt<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, slot: usize) -> Result<()> {
        self.preempt_for(hw, s, slot, PREEMPT_TIMEOUT_US)
    }

    fn preempt_for<H: Hardware + GpuMemory>(
        &mut self, hw: &mut H, s: &mut SubmitState, slot: usize, timeout_us: u32,
    ) -> Result<()> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        if transition(queue.state, Operation::Preempt, true).is_none() {
            return Ok(());
        }

        // The device lock serializes gang suspends. MES owns this slot
        // for its lifetime, so a late firmware write cannot hit a new user.
        self.suspend_seq = self.suspend_seq.wrapping_add(1).max(1);
        let result = suspend_and_wait(hw, s, queue.desc.gang_ctx.gpu_addr, self.suspend_seq, timeout_us);

        self.record(slot, Operation::Preempt, result.is_ok());
        result
    }

    /// mes_userq_restore through the restore helper: RESUME of a preempted gang.
    pub fn restore<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, slot: usize) -> Result<()> {
        self.restore_for(hw, s, slot, PREEMPT_TIMEOUT_US)
    }

    fn restore_for<H: Hardware + GpuMemory>(
        &mut self, hw: &mut H, s: &mut SubmitState, slot: usize, timeout_us: u32,
    ) -> Result<()> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        if transition(queue.state, Operation::Restore, true).is_none() {
            return Ok(());
        }

        let result = mes11::resume_gang(hw, s, queue.desc.gang_ctx.gpu_addr, timeout_us);
        self.record(slot, Operation::Restore, result.is_ok());
        result
    }

    /// mes_userq_reset: a queue already hung was reset before; otherwise MES resets and
    /// removes it and it stays hung so the restore worker never resubmits it.
    pub fn reset<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, slot: usize) -> Result<()> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        if queue.state == QueueState::Hung && !queue.release_pending {
            return Ok(());
        }
        self.reset_on_mes(hw, s, slot)
    }

    // A failed preemption or removal also sets Hung. That is not a reset
    // acknowledgement. Require both the RESET and REMOVE responses.
    fn reset_on_mes<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, slot: usize) -> Result<()> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        mes11::reset_user_queue(hw, s, queue.desc.doorbell_index, queue.desc.gang_ctx.gpu_addr, queue.desc.hw_ip)?;
        self.record(slot, Operation::Reset, true);
        self.confirm_release(slot);

        Ok(())
    }

    // ---- KFD queues (M15)

    /// The slot of a file's KFD queue by its id in this table.
    fn kfd_slot(&self, file: u32, queue_id: u32) -> Result<usize> {
        let slot = self.find(file, queue_id).ok_or(Error::NoEntry)?;
        match self.queues[slot].desc.kfd {
            Some(_) => Ok(slot),
            None => Err(Error::InvalidArgument),
        }
    }

    /// dqm update_queue under MES: the queue comes off MES, change edits its inputs,
    /// the MQD is written again and the queue goes back on (unless its process is
    /// evicted, whose restore maps it).
    pub fn kfd_update<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        file: u32,
        queue_id: u32,
        change: impl FnOnce(&mut QueueDesc) -> Result<()>,
    ) -> Result<()> {
        if self.process(file).is_some_and(|process| process.kfd_mm_released) {
            return Err(Error::NoProcess);
        }
        let slot = self.kfd_slot(file, queue_id)?;
        let was_mapped = self.queues[slot].state == QueueState::Mapped;

        self.unmap(hw, s, slot)?;
        let mut desc = self.queues[slot].desc;
        change(&mut desc)?;
        self.write_mqd(hw, &desc, self.queues[slot].driver)?;
        self.queues[slot].desc = desc;

        let evicted = self.process(file).is_some_and(|process| process.restore_pending || process.kfd_mm_released);
        if was_mapped && !evicted {
            self.map(hw, s, slot)?;
        }
        Ok(())
    }

    /// get_wave_state of a KFD compute queue: only an unmapped queue has its waves
    /// saved in the context save area (upstream refuses an active queue).
    pub fn kfd_wave_state<H: Hardware + GpuMemory>(&self, hw: &mut H, file: u32, queue_id: u32) -> Result<WaveState> {
        let slot = self.kfd_slot(file, queue_id)?;
        let queue = &self.queues[slot];

        if queue.state == QueueState::Mapped || queue.desc.hw_ip != HW_IP_COMPUTE {
            return Err(Error::InvalidArgument);
        }

        kfd_mqd::read_wave_state(hw, queue.desc.mqd.vram_offset)
    }

    /// suspend_single_queue under MES: the queue is marked suspended and removed from
    /// MES (its waves saved to the context save area). Already suspended is success.
    pub fn kfd_suspend<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        file: u32,
        queue_id: u32,
    ) -> Result<()> {
        let slot = self.kfd_slot(file, queue_id)?;
        let mut desc = self.queues[slot].desc;
        let Some(kfd) = desc.kfd.as_mut() else {
            return Err(Error::InvalidArgument);
        };
        if kfd.suspended {
            return Ok(());
        }

        kfd.suspended = true;
        self.queues[slot].desc = desc;
        self.unmap(hw, s, slot)
    }

    /// resume_single_queue under MES: the mark goes and the queue is mapped again,
    /// unless its process is evicted (the restore maps it then).
    pub fn kfd_resume<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        file: u32,
        queue_id: u32,
    ) -> Result<()> {
        let slot = self.kfd_slot(file, queue_id)?;
        let mut desc = self.queues[slot].desc;
        let Some(kfd) = desc.kfd.as_mut() else {
            return Err(Error::InvalidArgument);
        };
        if !kfd.suspended {
            return Ok(());
        }

        kfd.suspended = false;
        self.queues[slot].desc = desc;
        let evicted = self.process(file).is_some_and(|process| process.restore_pending || process.kfd_mm_released);
        if evicted {
            return Ok(());
        }
        self.map(hw, s, slot)
    }

    /// The MES process context of a file (pdd->proc_ctx_gpu_addr), once it has one.
    pub fn proc_ctx_addr(&self, file: u32) -> Option<u64> {
        self.process(file).and_then(|process| process.proc_ctx).map(|page| page.gpu_addr)
    }

    /// Whether ADD_QUEUE keeps the file's process context (a debugged runtime).
    pub fn set_kfd_skip_ctx_clear(&mut self, file: u32, skip: bool) {
        if let Some(process) = self.process_mut(file) {
            process.kfd_skip_ctx_clear = skip;
        }
    }

    /// kfd_process_evict_queues for CRIU (PROCESS_INFO, or RESTORE before any queue is
    /// made): the file's KFD queues come off MES and stay off until kfd_unpause.
    pub fn kfd_pause<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, file: u32) -> Result<()> {
        let process = self.process_mut(file).ok_or(Error::NoEntry)?;
        process.kfd_paused = true;

        let mut result = Ok(());
        for slot in 0..MAX_USER_QUEUES {
            let queue = &self.queues[slot];
            if queue.used && queue.desc.file == file && queue.desc.kfd.is_some() {
                if let Err(error) = self.unmap(hw, s, slot) {
                    result = Err(error);
                }
            }
        }
        result
    }

    /// kfd_process_restore_queues for CRIU (UNPAUSE, RESUME): the mark goes and the
    /// queues go back on MES, unless the process is evicted (its restore maps them) or
    /// the debugger suspended them.
    pub fn kfd_unpause<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, file: u32) -> Result<()> {
        let process = self.process_mut(file).ok_or(Error::NoEntry)?;
        process.kfd_paused = false;
        if process.restore_pending || process.kfd_mm_released {
            return Ok(());
        }

        let mut result = Ok(());
        for slot in 0..MAX_USER_QUEUES {
            let queue = &self.queues[slot];
            if queue.used && queue.desc.file == file && queue.desc.kfd.is_some() {
                if let Err(error) = self.map(hw, s, slot) {
                    result = Err(error);
                }
            }
        }
        result
    }

    /// checkpoint_mqd: the MQD image of a KFD queue that is off MES (EINVAL while it
    /// runs, as for an active queue upstream).
    pub fn kfd_checkpoint_mqd<H: Hardware + GpuMemory>(
        &self,
        hw: &mut H,
        file: u32,
        queue_id: u32,
        out: &mut [u8],
    ) -> Result<()> {
        let slot = self.kfd_slot(file, queue_id)?;
        let queue = &self.queues[slot];
        if queue.state == QueueState::Mapped {
            return Err(Error::InvalidArgument);
        }
        kfd_mqd::read_image(hw, queue.desc.mqd.vram_offset, out)
    }

    /// restore_mqd: a KFD queue made by a CRIU restore takes its checkpointed MQD (it
    /// is not on MES yet: its process is paused until RESUME).
    pub fn kfd_restore_mqd<H: Hardware + GpuMemory>(
        &self,
        hw: &mut H,
        file: u32,
        queue_id: u32,
        image: &[u8],
        ctl_stack_size: u32,
    ) -> Result<()> {
        let slot = self.kfd_slot(file, queue_id)?;
        let desc = &self.queues[slot].desc;
        if self.queues[slot].state == QueueState::Mapped {
            return Err(Error::Busy);
        }
        match desc.hw_ip {
            HW_IP_COMPUTE => kfd_mqd::restore_compute(
                hw,
                desc.mqd.vram_offset,
                desc.mqd.gpu_addr,
                image,
                desc.doorbell_index,
                ctl_stack_size,
            ),
            HW_IP_DMA => kfd_mqd::restore_sdma(hw, desc.mqd.vram_offset, image, desc.doorbell_index),
            _ => Err(Error::InvalidArgument),
        }
    }

    /// kfd_dqm_evict_pasid after a GPU fault: every KFD queue of the file comes off MES
    /// and stays off (no restore is scheduled); the process learns it from its events.
    pub fn kfd_stop_file<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, file: u32) {
        for slot in 0..MAX_USER_QUEUES {
            let queue = &self.queues[slot];
            if queue.used && queue.desc.file == file && queue.desc.kfd.is_some() {
                let _ = self.unmap(hw, s, slot);
            }
        }
    }

    // ---- fences

    /// SIGNAL's fence for the queue's current write pointer. The queue's waited-on
    /// drivers move onto it; a pending fence arms the hang deadline.
    pub fn signal<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        slot: usize,
        wptr: u64,
        now_ms: u64,
        timeouts: &TimeoutConfig,
    ) -> Result<Created> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        let timeout_ms = hang_timeout_ms(timeouts, queue.desc.hw_ip);
        let created = self.fences.create(mem, bridge, queue.driver, wptr, queue.wait_refs)?;
        let entry = &mut self.queues[slot];

        entry.wait_refs = [NO_DRIVER; MAX_WAIT_REFS];
        entry.last_fence = Some(wptr);
        if matches!(created, Created::Pending(_)) && entry.hang_deadline_ms.is_none() {
            entry.hang_deadline_ms = Some(now_ms.saturating_add(timeout_ms));
        }

        Ok(created)
    }

    /// WAIT keeps a reference to another queue's driver for this queue (fence_drv_xa).
    pub fn hold_driver(&mut self, slot: usize, driver: u16) -> Result<()> {
        let queue = self.queues.get(slot).filter(|queue| queue.used).ok_or(Error::InvalidArgument)?;

        if queue.wait_refs.contains(&driver) {
            return Ok(());
        }

        let free = queue.wait_refs.iter().position(|held| *held == NO_DRIVER).ok_or(Error::Busy)?;
        self.fences.get_ref(driver)?;
        self.queues[slot].wait_refs[free] = driver;

        Ok(())
    }

    /// amdgpu_userq_process_fence_irq: the queue on the doorbell processes its fences;
    /// the hang deadline is cleared, or moved on while fences are still pending.
    pub fn process_doorbell<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        doorbell_index: u32,
        now_ms: u64,
        timeouts: &TimeoutConfig,
    ) -> bool {
        let slot = match self.by_doorbell(doorbell_index) {
            Some(slot) => slot,
            None => return false,
        };

        self.process_queue(mem, bridge, slot, now_ms, timeouts)
    }

    /// Processes one queue's fences, as an interrupt or a wait poll would.
    pub fn process_queue<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        slot: usize,
        now_ms: u64,
        timeouts: &TimeoutConfig,
    ) -> bool {
        let (driver, timeout_ms) = match self.queue(slot) {
            Some(queue) => (queue.driver, hang_timeout_ms(timeouts, queue.desc.hw_ip)),
            None => return false,
        };

        match self.fences.process(mem, bridge, driver) {
            super::fence::Processed::Nothing => false,
            super::fence::Processed::Idle => {
                self.queues[slot].retried = false;
                self.queues[slot].hang_deadline_ms = None;
                true
            }
            super::fence::Processed::MorePending => {
                self.queues[slot].retried = false;
                self.queues[slot].hang_deadline_ms = Some(now_ms.saturating_add(timeout_ms));
                true
            }
        }
    }

    /// Processes every queue, for the user-fence interrupt of an unknown doorbell and
    /// for waits without interrupts.
    pub fn process_all<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        now_ms: u64,
        timeouts: &TimeoutConfig,
    ) {
        for slot in 0..MAX_USER_QUEUES {
            if self.queues[slot].used {
                self.process_queue(mem, bridge, slot, now_ms, timeouts);
            }
        }
    }

    /// The earliest hang deadline, so the kernel arms its delayed work for it.
    pub fn next_deadline(&self) -> Option<u64> {
        self.queues.iter().filter(|queue| queue.used).filter_map(|queue| queue.hang_deadline_ms).min()
    }

    /// Poll missed interrupts first. A mapped DRM gang gets one bounded
    /// preemption and a fresh interval to finish before a queue-only reset.
    pub fn check_hangs<H: Hardware + GpuMemory, B: ObjectBridge>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        bridge: &mut B,
        now_ms: u64,
        timeouts: &TimeoutConfig,
        out: &mut [Option<HangOutcome>],
    ) -> usize {
        let mut count = 0;

        for slot in 0..MAX_USER_QUEUES {
            let queue = self.queues[slot];
            if !queue.used || queue.hang_deadline_ms.is_none_or(|deadline| deadline > now_ms) {
                continue;
            }
            self.queues[slot].hang_deadline_ms = None;
            if self.process_queue(hw, bridge, slot, now_ms, timeouts) || !self.fences.has_pending(queue.driver) {
                continue;
            }
            let timeout = hang_timeout_ms(timeouts, queue.desc.hw_ip);
            if queue.state != QueueState::Mapped || !s.mes.sched_ready
                || s.wb.in_use() as usize == crate::submit::wb::MAX_WB
            {
                // A suspended gang or unavailable firmware scratch slot is
                // not evidence of a hang.
                if matches!(queue.state, QueueState::Mapped | QueueState::Unmapped | QueueState::Preempted) {
                    self.queues[slot].hang_deadline_ms = Some(now_ms.saturating_add(timeout));
                }
                continue;
            }

            if !queue.retried && queue.desc.kfd.is_none() {
                let limit = mes11::HEALTH_CHECK_TIMEOUT_US;
                if self.preempt_for(hw, s, slot, limit).is_ok() {
                    // The preemption fence proves suspension only. Process
                    // actual user completions separately, then resume the gang.
                    self.process_queue(hw, bridge, slot, now_ms, timeouts);
                    if self.restore_for(hw, s, slot, limit).is_ok() {
                        self.process_queue(hw, bridge, slot, now_ms, timeouts);
                        if self.fences.has_pending(queue.driver) && self.queues[slot].hang_deadline_ms.is_none() {
                            self.queues[slot].retried = true;
                            self.queues[slot].hang_deadline_ms = Some(now_ms.saturating_add(timeout));
                        }
                        continue;
                    }
                }
            }

            let (file, queue_id, owner_pid) = (queue.desc.file, queue.queue_id, queue.desc.owner_pid);
            let outcome = match self.reset_on_mes(hw, s, slot) {
                Ok(()) => {
                    self.force_completion(hw, bridge, slot);
                    self.stats.queue_resets += 1;
                    HangOutcome::Reset { file, queue_id, owner_pid }
                }
                Err(_) => {
                    self.queues[slot].release_pending = true;
                    self.stats.escalations += 1;
                    HangOutcome::Escalate { file, queue_id, owner_pid }
                }
            };

            if let Some(entry) = out.get_mut(count) {
                *entry = Some(outcome);
                count += 1;
            }
        }

        count
    }

    /// amdgpu_userq_fence_driver_force_completion for a queue's last fence.
    pub fn force_completion<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        slot: usize,
    ) {
        let queue = match self.queue(slot) {
            Some(queue) => *queue,
            None => return,
        };

        if let Some(last) = queue.last_fence {
            let _ = self.fences.force_completion(mem, bridge, queue.driver, last);
        }

        self.queues[slot].hang_deadline_ms = None;
    }

    /// mes_userq_reset_queue: a hung queue MES named by doorbell during a compute pipe
    /// reset (RC04); it is reset, removed and its fences complete.
    pub fn reset_by_doorbell<H: Hardware + GpuMemory, B: ObjectBridge>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        bridge: &mut B,
        doorbell_index: u32,
    ) -> Result<()> {
        let slot = self.by_doorbell(doorbell_index).ok_or(Error::NoEntry)?;

        self.reset(hw, s, slot)?;
        self.force_completion(hw, bridge, slot);
        self.stats.queue_resets += 1;

        Ok(())
    }

    /// The doorbell of a file's KFD queue MES would not take off (left hung by a failed
    /// unmap), for reset_queues_mes.
    pub fn kfd_hung_doorbell(&self, file: u32) -> Option<u32> {
        self.queues
            .iter()
            .find(|queue| {
                queue.used
                    && queue.desc.file == file
                    && queue.state == QueueState::Hung
                    && queue.desc.kfd.is_some_and(|kfd| !kfd.reset)
            })
            .map(|queue| queue.desc.doorbell_index)
    }

    /// Whether a doorbell is a KFD queue's (kfd_reset_queue_mes finds it by doorbell).
    pub fn is_kfd_doorbell(&self, doorbell_index: u32) -> bool {
        self.by_doorbell(doorbell_index).is_some_and(|slot| self.queues[slot].desc.kfd.is_some())
    }

    /// reset_queue_mes for a KFD queue MES named hung: the queue is reset through MES
    /// whatever state a failed unmap left it in, then marked reset (set_queue_as_reset),
    /// so it stays off MES. Returns the queue's file.
    pub fn kfd_reset_by_doorbell<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        doorbell_index: u32,
    ) -> Result<u32> {
        let slot = self.by_doorbell(doorbell_index).ok_or(Error::NoEntry)?;
        let queue = self.queues[slot];
        let mut kfd = queue.desc.kfd.ok_or(Error::InvalidArgument)?;
        if !kfd.reset {
            mes11::reset_user_queue(hw, s, doorbell_index, queue.desc.gang_ctx.gpu_addr, queue.desc.hw_ip)?;
            kfd.reset = true;
            self.queues[slot].desc.kfd = Some(kfd);
            self.set_state(slot, QueueState::Hung, Operation::Reset);
            self.confirm_release(slot);
            self.stats.queue_resets += 1;
        }
        Ok(queue.desc.file)
    }

    /// The bad queue of reset_queues_mes when MES found nothing hung: SUSPEND_ALL took it
    /// off, so it is removed before RESUME_ALL could run it again, and counts as unmapped.
    pub fn kfd_remove_by_doorbell<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        doorbell_index: u32,
    ) -> Result<()> {
        let slot = self.by_doorbell(doorbell_index).ok_or(Error::NoEntry)?;
        let queue = self.queues[slot];
        queue.desc.kfd.ok_or(Error::InvalidArgument)?;
        mes11::remove_hw_queue(hw, s, doorbell_index, queue.desc.gang_ctx.gpu_addr)?;
        self.set_state(slot, QueueState::Unmapped, Operation::Unmap);
        self.confirm_release(slot);
        Ok(())
    }

    /// Sets a queue's state outside the transition table (a reset of a queue a failed
    /// unmap left hung), traced like any other change.
    fn set_state(&mut self, slot: usize, to: QueueState, op: Operation) {
        let queue = &mut self.queues[slot];
        let from = queue.state;
        queue.state = to;
        if to != from {
            let entry = TraceEntry { file: queue.desc.file, queue_id: queue.queue_id, from, to, op: Some(op) };
            self.trace.record(entry);
        }
    }

    // ---- destroy and close

    /// amdgpu_userq_destroy after the caller waited for the last fence: the doorbell
    /// entry goes, the queue is unmapped, its driver dropped and its buffers returned.
    pub fn destroy<H: Hardware + GpuMemory, B: ObjectBridge>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        bridge: &mut B,
        slot: usize,
    ) -> Result<Released> {
        let queue = *self.queue(slot).ok_or(Error::NoEntry)?;
        let reset_needed = self.unmap(hw, s, slot).is_err();

        Ok(self.forget_with(bridge, slot, queue, reset_needed))
    }

    /// Drops a queue's record without MES (create unwinding, or a dead device).
    fn forget<B: ObjectBridge>(&mut self, bridge: &mut B, slot: usize) -> Released {
        let queue = self.queues[slot];
        self.forget_with(bridge, slot, queue, false)
    }

    fn forget_with<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        slot: usize,
        queue: UserQueue,
        reset_needed: bool,
    ) -> Released {
        for driver in queue.wait_refs.iter().copied().filter(|driver| *driver != NO_DRIVER) {
            self.fences.put(bridge, driver);
        }
        self.fences.put(bridge, queue.driver);
        self.queues[slot] = EMPTY_QUEUE;
        self.stats.destroyed += 1;

        if let Some(process) = self.process_mut(queue.desc.file) {
            process.queues = process.queues.saturating_sub(1);
            if reset_needed {
                process.ctx_pinned = true;
            }
        }

        // If MES did not confirm queue removal, retain the MQD and gang context
        // pages so the buddy allocator cannot hand them to a new user BO while
        // MES still holds their GPU addresses.
        let pages = if reset_needed {
            [None, None, None]
        } else {
            [Some(queue.desc.mqd), Some(queue.desc.gang_ctx), None]
        };

        Released {
            pages,
            doorbell_bo: Some(queue.desc.doorbell_bo),
            wptr_bo: Some(queue.desc.wptr_bo),
            reset_needed,
        }
    }

    /// amdgpu_userq_mgr_fini's end: the process record goes once its queues are gone,
    /// with its process context page (and the eviction fence shut down).
    pub fn close_process(&mut self, file: u32) -> Option<Released> {
        if self.slots_of(file).next().is_some() {
            return None;
        }

        let index = self.processes.iter().position(|process| process.used && process.file == file)?;
        let process = self.processes[index];
        self.processes[index] = EMPTY_PROCESS;

        let proc_ctx = if process.ctx_pinned { None } else { process.proc_ctx };
        Some(Released { pages: [proc_ctx, None, None], ..Released::default() })
    }

    // ---- eviction (UQ03)

    /// Unresolved eviction requests must not be left behind by a partial
    /// local recovery (MES can report fewer queues than the process owns).
    pub fn pending_release(&self, doorbell: u32) -> Option<u32> {
        let file = self.queues[self.by_doorbell(doorbell)?].desc.file;
        self.queues.iter()
            .find(|q| q.used && q.desc.file == file && q.release_pending)
            .map(|q| q.desc.doorbell_index)
    }

    /// Hung alone doesn't prove a queue stopped. Only the last confirmed
    /// release may unblock a process whose eviction required recovery.
    fn confirm_release(&mut self, slot: usize) {
        if !self.queues[slot].release_pending {
            return;
        }
        self.queues[slot].release_pending = false;
        let file = self.queues[slot].desc.file;
        if !self.slots_of(file).any(|i| self.queues[i].release_pending) {
            if let Some(process) = self.process_mut(file) {
                if process.kfd_mm_released {
                    process.restore_pending = false;
                    process.eviction.shutdown();
                } else if process.restore_pending {
                    process.restore_pending = process.eviction.signal();
                }
            }
        }
    }

    /// MMU_NOTIFY_RELEASE: the process's address space is being torn down before /dev/kfd
    /// closes. Permanently block restore/map and synchronously unmap every queue of `file`
    /// so no GPU DMA can write into unpinned userptr/SVM pages Linux is about to free.
    /// Returns true if any queue could not be removed from MES and needs recovery.
    pub fn kfd_release_mm<H: Hardware + GpuMemory, B: ObjectBridge>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        bridge: &mut B,
        file: u32,
    ) -> bool {
        let Some(process) = self.process_mut(file) else {
            return false;
        };
        process.kfd_mm_released = true;
        process.restore_pending = false;

        let mut failed = false;
        for slot in 0..MAX_USER_QUEUES {
            if !self.queues[slot].used || self.queues[slot].desc.file != file {
                continue;
            }
            if let Err(error) = self.unmap(hw, s, slot) {
                if self.queues[slot].desc.kfd.is_none() && mes11::health_check(hw, s).is_ok()
                    && self.reset_on_mes(hw, s, slot).is_ok()
                {
                    self.force_completion(hw, bridge, slot);
                    self.stats.queue_resets += 1;
                    continue;
                }
                self.queues[slot].release_pending = true;
                self.last_evict_failure = Some((self.queues[slot].desc.doorbell_index, error));
                failed = true;
            }
        }

        if let Some(process) = self.process_mut(file) {
            if !failed {
                process.eviction.shutdown();
            }
        }
        if !failed {
            self.stats.evictions += 1;
        }
        failed
    }

    /// Try a local reset for a DRM queue MES could not unmap. KFD has
    /// separate firmware gates and must use its own recovery path.
    pub fn evict_process<H: Hardware + GpuMemory, B: ObjectBridge>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        bridge: &mut B,
        file: u32,
        now_ms: u64,
    ) -> bool {
        let Some(process) = self.process(file).filter(|p| p.eviction.is_armed()) else {
            return false;
        };
        if process.restore_pending {
            return true;
        }

        let mut failed = false;
        for slot in 0..MAX_USER_QUEUES {
            if !self.queues[slot].used || self.queues[slot].desc.file != file {
                continue;
            }
            if let Err(error) = self.unmap(hw, s, slot) {
                if self.queues[slot].desc.kfd.is_none() && mes11::health_check(hw, s).is_ok()
                    && self.reset_on_mes(hw, s, slot).is_ok()
                {
                    self.force_completion(hw, bridge, slot);
                    self.stats.queue_resets += 1;
                    continue;
                }
                self.queues[slot].release_pending = true;
                self.last_evict_failure = Some((self.queues[slot].desc.doorbell_index, error));
                failed = true;
            }
        }

        if let Some(process) = self.process_mut(file) {
            // Leave the eviction fence armed until recovery confirms release.
            process.restore_pending = if failed { true } else { process.eviction.signal() };
            process.evicted_ms = now_ms;
        }
        self.stats.evictions += 1;
        failed
    }

    /// The last fence of each queue of a process, for amdgpu_userq_wait_for_signal.
    pub fn last_fences(&self, file: u32, out: &mut [Option<(u16, u64)>]) -> usize {
        let mut count = 0;

        for queue in self.queues.iter().filter(|queue| queue.used && queue.desc.file == file) {
            if let (Some(seqno), Some(entry)) = (queue.last_fence, out.get_mut(count)) {
                *entry = Some((queue.driver, seqno));
                count += 1;
            }
        }

        count
    }

    /// amdgpu_userq_restore_all after the VM was validated: queues whose buffers are all
    /// still mapped are mapped again, the others become INVALID_VA. mapped(va) answers
    /// for the memory manager; wptr_mc gives each queue's write pointer address again.
    pub fn restore_process<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        file: u32,
        pd_addr: u64,
        mapped: &mut dyn FnMut(u64) -> bool,
        wptr_mc: &mut dyn FnMut(BoId) -> Option<u64>,
    ) -> Result<()> {
        let pending = self.process(file).is_some_and(|process| process.restore_pending);
        if !pending {
            return Ok(());
        }

        if let Some(process) = self.process_mut(file) {
            if process.kfd_mm_released {
                process.restore_pending = false;
                return Ok(());
            }
            if process.eviction.is_armed() {
                return Err(Error::Busy);
            }
            process.pd_addr = pd_addr;
            process.eviction.rearm();
        }

        let mut result = Ok(());
        for slot in 0..MAX_USER_QUEUES {
            let queue = self.queues[slot];
            if !queue.used || queue.desc.file != file {
                continue;
            }

            let all_mapped = queue.desc.vas.each().iter().all(|va| *va == 0 || mapped(*va));
            let wptr = wptr_mc(queue.desc.wptr_bo);
            match (all_mapped, wptr) {
                (true, Some(address)) => {
                    // add_queue_mes: a KFD write pointer may sit anywhere in its page, and
                    // MES polls the pointer itself, not the start of its buffer.
                    let in_page = if queue.desc.kfd.is_some() { queue.desc.wptr_va & 0xfff } else { 0 };
                    self.queues[slot].desc.wptr_mc_addr = address + in_page;
                    if let Err(error) = self.map(hw, s, slot) {
                        result = Err(error);
                    }
                }
                _ => {
                    self.record(slot, Operation::InvalidateVa, true);
                    self.stats.invalid_va += 1;
                }
            }
        }

        if let Some(process) = self.process_mut(file) {
            process.restore_pending = false;
            process.eviction.restored();
        }
        self.stats.restores += 1;

        result
    }

    // ---- suspend, resume and reset

    /// MES will forget its mappings on CP restart. Remember only live queues.
    /// Never use pre_reset here: user fences and evicted processes must survive.
    pub fn park_for_cp_restart<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState) -> Result<u128> {
        const { assert!(MAX_USER_QUEUES <= 128) };
        if self
            .queues
            .iter()
            .any(|q| q.used && (q.release_pending || matches!(q.state, QueueState::Preempted | QueueState::Hung)))
        {
            return Err(Error::Busy);
        }
        let mut parked = 0;
        for slot in 0..MAX_USER_QUEUES {
            if self.queues[slot].used && self.queues[slot].state == QueueState::Mapped {
                if let Err(error) = self.unmap(hw, s, slot) {
                    self.queues[slot].release_pending = true;
                    self.restore_after_cp_restart(hw, s, parked)?;
                    return Err(error);
                }
                parked |= 1u128 << slot;
            }
        }
        Ok(parked)
    }

    pub fn restore_after_cp_restart<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        mut parked: u128,
    ) -> Result<()> {
        let mut result = Ok(());
        while parked != 0 {
            let slot = parked.trailing_zeros() as usize;
            parked &= parked - 1;
            let queue = self.queue(slot).ok_or(Error::NoEntry)?;
            if self.process(queue.desc.file).is_some_and(|p| p.restore_pending || p.kfd_mm_released) {
                continue;
            }
            if let Err(error) = self.map(hw, s, slot) {
                self.queues[slot].release_pending = true;
                // A lost firmware reply must not cost another timeout per gang.
                if error == Error::TimedOut {
                    return Err(error);
                }
                result = Err(error);
            }
        }
        result
    }

    /// amdgpu_userq_suspend: every queue is unmapped (preempted in s0ix).
    pub fn suspend<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, s0ix: bool) -> Result<()> {
        for slot in 0..MAX_USER_QUEUES {
            if self.queues[slot].used {
                if s0ix {
                    self.preempt(hw, s, slot)?;
                } else {
                    self.unmap(hw, s, slot)?;
                }
            }
        }

        Ok(())
    }

    /// amdgpu_userq_resume: every queue is mapped (restored in s0ix) again; queues of
    /// a process still evicted wait for its restore.
    pub fn resume<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState, s0ix: bool) -> Result<()> {
        for slot in 0..MAX_USER_QUEUES {
            let queue = self.queues[slot];
            if !queue.used
                || self.process(queue.desc.file).is_some_and(|process| process.restore_pending || process.kfd_mm_released)
            {
                continue;
            }

            if s0ix {
                self.restore(hw, s, slot)?;
            } else {
                self.map(hw, s, slot)?;
            }
        }

        Ok(())
    }

    /// amdgpu_userq_pre_reset: mapped queues are unmapped (best effort) and marked hung,
    /// and every queue's fences complete so no waiter blocks across the reset.
    pub fn pre_reset<H: Hardware + GpuMemory, B: ObjectBridge>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        bridge: &mut B,
    ) {
        for slot in 0..MAX_USER_QUEUES {
            if !self.queues[slot].used {
                continue;
            }

            if self.queues[slot].state == QueueState::Mapped {
                let desc = self.queues[slot].desc;
                let _ = mes11::remove_hw_queue(hw, s, desc.doorbell_index, desc.gang_ctx.gpu_addr);
                self.record(slot, Operation::PreReset, true);
            }

            self.force_completion(hw, bridge, slot);
        }
    }

    /// amdgpu_userq_post_reset: hung queues are mapped again when VRAM survived; a
    /// failed remap leaves the queue hung and is reported.
    pub fn post_reset<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        vram_lost: bool,
    ) -> Result<()> {
        let mut result = Ok(());

        // A completed adapter reset has detached even queues MES could
        // not remove. Leave their remapping to the owner's VM validation.
        for slot in 0..MAX_USER_QUEUES {
            if self.queues[slot].release_pending {
                if !vram_lost && self.process(self.queues[slot].desc.file).is_some_and(|p| p.restore_pending) {
                    self.set_state(slot, QueueState::Unmapped, Operation::Unmap);
                }
                self.confirm_release(slot);
            }
        }
        if vram_lost {
            return result;
        }

        for slot in 0..MAX_USER_QUEUES {
            if !self.queues[slot].used || self.queues[slot].state != QueueState::Hung {
                continue;
            }
            // A KFD queue reset on its own or suspended by the debugger stays off.
            if self.queues[slot].desc.kfd.is_some_and(|kfd| kfd.reset || kfd.suspended) {
                continue;
            }
            // Never remap queues of a process whose mm was released, is evicted for
            // validation, or is CRIU-paused.
            if self
                .process(self.queues[slot].desc.file)
                .is_some_and(|p| p.kfd_mm_released || p.restore_pending || p.kfd_paused)
            {
                continue;
            }

            // userq_funcs->map directly: the queue is hung, which map_helper skips.
            let mapped = self.add_queue(hw, s, slot);
            self.record(slot, Operation::PostResetMap, mapped.is_ok());

            if let Err(error) = mapped {
                result = Err(error);
            }
        }

        result
    }

    /// Remove: every queue and process is forgotten without MES (the hardware is going
    /// away), pending fences fail with ENODEV, and the buffers are listed for memory.
    pub fn teardown<B: ObjectBridge>(&mut self, bridge: &mut B, out: &mut [Released]) -> usize {
        let mut count = 0;

        for slot in 0..MAX_USER_QUEUES {
            if self.queues[slot].used {
                let released = self.forget(bridge, slot);
                if let Some(entry) = out.get_mut(count) {
                    *entry = released;
                    count += 1;
                }
            }
        }

        for index in 0..MAX_USERQ_PROCESSES {
            let process = self.processes[index];
            if process.used {
                self.processes[index] = EMPTY_PROCESS;
                if let Some(entry) = out.get_mut(count) {
                    *entry = Released { pages: [process.proc_ctx, None, None], ..Released::default() };
                    count += 1;
                }
            }
        }

        self.fences.clear(bridge);
        count
    }
}

/// Suspends a gang and polls its suspend fence (mes_userq_preempt).
fn suspend_and_wait<H: Hardware + GpuMemory>(
    hw: &mut H, s: &mut SubmitState, gang: u64, seq: u32, timeout_us: u32,
) -> Result<()> {
    if !s.mes.sched_ready || !s.mes_ring.fence.is_initialized() {
        return Err(Error::NoDevice);
    }
    let fence = s.mes_ring.slots.trail_fence;
    let vram = s.wb.vram_offset(fence);
    write_vram64(hw, vram, 0)?;
    mes11::suspend_gang(hw, s, gang, s.wb.gpu_address(fence), seq, timeout_us)?;

    let mut waited = 0;
    while waited < timeout_us {
        if read_vram64(hw, vram)? == u64::from(seq) {
            return Ok(());
        }
        hw.delay_us(PREEMPT_POLL_US);
        waited += PREEMPT_POLL_US;
    }

    Err(Error::TimedOut)
}
