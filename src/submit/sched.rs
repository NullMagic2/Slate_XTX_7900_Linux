//! Schedules GPU jobs and checks for stalls.
//!
//! Each hardware queue (ring) takes ready jobs in priority order. Clients
//! at the same priority take turns. A fence tells the caller when a job ends.
//!
//! When a job misses its deadline, the watchdog checks for progress before
//! reporting a stall. A graphics job can still be working through a command
//! buffer even when the ring's read pointer hasn't moved.

// Based on the Linux 7.4-rc6 DRM scheduler, amdgpu_job.c and amdgpu_ids.c.

use super::fence::{seq_passed, FenceRef};
use super::ib::{schedule_traced, DispatchTrace, IbAlloc, JobDesc};
use super::ring::RingType;
use super::state::{SubmitState, NUM_RINGS, RING_GFX0, RING_SDMA0, VIDEO_RINGS};
use super::GpuMemory;
use crate::error::{Error, Result};
use crate::ip::Hardware;
use crate::owners::objects::{Fence, ObjectBridge};
use crate::owners::BridgeObject;

/// Default job timeout on every ring class (RC01): 2,000 ms.
pub const DEFAULT_LOCKUP_TIMEOUT_MS: u64 = 2_000;

/// A graphics job that kept desktop work waiting this long makes its program take turns.
pub const SLOW_JOB_MS: u64 = 50;
/// How long such a program then runs one graphics job at a time, desktop work between.
pub const TAKE_TURNS_MS: u64 = 5_000;
/// Last resort: a running job cannot be paused, so past this wait it is cancelled.
/// Until then everything on screen stands still.
pub const DESKTOP_WAIT_MS: u64 = 1_000;

/// Sample twice via the timer, never by sleeping with the device lock held.
const CONFIRM_MS: u64 = 20;
/// A live graphics IB may advance while its outer ring pointer stays fixed.
const GFX_IB_CONFIRM_MS: u64 = 100;

/// Per-class job timeouts in milliseconds; None means infinite (negative lockup_timeout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeoutConfig {
    pub gfx_ms: Option<u64>,
    pub compute_ms: Option<u64>,
    pub sdma_ms: Option<u64>,
    pub video_ms: Option<u64>,
}

impl TimeoutConfig {
    pub const DEFAULT: TimeoutConfig = TimeoutConfig {
        gfx_ms: Some(DEFAULT_LOCKUP_TIMEOUT_MS),
        compute_ms: Some(DEFAULT_LOCKUP_TIMEOUT_MS),
        sdma_ms: Some(DEFAULT_LOCKUP_TIMEOUT_MS),
        video_ms: Some(DEFAULT_LOCKUP_TIMEOUT_MS),
    };

    /// Timeout for one ring type; control rings (KIQ/MES) use their own poll bounds.
    pub const fn for_ring_type(&self, ring_type: RingType) -> Option<u64> {
        match ring_type {
            RingType::Gfx => self.gfx_ms,
            RingType::Compute => self.compute_ms,
            RingType::Sdma => self.sdma_ms,
            RingType::VcnEnc | RingType::VcnJpeg => self.video_ms,
            RingType::Kiq | RingType::Mes => None,
        }
    }
}

impl Default for TimeoutConfig {
    fn default() -> TimeoutConfig {
        TimeoutConfig::DEFAULT
    }
}

/// Snapshot of a timed-out in-flight job returned by Scheduler::find_timed_out (RC01).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedOutJob {
    pub slot: usize,
    pub ring: u32,
    pub hw_seq: u32,
    pub entity: usize,
    pub fence: FenceRef,
    pub deadline_ms: u64,
    pub is_kernel: bool,
}

/// Entities per device: one kernel entity per ring, the background entity, the rest for
/// contexts.
pub const MAX_ENTITIES: usize = 96;
const _: () = assert!(MAX_ENTITIES <= u128::BITS as usize);
pub const KERNEL_ENTITIES: usize = NUM_RINGS as usize;

/// The low-priority kernel entity on SDMA0 that runs the reserve's restore copies
/// (M06 RS08), so they queue behind every user and kernel job; contexts follow it.
pub const BACKGROUND_ENTITY: usize = KERNEL_ENTITIES;
pub const FIRST_CONTEXT_ENTITY: usize = BACKGROUND_ENTITY + 1;
/// Jobs queued or running per device, and per entity (amdgpu_sched_jobs).
pub const MAX_JOBS: usize = 256;
pub const ENTITY_JOBS: usize = 32;
/// Dependencies one job may wait on.
pub const MAX_DEPS: usize = 16;
/// num_hw_submission of every scheduled ring.
pub const HW_SUBMISSION: usize = 8;

/// DRM_SCHED_PRIORITY_*, highest first in run order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Kernel = 0,
    High = 1,
    #[default]
    Normal = 2,
    Low = 3,
}

const PRIORITIES: [Priority; 4] = [Priority::Kernel, Priority::High, Priority::Normal, Priority::Low];

/// Something a job waits on before it may run.
#[derive(Debug)]
pub enum Dependency {
    /// A job of another entity on this device: until it is on the same ring, or finishes.
    Job(FenceRef),
    /// A job of this device, until it starts on its ring (the scheduled fence that gang
    /// leaders and SCHEDULED_DEPENDENCIES wait for).
    Scheduled(FenceRef),
    /// Any other dma_fence (a syncobj or another driver's), held by reference, with the
    /// callback that requeues the scheduler when it signals.
    Foreign { fence: BridgeObject, watch: Option<BridgeObject> },
    /// An implicit dma_resv input: met once its producer is on the same ring, or signalled.
    Reservation { fence: BridgeObject, watch: Option<BridgeObject> },
    /// A syncobj fence from one of this device's own scheduler timelines, resolved to a
    /// same-ring `Job` dependency or elided (same entity) during `plan_submit`.
    OwnSync { fence_context: u64, seqno: u64 },
}

impl Dependency {
    pub(super) fn dma_handle(&self) -> Option<u64> {
        match self {
            Self::Foreign { fence, .. } | Self::Reservation { fence, .. } => Some(fence.handle()),
            _ => None,
        }
    }
}

/// The VM a job runs in: its identity, page directory and page-table generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmBinding {
    pub vm_id: u64,
    pub pd_address: u64,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug)]
struct WatchdogSample {
    ring_dw: Option<u32>,
    ib_remaining: Option<u32>,
    flush_done: bool,
}

#[derive(Debug, Default)]
struct Job {
    in_use: bool,
    entity: u16,
    seq: u64,
    desc: JobDesc,
    vm: Option<VmBinding>,
    deps: [Option<Dependency>; MAX_DEPS],
    /// Job-table slot indices (`u16::MAX` = none) of same-ring producers still running
    /// when this job was emitted; cleared on retirement to avoid ABA.
    pipelined_slots: [u16; HW_SUBMISSION],
    /// The ring and hardware fence once the job runs.
    hw: Option<(u32, u32)>,
    /// Only valid while hw is present. Replaced on successful replay.
    dispatch: DispatchTrace,
    /// The job's dma_fence, signalled when it finishes or fails.
    fence: Option<Fence>,
    /// An opaque cookie the submitter uses to release memory pins on completion.
    cookie: u64,
    /// Command storage held until initial submission or replay publishes a fence.
    pool_ib: Option<IbAlloc>,
    /// Set when the job's VMID took a GPU page fault; its fence fails with it.
    fault: Option<Error>,
    /// Monotonic millisecond deadline once the job is in flight; None means infinite.
    deadline_ms: Option<u64>,
    /// Per-dispatch high water marks. No sample survives replay or a new head.
    watchdog: Option<WatchdogSample>,
    /// When desktop work started waiting behind this job at the head of the ring.
    held_desktop_ms: Option<u64>,
    /// True if this job triggered a hang or fault recovery (RC12).
    guilty: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Entity {
    in_use: bool,
    priority: Priority,
    /// Rings the entity may run on; it binds to one at its first job.
    rings: u32,
    ring: Option<u32>,
    /// The next sequence handed out, and the last one finished.
    next_seq: u64,
    completed: u64,
    queue: [u16; ENTITY_JOBS],
    head: usize,
    len: usize,
    error: Option<Error>,
    fence_context: u64,
    /// Destroyed while jobs still ran; the slot frees when the last one retires.
    closing: bool,
    /// Draws the desktop, so other programs' graphics jobs must not hold it up.
    desktop: bool,
    /// Until then a program that held up the desktop runs one graphics job at a time.
    turns_until_ms: u64,
}

/// One VMID of the GFXHUB (struct amdgpu_vmid).
#[derive(Clone, Copy, Debug, Default)]
struct Vmid {
    owner: u64,
    pd_address: u64,
    generation: u64,
    /// Dispatch order for idle slot replacement.
    stamp: u64,
    /// The last job's hardware fence that used the id.
    last_use: Option<(u32, u32)>,
}

/// VMIDs 1-7 belong to graphics jobs; 8-15 go to KFD and user queues.
const FIRST_VMID: usize = 1;
const LAST_VMID: usize = 7;

/// What a job left behind when it finished: its cookie and whether it failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Finished {
    pub fence: FenceRef,
    pub cookie: u64,
    pub error: Option<Error>,
}

/// Per-device scheduler state.
pub struct Scheduler {
    entities: [Entity; MAX_ENTITIES],
    /// One bit per nonempty software queue, including paused and blocked work.
    queued_entities: u128,
    jobs: [Job; MAX_JOBS],
    unused_ibs: bool,
    inflight: [[Option<u16>; HW_SUBMISSION]; NUM_RINGS as usize],
    round_robin: [[usize; PRIORITIES.len()]; NUM_RINGS as usize],
    /// Rings that passed their tests, as run last saw them; push binds entities to these.
    ready_rings: u32,
    /// Rings temporarily stopped for per-queue or full reset.
    paused_rings: u32,
    /// A failed queue reset may leave DMA active or writeback unreliable.
    /// Do not reuse these credits or buffer references until teardown.
    quarantined: u32,
    /// Per-class job timeout settings (RC01).
    pub timeouts: TimeoutConfig,
    vmids: [Vmid; LAST_VMID + 1],
    vmid_clock: u64,
}

impl core::fmt::Debug for Scheduler {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Scheduler")
            .field("entities", &self.entities_in_use())
            .field("jobs", &self.jobs_in_use())
            .finish()
    }
}

/// Free table entries, named so resets never materialise the whole scheduler.
const EMPTY_ENTITY: Entity = Entity {
    in_use: false,
    priority: Priority::Normal,
    rings: 0,
    ring: None,
    next_seq: 1,
    completed: 0,
    queue: [0; ENTITY_JOBS],
    head: 0,
    len: 0,
    error: None,
    fence_context: 0,
    closing: false,
    desktop: false,
    turns_until_ms: 0,
};

const EMPTY_VMIDS: [Vmid; LAST_VMID + 1] =
    [Vmid { owner: 0, pd_address: 0, generation: 0, stamp: 0, last_use: None }; LAST_VMID + 1];

const EMPTY_JOB: Job = Job {
    in_use: false,
    entity: 0,
    seq: 0,
    desc: JobDesc {
        ibs: [crate::submit::ring::IbRef { gpu_address: 0, length_dw: 0, flags: 0 }; super::ib::MAX_IBS],
        num_ibs: 0,
        vmid: 0,
        vm_flush: None,
        fence_context: 0,
        explicit_sync: false,
        user_fence: None,
        preamble_status: 0,
    },
    vm: None,
    deps: [const { None }; MAX_DEPS],
    pipelined_slots: [u16::MAX; HW_SUBMISSION],
    hw: None,
    dispatch: DispatchTrace::EMPTY,
    fence: None,
    cookie: 0,
    pool_ib: None,
    fault: None,
    deadline_ms: None,
    watchdog: None,
    held_desktop_ms: None,
    guilty: false,
};

/// What finish needs of a job once its slot is free.
struct JobDone {
    entity: u16,
    seq: u64,
    cookie: u64,
    fence: Option<Fence>,
}

/// A timeline id is the entity index plus one; zero names no timeline.
fn timeline(entity: usize) -> u32 {
    entity as u32 + 1
}

impl Scheduler {
    pub const EMPTY: Scheduler = Scheduler {
        entities: [EMPTY_ENTITY; MAX_ENTITIES],
        queued_entities: 0,
        jobs: [const { EMPTY_JOB }; MAX_JOBS],
        unused_ibs: false,
        inflight: [[None; HW_SUBMISSION]; NUM_RINGS as usize],
        round_robin: [[0; PRIORITIES.len()]; NUM_RINGS as usize],
        ready_rings: 0,
        paused_rings: 0,
        quarantined: 0,
        timeouts: TimeoutConfig::DEFAULT,
        vmids: EMPTY_VMIDS,
        vmid_clock: 0,
    };

    /// Empties every table in place, entry by entry (no scheduler-sized temporary).
    pub fn clear(&mut self) {
        for entity in self.entities.iter_mut() {
            *entity = EMPTY_ENTITY;
        }
        for job in self.jobs.iter_mut() {
            *job = EMPTY_JOB;
        }
        self.queued_entities = 0;
        self.inflight = [[None; HW_SUBMISSION]; NUM_RINGS as usize];
        self.round_robin = [[0; PRIORITIES.len()]; NUM_RINGS as usize];
        self.unused_ibs = false;
        self.ready_rings = 0;
        self.paused_rings = 0;
        self.quarantined = 0;
        self.timeouts = TimeoutConfig::DEFAULT;
        self.invalidate_vmids();
    }

    /// VM hub registers do not survive power loss, even for unchanged page tables.
    pub(crate) fn invalidate_vmids(&mut self) {
        self.vmids = EMPTY_VMIDS;
        self.vmid_clock = 0;
    }

    /// Kernel entities: one per ring at kernel priority, for moves and page tables.
    pub fn init<B: ObjectBridge>(&mut self, bridge: &mut B) {
        for ring in 0..KERNEL_ENTITIES {
            self.entities[ring] = Entity {
                in_use: true,
                priority: Priority::Kernel,
                rings: 1 << ring,
                ring: Some(ring as u32),
                fence_context: bridge.alloc_fence_context(),
                ..EMPTY_ENTITY
            };
        }

        self.entities[BACKGROUND_ENTITY] = Entity {
            in_use: true,
            priority: Priority::Low,
            rings: 1 << RING_SDMA0,
            ring: Some(RING_SDMA0),
            fence_context: bridge.alloc_fence_context(),
            ..EMPTY_ENTITY
        };
    }

    /// The kernel entity of a ring.
    pub fn kernel_entity(ring: u32) -> usize {
        ring as usize
    }

    /// drm_sched_entity_init: an entity that may run on any ring in rings.
    pub fn create_entity<B: ObjectBridge>(&mut self, bridge: &mut B, priority: Priority, rings: u32) -> Result<usize> {
        let index = (FIRST_CONTEXT_ENTITY..MAX_ENTITIES)
            .find(|index| !self.entities[*index].in_use)
            .ok_or(Error::OutOfMemory)?;
        // Sequences continue across reuse of a slot so old fences of it stay signalled.
        let next_seq = self.entities[index].next_seq;
        self.entities[index] = Entity {
            in_use: true,
            priority,
            rings,
            next_seq,
            completed: next_seq - 1,
            fence_context: bridge.alloc_fence_context(),
            ..EMPTY_ENTITY
        };
        Ok(index)
    }

    /// drm_sched_entity_set_priority (the context override ioctl).
    pub fn set_priority(&mut self, entity: usize, priority: Priority) {
        if let Some(entity) = self.entities.get_mut(entity) {
            entity.priority = priority;
        }
    }

    /// The display owner (DRM master or CAP_SYS_NICE) submitted here: its work goes first.
    /// It keeps the mark after a VT switch takes master away.
    pub fn mark_desktop(&mut self, entity: usize) {
        if let Some(entity) = self.entities.get_mut(entity) {
            entity.desktop = true;
            if matches!(entity.priority, Priority::Normal | Priority::Low) {
                entity.priority = Priority::High;
            }
        }
    }

    pub fn is_desktop(&self, entity: usize) -> bool {
        self.entities.get(entity).is_some_and(|entity| entity.in_use && entity.desktop)
    }

    /// Whether desktop work sits behind the head of the graphics ring, either on the
    /// ring already or queued because the ring has no room.
    fn desktop_waits(&self, s: &SubmitState, head: &TimedOutJob) -> bool {
        if head.ring != RING_GFX0 || head.is_kernel || self.is_desktop(head.entity) {
            return false;
        }
        let ring = &self.inflight[RING_GFX0 as usize];
        let observed = s.observed_seq(RING_GFX0);
        if ring.iter().flatten().any(|&slot| {
            let job = &self.jobs[slot as usize];
            self.is_desktop(job.entity as usize) && job.hw.is_some_and(|(_, seq)| !seq_passed(observed, seq))
        }) {
            return true;
        }
        ring.iter().all(Option::is_some)
            && self
                .entities
                .iter()
                .any(|entity| entity.in_use && entity.desktop && entity.len != 0 && entity.ring == Some(RING_GFX0))
    }

    /// Bounds the program holding the graphics ring once the desktop waits for it. The
    /// first limit stands: later submissions never move it back.
    fn limit_gfx_holder(&mut self, s: &SubmitState, now_ms: u64) {
        let Some(head) = self.oldest_inflight(s, RING_GFX0).filter(|head| self.desktop_waits(s, head)) else { return };
        let job = &mut self.jobs[head.slot];
        if job.held_desktop_ms.is_none() {
            job.held_desktop_ms = Some(now_ms);
            job.deadline_ms = job.deadline_ms.map(|old| old.min(now_ms.saturating_add(DESKTOP_WAIT_MS)));
        }
    }

    /// A finished or cancelled job that kept the desktop waiting costs its program the
    /// right to line up several at once.
    fn note_holder(&mut self, slot: usize, now_ms: u64) {
        let job = &self.jobs[slot];
        if job.held_desktop_ms.is_some_and(|since| now_ms.saturating_sub(since) >= SLOW_JOB_MS) {
            self.entities[job.entity as usize].turns_until_ms = now_ms.saturating_add(TAKE_TURNS_MS);
        }
    }

    /// drm_sched_entity_error.
    pub fn entity_error(&self, entity: usize) -> Option<Error> {
        self.entities.get(entity).and_then(|entity| entity.error)
    }

    /// The fence of an entity's sequence, as WAIT_CS names it.
    pub fn fence_ref(entity: usize, seq: u64) -> FenceRef {
        FenceRef::new(timeline(entity), seq)
    }

    /// Resolves a dma_fence context back to its live scheduler entity on this device.
    pub fn entity_by_fence_context(&self, fence_context: u64) -> Option<usize> {
        self.entities.iter().position(|entity| entity.in_use && entity.fence_context == fence_context)
    }

    /// The next sequence an entity will hand out (entity->sequence).
    pub fn next_seq(&self, entity: usize) -> u64 {
        self.entities[entity].next_seq
    }

    /// amdgpu_ctx_get_fence(entity, ~0): the newest job fence an entity handed out.
    pub fn last_fence(&self, entity: usize) -> Option<FenceRef> {
        let state = self.entities.get(entity).filter(|state| state.in_use)?;
        let last = state.next_seq.checked_sub(1).filter(|seq| *seq > state.completed)?;
        Some(FenceRef::new(timeline(entity), last))
    }

    /// The ring an entity runs on, binding it now when it has not run yet: VCN entities
    /// get their instance at creation upstream (drm_sched_pick_best without balancing).
    pub fn bind_entity(&mut self, entity: usize) -> Option<u32> {
        let ready = self.ready_rings;
        self.entities.get(entity).filter(|state| state.in_use)?;
        self.bind_ring(entity, ready)
    }

    /// drm_sched_entity_modify_sched: the entity may only use rings; a binding outside
    /// them is dropped so the next job picks again (the caller waited for its jobs).
    pub fn restrict_entity(&mut self, entity: usize, rings: u32) {
        if let Some(state) = self.entities.get_mut(entity).filter(|state| state.in_use) {
            state.rings = rings;
            if state.ring.is_some_and(|ring| rings & (1 << ring) == 0) {
                state.ring = None;
            }
        }
    }

    /// Whether a ring passed its tests when the scheduler last ran.
    pub fn ring_ready(&self, ring: u32) -> bool {
        ring < NUM_RINGS && self.ready_rings & (1 << ring) != 0
    }

    /// True once the job of fence finished: it was handed out and no job holds it.
    pub fn is_signaled(&self, fence: &FenceRef) -> bool {
        let entity = match (fence.ring() as usize).checked_sub(1).and_then(|index| self.entities.get(index)) {
            Some(entity) => entity,
            None => return true,
        };
        if fence.seqno() >= entity.next_seq {
            return false;
        }
        // A canceled queued job may finish before an older job still on hardware.
        // Only the exact last completion can bypass the job-table lookup.
        fence.seqno() == entity.completed || self.find_job(fence).is_none()
    }

    /// True once the job of fence started on its ring or finished.
    pub fn is_scheduled(&self, fence: &FenceRef) -> bool {
        match self.find_job(fence) {
            Some(slot) => self.jobs[slot].hw.is_some(),
            None => self.is_signaled(fence),
        }
    }

    fn find_job(&self, fence: &FenceRef) -> Option<usize> {
        self.jobs
            .iter()
            .position(|job| job.in_use && timeline(job.entity as usize) == fence.ring() && job.seq == fence.seqno())
    }

    /// The entity a fence's timeline belongs to.
    pub fn fence_entity(fence: &FenceRef) -> Option<usize> {
        (fence.ring() as usize).checked_sub(1).filter(|entity| *entity < MAX_ENTITIES)
    }

    /// True when seq was handed out by the entity (WAIT_CS rejects later ones).
    pub fn seq_issued(&self, entity: usize, seq: u64) -> bool {
        self.entities.get(entity).is_some_and(|entity| seq < entity.next_seq)
    }

    /// A free job slot; a slot still holding the pool IB of a job that never ran waits
    /// until run_at hands that IB back to the pool.
    fn free_job_slot(&self) -> Option<usize> {
        self.jobs.iter().position(|job| !job.in_use && job.pool_ib.is_none())
    }

    /// Returns the pool IBs of jobs that finished without running (cancelled entities).
    fn release_unrun_ibs(&mut self, s: &mut SubmitState) {
        if !core::mem::take(&mut self.unused_ibs) {
            return;
        }
        for job in self.jobs.iter_mut().filter(|job| !job.in_use) {
            if let Some(ib) = job.pool_ib.take() {
                s.ib_pool.release(&ib);
            }
        }
    }

    /// A job's IBs were copied into the kernel pool (JPEG parse_cs): the pool reclaims the
    /// piece after the job's ring fence, or at once when the job never runs.
    pub fn attach_pool_ib(&mut self, fence: &FenceRef, ib: IbAlloc) -> Result<()> {
        let slot = self.find_job(fence).ok_or(Error::InvalidArgument)?;
        self.jobs[slot].pool_ib = Some(ib);
        Ok(())
    }

    /// drm_sched_job_init and drm_sched_entity_push_job: queues a job with its
    /// dependencies; returns its fence. Busy when the entity or the table is full.
    #[inline(never)]
    pub fn push<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        entity: usize,
        desc: &JobDesc,
        vm: Option<VmBinding>,
        deps: &mut [Option<Dependency>],
        cookie: u64,
    ) -> Result<FenceRef> {
        let state = self.entities.get(entity).filter(|entity| entity.in_use).ok_or(Error::InvalidArgument)?;

        if let Some(error) = state.error {
            return Err(error);
        }
        if self.quarantined != 0 && state.ring.map_or(state.rings, |ring| 1 << ring) & !self.quarantined == 0 {
            return Err(Error::Io);
        }
        if state.len == ENTITY_JOBS {
            return Err(Error::Busy);
        }
        if deps.iter().flatten().count() > MAX_DEPS {
            return Err(Error::InvalidArgument);
        }

        let slot = self.free_job_slot().ok_or(Error::Busy)?;
        let seq = state.next_seq;
        let fence = Fence::create(bridge, state.fence_context, seq)?;

        // Filled field by field in the table, so no job-sized value is built on the stack.
        let job = &mut self.jobs[slot];
        job.in_use = true;
        job.entity = entity as u16;
        job.seq = seq;
        job.desc = *desc;
        job.desc.fence_context = state.fence_context;
        job.vm = vm;
        job.hw = None;
        job.pipelined_slots = [u16::MAX; HW_SUBMISSION];
        job.fence = Some(fence);
        job.cookie = cookie;
        job.pool_ib = None;
        job.fault = None;
        job.deadline_ms = None;
        job.watchdog = None;
        job.held_desktop_ms = None;
        job.guilty = false;
        for (target, dep) in job.deps.iter_mut().zip(deps.iter_mut().filter(|dep| dep.is_some())) {
            *target = dep.take();
        }

        let ready = self.ready_rings;
        let _ = self.bind_ring(entity, ready);
        self.queued_entities |= 1 << entity;
        let entity = &mut self.entities[entity];
        entity.queue[(entity.head + entity.len) % ENTITY_JOBS] = slot as u16;
        entity.len += 1;
        entity.next_seq += 1;

        Ok(FenceRef::new(timeline(self.jobs[slot].entity as usize), seq))
    }

    /// A kernel job whose IB came from the direct pool: the IB is tied to the ring fence
    /// when the job runs, so the pool reclaims it after completion.
    pub fn push_kernel<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        ring: u32,
        desc: &JobDesc,
        ib: IbAlloc,
    ) -> Result<FenceRef> {
        self.push_kernel_on(bridge, Scheduler::kernel_entity(ring), desc, ib)
    }

    /// push_kernel on the low-priority background entity (SDMA0).
    pub fn push_background<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        desc: &JobDesc,
        ib: IbAlloc,
    ) -> Result<FenceRef> {
        self.push_kernel_on(bridge, BACKGROUND_ENTITY, desc, ib)
    }

    fn push_kernel_on<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        entity: usize,
        desc: &JobDesc,
        ib: IbAlloc,
    ) -> Result<FenceRef> {
        let fence = self.push(bridge, entity, desc, None, &mut [], 0)?;
        if let Some(slot) = self.find_job(&fence) {
            self.jobs[slot].pool_ib = Some(ib);
        }
        Ok(fence)
    }

    /// Resolve an exact software fence, including after re-emission. A queued
    /// job, a finished fence or a reused credit slot has no matching dispatch.
    pub fn dispatch_trace(&self, fence: &FenceRef) -> Option<DispatchTrace> {
        let job = &self.jobs[self.find_job(fence)?];
        job.hw.map(|_| job.dispatch)
    }

    /// The bridge handle of a queued or running job's dma_fence, for syncobjs.
    pub fn dma_fence(&self, fence: &FenceRef) -> Option<u64> {
        self.find_job(fence).and_then(|slot| self.jobs[slot].fence.as_ref().map(|fence| fence.handle()))
    }

    /// drm_sched_entity_is_ready plus the dependency walk of drm_sched_job_dependency.
    fn job_ready<B: ObjectBridge>(&self, bridge: &mut B, slot: usize, ring: u32) -> bool {
        let job = &self.jobs[slot];

        job.deps.iter().flatten().all(|dep| match dep {
            Dependency::Job(fence) => {
                self.find_job(fence).is_some_and(|producer| self.pipelines(producer, ring)) || self.is_signaled(fence)
            }
            Dependency::Scheduled(fence) => self.is_scheduled(fence),
            Dependency::Foreign { fence, .. } => bridge.fence_signaled(fence.handle()),
            Dependency::Reservation { fence, .. } => {
                let producer = self.inflight[ring as usize].iter().flatten().find(|slot| {
                    self.jobs[**slot as usize].fence.as_ref().is_some_and(|f| f.handle() == fence.handle())
                });
                producer.is_some_and(|slot| self.pipelines(*slot as usize, ring))
                    || bridge.fence_signaled(fence.handle())
            }
            Dependency::OwnSync { .. } => true,
        })
    }

    /// drm_sched_entity_add_dependency_cb: a dependency on a job of the same ring is met
    /// once that job is on the ring, because the ring runs in order (and ib::schedule
    /// emits the pipeline sync for a consumer with dependencies). Failed jobs and the
    /// kernel's own jobs (page-table updates, DRM_SCHED_FENCE_DONT_PIPELINE) are waited for.
    fn pipelines(&self, producer: usize, ring: u32) -> bool {
        let producer = &self.jobs[producer];
        producer.vm.is_some() && producer.fault.is_none() && producer.hw.is_some_and(|(on, _)| on == ring)
    }

    /// Records the job-table slot of every unfinished same-ring producer this job depends
    /// on so queue-reset recovery cancels any consumer whose producer was discarded.
    fn pipelined_slots(&self, slot: usize, ring: u32) -> [u16; HW_SUBMISSION] {
        let mut inputs = [u16::MAX; HW_SUBMISSION];
        let mut count = 0usize;
        for &entry in self.inflight[ring as usize].iter().flatten() {
            let producer = entry as usize;
            if !self.pipelines(producer, ring) {
                continue;
            }
            let job = &self.jobs[producer];
            let point = Self::fence_ref(job.entity as usize, job.seq);
            let handle = job.fence.as_ref().map(Fence::handle);
            let matched = self.jobs[slot].deps.iter().flatten().any(|dep| match dep {
                Dependency::Job(fence) => *fence == point,
                Dependency::Reservation { fence, .. } => handle == Some(fence.handle()),
                _ => false,
            });
            if matched && count < HW_SUBMISSION {
                inputs[count] = entry;
                count += 1;
            }
        }
        inputs
    }

    /// drm_sched_pick_best: an unbound entity takes the allowed ring with the least work,
    /// running and queued, at its first push, so it joins the round robin at once.
    fn bind_ring(&mut self, entity: usize, ready: u32) -> Option<u32> {
        if let Some(ring) = self.entities[entity].ring {
            return Some(ring);
        }

        let rings = self.entities[entity].rings & ready;
        let load = |ring: u32| -> usize {
            let queued: usize = self
                .entities
                .iter()
                .filter(|other| other.in_use && other.ring == Some(ring))
                .map(|other| other.len)
                .sum();
            self.inflight[ring as usize].iter().flatten().count() + queued
        };
        let best = (0..NUM_RINGS).filter(|ring| rings & (1 << ring) != 0).min_by_key(|ring| load(*ring))?;

        self.entities[entity].ring = Some(best);
        Some(best)
    }

    /// A file slot, root page and TLB sequence can all repeat on reopen.
    /// Drop the cached owner but keep the fence protecting outstanding work.
    pub(super) fn forget_vm(&mut self, vm_id: u64) {
        for id in self.vmids.iter_mut().skip(FIRST_VMID) {
            if id.owner == vm_id {
                id.owner = 0;
            }
        }
    }

    /// Only commands on the same ring are ordered behind its pending VM flush.
    /// Keep a busy VMID on one ring so that its last fence covers every user.
    /// A different ring (possibly on another VM hub) must program its own root.
    fn choose_vmid(&self, s: &SubmitState, vm: &VmBinding, ring: u32) -> Option<(u32, bool)> {
        // Prefer a matching binding, then an unowned slot, then the oldest
        // idle binding. Reusing the first idle slot evicts the compositor
        // every time an application and the compositor alternate on GFX.
        let mut idle = None;
        let mut oldest = u64::MAX;
        for (index, id) in self.vmids.iter().enumerate().skip(FIRST_VMID) {
            if let Some((previous, seq)) = id.last_use {
                if previous == ring && id.owner == vm.vm_id && id.pd_address == vm.pd_address {
                    return Some((index as u32, id.generation != vm.generation));
                }
                if self.quarantined(previous) || !seq_passed(s.observed_seq(previous), seq) {
                    continue;
                }
            }
            let stamp = if id.owner == 0 { 0 } else { id.stamp };
            if idle.is_none() || stamp < oldest {
                oldest = stamp;
                idle = Some((index as u32, true));
            }
        }
        idle
    }

    /// Publish the binding only once its flush and fence have reached the ring.
    fn record_vmid(&mut self, slot: usize, vmid: u32, ring: u32, seq: u32) {
        if let Some(vm) = self.jobs[slot].vm {
            self.jobs[slot].desc.vmid = vmid;
            self.vmid_clock = self.vmid_clock.wrapping_add(1);
            self.vmids[vmid as usize] = Vmid {
                stamp: self.vmid_clock,
                owner: vm.vm_id,
                pd_address: vm.pd_address,
                generation: vm.generation,
                last_use: Some((ring, seq)),
            };
        }
    }

    /// drm_sched_main for every ring: runs ready jobs, highest priority first and round
    /// robin within a priority, while the ring has hardware credits. Returns jobs run.
    /// Deadlines start from the bridge's clock, so a job a CS ioctl starts is not already
    /// past its lockup timeout when the watchdog looks.
    pub fn run<B: ObjectBridge>(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        bridge: &mut B,
    ) -> Result<u32> {
        let now_ms = bridge.monotonic_ms();
        self.run_at(hw, s, bridge, now_ms)
    }

    /// Runs ready jobs, stamping each started job's deadline from now_ms and timeouts.
    pub fn run_at<B: ObjectBridge>(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        bridge: &mut B,
        now_ms: u64,
    ) -> Result<u32> {
        let mut started = 0;
        self.release_unrun_ibs(s);
        self.ready_rings = s.ready & !self.quarantined & ((1 << NUM_RINGS) - 1);

        loop {
            // Only visit rings with queued work. Recompute after a dispatch so a
            // newly bound entity no longer nominates its other eligible rings.
            let mut pending = 0;
            let mut queued = self.queued_entities;
            while queued != 0 {
                let entity = &self.entities[queued.trailing_zeros() as usize];
                queued &= queued - 1;
                pending |= entity.ring.map_or(entity.rings, |ring| 1 << ring);
            }
            pending &= self.ready_rings & !self.paused_rings;
            let mut progressed = false;
            while pending != 0 {
                let ring = pending.trailing_zeros();
                pending &= pending - 1;
                if self.inflight[ring as usize].iter().all(|slot| slot.is_some()) {
                    continue;
                }

                if let Some((entity, binding)) = self.select(bridge, s, ring, now_ms) {
                    // begin_use: a gated video instance is ungated by the device first.
                    if s.is_power_gated(ring) {
                        s.wants_ungate |= 1 << ring;
                        continue;
                    }
                    self.run_one(hw, s, ring, entity, binding, now_ms)?;
                    // end_use: the device stamps the ring for its idle work.
                    s.video_used |= (1 << ring) & VIDEO_RINGS;
                    started += 1;
                    progressed = true;
                }
            }

            if !progressed {
                self.limit_gfx_holder(s, now_ms);
                return Ok(started);
            }
        }
    }

    fn select<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        s: &SubmitState,
        ring: u32,
        now_ms: u64,
    ) -> Option<(usize, (u32, bool))> {
        for (level, priority) in PRIORITIES.iter().enumerate() {
            let start = self.round_robin[ring as usize][level];

            // Start at the round-robin cursor and wrap through the set bits.
            let mut candidates = self.queued_entities.rotate_right(start as u32);
            while candidates != 0 {
                let index = (start + candidates.trailing_zeros() as usize) % u128::BITS as usize;
                candidates &= candidates - 1;
                let entity = &self.entities[index];

                if entity.priority != *priority || entity.rings & (1 << ring) == 0 {
                    continue;
                }
                if entity.ring.is_some_and(|bound| bound != ring) {
                    continue;
                }
                // Its next job waits for this one, which lets desktop work in between.
                if ring == RING_GFX0 && entity.turns_until_ms > now_ms && self.has_running(index) {
                    continue;
                }
                if entity.ring.is_none() && self.bind_ring(index, self.ready_rings) != Some(ring) {
                    continue;
                }

                let entity = &self.entities[index];
                let slot = entity.queue[entity.head] as usize;
                if self.job_ready(bridge, slot, ring) {
                    // VMID pressure is temporary. Leave this job queued and try
                    // another entity instead of popping it and returning EBUSY.
                    let binding = match self.jobs[slot].vm {
                        Some(vm) => match self.choose_vmid(s, &vm, ring) {
                            Some(binding) => binding,
                            None => continue,
                        },
                        None => (0, false),
                    };
                    self.round_robin[ring as usize][level] = index + 1;
                    return Some((index, binding));
                }
            }
        }

        None
    }

    /// Pop one job for dispatch or cancellation.
    fn dequeue(&mut self, entity: usize) -> usize {
        let state = &mut self.entities[entity];
        let slot = state.queue[state.head] as usize;
        state.head = (state.head + 1) % ENTITY_JOBS;
        state.len -= 1;
        if state.len == 0 {
            self.queued_entities &= !(1 << entity);
        }
        slot
    }

    /// amdgpu_job_run: VMID, the job's IBs and fence on the ring.
    fn run_one(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        ring_id: u32,
        entity: usize,
        (vmid, flush): (u32, bool),
        now_ms: u64,
    ) -> Result<()> {
        // Keep the job reachable for retry or cancellation on ring errors.
        let slot = self.entities[entity].queue[self.entities[entity].head] as usize;

        // Cross-ring (SDMA, compute, video) and foreign fences completed before
        // run_one still require a pipeline/cache acquire on this ring, and any
        // still-running producer on this ring needs a hardware pipeline wait.
        let pipelined_slots = self.pipelined_slots(slot, ring_id);
        self.jobs[slot].desc.explicit_sync |=
            pipelined_slots.iter().any(|&s| s != u16::MAX) || self.jobs[slot].deps.iter().any(Option::is_some);
        let mut desc = self.jobs[slot].desc;

        if let Some(vm) = self.jobs[slot].vm {
            desc.vmid = vmid;
            desc.vm_flush = if flush { Some(vm.pd_address) } else { None };
        }

        let ring = s.ring_mut(ring_id).ok_or(Error::InvalidArgument)?;
        let ring_type = ring.funcs.ring_type;
        let (seq, dispatch) = schedule_traced(hw, ring, &desc)?;
        self.dequeue(entity);
        if let Some(ib) = self.jobs[slot].pool_ib.take() {
            s.ib_pool.retire(&ib, ring_id, seq);
        }

        self.record_vmid(slot, desc.vmid, ring_id, seq);

        let place = self.inflight[ring_id as usize].iter_mut().find(|place| place.is_none()).ok_or(Error::Busy)?;
        *place = Some(slot as u16);
        self.jobs[slot].dispatch = dispatch;
        self.jobs[slot].pipelined_slots = pipelined_slots;
        self.jobs[slot].hw = Some((ring_id, seq));
        self.jobs[slot].deadline_ms = self.timeouts.for_ring_type(ring_type).map(|ms| now_ms.saturating_add(ms));
        self.jobs[slot].guilty = false;
        // Dependencies are no longer needed once the job is on the ring.
        self.jobs[slot].deps = [const { None }; MAX_DEPS];
        Ok(())
    }

    /// Reclaims already-completed hardware credits on any full ring directly from
    /// coherent writeback so a new kernel CS can dispatch without waiting on the IRQ thread.
    pub fn reclaim_full_rings<B: ObjectBridge>(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        bridge: &mut B,
    ) -> u32 {
        let mut now_ms = None;
        let mut retired = 0;

        for ring in 0..NUM_RINGS as usize {
            if self.quarantined(ring as u32) || !self.inflight[ring].iter().all(|slot| slot.is_some()) {
                continue;
            }
            if let Some(hw_ring) = s.ring_mut(ring as u32).filter(|r| r.fence.is_initialized()) {
                let seq = hw_ring.fence.sync_seq();
                let _ = hw_ring.fence.signaled(hw, seq);
            }
            let now = *now_ms.get_or_insert_with(|| bridge.monotonic_ms());
            retired += self.retire_ring_at(s, bridge, ring, now, &mut |_| {});
        }

        retired
    }

    /// Retires jobs whose hardware fences passed (drm_sched_job_done): the entity's
    /// completed sequence moves and the job's dma_fence signals. Calls done for each.
    pub fn retire<B: ObjectBridge>(&mut self, s: &SubmitState, bridge: &mut B, done: &mut dyn FnMut(Finished)) -> u32 {
        let now_ms = bridge.monotonic_ms();
        self.retire_at(s, bridge, now_ms, done)
    }

    pub fn retire_at<B: ObjectBridge>(
        &mut self,
        s: &SubmitState,
        bridge: &mut B,
        now_ms: u64,
        done: &mut dyn FnMut(Finished),
    ) -> u32 {
        let mut retired = 0;

        for ring in 0..NUM_RINGS as usize {
            if self.quarantined(ring as u32) {
                continue;
            }
            retired += self.retire_ring_at(s, bridge, ring, now_ms, done);
        }

        retired
    }

    fn retire_ring_at<B: ObjectBridge>(
        &mut self,
        s: &SubmitState,
        bridge: &mut B,
        ring: usize,
        now_ms: u64,
        done: &mut dyn FnMut(Finished),
    ) -> u32 {
        let mut retired = 0;
        for place in 0..HW_SUBMISSION {
            let slot = match self.inflight[ring][place] {
                Some(slot) => slot as usize,
                None => continue,
            };
            let (ring_id, seq) = match self.jobs[slot].hw {
                Some(hw) => hw,
                None => continue,
            };

            if !seq_passed(s.observed_seq(ring_id), seq) {
                continue;
            }

            self.inflight[ring][place] = None;
            let retired_slot = slot as u16;
            for &other in self.inflight[ring].iter().flatten() {
                for dep_slot in self.jobs[other as usize].pipelined_slots.iter_mut() {
                    if *dep_slot == retired_slot {
                        *dep_slot = u16::MAX;
                    }
                }
            }
            let fault = self.jobs[slot].fault.take();
            self.note_holder(slot, now_ms);
            self.finish(bridge, slot, fault, done);
            retired += 1;
        }
        // A queued successor may have spent its entire timeout behind
        // the old head. A retiring fence proves progress on this ring only.
        if retired != 0 {
            for &slot in self.inflight[ring].iter().flatten() {
                let job = &mut self.jobs[slot as usize];
                if job.guilty || job.fault.is_some() {
                    continue;
                }
                let timeout = s.ring(ring as u32).and_then(|r| self.timeouts.for_ring_type(r.funcs.ring_type));
                if let (Some(old), Some(ms)) = (job.deadline_ms, timeout) {
                    job.deadline_ms = Some(old.max(now_ms.saturating_add(ms)));
                    job.watchdog = None;
                }
            }
            if ring == RING_GFX0 as usize {
                self.limit_gfx_holder(s, now_ms);
            }
        }
        retired
    }

    fn finish<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        slot: usize,
        error: Option<Error>,
        done: &mut dyn FnMut(Finished),
    ) {
        let index = self.jobs[slot].entity as usize;
        self.finish_one(bridge, slot, error, done);
        if self.entities[index].closing && !self.has_running(index) {
            self.cancel_queued(bridge, index, done);
            self.release_entity(index);
        }
    }

    fn has_running(&self, entity: usize) -> bool {
        self.jobs.iter().any(|job| job.in_use && job.entity as usize == entity && job.hw.is_some())
    }

    fn cancel_queued<B: ObjectBridge>(&mut self, bridge: &mut B, entity: usize, done: &mut dyn FnMut(Finished)) {
        while self.entities[entity].len > 0 {
            let slot = self.dequeue(entity);
            self.finish_one(bridge, slot, Some(Error::Canceled), done);
        }
    }

    fn finish_one<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        slot: usize,
        error: Option<Error>,
        done: &mut dyn FnMut(Finished),
    ) {
        // Only the small parts move out; the slot is emptied in place (drops its deps).
        let job_entity = self.jobs[slot].entity;
        let job_seq = self.jobs[slot].seq;
        let job_cookie = self.jobs[slot].cookie;
        let job_fence = self.jobs[slot].fence.take();
        for dep in self.jobs[slot].deps.iter_mut() {
            *dep = None;
        }
        self.jobs[slot].in_use = false;
        // A pool IB left here never ran; run_at returns it to the pool.
        self.unused_ibs |= self.jobs[slot].pool_ib.is_some();
        self.jobs[slot].fault = None;
        self.jobs[slot].hw = None;
        self.jobs[slot].vm = None;
        self.jobs[slot].deadline_ms = None;
        self.jobs[slot].guilty = false;
        let job = JobDone { entity: job_entity, seq: job_seq, cookie: job_cookie, fence: job_fence };
        let entity = &mut self.entities[job.entity as usize];

        if job.seq > entity.completed {
            entity.completed = job.seq;
        }

        if let Some(fence) = job.fence {
            match error {
                Some(error) => fence.fail(bridge, error),
                None => fence.signal(bridge),
            }
        }

        done(Finished { fence: FenceRef::new(timeline(job.entity as usize), job.seq), cookie: job.cookie, error });
    }

    /// A GPU page fault on vmid: every job running with that VMID will fail with EFAULT
    /// when it retires, and the VM id that owned the VMID is returned for the fault report.
    /// The device is not reset (noretry: the access reads the default page).
    pub fn mark_vm_fault(&mut self, vmid: u32) -> Option<u64> {
        let owner = self.vmids.get(vmid as usize).map(|id| id.owner).filter(|&owner| owner != 0);

        for job in self.jobs.iter_mut() {
            if job.in_use && job.hw.is_some() && job.desc.vmid == vmid && vmid != 0 {
                job.fault = Some(Error::Fault);
            }
        }

        owner
    }

    fn release_entity(&mut self, entity: usize) {
        let next_seq = self.entities[entity].next_seq;
        self.entities[entity] = Entity { next_seq, ..EMPTY_ENTITY };
    }

    /// drm_sched_entity_kill: queued jobs fail with ECANCELED and the entity is closed;
    /// running jobs finish normally and are retired later.
    pub fn kill_entity<B: ObjectBridge>(&mut self, bridge: &mut B, entity: usize, done: &mut dyn FnMut(Finished)) {
        if !(FIRST_CONTEXT_ENTITY..MAX_ENTITIES).contains(&entity) {
            return;
        }

        // A reservation keeps only the newest fence on each timeline. Signalling
        // that cancellation before an older hardware job retires lets the VM
        // or its buffers be reused while the GPU is still reading them.
        self.entities[entity].error = Some(Error::Canceled);
        self.queued_entities &= !(1 << entity);
        if self.has_running(entity) {
            self.entities[entity].closing = true;
        } else {
            self.cancel_queued(bridge, entity, done);
        }
    }

    /// drm_sched_entity_destroy: frees the slot now, or when its last running job
    /// retires. Returns true when it was freed at once.
    pub fn destroy_entity(&mut self, entity: usize) -> bool {
        if !(KERNEL_ENTITIES..MAX_ENTITIES).contains(&entity) || !self.entities[entity].in_use {
            return false;
        }

        let running = self.jobs.iter().any(|job| job.in_use && job.entity as usize == entity);
        if running {
            self.entities[entity].closing = true;
            return false;
        }

        self.release_entity(entity);
        true
    }

    /// Device removal or a failed reset: every queued and running job fails with error,
    /// its dependencies (and their wakeup callbacks) are dropped and the rings forget it.
    pub fn shutdown<B: ObjectBridge>(&mut self, bridge: &mut B, error: Error, done: &mut dyn FnMut(Finished)) {
        self.queued_entities = 0;
        self.inflight = [[None; HW_SUBMISSION]; NUM_RINGS as usize];

        for entity in 0..MAX_ENTITIES {
            let state = &mut self.entities[entity];
            state.head = 0;
            state.len = 0;
            if entity >= KERNEL_ENTITIES && state.in_use {
                state.error = Some(error);
            }
        }

        for slot in 0..MAX_JOBS {
            if self.jobs[slot].in_use {
                self.finish(bridge, slot, Some(error), done);
            }
        }

        self.invalidate_vmids();
    }

    /// True when the entity can take count more jobs and the job table has room, so a
    /// submit of several jobs goes in whole or not at all.
    pub fn can_accept(&self, entity: usize, count: usize) -> bool {
        let state = match self.entities.get(entity) {
            Some(state) if state.in_use => state,
            _ => return false,
        };
        count <= ENTITY_JOBS - state.len
            && self.jobs.iter().filter(|job| !job.in_use && job.pool_ib.is_none()).take(count).count() == count
    }

    /// Jobs not yet finished, queued or running.
    pub fn pending_jobs(&self) -> usize {
        self.jobs_in_use()
    }

    /// Jobs queued on an entity and not yet running.
    pub fn queued(&self, entity: usize) -> usize {
        self.entities.get(entity).map(|entity| entity.len).unwrap_or(0)
    }

    pub fn entities_in_use(&self) -> usize {
        self.entities.iter().filter(|entity| entity.in_use).count()
    }

    pub fn jobs_in_use(&self) -> usize {
        self.jobs.iter().filter(|job| job.in_use).count()
    }

    /// The ring an entity is bound to, once it ran a job.
    pub fn entity_ring(&self, entity: usize) -> Option<u32> {
        self.entities.get(entity).and_then(|entity| entity.ring)
    }

    /// No reset reached hardware. Keep the original fences live and avoid
    /// rearming an expired watchdog every millisecond during a firmware outage.
    pub(crate) fn defer_watchdog(&mut self, ring: u32, now_ms: u64) {
        let Some(inflight) = self.inflight.get(ring as usize) else { return };
        for &slot in inflight.iter().flatten() {
            if let Some(deadline) = &mut self.jobs[slot as usize].deadline_ms {
                *deadline = (*deadline).max(now_ms.saturating_add(DEFAULT_LOCKUP_TIMEOUT_MS));
            }
        }
    }

    /// Rebind CP page directories on first use. Preserve last_use, including
    /// outstanding SDMA dependencies, and all non-CP hardware bindings.
    pub(crate) fn invalidate_cp_vmids(&mut self) {
        for id in self.vmids.iter_mut().skip(FIRST_VMID) {
            if id.last_use.is_some_and(|(ring, _)| ring < super::state::RING_KIQ) {
                id.owner = 0;
            }
        }
    }

    /// A queue that could not be returned to service.
    pub fn quarantined(&self, ring: u32) -> bool {
        ring < NUM_RINGS && self.quarantined & (1 << ring) != 0
    }

    /// Stop one queue without signaling fences for commands that might still
    /// be executing. Other queues must keep their own watchdog and credits.
    pub(crate) fn quarantine(&mut self, s: &mut SubmitState, ring: u32) {
        if ring >= NUM_RINGS {
            return;
        }
        self.quarantined |= 1 << ring;
        self.ready_rings &= !(1 << ring);
        self.pause_ring(ring);
        s.set_ready(ring, false);
        s.set_resetting(ring, true);
        if let Some(queue) = s.ring_mut(ring) {
            queue.ready = false;
        }
    }

    fn entity_quarantined(&self, entity: usize) -> bool {
        let state = &self.entities[entity];
        if !state.in_use {
            return false;
        }
        let eligible = state.ring.map_or(state.rings, |r| 1u32 << r);
        (eligible & !self.quarantined) == 0
    }

    fn dep_on_quarantined(&self, dep: &Dependency) -> bool {
        match dep {
            Dependency::Job(f) | Dependency::Scheduled(f) => {
                !self.is_signaled(f)
                    && Self::fence_entity(f).is_some_and(|producer| {
                        self.entity_quarantined(producer)
                            || self.jobs.iter().any(|j| {
                                j.in_use
                                    && j.entity as usize == producer
                                    && j.seq <= f.seqno()
                                    && j.hw.is_some_and(|(r, _)| self.quarantined(r))
                            })
                    })
            }
            Dependency::Foreign { fence, .. } | Dependency::Reservation { fence, .. } => {
                let handle = fence.handle();
                self.jobs.iter().any(|j| {
                    j.in_use
                        && j.fence.as_ref().is_some_and(|jf| jf.handle() == handle)
                        && (self.entity_quarantined(j.entity as usize)
                            || j.hw.is_some_and(|(r, _)| self.quarantined(r)))
                })
            }
            Dependency::OwnSync { .. } => false,
        }
    }

    /// Fails queued unrun jobs on idle entities (no in-flight hardware jobs on
    /// their timeline) that are bound exclusively to quarantined rings or blocked
    /// behind an unsignaled dependency on a quarantined ring. Entities with an
    /// older hardware job still in flight keep their timeline untouched so their
    /// reservation sequence never advances past live DMA.
    pub fn fail_quarantined_queued<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        done: &mut dyn FnMut(Finished),
    ) {
        if self.quarantined == 0 {
            return;
        }
        loop {
            let mut progressed = false;
            for entity in 0..MAX_ENTITIES {
                if !self.entities[entity].in_use || self.entities[entity].len == 0 || self.has_running(entity) {
                    continue;
                }
                let ring_dead = self.entity_quarantined(entity);
                let dep_dead = !ring_dead && {
                    let state = &self.entities[entity];
                    (0..state.len).any(|offset| {
                        let slot = state.queue[(state.head + offset) % ENTITY_JOBS] as usize;
                        self.jobs[slot].deps.iter().flatten().any(|dep| self.dep_on_quarantined(dep))
                    })
                };
                if ring_dead || dep_dead {
                    if ring_dead && entity >= KERNEL_ENTITIES {
                        self.entities[entity].error = Some(Error::Io);
                    }
                    while self.entities[entity].len > 0 {
                        let slot = self.dequeue(entity);
                        self.finish_one(bridge, slot, Some(Error::Io), done);
                    }
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    pub fn pause_ring(&mut self, ring: u32) {
        if ring < NUM_RINGS {
            self.paused_rings |= 1 << ring;
        }
    }

    pub fn resume_ring(&mut self, ring: u32) {
        if ring < NUM_RINGS {
            self.paused_rings &= !(1 << ring);
        }
    }

    pub fn is_ring_paused(&self, ring: u32) -> bool {
        ring < NUM_RINGS && self.paused_rings & (1 << ring) != 0
    }

    pub fn pause_all(&mut self) {
        self.paused_rings = (1u32 << NUM_RINGS) - 1;
    }

    pub fn resume_all(&mut self) {
        self.paused_rings = 0;
    }

    /// Earliest monotonic millisecond deadline among all in-flight jobs (RC01).
    pub fn next_deadline(&self) -> Option<u64> {
        let mut earliest: Option<u64> = None;

        for ring in 0..NUM_RINGS as usize {
            if self.quarantined(ring as u32) {
                continue;
            }
            for slot in self.inflight[ring].iter().flatten() {
                if let Some(deadline) = self.jobs[*slot as usize].deadline_ms {
                    earliest = Some(earliest.map_or(deadline, |cur| cur.min(deadline)));
                }
            }
        }

        earliest
    }

    /// Finds the oldest in-flight job whose deadline passed at now_ms and whose
    /// hardware fence has NOT already signalled (RC01 timer-race edge case).
    pub fn find_timed_out(&self, s: &SubmitState, now_ms: u64) -> Option<TimedOutJob> {
        let mut best: Option<TimedOutJob> = None;

        for ring in 0..NUM_RINGS as usize {
            if self.quarantined(ring as u32) {
                continue;
            }
            for slot in self.inflight[ring].iter().flatten() {
                let slot = *slot as usize;
                let job = &self.jobs[slot];
                let (ring_id, seq) = match job.hw {
                    Some(hw) => hw,
                    None => continue,
                };
                let deadline = match job.deadline_ms {
                    Some(deadline) if now_ms >= deadline => deadline,
                    _ => continue,
                };
                if seq_passed(s.observed_seq(ring_id), seq) {
                    continue;
                }

                let entity = job.entity as usize;
                let candidate = TimedOutJob {
                    slot,
                    ring: ring_id,
                    hw_seq: seq,
                    entity,
                    fence: FenceRef::new(timeline(entity), job.seq),
                    deadline_ms: deadline,
                    is_kernel: entity < FIRST_CONTEXT_ENTITY,
                };

                // Deadlines have millisecond resolution. A newer job can
                // occupy a lower credit slot after the previous head retired.
                if best.is_none_or(|cur| {
                    deadline < cur.deadline_ms
                        || (deadline == cur.deadline_ms && ring_id == cur.ring && seq_passed(cur.hw_seq, seq))
                }) {
                    best = Some(candidate);
                }
            }
        }

        best
    }

    /// Skip the expensive diagnostic buffer walk on the first timer sample.
    pub fn watchdog_sampled(&self, slot: usize) -> bool {
        self.jobs.get(slot).is_some_and(|job| job.in_use && job.watchdog.is_some())
    }

    /// Only an overdue, unfaulted, single-buffer GFX head is eligible for
    /// indexed reads. A nested buffer or prefetched successor is ambiguous.
    pub fn watch_gfx_ib(&self, s: &SubmitState, due: &TimedOutJob) -> bool {
        let Some(head) = self.jobs.get(due.slot) else { return false };
        due.ring == RING_GFX0
            && !due.is_kernel
            && !s.is_power_gated(due.ring)
            && head.desc.num_ibs == 1
            && !head.guilty
            && head.fault.is_none()
            && head.hw == Some((due.ring, due.hw_seq))
            && self.oldest_inflight(s, due.ring).is_some_and(|j| j.slot == due.slot)
    }

    /// Called after polling completed fences. A command buffer may still
    /// execute while the ring pointer stays on the INDIRECT_BUFFER packet.
    pub fn watchdog_timeout(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &SubmitState,
        now_ms: u64,
        gfx_ib: Option<(u64, u32)>,
    ) -> Option<TimedOutJob> {
        let due = self.find_timed_out(s, now_ms)?;
        let remaining = gfx_ib.and_then(|(base, size)| {
            if !self.watch_gfx_ib(s, &due) {
                return None;
            }
            let ib = self.jobs[due.slot].desc.ibs[0];
            // Mesa sign-extends the 48-bit GPU VA. The CP reports 48 bits.
            let address = ib.gpu_address & 0xffff_ffff_ffff;
            (address != 0 && base == address && size > 0 && size <= ib.length_dw).then_some(size)
        });
        let ring = s.ring(due.ring)?;
        // Progress earns more time only while nothing on screen waits for it.
        let desktop_waits = self.desktop_waits(s, &due);
        let head = &mut self.jobs[due.slot];
        let offset = |dw: u32| dw.wrapping_sub(head.dispatch.start_dw) & ring.buf_mask;
        let cursor = if s.is_power_gated(due.ring) {
            None
        } else {
            (ring.funcs.get_rptr)(ring, hw)
                .ok()
                .filter(|&raw| raw != u64::MAX && raw != u64::from(u32::MAX))
                .map(|raw| offset(raw as u32))
                .filter(|&dw| dw <= offset(head.dispatch.end_dw))
        };

        let flush_done = head.dispatch.flush_fence.is_some_and(|seq| seq_passed(s.observed_seq(due.ring), seq));
        let mut sample = WatchdogSample { ring_dw: cursor, ib_remaining: remaining, flush_done };
        let delay = if let Some(old) = head.watchdog {
            let advanced = old.ring_dw.zip(cursor).is_some_and(|(a, b)| b > a)
                || old.ib_remaining.zip(remaining).is_some_and(|(a, b)| b < a)
                || (!old.flush_done && flush_done);
            if head.guilty || head.fault.is_some() || !advanced || desktop_waits {
                return Some(due);
            }
            // Backtracking on one counter while another advances must never
            // renew the deadline later for the same work.
            sample.ring_dw = old.ring_dw.max(cursor);
            sample.ib_remaining = match (old.ib_remaining, remaining) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (previous, current) => previous.or(current),
            };
            self.timeouts.for_ring_type(ring.funcs.ring_type).unwrap_or(CONFIRM_MS)
        } else if remaining.is_some() {
            GFX_IB_CONFIRM_MS
        } else {
            CONFIRM_MS
        };
        head.watchdog = Some(sample);
        let deadline = now_ms.saturating_add(delay);
        // Keep the second credit behind the hardware head during confirmation.
        for &slot in self.inflight[due.ring as usize].iter().flatten() {
            let job = &mut self.jobs[slot as usize];
            if let Some(old) = job.deadline_ms {
                job.deadline_ms = Some(old.max(deadline));
            }
        }
        None
    }

    /// drm_sched_fault: trigger the timeout check for the job currently on this ring.
    /// If its fence signals before the worker runs, its successor keeps its own timeout.
    pub fn fault_ring(&mut self, s: &SubmitState, ring: u32, vmid: u32) {
        if let Some(job) = self.oldest_inflight(s, ring) {
            let head = &mut self.jobs[job.slot];
            // Late CP interrupts must not expire another VM's work. An
            // unmatched stall still has its normal watchdog deadline.
            if head.desc.vmid == vmid && !head.guilty {
                head.guilty = true;
                head.deadline_ms = Some(0);
            }
        }
    }

    /// True when any GFX or kernel compute ring still has unfinished in-flight work.
    pub fn has_inflight_gfx(&self, s: &SubmitState) -> bool {
        let first_compute = crate::submit::state::RING_COMPUTE0;
        let last_compute = first_compute + crate::submit::state::NUM_COMPUTE_RINGS as u32;
        if self.oldest_inflight(s, RING_GFX0).is_some() {
            return true;
        }
        (first_compute..last_compute).any(|ring| self.oldest_inflight(s, ring).is_some())
    }

    /// Returns the oldest unfinished in-flight job on one ring, for CP fault recovery.
    pub fn oldest_inflight(&self, s: &SubmitState, ring_id: u32) -> Option<TimedOutJob> {
        if ring_id >= NUM_RINGS {
            return None;
        }

        let observed = s.observed_seq(ring_id);
        let mut oldest: Option<TimedOutJob> = None;
        for slot in self.inflight[ring_id as usize].iter().flatten() {
            let slot = *slot as usize;
            let job = &self.jobs[slot];
            let (ring, seq) = match job.hw {
                Some(hw) => hw,
                None => continue,
            };
            if seq_passed(observed, seq) || oldest.is_some_and(|prior| seq_passed(seq, prior.hw_seq)) {
                continue;
            }
            let entity = job.entity as usize;
            oldest = Some(TimedOutJob {
                slot,
                ring,
                hw_seq: seq,
                entity,
                fence: FenceRef::new(timeline(entity), job.seq),
                deadline_ms: job.deadline_ms.unwrap_or(0),
                is_kernel: entity < FIRST_CONTEXT_ENTITY,
            });
        }

        oldest
    }

    /// Marks a user entity guilty with Error::TimedOut and fails its queued jobs (RC12).
    /// Kernel entities are never marked guilty.
    pub fn mark_entity_guilty<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        entity: usize,
        done: &mut dyn FnMut(Finished),
    ) {
        if !(FIRST_CONTEXT_ENTITY..MAX_ENTITIES).contains(&entity) || !self.entities[entity].in_use {
            return;
        }

        self.cancel_queued(bridge, entity, done);
        self.entities[entity].error = Some(Error::TimedOut);
    }

    /// Only fault_ring marks a live job guilty before recovery. Recheck the
    /// head after polling fences so a late IRQ cannot reset its successor.
    pub fn gfx_cp_fault(&self, s: &SubmitState, slot: usize) -> bool {
        self.oldest_inflight(s, RING_GFX0).is_some_and(|head| {
            let job = &self.jobs[head.slot];
            head.slot == slot
                && !head.is_kernel
                && job.guilty
                && job.fault.is_none()
                && (FIRST_VMID..=LAST_VMID).contains(&(job.desc.vmid as usize))
        })
    }

    /// Check before reset retires the jobs and consumes their fault records.
    pub(crate) fn clean_gfx_timeout(&self, slot: usize, entity: usize, seq: u32) -> bool {
        self.jobs.get(slot).is_some_and(|job| {
            job.in_use && !job.guilty && job.entity as usize == entity && job.hw == Some((RING_GFX0, seq))
        }) && self.entity_error(entity).is_none()
            && !self.jobs.iter().any(|job| job.in_use && job.entity as usize == entity && job.fault.is_some())
    }

    /// Only the timeout latch may be lifted. Never resurrect a closing entity.
    pub(crate) fn reopen_gfx_entity(&mut self, entity: usize) -> bool {
        let Some(state) = self.entities.get_mut(entity) else { return false };
        if !state.in_use || state.closing || state.ring != Some(RING_GFX0) || state.error != Some(Error::TimedOut) {
            return false;
        }
        state.error = None;
        true
    }

    /// Fault recorded by the interrupt handler for this particular job.
    pub fn job_fault(&self, slot: usize) -> Option<Error> {
        self.jobs.get(slot).filter(|job| job.in_use)?.fault
    }

    /// The VMID a running job holds (0 for kernel jobs), which a gfx queue reset names.
    pub fn job_vmid(&self, slot: usize) -> u32 {
        self.jobs.get(slot).filter(|job| job.in_use).map(|job| job.desc.vmid).unwrap_or(0)
    }

    /// Page directory requested by an in-flight user job.
    pub fn job_pd_address(&self, slot: usize) -> Option<u64> {
        self.jobs.get(slot).filter(|job| job.in_use)?.vm.map(|vm| vm.pd_address)
    }

    /// Page-table generation selected for the in-flight job.
    pub fn job_vm_generation(&self, slot: usize) -> Option<u64> {
        self.jobs.get(slot).filter(|job| job.in_use)?.vm.map(|vm| vm.generation)
    }

    /// Inspect the submitted descriptors before recovery discards them.
    pub fn job_ibs(&self, slot: usize) -> &[super::ring::IbRef] {
        match self.jobs.get(slot).filter(|job| job.in_use) {
            Some(job) => &job.desc.ibs[..job.desc.num_ibs],
            None => &[],
        }
    }

    /// After a per-queue reset of ring_id (RC03-RC05): fails the guilty job (and any
    /// other job of the guilty user entity) with TimedOut, then re-emits innocent
    /// in-flight jobs onto the freshly reset ring. Returns the number re-emitted.
    #[allow(clippy::too_many_arguments)]
    pub fn recover_ring_after_queue_reset<B: ObjectBridge>(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        bridge: &mut B,
        ring_id: u32,
        guilty_slot: Option<usize>,
        now_ms: u64,
        done: &mut dyn FnMut(Finished),
    ) -> Result<u32> {
        if ring_id >= NUM_RINGS {
            return Err(Error::InvalidArgument);
        }

        // The reset discarded these hardware packets. A replay with a VM
        // flush would otherwise wait forever on their last RELEASE_MEM.
        // Software job fences still follow the failure/replay paths below.
        let ring = s.ring_mut(ring_id).ok_or(Error::InvalidArgument)?;
        ring.fence.realign_writeback(hw)?;
        // MES discarded the hardware context even when the same client runs next.
        ring.current_ctx = 0;
        // A discarded job may never have programmed its page directory.
        // Replay restores its own bindings. Other rings are still live.
        for id in self.vmids.iter_mut().skip(FIRST_VMID) {
            if id.last_use.is_some_and(|(ring, _)| ring == ring_id) {
                id.owner = 0;
            }
        }
        let last_emitted = ring.fence.sync_seq();

        let guilty_entity = guilty_slot
            .filter(|&slot| slot < MAX_JOBS && self.jobs[slot].in_use)
            .map(|slot| self.jobs[slot].entity as usize);

        let is_guilty = |slot: usize, entity: usize| {
            guilty_slot == Some(slot) || (entity >= FIRST_CONTEXT_ENTITY && guilty_entity == Some(entity))
        };
        let mut failed_slots = self.inflight[ring_id as usize].map(|entry| {
            let slot = entry? as usize;
            let job = &self.jobs[slot];
            let entity = job.entity as usize;
            (is_guilty(slot, entity) || job.fault.is_some()).then_some(slot as u16)
        });
        let mut canceled_pipelined = [false; HW_SUBMISSION];
        loop {
            let mut progressed = false;
            for place in 0..HW_SUBMISSION {
                if canceled_pipelined[place] || failed_slots[place].is_some() {
                    continue;
                }
                let Some(slot) = self.inflight[ring_id as usize][place].map(|s| s as usize) else {
                    continue;
                };
                if self.jobs[slot]
                    .pipelined_slots
                    .iter()
                    .copied()
                    .filter(|&s| s != u16::MAX)
                    .any(|input| failed_slots.contains(&Some(input)))
                {
                    canceled_pipelined[place] = true;
                    failed_slots[place] = Some(slot as u16);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }

        if let Some(entity) = guilty_entity {
            self.mark_entity_guilty(bridge, entity, done);
        }

        let mut innocent = [(0usize, 0u32); HW_SUBMISSION];
        let mut innocent_count = 0usize;

        for (place, &canceled) in canceled_pipelined.iter().enumerate() {
            // Keep each replay candidate on the in-flight list. If submission
            // fails partway, retain its fence and memory until safe teardown.
            let slot = match self.inflight[ring_id as usize][place] {
                Some(slot) => slot as usize,
                None => continue,
            };

            if is_guilty(slot, self.jobs[slot].entity as usize) {
                self.inflight[ring_id as usize][place] = None;
                self.jobs[slot].guilty = true;
                self.note_holder(slot, now_ms);
                self.finish(bridge, slot, Some(Error::TimedOut), done);
            } else if let Some(error) = self.jobs[slot].fault {
                // A memory fault is independent of the timeout. Never issue
                // those same accesses a second time on the recovered queue.
                self.inflight[ring_id as usize][place] = None;
                self.finish(bridge, slot, Some(error), done);
            } else if canceled {
                // A producer was discarded. Replaying the consumer would
                // use an incomplete render target as if rendering succeeded.
                self.inflight[ring_id as usize][place] = None;
                self.finish(bridge, slot, Some(Error::Canceled), done);
            } else if self.jobs[slot].in_use {
                let (_, seq) = self.jobs[slot].hw.ok_or(Error::InvalidArgument)?;
                // Keep the command bytes pinned even if a later replay fails.
                if self.jobs[slot].pool_ib.is_none() {
                    self.jobs[slot].pool_ib = s.ib_pool.hold_for_replay(ring_id, seq);
                }
                innocent[innocent_count] = (slot, last_emitted.wrapping_sub(seq));
                innocent_count += 1;
            }
        }

        // A new job can reuse a lower slot while an older job is in flight. Replay
        // oldest first so a consumer's pipeline wait still follows its producer.
        let innocent = &mut innocent[..innocent_count];
        innocent.sort_unstable_by_key(|&(_, age)| core::cmp::Reverse(age));
        let mut reemitted = 0u32;
        for &(slot, _) in innocent.iter() {
            let mut desc = self.jobs[slot].desc;
            if let Some(vm) = self.jobs[slot].vm {
                let (vmid, _) = self.choose_vmid(s, &vm, ring_id).ok_or(Error::Busy)?;
                desc.vmid = vmid;
                desc.vm_flush = Some(vm.pd_address);
            }

            let ring = s.ring_mut(ring_id).ok_or(Error::InvalidArgument)?;
            let ring_type = ring.funcs.ring_type;
            let (seq, dispatch) = schedule_traced(hw, ring, &desc)?;
            if let Some(ib) = self.jobs[slot].pool_ib.take() {
                s.ib_pool.retire(&ib, ring_id, seq);
            }
            self.record_vmid(slot, desc.vmid, ring_id, seq);
            self.jobs[slot].watchdog = None;
            self.jobs[slot].held_desktop_ms = None;
            self.jobs[slot].dispatch = dispatch;
            self.jobs[slot].hw = Some((ring_id, seq));
            self.jobs[slot].deadline_ms = self.timeouts.for_ring_type(ring_type).map(|ms| now_ms.saturating_add(ms));
            reemitted += 1;
        }
        if ring_id == RING_GFX0 {
            self.limit_gfx_holder(s, now_ms);
        }

        Ok(reemitted)
    }

    #[cfg(not(target_os = "none"))]
    /// Pre-reset step for a full ASIC reset (RC08, RC12): marks the guilty user entity
    /// (when known), fails all in-flight jobs (TimedOut for guilty, Canceled for others),
    /// and clears VMIDs. Innocent entities remain usable if VRAM is preserved.
    pub fn abort_inflight_for_full_reset<B: ObjectBridge>(
        &mut self,
        bridge: &mut B,
        guilty_entity: Option<usize>,
        vram_lost: bool,
        done: &mut dyn FnMut(Finished),
    ) -> u32 {
        if let Some(entity) = guilty_entity {
            self.mark_entity_guilty(bridge, entity, done);
        }

        let mut failed = 0u32;
        for ring in 0..NUM_RINGS as usize {
            for place in 0..HW_SUBMISSION {
                let slot = match self.inflight[ring][place].take() {
                    Some(slot) => slot as usize,
                    None => continue,
                };
                if !self.jobs[slot].in_use {
                    continue;
                }
                let is_guilty =
                    guilty_entity.is_some_and(|e| e >= FIRST_CONTEXT_ENTITY && self.jobs[slot].entity as usize == e);
                let error = if is_guilty { Error::TimedOut } else { Error::Canceled };
                self.jobs[slot].guilty = is_guilty;
                self.finish(bridge, slot, Some(error), done);
                failed += 1;
            }
        }

        if vram_lost {
            // Queued SDMA copies and page-table updates refer to the old
            // contents and addresses too. Keep the kernel timelines reusable.
            for entity in 0..FIRST_CONTEXT_ENTITY {
                while self.entities[entity].len != 0 {
                    let slot = self.dequeue(entity);
                    self.finish(bridge, slot, Some(Error::Canceled), done);
                    failed += 1;
                }
            }
            for entity in FIRST_CONTEXT_ENTITY..MAX_ENTITIES {
                if self.entities[entity].in_use {
                    self.kill_entity(bridge, entity, done);
                }
            }
        }

        self.invalidate_vmids();
        failed
    }
}
