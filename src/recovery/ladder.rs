//! Module: slate_xtx::recovery::ladder
//! Purpose: recover a single hardware queue and preserve unrelated clients.
//! A failed queue reset cannot prove DMA has stopped. Retain its buffers and
//! stop scheduling that queue. There is no adapter reset fallback.

use core::fmt::{self, Write};

use super::budget::{CoredumpGrant, RecoveryGrant};
use super::coredump::{CoredumpHeader, CoredumpState};
use super::userq::UserQueuePolicy;
use super::vram_magic::VramResetMagic;
use crate::error::{Error, Result};
use crate::firmware::gates::{self, GateId, GateInputs};
use crate::ip::gfx11::{Gfx11, QueueRecovery};
use crate::ip::{mes11, sdma6, Hardware};
use crate::owners::objects::ObjectBridge;
use crate::submit::ctx::{ContextManager, DeviceCounters};
use crate::submit::fence::seq_passed;
use crate::submit::irq::{Fault, RasFault};
use crate::submit::ring::RingType;
use crate::submit::sched::{Finished, Scheduler, TimeoutConfig, FIRST_CONTEXT_ENTITY};
use crate::submit::state::{
    SubmitState, NUM_VCN_RINGS, RING_COMPUTE0, RING_GFX0, RING_JPEG, RING_KIQ, RING_MES, RING_SDMA0, RING_VCN0,
};
use crate::submit::GpuMemory;

/// Hard wall-clock deadline for an entire recovery sequence (RC14): 10 seconds.
pub const DEFAULT_RECOVERY_DEADLINE_MS: u64 = 10_000;

/// Video engine ring kind for RC06 per-ring reset (VCN 4.0 and JPEG 4.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoRingKind {
    Vcn,
    Jpeg,
}

/// What triggered a recovery attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetSource {
    JobTimeout {
        ring: u32,
        slot: usize,
        hw_seq: u32,
        entity: usize,
        is_kernel: bool,
    },
    CpFault {
        ring: Option<u32>,
        fault: Fault,
    },
    VideoTimeout {
        kind: VideoRingKind,
        instance: u32,
        entity: Option<usize>,
    },
    UserQueue {
        queue_id: u32,
        owner_pid: u64,
    },
    /// A KFD queue MES would not take off (remove_queue_mes failing), by doorbell.
    KfdQueue {
        doorbell: u32,
        owner_pid: u64,
    },
    Ras(RasFault),
    Manual,
    Resume,
}

impl ResetSource {
    fn job_finished(&self, hw: &mut impl GpuMemory, s: &mut SubmitState) -> bool {
        let Self::JobTimeout { ring, hw_seq, .. } = *self else { return false };
        if let Some(r) = s.ring_mut(ring).filter(|r| r.fence.is_initialized()) {
            let _ = r.fence.signaled(hw, hw_seq);
        }
        seq_passed(s.observed_seq(ring), hw_seq)
    }

    pub const fn label(&self) -> &'static str {
        match self {
            ResetSource::JobTimeout { .. } => "job_timeout",
            ResetSource::CpFault { .. } => "cp_fault",
            ResetSource::VideoTimeout { .. } => "video_timeout",
            ResetSource::UserQueue { .. } => "userq",
            ResetSource::KfdQueue { .. } => "kfd_queue",
            ResetSource::Ras(_) => "ras",
            ResetSource::Manual => "manual",
            ResetSource::Resume => "resume",
        }
    }

    pub const fn is_ras(&self) -> bool {
        matches!(self, ResetSource::Ras(_))
    }

    pub const fn ring_id(&self) -> Option<u32> {
        match self {
            ResetSource::JobTimeout { ring, .. } => Some(*ring),
            ResetSource::CpFault { ring, .. } => *ring,
            _ => None,
        }
    }

    pub const fn guilty_entity(&self) -> Option<usize> {
        match self {
            ResetSource::JobTimeout { entity, is_kernel: false, .. } => Some(*entity),
            ResetSource::VideoTimeout { entity, .. } => *entity,
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResetState {
    #[default]
    Idle,
    DeviceLost,
}

/// Result returned to the caller of recovery::ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetOutcome {
    /// The job finished while the timeout timer was racing in (RC01).
    JobAlreadySignaled,
    /// A per-queue reset cleared the hang without a full ASIC reset (RC03-RC06).
    QueueReset { ring: Option<u32>, reemitted: u32 },
}

/// Hardware, bridge and IP lifecycle operations the recovery ladder drives.
pub trait RecoveryOps {
    fn gfx_resources(&mut self) -> Option<(&Gfx11, &mut crate::userq::manager::UserQueues)> {
        None
    }

    /// Emit live breadcrumbs before a potentially blocking recovery step.
    fn trace(&mut self, _message: core::fmt::Arguments<'_>) {}
    /// Monotonic clock in milliseconds, used for the RC14 hard recovery deadline.
    fn now_ms(&mut self) -> u64;
    /// Firmware gate inputs (ME/PFP/MEC/MES versions) for FW06 per-queue reset checks.
    fn gate_inputs(&self) -> GateInputs;
    /// Marks interrupt processing as stopped (or running again) for fatal hardware errors.
    fn set_irq_in_reset(&mut self, in_reset: bool);
    /// Takes scratch pages from the RS01 recovery sub-budget (RC17).
    fn acquire_recovery_grant(&mut self) -> Result<RecoveryGrant>;
    /// Returns scratch pages to the RS01 recovery sub-budget.
    fn release_recovery_grant(&mut self, grant: RecoveryGrant);
    /// Takes backing pages from the RS01 coredump sub-budget (RC02, RC17).
    fn acquire_coredump_grant(&mut self) -> Result<CoredumpGrant>;
    /// Returns unused coredump pages to the pool.
    fn release_coredump_grant(&mut self, grant: CoredumpGrant);
    /// Marks coredump pages as consumed by devcoredump so refill replaces them.
    fn consume_coredump_grant(&mut self, grant: CoredumpGrant, used: usize);
    /// Captures and hands off a devcoredump backed by grant (RC02).
    /// Returns true if the grant's pages were consumed by devcoredump.
    fn submit_coredump(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &SubmitState,
        state: &mut CoredumpState,
        header: &CoredumpHeader<'_>,
        grant: &CoredumpGrant,
    ) -> bool;
    /// Revokes all userspace CPU mappings of device memory (unmap_mapping_range, RC15).
    fn revoke_cpu_mappings(&mut self);
    /// Sends the DRM wedged uevent (NONE on success, REBIND on device lost, RC13).
    fn send_wedged(&mut self, needs_rebind: bool, guilty_pid: u64);
    /// Last-resort containment: terminate a misbehaving non-desktop process whose
    /// GPU work could not be reset or keeps repeatedly hanging the device. Must
    /// never kill desktop compositors or system daemons. Returns true if killed.
    fn terminate_guilty_process(&mut self, _pid: u64) -> bool {
        false
    }
    /// RC14: the device is lost; keep the display on its last frame if one is shown. The
    /// display block (M10, DP05) leaves the current scanout and its pinned buffer in place
    /// and stops touching DCN; without display there is nothing to hold.
    fn hold_display_static_frame(&mut self) {}
    /// A hung user queue MES named while a kernel compute queue was being reset (RC04,
    /// RC16): the user queue manager resets it and completes its fences.
    fn reset_hung_user_queue(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        _s: &mut SubmitState,
        _doorbell: u32,
    ) -> Result<()> {
        Ok(())
    }
    /// Whether a doorbell MES named belongs to a KFD queue (kfd_reset_queue_mes).
    fn is_kfd_queue(&mut self, _doorbell: u32) -> bool {
        false
    }
    /// reset_queue_mes: a hung KFD queue is reset through MES and kept off it.
    fn reset_kfd_queue(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        _s: &mut SubmitState,
        _doorbell: u32,
    ) -> Result<()> {
        Err(Error::NotSupported)
    }
    /// The bad KFD queue SUSPEND_ALL took off when MES found nothing hung: it is removed.
    fn remove_kfd_queue(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        _s: &mut SubmitState,
        _doorbell: u32,
    ) -> Result<()> {
        Err(Error::NotSupported)
    }
    /// Any doorbell still waiting for confirmed removal.
    fn pending_release(&self, _doorbell: u32) -> Option<u32> {
        None
    }
    /// VCN/JPEG per-ring reset hooks (RC06): whether the instance is power gated, its
    /// power gating, and vcn_v4_0_ring_reset or jpeg_v4_0_ring_reset (stop, start, ring
    /// test). The defaults have no video block, so a video timeout returns an error.
    fn video_is_power_gated(&mut self, _kind: VideoRingKind, _instance: u32) -> bool {
        false
    }
    fn video_set_power_gating(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        _s: &mut SubmitState,
        _kind: VideoRingKind,
        _instance: u32,
        _gate: bool,
    ) -> Result<()> {
        Ok(())
    }
    fn video_ring_reset(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        _s: &mut SubmitState,
        _kind: VideoRingKind,
        _instance: u32,
    ) -> Result<()> {
        Err(Error::NoDevice)
    }
}

/// All recovery state owned per device.
#[derive(Debug)]
pub struct RecoveryState {
    pub state: ResetState,
    pub in_progress: bool,
    /// Terminal state after a fatal hardware error; cleared only on remove.
    pub device_lost: bool,
    /// True while userspace CPU mappings are revoked (device lost).
    pub cpu_mappings_revoked: bool,
    /// Hard wall-clock deadline per recovery attempt (RC14).
    pub deadline_ms: u64,
    /// Reset magic page in the kernel VRAM floor (RC11).
    pub vram_magic: VramResetMagic,
    /// Devcoredump duplicate suppression and telemetry (RC02).
    pub coredump: CoredumpState,
    /// The user_queue parameter as the engines resolved it (RC16).
    pub user_queues: UserQueuePolicy,
    /// Most recent failed recovery attempt.
    pub last_failure: Option<(ResetSource, Error)>,
    /// Cached MES health result for the active recovery attempt (RC07).
    pub mes_health_cached: Option<bool>,
    /// Writeback word and software fence of an outstanding debugfs test.
    pub injected: Option<(u32, crate::submit::fence::FenceRef)>,
    pub total_queue_resets: u64,
    pub cp_attempts: u64,
    pub cp_restarts: u64,
    pub failed_attempts: u64,
    pub coalesced_requests: u64,
    pub wedged_events_sent: u64,
    pub last_wedged: Option<(bool, u64)>,
    pub last_guilty_pid: u64,
    pub last_guilty_ms: u64,
    pub consecutive_guilty_hangs: u32,
    pub killed_processes: u64,
}

/// Rapid hangs after which a program loses the context that keeps hanging the graphics
/// ring. Earlier ones cost it only the job; the desktop's own contexts always resume.
pub const CONTEXT_BLOCK_HANGS: u32 = 3;
/// Consecutive rapid hangs from one non-desktop process within RAPID_HANG_WINDOW_MS
/// before true last-resort termination frees its queues and VRAM.
pub const PROCESS_KILL_HANGS: u32 = 12;
pub const RAPID_HANG_WINDOW_MS: u64 = 30_000;

impl RecoveryState {
    pub const EMPTY: RecoveryState = RecoveryState {
        state: ResetState::Idle,
        in_progress: false,
        device_lost: false,
        cpu_mappings_revoked: false,
        deadline_ms: DEFAULT_RECOVERY_DEADLINE_MS,
        vram_magic: VramResetMagic::EMPTY,
        coredump: CoredumpState::EMPTY,
        user_queues: UserQueuePolicy::DEFAULT,
        last_failure: None,
        mes_health_cached: None,
        injected: None,
        total_queue_resets: 0,
        cp_attempts: 0,
        cp_restarts: 0,
        failed_attempts: 0,
        coalesced_requests: 0,
        wedged_events_sent: 0,
        last_wedged: None,
        last_guilty_pid: 0,
        last_guilty_ms: 0,
        consecutive_guilty_hangs: 0,
        killed_processes: 0,
    };

    pub fn reset(&mut self) {
        self.state = ResetState::Idle;
        self.in_progress = false;
        self.device_lost = false;
        self.cpu_mappings_revoked = false;
        self.deadline_ms = DEFAULT_RECOVERY_DEADLINE_MS;
        self.vram_magic.clear();
        self.coredump = CoredumpState::EMPTY;
        self.user_queues = UserQueuePolicy::DEFAULT;
        self.last_failure = None;
        self.mes_health_cached = None;
        self.injected = None;
        self.total_queue_resets = 0;
        self.cp_attempts = 0;
        self.cp_restarts = 0;
        self.failed_attempts = 0;
        self.coalesced_requests = 0;
        self.wedged_events_sent = 0;
        self.last_wedged = None;
        self.last_guilty_pid = 0;
        self.last_guilty_ms = 0;
        self.consecutive_guilty_hangs = 0;
        self.killed_processes = 0;
    }

    /// Probes MES with its short deadline once per recovery and caches the result (RC07).
    pub fn check_mes_health<H: Hardware + GpuMemory>(&mut self, hw: &mut H, s: &mut SubmitState) -> bool {
        if let Some(cached) = self.mes_health_cached {
            return cached;
        }

        let healthy = mes11::health_check(hw, s).is_ok();
        self.mes_health_cached = Some(healthy);
        healthy
    }
}

/// Recover only the affected queue. Unscoped faults never authorize a reset.
#[allow(clippy::too_many_arguments)]
pub fn recover<H, B, O>(
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    contexts: &mut ContextManager,
    objects: &mut B,
    ops: &mut O,
    source: ResetSource,
    done: &mut dyn FnMut(Finished),
) -> Result<ResetOutcome>
where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    if recovery.device_lost {
        return Err(Error::NoDevice);
    }

    if recovery.in_progress {
        recovery.coalesced_requests += 1;
        return Err(Error::Busy);
    }

    if matches!(source, ResetSource::Manual | ResetSource::Resume) {
        return Err(Error::NotSupported);
    }
    let target = match source {
        ResetSource::VideoTimeout { kind, instance, .. } => video_ring_id(kind, instance),
        _ => source.ring_id(),
    };
    if target.is_some_and(|ring| sched.quarantined(ring)) {
        return Err(Error::Io);
    }
    if source.job_finished(hw, s) {
        return Ok(ResetOutcome::JobAlreadySignaled);
    }

    let start_ms = ops.now_ms();
    let deadline = start_ms.saturating_add(recovery.deadline_ms);
    recovery.in_progress = true;
    recovery.mes_health_cached = None;

    let guilty_pid = guilty_pid_of(&source, contexts);

    // RC02: capture devcoredump before any reset mutates hardware state.
    capture_coredump_from_reserve(recovery, hw, s, contexts, ops, &source, start_ms, guilty_pid);

    // An uncorrectable hardware error cannot be contained to a queue.
    // Stop access, leave scanout alone and retain all DMA references.
    if source.is_ras() {
        recovery.state = ResetState::DeviceLost;
        recovery.device_lost = true;
        recovery.cpu_mappings_revoked = true;
        recovery.in_progress = false;
        ops.set_irq_in_reset(true);
        sched.pause_all();
        ops.hold_display_static_frame();
        ops.revoke_cpu_mappings();
        send_wedged(recovery, ops, true, guilty_pid);
        return Err(Error::NoDevice);
    }

    // A successful queue reset and ring test suffice for fresh submissions.
    // An explicitly faulted, malformed-PM4 or previously blocked context stays blocked.
    let bad_gfx_header = recovery.coredump.gfx_headers.is_some_and(|h| h.has_invalid_pm4_header());
    let resume_gfx = match source {
        ResetSource::JobTimeout { ring: RING_GFX0, slot, entity, hw_seq, is_kernel: false }
            if !bad_gfx_header && sched.clean_gfx_timeout(slot, entity, hw_seq) && contexts.can_resume_gfx(entity) =>
        {
            Some(entity)
        }
        _ => None,
    };

    let grant = ops.acquire_recovery_grant();
    // Attempt per-queue reset for job timeouts, CP faults with a known ring, or video.
    let queue_attempt = match &grant {
        Err(error) => Some(Err(*error)),
        Ok(_) => match source {
            // Hardware kept running during the dump. Check even on old firmware.
            ResetSource::JobTimeout { .. } if source.job_finished(hw, s) => Some(Ok(ResetOutcome::JobAlreadySignaled)),
            ResetSource::JobTimeout { ring, slot, entity, is_kernel, .. } => try_queue_reset(
                &source,
                recovery,
                hw,
                s,
                sched,
                contexts,
                objects,
                ops,
                ring,
                Some(slot),
                Some(entity),
                is_kernel,
                deadline,
                done,
            ),
            ResetSource::CpFault { ring: Some(ring), .. } => {
                let oldest = sched.oldest_inflight(s, ring);
                let slot = oldest.map(|job| job.slot);
                let entity = oldest.map(|job| job.entity);
                let is_kernel = oldest.is_some_and(|job| job.is_kernel);
                try_queue_reset(
                    &source, recovery, hw, s, sched, contexts, objects, ops, ring, slot, entity, is_kernel, deadline,
                    done,
                )
            }
            ResetSource::VideoTimeout { kind, instance, entity } => match video_ring_id(kind, instance) {
                Some(ring) => {
                    let oldest = sched.oldest_inflight(s, ring);
                    let slot = oldest.map(|job| job.slot);
                    let entity = entity.or(oldest.map(|job| job.entity));
                    let is_kernel = oldest.is_some_and(|job| job.is_kernel);
                    try_queue_reset(
                        &source, recovery, hw, s, sched, contexts, objects, ops, ring, slot, entity, is_kernel,
                        deadline, done,
                    )
                }
                None => None,
            },
            ResetSource::KfdQueue { doorbell, owner_pid } => {
                try_kfd_queue_reset(recovery, hw, s, sched, contexts, objects, ops, doorbell, owner_pid, deadline, done)
            }
            _ => None,
        },
    };

    let result = queue_attempt.unwrap_or(Err(Error::NotSupported));
    match result {
        Ok(ResetOutcome::QueueReset { .. }) => {
            let mut terminated = false;
            if guilty_pid != 0 {
                let within_window = recovery.last_guilty_pid == guilty_pid
                    && start_ms.saturating_sub(recovery.last_guilty_ms) <= RAPID_HANG_WINDOW_MS;
                recovery.last_guilty_pid = guilty_pid;
                recovery.last_guilty_ms = start_ms;
                recovery.consecutive_guilty_hangs =
                    if within_window { recovery.consecutive_guilty_hangs.saturating_add(1) } else { 1 };
                if recovery.consecutive_guilty_hangs >= PROCESS_KILL_HANGS
                    && ops.terminate_guilty_process(guilty_pid)
                {
                    terminated = true;
                    recovery.killed_processes += 1;
                    recovery.consecutive_guilty_hangs = 0;
                    ops.trace(format_args!(
                        "last resort: terminated runaway hanging process pid {}",
                        guilty_pid
                    ));
                }
            }
            if !terminated {
                if let Some(entity) = resume_gfx {
                    if sched.is_desktop(entity) || recovery.consecutive_guilty_hangs < CONTEXT_BLOCK_HANGS {
                        contexts.resume_gfx_context(sched, entity);
                    } else {
                        ops.trace(format_args!("pid {} keeps hanging graphics: context stays blocked", guilty_pid));
                    }
                }
            }
        }
        Ok(ResetOutcome::JobAlreadySignaled) => {}
        Err(error) => {
            if let Some(ring) = target {
                // A reset attempt pauses dispatch before touching the queue.
                // Preflight failures leave its original writeback trustworthy.
                if sched.is_ring_paused(ring) {
                    sched.quarantine(s, ring);
                    sched.fail_quarantined_queued(objects, done);
                    ops.trace(format_args!("queue {} offline, retaining in-flight buffers", ring));
                } else {
                    sched.defer_watchdog(ring, ops.now_ms());
                }
            }
            if guilty_pid != 0 && ops.terminate_guilty_process(guilty_pid) {
                recovery.killed_processes += 1;
                recovery.consecutive_guilty_hangs = 0;
                ops.trace(format_args!(
                    "last resort: terminated process pid {} after failed queue reset ({:?})",
                    guilty_pid, error
                ));
            }
            recovery.failed_attempts += 1;
            recovery.last_failure = Some((source, error));
        }
    }
    recovery.in_progress = false;
    recovery.mes_health_cached = None;
    if let Ok(grant) = grant {
        ops.release_recovery_grant(grant);
    }
    result
}

fn guilty_pid_of(source: &ResetSource, contexts: &ContextManager) -> u64 {
    match source {
        ResetSource::UserQueue { owner_pid, .. } | ResetSource::KfdQueue { owner_pid, .. } => *owner_pid,
        _ => source.guilty_entity().map(|entity| contexts.entity_pid(entity)).unwrap_or(0),
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_coredump_from_reserve<H: Hardware + GpuMemory, O: RecoveryOps>(
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &SubmitState,
    contexts: &ContextManager,
    ops: &mut O,
    source: &ResetSource,
    now_ms: u64,
    guilty_pid: u64,
) {
    if recovery.coredump.active {
        recovery.coredump.skipped_duplicates += 1;
        return;
    }

    let grant = match ops.acquire_coredump_grant() {
        Ok(grant) => grant,
        Err(_) => return,
    };

    let header = CoredumpHeader {
        trigger: source.label(),
        timestamp_ms: now_ms,
        ring_id: source.ring_id(),
        guilty_pid,
        gpu_reset_count: contexts.counters.gpu_reset,
        vram_lost_count: contexts.counters.vram_lost,
    };

    let consumed = ops.submit_coredump(hw, s, &mut recovery.coredump, &header, &grant);
    if consumed {
        ops.consume_coredump_grant(grant, recovery.coredump.last_bytes.div_ceil(4096));
    } else {
        ops.release_coredump_grant(grant);
    }
}

/// Attempts per-queue reset for GFX (RC03), Compute (RC04) or SDMA (RC05).
/// Returns None when no supported queue reset is available.
#[allow(clippy::too_many_arguments)]
fn try_queue_reset<H, B, O>(
    source: &ResetSource,
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    contexts: &mut ContextManager,
    objects: &mut B,
    ops: &mut O,
    ring_id: u32,
    guilty_slot: Option<usize>,
    guilty_entity: Option<usize>,
    is_kernel: bool,
    deadline: u64,
    done: &mut dyn FnMut(Finished),
) -> Option<Result<ResetOutcome>>
where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    if ops.now_ms() >= deadline {
        return Some(Err(Error::TimedOut));
    }

    let ring_type = s.ring(ring_id)?.funcs.ring_type;

    ops.trace(format_args!("ring {} queue reset candidate {:?}", ring_id, ring_type));
    // VCN and JPEG reset their own ring without MES (RC06).
    if let Some((kind, instance)) = video_ring_kind(ring_id) {
        sched.pause_ring(ring_id);
        let reset_res = video_ring_reset(hw, s, ops, kind, instance);
        return finish_queue_reset(
            recovery,
            hw,
            s,
            sched,
            contexts,
            objects,
            ops,
            ring_id,
            guilty_slot,
            guilty_entity,
            reset_res,
            done,
        );
    }

    // GFX and compute per-queue resets require the FW06 gate (ME >= 2280, MEC >= 2410).
    if matches!(ring_type, RingType::Gfx | RingType::Compute)
        && !gates::is_open(GateId::PerQueueReset, &ops.gate_inputs())
    {
        ops.trace(format_args!("queue reset unavailable: firmware gate"));
        return None;
    }

    // The health query itself can take 250 ms. Trust an exact hardware
    // completion even when MES missed its own response deadline.
    let healthy = recovery.check_mes_health(hw, s);
    if source.job_finished(hw, s) {
        return Some(Ok(ResetOutcome::JobAlreadySignaled));
    }
    if !healthy {
        ops.trace(format_args!("queue reset unavailable: MES health check failed"));
        return None;
    }

    // The compute recovery path already preempts MES gangs. Check again
    // before any reset can change writeback. Resume on every exit.
    let compute = (RING_COMPUTE0..RING_KIQ).contains(&ring_id) && ring_type == RingType::Compute;
    let suspended = compute && mes11::suspend_all(hw, s).is_ok();
    if compute && source.job_finished(hw, s) {
        return Some(mes11::resume_all(hw, s).map(|()| ResetOutcome::JobAlreadySignaled));
    }

    sched.pause_ring(ring_id);
    s.set_resetting(ring_id, true);

    let reset_res = match ring_type {
        RingType::Gfx if ring_id == RING_GFX0 => {
            let vmid = guilty_slot.map_or(0, |slot| sched.job_vmid(slot));
            let bad_gfx_header = recovery.coredump.gfx_headers.is_some_and(|h| h.has_invalid_pm4_header());
            let cp_fault = !is_kernel
                && (1..16).contains(&vmid)
                && (matches!(source, ResetSource::CpFault { .. })
                    || bad_gfx_header
                    || guilty_slot.is_some_and(|slot| sched.gfx_cp_fault(s, slot)));
            match Gfx11::try_reset_kgq(hw, s, vmid, cp_fault, |msg| ops.trace(msg)) {
                Ok(QueueRecovery::Ready) => Ok(()),
                Ok(QueueRecovery::Stalled(reason)) => {
                    if ops.now_ms() >= deadline {
                        Err(Error::TimedOut)
                    } else {
                        restart_gfx(recovery, hw, s, sched, contexts, ops, reason)
                    }
                }
                Err(error) => Err(error),
            }
        }
        RingType::Compute if compute => {
            let hung = if suspended {
                mes11::HungQueues::default()
            } else {
                mes11::detect_hung_queues(hw, s, RingType::Compute).unwrap_or_default()
            };
            let result = reset_mes_compute(hw, s, sched, objects, ops, ring_id, &hung, done);
            result.and(mes11::resume_all(hw, s))
        }
        RingType::Sdma if (RING_SDMA0..RING_MES).contains(&ring_id) => sdma6::reset_queue(hw, s, ring_id - RING_SDMA0),
        _ => Err(Error::InvalidArgument),
    };

    s.set_resetting(ring_id, false);

    finish_queue_reset(
        recovery,
        hw,
        s,
        sched,
        contexts,
        objects,
        ops,
        ring_id,
        guilty_slot,
        guilty_entity,
        reset_res,
        done,
    )
}

/// The device lock excludes submissions. Only idle kernel compute queues
/// can be rebuilt without dropping a job or advancing somebody else's fence.
#[inline(never)]
fn restart_gfx<H: Hardware + GpuMemory, O: RecoveryOps>(
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    contexts: &mut ContextManager,
    ops: &mut O,
    reason: Error,
) -> Result<()> {
    for (index, ring) in s.compute.iter_mut().enumerate() {
        let seq = ring.fence.sync_seq();
        if sched.quarantined(RING_COMPUTE0 + index as u32) {
            ops.trace(format_args!("CP restart deferred: compute {} quarantined", index));
            return Err(Error::Busy);
        }
        // Allow brief in-flight kernel compute work to finish before refusing CP restart.
        let mut drained = ring.fence.signaled(hw, seq)?;
        if !drained {
            for _ in 0..250 {
                hw.delay_us(1_000);
                if ring.fence.signaled(hw, seq)? {
                    drained = true;
                    break;
                }
            }
        }
        if !drained {
            ops.trace(format_args!("CP restart deferred: compute {} not drained", index));
            return Err(Error::Busy);
        }
    }
    ops.trace(format_args!("graphics queue stalled: parking MES queues for CP restart"));
    let (gfx, queues) = ops.gfx_resources().ok_or(reason)?;
    let gfx = *gfx;
    let parked = match queues.park_for_cp_restart(hw, s) {
        Ok(parked) => parked,
        Err(error) => {
            ops.trace(format_args!("CP restart: parking MES queues {:?}", error));
            return Err(error);
        }
    };
    recovery.cp_attempts += 1;
    let result = gfx.restart_cp(hw, s, |message| ops.trace(message));
    if result.is_err() && !s.mes.sched_ready {
        // CP state is unknown. Keep mappings pinned and stop all affected
        // queues. The outer recovery path already handles GFX.
        for id in (RING_COMPUTE0..=RING_KIQ).chain(core::iter::once(RING_MES)) {
            sched.quarantine(s, id);
        }
    } else if let Some((_, queues)) = ops.gfx_resources() {
        if let Err(error) = queues.restore_after_cp_restart(hw, s, parked) {
            ops.trace(format_args!("failed to restore user queue after CP restart: {:?}", error));
        }
    }
    ops.trace(format_args!("graphics CP restart result {:?}", result));
    result?;
    sched.invalidate_cp_vmids();
    contexts.invalidate_cp_preambles();
    recovery.cp_restarts += 1;
    Ok(())
}

/// After a queue reset: the guilty job fails, innocent jobs are re-emitted with fresh
/// deadlines (amdgpu_ring_reset_helper_end), the ring takes jobs again.
#[allow(clippy::too_many_arguments)]
fn finish_queue_reset<H, B, O>(
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    contexts: &mut ContextManager,
    objects: &mut B,
    ops: &mut O,
    ring_id: u32,
    guilty_slot: Option<usize>,
    guilty_entity: Option<usize>,
    reset_res: Result<()>,
    done: &mut dyn FnMut(Finished),
) -> Option<Result<ResetOutcome>>
where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    ops.trace(format_args!("ring {} queue reset result {:?}", ring_id, reset_res));
    if let Err(error) = reset_res {
        return Some(Err(error));
    }

    let now_ms = ops.now_ms();
    let reemitted = match sched.recover_ring_after_queue_reset(hw, s, objects, ring_id, guilty_slot, now_ms, done) {
        Ok(count) => count,
        Err(error) => {
            ops.trace(format_args!("ring {} job replay failed {:?}", ring_id, error));
            return Some(Err(error));
        }
    };

    let user_guilty = guilty_entity.filter(|&e| e >= FIRST_CONTEXT_ENTITY);
    let guilty_pid = user_guilty.map(|e| contexts.entity_pid(e)).unwrap_or(0);
    contexts.record_reset(user_guilty, false, false);
    if ring_id == RING_GFX0 {
        contexts.invalidate_cp_preambles();
    }
    sched.resume_ring(ring_id);

    recovery.total_queue_resets += 1;
    send_wedged(recovery, ops, false, guilty_pid);
    Some(Ok(ResetOutcome::QueueReset { ring: Some(ring_id), reemitted }))
}

/// A second compute queue identified by MES has independent ownership.
fn recover_other_compute(
    hw: &mut (impl Hardware + GpuMemory),
    s: &mut SubmitState,
    sched: &mut Scheduler,
    objects: &mut impl ObjectBridge,
    ring: u32,
    now_ms: u64,
    done: &mut dyn FnMut(Finished),
) -> Result<()> {
    if sched.quarantined(ring) {
        return Err(Error::Io);
    }
    let guilty = sched.oldest_inflight(s, ring).map(|job| job.slot);
    let result = Gfx11::reset_kcq(hw, s, ring)
        .and_then(|()| sched.recover_ring_after_queue_reset(hw, s, objects, ring, guilty, now_ms, done).map(|_| ()));
    if result.is_err() {
        sched.quarantine(s, ring);
        sched.fail_quarantined_queued(objects, done);
    }
    result
}

/// amdgpu_gfx_reset_mes_compute (RC04): MES suspends every gang; if one would not let go,
/// MES names the hung compute queues. The guilty kernel queue is reset; any other kernel
/// compute queue MES found hung is reset too and its jobs re-emitted; a hung user queue
/// sharing the pipe goes to the user queue manager. Every other gang resumes at the end.
#[allow(clippy::too_many_arguments)]
fn reset_mes_compute<H, B, O>(
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    objects: &mut B,
    ops: &mut O,
    ring_id: u32,
    hung: &mes11::HungQueues,
    done: &mut dyn FnMut(Finished),
) -> Result<()>
where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    let result = Gfx11::reset_kcq(hw, s, ring_id);

    let own_doorbell = s.ring(ring_id).and_then(|ring| ring.place.doorbell_index);
    for doorbell in hung.doorbells[..hung.count].iter().copied() {
        if own_doorbell == Some(doorbell) {
            continue;
        }
        let other = (RING_COMPUTE0..RING_KIQ)
            .find(|id| *id != ring_id && s.ring(*id).and_then(|ring| ring.place.doorbell_index) == Some(doorbell));

        let reset = match other {
            Some(other) => recover_other_compute(hw, s, sched, objects, other, ops.now_ms(), done),
            None => ops.reset_hung_user_queue(hw, s, doorbell),
        };
        if let Err(error) = reset {
            ops.trace(format_args!("secondary compute queue {} failed: {:?}", doorbell, error));
        }
    }

    result
}

/// amdgpu_mes_queue_reset_by_mes_supported for GC 11: MES scheduler 0x8c and later reset
/// queues it finds hung.
pub const KFD_QUEUE_RESET_MES_VERSION: u32 = 0x8c;

/// Whether MES can reset the queues it finds hung (the firmware gate of reset_queues_mes).
pub fn kfd_queue_reset_supported(mes_sched_version: Option<u32>) -> bool {
    mes_sched_version.is_some_and(|version| version & mes11::VERSION_MASK >= KFD_QUEUE_RESET_MES_VERSION)
}

/// reset_queues_mes for a KFD queue MES would not take off: with the firmware gate open,
/// amdgpu_gfx_reset_mes_compute suspends every gang; MES names the hung compute queues,
/// each is reset (kernel ones with their jobs re-emitted, KFD ones kept off MES), and the
/// rest resume. Nothing hung: the bad queue is removed instead. An unsupported queue stays pinned.
#[allow(clippy::too_many_arguments)]
fn try_kfd_queue_reset<H, B, O>(
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    contexts: &mut ContextManager,
    objects: &mut B,
    ops: &mut O,
    doorbell: u32,
    owner_pid: u64,
    deadline: u64,
    done: &mut dyn FnMut(Finished),
) -> Option<Result<ResetOutcome>>
where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    if ops.now_ms() >= deadline {
        return Some(Err(Error::TimedOut));
    }
    if !kfd_queue_reset_supported(ops.gate_inputs().mes_sched_version) {
        return Some(Err(Error::NotSupported));
    }
    if !recovery.check_mes_health(hw, s) {
        ops.trace(format_args!("queue reset unavailable: MES health check failed"));
        return None;
    }

    let (hung, suspended) = match mes11::suspend_all(hw, s) {
        Ok(()) => (mes11::HungQueues::default(), true),
        Err(_) => match mes11::detect_hung_queues(hw, s, RingType::Compute) {
            Ok(hung) => (hung, false),
            Err(error) => {
                let _ = mes11::resume_all(hw, s);
                return Some(Err(error));
            }
        },
    };

    let mut result = Ok(());
    for hung_doorbell in hung.doorbells[..hung.count].iter().copied() {
        let kernel = (RING_COMPUTE0..RING_KIQ)
            .find(|id| s.ring(*id).and_then(|ring| ring.place.doorbell_index) == Some(hung_doorbell));
        let reset = match kernel {
            Some(ring) => recover_other_compute(hw, s, sched, objects, ring, ops.now_ms(), done),
            None if ops.is_kfd_queue(hung_doorbell) => ops.reset_kfd_queue(hw, s, hung_doorbell),
            None => ops.reset_hung_user_queue(hw, s, hung_doorbell),
        };
        if result.is_ok() {
            result = reset;
        }
    }
    if hung.count == 0 && suspended {
        result = ops.remove_kfd_queue(hw, s, doorbell);
    }
    // A successful SUSPEND_ALL also stopped other queues of this
    // eviction. Remove them before RESUME_ALL, or report a failure if still owned.
    while result.is_ok() {
        let Some(next) = ops.pending_release(doorbell) else { break };
        if !suspended || !ops.is_kfd_queue(next) || next == doorbell || ops.now_ms() >= deadline {
            result = Err(Error::Busy);
            break;
        }
        result = ops.remove_kfd_queue(hw, s, next);
        if ops.pending_release(doorbell) == Some(next) {
            result = Err(Error::Busy);
        }
    }
    result = result.and(mes11::resume_all(hw, s));

    if let Err(error) = result {
        return Some(Err(error));
    }
    // Only a queue MES found hung is a reset the process hears of (detect_hang_count).
    if hung.count > 0 {
        contexts.record_reset(None, false, false);
        recovery.total_queue_resets += 1;
        send_wedged(recovery, ops, false, owner_pid);
    }
    Some(Ok(ResetOutcome::QueueReset { ring: None, reemitted: 0 }))
}

/// The ring of a video instance (RING_VCN0 + instance, or RING_JPEG).
pub fn video_ring_id(kind: VideoRingKind, instance: u32) -> Option<u32> {
    match kind {
        VideoRingKind::Vcn if (instance as usize) < NUM_VCN_RINGS => Some(RING_VCN0 + instance),
        VideoRingKind::Jpeg if instance == 0 => Some(RING_JPEG),
        _ => None,
    }
}

/// The video kind and instance of a ring, if it is a VCN or JPEG ring.
pub fn video_ring_kind(ring_id: u32) -> Option<(VideoRingKind, u32)> {
    match ring_id {
        id if (RING_VCN0..RING_JPEG).contains(&id) => Some((VideoRingKind::Vcn, id - RING_VCN0)),
        RING_JPEG => Some((VideoRingKind::Jpeg, 0)),
        _ => None,
    }
}

/// vcn_v4_0_ring_reset or jpeg_v4_0_ring_reset (RC06). A gated instance is ungated
/// first and gated again after, so the reset never touches a powered-down block.
fn video_ring_reset<H: Hardware + GpuMemory, O: RecoveryOps>(
    hw: &mut H,
    s: &mut SubmitState,
    ops: &mut O,
    kind: VideoRingKind,
    instance: u32,
) -> Result<()> {
    let was_gated = ops.video_is_power_gated(kind, instance);
    if was_gated {
        ops.video_set_power_gating(hw, s, kind, instance, false)?;
    }

    let result = ops.video_ring_reset(hw, s, kind, instance);
    if was_gated {
        let _ = ops.video_set_power_gating(hw, s, kind, instance, true);
    }

    result
}

fn send_wedged<O: RecoveryOps>(recovery: &mut RecoveryState, ops: &mut O, needs_rebind: bool, guilty_pid: u64) {
    ops.send_wedged(needs_rebind, guilty_pid);
    recovery.wedged_events_sent += 1;
    recovery.last_wedged = Some((needs_rebind, guilty_pid));
}

/// Formats the debugfs recovery status file.
pub fn write_report<W: Write + ?Sized>(
    out: &mut W,
    recovery: &RecoveryState,
    timeouts: &TimeoutConfig,
    counters: &DeviceCounters,
) -> fmt::Result {
    writeln!(out, "state: {:?}", recovery.state)?;
    writeln!(out, "device_lost: {}", recovery.device_lost)?;
    writeln!(out, "in_progress: {}", recovery.in_progress)?;
    writeln!(out, "cpu_mappings_revoked: {}", recovery.cpu_mappings_revoked)?;
    writeln!(out, "recovery_deadline_ms: {}", recovery.deadline_ms)?;
    writeln!(
        out,
        "lockup_timeout_ms: gfx={:?} compute={:?} sdma={:?} video={:?}",
        timeouts.gfx_ms, timeouts.compute_ms, timeouts.sdma_ms, timeouts.video_ms
    )?;
    let policy = recovery.user_queues;
    writeln!(
        out,
        "user_queue: {:?} gfx_compute={} sdma={} kernel_queues_off_requested={}",
        policy.param, policy.gfx_compute, policy.sdma, policy.kernel_queues_off_requested
    )?;
    writeln!(
        out,
        "counters: gpu_reset={} vram_lost={} queue_resets={} full_resets=0 queue_failures={} coalesced={} wedged={} killed={}",
        counters.gpu_reset,
        counters.vram_lost,
        recovery.total_queue_resets,
        recovery.failed_attempts,
        recovery.coalesced_requests,
        recovery.wedged_events_sent,
        recovery.killed_processes
    )?;
    writeln!(out, "gfx_cp: attempts={} restarted={}", recovery.cp_attempts, recovery.cp_restarts)?;
    writeln!(
        out,
        "coredump: active={} captured={} skipped_duplicates={} last_bytes={}",
        recovery.coredump.active,
        recovery.coredump.captured,
        recovery.coredump.skipped_duplicates,
        recovery.coredump.last_bytes
    )?;

    if let Some((source, error)) = recovery.last_failure {
        writeln!(out, "last_failure: {:?} error={:?}", source, error)?;
    }

    Ok(())
}
