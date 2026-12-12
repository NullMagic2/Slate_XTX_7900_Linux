//! Module: slate_xtx::recovery::ladder
//! Purpose: escalate a hung job or fatal interrupt from per-queue reset to full adapter
//! reset with a hard deadline, reserve-only memory and terminal device-lost state.
//! Created: 2026-12-09
//! Ported from: amdgpu_job.c amdgpu_job_timedout and amdgpu_device.c
//! amdgpu_device_gpu_recover, pre_asic_reset, post_asic_reset, Linux 7.4-rc6.
//! Architecture: owns the recovery state machine, trace and MES health cache per device.
//! Queue resets run through GFX/SDMA/MES/video hooks; escalation walks the eight named
//! full-reset states using RecoveryGrant from RS01 and Mode1 with PSP fallback.

use core::fmt::{self, Write};

use super::budget::{CoredumpGrant, RecoveryGrant};
use super::coredump::{CoredumpHeader, CoredumpState};
use super::mode1::{self, Mode1Bridge, Mode1Method};
use super::userq::UserQueuePolicy;
use super::vram_magic::VramResetMagic;
use crate::error::{Error, Result};
use crate::firmware::gates::{self, GateId, GateInputs};
use crate::ip::gfx11::Gfx11;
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

/// Mode1 always counts as losing VRAM, as amdgpu_device_check_vram_lost assumes for
/// Mode1 and BACO resets.
pub const MODE1_LOSES_VRAM: bool = true;

/// Maximum states recorded in one ResetTrace.
pub const TRACE_CAPACITY: usize = 16;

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

/// Named states of the full reset state machine (RC08).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResetState {
    #[default]
    Idle,
    LockDomain,
    RevokeCpuMappings,
    Halt,
    PreReset,
    AsicReset,
    ReInit,
    Verify,
    Resume,
    Done,
    DeviceLost,
}

/// Recorded execution trace of the most recent full reset (RC08).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResetTrace {
    pub source: Option<ResetSource>,
    pub states: [Option<ResetState>; TRACE_CAPACITY],
    pub len: usize,
    pub started_ms: u64,
    pub finished_ms: u64,
    pub failed_state: Option<ResetState>,
    pub failed_error: Option<Error>,
    pub mode1_method: Option<Mode1Method>,
    pub vram_lost: bool,
    /// Whether the reset magic itself changed (VRAM counts as lost after Mode1 anyway).
    pub magic_changed: bool,
    pub rings_realigned: u32,
}

impl ResetTrace {
    pub const EMPTY: ResetTrace = ResetTrace {
        source: None,
        states: [None; TRACE_CAPACITY],
        len: 0,
        started_ms: 0,
        finished_ms: 0,
        failed_state: None,
        failed_error: None,
        mode1_method: None,
        vram_lost: false,
        magic_changed: false,
        rings_realigned: 0,
    };

    fn begin(&mut self, source: ResetSource, now_ms: u64) {
        *self = ResetTrace { source: Some(source), started_ms: now_ms, ..ResetTrace::EMPTY };
    }

    fn push(&mut self, state: ResetState) {
        if self.len < TRACE_CAPACITY {
            self.states[self.len] = Some(state);
            self.len += 1;
        }
    }

    pub fn visited(&self) -> &[Option<ResetState>] {
        &self.states[..self.len]
    }
}

/// Result returned to the caller of recovery::ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetOutcome {
    /// The job finished while the timeout timer was racing in (RC01).
    JobAlreadySignaled,
    /// A per-queue reset cleared the hang without a full ASIC reset (RC03-RC06).
    QueueReset { ring: Option<u32>, reemitted: u32 },
    /// A full Mode1 reset succeeded and the GPU is usable again (RC08-RC12).
    FullReset { method: Mode1Method, vram_lost: bool },
}

/// Hardware, bridge and IP lifecycle operations the recovery ladder drives.
pub trait RecoveryOps: Mode1Bridge {
    /// Emit live breadcrumbs before a potentially blocking recovery step.
    fn trace(&mut self, _message: core::fmt::Arguments<'_>) {}
    /// Last process observed committing the display, if known.
    fn display_owner(&self) -> Option<u64> {
        None
    }
    /// Monotonic clock in milliseconds, used for the RC14 hard recovery deadline.
    fn now_ms(&mut self) -> u64;
    /// Firmware gate inputs (ME/PFP/MEC/MES versions) for FW06 per-queue reset checks.
    fn gate_inputs(&self) -> GateInputs;
    /// PMFW version from the firmware files, for reports; Mode1 reads the live version
    /// through the SMU health check.
    fn pmfw_version(&self) -> u32;
    /// Fault injection: the next Mode1 skips the SMU and goes through the PSP (RC09).
    fn force_psp_mode1(&mut self) -> bool {
        false
    }
    /// Marks interrupt processing as stopped (or running again) around a full reset.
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
    /// Re-enables CPU mapping faults after a successful reset (RC15).
    fn restore_cpu_mappings(&mut self);
    /// Sends the DRM wedged uevent (NONE on success, REBIND on device lost, RC13).
    fn send_wedged(&mut self, needs_rebind: bool, guilty_pid: u64);
    /// Halts IP blocks before Mode1 reset (suspend phases, RC08 Halt).
    fn halt_blocks(&mut self, hw: &mut (impl Hardware + GpuMemory), s: &mut SubmitState) -> Result<()>;
    /// Re-initializes IP blocks after Mode1 reset (resume phases, RC08 ReInit).
    fn reinit_blocks(&mut self, hw: &mut (impl Hardware + GpuMemory), s: &mut SubmitState) -> Result<()>;
    /// Runs post-reset ring/IB verification and restores page tables if VRAM was lost.
    fn verify_and_restore(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        vram_lost: bool,
    ) -> Result<()>;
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
    /// amdgpu_userq_pre_reset: mapped user queues come off MES (best effort) and are
    /// marked hung, and every user fence completes, before the blocks halt.
    fn user_queues_pre_reset(&mut self, _hw: &mut (impl Hardware + GpuMemory), _s: &mut SubmitState) {}
    /// amdgpu_userq_post_reset: hung user queues are mapped again when VRAM survived.
    fn user_queues_post_reset(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        _s: &mut SubmitState,
        _vram_lost: bool,
    ) {
    }
    /// VCN/JPEG per-ring reset hooks (RC06): whether the instance is power gated, its
    /// power gating, and vcn_v4_0_ring_reset or jpeg_v4_0_ring_reset (stop, start, ring
    /// test). The defaults have no video block, so a video timeout escalates to Mode1.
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
    /// Terminal state after a failed reset or deadline expiry; cleared only on remove.
    pub device_lost: bool,
    /// True while userspace CPU mappings are revoked (during full reset or device lost).
    pub cpu_mappings_revoked: bool,
    /// Hard wall-clock deadline per recovery attempt (RC14).
    pub deadline_ms: u64,
    /// Reset magic page in the kernel VRAM floor (RC11).
    pub vram_magic: VramResetMagic,
    /// Devcoredump duplicate suppression and telemetry (RC02).
    pub coredump: CoredumpState,
    /// The user_queue parameter as the engines resolved it (RC16).
    pub user_queues: UserQueuePolicy,
    /// Most recent full-reset state trace (RC08).
    pub last_trace: ResetTrace,
    /// Cached MES health result for the active recovery attempt (RC07).
    pub mes_health_cached: Option<bool>,
    pub total_queue_resets: u64,
    pub total_full_resets: u64,
    pub total_escalations: u64,
    pub coalesced_requests: u64,
    pub wedged_events_sent: u64,
    pub last_wedged: Option<(bool, u64)>,
}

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
        last_trace: ResetTrace::EMPTY,
        mes_health_cached: None,
        total_queue_resets: 0,
        total_full_resets: 0,
        total_escalations: 0,
        coalesced_requests: 0,
        wedged_events_sent: 0,
        last_wedged: None,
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
        self.last_trace = ResetTrace::EMPTY;
        self.mes_health_cached = None;
        self.total_queue_resets = 0;
        self.total_full_resets = 0;
        self.total_escalations = 0;
        self.coalesced_requests = 0;
        self.wedged_events_sent = 0;
        self.last_wedged = None;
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

/// Top-level recovery entry point (RC01-RC17): tries a per-queue reset when eligible,
/// and escalates to the full reset state machine when a lower rung fails or cannot run.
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

    if source.job_finished(hw, s) {
        return Ok(ResetOutcome::JobAlreadySignaled);
    }

    // RC17: recovery must obtain its scratch budget exclusively from the RS01 pool.
    let grant = match ops.acquire_recovery_grant() {
        Ok(grant) => grant,
        Err(error) => {
            let guilty_pid = guilty_pid_of(&source, contexts);
            enter_device_lost(recovery, hw, s, sched, contexts, objects, ops, guilty_pid, done);
            return Err(error);
        }
    };

    let start_ms = ops.now_ms();
    let deadline = start_ms.saturating_add(recovery.deadline_ms);
    recovery.in_progress = true;
    recovery.mes_health_cached = None;

    let guilty_pid = guilty_pid_of(&source, contexts);

    // RC02: capture devcoredump before any reset mutates hardware state.
    capture_coredump_from_reserve(recovery, hw, s, contexts, ops, &source, start_ms, guilty_pid);

    // Capture eligibility before the reset consumes the job. CP faults, VM
    // faults and non-graphics resets retain their normal cancellation policy.
    let resume_gfx = match source {
        ResetSource::JobTimeout { ring: RING_GFX0, slot, entity, hw_seq, is_kernel: false }
            if sched.clean_gfx_timeout(slot, entity, hw_seq) =>
        {
            let desktop = guilty_pid != 0 && ops.display_owner() == Some(guilty_pid);
            let jobs = sched.successful_jobs(entity);
            let resume = contexts.can_resume_gfx(entity, start_ms, jobs, desktop);
            ops.trace(format_args!(
                "GFX entity={} completed_since_open_or_reset={} desktop={} eligible={}",
                entity, jobs, desktop, resume
            ));
            resume.then_some(entity)
        }
        _ => None,
    };

    // Attempt per-queue reset for job timeouts, CP faults with a known ring, or video.
    let queue_attempt = match source {
        // Hardware kept running during the dump. This is the last check
        // before any reset request can invalidate the fence writeback.
        ResetSource::JobTimeout { .. } if source.job_finished(hw, s) => Some(Ok(ResetOutcome::JobAlreadySignaled)),
        ResetSource::JobTimeout { ring, slot, entity, is_kernel, .. } => try_queue_reset(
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
                recovery, hw, s, sched, contexts, objects, ops, ring, slot, entity, is_kernel, deadline, done,
            )
        }
        ResetSource::VideoTimeout { kind, instance, entity } => match video_ring_id(kind, instance) {
            Some(ring) => {
                let oldest = sched.oldest_inflight(s, ring);
                let slot = oldest.map(|job| job.slot);
                let entity = entity.or(oldest.map(|job| job.entity));
                let is_kernel = oldest.is_some_and(|job| job.is_kernel);
                try_queue_reset(
                    recovery, hw, s, sched, contexts, objects, ops, ring, slot, entity, is_kernel, deadline, done,
                )
            }
            None => None,
        },
        ResetSource::KfdQueue { doorbell, owner_pid } => {
            try_kfd_queue_reset(recovery, hw, s, sched, contexts, objects, ops, doorbell, owner_pid, deadline, done)
        }
        _ => None,
    };

    if let Some(Ok(outcome)) = queue_attempt {
        if let (ResetOutcome::QueueReset { .. }, Some(entity)) = (outcome, resume_gfx) {
            contexts.resume_gfx_context(sched, entity, ops.now_ms());
        }
        recovery.in_progress = false;
        recovery.state = ResetState::Idle;
        recovery.mes_health_cached = None;
        ops.release_recovery_grant(grant);
        return Ok(outcome);
    }

    if queue_attempt.is_some() {
        recovery.total_escalations += 1;
    }

    let result = run_full_reset_with_grant(
        recovery, hw, s, sched, contexts, objects, ops, source, start_ms, deadline, guilty_pid, done,
    );

    ops.release_recovery_grant(grant);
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
/// Returns None when this rung is skipped/escalated, or Some(Ok(QueueReset)) on success.
#[allow(clippy::too_many_arguments)]
fn try_queue_reset<H, B, O>(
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

    // RC07: probe MES with a short deadline first; an unresponsive MES skips straight to Mode1.
    if !recovery.check_mes_health(hw, s) {
        ops.trace(format_args!("queue reset unavailable: MES health check failed"));
        return None;
    }

    sched.pause_ring(ring_id);
    s.set_resetting(ring_id, true);

    let reset_res = match ring_type {
        RingType::Gfx if ring_id == RING_GFX0 => {
            let vmid = guilty_slot.map_or(0, |slot| sched.job_vmid(slot));
            let cp_fault = !is_kernel && guilty_slot.is_some_and(|slot| sched.gfx_cp_fault(s, slot));
            Gfx11::reset_kgq(hw, s, vmid, cp_fault, |msg| ops.trace(msg))
        }
        RingType::Compute if (RING_COMPUTE0..RING_KIQ).contains(&ring_id) => {
            reset_mes_compute(hw, s, sched, objects, ops, ring_id, done)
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
    if reset_res.is_err() {
        sched.resume_ring(ring_id);
        return None;
    }

    let now_ms = ops.now_ms();
    let reemitted = match sched.recover_ring_after_queue_reset(hw, s, objects, ring_id, guilty_slot, now_ms, done) {
        Ok(count) => count,
        Err(error) => {
            ops.trace(format_args!("ring {} job replay failed {:?}", ring_id, error));
            sched.resume_ring(ring_id);
            return None;
        }
    };

    let user_guilty = guilty_entity.filter(|&e| e >= FIRST_CONTEXT_ENTITY);
    let guilty_pid = user_guilty.map(|e| contexts.entity_pid(e)).unwrap_or(0);
    contexts.record_reset(user_guilty, false, false);
    sched.resume_ring(ring_id);

    recovery.total_queue_resets += 1;
    send_wedged(recovery, ops, false, guilty_pid);
    Some(Ok(ResetOutcome::QueueReset { ring: Some(ring_id), reemitted }))
}

/// amdgpu_gfx_reset_mes_compute (RC04): MES suspends every gang; if one would not let go,
/// MES names the hung compute queues. The guilty kernel queue is reset; any other kernel
/// compute queue MES found hung is reset too and its jobs re-emitted; a hung user queue
/// sharing the pipe goes to the user queue manager. Every other gang resumes at the end.
fn reset_mes_compute<H, B, O>(
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    objects: &mut B,
    ops: &mut O,
    ring_id: u32,
    done: &mut dyn FnMut(Finished),
) -> Result<()>
where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    let hung = match mes11::suspend_all(hw, s) {
        Ok(()) => mes11::HungQueues::default(),
        Err(_) => mes11::detect_hung_queues(hw, s, RingType::Compute).unwrap_or_default(),
    };

    let mut result = Gfx11::reset_kcq(hw, s, ring_id);

    for doorbell in hung.doorbells[..hung.count].iter().copied() {
        let other = (RING_COMPUTE0..RING_KIQ)
            .find(|id| *id != ring_id && s.ring(*id).and_then(|ring| ring.place.doorbell_index) == Some(doorbell));

        let reset = match other {
            Some(other) => {
                let guilty = sched.oldest_inflight(s, other).map(|job| job.slot);
                Gfx11::reset_kcq(hw, s, other).and_then(|()| {
                    sched.recover_ring_after_queue_reset(hw, s, objects, other, guilty, ops.now_ms(), done).map(|_| ())
                })
            }
            None => ops.reset_hung_user_queue(hw, s, doorbell),
        };
        if result.is_ok() {
            result = reset;
        }
    }

    let _ = mes11::resume_all(hw, s);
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
/// rest resume. Nothing hung: the bad queue is removed instead. A closed gate escalates.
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
        // -ENOTRECOVERABLE, then kfd_hws_hang: the whole GPU is reset.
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
            Some(ring) => {
                let guilty = sched.oldest_inflight(s, ring).map(|job| job.slot);
                Gfx11::reset_kcq(hw, s, ring).and_then(|()| {
                    sched.recover_ring_after_queue_reset(hw, s, objects, ring, guilty, ops.now_ms(), done).map(|_| ())
                })
            }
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
    let _ = mes11::resume_all(hw, s);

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

/// Runs the eight-state full reset state machine (RC08-RC15, RC17).
#[allow(clippy::too_many_arguments)]
fn run_full_reset_with_grant<H, B, O>(
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    contexts: &mut ContextManager,
    objects: &mut B,
    ops: &mut O,
    source: ResetSource,
    start_ms: u64,
    deadline: u64,
    guilty_pid: u64,
    done: &mut dyn FnMut(Finished),
) -> Result<ResetOutcome>
where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    recovery.last_trace.begin(source, start_ms);

    let step_result = execute_full_reset_states(recovery, hw, s, sched, contexts, objects, ops, source, deadline, done);

    match step_result {
        Ok((method, vram_lost)) => {
            recovery.state = ResetState::Done;
            recovery.in_progress = false;
            recovery.mes_health_cached = None;
            recovery.last_trace.finished_ms = ops.now_ms();
            recovery.last_trace.mode1_method = Some(method);
            recovery.last_trace.vram_lost = vram_lost;
            recovery.total_full_resets += 1;
            send_wedged(recovery, ops, false, guilty_pid);
            Ok(ResetOutcome::FullReset { method, vram_lost })
        }
        Err((failed_state, error)) => {
            recovery.last_trace.failed_state = Some(failed_state);
            recovery.last_trace.failed_error = Some(error);
            recovery.last_trace.finished_ms = ops.now_ms();
            enter_device_lost(recovery, hw, s, sched, contexts, objects, ops, guilty_pid, done);
            Err(error)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_full_reset_states<H, B, O>(
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    contexts: &mut ContextManager,
    objects: &mut B,
    ops: &mut O,
    source: ResetSource,
    deadline: u64,
    done: &mut dyn FnMut(Finished),
) -> core::result::Result<(Mode1Method, bool), (ResetState, Error)>
where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    let check_deadline = |ops: &mut O, state: ResetState| -> core::result::Result<(), (ResetState, Error)> {
        ops.trace(format_args!("Mode1 stage {:?}", state));
        if ops.now_ms() >= deadline {
            Err((state, Error::TimedOut))
        } else {
            Ok(())
        }
    };

    // 1. LockDomain: mark reset active across contexts and IH.
    enter_state(recovery, ResetState::LockDomain);
    check_deadline(ops, ResetState::LockDomain)?;
    contexts.counters.in_reset = true;
    ops.set_irq_in_reset(true);

    // 2. RevokeCpuMappings (RC15): block new faults first, then unmap userspace mappings.
    enter_state(recovery, ResetState::RevokeCpuMappings);
    check_deadline(ops, ResetState::RevokeCpuMappings)?;
    recovery.cpu_mappings_revoked = true;
    ops.revoke_cpu_mappings();

    // 3. Halt: pause scheduler and stop IP blocks cleanly.
    enter_state(recovery, ResetState::Halt);
    check_deadline(ops, ResetState::Halt)?;
    sched.pause_all();
    ops.user_queues_pre_reset(hw, s);
    ops.halt_blocks(hw, s).map_err(|error| (ResetState::Halt, error))?;

    // 4. PreReset (RC10): force-complete every ring in RING_TABLE, including MES and KIQ.
    enter_state(recovery, ResetState::PreReset);
    check_deadline(ops, ResetState::PreReset)?;
    let realigned = s.force_complete_all_rings(hw, objects, Some(Error::Canceled));
    recovery.last_trace.rings_realigned = realigned;

    // 5. AsicReset (RC09): Mode1 via SMU (0x004e4d00 on PMFW 78.77+) with PSP fallback.
    enter_state(recovery, ResetState::AsicReset);
    check_deadline(ops, ResetState::AsicReset)?;
    let force_psp = ops.force_psp_mode1();
    let method =
        mode1::mode1_reset(hw, ops, source.is_ras(), force_psp).map_err(|error| (ResetState::AsicReset, error))?;

    // 6. ReInit: bring IP blocks back and realign every ring's VRAM fence writeback.
    enter_state(recovery, ResetState::ReInit);
    check_deadline(ops, ResetState::ReInit)?;
    ops.reinit_blocks(hw, s).map_err(|error| (ResetState::ReInit, error))?;
    s.realign_fences_after_reset(hw).map_err(|error| (ResetState::ReInit, error))?;

    // 7. Verify (RC11, RC12): check VRAM reset magic, abort in-flight jobs, verify rings.
    enter_state(recovery, ResetState::Verify);
    check_deadline(ops, ResetState::Verify)?;
    // Mode1 invalidates VRAM by policy. The sentinel is diagnostic only:
    // neither a match nor a failed sample establishes the state of other buffers.
    let sample = recovery.vram_magic.check_and_rewrite(hw);
    recovery.last_trace.magic_changed = sample.unwrap_or(true);
    ops.trace(format_args!("Mode1 assumes VRAM loss, sentinel changed={:?}", sample));
    let vram_lost = MODE1_LOSES_VRAM;
    let guilty_entity = source.guilty_entity().filter(|&e| e >= FIRST_CONTEXT_ENTITY);
    sched.abort_inflight_for_full_reset(objects, guilty_entity, vram_lost, done);
    ops.verify_and_restore(hw, s, vram_lost).map_err(|error| (ResetState::Verify, error))?;

    // 8. Resume (RC12, RC15): update context guilt/counters, restore mappings, restart sched.
    enter_state(recovery, ResetState::Resume);
    check_deadline(ops, ResetState::Resume)?;
    contexts.record_reset(guilty_entity, vram_lost, source.is_ras());
    recovery.cpu_mappings_revoked = false;
    ops.restore_cpu_mappings();
    ops.user_queues_post_reset(hw, s, vram_lost);
    sched.resume_all();
    ops.set_irq_in_reset(false);
    contexts.counters.in_reset = false;

    Ok((method, vram_lost))
}

fn enter_state(recovery: &mut RecoveryState, state: ResetState) {
    recovery.state = state;
    recovery.last_trace.push(state);
}

fn send_wedged<O: RecoveryOps>(recovery: &mut RecoveryState, ops: &mut O, needs_rebind: bool, guilty_pid: u64) {
    ops.send_wedged(needs_rebind, guilty_pid);
    recovery.wedged_events_sent += 1;
    recovery.last_wedged = Some((needs_rebind, guilty_pid));
}

/// Terminal device-lost transition (RC14): every fence fails with ENODEV, CPU mappings
/// stay revoked, the wedged uevent asks for REBIND, and display scanout is left untouched.
#[allow(clippy::too_many_arguments)]
fn enter_device_lost<H, B, O>(
    recovery: &mut RecoveryState,
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    contexts: &mut ContextManager,
    objects: &mut B,
    ops: &mut O,
    guilty_pid: u64,
    done: &mut dyn FnMut(Finished),
) where
    H: Hardware + GpuMemory,
    B: ObjectBridge,
    O: RecoveryOps,
{
    enter_state(recovery, ResetState::DeviceLost);
    recovery.device_lost = true;
    recovery.in_progress = false;
    recovery.cpu_mappings_revoked = true;
    recovery.mes_health_cached = None;
    contexts.counters.in_reset = false;
    ops.set_irq_in_reset(true);

    ops.hold_display_static_frame();
    ops.revoke_cpu_mappings();
    s.force_complete_all_rings(hw, objects, Some(Error::NoDevice));
    sched.shutdown(objects, Error::NoDevice, done);
    send_wedged(recovery, ops, true, guilty_pid);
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
        "counters: gpu_reset={} vram_lost={} queue_resets={} full_resets={} escalations={} coalesced={} wedged={}",
        counters.gpu_reset,
        counters.vram_lost,
        recovery.total_queue_resets,
        recovery.total_full_resets,
        recovery.total_escalations,
        recovery.coalesced_requests,
        recovery.wedged_events_sent
    )?;
    writeln!(
        out,
        "coredump: active={} captured={} skipped_duplicates={} last_bytes={}",
        recovery.coredump.active,
        recovery.coredump.captured,
        recovery.coredump.skipped_duplicates,
        recovery.coredump.last_bytes
    )?;

    if let Some(source) = recovery.last_trace.source {
        write!(
            out,
            "last_full_reset: source={} method={:?} vram_lost={} rings_realigned={} states=[",
            source.label(),
            recovery.last_trace.mode1_method,
            recovery.last_trace.vram_lost,
            recovery.last_trace.rings_realigned
        )?;
        for (index, state) in recovery.last_trace.visited().iter().flatten().enumerate() {
            if index > 0 {
                write!(out, ",")?;
            }
            write!(out, "{:?}", state)?;
        }
        writeln!(out, "]")?;
    }

    Ok(())
}
