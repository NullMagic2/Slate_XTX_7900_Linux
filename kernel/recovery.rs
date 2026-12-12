//! Module: slate_xtx_kernel::recovery
//! Purpose: kernel side of GPU recovery: watchdog timer, recovery work item, device-lost
//! and CPU-revocation gates, reserve-backed devcoredump handoff and RecoveryOps bridge.
//! Created: 2026-12-09
//! Architecture: freestanding.rs attaches one RecoverySlot per bound device at probe
//! and detaches it before teardown at remove. Timer expiry, CP faults (IQ03) and fatal
//! RAS interrupts (IQ06) queue the work item; the work item runs recovery::ladder under
//! the device lock without general allocations (RC17). Memory rebuild runs outside the
//! device lock to keep the lock order (memory, then device).

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicU8, Ordering};

use slate_xtx::device::probe::{
    recovery_parts, service_jobs, with_submission, ProbeBridge, ProbeStage, ProbedDevice, ResetBlocks,
};
use slate_xtx::error::{Error, Result};
use slate_xtx::firmware::gates::GateInputs;
use slate_xtx::ip::Hardware;
use slate_xtx::kfd::smi;
use slate_xtx::owners::objects::Timer;
use slate_xtx::recovery::budget::{CoredumpGrant, RecoveryGrant};
use slate_xtx::recovery::coredump::{self, CoredumpHeader, CoredumpState, COREDUMP_MAX_BYTES};
use slate_xtx::recovery::ladder::{self, RecoveryOps, ResetSource, VideoRingKind};
use slate_xtx::recovery::mode1::Mode1Bridge;
use slate_xtx::recovery::timeout::parse_lockup_timeout;
use slate_xtx::recovery::userq::{UserQueueParam, UserQueuePolicy};
use slate_xtx::submit::fence::FenceRef;
use slate_xtx::submit::ib::DispatchTrace;
use slate_xtx::submit::sched::TimedOutJob;
use slate_xtx::submit::irq::{Fault, RasFault};
use slate_xtx::submit::state::SubmitState;
use slate_xtx::submit::GpuMemory;
use slate_xtx::uapi::file::FileId;
use slate_xtx::userq::manager::UserQueues;

use crate::objects::KernelObjects;
use crate::{
    log, slate_xtx_bridge_coredump_submit, slate_xtx_bridge_coredump_write_page, slate_xtx_bridge_drm_unmap_cpu,
    slate_xtx_bridge_drm_wedged, slate_xtx_bridge_monotonic_ms, slate_xtx_bridge_param_lockup_timeout,
    slate_xtx_bridge_param_user_queue, slate_xtx_bridge_pci_clear_master, slate_xtx_bridge_pci_restore_state,
    slate_xtx_bridge_pci_save_state, slate_xtx_bridge_recovery_work_cancel, slate_xtx_bridge_recovery_work_flush,
    slate_xtx_bridge_recovery_work_queue, slate_xtx_bridge_sleep_ms, with_device, KernelProbe, LOG_ERROR, LOG_INFO,
    LOG_WARNING, MAX_DEVICES,
};

const NS_PER_MS: u64 = 1_000_000;
const PAGE_BYTES: usize = 4096;
const PARAM_BUF_BYTES: usize = 64;

#[derive(Clone, Copy)]
enum Pending {
    Watchdog,
    Fault(ResetSource),
    Manual { force_psp: bool },
}

/// No injected hang is outstanding.
const NO_INJECTED_SLOT: u32 = u32::MAX;

/// Per-device recovery slot. Staging buffer lives in static BSS so coredump formatting
/// uses zero kernel stack and zero dynamic allocation (RC02, RC17).
struct RecoverySlot {
    timer: UnsafeCell<Option<Timer>>,
    /// The deadline the watchdog timer is armed for, in monotonic ms; 0 when it is not.
    armed_deadline_ms: AtomicU64,
    attached: AtomicBool,
    device_lost: AtomicBool,
    cpu_revoked: AtomicBool,
    pending: UnsafeCell<Option<Pending>>,
    injected_slot: AtomicU32,
    /// Result of the last recovery the work ran: 0 or a negative errno (reset_res).
    last_result: AtomicI32,
    dump_released: AtomicBool,
    coredump_staging: UnsafeCell<[u8; COREDUMP_MAX_BYTES]>,
}

impl RecoverySlot {
    // Publish the tag and its entire payload together. Previously the worker
    // could see a new kind before its data or release the cell before take().
    fn offer(&self, event: Pending) -> bool {
        // SAFETY: all accesses to pending use the same IRQ-safe spinlock.
        unsafe {
            let flags = crate::slate_xtx_bridge_pending_lock();
            let cell = &mut *self.pending.get();
            let accept = cell.is_none() || matches!(event, Pending::Fault(ResetSource::Ras(_)));
            if accept {
                *cell = Some(event);
            }
            crate::slate_xtx_bridge_pending_unlock(flags);
            accept
        }
    }

    fn take(&self) -> Option<Pending> {
        // SAFETY: same lock as offer. No callbacks or sleeps in this section.
        unsafe {
            let flags = crate::slate_xtx_bridge_pending_lock();
            let event = (*self.pending.get()).take();
            crate::slate_xtx_bridge_pending_unlock(flags);
            event
        }
    }
}

// SAFETY: attach/detach own timer, the pending spinlock protects the event,
// and the device lock protects coredump_staging.
unsafe impl Sync for RecoverySlot {}

static RECOVERY_SLOTS: [RecoverySlot; MAX_DEVICES] = [const {
    RecoverySlot {
        timer: UnsafeCell::new(None),
        armed_deadline_ms: AtomicU64::new(0),
        attached: AtomicBool::new(false),
        device_lost: AtomicBool::new(false),
        cpu_revoked: AtomicBool::new(false),
        pending: UnsafeCell::new(None),
        injected_slot: AtomicU32::new(NO_INJECTED_SLOT),
        last_result: AtomicI32::new(0),
        dump_released: AtomicBool::new(false),
        coredump_staging: UnsafeCell::new([0u8; COREDUMP_MAX_BYTES]),
    }
}; MAX_DEVICES];

fn index_of(cookie: u64) -> Option<usize> {
    (cookie as usize).checked_sub(1).filter(|index| *index < MAX_DEVICES)
}

/// The task running recovery work for each device (0 when none), and how many general
/// kernel allocations it made while doing so: RC17's tracing. Every recovery need comes
/// from reserve grants, so this stays zero; the debugfs report shows it.
static RECOVERY_WORKER: [AtomicU64; MAX_DEVICES] = [const { AtomicU64::new(0) }; MAX_DEVICES];
static GENERAL_ALLOCATIONS: [AtomicU64; MAX_DEVICES] = [const { AtomicU64::new(0) }; MAX_DEVICES];

/// Called by every general kernel allocation the driver makes (KernelSlice, kernel
/// buffers): counts it against a device whose recovery work is running on this task.
pub fn note_general_allocation() {
    // SAFETY: reads the current task's tgid.
    let task = unsafe { crate::slate_xtx_bridge_current_tgid() };

    for (worker, count) in RECOVERY_WORKER.iter().zip(GENERAL_ALLOCATIONS.iter()) {
        if task != 0 && worker.load(Ordering::Relaxed) == task {
            count.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// True once the device entered terminal DeviceLost (checked lock-free on every ioctl).
pub fn is_device_lost(index: usize) -> bool {
    RECOVERY_SLOTS.get(index).is_some_and(|slot| slot.device_lost.load(Ordering::Acquire))
}

/// True while userspace CPU mappings are revoked (checked lock-free in gem_fault).
pub fn is_cpu_revoked(index: usize) -> bool {
    RECOVERY_SLOTS.get(index).is_some_and(|slot| slot.cpu_revoked.load(Ordering::Acquire))
}

/// How often a CPU fault taken during a reset looks again for the reset to finish.
const FAULT_WAIT_STEP_MS: u32 = 2;

/// RC15 for a CPU fault on a device buffer: while a full reset has the mappings revoked,
/// the fault waits (bounded by the recovery deadline) instead of inserting a page of
/// VRAM that is about to vanish; a lost device answers with ENODEV (SIGBUS).
pub fn wait_cpu_access(index: usize) -> Result<()> {
    let mut waited = 0u64;

    loop {
        if is_device_lost(index) {
            return Err(Error::NoDevice);
        }
        if !is_cpu_revoked(index) {
            return Ok(());
        }
        if waited >= ladder::DEFAULT_RECOVERY_DEADLINE_MS {
            return Err(Error::NoDevice);
        }

        // SAFETY: page faults run in process context and may sleep.
        unsafe { slate_xtx_bridge_sleep_ms(FAULT_WAIT_STEP_MS) };
        waited += FAULT_WAIT_STEP_MS as u64;
    }
}

/// Watchdog timer callback (softirq): queues recovery work without taking any lock.
fn watchdog_timer_cb(cookie: u64) -> bool {
    if let Some(index) = index_of(cookie) {
        // The work this queues arms the timer again under the device lock.
        RECOVERY_SLOTS[index].armed_deadline_ms.store(0, Ordering::Release);
        RECOVERY_SLOTS[index].offer(Pending::Watchdog);
        queue_recovery_work(index);
    }
    true
}

/// Queues the recovery work item for index. Safe from timer, IRQ work or process context.
fn queue_recovery_work(index: usize) {
    if let Some(slot) = RECOVERY_SLOTS.get(index) {
        if slot.attached.load(Ordering::Acquire) {
            // SAFETY: index is below MAX_DEVICES; detach cancels work after attached=false.
            unsafe { slate_xtx_bridge_recovery_work_queue(index as u32) };
        }
    }
}

/// Schedules queue/full recovery for a CP error interrupt (IQ03).
pub fn schedule_cp_fault(index: usize, fault: Fault) {
    request_fault(index, ResetSource::CpFault { ring: fault.ring, fault });
}

fn request_fault(index: usize, source: ResetSource) {
    if let Some(slot) = RECOVERY_SLOTS.get(index) {
        if !slot.device_lost.load(Ordering::Acquire) && slot.offer(Pending::Fault(source)) {
            queue_recovery_work(index);
        }
    }
}

/// Snapshot the graphics queue before this interrupt batch can trigger recovery.
#[inline(never)]
pub(crate) fn capture_gfx_headers(index: usize, bridge: &mut KernelProbe, device: &mut ProbedDevice) {
    use slate_xtx::ip::smu13::{FwState, SmuMailbox};
    let Ok(_awake) = crate::power::AwakeGuard::if_active(index, bridge.pdev) else { return };
    device.recovery.coredump.gfx_headers_attempted = true;
    let place = device.submit.gfx[0].place;
    let result = slate_xtx::device::probe::with_power(bridge, device, |hw, _, gfxoff| {
        let mut mailbox = SmuMailbox { fw_state: FwState::Runtime, ..SmuMailbox::EMPTY };
        gfxoff.request(hw, &mut mailbox)?;
        let capture = coredump::gfx_ib_registers(hw, place);
        gfxoff.release()?;
        capture
    })
    .and_then(|capture| capture);
    match result {
        Ok(s) => {
            device.recovery.coredump.gfx_headers = Some(s);
            log(
                LOG_WARNING,
                format_args!(
                    "GFX fault snapshot {}.{}.{} ib1_base={:#x} raw_size={:#x} pfp_headers={:x?}",
                    place.me, place.pipe, place.queue, s.base, s.raw_size, s.pfp_headers
                ),
            );
            log(
                LOG_WARNING,
                format_args!(
                    "GFX fault snapshot {}.{}.{} me_headers={:x?}",
                    place.me, place.pipe, place.queue, s.me_headers
                ),
            );
        }
        Err(err) => log(LOG_WARNING, format_args!("GFX fault snapshot unavailable ({:?})", err)),
    }
}

/// Schedules RAS-driven full recovery for a fatal RLC GC FED or DF ECC interrupt (IQ06).
pub fn schedule_ras_reset(index: usize, ras: RasFault) {
    request_fault(index, ResetSource::Ras(ras));
}

pub fn request_userq_reset(index: usize, queue_id: u32, owner_pid: u64) {
    request_fault(index, ResetSource::UserQueue { queue_id, owner_pid });
}

pub fn request_kfd_queue_reset(index: usize, doorbell: u32, owner_pid: u64) {
    request_fault(index, ResetSource::KfdQueue { doorbell, owner_pid });
}

/// A hung user queue MES reset by itself (amdgpu_userq_hang_detect_work's success path).
pub fn report_userq_queue_reset(index: usize, owner_pid: u64) {
    log(LOG_WARNING, format_args!("device {}: hung user queue of pid {} reset through MES", index, owner_pid));
}

/// Arms the watchdog timer for the scheduler's earliest in-flight job deadline (RC01).
pub fn refresh_watchdog_locked(index: usize, device: &ProbedDevice) {
    let slot = match RECOVERY_SLOTS.get(index) {
        Some(slot) => slot,
        None => return,
    };
    if slot.device_lost.load(Ordering::Acquire) {
        return;
    }

    // SAFETY: called under the device lock between attach and detach.
    let timer = match unsafe { (*slot.timer.get()).as_ref() } {
        Some(timer) => timer,
        None => return,
    };

    let pdev = device.objects.handle(ProbeStage::PciEnabled).unwrap_or(0);
    let mut objects = KernelObjects { pdev, release: crate::release };

    // The timer only ever moves earlier here. Jobs finish and start far more often than
    // one times out, so a timer that is already due no later than the next deadline is
    // left alone: when it fires, the recovery work finds nothing hung and arms it for
    // the deadline of that moment.
    let Some(deadline_ms) = device.sched.next_deadline() else {
        return;
    };
    let armed_ms = slot.armed_deadline_ms.load(Ordering::Acquire);
    if armed_ms != 0 && armed_ms <= deadline_ms {
        return;
    }
    // SAFETY: monotonic clock read.
    let now_ms = unsafe { slate_xtx_bridge_monotonic_ms() };
    let delay_ms = deadline_ms.saturating_sub(now_ms).max(1);
    slot.armed_deadline_ms.store(deadline_ms.max(1), Ordering::Release);
    timer.arm(&mut objects, delay_ms.saturating_mul(NS_PER_MS));
}

/// Convenience wrapper taking the device lock to refresh the watchdog after submission.
pub fn refresh_watchdog(index: usize) {
    let _ = with_device(index, |_, device| refresh_watchdog_locked(index, device));
}

/// Parses lockup_timeout, installs the watchdog timer and recovery work item at probe.
#[inline(never)]
pub fn attach(index: usize, cookie: u64, pdev: u64, device: &mut ProbedDevice) -> Result<()> {
    let slot = RECOVERY_SLOTS.get(index).ok_or(Error::InvalidArgument)?;

    let mut raw = [0u8; PARAM_BUF_BYTES];
    // SAFETY: reads the lockup_timeout module parameter into raw.
    let len = unsafe { slate_xtx_bridge_param_lockup_timeout(raw.as_mut_ptr(), raw.len() as u64) } as usize;
    if let Ok(text) = core::str::from_utf8(&raw[..len.min(PARAM_BUF_BYTES)]) {
        match parse_lockup_timeout(text) {
            Ok(config) => device.sched.timeouts = config,
            Err(_) => log(LOG_WARNING, format_args!("invalid lockup_timeout '{}'; using 2000 ms", text)),
        }
    }

    // RC16: the user_queue parameter, resolved as gfx_v11_0 and sdma_v6_0 do.
    // SAFETY: reads an int module parameter.
    let param = UserQueueParam::from_param(unsafe { slate_xtx_bridge_param_user_queue() });
    device.recovery.user_queues = UserQueuePolicy::new(param, &device.psp.firmware.versions);
    if !param.disables_user_queues() {
        log(
            LOG_WARNING,
            format_args!(
                "user_queue={:?}: firmware allows gfx/compute {} sdma {}; kernel queues stay",
                param, device.recovery.user_queues.gfx_compute, device.recovery.user_queues.sdma
            ),
        );
    }

    slot.device_lost.store(false, Ordering::Release);
    slot.cpu_revoked.store(false, Ordering::Release);
    let _ = slot.take();
    slot.armed_deadline_ms.store(0, Ordering::Release);

    let mut objects = KernelObjects { pdev, release: crate::release };
    let timer = Timer::create(&mut objects, watchdog_timer_cb, cookie)?;

    // SAFETY: attach and detach are serialised per slot by probe/remove.
    unsafe {
        *slot.timer.get() = Some(timer);
    }
    slot.attached.store(true, Ordering::Release);
    Ok(())
}

/// Cancels and frees the watchdog timer and recovery work item at remove.
pub fn detach(index: usize) {
    let slot = match RECOVERY_SLOTS.get(index) {
        Some(slot) => slot,
        None => return,
    };

    slot.attached.store(false, Ordering::Release);
    // SAFETY: probe/remove serialise detach; dropping cancels timer before flushing work.
    unsafe {
        *slot.timer.get() = None;
        slate_xtx_bridge_recovery_work_cancel(index as u32);
    }
    let _ = slot.take();
    slot.device_lost.store(false, Ordering::Release);
    slot.cpu_revoked.store(false, Ordering::Release);
}

/// Called by recovery_bridge.c when devcoredump frees a snapshot so new ones can capture.
pub fn coredump_freed(cookie: u64) {
    if let Some(index) = index_of(cookie) {
        // dev_coredumpm can call free synchronously on failure, while the
        // submitting worker already holds the device lock.
        RECOVERY_SLOTS[index].dump_released.store(true, Ordering::Release);
    }
}

/// Only scalar command metadata. No references into memory or scheduler
/// tables survive the snapshot, even if the fence retires during recovery.
#[derive(Default)]
struct CommandTrace {
    memory_busy: bool,
    waiter: Option<(u64, FenceRef)>,
    job: Option<(u32, FenceRef, DispatchTrace)>,
}

impl CommandTrace {
    fn record(&mut self, device: &ProbedDevice, job: &TimedOutJob) {
        let Some(dispatch) = device.sched.dispatch_trace(&job.fence) else { return };
        self.job = Some((job.hw_seq, job.fence, dispatch));
        log(LOG_WARNING, format_args!(
            "CP dispatch ring={} seq={} entity={} timeline={} point={} vmid={} frame_dw={:#x}..{:#x}",
            job.ring, job.hw_seq, job.entity, job.fence.ring(), job.fence.seqno(),
            device.sched.job_vmid(job.slot), dispatch.start_dw, dispatch.end_dw,
        ));
        log(LOG_WARNING, format_args!(
            "CP sync seq={} pipeline_wait={:?} flush_fence={:?} context_switch={} dependency={}",
            job.hw_seq, dispatch.pipeline_wait, dispatch.flush_fence, dispatch.context_switch, dispatch.dependency,
        ));
    }
}

impl core::fmt::Display for CommandTrace {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(out, "memory_snapshot_unavailable={}", self.memory_busy)?;
        if let Some((pid, fence)) = self.waiter {
            writeln!(out, "memory_wait pid={} timeline={} point={}", pid, fence.ring(), fence.seqno())?;
        }
        if let Some((seq, fence, dispatch)) = self.job {
            write!(out, "hw_seq={} timeline={} point={} {:?}", seq, fence.ring(), fence.seqno(), dispatch)?;
        }
        Ok(())
    }
}

/// RecoveryOps adapter for a bound kernel device. The IP blocks are borrowed apart from
/// the state the ladder holds, so its halt and re-init states run the real lifecycle.
struct KernelRecoveryOps<'a> {
    trace: &'a CommandTrace,
    index: usize,
    cookie: u64,
    pdev: u64,
    drm: u64,
    pmfw_version: u32,
    gate_inputs: GateInputs,
    need_memory_restore: bool,
    force_psp: bool,
    blocks: ResetBlocks<'a>,
    userq: &'a mut UserQueues,
    /// What started this recovery, for the cause KFD's SMI readers are told.
    source: ResetSource,
}

impl Mode1Bridge for KernelRecoveryOps<'_> {
    fn pci_save_state(&mut self) -> Result<()> {
        // SAFETY: pdev is the bound pci_dev.
        let code = unsafe { slate_xtx_bridge_pci_save_state(self.pdev) };
        if code < 0 {
            Err(Error::from_errno(code as i64))
        } else {
            Ok(())
        }
    }

    fn pci_clear_master(&mut self) -> Result<()> {
        // SAFETY: pdev is the bound pci_dev.
        unsafe { slate_xtx_bridge_pci_clear_master(self.pdev) };
        Ok(())
    }

    fn pci_restore_state(&mut self) -> Result<()> {
        // SAFETY: pdev is the bound pci_dev.
        unsafe { slate_xtx_bridge_pci_restore_state(self.pdev) };
        Ok(())
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        // SAFETY: recovery runs in workqueue process context.
        unsafe { slate_xtx_bridge_sleep_ms(milliseconds) };
    }
}

impl RecoveryOps for KernelRecoveryOps<'_> {
    fn display_owner(&self) -> Option<u64> {
        crate::reserve::display_owner(self.index)
    }

    fn trace(&mut self, message: core::fmt::Arguments<'_>) {
        log(LOG_WARNING, format_args!("recovery: {}", message));
    }

    fn now_ms(&mut self) -> u64 {
        // SAFETY: reads the monotonic clock.
        unsafe { slate_xtx_bridge_monotonic_ms() }
    }

    fn gate_inputs(&self) -> GateInputs {
        self.gate_inputs
    }

    fn pmfw_version(&self) -> u32 {
        self.pmfw_version
    }

    fn acquire_recovery_grant(&mut self) -> Result<RecoveryGrant> {
        crate::reserve::take_recovery_grant(self.index)
    }

    fn release_recovery_grant(&mut self, grant: RecoveryGrant) {
        crate::reserve::give_recovery_grant(self.index, grant);
    }

    fn acquire_coredump_grant(&mut self) -> Result<CoredumpGrant> {
        crate::reserve::take_coredump_grant(self.index)
    }

    fn release_coredump_grant(&mut self, grant: CoredumpGrant) {
        crate::reserve::give_coredump_grant(self.index, grant);
    }

    fn consume_coredump_grant(&mut self, grant: CoredumpGrant, used: usize) {
        crate::reserve::consume_coredump_grant(self.index, grant, used);
    }

    #[inline(never)]
    fn submit_coredump(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &SubmitState,
        state: &mut CoredumpState,
        header: &CoredumpHeader<'_>,
        grant: &CoredumpGrant,
    ) -> bool {
        let slot = &RECOVERY_SLOTS[self.index];
        // SAFETY: recovery work holds the device lock exclusively.
        let staging = unsafe { &mut *slot.coredump_staging.get() };
        let written = match coredump::capture_snapshot(hw, s, state, header, self.trace, staging) {
            Some(bytes) if bytes > 0 => bytes,
            _ => return false,
        };

        let pages = grant.pages();
        let needed_pages = written.div_ceil(PAGE_BYTES).min(pages.len());
        let clamped_bytes = written.min(needed_pages * PAGE_BYTES);

        for (page_index, page) in pages.iter().enumerate().take(needed_pages) {
            let start = page_index * PAGE_BYTES;
            let end = (start + PAGE_BYTES).min(clamped_bytes);
            // SAFETY: page is a live cached page from the RS01 coredump grant.
            let rc = unsafe {
                slate_xtx_bridge_coredump_write_page(*page, 0, staging[start..end].as_ptr(), (end - start) as u64)
            };
            if rc < 0 {
                state.mark_freed();
                return false;
            }
        }

        // SAFETY: pages[..needed_pages] are valid reserve pages handed to devcoredump.
        let rc = unsafe {
            slate_xtx_bridge_coredump_submit(
                self.pdev,
                self.cookie,
                pages.as_ptr(),
                needed_pages as u64,
                clamped_bytes as u64,
            )
        };
        if rc < 0 {
            state.mark_freed();
            return false;
        }

        log(LOG_INFO, format_args!("GPU dump submitted ({} bytes)", clamped_bytes));
        true
    }

    fn revoke_cpu_mappings(&mut self) {
        RECOVERY_SLOTS[self.index].cpu_revoked.store(true, Ordering::Release);
        if self.drm != 0 {
            // SAFETY: drm is the bound drm_device handle.
            unsafe { slate_xtx_bridge_drm_unmap_cpu(self.drm) };
        }
    }

    fn restore_cpu_mappings(&mut self) {
        // The page-table rebuild takes the memory lock outside the device lock.
        // Keep faults and fresh ioctls waiting across that lock transition.
        if !self.need_memory_restore {
            RECOVERY_SLOTS[self.index].cpu_revoked.store(false, Ordering::Release);
        }
    }

    fn send_wedged(&mut self, needs_rebind: bool, guilty_pid: u64) {
        if self.need_memory_restore && !needs_rebind {
            return;
        }
        if needs_rebind {
            RECOVERY_SLOTS[self.index].device_lost.store(true, Ordering::Release);
        }
        if self.drm != 0 {
            // SAFETY: drm is the bound drm_device handle.
            let _ = unsafe { slate_xtx_bridge_drm_wedged(self.drm, needs_rebind as u32, guilty_pid) };
        }
    }

    fn force_psp_mode1(&mut self) -> bool {
        core::mem::take(&mut self.force_psp)
    }

    fn set_irq_in_reset(&mut self, in_reset: bool) {
        self.blocks.set_irq_in_reset(in_reset);
    }

    fn user_queues_pre_reset(&mut self, hw: &mut (impl Hardware + GpuMemory), s: &mut SubmitState) {
        // kgd2kfd_pre_reset: KFD's SMI readers hear of the full reset and its cause.
        crate::kfd::reset_starting(self.index, reset_cause(&self.source, s));
        let mut objects = KernelObjects { pdev: self.pdev, release: crate::release };
        self.userq.pre_reset(hw, s, &mut objects);
    }

    fn user_queues_post_reset(&mut self, hw: &mut (impl Hardware + GpuMemory), s: &mut SubmitState, vram_lost: bool) {
        if let Err(error) = self.userq.post_reset(hw, s, vram_lost) {
            log(LOG_WARNING, format_args!("user queues not all mapped again after reset ({:?})", error));
        }
    }

    fn reset_hung_user_queue(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        doorbell: u32,
    ) -> Result<()> {
        let mut objects = KernelObjects { pdev: self.pdev, release: crate::release };
        self.userq.reset_by_doorbell(hw, s, &mut objects, doorbell)
    }

    fn is_kfd_queue(&mut self, doorbell: u32) -> bool {
        self.userq.is_kfd_doorbell(doorbell)
    }

    fn reset_kfd_queue(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        doorbell: u32,
    ) -> Result<()> {
        let file = self.userq.kfd_reset_by_doorbell(hw, s, doorbell)?;
        crate::kfd::note_queue_reset(self.index, FileId(file));
        Ok(())
    }

    fn remove_kfd_queue(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        doorbell: u32,
    ) -> Result<()> {
        self.userq.kfd_remove_by_doorbell(hw, s, doorbell)
    }

    fn halt_blocks(&mut self, _hw: &mut (impl Hardware + GpuMemory), s: &mut SubmitState) -> Result<()> {
        // The hardware is hung: a failed suspend is logged, never fatal to the reset.
        if let Err(error) = self.blocks.halt(&mut KernelProbe { pdev: self.pdev }, s) {
            log(LOG_WARNING, format_args!("halt before reset: a block failed to suspend ({:?})", error));
        }
        Ok(())
    }

    fn reinit_blocks(&mut self, _hw: &mut (impl Hardware + GpuMemory), s: &mut SubmitState) -> Result<()> {
        self.blocks.reinit(&mut KernelProbe { pdev: self.pdev }, s)
    }

    /// RC14 through the display block (DP05): the frozen copy is freed and DCN is left
    /// scanning out whatever it last showed.
    fn hold_display_static_frame(&mut self) {
        self.blocks.hold_display_static(&mut KernelProbe { pdev: self.pdev });
    }

    fn video_is_power_gated(&mut self, kind: VideoRingKind, instance: u32) -> bool {
        self.blocks.video_is_gated(kind, instance)
    }

    fn video_set_power_gating(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        kind: VideoRingKind,
        instance: u32,
        gate: bool,
    ) -> Result<()> {
        self.blocks.video_set_gating(&mut KernelProbe { pdev: self.pdev }, s, kind, instance, gate)
    }

    fn video_ring_reset(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        kind: VideoRingKind,
        instance: u32,
    ) -> Result<()> {
        self.blocks.video_ring_reset(&mut KernelProbe { pdev: self.pdev }, s, kind, instance)
    }

    fn verify_and_restore(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &mut SubmitState,
        vram_lost: bool,
    ) -> Result<()> {
        slate_xtx::submit::ib::ring_tests(hw, s)?;
        if vram_lost {
            self.need_memory_restore = true;
        }
        Ok(())
    }
}

/// Inspect one leading indirect target in the same VM. Do not follow chains
/// or print payload words. The hardware may have fetched different contents.
#[inline(never)]
fn trace_nested(memory: &mut crate::memory::MemoryState, file: FileId, parent: u64) -> Result<()> {
    let mut raw = [0; 16];
    memory.manager.read_va(&mut memory.bridge, file, parent, &mut raw)?;
    let words = core::array::from_fn(|i| u32::from_le_bytes(core::array::from_fn(|j| raw[i * 4 + j])));
    let (va, len) = coredump::leading_indirect_buffer(words).ok_or(Error::InvalidArgument)?;
    let end = va + u64::from(len) * 4 - 1;
    // A nested IB can live in a different allocation from its parent.
    // Log the slot generation to disambiguate reuse without dumping contents.
    if let Ok(Some((Some(bo), offset, _))) = memory.manager.find_mapping(file, va) {
        log(LOG_WARNING, format_args!(
            "CP nested target va={:#x} bo={}:{} offset={:#x} domain={:?} flags={:#x}",
            va, bo.id.slot, bo.id.generation, offset, bo.placement().domain, bo.flags()
        ));
    }
    let first = memory.manager.check_vm_entries(&mut memory.bridge, file, va);
    let last = if (end ^ va) < 4096 { first } else { memory.manager.check_vm_entries(&mut memory.bridge, file, end) };
    let walk = coredump::inspect_pm4(len, |dw| {
        let mut bytes = [0; 4];
        memory.manager.read_va(&mut memory.bridge, file, va + u64::from(dw) * 4, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    });
    log(LOG_WARNING, format_args!(
        "CP trace nested parent={:#x} dw={} pte_first={:?} pte_last={:?} pm4={:?}",
        parent, len, first, last, walk
    ));
    Ok(())
}

/// Snapshot before reset. Use normal memory -> device lock order and never
/// wait for the memory mutex: the current client may be waiting on our fence.
#[inline(never)]
fn trace_ibs(index: usize, event: Pending) -> bool {
    crate::memory::try_snapshot(index, |memory| {
        with_device(index, |_, device| {
            if device.recovery.device_lost {
                return;
            }
            let job = match event {
                // SAFETY: monotonic clock read has no preconditions.
                Pending::Watchdog => {
                    device.sched.find_timed_out(&device.submit, unsafe { slate_xtx_bridge_monotonic_ms() })
                }
                Pending::Fault(ResetSource::CpFault { ring: Some(ring), fault }) => device
                    .sched
                    .oldest_inflight(&device.submit, ring)
                    .filter(|j| device.sched.job_vmid(j.slot) == fault.vmid),
                _ => None,
            };
            let Some(job) = job else { return };
            if job.is_kernel || job.ring >= slate_xtx::submit::state::RING_KIQ {
                return;
            }
            let Some(file) = device.contexts.entity_file(job.entity) else { return };
            let file = FileId(file);
            let usage = memory.manager.memory_info();
            let moves = &memory.manager.throttle().stats;
            log(
                LOG_WARNING,
                format_args!(
                    "GPU pressure vram_mib={}/{} gtt_mib={}/{} pressure={} events={} evictions={} refused={}",
                    usage.vram_used >> 20, usage.vram_total >> 20, usage.gtt_used >> 20, usage.gtt_total >> 20,
                    memory.manager.throttle().under_pressure(), moves.pressure_events, moves.evictions, moves.refused
                ),
            );
            let ibs = device.sched.job_ibs(job.slot);
            log(
                LOG_WARNING,
                format_args!(
                    "CP trace ring={} seq={} file={} vmid={} ibs={} (up to 4)",
                    job.ring,
                    job.hw_seq,
                    file.0,
                    device.sched.job_vmid(job.slot),
                    ibs.len()
                ),
            );
            for (i, ib) in ibs.iter().take(4).enumerate() {
                let va = ib.gpu_address;
                let Some(end) = va.checked_add(u64::from(ib.length_dw) * 4).and_then(|n| n.checked_sub(1)) else {
                    continue;
                };
                let first = memory.manager.check_vm_entries(&mut memory.bridge, file, va);
                let last = if (end ^ va) < 4096 {
                    first
                } else {
                    memory.manager.check_vm_entries(&mut memory.bridge, file, end)
                };
                let mapping = memory.manager.find_mapping(file, va).ok().flatten();
                let domain = mapping.and_then(|(bo, _, _)| bo.map(|bo| bo.placement().domain));
                let mut first_opcode = None;
                let walk = coredump::inspect_pm4(ib.length_dw, |dw| {
                    let mut bytes = [0; 4];
                    memory.manager.read_va(&mut memory.bridge, file, va + u64::from(dw) * 4, &mut bytes)?;
                    let header = u32::from_le_bytes(bytes);
                    if dw == 0 && header >> 30 == 3 {
                        first_opcode = Some((header >> 8) & 255);
                    }
                    Ok(header)
                });
                log(LOG_WARNING, format_args!(
                    "CP trace seq={} ib[{}] va={:#x} dw={} domain={:?} pte_first={:?} pte_last={:?} first_opcode={:x?} pm4={:?}",
                    job.hw_seq, i, va, ib.length_dw, domain, first, last, first_opcode, walk));
                if job.ring == slate_xtx::submit::state::RING_GFX0 && ib.length_dw >= 4
                    && first_opcode == Some(slate_xtx::ip::pm4::INDIRECT_BUFFER)
                {
                    if let Err(error) = trace_nested(memory, file, va) {
                        log(LOG_WARNING, format_args!("CP trace nested unavailable: {:?}", error));
                    }
                }
            }
        });
    })
}

/// Workqueue entry point called directly by recovery_bridge.c (not address-taken).
#[inline(never)]
pub fn work_run(cookie: u64) {
    let index = match index_of(cookie) {
        Some(index) => index,
        None => return,
    };

    let slot = &RECOVERY_SLOTS[index];
    if !slot.attached.load(Ordering::Acquire) {
        return;
    }

    let Some(event) = slot.take() else { return };
    let mut trace = CommandTrace::default();
    if matches!(event, Pending::Watchdog | Pending::Fault(ResetSource::CpFault { .. })) && !trace_ibs(index, event) {
        trace.memory_busy = true;
        trace.waiter = crate::submit::MEMORY_WAIT[index].snapshot();
    }

    // SAFETY: reads the current task's tgid.
    RECOVERY_WORKER[index].store(unsafe { crate::slate_xtx_bridge_current_tgid() }, Ordering::Relaxed);
    let need_restore = with_device(index, |bridge, device| {
        run_recovery_locked(index, cookie, bridge, device, event, &mut trace)
    }).unwrap_or(false);
    RECOVERY_WORKER[index].store(0, Ordering::Relaxed);

    if need_restore {
        finish_memory_restore(index);
    }

    // Bad pages a RAS reset found go to the EEPROM and are retired, off the deadline.
    crate::observe::after_recovery(index);

    // KFD processes hear of a full reset through their hardware exception events; the
    // KFD lock comes before the device lock, so only after it was dropped (M15).
    match KFD_RESET_NOTE[index].swap(KFD_RESET_NONE, Ordering::AcqRel) {
        KFD_RESET_NONE => {}
        note => crate::kfd::reset_done(index, note == KFD_RESET_VRAM_LOST),
    }
    // Processes whose KFD queues MES reset hear of it the same way (kfd_signal_reset_event).
    crate::kfd::queues_reset(index);
}

/// Complete the full reset before reporting success to DRM, KFD or a
/// synchronous reset caller. The memory lock can nest the device lock.
#[inline(never)]
fn finish_memory_restore(index: usize) {
    let slot = &RECOVERY_SLOTS[index];
    let result = crate::memory::restore_after_reset(index);
    let _ = with_device(index, |bridge, device| {
        let pid = device.recovery.last_wedged.map_or(0, |(_, pid)| pid);
        if let Err(error) = result {
            slot.last_result.store(error.to_errno(), Ordering::Release);
            slot.device_lost.store(true, Ordering::Release);
            device.recovery.device_lost = true;
            device.recovery.cpu_mappings_revoked = true;
            device.recovery.state = ladder::ResetState::DeviceLost;
            device.recovery.last_trace.failed_state = Some(ladder::ResetState::Resume);
            device.recovery.last_trace.failed_error = Some(error);
            device.recovery.last_wedged = Some((true, pid));
            let mut objects = bridge.objects();
            device.sched.shutdown(&mut objects, Error::NoDevice, &mut |_| {});
            log(LOG_ERROR, format_args!("GPU page table rebuild failed ({:?}), device lost", error));
        } else {
            device.contexts.counters.in_reset = false;
            slot.cpu_revoked.store(false, Ordering::Release);
            log(LOG_INFO, format_args!("Mode1 memory mappings restored"));
        }
        if let Some(drm) = device.objects.handle(ProbeStage::DrmRegistered) {
            // SAFETY: the bound device owns the DRM handle under the device lock.
            let _ = unsafe { slate_xtx_bridge_drm_wedged(drm, result.is_err() as u32, pid) };
        }
    });
}

/// amdgpu_reset_get_desc for a recovery's source: the ring a job hung on, by its name.
fn reset_cause<'a>(source: &ResetSource, s: &'a SubmitState) -> smi::ResetCause<'a> {
    let ring_name = |ring: Option<u32>| ring.and_then(|id| s.ring(id)).map(|ring| ring.name);
    match *source {
        ResetSource::JobTimeout { ring, .. } => smi::ResetCause::Job(ring_name(Some(ring))),
        ResetSource::CpFault { ring, .. } => smi::ResetCause::Job(ring_name(ring)),
        ResetSource::VideoTimeout { kind, instance, .. } => {
            smi::ResetCause::Job(ring_name(ladder::video_ring_id(kind, instance)))
        }
        ResetSource::UserQueue { .. } => smi::ResetCause::UserQueue,
        ResetSource::KfdQueue { .. } => smi::ResetCause::Hws,
        ResetSource::Ras(_) => smi::ResetCause::Ras,
        ResetSource::Manual => smi::ResetCause::User,
        ResetSource::Resume => smi::ResetCause::Unknown,
    }
}

/// A full reset the KFD processes have not been told about yet (none, VRAM kept or lost).
const KFD_RESET_NONE: u8 = 0;
const KFD_RESET_KEPT: u8 = 1;
const KFD_RESET_VRAM_LOST: u8 = 2;
static KFD_RESET_NOTE: [AtomicU8; MAX_DEVICES] = [const { AtomicU8::new(KFD_RESET_NONE) }; MAX_DEVICES];

// Snapshot the scheduled job before reset, using its software descriptors only.
#[inline(never)]
fn log_pending_ibs(device: &ProbedDevice, job: &TimedOutJob) {
    if !job.is_kernel {
        let pid = device.contexts.entity_pid(job.entity);
        // SAFETY: the bridge resolves the numeric ID under a task reference.
        unsafe { crate::slate_xtx_bridge_log_timeout_owner(pid) };
    }
    for (i, ib) in device.sched.job_ibs(job.slot).iter().enumerate() {
        log(
            LOG_WARNING,
            format_args!(
                "GPU timeout ring={} seq={} vmid={} ib[{}] va={:#x} dw={} flags={:#x} job_fault={:?}",
                job.ring,
                job.hw_seq,
                device.sched.job_vmid(job.slot),
                i,
                ib.gpu_address,
                ib.length_dw,
                ib.flags,
                device.sched.job_fault(job.slot)
            ),
        );
    }
}

#[inline(never)]
fn run_recovery_locked(
    index: usize,
    cookie: u64,
    bridge: &mut KernelProbe,
    device: &mut ProbedDevice,
    event: Pending,
    trace: &mut CommandTrace,
) -> bool {
    if device.recovery.device_lost {
        return false;
    }

    // First poll fences so a job that just completed is retired rather than timed out.
    let _ = service_jobs(bridge, device, &mut |_| {});

    let source = match event {
        Pending::Fault(source) => {
            if let Some(job) = source.ring_id().and_then(|ring| device.sched.oldest_inflight(&device.submit, ring)) {
                trace.record(device, &job);
            }
            source
        }
        Pending::Manual { .. } => ResetSource::Manual,
        Pending::Watchdog => {
            // SAFETY: reads monotonic clock.
            let now_ms = unsafe { slate_xtx_bridge_monotonic_ms() };
            match device.sched.find_timed_out(&device.submit, now_ms) {
                Some(job) => {
                    trace.record(device, &job);
                    log_pending_ibs(device, &job);
                    ResetSource::JobTimeout {
                        ring: job.ring,
                        slot: job.slot,
                        hw_seq: job.hw_seq,
                        entity: job.entity,
                        is_kernel: job.is_kernel,
                    }
                }
                None => {
                    refresh_watchdog_locked(index, device);
                    return false;
                }
            }
        }
    };

    if let Some((pid, fence)) = trace.waiter {
        log(LOG_WARNING, format_args!(
            "CP memory wait pid={} timeline={} point={} matches_dispatch={}",
            pid, fence.ring(), fence.seqno(), trace.job.is_some_and(|(_, job, _)| job == fence),
        ));
    } else if trace.memory_busy {
        log(LOG_WARNING, format_args!("CP buffer inspection unavailable, no memory fence wait sampled"));
    }
    log(LOG_WARNING, format_args!("GPU recovery started: {:?}", source));

    // A fatal ECC error: the UMC error addresses are read before Mode1 clears them (OB03).
    if matches!(source, ResetSource::Ras(_)) {
        crate::observe::before_ras_reset(index, bridge, device);
    }

    let force_psp = matches!(event, Pending::Manual { force_psp: true });
    // GFX stays powered while the ladder dumps and resets it, as gfx_v11_ip_dump holds a
    // GFXOFF request (M09 PM03); the release afterwards re-arms the delayed enable.
    let _ = slate_xtx::device::probe::gfxoff_control(bridge, device, false);
    let (result, need_memory_restore) = run_ladder_on_device(index, cookie, bridge, device, source, force_psp, trace);
    let _ = slate_xtx::device::probe::gfxoff_control(bridge, device, true);
    crate::power::poll(index, device);

    let errno = match &result {
        Ok(_) => 0,
        Err(error) => error.to_errno(),
    };
    RECOVERY_SLOTS[index].last_result.store(errno, Ordering::Release);

    match result {
        Ok(ladder::ResetOutcome::JobAlreadySignaled) => {}
        Ok(ladder::ResetOutcome::QueueReset { ring, reemitted }) => {
            log(LOG_INFO, format_args!("per-queue reset ok (ring {:?}, re-emitted {} jobs)", ring, reemitted));
            if let ResetSource::JobTimeout { entity, is_kernel: false, .. } = source {
                log(
                    LOG_INFO,
                    format_args!("post-reset entity={} error={:?}", entity, device.sched.entity_error(entity)),
                );
            }
        }
        Ok(ladder::ResetOutcome::FullReset { method, vram_lost }) => {
            log(LOG_WARNING, format_args!("Mode1 hardware reinitialized ({:?}, vram_lost={})", method, vram_lost));
            let note = if vram_lost { KFD_RESET_VRAM_LOST } else { KFD_RESET_KEPT };
            KFD_RESET_NOTE[index].store(note, Ordering::Release);
        }
        Err(error) => {
            RECOVERY_SLOTS[index].device_lost.store(device.recovery.device_lost, Ordering::Release);
            log(
                LOG_ERROR,
                format_args!("GPU recovery failed ({:?}); device_lost={}", error, device.recovery.device_lost),
            );
        }
    }

    // An injected hang's writeback slot goes back once a recovery has run.
    let injected = RECOVERY_SLOTS[index].injected_slot.swap(NO_INJECTED_SLOT, Ordering::AcqRel);
    if injected != NO_INJECTED_SLOT {
        device.submit.wb.free(injected);
    }

    refresh_watchdog_locked(index, device);
    // The ladder finished hardware work under the device lock. Mesa reads
    // QUERY_STATE2 to decide whether it can reconstruct the renderer. Keep
    // RESET_IN_PROGRESS set across the unlocked page-table rebuild as well.
    let rebuilding = need_memory_restore && result.is_ok();
    if rebuilding {
        device.contexts.counters.in_reset = true;
    }
    rebuilding
}

/// debugfs amdgpu_gpu_recover (gpu_recover_get): a full reset as a user request, waited
/// for, then the result of the last recovery (0 or a negative errno, as reset_res).
pub fn gpu_recover(index: usize) -> Result<i64> {
    let slot = RECOVERY_SLOTS.get(index).ok_or(Error::NoDevice)?;
    if !slot.attached.load(Ordering::Acquire) {
        return Err(Error::NoDevice);
    }
    if slot.device_lost.load(Ordering::Acquire) {
        return Ok(Error::NoDevice.to_errno() as i64);
    }

    // A recovery already pending serves this request too, as a busy reset domain does.
    slot.offer(Pending::Manual { force_psp: false });
    queue_recovery_work(index);
    // SAFETY: index is below MAX_DEVICES; debugfs reads run in process context.
    unsafe { slate_xtx_bridge_recovery_work_flush(index as u32) };
    Ok(slot.last_result.load(Ordering::Acquire) as i64)
}

/// A write to the debugfs recovery file: one fault-injection command for the recovery
/// suites (recovery::inject): reset, reset-psp, halt-mes, hang-gfx, hang-compute or
/// hang-sdma. Root only; never runs unless written.
pub fn inject(index: usize, text: &[u8]) -> Result<()> {
    use slate_xtx::recovery::inject::{self, Injection};

    let command = inject::parse(text)?;
    let slot = RECOVERY_SLOTS.get(index).ok_or(Error::NoDevice)?;
    if !slot.attached.load(Ordering::Acquire) || slot.device_lost.load(Ordering::Acquire) {
        return Err(Error::NoDevice);
    }
    log(LOG_WARNING, format_args!("recovery fault injection: {:?}", command));

    match command {
        Injection::Reset | Injection::ResetThroughPsp => {
            if !slot.offer(Pending::Manual { force_psp: command == Injection::ResetThroughPsp }) {
                return Err(Error::Busy);
            }
            queue_recovery_work(index);
            Ok(())
        }
        Injection::HaltMes => with_device(index, |bridge, device| {
            with_submission(bridge, device, |hw, s, _, _, _| inject::halt_mes(hw, s))?
        })
        .unwrap_or(Err(Error::NoDevice)),
        Injection::Hang(class) => with_device(index, |bridge, device| {
            if slot.injected_slot.load(Ordering::Acquire) != NO_INJECTED_SLOT {
                return Err(Error::Busy);
            }
            let wb_slot = with_submission(bridge, device, |hw, s, sched, _, objects| {
                inject::push_hang(hw, s, sched, objects, class)
            })??;
            slot.injected_slot.store(wb_slot, Ordering::Release);
            let _ = service_jobs(bridge, device, &mut |_| {});
            refresh_watchdog_locked(index, device);
            Ok(())
        })
        .unwrap_or(Err(Error::NoDevice)),
    }
}

#[inline(never)]
fn run_ladder_on_device(
    index: usize,
    cookie: u64,
    bridge: &mut KernelProbe,
    device: &mut ProbedDevice,
    source: ResetSource,
    force_psp: bool,
    trace: &CommandTrace,
) -> (Result<ladder::ResetOutcome>, bool) {
    let pdev = device.objects.handle(ProbeStage::PciEnabled).unwrap_or(0);
    let drm = device.objects.handle(ProbeStage::DrmRegistered).unwrap_or(0);
    let pmfw_version = device.psp.firmware.versions.smc;
    let gate_inputs = GateInputs {
        files: device.psp.firmware.versions,
        mes_sched_version: if device.submit.mes.sched_version != 0 {
            Some(device.submit.mes.sched_version)
        } else {
            None
        },
    };
    let vram_start = device.mc_layout.map(|layout| layout.vram_start).unwrap_or(0);
    let host_start = device.mc_layout.map(|layout| layout.host_pool_start()).unwrap_or(0);
    let mut objects = bridge.objects();

    let parts = match recovery_parts(device) {
        Some(parts) => parts,
        None => return (Err(Error::NoDevice), false),
    };
    let mut hw = RecoveryHardware {
        bridge,
        map: parts.blocks.map,
        registers: parts.blocks.registers,
        vram: parts.blocks.vram,
        doorbells: parts.blocks.doorbells,
        vram_start,
        host: parts.blocks.host_pool.as_ref().map(|pool| pool.view(host_start)),
    };
    let mut ops = KernelRecoveryOps {
        trace,
        index,
        cookie,
        pdev,
        drm,
        pmfw_version,
        gate_inputs,
        need_memory_restore: false,
        force_psp,
        blocks: parts.blocks,
        userq: parts.userq,
        source,
    };

    if let Some((ring_id, ring)) = source.ring_id().and_then(|id| parts.submit.ring(id).map(|ring| (id, ring))) {
        use slate_xtx::submit::ring::RingType;
        if matches!(ring.funcs.ring_type, RingType::Compute | RingType::Gfx) {
            if let Some(job) = parts.sched.oldest_inflight(parts.submit, ring_id) {
                if let Some(expected) = parts.sched.job_pd_address(job.slot) {
                    let vmid = parts.sched.job_vmid(job.slot);
                    let offset = vmid * ring.regs.ctx_addr_distance;
                    let actual = hw.read_dword(ring.regs.ctx0_ptb_lo + offset).and_then(|lo| {
                        hw.read_dword(ring.regs.ctx0_ptb_hi + offset).map(|hi| u64::from(hi) << 32 | u64::from(lo))
                    });
                    log(
                        LOG_WARNING,
                        format_args!(
                            "CP recovery ring={} seq={} vmid={} page directory expected={:#x} hardware={:x?}",
                            job.ring, job.hw_seq, vmid, expected, actual
                        ),
                    );
                }
            }
        }
        if ring.funcs.ring_type == RingType::Gfx {
            use slate_xtx::submit::read_vram64;
            // A client may hold the memory lock while waiting for this very
            // fence. The hardware header history needs no access to its VM.
            if !parts.recovery.coredump.gfx_headers_attempted {
                if let Ok(snapshot) = coredump::gfx_ib_registers(&mut hw, ring.place) {
                    parts.recovery.coredump.gfx_headers = Some(snapshot);
                    // The two histories together exceed the 192-byte kernel log buffer.
                    log(LOG_WARNING, format_args!(
                        "GFX timeout ib1_base={:#x} raw_size={:#x} pfp_headers={:x?}",
                        snapshot.base, snapshot.raw_size, snapshot.pfp_headers
                    ));
                    log(LOG_WARNING, format_args!("GFX timeout me_headers={:x?}", snapshot.me_headers));
                }
            }
            log(
                LOG_WARNING,
                format_args!(
                    "GFX timeout fence={:?} submitted={} rptr={:?} wptr={:?} software_wptr={}",
                    ring.fence.read_seq(&mut hw),
                    ring.fence.sync_seq(),
                    read_vram64(&mut hw, ring.rptr_vram),
                    read_vram64(&mut hw, ring.wptr_vram),
                    ring.wptr
                ),
            );
        }
        if ring.funcs.ring_type == RingType::Compute {
            use slate_xtx::regs::gc_11_0_0::{cp_hqd_ib_control as control, cp_hqd_ib_rptr as rptr};
            let p = ring.place;
            match coredump::compute_ib_registers(&mut hw, p) {
                Ok([lo, hi, read, ctl, vmid]) => log(
                    LOG_WARNING,
                    format_args!(
                        "compute HQD {}.{}.{} base48={:#x} consumed_dw={} size_dw={} processing={} raw_vmid={:#x}",
                        p.me,
                        p.pipe,
                        p.queue,
                        (u64::from(hi & 0xffff) << 32) | u64::from(lo & !3),
                        rptr::CONSUMED_OFFSET.get(read),
                        control::IB_SIZE.get(ctl),
                        control::PROCESSING_IB.get(ctl),
                        vmid,
                    ),
                ),
                Err(err) => log(LOG_WARNING, format_args!("compute HQD read failed ({:?})", err)),
            }
        }
    }

    if RECOVERY_SLOTS[index].dump_released.swap(false, Ordering::AcqRel) {
        parts.recovery.coredump.mark_freed();
    }
    let outcome = ladder::recover(
        parts.recovery,
        &mut hw,
        parts.submit,
        parts.sched,
        parts.contexts,
        &mut objects,
        &mut ops,
        source,
        &mut |_| {},
    );

    // Rearm the IRQ header sample for the next independent incident.
    parts.recovery.coredump.gfx_headers_attempted = false;
    parts.recovery.coredump.gfx_headers = None;

    (outcome, ops.need_memory_restore)
}

/// Lightweight Hardware + GpuMemory view for the recovery ladder without aliasing ProbedDevice.
struct RecoveryHardware<'a> {
    bridge: &'a mut KernelProbe,
    map: &'a slate_xtx::device::discovery::IpMap,
    registers: u64,
    vram: u64,
    doorbells: u64,
    vram_start: u64,
    /// The host pool behind the tagged offsets of writeback slots and IH rings.
    host: Option<slate_xtx::submit::host::HostView>,
}

impl Hardware for RecoveryHardware<'_> {
    fn ip_map(&self) -> &slate_xtx::device::discovery::IpMap {
        self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        self.bridge.mmio_read32(self.registers, dword)
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        self.bridge.mmio_write32(self.registers, dword, value)
    }

    fn delay_us(&mut self, microseconds: u32) {
        // SAFETY: kernel delay.
        unsafe { crate::slate_xtx_bridge_delay_us(microseconds) };
    }

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.bridge.mmio_fill64(self.vram, offset, value, count)
    }
}

impl RecoveryHardware<'_> {
    fn host(&self, offset: u64) -> Option<(slate_xtx::submit::host::HostView, u64)> {
        self.host.zip(slate_xtx::submit::host::host_offset(offset))
    }
}

impl GpuMemory for RecoveryHardware<'_> {
    fn reserve_vram(&mut self, _size: u64, _align: u64) -> Result<u64> {
        Err(Error::Busy)
    }

    fn reserve_host(&mut self, _size: u64, _align: u64) -> Result<u64> {
        Err(Error::Busy)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        match self.host(offset) {
            Some((host, offset)) => host.write(&mut self.bridge.objects(), offset, bytes),
            None => self.bridge.mmio_write_bytes(self.vram, offset, bytes),
        }
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        match self.host(offset) {
            Some((host, offset)) => host.read(&mut self.bridge.objects(), offset, bytes),
            None => self.bridge.mmio_read_bytes(self.vram, offset, bytes),
        }
    }

    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        match self.host(offset) {
            Some((host, offset)) => host.fill64(&mut self.bridge.objects(), offset, value, count),
            None => self.bridge.mmio_fill64(self.vram, offset, value, count),
        }
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        match self.host(offset) {
            Some((host, offset)) => host.gpu_address(offset),
            None => self.vram_start + offset,
        }
    }

    fn write_doorbell32(&mut self, index: u32, value: u32) -> Result<()> {
        self.bridge.doorbell_write(self.doorbells, index, value as u64, false)
    }

    fn write_doorbell64(&mut self, index: u32, value: u64) -> Result<()> {
        self.bridge.doorbell_write(self.doorbells, index, value, true)
    }
}

const MEC_PIPES: usize = 4;
const MEC_QUEUES: usize = 8;
/// CP_MQD_BASE_ADDR (0x1fa9) through CP_HQD_GFX_STATUS's neighbourhood (0x1fff): the HQD
/// registers kgd_gfx_v11_hqd_dump reads, dumped raw for the first active user queues.
const HQD_FIRST_REG: u32 = 0x1fa9;
const HQD_FULL_REGS: usize = 0x2000 - 0x1fa9;
/// Static rather than on the stack: the report runs under the ioctl stack budget. Written
/// and read under the device lock.
static HQD_FULL: [core::sync::atomic::AtomicU32; HQD_FULL_REGS] =
    [const { core::sync::atomic::AtomicU32::new(0) }; HQD_FULL_REGS];

/// CP_HQD_ACTIVE, VMID, PQ_DOORBELL_CONTROL, PQ_BASE, PQ_RPTR and PQ_WPTR_LO of each MEC1
/// queue slot, read under GRBM select as kgd_gfx_v11_hqd_dump does; device held.
fn read_mec_hqds(
    bridge: &mut crate::KernelProbe,
    device: &mut ProbedDevice,
    full_slot: &mut usize,
) -> [[u32; 6]; MEC_PIPES * MEC_QUEUES + 2] {
    use slate_xtx::regs::gc_11_0_0 as gc;
    let mut hqds = [[0u32; 6]; MEC_PIPES * MEC_QUEUES + 2];
    let _ = with_submission(bridge, device, |hw, _, _, _, _| {
        for (slot, hqd) in hqds[..MEC_PIPES * MEC_QUEUES].iter_mut().enumerate() {
            if slate_xtx::ip::soc21::grbm_select(hw, 1, (slot / MEC_QUEUES) as u32, (slot % MEC_QUEUES) as u32, 0)
                .is_err()
            {
                break;
            }
            for (value, reg) in hqd.iter_mut().zip([
                gc::CP_HQD_ACTIVE,
                gc::CP_HQD_VMID,
                gc::CP_HQD_PQ_DOORBELL_CONTROL,
                gc::CP_HQD_PQ_BASE,
                gc::CP_HQD_PQ_RPTR,
                gc::CP_HQD_PQ_WPTR_LO,
            ]) {
                *value = hw.read(reg).unwrap_or(u32::MAX);
            }
            // The whole HQD register block of an active user (VMID != 0) queue, a stuck one first.
            // A queue with unread packets wins over an idle one.
            let stuck = hqd[4] != hqd[5];
            if hqd[0] & 1 != 0 && hqd[1] != 0 && (*full_slot == usize::MAX || stuck) {
                *full_slot = slot;
                for (index, value) in HQD_FULL.iter().enumerate() {
                    value.store(
                        hw.read(slate_xtx::regs::Reg::new(
                            slate_xtx::device::discovery::GC_HWID,
                            HQD_FIRST_REG + index as u32,
                            0,
                        ))
                        .unwrap_or(u32::MAX),
                        Ordering::Relaxed,
                    );
                }
            }
        }
        let _ = slate_xtx::ip::soc21::grbm_select(hw, 0, 0, 0, 0);
        // The GFX hub's fault state and VMID 8's context (the first user VMID).
        let ctx8 = |reg: slate_xtx::regs::Reg, step: u32| {
            slate_xtx::regs::Reg::new(reg.hw_id, reg.offset + step, reg.base_index)
        };
        hqds[MEC_PIPES * MEC_QUEUES + 1] = [
            u32::MAX,
            hw.read(gc::GRBM_STATUS).unwrap_or(u32::MAX),
            hw.read(gc::GRBM_STATUS2).unwrap_or(u32::MAX),
            hw.read(gc::CP_CPC_STATUS).unwrap_or(u32::MAX),
            hw.read(gc::CP_CPC_BUSY_STAT).unwrap_or(u32::MAX),
            // SPI_CSQ_WF_ACTIVE_STATUS: compute waves in flight per queue.
            hw.read(slate_xtx::regs::Reg::new(slate_xtx::device::discovery::GC_HWID, 0x127b, 0)).unwrap_or(u32::MAX),
        ];
        hqds[MEC_PIPES * MEC_QUEUES] = [
            u32::MAX,
            hw.read(gc::GCVM_L2_PROTECTION_FAULT_STATUS).unwrap_or(u32::MAX),
            // GCVM_L2_PROTECTION_FAULT_ADDR_LO32 (page address >> 12) in place of FAULT_CNTL.
            hw.read(ctx8(gc::GCVM_L2_PROTECTION_FAULT_STATUS, 1)).unwrap_or(u32::MAX),
            hw.read(ctx8(gc::GCVM_CONTEXT0_CNTL, 8)).unwrap_or(u32::MAX),
            hw.read(ctx8(gc::GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32, 16)).unwrap_or(u32::MAX),
            hw.read(ctx8(gc::GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32, 17)).unwrap_or(u32::MAX),
        ];
    });
    hqds
}

/// Formats the debugfs recovery report for the first bound device.
#[inline(never)]
pub fn report(bytes: &mut [u8]) -> usize {
    for (index, allocations) in GENERAL_ALLOCATIONS.iter().enumerate() {
        let written = with_device(index, |bridge, device| {
            let mut full_slot = usize::MAX;
            let hqds = read_mec_hqds(bridge, device, &mut full_slot);
            crate::objects::format_report(bytes, |out| {
                ladder::write_report(out, &device.recovery, &device.sched.timeouts, &device.contexts.counters)?;
                // kgd_gfx_v11_hqd_dump's registers for every active MEC1 queue (KFD's hqds).
                let vm = hqds[MEC_PIPES * MEC_QUEUES];
                let gfx = hqds[MEC_PIPES * MEC_QUEUES + 1];
                writeln!(
                    out,
                    "gc: grbm={:#x} grbm2={:#x} cpc_status={:#x} cpc_busy={:#x} csq_wf_active={:#x}",
                    gfx[1], gfx[2], gfx[3], gfx[4], gfx[5]
                )?;
                writeln!(
                    out,
                    "gcvm: fault_status={:#x} fault_page={:#x} ctx8_cntl={:#x} ctx8_pt_base={:#x}:{:#x}",
                    vm[1], vm[2], vm[3], vm[5], vm[4]
                )?;
                for (slot, hqd) in hqds[..MEC_PIPES * MEC_QUEUES].iter().enumerate().filter(|(_, hqd)| hqd[0] & 1 != 0)
                {
                    writeln!(
                        out,
                        "hqd mec1 pipe {} queue {}: vmid={} doorbell={:#x} base={:#x} rptr={:#x} wptr={:#x}",
                        slot / MEC_QUEUES,
                        slot % MEC_QUEUES,
                        hqd[1],
                        hqd[2],
                        hqd[3],
                        hqd[4],
                        hqd[5]
                    )?;
                }
                if full_slot != usize::MAX {
                    write!(
                        out,
                        "hqd regs pipe {} queue {} from {:#x}:",
                        full_slot / MEC_QUEUES,
                        full_slot % MEC_QUEUES,
                        HQD_FIRST_REG
                    )?;
                    for value in HQD_FULL.iter() {
                        write!(out, " {:x}", value.load(Ordering::Relaxed))?;
                    }
                    writeln!(out)?;
                }
                writeln!(out, "general_allocations_during_recovery: {}", allocations.load(Ordering::Relaxed))?;
                // Interrupt and scheduler progress: processed fence vectors, and per ring
                // the sequence the driver has seen against the one it emitted.
                let stats = &device.irq_stats;
                writeln!(
                    out,
                    "irq: fences={} faults={} unhandled={} vm_faults={} pending_jobs={} ib_pool_pieces={} last_unhandled={:x?}",
                    stats.fences,
                    stats.faults,
                    stats.unhandled,
                    stats.vm_faults,
                    device.sched.pending_jobs(),
                    device.submit.ib_pool.in_use(),
                    stats.last_unhandled
                )?;
                for ring in 0..slate_xtx::submit::state::NUM_RINGS {
                    if let Some(state) = device.submit.ring(ring).filter(|state| state.fence.is_initialized()) {
                        writeln!(
                            out,
                            "ring {} {}: observed={:#x} emitted={:#x}",
                            ring,
                            state.name,
                            state.fence.observed_seq(),
                            state.fence.sync_seq()
                        )?;
                    }
                }
                Ok(())
            })
        });
        if let Some(len) = written {
            return len;
        }
    }

    crate::objects::format_report(bytes, |out| core::fmt::Write::write_str(out, "no bound device\n"))
}
