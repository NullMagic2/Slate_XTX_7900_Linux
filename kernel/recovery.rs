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
const PENDING_NONE: u8 = 0;
const PENDING_WATCHDOG: u8 = 1;
const PENDING_CP_FAULT: u8 = 2;
const PENDING_RAS: u8 = 3;
const PENDING_MANUAL: u8 = 4;
const PENDING_USERQ: u8 = 5;
const PENDING_KFD_QUEUE: u8 = 6;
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
    memory_restore_pending: AtomicBool,
    pending_kind: AtomicU8,
    pending_cp_fault: UnsafeCell<Option<Fault>>,
    pending_ras: UnsafeCell<Option<RasFault>>,
    /// Fault injection: the next Mode1 goes through the PSP, and the writeback slot an
    /// injected hang polls, freed after the recovery that cleared it.
    force_psp: AtomicBool,
    injected_slot: AtomicU32,
    /// The user queue whose hang MES could not reset, or the doorbell of the KFD queue
    /// MES would not take off, and its owner (M12, RC16, M15).
    pending_userq_queue: AtomicU32,
    pending_userq_pid: AtomicU64,
    /// Result of the last recovery the work ran: 0 or a negative errno (reset_res).
    last_result: AtomicI32,
    coredump_staging: UnsafeCell<[u8; COREDUMP_MAX_BYTES]>,
}

// SAFETY: timer is owned across attach/detach; pending_* and coredump_staging are
// serialised by pending_kind / the device lock. Atomics are safe from IRQ/timer/ioctl.
unsafe impl Sync for RecoverySlot {}

static RECOVERY_SLOTS: [RecoverySlot; MAX_DEVICES] = [const {
    RecoverySlot {
        timer: UnsafeCell::new(None),
        armed_deadline_ms: AtomicU64::new(0),
        attached: AtomicBool::new(false),
        device_lost: AtomicBool::new(false),
        cpu_revoked: AtomicBool::new(false),
        memory_restore_pending: AtomicBool::new(false),
        pending_kind: AtomicU8::new(PENDING_NONE),
        pending_cp_fault: UnsafeCell::new(None),
        pending_ras: UnsafeCell::new(None),
        force_psp: AtomicBool::new(false),
        injected_slot: AtomicU32::new(NO_INJECTED_SLOT),
        pending_userq_queue: AtomicU32::new(0),
        pending_userq_pid: AtomicU64::new(0),
        last_result: AtomicI32::new(0),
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

/// Takes and clears the post-reset VRAM-loss memory-restore flag for memory_work.
pub fn take_memory_restore_pending(index: usize) -> bool {
    RECOVERY_SLOTS.get(index).is_some_and(|slot| slot.memory_restore_pending.swap(false, Ordering::AcqRel))
}

/// Watchdog timer callback (softirq): queues recovery work without taking any lock.
fn watchdog_timer_cb(cookie: u64) -> bool {
    if let Some(index) = index_of(cookie) {
        // The work this queues arms the timer again under the device lock.
        RECOVERY_SLOTS[index].armed_deadline_ms.store(0, Ordering::Release);
        let _ = RECOVERY_SLOTS[index].pending_kind.compare_exchange(
            PENDING_NONE,
            PENDING_WATCHDOG,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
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
    if let Some(slot) = RECOVERY_SLOTS.get(index) {
        if slot.device_lost.load(Ordering::Acquire) {
            return;
        }
        if slot
            .pending_kind
            .compare_exchange(PENDING_NONE, PENDING_CP_FAULT, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            // SAFETY: compare_exchange gave exclusive write access until work consumes it.
            unsafe { *slot.pending_cp_fault.get() = Some(fault) };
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
    }).and_then(|capture| capture);
    match result {
        Ok(s) => {
            log(LOG_WARNING, format_args!(
                "GFX fault snapshot {}.{}.{} ib1_base={:#x} raw_size={:#x} pfp_headers={:x?}",
                place.me, place.pipe, place.queue, s.base, s.raw_size, s.pfp_headers
            ));
            log(LOG_WARNING, format_args!(
                "GFX fault snapshot {}.{}.{} me_headers={:x?}", place.me, place.pipe, place.queue, s.me_headers
            ));
        }
        Err(err) => log(LOG_WARNING, format_args!("GFX fault snapshot unavailable ({:?})", err)),
    }
}

/// Schedules RAS-driven full recovery for a fatal RLC GC FED or DF ECC interrupt (IQ06).
pub fn schedule_ras_reset(index: usize, ras: RasFault) {
    if let Some(slot) = RECOVERY_SLOTS.get(index) {
        if slot.device_lost.load(Ordering::Acquire) {
            return;
        }
        // Fatal RAS preempts a pending watchdog check.
        let prev = slot.pending_kind.swap(PENDING_RAS, Ordering::AcqRel);
        if prev != PENDING_RAS {
            // SAFETY: swap to PENDING_RAS grants write ownership of pending_ras.
            unsafe { *slot.pending_ras.get() = Some(ras) };
        }
        queue_recovery_work(index);
    }
}

/// amdgpu_userq_mgr_reset_work: a user queue MES could not reset, or a queue MES would
/// not unmap, asks for a full reset with source USERQ (RC16).
pub fn request_userq_reset(index: usize, queue_id: u32, owner_pid: u64) {
    if let Some(slot) = RECOVERY_SLOTS.get(index) {
        if slot.device_lost.load(Ordering::Acquire) {
            return;
        }
        if slot.pending_kind.compare_exchange(PENDING_NONE, PENDING_USERQ, Ordering::AcqRel, Ordering::Relaxed).is_ok()
        {
            slot.pending_userq_queue.store(queue_id, Ordering::Release);
            slot.pending_userq_pid.store(owner_pid, Ordering::Release);
            queue_recovery_work(index);
        }
    }
}

/// reset_queues_mes: a KFD queue MES would not take off (remove_queue_mes failing); the
/// recovery work resets the queues MES finds hung, or the GPU when the firmware cannot.
pub fn request_kfd_queue_reset(index: usize, doorbell: u32, owner_pid: u64) {
    if let Some(slot) = RECOVERY_SLOTS.get(index) {
        if slot.device_lost.load(Ordering::Acquire) {
            return;
        }
        let claimed =
            slot.pending_kind.compare_exchange(PENDING_NONE, PENDING_KFD_QUEUE, Ordering::AcqRel, Ordering::Relaxed);
        if claimed.is_ok() {
            slot.pending_userq_queue.store(doorbell, Ordering::Release);
            slot.pending_userq_pid.store(owner_pid, Ordering::Release);
            queue_recovery_work(index);
        }
    }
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
    slot.memory_restore_pending.store(false, Ordering::Release);
    slot.pending_kind.store(PENDING_NONE, Ordering::Release);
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
        *slot.pending_cp_fault.get() = None;
        *slot.pending_ras.get() = None;
    }
    slot.pending_kind.store(PENDING_NONE, Ordering::Release);
    slot.device_lost.store(false, Ordering::Release);
    slot.cpu_revoked.store(false, Ordering::Release);
    slot.memory_restore_pending.store(false, Ordering::Release);
}

/// Called by recovery_bridge.c when devcoredump frees a snapshot so new ones can capture.
pub fn coredump_freed(cookie: u64) {
    if let Some(index) = index_of(cookie) {
        let _ = with_device(index, |_, device| device.recovery.coredump.mark_freed());
    }
}

/// RecoveryOps adapter for a bound kernel device. The IP blocks are borrowed apart from
/// the state the ladder holds, so its halt and re-init states run the real lifecycle.
struct KernelRecoveryOps<'a> {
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

    fn consume_coredump_grant(&mut self, grant: CoredumpGrant) {
        crate::reserve::consume_coredump_grant(self.index, grant);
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
        let written = match coredump::capture_snapshot(hw, s, state, header, "", staging) {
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
        RECOVERY_SLOTS[self.index].cpu_revoked.store(false, Ordering::Release);
    }

    fn send_wedged(&mut self, needs_rebind: bool, guilty_pid: u64) {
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

    let kind = slot.pending_kind.swap(PENDING_NONE, Ordering::AcqRel);
    let cp_fault = if kind == PENDING_CP_FAULT {
        // SAFETY: pending_kind transitioned away from PENDING_CP_FAULT.
        unsafe { (*slot.pending_cp_fault.get()).take() }
    } else {
        None
    };
    let ras_fault = if kind == PENDING_RAS {
        // SAFETY: pending_kind transitioned away from PENDING_RAS.
        unsafe { (*slot.pending_ras.get()).take() }
    } else {
        None
    };

    // SAFETY: reads the current task's tgid.
    RECOVERY_WORKER[index].store(unsafe { crate::slate_xtx_bridge_current_tgid() }, Ordering::Relaxed);
    let need_restore = with_device(index, |bridge, device| {
        run_recovery_locked(index, cookie, bridge, device, kind, cp_fault, ras_fault)
    })
    .unwrap_or(false);
    RECOVERY_WORKER[index].store(0, Ordering::Relaxed);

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

    // Hand page-table rebuild and pinned-VRAM restore to memory_work so it runs outside
    // the device lock and off the recovery work's stack (keeps lock order and <10 KiB).
    if need_restore {
        slot.memory_restore_pending.store(true, Ordering::Release);
        // SAFETY: index is a valid device slot.
        unsafe { crate::slate_xtx_bridge_memory_work_queue(index as u32) };
    }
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
fn log_pending_ibs(device: &ProbedDevice, job: &slate_xtx::submit::sched::TimedOutJob) {
    for (i, ib) in device.sched.job_ibs(job.slot).iter().enumerate() {
        log(
            LOG_WARNING,
            format_args!(
                "GPU timeout ring={} seq={} vmid={} ib[{}] va={:#x} dw={} flags={:#x}",
                job.ring, job.hw_seq, device.sched.job_vmid(job.slot), i, ib.gpu_address, ib.length_dw, ib.flags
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
    kind: u8,
    cp_fault: Option<Fault>,
    ras_fault: Option<RasFault>,
) -> bool {
    if device.recovery.device_lost {
        return false;
    }

    // First poll fences so a job that just completed is retired rather than timed out.
    let _ = service_jobs(bridge, device, &mut |_| {});

    let source = if let Some(ras) = ras_fault {
        ResetSource::Ras(ras)
    } else if let Some(fault) = cp_fault {
        ResetSource::CpFault { ring: fault.ring, fault }
    } else if kind == PENDING_MANUAL {
        ResetSource::Manual
    } else if kind == PENDING_USERQ {
        let slot = &RECOVERY_SLOTS[index];
        ResetSource::UserQueue {
            queue_id: slot.pending_userq_queue.load(Ordering::Acquire),
            owner_pid: slot.pending_userq_pid.load(Ordering::Acquire),
        }
    } else if kind == PENDING_KFD_QUEUE {
        let slot = &RECOVERY_SLOTS[index];
        ResetSource::KfdQueue {
            doorbell: slot.pending_userq_queue.load(Ordering::Acquire),
            owner_pid: slot.pending_userq_pid.load(Ordering::Acquire),
        }
    } else if kind == PENDING_WATCHDOG {
        // SAFETY: reads monotonic clock.
        let now_ms = unsafe { slate_xtx_bridge_monotonic_ms() };
        match device.sched.find_timed_out(&device.submit, now_ms) {
            Some(job) => {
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
    } else {
        refresh_watchdog_locked(index, device);
        return false;
    };

    log(LOG_WARNING, format_args!("GPU recovery started: {:?}", source));

    // A fatal ECC error: the UMC error addresses are read before Mode1 clears them (OB03).
    if ras_fault.is_some() {
        crate::observe::before_ras_reset(index, bridge, device);
    }

    let force_psp = RECOVERY_SLOTS[index].force_psp.swap(false, Ordering::AcqRel);
    // GFX stays powered while the ladder dumps and resets it, as gfx_v11_ip_dump holds a
    // GFXOFF request (M09 PM03); the release afterwards re-arms the delayed enable.
    let _ = slate_xtx::device::probe::gfxoff_control(bridge, device, false);
    let (result, need_memory_restore) = run_ladder_on_device(index, cookie, bridge, device, source, force_psp);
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
        }
        Ok(ladder::ResetOutcome::FullReset { method, vram_lost }) => {
            log(LOG_WARNING, format_args!("full Mode1 reset ok ({:?}, vram_lost={})", method, vram_lost));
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
    need_memory_restore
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
    let _ = slot.pending_kind.compare_exchange(PENDING_NONE, PENDING_MANUAL, Ordering::AcqRel, Ordering::Relaxed);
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
            slot.force_psp.store(command == Injection::ResetThroughPsp, Ordering::Release);
            slot.pending_kind
                .compare_exchange(PENDING_NONE, PENDING_MANUAL, Ordering::AcqRel, Ordering::Relaxed)
                .map_err(|_| Error::Busy)?;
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
                    log(LOG_WARNING, format_args!(
                        "CP recovery ring={} seq={} vmid={} page directory expected={:#x} hardware={:x?}",
                        job.ring, job.hw_seq, vmid, expected, actual
                    ));
                }
            }
        }
        if ring.funcs.ring_type == RingType::Compute {
            use slate_xtx::regs::gc_11_0_0::{cp_hqd_ib_control as control, cp_hqd_ib_rptr as rptr};
            let p = ring.place;
            match coredump::compute_ib_registers(&mut hw, p) {
                Ok([lo, hi, read, ctl, vmid]) => log(LOG_WARNING, format_args!(
                    "compute HQD {}.{}.{} base48={:#x} consumed_dw={} size_dw={} processing={} raw_vmid={:#x}",
                    p.me, p.pipe, p.queue, (u64::from(hi & 0xffff) << 32) | u64::from(lo & !3),
                    rptr::CONSUMED_OFFSET.get(read), control::IB_SIZE.get(ctl), control::PROCESSING_IB.get(ctl), vmid,
                )),
                Err(err) => log(LOG_WARNING, format_args!("compute HQD read failed ({:?})", err)),
            }
        }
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

    // If coredump was submitted, mark its reserve pages consumed so refill replaces them.
    if parts.recovery.coredump.active {
        // SAFETY: refill runs asynchronously on memory work.
        unsafe { crate::slate_xtx_bridge_memory_work_queue(index as u32) };
    }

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
static HQD_FULL: [core::sync::atomic::AtomicU32; HQD_FULL_REGS] = [const { core::sync::atomic::AtomicU32::new(0) }; HQD_FULL_REGS];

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
            if slate_xtx::ip::soc21::grbm_select(hw, 1, (slot / MEC_QUEUES) as u32, (slot % MEC_QUEUES) as u32, 0).is_err() {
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
                        hw.read(slate_xtx::regs::Reg::new(slate_xtx::device::discovery::GC_HWID, HQD_FIRST_REG + index as u32, 0))
                            .unwrap_or(u32::MAX),
                        Ordering::Relaxed,
                    );
                }
            }
        }
        let _ = slate_xtx::ip::soc21::grbm_select(hw, 0, 0, 0, 0);
        // The GFX hub's fault state and VMID 8's context (the first user VMID).
        let ctx8 = |reg: slate_xtx::regs::Reg, step: u32| slate_xtx::regs::Reg::new(reg.hw_id, reg.offset + step, reg.base_index);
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
                for (slot, hqd) in hqds[..MEC_PIPES * MEC_QUEUES].iter().enumerate().filter(|(_, hqd)| hqd[0] & 1 != 0) {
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
                    write!(out, "hqd regs pipe {} queue {} from {:#x}:", full_slot / MEC_QUEUES, full_slot % MEC_QUEUES, HQD_FIRST_REG)?;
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
