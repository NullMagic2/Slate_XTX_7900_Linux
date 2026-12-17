//! Module: slate_xtx_kernel::power
//! Purpose: kernel side of M09: the power sysfs files, hwmon, the GFXOFF delayed work,
//! system suspend and resume, runtime PM through BACO, and the power debugfs report.
//! Created: 2026-12-09
//! Ported from: amdgpu_pm.c (sysfs and hwmon plumbing), amdgpu_drv.c (dev_pm_ops) and
//! amdgpu_device.c amdgpu_device_suspend and amdgpu_device_resume, Linux 7.4-rc6.
//! Architecture: every decision is in slate_xtx::power and device::probe; this layer
//! takes the device lock (after the memory lock, never inside it), calls them, and
//! hands results to kernel/power_bridge.c. Visibility is decided at attach.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use slate_xtx::device::probe::{self, ProbedDevice};
use slate_xtx::error::{Error, Result};
use slate_xtx::owners::{BridgeObject, OwnerKind};
use slate_xtx::power::runpm::{runtime_checks, RunpmFacts, RunpmMode, RUNPM_AUTOSUSPEND_DELAY_MS};
use slate_xtx::power::sensors::HwmonAttr;
use slate_xtx::power::PowerSysfsAttr;

use crate::{
    log, slate_xtx_bridge_hwmon_register, slate_xtx_bridge_hwmon_unregister, slate_xtx_bridge_power_sysfs_add,
    slate_xtx_bridge_power_sysfs_remove, slate_xtx_bridge_power_work_cancel, slate_xtx_bridge_power_work_schedule,
    slate_xtx_bridge_runpm_fini, slate_xtx_bridge_runpm_get, slate_xtx_bridge_runpm_init, slate_xtx_bridge_runpm_put,
    with_device, KernelProbe, LOG_INFO, LOG_WARNING, MAX_DEVICES,
};

/// Bits of PowerSysfsAttr numbers a slot shows; at most 32 files.
const SYSFS_ATTR_LIMIT: u32 = 32;

struct PowerSlot {
    hwmon: UnsafeCell<Option<BridgeObject>>,
    attached: AtomicBool,
    pdev: AtomicU64,
    /// Visible power sysfs files and hwmon fan files, decided at attach.
    visible: AtomicU32,
    no_fan: AtomicBool,
    sysfs_added: AtomicBool,
    runpm: AtomicBool,
    runpm_ready: AtomicBool,
    display_pm_held: AtomicBool,
    runpm_param: AtomicU32,
    /// The device sits in BACO between runtime_suspend and runtime_resume.
    runtime_suspended: AtomicBool,
    /// adev->in_s3 while system resume runs.
    resuming_s3: AtomicBool,
    display_state: AtomicU32,
    user_queues: AtomicBool,
}

// SAFETY: hwmon is written only in attach and detach, which the probe and remove paths
// serialise for the slot; every other field is atomic.
unsafe impl Sync for PowerSlot {}

static SLOTS: [PowerSlot; MAX_DEVICES] = [const {
    PowerSlot {
        hwmon: UnsafeCell::new(None),
        attached: AtomicBool::new(false),
        pdev: AtomicU64::new(0),
        visible: AtomicU32::new(0),
        no_fan: AtomicBool::new(false),
        sysfs_added: AtomicBool::new(false),
        runpm: AtomicBool::new(false),
        runpm_ready: AtomicBool::new(false),
        display_pm_held: AtomicBool::new(false),
        runpm_param: AtomicU32::new(0),
        runtime_suspended: AtomicBool::new(false),
        resuming_s3: AtomicBool::new(false),
        display_state: AtomicU32::new(0),
        user_queues: AtomicBool::new(false),
    }
}; MAX_DEVICES];

use crate::slot_index as index_of;

fn index_of_pdev(pdev: u64) -> Option<usize> {
    SLOTS.iter().position(|slot| pdev != 0 && slot.pdev.load(Ordering::Acquire) == pdev)
}

/// PCI device pointer for a bound device slot (0 if unattached).
pub(crate) fn pdev_of(index: usize) -> u64 {
    SLOTS.get(index).map_or(0, |slot| slot.pdev.load(Ordering::Acquire))
}

/// adev->in_s3 for KernelProbe::resuming_from_s3.
pub(crate) fn resuming_from_s3(pdev: u64) -> bool {
    index_of_pdev(pdev).is_some_and(|index| SLOTS[index].resuming_s3.load(Ordering::Acquire))
}

fn release_hwmon(kind: OwnerKind, handle: u64) {
    if kind == OwnerKind::HwmonDevice {
        // SAFETY: handle came from slate_xtx_bridge_hwmon_register and is released once.
        unsafe { slate_xtx_bridge_hwmon_unregister(handle) };
    } else {
        crate::release(kind, handle);
    }
}

fn schedule_power_work(index: usize, delay_ms: u64) {
    // SAFETY: the slot's own delayed work; detach cancels it.
    unsafe { slate_xtx_bridge_power_work_schedule(index as u32, delay_ms) };
}

pub(crate) fn arm_power_work_locked(index: usize, device: &mut ProbedDevice, now_ms: u64) {
    if let Some(delay_ms) = probe::next_power_work_delay_ms(device, now_ms) {
        schedule_power_work(index, delay_ms);
    }
}

/// After probe bound the slot: the sysfs group and hwmon with the visibility the SMU
/// reported, runtime PM when BACO is usable, and the first GFXOFF delay.
pub(crate) fn attach(index: usize, cookie: u64, pdev: u64, device: &mut ProbedDevice) -> RunpmMode {
    let slot = &SLOTS[index];
    slot.pdev.store(pdev, Ordering::Release);
    slot.runtime_suspended.store(false, Ordering::Relaxed);

    let manager = &mut device.smu.manager;
    let mut visible = 0u32;
    for number in 0..SYSFS_ATTR_LIMIT {
        if PowerSysfsAttr::from_u32(number).is_ok_and(|attr| manager.sysfs_visible(attr)) {
            visible |= 1 << number;
        }
    }
    slot.visible.store(visible, Ordering::Release);
    slot.no_fan.store(manager.info.no_fan(), Ordering::Release);
    slot.attached.store(true, Ordering::Release);

    // SAFETY: pdev is the live pci_dev; the cookie identifies this slot to the callbacks.
    let added = unsafe { slate_xtx_bridge_power_sysfs_add(pdev, cookie) };
    slot.sysfs_added.store(added == 0, Ordering::Release);
    if added != 0 {
        log(LOG_WARNING, format_args!("power sysfs files not created ({})", added));
    }

    let mut handle = 0;
    // SAFETY: as above; handle is a local the bridge fills.
    let registered = unsafe { slate_xtx_bridge_hwmon_register(pdev, cookie, &mut handle) };
    if registered == 0 && handle != 0 {
        // SAFETY: attach owns the slot's hwmon cell until detach.
        unsafe { *slot.hwmon.get() = Some(BridgeObject::adopt(OwnerKind::HwmonDevice, handle, release_hwmon)) };
    } else {
        log(LOG_WARNING, format_args!("hwmon not registered ({})", registered));
    }

    let mode = manager.detect_runpm_mode(false);
    slot.runpm_param.store(manager.params.runpm as u32, Ordering::Relaxed);
    // First opens must take their own usage reference even while probe holds its reference.
    slot.runpm.store(mode != RunpmMode::None, Ordering::Release);

    // SAFETY: reads the monotonic millisecond clock.
    let now_ms = unsafe { crate::slate_xtx_bridge_monotonic_ms() };
    arm_power_work_locked(index, device, now_ms);
    mode
}

/// Drop the probe usage reference only after the device is published. A failed
/// probe still owns that reference, so detach has no runtime-PM setup to undo.
pub(crate) fn finish_probe(index: usize, pdev: u64, mode: RunpmMode, published: bool) {
    if !published {
        SLOTS[index].runpm.store(false, Ordering::Release);
    } else if mode != RunpmMode::None {
        // SAFETY: the bound PCI device and its driver data remain live.
        unsafe { slate_xtx_bridge_runpm_init(pdev, RUNPM_AUTOSUSPEND_DELAY_MS) };
        SLOTS[index].runpm_ready.store(true, Ordering::Release);
        sync_display_pm(index);
        log(LOG_INFO, format_args!("using {} for runtime pm", mode.as_str()));
    }
}

/// Keeps one runtime-PM usage reference held while any display CRTC is active so
/// per-ioctl get/put stays on the lockless usage_count > 1 fast path instead of
/// dropping to zero and re-arming autosuspend on every CS ioctl.
fn sync_display_pm(index: usize) {
    let Some(slot) = SLOTS.get(index) else {
        return;
    };
    if !slot.runpm.load(Ordering::Acquire) || !slot.runpm_ready.load(Ordering::Acquire) {
        return;
    }
    let pdev = slot.pdev.load(Ordering::Acquire);
    if pdev == 0 {
        return;
    }
    let active = (slot.display_state.load(Ordering::Acquire) & 2) != 0;
    if active {
        if slot.display_pm_held.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            // SAFETY: process context; pdev is live until detach drops runpm_ready.
            if unsafe { slate_xtx_bridge_runpm_get(pdev) } < 0 {
                slot.display_pm_held.store(false, Ordering::Release);
            }
        }
    } else if slot.display_pm_held.compare_exchange(true, false, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
        // SAFETY: paired with the get taken above.
        unsafe { slate_xtx_bridge_runpm_put(pdev) };
    }
}

/// Before remove takes the device lock: runtime PM is held awake, the GFXOFF work is
/// cancelled, and the files go before the device they read.
pub(crate) fn detach(index: usize) {
    let Some(slot) = SLOTS.get(index) else {
        return;
    };
    if !slot.attached.swap(false, Ordering::AcqRel) {
        return;
    }
    let pdev = slot.pdev.load(Ordering::Acquire);

    slot.runpm_ready.store(false, Ordering::Release);
    if slot.display_pm_held.swap(false, Ordering::AcqRel) {
        // SAFETY: releases the display usage ref before runpm_fini forbids runtime PM.
        unsafe { slate_xtx_bridge_runpm_put(pdev) };
    }
    if slot.runpm.swap(false, Ordering::AcqRel) {
        // SAFETY: pdev is live until remove returns; this resumes the device first.
        unsafe { slate_xtx_bridge_runpm_fini(pdev) };
    }
    // SAFETY: the slot's own work; nothing schedules it once attached is false.
    unsafe { slate_xtx_bridge_power_work_cancel(index as u32) };
    if slot.sysfs_added.swap(false, Ordering::AcqRel) {
        // SAFETY: the group was added at attach on this device.
        unsafe { slate_xtx_bridge_power_sysfs_remove(pdev) };
    }
    // SAFETY: detach owns the hwmon cell; dropping unregisters it.
    unsafe { *slot.hwmon.get() = None };
    slot.pdev.store(0, Ordering::Release);
}

/// A runtime PM usage reference held across an ioctl (amdgpu_drm_ioctl); a runtime
/// suspended device resumes before the call runs.
pub(crate) struct AwakeGuard {
    pdev: u64,
}

impl AwakeGuard {
    /// Under the device lock, pin only an already active GPU. A flag check
    /// before locking can race the entire suspend callback.
    pub(crate) fn if_active(index: usize, pdev: u64) -> Result<Option<Self>> {
        let slot = &SLOTS[index];
        if !slot.attached.load(Ordering::Acquire) || slot.runtime_suspended.load(Ordering::Acquire) {
            return Err(Error::Busy);
        }
        if !slot.runpm.load(Ordering::Acquire) {
            return Ok(None);
        }
        // SAFETY: with_device holds the bound PCI device. This nonblocking
        // PM call returns a usage reference only on a positive result.
        match unsafe { crate::slate_xtx_bridge_runpm_get_if_active(pdev) } {
            0 => Err(Error::Busy),
            error if error < 0 => Err(Error::from_errno(error as i64)),
            _ => Ok(Some(Self { pdev })),
        }
    }

    pub(crate) fn take(index: usize) -> Result<Option<AwakeGuard>> {
        let Some(slot) = SLOTS.get(index).filter(|slot| slot.runpm.load(Ordering::Acquire)) else {
            return Ok(None);
        };
        let pdev = slot.pdev.load(Ordering::Acquire);
        // SAFETY: pdev is live while the slot is attached; the bridge drops the usage
        // count again on failure.
        let status = unsafe { slate_xtx_bridge_runpm_get(pdev) };
        if status < 0 {
            return Err(Error::from_errno(status as i64));
        }
        Ok(Some(AwakeGuard { pdev }))
    }
}

impl Drop for AwakeGuard {
    fn drop(&mut self) {
        // SAFETY: drops the usage count taken in take and lets autosuspend run.
        unsafe { slate_xtx_bridge_runpm_put(self.pdev) };
    }
}

/// After interrupt service or a GFXOFF release, with the device lock held: arms
/// `power_work` only when a newly-pending GFXOFF delay does not yet have a timer
/// armed. Calling `mod_delayed_work` on every 60 Hz vblank IRQ when a deadline is
/// already armed would keep postponing GFXOFF entry indefinitely.
pub(crate) fn poll(index: usize, device: &mut ProbedDevice) {
    if !SLOTS.get(index).is_some_and(|slot| slot.attached.load(Ordering::Acquire)) {
        return;
    }
    if probe::gfxoff_delay_unarmed(device) {
        // SAFETY: reads the monotonic millisecond clock.
        let now_ms = unsafe { crate::slate_xtx_bridge_monotonic_ms() };
        arm_power_work_locked(index, device, now_ms);
    }
}

/// Sets or clears (`plan == 0`) a per-file power plan vote; called outside the memory lock.
pub(crate) fn set_app_power(index: usize, file: u32, plan: u8) -> Result<()> {
    with_device(index, |bridge, device| {
        if plan == 0 && !device.smu.manager.has_app_power_vote(file) {
            return Ok(());
        }
        let _active = AwakeGuard::if_active(index, bridge.pdev)?;
        let res = probe::set_app_power_plan(bridge, device, file, plan);
        poll(index, device);
        res
    })
    .unwrap_or(Err(Error::NoDevice))
}

/// Drops any per-file power plan vote held by `file` when the DRM fd closes.
pub(crate) fn file_close(cookie: u64, file: u32) {
    if let Some(index) = index_of(cookie) {
        let _ = set_app_power(index, file, 0);
    }
}

/// Under the device lock on a non-compositor GFX/compute submit: records frame activity
/// and wakes `power_work` on the first sustained 3D game burst.
pub(crate) fn note_gfx_activity_locked(index: usize, device: &mut ProbedDevice) {
    if !SLOTS.get(index).is_some_and(|slot| slot.attached.load(Ordering::Acquire)) {
        return;
    }
    // SAFETY: reads the monotonic millisecond clock.
    let now_ms = unsafe { crate::slate_xtx_bridge_monotonic_ms() };
    if device.smu.manager.note_gfx_activity(now_ms) {
        arm_power_work_locked(index, device, now_ms);
    }
}

/// The GFXOFF and Balanced game-boost delayed work (`slate_xtx_rust_power_work`).
pub(crate) fn work_run(index: usize) {
    if !SLOTS.get(index).is_some_and(|slot| slot.attached.load(Ordering::Acquire)) {
        return;
    }
    // SAFETY: reads the monotonic millisecond clock.
    let now_ms = unsafe { crate::slate_xtx_bridge_monotonic_ms() };
    let outcome = with_device(index, |bridge, device| {
        let Ok(_active) = AwakeGuard::if_active(index, bridge.pdev) else {
            return (Ok(false), None);
        };
        probe::service_power_work(bridge, device, now_ms)
    });
    if let Some((gfxoff_res, next_delay)) = outcome {
        if let Err(error) = gfxoff_res {
            log(LOG_WARNING, format_args!("gfxoff enable failed: {:?}", error));
        }
        if let Some(delay_ms) = next_delay {
            if SLOTS.get(index).is_some_and(|slot| slot.attached.load(Ordering::Acquire)) {
                schedule_power_work(index, delay_ms);
            }
        }
    }
}

/// True when the slot shows this power sysfs file (is_visible, no device lock).
pub(crate) fn sysfs_visible(cookie: u64, number: u32) -> bool {
    index_of(cookie).is_some_and(|index| {
        number < SYSFS_ATTR_LIMIT && SLOTS[index].visible.load(Ordering::Acquire) & 1 << number != 0
    })
}

/// True when the slot shows this hwmon attribute (fans hidden without one).
pub(crate) fn hwmon_visible(cookie: u64, number: u32) -> bool {
    let Some(index) = index_of(cookie) else {
        return false;
    };
    match HwmonAttr::from_u32(number) {
        Ok(attr) if attr.is_fan() => !SLOTS[index].no_fan.load(Ordering::Acquire),
        Ok(_) => true,
        Err(_) => false,
    }
}

/// Runs f on the device's power state, failing while runtime suspended
/// (amdgpu_pm_get_access_if_active for reads).
fn with_power<R>(
    cookie: u64,
    f: impl FnOnce(&mut crate::KernelProbe, &mut ProbedDevice, u64) -> Result<R>,
) -> Result<R> {
    let index = index_of(cookie).ok_or(Error::NoDevice)?;
    with_device(index, |bridge, device| {
        let _active = AwakeGuard::if_active(index, bridge.pdev)?;
        // SAFETY: a plain clock read.
        let now = unsafe { crate::slate_xtx_bridge_monotonic_ms() };
        f(bridge, device, now)
    })
    .unwrap_or(Err(Error::NoDevice))
}

/// A power sysfs read into buffer; returns the length or a negative errno.
pub(crate) fn show(cookie: u64, number: u32, buffer: &mut [u8]) -> i64 {
    let result = PowerSysfsAttr::from_u32(number).and_then(|attr| {
        with_power(cookie, |bridge, device, now| {
            let mut length = 0;
            let outcome = probe::with_power(bridge, device, |hw, power, _| {
                let mut failure = Ok(());
                length = crate::objects::format_report(buffer, |out| {
                    failure = power.show(hw, now, attr, out);
                    Ok(())
                });
                failure
            })?;
            outcome.map(|()| length)
        })
    });

    match result {
        Ok(length) => length as i64,
        Err(error) => error.to_errno() as i64,
    }
}

/// A power sysfs write.
pub(crate) fn store(cookie: u64, number: u32, input: &[u8]) -> i32 {
    let text = match core::str::from_utf8(input) {
        Ok(text) => text.trim_end_matches(['\n', '\0']),
        Err(_) => return Error::InvalidArgument.to_errno(),
    };
    let index = index_of(cookie);
    let result = PowerSysfsAttr::from_u32(number).and_then(|attr| {
        with_power(cookie, |bridge, device, _| {
            let res = probe::store_power_sysfs(bridge, device, attr, text);
            if let Some(index) = index {
                poll(index, device);
            }
            res
        })
    });
    result.map_or_else(|error| error.to_errno(), |()| 0)
}

/// One hwmon read.
pub(crate) fn hwmon_read(cookie: u64, number: u32, value: &mut i64) -> i32 {
    let result = HwmonAttr::from_u32(number).and_then(|attr| {
        with_power(cookie, |bridge, device, now| {
            probe::with_power(bridge, device, |hw, power, _| power.read_hwmon(hw, now, attr))?
        })
    });
    match result {
        Ok(read) => {
            *value = read;
            0
        }
        Err(error) => error.to_errno(),
    }
}

/// One hwmon write.
pub(crate) fn hwmon_write(cookie: u64, number: u32, value: i64) -> i32 {
    let result = HwmonAttr::from_u32(number).and_then(|attr| {
        with_power(cookie, |bridge, device, _| {
            probe::with_power(bridge, device, |hw, power, _| power.write_hwmon(hw, attr, value))?
        })
    });
    result.map_or_else(|error| error.to_errno(), |()| 0)
}

/// dev_pm_ops suspend, freeze and poweroff: the blocks stop after the memory phases
/// (prepare evicted VRAM). The GFXOFF work is idle afterwards.
pub(crate) fn pm_suspend(cookie: u64, stop_blocks: impl FnOnce(&mut KernelProbe, &mut ProbedDevice) -> Result<()>) -> i32 {
    let Some(index) = index_of(cookie) else {
        return 0;
    };
    // SAFETY: the slot's own work.
    unsafe { slate_xtx_bridge_power_work_cancel(index as u32) };

    // amdgpu_userq_suspend: user queues come off MES while it still runs (M12).
    let result = crate::userq::suspend(index, false);
    let result = result.and_then(|()| with_device(index, stop_blocks).unwrap_or(Ok(())));
    match result {
        Ok(()) => 0,
        Err(error) => {
            // The IP lifecycle rolls back its completed phases. PM skips
            // our resume callback on failure, so unwind the queue phase here.
            if let Err(resume) = crate::userq::resume(index, false) {
                log(LOG_WARNING, format_args!("suspend queue rollback failed: {:?}", resume));
            }
            log(LOG_WARNING, format_args!("suspend failed: {:?}", error));
            error.to_errno()
        }
    }
}

/// dev_pm_ops resume, thaw and restore: post if needed, the blocks in three phases with
/// late_init and the IB tests, then memory (memory::resume_memory) outside the device
/// lock, as lock order wants.
pub(crate) fn pm_resume(cookie: u64, from_s3: bool) -> i32 {
    let Some(index) = index_of(cookie) else {
        return 0;
    };
    let slot = &SLOTS[index];

    slot.resuming_s3.store(from_s3, Ordering::Release);
    let result = with_device(index, |bridge, device| {
        let resumed = probe::resume_blocks(bridge, device);
        // SAFETY: reads the monotonic millisecond clock.
        let now_ms = unsafe { crate::slate_xtx_bridge_monotonic_ms() };
        arm_power_work_locked(index, device, now_ms);
        resumed
    })
    .unwrap_or(Ok(()));
    slot.resuming_s3.store(false, Ordering::Release);

    let result = result.and_then(|()| {
        trace_pm(format_args!("resume memory"));
        crate::memory::resume_memory(index)
    });
    // amdgpu_userq_resume once memory is back (M12).
    let result = result.and_then(|()| {
        trace_pm(format_args!("resume user queues"));
        crate::userq::resume(index, false)
    });
    match result {
        Ok(()) => 0,
        Err(error) => {
            log(LOG_WARNING, format_args!("resume failed: {:?}", error));
            error.to_errno()
        }
    }
}

/// What amdgpu_pmops_runtime_checks needs from display and user queues, as the display
/// (M10) and user-queue (M12) code last reported it through report_display and report_user_queues.
pub(crate) fn runtime_facts(index: usize) -> RunpmFacts {
    let slot = &SLOTS[index];
    let display = slot.display_state.load(Ordering::Acquire);
    RunpmFacts {
        displays_connected: display & 1 != 0,
        crtc_active: display & 2 != 0,
        user_queues: slot.user_queues.load(Ordering::Acquire),
    }
}

/// Publish both display blockers together. A display refresh must never write
/// back a stale copy of the independently updated user-queue blocker.
pub fn report_display(index: usize, connected: bool, active: bool) {
    SLOTS[index].display_state.store(u32::from(connected) | (u32::from(active) << 1), Ordering::Release);
    sync_display_pm(index);
}

/// The user-queue part of the runtime PM facts alone (M12): a mapped user queue keeps
/// the device awake; the display facts M10 reports are left as they are.
pub fn report_user_queues(index: usize, mapped: bool) {
    if let Some(slot) = SLOTS.get(index) {
        slot.user_queues.store(mapped, Ordering::Release);
    }
}

/// dev_pm_ops runtime_idle: Busy keeps the device awake; otherwise autosuspend.
pub(crate) fn runtime_idle(cookie: u64) -> i32 {
    let Some(index) = index_of(cookie) else {
        return Error::Busy.to_errno();
    };
    let slot = &SLOTS[index];
    let mode = if slot.runpm.load(Ordering::Acquire) { RunpmMode::Baco } else { RunpmMode::None };
    runtime_checks(mode, slot.runpm_param.load(Ordering::Relaxed) as i32, &runtime_facts(index))
        .map_or_else(|error| error.to_errno(), |()| 0)
}

fn audio_enabled(index: usize) -> bool {
    let pdev = SLOTS[index].pdev.load(Ordering::Acquire);
    // SAFETY: PCI keeps the GPU live throughout its runtime PM callback.
    unsafe { crate::slate_xtx_bridge_audio_enabled(pdev) != 0 }
}

/// Opt-in breadcrumbs for a stalled transition. Never probe a sleeping BAR to log it.
pub(crate) fn trace_pm(stage: core::fmt::Arguments<'_>) {
    // SAFETY: reads only the module's immutable trace flag.
    if unsafe { crate::slate_xtx_bridge_trace_runpm() } != 0 {
        log(LOG_INFO, format_args!("runpm: {}", stage));
    }
}

/// dev_pm_ops runtime_suspend: the checks, no job in flight, VRAM evicted, the blocks
/// suspended, then BACO (amdgpu_pmops_runtime_suspend).
pub(crate) fn runtime_suspend(cookie: u64) -> i32 {
    let checked = runtime_idle(cookie);
    if checked != 0 {
        return checked;
    }
    let Some(index) = index_of(cookie) else {
        return 0;
    };

    let busy = with_device(index, |_, device| device.sched.pending_jobs() != 0).unwrap_or(true);
    if busy {
        return Error::Busy.to_errno();
    }
    trace_pm(format_args!("device {} suspend memory", index));
    if let Err(error) = crate::memory::prepare_suspend(index) {
        return error.to_errno();
    }
    trace_pm(format_args!("suspend cancel power work"));
    // SAFETY: the slot's own work.
    unsafe { slate_xtx_bridge_power_work_cancel(index as u32) };

    let mut suspended = false;
    let result = with_device(index, |bridge, device| {
        trace_pm(format_args!("suspend IP blocks"));
        probe::suspend_blocks(bridge, device)?;
        suspended = true;
        let audio = audio_enabled(index);
        trace_pm(format_args!("BACO enter, audio enabled {}", audio));
        probe::baco_enter(bridge, device, audio)
    })
    .unwrap_or(Err(Error::NoDevice));

    match result {
        Ok(()) => {
            SLOTS[index].runtime_suspended.store(true, Ordering::Release);
            trace_pm(format_args!("suspend complete"));
            0
        }
        Err(error) => {
            if suspended {
                log(LOG_WARNING, format_args!("BACO entry failed: {:?}", error));
                let restored = pm_resume(cookie, false);
                if restored != 0 {
                    return restored;
                }
                return Error::Busy.to_errno();
            }
            error.to_errno()
        }
    }
}

/// dev_pm_ops runtime_resume: BACO exit, then the device resume and memory.
pub(crate) fn runtime_resume(cookie: u64) -> i32 {
    let Some(index) = index_of(cookie) else {
        return Error::InvalidArgument.to_errno();
    };
    if !SLOTS[index].runpm.load(Ordering::Acquire) && !SLOTS[index].runtime_suspended.load(Ordering::Acquire) {
        return 0;
    }

    trace_pm(format_args!("device {} resume callback", index));
    let exited = with_device(index, |bridge, device| {
        trace_pm(format_args!("resume check PCI presence"));
        // SAFETY: the runtime callback holds the PCI device. Check config
        // space before touching the BAR, as amdgpu_pmops_runtime_resume does.
        if unsafe { crate::slate_xtx_bridge_pci_present(bridge.pdev) } == 0 {
            return Err(Error::NoDevice);
        }
        trace_pm(format_args!("resume check audio function"));
        let audio = audio_enabled(index);
        trace_pm(format_args!("BACO exit, audio enabled {}", audio));
        probe::baco_exit(bridge, device, audio)
    })
    .unwrap_or(Err(Error::NoDevice));
    trace_pm(format_args!("BACO exit returned {:?}", exited));
    if let Err(error) = exited {
        return error.to_errno();
    }
    let status = pm_resume(cookie, false);
    trace_pm(format_args!("resume returned {}", status));
    if status == 0 {
        SLOTS[index].runtime_suspended.store(false, Ordering::Release);
    }
    status
}

/// The debugfs power file: every bound device's power report.
pub(crate) fn report(bytes: &mut [u8]) -> usize {
    for index in 0..MAX_DEVICES {
        let written = with_device(index, |bridge, device| {
            let Ok(_active) = AwakeGuard::if_active(index, bridge.pdev) else {
                return crate::objects::format_report(bytes, |out| {
                    writeln!(out, "device {}: power unavailable", index)
                });
            };
            let live = probe::clockgating_flags(bridge, device).unwrap_or(0);
            crate::objects::format_report(bytes, |out| {
                writeln!(out, "device {}:", index)?;
                device.smu.manager.write_debugfs(&device.gfxoff, out)?;
                writeln!(
                    out,
                    "gating: cg_flags=0x{:x} pg_flags=0x{:x} clock gating flags mask=0x{:x}",
                    device.common.cg_flags, device.common.pg_flags, live
                )
            })
        });
        if let Some(length) = written {
            return length;
        }
    }

    crate::objects::format_report(bytes, |out| core::fmt::Write::write_str(out, "no bound device\n"))
}
