//! Module: slate_xtx_kernel::irq
//! Purpose: kernel side of IQ05: SW CTF limit from the PMFW powerplay table, thermal
//! alert enable and re-arm, AC/DC re-enable, SMU event logging, the 50 ms SW CTF
//! re-check and power-off on a CTF, and alert disable before remove.
//! Created: 2026-12-09
//! Ported from: smu_v13_0_irq_process, smu_v13_0_interrupt_work, smu_v13_0_0_setup_pptable
//! and amdgpu_smu.c smu_swctf_delayed_work_handler, 7.4-rc6.
//! Architecture: irq_bottom_half only queues the thermal work (arm, report_smu_events);
//! that direct-export delayed work in irq_bridge.c takes the device lock, programs the
//! SMU and re-checks, keeping SMU messaging off the IRQ path's stack.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use slate_xtx::device::probe::{
    load_thermal_range, read_temperature, reenable_acdc_interrupt, set_thermal_alert, ProbedDevice,
};
use slate_xtx::ip::smu13::SmuIrqEvent;
use slate_xtx::ip::thermal13::{self, SWCTF_EXTRA_DELAY_MS};
use slate_xtx::submit::irq::SMU_EVENT_QUEUE;

use crate::{
    log, slate_xtx_bridge_monotonic_ms, slate_xtx_bridge_orderly_poweroff, slate_xtx_bridge_thermal_check_cancel,
    slate_xtx_bridge_thermal_check_schedule, with_device, KernelProbe, LOG_ERROR, LOG_INFO, LOG_WARNING, MAX_DEVICES,
};

/// At most one throttling line per device in this interval.
const LOG_INTERVAL_MS: u64 = 1000;

struct IrqSlot {
    /// The thermal alerts are on in hardware.
    armed: AtomicBool,
    /// Remove started: nothing may arm the alerts or schedule the thermal work again.
    detached: AtomicBool,
    last_throttle_log_ms: AtomicU64,
    /// When the SW CTF re-check is due (monotonic ms), 0 when none is pending.
    swctf_due_ms: AtomicU64,
}

static SLOTS: [IrqSlot; MAX_DEVICES] = [const {
    IrqSlot {
        armed: AtomicBool::new(false),
        detached: AtomicBool::new(false),
        last_throttle_log_ms: AtomicU64::new(0),
        swctf_due_ms: AtomicU64::new(0),
    }
}; MAX_DEVICES];

fn now_ms() -> u64 {
    // SAFETY: reads the monotonic clock.
    unsafe { slate_xtx_bridge_monotonic_ms() }
}

fn schedule(index: usize, delay_ms: u64) {
    // SAFETY: schedules the slot's own delayed work; detach cancels it. A work already
    // pending keeps its earlier deadline and re-arms itself for anything not yet due.
    unsafe { slate_xtx_bridge_thermal_check_schedule(index as u32, delay_ms) };
}

/// When a slot is bound: its first interrupt service arms the alerts.
pub(crate) fn attach(index: usize) {
    if let Some(slot) = SLOTS.get(index) {
        slot.armed.store(false, Ordering::Release);
        slot.last_throttle_log_ms.store(0, Ordering::Relaxed);
        slot.swctf_due_ms.store(0, Ordering::Relaxed);
        slot.detached.store(false, Ordering::Release);
    }
}

/// After interrupt service, with the device lock held: queues the thermal work when IH
/// was (re)initialised (probe, resume, post-reset re-init all leave THM and MP1
/// unprogrammed) or an AC/DC switch waits for ReenableAcDcInterrupt. The SMU messages
/// run in that work, as smu_v13_0_interrupt_work does upstream, off the IRQ stack.
pub(crate) fn arm(index: usize, device: &ProbedDevice) {
    if SLOTS.get(index).is_none_or(|slot| slot.detached.load(Ordering::Acquire)) {
        return;
    }

    if device.ih.thermal_rearm || device.irq_stats.smu.acdc_reenable_pending {
        schedule(index, 0);
    }
}

/// Under the device lock, in the thermal work: the thermal range from the powerplay
/// table and smu_v13_0_enable_thermal_alert after an IH init, then ReenableAcDcInterrupt.
#[inline(never)]
fn service_smu(slot: &IrqSlot, bridge: &mut KernelProbe, device: &mut ProbedDevice) {
    if device.ih.thermal_rearm {
        device.ih.thermal_rearm = false;

        match load_thermal_range(bridge, device) {
            Ok(range) => log(
                LOG_INFO,
                format_args!(
                    "thermal: SW CTF limit {} C (fan-abnormal offset {}) from the powerplay table",
                    range.software_shutdown_temp, range.software_shutdown_temp_offset
                ),
            ),
            Err(error) => log(
                LOG_WARNING,
                format_args!(
                    "thermal: powerplay table not read ({:?}); SW CTF limit stays {} C",
                    error, device.irq_stats.smu.range.software_shutdown_temp
                ),
            ),
        }

        match set_thermal_alert(bridge, device, true) {
            Ok(()) => slot.armed.store(true, Ordering::Release),
            Err(error) => log(LOG_WARNING, format_args!("thermal alerts not enabled: {:?}", error)),
        }
    }

    if let Err(error) = reenable_acdc_interrupt(bridge, device) {
        log(LOG_WARNING, format_args!("ReenableAcDcInterrupt failed: {:?}", error));
    }
}

/// After the device lock is dropped: logs each event and acts on the thermal ones.
#[inline(never)]
pub(crate) fn report_smu_events(index: usize, events: &[Option<SmuIrqEvent>; SMU_EVENT_QUEUE]) {
    let slot = match SLOTS.get(index) {
        Some(slot) => slot,
        None => return,
    };

    for event in events.iter().flatten() {
        match *event {
            SmuIrqEvent::ThermalHigh => {
                log(
                    LOG_WARNING,
                    format_args!("GPU over temperature alert; checking again in {} ms", SWCTF_EXTRA_DELAY_MS),
                );
                if !slot.detached.load(Ordering::Acquire) {
                    let due = now_ms() + SWCTF_EXTRA_DELAY_MS;
                    // A pending re-check keeps its earlier deadline.
                    let _ = slot.swctf_due_ms.compare_exchange(0, due.max(1), Ordering::AcqRel, Ordering::Relaxed);
                    schedule(index, SWCTF_EXTRA_DELAY_MS);
                }
            }
            SmuIrqEvent::ThermalLow => log(LOG_ERROR, format_args!("ERROR: GPU under temperature range detected")),
            SmuIrqEvent::UnknownThermal { src_id } => {
                log(LOG_ERROR, format_args!("ERROR: GPU under temperature range unknown src id ({})", src_id))
            }
            SmuIrqEvent::HardwareCtf => {
                log(LOG_ERROR, format_args!("ERROR: GPU HW Critical Temperature Fault(aka CTF) detected!"));
                log(LOG_ERROR, format_args!("ERROR: System is going to shutdown due to GPU HW CTF!"));
                // SAFETY: orderly_poweroff only queues the power-off work.
                unsafe { slate_xtx_bridge_orderly_poweroff() };
            }
            SmuIrqEvent::PowerSource { on_dc } => {
                log(LOG_INFO, format_args!("Switched to {} mode", if on_dc { "DC" } else { "AC" }))
            }
            SmuIrqEvent::Throttling => {
                let now = now_ms();
                let last = slot.last_throttle_log_ms.load(Ordering::Relaxed);

                if last == 0 || now.saturating_sub(last) >= LOG_INTERVAL_MS {
                    slot.last_throttle_log_ms.store(now.max(1), Ordering::Relaxed);
                    log(LOG_WARNING, format_args!("GPU throttled by the SMU"));
                }
            }
            SmuIrqEvent::FanAbnormal { limit } => {
                log(LOG_ERROR, format_args!("Reduce soft CTF limit to {} (fan abnormal)", limit))
            }
            SmuIrqEvent::FanRecovery { limit } => log(LOG_ERROR, format_args!("Recover soft CTF limit to {}", limit)),
            SmuIrqEvent::Mp1Notification { ctx_id } => {
                log(LOG_INFO, format_args!("Unhandled SMU context id {}", ctx_id))
            }
        }
    }
}

/// The thermal work (slate_xtx_rust_thermal_check): SMU programming the IRQ service
/// asked for, then smu_swctf_delayed_work_handler once its 50 ms passed, which powers
/// off when the temperature is still at the software CTF limit or cannot be read.
pub(crate) fn thermal_check(index: usize) {
    let slot = match SLOTS.get(index) {
        Some(slot) if !slot.detached.load(Ordering::Acquire) => slot,
        _ => return,
    };

    let due = slot.swctf_due_ms.load(Ordering::Acquire);
    let check_now = due != 0 && now_ms() >= due;

    let reading = with_device(index, |bridge, device| {
        service_smu(slot, bridge, device);
        let range = device.irq_stats.smu.range;
        check_now.then(|| (range, read_temperature(bridge, device)))
    });

    if due != 0 && !check_now {
        schedule(index, due.saturating_sub(now_ms()).max(1));
        return;
    }

    let (range, temperature) = match reading.flatten() {
        Some(reading) => reading,
        None => return,
    };
    slot.swctf_due_ms.store(0, Ordering::Release);

    if !thermal13::swctf_confirmed(&range, temperature) {
        log(LOG_INFO, format_args!("GPU temperature back below the SW CTF limit ({:?})", temperature));
        return;
    }

    log(LOG_ERROR, format_args!("ERROR: GPU over temperature range(SW CTF) detected!"));
    log(LOG_ERROR, format_args!("ERROR: System is going to shutdown due to GPU SW CTF!"));
    // SAFETY: orderly_poweroff only queues the power-off work.
    unsafe { slate_xtx_bridge_orderly_poweroff() };
}

/// Before remove takes the device lock: stops the re-check and turns the alerts off
/// (smu_v13_0_disable_thermal_alert).
pub(crate) fn detach(index: usize) {
    let slot = match SLOTS.get(index) {
        Some(slot) => slot,
        None => return,
    };

    slot.detached.store(true, Ordering::Release);
    // SAFETY: cancels the slot's own delayed work and waits for a running one.
    unsafe { slate_xtx_bridge_thermal_check_cancel(index as u32) };

    if slot.armed.swap(false, Ordering::AcqRel) {
        let _ = with_device(index, |bridge, device| set_thermal_alert(bridge, device, false));
    }
}
