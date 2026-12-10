//! Module: slate_xtx_kernel::video
//! Purpose: kernel side of video power gating (VD03): the per-device delayed work that
//! gates idle VCN and JPEG instances, armed after video jobs start, cancelled at remove;
//! and the debugfs VCN firmware logs of vcnfw_log (VD01).
//! Created: 2026-12-09
//! Architecture: the scheduler marks video rings it used; poll stamps them under the
//! device lock and arms the work (amdgpu_vcn_ring_end_use). The work takes the device
//! lock and runs slate_xtx::device::video::idle, re-arming while an instance is busy.

use core::sync::atomic::{AtomicBool, Ordering};

use slate_xtx::device::probe::ProbedDevice;
use slate_xtx::device::video::{self, VIDEO_IDLE_TIMEOUT_MS};

use crate::{
    slate_xtx_bridge_monotonic_ms, slate_xtx_bridge_vcn_fwlog_create, slate_xtx_bridge_vcn_fwlog_remove,
    slate_xtx_bridge_video_work_cancel, slate_xtx_bridge_video_work_schedule, with_device, MAX_DEVICES,
};

/// Whether a slot's work may be armed: true between attach and detach.
static ATTACHED: [AtomicBool; MAX_DEVICES] = [const { AtomicBool::new(false) }; MAX_DEVICES];

fn schedule(index: usize, delay_ms: u64) {
    if ATTACHED.get(index).is_some_and(|attached| attached.load(Ordering::Acquire)) {
        // SAFETY: the slot's own delayed work; detach cancels it.
        unsafe { slate_xtx_bridge_video_work_schedule(index as u32, delay_ms) };
    }
}

/// After probe bound the slot: the idle work may run, and with vcnfw_log each present
/// VCN instance gets its debugfs firmware log (amdgpu_debugfs_vcn_fwlog_init).
pub(crate) fn attach(index: usize, device: &ProbedDevice) {
    if let Some(attached) = ATTACHED.get(index) {
        attached.store(true, Ordering::Release);
    }
    if !device.vcn.policy.fw_log {
        return;
    }
    for (instance, state) in device.vcn.instances.iter().enumerate() {
        if state.present {
            // SAFETY: creates a debugfs file for this slot; detach removes it.
            let created = unsafe { slate_xtx_bridge_vcn_fwlog_create(index as u32, instance as u32) };
            if created < 0 {
                crate::log(crate::LOG_WARNING, format_args!("no VCN {} firmware log file ({})", instance, created));
            }
        }
    }
}

/// A debugfs read of a VCN firmware log: the bytes copied into out, or a negative errno.
pub(crate) fn fwlog_read(index: usize, instance: u32, out: &mut [u8]) -> i64 {
    match with_device(index, |bridge, device| video::read_fw_log(bridge, device, instance, out)) {
        Some(Ok(bytes)) => bytes as i64,
        Some(Err(error)) => error.to_errno() as i64,
        None => slate_xtx::error::Error::NoDevice.to_errno() as i64,
    }
}

/// Before remove takes the device lock: no new arming, and the work is cancelled.
pub(crate) fn detach(index: usize) {
    if let Some(attached) = ATTACHED.get(index) {
        attached.store(false, Ordering::Release);
        // SAFETY: the slot's own delayed work and log files; nothing arms or adds them now.
        unsafe {
            slate_xtx_bridge_video_work_cancel(index as u32);
            slate_xtx_bridge_vcn_fwlog_remove(index as u32);
        }
    }
}

/// With the device lock held after interrupt service or a CS push: begin_use for jobs
/// the scheduler held back on a gated video instance (VD03).
pub(crate) fn begin_use(bridge: &mut crate::KernelProbe, device: &mut ProbedDevice) {
    if device.submit.wants_ungate == 0 {
        return;
    }
    // SAFETY: a plain monotonic clock read.
    let now_ms = unsafe { slate_xtx_bridge_monotonic_ms() };
    if let Err(error) = video::begin_use(bridge, device, now_ms) {
        crate::log(crate::LOG_WARNING, format_args!("video ungate failed: {:?}", error));
    }
}

/// With the device lock held after jobs started: stamps the video rings used and arms
/// the idle work one timeout later (a newer use moves the deadline).
pub(crate) fn poll(index: usize, device: &mut ProbedDevice) {
    // SAFETY: a plain monotonic clock read.
    let now_ms = unsafe { slate_xtx_bridge_monotonic_ms() };
    if video::mark_used(device, now_ms) {
        schedule(index, VIDEO_IDLE_TIMEOUT_MS);
    }
}

/// The idle work (amdgpu_vcn_idle_work_handler and amdgpu_jpeg_idle_work_handler).
pub(crate) fn work_run(index: usize) {
    if !ATTACHED.get(index).is_some_and(|attached| attached.load(Ordering::Acquire)) {
        return;
    }
    // SAFETY: a plain monotonic clock read.
    let now_ms = unsafe { slate_xtx_bridge_monotonic_ms() };
    let next = with_device(index, |bridge, device| video::idle(bridge, device, now_ms)).flatten();
    if let Some(delay_ms) = next {
        schedule(index, delay_ms);
    }
}
