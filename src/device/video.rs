//! Module: slate_xtx::device::video
//! Purpose: dynamic power gating of the video engines (VD03): begin_use ungates a gated
//! VCN or JPEG instance before its job runs and takes the video power profile; the idle
//! work gates an instance one second after its last job finished and drops the profile.
//! Created: 2026-12-09
//! Ported from: amdgpu_vcn.c (ring_begin_use, ring_end_use, idle_work_handler, get_profile,
//! put_profile) and amdgpu_jpeg.c (ring_begin_use, ring_end_use, idle_work_handler), 7.4-rc6.
//! Architecture: the scheduler keeps jobs of gated rings queued and marks wants_ungate;
//! service_jobs and the CS path call begin_use under the device lock. kernel/video.rs owns
//! the delayed work that calls idle; nothing here runs while a reset is in progress.

use crate::device::probe::{recovery_parts, with_power, with_submission, ProbeBridge, ProbedDevice};
use crate::error::Error;
use crate::power::profiles::PROFILE_VIDEO;
use crate::recovery::ladder::{video_ring_kind, VideoRingKind};
use crate::submit::state::{NUM_RINGS, VIDEO_RINGS};

/// VCN_IDLE_TIMEOUT and JPEG_IDLE_TIMEOUT.
pub const VIDEO_IDLE_TIMEOUT_MS: u64 = 1000;

fn rings_in(mask: u32) -> impl Iterator<Item = u32> {
    (0..NUM_RINGS).filter(move |ring| mask & (1 << ring) != 0)
}

/// amdgpu_vcn_get_profile: the first VCN user switches PMFW to the video workload.
#[inline(never)]
fn get_profile<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) {
    if device.vcn.workload_profile_active {
        return;
    }
    let switched = with_power(bridge, device, |hw, power, _| power.switch_power_profile(hw, PROFILE_VIDEO, true));
    if matches!(switched, Ok(Ok(()))) {
        device.vcn.workload_profile_active = true;
    }
}

/// amdgpu_vcn_put_profile: once every VCN instance is gated the video workload goes.
#[inline(never)]
fn put_profile<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) {
    let all_gated = (0..device.vcn.instances.len() as u32).all(|instance| device.vcn.is_gated(instance));
    if !device.vcn.workload_profile_active || !all_gated {
        return;
    }
    let switched = with_power(bridge, device, |hw, power, _| power.switch_power_profile(hw, PROFILE_VIDEO, false));
    if matches!(switched, Ok(Ok(()))) {
        device.vcn.workload_profile_active = false;
    }
}

#[inline(never)]
fn set_gating<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    kind: VideoRingKind,
    instance: u32,
    gate: bool,
) -> Result<(), Error> {
    let parts = recovery_parts(device).ok_or(Error::NoDevice)?;
    let mut blocks = parts.blocks;
    blocks.video_set_gating(bridge, parts.submit, kind, instance, gate)
}

/// begin_use for every gated ring the scheduler held a job back on, then the scheduler
/// runs again. An ungate that fails still lets the job run, as upstream ignores the
/// set_pg_state result: the job then times out into the ring reset. Returns the rings
/// ungated; during a reset nothing happens and the request stays for later.
/// Callers run it after service_jobs or a CS push, not inside them, to keep stacks flat.
#[inline(never)]
pub fn begin_use<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, now_ms: u64) -> Result<u32, Error> {
    let wants = device.submit.wants_ungate & VIDEO_RINGS;
    if wants == 0 || device.recovery.in_progress {
        return Ok(0);
    }
    device.submit.wants_ungate &= !wants;

    for ring in rings_in(wants) {
        let Some((kind, instance)) = video_ring_kind(ring) else {
            continue;
        };
        if set_gating(bridge, device, kind, instance, false).is_err() {
            device.submit.set_power_gated(ring, false);
        }
        if kind == VideoRingKind::Vcn {
            get_profile(bridge, device);
        }
    }

    run_scheduler(bridge, device, now_ms)?;
    Ok(wants)
}

#[inline(never)]
fn run_scheduler<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, now_ms: u64) -> Result<u32, Error> {
    with_submission(bridge, device, |hw, s, sched, _, objects| sched.run_at(hw, s, objects, now_ms))?
}

/// end_use: stamps the video rings that took jobs; true when the idle work must be armed.
pub fn mark_used(device: &mut ProbedDevice, now_ms: u64) -> bool {
    let used = device.submit.video_used & VIDEO_RINGS;
    device.submit.video_used = 0;

    for ring in rings_in(used) {
        device.submit.video_last_use_ms[ring as usize] = now_ms;
    }
    used != 0
}

/// The idle work of every video instance: an ungated instance with no fence still
/// emitted on its ring and no job for a full timeout gates. Returns the delay until the
/// next check while an instance stays ungated, or None when every one is gated.
pub fn idle<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, now_ms: u64) -> Option<u64> {
    // A reset owns the blocks; the work looks again after it (reset_domain read lock).
    if device.recovery.in_progress {
        return Some(VIDEO_IDLE_TIMEOUT_MS);
    }

    let ungated = VIDEO_RINGS & !device.submit.power_gated;
    let mut next: Option<u64> = None;

    for ring in rings_in(ungated) {
        let Some((kind, instance)) = video_ring_kind(ring) else {
            continue;
        };
        let ungated = match kind {
            VideoRingKind::Vcn => {
                device.vcn.instances.get(instance as usize).is_some_and(|state| state.present)
                    && !device.vcn.is_gated(instance)
            }
            VideoRingKind::Jpeg => device.jpeg.present && !device.jpeg.is_gated(),
        };
        if !ungated {
            continue;
        }

        // amdgpu_fence_count_emitted, counting fences a poll saw as well as interrupts.
        let emitted =
            device.submit.ring(ring).map_or(0, |ring| ring.fence.sync_seq().wrapping_sub(ring.fence.observed_seq()));
        let idle_for = now_ms.saturating_sub(device.submit.video_last_use_ms[ring as usize]);
        if emitted == 0 && idle_for >= VIDEO_IDLE_TIMEOUT_MS && set_gating(bridge, device, kind, instance, true).is_ok()
        {
            continue;
        }

        // Busy, or gating failed: look again after a full timeout (schedule_delayed_work);
        // idle but recently used: when its timeout ends.
        let wait = if emitted == 0 && idle_for < VIDEO_IDLE_TIMEOUT_MS {
            VIDEO_IDLE_TIMEOUT_MS - idle_for
        } else {
            VIDEO_IDLE_TIMEOUT_MS
        };
        next = Some(next.map_or(wait, |current| current.min(wait)));
    }

    put_profile(bridge, device);
    next
}

/// The debugfs firmware log of one VCN instance (vcnfw_log): reads what the firmware
/// wrote since the last read into out and returns the bytes read.
pub fn read_fw_log<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    instance: u32,
    out: &mut [u8],
) -> Result<usize, Error> {
    let state = *device.vcn.instances.get(instance as usize).ok_or(Error::NoDevice)?;
    with_submission(bridge, device, |hw, _, _, _, _| crate::ip::vcn4::read_fw_log(hw, &state, out))?
}
