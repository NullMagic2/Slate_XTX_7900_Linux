//! Module: slate_xtx_kernel::info
//! Purpose: kernel side of the AMDGPU_INFO device queries (M11): the snapshot and the
//! reply under the locks, the copy to userspace after them, and CRTC lookups.
//! Created: 2026-12-09
//! Architecture: freestanding.rs routes INFO here after memory and submission had their
//! queries. The memory counters come under the memory lock, the device snapshot and the
//! hardware reads under the device lock, and the user copy happens with neither held.

use slate_xtx::device::info as device_info;
use slate_xtx::error::{Error, Result};
use slate_xtx::uapi::info::{self as uapi_info, DeviceFacts, Reply, MAX_REPLY_BYTES};
use slate_xtx::uapi::AmdgpuIoctl;

use crate::memory::{with_memory, KernelSlice};
use crate::{device_index, slate_xtx_bridge_copy_to_user, slate_xtx_bridge_crtc_index, with_device};

fn status(code: i32) -> Result<()> {
    if code < 0 {
        Err(Error::from_errno(code as i64))
    } else {
        Ok(())
    }
}

fn copy_out(pointer: u64, bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    // SAFETY: a user copy of a kernel buffer, outside every driver lock.
    status(unsafe { slate_xtx_bridge_copy_to_user(pointer, bytes.as_ptr(), bytes.len() as u64) })
        .map_err(|_| Error::Fault)
}

/// The CRTC index of a DRM CRTC object of the caller's device (drm_crtc_find).
fn crtc_index(drm_file: u64, object_id: u32) -> Result<u32> {
    let mut index = 0;
    // SAFETY: drm_file is the calling ioctl's open file; the bridge only looks the id up.
    status(unsafe { slate_xtx_bridge_crtc_index(drm_file, object_id, &mut index) })?;
    Ok(index)
}

/// Runs an INFO device query; None when the ioctl or query belongs elsewhere.
pub fn ioctl(cookie: u64, drm_file: u64, number: u32, argument: &mut [u8]) -> Option<i32> {
    if AmdgpuIoctl::from_number(number) != Some(AmdgpuIoctl::Info) || argument.len() < uapi_info::INFO_ARG_BYTES {
        return None;
    }
    let query = u32::from_le_bytes([argument[12], argument[13], argument[14], argument[15]]);
    if !uapi_info::is_device_query(query) {
        return None;
    }

    Some(match run(cookie, drm_file, argument) {
        Ok(()) => 0,
        Err(error) => error.to_errno(),
    })
}

#[inline(never)]
fn run(cookie: u64, drm_file: u64, argument: &[u8]) -> Result<()> {
    let request = uapi_info::parse_request(argument)?;
    let index = device_index(cookie).ok_or(Error::NoDevice)?;

    // CRTC lookups need no device state; they run without the driver's locks.
    if request.query == uapi_info::INFO_CRTC_FROM_ID {
        let crtc = crtc_index(drm_file, request.words[0])?;
        let bytes = crtc.to_le_bytes();
        return copy_out(request.return_pointer, &bytes[..bytes.len().min(request.return_size as usize)]);
    }

    let mut facts = KernelSlice::<DeviceFacts>::new(1)?;
    let mut out = KernelSlice::<u8>::new(MAX_REPLY_BYTES)?;

    if let Some((moved, evictions)) = with_memory(index, |state| state.manager.move_counters()) {
        facts[0].bytes_moved = moved;
        facts[0].evictions = evictions;
    }

    let reply = with_device(index, |bridge, device| {
        device_info::snapshot(bridge, device, &mut facts[0]);
        facts[0].ras_features = crate::observe::ras_features_locked(index);
        let mut no_crtc = |_| Err(Error::InvalidArgument);
        device_info::answer(bridge, device, &request, &facts[0], &mut out, &mut no_crtc)
    })
    .ok_or(Error::NoDevice)??;

    match reply {
        Reply::Bytes(length) => copy_out(request.return_pointer, &out[..length]),
        Reply::VbiosImage { offset, length } => {
            let mut image = KernelSlice::<u8>::new(length.max(1) as usize)?;
            let copied =
                with_device(index, |bridge, device| device_info::read_vbios(bridge, device, offset, &mut image))
                    .ok_or(Error::NoDevice)??;
            copy_out(request.return_pointer, &image[..copied.min(length as usize)])
        }
    }
}
