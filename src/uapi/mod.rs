//! Module: slate_xtx::uapi
//! Purpose: amdgpu UAPI identity and the ioctl dispatcher every DRM ioctl reaches.
//! Created: 2026-12-09
//! Ported from: amdgpu_drv.c amdgpu_ioctls_kms and KMS_DRIVER_* values, Linux 7.4-rc6.
//! Architecture: kernel/drm_bridge.c forwards each amdgpu ioctl number with its copied-in
//! argument buffer through kernel/freestanding.rs to dispatch. Handlers arrive with
//! milestones M04, M05 and M12; until then each ioctl returns upstream's EINVAL.

pub mod file;
pub mod gem;
pub mod info;
pub mod kfd;
pub mod reserve;
pub mod userq;

use crate::error::{Error, Result};

/// DRM driver name; Mesa and libdrm select the amdgpu backend by it.
pub const DRIVER_NAME: &str = "amdgpu";

/// DRM driver description reported by drmGetVersion.
pub const DRIVER_DESC: &str = "AMD GPU";

/// KMS interface version of the reference kernel; Mesa gates features on it.
pub const KMS_DRIVER_MAJOR: u32 = 3;
pub const KMS_DRIVER_MINOR: u32 = 65;
pub const KMS_DRIVER_PATCHLEVEL: u32 = 0;

/// amdgpu ioctl numbers, relative to DRM_COMMAND_BASE, from amdgpu_drm.h.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum AmdgpuIoctl {
    GemCreate = 0x00,
    GemMmap = 0x01,
    Ctx = 0x02,
    BoList = 0x03,
    Cs = 0x04,
    Info = 0x05,
    GemMetadata = 0x06,
    GemWaitIdle = 0x07,
    GemVa = 0x08,
    WaitCs = 0x09,
    GemOp = 0x10,
    GemUserptr = 0x11,
    WaitFences = 0x12,
    Vm = 0x13,
    FenceToHandle = 0x14,
    Sched = 0x15,
    Userq = 0x16,
    UserqSignal = 0x17,
    UserqWait = 0x18,
    GemListHandles = 0x19,
    ProcOptions = 0x1A,
    UalinkHandle = 0x1B,
}

/// Every ioctl the bridge table registers, in amdgpu_drm.h order.
pub const AMDGPU_IOCTLS: [AmdgpuIoctl; 22] = [
    AmdgpuIoctl::GemCreate,
    AmdgpuIoctl::GemMmap,
    AmdgpuIoctl::Ctx,
    AmdgpuIoctl::BoList,
    AmdgpuIoctl::Cs,
    AmdgpuIoctl::Info,
    AmdgpuIoctl::GemMetadata,
    AmdgpuIoctl::GemWaitIdle,
    AmdgpuIoctl::GemVa,
    AmdgpuIoctl::WaitCs,
    AmdgpuIoctl::GemOp,
    AmdgpuIoctl::GemUserptr,
    AmdgpuIoctl::WaitFences,
    AmdgpuIoctl::Vm,
    AmdgpuIoctl::FenceToHandle,
    AmdgpuIoctl::Sched,
    AmdgpuIoctl::Userq,
    AmdgpuIoctl::UserqSignal,
    AmdgpuIoctl::UserqWait,
    AmdgpuIoctl::GemListHandles,
    AmdgpuIoctl::ProcOptions,
    AmdgpuIoctl::UalinkHandle,
];

impl AmdgpuIoctl {
    /// Maps a number from the bridge to an ioctl; unknown numbers are rejected.
    pub fn from_number(number: u32) -> Option<AmdgpuIoctl> {
        AMDGPU_IOCTLS.iter().copied().find(|ioctl| *ioctl as u32 == number)
    }
}

/// AMDGPU_INFO_VRAM_LOST_COUNTER (amdgpu_drm.h): returns a u32 counter to userspace.
pub const INFO_VRAM_LOST_COUNTER: u32 = 0x1F;
const INFO_ARG_BYTES: usize = 32;

/// True when an INFO ioctl requests AMDGPU_INFO_VRAM_LOST_COUNTER (RC11).
pub fn is_vram_lost_info(ioctl: AmdgpuIoctl, argument: &[u8]) -> bool {
    ioctl == AmdgpuIoctl::Info
        && argument.len() >= INFO_ARG_BYTES
        && u32::from_le_bytes([argument[12], argument[13], argument[14], argument[15]]) == INFO_VRAM_LOST_COUNTER
}

/// Decodes (return_pointer, return_size) from a drm_amdgpu_info buffer.
pub fn info_return_target(argument: &[u8]) -> Result<(u64, u32)> {
    if argument.len() < INFO_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }

    let pointer = u64::from_le_bytes([
        argument[0],
        argument[1],
        argument[2],
        argument[3],
        argument[4],
        argument[5],
        argument[6],
        argument[7],
    ]);
    let size = u32::from_le_bytes([argument[8], argument[9], argument[10], argument[11]]);
    Ok((pointer, size))
}

/// Handles one ioctl. The argument buffer was copied in by the DRM core and is
/// copied back out by it, so handlers work on plain kernel memory.
pub fn dispatch(number: u32, argument: &mut [u8]) -> Result<()> {
    let ioctl = AmdgpuIoctl::from_number(number).ok_or(Error::InvalidArgument)?;

    // No handler has landed yet. Upstream returns EINVAL for requests it does not
    // support, so userspace takes the same fallback paths it would take there.
    let _ = (ioctl, argument);

    Err(Error::InvalidArgument)
}
