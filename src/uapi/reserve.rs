//! Module: slate_xtx::uapi::reserve
//! Purpose: the Slate reserve ioctl: an application reservation, a desktop client
//! registration, the desktop floor and a query of the protected-VRAM ledger.
//! Created: 2026-12-09
//! Architecture: kernel/uapi/drm/slate_xtx_drm.h defines the structure; drm_bridge.c
//! registers the number past the amdgpu range, so the amdgpu UAPI stays unchanged.
//! kernel/reserve.rs runs handle under the memory lock with the caller's privileges.

use crate::error::{Error, Result};
use crate::memory::manager::{MemoryManager, MemoryStorage};
use crate::uapi::file::FileId;
use crate::uapi::gem::{read_u32, read_u64, write_u64};

/// DRM_SLATE_XTX_RESERVE, relative to DRM_COMMAND_BASE; far above amdgpu's numbers.
pub const RESERVE_IOCTL: u32 = 0x40;

/// sizeof(struct drm_slate_xtx_reserve).
pub const RESERVE_ARGS_BYTES: usize = 64;

/// SLATE_XTX_RESERVE_OP_*.
pub mod op {
    /// Only fills in the ledger figures.
    pub const QUERY: u32 = 0;
    /// Sets the calling process's application reservation to bytes (0 clears it).
    pub const SET_APP: u32 = 1;
    /// Marks the calling process as a desktop client (DRM master or CAP_SYS_ADMIN).
    pub const REGISTER_DESKTOP: u32 = 2;
    /// Sets the reserved VRAM minimum to bytes, at least 512 MiB (CAP_SYS_ADMIN).
    pub const SET_RESERVED_VRAM: u32 = 3;
    /// Sets a per-file power plan while this DRM fd remains open (0..=4).
    pub const SET_APP_POWER: u32 = 4;
}

/// Privilege bits the bridge reports for the calling file.
pub mod privilege {
    pub const MASTER: u32 = 1 << 0;
    pub const SYS_ADMIN: u32 = 1 << 1;
}

/// Field offsets in struct drm_slate_xtx_reserve.
mod field {
    pub const OP: usize = 0;
    pub const FLAGS: usize = 4;
    pub const BYTES: usize = 8;
    pub const VRAM_BYTES: usize = 16;
    pub const KERNEL_FLOOR: usize = 24;
    pub const RESERVED_VRAM: usize = 32;
    pub const APP_RESERVED: usize = 40;
    pub const PROTECTED_TOTAL: usize = 48;
    pub const CLIENT_RESERVED: usize = 56;
}

/// Runs the reserve ioctl. The ledger figures are written back on failure too, so
/// a refused reservation tells the caller what is left (RS05).
pub fn handle<S: MemoryStorage>(
    manager: &mut MemoryManager<S>,
    file: FileId,
    privileges: u32,
    args: &mut [u8],
) -> Result<()> {
    if args.len() != RESERVE_ARGS_BYTES || read_u32(args, field::FLAGS)? != 0 {
        return Err(Error::InvalidArgument);
    }

    let bytes = read_u64(args, field::BYTES)?;

    let result = match read_u32(args, field::OP)? {
        op::QUERY => Ok(()),
        op::SET_APP => manager.reserve_vram(file, bytes),
        op::REGISTER_DESKTOP if privileges & (privilege::MASTER | privilege::SYS_ADMIN) == 0 => {
            Err(Error::PermissionDenied)
        }
        op::REGISTER_DESKTOP => manager.register_desktop(file),
        op::SET_RESERVED_VRAM if privileges & privilege::SYS_ADMIN == 0 => Err(Error::NotPermitted),
        op::SET_RESERVED_VRAM => manager.set_reserved_vram(bytes),
        op::SET_APP_POWER if bytes <= 4 => Ok(()),
        _ => Err(Error::InvalidArgument),
    };

    let (totals, own) = manager.reserve_totals(Some(file));

    write_u64(args, field::VRAM_BYTES, totals.vram_bytes)?;
    write_u64(args, field::KERNEL_FLOOR, totals.kernel_floor)?;
    write_u64(args, field::RESERVED_VRAM, totals.reserved_vram)?;
    write_u64(args, field::APP_RESERVED, totals.app_reserved)?;
    write_u64(args, field::PROTECTED_TOTAL, totals.protected_total)?;
    write_u64(args, field::CLIENT_RESERVED, own)?;

    result
}
