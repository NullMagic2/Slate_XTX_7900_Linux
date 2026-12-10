//! Module: slate_xtx::uapi::userq
//! Purpose: the USERQ, USERQ_SIGNAL and USERQ_WAIT argument layouts and their checks.
//! Created: 2026-12-09
//! Ported from: amdgpu_drm.h (union drm_amdgpu_userq, drm_amdgpu_userq_mqd_*,
//! drm_amdgpu_userq_signal, drm_amdgpu_userq_wait), amdgpu_userq.c
//! input_args_validate and priority_permit, amdgpu_userq_fence.c, Linux 7.4-rc6.
//! Architecture: kernel/userq.rs hands the copied-in argument buffer here, then works
//! with the decoded values; nothing here touches device or memory state.

use crate::error::{Error, Result};
use crate::memory::bridge::UserBridge;
use crate::submit::ctx::{HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX};
use crate::uapi::gem::{read_u32, read_u64, write_u32};
use crate::userq::manager::PRIORITY_HIGH;

/// sizeof(union drm_amdgpu_userq), drm_amdgpu_userq_signal and drm_amdgpu_userq_wait.
pub const USERQ_ARGS_BYTES: usize = 72;
pub const SIGNAL_ARGS_BYTES: usize = 56;
pub const WAIT_ARGS_BYTES: usize = 72;
/// sizeof(struct drm_amdgpu_userq_fence_info).
pub const FENCE_INFO_BYTES: usize = 16;

/// AMDGPU_USERQ_OP_*.
pub const OP_CREATE: u32 = 1;
pub const OP_FREE: u32 = 2;

/// AMDGPU_USERQ_CREATE_FLAGS_*.
pub const FLAGS_PRIORITY_MASK: u32 = 0x3;
pub const FLAGS_PRIORITY_SHIFT: u32 = 0;
pub const FLAGS_SECURE: u32 = 1 << 2;

/// AMDGPU_USERQ_MAX_HANDLES: BO handles one SIGNAL or WAIT may name.
pub const MAX_HANDLES: u32 = 1 << 16;

/// The sizes of drm_amdgpu_userq_mqd_gfx11, _sdma_gfx11 and _compute_gfx11.
pub const MQD_GFX11_BYTES: u64 = 16;
pub const MQD_SDMA_GFX11_BYTES: u64 = 8;
pub const MQD_COMPUTE_GFX11_BYTES: u64 = 8;

/// AMDGPU_GPU_PAGE_SIZE: the smallest user queue.
const GPU_PAGE_BYTES: u64 = 4096;
/// AMDGPU_BO_INVALID_OFFSET.
const BO_INVALID_OFFSET: u64 = 0x7fff_ffff_ffff_ffff;
/// User queue rptr and wptr are 64-bit values at 8-byte aligned addresses.
const POINTER_ALIGN: u64 = 8;

mod field {
    pub const OP: usize = 0;
    pub const QUEUE_ID: usize = 4;
    pub const IP_TYPE: usize = 8;
    pub const DOORBELL_HANDLE: usize = 12;
    pub const DOORBELL_OFFSET: usize = 16;
    pub const FLAGS: usize = 20;
    pub const QUEUE_VA: usize = 24;
    pub const QUEUE_SIZE: usize = 32;
    pub const RPTR_VA: usize = 40;
    pub const WPTR_VA: usize = 48;
    pub const MQD: usize = 56;
    pub const MQD_SIZE: usize = 64;
    /// drm_amdgpu_userq_out.queue_id overlays op.
    pub const OUT_QUEUE_ID: usize = 0;
}

/// struct drm_amdgpu_userq_in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UserqIn {
    pub op: u32,
    pub queue_id: u32,
    pub ip_type: u32,
    pub doorbell_handle: u32,
    pub doorbell_offset: u32,
    pub flags: u32,
    pub queue_va: u64,
    pub queue_size: u64,
    pub rptr_va: u64,
    pub wptr_va: u64,
    pub mqd: u64,
    pub mqd_size: u64,
}

impl UserqIn {
    pub fn parse(args: &[u8]) -> Result<UserqIn> {
        if args.len() != USERQ_ARGS_BYTES {
            return Err(Error::InvalidArgument);
        }

        Ok(UserqIn {
            op: read_u32(args, field::OP)?,
            queue_id: read_u32(args, field::QUEUE_ID)?,
            ip_type: read_u32(args, field::IP_TYPE)?,
            doorbell_handle: read_u32(args, field::DOORBELL_HANDLE)?,
            doorbell_offset: read_u32(args, field::DOORBELL_OFFSET)?,
            flags: read_u32(args, field::FLAGS)?,
            queue_va: read_u64(args, field::QUEUE_VA)?,
            queue_size: read_u64(args, field::QUEUE_SIZE)?,
            rptr_va: read_u64(args, field::RPTR_VA)?,
            wptr_va: read_u64(args, field::WPTR_VA)?,
            mqd: read_u64(args, field::MQD)?,
            mqd_size: read_u64(args, field::MQD_SIZE)?,
        })
    }

    /// The queue priority in the flags.
    pub const fn priority(&self) -> u32 {
        (self.flags & FLAGS_PRIORITY_MASK) >> FLAGS_PRIORITY_SHIFT
    }

    pub const fn secure(&self) -> bool {
        self.flags & FLAGS_SECURE != 0
    }

    /// amdgpu_userq_input_args_validate. tmz is amdgpu_is_tmz: Slate never enables TMZ.
    pub fn validate(&self, tmz: bool) -> Result<()> {
        match self.op {
            OP_CREATE => self.validate_create(tmz),
            OP_FREE => {
                let others = [
                    self.ip_type as u64,
                    self.doorbell_handle as u64,
                    self.doorbell_offset as u64,
                    self.flags as u64,
                    self.queue_va,
                    self.queue_size,
                    self.rptr_va,
                    self.wptr_va,
                    self.mqd,
                    self.mqd_size,
                ];

                if others.iter().any(|value| *value != 0) {
                    return Err(Error::InvalidArgument);
                }
                Ok(())
            }
            _ => Err(Error::InvalidArgument),
        }
    }

    fn validate_create(&self, tmz: bool) -> Result<()> {
        if self.flags & !(FLAGS_PRIORITY_MASK | FLAGS_SECURE) != 0 {
            return Err(Error::InvalidArgument);
        }

        if !matches!(self.ip_type, HW_IP_GFX | HW_IP_DMA | HW_IP_COMPUTE) {
            return Err(Error::InvalidArgument);
        }

        // Upstream's test lets SDMA through only on a TMZ device.
        if self.secure() && self.ip_type != HW_IP_GFX && self.ip_type != HW_IP_COMPUTE && !tmz {
            return Err(Error::InvalidArgument);
        }

        if self.queue_va == BO_INVALID_OFFSET || self.queue_va == 0 || self.queue_size == 0 {
            return Err(Error::InvalidArgument);
        }

        if !self.queue_size.is_power_of_two() || self.queue_size < GPU_PAGE_BYTES {
            return Err(Error::InvalidArgument);
        }

        if self.wptr_va == 0 || self.rptr_va == 0 {
            return Err(Error::InvalidArgument);
        }

        if !self.wptr_va.is_multiple_of(POINTER_ALIGN) || !self.rptr_va.is_multiple_of(POINTER_ALIGN) {
            return Err(Error::InvalidArgument);
        }

        Ok(())
    }

    /// The size the IP-specific MQD must have (mes_userq_mqd_create); GFX and SDMA
    /// must also pass a pointer.
    pub const fn expected_mqd_size(&self) -> u64 {
        match self.ip_type {
            HW_IP_GFX => MQD_GFX11_BYTES,
            HW_IP_COMPUTE => MQD_COMPUTE_GFX11_BYTES,
            _ => MQD_SDMA_GFX11_BYTES,
        }
    }
}

/// amdgpu_userq_priority_permit: HIGH needs CAP_SYS_NICE or the DRM master.
pub fn priority_permitted(priority: u32, sys_nice: bool, master: bool) -> Result<()> {
    if priority < PRIORITY_HIGH || sys_nice || master {
        Ok(())
    } else {
        Err(Error::PermissionDenied)
    }
}

/// Writes drm_amdgpu_userq_out after CREATE.
pub fn write_queue_id(args: &mut [u8], queue_id: u32) -> Result<()> {
    write_u32(args, field::OUT_QUEUE_ID, queue_id)
}

/// The IP-specific MQD values (drm_amdgpu_userq_mqd_gfx11: shadow then CSA; the SDMA
/// one: CSA; the compute one: EOP), read from the copied user structure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UserMqd {
    pub shadow_va: u64,
    pub csa_va: u64,
    pub eop_va: u64,
}

impl UserMqd {
    pub fn parse(ip_type: u32, bytes: &[u8]) -> Result<UserMqd> {
        match ip_type {
            HW_IP_GFX => Ok(UserMqd { shadow_va: read_u64(bytes, 0)?, csa_va: read_u64(bytes, 8)?, eop_va: 0 }),
            HW_IP_DMA => Ok(UserMqd { csa_va: read_u64(bytes, 0)?, ..UserMqd::default() }),
            HW_IP_COMPUTE => Ok(UserMqd { eop_va: read_u64(bytes, 0)?, ..UserMqd::default() }),
            _ => Err(Error::InvalidArgument),
        }
    }
}

/// struct drm_amdgpu_userq_signal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SignalArgs {
    pub queue_id: u32,
    pub syncobj_handles: u64,
    pub num_syncobj_handles: u16,
    pub bo_read_handles: u64,
    pub bo_write_handles: u64,
    pub num_bo_read_handles: u32,
    pub num_bo_write_handles: u32,
    pub syncobj_points: u64,
}

impl SignalArgs {
    pub fn parse(args: &[u8]) -> Result<SignalArgs> {
        if args.len() != SIGNAL_ARGS_BYTES {
            return Err(Error::InvalidArgument);
        }

        let parsed = SignalArgs {
            queue_id: read_u32(args, 0)?,
            syncobj_handles: read_u64(args, 8)?,
            num_syncobj_handles: read_u32(args, 16)? as u16,
            bo_read_handles: read_u64(args, 24)?,
            bo_write_handles: read_u64(args, 32)?,
            num_bo_read_handles: read_u32(args, 40)?,
            num_bo_write_handles: read_u32(args, 44)?,
            syncobj_points: read_u64(args, 48)?,
        };

        if parsed.num_bo_read_handles > MAX_HANDLES || parsed.num_bo_write_handles > MAX_HANDLES {
            return Err(Error::InvalidArgument);
        }

        Ok(parsed)
    }
}

/// struct drm_amdgpu_userq_wait.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitArgs {
    pub waitq_id: u32,
    pub syncobj_handles: u64,
    pub syncobj_timeline_handles: u64,
    pub syncobj_timeline_points: u64,
    pub bo_read_handles: u64,
    pub bo_write_handles: u64,
    pub num_syncobj_timeline_handles: u16,
    pub num_fences: u16,
    pub num_syncobj_handles: u16,
    pub num_bo_read_handles: u32,
    pub num_bo_write_handles: u32,
    pub out_fences: u64,
}

/// Where WAIT writes num_fences back.
const WAIT_NUM_FENCES: usize = 50;

impl WaitArgs {
    pub fn parse(args: &[u8]) -> Result<WaitArgs> {
        if args.len() != WAIT_ARGS_BYTES {
            return Err(Error::InvalidArgument);
        }

        let counts = read_u64(args, 48)?;
        let parsed = WaitArgs {
            waitq_id: read_u32(args, 0)?,
            syncobj_handles: read_u64(args, 8)?,
            syncobj_timeline_handles: read_u64(args, 16)?,
            syncobj_timeline_points: read_u64(args, 24)?,
            bo_read_handles: read_u64(args, 32)?,
            bo_write_handles: read_u64(args, 40)?,
            num_syncobj_timeline_handles: counts as u16,
            num_fences: (counts >> 16) as u16,
            num_syncobj_handles: (counts >> 32) as u16,
            num_bo_read_handles: read_u32(args, 56)?,
            num_bo_write_handles: read_u32(args, 60)?,
            out_fences: read_u64(args, 64)?,
        };

        if parsed.num_bo_read_handles > MAX_HANDLES || parsed.num_bo_write_handles > MAX_HANDLES {
            return Err(Error::InvalidArgument);
        }

        Ok(parsed)
    }

    /// Writes the number of fences counted or returned.
    pub fn write_num_fences(args: &mut [u8], count: u16) -> Result<()> {
        let bytes = count.to_le_bytes();
        let target = args.get_mut(WAIT_NUM_FENCES..WAIT_NUM_FENCES + 2).ok_or(Error::InvalidArgument)?;
        target.copy_from_slice(&bytes);

        Ok(())
    }
}

/// One drm_amdgpu_userq_fence_info in little-endian bytes.
pub fn fence_info_bytes(va: u64, value: u64) -> [u8; FENCE_INFO_BYTES] {
    let mut bytes = [0u8; FENCE_INFO_BYTES];
    bytes[..8].copy_from_slice(&va.to_le_bytes());
    bytes[8..].copy_from_slice(&value.to_le_bytes());
    bytes
}

/// Elements read from userspace per copy when filling a handle or point array.
const ARRAY_CHUNK: usize = 64;

/// Copies count u32 values (handles) from a user array into out.
pub fn read_u32_array<U: UserBridge>(user: &mut U, pointer: u64, out: &mut [u32]) -> Result<()> {
    let mut bytes = [0u8; ARRAY_CHUNK * 4];

    for (chunk_index, chunk) in out.chunks_mut(ARRAY_CHUNK).enumerate() {
        let source = pointer + (chunk_index * ARRAY_CHUNK * 4) as u64;
        user.copy_from_user(source, &mut bytes[..chunk.len() * 4])?;

        for (index, value) in chunk.iter_mut().enumerate() {
            *value = read_u32(&bytes, index * 4)?;
        }
    }

    Ok(())
}

/// Copies count u64 values (timeline points) from a user array into out.
pub fn read_u64_array<U: UserBridge>(user: &mut U, pointer: u64, out: &mut [u64]) -> Result<()> {
    let mut bytes = [0u8; ARRAY_CHUNK * 8];

    for (chunk_index, chunk) in out.chunks_mut(ARRAY_CHUNK).enumerate() {
        let source = pointer + (chunk_index * ARRAY_CHUNK * 8) as u64;
        user.copy_from_user(source, &mut bytes[..chunk.len() * 8])?;

        for (index, value) in chunk.iter_mut().enumerate() {
            *value = read_u64(&bytes, index * 8)?;
        }
    }

    Ok(())
}
