//! Module: slate_xtx::uapi::gem
//! Purpose: the GEM_CREATE, GEM_MMAP, GEM_WAIT_IDLE, GEM_METADATA, GEM_VA and GEM_OP
//! ioctls: argument layouts, checks and errors exactly as upstream.
//! Created: 2026-12-09
//! Ported from: amdgpu_gem.c amdgpu_gem_*_ioctl and include/uapi/drm/amdgpu_drm.h, 7.4-rc6.
//! Architecture: kernel/memory.rs runs each GEM ioctl in three steps: before_lock
//! (argument checks, input sync objects), handle under the device's memory lock, and
//! after_unlock (copies to user pointers, idle waits, timeline signals). Copies stay
//! outside the lock because they may fault on a mapping of one of our own buffers.

use crate::error::{Error, Result};
use crate::memory::bo::{
    create, domains_are_valid, BoId, DOMAIN_DOORBELL, DOMAIN_GDS, DOMAIN_GWS, DOMAIN_MASK, DOMAIN_OA,
};
use crate::memory::bridge::{MemoryBridge, UserBridge};
use crate::memory::fences::{FenceOps, FenceSet};
use crate::memory::manager::{wait_fence_sets, MemoryManager, MemoryStorage};
use crate::memory::onchip::OnChip;
use crate::memory::placement::CreateRequest;
use crate::memory::pte::{
    VM_MTYPE_MASK, VM_PAGE_EXECUTABLE, VM_PAGE_NOALLOC, VM_PAGE_PRT, VM_PAGE_READABLE, VM_PAGE_WRITEABLE,
};
use crate::memory::vm::check_va_range;
use crate::memory::vm_update::{VaOperation, VaRequest};
use crate::uapi::file::FileId;
use crate::uapi::AmdgpuIoctl;

/// AMDGPU_GEM_METADATA_OP_* and AMDGPU_GEM_OP_*.
pub const METADATA_OP_SET: u32 = 1;
pub const METADATA_OP_GET: u32 = 2;
pub const GEM_OP_GET_GEM_CREATE_INFO: u32 = 0;
pub const GEM_OP_SET_PLACEMENT: u32 = 1;
pub const GEM_OP_GET_MAPPING_INFO: u32 = 2;

/// AMDGPU_VM_DELAY_UPDATE: page tables update at the next CS. CPU updates finish in
/// the ioctl, so the flag only changes when the timeline syncobj may be used.
pub const VM_DELAY_UPDATE: u32 = 1 << 0;

/// Byte sizes of the structures, as _IOC_SIZE of each ioctl number.
pub const GEM_CREATE_BYTES: usize = 32;
pub const GEM_MMAP_BYTES: usize = 8;
pub const GEM_WAIT_IDLE_BYTES: usize = 16;
pub const GEM_METADATA_BYTES: usize = 288;
pub const GEM_VA_BYTES: usize = 64;
pub const GEM_OP_BYTES: usize = 24;
pub const GEM_VM_ENTRY_BYTES: usize = 32;

/// Field offsets inside drm_amdgpu_gem_metadata.
const METADATA_FLAGS: usize = 8;
const METADATA_TILING: usize = 16;
const METADATA_SIZE: usize = 24;
const METADATA_DATA: usize = 28;
const METADATA_DWORDS: usize = 64;

/// Field offsets inside drm_amdgpu_gem_va.
const VA_OPERATION: usize = 8;
const VA_FLAGS: usize = 12;
const VA_ADDRESS: usize = 16;
const VA_OFFSET: usize = 24;
const VA_SIZE: usize = 32;
const VA_TIMELINE_POINT: usize = 40;
const VA_TIMELINE_SYNCOBJ: usize = 48;
const VA_SYNCOBJ_COUNT: usize = 52;
const VA_SYNCOBJ_ARRAY: usize = 56;

/// Nanoseconds per millisecond, for absolute ioctl timeouts.
const NS_PER_MS: u64 = 1_000_000;

/// Timeouts beyond i64::MAX nanoseconds wait forever (amdgpu_gem_timeout).
const TIMEOUT_INFINITE_NS: u64 = i64::MAX as u64;

pub(crate) fn read_u32(buffer: &[u8], offset: usize) -> Result<u32> {
    let bytes = buffer.get(offset..offset + 4).ok_or(Error::InvalidArgument)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

pub(crate) fn read_u64(buffer: &[u8], offset: usize) -> Result<u64> {
    let bytes = buffer.get(offset..offset + 8).ok_or(Error::InvalidArgument)?;
    let mut value = [0u8; 8];
    value.copy_from_slice(bytes);

    Ok(u64::from_le_bytes(value))
}

pub(crate) fn write_u32(buffer: &mut [u8], offset: usize, value: u32) -> Result<()> {
    let bytes = buffer.get_mut(offset..offset + 4).ok_or(Error::InvalidArgument)?;
    bytes.copy_from_slice(&value.to_le_bytes());

    Ok(())
}

pub(crate) fn write_u64(buffer: &mut [u8], offset: usize, value: u64) -> Result<()> {
    let bytes = buffer.get_mut(offset..offset + 8).ok_or(Error::InvalidArgument)?;
    bytes.copy_from_slice(&value.to_le_bytes());

    Ok(())
}

fn check_size(buffer: &[u8], size: usize) -> Result<()> {
    if buffer.len() < size {
        return Err(Error::InvalidArgument);
    }

    Ok(())
}

/// Converts an absolute CLOCK_MONOTONIC timeout to milliseconds from now, rounded up.
fn relative_timeout_ms<U: UserBridge>(user: &mut U, absolute_ns: u64) -> u64 {
    if absolute_ns > TIMEOUT_INFINITE_NS {
        return u64::MAX;
    }

    absolute_ns.saturating_sub(user.monotonic_ns()).div_ceil(NS_PER_MS)
}

/// Work left for after the memory lock is dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum After {
    Nothing,
    /// Copy the first length staging bytes to a user pointer.
    CopyOut {
        user: u64,
        length: usize,
    },
    /// Wait for these fences until an absolute timeout, then report busy or idle.
    Wait {
        sets: [FenceSet; 2],
        timeout_ns: u64,
    },
    /// Signal a timeline sync object of the file.
    Signal {
        handle: u32,
        point: u64,
    },
}

/// drm_amdgpu_info and the memory queries this module answers (amdgpu_drm.h).
const INFO_BYTES: usize = 32;
pub const INFO_VRAM_USAGE: u32 = 0x10;
pub const INFO_GTT_USAGE: u32 = 0x11;
pub const INFO_GDS_CONFIG: u32 = 0x13;
pub const INFO_VRAM_GTT: u32 = 0x14;
pub const INFO_VIS_VRAM_USAGE: u32 = 0x17;
pub const INFO_MEMORY: u32 = 0x19;
pub const INFO_GPUVM_FAULT: u32 = 0x23;
/// The largest reply: drm_amdgpu_memory_info, three heaps of four u64.
const INFO_REPLY_BYTES: usize = 96;
/// Every other reply fits drm_amdgpu_info_gds (32 bytes).
const INFO_SMALL_REPLY_BYTES: usize = 32;

/// True for an INFO ioctl asking a memory query; other queries go to their owners.
pub fn is_memory_info(ioctl: AmdgpuIoctl, argument: &[u8]) -> bool {
    ioctl == AmdgpuIoctl::Info
        && argument.len() >= INFO_BYTES
        && matches!(
            read_u32(argument, 12),
            Ok(INFO_VRAM_USAGE
                | INFO_GTT_USAGE
                | INFO_GDS_CONFIG
                | INFO_VRAM_GTT
                | INFO_VIS_VRAM_USAGE
                | INFO_MEMORY
                | INFO_GPUVM_FAULT)
        )
}

/// True for the ioctls this module handles.
pub fn is_gem_ioctl(ioctl: AmdgpuIoctl) -> bool {
    matches!(
        ioctl,
        AmdgpuIoctl::GemCreate
            | AmdgpuIoctl::GemMmap
            | AmdgpuIoctl::GemWaitIdle
            | AmdgpuIoctl::GemMetadata
            | AmdgpuIoctl::GemVa
            | AmdgpuIoctl::GemOp
    )
}

/// Bytes of kernel staging memory the ioctl needs for its copy-out, allocated by the
/// caller before the lock (amdgpu_gem_op_ioctl's kvzalloc of the entry array).
pub fn staging_bytes(ioctl: AmdgpuIoctl, argument: &[u8]) -> Result<usize> {
    if ioctl == AmdgpuIoctl::Info {
        check_size(argument, INFO_BYTES)?;
        return Ok(if read_u32(argument, 12)? == INFO_MEMORY { INFO_REPLY_BYTES } else { INFO_SMALL_REPLY_BYTES });
    }

    if ioctl != AmdgpuIoctl::GemOp {
        return Ok(0);
    }

    check_size(argument, GEM_OP_BYTES)?;

    match read_u32(argument, 4)? {
        GEM_OP_GET_GEM_CREATE_INFO => Ok(GEM_CREATE_BYTES),
        GEM_OP_GET_MAPPING_INFO => {
            let entries = read_u32(argument, 16)? as usize;

            if entries > i32::MAX as usize / GEM_VM_ENTRY_BYTES {
                return Err(Error::InvalidArgument);
            }

            Ok(entries * GEM_VM_ENTRY_BYTES)
        }
        _ => Ok(0),
    }
}

/// The checks and input waits that need no lock (GEM_VA's argument checks and
/// amdgpu_gem_add_input_fence).
pub fn before_lock<U: UserBridge>(
    user: &mut U,
    drm_file: u64,
    ioctl: AmdgpuIoctl,
    argument: &[u8],
    max_pfn: u64,
) -> Result<()> {
    if ioctl != AmdgpuIoctl::GemVa {
        return Ok(());
    }

    let request = parse_va(argument, max_pfn)?;
    let array = read_u64(argument, VA_SYNCOBJ_ARRAY)?;
    let count = read_u32(argument, VA_SYNCOBJ_COUNT)?;

    for index in 0..count as u64 {
        let mut bytes = [0u8; 4];
        let address = array.checked_add(index * 4).ok_or(Error::Fault)?;
        user.copy_from_user(address, &mut bytes)?;

        let handle = u32::from_le_bytes(bytes);

        if handle == 0 {
            return Err(Error::InvalidArgument);
        }

        user.syncobj_wait(drm_file, handle)?;
    }

    if request.timeline != 0 {
        user.syncobj_check(drm_file, request.timeline)?;
    }

    Ok(())
}

/// Runs the locked part of a GEM ioctl; None when number is not one of them.
pub fn handle<S: MemoryStorage, B: MemoryBridge, F: FenceOps>(
    manager: &mut MemoryManager<S>,
    bridge: &mut B,
    fences: &mut F,
    file: FileId,
    ioctl: AmdgpuIoctl,
    argument: &mut [u8],
    staging: &mut [u8],
) -> Option<Result<After>> {
    let result = match ioctl {
        AmdgpuIoctl::GemCreate => gem_create(manager, bridge, fences, file, argument),
        AmdgpuIoctl::GemMmap => gem_mmap(manager, bridge, file, argument),
        AmdgpuIoctl::GemWaitIdle => gem_wait_idle(manager, bridge, file, argument),
        AmdgpuIoctl::GemMetadata => gem_metadata(manager, bridge, file, argument),
        AmdgpuIoctl::GemVa => gem_va(manager, bridge, fences, file, argument),
        AmdgpuIoctl::GemOp => gem_op(manager, bridge, file, argument, staging),
        AmdgpuIoctl::Info => memory_info(manager, file, argument, staging),
        _ => return None,
    };

    Some(result)
}

/// Finishes an ioctl after the lock is dropped.
pub fn after_unlock<U: UserBridge, F: FenceOps>(
    user: &mut U,
    fences: &mut F,
    drm_file: u64,
    after: After,
    argument: &mut [u8],
    staging: &[u8],
) -> Result<()> {
    match after {
        After::Nothing => Ok(()),
        After::CopyOut { user: address, length } => {
            let bytes = staging.get(..length).ok_or(Error::InvalidArgument)?;
            user.copy_to_user(address, bytes)
        }
        After::Wait { mut sets, timeout_ns } => {
            let timeout_ms = relative_timeout_ms(user, timeout_ns);
            let busy = wait_fence_sets(fences, &mut sets, timeout_ms)?;

            argument[..GEM_WAIT_IDLE_BYTES].fill(0);
            write_u32(argument, 0, busy as u32)
        }
        After::Signal { handle, point } => user.syncobj_signal(drm_file, handle, point),
    }
}

/// The memory queries of amdgpu_info_ioctl: the reply is built under the lock and
/// copied to return_pointer, at most return_size bytes, after it is dropped.
fn memory_info<S: MemoryStorage>(
    manager: &MemoryManager<S>,
    file: FileId,
    argument: &[u8],
    staging: &mut [u8],
) -> Result<After> {
    check_size(argument, INFO_BYTES)?;

    let user = read_u64(argument, 0)?;
    let size = read_u32(argument, 8)? as usize;
    let info = manager.memory_info();
    staging.fill(0);

    let length = match read_u32(argument, 12)? {
        INFO_VRAM_USAGE => write_u64(staging, 0, info.vram_used).map(|()| 8)?,
        INFO_GTT_USAGE => write_u64(staging, 0, info.gtt_used).map(|()| 8)?,
        INFO_VIS_VRAM_USAGE => write_u64(staging, 0, info.visible_used).map(|()| 8)?,
        INFO_GDS_CONFIG => {
            // drm_amdgpu_info_gds: only the compute partition fields are set upstream.
            write_u32(staging, 4, OnChip::Gds.units())?;
            write_u32(staging, 8, OnChip::Gds.units())?;
            write_u32(staging, 16, OnChip::Gws.units())?;
            write_u32(staging, 24, OnChip::Oa.units())?;
            32
        }
        INFO_VRAM_GTT => {
            write_u64(staging, 0, info.vram_usable)?;
            write_u64(staging, 8, info.visible_usable)?;
            write_u64(staging, 16, info.gtt_usable)?;
            24
        }
        INFO_MEMORY => {
            let heaps = [
                (info.vram_total, info.vram_usable, info.vram_used),
                (info.visible_total, info.visible_usable, info.visible_used),
                (info.gtt_total, info.gtt_usable, info.gtt_used),
            ];

            for (index, (total, usable, used)) in heaps.into_iter().enumerate() {
                let base = index * 32;
                write_u64(staging, base, total)?;
                write_u64(staging, base + 8, usable)?;
                write_u64(staging, base + 16, used)?;
                write_u64(staging, base + 24, usable * 3 / 4)?;
            }

            96
        }
        INFO_GPUVM_FAULT => {
            let fault = manager.last_fault(file)?;
            write_u64(staging, 0, fault.address)?;
            write_u32(staging, 8, fault.status)?;
            write_u32(staging, 12, fault.vmhub)?;
            16
        }
        _ => return Err(Error::InvalidArgument),
    };

    Ok(After::CopyOut { user, length: length.min(size) })
}

/// amdgpu_gem_create_ioctl.
fn gem_create<S: MemoryStorage, B: MemoryBridge, F: FenceOps>(
    manager: &mut MemoryManager<S>,
    bridge: &mut B,
    fences: &mut F,
    file: FileId,
    argument: &mut [u8],
) -> Result<After> {
    check_size(argument, GEM_CREATE_BYTES)?;

    let size = read_u64(argument, 0)?;
    let alignment = read_u64(argument, 8)?;
    let domains = read_u64(argument, 16)?;
    let mut flags = read_u64(argument, 24)?;

    if flags & !create::SETTABLE_MASK != 0 {
        return Err(Error::InvalidArgument);
    }

    if domains & !(DOMAIN_MASK as u64) != 0 || !domains_are_valid(domains as u32) {
        return Err(Error::InvalidArgument);
    }

    // TMZ is off on Navi 31 dGPUs (amdgpu_gmc_tmz_set lists no GC 11.0.0).
    if flags & create::ENCRYPTED != 0 {
        return Err(Error::InvalidArgument);
    }

    flags |= create::VRAM_CLEARED;

    if domains as u32 == DOMAIN_DOORBELL {
        let (_, handle) = manager.create_doorbell(bridge, file, size, flags)?;

        argument[..GEM_CREATE_BYTES].fill(0);
        write_u32(argument, 0, handle)?;

        return Ok(After::Nothing);
    }

    if domains as u32 & (DOMAIN_GDS | DOMAIN_GWS | DOMAIN_OA) != 0 {
        if flags & create::VM_ALWAYS_VALID != 0 {
            return Err(Error::InvalidArgument);
        }

        flags |= create::NO_CPU_ACCESS;

        let pool = match domains as u32 {
            DOMAIN_GDS => OnChip::Gds,
            DOMAIN_GWS => OnChip::Gws,
            _ => OnChip::Oa,
        };
        let (_, handle) = manager.create_onchip(bridge, file, pool, size, alignment, flags)?;

        argument[..GEM_CREATE_BYTES].fill(0);
        write_u32(argument, 0, handle)?;

        return Ok(After::Nothing);
    }

    let request = CreateRequest { size, alignment, domains: domains as u32, flags };
    let (_, handle) = manager.create(bridge, fences, file, &request)?;

    argument[..GEM_CREATE_BYTES].fill(0);
    write_u32(argument, 0, handle)?;

    Ok(After::Nothing)
}

fn lookup_id<S: MemoryStorage, B: MemoryBridge>(
    manager: &MemoryManager<S>,
    bridge: &mut B,
    file: FileId,
    handle: u32,
) -> Result<BoId> {
    Ok(manager.lookup(bridge, file, handle)?.id)
}

/// amdgpu_gem_mmap_ioctl through amdgpu_mode_dumb_mmap.
fn gem_mmap<S: MemoryStorage, B: MemoryBridge>(
    manager: &mut MemoryManager<S>,
    bridge: &mut B,
    file: FileId,
    argument: &mut [u8],
) -> Result<After> {
    check_size(argument, GEM_MMAP_BYTES)?;

    let handle = read_u32(argument, 0)?;
    argument[..GEM_MMAP_BYTES].fill(0);

    let id = lookup_id(manager, bridge, file, handle)?;
    let offset = manager.mmap_offset(bridge, id)?;
    write_u64(argument, 0, offset)?;

    Ok(After::Nothing)
}

/// amdgpu_gem_wait_idle_ioctl: the fences are taken under the lock and waited for after
/// it; status 1 means still busy. The domain field stays zero, as upstream leaves it.
fn gem_wait_idle<S: MemoryStorage, B: MemoryBridge>(
    manager: &mut MemoryManager<S>,
    bridge: &mut B,
    file: FileId,
    argument: &mut [u8],
) -> Result<After> {
    check_size(argument, GEM_WAIT_IDLE_BYTES)?;

    let handle = read_u32(argument, 0)?;
    let timeout_ns = read_u64(argument, 8)?;
    let id = lookup_id(manager, bridge, file, handle)?;
    let (own, vm) = manager.idle_fences(id)?;

    Ok(After::Wait { sets: [own, vm], timeout_ns })
}

/// amdgpu_gem_metadata_ioctl. An unknown op returns -1 (EPERM), as upstream's
/// uninitialised result does.
fn gem_metadata<S: MemoryStorage, B: MemoryBridge>(
    manager: &mut MemoryManager<S>,
    bridge: &mut B,
    file: FileId,
    argument: &mut [u8],
) -> Result<After> {
    check_size(argument, GEM_METADATA_BYTES)?;

    let handle = read_u32(argument, 0)?;
    let op = read_u32(argument, 4)?;
    let id = lookup_id(manager, bridge, file, handle)?;

    match op {
        METADATA_OP_GET => {
            let (tiling, metadata) = manager.metadata(id)?;
            write_u64(argument, METADATA_TILING, tiling)?;
            write_u64(argument, METADATA_FLAGS, metadata.flags)?;
            write_u32(argument, METADATA_SIZE, metadata.size_bytes)?;

            for (index, value) in metadata.data.iter().enumerate() {
                write_u32(argument, METADATA_DATA + index * 4, *value)?;
            }
        }
        METADATA_OP_SET => {
            let size_bytes = read_u32(argument, METADATA_SIZE)?;
            let tiling = read_u64(argument, METADATA_TILING)?;
            let flags = read_u64(argument, METADATA_FLAGS)?;
            let mut data = [0u32; METADATA_DWORDS];

            for (index, value) in data.iter_mut().enumerate() {
                *value = read_u32(argument, METADATA_DATA + index * 4)?;
            }

            manager.set_metadata(id, tiling, flags, &data, size_bytes)?;
        }
        _ => return Err(Error::NotPermitted),
    }

    Ok(After::Nothing)
}

/// The decoded GEM_VA arguments.
struct VaArguments {
    handle: u32,
    operation: VaOperation,
    flags: u32,
    va: u64,
    offset: u64,
    size: u64,
    point: u64,
    timeline: u32,
}

/// amdgpu_gem_va_ioctl's checks, in its order: VA range, flags, operation, then the
/// DELAY_UPDATE and timeline combination.
fn parse_va(argument: &[u8], max_pfn: u64) -> Result<VaArguments> {
    const VALID_FLAGS: u32 =
        VM_DELAY_UPDATE | VM_PAGE_READABLE | VM_PAGE_WRITEABLE | VM_PAGE_EXECUTABLE | VM_MTYPE_MASK | VM_PAGE_NOALLOC;
    const PRT_FLAGS: u32 = VM_DELAY_UPDATE | VM_PAGE_PRT;

    check_size(argument, GEM_VA_BYTES)?;

    let size = read_u64(argument, VA_SIZE)?;
    let va = check_va_range(read_u64(argument, VA_ADDRESS)?, size, max_pfn)?;
    let flags = read_u32(argument, VA_FLAGS)?;

    if flags & !VALID_FLAGS != 0 && flags & !PRT_FLAGS != 0 {
        return Err(Error::InvalidArgument);
    }

    let operation = match read_u32(argument, VA_OPERATION)? {
        1 => VaOperation::Map,
        2 => VaOperation::Unmap,
        3 => VaOperation::Clear,
        4 => VaOperation::Replace,
        _ => return Err(Error::InvalidArgument),
    };

    let timeline = read_u32(argument, VA_TIMELINE_SYNCOBJ)?;

    if flags & VM_DELAY_UPDATE != 0 && timeline != 0 {
        return Err(Error::InvalidArgument);
    }

    Ok(VaArguments {
        handle: read_u32(argument, 0)?,
        operation,
        flags,
        va,
        offset: read_u64(argument, VA_OFFSET)?,
        size,
        point: read_u64(argument, VA_TIMELINE_POINT)?,
        timeline,
    })
}

/// The range a GEM_VA UNMAP, CLEAR or REPLACE removes, for the user-queue check that
/// runs before it (amdgpu_userq_gem_va_unmap_validate); None for anything else.
pub fn va_unmap_range(ioctl: AmdgpuIoctl, argument: &[u8]) -> Option<(u64, u64)> {
    if ioctl != AmdgpuIoctl::GemVa || argument.len() < GEM_VA_BYTES {
        return None;
    }

    match read_u32(argument, VA_OPERATION).ok()? {
        2..=4 => Some((read_u64(argument, VA_ADDRESS).ok()?, read_u64(argument, VA_SIZE).ok()?)),
        _ => None,
    }
}

/// amdgpu_gem_va_ioctl, locked part. Tables are written by CPU before it returns, so
/// the timeline sync object gets an already signalled fence.
fn gem_va<S: MemoryStorage, B: MemoryBridge, F: FenceOps>(
    manager: &mut MemoryManager<S>,
    bridge: &mut B,
    fences: &mut F,
    file: FileId,
    argument: &mut [u8],
) -> Result<After> {
    let arguments = parse_va(argument, manager.max_pfn)?;

    let bo = if arguments.operation != VaOperation::Clear && arguments.flags & VM_PAGE_PRT == 0 {
        Some(lookup_id(manager, bridge, file, arguments.handle)?)
    } else {
        None
    };

    let request = VaRequest {
        operation: arguments.operation,
        bo,
        va: arguments.va,
        offset: arguments.offset,
        size: arguments.size,
        flags: arguments.flags,
    };
    manager.gem_va(bridge, fences, file, &request)?;

    if arguments.timeline != 0 {
        return Ok(After::Signal { handle: arguments.timeline, point: arguments.point });
    }

    Ok(After::Nothing)
}

/// amdgpu_gem_op_ioctl. Copy-outs land in staging (staging_bytes long) and are copied
/// to the user pointer after the lock.
fn gem_op<S: MemoryStorage, B: MemoryBridge>(
    manager: &mut MemoryManager<S>,
    bridge: &mut B,
    file: FileId,
    argument: &mut [u8],
    staging: &mut [u8],
) -> Result<After> {
    check_size(argument, GEM_OP_BYTES)?;

    let handle = read_u32(argument, 0)?;
    let op = read_u32(argument, 4)?;
    let value = read_u64(argument, 8)?;
    let capacity = read_u32(argument, 16)?;

    if read_u32(argument, 20)? != 0 {
        return Err(Error::InvalidArgument);
    }

    let bo = manager.lookup(bridge, file, handle)?;

    match op {
        GEM_OP_GET_GEM_CREATE_INFO => {
            let info = staging.get_mut(..GEM_CREATE_BYTES).ok_or(Error::InvalidArgument)?;
            write_u64(info, 0, bo.size())?;
            write_u64(info, 8, manager.alignment(bo.id)?)?;
            write_u64(info, 16, bo.preferred_domains() as u64)?;
            write_u64(info, 24, bo.flags())?;

            Ok(After::CopyOut { user: value, length: GEM_CREATE_BYTES })
        }
        GEM_OP_SET_PLACEMENT => {
            manager.set_placement(bo.id, value)?;

            Ok(After::Nothing)
        }
        GEM_OP_GET_MAPPING_INFO => {
            // Entries are copied only when they all fit; the count always comes back.
            let mut written = 0usize;

            let total = manager.for_each_mapping(file, bo.id, |address, size, offset, flags| {
                if written < capacity as usize {
                    let start = written * GEM_VM_ENTRY_BYTES;

                    if let Some(entry) = staging.get_mut(start..start + GEM_VM_ENTRY_BYTES) {
                        for (index, field) in [address, size, offset, flags].iter().enumerate() {
                            entry[index * 8..index * 8 + 8].copy_from_slice(&field.to_le_bytes());
                        }
                    }
                }

                written += 1;
            })?;

            write_u32(argument, 16, total)?;

            if total > 0 && total <= capacity {
                return Ok(After::CopyOut { user: value, length: total as usize * GEM_VM_ENTRY_BYTES });
            }

            Ok(After::Nothing)
        }
        _ => Err(Error::InvalidArgument),
    }
}
