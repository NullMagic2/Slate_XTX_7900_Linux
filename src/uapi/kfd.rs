//! Module: slate_xtx::uapi::kfd
//! Purpose: the KFD ioctl table, argument layouts and the checks made before any state.
//! Created: 2026-12-09
//! Ported from: include/uapi/linux/kfd_ioctl.h (KFD_IOCTL 1.23) and kfd_chardev.c
//! (amdkfd_ioctls, kfd_ioctl, set_queue_properties_from_user), Linux 7.4-rc6.
//! Architecture: kernel/kfd_bridge.c asks shape for the table size and direction of a
//! command number, copies the argument in, and kernel/kfd.rs decodes it with these
//! readers. Nothing here touches process, memory or device state.

use crate::error::{Error, Result};
use crate::uapi::gem;

/// Little-endian field access to a copied-in argument, for this module and kernel/kfd.rs.
pub fn read_u32(buffer: &[u8], offset: usize) -> Result<u32> {
    gem::read_u32(buffer, offset)
}

pub fn read_u64(buffer: &[u8], offset: usize) -> Result<u64> {
    gem::read_u64(buffer, offset)
}

pub fn write_u32(buffer: &mut [u8], offset: usize, value: u32) -> Result<()> {
    gem::write_u32(buffer, offset, value)
}

pub fn write_u64(buffer: &mut [u8], offset: usize, value: u64) -> Result<()> {
    gem::write_u64(buffer, offset, value)
}

/// KFD_IOCTL_MAJOR_VERSION and KFD_IOCTL_MINOR_VERSION of the reference kernel.
pub const IOCTL_MAJOR_VERSION: u32 = 1;
pub const IOCTL_MINOR_VERSION: u32 = 23;

/// AMDKFD_COMMAND_START and AMDKFD_COMMAND_END.
pub const COMMAND_START: u32 = 0x01;
pub const COMMAND_END: u32 = 0x29;

/// _IOC_WRITE and _IOC_READ as the table's direction bits (asm-generic/ioctl.h).
pub const DIR_IN: u32 = 1;
pub const DIR_OUT: u32 = 2;
/// Shape word: the size in the low bits, VALID for a known command (CREATE_PROCESS
/// has no argument at all), the direction above DIR_SHIFT; mirrored in bridge.h.
pub const DIR_SHIFT: u32 = 30;
pub const SHAPE_VALID: u32 = 1 << 29;
pub const SIZE_MASK: u32 = SHAPE_VALID - 1;
/// The largest argument any command takes (kfd_ioctl_get_process_apertures_args).
pub const MAX_ARG_BYTES: usize = 400;

/// The KFD command numbers of amdkfd_ioctls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum KfdIoctl {
    GetVersion = 0x01,
    CreateQueue = 0x02,
    DestroyQueue = 0x03,
    SetMemoryPolicy = 0x04,
    GetClockCounters = 0x05,
    GetProcessApertures = 0x06,
    UpdateQueue = 0x07,
    CreateEvent = 0x08,
    DestroyEvent = 0x09,
    SetEvent = 0x0A,
    ResetEvent = 0x0B,
    WaitEvents = 0x0C,
    DbgRegisterDeprecated = 0x0D,
    DbgUnregisterDeprecated = 0x0E,
    DbgAddressWatchDeprecated = 0x0F,
    DbgWaveControlDeprecated = 0x10,
    SetScratchBackingVa = 0x11,
    GetTileConfig = 0x12,
    SetTrapHandler = 0x13,
    GetProcessAperturesNew = 0x14,
    AcquireVm = 0x15,
    AllocMemoryOfGpu = 0x16,
    FreeMemoryOfGpu = 0x17,
    MapMemoryToGpu = 0x18,
    UnmapMemoryFromGpu = 0x19,
    SetCuMask = 0x1A,
    GetQueueWaveState = 0x1B,
    GetDmabufInfo = 0x1C,
    ImportDmabuf = 0x1D,
    AllocQueueGws = 0x1E,
    SmiEvents = 0x1F,
    Svm = 0x20,
    SetXnackMode = 0x21,
    CriuOp = 0x22,
    AvailableMemory = 0x23,
    ExportDmabuf = 0x24,
    RuntimeEnable = 0x25,
    DbgTrap = 0x26,
    CreateProcess = 0x27,
    Profiler = 0x28,
}

/// One amdkfd_ioctls entry: the number, its argument size and the direction of its cmd.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Command {
    pub ioctl: KfdIoctl,
    pub size: u32,
    pub dir: u32,
}

const fn command(ioctl: KfdIoctl, size: u32, dir: u32) -> Command {
    Command { ioctl, size, dir }
}

const RW: u32 = DIR_IN | DIR_OUT;

/// amdkfd_ioctls in number order; sizes are the sizeof of each argument structure.
pub const COMMANDS: [Command; (COMMAND_END - COMMAND_START) as usize] = [
    command(KfdIoctl::GetVersion, 8, DIR_OUT),
    command(KfdIoctl::CreateQueue, 96, RW),
    command(KfdIoctl::DestroyQueue, 8, RW),
    command(KfdIoctl::SetMemoryPolicy, 32, DIR_IN),
    command(KfdIoctl::GetClockCounters, 40, RW),
    command(KfdIoctl::GetProcessApertures, 400, DIR_OUT),
    command(KfdIoctl::UpdateQueue, 24, DIR_IN),
    command(KfdIoctl::CreateEvent, 32, RW),
    command(KfdIoctl::DestroyEvent, 8, DIR_IN),
    command(KfdIoctl::SetEvent, 8, DIR_IN),
    command(KfdIoctl::ResetEvent, 8, DIR_IN),
    command(KfdIoctl::WaitEvents, 24, RW),
    command(KfdIoctl::DbgRegisterDeprecated, 8, DIR_IN),
    command(KfdIoctl::DbgUnregisterDeprecated, 8, DIR_IN),
    command(KfdIoctl::DbgAddressWatchDeprecated, 16, DIR_IN),
    command(KfdIoctl::DbgWaveControlDeprecated, 16, DIR_IN),
    command(KfdIoctl::SetScratchBackingVa, 16, RW),
    command(KfdIoctl::GetTileConfig, 40, RW),
    command(KfdIoctl::SetTrapHandler, 24, DIR_IN),
    command(KfdIoctl::GetProcessAperturesNew, 16, RW),
    command(KfdIoctl::AcquireVm, 8, DIR_IN),
    command(KfdIoctl::AllocMemoryOfGpu, 40, RW),
    command(KfdIoctl::FreeMemoryOfGpu, 8, DIR_IN),
    command(KfdIoctl::MapMemoryToGpu, 24, RW),
    command(KfdIoctl::UnmapMemoryFromGpu, 24, RW),
    command(KfdIoctl::SetCuMask, 16, DIR_IN),
    command(KfdIoctl::GetQueueWaveState, 24, RW),
    command(KfdIoctl::GetDmabufInfo, 32, RW),
    command(KfdIoctl::ImportDmabuf, 24, RW),
    command(KfdIoctl::AllocQueueGws, 16, RW),
    command(KfdIoctl::SmiEvents, 8, RW),
    command(KfdIoctl::Svm, 24, RW),
    command(KfdIoctl::SetXnackMode, 4, RW),
    command(KfdIoctl::CriuOp, 56, RW),
    command(KfdIoctl::AvailableMemory, 16, RW),
    command(KfdIoctl::ExportDmabuf, 16, RW),
    command(KfdIoctl::RuntimeEnable, 16, RW),
    command(KfdIoctl::DbgTrap, 32, RW),
    command(KfdIoctl::CreateProcess, 0, 0),
    command(KfdIoctl::Profiler, 16, RW),
];

/// The table entry of a command number (_IOC_NR of the user's cmd), as kfd_ioctl looks it up.
pub fn command_of(number: u32) -> Option<Command> {
    if !(COMMAND_START..COMMAND_END).contains(&number) {
        return None;
    }

    COMMANDS.get((number - COMMAND_START) as usize).copied()
}

/// The shape word kernel/kfd_bridge.c copies by: size and direction, 0 when unknown.
pub fn shape(number: u32) -> u32 {
    match command_of(number) {
        Some(command) => (command.size & SIZE_MASK) | SHAPE_VALID | (command.dir << DIR_SHIFT),
        None => 0,
    }
}

// ---- argument offsets of kfd_ioctl.h

/// struct kfd_ioctl_create_queue_args.
pub mod create_queue {
    pub const RING_BASE_ADDRESS: usize = 0;
    pub const WRITE_POINTER_ADDRESS: usize = 8;
    pub const READ_POINTER_ADDRESS: usize = 16;
    pub const DOORBELL_OFFSET: usize = 24;
    pub const RING_SIZE: usize = 32;
    pub const GPU_ID: usize = 36;
    pub const QUEUE_TYPE: usize = 40;
    pub const QUEUE_PERCENTAGE: usize = 44;
    pub const QUEUE_PRIORITY: usize = 48;
    pub const QUEUE_ID: usize = 52;
    pub const EOP_BUFFER_ADDRESS: usize = 56;
    pub const EOP_BUFFER_SIZE: usize = 64;
    pub const CTX_SAVE_RESTORE_ADDRESS: usize = 72;
    pub const CTX_SAVE_RESTORE_SIZE: usize = 80;
    pub const CTL_STACK_SIZE: usize = 84;
    pub const SDMA_ENGINE_ID: usize = 88;
    pub const METADATA_RING_SIZE: usize = 92;
}

/// KFD_IOC_QUEUE_TYPE_*.
pub const QUEUE_TYPE_COMPUTE: u32 = 0x0;
pub const QUEUE_TYPE_SDMA: u32 = 0x1;
pub const QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
pub const QUEUE_TYPE_SDMA_XGMI: u32 = 0x3;
pub const QUEUE_TYPE_SDMA_BY_ENG_ID: u32 = 0x4;

/// KFD_MAX_QUEUE_PERCENTAGE, KFD_MAX_QUEUE_PRIORITY and KFD_MIN_QUEUE_RING_SIZE.
pub const MAX_QUEUE_PERCENTAGE: u32 = 100;
pub const MAX_QUEUE_PRIORITY: u32 = 15;
pub const MIN_QUEUE_RING_SIZE: u32 = 1024;
/// The queue percentage keeps the percentage in its low byte (bits 8-15 name a PM4 XCC).
const QUEUE_PERCENTAGE_MASK: u32 = 0xff;

/// The engine class of a KFD queue (enum kfd_queue_type as the ioctl sets it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueueKind {
    #[default]
    Compute,
    Sdma,
    SdmaXgmi,
    SdmaByEngineId,
}

/// KFD_QUEUE_FORMAT_PM4 or KFD_QUEUE_FORMAT_AQL.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueueFormat {
    #[default]
    Pm4,
    Aql,
}

/// struct queue_properties as set_queue_properties_from_user fills it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueArgs {
    pub gpu_id: u32,
    pub kind: QueueKind,
    pub format: QueueFormat,
    pub queue_percent: u32,
    pub priority: u32,
    pub queue_address: u64,
    pub queue_size: u64,
    pub metadata_queue_size: u64,
    pub read_ptr: u64,
    pub write_ptr: u64,
    pub eop_address: u64,
    pub eop_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub sdma_engine_id: u32,
}

/// The highest user address access_ok accepts on x86_64 (TASK_SIZE_MAX with 4-level paging).
pub const USER_ADDRESS_LIMIT: u64 = (1 << 47) - 4096;

/// access_ok for a range of user memory.
pub fn user_range_ok(address: u64, bytes: u64) -> bool {
    address.checked_add(bytes).is_some_and(|end| end <= USER_ADDRESS_LIMIT)
}

impl QueueArgs {
    /// set_queue_properties_from_user: the checks and the clamp of a small ring. The
    /// clamp is written back to the argument, as upstream changes args->ring_size.
    pub fn parse(argument: &mut [u8]) -> Result<QueueArgs> {
        use create_queue as f;

        let percentage = read_u32(argument, f::QUEUE_PERCENTAGE)?;
        let priority = read_u32(argument, f::QUEUE_PRIORITY)?;
        let ring_base = read_u64(argument, f::RING_BASE_ADDRESS)?;
        let mut ring_size = read_u32(argument, f::RING_SIZE)?;
        let metadata_ring_size = read_u32(argument, f::METADATA_RING_SIZE)?;
        let read_ptr = read_u64(argument, f::READ_POINTER_ADDRESS)?;
        let write_ptr = read_u64(argument, f::WRITE_POINTER_ADDRESS)?;
        let eop_address = read_u64(argument, f::EOP_BUFFER_ADDRESS)?;
        let ctx_address = read_u64(argument, f::CTX_SAVE_RESTORE_ADDRESS)?;
        let queue_type = read_u32(argument, f::QUEUE_TYPE)?;

        if percentage & QUEUE_PERCENTAGE_MASK > MAX_QUEUE_PERCENTAGE || priority > MAX_QUEUE_PRIORITY {
            return Err(Error::InvalidArgument);
        }

        if ring_base != 0 && !user_range_ok(ring_base, 8) {
            return Err(Error::Fault);
        }

        if ring_size != 0 && !ring_size.is_power_of_two() {
            return Err(Error::InvalidArgument);
        }

        if ring_size < MIN_QUEUE_RING_SIZE {
            ring_size = MIN_QUEUE_RING_SIZE;
            write_u32(argument, f::RING_SIZE, ring_size)?;
        }

        if metadata_ring_size != 0 && !metadata_ring_size.is_power_of_two() {
            return Err(Error::InvalidArgument);
        }

        let pointer_ok = |address: u64| user_range_ok(address, 4);
        if !pointer_ok(read_ptr) || !pointer_ok(write_ptr) {
            return Err(Error::Fault);
        }

        if (eop_address != 0 && !pointer_ok(eop_address)) || (ctx_address != 0 && !pointer_ok(ctx_address)) {
            return Err(Error::Fault);
        }

        let (kind, format) = match queue_type {
            QUEUE_TYPE_COMPUTE => (QueueKind::Compute, QueueFormat::Pm4),
            QUEUE_TYPE_COMPUTE_AQL => (QueueKind::Compute, QueueFormat::Aql),
            QUEUE_TYPE_SDMA => (QueueKind::Sdma, QueueFormat::Pm4),
            QUEUE_TYPE_SDMA_XGMI => (QueueKind::SdmaXgmi, QueueFormat::Pm4),
            QUEUE_TYPE_SDMA_BY_ENG_ID => (QueueKind::SdmaByEngineId, QueueFormat::Pm4),
            _ => return Err(Error::KernelNotSupported),
        };

        Ok(QueueArgs {
            gpu_id: read_u32(argument, f::GPU_ID)?,
            kind,
            format,
            queue_percent: percentage & QUEUE_PERCENTAGE_MASK,
            priority,
            queue_address: ring_base,
            queue_size: ring_size as u64,
            metadata_queue_size: if format == QueueFormat::Aql { metadata_ring_size as u64 } else { 0 },
            read_ptr,
            write_ptr,
            eop_address,
            eop_size: read_u64(argument, f::EOP_BUFFER_SIZE)?,
            ctx_save_restore_address: ctx_address,
            ctx_save_restore_size: read_u32(argument, f::CTX_SAVE_RESTORE_SIZE)?,
            ctl_stack_size: read_u32(argument, f::CTL_STACK_SIZE)?,
            sdma_engine_id: read_u32(argument, f::SDMA_ENGINE_ID)?,
        })
    }
}

/// kfd_ioctl_create_queue's outputs: the queue id and the doorbell mmap offset.
pub fn write_queue_created(argument: &mut [u8], queue_id: u32, doorbell_offset: u64) -> Result<()> {
    write_u32(argument, create_queue::QUEUE_ID, queue_id)?;
    write_u64(argument, create_queue::DOORBELL_OFFSET, doorbell_offset)
}

/// struct kfd_ioctl_update_queue_args.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdateQueueArgs {
    pub queue_id: u32,
    pub queue_address: u64,
    pub queue_size: u64,
    pub queue_percent: u32,
    pub priority: u32,
}

impl UpdateQueueArgs {
    /// kfd_ioctl_update_queue's checks (the ring may be zero to suspend the queue).
    pub fn parse(argument: &[u8]) -> Result<UpdateQueueArgs> {
        let ring_base = read_u64(argument, 0)?;
        let queue_id = read_u32(argument, 8)?;
        let ring_size = read_u32(argument, 12)?;
        let percentage = read_u32(argument, 16)?;
        let priority = read_u32(argument, 20)?;

        if percentage > MAX_QUEUE_PERCENTAGE || priority > MAX_QUEUE_PRIORITY {
            return Err(Error::InvalidArgument);
        }

        if ring_base != 0 && !user_range_ok(ring_base, 8) {
            return Err(Error::Fault);
        }

        if ring_size != 0 && !ring_size.is_power_of_two() {
            return Err(Error::InvalidArgument);
        }

        Ok(UpdateQueueArgs {
            queue_id,
            queue_address: ring_base,
            queue_size: ring_size as u64,
            queue_percent: percentage,
            priority,
        })
    }
}

// ---- memory

/// KFD_IOC_ALLOC_MEM_FLAGS_*.
pub mod alloc_flags {
    pub const VRAM: u32 = 1 << 0;
    pub const GTT: u32 = 1 << 1;
    pub const USERPTR: u32 = 1 << 2;
    pub const DOORBELL: u32 = 1 << 3;
    pub const MMIO_REMAP: u32 = 1 << 4;
    pub const WRITABLE: u32 = 1 << 31;
    pub const EXECUTABLE: u32 = 1 << 30;
    pub const PUBLIC: u32 = 1 << 29;
    pub const NO_SUBSTITUTE: u32 = 1 << 28;
    pub const AQL_QUEUE_MEM: u32 = 1 << 27;
    pub const COHERENT: u32 = 1 << 26;
    pub const UNCACHED: u32 = 1 << 25;
    pub const EXT_COHERENT: u32 = 1 << 24;
    pub const CONTIGUOUS: u32 = 1 << 23;
    /// The memory types, of which exactly one is set.
    pub const TYPE_MASK: u32 = VRAM | GTT | USERPTR | DOORBELL | MMIO_REMAP;
}

/// struct kfd_ioctl_alloc_memory_of_gpu_args.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocArgs {
    pub va_addr: u64,
    pub size: u64,
    /// The user address for USERPTR allocations.
    pub user_address: u64,
    pub gpu_id: u32,
    pub flags: u32,
}

impl AllocArgs {
    /// kfd_ioctl_alloc_memory_of_gpu's argument checks: a size, one memory type and,
    /// for doorbell and MMIO, exactly one page.
    pub fn parse(argument: &[u8]) -> Result<AllocArgs> {
        let args = AllocArgs {
            va_addr: read_u64(argument, 0)?,
            size: read_u64(argument, 8)?,
            user_address: read_u64(argument, 24)?,
            gpu_id: read_u32(argument, 32)?,
            flags: read_u32(argument, 36)?,
        };

        if args.size == 0 {
            return Err(Error::InvalidArgument);
        }

        if (args.flags & alloc_flags::TYPE_MASK).count_ones() != 1 {
            return Err(Error::InvalidArgument);
        }

        Ok(args)
    }
}

/// kfd_ioctl_alloc_memory_of_gpu's outputs.
pub fn write_alloc_result(argument: &mut [u8], handle: u64, mmap_offset: u64) -> Result<()> {
    write_u64(argument, 16, handle)?;
    write_u64(argument, 24, mmap_offset)
}

/// struct kfd_ioctl_map_memory_to_gpu_args and its unmap twin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapArgs {
    pub handle: u64,
    pub device_ids: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

/// Device ids one map call may name (upstream bounds it by the node count; Slate has one).
pub const MAX_MAP_DEVICES: u32 = 64;

impl MapArgs {
    pub fn parse(argument: &[u8]) -> Result<MapArgs> {
        let args = MapArgs {
            handle: read_u64(argument, 0)?,
            device_ids: read_u64(argument, 8)?,
            n_devices: read_u32(argument, 16)?,
            n_success: read_u32(argument, 20)?,
        };

        if args.n_devices == 0 || args.n_success > args.n_devices || args.n_devices > MAX_MAP_DEVICES {
            return Err(Error::InvalidArgument);
        }

        Ok(args)
    }
}

pub fn write_n_success(argument: &mut [u8], n_success: u32) -> Result<()> {
    write_u32(argument, 20, n_success)
}

/// The GPU id half of a KFD memory handle (MAKE_HANDLE: gpu_id << 32 | idr id).
pub const fn make_handle(gpu_id: u32, index: u32) -> u64 {
    (gpu_id as u64) << 32 | index as u64
}

pub const fn handle_gpu_id(handle: u64) -> u32 {
    (handle >> 32) as u32
}

pub const fn handle_index(handle: u64) -> u32 {
    handle as u32
}

// ---- mmap offsets (kfd_priv.h KFD_MMAP_*)

pub const MMAP_TYPE_SHIFT: u32 = 62;
pub const MMAP_TYPE_MASK: u64 = 0x3 << MMAP_TYPE_SHIFT;
pub const MMAP_TYPE_DOORBELL: u64 = 0x3 << MMAP_TYPE_SHIFT;
pub const MMAP_TYPE_EVENTS: u64 = 0x2 << MMAP_TYPE_SHIFT;
pub const MMAP_TYPE_RESERVED_MEM: u64 = 0x1 << MMAP_TYPE_SHIFT;
pub const MMAP_TYPE_MMIO: u64 = 0x0 << MMAP_TYPE_SHIFT;
pub const MMAP_GPU_ID_SHIFT: u32 = 46;
pub const MMAP_GPU_ID_MASK: u64 = ((1 << 16) - 1) << MMAP_GPU_ID_SHIFT;

/// KFD_MMAP_GPU_ID.
pub const fn mmap_gpu_id(gpu_id: u32) -> u64 {
    ((gpu_id as u64) << MMAP_GPU_ID_SHIFT) & MMAP_GPU_ID_MASK
}

/// KFD_MMAP_GET_GPU_ID.
pub const fn mmap_get_gpu_id(offset: u64) -> u32 {
    ((offset & MMAP_GPU_ID_MASK) >> MMAP_GPU_ID_SHIFT) as u32
}

// ---- events

/// KFD_IOC_EVENT_*.
pub const EVENT_SIGNAL: u32 = 0;
pub const EVENT_NODECHANGE: u32 = 1;
pub const EVENT_DEVICESTATECHANGE: u32 = 2;
pub const EVENT_HW_EXCEPTION: u32 = 3;
pub const EVENT_SYSTEM_EVENT: u32 = 4;
pub const EVENT_DEBUG_EVENT: u32 = 5;
pub const EVENT_PROFILE_EVENT: u32 = 6;
pub const EVENT_QUEUE_EVENT: u32 = 7;
pub const EVENT_MEMORY: u32 = 8;

/// KFD_IOC_WAIT_RESULT_*.
pub const WAIT_COMPLETE: u32 = 0;
pub const WAIT_TIMEOUT: u32 = 1;
pub const WAIT_FAIL: u32 = 2;

/// KFD_SIGNAL_EVENT_LIMIT: slots in the event page.
pub const SIGNAL_EVENT_LIMIT: u32 = 4096;

/// sizeof(struct kfd_event_data) and its field offsets.
pub const EVENT_DATA_BYTES: usize = 48;
pub mod event_data {
    pub const NOT_PRESENT: usize = 0;
    pub const READ_ONLY: usize = 4;
    pub const NO_EXECUTE: usize = 8;
    pub const IMPRECISE: usize = 12;
    pub const VA: usize = 16;
    pub const MEMORY_GPU_ID: usize = 24;
    pub const ERROR_TYPE: usize = 28;
    /// kfd_hsa_hw_exception_data overlays the memory exception data.
    pub const RESET_TYPE: usize = 0;
    pub const RESET_CAUSE: usize = 4;
    pub const MEMORY_LOST: usize = 8;
    pub const HW_GPU_ID: usize = 12;
    /// kfd_hsa_signal_event_data.last_event_age.
    pub const LAST_EVENT_AGE: usize = 0;
    pub const EXT: usize = 32;
    pub const EVENT_ID: usize = 40;
}

/// struct kfd_ioctl_create_event_args.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateEventArgs {
    /// In: the event page's memory handle with the first signal event on a dGPU.
    pub event_page_offset: u64,
    pub event_type: u32,
    pub auto_reset: bool,
    pub node_id: u32,
}

impl CreateEventArgs {
    pub fn parse(argument: &[u8]) -> Result<CreateEventArgs> {
        Ok(CreateEventArgs {
            event_page_offset: read_u64(argument, 0)?,
            event_type: read_u32(argument, 12)?,
            auto_reset: read_u32(argument, 16)? != 0,
            node_id: read_u32(argument, 20)?,
        })
    }
}

/// kfd_ioctl_create_event's outputs.
pub fn write_event_created(argument: &mut [u8], page_offset: u64, trigger: u32, id: u32, slot: u32) -> Result<()> {
    write_u64(argument, 0, page_offset)?;
    write_u32(argument, 8, trigger)?;
    write_u32(argument, 24, id)?;
    write_u32(argument, 28, slot)
}

/// struct kfd_ioctl_wait_events_args.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitArgs {
    pub events_ptr: u64,
    pub num_events: u32,
    pub wait_for_all: bool,
    pub timeout_ms: u32,
}

/// Events one wait may name: the signal limit plus the other kinds, as kfd_wait_on_events
/// has no bound of its own beyond what kcalloc accepts.
pub const MAX_WAIT_EVENTS: u32 = SIGNAL_EVENT_LIMIT * 2;

impl WaitArgs {
    pub fn parse(argument: &[u8]) -> Result<WaitArgs> {
        let args = WaitArgs {
            events_ptr: read_u64(argument, 0)?,
            num_events: read_u32(argument, 8)?,
            wait_for_all: read_u32(argument, 12)? != 0,
            timeout_ms: read_u32(argument, 16)?,
        };

        if args.num_events > MAX_WAIT_EVENTS {
            return Err(Error::InvalidArgument);
        }

        Ok(args)
    }
}

pub fn write_wait_result(argument: &mut [u8], result: u32) -> Result<()> {
    write_u32(argument, 20, result)
}

/// KFD_EVENT_TIMEOUT_INFINITE and _IMMEDIATE (kfd_events.h).
pub const EVENT_TIMEOUT_INFINITE: u32 = 0xffff_ffff;
pub const EVENT_TIMEOUT_IMMEDIATE: u32 = 0;

// ---- apertures

/// sizeof(struct kfd_process_device_apertures).
pub const APERTURES_BYTES: usize = 56;
/// NUM_OF_SUPPORTED_GPUS in the deprecated GET_PROCESS_APERTURES.
pub const NUM_OF_SUPPORTED_GPUS: usize = 7;

/// One struct kfd_process_device_apertures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Apertures {
    pub lds_base: u64,
    pub lds_limit: u64,
    pub scratch_base: u64,
    pub scratch_limit: u64,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
    pub gpu_id: u32,
}

impl Apertures {
    pub fn write(&self, out: &mut [u8]) -> Result<()> {
        write_u64(out, 0, self.lds_base)?;
        write_u64(out, 8, self.lds_limit)?;
        write_u64(out, 16, self.scratch_base)?;
        write_u64(out, 24, self.scratch_limit)?;
        write_u64(out, 32, self.gpuvm_base)?;
        write_u64(out, 40, self.gpuvm_limit)?;
        write_u32(out, 48, self.gpu_id)?;
        write_u32(out, 52, 0)
    }
}

// ---- runtime

/// KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK and _TTMP_SAVE_MASK.
pub const RUNTIME_ENABLE_MASK: u32 = 1;
pub const RUNTIME_TTMP_SAVE_MASK: u32 = 2;

/// KFD_IOC_CACHE_POLICY_*.
pub const CACHE_POLICY_COHERENT: u32 = 0;
pub const CACHE_POLICY_NONCOHERENT: u32 = 1;

/// KFD_PROC_FLAG_MFMA_HIGH_PRECISION (GFX 9.4.3 only).
pub const PROC_FLAG_MFMA_HIGH_PRECISION: u32 = 1 << 0;

/// KFD_IOC_PROFILER_VERSION_NUM and the profiler ops.
pub const PROFILER_VERSION_NUM: u32 = 1;
pub const PROFILER_PMC: u32 = 0;
pub const PROFILER_VERSION: u32 = 2;
pub const PROFILER_PTL_CONTROL: u32 = 3;
