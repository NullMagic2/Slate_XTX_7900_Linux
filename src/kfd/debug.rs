//! Module: slate_xtx::kfd::debug
//! Purpose: the KFD debugger interface (KF12) without hardware: the dbg_trap argument
//! layout, exception bookkeeping (raise, query, exception info), the GC 11 debug
//! register values MES loads, address watch ids, queue suspend and resume over the
//! debugger's id arrays, and the queue and device snapshot entries.
//! Created: 2026-12-10
//! Ported from: kfd_debug.c, kfd_chardev.c (kfd_ioctl_set_debug_trap, runtime_enable),
//! kfd_device_queue_manager.c (suspend_queues, resume_queues, set_queue_snapshot_entry),
//! amdgpu_amdkfd_gfx_v11.c (enable_debug_trap .. set_address_watch), Linux 7.4-rc6.
//! Architecture: kernel/kfd_debug.rs owns the locking, the MES calls and the user
//! copies; everything here works on one process's DebugState and its queue table so
//! it is testable on the host.

use crate::error::{Error, Result};
use crate::kfd::process::{ProcessQueue, ProcessQueues, RuntimeState};
use crate::regs::gc_11_0_0::{spi_gdbg_per_vmid_cntl as spi, tcp_watch0_cntl as watch};
use crate::uapi::kfd::{read_u32, read_u64, write_u32, write_u64, QueueKind};

// ---- kfd_ioctl_dbg_trap_args

/// The dbg_trap operations (KFD_IOC_DBG_TRAP_*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapOp {
    Enable,
    Disable,
    SendRuntimeEvent,
    SetExceptionsEnabled,
    SetWaveLaunchOverride,
    SetWaveLaunchMode,
    SuspendQueues,
    ResumeQueues,
    SetNodeAddressWatch,
    ClearNodeAddressWatch,
    SetFlags,
    QueryDebugEvent,
    QueryExceptionInfo,
    GetQueueSnapshot,
    GetDeviceSnapshot,
}

impl TrapOp {
    pub fn from_raw(op: u32) -> Option<TrapOp> {
        Some(match op {
            0 => TrapOp::Enable,
            1 => TrapOp::Disable,
            2 => TrapOp::SendRuntimeEvent,
            3 => TrapOp::SetExceptionsEnabled,
            4 => TrapOp::SetWaveLaunchOverride,
            5 => TrapOp::SetWaveLaunchMode,
            6 => TrapOp::SuspendQueues,
            7 => TrapOp::ResumeQueues,
            8 => TrapOp::SetNodeAddressWatch,
            9 => TrapOp::ClearNodeAddressWatch,
            10 => TrapOp::SetFlags,
            11 => TrapOp::QueryDebugEvent,
            12 => TrapOp::QueryExceptionInfo,
            13 => TrapOp::GetQueueSnapshot,
            14 => TrapOp::GetDeviceSnapshot,
            _ => return None,
        })
    }

    /// The DBG_HW_OP operations, refused with EPERM until the target's runtime is enabled.
    pub fn needs_runtime(self) -> bool {
        matches!(
            self,
            TrapOp::SetWaveLaunchOverride
                | TrapOp::SetWaveLaunchMode
                | TrapOp::SuspendQueues
                | TrapOp::ResumeQueues
                | TrapOp::SetNodeAddressWatch
                | TrapOp::ClearNodeAddressWatch
                | TrapOp::SetFlags
        )
    }
}

/// Byte offsets in kfd_ioctl_dbg_trap_args: pid, op, then the union at 8.
pub mod args {
    pub const PID: usize = 0;
    pub const OP: usize = 4;
    pub const UNION: usize = 8;
    /// The argument's size (the union's largest member is 24 bytes).
    pub const SIZE: usize = 32;

    pub const ENABLE_EXCEPTION_MASK: usize = UNION;
    pub const ENABLE_RINFO_PTR: usize = UNION + 8;
    pub const ENABLE_RINFO_SIZE: usize = UNION + 16;
    pub const ENABLE_DBG_FD: usize = UNION + 20;

    pub const RUNTIME_EVENT_MASK: usize = UNION;
    pub const RUNTIME_EVENT_GPU_ID: usize = UNION + 8;
    pub const RUNTIME_EVENT_QUEUE_ID: usize = UNION + 12;

    pub const EXCEPTIONS_ENABLED_MASK: usize = UNION;

    pub const OVERRIDE_MODE: usize = UNION;
    pub const OVERRIDE_ENABLE_MASK: usize = UNION + 4;
    pub const OVERRIDE_SUPPORT_REQUEST_MASK: usize = UNION + 8;

    pub const LAUNCH_MODE: usize = UNION;

    pub const SUSPEND_EXCEPTION_MASK: usize = UNION;
    pub const SUSPEND_QUEUE_ARRAY: usize = UNION + 8;
    pub const SUSPEND_NUM_QUEUES: usize = UNION + 16;
    pub const SUSPEND_GRACE_PERIOD: usize = UNION + 20;

    pub const RESUME_QUEUE_ARRAY: usize = UNION;
    pub const RESUME_NUM_QUEUES: usize = UNION + 8;

    pub const WATCH_ADDRESS: usize = UNION;
    pub const WATCH_MODE: usize = UNION + 8;
    pub const WATCH_MASK: usize = UNION + 12;
    pub const WATCH_GPU_ID: usize = UNION + 16;
    pub const WATCH_ID: usize = UNION + 20;

    pub const CLEAR_WATCH_GPU_ID: usize = UNION;
    pub const CLEAR_WATCH_ID: usize = UNION + 4;

    pub const FLAGS: usize = UNION;

    pub const EVENT_EXCEPTION_MASK: usize = UNION;
    pub const EVENT_GPU_ID: usize = UNION + 8;
    pub const EVENT_QUEUE_ID: usize = UNION + 12;

    pub const INFO_PTR: usize = UNION;
    pub const INFO_SIZE: usize = UNION + 8;
    pub const INFO_SOURCE_ID: usize = UNION + 12;
    pub const INFO_EXCEPTION_CODE: usize = UNION + 16;
    pub const INFO_CLEAR: usize = UNION + 20;

    pub const SNAPSHOT_EXCEPTION_MASK: usize = UNION;
    pub const SNAPSHOT_BUF_PTR: usize = UNION + 8;
    pub const SNAPSHOT_COUNT: usize = UNION + 16;
    pub const SNAPSHOT_ENTRY_SIZE: usize = UNION + 20;
}

// ---- exception codes (enum kfd_dbg_trap_exception_code)

pub const EC_QUEUE_WAVE_ABORT: u32 = 1;
pub const EC_QUEUE_WAVE_TRAP: u32 = 2;
pub const EC_QUEUE_WAVE_MATH_ERROR: u32 = 3;
pub const EC_QUEUE_WAVE_ILLEGAL_INSTRUCTION: u32 = 4;
pub const EC_QUEUE_WAVE_MEMORY_VIOLATION: u32 = 5;
pub const EC_QUEUE_WAVE_APERTURE_VIOLATION: u32 = 6;
pub const EC_QUEUE_PACKET_DISPATCH_DIM_INVALID: u32 = 16;
pub const EC_QUEUE_PACKET_VENDOR_UNSUPPORTED: u32 = 23;
pub const EC_QUEUE_PREEMPTION_ERROR: u32 = 30;
pub const EC_QUEUE_NEW: u32 = 31;
pub const EC_DEVICE_QUEUE_DELETE: u32 = 32;
pub const EC_DEVICE_MEMORY_VIOLATION: u32 = 33;
pub const EC_DEVICE_RAS_ERROR: u32 = 34;
pub const EC_DEVICE_FATAL_HALT: u32 = 35;
pub const EC_DEVICE_NEW: u32 = 36;
pub const EC_PROCESS_RUNTIME: u32 = 48;
pub const EC_PROCESS_DEVICE_REMOVE: u32 = 49;
pub const EC_MAX: u32 = 50;

/// KFD_EC_MASK.
pub const fn ec_mask(code: u32) -> u64 {
    1u64 << (code - 1)
}

pub const EC_MASK_QUEUE: u64 = ec_mask(EC_QUEUE_WAVE_ABORT)
    | ec_mask(EC_QUEUE_WAVE_TRAP)
    | ec_mask(EC_QUEUE_WAVE_MATH_ERROR)
    | ec_mask(EC_QUEUE_WAVE_ILLEGAL_INSTRUCTION)
    | ec_mask(EC_QUEUE_WAVE_MEMORY_VIOLATION)
    | ec_mask(EC_QUEUE_WAVE_APERTURE_VIOLATION)
    | EC_MASK_PACKET
    | ec_mask(EC_QUEUE_PREEMPTION_ERROR)
    | ec_mask(EC_QUEUE_NEW);
pub const EC_MASK_DEVICE: u64 = ec_mask(EC_DEVICE_QUEUE_DELETE)
    | ec_mask(EC_DEVICE_RAS_ERROR)
    | ec_mask(EC_DEVICE_FATAL_HALT)
    | ec_mask(EC_DEVICE_MEMORY_VIOLATION)
    | ec_mask(EC_DEVICE_NEW);
pub const EC_MASK_PROCESS: u64 = ec_mask(EC_PROCESS_RUNTIME) | ec_mask(EC_PROCESS_DEVICE_REMOVE);
/// EC_QUEUE_PACKET_DISPATCH_DIM_INVALID (16) through VENDOR_UNSUPPORTED (23).
pub const EC_MASK_PACKET: u64 = ((1u64 << 8) - 1) << (EC_QUEUE_PACKET_DISPATCH_DIM_INVALID - 1);

const fn ec_valid(code: u32) -> bool {
    code > 0 && code < EC_MAX
}

pub const fn ec_is_queue(code: u32) -> bool {
    ec_valid(code) && ec_mask(code) & EC_MASK_QUEUE != 0
}

pub const fn ec_is_device(code: u32) -> bool {
    ec_valid(code) && ec_mask(code) & EC_MASK_DEVICE != 0
}

pub const fn ec_is_process(code: u32) -> bool {
    ec_valid(code) && ec_mask(code) & EC_MASK_PROCESS != 0
}

pub const fn ec_is_packet(code: u32) -> bool {
    ec_valid(code) && ec_mask(code) & EC_MASK_PACKET != 0
}

// ---- trap masks, launch modes, flags

pub const TRAP_OVERRIDE_OR: u32 = 0;
pub const TRAP_OVERRIDE_REPLACE: u32 = 1;
pub const TRAP_MASK_FP_INVALID: u32 = 1;
pub const TRAP_MASK_INT_DIVIDE_BY_ZERO: u32 = 64;
pub const TRAP_MASK_DBG_ADDRESS_WATCH: u32 = 128;
pub const TRAP_MASK_DBG_MEMORY_VIOLATION: u32 = 256;
pub const TRAP_MASK_TRAP_ON_WAVE_START: u32 = 1 << 30;
pub const TRAP_MASK_TRAP_ON_WAVE_END: u32 = 1 << 31;
/// FP_INVALID through DBG_MEMORY_VIOLATION: the exceptions SPI's EXCP_EN takes.
const TRAP_MASK_EXCEPTIONS: u32 = 0x1ff;

pub const WAVE_LAUNCH_MODE_NORMAL: u32 = 0;
pub const WAVE_LAUNCH_MODE_HALT: u32 = 1;
pub const WAVE_LAUNCH_MODE_DEBUG: u32 = 3;

pub const FLAG_SINGLE_MEM_OP: u32 = 1;
pub const FLAG_SINGLE_ALU_OP: u32 = 2;
pub const FLAG_LDS_OUT_OF_ADDR_RANGE: u32 = 4;

/// HSA_CAP_TRAP_DEBUG_PRECISE_* and HSA_CAP2_TRAP_DEBUG_LDS_OUT_OF_ADDR_RANGE_SUPPORTED.
pub const CAP_PRECISE_MEMORY_OPERATIONS: u32 = 0x0004_0000;
pub const CAP_PRECISE_ALU_OPERATIONS: u32 = 0x4000_0000;
pub const CAP2_LDS_OUT_OF_ADDR_RANGE: u32 = 0x2;

pub const QUEUE_ERROR_MASK: u32 = 1 << 30;
pub const QUEUE_INVALID_MASK: u32 = 1 << 31;

/// MAX_WATCH_ADDRESSES.
pub const MAX_WATCH_POINTS: u32 = 4;
/// TCP_WATCH1_ADDR_H - TCP_WATCH0_ADDR_H.
pub const WATCH_STRIDE: u32 = 3;

/// KFD_RUNTIME_ENABLE_MODE_*.
pub const RUNTIME_ENABLE_MASK: u32 = 1;
pub const RUNTIME_TTMP_SAVE_MASK: u32 = 2;

/// sizeof(kfd_runtime_info), kfd_queue_snapshot_entry, kfd_dbg_device_info_entry and
/// kfd_hsa_memory_exception_data.
pub const RUNTIME_INFO_BYTES: usize = 16;
pub const QUEUE_SNAPSHOT_BYTES: usize = 64;
pub const DEVICE_SNAPSHOT_BYTES: usize = 128;
pub const EXCEPTION_DATA_BYTES: usize = 32;

/// KFD_MAX_NUM_OF_QUEUES_PER_PROCESS: the largest queue id array.
pub const MAX_QUEUE_IDS: u32 = 1024;

/// KFD_IOC_QUEUE_TYPE_* for snapshots.
const QUEUE_TYPE_COMPUTE: u32 = 0;
const QUEUE_TYPE_SDMA: u32 = 1;
const QUEUE_TYPE_COMPUTE_AQL: u32 = 2;
const QUEUE_TYPE_SDMA_XGMI: u32 = 3;

// ---- per process state

/// struct kfd_runtime_info.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeInfo {
    pub r_debug: u64,
    pub state: RuntimeState,
    pub ttmp_setup: bool,
}

impl RuntimeInfo {
    pub const EMPTY: RuntimeInfo = RuntimeInfo { r_debug: 0, state: RuntimeState::Disabled, ttmp_setup: false };

    pub fn bytes(&self) -> [u8; RUNTIME_INFO_BYTES] {
        let mut out = [0u8; RUNTIME_INFO_BYTES];
        out[..8].copy_from_slice(&self.r_debug.to_le_bytes());
        out[8..12].copy_from_slice(&(self.state as u32).to_le_bytes());
        out[12..].copy_from_slice(&(self.ttmp_setup as u32).to_le_bytes());
        out
    }
}

/// The debug half of struct kfd_process and its one kfd_process_device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugState {
    /// debug_trap_enabled.
    pub enabled: bool,
    /// debugger_process: the debugging process's slot and generation, None when the
    /// process debugs itself.
    pub debugger: Option<(usize, u32)>,
    /// debugged_process_count of this process as a debugger.
    pub debugging: u32,
    /// The debug session holds an open reference on this process (kref_get in enable).
    pub holds_ref: bool,
    /// dbg_ev_file (a struct file the bridge holds a reference on).
    pub event_file: u64,
    pub exception_enable_mask: u64,
    /// Process, device and saved fault data (exception_status, pdd->exception_status,
    /// pdd->vm_fault_exc_data).
    pub process_status: u64,
    pub device_status: u64,
    pub vm_fault: Option<[u8; EXCEPTION_DATA_BYTES]>,
    pub runtime: RuntimeInfo,
    /// runtime_enable_sema's count and is_runtime_retry.
    pub runtime_sema: u32,
    pub runtime_retry: bool,
    /// dbg_flags, pdd->spi_dbg_override, pdd->spi_dbg_launch_mode, pdd->watch_points
    /// and pdd->alloc_watch_ids.
    pub flags: u32,
    pub spi_dbg_override: u32,
    pub spi_dbg_launch_mode: u32,
    pub watch_points: [u32; MAX_WATCH_POINTS as usize],
    pub watch_ids: u32,
}

impl DebugState {
    pub const EMPTY: DebugState = DebugState {
        enabled: false,
        debugger: None,
        debugging: 0,
        holds_ref: false,
        event_file: 0,
        exception_enable_mask: 0,
        process_status: 0,
        device_status: 0,
        vm_fault: None,
        runtime: RuntimeInfo::EMPTY,
        runtime_sema: 0,
        runtime_retry: false,
        flags: 0,
        spi_dbg_override: 0,
        spi_dbg_launch_mode: 0,
        watch_points: [0; MAX_WATCH_POINTS as usize],
        watch_ids: 0,
    };

    /// SPI_GDBG_PER_VMID_CNTL for MES: the override and the launch mode together.
    pub fn spi_cntl(&self) -> u32 {
        self.spi_dbg_override | self.spi_dbg_launch_mode
    }

    /// kfd_dbg_clean_exception_status: the session's exceptions are forgotten.
    pub fn clean_exceptions(&mut self, queues: &mut ProcessQueues) {
        self.device_status = 0;
        self.process_status = 0;
        self.vm_fault = None;
        for queue in queues.entries.iter_mut().filter(|queue| queue.used) {
            queue.exception_status = 0;
        }
    }
}

impl Default for DebugState {
    fn default() -> DebugState {
        DebugState::EMPTY
    }
}

/// Where a raised event lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Raised {
    /// The process is not being debugged (kfd_dbg_ev_raise returns false).
    NotDebugged,
    /// Recorded, but the debugger did not subscribe: nothing is written to its fd.
    Recorded,
    /// Recorded and subscribed: one byte goes to the debugger's event fd.
    Notify,
}

/// kfd_dbg_ev_raise for the process's one device. source_id names a queue: its id for
/// EC_QUEUE_NEW, its doorbell id for everything else.
pub fn raise(
    state: &mut DebugState,
    queues: &mut ProcessQueues,
    event_mask: u64,
    source_id: u32,
    data: Option<&[u8; EXCEPTION_DATA_BYTES]>,
) -> Raised {
    if !state.enabled {
        return Raised::NotDebugged;
    }

    if event_mask & EC_MASK_DEVICE != 0 {
        state.device_status |= event_mask & EC_MASK_DEVICE;
        if event_mask & ec_mask(EC_DEVICE_MEMORY_VIOLATION) != 0 && state.vm_fault.is_none() {
            state.vm_fault = data.copied();
        }
    } else if event_mask & EC_MASK_PROCESS != 0 {
        state.process_status |= event_mask & EC_MASK_PROCESS;
    } else {
        let by_id = event_mask & ec_mask(EC_QUEUE_NEW) != 0;
        let found = queues.entries.iter_mut().find(|queue| {
            queue.used && if by_id { queue.queue_id == source_id } else { queue.doorbell_id == source_id }
        });
        if let Some(queue) = found {
            queue.exception_status |= event_mask;
        }
    }

    if state.exception_enable_mask & event_mask != 0 {
        Raised::Notify
    } else {
        Raised::Recorded
    }
}

/// kfd_dbg_ev_query_debug_event: the first queue, then the device, then the process
/// with a subscribed pending exception. Returns (queue id, gpu id, status); ENODATA
/// without a session, EAGAIN when nothing is pending.
pub fn query_event(
    state: &mut DebugState,
    queues: &mut ProcessQueues,
    gpu_id: u32,
    clear_mask: u64,
) -> Result<(u32, u32, u64)> {
    if !state.enabled {
        return Err(Error::NoData);
    }

    let enabled = state.exception_enable_mask;
    if let Some(queue) = queues.entries.iter_mut().find(|queue| queue.used && queue.exception_status & enabled != 0) {
        let status = queue.exception_status;
        queue.exception_status &= !clear_mask;
        return Ok((queue.queue_id, gpu_id, status));
    }

    if state.device_status & enabled != 0 {
        let status = state.device_status;
        state.device_status &= !clear_mask;
        return Ok((0, gpu_id, status));
    }

    if state.process_status & enabled != 0 {
        let status = state.process_status;
        state.process_status &= !clear_mask;
        return Ok((0, 0, status));
    }

    Err(Error::Again)
}

/// kfd_dbg_set_enabled_debug_exception_mask: the new subscription; returns whether a
/// pending exception it covers should wake the debugger now.
pub fn set_exceptions_enabled(state: &mut DebugState, queues: &ProcessQueues, mask: u64) -> bool {
    let mut found = state.process_status | state.device_status;
    for queue in queues.entries.iter().filter(|queue| queue.used) {
        found |= queue.exception_status;
    }

    state.exception_enable_mask = mask;
    mask & found != 0
}

/// What QUERY_EXCEPTION_INFO hands back to user space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExceptionInfo {
    /// No payload for this code (info_size 0).
    None,
    /// EC_DEVICE_MEMORY_VIOLATION's saved fault (kfd_hsa_memory_exception_data).
    Fault([u8; EXCEPTION_DATA_BYTES]),
    /// EC_PROCESS_RUNTIME's kfd_runtime_info.
    Runtime([u8; RUNTIME_INFO_BYTES]),
}

impl ExceptionInfo {
    pub fn bytes(&self) -> &[u8] {
        match self {
            ExceptionInfo::None => &[],
            ExceptionInfo::Fault(data) => data,
            ExceptionInfo::Runtime(data) => data,
        }
    }
}

/// kfd_dbg_trap_query_exception_info: EINVAL for an unknown source, ENODATA when the
/// exception is not pending. clear drops it (and the saved fault) afterwards.
pub fn query_exception_info(
    state: &mut DebugState,
    queues: &mut ProcessQueues,
    gpu_id: u32,
    source_id: u32,
    code: u32,
    clear: bool,
) -> Result<ExceptionInfo> {
    let mask = if ec_valid(code) { ec_mask(code) } else { 0 };

    if ec_is_queue(code) {
        let queue = queues
            .entries
            .iter_mut()
            .find(|queue| queue.used && queue.queue_id == source_id)
            .ok_or(Error::InvalidArgument)?;
        if queue.exception_status & mask == 0 {
            return Err(Error::NoData);
        }
        if clear {
            queue.exception_status &= !mask;
        }
        Ok(ExceptionInfo::None)
    } else if ec_is_device(code) {
        if source_id != gpu_id {
            return Err(Error::InvalidArgument);
        }
        if state.device_status & mask == 0 {
            return Err(Error::NoData);
        }
        let info = match (code, state.vm_fault) {
            (EC_DEVICE_MEMORY_VIOLATION, Some(data)) => ExceptionInfo::Fault(data),
            _ => ExceptionInfo::None,
        };
        if clear {
            if code == EC_DEVICE_MEMORY_VIOLATION {
                state.vm_fault = None;
            }
            state.device_status &= !mask;
        }
        Ok(info)
    } else if ec_is_process(code) {
        if state.process_status & mask == 0 {
            return Err(Error::NoData);
        }
        let info = if code == EC_PROCESS_RUNTIME {
            ExceptionInfo::Runtime(state.runtime.bytes())
        } else {
            ExceptionInfo::None
        };
        if clear {
            state.process_status &= !mask;
        }
        Ok(info)
    } else {
        Err(Error::InvalidArgument)
    }
}

/// kfd_dbg_trap_set_flags's capability check: a flag the node cannot honour is EACCES.
pub fn check_flags(flags: u32, capability: u32, capability2: u32) -> Result<()> {
    let refused = (flags & FLAG_SINGLE_MEM_OP != 0 && capability & CAP_PRECISE_MEMORY_OPERATIONS == 0)
        || (flags & FLAG_SINGLE_ALU_OP != 0 && capability & CAP_PRECISE_ALU_OPERATIONS == 0)
        || (flags & FLAG_LDS_OUT_OF_ADDR_RANGE != 0 && capability2 & CAP2_LDS_OUT_OF_ADDR_RANGE == 0);

    if refused {
        Err(Error::PermissionDenied)
    } else {
        Ok(())
    }
}

// ---- GC 11 debug registers (kfd2kgd_calls of gfx v11)

/// kgd_gfx_v11_enable_debug_trap and _disable_debug_trap: TRAP_EN set, exceptions off.
pub fn trap_enabled_cntl() -> u32 {
    let data = spi::TRAP_EN.set(0, 1);
    let data = spi::EXCP_EN.set(data, 0);
    spi::EXCP_REPLACE.set(data, 0)
}

/// kgd_gfx_v11_validate_trap_override_request for GC 11.0.0 (11.0.4 and later add
/// trap on wave start and end): the mask the node supports, EPERM for a bad override.
pub fn validate_override(trap_override: u32) -> Result<u32> {
    if trap_override != TRAP_OVERRIDE_OR && trap_override != TRAP_OVERRIDE_REPLACE {
        return Err(Error::NotPermitted);
    }
    Ok(TRAP_MASK_EXCEPTIONS)
}

fn mask_sw_to_hw(mask: u32) -> u32 {
    let data = spi::EXCP_EN.set(0, mask & TRAP_MASK_EXCEPTIONS);
    let data = spi::TRAP_ON_START.set(data, (mask & TRAP_MASK_TRAP_ON_WAVE_START != 0) as u32);
    spi::TRAP_ON_END.set(data, (mask & TRAP_MASK_TRAP_ON_WAVE_END != 0) as u32)
}

fn mask_hw_to_sw(cntl: u32) -> u32 {
    let mut mask = spi::EXCP_EN.get(cntl);
    if spi::TRAP_ON_START.get(cntl) != 0 {
        mask |= TRAP_MASK_TRAP_ON_WAVE_START;
    }
    if spi::TRAP_ON_END.get(cntl) != 0 {
        mask |= TRAP_MASK_TRAP_ON_WAVE_END;
    }
    mask
}

/// kfd_dbg_trap_set_wave_launch_override with kgd_gfx_v11_set_wave_launch_trap_override:
/// returns (new spi_dbg_override, previous enable mask, supported mask). A request for
/// bits the node lacks is EACCES.
pub fn wave_launch_override(
    previous_cntl: u32,
    trap_override: u32,
    bits: u32,
    request: u32,
) -> Result<(u32, u32, u32)> {
    let supported = validate_override(trap_override)?;
    if request & !supported != 0 {
        return Err(Error::PermissionDenied);
    }

    let previous = mask_hw_to_sw(previous_cntl);
    let data = mask_sw_to_hw((bits & request) | (previous & !request));
    let data = spi::TRAP_EN.set(data, 1);
    Ok((spi::EXCP_REPLACE.set(data, trap_override), previous, supported))
}

/// kgd_gfx_v11_set_wave_launch_mode: LAUNCH_MODE alone; other modes are EINVAL.
pub fn wave_launch_mode(mode: u32) -> Result<u32> {
    match mode {
        WAVE_LAUNCH_MODE_NORMAL | WAVE_LAUNCH_MODE_HALT | WAVE_LAUNCH_MODE_DEBUG => Ok(spi::LAUNCH_MODE.set(0, mode)),
        _ => Err(Error::InvalidArgument),
    }
}

/// kgd_gfx_v11_set_address_watch: (TCP_WATCHn_CNTL for MES, ADDR_H, ADDR_L). The
/// mask is in 128-byte units.
pub fn address_watch(address: u64, mask: u32, mode: u32) -> (u32, u32, u32) {
    let cntl = watch::MODE.set(0, mode);
    let cntl = watch::MASK.set(cntl, mask >> 7);
    let cntl = watch::VALID.set(cntl, 1);
    (cntl, ((address >> 32) & 0xffff) as u32, address as u32)
}

/// kfd_dbg_get_dev_watch_id: the lowest id free on the device, owned by the process
/// too. ENOMEM when all four are taken.
pub fn alloc_watch_id(device_ids: &mut u32, process_ids: &mut u32) -> Result<u32> {
    let id = (0..MAX_WATCH_POINTS).find(|id| *device_ids & (1 << id) == 0).ok_or(Error::OutOfMemory)?;
    *device_ids |= 1 << id;
    *process_ids |= 1 << id;
    Ok(id)
}

/// kfd_dbg_clear_dev_watch_id: only an id the process owns is given back.
pub fn free_watch_id(device_ids: &mut u32, process_ids: &mut u32, id: u32) {
    if id < MAX_WATCH_POINTS && *process_ids & (1 << id) != 0 {
        *process_ids &= !(1 << id);
        *device_ids &= !(1 << id);
    }
}

// ---- suspend and resume

/// One queue of the debugger's array, as q_array_get_index finds it.
fn queue_index(ids: &[u32], queue_id: u32) -> Option<usize> {
    ids.iter().position(|id| *id & !(QUEUE_INVALID_MASK | QUEUE_ERROR_MASK) == queue_id)
}

/// suspend_queues under MES for the process's queues named in ids (all marked invalid
/// first, unmasked as each suspends). A queue with EC_QUEUE_NEW pending is skipped (the
/// debugger has not seen it yet); a hardware failure marks it ERROR and stops.
/// suspend is the MES half for one queue. Returns how many were suspended.
pub fn suspend_queues(
    queues: &mut ProcessQueues,
    ids: &mut [u32],
    clear_mask: u64,
    mut suspend: impl FnMut(&ProcessQueue) -> Result<()>,
) -> u32 {
    for id in ids.iter_mut() {
        *id |= QUEUE_INVALID_MASK;
    }

    let mut total = 0;
    for queue in queues.entries.iter_mut().filter(|queue| queue.used) {
        let Some(index) = queue_index(ids, queue.queue_id) else {
            continue;
        };

        let result = if queue.suspended {
            Ok(())
        } else if queue.exception_status & ec_mask(EC_QUEUE_NEW) != 0 {
            Err(Error::Busy)
        } else {
            suspend(queue).map(|()| queue.suspended = true)
        };

        match result {
            Ok(()) => {
                ids[index] &= !QUEUE_INVALID_MASK;
                queue.exception_status &= !clear_mask;
                total += 1;
            }
            Err(Error::Busy) => {}
            Err(_) => {
                ids[index] |= QUEUE_ERROR_MASK;
                break;
            }
        }
    }

    total
}

/// resume_queues: ids None resumes every queue (deactivate); otherwise only those named,
/// invalid unless found. resume is the MES half. Returns how many were resumed.
pub fn resume_queues(
    queues: &mut ProcessQueues,
    mut ids: Option<&mut [u32]>,
    mut resume: impl FnMut(&ProcessQueue) -> Result<()>,
) -> u32 {
    if let Some(ids) = ids.as_deref_mut() {
        for id in ids.iter_mut() {
            *id |= QUEUE_INVALID_MASK;
        }
    }

    let mut total = 0;
    for queue in queues.entries.iter_mut().filter(|queue| queue.used) {
        let index = match ids.as_deref() {
            Some(ids) => match queue_index(ids, queue.queue_id) {
                Some(index) => Some(index),
                None => continue,
            },
            None => None,
        };

        let result = if queue.suspended { resume(queue).map(|()| queue.suspended = false) } else { Ok(()) };
        match (result, index, ids.as_deref_mut()) {
            (Ok(()), Some(index), Some(ids)) => {
                ids[index] &= !QUEUE_INVALID_MASK;
                total += 1;
            }
            (Ok(()), _, _) => total += 1,
            (Err(_), Some(index), Some(ids)) => {
                ids[index] |= QUEUE_ERROR_MASK;
                break;
            }
            (Err(_), _, _) => {}
        }
    }

    total
}

// ---- snapshots

/// set_queue_snapshot_entry's kfd_queue_snapshot_entry for one queue.
pub fn queue_snapshot(queue: &ProcessQueue, gpu_id: u32) -> [u8; QUEUE_SNAPSHOT_BYTES] {
    let mut out = [0u8; QUEUE_SNAPSHOT_BYTES];
    let shape = &queue.shape;
    let queue_type = match queue.kind {
        QueueKind::Compute if shape.aql => QUEUE_TYPE_COMPUTE_AQL,
        QueueKind::Compute => QUEUE_TYPE_COMPUTE,
        QueueKind::SdmaXgmi => QUEUE_TYPE_SDMA_XGMI,
        QueueKind::Sdma | QueueKind::SdmaByEngineId => QUEUE_TYPE_SDMA,
    };

    // The buffer is the right size, so the writes cannot fail.
    let _ = write_u64(&mut out, 0, queue.exception_status);
    let _ = write_u64(&mut out, 8, shape.ring_base);
    let _ = write_u64(&mut out, 16, shape.write_ptr);
    let _ = write_u64(&mut out, 24, shape.read_ptr);
    let _ = write_u64(&mut out, 32, shape.ctx_save_restore_address);
    let _ = write_u32(&mut out, 40, queue.queue_id);
    let _ = write_u32(&mut out, 44, gpu_id);
    let _ = write_u32(&mut out, 48, shape.ring_size as u32);
    let _ = write_u32(&mut out, 52, queue_type);
    let _ = write_u32(&mut out, 56, shape.ctx_save_restore_size);
    out
}

/// What kfd_dbg_trap_device_snapshot reads from the node and its topology entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceInfo {
    pub exception_status: u64,
    pub lds_base: u64,
    pub lds_limit: u64,
    pub scratch_base: u64,
    pub scratch_limit: u64,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
    pub gpu_id: u32,
    pub location_id: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub revision_id: u32,
    pub subsystem_vendor_id: u32,
    pub subsystem_device_id: u32,
    pub fw_version: u32,
    pub gfx_target_version: u32,
    pub simd_count: u32,
    pub max_waves_per_simd: u32,
    pub array_count: u32,
    pub simd_arrays_per_engine: u32,
    pub num_xcc: u32,
    pub capability: u32,
    pub debug_prop: u32,
    pub capability2: u32,
}

/// struct kfd_dbg_device_info_entry.
pub fn device_snapshot(info: &DeviceInfo) -> [u8; DEVICE_SNAPSHOT_BYTES] {
    let mut out = [0u8; DEVICE_SNAPSHOT_BYTES];
    let wide = [
        info.exception_status,
        info.lds_base,
        info.lds_limit,
        info.scratch_base,
        info.scratch_limit,
        info.gpuvm_base,
        info.gpuvm_limit,
    ];
    let narrow = [
        info.gpu_id,
        info.location_id,
        info.vendor_id,
        info.device_id,
        info.revision_id,
        info.subsystem_vendor_id,
        info.subsystem_device_id,
        info.fw_version,
        info.gfx_target_version,
        info.simd_count,
        info.max_waves_per_simd,
        info.array_count,
        info.simd_arrays_per_engine,
        info.num_xcc,
        info.capability,
        info.debug_prop,
        info.capability2,
    ];

    for (index, value) in wide.iter().enumerate() {
        let _ = write_u64(&mut out, index * 8, *value);
    }
    for (index, value) in narrow.iter().enumerate() {
        let _ = write_u32(&mut out, wide.len() * 8 + index * 4, *value);
    }
    out
}

/// The snapshot ioctls' (count, entry size) results: how many there are and the entry
/// size both sides know (min of the debugger's and the kernel's).
pub fn snapshot_sizes(asked: u32, available: u32, entry_size: u32, kernel_size: usize) -> (u32, u32, u32) {
    let copied = asked.min(available);
    (copied, available, entry_size.min(kernel_size as u32))
}

/// Reads the pid and the operation.
pub fn parse_header(arg: &[u8]) -> Result<(u32, TrapOp)> {
    let pid = read_u32(arg, args::PID)?;
    let op = TrapOp::from_raw(read_u32(arg, args::OP)?).ok_or(Error::InvalidArgument)?;
    Ok((pid, op))
}

/// The CWSR context save area header's error fields (kfd_context_save_area_header):
/// err_payload_addr and err_event_id, which kfd_send_exception_to_runtime uses.
pub const CSA_ERR_PAYLOAD_ADDR: u64 = 24;
pub const CSA_ERR_EVENT_ID: u64 = 32;

/// The TMA word the CWSR handler reads for "a debugger is attached"
/// (kfd_process_set_trap_debug_flag: tma[2]).
pub const TMA_DEBUG_FLAG_OFFSET: u64 = 16;

/// Reads a u64 a debugger passed in the union.
pub fn read_union_u64(arg: &[u8], offset: usize) -> Result<u64> {
    read_u64(arg, offset)
}

/// kfd_dbg_trap_device_snapshot's entry for the process's one device, from its
/// topology facts, apertures and PCI subsystem ids (one XCC on Navi 31).
pub fn device_info(
    facts: &crate::kfd::topology::TopologyFacts,
    apertures: &crate::uapi::kfd::Apertures,
    subsystem: (u32, u32),
    exception_status: u64,
) -> DeviceInfo {
    use crate::kfd::topology::{GFX_TARGET_VERSION, SIMD_PER_CU};

    DeviceInfo {
        exception_status,
        lds_base: apertures.lds_base,
        lds_limit: apertures.lds_limit,
        scratch_base: apertures.scratch_base,
        scratch_limit: apertures.scratch_limit,
        gpuvm_base: apertures.gpuvm_base,
        gpuvm_limit: apertures.gpuvm_limit,
        gpu_id: facts.gpu_id,
        location_id: facts.location_id,
        vendor_id: facts.vendor_id,
        device_id: facts.device_id,
        revision_id: facts.rev_id,
        subsystem_vendor_id: subsystem.0,
        subsystem_device_id: subsystem.1,
        fw_version: facts.mec_fw_version,
        gfx_target_version: GFX_TARGET_VERSION,
        simd_count: facts.active_cu * SIMD_PER_CU,
        max_waves_per_simd: facts.gc.max_waves_per_simd,
        array_count: facts.gc.max_shader_engines * facts.gc.max_sh_per_se,
        simd_arrays_per_engine: facts.gc.max_sh_per_se,
        num_xcc: 1,
        capability: facts.capability,
        debug_prop: facts.debug_prop as u32,
        capability2: facts.capability2,
    }
}

/// kfd_dbg_has_cwsr_workaround: GC 11.0.0 to 11.0.3 (Navi 31 is 11.0.0) keep the trap
/// off outside a debug session and halve the CUs of debugged queues.
pub const CWSR_WORKAROUND: bool = true;

/// kfd_dbg_has_ttmps_always_setup for GC 11: MES 70 and later set the trap
/// temporaries up for every wave.
pub fn ttmps_always_setup(mes_version: u32) -> bool {
    mes_version & 0xfff >= 70
}

/// kfd_topology_set_dbg_firmware_support for GC 11: MES API 14 and firmware 64.
pub fn debug_firmware(mes_version: u32) -> bool {
    (mes_version >> 12) & 0xfff >= 14 && mes_version & 0xfff >= 64
}
