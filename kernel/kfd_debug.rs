//! Module: slate_xtx_kernel::kfd::debug
//! Purpose: the KFD debugger interface (KF12) for rocgdb and ROCdbgapi: the dbg_trap
//! ioctl, the runtime_enable handshake, debug activation through MES
//! SET_SHADER_DEBUGGER, queue suspend and resume, address watches, debug events from
//! interrupts and the exceptions KFD sends to the runtime.
//! Created: 2026-12-10
//! Ported from: kfd_chardev.c (kfd_ioctl_set_debug_trap, runtime_enable, runtime_disable),
//! kfd_debug.c, kfd_process.c (kfd_send_exception_to_runtime), Linux 7.4-rc6.
//! Architecture: a child of kernel/kfd.rs, so it works on the same KfdState under the
//! KFD lock (order KFD, memory, device). User copies and the debugger's event fd writes
//! happen with no lock held; reads and writes of the target's memory (its context save
//! area) go through the bridge's access_process_vm after the lock drops, since mmap of
//! /dev/slate_kfd takes the KFD lock under mmap_lock.

use slate_xtx::error::{Error, Result};
use slate_xtx::ip::mes11::{self, ShaderDebugger};
use slate_xtx::ip::Hardware;
use slate_xtx::kfd::debug::{self as dbg, args as a, DebugState, ExceptionInfo, Raised, TrapOp};
use slate_xtx::kfd::events;
use slate_xtx::kfd::process::{self, ProcessQueue, RuntimeState, CWSR_TMA_OFFSET, MAX_PROCESS_QUEUES};
use slate_xtx::kfd::smi::COMM_BYTES;
use slate_xtx::memory::bridge::{MemoryBridge, UserBridge};
use slate_xtx::regs::gc_11_0_0 as gc;
use slate_xtx::uapi::kfd::{self as uapi, read_u32, read_u64, write_u32, write_u64, QueueKind};

use super::{
    flush_user_tlbs, generation, remap_queue, status, stop_queues, wake_waiters, with_kfd, Bound, KfdState, ProcessRef,
};
use crate::memory::{with_memory, KernelSlice, KernelUser};
use crate::with_device;
use crate::{
    slate_xtx_bridge_kfd_event_file_get, slate_xtx_bridge_kfd_event_file_hold, slate_xtx_bridge_kfd_event_file_write,
    slate_xtx_bridge_kfd_file_put, slate_xtx_bridge_kfd_pid_lookup, slate_xtx_bridge_kfd_remote_access,
    slate_xtx_bridge_kfd_wait,
};
use slate_xtx::device::probe::with_user_queues;

/// A wait with no deadline (slate_xtx_bridge_kfd_wait).
const WAIT_FOREVER: u64 = u64::MAX;

/// One byte for the debugger, written once the KFD lock is dropped. The file carries
/// its own reference, taken under the lock.
#[must_use]
pub(super) struct Notify(Option<u64>);

impl Notify {
    pub(super) const NONE: Notify = Notify(None);

    fn hold(file: u64) -> Notify {
        if file == 0 {
            return Notify::NONE;
        }
        // SAFETY: the session holds a reference, so the file is alive; another is taken.
        unsafe { slate_xtx_bridge_kfd_event_file_hold(file) };
        Notify(Some(file))
    }

    /// Drops the reference without writing (a byte is already on its way).
    pub(super) fn drop_reference(self) {
        if let Some(file) = self.0 {
            // SAFETY: drops the reference taken in hold.
            unsafe { slate_xtx_bridge_kfd_file_put(file) };
        }
    }

    /// Writes the byte and drops the reference. Call with no driver lock held.
    pub(super) fn send(self) {
        if let Some(file) = self.0 {
            // SAFETY: the reference taken in hold keeps the file alive until the put.
            unsafe {
                slate_xtx_bridge_kfd_event_file_write(file);
                slate_xtx_bridge_kfd_file_put(file);
            }
        }
    }
}

/// kfd_send_exception_to_runtime's work: the error bits go into the queue's error
/// payload and its error event is set, both found through the context save area.
#[derive(Clone, Copy)]
pub(super) struct RuntimeException {
    process: ProcessRef,
    tgid: u64,
    csa: u64,
    reason: u64,
}

impl RuntimeException {
    pub(super) const EMPTY: RuntimeException =
        RuntimeException { process: ProcessRef { slot: 0, generation: 0 }, tgid: 0, csa: 0, reason: 0 };
}

/// Up to this many runtime exceptions wait for the end of one interrupt work.
pub(super) const DEFERRED_EXCEPTIONS: usize = 8;

/// Reads or writes the target task's memory.
pub(super) fn remote(tgid: u64, address: u64, buffer: &mut [u8], write: bool) -> Result<()> {
    // SAFETY: the bridge reads or writes length bytes of the target task's memory.
    status(unsafe {
        slate_xtx_bridge_kfd_remote_access(tgid, address, buffer.as_mut_ptr(), buffer.len() as u32, write as u32)
    })
}

/// Runs a deferred kfd_send_exception_to_runtime: no lock is held.
pub(super) fn send_runtime_exception(exception: &RuntimeException) -> Result<()> {
    let mut pointer = [0u8; 8];
    remote(exception.tgid, exception.csa + dbg::CSA_ERR_PAYLOAD_ADDR, &mut pointer, false)?;
    let payload = u64::from_le_bytes(pointer);

    let mut current = [0u8; 8];
    remote(exception.tgid, payload, &mut current, false)?;
    let mut value = (u64::from_le_bytes(current) | exception.reason).to_le_bytes();
    remote(exception.tgid, payload, &mut value, true)?;

    let mut event = [0u8; 4];
    remote(exception.tgid, exception.csa + dbg::CSA_ERR_EVENT_ID, &mut event, false)?;
    let event_id = u32::from_le_bytes(event);

    let set = with_kfd(|kfd| -> Result<()> {
        kfd.processes.get(exception.process.slot, exception.process.generation).ok_or(Error::NoProcess)?;
        let table = kfd.events[exception.process.slot].as_mut().ok_or(Error::NoProcess)?;
        events::cpu_set(table, event_id)
    });
    if set.is_ok() {
        wake_waiters();
    }
    set
}

/// The queue a runtime exception is for, by queue id (or by doorbell id from an
/// interrupt), with what the deferred work needs.
fn runtime_exception(
    kfd: &KfdState,
    process: ProcessRef,
    queue: Option<&ProcessQueue>,
    reason: u64,
) -> Option<RuntimeException> {
    let queue = queue?;
    let tgid = kfd.processes.get(process.slot, process.generation)?.tgid;
    Some(RuntimeException { process, tgid, csa: queue.shape.ctx_save_restore_address, reason })
}

// ---- raising events

/// kfd_dbg_ev_raise for a process: its debug state and queues, and the byte for the
/// debugger when it subscribed.
pub(super) fn raise(
    kfd: &mut KfdState,
    slot: usize,
    mask: u64,
    source_id: u32,
    data: Option<&[u8; dbg::EXCEPTION_DATA_BYTES]>,
) -> (Raised, Notify) {
    let state = &mut kfd.debug[slot];
    let raised = dbg::raise(state, &mut kfd.queues[slot], mask, source_id, data);
    let notify = if raised == Raised::Notify { Notify::hold(state.event_file) } else { Notify::NONE };
    (raised, notify)
}

/// kfd_set_dbg_ev_from_interrupt for a queue exception (a CP packet error or a trap
/// the trap handler reported): the debugger if it subscribed, else the runtime when it
/// is enabled. Returns whether either took it, the byte for the debugger and the
/// runtime exception to send once the lock drops.
pub(super) fn queue_exception_from_interrupt(
    kfd: &mut KfdState,
    process: ProcessRef,
    doorbell_id: u32,
    mask: u64,
) -> (bool, Notify, Option<RuntimeException>) {
    let (raised, notify) = raise(kfd, process.slot, mask, doorbell_id, None);
    if raised == Raised::Notify {
        return (true, notify, None);
    }

    let runtime_on = kfd.debug[process.slot].runtime.state == RuntimeState::Enabled;
    if mask & dbg::EC_MASK_QUEUE == 0 || !runtime_on {
        return (false, notify, None);
    }

    let queue = kfd.queues[process.slot].entries.iter().find(|queue| queue.used && queue.doorbell_id == doorbell_id);
    let exception = runtime_exception(kfd, process, queue, mask);
    let queue_id = queue.map(|queue| queue.queue_id);
    (queue_id.is_some(), notify, exception)
}

// ---- hardware state of a debug session

/// kfd_dbg_set_mes_debug_mode: the process's SPI and watch registers, flags and trap
/// enable, which MES keeps in the process context. ACQUIRE_VM made that context; a
/// process without a VM yet has nothing to load (its activation repeats then).
fn set_mes_debug_mode(kfd: &mut KfdState, process: ProcessRef, trap_en: bool) -> Result<()> {
    let Ok(bound) = process.bound_any(kfd) else {
        return Ok(());
    };
    let state = &kfd.debug[process.slot];
    let input = ShaderDebugger {
        process_context_addr: 0,
        flags: state.flags,
        spi_gdbg_per_vmid_cntl: state.spi_cntl(),
        tcp_watch_cntl: state.watch_points,
        trap_en,
    };
    load_shader_debugger(bound.index, bound.file.0, input)
}

/// SET_SHADER_DEBUGGER for a file's process context, under the device lock.
#[inline(never)]
fn load_shader_debugger(index: usize, file: u32, mut input: ShaderDebugger) -> Result<()> {
    with_device(index, |bridge, device| {
        with_user_queues(bridge, device, |hw, s, userq, _, _| {
            let Some(address) = userq.proc_ctx_addr(file) else {
                return Ok(());
            };
            input.process_context_addr = address;
            mes11::set_shader_debugger(hw, s, &input)
        })
    })
    .ok_or(Error::NoDevice)?
    .and_then(|result| result)
}

/// kfd_process_set_trap_debug_flag: the third TMA word tells the CWSR handler a
/// debugger is attached.
pub(super) fn set_trap_debug_flag(kfd: &mut KfdState, process: ProcessRef, enabled: bool) {
    let Ok(pdd) = process.pdd(kfd) else {
        return;
    };
    if pdd.cwsr_bo.is_none() {
        return;
    }
    let (index, address) = (pdd.device, pdd.cwsr_vram + CWSR_TMA_OFFSET + dbg::TMA_DEBUG_FLAG_OFFSET);
    let _ = with_memory(index, |memory| memory.bridge.vram_write(address, &(enabled as u64).to_le_bytes()));
}

/// kfd_dbg_set_workaround: every compute queue of the process runs on half the CUs
/// (or all of them again). A queue with a user CU mask refuses with EBUSY, which
/// unwinds and marks the runtime busy.
fn set_workaround(kfd: &mut KfdState, process: ProcessRef, enable: bool) -> Result<()> {
    if !dbg::CWSR_WORKAROUND {
        return Ok(());
    }
    let Ok(bound) = process.bound_any(kfd) else {
        return Ok(());
    };

    let mut result = Ok(());
    for index in 0..kfd.queues[process.slot].entries.len() {
        let queue = kfd.queues[process.slot].entries[index];
        if !queue.used || queue.kind != QueueKind::Compute {
            continue;
        }
        let changed = remap_queue(&bound, queue.userq_id, |desc| {
            let kfd_desc = desc.kfd.as_mut().ok_or(Error::InvalidArgument)?;
            if enable && kfd_desc.mqd.se_mask != slate_xtx::kfd::mqd::ALL_CUS {
                return Err(Error::Busy);
            }
            kfd_desc.dbg_wa = enable;
            Ok(())
        });
        if enable && changed.is_err() {
            result = changed;
            break;
        }
    }

    if let Err(error) = result {
        let _ = set_workaround(kfd, process, false);
        kfd.debug[process.slot].runtime.state =
            if error == Error::Busy { RuntimeState::EnabledBusy } else { RuntimeState::EnabledError };
    }
    result
}

/// kfd_dbg_trap_activate: workaround, TRAP_EN, the TMA flag and MES.
fn activate(kfd: &mut KfdState, process: ProcessRef) -> Result<()> {
    set_workaround(kfd, process, true)?;

    kfd.debug[process.slot].spi_dbg_override = dbg::trap_enabled_cntl();
    set_trap_debug_flag(kfd, process, true);
    if let Err(error) = set_mes_debug_mode(kfd, process, true) {
        kfd.debug[process.slot].runtime.state = RuntimeState::EnabledError;
        deactivate(kfd, process, true);
        return Err(error);
    }
    Ok(())
}

/// kfd_dbg_trap_deactivate: queues resumed, watches cleared, launch mode and flags
/// reset (unless unwinding a failed activation), then the trap goes back to its
/// runtime state.
fn deactivate(kfd: &mut KfdState, process: ProcessRef, unwind: bool) {
    if !unwind {
        resume_all(kfd, process);
        for id in 0..dbg::MAX_WATCH_POINTS {
            let _ = clear_watch(kfd, process, id);
        }
        kfd.debug[process.slot].spi_dbg_launch_mode = 0;
        kfd.debug[process.slot].flags = 0;
    }

    set_trap_debug_flag(kfd, process, false);
    kfd.debug[process.slot].spi_dbg_override = dbg::trap_enabled_cntl();
    let _ = set_mes_debug_mode(kfd, process, !dbg::CWSR_WORKAROUND);
    let _ = set_workaround(kfd, process, false);
}

/// The MES half of a queue's suspend or resume.
fn queue_on_mes(bound: &Bound, queue: &ProcessQueue, suspend: bool) -> Result<()> {
    let mut defer_resume = false;
    let result = {
        let _hmm = if suspend { None } else { Some(super::HmmReadGuard::lock(bound.index)) };
        let stale = !suspend && crate::userq::is_svm_stale(bound.index, bound.file);
        with_device(bound.index, |bridge, device| {
            with_user_queues(bridge, device, |hw, s, userq, _, _| {
                if suspend {
                    userq.kfd_suspend(hw, s, bound.file.0, queue.userq_id)
                } else {
                    if stale {
                        if let Some(process) = userq.process_mut(bound.file.0) {
                            process.restore_pending = true;
                            let _ = process.eviction.signal();
                            defer_resume = true;
                        }
                    }
                    userq.kfd_resume(hw, s, bound.file.0, queue.userq_id)
                }
            })
        })
        .ok_or(Error::NoDevice)?
        .and_then(|result| result)
    };
    if defer_resume {
        crate::userq::sync_armed(bound.index, bound.file);
        crate::userq::arm_resume(bound.index, 0);
    }
    result
}

/// resume_queues(p, 0, NULL): every suspended queue goes back on MES.
fn resume_all(kfd: &mut KfdState, process: ProcessRef) {
    let Ok(bound) = process.bound_any(kfd) else {
        return;
    };
    dbg::resume_queues(&mut kfd.queues[process.slot], None, |queue| queue_on_mes(&bound, queue, false));
    wake_waiters();
}

/// kfd_dbg_trap_clear_dev_address_watch for an id the process owns.
fn clear_watch(kfd: &mut KfdState, process: ProcessRef, id: u32) -> Result<()> {
    if id >= dbg::MAX_WATCH_POINTS || kfd.debug[process.slot].watch_ids & (1 << id) == 0 {
        return Err(Error::InvalidArgument);
    }

    kfd.debug[process.slot].watch_points[id as usize] = 0;
    let result = set_mes_debug_mode(kfd, process, true);
    let device = process.pdd(kfd).map(|pdd| pdd.device).ok();
    if let Some(device) = device.and_then(|index| kfd.devices.get_mut(index)).and_then(Option::as_mut) {
        dbg::free_watch_id(&mut device.watch_ids, &mut kfd.debug[process.slot].watch_ids, id);
    }
    result
}

/// kfd_dbg_trap_disable: the session ends; the debugger's reference on the process
/// goes, which may end the process if its files are all closed. Returns whether the
/// caller must destroy the process (its last reference went).
pub(super) fn disable_locked(kfd: &mut KfdState, process: ProcessRef) -> bool {
    let state = kfd.debug[process.slot];
    if !state.enabled {
        return false;
    }

    match state.runtime.state {
        RuntimeState::Enabled => deactivate(kfd, process, false),
        RuntimeState::Disabled => {}
        _ => kfd.debug[process.slot].runtime.state = RuntimeState::Enabled,
    }

    if state.event_file != 0 {
        // SAFETY: drops the reference the session took on the event fd.
        unsafe { slate_xtx_bridge_kfd_file_put(state.event_file) };
    }
    if let Some((debugger, debugger_generation)) = state.debugger {
        if kfd.processes.get(debugger, debugger_generation).is_some() {
            kfd.debug[debugger].debugging = kfd.debug[debugger].debugging.saturating_sub(1);
        }
    }

    let debug = &mut kfd.debug[process.slot];
    debug.enabled = false;
    debug.event_file = 0;
    debug.debugger = None;
    debug.clean_exceptions(&mut kfd.queues[process.slot]);
    let holds_ref = core::mem::replace(&mut kfd.debug[process.slot].holds_ref, false);
    wake_waiters();

    holds_ref && kfd.processes.close(process.slot)
}

/// disable_locked, then the teardown when that was the last reference.
fn disable_and_reap(kfd: &mut KfdState, process: ProcessRef) {
    if disable_locked(kfd, process) {
        super::destroy_process_locked(kfd, process.slot);
    }
}

/// kfd_process_notifier_release_internal's debug half for a process going away: its own
/// session ends and so do the sessions it runs as a debugger. Returns the slots of
/// debugged processes that lost their last reference, for the caller to destroy (no
/// recursion: destroy_process_locked works through them in a loop).
pub(super) fn release_locked(kfd: &mut KfdState, slot: usize) -> u64 {
    let mut reap = 0u64;
    let generation = kfd.processes.processes[slot].generation;
    if kfd.debug[slot].enabled {
        // The process is already going: the session's reference is not closed again.
        kfd.debug[slot].holds_ref = false;
        let _ = disable_locked(kfd, ProcessRef { slot, generation });
    }
    if kfd.debug[slot].debugging > 0 {
        for target in 0..kfd.debug.len() {
            if kfd.debug[target].debugger == Some((slot, generation)) {
                let target_generation = kfd.processes.processes[target].generation;
                if disable_locked(kfd, ProcessRef { slot: target, generation: target_generation }) {
                    reap |= 1 << target;
                }
            }
        }
    }
    kfd.debug[slot] = DebugState::EMPTY;
    reap
}

// ---- runtime_enable

/// What runtime_enable and runtime_disable leave for after the lock: a wait on the
/// semaphore the debugger posts with EC_PROCESS_RUNTIME, and a byte for the debugger.
struct RuntimeStep {
    wait: bool,
    notify: Notify,
}

/// kfd_ioctl_runtime_enable.
pub(super) fn runtime_enable(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let r_debug = read_u64(arg, 0)?;
    let mode = read_u32(arg, 8)?;
    let enable = mode & dbg::RUNTIME_ENABLE_MASK != 0;

    let step = with_kfd(|kfd| -> Result<RuntimeStep> {
        kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
        if enable {
            enable_locked(kfd, process, r_debug, mode & dbg::RUNTIME_TTMP_SAVE_MASK != 0)
        } else {
            disable_runtime_locked(kfd, process)
        }
    })?;

    step.notify.send();
    if step.wait {
        wait_runtime_sema(process)?;
    }

    if !enable {
        with_kfd(|kfd| finish_runtime_disable(kfd, process))?;
    }
    Ok(())
}

fn enable_locked(kfd: &mut KfdState, process: ProcessRef, r_debug: u64, ttmp_setup: bool) -> Result<RuntimeStep> {
    let retry = kfd.debug[process.slot].runtime_retry;

    if !retry {
        if kfd.debug[process.slot].runtime.state != RuntimeState::Disabled {
            return Err(Error::Busy);
        }
        if kfd.queues[process.slot].count() > 0 {
            return Err(Error::Exists);
        }
        set_mes_debug_mode(kfd, process, !dbg::CWSR_WORKAROUND)?;

        let debug = &mut kfd.debug[process.slot];
        debug.runtime = dbg::RuntimeInfo { r_debug, state: RuntimeState::Enabled, ttmp_setup };
        if ttmp_setup {
            // GC 11 restores its debug registers through RLC and has per-VMID debug.
            debug.spi_dbg_override = dbg::trap_enabled_cntl();
        }
        set_skip_ctx_clear(kfd, process);
    }

    if !kfd.debug[process.slot].enabled {
        return Ok(RuntimeStep { wait: false, notify: Notify::NONE });
    }

    let mut notify = Notify::NONE;
    if !retry {
        let _ = activate(kfd, process);
        notify = raise(kfd, process.slot, dbg::ec_mask(dbg::EC_PROCESS_RUNTIME), 0, None).1;
    }
    Ok(RuntimeStep { wait: true, notify })
}

fn disable_runtime_locked(kfd: &mut KfdState, process: ProcessRef) -> Result<RuntimeStep> {
    let debug = &mut kfd.debug[process.slot];
    let was_enabled = debug.runtime.state == RuntimeState::Enabled;
    let retry = debug.runtime_retry;
    debug.runtime.state = RuntimeState::Disabled;
    debug.runtime.r_debug = 0;
    set_skip_ctx_clear(kfd, process);

    if !kfd.debug[process.slot].enabled {
        return Ok(RuntimeStep { wait: false, notify: Notify::NONE });
    }

    if was_enabled {
        deactivate(kfd, process, false);
    }
    let notify =
        if retry { Notify::NONE } else { raise(kfd, process.slot, dbg::ec_mask(dbg::EC_PROCESS_RUNTIME), 0, None).1 };
    Ok(RuntimeStep { wait: true, notify })
}

/// runtime_disable's tail once the debugger answered: the trap temporaries go back.
fn finish_runtime_disable(kfd: &mut KfdState, process: ProcessRef) -> Result<()> {
    kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
    let debug = &mut kfd.debug[process.slot];
    debug.runtime.ttmp_setup = false;
    debug.spi_dbg_override = dbg::trap_enabled_cntl();
    set_mes_debug_mode(kfd, process, !dbg::CWSR_WORKAROUND)
}

/// ADD_QUEUE's skip_process_ctx_clear for the process's file: a runtime that is enabled
/// and either debugged or on firmware that always sets the trap temporaries up.
fn set_skip_ctx_clear(kfd: &mut KfdState, process: ProcessRef) {
    let Ok(bound) = process.bound_any(kfd) else {
        return;
    };
    let mes_version = kfd.devices[bound.index].map_or(0, |device| device.mes_version);
    let debug = &kfd.debug[process.slot];
    let skip = debug.runtime.state == RuntimeState::Enabled && (debug.enabled || dbg::ttmps_always_setup(mes_version));

    let _ = with_device(bound.index, |_, device| device.userq.set_kfd_skip_ctx_clear(bound.file.0, skip));
}

/// down_interruptible(&p->runtime_enable_sema) with the KFD lock dropped. A signal
/// leaves the call to be retried (is_runtime_retry).
fn wait_runtime_sema(process: ProcessRef) -> Result<()> {
    loop {
        let taken = with_kfd(|kfd| -> Result<Option<u64>> {
            kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
            let seen = generation();
            let debug = &mut kfd.debug[process.slot];
            if debug.runtime_sema > 0 || !debug.enabled {
                debug.runtime_sema = debug.runtime_sema.saturating_sub(1);
                debug.runtime_retry = false;
                return Ok(None);
            }
            Ok(Some(seen))
        })?;

        let Some(seen) = taken else {
            return Ok(());
        };

        let mut left = 0;
        // SAFETY: sleeps on the KFD wait queue with no driver lock held.
        if unsafe { slate_xtx_bridge_kfd_wait(seen, WAIT_FOREVER, &mut left) } < 0 {
            with_kfd(|kfd| {
                if kfd.processes.get(process.slot, process.generation).is_some() {
                    kfd.debug[process.slot].runtime_retry = true;
                }
            });
            return Err(Error::Interrupted);
        }
    }
}

// ---- dbg_trap

/// The target of a dbg_trap call, as the bridge found it.
struct Target {
    tgid: u64,
    mm: u64,
    /// Bit 0: the caller ptraces the thread; bit 1: it ptraces the group leader.
    traced: u32,
    comm: [u8; COMM_BYTES],
}

fn lookup_target(pid: u32) -> Result<Target> {
    let mut target = Target { tgid: 0, mm: 0, traced: 0, comm: [0; COMM_BYTES] };
    // SAFETY: fills locals; the bridge takes and drops its own task references.
    status(unsafe {
        slate_xtx_bridge_kfd_pid_lookup(
            pid,
            &mut target.tgid,
            &mut target.mm,
            &mut target.traced,
            target.comm.as_mut_ptr(),
        )
    })?;
    Ok(target)
}

/// Copies a user array of queue ids in (at most MAX_QUEUE_IDS).
fn read_queue_ids(pointer: u64, count: u32) -> Result<KernelSlice<u32>> {
    if count > dbg::MAX_QUEUE_IDS || (pointer == 0 && count > 0) {
        return Err(Error::InvalidArgument);
    }
    let mut bytes = KernelSlice::<u8>::new((count as usize * 4).max(1))?;
    KernelUser.copy_from_user(pointer, &mut bytes[..count as usize * 4])?;
    let mut ids = KernelSlice::<u32>::new((count as usize).max(1))?;
    for (index, id) in ids.iter_mut().enumerate().take(count as usize) {
        *id = read_u32(&bytes, index * 4)?;
    }
    Ok(ids)
}

fn write_queue_ids(pointer: u64, ids: &[u32]) -> Result<()> {
    let mut bytes = KernelSlice::<u8>::new((ids.len() * 4).max(1))?;
    for (index, id) in ids.iter().enumerate() {
        write_u32(&mut bytes, index * 4, *id)?;
    }
    KernelUser.copy_to_user(pointer, &bytes[..ids.len() * 4])
}

/// What an operation leaves for after the lock.
enum After {
    None,
    /// Bytes to copy to the debugger's buffer.
    Copy {
        pointer: u64,
        bytes: KernelSlice<u8>,
        length: usize,
    },
    /// Suspended or resumed queue ids to copy back.
    Ids {
        pointer: u64,
        ids: KernelSlice<u32>,
        count: usize,
    },
    /// ENABLE's runtime info copy (undone on a fault).
    RuntimeInfo {
        pointer: u64,
        info: [u8; dbg::RUNTIME_INFO_BYTES],
        length: usize,
    },
    /// A runtime exception for the target.
    Exception(RuntimeException),
    /// After a suspend: the ids back to the debugger, then the wave state headers into
    /// the target's save areas.
    Suspended {
        pointer: u64,
        ids: KernelSlice<u32>,
        count: usize,
        waves: WaveHeaders,
    },
}

/// Save area headers of suspended queues: the target's tgid and (address, header), one
/// per suspended compute queue (copy_context_work_handler writes every one).
struct WaveHeaders {
    tgid: u64,
    count: usize,
    headers: Option<KernelSlice<(u64, [u8; 16])>>,
}

/// kfd_ioctl_set_debug_trap. Returns the ioctl's value: the number of queues for
/// SUSPEND_QUEUES and RESUME_QUEUES, 0 otherwise.
#[inline(never)]
pub(super) fn dbg_trap(caller: ProcessRef, arg: &mut [u8]) -> Result<i32> {
    let (pid, op) = dbg::parse_header(arg)?;

    if with_kfd(|kfd| kfd.processes.get(caller.slot, caller.generation).map(|process| process.secondary))
        .ok_or(Error::BadFile)?
    {
        return Err(Error::NotSupported);
    }

    let target = lookup_target(pid)?;
    let mut ids = match op {
        TrapOp::SuspendQueues => {
            Some(read_queue_ids(read_u64(arg, a::SUSPEND_QUEUE_ARRAY)?, read_u32(arg, a::SUSPEND_NUM_QUEUES)?)?)
        }
        TrapOp::ResumeQueues => {
            let pointer = read_u64(arg, a::RESUME_QUEUE_ARRAY)?;
            Some(read_queue_ids(pointer, read_u32(arg, a::RESUME_NUM_QUEUES)?)?)
        }
        _ => None,
    };

    // ENABLE takes the debugger's event fd in the caller's own table.
    let mut event_file = 0;
    if op == TrapOp::Enable {
        // SAFETY: looks the fd up in the caller's table and takes a reference.
        status(unsafe { slate_xtx_bridge_kfd_event_file_get(read_u32(arg, a::ENABLE_DBG_FD)?, &mut event_file) })?;
    }

    let mut notify = Notify::NONE;
    let mut value = 0;
    let result = with_kfd(|kfd| -> Result<After> {
        let target_ref = find_or_create_target(kfd, &target, op == TrapOp::Enable)?;
        let (after, count, sent) =
            trap_locked(kfd, caller, target_ref, &target, op, arg, ids.as_deref_mut(), &mut event_file)?;
        notify = sent;
        value = count;
        Ok(after)
    });

    if event_file != 0 {
        // SAFETY: the session did not keep the reference taken above.
        unsafe { slate_xtx_bridge_kfd_file_put(event_file) };
    }
    notify.send();
    finish(caller, &target, result?, value)
}

/// The steps after the lock: copies to the debugger, writes to the target.
fn finish(caller: ProcessRef, target: &Target, after: After, value: i32) -> Result<i32> {
    match after {
        After::None => Ok(value),
        After::Copy { pointer, bytes, length } => KernelUser.copy_to_user(pointer, &bytes[..length]).map(|()| value),
        After::Ids { pointer, ids, count } => write_queue_ids(pointer, &ids[..count]).map(|()| value),
        After::RuntimeInfo { pointer, info, length } => {
            if KernelUser.copy_to_user(pointer, &info[..length]).is_err() {
                undo_enable(caller, target);
                return Err(Error::Fault);
            }
            Ok(value)
        }
        After::Exception(exception) => send_runtime_exception(&exception).map(|()| value),
        After::Suspended { pointer, ids, count, waves } => {
            let copied = write_queue_ids(pointer, &ids[..count]);
            for (address, header) in waves.headers.iter().flat_map(|headers| headers.iter()).take(waves.count) {
                let mut header = *header;
                let _ = remote(waves.tgid, *address, &mut header, true);
            }
            copied.map(|()| value)
        }
    }
}

/// ENABLE's copy_to_user failed: the session is taken down again.
fn undo_enable(caller: ProcessRef, target: &Target) {
    with_kfd(|kfd| {
        if let Some(slot) = primary_by_mm(kfd, target.mm) {
            let process = ProcessRef { slot, generation: kfd.processes.processes[slot].generation };
            let ours = kfd.debug[slot].debugger.is_none_or(|debugger| debugger == (caller.slot, caller.generation));
            if ours {
                disable_and_reap(kfd, process);
            }
        }
    });
}

fn primary_by_mm(kfd: &KfdState, mm: u64) -> Option<usize> {
    kfd.processes.processes.iter().position(|process| process.used && !process.secondary && process.mm == mm)
}

/// kfd_lookup_process_by_pid, or kfd_create_process(thread) for an ENABLE on a thread
/// the caller ptraces: a process made here holds the debug session's reference only.
fn find_or_create_target(kfd: &mut KfdState, target: &Target, enable: bool) -> Result<ProcessRef> {
    if let Some(slot) = primary_by_mm(kfd, target.mm) {
        return Ok(ProcessRef { slot, generation: kfd.processes.processes[slot].generation });
    }
    if !enable || target.traced & 1 == 0 {
        return Err(Error::NoProcess);
    }

    let (slot, _) = kfd.processes.open(target.mm, target.tgid)?;
    match KernelSlice::<events::Event>::new(events::EVENT_TABLE_ENTRIES) {
        Ok(mut table) => {
            kfd.event_states[slot] = events::EventState::init(&mut table);
            kfd.events[slot] = Some(table);
        }
        Err(error) => {
            kfd.processes.forget(slot);
            return Err(error);
        }
    }
    kfd.processes.processes[slot].comm = target.comm;
    kfd.debug[slot] = DebugState::EMPTY;
    // The open above is the session's reference; enable keeps it or drops it.
    kfd.debug[slot].holds_ref = true;
    Ok(ProcessRef { slot, generation: kfd.processes.processes[slot].generation })
}

/// The checks and the operation, under the KFD lock. Returns what is left for after
/// the lock, the ioctl's value and the byte for the debugger.
#[allow(clippy::too_many_arguments)]
fn trap_locked(
    kfd: &mut KfdState,
    caller: ProcessRef,
    process: ProcessRef,
    target: &Target,
    op: TrapOp,
    arg: &mut [u8],
    ids: Option<&mut [u32]>,
    event_file: &mut u64,
) -> Result<(After, i32, Notify)> {
    let made_here = kfd.debug[process.slot].holds_ref && !kfd.debug[process.slot].enabled;
    let checked = check_permission(kfd, caller, process, target, op);
    if let Err(error) = checked {
        if made_here {
            drop_made_here(kfd, process);
        }
        return Err(error);
    }

    let result = run_op(kfd, caller, process, op, arg, ids, event_file);
    if result.is_err() && made_here && !kfd.debug[process.slot].enabled {
        drop_made_here(kfd, process);
    }
    result
}

/// A process ENABLE made for a ptraced thread that the session did not keep.
fn drop_made_here(kfd: &mut KfdState, process: ProcessRef) {
    kfd.debug[process.slot].holds_ref = false;
    if kfd.processes.close(process.slot) {
        super::destroy_process_locked(kfd, process.slot);
    }
}

fn check_permission(
    kfd: &KfdState,
    caller: ProcessRef,
    process: ProcessRef,
    target: &Target,
    op: TrapOp,
) -> Result<()> {
    let entry = kfd.processes.get(process.slot, process.generation).ok_or(Error::NoProcess)?;
    if entry.secondary {
        return Err(Error::NotSupported);
    }

    let state = &kfd.debug[process.slot];
    let is_self = process.slot == caller.slot && process.generation == caller.generation;
    let attached_debugger = state.debugger == Some((caller.slot, caller.generation));
    if !is_self && target.traced & 2 == 0 && !attached_debugger {
        return Err(Error::NotPermitted);
    }

    if op != TrapOp::Enable && !state.enabled {
        return Err(Error::InvalidArgument);
    }
    if op.needs_runtime() && state.runtime.state != RuntimeState::Enabled {
        return Err(Error::NotPermitted);
    }
    Ok(())
}

/// The gpu id a SET/CLEAR_NODE_ADDRESS_WATCH names must be the target's (ENODEV).
fn watch_device(kfd: &mut KfdState, process: ProcessRef, gpu_id: u32) -> Result<()> {
    match process.pdd(kfd) {
        Ok(pdd) if pdd.gpu_id == gpu_id => Ok(()),
        _ => Err(Error::NoDevice),
    }
}

#[inline(never)]
fn run_op(
    kfd: &mut KfdState,
    caller: ProcessRef,
    process: ProcessRef,
    op: TrapOp,
    arg: &mut [u8],
    ids: Option<&mut [u32]>,
    event_file: &mut u64,
) -> Result<(After, i32, Notify)> {
    let gpu_id = process.pdd(kfd).map(|pdd| pdd.gpu_id).unwrap_or(0);

    match op {
        TrapOp::Enable => enable(kfd, caller, process, arg, event_file),
        TrapOp::Disable => {
            disable_and_reap(kfd, process);
            Ok((After::None, 0, Notify::NONE))
        }
        TrapOp::SendRuntimeEvent => send_runtime_event(kfd, process, arg, gpu_id),
        TrapOp::SetExceptionsEnabled => {
            let mask = read_u64(arg, a::EXCEPTIONS_ENABLED_MASK)?;
            let wake = dbg::set_exceptions_enabled(&mut kfd.debug[process.slot], &kfd.queues[process.slot], mask);
            let notify = if wake { Notify::hold(kfd.debug[process.slot].event_file) } else { Notify::NONE };
            Ok((After::None, 0, notify))
        }
        TrapOp::SetWaveLaunchOverride => {
            let (mode, bits, request) = (
                read_u32(arg, a::OVERRIDE_MODE)?,
                read_u32(arg, a::OVERRIDE_ENABLE_MASK)?,
                read_u32(arg, a::OVERRIDE_SUPPORT_REQUEST_MASK)?,
            );
            let (cntl, previous, supported) =
                dbg::wave_launch_override(kfd.debug[process.slot].spi_dbg_override, mode, bits, request)?;
            kfd.debug[process.slot].spi_dbg_override = cntl;
            set_mes_debug_mode(kfd, process, true)?;
            write_u32(arg, a::OVERRIDE_ENABLE_MASK, previous)?;
            write_u32(arg, a::OVERRIDE_SUPPORT_REQUEST_MASK, supported)?;
            Ok((After::None, 0, Notify::NONE))
        }
        TrapOp::SetWaveLaunchMode => {
            kfd.debug[process.slot].spi_dbg_launch_mode = dbg::wave_launch_mode(read_u32(arg, a::LAUNCH_MODE)?)?;
            set_mes_debug_mode(kfd, process, true)?;
            Ok((After::None, 0, Notify::NONE))
        }
        TrapOp::SuspendQueues => suspend(kfd, process, arg, ids.ok_or(Error::InvalidArgument)?),
        TrapOp::ResumeQueues => {
            let ids = ids.ok_or(Error::InvalidArgument)?;
            let bound = process.bound_any(kfd)?;
            let total = dbg::resume_queues(&mut kfd.queues[process.slot], Some(&mut *ids), |queue| {
                queue_on_mes(&bound, queue, false)
            });
            wake_waiters();
            let mut copy = KernelSlice::<u32>::new(ids.len().max(1))?;
            copy[..ids.len()].copy_from_slice(ids);
            let pointer = read_u64(arg, a::RESUME_QUEUE_ARRAY)?;
            Ok((After::Ids { pointer, ids: copy, count: ids.len() }, total as i32, Notify::NONE))
        }
        TrapOp::SetNodeAddressWatch => set_watch(kfd, process, arg),
        TrapOp::ClearNodeAddressWatch => {
            watch_device(kfd, process, read_u32(arg, a::CLEAR_WATCH_GPU_ID)?)?;
            clear_watch(kfd, process, read_u32(arg, a::CLEAR_WATCH_ID)?)?;
            Ok((After::None, 0, Notify::NONE))
        }
        TrapOp::SetFlags => set_flags(kfd, process, arg),
        TrapOp::QueryDebugEvent => {
            let clear = read_u64(arg, a::EVENT_EXCEPTION_MASK)?;
            let (queue_id, event_gpu, status) =
                dbg::query_event(&mut kfd.debug[process.slot], &mut kfd.queues[process.slot], gpu_id, clear)?;
            write_u64(arg, a::EVENT_EXCEPTION_MASK, status)?;
            write_u32(arg, a::EVENT_GPU_ID, event_gpu)?;
            write_u32(arg, a::EVENT_QUEUE_ID, queue_id)?;
            Ok((After::None, 0, Notify::NONE))
        }
        TrapOp::QueryExceptionInfo => query_exception_info(kfd, process, arg, gpu_id),
        TrapOp::GetQueueSnapshot => queue_snapshot(kfd, process, arg, gpu_id),
        TrapOp::GetDeviceSnapshot => device_snapshot(kfd, process, arg),
    }
}

/// kfd_dbg_trap_enable.
#[inline(never)]
fn enable(
    kfd: &mut KfdState,
    caller: ProcessRef,
    process: ProcessRef,
    arg: &mut [u8],
    event_file: &mut u64,
) -> Result<(After, i32, Notify)> {
    if kfd.debug[process.slot].enabled {
        return Err(Error::Already);
    }
    // kfd_dbg_has_gws_support is false with the CWSR workaround.
    if dbg::CWSR_WORKAROUND && kfd.queues[process.slot].entries.iter().any(|queue| queue.used && queue.gws) {
        return Err(Error::Busy);
    }

    let pointer = read_u64(arg, a::ENABLE_RINFO_PTR)?;
    let length = (read_u32(arg, a::ENABLE_RINFO_SIZE)? as usize).min(dbg::RUNTIME_INFO_BYTES);
    let mask = read_u64(arg, a::ENABLE_EXCEPTION_MASK)?;
    let is_self = process.slot == caller.slot && process.generation == caller.generation;

    {
        let debug = &mut kfd.debug[process.slot];
        debug.event_file = core::mem::take(event_file);
        debug.enabled = true;
        debug.debugger = if is_self { None } else { Some((caller.slot, caller.generation)) };
        if !debug.holds_ref {
            debug.holds_ref = true;
            kfd.processes.processes[process.slot].opens += 1;
        }
    }
    if !is_self {
        kfd.debug[caller.slot].debugging += 1;
    }

    if kfd.debug[process.slot].runtime.state == RuntimeState::Enabled {
        let _ = activate(kfd, process);
        set_skip_ctx_clear(kfd, process);
    }

    kfd.debug[process.slot].exception_enable_mask = mask;
    write_u32(arg, a::ENABLE_RINFO_SIZE, dbg::RUNTIME_INFO_BYTES as u32)?;
    let info = kfd.debug[process.slot].runtime.bytes();
    Ok((After::RuntimeInfo { pointer, info, length }, 0, Notify::NONE))
}

/// kfd_dbg_send_exception_to_runtime.
#[inline(never)]
fn send_runtime_event(
    kfd: &mut KfdState,
    process: ProcessRef,
    arg: &[u8],
    gpu_id: u32,
) -> Result<(After, i32, Notify)> {
    let mut reason = read_u64(arg, a::RUNTIME_EVENT_MASK)?;
    let event_gpu = read_u32(arg, a::RUNTIME_EVENT_GPU_ID)?;
    let queue_id = read_u32(arg, a::RUNTIME_EVENT_QUEUE_ID)?;

    if reason & dbg::ec_mask(dbg::EC_DEVICE_MEMORY_VIOLATION) != 0 {
        if event_gpu != gpu_id {
            return Err(Error::NoDevice);
        }
        let index = process.pdd(kfd)?.device;
        stop_queues(kfd, process, index);
        let data = kfd.debug[process.slot].vm_fault;
        if let Some(table) = kfd.events[process.slot].as_mut() {
            events::signal_by_type(table, uapi::EVENT_MEMORY, data.as_ref());
        }
        wake_waiters();
        reason &= !dbg::ec_mask(dbg::EC_DEVICE_MEMORY_VIOLATION);
    }

    if reason & dbg::ec_mask(dbg::EC_PROCESS_RUNTIME) != 0 {
        kfd.debug[process.slot].runtime_sema += 1;
        wake_waiters();
        reason &= !dbg::ec_mask(dbg::EC_PROCESS_RUNTIME);
    }

    if reason == 0 {
        return Ok((After::None, 0, Notify::NONE));
    }
    let queue = kfd.queues[process.slot].queue(queue_id);
    match runtime_exception(kfd, process, queue, reason) {
        Some(exception) => Ok((After::Exception(exception), 0, Notify::NONE)),
        // pqm_get_user_queue finds nothing: the work does nothing.
        None => Ok((After::None, 0, Notify::NONE)),
    }
}

/// suspend_queues for the target, then its save area headers (copy_context_work_handler)
/// and a heavy TLB flush once MES has saved the waves.
#[inline(never)]
fn suspend(kfd: &mut KfdState, process: ProcessRef, arg: &[u8], ids: &mut [u32]) -> Result<(After, i32, Notify)> {
    let clear = read_u64(arg, a::SUSPEND_EXCEPTION_MASK)?;
    let pointer = read_u64(arg, a::SUSPEND_QUEUE_ARRAY)?;
    let bound = process.bound_any(kfd)?;

    let total =
        dbg::suspend_queues(&mut kfd.queues[process.slot], ids, clear, |queue| queue_on_mes(&bound, queue, true));
    if total > 0 {
        let _ = flush_user_tlbs(bound.index);
    }

    let mut copy = KernelSlice::<u32>::new(ids.len().max(1))?;
    copy[..ids.len()].copy_from_slice(ids);
    let waves = wave_state_headers(kfd, process, &bound);
    Ok((After::Suspended { pointer, ids: copy, count: ids.len(), waves }, total as i32, Notify::NONE))
}

/// get_wave_state for each suspended compute queue: the header the debugger reads at
/// the start of the queue's save area.
fn wave_state_headers(kfd: &mut KfdState, process: ProcessRef, bound: &Bound) -> WaveHeaders {
    let tgid = kfd.processes.get(process.slot, process.generation).map_or(0, |entry| entry.tgid);
    let Ok(mut headers) = KernelSlice::<(u64, [u8; 16])>::new(MAX_PROCESS_QUEUES) else {
        return WaveHeaders { tgid, count: 0, headers: None };
    };
    let mut count = 0;

    for queue in kfd.queues[process.slot].entries.iter().filter(|queue| queue.used && queue.suspended) {
        if queue.kind != QueueKind::Compute {
            continue;
        }
        let state = with_device(bound.index, |bridge, device| {
            with_user_queues(bridge, device, |hw, _, userq, _, _| {
                userq.kfd_wave_state(hw, bound.file.0, queue.userq_id)
            })
        });
        if let Some(Ok(Ok(state))) = state {
            let mut header = [0u8; 16];
            let _ = write_u32(&mut header, 0, state.control_stack_offset);
            let _ = write_u32(&mut header, 4, state.ctl_stack_used_size);
            let _ = write_u32(&mut header, 8, state.wave_state_offset);
            let _ = write_u32(&mut header, 12, state.save_area_used_size);
            headers[count] = (queue.shape.ctx_save_restore_address, header);
            count += 1;
        }
    }

    WaveHeaders { tgid, count, headers: Some(headers) }
}

/// kfd_dbg_trap_set_dev_address_watch: an id, the address registers and MES. A MES
/// failure gives the id back but the call still succeeds, as upstream.
#[inline(never)]
fn set_watch(kfd: &mut KfdState, process: ProcessRef, arg: &mut [u8]) -> Result<(After, i32, Notify)> {
    let address = read_u64(arg, a::WATCH_ADDRESS)?;
    let mode = read_u32(arg, a::WATCH_MODE)?;
    let mask = read_u32(arg, a::WATCH_MASK)?;
    watch_device(kfd, process, read_u32(arg, a::WATCH_GPU_ID)?)?;

    let index = process.pdd(kfd)?.device;
    let device = kfd.devices.get_mut(index).and_then(Option::as_mut).ok_or(Error::NoDevice)?;
    let id = dbg::alloc_watch_id(&mut device.watch_ids, &mut kfd.debug[process.slot].watch_ids)?;
    let (cntl, high, low) = dbg::address_watch(address, mask, mode);

    let written = with_device(index, |bridge, device| {
        with_user_queues(bridge, device, |hw, _, _, _, _| -> Result<()> {
            hw.write_at(gc::TCP_WATCH0_ADDR_H, id * dbg::WATCH_STRIDE, high)?;
            hw.write_at(gc::TCP_WATCH0_ADDR_L, id * dbg::WATCH_STRIDE, low)
        })
    });
    if !matches!(written, Some(Ok(Ok(())))) {
        if let Some(device) = kfd.devices.get_mut(index).and_then(Option::as_mut) {
            dbg::free_watch_id(&mut device.watch_ids, &mut kfd.debug[process.slot].watch_ids, id);
        }
        return Err(Error::NoDevice);
    }

    kfd.debug[process.slot].watch_points[id as usize] = cntl;
    if set_mes_debug_mode(kfd, process, true).is_err() {
        if let Some(device) = kfd.devices.get_mut(index).and_then(Option::as_mut) {
            dbg::free_watch_id(&mut device.watch_ids, &mut kfd.debug[process.slot].watch_ids, id);
        }
    }
    write_u32(arg, a::WATCH_ID, id)?;
    Ok((After::None, 0, Notify::NONE))
}

/// kfd_dbg_trap_set_flags: the previous flags come back in the argument either way.
#[inline(never)]
fn set_flags(kfd: &mut KfdState, process: ProcessRef, arg: &mut [u8]) -> Result<(After, i32, Notify)> {
    let flags = read_u32(arg, a::FLAGS)?;
    let previous = kfd.debug[process.slot].flags;
    let index = process.pdd(kfd)?.device;
    let facts = kfd.devices.get(index).and_then(|device| device.as_ref()).ok_or(Error::InvalidArgument)?.facts;

    write_u32(arg, a::FLAGS, previous)?;
    dbg::check_flags(flags, facts.capability, facts.capability2)?;

    kfd.debug[process.slot].flags = flags;
    if let Err(error) = set_mes_debug_mode(kfd, process, true) {
        kfd.debug[process.slot].flags = previous;
        let _ = set_mes_debug_mode(kfd, process, true);
        return Err(error);
    }
    Ok((After::None, 0, Notify::NONE))
}

#[inline(never)]
fn query_exception_info(
    kfd: &mut KfdState,
    process: ProcessRef,
    arg: &mut [u8],
    gpu_id: u32,
) -> Result<(After, i32, Notify)> {
    let pointer = read_u64(arg, a::INFO_PTR)?;
    let room = read_u32(arg, a::INFO_SIZE)? as usize;
    let source = read_u32(arg, a::INFO_SOURCE_ID)?;
    let code = read_u32(arg, a::INFO_EXCEPTION_CODE)?;
    let clear = read_u32(arg, a::INFO_CLEAR)? != 0;
    if pointer == 0 {
        return Err(Error::InvalidArgument);
    }

    let info = dbg::query_exception_info(
        &mut kfd.debug[process.slot],
        &mut kfd.queues[process.slot],
        gpu_id,
        source,
        code,
        clear,
    )?;
    let bytes = info.bytes();
    write_u32(arg, a::INFO_SIZE, bytes.len() as u32)?;
    if matches!(info, ExceptionInfo::None) {
        return Ok((After::None, 0, Notify::NONE));
    }

    let length = room.min(bytes.len());
    let mut copy = KernelSlice::<u8>::new(bytes.len())?;
    copy[..bytes.len()].copy_from_slice(bytes);
    Ok((After::Copy { pointer, bytes: copy, length }, 0, Notify::NONE))
}

/// pqm_get_queue_snapshot.
#[inline(never)]
fn queue_snapshot(
    kfd: &mut KfdState,
    process: ProcessRef,
    arg: &mut [u8],
    gpu_id: u32,
) -> Result<(After, i32, Notify)> {
    let clear = read_u64(arg, a::SNAPSHOT_EXCEPTION_MASK)?;
    let pointer = read_u64(arg, a::SNAPSHOT_BUF_PTR)?;
    let asked = read_u32(arg, a::SNAPSHOT_COUNT)?;
    let entry_size = read_u32(arg, a::SNAPSHOT_ENTRY_SIZE)?;
    if entry_size == 0 {
        write_u32(arg, a::SNAPSHOT_COUNT, 0)?;
        return Err(Error::InvalidArgument);
    }

    let queues = &mut kfd.queues[process.slot];
    let available = queues.count() as u32;
    let (copied, _, entry) = dbg::snapshot_sizes(asked, available, entry_size, dbg::QUEUE_SNAPSHOT_BYTES);
    write_u32(arg, a::SNAPSHOT_COUNT, available)?;
    write_u32(arg, a::SNAPSHOT_ENTRY_SIZE, entry)?;
    if copied == 0 || pointer == 0 {
        return Ok((After::None, 0, Notify::NONE));
    }

    let stride = entry_size as usize;
    let length = (copied as usize - 1) * stride + entry as usize;
    let mut bytes = KernelSlice::<u8>::new(length)?;
    for (index, queue) in queues.entries.iter_mut().filter(|queue| queue.used).take(copied as usize).enumerate() {
        let snapshot = dbg::queue_snapshot(queue, gpu_id);
        queue.exception_status &= !clear;
        bytes[index * stride..index * stride + entry as usize].copy_from_slice(&snapshot[..entry as usize]);
    }

    // Gaps between entries (a larger debugger entry) are left as the debugger had them
    // upstream; here they go out zeroed, since the copy is one block.
    Ok((After::Copy { pointer, bytes, length }, 0, Notify::NONE))
}

/// kfd_dbg_trap_device_snapshot.
#[inline(never)]
fn device_snapshot(kfd: &mut KfdState, process: ProcessRef, arg: &mut [u8]) -> Result<(After, i32, Notify)> {
    let clear = read_u64(arg, a::SNAPSHOT_EXCEPTION_MASK)?;
    let pointer = read_u64(arg, a::SNAPSHOT_BUF_PTR)?;
    let asked = read_u32(arg, a::SNAPSHOT_COUNT)?;
    let entry_size = read_u32(arg, a::SNAPSHOT_ENTRY_SIZE)?;
    if pointer == 0 {
        return Err(Error::InvalidArgument);
    }

    let pdd = *process.pdd(kfd)?;
    let device = kfd.devices.get(pdd.device).and_then(|device| device.as_ref()).ok_or(Error::InvalidArgument)?;
    let apertures = process::apertures(pdd.gpu_id, device.max_pfn);
    let info = dbg::device_info(&device.facts, &apertures, device.subsystem, kfd.debug[process.slot].device_status);

    let (copied, available, entry) = dbg::snapshot_sizes(asked, 1, entry_size, dbg::DEVICE_SNAPSHOT_BYTES);
    write_u32(arg, a::SNAPSHOT_COUNT, available)?;
    write_u32(arg, a::SNAPSHOT_ENTRY_SIZE, entry)?;
    if copied == 0 {
        return Ok((After::None, 0, Notify::NONE));
    }

    if clear != 0 {
        kfd.debug[process.slot].device_status &= !clear;
    }
    let snapshot = dbg::device_snapshot(&info);
    let mut bytes = KernelSlice::<u8>::new(entry as usize)?;
    bytes[..entry as usize].copy_from_slice(&snapshot[..entry as usize]);
    Ok((After::Copy { pointer, bytes, length: entry as usize }, 0, Notify::NONE))
}

// ---- queue hooks

/// pqm_create_queue in a debugged process: the queue starts with EC_QUEUE_NEW (always)
/// and the debugger hears of it (kfd_ioctl_create_queue's raise).
pub(super) fn queue_created(kfd: &mut KfdState, slot: usize, queue_id: u32) -> Notify {
    raise(kfd, slot, dbg::ec_mask(dbg::EC_QUEUE_NEW), queue_id, None).1
}

/// Whether a new queue gets the CWSR workaround (is_dbg_wa).
pub(super) fn queue_needs_workaround(kfd: &KfdState, slot: usize) -> bool {
    dbg::CWSR_WORKAROUND && kfd.debug[slot].enabled
}

/// destroy_queue_cpsch's wait: a debugged queue that is suspended is destroyed only
/// once the debugger resumes it. Returns with no lock held.
pub(super) fn wait_until_resumed(process: ProcessRef, queue_id: u32) -> Result<()> {
    loop {
        let seen = with_kfd(|kfd| -> Result<Option<u64>> {
            let seen = generation();
            kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
            let suspended = kfd.debug[process.slot].enabled
                && kfd.queues[process.slot].queue(queue_id).is_some_and(|queue| queue.suspended);
            Ok(suspended.then_some(seen))
        })?;
        let Some(seen) = seen else {
            return Ok(());
        };

        let mut left = 0;
        // SAFETY: sleeps on the KFD wait queue with no driver lock held.
        if unsafe { slate_xtx_bridge_kfd_wait(seen, WAIT_FOREVER, &mut left) } < 0 {
            return Err(Error::Interrupted);
        }
    }
}

/// After a queue is destroyed: EC_DEVICE_QUEUE_DELETE for the debugger.
pub(super) fn queue_destroyed(kfd: &mut KfdState, slot: usize) -> Notify {
    raise(kfd, slot, dbg::ec_mask(dbg::EC_DEVICE_QUEUE_DELETE), u32::MAX, None).1
}
