//! Module: slate_xtx_kernel::submit
//! Purpose: kernel side of submission: sync-object bridge calls, the fence operations
//! memory uses, BO list storage and the CTX, CS, BO_LIST, WAIT_CS, WAIT_FENCES and
//! FENCE_TO_HANDLE ioctls.
//! Created: 2026-12-09
//! Architecture: lock order is memory, then device. User copies happen before either
//! lock; waits hold at most the memory lock and take the device lock per poll.

use core::cell::UnsafeCell;
use core::ptr::addr_of_mut;
use core::sync::atomic::{AtomicU32, AtomicU8, Ordering};

use slate_xtx::device::probe::{service_jobs, with_submission};
use slate_xtx::error::{Error, Result};
use slate_xtx::memory::bo::BoId;
use slate_xtx::memory::fences::{FenceOps, MemoryWait};
use slate_xtx::memory::manager::ReserveEntry;
use slate_xtx::owners::{BridgeObject, OwnerKind, ReleaseFn};
use slate_xtx::submit::bo_list::{self, BoListEntry, BoLists, ListHeader, BO_LIST_ARG_BYTES, MAX_LISTS};
use slate_xtx::submit::cs::{self, BoSource, CsBuffers, CsDep, CsIb, FOREIGN_KEEP, MAX_CS_DEPS, MAX_CS_IBS};
use slate_xtx::submit::ctx::{self, Caller, NoPstate};
use slate_xtx::submit::fence::FenceRef;
use slate_xtx::submit::sched::{Dependency, Scheduler, FIRST_CONTEXT_ENTITY};
use slate_xtx::submit::sync::{self as syncobj, FenceHold, PostDep, SyncBridge};
use slate_xtx::uapi::file::FileId;
use slate_xtx::uapi::AmdgpuIoctl;

use crate::memory::{with_memory, with_memory_lookup, KernelSlice, KernelUser, MemoryState};
use crate::objects::KernelObjects;
use crate::{device_index, log, with_device, LOG_INFO, MAX_DEVICES};
use crate::{
    slate_xtx_bridge_copy_to_user, slate_xtx_bridge_current_tgid, slate_xtx_bridge_fence_error,
    slate_xtx_bridge_fence_get, slate_xtx_bridge_fence_is_signaled, slate_xtx_bridge_fence_ref_put,
    slate_xtx_bridge_fence_stub, slate_xtx_bridge_fence_unwatch, slate_xtx_bridge_fence_wait,
    slate_xtx_bridge_fence_watch, slate_xtx_bridge_may_raise_priority, slate_xtx_bridge_monotonic_ns,
    slate_xtx_bridge_sync_file_fd, slate_xtx_bridge_syncobj_add_point, slate_xtx_bridge_syncobj_check,
    slate_xtx_bridge_syncobj_create_fd, slate_xtx_bridge_syncobj_create_handle, slate_xtx_bridge_syncobj_fence,
    slate_xtx_bridge_syncobj_replace,
};

/// Entries every BO list of a device shares, and the fences one WAIT_FENCES may name.
const BO_LIST_POOL_ENTRIES: usize = 65536;
const MAX_WAIT_FENCES: u32 = 4096;
/// Nanoseconds per millisecond, for memory's millisecond timeouts.
const NS_PER_MS: u64 = 1_000_000;

use crate::status;

/// Frees the sync owner kinds; everything else goes to the crate's release function.
fn release(kind: OwnerKind, handle: u64) {
    // SAFETY: handle came from the matching bridge call; its owner releases it once.
    unsafe {
        match kind {
            OwnerKind::FenceReference => slate_xtx_bridge_fence_ref_put(handle),
            OwnerKind::FenceWatch => slate_xtx_bridge_fence_unwatch(handle),
            _ => crate::release(kind, handle),
        }
    }
}

/// SyncBridge with one bridge call per method.
pub enum KernelSync {
    Client,
    DeviceClient(u64),
    MemoryTransfer,
}

impl SyncBridge for KernelSync {
    fn syncobj_fence(&mut self, drm_file: u64, handle: u32, point: u64, flags: u32) -> Result<u64> {
        let mut fence = 0;
        // SAFETY: drm_file is the calling ioctl's open file; process context may sleep.
        status(unsafe { slate_xtx_bridge_syncobj_fence(drm_file, handle, point, flags, &mut fence) })?;
        Ok(fence)
    }

    fn syncobj_exists(&mut self, drm_file: u64, handle: u32) -> Result<()> {
        // SAFETY: as above.
        status(unsafe { slate_xtx_bridge_syncobj_check(drm_file, handle) })
    }

    fn syncobj_replace(&mut self, drm_file: u64, handle: u32, fence: u64) -> Result<()> {
        // SAFETY: as above; fence is a live reference this crate holds.
        status(unsafe { slate_xtx_bridge_syncobj_replace(drm_file, handle, fence) })
    }

    fn syncobj_add_point(&mut self, drm_file: u64, handle: u32, point: u64, fence: u64) -> Result<()> {
        // SAFETY: as above.
        status(unsafe { slate_xtx_bridge_syncobj_add_point(drm_file, handle, point, fence) })
    }

    fn fence_get(&mut self, fence: u64) -> u64 {
        // SAFETY: fence is live while its owner (the scheduler job or a hold) exists.
        unsafe { slate_xtx_bridge_fence_get(fence) }
    }

    fn fence_stub(&mut self) -> u64 {
        // SAFETY: returns a new reference to the signalled stub fence.
        unsafe { slate_xtx_bridge_fence_stub() }
    }

    fn fence_watch(&mut self, fence: u64, token: u64) -> Result<u64> {
        let mut watch = 0;
        // SAFETY: fence is a live reference; the watch takes its own.
        status(unsafe { slate_xtx_bridge_fence_watch(fence, token, &mut watch) })?;
        Ok(watch)
    }

    fn fence_wait(&mut self, fence: u64, timeout_ns: u64) -> Result<bool> {
        let interruptible = matches!(self, Self::Client | Self::DeviceClient(_)) as u32;
        // SAFETY: fence is a live reference; process context may sleep.
        let result = unsafe { slate_xtx_bridge_fence_wait(fence, timeout_ns, interruptible) };
        status(result)?;
        Ok(result > 0)
    }

    fn fence_signaled(&mut self, fence: u64) -> bool {
        // SAFETY: fence is a live reference.
        unsafe { slate_xtx_bridge_fence_is_signaled(fence) != 0 }
    }

    fn fence_is_stub(&mut self, fence: u64) -> bool {
        // SAFETY: fence is a live reference.
        unsafe { crate::slate_xtx_bridge_fence_is_stub(fence) != 0 }
    }

    fn fence_own(&mut self, fence: u64) -> Option<(u64, u64)> {
        let Self::DeviceClient(owner) = *self else {
            return None;
        };
        if owner == 0 {
            return None;
        }
        let (mut context, mut seqno) = (0u64, 0u64);
        // SAFETY: fence is a live reference; context and seqno are local outputs.
        let matched = unsafe { crate::slate_xtx_bridge_fence_own(fence, owner, &mut context, &mut seqno) };
        (matched != 0).then_some((context, seqno))
    }

    fn fence_error(&mut self, fence: u64) -> i32 {
        // SAFETY: fence is a live reference.
        unsafe { slate_xtx_bridge_fence_error(fence) }
    }

    fn now_ns(&mut self) -> u64 {
        // SAFETY: reads the monotonic clock.
        unsafe { slate_xtx_bridge_monotonic_ns() }
    }

    fn syncobj_create(&mut self, drm_file: u64, fence: u64) -> Result<u32> {
        let mut handle = 0;
        // SAFETY: drm_file is the calling ioctl's file; fence is a live reference.
        status(unsafe { slate_xtx_bridge_syncobj_create_handle(drm_file, fence, &mut handle) })?;
        Ok(handle)
    }

    fn syncobj_create_fd(&mut self, fence: u64) -> Result<u32> {
        let mut fd = 0;
        // SAFETY: fence is a live reference.
        status(unsafe { slate_xtx_bridge_syncobj_create_fd(fence, &mut fd) })?;
        Ok(fd)
    }

    fn sync_file_fd(&mut self, fence: u64) -> Result<u32> {
        let mut fd = 0;
        // SAFETY: fence is a live reference.
        status(unsafe { slate_xtx_bridge_sync_file_fd(fence, &mut fd) })?;
        Ok(fd)
    }

    fn release_fn(&self) -> ReleaseFn {
        release
    }
}

/// Runs the scheduler once for a device: reads ring fences, retires, starts jobs. Waits
/// call it between slices, so fences move even without interrupts.
fn poll_device(index: usize) {
    let _ = with_device(index, |bridge, device| {
        let serviced = service_jobs(bridge, device, &mut |_| {});
        crate::video::begin_use(bridge, device);
        crate::video::poll(index, device);
        serviced
    });
}

/// A held reference to the dma_fence of a device fence; None once it signalled.
fn hold_device_fence(index: usize, fence: &FenceRef) -> Result<Option<FenceHold>> {
    with_device(index, |_, device| cs::hold_fence(&mut KernelSync::Client, &device.sched, Some(*fence)))
        .ok_or(Error::NoDevice)?
}

pub(crate) static MEMORY_WAIT: [MemoryWait; MAX_DEVICES] = [const { MemoryWait::idle() }; MAX_DEVICES];

/// Maximum time any caller may sleep on a fence while holding the device memory
/// mutex so a wedged or quarantined queue can never deadlock other DRM clients.
const LOCKED_WAIT_MAX_MS: u64 = 10_000;

/// GEM_WAIT_IDLE and gathered user-queue waits have already unlocked memory.
pub struct JobFences {
    index: usize,
    memory_locked: bool,
}

impl JobFences {
    pub fn locked(index: usize) -> Self {
        Self { index, memory_locked: true }
    }

    pub fn unlocked(index: usize) -> Self {
        Self { index, memory_locked: false }
    }

    fn effective_timeout(&self, timeout_ms: u64) -> u64 {
        if self.memory_locked {
            timeout_ms.min(LOCKED_WAIT_MAX_MS)
        } else {
            timeout_ms
        }
    }

    fn waiting<T>(&self, fence: &FenceRef, wait: impl FnOnce() -> T) -> T {
        if !self.memory_locked {
            return wait();
        }
        // SAFETY: reads the current task's tgid.
        let pid = unsafe { slate_xtx_bridge_current_tgid() };
        MEMORY_WAIT[self.index].during(pid, *fence, wait)
    }

    fn wait_user_queue(&self, fence: &FenceRef, timeout_ms: u64) -> Option<Result<()>> {
        let driver = slate_xtx::userq::fence::FenceDrivers::driver_of(fence)?;
        let timeout_ms = self.effective_timeout(timeout_ms);
        Some(self.waiting(fence, || crate::userq::wait_user_fence(self.index, driver, fence.seqno(), timeout_ms)))
    }
}

impl FenceOps for JobFences {
    fn is_signaled(&mut self, fence: &FenceRef) -> bool {
        if let Some(signaled) = crate::userq::fence_signaled(self.index, fence) {
            return signaled;
        }
        with_device(self.index, |_, device| device.sched.is_signaled(fence)).unwrap_or(false)
    }

    fn wait(&mut self, fence: &FenceRef, timeout_ms: u64) -> Result<()> {
        let timeout_ms = self.effective_timeout(timeout_ms);
        if let Some(result) = self.wait_user_queue(fence, timeout_ms) {
            return result;
        }
        let Some(hold) = hold_device_fence(self.index, fence)? else { return Ok(()) };
        let kernel_job = Scheduler::fence_entity(fence).is_some_and(|entity| entity < FIRST_CONTEXT_ENTITY);
        // The transfer window and destination can be reused as soon as this
        // wait returns. A client signal cannot cancel an issued SDMA copy.
        // Preserve the existing deadline and polling for a stalled engine.
        let mut sync = if kernel_job && self.memory_locked {
            KernelSync::MemoryTransfer
        } else {
            KernelSync::Client
        };
        let deadline = match timeout_ms {
            u64::MAX => None,
            ms => Some(sync.now_ns().saturating_add(ms.saturating_mul(NS_PER_MS))),
        };
        let index = self.index;
        let holds = [Some(hold)];
        let outcome = self.waiting(fence, || {
            cs::wait_holds(&mut sync, &holds, true, deadline, &mut || poll_device(index))
        })?;

        if !outcome.signaled {
            return Err(Error::TimedOut);
        }
        // Failed memory-manager copies cannot count as completed moves. A
        // wait for another client's buffer only needs that client to be done.
        if kernel_job {
            cs::fence_status(&mut sync, &holds[0])?;
        }
        Ok(())
    }
}

/// True when the device's SDMA0 ring takes memory moves and clears (CS08).
pub fn engine_ready(cookie: u64) -> bool {
    device_index(cookie)
        .and_then(|index| with_device(index, |_, device| {
            !crate::recovery::is_cpu_revoked(index) && slate_xtx::submit::copy::engine_ready(&device.submit)
        }))
        .unwrap_or(false)
}

/// Runs a copy or fill on SDMA0 for the memory manager; called with the memory lock
/// held, so the device lock nests inside it as everywhere.
pub fn engine_submit(cookie: u64, op: slate_xtx::submit::copy::EngineOp, bytes: u64) -> Result<FenceRef> {
    let index = device_index(cookie).ok_or(Error::NoDevice)?;
    // SAFETY: a plain clock read.
    let deadline = unsafe { crate::slate_xtx_bridge_monotonic_ms() }.saturating_add(ENGINE_BACKPRESSURE_MS);

    // A full kernel entity or IB pool is back-pressure, not failure (upstream's queue is
    // unbounded and its suballocator waits): finished jobs are retired here, the way the
    // interrupt work would, and the submit is tried again until the deadline.
    loop {
        match engine_submit_once(index, op, bytes) {
            // SAFETY: a plain clock read.
            Err(Error::Busy) if unsafe { crate::slate_xtx_bridge_monotonic_ms() } < deadline => {
                poll_device(index);
                // SAFETY: a plain delay in process context.
                unsafe { crate::slate_xtx_bridge_delay_us(ENGINE_BACKPRESSURE_STEP_US) };
            }
            other => return other,
        }
    }
}

/// One attempt of engine_submit, in its own frame so the retry loop stays small.
#[inline(never)]
fn engine_submit_once(index: usize, op: slate_xtx::submit::copy::EngineOp, bytes: u64) -> Result<FenceRef> {
    with_device(index, |bridge, device| {
        with_submission(bridge, device, |hw, s, sched, _, objects| {
            slate_xtx::submit::copy::submit_engine(sched, s, hw, objects, op, bytes)
        })?
    })
    .ok_or(Error::NoDevice)?
}

/// How long a memory-manager copy or fill waits for room on SDMA0, and the poll step.
const ENGINE_BACKPRESSURE_MS: u64 = 2_000;
const ENGINE_BACKPRESSURE_STEP_US: u32 = 50;

/// engine_submit on the low-priority background entity (the reserve's restore copies).
pub fn engine_submit_background(cookie: u64, op: slate_xtx::submit::copy::EngineOp, bytes: u64) -> Result<FenceRef> {
    let index = device_index(cookie).ok_or(Error::NoDevice)?;
    with_device(index, |bridge, device| {
        with_submission(bridge, device, |hw, s, sched, _, objects| {
            slate_xtx::submit::copy::submit_engine_background(sched, s, hw, objects, op, bytes)
        })?
    })
    .ok_or(Error::NoDevice)?
}

/// BO lists of one device. Touched only with the device's memory lock held.
struct ListSlot {
    lists: UnsafeCell<Option<BoLists<KernelSlice<ListHeader>, KernelSlice<BoListEntry>>>>,
}

// SAFETY: the cell is used only inside with_memory for the same index (memory lock),
// or by detach after the memory manager of the index is gone.
unsafe impl Sync for ListSlot {}

static LISTS: [ListSlot; MAX_DEVICES] = [const { ListSlot { lists: UnsafeCell::new(None) } }; MAX_DEVICES];

/// The device's BO lists, created on first use. Call only with the memory lock held.
fn lists(index: usize) -> Result<&'static mut BoLists<KernelSlice<ListHeader>, KernelSlice<BoListEntry>>> {
    let slot = LISTS.get(index).ok_or(Error::NoDevice)?;
    // SAFETY: the caller holds the memory lock of index, which serialises every use.
    let cell = unsafe { &mut *slot.lists.get() };

    if cell.is_none() {
        let headers = KernelSlice::<ListHeader>::new(MAX_LISTS)?;
        let pool = KernelSlice::<BoListEntry>::new(BO_LIST_POOL_ENTRIES)?;
        *cell = Some(BoLists::new(headers, pool));
    }
    cell.as_mut().ok_or(Error::NoDevice)
}

/// Frees the device's BO lists and pooled CS scratch buffers at remove, after the memory manager is gone.
pub fn detach(index: usize) {
    if let Some(slot) = LISTS.get(index) {
        // SAFETY: memory::detach already ran, so no with_memory reaches this cell.
        unsafe { *slot.lists.get() = None };
    }
    if let Some(pool) = CS_SCRATCH.get(index) {
        for slot in pool.iter() {
            // SAFETY: drm_dev_unplug drained every ioctl before detach runs.
            unsafe { *slot.buf.get() = None };
            slot.state.store(SCRATCH_EMPTY, Ordering::Release);
        }
    }
}

/// A file closes: its contexts (and their queued jobs) and BO lists go.
pub fn file_close(cookie: u64, file: u32) {
    let index = match device_index(cookie) {
        Some(index) => index,
        None => return,
    };

    let _ = with_device(index, |bridge, device| {
        let mut objects = KernelObjects { pdev: bridge.pdev, release: crate::release };
        device.contexts.close_file(&mut device.sched, &mut objects, file, &mut |_| {});
    });
    let _ = with_memory(index, |_| {
        if let Ok(lists) = lists(index) {
            lists.close_file(file);
        }
    });
}

/// Runs a submission ioctl; None when the number belongs to another subsystem.
pub fn ioctl(cookie: u64, file: u32, drm_file: u64, number: u32, arg: &mut [u8]) -> Option<i32> {
    let ioctl = AmdgpuIoctl::from_number(number)?;
    let index = match device_index(cookie) {
        Some(index) => index,
        None => return Some(Error::NoDevice.to_errno()),
    };

    let result = match ioctl {
        AmdgpuIoctl::Ctx => ctx_ioctl(index, file, drm_file, arg),
        AmdgpuIoctl::Cs => cs_ioctl(index, cookie, file, drm_file, arg),
        AmdgpuIoctl::BoList => bo_list_ioctl(index, file, arg),
        AmdgpuIoctl::WaitCs => wait_cs_ioctl(index, file, arg),
        AmdgpuIoctl::WaitFences => wait_fences_ioctl(index, file, arg),
        AmdgpuIoctl::FenceToHandle => fence_to_handle_ioctl(index, file, drm_file, arg),
        AmdgpuIoctl::Info if slate_xtx::uapi::is_vram_lost_info(ioctl, arg) => vram_lost_info_ioctl(index, arg),
        _ => return None,
    };

    Some(match result {
        Ok(()) => 0,
        Err(error) => error.to_errno(),
    })
}

fn caller(file: u32, drm_file: u64) -> Caller {
    // SAFETY: drm_file is the calling ioctl's open file.
    let may_raise_priority = unsafe { slate_xtx_bridge_may_raise_priority(drm_file) } != 0;
    Caller { file, may_raise_priority }
}

fn ctx_ioctl(index: usize, file: u32, drm_file: u64, arg: &mut [u8]) -> Result<()> {
    let caller = caller(file, drm_file);
    let op = if arg.len() >= 4 { get32(arg, 0) } else { 0 };
    // SAFETY: reads current->tgid in ioctl process context.
    let pid = unsafe { slate_xtx_bridge_current_tgid() };

    with_device(index, |bridge, device| {
        let mut objects = KernelObjects { pdev: bridge.pdev, release: crate::release };
        ctx::ioctl(&mut device.contexts, &mut device.sched, &mut objects, &caller, arg, &mut NoPstate, &mut |_| {})?;
        if op == ctx::OP_ALLOC_CTX && arg.len() >= 4 {
            device.contexts.set_owner_pid(file, get32(arg, 0), pid);
        }
        Ok(())
    })
    .unwrap_or(Err(Error::NoDevice))
}

/// AMDGPU_INFO_VRAM_LOST_COUNTER (RC11): returns the live vram_lost counter to Mesa.
fn vram_lost_info_ioctl(index: usize, arg: &mut [u8]) -> Result<()> {
    let (pointer, size) = slate_xtx::uapi::info_return_target(arg)?;
    let count = with_device(index, |_, device| device.contexts.counters.vram_lost).ok_or(Error::NoDevice)?;
    let bytes = count.to_le_bytes();
    let copy_len = (size as usize).min(bytes.len());

    if copy_len > 0 {
        // SAFETY: user pointer copy outside any lock.
        status(unsafe { slate_xtx_bridge_copy_to_user(pointer, bytes.as_ptr(), copy_len as u64) })?;
    }

    Ok(())
}

/// Keep the syncobj outputs and foreign fence owners together. Dropping
/// the buffer releases outstanding references on every error path.
struct CsSync {
    post: [PostDep; cs::MAX_CS_POST_DEPS],
    foreign: [Option<Dependency>; FOREIGN_KEEP],
}

impl Default for CsSync {
    fn default() -> Self {
        Self { post: [PostDep::default(); cs::MAX_CS_POST_DEPS], foreign: [const { None }; FOREIGN_KEEP] }
    }
}

#[derive(Default)]
struct CsJob {
    prepared: cs::Prepared,
    plan: cs::Plan,
}

const CS_SCRATCH_SLOTS: usize = 4;
const CS_INLINE_IBS: usize = 16;
const CS_INLINE_BOS: usize = 512;
const SCRATCH_EMPTY: u8 = 0;
const SCRATCH_IDLE: u8 = 1;
const SCRATCH_BUSY: u8 = 2;

/// Reusable per-CS working buffers so normal submissions perform zero heap allocations.
struct CsScratch {
    ibs: [CsIb; CS_INLINE_IBS],
    deps: [CsDep; MAX_CS_DEPS],
    sync: CsSync,
    bos: [BoListEntry; CS_INLINE_BOS],
    entries: [ReserveEntry; CS_INLINE_BOS + 1],
    job: CsJob,
}

struct CsScratchBox {
    _object: BridgeObject,
    ptr: *mut CsScratch,
}

impl CsScratchBox {
    #[inline(never)]
    fn new() -> Result<Self> {
        let bytes = core::mem::size_of::<CsScratch>() as u64;
        crate::recovery::note_general_allocation();
        let mut handle = 0;
        // SAFETY: allocates a zeroed 8-byte-aligned kernel buffer.
        status(unsafe { crate::slate_xtx_bridge_alloc_buffer(bytes, &mut handle) })?;
        let object = BridgeObject::adopt_checked(OwnerKind::KernelBuffer, handle, release)?;
        let (mut address, mut size) = (0u64, 0u64);
        // SAFETY: handle is the live buffer just allocated.
        unsafe { crate::slate_xtx_bridge_buffer_view(handle, &mut address, &mut size) };
        let ptr = address as *mut CsScratch;
        // SAFETY: address is 8-byte aligned and holds at least size_of::<CsScratch>() bytes.
        // Initialize fields in place to stay within the kernel stack budget.
        unsafe {
            for i in 0..CS_INLINE_IBS {
                addr_of_mut!((*ptr).ibs[i]).write(CsIb::default());
            }
            for i in 0..MAX_CS_DEPS {
                addr_of_mut!((*ptr).deps[i]).write(CsDep::default());
            }
            for i in 0..cs::MAX_CS_POST_DEPS {
                addr_of_mut!((*ptr).sync.post[i]).write(PostDep::default());
            }
            for i in 0..FOREIGN_KEEP {
                addr_of_mut!((*ptr).sync.foreign[i]).write(None);
            }
            for i in 0..CS_INLINE_BOS {
                addr_of_mut!((*ptr).bos[i]).write(BoListEntry::default());
            }
            for i in 0..=CS_INLINE_BOS {
                addr_of_mut!((*ptr).entries[i]).write(ReserveEntry::default());
            }
            addr_of_mut!((*ptr).job.prepared).write(cs::Prepared::default());
            addr_of_mut!((*ptr).job.plan).write(cs::Plan::default());
        }
        Ok(Self { _object: object, ptr })
    }

    fn get_mut(&mut self) -> &mut CsScratch {
        // SAFETY: self exclusively owns the initialized CsScratch allocation.
        unsafe { &mut *self.ptr }
    }
}

impl Drop for CsScratchBox {
    fn drop(&mut self) {
        // SAFETY: initialized in new(); drop before _object frees the backing buffer.
        unsafe { core::ptr::drop_in_place(self.ptr) };
    }
}

struct CsScratchSlot {
    state: AtomicU8,
    buf: UnsafeCell<Option<CsScratchBox>>,
}

// SAFETY: buf is accessed exclusively by the thread that transitioned state to SCRATCH_BUSY,
// or by detach after drm_dev_unplug drained all ioctls.
unsafe impl Sync for CsScratchSlot {}

static CS_SCRATCH: [[CsScratchSlot; CS_SCRATCH_SLOTS]; MAX_DEVICES] = [const {
    [const { CsScratchSlot { state: AtomicU8::new(SCRATCH_EMPTY), buf: UnsafeCell::new(None) } }; CS_SCRATCH_SLOTS]
}; MAX_DEVICES];

enum CsScratchGuard {
    Pooled(&'static CsScratchSlot),
    Transient(CsScratchBox),
}

impl CsScratchGuard {
    fn acquire(index: usize) -> Result<Self> {
        if let Some(pool) = CS_SCRATCH.get(index) {
            for slot in pool.iter() {
                if slot.state.compare_exchange(SCRATCH_IDLE, SCRATCH_BUSY, Ordering::Acquire, Ordering::Relaxed).is_ok()
                {
                    return Ok(Self::Pooled(slot));
                }
            }
            for slot in pool.iter() {
                if slot.state.compare_exchange(SCRATCH_EMPTY, SCRATCH_BUSY, Ordering::Acquire, Ordering::Relaxed).is_ok()
                {
                    match CsScratchBox::new() {
                        Ok(boxed) => {
                            // SAFETY: this thread exclusively owns the BUSY slot.
                            unsafe { *slot.buf.get() = Some(boxed) };
                            return Ok(Self::Pooled(slot));
                        }
                        Err(error) => {
                            slot.state.store(SCRATCH_EMPTY, Ordering::Release);
                            return Err(error);
                        }
                    }
                }
            }
        }
        CsScratchBox::new().map(Self::Transient)
    }

    fn get_mut(&mut self) -> &mut CsScratch {
        match self {
            // SAFETY: this guard exclusively owns the BUSY slot.
            Self::Pooled(slot) => unsafe { (*slot.buf.get()).as_mut().unwrap_unchecked().get_mut() },
            Self::Transient(boxed) => boxed.get_mut(),
        }
    }
}

impl Drop for CsScratchGuard {
    fn drop(&mut self) {
        // Release any leftover foreign fence references/watches before returning to pool.
        for dep in self.get_mut().sync.foreign.iter_mut() {
            *dep = None;
        }
        if let Self::Pooled(slot) = self {
            slot.state.store(SCRATCH_IDLE, Ordering::Release);
        }
    }
}

/// Holds the Linux GEM references across the gap between looking up BOs under
/// Slate's memory mutex and acquiring dma_resv locks outside that mutex.
struct CsReservations(u64);

impl Drop for CsReservations {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: this handle owns the ww context and all references in the batch.
            unsafe { crate::slate_xtx_bridge_cs_batch_free(self.0) }
        }
    }
}

/// Submissions refused for lack of memory since load; the first few and then every 256th
/// are logged, as amdgpu logs "Not enough memory for command submission".
static CS_NO_MEMORY: AtomicU32 = AtomicU32::new(0);

/// Names the stage of a submission that ran out of memory in the kernel log, with the
/// memory manager's table use when the caller has it, so the full table shows.
#[inline(never)]
fn note_no_memory(stage: &str, state: Option<&MemoryState>, error: Error) -> Error {
    if error == Error::OutOfMemory {
        let count = CS_NO_MEMORY.fetch_add(1, Ordering::Relaxed);

        if count < 8 || count.is_multiple_of(256) {
            match state.map(|state| state.manager.table_use()) {
                Some(tables) => {
                    log(LOG_INFO, format_args!("CS out of memory at {} (#{}): {:?}", stage, count + 1, tables));
                    // Its own line: the kernel log truncates long ones.
                    if let Some(buffer) = state.and_then(|state| state.manager.peek_last_refused()) {
                        log(LOG_INFO, format_args!("CS out of memory (#{}): {:?}", count + 1, buffer));
                    }
                }
                None => log(LOG_INFO, format_args!("CS out of memory at {} (#{})", stage, count + 1)),
            }
        }
    }

    error
}

/// amdgpu_cs_ioctl: parse, buffers and plan under the memory lock with the device
/// lock nested for planning and pushing, then the syncobj signals without locks.
#[inline(never)]
fn cs_ioctl(index: usize, cookie: u64, file: u32, drm_file: u64, arg: &mut [u8]) -> Result<()> {
    let caller = caller(file, drm_file);
    let mut staged: Option<KernelSlice<u32>>;
    if arg.len() < cs::CS_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }
    let chunks = get32(arg, 8) as usize;
    let ib_cap = chunks.min(MAX_CS_IBS);
    let mut scratch_guard = CsScratchGuard::acquire(index)?;
    let mut overflow_ibs = if ib_cap > CS_INLINE_IBS { Some(KernelSlice::<CsIb>::new(ib_cap)?) } else { None };
    let mut overflow_entries: Option<KernelSlice<ReserveEntry>> = None;

    let scratch = scratch_guard.get_mut();
    let ibs_slice: &mut [CsIb] = match overflow_ibs.as_mut() {
        Some(slice) => &mut slice[..],
        None => &mut scratch.ibs[..ib_cap.max(1)],
    };
    let CsSync { post, foreign } = &mut scratch.sync;
    let mut bufs = CsBuffers { ibs: ibs_slice, deps: &mut scratch.deps, post, foreign, staged: &mut [] };
    let mut user = KernelUser;
    let mut sync = KernelSync::DeviceClient(crate::power::pdev_of(index));

    let mut parsed = cs::parse(&mut user, &mut sync, drm_file, cookie, arg, &mut bufs)?;

    // The JPEG IBs are copied and checked under the memory lock (parse_cs).
    staged = jpeg_staging(&parsed, bufs.ibs)?;
    if let Some(words) = staged.as_mut() {
        bufs.staged = &mut words[..];
    }

    let handles = parsed.bo_handles.map(|(count, _)| count).unwrap_or(0) as usize;
    let mut overflow_bos = if handles > CS_INLINE_BOS {
        Some(KernelSlice::<BoListEntry>::new(handles)?)
    } else {
        None
    };
    let bos_slice: &mut [BoListEntry] = match overflow_bos.as_mut() {
        Some(slice) => &mut slice[..],
        None => &mut scratch.bos[..handles],
    };
    if let Some((count, pointer)) = parsed.bo_handles {
        cs::read_bo_handles(&mut user, count, pointer, bos_slice)?;
    }

    let CsJob { prepared, plan } = &mut scratch.job;
    let entries_inline = &mut scratch.entries;
    let (reservations, resolved) = with_memory_lookup(index, |state| -> Result<_> {
        let list_len = match (parsed.bo_handles, parsed.bo_list_handle) {
            (None, handle) if handle != 0 => lists(index)?.entries(file, handle)?.len(),
            _ => handles,
        };
        let entries_slice: &mut [ReserveEntry] = if list_len + 1 > entries_inline.len() {
            overflow_entries = Some(KernelSlice::<ReserveEntry>::new(list_len + 1)?);
            &mut overflow_entries.as_mut().unwrap()[..]
        } else {
            &mut entries_inline[..list_len + 1]
        };
        let source = match (parsed.bo_handles, parsed.bo_list_handle) {
            (Some(_), _) => BoSource::Handles(&bos_slice[..handles]),
            (None, 0) => BoSource::None,
            (None, handle) => BoSource::Ids(lists(index)?.entries(file, handle)?),
        };

        let capacity = list_len + usize::from(parsed.user_fence.is_some());
        let batch = if capacity == 0 {
            0
        } else {
            // SAFETY: the batch has one reference slot per resolved entry.
            let batch = unsafe { crate::slate_xtx_bridge_cs_batch_create(capacity as u32) };
            if batch == 0 {
                return Err(Error::OutOfMemory);
            }
            batch
        };
        let reservations = CsReservations(batch);
        let resolved = cs::resolve_with_lookup(&parsed, source, entries_slice, |handle| {
            let mut raw = 0;
            // SAFETY: the calling DRM file is live and the batch owns the lookup reference.
            status(unsafe { crate::slate_xtx_bridge_cs_batch_lookup(batch, drm_file, handle, &mut raw) })?;
            state.manager.bo_ref(BoId::from_raw(raw).ok_or(Error::NoEntry)?)
        }, |id| {
            let bo = state.manager.bo_ref(id)?;
            let gem = state.manager.gem_handle(id)?;
            // SAFETY: the memory mutex protects the saved-list object during get_unless_zero.
            status(unsafe { crate::slate_xtx_bridge_cs_batch_hold(batch, gem) })?;
            Ok(bo)
        });
        // Even a partial list drops its last GEM references outside the memory mutex.
        Ok((reservations, resolved))
    }).ok_or(Error::NoDevice)??;
    let count = resolved.map_err(|error| note_no_memory("resolve", None, error))?;
    let entries: &mut [ReserveEntry] = match overflow_entries.as_mut() {
        Some(slice) => &mut slice[..count],
        None => &mut entries_inline[..count],
    };
    let mut attempt = 0u8;
    let mut queues_leaving = false;
    let mut queues_deadline = 0u64;
    let leader = loop {
        if reservations.0 != 0 {
            // Every gang member needs an IB. A single-IB submission publishes just one fence.
            let slots = parsed.num_ibs.min(cs::GANG_SIZE);
            // SAFETY: the batch owns the resolved objects and is unlocked on each attempt.
            let shared = unsafe { crate::slate_xtx_bridge_cs_batch_lock(reservations.0, slots as u32) };
            status(shared).map_err(|error| note_no_memory("reservation lock", None, error))?;
            if shared > 0 {
                for (i, entry) in entries.iter().enumerate() {
                    let mut raw = 0;
                    let explicit = entry.bo.flags() & slate_xtx::memory::bo::create::EXPLICIT_SYNC != 0;
                    // SAFETY: every shared entry is referenced and its reservation is locked.
                    status(unsafe {
                        crate::slate_xtx_bridge_cs_batch_input(reservations.0, i as u32, explicit as u32, &mut raw)
                    })?;
                    if raw != 0 {
                        let fence = FenceHold::adopt(&sync, raw)?;
                        cs::keep_reservation_fence(&mut sync, cookie, &mut parsed, &mut bufs, fence)?;
                    }
                }
            }
        }
        let outcome = with_memory(index, |state| -> Result<Option<FenceHold>> {
            if reservations.0 != 0 && attempt == 0 {
                // SAFETY: batch is live; checks if a private BO became shared in the lock gap.
                if unsafe { crate::slate_xtx_bridge_cs_batch_needs_relock(reservations.0) } != 0 {
                    return Err(Error::Again);
                }
            }
            state.manager.take_suspension_requested();
            let reservation = match cs::prepare_resolved_buffers(
                &mut state.manager, &mut state.bridge, &mut state.fences,
                FileId(file), &parsed, entries, prepared,
            ) {
                Ok(reservation) => reservation,
                Err(error) => {
                    // The room this job needs is held by a process whose user queues are
                    // being taken off the hardware: ttm_bo_validate waits for that.
                    queues_leaving = error == Error::OutOfMemory && state.manager.take_suspension_requested();
                    return Err(if queues_leaving { error } else { note_no_memory("buffer validation", Some(state), error) });
                }
            };
            let video = cs::prepare_video(&state.manager, &mut state.bridge, FileId(file), &parsed, &mut bufs, prepared);
            if let Err(error) = video {
                state.manager.release(reservation);
                return Err(error);
            }

            let submitted = plan_and_push(
                &caller, &parsed, &mut bufs, prepared, plan, state, &reservation, entries, &reservations,
            )
            .map_err(|error| note_no_memory("plan and push", None, error));
            let result = submitted.map(|(submitted, hold)| {
                cs::write_cs_out(arg, &submitted);
                hold
            });

            state.manager.release(reservation);
            result
        })
        .ok_or(Error::NoDevice)?;
        match outcome {
            Err(Error::Again) if reservations.0 != 0 && attempt == 0 => {
                // SAFETY: unlocks current reservations outside the memory mutex before relocking.
                unsafe { crate::slate_xtx_bridge_cs_batch_unlock(reservations.0) };
                attempt = 1;
            }
            Err(Error::OutOfMemory) if core::mem::take(&mut queues_leaving) => {
                if !crate::memory::queues_wait(&mut queues_deadline) {
                    break Err(note_no_memory("waiting for user queues to leave", None, Error::OutOfMemory))?;
                }
                if reservations.0 != 0 {
                    // SAFETY: as above; the suspend work needs these reservations free.
                    unsafe { crate::slate_xtx_bridge_cs_batch_unlock(reservations.0) };
                }
                crate::memory::queues_sleep();
            }
            other => break other?,
        }
    };

    drop(reservations);
    let post = &bufs.post[..parsed.num_post];
    if !post.is_empty() {
        let fence = match leader {
            Some(hold) => hold,
            None => {
                let stub = sync.fence_stub();
                FenceHold::adopt(&sync, stub)?
            }
        };
        syncobj::signal_post_deps(&mut sync, drm_file, post, fence.handle())?;
    }

    Ok(())
}

/// Room for the copies of a submit's JPEG IBs, if it has any.
#[inline(never)]
fn jpeg_staging(parsed: &cs::CsParsed, ibs: &[CsIb]) -> Result<Option<KernelSlice<u32>>> {
    match cs::jpeg_staged_dwords(parsed, ibs)? {
        0 => Ok(None),
        dwords => KernelSlice::new(dwords).map(Some),
    }
}

#[inline(never)]
/// Plans and pushes under the device lock and takes a reference to the leader's
/// dma_fence. Dependencies beyond the kept ones are waited for without the lock, between
/// the plan and a push under it again.
#[allow(clippy::too_many_arguments)]
fn plan_and_push(
    caller: &Caller,
    parsed: &cs::CsParsed,
    bufs: &mut CsBuffers<'_>,
    prepared: &cs::Prepared,
    plan: &mut cs::Plan,
    state: &mut MemoryState,
    reservation: &slate_xtx::memory::manager::Reservation,
    entries: &[ReserveEntry],
    reservations: &CsReservations,
) -> Result<(cs::Submitted, Option<FenceHold>)> {
    let fences = &mut state.fences;
    let index = fences.index;
    let file = FileId(caller.file);
    // SAFETY: reads current->tgid in ioctl process context.
    let tgid = unsafe { slate_xtx_bridge_current_tgid() };
    let game_gfx = crate::reserve::display_owner(index) != Some(tgid)
        && bufs.ibs[..parsed.num_ibs].iter().any(|ib| {
            matches!(ib.engine.0, slate_xtx::submit::ctx::HW_IP_GFX | slate_xtx::submit::ctx::HW_IP_COMPUTE)
        });
    // User-queue fences on the buffers are no scheduler dependency: CS waits for them on
    // the CPU first (amdgpu_sync_resv would add them as foreign fences).
    for fence in prepared.implicit.iter().flatten() {
        if let Some(result) = fences.wait_user_queue(fence, u64::MAX) {
            result?;
        }
    }

    let push = |bridge: &mut crate::KernelProbe,
                device: &mut slate_xtx::device::probe::ProbedDevice,
                bufs: &mut CsBuffers<'_>,
                plan: &cs::Plan,
                state: &mut MemoryState| {
        let submitted = with_submission(bridge, device, |hw, s, sched, contexts, objects| {
            sched.reclaim_full_rings(hw, s, objects);
            let submitted = cs::push_submit_with_fences(
                sched, contexts, s, hw, objects, caller, parsed, bufs, prepared, plan,
                &mut |fence, dma, usage| {
                    cs::publish_fence(&mut state.manager, entries, file, fence, usage)?;
                    if reservations.0 != 0 {
                        let write = usage == slate_xtx::memory::fences::Usage::Write;
                        // SAFETY: the job owns dma; every locked reservation has a slot for this timeline.
                        unsafe { crate::slate_xtx_bridge_cs_batch_publish(reservations.0, dma, write as u32) };
                    }
                    Ok(())
                },
            )?;
            let mut consumed = [FenceRef::new(0, 0); 4];
            let mut consumed_len = 0usize;
            for fence in plan.consumed_external.iter().flatten() {
                consumed[consumed_len] = *fence;
                consumed_len += 1;
            }
            if consumed_len > 0 {
                state.manager.prune_consumed_fences(entries, &consumed[..consumed_len]);
            }
            // The scheduler still owns this reference while the device lock is held.
            let hold = if parsed.num_post == 0 {
                None
            } else {
                submitted.leader_dma.map(|dma| FenceHold::get(&mut KernelSync::Client, dma)).transpose()?
            };
            Ok::<_, Error>((submitted, hold))
        })??;

        // begin_use for jobs on a gated video instance, then end_use arms the idle work.
        crate::video::begin_use(bridge, device);
        crate::video::poll(index, device);
        if game_gfx {
            crate::power::note_gfx_activity_locked(index, device);
        }
        crate::recovery::refresh_watchdog_locked(index, device);
        Ok(submitted)
    };

    // A plan without CPU waits, the usual case, is pushed in the same hold of the lock.
    let pushed = with_device(index, |bridge, device| {
        let mut objects = KernelObjects { pdev: bridge.pdev, release: crate::release };
        cs::plan_submit(&mut device.sched, &mut device.contexts, &mut objects, caller, parsed, bufs, prepared, plan)?;
        if plan.waits.iter().any(Option::is_some) {
            return Ok(None);
        }
        // Fast path only checks capacity. Fence polling takes this same
        // device lock, so drop it first when a full set needs pruning.
        match cs::reserve_submit::<_, JobFences>(&mut state.manager, None, reservation, entries, file, plan) {
            Ok(()) => push(bridge, device, bufs, plan, state).map(Some),
            Err(Error::Again) => Ok(None),
            Err(error) => Err(error),
        }
    })
    .ok_or(Error::NoDevice)??;
    if let Some(submitted) = pushed {
        return Ok(submitted);
    }

    for fence in plan.waits.iter().flatten() {
        state.fences.wait(fence, u64::MAX)?;
    }

    cs::reserve_submit(&mut state.manager, Some(&mut state.fences), reservation, entries, file, plan)?;
    with_device(index, |bridge, device| push(bridge, device, bufs, plan, state)).ok_or(Error::NoDevice)?
}

use slate_xtx::uapi::get32;

/// amdgpu_bo_list_ioctl: handles are resolved to buffer ids under the memory lock.
fn bo_list_ioctl(index: usize, file: u32, arg: &mut [u8]) -> Result<()> {
    if arg.len() < BO_LIST_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }

    let (operation, handle, number, info_size) = (get32(arg, 0), get32(arg, 4), get32(arg, 8), get32(arg, 12));
    let pointer = u64::from_le_bytes([arg[16], arg[17], arg[18], arg[19], arg[20], arg[21], arg[22], arg[23]]);

    let mut entries = match operation {
        bo_list::OP_CREATE | bo_list::OP_UPDATE => {
            bo_list::check_user_array(number, info_size)?;
            let mut entries = KernelSlice::<BoListEntry>::new((number as usize).max(1))?;
            cs::read_bo_handles(&mut KernelUser, number, pointer, &mut entries)?;
            Some(entries)
        }
        bo_list::OP_DESTROY => None,
        _ => return Err(Error::InvalidArgument),
    };

    let out = with_memory(index, |state| -> Result<u32> {
        let lists = lists(index)?;
        match entries.as_mut() {
            Some(entries) => {
                for entry in entries.iter_mut().take(number as usize) {
                    let bo = state.manager.lookup(&mut state.bridge, FileId(file), entry.raw_id as u32)?;
                    entry.raw_id = BoId::to_raw(bo.id);
                }
                let list = &entries[..number as usize];
                if operation == bo_list::OP_CREATE {
                    lists.create(file, list)
                } else {
                    lists.update(file, handle, list).map(|()| handle)
                }
            }
            None => {
                lists.destroy(file, handle);
                Ok(0)
            }
        }
    })
    .ok_or(Error::NoDevice)??;

    arg[..BO_LIST_ARG_BYTES].fill(0);
    arg[..4].copy_from_slice(&out.to_le_bytes());
    Ok(())
}

/// Finds a context's fence under the device lock and holds its dma_fence.
fn hold_ctx_fence(index: usize, file: u32, fence: cs::UserFence) -> Result<Option<FenceHold>> {
    with_device(index, |bridge, device| {
        let mut objects = KernelObjects { pdev: bridge.pdev, release: crate::release };
        let (ctx_id, engine, seq) = fence;
        let found = device.contexts.fence(&mut device.sched, &mut objects, file, ctx_id, engine, seq)?;
        cs::hold_fence(&mut KernelSync::Client, &device.sched, found)
    })
    .ok_or(Error::NoDevice)?
}

fn wait_cs_ioctl(index: usize, file: u32, arg: &mut [u8]) -> Result<()> {
    let (handle, timeout, engine, ctx_id) = cs::decode_wait_cs(arg)?;
    let hold = hold_ctx_fence(index, file, (ctx_id, engine, handle))?;
    let holds = [hold];

    let mut sync = KernelSync::Client;
    let outcome = cs::wait_holds(&mut sync, &holds, true, cs::deadline(timeout), &mut || poll_device(index))?;
    if outcome.signaled {
        cs::fence_status(&mut sync, &holds[0])?;
    }

    cs::write_wait_cs(arg, outcome.signaled);
    Ok(())
}

fn wait_fences_ioctl(index: usize, file: u32, arg: &mut [u8]) -> Result<()> {
    let (array, count, wait_all, timeout) = cs::decode_wait_fences(arg)?;
    if count == 0 || count > MAX_WAIT_FENCES {
        return Err(Error::InvalidArgument);
    }

    // The user array is read before any lock: a copy may fault on one of our mappings.
    let mut fences = KernelSlice::<cs::UserFence>::new(count as usize)?;
    for (position, fence) in fences.iter_mut().enumerate() {
        *fence = cs::read_user_fence(&mut KernelUser, array, position as u32)?;
    }

    let mut holds = KernelSlice::<Option<FenceHold>>::new(count as usize)?;
    for (hold, fence) in holds.iter_mut().zip(fences.iter()) {
        *hold = hold_ctx_fence(index, file, *fence)?;
    }

    let mut sync = KernelSync::Client;
    let outcome = cs::wait_holds(&mut sync, &holds, wait_all, cs::deadline(timeout), &mut || poll_device(index))?;

    cs::write_wait_fences(arg, &outcome);
    match (wait_all, outcome.first) {
        (true, _) if outcome.signaled => holds.iter().try_for_each(|hold| cs::fence_status(&mut sync, hold)),
        (false, Some(first)) => cs::fence_status(&mut sync, &holds[first]),
        _ => Ok(()),
    }
}

fn fence_to_handle_ioctl(index: usize, file: u32, drm_file: u64, arg: &mut [u8]) -> Result<()> {
    let (fence, what) = cs::decode_fence_to_handle(arg)?;
    let mut sync = KernelSync::Client;

    let hold = match hold_ctx_fence(index, file, fence)? {
        Some(hold) => hold,
        None => {
            let stub = sync.fence_stub();
            FenceHold::adopt(&sync, stub)?
        }
    };

    let handle = syncobj::fence_to_handle(&mut sync, drm_file, hold.handle(), what)?;
    cs::write_fence_to_handle(arg, handle);
    Ok(())
}
