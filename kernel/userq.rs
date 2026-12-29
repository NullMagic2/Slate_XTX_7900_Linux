//! Module: slate_xtx_kernel::userq
//! Purpose: kernel side of user queues: the USERQ, USERQ_SIGNAL and USERQ_WAIT ioctls,
//! the hang and resume work, eviction before moves, file close, suspend and remove.
//! Created: 2026-12-09
//! Ported from: amdgpu_userq.c, amdgpu_userq_fence.c (signal and wait ioctls) and
//! amdgpu_eviction_fence.c (suspend worker), Linux 7.4-rc6.
//! Architecture: lock order is memory, then device. Buffers (MQD, contexts, seq64,
//! write pointers, VA checks) are handled under the memory lock; slate_xtx::userq
//! runs under the device lock nested inside it. User copies and fence waits happen
//! with neither held, except the bounded waits the eviction hook makes for moves.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use slate_xtx::device::probe::{sync_userq_power, with_user_queues};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::gfx11::{USERQ_CSA_SIZE, USERQ_EOP_SIZE, USERQ_SHADOW_SIZE};
use slate_xtx::ip::{mes11, mqd_v11, sdma6};
use slate_xtx::memory::bo::BoId;
use slate_xtx::memory::fences::{FenceOps, Usage};
use slate_xtx::memory::manager::FILE_CAPACITY;
use slate_xtx::memory::pte::{VM_MTYPE_UC, VM_PAGE_READABLE};
use slate_xtx::memory::vm::{sign_extend, GPU_PAGE_SHIFT, VA_HOLE_MASK, VA_RESERVED_CSA_SIZE, VA_RESERVED_SEQ64_SIZE};
use slate_xtx::submit::cs;
use slate_xtx::submit::ctx::{HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX};
use slate_xtx::submit::fence::FenceRef;
use slate_xtx::submit::sync::{FenceHold, SyncBridge};
use slate_xtx::uapi::file::FileId;
use slate_xtx::uapi::userq::{
    self as args, fence_info_bytes, priority_permitted, read_u32_array, read_u64_array, SignalArgs, UserMqd, UserqIn,
    WaitArgs, FENCE_INFO_BYTES, OP_CREATE, OP_FREE,
};
use slate_xtx::uapi::AmdgpuIoctl;
use slate_xtx::userq::fence::{Created, FenceDrivers, Seq64Area, SEQ64_BYTES};
use slate_xtx::userq::manager::{HangOutcome, KernelPage, QueueDesc, QueueVas, Released, MAX_USER_QUEUES};

use crate::memory::{with_memory, KernelSlice, KernelUser, MemoryState};
use crate::objects::KernelObjects;
use crate::submit::{JobFences, KernelSync};
use crate::{
    device_index, slate_xtx_bridge_current_tgid, slate_xtx_bridge_fence_info, slate_xtx_bridge_fence_unwrap,
    slate_xtx_bridge_may_raise_priority, slate_xtx_bridge_monotonic_ns, slate_xtx_bridge_userq_hang_arm,
    slate_xtx_bridge_userq_resume_arm, slate_xtx_bridge_userq_resume_flush, slate_xtx_bridge_userq_works_cancel,
    with_device, MAX_DEVICES,
};

/// AMDGPU_USERQ_PROC_CTX_SZ and AMDGPU_USERQ_GANG_CTX_SZ: one page each.
const PROC_CTX_BYTES: u64 = 4096;
const GANG_CTX_BYTES: u64 = 4096;
/// AMDGPU_MQD_SIZE_ALIGN: the MQD plus a page, page aligned.
const GPU_PAGE_BYTES: u64 = 1 << GPU_PAGE_SHIFT;
/// User rptr and wptr are 64-bit values.
const POINTER_BYTES: u64 = 8;
/// DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: WAIT waits until a fence is attached.
const SYNCOBJ_WAIT_FOR_SUBMIT: u32 = 1 << 1;
const NS_PER_MS: u64 = 1_000_000;
/// How long destroy and eviction wait for a queue's last fence before they go on: the
/// hang work resets a queue that does not finish, so this only bounds a stuck process.
const LAST_FENCE_WAIT_MS: u64 = 10_000;
/// How long evicted queues stay off before the resume work maps them again, so memory
/// can move their buffers meanwhile (upstream restores at once and may thrash).
const RESTORE_DELAY_MS: u64 = 50;
/// Queues one eviction waits for at most; the rest of a larger process are unmapped
/// without the wait (KFD queues have no user fences to wait for).
const EVICT_FENCES: usize = 64;
/// Leaves one timeline point may unwrap to before the rest are waited for directly.
const UNWRAP_LEAVES: usize = 64;

/// Whether a device's user-queue works may run; the works themselves are static in
/// kernel/userq_bridge.c (not address-taken, so they stay off every indirect call).
static ATTACHED: [AtomicBool; MAX_DEVICES] = [const { AtomicBool::new(false) }; MAX_DEVICES];

fn now_ms() -> u64 {
    // SAFETY: reads the monotonic clock.
    let ns = unsafe { slate_xtx_bridge_monotonic_ns() };
    ns / NS_PER_MS
}

fn attached(index: usize) -> bool {
    ATTACHED.get(index).is_some_and(|flag| flag.load(Ordering::Acquire))
}

/// Moves the hang work to the earliest queue deadline (amdgpu_userq_start_hang_detect_work).
fn arm_hang_work(index: usize, next: Option<u64>) {
    if let (true, Some(deadline)) = (attached(index), next) {
        // SAFETY: index is a device slot; mod_delayed_work never sleeps.
        unsafe { slate_xtx_bridge_userq_hang_arm(index as u32, deadline.saturating_sub(now_ms())) };
    }
}

/// Runs the evict-and-restore work after delay_ms.
pub(crate) fn arm_resume(index: usize, delay_ms: u64) {
    if attached(index) {
        // SAFETY: index is a device slot; mod_delayed_work never sleeps.
        unsafe { slate_xtx_bridge_userq_resume_arm(index as u32, delay_ms) };
    }
}

/// One bit per file of a device, set and taken without a lock.
struct FileBits {
    words: [AtomicU64; FILE_WORDS],
}

impl FileBits {
    const fn new() -> FileBits {
        FileBits { words: [const { AtomicU64::new(0) }; FILE_WORDS] }
    }

    fn set(&self, file: FileId, on: bool) {
        if let Some(word) = self.words.get(file.index() / 64) {
            let bit = 1 << (file.index() % 64);
            if on {
                word.fetch_or(bit, Ordering::AcqRel);
            } else {
                word.fetch_and(!bit, Ordering::AcqRel);
            }
        }
    }

    fn test(&self, file: FileId) -> bool {
        self.words
            .get(file.index() / 64)
            .is_some_and(|word| word.load(Ordering::Acquire) & (1 << (file.index() % 64)) != 0)
    }

    /// Visits every set bit without clearing it.
    fn for_each(&self, mut visit: impl FnMut(FileId)) {
        for (word_index, word) in self.words.iter().enumerate() {
            let mut bits = word.load(Ordering::Acquire);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                visit(FileId((word_index * 64 + bit) as u32));
            }
        }
    }

    /// Takes every set bit, calling visit with each file.
    fn take_all(&self, mut visit: impl FnMut(FileId)) {
        for (word_index, word) in self.words.iter().enumerate() {
            let mut bits = word.swap(0, Ordering::AcqRel);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                visit(FileId((word_index * 64 + bit) as u32));
            }
        }
    }
}

/// Bit words covering every file of a device.
const FILE_WORDS: usize = FILE_CAPACITY.div_ceil(64);

/// Per device: files whose queues run under an armed eviction fence, files whose
/// eviction memory asked for, and files whose restore SIGNAL needs at once.
static ARMED: [FileBits; MAX_DEVICES] = [const { FileBits::new() }; MAX_DEVICES];
static EVICT_REQUESTED: [FileBits; MAX_DEVICES] = [const { FileBits::new() }; MAX_DEVICES];
static RESTORE_NOW: [FileBits; MAX_DEVICES] = [const { FileBits::new() }; MAX_DEVICES];
/// Per device: files with KFD SVM ranges to map again before their queues return (KF11).
static SVM_STALE: [FileBits; MAX_DEVICES] = [const { FileBits::new() }; MAX_DEVICES];
/// Per device: files whose mm received MMU_NOTIFY_RELEASE (exiting before /dev/kfd closes).
static MM_RELEASED: [FileBits; MAX_DEVICES] = [const { FileBits::new() }; MAX_DEVICES];
/// True from pm_prepare through pm_resume/pm_complete so background restore work cannot
/// re-arm user queues while VRAM is being evicted for system sleep.
static SUSPENDING: [AtomicBool; MAX_DEVICES] = [const { AtomicBool::new(false) }; MAX_DEVICES];

/// Maximum time an MMU notifier waits for MES/recovery to confirm queues left hardware.
const HMM_EVICT_TIMEOUT_MS: u64 = 5_000;
const HMM_EVICT_STEP_MS: u32 = 10;

pub(crate) fn is_svm_stale(index: usize, file: FileId) -> bool {
    SVM_STALE.get(index).is_some_and(|bits| bits.test(file))
}

pub(crate) fn is_mm_released(index: usize, file: FileId) -> bool {
    MM_RELEASED.get(index).is_some_and(|bits| bits.test(file))
}

/// A KFD SVM/userptr range's pages are about to change (svm_range_evict with XNACK off)
/// or the process's mm is being released (MMU_NOTIFY_RELEASE): called under write lock of
/// slate_kfd_hmm_rwsem[index]. Takes only the device lock and waits until hardware queues
/// of this file are confirmed off MES before returning to the kernel MM subsystem.
pub fn svm_invalidated(index: usize, file: FileId, release: bool) {
    if let Some(bits) = SVM_STALE.get(index) {
        bits.set(file, true);
    }
    if release {
        if let Some(bits) = MM_RELEASED.get(index) {
            bits.set(file, true);
        }
    }
    evict_for_hmm(index, file, release);
    if !release {
        arm_resume(index, RESTORE_DELAY_MS);
    }
}

/// Waits until every queue of `file` is off hardware (evicted or reset) before letting
/// an MMU notifier return `true` and free unpinned user pages back to the kernel.
#[inline(never)]
fn evict_for_hmm(index: usize, file: FileId, release: bool) {
    let deadline = now_ms().saturating_add(HMM_EVICT_TIMEOUT_MS);
    loop {
        let evicted = if release {
            evict_for_mm_release(index, file)
        } else {
            evict_for_move_inner(index, file, true, false)
        };
        let still_live = with_device(index, |_, device| device.userq.file_has_live_hw_queues(file.0)).unwrap_or(false);
        if evicted.is_ok() && !still_live {
            return;
        }
        if !attached(index) || crate::recovery::is_device_lost(index) {
            return;
        }
        if now_ms() >= deadline {
            crate::log(
                crate::LOG_ERROR,
                format_args!(
                    "device {}: timed out waiting for user queues of file {} to leave hardware during MMU invalidation (release={}, err={:?})",
                    index, file.0, release, evicted
                ),
            );
            return;
        }
        // SAFETY: blockable MMU notifier context; no spinlock or device lock is held here.
        unsafe { crate::slate_xtx_bridge_sleep_ms(HMM_EVICT_STEP_MS) };
    }
}

/// Permanently stops every user/KFD queue of `file` when MMU_NOTIFY_RELEASE fires.
#[inline(never)]
fn evict_for_mm_release(index: usize, file: FileId) -> Result<()> {
    let mut last = [None; EVICT_FENCES];
    let _ = with_device(index, |_, device| {
        if device.userq.process(file.0).is_some_and(|p| p.eviction.is_armed()) {
            device.userq.last_fences(file.0, &mut last);
        }
    });
    for (driver, seqno) in last.iter().flatten() {
        let _ = wait_user_fence(index, *driver, *seqno, LAST_FENCE_WAIT_MS);
    }

    let failed = with_device(index, |bridge, device| {
        if device.userq.process(file.0).is_none() {
            return Ok(false);
        }
        if !device.submit.mes.sched_ready
            || device.submit.wb.in_use() as usize == slate_xtx::submit::wb::MAX_WB
        {
            if let Some(process) = device.userq.process_mut(file.0) {
                process.kfd_mm_released = true;
                process.restore_pending = false;
            }
            return Err(Error::Busy);
        }
        with_user_queues(bridge, device, |hw, s, userq, _, objects| {
            userq.kfd_release_mm(hw, s, objects, file.0)
        })
    })
    .ok_or(Error::NoDevice)??;

    if failed {
        let failure = with_device(index, |_, device| device.userq.last_evict_failure).flatten();
        crate::log(
            crate::LOG_WARNING,
            format_args!("user queues of file {} would not leave the hardware on mm release: {:?}", file.0, failure),
        );
        match with_device(index, |_, device| device.userq.kfd_hung_doorbell(file.0)).flatten() {
            Some(doorbell) => {
                crate::recovery::request_kfd_queue_reset(index, doorbell, crate::kfd::file_tgid(index, file))
            }
            None => crate::recovery::request_userq_reset(index, 0, 0),
        }
    }

    sync_armed(index, file);
    if failed {
        return Err(Error::Busy);
    }
    crate::kfd::note_queues(index, file, true);
    report_runtime(index);
    Ok(())
}

/// A munmap split a mapped SVM range: the rest is mapped again by the resume work.
pub fn svm_remap_requested(index: usize, file: FileId) {
    if let Some(bits) = SVM_STALE.get(index) {
        bits.set(file, true);
    }
    arm_resume(index, 0);
}

/// Mirrors a process's eviction fence into ARMED, for the lock-free check memory makes.
pub(crate) fn sync_armed(index: usize, file: FileId) {
    let armed = with_device(index, |_, device| device.userq.process(file.0).is_some_and(|p| p.eviction.is_armed()))
        .unwrap_or(false);
    if let Some(bits) = ARMED.get(index) {
        bits.set(file, armed);
    }
}

/// Called with the memory lock held. Probing the eviction fence must not queue
/// work for a file that the LRU scan may skip. Recheck it when requesting suspension.
pub fn queues_active(index: usize, file: FileId, suspend: bool) -> bool {
    let armed = ARMED.get(index).is_some_and(|bits| bits.test(file));

    if armed && suspend {
        if let Some(bits) = EVICT_REQUESTED.get(index) {
            bits.set(file, true);
        }
        arm_resume(index, 0);
    }

    armed
}

/// Probe: the policy RC16 resolved; the works may run from now on.
pub fn attach(index: usize, device: &mut slate_xtx::device::probe::ProbedDevice) -> Result<()> {
    let flag = ATTACHED.get(index).ok_or(Error::InvalidArgument)?;
    device.userq.policy = device.recovery.user_queues;
    flag.store(device.userq.enabled(), Ordering::Release);

    Ok(())
}

/// KFD (M15) runs its queues through this table whatever the user_queue policy, so its
/// eviction and restore need the works too.
pub(crate) fn enable_works(index: usize) {
    if let Some(flag) = ATTACHED.get(index) {
        flag.store(true, Ordering::Release);
    }
}

/// Remove, before the memory manager goes: the works stop and every queue and process
/// is dropped without MES (pending fences fail with ENODEV). Their kernel pages and the
/// seq64 page are memory-manager buffers, which memory::detach frees with the manager
/// right after; taking the memory lock here would put the GEM release path on remove's
/// stack for nothing.
pub fn detach(index: usize) {
    if let Some(flag) = SUSPENDING.get(index) {
        flag.store(false, Ordering::Release);
    }
    if let Some(flag) = ATTACHED.get(index) {
        flag.store(false, Ordering::Release);
        // SAFETY: index is a device slot; no lock is held while the works are waited for.
        unsafe { slate_xtx_bridge_userq_works_cancel(index as u32) };
    }

    let _ = with_device(index, |bridge, device| {
        let mut objects = KernelObjects { pdev: bridge.pdev, release: crate::release };
        let mut released = [Released::default(); 1];
        while device.userq.teardown(&mut objects, &mut released) > 0 {}
        let _ = device.userq.fences.take_area();
    });
    for bits in [&ARMED, &EVICT_REQUESTED, &RESTORE_NOW, &SVM_STALE, &MM_RELEASED] {
        if let Some(bits) = bits.get(index) {
            bits.take_all(|_| {});
        }
    }
    SEQ64_PAGE.forget(index);
    MES_PAGE_POOL.forget(index);
}

/// Kind of MES-referenced kernel page. Each kind lives in its own device-wide FIFO
/// pool and is never returned to the user VRAM buddy allocator while the device is
/// bound, preventing MES firmware from ever overwriting a live user command buffer
/// or surface if it retains a cached context pointer after teardown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MesPageKind {
    ProcCtx,
    GangCtx,
    Mqd,
}

const MES_MQD_POOL_BYTES: u64 =
    ((mqd_v11::gfx::SIZE_DW as u64 * 4) + GPU_PAGE_BYTES).next_multiple_of(GPU_PAGE_BYTES);

impl MesPageKind {
    const fn bytes(self) -> u64 {
        match self {
            MesPageKind::ProcCtx => PROC_CTX_BYTES,
            MesPageKind::GangCtx => GANG_CTX_BYTES,
            MesPageKind::Mqd => MES_MQD_POOL_BYTES,
        }
    }
}

struct PageRing<const N: usize> {
    entries: [Option<KernelPage>; N],
    head: usize,
    len: usize,
}

impl<const N: usize> PageRing<N> {
    const fn new() -> Self {
        Self { entries: [None; N], head: 0, len: 0 }
    }

    fn pop(&mut self) -> Option<KernelPage> {
        if self.len == 0 {
            return None;
        }
        let page = self.entries[self.head].take();
        self.head = (self.head + 1) % N;
        self.len -= 1;
        page
    }

    fn push(&mut self, page: KernelPage) {
        if self.len < N {
            let tail = (self.head + self.len) % N;
            self.entries[tail] = Some(page);
            self.len += 1;
        }
    }

    fn clear(&mut self) {
        for slot in self.entries.iter_mut() {
            *slot = None;
        }
        self.head = 0;
        self.len = 0;
    }
}

struct DeviceMesPool {
    proc_ctx: PageRing<{ slate_xtx::userq::manager::MAX_USERQ_PROCESSES }>,
    gang_ctx: PageRing<MAX_USER_QUEUES>,
    mqd: PageRing<MAX_USER_QUEUES>,
}

impl DeviceMesPool {
    const fn new() -> Self {
        Self { proc_ctx: PageRing::new(), gang_ctx: PageRing::new(), mqd: PageRing::new() }
    }

    fn pop(&mut self, kind: MesPageKind) -> Option<KernelPage> {
        match kind {
            MesPageKind::ProcCtx => self.proc_ctx.pop(),
            MesPageKind::GangCtx => self.gang_ctx.pop(),
            MesPageKind::Mqd => self.mqd.pop(),
        }
    }

    fn push(&mut self, kind: MesPageKind, page: KernelPage) {
        match kind {
            MesPageKind::ProcCtx => self.proc_ctx.push(page),
            MesPageKind::GangCtx => self.gang_ctx.push(page),
            MesPageKind::Mqd => self.mqd.push(page),
        }
    }

    fn clear(&mut self) {
        self.proc_ctx.clear();
        self.gang_ctx.clear();
        self.mqd.clear();
    }
}

struct MesPagePools {
    pools: [UnsafeCell<DeviceMesPool>; MAX_DEVICES],
}

// SAFETY: each cell is accessed only under the memory lock of its index (or during
// detach after every user has stopped).
unsafe impl Sync for MesPagePools {}

impl MesPagePools {
    fn pop(&self, index: usize, kind: MesPageKind) -> Option<KernelPage> {
        let cell = self.pools.get(index)?;
        // SAFETY: the caller holds the memory lock of index.
        unsafe { (*cell.get()).pop(kind) }
    }

    fn push(&self, index: usize, kind: MesPageKind, page: KernelPage) {
        if let Some(cell) = self.pools.get(index) {
            // SAFETY: the caller holds the memory lock of index.
            unsafe { (*cell.get()).push(kind, page) };
        }
    }

    fn forget(&self, index: usize) {
        if let Some(cell) = self.pools.get(index) {
            // SAFETY: detach runs after every user of the cell stopped, before memory::detach.
            unsafe { (*cell.get()).clear() };
        }
    }
}

static MES_PAGE_POOL: MesPagePools =
    MesPagePools { pools: [const { UnsafeCell::new(DeviceMesPool::new()) }; MAX_DEVICES] };

/// Allocates or reuses a zeroed, device-owned MES page under the memory lock of index.
pub(crate) fn mes_page(index: usize, state: &mut MemoryState, kind: MesPageKind) -> Result<KernelPage> {
    let bytes = kind.bytes();
    if let Some(page) = MES_PAGE_POOL.pop(index, kind) {
        state.manager.zero_kernel_page(&mut state.bridge, page.vram_offset, bytes)?;
        return Ok(page);
    }
    let (bo, vram_offset, gpu_addr) =
        state.manager.create_device_kernel_page(&mut state.bridge, &mut state.fences, bytes)?;
    Ok(KernelPage { bo, vram_offset, gpu_addr })
}

/// Returns a retired MES page to its isolated FIFO pool under the memory lock of index.
pub(crate) fn recycle_mes_page(index: usize, kind: MesPageKind, page: KernelPage) {
    MES_PAGE_POOL.push(index, kind, page);
}

/// Runs a user-queue ioctl; None when the number belongs to another subsystem. Kept
/// out of line so its locals do not grow ioctl_awake's frame on every ioctl path.
#[inline(never)]
pub fn ioctl(cookie: u64, file: u32, drm_file: u64, number: u32, arg: &mut [u8]) -> Option<i32> {
    let ioctl = AmdgpuIoctl::from_number(number)?;
    let index = device_index(cookie)?;

    let result = match ioctl {
        AmdgpuIoctl::Userq => userq_ioctl(index, FileId(file), drm_file, arg),
        AmdgpuIoctl::UserqSignal => signal_ioctl(index, FileId(file), drm_file, arg),
        AmdgpuIoctl::UserqWait => wait_ioctl(index, FileId(file), drm_file, arg),
        _ => return None,
    };

    Some(match result {
        Ok(()) => 0,
        Err(error) => error.to_errno(),
    })
}

/// amdgpu_userq_enabled: ENOTSUPP when no engine takes user queues, as upstream.
fn require_enabled(index: usize) -> Result<()> {
    match with_device(index, |_, device| device.userq.enabled()) {
        Some(true) => Ok(()),
        Some(false) => Err(Error::KernelNotSupported),
        None => Err(Error::NoDevice),
    }
}

/// amdgpu_userq_ioctl.
#[inline(never)]
fn userq_ioctl(index: usize, file: FileId, drm_file: u64, arg: &mut [u8]) -> Result<()> {
    require_enabled(index)?;

    let input = UserqIn::parse(arg)?;
    input.validate(false)?;

    match input.op {
        OP_CREATE => {
            let queue_id = create(index, file, drm_file, &input)?;
            args::write_queue_id(arg, queue_id)
        }
        OP_FREE => destroy(index, file, input.queue_id),
        _ => Err(Error::InvalidArgument),
    }
}

/// amdgpu_userq_create: the IP-specific MQD is copied first, then the buffers are
/// checked and made under the memory lock and the queue is mapped under the device lock.
fn create(index: usize, file: FileId, drm_file: u64, input: &UserqIn) -> Result<u32> {
    // SAFETY: drm_file is the calling ioctl's open file.
    let may_raise = unsafe { slate_xtx_bridge_may_raise_priority(drm_file) } != 0;
    priority_permitted(input.priority(), may_raise, may_raise)?;

    let supported = with_device(index, |_, device| device.userq.supports(input.ip_type)).ok_or(Error::NoDevice)?;
    if !supported {
        return Err(Error::InvalidArgument);
    }

    if input.mqd_size != input.expected_mqd_size() || (input.ip_type != HW_IP_COMPUTE && input.mqd == 0) {
        return Err(Error::InvalidArgument);
    }

    let mut raw = [0u8; args::MQD_GFX11_BYTES as usize];
    let raw = &mut raw[..input.mqd_size as usize];
    KernelUserCopy::read(input.mqd, raw)?;
    let mqd = UserMqd::parse(input.ip_type, raw)?;
    // SAFETY: reads the calling task's thread group id.
    let owner_pid = unsafe { slate_xtx_bridge_current_tgid() };

    with_memory(index, |state| create_locked(index, state, file, input, &mqd, owner_pid)).ok_or(Error::NoDevice)?
}

/// One user copy through the memory bridge's user copy.
struct KernelUserCopy;

impl KernelUserCopy {
    fn read(pointer: u64, destination: &mut [u8]) -> Result<()> {
        use slate_xtx::memory::bridge::UserBridge;
        KernelUser.copy_from_user(pointer, destination)
    }
}

/// The checked VAs of a new queue (amdgpu_userq_input_va_validate for each).
fn check_vas(state: &MemoryState, file: FileId, input: &UserqIn, mqd: &UserMqd) -> Result<(QueueVas, BoId)> {
    let manager = &state.manager;
    let (queue, _) = manager.userq_va_covered(file, input.queue_va, input.queue_size)?;
    let (rptr, _) = manager.userq_va_covered(file, input.rptr_va, POINTER_BYTES)?;
    let (wptr, wptr_bo) = manager.userq_va_covered(file, input.wptr_va, POINTER_BYTES)?;
    let mut vas = QueueVas { queue, wptr, rptr, ..QueueVas::default() };

    match input.ip_type {
        HW_IP_COMPUTE => vas.eop = manager.userq_va_covered(file, mqd.eop_va, USERQ_EOP_SIZE)?.0,
        HW_IP_GFX => {
            vas.shadow = manager.userq_va_covered(file, mqd.shadow_va, USERQ_SHADOW_SIZE)?.0;
            vas.csa = manager.userq_va_covered(file, mqd.csa_va, USERQ_CSA_SIZE)?.0;
        }
        HW_IP_DMA => vas.csa = manager.userq_va_covered(file, mqd.csa_va, sdma6::USERQ_CSA_SIZE)?.0,
        _ => return Err(Error::InvalidArgument),
    }

    Ok((vas, wptr_bo))
}

/// A kernel page of the memory manager for the user-queue manager.
pub(crate) fn kernel_page(state: &mut MemoryState, owner: FileId, bytes: u64) -> Result<KernelPage> {
    let (bo, vram_offset, gpu_addr) =
        state.manager.create_kernel_page(&mut state.bridge, &mut state.fences, owner, bytes)?;

    Ok(KernelPage { bo, vram_offset, gpu_addr })
}

/// What create needs to know of the device before it makes buffers.
#[derive(Clone, Copy)]
struct DeviceFacts {
    has_area: bool,
    seq64_mapped: bool,
    has_proc_ctx: bool,
}

#[inline(never)]
fn create_locked(
    index: usize,
    state: &mut MemoryState,
    file: FileId,
    input: &UserqIn,
    mqd: &UserMqd,
    owner_pid: u64,
) -> Result<u32> {
    let (vas, wptr_bo) = check_vas(state, file, input, mqd)?;
    let (doorbell_bo, doorbell_index) =
        state.manager.userq_doorbell_index(&mut state.bridge, file, input.doorbell_handle, input.doorbell_offset)?;
    let wptr_mc_addr = state.manager.userq_wptr_address(&mut state.bridge, &mut state.fences, wptr_bo)?;
    let max_pfn = state.manager.max_pfn();
    let pd_addr = state.manager.vm(file)?.pd_address();

    // amdgpu_userq_mgr_init on first use, and what this process still lacks.
    let facts = with_device(index, |_, device| -> Result<DeviceFacts> {
        let has_area = device.userq.fences.area().is_some();
        let process = device.userq.open_process(file.0)?;
        Ok(DeviceFacts { has_area, seq64_mapped: process.seq64_mapped, has_proc_ctx: process.proc_ctx.is_some() })
    })
    .ok_or(Error::NoDevice)??;

    ensure_seq64(index, state, file, facts, max_pfn)?;
    if !facts.has_proc_ctx {
        let page = mes_page(index, state, MesPageKind::ProcCtx)?;
        let kept = with_device(index, |_, device| match device.userq.process_mut(file.0) {
            Some(process) if process.proc_ctx.is_none() => {
                process.proc_ctx = Some(page);
                true
            }
            _ => false,
        });
        if kept != Some(true) {
            recycle_mes_page(index, MesPageKind::ProcCtx, page);
        }
    }

    let mqd_page = mes_page(index, state, MesPageKind::Mqd)?;
    let gang_ctx = match mes_page(index, state, MesPageKind::GangCtx) {
        Ok(page) => page,
        Err(error) => {
            recycle_mes_page(index, MesPageKind::Mqd, mqd_page);
            return Err(error);
        }
    };

    let desc = QueueDesc {
        file: file.0,
        hw_ip: input.ip_type,
        priority: input.priority(),
        secure: input.secure(),
        queue_va: input.queue_va,
        queue_size: input.queue_size,
        rptr_va: input.rptr_va,
        wptr_va: input.wptr_va,
        doorbell_index,
        doorbell_offset: input.doorbell_offset,
        doorbell_bo,
        mqd: mqd_page,
        gang_ctx,
        wptr_bo,
        wptr_mc_addr,
        vas,
        eop_va: mqd.eop_va,
        shadow_va: mqd.shadow_va,
        csa_va: mqd.csa_va,
        owner_pid,
        kfd: None,
    };

    let inserted = with_device(index, |bridge, device| {
        with_user_queues(bridge, device, |hw, s, userq, _, objects| {
            userq.max_pfn = max_pfn;
            if let Some(process) = userq.process_mut(file.0) {
                process.pd_addr = pd_addr;
            }
            userq.insert(hw, s, objects, desc)
        })
    })
    .ok_or(Error::NoDevice)?
    .and_then(|inserted| inserted);

    match inserted {
        Ok((_, queue_id)) => {
            sync_armed(index, file);
            report_runtime(index);
            Ok(queue_id)
        }
        Err(error) => {
            recycle_mes_page(index, MesPageKind::Mqd, mqd_page);
            recycle_mes_page(index, MesPageKind::GangCtx, gang_ctx);
            Err(error)
        }
    }
}

/// amdgpu_seq64_init and amdgpu_seq64_map: the device's seq64 page on first use, and
/// its read-only, uncached mapping in this file's VM at the reserved seq64 VA.
fn ensure_seq64(index: usize, state: &mut MemoryState, file: FileId, facts: DeviceFacts, max_pfn: u64) -> Result<()> {
    let va = (max_pfn << GPU_PAGE_SHIFT) - VA_RESERVED_CSA_SIZE - VA_RESERVED_SEQ64_SIZE;

    let bo = if facts.has_area {
        SEQ64_PAGE.with(index, |bo| bo).ok_or(Error::NoDevice)?
    } else {
        let page = kernel_page(state, file, SEQ64_BYTES)?;
        let area = Seq64Area { vram_offset: page.vram_offset, gpu_addr: page.gpu_addr, va_base: sign_extend(va) };
        let stored = with_device(index, |_, device| {
            if device.userq.fences.area().is_none() {
                device.userq.fences.set_area(area);
                true
            } else {
                false
            }
        });

        if stored != Some(true) {
            state.manager.free_kernel_page(&mut state.bridge, &mut state.fences, page.bo);
            return Err(Error::Again);
        }

        SEQ64_PAGE.set(index, Some(page.bo));
        page.bo
    };

    if !facts.seq64_mapped {
        let flags = VM_PAGE_READABLE | VM_MTYPE_UC;
        state.manager.userq_map_kernel_page(
            &mut state.bridge,
            &mut state.fences,
            file,
            bo,
            va & VA_HOLE_MASK,
            flags,
        )?;
        let _ = with_device(index, |_, device| {
            if let Some(process) = device.userq.process_mut(file.0) {
                process.seq64_mapped = true;
            }
        });
    }

    Ok(())
}

/// The seq64 page's buffer per device. Written only under the memory lock of its index.
struct Seq64Pages {
    pages: [UnsafeCell<Option<BoId>>; MAX_DEVICES],
}

// SAFETY: each cell is touched only with the memory lock of its index held.
unsafe impl Sync for Seq64Pages {}

impl Seq64Pages {
    fn with<R>(&self, index: usize, f: impl FnOnce(BoId) -> R) -> Option<R> {
        // SAFETY: the caller holds the memory lock of index.
        let page = unsafe { *self.pages.get(index)?.get() };
        page.map(f)
    }

    fn set(&self, index: usize, page: Option<BoId>) {
        if let Some(cell) = self.pages.get(index) {
            // SAFETY: the caller holds the memory lock of index.
            unsafe { *cell.get() = page };
        }
    }

    /// Forgets the page at remove; the memory manager frees it with every other buffer.
    fn forget(&self, index: usize) {
        if let Some(cell) = self.pages.get(index) {
            // SAFETY: remove runs after every user of the cell stopped (works cancelled,
            // DRM unplugged), and before memory::detach.
            unsafe { *cell.get() = None };
        }
    }
}

static SEQ64_PAGE: Seq64Pages = Seq64Pages { pages: [const { UnsafeCell::new(None) }; MAX_DEVICES] };

/// The queue slot of a file's queue id, and its last fence.
fn find_queue(index: usize, file: FileId, queue_id: u32) -> Result<(usize, Option<(u16, u64)>)> {
    with_device(index, |_, device| {
        let slot = device.userq.find(file.0, queue_id).ok_or(Error::NoEntry)?;
        let queue = device.userq.queue(slot).ok_or(Error::NoEntry)?;
        Ok((slot, queue.last_fence.map(|seqno| (queue.driver, seqno))))
    })
    .ok_or(Error::NoDevice)?
}

/// Waits, holding no lock, for a user fence to signal; the device is polled between
/// slices so a missed interrupt does not stall it.
pub(crate) fn wait_user_fence(index: usize, driver: u16, seqno: u64, timeout_ms: u64) -> Result<()> {
    let hold = with_device(index, |_, device| {
        device.userq.fences.pending_handle(driver, seqno).map(|handle| FenceHold::get(&mut KernelSync::Client, handle))
    })
    .ok_or(Error::NoDevice)?
    .transpose()?;

    let Some(hold) = hold else {
        return Ok(());
    };

    let mut sync = KernelSync::Client;
    let deadline = match timeout_ms {
        u64::MAX => None,
        ms => Some(sync.now_ns().saturating_add(ms.saturating_mul(NS_PER_MS))),
    };
    let outcome = cs::wait_holds(&mut sync, &[Some(hold)], true, deadline, &mut || poll_user_fences(index))?;

    if outcome.signaled {
        Ok(())
    } else {
        Err(Error::TimedOut)
    }
}

/// Processes every user queue's fences, as the interrupt would.
fn poll_user_fences(index: usize) {
    let _ = with_device(index, |bridge, device| {
        with_user_queues(bridge, device, |hw, _, userq, timeouts, objects| {
            userq.process_all(hw, objects, now_ms(), timeouts);
        })
    });
}

/// USERQ_OP_FREE (amdgpu_userq_destroy): the last fence is waited for, then the queue
/// is unmapped and dropped; a failed unmap means MES is wedged and a reset follows.
pub(crate) fn destroy(index: usize, file: FileId, queue_id: u32) -> Result<()> {
    let (_, last) = find_queue(index, file, queue_id)?;

    if let Some((driver, seqno)) = last {
        let _ = wait_user_fence(index, driver, seqno, LAST_FENCE_WAIT_MS);
    }

    let released = with_memory(index, |_state| {
        let released = with_device(index, |bridge, device| {
            let slot = device.userq.find(file.0, queue_id).ok_or(Error::NoEntry)?;
            with_user_queues(bridge, device, |hw, s, userq, _, objects| userq.destroy(hw, s, objects, slot))?
        })
        .ok_or(Error::NoDevice)??;

        if let Some(mqd) = released.pages[0] {
            recycle_mes_page(index, MesPageKind::Mqd, mqd);
        }
        if let Some(gang) = released.pages[1] {
            recycle_mes_page(index, MesPageKind::GangCtx, gang);
        }
        Ok::<Released, Error>(released)
    })
    .ok_or(Error::NoDevice)??;

    if released.reset_needed {
        crate::recovery::request_userq_reset(index, queue_id, 0);
    }

    report_runtime(index);
    Ok(())
}

/// amdgpu_userq_signal_ioctl.
#[inline(never)]
fn signal_ioctl(index: usize, file: FileId, drm_file: u64, arg: &mut [u8]) -> Result<()> {
    require_enabled(index)?;

    let input = SignalArgs::parse(arg)?;
    let mut sync = KernelSync::Client;
    let syncobjs = input.num_syncobj_handles as usize;
    let mut handles = KernelSlice::<u32>::new(syncobjs.max(1))?;
    let mut points = KernelSlice::<u64>::new(syncobjs.max(1))?;
    read_u32_array(&mut KernelUser, input.syncobj_handles, &mut handles[..syncobjs])?;
    if input.syncobj_points != 0 {
        read_u64_array(&mut KernelUser, input.syncobj_points, &mut points[..syncobjs])?;
    }

    for handle in &handles[..syncobjs] {
        sync.syncobj_exists(drm_file, *handle).map_err(|_| Error::NoEntry)?;
    }

    let reads = input.num_bo_read_handles as usize;
    let writes = input.num_bo_write_handles as usize;
    let mut bo_handles = KernelSlice::<u32>::new((reads + writes).max(1))?;
    read_u32_array(&mut KernelUser, input.bo_read_handles, &mut bo_handles[..reads])?;
    read_u32_array(&mut KernelUser, input.bo_write_handles, &mut bo_handles[reads..reads + writes])?;

    // amdgpu_userq_ensure_ev_fence: an evicted process is restored before it signals;
    // the resume work takes the memory lock, so it is flushed with no lock held.
    let evicted = with_device(index, |_, device| device.userq.process(file.0).is_some_and(|p| p.restore_pending))
        .unwrap_or(false);
    if evicted {
        if let Some(bits) = RESTORE_NOW.get(index) {
            bits.set(file, true);
        }
        arm_resume(index, 0);
        // SAFETY: index is a device slot; no driver lock is held here.
        unsafe { slate_xtx_bridge_userq_resume_flush(index as u32) };
    }

    let hold =
        with_memory(index, |state| signal_locked(index, state, file, &input, &bo_handles[..reads + writes], reads))
            .ok_or(Error::NoDevice)??;

    let fence = match hold {
        Some(hold) => hold,
        None => {
            let stub = sync.fence_stub();
            FenceHold::adopt(&sync, stub)?
        }
    };

    for (handle, point) in handles[..syncobjs].iter().zip(points[..syncobjs].iter()) {
        if input.syncobj_points != 0 && *point != 0 {
            sync.syncobj_add_point(drm_file, *handle, *point, fence.handle())?;
        } else {
            sync.syncobj_replace(drm_file, *handle, fence.handle())?;
        }
    }

    Ok(())
}

#[inline(never)]
fn signal_locked(
    index: usize,
    state: &mut MemoryState,
    file: FileId,
    input: &SignalArgs,
    bo_handles: &[u32],
    reads: usize,
) -> Result<Option<FenceHold>> {
    let mut ids = KernelSlice::<BoId>::new(bo_handles.len().max(1))?;
    for (handle, id) in bo_handles.iter().zip(ids.iter_mut()) {
        *id = state.manager.lookup(&mut state.bridge, file, *handle)?.id;
    }

    let (slot, wptr_va) = with_device(index, |_, device| {
        let slot = device.userq.find(file.0, input.queue_id).ok_or(Error::NoEntry)?;
        let queue = device.userq.queue(slot).ok_or(Error::NoEntry)?;
        Ok::<_, Error>((slot, queue.desc.wptr_va))
    })
    .ok_or(Error::NoDevice)??;

    let wptr = state.manager.userq_read_u64(&mut state.bridge, file, wptr_va)?;

    // SAFETY: reads current->tgid in ioctl process context.
    let tgid = unsafe { crate::slate_xtx_bridge_current_tgid() };
    let non_display = crate::reserve::display_owner(index) != Some(tgid);

    let (created, hold, next) = with_device(index, |bridge, device| {
        if non_display {
            crate::power::note_gfx_activity_locked(index, device);
        }
        with_user_queues(bridge, device, |hw, _, userq, timeouts, objects| {
            let created = userq.signal(hw, objects, slot, wptr, now_ms(), timeouts)?;
            let hold = match created {
                Created::Pending(handle) => Some(FenceHold::get(&mut KernelSync::Client, handle)?),
                Created::Signaled => None,
            };
            let driver = userq.queue(slot).map(|queue| queue.driver).ok_or(Error::NoEntry)?;
            arm_hang_work(index, userq.next_deadline());
            Ok::<_, Error>((created, hold, driver))
        })
    })
    .ok_or(Error::NoDevice)???;

    if let Created::Pending(_) = created {
        let fence = FenceDrivers::fence_ref(next, wptr);
        for (position, id) in ids[..bo_handles.len()].iter().enumerate() {
            let usage = if position < reads { Usage::Read } else { Usage::Write };
            state.manager.userq_attach_fence(&mut state.fences, *id, &fence, usage)?;
        }
    }

    Ok(hold)
}

/// One fence WAIT gathered: a user fence by driver and value, or anything else, which
/// is waited for on the CPU.
#[derive(Debug, Default)]
enum Gathered {
    #[default]
    Empty,
    User(u16, u64),
    Foreign(FenceHold),
    Job(FenceRef),
}

/// amdgpu_userq_wait_ioctl: with num_fences 0 only counts; otherwise fills the
/// va/value pairs of user fences and waits for every other fence.
#[inline(never)]
fn wait_ioctl(index: usize, file: FileId, drm_file: u64, arg: &mut [u8]) -> Result<()> {
    require_enabled(index)?;

    let input = WaitArgs::parse(arg)?;
    let timelines = input.num_syncobj_timeline_handles as usize;
    let booleans = input.num_syncobj_handles as usize;
    let mut timeline_handles = KernelSlice::<u32>::new(timelines.max(1))?;
    let mut timeline_points = KernelSlice::<u64>::new(timelines.max(1))?;
    let mut boolean_handles = KernelSlice::<u32>::new(booleans.max(1))?;
    read_u32_array(&mut KernelUser, input.syncobj_handles, &mut boolean_handles[..booleans])?;
    read_u32_array(&mut KernelUser, input.syncobj_timeline_handles, &mut timeline_handles[..timelines])?;
    read_u64_array(&mut KernelUser, input.syncobj_timeline_points, &mut timeline_points[..timelines])?;

    let reads = input.num_bo_read_handles as usize;
    let writes = input.num_bo_write_handles as usize;
    let mut bo_handles = KernelSlice::<u32>::new((reads + writes).max(1))?;
    read_u32_array(&mut KernelUser, input.bo_read_handles, &mut bo_handles[..reads])?;
    read_u32_array(&mut KernelUser, input.bo_write_handles, &mut bo_handles[reads..reads + writes])?;

    let capacity = input.num_fences as usize;
    let mut gathered = KernelSlice::<Gathered>::new(capacity.max(1))?;
    let mut count = 0usize;
    let mut total = 0usize;
    let mut sync = KernelSync::Client;
    let mut fences = JobFences::unlocked(index);

    // amdgpu_userq_wait_add_fence: past the caller's room, a fence is waited for at once.
    let mut add = |entry: Gathered, count: &mut usize, total: &mut usize| -> Result<()> {
        *total += 1;
        if capacity == 0 {
            return Ok(());
        }
        if *count < capacity {
            gathered[*count] = entry;
            *count += 1;
            return Ok(());
        }
        wait_gathered(index, &entry, &mut fences)
    };

    for (handle, point) in timeline_handles[..timelines].iter().zip(timeline_points[..timelines].iter()) {
        let raw = sync.syncobj_fence(drm_file, *handle, *point, SYNCOBJ_WAIT_FOR_SUBMIT)?;
        let head = FenceHold::adopt(&sync, raw)?;
        let mut leaves = [0u64; UNWRAP_LEAVES];
        // SAFETY: head is a live reference; at most UNWRAP_LEAVES references are written.
        let found = unsafe { slate_xtx_bridge_fence_unwrap(head.handle(), leaves.as_mut_ptr(), UNWRAP_LEAVES as u32) };

        for leaf in leaves.iter().take((found as usize).min(UNWRAP_LEAVES)) {
            add(classify(index, FenceHold::adopt(&sync, *leaf)?), &mut count, &mut total)?;
        }
        if found as usize > UNWRAP_LEAVES {
            add(Gathered::Foreign(head), &mut count, &mut total)?;
        }
    }

    for handle in &boolean_handles[..booleans] {
        let raw = sync.syncobj_fence(drm_file, *handle, 0, SYNCOBJ_WAIT_FOR_SUBMIT)?;
        let fence = FenceHold::adopt(&sync, raw)?;
        add(classify(index, fence), &mut count, &mut total)?;
    }

    // The buffers' fences: every fence of a read buffer, the writers' of a write one.
    let mut bo_fences = KernelSlice::<Option<FenceRef>>::new(((reads + writes) * 4).max(1))?;
    let bo_count = with_memory(index, |state| -> Result<usize> {
        let mut found = 0;
        for (position, handle) in bo_handles[..reads + writes].iter().enumerate() {
            let id = state.manager.lookup(&mut state.bridge, file, *handle)?.id;
            let read = position < reads;
            state.manager.for_each_fence(id, |fence, write| {
                if (read || write) && found < bo_fences.len() {
                    bo_fences[found] = Some(*fence);
                    found += 1;
                }
            })?;
        }
        Ok(found)
    })
    .ok_or(Error::NoDevice)??;

    for fence in bo_fences[..bo_count].iter().flatten() {
        let entry = match FenceDrivers::driver_of(fence) {
            Some(driver) => Gathered::User(driver, fence.seqno()),
            None => Gathered::Job(*fence),
        };
        add(entry, &mut count, &mut total)?;
    }

    if capacity == 0 {
        return WaitArgs::write_num_fences(arg, total.min(u16::MAX as usize) as u16);
    }

    // dma_fence_dedup_array: only the newest value per user-fence driver is returned.
    let mut infos = KernelSlice::<[u8; FENCE_INFO_BYTES]>::new(count.max(1))?;
    let mut returned = 0usize;
    for position in 0..count {
        match &gathered[position] {
            Gathered::User(driver, seqno) => {
                let newer = gathered[..count]
                    .iter()
                    .enumerate()
                    .any(|(other, entry)| matches!(entry, Gathered::User(d, s) if d == driver && (s > seqno || (s == seqno && other < position))));
                if !newer {
                    let va = hold_for_waiter(index, file, input.waitq_id, *driver)?;
                    infos[returned] = fence_info_bytes(va, *seqno);
                    returned += 1;
                }
            }
            other => wait_gathered(index, other, &mut fences)?,
        }
    }

    let mut user = KernelUser;
    for (position, info) in infos[..returned].iter().enumerate() {
        use slate_xtx::memory::bridge::UserBridge;
        user.copy_to_user(input.out_fences + (position * FENCE_INFO_BYTES) as u64, info)?;
    }

    WaitArgs::write_num_fences(arg, returned as u16)
}

/// A fence from a syncobj: one of this device's user fences by its context, or foreign.
fn classify(index: usize, fence: FenceHold) -> Gathered {
    let (mut context, mut seqno) = (0, 0);
    // SAFETY: fence is a live reference; the outputs are local variables.
    unsafe { slate_xtx_bridge_fence_info(fence.handle(), &mut context, &mut seqno) };

    match with_device(index, |_, device| device.userq.fences.by_context(context)).flatten() {
        Some(driver) => Gathered::User(driver, seqno),
        None => Gathered::Foreign(fence),
    }
}

/// Waits on the CPU for a gathered fence that is not returned to userspace.
fn wait_gathered(index: usize, entry: &Gathered, fences: &mut JobFences) -> Result<()> {
    match entry {
        Gathered::Empty => Ok(()),
        Gathered::User(driver, seqno) => wait_user_fence(index, *driver, *seqno, u64::MAX),
        Gathered::Job(fence) => fences.wait(fence, u64::MAX),
        Gathered::Foreign(hold) => {
            let mut sync = KernelSync::Client;
            let holds = [Some(FenceHold::get(&mut sync, hold.handle())?)];
            cs::wait_holds(&mut sync, &holds, true, None, &mut || {}).map(|_| ())
        }
    }
}

/// The waiting queue keeps the driver until its next fence (fence_drv_xa); returns the
/// driver's VA for drm_amdgpu_userq_fence_info.
fn hold_for_waiter(index: usize, file: FileId, waitq_id: u32, driver: u16) -> Result<u64> {
    with_device(index, |_, device| {
        let slot = device.userq.find(file.0, waitq_id).ok_or(Error::InvalidArgument)?;
        device.userq.hold_driver(slot, driver)?;
        device.userq.fences.va(driver).ok_or(Error::NoEntry)
    })
    .ok_or(Error::NoDevice)?
}

// ---- memory and submission hooks

/// The fence operations memory and CS use, for user-fence FenceRefs: whether one has
/// signalled. None for any other FenceRef.
pub fn fence_signaled(index: usize, fence: &FenceRef) -> Option<bool> {
    let driver = FenceDrivers::driver_of(fence)?;

    Some(
        with_device(index, |bridge, device| {
            with_user_queues(bridge, device, |hw, _, userq, _, _| userq.fences.is_signaled(hw, driver, fence.seqno()))
                .unwrap_or(false)
        })
        .unwrap_or(false),
    )
}

/// The eviction fence's suspend worker: the queues' last fences are waited for
/// (bounded), the queues are unmapped, and the resume work brings them back later.
pub fn evict_for_move(index: usize, file: FileId) -> Result<()> {
    evict_for_move_inner(index, file, true, false)
}

#[inline(never)]
fn evict_for_move_inner(index: usize, file: FileId, rearm_restore: bool, from_freeze: bool) -> Result<()> {
    let mut last = [None; EVICT_FENCES];
    let armed = with_device(index, |_, device| {
        let armed = device.userq.process(file.0).is_some_and(|process| process.eviction.is_armed());
        if armed && !from_freeze {
            device.userq.last_fences(file.0, &mut last);
        }
        armed
    })
    .unwrap_or(false);

    if !armed {
        return Ok(());
    }

    // amdgpu_userq_wait_for_signal, outside any signalling section. Skip when
    // userspace is already frozen during pm_suspend to avoid stalling sleep on a
    // frozen process's fence.
    if !from_freeze {
        for (driver, seqno) in last.iter().flatten() {
            let _ = wait_user_fence(index, *driver, *seqno, LAST_FENCE_WAIT_MS);
        }
    }

    let failed = with_device(index, |bridge, device| {
        if device.userq.process(file.0).is_some_and(|p| p.restore_pending && p.eviction.is_armed()) {
            return Err(Error::Busy);
        }
        // Each MES operation borrows one status slot. If none is available,
        // the allocator can retry without disturbing a running queue.
        if !device.submit.mes.sched_ready
            || device.submit.wb.in_use() as usize == slate_xtx::submit::wb::MAX_WB
        {
            return Err(Error::Busy);
        }
        with_user_queues(bridge, device, |hw, s, userq, _, objects| {
            userq.evict_process(hw, s, objects, file.0, now_ms())
        })
    })
    .ok_or(Error::NoDevice)??;

    if failed {
        let failure = with_device(index, |_, device| device.userq.last_evict_failure).flatten();
        crate::log(
            crate::LOG_WARNING,
            format_args!("user queues of file {} would not leave the hardware for an eviction: {:?}", file.0, failure),
        );

        // Never queue async recovery resets after userspace is frozen in pm_suspend.
        if !from_freeze {
            // A KFD queue MES would not take off goes to reset_queues_mes; for DRM queues
            // Preserve ownership until firmware confirms removal.
            match with_device(index, |_, device| device.userq.kfd_hung_doorbell(file.0)).flatten() {
                Some(doorbell) => {
                    crate::recovery::request_kfd_queue_reset(index, doorbell, crate::kfd::file_tgid(index, file))
                }
                None => crate::recovery::request_userq_reset(index, 0, 0),
            }
        }
    }

    sync_armed(index, file);
    if rearm_restore {
        arm_resume(index, RESTORE_DELAY_MS);
    }
    if failed {
        return Err(Error::Busy);
    }
    crate::kfd::note_queues(index, file, true);
    report_runtime(index);
    Ok(())
}

/// GEM_VA unmapping a range a user queue uses: the process's queues come off first
/// (amdgpu_userq_gem_va_unmap_validate waits for the eviction fence); the restore then
/// marks the queue INVALID_VA. Called with the memory lock held.
pub fn before_va_unmap(index: usize, file: FileId, va: u64, size: u64) -> Result<()> {
    let start = va & VA_HOLE_MASK;
    let end = start.saturating_add(size);
    let used = with_device(index, |_, device| {
        device.userq.slots_of(file.0).any(|slot| {
            device
                .userq
                .queue(slot)
                .is_some_and(|queue| queue.desc.vas.each().iter().any(|va| *va != 0 && *va >= start && *va < end))
        })
    })
    .unwrap_or(false);

    if used {
        evict_for_move(index, file)
    } else {
        Ok(())
    }
}

/// amdgpu_userq_vm_validate_and_restore_queue for one evicted process, memory lock held.
/// Returns true if the process's queues were restored, false if skipped or deferred.
fn restore_locked(index: usize, state: &mut MemoryState, file: FileId) -> bool {
    if is_mm_released(index, file) {
        let _ = with_device(index, |_, device| {
            if let Some(process) = device.userq.process_mut(file.0) {
                process.kfd_mm_released = true;
                process.restore_pending = false;
                process.eviction.shutdown();
            }
        });
        return false;
    }
    if is_svm_stale(index, file) || crate::recovery::mes_backoff_active(index) {
        return false;
    }

    let pending = with_device(index, |_, device| {
        !device.recovery.device_lost && !device.contexts.counters.in_reset
            && device.userq.process(file.0).is_some_and(|p| {
                p.restore_pending && !p.kfd_mm_released && p.eviction.is_signaled()
            })
    })
    .unwrap_or(false);
    if !pending {
        return false;
    }

    let pd_addr = match state.manager.userq_validate_vm(&mut state.bridge, &mut state.fences, file) {
        Ok(address) => address,
        Err(_) => return false,
    };

    let manager = &mut state.manager;
    let bridge = &mut state.bridge;
    let fences = &mut state.fences;
    let Ok(mut wptr) = KernelSlice::<(BoId, Option<u64>, bool)>::new(MAX_USER_QUEUES) else {
        return false;
    };
    let mut wptrs = 0;
    let _ = with_device(index, |_, device| {
        for slot in device.userq.slots_of(file.0) {
            if let (Some(queue), true) = (device.userq.queue(slot), wptrs < MAX_USER_QUEUES) {
                wptr[wptrs] = (queue.desc.wptr_bo, None, queue.desc.kfd.is_some());
                wptrs += 1;
            }
        }
    });
    for entry in wptr[..wptrs].iter_mut() {
        entry.1 = if entry.2 {
            manager.kfd_wptr_address(bridge, fences, entry.0).ok()
        } else {
            manager.userq_wptr_address(bridge, fences, entry.0).ok()
        };
    }

    // Hold hmm_rwsem for read across the final stale/mm-release check, user-VMID TLB
    // invalidation, and MES map so no concurrent MMU invalidation can slip past and
    // restored queues never reuse stale UTCL2 entries from before eviction.
    let restored = {
        let _hmm = crate::kfd::HmmReadGuard::lock(index);
        if is_mm_released(index, file) {
            let _ = with_device(index, |_, device| {
                if let Some(process) = device.userq.process_mut(file.0) {
                    process.kfd_mm_released = true;
                    process.restore_pending = false;
                    process.eviction.shutdown();
                }
            });
            false
        } else if is_svm_stale(index, file) {
            false
        } else {
            let outcome = with_device(index, |bridge, device| {
                crate::kfd::flush_user_tlbs_locked(
                    index,
                    bridge,
                    device,
                    crate::kfd::TLB_FLUSH_HEAVYWEIGHT,
                )?;
                with_user_queues(bridge, device, |hw, s, userq, _, _| {
                    let mut mapped = |va: u64| manager.userq_va_mapped(file, va);
                    let mut lookup = |bo: BoId| wptr[..wptrs].iter().find(|entry| entry.0 == bo).and_then(|entry| entry.1);
                    userq.restore_process(hw, s, file.0, pd_addr, &mut mapped, &mut lookup)
                })
                .flatten()
            });
            match outcome {
                Some(Ok(())) => true,
                Some(Err(error)) => {
                    if error == Error::TimedOut {
                        crate::recovery::note_mes_timeout(index);
                    }
                    crate::log(
                        crate::LOG_WARNING,
                        format_args!("userq: restore failed for file {}: {:?}", file.0, error),
                    );
                    false
                }
                None => false,
            }
        }
    };

    if restored {
        sync_armed(index, file);
        report_runtime(index);
    }
    restored
}

// ---- work

/// The hang work of a device (slate_xtx_rust_userq_hang_work).
pub fn hang_work(cookie: u64) {
    if let Some(index) = device_index(cookie).filter(|index| attached(*index)) {
        hang_work_run(index);
    }
}

/// The resume work of a device (slate_xtx_rust_userq_resume_work).
pub fn resume_work(cookie: u64) {
    if let Some(index) = device_index(cookie).filter(|index| attached(*index)) {
        resume_work_run(index);
    }
}

/// amdgpu_userq_hang_detect_work for every queue past its deadline; a failed queue
/// reset requests diagnostics while the queue retains its backing memory.
fn hang_work_run(index: usize) {
    let mut outcomes = [None; MAX_USER_QUEUES];

    let _ = with_device(index, |bridge, device| {
        with_user_queues(bridge, device, |hw, s, userq, timeouts, objects| {
            userq.check_hangs(hw, s, objects, now_ms(), timeouts, &mut outcomes);
            arm_hang_work(index, userq.next_deadline());
        })
    });

    for outcome in outcomes.iter().flatten() {
        match outcome {
            HangOutcome::Reset { owner_pid, .. } => crate::recovery::report_userq_queue_reset(index, *owner_pid),
            HangOutcome::Escalate { queue_id, owner_pid, .. } => {
                crate::recovery::request_userq_reset(index, *queue_id, *owner_pid)
            }
        }
    }
}

/// The evict-and-restore work: requested evictions first (the suspend worker), then
/// amdgpu_userq_restore_worker for every process evicted long enough ago, or at once
/// for one that signals.
fn resume_work_run(index: usize) {
    if SUSPENDING.get(index).is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return;
    }
    if let Some(bits) = EVICT_REQUESTED.get(index) {
        bits.take_all(|file| {
            let _ = evict_for_move(index, file);
        });
    }

    // KFD SVM ranges whose pages changed are mapped again before any queue returns; a
    // file whose remap failed for now keeps its queues off and is tried again.
    if let Some(bits) = SVM_STALE.get(index) {
        let failed = FileBits::new();
        bits.take_all(|file| {
            if is_mm_released(index, file) {
                return;
            }
            if !crate::kfd::svm_revalidate(index, file) {
                failed.set(file, true);
                crate::kfd::note_rescheduled(index, file);
            }
        });
        failed.take_all(|file| bits.set(file, true));
    }

    let mut pending = [(0u32, 0u64); slate_xtx::userq::manager::MAX_USERQ_PROCESSES];
    let mut count = 0;
    let _ = with_device(index, |_, device| {
        for file in device.userq.restore_pending() {
            let evicted = device.userq.process(file).map(|process| process.evicted_ms).unwrap_or(0);
            if count < pending.len() {
                pending[count] = (file, evicted);
                count += 1;
            }
        }
    });

    let now = now_ms();
    let mut next: Option<u64> = None;
    for (file, evicted) in &pending[..count] {
        let fid = FileId(*file);
        if is_mm_released(index, fid) {
            continue;
        }
        let forced = RESTORE_NOW.get(index).is_some_and(|bits| bits.test(fid));
        let svm_pending = SVM_STALE.get(index).is_some_and(|bits| bits.test(fid));
        let due =
            if svm_pending { now.saturating_add(RESTORE_DELAY_MS) } else { evicted.saturating_add(RESTORE_DELAY_MS) };

        if !svm_pending && (forced || now >= due) {
            if let Some(bits) = RESTORE_NOW.get(index) {
                bits.set(fid, false);
            }
            let restored = with_memory(index, |state| restore_locked(index, state, fid)).unwrap_or(false);
            if restored {
                crate::kfd::note_queues(index, fid, false);
            } else if !is_mm_released(index, fid) {
                let retry_due = now.saturating_add(RESTORE_DELAY_MS);
                next = Some(next.map_or(retry_due, |held| held.min(retry_due)));
            }
        } else {
            next = Some(next.map_or(due, |held| held.min(due)));
        }
    }

    if let Some(due) = next {
        arm_resume(index, due.saturating_sub(now));
    }
}

// ---- file close, suspend and recovery

/// amdgpu_userq_mgr_fini when a file closes, before its VM goes: every queue of the file
/// is destroyed and its process record and context page freed.
pub fn file_close(cookie: u64, file: u32) {
    let Some(index) = device_index(cookie) else {
        return;
    };

    for bits in [&ARMED, &EVICT_REQUESTED, &RESTORE_NOW, &SVM_STALE, &MM_RELEASED] {
        if let Some(bits) = bits.get(index) {
            bits.set(FileId(file), false);
        }
    }

    let mut queue_ids = [0u32; MAX_USER_QUEUES];
    let mut count = 0;
    let _ = with_device(index, |_, device| {
        if let Some(process) = device.userq.process_mut(file) {
            process.eviction.shutdown();
        }
        for slot in device.userq.slots_of(file) {
            if let (Some(queue), true) = (device.userq.queue(slot), count < MAX_USER_QUEUES) {
                queue_ids[count] = queue.queue_id;
                count += 1;
            }
        }
    });

    for queue_id in &queue_ids[..count] {
        let _ = destroy(index, FileId(file), *queue_id);
    }

    let _ = with_memory(index, |_state| {
        let released = with_device(index, |bridge, device| {
            if let Some(addr) = device.userq.proc_ctx_addr(file) {
                let _ = with_user_queues(bridge, device, |hw, s, _, _, _| mes11::flush_process_ctx(hw, s, addr));
            }
            device.userq.close_process(file)
        })
        .flatten();
        if let Some(proc_ctx) = released.and_then(|entry| entry.pages[0]) {
            recycle_mes_page(index, MesPageKind::ProcCtx, proc_ctx);
        }
    });
}

/// dev_pm_ops prepare: synchronously unmaps and disarms every running user/KFD queue
/// before VRAM eviction starts, pausing background restore work until pm_resume or
/// pm_complete so VRAM eviction never fails with EBUSY and aborts S3 deep sleep.
#[inline(never)]
pub fn prepare_suspend(index: usize) -> Result<()> {
    prepare_suspend_inner(index, false)
}

/// Frozen-phase variant used from `freeze_pinned()` inside `pm_suspend` after Linux
/// has already frozen userspace: skips blocking fence waits and async reset requests,
/// and keeps `SUSPENDING` set on error so `pm_complete()` unwinds sleep cleanly.
#[inline(never)]
pub fn prepare_suspend_frozen(index: usize) -> Result<()> {
    prepare_suspend_inner(index, true)
}

#[inline(never)]
fn prepare_suspend_inner(index: usize, from_freeze: bool) -> Result<()> {
    if let Some(flag) = SUSPENDING.get(index) {
        flag.store(true, Ordering::Release);
    }
    // SAFETY: index is a live device slot; cancels pending userq works outside driver locks.
    unsafe { slate_xtx_bridge_userq_works_cancel(index as u32) };
    if let Some(bits) = EVICT_REQUESTED.get(index) {
        bits.take_all(|_| {});
    }

    let mut outcome = Ok(());
    if let Some(bits) = ARMED.get(index) {
        bits.for_each(|file| {
            if outcome.is_ok() {
                outcome = evict_for_move_inner(index, file, false, from_freeze);
            }
        });
    }
    if outcome.is_err() && !from_freeze {
        complete_suspend(index);
    }
    outcome
}

/// dev_pm_ops complete (and prepare error unwind): re-enables userq restore work and
/// schedules restoration of any user/KFD processes evicted during prepare_suspend.
pub fn complete_suspend(index: usize) {
    if let Some(flag) = SUSPENDING.get(index) {
        flag.store(false, Ordering::Release);
    }
    let has_pending =
        with_device(index, |_, device| device.userq.restore_pending().next().is_some()).unwrap_or(false);
    if has_pending {
        arm_resume(index, 0);
    }
}

/// amdgpu_userq_suspend, from the power code before the blocks suspend; KFD's SMI
/// readers hear their queues leave (kgd2kfd_suspend).
pub fn suspend(index: usize, s0ix: bool) -> Result<()> {
    crate::kfd::note_suspend(index, true);
    let suspended = with_device(index, |bridge, device| {
        with_user_queues(bridge, device, |hw, s, userq, _, _| userq.suspend(hw, s, s0ix))
    })
    .map(|result| result.and_then(|inner| inner))
    .unwrap_or(Ok(()));
    report_runtime(index);
    suspended
}

/// amdgpu_userq_resume, from the power code after the blocks resumed (kgd2kfd_resume).
pub fn resume(index: usize, s0ix: bool) -> Result<()> {
    let resumed = {
        let _hmm = crate::kfd::HmmReadGuard::lock(index);
        with_device(index, |bridge, device| {
            with_user_queues(bridge, device, |hw, s, userq, _, _| userq.resume(hw, s, s0ix))
        })
        .map(|result| result.and_then(|inner| inner))
        .unwrap_or(Ok(()))
    };
    report_runtime(index);
    crate::kfd::note_suspend(index, false);
    complete_suspend(index);
    resumed
}

/// Runtime PM, GFXOFF and SMU compute profile stay synchronised with mapped user queues.
pub(crate) fn report_runtime(index: usize) {
    let _ = with_device(index, |bridge, device| {
        crate::power::report_user_queues(index, device.userq.any_mapped());
        // Keep the queue snapshot, GFXOFF hold and SMU transition under the same device
        // lock. Like amdgpu, a power profile failure must not invalidate a live queue.
        if let Err(error) = sync_userq_power(bridge, device) {
            crate::log(
                crate::LOG_WARNING,
                format_args!(
                    "userq power sync (mapped={}, kfd={}): {:?}",
                    device.userq.any_mapped(),
                    device.userq.has_kfd_queues(),
                    error
                ),
            );
        }
        // SAFETY: reads the monotonic millisecond clock.
        let now_ms = unsafe { crate::slate_xtx_bridge_monotonic_ms() };
        crate::power::arm_power_work_locked(index, device, now_ms);
    });
}
