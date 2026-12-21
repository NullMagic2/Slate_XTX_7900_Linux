//! Module: slate_xtx_kernel::reserve
//! Purpose: kernel side of the reserve: the per-device emergency pool and its refill,
//! the dmem region, the restore timer, the reserve ioctl, sysfs and DRM master events.
//! Created: 2026-12-09
//! Architecture: freestanding.rs attaches this before the memory manager (charges need
//! the dmem region) and detaches it after; kernel/memory.rs calls kick, restore and
//! refill from with_memory and the memory work, and the KernelMemory bridge methods for
//! charges and bounce pages. The pool sits behind the page pool lock, never the memory
//! lock, and is refilled outside the memory lock.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use slate_xtx::error::{Error, Result};
use slate_xtx::memory::bo::BoId;
use slate_xtx::owners::objects::Timer;
use slate_xtx::owners::{BridgeObject, OwnerKind};
use slate_xtx::reserve::ledger::{DEFAULT_RESERVED_VRAM_MB, MIB, MIN_RESERVED_VRAM_MB};
use slate_xtx::reserve::pool::{
    reserve_pages, EmergencyPool, ReserveGrant, ReserveUse, DEFAULT_RESERVE_MB, FENCE_RESERVE_OBJECTS,
};
use slate_xtx::reserve::pressure::RESTORE_PERIOD_NS;
use slate_xtx::reserve::telemetry::{write_attribute, write_clients, Attribute, Snapshot};
use slate_xtx::uapi::file::FileId;
use slate_xtx::uapi::reserve::RESERVE_IOCTL;

use crate::memory::{with_memory, KernelSlice, MemoryState};
use crate::objects::KernelObjects;
use crate::{
    log, slate_xtx_bridge_current_tgid, slate_xtx_bridge_dmem_charge, slate_xtx_bridge_dmem_protected,
    slate_xtx_bridge_dmem_register, slate_xtx_bridge_dmem_uncharge, slate_xtx_bridge_dmem_unregister,
    slate_xtx_bridge_fence_reserve_available, slate_xtx_bridge_fence_reserve_create,
    slate_xtx_bridge_fence_reserve_destroy, slate_xtx_bridge_memory_work_queue, slate_xtx_bridge_pages_create,
    slate_xtx_bridge_pages_drain, slate_xtx_bridge_pages_fill, slate_xtx_bridge_pages_free,
    slate_xtx_bridge_pages_release_raw, slate_xtx_bridge_param_reserve_sysram_mb,
    slate_xtx_bridge_param_reserved_vram_mb, slate_xtx_bridge_pool_lock, slate_xtx_bridge_pool_unlock,
    slate_xtx_bridge_reserve_privileges, LOG_INFO, LOG_WARNING, MAX_DEVICES,
};

/// Pages moved between the pool and a page array per step, bounded for the stack.
const STEP_PAGES: usize = 64;

/// Cached pages, as every emergency page is (a write-combined page would need its
/// caching changed, which is the allocation the pool exists to avoid).
const CACHED: u32 = 1;

/// One device's reserve state. pool is touched only under the page pool lock of the
/// same index; region only by attach and detach, which probe and remove serialise;
/// timer by those and by kick, which runs under the memory lock while the memory
/// manager is attached (attach creates the timer first, detach drops it last).
struct ReserveSlot {
    pool: UnsafeCell<Option<EmergencyPool<KernelSlice<u64>>>>,
    region: UnsafeCell<Option<BridgeObject>>,
    timer: UnsafeCell<Option<Timer>>,
    /// The raw region for charges; zero when absent.
    region_handle: AtomicU64,
    timer_armed: AtomicBool,
    /// Mirrors the manager's owner_restore_pending, so ioctls check it without the lock.
    owner_pending: AtomicBool,
    pdev: AtomicU64,
}

// SAFETY: see the field comments; every other access is through the atomics.
unsafe impl Sync for ReserveSlot {}

static RESERVES: [ReserveSlot; MAX_DEVICES] = [const {
    ReserveSlot {
        pool: UnsafeCell::new(None),
        region: UnsafeCell::new(None),
        timer: UnsafeCell::new(None),
        region_handle: AtomicU64::new(0),
        owner_pending: AtomicBool::new(false),
        timer_armed: AtomicBool::new(false),
        pdev: AtomicU64::new(0),
    }
}; MAX_DEVICES];

use crate::{slot_index as index_of, status};

/// Runs f on a device's emergency pool under the page pool lock.
fn with_pool<R>(index: usize, f: impl FnOnce(&mut EmergencyPool<KernelSlice<u64>>) -> R) -> Option<R> {
    let slot = RESERVES.get(index)?;

    // SAFETY: index is a valid lock index; callers run in process context.
    if unsafe { slate_xtx_bridge_pool_lock(index as u32) } < 0 {
        return None;
    }

    // SAFETY: the pool lock of this index is held.
    let result = unsafe { (*slot.pool.get()).as_mut().map(f) };

    // SAFETY: releases the lock taken above.
    unsafe { slate_xtx_bridge_pool_unlock(index as u32) };

    result
}

/// Frees the reserve's own owner kinds; the rest go to the crate's release function.
fn release(kind: OwnerKind, handle: u64) {
    // SAFETY: handle came from the matching bridge call and its owner releases it once.
    unsafe {
        match kind {
            OwnerKind::DmemRegion => slate_xtx_bridge_dmem_unregister(handle),
            OwnerKind::DmemCharge => slate_xtx_bridge_dmem_uncharge(handle),
            _ => crate::release(kind, handle),
        }
    }
}

/// The release function of DmemCharge owners, for KernelMemory.
pub fn release_charge(handle: u64) {
    release(OwnerKind::DmemCharge, handle);
}

/// The reserved VRAM minimum from the parameter, clamped to at least 512 MiB.
pub fn reserved_vram_param() -> u64 {
    // SAFETY: reads a module parameter.
    let megabytes = unsafe { slate_xtx_bridge_param_reserved_vram_mb() } as u64;

    if megabytes < MIN_RESERVED_VRAM_MB {
        log(
            LOG_WARNING,
            format_args!(
                "reserved_vram_mb={} is below {}; using {}",
                megabytes, MIN_RESERVED_VRAM_MB, MIN_RESERVED_VRAM_MB
            ),
        );
    }

    megabytes.max(MIN_RESERVED_VRAM_MB) * MIB
}

/// The reserved minimum a card too small for the parameter falls back to.
pub fn default_reserved_vram() -> u64 {
    DEFAULT_RESERVED_VRAM_MB * MIB
}

/// Timer callback: hand the restore run to the memory work (no lock in timer context).
fn restore_timer(cookie: u64) -> bool {
    if let Some(index) = index_of(cookie) {
        RESERVES[index].timer_armed.store(false, Ordering::Release);

        // SAFETY: queue_work is safe from timer context; detach destroys this timer,
        // waiting for it, before the slot can be reused.
        unsafe { slate_xtx_bridge_memory_work_queue(index as u32) };
    }

    true
}

/// Sets up the reserve of a probed device: fills the emergency pool, registers the
/// dmem region and creates the restore timer. Only the pool is required.
#[inline(never)]
pub fn attach(index: usize, cookie: u64, pdev: u64, vram_bytes: u64) -> Result<()> {
    let slot = RESERVES.get(index).ok_or(Error::InvalidArgument)?;
    // SAFETY: reads a module parameter.
    let megabytes = unsafe { slate_xtx_bridge_param_reserve_sysram_mb() } as u64;
    let target = reserve_pages(if megabytes == 0 { DEFAULT_RESERVE_MB } else { megabytes });
    let pool =
        EmergencyPool::new(KernelSlice::new(EmergencyPool::<KernelSlice<u64>>::storage_entries(target))?, target)?;

    slot.pdev.store(pdev, Ordering::Relaxed);

    // SAFETY: attach and detach are serialised for this device; the lock orders this
    // store against a shrinker or refill of a previous attach.
    unsafe {
        slate_xtx_bridge_pool_lock(index as u32);
        *slot.pool.get() = Some(pool);
        slate_xtx_bridge_pool_unlock(index as u32);
    }

    let filled = refill(index);
    log(LOG_INFO, format_args!("emergency pool: {} of {} KiB", filled * 4, target * 4));

    let mut handle = 0;
    // SAFETY: pdev is the bound device; the output is a local.
    match status(unsafe { slate_xtx_bridge_dmem_register(pdev, vram_bytes, &mut handle) }) {
        Ok(()) => {
            let region = BridgeObject::adopt_checked(OwnerKind::DmemRegion, handle, release)?;
            slot.region_handle.store(handle, Ordering::Release);
            // SAFETY: attach and detach are serialised for this device.
            unsafe { *slot.region.get() = Some(region) };
        }
        Err(_) => log(LOG_INFO, format_args!("no dmem cgroup controller; the driver's ledger protects alone")),
    }

    let mut objects = KernelObjects { pdev, release };
    let timer = Timer::create(&mut objects, restore_timer, cookie)?;
    // SAFETY: attach and detach are serialised, and the memory manager (kick) is not
    // attached yet.
    unsafe { *slot.timer.get() = Some(timer) };

    Ok(())
}

/// Frees the reserve after the memory manager has gone: the restore timer (nothing
/// can kick it any more), the dmem region (no charges remain) and every pooled page.
/// Safe when never attached.
pub fn detach(index: usize) {
    let slot = match RESERVES.get(index) {
        Some(slot) => slot,
        None => return,
    };

    // SAFETY: attach and detach are serialised and the memory manager is detached;
    // dropping the owner cancels the timer and waits for a running callback.
    unsafe { *slot.timer.get() = None };
    slot.timer_armed.store(false, Ordering::Release);
    slot.region_handle.store(0, Ordering::Release);
    forget_display_user(index);

    // SAFETY: attach and detach are serialised for this device.
    unsafe { *slot.region.get() = None };

    let mut pages = [0u64; STEP_PAGES];

    loop {
        let taken = with_pool(index, |pool| pool.drain(&mut pages)).unwrap_or(0);

        if taken == 0 {
            break;
        }

        // SAFETY: the pages left the pool and are freed once.
        unsafe { slate_xtx_bridge_pages_release_raw(pages.as_ptr(), taken as u64, CACHED) };
    }

    // SAFETY: the pool lock is held while the pool is dropped.
    unsafe {
        slate_xtx_bridge_pool_lock(index as u32);
        *slot.pool.get() = None;
        slate_xtx_bridge_pool_unlock(index as u32);
    }
}

/// Allocates up to count fresh pages through a temporary page array; returns them in
/// out and how many it got. Runs without the memory lock and without the pool lock.
fn fresh_pages(pdev: u64, cookie: u64, out: &mut [u64]) -> usize {
    let mut handle = 0;
    // SAFETY: pdev is the bound device; the output is a local.
    if status(unsafe { slate_xtx_bridge_pages_create(pdev, cookie, out.len() as u64, CACHED, &mut handle) }).is_err() {
        return 0;
    }

    let zeros = [0u64; STEP_PAGES];
    // SAFETY: handle is the array just created; zero entries ask for new pages.
    let filled = unsafe { slate_xtx_bridge_pages_fill(handle, zeros.as_ptr(), out.len() as u64) };

    // SAFETY: drains what the array holds (nothing after a failed fill) and frees it.
    let taken = if filled < 0 {
        0
    } else {
        unsafe { slate_xtx_bridge_pages_drain(handle, out.as_mut_ptr(), out.len() as u64) as usize }
    };
    unsafe { slate_xtx_bridge_pages_free(handle) };

    taken
}

/// Brings the pool back to its target with fresh pages; returns the pages it holds
/// after. A failed allocation is counted and logged, and the next memory work retries.
pub fn refill(index: usize) -> u64 {
    let slot = match RESERVES.get(index) {
        Some(slot) => slot,
        None => return 0,
    };
    let pdev = slot.pdev.load(Ordering::Relaxed);
    let mut pages = [0u64; STEP_PAGES];

    loop {
        let wanted = with_pool(index, |pool| pool.deficit()).unwrap_or(0).min(STEP_PAGES as u64) as usize;

        if wanted == 0 {
            break;
        }

        let got = fresh_pages(pdev, index as u64 + 1, &mut pages[..wanted]);

        if got == 0 {
            let _ = with_pool(index, |pool| pool.note_refill_failure());
            log(LOG_WARNING, format_args!("emergency pool refill failed; {} pages missing", wanted));
            break;
        }

        let kept = with_pool(index, |pool| pool.refill(&pages[..got])).unwrap_or(0);

        // SAFETY: pages the pool did not keep are ours alone and freed once.
        unsafe { slate_xtx_bridge_pages_release_raw(pages[kept..got].as_ptr(), (got - kept) as u64, CACHED) };
    }

    with_pool(index, |pool| pool.available()).unwrap_or(0)
}

/// Builds a cached page array of count pages from a use budget of the pool (the
/// KernelMemory bridge's pages_alloc_reserve). The pages stay with the buffer; the
/// memory work refills the pool afterwards.
pub fn alloc_pages(index: usize, count: u64, use_: ReserveUse) -> Result<u64> {
    let mut array = lend_array(index, use_, count)?;
    let grant = array.grant.take().ok_or(Error::NoDevice)?;
    give_back(index, grant, &[])?;
    // Transfer the entire mapped array to SystemPages. Its owner releases it normally.
    Ok(core::mem::take(&mut array.handle))
}

/// Lends out.len() pages of a use budget for code that must not use the general
/// allocator (recovery, IB tests, coredumps); give_back ends the grant.
pub fn lend(index: usize, use_: ReserveUse, out: &mut [u64]) -> Result<ReserveGrant> {
    with_pool(index, |pool| pool.take(use_, out)).unwrap_or(Err(Error::NoDevice))
}

/// Ends a grant from lend; pages not returned are replaced by the next refill.
pub fn give_back(index: usize, grant: ReserveGrant, returned: &[u64]) -> Result<()> {
    let result = with_pool(index, |pool| pool.give(grant, returned)).unwrap_or(Err(Error::NoDevice));

    // SAFETY: queue_work from process context; the work refills the pool.
    unsafe { slate_xtx_bridge_memory_work_queue(index as u32) };

    result
}

/// Charges VRAM to the current task's dmem cgroup; None without a region.
pub fn dmem_charge(cookie: u64, bytes: u64) -> Result<Option<u64>> {
    let region = match index_of(cookie) {
        Some(index) => RESERVES[index].region_handle.load(Ordering::Acquire),
        None => 0,
    };

    if region == 0 {
        return Ok(None);
    }

    let mut handle = 0;
    // SAFETY: region stays registered until detach, after the memory manager is gone.
    status(unsafe { slate_xtx_bridge_dmem_charge(region, bytes, &mut handle) })?;

    Ok((handle != 0).then_some(handle))
}

pub fn dmem_protected(handle: u64) -> bool {
    // SAFETY: handle is a live charge owned by a buffer record.
    unsafe { slate_xtx_bridge_dmem_protected(handle) != 0 }
}

/// Arms the restore timer while buffers wait; called with the memory lock held.
pub fn kick(index: usize, state: &MemoryState) {
    let slot = &RESERVES[index];

    slot.owner_pending.store(state.manager.owner_restore_pending(), Ordering::Release);

    if (!state.manager.restore_wanted() && !state.manager.has_reap_pending())
        || slot.timer_armed.swap(true, Ordering::AcqRel)
    {
        return;
    }

    let mut objects = KernelObjects { pdev: 0, release };

    // SAFETY: the memory lock is held with the manager attached, so detach cannot be
    // dropping the timer (see ReserveSlot).
    match unsafe { (*slot.timer.get()).as_ref() } {
        Some(timer) => timer.arm(&mut objects, RESTORE_PERIOD_NS),
        None => slot.timer_armed.store(false, Ordering::Release),
    }
}

/// One restore run from the memory work, under the memory lock.
pub fn restore(state: &mut MemoryState) {
    let _ = state.manager.restore_tick(&mut state.bridge, &mut state.fences);
}

/// After an ioctl: moves the caller's dmem-charged buffers back to VRAM in its own
/// context, so the charge lands on its cgroup (RS03). Cheap unless some wait; out of
/// line so the ioctl entry's frame stays small.
#[inline(never)]
pub fn restore_for_caller(cookie: u64) {
    let index = match index_of(cookie) {
        Some(index) if RESERVES[index].owner_pending.load(Ordering::Acquire) => index,
        _ => return,
    };
    // SAFETY: reads the current task's thread-group id.
    let tgid = unsafe { slate_xtx_bridge_current_tgid() };

    let _ = with_memory(index, |state| {
        if let Some(client) = state.manager.client_of_process(tgid) {
            let _ = state.manager.restore_for_client(&mut state.bridge, &mut state.fences, client);
        }
    });
}

/// Creates the module-wide reserved fences (RS01); fences still come from the slab
/// without them, so a failure only logs.
pub fn module_init() {
    // SAFETY: a module-load call before any fence exists.
    if status(unsafe { slate_xtx_bridge_fence_reserve_create(FENCE_RESERVE_OBJECTS) }).is_err() {
        log(LOG_WARNING, format_args!("no reserved fences; job fences use the general allocator"));
    }
}

/// Frees the reserved fences at module unload, after every device is gone.
pub fn module_exit() {
    // SAFETY: a module-unload call; the bridge waits for fences being freed.
    unsafe { slate_xtx_bridge_fence_reserve_destroy() };
}

/// Pages lent from a use budget as one DMA-mapped page array, for recovery jobs and
/// coredumps (M07). Dropping it returns the pages to the pool, not to the kernel.
pub struct ReservedArray {
    index: usize,
    handle: u64,
    count: u64,
    grant: Option<ReserveGrant>,
}

impl ReservedArray {
    /// The page array handle (pages_copy_to, pages_bus, GART binding).
    pub fn handle(&self) -> u64 {
        self.handle
    }

    pub fn count(&self) -> u64 {
        self.count
    }
}

impl Drop for ReservedArray {
    fn drop(&mut self) {
        if self.handle == 0 {
            return;
        }
        let mut pages = [0u64; STEP_PAGES];

        loop {
            // SAFETY: handle is this owner's live array; at most STEP_PAGES are written.
            let taken = unsafe { slate_xtx_bridge_pages_drain(self.handle, pages.as_mut_ptr(), STEP_PAGES as u64) };

            if taken == 0 {
                break;
            }

            let returned = match self.grant.as_mut() {
                Some(grant) => with_pool(self.index, |pool| pool.return_pages(grant, &pages[..taken as usize])),
                None => None,
            };

            if !matches!(returned, Some(Ok(()))) {
                // SAFETY: the pool did not take these pages back, so they are freed once.
                unsafe { slate_xtx_bridge_pages_release_raw(pages.as_ptr(), taken, CACHED) };
            }
        }

        if let Some(grant) = self.grant.take() {
            if grant.count() != 0 {
                // Mapping failed after a partial fill. Replace only the pages the bridge freed.
                let _ = give_back(self.index, grant, &[]);
            }
        }

        // SAFETY: the array is empty now; this frees it.
        unsafe { slate_xtx_bridge_pages_free(self.handle) };
    }
}

/// Lends count pages of a use budget as a page array; OutOfMemory, with nothing kept,
/// when the budget or the pool cannot cover it. Never calls the general page allocator.
pub fn lend_array(index: usize, use_: ReserveUse, count: u64) -> Result<ReservedArray> {
    let slot = RESERVES.get(index).ok_or(Error::NoDevice)?;
    with_pool(index, |pool| pool.check_request(use_, count)).ok_or(Error::NoDevice)??;
    let pdev = slot.pdev.load(Ordering::Relaxed);
    let mut handle = 0;

    // SAFETY: pdev is the bound device; the output is a local.
    status(unsafe { slate_xtx_bridge_pages_create(pdev, index as u64 + 1, count, CACHED, &mut handle) })?;

    let mut array = ReservedArray { index, handle, count, grant: None };
    let mut pages = [0u64; STEP_PAGES];
    let mut filled = 0;

    while filled < count {
        let step = (count - filled).min(STEP_PAGES as u64) as usize;
        let taken = with_pool(index, |pool| match array.grant.as_mut() {
            Some(grant) => pool.take_more(grant, &mut pages[..step]),
            None => pool.take(use_, &mut pages[..step]).map(|grant| array.grant = Some(grant)),
        });

        if !matches!(taken, Some(Ok(()))) {
            return Err(Error::OutOfMemory);
        }

        // SAFETY: the array takes the pages it is handed, on success and on failure;
        // dropping array then returns whatever it holds to the pool.
        status(unsafe { slate_xtx_bridge_pages_fill(handle, pages.as_ptr(), step as u64) })?;
        filled += step as u64;
    }

    Ok(array)
}

/// Snapshot GEM tiling and secondary DCC offset for legacy KMS clients before framebuffer registration.
pub fn scanout_tiling(cookie: u64, raw: u64, tiling: &mut u64, secondary_dcc_offset: &mut u64) -> i32 {
    let (Some(index), Some(id)) = (index_of(cookie), BoId::from_raw(raw)) else {
        return Error::NoDevice.to_errno();
    };
    match with_memory(index, |state| state.manager.metadata(id)) {
        Some(Ok((flags, meta))) => {
            *tiling = flags;
            *secondary_dcc_offset = if meta.size_bytes >= 40 && meta.data[0] == 1 {
                (u64::from(meta.data[9]) << 16) | ((u64::from(meta.data[8]) >> 16) & 0xff00)
            } else {
                0
            };
            0
        }
        Some(Err(error)) => error.to_errno(),
        None => Error::NoDevice.to_errno(),
    }
}

/// Pins a buffer for scanout in the kernel floor's window (display, M10); writes its
/// VRAM byte offset.
pub fn pin_scanout(cookie: u64, raw: u64, offset: &mut u64) -> i32 {
    let (index, id) = match (index_of(cookie), BoId::from_raw(raw)) {
        (Some(index), Some(id)) => (index, id),
        _ => return Error::NoDevice.to_errno(),
    };

    match crate::memory::with_memory_placing(index, |state| {
        state.manager.pin_scanout(&mut state.bridge, &mut state.fences, id)
    }) {
        Some(Ok(at)) => {
            *offset = at;
            0
        }
        Some(Err(error)) => error.to_errno(),
        None => Error::NoDevice.to_errno(),
    }
}

pub fn unpin_scanout(cookie: u64, raw: u64) {
    if let (Some(index), Some(id)) = (index_of(cookie), BoId::from_raw(raw)) {
        let _ = with_memory(index, |state| state.manager.unpin_scanout(id));
    }
}

/// Ties a new file to its process's client; the opener's context gives the tgid.
pub fn open_client(state: &mut MemoryState, file: FileId) -> Result<()> {
    // SAFETY: reads the current task's thread-group id.
    let tgid = unsafe { slate_xtx_bridge_current_tgid() };

    state.manager.attach_client(file, tgid).map(|_| ())
}

/// The reserve ioctl; None for any other number.
#[inline(never)]
pub fn ioctl(cookie: u64, file: u32, drm_file: u64, number: u32, argument: &mut [u8]) -> Option<i32> {
    if number != RESERVE_IOCTL {
        return None;
    }

    // SAFETY: drm_file is the calling file, live for the ioctl.
    let privileges = unsafe { slate_xtx_bridge_reserve_privileges(drm_file) };
    let op = if argument.len() >= 4 {
        u32::from_le_bytes([argument[0], argument[1], argument[2], argument[3]])
    } else {
        u32::MAX
    };
    let value = if argument.len() >= 16 {
        u64::from_le_bytes([
            argument[8], argument[9], argument[10], argument[11],
            argument[12], argument[13], argument[14], argument[15],
        ])
    } else {
        0
    };
    let index = index_of(cookie);
    let mut result = index
        .and_then(|idx| {
            with_memory(idx, |state| {
                slate_xtx::uapi::reserve::handle(&mut state.manager, FileId(file), privileges, argument)
            })
        })
        .unwrap_or(Err(Error::NoDevice));

    if result.is_ok() && op == slate_xtx::uapi::reserve::op::SET_APP_POWER {
        if let Some(idx) = index {
            result = crate::power::set_app_power(idx, file, value as u8);
        }
    }

    Some(match result {
        Ok(()) => 0,
        Err(error) => error.to_errno(),
    })
}

/// The process last registered by display_user, so a commit takes the memory lock only
/// when the display changes hands; 0 for none.
static DISPLAY_USER: [AtomicU64; MAX_DEVICES] = [const { AtomicU64::new(0) }; MAX_DEVICES];

/// Recovery holds the device lock and cannot acquire the memory mutex.
pub fn display_owner(index: usize) -> Option<u64> {
    let pid = DISPLAY_USER[index].load(Ordering::Relaxed);
    (pid != 0).then_some(pid)
}

/// Clear on last display-owner close, master transition or device detach.
/// While attached, serialize all writes with the existing memory lock.
pub fn forget_display_user(index: usize) {
    DISPLAY_USER[index].store(0, Ordering::Relaxed);
}

/// A file took or dropped DRM master.
pub fn master_changed(cookie: u64, file: u32, on: bool) {
    if let Some(index) = index_of(cookie) {
        let _ = with_memory(index, |state| {
            forget_display_user(index);
            state.manager.set_master(FileId(file), on)
        });
    }
}

/// The calling process changed the display state, which only a DRM master file allows:
/// it is the display server, so its own client is a desktop client too.
pub fn display_user(cookie: u64) {
    // SAFETY: reads the current task's thread-group id.
    let tgid = unsafe { slate_xtx_bridge_current_tgid() };

    if let Some(index) = index_of(cookie).filter(|index| DISPLAY_USER[*index].load(Ordering::Relaxed) != tgid) {
        let _ = with_memory(index, |state| {
            if state.manager.register_desktop_process(tgid) {
                DISPLAY_USER[index].store(tgid, Ordering::Relaxed);
            }
        });
    }
}

/// Formats one sysfs attribute; returns its length or a negative errno.
pub fn show(cookie: u64, attribute: u32, bytes: &mut [u8]) -> i64 {
    let (index, attribute) = match (index_of(cookie), Attribute::from_index(attribute)) {
        (Some(index), Some(attribute)) => (index, attribute),
        _ => return Error::NoDevice.to_errno() as i64,
    };
    let pool = with_pool(index, |pool| pool.stats()).unwrap_or_default();

    let length = with_memory(index, |state| {
        let manager = &state.manager;
        let snapshot = Snapshot {
            pool,
            desktop: crate::memory_pool::stats(index),
            totals: manager.reserve_totals(None).0,
            shared_gui_pages: manager.gtt().shared_gui_pages(),
            desktop_gtt_pages: manager.gtt().desktop_used_pages(),
            floor: *manager.floor(),
            moves: manager.throttle().stats,
            memory: manager.memory_info(),
            under_pressure: manager.throttle().under_pressure(),
            launch_vram_bytes: manager.launch_vram_bytes(),
            fences_reserved: FENCE_RESERVE_OBJECTS,
            // SAFETY: a plain read of the pool's free count.
            fences_available: unsafe { slate_xtx_bridge_fence_reserve_available() },
        };

        crate::objects::format_report(bytes, |out| match attribute {
            Attribute::ReserveClients => write_clients(out, manager.ledger(), |client| manager.outside_vram_pages(client)),
            _ => write_attribute(out, attribute, &snapshot),
        })
    });

    match length {
        Some(length) => length as i64,
        None => crate::objects::format_report(bytes, |out| writeln!(out, "no memory manager")) as i64,
    }
}

/// Each MiB write selects its own memory domain and replaces the previous budget.
pub fn store(cookie: u64, attribute: u32, value: u64) -> i32 {
    let index = match index_of(cookie) {
        Some(index) => index,
        None => return Error::NoDevice.to_errno(),
    };

    let shared = match Attribute::from_index(attribute) {
        Some(Attribute::ReservedVramMb) => false,
        Some(Attribute::SharedGuiMb) => true,
        _ => return Error::PermissionDenied.to_errno(),
    };

    let bytes = match value.checked_mul(MIB) {
        Some(bytes) => bytes,
        None => return Error::InvalidArgument.to_errno(),
    };

    match with_memory(index, |state| {
        if shared { state.manager.set_shared_gui(bytes) } else { state.manager.set_reserved_vram(bytes) }
    }) {
        Some(Ok(())) => {
            log(LOG_INFO, format_args!("GUI reserve {} MiB in {}", value, if shared { "GTT" } else { "VRAM" }));
            0
        }
        Some(Err(error)) => error.to_errno(),
        None => Error::NoDevice.to_errno(),
    }
}

/// Takes RECOVERY_BUDGET_PAGES from the RS01 recovery sub-budget (RC17).
pub fn take_recovery_grant(index: usize) -> Result<slate_xtx::recovery::budget::RecoveryGrant> {
    use slate_xtx::recovery::budget::{RecoveryGrant, RECOVERY_BUDGET_PAGES};

    with_pool(index, |pool| RecoveryGrant::take(pool, RECOVERY_BUDGET_PAGES)).ok_or(Error::OutOfMemory)?
}

/// Returns borrowed recovery pages to the RS01 pool (RC17).
pub fn give_recovery_grant(index: usize, grant: slate_xtx::recovery::budget::RecoveryGrant) {
    let _ = with_pool(index, |pool| grant.release(pool));
}

/// Takes COREDUMP_BUDGET_PAGES from the RS01 coredump sub-budget (RC02, RC17).
pub fn take_coredump_grant(index: usize) -> Result<slate_xtx::recovery::budget::CoredumpGrant> {
    use slate_xtx::recovery::budget::{CoredumpGrant, COREDUMP_BUDGET_PAGES};

    with_pool(index, |pool| CoredumpGrant::take(pool, COREDUMP_BUDGET_PAGES)).ok_or(Error::OutOfMemory)?
}

/// Returns unused coredump pages to the RS01 pool.
pub fn give_coredump_grant(index: usize, grant: slate_xtx::recovery::budget::CoredumpGrant) {
    let _ = with_pool(index, |pool| grant.release(pool));
}

/// Marks coredump pages as consumed by devcoredump and triggers background refill.
pub fn consume_coredump_grant(index: usize, grant: slate_xtx::recovery::budget::CoredumpGrant, used: usize) {
    let _ = with_pool(index, |pool| grant.consume(pool, used));
    // SAFETY: index is a bound slot; refill runs on the memory work outside locks.
    unsafe { slate_xtx_bridge_memory_work_queue(index as u32) };
}
