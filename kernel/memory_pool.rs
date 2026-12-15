//! Module: slate_xtx_kernel::memory_pool
//! Purpose: kernel side of the system page pool: per-device PagePool behind its own
//! lock, page arrays filled from it, freed pages returned to it, and the shrinker.
//! Created: 2026-12-09
//! Architecture: kernel/memory.rs calls alloc_pages and release_pages for the
//! SystemPages owner and attach and detach with the device. The pool lock is never the
//! memory lock and nothing allocates while holding it, so reclaim (the shrinker) can
//! always take it, even from inside a buffer creation that holds the memory lock.

use core::cell::UnsafeCell;

use slate_xtx::error::{Error, Result};
use slate_xtx::memory::pool::{pool_cap_pages, Caching, PagePool, SHRINK_BATCH};
use slate_xtx::owners::{BridgeObject, OwnerKind};

use crate::memory::KernelSlice;
use crate::{
    slate_xtx_bridge_pages_create, slate_xtx_bridge_pages_drain, slate_xtx_bridge_pages_facts,
    slate_xtx_bridge_pages_fill, slate_xtx_bridge_pages_free, slate_xtx_bridge_pages_release_raw,
    slate_xtx_bridge_pool_lock, slate_xtx_bridge_pool_shrinker_register, slate_xtx_bridge_pool_shrinker_unregister,
    slate_xtx_bridge_pool_unlock, slate_xtx_bridge_total_ram_bytes, MAX_DEVICES,
};

/// Pages moved between the pool and a page array per step, bounded for the stack.
const STEP_PAGES: usize = 64;

/// One device's pool; the cells are touched only under that device's pool lock, except
/// the shrinker owner, which attach and detach (serialised per device) own.
struct PoolSlot {
    pool: UnsafeCell<Option<PagePool<KernelSlice<u64>>>>,
    shrinker: UnsafeCell<Option<BridgeObject>>,
}

// SAFETY: pool is used only under the C pool lock of the same index; shrinker only by
// attach and detach, which probe and remove serialise for one device.
unsafe impl Sync for PoolSlot {}

static POOLS: [PoolSlot; MAX_DEVICES] =
    [const { PoolSlot { pool: UnsafeCell::new(None), shrinker: UnsafeCell::new(None) } }; MAX_DEVICES];

use crate::{slot_index as index_of, status};

fn caching_of(cached: bool) -> Caching {
    if cached {
        Caching::Cached
    } else {
        Caching::WriteCombined
    }
}

/// Runs f on a device's pool under its lock; None when the device has no pool.
fn with_pool<R>(index: usize, f: impl FnOnce(&mut PagePool<KernelSlice<u64>>) -> R) -> Option<R> {
    let slot = POOLS.get(index)?;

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

/// Creates the pool of a device and registers its shrinker.
pub fn attach(index: usize, cookie: u64, pdev: u64, per_type: u64) -> Result<()> {
    let slot = POOLS.get(index).ok_or(Error::InvalidArgument)?;
    // SAFETY: a plain read of the system RAM size.
    let cap = pool_cap_pages(unsafe { slate_xtx_bridge_total_ram_bytes() });
    let mut pool = PagePool::new(KernelSlice::new(PagePool::<KernelSlice<u64>>::storage_entries(cap))?, cap)?;

    pool.set_desktop_floor(per_type);

    // SAFETY: the pool lock serialises against a shrinker of a previous attach.
    unsafe {
        slate_xtx_bridge_pool_lock(index as u32);
        *slot.pool.get() = Some(pool);
        slate_xtx_bridge_pool_unlock(index as u32);
    }

    let mut handle = 0;
    // A normal allocation followed by release warms each stack with the correct PAT
    // attributes. Partial fills remain useful even when probe runs under RAM pressure.
    for cached in [true, false] {
        if per_type != 0 {
            match alloc_pages(index, pdev, cookie, per_type, cached, false, false) {
                Ok(array) => release_pages(array),
                Err(error) => crate::log(crate::LOG_WARNING, format_args!("desktop pool prefill: {:?}", error)),
            }
        }
    }
    // SAFETY: registers callbacks that call back with cookie; unregistered in detach.
    status(unsafe { slate_xtx_bridge_pool_shrinker_register(cookie, &mut handle) })?;
    let object = BridgeObject::adopt_checked(OwnerKind::Shrinker, handle, release)?;

    // SAFETY: attach and detach are serialised for this device.
    unsafe { *slot.shrinker.get() = Some(object) };

    Ok(())
}

/// Unregisters the shrinker (waiting for running callbacks), then gives every pooled
/// page back. Call after the memory manager dropped its buffers.
pub fn detach(index: usize) {
    let slot = match POOLS.get(index) {
        Some(slot) => slot,
        None => return,
    };

    // SAFETY: attach and detach are serialised for this device.
    unsafe { *slot.shrinker.get() = None };

    with_pool(index, |pool| pool.set_desktop_floor(0));
    while scan(index, u64::MAX) > 0 {}

    // SAFETY: the pool lock is held while the pool is dropped.
    unsafe {
        slate_xtx_bridge_pool_lock(index as u32);
        *slot.pool.get() = None;
        slate_xtx_bridge_pool_unlock(index as u32);
    }
}

/// Frees the shrinker owner kind; other kinds belong to the crate's release function.
fn release(kind: OwnerKind, handle: u64) {
    match kind {
        // SAFETY: handle came from pool_shrinker_register and is released once.
        OwnerKind::Shrinker => unsafe { slate_xtx_bridge_pool_shrinker_unregister(handle) },
        _ => crate::release(kind, handle),
    }
}

/// Creates a page array of count pages, reusing pooled 4 KiB pages of the same caching
/// unless prefer_contiguous asks for fresh high-order blocks (64 KiB / 256 KiB / 2 MiB)
/// so aligned GPU mappings can emit big-page PTE fragments.
pub fn alloc_pages(
    index: usize,
    pdev: u64,
    cookie: u64,
    count: u64,
    cached: bool,
    desktop: bool,
    prefer_contiguous: bool,
) -> Result<u64> {
    let result = alloc_pages_once(index, pdev, cookie, count, cached, desktop, prefer_contiguous);
    if result == Err(Error::OutOfMemory) && prefer_contiguous && desktop {
        return alloc_pages_once(index, pdev, cookie, count, cached, true, false);
    }
    result
}

fn alloc_pages_once(
    index: usize,
    pdev: u64,
    cookie: u64,
    count: u64,
    cached: bool,
    desktop: bool,
    prefer_contiguous: bool,
) -> Result<u64> {
    const BIG_PAGE_MIN: u64 = 16;

    let mut handle = 0;
    // SAFETY: pdev is the bound device; the output is a local.
    status(unsafe { slate_xtx_bridge_pages_create(pdev, cookie, count, cached as u32, &mut handle) })?;

    let mut reuse = [0u64; STEP_PAGES];
    let mut filled = 0;
    let aligned_end = if prefer_contiguous { count & !(BIG_PAGE_MIN - 1) } else { 0 };

    while filled < count {
        let limit = if filled < aligned_end { aligned_end - filled } else { count - filled };
        let step = limit.min(STEP_PAGES as u64) as usize;
        reuse[..step].fill(0);
        if filled >= aligned_end {
            let _ = with_pool(index, |pool| pool.take_for(caching_of(cached), &mut reuse[..step], desktop));
        }

        // SAFETY: handle is the array created above; reuse holds pooled pages or zeros,
        // and the bridge owns every page it is handed, on success and on failure.
        if let Err(error) = status(unsafe { slate_xtx_bridge_pages_fill(handle, reuse.as_ptr(), step as u64) }) {
            release_pages(handle);
            return Err(error);
        }

        filled += step as u64;
    }

    Ok(handle)
}

/// Returns a page array's pages to the pool while it has room, frees the rest and the
/// array (the SystemPages owner's release).
pub fn release_pages(handle: u64) {
    let (mut cookie, mut cached) = (0u64, 0u32);
    // SAFETY: handle is a live page array being released once.
    unsafe { slate_xtx_bridge_pages_facts(handle, &mut cookie, &mut cached) };

    let caching = caching_of(cached != 0);
    let mut pages = [0u64; STEP_PAGES];

    loop {
        // SAFETY: as above; the bridge writes at most STEP_PAGES entries.
        let taken = unsafe { slate_xtx_bridge_pages_drain(handle, pages.as_mut_ptr(), STEP_PAGES as u64) } as usize;

        if taken == 0 {
            break;
        }

        let kept = index_of(cookie).and_then(|index| with_pool(index, |pool| pool.give(caching, &pages[..taken])));
        let kept = kept.unwrap_or(0);

        // SAFETY: the pages past kept are ours alone again and are freed once.
        unsafe { slate_xtx_bridge_pages_release_raw(pages[kept..taken].as_ptr(), (taken - kept) as u64, cached) };
    }

    // SAFETY: the array is empty now; this frees it.
    unsafe { slate_xtx_bridge_pages_free(handle) };
}

pub fn stats(index: usize) -> slate_xtx::memory::pool::PoolStats {
    with_pool(index, |pool| pool.stats()).unwrap_or_default()
}

/// Pages the shrinker may take.
pub fn count(cookie: u64) -> u64 {
    index_of(cookie).and_then(|index| with_pool(index, |pool| pool.reclaimable())).unwrap_or(0)
}

/// Gives up to wanted pooled pages back to the kernel (SHRINK_BATCH when the kernel asks
/// for none in particular); returns how many.
pub fn scan(index: usize, wanted: u64) -> u64 {
    let wanted = if wanted == 0 { SHRINK_BATCH } else { wanted };
    let mut freed = 0;
    let mut pages = [0u64; STEP_PAGES];

    while freed < wanted {
        let step = (wanted - freed).min(STEP_PAGES as u64) as usize;
        let (taken, caching) = match with_pool(index, |pool| pool.shrink(&mut pages[..step])) {
            Some((taken, caching)) if taken > 0 => (taken, caching),
            _ => break,
        };

        let cached = (caching == Caching::Cached) as u32;
        // SAFETY: the pages left the pool and are freed once.
        unsafe { slate_xtx_bridge_pages_release_raw(pages.as_ptr(), taken as u64, cached) };
        freed += taken as u64;
    }

    freed
}

/// The shrinker's scan entry.
pub fn scan_cookie(cookie: u64, wanted: u64) -> u64 {
    index_of(cookie).map(|index| scan(index, wanted)).unwrap_or(0)
}
