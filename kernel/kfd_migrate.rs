//! Module: slate_xtx_kernel::kfd::migrate
//! Purpose: VRAM migration of KFD SVM ranges (KF11): the device-private pagemap, the
//! pinned VRAM buffers ranges migrate into, migration both ways and the CPU fault that
//! brings pages back to system memory.
//! Created: 2026-12-10
//! Ported from: kfd_migrate.c (svm_migrate_ram_to_vram, svm_migrate_vram_to_ram,
//! svm_migrate_to_ram, svm_migrate_page_free, kgd2kfd_init_zone_device) and kfd_svm.c
//! (svm_range_vram_node_new, svm_range_bo_release), Linux 7.4-rc6.
//! Architecture: a child of kernel/kfd.rs. kernel/kfd_bridge.c runs migrate_vma and calls
//! back here to copy; buffers are counted by their device pages and GPU mappings.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use slate_xtx::error::{Error, Result};
use slate_xtx::kfd::process::MAX_KFD_PROCESSES;
use slate_xtx::kfd::smi;
use slate_xtx::kfd::svm::{self, DEFAULT_GRANULARITY};
use slate_xtx::memory::bo::BoId;
use slate_xtx::memory::bridge::SystemPages;
use slate_xtx::memory::bridge::UserBridge;

use super::{with_kfd, Bound, KfdState};
use crate::memory::{with_memory, KernelSlice, KernelUser};
use crate::{log, with_device, LOG_WARNING, MAX_DEVICES};
use crate::{
    slate_xtx_bridge_kfd_migrate, slate_xtx_bridge_kfd_pgmap_register, slate_xtx_bridge_kfd_pgmap_unregister,
    slate_xtx_bridge_kfd_svm_gc_cancel, slate_xtx_bridge_kfd_svm_gc_queue,
};

/// SVM VRAM buffers one device may have out at once (svm_range_bo has no bound).
pub(super) const MAX_SVM_BUFFERS: usize = 256;
/// The CPU page size migration counts in.
const PAGE_BYTES: u64 = 1 << svm::PAGE_SHIFT;

/// One SVM VRAM buffer (svm_range_bo): pinned VRAM charged to the process's file, and
/// its size.
#[derive(Clone, Copy, Debug)]
pub(super) struct SvmBuffer {
    pub bo: BoId,
    pub pages: u64,
}

/// Per device and buffer: the device pages out, GPU mappings and holds that keep it.
/// page_free counts down without a lock; the release work frees a buffer at zero.
static REFS: [[AtomicU32; MAX_SVM_BUFFERS]; MAX_DEVICES] =
    [const { [const { AtomicU32::new(0) }; MAX_SVM_BUFFERS] }; MAX_DEVICES];

/// Per device: whether its pagemap is registered, and whether the device went while
/// pages of it were still out (the last page freed then unregisters it).
static PGMAP_LIVE: [AtomicU64; MAX_DEVICES] = [const { AtomicU64::new(PGMAP_NONE) }; MAX_DEVICES];
const PGMAP_NONE: u64 = 0;
const PGMAP_REGISTERED: u64 = 1;
const PGMAP_ORPHANED: u64 = 2;

fn refs(index: usize, slot: u32) -> Option<&'static AtomicU32> {
    REFS.get(index).and_then(|row| row.get(slot as usize))
}

/// A device page or a mapping took the buffer.
pub(super) fn get(index: usize, slot: u32) {
    if let Some(count) = refs(index, slot) {
        count.fetch_add(1, Ordering::AcqRel);
    }
}

/// One user of the buffer went; the last one queues its release. Never sleeps, and
/// never counts below zero.
pub(super) fn put(index: usize, slot: u32) {
    let Some(count) = refs(index, slot) else {
        return;
    };
    let mut held = count.load(Ordering::Acquire);
    while held != 0 {
        match count.compare_exchange_weak(held, held - 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(now) => held = now,
        }
    }
    if held == 1 {
        // SAFETY: queues a static work; never sleeps.
        unsafe { slate_xtx_bridge_kfd_svm_gc_queue(index as u32) };
    }
}

/// The buffer of a slot, for mapping a range that lies in it.
pub(super) fn buffer(kfd: &KfdState, index: usize, slot: u32) -> Option<SvmBuffer> {
    kfd.svm_buffers.get(index).and_then(|row| row.get(slot as usize)).copied().flatten()
}

/// svm_range_bo_release from the release work: every buffer nobody uses is freed. After
/// remove, the last page of an orphaned pagemap coming back unregisters it.
pub(super) fn gc_work(index: usize) {
    if PGMAP_LIVE.get(index).is_some_and(|live| live.load(Ordering::Acquire) == PGMAP_ORPHANED) {
        let out = REFS[index].iter().any(|count| count.load(Ordering::Acquire) != 0);
        if !out && PGMAP_LIVE[index].swap(PGMAP_NONE, Ordering::AcqRel) == PGMAP_ORPHANED {
            // SAFETY: no page of the pagemap is out; process context, no lock held.
            unsafe { slate_xtx_bridge_kfd_pgmap_unregister(index as u32) };
        }
        return;
    }
    with_kfd(|kfd| {
        let Some(row) = kfd.svm_buffers.get_mut(index) else {
            return;
        };
        for (slot, entry) in row.iter_mut().enumerate() {
            let unused = refs(index, slot as u32).is_some_and(|count| count.load(Ordering::Acquire) == 0);
            if let (true, Some(buffer)) = (unused, entry.as_ref()) {
                let bo = buffer.bo;
                let _ = with_memory(index, |state| {
                    state.manager.free_kernel_page(&mut state.bridge, &mut state.fences, bo)
                });
                *entry = None;
            }
        }
    });
}

/// Remove, before the KFD lock: a queued release work finishes (it takes that lock).
pub(super) fn cancel_gc(index: usize) {
    // SAFETY: waits for the static work; no KFD lock is held.
    unsafe { slate_xtx_bridge_kfd_svm_gc_cancel(index as u32) };
}

/// Remove: the buffers go with the device's memory, and the GPU's holds with the
/// processes. The pagemap goes now, or, while a process still holds device pages, once
/// the last of them is freed (or at module unload, which waits as svm_migrate_fini).
pub(super) fn detach_locked(kfd: &mut KfdState, index: usize) {
    if let Some(row) = kfd.svm_buffers.get_mut(index) {
        row.iter_mut().for_each(|entry| *entry = None);
    }
    if !PGMAP_LIVE.get(index).is_some_and(|live| live.load(Ordering::Acquire) == PGMAP_REGISTERED) {
        return;
    }
    // Processes and their mappings are gone: what is left is device pages still out.
    let out = REFS[index].iter().any(|count| count.load(Ordering::Acquire) != 0);
    if out {
        log(LOG_WARNING, format_args!("KFD SVM pages still in VRAM at remove; the pagemap goes with the last"));
        PGMAP_LIVE[index].store(PGMAP_ORPHANED, Ordering::Release);
        // A page freed between the check and the store queued no unregister.
        // SAFETY: queues a static work; no lock is held that it takes.
        unsafe { slate_xtx_bridge_kfd_svm_gc_queue(index as u32) };
    } else {
        // SAFETY: no page of the pagemap is out, so unmapping it does not wait.
        unsafe { slate_xtx_bridge_kfd_pgmap_unregister(index as u32) };
        PGMAP_LIVE[index].store(PGMAP_NONE, Ordering::Release);
    }
}

/// Reserve stable VRAM PFNs. The bridge registers each section on first migration.
fn ensure_pgmap(index: usize, drm: u64) -> Result<()> {
    match PGMAP_LIVE.get(index).map(|live| live.load(Ordering::Acquire)) {
        Some(PGMAP_REGISTERED) => return Ok(()),
        // The last device's pagemap is still waiting for its pages to come back.
        Some(PGMAP_ORPHANED) => return Err(Error::Busy),
        _ => {}
    }
    let vram = with_device(index, |_, device| device.vram_size).ok_or(Error::NoDevice)?;
    let mut base_pfn = 0;
    // SAFETY: reserves the device's PFN range once; process context, no driver lock held
    // that page faults or reclaim take.
    super::status(unsafe { slate_xtx_bridge_kfd_pgmap_register(index as u32, drm, vram, &mut base_pfn) })?;
    PGMAP_LIVE[index].store(PGMAP_REGISTERED, Ordering::Release);
    Ok(())
}

/// What a migration to VRAM needs once the KFD lock is dropped.
struct Plan {
    slot: u32,
    vram: KernelSlice<u64>,
}

/// svm_migrate_ram_to_vram for one range (prefetch to the GPU): a pinned VRAM buffer
/// of the range's size, then migrate_vma (the copies come back through copy). Pages
/// that could not move stay in system memory, as upstream; the range is then split by
/// residency when it is mapped. Called with no lock held; tgid 0 is the caller.
pub(super) fn to_vram(bound: &Bound, drm: u64, tgid: u64, start: u64, pages: u64, who: &Who) -> Result<()> {
    ensure_pgmap(bound.index, drm)?;
    let mut plan = with_kfd(|kfd| create_buffer(kfd, bound, pages))?;
    let migration = who.migration(start, pages, true, smi::MIGRATE_TRIGGER_PREFETCH);
    super::smi_emit(who.pid, &smi::migrate_start(&migration, who.prefetch, who.preferred));

    // SAFETY: the bridge may compact this private list of pages entries in place.
    let moved = unsafe {
        slate_xtx_bridge_kfd_migrate(
            bound.index as u32,
            tgid,
            0,
            start << svm::PAGE_SHIFT,
            pages,
            plan.vram.as_mut_ptr(),
            plan.slot,
            0,
            1,
        )
    };
    super::smi_emit(who.pid, &smi::migrate_end(&migration, moved.min(0) as i32));
    if moved > 0 {
        if let Some(count) = PAGE_IN.get(who.slot) {
            count.fetch_add(moved as u64, Ordering::Relaxed);
        }
    }
    let result = match moved {
        moved if moved > 0 => Ok(()),
        0 => Err(Error::Busy),
        error => Err(Error::from_errno(error)),
    };
    // The creation hold: the pages that moved keep the buffer now.
    put(bound.index, plan.slot);
    result
}

/// svm_range_vram_node_new: a buffer slot and its pinned VRAM, held once by the caller.
fn create_buffer(kfd: &mut KfdState, bound: &Bound, pages: u64) -> Result<Plan> {
    let row = kfd.svm_buffers.get_mut(bound.index).ok_or(Error::NoDevice)?;
    let slot = (0..MAX_SVM_BUFFERS)
        .find(|slot| {
            row[*slot].is_none() && refs(bound.index, *slot as u32).is_some_and(|c| c.load(Ordering::Acquire) == 0)
        })
        .ok_or(Error::NoSpace)?;
    let mut vram = KernelSlice::<u64>::new(pages as usize)?;

    let bo = with_memory(bound.index, |state| -> Result<BoId> {
        let bo =
            state.manager.kfd_create_svm_vram(&mut state.bridge, &mut state.fences, bound.file, pages * PAGE_BYTES)?;
        if let Err(error) = state.manager.kfd_vram_pages(bo, 0, &mut vram) {
            state.manager.free_kernel_page(&mut state.bridge, &mut state.fences, bo);
            return Err(error);
        }
        Ok(bo)
    })
    .ok_or(Error::NoDevice)??;

    row[slot] = Some(SvmBuffer { bo, pages });
    get(bound.index, slot as u32);
    Ok(Plan { slot: slot as u32, vram })
}

/// svm_migrate_vram_to_ram for pages start..+pages of tgid's address space: every page
/// of this device there comes back to system memory. Returns how many moved.
pub(super) fn to_ram(index: usize, tgid: u64, start: u64, pages: u64, who: Option<&Who>, trigger: u32) -> Result<u64> {
    if !PGMAP_LIVE.get(index).is_some_and(|live| live.load(Ordering::Acquire) == PGMAP_REGISTERED) {
        return Ok(0);
    }
    let mut vram = KernelSlice::<u64>::new(pages as usize)?;
    let migration = who.map(|who| who.migration(start, pages, false, trigger));
    if let (Some(who), Some(migration)) = (who, migration.as_ref()) {
        super::smi_emit(who.pid, &smi::migrate_start(migration, who.prefetch, who.preferred));
    }
    // SAFETY: the scratch list has pages entries; no driver lock is held.
    let moved = unsafe {
        slate_xtx_bridge_kfd_migrate(index as u32, tgid, 0, start << svm::PAGE_SHIFT, pages, vram.as_mut_ptr(), 0, 0, 0)
    };
    finish_to_ram(who, migration.as_ref(), moved)
}

/// The end of a migration to system memory: its SMI line and the page_out count.
fn finish_to_ram(who: Option<&Who>, migration: Option<&smi::Migration>, moved: i64) -> Result<u64> {
    if let (Some(who), Some(migration)) = (who, migration) {
        super::smi_emit(who.pid, &smi::migrate_end(migration, moved.min(0) as i32));
        if let (true, Some(count)) = (moved > 0, PAGE_OUT.get(who.slot)) {
            count.fetch_add(moved as u64, Ordering::Relaxed);
        }
    }
    if moved < 0 {
        return Err(Error::from_errno(moved));
    }
    Ok(moved as u64)
}

/// Who a migration is for: the process's slot (its page counters), pid and GPU id, and
/// the range's prefetch and preferred locations, for the SMI lines.
#[derive(Clone, Copy, Debug)]
pub(super) struct Who {
    pub slot: usize,
    pub pid: u64,
    pub gpu_id: u32,
    pub prefetch: u32,
    pub preferred: u32,
}

impl Who {
    fn migration(&self, start: u64, pages: u64, to_vram: bool, trigger: u32) -> smi::Migration {
        let (from, to) = if to_vram { (0, self.gpu_id) } else { (self.gpu_id, 0) };
        let ns = KernelUser.monotonic_ns();
        smi::Migration { ns, pid: self.pid as u32, start, pages, from, to, trigger }
    }
}

/// Per process slot: pages migrated to VRAM and back (counters_<gpu>/page_in, page_out).
static PAGE_IN: [AtomicU64; MAX_KFD_PROCESSES] = [const { AtomicU64::new(0) }; MAX_KFD_PROCESSES];
static PAGE_OUT: [AtomicU64; MAX_KFD_PROCESSES] = [const { AtomicU64::new(0) }; MAX_KFD_PROCESSES];

/// A new process starts its counters at zero.
pub(super) fn reset_counters(slot: usize) {
    if let (Some(page_in), Some(page_out)) = (PAGE_IN.get(slot), PAGE_OUT.get(slot)) {
        page_in.store(0, Ordering::Relaxed);
        page_out.store(0, Ordering::Relaxed);
    }
}

/// (page_in, page_out) of a process slot.
pub(super) fn counters(slot: usize) -> (u64, u64) {
    let read =
        |table: &[AtomicU64; MAX_KFD_PROCESSES]| table.get(slot).map_or(0, |count| count.load(Ordering::Relaxed));
    (read(&PAGE_IN), read(&PAGE_OUT))
}

/// svm_migrate_to_ram: a CPU fault on a page in VRAM. The window around it (the
/// default granularity, inside the faulting VMA) comes back to system memory; the
/// fault's mmap_lock is held. The owner of mm (if it still has KFD open) gets the SMI
/// lines and the page_out count; the pages move either way.
pub(super) fn cpu_fault(index: usize, fault: u64, address: u64, vma: (u64, u64), mm: u64) -> i32 {
    let owner = with_kfd(|kfd| owner_of(kfd, mm, address >> svm::PAGE_SHIFT));
    let who = owner.map(|(who, _)| who);
    // The granularity window, inside the faulting VMA and the range holding the page.
    let (mut low, mut high) = vma;
    if let Some((_, Some((first, last)))) = owner {
        low = low.max(first << svm::PAGE_SHIFT);
        high = high.min((last + 1) << svm::PAGE_SHIFT);
    }
    let window = PAGE_BYTES << DEFAULT_GRANULARITY;
    let start = (address & !(window - 1)).max(low);
    let end = ((address & !(window - 1)) + window).min(high);
    let pages = end.saturating_sub(start) / PAGE_BYTES;
    let Ok(mut vram) = KernelSlice::<u64>::new(pages.max(1) as usize) else {
        return Error::OutOfMemory.to_errno();
    };

    let trigger = smi::MIGRATE_TRIGGER_PAGEFAULT_CPU;
    let first = start >> svm::PAGE_SHIFT;
    let migration = who.map(|who| who.migration(first, pages, false, trigger));
    if let (Some(who), Some(migration)) = (who.as_ref(), migration.as_ref()) {
        super::smi_emit(who.pid, &smi::migrate_start(migration, who.prefetch, who.preferred));
    }

    // SAFETY: the scratch list has pages entries; the fault holds mmap_lock and its VMA.
    let moved =
        unsafe { slate_xtx_bridge_kfd_migrate(index as u32, 0, fault, start, pages, vram.as_mut_ptr(), 0, 0, 0) };
    match finish_to_ram(who.as_ref(), migration.as_ref(), moved) {
        Ok(_) => 0,
        Err(error) => error.to_errno(),
    }
}

/// The primary KFD process of an address space, and the first and last page of the
/// range holding a page, if any.
fn owner_of(kfd: &mut KfdState, mm: u64, page: u64) -> Option<(Who, Option<(u64, u64)>)> {
    let slot = kfd.processes.processes.iter().position(|entry| entry.used && !entry.secondary && entry.mm == mm)?;
    let entry = &kfd.processes.processes[slot];
    let gpu_id = entry.pdd.as_ref()?.gpu_id;
    let range = kfd.svm[slot].as_ref().and_then(|table| {
        table.iter().take_while(|range| range.used).find(|range| range.start <= page && page <= range.last).copied()
    });
    let (prefetch, preferred) = range
        .map_or((svm::LOCATION_UNDEFINED, svm::LOCATION_UNDEFINED), |range| (range.prefetch_loc, range.preferred_loc));
    let span = range.map(|range| (range.start, range.last));
    Some((Who { slot, pid: entry.tgid, gpu_id, prefetch, preferred }, span))
}

/// svm_migrate_copy_memory_gart, from the bridge between migrate_vma's collection and
/// finalize: the system pages (a page array this adopts) to or from VRAM pages vram.
/// ENODEV when the device is gone; the pages were not taken then.
pub(super) fn copy(index: usize, vram: &[u64], pages: u64, to_vram: bool) -> i32 {
    let copied = with_memory(index, |state| {
        let pages = SystemPages::adopt(&mut state.bridge, pages, vram.len() as u64);
        state.manager.kfd_copy_vram_pages(&mut state.bridge, &mut state.fences, vram, &pages, to_vram)
    });
    match copied {
        None => Error::NoDevice.to_errno(),
        Some(Ok(())) => 0,
        // The pages were taken: any failure but ENODEV.
        Some(Err(Error::NoDevice)) => Error::Io.to_errno(),
        Some(Err(error)) => error.to_errno(),
    }
}
