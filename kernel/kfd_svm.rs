//! Module: slate_xtx_kernel::kfd::svm
//! Purpose: shared virtual memory for KFD processes (KF11): the SVM ioctl, the GPU
//! mapping of SVM ranges at their CPU addresses, revalidation after the CPU side
//! changes, and their release on munmap, on NO_ACCESS and at teardown.
//! Created: 2026-12-10
//! Ported from: kfd_svm.c (svm_ioctl, svm_range_set_attr, svm_range_get_attr,
//! svm_range_validate_and_map, svm_range_evict, svm_range_restore_work,
//! svm_range_unmap_from_cpu), amdgpu_hmm.c, kfd_chardev.c (kfd_ioctl_svm), 7.4-rc6.
//! Architecture: a child of kernel/kfd.rs. XNACK is off, so a visible range is mapped
//! at once: HMM faults its pages in (unpinned) under an interval notifier, and any
//! invalidation takes the process's queues off (kernel/userq.rs) until the resume work
//! maps the changed ranges again. Faults take mmap_lock with no driver lock held.

use slate_xtx::error::{Error, Result};
use slate_xtx::kfd::svm::{self, Attr, SvmBacking, SvmRange, SvmTable, SvmVram};
use slate_xtx::memory::pte::VM_PAGE_WRITEABLE;
use slate_xtx::uapi::file::FileId;

use super::{
    adopt_pinned, decode_handle, encode_handle, flush_user_tlbs, migrate, status, with_kfd, Bound, KfdHmm, KfdState,
    Pinned, ProcessRef, HMM_SYSTEM, HMM_VRAM,
};
use crate::memory::{with_memory, KernelSlice, KernelUser};
use crate::{
    slate_xtx_bridge_kfd_handle_delete, slate_xtx_bridge_kfd_hmm_get, slate_xtx_bridge_kfd_svm_notifier_insert,
    slate_xtx_bridge_kfd_svm_notifier_remove, slate_xtx_bridge_kfd_svm_notifier_retire, slate_xtx_bridge_kfd_svm_stale,
};
use slate_xtx::kfd::smi;
use slate_xtx::memory::bridge::UserBridge;

/// Ranges one process may hold (svm_range_list has no limit upstream; this bounds the
/// table's kernel buffer).
pub(super) const MAX_SVM_RANGES: usize = 2048;

/// Attributes one SVM call may carry (the argument is at most 4 KiB).
const MAX_ATTRS: usize = (4096 - svm::ARGS_BYTES) / svm::ATTR_BYTES;

/// Ranges mapped in one SET_ATTR pass; a call that grants access to more ranges maps
/// them in further passes.
const MAP_BATCH: usize = 16;

/// kfd_ioctl_svm: SET_ATTR or GET_ATTR on the caller's pages.
#[inline(never)]
pub(super) fn svm_ioctl(process: ProcessRef, arg: &mut [u8]) -> Result<()> {
    let args = svm::parse_args(arg)?;
    let count = args.nattr as usize;
    if count > MAX_ATTRS {
        return Err(Error::InvalidArgument);
    }
    let mut attrs = KernelSlice::<Attr>::new(count.max(1))?;
    for (index, attr) in attrs.iter_mut().enumerate().take(count) {
        *attr = svm::read_attr(arg, index)?;
    }
    let attrs = &mut attrs[..count];

    match args.op {
        svm::OP_SET_ATTR => set_attr(process, args.start, args.pages, attrs, 0),
        svm::OP_GET_ATTR => {
            with_kfd(|kfd| -> Result<()> {
                let gpu_id = primary_gpu(kfd, process)?;
                match kfd.svm[process.slot].as_mut() {
                    Some(table) => SvmTable { ranges: table }.get_attr(args.start, args.pages, gpu_id, attrs),
                    None => SvmTable { ranges: &mut [] }.get_attr(args.start, args.pages, gpu_id, attrs),
                }
            })?;
            for (index, attr) in attrs.iter().enumerate() {
                svm::write_attr(arg, index, *attr)?;
            }
            Ok(())
        }
        _ => Err(Error::InvalidArgument),
    }
}

/// The process's GPU id; secondary processes have no SVM (EOPNOTSUPP).
fn primary_gpu(kfd: &mut KfdState, process: ProcessRef) -> Result<u32> {
    let entry = kfd.processes.get(process.slot, process.generation).ok_or(Error::BadFile)?;
    if entry.secondary {
        return Err(Error::NotSupported);
    }
    Ok(process.pdd(kfd)?.gpu_id)
}

/// Where a fault found a range's pages: in system memory (wrapped like a userptr
/// buffer), in one run of an SVM VRAM buffer, or some of each (first_run pages from the
/// start share one residency; the range is split there).
#[derive(Clone, Copy)]
enum Pages {
    System(Pinned),
    Vram { slot: u32, first: u64 },
    Mixed { first_run: u64 },
}

/// What a fault gave for a range: its pages, the notifier sequence they are valid for,
/// and whether every VMA of it is writable.
#[derive(Clone, Copy)]
struct Faulted {
    pages: Pages,
    seq: u64,
    writable: bool,
}

impl Faulted {
    /// Gives system pages nobody adopted back.
    fn abort(self) {
        if let Pages::System(pages) = self.pages {
            pages.abort();
        }
    }
}

/// A range waiting to be mapped: its notifier (0 until one is made), where its
/// prefetch location asks for it (Some(true): VRAM, Some(false): system memory),
/// and its pages once faulted.
#[derive(Clone, Copy)]
struct ToMap {
    start: u64,
    last: u64,
    notifier: u64,
    new_notifier: bool,
    unmap_faulted: bool,
    want_vram: Option<bool>,
    /// The range's prefetch and preferred locations, for migration SMI lines.
    prefetch: u32,
    preferred: u32,
    faulted: Option<Faulted>,
}

impl Default for ToMap {
    fn default() -> ToMap {
        ToMap::EMPTY
    }
}

impl ToMap {
    const EMPTY: ToMap = ToMap {
        start: 0,
        last: 0,
        notifier: 0,
        new_notifier: false,
        unmap_faulted: false,
        want_vram: None,
        prefetch: svm::LOCATION_UNDEFINED,
        preferred: svm::LOCATION_UNDEFINED,
        faulted: None,
    };

    fn pages(&self) -> u64 {
        self.last - self.start + 1
    }
}

/// What install did with a batch: the first error, and where to look again for the
/// pieces of ranges it split by residency.
struct Installed {
    result: Result<()>,
    rescan: Option<u64>,
}

/// Whether a range's pages may have changed since they were faulted at seq.
fn stale(notifier: u64, seq: u64) -> bool {
    // SAFETY: the notifier is live while a range or a ToMap holds it.
    unsafe { slate_xtx_bridge_kfd_svm_stale(notifier, seq) != 0 }
}

/// A range should be (re)mapped: visible to the GPU, and not mapped or mapped with
/// pages the CPU side has changed since.
fn wants_map(range: &SvmRange) -> bool {
    range.gpu_visible() && range.backing.is_none_or(|backing| stale(backing.notifier, backing.seq))
}

/// svm_range_set_attr: the table changes under the KFD lock (mapped ranges the span
/// touches lose their backing first), then every range that should be visible to the
/// GPU is faulted in and mapped. The pages are the caller's (tgid 0) or, at CRIU
/// resume, those of the restored process with that tgid.
pub(super) fn set_attr(process: ProcessRef, start: u64, pages: u64, attrs: &[Attr], tgid: u64) -> Result<()> {
    with_kfd(|kfd| -> Result<()> {
        let gpu_id = primary_gpu(kfd, process)?;
        svm::check_attrs(attrs, gpu_id)?;
        let bound = process.bound(kfd, gpu_id)?;
        if kfd.svm[process.slot].is_none() {
            let mut table = KernelSlice::<SvmRange>::new(MAX_SVM_RANGES)?;
            table.fill(SvmRange::EMPTY);
            kfd.svm[process.slot] = Some(table);
        }

        let last = start.checked_add(pages - 1).ok_or(Error::InvalidArgument)?;
        let table = kfd.svm[process.slot].as_mut().ok_or(Error::NoProcess)?;
        let Some((start, last)) = (SvmTable { ranges: table }).changed_span(start, last, attrs) else {
            return Ok(());
        };
        release_span(kfd, process, &bound, start, last);
        let table = kfd.svm[process.slot].as_mut().ok_or(Error::NoProcess)?;
        SvmTable { ranges: table }.set_attr(start, last - start + 1, attrs).map(|_| ())
    })?;

    map_ranges(process, tgid, true)
}

/// svm_range_restore_work for one render-node file, from the resume work before its
/// queues come back: every changed or unmapped visible range is faulted and mapped
/// again. False asks for another try later (a transient failure).
pub(super) fn revalidate(index: usize, file: FileId) -> bool {
    let target = with_kfd(|kfd| {
        let slot = kfd.processes.by_file(index, file)?;
        let entry = &kfd.processes.processes[slot];
        Some((ProcessRef { slot, generation: entry.generation }, entry.tgid))
    });
    let Some((process, tgid)) = target else {
        return true;
    };

    match map_ranges(process, tgid, false) {
        Ok(()) => true,
        // Pages that are gone stay unmapped; the GPU faults if a queue touches them.
        Err(Error::Fault) | Err(Error::NoEntry) | Err(Error::NoProcess) | Err(Error::BadFile) => true,
        Err(_) => false,
    }
}

/// Records a batch failure without letting a benign Fault/NoEntry mask a retryable error
/// (`Again`/`Busy`/etc.) that must keep queues evicted until revalidation retries.
fn record_failure(failure: &mut Option<Error>, error: Error) {
    match (*failure, error) {
        (None, _) => *failure = Some(error),
        (Some(Error::Fault | Error::NoEntry), other) if !matches!(other, Error::Fault | Error::NoEntry) => {
            *failure = Some(other);
        }
        _ => {}
    }
}

/// svm_range_validate_and_map over the whole table: each wanted range is tried once per
/// call (a start-address cursor), in batches. Notifiers, faults and migrations run with
/// no lock; a batch is mapped under the KFD lock. allow_vram lets a prefetch location move
/// pages to VRAM (SET_ATTR); a restore only puts mixed ranges back in system memory.
/// Returns the highest-priority failure.
fn map_ranges(process: ProcessRef, tgid: u64, allow_vram: bool) -> Result<()> {
    let owner = encode_handle(process.slot, process.generation);
    let mut cursor = 0;
    let mut failure = None;

    loop {
        let mut batch = KernelSlice::<ToMap>::new(MAP_BATCH)?;
        let (count, drm, bound) = with_kfd(|kfd| collect(kfd, process, cursor, &mut batch))?;
        let pid = with_kfd(|kfd| kfd.processes.get(process.slot, process.generation).map_or(0, |entry| entry.tgid));
        if count == 0 {
            break;
        }
        cursor = batch[count - 1].last + 1;

        for item in batch.iter_mut().take(count) {
            if item.notifier == 0 {
                match watch(owner, tgid, &bound, item.start, item.last) {
                    Ok(notifier) => {
                        item.notifier = notifier;
                        item.new_notifier = true;
                    }
                    Err(error) => {
                        record_failure(&mut failure, error);
                        continue;
                    }
                }
            }
            let who = migrate::Who {
                slot: process.slot,
                pid,
                gpu_id: bound.gpu_id,
                prefetch: item.prefetch,
                preferred: item.preferred,
            };
            match place(&bound, drm, tgid, item, allow_vram, &who) {
                Ok(faulted) => item.faulted = Some(faulted),
                Err(error @ (Error::Fault | Error::NoEntry)) => {
                    // The backing VMA is gone (e.g. munmap raced ahead of slate_kfd_svm_work).
                    // install() must explicitly unmap any old GPU PTEs and flush TLBs before
                    // queues can resume.
                    item.unmap_faulted = true;
                    record_failure(&mut failure, error);
                }
                Err(error) => {
                    record_failure(&mut failure, error);
                }
            }
        }

        let installed = with_kfd(|kfd| install(kfd, process, &mut batch[..count]));
        for item in batch.iter().take(count) {
            undo(item);
        }
        if let Err(error) = installed.result {
            record_failure(&mut failure, error);
        }
        // The pieces of a split range are mapped in the next pass.
        if let Some(start) = installed.rescan {
            cursor = cursor.min(start);
        }
    }

    failure.map_or(Ok(()), Err)
}

/// The next batch of wanted ranges from cursor on, with the device's drm and the bound
/// render-node file, for the notifiers, faults and migrations.
#[inline(never)]
fn collect(kfd: &mut KfdState, process: ProcessRef, cursor: u64, batch: &mut [ToMap]) -> Result<(usize, u64, Bound)> {
    let bound = process.bound_any(kfd)?;
    let drm = kfd.devices[bound.index].ok_or(Error::NoDevice)?.drm;
    let Some(table) = kfd.svm[process.slot].as_ref() else {
        return Ok((0, drm, bound));
    };

    let mut count = 0;
    for range in table.iter().take_while(|range| range.used).filter(|range| range.start >= cursor) {
        if count == batch.len() {
            break;
        }
        if wants_map(range) {
            let want_vram = match range.prefetch_loc {
                svm::LOCATION_SYSMEM => Some(false),
                svm::LOCATION_UNDEFINED => None,
                gpu if gpu == bound.gpu_id => Some(true),
                _ => None,
            };
            let notifier = range.backing.map_or(0, |backing| backing.notifier);
            batch[count] = ToMap {
                start: range.start,
                last: range.last,
                notifier,
                want_vram,
                prefetch: range.prefetch_loc,
                preferred: range.preferred_loc,
                ..ToMap::EMPTY
            };
            count += 1;
        }
    }
    Ok((count, drm, bound))
}

/// The MMU notifier of a range's pages, in tgid's address space (0: the caller's); an
/// invalidation takes the queues of the bound render-node file off.
fn watch(owner: u64, tgid: u64, bound: &Bound, start: u64, last: u64) -> Result<u64> {
    let (device, file) = (bound.index as u32, bound.file.0);
    let mut notifier = 0;
    // SAFETY: registers on that address space; no driver lock is held.
    status(unsafe { slate_xtx_bridge_kfd_svm_notifier_insert(owner, tgid, device, file, start, last, &mut notifier) })?;
    Ok(notifier)
}

/// amdgpu_hmm_range_get_pages for one range, with no driver lock held.
#[inline(never)]
fn fault(bound: &Bound, drm: u64, tgid: u64, item: &ToMap) -> Result<Faulted> {
    let (address, size) = (item.start << svm::PAGE_SHIFT, item.pages() << svm::PAGE_SHIFT);
    let device = bound.index as u32;
    let mut out = KfdHmm::default();
    // SAFETY: faults tgid's pages through the live notifier; out is a local.
    status(unsafe { slate_xtx_bridge_kfd_hmm_get(drm, tgid, device, item.notifier, address, size, &mut out) })?;

    let pages = match out.kind {
        HMM_SYSTEM => Pages::System(Pinned { gem: out.gem, pages: out.pages, size }),
        HMM_VRAM => Pages::Vram { slot: out.vram_slot, first: out.vram_first },
        _ => Pages::Mixed { first_run: out.first_run as u64 },
    };
    Ok(Faulted { pages, seq: out.seq, writable: out.writable != 0 })
}

/// svm_range_trigger_migration and the fault: the pages are faulted, and moved first
/// when they are not where the range's prefetch location asks (to VRAM only when
/// allow_vram). A range split between both stays so (it is split by residency) unless
/// the table has no room to split it, which moves it to system memory.
#[inline(never)]
fn place(bound: &Bound, drm: u64, tgid: u64, item: &ToMap, allow_vram: bool, who: &migrate::Who) -> Result<Faulted> {
    // As in svm_range_trigger_migration, prefetch a new range before HMM
    // populates it. migrate_vma can supply zeroes for untouched pages. Always
    // fault afterwards to check permissions, residency and the notifier sequence.
    if item.new_notifier && allow_vram && item.want_vram == Some(true) && room_to_split(who.slot) {
        let _ = migrate::to_vram(bound, drm, tgid, item.start, item.pages(), who);
        return fault(bound, drm, tgid, item);
    }

    let first = fault(bound, drm, tgid, item)?;
    let in_vram = match first.pages {
        Pages::System(_) => Some(false),
        Pages::Vram { .. } => Some(true),
        Pages::Mixed { .. } => None,
    };
    let crowded = in_vram.is_none() && !room_to_split(who.slot);
    let to_ram = (item.want_vram == Some(false) && in_vram != Some(false)) || crowded;
    let to_vram = !to_ram && allow_vram && item.want_vram == Some(true) && in_vram != Some(true);
    if !to_ram && !to_vram {
        return Ok(first);
    }

    // The pages are let go before they move, and faulted again where they went. A
    // failed migration to VRAM leaves them where they were, as upstream does.
    first.abort();
    if to_ram {
        migrate::to_ram(bound.index, tgid, item.start, item.pages(), Some(who), smi::MIGRATE_TRIGGER_PREFETCH)?;
    } else {
        let _ = migrate::to_vram(bound, drm, tgid, item.start, item.pages(), who);
    }
    fault(bound, drm, tgid, item)
}

/// Whether a process's table can take one more range (svm_range_split has no limit
/// upstream; Slate's table does).
fn room_to_split(slot: usize) -> bool {
    with_kfd(|kfd| {
        let table = kfd.svm.get(slot).and_then(Option::as_ref);
        table.is_some_and(|table| table.iter().take_while(|range| range.used).count() < table.len())
    })
}

/// Gives back what a ToMap still owns (pages and a notifier no range took).
fn undo(item: &ToMap) {
    if let Some(faulted) = item.faulted {
        faulted.abort();
    }
    if item.new_notifier {
        // SAFETY: the notifier was inserted for this item and no range kept it.
        unsafe { slate_xtx_bridge_kfd_svm_notifier_remove(item.notifier) };
    }
}

/// The map half of svm_range_validate_and_map: each faulted range that is still there
/// and still wanted, whose pages did not change meanwhile (an invalidation then brings
/// another pass), is mapped at its CPU address in place of what mapped it before:
/// system pages adopted as a buffer, or its run of an SVM VRAM buffer. Items that were
/// installed give up their pages and notifier.
#[inline(never)]
fn install(kfd: &mut KfdState, process: ProcessRef, items: &mut [ToMap]) -> Installed {
    let bound = match process.bound_any(kfd) {
        Ok(bound) => bound,
        Err(error) => return Installed { result: Err(error), rescan: None },
    };
    let mut result = Ok(());
    let mut replaced = false;
    let mut rescan: Option<u64> = None;

    for item in items.iter_mut() {
        if item.unmap_faulted {
            let Some(table) = kfd.svm[process.slot].as_ref() else {
                break;
            };
            let existing = table.iter().take_while(|range| range.used).position(|range| {
                range.start == item.start
                    && range.last == item.last
                    && range.backing.is_some_and(|backing| backing.notifier == item.notifier)
            });
            if let Some(index) = existing {
                let range = table[index];
                if let Some(old) = range.backing {
                    gpu_unmap(&bound, range.start, range.pages(), old);
                    let flushed = flush_user_tlbs(bound.index);
                    release_buffer(&bound, old);
                    // SAFETY: the notifier belonged to this backing alone.
                    unsafe { slate_xtx_bridge_kfd_svm_notifier_retire(old.notifier) };
                    if let Some(table) = kfd.svm[process.slot].as_mut() {
                        table[index].backing = None;
                        table[index].mapped = false;
                        table[index].needs_map = !flushed;
                    }
                    if !flushed {
                        result = Err(Error::Busy);
                    }
                }
            }
            continue;
        }
        let Some(faulted) = item.faulted else {
            continue;
        };
        let Some(table) = kfd.svm[process.slot].as_ref() else {
            break;
        };
        let wanted = table.iter().take_while(|range| range.used).position(|range| {
            range.start == item.start
                && range.last == item.last
                && wants_map(range)
                && range.backing.is_none_or(|backing| backing.notifier == item.notifier)
        });
        let Some(index) = wanted else {
            continue;
        };
        if stale(item.notifier, faulted.seq) {
            result = Err(Error::Again);
            continue;
        }
        if let Pages::Mixed { first_run } = faulted.pages {
            item.faulted = None;
            match split_mixed(kfd, process, &bound, index, item, first_run) {
                Ok(unmapped) => {
                    replaced |= unmapped;
                    rescan = Some(rescan.map_or(item.start, |start| start.min(item.start)));
                }
                Err(error) => result = Err(error),
            }
            continue;
        }
        let mut flags = table[index].map_flags();
        if !faulted.writable {
            flags &= !VM_PAGE_WRITEABLE;
        }
        let old = table[index].backing;

        let backing = match adopt(kfd, &bound, item, faulted) {
            Ok(backing) => backing,
            Err(error) => {
                result = Err(error);
                continue;
            }
        };
        item.faulted = None;

        // Hold hmm_rwsem for read while re-checking stale() and writing the new GPU PTEs
        // so no concurrent MMU invalidation can free the pages before PTEs are installed.
        let mut unmapped_old = false;
        let mapped = with_memory(bound.index, |state| {
            let _hmm = super::HmmReadGuard::lock(bound.index);
            if stale(item.notifier, faulted.seq) {
                return Err(Error::Again);
            }
            if let Some(old) = old {
                gpu_unmap_locked(state, bound.file, item.start, item.pages(), old);
                unmapped_old = true;
            }
            gpu_map_locked(state, bound.file, item.start, item.pages(), &backing, flags)
        })
        .ok_or(Error::NoDevice)
        .and_then(|mapped| mapped);

        // Flush GPU TLBs BEFORE releasing the old backing so no active queue can still
        // translate stale TLB entries into freed/unmapped pages.
        let mut flushed = true;
        if unmapped_old {
            flushed = flush_user_tlbs(bound.index);
            if let Some(old) = old {
                release_buffer(&bound, old);
            }
            replaced = true;
        }

        let Some(table) = kfd.svm[process.slot].as_mut() else {
            release_buffer(&bound, backing);
            break;
        };
        let range = &mut table[index];
        match mapped {
            Ok(()) => {
                range.backing = Some(backing);
                range.mapped = true;
                range.needs_map = !flushed;
                item.new_notifier = false;
                if !flushed {
                    result = Err(Error::Busy);
                }
            }
            Err(Error::Again) if !unmapped_old => {
                release_buffer(&bound, backing);
                result = Err(Error::Again);
            }
            Err(error) => {
                result = Err(error);
                release_buffer(&bound, backing);
                if old.is_some() {
                    // The range lost its mapping; its notifier goes with it.
                    // SAFETY: the notifier belonged to the range alone.
                    unsafe { slate_xtx_bridge_kfd_svm_notifier_retire(item.notifier) };
                }
                range.backing = None;
                range.mapped = false;
            }
        }
    }
    if replaced {
        let _ = flush_user_tlbs(bound.index);
    }
    Installed { result, rescan }
}

/// svm_range_split by residency: a range whose pages are partly in VRAM and partly in
/// system memory is cut where its first run ends, any mapping it had going first; each
/// piece is mapped on its own (upstream maps such a range page by page). Returns
/// whether a mapping went. A first run that no longer fits leaves it for another pass.
fn split_mixed(
    kfd: &mut KfdState,
    process: ProcessRef,
    bound: &Bound,
    index: usize,
    item: &ToMap,
    first_run: u64,
) -> Result<bool> {
    if first_run == 0 || first_run >= item.pages() {
        return Err(Error::Again);
    }
    let table = kfd.svm[process.slot].as_mut().ok_or(Error::NoProcess)?;
    let range = table[index];
    let unmapped = range.backing.is_some();
    if let Some(backing) = range.backing {
        unmap_range(bound, &range, backing);
        table[index].backing = None;
        table[index].mapped = false;
        table[index].needs_map = true;
    }
    SvmTable { ranges: table }.split_at(item.start + first_run)?;
    Ok(unmapped)
}

/// What will map a faulted range: system pages adopted as a buffer of the render-node
/// file, or a reference on the SVM VRAM buffer it lies in.
#[inline(never)]
fn adopt(kfd: &KfdState, bound: &Bound, item: &ToMap, faulted: Faulted) -> Result<SvmBacking> {
    let (notifier, seq) = (item.notifier, faulted.seq);
    match faulted.pages {
        Pages::System(pages) => {
            let (bo, gem_handle) = adopt_pinned(bound, pages)?;
            Ok(SvmBacking { bo, gem_handle, notifier, seq, vram: None })
        }
        Pages::Mixed { .. } => Err(Error::InvalidArgument),
        Pages::Vram { slot, first } => {
            let buffer = migrate::buffer(kfd, bound.index, slot).ok_or(Error::NoEntry)?;
            if first.checked_add(item.pages()).is_none_or(|end| end > buffer.pages) {
                return Err(Error::InvalidArgument);
            }
            migrate::get(bound.index, slot);
            let vram = Some(SvmVram { slot, first_page: first });
            Ok(SvmBacking { bo: buffer.bo, gem_handle: 0, notifier, seq, vram })
        }
    }
}

/// Maps a backing at the range's address under an already-held memory lock.
fn gpu_map_locked(
    state: &mut crate::memory::MemoryState,
    file: FileId,
    start: u64,
    pages: u64,
    backing: &SvmBacking,
    flags: u32,
) -> Result<()> {
    let va = start << svm::PAGE_SHIFT;
    let bo = backing.bo;
    match backing.vram {
        None => state.manager.kfd_map(&mut state.bridge, &mut state.fences, file, bo, va, flags),
        Some(vram) => {
            let (offset, size) = (vram.first_page << svm::PAGE_SHIFT, pages << svm::PAGE_SHIFT);
            state.manager.kfd_map_range(&mut state.bridge, &mut state.fences, file, bo, va, offset, size, flags)
        }
    }
}

/// Unmaps a backing from the GPU at the range's address under an already-held memory lock.
fn gpu_unmap_locked(
    state: &mut crate::memory::MemoryState,
    file: FileId,
    start: u64,
    pages: u64,
    backing: SvmBacking,
) {
    let va = start << svm::PAGE_SHIFT;
    let bo = backing.bo;
    let _ = match backing.vram {
        None => state.manager.kfd_unmap(&mut state.bridge, &mut state.fences, file, bo, va),
        Some(vram) => {
            let (offset, size) = (vram.first_page << svm::PAGE_SHIFT, pages << svm::PAGE_SHIFT);
            state.manager.kfd_unmap_range(&mut state.bridge, &mut state.fences, file, bo, va, offset, size)
        }
    };
}

/// Unmaps a backing from the GPU at the range's address.
#[inline(never)]
fn gpu_unmap(bound: &Bound, start: u64, pages: u64, backing: SvmBacking) {
    let _ = with_memory(bound.index, |state| gpu_unmap_locked(state, bound.file, start, pages, backing));
}

/// Lets go of a backing's buffer (its notifier stays): a system-pages buffer's handle
/// closes, which frees it; a VRAM buffer loses one reference.
fn release_buffer(bound: &Bound, backing: SvmBacking) {
    match backing.vram {
        None => {
            // SAFETY: the process's render-node file holds the handle.
            let _ = unsafe { slate_xtx_bridge_kfd_handle_delete(bound.drm_file, backing.gem_handle) };
        }
        Some(vram) => migrate::put(bound.index, vram.slot),
    }
}

/// The mapped ranges overlapping start..=last give up their backing (svm_range_unmap
/// from the GPU before a split or an attribute change).
fn release_span(kfd: &mut KfdState, process: ProcessRef, bound: &Bound, start: u64, last: u64) {
    let Some(table) = kfd.svm[process.slot].as_mut() else {
        return;
    };
    for index in 0..table.len() {
        if !table[index].used {
            break;
        }
        let range = table[index];
        if range.start > last || range.last < start {
            continue;
        }
        if let Some(backing) = range.backing {
            unmap_range(bound, &range, backing);
            table[index].backing = None;
            table[index].mapped = false;
            table[index].needs_map = true;
        }
    }
}

/// One range's backing: unmapped at the range's address, GPU TLBs flushed before its
/// buffer is released, and its notifier removed.
fn unmap_range(bound: &Bound, range: &SvmRange, backing: SvmBacking) {
    gpu_unmap(bound, range.start, range.pages(), backing);
    let _ = flush_user_tlbs(bound.index);
    release_buffer(bound, backing);
    // SAFETY: the notifier belongs to this backing alone.
    unsafe { slate_xtx_bridge_kfd_svm_notifier_retire(backing.notifier) };
}

/// The munmap work's report (svm_range_unmap_from_cpu): the range this notifier
/// watched loses its mapping, the unmapped pages leave the table (splitting the range),
/// and what is left is mapped again by the resume work before the queues return (the
/// invalidation already took them off).
pub(super) fn unmapped(owner: u64, notifier: u64, start: u64, last: u64) {
    let Some((slot, generation)) = decode_handle(owner) else {
        return;
    };
    let process = ProcessRef { slot, generation };

    let remap = with_kfd(|kfd| -> Option<(usize, FileId)> {
        kfd.processes.get(slot, generation)?;
        let bound = process.bound_any(kfd).ok()?;
        let table = kfd.svm[slot].as_mut()?;
        let mut view = SvmTable { ranges: table };
        let index = view.by_notifier(notifier)?;
        let range = view.ranges[index];
        if let Some(backing) = range.backing {
            unmap_range(&bound, &range, backing);
        }
        view.ranges[index].backing = None;
        view.ranges[index].mapped = false;
        view.ranges[index].needs_map = true;

        let (low, high) = (start.max(range.start), last.min(range.last));
        if view.unmap_from_cpu(low, high).is_err() {
            // No room to split: the whole range goes.
            view.remove_at(index);
        }

        // svm_range_unmap_from_gpus's SMI line.
        let tgid = kfd.processes.processes[slot].tgid;
        let ns = KernelUser.monotonic_ns();
        let trigger = smi::UNMAP_TRIGGER_UNMAP_FROM_CPU;
        let line = smi::unmap_from_gpu(ns, tgid as u32, low, high - low + 1, bound.gpu_id, trigger);
        super::smi_emit(tgid, &line);
        Some((bound.index, bound.file))
    });

    if let Some((index, file)) = remap {
        crate::userq::svm_remap_requested(index, file);
    }
}

/// Teardown with the device up: every mapped range is unmapped and released.
pub(super) fn release_locked(kfd: &mut KfdState, slot: usize) {
    let generation = kfd.processes.processes[slot].generation;
    let process = ProcessRef { slot, generation };
    if let Ok(bound) = process.bound_any(kfd) {
        if let Some(table) = kfd.svm[slot].as_mut() {
            for range in table.iter_mut().take_while(|range| range.used) {
                if let Some(backing) = range.backing.take() {
                    unmap_range(&bound, range, backing);
                }
            }
        }
    }
    // Backings unmapped above were taken, so only unmapped ranges' notifiers are left.
    forget_locked(kfd, slot);
}

/// Remove's teardown: only the notifiers go (userq and memory detach free the rest).
pub(super) fn forget_locked(kfd: &mut KfdState, slot: usize) {
    if let Some(table) = kfd.svm[slot].take() {
        for range in table.iter().take_while(|range| range.used) {
            if let Some(backing) = range.backing {
                // SAFETY: the notifier belongs to this range alone.
                unsafe { slate_xtx_bridge_kfd_svm_notifier_retire(backing.notifier) };
            }
        }
    }
}
