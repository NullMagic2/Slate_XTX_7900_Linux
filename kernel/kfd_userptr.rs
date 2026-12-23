//! Module: slate_xtx_kernel::kfd::userptr
//! Purpose: KFD userptr buffers (KF08) through HMM: the pages are faulted in unpinned
//! under an MMU interval notifier, an invalidation takes the process's queues off, and
//! the resume work faults the changed buffers again before the queues come back.
//! Created: 2026-12-10
//! Ported from: amdgpu_amdkfd_gpuvm.c (init_user_pages, amdgpu_amdkfd_evict_userptr,
//! update_invalid_user_pages, validate_invalid_user_pages), amdgpu_hmm.c
//! (amdgpu_hmm_register, amdgpu_hmm_invalidate_hsa), amdgpu_ttm.c, Linux 7.4-rc6.
//! Architecture: a child of kernel/kfd.rs sharing the SVM notifier of kernel/kfd_bridge.c
//! and its stale bit in kernel/userq.rs. Faults take mmap_lock with no driver lock held.

use slate_xtx::error::{Error, Result};
use slate_xtx::kfd::svm::PAGE_SHIFT;
use slate_xtx::memory::bo::BoId;
use slate_xtx::uapi::file::FileId;
use slate_xtx::uapi::kfd::alloc_flags;

use super::{flush_user_tlbs, status, with_kfd, Bound, KfdHmm, KfdState, Pinned, ProcessRef};
use crate::memory::with_memory;
use crate::{
    slate_xtx_bridge_kfd_svm_notifier_insert, slate_xtx_bridge_kfd_svm_notifier_remove,
    slate_xtx_bridge_kfd_svm_notifier_retire, slate_xtx_bridge_kfd_svm_stale, slate_xtx_bridge_kfd_userptr_get,
};

/// The notifier owner of a userptr buffer: no SVM range, so a munmap report finds none.
const NO_SVM_OWNER: u64 = 0;

/// A new userptr buffer's pages, not yet adopted, with the notifier watching them and
/// the sequence they were faulted at.
#[derive(Clone, Copy)]
pub(super) struct UserPages {
    pub pinned: Pinned,
    pub notifier: u64,
    pub seq: u64,
}

impl UserPages {
    /// Gives back pages nobody adopted, and the notifier.
    pub fn abort(self) {
        self.pinned.abort();
        release(self.notifier);
    }
}

/// init_user_pages: a notifier over address..address+size of tgid's address space (0:
/// the caller's) that takes the bound file's queues off, then the pages through HMM
/// with a GEM object for the new buffer. No driver lock is held.
pub(super) fn get(bound: &Bound, drm: u64, tgid: u64, address: u64, size: u64) -> Result<UserPages> {
    let end = address.checked_add(size).filter(|_| size != 0).ok_or(Error::InvalidArgument)?;
    let (start, last) = (address >> PAGE_SHIFT, (end >> PAGE_SHIFT) - 1);
    let (device, file) = (bound.index as u32, bound.file.0);
    let mut notifier = 0;
    // SAFETY: registers on that address space; no driver lock is held.
    status(unsafe {
        slate_xtx_bridge_kfd_svm_notifier_insert(NO_SVM_OWNER, tgid, device, file, start, last, &mut notifier)
    })?;

    match fault(drm, tgid, notifier, address, size, true) {
        Ok(out) => Ok(UserPages { pinned: Pinned { gem: out.gem, pages: out.pages, size }, notifier, seq: out.seq }),
        Err(error) => {
            release(notifier);
            Err(error)
        }
    }
}

/// amdgpu_ttm_tt_get_user_pages through the notifier; with_gem also makes the buffer's
/// GEM object.
fn fault(drm: u64, tgid: u64, notifier: u64, address: u64, size: u64, with_gem: bool) -> Result<KfdHmm> {
    let mut out = KfdHmm::default();
    // SAFETY: faults through the live notifier; out is a local.
    status(unsafe { slate_xtx_bridge_kfd_userptr_get(drm, tgid, notifier, address, size, with_gem as u32, &mut out) })?;
    Ok(out)
}

/// The notifier of a userptr buffer goes with it (0: none), called outside slate_kfd_mutex.
pub(super) fn release(notifier: u64) {
    if notifier != 0 {
        // SAFETY: the notifier belonged to this buffer alone.
        unsafe { slate_xtx_bridge_kfd_svm_notifier_remove(notifier) };
    }
}

/// Retires a userptr buffer's notifier asynchronously when slate_kfd_mutex is held,
/// avoiding mmap_lock -> slate_kfd_mutex lock-order inversion.
pub(super) fn retire(notifier: u64) {
    if notifier != 0 {
        // SAFETY: the notifier belonged to this buffer alone.
        unsafe { slate_xtx_bridge_kfd_svm_notifier_retire(notifier) };
    }
}

/// Whether a buffer's pages may have changed since they were faulted at seq.
pub(super) fn stale(notifier: u64, seq: u64) -> bool {
    // SAFETY: the notifier is live while its allocation holds it.
    unsafe { slate_xtx_bridge_kfd_svm_stale(notifier, seq) != 0 }
}

/// Revalidates one userptr allocation before `map_memory` installs its PTEs.
#[inline(never)]
pub(super) fn revalidate_entry(process: ProcessRef, index: usize, entry_index: usize) -> Result<()> {
    let target = with_kfd(|kfd| {
        let entry_proc = kfd.processes.get(process.slot, process.generation)?;
        let drm = kfd.devices[index]?.drm;
        let table = kfd.allocations[process.slot].as_ref()?;
        let alloc = table.get(entry_index).filter(|e| e.used && e.flags & alloc_flags::USERPTR != 0 && e.notifier != 0)?;
        Some((
            entry_proc.tgid,
            drm,
            Invalid { index: entry_index, notifier: alloc.notifier, address: alloc.user_addr, size: alloc.size, bo: alloc.bo },
        ))
    });
    let Some((tgid, drm, invalid)) = target else {
        return Err(Error::InvalidArgument);
    };

    for _ in 0..4 {
        let out = fault(drm, tgid, invalid.notifier, invalid.address, invalid.size, false)?;
        if stale(invalid.notifier, out.seq) {
            drop_pages(out.pages);
            continue;
        }
        if with_kfd(|kfd| install(kfd, process, index, &invalid, Some(out))) {
            return Ok(());
        }
    }
    Err(Error::Busy)
}

/// One stale buffer: its allocation index, notifier, address, size and buffer.
#[derive(Clone, Copy)]
struct Invalid {
    index: usize,
    notifier: u64,
    address: u64,
    size: u64,
    bo: BoId,
}

/// amdgpu_amdkfd_restore_userptr_worker for one render-node file, before its queues return:
/// each changed buffer is faulted again with no lock held and its mappings rewritten; a
/// range that is gone (EFAULT) keeps invalid PTEs, as upstream. False asks for another try
/// (pages changed again, or a transient failure); the queues then stay off.
pub(super) fn revalidate(index: usize, file: FileId) -> bool {
    let target = with_kfd(|kfd| {
        let slot = kfd.processes.by_file(index, file)?;
        let entry = &kfd.processes.processes[slot];
        let drm = kfd.devices[index]?.drm;
        Some((ProcessRef { slot, generation: entry.generation }, entry.tgid, drm))
    });
    let Some((process, tgid, drm)) = target else {
        return true;
    };

    let mut cursor = 0;
    let mut done = true;
    while let Some(invalid) = with_kfd(|kfd| next_invalid(kfd, process, cursor)) {
        cursor = invalid.index + 1;
        let mut settled = false;
        for _ in 0..4 {
            let faulted = fault(drm, tgid, invalid.notifier, invalid.address, invalid.size, false);
            let pages = match faulted {
                Ok(out) => {
                    if stale(invalid.notifier, out.seq) {
                        drop_pages(out.pages);
                        continue;
                    }
                    Some(out)
                }
                Err(Error::Fault) => None,
                Err(_) => break,
            };
            if with_kfd(|kfd| install(kfd, process, index, &invalid, pages)) {
                settled = true;
                break;
            }
        }
        if !settled {
            done = false;
        }
    }
    done
}

/// The first userptr allocation from cursor on whose pages may have changed.
fn next_invalid(kfd: &mut KfdState, process: ProcessRef, cursor: usize) -> Option<Invalid> {
    kfd.processes.get(process.slot, process.generation)?;
    let table = kfd.allocations[process.slot].as_ref()?;
    table.iter().enumerate().skip(cursor).find_map(|(index, entry)| {
        let userptr = entry.used && entry.flags & alloc_flags::USERPTR != 0 && entry.notifier != 0;
        (userptr && stale(entry.notifier, entry.seq)).then_some(Invalid {
            index,
            notifier: entry.notifier,
            address: entry.user_addr,
            size: entry.size,
            bo: entry.bo,
        })
    })
}

/// The validate half under the KFD lock: the allocation must still be the one faulted.
/// Pages that changed again meanwhile are dropped and the buffer left invalid for the
/// next pass. Returns whether the buffer is settled.
fn install(kfd: &mut KfdState, process: ProcessRef, index: usize, invalid: &Invalid, pages: Option<KfdHmm>) -> bool {
    let entry = kfd
        .processes
        .get(process.slot, process.generation)
        .and_then(|_| kfd.allocations[process.slot].as_mut())
        .and_then(|table| table.get_mut(invalid.index))
        .filter(|entry| entry.used && entry.bo == invalid.bo && entry.notifier == invalid.notifier);
    let Some(entry) = entry else {
        if let Some(out) = pages {
            drop_pages(out.pages);
        }
        return true;
    };

    let mut handle = pages.map(|out| out.pages);
    let replaced = with_memory(index, |state| {
        let _hmm = super::HmmReadGuard::lock(index);
        if let Some(out) = pages {
            if stale(invalid.notifier, out.seq) {
                return Err(Error::Again);
            }
        }
        state.manager.kfd_replace_pages(&mut state.bridge, &mut state.fences, invalid.bo, handle.take())
    });
    if let Some(left) = handle {
        drop_pages(left);
    }
    let Some(Ok(old_pages)) = replaced else {
        return false;
    };
    let flushed = flush_user_tlbs(index);
    // Drop the old SystemPages (which calls dma_unmap_page) ONLY AFTER GPU TLBs have
    // been invalidated across all user VMIDs so no queue can DMA through stale entries.
    drop(old_pages);
    if !flushed {
        return false;
    }

    match pages {
        Some(out) => {
            entry.seq = out.seq;
            true
        }
        // The range is gone (-EFAULT): the buffer stays invalid until it is touched again.
        None => true,
    }
}

/// Pages the memory manager never adopted go back to the bridge (only unmapped).
fn drop_pages(handle: u64) {
    crate::memory_pool::release_pages(handle);
}
