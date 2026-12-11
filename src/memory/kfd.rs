//! Module: slate_xtx::memory::kfd
//! Purpose: what KFD needs from the memory manager: allocations without domain
//! fallback, VA map and unmap, the exact-mapping check of queue buffers, CPU access to
//! a pinned event page, and the VRAM a compute process may still take.
//! Created: 2026-12-09
//! Ported from: amdgpu_amdkfd_gpuvm.c (alloc_memory_of_gpu, map and unmap, map to
//! kernel, get_available_memory) and kfd_queue.c (kfd_queue_buffer_get), Linux 7.4-rc6.
//! Architecture: kernel/kfd.rs calls these under the memory lock for the render-node
//! file a KFD process acquired; buffers are ordinary GEM objects of that file, so the
//! reserve ledger, eviction and teardown treat them like any other.

use crate::error::{Error, Result};
use crate::memory::bo::{create, BoId, BoState, Domain, DOMAIN_VRAM};
use crate::memory::bridge::{GemObject, MemoryBridge, PendingGem, SystemPages};
use crate::memory::fences::FenceOps;
use crate::memory::manager::{MemoryManager, MemoryStorage, MOVE_IDLE_WAIT_MS};
use crate::memory::vm::{GPU_PAGE_SHIFT, VA_HOLE_MASK};
use crate::memory::vm_update::{VaOperation, VaRequest};
use crate::memory::vram::VRAM_PAGE_SHIFT;
use crate::reserve::protect::engine_copy;
use crate::uapi::file::FileId;

/// KFD allocations are page aligned (amdgpu_bo_create with PAGE_SIZE alignment).
const KFD_ALIGNMENT: u64 = 4096;

impl<S: MemoryStorage> MemoryManager<S> {
    /// amdgpu_amdkfd_gpuvm_alloc_memory_of_gpu's buffer: one domain, no substitution
    /// (a VRAM request never lands in GTT), a GEM handle in the bound file for the
    /// render-node mmap, and its mmap offset. Returns (id, handle, mmap offset).
    pub fn kfd_create<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        size: u64,
        domain: u32,
        flags: u64,
    ) -> Result<(BoId, PendingGem, u64)> {
        let drm_file = self.file(file)?.drm_file;
        let client = self.creating_client(file);
        let size = size.next_multiple_of(KFD_ALIGNMENT);
        let id = self.create_object(bridge, fences, size, KFD_ALIGNMENT, domain, flags, client)?;
        self.note_created(bridge, id);

        let gem = self.record(id)?.gem.as_ref().map(GemObject::handle).ok_or(Error::NoDevice)?;
        let offset = match bridge.gem_mmap_offset(gem) {
            Ok(offset) => offset,
            Err(error) => {
                bridge.gem_put(gem);
                return Err(error);
            }
        };
        Ok((id, PendingGem::new(bridge, drm_file, gem), offset))
    }

    /// amdgpu_bo_mmap_offset for a KFD buffer: the render-node offset, which a VRAM
    /// buffer without CPU access has too (upstream returns it for every allocation, and
    /// CRIU records it to find the process's mappings of the buffer).
    pub fn kfd_mmap_offset<B: MemoryBridge>(&self, bridge: &mut B, id: BoId) -> Result<u64> {
        let gem = self.record(id)?.gem.as_ref().map(GemObject::handle).ok_or(Error::NoEntry)?;
        bridge.gem_mmap_offset(gem)
    }

    /// The process doorbell slice (kfd_alloc_process_doorbells) as a doorbell-domain
    /// buffer of the bound file. Returns (id, handle, first dword index on the BAR).
    pub fn kfd_create_doorbells<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        bytes: u64,
    ) -> Result<(BoId, PendingGem, u32)> {
        const DWORD_BYTES: u64 = 4;

        let (id, pending) = self.prepare_create_doorbell(bridge, file, bytes, 0)?;
        let first = self
            .bo_ref(id)
            .and_then(|bo| u32::try_from(bo.placement().offset / DWORD_BYTES).map_err(|_| Error::InvalidArgument));
        match first {
            Ok(first) => Ok((id, pending, first)),
            Err(error) => {
                pending.discard(bridge);
                Err(error)
            }
        }
    }

    /// amdgpu_vm_make_compute: drain earlier SDMA table writes before changing
    /// this VM's update method. Graphics and small-BAR VMs keep using SDMA.
    pub fn kfd_acquire_vm<B: MemoryBridge>(&mut self, bridge: &mut B, file: FileId) -> Result<()> {
        let visible = self.vram.visible_pages() == self.vram.total_pages();
        if visible && self.pt_last.is_some() {
            self.pt_commit(bridge)?;
        }
        self.file_mut(file)?.vm.cpu_update = visible;
        Ok(())
    }

    /// map_bo_to_gpuvm: the whole buffer at va with page flags.
    pub fn kfd_map<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        id: BoId,
        va: u64,
        flags: u32,
    ) -> Result<()> {
        let size = self.record(id)?.size;
        let request =
            VaRequest { operation: VaOperation::Map, bo: Some(id), va: va & VA_HOLE_MASK, offset: 0, size, flags };

        self.gem_va(bridge, fences, file, &request)
    }

    /// update_invalid_user_pages for a userptr buffer (an import reached through PTEs only):
    /// its pages become the ones HMM faulted again, or none when the range is gone (its PTEs
    /// go invalid; upstream leaves that to a GPU VM fault). Every mapping is rewritten
    /// before the old pages go back to the bridge.
    pub fn kfd_replace_pages<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        pages: Option<u64>,
    ) -> Result<()> {
        // Adopted first, so that the pages go back to the bridge on any failure.
        let count = self.record(id).map(|record| record.pages_count()).unwrap_or(0);
        let fresh = pages.map(|handle| SystemPages::adopt(bridge, handle, count));
        let record = self.record(id)?;
        if record.state != BoState::Live || !record.imported || record.gart.pages != 0 {
            return Err(Error::InvalidArgument);
        }
        let had = record.pages.is_some();
        let gem = record.gem.as_ref().map(GemObject::handle);

        match (had, fresh.is_some()) {
            (false, true) => self.gtt.charge(count)?,
            (true, false) => self.gtt.uncharge(count),
            _ => {}
        }
        if let Some(gem) = gem {
            bridge.gem_unmap_cpu(gem);
        }

        let record = self.record_mut(id)?;
        record.domain = if fresh.is_some() { Domain::Gtt } else { Domain::None };
        let old = core::mem::replace(&mut record.pages, fresh);
        record.moves += 1;
        let result = self.remap_bo(bridge, fences, id);
        drop(old);
        result
    }

    /// unmap_bo_from_gpuvm.
    pub fn kfd_unmap<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        id: BoId,
        va: u64,
    ) -> Result<()> {
        let size = self.record(id)?.size;
        let request =
            VaRequest { operation: VaOperation::Unmap, bo: Some(id), va: va & VA_HOLE_MASK, offset: 0, size, flags: 0 };

        self.gem_va(bridge, fences, file, &request)
    }

    /// kfd_queue_buffer_get: va starts a mapping of the file's VM and, when size is not
    /// zero, the mapping is exactly size bytes. Returns the buffer behind it.
    pub fn kfd_queue_buffer(&self, file: FileId, va: u64, size: u64) -> Result<BoId> {
        let start = (va & VA_HOLE_MASK) >> GPU_PAGE_SHIFT;
        let root = self.file(file)?.vm.mappings;
        let index = self.mappings.find(root, start).ok_or(Error::InvalidArgument)?;
        let mapping = self.mappings.get(index);
        let pages = size >> GPU_PAGE_SHIFT;

        if mapping.start != start || (pages != 0 && start + pages - 1 != mapping.last) {
            return Err(Error::InvalidArgument);
        }

        mapping.bo.ok_or(Error::InvalidArgument)
    }

    /// amdgpu_amdkfd_gpuvm_map_gtt_bo_to_kernel for the event page: the buffer must be
    /// GTT and is pinned there until kfd_unpin_kernel. Returns its size.
    pub fn kfd_pin_kernel(&mut self, id: BoId) -> Result<u64> {
        let record = self.record_mut(id)?;

        if record.state != BoState::Live || record.domain != Domain::Gtt || record.pages.is_none() {
            return Err(Error::InvalidArgument);
        }

        record.pins += 1;
        Ok(record.size)
    }

    pub fn kfd_unpin_kernel(&mut self, id: BoId) {
        if let Ok(record) = self.record_mut(id) {
            record.pins = record.pins.saturating_sub(1);
        }
    }

    /// Reads or writes 8 bytes at offset of a buffer by the CPU (VRAM through the BAR,
    /// GTT through its pages).
    pub fn kfd_access_u64<B: MemoryBridge>(
        &self,
        bridge: &mut B,
        id: BoId,
        offset: u64,
        write: Option<u64>,
    ) -> Result<u64> {
        let record = self.record(id)?;
        let mut bytes = write.unwrap_or(0).to_le_bytes();

        if offset + bytes.len() as u64 > record.size {
            return Err(Error::InvalidArgument);
        }

        match record.domain {
            Domain::Vram => {
                let (page, _) =
                    self.vram.page_at(&record.vram, offset >> VRAM_PAGE_SHIFT).ok_or(Error::InvalidArgument)?;
                let address = (page << VRAM_PAGE_SHIFT) + (offset & ((1 << VRAM_PAGE_SHIFT) - 1));
                match write {
                    Some(_) => bridge.vram_write(address, &bytes)?,
                    None => bridge.vram_read(address, &mut bytes)?,
                }
            }
            Domain::Gtt | Domain::Cpu => {
                let pages = record.pages.as_ref().ok_or(Error::InvalidArgument)?;
                match write {
                    Some(_) => bridge.pages_write(pages.handle(), offset, &bytes)?,
                    None => bridge.pages_read(pages.handle(), offset, &mut bytes)?,
                }
            }
            _ => return Err(Error::InvalidArgument),
        }

        Ok(u64::from_le_bytes(bytes))
    }

    /// amdgpu_amdkfd_get_available_memory with Slate's reserve: free ordinary VRAM less
    /// the protection other clients have not used yet, plus the file's own reservation.
    pub fn kfd_available_vram(&self, file: FileId) -> u64 {
        let (totals, own) = self.reserve_totals(Some(file));
        let free = self.ordinary_free_pages() << VRAM_PAGE_SHIFT;

        free.saturating_sub(totals.protected_unused.saturating_sub(own))
    }

    /// The VRAM KFD reports as the node's memory bank: all of it less what the ledger
    /// protects for the kernel, the desktop and reserving applications.
    pub fn kfd_local_vram(&self) -> u64 {
        let (totals, _) = self.reserve_totals(None);
        totals.vram_bytes.saturating_sub(totals.protected_total)
    }

    /// The domain a buffer lives in now, for GET_DMABUF_INFO and checks.
    pub fn kfd_domain(&self, id: BoId) -> Result<Domain> {
        Ok(self.record(id)?.domain)
    }
}

// ---- SVM VRAM migration (KF11)

impl<S: MemoryStorage> MemoryManager<S> {
    /// svm_range_vram_node_new: a pinned VRAM buffer an SVM range migrates into, charged
    /// to the process's file. It never falls back to GTT (a failed migration leaves the
    /// pages in system memory) and never moves, as the CPU's device-private pages name
    /// its VRAM pages. Freed with free_kernel_page.
    pub fn kfd_create_svm_vram<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        size: u64,
    ) -> Result<BoId> {
        let size = size.next_multiple_of(KFD_ALIGNMENT);
        let client = self.creating_client(file);
        let flags = create::NO_CPU_ACCESS | create::VRAM_WIPE_ON_RELEASE | create::VRAM_CLEARED;
        let id = self.create_object(bridge, fences, size, KFD_ALIGNMENT, DOMAIN_VRAM, flags, client)?;
        self.note_created(bridge, id);

        if self.record(id)?.domain != Domain::Vram {
            self.gem_released(bridge, fences, id);
            return Err(Error::NoSpace);
        }
        // migrate_vma leaves untouched pages in place. Their zeroes must
        // be visible before any device-private page can be published.
        if let Some(fence) = self.record(id)?.kernel_fence {
            if let Err(error) = fences.wait(&fence, MOVE_IDLE_WAIT_MS) {
                self.gem_released(bridge, fences, id);
                return Err(error);
            }
        }
        self.record_mut(id)?.pins += 1;
        Ok(id)
    }

    /// The VRAM page numbers (from the start of VRAM) of pages first.. of a VRAM buffer.
    pub fn kfd_vram_pages(&self, id: BoId, first: u64, out: &mut [u64]) -> Result<()> {
        let record = self.record(id)?;
        if record.domain != Domain::Vram {
            return Err(Error::InvalidArgument);
        }
        for (index, page) in out.iter_mut().enumerate() {
            let (vram_page, _) = self.vram.page_at(&record.vram, first + index as u64).ok_or(Error::InvalidArgument)?;
            *page = vram_page;
        }
        Ok(())
    }

    /// map_bo_to_gpuvm for part of a buffer: size bytes from offset, at va.
    #[allow(clippy::too_many_arguments)]
    pub fn kfd_map_range<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        id: BoId,
        va: u64,
        offset: u64,
        size: u64,
        flags: u32,
    ) -> Result<()> {
        let request =
            VaRequest { operation: VaOperation::Map, bo: Some(id), va: va & VA_HOLE_MASK, offset, size, flags };
        self.gem_va(bridge, fences, file, &request)
    }

    /// unmap_bo_from_gpuvm for part of a buffer mapped with kfd_map_range.
    #[allow(clippy::too_many_arguments)]
    pub fn kfd_unmap_range<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        id: BoId,
        va: u64,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        let request =
            VaRequest { operation: VaOperation::Unmap, bo: Some(id), va: va & VA_HOLE_MASK, offset, size, flags: 0 };
        self.gem_va(bridge, fences, file, &request)
    }

    /// svm_migrate_copy_memory_gart: system pages through a GART window to or from the
    /// VRAM pages vram_pages (one per system page), each run of consecutive VRAM pages
    /// in one copy, then the copies are waited for before the window closes.
    pub fn kfd_copy_vram_pages<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        vram_pages: &[u64],
        pages: &SystemPages,
        to_vram: bool,
    ) -> Result<()> {
        if !bridge.copy_engine_ready() || pages.count() != vram_pages.len() as u64 {
            return Err(Error::NoDevice);
        }

        let mut window = self.gtt.bind(bridge, pages, true)?;
        let gart = self.gtt.gpu_address(&window);
        let mut last = None;
        let mut index = 0;
        let mut issued = Ok(());

        while index < vram_pages.len() {
            let mut run = 1;
            while index + run < vram_pages.len() && vram_pages[index + run] == vram_pages[index] + run as u64 {
                run += 1;
            }
            let system = gart + ((index as u64) << VRAM_PAGE_SHIFT);
            let vram = self.vram_start + (vram_pages[index] << VRAM_PAGE_SHIFT);
            let bytes = (run as u64) << VRAM_PAGE_SHIFT;
            let (source, destination) = if to_vram { (system, vram) } else { (vram, system) };
            match engine_copy(bridge, false, source, destination, bytes) {
                Ok(fence) => last = Some(fence),
                Err(error) => {
                    issued = Err(error);
                    break;
                }
            }
            index += run;
        }

        // The window may only close once the engine is done with it.
        let waited = match last {
            Some(fence) => fences.wait(&fence, MOVE_IDLE_WAIT_MS),
            None => Ok(()),
        };
        let unbound = self.gtt.unbind(bridge, &mut window);
        issued.and(waited).and(unbound)
    }
}
