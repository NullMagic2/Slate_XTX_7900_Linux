//! Module: slate_xtx::memory::userq
//! Purpose: what user queues need from the memory manager: pinned kernel pages, VA
//! checks, doorbell offsets, write-pointer addresses and reads, the seq64 mapping, and
//! validating a process's buffers before its queues are restored.
//! Created: 2026-12-09
//! Ported from: amdgpu_userq.c (input_va_validate, buffer_va_mapped, get_doorbell_index,
//! vm_validate_and_restore_queue), mes_userqueue.c create_wptr_mapping, amdgpu_seq64.c
//! map, amdgpu_userq_fence.c read_wptr and amdgpu_object.c bo_create_kernel, 7.4-rc6.
//! Architecture: kernel/userq.rs calls these under the memory lock before it takes the
//! device lock for userq::manager. Kernel pages are VRAM, not GTT as upstream: the CPU
//! writes MQDs through BAR 0 like every kernel ring's, and the page is charged to the
//! queue's process. Mappings and pins follow the buffer rules of manager.rs.

use crate::error::{Error, Result};
use crate::memory::bo::{create, BoId, BoState, Domain, DOMAIN_DOORBELL, DOMAIN_VRAM};
use crate::memory::bridge::MemoryBridge;
use crate::memory::fences::{FenceOps, Usage};
use crate::memory::manager::{MemoryManager, MemoryStorage};
use crate::memory::mappings::NIL;
use crate::memory::vm::{GPU_PAGE_SHIFT, VA_HOLE_MASK};
use crate::memory::vm_update::{VaOperation, VaRequest};
use crate::memory::vram::VRAM_PAGE_SHIFT;
use crate::submit::fence::FenceRef;
use crate::uapi::file::FileId;

/// Kernel pages are page aligned (amdgpu_bo_create_kernel with PAGE_SIZE alignment).
const KERNEL_PAGE_ALIGN: u64 = 4096;

/// A user queue's write pointer must sit in one buffer of at most a page
/// (mes_userq_create_wptr_mapping).
pub const WPTR_BO_MAX_BYTES: u64 = 4096;

impl<S: MemoryStorage> MemoryManager<S> {
    /// amdgpu_bo_create_kernel for a user queue: a zeroed, pinned, contiguous buffer in
    /// CPU-visible VRAM, charged to the file that asked. Returns (id, VRAM offset, MC).
    pub fn create_kernel_page<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        size: u64,
    ) -> Result<(BoId, u64, u64)> {
        let size = size.next_multiple_of(KERNEL_PAGE_ALIGN);
        let client = self.creating_client(file);
        let flags = create::CPU_ACCESS_REQUIRED | create::VRAM_CONTIGUOUS | create::VRAM_CLEARED;
        let id = self.create_object(bridge, fences, size, KERNEL_PAGE_ALIGN, DOMAIN_VRAM, flags, client)?;
        self.note_created(bridge, id);

        let bo = self.bo_ref(id)?;
        let placement = bo.placement();
        let visible = self.record(id).map(|record| self.vram.is_visible(&record.vram)).unwrap_or(false);

        let address = match (placement.domain, placement.contiguous, visible, bo.gpu_address()) {
            (Domain::Vram, true, true, Some(address)) => address,
            _ => {
                self.free_kernel_page(bridge, fences, id);
                return Err(Error::OutOfMemory);
            }
        };

        self.record_mut(id)?.pins += 1;
        bridge.vram_fill64(placement.offset, 0, size / 8)?;

        Ok((id, placement.offset, address))
    }

    /// amdgpu_bo_free_kernel: the pin goes and the buffer is released like a GEM object
    /// whose last handle closed.
    pub fn free_kernel_page<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F, id: BoId) {
        match self.record_mut(id) {
            Ok(record) if record.state == BoState::Live => record.pins = record.pins.saturating_sub(1),
            _ => return,
        }

        self.gem_released(bridge, fences, id);
    }

    /// amdgpu_userq_input_va_validate: the whole [va, va + size) lies in one mapping of
    /// the file's VM with a buffer behind it. Returns the masked VA and the buffer.
    pub fn userq_va_covered(&self, file: FileId, va: u64, size: u64) -> Result<(u64, BoId)> {
        if size == 0 {
            return Err(Error::InvalidArgument);
        }

        let start = va & VA_HOLE_MASK;
        let end = start.checked_add(size - 1).ok_or(Error::InvalidArgument)?;
        let root = self.file(file)?.vm.mappings;
        let index = self.mappings.find(root, start >> GPU_PAGE_SHIFT).ok_or(Error::InvalidArgument)?;
        let mapping = self.mappings.get(index);
        let bo = mapping.bo.ok_or(Error::InvalidArgument)?;

        if end >> GPU_PAGE_SHIFT > mapping.last {
            return Err(Error::InvalidArgument);
        }

        Ok((start, bo))
    }

    /// amdgpu_userq_buffer_va_mapped: some buffer is still mapped at va.
    pub fn userq_va_mapped(&self, file: FileId, va: u64) -> bool {
        let root = match self.file(file) {
            Ok(record) => record.vm.mappings,
            Err(_) => return false,
        };

        self.mappings
            .find(root, (va & VA_HOLE_MASK) >> GPU_PAGE_SHIFT)
            .is_some_and(|index| self.mappings.get(index).bo.is_some())
    }

    /// amdgpu_userq_get_doorbell_index: the buffer must have been created for the
    /// doorbell domain (pinning another would discard a shared buffer's contents), and
    /// the 64-bit doorbell at offset must lie inside it. Returns the absolute dword index.
    pub fn userq_doorbell_index<B: MemoryBridge>(
        &self,
        bridge: &mut B,
        file: FileId,
        handle: u32,
        offset: u32,
    ) -> Result<(BoId, u32)> {
        const DOORBELL_BYTES: u64 = 8;
        const DWORD_BYTES: u64 = 4;

        let bo = self.lookup(bridge, file, handle)?;
        if bo.preferred_domains() & DOMAIN_DOORBELL == 0 || bo.placement().domain != Domain::Doorbell {
            return Err(Error::InvalidArgument);
        }

        if offset as u64 * DOORBELL_BYTES + DOORBELL_BYTES > bo.size() {
            return Err(Error::InvalidArgument);
        }

        let index = (bo.placement().offset + offset as u64 * DOORBELL_BYTES) / DWORD_BYTES;
        Ok((bo.id, u32::try_from(index).map_err(|_| Error::InvalidArgument)?))
    }

    /// mes_userq_create_wptr_mapping: the buffer behind the write pointer, at most a
    /// page, is brought where the GPU reaches it by MC address (VRAM, or GTT bound in
    /// the GART) and that address is returned. It is not pinned: the process's eviction
    /// fence unmaps its queues before it moves, and restore asks again.
    pub fn userq_wptr_address<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> Result<u64> {
        if self.record(id)?.size > WPTR_BO_MAX_BYTES {
            return Err(Error::InvalidArgument);
        }

        self.place_for_queue(bridge, fences, id)?;
        if self.record(id)?.domain == Domain::Cpu {
            self.move_to(bridge, fences, id, Domain::Gtt)?;
        }
        if self.record(id)?.domain == Domain::Gtt {
            self.alloc_gart(bridge, id)?;
        }

        self.bo_ref(id)?.gpu_address().ok_or(Error::InvalidArgument)
    }

    /// amdgpu_ttm_alloc_gart: a GTT buffer's pages get a GART window, so kernel users
    /// (MES, the CP) can reach it by MC address. The window goes when the pages leave
    /// GTT or the buffer is freed (placement.rs release).
    pub fn alloc_gart<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId) -> Result<()> {
        let slot = id.slot as usize;
        let record = self.record(id)?;
        if record.domain != Domain::Gtt {
            return Err(Error::InvalidArgument);
        }
        if record.gart.pages != 0 {
            return Ok(());
        }
        let cached = record.cached();
        let pages = self.bos[slot].pages.as_ref().ok_or(Error::InvalidArgument)?;
        let window = self.gtt.bind(bridge, pages, cached)?;
        self.bos[slot].gart = window;
        Ok(())
    }

    /// amdgpu_amdkfd_map_gtt_bo_to_gart for a KFD queue's write pointer: the buffer goes
    /// to GTT and its GART address is returned. KFD's buffer is the queue's whole
    /// control block, so the one-page limit of DRM user queues does not apply.
    pub fn kfd_wptr_address<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> Result<u64> {
        if self.record(id)?.domain != Domain::Gtt {
            self.move_to(bridge, fences, id, Domain::Gtt)?;
        }
        self.alloc_gart(bridge, id)?;

        self.bo_ref(id)?.gpu_address().ok_or(Error::InvalidArgument)
    }

    /// The 64-bit value at a VA of the file's VM, read by the CPU from the buffer behind
    /// it (amdgpu_userq_fence_read_wptr): the write pointer SIGNAL fences against.
    pub fn userq_read_u64<B: MemoryBridge>(&self, bridge: &mut B, file: FileId, va: u64) -> Result<u64> {
        let start = va & VA_HOLE_MASK;
        let root = self.file(file)?.vm.mappings;
        let index = self.mappings.find(root, start >> GPU_PAGE_SHIFT).ok_or(Error::InvalidArgument)?;
        let mapping = self.mappings.get(index);
        let id = mapping.bo.ok_or(Error::InvalidArgument)?;
        let offset = mapping.offset + (start - (mapping.start << GPU_PAGE_SHIFT));
        let record = self.record(id)?;
        let mut bytes = [0u8; 8];

        if offset + bytes.len() as u64 > record.size {
            return Err(Error::InvalidArgument);
        }

        match record.domain {
            Domain::Vram => {
                let (page, _) =
                    self.vram.page_at(&record.vram, offset >> VRAM_PAGE_SHIFT).ok_or(Error::InvalidArgument)?;
                let within = offset & ((1 << VRAM_PAGE_SHIFT) - 1);
                bridge.vram_read((page << VRAM_PAGE_SHIFT) + within, &mut bytes)?;
            }
            Domain::Gtt | Domain::Cpu => {
                let pages = record.pages.as_ref().ok_or(Error::InvalidArgument)?;
                bridge.pages_read(pages.handle(), offset, &mut bytes)?;
            }
            _ => return Err(Error::InvalidArgument),
        }

        Ok(u64::from_le_bytes(bytes))
    }

    /// amdgpu_seq64_map: the device's seq64 page, read-only and uncached, at va in the
    /// file's VM (va already masked to the hole).
    pub fn userq_map_kernel_page<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        id: BoId,
        va: u64,
        flags: u32,
    ) -> Result<()> {
        let size = self.record(id)?.size;
        let request = VaRequest { operation: VaOperation::Map, bo: Some(id), va, offset: 0, size, flags };

        self.gem_va(bridge, fences, file, &request)
    }

    /// amdgpu_userq_vm_validate_and_restore_queue's validation: every buffer mapped in
    /// the file's VM is placed where the GPU reaches it again; moves rewrite the page
    /// tables. Unmapped VM_ALWAYS_VALID buffers wait for the next CS. Returns the PD address.
    pub fn userq_validate_vm<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
    ) -> Result<u64> {
        let root = self.file(file)?.vm.mappings;
        let mut index = self.mappings.first(root);

        while index != NIL {
            let next = self.mappings.successor(index);

            if let Some(id) = self.mappings.get(index).bo {
                let live = self.record(id).is_ok_and(|record| record.state == BoState::Live);
                let normal = self
                    .record(id)
                    .is_ok_and(|record| matches!(record.domain, Domain::Vram | Domain::Gtt | Domain::Cpu));

                if live && normal {
                    self.place_for_queue(bridge, fences, id)?;
                }
            }

            index = next;
        }

        Ok(self.file(file)?.vm.pd_address())
    }

    /// USERQ_SIGNAL publishes its fence in a buffer's fence set (dma_resv_add_fence
    /// with DMA_RESV_USAGE_READ or _WRITE), so CS, waits and moves see it.
    pub fn userq_attach_fence<F: FenceOps>(
        &mut self,
        fences: &mut F,
        id: BoId,
        fence: &FenceRef,
        usage: Usage,
    ) -> Result<()> {
        let record = self.record_mut(id)?;

        if record.state != BoState::Live {
            return Err(Error::NoEntry);
        }

        record.fences.add(fences, fence, usage)
    }

    /// vm_manager.max_pfn: VM size in GPU pages, for the seq64 VA and MES's VA range.
    pub fn max_pfn(&self) -> u64 {
        self.max_pfn
    }

    /// A buffer a user queue reads goes where the GPU reaches it: left alone in VRAM or
    /// GTT, else moved to its preferred domain, VRAM before GTT. It goes through move_to
    /// rather than validate_one, which the CS ioctl path needs inlined (stack budget).
    fn place_for_queue<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> Result<()> {
        let (domain, preferred) = {
            let record = self.record(id)?;
            (record.domain, record.preferred | record.allowed)
        };

        if matches!(domain, Domain::Vram | Domain::Gtt) {
            return Ok(());
        }

        let mut last = Err(Error::OutOfMemory);
        for target in [Domain::Vram, Domain::Gtt] {
            if preferred & target.bit() != 0 {
                last = self.move_to(bridge, fences, id, target);
                if last.is_ok() {
                    break;
                }
            }
        }

        last
    }
}
