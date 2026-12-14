//! Module: slate_xtx::memory::prime
//! Purpose: dma-buf sharing: pinning exported buffers in GTT and adopting imported ones.
//! Created: 2026-12-09
//! Ported from: amdgpu_dma_buf.c (amdgpu_dma_buf_pin, unpin, map, and
//! amdgpu_dma_buf_create_obj for imports), Linux 7.4-rc6.
//! Architecture: kernel/memory_bridge.c implements the GEM object pin, unpin and
//! get_sg_table callbacks and the driver's import hook; kernel/memory.rs routes them
//! here under the memory lock. An importer that can reach our BAR over PCIe peer-to-peer
//! (the bridge checks pci_p2pdma_distance) gets a CPU-visible VRAM buffer pinned where it
//! is and an sg table of BAR addresses (amdgpu_vram_mgr_alloc_sgt); every other importer
//! gets the buffer pinned in GTT, as upstream does without P2P.

use crate::error::{Error, Result};
use crate::memory::bo::{BoId, BoRecord, BoState, Domain, DOMAIN_GTT};
use crate::memory::bridge::{GemObject, MemoryBridge, SystemPages};
use crate::memory::fences::FenceOps;
use crate::memory::manager::{MemoryManager, MemoryStorage};
use crate::memory::vram::VRAM_PAGE_SHIFT;

impl<S: MemoryStorage> MemoryManager<S> {
    /// Pins a buffer in GTT for a dma-buf attachment (amdgpu_dma_buf_pin): it moves
    /// there first when needed and then stays until unpinned.
    pub fn pin_for_export<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> Result<()> {
        let record = self.record(id)?;

        if record.state != BoState::Live {
            return Err(Error::NoEntry);
        }

        if record.domain != Domain::Gtt && !record.is_pinned() {
            self.move_to(bridge, fences, id, Domain::Gtt)?;
        }

        let record = self.record_mut(id)?;

        if record.domain != Domain::Gtt {
            return Err(Error::Busy);
        }

        record.pins += 1;

        Ok(())
    }

    /// pin_for_export for a peer-to-peer importer (amdgpu_dma_buf_pin with
    /// attach->peer2peer): a buffer in CPU-visible VRAM is pinned in place, since the
    /// peer reads it through our BAR; anything else falls back to GTT.
    pub fn pin_for_peer_export<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> Result<()> {
        let record = self.record(id)?;

        if record.state != BoState::Live {
            return Err(Error::NoEntry);
        }

        if record.domain == Domain::Vram && !record.imported && self.vram.is_visible(&record.vram) {
            self.record_mut(id)?.pins += 1;
            return Ok(());
        }

        self.pin_for_export(bridge, fences, id)
    }

    /// The VRAM run holding page of an exported buffer pinned in VRAM, as (BAR offset,
    /// pages left in the run); None when the buffer is in GTT and goes by its pages.
    pub fn export_vram_run(&self, id: BoId, page: u64) -> Result<Option<(u64, u64)>> {
        let record = self.record(id)?;

        if record.pins == 0 || record.imported {
            return Err(Error::InvalidArgument);
        }

        match record.domain {
            Domain::Vram => {
                let (vram_page, left) = self.vram.page_at(&record.vram, page).ok_or(Error::InvalidArgument)?;
                Ok(Some((vram_page << VRAM_PAGE_SHIFT, left)))
            }
            Domain::Gtt => Ok(None),
            _ => Err(Error::InvalidArgument),
        }
    }

    /// Ends one export pin (amdgpu_dma_buf_unpin).
    pub fn unpin_export(&mut self, id: BoId) {
        if let Ok(record) = self.record_mut(id) {
            record.pins = record.pins.saturating_sub(1);
        }
    }

    /// The page array of a pinned GTT buffer, for the exporter's sg table.
    pub fn export_pages(&self, id: BoId) -> Result<u64> {
        let record = self.record(id)?;

        // Re-exporting an import hands out the original dma-buf; its pages are not ours.
        if record.domain != Domain::Gtt || record.pins == 0 || record.imported {
            return Err(Error::InvalidArgument);
        }

        record.pages.as_ref().map(SystemPages::handle).ok_or(Error::InvalidArgument)
    }

    /// Adopts a buffer imported from another device (amdgpu_dma_buf_create_obj): the
    /// bridge built the GEM object and a page array of the attachment's bus addresses.
    /// It is a GTT buffer that never moves and is charged to the GTT budget unless
    /// `create::PREEMPTIBLE` (KFD USERPTR/SVM HMM pages, `AMDGPU_PL_PREEMPT`).
    pub fn import<B: MemoryBridge>(&mut self, bridge: &mut B, gem: u64, pages: u64, size: u64) -> Result<BoId> {
        self.import_with_flags(bridge, gem, pages, size, 0)
    }

    pub fn import_with_flags<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        gem: u64,
        pages: u64,
        size: u64,
        flags: u64,
    ) -> Result<BoId> {
        let page_count = size >> VRAM_PAGE_SHIFT;
        let charge_gtt = flags & crate::memory::bo::create::PREEMPTIBLE == 0;

        crate::owners::require_admission()?;
        if charge_gtt {
            self.gtt.charge(page_count)?;
        }

        let id = match self.take_slot() {
            Ok(id) => id,
            Err(error) => {
                if charge_gtt {
                    self.gtt.uncharge(page_count);
                }
                return Err(error);
            }
        };

        let gem = GemObject::adopt(bridge, gem);
        let pages = SystemPages::adopt(bridge, pages, page_count);

        self.bos[id.slot as usize] = BoRecord {
            generation: id.generation,
            state: BoState::Live,
            gem: Some(gem),
            pages: Some(pages),
            domain: Domain::Gtt,
            size,
            preferred: DOMAIN_GTT,
            allowed: DOMAIN_GTT,
            flags,
            pins: 1,
            imported: true,
            ..BoRecord::default()
        };
        self.touch(id);

        Ok(id)
    }
}
