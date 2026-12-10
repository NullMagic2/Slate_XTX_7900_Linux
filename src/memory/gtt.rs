//! Module: slate_xtx::memory::gtt
//! Purpose: the GTT manager: system-memory budget, GART address space and binding.
//! Created: 2026-12-09
//! Ported from: amdgpu_gtt_mgr.c (budget and GART range), amdgpu_gart.c (amdgpu_gart_bind,
//! unbind, invalidate_tlb) and amdgpu_ttm.c amdgpu_ttm_alloc_gart, Linux 7.4-rc6.
//! Architecture: placement.rs charges GTT buffers against the budget here. Only buffers
//! the GPU reaches through the GART aperture (kernel users) are bound; user buffers are
//! reached through their own VM PTEs, as upstream. Entries are written by CPU through
//! BAR 0 into the GART table gmc11 reserved, then HDP and the VMID 0 TLB are flushed.

use core::ops::DerefMut;

use crate::error::{Error, Result};
use crate::ip::gmc11::{GART_ENTRY_BYTES, GPU_PAGE_SIZE, PTE_ADDR_MASK};
use crate::memory::bridge::{write_entries, MemoryBridge, SystemPages};
use crate::memory::buddy::{Buddy, Direction};
use crate::memory::pte::gart_entry;

/// Entries resolved and written per batch, bounded so the stack stays small.
const BIND_BATCH: usize = 64;

/// The GTT budget defaults to half of system RAM (ttm_tt_pages_limit).
pub const GTT_DEFAULT_RAM_DIVISOR: u64 = 2;

/// GART pages a binding occupies, starting at first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct GartRange {
    pub first: u64,
    pub pages: u64,
}

/// Where the GART lives: its MC window, the table in VRAM and the dummy page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GartLayout {
    pub gart_start: u64,
    pub gart_pages: u64,
    /// VRAM byte offset of the GART table.
    pub table_offset: u64,
    /// Bus address of the dummy page unused entries point at.
    pub dummy_page: u64,
}

/// The GTT manager of one device.
pub struct GttManager<W: DerefMut<Target = [u64]>> {
    space: Buddy<W>,
    layout: GartLayout,
    limit_pages: u64,
    used_pages: u64,
}

impl<W: DerefMut<Target = [u64]>> GttManager<W> {
    pub fn storage_words(gart_pages: u64) -> usize {
        Buddy::<W>::storage_words(gart_pages)
    }

    /// Creates the manager; limit_bytes is the GTT budget (half of RAM by default).
    #[inline(never)]
    pub fn new(words: W, layout: GartLayout, limit_bytes: u64) -> Result<Self> {
        Ok(GttManager {
            space: Buddy::new(words, layout.gart_pages)?,
            layout,
            limit_pages: limit_bytes / GPU_PAGE_SIZE,
            used_pages: 0,
        })
    }

    pub fn limit_pages(&self) -> u64 {
        self.limit_pages
    }

    pub fn used_pages(&self) -> u64 {
        self.used_pages
    }

    pub fn gart_free_pages(&self) -> u64 {
        self.space.free_pages()
    }

    /// Charges pages to the budget (amdgpu_gtt_mgr_new's usage check).
    pub fn charge(&mut self, pages: u64) -> Result<()> {
        let used = self.used_pages.checked_add(pages).ok_or(Error::OutOfMemory)?;

        if used > self.limit_pages {
            return Err(Error::OutOfMemory);
        }

        self.used_pages = used;

        Ok(())
    }

    pub fn uncharge(&mut self, pages: u64) {
        self.used_pages = self.used_pages.saturating_sub(pages);
    }

    /// MC address of a bound range, as kernel users program it.
    pub fn gpu_address(&self, range: &GartRange) -> u64 {
        self.layout.gart_start + range.first * GPU_PAGE_SIZE
    }

    /// Binds pages into a fresh GART range (amdgpu_ttm_alloc_gart then amdgpu_gart_bind).
    pub fn bind<B: MemoryBridge>(&mut self, bridge: &mut B, pages: &SystemPages, cached: bool) -> Result<GartRange> {
        let count = pages.count();
        let first = self.space.alloc_contiguous(count, 0, 0, self.layout.gart_pages, Direction::BottomUp);
        let range = GartRange { first: first.ok_or(Error::OutOfMemory)?, pages: count };

        if let Err(error) = self.write_range(bridge, &range, pages, cached) {
            let _ = self.clear(bridge, &range);
            self.space.free_range(range.first, range.pages);
            return Err(error);
        }

        Ok(range)
    }

    /// Writes a bound range's entries again after VRAM lost the GART table
    /// (amdgpu_gtt_mgr_recover); the range and its pages stay as they were.
    pub fn rewrite<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        range: &GartRange,
        pages: &SystemPages,
        cached: bool,
    ) -> Result<()> {
        self.write_range(bridge, range, pages, cached)
    }

    fn write_range<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        range: &GartRange,
        pages: &SystemPages,
        cached: bool,
    ) -> Result<()> {
        let mut addresses = [0u64; BIND_BATCH];
        let mut done = 0;

        while done < range.pages {
            let batch = (range.pages - done).min(BIND_BATCH as u64) as usize;
            pages.bus_addresses(bridge, done, &mut addresses[..batch])?;

            for address in addresses[..batch].iter_mut() {
                *address = gart_entry(*address, cached);
            }

            let offset = self.layout.table_offset + (range.first + done) * GART_ENTRY_BYTES;
            write_entries(bridge, offset, &addresses[..batch])?;
            done += batch as u64;
        }

        self.flush(bridge)
    }

    /// Points a range back at the dummy page, as amdgpu_gart_unbind does.
    fn clear<B: MemoryBridge>(&mut self, bridge: &mut B, range: &GartRange) -> Result<()> {
        let offset = self.layout.table_offset + range.first * GART_ENTRY_BYTES;
        bridge.vram_fill64(offset, self.layout.dummy_page & PTE_ADDR_MASK, range.pages)?;

        self.flush(bridge)
    }

    /// HDP first so the walker sees the new entries, then the VMID 0 TLB
    /// (amdgpu_gart_invalidate_tlb).
    fn flush<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<()> {
        bridge.flush_hdp()?;
        bridge.flush_gart_tlb()
    }

    /// Unbinds a range and returns its GART space; entries are cleared even when a
    /// flush fails, so no stale translation points at freed pages.
    pub fn unbind<B: MemoryBridge>(&mut self, bridge: &mut B, range: &mut GartRange) -> Result<()> {
        if range.pages == 0 {
            return Ok(());
        }

        let result = self.clear(bridge, range);
        self.space.free_range(range.first, range.pages);
        *range = GartRange::default();

        result
    }
}
