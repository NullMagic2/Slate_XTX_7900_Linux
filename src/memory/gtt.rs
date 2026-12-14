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
use crate::memory::fences::FenceOps;
use crate::memory::buddy::{Buddy, Direction};
use crate::memory::pte::gart_entry;
use crate::reserve::protect::engine_copy;
use crate::submit::fence::FenceRef;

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

/// GART pages of the transfer window (64 MiB): copies between VRAM and system pages map
/// the system side through it piece by piece, as amdgpu_ttm_map_buffer does with its
/// AMDGPU_GTT_MAX_TRANSFER_SIZE windows, so a move never depends on free GART space or
/// on the buffer fitting the GART.
pub const TRANSFER_WINDOW_PAGES: u64 = 16384;

/// The GTT manager of one device.
pub struct GttManager<W: DerefMut<Target = [u64]>> {
    space: Buddy<W>,
    layout: GartLayout,
    /// The transfer window: the GART pages above the ones space hands out.
    transfer: GartRange,
    /// High-water page count written in the transfer window since last unmap.
    transfer_mapped: u64,
    limit_pages: u64,
    used_pages: u64,
    desktop_pages: u64,
    shared_gui: u64,
    desktop_used: u64,
}

impl<W: DerefMut<Target = [u64]>> GttManager<W> {
    pub fn storage_words(gart_pages: u64) -> usize {
        Buddy::<W>::storage_words(gart_pages)
    }

    /// Creates the manager; limit_bytes is the GTT budget (half of RAM by default).
    #[inline(never)]
    pub fn new(words: W, layout: GartLayout, limit_bytes: u64) -> Result<Self> {
        // The window is the top of the GART, outside the space bindings come from. A
        // small GART (the unit-test models) gives up a quarter at most.
        let pages = TRANSFER_WINDOW_PAGES.min(layout.gart_pages / 4);
        let first = layout.gart_pages - pages;

        Ok(GttManager {
            space: Buddy::new(words, first)?,
            layout,
            transfer: GartRange { first, pages },
            transfer_mapped: 0,
            limit_pages: limit_bytes / GPU_PAGE_SIZE,
            used_pages: 0,
            desktop_pages: 0,
            shared_gui: 0,
            desktop_used: 0,
        })
    }

    /// Pages the transfer window maps at once.
    pub fn transfer_pages(&self) -> u64 {
        self.transfer.pages
    }

    /// Points the transfer window at count pages of pages from page first; returns the
    /// window's MC address. The caller waits for its copies before mapping the next piece.
    pub fn map_transfer<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        pages: &SystemPages,
        first: u64,
        count: u64,
        cached: bool,
    ) -> Result<u64> {
        if count > self.transfer.pages || first.checked_add(count).is_none_or(|end| end > pages.count()) {
            return Err(Error::InvalidArgument);
        }

        self.write_pages(bridge, self.transfer.first, pages, first, count, cached)?;
        self.transfer_mapped = self.transfer_mapped.max(count);
        self.flush(bridge)?;

        Ok(self.layout.gart_start + self.transfer.first * GPU_PAGE_SIZE)
    }

    /// Points the mapped portion of the transfer window back at the dummy page once done.
    pub fn unmap_transfer<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<()> {
        let pages = core::mem::take(&mut self.transfer_mapped);
        if pages == 0 {
            return Ok(());
        }
        let window = GartRange { first: self.transfer.first, pages };

        self.clear(bridge, &window)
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
        self.charge_for(pages, false)
    }

    pub(crate) fn reserve_desktop(&mut self, pages: u64) {
        self.desktop_pages = pages.min(self.limit_pages);
    }

    /// Protect addressable RAM in the GTT budget, without pinning several
    /// GiB at boot. Live changes never evict an active client's buffers.
    pub(crate) fn set_shared_gui(&mut self, pages: u64) -> Result<()> {
        if pages > self.limit_pages / 2 {
            return Err(Error::NoSpace);
        }
        if pages > self.shared_gui && pages > self.limit_pages - (self.used_pages - self.desktop_used) {
            return Err(Error::Busy);
        }
        self.shared_gui = pages;
        Ok(())
    }

    pub fn shared_gui_pages(&self) -> u64 {
        self.shared_gui
    }

    pub fn desktop_used_pages(&self) -> u64 {
        self.desktop_used
    }

    pub(crate) fn limit_for(&self, desktop: bool) -> u64 {
        if desktop { self.limit_pages } else { self.limit_pages - self.desktop_pages.max(self.shared_gui) }
    }

    pub(crate) fn available_for(&self, desktop: bool) -> u64 {
        // Count RAM already in use by the desktop toward its own guarantee.
        let reserve = self.desktop_pages.max(self.shared_gui);
        let credit = if desktop { 0 } else { reserve.min(self.desktop_used) };
        self.limit_for(desktop).saturating_sub(self.used_pages - credit)
    }

    pub(crate) fn charge_for(&mut self, pages: u64, desktop: bool) -> Result<()> {
        if pages > self.available_for(desktop) {
            return Err(Error::OutOfMemory);
        }

        self.used_pages += pages;
        if desktop {
            self.desktop_used += pages;
        }

        Ok(())
    }

    pub(crate) fn uncharge_desktop(&mut self, pages: u64) {
        self.desktop_used -= pages;
        self.uncharge(pages);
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
        let first = self.space.alloc_contiguous(count, 0, 0, self.transfer.first, Direction::BottomUp);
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

    /// Writes the GART entries of count pages of pages, from page first, at GART page
    /// gart_first.
    fn write_pages<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        gart_first: u64,
        pages: &SystemPages,
        first: u64,
        count: u64,
        cached: bool,
    ) -> Result<()> {
        let mut addresses = [0u64; BIND_BATCH];
        let mut done = 0;

        while done < count {
            let batch = (count - done).min(BIND_BATCH as u64) as usize;
            pages.bus_addresses(bridge, first + done, &mut addresses[..batch])?;

            for address in addresses[..batch].iter_mut() {
                *address = gart_entry(*address, cached);
            }

            let offset = self.layout.table_offset + (gart_first + done) * GART_ENTRY_BYTES;
            write_entries(bridge, offset, &addresses[..batch])?;
            done += batch as u64;
        }

        Ok(())
    }

    fn write_range<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        range: &GartRange,
        pages: &SystemPages,
        cached: bool,
    ) -> Result<()> {
        self.write_pages(bridge, range.first, pages, 0, range.pages, cached)?;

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

/// One engine copy between VRAM and system pages, fed VRAM runs in buffer order. The
/// system side shows through the transfer window a piece at a time; the copies of a piece
/// are waited for before the window moves on, and finish waits for the last ones and
/// closes the window.
pub struct Transfer<'a> {
    pages: &'a SystemPages,
    vram_start: u64,
    to_vram: bool,
    cached: bool,
    background: bool,
    timeout_ms: u64,
    /// System pages whose copies are issued, and the piece the window shows now.
    done: u64,
    window_first: u64,
    window_end: u64,
    window_address: u64,
    last: Option<FenceRef>,
}

impl<'a> Transfer<'a> {
    pub fn new(
        pages: &'a SystemPages,
        vram_start: u64,
        to_vram: bool,
        cached: bool,
        background: bool,
        timeout_ms: u64,
    ) -> Transfer<'a> {
        Transfer {
            pages,
            vram_start,
            to_vram,
            cached,
            background,
            timeout_ms,
            done: 0,
            window_first: 0,
            window_end: 0,
            window_address: 0,
            last: None,
        }
    }

    /// Copies the next run VRAM pages, starting at VRAM page first, against the next
    /// system pages. Inlined: it sits on the deepest ioctl stack path.
    #[inline(always)]
    pub fn run<W: DerefMut<Target = [u64]>, B: MemoryBridge, F: FenceOps>(
        &mut self,
        gtt: &mut GttManager<W>,
        bridge: &mut B,
        fences: &mut F,
        mut first: u64,
        mut run: u64,
    ) -> Result<()> {
        while run > 0 {
            if self.done == self.window_end {
                // The engine must be done with the window before it shows other pages.
                if let Some(fence) = self.last.take() {
                    fences.wait(&fence, self.timeout_ms)?;
                }

                let count = self.pages.count().saturating_sub(self.done).min(gtt.transfer_pages());
                if count == 0 {
                    return Err(Error::InvalidArgument);
                }

                self.window_address = gtt.map_transfer(bridge, self.pages, self.done, count, self.cached)?;
                self.window_first = self.done;
                self.window_end = self.done + count;
            }

            let count = run.min(self.window_end - self.done);
            let system = self.window_address + (self.done - self.window_first) * GPU_PAGE_SIZE;
            let vram = self.vram_start + first * GPU_PAGE_SIZE;
            let (source, destination) = if self.to_vram { (system, vram) } else { (vram, system) };

            self.last = Some(engine_copy(bridge, self.background, source, destination, count * GPU_PAGE_SIZE)?);
            first += count;
            run -= count;
            self.done += count;
        }

        Ok(())
    }

    /// Waits for the copies still running and closes the window; issued is the result
    /// of the runs, returned unless a later step fails first.
    pub fn finish<W: DerefMut<Target = [u64]>, B: MemoryBridge, F: FenceOps>(
        self,
        gtt: &mut GttManager<W>,
        bridge: &mut B,
        fences: &mut F,
        issued: Result<()>,
    ) -> Result<()> {
        let waited = match self.last {
            Some(fence) => fences.wait(&fence, self.timeout_ms),
            None => Ok(()),
        };
        let unmapped = gtt.unmap_transfer(bridge);

        issued.and(waited).and(unmapped)
    }
}
