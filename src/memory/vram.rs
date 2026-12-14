//! Module: slate_xtx::memory::vram
//! Purpose: the VRAM manager: buddy placement of buffers, reserved ranges and usage.
//! Created: 2026-12-09
//! Ported from: amdgpu_vram_mgr.c (amdgpu_vram_mgr_new, _del, reserve_range, vis_size), 7.4-rc6.
//! Architecture: placement.rs asks it for VRAM placements and gets extent chains back;
//! the ranges probe already gave the kernel (memory::layout) are claimed at init and
//! never handed to buffers. It only does bookkeeping: clearing and copying are done by
//! the callers through MemoryHardware.

use core::ops::DerefMut;

use crate::error::{Error, Result};
use crate::memory::buddy::{ceil_order, floor_order, Buddy, Direction};
use crate::memory::extents::{Chain, Extent, ExtentArena};

/// VRAM is managed in 4 KiB pages, the GPU page size.
pub const VRAM_PAGE_SHIFT: u32 = 12;
pub const VRAM_PAGE_BYTES: u64 = 1 << VRAM_PAGE_SHIFT;

/// Non-contiguous buffers whose size is a multiple of 2 MiB get 2 MiB blocks, so the
/// VM can use 2 MiB fragments (pages_per_block in amdgpu_vram_mgr_new).
pub const PAGES_PER_BLOCK: u64 = (2 << 20) >> VRAM_PAGE_SHIFT;

/// VRAM kept back from user buffers for kernel needs (AMDGPU_VM_RESERVED_VRAM).
pub const VM_RESERVED_VRAM: u64 = 8 << 20;

/// What a VRAM placement asks for. Page bounds are [low, high); high 0 means the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramRequest {
    pub pages: u64,
    /// Start alignment in pages, a power of two (tbo->page_alignment, at least 1).
    pub alignment_pages: u64,
    /// VRAM_CONTIGUOUS asked for one run; required means fail rather than split.
    pub contiguous: bool,
    pub contiguous_required: bool,
    pub low: u64,
    pub high: u64,
    pub direction: Direction,
    /// Kernel buffers may use the VM_RESERVED_VRAM headroom.
    pub kernel: bool,
}

impl VramRequest {
    /// A plain request for pages anywhere, bottom-up.
    pub fn anywhere(pages: u64) -> VramRequest {
        VramRequest {
            pages,
            alignment_pages: 1,
            contiguous: false,
            contiguous_required: false,
            low: 0,
            high: 0,
            direction: Direction::BottomUp,
            kernel: false,
        }
    }
}

/// The VRAM manager of one device.
pub struct VramManager<W: DerefMut<Target = [u64]>, E: DerefMut<Target = [Extent]>> {
    buddy: Buddy<W>,
    extents: ExtentArena<E>,
    /// Pages below this are reachable through BAR 0 (visible VRAM).
    visible_pages: u64,
    /// Pages held by buffer placements, and the visible part of them.
    used_pages: u64,
    visible_used_pages: u64,
    /// Pages claimed for the kernel and firmware at init.
    reserved_pages: u64,
}

impl<W: DerefMut<Target = [u64]>, E: DerefMut<Target = [Extent]>> VramManager<W, E> {
    /// Words of bitmap storage for a card of vram_bytes.
    pub fn storage_words(vram_bytes: u64) -> usize {
        Buddy::<W>::storage_words(vram_bytes >> VRAM_PAGE_SHIFT)
    }

    /// Creates the manager over vram_bytes and claims the reserved byte ranges.
    #[inline(never)]
    pub fn new(words: W, extents: E, vram_bytes: u64, visible_bytes: u64, reserved: &[(u64, u64)]) -> Result<Self> {
        let pages = vram_bytes >> VRAM_PAGE_SHIFT;
        let mut manager = VramManager {
            buddy: Buddy::new(words, pages)?,
            extents: ExtentArena::new(extents)?,
            visible_pages: (visible_bytes >> VRAM_PAGE_SHIFT).min(pages),
            used_pages: 0,
            visible_used_pages: 0,
            reserved_pages: 0,
        };

        for &(start, end) in reserved {
            manager.reserve_range(start, end)?;
        }

        Ok(manager)
    }

    /// Claims [start, end) bytes, rounded out to pages, for the kernel or firmware
    /// (amdgpu_vram_mgr_reserve_range). Already-reserved parts are skipped.
    pub fn reserve_range(&mut self, start: u64, end: u64) -> Result<()> {
        let first = start >> VRAM_PAGE_SHIFT;
        let last = end.div_ceil(VRAM_PAGE_BYTES).min(self.buddy.total_pages());

        for page in first..last {
            if self.buddy.range_is_free(page, 1) {
                self.buddy.claim_range(page, 1)?;
                self.reserved_pages += 1;
            }
        }

        Ok(())
    }

    /// Claims one bad page RAS retires (amdgpu_vram_mgr_reserve_range for one page): true
    /// once reserved, false while a buffer still holds it. RAS keeps the records and count.
    pub fn retire_page(&mut self, page: u64) -> Result<bool> {
        if page >= self.buddy.total_pages() {
            return Err(Error::InvalidArgument);
        }
        if !self.buddy.range_is_free(page, 1) {
            return Ok(false);
        }

        self.buddy.claim_range(page, 1)?;
        Ok(true)
    }

    pub fn total_pages(&self) -> u64 {
        self.buddy.total_pages()
    }

    pub fn visible_pages(&self) -> u64 {
        self.visible_pages
    }

    pub fn free_pages(&self) -> u64 {
        self.buddy.free_pages()
    }

    pub fn extents_used(&self) -> u32 {
        self.extents.used()
    }

    pub fn extents_capacity(&self) -> u32 {
        self.extents.capacity()
    }

    pub fn used_pages(&self) -> u64 {
        self.used_pages
    }

    pub fn visible_used_pages(&self) -> u64 {
        self.visible_used_pages
    }

    pub fn reserved_pages(&self) -> u64 {
        self.reserved_pages
    }

    pub fn extents(&self) -> &ExtentArena<E> {
        &self.extents
    }

    /// Visible pages inside a placement (amdgpu_vram_mgr_vis_size).
    pub fn visible_pages_of(&self, chain: &Chain) -> u64 {
        let mut visible = 0;
        let limit = self.visible_pages;

        let _ = self.extents.for_each(chain, |first, pages| {
            if first < limit {
                visible += pages.min(limit - first);
            }
            Ok(())
        });

        visible
    }

    /// True when every page of the placement is CPU visible.
    pub fn is_visible(&self, chain: &Chain) -> bool {
        self.visible_pages_of(chain) == chain.pages()
    }

    /// Places a buffer, following amdgpu_vram_mgr_new: 2 MiB blocks when the size
    /// allows, one run when contiguous, and a split fallback unless it is required.
    pub fn alloc(&mut self, request: &VramRequest) -> Result<Chain> {
        if request.pages == 0 || !request.alignment_pages.is_power_of_two() {
            return Err(Error::InvalidArgument);
        }

        let total = self.buddy.total_pages();
        let headroom = if request.kernel { 0 } else { VM_RESERVED_VRAM >> VRAM_PAGE_SHIFT };

        // Bail out early when the request cannot fit beside what is already used.
        if self.used_pages + self.reserved_pages + request.pages + headroom > total {
            return Err(Error::OutOfMemory);
        }

        let high = if request.high == 0 { total } else { request.high.min(total) };
        let mut chain = Chain::EMPTY;

        let placed = if request.contiguous {
            match self.alloc_run(request, high, &mut chain) {
                Ok(()) => Ok(()),
                Err(_) if !request.contiguous_required => self.alloc_blocks(request, high, &mut chain),
                Err(error) => Err(error),
            }
        } else {
            self.alloc_blocks(request, high, &mut chain)
        };

        if let Err(error) = placed {
            self.release_chain(&mut chain);
            return Err(error);
        }

        self.used_pages += chain.pages();
        self.visible_used_pages += self.visible_pages_of(&chain);

        Ok(chain)
    }

    fn alloc_run(&mut self, request: &VramRequest, high: u64, chain: &mut Chain) -> Result<()> {
        let align_order = floor_order(request.alignment_pages);
        let start = self
            .buddy
            .alloc_contiguous(request.pages, align_order, request.low, high, request.direction)
            .ok_or(Error::OutOfMemory)?;

        if let Err(error) = self.extents.push(chain, start, request.pages) {
            self.buddy.free_range(start, request.pages);
            return Err(error);
        }

        Ok(())
    }

    /// gpu_buddy_alloc_blocks without CONTIGUOUS: largest blocks first, never below
    /// the minimum block; the size is rounded up to the minimum block.
    fn alloc_blocks(&mut self, request: &VramRequest, high: u64, chain: &mut Chain) -> Result<()> {
        let per_block = PAGES_PER_BLOCK.max(request.alignment_pages);
        let min_block = if request.pages >= per_block && request.pages.is_multiple_of(per_block) {
            per_block
        } else {
            request.alignment_pages
        };
        let min_order = ceil_order(min_block);
        let mut remaining = request.pages.next_multiple_of(min_block);

        while remaining > 0 {
            let mut order = floor_order(remaining).min(self.buddy.max_order());

            let start = loop {
                if let Some(start) = self.buddy.alloc_block(order, request.low, high, request.direction) {
                    break start;
                }

                if order == min_order {
                    return Err(Error::OutOfMemory);
                }

                order -= 1;
            };

            let pages = 1u64 << order;

            if let Err(error) = self.extents.push(chain, start, pages) {
                self.buddy.free_range(start, pages);
                return Err(error);
            }

            remaining -= pages;
        }

        Ok(())
    }

    /// Returns the pages of a chain that is not counted as used yet.
    fn release_chain(&mut self, chain: &mut Chain) {
        let buddy = &mut self.buddy;

        let _ = self.extents.for_each(chain, |first, pages| {
            buddy.free_range(first, pages);
            Ok(())
        });

        self.extents.release(chain);
    }

    /// Frees a placement made by alloc and empties the chain.
    pub fn free(&mut self, chain: &mut Chain) {
        if chain.is_empty() {
            return;
        }

        self.used_pages -= chain.pages();
        self.visible_used_pages -= self.visible_pages_of(chain);
        self.release_chain(chain);
    }

    /// Allocates one page for a page table or directory, in [0, high) pages, top-down
    /// so tables stay away from the visible pages buffers want first.
    pub fn alloc_page(&mut self, high: u64) -> Result<u64> {
        self.alloc_page_above(0, high)
    }

    /// Allocates one page table page in [low, high) first so tables stay out of the
    /// scanout window, falling back to [0, high) only if the upper region is full.
    pub fn alloc_page_above(&mut self, low: u64, high: u64) -> Result<u64> {
        let high = if high == 0 { self.buddy.total_pages() } else { high };
        let low = low.min(high);
        let page = self
            .buddy
            .alloc_block(0, low, high, Direction::TopDown)
            .or_else(|| (low > 0).then(|| self.buddy.alloc_block(0, 0, high, Direction::TopDown)).flatten())
            .ok_or(Error::OutOfMemory)?;

        self.used_pages += 1;

        if page < self.visible_pages {
            self.visible_used_pages += 1;
        }

        Ok(page)
    }

    /// Frees a page from alloc_page.
    pub fn free_page(&mut self, page: u64) {
        self.buddy.free_range(page, 1);
        self.used_pages -= 1;

        if page < self.visible_pages {
            self.visible_used_pages -= 1;
        }
    }

    /// The run of a placement holding page offset: first VRAM page, offset, length.
    pub fn run_at(&self, chain: &Chain, offset: u64) -> Option<(u64, u64, u64)> {
        self.extents.run_at(chain, offset)
    }

    /// Page offset within a placement to VRAM page and pages left in that run.
    pub fn page_at(&self, chain: &Chain, offset: u64) -> Option<(u64, u64)> {
        self.extents.page_at(chain, offset)
    }

    /// Visit the buffer's pages in allocation order. The final VRAM block can
    /// include alignment padding beyond the end of the system backing.
    pub fn for_each_buffer_run(
        &self,
        chain: &Chain,
        mut pages: u64,
        mut visit: impl FnMut(u64, u64) -> Result<()>,
    ) -> Result<()> {
        if pages > chain.pages() {
            return Err(Error::InvalidArgument);
        }
        self.extents.for_each(chain, |first, run| {
            let count = run.min(pages);
            if count > 0 {
                visit(first, count)?;
                pages -= count;
            }
            Ok(())
        })
    }

    /// Calls visit for each run of a placement.
    pub fn for_each_run<F: FnMut(u64, u64) -> Result<()>>(&self, chain: &Chain, visit: F) -> Result<()> {
        self.extents.for_each(chain, visit)
    }
}
