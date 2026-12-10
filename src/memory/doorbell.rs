//! Module: slate_xtx::memory::doorbell
//! Purpose: the doorbell BAR pages GEM buffers of the DOORBELL domain reserve.
//! Created: 2026-12-09
//! Ported from: amdgpu_doorbell_mgr.c (amdgpu_doorbell_init, the kernel doorbell
//! range, AMDGPU_PL_DOORBELL) and soc21.c soc21_init_doorbell_index, Linux 7.4-rc6.
//! Architecture: placement.rs takes page ranges here for GEM_CREATE in the doorbell
//! domain; the first pages stay with the kernel rings (submit). User queues (M12)
//! turn a buffer's BAR offset into doorbell indices; mmap maps the BAR pages uncached.

use core::ops::DerefMut;

use crate::error::{Error, Result};

const WORD_BITS: u64 = 64;

/// soc21_init_doorbell_index: max_assignment is AMDGPU_NAVI10_DOORBELL_MAX_ASSIGNMENT
/// (0x18f) in 64-bit doorbells, so kernel rings use the first 0x320 dwords: one page.
pub const KERNEL_DOORBELL_DWORDS: u64 = (0x18f + 1) * 2;
pub const DOORBELL_PAGE_BYTES: u64 = 4096;
/// AMDGPU reserves the paging page after the kernel rings, then one page
/// for aggregated MES doorbells and one for KFD kernel operations. Never
/// map these into a process's two-page slice.
pub const KERNEL_DOORBELL_PAGES: u64 =
    (crate::ip::mes11::MES_DOORBELL_START_DW as u64 * 4) / DOORBELL_PAGE_BYTES + 2;

/// First-fit allocator over the doorbell BAR's pages; a set bit is a taken page.
pub struct DoorbellPool<W: DerefMut<Target = [u64]>> {
    taken: W,
    pages: u64,
}

impl<W: DerefMut<Target = [u64]>> DoorbellPool<W> {
    pub fn storage_words(bar_bytes: u64) -> usize {
        (bar_bytes / DOORBELL_PAGE_BYTES).div_ceil(WORD_BITS).max(1) as usize
    }

    /// A pool over bar_bytes of doorbell BAR with the kernel's pages already taken.
    pub fn new(mut taken: W, bar_bytes: u64) -> Result<DoorbellPool<W>> {
        let pages = bar_bytes / DOORBELL_PAGE_BYTES;

        if taken.len() < Self::storage_words(bar_bytes) {
            return Err(Error::InvalidArgument);
        }

        taken.fill(0);
        let mut pool = DoorbellPool { taken, pages };
        pool.set(0, KERNEL_DOORBELL_PAGES.min(pages), true);

        Ok(pool)
    }

    fn is_taken(&self, page: u64) -> bool {
        self.taken[(page / WORD_BITS) as usize] & (1 << (page % WORD_BITS)) != 0
    }

    fn set(&mut self, first: u64, count: u64, taken: bool) {
        for page in first..first + count {
            let word = &mut self.taken[(page / WORD_BITS) as usize];

            if taken {
                *word |= 1 << (page % WORD_BITS);
            } else {
                *word &= !(1 << (page % WORD_BITS));
            }
        }
    }

    /// Takes count contiguous pages; returns the first.
    pub fn alloc(&mut self, count: u64) -> Result<u64> {
        let mut start = 0;

        if count == 0 {
            return Err(Error::InvalidArgument);
        }

        while start + count <= self.pages {
            match (start..start + count).find(|page| self.is_taken(*page)) {
                Some(taken) => start = taken + 1,
                None => {
                    self.set(start, count, true);
                    return Ok(start);
                }
            }
        }

        Err(Error::OutOfMemory)
    }

    pub fn free(&mut self, first: u64, count: u64) {
        if first >= KERNEL_DOORBELL_PAGES && first + count <= self.pages {
            self.set(first, count, false);
        }
    }

    pub fn pages(&self) -> u64 {
        self.pages
    }
}
