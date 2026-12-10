//! Module: slate_xtx::memory::clean
//! Purpose: which free VRAM pages are known to be zero, so buffers asking for cleared
//! VRAM skip clearing them again.
//! Created: 2026-12-09
//! Ported from: drivers/gpu/buddy.c clear tracking (GPU_BUDDY_CLEARED, clear_avail) and
//! amdgpu_bo_release_notify clearing VRAM_CLEARED buffers on free, Linux 7.4-rc6.
//! Architecture: placement.rs marks a placement clean after the copy engine zeroed it
//! on free, dirty otherwise, and clears only the dirty runs of a new placement. One bit
//! per VRAM page in caller storage; VRAM loss (S3, reset) makes every page dirty.

use core::ops::DerefMut;

use crate::error::{Error, Result};

const WORD_BITS: u64 = 64;

/// One bit per VRAM page; a set bit is a page known to hold zeros.
pub struct CleanMap<W: DerefMut<Target = [u64]>> {
    bits: W,
    pages: u64,
}

impl<W: DerefMut<Target = [u64]>> CleanMap<W> {
    pub fn storage_words(pages: u64) -> usize {
        pages.div_ceil(WORD_BITS) as usize
    }

    pub fn new(mut bits: W, pages: u64) -> Result<CleanMap<W>> {
        let words = Self::storage_words(pages);

        if bits.len() < words {
            return Err(Error::InvalidArgument);
        }

        bits[..words].fill(0);

        Ok(CleanMap { bits, pages })
    }

    /// Marks [first, first + pages) clean or dirty.
    pub fn set(&mut self, first: u64, pages: u64, clean: bool) {
        let end = (first + pages).min(self.pages);

        for page in first..end {
            let word = &mut self.bits[(page / WORD_BITS) as usize];
            let bit = 1u64 << (page % WORD_BITS);

            if clean {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }

    pub fn is_clean(&self, page: u64) -> bool {
        page < self.pages && self.bits[(page / WORD_BITS) as usize] & (1 << (page % WORD_BITS)) != 0
    }

    /// Calls visit with each maximal run of [first, first + pages) and whether it is clean.
    pub fn for_each_run<F: FnMut(u64, u64, bool) -> Result<()>>(
        &self,
        first: u64,
        pages: u64,
        mut visit: F,
    ) -> Result<()> {
        let end = first + pages;
        let mut start = first;

        while start < end {
            let clean = self.is_clean(start);
            let mut stop = start + 1;

            while stop < end && self.is_clean(stop) == clean {
                stop += 1;
            }

            visit(start, stop - start, clean)?;
            start = stop;
        }

        Ok(())
    }

    /// VRAM lost its contents: nothing is known to be zero any more.
    pub fn forget(&mut self) {
        let words = Self::storage_words(self.pages);
        self.bits[..words].fill(0);
    }

    /// Pages known clean, for statistics and tests.
    pub fn clean_pages(&self) -> u64 {
        let words = Self::storage_words(self.pages);

        self.bits[..words].iter().map(|word| word.count_ones() as u64).sum()
    }
}
