//! Module: slate_xtx::memory::extents
//! Purpose: page-run lists for buffer placements, kept in one fixed arena.
//! Created: 2026-12-09
//! Architecture: vram.rs records each VRAM placement as a chain of runs here, the way
//! amdgpu_vram_mgr_resource keeps a list of buddy blocks. Runs that touch are merged, so
//! a 2 MiB-aligned buffer usually needs one entry. The arena is caller storage; when it
//! is full an allocation fails with OutOfMemory instead of allocating.

use core::ops::DerefMut;

use crate::error::{Error, Result};

/// Index 0 is never handed out, so zero means "no entry".
const NIL: u32 = 0;

/// One run of pages. Records are plain data, valid when all-zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Extent {
    pub first_page: u32,
    pub pages: u32,
    next: u32,
}

/// The head of one run list; owned by the placement that holds the pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Chain {
    head: u32,
    tail: u32,
    pages: u64,
}

impl Chain {
    pub const EMPTY: Chain = Chain { head: NIL, tail: NIL, pages: 0 };

    pub fn pages(&self) -> u64 {
        self.pages
    }

    pub fn is_empty(&self) -> bool {
        self.head == NIL
    }
}

/// A fixed pool of runs with a free list.
pub struct ExtentArena<S: DerefMut<Target = [Extent]>> {
    entries: S,
    free_head: u32,
    used: u32,
}

impl<S: DerefMut<Target = [Extent]>> ExtentArena<S> {
    /// Takes storage of at least two entries; entry 0 stays unused.
    pub fn new(mut entries: S) -> Result<ExtentArena<S>> {
        let count = entries.len().min(u32::MAX as usize);

        if count < 2 {
            return Err(Error::InvalidArgument);
        }

        for index in 1..count {
            let next = if index + 1 < count { index as u32 + 1 } else { NIL };
            entries[index] = Extent { first_page: 0, pages: 0, next };
        }

        Ok(ExtentArena { entries, free_head: 1, used: 0 })
    }

    /// Entries in use, for the leak checks and statistics.
    pub fn used(&self) -> u32 {
        self.used
    }

    /// Entries the arena holds; index 0 is the NIL sentinel.
    pub fn capacity(&self) -> u32 {
        self.entries.len() as u32 - 1
    }

    /// Appends a run to chain, merging it with the tail run when they touch.
    pub fn push(&mut self, chain: &mut Chain, first_page: u64, pages: u64) -> Result<()> {
        let first = u32::try_from(first_page).map_err(|_| Error::InvalidArgument)?;
        let count = u32::try_from(pages).map_err(|_| Error::InvalidArgument)?;

        if chain.tail != NIL {
            let tail = &mut self.entries[chain.tail as usize];
            let touches = tail.first_page as u64 + tail.pages as u64 == first_page;

            if touches && tail.pages.checked_add(count).is_some() {
                tail.pages += count;
                chain.pages += pages;
                return Ok(());
            }
        }

        let index = self.free_head;

        if index == NIL {
            return Err(Error::OutOfMemory);
        }

        self.free_head = self.entries[index as usize].next;
        self.entries[index as usize] = Extent { first_page: first, pages: count, next: NIL };
        self.used += 1;

        if chain.tail == NIL {
            chain.head = index;
        } else {
            self.entries[chain.tail as usize].next = index;
        }

        chain.tail = index;
        chain.pages += pages;

        Ok(())
    }

    /// Returns every run of chain to the pool and empties it.
    pub fn release(&mut self, chain: &mut Chain) {
        let mut index = chain.head;

        while index != NIL {
            let next = self.entries[index as usize].next;
            self.entries[index as usize] = Extent { first_page: 0, pages: 0, next: self.free_head };
            self.free_head = index;
            self.used -= 1;
            index = next;
        }

        *chain = Chain::EMPTY;
    }

    /// Calls visit with (first_page, pages) for each run in order.
    pub fn for_each<F: FnMut(u64, u64) -> Result<()>>(&self, chain: &Chain, mut visit: F) -> Result<()> {
        let mut index = chain.head;

        while index != NIL {
            let entry = self.entries[index as usize];
            visit(entry.first_page as u64, entry.pages as u64)?;
            index = entry.next;
        }

        Ok(())
    }

    /// Page number of page offset within chain (amdgpu_res_cursor walk), if inside it.
    pub fn page_at(&self, chain: &Chain, mut offset: u64) -> Option<(u64, u64)> {
        let mut index = chain.head;

        while index != NIL {
            let entry = self.entries[index as usize];

            if offset < entry.pages as u64 {
                return Some((entry.first_page as u64 + offset, entry.pages as u64 - offset));
            }

            offset -= entry.pages as u64;
            index = entry.next;
        }

        None
    }

    /// The run holding page offset: its first page, the chain offset it starts at and
    /// its length (amdgpu_res_cursor's current node).
    pub fn run_at(&self, chain: &Chain, offset: u64) -> Option<(u64, u64, u64)> {
        let mut index = chain.head;
        let mut start = 0;

        while index != NIL {
            let entry = self.entries[index as usize];

            if offset < start + entry.pages as u64 {
                return Some((entry.first_page as u64, start, entry.pages as u64));
            }

            start += entry.pages as u64;
            index = entry.next;
        }

        None
    }

    /// First run of the chain, for single-run (contiguous) placements.
    pub fn first(&self, chain: &Chain) -> Option<(u64, u64)> {
        if chain.head == NIL {
            return None;
        }

        let entry = self.entries[chain.head as usize];

        Some((entry.first_page as u64, entry.pages as u64))
    }

    /// True when the chain is one run.
    pub fn is_contiguous(&self, chain: &Chain) -> bool {
        chain.head != NIL && chain.head == chain.tail
    }
}
