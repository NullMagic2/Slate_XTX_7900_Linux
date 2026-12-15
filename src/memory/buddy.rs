//! Module: slate_xtx::memory::buddy
//! Purpose: a buddy allocator over pages, kept as one free bitmap per order.
//! Created: 2026-12-09
//! Ported from: drivers/gpu/buddy.c (gpu_buddy_alloc_blocks, alloc_range, trim), Linux 7.4-rc6.
//! Architecture: vram.rs runs it over VRAM pages and gtt.rs over GART pages. Bitmaps
//! live in caller-provided word storage (a kernel buffer, or a Vec in tests), so the
//! allocator never allocates. Every order has a summary word per 64 bitmap words, so a
//! search touches at most a few thousand words even on a 24 GiB card.

use core::ops::DerefMut;

use crate::error::{Error, Result};

/// Bits in one storage word.
const WORD_BITS: u64 = 64;

/// Orders 0 to 31 cover 2^32 - 1 pages, 16 TiB of 4 KiB pages, far above any Navi 31
/// card; counts and word indices then fit in 32 bits, which keeps the layout small.
pub const MAX_ORDER_COUNT: usize = 32;

/// Where one order's bitmap and summary sit in the shared storage.
#[derive(Clone, Copy, Debug, Default)]
struct OrderLayout {
    /// First word of the free bitmap; bit i is block i of this order.
    bitmap: u32,
    /// Number of blocks (bits) in the bitmap.
    blocks: u32,
    /// First word of the summary; bit w is set when bitmap word w is non-zero.
    summary: u32,
    /// Free blocks of this order.
    free: u32,
}

/// Search direction: bottom-up for CPU-visible placements, top-down for the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    BottomUp,
    TopDown,
}

/// A buddy allocator over pages 0 to total_pages - 1.
pub struct Buddy<S: DerefMut<Target = [u64]>> {
    words: S,
    total_pages: u64,
    max_order: u32,
    free_pages: u64,
}

/// Largest order k with 2^k <= value (value non-zero).
pub fn floor_order(value: u64) -> u32 {
    WORD_BITS as u32 - 1 - value.leading_zeros()
}

/// Smallest order k with 2^k >= value (value non-zero).
pub fn ceil_order(value: u64) -> u32 {
    if value <= 1 {
        0
    } else {
        floor_order(value - 1) + 1
    }
}

fn words_for(bits: u64) -> usize {
    bits.div_ceil(WORD_BITS) as usize
}

/// Computes the per-order layout for total_pages; returns it and the words needed.
/// The storage starts with two header words per order holding its OrderLayout, so the
/// allocator itself stays a few words long (it is built inside kernel stack budgets).
const HEADER_WORDS: usize = MAX_ORDER_COUNT * 2;

/// Lays out every order for total_pages; calls store with each order's layout and
/// returns the highest order and the words needed.
fn plan<F: FnMut(u32, OrderLayout)>(total_pages: u64, mut store: F) -> (u32, usize) {
    let max_order = floor_order(total_pages).min(MAX_ORDER_COUNT as u32 - 1);
    let mut next = HEADER_WORDS;

    for order in 0..=max_order {
        let blocks = total_pages >> order;
        let bitmap_words = words_for(blocks);
        let layout =
            OrderLayout { bitmap: next as u32, blocks: blocks as u32, summary: (next + bitmap_words) as u32, free: 0 };

        store(order, layout);
        next += bitmap_words + words_for(bitmap_words as u64);
    }

    (max_order, next)
}

/// Packs two 32-bit fields into one header word.
const fn pack(low: u32, high: u32) -> u64 {
    (low as u64) | ((high as u64) << 32)
}

impl<S: DerefMut<Target = [u64]>> Buddy<S> {
    /// Words of storage an allocator over total_pages needs.
    pub fn storage_words(total_pages: u64) -> usize {
        plan(total_pages, |_, _| {}).1
    }

    /// Creates an allocator with every page free; words must hold storage_words.
    #[inline(never)]
    pub fn new(words: S, total_pages: u64) -> Result<Buddy<S>> {
        if total_pages == 0 || total_pages > u32::MAX as u64 {
            return Err(Error::InvalidArgument);
        }

        let mut buddy = Buddy { words, total_pages, max_order: 0, free_pages: 0 };
        let (_, needed) = plan(total_pages, |_, _| {});

        if buddy.words.len() < needed {
            return Err(Error::OutOfMemory);
        }

        buddy.words[..needed].fill(0);

        let words = &mut buddy.words;
        let (max_order, _) = plan(total_pages, |order, layout| {
            words[order as usize * 2] = pack(layout.bitmap, layout.blocks);
            words[order as usize * 2 + 1] = pack(layout.summary, layout.free);
        });
        buddy.max_order = max_order;
        buddy.free_range(0, total_pages);

        Ok(buddy)
    }

    pub fn total_pages(&self) -> u64 {
        self.total_pages
    }

    pub fn free_pages(&self) -> u64 {
        self.free_pages
    }

    pub fn max_order(&self) -> u32 {
        self.max_order
    }

    /// The layout of one order, read from the storage header.
    fn layout(&self, order: u32) -> OrderLayout {
        let first = self.words[order as usize * 2];
        let second = self.words[order as usize * 2 + 1];

        OrderLayout {
            bitmap: first as u32,
            blocks: (first >> 32) as u32,
            summary: second as u32,
            free: (second >> 32) as u32,
        }
    }

    fn set_free_count(&mut self, order: u32, free: u32) {
        let slot = order as usize * 2 + 1;
        self.words[slot] = pack(self.words[slot] as u32, free);
    }

    /// Free blocks of one order, for statistics and tests.
    pub fn free_blocks(&self, order: u32) -> u64 {
        if order > self.max_order {
            return 0;
        }

        self.layout(order).free as u64
    }

    fn is_free(&self, order: u32, index: u64) -> bool {
        let layout = self.layout(order);

        if index >= layout.blocks as u64 {
            return false;
        }

        let word = self.words[layout.bitmap as usize + (index / WORD_BITS) as usize];

        word & (1 << (index % WORD_BITS)) != 0
    }

    /// Sets or clears one free bit and keeps the summary and counters in step.
    fn set_free(&mut self, order: u32, index: u64, free: bool) {
        let layout = self.layout(order);
        let word_index = (index / WORD_BITS) as usize;
        let bit = 1 << (index % WORD_BITS);
        let slot = layout.bitmap as usize + word_index;
        let was_free = self.words[slot] & bit != 0;

        if was_free == free {
            return;
        }

        let pages = 1u64 << order;

        if free {
            self.words[slot] |= bit;
            self.set_free_count(order, layout.free + 1);
            self.free_pages += pages;
        } else {
            self.words[slot] &= !bit;
            self.set_free_count(order, layout.free - 1);
            self.free_pages -= pages;
        }

        let summary_slot = layout.summary as usize + word_index / WORD_BITS as usize;
        let summary_bit = 1u64 << (word_index as u64 % WORD_BITS);

        if self.words[slot] != 0 {
            self.words[summary_slot] |= summary_bit;
        } else {
            self.words[summary_slot] &= !summary_bit;
        }
    }

    /// Finds the first free block of order with index in [low, high), in direction.
    fn find_free(&self, order: u32, low: u64, high: u64, direction: Direction) -> Option<u64> {
        let layout = self.layout(order);
        let high = high.min(layout.blocks as u64);

        if layout.free == 0 || low >= high {
            return None;
        }

        let first_word = low / WORD_BITS;
        let last_word = (high - 1) / WORD_BITS;
        let first_summary = first_word / WORD_BITS;
        let last_summary = last_word / WORD_BITS;

        for step in 0..=(last_summary - first_summary) {
            let summary_index = match direction {
                Direction::BottomUp => first_summary + step,
                Direction::TopDown => last_summary - step,
            };
            let mut summary = self.words[layout.summary as usize + summary_index as usize];

            while summary != 0 {
                let bit = match direction {
                    Direction::BottomUp => summary.trailing_zeros() as u64,
                    Direction::TopDown => WORD_BITS - 1 - summary.leading_zeros() as u64,
                };
                summary &= !(1u64 << bit);

                let word_index = summary_index * WORD_BITS + bit;

                if word_index < first_word || word_index > last_word {
                    continue;
                }

                if let Some(found) = self.pick_in_word(&layout, word_index, low, high, direction) {
                    return Some(found);
                }
            }
        }

        None
    }

    /// The first set bit of one bitmap word that lies in [low, high).
    fn pick_in_word(
        &self,
        layout: &OrderLayout,
        word_index: u64,
        low: u64,
        high: u64,
        direction: Direction,
    ) -> Option<u64> {
        let mut word = self.words[layout.bitmap as usize + word_index as usize];
        let base = word_index * WORD_BITS;

        if low > base {
            word &= !0u64 << (low - base);
        }

        if high < base + WORD_BITS {
            word &= (1u64 << (high - base)) - 1;
        }

        if word == 0 {
            return None;
        }

        let bit = match direction {
            Direction::BottomUp => word.trailing_zeros() as u64,
            Direction::TopDown => WORD_BITS - 1 - word.leading_zeros() as u64,
        };

        Some(base + bit)
    }

    /// Order of the free block containing page at order or above, if any.
    fn free_ancestor(&self, page: u64, order: u32) -> Option<u32> {
        (order..=self.max_order).find(|&level| self.is_free(level, page >> level))
    }

    /// Takes the block of 2^order pages at page out of a free ancestor, splitting it.
    fn claim(&mut self, page: u64, order: u32) -> Result<()> {
        let mut level = self.free_ancestor(page, order).ok_or(Error::Busy)?;

        self.set_free(level, page >> level, false);

        // Each split frees the half that does not contain page.
        while level > order {
            level -= 1;
            let index = page >> level;
            self.set_free(level, index ^ 1, true);
        }

        Ok(())
    }

    /// Returns one block to the allocator, merging it with free buddies.
    fn free_block(&mut self, page: u64, order: u32) {
        if self.free_ancestor(page, order).is_some() {
            return;
        }

        let mut level = order;
        let mut index = page >> order;

        while level < self.max_order {
            let buddy = index ^ 1;

            if !self.is_free(level, buddy) {
                break;
            }

            self.set_free(level, buddy, false);
            index >>= 1;
            level += 1;
        }

        self.set_free(level, index, true);
    }

    /// Calls visit for each maximal aligned block in [first, first + pages).
    fn for_each_block<F: FnMut(&mut Self, u64, u32) -> Result<()>>(
        &mut self,
        first: u64,
        pages: u64,
        mut visit: F,
    ) -> Result<()> {
        let end = first + pages;
        let mut page = first;

        while page < end {
            let alignment = if page == 0 { self.max_order } else { page.trailing_zeros().min(self.max_order) };
            let order = alignment.min(floor_order(end - page));
            visit(self, page, order)?;
            page += 1 << order;
        }

        Ok(())
    }

    fn check_range(&self, first: u64, pages: u64) -> Result<()> {
        let end = first.checked_add(pages).ok_or(Error::InvalidArgument)?;

        if pages == 0 || end > self.total_pages {
            return Err(Error::InvalidArgument);
        }

        Ok(())
    }

    /// Frees [first, first + pages), which must be allocated.
    pub fn free_range(&mut self, first: u64, pages: u64) {
        if self.check_range(first, pages).is_err() {
            return;
        }

        let _ = self.for_each_block(first, pages, |buddy, page, order| {
            buddy.free_block(page, order);
            Ok(())
        });
    }

    /// True when every page of [first, first + pages) is free.
    pub fn range_is_free(&mut self, first: u64, pages: u64) -> bool {
        if self.check_range(first, pages).is_err() {
            return false;
        }

        self.for_each_block(first, pages, |buddy, page, order| {
            buddy.free_ancestor(page, order).map(|_| ()).ok_or(Error::Busy)
        })
        .is_ok()
    }

    /// Allocates exactly [first, first + pages) (gpu_buddy alloc_range); Busy if any page is taken.
    pub fn claim_range(&mut self, first: u64, pages: u64) -> Result<()> {
        self.check_range(first, pages)?;

        if !self.range_is_free(first, pages) {
            return Err(Error::Busy);
        }

        self.for_each_block(first, pages, |buddy, page, order| buddy.claim(page, order))
    }

    /// Allocates one aligned block of 2^order pages inside [low, high).
    pub fn alloc_block(&mut self, order: u32, low: u64, high: u64, direction: Direction) -> Option<u64> {
        let size = 1u64 << order;
        let high = high.min(self.total_pages);

        if order > self.max_order || low >= high || high - low < size {
            return None;
        }

        // Bottom-up takes the first fit from the smallest order (alloc_from_freelist);
        // top-down takes the highest-addressed fit of any order (get_maxblock).
        let mut best: Option<u64> = None;

        for level in order..=self.max_order {
            if let Some(candidate) = self.fit_in_level(level, order, low, high, direction) {
                match direction {
                    Direction::BottomUp => {
                        best = Some(candidate);
                        break;
                    }
                    Direction::TopDown => {
                        if best.is_none_or(|current| candidate > current) {
                            best = Some(candidate);
                        }
                    }
                }
            }
        }

        let start = best?;
        self.claim(start, order).ok()?;

        Some(start)
    }

    /// The aligned run of 2^order pages inside [low, high) that a free block of level
    /// offers first in direction. Only the two edge blocks can fail to hold one inside
    /// the range, so a level is searched at most three times.
    fn fit_in_level(&self, level: u32, order: u32, low: u64, high: u64, direction: Direction) -> Option<u64> {
        let size = 1u64 << order;
        let span = 1u64 << level;
        let mut first = low >> level;
        let mut last = high.div_ceil(span);

        for _ in 0..3 {
            let index = self.find_free(level, first, last, direction)?;
            let start = index << level;
            let end = start + span;

            let candidate = match direction {
                Direction::BottomUp => start.max(low.next_multiple_of(size)),
                Direction::TopDown => end.min(high & !(size - 1)).saturating_sub(size),
            };

            if candidate >= start.max(low) && candidate + size <= end.min(high) {
                return Some(candidate);
            }

            match direction {
                Direction::BottomUp => first = index + 1,
                Direction::TopDown => last = index,
            }

            if first >= last {
                return None;
            }
        }

        None
    }

    /// Allocates pages contiguous pages inside [low, high), aligned to 2^align_order.
    /// Rounds up to a power of two and trims the tail, then tries every free start.
    pub fn alloc_contiguous(
        &mut self,
        pages: u64,
        align_order: u32,
        low: u64,
        high: u64,
        direction: Direction,
    ) -> Option<u64> {
        if pages == 0 {
            return None;
        }

        let order = ceil_order(pages).max(align_order);

        if order <= self.max_order {
            if let Some(start) = self.alloc_block(order, low, high, direction) {
                let block_pages = 1u64 << order;
                self.free_range(start + pages, block_pages - pages);
                return Some(start);
            }
        }

        self.alloc_contiguous_try_harder(pages, align_order, low, high, direction)
    }

    /// Counts free single pages next to page, stepping by step (+1 or -1), up to limit.
    fn free_run(&self, page: u64, forward: bool, limit: u64) -> u64 {
        let mut count = 0;

        while count < limit {
            let next = if forward { page.checked_add(count) } else { page.checked_sub(count + 1) };

            match next {
                Some(next) if next < self.total_pages && self.free_ancestor(next, 0).is_some() => count += 1,
                _ => break,
            }
        }

        count
    }

    /// __alloc_contig_try_harder: every free run of pages pages contains a free block of
    /// order floor_order(pages + 1) - 1 or above, so each such block is grown left and
    /// right over free pages until the run fits, at the required alignment.
    fn alloc_contiguous_try_harder(
        &mut self,
        pages: u64,
        align_order: u32,
        low: u64,
        high: u64,
        direction: Direction,
    ) -> Option<u64> {
        let align = 1u64 << align_order;
        let high = high.min(self.total_pages);
        let min_order = (floor_order(pages + 1).saturating_sub(1)).min(self.max_order);

        for order in (min_order..=self.max_order).rev() {
            let blocks = self.layout(order).blocks as u64;
            let mut cursor = 0u64;

            while cursor < blocks {
                let index = match direction {
                    Direction::BottomUp => self.find_free(order, cursor, blocks, direction),
                    Direction::TopDown => self.find_free(order, 0, blocks - cursor, direction),
                };
                let index = match index {
                    Some(index) => index,
                    None => break,
                };

                let start = index << order;
                let end = start + (1u64 << order);
                let left = self.free_run(start, false, pages);
                let right = self.free_run(end, true, pages);
                let run_start = (start - left).max(low).next_multiple_of(align);
                let run_end = (end + right).min(high);

                if run_start + pages <= run_end {
                    let candidate = match direction {
                        Direction::BottomUp => run_start,
                        Direction::TopDown => (run_end - pages) & !(align - 1),
                    };

                    if candidate >= run_start && self.claim_range(candidate, pages).is_ok() {
                        return Some(candidate);
                    }
                }

                cursor = match direction {
                    Direction::BottomUp => index + 1,
                    Direction::TopDown => blocks - index,
                };
            }
        }

        None
    }
}
