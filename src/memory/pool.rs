//! Module: slate_xtx::memory::pool
//! Purpose: the system page pool: freed GTT pages kept for reuse up to a cap and given
//! back to the kernel when its shrinker asks.
//! Created: 2026-12-09
//! Ported from: ttm_pool.c (pool types per caching, ttm_pool_shrink, the shrinker), with
//! the cap Bugzilla 214425 showed upstream lacks, Linux 7.4-rc6.
//! Architecture: kernel/memory.rs keeps one PagePool per device behind its own lock,
//! never the memory lock, so reclaim can shrink it while a buffer is being created.
//! Pages are opaque kernel page handles; the bridge clears and maps them on reuse.

use core::ops::DerefMut;

use crate::error::{Error, Result};

/// Pages per MiB of 4 KiB pages.
const PAGES_PER_MIB: u64 = 256;

/// The pool keeps at most 1/64 of system RAM, and never more than 256 MiB, so idle
/// pages cannot crowd out the rest of the system (Bugzilla 214425).
pub const POOL_RAM_DIVISOR: u64 = 64;
pub const POOL_MAX_PAGES: u64 = 256 * PAGES_PER_MIB;

/// Pages given back per shrinker pass when the kernel asks for "as many as possible".
pub const SHRINK_BATCH: u64 = 1024;

/// The pool cap for a machine with ram_bytes of memory, in pages.
pub fn pool_cap_pages(ram_bytes: u64) -> u64 {
    (ram_bytes / 4096 / POOL_RAM_DIVISOR).min(POOL_MAX_PAGES)
}

/// Write-back (snooped) pages and write-combined pages are pooled apart, since changing
/// a page's caching is the expensive part of allocating it (ttm_pool_type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Caching {
    Cached,
    WriteCombined,
}

/// Counters for debugfs and the pressure tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub pooled: u64,
    pub reused: u64,
    pub given_back: u64,
}

/// Two stacks of page handles in one storage: cached at the front, write-combined at
/// the back half.
pub struct PagePool<S: DerefMut<Target = [u64]>> {
    pages: S,
    half: usize,
    cached: usize,
    write_combined: usize,
    cap: u64,
    stats: PoolStats,
}

impl<S: DerefMut<Target = [u64]>> PagePool<S> {
    /// Storage entries a pool with this cap needs (each caching may hold the whole cap).
    pub fn storage_entries(cap_pages: u64) -> usize {
        (cap_pages as usize).max(1) * 2
    }

    pub fn new(pages: S, cap_pages: u64) -> Result<PagePool<S>> {
        let half = pages.len() / 2;

        if (half as u64) < cap_pages {
            return Err(Error::InvalidArgument);
        }

        Ok(PagePool { pages, half, cached: 0, write_combined: 0, cap: cap_pages, stats: PoolStats::default() })
    }

    /// Pages held now, both cachings.
    pub fn count(&self) -> u64 {
        (self.cached + self.write_combined) as u64
    }

    pub fn cap(&self) -> u64 {
        self.cap
    }

    pub fn stats(&self) -> PoolStats {
        PoolStats { pooled: self.count(), ..self.stats }
    }

    /// Pops up to out.len() pages of a caching; returns how many were filled.
    pub fn take(&mut self, caching: Caching, out: &mut [u64]) -> usize {
        let held = match caching {
            Caching::Cached => &mut self.cached,
            Caching::WriteCombined => &mut self.write_combined,
        };
        let base = match caching {
            Caching::Cached => 0,
            Caching::WriteCombined => self.half,
        };
        let count = out.len().min(*held);

        for slot in out[..count].iter_mut() {
            *held -= 1;
            *slot = self.pages[base + *held];
        }

        self.stats.reused += count as u64;

        count
    }

    /// Keeps freed pages while the pool is under its cap; returns how many it kept.
    /// The caller frees pages[kept..] itself.
    pub fn give(&mut self, caching: Caching, pages: &[u64]) -> usize {
        let room = self.cap.saturating_sub(self.count()) as usize;
        let kept = pages.len().min(room);
        let (base, held) = match caching {
            Caching::Cached => (0, &mut self.cached),
            Caching::WriteCombined => (self.half, &mut self.write_combined),
        };

        for page in pages[..kept].iter() {
            self.pages[base + *held] = *page;
            *held += 1;
        }

        kept
    }

    /// Takes up to out.len() pages for the shrinker, write-combined first since those
    /// cost the most to keep (ttm_pool_shrink walks pool types the same way). Returns the
    /// count and caching of the pages written to out.
    pub fn shrink(&mut self, out: &mut [u64]) -> (usize, Caching) {
        let caching = if self.write_combined > 0 { Caching::WriteCombined } else { Caching::Cached };
        let taken = self.take(caching, out);

        self.stats.reused -= taken as u64;
        self.stats.given_back += taken as u64;

        (taken, caching)
    }
}
