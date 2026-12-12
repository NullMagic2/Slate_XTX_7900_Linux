//! Module: slate_xtx::reserve::pool
//! Purpose: the system RAM emergency pool: pages taken at probe and handed out by typed
//! sub-budgets to recovery jobs and IB tests, page-table updates, coredumps and eviction
//! bounce pages, plus the size of the reserved fence objects; the refill replaces pages
//! a user keeps.
//! Created: 2026-12-09
//! Architecture: kernel/reserve.rs keeps one EmergencyPool per device behind the page
//! pool lock, fills it at probe and refills it from the memory work, outside the memory
//! lock. Pages are opaque kernel page handles, as in memory::pool. Only take creates a
//! ReserveGrant, so code that must not use the general allocator can demand one.

use core::ops::DerefMut;

use crate::error::{Error, Result};

/// Pages per MiB of 4 KiB pages.
pub const PAGES_PER_MIB: u64 = 256;

/// The pool size when the reserve_sysram_mb parameter is not given, and its bounds.
pub const DEFAULT_RESERVE_MB: u64 = 96;
pub const MIN_RESERVE_MB: u64 = 16;
pub const MAX_RESERVE_MB: u64 = 1024;

/// Sub-budget shares are counted in 1/SHARE_UNITS of the pool.
const SHARE_UNITS: u64 = 32;

/// Number of page sub-budgets.
pub const RESERVE_USES: usize = 4;

/// Fence objects kept back so job fences never wait on reclaim. Fences are slab objects,
/// not pages, so the bridge keeps them in a mempool of this many (about 0.5 MiB).
pub const FENCE_RESERVE_OBJECTS: u64 = 4096;

/// What a reserve page is for. Each use has its own quota, so a burst of one kind (a
/// big eviction) can never starve another (the recovery path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveUse {
    /// Recovery jobs, the reset path and the ring and IB tests after it (RC17). The IB
    /// tests themselves run from the fixed kernel VRAM IB pool.
    Recovery,
    /// Page-table update staging and page-table pages.
    PageTables,
    /// Device coredumps (RC02).
    Coredump,
    /// System pages that receive a buffer evicted from VRAM under memory pressure.
    Bounce,
}

impl ReserveUse {
    pub const ALL: [ReserveUse; RESERVE_USES] =
        [ReserveUse::Recovery, ReserveUse::PageTables, ReserveUse::Coredump, ReserveUse::Bounce];

    pub const fn index(self) -> usize {
        self as usize
    }

    /// Name used in sysfs and debugfs.
    pub const fn name(self) -> &'static str {
        match self {
            ReserveUse::Recovery => "recovery",
            ReserveUse::PageTables => "page_tables",
            ReserveUse::Coredump => "coredump",
            ReserveUse::Bounce => "bounce",
        }
    }

    /// Share of the pool in 1/32 units; the shares add up to 32. With 96 MiB this is
    /// 36 MiB recovery, 15 page tables, 15 coredump and 30 bounce.
    const fn share(self) -> u64 {
        match self {
            ReserveUse::Recovery => 12,
            ReserveUse::PageTables => 5,
            ReserveUse::Coredump => 5,
            ReserveUse::Bounce => 10,
        }
    }
}

/// Pool size in pages for a reserve_sysram_mb value, clamped to the supported range.
pub fn reserve_pages(megabytes: u64) -> u64 {
    megabytes.clamp(MIN_RESERVE_MB, MAX_RESERVE_MB) * PAGES_PER_MIB
}

/// One sub-budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetStats {
    /// Pages this use may hold at once.
    pub quota: u64,
    /// Pages it holds now, and the most it ever held.
    pub held: u64,
    pub peak: u64,
    /// Requests refused because the quota or the pool ran out.
    pub failures: u64,
    /// Pages kept by their user and replaced by the refill.
    pub consumed: u64,
    /// Consumed pages still waiting for replacement count against this use's quota.
    pub missing: u64,
}

/// Whole-pool counters for sysfs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReserveStats {
    /// Pages the pool is sized for, pages in it now and pages lent out.
    pub target: u64,
    pub available: u64,
    pub held: u64,
    /// Pages the refill still has to replace.
    pub missing: u64,
    pub refilled: u64,
    pub refill_failures: u64,
    pub budgets: [BudgetStats; RESERVE_USES],
}

/// Pages lent from the pool. It is not Clone, and give or consume takes it back, so
/// every grant is returned exactly once.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct ReserveGrant {
    use_: ReserveUse,
    count: u64,
}

impl ReserveGrant {
    pub fn use_(&self) -> ReserveUse {
        self.use_
    }

    pub fn count(&self) -> u64 {
        self.count
    }
}

/// The emergency pool of one device: a stack of page handles in caller storage.
pub struct EmergencyPool<S: DerefMut<Target = [u64]>> {
    pages: S,
    count: usize,
    target: u64,
    budgets: [BudgetStats; RESERVE_USES],
    refilled: u64,
    refill_failures: u64,
}

impl<S: DerefMut<Target = [u64]>> EmergencyPool<S> {
    /// Storage entries a pool of target pages needs.
    pub fn storage_entries(target: u64) -> usize {
        target.max(1) as usize
    }

    /// An empty pool sized for target pages; refill fills it. The quotas split the
    /// target by share, and rounding leftovers go to recovery.
    pub fn new(pages: S, target: u64) -> Result<EmergencyPool<S>> {
        if target == 0 || (pages.len() as u64) < target {
            return Err(Error::InvalidArgument);
        }

        let mut budgets = [BudgetStats::default(); RESERVE_USES];
        let mut given = 0;

        for use_ in ReserveUse::ALL {
            let quota = target * use_.share() / SHARE_UNITS;
            budgets[use_.index()].quota = quota;
            given += quota;
        }

        budgets[ReserveUse::Recovery.index()].quota += target - given;

        Ok(EmergencyPool { pages, count: 0, target, budgets, refilled: 0, refill_failures: 0 })
    }

    pub fn target(&self) -> u64 {
        self.target
    }

    /// Pages in the pool now.
    pub fn available(&self) -> u64 {
        self.count as u64
    }

    /// Pages lent out under grants.
    pub fn held(&self) -> u64 {
        self.budgets.iter().map(|budget| budget.held).sum()
    }

    /// Pages the refill must add to bring the pool back to its target.
    pub fn deficit(&self) -> u64 {
        self.target.saturating_sub(self.available() + self.held())
    }

    /// Adds fresh pages up to the deficit; returns how many it kept. The caller frees
    /// pages[kept..].
    pub fn refill(&mut self, pages: &[u64]) -> usize {
        let kept = pages.len().min(self.deficit() as usize);

        for page in pages[..kept].iter() {
            self.pages[self.count] = *page;
            self.count += 1;
        }

        let mut replaced = kept as u64;
        for budget in &mut self.budgets {
            let pages = replaced.min(budget.missing);
            budget.missing -= pages;
            replaced -= pages;
        }
        self.refilled += kept as u64;

        kept
    }

    /// Records a refill attempt the kernel could not satisfy; the pool keeps working
    /// with fewer pages and the next memory work tries again.
    pub fn note_refill_failure(&mut self) {
        self.refill_failures += 1;
    }

    /// Lends out.len() pages to a use and writes their handles to out. Fails, without
    /// taking anything, when the use's quota or the pool cannot cover the request.
    pub fn take(&mut self, use_: ReserveUse, out: &mut [u64]) -> Result<ReserveGrant> {
        let count = out.len() as u64;
        self.check_request(use_, count)?;
        let budget = &mut self.budgets[use_.index()];

        for slot in out.iter_mut() {
            self.count -= 1;
            *slot = self.pages[self.count];
        }

        budget.held += count;
        budget.peak = budget.peak.max(budget.held);

        Ok(ReserveGrant { use_, count })
    }

    /// Reject oversized arrays before allocating their metadata or mapping partial batches.
    pub fn check_request(&mut self, use_: ReserveUse, count: u64) -> Result<()> {
        let budget = &mut self.budgets[use_.index()];

        if count == 0 {
            return Err(Error::InvalidArgument);
        }

        if count > budget.quota - budget.held - budget.missing || count > self.count as u64 {
            budget.failures += 1;
            return Err(Error::OutOfMemory);
        }

        Ok(())
    }

    /// Ends a grant. returned holds the pages coming back (at most the grant's count);
    /// the rest stay with their user and the refill replaces them.
    pub fn give(&mut self, grant: ReserveGrant, returned: &[u64]) -> Result<()> {
        if returned.len() as u64 > grant.count {
            return Err(Error::InvalidArgument);
        }

        for page in returned.iter() {
            self.pages[self.count] = *page;
            self.count += 1;
        }

        let budget = &mut self.budgets[grant.use_.index()];
        budget.held -= grant.count;
        let consumed = grant.count - returned.len() as u64;
        budget.consumed += consumed;
        budget.missing += consumed;

        Ok(())
    }

    /// Lends out.len() more pages under an existing grant, for a user that fills a
    /// large array in steps; fails, taking nothing, like take.
    pub fn take_more(&mut self, grant: &mut ReserveGrant, out: &mut [u64]) -> Result<()> {
        let more = self.take(grant.use_, out)?;
        grant.count += more.count;

        Ok(())
    }

    /// Returns some of a grant's pages early; the grant shrinks by returned.len().
    pub fn return_pages(&mut self, grant: &mut ReserveGrant, returned: &[u64]) -> Result<()> {
        if returned.len() as u64 > grant.count {
            return Err(Error::InvalidArgument);
        }

        for page in returned.iter() {
            self.pages[self.count] = *page;
            self.count += 1;
        }

        self.budgets[grant.use_.index()].held -= returned.len() as u64;
        grant.count -= returned.len() as u64;

        Ok(())
    }

    /// Ends a grant whose pages all stay with their user.
    pub fn consume(&mut self, grant: ReserveGrant) {
        let _ = self.give(grant, &[]);
    }

    /// Takes up to out.len() pooled pages for freeing at detach; returns the count.
    pub fn drain(&mut self, out: &mut [u64]) -> usize {
        let taken = out.len().min(self.count);

        for slot in out[..taken].iter_mut() {
            self.count -= 1;
            *slot = self.pages[self.count];
        }

        self.target = self.target.saturating_sub(taken as u64);

        taken
    }

    pub fn stats(&self) -> ReserveStats {
        ReserveStats {
            target: self.target,
            available: self.available(),
            held: self.held(),
            missing: self.deficit(),
            refilled: self.refilled,
            refill_failures: self.refill_failures,
            budgets: self.budgets,
        }
    }
}
