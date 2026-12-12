//! Module: slate_xtx::recovery::budget
//! Purpose: reserve-only allocation handle types for the recovery path and coredump.
//! Created: 2026-12-09
//! Architecture: recovery entry points demand a RecoveryGrant or CoredumpGrant that
//! only reserve::pool::EmergencyPool (RS01) can mint, enforcing RC17 at compile time:
//! no general allocation occurs during recovery, and pool exhaustion fails cleanly to
//! DeviceLost without panicking.

use core::ops::DerefMut;

use crate::error::{Error, Result};
use crate::reserve::pool::{EmergencyPool, ReserveGrant, ReserveUse};

/// Pages held by the recovery path during a reset (16 pages = 64 KiB).
pub const RECOVERY_BUDGET_PAGES: usize = 16;

/// Pages held for a devcoredump snapshot (16 pages = 64 KiB cap, RC02).
pub const COREDUMP_BUDGET_PAGES: usize = 16;

/// Proof that recovery obtained its scratch pages from the RS01 emergency pool (RC17).
/// Must be returned to the pool when recovery completes or enters DeviceLost.
#[must_use]
#[derive(Debug)]
pub struct RecoveryGrant {
    grant: ReserveGrant,
    pages: [u64; RECOVERY_BUDGET_PAGES],
    count: usize,
}

impl RecoveryGrant {
    /// Takes count pages (up to RECOVERY_BUDGET_PAGES) from ReserveUse::Recovery.
    pub fn take<S: DerefMut<Target = [u64]>>(pool: &mut EmergencyPool<S>, count: usize) -> Result<RecoveryGrant> {
        if count == 0 || count > RECOVERY_BUDGET_PAGES {
            return Err(Error::InvalidArgument);
        }

        let mut pages = [0u64; RECOVERY_BUDGET_PAGES];
        let grant = pool.take(ReserveUse::Recovery, &mut pages[..count])?;
        Ok(RecoveryGrant { grant, pages, count })
    }

    /// Wraps an already-minted ReserveUse::Recovery grant (for the kernel reserve layer).
    pub fn from_reserve(grant: ReserveGrant, pages: [u64; RECOVERY_BUDGET_PAGES], count: usize) -> Result<RecoveryGrant> {
        if grant.use_() != ReserveUse::Recovery || count == 0 || count > RECOVERY_BUDGET_PAGES || grant.count() != count as u64 {
            return Err(Error::InvalidArgument);
        }

        Ok(RecoveryGrant { grant, pages, count })
    }

    pub fn pages(&self) -> &[u64] {
        &self.pages[..self.count]
    }

    pub fn page_count(&self) -> usize {
        self.count
    }

    /// Returns every borrowed page to the emergency pool.
    pub fn release<S: DerefMut<Target = [u64]>>(self, pool: &mut EmergencyPool<S>) -> Result<()> {
        pool.give(self.grant, &self.pages[..self.count])
    }

    /// Splits out the underlying grant and pages for kernel/reserve.rs to return.
    pub fn into_parts(self) -> (ReserveGrant, [u64; RECOVERY_BUDGET_PAGES], usize) {
        (self.grant, self.pages, self.count)
    }
}

/// Proof that devcoredump obtained its backing pages from ReserveUse::Coredump (RC02, RC17).
#[must_use]
#[derive(Debug)]
pub struct CoredumpGrant {
    grant: ReserveGrant,
    pages: [u64; COREDUMP_BUDGET_PAGES],
    count: usize,
}

impl CoredumpGrant {
    /// Takes count pages (up to COREDUMP_BUDGET_PAGES) from ReserveUse::Coredump.
    pub fn take<S: DerefMut<Target = [u64]>>(pool: &mut EmergencyPool<S>, count: usize) -> Result<CoredumpGrant> {
        if count == 0 || count > COREDUMP_BUDGET_PAGES {
            return Err(Error::InvalidArgument);
        }

        let mut pages = [0u64; COREDUMP_BUDGET_PAGES];
        let grant = pool.take(ReserveUse::Coredump, &mut pages[..count])?;
        Ok(CoredumpGrant { grant, pages, count })
    }

    /// Wraps an already-minted ReserveUse::Coredump grant (for the kernel reserve layer).
    pub fn from_reserve(grant: ReserveGrant, pages: [u64; COREDUMP_BUDGET_PAGES], count: usize) -> Result<CoredumpGrant> {
        if grant.use_() != ReserveUse::Coredump || count == 0 || count > COREDUMP_BUDGET_PAGES || grant.count() != count as u64 {
            return Err(Error::InvalidArgument);
        }

        Ok(CoredumpGrant { grant, pages, count })
    }

    pub fn pages(&self) -> &[u64] {
        &self.pages[..self.count]
    }

    pub fn page_count(&self) -> usize {
        self.count
    }

    /// Returns all pages when the coredump was not handed off (for example, duplicate skipped).
    pub fn release<S: DerefMut<Target = [u64]>>(self, pool: &mut EmergencyPool<S>) -> Result<()> {
        pool.give(self.grant, &self.pages[..self.count])
    }

    /// Only the prefix passed to devcoredump will be freed by its callback.
    /// Return every unused page immediately, without waiting for refill.
    pub fn consume<S: DerefMut<Target = [u64]>>(self, pool: &mut EmergencyPool<S>, used: usize) {
        let _ = pool.give(self.grant, &self.pages[used.min(self.count)..self.count]);
    }

    /// Splits out the underlying grant and pages for kernel/reserve.rs.
    pub fn into_parts(self) -> (ReserveGrant, [u64; COREDUMP_BUDGET_PAGES], usize) {
        (self.grant, self.pages, self.count)
    }
}
