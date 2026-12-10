//! Module: slate_xtx::memory::onchip
//! Purpose: the on-chip GDS, GWS and OA pools that GEM buffers of those domains reserve.
//! Created: 2026-12-09
//! Ported from: gfx_v11_0.c gfx_v11_0_set_gds_init (pool sizes), amdgpu_object.c
//! amdgpu_bo_create (one unit per "page", GDS in multiples of 4) and amdgpu_ttm.c
//! amdgpu_ttm_init_on_chip (range managers), Linux 7.4-rc6.
//! Architecture: placement.rs takes ranges here for GEM_CREATE in those domains; the
//! buffers never move and have no backing memory. CS reads the range from BoRef as
//! upstream reads amdgpu_bo_gpu_offset and amdgpu_bo_size shifted by PAGE_SHIFT.

use core::ops::DerefMut;

use crate::error::{Error, Result};

/// GC 11 pool sizes in units: GDS bytes, GWS and OA entries.
pub const GDS_UNITS: u32 = 0x1000;
pub const GWS_UNITS: u32 = 64;
pub const OA_UNITS: u32 = 16;

/// GDS sizes and alignments are rounded to 4 bytes.
pub const GDS_GRANULE: u64 = 4;

const WORD_BITS: u32 = 64;
const GDS_WORDS: usize = (GDS_UNITS / WORD_BITS) as usize;

/// One of the three on-chip pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnChip {
    Gds,
    Gws,
    Oa,
}

impl OnChip {
    pub const fn units(self) -> u32 {
        match self {
            OnChip::Gds => GDS_UNITS,
            OnChip::Gws => GWS_UNITS,
            OnChip::Oa => OA_UNITS,
        }
    }

    /// First bitmap word of the pool.
    const fn base_word(self) -> usize {
        match self {
            OnChip::Gds => 0,
            OnChip::Gws => GDS_WORDS,
            OnChip::Oa => GDS_WORDS + 1,
        }
    }
}

/// Words of storage the three pool bitmaps need.
pub const ONCHIP_WORDS: usize = GDS_WORDS + 2;

/// Allocation bitmaps of all three pools in caller storage (kept out of the manager
/// struct so it stays small on the kernel stack); a set bit is a taken unit.
pub struct OnChipPools<W: DerefMut<Target = [u64]>> {
    taken: W,
}

impl<W: DerefMut<Target = [u64]>> OnChipPools<W> {
    pub fn new(mut taken: W) -> Result<OnChipPools<W>> {
        if taken.len() < ONCHIP_WORDS {
            return Err(Error::InvalidArgument);
        }

        taken[..ONCHIP_WORDS].fill(0);

        Ok(OnChipPools { taken })
    }

    fn is_taken(&self, pool: OnChip, unit: u32) -> bool {
        let word = self.taken[pool.base_word() + (unit / WORD_BITS) as usize];

        word & (1 << (unit % WORD_BITS)) != 0
    }

    fn set(&mut self, pool: OnChip, start: u32, units: u32, taken: bool) {
        for unit in start..start + units {
            let word = &mut self.taken[pool.base_word() + (unit / WORD_BITS) as usize];
            let bit = 1u64 << (unit % WORD_BITS);

            if taken {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }

    /// First fit of units contiguous units at an alignment (ttm_range_man_alloc).
    pub fn alloc(&mut self, pool: OnChip, units: u32, alignment: u32) -> Option<u32> {
        let alignment = alignment.max(1);
        let limit = pool.units();
        let mut start = 0;

        if units == 0 || units > limit {
            return None;
        }

        while start + units <= limit {
            match (start..start + units).find(|unit| self.is_taken(pool, *unit)) {
                Some(taken) => start = (taken + 1).next_multiple_of(alignment),
                None => {
                    self.set(pool, start, units, true);
                    return Some(start);
                }
            }
        }

        None
    }

    pub fn free(&mut self, pool: OnChip, start: u32, units: u32) {
        if start.checked_add(units).is_some_and(|end| end <= pool.units()) {
            self.set(pool, start, units, false);
        }
    }

    /// Units in use in a pool.
    pub fn used(&self, pool: OnChip) -> u32 {
        (0..pool.units()).filter(|unit| self.is_taken(pool, *unit)).count() as u32
    }
}
