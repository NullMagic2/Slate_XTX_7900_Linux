//! Module: slate_xtx::recovery::vram_magic
//! Purpose: non-evictable reset magic page in the kernel VRAM floor for VRAM-loss checks.
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_device_check_vram_lost and reset magic handling,
//! Linux 7.4-rc6.
//! Architecture: device::probe reserves one 4 KiB page in KernelVram after GMC hw_init
//! so user allocations and eviction can never touch it. Recovery's Verify state reads
//! four spaced words across the page to detect both full and partial VRAM loss (RC11).

use crate::error::{Error, Result};
use crate::submit::{read_vram64, write_vram64, GpuMemory};

/// Page size and alignment for the reset magic page in the kernel floor.
pub const MAGIC_PAGE_BYTES: u64 = 4096;

/// Offsets inside the 4 KiB page checked for full and partial VRAM corruption.
const MAGIC_OFFSETS: [u64; 4] = [0, 1024, 2048, MAGIC_PAGE_BYTES - 8];

/// Non-zero sentinel words written to MAGIC_OFFSETS (SLATEXTX / 7900RST1 / MAGICCHK / FLOOROK1).
const MAGIC_WORDS: [u64; 4] = [
    0x534C_4154_4558_5458,
    0x3739_3030_5253_5431,
    0x4D41_4749_4343_484B,
    0x464C_4F4F_524F_4B31,
];

/// Tracks the reset magic page reserved in the kernel VRAM floor (RC11).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramResetMagic {
    offset: Option<u64>,
}

impl VramResetMagic {
    pub const EMPTY: VramResetMagic = VramResetMagic { offset: None };

    /// Reserves a 4 KiB page in KernelVram (non-evictable kernel floor) and writes the
    /// sentinel words.
    pub fn init<M: GpuMemory + ?Sized>(&mut self, mem: &mut M) -> Result<u64> {
        let offset = match self.offset {
            Some(existing) => existing,
            None => {
                let reserved = mem.reserve_vram(MAGIC_PAGE_BYTES, MAGIC_PAGE_BYTES)?;
                self.offset = Some(reserved);
                reserved
            }
        };

        self.write(mem)?;
        Ok(offset)
    }

    pub fn vram_offset(&self) -> Option<u64> {
        self.offset
    }

    /// Writes the sentinel pattern across the magic page.
    pub fn write<M: GpuMemory + ?Sized>(&self, mem: &mut M) -> Result<()> {
        let base = self.offset.ok_or(Error::NoDevice)?;
        mem.fill_vram64(base, 0, MAGIC_PAGE_BYTES / 8)?;

        for (delta, word) in MAGIC_OFFSETS.iter().zip(MAGIC_WORDS.iter()) {
            write_vram64(mem, base + *delta, *word)?;
        }

        Ok(())
    }

    /// Compares all four sentinel words after an ASIC reset. Returns true when any word
    /// changed (full or partial VRAM loss), then rewrites the page for the next reset.
    pub fn check_and_rewrite<M: GpuMemory + ?Sized>(&self, mem: &mut M) -> Result<bool> {
        let base = self.offset.ok_or(Error::NoDevice)?;
        let mut lost = false;

        for (delta, expected) in MAGIC_OFFSETS.iter().zip(MAGIC_WORDS.iter()) {
            match read_vram64(mem, base + *delta) {
                Ok(actual) if actual == *expected => {}
                _ => {
                    lost = true;
                    break;
                }
            }
        }

        self.write(mem)?;
        Ok(lost)
    }

    pub fn clear(&mut self) {
        self.offset = None;
    }
}
