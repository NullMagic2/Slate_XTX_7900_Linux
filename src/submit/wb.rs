//! Module: slate_xtx::submit::wb
//! Purpose: writeback slots: small GPU-written words (fences, read and write pointers).
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_device_wb_init, amdgpu_device_wb_get and
//! amdgpu_device_wb_free, Linux 7.4-rc6.
//! Architecture: one host-pool range (kernel VRAM on a device without a pool) of AMDGPU_MAX_WB slots of 256 bits each; rings
//! and IH take slots at init and give them back at fini.

use super::GpuMemory;
use crate::error::{Error, Result};

/// AMDGPU_MAX_WB: slots of eight dwords each, so 64-bit values never share a cache line half.
pub const MAX_WB: usize = 1024;
pub const WB_SLOT_DWORDS: u32 = 8;
const DWORD_BYTES: u64 = 4;
const BITS_PER_WORD: usize = 64;
const WB_WORDS: usize = MAX_WB / BITS_PER_WORD;
pub const WB_BYTES: u64 = MAX_WB as u64 * WB_SLOT_DWORDS as u64 * DWORD_BYTES;
const WB_ALIGN: u64 = 4096;

/// The writeback page and which slots are taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Writeback {
    /// Kernel memory offset and GPU address of slot 0.
    vram_offset: u64,
    gpu_address: u64,
    used: [u64; WB_WORDS],
}

impl Writeback {
    /// An unallocated table, usable in a static before init.
    pub const EMPTY: Writeback = Writeback { vram_offset: 0, gpu_address: 0, used: [0; WB_WORDS] };

    /// amdgpu_device_wb_init: reserves and zeroes the writeback range.
    pub fn init(mem: &mut impl GpuMemory) -> Result<Writeback> {
        let vram_offset = mem.reserve_host(WB_BYTES, WB_ALIGN)?;
        mem.fill_vram64(vram_offset, 0, WB_BYTES / 8)?;

        Ok(Writeback { vram_offset, gpu_address: mem.vram_gpu_address(vram_offset), used: [0; WB_WORDS] })
    }

    /// amdgpu_device_wb_get: a free slot, returned as its first dword index.
    pub fn get(&mut self) -> Result<u32> {
        for (word_index, word) in self.used.iter_mut().enumerate() {
            if *word != u64::MAX {
                let bit = word.trailing_ones() as usize;
                *word |= 1 << bit;
                return Ok((word_index * BITS_PER_WORD + bit) as u32 * WB_SLOT_DWORDS);
            }
        }

        Err(Error::OutOfMemory)
    }

    /// amdgpu_device_wb_free: gives a slot back; unknown indices are ignored.
    pub fn free(&mut self, dword_index: u32) {
        let slot = (dword_index / WB_SLOT_DWORDS) as usize;

        if slot < MAX_WB {
            self.used[slot / BITS_PER_WORD] &= !(1 << (slot % BITS_PER_WORD));
        }
    }

    /// Slots currently taken.
    pub fn in_use(&self) -> u32 {
        self.used.iter().map(|word| word.count_ones()).sum()
    }

    /// VRAM offset of a dword index, for CPU reads and writes.
    pub fn vram_offset(&self, dword_index: u32) -> u64 {
        self.vram_offset + dword_index as u64 * DWORD_BYTES
    }

    /// GPU address of a dword index, for packets and registers.
    pub fn gpu_address(&self, dword_index: u32) -> u64 {
        self.gpu_address + dword_index as u64 * DWORD_BYTES
    }
}
