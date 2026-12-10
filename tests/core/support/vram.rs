//! Module: tests::core::support::vram
//! Purpose: simulate the register BAR's MM index window over a sparse VRAM image.
//! Created: 2026-12-09
//! Architecture: included by tests/core/discovery.rs and tests/core/device.rs; places a
//! discovery image 64 KiB below the top of a simulated VRAM of the reference card's size.

#![allow(dead_code)]

use slate_xtx::device::discovery_read::{
    Registers, DISCOVERY_TMR_OFFSET, DISCOVERY_TMR_SIZE, MM_DATA, MM_DRIVER_SCRATCH_0, MM_DRIVER_SCRATCH_1,
    MM_DRIVER_SCRATCH_2, MM_INDEX, MM_INDEX_HI, MM_INDEX_HI_SHIFT, MM_INDEX_VRAM_APERTURE, MM_RCC_CONFIG_MEMSIZE,
};
use slate_xtx::error::Error;

/// VRAM of the reference RX 7900 XTX in MiB, as RCC_CONFIG_MEMSIZE reports it.
pub const REFERENCE_MEMSIZE_MIB: u32 = 24 * 1024;

const MIB_SHIFT: u32 = 20;
const DWORD_BYTES: u64 = 4;

/// Register BAR double: RCC_CONFIG_MEMSIZE, DRIVER_SCRATCH_0..2 and the MM index window.
pub struct Vram {
    pub memsize_mib: u32,
    pub window: Vec<u8>,
    pub window_start: Option<u64>,
    pub scratch: [u32; 3],
    index: u32,
    index_high: u32,
    pub index_high_writes: usize,
    pub registers_only_reads: usize,
}

impl Vram {
    /// Places image at the discovery location, padded to DISCOVERY_TMR_SIZE.
    pub fn with_discovery(image: &[u8]) -> Vram {
        let mut window = vec![0u8; DISCOVERY_TMR_SIZE];
        window[..image.len()].copy_from_slice(image);

        Vram {
            memsize_mib: REFERENCE_MEMSIZE_MIB,
            window,
            window_start: None,
            scratch: [0; 3],
            index: 0,
            index_high: 0,
            index_high_writes: 0,
            registers_only_reads: 0,
        }
    }

    /// Moves the table to address and reports it through the scratch registers.
    pub fn relocate(&mut self, address: u64, size: u32) {
        self.window_start = Some(address);
        self.scratch = [address as u32, (address >> u32::BITS) as u32, size];
    }

    fn window_start(&self) -> u64 {
        self.window_start.unwrap_or(((self.memsize_mib as u64) << MIB_SHIFT) - DISCOVERY_TMR_OFFSET)
    }
}

impl Registers for Vram {
    fn read(&mut self, dword: u32) -> Result<u32, Error> {
        match dword {
            MM_RCC_CONFIG_MEMSIZE => Ok(self.memsize_mib),
            MM_DRIVER_SCRATCH_0 => Ok(self.scratch[0]),
            MM_DRIVER_SCRATCH_1 => Ok(self.scratch[1]),
            MM_DRIVER_SCRATCH_2 => Ok(self.scratch[2]),
            MM_DATA => {
                if self.index & MM_INDEX_VRAM_APERTURE == 0 {
                    self.registers_only_reads += 1;
                }

                let low = (self.index & !MM_INDEX_VRAM_APERTURE) as u64;
                let address = ((self.index_high as u64) << MM_INDEX_HI_SHIFT) | low;
                let offset = address.wrapping_sub(self.window_start());

                if offset + DWORD_BYTES > self.window.len() as u64 {
                    return Ok(0);
                }

                let at = offset as usize;
                Ok(u32::from_le_bytes([self.window[at], self.window[at + 1], self.window[at + 2], self.window[at + 3]]))
            }
            // Any other register reads as an idle GPU would: zero.
            _ => Ok(0),
        }
    }

    fn write(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        match dword {
            MM_INDEX => self.index = value,
            MM_INDEX_HI => {
                self.index_high = value;
                self.index_high_writes += 1;
            }
            _ => return Err(Error::InvalidArgument),
        }

        Ok(())
    }
}
