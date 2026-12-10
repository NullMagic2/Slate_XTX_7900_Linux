//! Module: slate_xtx::ip
//! Purpose: IP block implementations and the hardware access they share.
//! Created: 2026-12-09
//! Architecture: device::probe registers these blocks with device::ip::IpLifecycle.
//! Blocks reach registers only through the Hardware trait, by generated Reg values
//! resolved against the device's IP map, so no block writes an offset by hand.

pub mod cp_firmware;
pub mod gfx11;
pub mod gfx11_data;
pub mod gfx11_rings;
pub mod gmc11;
pub mod ih6;
pub mod jpeg4;
pub mod mes11;
pub mod mes11_api;
pub mod mqd_v11;
pub mod pm4;
pub mod pptable13;
pub mod psp13;
pub mod psp_report;
pub mod psp_training;
pub mod sdma6;
pub mod smu13;
pub mod soc21;
pub mod thermal13;
pub mod umc810;
pub mod vcn4;
pub mod vmhub;

use crate::device::discovery::IpMap;
use crate::error::{Error, Result};
use crate::regs::{resolve, Reg};

/// Register, delay and VRAM access an IP block needs.
pub trait Hardware {
    fn ip_map(&self) -> &IpMap;
    fn read_dword(&mut self, dword: u32) -> Result<u32>;
    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()>;
    fn delay_us(&mut self, microseconds: u32);
    /// Writes count copies of a 64-bit value to VRAM at a byte offset, through BAR 0.
    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()>;

    /// Instance 0 of reg, plus a dword offset for per-context or per-engine copies.
    fn reg_offset(&self, reg: Reg, offset: u32) -> Result<u32> {
        Ok(resolve(self.ip_map(), reg, 0).map_err(|_| Error::NoDevice)? + offset)
    }

    fn read(&mut self, reg: Reg) -> Result<u32> {
        let dword = self.reg_offset(reg, 0)?;
        self.read_dword(dword)
    }

    fn write(&mut self, reg: Reg, value: u32) -> Result<()> {
        let dword = self.reg_offset(reg, 0)?;
        self.write_dword(dword, value)
    }

    fn write_at(&mut self, reg: Reg, offset: u32, value: u32) -> Result<()> {
        let dword = self.reg_offset(reg, offset)?;
        self.write_dword(dword, value)
    }

    fn read_at(&mut self, reg: Reg, offset: u32) -> Result<u32> {
        let dword = self.reg_offset(reg, offset)?;
        self.read_dword(dword)
    }
}
