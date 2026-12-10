//! Module: slate_xtx::device::discovery_read
//! Purpose: copy the IP discovery binary from the top of VRAM through the MM index window.
//! Created: 2026-12-09
//! Ported from: amdgpu_discovery.c amdgpu_discovery_get_tmr_info and amdgpu_device.c
//! amdgpu_device_mm_access, Linux 7.4-rc6.
//! Architecture: device::probe calls this after the register BAR is mapped, through the
//! Registers trait it implements with one bridge call per access. The result goes to
//! discovery::parse; this module owns only the location and the index/data sequence.

use crate::device::bars;
use crate::device::discovery;
use crate::error::Error;

// These register offsets are read before the IP map exists, so upstream hard-codes
// them in amdgpu_discovery.c. tests/core/regs.rs checks each one against the generated
// nbio_4_3_0 table resolved with the reference card's NBIF base addresses.

/// mmRCC_CONFIG_MEMSIZE, amdgpu_discovery.c: VRAM size in MiB (dword offset).
pub const MM_RCC_CONFIG_MEMSIZE: u32 = 0xDE3;
/// mmMM_INDEX, amdgpu_discovery.c: low 31 bits of the VRAM byte address (dword offset).
pub const MM_INDEX: u32 = 0x0;
/// mmMM_DATA, amdgpu_discovery.c: data window for the address in MM_INDEX (dword offset).
pub const MM_DATA: u32 = 0x1;
/// mmMM_INDEX_HI, amdgpu_discovery.c: address bits above bit 30 (dword offset).
pub const MM_INDEX_HI: u32 = 0x6;

/// mmDRIVER_SCRATCH_0..2, amdgpu_discovery.c: firmware-reported table location and size.
pub const MM_DRIVER_SCRATCH_0: u32 = 0x94;
pub const MM_DRIVER_SCRATCH_1: u32 = 0x95;
pub const MM_DRIVER_SCRATCH_2: u32 = 0x96;

/// MM_INDEX bit that selects VRAM rather than registers, as amdgpu_device_mm_access sets it.
pub const MM_INDEX_VRAM_APERTURE: u32 = 0x8000_0000;

/// MM_INDEX holds address bits 0 to 30; MM_INDEX_HI holds the rest.
pub const MM_INDEX_HI_SHIFT: u32 = 31;

/// DISCOVERY_TMR_SIZE and DISCOVERY_TMR_OFFSET from amdgpu_discovery.h.
pub const DISCOVERY_TMR_SIZE: usize = 10 << 10;
pub const DISCOVERY_TMR_OFFSET: u64 = 64 << 10;

/// A dead or unplugged device reads all ones.
const REGISTER_READ_FAILED: u32 = u32::MAX;

const DWORD_BYTES: usize = 4;

/// Dword access to the register BAR.
pub trait Registers {
    fn read(&mut self, dword: u32) -> Result<u32, Error>;
    fn write(&mut self, dword: u32, value: u32) -> Result<(), Error>;
}

/// Why the binary could not be copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    /// RCC_CONFIG_MEMSIZE read zero (table in system memory) or all ones (device gone).
    NoVramSize,
    /// The output buffer is not DISCOVERY_TMR_SIZE bytes.
    BadBuffer,
    /// Neither the default location nor the scratch-register location holds the table.
    NotFound,
    /// The discovery_file parameter is set but amdgpu/ip_discovery.bin could not be loaded.
    FirmwareMissing(Error),
    /// amdgpu/ip_discovery.bin is larger than DISCOVERY_TMR_SIZE or smaller than its header.
    FirmwareTooLarge,
    FirmwareTooSmall,
    /// A register access failed in the bridge.
    Register(Error),
}

/// RCC_CONFIG_MEMSIZE: VRAM size in MiB. Zero (table in system memory) and all ones
/// (device gone) are refused.
pub fn vram_size_mib<R: Registers>(registers: &mut R) -> Result<u32, ReadError> {
    let memsize = registers.read(MM_RCC_CONFIG_MEMSIZE).map_err(ReadError::Register)?;

    if memsize == 0 || memsize == REGISTER_READ_FAILED {
        return Err(ReadError::NoVramSize);
    }

    Ok(memsize)
}

/// VRAM byte address of the discovery binary: 64 KiB below the top of VRAM.
pub fn discovery_offset<R: Registers>(registers: &mut R) -> Result<u64, ReadError> {
    let memsize = vram_size_mib(registers)?;

    bars::vram_bytes(memsize).checked_sub(DISCOVERY_TMR_OFFSET).ok_or(ReadError::NoVramSize)
}

/// Copies output.len() bytes of VRAM starting at start, one dword per index write.
/// Runs at probe, before any other user of the index window exists, so no lock is needed.
pub fn copy_vram<R: Registers>(registers: &mut R, start: u64, output: &mut [u8]) -> Result<(), ReadError> {
    let mut high = None;

    for (index, chunk) in output.as_chunks_mut::<DWORD_BYTES>().0.iter_mut().enumerate() {
        let address = start + (index * DWORD_BYTES) as u64;
        let address_high = (address >> MM_INDEX_HI_SHIFT) as u32;

        registers.write(MM_INDEX, (address as u32) | MM_INDEX_VRAM_APERTURE).map_err(ReadError::Register)?;

        // Like upstream, MM_INDEX_HI is rewritten only when the high bits change.
        if high != Some(address_high) {
            registers.write(MM_INDEX_HI, address_high).map_err(ReadError::Register)?;
            high = Some(address_high);
        }

        let value = registers.read(MM_DATA).map_err(ReadError::Register)?;
        chunk.copy_from_slice(&value.to_le_bytes());
    }

    Ok(())
}

fn has_signature(output: &[u8]) -> bool {
    output.len() >= DWORD_BYTES
        && u32::from_le_bytes([output[0], output[1], output[2], output[3]]) == discovery::BINARY_SIGNATURE
}

/// The location firmware reports in DRIVER_SCRATCH_0..2 when the table is not at the
/// default offset, as amdgpu_discovery_get_tmr_info falls back to on bare metal.
fn scratch_location<R: Registers>(registers: &mut R) -> Result<Option<(u64, usize)>, ReadError> {
    let size = registers.read(MM_DRIVER_SCRATCH_2).map_err(ReadError::Register)? as usize;

    if size == 0 || size as u32 == REGISTER_READ_FAILED {
        return Ok(None);
    }

    let low = registers.read(MM_DRIVER_SCRATCH_0).map_err(ReadError::Register)? as u64;
    let high = registers.read(MM_DRIVER_SCRATCH_1).map_err(ReadError::Register)? as u64;

    Ok(Some(((high << u32::BITS) | low, size)))
}

/// Copies the discovery binary into output, which must be DISCOVERY_TMR_SIZE bytes. Tries
/// 64 KiB below the top of VRAM first, then the location in the scratch registers.
pub fn read_binary<R: Registers>(registers: &mut R, output: &mut [u8]) -> Result<(), ReadError> {
    if output.len() != DISCOVERY_TMR_SIZE {
        return Err(ReadError::BadBuffer);
    }

    let start = discovery_offset(registers)?;
    copy_vram(registers, start, output)?;

    if has_signature(output) {
        return Ok(());
    }

    match scratch_location(registers)? {
        Some((start, size)) if size <= output.len() && size % DWORD_BYTES == 0 => {
            output.fill(0);
            copy_vram(registers, start, &mut output[..size])?;

            if has_signature(output) {
                Ok(())
            } else {
                Err(ReadError::NotFound)
            }
        }
        _ => Err(ReadError::NotFound),
    }
}
