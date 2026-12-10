//! Module: slate_xtx::vbios::sources
//! Purpose: VBIOS source order and the reads Rust performs itself (SMUIO ROM, VRAM shadow).
//! Created: 2026-12-09
//! Ported from: amdgpu_bios.c amdgpu_get_bios_dgpu, amdgpu_read_bios_from_vram,
//! amdgpu_read_bios_from_rom and amdgpu_soc15_read_bios_from_rom; nbio_v4_3.c and
//! smuio_v13_0_6.c ROM offsets, Linux 7.4-rc6.
//! Architecture: device::probe walks DGPU_SOURCE_ORDER; copies the bridge makes (ATRM,
//! VFCT, ROM BAR, platform) arrive as buffers, and the register reads happen here.

use super::atom::AtomCard;
use super::VbiosError;
use crate::device::discovery::IpMap;
use crate::regs::nbio_4_3_0::{regs_rom_offset_ctrl, REGS_ROM_OFFSET_CTRL};
use crate::regs::resolve;
use crate::regs::smuio_13_0_6::{ROM_DATA, ROM_INDEX};

/// Where a VBIOS image can come from, in the order upstream tries them for a dGPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VbiosSource {
    /// ACPI ATRM method, for on-board GPUs of hybrid laptops.
    Atrm,
    /// ACPI VFCT table, which UEFI fills for the boot GPU.
    AcpiVfct,
    /// The first 256 KiB of VRAM, where firmware leaves a copy on a posted card.
    VramShadow,
    /// The PCI expansion ROM BAR.
    RomBar,
    /// A platform-provided ROM copy (pdev->rom).
    Platform,
    /// The SPI ROM read through the SMUIO ROM_INDEX and ROM_DATA registers.
    SmuioRom,
}

/// amdgpu_get_bios_dgpu order. SPM is skipped: it exists only on SR-IOV parts with
/// VRAM as system memory, which Slate does not support; soc21_read_disabled_bios is
/// an empty stub upstream. ROM BAR and platform swap when the ROM is not preferred.
pub const DGPU_SOURCE_ORDER: [VbiosSource; 6] = [
    VbiosSource::Atrm,
    VbiosSource::AcpiVfct,
    VbiosSource::VramShadow,
    VbiosSource::RomBar,
    VbiosSource::Platform,
    VbiosSource::SmuioRom,
];

/// ATRM returns the image in 4 KiB pages, at most 256 KiB in all (amdgpu_atrm_get_bios).
pub const ATRM_PAGE_BYTES: u32 = 4096;
pub const ATRM_MAX_BYTES: u64 = 256 * 1024;

/// amdgpu_read_bios_from_vram copies this much from the start of VRAM.
pub const VRAM_SHADOW_BYTES: usize = 256 * 1024;

/// Option ROM header fields (AMD_VBIOS_SIGNATURE and AMD_VBIOS_LENGTH in amdgpu_bios.c).
const ROM_SIGNATURE: [u8; 2] = [0x55, 0xAA];
const ROM_LENGTH_BYTE: usize = 2;
const ROM_LENGTH_SHIFT: u32 = 9;
const AMD_VBIOS_SIGNATURE: &[u8] = b" 761295520";
const AMD_VBIOS_SIGNATURE_OFFSET: usize = 0x30;

/// Header bytes read before the length is known: through the end of the signature.
pub const ROM_HEADER_BYTES: usize = 0x3C;

/// REGS_ROM_OFFSET_CTRL counts 128 KiB units (nbio_v4_3_get_rom_offset, shifted by 17).
const ROM_OFFSET_UNIT_SHIFT: u32 = 17;

const DWORD_BYTES: usize = 4;

/// Image length from an option ROM header, rounded up to dwords, or None when the
/// header lacks the 0x55AA signature or AMD's signature string.
pub fn rom_image_length(header: &[u8]) -> Option<usize> {
    let signature = header.get(AMD_VBIOS_SIGNATURE_OFFSET..AMD_VBIOS_SIGNATURE_OFFSET + AMD_VBIOS_SIGNATURE.len())?;

    if header.get(..ROM_SIGNATURE.len())? != ROM_SIGNATURE || signature != AMD_VBIOS_SIGNATURE {
        return None;
    }

    let length = (*header.get(ROM_LENGTH_BYTE)? as usize) << ROM_LENGTH_SHIFT;

    Some(length.div_ceil(DWORD_BYTES) * DWORD_BYTES)
}

/// Points the SMUIO ROM window at the start of the VBIOS in the SPI ROM.
fn select_rom<C: AtomCard>(card: &mut C, map: &IpMap) -> Result<u32, VbiosError> {
    let control = resolve(map, REGS_ROM_OFFSET_CTRL, 0).map_err(|_| VbiosError::NotFound)?;
    let index = resolve(map, ROM_INDEX, 0).map_err(|_| VbiosError::NotFound)?;
    let data = resolve(map, ROM_DATA, 0).map_err(|_| VbiosError::NotFound)?;
    let offset = regs_rom_offset_ctrl::ROM_OFFSET.get(card.reg_read(control).map_err(|_| VbiosError::NotFound)?);

    card.reg_write(index, offset << ROM_OFFSET_UNIT_SHIFT).map_err(|_| VbiosError::NotFound)?;

    Ok(data)
}

/// Reads output.len() bytes from the SMUIO ROM window; ROM_DATA advances by itself.
pub fn read_smuio_rom<C: AtomCard>(card: &mut C, map: &IpMap, output: &mut [u8]) -> Result<(), VbiosError> {
    let data = select_rom(card, map)?;

    for chunk in output.chunks_mut(DWORD_BYTES) {
        let value = card.reg_read(data).map_err(|_| VbiosError::NotFound)?.to_le_bytes();
        chunk.copy_from_slice(&value[..chunk.len()]);
    }

    Ok(())
}

/// Length of the image in the SMUIO ROM, from its header, as amdgpu_read_bios_from_rom.
pub fn smuio_rom_length<C: AtomCard>(card: &mut C, map: &IpMap) -> Result<usize, VbiosError> {
    let mut header = [0u8; ROM_HEADER_BYTES];

    read_smuio_rom(card, map, &mut header)?;

    rom_image_length(&header).filter(|length| *length > 0).ok_or(VbiosError::BadSignature)
}
