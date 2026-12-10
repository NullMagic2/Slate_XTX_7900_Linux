//! Module: slate_xtx::vbios
//! Purpose: find, validate and read the video BIOS, and decide whether to post the card.
//! Created: 2026-12-09
//! Ported from: amdgpu_bios.c (check_atom_bios, VFCT), amdgpu_atomfirmware.c (scratch
//! registers, fb scratch, asic_init, get_vram_info, get_clock_info), amdgpu_atombios.c
//! scratch_need_asic_init and atom.c (VBIOS name, part number, date, version), 7.4-rc6.
//! Architecture: device::probe hands this module the image bytes the bridge copied from
//! ACPI VFCT or the ROM BAR. post runs the PSP bootloader wait and asic_init through
//! atom; the bridge only copies bytes and performs register accesses.

pub mod atom;
pub mod post;
pub mod sources;

use atom::AtomBios;

/// Option ROM signature and the ATOM BIOS header pointer (check_atom_bios).
const ROM_SIGNATURE: [u8; 2] = [0x55, 0xAA];
const ROM_MIN_BYTES: usize = 0x49;
const ROM_HEADER_POINTER: usize = 0x48;
const ROM_HEADER_MAGIC_OFFSET: usize = 4;
const ATOM_MAGIC: &[u8; 4] = b"ATOM";
const ATOM_MAGIC_REVERSED: &[u8; 4] = b"MOTA";

/// UEFI_ACPI_VFCT and VFCT_IMAGE_HEADER layout from atombios.h.
const VFCT_IMAGE_OFFSET: usize = 0x34;
const VFCT_HEADER_BUS: usize = 0;
const VFCT_HEADER_DEVICE: usize = 4;
const VFCT_HEADER_FUNCTION: usize = 8;
const VFCT_HEADER_VENDOR: usize = 12;
const VFCT_HEADER_DEVICE_ID: usize = 14;
const VFCT_HEADER_IMAGE_LENGTH: usize = 24;
const VFCT_HEADER_BYTES: usize = 28;

/// Master data table entries (atom_master_list_of_data_tables_v2_1).
pub const DATA_TABLE_FIRMWAREINFO: usize = 4;
pub const DATA_TABLE_VRAM_USAGE: usize = 11;
pub const DATA_TABLE_SMU_INFO: usize = 8;
pub const DATA_TABLE_VRAM_INFO: usize = 28;
pub const DATA_TABLE_UMC_INFO: usize = 24;

/// Master command table entry for asic_init (atom_master_list_of_command_functions_v2_1).
pub const COMMAND_ASIC_INIT: u8 = 0;

/// atom_firmware_info_v3_x fields; v3_1 to v3_5 share these offsets.
const FIRMWAREINFO_BOOTUP_SCLK: usize = 8;
const FIRMWAREINFO_BOOTUP_MCLK: usize = 12;
const FIRMWAREINFO_SCRATCH_START: usize = 24;
/// firmware_capability (v3_1 and later) and fw_reserved_size_in_kb (v3_4 and v3_5 only).
const FIRMWAREINFO_CAPABILITY: usize = 16;
const FIRMWAREINFO_FW_RESERVED_KB: usize = 84;
const FIRMWAREINFO_FORMAT_V3: u8 = 3;
const FIRMWAREINFO_CONTENT_CAPABILITY: u8 = 1;
const FIRMWAREINFO_CONTENT_RESERVED: [u8; 2] = [4, 5];

/// ATOM_FIRMWARE_CAP_ENABLE_2STAGE_BIST_TRAINING in firmware_capability.
pub const ATOM_FIRMWARE_CAP_ENABLE_2STAGE_BIST_TRAINING: u32 = 0x0000_0400;

/// vram_usagebyfirmware_v2_1 fields and the SR-IOV reservation flag in its address.
const VRAM_USAGE_START_ADDRESS: usize = 4;
const VRAM_USAGE_DRIVER_KB: usize = 10;
const VRAM_OPERATION_FLAGS_SHIFT: u32 = 30;
const VRAM_BLOCK_SRIOV_MSG_SHARE_RESERVATION: u32 = 0x2;
const KIB_SHIFT: u32 = 10;
const VRAM_USAGE_REVISION_WITH_DRIVER_SIZE: (u8, u8) = (2, 1);

/// fb scratch size when the VBIOS does not ask for one (amdgpu_atomfirmware_allocate_fb_scratch).
pub const DEFAULT_FB_SCRATCH_BYTES: usize = 20 * 1024;

/// BIOS scratch register 7 and its ASIC-init-complete bit (ATOM_S7_ASIC_INIT_COMPLETE_MASK).
pub const BIOS_SCRATCH_ASIC_INIT_REGISTER: u32 = 7;
pub const ATOM_S7_ASIC_INIT_COMPLETE_MASK: u32 = 0x0000_0200;

/// Why an image was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VbiosError {
    TooShort,
    BadSignature,
    NoHeader,
    NotAtom,
    NoVfctImage,
    MissingFirmwareInfo,
    /// Neither the ACPI VFCT table nor the ROM BAR held a usable image.
    NotFound,
}

/// Where the card sits on the bus, for matching a VFCT image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciLocation {
    /// Bus number as firmware saw it at boot (fw_sec_busnr of the upstream bridge).
    pub firmware_bus: u8,
    pub slot: u8,
    pub function: u8,
    pub vendor: u16,
    pub device: u16,
}

fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*bytes.get(offset)?, *bytes.get(offset + 1)?]))
}

fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes([
        *bytes.get(offset)?,
        *bytes.get(offset + 1)?,
        *bytes.get(offset + 2)?,
        *bytes.get(offset + 3)?,
    ]))
}

/// Accepts an option ROM that carries an ATOM BIOS, as check_atom_bios does.
pub fn check_atom_bios(image: &[u8]) -> Result<(), VbiosError> {
    if image.len() < ROM_MIN_BYTES {
        return Err(VbiosError::TooShort);
    }

    if image[..ROM_SIGNATURE.len()] != ROM_SIGNATURE {
        return Err(VbiosError::BadSignature);
    }

    let header = u16_at(image, ROM_HEADER_POINTER).ok_or(VbiosError::TooShort)? as usize;

    if header == 0 {
        return Err(VbiosError::NoHeader);
    }

    let magic = image.get(header + ROM_HEADER_MAGIC_OFFSET..header + ROM_HEADER_MAGIC_OFFSET + ATOM_MAGIC.len());

    match magic {
        Some(magic) if magic == ATOM_MAGIC || magic == ATOM_MAGIC_REVERSED => Ok(()),
        Some(_) => Err(VbiosError::NotAtom),
        None => Err(VbiosError::TooShort),
    }
}

/// Finds this card's image in an ACPI VFCT table: returns its offset and length in table.
pub fn find_vfct_image(table: &[u8], location: &PciLocation) -> Result<(usize, usize), VbiosError> {
    let mut offset = u32_at(table, VFCT_IMAGE_OFFSET).ok_or(VbiosError::NoVfctImage)? as usize;

    while offset < table.len() {
        let header = offset;
        offset = offset.checked_add(VFCT_HEADER_BYTES).ok_or(VbiosError::NoVfctImage)?;

        if offset > table.len() {
            return Err(VbiosError::NoVfctImage);
        }

        let length = u32_at(table, header + VFCT_HEADER_IMAGE_LENGTH).ok_or(VbiosError::NoVfctImage)? as usize;
        let image = offset;
        offset = offset.checked_add(length).ok_or(VbiosError::NoVfctImage)?;

        if offset > table.len() {
            return Err(VbiosError::NoVfctImage);
        }

        let matches = u16_at(table, header + VFCT_HEADER_VENDOR) == Some(location.vendor)
            && u16_at(table, header + VFCT_HEADER_DEVICE_ID) == Some(location.device)
            && u32_at(table, header + VFCT_HEADER_BUS) == Some(location.firmware_bus as u32)
            && u32_at(table, header + VFCT_HEADER_DEVICE) == Some(location.slot as u32)
            && u32_at(table, header + VFCT_HEADER_FUNCTION) == Some(location.function as u32);

        if length != 0 && matches {
            check_atom_bios(&table[image..image + length])?;
            return Ok((image, length));
        }
    }

    Err(VbiosError::NoVfctImage)
}

/// Values the post sequence needs from the firmware info table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirmwareInfo {
    pub bootup_sclk_10khz: u32,
    pub bootup_mclk_10khz: u32,
    /// First BIOS scratch register, as a dword register offset.
    pub scratch_register_start: u32,
    /// firmware_capability (amdgpu_atomfirmware_query_firmware_capability); 0 before v3.1.
    pub firmware_capability: u32,
    /// amdgpu_atomfirmware_get_fw_reserved_fb_size: bytes firmware keeps at the top of VRAM.
    pub fw_reserved_bytes: u64,
}

/// Reads the firmware info table (amdgpu_atomfirmware_scratch_regs_init and asic_init).
pub fn firmware_info(bios: &AtomBios<'_>) -> Result<FirmwareInfo, VbiosError> {
    let table = bios.data_table(DATA_TABLE_FIRMWAREINFO).ok_or(VbiosError::MissingFirmwareInfo)?;
    let field = |offset: usize| bios.u32(table + offset).map_err(|_| VbiosError::MissingFirmwareInfo);
    let (format, content) = bios.revision(table).unwrap_or((0, 0));

    let firmware_capability = if format > FIRMWAREINFO_FORMAT_V3
        || (format == FIRMWAREINFO_FORMAT_V3 && content >= FIRMWAREINFO_CONTENT_CAPABILITY)
    {
        field(FIRMWAREINFO_CAPABILITY)?
    } else {
        0
    };

    let fw_reserved_bytes = if format == FIRMWAREINFO_FORMAT_V3 && FIRMWAREINFO_CONTENT_RESERVED.contains(&content) {
        (field(FIRMWAREINFO_FW_RESERVED_KB)? as u64) << KIB_SHIFT
    } else {
        0
    };

    Ok(FirmwareInfo {
        bootup_sclk_10khz: field(FIRMWAREINFO_BOOTUP_SCLK)?,
        bootup_mclk_10khz: field(FIRMWAREINFO_BOOTUP_MCLK)?,
        scratch_register_start: field(FIRMWAREINFO_SCRATCH_START)?,
        firmware_capability,
        fw_reserved_bytes,
    })
}

/// Size of the ATOM fb scratch area the VBIOS asks the driver for.
pub fn fb_scratch_bytes(bios: &AtomBios<'_>) -> usize {
    let requested = bios.data_table(DATA_TABLE_VRAM_USAGE).and_then(|table| {
        let (format, content) = bios.revision(table)?;

        // Only revision 2.1 carries a driver size; 2.2 and later leave the default.
        if (format, content) != VRAM_USAGE_REVISION_WITH_DRIVER_SIZE {
            return None;
        }

        let start = bios.u32(table + VRAM_USAGE_START_ADDRESS).ok()?;

        if start >> VRAM_OPERATION_FLAGS_SHIFT == VRAM_BLOCK_SRIOV_MSG_SHARE_RESERVATION {
            return None;
        }

        Some((bios.u16(table + VRAM_USAGE_DRIVER_KB).ok()? as usize) << KIB_SHIFT)
    });

    match requested {
        Some(bytes) if bytes > 0 => bytes,
        _ => DEFAULT_FB_SCRATCH_BYTES,
    }
}

/// True when BIOS scratch register 7 lacks the ASIC-init-complete bit.
pub fn scratch_needs_asic_init(scratch_register_7: u32) -> bool {
    scratch_register_7 & ATOM_S7_ASIC_INIT_COMPLETE_MASK == 0
}

/// smu_info core_refclk_10khz: the same offset in atom_smu_info_v3_1 and v4_0.
const SMU_INFO_CORE_REFCLK: usize = 16;
const SMU_INFO_FORMATS: [u8; 2] = [3, 4];

/// amdgpu_atomfirmware_get_clock_info's spll reference: the GPU counter clock in 10 kHz
/// units (soc21_get_xclk), zero without an smu_info table it knows.
pub fn core_refclk_10khz(bios: &AtomBios<'_>) -> u32 {
    let Some(table) = bios.data_table(DATA_TABLE_SMU_INFO) else {
        return 0;
    };

    match bios.revision(table) {
        Some((format, _)) if SMU_INFO_FORMATS.contains(&format) => bios.u32(table + SMU_INFO_CORE_REFCLK).unwrap_or(0),
        _ => 0,
    }
}

/// atom_vram_info_header_v3_0 fields; the width is channel_num * 16 there.
const VRAM_INFO_V30_MEMORY_TYPE: usize = 24;
const VRAM_INFO_V30_CHANNEL_NUM: usize = 25;
const VRAM_INFO_V30_CHANNEL_BITS: u32 = 16;
/// atom_vram_info_header_v2_3 to v2_6: module count, then the modules.
const VRAM_INFO_V2_MODULE_NUM: usize = 20;
const VRAM_INFO_V2_MODULES: usize = 24;
/// atom_vram_module_v9 and v10 (v2_3, v2_4, v2_6) and v11 (v2_5) field offsets:
/// module size, memory type, channel count and the log2 channel width.
const VRAM_MODULE_V9_FIELDS: [usize; 4] = [20, 23, 24, 25];
const VRAM_MODULE_V11_FIELDS: [usize; 4] = [10, 13, 14, 15];

/// enum atom_dgpu_vram_type and the AMDGPU_VRAM_TYPE_* values it maps to.
const ATOM_DGPU_VRAM_TYPE_GDDR5: u8 = 0x50;
const ATOM_DGPU_VRAM_TYPE_HBM2: u8 = 0x60;
const ATOM_DGPU_VRAM_TYPE_HBM2E: u8 = 0x61;
const ATOM_DGPU_VRAM_TYPE_GDDR6: u8 = 0x70;
const ATOM_DGPU_VRAM_TYPE_HBM3: u8 = 0x80;
const ATOM_DGPU_VRAM_TYPE_HBM3E: u8 = 0x81;
pub const AMDGPU_VRAM_TYPE_UNKNOWN: u32 = 0;
pub const AMDGPU_VRAM_TYPE_GDDR5: u32 = 5;
pub const AMDGPU_VRAM_TYPE_HBM: u32 = 6;
pub const AMDGPU_VRAM_TYPE_GDDR6: u32 = 9;
pub const AMDGPU_VRAM_TYPE_HBM3E: u32 = 13;

/// convert_atom_mem_type_to_vram_type for a dGPU.
fn vram_type(atom_type: u8) -> u32 {
    match atom_type {
        ATOM_DGPU_VRAM_TYPE_GDDR5 => AMDGPU_VRAM_TYPE_GDDR5,
        ATOM_DGPU_VRAM_TYPE_HBM2 | ATOM_DGPU_VRAM_TYPE_HBM2E | ATOM_DGPU_VRAM_TYPE_HBM3 => AMDGPU_VRAM_TYPE_HBM,
        ATOM_DGPU_VRAM_TYPE_GDDR6 => AMDGPU_VRAM_TYPE_GDDR6,
        ATOM_DGPU_VRAM_TYPE_HBM3E => AMDGPU_VRAM_TYPE_HBM3E,
        _ => AMDGPU_VRAM_TYPE_UNKNOWN,
    }
}

/// amdgpu_atomfirmware_get_vram_info for a dGPU: (AMDGPU_VRAM_TYPE_*, bus width in bits).
/// module_id is BIOS scratch 4 bits 23:16, which only the v2 tables use; None when the
/// table is absent or of an unknown revision (upstream's EINVAL leaves both at zero).
pub fn vram_info(bios: &AtomBios<'_>, module_id: u8) -> Option<(u32, u32)> {
    let table = bios.data_table(DATA_TABLE_VRAM_INFO)?;
    let byte = |offset: usize| bios.u8(table + offset).ok();

    let fields = match bios.revision(table)? {
        (3, 0) => {
            let channels = byte(VRAM_INFO_V30_CHANNEL_NUM)? as u32;
            return Some((vram_type(byte(VRAM_INFO_V30_MEMORY_TYPE)?), channels * VRAM_INFO_V30_CHANNEL_BITS));
        }
        (2, 3 | 4 | 6) => VRAM_MODULE_V9_FIELDS,
        (2, 5) => VRAM_MODULE_V11_FIELDS,
        _ => return None,
    };

    let [size, memory_type, channel_num, channel_width] = fields;
    let module_id = if module_id > byte(VRAM_INFO_V2_MODULE_NUM)? { 0 } else { module_id };
    let mut module = table + VRAM_INFO_V2_MODULES;
    for _ in 0..module_id {
        module += bios.u16(module + size).ok()? as usize;
    }

    let channels = bios.u8(module + channel_num).ok()? as u32;
    let width = 1u32.checked_shl(bios.u8(module + channel_width).ok()? as u32)?;
    Some((vram_type(bios.u8(module + memory_type).ok()?), channels * width))
}

/// atom.h STRLEN_LONG and STRLEN_NORMAL: the sizes of the struct atom_context strings.
pub const VBIOS_NAME_BYTES: usize = 64;
pub const VBIOS_SHORT_BYTES: usize = 32;
/// atomfirmware.h image offsets of the string count, string list and date, the part
/// number fallback, the ROM header pointer, and the strings atom.c searches for.
const OFFSET_TO_GET_ATOMBIOS_NUMBER_OF_STRINGS: usize = 0x2f;
const OFFSET_TO_GET_ATOMBIOS_STRING_START: usize = 0x6e;
const OFFSET_TO_VBIOS_PART_NUMBER: usize = 0x80;
const OFFSET_TO_VBIOS_DATE: usize = 0x50;
const OFFSET_TO_ATOM_ROM_HEADER_POINTER: usize = 0x48;
const BIOS_ATOM_PREFIX: &[u8] = b"ATOMBIOS";
const BIOS_VERSION_PREFIX: &[u8] = b"ATOMBIOSBK-AMD";
/// "ATOMBIOSBK-AMD VER" precedes the version string.
const BIOS_VERSION_SKIP: usize = 18;
const BIOS_STRING_LENGTH: usize = 43;
const NO_NAME: &[u8] = b"--N/A--";
/// atom_find_str_in_rom's default search window and string limit.
const STRING_SEARCH_START: usize = 3;
const STRING_SEARCH_END: usize = 1024;
const STRING_SEARCH_MAX: usize = 64;
/// ATOM_FIRMWARE_INFO ulFirmwareRevision, after the common table header.
const FIRMWARE_REVISION: usize = 4;
/// atom_get_vbios_date: "20YY/MM/DD HH:MM" from the "MM/DD/YY HH:MM" in the image.
const DATE_SOURCE_BYTES: usize = 14;
const DATE_LAYOUT: [Option<usize>; 16] = [
    None,
    None,
    Some(6),
    Some(7),
    None,
    Some(0),
    Some(1),
    None,
    Some(3),
    Some(4),
    None,
    Some(9),
    Some(10),
    Some(11),
    Some(12),
    Some(13),
];
const DATE_FIXED: &[u8; 16] = b"20??/??/?? ?????";

/// The struct atom_context strings INFO VBIOS_INFO reports (drm_amdgpu_info_vbios).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosStrings {
    pub name: [u8; VBIOS_NAME_BYTES],
    pub part_number: [u8; VBIOS_NAME_BYTES],
    pub version: u32,
    pub version_string: [u8; VBIOS_SHORT_BYTES],
    pub date: [u8; VBIOS_SHORT_BYTES],
}

impl Default for VbiosStrings {
    fn default() -> VbiosStrings {
        VbiosStrings {
            name: [0; VBIOS_NAME_BYTES],
            part_number: [0; VBIOS_NAME_BYTES],
            version: 0,
            version_string: [0; VBIOS_SHORT_BYTES],
            date: [0; VBIOS_SHORT_BYTES],
        }
    }
}

/// atom_find_str_in_rom: the first offset in start..=end where text begins.
fn find_in_rom(image: &[u8], text: &[u8], start: usize, end: usize) -> Option<usize> {
    let text = &text[..text.len().min(STRING_SEARCH_MAX)];
    (start..=end).find(|offset| image.get(*offset..offset + text.len()) == Some(text))
}

fn le16(image: &[u8], offset: usize) -> Option<usize> {
    Some(u16::from_le_bytes([*image.get(offset)?, *image.get(offset + 1)?]) as usize)
}

/// atom_get_vbios_name: the string after the str_num ATOM strings and a CR LF, with
/// trailing spaces cut.
fn vbios_name(image: &[u8], out: &mut [u8; VBIOS_NAME_BYTES]) {
    let found = (|| {
        if OFFSET_TO_GET_ATOMBIOS_STRING_START + 1 >= image.len() {
            return None;
        }
        let count = *image.get(OFFSET_TO_GET_ATOMBIOS_NUMBER_OF_STRINGS)?;
        if count == 0 {
            return None;
        }
        let mut at = le16(image, OFFSET_TO_GET_ATOMBIOS_STRING_START)?;
        if at >= image.len() {
            return None;
        }
        for _ in 0..count {
            while at < image.len() && image[at] != 0 {
                at += 1;
            }
            at += 1;
        }
        at += 2;
        let rest = image.get(at..)?;
        let length = rest
            .iter()
            .take(VBIOS_NAME_BYTES - 1)
            .position(|byte| *byte == 0)
            .unwrap_or(rest.len().min(VBIOS_NAME_BYTES - 1));
        Some(&rest[..length])
    })();

    match found {
        Some(name) => {
            let trimmed = name.iter().rposition(|byte| *byte != b' ').map_or(0, |last| last + 1);
            out[..trimmed].copy_from_slice(&name[..trimmed]);
        }
        None => out[..NO_NAME.len()].copy_from_slice(NO_NAME),
    }
}

/// atom_get_vbios_pn: the first ATOM string (or the fixed part number offset), else the
/// text from "ATOMBIOS" on (upstream skips the prefix only when it is not found, which
/// cannot work, so that case reports nothing), up to 43 printable characters.
fn vbios_part_number(image: &[u8], out: &mut [u8; VBIOS_NAME_BYTES]) {
    let mut at = if image.get(OFFSET_TO_GET_ATOMBIOS_NUMBER_OF_STRINGS).copied().unwrap_or(0) != 0 {
        le16(image, OFFSET_TO_GET_ATOMBIOS_STRING_START)
    } else {
        Some(OFFSET_TO_VBIOS_PART_NUMBER)
    }
    .filter(|at| *at < image.len());

    if at.is_none_or(|at| image[at] == 0) {
        at = find_in_rom(image, BIOS_ATOM_PREFIX, STRING_SEARCH_START, STRING_SEARCH_END);
    }
    let Some(mut at) = at else {
        return;
    };
    if image[at] == 0 {
        at += 1;
    }

    let printable = |byte: &u8| (b' '..=b'z').contains(byte);
    for (index, byte) in image.iter().skip(at).take(BIOS_STRING_LENGTH).take_while(|byte| printable(byte)).enumerate() {
        out[index] = *byte;
    }
}

/// atom_get_vbios_date.
fn vbios_date(image: &[u8], out: &mut [u8; VBIOS_SHORT_BYTES]) {
    let Some(source) = image.get(OFFSET_TO_VBIOS_DATE..OFFSET_TO_VBIOS_DATE + DATE_SOURCE_BYTES) else {
        return;
    };

    for (index, place) in DATE_LAYOUT.iter().enumerate() {
        out[index] = match place {
            Some(from) => source[*from],
            None => DATE_FIXED[index],
        };
    }
}

/// atom_get_vbios_version: 32 bytes after "ATOMBIOSBK-AMD VER", searched between the
/// string list and the ROM header.
fn vbios_version_string(image: &[u8], out: &mut [u8; VBIOS_SHORT_BYTES]) {
    let mut start = le16(image, OFFSET_TO_GET_ATOMBIOS_STRING_START).unwrap_or(0);
    let mut end = le16(image, OFFSET_TO_ATOM_ROM_HEADER_POINTER).unwrap_or(0);
    if end <= start {
        start = STRING_SEARCH_START;
        end = STRING_SEARCH_END;
    }

    let found = find_in_rom(image, BIOS_VERSION_PREFIX, start, end).map(|at| at + BIOS_VERSION_SKIP);
    if let Some(bytes) = found.and_then(|at| image.get(at..at + VBIOS_SHORT_BYTES)) {
        out.copy_from_slice(bytes);
    }
}

/// The strings amdgpu_atom_parse records, and ulFirmwareRevision as the version.
pub fn vbios_strings(bios: &AtomBios<'_>) -> VbiosStrings {
    let image = bios.image();
    let version =
        bios.data_table(DATA_TABLE_FIRMWAREINFO).map_or(0, |table| bios.u32(table + FIRMWARE_REVISION).unwrap_or(0));
    let mut strings = VbiosStrings { version, ..VbiosStrings::default() };

    vbios_name(image, &mut strings.name);
    vbios_part_number(image, &mut strings.part_number);
    vbios_date(image, &mut strings.date);
    vbios_version_string(image, &mut strings.version_string);
    strings
}

/// ATOM_FIRMWARE_CAP_SRAM_ECC in firmware_capability.
pub const ATOM_FIRMWARE_CAP_SRAM_ECC: u32 = 0x0000_0200;
/// umc_info umc_config and umc_config1 bits (UMC_CONFIG__DEFAULT_MEM_ECC_ENABLE and
/// UMC_CONFIG1__ENABLE_ECC_CAPABLE).
pub const UMC_CONFIG_DEFAULT_MEM_ECC_ENABLE: u32 = 0x0000_0002;
pub const UMC_CONFIG1_ENABLE_ECC_CAPABLE: u32 = 0x0001_0000;
/// The u8 umc_config and the u32 umc_config1 in atom_umc_info_v3_x and v4_0.
const UMC_INFO_CONFIG: usize = 27;
const UMC_INFO_CONFIG1: usize = 52;
const UMC_INFO_FORMAT_V3: u8 = 3;
const UMC_INFO_FORMAT_V4: u8 = 4;
const UMC_INFO_V3_CONTENTS: [u8; 3] = [1, 2, 3];
const UMC_INFO_V3_CONTENT_CONFIG1: u8 = 3;
const UMC_INFO_V4_CONTENT: u8 = 0;

/// What the VBIOS says about ECC (amdgpu_atomfirmware_mem_ecc_supported and
/// sram_ecc_supported); RAS asks for it once at probe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EccCaps {
    pub mem_ecc: bool,
    pub sram_ecc: bool,
    /// adev->ras_default_ecc_enabled: ECC is on by default, not just possible.
    pub default_ecc_enabled: bool,
}

impl EccCaps {
    pub const NONE: EccCaps = EccCaps { mem_ecc: false, sram_ecc: false, default_ecc_enabled: false };
}

/// Reads ECC capability from umc_info (v3.1 to v3.3 and v4.0) and firmware_capability.
/// Unknown revisions report no memory ECC, as upstream does.
pub fn ecc_caps(bios: &AtomBios<'_>) -> EccCaps {
    let sram_ecc = firmware_info(bios).is_ok_and(|info| info.firmware_capability & ATOM_FIRMWARE_CAP_SRAM_ECC != 0);
    let mut caps = EccCaps { sram_ecc, ..EccCaps::NONE };

    let Some(table) = bios.data_table(DATA_TABLE_UMC_INFO) else {
        return caps;
    };
    let config = bios.u8(table + UMC_INFO_CONFIG).map_or(0, |value| value as u32);
    let config1 = || bios.u32(table + UMC_INFO_CONFIG1).unwrap_or(0);
    let default_on = config & UMC_CONFIG_DEFAULT_MEM_ECC_ENABLE != 0;

    match bios.revision(table) {
        Some((UMC_INFO_FORMAT_V3, content)) if UMC_INFO_V3_CONTENTS.contains(&content) => {
            if content == UMC_INFO_V3_CONTENT_CONFIG1 {
                caps.mem_ecc = default_on || config1() & UMC_CONFIG1_ENABLE_ECC_CAPABLE != 0;
                caps.default_ecc_enabled = default_on;
            } else {
                caps.mem_ecc = default_on;
            }
        }
        Some((UMC_INFO_FORMAT_V4, UMC_INFO_V4_CONTENT)) => {
            caps.mem_ecc = config1() & UMC_CONFIG1_ENABLE_ECC_CAPABLE != 0;
            caps.default_ecc_enabled = default_on;
        }
        _ => {}
    }

    caps
}

/// atom_firmware_info_v3_4 ras_rom_i2c_slave_addr, present from content revision 4.
const FIRMWAREINFO_RAS_ROM_I2C_ADDRESS: usize = 51;
const FIRMWAREINFO_CONTENT_RAS_ROM: u8 = 4;
/// ATOM_FIRMWARE_CAP_DYNAMIC_BOOT_CFG_ENABLE: PSP keeps a boot config (GECC) setting.
pub const ATOM_FIRMWARE_CAP_DYNAMIC_BOOT_CFG_ENABLE: u32 = 0x0002_0000;

/// amdgpu_atomfirmware_ras_rom_addr: the wire address of the RAS EEPROM, when firmware
/// info v3.4 or later names one (zero means none).
pub fn ras_rom_i2c_address(bios: &AtomBios<'_>) -> Option<u8> {
    let table = bios.data_table(DATA_TABLE_FIRMWAREINFO)?;
    let (format, content) = bios.revision(table)?;
    let recent = format > FIRMWAREINFO_FORMAT_V3
        || (format == FIRMWAREINFO_FORMAT_V3 && content >= FIRMWAREINFO_CONTENT_RAS_ROM);
    if !recent {
        return None;
    }
    bios.u8(table + FIRMWAREINFO_RAS_ROM_I2C_ADDRESS).ok().filter(|address| *address != 0)
}

/// amdgpu_atomfirmware_dynamic_boot_config_supported.
pub fn dynamic_boot_config(bios: &AtomBios<'_>) -> bool {
    firmware_info(bios).is_ok_and(|info| info.firmware_capability & ATOM_FIRMWARE_CAP_DYNAMIC_BOOT_CFG_ENABLE != 0)
}
