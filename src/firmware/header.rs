//! Module: slate_xtx::firmware::header
//! Purpose: checked reads of AMD firmware headers and the byte ranges they describe.
//! Created: 2026-12-09
//! Ported from: amdgpu_ucode.h (common_firmware_header and the per-engine headers) and
//! amdgpu_ucode.c amdgpu_ucode_validate, Linux 7.4-rc6.
//! Architecture: firmware::catalog reads every Navi 31 blob through FirmwareSource, which
//! the typed FirmwareImage owner implements for the kernel and a byte slice implements
//! for tests. Every offset and size a header names is checked against the file before
//! any caller sees it, so PSP never copies bytes from outside the image.

use crate::error::{Error, Result};
use crate::owners::objects::{FirmwareImage, ObjectBridge};

/// Bytes of struct common_firmware_header.
pub const COMMON_HEADER_BYTES: u32 = 32;

/// Bytes of union amdgpu_firmware_header; MES ucode metadata starts right after it.
pub const FIRMWARE_HEADER_UNION_BYTES: u64 = 0x100;

/// Byte offsets of the common header fields.
const SIZE_BYTES: u64 = 0;
const HEADER_SIZE_BYTES: u64 = 4;
const HEADER_VERSION_MAJOR: u64 = 8;
const HEADER_VERSION_MINOR: u64 = 10;
const IP_VERSION_MAJOR: u64 = 12;
const IP_VERSION_MINOR: u64 = 14;
const UCODE_VERSION: u64 = 16;
const UCODE_SIZE_BYTES: u64 = 20;
const UCODE_ARRAY_OFFSET_BYTES: u64 = 24;
const CRC32: u64 = 28;

/// IEEE 802.3 CRC-32 in reflected form, as the kernel's crc32_le computes it.
const CRC32_POLYNOMIAL: u32 = 0xEDB8_8320;
const CRC32_INITIAL: u32 = 0xFFFF_FFFF;

/// Payload bytes read per step while computing a CRC; kept small for the kernel stack.
const CRC_CHUNK_BYTES: usize = 256;

/// Random access to the bytes of one firmware file.
pub trait FirmwareSource {
    fn size(&self) -> u64;
    fn read(&mut self, offset: u64, output: &mut [u8]) -> Result<()>;
}

/// A firmware file held by its typed owner, read through the bridge.
pub struct ImageSource<'a, B: ObjectBridge> {
    pub image: &'a FirmwareImage,
    pub bridge: &'a mut B,
}

impl<B: ObjectBridge> FirmwareSource for ImageSource<'_, B> {
    fn size(&self) -> u64 {
        self.image.size()
    }

    fn read(&mut self, offset: u64, output: &mut [u8]) -> Result<()> {
        self.image.copy(self.bridge, offset, output)
    }
}

/// A firmware file already in memory, for tools and tests.
pub struct SliceSource<'a>(pub &'a [u8]);

impl FirmwareSource for SliceSource<'_> {
    fn size(&self) -> u64 {
        self.0.len() as u64
    }

    fn read(&mut self, offset: u64, output: &mut [u8]) -> Result<()> {
        let start = usize::try_from(offset).map_err(|_| Error::InvalidArgument)?;
        let end = start.checked_add(output.len()).ok_or(Error::InvalidArgument)?;
        let bytes = self.0.get(start..end).ok_or(Error::InvalidArgument)?;

        output.copy_from_slice(bytes);

        Ok(())
    }
}

/// Why a firmware file was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderError {
    /// The file is shorter than the header it must start with.
    Truncated,
    /// size_bytes disagrees with the file length (amdgpu_ucode_validate).
    SizeMismatch { file: u64, header: u32 },
    /// header_size_bytes is smaller than the common header or larger than the file.
    BadHeaderSize(u32),
    /// The header version is not one the engine's parser knows.
    UnsupportedVersion { major: u16, minor: u16 },
    /// A field the header version needs lies past header_size_bytes.
    FieldOutsideHeader(u64),
    /// A payload or section range runs past the end of the file.
    RangeOutsideFile { offset: u64, size: u64 },
    /// A packed PSP or TA binary count is above the upstream limit.
    TooManyBinaries(u32),
    /// The bridge could not read the file.
    Read(Error),
}

impl HeaderError {
    /// The errno-level error probe reports; every header fault refuses binding.
    pub fn to_error(self) -> Error {
        match self {
            HeaderError::Read(error) => error,
            _ => Error::InvalidArgument,
        }
    }
}

/// A byte range inside a firmware file, checked against its length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Section {
    pub offset: u64,
    pub size: u32,
}

impl Section {
    /// An empty section, as upstream leaves a missing component.
    pub const EMPTY: Section = Section { offset: 0, size: 0 };

    /// True when the section holds bytes (is_psp_fw_valid).
    pub fn is_present(&self) -> bool {
        self.size != 0
    }
}

/// struct common_firmware_header with its file length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommonHeader {
    pub file_size: u64,
    pub size_bytes: u32,
    pub header_size_bytes: u32,
    pub header_version_major: u16,
    pub header_version_minor: u16,
    pub ip_version_major: u16,
    pub ip_version_minor: u16,
    pub ucode_version: u32,
    pub ucode_size_bytes: u32,
    pub ucode_array_offset_bytes: u32,
    pub crc32: u32,
}

/// Reads a little-endian u16 at offset.
pub fn read_u16<S: FirmwareSource>(source: &mut S, offset: u64) -> core::result::Result<u16, HeaderError> {
    let mut bytes = [0; 2];
    source.read(offset, &mut bytes).map_err(HeaderError::Read)?;

    Ok(u16::from_le_bytes(bytes))
}

/// Reads a little-endian u32 at offset.
pub fn read_u32<S: FirmwareSource>(source: &mut S, offset: u64) -> core::result::Result<u32, HeaderError> {
    let mut bytes = [0; 4];
    source.read(offset, &mut bytes).map_err(HeaderError::Read)?;

    Ok(u32::from_le_bytes(bytes))
}

impl CommonHeader {
    /// Reads and validates the common header: the file must be exactly size_bytes long,
    /// as amdgpu_ucode_request requires, and the header and payload must lie inside it.
    pub fn read<S: FirmwareSource>(source: &mut S) -> core::result::Result<CommonHeader, HeaderError> {
        let file_size = source.size();

        if file_size < COMMON_HEADER_BYTES as u64 {
            return Err(HeaderError::Truncated);
        }

        let header = CommonHeader {
            file_size,
            size_bytes: read_u32(source, SIZE_BYTES)?,
            header_size_bytes: read_u32(source, HEADER_SIZE_BYTES)?,
            header_version_major: read_u16(source, HEADER_VERSION_MAJOR)?,
            header_version_minor: read_u16(source, HEADER_VERSION_MINOR)?,
            ip_version_major: read_u16(source, IP_VERSION_MAJOR)?,
            ip_version_minor: read_u16(source, IP_VERSION_MINOR)?,
            ucode_version: read_u32(source, UCODE_VERSION)?,
            ucode_size_bytes: read_u32(source, UCODE_SIZE_BYTES)?,
            ucode_array_offset_bytes: read_u32(source, UCODE_ARRAY_OFFSET_BYTES)?,
            crc32: read_u32(source, CRC32)?,
        };

        if header.size_bytes as u64 != file_size {
            return Err(HeaderError::SizeMismatch { file: file_size, header: header.size_bytes });
        }

        if header.header_size_bytes < COMMON_HEADER_BYTES || header.header_size_bytes as u64 > file_size {
            return Err(HeaderError::BadHeaderSize(header.header_size_bytes));
        }

        header.payload()?;

        Ok(header)
    }

    /// True when the header version is major.minor exactly (amdgpu_ucode_hdr_version).
    pub fn is_version(&self, major: u16, minor: u16) -> bool {
        self.header_version_major == major && self.header_version_minor == minor
    }

    /// The error for a version this engine cannot parse.
    pub fn unsupported(&self) -> HeaderError {
        HeaderError::UnsupportedVersion { major: self.header_version_major, minor: self.header_version_minor }
    }

    /// Checks that a byte range lies inside the file.
    pub fn section(&self, offset: u64, size: u32) -> core::result::Result<Section, HeaderError> {
        let end = offset.checked_add(size as u64).ok_or(HeaderError::RangeOutsideFile { offset, size: size as u64 })?;

        if end > self.file_size {
            return Err(HeaderError::RangeOutsideFile { offset, size: size as u64 });
        }

        Ok(Section { offset, size })
    }

    /// The payload the common header names: ucode_size_bytes at ucode_array_offset_bytes.
    pub fn payload(&self) -> core::result::Result<Section, HeaderError> {
        self.section(self.ucode_array_offset_bytes as u64, self.ucode_size_bytes)
    }

    /// Reads a header field, refusing one that lies past header_size_bytes.
    pub fn field<S: FirmwareSource>(&self, source: &mut S, offset: u64) -> core::result::Result<u32, HeaderError> {
        if offset + 4 > self.header_size_bytes as u64 {
            return Err(HeaderError::FieldOutsideHeader(offset));
        }

        read_u32(source, offset)
    }
}

/// Computes the CRC-32 of a section, one small chunk at a time.
pub fn crc32<S: FirmwareSource>(source: &mut S, section: Section) -> core::result::Result<u32, HeaderError> {
    let mut crc = CRC32_INITIAL;
    let mut chunk = [0; CRC_CHUNK_BYTES];
    let mut done: u64 = 0;

    while done < section.size as u64 {
        let length = (section.size as u64 - done).min(CRC_CHUNK_BYTES as u64) as usize;
        source.read(section.offset + done, &mut chunk[..length]).map_err(HeaderError::Read)?;

        for byte in &chunk[..length] {
            crc ^= *byte as u32;

            for _ in 0..u8::BITS {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (CRC32_POLYNOMIAL & mask);
            }
        }

        done += length as u64;
    }

    Ok(!crc)
}

/// Whether the crc32 field matches the payload. Upstream never checks it, and in
/// linux-firmware 20260319 only the VCN 4.0 blob carries a payload CRC-32, so a
/// mismatch is reported in the firmware table and never refuses a blob; PSP checks
/// each image's signature when it loads it.
pub fn payload_crc_matches<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
) -> core::result::Result<bool, HeaderError> {
    Ok(crc32(source, header.payload()?)? == header.crc32)
}
