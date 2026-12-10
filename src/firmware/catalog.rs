//! Module: slate_xtx::firmware::catalog
//! Purpose: request, validate and index every Navi 31 firmware file into the ucode table.
//! Created: 2026-12-09
//! Ported from: the init_microcode paths of psp_v13_0.c and amdgpu_psp.c (SOS and TA
//! descriptors), gfx_v11_0.c, amdgpu_gfx.c cp_init_microcode, amdgpu_rlc.c, imu_v11_0.c,
//! amdgpu_mes.c, amdgpu_sdma.c, smu_v13_0.c, amdgpu_vcn.c and amdgpu_dm.c, Linux 7.4-rc6.
//! Architecture: ip::psp13 calls load during early_init and keeps the Firmware value until
//! sw_fini. This module owns file names, the kicker rules, header parsing per engine and
//! the versions FW06 gates read; it never touches hardware.

use super::header::{payload_crc_matches, FIRMWARE_HEADER_UNION_BYTES};
use super::header::{read_u32, CommonHeader, FirmwareSource, HeaderError, ImageSource, Section};
use super::ucode::{BlobId, UcodeId, UcodeTable, BLOB_COUNT, BLOB_IDS};
use crate::device::discovery::{IpMap, VCN_HWID};
use crate::device::identity::PciIdentity;
use crate::error::Error;
use crate::owners::objects::{FirmwareImage, ObjectBridge};

/// Navi 31 file names. Upstream builds them from the discovered IP versions
/// (amdgpu_ucode_ip_version_decode); the ownership check pins those versions, so the
/// names are fixed: gc_11_0_0, psp_13_0_0, smu_13_0_0, sdma_6_0_0, vcn_4_0_0, dcn_3_2_0.
pub mod names {
    pub const PSP_SOS: &str = "amdgpu/psp_13_0_0_sos.bin";
    pub const PSP_SOS_KICKER: &str = "amdgpu/psp_13_0_0_sos_kicker.bin";
    pub const PSP_TA: &str = "amdgpu/psp_13_0_0_ta.bin";
    pub const PSP_TA_KICKER: &str = "amdgpu/psp_13_0_0_ta_kicker.bin";
    pub const GC_PFP: &str = "amdgpu/gc_11_0_0_pfp.bin";
    pub const GC_ME: &str = "amdgpu/gc_11_0_0_me.bin";
    pub const GC_MEC: &str = "amdgpu/gc_11_0_0_mec.bin";
    pub const GC_RLC: &str = "amdgpu/gc_11_0_0_rlc.bin";
    pub const GC_RLC_KICKER: &str = "amdgpu/gc_11_0_0_rlc_kicker.bin";
    pub const GC_RLC_REV_CE: &str = "amdgpu/gc_11_0_0_rlc_1.bin";
    pub const GC_IMU: &str = "amdgpu/gc_11_0_0_imu.bin";
    pub const GC_IMU_KICKER: &str = "amdgpu/gc_11_0_0_imu_kicker.bin";
    pub const GC_MES_SCHED: &str = "amdgpu/gc_11_0_0_mes_2.bin";
    pub const GC_MES_SCHED_FALLBACK: &str = "amdgpu/gc_11_0_0_mes.bin";
    pub const GC_MES_KIQ: &str = "amdgpu/gc_11_0_0_mes1.bin";
    pub const SDMA: &str = "amdgpu/sdma_6_0_0.bin";
    pub const SMU: &str = "amdgpu/smu_13_0_0.bin";
    pub const SMU_KICKER: &str = "amdgpu/smu_13_0_0_kicker.bin";
    pub const VCN: &str = "amdgpu/vcn_4_0_0.bin";
    pub const DMCUB: &str = "amdgpu/dcn_3_2_0_dmcub.bin";
}

/// kicker_device_list in amdgpu_ucode.c: parts that need the kicker firmware variants.
const KICKER_DEVICES: [(u16, u8); 2] = [(0x744B, 0x00), (0x7551, 0xC8)];

/// gfx_v11_0_init_microcode: GC 11.0.0 revision 0xCE boards use gc_11_0_0_rlc_1.bin.
const RLC_REV_CE: u8 = 0xCE;

/// UCODE_MAX_PSP_PACKAGING: ((0x100 - 32 - 4) / 16) * 2 packed binaries at most.
pub const MAX_PSP_PACKAGING: u32 = 26;

/// AMDGPU_MES_VERSION_MASK, and where amdgpu_mes_init_microcode reads the MES version:
/// dword 24 after the header union.
pub const MES_VERSION_MASK: u32 = 0x0000_0fff;
const MES_VERSION_DWORD: u64 = 24;

/// Upstream VCN loading handles at most two firmware instances (amdgpu_vcn_setup_ucode).
const MAX_VCN_FW_INSTANCES: u8 = 2;

const DWORD_BYTES: u64 = 4;

/// Header field offsets past the common header (amdgpu_ucode.h layouts).
mod offsets {
    pub const GFX_FEATURE: u64 = 32;
    pub const GFX_V1_JT_OFFSET: u64 = 36;
    pub const GFX_V1_JT_SIZE: u64 = 40;
    pub const GFX_V2_UCODE_SIZE: u64 = 36;
    pub const GFX_V2_DATA_SIZE: u64 = 44;
    pub const GFX_V2_DATA_OFFSET: u64 = 48;

    pub const RLC_FEATURE: u64 = 32;
    pub const RLC_V2_1_SRLC_VERSION: u64 = 108;
    pub const RLC_V2_1_SRLC_FEATURE: u64 = 112;
    pub const RLC_V2_1_SRLG_VERSION: u64 = 124;
    pub const RLC_V2_1_SRLG_FEATURE: u64 = 128;
    pub const RLC_V2_1_SRLS_VERSION: u64 = 140;
    pub const RLC_V2_1_SRLS_FEATURE: u64 = 144;
    pub const RLC_V2_1_SRLC_SIZE: u64 = 116;
    pub const RLC_V2_1_SRLC_OFFSET: u64 = 120;
    pub const RLC_V2_1_SRLG_SIZE: u64 = 132;
    pub const RLC_V2_1_SRLG_OFFSET: u64 = 136;
    pub const RLC_V2_1_SRLS_SIZE: u64 = 148;
    pub const RLC_V2_1_SRLS_OFFSET: u64 = 152;
    pub const RLC_V2_2_IRAM_SIZE: u64 = 156;
    pub const RLC_V2_2_IRAM_OFFSET: u64 = 160;
    pub const RLC_V2_2_DRAM_SIZE: u64 = 164;
    pub const RLC_V2_2_DRAM_OFFSET: u64 = 168;
    pub const RLC_V2_3_RLCP_VERSION: u64 = 172;
    pub const RLC_V2_3_RLCP_FEATURE: u64 = 176;
    pub const RLC_V2_3_RLCP_SIZE: u64 = 180;
    pub const RLC_V2_3_RLCP_OFFSET: u64 = 184;
    pub const RLC_V2_3_RLCV_VERSION: u64 = 188;
    pub const RLC_V2_3_RLCV_FEATURE: u64 = 192;
    pub const RLC_V2_3_RLCV_SIZE: u64 = 196;
    pub const RLC_V2_3_RLCV_OFFSET: u64 = 200;
    pub const RLC_V2_4_TAP_DELAYS: u64 = 204;
    pub const RLC_V2_5_IRAM_1_SIZE: u64 = 172;
    pub const RLC_V2_5_IRAM_1_OFFSET: u64 = 176;
    pub const RLC_V2_5_DRAM_1_SIZE: u64 = 180;
    pub const RLC_V2_5_DRAM_1_OFFSET: u64 = 184;

    pub const IMU_IRAM_SIZE: u64 = 32;
    pub const IMU_DRAM_SIZE: u64 = 40;

    pub const MES_UCODE_SIZE: u64 = 36;
    pub const MES_UCODE_OFFSET: u64 = 40;
    pub const MES_DATA_SIZE: u64 = 48;
    pub const MES_DATA_OFFSET: u64 = 52;

    pub const SDMA_FEATURE: u64 = 32;
    pub const SDMA_V2_CTX_SIZE: u64 = 36;
    pub const SDMA_V2_CTL_OFFSET: u64 = 48;
    pub const SDMA_V2_CTL_SIZE: u64 = 52;
    pub const SDMA_V3_UCODE_SIZE: u64 = 40;

    pub const DMCUB_INST_CONST: u64 = 32;

    pub const PSP_V1_SOS: u64 = 32;
    pub const PSP_V1_1_TOC: u64 = 44;
    pub const PSP_V1_1_KDB: u64 = 56;
    pub const PSP_V1_2_KDB: u64 = 56;
    pub const PSP_V1_3_SPL: u64 = 68;
    pub const PSP_V1_3_RL: u64 = 80;
    pub const PSP_V2_COUNT: u64 = 32;
    pub const PSP_V2_0_BINS: u64 = 36;
    pub const PSP_V2_1_AUX_INDEX: u64 = 36;
    pub const PSP_V2_1_BINS: u64 = 40;

    pub const TA_V1_XGMI: u64 = 32;
    pub const TA_V1_RAS: u64 = 44;
    pub const TA_V1_HDCP: u64 = 56;
    pub const TA_V1_DTM: u64 = 68;
    pub const TA_V1_SECUREDISPLAY: u64 = 80;
    pub const TA_V2_COUNT: u64 = 32;
    pub const TA_V2_BINS: u64 = 36;
}

/// Bytes of struct psp_fw_bin_desc and psp_fw_legacy_bin_desc.
const BIN_DESC_BYTES: u64 = 16;
const LEGACY_BIN_DESC_BYTES: u64 = 12;

/// enum psp_fw_type values in a packed SOS file.
mod psp_type {
    pub const SOS: u32 = 1;
    pub const SYS_DRV: u32 = 2;
    pub const KDB: u32 = 3;
    pub const TOC: u32 = 4;
    pub const SPL: u32 = 5;
    pub const RL: u32 = 6;
    pub const SOC_DRV: u32 = 7;
    pub const INTF_DRV: u32 = 8;
    pub const DBG_DRV: u32 = 9;
    pub const RAS_DRV: u32 = 10;
    pub const IPKEYMGR_DRV: u32 = 11;
    pub const SPDM_DRV: u32 = 12;
}

/// enum ta_fw_type values in a packed TA file.
mod ta_type {
    pub const ASD: u32 = 1;
    pub const XGMI: u32 = 2;
    pub const RAS: u32 = 3;
    pub const HDCP: u32 = 4;
    pub const DTM: u32 = 5;
    pub const RAP: u32 = 6;
    pub const SECUREDISPLAY: u32 = 7;
    pub const XGMI_AUX: u32 = 8;
}

/// One PSP component (struct psp_bin_desc): its bytes in a blob and its version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PspBin {
    pub section: Section,
    pub fw_version: u32,
    pub feature_version: u32,
}

impl PspBin {
    /// is_psp_fw_valid: the component has bytes.
    pub fn is_valid(&self) -> bool {
        self.section.is_present()
    }
}

/// The bootloader components and TOC carried in the SOS file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SosBinaries {
    pub sos: PspBin,
    pub sys: PspBin,
    pub kdb: PspBin,
    pub toc: PspBin,
    pub spl: PspBin,
    pub rl: PspBin,
    pub soc_drv: PspBin,
    pub intf_drv: PspBin,
    pub dbg_drv: PspBin,
    pub ras_drv: PspBin,
    pub ipkeymgr_drv: PspBin,
    pub spdm_drv: PspBin,
}

/// The trusted applications carried in the TA file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TaBinaries {
    pub asd: PspBin,
    pub xgmi: PspBin,
    pub ras: PspBin,
    pub hdcp: PspBin,
    pub dtm: PspBin,
    pub rap: PspBin,
    pub securedisplay: PspBin,
    pub ta_fw_version: u32,
}

/// Firmware versions from the file headers; FW06 gates and firmware info read these.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FirmwareVersions {
    pub sos: u32,
    pub pfp: u32,
    pub pfp_feature: u32,
    pub me: u32,
    pub me_feature: u32,
    pub mec: u32,
    pub mec_feature: u32,
    pub rlc: u32,
    pub rlc_feature: u32,
    pub rlc_srlc: u32,
    /// The save/restore list versions and features (rlc_srl[cgs]_*_version, INFO FW_VERSION).
    pub rlc_srlc_feature: u32,
    pub rlc_srlg: u32,
    pub rlc_srlg_feature: u32,
    pub rlc_srls: u32,
    pub rlc_srls_feature: u32,
    pub rlcp: u32,
    pub rlcp_feature: u32,
    pub rlcv: u32,
    pub rlcv_feature: u32,
    pub imu: u32,
    /// adev->mes.fw_version for the scheduler and KIQ pipes, read from the ucode.
    pub mes: u32,
    pub mes_kiq: u32,
    pub sdma: u32,
    pub sdma_feature: u32,
    pub smc: u32,
    pub vcn: u32,
    pub dmcub: u32,
    /// The CP runs RS64 microcode (pfp header 2.0), as gfx.rs64_enable.
    pub rs64: bool,
}

/// Why a firmware file was not usable; the name goes to the probe log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureReason {
    Missing(Error),
    Header(HeaderError),
}

/// A firmware failure naming the file, so a missing or corrupt blob is identified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirmwareFailure {
    pub name: &'static str,
    pub reason: FailureReason,
}

impl FirmwareFailure {
    /// The error the IP lifecycle reports; a missing file is ENODEV as upstream remaps it.
    pub fn to_error(self) -> Error {
        match self.reason {
            FailureReason::Missing(_) => Error::NoDevice,
            FailureReason::Header(error) => error.to_error(),
        }
    }
}

/// One requested file: its name and owner, and whether its crc32 field matched.
#[derive(Debug)]
pub struct Blob {
    pub name: &'static str,
    pub image: FirmwareImage,
    pub crc_matches: bool,
}

/// Everything early_init learned about the firmware: the files, the ucode table, the
/// PSP components and the versions. Dropping it releases every image.
#[derive(Debug)]
pub struct Firmware {
    pub blobs: [Option<Blob>; BLOB_COUNT],
    pub ucode: UcodeTable,
    pub sos: SosBinaries,
    pub ta: TaBinaries,
    pub versions: FirmwareVersions,
}

impl Firmware {
    /// No files, usable in a static.
    pub const fn empty() -> Firmware {
        Firmware {
            blobs: [const { None }; BLOB_COUNT],
            ucode: UcodeTable::EMPTY,
            sos: SosBinaries {
                sos: EMPTY_BIN,
                sys: EMPTY_BIN,
                kdb: EMPTY_BIN,
                toc: EMPTY_BIN,
                spl: EMPTY_BIN,
                rl: EMPTY_BIN,
                soc_drv: EMPTY_BIN,
                intf_drv: EMPTY_BIN,
                dbg_drv: EMPTY_BIN,
                ras_drv: EMPTY_BIN,
                ipkeymgr_drv: EMPTY_BIN,
                spdm_drv: EMPTY_BIN,
            },
            ta: TaBinaries {
                asd: EMPTY_BIN,
                xgmi: EMPTY_BIN,
                ras: EMPTY_BIN,
                hdcp: EMPTY_BIN,
                dtm: EMPTY_BIN,
                rap: EMPTY_BIN,
                securedisplay: EMPTY_BIN,
                ta_fw_version: 0,
            },
            versions: FirmwareVersions {
                sos: 0,
                pfp: 0,
                pfp_feature: 0,
                me: 0,
                me_feature: 0,
                mec: 0,
                mec_feature: 0,
                rlc: 0,
                rlc_feature: 0,
                rlc_srlc: 0,
                rlc_srlc_feature: 0,
                rlc_srlg: 0,
                rlc_srlg_feature: 0,
                rlc_srls: 0,
                rlc_srls_feature: 0,
                rlcp: 0,
                rlcp_feature: 0,
                rlcv: 0,
                rlcv_feature: 0,
                imu: 0,
                mes: 0,
                mes_kiq: 0,
                sdma: 0,
                sdma_feature: 0,
                smc: 0,
                vcn: 0,
                dmcub: 0,
                rs64: false,
            },
        }
    }

    /// The image of a blob, if it was loaded.
    pub fn image(&self, blob: BlobId) -> Option<&FirmwareImage> {
        self.blobs[blob as usize].as_ref().map(|blob| &blob.image)
    }

    /// Releases every image and forgets the table (psp_sw_fini and the engines' fini).
    /// Cleared field by field, so no second copy of the table is built on the stack.
    pub fn release(&mut self) {
        for blob in self.blobs.iter_mut() {
            drop(blob.take());
        }

        self.ucode.clear();
        self.sos = SosBinaries::default();
        self.ta = TaBinaries::default();
        self.versions = FirmwareVersions::default();
    }
}

const EMPTY_BIN: PspBin = PspBin { section: Section::EMPTY, fw_version: 0, feature_version: 0 };

/// amdgpu_is_kicker_fw.
pub fn is_kicker(identity: &PciIdentity) -> bool {
    KICKER_DEVICES.iter().any(|(device, revision)| identity.device == *device && identity.revision == *revision)
}

/// Facts about the device that choose files and instances.
#[derive(Clone, Copy, Debug)]
pub struct CatalogInput<'a> {
    pub identity: PciIdentity,
    pub ip_map: &'a IpMap,
}

/// Number of VCN firmware instances: non-harvested VCN entries, at most two.
pub fn vcn_fw_instances(ip_map: &IpMap) -> [bool; MAX_VCN_FW_INSTANCES as usize] {
    let mut present = [false; MAX_VCN_FW_INSTANCES as usize];

    for instance in 0..MAX_VCN_FW_INSTANCES {
        present[instance as usize] = ip_map.find(VCN_HWID, instance).is_some_and(|entry| !entry.harvested);
    }

    present
}

/// Requests every Navi 31 file in the upstream early_init order (PSP, SMU, DCN, GFX with
/// RLC and IMU, SDMA, MES, VCN), validates each header and fills the ucode table. Only
/// the TA file and the DMCUB file may be absent (tracker FW05 and DP04).
pub fn load<B: ObjectBridge>(
    bridge: &mut B,
    input: &CatalogInput<'_>,
    firmware: &mut Firmware,
) -> Result<(), FirmwareFailure> {
    firmware.release();

    let kicker = is_kicker(&input.identity);

    request(bridge, firmware, BlobId::PspSos, if kicker { names::PSP_SOS_KICKER } else { names::PSP_SOS })?;
    parse_blob(bridge, firmware, BlobId::PspSos)?;

    let ta = if kicker { names::PSP_TA_KICKER } else { names::PSP_TA };
    if request_optional(bridge, firmware, BlobId::PspTa, ta)? {
        parse_blob(bridge, firmware, BlobId::PspTa)?;
    }

    request(bridge, firmware, BlobId::Smc, if kicker { names::SMU_KICKER } else { names::SMU })?;
    parse_blob(bridge, firmware, BlobId::Smc)?;

    if request_optional(bridge, firmware, BlobId::Dmcub, names::DMCUB)? {
        parse_blob(bridge, firmware, BlobId::Dmcub)?;
    }

    request(bridge, firmware, BlobId::Pfp, names::GC_PFP)?;
    parse_blob(bridge, firmware, BlobId::Pfp)?;
    request(bridge, firmware, BlobId::Me, names::GC_ME)?;
    parse_blob(bridge, firmware, BlobId::Me)?;

    let rlc = if input.identity.revision == RLC_REV_CE {
        names::GC_RLC_REV_CE
    } else if kicker {
        names::GC_RLC_KICKER
    } else {
        names::GC_RLC
    };
    request(bridge, firmware, BlobId::Rlc, rlc)?;
    parse_blob(bridge, firmware, BlobId::Rlc)?;

    request(bridge, firmware, BlobId::Mec, names::GC_MEC)?;
    parse_blob(bridge, firmware, BlobId::Mec)?;
    request(bridge, firmware, BlobId::Imu, if kicker { names::GC_IMU_KICKER } else { names::GC_IMU })?;
    parse_blob(bridge, firmware, BlobId::Imu)?;

    request(bridge, firmware, BlobId::Sdma, names::SDMA)?;
    parse_blob(bridge, firmware, BlobId::Sdma)?;

    // amdgpu_mes_init_microcode retries the older scheduler name before failing.
    if !request_optional(bridge, firmware, BlobId::MesSched, names::GC_MES_SCHED)? {
        request(bridge, firmware, BlobId::MesSched, names::GC_MES_SCHED_FALLBACK)?;
    }
    parse_blob(bridge, firmware, BlobId::MesSched)?;
    request(bridge, firmware, BlobId::MesKiq, names::GC_MES_KIQ)?;
    parse_blob(bridge, firmware, BlobId::MesKiq)?;

    request(bridge, firmware, BlobId::Vcn, names::VCN)?;
    parse_blob(bridge, firmware, BlobId::Vcn)?;
    register_vcn_instances(firmware, input.ip_map);

    Ok(())
}

fn request<B: ObjectBridge>(
    bridge: &mut B,
    firmware: &mut Firmware,
    blob: BlobId,
    name: &'static str,
) -> Result<(), FirmwareFailure> {
    let image = FirmwareImage::request(bridge, name)
        .map_err(|error| FirmwareFailure { name, reason: FailureReason::Missing(error) })?;

    firmware.blobs[blob as usize] = Some(Blob { name, image, crc_matches: false });

    Ok(())
}

/// Requests a file that may be absent; returns whether it was found. Other errors, such
/// as running out of memory, still fail.
fn request_optional<B: ObjectBridge>(
    bridge: &mut B,
    firmware: &mut Firmware,
    blob: BlobId,
    name: &'static str,
) -> Result<bool, FirmwareFailure> {
    match request(bridge, firmware, blob, name) {
        Ok(()) => Ok(true),
        Err(FirmwareFailure { reason: FailureReason::Missing(Error::OutOfMemory), .. }) => {
            Err(FirmwareFailure { name, reason: FailureReason::Missing(Error::OutOfMemory) })
        }
        Err(_) => Ok(false),
    }
}

/// An engine parser: reads the typed header and fills the table and versions.
pub type Parser<S> = fn(&mut S, &CommonHeader, &mut Firmware, BlobId) -> Result<(), HeaderError>;

/// Validates the common header of a loaded blob and runs its engine parser.
fn parse_blob<B: ObjectBridge>(bridge: &mut B, firmware: &mut Firmware, blob: BlobId) -> Result<(), FirmwareFailure> {
    let held = match firmware.blobs[blob as usize].take() {
        Some(held) => held,
        None => return Ok(()),
    };

    let name = held.name;
    let result = {
        let mut source = ImageSource { image: &held.image, bridge: &mut *bridge };
        let parser = parser_for(blob);
        parse_source(&mut source, firmware, blob, parser)
    };

    firmware.blobs[blob as usize] = Some(Blob { crc_matches: *result.as_ref().unwrap_or(&false), ..held });

    result.map(|_| ()).map_err(|error| FirmwareFailure { name, reason: FailureReason::Header(error) })
}

/// Parses one file from any source; returns whether its crc32 field matched.
pub fn parse_source<S: FirmwareSource>(
    source: &mut S,
    firmware: &mut Firmware,
    blob: BlobId,
    parser: Parser<S>,
) -> Result<bool, HeaderError> {
    let header = CommonHeader::read(source)?;
    parser(source, &header, firmware, blob)?;

    payload_crc_matches(source, &header)
}

/// The parser upstream would run for a blob, for tools and tests that read files directly.
pub fn parser_for<S: FirmwareSource>(blob: BlobId) -> Parser<S> {
    match blob {
        BlobId::PspSos => parse_sos,
        BlobId::PspTa => parse_ta,
        BlobId::Pfp | BlobId::Me | BlobId::Mec => parse_cp,
        BlobId::Rlc => parse_rlc,
        BlobId::Imu => parse_imu,
        BlobId::MesSched | BlobId::MesKiq => parse_mes,
        BlobId::Sdma => parse_sdma,
        BlobId::Smc => parse_smc,
        BlobId::Vcn => parse_vcn,
        BlobId::Dmcub => parse_dmcub,
    }
}

/// A section whose offset is relative to the start of the file.
fn absolute(header: &CommonHeader, offset: u32, size: u32) -> Result<Section, HeaderError> {
    header.section(offset as u64, size)
}

/// A section that starts some bytes after the payload start.
fn after_payload(header: &CommonHeader, delta: u64, size: u32) -> Result<Section, HeaderError> {
    let offset = header.ucode_array_offset_bytes as u64 + delta;
    header.section(offset, size)
}

/// CP microcode: RS64 (gfx header 2.0) or legacy (1.0), as amdgpu_gfx_cp_init_microcode.
fn parse_cp<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    blob: BlobId,
) -> Result<(), HeaderError> {
    let feature = header.field(source, offsets::GFX_FEATURE)?;
    let rs64 = header.is_version(2, 0);

    // The PFP header decides RS64 for the whole CP; ME and MEC must agree with it.
    if blob == BlobId::Pfp {
        firmware.versions.rs64 = rs64;
    } else if rs64 != firmware.versions.rs64 {
        return Err(header.unsupported());
    }

    if rs64 {
        let ucode = after_payload(header, 0, header.field(source, offsets::GFX_V2_UCODE_SIZE)?)?;
        let data_size = header.field(source, offsets::GFX_V2_DATA_SIZE)?;
        let stack = absolute(header, header.field(source, offsets::GFX_V2_DATA_OFFSET)?, data_size)?;
        let table = &mut firmware.ucode;

        match blob {
            BlobId::Pfp => {
                table.set(UcodeId::CpRs64Pfp, blob, ucode);
                table.set(UcodeId::CpRs64PfpP0Stack, blob, stack);
                table.set(UcodeId::CpRs64PfpP1Stack, blob, stack);
            }
            BlobId::Me => {
                table.set(UcodeId::CpRs64Me, blob, ucode);
                table.set(UcodeId::CpRs64MeP0Stack, blob, stack);
                table.set(UcodeId::CpRs64MeP1Stack, blob, stack);
            }
            _ => {
                // GC 11.0.0 has one MEC with four pipes, so stacks P0 to P3.
                table.set(UcodeId::CpRs64Mec, blob, ucode);
                table.set(UcodeId::CpRs64MecP0Stack, blob, stack);
                table.set(UcodeId::CpRs64MecP1Stack, blob, stack);
                table.set(UcodeId::CpRs64MecP2Stack, blob, stack);
                table.set(UcodeId::CpRs64MecP3Stack, blob, stack);
            }
        }
    } else if header.header_version_major == 1 {
        let payload = header.payload()?;

        match blob {
            BlobId::Pfp => firmware.ucode.set(UcodeId::CpPfp, blob, payload),
            BlobId::Me => firmware.ucode.set(UcodeId::CpMe, blob, payload),
            _ => {
                let jt_bytes = header.field(source, offsets::GFX_V1_JT_SIZE)? as u64 * DWORD_BYTES;
                let jt_offset = header.field(source, offsets::GFX_V1_JT_OFFSET)? as u64 * DWORD_BYTES;
                let code = (payload.size as u64).checked_sub(jt_bytes).ok_or(header.unsupported())? as u32;
                firmware.ucode.set(UcodeId::CpMec1, blob, after_payload(header, 0, code)?);
                firmware.ucode.set(UcodeId::CpMec1Jt, blob, after_payload(header, jt_offset, jt_bytes as u32)?);
            }
        }
    } else {
        return Err(header.unsupported());
    }

    let versions = &mut firmware.versions;
    match blob {
        BlobId::Pfp => (versions.pfp, versions.pfp_feature) = (header.ucode_version, feature),
        BlobId::Me => (versions.me, versions.me_feature) = (header.ucode_version, feature),
        _ => (versions.mec, versions.mec_feature) = (header.ucode_version, feature),
    }

    Ok(())
}

/// A section at an RLC header offset field; zero sizes stay unregistered.
fn rlc_section<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    size_field: u64,
    offset_field: u64,
) -> Result<Section, HeaderError> {
    let size = header.field(source, size_field)?;
    let offset = header.field(source, offset_field)?;

    if size == 0 {
        return Ok(Section::EMPTY);
    }

    absolute(header, offset, size)
}

/// RLC 2.x, as amdgpu_gfx_rlc_init_microcode: 2.1 adds the save-restore lists, 2.2 the
/// IRAM and DRAM images, 2.3 RLC_P and RLC_V, 2.4 tap delays, 2.5 a second IRAM and DRAM.
fn parse_rlc<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    blob: BlobId,
) -> Result<(), HeaderError> {
    use offsets::*;

    if header.header_version_major < 2 {
        return Err(header.unsupported());
    }

    let minor = header.header_version_minor;
    firmware.versions.rlc = header.ucode_version;
    firmware.versions.rlc_feature = header.field(source, RLC_FEATURE)?;
    firmware.ucode.set(UcodeId::RlcG, blob, header.payload()?);

    if minor >= 1 {
        firmware.versions.rlc_srlc = header.field(source, RLC_V2_1_SRLC_VERSION)?;
        firmware.versions.rlc_srlc_feature = header.field(source, RLC_V2_1_SRLC_FEATURE)?;
        firmware.versions.rlc_srlg = header.field(source, RLC_V2_1_SRLG_VERSION)?;
        firmware.versions.rlc_srlg_feature = header.field(source, RLC_V2_1_SRLG_FEATURE)?;
        firmware.versions.rlc_srls = header.field(source, RLC_V2_1_SRLS_VERSION)?;
        firmware.versions.rlc_srls_feature = header.field(source, RLC_V2_1_SRLS_FEATURE)?;
        let cntl = rlc_section(source, header, RLC_V2_1_SRLC_SIZE, RLC_V2_1_SRLC_OFFSET)?;
        let gpm = rlc_section(source, header, RLC_V2_1_SRLG_SIZE, RLC_V2_1_SRLG_OFFSET)?;
        let srm = rlc_section(source, header, RLC_V2_1_SRLS_SIZE, RLC_V2_1_SRLS_OFFSET)?;
        firmware.ucode.set(UcodeId::RlcRestoreListCntl, blob, cntl);
        firmware.ucode.set(UcodeId::RlcRestoreListGpmMem, blob, gpm);
        firmware.ucode.set(UcodeId::RlcRestoreListSrmMem, blob, srm);
    }

    if minor >= 2 {
        let iram = rlc_section(source, header, RLC_V2_2_IRAM_SIZE, RLC_V2_2_IRAM_OFFSET)?;
        let dram = rlc_section(source, header, RLC_V2_2_DRAM_SIZE, RLC_V2_2_DRAM_OFFSET)?;
        firmware.ucode.set(UcodeId::RlcIram, blob, iram);
        firmware.ucode.set(UcodeId::RlcDram, blob, dram);
    }

    match minor {
        3 => {
            firmware.versions.rlcp = header.field(source, RLC_V2_3_RLCP_VERSION)?;
            firmware.versions.rlcp_feature = header.field(source, RLC_V2_3_RLCP_FEATURE)?;
            firmware.versions.rlcv = header.field(source, RLC_V2_3_RLCV_VERSION)?;
            firmware.versions.rlcv_feature = header.field(source, RLC_V2_3_RLCV_FEATURE)?;
            let rlcp = rlc_section(source, header, RLC_V2_3_RLCP_SIZE, RLC_V2_3_RLCP_OFFSET)?;
            let rlcv = rlc_section(source, header, RLC_V2_3_RLCV_SIZE, RLC_V2_3_RLCV_OFFSET)?;
            firmware.ucode.set(UcodeId::RlcP, blob, rlcp);
            firmware.ucode.set(UcodeId::RlcV, blob, rlcv);
        }
        4 => {
            let ids = [
                UcodeId::GlobalTapDelays,
                UcodeId::Se0TapDelays,
                UcodeId::Se1TapDelays,
                UcodeId::Se2TapDelays,
                UcodeId::Se3TapDelays,
            ];

            for (index, id) in ids.iter().enumerate() {
                let size_field = RLC_V2_4_TAP_DELAYS + (index as u64) * 2 * DWORD_BYTES;
                let section = rlc_section(source, header, size_field, size_field + DWORD_BYTES)?;
                firmware.ucode.set(*id, blob, section);
            }
        }
        5 => {
            let iram = rlc_section(source, header, RLC_V2_5_IRAM_1_SIZE, RLC_V2_5_IRAM_1_OFFSET)?;
            let dram = rlc_section(source, header, RLC_V2_5_DRAM_1_SIZE, RLC_V2_5_DRAM_1_OFFSET)?;
            firmware.ucode.set(UcodeId::RlcIram1, blob, iram);
            firmware.ucode.set(UcodeId::RlcDram1, blob, dram);
        }
        _ => {}
    }

    Ok(())
}

/// IMU 1.0: instruction image at the payload start, data image right after it.
fn parse_imu<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    blob: BlobId,
) -> Result<(), HeaderError> {
    if header.header_version_major != 1 {
        return Err(header.unsupported());
    }

    let iram = header.field(source, offsets::IMU_IRAM_SIZE)?;
    let dram = header.field(source, offsets::IMU_DRAM_SIZE)?;
    firmware.ucode.set(UcodeId::ImuI, blob, after_payload(header, 0, iram)?);
    firmware.ucode.set(UcodeId::ImuD, blob, after_payload(header, iram as u64, dram)?);
    firmware.versions.imu = header.ucode_version;

    Ok(())
}

/// MES 1.0 for the scheduler pipe (MES) or the KIQ pipe (MES1).
fn parse_mes<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    blob: BlobId,
) -> Result<(), HeaderError> {
    if header.header_version_major != 1 {
        return Err(header.unsupported());
    }

    let ucode = absolute(
        header,
        header.field(source, offsets::MES_UCODE_OFFSET)?,
        header.field(source, offsets::MES_UCODE_SIZE)?,
    )?;
    let data = absolute(
        header,
        header.field(source, offsets::MES_DATA_OFFSET)?,
        header.field(source, offsets::MES_DATA_SIZE)?,
    )?;

    let version_offset = FIRMWARE_HEADER_UNION_BYTES + MES_VERSION_DWORD * DWORD_BYTES;
    header.section(version_offset, DWORD_BYTES as u32)?;
    let version = read_u32(source, version_offset)? & MES_VERSION_MASK;

    if blob == BlobId::MesSched {
        firmware.ucode.set(UcodeId::CpMes, blob, ucode);
        firmware.ucode.set(UcodeId::CpMesData, blob, data);
        firmware.versions.mes = version;
    } else {
        firmware.ucode.set(UcodeId::CpMes1, blob, ucode);
        firmware.ucode.set(UcodeId::CpMes1Data, blob, data);
        firmware.versions.mes_kiq = version;
    }

    Ok(())
}

/// SDMA: 2.0 has context and control threads, 3.0 one RS64 image, 1.0 one image per
/// engine; Navi 31's two SDMA 6.0 engines share one file (duplicate).
fn parse_sdma<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    blob: BlobId,
) -> Result<(), HeaderError> {
    let feature = header.field(source, offsets::SDMA_FEATURE)?;

    match header.header_version_major {
        1 => {
            firmware.ucode.set(UcodeId::Sdma0, blob, header.payload()?);
            firmware.ucode.set(UcodeId::Sdma1, blob, header.payload()?);
        }
        2 => {
            let ctx = after_payload(header, 0, header.field(source, offsets::SDMA_V2_CTX_SIZE)?)?;
            let ctl = absolute(
                header,
                header.field(source, offsets::SDMA_V2_CTL_OFFSET)?,
                header.field(source, offsets::SDMA_V2_CTL_SIZE)?,
            )?;
            firmware.ucode.set(UcodeId::SdmaUcodeTh0, blob, ctx);
            firmware.ucode.set(UcodeId::SdmaUcodeTh1, blob, ctl);
        }
        3 => {
            let image = after_payload(header, 0, header.field(source, offsets::SDMA_V3_UCODE_SIZE)?)?;
            firmware.ucode.set(UcodeId::SdmaRs64, blob, image);
        }
        _ => return Err(header.unsupported()),
    }

    firmware.versions.sdma = header.ucode_version;
    firmware.versions.sdma_feature = feature;

    Ok(())
}

/// SMU 13.0.0: one image; its soft pptable stays with the SMU (SCPM off on Navi 31).
fn parse_smc<S: FirmwareSource>(
    _source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    blob: BlobId,
) -> Result<(), HeaderError> {
    firmware.ucode.set(UcodeId::Smc, blob, header.payload()?);
    firmware.versions.smc = header.ucode_version;

    Ok(())
}

/// VCN 4.0: one image shared by both instances, kept in the VCN slot until
/// register_vcn_instances knows which instances exist.
fn parse_vcn<S: FirmwareSource>(
    _source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    blob: BlobId,
) -> Result<(), HeaderError> {
    firmware.ucode.set(UcodeId::Vcn, blob, header.payload()?);
    firmware.versions.vcn = header.ucode_version;

    Ok(())
}

/// amdgpu_vcn_setup_ucode: VCN and VCN1 for each instance that is not harvested.
fn register_vcn_instances(firmware: &mut Firmware, ip_map: &IpMap) {
    let payload = match firmware.ucode.get(UcodeId::Vcn) {
        Some(entry) => entry.section,
        None => return,
    };

    let ids = [UcodeId::Vcn, UcodeId::Vcn1];

    for (instance, present) in vcn_fw_instances(ip_map).iter().enumerate() {
        let section = if *present { payload } else { Section::EMPTY };
        firmware.ucode.set(ids[instance], BlobId::Vcn, section);
    }
}

/// DMCUB 1.0: the instruction and constant region is what PSP loads.
fn parse_dmcub<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    blob: BlobId,
) -> Result<(), HeaderError> {
    if header.header_version_major != 1 {
        return Err(header.unsupported());
    }

    let image = after_payload(header, 0, header.field(source, offsets::DMCUB_INST_CONST)?)?;
    firmware.ucode.set(UcodeId::Dmcub, blob, image);
    firmware.versions.dmcub = header.ucode_version;

    Ok(())
}

/// A legacy (1.x) descriptor: fw_version, offset_bytes, size_bytes.
fn legacy_desc<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    at: u64,
) -> Result<(u32, u32, u32), HeaderError> {
    header.section(at, LEGACY_BIN_DESC_BYTES as u32)?;

    Ok((read_u32(source, at)?, read_u32(source, at + DWORD_BYTES)?, read_u32(source, at + 2 * DWORD_BYTES)?))
}

/// A 1.x component whose descriptor sits at a header offset.
fn legacy_bin<S: FirmwareSource>(source: &mut S, header: &CommonHeader, at: u64) -> Result<PspBin, HeaderError> {
    let (version, offset, size) = legacy_desc(source, header, at)?;

    bin(header, header.ucode_array_offset_bytes as u64 + offset as u64, size, version)
}

fn bin(header: &CommonHeader, offset: u64, size: u32, version: u32) -> Result<PspBin, HeaderError> {
    Ok(PspBin { section: header.section(offset, size)?, fw_version: version, feature_version: version })
}

/// psp_init_sos_microcode: 1.x carries SYS and SOS (plus TOC, KDB, SPL, RL by minor);
/// 2.x packs typed descriptors. Navi 31 files are 2.0.
fn parse_sos<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    _blob: BlobId,
) -> Result<(), HeaderError> {
    let sos = &mut firmware.sos;
    let base = header.ucode_array_offset_bytes as u64;
    *sos = SosBinaries::default();

    match header.header_version_major {
        1 => {
            let (sos_feature, sos_offset, sos_size) = legacy_desc(source, header, offsets::PSP_V1_SOS)?;
            sos.sys = bin(header, base, sos_offset, header.ucode_version)?;
            sos.sos = bin(header, base + sos_offset as u64, sos_size, header.ucode_version)?;
            sos.sos.feature_version = sos_feature;

            // Every 1.x component offset counts from the payload start, where SYS begins.
            let minor = header.header_version_minor;

            if minor == 1 || minor == 3 {
                sos.toc = legacy_bin(source, header, offsets::PSP_V1_1_TOC)?;
            }

            if minor == 1 || minor == 3 {
                sos.kdb = legacy_bin(source, header, offsets::PSP_V1_1_KDB)?;
            } else if minor == 2 {
                sos.kdb = legacy_bin(source, header, offsets::PSP_V1_2_KDB)?;
            }

            if minor == 3 {
                sos.spl = legacy_bin(source, header, offsets::PSP_V1_3_SPL)?;
                sos.rl = legacy_bin(source, header, offsets::PSP_V1_3_RL)?;
            }

            if !sos.sys.is_valid() || !sos.sos.is_valid() {
                return Err(header.unsupported());
            }
        }
        2 => {
            let mut count = read_u32(source, offsets::PSP_V2_COUNT)?;

            if count >= MAX_PSP_PACKAGING {
                return Err(HeaderError::TooManyBinaries(count));
            }

            // 2.1 lists auxiliary SOS images last; only 13.0.6 loads them.
            let first = if header.header_version_minor == 1 {
                let aux = read_u32(source, offsets::PSP_V2_1_AUX_INDEX)?;
                count = count.saturating_sub(aux);
                offsets::PSP_V2_1_BINS
            } else {
                offsets::PSP_V2_0_BINS
            };

            for index in 0..count as u64 {
                let at = first + index * BIN_DESC_BYTES;
                header.section(at, BIN_DESC_BYTES as u32)?;

                let fw_type = read_u32(source, at)?;
                let version = read_u32(source, at + DWORD_BYTES)?;
                let offset = read_u32(source, at + 2 * DWORD_BYTES)? as u64;
                let size = read_u32(source, at + 3 * DWORD_BYTES)?;
                let component = bin(header, base + offset, size, version)?;

                match fw_type {
                    psp_type::SOS => sos.sos = component,
                    psp_type::SYS_DRV => sos.sys = component,
                    psp_type::KDB => sos.kdb = component,
                    psp_type::TOC => sos.toc = component,
                    psp_type::SPL => sos.spl = component,
                    psp_type::RL => sos.rl = component,
                    psp_type::SOC_DRV => sos.soc_drv = component,
                    psp_type::INTF_DRV => sos.intf_drv = component,
                    psp_type::DBG_DRV => sos.dbg_drv = component,
                    psp_type::RAS_DRV => sos.ras_drv = component,
                    psp_type::IPKEYMGR_DRV => sos.ipkeymgr_drv = component,
                    psp_type::SPDM_DRV => sos.spdm_drv = component,
                    // Upstream warns and ignores unknown types.
                    _ => {}
                }
            }
        }
        _ => return Err(header.unsupported()),
    }

    firmware.versions.sos = firmware.sos.sos.fw_version;

    Ok(())
}

/// psp_init_ta_microcode: 1.0 has fixed XGMI, RAS, HDCP, DTM and secure display slots;
/// 2.0 packs typed descriptors. XGMI and RAS are parsed but never loaded on Navi 31.
fn parse_ta<S: FirmwareSource>(
    source: &mut S,
    header: &CommonHeader,
    firmware: &mut Firmware,
    _blob: BlobId,
) -> Result<(), HeaderError> {
    let ta = &mut firmware.ta;
    let base = header.ucode_array_offset_bytes as u64;
    *ta = TaBinaries::default();

    match header.header_version_major {
        1 => {
            let (xgmi_version, _, xgmi_size) = legacy_desc(source, header, offsets::TA_V1_XGMI)?;
            let (ras_version, ras_offset, ras_size) = legacy_desc(source, header, offsets::TA_V1_RAS)?;
            let (hdcp_version, _, hdcp_size) = legacy_desc(source, header, offsets::TA_V1_HDCP)?;
            let (dtm_version, dtm_offset, dtm_size) = legacy_desc(source, header, offsets::TA_V1_DTM)?;
            let (sd_version, sd_offset, sd_size) = legacy_desc(source, header, offsets::TA_V1_SECUREDISPLAY)?;

            ta.xgmi = bin(header, base, xgmi_size, xgmi_version)?;
            ta.ras = bin(header, base + ras_offset as u64, ras_size, ras_version)?;
            ta.hdcp = bin(header, base, hdcp_size, hdcp_version)?;
            ta.dtm = bin(header, base + dtm_offset as u64, dtm_size, dtm_version)?;
            ta.securedisplay = bin(header, base + sd_offset as u64, sd_size, sd_version)?;
            ta.ta_fw_version = header.ucode_version;
        }
        2 => {
            let count = read_u32(source, offsets::TA_V2_COUNT)?;

            if count >= MAX_PSP_PACKAGING {
                return Err(HeaderError::TooManyBinaries(count));
            }

            for index in 0..count as u64 {
                let at = offsets::TA_V2_BINS + index * BIN_DESC_BYTES;
                header.section(at, BIN_DESC_BYTES as u32)?;

                let fw_type = read_u32(source, at)?;
                let version = read_u32(source, at + DWORD_BYTES)?;
                let offset = read_u32(source, at + 2 * DWORD_BYTES)? as u64;
                let size = read_u32(source, at + 3 * DWORD_BYTES)?;
                let component = bin(header, base + offset, size, version)?;

                match fw_type {
                    ta_type::ASD => ta.asd = component,
                    ta_type::XGMI | ta_type::XGMI_AUX => ta.xgmi = component,
                    ta_type::RAS => ta.ras = component,
                    ta_type::HDCP => ta.hdcp = component,
                    ta_type::DTM => ta.dtm = component,
                    ta_type::RAP => ta.rap = component,
                    ta_type::SECUREDISPLAY => ta.securedisplay = component,
                    _ => {}
                }
            }
        }
        _ => return Err(header.unsupported()),
    }

    Ok(())
}

/// Names of every blob slot, for reports.
pub fn blob_name(firmware: &Firmware, blob: BlobId) -> Option<&'static str> {
    firmware.blobs[blob as usize].as_ref().map(|held| held.name)
}

/// Loaded blobs in request order.
pub fn loaded_blobs(firmware: &Firmware) -> impl Iterator<Item = (BlobId, &Blob)> {
    BLOB_IDS.iter().filter_map(move |id| firmware.blobs[*id as usize].as_ref().map(|blob| (*id, blob)))
}
