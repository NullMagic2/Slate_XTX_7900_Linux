//! Module: slate_xtx::ip::cp_firmware
//! Purpose: the firmware facts GFX, MES and SDMA program from their own headers: RS64
//! start addresses, MES pipe start addresses and versions, and the SDMA feature level.
//! Created: 2026-12-09
//! Ported from: gfx_v11_0_init_microcode, amdgpu_mes_init_microcode and
//! amdgpu_sdma_init_microcode (the header fields they keep), Linux 7.4-rc6.
//! Architecture: requests the same files the PSP catalog loads, reads a few header
//! dwords through the typed firmware owner and drops it again, as each block upstream
//! holds its own firmware reference.

use super::gfx11::CpFirmware;
use super::mes11::{MesFirmware, KIQ_PIPE, SCHED_PIPE, VERSION_MASK};
use crate::error::Result;
use crate::firmware::catalog::names;
use crate::firmware::header::{read_u32, ImageSource};
use crate::owners::objects::{FirmwareImage, ObjectBridge};

/// common_firmware_header: ucode_version at 12.
const UCODE_VERSION: u64 = 12;
/// gfx_firmware_header_v2_0: ucode_start_addr_lo and _hi follow five dwords of sizes.
const GFX_V2_START_LO: u64 = 52;
const GFX_V2_START_HI: u64 = 56;
/// mes_firmware_header_v1_0: mes_uc_start_addr_lo and _hi.
const MES_START_LO: u64 = 56;
const MES_START_HI: u64 = 60;
/// The running MES version sits in dword 24 after the 256-byte header union.
const FIRMWARE_HEADER_UNION_BYTES: u64 = 256;
const MES_VERSION_DWORD: u64 = 24;
/// sdma_firmware_header_v2_0: ucode_feature_version.
const SDMA_FEATURE: u64 = 32;

/// Everything the three blocks need, read in one pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineFirmware {
    pub cp: CpFirmware,
    pub mes: MesFirmware,
    pub sdma_feature: u32,
}

fn field<B: ObjectBridge>(bridge: &mut B, image: &FirmwareImage, offset: u64) -> Result<u32> {
    let mut source = ImageSource { image, bridge };
    read_u32(&mut source, offset).map_err(|error| error.to_error())
}

fn request<B: ObjectBridge>(bridge: &mut B, name: &str) -> Result<FirmwareImage> {
    FirmwareImage::request(bridge, name)
}

/// RS64 start address pair of a gfx_firmware_header_v2_0 file, and its version.
fn gfx_start<B: ObjectBridge>(bridge: &mut B, name: &str) -> Result<((u32, u32), u32)> {
    let image = request(bridge, name)?;
    let start = (field(bridge, &image, GFX_V2_START_LO)?, field(bridge, &image, GFX_V2_START_HI)?);
    Ok((start, field(bridge, &image, UCODE_VERSION)?))
}

/// One MES pipe's start address and version.
fn mes_pipe<B: ObjectBridge>(bridge: &mut B, image: &FirmwareImage) -> Result<(u64, u32)> {
    let start = field(bridge, image, MES_START_LO)? as u64 | ((field(bridge, image, MES_START_HI)? as u64) << 32);
    let version = field(bridge, image, FIRMWARE_HEADER_UNION_BYTES + MES_VERSION_DWORD * 4)? & VERSION_MASK;
    Ok((start, version))
}

/// Reads PFP, ME, MEC, both MES pipes (the scheduler falling back to the older name,
/// as amdgpu_mes_init_microcode retries) and SDMA.
pub fn read<B: ObjectBridge>(bridge: &mut B) -> Result<EngineFirmware> {
    let (pfp_start, pfp_version) = gfx_start(bridge, names::GC_PFP)?;
    let (me_start, me_version) = gfx_start(bridge, names::GC_ME)?;
    let (mec_start, mec_version) = gfx_start(bridge, names::GC_MEC)?;

    let sched = request(bridge, names::GC_MES_SCHED).or_else(|_| request(bridge, names::GC_MES_SCHED_FALLBACK))?;
    let (sched_start, sched_version) = mes_pipe(bridge, &sched)?;
    let kiq = request(bridge, names::GC_MES_KIQ)?;
    let (kiq_start, kiq_version) = mes_pipe(bridge, &kiq)?;

    let sdma = request(bridge, names::SDMA)?;
    let sdma_feature = field(bridge, &sdma, SDMA_FEATURE)?;

    let mut mes = MesFirmware::default();
    mes.uc_start_addr[SCHED_PIPE] = sched_start;
    mes.uc_start_addr[KIQ_PIPE] = kiq_start;
    mes.fw_version[SCHED_PIPE] = sched_version;
    mes.fw_version[KIQ_PIPE] = kiq_version;

    Ok(EngineFirmware {
        cp: CpFirmware {
            pfp_start,
            me_start,
            mec_start,
            pfp_version,
            me_version,
            mec_version,
            mes_version: sched_version,
        },
        mes,
        sdma_feature,
    })
}
