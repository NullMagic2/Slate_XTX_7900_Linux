//! Module: slate_xtx::uapi::info
//! Purpose: the AMDGPU_INFO queries libdrm and Mesa make to bring up radeonsi, RADV and
//! VA-API: device, IP, firmware, register, clock, sensor, VBIOS and video caps queries.
//! Created: 2026-12-09
//! Ported from: amdgpu_kms.c (amdgpu_info_ioctl, amdgpu_hw_ip_info, amdgpu_firmware_info,
//! userq_metadata_info_*), soc21.c (allowed read registers, VCN 4.0.0 codec tables),
//! and amdgpu_smu.c smu_read_sensor, Linux 7.4-rc6.
//! Architecture: device::probe::info_facts snapshots the device under its lock; answer
//! turns a request and that snapshot into the reply bytes, reading registers, the GPU
//! clock and SMU metrics through InfoHardware. kernel/info.rs copies the reply out.

use crate::device::discovery::{GcCaches, GcInfo};
use crate::error::{Error, Result};
use crate::firmware::catalog::{FirmwareVersions, PspBin};
use crate::ip::{gfx11, sdma6};
use crate::power::sensors::Metrics;
use crate::submit::ctx::{
    HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX, HW_IP_NUM, HW_IP_UVD, HW_IP_UVD_ENC, HW_IP_VCE, HW_IP_VCN_DEC, HW_IP_VCN_ENC,
    HW_IP_VCN_JPEG, HW_IP_VPE, NUM_ENTITIES,
};
use crate::vbios::VbiosStrings;

/// struct drm_amdgpu_info and its union, which starts at byte 16.
pub const INFO_ARG_BYTES: usize = 32;
const UNION: usize = 16;

/// AMDGPU_INFO_* queries this module answers (the memory ones are uapi::gem's).
pub const INFO_ACCEL_WORKING: u32 = 0x00;
pub const INFO_CRTC_FROM_ID: u32 = 0x01;
pub const INFO_HW_IP_INFO: u32 = 0x02;
pub const INFO_HW_IP_COUNT: u32 = 0x03;
pub const INFO_TIMESTAMP: u32 = 0x05;
pub const INFO_FW_VERSION: u32 = 0x0e;
pub const INFO_NUM_BYTES_MOVED: u32 = 0x0f;
pub const INFO_READ_MMR_REG: u32 = 0x15;
pub const INFO_DEV_INFO: u32 = 0x16;
pub const INFO_NUM_EVICTIONS: u32 = 0x18;
pub const INFO_VCE_CLOCK_TABLE: u32 = 0x1A;
pub const INFO_VBIOS: u32 = 0x1B;
pub const INFO_NUM_HANDLES: u32 = 0x1C;
pub const INFO_SENSOR: u32 = 0x1D;
pub const INFO_NUM_VRAM_CPU_PAGE_FAULTS: u32 = 0x1E;
pub const INFO_RAS_ENABLED_FEATURES: u32 = 0x20;
pub const INFO_VIDEO_CAPS: u32 = 0x21;
pub const INFO_MAX_IBS: u32 = 0x22;
pub const INFO_UQ_FW_AREAS: u32 = 0x24;

/// AMDGPU_HW_IP_INSTANCE_MAX_COUNT.
const HW_IP_INSTANCE_MAX_COUNT: u32 = 1;
const HW_IP_COUNT: usize = HW_IP_NUM as usize;

/// The IP block versions (amdgpu_ip_block_version major and minor) Navi 31 registers.
const GFX_BLOCK_VERSION: (u32, u32) = (11, 0);
const SDMA_BLOCK_VERSION: (u32, u32) = (6, 0);
const VCN_BLOCK_VERSION: (u32, u32) = (4, 0);
const JPEG_BLOCK_VERSION: (u32, u32) = (4, 0);
/// IB alignments amdgpu_hw_ip_info reports: CP, SDMA, and the video engines.
const CP_IB_ALIGNMENT: (u32, u32) = (32, 32);
const SDMA_IB_ALIGNMENT: (u32, u32) = (256, 4);
const VIDEO_IB_ALIGNMENT: (u32, u32) = (256, 64);
const ENCODE_IB_ALIGNMENT: (u32, u32) = (256, 4);

/// AMDGPU_FAMILY_GC_11_0_0 and the DEV_INFO constants of GC 11.0.0 (gfx_v11_0 early init,
/// gmc_v11_0 VM layout, and GPU page and fragment sizes).
pub const FAMILY_GC_11_0_0: u32 = 145;
const MAX_HW_CONTEXTS: u32 = 8;
const GPU_PAGE_BYTES: u32 = 4096;
const VM_FRAGMENT_SIZE: u32 = 9;
const IDS_FLAGS_CONFORMANT_TRUNC_COORD: u64 = 0x08;
const IDS_FLAGS_GANG_SUBMIT: u64 = 0x10;
/// The clocks DEV_INFO reports are in kHz: MHz times 1000, 10 kHz units times 10.
const KHZ_PER_MHZ: u64 = 1000;
const KHZ_PER_10KHZ: u32 = 10;

/// AMDGPU_INFO_MMR_* and the most registers one READ_MMR_REG reads.
const MMR_SE_INDEX_MASK: u32 = 0xff;
const MMR_SH_INDEX_SHIFT: u32 = 8;
const MMR_SH_INDEX_MASK: u32 = 0xff;
const GFX_MAX_SE: u32 = 4;
const GFX_MAX_SH_PER_SE: u32 = 2;
pub const MMR_MAX_COUNT: u32 = 128;

/// AMDGPU_INFO_FW_* and TA_FW_TYPE_PSP_*.
pub const FW_VCE: u32 = 0x1;
pub const FW_UVD: u32 = 0x2;
pub const FW_GMC: u32 = 0x03;
pub const FW_GFX_ME: u32 = 0x04;
pub const FW_GFX_PFP: u32 = 0x05;
pub const FW_GFX_CE: u32 = 0x06;
pub const FW_GFX_RLC: u32 = 0x07;
pub const FW_GFX_MEC: u32 = 0x08;
pub const FW_SMC: u32 = 0x0a;
pub const FW_SDMA: u32 = 0x0b;
pub const FW_SOS: u32 = 0x0c;
pub const FW_ASD: u32 = 0x0d;
pub const FW_VCN: u32 = 0x0e;
pub const FW_GFX_RLC_RESTORE_LIST_CNTL: u32 = 0x0f;
pub const FW_GFX_RLC_RESTORE_LIST_GPM_MEM: u32 = 0x10;
pub const FW_GFX_RLC_RESTORE_LIST_SRM_MEM: u32 = 0x11;
pub const FW_DMCU: u32 = 0x12;
pub const FW_TA: u32 = 0x13;
pub const FW_DMCUB: u32 = 0x14;
pub const FW_TOC: u32 = 0x15;
pub const FW_CAP: u32 = 0x16;
pub const FW_GFX_RLCP: u32 = 0x17;
pub const FW_GFX_RLCV: u32 = 0x18;
pub const FW_MES_KIQ: u32 = 0x19;
pub const FW_MES: u32 = 0x1a;
pub const FW_IMU: u32 = 0x1b;
pub const FW_VPE: u32 = 0x1c;
pub const FW_MP5: u32 = 0x1d;
pub const TA_FW_TYPE_PSP_XGMI: u32 = 1;
pub const TA_FW_TYPE_PSP_RAS: u32 = 2;
pub const TA_FW_TYPE_PSP_HDCP: u32 = 3;
pub const TA_FW_TYPE_PSP_DTM: u32 = 4;
pub const TA_FW_TYPE_PSP_RAP: u32 = 5;
pub const TA_FW_TYPE_PSP_SECUREDISPLAY: u32 = 6;
/// The order of FirmwareFacts::ta.
pub const TA_ORDER: [u32; 6] = [
    TA_FW_TYPE_PSP_XGMI,
    TA_FW_TYPE_PSP_RAS,
    TA_FW_TYPE_PSP_HDCP,
    TA_FW_TYPE_PSP_DTM,
    TA_FW_TYPE_PSP_RAP,
    TA_FW_TYPE_PSP_SECUREDISPLAY,
];
/// AMDGPU_MES_VERSION_MASK and the feature field above it.
const MES_VERSION_MASK: u32 = 0x0000_0fff;
const MES_FEAT_VERSION_MASK: u32 = 0x00ff_0000;
const MES_FEAT_VERSION_SHIFT: u32 = 16;

/// AMDGPU_INFO_VBIOS_* types.
const VBIOS_SIZE: u32 = 0x1;
const VBIOS_IMAGE: u32 = 0x2;
const VBIOS_INFO: u32 = 0x3;

/// AMDGPU_INFO_SENSOR_* types; the SMU reports clocks in 10 kHz units after its x100.
const SENSOR_GFX_SCLK: u32 = 0x1;
const SENSOR_GFX_MCLK: u32 = 0x2;
const SENSOR_GPU_TEMP: u32 = 0x3;
const SENSOR_GPU_LOAD: u32 = 0x4;
const SENSOR_GPU_AVG_POWER: u32 = 0x5;
const SENSOR_VDDNB: u32 = 0x6;
const SENSOR_VDDGFX: u32 = 0x7;
const SENSOR_STABLE_PSTATE_GFX_SCLK: u32 = 0x8;
const SENSOR_STABLE_PSTATE_GFX_MCLK: u32 = 0x9;
const SENSOR_PEAK_PSTATE_GFX_SCLK: u32 = 0xa;
const SENSOR_PEAK_PSTATE_GFX_MCLK: u32 = 0xb;
const SENSOR_GPU_INPUT_POWER: u32 = 0xc;
/// SMU_TEMPERATURE_UNITS_PER_CENTIGRADES, and the 13.0.0 socket power in mW then W.
const MILLIDEGREES_PER_DEGREE: u32 = 1000;

/// AMDGPU_INFO_VIDEO_CAPS_* and the codec indices.
const VIDEO_CAPS_DECODE: u32 = 0;
const VIDEO_CAPS_ENCODE: u32 = 1;
const CODEC_IDX_MPEG4_AVC: u32 = 3;
const CODEC_IDX_HEVC: u32 = 4;
const CODEC_IDX_JPEG: u32 = 5;
const CODEC_IDX_VP9: u32 = 6;
const CODEC_IDX_AV1: u32 = 7;
const CODEC_IDX_COUNT: usize = 8;
const CODEC_INFO_BYTES: usize = 24;

/// One codec_info_build entry: index, maximum width and height, maximum level.
type Codec = (u32, u32, u32, u32);

/// vcn_4_0_0 codec tables of soc21.c: instance 1 lacks AV1, so the vcn1 tables apply
/// when VCN 0 is harvested.
const DECODE_VCN0: [Codec; 5] = [
    (CODEC_IDX_MPEG4_AVC, 4096, 4096, 52),
    (CODEC_IDX_HEVC, 8192, 4352, 186),
    (CODEC_IDX_JPEG, 16384, 16384, 0),
    (CODEC_IDX_VP9, 8192, 4352, 0),
    (CODEC_IDX_AV1, 8192, 4352, 0),
];
const DECODE_VCN1: [Codec; 4] = [
    (CODEC_IDX_MPEG4_AVC, 4096, 4096, 52),
    (CODEC_IDX_HEVC, 8192, 4352, 186),
    (CODEC_IDX_JPEG, 16384, 16384, 0),
    (CODEC_IDX_VP9, 8192, 4352, 0),
];
const ENCODE_VCN0: [Codec; 3] =
    [(CODEC_IDX_MPEG4_AVC, 4096, 4096, 0), (CODEC_IDX_HEVC, 8192, 4352, 0), (CODEC_IDX_AV1, 8192, 4352, 0)];
const ENCODE_VCN1: [Codec; 2] = [(CODEC_IDX_MPEG4_AVC, 4096, 4096, 0), (CODEC_IDX_HEVC, 8192, 4352, 0)];

const UQ_METADATA_BYTES: usize = 16;

/// Reply sizes: drm_amdgpu_info_device, _hw_ip, _vbios, _video_caps and the u32 arrays.
pub const DEV_INFO_BYTES: usize = 440;
/// drm_amdgpu_info_device.userq_ip_mask, its last field.
const DEV_INFO_USERQ_IP_MASK: usize = 436;
const HW_IP_INFO_BYTES: usize = 40;
const VBIOS_INFO_BYTES: usize = 200;
const VCE_CLOCK_TABLE_BYTES: usize = 6 * 16 + 8;
/// The largest reply answer writes; VBIOS_IMAGE is copied by the caller instead.
pub const MAX_REPLY_BYTES: usize =
    if DEV_INFO_BYTES > MMR_MAX_COUNT as usize * 4 { DEV_INFO_BYTES } else { MMR_MAX_COUNT as usize * 4 };

/// A decoded drm_amdgpu_info: where the reply goes, its size, the query and the union.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InfoRequest {
    pub return_pointer: u64,
    pub return_size: u32,
    pub query: u32,
    pub words: [u32; 4],
}

fn get32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]])
}

/// Decodes the request; upstream refuses a zero size or pointer before anything else.
pub fn parse_request(argument: &[u8]) -> Result<InfoRequest> {
    if argument.len() < INFO_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }

    let request = InfoRequest {
        return_pointer: get32(argument, 0) as u64 | (get32(argument, 4) as u64) << 32,
        return_size: get32(argument, 8),
        query: get32(argument, 12),
        words: [
            get32(argument, UNION),
            get32(argument, UNION + 4),
            get32(argument, UNION + 8),
            get32(argument, UNION + 12),
        ],
    };

    if request.return_size == 0 || request.return_pointer == 0 {
        return Err(Error::InvalidArgument);
    }
    Ok(request)
}

/// True for the queries answer handles (the rest belong to other modules or are EINVAL).
pub fn is_device_query(query: u32) -> bool {
    matches!(
        query,
        INFO_ACCEL_WORKING
            | INFO_CRTC_FROM_ID
            | INFO_HW_IP_INFO
            | INFO_HW_IP_COUNT
            | INFO_TIMESTAMP
            | INFO_FW_VERSION
            | INFO_NUM_BYTES_MOVED
            | INFO_READ_MMR_REG
            | INFO_DEV_INFO
            | INFO_NUM_EVICTIONS
            | INFO_VCE_CLOCK_TABLE
            | INFO_VBIOS
            | INFO_NUM_HANDLES
            | INFO_SENSOR
            | INFO_NUM_VRAM_CPU_PAGE_FAULTS
            | INFO_RAS_ENABLED_FEATURES
            | INFO_VIDEO_CAPS
            | INFO_MAX_IBS
            | INFO_UQ_FW_AREAS
    )
}

/// The firmware versions FW_VERSION reports, gathered from the file headers, PSP, MES,
/// the SMU and display.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FirmwareFacts {
    pub files: FirmwareVersions,
    pub sos: PspBin,
    pub toc: PspBin,
    pub asd: PspBin,
    /// XGMI, RAS, HDCP, DTM, RAP and secure display, in TA_ORDER.
    pub ta: [PspBin; 6],
    /// adev->pm.fw_version: what GetSmuVersion returned, zero before the SMU ran.
    pub smu_version: u32,
    pub mes_sched_version: u32,
    pub mes_kiq_version: u32,
    pub sdma_instances: u32,
}

/// Ready rings per HW IP (sched.ready and not harvested), before the entity cap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingCounts {
    pub gfx: u32,
    pub compute: u32,
    pub dma: u32,
    pub vcn_enc: u32,
    pub jpeg: u32,
}

/// The device as the INFO queries see it, snapshotted under the device lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceFacts {
    pub accel_working: bool,
    pub device_id: u32,
    pub chip_rev: u32,
    pub external_rev: u32,
    pub pci_rev: u32,
    pub gc: GcInfo,
    pub caches: GcCaches,
    pub backend_enable_mask: u32,
    pub cu_active_number: u32,
    pub cu_bitmap: [[u32; 4]; 4],
    pub tcc_disabled_mask: u32,
    pub ta_cntl2_truncate_coord_mode: bool,
    pub gb_addr_config: u32,
    /// The SMU reference clock (spll.reference_freq) in 10 kHz units.
    pub xclk_10khz: u32,
    pub dpm_enabled: bool,
    /// GFXCLK and UCLK ranges in MHz from the DPM tables, and the VBIOS boot clocks in
    /// 10 kHz units for DPM off (adev->clock.default_sclk and _mclk).
    pub sclk_mhz: (u32, u32),
    pub mclk_mhz: (u32, u32),
    pub boot_clocks_10khz: (u32, u32),
    /// smu_umd_pstate standard and peak GFXCLK and UCLK, in MHz.
    pub pstate_sclk_mhz: (u32, u32),
    pub pstate_mclk_mhz: (u32, u32),
    pub vram_type: u32,
    pub vram_width: u32,
    pub pcie_gen: u32,
    pub pcie_lanes: u32,
    pub max_pfn: u64,
    pub va_reserved_bottom: u64,
    pub va_reserved_top: u64,
    pub va_hole_start: u64,
    pub va_hole_end: u64,
    pub mall_size: u64,
    pub rings: RingCounts,
    /// Discovered VCN instances and the harvested ones (bit per instance).
    pub vcn_instances: u32,
    pub vcn_harvest_mask: u32,
    pub jpeg_present: bool,
    /// IP_VERSION_MAJ_MIN_REV of GC, SDMA0 and UVD (VCN) from discovery.
    pub gc_version: u32,
    pub sdma_version: u32,
    pub uvd_version: u32,
    pub firmware: FirmwareFacts,
    pub dmcub_version: u32,
    pub vbios_size: u32,
    pub vbios: VbiosStrings,
    /// soc21_allowed_read_registers resolved to dwords (0 when the IP has no base).
    pub allowed_registers: [u32; ALLOWED_REGISTERS],
    pub gb_addr_config_dword: u32,
    /// num_bytes_moved, num_evictions and num_vram_cpu_page_faults.
    pub bytes_moved: u64,
    pub evictions: u64,
    pub vram_cpu_page_faults: u64,
    /// amdgpu_userq_get_supported_ip_mask, and the MES HQDs left to user queues of the
    /// GFX, compute and DMA types when the user_queue parameter allows them (M12).
    pub userq_ip_mask: u32,
    pub userq_slots: [u32; 3],
    /// The RAS_ENABLED_FEATURES word, None when RAS is off (no RAS context, EINVAL).
    pub ras_features: Option<u64>,
}

/// soc21_allowed_read_registers holds 19 entries.
pub const ALLOWED_REGISTERS: usize = 19;

/// What answer needs from the hardware while the caller holds the device.
pub trait InfoHardware {
    /// RREG32 of an allowed register dword.
    fn read_register(&mut self, dword: u32) -> Result<u32>;
    /// amdgpu_gfx_get_gpu_clock_counter (the SMUIO golden TSC on GC 11.0.0).
    fn gpu_clock_counter(&mut self) -> Result<u64>;
    /// The SMU metrics table, refreshed as the sensors read it.
    fn metrics(&mut self) -> Result<Metrics>;
    /// The CRTC index of a DRM CRTC object id (amdgpu_crtc->crtc_id).
    fn crtc_index(&mut self, object_id: u32) -> Result<u32>;
}

/// What a query wants the caller to copy: reply bytes, or a VBIOS image range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reply {
    Bytes(usize),
    VbiosImage { offset: u32, length: u32 },
}

fn put32(out: &mut [u8], offset: usize, value: u32) {
    out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put64(out: &mut [u8], offset: usize, value: u64) {
    out[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

/// Copies at most return_size bytes, as every upstream copy_to_user takes the minimum.
fn sized(request: &InfoRequest, bytes: usize) -> Reply {
    Reply::Bytes(bytes.min(request.return_size as usize))
}

/// amdgpu_info_ioctl for the device queries. out must hold MAX_REPLY_BYTES; it is zeroed
/// first, so a reply that leaves fields out reports them as zero.
pub fn answer<H: InfoHardware + ?Sized>(
    request: &InfoRequest,
    facts: &DeviceFacts,
    hw: &mut H,
    out: &mut [u8],
) -> Result<Reply> {
    let out = out.get_mut(..MAX_REPLY_BYTES).ok_or(Error::InvalidArgument)?;
    out.fill(0);
    let [word0, word1, word2, _] = request.words;

    match request.query {
        INFO_ACCEL_WORKING => {
            put32(out, 0, facts.accel_working as u32);
            Ok(sized(request, 4))
        }
        INFO_CRTC_FROM_ID => {
            put32(out, 0, hw.crtc_index(word0)?);
            Ok(sized(request, 4))
        }
        INFO_HW_IP_INFO => {
            hw_ip_info(facts, word0, word1, out)?;
            Ok(sized(request, HW_IP_INFO_BYTES))
        }
        INFO_HW_IP_COUNT => {
            put32(out, 0, hw_ip_count(facts, word0)?);
            Ok(sized(request, 4))
        }
        INFO_TIMESTAMP => {
            put64(out, 0, hw.gpu_clock_counter()?);
            Ok(sized(request, 8))
        }
        INFO_FW_VERSION => {
            // We only support one instance of each IP block (query_fw.ip_instance).
            if word1 != 0 {
                return Err(Error::InvalidArgument);
            }
            let (version, feature) = firmware_info(facts, word0, word2)?;
            put32(out, 0, version);
            put32(out, 4, feature);
            Ok(sized(request, 8))
        }
        INFO_NUM_BYTES_MOVED => counter(request, out, facts.bytes_moved),
        INFO_NUM_EVICTIONS => counter(request, out, facts.evictions),
        INFO_NUM_VRAM_CPU_PAGE_FAULTS => counter(request, out, facts.vram_cpu_page_faults),
        INFO_READ_MMR_REG => read_mmr_reg(request, facts, hw, out),
        INFO_DEV_INFO => {
            dev_info(facts, out);
            Ok(sized(request, DEV_INFO_BYTES))
        }
        // No VCE: every entry of the clock table stays invalid.
        INFO_VCE_CLOCK_TABLE => Ok(sized(request, VCE_CLOCK_TABLE_BYTES)),
        INFO_VBIOS => vbios(request, facts, out),
        // Unlimited UVD handles since Polaris (ENODATA); other types are EINVAL.
        INFO_NUM_HANDLES => match word0 {
            HW_IP_UVD => Err(Error::NoData),
            _ => Err(Error::InvalidArgument),
        },
        INFO_SENSOR => {
            put32(out, 0, sensor(facts, hw, word0)?);
            Ok(sized(request, 4))
        }
        // The RAS context exists without enabled features on this board.
        INFO_RAS_ENABLED_FEATURES => counter(request, out, facts.ras_features.ok_or(Error::InvalidArgument)?),
        INFO_VIDEO_CAPS => {
            video_caps(facts, word0, out)?;
            Ok(sized(request, CODEC_IDX_COUNT * CODEC_INFO_BYTES))
        }
        INFO_MAX_IBS => {
            for hw_ip in 0..HW_IP_COUNT {
                put32(out, hw_ip * 4, crate::submit::cs::max_ibs(hw_ip as u32) as u32);
            }
            Ok(sized(request, HW_IP_COUNT * 4))
        }
        INFO_UQ_FW_AREAS => {
            uq_fw_areas(word0, out)?;
            Ok(sized(request, UQ_METADATA_BYTES))
        }
        _ => Err(Error::InvalidArgument),
    }
}

fn counter(request: &InfoRequest, out: &mut [u8], value: u64) -> Result<Reply> {
    put64(out, 0, value);
    Ok(sized(request, 8))
}

/// IP_VERSION_MAJ_MIN_REV.
pub const fn ip_version(major: u8, minor: u8, revision: u8) -> u32 {
    (major as u32) << 16 | (minor as u32) << 8 | revision as u32
}

/// amdgpu_hw_ip_info. A type whose block Navi 31 lacks (UVD, VCE, VPE) answers zeros.
fn hw_ip_info(facts: &DeviceFacts, hw_ip: u32, instance: u32, out: &mut [u8]) -> Result<()> {
    if instance >= HW_IP_INSTANCE_MAX_COUNT {
        return Err(Error::InvalidArgument);
    }

    let (rings, block, discovery, alignment) = match hw_ip {
        HW_IP_GFX => (facts.rings.gfx, Some(GFX_BLOCK_VERSION), facts.gc_version, CP_IB_ALIGNMENT),
        HW_IP_COMPUTE => (facts.rings.compute, Some(GFX_BLOCK_VERSION), facts.gc_version, CP_IB_ALIGNMENT),
        HW_IP_DMA => (facts.rings.dma, Some(SDMA_BLOCK_VERSION), facts.sdma_version, SDMA_IB_ALIGNMENT),
        HW_IP_UVD | HW_IP_VCE | HW_IP_UVD_ENC | HW_IP_VPE => (0, None, 0, (0, 0)),
        // VCN 4 has only unified rings, so the decode type finds the block and no ring.
        HW_IP_VCN_DEC => (0, Some(VCN_BLOCK_VERSION), facts.uvd_version, VIDEO_IB_ALIGNMENT),
        HW_IP_VCN_ENC => (facts.rings.vcn_enc, Some(VCN_BLOCK_VERSION), facts.uvd_version, ENCODE_IB_ALIGNMENT),
        HW_IP_VCN_JPEG => {
            let block = if facts.jpeg_present { JPEG_BLOCK_VERSION } else { VCN_BLOCK_VERSION };
            (facts.rings.jpeg, Some(block), facts.uvd_version, VIDEO_IB_ALIGNMENT)
        }
        _ => return Err(Error::InvalidArgument),
    };

    let video = matches!(hw_ip, HW_IP_VCN_DEC | HW_IP_VCN_ENC | HW_IP_VCN_JPEG);
    let Some((major, minor)) = block.filter(|_| !video || facts.vcn_instances > 0) else {
        return Ok(());
    };

    let rings = rings.min(NUM_ENTITIES[hw_ip as usize] as u32);
    let slots = match hw_ip {
        HW_IP_GFX => facts.userq_slots[0],
        HW_IP_COMPUTE => facts.userq_slots[1],
        HW_IP_DMA => facts.userq_slots[2],
        _ => 0,
    };
    put32(out, 0, major);
    put32(out, 4, minor);
    put64(out, 8, 0);
    put32(out, 16, alignment.0);
    put32(out, 20, alignment.1);
    put32(out, 24, (1u32 << rings) - 1);
    put32(out, 28, discovery);
    put32(out, 32, slots);
    Ok(())
}

/// The AMDGPU_INFO_HW_IP_COUNT instance count of a type's block.
fn hw_ip_count(facts: &DeviceFacts, hw_ip: u32) -> Result<u32> {
    match hw_ip {
        HW_IP_GFX | HW_IP_COMPUTE => Ok(1),
        HW_IP_DMA => Ok(facts.firmware.sdma_instances),
        HW_IP_VCN_DEC | HW_IP_VCN_ENC if facts.vcn_instances > 0 => Ok(facts.vcn_instances),
        // num_jpeg_inst * num_jpeg_rings: one of each on JPEG 4.0.
        HW_IP_VCN_JPEG if facts.jpeg_present => Ok(1),
        HW_IP_VCN_JPEG if facts.vcn_instances > 0 => Ok(facts.vcn_instances),
        _ => Err(Error::InvalidArgument),
    }
}

fn bin(bin: &PspBin) -> (u32, u32) {
    (bin.fw_version, bin.feature_version)
}

/// amdgpu_firmware_info for the blocks Navi 31 has; the others report zero.
pub fn firmware_info(facts: &DeviceFacts, fw_type: u32, index: u32) -> Result<(u32, u32)> {
    let fw = &facts.firmware;
    let files = &fw.files;
    let mes = |version: u32| (version & MES_VERSION_MASK, (version & MES_FEAT_VERSION_MASK) >> MES_FEAT_VERSION_SHIFT);

    Ok(match fw_type {
        FW_VCE | FW_UVD | FW_GMC | FW_GFX_CE | FW_MP5 | FW_DMCU | FW_CAP | FW_VPE => (0, 0),
        FW_VCN => (files.vcn, 0),
        FW_GFX_ME => (files.me, files.me_feature),
        FW_GFX_PFP => (files.pfp, files.pfp_feature),
        FW_GFX_RLC => (files.rlc, files.rlc_feature),
        FW_GFX_RLC_RESTORE_LIST_CNTL => (files.rlc_srlc, files.rlc_srlc_feature),
        FW_GFX_RLC_RESTORE_LIST_GPM_MEM => (files.rlc_srlg, files.rlc_srlg_feature),
        FW_GFX_RLC_RESTORE_LIST_SRM_MEM => (files.rlc_srls, files.rlc_srls_feature),
        FW_GFX_RLCP => (files.rlcp, files.rlcp_feature),
        FW_GFX_RLCV => (files.rlcv, files.rlcv_feature),
        // GFX 11 has one MEC firmware; mec2 stays zero.
        FW_GFX_MEC => match index {
            0 => (files.mec, files.mec_feature),
            1 => (0, 0),
            _ => return Err(Error::InvalidArgument),
        },
        FW_SMC => (fw.smu_version, 0),
        FW_TA => {
            let slot = TA_ORDER.iter().position(|kind| *kind == index).ok_or(Error::InvalidArgument)?;
            bin(&fw.ta[slot])
        }
        FW_SDMA if index < fw.sdma_instances => (files.sdma, files.sdma_feature),
        FW_SDMA => return Err(Error::InvalidArgument),
        FW_SOS => bin(&fw.sos),
        FW_ASD => bin(&fw.asd),
        FW_DMCUB => (facts.dmcub_version, 0),
        FW_TOC => bin(&fw.toc),
        FW_MES_KIQ => mes(fw.mes_kiq_version),
        FW_MES => mes(fw.mes_sched_version),
        FW_IMU => (files.imu, 0),
        _ => return Err(Error::InvalidArgument),
    })
}

/// AMDGPU_INFO_READ_MMR_REG through soc21_read_register: only allowed registers, none
/// GRBM-indexed, and GB_ADDR_CONFIG from the cached value.
fn read_mmr_reg<H: InfoHardware + ?Sized>(
    request: &InfoRequest,
    facts: &DeviceFacts,
    hw: &mut H,
    out: &mut [u8],
) -> Result<Reply> {
    let [dword_offset, count, instance, _] = request.words;
    let se = instance & MMR_SE_INDEX_MASK;
    let sh = (instance >> MMR_SH_INDEX_SHIFT) & MMR_SH_INDEX_MASK;

    if (se != MMR_SE_INDEX_MASK && se >= GFX_MAX_SE) || (sh != MMR_SH_INDEX_MASK && sh >= GFX_MAX_SH_PER_SE) {
        return Err(Error::InvalidArgument);
    }
    if count > MMR_MAX_COUNT {
        return Err(Error::InvalidArgument);
    }

    for index in 0..count {
        let dword = dword_offset.wrapping_add(index);
        if dword == 0 || !facts.allowed_registers.contains(&dword) {
            return Err(Error::Fault);
        }
        let value = if dword == facts.gb_addr_config_dword && facts.gb_addr_config != 0 {
            facts.gb_addr_config
        } else {
            hw.read_register(dword)?
        };
        put32(out, index as usize * 4, value);
    }

    Ok(sized(request, count as usize * 4))
}

/// AMDGPU_INFO_DEV_INFO with drm_amdgpu_info_device's layout.
fn dev_info(facts: &DeviceFacts, out: &mut [u8]) {
    let gc = &facts.gc;
    let caches = &facts.caches;

    put32(out, 0, facts.device_id);
    put32(out, 4, facts.chip_rev);
    put32(out, 8, facts.external_rev);
    put32(out, 12, facts.pci_rev);
    put32(out, 16, FAMILY_GC_11_0_0);
    put32(out, 20, gc.max_shader_engines);
    put32(out, 24, gc.max_sh_per_se);
    put32(out, 28, facts.xclk_10khz * KHZ_PER_10KHZ);

    // amdgpu_dpm_get_sclk and _mclk in kHz with DPM, the VBIOS boot clocks without.
    let (min_sclk, max_sclk, min_mclk, max_mclk) = if facts.dpm_enabled {
        let khz = |mhz: u32| mhz as u64 * KHZ_PER_MHZ;
        (khz(facts.sclk_mhz.0), khz(facts.sclk_mhz.1), khz(facts.mclk_mhz.0), khz(facts.mclk_mhz.1))
    } else {
        let sclk = facts.boot_clocks_10khz.0 as u64 * KHZ_PER_10KHZ as u64;
        let mclk = facts.boot_clocks_10khz.1 as u64 * KHZ_PER_10KHZ as u64;
        (sclk, sclk, mclk, mclk)
    };
    put64(out, 32, max_sclk);
    put64(out, 40, max_mclk);
    put32(out, 48, facts.cu_active_number);
    for (se, row) in facts.cu_bitmap.iter().enumerate() {
        for (sh, bits) in row.iter().enumerate() {
            put32(out, 56 + (se * 4 + sh) * 4, *bits);
        }
    }
    put32(out, 120, facts.backend_enable_mask);
    put32(out, 124, gc.max_backends_per_se * gc.max_shader_engines);
    put32(out, 128, MAX_HW_CONTEXTS);
    put32(out, 132, facts.pcie_gen);

    // Bare metal: no fusion, preemption (mcbp) or TMZ on GC 11.0.0 by default.
    let mut ids_flags = IDS_FLAGS_GANG_SUBMIT;
    if facts.ta_cntl2_truncate_coord_mode {
        ids_flags |= IDS_FLAGS_CONFORMANT_TRUNC_COORD;
    }
    put64(out, 136, ids_flags);

    let vm_size = (facts.max_pfn * GPU_PAGE_BYTES as u64).saturating_sub(facts.va_reserved_top);
    put64(out, 144, facts.va_reserved_bottom);
    put64(out, 152, vm_size.min(facts.va_hole_start));
    put32(out, 160, GPU_PAGE_BYTES);
    put32(out, 164, (1 << VM_FRAGMENT_SIZE) * GPU_PAGE_BYTES);
    put32(out, 168, GPU_PAGE_BYTES);
    put32(out, 176, facts.vram_type);
    put32(out, 180, facts.vram_width);
    put32(out, 188, caches.double_offchip_lds_buf);
    put32(out, 240, gc.wave_front_size);
    put32(out, 244, gc.max_gprs);
    put32(out, 248, gc.max_cu_per_sh);
    put32(out, 252, gc.max_texture_channel_caches);
    put32(out, 256, caches.gs_vgt_table_depth);
    put32(out, 260, caches.gs_prim_buffer_depth);
    put32(out, 264, caches.max_gs_threads);
    put32(out, 268, facts.pcie_lanes);
    if vm_size > facts.va_hole_start {
        put64(out, 336, facts.va_hole_end);
        put64(out, 344, facts.va_hole_end | vm_size);
    }
    put64(out, 360, facts.tcc_disabled_mask as u64);
    put64(out, 368, min_sclk);
    put64(out, 376, min_mclk);
    put32(out, 384, caches.tcp_l1_size);
    put32(out, 388, caches.num_sqc_per_wgp);
    put32(out, 392, caches.l1_data_cache_size_per_sqc);
    put32(out, 396, caches.l1_instruction_cache_size_per_sqc);
    put32(out, 400, caches.gl1c_size_per_instance * caches.gl1c_per_sa);
    put32(out, 404, caches.gl2c_per_gpu);
    put64(out, 408, facts.mall_size);
    // The CP shadow is off on bare metal (cp_gfx_shadow).
    put32(out, DEV_INFO_USERQ_IP_MASK, facts.userq_ip_mask);
}

/// AMDGPU_INFO_VBIOS: the size, a range of the image (the caller copies it) or the
/// atom_context strings.
fn vbios(request: &InfoRequest, facts: &DeviceFacts, out: &mut [u8]) -> Result<Reply> {
    let [kind, offset, _, _] = request.words;

    match kind {
        VBIOS_SIZE => {
            put32(out, 0, facts.vbios_size);
            Ok(sized(request, 4))
        }
        VBIOS_IMAGE => {
            if offset >= facts.vbios_size {
                return Err(Error::InvalidArgument);
            }
            Ok(Reply::VbiosImage { offset, length: request.return_size.min(facts.vbios_size - offset) })
        }
        VBIOS_INFO => {
            let strings = &facts.vbios;
            out[..64].copy_from_slice(&strings.name);
            out[64..128].copy_from_slice(&strings.part_number);
            put32(out, 128, strings.version);
            out[136..168].copy_from_slice(&strings.version_string);
            out[168..200].copy_from_slice(&strings.date);
            Ok(sized(request, VBIOS_INFO_BYTES))
        }
        _ => Err(Error::InvalidArgument),
    }
}

/// AMDGPU_INFO_SENSOR through smu_read_sensor and smu_v13_0_0_read_sensor; anything the
/// SMU does not report is EINVAL, and DPM off is ENOENT.
fn sensor<H: InfoHardware + ?Sized>(facts: &DeviceFacts, hw: &mut H, kind: u32) -> Result<u32> {
    if !facts.dpm_enabled {
        return Err(Error::NoEntry);
    }

    match kind {
        SENSOR_STABLE_PSTATE_GFX_SCLK => return Ok(facts.pstate_sclk_mhz.0),
        SENSOR_STABLE_PSTATE_GFX_MCLK => return Ok(facts.pstate_mclk_mhz.0),
        SENSOR_PEAK_PSTATE_GFX_SCLK => return Ok(facts.pstate_sclk_mhz.1),
        SENSOR_PEAK_PSTATE_GFX_MCLK => return Ok(facts.pstate_mclk_mhz.1),
        // SMU 13.0.0 has no VDDNB or input power sensor; average power has no fallback.
        SENSOR_VDDNB | SENSOR_GPU_INPUT_POWER => return Err(Error::InvalidArgument),
        SENSOR_GFX_SCLK | SENSOR_GFX_MCLK | SENSOR_GPU_TEMP | SENSOR_GPU_LOAD | SENSOR_GPU_AVG_POWER
        | SENSOR_VDDGFX => {}
        _ => return Err(Error::InvalidArgument),
    }

    let metrics = hw.metrics().map_err(|_| Error::InvalidArgument)?;
    Ok(match kind {
        SENSOR_GFX_SCLK => metrics.average_gfxclk() as u32,
        SENSOR_GFX_MCLK => metrics.curr_clock[crate::ip::smu13::PPCLK_UCLK as usize],
        SENSOR_GPU_TEMP => metrics.temp_edge as u32 * MILLIDEGREES_PER_DEGREE,
        SENSOR_GPU_LOAD => metrics.gfx_activity as u32,
        SENSOR_GPU_AVG_POWER => metrics.socket_power_w as u32,
        _ => metrics.avg_voltage_gfx as u32,
    })
}

/// soc21_query_video_codecs for VCN 4.0.0 into drm_amdgpu_info_video_caps.
fn video_caps(facts: &DeviceFacts, kind: u32, out: &mut [u8]) -> Result<()> {
    if facts.vcn_instances == 0 || facts.vcn_harvest_mask.count_ones() == facts.vcn_instances {
        return Err(Error::InvalidArgument);
    }

    let vcn0_harvested = facts.vcn_harvest_mask & 1 != 0;
    let codecs: &[Codec] = match (kind, vcn0_harvested) {
        (VIDEO_CAPS_DECODE, false) => &DECODE_VCN0,
        (VIDEO_CAPS_DECODE, true) => &DECODE_VCN1,
        (VIDEO_CAPS_ENCODE, false) => &ENCODE_VCN0,
        (VIDEO_CAPS_ENCODE, true) => &ENCODE_VCN1,
        _ => return Err(Error::InvalidArgument),
    };

    for (index, width, height, level) in codecs.iter().copied() {
        let base = index as usize * CODEC_INFO_BYTES;
        put32(out, base, 1);
        put32(out, base + 4, width);
        put32(out, base + 8, height);
        put32(out, base + 12, width * height);
        put32(out, base + 16, level);
    }
    Ok(())
}

/// AMDGPU_INFO_UQ_FW_AREAS: the queue metadata of each user-queue type.
fn uq_fw_areas(hw_ip: u32, out: &mut [u8]) -> Result<()> {
    match hw_ip {
        HW_IP_GFX => {
            put32(out, 0, gfx11::USERQ_SHADOW_SIZE as u32);
            put32(out, 4, gfx11::USERQ_SHADOW_ALIGNMENT as u32);
            put32(out, 8, gfx11::USERQ_CSA_SIZE as u32);
            put32(out, 12, gfx11::USERQ_CSA_ALIGNMENT as u32);
        }
        HW_IP_COMPUTE => {
            put32(out, 0, gfx11::USERQ_EOP_SIZE as u32);
            put32(out, 4, gfx11::USERQ_EOP_ALIGNMENT as u32);
        }
        HW_IP_DMA => {
            put32(out, 0, sdma6::USERQ_CSA_SIZE as u32);
            put32(out, 4, sdma6::USERQ_CSA_ALIGNMENT as u32);
        }
        _ => return Err(Error::InvalidArgument),
    }
    Ok(())
}
