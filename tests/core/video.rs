//! Module: tests::core::video
//! Purpose: M11 without a device: the INFO queries on a hand-made snapshot, the VBIOS and
//! discovery facts they report, the VCN instance check and JPEG CS parser, the video
//! contexts and the scheduler's begin_use hold on gated video rings.
//! Created: 2026-12-09
//! Architecture: calls slate_xtx::uapi::info, vbios, device::discovery, ip::vcn4, ip::jpeg4,
//! submit::ctx and submit::sched directly; the GPU-model cases live in tests/core/device.rs.
//! Selected with test.sh core:unit video.

#[path = "support/discovery_image.rs"]
mod discovery_image;

use std::collections::HashMap;

use slate_xtx::device::discovery::{self, GcInfo, IpMap};
use slate_xtx::error::Error;
use slate_xtx::ip::jpeg4::{self, packetj, PACKETJ_CONDITION_CHECK0, PACKETJ_CONDITION_CHECK3, PACKETJ_TYPE0};
use slate_xtx::ip::vcn4::{self, CsReader};
use slate_xtx::power::sensors::Metrics;
use slate_xtx::submit::ctx::{self, HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX, HW_IP_VCN_DEC, HW_IP_VCN_ENC, HW_IP_VCN_JPEG};
use slate_xtx::submit::state::{RING_JPEG, RING_VCN0, VIDEO_RINGS};
use slate_xtx::uapi::info::{self, DeviceFacts, InfoHardware, InfoRequest, Reply, DEV_INFO_BYTES, MAX_REPLY_BYTES};
use slate_xtx::vbios::atom::AtomBios;
use slate_xtx::vbios::{self, VbiosStrings};

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

/// A Navi 31 snapshot as probe would fill it on the reference card.
fn facts() -> DeviceFacts {
    let mut facts = DeviceFacts {
        accel_working: true,
        device_id: 0x744C,
        chip_rev: 0xC8,
        external_rev: 0xC9,
        pci_rev: 0xC8,
        gc: GcInfo {
            max_shader_engines: 6,
            max_cu_per_sh: 8,
            max_sh_per_se: 2,
            max_backends_per_se: 4,
            max_texture_channel_caches: 24,
            max_gprs: 1536,
            wave_front_size: 32,
            ..GcInfo::default()
        },
        backend_enable_mask: 0x00FF_FFFF,
        cu_active_number: 96,
        tcc_disabled_mask: 0,
        ta_cntl2_truncate_coord_mode: true,
        gb_addr_config: 0x0054_5442,
        xclk_10khz: 10_000,
        dpm_enabled: true,
        sclk_mhz: (500, 2525),
        mclk_mhz: (97, 1249),
        boot_clocks_10khz: (50_000, 125_000),
        pstate_sclk_mhz: (1800, 2525),
        pstate_mclk_mhz: (1249, 1249),
        vram_type: vbios::AMDGPU_VRAM_TYPE_GDDR6,
        vram_width: 384,
        pcie_gen: 4,
        pcie_lanes: 16,
        max_pfn: 1 << 36,
        va_reserved_bottom: slate_xtx::memory::vm::VA_RESERVED_BOTTOM,
        va_reserved_top: slate_xtx::memory::vm::VA_RESERVED_TOP,
        va_hole_start: slate_xtx::memory::vm::VA_HOLE_START,
        va_hole_end: slate_xtx::memory::vm::VA_HOLE_END,
        mall_size: 96 << 20,
        vcn_instances: 2,
        jpeg_present: true,
        gc_version: info::ip_version(11, 0, 0),
        sdma_version: info::ip_version(6, 0, 0),
        uvd_version: info::ip_version(4, 0, 0),
        dmcub_version: 0x0700_2200,
        vbios_size: 4096,
        gb_addr_config_dword: 0x263E,
        bytes_moved: 1 << 20,
        evictions: 3,
        ..DeviceFacts::default()
    };
    facts.cu_bitmap[0][0] = 0xFFFF;
    facts.rings = info::RingCounts { gfx: 1, compute: 8, dma: 2, vcn_enc: 2, jpeg: 1 };
    facts.allowed_registers[0] = 0x2004;
    facts.allowed_registers[18] = 0x263E;
    facts.firmware.files.me = 2030;
    facts.firmware.files.me_feature = 35;
    facts.firmware.files.mec = 2060;
    facts.firmware.files.vcn = 0x0400_0000 | 23;
    facts.firmware.files.sdma = 21;
    facts.firmware.ta[2].fw_version = 0x1700_0040;
    facts.firmware.smu_version = 0x004E_6C00;
    facts.firmware.mes_sched_version = 0x0001_0076;
    facts.firmware.sdma_instances = 2;
    facts
}

/// Registers, the TSC, metrics and CRTCs of a fake device.
#[derive(Default)]
struct FakeInfo {
    registers: HashMap<u32, u32>,
    reads: Vec<u32>,
    tsc: u64,
    metrics: Option<Metrics>,
}

impl InfoHardware for FakeInfo {
    fn read_register(&mut self, dword: u32) -> Result<u32, Error> {
        self.reads.push(dword);
        Ok(self.registers.get(&dword).copied().unwrap_or(0))
    }

    fn gpu_clock_counter(&mut self) -> Result<u64, Error> {
        Ok(self.tsc)
    }

    fn metrics(&mut self) -> Result<Metrics, Error> {
        self.metrics.ok_or(Error::NotSupported)
    }

    fn crtc_index(&mut self, object_id: u32) -> Result<u32, Error> {
        if object_id == 77 {
            Ok(1)
        } else {
            Err(Error::InvalidArgument)
        }
    }
}

fn request(query: u32, words: [u32; 4]) -> InfoRequest {
    InfoRequest { return_pointer: 0x1000, return_size: 4096, query, words }
}

fn ask(query: u32, words: [u32; 4], facts: &DeviceFacts, hw: &mut FakeInfo) -> Result<Vec<u8>, Error> {
    let mut out = vec![0xA5u8; MAX_REPLY_BYTES];
    match info::answer(&request(query, words), facts, hw, &mut out)? {
        Reply::Bytes(length) => Ok(out[..length].to_vec()),
        Reply::VbiosImage { offset, length } => Ok(vec![offset as u8, length as u8]),
    }
}

#[test]
fn requests_need_a_return_pointer_and_size_and_only_device_queries_are_taken() {
    let mut argument = [0u8; info::INFO_ARG_BYTES];
    argument[12..16].copy_from_slice(&info::INFO_DEV_INFO.to_le_bytes());
    assert_eq!(info::parse_request(&argument), Err(Error::InvalidArgument));
    argument[0..8].copy_from_slice(&0x7000u64.to_le_bytes());
    assert_eq!(info::parse_request(&argument), Err(Error::InvalidArgument));
    argument[8..12].copy_from_slice(&64u32.to_le_bytes());
    argument[16..20].copy_from_slice(&7u32.to_le_bytes());
    let parsed = info::parse_request(&argument).unwrap();
    assert_eq!((parsed.return_pointer, parsed.return_size, parsed.query, parsed.words[0]), (0x7000, 64, 0x16, 7));

    // The memory queries and VRAM_LOST_COUNTER belong to memory and submission.
    for query in [0x10, 0x11, 0x13, 0x14, 0x17, 0x19, 0x1F, 0x23] {
        assert!(!info::is_device_query(query), "query {query:#x}");
    }
    for query in [0x00, 0x02, 0x03, 0x05, 0x0e, 0x15, 0x16, 0x1B, 0x1D, 0x21, 0x22] {
        assert!(info::is_device_query(query), "query {query:#x}");
    }
}

#[test]
fn dev_info_reports_the_gc_11_0_0_layout_mesa_reads() {
    let mut hw = FakeInfo::default();
    let mut facts = facts();
    facts.caches.tcp_l1_size = 32;
    facts.caches.gl1c_per_sa = 1;
    facts.caches.gl1c_size_per_instance = 256;
    facts.caches.gl2c_per_gpu = 6144;
    let reply = ask(info::INFO_DEV_INFO, [0; 4], &facts, &mut hw).unwrap();

    assert_eq!(reply.len(), DEV_INFO_BYTES);
    assert_eq!(u32_at(&reply, 0), 0x744C);
    assert_eq!(u32_at(&reply, 16), info::FAMILY_GC_11_0_0);
    assert_eq!((u32_at(&reply, 20), u32_at(&reply, 24)), (6, 2));
    assert_eq!(u32_at(&reply, 28), 100_000, "100 MHz GPU counter in kHz");
    assert_eq!(u64_at(&reply, 32), 2_525_000, "max engine clock in kHz");
    assert_eq!(u64_at(&reply, 40), 1_249_000);
    assert_eq!((u64_at(&reply, 368), u64_at(&reply, 376)), (500_000, 97_000));
    assert_eq!(u32_at(&reply, 48), 96);
    assert_eq!(u32_at(&reply, 56), 0xFFFF);
    assert_eq!((u32_at(&reply, 120), u32_at(&reply, 124), u32_at(&reply, 128)), (0x00FF_FFFF, 24, 8));
    assert_eq!(u64_at(&reply, 136), 0x10 | 0x08, "gang submit and conformant trunc coord");
    assert_eq!(u64_at(&reply, 144), 1 << 16);
    assert_eq!(u64_at(&reply, 152), slate_xtx::memory::vm::VA_HOLE_START);
    assert_eq!(u64_at(&reply, 336), slate_xtx::memory::vm::VA_HOLE_END);
    assert_eq!(u32_at(&reply, 164), 2 << 20, "2 MiB PTE fragment");
    assert_eq!((u32_at(&reply, 176), u32_at(&reply, 180)), (9, 384));
    assert_eq!((u32_at(&reply, 132), u32_at(&reply, 268)), (4, 16));
    assert_eq!((u32_at(&reply, 384), u32_at(&reply, 400), u32_at(&reply, 404)), (32, 256, 6144));
    assert_eq!(u64_at(&reply, 408), 96 << 20);
    assert_eq!(u32_at(&reply, 436), 0, "no user queues");

    // Without DPM the VBIOS boot clocks stand for both ends.
    facts.dpm_enabled = false;
    let reply = ask(info::INFO_DEV_INFO, [0; 4], &facts, &mut hw).unwrap();
    assert_eq!((u64_at(&reply, 32), u64_at(&reply, 368)), (500_000, 500_000));

    // A short return size is honoured.
    let mut out = vec![0u8; MAX_REPLY_BYTES];
    let short = InfoRequest { return_size: 8, ..request(info::INFO_DEV_INFO, [0; 4]) };
    assert_eq!(info::answer(&short, &facts, &mut hw, &mut out), Ok(Reply::Bytes(8)));
}

#[test]
fn hw_ip_info_and_count_describe_the_video_engines() {
    let mut hw = FakeInfo::default();
    let facts = facts();

    let enc = ask(info::INFO_HW_IP_INFO, [HW_IP_VCN_ENC, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!(enc.len(), 40);
    assert_eq!((u32_at(&enc, 0), u32_at(&enc, 4)), (4, 0));
    assert_eq!((u32_at(&enc, 16), u32_at(&enc, 20)), (256, 4));
    assert_eq!(u32_at(&enc, 24), 0b1, "two unified rings, one entity");
    assert_eq!(u32_at(&enc, 28), 0x0004_0000);

    let dec = ask(info::INFO_HW_IP_INFO, [HW_IP_VCN_DEC, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!((u32_at(&dec, 0), u32_at(&dec, 24), u32_at(&dec, 20)), (4, 0, 64), "VCN 4 has no decode ring");

    let jpeg = ask(info::INFO_HW_IP_INFO, [HW_IP_VCN_JPEG, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!((u32_at(&jpeg, 0), u32_at(&jpeg, 24), u32_at(&jpeg, 16)), (4, 1, 256));

    let compute = ask(info::INFO_HW_IP_INFO, [HW_IP_COMPUTE, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!((u32_at(&compute, 0), u32_at(&compute, 24)), (11, 0b1111));
    let dma = ask(info::INFO_HW_IP_INFO, [HW_IP_DMA, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!((u32_at(&dma, 0), u32_at(&dma, 24), u32_at(&dma, 28)), (6, 0b11, 0x0006_0000));

    // UVD and VCE are absent: zeros, not an error.
    let uvd = ask(info::INFO_HW_IP_INFO, [3, 0, 0, 0], &facts, &mut hw).unwrap();
    assert!(uvd.iter().all(|byte| *byte == 0));
    assert_eq!(ask(info::INFO_HW_IP_INFO, [HW_IP_GFX, 1, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));
    assert_eq!(ask(info::INFO_HW_IP_INFO, [10, 0, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));

    let count =
        |ip| ask(info::INFO_HW_IP_COUNT, [ip, 0, 0, 0], &facts, &mut FakeInfo::default()).map(|r| u32_at(&r, 0));
    assert_eq!(count(HW_IP_VCN_ENC), Ok(2));
    assert_eq!(count(HW_IP_VCN_JPEG), Ok(1));
    assert_eq!(count(HW_IP_DMA), Ok(2));
    assert_eq!(count(HW_IP_GFX), Ok(1));
    assert_eq!(count(4), Err(Error::InvalidArgument), "no VCE block");
}

#[test]
fn video_caps_follow_the_vcn_4_0_0_tables_and_harvesting() {
    let mut hw = FakeInfo::default();
    let mut facts = facts();

    let decode = ask(info::INFO_VIDEO_CAPS, [0, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!(decode.len(), 192);
    let codec =
        |reply: &[u8], index: usize| -> [u32; 5] { core::array::from_fn(|f| u32_at(reply, index * 24 + f * 4)) };
    assert_eq!(codec(&decode, 3), [1, 4096, 4096, 4096 * 4096, 52]);
    assert_eq!(codec(&decode, 4), [1, 8192, 4352, 8192 * 4352, 186]);
    assert_eq!(codec(&decode, 5)[..3], [1, 16384, 16384]);
    assert_eq!(codec(&decode, 7)[0], 1, "AV1 decode on instance 0");
    assert_eq!(codec(&decode, 0)[0], 0, "no MPEG2");

    let encode = ask(info::INFO_VIDEO_CAPS, [1, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!((codec(&encode, 3)[0], codec(&encode, 4)[0], codec(&encode, 7)[0], codec(&encode, 5)[0]), (1, 1, 1, 0));

    // VCN0 harvested: instance 1's tables, without AV1.
    facts.vcn_harvest_mask = 0b01;
    let decode = ask(info::INFO_VIDEO_CAPS, [0, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!(codec(&decode, 7)[0], 0);
    assert_eq!(ask(info::INFO_VIDEO_CAPS, [2, 0, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));
    facts.vcn_harvest_mask = 0b11;
    assert_eq!(ask(info::INFO_VIDEO_CAPS, [0, 0, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));
}

#[test]
fn firmware_versions_follow_amdgpu_firmware_info() {
    let mut hw = FakeInfo::default();
    let facts = facts();
    let fw = |kind: u32, instance: u32, index: u32| {
        ask(info::INFO_FW_VERSION, [kind, instance, index, 0], &facts, &mut FakeInfo::default())
            .map(|r| (u32_at(&r, 0), u32_at(&r, 4)))
    };

    assert_eq!(fw(0x04, 0, 0), Ok((2030, 35)), "ME");
    assert_eq!(fw(0x0e, 0, 0), Ok((0x0400_0017, 0)), "VCN");
    assert_eq!(fw(0x08, 0, 0), Ok((2060, 0)));
    assert_eq!(fw(0x08, 0, 1), Ok((0, 0)), "no MEC2 firmware on GFX 11");
    assert_eq!(fw(0x08, 0, 2), Err(Error::InvalidArgument));
    assert_eq!(fw(0x0a, 0, 0), Ok((0x004E_6C00, 0)), "SMC from GetSmuVersion");
    assert_eq!(fw(0x13, 0, 3), Ok((0x1700_0040, 0)), "HDCP TA");
    assert_eq!(fw(0x13, 0, 9), Err(Error::InvalidArgument));
    assert_eq!(fw(0x0b, 0, 1), Ok((21, 0)));
    assert_eq!(fw(0x0b, 0, 2), Err(Error::InvalidArgument), "two SDMA instances");
    assert_eq!(fw(0x1a, 0, 0), Ok((0x76, 1)), "MES version and feature");
    assert_eq!(fw(0x14, 0, 0), Ok((0x0700_2200, 0)), "DMCUB");
    assert_eq!(fw(0x01, 0, 0), Ok((0, 0)), "no VCE");
    assert_eq!(fw(0x04, 1, 0), Err(Error::InvalidArgument), "one instance per block");
    assert_eq!(ask(info::INFO_FW_VERSION, [0x7f, 0, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));
}

#[test]
fn register_reads_are_limited_to_the_soc21_list() {
    let facts = facts();
    let mut hw = FakeInfo::default();
    hw.registers.insert(0x2004, 0x1234);

    let reply = ask(info::INFO_READ_MMR_REG, [0x2004, 1, 0xFFFF_FFFF, 0], &facts, &mut hw).unwrap();
    assert_eq!(u32_at(&reply, 0), 0x1234);
    // GB_ADDR_CONFIG comes from the cached value without touching the register.
    let reply = ask(info::INFO_READ_MMR_REG, [0x263E, 1, 0xFFFF_FFFF, 0], &facts, &mut hw).unwrap();
    assert_eq!(u32_at(&reply, 0), 0x0054_5442);
    assert_eq!(hw.reads, vec![0x2004]);

    assert_eq!(ask(info::INFO_READ_MMR_REG, [0x2005, 1, 0xFFFF_FFFF, 0], &facts, &mut hw), Err(Error::Fault));
    assert_eq!(ask(info::INFO_READ_MMR_REG, [0x2004, 2, 0xFFFF_FFFF, 0], &facts, &mut hw), Err(Error::Fault));
    assert_eq!(
        ask(info::INFO_READ_MMR_REG, [0x2004, 129, 0xFFFF_FFFF, 0], &facts, &mut hw),
        Err(Error::InvalidArgument)
    );
    assert_eq!(ask(info::INFO_READ_MMR_REG, [0x2004, 1, 4, 0], &facts, &mut hw), Err(Error::InvalidArgument), "SE 4");
    assert_eq!(ask(info::INFO_READ_MMR_REG, [0x2004, 1, 0x200, 0], &facts, &mut hw), Err(Error::InvalidArgument));
    assert!(ask(info::INFO_READ_MMR_REG, [0x2004, 1, 0x0101, 0], &facts, &mut hw).is_ok());
}

#[test]
fn sensors_counters_and_small_queries_match_upstream() {
    let facts = facts();
    let mut hw = FakeInfo { tsc: 0x1_2345_6789, ..FakeInfo::default() };
    let mut metrics = Metrics {
        avg_gfxclk_pre_ds: 2400,
        avg_gfxclk_post_ds: 300,
        gfx_activity: 80,
        temp_edge: 54,
        socket_power_w: 312,
        avg_voltage_gfx: 950,
        ..Metrics::default()
    };
    metrics.curr_clock[slate_xtx::ip::smu13::PPCLK_UCLK as usize] = 1249;
    hw.metrics = Some(metrics);
    let sensor =
        |hw: &mut FakeInfo, kind: u32| ask(info::INFO_SENSOR, [kind, 0, 0, 0], &facts, hw).map(|r| u32_at(&r, 0));

    assert_eq!(sensor(&mut hw, 1), Ok(2400), "busy GFX: the pre-deep-sleep average");
    assert_eq!(sensor(&mut hw, 2), Ok(1249));
    assert_eq!(sensor(&mut hw, 3), Ok(54_000));
    assert_eq!(sensor(&mut hw, 4), Ok(80));
    assert_eq!(sensor(&mut hw, 5), Ok(312));
    assert_eq!(sensor(&mut hw, 7), Ok(950));
    assert_eq!(sensor(&mut hw, 8), Ok(1800));
    assert_eq!(sensor(&mut hw, 11), Ok(1249));
    assert_eq!(sensor(&mut hw, 6), Err(Error::InvalidArgument), "no VDDNB on SMU 13.0.0");
    assert_eq!(sensor(&mut hw, 12), Err(Error::InvalidArgument), "no input power");
    let no_dpm = DeviceFacts { dpm_enabled: false, ..facts };
    assert_eq!(ask(info::INFO_SENSOR, [1, 0, 0, 0], &no_dpm, &mut hw), Err(Error::NoEntry));

    let timestamp = ask(info::INFO_TIMESTAMP, [0; 4], &facts, &mut hw).unwrap();
    assert_eq!(u64_at(&timestamp, 0), 0x1_2345_6789);
    assert_eq!(u32_at(&ask(info::INFO_ACCEL_WORKING, [0; 4], &facts, &mut hw).unwrap(), 0), 1);
    assert_eq!(u32_at(&ask(info::INFO_CRTC_FROM_ID, [77, 0, 0, 0], &facts, &mut hw).unwrap(), 0), 1);
    assert_eq!(u64_at(&ask(info::INFO_NUM_BYTES_MOVED, [0; 4], &facts, &mut hw).unwrap(), 0), 1 << 20);
    assert_eq!(u64_at(&ask(info::INFO_NUM_EVICTIONS, [0; 4], &facts, &mut hw).unwrap(), 0), 3);
    assert_eq!(ask(info::INFO_NUM_HANDLES, [3, 0, 0, 0], &facts, &mut hw), Err(Error::NoData));
    assert_eq!(ask(info::INFO_NUM_HANDLES, [7, 0, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));

    let max_ibs = ask(info::INFO_MAX_IBS, [0; 4], &facts, &mut hw).unwrap();
    let ibs: Vec<u32> = (0..10).map(|ip| u32_at(&max_ibs, ip * 4)).collect();
    assert_eq!(ibs, vec![192, 125, 49, 49, 49, 49, 49, 49, 16, 49]);

    let gfx = ask(info::INFO_UQ_FW_AREAS, [0, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!((u32_at(&gfx, 0), u32_at(&gfx, 8)), (73728, 484));
    let sdma = ask(info::INFO_UQ_FW_AREAS, [2, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!((u32_at(&sdma, 0), u32_at(&sdma, 4)), (32, 4));
    assert_eq!(ask(info::INFO_UQ_FW_AREAS, [7, 0, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));
    assert_eq!(ask(0x04, [0; 4], &facts, &mut hw), Err(Error::InvalidArgument), "no such query");
}

#[test]
fn vbios_queries_report_size_image_ranges_and_strings() {
    let mut facts = facts();
    let mut strings = VbiosStrings::default();
    strings.name[..4].copy_from_slice(b"NAVI");
    strings.part_number[..15].copy_from_slice(b"113-3E4710U-O4X");
    strings.version = 0x0002_0003;
    strings.date[..4].copy_from_slice(b"2023");
    facts.vbios = strings;
    let mut hw = FakeInfo::default();

    assert_eq!(u32_at(&ask(info::INFO_VBIOS, [1, 0, 0, 0], &facts, &mut hw).unwrap(), 0), 4096);
    let mut out = vec![0u8; MAX_REPLY_BYTES];
    let image = InfoRequest { return_size: 100_000, ..request(info::INFO_VBIOS, [2, 4000, 0, 0]) };
    assert_eq!(info::answer(&image, &facts, &mut hw, &mut out), Ok(Reply::VbiosImage { offset: 4000, length: 96 }));
    assert_eq!(ask(info::INFO_VBIOS, [2, 4096, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));

    let reply = ask(info::INFO_VBIOS, [3, 0, 0, 0], &facts, &mut hw).unwrap();
    assert_eq!(reply.len(), 200);
    assert_eq!(&reply[..4], b"NAVI");
    assert_eq!(&reply[64..79], b"113-3E4710U-O4X");
    assert_eq!(u32_at(&reply, 128), 0x0002_0003);
    assert_eq!(&reply[168..172], b"2023");
    assert_eq!(ask(info::INFO_VBIOS, [4, 0, 0, 0], &facts, &mut hw), Err(Error::InvalidArgument));
}

/// A small ATOM image with the tables INFO reads: firmware info v3.4 (revision 0x20003),
/// smu_info v4.0, vram_info v3.0 and the strings atom.c looks for.
fn atom_image(vram_info_revision: (u8, u8)) -> Vec<u8> {
    const ROM_HEADER: usize = 0x100;
    const DATA_MASTER: usize = 0x200;
    const FIRMWARE_INFO: usize = 0x300;
    const SMU_INFO: usize = 0x380;
    const VRAM_INFO: usize = 0x400;
    const STRINGS: usize = 0x600;
    let mut image = vec![0u8; 0x1000];
    let put16 = |image: &mut Vec<u8>, at: usize, value: u16| image[at..at + 2].copy_from_slice(&value.to_le_bytes());
    let put32 = |image: &mut Vec<u8>, at: usize, value: u32| image[at..at + 4].copy_from_slice(&value.to_le_bytes());

    image[0] = 0x55;
    image[1] = 0xAA;
    image[0x30..0x3A].copy_from_slice(b" 761295520");
    put16(&mut image, 0x48, ROM_HEADER as u16);
    image[0x50..0x5E].copy_from_slice(b"05/19/23 14:32");
    image[ROM_HEADER + 4..ROM_HEADER + 8].copy_from_slice(b"ATOM");
    put16(&mut image, ROM_HEADER + 0x20, DATA_MASTER as u16);
    put16(&mut image, DATA_MASTER + 4 + 2 * 4, FIRMWARE_INFO as u16);
    put16(&mut image, DATA_MASTER + 4 + 2 * 8, SMU_INFO as u16);
    put16(&mut image, DATA_MASTER + 4 + 2 * 28, VRAM_INFO as u16);

    image[FIRMWARE_INFO + 2] = 3;
    image[FIRMWARE_INFO + 3] = 4;
    put32(&mut image, FIRMWARE_INFO + 4, 0x0002_0003);
    image[SMU_INFO + 2] = 4;
    image[SMU_INFO + 3] = 0;
    put32(&mut image, SMU_INFO + 16, 10_000);

    image[VRAM_INFO + 2] = vram_info_revision.0;
    image[VRAM_INFO + 3] = vram_info_revision.1;
    if vram_info_revision == (3, 0) {
        image[VRAM_INFO + 24] = 0x70;
        image[VRAM_INFO + 25] = 24;
    } else {
        // Two atom_vram_module_v9 of 0x40 bytes; module 1 is HBM2 with 8 x 2^7 bits.
        image[VRAM_INFO + 20] = 2;
        for (module, (kind, channels, width)) in [(0x70u8, 12u8, 5u8), (0x60, 8, 7)].iter().enumerate() {
            let base = VRAM_INFO + 24 + module * 0x40;
            put16(&mut image, base + 20, 0x40);
            image[base + 23] = *kind;
            image[base + 24] = *channels;
            image[base + 25] = *width;
        }
    }

    image[0x2F] = 2;
    put16(&mut image, 0x6E, STRINGS as u16);
    let strings = b"113-3E4710U-O4X\0NAVI31 XTX\0\r\nSapphire RX 7900 XTX   \0";
    image[STRINGS..STRINGS + strings.len()].copy_from_slice(strings);
    let version = b"ATOMBIOSBK-AMD VER022.001.002.008.000001";
    image[0x80..0x80 + version.len()].copy_from_slice(version);
    image
}

#[test]
fn vbios_facts_give_the_vram_type_reference_clock_and_strings() {
    let image = atom_image((3, 0));
    let bios = AtomBios::parse(&image).unwrap();

    assert_eq!(vbios::vram_info(&bios, 0), Some((vbios::AMDGPU_VRAM_TYPE_GDDR6, 384)));
    assert_eq!(vbios::core_refclk_10khz(&bios), 10_000);

    let strings = vbios::vbios_strings(&bios);
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).trim_end_matches('\0').to_string();
    assert_eq!(text(&strings.name), "Sapphire RX 7900 XTX", "trailing spaces cut");
    assert_eq!(text(&strings.part_number), "113-3E4710U-O4X");
    assert_eq!(text(&strings.date), "2023/05/19 14:32");
    assert_eq!(&strings.version_string[..14], b"022.001.002.00");
    assert_eq!(strings.version, 0x0002_0003);

    // v2.6 walks the modules to the one BIOS scratch 4 names; an unknown id means 0.
    let image = atom_image((2, 6));
    let bios = AtomBios::parse(&image).unwrap();
    assert_eq!(vbios::vram_info(&bios, 0), Some((vbios::AMDGPU_VRAM_TYPE_GDDR6, 12 * 32)));
    assert_eq!(vbios::vram_info(&bios, 1), Some((vbios::AMDGPU_VRAM_TYPE_HBM, 8 * 128)));
    assert_eq!(vbios::vram_info(&bios, 9), Some((vbios::AMDGPU_VRAM_TYPE_GDDR6, 12 * 32)));
    let image = atom_image((3, 1));
    assert_eq!(vbios::vram_info(&AtomBios::parse(&image).unwrap(), 0), None);

    // No string list: the name is --N/A--.
    let mut image = atom_image((3, 0));
    image[0x2F] = 0;
    let strings = vbios::vbios_strings(&AtomBios::parse(&image).unwrap());
    assert_eq!(&strings.name[..8], b"--N/A--\0");
}

#[test]
fn discovery_reports_the_gc_caches_and_the_mall_size() {
    let rows = discovery_image::fixture("navi31_sapphire_pulse");
    let mut image = discovery_image::build(&rows, 3, &[]);
    let mut map = IpMap::new();
    discovery::parse(&image, &mut map).unwrap();

    // The builder's gc_info v1.0 carries the GS limits only.
    let caches = discovery::parse_gc_caches(&image).unwrap();
    assert_eq!(
        (caches.max_gs_threads, caches.gs_vgt_table_depth, caches.gs_prim_buffer_depth, caches.double_offchip_lds_buf),
        (32, 32, 1792, 1)
    );
    assert_eq!(caches.gl2c_per_gpu, 0);
    assert_eq!(discovery::parse_mall_size(&image, &map), Ok(0), "no MALL table");

    // gc_info v1.2 with the cache fields, and mall_info v1 with 16 MiB per UMC where
    // UMC 0 has its second half present and UMC 1 runs half.
    let gc = image.len();
    image.resize(gc + 12 + 30 * 4, 0);
    image[gc..gc + 4].copy_from_slice(&1u32.to_le_bytes());
    image[gc + 4..gc + 6].copy_from_slice(&1u16.to_le_bytes());
    image[gc + 6..gc + 8].copy_from_slice(&2u16.to_le_bytes());
    for (index, value) in [(6usize, 32u32), (23, 32), (24, 2), (25, 32), (26, 16), (27, 1), (28, 256), (29, 6144)] {
        image[gc + 12 + index * 4..gc + 16 + index * 4].copy_from_slice(&value.to_le_bytes());
    }
    image[20..22].copy_from_slice(&(gc as u16).to_le_bytes());
    let mall = image.len();
    image.resize(mall + 12 + 9 * 4, 0);
    image[mall + 4..mall + 6].copy_from_slice(&1u16.to_le_bytes());
    image[mall + 12..mall + 16].copy_from_slice(&(16u32 << 20).to_le_bytes());
    image[mall + 16..mall + 20].copy_from_slice(&0b01u32.to_le_bytes());
    image[mall + 20..mall + 24].copy_from_slice(&0b10u32.to_le_bytes());
    image[44..46].copy_from_slice(&(mall as u16).to_le_bytes());

    let caches = discovery::parse_gc_caches(&image).unwrap();
    assert_eq!(
        (caches.tcp_l1_size, caches.num_sqc_per_wgp, caches.gl1c_size_per_instance, caches.gl2c_per_gpu),
        (32, 2, 256, 6144)
    );
    let umcs = map.entries().iter().filter(|entry| entry.hw_id == discovery::UMC_HWID).count() as u64;
    assert_eq!(umcs, 6);
    assert_eq!(discovery::parse_mall_size(&image, &map), Ok((32 + 8 + 4 * 16) << 20));

    // mall_info v2 is per UMC; an unknown version is refused.
    image[mall + 4] = 2;
    assert_eq!(discovery::parse_mall_size(&image, &map), Ok(6 * (16 << 20)));
    image[mall + 4] = 3;
    assert_eq!(discovery::parse_mall_size(&image, &map), Err(discovery::DiscoveryError::UnsupportedMallVersion));
}

/// An IB and a VM of mapped buffers for the VCN instance check.
struct FakeVm {
    ib: Vec<u32>,
    memory: HashMap<u64, u32>,
    mapping_end: u64,
}

impl CsReader for FakeVm {
    fn ib_value(&mut self, index: u32) -> Result<u32, Error> {
        Ok(self.ib.get(index as usize).copied().unwrap_or(0))
    }

    fn mapped_bytes_from(&mut self, va: u64) -> Result<u64, Error> {
        if va < self.mapping_end && va >= 0x10_0000 {
            Ok(self.mapping_end - va)
        } else {
            Err(Error::InvalidArgument)
        }
    }

    fn read_u32(&mut self, va: u64) -> Result<u32, Error> {
        Ok(self.memory.get(&va).copied().unwrap_or(0))
    }
}

const MSG: u64 = 0x10_0000;

/// A unified decode IB pointing at a message: the checksum and engine info parameters,
/// the decode buffer tag, then its valid flags and message address (engine info + 6..8).
fn decode_ib(message: u64, valid: u32) -> Vec<u32> {
    vec![0x10, 0x3000_0002, 0, 39, 0x10, 0x3000_0001, 0x3, 156, 140, 1, valid, (message >> 32) as u32, message as u32]
}

fn create_message(vm: &mut FakeVm, codec: u32) {
    let words = [0x28, 0x38, 1, 0, 1, 0, 1, 0x28, 0x10, 0, codec];
    for (index, word) in words.iter().enumerate() {
        vm.memory.insert(MSG + index as u64 * 4, *word);
    }
}

#[test]
fn only_instance_zero_takes_av1_and_the_codecs_beyond_h264_hevc_and_vp9() {
    for (codec, first) in [(0x7, false), (0x10, false), (0x11, false), (0x13, true), (0x3, true)] {
        let mut vm = FakeVm { ib: decode_ib(MSG, 1), memory: HashMap::new(), mapping_end: MSG + 0x1000 };
        create_message(&mut vm, codec);
        assert_eq!(vcn4::patch_cs_in_place(&mut vm), Ok(first), "codec {codec:#x}");
    }

    // No message buffer flag, a destroy message, or no engine info: any instance.
    let mut vm = FakeVm { ib: decode_ib(MSG, 0), memory: HashMap::new(), mapping_end: MSG + 0x1000 };
    create_message(&mut vm, 0x13);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Ok(false));
    vm.ib = decode_ib(MSG, 1);
    vm.memory.insert(MSG + 12, 2);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Ok(false));
    vm.ib = vec![0x10, 0x3000_0002, 0, 0];
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Ok(false));

    // AV1 encode sessions go to instance 0 too; HEVC encode does not.
    let encode = |standard| vec![0x10, 0x3000_0001, 0x2, 0, 0x18, 0x1, 1, 0, 0, 0, 0x10, 0x3, standard, 0];
    let mut vm = FakeVm { ib: encode(2), memory: HashMap::new(), mapping_end: 0 };
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Ok(true));
    vm.ib = encode(1);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Ok(false));
}

#[test]
fn malformed_decode_messages_are_refused() {
    let base = || {
        let mut vm = FakeVm { ib: decode_ib(MSG, 1), memory: HashMap::new(), mapping_end: MSG + 0x1000 };
        create_message(&mut vm, 0x13);
        vm
    };

    let mut vm = base();
    vm.ib = decode_ib(MSG + 4, 1);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Err(Error::InvalidArgument), "not 8-byte aligned");
    let mut vm = base();
    vm.ib = decode_ib(0x5000, 1);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Err(Error::InvalidArgument), "unmapped");
    let mut vm = base();
    vm.mapping_end = MSG + 8;
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Err(Error::InvalidArgument), "under four dwords");
    let mut vm = base();
    vm.memory.insert(MSG + 4, 0x2000);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Err(Error::InvalidArgument), "header beyond the buffer");
    let mut vm = base();
    vm.memory.insert(MSG + 8, 3);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Err(Error::InvalidArgument), "buffer count beyond the length");
    let mut vm = base();
    vm.memory.insert(MSG + 32, 0xFF0);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Err(Error::InvalidArgument), "create beyond the mapping");
    let mut vm = base();
    vm.memory.insert(MSG + 32, u32::MAX);
    assert_eq!(vcn4::patch_cs_in_place(&mut vm), Err(Error::InvalidArgument), "offset overflow");
}

#[test]
fn jpeg_ibs_may_only_write_jpeg_registers() {
    let write = |reg| packetj(reg, 0, PACKETJ_CONDITION_CHECK0, PACKETJ_TYPE0);
    let nop = 0x6000_0000;

    assert_eq!(jpeg4::dec_parse_cs(&[write(0x4000), 1, write(0x41c2), 2, nop, 0]), Ok(()));
    assert_eq!(jpeg4::dec_parse_cs(&[packetj(0x4100, 0, PACKETJ_CONDITION_CHECK3, 3), 0]), Ok(()));
    assert_eq!(jpeg4::dec_parse_cs(&[]), Ok(()));
    for bad in [
        write(0x3fff),
        write(0x41c3),
        write(0x4120),
        write(0x412A),
        packetj(0x4000, 1, PACKETJ_CONDITION_CHECK0, PACKETJ_TYPE0),
        packetj(0x4000, 0, PACKETJ_CONDITION_CHECK3, PACKETJ_TYPE0),
        packetj(0x4000, 0, PACKETJ_CONDITION_CHECK0, 3),
        nop | 1,
        packetj(0x4000, 0, 0, 7),
        packetj(0, 0, 0, 2),
    ] {
        assert_eq!(jpeg4::dec_parse_cs(&[nop, 0, bad, 0]), Err(Error::InvalidArgument), "{bad:#x}");
    }
}

#[test]
fn video_contexts_get_the_unified_rings_or_jpeg_and_never_a_decode_ring() {
    let vcn = ((1 << slate_xtx::submit::state::NUM_VCN_RINGS) - 1) << RING_VCN0;
    assert_eq!(ctx::entity_rings(HW_IP_VCN_ENC, ctx::PRIORITY_NORMAL), Ok(vcn));
    assert_eq!(ctx::entity_rings(HW_IP_VCN_ENC, ctx::PRIORITY_LOW), Ok(vcn));
    assert_eq!(ctx::entity_rings(HW_IP_VCN_JPEG, ctx::PRIORITY_HIGH), Ok(1 << RING_JPEG));
    // The unified rings are all PRIO_0: a high context finds no scheduler.
    assert_eq!(ctx::entity_rings(HW_IP_VCN_ENC, ctx::PRIORITY_HIGH), Err(Error::InvalidArgument));
    for ip in [3, 4, 5, HW_IP_VCN_DEC, 9] {
        assert_eq!(ctx::entity_rings(ip, ctx::PRIORITY_NORMAL), Err(Error::InvalidArgument), "ip {ip}");
    }
    assert_eq!(ctx::NUM_ENTITIES[HW_IP_VCN_ENC as usize], 1);
    assert_eq!(VIDEO_RINGS, 0b111 << RING_VCN0);
    assert_eq!(slate_xtx::submit::cs::max_ibs(HW_IP_VCN_JPEG), 16);
    assert_eq!(slate_xtx::submit::cs::max_ibs(HW_IP_VCN_ENC), 49);
}

/// VRAM as a byte vector, for the firmware log reader.
struct LogMemory(Vec<u8>);

impl slate_xtx::submit::GpuMemory for LogMemory {
    fn reserve_vram(&mut self, _size: u64, _align: u64) -> Result<u64, Error> {
        Ok(0)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        self.0[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<(), Error> {
        bytes.copy_from_slice(&self.0[offset as usize..offset as usize + bytes.len()]);
        Ok(())
    }

    fn fill_vram64(&mut self, _offset: u64, _value: u64, _count: u64) -> Result<(), Error> {
        Ok(())
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        offset
    }

    fn write_doorbell32(&mut self, _index: u32, _value: u32) -> Result<(), Error> {
        Ok(())
    }

    fn write_doorbell64(&mut self, _index: u32, _value: u64) -> Result<(), Error> {
        Ok(())
    }
}

#[test]
fn the_firmware_log_reader_follows_amdgpu_debugfs_vcn_fwlog_read_around_the_wrap() {
    use slate_xtx::ip::vcn4::{read_fw_log, VcnBuffers, VcnInstance, FW_LOG_SIZE, FW_SHARED_SIZE};

    let log_bytes = FW_LOG_SIZE;
    let buffers = VcnBuffers { log_bytes, ..VcnBuffers::default() };
    let instance = VcnInstance { present: true, buffers: Some(buffers), ..VcnInstance::default() };
    let log = FW_SHARED_SIZE as usize;
    let mut memory = LogMemory(vec![0; log + log_bytes as usize]);
    let header = |memory: &mut LogMemory, rptr: u32, wptr: u32| {
        for (offset, value) in [(0, rptr), (4, wptr), (8, log_bytes), (12, 20)] {
            memory.0[log + offset..log + offset + 4].copy_from_slice(&value.to_le_bytes());
        }
    };

    // Four bytes before the end, then six after the header: one read returns both.
    header(&mut memory, log_bytes - 4, 26);
    memory.0[log + log_bytes as usize - 4..log + log_bytes as usize].copy_from_slice(b"abcd");
    memory.0[log + 20..log + 26].copy_from_slice(b"efghij");
    let mut out = [0u8; 64];
    assert_eq!(read_fw_log(&mut memory, &instance, &mut out), Ok(10));
    assert_eq!(&out[..10], b"abcdefghij");
    assert_eq!(u32_at(&memory.0, log), 26);

    // A short read past the wrap takes the tail first; a smaller one stops before it.
    header(&mut memory, log_bytes - 4, 26);
    assert_eq!(read_fw_log(&mut memory, &instance, &mut out[..6]), Ok(6));
    assert_eq!(&out[..6], b"abcdef");
    assert_eq!(u32_at(&memory.0, log), 22);
    header(&mut memory, log_bytes - 4, 26);
    assert_eq!(read_fw_log(&mut memory, &instance, &mut out[..3]), Ok(3));
    assert_eq!(&out[..3], b"abc");

    // Out-of-range pointers and a log that is off are EFAULT, an empty log reads nothing.
    header(&mut memory, log_bytes + 1, 26);
    assert_eq!(read_fw_log(&mut memory, &instance, &mut out), Err(Error::Fault));
    header(&mut memory, 30, 30);
    assert_eq!(read_fw_log(&mut memory, &instance, &mut out), Ok(0));
    let off = VcnInstance { buffers: Some(VcnBuffers::default()), ..instance };
    assert_eq!(read_fw_log(&mut memory, &off, &mut out), Err(Error::Fault));
}
