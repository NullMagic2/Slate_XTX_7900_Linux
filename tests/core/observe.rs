//! Module: tests::core::observe
//! Purpose: M14 without a device: amdgpu_firmware_info, amdgpu_fence_info and ring dump
//! layouts, the reset masks against the firmware gates, the RAS SKU check, threshold and
//! sysfs text, the VBIOS ECC bits and the UMC 8.10 error reader on a fake SMN space.
//! Created: 2026-12-09
//! Architecture: calls slate_xtx::observe, slate_xtx::ras, ip::umc810 and vbios directly
//! with in-memory doubles. Selected with test.sh core:unit observe.

#[path = "support/atom_image.rs"]
mod atom_image;
#[path = "support/discovery_image.rs"]
mod discovery_image;

use std::collections::HashMap;

use slate_xtx::device::discovery::{self, IpMap, IpVersion};
use slate_xtx::error::{Error, Result};
use slate_xtx::firmware::catalog::FirmwareVersions;
use slate_xtx::firmware::gates::GateInputs;
use slate_xtx::ip::umc810::{self, ErrorCounts, UmcConfig};
use slate_xtx::ip::Hardware;
use slate_xtx::observe::reset_mask::{self, Engine, MaskInputs};
use slate_xtx::observe::{firmware_info, rings};
use slate_xtx::owners::objects::{CallbackFn, Fence, ObjectBridge};
use slate_xtx::owners::{OwnerKind, ReleaseFn};
use slate_xtx::ras::{self, PageStatus, RasInputs, RasParams, RasState, ThresholdMode};
use slate_xtx::regs::nbio_4_3_0::{BIF_BX_PF0_RSMU_DATA, BIF_BX_PF0_RSMU_INDEX};
use slate_xtx::regs::resolve;
use slate_xtx::regs::umc_8_10_0::{UMCCH0_0_GeccErrCnt, MCA_UMC_UMC0_MCUMC_ADDRT0, MCA_UMC_UMC0_MCUMC_STATUST0};
use slate_xtx::submit::ring::RingPlace;
use slate_xtx::submit::state::{SubmitState, RING_GFX0, RING_SDMA0};
use slate_xtx::submit::wb::Writeback;
use slate_xtx::submit::GpuMemory;
use slate_xtx::uapi::info::DeviceFacts;
use slate_xtx::vbios::atom::AtomBios;
use slate_xtx::vbios::{self, EccCaps};

const TABLE_VERSION: u16 = 4;
const VRAM_BYTES: usize = 4 << 20;

fn reference_map() -> IpMap {
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), TABLE_VERSION, &[]);
    let mut map = IpMap::new();
    discovery::parse(&image, &mut map).unwrap();
    map
}

/// Registers, an SMN space behind the RSMU pair, and a small VRAM.
struct FakeHw {
    map: IpMap,
    regs: HashMap<u32, u32>,
    smn: HashMap<u32, u32>,
    smn_writes: Vec<(u32, u32)>,
    vram: Vec<u8>,
    next_vram: u64,
}

impl FakeHw {
    fn new() -> FakeHw {
        FakeHw {
            map: reference_map(),
            regs: HashMap::new(),
            smn: HashMap::new(),
            smn_writes: Vec::new(),
            vram: vec![0; VRAM_BYTES],
            next_vram: 0,
        }
    }

    fn rsmu(&self) -> (u32, u32) {
        (resolve(&self.map, BIF_BX_PF0_RSMU_INDEX, 0).unwrap(), resolve(&self.map, BIF_BX_PF0_RSMU_DATA, 0).unwrap())
    }

    fn set_smn64(&mut self, address: u32, value: u64) {
        self.smn.insert(address, value as u32);
        self.smn.insert(address + 4, (value >> 32) as u32);
    }

    fn smn64(&self, address: u32) -> u64 {
        let low = *self.smn.get(&address).unwrap_or(&0) as u64;
        let high = *self.smn.get(&(address + 4)).unwrap_or(&0) as u64;
        high << 32 | low
    }
}

impl Hardware for FakeHw {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        let (index, data) = self.rsmu();
        if dword == data {
            let address = *self.regs.get(&index).unwrap_or(&0);
            return Ok(*self.smn.get(&address).unwrap_or(&0));
        }
        Ok(*self.regs.get(&dword).unwrap_or(&0))
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        let (index, data) = self.rsmu();
        if dword == data {
            let address = *self.regs.get(&index).unwrap_or(&0);
            self.smn.insert(address, value);
            self.smn_writes.push((address, value));
            return Ok(());
        }
        self.regs.insert(dword, value);
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.fill_vram64(offset, value, count)
    }
}

impl GpuMemory for FakeHw {
    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64> {
        let at = self.next_vram.next_multiple_of(align.max(1));
        if at + size > VRAM_BYTES as u64 {
            return Err(Error::OutOfMemory);
        }
        self.next_vram = at + size;
        Ok(at)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.vram[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        bytes.copy_from_slice(&self.vram[offset as usize..offset as usize + bytes.len()]);
        Ok(())
    }

    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        for index in 0..count {
            self.write_vram(offset + index * 8, &value.to_le_bytes())?;
        }
        Ok(())
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        0x80_0000_0000 + offset
    }

    fn write_doorbell32(&mut self, _index: u32, _value: u32) -> Result<()> {
        Ok(())
    }

    fn write_doorbell64(&mut self, _index: u32, _value: u64) -> Result<()> {
        Ok(())
    }
}

fn text(write: impl FnOnce(&mut String) -> std::fmt::Result) -> String {
    let mut out = String::new();
    write(&mut out).unwrap();
    out
}

// ---- amdgpu_firmware_info

fn firmware_facts() -> DeviceFacts {
    let mut facts = DeviceFacts::default();
    facts.firmware.files = FirmwareVersions {
        me: 2390,
        me_feature: 41,
        pfp: 2530,
        pfp_feature: 41,
        mec: 2550,
        mec_feature: 41,
        sdma: 24,
        sdma_feature: 60,
        imu: 0x0B33_1000,
        vcn: 0x0811_1013,
        ..FirmwareVersions::default()
    };
    facts.firmware.smu_version = 0x004E_7E00;
    facts.firmware.sdma_instances = 2;
    facts.vbios.part_number[..14].copy_from_slice(b"113-D7020100-0");
    facts
}

#[test]
fn firmware_info_follows_the_upstream_layout() {
    let report = text(|out| firmware_info::write(out, &firmware_facts()));
    let lines: Vec<&str> = report.lines().collect();

    assert_eq!(lines[0], "VCE feature version: 0, firmware version: 0x00000000");
    assert_eq!(lines[2], "MC feature version: 0, firmware version: 0x00000000");
    assert!(lines.contains(&"ME feature version: 41, firmware version: 0x00000956"));
    assert!(lines.contains(&"MEC feature version: 41, firmware version: 0x000009f6"));
    assert!(!report.contains("MEC2"), "GC 11 has no MEC2 firmware");
    assert_eq!(lines.iter().filter(|line| line.starts_with("TA ")).count(), 6);
    assert!(lines.contains(&"TA RAS feature version: 0x00000000, firmware version: 0x00000000"));
    assert!(lines.contains(&"SMC feature version: 0, program: 0, firmware version: 0x004e7e00 (78.126.0)"));
    assert!(lines.contains(&"SDMA0 feature version: 60, firmware version: 0x00000018"));
    assert!(lines.contains(&"SDMA1 feature version: 60, firmware version: 0x00000018"));
    assert!(!report.contains("CAP feature"), "Navi 31 has no CAP firmware");
    assert_eq!(*lines.last().unwrap(), "VBIOS version: 113-D7020100-0");

    // The order upstream prints: IMU, SOS and ASD before the TAs; MES_KIQ, MES, VPE last.
    let position = |prefix: &str| lines.iter().position(|line| line.starts_with(prefix)).unwrap();
    assert!(position("RLCV") < position("MEC") && position("MEC") < position("IMU"));
    assert!(position("ASD") < position("TA XGMI") && position("TA SECUREDISPLAY") < position("SMC"));
    assert!(
        position("SDMA1") < position("VCN")
            && position("MES_KIQ") < position("MES ")
            && position("MES ") < position("VPE")
    );
}

// ---- reset masks

fn mask_inputs(me: u32, mec: u32, recovery_enabled: bool) -> MaskInputs {
    let files = FirmwareVersions { me, mec, ..FirmwareVersions::default() };
    MaskInputs { gates: GateInputs { files, mes_sched_version: None }, recovery_enabled }
}

fn mask_text(engine: Engine, inputs: &MaskInputs) -> String {
    text(|out| reset_mask::write_mask(out, reset_mask::supported_reset(engine, inputs)))
}

#[test]
fn reset_masks_follow_the_per_queue_gate() {
    let open = mask_inputs(2280, 2410, true);
    assert_eq!(mask_text(Engine::Gfx, &open), "queue full \n");
    assert_eq!(mask_text(Engine::Compute, &open), "queue full \n");

    // Old CP firmware closes the gate: only the full reset is left on GFX and compute.
    let old = mask_inputs(2279, 2410, true);
    assert_eq!(mask_text(Engine::Gfx, &old), "full \n");
    assert_eq!(mask_text(Engine::Compute, &mask_inputs(2280, 2409, true)), "full \n");

    // SDMA 6, VCN 4 and JPEG 4 reset queues on bare metal whatever the CP firmware.
    for engine in [Engine::Sdma, Engine::Vcn, Engine::Jpeg] {
        assert_eq!(mask_text(engine, &old), "queue full \n");
    }

    assert_eq!(text(|out| reset_mask::write_mask(out, 0)), "unsupported\n");
    assert_eq!(text(|out| reset_mask::write_mask(out, reset_mask::RESET_TYPE_SOFT_RECOVERY)), "soft_recovery \n");
    assert_eq!(mask_text(Engine::Gfx, &mask_inputs(0, 0, false)), "unsupported\n");
    assert_eq!(Engine::from_index(4), Some(Engine::Jpeg));
    assert_eq!(Engine::from_index(5), None);
    assert_eq!(Engine::Compute.file_name(), "compute_reset_mask");
}

// ---- rings and fences

fn rings_on(hw: &mut FakeHw) -> Box<SubmitState> {
    let mut s = Box::new(SubmitState::EMPTY);
    s.wb = Writeback::init(hw).unwrap();
    let place = RingPlace { me: 0, pipe: 0, queue: 0, instance: 0, doorbell_index: None };
    s.gfx[0].init(hw, &mut s.wb, "gfx_0.0.0", place, 2).unwrap();
    s.sdma[0].init(hw, &mut s.wb, "sdma0", place, 2).unwrap();
    s
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[test]
fn ring_dump_has_the_upstream_header_and_contents() {
    let mut hw = FakeHw::new();
    let mut s = rings_on(&mut hw);
    let ring = &mut s.gfx[0];
    ring.wptr = 0x0001_0004;
    let (rptr_vram, wptr_vram, ring_vram) = (ring.rptr_vram, ring.wptr_vram, ring.vram_offset);
    hw.write_vram(rptr_vram, &2u32.to_le_bytes()).unwrap();
    hw.write_vram(wptr_vram, &4u64.to_le_bytes()).unwrap();
    hw.write_vram(ring_vram, &[0x11, 0, 0, 0, 0x22, 0, 0, 0]).unwrap();

    let file = rings::ring_file(&s, RING_GFX0).unwrap();
    assert_eq!(file.name, "gfx_0.0.0");
    assert_eq!(file.size, s.gfx[0].ring_size as u64 + rings::RING_HEADER_BYTES);
    assert!(rings::ring_file(&s, RING_SDMA0 + 1).is_none(), "an uninitialized ring has no file");

    let mut out = [0u8; 20];
    assert_eq!(rings::read_ring(&mut hw, &s, RING_GFX0, true, 0, &mut out), Ok(20));
    let mask = s.gfx[0].buf_mask;
    assert_eq!(u32_at(&out, 0), 2 & mask);
    assert_eq!(u32_at(&out, 4), 4 & mask);
    assert_eq!(u32_at(&out, 8), 0x0001_0004 & mask);
    assert_eq!((u32_at(&out, 12), u32_at(&out, 16)), (0x11, 0x22));

    // A read starting inside the header, one past the header, and past the end.
    let mut tail = [0u8; 8];
    assert_eq!(rings::read_ring(&mut hw, &s, RING_GFX0, true, 8, &mut tail), Ok(8));
    assert_eq!((u32_at(&tail, 0), u32_at(&tail, 4)), (0x0001_0004 & mask, 0x11));
    assert_eq!(rings::read_ring(&mut hw, &s, RING_GFX0, true, 16, &mut tail), Ok(8));
    assert_eq!(u32_at(&tail, 0), 0x22);
    assert_eq!(rings::read_ring(&mut hw, &s, RING_GFX0, true, file.size, &mut tail), Ok(0));
    assert_eq!(rings::read_ring(&mut hw, &s, RING_GFX0, true, 2, &mut tail), Err(Error::InvalidArgument));
    assert_eq!(rings::read_ring(&mut hw, &s, RING_GFX0, true, 0, &mut out[..6]), Err(Error::InvalidArgument));

    // A lost device or a gated ring is reported from the driver's pointer alone.
    assert_eq!(rings::read_ring(&mut hw, &s, RING_GFX0, false, 0, &mut out), Ok(20));
    assert_eq!(u32_at(&out, 0), 0x0001_0004 & mask);
    assert!(!rings::ring_is_live(&s, RING_GFX0, true));
}

#[test]
fn fence_info_lists_every_initialized_ring() {
    let mut hw = FakeHw::new();
    let mut s = rings_on(&mut hw);
    let seq = s.gfx[0].fence.next_seq();
    let fence = s.gfx[0].fence.vram_offset();
    hw.write_vram(fence, &seq.to_le_bytes()).unwrap();
    hw.write_vram(fence + 16, &7u32.to_le_bytes()).unwrap();

    let report = text(|out| rings::write_fence_info(out, &s, &mut hw, false));
    let expected_gfx = format!(
        "--- ring 0 (gfx_0.0.0) ---\nLast signaled fence          0x{seq:08x}\nLast emitted                 0x{seq:08x}\n\
         Last signaled trailing fence 0x00000000\nLast emitted                 0x00000000\n\
         Last preempted               0x00000000\nLast reset                   0x00000007\n\
         Last both                    0x00000000\n"
    );
    assert!(report.starts_with(&expected_gfx), "{report}");
    assert!(report.contains(&format!("--- ring {RING_SDMA0} (sdma0) ---")));
    assert!(!report.contains("comp_"), "uninitialized rings are skipped");
    let sdma = &report[report.find("(sdma0)").unwrap()..];
    assert!(sdma.contains("trailing fence") && !sdma.contains("preempted"), "SDMA has trailing lines only");

    // A lost device: the driver's processed sequence, no reads.
    let lost = text(|out| rings::write_fence_info(out, &s, &mut hw, true));
    assert!(lost.contains("Last signaled fence          0x00000000"));
    assert!(lost.contains("Last reset                   0x00000000"));
}

// ---- RAS

fn version(major: u8, minor: u8, revision: u8) -> Option<IpVersion> {
    Some(IpVersion { major, minor, revision })
}

fn ras_inputs(ecc: EccCaps) -> RasInputs {
    let map = reference_map();
    RasInputs {
        mp0: version(13, 0, 0),
        vcn: version(4, 0, 0),
        ecc,
        vram_bytes: 24 << 30,
        umc: UmcConfig::from_map(&map),
        mp1: version(13, 0, 0),
        pmfw_version: 0x004E_7E00,
        df: version(4, 2, 0),
        df_poison_mode: None,
    }
}

const MEM_ECC: EccCaps = EccCaps { mem_ecc: true, sram_ecc: false, default_ecc_enabled: true };

#[test]
fn ras_is_off_on_consumer_skus_and_on_with_ecc() {
    let mut state = Box::new(RasState::OFF);
    state.configure(&RasParams::DEFAULT, &ras_inputs(EccCaps::NONE));
    assert!(!state.is_enabled(), "no ECC in the VBIOS: no RAS context, no files");
    assert_eq!(state.info_features(), None);

    state.configure(&RasParams::DEFAULT, &ras_inputs(MEM_ECC));
    assert_eq!(state.hw_enabled, 1 << ras::BLOCK_UMC | 1 << ras::BLOCK_DF);
    assert_eq!(state.features, 1 << ras::BLOCK_UMC);
    assert_eq!(state.info_features(), Some((state.enabled as u64) << 32 | 1));

    let sram = ras::supported_blocks(&RasInputs { ecc: EccCaps { sram_ecc: true, ..MEM_ECC }, ..ras_inputs(MEM_ECC) });
    assert_eq!(sram & ras::BLOCK_MASK, sram);
    assert_ne!(sram & 1 << ras::BLOCK_VCN, 0, "VCN 4.0.0 keeps VCN and JPEG RAS");
    assert_eq!(sram & 1 << ras::BLOCK_XGMI_WAFL, 0, "no XGMI on one card");
    let other_vcn =
        RasInputs { vcn: version(3, 0, 0), ecc: EccCaps { sram_ecc: true, ..MEM_ECC }, ..ras_inputs(MEM_ECC) };
    assert_eq!(ras::supported_blocks(&other_vcn) & (1 << ras::BLOCK_VCN | 1 << ras::BLOCK_JPEG), 0);

    let other_asic = RasInputs { mp0: version(11, 0, 0), ..ras_inputs(MEM_ECC) };
    assert_eq!(ras::supported_blocks(&other_asic), 0);

    state.configure(&RasParams { enable: 0, ..RasParams::DEFAULT }, &ras_inputs(MEM_ECC));
    assert!(!state.is_enabled(), "ras_enable=0 turns it off");
    state.configure(&RasParams { mask: 1 << ras::BLOCK_DF, ..RasParams::DEFAULT }, &ras_inputs(MEM_ECC));
    assert_eq!((state.enabled, state.features), (1 << ras::BLOCK_DF, 0), "the mask can leave UMC out");
}

#[test]
fn bad_page_threshold_follows_the_parameter() {
    assert_eq!(ras::threshold(-1, 24 << 30), (0, ThresholdMode::Warn));
    assert_eq!(ras::threshold(-2, 24 << 30), (245, ThresholdMode::Warn));
    assert_eq!(ras::threshold(0, 24 << 30), (0, ThresholdMode::NoRetirement));
    assert_eq!(ras::threshold(10, 24 << 30), (10, ThresholdMode::Halt));
    assert_eq!(ras::threshold(1_000_000, 24 << 30), (10911, ThresholdMode::Halt));
}

#[test]
fn vbios_ecc_bits_come_from_umc_info_and_firmware_info() {
    const UMC_INFO: usize = 0xE00;
    let mut image = atom_image::Image::new(0);
    assert_eq!(vbios::ecc_caps(&AtomBios::parse(&image.bytes).unwrap()), EccCaps::NONE);

    let data_master_umc = atom_image::DATA_MASTER + 4 + 2 * vbios::DATA_TABLE_UMC_INFO;
    image.bytes[data_master_umc..data_master_umc + 2].copy_from_slice(&(UMC_INFO as u16).to_le_bytes());
    image.bytes[UMC_INFO..UMC_INFO + 2].copy_from_slice(&84u16.to_le_bytes());
    image.bytes[UMC_INFO + 2] = 4;
    image.bytes[UMC_INFO + 3] = 0;
    image.bytes[UMC_INFO + 52..UMC_INFO + 56].copy_from_slice(&vbios::UMC_CONFIG1_ENABLE_ECC_CAPABLE.to_le_bytes());
    let caps = vbios::ecc_caps(&AtomBios::parse(&image.bytes).unwrap());
    assert_eq!(caps, EccCaps { mem_ecc: true, sram_ecc: false, default_ecc_enabled: false });

    // v3.1 reads only the default-enable bit of umc_config; SRAM ECC is a firmware cap.
    image.bytes[UMC_INFO + 2] = 3;
    image.bytes[UMC_INFO + 3] = 1;
    image.bytes[UMC_INFO + 27] = vbios::UMC_CONFIG_DEFAULT_MEM_ECC_ENABLE as u8;
    let capability = atom_image::FIRMWARE_INFO + 16;
    image.bytes[capability..capability + 4].copy_from_slice(&vbios::ATOM_FIRMWARE_CAP_SRAM_ECC.to_le_bytes());
    let caps = vbios::ecc_caps(&AtomBios::parse(&image.bytes).unwrap());
    assert_eq!(caps, EccCaps { mem_ecc: true, sram_ecc: true, default_ecc_enabled: false });
}

#[test]
fn umc_layout_and_swizzle_match_umc_v8_10() {
    let config = UmcConfig::from_map(&reference_map()).unwrap();
    assert_eq!(config, UmcConfig { node_inst_num: 6, active_mask: 0x3f, m_half_use: 0 });
    assert_eq!(config.total_channels(), 24);
    assert_eq!(config.channel_index(0, 0, 0), 16);
    assert_eq!(config.channel_index(5, 1, 1), 6);
    let four = UmcConfig { node_inst_num: 4, active_mask: 0xf, m_half_use: 0 };
    assert_eq!(four.channel_index(0, 0, 0), 1, "four nodes use the ext0 table");

    // Values of the SWIZZLE_MODE_* macros computed outside the driver.
    assert_eq!(umc810::swizzle_na_to_pa(24, 16, 0x1234_5678), Some(0x1_b4e8_4878));
    assert_eq!(umc810::swizzle_na_to_pa(24, 23, 0), Some(0x1700));
    assert_eq!(umc810::swizzle_na_to_pa(24, 5, 0x4000), Some(0x6_0500));
    assert_eq!(umc810::swizzle_na_to_pa(25, 0, 0), None, "no column bit for 25 channels");

    let status = |bits: &[u32]| bits.iter().fold(0u64, |value, bit| value | 1 << bit);
    assert!(umc810::is_correctable(status(&[63, 46])));
    assert!(!umc810::is_correctable(status(&[46])), "Val must be set");
    assert!(umc810::is_uncorrectable(status(&[63, 44])), "deferred counts as UE");
    assert!(umc810::is_uncorrectable(status(&[63, 61])));
}

fn umc_address(hw: &FakeHw, reg: slate_xtx::regs::Reg, node: u32, umc: u32, channel: u32) -> u32 {
    (resolve(&hw.map, reg, 0).unwrap() + 0x400 * channel + 0x4000 * umc + 0x80_0000 * node) * 4
}

#[test]
fn umc_query_counts_translates_and_clears() {
    let mut hw = FakeHw::new();
    let config = UmcConfig::from_map(&hw.map).unwrap();
    let ue_status = umc_address(&hw, MCA_UMC_UMC0_MCUMC_STATUST0, 0, 0, 0);
    let ce_status = umc_address(&hw, MCA_UMC_UMC0_MCUMC_STATUST0, 2, 1, 1);
    hw.set_smn64(ue_status, 1 << 63 | 1 << 58 | 1 << 45);
    hw.set_smn64(umc_address(&hw, MCA_UMC_UMC0_MCUMC_ADDRT0, 0, 0, 0), 0x4000);
    hw.set_smn64(ce_status, 1 << 63 | 1 << 46);

    let mut counts = ErrorCounts::default();
    let mut records = Vec::new();
    umc810::query(&mut hw, &config, &mut counts, |record| records.push(record)).unwrap();

    assert_eq!(counts, ErrorCounts { ce: 1, ue: 1 });
    assert_eq!(records.len(), umc810::RETIRE_UNIT as usize, "one record per [C6 C5] value");
    assert!(records.iter().all(|record| record.channel == 16 && record.umc == 0));
    // C5 and C6 are cleared first, then each of the four values is a page to retire.
    let normal: Vec<u64> = records.iter().map(|record| record.normal_address).collect();
    assert_eq!(normal, [0x0, 0x4000, 0x8000, 0xC000]);
    assert_eq!(records[1].physical_address, umc810::swizzle_na_to_pa(24, 16, 0x4000).unwrap());
    assert_eq!(hw.smn64(ue_status), 0, "MCA status is cleared");
    assert_eq!(hw.smn64(ce_status), 0);
    let counter = umc_address(&hw, UMCCH0_0_GeccErrCnt, 0, 0, 0);
    assert!(hw.smn_writes.contains(&(counter, 0)), "the CE counter restarts at zero");

    umc810::err_cnt_init(&mut hw, &config).unwrap();
    assert_eq!(hw.smn_writes.iter().filter(|(address, value)| *address == counter && *value == 0).count(), 2);
}

#[test]
fn ras_state_retires_pages_and_reports_them() {
    let mut hw = FakeHw::new();
    let mut state = Box::new(RasState::OFF);
    state.configure(&RasParams { bad_page_threshold: 2, ..RasParams::DEFAULT }, &ras_inputs(MEM_ECC));
    let ue_status = umc_address(&hw, MCA_UMC_UMC0_MCUMC_STATUST0, 0, 0, 0);
    hw.set_smn64(ue_status, 1 << 63 | 1 << 58 | 1 << 45);

    let outcome = state.query(&mut hw).unwrap();
    assert_eq!(outcome.new_pages, 4);
    assert_eq!(outcome.uncorrectable, 1, "a UE asks the caller for a RAS reset");
    assert!(outcome.threshold_exceeded && state.rma, "a user threshold halts (RMA)");
    assert_eq!((state.ue, state.ce), (1, 0));
    assert!(state.has_pending());

    // The same address again adds nothing and does not report the threshold twice.
    hw.set_smn64(ue_status, 1 << 63 | 1 << 58 | 1 << 45);
    let again = state.query(&mut hw).unwrap();
    assert_eq!((again.new_pages, again.threshold_exceeded, state.ue), (0, false, 2));

    let mut calls = 0;
    let reserved = state.retire_pending(|_| {
        calls += 1;
        if calls == 1 {
            PageStatus::Pending
        } else {
            PageStatus::Reserved
        }
    });
    assert_eq!((reserved, calls), (3, 4));
    let reserved = state.retire_pending(|_| PageStatus::Reserved);
    assert_eq!(reserved, 1, "only the page still pending is tried again");
    assert!(!state.has_pending());

    let pages = text(|out| ras::write_bad_pages(out, &state));
    let first = state.bad_pages()[0].page;
    assert!(pages.starts_with(&format!("0x{:08x} : 0x00001000 : R\n", first as u32)), "{pages}");
    assert_eq!(pages.lines().count(), 4);
    assert_eq!(text(|out| ras::write_umc_err_count(out, &state)), "ue: 2\nce: 0\nde: 0\n");
    assert_eq!(text(|out| ras::write_features(out, &state)), "feature mask: 0x1\n");

    // Threshold 0 (no retirement) keeps counting but records no pages.
    state.configure(&RasParams { bad_page_threshold: 0, ..RasParams::DEFAULT }, &ras_inputs(MEM_ECC));
    hw.set_smn64(ue_status, 1 << 63 | 1 << 58 | 1 << 45);
    let none = state.query(&mut hw).unwrap();
    assert_eq!((none.new_pages, state.bad_pages().len(), state.ue), (0, 0, 1));
}

#[test]
fn bad_page_list_is_bounded() {
    let mut state = Box::new(RasState::OFF);
    state.configure(&RasParams::DEFAULT, &ras_inputs(MEM_ECC));
    for page in 0..(ras::MAX_BAD_PAGES as u64 + 3) {
        let record = umc810::ErrorRecord { normal_address: 0, physical_address: page << 12, channel: 0, umc: 0 };
        assert!(state.add_page(&record));
    }
    assert_eq!(state.bad_pages().len(), ras::MAX_BAD_PAGES);
    assert_eq!(state.dropped_pages, 3);
    assert_eq!(state.bad_page_total(), ras::MAX_BAD_PAGES as u64 + 3);
    assert_eq!(text(|out| ras::write_bad_pages(out, &state)).lines().count(), ras::MAX_BAD_PAGES);
}

#[test]
fn mqd_files_and_ring_errors_follow_upstream() {
    let mut hw = FakeHw::new();
    let mut s = rings_on(&mut hw);
    assert!(rings::mqd_file(&s, RING_GFX0).is_none(), "no MQD reserved yet");

    let mqd = hw.reserve_vram(4096, 4096).unwrap();
    hw.write_vram(mqd, &[0xAB, 0xCD, 0xEF]).unwrap();
    s.gfx[0].mqd_vram = mqd;
    let file = rings::mqd_file(&s, RING_GFX0).unwrap();
    assert_eq!((file.name, file.size), ("gfx_0.0.0", 2048), "sizeof(struct v11_gfx_mqd)");
    assert!(rings::mqd_file(&s, RING_SDMA0).is_none(), "SDMA rings have no MQD file");

    // Any alignment, and nothing past the MQD.
    let mut out = [0u8; 2];
    assert_eq!(rings::read_mqd(&mut hw, &s, RING_GFX0, 1, &mut out), Ok(2));
    assert_eq!(out, [0xCD, 0xEF]);
    let mut tail = [0u8; 16];
    assert_eq!(rings::read_mqd(&mut hw, &s, RING_GFX0, 2040, &mut tail), Ok(8));
    assert_eq!(rings::read_mqd(&mut hw, &s, RING_GFX0, 4096, &mut tail), Ok(0));

    let mut bridge = FenceObjects::default();
    let fence = Fence::create(&mut bridge, 1, 7).unwrap();
    let seq = s.gfx[0].fence.next_seq();
    s.gfx[0].fence.attach(seq, fence).unwrap();
    assert_eq!(rings::set_ring_error(&s, RING_GFX0, -62, &mut bridge), Ok(()));
    assert_eq!(bridge.errors, [(FENCE_HANDLE, -62)], "the pending fence takes the error");
    assert_eq!(rings::set_ring_error(&s, RING_GFX0, 0, &mut bridge), Err(Error::InvalidArgument));
    assert_eq!(rings::set_ring_error(&s, RING_GFX0, -5000, &mut bridge), Err(Error::InvalidArgument));
    assert_eq!(rings::set_ring_error(&s, RING_SDMA0 + 1, -62, &mut bridge), Err(Error::InvalidArgument));
}

const FENCE_HANDLE: u64 = 0x77;

/// Creates fences and records dma_fence_set_error calls.
#[derive(Default)]
struct FenceObjects {
    errors: Vec<(u64, i32)>,
}

fn no_release(_kind: OwnerKind, _handle: u64) {}

impl ObjectBridge for FenceObjects {
    fn request_firmware(&mut self, _name: &[u8]) -> Result<(u64, u64)> {
        Err(Error::NoDevice)
    }
    fn copy_firmware(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Err(Error::NoDevice)
    }
    fn alloc_dma_buffer(&mut self, _size: u64) -> Result<(u64, u64)> {
        Err(Error::NoDevice)
    }
    fn write_dma_buffer(&mut self, _handle: u64, _offset: u64, _source: &[u8]) -> Result<()> {
        Err(Error::NoDevice)
    }
    fn read_dma_buffer(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Err(Error::NoDevice)
    }
    fn alloc_dma_page(&mut self) -> Result<(u64, u64)> {
        Err(Error::NoDevice)
    }
    fn alloc_irq_vectors(&mut self, _minimum: u32, _maximum: u32) -> Result<(u64, u32)> {
        Err(Error::NoDevice)
    }
    fn request_irq(&mut self, _vectors: u64, _index: u32, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn create_work(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn queue_work(&mut self, _handle: u64) -> bool {
        false
    }
    fn create_timer(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn arm_timer(&mut self, _handle: u64, _delay_ns: u64) {}
    fn cancel_timer(&mut self, _handle: u64) -> bool {
        false
    }
    fn alloc_fence_context(&mut self) -> u64 {
        1
    }
    fn create_fence(&mut self, _context: u64, _seqno: u64) -> Result<u64> {
        Ok(FENCE_HANDLE)
    }
    fn signal_fence(&mut self, _handle: u64, _error: i32) {}
    fn fence_signaled(&mut self, _handle: u64) -> bool {
        false
    }
    fn set_fence_error(&mut self, handle: u64, error: i32) {
        self.errors.push((handle, error));
    }
    fn create_buffer_object(&mut self, _drm: u64, _size: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn release_fn(&self) -> ReleaseFn {
        no_release
    }
}

#[test]
fn ecc_info_table_gives_the_same_pages_as_the_mca_banks() {
    let config = UmcConfig::from_map(&reference_map()).unwrap();
    let mut table = [0u8; umc810::ECC_INFO_TABLE_BYTES];
    // Channel entry 0 (node 0, UMC 0, channel 0): a UE with an address; entry 3: 5 CEs.
    let status: u64 = 1 << 63 | 1 << 58 | 1 << 45;
    table[0..8].copy_from_slice(&status.to_le_bytes());
    table[8..16].copy_from_slice(&0x4000u64.to_le_bytes());
    table[3 * 24 + 16..3 * 24 + 18].copy_from_slice(&5u16.to_le_bytes());

    let mut counts = ErrorCounts::default();
    let mut records = Vec::new();
    umc810::ecc_info_query(&config, &table, &mut counts, |record| records.push(record)).unwrap();
    assert_eq!(counts, ErrorCounts { ce: 5, ue: 1 });
    assert_eq!(records.len(), 4);
    assert_eq!(records[1].physical_address, umc810::swizzle_na_to_pa(24, 16, 0x4000).unwrap());

    let mut inputs = ras_inputs(MEM_ECC);
    let mut state = Box::new(RasState::OFF);
    state.configure(&RasParams::DEFAULT, &inputs);
    assert!(!state.ecc_table && !state.poison, "MP1 13.0.0 and DF 4.2: MCA banks, no poison");
    inputs.mp1 = version(13, 0, 10);
    inputs.pmfw_version = 0x0050_2200;
    state.configure(&RasParams::DEFAULT, &inputs);
    assert!(state.ecc_table);
    let outcome = state.query_ecc_info(&table).unwrap();
    assert_eq!((outcome.new_pages, outcome.uncorrectable, state.ce), (4, 1, 5));
}
