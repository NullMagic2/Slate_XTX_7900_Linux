//! Module: tests::core::psp
//! Purpose: unit suite for the PSP 13 block against a simulated PSP: bootloader chain,
//! KM ring and fences, TOC and TMR, engine ucode order, TAs, teardown, resume, training.
//! Created: 2026-12-09
//! Architecture: FakePsp implements PspContext over the reference card's IP map, sparse
//! VRAM and a PSP model that answers the bootloader mailbox and ring commands the way
//! psp_v13_0 expects; selected with test.sh core:unit psp.

#[path = "support/discovery_image.rs"]
mod discovery_image;

#[path = "support/firmware_files.rs"]
mod firmware_files;

#[path = "support/psp_model.rs"]
mod psp_model;

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};

use firmware_files::*;
use psp_model::{Command, PspModel, SOS_VERSION_IN_HW, TOC_TMR_SIZE};
use slate_xtx::device::discovery::{parse, IpMap, DMU_HWID, MP0_HWID};
use slate_xtx::device::identity::PciIdentity;
use slate_xtx::device::ip::{IpBlock, LifecycleHooks};
use slate_xtx::error::{Error, Result};
use slate_xtx::firmware::catalog::names;
use slate_xtx::firmware::ucode::{fw_type, UcodeId};
use slate_xtx::ip::gmc11::McLayout;
use slate_xtx::ip::psp13::{bootloader_cmd, gfx_cmd, Psp13, PspContext, PspFailure, Stage, StageResult, TaKind};
use slate_xtx::ip::psp_report;
use slate_xtx::ip::psp_training::{TrainingRegion, MEM_TRAIN_SYSTEM_SIGNATURE};
use slate_xtx::ip::Hardware;
use slate_xtx::memory::layout::KernelVram;
use slate_xtx::owners::{BridgeObject, OwnerKind};

const MIB: u64 = 1 << 20;
const VRAM_MIB: u32 = 512;
const FB_BASE: u64 = 0x80_0000_0000;
const NAVI31: PciIdentity = PciIdentity { vendor: 0x1002, device: 0x744C, revision: 0xC8 };

fn release_nothing(_kind: OwnerKind, _handle: u64) {}

/// The PSP model plus everything else PspContext asks for.
struct FakePsp {
    model: PspModel,
    map: IpMap,
    files: FakeFirmware,
    layout: McLayout,
    kernel_vram: KernelVram,
    other: HashMap<u32, u32>,
    training: Option<TrainingRegion>,
    backups: HashMap<u64, Vec<u8>>,
    next_backup: u64,
}

impl Deref for FakePsp {
    type Target = PspModel;

    fn deref(&self) -> &PspModel {
        &self.model
    }
}

impl DerefMut for FakePsp {
    fn deref_mut(&mut self) -> &mut PspModel {
        &mut self.model
    }
}

impl FakePsp {
    fn new(files: HashMap<&'static str, Vec<u8>>) -> FakePsp {
        let mut map = IpMap::new();
        let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), 3, &[]);
        parse(&image, &mut map).unwrap();
        FakePsp::with_map(map, files)
    }

    fn with_map(map: IpMap, files: HashMap<&'static str, Vec<u8>>) -> FakePsp {
        let layout = McLayout::new(VRAM_MIB, (VRAM_MIB as u64) * MIB, FB_BASE, 0);
        let kernel_vram = KernelVram::new(layout.real_vram_size, layout.visible_vram_size, None).unwrap();

        FakePsp {
            model: PspModel::new(&map, layout.vram_start),
            map,
            files: FakeFirmware::new(files),
            layout,
            kernel_vram,
            other: HashMap::new(),
            training: None,
            backups: HashMap::new(),
            next_backup: 1,
        }
    }

    fn vram_bytes(&self, offset: u64, length: usize) -> Vec<u8> {
        self.model.bytes(offset, length)
    }

    fn set_vram(&mut self, offset: u64, bytes: &[u8]) {
        self.model.set(offset, bytes);
    }

    fn psp_commands(&self) -> Vec<u32> {
        self.model.command_ids()
    }
}

impl Hardware for FakePsp {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        match self.model.read(dword) {
            Some(value) => Ok(value),
            None => Ok(self.other.get(&dword).copied().unwrap_or(0)),
        }
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        if !self.model.write(dword, value) {
            self.other.insert(dword, value);
        }

        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.model.fill64(offset, value, count);
        Ok(())
    }
}

impl LifecycleHooks for FakePsp {}

impl PspContext for FakePsp {
    type Objects = FakeFirmware;

    fn objects(&mut self) -> FakeFirmware {
        self.files.clone()
    }

    fn identity(&self) -> PciIdentity {
        NAVI31
    }

    fn mc_layout(&self) -> Option<McLayout> {
        Some(self.layout)
    }

    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64> {
        self.kernel_vram.reserve(size, align)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.set_vram(offset, bytes);
        Ok(())
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        bytes.copy_from_slice(&self.vram_bytes(offset, bytes.len()));
        Ok(())
    }

    fn training_region(&self) -> Option<TrainingRegion> {
        self.training
    }

    fn backup_vram(&mut self, offset: u64, size: u64) -> Result<BridgeObject> {
        let handle = self.next_backup;
        self.next_backup += 1;
        self.backups.insert(handle, self.vram_bytes(offset, size as usize));

        Ok(BridgeObject::adopt(OwnerKind::KernelBuffer, handle, release_nothing))
    }

    fn restore_vram(&mut self, backup: &BridgeObject, offset: u64) -> Result<()> {
        let bytes = self.backups.get(&backup.handle()).cloned().ok_or(Error::InvalidArgument)?;
        self.set_vram(offset, &bytes);
        Ok(())
    }
}

fn bring_up(hw: &mut FakePsp, psp: &mut Psp13) -> Result<()> {
    IpBlock::<FakePsp>::early_init(psp, hw)?;
    IpBlock::<FakePsp>::sw_init(psp, hw)?;
    IpBlock::<FakePsp>::hw_init(psp, hw)
}

/// LOAD_IP_FW types in the order upstream sends them for the reference files.
const EXPECTED_UCODE_TYPES: [u32; 30] = [
    fw_type::SDMA_UCODE_TH0,
    fw_type::SDMA_UCODE_TH1,
    fw_type::RS64_PFP,
    fw_type::RS64_ME,
    fw_type::RS64_MEC,
    fw_type::RS64_PFP_P0_STACK,
    fw_type::RS64_PFP_P1_STACK,
    fw_type::RS64_ME_P0_STACK,
    fw_type::RS64_ME_P1_STACK,
    fw_type::RS64_MEC_P0_STACK,
    fw_type::RS64_MEC_P1_STACK,
    fw_type::RS64_MEC_P2_STACK,
    fw_type::RS64_MEC_P3_STACK,
    fw_type::CP_MES,
    fw_type::MES_STACK,
    fw_type::CP_MES_KIQ,
    fw_type::MES_KIQ_STACK,
    fw_type::IMU_I,
    fw_type::IMU_D,
    fw_type::RLC_RESTORE_LIST_GPM_MEM,
    fw_type::RLC_RESTORE_LIST_SRM_MEM,
    fw_type::RLC_IRAM,
    fw_type::RLC_DRAM_BOOT,
    fw_type::RLC_P,
    fw_type::RLC_V,
    fw_type::RLC_G,
    fw_type::VCN,
    fw_type::VCN1,
    fw_type::DMUB,
    fw_type::REG_LIST,
];

#[test]
fn cold_start_runs_the_bootloader_chain_in_order() {
    let mut hw = FakePsp::new(navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");

    let commands: Vec<u32> = hw.bootloader.iter().map(|(command, _)| *command).collect();
    assert_eq!(
        commands,
        [
            bootloader_cmd::LOAD_KEY_DATABASE,
            bootloader_cmd::LOAD_TOS_SPL_TABLE,
            bootloader_cmd::LOAD_SYSDRV,
            bootloader_cmd::LOAD_SOSDRV
        ]
    );

    let fw_pri = psp.buffers.unwrap().fw_pri;
    let expected_address = ((FB_BASE + fw_pri) >> 20) as u32;
    assert!(hw.bootloader.iter().all(|(_, address)| *address == expected_address));
    assert_eq!(fw_pri % MIB, 0, "the bootloader takes a 1 MiB aligned buffer");

    assert_eq!(psp.stages[Stage::Kdb as usize], StageResult::Loaded);
    assert_eq!(psp.stages[Stage::Sos as usize], StageResult::Loaded);
    assert_eq!(psp.stages[Stage::SocDrv as usize], StageResult::Absent);
    assert_eq!(psp.sos_version, SOS_VERSION_IN_HW);
}

#[test]
fn the_firmware_buffer_is_cleared_and_holds_the_last_component_copied() {
    let mut hw = FakePsp::new(navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");

    // ASD, the register list, HDCP, then DTM pass through the 1 MiB buffer; DTM is last.
    let ta_file = ta();
    let dtm = psp.firmware.ta.dtm.section;
    let fw_pri = psp.buffers.unwrap().fw_pri;
    let staged = hw.vram_bytes(fw_pri, dtm.size as usize);
    let expected = &ta_file[dtm.offset as usize..(dtm.offset + dtm.size as u64) as usize];
    assert!(staged == expected, "DTM bytes staged");

    // psp_copy_fw zeroes the whole buffer first, so nothing of the larger ASD remains.
    let tail = hw.vram_bytes(fw_pri + dtm.size as u64, 4096);
    assert!(tail.iter().all(|byte| *byte == 0));
}

#[test]
fn ring_create_hands_the_sos_the_ring() {
    let mut hw = FakePsp::new(navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");

    let ring_mc = FB_BASE + psp.buffers.unwrap().ring;
    assert_eq!(hw.registers[&hw.reg69], ring_mc as u32);
    assert_eq!(hw.registers[&hw.reg70], (ring_mc >> 32) as u32);
    assert_eq!(hw.mailbox.first(), Some(&(2 << 16)), "PSP_RING_TYPE__KM << 16");
}

#[test]
fn toc_tmr_and_ucode_go_through_the_ring_in_upstream_order() {
    let mut hw = FakePsp::new(navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");

    let ids = hw.psp_commands();
    assert_eq!(&ids[..3], &[gfx_cmd::LOAD_TOC, gfx_cmd::LOAD_IP_FW, gfx_cmd::SETUP_TMR]);
    assert_eq!(hw.commands[1].args[3], fw_type::SMU, "PMFW goes before the TMR on 13.0.0");

    let (tmr, size) = psp.tmr.unwrap();
    assert_eq!(size, TOC_TMR_SIZE as u64);
    assert_eq!(tmr % MIB, 0);
    let setup = hw.commands[2].args;
    assert_eq!(((setup[1] as u64) << 32) | setup[0] as u64, FB_BASE + tmr);
    assert_eq!((setup[2], setup[3]), (TOC_TMR_SIZE, 2));
    assert_eq!(((setup[5] as u64) << 32) | setup[4] as u64, tmr, "physical address with no FB offset");

    let ucode_types: Vec<u32> = hw.loaded_types().into_iter().skip(1).collect();
    assert_eq!(ucode_types, EXPECTED_UCODE_TYPES);

    let autoload = ids.iter().position(|id| *id == gfx_cmd::AUTOLOAD_RLC).expect("autoload sent");
    let rlc_g =
        hw.commands.iter().position(|command| command.id == gfx_cmd::LOAD_IP_FW && command.args[3] == fw_type::RLC_G);
    assert_eq!(rlc_g.map(|index| index + 1), Some(autoload), "autoload right after RLC_G");

    let tail: Vec<u32> = ids.iter().rev().take(4).rev().copied().collect();
    assert_eq!(tail, [gfx_cmd::LOAD_ASD, gfx_cmd::LOAD_IP_FW, gfx_cmd::LOAD_TA, gfx_cmd::LOAD_TA]);
}

#[test]
fn every_ucode_is_staged_byte_for_byte_and_its_tmr_address_kept() {
    let files = navi31_files();
    let mut hw = FakePsp::new(files.clone());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");

    let fw_buf = psp.buffers.unwrap().fw_buf;
    let blob_name = |blob| slate_xtx::firmware::catalog::blob_name(&psp.firmware, blob).unwrap();

    for (id, entry, offset) in psp.firmware.ucode.layout() {
        let file = &files[blob_name(entry.blob)];
        let start = entry.section.offset as usize;
        let expected = &file[start..start + entry.section.size as usize];
        assert_eq!(hw.vram_bytes(fw_buf + offset, expected.len()), expected, "{}", id.name());

        let skipped = matches!(id, UcodeId::Smc);
        assert!(skipped || psp.loaded[id as usize].is_some(), "{} loaded", id.name());
    }

    // The LOAD_IP_FW address is the ucode's page in the firmware buffer.
    let rlc_g_offset = psp.firmware.ucode.layout().find(|(id, _, _)| *id == UcodeId::RlcG).unwrap().2;
    let rlc_g = hw
        .commands
        .iter()
        .find(|command| command.id == gfx_cmd::LOAD_IP_FW && command.args[3] == fw_type::RLC_G)
        .unwrap();
    assert_eq!(((rlc_g.args[1] as u64) << 32) | rlc_g.args[0] as u64, FB_BASE + fw_buf + rlc_g_offset);
}

#[test]
fn an_alive_sos_skips_every_bootloader_stage() {
    let mut hw = FakePsp::new(navi31_files());
    hw.sos_alive = true;
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("warm bring-up");

    assert!(hw.bootloader.is_empty());
    assert_eq!(psp.stages[Stage::Kdb as usize], StageResult::Skipped);
    assert_eq!(psp.stages[Stage::Sos as usize], StageResult::Skipped);
    assert_eq!(psp.sos_version, SOS_VERSION_IN_HW);
    assert!(hw.psp_commands().contains(&gfx_cmd::SETUP_TMR));
}

#[test]
fn a_silent_psp_times_out_and_stops_the_ring() {
    let mut hw = FakePsp::new(navi31_files());
    hw.hang = true;
    let mut psp = Psp13::new();

    assert_eq!(bring_up(&mut hw, &mut psp), Err(Error::TimedOut));
    assert_eq!(psp.failure, Some(PspFailure::Toc(Error::TimedOut)));
    assert_eq!(hw.mailbox.last(), Some(&0x0003_0000), "GFX_CTRL_CMD_ID_DESTROY_RINGS");
}

#[test]
fn a_missing_file_fails_early_init_naming_it() {
    let mut files = navi31_files();
    files.remove(names::GC_IMU);
    let mut hw = FakePsp::new(files);
    let mut psp = Psp13::new();

    assert_eq!(IpBlock::<FakePsp>::early_init(&mut psp, &mut hw), Err(Error::NoDevice));
    match psp.failure {
        Some(PspFailure::Firmware(failure)) => assert_eq!(failure.name, names::GC_IMU),
        other => panic!("unexpected failure {:?}", other),
    }
    assert!(psp.firmware.image(slate_xtx::firmware::ucode::BlobId::PspSos).is_none(), "images released");
}

#[test]
fn another_mp0_version_is_refused() {
    let mut original = IpMap::new();
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), 3, &[]);
    parse(&image, &mut original).unwrap();

    let mut map = IpMap::new();
    for entry in original.entries() {
        let mut copy = *entry;
        if entry.hw_id == MP0_HWID {
            copy.version.revision = 7;
        }
        map.push(copy).unwrap();
    }

    let mut hw = FakePsp::with_map(map, navi31_files());
    let mut psp = Psp13::new();
    assert_eq!(IpBlock::<FakePsp>::early_init(&mut psp, &mut hw), Err(Error::NoDevice));
    assert_eq!(psp.failure, Some(PspFailure::WrongVersion));
}

#[test]
fn without_the_ta_file_only_the_tas_are_skipped() {
    let mut files = navi31_files();
    files.remove(names::PSP_TA);
    let mut hw = FakePsp::new(files);
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up without TAs");

    let ids = hw.psp_commands();
    assert!(!ids.contains(&gfx_cmd::LOAD_ASD) && !ids.contains(&gfx_cmd::LOAD_TA));
    assert_eq!(hw.loaded_types().last(), Some(&fw_type::REG_LIST));
}

#[test]
fn harvested_display_skips_hdcp_and_dtm_but_not_asd() {
    let mut original = IpMap::new();
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), 3, &[]);
    parse(&image, &mut original).unwrap();

    let mut map = IpMap::new();
    for entry in original.entries() {
        let mut copy = *entry;
        if entry.hw_id == DMU_HWID {
            copy.harvested = true;
        }
        map.push(copy).unwrap();
    }

    let mut hw = FakePsp::with_map(map, navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");

    let ids = hw.psp_commands();
    assert!(ids.contains(&gfx_cmd::LOAD_ASD));
    assert!(!ids.contains(&gfx_cmd::LOAD_TA));
}

#[test]
fn hw_fini_unloads_tas_then_the_tmr_then_the_ring() {
    let mut hw = FakePsp::new(navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");
    let sessions: Vec<u32> = psp.ta.iter().map(|session| session.session_id).collect();
    let before = hw.commands.len();

    IpBlock::<FakePsp>::hw_fini(&mut psp, &mut hw).unwrap();

    let fini: Vec<Command> = hw.commands[before..].to_vec();
    let ids: Vec<u32> = fini.iter().map(|command| command.id).collect();
    assert_eq!(ids, [gfx_cmd::UNLOAD_TA, gfx_cmd::UNLOAD_TA, gfx_cmd::UNLOAD_TA, gfx_cmd::DESTROY_TMR]);
    // DTM, then HDCP, then ASD (TaKind order: ASD 0, HDCP 1, DTM 2).
    assert_eq!([fini[0].args[0], fini[1].args[0], fini[2].args[0]], [sessions[2], sessions[1], sessions[0]]);
    assert_eq!(hw.mailbox.last(), Some(&0x0003_0000));
    assert!(psp.ta.iter().all(|session| !session.initialized));
}

#[test]
fn resume_restages_firmware_lost_with_vram() {
    let mut hw = FakePsp::new(navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");
    IpBlock::<FakePsp>::suspend(&mut psp, &mut hw).expect("suspend");

    // S3 loses VRAM and the sOS.
    hw.vram.clear();
    hw.sos_alive = false;
    let wptr = hw.reg67;
    hw.registers.remove(&wptr);
    let loads_before = hw.loaded_types().len();

    IpBlock::<FakePsp>::resume(&mut psp, &mut hw).expect("resume");

    assert_eq!(hw.loaded_types().len() - loads_before, EXPECTED_UCODE_TYPES.len() + 1);
    let fw_buf = psp.buffers.unwrap().fw_buf;
    let first = psp.firmware.ucode.layout().next().unwrap();
    let sdma = sdma_v2();
    assert_eq!(hw.vram_bytes(fw_buf, 64), &sdma[0x100..0x140], "{} restaged", first.0.name());
}

#[test]
fn cold_boot_training_saves_vram_and_resume_replays_the_data() {
    let mut hw = FakePsp::new(navi31_files());
    let vram = VRAM_MIB as u64 * MIB;
    let region = TrainingRegion::new(vram, 64 << 10).unwrap();
    hw.training = Some(region);

    // The PSP-to-driver copy holds valid training data with a serial number.
    let mut data = vec![0u8; 4096];
    data[..4].copy_from_slice(&MEM_TRAIN_SYSTEM_SIGNATURE.to_le_bytes());
    data[12..16].copy_from_slice(&7u32.to_le_bytes());
    data[100] = 0x5a;
    hw.set_vram(region.p2c_offset, &data);
    hw.set_vram(0, &[0x11; 64]);

    let mut psp = Psp13::new();
    IpBlock::<FakePsp>::early_init(&mut psp, &mut hw).unwrap();
    IpBlock::<FakePsp>::sw_init(&mut psp, &mut hw).unwrap();

    assert_eq!(hw.bootloader.first().map(|entry| entry.0), Some(bootloader_cmd::DRAM_LONG_TRAIN));
    assert_eq!(hw.bootloader[0].1, (region.c2p_offset >> 20) as u32);
    assert_eq!(hw.vram_bytes(0, 64), vec![0x11; 64], "bottom of VRAM restored after long training");

    // Resume: short training after the cached data is written to the driver copy.
    hw.bootloader.clear();
    IpBlock::<FakePsp>::resume(&mut psp, &mut hw).ok();
    assert_eq!(hw.bootloader.first().map(|entry| entry.0), Some(bootloader_cmd::DRAM_SHORT_TRAIN));
    assert_eq!(hw.vram_bytes(region.c2p_offset, 4096), data);
    assert_eq!(psp.training.count, 2);
}

#[test]
fn a_runtime_db_without_two_stage_training_turns_training_off() {
    let mut hw = FakePsp::new(navi31_files());
    let vram = VRAM_MIB as u64 * MIB;
    hw.training = TrainingRegion::new(vram, 64 << 10);

    // Runtime DB: cookie, one BOOT_CONFIG entry at offset 0x100 with bitmask GECC only.
    let db = vram - MIB;
    hw.set_vram(db, &[0xd5, 0x0e, 0x00, 0x01]);
    hw.set_vram(db + 4, &1u16.to_le_bytes());
    hw.set_vram(db + 8, &5u32.to_le_bytes());
    hw.set_vram(db + 12, &(0x100u32 | (8 << 16)).to_le_bytes());
    hw.set_vram(db + 0x100, &1u32.to_le_bytes());

    let mut psp = Psp13::new();
    IpBlock::<FakePsp>::early_init(&mut psp, &mut hw).unwrap();
    IpBlock::<FakePsp>::sw_init(&mut psp, &mut hw).unwrap();

    assert_eq!(psp.runtime_db.boot_cfg_bitmask, Some(1));
    assert!(hw.bootloader.is_empty(), "no training message");
    assert!(!psp.training.enabled());
}

#[test]
fn the_report_lists_files_ucode_stages_and_gates() {
    let mut hw = FakePsp::new(navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");

    let mut text = String::new();
    psp_report::write_report(&mut text, &psp, None).unwrap();

    assert!(text.contains("file amdgpu/psp_13_0_0_sos.bin"));
    assert!(text.contains("ucode RLC_G 25088 bytes"));
    assert!(text.contains("bootloader Sos: loaded"));
    assert!(text.contains("gate per_queue_reset open"));
    assert!(text.contains("ta asd initialized true"));
}

#[test]
fn display_code_can_invoke_a_loaded_ta_and_not_an_absent_one() {
    let mut hw = FakePsp::new(navi31_files());
    let mut psp = Psp13::new();
    bring_up(&mut hw, &mut psp).expect("bring-up");
    let before = hw.commands.len();

    assert_eq!(psp.invoke(&mut hw, TaKind::Hdcp, 7), Ok(0));
    assert_eq!(hw.commands[before].id, gfx_cmd::INVOKE_CMD);
    assert_eq!(hw.commands[before].args[1], 7);
    assert!(psp.ta_shared_buffer(TaKind::Dtm).is_some());

    assert_eq!(psp.invoke(&mut hw, TaKind::Rap, 1), Ok(0));
    assert_eq!(hw.commands.len(), before + 1, "RAP is not loaded, so nothing is sent");
}
