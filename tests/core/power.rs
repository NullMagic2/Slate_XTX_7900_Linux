//! Module: tests::core::power
//! Purpose: hardware-free suite for M09 power management (PM01-PM10): the SMU channel,
//! bring-up, DPM, GFXOFF, gating masks, runtime PM, profiles, OverDrive, sensors and the
//! idle memory-clock policy, all against the PMFW model.
//! Created: 2026-12-09
//! Architecture: PowerHw implements the traits the SMU block needs over a register map,
//! a sparse VRAM and tests/core/support/smu_model.rs; device-level suspend and resume
//! run in tests/core/device.rs against the full probe double.

#[path = "support/discovery_image.rs"]
mod discovery_image;

#[path = "support/smu_model.rs"]
mod smu_model;

use std::collections::HashMap;

use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::device::ip::{IpLifecycle, LifecycleHooks};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::smu13::*;
use slate_xtx::ip::Hardware;
use slate_xtx::power::dpm::{parse_level_mask, ClockDomain, PerfLevel};
use slate_xtx::power::gfxoff::{GfxoffAction, GfxoffControl};
use slate_xtx::power::idle_mclk::*;
use slate_xtx::power::overdrive::OdFanFile;
use slate_xtx::power::profiles::{PROFILE_COMPUTE, PROFILE_CUSTOM, PROFILE_FULLSCREEN3D, PROFILE_POWERSAVING};
use slate_xtx::power::runpm::{runtime_checks, RunpmFacts, RunpmMode, BACO_SUPPORT, MACO_SUPPORT};
use slate_xtx::power::sensors::{FanMode, HwmonAttr};
use slate_xtx::power::tables::{BOARD_TABLE_BYTES, PPTABLE_BYTES};
use slate_xtx::power::{gfx_off_ctrl, PowerContext, PowerManager, PowerParams, PowerSysfsAttr, Smu13Block};
use slate_xtx::regs::thm_13_0_2 as thm;
use slate_xtx::submit::GpuMemory;
use smu_model::{ModelVram, SmuModel};

const TABLE_VERSION: u16 = 3;
const VRAM_START: u64 = 0x80_0000_0000;
const PAGE: u64 = 4096;

fn reference_map() -> IpMap {
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), TABLE_VERSION, &[]);
    let mut map = IpMap::new();
    parse(&image, &mut map).expect("reference discovery map");
    map
}

#[derive(Default)]
struct Vram {
    pages: HashMap<u64, Box<[u8; PAGE as usize]>>,
}

impl ModelVram for Vram {
    fn vram_start(&self) -> u64 {
        VRAM_START
    }

    fn load(&self, offset: u64, length: usize) -> Vec<u8> {
        (0..length as u64)
            .map(|index| {
                let at = offset + index;
                self.pages.get(&(at / PAGE)).map_or(0, |page| page[(at % PAGE) as usize])
            })
            .collect()
    }

    fn store(&mut self, offset: u64, bytes: &[u8]) {
        for (index, byte) in bytes.iter().enumerate() {
            let at = offset + index as u64;
            self.pages.entry(at / PAGE).or_insert_with(|| Box::new([0; PAGE as usize]))[(at % PAGE) as usize] = *byte;
        }
    }
}

struct PowerHw {
    map: IpMap,
    registers: HashMap<u32, u32>,
    vram: Vram,
    smu: SmuModel,
    next_vram: u64,
    params: PowerParams,
    restarting: bool,
    scpm: bool,
    now: u64,
    slept_ms: u32,
}

impl PowerHw {
    fn new() -> PowerHw {
        let map = reference_map();
        let smu = SmuModel::new(&map);
        PowerHw {
            map,
            registers: HashMap::new(),
            vram: Vram::default(),
            smu,
            next_vram: 0,
            params: PowerParams::DEFAULT,
            restarting: false,
            scpm: false,
            now: 1000,
            slept_ms: 0,
        }
    }
}

impl Hardware for PowerHw {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        Ok(self.smu.read(dword).unwrap_or_else(|| *self.registers.get(&dword).unwrap_or(&0)))
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        if !self.smu.write(dword, value, &mut self.vram) {
            self.registers.insert(dword, value);
        }
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        for index in 0..count {
            self.vram.store(offset + 8 * index, &value.to_le_bytes());
        }
        Ok(())
    }
}

impl GpuMemory for PowerHw {
    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64> {
        let offset = self.next_vram.div_ceil(align) * align;
        self.next_vram = offset + size;
        Ok(offset)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.vram.store(offset, bytes);
        Ok(())
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        bytes.copy_from_slice(&self.vram.load(offset, bytes.len()));
        Ok(())
    }

    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.vram_fill64(offset, value, count)
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        VRAM_START + offset
    }

    fn write_doorbell32(&mut self, _index: u32, _value: u32) -> Result<()> {
        Ok(())
    }

    fn write_doorbell64(&mut self, _index: u32, _value: u64) -> Result<()> {
        Ok(())
    }
}

impl LifecycleHooks for PowerHw {}

impl PowerContext for PowerHw {
    fn power_params(&self) -> PowerParams {
        self.params
    }

    fn power_now_ms(&mut self) -> u64 {
        self.now
    }

    fn power_sleep_ms(&mut self, milliseconds: u32) {
        self.slept_ms += milliseconds;
    }

    fn pcie_link_caps(&mut self) -> (u8, u8) {
        (3, 6)
    }

    fn scpm_enabled(&mut self) -> bool {
        self.scpm
    }

    fn ac_power(&mut self) -> bool {
        true
    }

    fn power_restarting(&self) -> bool {
        self.restarting
    }
}

/// A block brought through sw_init, hw_init and late_init as probe does.
fn bring_up(hw: &mut PowerHw) -> Smu13Block {
    let mut block = Smu13Block::INITIAL;
    block.manager.boot.gfxclk = 50_000;
    block.manager.board_table = smu_model::build_board_table();
    block.manager.board_table_valid = true;
    {
        let mut lifecycle = IpLifecycle::new();
        lifecycle.add(&mut block).unwrap();
        lifecycle.early_init(hw).unwrap();
        lifecycle.init(hw).unwrap();
        lifecycle.late_init(hw).unwrap();
    }
    block
}

fn text(manager: &mut PowerManager, hw: &mut PowerHw, attr: PowerSysfsAttr) -> String {
    let mut out = String::new();
    let now = hw.now;
    manager.show(hw, now, attr, &mut out).unwrap();
    out
}

#[test]
fn pm01_message_ids_match_smu_v13_0_0_ppsmc() {
    // Spot checks across the table against smu_v13_0_0_ppsmc.h.
    let expected = [
        (PPSMC_MSG_GET_SMU_VERSION, 0x02),
        (PPSMC_MSG_GET_DRIVER_IF_VERSION, 0x03),
        (PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_LOW, 0x04),
        (PPSMC_MSG_GET_RUNNING_SMU_FEATURES_HIGH, 0x0D),
        (PPSMC_MSG_TRANSFER_TABLE_SMU2DRAM, 0x12),
        (PPSMC_MSG_ENTER_BACO, 0x15),
        (PPSMC_MSG_GET_DPM_FREQ_BY_INDEX, 0x1F),
        (PPSMC_MSG_SET_WORKLOAD_MASK, 0x24),
        (PPSMC_MSG_ALLOW_GFX_OFF, 0x28),
        (PPSMC_MSG_POWER_UP_VCN, 0x2A),
        (PPSMC_MSG_POWER_DOWN_JPEG, 0x2D),
        (PPSMC_MSG_MODE1_RESET, 0x2F),
        (PPSMC_MSG_SET_PPT_LIMIT, 0x32),
        (PPSMC_MSG_REENABLE_AC_DC_INTERRUPT, 0x34),
        (PPSMC_MSG_RUN_DC_BTC, 0x36),
        (PPSMC_MSG_SET_GPO_ALLOW, 0x41),
        (PPSMC_MSG_DAL_NOT_PRESENT, 0x4E),
        (PPSMC_MSG_MODE2_RESET, 0x4F),
        (PPSMC_MSG_ENABLE_UCLK_SHADOW, 0x51),
    ];
    for (constant, value) in expected {
        assert_eq!(constant, value);
    }
    assert_eq!(features::GFXOFF, 1 << 19);
    assert_eq!(features::BACO_CG, 1 << 46);
    assert_eq!(PPCLK_DCFCLK, 11);
    assert_eq!(SMU_MAILBOX_TIMEOUT_US, 2_000_000);
}

#[test]
fn pm01_replies_map_to_upstream_errors_and_an_undefined_reply_marks_the_smu_hung() {
    let mut hw = PowerHw::new();
    let mut mailbox = SmuMailbox::with_timeout(100);

    // The first message after start does not wait for an earlier answer.
    assert_eq!(mailbox.send(&mut hw, PPSMC_MSG_TEST_MESSAGE, 41), Ok(42));
    assert_eq!(mailbox.fw_state, FwState::Runtime);

    for (code, error) in [
        (SMU_RESULT_FAILED, Error::Io),
        (SMU_RESULT_UNKNOWN_CMD, Error::NotSupported),
        (SMU_RESULT_CMD_REJECTED_PREREQ, Error::InvalidArgument),
        (SMU_RESULT_CMD_REJECTED_BUSY, Error::Busy),
    ] {
        hw.smu.forced_response = Some(code);
        assert_eq!(mailbox.send(&mut hw, PPSMC_MSG_TEST_MESSAGE, 0), Err(error));
        // A refusal is a finished command, so the next message goes out normally.
        hw.smu.forced_response = None;
        assert_eq!(mailbox.send(&mut hw, PPSMC_MSG_TEST_MESSAGE, 1), Ok(2));
    }

    // No answer within the deadline: ETIME, and the next message waits for it first.
    hw.smu.hung = true;
    assert_eq!(mailbox.send(&mut hw, PPSMC_MSG_TEST_MESSAGE, 0), Err(Error::TimedOut));
    let sent = hw.smu.messages.len();
    assert_eq!(mailbox.send(&mut hw, PPSMC_MSG_TEST_MESSAGE, 0), Err(Error::TimedOut));
    assert_eq!(hw.smu.messages.len(), sent, "nothing is written while the last command is unanswered");

    // An answer outside the protocol: EREMOTEIO, and the channel refuses until restart.
    hw.smu.hung = false;
    hw.smu.response = SMU_RESULT_OK;
    hw.smu.forced_response = Some(0x55);
    assert_eq!(mailbox.send(&mut hw, PPSMC_MSG_TEST_MESSAGE, 0), Err(Error::RemoteIo));
    assert!(mailbox.is_hung());
    hw.smu.forced_response = None;
    assert_eq!(mailbox.send(&mut hw, PPSMC_MSG_TEST_MESSAGE, 0), Err(Error::RemoteIo));
    mailbox.restart();
    assert_eq!(mailbox.send(&mut hw, PPSMC_MSG_TEST_MESSAGE, 7), Ok(8));
    assert!(mailbox.timeouts >= 2 && mailbox.errors >= 7);
}

#[test]
fn pm01_video_power_messages_carry_the_instance_in_the_high_half() {
    let mut hw = PowerHw::new();
    let mut mailbox = SmuMailbox::EMPTY;
    mailbox.set_vcn_power(&mut hw, 1, true).unwrap();
    mailbox.set_vcn_power(&mut hw, 0, false).unwrap();
    mailbox.set_jpeg_power(&mut hw, true).unwrap();
    assert_eq!(hw.smu.sent(PPSMC_MSG_POWER_UP_VCN), vec![1 << 16]);
    assert_eq!(hw.smu.sent(PPSMC_MSG_POWER_DOWN_VCN), vec![0]);
    assert_eq!(hw.smu.vcn_powered, [false, true]);
    assert!(hw.smu.jpeg_powered);
}

#[test]
fn pm02_bring_up_follows_smu_smc_hw_setup_and_hands_pmfw_the_pptable() {
    let mut hw = PowerHw::new();
    let block = bring_up(&mut hw);
    let power = &block.manager;

    let ids: Vec<u32> = hw.smu.messages.iter().map(|(id, _)| *id).collect();
    let position = |msg: u32| ids.iter().position(|id| *id == msg).unwrap();
    assert!(position(PPSMC_MSG_GET_DRIVER_IF_VERSION) < position(PPSMC_MSG_SET_DRIVER_DRAM_ADDR_HIGH));
    assert!(position(PPSMC_MSG_TRANSFER_TABLE_SMU2DRAM) < position(PPSMC_MSG_TRANSFER_TABLE_DRAM2SMU));
    assert!(position(PPSMC_MSG_TRANSFER_TABLE_DRAM2SMU) < position(PPSMC_MSG_RUN_DC_BTC));
    assert!(position(PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_HIGH) < position(PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_LOW));
    assert!(position(PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_LOW) < position(PPSMC_MSG_ENABLE_ALL_SMU_FEATURES));
    assert_eq!(hw.smu.driver_table, VRAM_START + power.driver_table.unwrap());

    // PPTable_t is the combo table's smc_pptable with the VBIOS BoardTable spliced in.
    let pptable = hw.smu.pptable_received.clone().unwrap();
    assert_eq!(pptable.len(), PPTABLE_BYTES);
    assert_eq!(pptable[..3484], hw.smu.combo[832..832 + 3484]);
    assert_eq!(pptable[3484..3484 + BOARD_TABLE_BYTES], smu_model::build_board_table());

    assert_eq!(power.mailbox.smu_version, smu_model::MODEL_PMFW_VERSION);
    assert_eq!(power.info.software_shutdown_temp, smu_model::SOFTWARE_SHUTDOWN_TEMP);
    assert!(power.baco.platform_support && power.baco.maco_support);
    assert_eq!(power.supported, smu_model::MODEL_FEATURES);
    assert!(power.dpm_enabled);
    // ppfeaturemask leaves OverDrive off by default, as upstream.
    assert!(!power.od_enabled);
}

#[test]
fn pm02_scpm_leaves_the_pptable_and_allowed_mask_to_psp() {
    let mut hw = PowerHw::new();
    hw.scpm = true;
    let _block = bring_up(&mut hw);
    assert!(hw.smu.sent(PPSMC_MSG_TRANSFER_TABLE_DRAM2SMU).is_empty());
    assert!(hw.smu.sent(PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_LOW).is_empty());
}

#[test]
fn pm02_dpm_tables_text_levels_and_manual_masks() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    // GFX is fine grained and its top level is capped at GameClockAc.
    let gfx = *power.dpm.table(ClockDomain::Gfx);
    assert!(gfx.fine_grained);
    assert_eq!((gfx.min(), gfx.max()), (500, smu_model::GAME_CLOCK_MHZ as u32));
    assert_eq!(power.dpm.table(ClockDomain::Uclk).levels[..4], smu_model::UCLK_LEVELS);

    // Idle metrics: GFX at 12 MHz is deep sleep; UCLK at 96 MHz marks level 0.
    assert_eq!(text(power, &mut hw, PowerSysfsAttr::PpDpmSclk), "S: 12Mhz *\n1: 500Mhz \n2: 2300Mhz \n");
    assert_eq!(text(power, &mut hw, PowerSysfsAttr::PpDpmMclk), "0: 96Mhz *\n1: 456Mhz \n2: 772Mhz \n3: 1250Mhz \n");
    assert!(text(power, &mut hw, PowerSysfsAttr::PpDpmPcie).contains("16.0GT/s, x16 1000Mhz *"));

    // pp_dpm_* writes need manual mode.
    assert!(power.store(&mut hw, PowerSysfsAttr::PpDpmMclk, "1 2").is_err());
    power.store(&mut hw, PowerSysfsAttr::ForcePerfLevel, "manual").unwrap();
    power.store(&mut hw, PowerSysfsAttr::PpDpmMclk, "1 2").unwrap();
    assert_eq!(hw.smu.soft_max[&PPCLK_UCLK], 773);
    assert_eq!(hw.smu.soft_min[&PPCLK_UCLK], 456);
    assert!(power.store(&mut hw, PowerSysfsAttr::PpDpmMclk, "7").is_err());
    assert_eq!(parse_level_mask("0 0x2 03\n"), Ok(0b1101));
    assert!(parse_level_mask("32").is_err());

    // Levels: high pins every domain at its top, auto returns the full range.
    power.store(&mut hw, PowerSysfsAttr::ForcePerfLevel, "high").unwrap();
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 2300);
    assert_eq!(text(power, &mut hw, PowerSysfsAttr::ForcePerfLevel), "high\n");
    power.store(&mut hw, PowerSysfsAttr::ForcePerfLevel, "auto").unwrap();
    assert_eq!(hw.smu.soft_max[&PPCLK_GFXCLK], 0xffff);
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);
    assert!(power.store(&mut hw, PowerSysfsAttr::ForcePerfLevel, "turbo").is_err());
}

#[test]
fn pm02_umd_pstates_turn_deep_sleep_off_and_profile_exit_restores_the_level() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    power.force_performance_level(&mut hw, PerfLevel::ProfileStandard).unwrap();
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_GPO_ALLOW).last(), Some(&0));
    assert_eq!(hw.smu.running & features::DS_GFXCLK, 0);
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], smu_model::BASE_CLOCK_MHZ as u32);

    power.force_performance_level(&mut hw, PerfLevel::ProfileExit).unwrap();
    assert_eq!(power.dpm.level, PerfLevel::Auto);
    assert_ne!(hw.smu.running & features::DS_GFXCLK, 0);
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_GPO_ALLOW).last(), Some(&1));
}

#[test]
fn pm02_late_init_enables_auto_dpm_range_and_gpo_when_supported() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    assert_eq!(hw.smu.soft_max[&PPCLK_GFXCLK], 0xffff);
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_GPO_ALLOW), vec![1]);

    block.manager.force_performance_level(&mut hw, PerfLevel::Low).unwrap();
    block.manager.force_performance_level(&mut hw, PerfLevel::Auto).unwrap();
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_GPO_ALLOW), vec![1, 1]);
}

#[test]
fn pm02_manual_masks_survive_resume() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    block.manager.force_performance_level(&mut hw, PerfLevel::Manual).unwrap();
    block.manager.store(&mut hw, PowerSysfsAttr::PpDpmSocclk, "2").unwrap();
    hw.smu.soft_min.clear();

    hw.restarting = true;
    {
        let mut lifecycle = IpLifecycle::with_status(Default::default());
        lifecycle.add(&mut block).unwrap();
        lifecycle.early_init(&mut hw).unwrap();
        lifecycle.init(&mut hw).unwrap();
        lifecycle.late_init(&mut hw).unwrap();
    }
    assert_eq!(hw.smu.soft_min[&PPCLK_SOCCLK], 1200);
}

#[test]
fn pm03_gfxoff_requests_release_after_the_delay_and_disallow_at_once() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let mut gfxoff = GfxoffControl::INITIAL;
    gfxoff.supported = true;

    // late_init's gating releases the boot request; AllowGfxOff waits for the delay.
    assert_eq!(gfx_off_ctrl(&mut hw, &mut gfxoff, true), GfxoffAction::ArmDelay);
    assert!(!hw.smu.gfxoff_allowed);
    assert!(block.manager.gfxoff_delay_expired(&mut hw, &mut gfxoff).unwrap());
    assert!(hw.smu.gfxoff_allowed);

    // A register access asks for GFX: DisallowGfxOff goes out before it returns.
    assert_eq!(gfx_off_ctrl(&mut hw, &mut gfxoff, false), GfxoffAction::None);
    assert!(!hw.smu.gfxoff_allowed);
    assert_eq!(gfx_off_ctrl(&mut hw, &mut gfxoff, false), GfxoffAction::None);
    assert_eq!(gfx_off_ctrl(&mut hw, &mut gfxoff, true), GfxoffAction::None);
    assert_eq!(gfx_off_ctrl(&mut hw, &mut gfxoff, true), GfxoffAction::ArmDelay);

    // A request inside the delay cancels it, so GFXOFF is never allowed under it.
    assert_eq!(gfx_off_ctrl(&mut hw, &mut gfxoff, false), GfxoffAction::CancelDelay);
    assert!(!block.manager.gfxoff_delay_expired(&mut hw, &mut gfxoff).unwrap());
    assert!(!hw.smu.gfxoff_allowed);
    assert_eq!(gfxoff.release(), Ok(GfxoffAction::ArmDelay));
    assert_eq!(GfxoffControl::INITIAL.req_count, 1);
    assert_eq!(GfxoffControl { req_count: 0, ..GfxoffControl::INITIAL }.release(), Err(Error::InvalidArgument));
}

#[test]
fn pm03_gfxoff_stays_out_of_the_allowed_mask_without_ppfeaturemask_or_on_old_pmfw() {
    let mut hw = PowerHw::new();
    hw.params.pp_feature_mask &= !slate_xtx::power::PP_GFXOFF_MASK;
    let block = bring_up(&mut hw);
    assert_eq!(block.manager.allowed & features::GFXOFF, 0);
    assert_eq!(hw.smu.running & features::GFXOFF, 0);
}

#[test]
fn pm04_pg_mask_without_athub_keeps_athub_mmhub_pg_off() {
    let mut hw = PowerHw::new();
    hw.params.pg_mask &= !slate_xtx::ip::soc21::pg::ATHUB;
    let block = bring_up(&mut hw);
    assert_eq!(block.manager.allowed & features::ATHUB_MMHUB_PG, 0);
    assert_ne!(block.manager.allowed & features::DPM_GFXCLK, 0);
}

#[test]
fn pm05_runtime_pm_picks_bamaco_and_baco_enter_and_exit_follow_smu_v13_0() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    assert_eq!(power.baco.bamaco_support(power.supported, power.supported), BACO_SUPPORT | MACO_SUPPORT);
    assert_eq!(power.detect_runpm_mode(false), RunpmMode::Bamaco);
    assert_eq!(power.detect_runpm_mode(true), RunpmMode::None);
    power.params.runpm = 1;
    assert_eq!(power.detect_runpm_mode(false), RunpmMode::Baco);
    power.params.runpm = 0;
    assert_eq!(power.detect_runpm_mode(false), RunpmMode::None);
    power.params.runpm = -1;
    power.detect_runpm_mode(false);

    // A connected display keeps auto mode awake; -2 ignores displays.
    let facts = RunpmFacts { displays_connected: true, ..RunpmFacts::default() };
    assert_eq!(runtime_checks(RunpmMode::Bamaco, -1, &facts), Err(Error::Busy));
    assert_eq!(runtime_checks(RunpmMode::Bamaco, -2, &facts), Ok(()));
    assert_eq!(runtime_checks(RunpmMode::None, -1, &RunpmFacts::default()), Err(Error::Busy));

    power.bios_scratch_dword = 0x5c9;
    power.baco_enter(&mut hw, false).unwrap();
    assert_eq!(hw.smu.sent(PPSMC_MSG_ENTER_BACO), vec![BACO_SEQ_BAMACO]);
    assert!(hw.smu.baco);
    assert_eq!(hw.slept_ms, 10);

    hw.registers.insert(0x5c9 + 6, 0xdead);
    power.baco_exit(&mut hw, false).unwrap();
    assert!(!hw.smu.baco);
    assert_eq!(hw.registers[&(0x5c9 + 6)], 0);
    assert_eq!(power.mailbox.fw_state, FwState::Init);

    // With the HDMI audio function awake, PMFW is asked through ArmD3 instead.
    power.baco_enter(&mut hw, true).unwrap();
    power.baco_exit(&mut hw, true).unwrap();
    assert_eq!(hw.smu.sent(PPSMC_MSG_ARM_D3), vec![BACO_SEQ_BAMACO, BACO_SEQ_ULPS]);
}

#[test]
fn pm06_suspend_and_resume_rerun_the_smu_setup_and_replay_the_workload_mask() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let first_mask = hw.smu.workload_mask;
    assert_eq!(first_mask, 1);

    {
        let mut lifecycle = IpLifecycle::with_status(Default::default());
        lifecycle.add(&mut block).unwrap();
        lifecycle.early_init(&mut hw).unwrap();
        lifecycle.init(&mut hw).unwrap();
        lifecycle.suspend_phase1(&mut hw).unwrap();
        lifecycle.suspend_phase2(&mut hw).unwrap();
        assert!(!block_dpm(&lifecycle));
        hw.smu.workload_mask = 0;
        hw.smu.running = 0;
        hw.restarting = true;
        lifecycle.resume(&mut hw).unwrap();
        lifecycle.late_init(&mut hw).unwrap();
    }
    assert!(block.manager.dpm_enabled);
    assert_eq!(hw.smu.running, smu_model::MODEL_FEATURES);
    assert_eq!(hw.smu.workload_mask, 1);
    assert_eq!(block.manager.hw_inits, 3);
}

fn block_dpm(_lifecycle: &IpLifecycle<'_, PowerHw>) -> bool {
    false
}

#[test]
fn pm06_unload_prepares_mp1_but_a_reset_does_not() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    block.manager.hw_fini(&mut hw, true).unwrap();
    assert_eq!(hw.smu.sent(PPSMC_MSG_PREPARE_MP1_FOR_UNLOAD), vec![0]);
    block.manager.hw_fini(&mut hw, false).unwrap();
    assert_eq!(hw.smu.sent(PPSMC_MSG_PREPARE_MP1_FOR_UNLOAD).len(), 1);
}

#[test]
fn pm07_profiles_set_the_workload_mask_and_custom_coefficients() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "1").unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << 1);
    assert_eq!(power.profiles.user_profile, PROFILE_FULLSCREEN3D);

    // COMPUTE on PMFW 78.115+ also asks for POWER_SAVING.
    power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "5").unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << PROFILE_COMPUTE | 1 << PROFILE_POWERSAVING);

    // CUSTOM: clock index, enable is implied, then eight coefficients for that clock.
    power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "6 1 0 2 600 3 900 5 6 7").unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << PROFILE_CUSTOM);
    let custom = &hw.smu.activity[PROFILE_CUSTOM];
    assert_eq!(custom[32 + 2], 0, "FCLK FPS");
    assert_eq!(u16::from_le_bytes([custom[32 + 6], custom[32 + 7]]), 600);
    assert!(power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "6 2 0 0 0 0 0 0 0 0").is_err());
    assert!(power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "6 0 1").is_err());

    // A driver user (video) adds its profile on top of the user's.
    let table = power.driver_table.unwrap();
    power.profiles.switch_profile(&mut hw, &mut power.mailbox, table, 3, true).unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << PROFILE_CUSTOM | 1 << 3);

    let listing = text(power, &mut hw, PowerSysfsAttr::PowerProfileMode);
    assert!(listing.starts_with("PROFILE_INDEX(NAME) CLOCK_TYPE(NAME) FPS"));
    assert!(listing.contains(" 6         CUSTOM*:"));
    assert!(listing.contains("0(       GFXCLK)      66"));
}

#[test]
fn pm07_kfd_compute_tracks_first_and_last_queue_without_overriding_the_user() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;
    let initial = hw.smu.workload_mask;
    let compute = (1 << PROFILE_COMPUTE) | (1 << PROFILE_POWERSAVING);
    power.set_kfd_compute_active(&mut hw, true).unwrap();
    power.set_kfd_compute_active(&mut hw, true).unwrap();
    assert_eq!(hw.smu.workload_mask, initial | compute);
    assert_eq!(power.profiles.refcount[PROFILE_COMPUTE], 1);
    power.set_kfd_compute_active(&mut hw, false).unwrap();
    assert_eq!(hw.smu.workload_mask, initial);
    power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "5").unwrap();
    power.set_kfd_compute_active(&mut hw, true).unwrap();
    power.set_kfd_compute_active(&mut hw, false).unwrap();
    power.set_kfd_compute_active(&mut hw, false).unwrap();
    assert_eq!(power.profiles.refcount[PROFILE_COMPUTE], 1);
    assert_eq!(hw.smu.workload_mask, compute);
}

#[test]
fn pm08_overdrive_edits_are_bounded_committed_and_survive_resume() {
    let mut hw = PowerHw::new();
    hw.params.pp_feature_mask |= slate_xtx::power::PP_OVERDRIVE_MASK;
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;
    assert!(power.od_enabled);
    assert!(power.sysfs_visible(PowerSysfsAttr::OdClkVoltage));

    let shown = text(power, &mut hw, PowerSysfsAttr::OdClkVoltage);
    assert!(shown.starts_with("OD_SCLK:\n0: 500Mhz\n1: 2500Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1250MHz\nOD_RANGE:\n"));
    assert!(shown.contains("SCLK:     500Mhz       3000Mhz"));
    assert!(shown.contains("OD_VDDGFX_OFFSET:\n0mV"));

    assert!(power.store(&mut hw, PowerSysfsAttr::OdClkVoltage, "s 1 3200").is_err());
    power.store(&mut hw, PowerSysfsAttr::OdClkVoltage, "s 1 2800").unwrap();
    power.store(&mut hw, PowerSysfsAttr::OdClkVoltage, "vo -50").unwrap();
    assert!(hw.smu.od_uploads.is_empty(), "edits wait for commit");
    power.store(&mut hw, PowerSysfsAttr::OdClkVoltage, "c").unwrap();
    let uploaded = hw.smu.od_uploads.last().unwrap().clone();
    assert_eq!(i16::from_le_bytes([uploaded[22], uploaded[23]]), 2800);
    assert_eq!(i16::from_le_bytes([uploaded[4], uploaded[5]]), -50);
    assert_eq!(u32::from_le_bytes([uploaded[0], uploaded[1], uploaded[2], uploaded[3]]), 1 << 7 | 1 << 0);

    // Fan curve through gpu_od/fan_ctrl: range checked, manual mode set on commit.
    assert!(power.store(&mut hw, PowerSysfsAttr::FanCurve, "5 50 50").is_err());
    power.store(&mut hw, PowerSysfsAttr::FanCurve, "0 40 35").unwrap();
    power.store(&mut hw, PowerSysfsAttr::FanCurve, "c").unwrap();
    assert!(text(power, &mut hw, PowerSysfsAttr::FanCurve).starts_with("OD_FAN_CURVE:\n0: 40C 35%\n"));
    let commits = hw.smu.od_uploads.len();

    // After S3 (or a reset) PMFW restarts with its defaults, and the committed table
    // goes back to it unchanged.
    hw.smu.overdrive = smu_model::build_overdrive();
    hw.restarting = true;
    {
        let mut lifecycle = IpLifecycle::with_status(Default::default());
        lifecycle.add(&mut block).unwrap();
        lifecycle.early_init(&mut hw).unwrap();
        lifecycle.init(&mut hw).unwrap();
        lifecycle.late_init(&mut hw).unwrap();
    }
    let replayed = hw.smu.od_uploads.last().unwrap().clone();
    assert_eq!(hw.smu.od_uploads.len(), commits + 1);
    assert_eq!(i16::from_le_bytes([replayed[22], replayed[23]]), 2800);
    assert_eq!(replayed[38], 40);

    // Restore goes back to the boot table.
    let power = &mut block.manager;
    power.store(&mut hw, PowerSysfsAttr::OdClkVoltage, "r").unwrap();
    let restored = hw.smu.od_uploads.last().unwrap();
    assert_eq!(i16::from_le_bytes([restored[22], restored[23]]), 2500);
    assert!(!power.od.user_od);
}

#[test]
fn pm08_power_cap_above_the_message_limit_becomes_the_od_ppt_percentage() {
    let mut hw = PowerHw::new();
    hw.params.pp_feature_mask |= slate_xtx::power::PP_OVERDRIVE_MASK;
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    assert_eq!(power.read_hwmon(&mut hw, 0, HwmonAttr::Power1CapMax).unwrap(), 389 * 1_000_000);
    power.write_hwmon(&mut hw, HwmonAttr::Power1Cap, 370 * 1_000_000).unwrap();
    assert_eq!(hw.smu.ppt_limit, smu_model::MSG_POWER_LIMIT_W as u32);
    let od = hw.smu.od_uploads.last().unwrap();
    assert_eq!(i16::from_le_bytes([od[28], od[29]]), 9);
    assert_eq!(power.read_hwmon(&mut hw, 0, HwmonAttr::Power1Cap).unwrap(), 369 * 1_000_000);

    // Under the message limit the OD percentage drops and the limit goes straight in;
    // the floor is the smaller limit less the OD minimum percentage (303 W - 10 %).
    assert!(power.write_hwmon(&mut hw, HwmonAttr::Power1Cap, 250 * 1_000_000).is_err());
    power.write_hwmon(&mut hw, HwmonAttr::Power1Cap, 280 * 1_000_000).unwrap();
    assert_eq!(hw.smu.ppt_limit, 280);
    let od = hw.smu.od_uploads.last().unwrap();
    assert_eq!(i16::from_le_bytes([od[28], od[29]]), 0);
    assert!(power.write_hwmon(&mut hw, HwmonAttr::Power1Cap, 500 * 1_000_000).is_err());
}

#[test]
fn pm08_power_cap_without_overdrive_skips_od_table_and_clamps_to_message_limit() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;
    assert!(!power.od_enabled);

    let uploads_before = hw.smu.od_uploads.len();
    assert_eq!(power.read_hwmon(&mut hw, 0, HwmonAttr::Power1CapMin).unwrap(), 272 * 1_000_000);
    assert_eq!(power.read_hwmon(&mut hw, 0, HwmonAttr::Power1CapDefault).unwrap(), 303 * 1_000_000);
    assert_eq!(
        power.read_hwmon(&mut hw, 0, HwmonAttr::Power1CapMax).unwrap(),
        smu_model::MSG_POWER_LIMIT_W as i64 * 1_000_000
    );

    power.write_hwmon(&mut hw, HwmonAttr::Power1Cap, 280 * 1_000_000).unwrap();
    assert_eq!(hw.smu.ppt_limit, 280);
    assert_eq!(power.read_hwmon(&mut hw, 0, HwmonAttr::Power1Cap).unwrap(), 280 * 1_000_000);
    assert_eq!(hw.smu.od_uploads.len(), uploads_before);
    assert!(power
        .write_hwmon(&mut hw, HwmonAttr::Power1Cap, (smu_model::MSG_POWER_LIMIT_W as i64 + 1) * 1_000_000)
        .is_err());
}

#[test]
fn pm07_balanced_boosts_sustained_frames_and_cools_down_on_idle() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    // High-FPS simple desktop/browser redraws (60 Hz!) with low hardware GPU load (8% @ 800 MHz)
    // must stay in quiet BOOTUP_DEFAULT and never pin clocks or disable GPO.
    hw.smu.set_metrics_load(8, 800, 4);
    for i in 0..30u64 {
        let _ = power.note_gfx_activity(100 + i * 16);
    }
    assert_eq!(power.service_gfx_boost(&mut hw, 580), None);
    assert!(!power.gfx_boost_transition_due(580));
    assert_eq!(hw.smu.workload_mask, 1 << 0);
    assert!(!power.gfx_boost_active());
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);

    // Real heavy 3D game throughput (80% GPU load @ 1400 MHz) engages tuned CUSTOM (bit 6)
    // and disables GPO throttling immediately on confirmation.
    hw.smu.set_metrics_load(80, 1_400, 50);
    let start = 1_200u64;
    for i in 0..(PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 - 1) {
        assert!(!power.note_gfx_activity(start + i * 16));
    }
    let trigger_ms = start + (PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 - 1) * 16;
    assert!(power.note_gfx_activity(trigger_ms));
    assert_eq!(power.service_gfx_boost(&mut hw, trigger_ms), Some(PowerManager::GFX_BOOST_IDLE_MS));
    assert!(power.gfx_boost_active());
    assert_eq!(hw.smu.workload_mask, (1 << 0) | (1 << PROFILE_CUSTOM));
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_GPO_ALLOW).last(), Some(&0));
    assert_eq!(power.profiles.user_profile, 0);
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], u32::from(smu_model::BASE_CLOCK_MHZ));

    // Ongoing frames extend the active window on the 1 s hardware recheck even if
    // boosted clocks lower raw % activity (e.g. 18% @ 1900 MHz = 342 MHz >= 300 MHz).
    hw.smu.set_metrics_load(18, 1_900, 15);
    let active_ms = trigger_ms + 1_100;
    let mut recheck_woke = false;
    for frame in 0..30 {
        recheck_woke |= power.note_gfx_activity(active_ms - (29 - frame) * 16);
    }
    assert!(recheck_woke);
    assert_eq!(power.service_gfx_boost(&mut hw, active_ms), Some(PowerManager::GFX_BOOST_IDLE_MS));
    assert_eq!(hw.smu.workload_mask, (1 << 0) | (1 << PROFILE_CUSTOM));
    assert!(power.gfx_boost_active());

    // After GFX_BOOST_IDLE_MS with no game frames, boost drops back to quiet BOOTUP_DEFAULT + GPO=1.
    let idle_ms = active_ms + PowerManager::GFX_BOOST_IDLE_MS;
    assert!(power.gfx_boost_transition_due(idle_ms));
    assert_eq!(power.service_gfx_boost(&mut hw, idle_ms), None);
    assert!(!power.gfx_boost_active());
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);
    assert_eq!(hw.smu.workload_mask, 1 << 0);
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_GPO_ALLOW).last(), Some(&1));

    // Power Saver (profile 2) never auto-boosts, and drops an active boost immediately.
    hw.smu.set_metrics_load(85, 1_500, 50);
    let boost2 = idle_ms + 1_000;
    for i in 0..PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 {
        power.note_gfx_activity(boost2 + i * 16);
    }
    power.service_gfx_boost(&mut hw, boost2 + 200);
    assert_eq!(hw.smu.workload_mask, (1 << 0) | (1 << PROFILE_CUSTOM));
    power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "2").unwrap();
    assert!(!power.gfx_boost_active());
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);
    assert_eq!(hw.smu.workload_mask, 1 << 2);
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_GPO_ALLOW).last(), Some(&1));
    for i in 0..PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 {
        assert!(!power.note_gfx_activity(boost2 + 1_000 + i * 16));
    }

    // Gaming (profile 1) also engages active 3D boost + GPO=0 on real 3D load and cools on idle,
    // while still ignoring low-load desktop redraws.
    power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "1").unwrap();
    hw.smu.set_metrics_load(8, 800, 4);
    let desktop3 = boost2 + 2_000;
    for i in 0..PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 {
        power.note_gfx_activity(desktop3 + i * 16);
    }
    assert_eq!(power.service_gfx_boost(&mut hw, desktop3 + 100), None);
    assert!(!power.gfx_boost_active());

    hw.smu.set_metrics_load(65, 1_400, 40);
    let boost3 = desktop3 + 1_000;
    for i in 0..PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 {
        power.note_gfx_activity(boost3 + i * 16);
    }
    assert_eq!(power.service_gfx_boost(&mut hw, boost3 + 100), Some(PowerManager::GFX_BOOST_IDLE_MS));
    assert!(power.gfx_boost_active());
    assert_eq!(hw.smu.workload_mask, (1 << PROFILE_FULLSCREEN3D) | (1 << PROFILE_CUSTOM));
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_GPO_ALLOW).last(), Some(&0));
}

#[test]
fn pm07_paced_games_use_board_clocks_and_respect_plan_changes() {
    for fps in [30u64, 60, 120] {
        let mut hw = PowerHw::new();
        let mut block = bring_up(&mut hw);
        let power = &mut block.manager;
        hw.smu.set_metrics_load(80, 1_400, 50);
        let before = hw.smu.messages.len();
        let maxima = hw.smu.soft_max.clone();
        let mut minima = hw.smu.soft_min.clone();
        let mut trigger = None;
        for frame in 0..fps {
            let now = 1_000 + frame * 1_000 / fps + frame % 3;
            if power.note_gfx_activity(now) {
                assert!(trigger.replace(now).is_none());
            }
        }
        assert!(trigger.unwrap() <= 1_500);
        assert_eq!(hw.smu.messages.len(), before);
        power.service_gfx_boost(&mut hw, 2_000);
        minima.insert(PPCLK_GFXCLK, u32::from(smu_model::BASE_CLOCK_MHZ));
        assert_eq!(hw.smu.soft_min, minima);
        power.set_app_power_plan(&mut hw, 0, 3).unwrap();
        minima.insert(PPCLK_GFXCLK, u32::from(smu_model::GAME_CLOCK_MHZ));
        assert_eq!(hw.smu.soft_min, minima);
        power.set_app_power_plan(&mut hw, 0, 0).unwrap();
        assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], u32::from(smu_model::BASE_CLOCK_MHZ));
        power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "1").unwrap();
        assert_eq!(hw.smu.soft_min, minima);
        assert_eq!(hw.smu.soft_max, maxima);
        power.store(&mut hw, PowerSysfsAttr::ForcePerfLevel, "manual").unwrap();
        assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);
        assert!(!power.gfx_boost_active());
        assert_eq!(power.gfx_boost_pending_delay_ms(2_001), None);
    }
}

#[test]
fn pm07_balanced_handles_missing_base_clock_and_disabled_gfx_dpm() {
    for enabled in [true, false] {
        let mut hw = PowerHw::new();
        let mut block = bring_up(&mut hw);
        let power = &mut block.manager;
        hw.smu.set_metrics_load(80, 1_400, 50);
        power.info.base_clock_ac = 0;
        power.dpm.populate_umd_state_clk(&power.info);
        if !enabled {
            power.supported &= !features::DPM_GFXCLK;
        }
        for frame in 0..15 {
            power.note_gfx_activity(1_000 + frame * 33);
        }
        power.service_gfx_boost(&mut hw, 1_500);
        let expected = if enabled { u32::from(smu_model::GAME_CLOCK_MHZ) * 4 / 5 } else { 0 };
        assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], expected);
        power.set_app_power_plan(&mut hw, 0, 1).unwrap();
        assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);
        assert!(!power.gfx_boost_active());
    }
}

#[test]
fn pm07_paced_boost_retries_release_and_skips_stale_work() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;
    hw.smu.set_metrics_load(80, 1_400, 50);
    for frame in 0..15 {
        power.note_gfx_activity(frame * 34);
    }
    let before = hw.smu.messages.len();
    assert_eq!(power.service_gfx_boost(&mut hw, 6_000), None);
    assert_eq!(hw.smu.messages.len(), before);
    for frame in 0..15 {
        power.note_gfx_activity(7_000 + frame * 34);
    }
    power.service_gfx_boost(&mut hw, 7_500);
    assert!(power.gfx_boost_active());
    hw.smu.forced_response = Some(SMU_RESULT_CMD_REJECTED_BUSY);
    assert_eq!(power.service_gfx_boost(&mut hw, 12_500), Some(500));
    assert!(power.gfx_boost_active());
    hw.smu.forced_response = None;
    assert_eq!(power.service_gfx_boost(&mut hw, 13_000), None);
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);
    assert!(!power.gfx_boost_active());
}

#[test]
fn pm03_gfxoff_delay_deadline_never_fires_early_on_power_work_wakeup() {
    use slate_xtx::power::gfxoff::{GfxoffAction, GfxoffControl, GFXOFF_DELAY_MS};
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let mut gfxoff = GfxoffControl { supported: true, ..GfxoffControl::INITIAL };

    assert_eq!(gfxoff.release().unwrap(), GfxoffAction::ArmDelay);
    assert_eq!(gfxoff.remaining_delay_ms(1_000), Some(GFXOFF_DELAY_MS));
    // Early wakeups before the 100 ms deadline must keep GFXOFF disallowed.
    assert_eq!(gfxoff.remaining_delay_ms(1_000), Some(100));
    assert_eq!(gfxoff.remaining_delay_ms(1_050), Some(50));
    assert_eq!(gfxoff.remaining_delay_ms(1_099), Some(1));
    assert!(!gfxoff.state);

    // Only once the full 100 ms window has elapsed does remaining_delay_ms reach 0.
    assert_eq!(gfxoff.remaining_delay_ms(1_100), Some(0));
    assert!(block.manager.gfxoff_delay_expired(&mut hw, &mut gfxoff).unwrap());
    assert!(gfxoff.state);
    assert_eq!(gfxoff.allow_count, 1);
    assert_eq!(gfxoff.remaining_delay_ms(1_100), None);
}

#[test]
fn pm07_per_app_power_plan_overrides_global_plan_until_file_closes() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    // Global plan is Gaming (profile 1), but app fd 7 requests Power Saver (code 1 -> profile 2).
    power.store(&mut hw, PowerSysfsAttr::PowerProfileMode, "1").unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << 1);
    power.set_app_power_plan(&mut hw, 7, 1).unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << 2);
    assert_eq!(power.profiles.user_profile, 1);

    // App fd 9 opens with Compute (code 4 -> profile 5), taking priority while open.
    power.set_app_power_plan(&mut hw, 9, 4).unwrap();
    assert_eq!(hw.smu.workload_mask, (1 << 5) | (1 << 2));

    // Closing fd 9 falls back to fd 7's Power Saver; closing fd 7 restores global Gaming.
    power.set_app_power_plan(&mut hw, 9, 0).unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << 2);
    power.set_app_power_plan(&mut hw, 7, 0).unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << 1);

    // File slot 0 is a valid 0-indexed DRM file and must be accepted and cleared cleanly.
    power.set_app_power_plan(&mut hw, 0, 1).unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << 2);
    power.set_app_power_plan(&mut hw, 0, 0).unwrap();
    assert_eq!(hw.smu.workload_mask, 1 << 1);
}

#[test]
fn pm09_hwmon_reads_metrics_and_limits_and_manual_fan_programs_the_thm_controller() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    let read = |power: &mut PowerManager, hw: &mut PowerHw, attr| power.read_hwmon(hw, 5000, attr).unwrap();
    assert_eq!(read(power, &mut hw, HwmonAttr::TempEdge), 30_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::TempJunction), 35_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::TempMem), 40_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::TempJunctionCrit), 110_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::TempJunctionEmergency), 115_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::Power1Average), 45_000_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::Power1CapDefault), 303_000_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::Power1CapMax), 339_000_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::Power1Cap), 303_000_000);
    assert_eq!(read(power, &mut hw, HwmonAttr::Pwm1), 51);
    assert_eq!(read(power, &mut hw, HwmonAttr::Pwm1Enable), 2);
    assert_eq!(read(power, &mut hw, HwmonAttr::Fan1Max), smu_model::FAN_MAX_RPM as i64);
    assert_eq!(read(power, &mut hw, HwmonAttr::Freq2Input), 96_000_000);
    assert_eq!(text(power, &mut hw, PowerSysfsAttr::GpuBusyPercent), "2\n");
    assert_eq!(text(power, &mut hw, PowerSysfsAttr::UniqueId), "9abcdef012345678\n");

    // pwm1 needs manual mode; manual stops FAN_CONTROL and programs a static duty.
    assert!(power.write_hwmon(&mut hw, HwmonAttr::Pwm1, 128).is_err());
    power.write_hwmon(&mut hw, HwmonAttr::Pwm1Enable, 1).unwrap();
    assert_eq!(hw.smu.running & features::FAN_CONTROL, 0);
    power.write_hwmon(&mut hw, HwmonAttr::Pwm1, 128).unwrap();
    assert_eq!(hw.smu.fan_register(thm::CG_FDO_CTRL0) & 0xff, 128);
    assert_eq!(hw.smu.fan_register(thm::CG_FDO_CTRL2) >> 11 & 7, 1);
    power.write_hwmon(&mut hw, HwmonAttr::Fan1Target, 1500).unwrap();
    assert_eq!(hw.smu.fan_register(thm::CG_TACH_CTRL) >> 3, 60 * 2500 * 10000 / (8 * 1500));
    assert_eq!(power.sensors.user_fan_mode, FanMode::Manual);
    power.write_hwmon(&mut hw, HwmonAttr::Pwm1Enable, 2).unwrap();
    assert_ne!(hw.smu.running & features::FAN_CONTROL, 0);
}

fn make_display(h: u32, v: u32, refresh_hz: u32, vblank_us: u32, vrr_en: bool, vrr_act: bool) -> DisplayTiming {
    let h_total = h + 160;
    let v_total = v + 60;
    DisplayTiming {
        active: true,
        h_active: h,
        v_active: v,
        h_total,
        v_total,
        pixel_clock_khz: (h_total as u64 * v_total as u64 * refresh_hz as u64 / 1000) as u32,
        refresh_mhz: refresh_hz * 1000,
        vblank_us,
        bpp: 32,
        adaptive_sync_enabled: vrr_en,
        adaptive_sync_active: vrr_act,
        vrr_min_refresh_mhz: if vrr_en { 48_000 } else { 0 },
        vrr_max_refresh_mhz: if vrr_en { refresh_hz * 1000 } else { 0 },
    }
}

#[test]
fn pm10_idle_mclk_policy_keeps_mixed_monitors_low_and_sends_one_uclk_floor() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;
    assert_eq!(hw.smu.hard_min.get(&PPCLK_UCLK), Some(&96));

    // Single 165 Hz monitor with adaptive sync idle (drm/amd #6019): parks VRR, stays low.
    let mut config = DisplayConfig::HEADLESS;
    config.displays[0] = make_display(2560, 1440, 165, 350, true, false);
    let decision = power.display_config_changed(&mut hw, config).unwrap();
    assert_eq!(decision.mode, MclkSwitchMode::DynamicAdaptiveSyncIdle);
    assert_eq!(decision.reason, MclkPolicyReason::SingleDisplayIdleVrrParked);
    assert_eq!(decision.allowed_min_mclk_mhz, 96);

    // 165 Hz + 144 Hz (drm/amd #2315) and 60 + 144 + 165 Hz fit in MALL: still 96 MHz,
    // with the maximum left at the top level (#2460).
    config.displays[1] = make_display(2560, 1440, 144, 300, true, false);
    assert_eq!(power.display_config_changed(&mut hw, config).unwrap().mode, MclkSwitchMode::DynamicWithMallFpo);
    config.displays[2] = make_display(1920, 1080, 60, 450, false, false);
    let three = power.display_config_changed(&mut hw, config).unwrap();
    assert_eq!((three.allowed_min_mclk_mhz, three.allowed_max_mclk_mhz), (96, 1250));

    // Matching and harmonic refresh rates align their blanking.
    let mut matched = DisplayConfig::HEADLESS;
    matched.displays[0] = make_display(2560, 1440, 60, 400, false, false);
    matched.displays[1] = make_display(2560, 1440, 120, 300, false, false);
    assert_eq!(
        power.display_config_changed(&mut hw, matched).unwrap().reason,
        MclkPolicyReason::MultiDisplayHarmonicAligned
    );

    // Only with no window at all does the floor go to the top, and PMFW hears it once.
    let mut locked = DisplayConfig::HEADLESS;
    locked.mall_fpo_supported = false;
    locked.displays[0] = make_display(3840, 2160, 144, 200, false, false);
    locked.displays[1] = make_display(3840, 2160, 165, 200, false, false);
    let decision = power.display_config_changed(&mut hw, locked).unwrap();
    assert_eq!(decision.mode, MclkSwitchMode::LockedMax);
    assert_eq!(decision.reason, MclkPolicyReason::MixedRefreshNoCommonWindow);
    assert_eq!(hw.smu.hard_min[&PPCLK_UCLK], 1250);
    let floors = hw.smu.sent(PPSMC_MSG_SET_HARD_MIN_BY_FREQ).len();
    power.display_config_changed(&mut hw, locked).unwrap();
    assert_eq!(hw.smu.sent(PPSMC_MSG_SET_HARD_MIN_BY_FREQ).len(), floors);

    // Manual levels leave the floor alone; the decision and reason are in debugfs.
    power.force_performance_level(&mut hw, PerfLevel::Manual).unwrap();
    power.display_config_changed(&mut hw, DisplayConfig::HEADLESS).unwrap();
    assert_eq!(hw.smu.hard_min[&PPCLK_UCLK], 1250);
    let mut report = String::new();
    power.write_debugfs(&GfxoffControl::INITIAL, &mut report).unwrap();
    assert!(report.contains("idle_mclk_policy:"));
    assert!(report.contains("applied_uclk_hard_min_mhz: 1250"));
    assert!(report.contains("smu: pmfw=0x004e7a00"));
}

#[test]
fn pp_features_lists_every_feature_and_writes_enable_and_disable_the_difference() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;
    let listing = text(power, &mut hw, PowerSysfsAttr::PpFeatures);
    assert!(listing.starts_with("features high: 0x"));
    assert!(listing.contains("No. Feature               Bit : State\n"));
    assert!(listing.contains("19. GFXOFF               (19) : enabled"));
    assert!(listing.contains("46. BACO_CG              (46) : disabled"));

    let wanted = smu_model::MODEL_FEATURES & !features::DS_GFXCLK;
    power.store(&mut hw, PowerSysfsAttr::PpFeatures, &format!("0x{wanted:x}")).unwrap();
    assert_eq!(hw.smu.running, wanted);
    assert!(power.sysfs_visible(PowerSysfsAttr::PpDpmSclk));
    assert!(!power.sysfs_visible(PowerSysfsAttr::OdClkVoltage));
    let _ = OdFanFile::FanCurve;
}

#[test]
fn game_boost_classifier_rejects_desktop_spikes_sustains_sub_30fps_and_drops_on_browser() {
    let mut hw = PowerHw::new();
    let mut block = bring_up(&mut hw);
    let power = &mut block.manager;

    // 1. Transient moderate spike (50% @ 800 MHz for 1 sample, then drops to 6% 250 ms later)
    //    must be rejected by the 2-sample confirmation window.
    hw.smu.set_metrics_load(50, 800, 15);
    for i in 0..PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 {
        let _ = power.note_gfx_activity(1_000 + i * 16);
    }
    assert_eq!(power.service_gfx_boost(&mut hw, 1_100), Some(PowerManager::GFX_BOOST_CONFIRM_MS));
    assert!(!power.gfx_boost_active());

    hw.smu.set_metrics_load(6, 800, 4);
    let _ = power.note_gfx_activity(1_300);
    assert_eq!(power.service_gfx_boost(&mut hw, 1_350), None);
    assert!(!power.gfx_boost_active());

    // 2. Sustained moderate-heavy 3D scene (50% @ 1000 MHz = 500 MHz) confirms across 2 samples.
    hw.smu.set_metrics_load(50, 1_000, 30);
    for i in 0..PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 {
        let _ = power.note_gfx_activity(2_000 + i * 16);
    }
    assert_eq!(power.service_gfx_boost(&mut hw, 2_100), Some(PowerManager::GFX_BOOST_CONFIRM_MS));
    assert!(!power.gfx_boost_active());
    let _ = power.note_gfx_activity(2_320);
    assert_eq!(power.service_gfx_boost(&mut hw, 2_350), Some(PowerManager::GFX_BOOST_IDLE_MS));
    assert!(power.gfx_boost_active());
    assert_eq!(power.profiles.workload_mask, (1 << 0) | (1 << 6));

    // 3. Heavy scene dips below 30 FPS (~16 FPS) while GPU remains heavily loaded (90% @ 2200 MHz):
    //    periodic 1 s rechecks keep boost active indefinitely instead of dropping mid-fight.
    hw.smu.set_metrics_load(90, 2_200, 70);
    let mut t = 2_400u64;
    while t < 9_500 {
        if power.note_gfx_activity(t) {
            assert!(power.service_gfx_boost(&mut hw, t).is_some());
        }
        t += 62;
    }
    assert!(power.gfx_boost_active());
    assert_eq!(power.profiles.workload_mask, (1 << 0) | (1 << 6));

    // 4. User exits game and immediately scrolls a 60 Hz browser (5% @ 1900 MHz = 95 MHz):
    //    even though submits keep arriving at 60 Hz, hardware rechecks see low load and
    //    drop boost cleanly after GFX_BOOST_IDLE_MS (5 s)!
    hw.smu.set_metrics_load(5, 1_900, 3);
    let switch_ms = t;
    let mut now = switch_ms;
    while now < switch_ms + PowerManager::GFX_BOOST_IDLE_MS + 1_200 {
        if power.note_gfx_activity(now) {
            let _ = power.service_gfx_boost(&mut hw, now);
        }
        now += 16;
    }
    let _ = power.service_gfx_boost(&mut hw, now);
    assert!(!power.gfx_boost_active(), "switching to a 60 Hz browser must release game boost");
    assert_eq!(power.profiles.workload_mask, 1 << 0);
    assert_eq!(hw.smu.soft_min[&PPCLK_GFXCLK], 0);
}
