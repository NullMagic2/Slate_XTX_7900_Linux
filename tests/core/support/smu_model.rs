//! Module: tests::core::support::smu_model
//! Purpose: an SMU 13.0.0 PMFW model for the unit suites: the message mailbox, the
//! driver-table transfers (combo pptable, metrics, OverDrive, activity monitor), feature
//! masks, DPM levels, BACO, the RSMU firmware flags and the THM fan registers.
//! Created: 2026-12-09
//! Architecture: tests/core/power.rs drives power against it directly; tests/core/device.rs
//! routes MP1, RSMU and THM registers of its bridge double through it, so a full probe
//! brings the SMU block up. Tables live in the caller's VRAM through ModelVram.

#![allow(dead_code)]

use std::collections::HashMap;

use slate_xtx::device::discovery::IpMap;
use slate_xtx::ip::smu13::*;
use slate_xtx::power::tables::{combo, sku, COMBO_PPTABLE_BYTES, METRICS_TABLE_BYTES, OVERDRIVE_TABLE_BYTES};
use slate_xtx::power::tables::{ACTIVITY_MONITOR_TABLE_BYTES, BOARD_TABLE_BYTES, PPTABLE_BYTES};
use slate_xtx::regs::mp1_13_0_0 as mp1;
use slate_xtx::regs::nbio_4_3_0 as nbio;
use slate_xtx::regs::thm_13_0_2 as thm;
use slate_xtx::regs::{resolve, Reg};

/// PMFW 78.122.0 and the interface it reports.
pub const MODEL_PMFW_VERSION: u32 = 0x004e_7a00;
/// The features the model's SKU runs once enabled (everything a 7900 XTX runs).
pub const MODEL_FEATURES: u64 = features::DPM_GFXCLK
    | features::DPM_GFX_POWER_OPTIMIZER
    | features::DPM_UCLK
    | features::DPM_FCLK
    | features::DPM_SOCCLK
    | features::DPM_MP0CLK
    | features::DPM_LINK
    | features::DPM_DCN
    | features::DS_GFXCLK
    | features::DS_SOCCLK
    | features::DS_FCLK
    | features::DS_LCLK
    | features::DS_UCLK
    | features::GFX_ULV
    | features::GFXOFF
    | features::BACO
    | features::MM_DPM
    | features::THROTTLERS
    | features::FW_CTF
    | features::FAN_CONTROL
    | features::DS_VCN
    | features::ATHUB_MMHUB_PG;

/// DPM levels per PPCLK (MHz); GFX is fine grained.
pub const GFX_LEVELS: [u32; 2] = [500, 2526];
pub const UCLK_LEVELS: [u32; 4] = [96, 456, 772, 1250];
pub const FCLK_LEVELS: [u32; 4] = [400, 1200, 1700, 1900];
pub const SOC_LEVELS: [u32; 3] = [500, 960, 1200];
pub const VCLK_LEVELS: [u32; 2] = [500, 1800];
pub const DCLK_LEVELS: [u32; 2] = [500, 1600];
pub const DCEF_LEVELS: [u32; 2] = [600, 1200];

/// The SKU values the model's combo table carries.
pub const SOFTWARE_SHUTDOWN_TEMP: u16 = 118;
pub const SOCKET_POWER_LIMIT_W: u16 = 303;
pub const MSG_POWER_LIMIT_W: u16 = 339;
pub const OD_POWER_PERCENT_MAX: u32 = 15;
pub const OD_POWER_PERCENT_MIN: u32 = 10;
pub const GAME_CLOCK_MHZ: u16 = 2300;
pub const BASE_CLOCK_MHZ: u16 = 1900;
pub const FAN_MAX_RPM: u16 = 3300;
pub const TEMP_LIMITS: [u16; 3] = [100, 110, 108];
/// OverDrive limits: GFX FMIN/FMAX, UCLK FMIN/FMAX, fan curve ranges.
pub const OD_GFX_RANGE: (i16, i16) = (500, 3000);
pub const OD_UCLK_RANGE: (u16, u16) = (97, 1500);
pub const OD_VOLTAGE_RANGE: (i16, i16) = (-450, 0);
pub const OD_FAN_TEMP_RANGE: (u8, u8) = (25, 100);
pub const OD_FAN_PWM_RANGE: (u8, u8) = (15, 100);

/// Where the model keeps table bytes: the test's VRAM.
pub trait ModelVram {
    fn vram_start(&self) -> u64;
    fn load(&self, offset: u64, length: usize) -> Vec<u8>;
    fn store(&mut self, offset: u64, bytes: &[u8]);
}

pub struct SmuModel {
    reg53: u32,
    reg54: u32,
    reg66: u32,
    reg75: u32,
    reg82: u32,
    reg90: u32,
    rsmu_index: u32,
    rsmu_data: u32,
    fdo0: u32,
    fdo1: u32,
    fdo2: u32,
    tach: u32,
    pub registers: HashMap<u32, u32>,
    pub index_value: u32,
    pub response: u32,
    pub argument: u32,
    /// Every message with its parameter, in order.
    pub messages: Vec<(u32, u32)>,
    pub debug_messages: Vec<(u32, u32)>,
    pub fw_flags: u32,
    pub allowed: u64,
    pub running: u64,
    pub driver_table: u64,
    pub combo: Vec<u8>,
    pub pptable_received: Option<Vec<u8>>,
    pub metrics: Vec<u8>,
    pub overdrive: Vec<u8>,
    pub od_uploads: Vec<Vec<u8>>,
    pub activity: Vec<Vec<u8>>,
    pub workload_mask: u32,
    pub ppt_limit: u32,
    pub soft_min: HashMap<u32, u32>,
    pub soft_max: HashMap<u32, u32>,
    pub hard_min: HashMap<u32, u32>,
    pub gfxoff_allowed: bool,
    pub vcn_powered: [bool; 2],
    pub jpeg_powered: bool,
    pub baco: bool,
    pub power_source: u32,
    /// Answer every message with this code instead of OK (0 = silent, never answer).
    pub forced_response: Option<u32>,
    pub hung: bool,
}

impl SmuModel {
    pub fn new(map: &IpMap) -> SmuModel {
        let dword = |reg: Reg| resolve(map, reg, 0).unwrap();

        SmuModel {
            reg53: dword(mp1::MP1_SMN_C2PMSG_53),
            reg54: dword(mp1::MP1_SMN_C2PMSG_54),
            reg66: dword(mp1::MP1_SMN_C2PMSG_66),
            reg75: dword(mp1::MP1_SMN_C2PMSG_75),
            reg82: dword(mp1::MP1_SMN_C2PMSG_82),
            reg90: dword(mp1::MP1_SMN_C2PMSG_90),
            rsmu_index: dword(nbio::BIF_BX_PF0_RSMU_INDEX),
            rsmu_data: dword(nbio::BIF_BX_PF0_RSMU_DATA),
            fdo0: dword(thm::CG_FDO_CTRL0),
            fdo1: dword(thm::CG_FDO_CTRL1),
            fdo2: dword(thm::CG_FDO_CTRL2),
            tach: dword(thm::CG_TACH_CTRL),
            registers: HashMap::from([(dword(thm::CG_FDO_CTRL1), 0xff)]),
            index_value: 0,
            response: SMU_RESULT_NONE,
            argument: 0,
            messages: Vec::new(),
            debug_messages: Vec::new(),
            fw_flags: MP1_FIRMWARE_FLAGS_INTERRUPTS_ENABLED,
            allowed: 0,
            running: 0,
            driver_table: 0,
            combo: build_combo_table(),
            pptable_received: None,
            metrics: build_metrics(),
            overdrive: build_overdrive(),
            od_uploads: Vec::new(),
            activity: (0..8).map(|workload| build_activity(workload as u8)).collect(),
            workload_mask: 0,
            ppt_limit: SOCKET_POWER_LIMIT_W as u32,
            soft_min: HashMap::new(),
            soft_max: HashMap::new(),
            hard_min: HashMap::new(),
            gfxoff_allowed: false,
            vcn_powered: [false; 2],
            jpeg_powered: false,
            baco: false,
            power_source: 0,
            forced_response: None,
            hung: false,
        }
    }

    /// Updates simulated hardware GPU/memory activity and pre-deep-sleep GFXCLK (MHz)
    /// in the SMU metrics table (`AVG_GFXCLK_PRE_DS`, `AVG_GFX_ACTIVITY`, `AVG_UCLK_ACTIVITY`).
    pub fn set_metrics_load(&mut self, gfx_activity: u16, gfxclk_pre_ds: u16, uclk_activity: u16) {
        put16(&mut self.metrics, 54, gfxclk_pre_ds);
        put16(&mut self.metrics, 104, gfx_activity);
        put16(&mut self.metrics, 106, uclk_activity);
    }

    fn owns(&self, dword: u32) -> bool {
        [
            self.reg53,
            self.reg54,
            self.reg66,
            self.reg75,
            self.reg82,
            self.reg90,
            self.rsmu_index,
            self.rsmu_data,
            self.fdo0,
            self.fdo1,
            self.fdo2,
            self.tach,
        ]
        .contains(&dword)
    }

    /// The value of a register the model owns, or None.
    pub fn read(&mut self, dword: u32) -> Option<u32> {
        if !self.owns(dword) {
            return None;
        }
        Some(if dword == self.reg90 {
            self.response
        } else if dword == self.reg82 {
            self.argument
        } else if dword == self.rsmu_index {
            self.index_value
        } else if dword == self.rsmu_data {
            if self.index_value == SMN_MP1_FIRMWARE_FLAGS {
                self.fw_flags
            } else {
                0
            }
        } else {
            *self.registers.get(&dword).unwrap_or(&0)
        })
    }

    /// Takes a register write the model owns; a message write runs the message.
    pub fn write(&mut self, dword: u32, value: u32, vram: &mut dyn ModelVram) -> bool {
        if !self.owns(dword) {
            return false;
        }
        if dword == self.reg90 {
            self.response = value;
        } else if dword == self.reg82 {
            self.argument = value;
        } else if dword == self.rsmu_index {
            self.index_value = value;
        } else if dword == self.reg66 {
            self.run(value, vram);
        } else if dword == self.reg75 {
            let param = *self.registers.get(&self.reg53).unwrap_or(&0);
            self.debug_messages.push((value, param));
        } else {
            self.registers.insert(dword, value);
        }
        true
    }

    fn table_offset(&self, vram: &dyn ModelVram) -> u64 {
        self.driver_table - vram.vram_start()
    }

    fn levels(clk: u32) -> &'static [u32] {
        match clk {
            PPCLK_GFXCLK => &GFX_LEVELS,
            PPCLK_UCLK => &UCLK_LEVELS,
            PPCLK_FCLK => &FCLK_LEVELS,
            PPCLK_SOCCLK => &SOC_LEVELS,
            PPCLK_VCLK_0 | PPCLK_VCLK_1 => &VCLK_LEVELS,
            PPCLK_DCLK_0 | PPCLK_DCLK_1 => &DCLK_LEVELS,
            PPCLK_DCFCLK => &DCEF_LEVELS,
            _ => &[],
        }
    }

    fn run(&mut self, msg: u32, vram: &mut dyn ModelVram) {
        let param = self.argument;
        self.messages.push((msg, param));
        if self.hung {
            return;
        }
        if let Some(code) = self.forced_response {
            self.response = code;
            return;
        }

        let mut reply = 0;
        let mut code = SMU_RESULT_OK;
        match msg {
            PPSMC_MSG_TEST_MESSAGE => reply = param + 1,
            PPSMC_MSG_GET_SMU_VERSION => reply = MODEL_PMFW_VERSION,
            PPSMC_MSG_GET_DRIVER_IF_VERSION => reply = DRIVER_IF_VERSION,
            PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_LOW => self.allowed = (self.allowed & !0xffff_ffff) | param as u64,
            PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_HIGH => {
                self.allowed = (self.allowed & 0xffff_ffff) | (param as u64) << 32
            }
            PPSMC_MSG_ENABLE_ALL_SMU_FEATURES => self.running = MODEL_FEATURES & self.allowed,
            PPSMC_MSG_DISABLE_ALL_SMU_FEATURES => self.running = 0,
            PPSMC_MSG_ENABLE_SMU_FEATURES_LOW => self.running |= param as u64 & MODEL_FEATURES,
            PPSMC_MSG_ENABLE_SMU_FEATURES_HIGH => self.running |= (param as u64) << 32 & MODEL_FEATURES,
            PPSMC_MSG_DISABLE_SMU_FEATURES_LOW => self.running &= !(param as u64),
            PPSMC_MSG_DISABLE_SMU_FEATURES_HIGH => self.running &= !((param as u64) << 32),
            PPSMC_MSG_GET_RUNNING_SMU_FEATURES_LOW => reply = self.running as u32,
            PPSMC_MSG_GET_RUNNING_SMU_FEATURES_HIGH => reply = (self.running >> 32) as u32,
            PPSMC_MSG_SET_DRIVER_DRAM_ADDR_HIGH => {
                self.driver_table = (self.driver_table & 0xffff_ffff) | (param as u64) << 32
            }
            PPSMC_MSG_SET_DRIVER_DRAM_ADDR_LOW => self.driver_table = (self.driver_table & !0xffff_ffff) | param as u64,
            PPSMC_MSG_TRANSFER_TABLE_SMU2DRAM => code = self.copy_out(param, vram),
            PPSMC_MSG_TRANSFER_TABLE_DRAM2SMU => code = self.copy_in(param, vram),
            PPSMC_MSG_GET_DPM_FREQ_BY_INDEX => {
                let clk = param >> 16;
                let index = param & 0xffff;
                let levels = Self::levels(clk);
                reply = if index == DPM_LEVEL_COUNT_QUERY {
                    let fine = if clk == PPCLK_GFXCLK { DPM_FINE_GRAINED_FLAG } else { 0 };
                    levels.len() as u32 | fine
                } else {
                    *levels.get(index as usize).unwrap_or(&0)
                };
            }
            PPSMC_MSG_SET_SOFT_MIN_BY_FREQ => {
                self.soft_min.insert(param >> 16, param & 0xffff);
            }
            PPSMC_MSG_SET_SOFT_MAX_BY_FREQ => {
                self.soft_max.insert(param >> 16, param & 0xffff);
            }
            PPSMC_MSG_SET_HARD_MIN_BY_FREQ => {
                self.hard_min.insert(param >> 16, param & 0xffff);
            }
            PPSMC_MSG_SET_WORKLOAD_MASK => self.workload_mask = param,
            PPSMC_MSG_SET_PPT_LIMIT => self.ppt_limit = param,
            PPSMC_MSG_GET_PPT_LIMIT => reply = self.ppt_limit,
            PPSMC_MSG_ALLOW_GFX_OFF => self.gfxoff_allowed = true,
            PPSMC_MSG_DISALLOW_GFX_OFF => self.gfxoff_allowed = false,
            PPSMC_MSG_POWER_UP_VCN | PPSMC_MSG_POWER_DOWN_VCN => {
                if param & 0xffff != 0 {
                    code = SMU_RESULT_CMD_REJECTED_PREREQ;
                } else if let Some(slot) = self.vcn_powered.get_mut((param >> 16) as usize) {
                    *slot = msg == PPSMC_MSG_POWER_UP_VCN;
                }
            }
            PPSMC_MSG_POWER_UP_JPEG => self.jpeg_powered = true,
            PPSMC_MSG_POWER_DOWN_JPEG => self.jpeg_powered = false,
            PPSMC_MSG_ENTER_BACO => self.baco = true,
            PPSMC_MSG_EXIT_BACO => self.baco = false,
            PPSMC_MSG_NOTIFY_POWER_SOURCE => self.power_source = param,
            PPSMC_MSG_RUN_DC_BTC
            | PPSMC_MSG_OVERRIDE_PCIE_PARAMETERS
            | PPSMC_MSG_PREPARE_MP1_FOR_UNLOAD
            | PPSMC_MSG_SET_GPO_ALLOW
            | PPSMC_MSG_ARM_D3
            | PPSMC_MSG_REENABLE_AC_DC_INTERRUPT => {}
            _ => code = SMU_RESULT_UNKNOWN_CMD,
        }

        self.argument = reply;
        self.response = code;
    }

    fn copy_out(&mut self, param: u32, vram: &mut dyn ModelVram) -> u32 {
        let offset = self.table_offset(vram);
        let table = param & 0xffff;
        let argument = (param >> 16) as usize;
        let bytes = match table {
            TABLE_COMBO_PPTABLE => self.combo.clone(),
            TABLE_SMU_METRICS => self.metrics.clone(),
            TABLE_OVERDRIVE => self.overdrive.clone(),
            TABLE_ACTIVITY_MONITOR_COEFF => match self.activity.get(argument) {
                Some(bytes) => bytes.clone(),
                None => return SMU_RESULT_FAILED,
            },
            _ => return SMU_RESULT_FAILED,
        };
        vram.store(offset, &bytes);
        SMU_RESULT_OK
    }

    fn copy_in(&mut self, param: u32, vram: &mut dyn ModelVram) -> u32 {
        let offset = self.table_offset(vram);
        let table = param & 0xffff;
        let argument = (param >> 16) as usize;
        match table {
            TABLE_PPTABLE => self.pptable_received = Some(vram.load(offset, PPTABLE_BYTES)),
            TABLE_OVERDRIVE => {
                let bytes = vram.load(offset, OVERDRIVE_TABLE_BYTES);
                self.od_uploads.push(bytes.clone());
                self.overdrive = bytes;
            }
            TABLE_ACTIVITY_MONITOR_COEFF => match self.activity.get_mut(argument) {
                Some(slot) => *slot = vram.load(offset, ACTIVITY_MONITOR_TABLE_BYTES),
                None => return SMU_RESULT_FAILED,
            },
            _ => return SMU_RESULT_FAILED,
        }
        SMU_RESULT_OK
    }

    /// The register value of one THM fan register.
    pub fn fan_register(&self, which: Reg) -> u32 {
        let dword = match which {
            reg if reg == thm::CG_FDO_CTRL0 => self.fdo0,
            reg if reg == thm::CG_FDO_CTRL2 => self.fdo2,
            reg if reg == thm::CG_TACH_CTRL => self.tach,
            _ => self.fdo1,
        };
        *self.registers.get(&dword).unwrap_or(&0)
    }

    /// Messages with this id, in order.
    pub fn sent(&self, msg: u32) -> Vec<u32> {
        self.messages.iter().filter(|(id, _)| *id == msg).map(|(_, param)| *param).collect()
    }
}

fn put16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// A combo powerplay table with the model's SKU values at the upstream offsets.
pub fn build_combo_table() -> Vec<u8> {
    let mut t = vec![0u8; COMBO_PPTABLE_BYTES];
    put16(&mut t, 0, COMBO_PPTABLE_BYTES as u16);
    t[combo::FORMAT_REVISION] = combo::FORMAT_REVISION_SMU13;
    put32(&mut t, combo::PLATFORM_CAPS, combo::CAP_BACO | combo::CAP_MACO);
    t[combo::THERMAL_CONTROLLER_TYPE] = 28;
    put16(&mut t, combo::SOFTWARE_SHUTDOWN_TEMP, SOFTWARE_SHUTDOWN_TEMP);
    put32(&mut t, combo::OD_MAX + 4 * combo::ODSETTING_POWERPERCENTAGE, OD_POWER_PERCENT_MAX);
    put32(&mut t, combo::OD_MIN + 4 * combo::ODSETTING_POWERPERCENTAGE, OD_POWER_PERCENT_MIN);

    let s = combo::SMC_PPTABLE;
    put32(&mut t, s + sku::FEATURES_TO_RUN, MODEL_FEATURES as u32);
    put32(&mut t, s + sku::FEATURES_TO_RUN + 4, (MODEL_FEATURES >> 32) as u32);
    put16(&mut t, s + sku::SOCKET_POWER_LIMIT_AC, SOCKET_POWER_LIMIT_W);
    put16(&mut t, s + sku::SOCKET_POWER_LIMIT_DC, SOCKET_POWER_LIMIT_W);
    for (index, limit) in TEMP_LIMITS.iter().enumerate() {
        let slot = [sku::TEMP_EDGE, sku::TEMP_HOTSPOT, sku::TEMP_MEM][index];
        put16(&mut t, s + sku::TEMPERATURE_LIMIT + 2 * slot, *limit);
    }
    for level in 0..3 {
        t[s + sku::PCIE_GEN_SPEED + level] = [0, 2, 3][level];
        t[s + sku::PCIE_LANE_COUNT + level] = [5, 6, 6][level];
        put16(&mut t, s + sku::LCLK_FREQ + 2 * level, [400, 600, 1000][level]);
    }
    put16(&mut t, s + sku::FAN_MAXIMUM_RPM, FAN_MAX_RPM);
    put16(&mut t, s + sku::FAN_ABNORMAL_TEMP_LIMIT_OFFSET, 10);
    put16(&mut t, s + sku::BASE_CLOCK_AC, BASE_CLOCK_MHZ);
    put16(&mut t, s + sku::GAME_CLOCK_AC, GAME_CLOCK_MHZ);
    put16(&mut t, s + sku::MSG_LIMIT_POWER_AC, MSG_POWER_LIMIT_W);
    put16(&mut t, s + sku::MSG_LIMIT_POWER_DC, MSG_POWER_LIMIT_W);

    let od_mask = 1 << 0 | 1 << 2 | 1 << 3 | 1 << 7 | 1 << 8 | 1 << 9;
    for (base, high) in [(s + sku::OD_LIMITS_MIN, false), (s + sku::OD_LIMITS_BASIC_MAX, true)] {
        let pick = |low: i32, high_value: i32| if high { high_value } else { low };
        put32(&mut t, base, od_mask);
        put16(&mut t, base + 4, pick(OD_VOLTAGE_RANGE.0 as i32, OD_VOLTAGE_RANGE.1 as i32) as u16);
        put16(&mut t, base + 10, pick(OD_GFX_RANGE.0 as i32, OD_GFX_RANGE.1 as i32) as u16);
        put16(&mut t, base + 12, pick(OD_GFX_RANGE.0 as i32, OD_GFX_RANGE.1 as i32) as u16);
        put16(&mut t, base + 14, pick(OD_UCLK_RANGE.0 as i32, OD_UCLK_RANGE.1 as i32) as u16);
        put16(&mut t, base + 16, pick(OD_UCLK_RANGE.0 as i32, OD_UCLK_RANGE.1 as i32) as u16);
        t[base + 22] = pick(OD_FAN_PWM_RANGE.0 as i32, OD_FAN_PWM_RANGE.1 as i32) as u8;
        t[base + 23] = pick(OD_FAN_TEMP_RANGE.0 as i32, OD_FAN_TEMP_RANGE.1 as i32) as u8;
        put16(&mut t, base + 24, pick(0, 100) as u16);
        put16(&mut t, base + 26, pick(500, 3300) as u16);
        put16(&mut t, base + 28, pick(500, 3300) as u16);
        put16(&mut t, base + 30, pick(25, 105) as u16);
        t[base + 32] = pick(0, 1) as u8;
        t[base + 33] = pick(25, 60) as u8;
    }
    t
}

/// A boot OverDrive table: limits at the SKU defaults, auto fan.
pub fn build_overdrive() -> Vec<u8> {
    let mut t = vec![0u8; OVERDRIVE_TABLE_BYTES];
    put16(&mut t, 20, 500);
    put16(&mut t, 22, 2500);
    put16(&mut t, 24, 97);
    put16(&mut t, 26, 1250);
    t[32..38].copy_from_slice(&[20, 30, 40, 60, 80, 100]);
    t[38..44].copy_from_slice(&[30, 40, 50, 60, 70, 80]);
    put16(&mut t, 44, 15);
    put16(&mut t, 46, 1500);
    put16(&mut t, 48, 2200);
    put16(&mut t, 50, 95);
    t[52] = 1;
    t[53] = 50;
    t
}

/// Metrics of an idle card: 30 C edge, 45 W, fan stopped, GFX in deep sleep.
pub fn build_metrics() -> Vec<u8> {
    let mut t = vec![0u8; METRICS_TABLE_BYTES];
    put32(&mut t, 4 * PPCLK_SOCCLK as usize, 960);
    put32(&mut t, 4 * PPCLK_UCLK as usize, 96);
    put32(&mut t, 4 * PPCLK_FCLK as usize, 400);
    put32(&mut t, 4 * PPCLK_DCFCLK as usize, 600);
    put16(&mut t, 54, 40);
    put16(&mut t, 56, 12);
    put16(&mut t, 62, 96);
    put16(&mut t, 64, 96);
    put16(&mut t, 84, 750);
    put16(&mut t, 104, 2);
    put16(&mut t, 106, 3);
    put16(&mut t, 116, 45);
    put16(&mut t, 120, 30);
    put16(&mut t, 122, 35);
    put16(&mut t, 128, 40);
    t[148] = 4;
    t[149] = 16;
    t[150] = 20;
    put16(&mut t, 152, 0);
    put32(&mut t, 236, 0x1234_5678);
    put32(&mut t, 240, 0x9abc_def0);
    t
}

/// One workload's activity monitor table with recognisable values.
pub fn build_activity(workload: u8) -> Vec<u8> {
    let mut t = vec![0u8; ACTIVITY_MONITOR_TABLE_BYTES];
    t[2] = 60 + workload;
    put16(&mut t, 6, 500 + workload as u16);
    put32(&mut t, 20, 1000 + workload as u32);
    t[34] = 30 + workload;
    t
}

/// A recognisable BoardTable for the VBIOS smc_dpm_info table.
pub fn build_board_table() -> [u8; BOARD_TABLE_BYTES] {
    let mut t = [0u8; BOARD_TABLE_BYTES];
    for (index, byte) in t.iter_mut().enumerate() {
        *byte = (index % 251) as u8;
    }
    t
}
