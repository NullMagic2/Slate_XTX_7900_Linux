//! Module: slate_xtx::power::tables
//! Purpose: the SMU 13.0.0 driver table and the PMFW tables that cross it: the combo
//! powerplay table, PPTable_t, metrics, OverDrive and the activity monitor.
//! Created: 2026-12-09
//! Ported from: smu_cmn.c smu_cmn_update_table and get_metrics_table, smu_v13_0_0_ppt.c,
//! smu13_driver_if_v13_0_0.h and smu_v13_0_0_pptable.h, Linux 7.4-rc6.
//! Architecture: every table goes through one 16 KiB kernel VRAM range the SMU block
//! reserves (upstream's driver_table). Fields are read by offset (taken with offsetof
//! over the packed upstream headers), so no table is copied whole onto the stack.

use crate::error::{Error, Result};
use crate::ip::smu13::{SmuMailbox, TABLE_COMBO_PPTABLE, TABLE_PPTABLE};
use crate::ip::Hardware;
use crate::submit::GpuMemory;

/// MP0_MP1_DATA_REGION_SIZE_COMBOPPTABLE, the largest table: the driver table size.
pub const DRIVER_TABLE_BYTES: u64 = 0x4000;
pub const DRIVER_TABLE_ALIGN: u64 = 4096;

/// sizeof the transferred tables (packed upstream structs).
pub const COMBO_PPTABLE_BYTES: usize = 4804;
pub const PPTABLE_BYTES: usize = 3972;
pub const METRICS_TABLE_BYTES: usize = 392;
pub const METRICS_BYTES: usize = 244;
pub const OVERDRIVE_TABLE_BYTES: usize = 140;
pub const ACTIVITY_MONITOR_TABLE_BYTES: usize = 124;
pub const BOARD_TABLE_BYTES: usize = 488;

/// struct smu_13_0_0_powerplay_table: header revision, caps and the embedded tables.
pub mod combo {
    pub const FORMAT_REVISION: usize = 2;
    pub const PLATFORM_CAPS: usize = 18;
    pub const THERMAL_CONTROLLER_TYPE: usize = 22;
    pub const SOFTWARE_SHUTDOWN_TEMP: usize = 29;
    pub const OVERDRIVE_TABLE: usize = 211;
    /// smu_13_0_0_overdrive_table max[] and min[] (u32 each).
    pub const OD_MAX: usize = OVERDRIVE_TABLE + 44;
    pub const OD_MIN: usize = OVERDRIVE_TABLE + 300;
    pub const SMC_PPTABLE: usize = 832;
    /// SMU_13_0_0_TABLE_FORMAT_REVISION; informational only, real PMFW tables report 20.
    pub const FORMAT_REVISION_SMU13: u8 = 15;
    /// SMU_13_0_0_ODSETTING_POWERPERCENTAGE.
    pub const ODSETTING_POWERPERCENTAGE: usize = 4;
    /// ulPlatformCaps bits.
    pub const CAP_HARDWAREDC: u32 = 0x4;
    pub const CAP_BACO: u32 = 0x8;
    pub const CAP_MACO: u32 = 0x10;
}

/// SkuTable_t, at offset 0 of PPTable_t.
pub mod sku {
    pub const FEATURES_TO_RUN: usize = 4;
    pub const SOCKET_POWER_LIMIT_AC: usize = 16;
    pub const SOCKET_POWER_LIMIT_DC: usize = 24;
    /// TemperatureLimit[TEMP_COUNT], degrees: TEMP_EDGE 0, TEMP_HOTSPOT 1, TEMP_MEM 4.
    pub const TEMPERATURE_LIMIT: usize = 50;
    pub const TEMP_EDGE: usize = 0;
    pub const TEMP_HOTSPOT: usize = 1;
    pub const TEMP_MEM: usize = 4;
    pub const PCIE_GEN_SPEED: usize = 1232;
    pub const PCIE_LANE_COUNT: usize = 1235;
    pub const LCLK_FREQ: usize = 1238;
    pub const FAN_MAXIMUM_RPM: usize = 1330;
    pub const MGPU_ACOUSTIC_LIMIT_RPM: usize = 1332;
    pub const FAN_ABNORMAL_TEMP_LIMIT_OFFSET: usize = 1412;
    /// DriverReportedClocks_t: BaseClockAc, GameClockAc.
    pub const BASE_CLOCK_AC: usize = 2780;
    pub const GAME_CLOCK_AC: usize = 2782;
    /// MsgLimits_t.Power[PPT0][AC] and [PPT0][DC].
    pub const MSG_LIMIT_POWER_AC: usize = 2808;
    pub const MSG_LIMIT_POWER_DC: usize = 2810;
    pub const OD_LIMITS_MIN: usize = 2928;
    pub const OD_LIMITS_BASIC_MAX: usize = 3016;
    /// BoardTable_t follows SkuTable_t in PPTable_t.
    pub const BOARD_TABLE: usize = 3484;
}

/// NUM_LINK_LEVELS: the PCIe DPM levels of the SkuTable.
pub const NUM_LINK_LEVELS: usize = 3;

/// OverDriveLimits_t, the bounds the OverDrive table is checked against.
pub mod od_limits {
    pub const FEATURE_CTRL_MASK: usize = 0;
    pub const VOLTAGE_OFFSET: usize = 4;
    pub const GFXCLK_FMIN: usize = 10;
    pub const GFXCLK_FMAX: usize = 12;
    pub const UCLK_FMIN: usize = 14;
    pub const UCLK_FMAX: usize = 16;
    pub const PPT: usize = 18;
    pub const FAN_PWM_POINTS: usize = 22;
    pub const FAN_TEMP_POINTS: usize = 23;
    pub const FAN_MINIMUM_PWM: usize = 24;
    pub const ACOUSTIC_TARGET: usize = 26;
    pub const ACOUSTIC_LIMIT: usize = 28;
    pub const FAN_TARGET_TEMPERATURE: usize = 30;
    pub const FAN_ZERO_RPM_ENABLE: usize = 32;
    pub const FAN_ZERO_RPM_STOP_TEMP: usize = 33;
    pub const BYTES: usize = 36;
}

/// Little-endian field reads over a byte slice.
pub fn le_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

pub fn le_i16(bytes: &[u8], offset: usize) -> i16 {
    le_u16(bytes, offset) as i16
}

pub fn le_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]])
}

/// One OverDriveLimits_t: the minimum or the basic maximum of every OD setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OdLimits {
    pub feature_ctrl_mask: u32,
    pub voltage_offset: i16,
    pub gfxclk_fmin: i16,
    pub gfxclk_fmax: i16,
    pub uclk_fmin: u16,
    pub uclk_fmax: u16,
    pub ppt: i16,
    pub fan_pwm_points: u8,
    pub fan_temp_points: u8,
    pub fan_minimum_pwm: u16,
    pub acoustic_target: u16,
    pub acoustic_limit: u16,
    pub fan_target_temperature: u16,
    pub fan_zero_rpm_enable: u8,
    pub fan_zero_rpm_stop_temp: u8,
}

impl OdLimits {
    pub const ZERO: OdLimits = OdLimits {
        feature_ctrl_mask: 0,
        voltage_offset: 0,
        gfxclk_fmin: 0,
        gfxclk_fmax: 0,
        uclk_fmin: 0,
        uclk_fmax: 0,
        ppt: 0,
        fan_pwm_points: 0,
        fan_temp_points: 0,
        fan_minimum_pwm: 0,
        acoustic_target: 0,
        acoustic_limit: 0,
        fan_target_temperature: 0,
        fan_zero_rpm_enable: 0,
        fan_zero_rpm_stop_temp: 0,
    };

    /// Decodes an OverDriveLimits_t.
    pub fn parse(bytes: &[u8]) -> OdLimits {
        OdLimits {
            feature_ctrl_mask: le_u32(bytes, od_limits::FEATURE_CTRL_MASK),
            voltage_offset: le_i16(bytes, od_limits::VOLTAGE_OFFSET),
            gfxclk_fmin: le_i16(bytes, od_limits::GFXCLK_FMIN),
            gfxclk_fmax: le_i16(bytes, od_limits::GFXCLK_FMAX),
            uclk_fmin: le_u16(bytes, od_limits::UCLK_FMIN),
            uclk_fmax: le_u16(bytes, od_limits::UCLK_FMAX),
            ppt: le_i16(bytes, od_limits::PPT),
            fan_pwm_points: bytes[od_limits::FAN_PWM_POINTS],
            fan_temp_points: bytes[od_limits::FAN_TEMP_POINTS],
            fan_minimum_pwm: le_u16(bytes, od_limits::FAN_MINIMUM_PWM),
            acoustic_target: le_u16(bytes, od_limits::ACOUSTIC_TARGET),
            acoustic_limit: le_u16(bytes, od_limits::ACOUSTIC_LIMIT),
            fan_target_temperature: le_u16(bytes, od_limits::FAN_TARGET_TEMPERATURE),
            fan_zero_rpm_enable: bytes[od_limits::FAN_ZERO_RPM_ENABLE],
            fan_zero_rpm_stop_temp: bytes[od_limits::FAN_ZERO_RPM_STOP_TEMP],
        }
    }
}

/// The parts of the PMFW powerplay table the power code uses (setup_pptable,
/// check_powerplay_table, init_ppt_limits and the SkuTable reads).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PptableInfo {
    pub platform_caps: u32,
    pub thermal_controller_type: u8,
    pub software_shutdown_temp: u16,
    pub od_power_percent_max: u32,
    pub od_power_percent_min: u32,
    pub features_to_run: u64,
    /// SocketPowerLimitAc/Dc[PPT0] and MsgLimits.Power[PPT0][AC/DC], watts.
    pub socket_power_limit: [u16; 2],
    pub msg_power_limit: [u16; 2],
    pub base_clock_ac: u16,
    pub game_clock_ac: u16,
    pub od_min: OdLimits,
    pub od_max: OdLimits,
    pub pcie_gen: [u8; NUM_LINK_LEVELS],
    pub pcie_lane: [u8; NUM_LINK_LEVELS],
    pub lclk_mhz: [u16; NUM_LINK_LEVELS],
    pub fan_maximum_rpm: u16,
    pub mgpu_acoustic_limit_rpm: u16,
    /// SkuTable.FanAbnormalTempLimitOffset: int16_t, negative to lower the limit.
    pub fan_abnormal_offset: i16,
    /// TemperatureLimit for edge, hotspot and memory, degrees.
    pub temperature_limit: [u16; 3],
}

impl PptableInfo {
    /// smu_v13_0_0_check_powerplay_table: BACO and MACO come from the platform caps.
    pub const fn baco_supported(&self) -> bool {
        self.platform_caps & combo::CAP_BACO != 0
    }

    pub const fn maco_supported(&self) -> bool {
        self.baco_supported() && self.platform_caps & combo::CAP_MACO != 0
    }

    /// pm.no_fan: the SKU does not run FAN_CONTROL.
    pub const fn no_fan(&self) -> bool {
        self.features_to_run & crate::ip::smu13::features::FAN_CONTROL == 0
    }

    /// od_enabled stays on only when both OD limit tables name features.
    pub const fn od_capable(&self) -> bool {
        self.od_min.feature_ctrl_mask != 0 && self.od_max.feature_ctrl_mask != 0
    }
}

/// Reads bytes of the driver table at a byte offset.
fn read_at<H: GpuMemory + ?Sized>(hw: &mut H, table: u64, offset: usize, out: &mut [u8]) -> Result<()> {
    hw.read_vram(table + offset as u64, out)
}

/// Reads one small field of the driver table into a fixed buffer.
fn read_bytes<H: GpuMemory + ?Sized, const N: usize>(hw: &mut H, table: u64, offset: usize) -> Result<[u8; N]> {
    let mut bytes = [0u8; N];
    read_at(hw, table, offset, &mut bytes)?;
    Ok(bytes)
}

/// smu_cmn_update_table: fetches a table from the SMU into the driver table and copies
/// it out. The HDP has no read cache to invalidate on 6.0, as upstream notes.
pub fn read_table<H: Hardware + GpuMemory + ?Sized>(
    hw: &mut H,
    mailbox: &mut SmuMailbox,
    table_offset: u64,
    table: u32,
    argument: u32,
    out: &mut [u8],
) -> Result<()> {
    mailbox.transfer_table(hw, table, argument, false)?;
    hw.read_vram(table_offset, out)
}

/// smu_cmn_update_table toward the SMU: copies the table in, then transfers it.
pub fn write_table<H: Hardware + GpuMemory + ?Sized>(
    hw: &mut H,
    mailbox: &mut SmuMailbox,
    table_offset: u64,
    table: u32,
    argument: u32,
    data: &[u8],
) -> Result<()> {
    hw.write_vram(table_offset, data)?;
    mailbox.transfer_table(hw, table, argument, true)
}

/// smu_v13_0_0_setup_pptable: the combo table from PMFW, checked, then the fields the
/// power code keeps. The table stays in the driver table for write_pptable.
pub fn load_pptable<H: Hardware + GpuMemory + ?Sized>(
    hw: &mut H,
    mailbox: &mut SmuMailbox,
    table_offset: u64,
) -> Result<PptableInfo> {
    mailbox.transfer_table(hw, TABLE_COMBO_PPTABLE, 0, false)?;
    parse_pptable(hw, table_offset)
}

/// Decodes the combo table held in the driver table.
pub fn parse_pptable<H: GpuMemory + ?Sized>(hw: &mut H, table: u64) -> Result<PptableInfo> {
    let header: [u8; 32] = read_bytes(hw, table, 0)?;
    let size = u16::from_le_bytes([header[0], header[1]]) as usize;

    // Upstream checks no revision: the PMFW on a Sapphire PULSE 7900 XTX (78.131, driver
    // interface 0x40) reports format revision 20 and table revision 3, not the 15 and 2
    // the header comments name, with the same 832-byte driver portion. Only a table too
    // short to hold the fields read here is refused.
    if size < COMBO_PPTABLE_BYTES {
        return Err(Error::InvalidArgument);
    }

    let sku = combo::SMC_PPTABLE;
    let od_max: [u8; 4] = read_bytes(hw, table, combo::OD_MAX + 4 * combo::ODSETTING_POWERPERCENTAGE)?;
    let od_min: [u8; 4] = read_bytes(hw, table, combo::OD_MIN + 4 * combo::ODSETTING_POWERPERCENTAGE)?;
    let head: [u8; 32] = read_bytes(hw, table, sku)?;
    let pcie: [u8; 12] = read_bytes(hw, table, sku + sku::PCIE_GEN_SPEED)?;
    let fan: [u8; 4] = read_bytes(hw, table, sku + sku::FAN_MAXIMUM_RPM)?;
    let abnormal: [u8; 2] = read_bytes(hw, table, sku + sku::FAN_ABNORMAL_TEMP_LIMIT_OFFSET)?;
    let temps: [u8; 10] = read_bytes(hw, table, sku + sku::TEMPERATURE_LIMIT)?;
    let clocks: [u8; 4] = read_bytes(hw, table, sku + sku::BASE_CLOCK_AC)?;
    let msg: [u8; 4] = read_bytes(hw, table, sku + sku::MSG_LIMIT_POWER_AC)?;
    let limits_min: [u8; od_limits::BYTES] = read_bytes(hw, table, sku + sku::OD_LIMITS_MIN)?;
    let limits_max: [u8; od_limits::BYTES] = read_bytes(hw, table, sku + sku::OD_LIMITS_BASIC_MAX)?;

    let pcie_lane_start = sku::PCIE_LANE_COUNT - sku::PCIE_GEN_SPEED;
    let lclk_start = sku::LCLK_FREQ - sku::PCIE_GEN_SPEED;
    let mut info = PptableInfo {
        platform_caps: le_u32(&header, combo::PLATFORM_CAPS),
        thermal_controller_type: header[combo::THERMAL_CONTROLLER_TYPE],
        software_shutdown_temp: le_u16(&header, combo::SOFTWARE_SHUTDOWN_TEMP),
        od_power_percent_max: le_u32(&od_max, 0),
        od_power_percent_min: le_u32(&od_min, 0),
        features_to_run: le_u32(&head, sku::FEATURES_TO_RUN) as u64
            | (le_u32(&head, sku::FEATURES_TO_RUN + 4) as u64) << 32,
        socket_power_limit: [le_u16(&head, sku::SOCKET_POWER_LIMIT_AC), le_u16(&head, sku::SOCKET_POWER_LIMIT_DC)],
        msg_power_limit: [le_u16(&msg, 0), le_u16(&msg, 2)],
        base_clock_ac: le_u16(&clocks, 0),
        game_clock_ac: le_u16(&clocks, 2),
        od_min: OdLimits::parse(&limits_min),
        od_max: OdLimits::parse(&limits_max),
        fan_maximum_rpm: le_u16(&fan, 0),
        mgpu_acoustic_limit_rpm: le_u16(&fan, 2),
        fan_abnormal_offset: le_u16(&abnormal, 0) as i16,
        temperature_limit: [
            le_u16(&temps, 2 * sku::TEMP_EDGE),
            le_u16(&temps, 2 * sku::TEMP_HOTSPOT),
            le_u16(&temps, 2 * sku::TEMP_MEM),
        ],
        ..PptableInfo::default()
    };

    for level in 0..NUM_LINK_LEVELS {
        info.pcie_gen[level] = pcie[level];
        info.pcie_lane[level] = pcie[pcie_lane_start + level];
        info.lclk_mhz[level] = le_u16(&pcie, lclk_start + 2 * level);
    }

    Ok(info)
}

/// Bytes moved per step when PPTable_t is shifted to the start of the driver table.
const MOVE_CHUNK: usize = 256;

/// smu_v13_0_0_store_powerplay_table, append_powerplay_table and smu_cmn_write_pptable:
/// PPTable_t moves from inside the combo table to offset 0 (a forward copy, since the
/// destination is lower), the VBIOS BoardTable replaces its own, and it goes to PMFW.
pub fn write_pptable<H: Hardware + GpuMemory + ?Sized>(
    hw: &mut H,
    mailbox: &mut SmuMailbox,
    table: u64,
    board_table: Option<&[u8; BOARD_TABLE_BYTES]>,
) -> Result<()> {
    let mut chunk = [0u8; MOVE_CHUNK];
    let mut done = 0;

    while done < PPTABLE_BYTES {
        let length = (PPTABLE_BYTES - done).min(MOVE_CHUNK);
        read_at(hw, table, combo::SMC_PPTABLE + done, &mut chunk[..length])?;
        hw.write_vram(table + done as u64, &chunk[..length])?;
        done += length;
    }

    if let Some(board) = board_table {
        hw.write_vram(table + sku::BOARD_TABLE as u64, board)?;
    }

    mailbox.transfer_table(hw, TABLE_PPTABLE, 0, true)
}

/// Copies a table read from the SMU out of the driver table in one fixed-size read.
pub fn read_driver_table<H: GpuMemory + ?Sized, const N: usize>(hw: &mut H, table: u64) -> Result<[u8; N]> {
    read_bytes(hw, table, 0)
}
