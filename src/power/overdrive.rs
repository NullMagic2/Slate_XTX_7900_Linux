//! Module: slate_xtx::power::overdrive
//! Purpose: the OverDrive table: limits, edits from pp_od_clk_voltage and the fan
//! files, commit, restore, and replay after resume and reset (PM08).
//! Created: 2026-12-09
//! Ported from: smu_v13_0_0_ppt.c od_edit_dpm_table, set_default_od_settings,
//! restore_user_od_settings, get_od_setting_limits, is_od_feature_supported,
//! emit_clk_levels (OD parts) and upload_ppt_overdrive_table, Linux 7.4-rc6.
//! Architecture: OverdriveState keeps upstream's three copies (boot, current and the
//! last committed user table) as raw OverDriveTable_t bytes, so a table goes back to
//! PMFW unchanged apart from the fields edited here.

use core::fmt::{self, Write};

use crate::error::{Error, Result};
use crate::ip::smu13::{SmuMailbox, TABLE_OVERDRIVE};
use crate::ip::Hardware;
use crate::power::tables::{le_i16, le_u16, le_u32, read_table, write_table, PptableInfo, OVERDRIVE_TABLE_BYTES};
use crate::submit::GpuMemory;

/// PP_OD_FEATURE_*_BIT of smu13_driver_if_v13_0_0.h.
pub const OD_FEATURE_GFX_VF_CURVE: u32 = 0;
pub const OD_FEATURE_PPT: u32 = 2;
pub const OD_FEATURE_FAN_CURVE: u32 = 3;
pub const OD_FEATURE_GFXCLK: u32 = 7;
pub const OD_FEATURE_UCLK: u32 = 8;
pub const OD_FEATURE_ZERO_FAN: u32 = 9;

/// PP_NUM_OD_VF_CURVE_POINTS and NUM_OD_FAN_MAX_POINTS.
pub const VF_CURVE_POINTS: usize = 6;
pub const FAN_POINTS: usize = 6;
/// The fan curve points sysfs exposes (one fewer than the table holds).
pub const FAN_CURVE_EDITABLE_POINTS: usize = FAN_POINTS - 1;

/// FanMode values.
pub const FAN_MODE_AUTO: u8 = 0;
pub const FAN_MODE_MANUAL_LINEAR: u8 = 1;

/// OverDriveTable_t field offsets.
mod field {
    pub const FEATURE_CTRL_MASK: usize = 0;
    pub const VOLTAGE_OFFSET: usize = 4;
    pub const GFXCLK_FMIN: usize = 20;
    pub const GFXCLK_FMAX: usize = 22;
    pub const UCLK_FMIN: usize = 24;
    pub const UCLK_FMAX: usize = 26;
    pub const PPT: usize = 28;
    pub const FAN_PWM_POINTS: usize = 32;
    pub const FAN_TEMP_POINTS: usize = 38;
    pub const FAN_MINIMUM_PWM: usize = 44;
    pub const ACOUSTIC_TARGET: usize = 46;
    pub const ACOUSTIC_LIMIT: usize = 48;
    pub const FAN_TARGET_TEMPERATURE: usize = 50;
    pub const FAN_ZERO_RPM_ENABLE: usize = 52;
    pub const FAN_ZERO_RPM_STOP_TEMP: usize = 53;
    pub const FAN_MODE: usize = 54;
}

/// The user settings set_default_od_settings carries across S3 and resets: voltage
/// offsets, clock limits, five fan points and the fan scalars through FanMode.
const USER_FIELDS: [(usize, usize); 5] = [
    (field::VOLTAGE_OFFSET, 2 * VF_CURVE_POINTS),
    (field::GFXCLK_FMIN, field::PPT - field::GFXCLK_FMIN),
    (field::FAN_PWM_POINTS, FAN_CURVE_EDITABLE_POINTS),
    (field::FAN_TEMP_POINTS, FAN_CURVE_EDITABLE_POINTS),
    (field::FAN_MINIMUM_PWM, field::FAN_MODE + 1 - field::FAN_MINIMUM_PWM),
];

/// One OverDriveTable_t, byte for byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OdTable {
    pub raw: [u8; OVERDRIVE_TABLE_BYTES],
}

impl Default for OdTable {
    fn default() -> Self {
        OdTable::ZERO
    }
}

impl OdTable {
    pub const ZERO: OdTable = OdTable { raw: [0; OVERDRIVE_TABLE_BYTES] };

    fn set_u16(&mut self, offset: usize, value: u16) {
        self.raw[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    pub fn feature_ctrl_mask(&self) -> u32 {
        le_u32(&self.raw, field::FEATURE_CTRL_MASK)
    }

    pub fn set_feature_ctrl_mask(&mut self, mask: u32) {
        self.raw[field::FEATURE_CTRL_MASK..field::FEATURE_CTRL_MASK + 4].copy_from_slice(&mask.to_le_bytes());
    }

    pub fn voltage_offset(&self, point: usize) -> i16 {
        le_i16(&self.raw, field::VOLTAGE_OFFSET + 2 * point)
    }

    pub fn gfxclk(&self) -> (i16, i16) {
        (le_i16(&self.raw, field::GFXCLK_FMIN), le_i16(&self.raw, field::GFXCLK_FMAX))
    }

    pub fn uclk(&self) -> (u16, u16) {
        (le_u16(&self.raw, field::UCLK_FMIN), le_u16(&self.raw, field::UCLK_FMAX))
    }

    pub fn ppt(&self) -> i16 {
        le_i16(&self.raw, field::PPT)
    }

    pub fn set_ppt(&mut self, ppt: i16) {
        self.set_u16(field::PPT, ppt as u16);
    }

    pub fn fan_point(&self, point: usize) -> (u8, u8) {
        (self.raw[field::FAN_TEMP_POINTS + point], self.raw[field::FAN_PWM_POINTS + point])
    }

    pub fn fan_minimum_pwm(&self) -> u16 {
        le_u16(&self.raw, field::FAN_MINIMUM_PWM)
    }

    pub fn acoustic_target(&self) -> u16 {
        le_u16(&self.raw, field::ACOUSTIC_TARGET)
    }

    pub fn acoustic_limit(&self) -> u16 {
        le_u16(&self.raw, field::ACOUSTIC_LIMIT)
    }

    pub fn fan_target_temperature(&self) -> u16 {
        le_u16(&self.raw, field::FAN_TARGET_TEMPERATURE)
    }

    pub fn fan_zero_rpm(&self) -> (u8, u8) {
        (self.raw[field::FAN_ZERO_RPM_ENABLE], self.raw[field::FAN_ZERO_RPM_STOP_TEMP])
    }

    pub fn fan_mode(&self) -> u8 {
        self.raw[field::FAN_MODE]
    }

    /// smu_v13_0_0_fan_is_default.
    fn fan_matches(&self, other: &OdTable) -> bool {
        let curve = field::FAN_PWM_POINTS..field::FAN_MINIMUM_PWM;
        let scalars = field::FAN_MINIMUM_PWM..field::FAN_ZERO_RPM_ENABLE;
        self.raw[curve.clone()] == other.raw[curve]
            && self.raw[scalars.clone()] == other.raw[scalars]
            && self.fan_mode() == other.fan_mode()
    }

    /// The bytes from VoltageOffsetPerZoneBoundary on, which a commit compares.
    fn settings(&self) -> &[u8] {
        &self.raw[field::VOLTAGE_OFFSET..]
    }
}

/// The settings get_od_setting_limits knows (PP_OD_FEATURE_* setting ids).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdSetting {
    GfxclkFmin,
    GfxclkFmax,
    UclkFmin,
    UclkFmax,
    GfxVfCurve,
    FanCurveTemp,
    FanCurvePwm,
    AcousticLimit,
    AcousticTarget,
    FanTargetTemperature,
    FanMinimumPwm,
    FanZeroRpmEnable,
    FanZeroRpmStopTemp,
}

/// smu_v13_0_0_get_od_setting_limits: the minimum comes from OverDriveLimitsMin, the
/// maximum from OverDriveLimitsBasicMax.
pub fn setting_limits(info: &PptableInfo, setting: OdSetting) -> (i32, i32) {
    let (low, high) = (&info.od_min, &info.od_max);
    match setting {
        OdSetting::GfxclkFmin => (low.gfxclk_fmin as i32, high.gfxclk_fmin as i32),
        OdSetting::GfxclkFmax => (low.gfxclk_fmax as i32, high.gfxclk_fmax as i32),
        OdSetting::UclkFmin => (low.uclk_fmin as i32, high.uclk_fmin as i32),
        OdSetting::UclkFmax => (low.uclk_fmax as i32, high.uclk_fmax as i32),
        OdSetting::GfxVfCurve => (low.voltage_offset as i32, high.voltage_offset as i32),
        OdSetting::FanCurveTemp => (low.fan_temp_points as i32, high.fan_temp_points as i32),
        OdSetting::FanCurvePwm => (low.fan_pwm_points as i32, high.fan_pwm_points as i32),
        OdSetting::AcousticLimit => (low.acoustic_limit as i32, high.acoustic_limit as i32),
        OdSetting::AcousticTarget => (low.acoustic_target as i32, high.acoustic_target as i32),
        OdSetting::FanTargetTemperature => (low.fan_target_temperature as i32, high.fan_target_temperature as i32),
        OdSetting::FanMinimumPwm => (low.fan_minimum_pwm as i32, high.fan_minimum_pwm as i32),
        OdSetting::FanZeroRpmEnable => (low.fan_zero_rpm_enable as i32, high.fan_zero_rpm_enable as i32),
        OdSetting::FanZeroRpmStopTemp => (low.fan_zero_rpm_stop_temp as i32, high.fan_zero_rpm_stop_temp as i32),
    }
}

/// smu_v13_0_0_is_od_feature_supported: the fan curve also needs non-zero ranges.
pub fn feature_supported(info: &PptableInfo, bit: u32) -> bool {
    let enabled = info.od_max.feature_ctrl_mask & (1 << bit) != 0;
    if bit != OD_FEATURE_FAN_CURVE || !enabled {
        return enabled;
    }

    setting_limits(info, OdSetting::FanCurveTemp) != (0, 0) && setting_limits(info, OdSetting::FanCurvePwm) != (0, 0)
}

/// enum PP_OD_DPM_TABLE_COMMAND, as the sysfs writers produce it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdCommand {
    SclkTable,
    MclkTable,
    VddgfxOffset,
    FanCurve,
    AcousticLimit,
    AcousticTarget,
    FanTargetTemperature,
    FanMinimumPwm,
    FanZeroRpmEnable,
    FanZeroRpmStopTemp,
    /// Restore everything, or (with Some) only the settings of one fan command.
    Restore(Option<OdFanFile>),
    Commit,
}

/// The gpu_od/fan_ctrl files; a single-setting restore names one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdFanFile {
    FanCurve,
    AcousticLimit,
    AcousticTarget,
    FanTargetTemperature,
    FanMinimumPwm,
    FanZeroRpmEnable,
    FanZeroRpmStopTemp,
}

impl OdFanFile {
    /// The edit command a write to this file becomes.
    pub const fn command(self) -> OdCommand {
        match self {
            OdFanFile::FanCurve => OdCommand::FanCurve,
            OdFanFile::AcousticLimit => OdCommand::AcousticLimit,
            OdFanFile::AcousticTarget => OdCommand::AcousticTarget,
            OdFanFile::FanTargetTemperature => OdCommand::FanTargetTemperature,
            OdFanFile::FanMinimumPwm => OdCommand::FanMinimumPwm,
            OdFanFile::FanZeroRpmEnable => OdCommand::FanZeroRpmEnable,
            OdFanFile::FanZeroRpmStopTemp => OdCommand::FanZeroRpmStopTemp,
        }
    }

    /// The OD feature bit that controls this file's visibility.
    pub const fn feature(self) -> u32 {
        match self {
            OdFanFile::FanZeroRpmEnable | OdFanFile::FanZeroRpmStopTemp => OD_FEATURE_ZERO_FAN,
            _ => OD_FEATURE_FAN_CURVE,
        }
    }
}

/// table_context's overdrive, user and boot tables plus user_od_feature_mask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverdriveState {
    pub boot: OdTable,
    pub current: OdTable,
    pub user: OdTable,
    pub user_feature_mask: u32,
    /// user_dpm_profile.user_od: a committed edit other than PPT is active.
    pub user_od: bool,
    pub commits: u64,
    pub restores: u64,
}

fn check(value: i64, limits: (i32, i32)) -> Result<()> {
    if value < limits.0 as i64 || value > limits.1 as i64 {
        Err(Error::InvalidArgument)
    } else {
        Ok(())
    }
}

impl OverdriveState {
    pub const EMPTY: OverdriveState = OverdriveState {
        boot: OdTable::ZERO,
        current: OdTable::ZERO,
        user: OdTable::ZERO,
        user_feature_mask: 0,
        user_od: false,
        commits: 0,
        restores: 0,
    };

    /// smu_v13_0_0_set_default_od_settings: the boot table from PMFW; after S3 or a
    /// reset the user's committed values are carried over and PPT drops (the power
    /// limit is restored on its own).
    pub fn set_default<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        in_suspend: bool,
    ) -> Result<()> {
        read_table(hw, mailbox, table_offset, TABLE_OVERDRIVE, 0, &mut self.boot.raw)?;
        self.current = self.boot;
        self.current.set_feature_ctrl_mask(0);

        if !in_suspend {
            self.user = self.boot;
            self.user.set_feature_ctrl_mask(0);
            self.user_od = false;
            self.user_feature_mask = 0;
        } else if self.user_od {
            let saved = self.user;
            self.user = self.boot;
            for (offset, length) in USER_FIELDS {
                self.user.raw[offset..offset + length].copy_from_slice(&saved.raw[offset..offset + length]);
            }
            self.user.set_feature_ctrl_mask(0);
        }

        if in_suspend {
            self.user.set_ppt(0);
            self.user_feature_mask &= !(1 << OD_FEATURE_PPT);
        }
        Ok(())
    }

    /// smu_v13_0_0_restore_user_od_settings: the user table goes back to PMFW.
    pub fn restore_user<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        info: &PptableInfo,
    ) -> Result<()> {
        let mask = self.user_feature_mask & info.od_max.feature_ctrl_mask;
        let mut upload = self.user;
        upload.set_feature_ctrl_mask(mask);
        write_table(hw, mailbox, table_offset, TABLE_OVERDRIVE, 0, &upload.raw)?;

        self.user_feature_mask = mask;
        self.user_od = mask & !(1 << OD_FEATURE_PPT) != 0;
        self.current = self.user;
        self.current.set_feature_ctrl_mask(0);
        self.restores = self.restores.saturating_add(1);
        Ok(())
    }

    /// smu_v13_0_0_upload_ppt_overdrive_table: only the PPT percentage changes, on top
    /// of the last committed user table.
    pub fn upload_ppt<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        info: &PptableInfo,
        ppt: i16,
    ) -> Result<()> {
        let mut upload = self.user;
        upload.set_ppt(ppt);
        let mut mask = self.user_feature_mask;
        if ppt != 0 {
            mask |= 1 << OD_FEATURE_PPT;
        } else {
            mask &= !(1 << OD_FEATURE_PPT);
        }
        upload.set_feature_ctrl_mask(mask & info.od_max.feature_ctrl_mask);
        write_table(hw, mailbox, table_offset, TABLE_OVERDRIVE, 0, &upload.raw)?;

        self.user_feature_mask = upload.feature_ctrl_mask();
        self.current.set_ppt(ppt);
        self.user.set_ppt(ppt);
        Ok(())
    }

    /// The PPT percentage PMFW currently runs with (get_overdrive_table).
    pub fn read_ppt<H: Hardware + GpuMemory + ?Sized>(
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
    ) -> Result<i16> {
        let mut table = OdTable::ZERO;
        read_table(hw, mailbox, table_offset, TABLE_OVERDRIVE, 0, &mut table.raw)?;
        Ok(table.ppt())
    }

    fn require(info: &PptableInfo, bit: u32) -> Result<()> {
        if feature_supported(info, bit) {
            Ok(())
        } else {
            Err(Error::NotSupported)
        }
    }

    fn mark(&mut self, bit: u32) {
        let mask = self.current.feature_ctrl_mask() | 1 << bit;
        self.current.set_feature_ctrl_mask(mask);
    }

    fn set_fan_scalar(&mut self, offset: usize, value: u16, fan_mode_auto: bool, bit: u32) {
        self.current.set_u16(offset, value);
        if fan_mode_auto {
            self.current.raw[field::FAN_MODE] = FAN_MODE_AUTO;
        }
        self.mark(bit);
    }

    /// smu_v13_0_0_od_edit_dpm_table: range-checked edits to the current table; restore
    /// and commit upload it when it differs from the committed user table.
    pub fn edit<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        info: &PptableInfo,
        command: OdCommand,
        input: &[i64],
    ) -> Result<()> {
        match command {
            OdCommand::SclkTable | OdCommand::MclkTable => self.edit_clock_pairs(info, command, input),
            OdCommand::VddgfxOffset => {
                Self::require(info, OD_FEATURE_GFX_VF_CURVE)?;
                let value = *input.first().ok_or(Error::InvalidArgument)?;
                check(value, setting_limits(info, OdSetting::GfxVfCurve))?;
                for point in 0..VF_CURVE_POINTS {
                    self.current.set_u16(field::VOLTAGE_OFFSET + 2 * point, value as i16 as u16);
                }
                self.mark(OD_FEATURE_GFX_VF_CURVE);
                Ok(())
            }
            OdCommand::FanCurve => {
                Self::require(info, OD_FEATURE_FAN_CURVE)?;
                if input.len() < 3 {
                    return Err(Error::InvalidArgument);
                }
                let point = input[0];
                if point < 0 || point >= FAN_CURVE_EDITABLE_POINTS as i64 {
                    return Err(Error::InvalidArgument);
                }
                check(input[1], setting_limits(info, OdSetting::FanCurveTemp))?;
                check(input[2], setting_limits(info, OdSetting::FanCurvePwm))?;
                self.current.raw[field::FAN_TEMP_POINTS + point as usize] = input[1] as u8;
                self.current.raw[field::FAN_PWM_POINTS + point as usize] = input[2] as u8;
                self.current.raw[field::FAN_MODE] = FAN_MODE_MANUAL_LINEAR;
                self.mark(OD_FEATURE_FAN_CURVE);
                Ok(())
            }
            OdCommand::AcousticLimit => self.edit_fan(info, input, OdSetting::AcousticLimit, field::ACOUSTIC_LIMIT),
            OdCommand::AcousticTarget => self.edit_fan(info, input, OdSetting::AcousticTarget, field::ACOUSTIC_TARGET),
            OdCommand::FanTargetTemperature => {
                self.edit_fan(info, input, OdSetting::FanTargetTemperature, field::FAN_TARGET_TEMPERATURE)
            }
            OdCommand::FanMinimumPwm => self.edit_fan(info, input, OdSetting::FanMinimumPwm, field::FAN_MINIMUM_PWM),
            OdCommand::FanZeroRpmEnable | OdCommand::FanZeroRpmStopTemp => {
                Self::require(info, OD_FEATURE_ZERO_FAN)?;
                let value = *input.first().ok_or(Error::InvalidArgument)?;
                let (setting, offset) = if command == OdCommand::FanZeroRpmEnable {
                    (OdSetting::FanZeroRpmEnable, field::FAN_ZERO_RPM_ENABLE)
                } else {
                    (OdSetting::FanZeroRpmStopTemp, field::FAN_ZERO_RPM_STOP_TEMP)
                };
                check(value, setting_limits(info, setting))?;
                self.current.raw[offset] = value as u8;
                self.mark(OD_FEATURE_ZERO_FAN);
                Ok(())
            }
            OdCommand::Restore(single) => {
                match single {
                    Some(file) => self.restore_single(file),
                    None => {
                        self.current = self.boot;
                        self.current.set_feature_ctrl_mask(0);
                    }
                }
                self.commit(hw, mailbox, table_offset, info)
            }
            OdCommand::Commit => self.commit(hw, mailbox, table_offset, info),
        }
    }

    fn edit_clock_pairs(&mut self, info: &PptableInfo, command: OdCommand, input: &[i64]) -> Result<()> {
        let sclk = command == OdCommand::SclkTable;
        let bit = if sclk { OD_FEATURE_GFXCLK } else { OD_FEATURE_UCLK };
        Self::require(info, bit)?;
        if !input.len().is_multiple_of(2) {
            return Err(Error::InvalidArgument);
        }

        for pair in input.chunks(2) {
            let (setting, offset) = match (sclk, pair[0]) {
                (true, 0) => (OdSetting::GfxclkFmin, field::GFXCLK_FMIN),
                (true, 1) => (OdSetting::GfxclkFmax, field::GFXCLK_FMAX),
                (false, 0) => (OdSetting::UclkFmin, field::UCLK_FMIN),
                (false, 1) => (OdSetting::UclkFmax, field::UCLK_FMAX),
                _ => return Err(Error::InvalidArgument),
            };
            check(pair[1], setting_limits(info, setting))?;
            self.current.set_u16(offset, pair[1] as u16);
            self.mark(bit);
        }

        let (low, high) = if sclk {
            let (low, high) = self.current.gfxclk();
            (low as i32, high as i32)
        } else {
            let (low, high) = self.current.uclk();
            (low as i32, high as i32)
        };
        if low > high {
            return Err(Error::InvalidArgument);
        }
        Ok(())
    }

    fn edit_fan(&mut self, info: &PptableInfo, input: &[i64], setting: OdSetting, offset: usize) -> Result<()> {
        Self::require(info, OD_FEATURE_FAN_CURVE)?;
        let value = *input.first().ok_or(Error::InvalidArgument)?;
        check(value, setting_limits(info, setting))?;
        self.set_fan_scalar(offset, value as u16, true, OD_FEATURE_FAN_CURVE);
        Ok(())
    }

    /// smu_v13_0_0_od_restore_table_single.
    fn restore_single(&mut self, file: OdFanFile) {
        let boot = self.boot;
        let mut copy = |offset: usize, length: usize| {
            self.current.raw[offset..offset + length].copy_from_slice(&boot.raw[offset..offset + length]);
        };
        match file {
            OdFanFile::FanCurve => {
                copy(field::FAN_PWM_POINTS, FAN_POINTS);
                copy(field::FAN_TEMP_POINTS, FAN_POINTS);
                self.current.raw[field::FAN_MODE] = FAN_MODE_AUTO;
            }
            OdFanFile::AcousticLimit => copy(field::ACOUSTIC_LIMIT, 2),
            OdFanFile::AcousticTarget => copy(field::ACOUSTIC_TARGET, 2),
            OdFanFile::FanTargetTemperature => copy(field::FAN_TARGET_TEMPERATURE, 2),
            OdFanFile::FanMinimumPwm => copy(field::FAN_MINIMUM_PWM, 2),
            OdFanFile::FanZeroRpmEnable => copy(field::FAN_ZERO_RPM_ENABLE, 1),
            OdFanFile::FanZeroRpmStopTemp => copy(field::FAN_ZERO_RPM_STOP_TEMP, 1),
        }
    }

    /// smu_v13_0_0_normalize_feature_mask: settings back at their boot values drop out.
    fn normalize(&self, mut mask: u32) -> u32 {
        let (od, boot) = (&self.current, &self.boot);
        if od.gfxclk() == boot.gfxclk() {
            mask &= !(1 << OD_FEATURE_GFXCLK);
        }
        if od.uclk() == boot.uclk() {
            mask &= !(1 << OD_FEATURE_UCLK);
        }
        let curve = field::VOLTAGE_OFFSET..field::VOLTAGE_OFFSET + 2 * VF_CURVE_POINTS;
        if od.raw[curve.clone()] == boot.raw[curve] {
            mask &= !(1 << OD_FEATURE_GFX_VF_CURVE);
        }
        if od.fan_matches(boot) {
            mask &= !(1 << OD_FEATURE_FAN_CURVE);
        }
        if od.fan_zero_rpm() == boot.fan_zero_rpm() {
            mask &= !(1 << OD_FEATURE_ZERO_FAN);
        }
        if od.ppt() == 0 {
            mask &= !(1 << OD_FEATURE_PPT);
        }
        mask
    }

    /// PP_OD_COMMIT_DPM_TABLE: uploads only when settings or the feature mask changed.
    fn commit<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        info: &PptableInfo,
    ) -> Result<()> {
        let requested = (self.user_feature_mask | self.current.feature_ctrl_mask()) & info.od_max.feature_ctrl_mask;
        let next = self.normalize(requested);

        if self.current.settings() == self.user.settings() && next == self.user_feature_mask {
            return Ok(());
        }

        let mut upload = self.current;
        upload.set_feature_ctrl_mask(next);
        write_table(hw, mailbox, table_offset, TABLE_OVERDRIVE, 0, &upload.raw)?;

        self.user_feature_mask = next;
        self.current.set_feature_ctrl_mask(0);
        self.user = self.current;
        self.user_od = next & !(1 << OD_FEATURE_PPT) != 0;
        self.commits = self.commits.saturating_add(1);
        Ok(())
    }

    /// The OD_SCLK, OD_MCLK, OD_VDDGFX_OFFSET and OD_RANGE sections, in the order
    /// amdgpu_get_pp_od_clk_voltage asks for them.
    pub fn format_clk_voltage<W: Write + ?Sized>(&self, info: &PptableInfo, out: &mut W) -> fmt::Result {
        let gfx = feature_supported(info, OD_FEATURE_GFXCLK);
        let mem = feature_supported(info, OD_FEATURE_UCLK);
        let vf = feature_supported(info, OD_FEATURE_GFX_VF_CURVE);

        if gfx {
            let (low, high) = self.current.gfxclk();
            write!(out, "OD_SCLK:\n0: {}Mhz\n1: {}Mhz\n", low as u16, high as u16)?;
        }
        if mem {
            let (low, high) = self.current.uclk();
            write!(out, "OD_MCLK:\n0: {}Mhz\n1: {}MHz\n", low, high)?;
        }
        if gfx || mem || vf {
            writeln!(out, "OD_RANGE:")?;
        }
        if gfx {
            let low = setting_limits(info, OdSetting::GfxclkFmin).0;
            let high = setting_limits(info, OdSetting::GfxclkFmax).1;
            writeln!(out, "SCLK: {:7}Mhz {:10}Mhz", low as u32, high as u32)?;
        }
        if mem {
            let low = setting_limits(info, OdSetting::UclkFmin).0;
            let high = setting_limits(info, OdSetting::UclkFmax).1;
            writeln!(out, "MCLK: {:7}Mhz {:10}Mhz", low as u32, high as u32)?;
        }
        if vf {
            let (low, high) = setting_limits(info, OdSetting::GfxVfCurve);
            writeln!(out, "VDDGFX_OFFSET: {:7}mv {:10}mv", low, high)?;
            writeln!(out, "OD_VDDGFX_OFFSET:\n{}mV", self.current.voltage_offset(0))?;
        }
        Ok(())
    }

    /// The text of one gpu_od/fan_ctrl file (emit_clk_levels for its OD_* type).
    pub fn format_fan_file<W: Write + ?Sized>(&self, info: &PptableInfo, file: OdFanFile, out: &mut W) -> fmt::Result {
        if !feature_supported(info, file.feature()) {
            return Ok(());
        }

        let od = &self.current;
        match file {
            OdFanFile::FanCurve => {
                writeln!(out, "OD_FAN_CURVE:")?;
                for point in 0..FAN_CURVE_EDITABLE_POINTS {
                    let (temp, pwm) = od.fan_point(point);
                    writeln!(out, "{}: {}C {}%", point, temp, pwm)?;
                }
                writeln!(out, "OD_RANGE:")?;
                let (low, high) = setting_limits(info, OdSetting::FanCurveTemp);
                writeln!(out, "FAN_CURVE(hotspot temp): {}C {}C", low as u32, high as u32)?;
                let (low, high) = setting_limits(info, OdSetting::FanCurvePwm);
                writeln!(out, "FAN_CURVE(fan speed): {}% {}%", low as u32, high as u32)
            }
            OdFanFile::AcousticLimit => range(
                out,
                "OD_ACOUSTIC_LIMIT",
                od.acoustic_limit() as i32,
                "ACOUSTIC_LIMIT",
                info,
                OdSetting::AcousticLimit,
            ),
            OdFanFile::AcousticTarget => range(
                out,
                "OD_ACOUSTIC_TARGET",
                od.acoustic_target() as i32,
                "ACOUSTIC_TARGET",
                info,
                OdSetting::AcousticTarget,
            ),
            OdFanFile::FanTargetTemperature => range(
                out,
                "FAN_TARGET_TEMPERATURE",
                od.fan_target_temperature() as i32,
                "TARGET_TEMPERATURE",
                info,
                OdSetting::FanTargetTemperature,
            ),
            OdFanFile::FanMinimumPwm => range(
                out,
                "FAN_MINIMUM_PWM",
                od.fan_minimum_pwm() as i32,
                "MINIMUM_PWM",
                info,
                OdSetting::FanMinimumPwm,
            ),
            OdFanFile::FanZeroRpmEnable => range(
                out,
                "FAN_ZERO_RPM_ENABLE",
                od.fan_zero_rpm().0 as i32,
                "ZERO_RPM_ENABLE",
                info,
                OdSetting::FanZeroRpmEnable,
            ),
            OdFanFile::FanZeroRpmStopTemp => range(
                out,
                "FAN_ZERO_RPM_STOP_TEMPERATURE",
                od.fan_zero_rpm().1 as i32,
                "ZERO_RPM_STOP_TEMPERATURE",
                info,
                OdSetting::FanZeroRpmStopTemp,
            ),
        }
    }
}

fn range<W: Write + ?Sized>(
    out: &mut W,
    title: &str,
    value: i32,
    label: &str,
    info: &PptableInfo,
    setting: OdSetting,
) -> fmt::Result {
    let (low, high) = setting_limits(info, setting);
    write!(out, "{}:\n{}\nOD_RANGE:\n{}: {} {}\n", title, value, label, low as u32, high as u32)
}

/// amdgpu_set_pp_od_clk_voltage's command letters: s, m, vo, r and c (p, f and vc
/// name tables Navi 31 does not have).
pub fn parse_clk_voltage(input: &str, params: &mut [i64]) -> Result<(OdCommand, usize)> {
    let text = input.trim_start();
    let (command, rest) = if let Some(rest) = text.strip_prefix("vo") {
        (OdCommand::VddgfxOffset, rest)
    } else if let Some(rest) = text.strip_prefix('s') {
        (OdCommand::SclkTable, rest)
    } else if let Some(rest) = text.strip_prefix('m') {
        (OdCommand::MclkTable, rest)
    } else if let Some(rest) = text.strip_prefix('r') {
        (OdCommand::Restore(None), rest)
    } else if let Some(rest) = text.strip_prefix('c') {
        (OdCommand::Commit, rest)
    } else if text.starts_with(['p', 'f']) || text.starts_with("vc") {
        return Err(Error::NotSupported);
    } else {
        return Err(Error::InvalidArgument);
    };

    let count = crate::power::dpm::parse_long_params(rest, params)?;
    Ok((command, count))
}

/// parse_input_od_command_lines for a gpu_od/fan_ctrl file: c commits, r restores the
/// file's own settings, anything else is the file's parameters.
pub fn parse_fan_file(file: OdFanFile, input: &str, params: &mut [i64]) -> Result<(OdCommand, usize)> {
    let text = input.trim_start();
    match text.chars().next() {
        Some('c') => Ok((OdCommand::Commit, 0)),
        Some('r') => Ok((OdCommand::Restore(Some(file)), 0)),
        _ => Ok((file.command(), crate::power::dpm::parse_long_params(text, params)?)),
    }
}
