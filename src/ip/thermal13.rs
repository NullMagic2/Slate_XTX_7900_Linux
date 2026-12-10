//! Module: slate_xtx::ip::thermal13
//! Purpose: THM and MP1 interrupt hardware of SMU 13.0.0 (IQ05): enabling and masking
//! the thermal alerts and the MP1 software interrupt, acknowledging MP1, moving the
//! high alert for the fan notifications, and the temperature read behind the SW CTF
//! re-check.
//! Created: 2026-12-09
//! Ported from: smu_v13_0.c set_irq_state and irq_process, amdgpu_smu.c
//! smu_swctf_delayed_work_handler, smu_v13_0_0_ppt.c smu13_thermal_policy, 7.4-rc6.
//! Architecture: ip::smu13::handle_irq decodes the vectors and calls the register
//! helpers here; kernel/irq.rs enables the alerts once interrupts run, disables them
//! before remove and runs the 50 ms SW CTF re-check. The thermal range comes from the
//! powerplay table once PM02 reads it; until then ThermalRange::FALLBACK holds.

use super::Hardware;
use crate::error::Result;
use crate::regs::mp1_ih_13_0_2 as mp1;
use crate::regs::thm_13_0_2 as thm;

/// The MP1 software interrupt id the driver programs (SMU_IH_INTERRUPT_ID_TO_DRIVER).
pub const MP1_SW_INT_ID: u32 = 0xfe;
/// SMU_THERMAL_MINIMUM_ALERT_TEMP and _MAXIMUM_ALERT_TEMP, in degrees.
pub const MIN_ALERT_C: u32 = 0;
pub const MAX_ALERT_C: u32 = 255;
/// SMU_TEMPERATURE_UNITS_PER_CENTIGRADES (MILLIDEGREE_PER_DEGREE).
pub const MILLIDEGREES_PER_C: i32 = 1000;
/// AMDGPU_SWCTF_EXTRA_DELAY: the over-temperature alert is checked again after this.
pub const SWCTF_EXTRA_DELAY_MS: u64 = 50;
/// THM_THERMAL_INT_CTRL MAX_IH_CREDIT as upstream programs it.
const MAX_IH_CREDIT: u32 = 5;
/// THM_TCON_CUR_TMP CUR_TEMP counts eighths of a degree; with CUR_TEMP_RANGE_SEL set
/// the scale starts at -49 degrees (Slate's decoding of the THM 13.0.2 field).
const CUR_TEMP_UNITS_PER_C: i32 = 8;
const CUR_TEMP_RANGE_OFFSET_C: i32 = 49;

/// The part of struct smu_temperature_range the interrupts use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalRange {
    /// Lowest temperature, millidegrees (range->min).
    pub min_millidegrees: i32,
    /// Software CTF limit in degrees (powerplay_table->software_shutdown_temp).
    pub software_shutdown_temp: u32,
    /// Degrees the limit drops while the fan is abnormal (FanAbnormalTempLimitOffset).
    /// thermal_range.software_shutdown_temp_offset (int): negative lowers the limit.
    pub software_shutdown_temp_offset: i32,
}

impl Default for ThermalRange {
    fn default() -> Self {
        ThermalRange::FALLBACK
    }
}

impl ThermalRange {
    /// smu13_thermal_policy[0] with a software CTF limit of 118 degrees: Slate's value
    /// until M09 reads software_shutdown_temp from the card's powerplay table. Upstream
    /// never runs without the table, and a zero limit would alert at any temperature.
    pub const FALLBACK: ThermalRange =
        ThermalRange { min_millidegrees: -273_150, software_shutdown_temp: 118, software_shutdown_temp_offset: 0 };

    /// The high alert during a fan failure and after recovery (FAN_ABNORMAL, _RECOVERY).
    pub fn fan_limits(&self) -> (u32, u32) {
        let abnormal = (self.software_shutdown_temp as i64 + self.software_shutdown_temp_offset as i64)
            .clamp(0, MAX_ALERT_C as i64) as u32;
        let recovered = self.software_shutdown_temp.min(MAX_ALERT_C);

        (abnormal, recovered)
    }

    /// The alert window smu_v13_0_set_irq_state programs: (low, high) in degrees.
    pub fn alert_window(&self) -> (u32, u32) {
        let low = (self.min_millidegrees / MILLIDEGREES_PER_C).max(MIN_ALERT_C as i32) as u32;
        let high = self.software_shutdown_temp.min(MAX_ALERT_C);

        (low, high)
    }
}

/// smu_v13_0_set_irq_state: enable programs the alert window, unmasks both THM
/// alerts and the MP1 software interrupt with id 0xFE; disable masks them all.
pub fn set_alert<H: Hardware + ?Sized>(hw: &mut H, range: &ThermalRange, enable: bool) -> Result<()> {
    use mp1::mp1_smn_ih_sw_int as sw_int;
    use mp1::mp1_smn_ih_sw_int_ctrl as sw_ctrl;
    use thm::thm_thermal_int_ctrl as ctrl;
    use thm::thm_thermal_int_ena as ena;

    if !enable {
        let mut value = hw.read(thm::THM_THERMAL_INT_CTRL)?;
        value = ctrl::THERM_INTH_MASK.set(value, 1);
        value = ctrl::THERM_INTL_MASK.set(value, 1);
        hw.write(thm::THM_THERMAL_INT_CTRL, value)?;
        hw.write(thm::THM_THERMAL_INT_ENA, 0)?;

        let value = sw_ctrl::INT_MASK.set(hw.read(mp1::MP1_SMN_IH_SW_INT_CTRL)?, 1);
        return hw.write(mp1::MP1_SMN_IH_SW_INT_CTRL, value);
    }

    let (low, high) = range.alert_window();
    let mut value = hw.read(thm::THM_THERMAL_INT_CTRL)?;
    value = ctrl::MAX_IH_CREDIT.set(value, MAX_IH_CREDIT);
    value = ctrl::THERM_IH_HW_ENA.set(value, 1);
    value = ctrl::THERM_INTH_MASK.set(value, 0);
    value = ctrl::THERM_INTL_MASK.set(value, 0);
    value = ctrl::DIG_THERM_INTH.set(value, high & 0xff);
    value = ctrl::DIG_THERM_INTL.set(value, low & 0xff);
    value = ctrl::THERM_TRIGGER_MASK.set(value, 0);
    hw.write(thm::THM_THERMAL_INT_CTRL, value)?;

    let clear = ena::THERM_INTH_CLR.set(0, 1) | ena::THERM_INTL_CLR.set(0, 1) | ena::THERM_TRIGGER_CLR.set(0, 1);
    hw.write(thm::THM_THERMAL_INT_ENA, clear)?;

    let mut value = hw.read(mp1::MP1_SMN_IH_SW_INT)?;
    value = sw_int::ID.set(value, MP1_SW_INT_ID);
    value = sw_int::VALID.set(value, 0);
    hw.write(mp1::MP1_SMN_IH_SW_INT, value)?;

    let value = sw_ctrl::INT_MASK.set(hw.read(mp1::MP1_SMN_IH_SW_INT_CTRL)?, 0);
    hw.write(mp1::MP1_SMN_IH_SW_INT_CTRL, value)
}

/// Acknowledges the SMU-to-host interrupt (MP1_SMN_IH_SW_INT_CTRL INT_ACK).
pub fn ack_mp1<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    use mp1::mp1_smn_ih_sw_int_ctrl as sw_ctrl;

    let value = sw_ctrl::INT_ACK.set(hw.read(mp1::MP1_SMN_IH_SW_INT_CTRL)?, 1);
    hw.write(mp1::MP1_SMN_IH_SW_INT_CTRL, value)
}

/// Rewrites only the high alert threshold, as the fan notifications do.
pub fn set_high_alert<H: Hardware + ?Sized>(hw: &mut H, high: u32) -> Result<()> {
    use thm::thm_thermal_int_ctrl as ctrl;

    let mut value = hw.read(thm::THM_THERMAL_INT_CTRL)?;
    value = ctrl::DIG_THERM_INTH.set(value, high & 0xff);
    value = ctrl::THERM_TRIGGER_MASK.set(value, 0);
    hw.write(thm::THM_THERMAL_INT_CTRL, value)
}

/// The THM temperature in whole degrees, the sensor the SW CTF re-check reads until
/// M09 provides the SMU hotspot sensor.
pub fn read_temperature<H: Hardware + ?Sized>(hw: &mut H) -> Result<i32> {
    use thm::thm_tcon_cur_tmp as cur;

    let value = hw.read(thm::THM_TCON_CUR_TMP)?;
    let mut degrees = cur::CUR_TEMP.get(value) as i32 / CUR_TEMP_UNITS_PER_C;

    if cur::CUR_TEMP_RANGE_SEL.get(value) != 0 {
        degrees -= CUR_TEMP_RANGE_OFFSET_C;
    }

    Ok(degrees)
}

/// smu_swctf_delayed_work_handler: true when the system must power off, that is when
/// the temperature is still at or above the software CTF limit, or cannot be read.
pub fn swctf_confirmed(range: &ThermalRange, temperature: Result<i32>) -> bool {
    match temperature {
        Ok(degrees) if range.software_shutdown_temp != 0 => degrees >= range.software_shutdown_temp as i32,
        _ => true,
    }
}
