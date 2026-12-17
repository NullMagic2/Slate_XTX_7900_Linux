//! Module: slate_xtx::power::sensors
//! Purpose: SMU metrics, the hwmon channels (temperatures, power and its cap, fan,
//! voltage, clocks), fan control and the thermal limits (PM09).
//! Created: 2026-12-09
//! Ported from: smu_v13_0_0_ppt.c get_smu_metrics_data, read_sensor, get_ppt_limit,
//! set_ppt_limit, init_ppt_limits and get_thermal_temperature_range; smu_v13_0.c fan
//! control and get/set_ppt_limit; amdgpu_smu.c smu_get/set_ppt_limit; amdgpu_pm.c hwmon.
//! Architecture: the metrics table is fetched at most once per millisecond, as
//! smu_cmn_get_metrics_table; fan PWM and RPM targets go to the THM fan controller.

use crate::error::{Error, Result};
use crate::ip::smu13::{features, SmuMailbox, PPSMC_MSG_GET_PPT_LIMIT, PPSMC_MSG_SET_PPT_LIMIT, TABLE_SMU_METRICS};
use crate::ip::smu13::{POWER_SOURCE_AC, POWER_SOURCE_DC, PPCLK_COUNT};
use crate::ip::Hardware;
use crate::power::overdrive::{feature_supported, OverdriveState, OD_FEATURE_PPT};
use crate::power::tables::{le_u16, le_u32, read_table, PptableInfo, METRICS_BYTES};
use crate::regs::thm_13_0_2::{cg_fdo_ctrl0, cg_fdo_ctrl1, cg_fdo_ctrl2, cg_tach_ctrl};
use crate::regs::thm_13_0_2::{CG_FDO_CTRL0, CG_FDO_CTRL1, CG_FDO_CTRL2, CG_TACH_CTRL};
use crate::submit::GpuMemory;

/// SmuMetrics_t field offsets.
mod metric {
    pub const CURR_CLOCK: usize = 0;
    pub const AVG_GFXCLK_PRE_DS: usize = 54;
    pub const AVG_GFXCLK_POST_DS: usize = 56;
    pub const AVG_FCLK_PRE_DS: usize = 58;
    pub const AVG_FCLK_POST_DS: usize = 60;
    pub const AVG_MEMCLK_PRE_DS: usize = 62;
    pub const AVG_MEMCLK_POST_DS: usize = 64;
    pub const AVG_VCLK0: usize = 66;
    pub const AVG_DCLK0: usize = 68;
    pub const AVG_VCLK1: usize = 70;
    pub const AVG_DCLK1: usize = 72;
    pub const AVG_VOLTAGE_GFX: usize = 84;
    pub const AVG_GFX_ACTIVITY: usize = 104;
    pub const AVG_UCLK_ACTIVITY: usize = 106;
    pub const VCN0_ACTIVITY: usize = 108;
    pub const VCN1_ACTIVITY: usize = 110;
    pub const AVG_SOCKET_POWER: usize = 116;
    pub const AVG_TEMPERATURE: usize = 120;
    pub const PCIE_RATE: usize = 148;
    pub const PCIE_WIDTH: usize = 149;
    pub const AVG_FAN_PWM: usize = 150;
    pub const AVG_FAN_RPM: usize = 152;
    pub const THROTTLING_PERCENTAGE: usize = 154;
    pub const SERIAL_LOWER: usize = 236;
    pub const SERIAL_UPPER: usize = 240;
    /// TEMP_EDGE, TEMP_HOTSPOT, TEMP_MEM, TEMP_VR_GFX and TEMP_VR_SOC indices.
    pub const TEMP_EDGE: usize = 0;
    pub const TEMP_HOTSPOT: usize = 1;
    pub const TEMP_MEM: usize = 4;
    pub const TEMP_VR_GFX: usize = 5;
    pub const TEMP_VR_SOC: usize = 8;
}

/// THROTTLER_COUNT of smu13_driver_if_v13_0_0.h.
pub const THROTTLER_COUNT: usize = 22;
/// SMU_13_0_0_BUSY_THRESHOLD: below this activity the post-deep-sleep average applies.
const BUSY_THRESHOLD: u16 = 15;
/// smu_safe_u16_nn: 0xffff means no reading.
const NO_READING_U16: u16 = 0xffff;
const MILLI: i64 = 1000;
const MICRO: i64 = 1_000_000;
/// Metrics older than this are fetched again (smu_cmn_get_metrics_table).
const METRICS_TTL_MS: u64 = 1;
/// PWM is percent in the metrics and 0-255 in hwmon.
const PWM_MAX: u32 = 255;
const PERCENT: u32 = 100;
/// CTF_OFFSET_EDGE, _HOTSPOT and _MEM: emergency limits sit this far above critical.
const CTF_OFFSET_C: i64 = 5;
/// smu13_thermal_policy[0]: the minimum and the default maximum, millidegrees.
const THERMAL_MIN_MILLIDEGREES: i64 = -273_150;
const THERMAL_DEFAULT_MAX_MILLIDEGREES: i64 = 99_000;
/// FDO_PWM_MODE_STATIC and FDO_PWM_MODE_STATIC_RPM; the tach crystal in 10 kHz units.
const FDO_PWM_MODE_STATIC: u32 = 1;
const FDO_PWM_MODE_STATIC_RPM: u32 = 5;
const TACH_CRYSTAL_10KHZ: u64 = 2500;
const TACH_PERIOD_SCALE: u64 = 60 * 10_000;
const TACH_EDGES_PER_REV: u64 = 8;

/// The SmuMetrics_t fields the driver reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    pub curr_clock: [u32; PPCLK_COUNT as usize],
    pub avg_gfxclk_pre_ds: u16,
    pub avg_gfxclk_post_ds: u16,
    pub avg_fclk_pre_ds: u16,
    pub avg_fclk_post_ds: u16,
    pub avg_memclk_pre_ds: u16,
    pub avg_memclk_post_ds: u16,
    pub avg_vclk: [u16; 2],
    pub avg_dclk: [u16; 2],
    pub avg_voltage_gfx: u16,
    pub gfx_activity: u16,
    pub uclk_activity: u16,
    pub vcn_activity: [u16; 2],
    pub socket_power_w: u16,
    pub temp_edge: u16,
    pub temp_hotspot: u16,
    pub temp_mem: u16,
    pub temp_vr_gfx: u16,
    pub temp_vr_soc: u16,
    pub pcie_rate: u8,
    pub pcie_width: u8,
    pub fan_pwm_percent: u8,
    pub fan_rpm: u16,
    pub throttler_status: u32,
    pub serial: u64,
}

impl Metrics {
    /// Decodes SmuMetrics_t from the start of SmuMetricsExternal_t.
    pub fn parse(bytes: &[u8; METRICS_BYTES]) -> Metrics {
        let temperature = |index: usize| le_u16(bytes, metric::AVG_TEMPERATURE + 2 * index);
        let mut metrics = Metrics {
            avg_gfxclk_pre_ds: le_u16(bytes, metric::AVG_GFXCLK_PRE_DS),
            avg_gfxclk_post_ds: le_u16(bytes, metric::AVG_GFXCLK_POST_DS),
            avg_fclk_pre_ds: le_u16(bytes, metric::AVG_FCLK_PRE_DS),
            avg_fclk_post_ds: le_u16(bytes, metric::AVG_FCLK_POST_DS),
            avg_memclk_pre_ds: le_u16(bytes, metric::AVG_MEMCLK_PRE_DS),
            avg_memclk_post_ds: le_u16(bytes, metric::AVG_MEMCLK_POST_DS),
            avg_vclk: [le_u16(bytes, metric::AVG_VCLK0), le_u16(bytes, metric::AVG_VCLK1)],
            avg_dclk: [le_u16(bytes, metric::AVG_DCLK0), le_u16(bytes, metric::AVG_DCLK1)],
            avg_voltage_gfx: le_u16(bytes, metric::AVG_VOLTAGE_GFX),
            gfx_activity: le_u16(bytes, metric::AVG_GFX_ACTIVITY),
            uclk_activity: le_u16(bytes, metric::AVG_UCLK_ACTIVITY),
            vcn_activity: [le_u16(bytes, metric::VCN0_ACTIVITY), le_u16(bytes, metric::VCN1_ACTIVITY)],
            socket_power_w: le_u16(bytes, metric::AVG_SOCKET_POWER),
            temp_edge: temperature(metric::TEMP_EDGE),
            temp_hotspot: temperature(metric::TEMP_HOTSPOT),
            temp_mem: temperature(metric::TEMP_MEM),
            temp_vr_gfx: temperature(metric::TEMP_VR_GFX),
            temp_vr_soc: temperature(metric::TEMP_VR_SOC),
            pcie_rate: bytes[metric::PCIE_RATE],
            pcie_width: bytes[metric::PCIE_WIDTH],
            fan_pwm_percent: bytes[metric::AVG_FAN_PWM],
            fan_rpm: le_u16(bytes, metric::AVG_FAN_RPM),
            serial: le_u32(bytes, metric::SERIAL_LOWER) as u64 | (le_u32(bytes, metric::SERIAL_UPPER) as u64) << 32,
            ..Metrics::default()
        };

        for clock in 0..PPCLK_COUNT as usize {
            metrics.curr_clock[clock] = le_u32(bytes, metric::CURR_CLOCK + 4 * clock);
        }
        for throttler in 0..THROTTLER_COUNT {
            if bytes[metric::THROTTLING_PERCENTAGE + throttler] != 0 {
                metrics.throttler_status |= 1 << throttler;
            }
        }
        metrics
    }

    /// smu_safe_u16_nn of AverageGfxActivity (0..=100).
    pub const fn gpu_activity(&self) -> u16 {
        if self.gfx_activity == NO_READING_U16 {
            0
        } else if self.gfx_activity > 100 {
            100
        } else {
            self.gfx_activity
        }
    }

    /// Clock-normalized active GFX throughput demand in MHz:
    /// `gpu_activity (%) * active_gfxclk (MHz) / 100`.
    /// Invariant to DPM clock scaling so a 60 FPS game reports the same work at
    /// 800 MHz (72% busy -> 576 MHz) as at 2100 MHz (28% busy -> 588 MHz).
    pub const fn gfx_busy_mhz(&self) -> u32 {
        let clk = if self.avg_gfxclk_pre_ds != 0 && self.avg_gfxclk_pre_ds != NO_READING_U16 {
            self.avg_gfxclk_pre_ds as u32
        } else {
            self.curr_clock[crate::ip::smu13::PPCLK_GFXCLK as usize]
        };
        (self.gpu_activity() as u32 * clk) / 100
    }

    /// smu_safe_u16_nn of AverageUclkActivity.
    pub const fn mem_activity(&self) -> u16 {
        if self.uclk_activity == NO_READING_U16 {
            0
        } else {
            self.uclk_activity
        }
    }

    /// METRICS_AVERAGE_GFXCLK: the post-deep-sleep average when GFX is nearly idle.
    pub const fn average_gfxclk(&self) -> u16 {
        if self.gfx_activity <= BUSY_THRESHOLD {
            self.avg_gfxclk_post_ds
        } else {
            self.avg_gfxclk_pre_ds
        }
    }

    /// METRICS_AVERAGE_UCLK and _FCLK follow memory activity the same way.
    pub const fn average_uclk(&self) -> u16 {
        if self.mem_activity() <= BUSY_THRESHOLD {
            self.avg_memclk_post_ds
        } else {
            self.avg_memclk_pre_ds
        }
    }

    pub const fn average_fclk(&self) -> u16 {
        if self.mem_activity() <= BUSY_THRESHOLD {
            self.avg_fclk_post_ds
        } else {
            self.avg_fclk_pre_ds
        }
    }
}

/// enum amd_fan_ctrl_mode: pwm1_enable 0, 1 and 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FanMode {
    /// AMD_FAN_CTRL_NONE: full speed.
    None,
    Manual,
    #[default]
    Auto,
}

impl FanMode {
    pub const fn hwmon_value(self) -> i64 {
        match self {
            FanMode::None => 0,
            FanMode::Manual => 1,
            FanMode::Auto => 2,
        }
    }
}

/// smu_temperature_range: the critical and emergency limits hwmon shows, millidegrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemperatureLimits {
    pub min: i64,
    pub edge_crit: i64,
    pub edge_emergency: i64,
    pub hotspot_crit: i64,
    pub hotspot_emergency: i64,
    pub mem_crit: i64,
    pub mem_emergency: i64,
}

impl TemperatureLimits {
    pub const DEFAULT: TemperatureLimits = TemperatureLimits {
        min: THERMAL_MIN_MILLIDEGREES,
        edge_crit: THERMAL_DEFAULT_MAX_MILLIDEGREES,
        edge_emergency: THERMAL_DEFAULT_MAX_MILLIDEGREES,
        hotspot_crit: THERMAL_DEFAULT_MAX_MILLIDEGREES,
        hotspot_emergency: THERMAL_DEFAULT_MAX_MILLIDEGREES,
        mem_crit: THERMAL_DEFAULT_MAX_MILLIDEGREES,
        mem_emergency: THERMAL_DEFAULT_MAX_MILLIDEGREES,
    };

    /// smu_v13_0_0_get_thermal_temperature_range from the SkuTable limits.
    pub fn from_pptable(info: &PptableInfo) -> TemperatureLimits {
        let crit = |index: usize| info.temperature_limit[index] as i64 * MILLI;
        let emergency = |index: usize| (info.temperature_limit[index] as i64 + CTF_OFFSET_C) * MILLI;
        TemperatureLimits {
            min: THERMAL_MIN_MILLIDEGREES,
            edge_crit: crit(0),
            edge_emergency: emergency(0),
            hotspot_crit: crit(1),
            hotspot_emergency: emergency(1),
            mem_crit: crit(2),
            mem_emergency: emergency(2),
        }
    }
}

/// The hwmon attributes, numbered as kernel/power_bridge.c passes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HwmonAttr {
    TempEdge = 0,
    TempEdgeCrit = 1,
    TempEdgeCritHyst = 2,
    TempEdgeEmergency = 3,
    TempJunction = 4,
    TempJunctionCrit = 5,
    TempJunctionCritHyst = 6,
    TempJunctionEmergency = 7,
    TempMem = 8,
    TempMemCrit = 9,
    TempMemCritHyst = 10,
    TempMemEmergency = 11,
    Pwm1 = 12,
    Pwm1Enable = 13,
    Pwm1Min = 14,
    Pwm1Max = 15,
    Fan1Input = 16,
    Fan1Min = 17,
    Fan1Max = 18,
    Fan1Target = 19,
    Fan1Enable = 20,
    In0Input = 21,
    Power1Average = 22,
    Power1Cap = 23,
    Power1CapMax = 24,
    Power1CapMin = 25,
    Power1CapDefault = 26,
    Freq1Input = 27,
    Freq2Input = 28,
}

impl HwmonAttr {
    /// Decodes an attribute number from the bridge.
    pub fn from_u32(value: u32) -> Result<HwmonAttr> {
        const ALL: [HwmonAttr; 29] = [
            HwmonAttr::TempEdge,
            HwmonAttr::TempEdgeCrit,
            HwmonAttr::TempEdgeCritHyst,
            HwmonAttr::TempEdgeEmergency,
            HwmonAttr::TempJunction,
            HwmonAttr::TempJunctionCrit,
            HwmonAttr::TempJunctionCritHyst,
            HwmonAttr::TempJunctionEmergency,
            HwmonAttr::TempMem,
            HwmonAttr::TempMemCrit,
            HwmonAttr::TempMemCritHyst,
            HwmonAttr::TempMemEmergency,
            HwmonAttr::Pwm1,
            HwmonAttr::Pwm1Enable,
            HwmonAttr::Pwm1Min,
            HwmonAttr::Pwm1Max,
            HwmonAttr::Fan1Input,
            HwmonAttr::Fan1Min,
            HwmonAttr::Fan1Max,
            HwmonAttr::Fan1Target,
            HwmonAttr::Fan1Enable,
            HwmonAttr::In0Input,
            HwmonAttr::Power1Average,
            HwmonAttr::Power1Cap,
            HwmonAttr::Power1CapMax,
            HwmonAttr::Power1CapMin,
            HwmonAttr::Power1CapDefault,
            HwmonAttr::Freq1Input,
            HwmonAttr::Freq2Input,
        ];
        ALL.get(value as usize).copied().ok_or(Error::InvalidArgument)
    }

    /// The fan files hwmon_attributes_visible hides when the board has no fan.
    pub const fn is_fan(self) -> bool {
        matches!(
            self,
            HwmonAttr::Pwm1
                | HwmonAttr::Pwm1Enable
                | HwmonAttr::Pwm1Min
                | HwmonAttr::Pwm1Max
                | HwmonAttr::Fan1Input
                | HwmonAttr::Fan1Min
                | HwmonAttr::Fan1Max
                | HwmonAttr::Fan1Target
                | HwmonAttr::Fan1Enable
        )
    }
}

/// One power source's PPT0 range (smu_ppt_limit_range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PptRange {
    pub default_value: u32,
    pub min: u32,
    pub max: u32,
    pub od_min: u32,
    pub od_max: u32,
}

/// Sensors, fan and power-limit state of one device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensorState {
    pub metrics: Metrics,
    pub metrics_time_ms: u64,
    pub metrics_valid: bool,
    pub limits: TemperatureLimits,
    /// ppt_limits.range[AC] and [DC].
    pub ppt: [PptRange; 2],
    /// user_dpm_profile: power limit per source (0 = never set), fan mode and speeds.
    pub user_ppt: [u32; 2],
    pub fan_mode: FanMode,
    pub user_fan_mode: FanMode,
    pub user_fan_pwm: u32,
    pub user_fan_rpm: u32,
    pub ac_power: bool,
}

impl SensorState {
    pub const INITIAL: SensorState = SensorState {
        metrics: Metrics {
            curr_clock: [0; PPCLK_COUNT as usize],
            avg_gfxclk_pre_ds: 0,
            avg_gfxclk_post_ds: 0,
            avg_fclk_pre_ds: 0,
            avg_fclk_post_ds: 0,
            avg_memclk_pre_ds: 0,
            avg_memclk_post_ds: 0,
            avg_vclk: [0; 2],
            avg_dclk: [0; 2],
            avg_voltage_gfx: 0,
            gfx_activity: 0,
            uclk_activity: 0,
            vcn_activity: [0; 2],
            socket_power_w: 0,
            temp_edge: 0,
            temp_hotspot: 0,
            temp_mem: 0,
            temp_vr_gfx: 0,
            temp_vr_soc: 0,
            pcie_rate: 0,
            pcie_width: 0,
            fan_pwm_percent: 0,
            fan_rpm: 0,
            throttler_status: 0,
            serial: 0,
        },
        metrics_time_ms: 0,
        metrics_valid: false,
        limits: TemperatureLimits::DEFAULT,
        ppt: [PptRange { default_value: 0, min: 0, max: 0, od_min: 0, od_max: 0 }; 2],
        user_ppt: [0; 2],
        fan_mode: FanMode::Auto,
        user_fan_mode: FanMode::Auto,
        user_fan_pwm: 0,
        user_fan_rpm: 0,
        ac_power: true,
    };

    /// smu_v13_0_0_init_ppt_limits: PPT0 from the SkuTable socket and message limits,
    /// widened by the OverDrive power percentage when the PPT OD feature exists.
    pub fn init_ppt_limits(&mut self, info: &PptableInfo) {
        let (upper, lower) = if feature_supported(info, OD_FEATURE_PPT) {
            (info.od_power_percent_max, info.od_power_percent_min)
        } else {
            (0, 0)
        };

        for source in 0..2 {
            let pp = info.socket_power_limit[source] as u32;
            let msg = info.msg_power_limit[source] as u32;
            let (low, high) = (pp.min(msg), pp.max(msg));
            let min = low * PERCENT.saturating_sub(lower) / PERCENT;
            let non_od_max = if msg != 0 { msg } else { high };
            self.ppt[source] =
                PptRange { default_value: pp, min, max: non_od_max, od_min: min, od_max: high * (PERCENT + upper) / PERCENT };
        }
    }

    fn source(&self) -> usize {
        if self.ac_power {
            POWER_SOURCE_AC as usize
        } else {
            POWER_SOURCE_DC as usize
        }
    }

    /// smu_cmn_get_metrics_table: refetches when older than a millisecond.
    pub fn refresh<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        now_ms: u64,
        bypass_cache: bool,
    ) -> Result<&Metrics> {
        let stale = !self.metrics_valid || now_ms.saturating_sub(self.metrics_time_ms) > METRICS_TTL_MS;
        if bypass_cache || stale {
            let mut bytes = [0u8; METRICS_BYTES];
            read_table(hw, mailbox, table_offset, TABLE_SMU_METRICS, 0, &mut bytes)?;
            self.metrics = Metrics::parse(&bytes);
            self.metrics_time_ms = now_ms;
            self.metrics_valid = true;
        }
        Ok(&self.metrics)
    }

    /// smu_v13_0_get_ppt_limit (and the 13.0.0 OD scaling): GetPptLimit with the power
    /// source in the high half; a positive OD PPT raises it by that percentage.
    pub fn current_ppt_limit<H: Hardware + GpuMemory + ?Sized>(
        &self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        enabled: u64,
        od_enabled: bool,
    ) -> Result<u32> {
        if enabled & features::PPT == 0 {
            return Err(Error::InvalidArgument);
        }
        let source = if self.ac_power { POWER_SOURCE_AC } else { POWER_SOURCE_DC };
        let limit = mailbox.send(hw, PPSMC_MSG_GET_PPT_LIMIT, source << 16)?;
        let ppt = if od_enabled { OverdriveState::read_ppt(hw, mailbox, table_offset)? } else { 0 };
        Ok(if ppt > 0 { limit * (PERCENT + ppt as u32) / PERCENT } else { limit })
    }

    /// smu_set_ppt_limit with smu_v13_0_0_set_ppt_limit: range-checked; above the
    /// message limit the excess becomes the OD PPT percentage when OD is enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn set_ppt_limit<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        info: &PptableInfo,
        overdrive: &mut OverdriveState,
        enabled: u64,
        od_enabled: bool,
        limit: u32,
        restoring: bool,
    ) -> Result<()> {
        let source = self.source();
        let range = self.ppt[source];
        let (min, max) = if od_enabled { (range.od_min, range.od_max) } else { (range.min, range.max) };
        if limit > max || limit < min {
            return Err(Error::InvalidArgument);
        }
        if enabled & features::PPT == 0 {
            return Err(Error::NotSupported);
        }

        let msg_limit = info.msg_power_limit[POWER_SOURCE_AC as usize] as u32;
        if limit <= msg_limit {
            if od_enabled && OverdriveState::read_ppt(hw, mailbox, table_offset)? != 0 {
                overdrive.upload_ppt(hw, mailbox, table_offset, info, 0)?;
            }
            mailbox.send(hw, PPSMC_MSG_SET_PPT_LIMIT, limit)?;
        } else if od_enabled && msg_limit != 0 {
            mailbox.send(hw, PPSMC_MSG_SET_PPT_LIMIT, msg_limit)?;
            let ppt = (limit * PERCENT / msg_limit) as i32 - PERCENT as i32;
            overdrive.upload_ppt(hw, mailbox, table_offset, info, ppt as i16)?;
        } else {
            return Err(Error::InvalidArgument);
        }

        if !restoring {
            self.user_ppt[source] = limit;
        }
        Ok(())
    }

    /// smu_v13_0_set_fan_control_mode: none runs the fan at full PWM, manual stops the
    /// FAN_CONTROL feature, auto restarts it.
    pub fn set_fan_mode<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        supported: u64,
        mode: FanMode,
        restoring: bool,
    ) -> Result<()> {
        match mode {
            FanMode::None => self.set_fan_pwm(hw, mailbox, supported, PWM_MAX, true)?,
            FanMode::Manual => auto_fan_control(hw, mailbox, supported, false)?,
            FanMode::Auto => auto_fan_control(hw, mailbox, supported, true)?,
        }
        self.fan_mode = mode;
        if !restoring {
            self.user_fan_mode = mode;
            if mode != FanMode::Manual {
                self.user_fan_pwm = 0;
                self.user_fan_rpm = 0;
            }
        }
        Ok(())
    }

    /// smu_v13_0_set_fan_speed_pwm: PMFW lets go of the fan, then the static duty is
    /// speed scaled to FMAX_DUTY100.
    pub fn set_fan_pwm<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        supported: u64,
        speed: u32,
        restoring: bool,
    ) -> Result<()> {
        let speed = speed.min(PWM_MAX);
        auto_fan_control(hw, mailbox, supported, false)?;

        let duty100 = cg_fdo_ctrl1::FMAX_DUTY100.get(hw.read(CG_FDO_CTRL1)?);
        if duty100 == 0 {
            return Err(Error::InvalidArgument);
        }
        let duty = (speed as u64 * duty100 as u64 / PWM_MAX as u64) as u32;
        let ctrl0 = hw.read(CG_FDO_CTRL0)?;
        hw.write(CG_FDO_CTRL0, cg_fdo_ctrl0::FDO_STATIC_DUTY.set(ctrl0, duty))?;
        set_fan_static_mode(hw, FDO_PWM_MODE_STATIC)?;

        if !restoring {
            self.user_fan_pwm = speed;
            self.user_fan_rpm = 0;
        }
        Ok(())
    }

    /// smu_v13_0_set_fan_speed_rpm: the tach target period for the speed.
    pub fn set_fan_rpm<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        supported: u64,
        rpm: u32,
        restoring: bool,
    ) -> Result<()> {
        if rpm == 0 || rpm > u32::MAX / TACH_EDGES_PER_REV as u32 {
            return Err(Error::InvalidArgument);
        }
        auto_fan_control(hw, mailbox, supported, false)?;

        let period = (TACH_PERIOD_SCALE * TACH_CRYSTAL_10KHZ / (TACH_EDGES_PER_REV * rpm as u64)) as u32;
        let tach = hw.read(CG_TACH_CTRL)?;
        hw.write(CG_TACH_CTRL, cg_tach_ctrl::TARGET_PERIOD.set(tach, period))?;
        set_fan_static_mode(hw, FDO_PWM_MODE_STATIC_RPM)?;

        if !restoring {
            self.user_fan_rpm = rpm;
            self.user_fan_pwm = 0;
        }
        Ok(())
    }

    /// smu_v13_0_get_fan_control_mode: manual whenever FAN_CONTROL is not running.
    pub fn fan_control_mode(&self, enabled: u64) -> FanMode {
        if enabled & features::FAN_CONTROL == 0 {
            FanMode::Manual
        } else {
            FanMode::Auto
        }
    }

    /// Reads one hwmon channel from fresh metrics and the stored limits.
    pub fn read_hwmon(&self, attr: HwmonAttr, enabled: u64, fan_max_rpm: u16) -> Result<i64> {
        let m = &self.metrics;
        let temp = |degrees: u16| degrees as i64 * MILLI;
        Ok(match attr {
            HwmonAttr::TempEdge => temp(m.temp_edge),
            HwmonAttr::TempJunction => temp(m.temp_hotspot),
            HwmonAttr::TempMem => temp(m.temp_mem),
            HwmonAttr::TempEdgeCrit => self.limits.edge_crit,
            HwmonAttr::TempEdgeCritHyst | HwmonAttr::TempJunctionCritHyst | HwmonAttr::TempMemCritHyst => {
                self.limits.min
            }
            HwmonAttr::TempEdgeEmergency => self.limits.edge_emergency,
            HwmonAttr::TempJunctionCrit => self.limits.hotspot_crit,
            HwmonAttr::TempJunctionEmergency => self.limits.hotspot_emergency,
            HwmonAttr::TempMemCrit => self.limits.mem_crit,
            HwmonAttr::TempMemEmergency => self.limits.mem_emergency,
            HwmonAttr::Pwm1 => (m.fan_pwm_percent as u32 * PWM_MAX / PERCENT).min(PWM_MAX) as i64,
            HwmonAttr::Pwm1Enable => self.fan_control_mode(enabled).hwmon_value(),
            HwmonAttr::Pwm1Min => 0,
            HwmonAttr::Pwm1Max => PWM_MAX as i64,
            HwmonAttr::Fan1Input | HwmonAttr::Fan1Target => m.fan_rpm as i64,
            HwmonAttr::Fan1Min => 0,
            HwmonAttr::Fan1Max => fan_max_rpm as i64,
            HwmonAttr::Fan1Enable => {
                if self.fan_control_mode(enabled) == FanMode::Auto {
                    0
                } else {
                    1
                }
            }
            HwmonAttr::In0Input => m.avg_voltage_gfx as i64,
            HwmonAttr::Power1Average => m.socket_power_w as i64 * MICRO,
            HwmonAttr::Freq1Input => m.average_gfxclk() as i64 * MICRO,
            HwmonAttr::Freq2Input => m.curr_clock[crate::ip::smu13::PPCLK_UCLK as usize] as i64 * MICRO,
            HwmonAttr::Power1Cap | HwmonAttr::Power1CapMax | HwmonAttr::Power1CapMin | HwmonAttr::Power1CapDefault => {
                return Err(Error::InvalidArgument)
            }
        })
    }

    /// The PPT0 range values for power1_cap_max, _min and _default (watts).
    pub fn ppt_bound(&self, attr: HwmonAttr, od_enabled: bool) -> Result<u32> {
        let range = self.ppt[self.source()];
        match attr {
            HwmonAttr::Power1CapMax => Ok(if od_enabled { range.od_max } else { range.max }),
            HwmonAttr::Power1CapMin => Ok(if od_enabled { range.od_min } else { range.min }),
            HwmonAttr::Power1CapDefault => Ok(range.default_value),
            _ => Err(Error::InvalidArgument),
        }
    }
}

/// smu_v13_0_auto_fan_control: starts or stops FAN_CONTROL when the SKU has it.
fn auto_fan_control<H: Hardware + ?Sized>(
    hw: &mut H,
    mailbox: &mut SmuMailbox,
    supported: u64,
    enable: bool,
) -> Result<()> {
    if supported & features::FAN_CONTROL == 0 {
        return Ok(());
    }
    mailbox.update_features(hw, features::FAN_CONTROL, enable)
}

/// smu_v13_0_set_fan_static_mode: TMIN 0, then the PWM mode.
fn set_fan_static_mode<H: Hardware + ?Sized>(hw: &mut H, mode: u32) -> Result<()> {
    let value = cg_fdo_ctrl2::TMIN.set(hw.read(CG_FDO_CTRL2)?, 0);
    hw.write(CG_FDO_CTRL2, value)?;
    let value = cg_fdo_ctrl2::FDO_PWM_MODE.set(hw.read(CG_FDO_CTRL2)?, mode);
    hw.write(CG_FDO_CTRL2, value)
}
