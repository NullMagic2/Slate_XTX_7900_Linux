//! Module: slate_xtx::power
//! Purpose: the SMU 13.0.0 IP block and the device power manager: bring-up, suspend,
//! resume, the power sysfs and hwmon files, GFXOFF and runtime PM entry points.
//! Created: 2026-12-09
//! Ported from: amdgpu_smu.c (smu_hw_init, smu_smc_hw_setup, smu_late_init, smu_suspend,
//! smu_resume, smu_hw_fini, smu_restore_dpm_user_profile), smu_v13_0.c, smu_v13_0_0_ppt.c
//! and amdgpu_pm.c, Linux 7.4-rc6.
//! Architecture: Smu13Block sits in the device lifecycle right after PSP, so probe, Mode1
//! re-init and S3 resume all bring PMFW up through it. Everything runs under the device
//! lock; the kernel layer only formats and delivers sysfs, hwmon and the delayed works.

pub mod dpm;
pub mod gfxoff;
pub mod idle_mclk;
pub mod overdrive;
pub mod profiles;
pub mod runpm;
pub mod sensors;
pub mod smu_i2c;
pub mod tables;

use core::fmt::{self, Write};

use crate::device::ip::{BlockType, IpBlock, LifecycleHooks};
use crate::error::{Error, Result};
use crate::ip::smu13::{self, features, SmuMailbox};
use crate::ip::Hardware;
use crate::power::dpm::{parse_level_mask, BootClocks, ClockDomain, DpmContext, PerfLevel, ALL_DOMAINS};
use crate::power::gfxoff::{GfxoffAction, GfxoffControl, GFXOFF_MIN_PMFW};
use crate::power::idle_mclk::{DisplayConfig, IdleMclkDecision, IdleMclkPolicy};
use crate::power::overdrive::{parse_clk_voltage, parse_fan_file, OdFanFile, OverdriveState};
use crate::power::profiles::{parse_profile_write, ProfileState};
use crate::power::runpm::BacoState;
use crate::power::sensors::{FanMode, HwmonAttr, Metrics, SensorState, TemperatureLimits};
use crate::power::tables::{PptableInfo, BOARD_TABLE_BYTES, DRIVER_TABLE_ALIGN, DRIVER_TABLE_BYTES};
use crate::submit::GpuMemory;
use crate::vbios::atom::AtomBios;

/// amdgpu_pp_feature_mask bits (PP_*_MASK in amd_shared.h) and the upstream default,
/// which leaves OverDrive and GFX DCS off.
pub const PP_SCLK_DPM_MASK: u32 = 0x1;
pub const PP_MCLK_DPM_MASK: u32 = 0x2;
pub const PP_PCIE_DPM_MASK: u32 = 0x4;
pub const PP_SCLK_DEEP_SLEEP_MASK: u32 = 0x8;
pub const PP_ULV_MASK: u32 = 0x100;
pub const PP_SOCCLK_DPM_MASK: u32 = 0x1000;
pub const PP_OVERDRIVE_MASK: u32 = 0x4000;
pub const PP_GFXOFF_MASK: u32 = 0x8000;
pub const PP_FEATURE_MASK_DEFAULT: u32 = 0xfff7_bfff;

/// amdgpu_pg_mask bits for ATHUB and MMHUB power gating (AMD_PG_SUPPORT_*).
const PG_SUPPORT_ATHUB: u32 = crate::ip::soc21::pg::ATHUB;
const PG_SUPPORT_MMHUB: u32 = crate::ip::soc21::pg::MMHUB;

/// The VBIOS data tables the SMU reads (atom_master_list_of_data_tables_v2_1 slots).
const DATA_TABLE_SMC_DPM_INFO: usize = 2;
const DATA_TABLE_FIRMWAREINFO: usize = 4;
const DATA_TABLE_SMU_INFO: usize = 8;
/// atom_firmware_info_v3 boot clocks and the smu_info v3.6 and v4.0 boot clocks.
const FIRMWAREINFO_BOOTUP_SCLK: usize = 8;
const FIRMWAREINFO_BOOTUP_MCLK: usize = 12;
const SMU_INFO_BOOTUP_SOCCLK: usize = 40;
const SMU_INFO_BOOTUP_FCLK: usize = 72;
const SMU_INFO_V3_6_BOOTUP_VCLK: usize = 176;
const SMU_INFO_V3_6_BOOTUP_DCLK: usize = 180;
const SMU_INFO_V4_0_BOOTUP_DCEFCLK: usize = 56;
const SMU_INFO_V4_0_BOOTUP_DCLK0: usize = 196;
const SMU_INFO_V4_0_BOOTUP_VCLK0: usize = 200;
/// atom_common_table_header bytes before BoardTable_t in atom_smc_dpm_info_table_13_0_0.
const ATOM_TABLE_HEADER_BYTES: usize = 4;

/// The module parameters power reads (runpm, ppfeaturemask, cg_mask, pg_mask).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerParams {
    pub runpm: i32,
    pub pp_feature_mask: u32,
    pub cg_mask: u64,
    pub pg_mask: u32,
}

impl PowerParams {
    pub const DEFAULT: PowerParams = PowerParams {
        runpm: runpm::RUNPM_PARAM_AUTO,
        pp_feature_mask: PP_FEATURE_MASK_DEFAULT,
        cg_mask: u64::MAX,
        pg_mask: u32::MAX,
    };
}

impl Default for PowerParams {
    fn default() -> Self {
        PowerParams::DEFAULT
    }
}

/// What the SMU block needs from the device beyond registers and VRAM.
pub trait PowerContext: Hardware + GpuMemory + LifecycleHooks {
    fn power_params(&self) -> PowerParams;
    /// Monotonic milliseconds, for the metrics cache.
    fn power_now_ms(&mut self) -> u64;
    fn power_sleep_ms(&mut self, milliseconds: u32);
    /// The PCIe generation index (0 = GEN1) and width code (6 = x16) the platform allows.
    fn pcie_link_caps(&mut self) -> (u8, u8);
    /// adev->scpm_enabled: PSP, not the driver, hands PMFW its tables.
    fn scpm_enabled(&mut self) -> bool;
    /// power_supply_is_system_supplied.
    fn ac_power(&mut self) -> bool;
    /// The blocks come back from S3, runtime PM or a reset (in_suspend or in recovery).
    fn power_restarting(&self) -> bool;
    /// adev->in_runpm: the pptable from before is reused.
    fn in_runpm(&self) -> bool {
        false
    }
}

/// The power sysfs files, numbered as kernel/power_bridge.c passes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PowerSysfsAttr {
    ForcePerfLevel = 0,
    PpDpmSclk = 1,
    PpDpmMclk = 2,
    PpDpmSocclk = 3,
    PpDpmFclk = 4,
    PpDpmVclk = 5,
    PpDpmVclk1 = 6,
    PpDpmDclk = 7,
    PpDpmDclk1 = 8,
    PpDpmDcefclk = 9,
    PpDpmPcie = 10,
    PowerProfileMode = 11,
    OdClkVoltage = 12,
    GpuBusyPercent = 13,
    MemBusyPercent = 14,
    VcnBusyPercent = 15,
    PpFeatures = 16,
    UniqueId = 17,
    FanCurve = 18,
    AcousticLimit = 19,
    AcousticTarget = 20,
    FanTargetTemperature = 21,
    FanMinimumPwm = 22,
    FanZeroRpmEnable = 23,
    FanZeroRpmStopTemp = 24,
}

/// Every sysfs attribute in number order.
const SYSFS_ATTRS: [PowerSysfsAttr; 25] = [
    PowerSysfsAttr::ForcePerfLevel,
    PowerSysfsAttr::PpDpmSclk,
    PowerSysfsAttr::PpDpmMclk,
    PowerSysfsAttr::PpDpmSocclk,
    PowerSysfsAttr::PpDpmFclk,
    PowerSysfsAttr::PpDpmVclk,
    PowerSysfsAttr::PpDpmVclk1,
    PowerSysfsAttr::PpDpmDclk,
    PowerSysfsAttr::PpDpmDclk1,
    PowerSysfsAttr::PpDpmDcefclk,
    PowerSysfsAttr::PpDpmPcie,
    PowerSysfsAttr::PowerProfileMode,
    PowerSysfsAttr::OdClkVoltage,
    PowerSysfsAttr::GpuBusyPercent,
    PowerSysfsAttr::MemBusyPercent,
    PowerSysfsAttr::VcnBusyPercent,
    PowerSysfsAttr::PpFeatures,
    PowerSysfsAttr::UniqueId,
    PowerSysfsAttr::FanCurve,
    PowerSysfsAttr::AcousticLimit,
    PowerSysfsAttr::AcousticTarget,
    PowerSysfsAttr::FanTargetTemperature,
    PowerSysfsAttr::FanMinimumPwm,
    PowerSysfsAttr::FanZeroRpmEnable,
    PowerSysfsAttr::FanZeroRpmStopTemp,
];

impl PowerSysfsAttr {
    pub fn from_u32(value: u32) -> Result<PowerSysfsAttr> {
        SYSFS_ATTRS.get(value as usize).copied().ok_or(Error::InvalidArgument)
    }

    /// The DPM table and video instance behind a pp_dpm_* file.
    const fn clock(self) -> Option<(ClockDomain, u32)> {
        match self {
            PowerSysfsAttr::PpDpmSclk => Some((ClockDomain::Gfx, 0)),
            PowerSysfsAttr::PpDpmMclk => Some((ClockDomain::Uclk, 0)),
            PowerSysfsAttr::PpDpmSocclk => Some((ClockDomain::Soc, 0)),
            PowerSysfsAttr::PpDpmFclk => Some((ClockDomain::Fclk, 0)),
            PowerSysfsAttr::PpDpmVclk => Some((ClockDomain::Vclk, 0)),
            PowerSysfsAttr::PpDpmVclk1 => Some((ClockDomain::Vclk, 1)),
            PowerSysfsAttr::PpDpmDclk => Some((ClockDomain::Dclk, 0)),
            PowerSysfsAttr::PpDpmDclk1 => Some((ClockDomain::Dclk, 1)),
            PowerSysfsAttr::PpDpmDcefclk => Some((ClockDomain::Dcef, 0)),
            _ => None,
        }
    }

    /// The gpu_od/fan_ctrl file behind an attribute.
    const fn fan_file(self) -> Option<OdFanFile> {
        match self {
            PowerSysfsAttr::FanCurve => Some(OdFanFile::FanCurve),
            PowerSysfsAttr::AcousticLimit => Some(OdFanFile::AcousticLimit),
            PowerSysfsAttr::AcousticTarget => Some(OdFanFile::AcousticTarget),
            PowerSysfsAttr::FanTargetTemperature => Some(OdFanFile::FanTargetTemperature),
            PowerSysfsAttr::FanMinimumPwm => Some(OdFanFile::FanMinimumPwm),
            PowerSysfsAttr::FanZeroRpmEnable => Some(OdFanFile::FanZeroRpmEnable),
            PowerSysfsAttr::FanZeroRpmStopTemp => Some(OdFanFile::FanZeroRpmStopTemp),
            _ => None,
        }
    }
}

/// The pp_features column header ("%-2s. %-20s  %-3s : %-s").
const FEATURES_HEADER: &str = "No. Feature               Bit : State";

/// FEATURE_*_BIT names of smu13_driver_if_v13_0_0.h, for pp_features.
const FEATURE_NAMES: [&str; 50] = [
    "FW_DATA_READ",
    "DPM_GFXCLK",
    "DPM_GFX_POWER_OPTIMIZER",
    "DPM_UCLK",
    "DPM_FCLK",
    "DPM_SOCCLK",
    "DPM_MP0CLK",
    "DPM_LINK",
    "DPM_DCN",
    "VMEMP_SCALING",
    "VDDIO_MEM_SCALING",
    "DS_GFXCLK",
    "DS_SOCCLK",
    "DS_FCLK",
    "DS_LCLK",
    "DS_DCFCLK",
    "DS_UCLK",
    "GFX_ULV",
    "FW_DSTATE",
    "GFXOFF",
    "BACO",
    "MM_DPM",
    "SOC_MPCLK_DS",
    "BACO_MPCLK_DS",
    "THROTTLERS",
    "SMARTSHIFT",
    "GTHR",
    "ACDC",
    "VR0HOT",
    "FW_CTF",
    "FAN_CONTROL",
    "GFX_DCS",
    "GFX_READ_MARGIN",
    "LED_DISPLAY",
    "GFXCLK_SPREAD_SPECTRUM",
    "OUT_OF_BAND_MONITOR",
    "OPTIMIZED_VMIN",
    "GFX_IMU",
    "BOOT_TIME_CAL",
    "GFX_PCC_DFLL",
    "SOC_CG",
    "DF_CSTATE",
    "GFX_EDC",
    "BOOT_POWER_OPT",
    "CLOCK_POWER_DOWN_BYPASS",
    "DS_VCN",
    "BACO_CG",
    "MEM_TEMP_READ",
    "ATHUB_MMHUB_PG",
    "SOC_PCC",
];

/// Maximum concurrent open DRM fds holding a per-application power profile vote.
pub const MAX_APP_POWER_VOTES: usize = 32;

/// Per-device power state: everything the SMU block and the power files own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerManager {
    pub mailbox: SmuMailbox,
    pub params: PowerParams,
    /// The 16 KiB driver table (a kernel VRAM offset).
    pub driver_table: Option<u64>,
    pub info: PptableInfo,
    pub pptable_loaded: bool,
    pub boot: BootClocks,
    pub board_table: [u8; BOARD_TABLE_BYTES],
    pub board_table_valid: bool,
    /// The VBIOS scratch register base (bios_scratch_reg_offset), for BACO exit.
    pub bios_scratch_dword: u32,
    pub scpm: bool,
    /// SMU_FEATURE_LIST_ALLOWED and _SUPPORTED (what PMFW enabled at setup).
    pub allowed: u64,
    pub supported: u64,
    pub dpm: DpmContext,
    pub od: OverdriveState,
    /// smu->od_enabled: ppfeaturemask asks for OverDrive and the SKU has limits.
    pub od_enabled: bool,
    pub profiles: ProfileState,
    /// One driver-owned COMPUTE reference across all KFD clients, independent of sysfs.
    kfd_compute_active: bool,
    /// Open DRM file votes `(file_id + 1, plan_code)` (`1=saver, 2=balanced, 3=gaming, 4=compute`).
    app_power_votes: [(u32, u8); MAX_APP_POWER_VOTES],
    /// Hardware-measured dynamic 3D/performance boost in Balanced/Gaming (Auto):
    /// uses non-compositor submission bursts only as a zero-I/O pre-filter, then
    /// verifies actual SMU GPU/memory load before promoting clocks, disabling GPO,
    /// or holding GFXOFF off so simple desktop apps stay cool and quiet.
    gfx_boost_wanted: bool,
    gfx_boost_probe_due: bool,
    gfx_boost_clock_retry: bool,
    gfx_boost_gpo_off: bool,
    gfx_boost_profile: Option<usize>,
    gfx_boost_heavy_streak: u8,
    gfx_boost_burst: u16,
    gfx_boost_window_ms: u64,
    gfx_boost_last_submit_ms: u64,
    gfx_boost_heavy_ms: u64,
    gfx_boost_last_probe_ms: Option<u64>,
    pub sensors: SensorState,
    pub idle_mclk: IdleMclkPolicy,
    pub baco: BacoState,
    /// adev->pm.dpm_enabled.
    pub dpm_enabled: bool,
    pub unique_id: u64,
    pub hw_inits: u64,
}

impl PowerManager {
    pub const INITIAL: PowerManager = PowerManager {
        mailbox: SmuMailbox::EMPTY,
        params: PowerParams::DEFAULT,
        driver_table: None,
        info: PptableInfo {
            platform_caps: 0,
            thermal_controller_type: 0,
            software_shutdown_temp: 0,
            od_power_percent_max: 0,
            od_power_percent_min: 0,
            features_to_run: 0,
            socket_power_limit: [0; 2],
            msg_power_limit: [0; 2],
            base_clock_ac: 0,
            game_clock_ac: 0,
            od_min: tables::OdLimits::ZERO,
            od_max: tables::OdLimits::ZERO,
            pcie_gen: [0; tables::NUM_LINK_LEVELS],
            pcie_lane: [0; tables::NUM_LINK_LEVELS],
            lclk_mhz: [0; tables::NUM_LINK_LEVELS],
            fan_maximum_rpm: 0,
            mgpu_acoustic_limit_rpm: 0,
            fan_abnormal_offset: 0,
            temperature_limit: [0; 3],
        },
        pptable_loaded: false,
        boot: BootClocks { gfxclk: 0, uclk: 0, socclk: 0, dcefclk: 0, vclk: 0, dclk: 0, fclk: 0 },
        board_table: [0; BOARD_TABLE_BYTES],
        board_table_valid: false,
        bios_scratch_dword: 0,
        scpm: false,
        allowed: 0,
        supported: 0,
        dpm: DpmContext::EMPTY,
        od: OverdriveState::EMPTY,
        od_enabled: false,
        profiles: ProfileState::INITIAL,
        kfd_compute_active: false,
        app_power_votes: [(0, 0); MAX_APP_POWER_VOTES],
        gfx_boost_wanted: false,
        gfx_boost_probe_due: false,
        gfx_boost_clock_retry: false,
        gfx_boost_gpo_off: false,
        gfx_boost_profile: None,
        gfx_boost_heavy_streak: 0,
        gfx_boost_burst: 0,
        gfx_boost_window_ms: 0,
        gfx_boost_last_submit_ms: 0,
        gfx_boost_heavy_ms: 0,
        gfx_boost_last_probe_ms: None,
        sensors: SensorState::INITIAL,
        idle_mclk: IdleMclkPolicy::INITIAL,
        baco: BacoState::INITIAL,
        dpm_enabled: false,
        unique_id: 0,
        hw_inits: 0,
    };

    /// Clears the slot at remove, field by field (no whole-struct temporary).
    pub fn reset(&mut self) {
        self.mailbox = SmuMailbox::EMPTY;
        self.params = PowerParams::DEFAULT;
        self.driver_table = None;
        self.info = PptableInfo::default();
        self.pptable_loaded = false;
        self.boot = BootClocks::default();
        self.board_table_valid = false;
        self.bios_scratch_dword = 0;
        self.scpm = false;
        self.allowed = 0;
        self.supported = 0;
        self.dpm = DpmContext::EMPTY;
        self.od = OverdriveState::EMPTY;
        self.od_enabled = false;
        self.profiles = ProfileState::INITIAL;
        self.kfd_compute_active = false;
        self.app_power_votes = [(0, 0); MAX_APP_POWER_VOTES];
        self.gfx_boost_wanted = false;
        self.gfx_boost_probe_due = false;
        self.gfx_boost_clock_retry = false;
        self.gfx_boost_gpo_off = false;
        self.gfx_boost_profile = None;
        self.gfx_boost_heavy_streak = 0;
        self.gfx_boost_burst = 0;
        self.gfx_boost_window_ms = 0;
        self.gfx_boost_last_submit_ms = 0;
        self.gfx_boost_heavy_ms = 0;
        self.gfx_boost_last_probe_ms = None;
        self.sensors = SensorState::INITIAL;
        self.idle_mclk = IdleMclkPolicy::INITIAL;
        self.baco = BacoState::INITIAL;
        self.dpm_enabled = false;
        self.unique_id = 0;
        self.hw_inits = 0;
    }

    fn table(&self) -> Result<u64> {
        self.driver_table.ok_or(Error::NoDevice)
    }

    /// smu_cmn_get_metrics_table as the sensors read it (INFO SENSOR, M11).
    pub fn metrics<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H, now_ms: u64) -> Result<Metrics> {
        if !self.dpm_enabled {
            return Err(Error::NotSupported);
        }
        let table = self.table()?;
        self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false).copied()
    }

    /// amdgpu_dpm_switch_power_profile (smu_switch_power_profile): a driver user such as
    /// video takes or drops a reference on a workload profile.
    pub fn switch_power_profile<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        profile: usize,
        enable: bool,
    ) -> Result<()> {
        if !self.dpm_enabled {
            return Err(Error::NotSupported);
        }
        let table = self.table()?;
        self.profiles.switch_profile(hw, &mut self.mailbox, table, profile, enable)
    }

    pub fn kfd_compute_active(&self) -> bool {
        self.kfd_compute_active
    }

    /// amdgpu_amdkfd_set_compute_idle: request the compute workload from the
    /// first live KFD queue through the last close. Only record accepted changes
    /// so a failed mailbox transaction can be retried on the next update.
    pub fn set_kfd_compute_active<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H, active: bool) -> Result<()> {
        if self.kfd_compute_active != active {
            self.switch_power_profile(hw, profiles::PROFILE_COMPUTE, active)?;
            self.kfd_compute_active = active;
        }
        Ok(())
    }

    /// Non-compositor submission burst window used as a zero-I/O pre-filter before
    /// reading SMU hardware metrics.
    pub const GFX_BOOST_WINDOW_MS: u64 = 500;
    /// Minimum non-compositor GFX/compute submits in 500 ms to schedule a read-only
    /// SMU hardware-load probe (covers heavy scenes even down to ~12 FPS while
    /// keeping idle/occasional UI interactions at zero probes).
    pub const GFX_BOOST_PROBE_SUBMITS: u16 = 6;
    /// Legacy alias kept for tests referring to the burst window count.
    pub const GFX_BOOST_MIN_SUBMITS: u16 = Self::GFX_BOOST_PROBE_SUBMITS;
    /// Minimum interval between read-only desktop load probes while unboosted.
    pub const GFX_BOOST_PROBE_INTERVAL_MS: u64 = 500;
    /// Spacing between consecutive heavy samples before promoting a moderate-heavy
    /// workload, rejecting brief UI/webpage spikes (< 250 ms).
    pub const GFX_BOOST_CONFIRM_MS: u64 = 250;
    pub const GFX_BOOST_CONFIRM_SAMPLES: u8 = 2;
    /// Periodic hardware-load recheck while boosted when submits continue, so
    /// switching from a 3D game to a 60 Hz browser releases boost cleanly.
    pub const GFX_BOOST_RECHECK_MS: u64 = 1_000;
    pub const GFX_BOOST_IDLE_MS: u64 = 5_000;

    // Hardware load thresholds separating simple desktop UI (~2-15%, 10-150 MHz)
    // from genuine 3D / performance workloads.
    pub const BALANCED_INSTANT_ACTIVITY: u16 = 75;
    pub const BALANCED_INSTANT_BUSY_MHZ: u32 = 1_000;
    pub const BALANCED_INSTANT_MEM_ACTIVITY: u16 = 75;
    pub const BALANCED_ENTER_ACTIVITY: u16 = 45;
    pub const BALANCED_ENTER_BUSY_MHZ: u32 = 500;
    pub const BALANCED_ENTER_MEM_ACTIVITY: u16 = 45;
    pub const BALANCED_SUSTAIN_ACTIVITY: u16 = 22;
    pub const BALANCED_SUSTAIN_BUSY_MHZ: u32 = 300;
    pub const BALANCED_SUSTAIN_MEM_ACTIVITY: u16 = 25;

    pub const GAMING_INSTANT_ACTIVITY: u16 = 60;
    pub const GAMING_INSTANT_BUSY_MHZ: u32 = 750;
    pub const GAMING_INSTANT_MEM_ACTIVITY: u16 = 60;
    pub const GAMING_ENTER_ACTIVITY: u16 = 30;
    pub const GAMING_ENTER_BUSY_MHZ: u32 = 350;
    pub const GAMING_ENTER_MEM_ACTIVITY: u16 = 35;
    pub const GAMING_SUSTAIN_ACTIVITY: u16 = 18;
    pub const GAMING_SUSTAIN_BUSY_MHZ: u32 = 220;
    pub const GAMING_SUSTAIN_MEM_ACTIVITY: u16 = 20;

    pub fn gfx_boost_active(&self) -> bool {
        self.gfx_boost_profile.is_some()
    }

    pub fn has_app_power_vote(&self, file: u32) -> bool {
        file.checked_add(1).is_some_and(|key| self.app_power_votes.iter().any(|slot| slot.0 == key))
    }

    fn effective_app_plan(&self) -> u8 {
        self.app_power_votes
            .iter()
            .filter(|&&(key, plan)| key != 0 && plan != 0)
            .map(|&(_, plan)| plan)
            .max()
            .unwrap_or(0)
    }

    fn target_app_override(&self) -> Option<usize> {
        match self.effective_app_plan() {
            1 => Some(profiles::PROFILE_POWERSAVING),
            2 => Some(profiles::PROFILE_BOOTUP_DEFAULT),
            3 => Some(profiles::PROFILE_FULLSCREEN3D),
            4 => Some(profiles::PROFILE_COMPUTE),
            _ => None,
        }
    }

    fn effective_base_profile(&self) -> usize {
        self.profiles.app_override.unwrap_or(self.profiles.user_profile)
    }

    fn balanced_boost_eligible(&self) -> bool {
        self.dpm_enabled
            && self.dpm.level == PerfLevel::Auto
            && matches!(
                self.effective_base_profile(),
                profiles::PROFILE_BOOTUP_DEFAULT | profiles::PROFILE_FULLSCREEN3D
            )
    }

    /// Updates the in-memory per-application power vote without touching hardware.
    /// Returns `true` when the effective profile override changed and `sync_app_power`
    /// must apply the transition with GFX awake.
    pub fn update_app_power_vote(&mut self, file: u32, plan: u8) -> Result<bool> {
        let key = file.checked_add(1).ok_or(Error::InvalidArgument)?;
        if plan > 4 {
            return Err(Error::InvalidArgument);
        }
        if plan == 0 {
            let mut cleared = false;
            for slot in &mut self.app_power_votes {
                if slot.0 == key {
                    *slot = (0, 0);
                    cleared = true;
                }
            }
            return Ok(cleared && self.profiles.app_override != self.target_app_override());
        }
        if let Some(existing) = self.app_power_votes.iter_mut().find(|slot| slot.0 == key) {
            existing.1 = plan;
        } else if let Some(empty) = self.app_power_votes.iter_mut().find(|slot| slot.0 == 0) {
            *empty = (key, plan);
        } else {
            return Err(Error::NoSpace);
        }
        Ok(self.profiles.app_override != self.target_app_override())
    }

    pub fn sync_app_power<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        let target = self.target_app_override();
        if self.profiles.app_override == target {
            return Ok(());
        }
        self.profiles.app_override = target;
        self.sync_game_clock(hw)?;
        if self.dpm_enabled && !matches!(self.dpm.level, PerfLevel::Manual | PerfLevel::PerfDeterminism) {
            let table = self.table()?;
            self.profiles.bump(hw, &mut self.mailbox, table, None)?;
        }
        Ok(())
    }

    /// Sets or clears (`plan == 0`) a per-application power plan tied to `file`.
    pub fn set_app_power_plan<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        file: u32,
        plan: u8,
    ) -> Result<()> {
        if self.update_app_power_vote(file, plan)? {
            self.sync_app_power(hw)?;
        }
        Ok(())
    }

    /// A paced game can be idle between frames even when each frame is clock limited.
    /// Request only a soft GFX minimum, leaving the maximum and other domains on Auto.
    fn set_game_clock<H: Hardware + ?Sized>(&mut self, hw: &mut H, boost: bool) -> Result<()> {
        if !self.dpm_enabled || self.dpm.level != PerfLevel::Auto || self.supported & features::DPM_GFXCLK == 0 {
            return Ok(());
        }
        let gaming = self.effective_base_profile() == profiles::PROFILE_FULLSCREEN3D;
        let gfx = &mut self.dpm.pstates[ClockDomain::Gfx as usize];
        if gfx.peak <= gfx.min {
            return Ok(());
        }
        let target = if !boost {
            gfx.min
        } else if gaming {
            gfx.peak
        } else if self.info.base_clock_ac == 0 {
            // Without a board base clock, keep Balanced below the game clock.
            (gfx.peak * 4 / 5).max(gfx.min)
        } else {
            gfx.standard.clamp(gfx.min, gfx.peak)
        };
        if gfx.curr_min != target {
            // Zero gives control of the minimum back to PMFW, as in PerfLevel::Auto.
            let mhz = if target == gfx.min { 0 } else { target };
            self.mailbox.set_soft_freq(hw, smu13::PPCLK_GFXCLK, mhz, false)?;
            gfx.curr_min = target;
        }
        Ok(())
    }

    fn sync_game_clock<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        if !self.balanced_boost_eligible() {
            self.drop_gfx_boost(hw)?;
        } else if self.gfx_boost_active() {
            self.set_game_clock(hw, true)?;
        }
        Ok(())
    }

    pub fn drop_gfx_boost<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        self.gfx_boost_wanted = false;
        self.gfx_boost_probe_due = false;
        self.gfx_boost_clock_retry = false;
        self.gfx_boost_heavy_streak = 0;
        self.gfx_boost_burst = 0;
        if let Some(profile) = self.gfx_boost_profile {
            // Retain the workload reference until the firmware accepts the release.
            self.set_game_clock(hw, false)?;
            let table = self.table()?;
            self.profiles.clear_game_boost(hw, &mut self.mailbox, table, profile)?;
            self.gfx_boost_profile = None;
        }
        self.gfx_boost_last_probe_ms = None;
        if self.gfx_boost_gpo_off {
            self.gfx_boost_gpo_off = false;
            if self.dpm_enabled
                && self.dpm.level == PerfLevel::Auto
                && self.supported & features::DPM_GFX_POWER_OPTIMIZER != 0
            {
                let _ = self.mailbox.send(hw, smu13::PPSMC_MSG_SET_GPO_ALLOW, 1);
            }
        }
        Ok(())
    }

    fn is_gaming_base_profile(&self) -> bool {
        self.effective_base_profile() == profiles::PROFILE_FULLSCREEN3D
    }

    fn is_instant_heavy(&self, metrics: &Metrics) -> bool {
        let gpu = metrics.gpu_activity();
        let busy_mhz = metrics.gfx_busy_mhz();
        let mem = metrics.mem_activity();
        if self.is_gaming_base_profile() {
            gpu >= Self::GAMING_INSTANT_ACTIVITY
                || busy_mhz >= Self::GAMING_INSTANT_BUSY_MHZ
                || mem >= Self::GAMING_INSTANT_MEM_ACTIVITY
        } else {
            gpu >= Self::BALANCED_INSTANT_ACTIVITY
                || busy_mhz >= Self::BALANCED_INSTANT_BUSY_MHZ
                || mem >= Self::BALANCED_INSTANT_MEM_ACTIVITY
        }
    }

    fn is_enter_heavy(&self, metrics: &Metrics) -> bool {
        let gpu = metrics.gpu_activity();
        let busy_mhz = metrics.gfx_busy_mhz();
        let mem = metrics.mem_activity();
        if self.is_gaming_base_profile() {
            gpu >= Self::GAMING_ENTER_ACTIVITY
                || busy_mhz >= Self::GAMING_ENTER_BUSY_MHZ
                || mem >= Self::GAMING_ENTER_MEM_ACTIVITY
        } else {
            gpu >= Self::BALANCED_ENTER_ACTIVITY
                || busy_mhz >= Self::BALANCED_ENTER_BUSY_MHZ
                || mem >= Self::BALANCED_ENTER_MEM_ACTIVITY
        }
    }

    fn is_sustain_heavy(&self, metrics: &Metrics) -> bool {
        let gpu = metrics.gpu_activity();
        let busy_mhz = metrics.gfx_busy_mhz();
        let mem = metrics.mem_activity();
        if self.is_gaming_base_profile() {
            gpu >= Self::GAMING_SUSTAIN_ACTIVITY
                || busy_mhz >= Self::GAMING_SUSTAIN_BUSY_MHZ
                || mem >= Self::GAMING_SUSTAIN_MEM_ACTIVITY
        } else {
            gpu >= Self::BALANCED_SUSTAIN_ACTIVITY
                || busy_mhz >= Self::BALANCED_SUSTAIN_BUSY_MHZ
                || mem >= Self::BALANCED_SUSTAIN_MEM_ACTIVITY
        }
    }

    /// Count non-compositor submissions without firmware I/O on the submit path.
    /// Acts only as a zero-I/O pre-filter that schedules a read-only SMU hardware
    /// load probe; actual promotion requires sustained GPU/memory demand so simple
    /// desktop apps (even at 60-144 Hz) never spin up clocks or disable GFXOFF.
    pub fn note_gfx_activity(&mut self, now_ms: u64) -> bool {
        if !self.balanced_boost_eligible() {
            return false;
        }
        if self.gfx_boost_burst == 0 || now_ms.saturating_sub(self.gfx_boost_window_ms) > Self::GFX_BOOST_WINDOW_MS {
            self.gfx_boost_window_ms = now_ms;
            self.gfx_boost_burst = 1;
        } else {
            self.gfx_boost_burst = self.gfx_boost_burst.saturating_add(1);
        }
        if self.gfx_boost_burst < Self::GFX_BOOST_PROBE_SUBMITS {
            return false;
        }
        self.gfx_boost_last_submit_ms = now_ms;
        if self.gfx_boost_wanted || self.gfx_boost_probe_due || self.gfx_boost_heavy_streak > 0 {
            return false;
        }
        if self.gfx_boost_active() {
            if self
                .gfx_boost_last_probe_ms
                .is_some_and(|last| now_ms.saturating_sub(last) < Self::GFX_BOOST_RECHECK_MS)
            {
                return false;
            }
            self.gfx_boost_probe_due = true;
            return true;
        }
        if self
            .gfx_boost_last_probe_ms
            .is_some_and(|last| now_ms.saturating_sub(last) < Self::GFX_BOOST_PROBE_INTERVAL_MS)
        {
            return false;
        }
        self.gfx_boost_probe_due = true;
        true
    }

    /// Read-only SMU metrics classification run on `power_work` WITHOUT disallowing
    /// GFXOFF. Separates light desktop apps from real 3D/performance workflows before
    /// any profile, clock, GPO, or GFXOFF transition is attempted.
    pub fn evaluate_gfx_boost<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H, now_ms: u64) {
        if !self.balanced_boost_eligible() {
            self.gfx_boost_probe_due = false;
            self.gfx_boost_heavy_streak = 0;
            return;
        }
        let Ok(table) = self.table() else {
            return;
        };

        if self.gfx_boost_active() {
            let recent_submits = now_ms.saturating_sub(self.gfx_boost_last_submit_ms) <= Self::GFX_BOOST_RECHECK_MS;
            let need_recheck = recent_submits
                && (self.gfx_boost_probe_due
                    || self.gfx_boost_last_probe_ms.is_none_or(|last| {
                        self.gfx_boost_last_submit_ms > last
                            && now_ms.saturating_sub(last) >= Self::GFX_BOOST_RECHECK_MS
                    }));
            self.gfx_boost_probe_due = false;
            if !need_recheck {
                return;
            }
            if let Ok(metrics) = self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false).copied() {
                self.gfx_boost_last_probe_ms = Some(now_ms);
                if self.is_sustain_heavy(&metrics) {
                    self.gfx_boost_heavy_ms = now_ms;
                }
            }
            return;
        }

        if self.gfx_boost_wanted {
            return;
        }

        let confirm_due = self.gfx_boost_heavy_streak > 0
            && self
                .gfx_boost_last_probe_ms
                .is_some_and(|last| now_ms.saturating_sub(last) >= Self::GFX_BOOST_CONFIRM_MS);
        if !self.gfx_boost_probe_due && !confirm_due {
            return;
        }
        self.gfx_boost_probe_due = false;

        // If submissions already stopped before power_work ran, drop any pending streak.
        if now_ms.saturating_sub(self.gfx_boost_last_submit_ms) > Self::GFX_BOOST_WINDOW_MS {
            self.gfx_boost_heavy_streak = 0;
            return;
        }

        let Ok(metrics) = self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false).copied() else {
            return;
        };
        self.gfx_boost_last_probe_ms = Some(now_ms);

        if self.is_instant_heavy(&metrics) {
            self.gfx_boost_heavy_streak = 0;
            self.gfx_boost_heavy_ms = now_ms;
            self.gfx_boost_wanted = true;
        } else if self.is_enter_heavy(&metrics) {
            self.gfx_boost_heavy_streak = self.gfx_boost_heavy_streak.saturating_add(1);
            if self.gfx_boost_heavy_streak >= Self::GFX_BOOST_CONFIRM_SAMPLES {
                self.gfx_boost_heavy_streak = 0;
                self.gfx_boost_heavy_ms = now_ms;
                self.gfx_boost_wanted = true;
            }
        } else {
            self.gfx_boost_heavy_streak = 0;
        }
    }

    /// True only when an actual SMU profile/clock/GPO/GFXOFF state change is due
    /// (enter boost, exit boost, or retry a busy clock floor write). Read-only desktop
    /// load probes return `false` so they never wake GFXOFF.
    pub fn gfx_boost_transition_due(&self, now_ms: u64) -> bool {
        if self.gfx_boost_wanted {
            return true;
        }
        if self.gfx_boost_active() {
            return !self.balanced_boost_eligible()
                || self.gfx_boost_clock_retry
                || now_ms.saturating_sub(self.gfx_boost_heavy_ms) >= Self::GFX_BOOST_IDLE_MS;
        }
        false
    }

    /// Pending delay in ms until the next dynamic game-boost probe, confirm, recheck,
    /// or cooldown expiry, if any.
    pub fn gfx_boost_pending_delay_ms(&self, now_ms: u64) -> Option<u64> {
        if self.gfx_boost_transition_due(now_ms) || self.gfx_boost_probe_due {
            return Some(0);
        }
        if self.gfx_boost_active() {
            let idle = Self::GFX_BOOST_IDLE_MS.saturating_sub(now_ms.saturating_sub(self.gfx_boost_heavy_ms));
            let recheck = match self.gfx_boost_last_probe_ms {
                Some(last) if self.gfx_boost_last_submit_ms > last => {
                    Self::GFX_BOOST_RECHECK_MS.saturating_sub(now_ms.saturating_sub(last))
                }
                _ => idle,
            };
            return Some(idle.min(recheck));
        }
        if self.gfx_boost_heavy_streak > 0 {
            let confirm = self
                .gfx_boost_last_probe_ms
                .map_or(0, |last| Self::GFX_BOOST_CONFIRM_MS.saturating_sub(now_ms.saturating_sub(last)));
            return Some(confirm);
        }
        None
    }

    /// Run firmware transitions on power_work, including a delayed retry if the
    /// firmware is busy when the clock floor should be applied or released.
    pub fn service_gfx_boost<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H, now_ms: u64) -> Option<u64> {
        self.evaluate_gfx_boost(hw, now_ms);
        if !self.gfx_boost_active() && !self.gfx_boost_wanted {
            return self.gfx_boost_pending_delay_ms(now_ms);
        }
        let elapsed = now_ms.saturating_sub(self.gfx_boost_heavy_ms);
        if !self.balanced_boost_eligible() || elapsed >= Self::GFX_BOOST_IDLE_MS {
            return self.drop_gfx_boost(hw).err().map(|_| Self::GFX_BOOST_WINDOW_MS);
        }
        if self.gfx_boost_wanted {
            self.gfx_boost_wanted = false;
            let table = self.table().ok()?;
            let profile = self.profiles.set_game_boost(hw, &mut self.mailbox, table).ok()?;
            self.gfx_boost_profile = Some(profile);
            if self.supported & features::DPM_GFX_POWER_OPTIMIZER != 0
                && !self.gfx_boost_gpo_off
                && self.mailbox.send(hw, smu13::PPSMC_MSG_SET_GPO_ALLOW, 0).is_ok()
            {
                self.gfx_boost_gpo_off = true;
            }
        }
        if self.set_game_clock(hw, true) == Err(Error::Busy) {
            self.gfx_boost_clock_retry = true;
            let remaining = Self::GFX_BOOST_IDLE_MS - elapsed;
            return Some(remaining.min(Self::GFX_BOOST_WINDOW_MS));
        }
        self.gfx_boost_clock_retry = false;
        self.gfx_boost_pending_delay_ms(now_ms)
    }

    /// smu_get_vbios_bootup_values and the smc_dpm_info BoardTable that
    /// smu_v13_0_0_append_powerplay_table copies into PPTable_t.
    pub fn load_vbios_facts(&mut self, bios: &AtomBios<'_>, scratch_dword: u32) {
        self.bios_scratch_dword = scratch_dword;
        let read = |table: usize, offset: usize| bios.u32(table + offset).unwrap_or(0);

        if let Some(table) = bios.data_table(DATA_TABLE_FIRMWAREINFO) {
            self.boot.gfxclk = read(table, FIRMWAREINFO_BOOTUP_SCLK);
            self.boot.uclk = read(table, FIRMWAREINFO_BOOTUP_MCLK);
        }

        if let Some(table) = bios.data_table(DATA_TABLE_SMU_INFO) {
            match bios.revision(table) {
                Some((3, 6)) => {
                    self.boot.socclk = read(table, SMU_INFO_BOOTUP_SOCCLK);
                    self.boot.vclk = read(table, SMU_INFO_V3_6_BOOTUP_VCLK);
                    self.boot.dclk = read(table, SMU_INFO_V3_6_BOOTUP_DCLK);
                    self.boot.fclk = read(table, SMU_INFO_BOOTUP_FCLK);
                }
                Some((4, 0)) => {
                    self.boot.socclk = read(table, SMU_INFO_BOOTUP_SOCCLK);
                    self.boot.dcefclk = read(table, SMU_INFO_V4_0_BOOTUP_DCEFCLK);
                    self.boot.vclk = read(table, SMU_INFO_V4_0_BOOTUP_VCLK0);
                    self.boot.dclk = read(table, SMU_INFO_V4_0_BOOTUP_DCLK0);
                    self.boot.fclk = read(table, SMU_INFO_BOOTUP_FCLK);
                }
                _ => {}
            }
        }

        self.board_table_valid = false;
        if let Some(table) = bios.data_table(DATA_TABLE_SMC_DPM_INFO) {
            let start = table + ATOM_TABLE_HEADER_BYTES;
            if let Some(bytes) = bios.image().get(start..start + BOARD_TABLE_BYTES) {
                self.board_table.copy_from_slice(bytes);
                self.board_table_valid = true;
            }
        }
    }

    /// smu_v13_0_0_init_allowed_features: everything but what ppfeaturemask, the PG
    /// mask or an old PMFW rule out.
    fn allowed_features(&self) -> u64 {
        let mask = self.params.pp_feature_mask;
        let pg = crate::ip::soc21::GC_11_0_0_PG_FLAGS & self.params.pg_mask;
        let mut allowed = u64::MAX;
        let mut clear = |bits: u64| allowed &= !bits;

        if mask & PP_SCLK_DPM_MASK == 0 {
            clear(features::DPM_GFXCLK | features::GFX_IMU);
        }
        if pg & PG_SUPPORT_ATHUB == 0 || pg & PG_SUPPORT_MMHUB == 0 {
            clear(features::ATHUB_MMHUB_PG);
        }
        if mask & PP_SOCCLK_DPM_MASK == 0 {
            clear(features::DPM_SOCCLK);
        }
        if self.mailbox.smu_version < GFXOFF_MIN_PMFW || mask & PP_GFXOFF_MASK == 0 {
            clear(features::GFXOFF);
        }
        if mask & PP_MCLK_DPM_MASK == 0 {
            clear(features::DPM_UCLK | features::VMEMP_SCALING | features::VDDIO_MEM_SCALING);
        }
        if mask & PP_SCLK_DEEP_SLEEP_MASK == 0 {
            clear(features::DS_GFXCLK);
        }
        if mask & PP_PCIE_DPM_MASK == 0 {
            clear(features::DPM_LINK | features::DS_LCLK);
        }
        if mask & PP_ULV_MASK == 0 {
            clear(features::GFX_ULV);
        }
        allowed
    }

    /// smu_start_smc_engine: PMFW was loaded by PSP; its interrupts must be on, then the
    /// interface and firmware versions are read (a mismatch is only reported).
    fn start_smc_engine<C: PowerContext + ?Sized>(&mut self, ctx: &mut C) -> Result<()> {
        self.mailbox.restart();
        smu13::check_fw_status(ctx)?;
        self.mailbox.read_versions(ctx)
    }

    /// smu_smc_hw_setup for SMU 13.0.0. The tools table, memory pool, WBRF and
    /// DALNotPresent steps do not apply: Slate allocates neither table and has DC.
    fn smc_hw_setup<C: PowerContext + ?Sized>(&mut self, ctx: &mut C) -> Result<()> {
        let table = self.table()?;
        let address = ctx.vram_gpu_address(table);
        self.mailbox.set_driver_table(ctx, address)?;

        if !ctx.in_runpm() || !self.pptable_loaded {
            self.info = tables::load_pptable(ctx, &mut self.mailbox, table)?;
            self.pptable_loaded = true;
            self.baco.platform_support = self.info.baco_supported();
            self.baco.maco_support = self.info.maco_supported();
            self.od_enabled = self.params.pp_feature_mask & PP_OVERDRIVE_MASK != 0 && self.info.od_capable();
            self.sensors.init_ppt_limits(&self.info);
        } else {
            tables::load_pptable(ctx, &mut self.mailbox, table)?;
        }

        if !self.scpm {
            let board = if self.board_table_valid { Some(&self.board_table) } else { None };
            tables::write_pptable(ctx, &mut self.mailbox, table, board)?;
        }

        self.mailbox.send(ctx, smu13::PPSMC_MSG_RUN_DC_BTC, 0)?;

        if !self.scpm {
            self.allowed = self.allowed_features();
            self.mailbox.set_allowed_features(ctx, self.allowed)?;
        }

        let (gen, width) = ctx.pcie_link_caps();
        let pcie_dpm = self.params.pp_feature_mask & PP_PCIE_DPM_MASK != 0;
        self.dpm.update_pcie_parameters(ctx, &mut self.mailbox, &self.info, gen, width, pcie_dpm)?;

        self.mailbox.send(ctx, smu13::PPSMC_MSG_ENABLE_ALL_SMU_FEATURES, 0)?;
        self.supported = self.mailbox.running_features(ctx)?;

        self.dpm.set_default_tables(ctx, &mut self.mailbox, self.supported, &self.boot, &self.info)?;
        self.sensors.limits = TemperatureLimits::from_pptable(&self.info);
        self.idle_mclk.sync_from_dpm(&self.dpm);
        Ok(())
    }

    /// smu_hw_init (and smu_resume, which is the same minus the max clocks).
    pub fn hw_init<C: PowerContext + ?Sized>(&mut self, ctx: &mut C) -> Result<()> {
        self.params = ctx.power_params();
        self.scpm = ctx.scpm_enabled();
        self.start_smc_engine(ctx)?;
        self.smc_hw_setup(ctx)?;
        self.dpm_enabled = true;
        self.hw_inits = self.hw_inits.saturating_add(1);
        Ok(())
    }

    /// smu_late_init: AC/DC, the OverDrive tables, UMD pstates, the unique id, the
    /// workload mask, then (after S3, runtime PM or a reset) the user's settings.
    pub fn late_init<C: PowerContext + ?Sized>(&mut self, ctx: &mut C) -> Result<()> {
        let table = self.table()?;
        let restarting = ctx.power_restarting();

        self.sensors.ac_power = ctx.ac_power();
        if self.info.platform_caps & tables::combo::CAP_HARDWAREDC == 0 {
            let source = if self.sensors.ac_power { smu13::POWER_SOURCE_AC } else { smu13::POWER_SOURCE_DC };
            self.mailbox.send(ctx, smu13::PPSMC_MSG_NOTIFY_POWER_SOURCE, source)?;
        }

        self.od.set_default(ctx, &mut self.mailbox, table, restarting)?;
        self.dpm.populate_umd_state_clk(&self.info);

        let now = ctx.power_now_ms();
        if self.sensors.refresh(ctx, &mut self.mailbox, table, now, true).is_ok() {
            self.unique_id = self.sensors.metrics.serial;
        }

        let level = self.dpm.level;
        self.adjust_power_state(ctx, level, true)?;
        if level == PerfLevel::Auto && self.supported & features::DPM_GFX_POWER_OPTIMIZER != 0 {
            self.mailbox.send(ctx, smu13::PPSMC_MSG_SET_GPO_ALLOW, 1)?;
        }

        if restarting {
            self.restore_ppt_limits(ctx)?;
            self.restore_user_profile(ctx)?;
        }

        self.idle_mclk.forget_applied();
        self.idle_mclk.evaluate();
        if self.dpm.level == PerfLevel::Auto {
            self.idle_mclk.apply_to_smu(ctx, &mut self.mailbox, self.supported)?;
        }
        Ok(())
    }

    /// smu_adjust_power_state_dynamic without display settings: a changed level is
    /// applied, then the workload mask outside manual mode.
    fn adjust_power_state<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        level: PerfLevel,
        force: bool,
    ) -> Result<()> {
        if force || self.dpm.level != level {
            self.dpm.set_performance_level(hw, &mut self.mailbox, self.supported, level)?;
            self.dpm.level = level;
            if level == PerfLevel::Auto && self.gfx_boost_active() {
                self.set_game_clock(hw, true)?;
            }
        }

        if !matches!(self.dpm.level, PerfLevel::Manual | PerfLevel::PerfDeterminism) {
            let table = self.table()?;
            self.profiles.bump(hw, &mut self.mailbox, table, None)?;
        }
        Ok(())
    }

    /// smu_restore_ppt_limits(smu, false): the user's power cap for this source.
    fn restore_ppt_limits<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        let source = if self.sensors.ac_power { 0 } else { 1 };
        let limit = self.sensors.user_ppt[source];
        if limit == 0 {
            return Ok(());
        }
        self.set_power_limit(hw, limit, true)
    }

    /// smu_restore_dpm_user_profile: manual clock masks, fan mode and speed, OverDrive.
    fn restore_user_profile<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        if !self.dpm_enabled {
            return Ok(());
        }
        let table = self.table()?;

        if self.dpm.level == PerfLevel::Manual {
            for domain in ALL_DOMAINS {
                let mask = self.dpm.user_masks[domain as usize];
                if mask != 0 {
                    self.dpm.force_clk_levels(hw, &mut self.mailbox, self.supported, domain, mask)?;
                }
            }
        }

        let fan_mode = self.sensors.user_fan_mode;
        if matches!(fan_mode, FanMode::Manual | FanMode::None) {
            self.sensors.set_fan_mode(hw, &mut self.mailbox, self.supported, fan_mode, true)?;
            let (pwm, rpm) = (self.sensors.user_fan_pwm, self.sensors.user_fan_rpm);
            if pwm != 0 {
                self.sensors.set_fan_pwm(hw, &mut self.mailbox, self.supported, pwm, true)?;
            }
            if rpm != 0 {
                self.sensors.set_fan_rpm(hw, &mut self.mailbox, self.supported, rpm, true)?;
            }
        }

        if self.od.user_od {
            self.od.restore_user(hw, &mut self.mailbox, table, &self.info)?;
        }
        Ok(())
    }

    /// smu_hw_fini at driver unload: VCN and JPEG off, then PrepareMp1ForUnload (DPM
    /// itself PMFW handles on 13.0.0, smu_disable_dpms).
    pub fn hw_fini<H: Hardware + ?Sized>(&mut self, hw: &mut H, unload: bool) -> Result<()> {
        self.dpm_enabled = false;
        if unload && !self.mailbox.is_hung() {
            self.mailbox.send(hw, smu13::PPSMC_MSG_PREPARE_MP1_FOR_UNLOAD, 0)?;
        }
        Ok(())
    }

    /// smu_suspend: DPM stops being served and the workload mask is resent on resume.
    pub fn suspend(&mut self) {
        self.dpm_enabled = false;
        self.profiles.forget_sent();
        self.idle_mclk.forget_applied();
    }

    /// GFXOFF's delayed enable fired (amdgpu_device_delay_enable_gfx_off).
    pub fn gfxoff_delay_expired<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        gfxoff: &mut GfxoffControl,
    ) -> Result<bool> {
        gfxoff.supported = self.supported & features::GFXOFF != 0;
        gfxoff.delay_expired(hw, &mut self.mailbox)
    }

    /// amdgpu_device_detect_runtime_pm_mode with this SMU's BACO and MACO support.
    pub fn detect_runpm_mode(&mut self, removable: bool) -> runpm::RunpmMode {
        let running = self.supported;
        let support = self.baco.bamaco_support(self.supported, running);
        self.baco.detect_mode(self.params.runpm, removable, support)
    }

    /// amdgpu_device_baco_enter for runtime PM, after the device suspend.
    pub fn baco_enter<C: PowerContext + ?Sized>(&mut self, ctx: &mut C, audio_function: bool) -> Result<()> {
        self.baco.in_runpm = true;
        let mut slept = 0u32;
        let result = self.baco.enter(ctx, &mut self.mailbox, audio_function, &mut |ms| slept += ms);
        if result.is_err() {
            self.baco.in_runpm = false;
        }
        if slept != 0 {
            ctx.power_sleep_ms(slept);
        }
        result
    }

    /// amdgpu_device_baco_exit for runtime PM, before the device resume; the firmware
    /// restarts on exit, so the next message skips the pre-poll.
    pub fn baco_exit<C: PowerContext + ?Sized>(&mut self, ctx: &mut C, audio_function: bool) -> Result<()> {
        if self.baco.in_runpm && audio_function {
            ctx.power_sleep_ms(runpm::BACO_SETTLE_MS);
        }
        let scratch = self.bios_scratch_dword;
        let result = self.baco.exit(ctx, &mut self.mailbox, audio_function, scratch, &mut |_| {});
        if result.is_ok() {
            self.baco.in_runpm = false;
        }
        result
    }

    /// smu_force_performance_level: UMD pstate entry and exit, then the level.
    pub fn force_performance_level<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        requested: PerfLevel,
    ) -> Result<()> {
        if !self.dpm_enabled {
            return Err(Error::NotSupported);
        }

        if requested != PerfLevel::Auto {
            self.drop_gfx_boost(hw)?;
        }
        let mut level = requested;
        let was_auto = self.dpm.level == PerfLevel::Auto;
        let in_umd = self.dpm.level.is_umd_pstate();
        if !in_umd && level.is_umd_pstate() {
            self.dpm.saved_level = self.dpm.level;
            self.umd_pstate_controls(hw, false)?;
        } else if in_umd && !level.is_umd_pstate() {
            if level == PerfLevel::ProfileExit {
                level = self.dpm.saved_level;
            }
            self.umd_pstate_controls(hw, true)?;
        }

        self.adjust_power_state(hw, level, false)?;
        if self.dpm.level != PerfLevel::Manual {
            self.dpm.user_masks = [0; dpm::DOMAIN_COUNT];
        }
        if self.dpm.level == PerfLevel::Auto {
            if !was_auto && !in_umd && self.supported & features::DPM_GFX_POWER_OPTIMIZER != 0 {
                self.mailbox.send(hw, smu13::PPSMC_MSG_SET_GPO_ALLOW, 1)?;
            }
            self.idle_mclk.forget_applied();
            self.idle_mclk.apply_to_smu(hw, &mut self.mailbox, self.supported)?;
        }
        Ok(())
    }

    /// smu_enter_umd_pstate (false) and its exit (true): deep sleep, GFX ULV and GPO.
    fn umd_pstate_controls<H: Hardware + ?Sized>(&mut self, hw: &mut H, enable: bool) -> Result<()> {
        let deep_sleep = features::DS_GFXCLK
            | features::DS_UCLK
            | features::DS_FCLK
            | features::DS_SOCCLK
            | features::DS_LCLK
            | features::DS_VCN;
        let order: [u64; 2] = if enable { [deep_sleep, features::GFX_ULV] } else { [features::GFX_ULV, deep_sleep] };

        if !enable {
            self.mailbox.send(hw, smu13::PPSMC_MSG_SET_GPO_ALLOW, 0)?;
        }
        for group in order {
            let mask = group & self.supported;
            if mask != 0 {
                self.mailbox.update_features(hw, mask, enable)?;
            }
        }
        if enable {
            self.mailbox.send(hw, smu13::PPSMC_MSG_SET_GPO_ALLOW, 1)?;
        }
        Ok(())
    }

    /// smu_force_smuclk_levels: manual mode only; the mask is kept for resume.
    pub fn force_clock_levels<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        domain: ClockDomain,
        mask: u32,
    ) -> Result<()> {
        if !self.dpm_enabled {
            return Err(Error::NotSupported);
        }
        if self.dpm.level != PerfLevel::Manual {
            return Err(Error::InvalidArgument);
        }
        self.dpm.force_clk_levels(hw, &mut self.mailbox, self.supported, domain, mask)?;
        self.dpm.user_masks[domain as usize] = mask;
        Ok(())
    }

    /// smu_set_ppt_limit (PPT0 in watts).
    pub fn set_power_limit<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        limit: u32,
        restoring: bool,
    ) -> Result<()> {
        let table = self.table()?;
        self.sensors.set_ppt_limit(
            hw,
            &mut self.mailbox,
            table,
            &self.info,
            &mut self.od,
            self.supported,
            self.od_enabled,
            limit,
            restoring,
        )
    }

    /// The display configuration changed (PM10): re-decide the UCLK floor.
    pub fn display_config_changed<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        config: DisplayConfig,
    ) -> Result<IdleMclkDecision> {
        let decision = self.idle_mclk.update_displays(config);
        if self.dpm_enabled && self.dpm.level == PerfLevel::Auto {
            self.idle_mclk.apply_to_smu(hw, &mut self.mailbox, self.supported)?;
        }
        Ok(decision)
    }

    /// The current clock of a pp_dpm_* table (get_current_clk_freq_by_table).
    fn current_clock(&self, domain: ClockDomain, instance: usize) -> u32 {
        let m = &self.sensors.metrics;
        match domain {
            ClockDomain::Gfx => m.average_gfxclk() as u32,
            ClockDomain::Uclk => m.curr_clock[smu13::PPCLK_UCLK as usize],
            ClockDomain::Fclk => m.curr_clock[smu13::PPCLK_FCLK as usize],
            ClockDomain::Soc => m.curr_clock[smu13::PPCLK_SOCCLK as usize],
            ClockDomain::Vclk => m.avg_vclk[instance] as u32,
            ClockDomain::Dclk => m.avg_dclk[instance] as u32,
            ClockDomain::Dcef => m.curr_clock[smu13::PPCLK_DCFCLK as usize],
        }
    }

    /// Serves a power sysfs read.
    pub fn show<H: Hardware + GpuMemory + ?Sized, W: Write + ?Sized>(
        &mut self,
        hw: &mut H,
        now_ms: u64,
        attr: PowerSysfsAttr,
        out: &mut W,
    ) -> Result<()> {
        if !self.dpm_enabled {
            return Err(Error::NotSupported);
        }
        let table = self.table()?;
        let failed = |_: fmt::Error| Error::NoSpace;

        if let Some((domain, instance)) = attr.clock() {
            self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false)?;
            let current = self.current_clock(domain, instance as usize);
            return self.dpm.format_levels(domain, current, out).map_err(failed);
        }
        if let Some(file) = attr.fan_file() {
            return self.od.format_fan_file(&self.info, file, out).map_err(failed);
        }

        match attr {
            PowerSysfsAttr::ForcePerfLevel => writeln!(out, "{}", self.dpm.level.as_str()).map_err(failed),
            PowerSysfsAttr::PpDpmPcie => {
                self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false)?;
                let m = &self.sensors.metrics;
                let gen = pcie_gen_index(m.pcie_rate);
                let lane = pcie_width_index(m.pcie_width);
                self.dpm.format_pcie(gen, lane, out).map_err(failed)
            }
            PowerSysfsAttr::PowerProfileMode => self.profiles.format(hw, &mut self.mailbox, table, out),
            PowerSysfsAttr::OdClkVoltage => self.od.format_clk_voltage(&self.info, out).map_err(failed),
            PowerSysfsAttr::GpuBusyPercent => {
                let metrics = self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false)?;
                writeln!(out, "{}", metrics.gfx_activity).map_err(failed)
            }
            PowerSysfsAttr::MemBusyPercent => {
                let metrics = self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false)?;
                writeln!(out, "{}", metrics.mem_activity()).map_err(failed)
            }
            PowerSysfsAttr::VcnBusyPercent => {
                let metrics = self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false)?;
                writeln!(out, "{}", metrics.vcn_activity[0].max(metrics.vcn_activity[1])).map_err(failed)
            }
            PowerSysfsAttr::PpFeatures => self.format_features(hw, out),
            PowerSysfsAttr::UniqueId => writeln!(out, "{:016x}", self.unique_id).map_err(failed),
            _ => Err(Error::InvalidArgument),
        }
    }

    /// smu_cmn_get_pp_feature_mask.
    fn format_features<H: Hardware + ?Sized, W: Write + ?Sized>(&mut self, hw: &mut H, out: &mut W) -> Result<()> {
        let enabled = self.mailbox.running_features(hw)?;
        let failed = |_: fmt::Error| Error::NoSpace;
        writeln!(out, "features high: 0x{:08x} low: 0x{:08x}", (enabled >> 32) as u32, enabled as u32)
            .map_err(failed)?;
        writeln!(out, "{}", FEATURES_HEADER).map_err(failed)?;
        for (bit, name) in FEATURE_NAMES.iter().enumerate() {
            let state = if enabled & 1 << bit != 0 { "enabled" } else { "disabled" };
            writeln!(out, "{:02}. {:<20} ({:2}) : {}", bit, name, bit, state).map_err(failed)?;
        }
        Ok(())
    }

    /// Serves a power sysfs write.
    pub fn store<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        attr: PowerSysfsAttr,
        input: &str,
    ) -> Result<()> {
        if !self.dpm_enabled {
            return Err(Error::NotSupported);
        }
        let table = self.table()?;
        let mut params = [0i64; 64];

        if let Some((domain, _)) = attr.clock() {
            let mask = parse_level_mask(input)?;
            return self.force_clock_levels(hw, domain, mask).map_err(|_| Error::InvalidArgument);
        }
        if let Some(file) = attr.fan_file() {
            let (command, count) = parse_fan_file(file, input, &mut params)?;
            return self.od.edit(hw, &mut self.mailbox, table, &self.info, command, &params[..count]);
        }

        match attr {
            PowerSysfsAttr::ForcePerfLevel => {
                let level = PerfLevel::parse(input)?;
                self.force_performance_level(hw, level).map_err(|_| Error::InvalidArgument)
            }
            PowerSysfsAttr::PowerProfileMode => {
                let (profile, count) = parse_profile_write(input, &mut params[..63])?;
                if !matches!(profile, profiles::PROFILE_BOOTUP_DEFAULT | profiles::PROFILE_FULLSCREEN3D) {
                    self.drop_gfx_boost(hw)?;
                }
                self.profiles
                    .set_user_profile(hw, &mut self.mailbox, table, profile, &params[..count])
                    .map_err(|_| Error::InvalidArgument)?;
                self.sync_game_clock(hw)
            }
            PowerSysfsAttr::OdClkVoltage => {
                if !self.od_enabled {
                    return Err(Error::NotSupported);
                }
                let (command, count) = parse_clk_voltage(input, &mut params)?;
                self.od.edit(hw, &mut self.mailbox, table, &self.info, command, &params[..count])?;
                if command == overdrive::OdCommand::Commit {
                    let level = self.dpm.level;
                    self.adjust_power_state(hw, level, true)?;
                }
                Ok(())
            }
            PowerSysfsAttr::PpFeatures => {
                let wanted = parse_u64(input)?;
                let enabled = self.mailbox.running_features(hw)?;
                let enable = !enabled & wanted;
                let disable = enabled & !wanted;
                if enable != 0 {
                    self.mailbox.update_features(hw, enable, true)?;
                }
                if disable != 0 {
                    self.mailbox.update_features(hw, disable, false)?;
                }
                Ok(())
            }
            _ => Err(Error::NotPermitted),
        }
    }

    /// True when a sysfs file exists on this card (amdgpu_device_attr visibility).
    pub fn sysfs_visible(&self, attr: PowerSysfsAttr) -> bool {
        match attr {
            PowerSysfsAttr::OdClkVoltage => self.od_enabled,
            _ => match attr.fan_file() {
                Some(file) => self.od_enabled && overdrive::feature_supported(&self.info, file.feature()),
                None => true,
            },
        }
    }

    /// Reads one hwmon channel; metrics are refreshed first.
    pub fn read_hwmon<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        now_ms: u64,
        attr: HwmonAttr,
    ) -> Result<i64> {
        if !self.dpm_enabled {
            return Err(Error::NotSupported);
        }
        let table = self.table()?;
        const MICROWATTS_PER_WATT: i64 = 1_000_000;

        match attr {
            HwmonAttr::Power1Cap => {
                let limit = self.sensors.current_ppt_limit(hw, &mut self.mailbox, table, self.supported, self.od_enabled)?;
                Ok(limit as i64 * MICROWATTS_PER_WATT)
            }
            HwmonAttr::Power1CapMax | HwmonAttr::Power1CapMin | HwmonAttr::Power1CapDefault => {
                Ok(self.sensors.ppt_bound(attr, self.od_enabled)? as i64 * MICROWATTS_PER_WATT)
            }
            _ => {
                self.sensors.refresh(hw, &mut self.mailbox, table, now_ms, false)?;
                let enabled = self.mailbox.running_features(hw).unwrap_or(self.supported);
                self.sensors.read_hwmon(attr, enabled, self.info.fan_maximum_rpm)
            }
        }
    }

    /// Writes one hwmon channel (pwm1, pwm1_enable, fan1_target, fan1_enable, power1_cap).
    pub fn write_hwmon<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        attr: HwmonAttr,
        value: i64,
    ) -> Result<()> {
        if !self.dpm_enabled {
            return Err(Error::NotSupported);
        }
        let enabled = self.mailbox.running_features(hw)?;
        let manual = self.sensors.fan_control_mode(enabled) == FanMode::Manual;
        let supported = self.supported;

        match attr {
            HwmonAttr::Pwm1Enable => {
                let mode = match value {
                    0 => FanMode::None,
                    1 => FanMode::Manual,
                    2 => FanMode::Auto,
                    _ => return Err(Error::InvalidArgument),
                };
                self.sensors.set_fan_mode(hw, &mut self.mailbox, supported, mode, false)
            }
            HwmonAttr::Fan1Enable => {
                let mode = match value {
                    0 => FanMode::Auto,
                    1 => FanMode::Manual,
                    _ => return Err(Error::InvalidArgument),
                };
                self.sensors.set_fan_mode(hw, &mut self.mailbox, supported, mode, false)
            }
            HwmonAttr::Pwm1 => {
                if !manual || value < 0 || value > u32::MAX as i64 {
                    return Err(Error::InvalidArgument);
                }
                self.sensors.set_fan_pwm(hw, &mut self.mailbox, supported, value as u32, false)
            }
            HwmonAttr::Fan1Target => {
                if !manual || value < 0 || value > u32::MAX as i64 {
                    return Err(Error::InvalidArgument);
                }
                self.sensors.set_fan_rpm(hw, &mut self.mailbox, supported, value as u32, false)
            }
            HwmonAttr::Power1Cap => {
                if value < 0 {
                    return Err(Error::InvalidArgument);
                }
                const MICROWATTS_PER_WATT: i64 = 1_000_000;
                self.set_power_limit(hw, (value / MICROWATTS_PER_WATT) as u32, false)
            }
            _ => Err(Error::NotPermitted),
        }
    }

    /// The power debugfs file: firmware, features, clocks, levels, profile, GFXOFF,
    /// runtime PM and the idle memory-clock policy.
    pub fn write_debugfs<W: Write + ?Sized>(&self, gfxoff: &GfxoffControl, out: &mut W) -> fmt::Result {
        let m = &self.sensors.metrics;
        writeln!(
            out,
            "smu: pmfw=0x{:08x} if=0x{:x} (driver 0x{:x}) state={:?} msgs={} errors={} timeouts={} scpm={}",
            self.mailbox.smu_version,
            self.mailbox.driver_if_version,
            smu13::DRIVER_IF_VERSION,
            self.mailbox.fw_state,
            self.mailbox.messages_sent,
            self.mailbox.errors,
            self.mailbox.timeouts,
            self.scpm
        )?;
        writeln!(out, "features: allowed=0x{:016x} running=0x{:016x}", self.allowed, self.supported)?;
        writeln!(
            out,
            "dpm: enabled={} level={} sclk={}MHz mclk={}MHz fclk={}MHz socclk={}MHz",
            self.dpm_enabled,
            self.dpm.level.as_str(),
            m.average_gfxclk(),
            m.curr_clock[smu13::PPCLK_UCLK as usize],
            m.curr_clock[smu13::PPCLK_FCLK as usize],
            m.curr_clock[smu13::PPCLK_SOCCLK as usize]
        )?;
        writeln!(
            out,
            "sensors: edge={}C hotspot={}C mem={}C power={}W fan={}rpm throttle=0x{:x}",
            m.temp_edge, m.temp_hotspot, m.temp_mem, m.socket_power_w, m.fan_rpm, m.throttler_status
        )?;
        writeln!(
            out,
            "profile: user={} workload_mask=0x{:x} backend=0x{:x}",
            profiles::PROFILE_NAMES[self.profiles.user_profile.min(profiles::PROFILE_COUNT - 1)],
            self.profiles.workload_mask,
            self.profiles.backend_mask
        )?;
        writeln!(
            out,
            "overdrive: enabled={} user_od={} mask=0x{:x} commits={}",
            self.od_enabled, self.od.user_od, self.od.user_feature_mask, self.od.commits
        )?;
        writeln!(
            out,
            "gfxoff: supported={} requests={} allowed={} delay_pending={} allows={} disallows={}",
            gfxoff.supported,
            gfxoff.req_count,
            gfxoff.state,
            gfxoff.delay_pending,
            gfxoff.allow_count,
            gfxoff.disallow_count
        )?;
        writeln!(
            out,
            "runpm: mode={} baco={} maco={} entered={} suspends={} resumes={}",
            self.baco.mode.as_str(),
            self.baco.platform_support,
            self.baco.maco_support,
            self.baco.entered,
            self.baco.suspends,
            self.baco.resumes
        )?;
        self.idle_mclk.format_debugfs(out)
    }
}

/// SMU_DPM_PCIE_GEN_IDX: the metrics report generation 1..5 as 0..4.
fn pcie_gen_index(rate: u8) -> u32 {
    (rate as u32).saturating_sub(1)
}

/// SMU_DPM_PCIE_WIDTH_IDX: lane counts to smu_pcie_table width codes.
fn pcie_width_index(width: u8) -> u32 {
    match width {
        1 => 1,
        2 => 2,
        4 => 3,
        8 => 4,
        12 => 5,
        16 => 6,
        32 => 7,
        _ => 0,
    }
}

/// kstrtou64 with base 0.
fn parse_u64(input: &str) -> Result<u64> {
    let text = input.trim();
    let (digits, radix) = if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        (hex, 16)
    } else {
        match text.strip_prefix('0') {
            Some(octal) if !octal.is_empty() => (octal, 8),
            _ => (text, 10),
        }
    };
    u64::from_str_radix(digits, radix).map_err(|_| Error::InvalidArgument)
}

/// The SMU 13.0.0 IP block (smu_ip_block); the power manager lives inside it.
#[derive(Debug)]
pub struct Smu13Block {
    pub manager: PowerManager,
    /// PP_MP1_STATE_UNLOAD only during native PCI shutdown.
    pub(crate) unload_on_suspend: bool,
}

impl Smu13Block {
    pub const INITIAL: Smu13Block = Smu13Block { manager: PowerManager::INITIAL, unload_on_suspend: false };
}

impl<C: PowerContext> IpBlock<C> for Smu13Block {
    fn block_type(&self) -> BlockType {
        BlockType::Smc
    }

    fn name(&self) -> &'static str {
        "smu"
    }

    /// smu_sw_init: the driver table (smu_init_fb_allocations), reserved once.
    fn sw_init(&mut self, ctx: &mut C) -> Result<()> {
        if self.manager.driver_table.is_none() {
            self.manager.driver_table = Some(ctx.reserve_vram(DRIVER_TABLE_BYTES, DRIVER_TABLE_ALIGN)?);
        }
        Ok(())
    }

    fn hw_init(&mut self, ctx: &mut C) -> Result<()> {
        self.manager.hw_init(ctx)
    }

    fn late_init(&mut self, ctx: &mut C) -> Result<()> {
        self.manager.late_init(ctx)
    }

    fn hw_fini(&mut self, ctx: &mut C) -> Result<()> {
        let unload = !ctx.power_restarting();
        self.manager.hw_fini(ctx, unload)
    }

    fn suspend(&mut self, ctx: &mut C) -> Result<()> {
        self.manager.suspend();
        if self.unload_on_suspend {
            return self.manager.hw_fini(ctx, true);
        }
        Ok(())
    }

    /// smu_resume: the firmware restarted, so the engine and setup run again.
    fn resume(&mut self, ctx: &mut C) -> Result<()> {
        self.manager.hw_init(ctx)
    }
}

/// The GFXOFF request or release GFX asks for when gating or ungating, made on the
/// device's control with a channel that sends at once (no prior state is kept).
pub fn gfx_off_ctrl<H: Hardware + ?Sized>(hw: &mut H, gfxoff: &mut GfxoffControl, allow: bool) -> GfxoffAction {
    if allow {
        gfxoff.release().unwrap_or(GfxoffAction::None)
    } else {
        let mut mailbox = SmuMailbox { fw_state: smu13::FwState::Runtime, ..SmuMailbox::EMPTY };
        gfxoff.request(hw, &mut mailbox).unwrap_or(GfxoffAction::None)
    }
}
