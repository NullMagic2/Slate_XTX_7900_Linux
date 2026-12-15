//! Module: slate_xtx::power::profiles
//! Purpose: power profiles: workload reference counts, the SMU workload mask, custom
//! activity-monitor coefficients and the pp_power_profile_mode text (PM07).
//! Created: 2026-12-09
//! Ported from: amdgpu_smu.c smu_bump_power_profile_mode, smu_switch_power_profile and
//! smu_set_power_profile_mode; smu_v13_0_0_ppt.c set_power_profile_mode(_coeff) and
//! get_power_profile_mode; amdgpu_pm.c amdgpu_set_pp_power_profile_mode, 7.4-rc6.
//! Architecture: power::mod calls bump after every level change and on resume; the
//! kernel's begin_use paths call switch_profile, as amdgpu_dpm_switch_power_profile.

use core::fmt::{self, Write};

use crate::error::{Error, Result};
use crate::ip::smu13::{SmuMailbox, PPSMC_MSG_SET_WORKLOAD_MASK, TABLE_ACTIVITY_MONITOR_COEFF};
use crate::ip::Hardware;
use crate::power::tables::{le_u16, le_u32, read_table, write_table, ACTIVITY_MONITOR_TABLE_BYTES};
use crate::submit::GpuMemory;

/// enum PP_SMC_POWER_PROFILE.
pub const PROFILE_BOOTUP_DEFAULT: usize = 0;
pub const PROFILE_FULLSCREEN3D: usize = 1;
pub const PROFILE_POWERSAVING: usize = 2;
pub const PROFILE_VIDEO: usize = 3;
pub const PROFILE_VR: usize = 4;
pub const PROFILE_COMPUTE: usize = 5;
pub const PROFILE_CUSTOM: usize = 6;
pub const PROFILE_WINDOW3D: usize = 7;
pub const PROFILE_COUNT: usize = 10;

/// amdgpu_pp_profile_name.
pub const PROFILE_NAMES: [&str; PROFILE_COUNT] = [
    "BOOTUP_DEFAULT",
    "3D_FULL_SCREEN",
    "POWER_SAVING",
    "VIDEO",
    "VR",
    "COMPUTE",
    "CUSTOM",
    "WINDOW_3D",
    "CAPPED",
    "UNCAPPED",
];

/// smu_v13_0_0_workload_map: WORKLOAD_PPLIB_*_BIT per profile; CAPPED and UNCAPPED
/// have no SMU 13.0.0 workload.
pub const WORKLOAD_BITS: [Option<u32>; PROFILE_COUNT] =
    [Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), Some(6), Some(7), None, None];

/// SMU_13_0_0_CUSTOM_PARAMS_COUNT and _CLOCK_COUNT (GFXCLK and FCLK).
pub const CUSTOM_PARAMS_COUNT: usize = 9;
pub const CUSTOM_CLOCK_COUNT: usize = 2;

/// Activity-monitor coefficients for active 3D gaming boost (`PROFILE_CUSTOM`).
/// Targets 30% GFXCLK busyness (vs 60% in 3D_FULL_SCREEN / 80% in WINDOW_3D) and
/// 20% FCLK busyness with a 10x faster PD error gain (-0.5 vs -0.05), so light
/// indie games (<25% load at 1200 MHz) stay cool and quiet while partial-load
/// 4K / bloom-off / crowded 3D scenes ramp clocks immediately without stalling.
const GAME_BOOST_GFX_COEFFS: [i64; CUSTOM_PARAMS_COUNT] = [
    1,         // enable GFXCLK override
    1,         // FPS
    1,         // MinActiveFreqType
    1_200,     // MinActiveFreq (MHz)
    1,         // BoosterFreqType
    650,       // BoosterFreq (MHz)
    1_966_080, // PD_Data_limit_c (~30% in Q16.16)
    -32_768,   // PD_Data_error_coeff (-0.5 in Q16.16)
    0,         // PD_Data_error_rate_coeff
];

const GAME_BOOST_FCLK_COEFFS: [i64; CUSTOM_PARAMS_COUNT] = [
    1,         // enable FCLK override
    1,         // FPS
    1,         // MinActiveFreqType
    0,         // MinActiveFreq
    1,         // BoosterFreqType
    0,         // BoosterFreq
    1_310_720, // PD_Data_limit_c (~20% in Q16.16)
    -32_768,   // PD_Data_error_coeff (-0.5 in Q16.16)
    0,         // PD_Data_error_rate_coeff
];

/// PMFW versions whose COMPUTE profile reuses POWER_SAVING (smu_v13_0_0 optimisation).
const COMPUTE_POWERSAVING_PMFW_EXACT: u32 = 0x004e_6601;
const COMPUTE_POWERSAVING_PMFW_MIN: u32 = 0x004e_7300;

/// DpmActivityMonitorCoeffInt_t: offsets of the GFXCLK block; the FCLK block repeats
/// it CLOCK_BLOCK_STRIDE bytes later.
mod coeff {
    pub const FPS: usize = 2;
    pub const MIN_ACTIVE_FREQ_TYPE: usize = 3;
    pub const BOOSTER_FREQ_TYPE: usize = 4;
    pub const MIN_ACTIVE_FREQ: usize = 6;
    pub const BOOSTER_FREQ: usize = 8;
    pub const PD_DATA_LIMIT_C: usize = 20;
    pub const PD_DATA_ERROR_COEFF: usize = 24;
    pub const PD_DATA_ERROR_RATE_COEFF: usize = 28;
    pub const CLOCK_BLOCK_STRIDE: usize = 32;
}

/// The eight coefficients of one clock as get_power_profile_mode prints them.
fn coefficients(table: &[u8], clock: usize) -> [u32; 8] {
    let base = clock * coeff::CLOCK_BLOCK_STRIDE;
    [
        table[base + coeff::FPS] as u32,
        table[base + coeff::MIN_ACTIVE_FREQ_TYPE] as u32,
        le_u16(table, base + coeff::MIN_ACTIVE_FREQ) as u32,
        table[base + coeff::BOOSTER_FREQ_TYPE] as u32,
        le_u16(table, base + coeff::BOOSTER_FREQ) as u32,
        le_u32(table, base + coeff::PD_DATA_LIMIT_C),
        le_u32(table, base + coeff::PD_DATA_ERROR_COEFF),
        le_u32(table, base + coeff::PD_DATA_ERROR_RATE_COEFF),
    ]
}

/// set_power_profile_mode_coeff: the eight values after the enable flag go into one
/// clock block, truncated to the field widths as C assignments do.
fn apply_coefficients(table: &mut [u8], clock: usize, values: &[i64]) {
    let base = clock * coeff::CLOCK_BLOCK_STRIDE;
    table[base + coeff::FPS] = values[0] as u8;
    table[base + coeff::MIN_ACTIVE_FREQ_TYPE] = values[1] as u8;
    table[base + coeff::MIN_ACTIVE_FREQ..base + coeff::MIN_ACTIVE_FREQ + 2]
        .copy_from_slice(&(values[2] as u16).to_le_bytes());
    table[base + coeff::BOOSTER_FREQ_TYPE] = values[3] as u8;
    table[base + coeff::BOOSTER_FREQ..base + coeff::BOOSTER_FREQ + 2]
        .copy_from_slice(&(values[4] as u16).to_le_bytes());
    for (index, offset) in
        [coeff::PD_DATA_LIMIT_C, coeff::PD_DATA_ERROR_COEFF, coeff::PD_DATA_ERROR_RATE_COEFF].into_iter().enumerate()
    {
        table[base + offset..base + offset + 4].copy_from_slice(&(values[5 + index] as u32).to_le_bytes());
    }
}

/// smu->workload_refcount, workload_mask, power_profile_mode and custom_profile_params.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfileState {
    pub refcount: [u32; PROFILE_COUNT],
    /// The profile mask last sent to PMFW; 0 forces the next bump to send.
    pub workload_mask: u32,
    /// The user's pp_power_profile_mode choice.
    pub user_profile: usize,
    /// Optional per-application profile override active while an app DRM fd is open.
    pub app_override: Option<usize>,
    pub custom: [i64; CUSTOM_CLOCK_COUNT * CUSTOM_PARAMS_COUNT],
    pub custom_set: bool,
    /// The backend WORKLOAD_PPLIB mask PMFW last accepted.
    pub backend_mask: u32,
    pub paused: bool,
}

impl ProfileState {
    /// smu_init_power_profile: BOOTUP_DEFAULT holds one reference.
    pub const INITIAL: ProfileState = {
        let mut refcount = [0; PROFILE_COUNT];
        refcount[PROFILE_BOOTUP_DEFAULT] = 1;
        ProfileState {
            refcount,
            workload_mask: 0,
            user_profile: PROFILE_BOOTUP_DEFAULT,
            app_override: None,
            custom: [0; CUSTOM_CLOCK_COUNT * CUSTOM_PARAMS_COUNT],
            custom_set: false,
            backend_mask: 0,
            paused: false,
        }
    };

    fn requested_mask(&self) -> u32 {
        let mut mask = 0;
        for (profile, count) in self.refcount.iter().enumerate() {
            let mut effective = *count;
            if self.app_override.is_some() && profile == self.user_profile {
                effective = effective.saturating_sub(1);
            }
            if effective != 0 {
                mask |= 1 << profile;
            }
        }
        if let Some(app_profile) = self.app_override {
            if app_profile < PROFILE_COUNT {
                mask |= 1 << app_profile;
            }
        }
        if mask == 0 {
            mask = 1 << PROFILE_BOOTUP_DEFAULT;
        }
        mask
    }

    /// smu_bump_power_profile_mode: sends the mask of every referenced profile when it
    /// differs from the last one sent.
    pub fn bump<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        custom_params: Option<&[i64]>,
    ) -> Result<()> {
        let mask = self.requested_mask();
        if mask == self.workload_mask {
            return Ok(());
        }

        self.set_profile_mode(hw, mailbox, table_offset, mask, custom_params)?;
        self.workload_mask = mask;
        Ok(())
    }

    /// smu_v13_0_0_set_power_profile_mode.
    fn set_profile_mode<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        mask: u32,
        custom_params: Option<&[i64]>,
    ) -> Result<()> {
        let mut backend = 0u32;
        for (profile, bit) in WORKLOAD_BITS.iter().enumerate() {
            if mask & 1 << profile != 0 {
                if let Some(bit) = bit {
                    backend |= 1 << bit;
                }
            }
        }

        let pmfw = mailbox.smu_version;
        if mask & 1 << PROFILE_COMPUTE != 0
            && (pmfw == COMPUTE_POWERSAVING_PMFW_EXACT || pmfw >= COMPUTE_POWERSAVING_PMFW_MIN)
        {
            if let Some(bit) = WORKLOAD_BITS[PROFILE_POWERSAVING] {
                backend |= 1 << bit;
            }
        }

        let mut changed_clock = None;
        if mask & 1 << PROFILE_CUSTOM != 0 {
            if let Some(params) = custom_params.filter(|params| !params.is_empty()) {
                if params.len() != CUSTOM_PARAMS_COUNT || params[0] < 0 || params[0] >= CUSTOM_CLOCK_COUNT as i64 {
                    return Err(Error::InvalidArgument);
                }
                let base = params[0] as usize * CUSTOM_PARAMS_COUNT;
                self.custom[base] = 1;
                self.custom[base + 1..base + CUSTOM_PARAMS_COUNT].copy_from_slice(&params[1..]);
                changed_clock = Some(base);
            }
            if let Err(error) = self.write_custom(hw, mailbox, table_offset) {
                if let Some(base) = changed_clock {
                    self.custom[base] = 0;
                }
                return Err(error);
            }
            self.custom_set = true;
        } else if self.custom_set {
            self.custom = [0; CUSTOM_CLOCK_COUNT * CUSTOM_PARAMS_COUNT];
            self.custom_set = false;
        }

        if let Err(error) = mailbox.send(hw, PPSMC_MSG_SET_WORKLOAD_MASK, backend) {
            if let Some(base) = changed_clock {
                self.custom[base] = 0;
            }
            return Err(error);
        }
        self.backend_mask = backend;
        Ok(())
    }

    /// smu_v13_0_0_set_power_profile_mode_coeff on the CUSTOM workload's table.
    fn write_custom<H: Hardware + GpuMemory + ?Sized>(
        &self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
    ) -> Result<()> {
        let workload = WORKLOAD_BITS[PROFILE_CUSTOM].unwrap_or(0);
        let mut table = [0u8; ACTIVITY_MONITOR_TABLE_BYTES];
        read_table(hw, mailbox, table_offset, TABLE_ACTIVITY_MONITOR_COEFF, workload, &mut table)?;

        for clock in 0..CUSTOM_CLOCK_COUNT {
            let base = clock * CUSTOM_PARAMS_COUNT;
            if self.custom[base] != 0 {
                apply_coefficients(&mut table, clock, &self.custom[base + 1..base + CUSTOM_PARAMS_COUNT]);
            }
        }

        write_table(hw, mailbox, table_offset, TABLE_ACTIVITY_MONITOR_COEFF, workload, &table)
    }

    /// smu_set_power_profile_mode: swaps the user's reference to the new profile; a
    /// CUSTOM write always resends with its parameters.
    pub fn set_user_profile<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        profile: usize,
        params: &[i64],
    ) -> Result<()> {
        if profile >= PROFILE_COUNT {
            return Err(Error::InvalidArgument);
        }
        let custom = profile == PROFILE_CUSTOM;
        if custom {
            self.workload_mask = 0;
        }
        if profile == self.user_profile && !custom {
            return Ok(());
        }

        let previous = self.user_profile;
        self.put(previous);
        self.get(profile);
        let result = self.bump(hw, mailbox, table_offset, if custom { Some(params) } else { None });
        match result {
            Ok(()) => {
                self.user_profile = profile;
                Ok(())
            }
            Err(error) => {
                self.put(profile);
                self.get(previous);
                Err(error)
            }
        }
    }

    /// smu_switch_power_profile: a driver user (video, compute) takes or drops a
    /// reference; paused profiles are not sent until resumed.
    pub fn switch_profile<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        profile: usize,
        enable: bool,
    ) -> Result<()> {
        if profile >= PROFILE_CUSTOM && profile != PROFILE_WINDOW3D {
            return Err(Error::InvalidArgument);
        }
        if enable {
            self.get(profile);
        } else {
            self.put(profile);
        }
        if self.paused {
            return Ok(());
        }

        let result = self.bump(hw, mailbox, table_offset, None);
        if result.is_err() {
            if enable {
                self.put(profile);
            } else {
                self.get(profile);
            }
        }
        result
    }

    /// Engages the driver's responsive 3D game boost using tuned `PROFILE_CUSTOM`
    /// activity-monitor coefficients (falling back to `PROFILE_FULLSCREEN3D` if the
    /// custom table write is rejected). Caller guarantees `user_profile != PROFILE_CUSTOM`.
    pub fn set_game_boost<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
    ) -> Result<usize> {
        let saved_custom = self.custom;
        let saved_custom_set = self.custom_set;
        self.custom[..CUSTOM_PARAMS_COUNT].copy_from_slice(&GAME_BOOST_GFX_COEFFS);
        self.custom[CUSTOM_PARAMS_COUNT..].copy_from_slice(&GAME_BOOST_FCLK_COEFFS);
        self.get(PROFILE_CUSTOM);
        self.workload_mask = 0;
        if !self.paused {
            if self.bump(hw, mailbox, table_offset, None).is_ok() {
                return Ok(PROFILE_CUSTOM);
            }
            self.put(PROFILE_CUSTOM);
            self.custom = saved_custom;
            self.custom_set = saved_custom_set;
            self.switch_profile(hw, mailbox, table_offset, PROFILE_FULLSCREEN3D, true)?;
            return Ok(PROFILE_FULLSCREEN3D);
        }
        Ok(PROFILE_CUSTOM)
    }

    /// Releases the workload reference previously acquired by `set_game_boost`.
    pub fn clear_game_boost<H: Hardware + GpuMemory + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        profile: usize,
    ) -> Result<()> {
        if profile >= PROFILE_COUNT {
            return Err(Error::InvalidArgument);
        }
        self.put(profile);
        if self.paused {
            if profile == PROFILE_CUSTOM && self.refcount[PROFILE_CUSTOM] == 0 {
                self.custom = [0; CUSTOM_CLOCK_COUNT * CUSTOM_PARAMS_COUNT];
                self.custom_set = false;
            }
            return Ok(());
        }
        let result = self.bump(hw, mailbox, table_offset, None);
        if result.is_err() {
            self.get(profile);
        }
        result
    }

    fn get(&mut self, profile: usize) {
        self.refcount[profile] = self.refcount[profile].saturating_add(1);
    }

    fn put(&mut self, profile: usize) {
        self.refcount[profile] = self.refcount[profile].saturating_sub(1);
    }

    /// smu_suspend clears the sent mask so resume reprograms it.
    pub fn forget_sent(&mut self) {
        self.workload_mask = 0;
    }

    /// smu_v13_0_0_get_power_profile_mode: every mapped profile with its GFXCLK and FCLK
    /// coefficients, read from PMFW one workload at a time.
    pub fn format<H: Hardware + GpuMemory + ?Sized, W: Write + ?Sized>(
        &self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        table_offset: u64,
        out: &mut W,
    ) -> Result<()> {
        let titles = [
            "PROFILE_INDEX(NAME)",
            "CLOCK_TYPE(NAME)",
            "FPS",
            "MinActiveFreqType",
            "MinActiveFreq",
            "BoosterFreqType",
            "BoosterFreq",
            "PD_Data_limit_c",
            "PD_Data_error_coeff",
            "PD_Data_error_rate_coeff",
        ];
        let failed = |_: fmt::Error| Error::NoSpace;
        write!(out, "{:>16}", titles[0]).map_err(failed)?;
        for title in &titles[1..] {
            write!(out, " {}", title).map_err(failed)?;
        }
        writeln!(out).map_err(failed)?;

        let mut table = [0u8; ACTIVITY_MONITOR_TABLE_BYTES];
        for (profile, bit) in WORKLOAD_BITS.iter().enumerate() {
            let Some(workload) = bit else {
                continue;
            };
            read_table(hw, mailbox, table_offset, TABLE_ACTIVITY_MONITOR_COEFF, *workload, &mut table)?;
            let marker = if profile == self.user_profile { "*" } else { " " };
            writeln!(out, "{:2} {:>14}{}:", profile, PROFILE_NAMES[profile], marker).map_err(failed)?;

            for (clock, name) in ["GFXCLK", "FCLK"].iter().enumerate() {
                let values = coefficients(&table, clock);
                write!(out, "{:>19} {}({:>13})", " ", clock, name).map_err(failed)?;
                for value in values {
                    write!(out, " {:7}", value as i32).map_err(failed)?;
                }
                writeln!(out).map_err(failed)?;
            }
        }
        Ok(())
    }
}

/// amdgpu_set_pp_power_profile_mode: the first character is the profile; CUSTOM takes
/// up to 63 parameters after it.
pub fn parse_profile_write(input: &str, params: &mut [i64]) -> Result<(usize, usize)> {
    let mut chars = input.chars();
    let first = chars.next().ok_or(Error::InvalidArgument)?;
    let profile = first.to_digit(10).ok_or(Error::InvalidArgument)? as usize;
    if profile != PROFILE_CUSTOM {
        return Ok((profile, 0));
    }

    let rest = chars.as_str();
    if rest.is_empty() {
        return Err(Error::InvalidArgument);
    }
    let count = crate::power::dpm::parse_long_params(rest, params)?;
    Ok((profile, count))
}
