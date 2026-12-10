//! Module: slate_xtx::power::dpm
//! Purpose: DPM clock tables, performance levels, UMD pstates, manual level masks, the
//! PCIe link table and the pp_dpm_* text (PM02).
//! Created: 2026-12-09
//! Ported from: smu_v13_0_0_ppt.c set_default_dpm_table, force_clk_levels,
//! emit_clk_levels, populate_umd_state_clk and update_pcie_parameters; smu_v13_0.c
//! set_single_dpm_table, set_soft_freq_limited_range and set_performance_level;
//! smu_cmn.c print_dpm_clk_levels and print_pcie_levels, Linux 7.4-rc6.
//! Architecture: power::mod owns one DpmContext; every SMU call goes through the
//! SmuMailbox it is handed, under the device lock.

use core::fmt::{self, Write};

use crate::error::{Error, Result};
use crate::ip::smu13::{features, SmuMailbox, PPCLK_DCFCLK, PPCLK_DCLK_0, PPCLK_DCLK_1, PPCLK_FCLK};
use crate::ip::smu13::{PPCLK_GFXCLK, PPCLK_SOCCLK, PPCLK_UCLK, PPCLK_VCLK_0, PPCLK_VCLK_1};
use crate::ip::Hardware;
use crate::power::tables::{PptableInfo, NUM_LINK_LEVELS};

/// MAX_DPM_LEVELS of smu_dpm_table (NUM_GFXCLK_DPM_LEVELS is the largest).
pub const MAX_DPM_LEVELS: usize = 16;

/// SMU_V13_SOFT_FREQ_ROUND: the soft maximum is sent one MHz above the level.
const SOFT_FREQ_ROUND_MHZ: u32 = 1;
/// The automatic soft range: 0 for the minimum and 0xffff for the maximum.
const SOFT_FREQ_AUTO_MIN: u32 = 0;
const SOFT_FREQ_AUTO_MAX: u32 = 0xffff;
/// smu_cmn_freqs_match: clocks within 25 MHz count as the same level.
const FREQ_MATCH_MHZ: u32 = 25;
/// Boot clocks are kept in 10 kHz units; DPM levels are in MHz.
const TEN_KHZ_PER_MHZ: u32 = 100;
/// The largest level number a pp_dpm_* write may name (amdgpu_read_mask).
const MAX_MASK_LEVEL: u32 = 31;

/// The clock domains with a DPM table (smu_13_0_dpm_tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum ClockDomain {
    Soc = 0,
    Gfx = 1,
    Uclk = 2,
    Fclk = 3,
    Vclk = 4,
    Dclk = 5,
    Dcef = 6,
}

/// Number of DPM tables.
pub const DOMAIN_COUNT: usize = 7;

/// Every domain, in the order set_default_dpm_table builds them.
pub const ALL_DOMAINS: [ClockDomain; DOMAIN_COUNT] = [
    ClockDomain::Soc,
    ClockDomain::Gfx,
    ClockDomain::Uclk,
    ClockDomain::Fclk,
    ClockDomain::Vclk,
    ClockDomain::Dclk,
    ClockDomain::Dcef,
];

impl ClockDomain {
    /// The PPCLK id of instance 0 (smu_v13_0_0_clk_map).
    pub const fn ppclk(self) -> u32 {
        match self {
            ClockDomain::Soc => PPCLK_SOCCLK,
            ClockDomain::Gfx => PPCLK_GFXCLK,
            ClockDomain::Uclk => PPCLK_UCLK,
            ClockDomain::Fclk => PPCLK_FCLK,
            ClockDomain::Vclk => PPCLK_VCLK_0,
            ClockDomain::Dclk => PPCLK_DCLK_0,
            ClockDomain::Dcef => PPCLK_DCFCLK,
        }
    }

    /// The PPCLK id of the second video instance (VCLK1, DCLK1).
    pub const fn ppclk_instance(self, instance: u32) -> u32 {
        match (self, instance) {
            (ClockDomain::Vclk, 1) => PPCLK_VCLK_1,
            (ClockDomain::Dclk, 1) => PPCLK_DCLK_1,
            _ => self.ppclk(),
        }
    }

    /// The feature that must run for this table to come from PMFW (set_default_dpm_table)
    /// and for soft limits to apply (smu_cmn_clk_dpm_is_enabled).
    pub const fn feature(self) -> u64 {
        match self {
            ClockDomain::Soc => features::DPM_SOCCLK,
            ClockDomain::Gfx => features::DPM_GFXCLK,
            ClockDomain::Uclk => features::DPM_UCLK,
            ClockDomain::Fclk => features::DPM_FCLK,
            ClockDomain::Vclk => features::DPM_VCLK,
            ClockDomain::Dclk => features::DPM_DCLK,
            ClockDomain::Dcef => features::DPM_DCN,
        }
    }

    /// True for the domains whose soft limits are gated by a DPM feature; DCEF is not.
    pub const fn soft_limit_gated(self) -> bool {
        !matches!(self, ClockDomain::Dcef)
    }
}

/// The VBIOS boot clocks (smu->smu_table.boot_values) in 10 kHz units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BootClocks {
    pub gfxclk: u32,
    pub uclk: u32,
    pub socclk: u32,
    pub dcefclk: u32,
    pub vclk: u32,
    pub dclk: u32,
    pub fclk: u32,
}

impl BootClocks {
    /// The boot clock of a domain in MHz.
    pub const fn mhz(&self, domain: ClockDomain) -> u32 {
        let value = match domain {
            ClockDomain::Soc => self.socclk,
            ClockDomain::Gfx => self.gfxclk,
            ClockDomain::Uclk => self.uclk,
            ClockDomain::Fclk => self.fclk,
            ClockDomain::Vclk => self.vclk,
            ClockDomain::Dclk => self.dclk,
            ClockDomain::Dcef => self.dcefclk,
        };
        value / TEN_KHZ_PER_MHZ
    }
}

/// One smu_dpm_table: its levels in MHz and whether PMFW scales it finely.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpmTable {
    pub count: u32,
    pub levels: [u32; MAX_DPM_LEVELS],
    pub fine_grained: bool,
}

impl DpmTable {
    /// SMU_DPM_TABLE_MIN.
    pub const fn min(&self) -> u32 {
        if self.count > 0 {
            self.levels[0]
        } else {
            0
        }
    }

    /// SMU_DPM_TABLE_MAX.
    pub const fn max(&self) -> u32 {
        if self.count > 0 {
            self.levels[self.count as usize - 1]
        } else {
            0
        }
    }

    /// A one-level table at a boot clock (DPM feature off).
    pub const fn single(mhz: u32) -> DpmTable {
        let mut levels = [0; MAX_DPM_LEVELS];
        levels[0] = mhz;
        DpmTable { count: 1, levels, fine_grained: false }
    }
}

/// smu_pcie_table: the link levels after update_pcie_parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PcieTable {
    pub levels: u32,
    pub gen: [u8; NUM_LINK_LEVELS],
    pub lane: [u8; NUM_LINK_LEVELS],
    pub lclk_mhz: [u16; NUM_LINK_LEVELS],
}

/// One smu_umd_pstate entry: the profile clocks and the range last applied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pstate {
    pub min: u32,
    pub peak: u32,
    pub standard: u32,
    pub curr_min: u32,
    pub curr_max: u32,
}

/// The forced performance levels (enum amd_dpm_forced_level).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PerfLevel {
    #[default]
    Auto,
    Low,
    High,
    Manual,
    ProfileStandard,
    ProfileMinSclk,
    ProfileMinMclk,
    ProfilePeak,
    PerfDeterminism,
    ProfileExit,
}

impl PerfLevel {
    /// amdgpu_set_power_dpm_force_performance_level's names.
    pub fn parse(input: &str) -> Result<PerfLevel> {
        match input.trim() {
            "low" => Ok(PerfLevel::Low),
            "high" => Ok(PerfLevel::High),
            "auto" => Ok(PerfLevel::Auto),
            "manual" => Ok(PerfLevel::Manual),
            "profile_exit" => Ok(PerfLevel::ProfileExit),
            "profile_standard" => Ok(PerfLevel::ProfileStandard),
            "profile_min_sclk" => Ok(PerfLevel::ProfileMinSclk),
            "profile_min_mclk" => Ok(PerfLevel::ProfileMinMclk),
            "profile_peak" => Ok(PerfLevel::ProfilePeak),
            "perf_determinism" => Ok(PerfLevel::PerfDeterminism),
            _ => Err(Error::InvalidArgument),
        }
    }

    /// The name amdgpu_get_power_dpm_force_performance_level prints.
    pub const fn as_str(self) -> &'static str {
        match self {
            PerfLevel::Auto => "auto",
            PerfLevel::Low => "low",
            PerfLevel::High => "high",
            PerfLevel::Manual => "manual",
            PerfLevel::ProfileStandard => "profile_standard",
            PerfLevel::ProfileMinSclk => "profile_min_sclk",
            PerfLevel::ProfileMinMclk => "profile_min_mclk",
            PerfLevel::ProfilePeak => "profile_peak",
            PerfLevel::PerfDeterminism => "perf_determinism",
            PerfLevel::ProfileExit => "unknown",
        }
    }

    /// The UMD stable pstate levels (profile_mode_mask in smu_enable_umd_pstate).
    pub const fn is_umd_pstate(self) -> bool {
        matches!(
            self,
            PerfLevel::ProfileStandard | PerfLevel::ProfileMinSclk | PerfLevel::ProfileMinMclk | PerfLevel::ProfilePeak
        )
    }
}

/// The DPM state of one device: tables, PCIe levels, UMD pstates and the level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpmContext {
    pub tables: [DpmTable; DOMAIN_COUNT],
    pub pcie: PcieTable,
    pub pstates: [Pstate; DOMAIN_COUNT],
    pub level: PerfLevel,
    pub saved_level: PerfLevel,
    /// user_dpm_profile.clk_mask per domain, replayed after resume in manual mode.
    pub user_masks: [u32; DOMAIN_COUNT],
}

impl DpmContext {
    pub const EMPTY: DpmContext = DpmContext {
        tables: [DpmTable { count: 0, levels: [0; MAX_DPM_LEVELS], fine_grained: false }; DOMAIN_COUNT],
        pcie: PcieTable {
            levels: 0,
            gen: [0; NUM_LINK_LEVELS],
            lane: [0; NUM_LINK_LEVELS],
            lclk_mhz: [0; NUM_LINK_LEVELS],
        },
        pstates: [Pstate { min: 0, peak: 0, standard: 0, curr_min: 0, curr_max: 0 }; DOMAIN_COUNT],
        level: PerfLevel::Auto,
        saved_level: PerfLevel::Auto,
        user_masks: [0; DOMAIN_COUNT],
    };

    /// The table of a domain.
    pub fn table(&self, domain: ClockDomain) -> &DpmTable {
        &self.tables[domain as usize]
    }

    /// smu_v13_0_0_set_default_dpm_table: each running domain's levels from PMFW, the
    /// VBIOS boot clock otherwise; the top GFX level is capped at GameClockAc.
    pub fn set_default_tables<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        enabled: u64,
        boot: &BootClocks,
        info: &PptableInfo,
    ) -> Result<()> {
        for domain in ALL_DOMAINS {
            let table = if enabled & domain.feature() != 0 {
                single_dpm_table(hw, mailbox, domain)?
            } else {
                DpmTable::single(boot.mhz(domain))
            };
            self.tables[domain as usize] = table;
        }

        let gfx = &mut self.tables[ClockDomain::Gfx as usize];
        if enabled & ClockDomain::Gfx.feature() != 0 && info.game_clock_ac != 0 && gfx.max() > info.game_clock_ac as u32
        {
            gfx.levels[gfx.count as usize - 1] = info.game_clock_ac as u32;
        }

        Ok(())
    }

    /// smu_v13_0_0_populate_umd_state_clk.
    pub fn populate_umd_state_clk(&mut self, info: &PptableInfo) {
        for domain in ALL_DOMAINS {
            let table = self.tables[domain as usize];
            let pstate = &mut self.pstates[domain as usize];
            pstate.min = table.min();
            pstate.peak = table.max();
            pstate.standard = match domain {
                ClockDomain::Uclk => table.max(),
                _ => table.min(),
            };
        }

        let gfx = self.tables[ClockDomain::Gfx as usize];
        let pstate = &mut self.pstates[ClockDomain::Gfx as usize];
        let game = info.game_clock_ac as u32;
        let base = info.base_clock_ac as u32;
        pstate.peak = if game != 0 && game < gfx.max() { game } else { gfx.max() };
        pstate.standard = if base != 0 && base < gfx.max() { base } else { gfx.max() };
    }

    /// smu_v13_0_0_update_pcie_parameters: the SkuTable link levels clipped to what
    /// the platform supports; with PCIe DPM on, only levels above the caps are sent.
    pub fn update_pcie_parameters<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        info: &PptableInfo,
        gen_cap: u8,
        width_cap: u8,
        pcie_dpm: bool,
    ) -> Result<()> {
        self.pcie = PcieTable::default();
        for level in 0..NUM_LINK_LEVELS {
            if info.pcie_gen[level] == 0 && info.pcie_lane[level] == 0 && info.lclk_mhz[level] == 0 {
                continue;
            }
            let index = self.pcie.levels as usize;
            self.pcie.gen[index] = info.pcie_gen[level];
            self.pcie.lane[index] = info.pcie_lane[level];
            self.pcie.lclk_mhz[index] = info.lclk_mhz[level];
            self.pcie.levels += 1;
        }

        let count = self.pcie.levels as usize;
        if count == 0 {
            return Ok(());
        }

        let (mut gen_cap, mut width_cap) = (gen_cap, width_cap);
        if !pcie_dpm {
            gen_cap = gen_cap.min(self.pcie.gen[count - 1]);
            width_cap = width_cap.min(self.pcie.lane[count - 1]);
        }

        for index in 0..count {
            let over = self.pcie.gen[index] > gen_cap || self.pcie.lane[index] > width_cap;
            if pcie_dpm && !over {
                continue;
            }
            self.pcie.gen[index] = if pcie_dpm { self.pcie.gen[index].min(gen_cap) } else { gen_cap };
            self.pcie.lane[index] = if pcie_dpm { self.pcie.lane[index].min(width_cap) } else { width_cap };
            let argument = (index as u32) << 16 | (self.pcie.gen[index] as u32) << 8 | self.pcie.lane[index] as u32;
            mailbox.send(hw, crate::ip::smu13::PPSMC_MSG_OVERRIDE_PCIE_PARAMETERS, argument)?;
        }

        Ok(())
    }

    /// smu_v13_0_set_performance_level: the soft range each level asks for; manual and
    /// profile_exit leave the clocks alone. Video ranges go to both instances.
    pub fn set_performance_level<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        enabled: u64,
        level: PerfLevel,
    ) -> Result<()> {
        let automatic = level == PerfLevel::Auto;

        for domain in ALL_DOMAINS {
            if domain == ClockDomain::Dcef {
                continue;
            }
            let table = self.tables[domain as usize];
            let pstate = self.pstates[domain as usize];
            let (min, max) = match level {
                PerfLevel::High => (table.max(), table.max()),
                PerfLevel::Low => (table.min(), table.min()),
                PerfLevel::Auto => (table.min(), table.max()),
                PerfLevel::ProfileStandard => (pstate.standard, pstate.standard),
                PerfLevel::ProfilePeak => (pstate.peak, pstate.peak),
                PerfLevel::ProfileMinSclk if domain == ClockDomain::Gfx => (pstate.min, pstate.min),
                PerfLevel::ProfileMinMclk if domain == ClockDomain::Uclk => (pstate.min, pstate.min),
                PerfLevel::ProfileMinSclk | PerfLevel::ProfileMinMclk => (0, 0),
                PerfLevel::Manual | PerfLevel::ProfileExit => return Ok(()),
                PerfLevel::PerfDeterminism => return Err(Error::InvalidArgument),
            };
            if min == 0 || max == 0 {
                continue;
            }

            let instances = if matches!(domain, ClockDomain::Vclk | ClockDomain::Dclk) { 2 } else { 1 };
            for instance in 0..instances {
                set_soft_freq_range(hw, mailbox, enabled, domain, instance, min, max, automatic)?;
            }
            let pstate = &mut self.pstates[domain as usize];
            pstate.curr_min = min;
            pstate.curr_max = max;
        }

        Ok(())
    }

    /// smu_v13_0_0_force_clk_levels: the lowest and highest set bits of mask pick the soft
    /// range; fine-grained tables have two levels only.
    pub fn force_clk_levels<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        enabled: u64,
        domain: ClockDomain,
        mask: u32,
    ) -> Result<()> {
        if domain == ClockDomain::Dcef {
            return Ok(());
        }

        let table = self.tables[domain as usize];
        let (mut low, mut high) = if mask == 0 { (0, 0) } else { (mask.trailing_zeros(), 31 - mask.leading_zeros()) };
        if table.fine_grained {
            low = low.min(1);
            high = high.min(1);
        } else if high >= table.count || low >= table.count {
            return Err(Error::InvalidArgument);
        }

        let (min, max) = (table.levels[low as usize], table.levels[high as usize]);
        set_soft_freq_range(hw, mailbox, enabled, domain, 0, min, max, false)
    }

    /// smu_cmn_print_dpm_clk_levels for one domain at the current clock.
    pub fn format_levels<W: Write + ?Sized>(&self, domain: ClockDomain, current: u32, out: &mut W) -> fmt::Result {
        format_dpm_levels(self.table(domain), current, out)
    }

    /// smu_cmn_print_pcie_levels at the current link rate and width indices.
    pub fn format_pcie<W: Write + ?Sized>(&self, current_gen: u32, current_lane: u32, out: &mut W) -> fmt::Result {
        for index in 0..self.pcie.levels as usize {
            let gen = self.pcie.gen[index];
            let lane = self.pcie.lane[index];
            let marker = if current_gen == gen as u32 && current_lane == lane as u32 { "*" } else { "" };
            writeln!(
                out,
                "{}: {} {} {}Mhz {}",
                index,
                pcie_gen_name(gen),
                pcie_lane_name(lane),
                self.pcie.lclk_mhz[index],
                marker
            )?;
        }
        Ok(())
    }
}

/// The link speed names smu_cmn_print_pcie_levels prints.
const fn pcie_gen_name(gen: u8) -> &'static str {
    match gen {
        0 => "2.5GT/s,",
        1 => "5.0GT/s,",
        2 => "8.0GT/s,",
        3 => "16.0GT/s,",
        4 => "32.0GT/s,",
        5 => "64.0GT/s,",
        _ => "",
    }
}

/// The lane names smu_cmn_print_pcie_levels prints.
const fn pcie_lane_name(lane: u8) -> &'static str {
    match lane {
        1 => "x1",
        2 => "x2",
        3 => "x4",
        4 => "x8",
        5 => "x12",
        6 => "x16",
        7 => "x32",
        _ => "",
    }
}

/// smu_v13_0_set_single_dpm_table: level count and fine-grained flag, then each level.
pub fn single_dpm_table<H: Hardware + ?Sized>(
    hw: &mut H,
    mailbox: &mut SmuMailbox,
    domain: ClockDomain,
) -> Result<DpmTable> {
    let clk = domain.ppclk();
    let (count, fine_grained) = mailbox.dpm_level_info(hw, clk)?;
    let count = count.min(MAX_DPM_LEVELS as u32);
    let mut table = DpmTable { count, fine_grained, ..DpmTable::default() };

    for index in 0..count {
        table.levels[index as usize] = mailbox.dpm_freq_by_index(hw, clk, index)?;
    }

    Ok(table)
}

/// smu_v13_0_set_soft_freq_limited_range: nothing when the domain's DPM is off; the
/// maximum first (rounded up a MHz), then the minimum; automatic sends 0xffff and 0.
#[allow(clippy::too_many_arguments)]
pub fn set_soft_freq_range<H: Hardware + ?Sized>(
    hw: &mut H,
    mailbox: &mut SmuMailbox,
    enabled: u64,
    domain: ClockDomain,
    instance: u32,
    min: u32,
    max: u32,
    automatic: bool,
) -> Result<()> {
    if domain.soft_limit_gated() && enabled & domain.feature() == 0 {
        return Ok(());
    }

    let clk = domain.ppclk_instance(instance);
    if max > 0 {
        let value = if automatic { SOFT_FREQ_AUTO_MAX } else { max + SOFT_FREQ_ROUND_MHZ };
        mailbox.set_soft_freq(hw, clk, value, true)?;
    }
    if min > 0 {
        let value = if automatic { SOFT_FREQ_AUTO_MIN } else { min };
        mailbox.set_soft_freq(hw, clk, value, false)?;
    }

    Ok(())
}

/// smu_cmn_print_dpm_clk_levels: a deep-sleep line when the clock is under half the
/// minimum; discrete tables list every level, fine-grained ones min, current and max.
pub fn format_dpm_levels<W: Write + ?Sized>(table: &DpmTable, current: u32, out: &mut W) -> fmt::Result {
    let min = table.min();
    let max = table.max();
    let deep_sleep = current < min / 2;
    let mut first_index = 0;

    if deep_sleep {
        writeln!(out, "S: {}Mhz *", current)?;
        first_index = 1;
    }

    if !table.fine_grained || table.count == 1 {
        for index in 0..table.count as usize {
            let matched = !deep_sleep && freqs_match(current, table.levels[index]);
            writeln!(out, "{}: {}Mhz {}", first_index + index, table.levels[index], if matched { "*" } else { "" })?;
        }
        return Ok(());
    }

    let mut values = [min, max, 0];
    let mut count = 2;
    let mut selected = usize::MAX;
    if !deep_sleep {
        if freqs_match(current, min) {
            selected = 0;
        } else if freqs_match(current, max) {
            selected = 1;
        } else {
            selected = 1;
            count = 3;
            values = [min, current, max];
        }
    }

    for (index, value) in values.iter().enumerate().take(count) {
        writeln!(out, "{}: {}Mhz {}", first_index + index, value, if index == selected { "*" } else { "" })?;
    }
    Ok(())
}

const fn freqs_match(first: u32, second: u32) -> bool {
    first.abs_diff(second) <= FREQ_MATCH_MHZ
}

/// amdgpu_read_mask: space or newline separated level numbers, each at most 31.
pub fn parse_level_mask(input: &str) -> Result<u32> {
    let mut mask = 0u32;
    let mut any = false;

    for word in input.split([' ', '\n']) {
        if word.is_empty() {
            break;
        }
        let level = parse_unsigned(word)?;
        if level > MAX_MASK_LEVEL {
            return Err(Error::InvalidArgument);
        }
        mask |= 1 << level;
        any = true;
    }

    if any {
        Ok(mask)
    } else {
        Err(Error::InvalidArgument)
    }
}

/// kstrtoul with base 0: decimal, 0x hexadecimal or 0 octal.
pub fn parse_unsigned(word: &str) -> Result<u32> {
    let (digits, radix) = if let Some(hex) = word.strip_prefix("0x").or_else(|| word.strip_prefix("0X")) {
        (hex, 16)
    } else {
        match word.strip_prefix('0') {
            Some(octal) if !octal.is_empty() => (octal, 8),
            _ => (word, 10),
        }
    };
    u32::from_str_radix(digits, radix).map_err(|_| Error::InvalidArgument)
}

/// amdgpu_pm_parse_long_params: space separated signed decimals (kstrtol base 0).
pub fn parse_long_params(input: &str, out: &mut [i64]) -> Result<usize> {
    let mut count = 0;

    for word in input.split([' ', '\n', '\t']).filter(|word| !word.is_empty()) {
        if count == out.len() {
            return Err(Error::InvalidArgument);
        }
        let (negative, digits) = match word.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, word.strip_prefix('+').unwrap_or(word)),
        };
        let value = parse_unsigned(digits)? as i64;
        out[count] = if negative { -value } else { value };
        count += 1;
    }

    Ok(count)
}
