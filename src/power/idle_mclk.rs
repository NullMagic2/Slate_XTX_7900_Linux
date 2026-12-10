//! Module: slate_xtx::power::idle_mclk
//! Purpose: documented idle memory-clock policy for single and multi-monitor setups (PM10).
//! Created: 2026-12-09
//! Architecture: improvement over upstream amdgpu (drm/amd #2315, #2758, #2460, #6019).
//! The display module feeds active DisplayTiming entries here; evaluate() chooses the
//! lowest glitch-free UCLK P-state using blanking alignment, idle VRR parking or Navi 31
//! MALL/FPO prefetch, falling back to max MCLK only when no switch window exists. The
//! result goes to PMFW as a UCLK hard minimum.

use core::fmt::{self, Write};

use crate::error::Result;
use crate::ip::smu13::{features, SmuMailbox, PPCLK_UCLK};
use crate::ip::Hardware;
use crate::power::dpm::{ClockDomain, DpmContext, MAX_DPM_LEVELS};

/// DCN 3.2 supports up to six simultaneous display pipes.
pub const MAX_DISPLAYS: usize = 6;

/// Navi 31 GDDR6 P-state switch latency requiring a quiet VRAM window (microseconds).
pub const MIN_VBLANK_SWITCH_US: u32 = 240;

/// Navi 31 Infinity Cache (MALL) sizes: 96 MiB on 7900 XTX, 80 MiB on 7900 XT.
pub const NAVI31_XTX_MALL_BYTES: u64 = 96 << 20;
pub const NAVI31_XT_MALL_BYTES: u64 = 80 << 20;

/// Reserve 25% of MALL for GPU L3 traffic; up to 75% is eligible for display FPO/SubVP.
const MALL_USABLE_NUM: u64 = 3;
const MALL_USABLE_DEN: u64 = 4;

/// Conservative display scanout bandwidth per MHz of UCLK (MB/s per MHz on 384-bit GDDR6).
const DISPLAY_BW_MB_PER_MHZ: u32 = 120;

/// Tolerance when comparing refresh rates in millihertz (0.5 Hz).
pub const REFRESH_MATCH_TOLERANCE_MHZ: u32 = 500;

/// Maximum integer ratio checked for harmonic multi-display refresh alignment (e.g. 60/120/240).
const MAX_HARMONIC_MULTIPLE: u32 = 4;

/// Minimum refresh rate difference (mHz) required for a valid VRR overlap.
const MIN_VRR_REFRESH_MHZ: u32 = 30_000;

/// Maximum pixel-clock-to-bandwidth safety headroom percentage (125% = 25% margin).
const BANDWIDTH_HEADROOM_PCT: u64 = 125;
const PCT_DENOM: u64 = 100;
const BITS_PER_BYTE: u64 = 8;
const KHZ_PER_MHZ: u64 = 1_000;

/// Timing and adaptive-sync facts for one active display output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayTiming {
    pub active: bool,
    pub h_active: u32,
    pub v_active: u32,
    pub h_total: u32,
    pub v_total: u32,
    pub pixel_clock_khz: u32,
    pub refresh_mhz: u32,
    pub vblank_us: u32,
    pub bpp: u8,
    pub adaptive_sync_enabled: bool,
    pub adaptive_sync_active: bool,
    pub vrr_min_refresh_mhz: u32,
    pub vrr_max_refresh_mhz: u32,
}

impl DisplayTiming {
    /// Inactive display slot, usable in static arrays.
    pub const INACTIVE: DisplayTiming = DisplayTiming {
        active: false,
        h_active: 0,
        v_active: 0,
        h_total: 0,
        v_total: 0,
        pixel_clock_khz: 0,
        refresh_mhz: 0,
        vblank_us: 0,
        bpp: 32,
        adaptive_sync_enabled: false,
        adaptive_sync_active: false,
        vrr_min_refresh_mhz: 0,
        vrr_max_refresh_mhz: 0,
    };

    /// Computes active VBLANK duration in microseconds from raster timings when not supplied.
    pub const fn effective_vblank_us(&self) -> u32 {
        if self.vblank_us > 0 {
            return self.vblank_us;
        }
        if self.pixel_clock_khz == 0 || self.v_total <= self.v_active || self.h_total == 0 {
            return 0;
        }
        let blank_pixels = (self.v_total - self.v_active) as u64 * self.h_total as u64;
        ((blank_pixels * KHZ_PER_MHZ) / self.pixel_clock_khz as u64) as u32
    }

    /// Estimated scanout bandwidth in MB/s with 25% FIFO/watermark headroom.
    pub const fn scanout_bandwidth_mb_s(&self) -> u32 {
        if !self.active || self.pixel_clock_khz == 0 {
            return 0;
        }
        let bytes_per_pixel = if self.bpp == 0 { 4 } else { (self.bpp as u64 + 7) / BITS_PER_BYTE };
        let raw_kb_s = self.pixel_clock_khz as u64 * bytes_per_pixel;
        let with_margin = (raw_kb_s * BANDWIDTH_HEADROOM_PCT) / PCT_DENOM;
        (with_margin / KHZ_PER_MHZ) as u32
    }

    /// Framebuffer bytes required to cache one scanout frame in MALL for FPO/SubVP.
    pub const fn frame_bytes(&self) -> u64 {
        if !self.active {
            return 0;
        }
        let bytes_per_pixel = if self.bpp == 0 { 4 } else { (self.bpp as u64 + 7) / BITS_PER_BYTE };
        self.h_active as u64 * self.v_active as u64 * bytes_per_pixel
    }
}

/// Complete set of inputs consumed by the idle memory-clock policy (PM10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayConfig {
    pub displays: [DisplayTiming; MAX_DISPLAYS],
    pub mall_capacity_bytes: u64,
    pub mall_fpo_supported: bool,
    pub allow_timing_alignment: bool,
}

impl DisplayConfig {
    /// Headless default with Navi 31 XTX 96 MiB MALL enabled.
    pub const HEADLESS: DisplayConfig = DisplayConfig {
        displays: [DisplayTiming::INACTIVE; MAX_DISPLAYS],
        mall_capacity_bytes: NAVI31_XTX_MALL_BYTES,
        mall_fpo_supported: true,
        allow_timing_alignment: true,
    };

    /// Counts currently active displays.
    pub fn active_count(&self) -> u32 {
        let mut count = 0u32;
        for display in &self.displays {
            if display.active {
                count += 1;
            }
        }
        count
    }

    /// Usable MALL budget for display FPO/SubVP caching.
    pub const fn usable_mall_bytes(&self) -> u64 {
        (self.mall_capacity_bytes * MALL_USABLE_NUM) / MALL_USABLE_DEN
    }
}

/// High-level MCLK switching strategy selected by the policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MclkSwitchMode {
    DynamicFullRange,
    DynamicAdaptiveSyncIdle,
    DynamicAlignedBlanking,
    DynamicWithMallFpo,
    IntermediateFloor,
    LockedMax,
}

impl MclkSwitchMode {
    /// Human-readable mode label for debugfs.
    pub const fn as_str(self) -> &'static str {
        match self {
            MclkSwitchMode::DynamicFullRange => "dynamic_full_range",
            MclkSwitchMode::DynamicAdaptiveSyncIdle => "dynamic_adaptive_sync_idle",
            MclkSwitchMode::DynamicAlignedBlanking => "dynamic_aligned_blanking",
            MclkSwitchMode::DynamicWithMallFpo => "dynamic_with_mall_fpo",
            MclkSwitchMode::IntermediateFloor => "intermediate_floor",
            MclkSwitchMode::LockedMax => "locked_max",
        }
    }
}

/// Timing-alignment hint handed back to the display module (M10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimingAlignmentPlan {
    None,
    ParkIdleVrrAtNominal,
    PhaseLockMatchingRefresh { target_refresh_mhz: u32 },
    HarmonicVblankAlign { base_refresh_mhz: u32 },
    CommonVrrIdleRate { target_refresh_mhz: u32 },
    MallSubVpPrefetch,
}

/// Explicit reason why the policy selected a particular MCLK switch mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MclkPolicyReason {
    HeadlessNoDisplays,
    SingleDisplayVblankWindow,
    SingleDisplayIdleVrrParked,
    SingleDisplayMallFpo,
    SingleDisplayShortVblankNoMall,
    MultiDisplayPhaseAligned,
    MultiDisplayHarmonicAligned,
    MultiDisplayMallFpo,
    MultiDisplayCommonVrrIdleRate,
    DisplayBandwidthRequiresHigherFloor,
    ActiveVrrNoMallWindow,
    MixedRefreshNoCommonWindow,
}

impl MclkPolicyReason {
    /// Concise explanation printed in debugfs so regressions are immediately diagnosable.
    pub const fn describe(self) -> &'static str {
        match self {
            MclkPolicyReason::HeadlessNoDisplays => "no active displays; full MCLK DPM range allowed",
            MclkPolicyReason::SingleDisplayVblankWindow => "single display VBLANK meets UCLK switch window",
            MclkPolicyReason::SingleDisplayIdleVrrParked => {
                "adaptive sync idle on desktop; parked at nominal refresh for low MCLK"
            }
            MclkPolicyReason::SingleDisplayMallFpo => "single display uses MALL FPO/SubVP for glitch-free switch",
            MclkPolicyReason::SingleDisplayShortVblankNoMall => {
                "single display VBLANK shorter than 240 us and frame exceeds MALL"
            }
            MclkPolicyReason::MultiDisplayPhaseAligned => "matching refresh rates phase-locked for common VBLANK",
            MclkPolicyReason::MultiDisplayHarmonicAligned => "harmonic refresh rates share periodic common VBLANK",
            MclkPolicyReason::MultiDisplayMallFpo => "mixed refresh displays fit in MALL FPO/SubVP switch window",
            MclkPolicyReason::MultiDisplayCommonVrrIdleRate => {
                "mixed displays aligned to common idle rate inside shared VRR overlap"
            }
            MclkPolicyReason::DisplayBandwidthRequiresHigherFloor => {
                "display scanout bandwidth exceeds lowest MCLK level; raised floor"
            }
            MclkPolicyReason::ActiveVrrNoMallWindow => {
                "live VRR flips active and total scanout exceeds MALL; locked to max MCLK"
            }
            MclkPolicyReason::MixedRefreshNoCommonWindow => {
                "no common blanking window, no VRR overlap and exceeds MALL; locked to max MCLK"
            }
        }
    }
}

/// Output decision produced by IdleMclkPolicy::evaluate (PM10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleMclkDecision {
    pub active_displays: u32,
    pub mode: MclkSwitchMode,
    pub allowed_min_mclk_mhz: u16,
    pub allowed_max_mclk_mhz: u16,
    pub uclk_fast_switch: bool,
    pub alignment: TimingAlignmentPlan,
    pub reason: MclkPolicyReason,
    pub total_bandwidth_mb_s: u32,
    pub min_vblank_us: u32,
    pub mall_used_bytes: u64,
    pub mall_usable_bytes: u64,
    pub mall_fits: bool,
    pub any_vrr_enabled: bool,
    pub any_vrr_active: bool,
}

/// Stateful idle memory-clock policy owner (PM10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleMclkPolicy {
    pub config: DisplayConfig,
    pub mclk_levels: [u16; MAX_DPM_LEVELS],
    pub mclk_count: u8,
    pub decision: IdleMclkDecision,
    /// The UCLK hard minimum last sent to PMFW (0 when none was).
    pub applied_floor_mhz: u16,
    pub evaluations: u64,
}

impl IdleMclkPolicy {
    /// The policy before the UCLK table is known: headless, nothing decided.
    pub const INITIAL: IdleMclkPolicy = IdleMclkPolicy {
        config: DisplayConfig::HEADLESS,
        mclk_levels: [0; MAX_DPM_LEVELS],
        mclk_count: 0,
        decision: IdleMclkDecision {
            active_displays: 0,
            mode: MclkSwitchMode::DynamicFullRange,
            allowed_min_mclk_mhz: 0,
            allowed_max_mclk_mhz: 0,
            uclk_fast_switch: false,
            alignment: TimingAlignmentPlan::None,
            reason: MclkPolicyReason::HeadlessNoDisplays,
            total_bandwidth_mb_s: 0,
            min_vblank_us: 0,
            mall_used_bytes: 0,
            mall_usable_bytes: DisplayConfig::HEADLESS.usable_mall_bytes(),
            mall_fits: true,
            any_vrr_enabled: false,
            any_vrr_active: false,
        },
        applied_floor_mhz: 0,
        evaluations: 0,
    };

    /// Takes the UCLK levels from the DPM tables.
    pub fn sync_from_dpm(&mut self, dpm: &DpmContext) {
        let table = dpm.table(ClockDomain::Uclk);
        self.mclk_count = table.count.min(MAX_DPM_LEVELS as u32) as u8;
        for (slot, level) in self.mclk_levels.iter_mut().zip(table.levels.iter()) {
            *slot = (*level).min(u16::MAX as u32) as u16;
        }
    }

    /// Updates active display configuration and recomputes the idle MCLK decision.
    pub fn update_displays(&mut self, config: DisplayConfig) -> IdleMclkDecision {
        self.config = config;
        self.evaluate()
    }

    /// Evaluates the documented policy over the current DisplayConfig and MCLK levels.
    pub fn evaluate(&mut self) -> IdleMclkDecision {
        let count = self.mclk_count as usize;
        let min_mclk = if count > 0 { self.mclk_levels[0] } else { 0 };
        let max_mclk = if count > 0 { self.mclk_levels[count - 1] } else { 0 };

        let mut active_displays = 0u32;
        let mut total_bw = 0u32;
        let mut mall_used = 0u64;
        let mut min_vblank = u32::MAX;
        let mut any_vrr_enabled = false;
        let mut any_vrr_active = false;

        for display in &self.config.displays {
            if !display.active {
                continue;
            }
            active_displays += 1;
            total_bw = total_bw.saturating_add(display.scanout_bandwidth_mb_s());
            mall_used = mall_used.saturating_add(display.frame_bytes());
            min_vblank = min_vblank.min(display.effective_vblank_us());
            any_vrr_enabled |= display.adaptive_sync_enabled;
            any_vrr_active |= display.adaptive_sync_active;
        }

        if active_displays == 0 {
            min_vblank = 0;
        }

        let mall_usable = self.config.usable_mall_bytes();
        let mall_fits = self.config.mall_fpo_supported && mall_used <= mall_usable;
        let bw_floor = self.lowest_level_for_bandwidth(total_bw, min_mclk, max_mclk);

        let (mut mode, mut target_min, alignment, mut reason, fast_switch) = if active_displays == 0 {
            (
                MclkSwitchMode::DynamicFullRange,
                min_mclk,
                TimingAlignmentPlan::None,
                MclkPolicyReason::HeadlessNoDisplays,
                false,
            )
        } else if active_displays == 1 {
            self.decide_single(bw_floor, max_mclk, min_vblank, mall_fits, any_vrr_enabled, any_vrr_active)
        } else {
            self.decide_multi(bw_floor, max_mclk, min_vblank, mall_fits, any_vrr_enabled, any_vrr_active)
        };

        // Never drop below scanout bandwidth floor; if raised above min, record cleanly.
        if mode != MclkSwitchMode::LockedMax && target_min < bw_floor {
            target_min = bw_floor;
        }
        if mode == MclkSwitchMode::DynamicFullRange && target_min > min_mclk {
            mode = MclkSwitchMode::IntermediateFloor;
            reason = MclkPolicyReason::DisplayBandwidthRequiresHigherFloor;
        }

        // Keep allowed_max_mclk_mhz at max_mclk so MCLK never sticks low under load (#2460).
        let decision = IdleMclkDecision {
            active_displays,
            mode,
            allowed_min_mclk_mhz: target_min,
            allowed_max_mclk_mhz: max_mclk,
            uclk_fast_switch: fast_switch,
            alignment,
            reason,
            total_bandwidth_mb_s: total_bw,
            min_vblank_us: min_vblank,
            mall_used_bytes: mall_used,
            mall_usable_bytes: mall_usable,
            mall_fits,
            any_vrr_enabled,
            any_vrr_active,
        };

        self.decision = decision;
        self.evaluations = self.evaluations.saturating_add(1);
        decision
    }

    fn decide_single(
        &self,
        bw_floor: u16,
        max_mclk: u16,
        vblank_us: u32,
        mall_fits: bool,
        vrr_enabled: bool,
        vrr_active: bool,
    ) -> (MclkSwitchMode, u16, TimingAlignmentPlan, MclkPolicyReason, bool) {
        if vrr_active {
            if mall_fits {
                return (
                    MclkSwitchMode::DynamicWithMallFpo,
                    bw_floor,
                    TimingAlignmentPlan::MallSubVpPrefetch,
                    MclkPolicyReason::SingleDisplayMallFpo,
                    true,
                );
            }
            if vblank_us >= MIN_VBLANK_SWITCH_US {
                return (
                    MclkSwitchMode::DynamicFullRange,
                    bw_floor,
                    TimingAlignmentPlan::None,
                    MclkPolicyReason::SingleDisplayVblankWindow,
                    false,
                );
            }
            return (
                MclkSwitchMode::LockedMax,
                max_mclk,
                TimingAlignmentPlan::None,
                MclkPolicyReason::ActiveVrrNoMallWindow,
                false,
            );
        }

        if vrr_enabled && vblank_us >= MIN_VBLANK_SWITCH_US {
            // Fixes drm/amd #6019: idle desktop with adaptive sync enabled parks at nominal
            // refresh so UCLK drops to lowest P-state instead of locking at 1249 MHz.
            return (
                MclkSwitchMode::DynamicAdaptiveSyncIdle,
                bw_floor,
                TimingAlignmentPlan::ParkIdleVrrAtNominal,
                MclkPolicyReason::SingleDisplayIdleVrrParked,
                false,
            );
        }

        if vblank_us >= MIN_VBLANK_SWITCH_US {
            return (
                MclkSwitchMode::DynamicFullRange,
                bw_floor,
                TimingAlignmentPlan::None,
                MclkPolicyReason::SingleDisplayVblankWindow,
                false,
            );
        }

        if mall_fits {
            return (
                MclkSwitchMode::DynamicWithMallFpo,
                bw_floor,
                TimingAlignmentPlan::MallSubVpPrefetch,
                MclkPolicyReason::SingleDisplayMallFpo,
                true,
            );
        }

        (
            MclkSwitchMode::LockedMax,
            max_mclk,
            TimingAlignmentPlan::None,
            MclkPolicyReason::SingleDisplayShortVblankNoMall,
            false,
        )
    }

    fn decide_multi(
        &self,
        bw_floor: u16,
        max_mclk: u16,
        min_vblank_us: u32,
        mall_fits: bool,
        _vrr_enabled: bool,
        vrr_active: bool,
    ) -> (MclkSwitchMode, u16, TimingAlignmentPlan, MclkPolicyReason, bool) {
        if vrr_active {
            if mall_fits {
                return (
                    MclkSwitchMode::DynamicWithMallFpo,
                    bw_floor,
                    TimingAlignmentPlan::MallSubVpPrefetch,
                    MclkPolicyReason::MultiDisplayMallFpo,
                    true,
                );
            }
            return (
                MclkSwitchMode::LockedMax,
                max_mclk,
                TimingAlignmentPlan::None,
                MclkPolicyReason::ActiveVrrNoMallWindow,
                false,
            );
        }

        if self.config.allow_timing_alignment && min_vblank_us >= MIN_VBLANK_SWITCH_US {
            if let Some(target_refresh) = self.matching_refresh_mhz() {
                return (
                    MclkSwitchMode::DynamicAlignedBlanking,
                    bw_floor,
                    TimingAlignmentPlan::PhaseLockMatchingRefresh { target_refresh_mhz: target_refresh },
                    MclkPolicyReason::MultiDisplayPhaseAligned,
                    false,
                );
            }

            if let Some(base_refresh) = self.harmonic_base_refresh_mhz() {
                return (
                    MclkSwitchMode::DynamicAlignedBlanking,
                    bw_floor,
                    TimingAlignmentPlan::HarmonicVblankAlign { base_refresh_mhz: base_refresh },
                    MclkPolicyReason::MultiDisplayHarmonicAligned,
                    false,
                );
            }
        }

        // Mixed non-harmonic refresh rates (e.g. 165 Hz + 144 Hz, or 60 + 144 + 165 Hz):
        // prefer Navi 31 MALL/SubVP FPO when active frames fit inside usable MALL.
        if mall_fits {
            return (
                MclkSwitchMode::DynamicWithMallFpo,
                bw_floor,
                TimingAlignmentPlan::MallSubVpPrefetch,
                MclkPolicyReason::MultiDisplayMallFpo,
                true,
            );
        }

        // If frames exceed MALL, check whether every display shares a VRR idle rate overlap.
        if self.config.allow_timing_alignment && min_vblank_us >= MIN_VBLANK_SWITCH_US {
            if let Some(common_rate) = self.common_vrr_overlap_mhz() {
                return (
                    MclkSwitchMode::DynamicAlignedBlanking,
                    bw_floor,
                    TimingAlignmentPlan::CommonVrrIdleRate { target_refresh_mhz: common_rate },
                    MclkPolicyReason::MultiDisplayCommonVrrIdleRate,
                    false,
                );
            }
        }

        (
            MclkSwitchMode::LockedMax,
            max_mclk,
            TimingAlignmentPlan::None,
            MclkPolicyReason::MixedRefreshNoCommonWindow,
            false,
        )
    }

    fn lowest_level_for_bandwidth(&self, total_bw_mb_s: u32, min_mclk: u16, max_mclk: u16) -> u16 {
        let count = self.mclk_count as usize;
        if count == 0 {
            return min_mclk;
        }

        for idx in 0..count {
            let mhz = self.mclk_levels[idx];
            let capacity = (mhz as u32).saturating_mul(DISPLAY_BW_MB_PER_MHZ);
            if capacity >= total_bw_mb_s {
                return mhz;
            }
        }

        max_mclk
    }

    fn matching_refresh_mhz(&self) -> Option<u32> {
        let mut reference: Option<u32> = None;

        for display in &self.config.displays {
            if !display.active {
                continue;
            }
            if display.refresh_mhz == 0 {
                return None;
            }
            match reference {
                None => reference = Some(display.refresh_mhz),
                Some(ref_mhz) => {
                    if display.refresh_mhz.abs_diff(ref_mhz) > REFRESH_MATCH_TOLERANCE_MHZ {
                        return None;
                    }
                }
            }
        }

        reference
    }

    fn harmonic_base_refresh_mhz(&self) -> Option<u32> {
        let mut slowest = u32::MAX;

        for display in &self.config.displays {
            if !display.active {
                continue;
            }
            if display.refresh_mhz == 0 {
                return None;
            }
            slowest = slowest.min(display.refresh_mhz);
        }

        if slowest == u32::MAX || slowest == 0 {
            return None;
        }

        for display in &self.config.displays {
            if !display.active {
                continue;
            }
            let mut matched = false;
            for mult in 1..=MAX_HARMONIC_MULTIPLE {
                let target = slowest.saturating_mul(mult);
                if display.refresh_mhz.abs_diff(target) <= REFRESH_MATCH_TOLERANCE_MHZ {
                    matched = true;
                    break;
                }
            }
            if !matched {
                return None;
            }
        }

        Some(slowest)
    }

    fn common_vrr_overlap_mhz(&self) -> Option<u32> {
        let mut low = MIN_VRR_REFRESH_MHZ;
        let mut high = u32::MAX;
        let mut any = false;

        for display in &self.config.displays {
            if !display.active {
                continue;
            }
            any = true;
            if !display.adaptive_sync_enabled || display.vrr_max_refresh_mhz < display.vrr_min_refresh_mhz {
                return None;
            }
            low = low.max(display.vrr_min_refresh_mhz);
            high = high.min(display.vrr_max_refresh_mhz);
        }

        if any && low <= high && high < u32::MAX {
            Some(low)
        } else {
            None
        }
    }

    /// Applies the decision as a UCLK hard minimum (the floor PMFW may not go under);
    /// the soft range stays the performance level's. Nothing is sent without UCLK DPM
    /// or when the floor did not change.
    pub fn apply_to_smu<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        enabled: u64,
    ) -> Result<()> {
        let floor = self.decision.allowed_min_mclk_mhz;
        if enabled & features::DPM_UCLK == 0 || floor == 0 || floor == self.applied_floor_mhz {
            return Ok(());
        }

        mailbox.set_hard_freq(hw, PPCLK_UCLK, floor as u32, false)?;
        self.applied_floor_mhz = floor;
        Ok(())
    }

    /// PMFW forgot the floor (reset, resume): the next apply sends it again.
    pub fn forget_applied(&mut self) {
        self.applied_floor_mhz = 0;
    }

    /// Formats policy inputs, decision, alignment plan and reason for debugfs (PM10).
    pub fn format_debugfs<W: Write + ?Sized>(&self, out: &mut W) -> fmt::Result {
        let d = &self.decision;
        writeln!(out, "idle_mclk_policy:")?;
        writeln!(out, "  mode: {}", d.mode.as_str())?;
        writeln!(out, "  reason: {}", d.reason.describe())?;
        writeln!(out, "  allowed_mclk_mhz: {}..={}", d.allowed_min_mclk_mhz, d.allowed_max_mclk_mhz)?;
        writeln!(out, "  applied_uclk_hard_min_mhz: {}", self.applied_floor_mhz)?;
        writeln!(out, "  uclk_fast_switch: {}", d.uclk_fast_switch)?;
        writeln!(out, "  active_displays: {}", d.active_displays)?;
        writeln!(out, "  total_bandwidth_mb_s: {}", d.total_bandwidth_mb_s)?;
        writeln!(out, "  min_vblank_us: {}", d.min_vblank_us)?;
        writeln!(out, "  mall_bytes: used={} usable={} fits={}", d.mall_used_bytes, d.mall_usable_bytes, d.mall_fits)?;
        writeln!(out, "  adaptive_sync: enabled={} active={}", d.any_vrr_enabled, d.any_vrr_active)?;
        writeln!(out, "  alignment_plan: {:?}", d.alignment)?;

        for (idx, display) in self.config.displays.iter().enumerate() {
            if !display.active {
                continue;
            }
            writeln!(
                out,
                "  display[{}]: {}x{}@{}.{:03}Hz vblank={}us vrr={}/{} frame_kib={}",
                idx,
                display.h_active,
                display.v_active,
                display.refresh_mhz / 1000,
                display.refresh_mhz % 1000,
                display.effective_vblank_us(),
                display.adaptive_sync_enabled,
                display.adaptive_sync_active,
                display.frame_bytes() >> 10
            )?;
        }

        Ok(())
    }
}
