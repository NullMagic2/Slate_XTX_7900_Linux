//! Module: slate_xtx::display::timing
//! Purpose: the active outputs' timings after each commit, for the idle memory clock
//! policy (PM10) and the debugfs display file.
//! Created: 2026-12-09
//! Ported from: none upstream as such; amdgpu passes the same facts to the SMU through
//! dm_pp_apply_display_requirements and DC's clock manager.
//! Architecture: kernel/dm reports every enabled stream after a commit through
//! kernel/display.rs; this module keeps the snapshot and counts changes. The power
//! module (M09) reads the snapshot; the fields match power::idle_mclk::DisplayTiming.

/// DCN 3.2 drives at most four streams at once on Navi 31 (four OTGs in use).
pub const MAX_OUTPUTS: usize = 4;

/// One enabled stream's raster timing and adaptive-sync facts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutputTiming {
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

impl OutputTiming {
    pub const INACTIVE: OutputTiming = OutputTiming {
        active: false,
        h_active: 0,
        v_active: 0,
        h_total: 0,
        v_total: 0,
        pixel_clock_khz: 0,
        refresh_mhz: 0,
        vblank_us: 0,
        bpp: 0,
        adaptive_sync_enabled: false,
        adaptive_sync_active: false,
        vrr_min_refresh_mhz: 0,
        vrr_max_refresh_mhz: 0,
    };

    /// Refresh in millihertz from the pixel clock and totals, as drm_mode_vrefresh does.
    pub fn refresh_from_raster(pixel_clock_khz: u32, h_total: u32, v_total: u32) -> u32 {
        let pixels = h_total as u64 * v_total as u64;

        if pixels == 0 {
            return 0;
        }

        ((pixel_clock_khz as u64 * 1_000_000) / pixels) as u32
    }

    /// Vertical blank length in microseconds.
    pub fn vblank_from_raster(pixel_clock_khz: u32, h_total: u32, v_total: u32, v_active: u32) -> u32 {
        if pixel_clock_khz == 0 || v_total <= v_active {
            return 0;
        }

        let pixels = (v_total - v_active) as u64 * h_total as u64;

        ((pixels * 1_000) / pixel_clock_khz as u64) as u32
    }
}

/// The outputs of one device after its latest commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplaySnapshot {
    pub outputs: [OutputTiming; MAX_OUTPUTS],
    /// Commits that changed the set of timings, for the power module to notice.
    pub generation: u64,
}

impl DisplaySnapshot {
    pub const EMPTY: DisplaySnapshot =
        DisplaySnapshot { outputs: [OutputTiming::INACTIVE; MAX_OUTPUTS], generation: 0 };

    /// Enabled outputs.
    pub fn active_count(&self) -> usize {
        self.outputs.iter().filter(|output| output.active).count()
    }

    /// Replaces the snapshot; the generation moves only when something changed.
    pub fn update(&mut self, outputs: [OutputTiming; MAX_OUTPUTS]) -> bool {
        if outputs == self.outputs {
            return false;
        }

        self.outputs = outputs;
        self.generation += 1;

        true
    }
}

impl Default for DisplaySnapshot {
    fn default() -> DisplaySnapshot {
        DisplaySnapshot::EMPTY
    }
}
