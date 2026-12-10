//! Module: slate_xtx::display::vrr
//! Purpose: variable refresh rate decisions (DP07): whether a sink is FreeSync capable,
//! and the FreeSync state and range a CRTC runs with after each atomic check.
//! Created: 2026-12-09
//! Ported from: amdgpu_dm_connector.c amdgpu_dm_update_freesync_caps (range rule) and
//! amdgpu_dm_freesync.c amdgpu_dm_get_freesync_config_for_crtc, Linux 7.4-rc6.
//! Architecture: kernel/dm reads the EDID range through DRM, asks here through
//! kernel/display.rs, and hands the result to DC's freesync module, which builds the
//! VRR parameters, infopackets and low framerate compensation as upstream does.

/// A sink advertises FreeSync when its range spans more than 10 Hz.
pub const MIN_RANGE_SPAN_HZ: u32 = 10;

/// Microhertz per hertz, the unit of mod_freesync_config.
pub const UHZ_PER_HZ: u64 = 1_000_000;

/// enum mod_vrr_state values, as DC's freesync module expects them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VrrState {
    Unsupported = 0,
    Inactive = 1,
    ActiveVariable = 2,
    ActiveFixed = 3,
}

/// What the sink and the mode allow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VrrRequest {
    /// The sink's range from its EDID monitor range descriptor or AMD VSDB, in Hz.
    pub min_hz: u32,
    pub max_hz: u32,
    /// The connector reported FreeSync capable (range rule passed at detection).
    pub capable: bool,
    /// The mode's refresh rate, in Hz.
    pub mode_hz: u32,
    /// The compositor set the CRTC's VRR_ENABLED property.
    pub vrr_enabled: bool,
    /// A FreeSync video mode asked for a fixed refresh rate, in microhertz.
    pub fixed_uhz: u64,
}

/// The mod_freesync_config one CRTC gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrrConfig {
    pub supported: bool,
    pub state: VrrState,
    pub min_uhz: u64,
    pub max_uhz: u64,
    pub fixed_uhz: u64,
    /// Below-the-range compensation (frame doubling) and the VSIF packet are on
    /// whenever VRR is supported, as upstream sets btr and vsif_supported.
    pub btr: bool,
    pub vsif: bool,
}

impl VrrConfig {
    pub const UNSUPPORTED: VrrConfig = VrrConfig {
        supported: false,
        state: VrrState::Unsupported,
        min_uhz: 0,
        max_uhz: 0,
        fixed_uhz: 0,
        btr: false,
        vsif: false,
    };
}

/// amdgpu_dm_update_freesync_caps: a range wider than 10 Hz makes the sink capable.
pub fn sink_capable(min_hz: u32, max_hz: u32) -> bool {
    max_hz > min_hz && max_hz - min_hz > MIN_RANGE_SPAN_HZ
}

/// True when the sink can compensate below its range by repeating frames (LFC):
/// the top of the range is at least twice its bottom.
pub fn low_framerate_compensation(min_hz: u32, max_hz: u32) -> bool {
    min_hz != 0 && max_hz >= min_hz.saturating_mul(2)
}

/// amdgpu_dm_get_freesync_config_for_crtc: VRR is supported when the sink is capable
/// and the mode's rate is inside its range; the state follows the request.
pub fn config_for_crtc(request: &VrrRequest) -> VrrConfig {
    let supported = request.capable && request.mode_hz >= request.min_hz && request.mode_hz <= request.max_hz;

    if !supported {
        return VrrConfig::UNSUPPORTED;
    }

    let state = if request.fixed_uhz != 0 {
        VrrState::ActiveFixed
    } else if request.vrr_enabled {
        VrrState::ActiveVariable
    } else {
        VrrState::Inactive
    };

    VrrConfig {
        supported,
        state,
        min_uhz: request.min_hz as u64 * UHZ_PER_HZ,
        max_uhz: request.max_hz as u64 * UHZ_PER_HZ,
        fixed_uhz: if state == VrrState::ActiveFixed { request.fixed_uhz } else { 0 },
        btr: true,
        vsif: true,
    }
}

/// The standard frame rates FreeSync video modes are offered at, in millihertz (add_fs_modes).
pub const VIDEO_RATES_MHZ: [u32; 11] =
    [23_976, 24_000, 25_000, 29_970, 30_000, 48_000, 50_000, 60_000, 72_000, 96_000, 120_000];

/// The raster of the sink's highest-refresh mode, which FreeSync video modes stretch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BaseRaster {
    pub clock_khz: u32,
    pub htotal: u32,
    pub vdisplay: u32,
    pub vsync_start: u32,
    pub vsync_end: u32,
    pub vtotal: u32,
}

impl BaseRaster {
    /// Refresh rate in millihertz.
    pub fn refresh_mhz(&self) -> u64 {
        let pixels = self.htotal as u64 * self.vtotal as u64;

        if pixels == 0 {
            return 0;
        }

        self.clock_khz as u64 * 1_000_000 / pixels
    }
}

/// add_fs_modes: for each standard rate inside the range and below the base mode's,
/// the longer vtotal (the front porch grows) that runs the base raster at that rate.
/// Returns how many entries of out were filled.
pub fn video_mode_vtotals(
    base: &BaseRaster,
    min_hz: u32,
    max_hz: u32,
    out: &mut [u32; VIDEO_RATES_MHZ.len()],
) -> usize {
    let mut count = 0;

    for rate in VIDEO_RATES_MHZ {
        if base.refresh_mhz() < rate as u64 || rate < min_hz * 1000 || rate > max_hz * 1000 || base.htotal == 0 {
            continue;
        }

        let target = base.clock_khz as u64 * 1_000_000 / (rate as u64 * base.htotal as u64);

        // Like upstream, the stretch only grows the front porch; any other shape is illegal.
        if target < base.vtotal as u64 || target > u16::MAX as u64 {
            continue;
        }

        let grow = (target - base.vtotal as u64) as u32;

        if base.vsync_start + grow < base.vdisplay || base.vsync_end + grow < base.vsync_start + grow {
            continue;
        }

        if !out[..count].contains(&(target as u32)) {
            out[count] = target as u32;
            count += 1;
        }
    }

    count
}

/// amdgpu_dm_set_freesync_fixed_config: the fixed rate a FreeSync video mode asks for.
pub fn fixed_refresh_uhz(clock_khz: u32, htotal: u32, vtotal: u32) -> u64 {
    let pixels = htotal as u64 * vtotal as u64;

    if pixels == 0 {
        return 0;
    }

    clock_khz as u64 * 1000 * UHZ_PER_HZ / pixels
}
