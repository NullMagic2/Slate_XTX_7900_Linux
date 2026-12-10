//! Module: slate_xtx::reserve::throttle
//! Purpose: anti-thrash rules for eviction: a byte budget for buffer moves made on
//! behalf of submissions, a per-buffer hold time after each move, and the VRAM
//! pressure state with hysteresis that gates moving buffers back.
//! Created: 2026-12-09
//! Ported from: amdgpu_cs.c amdgpu_cs_get_threshold_for_moves, bytes_to_us, us_to_bytes
//! and amdgpu_cs_report_moved_bytes, with amdgpu_device.c's default move rate,
//! Linux 7.4-rc6. Architecture: the memory manager owns one Throttle under the memory
//! lock; CS validation asks threshold, eviction asks recently_moved, restore asks calm.

/// Most microseconds of move credit that can pile up (per-IB throttling upstream).
pub const ACCUM_US_UPPER_BOUND: i64 = 200_000;

/// log2 of the sustained move rate in MB/s; upstream's default amdgpu_moverate is 8.
pub const LOG2_MAX_MBPS: u32 = 3;

/// With this much VRAM free (or FREE_FRACTION of it) moves are allowed right away.
pub const FREE_FAST_BYTES: u64 = 128 << 20;
pub const FREE_FAST_DIVISOR: u64 = 8;

/// A dGPU may fill a quarter of free VRAM at once.
pub const FREE_FILL_DIVISOR: u64 = 4;

/// A buffer moves between VRAM and system memory at most once per interval (RS07).
pub const MOVE_INTERVAL_NS: u64 = 1_000_000_000;

/// Pressure begins when an allocation has to evict or fall back, and ends once free
/// ordinary VRAM stays above the high watermark for CALM_NS without new evictions.
pub const CALM_NS: u64 = 1_000_000_000;

/// The high watermark: 1/16 of VRAM, at least 256 MiB but never above a quarter of
/// VRAM. Restores stop when free VRAM would drop below the low watermark, half of it,
/// so they never cause pressure themselves.
pub const HIGH_WATERMARK_DIVISOR: u64 = 16;
pub const HIGH_WATERMARK_MIN: u64 = 256 << 20;
pub const HIGH_WATERMARK_MAX_DIVISOR: u64 = 4;

const NS_PER_US: u64 = 1000;

/// Counters for sysfs and the pressure suite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoveStats {
    /// Buffers evicted from VRAM, and buffers moved back by the restore work.
    pub evictions: u64,
    pub restores: u64,
    /// Bytes moved for CS validation, evictions included.
    pub validate_bytes: u64,
    /// Validations that left a buffer in an allowed domain because the budget ran out
    /// or the buffer moved too recently.
    pub throttled: u64,
    /// Evictions that found only protected or recently moved buffers, so the
    /// allocation fell back instead.
    pub refused: u64,
    /// Times pressure began.
    pub pressure_events: u64,
}

/// The throttle state of one device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Throttle {
    accum_us: i64,
    last_update_us: u64,
    /// Monotonic time of the last eviction, and whether pressure is on.
    last_pressure_ns: u64,
    under_pressure: bool,
    pub stats: MoveStats,
}

/// bytes_to_us: how long moving bytes takes at the allowed rate.
fn bytes_to_us(bytes: u64) -> i64 {
    (bytes >> LOG2_MAX_MBPS) as i64
}

/// us_to_bytes: credit in microseconds is a million per second, so shifting by log2
/// of the MB/s gives bytes.
fn us_to_bytes(us: i64) -> u64 {
    if us <= 0 {
        0
    } else {
        (us as u64) << LOG2_MAX_MBPS
    }
}

/// The high watermark for vram_bytes of VRAM.
pub fn high_watermark(vram_bytes: u64) -> u64 {
    (vram_bytes / HIGH_WATERMARK_DIVISOR).max(HIGH_WATERMARK_MIN.min(vram_bytes / HIGH_WATERMARK_MAX_DIVISOR))
}

/// The low watermark, half the high one.
pub fn low_watermark(vram_bytes: u64) -> u64 {
    high_watermark(vram_bytes) / 2
}

impl Throttle {
    /// The bytes one submission may move (amdgpu_cs_get_threshold_for_moves). Credit
    /// grows with time up to 200 ms worth and is topped up when VRAM is mostly free.
    pub fn threshold(&mut self, now_ns: u64, total_bytes: u64, free_bytes: u64) -> u64 {
        let now_us = now_ns / NS_PER_US;
        let increment = now_us.saturating_sub(self.last_update_us) as i64;

        self.last_update_us = now_us;
        self.accum_us = (self.accum_us + increment).min(ACCUM_US_UPPER_BOUND);

        if free_bytes >= FREE_FAST_BYTES || free_bytes >= total_bytes / FREE_FAST_DIVISOR {
            self.accum_us = self.accum_us.max(bytes_to_us(free_bytes / FREE_FILL_DIVISOR));
        }

        us_to_bytes(self.accum_us)
    }

    /// Charges bytes a submission moved (amdgpu_cs_report_moved_bytes); the credit may
    /// go negative, which blocks optional moves until time pays it back.
    pub fn report_moved(&mut self, bytes: u64) {
        self.accum_us -= bytes_to_us(bytes);
        self.stats.validate_bytes += bytes;
    }

    /// True when a buffer that moved at moved_ns may not move again yet; 0 is "never".
    pub fn recently_moved(&self, moved_ns: u64, now_ns: u64) -> bool {
        moved_ns != 0 && now_ns.saturating_sub(moved_ns) < MOVE_INTERVAL_NS
    }

    /// Records pressure: an allocation that had to evict or fall back to system memory.
    pub fn note_pressure(&mut self, now_ns: u64) {
        if !self.under_pressure {
            self.stats.pressure_events += 1;
        }

        self.under_pressure = true;
        self.last_pressure_ns = now_ns;
    }

    /// Records an eviction, which is pressure too.
    pub fn note_eviction(&mut self, now_ns: u64) {
        self.note_pressure(now_ns);
        self.stats.evictions += 1;
    }

    /// Records a buffer moved back to VRAM by the restore work.
    pub fn note_restore(&mut self) {
        self.stats.restores += 1;
    }

    /// True when buffers may move back: no eviction for CALM_NS and free_bytes of
    /// ordinary VRAM at or above the high watermark. Clears pressure when both hold.
    pub fn calm(&mut self, now_ns: u64, free_bytes: u64, vram_bytes: u64) -> bool {
        let quiet = now_ns.saturating_sub(self.last_pressure_ns) >= CALM_NS;

        if quiet && free_bytes >= high_watermark(vram_bytes) {
            self.under_pressure = false;
        }

        !self.under_pressure
    }

    pub fn under_pressure(&self) -> bool {
        self.under_pressure
    }
}
