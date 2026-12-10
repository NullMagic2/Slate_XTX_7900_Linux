//! Module: slate_xtx::recovery::timeout
//! Purpose: parse the lockup_timeout module parameter into per-ring-class job deadlines.
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_device_get_job_timeout_settings, Linux 7.4-rc6.
//! Architecture: kernel/recovery.rs reads lockup_timeout from recovery_bridge.c and
//! feeds it here at probe; the resulting TimeoutConfig is stored on submit::sched.
//! Default is 2,000 ms on every ring class; negative values mean infinite (None).

use crate::error::{Error, Result};
use crate::submit::sched::{TimeoutConfig, DEFAULT_LOCKUP_TIMEOUT_MS};

/// Maximum number of comma-separated fields accepted: gfx, compute, sdma, video.
const MAX_TIMEOUT_FIELDS: usize = 4;

fn parse_signed(token: &str) -> Result<i64> {
    // Bytes, not str slices: str slicing brings in core's recursive panic path, which
    // the kernel stack check rejects on the probe path.
    let bytes = token.trim().as_bytes();

    let (negative, digits) = match bytes {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, bytes),
    };

    // kstrtol base 0: 0x for hex, a leading 0 for octal, decimal otherwise.
    let (radix, digits) = match digits {
        [b'0', b'x' | b'X', rest @ ..] => (16, rest),
        [b'0', rest @ ..] if !rest.is_empty() => (8, rest),
        _ => (10, digits),
    };
    if digits.is_empty() {
        return Err(Error::InvalidArgument);
    }

    let mut value = 0i64;
    for byte in digits {
        let digit = (*byte as char).to_digit(radix).ok_or(Error::InvalidArgument)? as i64;
        value = value.checked_mul(radix as i64).and_then(|v| v.checked_add(digit)).ok_or(Error::InvalidArgument)?;
    }

    Ok(if negative { -value } else { value })
}

fn to_timeout(value: i64) -> Option<u64> {
    if value < 0 {
        None
    } else if value == 0 {
        Some(DEFAULT_LOCKUP_TIMEOUT_MS)
    } else {
        Some(value as u64)
    }
}

/// Parses upstream lockup_timeout syntax into per-class timeouts (RC01).
/// Empty string keeps 2,000 ms everywhere. One value sets all four classes; two to four
/// comma-separated values set GFX, compute, SDMA and video in that order. Negative
/// means infinite (None), zero selects the 2,000 ms default. Numbers take kstrtol's
/// base-0 forms (0x hex, leading-0 octal).
pub fn parse_lockup_timeout(spec: &str) -> Result<TimeoutConfig> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(TimeoutConfig::DEFAULT);
    }

    let mut parsed = [0i64; MAX_TIMEOUT_FIELDS];
    let mut count = 0usize;

    // As upstream's strsep loop: an empty entry ends the list, entries past the fourth
    // are read (and must parse) but ignored.
    for part in trimmed.split(',') {
        if part.trim().is_empty() {
            break;
        }
        let value = parse_signed(part)?;
        if count < MAX_TIMEOUT_FIELDS {
            parsed[count] = value;
        }
        count += 1;
    }
    let count = count.min(MAX_TIMEOUT_FIELDS);

    if count == 1 {
        let single = to_timeout(parsed[0]);
        return Ok(TimeoutConfig { gfx_ms: single, compute_ms: single, sdma_ms: single, video_ms: single });
    }

    let mut config = TimeoutConfig::DEFAULT;
    config.gfx_ms = to_timeout(parsed[0]);
    if count >= 2 {
        config.compute_ms = to_timeout(parsed[1]);
    }
    if count >= 3 {
        config.sdma_ms = to_timeout(parsed[2]);
    }
    if count >= 4 {
        config.video_ms = to_timeout(parsed[3]);
    }

    Ok(config)
}
