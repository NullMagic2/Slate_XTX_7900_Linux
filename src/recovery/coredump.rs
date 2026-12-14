//! Module: slate_xtx::recovery::coredump
//! Purpose: bounded, zero-allocation devcoredump snapshot writer for GPU hangs (RC02).
//! Created: 2026-12-09
//! Ported from: amdgpu_dev_coredump.c amdgpu_devcoredump_read, Linux 7.4-rc6.
//! Architecture: recovery::ladder captures ring pointers, ring buffer dwords, key IP
//! registers and status summaries into a caller-supplied buffer backed by the RS01
//! coredump reserve before any reset begins, skipping duplicates while one is active.

use core::fmt::{self, Write};

use crate::ip::Hardware;
use crate::regs::{gc_11_0_0 as gc, mmhub_3_0_0 as mmhub, mp0_13_0_0 as mp0};
use crate::submit::state::SubmitState;
use crate::submit::{read_vram32, GpuMemory};

/// Reads the queue's indirect-buffer registers before MES resets the queue.
/// The caller holds the device lock and has disabled GFXOFF for recovery.
pub fn compute_ib_registers(
    hw: &mut impl Hardware,
    place: crate::submit::ring::RingPlace,
) -> crate::error::Result<[u32; 5]> {
    let previous = hw.read(gc::GRBM_GFX_CNTL)?;
    crate::ip::soc21::grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
    let snapshot = (|| {
        Ok([
            hw.read(gc::CP_HQD_IB_BASE_ADDR)?,
            hw.read(gc::CP_HQD_IB_BASE_ADDR_HI)?,
            hw.read(gc::CP_HQD_IB_RPTR)?,
            hw.read(gc::CP_HQD_IB_CONTROL)?,
            hw.read(gc::CP_HQD_VMID)?,
        ])
    })();
    hw.write(gc::GRBM_GFX_CNTL, previous)?;
    snapshot
}

/// GFX queue state sampled in the same order as gfx_v11_ip_dump.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GfxIbSnapshot {
    pub base: u64,
    pub raw_size: u32,
    pub pfp_headers: [u32; 8],
    pub me_headers: [u32; 8],
}

impl GfxIbSnapshot {
    /// True when the active PFP or ME packet header is a non-zero PM4 Type 0 or
    /// Type 1 word (bits [31:30] < 2). Valid GFX11 command streams contain only
    /// Packet 3 (0b11) and Packet 2 (0b10) headers; Type 1 words can wedge PFP
    /// until job_timeout without raising SRC_CP_BAD_OPCODE.
    pub const fn has_invalid_pm4_header(&self) -> bool {
        let pfp = self.pfp_headers[0];
        let me = self.me_headers[0];
        (pfp != 0 && (pfp >> 30) < 2) || (me != 0 && (me >> 30) < 2)
    }
}

/// Caller holds the device lock and a GFXOFF request across indexed reads.
fn with_gfx_queue<H: Hardware, T>(
    hw: &mut H,
    place: crate::submit::ring::RingPlace,
    read: impl FnOnce(&mut H) -> crate::error::Result<T>,
) -> crate::error::Result<T> {
    let previous = hw.read(gc::GRBM_GFX_CNTL)?;
    crate::ip::soc21::grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
    let result = read(hw);
    hw.write(gc::GRBM_GFX_CNTL, previous)?;
    result
}

fn ib_base(hw: &mut impl Hardware) -> crate::error::Result<u64> {
    let lo = hw.read(gc::CP_IB1_BASE_LO)?;
    let hi = hw.read(gc::CP_IB1_BASE_HI)?;
    Ok((u64::from(hi) << 32) | u64::from(lo))
}

/// Read only the active IB position, never consume the header histories.
/// Discard a sample if the CP switched buffers during the read.
pub fn gfx_ib_position(
    hw: &mut impl Hardware,
    place: crate::submit::ring::RingPlace,
) -> crate::error::Result<Option<(u64, u32)>> {
    with_gfx_queue(hw, place, |hw| {
        let base = ib_base(hw)?;
        let size = hw.read(gc::CP_IB1_BUFSZ)?;
        Ok((base == ib_base(hw)?).then_some((base, size)))
    })
}

pub fn gfx_ib_registers(
    hw: &mut impl Hardware,
    place: crate::submit::ring::RingPlace,
) -> crate::error::Result<GfxIbSnapshot> {
    with_gfx_queue(hw, place, |hw| {
        let mut snapshot =
            GfxIbSnapshot { base: ib_base(hw)?, raw_size: hw.read(gc::CP_IB1_BUFSZ)?, ..GfxIbSnapshot::default() };
        for word in &mut snapshot.pfp_headers {
            *word = hw.read(gc::CP_PFP_HEADER_DUMP)?;
        }
        for word in &mut snapshot.me_headers {
            *word = hw.read(gc::CP_ME_HEADER_DUMP)?;
        }
        Ok(snapshot)
    })
}

/// Hard size cap matching COREDUMP_BUDGET_PAGES (16 * 4 KiB = 64 KiB, RC02).
pub const COREDUMP_MAX_BYTES: usize = super::budget::COREDUMP_BUDGET_PAGES * 4096;

/// Ring buffer dwords sampled around rptr/wptr per snapshot.
const RING_DUMP_DWORDS: u32 = 128;

/// Tracks duplicate suppression and telemetry for devcoredump captures (RC02).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoredumpState {
    /// Graphics header snapshot already attempted for this incident.
    pub gfx_headers_attempted: bool,
    /// Hardware fence sequence `gfx_headers` was captured for (prevents stale reuse).
    pub gfx_headers_seq: Option<u32>,
    pub gfx_headers: Option<GfxIbSnapshot>,
    /// True while a coredump has been captured and not yet freed/cleared.
    pub active: bool,
    pub captured: u64,
    pub skipped_duplicates: u64,
    pub last_bytes: usize,
    pub last_timestamp_ms: u64,
}

impl CoredumpState {
    pub const EMPTY: CoredumpState = CoredumpState {
        gfx_headers_attempted: false,
        gfx_headers_seq: None,
        gfx_headers: None,
        active: false,
        captured: 0,
        skipped_duplicates: 0,
        last_bytes: 0,
        last_timestamp_ms: 0,
    };

    /// Marks the active coredump freed (called when devcoredump's free callback runs).
    pub fn mark_freed(&mut self) {
        self.active = false;
    }
}

/// Fixed-capacity UTF-8 writer that never allocates and truncates cleanly at capacity.
struct BoundedWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> BoundedWriter<'a> {
    fn new(buf: &'a mut [u8]) -> BoundedWriter<'a> {
        let cap = buf.len().min(COREDUMP_MAX_BYTES);
        BoundedWriter { buf: &mut buf[..cap], len: 0 }
    }

    fn written(&self) -> usize {
        self.len
    }
}

impl Write for BoundedWriter<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let room = self.buf.len().saturating_sub(self.len);
        let take = text.len().min(room);
        self.buf[self.len..self.len + take].copy_from_slice(&text.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

/// Summary of the hang event written at the top of the coredump.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoredumpHeader<'a> {
    pub trigger: &'a str,
    pub timestamp_ms: u64,
    pub ring_id: Option<u32>,
    pub guilty_pid: u64,
    pub gpu_reset_count: u32,
    pub vram_lost_count: u32,
}

/// Captures ring, register and IP state into out before any reset runs (RC02).
/// Returns Ok(None) when a coredump is already active (duplicate skipped), or
/// Ok(Some(bytes_written)) when a fresh snapshot was written into out.
pub fn capture_snapshot<H: Hardware + GpuMemory + ?Sized>(
    hw: &mut H,
    s: &SubmitState,
    state: &mut CoredumpState,
    header: &CoredumpHeader<'_>,
    ip_summary: impl fmt::Display,
    out: &mut [u8],
) -> Option<usize> {
    if state.active {
        state.skipped_duplicates += 1;
        return None;
    }

    let mut writer = BoundedWriter::new(out);
    let _ = writeln!(writer, "**** SLATE XTX 7900 Device Coredump ****");
    let _ = writeln!(writer, "trigger: {}", header.trigger);
    let _ = writeln!(writer, "timestamp_ms: {}", header.timestamp_ms);
    let _ = writeln!(writer, "guilty_pid: {}", header.guilty_pid);
    let _ = writeln!(writer, "counters: gpu_reset={} vram_lost={}", header.gpu_reset_count, header.vram_lost_count);

    if let Some(ring_id) = header.ring_id {
        write_ring_section(&mut writer, hw, s, ring_id);
    }

    if header.ring_id == Some(crate::submit::state::RING_GFX0) {
        if let Some(gfx) = state.gfx_headers {
            let _ = writeln!(writer, "\n[gfx]\nib1_base={:#x} raw_size={:#x}", gfx.base, gfx.raw_size);
            let _ = writeln!(writer, "pfp_headers={:x?}", gfx.pfp_headers);
            let _ = writeln!(writer, "me_headers={:x?}", gfx.me_headers);
        }
    }
    write_registers_section(&mut writer, hw);

    let _ = writeln!(writer, "\n[ip_state]\n{}", ip_summary);

    let bytes = writer.written();
    state.active = true;
    state.captured += 1;
    state.last_bytes = bytes;
    state.last_timestamp_ms = header.timestamp_ms;
    Some(bytes)
}

fn write_ring_section<H: Hardware + GpuMemory + ?Sized>(
    out: &mut BoundedWriter<'_>,
    hw: &mut H,
    s: &SubmitState,
    ring_id: u32,
) {
    let ring = match s.ring(ring_id) {
        Some(ring) => ring,
        None => {
            let _ = writeln!(out, "\n[ring]\nid: {} (unmapped)", ring_id);
            return;
        }
    };

    let rptr = read_vram32(hw, ring.rptr_vram).unwrap_or(0);
    let wptr = ring.wptr;
    let _ = writeln!(out, "\n[ring]");
    let _ = writeln!(out, "id: {} name: {} type: {:?}", ring_id, ring.name, ring.funcs.ring_type);
    let _ =
        writeln!(out, "wptr: {:#x} rptr: {:#x} size: {} ready: {}", wptr, rptr, ring.ring_size, s.is_ready(ring_id));
    let _ = writeln!(
        out,
        "fence: sync_seq={} last_seq={} observed_seq={} pending={}",
        ring.fence.sync_seq(),
        ring.fence.last_seq(),
        ring.fence.observed_seq(),
        ring.fence.pending()
    );

    if ring.ring_size == 0 || ring.buf_mask == 0 {
        return;
    }

    let _ = writeln!(out, "dwords:");
    // The GFX read pointer is a periodic writeback and can still point
    // into the previous frame's padding. Anchor on the submitted tail to
    // capture both outstanding frames without growing the snapshot.
    let (anchor, lookback) = if ring_id == crate::submit::state::RING_GFX0 {
        (wptr as u32, (ring.funcs.align_mask + 1) * crate::submit::sched::HW_SUBMISSION as u32)
    } else {
        (rptr, RING_DUMP_DWORDS / 2)
    };
    let count = (lookback + RING_DUMP_DWORDS / 2).min(ring.buf_mask + 1);
    let start = anchor.wrapping_sub(lookback) & ring.buf_mask;
    for step in 0..count {
        let index = (start + step) & ring.buf_mask;
        let word = read_vram32(hw, ring.vram_offset + index as u64 * 4).unwrap_or(0);
        if step % 4 == 0 {
            let _ = write!(out, "  {:04x}:", index);
        }
        let _ = write!(out, " {:08x}", word);
        if step % 4 == 3 || step + 1 == count {
            let _ = writeln!(out);
        }
    }
}

fn write_registers_section<H: Hardware + ?Sized>(out: &mut BoundedWriter<'_>, hw: &mut H) {
    let regs = [
        ("GRBM_STATUS", gc::GRBM_STATUS),
        ("CP_STAT", gc::CP_STAT),
        ("SDMA0_STATUS_REG", gc::SDMA0_STATUS_REG),
        ("SDMA1_STATUS_REG", gc::SDMA1_STATUS_REG),
        ("GCVM_L2_PROTECTION_FAULT_STATUS", gc::GCVM_L2_PROTECTION_FAULT_STATUS),
        ("MMVM_L2_PROTECTION_FAULT_STATUS", mmhub::MMVM_L2_PROTECTION_FAULT_STATUS),
        ("MP0_SMN_C2PMSG_81", mp0::MP0_SMN_C2PMSG_81),
    ];

    let _ = writeln!(out, "\n[registers]");
    for (name, reg) in regs {
        // Match the GFXHUB interrupt handler's fast-GRBM dummy read.
        if reg == gc::GCVM_L2_PROTECTION_FAULT_STATUS {
            let _ = hw.read(reg);
        }
        match hw.read(reg) {
            Ok(value) => {
                let _ = writeln!(out, "{}: {:#010x}", name, value);
            }
            Err(error) => {
                let _ = writeln!(out, "{}: <err {:?}>", name, error);
            }
        }
    }
}

/// Inspect only PM4 packet boundaries, never payloads or nested pointers.
/// Limit CPU reads even for a corrupt or very large indirect buffer.
#[derive(Debug, PartialEq, Eq)]
pub enum PacketWalk {
    Complete(u32),
    Limit(u32),
    UnexpectedType { dw: u32, kind: u32 },
    Truncated { dw: u32, opcode: u32, words: u32 },
}

pub fn inspect_pm4(
    length_dw: u32,
    mut read: impl FnMut(u32) -> crate::error::Result<u32>,
) -> crate::error::Result<PacketWalk> {
    let mut offset = 0;
    for count in 0..256 {
        if offset == length_dw {
            return Ok(PacketWalk::Complete(count));
        }
        let header = read(offset)?;
        let words = match header >> 30 {
            2 => 1,
            3 if header == crate::ip::pm4::RING_NOP => 1,
            3 => 2 + ((header >> 16) & 0x3fff),
            kind => return Ok(PacketWalk::UnexpectedType { dw: offset, kind }),
        };
        if words > length_dw - offset {
            return Ok(PacketWalk::Truncated { dw: offset, opcode: (header >> 8) & 255, words });
        }
        offset += words;
    }
    Ok(if offset == length_dw { PacketWalk::Complete(256) } else { PacketWalk::Limit(offset) })
}

/// Decode only a complete four-word INDIRECT_BUFFER at the start of a GFX IB.
/// The caller must resolve the address in the submitting file's VM.
pub fn leading_indirect_buffer(words: [u32; 4]) -> Option<(u64, u32)> {
    use crate::ip::pm4::{packet3, INDIRECT_BUFFER};
    let [header, lo, hi, control] = words;
    let len = control & 0x000f_ffff;
    if header & !0xff != packet3(INDIRECT_BUFFER, 2) || lo & 3 != 0 || len == 0 {
        return None;
    }
    let va = (u64::from(hi & 0xffff) << 32) | u64::from(lo);
    (va + u64::from(len) * 4 <= 1 << 48).then_some((va, len))
}
