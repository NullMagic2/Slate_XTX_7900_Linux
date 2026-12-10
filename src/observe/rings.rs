//! Module: slate_xtx::observe::rings
//! Purpose: debugfs amdgpu_fence_info and the amdgpu_ring_NAME dumps umr reads, in
//! upstream's layout: 12 bytes of rptr, wptr and driver wptr, then the ring dwords.
//! Created: 2026-12-09
//! Ported from: amdgpu_fence.c amdgpu_debugfs_fence_info_show and amdgpu_ring.c
//! amdgpu_debugfs_ring_read, amdgpu_debugfs_mqd_read, amdgpu_debugfs_ring_error and
//! amdgpu_debugfs_ring_init, Linux 7.4-rc6.
//! Architecture: walks submit::state RING_TABLE, so every ring, MES and KIQ included, has
//! a file. kernel/observe.rs calls these under the device lock; a lost device or a gated
//! video ring is reported from driver state without touching its registers.

use core::fmt::{self, Write};

use crate::error::{Error, Result};
use crate::ip::mqd_v11;
use crate::owners::objects::ObjectBridge;
use crate::submit::ring::{Ring, RingType};
use crate::submit::state::{SubmitState, NUM_RINGS, RING_TABLE};
use crate::submit::{read_vram32, GpuMemory, RingHardware};

/// The rptr, wptr and driver wptr words before the ring contents.
pub const RING_HEADER_BYTES: u64 = 12;
const HEADER_WORDS: usize = 3;
const DWORD_BYTES: u64 = 4;
/// The GFX fence slot's preempted, reset and both words (fence_drv.cpu_addr + 2, 4, 6).
const FENCE_PREEMPTED_DWORD: u64 = 2;
const FENCE_RESET_DWORD: u64 = 4;
const FENCE_BOTH_DWORD: u64 = 6;

/// One ring as its debugfs file sees it: the name and the file size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingFile {
    pub id: u32,
    pub name: &'static str,
    pub size: u64,
}

/// The rings that get an amdgpu_ring_NAME file: every initialized ring in RING_TABLE.
pub fn ring_file(s: &SubmitState, id: u32) -> Option<RingFile> {
    let ring = s.ring(id)?;
    if ring.ring_size == 0 || ring.name.is_empty() {
        return None;
    }
    Some(RingFile { id, name: ring.name, size: ring.ring_size as u64 + RING_HEADER_BYTES })
}

/// Whether a ring's registers and writeback may be read now: not on a lost device, and
/// not on a power-gated video instance, whose register reads are not answered.
pub fn ring_is_live(s: &SubmitState, id: u32, device_lost: bool) -> bool {
    !device_lost && !s.is_power_gated(id)
}

fn header(ring: &Ring, hw: &mut dyn RingHardware, live: bool) -> [u32; HEADER_WORDS] {
    let mask = ring.buf_mask as u64;
    let driver = ring.wptr & mask;
    if !live {
        // An idle (gated) or dead ring: the engine has consumed everything the driver wrote.
        return [driver as u32, driver as u32, driver as u32];
    }

    let rptr = (ring.funcs.get_rptr)(ring, hw).unwrap_or(ring.wptr) & mask;
    let wptr = (ring.funcs.get_wptr)(ring, hw).unwrap_or(ring.wptr) & mask;
    [rptr as u32, wptr as u32, driver as u32]
}

/// amdgpu_debugfs_ring_read for one chunk: position and length must be dword aligned;
/// returns the bytes written to out, zero at the end of the file.
pub fn read_ring(
    hw: &mut dyn RingHardware,
    s: &SubmitState,
    id: u32,
    live: bool,
    position: u64,
    out: &mut [u8],
) -> Result<usize> {
    if !position.is_multiple_of(DWORD_BYTES) || !(out.len() as u64).is_multiple_of(DWORD_BYTES) {
        return Err(Error::InvalidArgument);
    }
    let ring = s.ring(id).filter(|ring| ring.ring_size != 0).ok_or(Error::InvalidArgument)?;
    let end = ring.ring_size as u64 + RING_HEADER_BYTES;
    let mut position = position;
    let mut written = 0usize;

    if position < RING_HEADER_BYTES && !out.is_empty() {
        let words = header(ring, hw, live);
        for word in &words[(position / DWORD_BYTES) as usize..] {
            if written == out.len() {
                break;
            }
            out[written..written + DWORD_BYTES as usize].copy_from_slice(&word.to_le_bytes());
            written += DWORD_BYTES as usize;
            position += DWORD_BYTES;
        }
    }

    let length = ((out.len() - written) as u64).min(end.saturating_sub(position)) as usize;
    if length != 0 {
        hw.read_vram(ring.vram_offset + (position - RING_HEADER_BYTES), &mut out[written..written + length])?;
        written += length;
    }

    Ok(written)
}

fn read_or<M: GpuMemory + ?Sized>(mem: &mut M, live: bool, offset: u64, fallback: u32) -> u32 {
    if live {
        read_vram32(mem, offset).unwrap_or(fallback)
    } else {
        fallback
    }
}

/// amdgpu_debugfs_fence_info_show. The signalled value is what the GPU last wrote; on a
/// lost device it is the driver's last processed sequence. Slate emits no trailing fences.
pub fn write_fence_info<W: Write + ?Sized, M: GpuMemory + ?Sized>(
    out: &mut W,
    s: &SubmitState,
    mem: &mut M,
    device_lost: bool,
) -> fmt::Result {
    for entry in RING_TABLE.iter().filter(|entry| entry.id < NUM_RINGS) {
        let Some(ring) = s.ring(entry.id).filter(|ring| ring.fence.is_initialized()) else {
            continue;
        };
        let live = !device_lost;
        let fence = ring.fence.vram_offset();
        let word = |dword: u64| fence + dword * DWORD_BYTES;

        writeln!(out, "--- ring {} ({}) ---", entry.id, ring.name)?;
        writeln!(out, "Last signaled fence          0x{:08x}", read_or(mem, live, fence, ring.fence.last_seq()))?;
        writeln!(out, "Last emitted                 0x{:08x}", ring.fence.sync_seq())?;

        if matches!(entry.ring_type, RingType::Gfx | RingType::Sdma) {
            let trail = s.wb.vram_offset(ring.slots.trail_fence);
            writeln!(out, "Last signaled trailing fence 0x{:08x}", read_or(mem, live, trail, 0))?;
            writeln!(out, "Last emitted                 0x{:08x}", 0)?;
        }

        if entry.ring_type != RingType::Gfx {
            continue;
        }
        writeln!(out, "Last preempted               0x{:08x}", read_or(mem, live, word(FENCE_PREEMPTED_DWORD), 0))?;
        writeln!(out, "Last reset                   0x{:08x}", read_or(mem, live, word(FENCE_RESET_DWORD), 0))?;
        writeln!(out, "Last both                    0x{:08x}", read_or(mem, live, word(FENCE_BOTH_DWORD), 0))?;
    }
    Ok(())
}

/// sizeof(struct v11_gfx_mqd) and sizeof(struct v11_compute_mqd), the latter also used by
/// KIQ and MES (adev->mqds[type].mqd_size).
const GFX_MQD_BYTES: u64 = (mqd_v11::gfx::SIZE_DW * DWORD_BYTES as usize) as u64;
const COMPUTE_MQD_BYTES: u64 = (mqd_v11::compute::SIZE_DW * DWORD_BYTES as usize) as u64;

/// The rings with an amdgpu_mqd_NAME file: those whose MQD lives in kernel VRAM.
pub fn mqd_file(s: &SubmitState, id: u32) -> Option<RingFile> {
    let ring = s.ring(id).filter(|ring| ring.mqd_vram != 0 && !ring.name.is_empty())?;
    let size = match ring.funcs.ring_type {
        RingType::Gfx => GFX_MQD_BYTES,
        RingType::Compute | RingType::Kiq | RingType::Mes => COMPUTE_MQD_BYTES,
        _ => return None,
    };
    Some(RingFile { id, name: ring.name, size })
}

/// amdgpu_debugfs_mqd_read: the MQD bytes from position, none past its end.
pub fn read_mqd<M: GpuMemory + ?Sized>(
    mem: &mut M,
    s: &SubmitState,
    id: u32,
    position: u64,
    out: &mut [u8],
) -> Result<usize> {
    let file = mqd_file(s, id).ok_or(Error::InvalidArgument)?;
    let ring = s.ring(id).ok_or(Error::InvalidArgument)?;
    let length = (out.len() as u64).min(file.size.saturating_sub(position)) as usize;
    if length != 0 {
        mem.read_vram(ring.mqd_vram + position, &mut out[..length])?;
    }
    Ok(length)
}

/// amdgpu_debugfs_ring_error (amdgpu_fence_driver_set_error): every pending fence of the
/// ring gets error. Only negative errnos are taken, which dma_fence_set_error requires.
pub fn set_ring_error<B: ObjectBridge>(s: &SubmitState, id: u32, error: i64, bridge: &mut B) -> Result<()> {
    const MAX_ERRNO: i64 = 4095;
    let ring = s.ring(id).filter(|ring| ring.fence.is_initialized()).ok_or(Error::InvalidArgument)?;
    if !(-MAX_ERRNO..0).contains(&error) {
        return Err(Error::InvalidArgument);
    }
    ring.fence.set_error(bridge, error as i32);
    Ok(())
}
