//! Module: slate_xtx::submit::copy
//! Purpose: kernel copy-engine jobs: SDMA copies and fills between MC addresses for the
//! memory manager's moves and clears.
//! Created: 2026-12-09
//! Ported from: amdgpu_ttm.c amdgpu_copy_buffer and amdgpu_ttm_fill_mem with
//! sdma_v6_0_emit_copy_buffer and emit_fill_buffer, Linux 7.4-rc6.
//! Architecture: each request becomes IBs from the direct pool run as jobs of the SDMA0
//! kernel entity on VMID 0, so they complete in order; the last job's fence is returned.

use super::fence::FenceRef;
use super::ib::{JobDesc, IB_FLAG_EMIT_MEM_SYNC};
use super::ring::IbRef;
use super::sched::Scheduler;
use super::state::{SubmitState, RING_SDMA0};
use super::GpuMemory;
use crate::error::{Error, Result};
use crate::ip::sdma6::{self, COPY_MAX_BYTES, COPY_NUM_DW, FILL_MAX_BYTES, FILL_NUM_DW};
use crate::ip::Hardware;
use crate::owners::objects::ObjectBridge;

/// Packets per IB, so one IB stays small in the direct pool (about 4 KiB of dwords).
const PACKETS_PER_IB: u64 = 128;
/// SDMA IBs end on an 8-dword boundary (sdma_v6_0_ring_pad_ib).
const SDMA_IB_ALIGN_DW: usize = 8;
/// Dwords staged before each write to VRAM.
// Two stack buffers share this bound. Four 1 GiB copy packets fit per batch.
const STAGE_DW: usize = 32;

/// What a copy-engine job does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineOp {
    Copy { source: u64, destination: u64 },
    Fill { destination: u64, value: u32 },
}

/// True when the SDMA0 ring passed its tests and acceleration is up.
pub fn engine_ready(s: &SubmitState) -> bool {
    s.accel_working && s.is_ready(RING_SDMA0)
}

/// Submits a copy or fill of bytes; returns the fence of its last job.
pub fn submit_engine<B: ObjectBridge>(
    sched: &mut Scheduler,
    s: &mut SubmitState,
    hw: &mut (impl Hardware + GpuMemory),
    bridge: &mut B,
    op: EngineOp,
    bytes: u64,
) -> Result<FenceRef> {
    submit_on(sched, s, hw, bridge, op, bytes, false)
}

/// submit_engine on the scheduler's low-priority background entity, for the reserve's
/// restore copies (M06 RS08): they wait behind every other SDMA0 job.
pub fn submit_engine_background<B: ObjectBridge>(
    sched: &mut Scheduler,
    s: &mut SubmitState,
    hw: &mut (impl Hardware + GpuMemory),
    bridge: &mut B,
    op: EngineOp,
    bytes: u64,
) -> Result<FenceRef> {
    submit_on(sched, s, hw, bridge, op, bytes, true)
}

// Inlined into both entry points, so neither adds a frame to the CS and fault paths.
#[inline(always)]
fn submit_on<B: ObjectBridge>(
    sched: &mut Scheduler,
    s: &mut SubmitState,
    hw: &mut (impl Hardware + GpuMemory),
    bridge: &mut B,
    op: EngineOp,
    bytes: u64,
    background: bool,
) -> Result<FenceRef> {
    if !engine_ready(s) {
        return Err(Error::NoDevice);
    }
    if bytes == 0 {
        return Err(Error::InvalidArgument);
    }

    let (max, packet_dw) = match op {
        EngineOp::Copy { .. } => (COPY_MAX_BYTES as u64, COPY_NUM_DW),
        EngineOp::Fill { .. } => (FILL_MAX_BYTES as u64, FILL_NUM_DW),
    };
    let per_ib = max * PACKETS_PER_IB;
    let mut done = 0u64;
    let mut last = None;

    while done < bytes {
        let chunk = (bytes - done).min(per_ib);
        let packets = chunk.div_ceil(max) as usize;
        let length = (packets * packet_dw).next_multiple_of(SDMA_IB_ALIGN_DW);
        let ib = s.alloc_ib(length as u32)?;

        let mut stage = [0u32; STAGE_DW];
        let mut staged = 0;
        let mut written = 0u64;
        let mut offset = 0u64;
        for _ in 0..packets {
            let size = (chunk - offset).min(max) as u32;
            let at = done + offset;
            staged += match op {
                EngineOp::Copy { source, destination } => {
                    sdma6::emit_copy_buffer(&mut stage[staged..], source + at, destination + at, size, false)
                }
                EngineOp::Fill { destination, value } => {
                    sdma6::emit_fill_buffer(&mut stage[staged..], value, destination + at, size)
                }
            };
            offset += size as u64;
            if staged + packet_dw > STAGE_DW {
                written = match flush(hw, ib.vram, written, &stage[..staged]) {
                    Ok(at) => at,
                    Err(error) => {
                        s.ib_pool.release(&ib);
                        return Err(error);
                    }
                };
                staged = 0;
            }
        }
        // NOPs up to the 8-dword boundary of the whole IB, built where pad_ib expects them.
        let used = (written / 4) as usize + staged;
        let mut pad = [0u32; SDMA_IB_ALIGN_DW * 2];
        let start = used % SDMA_IB_ALIGN_DW;
        let end = sdma6::pad_ib(&mut pad, start);
        let flushed = flush(hw, ib.vram, written, &stage[..staged]).and_then(|at| flush(hw, ib.vram, at, &pad[start..end]));

        let desc = JobDesc::direct(IbRef {
            gpu_address: ib.gpu,
            length_dw: length as u32,
            flags: IB_FLAG_EMIT_MEM_SYNC,
        });
        let pushed = flushed.and_then(|_| {
            if background {
                sched.push_background(bridge, &desc, ib)
            } else {
                sched.push_kernel(bridge, RING_SDMA0, &desc, ib)
            }
        });
        // A piece no job took must go back, or the pool's in-order reclaim stops at it.
        last = Some(match pushed {
            Ok(fence) => fence,
            Err(error) => {
                s.ib_pool.release(&ib);
                return Err(error);
            }
        });
        done += chunk;
        sched.run(hw, s, bridge)?;
    }

    last.ok_or(Error::InvalidArgument)
}

/// Writes staged dwords at byte offset written of an IB; returns the new offset.
fn flush(hw: &mut (impl Hardware + GpuMemory), vram: u64, written: u64, words: &[u32]) -> Result<u64> {
    let mut bytes = [0u8; STAGE_DW * 4];
    for (index, word) in words.iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    hw.write_vram(vram + written, &bytes[..words.len() * 4])?;
    Ok(written + words.len() as u64 * 4)
}
