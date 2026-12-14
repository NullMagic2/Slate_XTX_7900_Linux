//! Module: slate_xtx::submit::ib
//! Purpose: indirect buffers: the kernel IB pool, scheduling a job's IBs on a ring with
//! its VM flush, syncs and fences, and the IB tests run after init, resume and reset.
//! Created: 2026-12-09
//! Ported from: amdgpu_ib.c (ib_get, ib_schedule, ib_ring_tests), amdgpu_sa.c and the
//! VM flush part of amdgpu_vm.c, with gfx_v11_0 and sdma_v6_0 test_ib, Linux 7.4-rc6.
//! Architecture: the pool is one kernel VRAM range handed out in submission order and
//! reclaimed as each piece's fence passes, like the upstream suballocator.

use super::fence::seq_passed;
use super::ring::{IbRef, Ring, RingType, FENCE_FLAG_64BIT};
use super::state::{SubmitState, NUM_RINGS, RING_GFX0};
use super::{read_vram32, write_vram32, GpuMemory};
use crate::error::{Error, Result};
use crate::ip::gfx11_rings;
use crate::ip::pm4::{packet3, write_data_dst_sel, DST_SEL_MEMORY, WRITE_DATA, WR_CONFIRM};
use crate::ip::sdma6;
use crate::ip::Hardware;

/// Kernel IB pool size; IBs are 256-byte aligned as amdgpu_ib_get asks.
pub const IB_POOL_BYTES: u64 = 1 << 20;
const IB_ALIGN: u64 = 256;
const POOL_ENTRIES: usize = 128;

/// AMDGPU_JOB_MAX_IBS per submission, and the IB flags emit paths look at.
pub const MAX_IBS: usize = 16;
pub const IB_FLAG_PREAMBLE: u32 = 1 << 1;
pub const IB_FLAG_TC_WB_NOT_INVALIDATE: u32 = 1 << 3;
pub const IB_FLAG_EMIT_MEM_SYNC: u32 = 1 << 6;
/// AMDGPU_IB_FLAGS_SECURE: the IB runs in the trusted memory zone.
pub const IB_FLAG_SECURE: u32 = 1 << 5;

/// AMDGPU_IB_TEST_TIMEOUT, polled in 2 us steps.
pub const IB_TEST_TIMEOUT_US: u32 = 1_000_000;
const POLL_STEP_US: u32 = 2;

/// One piece of the pool and the fence that frees it; freed pieces never ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PoolEntry {
    offset: u64,
    size: u64,
    ring: u32,
    seq: u32,
    submitted: bool,
    freed: bool,
}

/// The kernel IB pool (adev->ib_pools[AMDGPU_IB_POOL_DIRECT]).
#[derive(Clone, Copy, Debug)]
pub struct IbPool {
    vram: u64,
    gpu: u64,
    head: u64,
    tail: u64,
    entries: [PoolEntry; POOL_ENTRIES],
    first: usize,
    count: usize,
}

/// An IB handed out by the pool: where the CPU writes it and where the GPU reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IbAlloc {
    pub vram: u64,
    pub gpu: u64,
    pub size_dw: u32,
    slot: usize,
}

impl IbPool {
    pub const EMPTY: IbPool = IbPool {
        vram: 0,
        gpu: 0,
        head: 0,
        tail: 0,
        entries: [PoolEntry { offset: 0, size: 0, ring: 0, seq: 0, submitted: false, freed: false }; POOL_ENTRIES],
        first: 0,
        count: 0,
    };

    /// amdgpu_ib_pool_init.
    pub fn init<M: GpuMemory + ?Sized>(mem: &mut M) -> Result<IbPool> {
        let vram = mem.reserve_vram(IB_POOL_BYTES, IB_ALIGN.max(4096))?;
        Ok(IbPool { vram, gpu: mem.vram_gpu_address(vram), ..IbPool::EMPTY })
    }

    pub fn is_initialized(&self) -> bool {
        self.gpu != 0
    }

    /// Frees the oldest pieces whose fences have passed.
    fn reclaim(&mut self, last_seq: &impl Fn(u32) -> u32) {
        while self.count > 0 {
            let entry = self.entries[self.first];
            if !entry.freed && (!entry.submitted || !seq_passed(last_seq(entry.ring), entry.seq)) {
                break;
            }

            self.head = (entry.offset + entry.size) % IB_POOL_BYTES;
            self.first = (self.first + 1) % POOL_ENTRIES;
            self.count -= 1;
        }

        if self.count == 0 {
            self.head = 0;
            self.tail = 0;
        }
    }

    /// amdgpu_ib_get from the direct pool: size_dw dwords, or Busy until fences pass.
    pub fn alloc(&mut self, size_dw: u32, last_seq: impl Fn(u32) -> u32) -> Result<IbAlloc> {
        self.reclaim(&last_seq);
        let size = (size_dw as u64 * 4).next_multiple_of(IB_ALIGN);

        if size == 0 {
            return Err(Error::InvalidArgument);
        }
        // After wrapping, tail == head with live entries means full. Treating
        // the high region as free would overwrite the oldest in-flight IB.
        if size > IB_POOL_BYTES || self.count == POOL_ENTRIES || (self.count != 0 && self.tail == self.head) {
            return Err(Error::Busy);
        }

        let mut offset = self.tail;
        let free_to_end =
            if self.count == 0 || self.tail >= self.head { IB_POOL_BYTES - self.tail } else { self.head - self.tail };

        if size > free_to_end {
            // Wrap to the start when the space before head is big enough.
            if self.count != 0 && (self.tail < self.head || size > self.head) {
                return Err(Error::Busy);
            }
            offset = 0;
        }

        let slot = (self.first + self.count) % POOL_ENTRIES;
        self.entries[slot] = PoolEntry { offset, size, ring: 0, seq: 0, submitted: false, freed: false };
        self.count += 1;
        self.tail = offset + size;

        Ok(self.allocation(slot))
    }

    fn allocation(&self, slot: usize) -> IbAlloc {
        let PoolEntry { offset, size, .. } = self.entries[slot];
        IbAlloc { vram: self.vram + offset, gpu: self.gpu + offset, size_dw: (size / 4) as u32, slot }
    }

    /// A queue reset advances writeback past discarded commands. Take back
    /// the scheduled job's allocation before replay so that the old fence
    /// cannot reclaim it. Search only live slots, and only during recovery.
    pub(super) fn hold_for_replay(&mut self, ring: u32, seq: u32) -> Option<IbAlloc> {
        for index in 0..self.count {
            let slot = (self.first + index) % POOL_ENTRIES;
            let entry = &mut self.entries[slot];
            if entry.submitted && !entry.freed && entry.ring == ring && entry.seq == seq {
                entry.submitted = false;
                return Some(self.allocation(slot));
            }
        }
        None
    }

    /// Ties a piece to the fence of the job that used it (amdgpu_ib_free with a fence).
    pub fn retire(&mut self, ib: &IbAlloc, ring: u32, seq: u32) {
        self.entries[ib.slot].ring = ring;
        self.entries[ib.slot].seq = seq;
        // Hardware sequences wrap through zero.
        self.entries[ib.slot].submitted = true;
    }

    /// amdgpu_ib_free without a fence: a piece whose job never ran (cancelled, or a
    /// submit that failed after copying it) is reclaimed in order like the others.
    pub fn release(&mut self, ib: &IbAlloc) {
        self.entries[ib.slot].freed = true;
    }

    /// Pieces still waiting on their fences.
    pub fn in_use(&self) -> usize {
        self.count
    }
}

/// Writes dwords into an IB.
pub fn write_ib<M: GpuMemory + ?Sized>(mem: &mut M, ib: &IbAlloc, words: &[u32]) -> Result<()> {
    write_ib_at(mem, ib, 0, words)
}

/// Writes dwords into an IB starting offset_dw dwords in.
pub fn write_ib_at<M: GpuMemory + ?Sized>(mem: &mut M, ib: &IbAlloc, offset_dw: u32, words: &[u32]) -> Result<()> {
    if offset_dw as usize + words.len() > ib.size_dw as usize {
        return Err(Error::InvalidArgument);
    }

    let base = ib.vram + offset_dw as u64 * 4;
    let mut bytes = [0u8; 256];
    for (chunk_index, chunk) in words.chunks(64).enumerate() {
        for (index, word) in chunk.iter().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        mem.write_vram(base + chunk_index as u64 * 256, &bytes[..chunk.len() * 4])?;
    }

    Ok(())
}

/// What a job brings to the ring (the parts of struct amdgpu_job ib_schedule reads).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JobDesc {
    pub ibs: [IbRef; MAX_IBS],
    pub num_ibs: usize,
    pub vmid: u32,
    /// Page directory to load when the VMID's mapping changed (vm_flush_needed).
    pub vm_flush: Option<u64>,
    /// The scheduler entity's fence context, to detect context switches.
    pub fence_context: u64,
    /// The job waited on another ring's fence and needs a pipeline sync.
    pub explicit_sync: bool,
    pub user_fence: Option<(u64, u64)>,
    pub preamble_status: u32,
}

impl JobDesc {
    /// A kernel job of one IB on VMID 0.
    pub fn direct(ib: IbRef) -> JobDesc {
        let mut job = JobDesc::default();
        job.ibs[0] = ib;
        job.num_ibs = 1;
        job
    }
}

/// Ring-local command boundaries and fence targets, independent of client
/// mappings. A zero target is valid when the hardware sequence wraps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispatchTrace {
    pub start_dw: u32,
    pub end_dw: u32,
    pub pipeline_wait: Option<u32>,
    pub flush_fence: Option<u32>,
    pub context_switch: bool,
    pub dependency: bool,
}

impl DispatchTrace {
    pub const EMPTY: Self = Self {
        start_dw: 0,
        end_dw: 0,
        pipeline_wait: None,
        flush_fence: None,
        context_switch: false,
        dependency: false,
    };
}

/// amdgpu_ib_schedule: VM flush, pipeline sync, HDP flush, context control, the IBs,
/// a user fence if asked and the job fence with an interrupt. Returns the fence seq.
pub fn schedule(hw: &mut (impl Hardware + GpuMemory), ring: &mut Ring, job: &JobDesc) -> Result<u32> {
    schedule_traced(hw, ring, job).map(|(seq, _)| seq)
}

pub(super) fn schedule_traced(
    hw: &mut (impl Hardware + GpuMemory),
    ring: &mut Ring,
    job: &JobDesc,
) -> Result<(u32, DispatchTrace)> {
    if job.num_ibs == 0 || job.num_ibs > MAX_IBS {
        return Err(Error::InvalidArgument);
    }

    let funcs = ring.funcs;
    if !funcs.secure_submission_supported && job.ibs[..job.num_ibs].iter().any(|ib| ib.flags & IB_FLAG_SECURE != 0) {
        return Err(Error::InvalidArgument);
    }
    ring.alloc(funcs.emit_frame_size + job.num_ibs as u32 * funcs.emit_ib_size)?;

    let previous_seq = ring.fence.sync_seq();
    let need_ctx_switch = ring.current_ctx != job.fence_context;
    // Bare-metal GFX11 shares single-banked SH/UCONFIG state without MCBP register
    // shadowing; drain prior work across context switches, dependencies and VM flushes.
    let need_pipe_sync = need_ctx_switch || job.explicit_sync || job.vm_flush.is_some();

    let mut trace = DispatchTrace {
        start_dw: ring.wptr as u32 & ring.buf_mask,
        context_switch: need_ctx_switch,
        dependency: job.explicit_sync,
        ..DispatchTrace::EMPTY
    };
    let first_flags = job.ibs[0].flags;
    if first_flags & IB_FLAG_EMIT_MEM_SYNC != 0 {
        if let Some(sync) = funcs.emit_mem_sync {
            sync(ring);
        }
    }

    if let Some(start) = funcs.insert_start {
        start(ring);
    }

    // Synchronize once before any VMID change, then fence the flush.
    if need_pipe_sync {
        if let Some(sync) = funcs.emit_pipeline_sync {
            trace.pipeline_wait = Some(ring.fence.sync_seq());
            sync(ring);
        }
    }
    if let (Some(pd), Some(flush)) = (job.vm_flush, funcs.emit_vm_flush) {
        flush(ring, job.vmid, pd);
        trace.flush_fence = Some(ring.emit_fence_polling());
    }
    if need_pipe_sync && (job.vm_flush.is_some() || matches!(funcs.ring_type, RingType::Gfx | RingType::Compute)) {
        // Always invalidate L1/GLV/GLK/GLI/GL2 after a pipeline wait, context switch,
        // cross-ring dependency or VM switch so caches never serve stale instruction,
        // descriptor, texture or glyph lines, even if IB0 synced pre-switch.
        if let Some(sync) = funcs.emit_mem_sync {
            sync(ring);
        }
    }

    if let Some(flush) = funcs.emit_hdp_flush {
        flush(ring);
    }

    let mut status = job.preamble_status;
    if need_ctx_switch {
        status |= gfx11_rings::HAVE_CTX_SWITCH;
    }

    // The frame starts in the first IB's TMZ state and toggles where an IB differs.
    let is_gfx = funcs.ring_type == RingType::Gfx;
    let mut secure = job.ibs[0].flags & IB_FLAG_SECURE != 0;
    if is_gfx {
        gfx11_rings::emit_cntxcntl(ring, status);
        gfx11_rings::emit_frame_cntl(ring, true, secure);
    }

    for ib in &job.ibs[..job.num_ibs] {
        let ib_secure = ib.flags & IB_FLAG_SECURE != 0;
        if is_gfx && ib_secure != secure {
            gfx11_rings::emit_frame_cntl(ring, false, secure);
            secure = ib_secure;
            gfx11_rings::emit_frame_cntl(ring, true, secure);
        }
        (funcs.emit_ib)(ring, ib, job.vmid);
    }

    if is_gfx {
        gfx11_rings::emit_frame_cntl(ring, false, secure);
    }

    // SDMA writes through GL2 write-back and OP_FENCE carries no GCR flush;
    // write back and invalidate GL2 before signaling so scanout and CPU see it.
    if funcs.ring_type == RingType::Sdma {
        if let Some(sync) = funcs.emit_mem_sync {
            sync(ring);
        }
    }

    let last_flags = job.ibs[job.num_ibs - 1].flags;
    let mut fence_flags = 0;
    if last_flags & IB_FLAG_TC_WB_NOT_INVALIDATE != 0 {
        fence_flags |= super::ring::FENCE_FLAG_TC_WB_ONLY;
    }

    if let Some((address, seq)) = job.user_fence {
        (funcs.emit_fence)(ring, address, seq, fence_flags | FENCE_FLAG_64BIT);
    }

    let seq = ring.emit_fence(fence_flags);
    if let Some(end) = funcs.insert_end {
        end(ring);
    }
    if let Err(error) = ring.stage(hw) {
        ring.undo();
        ring.fence.restore_unpublished(previous_seq);
        return Err(error);
    }
    // The CP can poll the pointer even before the doorbell. Never rewind
    // after publication has started.
    (funcs.set_wptr)(ring, hw)?;
    ring.current_ctx = job.fence_context;
    trace.end_dw = ring.wptr as u32 & ring.buf_mask;
    Ok((seq, trace))
}

/// The test IB of a ring: WRITE_DATA on the CP, a linear write padded to 8 on SDMA.
fn test_ib_words(ring_type: RingType, address: u64, value: u32, out: &mut [u32; 8]) -> usize {
    match ring_type {
        RingType::Sdma => {
            let length = sdma6::write_linear(out, address, value);
            sdma6::pad_ib(out, length)
        }
        _ => {
            out[0] = packet3(WRITE_DATA, 3);
            out[1] = write_data_dst_sel(DST_SEL_MEMORY) | WR_CONFIRM;
            out[2] = address as u32;
            out[3] = (address >> 32) as u32;
            out[4] = value;
            5
        }
    }
}

/// gfx_v11_0_ring_test_ib and sdma_v6_0_ring_test_ib: the IB writes a writeback slot.
pub fn test_ib(hw: &mut (impl Hardware + GpuMemory), s: &mut SubmitState, id: u32, timeout_us: u32) -> Result<()> {
    const BEFORE: u32 = 0xCAFE_DEAD;
    const AFTER: u32 = 0xDEAD_BEEF;

    let slot = s.wb.get()?;
    let address = s.wb.gpu_address(slot);
    let vram = s.wb.vram_offset(slot);
    let result = run_test_ib(hw, s, id, timeout_us, address, vram, (BEFORE, AFTER));

    s.wb.free(slot);
    result
}

#[allow(clippy::too_many_arguments)]
fn run_test_ib(
    hw: &mut (impl Hardware + GpuMemory),
    s: &mut SubmitState,
    id: u32,
    timeout_us: u32,
    address: u64,
    vram: u64,
    (before, after): (u32, u32),
) -> Result<()> {
    write_vram32(hw, vram, before)?;

    let ring_type = s.ring_mut(id).ok_or(Error::InvalidArgument)?.funcs.ring_type;
    let mut words = [0u32; 8];
    let length = test_ib_words(ring_type, address, after, &mut words);
    let ib = s.alloc_ib(length as u32)?;
    let job = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: length as u32, flags: 0 });
    let scheduled = write_ib(hw, &ib, &words[..length])
        .and_then(|()| s.ring_mut(id).ok_or(Error::InvalidArgument))
        .and_then(|ring| schedule(hw, ring, &job));
    let seq = match scheduled {
        Ok(seq) => seq,
        Err(error) => {
            s.ib_pool.release(&ib);
            return Err(error);
        }
    };
    s.ib_pool.retire(&ib, id, seq);
    let ring = s.ring_mut(id).ok_or(Error::InvalidArgument)?;

    ring.fence.wait_polling(hw, seq, timeout_us, POLL_STEP_US)?;

    if read_vram32(hw, vram)? == after {
        Ok(())
    } else {
        Err(Error::InvalidArgument)
    }
}

/// amdgpu_ib_ring_tests: every ready ring but the KIQ (MES owns it). VCN and JPEG run
/// their IB tests with their ring tests in first_use_test, the one window they are
/// ungated. A failing ring stops taking jobs; a failing gfx ring fails init.
pub fn ring_tests(hw: &mut (impl Hardware + GpuMemory), s: &mut SubmitState) -> Result<()> {
    let mut result = Ok(());

    for id in 0..NUM_RINGS {
        let testable = s.is_ready(id)
            && s.ring_mut(id).is_some_and(|ring| {
                !matches!(ring.funcs.ring_type, RingType::Kiq | RingType::Mes | RingType::VcnEnc | RingType::VcnJpeg)
            });

        if !testable {
            continue;
        }

        if let Err(error) = test_ib(hw, s, id, IB_TEST_TIMEOUT_US) {
            s.set_ready(id, false);

            if id == RING_GFX0 {
                return Err(error);
            }
            result = Err(error);
        }
    }

    result
}
