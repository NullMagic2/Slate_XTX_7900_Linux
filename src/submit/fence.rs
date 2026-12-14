//! Module: slate_xtx::submit::fence
//! Purpose: per-ring fence sequences: emit, process the writeback value, signal the
//! dma_fences waiting on it, and time out.
//! Created: 2026-12-09
//! Ported from: amdgpu_fence.c (driver_init_ring, emit, process, wait_polling,
//! count_emitted, force_completion), Linux 7.4-rc6.
//! Architecture: each Ring owns one FenceDriver; the interrupt path calls process. A
//! FenceRef names a ring and sequence and is what memory and syncobj code keep.

use super::{read_vram32, write_vram32, GpuMemory};
use crate::error::{Error, Result};
use crate::owners::objects::{Fence, ObjectBridge};

/// Fence slots per ring: num_hw_submission times two, at most 16 for MES.
pub const MAX_FENCE_SLOTS: usize = 16;

/// A fence a job, BO or syncobj keeps: a ring and a sequence on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceRef {
    ring: u32,
    seqno: u64,
}

impl FenceRef {
    pub const fn new(ring: u32, seqno: u64) -> FenceRef {
        FenceRef { ring, seqno }
    }

    /// Index of the ring in the device's ring table.
    pub fn ring(&self) -> u32 {
        self.ring
    }

    pub fn seqno(&self) -> u64 {
        self.seqno
    }
}

/// True when seq has been reached, with 32-bit wraparound as upstream compares.
pub fn seq_passed(last: u32, seq: u32) -> bool {
    last.wrapping_sub(seq) as i32 >= 0
}

/// A sequence some dma_fence waits on.
#[derive(Debug, Default)]
struct FenceSlot {
    seq: u32,
    fence: Option<Fence>,
}

/// struct amdgpu_fence_driver.
#[derive(Debug)]
pub struct FenceDriver {
    gpu_address: u64,
    vram_offset: u64,
    sync_seq: u32,
    last_seq: u32,
    /// The newest sequence seen by any read, interrupt or poll (IB pool reclaim uses it).
    observed_seq: u32,
    num_fences_mask: u32,
    /// KIQ fences are polled, never signalled through slots.
    polling: bool,
    slots: [FenceSlot; MAX_FENCE_SLOTS],
    initialized: bool,
}

impl FenceDriver {
    pub const EMPTY: FenceDriver = FenceDriver {
        gpu_address: 0,
        vram_offset: 0,
        sync_seq: 0,
        last_seq: 0,
        observed_seq: 0,
        num_fences_mask: 0,
        polling: false,
        slots: [const { FenceSlot { seq: 0, fence: None } }; MAX_FENCE_SLOTS],
        initialized: false,
    };

    /// amdgpu_fence_driver_init_ring and start_ring: the slot count follows hw_submission.
    pub fn init(&mut self, gpu_address: u64, vram_offset: u64, hw_submission: u32, polling: bool) -> Result<()> {
        let slots = if polling { 1 } else { (hw_submission * 2) as usize };

        if !slots.is_power_of_two() || slots > MAX_FENCE_SLOTS {
            return Err(Error::InvalidArgument);
        }

        self.gpu_address = gpu_address;
        self.vram_offset = vram_offset;
        self.num_fences_mask = slots as u32 - 1;
        self.polling = polling;
        self.sync_seq = 0;
        self.last_seq = 0;
        self.observed_seq = 0;
        self.initialized = true;

        Ok(())
    }

    /// VRAM offset of the fence writeback slot, for the debugfs fence report.
    pub fn vram_offset(&self) -> u64 {
        self.vram_offset
    }

    pub fn gpu_address(&self) -> u64 {
        self.gpu_address
    }

    /// The next sequence (++sync_seq).
    pub fn next_seq(&mut self) -> u32 {
        self.sync_seq = self.sync_seq.wrapping_add(1);
        self.sync_seq
    }

    /// Only valid before publishing a ring write pointer. No hardware
    /// command can signal a fence that was discarded during staging.
    pub(super) fn restore_unpublished(&mut self, seq: u32) {
        self.sync_seq = seq;
    }

    /// The last sequence emitted.
    pub fn sync_seq(&self) -> u32 {
        self.sync_seq
    }

    /// The last sequence processed as signalled.
    pub fn last_seq(&self) -> u32 {
        self.last_seq
    }

    /// True when a slot for seq is free, so a job may be emitted (amdgpu_fence_emit
    /// waits for the old fence in the slot; the scheduler keeps the slot count lower).
    pub fn slot_free(&self, seq: u32) -> bool {
        let slot = &self.slots[(seq & self.num_fences_mask) as usize];
        slot.fence.is_none()
    }

    /// Ties a dma_fence to seq so process signals it.
    pub fn attach(&mut self, seq: u32, fence: Fence) -> Result<()> {
        if self.polling {
            return Err(Error::InvalidArgument);
        }

        let slot = &mut self.slots[(seq & self.num_fences_mask) as usize];

        if slot.fence.is_some() {
            return Err(Error::Busy);
        }

        *slot = FenceSlot { seq, fence: Some(fence) };
        Ok(())
    }

    /// Reads the sequence the GPU last wrote.
    pub fn read_seq(&self, mem: &mut (impl GpuMemory + ?Sized)) -> Result<u32> {
        read_vram32(mem, self.vram_offset)
    }

    /// amdgpu_fence_process: signals every attached fence up to the written sequence.
    /// Returns true when the sequence moved.
    pub fn process<M: GpuMemory + ?Sized, B: ObjectBridge>(&mut self, mem: &mut M, bridge: &mut B) -> Result<bool> {
        let seq = self.read_seq(mem)?;

        if seq == self.last_seq || !seq_passed(self.sync_seq, seq) {
            return Ok(false);
        }

        self.last_seq = seq;
        self.observe(seq);
        self.signal_through(seq, bridge, None);
        Ok(true)
    }

    fn signal_through<B: ObjectBridge>(&mut self, seq: u32, bridge: &mut B, error: Option<Error>) {
        for slot in self.slots.iter_mut() {
            if slot.fence.is_some() && seq_passed(seq, slot.seq) {
                if let Some(fence) = slot.fence.take() {
                    match error {
                        Some(error) => fence.fail(bridge, error),
                        None => fence.signal(bridge),
                    }
                }
            }
        }
    }

    /// True when seq has been written by the GPU, reading the writeback value.
    pub fn signaled(&mut self, mem: &mut (impl GpuMemory + ?Sized), seq: u32) -> Result<bool> {
        // A poll can see completion before the IRQ processes the fence slots.
        // Reuse that observation without advancing the IRQ's signaling cursor.
        if seq_passed(self.observed_seq(), seq) {
            return Ok(true);
        }

        let current = self.read_seq(mem)?;
        if seq_passed(self.sync_seq, current) {
            self.observe(current);
        }
        // Ignore writebacks beyond the submitted range, just as process() does.
        Ok(seq_passed(self.observed_seq(), seq))
    }

    fn observe(&mut self, seq: u32) {
        if seq_passed(seq, self.observed_seq) {
            self.observed_seq = seq;
        }
    }

    /// The newest sequence seen so far, from interrupts or polls.
    pub fn observed_seq(&self) -> u32 {
        if seq_passed(self.last_seq, self.observed_seq) {
            self.last_seq
        } else {
            self.observed_seq
        }
    }

    /// amdgpu_fence_wait_polling: polls in steps of step_us until seq or the timeout.
    pub fn wait_polling(
        &mut self,
        mem: &mut (impl GpuMemory + crate::ip::Hardware + ?Sized),
        seq: u32,
        timeout_us: u32,
        step_us: u32,
    ) -> Result<()> {
        let mut waited = 0;

        loop {
            if self.signaled(mem, seq)? {
                return Ok(());
            }

            if waited >= timeout_us {
                return Err(Error::TimedOut);
            }

            // Spin briefly for fast completions, then sleep so a firmware stall
            // cannot hog a CPU core for the full multi-second timeout.
            let delay = if waited >= 200 && step_us < 100 { 100 } else { step_us };
            mem.delay_us(delay);
            waited = waited.saturating_add(delay);
        }
    }

    /// amdgpu_fence_count_emitted.
    pub fn count_emitted(&self) -> u32 {
        self.sync_seq.wrapping_sub(self.last_seq)
    }

    /// amdgpu_fence_driver_force_completion: writes the last emitted sequence and
    /// signals everything pending, with error for a reset or ENODEV for unplug.
    pub fn force_completion<B: ObjectBridge>(
        &mut self,
        mem: &mut (impl GpuMemory + ?Sized),
        bridge: &mut B,
        error: Option<Error>,
    ) -> Result<()> {
        write_vram32(mem, self.vram_offset, self.sync_seq)?;
        self.last_seq = self.sync_seq;
        self.observed_seq = self.sync_seq;
        self.signal_through(self.sync_seq, bridge, error);
        Ok(())
    }

    /// Writes the current sync_seq back into the fence VRAM slot and aligns last_seq
    /// and observed_seq after an ASIC reset that may have wiped VRAM (RC10).
    pub fn realign_writeback(&mut self, mem: &mut (impl GpuMemory + ?Sized)) -> Result<()> {
        write_vram32(mem, self.vram_offset, self.sync_seq)?;
        self.last_seq = self.sync_seq;
        self.observed_seq = self.sync_seq;
        Ok(())
    }

    /// amdgpu_fence_driver_set_error: every fence still pending gets error (a negative
    /// errno) and keeps waiting for its job.
    pub fn set_error<B: ObjectBridge>(&self, bridge: &mut B, error: i32) {
        for fence in self.slots.iter().filter_map(|slot| slot.fence.as_ref()) {
            fence.set_error(bridge, error);
        }
    }

    /// Fences still attached; zero after force_completion.
    pub fn pending(&self) -> usize {
        self.slots.iter().filter(|slot| slot.fence.is_some()).count()
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }
}
