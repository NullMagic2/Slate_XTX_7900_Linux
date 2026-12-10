//! Module: slate_xtx::memory::fences
//! Purpose: bounded fence sets for buffers and VMs, and the fence operations they need.
//! Created: 2026-12-09
//! Ported from: the dma_resv usage rules amdgpu relies on (DMA_RESV_USAGE_WRITE, READ,
//! BOOKKEEP) in amdgpu_cs.c and amdgpu_vm.c, Linux 7.4-rc6.
//! Architecture: submit (M04) implements FenceOps for its FenceRef and attaches job
//! fences through MemoryManager; GEM_WAIT_IDLE, moves and page-table unmaps wait here.
//! Fences on one ring signal in order, so a set keeps only the newest per ring and the
//! storage stays fixed.

use crate::error::{Error, Result};
use crate::submit::fence::FenceRef;

/// Fence slots per buffer or VM; one per ring that touched it recently.
pub const FENCE_SLOTS: usize = 4;

/// How long adding a fence waits for a slot when every slot holds another ring's
/// pending fence; a hung ring then fails the caller instead of blocking it forever.
pub const SLOT_WAIT_MS: u64 = 10_000;

/// What a job does with a buffer (dma_resv usage).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Usage {
    #[default]
    Read,
    Write,
}

/// The fence calls memory needs from the submission code.
pub trait FenceOps {
    fn is_signaled(&mut self, fence: &FenceRef) -> bool;
    /// Waits until the fence signals; TimedOut after timeout_ms (u64::MAX waits forever).
    fn wait(&mut self, fence: &FenceRef, timeout_ms: u64) -> Result<()>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Slot {
    fence: FenceRef,
    write: bool,
}

/// The newest fence per ring, each marked when any job on that ring wrote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FenceSet {
    slots: [Option<Slot>; FENCE_SLOTS],
}

impl FenceSet {
    pub const EMPTY: FenceSet = FenceSet { slots: [const { None }; FENCE_SLOTS] };

    /// Adds a fence. A newer fence on the same ring replaces the older one and keeps its
    /// write mark, which only makes later waits stricter. When every slot holds another
    /// ring's pending fence, the first is waited for (at most SLOT_WAIT_MS) and replaced.
    pub fn add<F: FenceOps>(&mut self, ops: &mut F, fence: &FenceRef, usage: Usage) -> Result<()> {
        let write = usage == Usage::Write;

        for slot in self.slots.iter_mut().flatten() {
            if slot.fence.ring() == fence.ring() {
                if fence.seqno() >= slot.fence.seqno() {
                    slot.fence = *fence;
                }

                slot.write |= write;
                return Ok(());
            }
        }

        self.prune(ops);

        let index = match self.slots.iter().position(|slot| slot.is_none()) {
            Some(index) => index,
            None => {
                let oldest = self.slots[0].as_ref().ok_or(Error::Busy)?;
                ops.wait(&oldest.fence, SLOT_WAIT_MS)?;
                0
            }
        };

        // A waited-for writer leaves no trace: its work is complete.
        self.slots[index] = Some(Slot { fence: *fence, write });

        Ok(())
    }

    /// Adds a fence to a set known to have a free slot, such as a new buffer's, without
    /// asking whether older fences signalled; Busy when every slot is taken.
    pub fn add_fresh(&mut self, fence: &FenceRef, usage: Usage) -> Result<()> {
        let free = self.slots.iter_mut().find(|slot| slot.is_none()).ok_or(Error::Busy)?;
        *free = Some(Slot { fence: *fence, write: usage == Usage::Write });

        Ok(())
    }

    /// Drops every signalled fence.
    pub fn prune<F: FenceOps>(&mut self, ops: &mut F) {
        for slot in self.slots.iter_mut() {
            let done = slot.as_ref().is_some_and(|held| ops.is_signaled(&held.fence));

            if done {
                *slot = None;
            }
        }
    }

    /// True when no fence of the usage is pending: Read checks every fence (as
    /// GEM_WAIT_IDLE does), Write only those of writers.
    pub fn is_idle<F: FenceOps>(&mut self, ops: &mut F, usage: Usage) -> bool {
        self.prune(ops);

        self.slots.iter().flatten().all(|slot| usage == Usage::Write && !slot.write)
    }

    /// Waits for the fences of the usage, oldest slot first; stops at the first timeout.
    pub fn wait<F: FenceOps>(&mut self, ops: &mut F, usage: Usage, timeout_ms: u64) -> Result<()> {
        for slot in self.slots.iter_mut() {
            let wanted = slot.as_ref().is_some_and(|held| usage == Usage::Read || held.write);

            if let (true, Some(held)) = (wanted, slot.as_ref()) {
                ops.wait(&held.fence, timeout_ms)?;
                *slot = None;
            }
        }

        Ok(())
    }

    /// Calls visit with each pending fence and whether a writer attached it, so CS can
    /// add them as job dependencies (amdgpu_sync_resv).
    pub fn for_each<V: FnMut(&FenceRef, bool)>(&self, mut visit: V) {
        for slot in self.slots.iter().flatten() {
            visit(&slot.fence, slot.write);
        }
    }

    pub fn clear(&mut self) {
        *self = FenceSet::EMPTY;
    }
}
