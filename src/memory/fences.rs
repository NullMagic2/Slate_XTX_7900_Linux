//! Module: slate_xtx::memory::fences
//! Purpose: bounded fence sets for buffers and VMs, and the fence operations they need.
//! Created: 2026-12-09
//! Ported from: the dma_resv usage rules amdgpu relies on (DMA_RESV_USAGE_WRITE, READ,
//! BOOKKEEP) in amdgpu_cs.c and amdgpu_vm.c, Linux 7.4-rc6.
//! Architecture: submit (M04) implements FenceOps for its FenceRef and attaches job
//! fences through MemoryManager; GEM_WAIT_IDLE, moves and page-table unmaps wait here.
//! Fences on one ring signal in order, so a set keeps only the newest per ring and the
//! storage stays fixed.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::error::{Error, Result};
use crate::submit::fence::FenceRef;

/// One writer per device, serialized by the existing memory mutex. Recovery
/// samples once without acquiring that mutex or touching a client mapping.
pub struct MemoryWait {
    generation: AtomicU64,
    pid: AtomicU64,
    timeline: AtomicU32,
    seq: AtomicU64,
}

impl MemoryWait {
    pub const fn idle() -> Self {
        Self {
            generation: AtomicU64::new(0),
            pid: AtomicU64::new(0),
            timeline: AtomicU32::new(0),
            seq: AtomicU64::new(0),
        }
    }

    /// Odd generations cover the wait itself. Publish only after all fields are
    /// ready and withdraw on every return, including interruption and timeout.
    pub fn during<T>(&self, pid: u64, fence: FenceRef, wait: impl FnOnce() -> T) -> T {
        let generation = self.generation.load(Ordering::Relaxed);
        self.pid.store(pid, Ordering::Release);
        self.timeline.store(fence.ring(), Ordering::Release);
        self.seq.store(fence.seqno(), Ordering::Release);
        self.generation.store(generation.wrapping_add(1), Ordering::Release);
        let result = wait();
        self.generation.store(generation.wrapping_add(2), Ordering::Release);
        result
    }

    pub fn snapshot(&self) -> Option<(u64, FenceRef)> {
        let generation = self.generation.load(Ordering::Acquire);
        if generation & 1 == 0 {
            return None;
        }
        // Observing any field of the next wait also makes the previous
        // withdrawal visible. Drop a racing sample instead of retrying.
        let pid = self.pid.load(Ordering::Acquire);
        let fence = FenceRef::new(self.timeline.load(Ordering::Acquire), self.seq.load(Ordering::Acquire));
        (self.generation.load(Ordering::Acquire) == generation).then_some((pid, fence))
    }
}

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

    /// Make room for distinct timelines before any job becomes runnable.
    /// Existing slots for those timelines will be reused. Without a waiter
    /// the caller holds the device lock and must drop it before polling.
    pub(crate) fn reserve<F: FenceOps>(&mut self, timelines: &[u32], ops: Option<&mut F>) -> Result<()> {
        if timelines.len() > FENCE_SLOTS {
            return Err(Error::InvalidArgument);
        }
        if let [timeline] = timelines {
            if self.slots.iter().any(|slot| slot.as_ref().is_none_or(|s| s.fence.ring() == *timeline)) {
                return Ok(());
            }
        }
        let spare = FENCE_SLOTS - timelines.len();
        let unrelated = |slot: &Slot| !timelines.contains(&slot.fence.ring());
        if self.slots.iter().flatten().filter(|s| unrelated(s)).count() <= spare {
            return Ok(());
        }
        let ops = ops.ok_or(Error::Again)?;
        self.prune(ops);
        let mut left = self.slots.iter().flatten().filter(|s| unrelated(s)).count();
        for slot in &mut self.slots {
            if left <= spare {
                break;
            }
            if let Some(held) = slot.as_ref().filter(|s| unrelated(s)) {
                ops.wait(&held.fence, SLOT_WAIT_MS)?;
                *slot = None;
                left -= 1;
            }
        }
        Ok(())
    }

    /// Add a fence without sleeping while the memory mutex still protects
    /// the slots reserved above. Retain write access across replacements.
    pub(crate) fn add_reserved(&mut self, fence: &FenceRef, usage: Usage) -> Result<()> {
        for slot in self.slots.iter_mut().flatten() {
            if slot.fence.ring() == fence.ring() {
                if fence.seqno() >= slot.fence.seqno() {
                    slot.fence = *fence;
                }
                slot.write |= usage == Usage::Write;
                return Ok(());
            }
        }
        self.add_fresh(fence, usage)
    }

    pub fn add<F: FenceOps>(&mut self, ops: &mut F, fence: &FenceRef, usage: Usage) -> Result<()> {
        self.reserve(&[fence.ring()], Some(ops))?;
        self.add_reserved(fence, usage)
    }

    /// Adds a fence to a set known to have a free slot, such as a new buffer's, without
    /// asking whether older fences signalled; Busy when every slot is taken.
    pub fn add_fresh(&mut self, fence: &FenceRef, usage: Usage) -> Result<()> {
        let free = self.slots.iter_mut().find(|slot| slot.is_none()).ok_or(Error::Busy)?;
        *free = Some(Slot { fence: *fence, write: usage == Usage::Write });

        Ok(())
    }

    /// Drops every signalled fence; returns true when at least one slot was cleared.
    pub fn prune<F: FenceOps>(&mut self, ops: &mut F) -> bool {
        let mut pruned = false;
        for slot in self.slots.iter_mut() {
            let done = slot.as_ref().is_some_and(|held| ops.is_signaled(&held.fence));

            if done {
                *slot = None;
                pruned = true;
            }
        }
        pruned
    }

    /// Removes any stored fence on `fence`'s timeline at or before `fence.seqno()`.
    pub(crate) fn remove_up_to(&mut self, fence: &FenceRef) {
        for slot in self.slots.iter_mut() {
            if slot.as_ref().is_some_and(|held| held.fence.ring() == fence.ring() && held.fence.seqno() <= fence.seqno())
            {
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
