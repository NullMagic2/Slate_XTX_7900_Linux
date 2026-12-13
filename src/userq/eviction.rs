//! Module: slate_xtx::userq::eviction
//! Purpose: the per-process eviction fence: armed while the process's queues may run,
//! signalled once they are off the hardware so its memory may move (UQ03).
//! Created: 2026-12-09
//! Ported from: amdgpu_eviction_fence.c (attach, rearm, suspend worker, shutdown) and
//! amdgpu_userq.c ensure_ev_fence and restore_worker, Linux 7.4-rc6.
//! Architecture: upstream puts this fence in every buffer's reservation so TTM waits
//! on it, and its enable_signaling queues the suspend worker. Slate's memory manager
//! owns eviction, so it asks first (MemoryBridge::user_queues_active); manager.rs then
//! unmaps the queues and signals here. The resume work rearms the fence.

/// One process's eviction fence: a sequence on its own timeline (ev_fence_seq) and
/// whether the current one has signalled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictionFence {
    sequence: u64,
    signaled: bool,
    /// amdgpu_evf_mgr_shutdown: no resume is scheduled after the last suspend.
    shutdown: bool,
    /// Evictions and restores since the process opened, for debugfs and tests.
    pub evictions: u64,
    pub restores: u64,
}

impl EvictionFence {
    /// amdgpu_evf_mgr_init: the stub fence, which counts as signalled, so the first
    /// queue's ensure_ev_fence arms a real one.
    pub const INITIAL: EvictionFence =
        EvictionFence { sequence: 0, signaled: true, shutdown: false, evictions: 0, restores: 0 };

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// dma_fence_is_signaled(ev_fence).
    pub fn is_signaled(&self) -> bool {
        self.signaled
    }

    /// True while queues may run, so a move of the process's memory must evict first.
    pub fn is_armed(&self) -> bool {
        !self.signaled && !self.shutdown
    }

    /// amdgpu_evf_mgr_rearm: a new, unsignalled fence replaces the old one.
    pub fn rearm(&mut self) {
        if self.shutdown {
            return;
        }

        self.sequence += 1;
        self.signaled = false;
    }

    /// The suspend worker's dma_fence_signal, after every queue was unmapped. Returns
    /// whether a resume should be scheduled (false after shutdown).
    pub fn signal(&mut self) -> bool {
        if !self.signaled {
            self.evictions += 1;
        }

        self.signaled = true;
        !self.shutdown
    }

    /// The restore worker ran to the end: the queues are back.
    pub fn restored(&mut self) {
        self.restores += 1;
    }

    /// amdgpu_evf_mgr_shutdown: the file is closing; nothing restores after this.
    pub fn shutdown(&mut self) {
        self.shutdown = true;
        self.signaled = true;
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown
    }
}
