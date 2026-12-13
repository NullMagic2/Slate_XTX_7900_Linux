//! Module: slate_xtx::memory::evict
//! Purpose: eviction: where a buffer goes when its domain is full, and which buffer goes.
//! Created: 2026-12-09
//! Ported from: amdgpu_ttm.c amdgpu_evict_flags and amdgpu_ttm_bo_eviction_valuable,
//! and ttm_bo.c ttm_bo_evict / ttm_mem_evict_first (LRU order), Linux 7.4-rc6.
//! Architecture: placement.rs calls make_room when a VRAM allocation or the GTT budget
//! fails. Victims are the least recently used unpinned buffers outside the current CS
//! reservation, idle ones before busy ones; reserve::protect narrows the choice to
//! unprotected buffers outside their hold time (RS03, RS07). A client over its
//! reservation is protected up to the minimum, so its buffers are taken only in a last
//! resort pass. Running queues block a move. Only if no buffer can move now do
//! we request suspension for the first otherwise eligible buffer (UQ03).

use crate::error::{Error, Result};
use crate::memory::bo::{create, BoId, BoState, Domain};
use crate::memory::bridge::MemoryBridge;
use crate::memory::fences::{FenceOps, Usage};
use crate::memory::manager::{MemoryManager, MemoryStorage};
use crate::memory::mappings::NIL;
use crate::reserve::protect::VictimFilter;

/// Where an evicted buffer goes (amdgpu_evict_flags): VRAM to GTT, GTT to system, a
/// discardable buffer nowhere (its contents are dropped). Other domains never move.
pub fn evict_target(domain: Domain, flags: u64) -> Option<Domain> {
    if flags & create::DISCARDABLE != 0 && domain != Domain::None {
        return Some(Domain::None);
    }

    match domain {
        Domain::Vram => Some(Domain::Gtt),
        Domain::Gtt => Some(Domain::Cpu),
        Domain::Cpu | Domain::None | Domain::OnChip(_) | Domain::Doorbell => None,
    }
}

impl<S: MemoryStorage> MemoryManager<S> {
    /// The least recently used buffer of domain that may be evicted now; with
    /// idle_only, buffers whose jobs still run are skipped. With last_resort, buffers
    /// of clients over their reservation join the candidates, after the others.
    #[allow(clippy::too_many_arguments)]
    fn pick_victim<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        domain: Domain,
        keep: BoId,
        idle_only: bool,
        need_visible: bool,
        filter: &VictimFilter,
        last_resort: bool,
        deferred: &mut Option<BoId>,
    ) -> Option<BoId> {
        // Walk from the oldest use (ttm_resource_manager LRU); the first fit wins.
        let mut cursor = self.lru_head;

        while cursor != 0 {
            let slot = cursor as usize - 1;
            cursor = self.bos[slot].lru_next;

            let record = &self.bos[slot];
            let id = BoId { slot: slot as u32, generation: record.generation };
            let reserved = self.active_epoch != 0 && record.reserved_epoch == self.active_epoch;

            if record.state != BoState::Live || record.domain != domain || record.is_pinned() || reserved || id == keep
            {
                continue;
            }

            // Room in visible VRAM only comes from buffers that sit there.
            if need_visible && self.vram.visible_pages_of(&record.vram) == 0 {
                continue;
            }

            if idle_only && !self.idle_for_move(fences, slot) {
                continue;
            }

            // The protected desktop floor, app reservations and the hold time (M06).
            if !self.may_evict(bridge, slot, filter, last_resort) {
                continue;
            }
            if self.user_queues_running(bridge, id, false) {
                deferred.get_or_insert(id);
                continue;
            }

            return Some(id);
        }

        None
    }

    /// Evicts one buffer from domain to make room for keep; false when none may go.
    pub(crate) fn evict_one<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        domain: Domain,
        keep: BoId,
        need_visible: bool,
    ) -> Result<bool> {
        let filter = self.victim_filter(bridge, keep);
        // Idle before busy; buffers of clients over their reservation last, so a
        // reservation's minimum survives while any ordinary buffer can go.
        let mut deferred = None;
        let passes = [(true, false), (false, false), (true, true), (false, true)];
        let victim = passes.into_iter().find_map(|(idle_only, last_resort)| {
            self.pick_victim(bridge, fences, domain, keep, idle_only, need_visible, &filter, last_resort, &mut deferred)
        });

        let victim = match victim {
            Some(victim) => victim,
            None => {
                // Suspend only the queues covering one candidate. A later attempt
                // must check again before moving it, even if the queues just stopped.
                if let Some(id) = deferred {
                    self.user_queues_running(bridge, id, true);
                }
                self.note_refused();
                return Ok(false);
            }
        };

        self.evicting = true;
        let result = self.evict_victim(bridge, fences, domain, victim, need_visible);
        self.evicting = false;

        result
    }

    /// Moves or drops the chosen victim.
    fn evict_victim<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        domain: Domain,
        victim: BoId,
        need_visible: bool,
    ) -> Result<bool> {
        let flags = self.record(victim)?.flags;
        let charged = self.record(victim)?.dmem.is_some();
        let target = evict_target(domain, flags).ok_or(Error::Busy)?;

        // amdgpu_evict_flags: a buffer without CPU access leaves visible VRAM for invisible
        // VRAM first, when the copy engine can reach it; GTT is the fallback.
        if need_visible
            && target == Domain::Gtt
            && bridge.copy_engine_ready()
            && flags & create::CPU_ACCESS_REQUIRED == 0
        {
            self.invisible_only = true;
            let moved = self.move_with::<false, B, F>(bridge, fences, victim, Domain::Vram);
            self.invisible_only = false;

            if moved.is_ok() {
                self.evictions += 1;
                self.note_eviction(victim);
                self.note_evicted(bridge, victim, domain, charged);
                return Ok(true);
            }
        }

        if target == Domain::None {
            self.discard(bridge, fences, victim)?;
        } else {
            self.move_with::<false, B, F>(bridge, fences, victim, target)?;
        }

        self.evictions += 1;
        self.note_eviction(victim);
        self.note_evicted(bridge, victim, domain, charged);

        Ok(true)
    }

    /// Drops a discardable buffer's contents: CPU mappings zapped, backing freed, PTEs
    /// cleared; the next validation gives it fresh zeroed memory.
    fn discard<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F, id: BoId) -> Result<()> {
        self.record_mut(id)?.fences.wait(fences, Usage::Read, crate::memory::manager::MOVE_IDLE_WAIT_MS)?;

        self.wait_mapped_vms(fences, id)?;

        if let Some(gem) = self.record(id)?.gem.as_ref() {
            bridge.gem_unmap_cpu(gem.handle());
        }

        self.free_backing(bridge, id);
        self.record_mut(id)?.moves += 1;
        self.remap_bo(bridge, id)
    }

    /// True when a VM mapping the buffer, or its VM_ALWAYS_VALID owner, belongs to a file
    /// whose user queues still run. Suspension must cover all mappings (UQ03).
    #[inline(never)]
    fn user_queues_running<B: MemoryBridge>(&self, bridge: &mut B, id: BoId, suspend: bool) -> bool {
        let (mut cursor, owner) = match self.record(id) {
            Ok(record) => (record.mappings, record.vm_owner),
            Err(_) => return false,
        };
        let mut running = owner.is_some_and(|file| bridge.user_queues_active(file, suspend));

        while cursor != NIL {
            running |= bridge.user_queues_active(self.mappings.get(cursor).file, suspend);
            cursor = self.mappings.next_of_bo(cursor);
        }

        running
    }

    /// Bumps the eviction counter of every VM mapping the buffer, so CS retries.
    fn note_eviction(&mut self, id: BoId) {
        let (mut cursor, owner) = match self.record(id) {
            Ok(record) => (record.mappings, record.vm_owner),
            Err(_) => return,
        };

        // A per-VM buffer is not in any BO list; the VM's next CS brings it back.
        if let Some(file) = owner {
            if let Ok(record) = self.file_mut(file) {
                record.vm.always_valid_evicted += 1;
            }
        }

        while cursor != NIL {
            let file = self.mappings.get(cursor).file;

            if let Ok(record) = self.file_mut(file) {
                record.vm.evictions += 1;
            }

            cursor = self.mappings.next_of_bo(cursor);
        }
    }

    /// Buffers evicted since start.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }
}
