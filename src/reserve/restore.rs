//! Module: slate_xtx::reserve::restore
//! Purpose: move buffers that pressure pushed out of VRAM back once pressure ends,
//! protected clients first, in small batches.
//! Created: 2026-12-09
//! Architecture: kernel/reserve.rs arms a timer while restore_wanted is true; the timer
//! queues the memory work, which calls restore_tick under the memory lock, and the copies
//! run on the scheduler's low-priority background entity. Buffers charged to a dmem
//! cgroup move back in their owner's ioctl context (restore_for_client), so the charge
//! lands on the owner's cgroup. Ordinary restores stay above the low watermark; a
//! protected client's buffer may evict unprotected ones, as at creation.

use crate::memory::bo::{BoId, BoState, Domain, DOMAIN_VRAM};
use crate::memory::bridge::MemoryBridge;
use crate::memory::fences::{FenceOps, Usage};
use crate::memory::manager::{MemoryManager, MemoryStorage};
use crate::memory::vram::VRAM_PAGE_SHIFT;
use crate::reserve::ledger::ClientId;
use crate::reserve::throttle::low_watermark;

/// How often the restore work runs while buffers wait, and how much one run moves:
/// 64 MiB per 50 ms brings 6 GiB back within five seconds (RS08).
pub const RESTORE_PERIOD_NS: u64 = 50_000_000;
pub const RESTORE_BATCH_BYTES: u64 = 64 << 20;

/// Candidates one scan collects, best first.
const RESTORE_PICKS: usize = 8;

/// What one restore run did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestoreOutcome {
    pub moved_buffers: u32,
    pub moved_bytes: u64,
    /// True while buffers still wait, so the caller arms the timer again.
    pub pending: bool,
}

/// What a scan found: the best candidates, and whether buffers wait at all and whether
/// some wait for their owner's context.
struct Candidates {
    picks: [Option<BoId>; RESTORE_PICKS],
    waiting: bool,
    owner_waiting: bool,
}

/// A candidate's rank: protected clients first, then the most recently used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Rank {
    protected: bool,
    last_use: u64,
}

impl<S: MemoryStorage> MemoryManager<S> {
    /// True while some buffer waits to go back to VRAM.
    pub fn restore_wanted(&self) -> bool {
        self.restore_armed
    }

    /// True when buffers wait that only their owner's context may move back.
    pub fn owner_restore_pending(&self) -> bool {
        self.owner_restore_pending
    }

    /// Up to RESTORE_PICKS idle buffers waiting for VRAM, best first: the caller's own
    /// buffers in owner context, else every buffer a worker may move.
    fn restore_candidates<F: FenceOps>(&mut self, fences: &mut F, now_ns: u64, caller: Option<ClientId>) -> Candidates {
        let protected = self.ledger.protected_set();
        let mut picks: [Option<(Rank, BoId)>; RESTORE_PICKS] = [None; RESTORE_PICKS];
        let mut waiting = false;
        let mut owner_waiting = false;

        for slot in 0..self.bos.len() {
            let record = &self.bos[slot];

            if !record.evicted {
                continue;
            }

            let movable = record.state == BoState::Live
                && matches!(record.domain, Domain::Gtt | Domain::Cpu)
                && record.preferred & DOMAIN_VRAM != 0
                && !record.imported
                && !self.prefer_shared(BoId { slot: slot as u32, generation: record.generation });

            if !movable {
                self.bos[slot].evicted = false;
                continue;
            }

            waiting = true;

            let mine = caller.is_some_and(|caller| ClientId::from_raw(record.client) == Some(caller));

            if caller.is_none() && record.restore_in_owner {
                owner_waiting = true;
                continue;
            }

            if caller.is_some() && !mine {
                continue;
            }

            let reserved = self.active_epoch != 0 && record.reserved_epoch == self.active_epoch;

            if record.is_pinned() || reserved || self.throttle.recently_moved(record.moved_ns, now_ns) {
                continue;
            }

            if !self.bos[slot].fences.is_idle(fences, Usage::Read) {
                continue;
            }

            let record = &self.bos[slot];
            let rank =
                Rank { protected: protected.contains(ClientId::from_raw(record.client)), last_use: record.last_use };
            let id = BoId { slot: slot as u32, generation: record.generation };

            // Insertion into the short best-first list; a displaced entry moves down.
            let mut entry = (rank, id);

            for pick in picks.iter_mut() {
                match pick {
                    None => {
                        *pick = Some(entry);
                        break;
                    }
                    Some(held) if entry.0 > held.0 => core::mem::swap(held, &mut entry),
                    Some(_) => {}
                }
            }
        }

        let mut ids = [None; RESTORE_PICKS];

        for (out, pick) in ids.iter_mut().zip(picks.iter()) {
            *out = pick.map(|(_, id)| id);
        }

        Candidates { picks: ids, waiting, owner_waiting }
    }

    /// One run of the restore work (RS08), from the background worker: every buffer
    /// except those charged to a dmem cgroup, which wait for their owner.
    pub fn restore_tick<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F) -> RestoreOutcome {
        self.restore_run(bridge, fences, None)
    }

    /// A restore run in client's own context (its ioctl), for its dmem-charged buffers
    /// and any other of its own, so the new charge lands on its cgroup (RS03).
    pub fn restore_for_client<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        client: ClientId,
    ) -> RestoreOutcome {
        self.restore_run(bridge, fences, Some(client))
    }

    /// Runs only when pressure has ended; moves at most RESTORE_BATCH_BYTES on the
    /// background entity and keeps ordinary restores above the low watermark.
    fn restore_run<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        caller: Option<ClientId>,
    ) -> RestoreOutcome {
        let mut outcome = RestoreOutcome::default();

        if !self.restore_armed {
            return outcome;
        }

        let now = bridge.now_ns();
        let vram_bytes = self.vram.total_pages() << VRAM_PAGE_SHIFT;

        if !self.throttle.calm(now, self.promotion_space(), vram_bytes) {
            outcome.pending = true;
            return outcome;
        }

        let found = self.restore_candidates(fences, now, caller);
        self.background_move = true;

        for id in found.picks.iter().flatten() {
            if outcome.moved_bytes >= RESTORE_BATCH_BYTES {
                break;
            }

            let (size, client) = match self.record(*id) {
                Ok(record) => (record.size, ClientId::from_raw(record.client)),
                Err(_) => continue,
            };
            let free = self.promotion_space();
            let protected = self.ledger.is_protected(client);

            if !protected && free < size.saturating_add(low_watermark(vram_bytes)) {
                continue;
            }

            let moved = if protected {
                self.move_to(bridge, fences, *id, Domain::Vram)
            } else {
                self.move_with::<false, B, F>(bridge, fences, *id, Domain::Vram)
            };

            if moved.is_ok() {
                self.note_moved_in(bridge, *id);
                self.throttle.note_restore();
                outcome.moved_buffers += 1;
                outcome.moved_bytes += size;
            }
        }

        self.background_move = false;

        // Buffers stay marked until they are back or gone; the timer keeps running
        // while any wait, at the period's slow pace. Only a full scan updates the
        // owner flag, since an owner's scan sees its own buffers alone.
        if caller.is_none() {
            self.restore_armed = found.waiting;
            self.owner_restore_pending = found.owner_waiting;
        }

        outcome.pending = self.restore_armed;

        outcome
    }
}
