//! Module: slate_xtx::reserve::pressure
//! Purpose: anti-thrash move throttling, VRAM pressure hysteresis, and background
//! restoration of buffers pushed out of VRAM once pressure ends (RS07, RS08).
//! Created: 2026-12-09
//! Ported from: amdgpu_cs.c amdgpu_cs_get_threshold_for_moves, bytes_to_us, us_to_bytes
//! and amdgpu_cs_report_moved_bytes, with amdgpu_device.c's default move rate, Linux 7.4-rc6.
//! Architecture: Throttle lives in MemoryManager under the memory lock; restore_tick and
//! restore_for_client move displaced buffers back in small batches on the background entity.

use crate::memory::bo::{BoId, BoState, Domain, DOMAIN_VRAM};
use crate::memory::bridge::MemoryBridge;
use crate::memory::fences::FenceOps;
use crate::memory::manager::{MemoryManager, MemoryStorage, MoveMode};
use crate::reserve::ledger::ClientId;

/// Most microseconds of move credit that can pile up (per-IB throttling upstream).
pub const ACCUM_US_UPPER_BOUND: i64 = 200_000;

/// log2 of the sustained move rate in MB/s; upstream's default amdgpu_moverate is 8.
pub const LOG2_MAX_MBPS: u32 = 3;

/// With this much VRAM free (or FREE_FRACTION of it) moves are allowed right away.
pub const FREE_FAST_BYTES: u64 = 128 << 20;
pub const FREE_FAST_DIVISOR: u64 = 8;

/// A dGPU may fill a quarter of free VRAM at once.
pub const FREE_FILL_DIVISOR: u64 = 4;

/// A buffer moves between VRAM and system memory at most once per interval (RS07).
pub const MOVE_INTERVAL_NS: u64 = 1_000_000_000;

/// After a VRAM eviction or fallback at or below the low watermark, wait
/// this long without another such event before checking the high watermark.
pub const CALM_NS: u64 = 1_000_000_000;

/// The high watermark: 1/16 of VRAM, at least 256 MiB but never above a quarter of
/// VRAM. Restores stop when free VRAM would drop below the low watermark, half of it.
pub const HIGH_WATERMARK_DIVISOR: u64 = 16;
pub const HIGH_WATERMARK_MIN: u64 = 256 << 20;
pub const HIGH_WATERMARK_MAX_DIVISOR: u64 = 4;

/// How often the restore work runs while buffers wait, and how much one run moves:
/// 64 MiB per 50 ms brings 6 GiB back within five seconds (RS08).
pub const RESTORE_PERIOD_NS: u64 = 50_000_000;
pub const RESTORE_BATCH_BYTES: u64 = 64 << 20;

/// Candidates one scan collects, best first.
const RESTORE_PICKS: usize = 8;

const NS_PER_US: u64 = 1000;

/// Counters for sysfs and the pressure suite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoveStats {
    /// Evictions across all domains and buffers restored to VRAM.
    pub evictions: u64,
    pub restores: u64,
    /// Bytes moved for CS validation, evictions included.
    pub validate_bytes: u64,
    /// Validations that left a buffer in an allowed domain because the budget ran out
    /// or the buffer moved too recently.
    pub throttled: u64,
    /// Evictions that found only protected or recently moved buffers, so the
    /// allocation fell back instead.
    pub refused: u64,
    /// Times pressure began.
    pub pressure_events: u64,
}

/// The throttle state of one device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Throttle {
    accum_us: i64,
    last_update_us: u64,
    /// Monotonic time of the last severe shortage, and whether pressure is on.
    last_pressure_ns: u64,
    under_pressure: bool,
    pub stats: MoveStats,
}

/// bytes_to_us: how long moving bytes takes at the allowed rate.
fn bytes_to_us(bytes: u64) -> i64 {
    (bytes >> LOG2_MAX_MBPS) as i64
}

/// us_to_bytes: credit in microseconds is a million per second, so shifting by log2
/// of the MB/s gives bytes.
fn us_to_bytes(us: i64) -> u64 {
    if us <= 0 {
        0
    } else {
        (us as u64) << LOG2_MAX_MBPS
    }
}

/// The high watermark for vram_bytes of VRAM.
pub fn high_watermark(vram_bytes: u64) -> u64 {
    (vram_bytes / HIGH_WATERMARK_DIVISOR).max(HIGH_WATERMARK_MIN.min(vram_bytes / HIGH_WATERMARK_MAX_DIVISOR))
}

/// The low watermark, half the high one.
pub fn low_watermark(vram_bytes: u64) -> u64 {
    high_watermark(vram_bytes) / 2
}

impl Throttle {
    /// The bytes one submission may move (amdgpu_cs_get_threshold_for_moves). Credit
    /// grows with time up to 200 ms worth and is topped up when VRAM is mostly free.
    pub fn threshold(&mut self, now_ns: u64, total_bytes: u64, free_bytes: u64) -> u64 {
        let now_us = now_ns / NS_PER_US;
        let increment = now_us.saturating_sub(self.last_update_us) as i64;

        self.last_update_us = now_us;
        self.accum_us = (self.accum_us + increment).min(ACCUM_US_UPPER_BOUND);

        if free_bytes >= FREE_FAST_BYTES || free_bytes >= total_bytes / FREE_FAST_DIVISOR {
            self.accum_us = self.accum_us.max(bytes_to_us(free_bytes / FREE_FILL_DIVISOR));
        }

        us_to_bytes(self.accum_us)
    }

    /// Charges bytes a submission moved (amdgpu_cs_report_moved_bytes); the credit may
    /// go negative, which blocks optional moves until time pays it back.
    pub fn report_moved(&mut self, bytes: u64) {
        self.accum_us -= bytes_to_us(bytes);
        self.stats.validate_bytes += bytes;
    }

    /// True when a buffer that moved at moved_ns may not move again yet; 0 is "never".
    pub fn recently_moved(&self, moved_ns: u64, now_ns: u64) -> bool {
        moved_ns != 0 && now_ns.saturating_sub(moved_ns) < MOVE_INTERVAL_NS
    }

    /// Records a placement under severe VRAM pressure.
    pub(crate) fn note_pressure(&mut self, now_ns: u64) {
        if !self.under_pressure {
            self.stats.pressure_events += 1;
        }

        self.under_pressure = true;
        self.last_pressure_ns = now_ns;
    }

    /// Records a buffer moved back to VRAM by the restore work.
    pub fn note_restore(&mut self) {
        self.stats.restores += 1;
    }

    /// True when buffers may move back: no severe shortage for CALM_NS and free_bytes of
    /// ordinary VRAM at or above the high watermark. Clears pressure when both hold.
    pub fn calm(&mut self, now_ns: u64, free_bytes: u64, vram_bytes: u64) -> bool {
        self.calm_with_high(now_ns, free_bytes, high_watermark(vram_bytes))
    }

    /// Same as `calm`, using an explicit high watermark (for coordinated mode on large GPUs).
    pub(crate) fn calm_with_high(&mut self, now_ns: u64, free_bytes: u64, high_bytes: u64) -> bool {
        let quiet = now_ns.saturating_sub(self.last_pressure_ns) >= CALM_NS;

        if quiet && free_bytes >= high_bytes {
            self.under_pressure = false;
        }

        !self.under_pressure
    }

    pub fn under_pressure(&self) -> bool {
        self.under_pressure
    }
}

/// What one restore run did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestoreOutcome {
    pub moved_buffers: u32,
    pub moved_bytes: u64,
    /// True while pressure or pending moves require another timer tick.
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
    /// True while pressure needs a recheck or a buffer waits to return to VRAM.
    pub fn restore_wanted(&self) -> bool {
        self.restore_armed
    }

    /// True when buffers wait that only their owner's context may move back.
    pub fn owner_restore_pending(&self) -> bool {
        self.owner_restore_pending
    }

    /// Up to RESTORE_PICKS idle buffers waiting for VRAM, best first: the caller's own
    /// buffers in owner context, else every buffer a worker may move.
    fn restore_candidates<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        now_ns: u64,
        caller: Option<ClientId>,
    ) -> Candidates {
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

            if !self.idle_for_move(fences, slot) {
                continue;
            }

            let id = BoId { slot: slot as u32, generation: self.bos[slot].generation };
            if self.user_queues_running(bridge, id, false) {
                continue;
            }

            let record = &self.bos[slot];
            let rank =
                Rank { protected: protected.contains(ClientId::from_raw(record.client)), last_use: record.last_use };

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
        let low = self.pressure_low_watermark();
        let high = self.pressure_high_watermark();

        if !self.throttle.calm_with_high(now, self.promotion_space(), high) {
            outcome.pending = true;
            return outcome;
        }

        let found = self.restore_candidates(bridge, fences, now, caller);
        let mode = MoveMode { background: true, ..MoveMode::NORMAL };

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

            if !protected && free < size.saturating_add(low) {
                continue;
            }

            let moved = if protected {
                self.move_with::<true, B, F>(bridge, fences, *id, Domain::Vram, mode)
            } else {
                self.move_with::<false, B, F>(bridge, fences, *id, Domain::Vram, mode)
            };

            if moved.is_ok() {
                self.note_moved_in(bridge, *id);
                self.throttle.note_restore();
                outcome.moved_buffers += 1;
                outcome.moved_bytes += size;
            }
        }

        if caller.is_none() {
            self.restore_armed = found.waiting;
            self.owner_restore_pending = found.owner_waiting;
        }

        outcome.pending = self.restore_armed;

        outcome
    }
}
