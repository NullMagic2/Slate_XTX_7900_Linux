//! Module: slate_xtx::userq::state
//! Purpose: user-queue states, the transitions each operation may make, and a trace.
//! Created: 2026-12-09
//! Ported from: amdgpu_userq.h enum amdgpu_userq_state and the helpers of
//! amdgpu_userq.c (map, unmap, preempt, restore, restore_all, pre_reset, post_reset)
//! and mes_userq_reset_hw, Linux 7.4-rc6.
//! Architecture: manager.rs asks transition for every state change and records it in
//! the trace, which debugfs prints and the tests read (UQ02). An operation that does
//! not apply to a state leaves it unchanged, as the upstream helpers do.

/// enum amdgpu_userq_state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueueState {
    #[default]
    Unmapped,
    Mapped,
    Preempted,
    Hung,
    InvalidVa,
}

impl QueueState {
    pub const fn name(self) -> &'static str {
        match self {
            QueueState::Unmapped => "unmapped",
            QueueState::Mapped => "mapped",
            QueueState::Preempted => "preempted",
            QueueState::Hung => "hung",
            QueueState::InvalidVa => "invalid_va",
        }
    }
}

/// What the manager asks of a queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    /// amdgpu_userq_map_helper: MES adds the queue.
    Map,
    /// amdgpu_userq_unmap_helper: MES removes it (eviction, destroy, suspend).
    Unmap,
    /// amdgpu_userq_preempt_helper: the gang is suspended in place (s0ix).
    Preempt,
    /// amdgpu_userq_restore_helper: the suspended gang resumes.
    Restore,
    /// mes_userq_reset_hw: the queue was reset and removed after a hang.
    Reset,
    /// amdgpu_userq_restore_all found a queue buffer no longer mapped.
    InvalidateVa,
    /// amdgpu_userq_pre_reset: every mapped queue is marked hung before a full reset.
    PreReset,
    /// amdgpu_userq_post_reset: a hung queue is mapped again when VRAM survived.
    PostResetMap,
}

/// The state after op ran from state with the given outcome, or None when op does not
/// apply there and the queue is left alone (no MES call is made either).
pub const fn transition(state: QueueState, op: Operation, ok: bool) -> Option<QueueState> {
    use QueueState::*;

    let failed = if ok { None } else { Some(Hung) };

    match (op, state) {
        (Operation::Map, Unmapped) => match failed {
            Some(hung) => Some(hung),
            None => Some(Mapped),
        },
        (Operation::Unmap, Mapped | Preempted) => match failed {
            Some(hung) => Some(hung),
            None => Some(Unmapped),
        },
        (Operation::Preempt, Mapped) => match failed {
            Some(hung) => Some(hung),
            None => Some(Preempted),
        },
        (Operation::Restore, Preempted) => match failed {
            Some(hung) => Some(hung),
            None => Some(Mapped),
        },
        // A queue reset earlier is already hung; a failed reset escalates instead.
        (Operation::Reset, Mapped | Preempted) if ok => Some(Hung),
        (Operation::InvalidateVa, _) => Some(InvalidVa),
        (Operation::PreReset, Mapped) => Some(Hung),
        // Upstream leaves a queue hung when the remap fails.
        (Operation::PostResetMap, Hung) if ok => Some(Mapped),
        _ => None,
    }
}

/// True when a state lets MES run the queue, so fences may move and hangs matter.
pub const fn is_running(state: QueueState) -> bool {
    matches!(state, QueueState::Mapped)
}

/// Entries kept in the state trace; older ones are overwritten.
pub const TRACE_ENTRIES: usize = 64;

/// One recorded state change (trace_amdgpu_userq_state_changed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceEntry {
    /// The file's index and the queue id userspace knows.
    pub file: u32,
    pub queue_id: u32,
    pub from: QueueState,
    pub to: QueueState,
    pub op: Option<Operation>,
}

/// A ring of the latest state changes, for debugfs and the UQ02 state-trace test.
#[derive(Clone, Copy, Debug)]
pub struct StateTrace {
    entries: [TraceEntry; TRACE_ENTRIES],
    next: usize,
    total: u64,
}

impl StateTrace {
    pub const EMPTY: StateTrace = StateTrace {
        entries: [TraceEntry { file: 0, queue_id: 0, from: QueueState::Unmapped, to: QueueState::Unmapped, op: None };
            TRACE_ENTRIES],
        next: 0,
        total: 0,
    };

    pub fn record(&mut self, entry: TraceEntry) {
        self.entries[self.next] = entry;
        self.next = (self.next + 1) % TRACE_ENTRIES;
        self.total += 1;
    }

    /// State changes recorded since start, including overwritten ones.
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Calls visit with the kept entries, oldest first.
    pub fn for_each<V: FnMut(&TraceEntry)>(&self, mut visit: V) {
        let kept = (self.total as usize).min(TRACE_ENTRIES);
        let first = (self.next + TRACE_ENTRIES - kept) % TRACE_ENTRIES;

        for offset in 0..kept {
            visit(&self.entries[(first + offset) % TRACE_ENTRIES]);
        }
    }

    pub fn clear(&mut self) {
        *self = StateTrace::EMPTY;
    }
}
