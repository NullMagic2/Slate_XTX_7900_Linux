//! Module: slate_xtx::kfd::events
//! Purpose: a KFD process's events: signal events backed by the event page, exception
//! events, CPU set and reset, interrupt signalling and the wait condition.
//! Created: 2026-12-09
//! Ported from: kfd_events.c (kfd_event_create, destroy, set_event, reset_event,
//! kfd_signal_event_interrupt, init_event_waiter, test_event_condition,
//! copy_signaled_event_data, lookup_events_by_type_and_signal), Linux 7.4-rc6.
//! Architecture: the table is caller storage (one KernelSlice per process in kernel/kfd.rs)
//! guarded by the KFD lock. A waiter records the event's age when it starts waiting, so
//! a set_event after that wakes it, which replaces upstream's per-event wait queues.

use crate::error::{Error, Result};
use crate::uapi::kfd::{
    event_data as field, EVENT_DATA_BYTES, EVENT_DEBUG_EVENT, EVENT_HW_EXCEPTION, EVENT_MEMORY, EVENT_SIGNAL,
    SIGNAL_EVENT_LIMIT, WAIT_COMPLETE, WAIT_FAIL, WAIT_TIMEOUT,
};

/// UNSIGNALED_EVENT_SLOT: the value of a slot nobody signalled.
pub const UNSIGNALED_EVENT_SLOT: u64 = u64::MAX;
/// KFD_FIRST_NONSIGNAL_EVENT_ID: other events take ids from here up.
pub const FIRST_NONSIGNAL_EVENT_ID: u32 = SIGNAL_EVENT_LIMIT;
/// Exception and other non-signal events one process may hold at once. Upstream's idr
/// has no bound; ROCr creates a handful per agent.
pub const MAX_OTHER_EVENTS: usize = 256;
/// Table entries of one process: every signal slot plus the other events.
pub const EVENT_TABLE_ENTRIES: usize = SIGNAL_EVENT_LIMIT as usize + MAX_OTHER_EVENTS;
/// Bytes of kfd_hsa_memory_exception_data or kfd_hsa_hw_exception_data kept per event.
pub const EXCEPTION_DATA_BYTES: usize = 32;
/// Event ages 0 and 1 are reserved (0: age tracking off, 1: never signalled).
const FIRST_EVENT_AGE: u64 = 1;
const WRAPPED_EVENT_AGE: u64 = 2;

/// One event (struct kfd_event). serial tells a reused entry from the one a waiter saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub used: bool,
    pub serial: u32,
    pub event_type: u32,
    pub auto_reset: bool,
    pub signaled: bool,
    pub age: u64,
    /// Waiters registered on the event (waitqueue_active for set_event's auto reset).
    pub waiters: u32,
    pub data: [u8; EXCEPTION_DATA_BYTES],
}

impl Event {
    pub const EMPTY: Event = Event {
        used: false,
        serial: 0,
        event_type: 0,
        auto_reset: false,
        signaled: false,
        age: 0,
        waiters: 0,
        data: [0; EXCEPTION_DATA_BYTES],
    };
}

impl Default for Event {
    fn default() -> Event {
        Event::EMPTY
    }
}

/// The slots of a process's event page, read and written by the CPU (the kernel layer
/// reaches the pinned GTT buffer through the memory manager).
pub trait SignalPage {
    fn read_slot(&mut self, id: u32) -> Result<u64>;
    fn write_slot(&mut self, id: u32, value: u64) -> Result<()>;
}

/// The event state of one process besides the table: the page and the counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventState {
    /// The KFD handle of the event page (event_page_offset) and its size in bytes.
    pub page_handle: Option<u64>,
    pub mapped_size: u64,
    /// Signal events, counting the reserved id 0 (kfd_event_init_process starts at 1).
    pub signal_count: u32,
    pub limit_reached: bool,
    pub next_serial: u32,
}

/// What create returns (kfd_ioctl_create_event's outputs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Created {
    pub id: u32,
    pub trigger: u32,
    /// KFD_MMAP_TYPE_EVENTS for signal events, so ROCr can mmap the page; 0 otherwise.
    pub page_offset: u64,
    pub slot: u32,
}

fn is_signal_type(event_type: u32) -> bool {
    event_type == EVENT_SIGNAL || event_type == EVENT_DEBUG_EVENT
}

fn index_of(id: u32) -> Option<usize> {
    if id < SIGNAL_EVENT_LIMIT {
        return Some(id as usize);
    }

    let other = id.checked_sub(FIRST_NONSIGNAL_EVENT_ID)? as usize;
    (other < MAX_OTHER_EVENTS).then_some(SIGNAL_EVENT_LIMIT as usize + other)
}

fn id_of(index: usize) -> u32 {
    index as u32
}

impl EventState {
    /// kfd_event_init_process: id 0 is reserved so a context id of 0 is ignored.
    pub fn init(table: &mut [Event]) -> EventState {
        table.fill(Event::EMPTY);
        if let Some(reserved) = table.first_mut() {
            *reserved = Event { used: true, event_type: u32::MAX, ..Event::EMPTY };
        }

        EventState { signal_count: 1, ..EventState::default() }
    }

    /// kfd_event_page_set: the page must hold every slot; all slots start unsignalled.
    pub fn set_page<P: SignalPage + ?Sized>(&mut self, page: &mut P, handle: u64, size: u64) -> Result<()> {
        if self.page_handle.is_some() {
            return Err(Error::InvalidArgument);
        }

        if size < SIGNAL_EVENT_LIMIT as u64 * 8 {
            return Err(Error::InvalidArgument);
        }

        for id in 0..SIGNAL_EVENT_LIMIT {
            page.write_slot(id, UNSIGNALED_EVENT_SLOT)?;
        }

        self.page_handle = Some(handle);
        self.mapped_size = size;
        Ok(())
    }

    fn next_serial(&mut self) -> u32 {
        self.next_serial = self.next_serial.wrapping_add(1);
        self.next_serial
    }

    /// kfd_event_create.
    pub fn create<P: SignalPage + ?Sized>(
        &mut self,
        table: &mut [Event],
        page: &mut P,
        event_type: u32,
        auto_reset: bool,
    ) -> Result<Created> {
        let serial = self.next_serial();
        let event = Event { used: true, serial, event_type, auto_reset, age: FIRST_EVENT_AGE, ..Event::EMPTY };

        if is_signal_type(event_type) {
            let mapped_slots = (self.mapped_size / 8).min(SIGNAL_EVENT_LIMIT as u64) as u32;

            if self.mapped_size != 0 && self.signal_count == mapped_slots {
                self.limit_reached = true;
                return Err(Error::NoSpace);
            }

            // allocate_event_notification_slot: no page, no signal events.
            if self.page_handle.is_none() {
                return Err(Error::OutOfMemory);
            }

            let id = (0..mapped_slots).find(|id| !table[*id as usize].used).ok_or(Error::NoSpace)?;
            page.write_slot(id, UNSIGNALED_EVENT_SLOT)?;
            table[id as usize] = event;
            self.signal_count += 1;

            return Ok(Created { id, trigger: id, page_offset: crate::uapi::kfd::MMAP_TYPE_EVENTS, slot: id });
        }

        let start = SIGNAL_EVENT_LIMIT as usize;
        let index = (start..table.len()).find(|index| !table[*index].used).ok_or(Error::NoSpace)?;
        table[index] = event;
        let id = id_of(index);

        Ok(Created { id, trigger: id, page_offset: 0, slot: 0 })
    }

    /// kfd_criu_restore_event: the event comes back under its own id with its type,
    /// auto reset, signalled state and exception data. A signal event needs the page
    /// and a free slot inside it; other events must be memory or hardware exceptions.
    #[allow(clippy::too_many_arguments)]
    pub fn restore<P: SignalPage + ?Sized>(
        &mut self,
        table: &mut [Event],
        page: &mut P,
        id: u32,
        event_type: u32,
        auto_reset: bool,
        signaled: bool,
        data: &[u8; EXCEPTION_DATA_BYTES],
    ) -> Result<()> {
        let serial = self.next_serial();
        let mut event =
            Event { used: true, serial, event_type, auto_reset, signaled, age: FIRST_EVENT_AGE, ..Event::EMPTY };

        if is_signal_type(event_type) {
            let mapped_slots = (self.mapped_size / 8).min(SIGNAL_EVENT_LIMIT as u64) as u32;
            if self.page_handle.is_none() {
                return Err(Error::OutOfMemory);
            }
            if id == 0 || id >= mapped_slots || table[id as usize].used {
                return Err(Error::InvalidArgument);
            }
            page.write_slot(id, UNSIGNALED_EVENT_SLOT)?;
            table[id as usize] = event;
            self.signal_count += 1;
            return Ok(());
        }

        if event_type != EVENT_MEMORY && event_type != EVENT_HW_EXCEPTION {
            return Err(Error::InvalidArgument);
        }
        let index = index_of(id).filter(|index| *index >= SIGNAL_EVENT_LIMIT as usize).ok_or(Error::InvalidArgument)?;
        let slot = table.get_mut(index).filter(|slot| !slot.used).ok_or(Error::InvalidArgument)?;
        event.data = *data;
        *slot = event;
        Ok(())
    }

    /// kfd_event_destroy: waiters on it see WAIT_RESULT_FAIL by the serial change.
    pub fn destroy(&mut self, table: &mut [Event], id: u32) -> Result<()> {
        let index = index_of(id).filter(|index| *index != 0).ok_or(Error::InvalidArgument)?;
        let event = table.get_mut(index).filter(|event| event.used).ok_or(Error::InvalidArgument)?;

        if is_signal_type(event.event_type) {
            self.signal_count = self.signal_count.saturating_sub(1);
        }

        *event = Event::EMPTY;
        Ok(())
    }
}

/// set_event: an auto-reset event that wakes a waiter stays unsignalled; the age moves
/// on, which is what wakes the waiters.
pub fn set_event(event: &mut Event) {
    event.signaled = !event.auto_reset || event.waiters == 0;
    event.age = event.age.wrapping_add(1);
    if event.age == 0 {
        event.age = WRAPPED_EVENT_AGE;
    }
}

fn lookup(table: &mut [Event], id: u32) -> Option<&mut Event> {
    index_of(id).filter(|index| *index != 0).and_then(|index| table.get_mut(index)).filter(|event| event.used)
}

/// kfd_set_event: only signal events may be set by the CPU.
pub fn cpu_set(table: &mut [Event], id: u32) -> Result<()> {
    let event = lookup(table, id).ok_or(Error::InvalidArgument)?;

    if event.event_type != EVENT_SIGNAL {
        return Err(Error::InvalidArgument);
    }

    set_event(event);
    Ok(())
}

/// kfd_reset_event.
pub fn cpu_reset(table: &mut [Event], id: u32) -> Result<()> {
    let event = lookup(table, id).ok_or(Error::InvalidArgument)?;

    if event.event_type != EVENT_SIGNAL {
        return Err(Error::InvalidArgument);
    }

    event.signaled = false;
    Ok(())
}

/// set_event_from_interrupt: acknowledge the slot, then set the event.
fn set_from_interrupt<P: SignalPage + ?Sized>(table: &mut [Event], page: &mut P, id: u32) -> Result<bool> {
    let Some(event) = lookup(table, id) else {
        return Ok(false);
    };

    if !is_signal_type(event.event_type) {
        return Ok(false);
    }

    page.write_slot(id, UNSIGNALED_EVENT_SLOT)?;
    set_event(event);
    Ok(true)
}

/// kfd_signal_event_interrupt: the context id names the event when all its bits are
/// valid; otherwise, or when that slot is not signalled, every signalled slot is found.
/// Returns how many events were set.
pub fn signal_interrupt<P: SignalPage + ?Sized>(
    state: &EventState,
    table: &mut [Event],
    page: &mut P,
    partial_id: u32,
    valid_bits: u32,
) -> Result<u32> {
    if state.page_handle.is_none() {
        return Ok(0);
    }

    let exact = valid_bits > 31 || (1u32 << valid_bits) >= SIGNAL_EVENT_LIMIT;

    if valid_bits != 0 && partial_id < SIGNAL_EVENT_LIMIT {
        if exact {
            if page.read_slot(partial_id)? != UNSIGNALED_EVENT_SLOT && set_from_interrupt(table, page, partial_id)? {
                return Ok(1);
            }
        } else {
            let mut id = partial_id;
            while id < SIGNAL_EVENT_LIMIT {
                if page.read_slot(id)? != UNSIGNALED_EVENT_SLOT && set_from_interrupt(table, page, id)? {
                    return Ok(1);
                }
                id += 1 << valid_bits;
            }
        }
    }

    // The exhaustive search over the signal slots (id 0 is the reserved event).
    let mut count = 0;
    for id in 1..SIGNAL_EVENT_LIMIT {
        let used = table.get(id as usize).is_some_and(|event| event.used);
        if used && page.read_slot(id)? != UNSIGNALED_EVENT_SLOT && set_from_interrupt(table, page, id)? {
            count += 1;
        }
    }

    Ok(count)
}

/// lookup_events_by_type_and_signal: sets every event of the type, storing the exception
/// data in memory and hardware exception events. False when none exists (upstream then
/// signals the process, which the kernel layer does).
pub fn signal_by_type(table: &mut [Event], event_type: u32, data: Option<&[u8; EXCEPTION_DATA_BYTES]>) -> bool {
    let mut found = false;

    for event in table.iter_mut().skip(SIGNAL_EVENT_LIMIT as usize) {
        if event.used && event.event_type == event_type {
            found = true;
            set_event(event);
            if let Some(data) = data {
                if event_type == EVENT_MEMORY || event_type == EVENT_HW_EXCEPTION {
                    event.data = *data;
                }
            }
        }
    }

    found
}

/// One entry of a wait (struct kfd_event_waiter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Waiter {
    pub id: u32,
    pub serial: u32,
    pub start_age: u64,
    pub activated: bool,
    pub registered: bool,
    pub age_enabled: bool,
}

/// init_event_waiter: a signalled event activates the waiter at once (and auto-reset
/// consumes it); a waiter whose last_event_age differs is active too.
pub fn init_waiter(table: &mut [Event], id: u32, last_event_age: u64) -> Result<Waiter> {
    let event = lookup(table, id).ok_or(Error::InvalidArgument)?;
    let mut waiter =
        Waiter { id, serial: event.serial, start_age: event.age, activated: event.signaled, ..Waiter::default() };

    event.signaled = event.signaled && !event.auto_reset;

    if event.event_type == EVENT_SIGNAL && last_event_age != 0 {
        waiter.age_enabled = true;
        if event.age != last_event_age {
            waiter.activated = true;
        }
    }

    if !waiter.activated {
        event.waiters += 1;
        waiter.registered = true;
    }

    Ok(waiter)
}

/// Refreshes activations from the events' ages (what set_event's wake did upstream).
/// Returns false when an event a waiter needs was destroyed.
pub fn refresh(table: &[Event], waiters: &mut [Waiter]) -> bool {
    let mut alive = true;

    for waiter in waiters.iter_mut() {
        match index_of(waiter.id).and_then(|index| table.get(index)) {
            Some(event) if event.used && event.serial == waiter.serial => {
                if waiter.registered && event.age != waiter.start_age {
                    waiter.activated = true;
                }
            }
            _ => alive = false,
        }
    }

    alive
}

/// test_event_condition.
pub fn test_condition(table: &[Event], waiters: &[Waiter], all: bool) -> u32 {
    let mut activated = 0;

    for waiter in waiters {
        let alive = index_of(waiter.id)
            .and_then(|index| table.get(index))
            .is_some_and(|event| event.used && event.serial == waiter.serial);
        if !alive {
            return WAIT_FAIL;
        }

        if waiter.activated {
            if !all {
                return WAIT_COMPLETE;
            }
            activated += 1;
        }
    }

    if activated == waiters.len() {
        WAIT_COMPLETE
    } else {
        WAIT_TIMEOUT
    }
}

/// free_waiters: registrations go; after an interrupted wait an activated auto-reset
/// event is set again so its signal is not lost.
pub fn release_waiters(table: &mut [Event], waiters: &[Waiter], undo_auto_reset: bool) {
    for waiter in waiters {
        let Some(event) = lookup(table, waiter.id).filter(|event| event.serial == waiter.serial) else {
            continue;
        };

        if waiter.registered {
            event.waiters = event.waiters.saturating_sub(1);
        }

        if undo_auto_reset && waiter.activated && event.auto_reset {
            set_event(event);
        }
    }
}

/// copy_signaled_event_data for one waiter: the bytes to write over its kfd_event_data
/// (offset, length) or None. out holds the source bytes.
pub fn signaled_data(
    table: &[Event],
    waiter: &Waiter,
    out: &mut [u8; EVENT_DATA_BYTES],
) -> Result<Option<(usize, usize)>> {
    let event = index_of(waiter.id)
        .and_then(|index| table.get(index))
        .filter(|event| event.used && event.serial == waiter.serial)
        .ok_or(Error::InvalidArgument)?;

    if !waiter.activated {
        return Ok(None);
    }

    match event.event_type {
        EVENT_MEMORY => {
            out[..EXCEPTION_DATA_BYTES].copy_from_slice(&event.data);
            Ok(Some((field::NOT_PRESENT, EXCEPTION_DATA_BYTES)))
        }
        EVENT_HW_EXCEPTION => {
            const HW_EXCEPTION_BYTES: usize = 16;
            out[..HW_EXCEPTION_BYTES].copy_from_slice(&event.data[..HW_EXCEPTION_BYTES]);
            Ok(Some((field::RESET_TYPE, HW_EXCEPTION_BYTES)))
        }
        EVENT_SIGNAL if waiter.age_enabled => {
            out[..8].copy_from_slice(&event.age.to_le_bytes());
            Ok(Some((field::LAST_EVENT_AGE, 8)))
        }
        _ => Ok(None),
    }
}

/// struct kfd_hsa_memory_exception_data for a GPU page fault (kfd_signal_vm_fault_event
/// without the debugger's fields): not present or read only, the VA, the GPU id.
pub fn memory_exception(va: u64, gpu_id: u32, not_present: bool, read_only: bool) -> [u8; EXCEPTION_DATA_BYTES] {
    let mut data = [0u8; EXCEPTION_DATA_BYTES];

    data[field::NOT_PRESENT..field::NOT_PRESENT + 4].copy_from_slice(&(not_present as u32).to_le_bytes());
    data[field::READ_ONLY..field::READ_ONLY + 4].copy_from_slice(&(read_only as u32).to_le_bytes());
    data[field::VA..field::VA + 8].copy_from_slice(&va.to_le_bytes());
    data[field::MEMORY_GPU_ID..field::MEMORY_GPU_ID + 4].copy_from_slice(&gpu_id.to_le_bytes());
    data
}

/// KFD_HW_EXCEPTION_WHOLE_GPU_RESET with KFD_HW_EXCEPTION_GPU_HANG (kfd_signal_reset_event).
pub fn hw_exception(gpu_id: u32, memory_lost: bool) -> [u8; EXCEPTION_DATA_BYTES] {
    const WHOLE_GPU_RESET: u32 = 0;
    const GPU_HANG: u32 = 0;
    let mut data = [0u8; EXCEPTION_DATA_BYTES];

    data[field::RESET_TYPE..field::RESET_TYPE + 4].copy_from_slice(&WHOLE_GPU_RESET.to_le_bytes());
    data[field::RESET_CAUSE..field::RESET_CAUSE + 4].copy_from_slice(&GPU_HANG.to_le_bytes());
    data[field::MEMORY_LOST..field::MEMORY_LOST + 4].copy_from_slice(&(memory_lost as u32).to_le_bytes());
    data[field::HW_GPU_ID..field::HW_GPU_ID + 4].copy_from_slice(&gpu_id.to_le_bytes());
    data
}

/// One event as a checkpoint records it: (id, event).
pub fn checkpointed(table: &[Event]) -> impl Iterator<Item = (u32, &Event)> + '_ {
    // Entry 0 is the reserved id, never a user's event.
    table.iter().enumerate().skip(1).filter(|(_, event)| event.used).map(|(index, event)| (id_of(index), event))
}
