//! Module: slate_xtx::reserve::ledger
//! Purpose: the protected VRAM ledger: the reserved VRAM minimum (the kernel floor plus
//! the desktop's share) and every application reservation, each counted once, with the
//! admission check over them.
//! Created: 2026-12-09
//! Architecture: the memory manager owns one Ledger under the memory lock. Files map to
//! clients by process (tgid); a client is a desktop client while it holds DRM master or
//! after it registered as one. Placement asks may_place before using VRAM and eviction
//! asks is_protected for each victim; the reserve ioctl and sysfs change the floors.

use core::ops::DerefMut;

use crate::error::{Error, Result};
use crate::memory::bridge::MemoryBridge;
use crate::memory::layout::KernelVram;
use crate::memory::vram::{VM_RESERVED_VRAM, VRAM_PAGE_SHIFT};
use crate::owners::{BridgeObject, OwnerKind};

/// Display pipes of DCN 3.2 on Navi 31; each may scan out one surface.
pub const DISPLAY_PIPES: u64 = 4;

/// Block size the scanout window is aligned to (the VRAM manager's 2 MiB blocks).
pub const WINDOW_ALIGN: u64 = 2 << 20;

/// One 3840x2160 surface at 4 bytes per pixel, rounded up to the window alignment.
pub const SCANOUT_SURFACE_BYTES: u64 = (3840 * 2160 * 4u64).next_multiple_of(WINDOW_ALIGN);

/// Sized so every pipe can re-pin one 4K surface after a reset or under VRAM pressure (RS02).
pub const SCANOUT_WINDOW_BYTES: u64 = DISPLAY_PIPES * SCANOUT_SURFACE_BYTES;

/// The whole floor stays under 1/16 of VRAM; smaller SKUs shrink the window first.
pub const FLOOR_MAX_DIVISOR: u64 = 16;

/// The kernel VRAM floor of one device, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelFloor {
    /// The VGA area at the bottom and the firmware region at the top.
    pub firmware: u64,
    /// GART table, PSP, TMR, rings, MQDs, IH, writeback and the IB pool.
    pub kernel_ranges: u64,
    /// [start, end) of the scanout re-pin window, byte offsets in VRAM.
    pub window_start: u64,
    pub window_end: u64,
    /// Headroom kept for page tables (VM_RESERVED_VRAM).
    pub headroom: u64,
    /// True when the window had to shrink to keep the floor under its cap.
    pub shrunk: bool,
}

impl KernelFloor {
    pub fn window(&self) -> u64 {
        self.window_end - self.window_start
    }

    /// The floor the ledger counts: everything user buffers can never have.
    pub fn total(&self) -> u64 {
        self.firmware + self.kernel_ranges + self.window() + self.headroom
    }

    /// Sizes the floor from the probe layout of vram_bytes of VRAM. The window sits
    /// just above the VGA area, below the kernel ranges, so it stays CPU visible.
    pub fn plan(layout: &KernelVram, vram_bytes: u64) -> Result<KernelFloor> {
        let [(_, bottom), (next, top), (firmware_start, end)] = layout.taken_ranges();
        let firmware = bottom + (end - firmware_start);
        let kernel_ranges = top - next;
        let fixed = firmware + kernel_ranges + VM_RESERVED_VRAM;
        let window_start = bottom.next_multiple_of(WINDOW_ALIGN);
        let cap = vram_bytes / FLOOR_MAX_DIVISOR;

        let room = next.saturating_sub(window_start) & !(WINDOW_ALIGN - 1);
        let wanted = SCANOUT_WINDOW_BYTES.min(cap.saturating_sub(fixed) & !(WINDOW_ALIGN - 1));
        let window = wanted.max(SCANOUT_SURFACE_BYTES);

        if window > room {
            return Err(Error::OutOfMemory);
        }

        Ok(KernelFloor {
            firmware,
            kernel_ranges,
            window_start,
            window_end: window_start + window,
            headroom: VM_RESERVED_VRAM,
            shrunk: window < SCANOUT_WINDOW_BYTES,
        })
    }
}

/// VRAM bytes charged to the dmem cgroup of the task that placed the buffer.
#[derive(Debug)]
pub struct DmemCharge {
    object: BridgeObject,
}

impl DmemCharge {
    /// Charges bytes; None when the kernel has no dmem controller.
    pub fn charge<B: MemoryBridge>(bridge: &mut B, bytes: u64) -> Result<Option<DmemCharge>> {
        let handle = match bridge.dmem_charge(bytes)? {
            Some(handle) => handle,
            None => return Ok(None),
        };
        let release = bridge.release_fn();

        Ok(Some(DmemCharge { object: BridgeObject::adopt(OwnerKind::DmemCharge, handle, release) }))
    }

    /// True while the charged cgroup is under its effective dmem.min or dmem.low.
    pub fn protected<B: MemoryBridge>(&self, bridge: &mut B) -> bool {
        bridge.dmem_protected(self.object.handle())
    }
}

/// The reserved VRAM minimum (reserved_vram_mb): VRAM ordinary applications never get.
/// It includes the kernel floor; the rest is the desktop floor. The user asked for
/// 2 GiB by default and never less than 512 MiB (2026-12-09).
pub const DEFAULT_RESERVED_VRAM_MB: u64 = 2048;
pub const MIN_RESERVED_VRAM_MB: u64 = 512;

/// Bytes per MiB, for the parameters and sysfs values.
pub const MIB: u64 = 1 << 20;

/// Clients one device tracks: one per process with an open file, so the file table
/// size bounds it (memory::manager::FILE_CAPACITY).
pub const CLIENT_CAPACITY: usize = 256;
const SET_WORDS: usize = CLIENT_CAPACITY / 64;

/// The clients protected at one moment, taken once per eviction so the victim scan
/// does not recompute the desktop total for every buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProtectedSet {
    words: [u64; SET_WORDS],
}

impl ProtectedSet {
    pub fn contains(&self, id: Option<ClientId>) -> bool {
        match id {
            Some(id) if id.index() < CLIENT_CAPACITY => self.words[id.index() / 64] & (1 << (id.index() % 64)) != 0,
            _ => false,
        }
    }

    fn insert(&mut self, index: usize) {
        self.words[index / 64] |= 1 << (index % 64);
    }
}

/// A client: the process behind one or more open files. Index plus one is stored in
/// buffer records, so zero means "no client" (kernel and imported buffers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ClientId(pub u16);

impl ClientId {
    pub const fn to_raw(self) -> u16 {
        self.0 + 1
    }

    pub const fn from_raw(raw: u16) -> Option<ClientId> {
        match raw {
            0 => None,
            _ => Some(ClientId(raw - 1)),
        }
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// One client's entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Client {
    pub in_use: bool,
    /// The thread-group id of the process that opened the files.
    pub key: u64,
    pub files: u32,
    /// Files of this client that hold DRM master (the compositor).
    pub masters: u32,
    /// Set by the reserve ioctl's desktop registration.
    pub desktop_registered: bool,
    /// The application reservation in pages; 0 for none.
    pub reserved_pages: u64,
    /// VRAM pages of buffers this client created, wherever they were placed from.
    pub vram_pages: u64,
}

impl Client {
    pub fn is_desktop(&self) -> bool {
        self.masters > 0 || self.desktop_registered
    }
}

/// The ledger's totals, as sysfs and the reserve ioctl report them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerTotals {
    pub vram_bytes: u64,
    pub kernel_floor: u64,
    /// The reserved VRAM minimum, and the part of it above the kernel floor.
    pub reserved_vram: u64,
    pub desktop_floor: u64,
    /// Sum of application reservations.
    pub app_reserved: u64,
    /// The larger of reserved_vram and kernel_floor, plus app_reserved: the figure
    /// admission checks.
    pub protected_total: u64,
    /// Protection not yet backed by the protected clients' own buffers; ordinary
    /// allocations may not use it.
    pub protected_unused: u64,
    pub desktop_clients: u32,
    pub app_clients: u32,
    pub desktop_used: u64,
}

/// The ledger of one device over caller storage.
pub struct Ledger<C: DerefMut<Target = [Client]>> {
    clients: C,
    vram_bytes: u64,
    kernel_floor: u64,
    reserved_vram: u64,
    app_reserved_pages: u64,
    /// VRAM pages of buffers a desktop client holds and another client created.
    shared_pages: u64,
}

fn pages_of(bytes: u64) -> u64 {
    bytes.div_ceil(1 << VRAM_PAGE_SHIFT)
}

impl<C: DerefMut<Target = [Client]>> Ledger<C> {
    /// A ledger for vram_bytes of VRAM. A reserved minimum larger than VRAM is refused
    /// with NoSpace, as any later change would be.
    pub fn new(mut clients: C, vram_bytes: u64, kernel_floor: u64, reserved_vram: u64) -> Result<Ledger<C>> {
        if clients.is_empty() || clients.len() > CLIENT_CAPACITY {
            return Err(Error::InvalidArgument);
        }

        for client in clients.iter_mut() {
            *client = Client::default();
        }

        let ledger = Ledger { clients, vram_bytes, kernel_floor, reserved_vram: 0, app_reserved_pages: 0, shared_pages: 0 };
        ledger.admit(kernel_floor, reserved_vram, 0)?;

        Ok(Ledger { reserved_vram: pages_of(reserved_vram) << VRAM_PAGE_SHIFT, ..ledger })
    }

    /// The admission rule (RS05): the reserved minimum (never less than the kernel
    /// floor) and every application reservation together must fit in VRAM.
    fn admit(&self, kernel_floor: u64, reserved_vram: u64, app_reserved: u64) -> Result<()> {
        let total = kernel_floor.max(reserved_vram).checked_add(app_reserved);

        match total {
            Some(total) if total <= self.vram_bytes => Ok(()),
            _ => Err(Error::NoSpace),
        }
    }

    fn app_reserved(&self) -> u64 {
        self.app_reserved_pages << VRAM_PAGE_SHIFT
    }

    /// Changes the kernel floor (scanout re-pinning grows it at probe); admitted like
    /// any other change.
    pub fn set_kernel_floor(&mut self, bytes: u64) -> Result<()> {
        self.admit(bytes, self.reserved_vram, self.app_reserved())?;
        self.kernel_floor = bytes;

        Ok(())
    }

    /// Changes the reserved VRAM minimum; below MIN_RESERVED_VRAM_MB is InvalidArgument.
    /// Nothing moves: a smaller minimum only lets ordinary allocations use more, a
    /// larger one is kept free from the next placement on.
    pub fn set_reserved_vram(&mut self, bytes: u64) -> Result<()> {
        if bytes < MIN_RESERVED_VRAM_MB * MIB {
            return Err(Error::InvalidArgument);
        }

        let bytes = pages_of(bytes) << VRAM_PAGE_SHIFT;

        self.admit(self.kernel_floor, bytes, self.app_reserved())?;
        self.reserved_vram = bytes;

        Ok(())
    }

    /// The desktop budget is now in GTT. Scanout, page tables and firmware
    /// still need their local floor. Reducing the reserve always fits.
    pub(crate) fn use_kernel_floor(&mut self) {
        self.reserved_vram = self.kernel_floor;
    }

    /// The part of the reserved minimum above the kernel floor, kept for the desktop.
    pub fn desktop_floor(&self) -> u64 {
        self.reserved_vram.saturating_sub(self.kernel_floor)
    }

    /// Sets a client's application reservation, replacing its previous one, so a
    /// client is counted once however often it asks (RS04). Zero clears it.
    pub fn reserve(&mut self, id: ClientId, bytes: u64) -> Result<()> {
        let pages = pages_of(bytes);
        let old = self.client(id)?.reserved_pages;
        let total = self.app_reserved_pages - old + pages;

        self.admit(self.kernel_floor, self.reserved_vram, total << VRAM_PAGE_SHIFT)?;
        self.clients[id.index()].reserved_pages = pages;
        self.app_reserved_pages = total;

        Ok(())
    }

    fn client(&self, id: ClientId) -> Result<&Client> {
        self.clients.get(id.index()).filter(|client| client.in_use).ok_or(Error::NoEntry)
    }

    /// The entry of a live client.
    pub fn get(&self, id: ClientId) -> Option<&Client> {
        self.client(id).ok()
    }

    /// Counts a newly opened file of process key; returns its client.
    pub fn client_open(&mut self, key: u64) -> Result<ClientId> {
        let found = self.clients.iter().position(|client| client.in_use && client.key == key);
        let index = match found {
            Some(index) => index,
            None => {
                let index = self.clients.iter().position(|client| !client.in_use).ok_or(Error::OutOfMemory)?;
                self.clients[index] = Client { in_use: true, key, ..Client::default() };
                index
            }
        };

        self.clients[index].files += 1;

        Ok(ClientId(index as u16))
    }

    /// Counts a closed file. The client's last file releases its reservation; its
    /// buffers may outlive it (shared ones), so their pages are no longer protected.
    pub fn client_close(&mut self, id: ClientId) {
        let index = id.index();

        if self.client(id).is_err() {
            return;
        }

        self.clients[index].files -= 1;

        if self.clients[index].files == 0 {
            self.app_reserved_pages -= self.clients[index].reserved_pages;
            self.clients[index] = Client::default();
        }
    }

    /// A file of the client became DRM master (on) or dropped it (off).
    pub fn set_master(&mut self, id: ClientId, on: bool) {
        if let Some(client) = self.clients.get_mut(id.index()).filter(|client| client.in_use) {
            if on {
                client.masters += 1;
            } else {
                client.masters = client.masters.saturating_sub(1);
            }
        }
    }

    /// Marks a client as a desktop client until its last file closes.
    pub fn register_desktop(&mut self, id: ClientId) -> Result<()> {
        self.client(id)?;
        self.clients[id.index()].desktop_registered = true;

        Ok(())
    }

    /// Adds pages placed in VRAM for a client's buffer.
    pub fn charge(&mut self, id: Option<ClientId>, pages: u64) {
        if let Some(client) = id.and_then(|id| self.clients.get_mut(id.index())).filter(|client| client.in_use) {
            client.vram_pages += pages;
        }
    }

    /// Removes pages a client's buffer gave back.
    pub fn uncharge(&mut self, id: Option<ClientId>, pages: u64) {
        if let Some(client) = id.and_then(|id| self.clients.get_mut(id.index())).filter(|client| client.in_use) {
            client.vram_pages = client.vram_pages.saturating_sub(pages);
        }
    }

    /// True for a live desktop client.
    pub fn is_desktop(&self, id: Option<ClientId>) -> bool {
        id.and_then(|id| self.get(id)).is_some_and(|client| client.is_desktop())
    }

    /// True when pid belongs to a live desktop client (DRM master or registered desktop).
    pub fn is_desktop_pid(&self, pid: u64) -> bool {
        pid != 0 && self.clients.iter().any(|client| client.in_use && client.key == pid && client.is_desktop())
    }

    /// Adds VRAM pages of a buffer another client created and a desktop client holds.
    pub fn charge_shared(&mut self, pages: u64) {
        self.shared_pages += pages;
    }

    pub fn uncharge_shared(&mut self, pages: u64) {
        self.shared_pages = self.shared_pages.saturating_sub(pages);
    }

    /// True when the buffers the desktop holds are protected: with the desktop clients'
    /// own buffers they fit the desktop floor. The desktop's own buffers come first, so
    /// windows beyond the floor never cost the display server its protection.
    pub fn shared_protected(&self) -> bool {
        let floor = self.desktop_floor_pages();
        floor > 0 && self.desktop_usage().1 + self.shared_pages <= floor
    }

    fn desktop_usage(&self) -> (u32, u64) {
        self.clients
            .iter()
            .filter(|client| client.in_use && client.is_desktop())
            .fold((0, 0), |(count, pages), client| (count + 1, pages + client.vram_pages))
    }

    fn desktop_floor_pages(&self) -> u64 {
        self.desktop_floor() >> VRAM_PAGE_SHIFT
    }

    /// True when a client's buffers are protected (dmem.min semantics): the desktop
    /// clients together use no more than the desktop floor, or the client uses no more
    /// than its own reservation. A client over its protection is ordinary.
    pub fn is_protected(&self, id: Option<ClientId>) -> bool {
        let client = match id.and_then(|id| self.get(id)) {
            Some(client) => *client,
            None => return false,
        };

        let floor = self.desktop_floor_pages();
        if client.is_desktop() && floor > 0 && self.desktop_usage().1 <= floor {
            return true;
        }

        client.reserved_pages > 0 && client.vram_pages <= client.reserved_pages
    }

    /// Every protected client for the victim scan. A reservation protects its client
    /// while it exists, even once VRAM use runs over it (dmem.min semantics): the
    /// excess goes first, the minimum last. is_protected keeps the within-reservation
    /// rule for promotion and telemetry.
    pub fn protected_set(&self) -> ProtectedSet {
        let floor = self.desktop_floor_pages();
        let desktop_within = floor > 0 && self.desktop_usage().1 <= floor;
        let mut set = ProtectedSet::default();

        for (index, client) in self.clients.iter().enumerate().filter(|(_, client)| client.in_use) {
            if client.reserved_pages > 0 || (client.is_desktop() && desktop_within) {
                set.insert(index);
            }
        }

        set
    }

    /// The protected clients whose VRAM use is over their protection. Their buffers
    /// are victims only after every unprotected and within-reservation one is gone.
    pub fn over_set(&self) -> ProtectedSet {
        let mut set = ProtectedSet::default();

        for (index, client) in self.clients.iter().enumerate().filter(|(_, client)| client.in_use) {
            if client.reserved_pages > 0 && client.vram_pages > client.reserved_pages {
                set.insert(index);
            }
        }

        set
    }

    /// Protection no buffer backs yet, in pages, and the part of it that belongs to id.
    /// The desktop floor is held back always, compositor or not, so the desktop and the
    /// driver keep room even before a compositor is recognised.
    /// shared: the buffer is one the desktop holds, so the desktop floor is its own too.
    fn unused_protection(&self, id: Option<ClientId>, shared: bool) -> (u64, u64) {
        let desktop_unused =
            self.desktop_floor_pages().saturating_sub(self.desktop_usage().1 + self.shared_pages);
        let mut total = desktop_unused;
        let mut own = if shared { desktop_unused } else { 0 };

        for (index, client) in self.clients.iter().enumerate() {
            if !client.in_use {
                continue;
            }

            let unused = client.reserved_pages.saturating_sub(client.vram_pages);
            total += unused;

            if id.is_some_and(|id| id.index() == index) {
                own += unused + if client.is_desktop() && !shared { desktop_unused } else { 0 };
            }
        }

        (total, own)
    }

    /// Space actually available to an ordinary client without displacing other buffers.
    pub(crate) fn unprotected_pages(&self, free: u64) -> u64 {
        free.saturating_sub(self.unused_protection(None, false).0)
    }

    /// Maximum single allocation under the same limits enforced by may_place.
    /// Own protection is only the still-unused portion of this client's grant.
    pub(crate) fn available_pages(&self, id: Option<ClientId>, free: u64) -> u64 {
        let (unused, own) = self.unused_protection(id, false);
        if free < unused { 0 } else { free - unused + own }
    }

    /// May a buffer of client id take pages of VRAM when free_pages are free? Other
    /// clients' unused protection is off limits; the client's own is not.
    pub fn may_place(&self, id: Option<ClientId>, shared: bool, pages: u64, free_pages: u64) -> bool {
        let (unused, own) = self.unused_protection(id, shared);
        let held_back = unused - own.min(pages).min(unused);

        free_pages >= held_back.saturating_add(pages)
    }

    pub fn totals(&self) -> LedgerTotals {
        let (desktop_clients, desktop_pages) = self.desktop_usage();
        let app_clients = self.clients.iter().filter(|client| client.in_use && client.reserved_pages > 0).count();

        LedgerTotals {
            vram_bytes: self.vram_bytes,
            kernel_floor: self.kernel_floor,
            reserved_vram: self.reserved_vram,
            desktop_floor: self.desktop_floor(),
            app_reserved: self.app_reserved(),
            protected_total: self.kernel_floor.max(self.reserved_vram) + self.app_reserved(),
            protected_unused: self.unused_protection(None, false).0 << VRAM_PAGE_SHIFT,
            desktop_clients,
            app_clients: app_clients as u32,
            desktop_used: (desktop_pages + self.shared_pages) << VRAM_PAGE_SHIFT,
        }
    }

    /// Live clients, for the sysfs client list.
    pub fn clients(&self) -> impl Iterator<Item = (ClientId, &Client)> {
        self.clients
            .iter()
            .enumerate()
            .filter(|(_, client)| client.in_use)
            .map(|(index, client)| (ClientId(index as u16), client))
    }
}
