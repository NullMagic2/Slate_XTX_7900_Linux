//! Module: slate_xtx::reserve::protect
//! Purpose: the memory manager's reserve rules: clients per file, VRAM charged to
//! clients, the scanout window, which buffers eviction may take, and the CS move budget.
//! Created: 2026-12-09
//! Ported from: amdgpu_cs.c amdgpu_cs_bo_validate (preferred versus allowed domains by
//! the move threshold) and ttm_bo.c ttm_bo_evict_first with dmem protection, 7.4-rc6.
//! Architecture: an impl block on MemoryManager that placement.rs and evict.rs call at
//! fixed points; it owns no locking. The kernel layer calls the client and scanout
//! entry points from file open, DRM master changes, the reserve ioctl and display.

use crate::error::{Error, Result};
use crate::memory::bo::{BoId, BoState, Domain, DOMAIN_VRAM};
use crate::memory::bridge::MemoryBridge;
use crate::memory::extents::Chain;
use crate::memory::fences::FenceOps;
use crate::memory::manager::{MemoryManager, MemoryStorage, MoveMode};
use crate::memory::vram::{VM_RESERVED_VRAM, VRAM_PAGE_SHIFT};
use crate::reserve::ledger::{ClientId, DmemCharge, KernelFloor, LedgerTotals, ProtectedSet};
use crate::reserve::pressure::{low_watermark, Throttle};
use crate::uapi::file::FileId;

/// Copies on the copy engine, on the background entity while the restore work moves.
pub(crate) fn engine_copy<B: MemoryBridge>(
    bridge: &mut B,
    background: bool,
    source: u64,
    destination: u64,
    bytes: u64,
) -> Result<crate::submit::fence::FenceRef> {
    if background {
        bridge.engine_copy_background(source, destination, bytes)
    } else {
        bridge.engine_copy(source, destination, bytes)
    }
}

/// What a victim scan may take, decided once per eviction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VictimFilter {
    protected: ProtectedSet,
    /// Protected clients over their reservation: their buffers go last, after every
    /// unprotected and within-reservation one, so the reserved minimum survives.
    over: ProtectedSet,
    /// Buffers the desktop holds are protected (they fit the desktop floor).
    shared: bool,
    requester: Option<ClientId>,
    now_ns: u64,
}

impl<S: MemoryStorage> MemoryManager<S> {
    // ---- clients

    /// Ties an open file to the client of process key (its tgid).
    pub fn attach_client(&mut self, file: FileId, key: u64) -> Result<ClientId> {
        self.file(file)?;

        let client = self.ledger.client_open(key)?;
        self.files[file.index()].client = client.to_raw();

        Ok(client)
    }

    /// Drops a closing file from its client; called by file_close.
    pub(crate) fn detach_client(&mut self, file: FileId) {
        let raw = match self.files.get(file.index()) {
            Some(record) => record.client,
            None => return,
        };

        if let Some(client) = ClientId::from_raw(raw) {
            self.ledger.client_close(client);
            if self.ledger.get(client).is_none() {
                // A dma-buf may outlive the last file. Clear both references before
                // the ledger can reuse this slot for an unrelated process.
                for slot in 0..self.bos.len() {
                    let record = &mut self.bos[slot];
                    if record.client == raw {
                        record.client = 0;
                        record.restore_in_owner = false;
                    }
                    if record.holder == raw {
                        record.holder = 0;
                    }
                    if record.holder != 0 || record.shared_charged {
                        self.sync_shared(slot);
                    }
                }
            }
        }

        if let Some(record) = self.files.get_mut(file.index()) {
            record.client = 0;
        }
    }

    /// The live client of process key (tgid), for restores in the owner's context.
    pub fn client_of_process(&self, key: u64) -> Option<ClientId> {
        self.ledger.clients().find(|(_, client)| client.key == key).map(|(id, _)| id)
    }

    /// The client of an open file.
    pub fn client_of(&self, file: FileId) -> Result<ClientId> {
        ClientId::from_raw(self.file(file)?.client).ok_or(Error::NoEntry)
    }

    /// A deferred VM teardown may keep a ledger reference after the file
    /// closed. Only open files keep the display owner's identity live.
    pub fn closes_last_process_file(&self, file: FileId, key: u64) -> bool {
        let Ok(id) = self.client_of(file) else { return false };
        self.ledger.get(id).is_some_and(|client| client.key == key)
            && !self.files.iter().enumerate().any(|(index, other)| {
                index != file.index() && other.open && other.client == id.to_raw()
            })
    }

    /// A file took (on) or dropped DRM master: its client counts as desktop meanwhile.
    pub fn set_master(&mut self, file: FileId, on: bool) -> Result<()> {
        let client = self.client_of(file)?;
        self.ledger.set_master(client, on);
        self.resync_shared();

        Ok(())
    }

    /// Registers the file's client as a desktop client (reserve ioctl).
    pub fn register_desktop(&mut self, file: FileId) -> Result<()> {
        let client = self.client_of(file)?;
        self.ledger.register_desktop(client)?;
        self.resync_shared();

        Ok(())
    }

    /// Registers the client of process key as a desktop client: the process drives the
    /// display, whoever opened the display file for it (a session manager such as logind
    /// opens the device and hands the file over). False when the process has no client.
    pub fn register_desktop_process(&mut self, key: u64) -> bool {
        let client = match self.client_of_process(key) {
            Some(client) => client,
            None => return false,
        };

        if !self.ledger.is_desktop(Some(client)) || self.ledger.get(client).is_some_and(|c| !c.desktop_registered) {
            let _ = self.ledger.register_desktop(client);
            self.resync_shared();
        }

        true
    }

    // ---- buffers the desktop holds

    /// A file got a handle to a buffer (drm_gem_object_funcs.open). A handle in a client
    /// other than the creator makes that client the buffer's holder; a desktop client
    /// displaces an ordinary one. Every window a display server shows reaches it this
    /// way, under any toolkit, so those buffers share the desktop floor's protection.
    pub fn gem_opened(&mut self, file: FileId, id: BoId) {
        let client = match self.file(file) {
            Ok(record) => record.client,
            Err(_) => return,
        };
        let desktop = self.ledger.is_desktop(ClientId::from_raw(client));
        let slot = id.slot as usize;

        match self.record(id) {
            Ok(record) if client != 0 && client != record.client => {
                let held = self.ledger.is_desktop(ClientId::from_raw(record.holder));

                if record.holder == 0 || (desktop && !held) {
                    self.bos[slot].holder = client;
                    self.sync_shared(slot);
                }
            }
            _ => {}
        }
    }

    /// The handle of a file's client is gone (called by gem_closed).
    pub(crate) fn handle_closed(&mut self, file: FileId, id: BoId) {
        let client = self.file(file).map(|record| record.client).unwrap_or(0);
        let slot = id.slot as usize;

        if client != 0 && self.record(id).is_ok_and(|record| record.holder == client) {
            self.bos[slot].holder = 0;
            self.sync_shared(slot);
        }
    }

    /// True for a buffer a desktop client holds and an ordinary client created.
    fn desktop_held(&self, slot: usize) -> bool {
        let record = &self.bos[slot];

        record.holder != 0
            && self.ledger.is_desktop(ClientId::from_raw(record.holder))
            && !self.ledger.is_desktop(ClientId::from_raw(record.client))
    }

    /// Brings one record's share of the ledger's shared desktop pages up to date.
    fn sync_shared(&mut self, slot: usize) {
        let pages = self.bos[slot].vram.pages();
        let want = pages != 0 && self.bos[slot].state != BoState::Free && self.desktop_held(slot);

        if want != self.bos[slot].shared_charged {
            if want {
                self.ledger.charge_shared(pages);
            } else {
                self.ledger.uncharge_shared(pages);
            }

            self.bos[slot].shared_charged = want;
        }
    }

    /// A client became or stopped being a desktop client: every record is brought up
    /// to date. Rare (compositor start, VT switch, a file closing).
    fn resync_shared(&mut self) {
        for slot in 0..self.bos.len() {
            if self.bos[slot].holder != 0 || self.bos[slot].shared_charged {
                self.sync_shared(slot);
            }
        }
    }

    /// Sets the file's client's application reservation (reserve ioctl); NoSpace when
    /// admission refuses. Nothing moves either way.
    pub fn reserve_vram(&mut self, file: FileId, bytes: u64) -> Result<()> {
        let client = self.client_of(file)?;
        self.ledger.reserve(client, bytes)
    }

    /// Changes the reserved VRAM minimum (sysfs or reserve ioctl): InvalidArgument
    /// below 512 MiB, NoSpace when admission refuses.
    pub fn set_reserved_vram(&mut self, bytes: u64) -> Result<()> {
        self.ledger.set_reserved_vram(bytes)?;
        self.gtt.set_shared_gui(0)
    }

    /// Switch budgets under the memory lock. Validate first, so a refused
    /// change leaves both the earlier budget and every live mapping intact.
    pub fn set_shared_gui(&mut self, bytes: u64) -> Result<()> {
        use super::ledger::{MIB, MIN_RESERVED_VRAM_MB};
        if !(MIN_RESERVED_VRAM_MB * MIB..=8192 * MIB).contains(&bytes) || !bytes.is_multiple_of(MIB) {
            return Err(Error::InvalidArgument);
        }
        self.gtt.set_shared_gui(bytes >> VRAM_PAGE_SHIFT)?;
        self.ledger.use_kernel_floor();
        Ok(())
    }

    /// The ledger's totals and the reservation of one file's client (0 without one).
    pub fn reserve_totals(&self, file: Option<FileId>) -> (LedgerTotals, u64) {
        let own = file
            .and_then(|file| self.client_of(file).ok())
            .and_then(|client| self.ledger.get(client))
            .map(|client| client.reserved_pages << VRAM_PAGE_SHIFT)
            .unwrap_or(0);

        (self.ledger.totals(), own)
    }

    /// Pages of a client's live buffers that prefer VRAM but sit in system memory, and
    /// the part of those the restore work will bring back.
    pub fn outside_vram_pages(&self, client: ClientId) -> (u64, u64) {
        let raw = client.to_raw();

        self.bos
            .iter()
            .filter(|record| {
                record.state == BoState::Live
                    && record.client == raw
                    && record.preferred & DOMAIN_VRAM != 0
                    && record.domain != Domain::Vram
            })
            .fold((0, 0), |(outside, waiting), record| {
                let pages = record.pages_count();
                (outside + pages, waiting + if record.evicted { pages } else { 0 })
            })
    }

    pub fn ledger(&self) -> &crate::reserve::ledger::Ledger<S::Clients> {
        &self.ledger
    }

    pub fn throttle(&self) -> &Throttle {
        &self.throttle
    }

    pub fn floor(&self) -> &KernelFloor {
        &self.floor
    }

    /// The client the next created buffer belongs to.
    pub(crate) fn creating_client(&self, file: FileId) -> u16 {
        self.file(file).map(|record| record.client).unwrap_or(0)
    }

    // ---- VRAM accounting

    fn window_pages(&self) -> (u64, u64) {
        (self.floor.window_start >> VRAM_PAGE_SHIFT, self.floor.window_end >> VRAM_PAGE_SHIFT)
    }

    fn in_window(&self, chain: &Chain) -> bool {
        let (start, end) = self.window_pages();

        match self.vram.extents().first(chain) {
            Some((first, _)) => first >= start && first < end,
            None => false,
        }
    }

    /// Page bounds of a VRAM request: ordinary buffers stay above the scanout window; a
    /// buffer being pinned for scanout may use all of VRAM, the window included.
    pub(crate) fn vram_bounds(&self, scanout: bool, mode: MoveMode, low: u64, high: u64) -> (u64, u64) {
        let (start, end) = self.window_pages();

        if scanout && mode.scanout {
            (start, high)
        } else {
            (low.max(end), high)
        }
    }

    /// Free VRAM ordinary buffers may use: everything but the unused scanout window.
    pub fn ordinary_free_pages(&self) -> u64 {
        let (start, end) = self.window_pages();
        let window_free = (end - start).saturating_sub(self.scanout_pages);

        self.vram.free_pages().saturating_sub(window_free)
    }

    /// Dynamic VRAM headroom kept free from unprotected non-desktop allocations on
    /// real GPUs (1/64 of VRAM, capped at 256 MiB; 0 on small <1 GiB test models) so
    /// desktop surfaces, scanout, and page tables never starve even in shared mode.
    pub(crate) fn vram_safety_pages(&self) -> u64 {
        const MIN_REAL_GPU_BYTES: u64 = 1 << 30;
        const MAX_SAFETY_BYTES: u64 = 256 << 20;
        let total = self.vram.total_pages() << VRAM_PAGE_SHIFT;
        if total < MIN_REAL_GPU_BYTES {
            0
        } else {
            (total / 64).min(MAX_SAFETY_BYTES) >> VRAM_PAGE_SHIFT
        }
    }

    /// Upper bound even if every ordinary allocation were evictable. A buffer
    /// larger than this must fail or fall back without displacing live clients.
    pub(crate) fn fits_after_eviction(&self, id: BoId, mode: MoveMode) -> bool {
        let record = &self.bos[id.slot as usize];
        if record.scanout && mode.scanout {
            return true;
        }
        let safety = if !self.desktop_buffer(id) && !self.vram_protected(id) {
            self.vram_safety_pages()
        } else {
            0
        };
        let capacity = self.vram.total_pages()
            .saturating_sub(self.vram.reserved_pages())
            .saturating_sub(((self.floor.window() + VM_RESERVED_VRAM) >> VRAM_PAGE_SHIFT) + safety);
        self.ledger.may_place(
            ClientId::from_raw(record.client),
            self.desktop_held(id.slot as usize),
            record.pages_count(),
            capacity,
        )
    }

    /// The ledger's admission for a VRAM placement: other clients' unused protection
    /// is off limits (OutOfMemory, so placement evicts or falls back), then the dmem
    /// cgroup is charged (NoSpace at its dmem.max, so placement falls back).
    pub(crate) fn admit_vram<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        id: BoId,
        pages: u64,
        mode: MoveMode,
    ) -> Result<Option<DmemCharge>> {
        let record = &self.bos[id.slot as usize];
        let client = ClientId::from_raw(record.client);

        // Ordinary buffers leave the page-table headroom, safety headroom, and scanout
        // window alone; the VRAM manager's own check counts the free window as room.
        if !(record.scanout && mode.scanout) {
            let safety = if !self.desktop_buffer(id) && !self.vram_protected(id) {
                self.vram_safety_pages()
            } else {
                0
            };
            let free = self
                .ordinary_free_pages()
                .saturating_sub((VM_RESERVED_VRAM >> VRAM_PAGE_SHIFT) + safety);

            if !self.ledger.may_place(client, self.desktop_held(id.slot as usize), pages, free) {
                return Err(Error::OutOfMemory);
            }
        }

        DmemCharge::charge(bridge, pages << VRAM_PAGE_SHIFT).map_err(|_| Error::NoSpace)
    }

    /// Counts a record's new VRAM chain for its client and keeps its dmem charge.
    pub(crate) fn vram_attached(&mut self, id: BoId, charge: Option<DmemCharge>) {
        let slot = id.slot as usize;
        let pages = self.bos[slot].vram.pages();

        if self.in_window(&self.bos[slot].vram) {
            self.scanout_pages += pages;
        }

        self.ledger.charge(ClientId::from_raw(self.bos[slot].client), pages);
        self.bos[slot].dmem = charge;
        self.sync_shared(slot);
    }

    /// Uncounts a VRAM chain of id that is about to be freed.
    pub(crate) fn vram_detached(&mut self, id: BoId, chain: &Chain) {
        let pages = chain.pages();

        if self.in_window(chain) {
            self.scanout_pages -= pages;
        }

        let slot = id.slot as usize;

        // A VRAM-to-VRAM move retains one shared charge, including on rollback.
        if self.bos[slot].shared_charged && self.bos[slot].vram.is_empty() {
            self.ledger.uncharge_shared(pages);
            self.bos[slot].shared_charged = false;
        }

        self.ledger.uncharge(ClientId::from_raw(self.bos[slot].client), pages);
    }

    // ---- eviction

    pub fn set_desktop_gtt_reserve(&mut self, pages: u64) {
        self.gtt.reserve_desktop(pages);
    }

    pub(crate) fn desktop_allocation(&self, id: BoId, evicting: bool) -> bool {
        (!evicting || self.gtt.shared_gui_pages() != 0) && self.desktop_buffer(id)
    }

    /// In coordinated mode (iGPU + dGPU), keep CPU-accessible non-scanout desktop
    /// uploads in the protected shared GTT budget so dGPU VRAM stays free without
    /// forcing VRAM-only render targets, DCC/HTILE surfaces, or shaders into GTT.
    pub(crate) fn prefer_shared(&self, id: BoId) -> bool {
        use crate::memory::bo::{create, DOMAIN_GTT};
        let record = &self.bos[id.slot as usize];
        let shared = self.gtt.shared_gui_pages();
        shared != 0
            && record.allowed & DOMAIN_GTT != 0
            && record.preferred & DOMAIN_VRAM != 0
            && record.flags & create::CPU_ACCESS_REQUIRED != 0
            && record.flags & (create::ENCRYPTED | create::VRAM_CONTIGUOUS | create::DISCARDABLE) == 0
            && !record.scanout
            && !record.imported
            && self.desktop_buffer(id)
            && (record.domain == Domain::Gtt
                || self.gtt.desktop_used_pages().saturating_add(record.pages_count()) <= shared)
    }

    fn desktop_buffer(&self, id: BoId) -> bool {
        let slot = id.slot as usize;
        self.ledger.is_desktop(ClientId::from_raw(self.bos[slot].client)) || self.desktop_held(slot)
    }

    /// True when the buffer has a VRAM reservation (ledger minimum or shared desktop
    /// floor). Coordinated mode protects the desktop in GTT, not VRAM.
    pub(crate) fn vram_protected(&self, id: BoId) -> bool {
        let slot = id.slot as usize;
        let record = &self.bos[slot];
        self.ledger.is_protected(ClientId::from_raw(record.client))
            || (self.ledger.shared_protected() && record.shared_charged)
    }

    /// System pages for a buffer; an eviction the general allocator cannot serve takes
    /// cached bounce pages from the emergency pool instead (RS01).
    pub(crate) fn system_pages<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        id: BoId,
        pages: u64,
        cached: bool,
        evicting: bool,
    ) -> Result<crate::memory::bridge::SystemPages> {
        use crate::memory::bridge::SystemPages;

        let desktop = self.desktop_allocation(id, evicting);
        let prefer_contiguous = self.bos[id.slot as usize].alignment >= 65536 && pages >= 16;
        let result = if prefer_contiguous {
            crate::owners::require_admission()?;
            bridge
                .pages_alloc_contiguous(pages, cached, desktop)
                .map(|handle| SystemPages::adopt(bridge, handle, pages))
        } else if desktop {
            crate::owners::require_admission()?;
            bridge.desktop_pages_alloc(pages, cached).map(|handle| SystemPages::adopt(bridge, handle, pages))
        } else {
            SystemPages::alloc(bridge, pages, cached)
        };
        match result {
            Err(Error::OutOfMemory) if evicting && cached => {
                SystemPages::alloc_reserve(bridge, pages, crate::reserve::pool::ReserveUse::Bounce)
            }
            other => other,
        }
    }

    pub(crate) fn victim_filter<B: MemoryBridge>(&self, bridge: &mut B, keep: BoId) -> VictimFilter {
        let requester = self.bos.get(keep.slot as usize).and_then(|record| ClientId::from_raw(record.client));

        VictimFilter {
            protected: self.ledger.protected_set(),
            over: self.ledger.over_set(),
            shared: self.ledger.shared_protected(),
            requester,
            now_ns: bridge.now_ns(),
        }
    }

    /// May eviction take the buffer in slot for the requester? Not a protected
    /// client's buffer (ledger or dmem) unless it is the requester's own, not one that
    /// moved within the hold interval unless a required placement has no other choice.
    /// Buffers of clients over their reservation go in the last resort pass.
    pub(crate) fn may_evict<B: MemoryBridge>(
        &self,
        bridge: &mut B,
        slot: usize,
        filter: &VictimFilter,
        last_resort: bool,
        break_hold: bool,
    ) -> bool {
        let record = &self.bos[slot];
        let client = ClientId::from_raw(record.client);

        if !break_hold && self.throttle.recently_moved(record.moved_ns, filter.now_ns) {
            return false;
        }

        // A client can replace its own protected allocations, but even its own
        // mappings must stay put while a hardware user queue can access them.
        let own = client.is_some() && client == filter.requester;
        if !own && record.desktop_gtt && self.gtt.shared_gui_pages() != 0
            && self.gtt.desktop_used_pages() <= self.gtt.shared_gui_pages() && self.desktop_buffer(BoId {
                slot: slot as u32, generation: record.generation,
            }) {
            return false;
        }
        if !own && filter.protected.contains(client) && !(filter.over.contains(client) && last_resort) {
            return false;
        }
        if !own && ((filter.shared && record.shared_charged)
            || record.dmem.as_ref().is_some_and(|charge| charge.protected(bridge))) {
            return false;
        }

        true
    }

    /// Count every move, but only mark displaced VRAM for restoration. A later
    /// GTT eviction must preserve the original owner's dmem charge requirement.
    pub(crate) fn note_evicted<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId, from: Domain, charged: bool) {
        self.throttle.stats.evictions += 1;
        let record = &mut self.bos[id.slot as usize];
        record.moved_ns = bridge.now_ns();

        if from == Domain::Vram && matches!(record.domain, Domain::Gtt | Domain::Cpu)
            && record.preferred & DOMAIN_VRAM != 0
        {
            record.evicted = true;
            record.restore_in_owner = charged;
        }
    }

    /// Effective VRAM low watermark: in coordinated mode on large GPUs (>= 8 GiB),
    /// proactively engage pressure once free unprotected VRAM falls below 1/6 of VRAM
    /// (~4 GiB on 24 GiB) so ordinary graphics allocations spill to GTT and userspace
    /// offloads new apps to the iGPU before VRAM fragments under large compute models.
    pub(crate) fn pressure_low_watermark(&self) -> u64 {
        const COORDINATED_MIN_VRAM_BYTES: u64 = 8 << 30;
        let total = self.vram.total_pages() << VRAM_PAGE_SHIFT;
        let base = low_watermark(total);
        if self.gtt.shared_gui_pages() != 0 && total >= COORDINATED_MIN_VRAM_BYTES {
            base.max(total / 6)
        } else {
            base
        }
    }

    /// Matching high watermark before coordinated pressure clears (~6 GiB on 24 GiB).
    pub(crate) fn pressure_high_watermark(&self) -> u64 {
        const COORDINATED_MIN_VRAM_BYTES: u64 = 8 << 30;
        let total = self.vram.total_pages() << VRAM_PAGE_SHIFT;
        let base = crate::reserve::pressure::high_watermark(total);
        if self.gtt.shared_gui_pages() != 0 && total >= COORDINATED_MIN_VRAM_BYTES {
            base.max(total / 4)
        } else {
            base
        }
    }

    /// Check usable space after placement. A large request can miss VRAM
    /// even when there is plenty of room for other clients.
    pub(crate) fn note_vram_pressure<B: MemoryBridge>(&mut self, bridge: &mut B) -> bool {
        if self.promotion_space() > self.pressure_low_watermark() {
            return false;
        }
        self.throttle.note_pressure(bridge.now_ns());
        self.restore_armed = true;
        true
    }

    /// Records that every victim was protected or held, so the placement falls back.
    pub(crate) fn note_refused(&mut self) {
        self.throttle.stats.refused += 1;
    }

    /// Stamp hold time on any VRAM fallback and mark it evicted so CS validation
    /// does not thrash VRAM while pressure is active.
    pub(crate) fn note_created<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId) {
        let slot = id.slot as usize;
        if self.bos[slot].preferred & DOMAIN_VRAM != 0
            && self.bos[slot].domain != Domain::Vram
            && !self.prefer_shared(id)
        {
            self.bos[slot].moved_ns = bridge.now_ns();
            self.bos[slot].evicted = true;
            if self.note_vram_pressure(bridge) || self.throttle.under_pressure() {
                self.restore_armed = true;
            }
        }
    }

    // ---- CS move budget

    /// Protected space is not spare capacity for speculative promotions or background restores.
    pub(crate) fn promotion_space(&self) -> u64 {
        let free = self.ordinary_free_pages().saturating_sub(VM_RESERVED_VRAM >> VRAM_PAGE_SHIFT);
        self.ledger.unprotected_pages(free) << VRAM_PAGE_SHIFT
    }

    /// VRAM a new ordinary client can use without evicting existing allocations.
    /// Exclude scanout, page tables, unused grants and the allocation safety margin.
    pub fn launch_vram_bytes(&self) -> u64 {
        self.promotion_space().saturating_sub(self.vram_safety_pages() << VRAM_PAGE_SHIFT)
    }

    /// Opens a validation: the bytes this submission may move (RS07).
    pub(crate) fn begin_validate<B: MemoryBridge>(&mut self, bridge: &mut B) -> u64 {
        let now = bridge.now_ns();
        let total = self.vram.total_pages() << VRAM_PAGE_SHIFT;
        // Protected unused VRAM must not look like free headroom to the fast-fill rule.
        let free = self.ledger.unprotected_pages(self.ordinary_free_pages()) << VRAM_PAGE_SHIFT;
        let threshold = self.throttle.threshold(now, total, free);

        self.validate_limit = self.moved_bytes.saturating_add(threshold);
        self.moved_bytes
    }

    /// Closes a validation started when moved_bytes was start.
    pub(crate) fn end_validate(&mut self, start: u64) {
        self.throttle.report_moved(self.moved_bytes - start);
        self.validate_limit = u64::MAX;
    }

    /// True when validation should leave a buffer in its allowed domain instead of
    /// moving it to the preferred one: the budget is spent, VRAM is under shortage,
    /// or the buffer is held.
    pub(crate) fn hold_in_allowed<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId) -> bool {
        let record = &self.bos[id.slot as usize];
        // Avoid swapping an unprotected GTT buffer back while unprotected VRAM is
        // below the low watermark or cannot fit it without evicting live buffers.
        let free = self.promotion_space();
        let low = self.pressure_low_watermark();
        let unprotected_evicted = record.domain == Domain::Gtt && record.evicted && !self.vram_protected(id);
        let held = record.is_pinned()
            || (record.domain == Domain::Gtt && self.prefer_shared(id))
            || self.moved_bytes >= self.validate_limit
            || self.throttle.recently_moved(record.moved_ns, bridge.now_ns())
            || (unprotected_evicted
                && ((self.throttle.under_pressure() && free < low) || record.size > free));

        if held {
            self.throttle.stats.throttled += 1;
        }

        held
    }

    /// A move into VRAM finished: the hold time starts and the buffer is no longer
    /// waiting for restore.
    pub(crate) fn note_moved_in<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId) {
        let slot = id.slot as usize;

        if self.bos[slot].domain == Domain::Vram && self.bos[slot].evicted {
            self.bos[slot].evicted = false;
            self.bos[slot].restore_in_owner = false;
            self.bos[slot].moved_ns = bridge.now_ns();
        }
    }

    // ---- scanout window

    /// amdgpu_bo_pin for a framebuffer: a buffer that is already one run of VRAM is pinned
    /// where it is; any other is first moved into one run of VRAM. The kernel floor's
    /// window is room only these moves may use, so a modeset or a re-pin after a reset
    /// finds space when user buffers fill the rest (RS02). Returns its VRAM byte offset.
    pub fn pin_scanout<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> Result<u64> {
        let record = self.record(id)?;

        if record.state != BoState::Live || record.imported || record.preferred & DOMAIN_VRAM == 0 {
            return Err(Error::InvalidArgument);
        }

        let in_place = record.domain == Domain::Vram && self.vram.extents().is_contiguous(&record.vram);
        if !in_place {
            if record.is_pinned() {
                return Err(Error::Busy);
            }

            let was_scanout = record.scanout;
            self.bos[id.slot as usize].scanout = true;
            let mode = MoveMode { scanout: true, ..MoveMode::NORMAL };
            let moved = self.move_with::<true, B, F>(bridge, fences, id, Domain::Vram, mode);

            if let Err(error) = moved {
                self.bos[id.slot as usize].scanout = was_scanout;
                return Err(error);
            }
        }

        // Scanout bypasses the command scheduler, so wait for any pending SDMA clear.
        if let Some(fence) = self.bos[id.slot as usize].kernel_fence {
            fences.wait(&fence, crate::memory::manager::MOVE_IDLE_WAIT_MS)?;
            self.bos[id.slot as usize].kernel_fence = None;
        }

        self.bos[id.slot as usize].scanout = true;
        let record = &mut self.bos[id.slot as usize];
        record.pins += 1;

        let first = self.vram.extents().first(&self.bos[id.slot as usize].vram).map(|(first, _)| first);
        first.map(|first| first << VRAM_PAGE_SHIFT).ok_or(Error::InvalidArgument)
    }

    /// Drops a scanout pin; the last one lets the buffer move again.
    pub fn unpin_scanout(&mut self, id: BoId) -> Result<()> {
        let record = self.record_mut(id)?;

        if !record.scanout || record.pins == 0 {
            return Err(Error::InvalidArgument);
        }

        record.pins -= 1;

        if record.pins == 0 {
            record.scanout = false;
        }

        Ok(())
    }
}
