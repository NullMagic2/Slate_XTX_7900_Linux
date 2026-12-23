//! Module: slate_xtx::memory::placement
//! Purpose: buffer creation, placement, clears, moves, CS validation and CPU faults.
//! Created: 2026-12-09
//! Ported from: amdgpu_gem.c amdgpu_gem_create_ioctl (retries), amdgpu_object.c
//! (amdgpu_bo_create, placement_from_domain, validate_size, release_notify) and
//! amdgpu_ttm.c (move, fault_reserve_notify), Linux 7.4-rc6.
//! Architecture: the MemoryManager half that decides where a buffer lives. Until the
//! SDMA hook from submit lands, clears and moves are CPU copies through BAR 0, so VRAM
//! placements stay in the CPU-visible part. Eviction under pressure is MM04's.

use crate::error::{Error, Result};
use crate::memory::bo::{
    allowed_domains, create, BoId, BoRecord, BoState, Domain, DOMAIN_CPU, DOMAIN_GTT, DOMAIN_VRAM,
};
use crate::memory::bridge::{GemObject, GemPublisher, MemoryBridge, PendingGem, SystemPages};
use crate::memory::buddy::Direction;
use crate::memory::extents::Chain;
use crate::memory::fences::{FenceOps, Usage};
use crate::memory::gtt::Transfer;
use crate::memory::manager::{MemoryManager, MemoryStorage, MoveMode, MOVE_IDLE_WAIT_MS};
use crate::memory::onchip::{OnChip, GDS_GRANULE};
use crate::memory::vram::{VramRequest, VRAM_PAGE_BYTES, VRAM_PAGE_SHIFT};
use crate::reserve::protect::engine_copy;
use crate::submit::fence::FenceRef;
use crate::uapi::file::FileId;

/// Bytes moved per CPU copy step; small enough for the kernel stack budget.
const COPY_CHUNK_BYTES: usize = 1024;

/// Maximum page count (16 MiB) cleared synchronously through BAR 0 for visible
/// CPU-accessible VRAM allocations so command and descriptor slabs avoid async clear races.
const CPU_CLEAR_MAX_PAGES: u64 = 4096;

/// The pattern freed VRAM_WIPE_ON_RELEASE buffers are filled with (AMDGPU_POISON).
pub const POISON: u64 = 0xd0be_d0be_d0be_d0be;

/// What GEM_CREATE asks for, after the ioctl checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreateRequest {
    pub size: u64,
    pub alignment: u64,
    pub domains: u32,
    pub flags: u64,
}

/// Where a CPU fault on a buffer page is served from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultTarget {
    /// Byte offset in BAR 0 and contiguous pages remaining inside this buffer.
    Vram { bar_offset: u64, run_pages: u64 },
    /// A page of a system page array.
    System { pages: u64, index: u64 },
    /// Byte offset in the doorbell BAR, mapped uncached.
    Doorbell { bar_offset: u64 },
}

impl<S: MemoryStorage> MemoryManager<S> {
    /// amdgpu_bo_validate_size: the buffer must fit the largest domain it may use.
    fn validate_size(&self, size: u64, domains: u32) -> Result<()> {
        let pages = size >> VRAM_PAGE_SHIFT;

        if domains & DOMAIN_GTT != 0 && pages < self.gtt.limit_pages() {
            return Ok(());
        }

        if domains & DOMAIN_VRAM != 0 && pages < self.vram.total_pages() {
            return Ok(());
        }

        if domains & DOMAIN_CPU != 0 {
            return Ok(());
        }

        Err(Error::OutOfMemory)
    }

    /// Prepares a buffer for publication, retrying as GEM_CREATE does:
    /// first without CPU_ACCESS_REQUIRED, then VRAM-only requests also in GTT.
    pub fn prepare_create<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        request: &CreateRequest,
    ) -> Result<(BoId, PendingGem)> {
        let drm_file = self.file(file)?.drm_file;
        let client = self.creating_client(file);
        let size = request.size.next_multiple_of(VRAM_PAGE_BYTES);
        let mut flags = request.flags;
        let mut domains = request.domains;

        if size == 0 {
            return Err(Error::InvalidArgument);
        }

        let id = loop {
            match self.create_object(bridge, fences, size, request.alignment, domains, flags, client) {
                Ok(id) => break id,
                Err(_) if flags & create::CPU_ACCESS_REQUIRED != 0 => flags &= !create::CPU_ACCESS_REQUIRED,
                Err(_) if domains == DOMAIN_VRAM => domains |= DOMAIN_GTT,
                Err(error) => return Err(error),
            }
        };

        if flags & create::VM_ALWAYS_VALID != 0 {
            let clear = {
                let record = self.record_mut(id)?;
                record.vm_owner = Some(file);
                record.kernel_fence
            };
            if let Some(clear) = clear {
                self.file_mut(file)?.vm.pending_clears.add(fences, &clear, Usage::Write)?;
            }
        }

        self.note_created(bridge, id);

        let gem = self.record(id)?.gem.as_ref().map(GemObject::handle).ok_or(Error::NoDevice)?;
        Ok((id, PendingGem::new(bridge, drm_file, gem)))
    }

    /// Shared slot-init and GEM-creation tail for non-VRAM/GTT special domains.
    #[allow(clippy::too_many_arguments)]
    fn finish_create_special<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        drm_file: u64,
        id: BoId,
        size: u64,
        alignment: u64,
        domain: Domain,
        flags: u64,
        onchip_start: u32,
    ) -> Result<(BoId, PendingGem)> {
        {
            let record = &mut self.bos[id.slot as usize];
            record.size = size;
            record.alignment = alignment;
            record.preferred = domain.bit();
            record.allowed = domain.bit();
            record.flags = flags;
            record.domain = domain;
            record.onchip_start = onchip_start;
        }

        let gem = match GemObject::create(bridge, size, id.to_raw()) {
            Ok(gem) => gem,
            Err(error) => {
                self.free_backing(bridge, id);
                self.clear_slot(id);
                return Err(error);
            }
        };

        let handle_object = gem.handle();
        let record = &mut self.bos[id.slot as usize];
        record.gem = Some(gem);
        record.state = BoState::Live;
        self.touch(id);

        Ok((id, PendingGem::new(bridge, drm_file, handle_object)))
    }

    /// GEM_CREATE in the GDS, GWS or OA domain (amdgpu_bo_create): size and alignment
    /// count units (GDS rounded to 4), the range comes from the on-chip pool, and the
    /// buffer has no CPU access. Its GEM size is units << PAGE_SHIFT, as upstream.
    pub fn prepare_create_onchip<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        pool: OnChip,
        size: u64,
        alignment: u64,
        flags: u64,
    ) -> Result<(BoId, PendingGem)> {
        let drm_file = self.file(file)?.drm_file;
        let (units, align) = match pool {
            OnChip::Gds => (size.next_multiple_of(GDS_GRANULE), alignment.next_multiple_of(GDS_GRANULE)),
            OnChip::Gws | OnChip::Oa => (size, alignment),
        };

        // amdgpu_bo_validate_size: a request larger than the pool fails with ENOMEM.
        if units == 0 || units > pool.units() as u64 {
            return Err(if units == 0 { Error::InvalidArgument } else { Error::OutOfMemory });
        }

        let start =
            self.onchip.alloc(pool, units as u32, align.min(pool.units() as u64) as u32).ok_or(Error::OutOfMemory)?;
        let size_bytes = units << VRAM_PAGE_SHIFT;

        let id = match self.take_slot() {
            Ok(id) => id,
            Err(error) => {
                self.onchip.free(pool, start, units as u32);
                return Err(error);
            }
        };

        self.finish_create_special(
            bridge,
            drm_file,
            id,
            size_bytes,
            alignment,
            Domain::OnChip(pool),
            flags | create::NO_CPU_ACCESS,
            start,
        )
    }

    /// GEM_CREATE in the DOORBELL domain (AMDGPU_PL_DOORBELL): whole pages of the doorbell
    /// BAR past the kernel's, mmapped uncached by userspace and mapped in its VM.
    pub fn prepare_create_doorbell<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        size: u64,
        flags: u64,
    ) -> Result<(BoId, PendingGem)> {
        let drm_file = self.file(file)?.drm_file;
        let size = size.next_multiple_of(crate::memory::doorbell::DOORBELL_PAGE_BYTES);
        let pages = size / crate::memory::doorbell::DOORBELL_PAGE_BYTES;

        if pages == 0 {
            return Err(Error::InvalidArgument);
        }

        let first = self.doorbells.alloc(pages)?;

        let id = match self.take_slot() {
            Ok(id) => id,
            Err(error) => {
                self.doorbells.free(first, pages);
                return Err(error);
            }
        };

        self.finish_create_special(bridge, drm_file, id, size, 0, Domain::Doorbell, flags, first as u32)
    }

    /// amdgpu_gem_object_create: a record, its first placement and its GEM object.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_object<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        size: u64,
        alignment: u64,
        domains: u32,
        flags: u64,
        client: u16,
    ) -> Result<BoId> {
        self.create_object_with_policy(bridge, fences, size, alignment, domains, flags, client, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_object_kfd<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        size: u64,
        alignment: u64,
        domains: u32,
        flags: u64,
        client: u16,
    ) -> Result<BoId> {
        self.create_object_with_policy(bridge, fences, size, alignment, domains, flags, client, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_object_with_policy<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        size: u64,
        alignment: u64,
        domains: u32,
        flags: u64,
        client: u16,
        kfd_exact: bool,
    ) -> Result<BoId> {
        self.validate_size(size, domains)?;

        let id = self.take_slot()?;
        let preferred = domains;

        {
            let record = &mut self.bos[id.slot as usize];
            record.size = size;
            record.alignment = alignment;
            record.preferred = preferred;
            record.allowed = allowed_domains(preferred, flags);
            record.flags = flags;
            record.client = client;
            record.kfd_exact = kfd_exact;
        }

        self.touch(id);

        // TTM order: every domain without eviction first, then with it.
        let placed = match self.place_first(bridge, fences, id, domains, false) {
            Ok(()) => Ok(()),
            Err(_) => self.place_first(bridge, fences, id, domains, true),
        };
        let gem = placed.and_then(|_| GemObject::create(bridge, size, id.to_raw()));

        match gem {
            Ok(gem) => {
                let record = &mut self.bos[id.slot as usize];
                record.gem = Some(gem);
                record.state = BoState::Live;

                Ok(id)
            }
            Err(error) => {
                // Placement may already have queued a clear before GEM creation
                // failed. Its fence still owns the pages even without a handle.
                self.bos[id.slot as usize].state = BoState::Released;
                self.reap_or_defer(bridge, fences, id);
                Err(error)
            }
        }
    }

    /// Tries each domain in amdgpu_bo_placement_from_domain order: VRAM, GTT, CPU.
    fn place_first<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        domains: u32,
        evict: bool,
    ) -> Result<()> {
        let mut last = Err(Error::InvalidArgument);

        // Favor shared memory for desktop CPU-accessible uploads, proactively for
        // non-scanout desktop allocations under pressure, and proactively for
        // unprotected ordinary buffers once a real GPU drops below low_watermark.
        let record = &self.bos[id.slot as usize];
        let coordinated = self.gtt.shared_gui_pages() != 0 && self.desktop_allocation(id, false);
        let under_pressure = self.throttle.under_pressure();
        let can_spill_gtt = !record.scanout
            && !record.imported
            && !record.kfd_exact
            && record.flags & (create::ENCRYPTED | create::VRAM_CONTIGUOUS | create::DISCARDABLE) == 0
            && record.allowed & crate::memory::bo::DOMAIN_GTT != 0;
        let proactive_spill = under_pressure
            && can_spill_gtt
            && (coordinated
                || (self.vram_safety_pages() != 0
                    && !self.vram_protected(id)
                    && self.gtt.available_for(false) >= record.pages_count()));
        let prefer_shared = (coordinated && self.prefer_shared(id)) || proactive_spill;
        let domains = if prefer_shared { record.allowed } else { domains };
        let order = if prefer_shared || (coordinated && evict && under_pressure) {
            [Domain::Gtt, Domain::Vram, Domain::Cpu]
        } else {
            [Domain::Vram, Domain::Gtt, Domain::Cpu]
        };
        for domain in order {
            if domains & domain.bit() == 0 {
                continue;
            }

            last = if evict {
                self.place_evicting(bridge, fences, id, domain, MoveMode::NORMAL)
            } else {
                self.place_in(bridge, id, domain, MoveMode::NORMAL)
            };

            if last.is_ok() {
                break;
            }
        }

        last
    }

    /// The VRAM request for a buffer: CPU-access buffers bottom-up in visible VRAM,
    /// others top-down. With CPU clears and moves, every placement stays visible.
    fn vram_request(&self, record: &BoRecord, engine: bool, mode: MoveMode) -> VramRequest {
        let alignment_pages = (record.alignment >> VRAM_PAGE_SHIFT).max(1).next_power_of_two();
        let direction =
            if record.flags & create::CPU_ACCESS_REQUIRED != 0 { Direction::BottomUp } else { Direction::TopDown };

        // An eviction out of visible VRAM asks for the invisible part only; with a copy
        // engine only CPU-access buffers need visible VRAM. The scanout window is apart.
        let low = if mode.invisible_only { self.vram.visible_pages() } else { 0 };
        let high =
            if engine && record.flags & create::CPU_ACCESS_REQUIRED == 0 { 0 } else { self.vram.visible_pages() };
        let (low, high) = self.vram_bounds(record.scanout, mode, low, high);

        VramRequest {
            pages: record.pages_count(),
            alignment_pages,
            contiguous: record.flags & create::VRAM_CONTIGUOUS != 0 || record.scanout,
            contiguous_required: record.pins > 0 || record.scanout,
            low,
            high,
            direction,
            kernel: false,
        }
    }

    /// Gives a buffer new backing in domain, evicting other buffers from a full VRAM or
    /// GTT budget until it fits (ttm_bo_mem_force_space).
    fn place_evicting<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        domain: Domain,
        mode: MoveMode,
    ) -> Result<()> {
        let before = self.evictions;
        loop {
            let error = match self.place_in(bridge, id, domain, mode) {
                Ok(()) => {
                    // Measure after the request consumes the space freed by its victims.
                    if domain == Domain::Vram && self.evictions != before {
                        self.note_vram_pressure(bridge);
                    }
                    return Ok(());
                }
                Err(error) => error,
            };

            // The record is not live yet while a buffer is being created.
            let record = &self.bos[id.slot as usize];
            let over_budget = if domain == Domain::Gtt && record.flags & create::PREEMPTIBLE == 0 {
                // Evict only if freeing other buffers can actually satisfy this request.
                let desktop = self.desktop_allocation(id, mode.evicting);
                let pages = record.pages_count();
                pages <= self.gtt.limit_for(desktop) && pages > self.gtt.available_for(desktop)
            } else {
                false
            };
            if domain == Domain::Vram
                && error == Error::OutOfMemory
                && self.reap_pending
                && self.drain_pending_vram_reap(bridge, fences)
            {
                continue;
            }
            if domain == Domain::Vram && error == Error::OutOfMemory && !self.fits_after_eviction(id, mode) {
                self.note_refused();
                return Err(error);
            }
            let full = error == Error::OutOfMemory && (domain == Domain::Vram || over_budget);
            let request = self.vram_request(&self.bos[id.slot as usize], bridge.copy_engine_ready(), mode);
            let need_visible = domain == Domain::Vram
                && request.high == self.vram.visible_pages()
                && self.vram.visible_pages() < self.vram.total_pages();

            if !full || !self.evict_one(bridge, fences, domain, id, need_visible, mode)? {
                return Err(error);
            }
        }
    }

    /// Gives a buffer new backing in domain; the old backing is untouched.
    fn place_in<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        id: BoId,
        domain: Domain,
        mode: MoveMode,
    ) -> Result<()> {
        match domain {
            Domain::Vram => {
                let request = self.vram_request(&self.bos[id.slot as usize], bridge.copy_engine_ready(), mode);
                let charge = self.admit_vram(bridge, id, request.pages, mode)?;

                let chain = self.vram.alloc(&request)?;

                // New and discarded buffers need a clear. A move copies the entire
                // old backing, even when obtaining space first moves another buffer.
                let record = &self.bos[id.slot as usize];
                if record.domain == Domain::None && record.flags & create::VRAM_CLEARED != 0 {
                    let sync_cpu_clear = record.flags & create::CPU_ACCESS_REQUIRED != 0
                        && request.pages <= CPU_CLEAR_MAX_PAGES
                        && self.vram.is_visible(&chain);
                    let cleared = if sync_cpu_clear {
                        self.fill_vram_cpu(bridge, &chain, 0).map(|()| None)
                    } else {
                        self.fill_vram(bridge, &chain, 0)
                    };
                    match cleared {
                        Ok(Some(fence)) => {
                            // The clear runs on the engine; jobs and CPU faults wait for it.
                            let _ = self.bos[id.slot as usize].fences.add_fresh(&fence, Usage::Write);
                            self.bos[id.slot as usize].kernel_fence = Some(fence);
                            if let Some(owner) = self.bos[id.slot as usize].vm_owner {
                                if let Ok(file) = self.file_mut(owner) {
                                    let _ = file.vm.pending_clears.add_reserved(&fence, Usage::Write);
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(error) => {
                            let mut chain = chain;
                            self.vram.free(&mut chain);
                            return Err(error);
                        }
                    }
                }

                let record = &mut self.bos[id.slot as usize];
                record.vram = chain;
                record.domain = Domain::Vram;
                self.vram_attached(id, charge);

                // On real GPUs (>= 1 GiB VRAM), proactively enter pressure once
                // unprotected free VRAM drops below the effective low watermark so
                // subsequent ordinary allocations spill to GTT before VRAM hits exhaustion.
                if self.vram_safety_pages() != 0 && self.promotion_space() < self.pressure_low_watermark() {
                    self.note_vram_pressure(bridge);
                }
            }
            Domain::Gtt | Domain::Cpu => {
                let (pages, cached) = {
                    let record = &self.bos[id.slot as usize];
                    (record.pages_count(), record.cached())
                };

                if domain == Domain::Gtt {
                    self.charge_gtt(id, pages, mode.evicting)?;
                }

                match self.system_pages(bridge, id, pages, cached, mode.evicting) {
                    Ok(backing) => {
                        let record = &mut self.bos[id.slot as usize];
                        record.pages = Some(backing);
                        record.domain = domain;
                    }
                    Err(error) => {
                        if domain == Domain::Gtt {
                            self.uncharge_gtt(id, pages);
                        }

                        return Err(error);
                    }
                }
            }
            Domain::None | Domain::OnChip(_) | Domain::Doorbell => return Err(Error::InvalidArgument),
        }

        Ok(())
    }

    /// Charges GTT pages to the budget. PREEMPTIBLE buffers live in the PREEMPT domain,
    /// which upstream keeps out of the GTT budget (AMDGPU_PL_PREEMPT), so they are free.
    fn charge_gtt(&mut self, id: BoId, pages: u64, evicting: bool) -> Result<()> {
        if self.bos[id.slot as usize].flags & create::PREEMPTIBLE != 0 {
            return Ok(());
        }

        let desktop = self.desktop_allocation(id, evicting);
        self.gtt.charge_for(pages, desktop)?;
        self.bos[id.slot as usize].desktop_gtt = desktop;
        Ok(())
    }

    fn uncharge_gtt(&mut self, id: BoId, pages: u64) {
        let record = &mut self.bos[id.slot as usize];
        if core::mem::take(&mut record.desktop_gtt) {
            self.gtt.uncharge_desktop(pages);
        } else if record.flags & create::PREEMPTIBLE == 0 {
            self.gtt.uncharge(pages);
        }
    }

    /// Synchronously fills every page of a visible VRAM placement through BAR 0
    /// and flushes the HDP write buffer.
    fn fill_vram_cpu<B: MemoryBridge>(&self, bridge: &mut B, chain: &Chain, value: u64) -> Result<()> {
        let words_per_page = VRAM_PAGE_BYTES / 8;

        self.vram.for_each_run(chain, |first, pages| {
            bridge.vram_fill64(first << VRAM_PAGE_SHIFT, value, pages * words_per_page)
        })?;

        bridge.flush_hdp()
    }

    /// Writes value over every page of a VRAM placement: on the copy engine when it is
    /// ready (returning its fence), else through BAR 0. value repeats a 32-bit pattern.
    pub(crate) fn fill_vram<B: MemoryBridge>(&self, bridge: &mut B, chain: &Chain, value: u64) -> Result<Option<FenceRef>> {
        if bridge.copy_engine_ready() {
            let mut last = None;
            let base = self.vram_start;

            self.vram.for_each_run(chain, |first, pages| {
                let fence =
                    bridge.engine_fill(base + (first << VRAM_PAGE_SHIFT), value as u32, pages << VRAM_PAGE_SHIFT)?;
                last = Some(fence);
                Ok(())
            })?;

            return Ok(last);
        }

        self.fill_vram_cpu(bridge, chain, value)?;

        Ok(None)
    }

    /// Waits for in-flight kernel fences (such as async VRAM wipes) on released VRAM
    /// buffers and reaps them before evicting live buffers or failing OutOfMemory.
    fn drain_pending_vram_reap<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F) -> bool {
        let mut freed = 0u32;
        // Two passes handle a released buffer whose initial clear fence finishes on pass 1
        // and starts an async VRAM_WIPE_ON_RELEASE wipe fence that completes on pass 2.
        for _ in 0..2 {
            let mut cursor = self.released_head;
            while cursor != 0 {
                let slot = cursor as usize - 1;
                cursor = self.bos[slot].lru_next;
                let record = &self.bos[slot];
                if record.state == BoState::Released && !record.vram.is_empty() {
                    if let Some(fence) = record.kernel_fence {
                        if !fences.is_signaled(&fence) {
                            let _ = fences.wait(&fence, MOVE_IDLE_WAIT_MS);
                        }
                    }
                }
            }
            freed += self.reap(bridge, fences);
            if freed > 0 || !self.reap_pending {
                break;
            }
        }
        freed > 0
    }

    /// Frees the backing of a record: wipes VRAM_WIPE_ON_RELEASE VRAM, unbinds GART,
    /// returns pages and budget (amdgpu_bo_release_notify, ttm_bo_put).
    pub(crate) fn free_backing<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId) {
        let slot = id.slot as usize;

        if let Domain::OnChip(pool) = self.bos[slot].domain {
            let units = (self.bos[slot].size >> VRAM_PAGE_SHIFT) as u32;
            self.onchip.free(pool, self.bos[slot].onchip_start, units);
            self.bos[slot].domain = Domain::None;
            return;
        }

        if self.bos[slot].domain == Domain::Doorbell {
            let pages = self.bos[slot].size / crate::memory::doorbell::DOORBELL_PAGE_BYTES;
            self.doorbells.free(self.bos[slot].onchip_start as u64, pages);
            self.bos[slot].domain = Domain::None;
            return;
        }
        let mut chain = core::mem::take(&mut self.bos[slot].vram);

        if !chain.is_empty() {
            // Asynchronous wipes run in try_destroy and hold the VRAM until the copy
            // engine fence signals; only fall back to synchronous CPU wipe here when
            // no copy engine wiped the buffer first.
            let flags = self.bos[slot].flags;

            if flags & create::VRAM_WIPE_ON_RELEASE != 0 && self.vram.is_visible(&chain) {
                let _ = self.fill_vram_cpu(bridge, &chain, POISON);
            }

            self.vram_detached(id, &chain);
            self.vram.free(&mut chain);
            self.bos[slot].dmem = None;
        }

        let mut gart = core::mem::take(&mut self.bos[slot].gart);
        let _ = self.gtt.unbind(bridge, &mut gart);

        if self.bos[slot].pages.take().is_some() && self.bos[slot].domain == Domain::Gtt {
            let pages = self.bos[slot].pages_count();
            self.uncharge_gtt(id, pages);
        }

        self.bos[slot].domain = Domain::None;
    }

    /// Moves a buffer to another domain by CPU copy after it is idle, evicting others
    /// when the target is full; CPU mappings are zapped first and every VM mapping is
    /// rewritten after.
    pub fn move_to<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        target: Domain,
    ) -> Result<()> {
        self.move_with::<true, B, F>(bridge, fences, id, target, MoveMode::NORMAL)
    }

    /// The move itself. Eviction moves use EVICT = false, so eviction never nests and the
    /// call graph has no cycle (the kernel stack check rejects recursion).
    pub(crate) fn move_with<const EVICT: bool, B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        target: Domain,
        mode: MoveMode,
    ) -> Result<()> {
        let current = self.record(id)?.domain;

        // Moving within VRAM is the eviction from visible to invisible VRAM, or a move
        // into the scanout window.
        if current == target && !(target == Domain::Vram && (mode.invisible_only || mode.scanout)) {
            return Ok(());
        }

        if self.record(id)?.is_pinned() {
            return Err(Error::Busy);
        }

        if self.user_queues_running(bridge, id, !mode.evicting) {
            return Err(Error::Busy);
        }

        if let Some(fence) = self.record(id)?.kernel_fence {
            fences.wait(&fence, MOVE_IDLE_WAIT_MS)?;
            self.record_mut(id)?.kernel_fence = None;
        }
        self.record_mut(id)?.fences.wait(fences, Usage::Read, MOVE_IDLE_WAIT_MS)?;

        self.wait_mapped_vms(fences, id)?;

        // A GART window (amdgpu_ttm_alloc_gart) follows the pages only while they are
        // GTT: leaving GTT unbinds it; whoever needs the MC address binds it again.
        if current == Domain::Gtt {
            let mut gart = core::mem::take(&mut self.bos[id.slot as usize].gart);
            let _ = self.gtt.unbind(bridge, &mut gart);
        }

        // CPU <-> GTT keeps the same pages: only the budget and GPU reachability change.
        if matches!((current, target), (Domain::Cpu, Domain::Gtt) | (Domain::Gtt, Domain::Cpu)) {
            return self.switch_system_domain(bridge, id, target, mode.evicting);
        }

        if let Some(gem) = self.record(id)?.gem.as_ref() {
            bridge.gem_unmap_cpu(gem.handle());
        }

        let old_vram = core::mem::take(&mut self.bos[id.slot as usize].vram);
        let old_pages = self.bos[id.slot as usize].pages.take();
        let old_dmem = self.bos[id.slot as usize].dmem.take();
        let old_domain = current;

        let placed = if EVICT {
            self.place_evicting(bridge, fences, id, target, mode)
        } else {
            self.place_in(bridge, id, target, mode)
        };

        // A discarded buffer has nothing to copy: its new backing is already zeroed.
        if old_domain == Domain::None {
            placed?;
            return self.after_move(bridge, id);
        }

        let copied = placed.and_then(|_| {
            if bridge.copy_engine_ready() {
                self.engine_copy_backing(bridge, fences, id, old_domain, &old_vram, old_pages.as_ref(), mode.background)
            } else {
                self.copy_backing(bridge, id, old_domain, &old_vram, old_pages.as_ref())
            }
        });

        if let Err(error) = copied {
            // Undo: drop whatever the target got and put the old backing back.
            let mut new_vram = core::mem::replace(&mut self.bos[id.slot as usize].vram, old_vram);
            if !new_vram.is_empty() {
                self.vram_detached(id, &new_vram);
                self.vram.free(&mut new_vram);
            }
            self.bos[id.slot as usize].dmem = old_dmem;

            if self.bos[id.slot as usize].pages.take().is_some() && target == Domain::Gtt {
                let pages = self.bos[id.slot as usize].pages_count();
                self.uncharge_gtt(id, pages);
            }

            let record = &mut self.bos[id.slot as usize];
            record.pages = old_pages;
            record.domain = old_domain;

            return Err(error);
        }

        // Rewrite every VM mapping to the new backing BEFORE releasing the old
        // backing so GPU PTEs never transiently point at freed VRAM or unmapped RAM.
        let remapped = self.after_move(bridge, id);

        let mut old_vram = old_vram;
        if !old_vram.is_empty() {
            self.vram_detached(id, &old_vram);
            self.vram.free(&mut old_vram);
        }
        drop(old_dmem);
        self.moved_bytes += self.bos[id.slot as usize].size;

        if old_pages.is_some() && old_domain == Domain::Gtt {
            let pages = self.bos[id.slot as usize].pages_count();
            self.uncharge_gtt(id, pages);
        }

        drop(old_pages);
        remapped
    }

    /// Moves a live GTT buffer to CPU without copying pages or recursing into eviction.
    pub(crate) fn demote_gtt_to_cpu<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> Result<()> {
        if self.record(id)?.domain != Domain::Gtt {
            return Ok(());
        }
        if self.record(id)?.is_pinned() {
            return Err(Error::Busy);
        }

        self.record_mut(id)?.fences.wait(fences, Usage::Read, MOVE_IDLE_WAIT_MS)?;
        self.wait_mapped_vms(fences, id)?;

        let mut gart = core::mem::take(&mut self.bos[id.slot as usize].gart);
        let _ = self.gtt.unbind(bridge, &mut gart);
        self.switch_system_domain(bridge, id, Domain::Cpu, true)
    }

    fn switch_system_domain<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        id: BoId,
        target: Domain,
        evicting: bool,
    ) -> Result<()> {
        let pages = self.record(id)?.pages_count();

        if target == Domain::Gtt {
            self.charge_gtt(id, pages, evicting)?;
        } else {
            self.uncharge_gtt(id, pages);
        }

        self.record_mut(id)?.domain = target;
        self.after_move(bridge, id)
    }

    /// Bumps the move counter and rewrites the buffer's PTEs in every VM.
    fn after_move<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId) -> Result<()> {
        self.record_mut(id)?.moves += 1;
        self.remap_bo(bridge, id)
    }

    /// Copies the old backing into the new one on the copy engine (amdgpu_move_blit):
    /// system pages are reached through a temporary GART window, VRAM by MC address,
    /// one copy per VRAM run. The move waits for the copy before the window closes.
    #[allow(clippy::too_many_arguments)]
    fn engine_copy_backing<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        old_domain: Domain,
        old_vram: &Chain,
        old_pages: Option<&SystemPages>,
        background: bool,
    ) -> Result<()> {
        let new_domain = self.record(id)?.domain;
        let cached = self.record(id)?.cached();

        let (vram, pages, to_vram) = match (old_domain, new_domain) {
            (Domain::Vram, Domain::Gtt | Domain::Cpu) => {
                (*old_vram, self.bos[id.slot as usize].pages.as_ref().ok_or(Error::InvalidArgument)?, false)
            }
            (Domain::Gtt | Domain::Cpu, Domain::Vram) => {
                (self.bos[id.slot as usize].vram, old_pages.ok_or(Error::InvalidArgument)?, true)
            }
            (Domain::Vram, Domain::Vram) => return self.engine_copy_vram(bridge, fences, id, old_vram, background),
            _ => return Err(Error::InvalidArgument),
        };

        Self::transfer_vram_pages(
            &self.vram,
            &mut self.gtt,
            self.vram_start,
            bridge,
            fences,
            &vram,
            pages,
            to_vram,
            cached,
            background,
        )
    }

    /// Copies a VRAM chain to or from system pages through the GART transfer window.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transfer_vram_pages<B: MemoryBridge, F: FenceOps>(
        vram: &crate::memory::vram::VramManager<S::Words, S::Extents>,
        gtt: &mut crate::memory::gtt::GttManager<S::Words>,
        vram_start: u64,
        bridge: &mut B,
        fences: &mut F,
        chain: &Chain,
        pages: &SystemPages,
        to_vram: bool,
        cached: bool,
        background: bool,
    ) -> Result<()> {
        let mut transfer = Transfer::new(pages, vram_start, to_vram, cached, background, MOVE_IDLE_WAIT_MS);
        let issued =
            vram.for_each_buffer_run(chain, pages.count(), |first, run| transfer.run(gtt, bridge, fences, first, run));

        transfer.finish(gtt, bridge, fences, issued)
    }

    /// Copies one VRAM placement into another on the engine, run against run, then waits.
    fn engine_copy_vram<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        old_vram: &Chain,
        background: bool,
    ) -> Result<()> {
        let new_vram = self.bos[id.slot as usize].vram;
        let pages = self.record(id)?.pages_count();
        let mut done = 0;
        let mut last = None;

        while done < pages {
            let (source, source_run) = self.vram.page_at(old_vram, done).ok_or(Error::InvalidArgument)?;
            let (target, target_run) = self.vram.page_at(&new_vram, done).ok_or(Error::InvalidArgument)?;
            let run = source_run.min(target_run).min(pages - done);

            let fence = engine_copy(
                bridge,
                background,
                self.vram_start + (source << VRAM_PAGE_SHIFT),
                self.vram_start + (target << VRAM_PAGE_SHIFT),
                run << VRAM_PAGE_SHIFT,
            )?;
            last = Some(fence);
            done += run;
        }

        match last {
            Some(fence) => fences.wait(&fence, MOVE_IDLE_WAIT_MS),
            None => Ok(()),
        }
    }

    /// Copies a VRAM chain to or from system pages by CPU through BAR 0, then flushes HDP.
    pub(crate) fn copy_vram_pages_cpu<B: MemoryBridge>(
        &self,
        bridge: &mut B,
        chain: &Chain,
        pages: &SystemPages,
        to_vram: bool,
    ) -> Result<()> {
        let mut buffer = [0u8; 256];

        for page in 0..pages.count() {
            let (vram_page, _) = self.vram.page_at(chain, page).ok_or(Error::InvalidArgument)?;
            let mut done = 0;

            while done < VRAM_PAGE_BYTES {
                let vram_offset = (vram_page << VRAM_PAGE_SHIFT) + done;
                let page_offset = page * VRAM_PAGE_BYTES + done;

                if to_vram {
                    bridge.pages_read(pages.handle(), page_offset, &mut buffer)?;
                    bridge.vram_write(vram_offset, &buffer)?;
                } else {
                    bridge.vram_read(vram_offset, &mut buffer)?;
                    bridge.pages_write(pages.handle(), page_offset, &buffer)?;
                }

                done += buffer.len() as u64;
            }
        }

        bridge.flush_hdp()
    }

    /// Copies the old backing into the new one, page by page, through a small buffer.
    fn copy_backing<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        id: BoId,
        old_domain: Domain,
        old_vram: &Chain,
        old_pages: Option<&SystemPages>,
    ) -> Result<()> {
        let new_domain = self.record(id)?.domain;

        match (old_domain, new_domain) {
            (Domain::Vram, Domain::Gtt | Domain::Cpu) => {
                let target = self.bos[id.slot as usize].pages.as_ref().ok_or(Error::InvalidArgument)?;
                return self.copy_vram_pages_cpu(bridge, old_vram, target, false);
            }
            (Domain::Gtt | Domain::Cpu, Domain::Vram) => {
                let source = old_pages.ok_or(Error::InvalidArgument)?;
                let chain = self.bos[id.slot as usize].vram;
                return self.copy_vram_pages_cpu(bridge, &chain, source, true);
            }
            _ => {}
        }

        let mut buffer = [0u8; COPY_CHUNK_BYTES];
        let pages = self.record(id)?.pages_count();

        for page in 0..pages {
            let mut done = 0;

            while done < VRAM_PAGE_BYTES {
                let offset_in_bo = page * VRAM_PAGE_BYTES + done;

                match old_domain {
                    Domain::Vram => {
                        let (vram_page, _) = self.vram.page_at(old_vram, page).ok_or(Error::InvalidArgument)?;
                        bridge.vram_read((vram_page << VRAM_PAGE_SHIFT) + done, &mut buffer)?;
                    }
                    _ => {
                        let source = old_pages.ok_or(Error::InvalidArgument)?;
                        bridge.pages_read(source.handle(), offset_in_bo, &mut buffer)?;
                    }
                }

                match new_domain {
                    Domain::Vram => {
                        let chain = &self.bos[id.slot as usize].vram;
                        let (vram_page, _) = self.vram.page_at(chain, page).ok_or(Error::InvalidArgument)?;
                        bridge.vram_write((vram_page << VRAM_PAGE_SHIFT) + done, &buffer)?;
                    }
                    _ => {
                        let target = self.bos[id.slot as usize].pages.as_ref().ok_or(Error::InvalidArgument)?;
                        bridge.pages_write(target.handle(), offset_in_bo, &buffer)?;
                    }
                }

                done += COPY_CHUNK_BYTES as u64;
            }
        }

        bridge.flush_hdp()
    }

    /// Validates reserved buffers for a job (amdgpu_cs_bo_validate): stay when the
    /// placement is preferred; else move to the preferred domain, then to an allowed one.
    pub fn validate<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        reservation: &crate::memory::manager::Reservation,
        entries: &[crate::memory::manager::ReserveEntry],
    ) -> Result<()> {
        Self::check_reservation(reservation, entries)?;

        let start = self.begin_validate(bridge);
        let mut result = Ok(());

        for entry in entries {
            result = self.validate_one(bridge, fences, entry.bo.id);

            if let Err(error) = result {
                self.note_refused_buffer(entry.bo.id, error);
                break;
            }
        }

        self.end_validate(start);

        result
    }

    /// Marks a file's VM_ALWAYS_VALID buffers in the active reservation epoch in O(1)
    /// so validating the CS BO list cannot evict its own unlisted per-VM buffers.
    pub fn reserve_vm(&mut self, file: FileId) {
        if self.active_epoch != 0 {
            self.active_vm_owner = Some(file);
        }
    }

    /// Brings a VM's evicted VM_ALWAYS_VALID buffers back before its CS (amdgpu_vm_validate):
    /// they are in no BO list, so the CS cannot name them. They join the reservation, so
    /// validating one never evicts another; nothing is scanned unless one was evicted.
    pub fn validate_vm<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
    ) -> Result<()> {
        let vm = &mut self.file_mut(file)?.vm;
        if vm.pending_clears.prune(fences) {
            vm.clear_sync_pending = true;
        }
        if vm.always_valid_evicted == 0 {
            return Ok(());
        }

        self.reserve_vm(file);
        let start = self.begin_validate(bridge);
        let mut result = Ok(());

        for slot in 0..self.bos.len() {
            let record = &self.bos[slot];

            if record.state == BoState::Live && record.vm_owner == Some(file) {
                let id = BoId { slot: slot as u32, generation: record.generation };
                result = self.validate_one(bridge, fences, id);
                if let Err(error) = result {
                    self.note_refused_buffer(id, error);
                    break;
                }
            }
        }

        self.end_validate(start);
        result?;

        self.file_mut(file)?.vm.always_valid_evicted = 0;

        Ok(())
    }

    pub(crate) fn validate_one<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> Result<()> {
        self.touch(id);

        let (domain, preferred, allowed, evicted) = {
            let record = self.record(id)?;
            (record.domain, record.preferred, record.allowed, record.evicted)
        };

        if domain.bit() & preferred != 0 {
            return Ok(());
        }

        let in_allowed = domain.bit() & allowed != 0;

        // amdgpu_cs_bo_validate: past the move budget, or while the buffer is in its hold
        // time, an allowed placement is good enough (RS07).
        if in_allowed
            && (self.hold_in_allowed(bridge, id)
                || (domain == Domain::Gtt && preferred & DOMAIN_VRAM != 0 && !self.idle_for_move(fences, id.slot as usize)))
        {
            return Ok(());
        }

        // Optional promotions of displaced unprotected buffers only use spare VRAM so
        // CS validation never evicts live desktop or app buffers under pressure.
        let non_evicting = in_allowed && evicted && !self.vram_protected(id);

        for target in [Domain::Vram, Domain::Gtt] {
            if preferred & target.bit() != 0 {
                let moved = if non_evicting && target == Domain::Vram {
                    self.move_with::<false, B, F>(bridge, fences, id, target, MoveMode::NORMAL)
                } else {
                    self.move_to(bridge, fences, id, target)
                };
                if moved.is_ok() {
                    self.note_moved_in(bridge, id);
                    return Ok(());
                }
            }
        }

        if in_allowed {
            return Ok(());
        }

        let mut last = Err(Error::OutOfMemory);

        for target in [Domain::Vram, Domain::Gtt] {
            if allowed & target.bit() != 0 {
                last = self.move_to(bridge, fences, id, target);

                if last.is_ok() {
                    break;
                }
            }
        }

        last
    }

    /// GEM_OP SET_PLACEMENT: new preferred domains; VRAM-only may still fall back to GTT.
    pub fn set_placement(&mut self, id: BoId, domains: u64) -> Result<()> {
        let record = self.record_mut(id)?;

        // An imported buffer lives in its exporter's memory; VRAM is refused as upstream.
        if record.imported && domains as u32 & DOMAIN_VRAM != 0 {
            return Err(Error::InvalidArgument);
        }

        let preferred = (domains as u32) & (DOMAIN_VRAM | DOMAIN_GTT | DOMAIN_CPU);

        record.preferred = preferred;
        record.allowed = if preferred == DOMAIN_VRAM { preferred | DOMAIN_GTT } else { preferred };

        Ok(())
    }

    /// The mmap offset of a buffer; NotPermitted for buffers without CPU access
    /// (amdgpu_mode_dumb_mmap).
    pub fn mmap_offset<B: MemoryBridge>(&self, bridge: &mut B, id: BoId) -> Result<u64> {
        let record = self.record(id)?;

        // An import has an offset too: its mmap is forwarded to the exporter.
        if record.flags & create::NO_CPU_ACCESS != 0 {
            return Err(Error::NotPermitted);
        }

        let gem = record.gem.as_ref().ok_or(Error::NoEntry)?;

        bridge.gem_mmap_offset(gem.handle())
    }

    /// Serves a CPU fault on page index of a buffer (amdgpu_bo_fault_reserve_notify). A
    /// buffer not fully in visible VRAM is moved to GTT and marked for CPU access, so
    /// later placements keep it visible.
    pub fn fault<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        index: u64,
    ) -> Result<FaultTarget> {
        self.touch(id);

        // The CPU may only see the backing once the engine finished writing it.
        if let Some(fence) = self.record(id)?.kernel_fence {
            fences.wait(&fence, MOVE_IDLE_WAIT_MS)?;
            self.record_mut(id)?.kernel_fence = None;
        }
        let record = self.record(id)?;

        if record.state != BoState::Live || index >= record.pages_count() {
            return Err(Error::InvalidArgument);
        }

        if record.domain == Domain::None {
            let target = if record.allowed & DOMAIN_GTT != 0 {
                Domain::Gtt
            } else if record.allowed & DOMAIN_VRAM != 0 {
                self.record_mut(id)?.flags |= create::CPU_ACCESS_REQUIRED;
                Domain::Vram
            } else if record.allowed & DOMAIN_CPU != 0 {
                Domain::Cpu
            } else {
                return Err(Error::InvalidArgument);
            };
            if self.move_to(bridge, fences, id, target).is_err() {
                return Err(Error::Busy);
            }
            if let Some(fence) = self.record(id)?.kernel_fence {
                fences.wait(&fence, MOVE_IDLE_WAIT_MS)?;
                self.record_mut(id)?.kernel_fence = None;
            }
        }

        let record = self.record(id)?;
        if record.domain == Domain::Vram && !self.vram.is_visible(&record.vram) {
            self.record_mut(id)?.flags |= create::CPU_ACCESS_REQUIRED;

            if self.move_to(bridge, fences, id, Domain::Gtt).is_err() {
                return Err(Error::Busy);
            }
        }

        let record = self.record(id)?;

        match record.domain {
            Domain::Vram => {
                let (page, run) = self.vram.page_at(&record.vram, index).ok_or(Error::InvalidArgument)?;
                Ok(FaultTarget::Vram { bar_offset: page << VRAM_PAGE_SHIFT, run_pages: run.min(record.pages_count() - index) })
            }
            Domain::Gtt | Domain::Cpu => {
                let pages = record.pages.as_ref().ok_or(Error::InvalidArgument)?;
                Ok(FaultTarget::System { pages: pages.handle(), index })
            }
            Domain::Doorbell => Ok(FaultTarget::Doorbell {
                bar_offset: (record.onchip_start as u64 + index) * crate::memory::doorbell::DOORBELL_PAGE_BYTES,
            }),
            Domain::None | Domain::OnChip(_) => Err(Error::InvalidArgument),
        }
    }

    pub fn create<B: MemoryBridge + GemPublisher, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        request: &CreateRequest,
    ) -> Result<(BoId, u32)> {
        let (id, pending) = self.prepare_create(bridge, fences, file, request)?;
        Ok((id, pending.publish(bridge)?))
    }

    pub fn create_onchip<B: MemoryBridge + GemPublisher>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        pool: OnChip,
        size: u64,
        alignment: u64,
        flags: u64,
    ) -> Result<(BoId, u32)> {
        let (id, pending) = self.prepare_create_onchip(bridge, file, pool, size, alignment, flags)?;
        Ok((id, pending.publish(bridge)?))
    }

    pub fn create_doorbell<B: MemoryBridge + GemPublisher>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        size: u64,
        flags: u64,
    ) -> Result<(BoId, u32)> {
        let (id, pending) = self.prepare_create_doorbell(bridge, file, size, flags)?;
        Ok((id, pending.publish(bridge)?))
    }
}
