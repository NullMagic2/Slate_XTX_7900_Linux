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
use crate::memory::bridge::{GemObject, MemoryBridge, SystemPages};
use crate::memory::buddy::Direction;
use crate::memory::extents::Chain;
use crate::memory::fences::{FenceOps, Usage};
use crate::memory::manager::{MemoryManager, MemoryStorage, MOVE_IDLE_WAIT_MS};
use crate::memory::onchip::{OnChip, GDS_GRANULE};
use crate::memory::vram::{VramRequest, VRAM_PAGE_BYTES, VRAM_PAGE_SHIFT};
use crate::reserve::protect::engine_copy;
use crate::submit::fence::FenceRef;
use crate::uapi::file::FileId;

/// Bytes moved per CPU copy step; small enough for the kernel stack budget.
const COPY_CHUNK_BYTES: usize = 1024;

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
    /// Byte offset in the VRAM BAR (BAR 0).
    Vram { bar_offset: u64 },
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

    /// Creates a buffer and a userspace handle for it, retrying as GEM_CREATE does:
    /// first without CPU_ACCESS_REQUIRED, then VRAM-only requests also in GTT.
    pub fn create<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        request: &CreateRequest,
    ) -> Result<(BoId, u32)> {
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
            self.record_mut(id)?.vm_owner = Some(file);
        }

        self.note_created(bridge, id);

        let gem = self.record(id)?.gem.as_ref().map(GemObject::handle).ok_or(Error::NoDevice)?;
        let handle = bridge.gem_handle_create(drm_file, gem);

        // The handle now holds the object; on failure the put frees it and the
        // bridge reports the release, which the next locked call processes.
        bridge.gem_put(gem);

        Ok((id, handle?))
    }

    /// GEM_CREATE in the GDS, GWS or OA domain (amdgpu_bo_create): size and alignment
    /// count units (GDS rounded to 4), the range comes from the on-chip pool, and the
    /// buffer has no CPU access. Its GEM size is units << PAGE_SHIFT, as upstream.
    pub fn create_onchip<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        pool: OnChip,
        size: u64,
        alignment: u64,
        flags: u64,
    ) -> Result<(BoId, u32)> {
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

        {
            let record = &mut self.bos[id.slot as usize];
            record.size = size_bytes;
            record.alignment = alignment;
            record.preferred = Domain::OnChip(pool).bit();
            record.allowed = record.preferred;
            record.flags = flags | create::NO_CPU_ACCESS;
            record.domain = Domain::OnChip(pool);
            record.onchip_start = start;
        }

        let gem = match GemObject::create(bridge, size_bytes, id.to_raw()) {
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

        let handle = bridge.gem_handle_create(drm_file, handle_object);
        bridge.gem_put(handle_object);

        Ok((id, handle?))
    }

    /// GEM_CREATE in the DOORBELL domain (AMDGPU_PL_DOORBELL): whole pages of the doorbell
    /// BAR past the kernel's, mmapped uncached by userspace and mapped in its VM.
    pub fn create_doorbell<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        size: u64,
        flags: u64,
    ) -> Result<(BoId, u32)> {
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

        {
            let record = &mut self.bos[id.slot as usize];
            record.size = size;
            record.preferred = crate::memory::bo::DOMAIN_DOORBELL;
            record.allowed = record.preferred;
            record.flags = flags;
            record.domain = Domain::Doorbell;
            record.onchip_start = first as u32;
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

        let handle = bridge.gem_handle_create(drm_file, handle_object);
        bridge.gem_put(handle_object);

        Ok((id, handle?))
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
                self.free_backing(bridge, id);
                self.clear_slot(id);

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

        for domain in [Domain::Vram, Domain::Gtt, Domain::Cpu] {
            if domains & domain.bit() == 0 {
                continue;
            }

            last =
                if evict { self.place_evicting(bridge, fences, id, domain) } else { self.place_in(bridge, id, domain) };

            if last.is_ok() {
                break;
            }
        }

        last
    }

    /// The VRAM request for a buffer: CPU-access buffers bottom-up in visible VRAM,
    /// others top-down. With CPU clears and moves, every placement stays visible.
    fn vram_request(&self, record: &BoRecord, engine: bool) -> VramRequest {
        let alignment_pages = (record.alignment >> VRAM_PAGE_SHIFT).max(1).next_power_of_two();
        let direction =
            if record.flags & create::CPU_ACCESS_REQUIRED != 0 { Direction::BottomUp } else { Direction::TopDown };

        // An eviction out of visible VRAM asks for the invisible part only; with a copy
        // engine only CPU-access buffers need visible VRAM. The scanout window is apart.
        let low = if self.invisible_only { self.vram.visible_pages() } else { 0 };
        let high =
            if engine && record.flags & create::CPU_ACCESS_REQUIRED == 0 { 0 } else { self.vram.visible_pages() };
        let (low, high) = self.vram_bounds(record.scanout, low, high);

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
    ) -> Result<()> {
        loop {
            let error = match self.place_in(bridge, id, domain) {
                Ok(()) => return Ok(()),
                Err(error) => error,
            };

            // The record is not live yet while a buffer is being created.
            let pages = self.bos[id.slot as usize].pages_count();
            let over_budget = domain == Domain::Gtt && self.gtt.used_pages() + pages > self.gtt.limit_pages();
            let full = error == Error::OutOfMemory && (domain == Domain::Vram || over_budget);
            let request = self.vram_request(&self.bos[id.slot as usize], bridge.copy_engine_ready());
            let need_visible = domain == Domain::Vram
                && request.high == self.vram.visible_pages()
                && self.vram.visible_pages() < self.vram.total_pages();

            if !full || !self.evict_one(bridge, fences, domain, id, need_visible)? {
                return Err(error);
            }
        }
    }

    /// Gives a buffer new backing in domain; the old backing is untouched.
    fn place_in<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId, domain: Domain) -> Result<()> {
        match domain {
            Domain::Vram => {
                let request = self.vram_request(&self.bos[id.slot as usize], bridge.copy_engine_ready());
                let charge = self.admit_vram(bridge, id, request.pages)?;

                let chain = self.vram.alloc(&request)?;

                // GEM_CREATE always asks for cleared VRAM (amdgpu_gem_create_ioctl); a move
                // overwrites the whole placement, so it skips the clear.
                if self.bos[id.slot as usize].flags & create::VRAM_CLEARED != 0 && !self.moving {
                    match self.clear_placement(bridge, &chain) {
                        Ok(Some(fence)) => {
                            // The clear runs on the engine; jobs and CPU faults wait for it.
                            let _ = self.bos[id.slot as usize].fences.add_fresh(&fence, Usage::Write);
                            self.bos[id.slot as usize].kernel_fence = Some(fence);
                        }
                        Ok(None) => {}
                        Err(error) => {
                            let mut chain = chain;
                            self.vram.free(&mut chain);
                            return Err(error);
                        }
                    }
                }

                // The placement is the buffer's now; its pages stop counting as clean.
                let clean = &mut self.clean;
                let _ = self.vram.for_each_run(&chain, |first, pages| {
                    clean.set(first, pages, false);
                    Ok(())
                });

                let record = &mut self.bos[id.slot as usize];
                record.vram = chain;
                record.domain = Domain::Vram;
                self.vram_attached(id, charge);
            }
            Domain::Gtt | Domain::Cpu => {
                let (pages, cached) = {
                    let record = &self.bos[id.slot as usize];
                    (record.pages_count(), record.cached())
                };

                if domain == Domain::Gtt {
                    self.charge_gtt(id, pages)?;
                }

                match self.system_pages(bridge, pages, cached) {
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
    fn charge_gtt(&mut self, id: BoId, pages: u64) -> Result<()> {
        if self.bos[id.slot as usize].flags & create::PREEMPTIBLE != 0 {
            return Ok(());
        }

        self.gtt.charge(pages)
    }

    fn uncharge_gtt(&mut self, id: BoId, pages: u64) {
        if self.bos[id.slot as usize].flags & create::PREEMPTIBLE == 0 {
            self.gtt.uncharge(pages);
        }
    }

    /// Zeroes the parts of a new placement not already known to be zero. Clean pages
    /// were zeroed by an engine clear on free; the result waits for that clear too.
    fn clear_placement<B: MemoryBridge>(&mut self, bridge: &mut B, chain: &Chain) -> Result<Option<FenceRef>> {
        let engine = bridge.copy_engine_ready();
        let clear_fence = self.clear_fence;
        let mut used_clean = false;
        let mut last = None;

        // Without the engine, clean pages count only once their clear is known done.
        let trust_clean =
            engine || clear_fence.is_none_or(|fence| bridge.engine_wait(&fence, MOVE_IDLE_WAIT_MS).is_ok());
        let base = self.vram_start;
        let words_per_page = VRAM_PAGE_BYTES / 8;
        let clean = &self.clean;

        self.vram.for_each_run(chain, |first, pages| {
            clean.for_each_run(first, pages, |start, count, is_clean| {
                if is_clean && trust_clean {
                    used_clean = true;
                    return Ok(());
                }

                if engine {
                    last = Some(bridge.engine_fill(base + (start << VRAM_PAGE_SHIFT), 0, count << VRAM_PAGE_SHIFT)?);
                    Ok(())
                } else {
                    bridge.vram_fill64(start << VRAM_PAGE_SHIFT, 0, count * words_per_page)
                }
            })
        })?;

        if !engine {
            bridge.flush_hdp()?;
        }

        // On one engine ring a later fill covers the earlier clear.
        Ok(match (last, used_clean && engine) {
            (Some(fence), _) => Some(fence),
            (None, true) => clear_fence,
            (None, false) => None,
        })
    }

    /// Writes value over every page of a VRAM placement: on the copy engine when it is
    /// ready (returning its fence), else through BAR 0. value repeats a 32-bit pattern.
    fn fill_vram<B: MemoryBridge>(&self, bridge: &mut B, chain: &Chain, value: u64) -> Result<Option<FenceRef>> {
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

        let words_per_page = VRAM_PAGE_BYTES / 8;

        self.vram.for_each_run(chain, |first, pages| {
            bridge.vram_fill64(first << VRAM_PAGE_SHIFT, value, pages * words_per_page)
        })?;

        bridge.flush_hdp()?;

        Ok(None)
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
            // Page tables come from visible VRAM by CPU, so poison visible pages by CPU and
            // leave only invisible ones to the engine, whose later users queue behind it.
            let flags = self.bos[slot].flags;
            let clear_on_free = bridge.copy_engine_ready()
                && flags & create::VRAM_CLEARED != 0
                && flags & create::VRAM_WIPE_ON_RELEASE == 0;

            // A cleared buffer is zeroed on free by the engine (amdgpu_bo_release_notify), so
            // the next cleared buffer that gets these pages need not clear them.
            let mut cleared = false;
            if clear_on_free {
                if let Ok(Some(fence)) = self.fill_vram(bridge, &chain, 0) {
                    self.clear_fence = Some(fence);
                    cleared = true;
                }
            }

            let clean = &mut self.clean;
            let _ = self.vram.for_each_run(&chain, |first, pages| {
                clean.set(first, pages, cleared);
                Ok(())
            });

            if flags & create::VRAM_WIPE_ON_RELEASE != 0 {
                if self.vram.is_visible(&chain) {
                    let words = VRAM_PAGE_BYTES / 8;
                    let _ = self.vram.for_each_run(&chain, |first, pages| {
                        bridge.vram_fill64(first << VRAM_PAGE_SHIFT, POISON, pages * words)
                    });
                    let _ = bridge.flush_hdp();
                } else {
                    let _ = self.fill_vram(bridge, &chain, POISON);
                }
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
        self.move_with::<true, B, F>(bridge, fences, id, target)
    }

    /// The move itself. Eviction moves use EVICT = false, so eviction never nests and the
    /// call graph has no cycle (the kernel stack check rejects recursion).
    pub(crate) fn move_with<const EVICT: bool, B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        target: Domain,
    ) -> Result<()> {
        let current = self.record(id)?.domain;

        // Moving within VRAM is the eviction from visible to invisible VRAM, or a move
        // into the scanout window.
        if current == target && !(target == Domain::Vram && (self.invisible_only || self.scanout_move)) {
            return Ok(());
        }

        if self.record(id)?.is_pinned() {
            return Err(Error::Busy);
        }

        self.record_mut(id)?.fences.wait(fences, Usage::Read, MOVE_IDLE_WAIT_MS)?;

        // A GART window (amdgpu_ttm_alloc_gart) follows the pages only while they are
        // GTT: leaving GTT unbinds it; whoever needs the MC address binds it again.
        if current == Domain::Gtt {
            let mut gart = core::mem::take(&mut self.bos[id.slot as usize].gart);
            let _ = self.gtt.unbind(bridge, &mut gart);
        }

        // CPU <-> GTT keeps the same pages: only the budget and GPU reachability change.
        if matches!((current, target), (Domain::Cpu, Domain::Gtt) | (Domain::Gtt, Domain::Cpu)) {
            return self.switch_system_domain(bridge, fences, id, target);
        }

        if let Some(gem) = self.record(id)?.gem.as_ref() {
            bridge.gem_unmap_cpu(gem.handle());
        }

        let old_vram = core::mem::take(&mut self.bos[id.slot as usize].vram);
        let old_pages = self.bos[id.slot as usize].pages.take();
        let old_dmem = self.bos[id.slot as usize].dmem.take();
        let old_domain = current;

        self.moving = old_domain != Domain::None;
        let placed =
            if EVICT { self.place_evicting(bridge, fences, id, target) } else { self.place_in(bridge, id, target) };
        self.moving = false;

        // A discarded buffer has nothing to copy: its new backing is already zeroed.
        if old_domain == Domain::None {
            placed?;
            return self.after_move(bridge, fences, id);
        }

        let copied = placed.and_then(|_| {
            if bridge.copy_engine_ready() {
                self.engine_copy_backing(bridge, fences, id, old_domain, &old_vram, old_pages.as_ref())
            } else {
                self.copy_backing(bridge, id, old_domain, &old_vram, old_pages.as_ref())
            }
        });

        if let Err(error) = copied {
            // Undo: drop whatever the target got and put the old backing back.
            let mut new_vram = core::mem::take(&mut self.bos[id.slot as usize].vram);
            self.vram_detached(id, &new_vram);
            self.vram.free(&mut new_vram);
            self.bos[id.slot as usize].dmem = old_dmem;

            if self.bos[id.slot as usize].pages.take().is_some() && target == Domain::Gtt {
                let pages = self.bos[id.slot as usize].pages_count();
                self.uncharge_gtt(id, pages);
            }

            let record = &mut self.bos[id.slot as usize];
            record.vram = old_vram;
            record.pages = old_pages;
            record.domain = old_domain;

            return Err(error);
        }

        let mut old_vram = old_vram;
        self.vram_detached(id, &old_vram);
        self.vram.free(&mut old_vram);
        drop(old_dmem);
        self.moved_bytes += self.bos[id.slot as usize].size;

        if old_pages.is_some() && old_domain == Domain::Gtt {
            let pages = self.bos[id.slot as usize].pages_count();
            self.uncharge_gtt(id, pages);
        }

        drop(old_pages);
        self.after_move(bridge, fences, id)
    }

    fn switch_system_domain<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        target: Domain,
    ) -> Result<()> {
        let pages = self.record(id)?.pages_count();

        if target == Domain::Gtt {
            self.charge_gtt(id, pages)?;
        } else {
            self.uncharge_gtt(id, pages);
        }

        self.record_mut(id)?.domain = target;
        self.after_move(bridge, fences, id)
    }

    /// Bumps the move counter and rewrites the buffer's PTEs in every VM.
    fn after_move<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F, id: BoId) -> Result<()> {
        self.record_mut(id)?.moves += 1;
        self.remap_bo(bridge, fences, id)
    }

    /// Copies the old backing into the new one on the copy engine (amdgpu_move_blit):
    /// system pages are reached through a temporary GART window, VRAM by MC address,
    /// one copy per VRAM run. The move waits for the copy before the window closes.
    fn engine_copy_backing<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        old_domain: Domain,
        old_vram: &Chain,
        old_pages: Option<&SystemPages>,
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
            (Domain::Vram, Domain::Vram) => return self.engine_copy_vram(bridge, fences, id, old_vram),
            _ => return Err(Error::InvalidArgument),
        };

        let mut window = self.gtt.bind(bridge, pages, cached)?;
        let gart = self.gtt.gpu_address(&window);
        let base = self.vram_start;
        let mut last = None;
        let mut offset = 0;
        let background = self.background_move;

        let issued = self.vram.for_each_run(&vram, |first, run| {
            let vram_address = base + (first << VRAM_PAGE_SHIFT);
            let system_address = gart + offset;
            let bytes = run << VRAM_PAGE_SHIFT;

            let fence = if to_vram {
                engine_copy(bridge, background, system_address, vram_address, bytes)?
            } else {
                engine_copy(bridge, background, vram_address, system_address, bytes)?
            };

            last = Some(fence);
            offset += bytes;
            Ok(())
        });

        // The window may only close once the engine is done with it.
        let waited = match last {
            Some(fence) => fences.wait(&fence, MOVE_IDLE_WAIT_MS),
            None => Ok(()),
        };

        let unbound = self.gtt.unbind(bridge, &mut window);

        issued.and(waited).and(unbound)
    }

    /// Copies one VRAM placement into another on the engine, run against run, then waits.
    fn engine_copy_vram<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
        old_vram: &Chain,
    ) -> Result<()> {
        let new_vram = self.bos[id.slot as usize].vram;
        let pages = old_vram.pages().min(new_vram.pages());
        let mut done = 0;
        let mut last = None;

        while done < pages {
            let (source, source_run) = self.vram.page_at(old_vram, done).ok_or(Error::InvalidArgument)?;
            let (target, target_run) = self.vram.page_at(&new_vram, done).ok_or(Error::InvalidArgument)?;
            let run = source_run.min(target_run).min(pages - done);

            let fence = engine_copy(
                bridge,
                self.background_move,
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

    /// Copies the old backing into the new one, page by page, through a small buffer.
    fn copy_backing<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        id: BoId,
        old_domain: Domain,
        old_vram: &Chain,
        old_pages: Option<&SystemPages>,
    ) -> Result<()> {
        let mut buffer = [0u8; COPY_CHUNK_BYTES];
        let pages = self.record(id)?.pages_count();
        let new_domain = self.record(id)?.domain;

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

            if result.is_err() {
                break;
            }
        }

        self.end_validate(start);

        result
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
        if self.file(file)?.vm.always_valid_evicted == 0 {
            return Ok(());
        }

        for slot in 0..self.bos.len() {
            let record = &self.bos[slot];

            if record.state == BoState::Live && record.vm_owner == Some(file) {
                let id = BoId { slot: slot as u32, generation: record.generation };

                if self.active_epoch != 0 {
                    self.bos[slot].reserved_epoch = self.active_epoch;
                }

                self.validate_one(bridge, fences, id)?;
            }
        }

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

        let (domain, preferred, allowed) = {
            let record = self.record(id)?;
            (record.domain, record.preferred, record.allowed)
        };

        if domain.bit() & preferred != 0 {
            return Ok(());
        }

        // amdgpu_cs_bo_validate: past the move budget, or while the buffer is in its hold
        // time, an allowed placement is good enough (RS07).
        if domain.bit() & allowed != 0 && self.hold_in_allowed(bridge, id) {
            return Ok(());
        }

        for target in [Domain::Vram, Domain::Gtt] {
            if preferred & target.bit() != 0 && self.move_to(bridge, fences, id, target).is_ok() {
                self.note_moved_in(bridge, id);
                return Ok(());
            }
        }

        if domain.bit() & allowed != 0 {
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
        if let Some(fence) = self.record_mut(id)?.kernel_fence.take() {
            fences.wait(&fence, MOVE_IDLE_WAIT_MS)?;
        }
        let record = self.record(id)?;

        if record.state != BoState::Live || index >= record.pages_count() {
            return Err(Error::InvalidArgument);
        }

        if record.domain == Domain::Vram && !self.vram.is_visible(&record.vram) {
            self.record_mut(id)?.flags |= create::CPU_ACCESS_REQUIRED;

            if self.move_to(bridge, fences, id, Domain::Gtt).is_err() {
                return Err(Error::Busy);
            }
        }

        let record = self.record(id)?;

        match record.domain {
            Domain::Vram => {
                let (page, _) = self.vram.page_at(&record.vram, index).ok_or(Error::InvalidArgument)?;
                Ok(FaultTarget::Vram { bar_offset: page << VRAM_PAGE_SHIFT })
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
}
