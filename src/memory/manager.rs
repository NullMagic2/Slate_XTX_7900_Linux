//! Module: slate_xtx::memory::manager
//! Purpose: the per-device memory manager: buffers, files, VMs and the CS interface.
//! Created: 2026-12-09
//! Ported from: amdgpu_gem.c (object create, close, free), amdgpu_object.c and the
//! amdgpu_cs.c buffer reservation steps, Linux 7.4-rc6.
//! Architecture: kernel/memory.rs holds one MemoryManager per bound device behind one
//! kernel mutex and calls it from the GEM ioctls, GEM callbacks, mmap faults and CS.
//! It owns every buffer record and VM; placement.rs and vm_update.rs add the placement
//! and page-table halves. A single lock replaces upstream's ww-mutex reservations, so
//! reserving a buffer list cannot deadlock.

use core::ops::DerefMut;

use crate::error::{Error, Result};
use crate::memory::bo::{create, BoId, BoRecord, BoRef, BoState, Domain, Metadata, Placement};
use crate::memory::bridge::MemoryBridge;
use crate::memory::extents::Extent;
use crate::memory::fences::{FenceOps, FenceSet, Usage};
use crate::memory::gtt::{GartLayout, GttManager};
use crate::memory::mappings::{Mapping, MappingArena, NIL};
use crate::memory::vm::{Directories, Directory, Vm, GPU_PAGE_BYTES, GPU_PAGE_SHIFT, NO_TABLE, VA_HOLE_MASK};
use crate::memory::vram::{VramManager, VRAM_PAGE_SHIFT};
use crate::reserve::ledger::{Client, KernelFloor, Ledger};
use crate::reserve::pressure::Throttle;
use crate::submit::fence::FenceRef;
use crate::uapi::file::FileId;

/// Default table capacities. Each is one kernel buffer sized at attach; the sizes keep
/// the whole manager near 16 MiB of RAM on a 24 GiB card.
pub const BO_CAPACITY: usize = 16384;
pub const EXTENT_CAPACITY: usize = 131072;
pub const MAPPING_CAPACITY: usize = 65536;
pub const DIRECTORY_CAPACITY: usize = 4096;
pub const METADATA_CAPACITY: usize = 1024;
pub const FILE_CAPACITY: usize = 256;

/// How long page-table changes that remove translations wait for the VM's jobs, and
/// how long a move waits for a buffer to go idle.
pub const VM_IDLE_WAIT_MS: u64 = 10_000;
pub const MOVE_IDLE_WAIT_MS: u64 = 10_000;

/// Storage types the kernel layer (kernel buffers) or the tests (Vecs) provide.
pub trait MemoryStorage {
    type Words: DerefMut<Target = [u64]>;
    type Extents: DerefMut<Target = [Extent]>;
    type Bos: DerefMut<Target = [BoRecord]>;
    type Metadata: DerefMut<Target = [Metadata]>;
    type Mappings: DerefMut<Target = [Mapping]>;
    type Directories: DerefMut<Target = [Directory]>;
    type Files: DerefMut<Target = [FileRecord]>;
    type Clients: DerefMut<Target = [Client]>;
}

/// The storage handed to MemoryManager::new.
pub struct MemoryParts<S: MemoryStorage> {
    pub vram_words: S::Words,
    pub gtt_words: S::Words,
    /// Doorbell page bitmap (doorbell::DoorbellPool::storage_words).
    pub doorbell_words: S::Words,
    /// GDS, GWS and OA bitmaps (onchip::ONCHIP_WORDS words).
    pub onchip_words: S::Words,
    pub extents: S::Extents,
    pub bos: S::Bos,
    pub metadata: S::Metadata,
    pub mappings: S::Mappings,
    pub directories: S::Directories,
    pub files: S::Files,
    /// The reserve ledger's clients (reserve::ledger::CLIENT_CAPACITY at most).
    pub clients: S::Clients,
}

/// Facts about the device the manager needs, from GMC and the probe layout.
#[derive(Clone, Copy, Debug)]
pub struct MemoryConfig<'a> {
    pub vram_bytes: u64,
    pub visible_bytes: u64,
    /// Byte ranges of VRAM already taken by firmware and the kernel floor.
    pub reserved: &'a [(u64, u64)],
    /// MC address of VRAM and its physical base (vram_start, vram_base_offset).
    pub vram_start: u64,
    pub vram_base_offset: u64,
    /// VM size in GPU pages (vm_manager.max_pfn).
    pub max_pfn: u64,
    pub gart: GartLayout,
    /// Bus address and size of the doorbell BAR, for DOORBELL-domain buffers.
    pub doorbell_bus: u64,
    pub doorbell_bytes: u64,
    pub gtt_limit_bytes: u64,
    /// The kernel VRAM floor and its scanout window (RS02), and the reserved VRAM
    /// minimum (reserve::ledger, which includes the kernel floor).
    pub floor: KernelFloor,
    pub reserved_vram: u64,
}

/// One open DRM file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FileRecord {
    pub open: bool,
    /// The struct drm_file the bridge passes for handle calls.
    pub drm_file: u64,
    pub vm: Vm,
    /// The ledger client of the process that opened the file (index plus one).
    pub client: u16,
}

/// A buffer pinned for one job; returned to unpin_job when the job's fence retires.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct JobPin {
    id: BoId,
}

/// A buffer in a CS reservation and what the job does with it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReserveEntry {
    pub bo: BoRef,
    pub usage: Usage,
}

/// A reserved buffer list. With one memory lock, reserving checks the list and keeps
/// its buffers from being released; validate and attach_fence take the same entries.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct Reservation {
    count: usize,
}

/// Counters for the debugfs memory file and the leak checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub live_bos: u32,
    pub released_bos: u32,
    pub job_pins: u64,
    pub open_files: u32,
    pub mappings: u32,
    pub directories: u32,
    pub page_tables: u32,
    pub vram_used_pages: u64,
    pub vram_visible_used_pages: u64,
    pub gtt_used_pages: u64,
}

/// The buffer a validation could not place, for the kernel log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefusedBuffer {
    pub error: Error,
    pub mib: u64,
    pub flags: u64,
    pub domain: Domain,
    pub preferred: u32,
    pub allowed: u32,
    /// Created by a desktop client.
    pub desktop: bool,
}

/// (used, capacity) of each fixed table and the room in each domain; see table_use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableUse {
    pub bos: (u32, u32),
    pub extents: (u32, u32),
    pub mappings: (u32, u32),
    pub directories: (u32, u32),
    pub vram_free_pages: u64,
    pub gtt_pages: (u64, u64),
}

/// Explicit mode for one buffer placement or move, avoiding mutable flags on MemoryManager.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MoveMode {
    pub(crate) evicting: bool,
    pub(crate) invisible_only: bool,
    pub(crate) scanout: bool,
    pub(crate) background: bool,
}

impl MoveMode {
    pub(crate) const NORMAL: MoveMode =
        MoveMode { evicting: false, invisible_only: false, scanout: false, background: false };
}

/// The memory manager of one device.
pub struct MemoryManager<S: MemoryStorage> {
    pub(crate) vram: VramManager<S::Words, S::Extents>,
    pub(crate) gtt: GttManager<S::Words>,
    pub(crate) bos: S::Bos,
    pub(crate) metadata: S::Metadata,
    pub(crate) mappings: MappingArena<S::Mappings>,
    pub(crate) directories: Directories<S::Directories>,
    pub(crate) files: S::Files,
    pub(crate) vram_start: u64,
    pub(crate) vram_base_offset: u64,
    pub(crate) max_pfn: u64,
    pub(crate) job_pins: u64,
    /// Released buffers and closed VMs waiting for their last GPU users.
    pub(crate) reap_pending: bool,
    /// Head of the singly-linked list of deferred released BOs (slot + 1, 0 for none).
    pub(crate) released_head: u32,
    /// Number of closed DRM files still waiting for in-flight VM jobs to finish.
    pub(crate) closing_files: u32,
    /// Advances on every use; BoRecord::last_use samples it.
    pub(crate) use_clock: u64,
    /// The current CS reservation, 0 when none is active.
    pub(crate) active_epoch: u64,
    /// Optional VM whose unlisted `VM_ALWAYS_VALID` buffers are protected by `active_epoch`.
    pub(crate) active_vm_owner: Option<FileId>,
    pub(crate) next_epoch: u64,
    /// Buffers moved or dropped to make room, for statistics.
    pub(crate) evictions: u64,
    pub(crate) doorbells: crate::memory::doorbell::DoorbellPool<S::Words>,
    pub(crate) doorbell_bus: u64,
    /// The LRU list of buffers, oldest use first (slot + 1, 0 for none).
    pub(crate) lru_head: u32,
    pub(crate) lru_tail: u32,
    pub(crate) onchip: crate::memory::onchip::OnChipPools<S::Words>,
    /// The protected-VRAM ledger, the move throttle and the kernel floor (M06).
    pub(crate) ledger: Ledger<S::Clients>,
    pub(crate) throttle: Throttle,
    pub(crate) floor: KernelFloor,
    /// Bytes moved since start, and the total a running CS validation may reach.
    pub(crate) moved_bytes: u64,
    pub(crate) validate_limit: u64,
    /// Set by evictions and pressure fallbacks; the restore work runs while it is set.
    pub(crate) restore_armed: bool,
    /// The buffer whose validation last failed, for the kernel log.
    pub(crate) last_refused: Option<RefusedBuffer>,
    /// An eviction found only buffers of files whose user queues run and asked for
    /// their suspension: the placement that failed can succeed once they are off.
    pub(crate) suspension_requested: bool,
    /// VRAM pages currently held inside the scanout window.
    pub(crate) scanout_pages: u64,
    /// Set when restore skipped buffers only their owners' context may move back.
    pub(crate) owner_restore_pending: bool,
    bo_hint: usize,
}

impl<S: MemoryStorage> MemoryManager<S> {
    /// Kept out of line so its frame never adds to the callers' stack (kernel budget).
    #[inline(never)]
    pub fn new(mut parts: MemoryParts<S>, config: &MemoryConfig) -> Result<Self> {
        if parts.bos.is_empty() || parts.files.is_empty() || parts.metadata.len() < 2 {
            return Err(Error::InvalidArgument);
        }

        for record in parts.bos.iter_mut() {
            *record = BoRecord::default();
        }

        for record in parts.metadata.iter_mut() {
            *record = Metadata::default();
        }

        for record in parts.files.iter_mut() {
            *record = FileRecord::default();
        }

        let vram = VramManager::new(
            parts.vram_words,
            parts.extents,
            config.vram_bytes,
            config.visible_bytes,
            config.reserved,
        )?;
        let gtt = GttManager::new(parts.gtt_words, config.gart, config.gtt_limit_bytes)?;
        let ledger = Ledger::new(parts.clients, config.vram_bytes, config.floor.total(), config.reserved_vram)?;

        Ok(MemoryManager {
            vram,
            gtt,
            bos: parts.bos,
            metadata: parts.metadata,
            mappings: MappingArena::new(parts.mappings)?,
            directories: Directories::new(parts.directories)?,
            files: parts.files,
            vram_start: config.vram_start,
            vram_base_offset: config.vram_base_offset,
            max_pfn: config.max_pfn,
            job_pins: 0,
            reap_pending: false,
            released_head: 0,
            closing_files: 0,
            use_clock: 0,
            active_epoch: 0,
            active_vm_owner: None,
            next_epoch: 0,
            evictions: 0,
            doorbells: crate::memory::doorbell::DoorbellPool::new(parts.doorbell_words, config.doorbell_bytes)?,
            doorbell_bus: config.doorbell_bus,
            lru_head: 0,
            lru_tail: 0,
            onchip: crate::memory::onchip::OnChipPools::new(parts.onchip_words)?,
            ledger,
            throttle: Throttle::default(),
            floor: config.floor,
            moved_bytes: 0,
            validate_limit: u64::MAX,
            restore_armed: false,
            suspension_requested: false,
            last_refused: None,
            scanout_pages: 0,
            owner_restore_pending: false,
            bo_hint: 0,
        })
    }

    /// How full each fixed table and each memory domain is, for the log line of a
    /// submission that ran out of memory.
    /// True once after an eviction asked user queues to suspend instead of moving a
    /// buffer. TTM waits on the eviction fence there; the caller drops the memory lock,
    /// waits and tries its placement again.
    pub fn take_suspension_requested(&mut self) -> bool {
        core::mem::take(&mut self.suspension_requested)
    }

    /// The buffer whose validation last failed.
    pub fn peek_last_refused(&self) -> Option<RefusedBuffer> {
        self.last_refused
    }

    pub(crate) fn note_refused_buffer(&mut self, id: BoId, error: Error) {
        if let Ok(record) = self.record(id) {
            self.last_refused = Some(RefusedBuffer {
                error,
                mib: record.size >> 20,
                flags: record.flags,
                domain: record.domain,
                preferred: record.preferred,
                allowed: record.allowed,
                desktop: self.ledger.is_desktop(crate::reserve::ledger::ClientId::from_raw(record.client)),
            });
        }
    }

    pub fn table_use(&self) -> TableUse {
        TableUse {
            bos: (self.bos.iter().filter(|record| record.state != BoState::Free).count() as u32, self.bos.len() as u32),
            extents: (self.vram.extents_used(), self.vram.extents_capacity()),
            mappings: (self.mappings.used(), self.mappings.used() + self.mappings.free_count()),
            directories: (self.directories.used(), self.directories.capacity()),
            vram_free_pages: self.vram.free_pages(),
            gtt_pages: (self.gtt.used_pages(), self.gtt.limit_pages()),
        }
    }

    pub fn stats(&self) -> MemoryStats {
        let mut stats = MemoryStats {
            job_pins: self.job_pins,
            mappings: self.mappings.used(),
            directories: self.directories.used(),
            vram_used_pages: self.vram.used_pages(),
            vram_visible_used_pages: self.vram.visible_used_pages(),
            gtt_used_pages: self.gtt.used_pages(),
            ..MemoryStats::default()
        };

        for record in self.bos.iter() {
            match record.state {
                BoState::Live => stats.live_bos += 1,
                BoState::Released => stats.released_bos += 1,
                BoState::Free => {}
            }
        }

        for file in self.files.iter().filter(|file| file.open) {
            stats.open_files += 1;
            stats.page_tables += file.vm.page_tables;
        }

        stats
    }

    pub fn vram(&self) -> &VramManager<S::Words, S::Extents> {
        &self.vram
    }

    /// RAS page retirement (OB03): see VramManager::retire_page.
    pub fn retire_vram_page(&mut self, page: u64) -> Result<bool> {
        self.vram.retire_page(page)
    }

    pub fn gtt(&self) -> &GttManager<S::Words> {
        &self.gtt
    }

    // ---- files

    /// Opens a file and creates its VM with a root directory (amdgpu_driver_open_kms).
    pub fn file_open<B: MemoryBridge>(&mut self, bridge: &mut B, drm_file: u64) -> Result<FileId> {
        // A closed file can still own an in-flight page directory.
        let index = self.files.iter().position(|file| !file.open && file.vm.root == NO_TABLE).ok_or(Error::OutOfMemory)?;
        let file = FileId(index as u32);
        let mut vm = Vm { valid: true, ..Vm::default() };

        self.create_root(bridge, &mut vm)?;
        self.files[index] = FileRecord { open: true, drm_file, vm, client: 0 };

        Ok(file)
    }

    pub(crate) fn file(&self, file: FileId) -> Result<&FileRecord> {
        self.files.get(file.index()).filter(|record| record.open).ok_or(Error::NoEntry)
    }

    pub(crate) fn file_mut(&mut self, file: FileId) -> Result<&mut FileRecord> {
        self.files.get_mut(file.index()).filter(|record| record.open).ok_or(Error::NoEntry)
    }

    /// Close the file without waiting under the shared memory lock.
    /// The reaper keeps the VM and its buffer links until its GPU work retires.
    pub fn file_close<B: MemoryBridge, F: FenceOps>(&mut self, _bridge: &mut B, fences: &mut F, file: FileId) {
        let Ok(record) = self.file_mut(file) else { return };
        record.open = false;
        record.drm_file = 0;
        if record.vm.fences.is_idle(fences, Usage::Read) {
            self.finish_close(file);
        } else {
            self.closing_files += 1;
            self.reap_pending = true;
        }
    }

    fn finish_close(&mut self, file: FileId) {
        let mut root = self.files[file.index()].vm.mappings;

        while root != NIL {
            let index = self.mappings.first(root);
            self.drop_mapping(&mut root, index);
        }

        self.destroy_tables(self.files[file.index()].vm.root);
        self.detach_client(file);
        self.files[file.index()] = FileRecord::default();
    }

    /// The struct drm_file of an open file, for handle and syncobj calls.
    pub fn drm_file(&self, file: FileId) -> Result<u64> {
        Ok(self.file(file)?.drm_file)
    }

    /// The VM of an open file.
    pub fn vm(&self, file: FileId) -> Result<&Vm> {
        Ok(&self.file(file)?.vm)
    }

    // ---- buffer records

    pub(crate) fn record(&self, id: BoId) -> Result<&BoRecord> {
        let record = self.bos.get(id.slot as usize).ok_or(Error::NoEntry)?;

        if record.generation != id.generation || record.state == BoState::Free {
            return Err(Error::NoEntry);
        }

        Ok(record)
    }

    pub(crate) fn record_mut(&mut self, id: BoId) -> Result<&mut BoRecord> {
        let record = self.bos.get_mut(id.slot as usize).ok_or(Error::NoEntry)?;

        if record.generation != id.generation || record.state == BoState::Free {
            return Err(Error::NoEntry);
        }

        Ok(record)
    }

    /// Takes a free record slot; the record stays Free until create fills it.
    pub(crate) fn take_slot(&mut self) -> Result<BoId> {
        let count = self.bos.len();

        for step in 0..count {
            let slot = (self.bo_hint + step) % count;

            if self.bos[slot].state == BoState::Free {
                self.bo_hint = slot + 1;
                let generation = self.bos[slot].generation.wrapping_add(1);
                self.bos[slot] = BoRecord { generation, ..BoRecord::default() };

                return Ok(BoId { slot: slot as u32, generation });
            }
        }

        Err(Error::OutOfMemory)
    }

    /// Empties a record whose backing and mappings are gone; the generation stays so
    /// old ids never match the next buffer in the slot.
    pub(crate) fn clear_slot(&mut self, id: BoId) {
        let metadata = self.bos[id.slot as usize].metadata;

        if metadata != 0 {
            self.metadata[metadata as usize] = Metadata::default();
        }

        self.lru_unlink(id.slot as usize);
        self.bos[id.slot as usize] = BoRecord { generation: id.generation, ..BoRecord::default() };
    }

    /// Takes a record out of the LRU list.
    pub(crate) fn lru_unlink(&mut self, slot: usize) {
        if !self.bos[slot].in_lru {
            return;
        }

        let (prev, next) = (self.bos[slot].lru_prev, self.bos[slot].lru_next);

        if prev == 0 {
            self.lru_head = next;
        } else {
            self.bos[prev as usize - 1].lru_next = next;
        }

        if next == 0 {
            self.lru_tail = prev;
        } else {
            self.bos[next as usize - 1].lru_prev = prev;
        }

        let record = &mut self.bos[slot];
        record.lru_prev = 0;
        record.lru_next = 0;
        record.in_lru = false;
    }

    /// Puts a record at the young end of the LRU list.
    fn lru_append(&mut self, slot: usize) {
        let link = slot as u32 + 1;

        self.bos[slot].lru_prev = self.lru_tail;
        self.bos[slot].lru_next = 0;
        self.bos[slot].in_lru = true;

        if self.lru_tail == 0 {
            self.lru_head = link;
        } else {
            self.bos[self.lru_tail as usize - 1].lru_next = link;
        }

        self.lru_tail = link;
    }

    /// The creation alignment in bytes (GEM_OP GET_GEM_CREATE_INFO).
    pub fn alignment(&self, id: BoId) -> Result<u64> {
        Ok(self.record(id)?.alignment)
    }

    /// The id of the live buffer in a table slot, for queued GEM free notifications.
    pub fn live_id(&self, slot: usize) -> Option<BoId> {
        let record = self.bos.get(slot)?;

        (record.state == BoState::Live).then_some(BoId { slot: slot as u32, generation: record.generation })
    }

    /// Prepares teardown while files may still hold buffers: every CPU mapping is
    /// zapped, so dropping the manager frees no page a process can still reach.
    pub fn shutdown<B: MemoryBridge>(&mut self, bridge: &mut B) {
        for record in self.bos.iter() {
            if let (BoState::Live, Some(gem)) = (record.state, record.gem.as_ref()) {
                bridge.gem_unmap_cpu(gem.handle());
            }
        }
    }

    /// What callers see of a live buffer.
    pub fn bo_ref(&self, id: BoId) -> Result<BoRef> {
        let record = self.record(id)?;

        if record.state != BoState::Live {
            return Err(Error::NoEntry);
        }

        Ok(self.describe(id, record))
    }

    fn describe(&self, id: BoId, record: &BoRecord) -> BoRef {
        let mut placement = Placement { domain: record.domain, offset: 0, contiguous: false };
        let mut gpu_address = None;

        match record.domain {
            Domain::Vram => {
                if let Some((first, _)) = self.vram.extents().first(&record.vram) {
                    placement.offset = first << VRAM_PAGE_SHIFT;
                    placement.contiguous = self.vram.extents().is_contiguous(&record.vram);

                    if placement.contiguous {
                        gpu_address = Some(self.vram_start + placement.offset);
                    }
                }
            }
            // amdgpu_bo_gpu_offset of an on-chip buffer is its first unit << PAGE_SHIFT.
            // The byte offset in the doorbell BAR; user queues derive doorbell indices.
            Domain::Doorbell => {
                placement.offset = (record.onchip_start as u64) * crate::memory::doorbell::DOORBELL_PAGE_BYTES;
                placement.contiguous = true;
                gpu_address = Some(self.doorbell_bus + placement.offset);
            }
            Domain::OnChip(_) => {
                placement.offset = (record.onchip_start as u64) << VRAM_PAGE_SHIFT;
                placement.contiguous = true;
                gpu_address = Some(placement.offset);
            }
            Domain::Gtt if record.gart.pages > 0 => {
                gpu_address = Some(self.gtt.gpu_address(&record.gart));
            }
            _ => {}
        }

        BoRef::new(id, record, placement, gpu_address)
    }

    /// Borrowed under the memory lock. The DRM submission takes its own reference
    /// before releasing this lock to acquire the reservation objects.
    pub fn gem_handle(&self, id: BoId) -> Result<u64> {
        self.record(id)?.gem.as_ref().map(|gem| gem.handle()).ok_or(Error::NoEntry)
    }

    /// Resolves a userspace handle of a file to its buffer (drm_gem_object_lookup).
    pub fn lookup<B: MemoryBridge>(&self, bridge: &mut B, file: FileId, handle: u32) -> Result<BoRef> {
        let drm_file = self.file(file)?.drm_file;
        let raw = bridge.gem_lookup(drm_file, handle)?;
        let id = BoId::from_raw(raw).ok_or(Error::NoEntry)?;

        self.bo_ref(id)
    }

    /// The GEM object's last reference is gone (drm_gem_object_funcs.free, noted by the
    /// bridge without the lock). Its C object goes now; the memory goes once no job
    /// holds or uses it (amdgpu_bo_release_notify, then TTM's delayed destroy).
    pub fn gem_released<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F, id: BoId) {
        match self.record_mut(id) {
            Ok(record) if record.state == BoState::Live => {
                record.state = BoState::Released;
                record.gem = None;

                // An import's permanent pin only kept it in place while it was in use.
                if record.imported {
                    record.pins = record.pins.saturating_sub(1);
                }
            }
            _ => return,
        }

        self.reap_or_defer(bridge, fences, id);
    }

    /// Tears down a released record once its GPU users have finished.
    pub(crate) fn reap_or_defer<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F, id: BoId) {
        if self.record(id).is_ok_and(|record| record.state == BoState::Released) && !self.try_destroy(bridge, fences, id) {
            self.queue_released(id.slot as usize);
        }
    }

    fn queue_released(&mut self, slot: usize) {
        if !self.bos[slot].in_released {
            self.lru_unlink(slot);
            self.bos[slot].lru_next = self.released_head;
            self.bos[slot].in_released = true;
            self.released_head = slot as u32 + 1;
        }
        self.reap_pending = true;
    }

    /// A userspace handle of a file was closed (amdgpu_gem_object_close): the file's
    /// mappings of that buffer go. A file holding a second handle to the same buffer
    /// loses them too; Mesa keeps one handle per buffer.
    pub fn gem_closed<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F, file: FileId, id: BoId) {
        let _ = self.gem_closed_step(bridge, fences, file, id);
    }

    /// Non-blocking step of `gem_closed`: propagates `Error::Again` when `fences` asks
    /// the caller to drop the global memory mutex before sleeping on a busy VM.
    pub fn gem_closed_step<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        id: BoId,
    ) -> Result<()> {
        self.handle_closed(file, id);

        let mut cursor = match self.record(id) {
            Ok(record) => record.mappings,
            Err(_) => return Ok(()),
        };

        while cursor != NIL {
            let index = cursor;
            cursor = self.mappings.next_of_bo(index);

            if self.mappings.get(index).file == file {
                match self.unmap_one(bridge, fences, file, index) {
                    Ok(()) => {}
                    Err(Error::Again) => return Err(Error::Again),
                    Err(_) => {}
                }
            }
        }
        Ok(())
    }

    /// Frees a released buffer once nothing holds or uses it; false when it must wait.
    pub(crate) fn try_destroy<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        id: BoId,
    ) -> bool {
        let idle = match self.record_mut(id) {
            Ok(record) if record.state == BoState::Released && !record.is_pinned() => {
                let clear_idle = record.kernel_fence.is_none_or(|clear| fences.is_signaled(&clear));
                if clear_idle {
                    record.kernel_fence = None;
                }
                clear_idle && record.fences.is_idle(fences, Usage::Read)
            }
            _ => false,
        };

        if !idle || self.user_queues_running(bridge, id, false) {
            return false;
        }

        // VM-only submissions have no per-buffer fence. Keep the backing
        // linked until each VM is idle and its translation has been removed.
        // Never sleep on a busy job during an unrelated client's reap.
        while self.bos[id.slot as usize].mappings != NIL {
            let index = self.bos[id.slot as usize].mappings;
            let file = self.mappings.get(index).file;
            if !self.file_mut(file).is_ok_and(|record| record.vm.fences.is_idle(fences, Usage::Read))
                || self.unmap_one(bridge, fences, file, index).is_err()
            {
                return false;
            }
        }

        // Wipe VRAM_WIPE_ON_RELEASE allocations asynchronously on the copy engine so
        // releasing multi-GiB KFD buffers never stalls the global memory lock on CPU
        // BAR 0 writes, and keep the extents owned until the wipe fence signals.
        let slot = id.slot as usize;
        if self.bos[slot].flags & create::VRAM_WIPE_ON_RELEASE != 0
            && !self.bos[slot].vram.is_empty()
            && bridge.copy_engine_ready()
        {
            let chain = self.bos[slot].vram;
            match self.fill_vram(bridge, &chain, crate::memory::placement::POISON) {
                Ok(Some(fence)) => {
                    let record = &mut self.bos[slot];
                    record.flags &= !create::VRAM_WIPE_ON_RELEASE;
                    record.kernel_fence = Some(fence);
                    return false;
                }
                Ok(None) => {
                    self.bos[slot].flags &= !create::VRAM_WIPE_ON_RELEASE;
                }
                Err(_) => {}
            }
        }

        self.free_backing(bridge, id);
        self.clear_slot(id);

        true
    }

    /// True when at least one released buffer (including async VRAM wipes) or closing VM
    /// is waiting for `reap` once its fences signal.
    pub fn has_reap_pending(&self) -> bool {
        self.reap_pending
    }

    /// Frees released buffers whose jobs have finished; called before each locked
    /// operation, like TTM's delayed-destroy worker. Walks only the deferred-released
    /// list (O(k)) instead of the entire BO table.
    pub fn reap<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F) -> u32 {
        if !core::mem::take(&mut self.reap_pending) {
            return 0;
        }
        // Drop retired VM links first so their buffers can go in this sweep.
        if self.closing_files != 0 {
            for index in 0..self.files.len() {
                let file = &mut self.files[index];
                if !file.open && file.vm.root != NO_TABLE {
                    if file.vm.fences.is_idle(fences, Usage::Read) {
                        self.finish_close(FileId(index as u32));
                        self.closing_files = self.closing_files.saturating_sub(1);
                    } else {
                        self.reap_pending = true;
                    }
                }
            }
        }

        let mut freed = 0;
        let mut cursor = core::mem::take(&mut self.released_head);
        let mut remaining = 0u32;

        while cursor != 0 {
            let slot = cursor as usize - 1;
            cursor = self.bos[slot].lru_next;
            self.bos[slot].lru_next = 0;
            self.bos[slot].in_released = false;

            if self.bos[slot].state != BoState::Released {
                continue;
            }

            let id = BoId { slot: slot as u32, generation: self.bos[slot].generation };

            if self.try_destroy(bridge, fences, id) {
                freed += 1;
            } else {
                self.bos[slot].lru_next = remaining;
                self.bos[slot].in_released = true;
                remaining = slot as u32 + 1;
                self.reap_pending = true;
            }
        }

        self.released_head = remaining;
        freed
    }

    // ---- job pins and reservations

    /// Keeps a buffer alive and in place until the job that uses it retires.
    pub fn pin_for_job(&mut self, bo: &BoRef) -> Result<JobPin> {
        let record = self.record_mut(bo.id)?;

        if record.state != BoState::Live {
            return Err(Error::NoEntry);
        }

        record.job_pins += 1;
        self.job_pins += 1;

        Ok(JobPin { id: bo.id })
    }

    /// Releases a job pin; a buffer whose handles are gone is freed when idle.
    pub fn unpin_job<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F, pin: JobPin) {
        if let Ok(record) = self.record_mut(pin.id) {
            record.job_pins = record.job_pins.saturating_sub(1);
            self.job_pins = self.job_pins.saturating_sub(1);
        }

        self.reap_or_defer(bridge, fences, pin.id);
    }

    /// Checks that every listed buffer is still live (amdgpu_cs_parser_bos) and marks
    /// them, so validating one entry never evicts another entry of the same job.
    pub fn reserve(&mut self, entries: &[ReserveEntry]) -> Result<Reservation> {
        for entry in entries {
            self.bo_ref(entry.bo.id)?;
        }

        self.next_epoch += 1;
        self.active_epoch = self.next_epoch;
        self.active_vm_owner = None;

        for entry in entries {
            self.record_mut(entry.bo.id)?.reserved_epoch = self.active_epoch;
        }

        Ok(Reservation { count: entries.len() })
    }

    /// True while `record` belongs to the active CS reservation (either explicitly listed
    /// or a `VM_ALWAYS_VALID` buffer owned by the reserving VM).
    #[inline]
    pub(crate) fn is_reserved(&self, record: &BoRecord) -> bool {
        self.active_epoch != 0
            && (record.reserved_epoch == self.active_epoch
                || (self.active_vm_owner.is_some() && record.vm_owner == self.active_vm_owner))
    }

    /// Advances the use clock and stamps a buffer with it.
    pub(crate) fn touch(&mut self, id: BoId) {
        self.use_clock += 1;
        let clock = self.use_clock;

        let slot = id.slot as usize;

        if self.bos.get(slot).is_some_and(|record| record.generation == id.generation && !record.in_released) {
            self.bos[slot].last_use = clock;

            // ttm_bo_move_to_lru_tail: used buffers go to the young end in O(1).
            self.lru_unlink(slot);
            self.lru_append(slot);
        }
    }

    pub(crate) fn check_reservation(reservation: &Reservation, entries: &[ReserveEntry]) -> Result<()> {
        if reservation.count != entries.len() {
            return Err(Error::InvalidArgument);
        }

        Ok(())
    }

    /// Adds a job fence to every reserved buffer and to the file's VM, which also
    /// covers VM_ALWAYS_VALID buffers (amdgpu_cs_submit adds it to each resv).
    pub fn attach_fence<F: FenceOps>(
        &mut self,
        fences: &mut F,
        reservation: &Reservation,
        entries: &[ReserveEntry],
        file: FileId,
        fence: &FenceRef,
    ) -> Result<()> {
        self.reserve_fences(reservation, entries, file, &[fence.ring()], Some(fences))?;
        self.file_mut(file)?.vm.fences.add_reserved(fence, Usage::Read)?;
        for entry in entries {
            self.record_mut(entry.bo.id)?.fences.add_reserved(fence, entry.usage)?;
        }
        Ok(())
    }

    /// Validate all destinations before publishing anything. A failed wait
    /// may retire older work but cannot leave a half-attached submission.
    pub fn reserve_fences<F: FenceOps>(
        &mut self,
        reservation: &Reservation,
        entries: &[ReserveEntry],
        file: FileId,
        timelines: &[u32],
        mut ops: Option<&mut F>,
    ) -> Result<()> {
        Self::check_reservation(reservation, entries)?;
        self.file_mut(file)?.vm.fences.reserve(timelines, ops.as_deref_mut())?;
        for entry in entries {
            self.record_mut(entry.bo.id)?.fences.reserve(timelines, ops.as_deref_mut())?;
        }
        Ok(())
    }

    /// Ends a reservation. Nothing is held besides the lock, so this only consumes it.
    pub fn release(&mut self, reservation: Reservation) {
        let _ = reservation;
        self.active_epoch = 0;
        self.active_vm_owner = None;
    }

    /// Calls visit with each pending fence of a buffer, for job dependencies.
    pub fn for_each_fence<V: FnMut(&FenceRef, bool)>(&self, id: BoId, visit: V) -> Result<()> {
        self.record(id)?.fences.for_each(visit);

        Ok(())
    }

    /// Consumes a VM's one-shot flag recording that an unlisted `VM_ALWAYS_VALID`
    /// SDMA clear completed since the previous CS and still needs one cache acquire.
    pub fn take_clear_sync_pending(&mut self, file: FileId) -> Result<bool> {
        Ok(core::mem::take(&mut self.file_mut(file)?.vm.clear_sync_pending))
    }

    /// Returns a buffer's kernel clear/copy fence for CS dependency collection.
    /// Once the fence has signaled, clears `kernel_fence` and removes that completed
    /// fence from `record.fences`, returning it one final time so the consuming CS
    /// performs its cache invalidation without stalling every later CS forever.
    pub fn consume_kernel_fence<F: FenceOps>(&mut self, id: BoId, fences: &mut F) -> Result<Option<FenceRef>> {
        let clear = self.record(id)?.kernel_fence;
        if let Some(fence) = clear {
            if fences.is_signaled(&fence) {
                let record = self.record_mut(id)?;
                record.kernel_fence = None;
                record.fences.remove_up_to(&fence);
            }
        }
        Ok(clear)
    }

    /// Removes already-signaled external/kernel fences from a CS reservation's buffers
    /// after the current submission has consumed them for its one-shot cache sync.
    pub fn prune_consumed_fences(&mut self, entries: &[ReserveEntry], consumed: &[FenceRef]) {
        if consumed.is_empty() {
            return;
        }
        for entry in entries {
            if let Ok(record) = self.record_mut(entry.bo.id) {
                for fence in consumed {
                    record.fences.remove_up_to(fence);
                }
            }
        }
    }

    /// Backing changes for this exact allocation, for fault diagnostics.
    pub fn bo_moves(&self, id: BoId) -> Result<u64> {
        Ok(self.record(id)?.moves)
    }

    /// Bytes moved between domains and buffers evicted since start (INFO NUM_BYTES_MOVED
    /// and NUM_EVICTIONS).
    pub fn move_counters(&self) -> (u64, u64) {
        (self.moved_bytes, self.evictions)
    }

    // ---- CS view of a VM

    /// The mapping containing va: its buffer, the byte offset of va in the buffer and
    /// the mapping flags (amdgpu_cs_find_mapping). PRT mappings have no buffer.
    pub fn find_mapping(&self, file: FileId, va: u64) -> Result<Option<(Option<BoRef>, u64, u32)>> {
        let vm = &self.file(file)?.vm;
        let page = (va & VA_HOLE_MASK) >> GPU_PAGE_SHIFT;
        let index = match self.mappings.find(vm.mappings, page) {
            Some(index) => index,
            None => return Ok(None),
        };

        let mapping = self.mappings.get(index);
        let offset = mapping.offset + ((va & VA_HOLE_MASK) - mapping.start * GPU_PAGE_BYTES);
        let bo = match mapping.bo {
            Some(id) => Some(self.record(id).map(|record| self.describe(id, record))?),
            None => None,
        };

        Ok(Some((bo, offset, mapping.flags)))
    }

    /// Bytes from va to the end of the mapping holding it (amdgpu_cs_find_mapping's
    /// (map->last + 1) * AMDGPU_GPU_PAGE_SIZE - va); EINVAL when nothing is mapped there.
    pub fn mapped_bytes_from(&self, file: FileId, va: u64) -> Result<u64> {
        let vm = &self.file(file)?.vm;
        let va = va & VA_HOLE_MASK;
        let index = self.mappings.find(vm.mappings, va >> GPU_PAGE_SHIFT).ok_or(Error::InvalidArgument)?;
        let mapping = self.mappings.get(index);
        Ok((mapping.last + 1) * GPU_PAGE_BYTES - va)
    }

    /// Reads or writes bytes at offset inside a buffer in VRAM or system pages.
    pub(crate) fn access_bo_bytes<B: MemoryBridge>(
        &self,
        bridge: &mut B,
        id: BoId,
        mut offset: u64,
        bytes: &mut [u8],
        write: bool,
    ) -> Result<()> {
        let record = self.record(id)?;
        let end = offset.checked_add(bytes.len() as u64).ok_or(Error::InvalidArgument)?;
        if end > record.size {
            return Err(Error::InvalidArgument);
        }

        let mut done = 0;
        let page_bytes = 1u64 << VRAM_PAGE_SHIFT;

        while done < bytes.len() {
            let within = offset & (page_bytes - 1);
            let chunk = ((page_bytes - within) as usize).min(bytes.len() - done);
            let slice = &mut bytes[done..done + chunk];
            match (record.domain, record.pages.as_ref()) {
                (Domain::Vram, _) => {
                    let (vram_page, _) =
                        self.vram.page_at(&record.vram, offset >> VRAM_PAGE_SHIFT).ok_or(Error::InvalidArgument)?;
                    let address = (vram_page << VRAM_PAGE_SHIFT) + within;
                    if write {
                        bridge.vram_write(address, slice)?;
                    } else {
                        bridge.vram_read(address, slice)?;
                    }
                }
                (Domain::Gtt | Domain::Cpu, Some(pages)) => {
                    if write {
                        bridge.pages_write(pages.handle(), offset, slice)?;
                    } else {
                        bridge.pages_read(pages.handle(), offset, slice)?;
                    }
                }
                _ => return Err(Error::InvalidArgument),
            }
            offset += chunk as u64;
            done += chunk;
        }

        Ok(())
    }

    /// Reads a mapped buffer through the CPU at a GPU VA (amdgpu_cs_find_mapping, then
    /// amdgpu_bo_kmap): the video CS checks read IBs and decode messages this way. The
    /// range must lie inside one mapping of a buffer in VRAM or system pages.
    pub fn read_va<B: MemoryBridge>(&self, bridge: &mut B, file: FileId, va: u64, out: &mut [u8]) -> Result<()> {
        let vm = &self.file(file)?.vm;
        let va = va & VA_HOLE_MASK;
        let index = self.mappings.find(vm.mappings, va >> GPU_PAGE_SHIFT).ok_or(Error::InvalidArgument)?;
        let mapping = self.mappings.get(index);
        let end = va.checked_add(out.len() as u64).ok_or(Error::InvalidArgument)?;
        if end > (mapping.last + 1) * GPU_PAGE_BYTES {
            return Err(Error::InvalidArgument);
        }

        let id = mapping.bo.ok_or(Error::InvalidArgument)?;
        let offset = mapping.offset + (va - mapping.start * GPU_PAGE_BYTES);
        self.access_bo_bytes(bridge, id, offset, out, false)
    }

    /// Page-table updates still owed before a job may run; None while tables are
    /// written by CPU, which completes them inside the ioctl.
    pub fn update_pending(&self, file: FileId) -> Result<Option<FenceRef>> {
        self.file(file)?;

        Ok(None)
    }

    // ---- metadata

    /// GEM_METADATA SET (amdgpu_bo_set_tiling_flags and amdgpu_bo_set_metadata).
    pub fn set_metadata(&mut self, id: BoId, tiling: u64, flags: u64, data: &[u32], size_bytes: u32) -> Result<()> {
        crate::memory::bo::check_metadata_size(size_bytes)?;

        let slot = self.record(id)?.metadata;

        if size_bytes == 0 {
            if slot != 0 {
                self.metadata[slot as usize] = Metadata::default();
            }

            let record = self.record_mut(id)?;
            record.metadata = 0;
            record.tiling = tiling;

            return Ok(());
        }

        let slot = if slot != 0 {
            slot
        } else {
            let free = (1..self.metadata.len()).find(|&index| !self.metadata[index].in_use);
            free.ok_or(Error::OutOfMemory)? as u32
        };

        let entry = &mut self.metadata[slot as usize];
        *entry = Metadata { in_use: true, flags, size_bytes, ..Metadata::default() };
        let dwords = (size_bytes as usize).div_ceil(4).min(entry.data.len()).min(data.len());
        entry.data[..dwords].copy_from_slice(&data[..dwords]);

        let record = self.record_mut(id)?;
        record.metadata = slot;
        record.tiling = tiling;

        Ok(())
    }

    /// GEM_METADATA GET: tiling, flags, size and the stored bytes.
    pub fn metadata(&self, id: BoId) -> Result<(u64, Metadata)> {
        let record = self.record(id)?;
        let metadata = if record.metadata == 0 { Metadata::default() } else { self.metadata[record.metadata as usize] };

        Ok((record.tiling, metadata))
    }

    // ---- waits

    /// The fences GEM_WAIT_IDLE waits for (DMA_RESV_USAGE_READ): the buffer's, plus its
    /// VM's for a VM_ALWAYS_VALID buffer, which shares the VM's reservation. They are
    /// copied out so the wait runs without the memory lock.
    pub fn idle_fences(&self, id: BoId) -> Result<(FenceSet, FenceSet)> {
        let record = self.record(id)?;
        let vm = match record.vm_owner {
            Some(file) => self.file(file).map(|file| file.vm.fences.clone()).unwrap_or_default(),
            None => FenceSet::EMPTY,
        };

        let mut own = record.fences.clone();
        if let Some(clear) = record.kernel_fence {
            let _ = own.add_fresh(&clear, Usage::Write);
        }
        Ok((own, vm))
    }

    /// Extreme last-resort RAM OOM containment: selects a non-desktop memory hog PID
    /// only when a VRAM/GTT buffer allocation fails with OutOfMemory after exhausting
    /// both VRAM and GTT/system RAM capacity. Desktop clients are never returned.
    pub fn last_resort_oom_victim(
        &self,
        caller_file: FileId,
        requested_bytes: u64,
        available_ram_bytes: u64,
    ) -> Option<u64> {
        const LOW_RAM_FLOOR_BYTES: u64 = 512 << 20;
        const CRITICAL_RAM_FLOOR_BYTES: u64 = 256 << 20;
        const MIN_CLIENT_RESIDENT_BYTES: u64 = 256 << 20;
        const MIN_HOG_RESIDENT_BYTES: u64 = 1 << 30;

        if requested_bytes == 0 {
            return None;
        }
        let info = self.memory_info();
        if requested_bytes >= info.vram_usable.max(info.gtt_usable) {
            return None;
        }
        let gtt_avail_bytes = self.gtt.available_for(false) << VRAM_PAGE_SHIFT;
        if available_ram_bytes >= requested_bytes.max(LOW_RAM_FLOOR_BYTES) && gtt_avail_bytes >= requested_bytes {
            return None;
        }

        let caller_raw = self.file(caller_file).ok().map(|f| f.client).unwrap_or(0);
        let client_resident_bytes = |raw: u16| -> u64 {
            if raw == 0 {
                return 0;
            }
            let mut sum = 0u64;
            for record in self.bos.iter() {
                if record.state == BoState::Live
                    && record.client == raw
                    && matches!(record.domain, Domain::Vram | Domain::Gtt)
                {
                    sum = sum.saturating_add(record.size);
                }
            }
            sum
        };

        for (cid, client) in self.ledger.clients() {
            if cid.to_raw() == caller_raw {
                if !client.is_desktop() && client.key > 1 {
                    let held = client_resident_bytes(caller_raw);
                    if held >= MIN_CLIENT_RESIDENT_BYTES
                        || (held > 0 && available_ram_bytes < CRITICAL_RAM_FLOOR_BYTES)
                    {
                        return Some(client.key);
                    }
                }
                break;
            }
        }

        let pool_capacity = info.vram_usable.saturating_add(info.gtt_usable);
        let mut largest: Option<(u64, u64)> = None;
        for (cid, client) in self.ledger.clients() {
            if client.is_desktop() || client.key <= 1 {
                continue;
            }
            let held = client_resident_bytes(cid.to_raw());
            if held >= MIN_HOG_RESIDENT_BYTES
                && (held.saturating_mul(2) >= pool_capacity || available_ram_bytes < LOW_RAM_FLOOR_BYTES)
                && largest.is_none_or(|(best, _)| held > best)
            {
                largest = Some((held, client.key));
            }
        }
        largest.map(|(_, pid)| pid)
    }
}

/// Waits for fence sets taken with idle_fences; true when still busy at the timeout.
pub fn wait_fence_sets<F: FenceOps>(fences: &mut F, sets: &mut [FenceSet], timeout_ms: u64) -> Result<bool> {
    for set in sets.iter_mut() {
        match set.wait(fences, Usage::Read, timeout_ms) {
            Ok(()) => {}
            Err(Error::TimedOut) => return Ok(true),
            Err(error) => return Err(error),
        }
    }

    Ok(false)
}

impl BoRef {
    pub(crate) fn new(id: BoId, record: &BoRecord, placement: Placement, gpu_address: Option<u64>) -> BoRef {
        BoRef::from_parts(id, record.size, record.preferred, record.allowed, record.flags, placement, gpu_address)
    }
}
