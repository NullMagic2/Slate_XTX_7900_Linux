//! Module: tests::core::support::memory_model
//! Purpose: an in-memory MemoryBridge, storage and fence double for the memory suites.
//! Created: 2026-12-09
//! Architecture: tests/core/memory.rs builds a MemoryManager over Vec storage and this
//! model: VRAM is a byte array behind "BAR 0", system pages are byte arrays with fake
//! bus addresses, GEM objects are a table keyed by handle and fences signal on request.
//! A software page-table walker reads the tables back from model VRAM.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Mutex;

use slate_xtx::error::{Error, Result};
use slate_xtx::memory::bo::{BoRecord, Metadata};
use slate_xtx::memory::bridge::{GemPublisher, MemoryBridge, UserBridge};
use slate_xtx::memory::extents::Extent;
use slate_xtx::memory::fences::FenceOps;
use slate_xtx::memory::gtt::GartLayout;
use slate_xtx::memory::manager::{FileRecord, MemoryConfig, MemoryManager, MemoryParts, MemoryStorage};
use slate_xtx::memory::mappings::Mapping;
use slate_xtx::memory::pte::{PDE_PTE, PTE_ADDR_MASK, PTE_VALID};
use slate_xtx::memory::vm::{level_index, Directory, DIRECTORY_LEVELS, ENTRY_BYTES, TABLE_ENTRIES};
use slate_xtx::owners::{OwnerKind, ReleaseFn};
use slate_xtx::reserve::ledger::{Client, KernelFloor};
use slate_xtx::reserve::pool::ReserveUse;
use slate_xtx::submit::fence::FenceRef;

/// A small card: 64 MiB of VRAM, all visible, with 1 MiB reserved at each end.
pub const VRAM_BYTES: u64 = 64 << 20;
pub const RESERVED_LOW: u64 = 1 << 20;
pub const RESERVED_HIGH: u64 = 1 << 20;
pub const VRAM_START: u64 = 0x80_0000_0000;
pub const VRAM_BASE_OFFSET: u64 = 0x1_0000_0000;
pub const MAX_PFN: u64 = 1 << 36;
pub const GART_PAGES: u64 = 1024;
pub const GART_TABLE_OFFSET: u64 = VRAM_BYTES - RESERVED_HIGH;
pub const DUMMY_PAGE: u64 = 0xdead_0000;
/// A 2 MiB doorbell BAR at a fake bus address.
pub const DOORBELL_BUS: u64 = 0xfc00_0000;
pub const DOORBELL_BYTES: u64 = 2 << 20;
pub const GART_START: u64 = 0xff_0000_0000;
/// Ring index the model's copy engine reports its fences on.
pub const ENGINE_RING: u32 = 7;
pub const GTT_LIMIT: u64 = 48 << 20;

/// Bus addresses of model system pages start here, one page apart per page id.
const BUS_BASE: u64 = 0x10_0000_0000;
const PAGE_BYTES: u64 = 4096;

/// Objects the manager released through the model's release function.
pub static RELEASED: Mutex<Vec<(OwnerKind, u64)>> = Mutex::new(Vec::new());

fn record_release(kind: OwnerKind, handle: u64) {
    RELEASED.lock().unwrap().push((kind, handle));
}

/// Vec-backed storage.
pub struct VecStorage;

impl MemoryStorage for VecStorage {
    type Words = Vec<u64>;
    type Extents = Vec<Extent>;
    type Bos = Vec<BoRecord>;
    type Metadata = Vec<Metadata>;
    type Mappings = Vec<Mapping>;
    type Directories = Vec<Directory>;
    type Files = Vec<FileRecord>;
    type Clients = Vec<Client>;
}

/// A GEM object of the model.
#[derive(Clone, Debug)]
pub struct ModelGem {
    pub size: u64,
    pub id: u64,
    pub references: u32,
    pub unmapped: u32,
}

/// One system page array: its first page id and contents.
#[derive(Clone, Debug)]
pub struct ModelPages {
    pub first_page: u64,
    pub bytes: Vec<u8>,
    pub cached: bool,
    pub scattered: bool,
}

#[derive(Default)]
pub struct ModelBridge {
    pub vram: Vec<u8>,
    pub next_handle: u64,
    pub next_page: u64,
    pub gems: HashMap<u64, ModelGem>,
    /// (drm_file, handle) -> gem handle.
    pub handles: HashMap<(u64, u32), u64>,
    pub next_user_handle: u32,
    pub pages: HashMap<u64, ModelPages>,
    pub user: HashMap<u64, u8>,
    pub hdp_flushes: u32,
    pub tlb_flushes: u32,
    pub now_ns: u64,
    pub syncobjs: HashMap<u32, Option<u64>>,
    pub fail_pages: bool,
    pub scatter_pages: bool,
    pub contiguous_allocs: u32,
    pub fail_flush: bool,
    pub desktop_pages: u64,
    pub queue_suspensions: usize,
    pub running_queue: Option<slate_xtx::uapi::file::FileId>,
    pub fail_gem: bool,
    pub fail_publish: bool,
    /// Ignore VRAM byte I/O beyond the 64 MiB backing buffer when testing multi-GiB sizing.
    pub virtual_vram: bool,
    /// A copy engine that resolves MC addresses through VRAM and the GART table.
    pub engine: bool,
    pub engine_ring_override: Option<u32>,
    pub engine_jobs: u64,
    pub engine_fills: u64,
    /// Copies submitted on the low-priority background entity.
    pub engine_background_jobs: u64,
    /// Emergency bounce pages the model may still hand out, and those it handed out.
    pub reserve_pages: u64,
    pub reserve_taken: Vec<(ReserveUse, u64)>,
    /// A dmem controller: every charge made (bytes by handle), protected handles and a
    /// limit on the sum of charges made.
    pub dmem: bool,
    pub dmem_charges: HashMap<u64, u64>,
    pub dmem_protected: Vec<u64>,
    pub dmem_limit: Option<u64>,
}

impl ModelBridge {
    pub fn new() -> ModelBridge {
        ModelBridge {
            vram: vec![0; VRAM_BYTES as usize],
            next_handle: 0x1000,
            next_user_handle: 1,
            ..ModelBridge::default()
        }
    }

    pub fn read64(&self, offset: u64) -> u64 {
        let start = offset as usize;
        u64::from_le_bytes(self.vram[start..start + 8].try_into().unwrap())
    }

    /// Walks the VM tables from a root directory page like the GPU does and returns the
    /// PTE of a VA page, or None when a directory entry is invalid.
    pub fn walk(&self, root_physical: u64, page: u64) -> Option<u64> {
        let mut table = root_physical - VRAM_BASE_OFFSET;

        for level in 0..=DIRECTORY_LEVELS {
            let entry = self.read64(table + level_index(page, level) as u64 * ENTRY_BYTES);

            if level == DIRECTORY_LEVELS {
                return Some(entry);
            }

            if entry & PTE_VALID == 0 {
                return None;
            }

            // A 2 MiB PDB0 entry: the 4 KiB translation inside it, flags (PDE_PTE too) kept.
            if level + 1 == DIRECTORY_LEVELS && entry & PDE_PTE != 0 {
                let inside = (page & (TABLE_ENTRIES as u64 - 1)) * PAGE_BYTES;
                return Some((entry & !PTE_ADDR_MASK) | ((entry & PTE_ADDR_MASK) + inside));
            }

            table = (entry & PTE_ADDR_MASK) - VRAM_BASE_OFFSET;
        }

        None
    }

    /// Bus address of page index of a page array.
    pub fn bus_address(&self, handle: u64, index: u64) -> u64 {
        let pages = &self.pages[&handle];
        let stride = if pages.scattered { 2 } else { 1 };
        BUS_BASE + (pages.first_page + index * stride) * PAGE_BYTES
    }

    pub fn user_bytes(&self, address: u64, length: usize) -> Vec<u8> {
        (0..length as u64).map(|offset| *self.user.get(&(address + offset)).unwrap_or(&0)).collect()
    }

    /// Simulates the last reference going: the GEM core frees the object.
    pub fn drop_handle(&mut self, drm_file: u64, handle: u32) -> Option<u64> {
        let gem = self.handles.remove(&(drm_file, handle))?;
        let object = self.gems.get_mut(&gem)?;
        object.references -= 1;

        if object.references == 0 {
            Some(object.id)
        } else {
            None
        }
    }

    fn handle(&mut self) -> u64 {
        self.next_handle += 1;
        self.next_handle
    }

    /// Where a byte at an MC address lives: VRAM offset, or (page array, byte offset).
    fn resolve(&self, address: u64) -> (Option<u64>, Option<(u64, u64)>) {
        if (VRAM_START..VRAM_START + VRAM_BYTES).contains(&address) {
            return (Some(address - VRAM_START), None);
        }

        let page = (address - GART_START) / PAGE_BYTES;
        let entry = self.read64(GART_TABLE_OFFSET + page * 8) & PTE_ADDR_MASK;
        let bus_page = (entry - BUS_BASE) / PAGE_BYTES;

        for (handle, pages) in self.pages.iter() {
            let count = pages.bytes.len() as u64 / PAGE_BYTES;

            if (pages.first_page..pages.first_page + count).contains(&bus_page) {
                let offset = (bus_page - pages.first_page) * PAGE_BYTES + address % PAGE_BYTES;
                return (None, Some((*handle, offset)));
            }
        }

        panic!("engine address {address:#x} reaches nothing");
    }

    fn engine_byte(&mut self, address: u64, value: Option<u8>) -> u8 {
        match self.resolve(address) {
            (Some(offset), _) => {
                if let Some(value) = value {
                    self.vram[offset as usize] = value;
                }
                self.vram[offset as usize]
            }
            (_, Some((handle, offset))) => {
                let pages = self.pages.get_mut(&handle).unwrap();
                if let Some(value) = value {
                    pages.bytes[offset as usize] = value;
                }
                pages.bytes[offset as usize]
            }
            _ => unreachable!(),
        }
    }

    fn check(&self, offset: u64, length: usize) -> Result<()> {
        if offset + length as u64 > VRAM_BYTES {
            return Err(Error::InvalidArgument);
        }

        Ok(())
    }
}

impl MemoryBridge for ModelBridge {
    fn vram_write(&mut self, offset: u64, source: &[u8]) -> Result<()> {
        if self.virtual_vram && offset + source.len() as u64 > VRAM_BYTES {
            return Ok(());
        }
        self.check(offset, source.len())?;
        self.vram[offset as usize..offset as usize + source.len()].copy_from_slice(source);
        Ok(())
    }

    fn vram_read(&mut self, offset: u64, destination: &mut [u8]) -> Result<()> {
        if self.virtual_vram && offset + destination.len() as u64 > VRAM_BYTES {
            destination.fill(0);
            return Ok(());
        }
        self.check(offset, destination.len())?;
        destination.copy_from_slice(&self.vram[offset as usize..offset as usize + destination.len()]);
        Ok(())
    }

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        if self.virtual_vram && offset + count * 8 > VRAM_BYTES {
            return Ok(());
        }
        self.check(offset, (count * 8) as usize)?;

        for index in 0..count {
            let start = (offset + index * 8) as usize;
            self.vram[start..start + 8].copy_from_slice(&value.to_le_bytes());
        }

        Ok(())
    }

    fn flush_hdp(&mut self) -> Result<()> {
        self.hdp_flushes += 1;
        if self.fail_flush {
            return Err(Error::Io);
        }
        Ok(())
    }

    fn flush_gart_tlb(&mut self) -> Result<()> {
        self.tlb_flushes += 1;
        Ok(())
    }

    fn now_ns(&mut self) -> u64 {
        self.now_ns
    }

    fn dmem_charge(&mut self, bytes: u64) -> Result<Option<u64>> {
        if !self.dmem {
            return Ok(None);
        }

        let charged: u64 = self.dmem_charges.values().sum();

        if self.dmem_limit.is_some_and(|limit| charged + bytes > limit) {
            return Err(Error::Again);
        }

        let handle = self.handle();
        self.dmem_charges.insert(handle, bytes);

        Ok(Some(handle))
    }

    fn dmem_protected(&mut self, charge: u64) -> bool {
        self.dmem_protected.contains(&charge)
    }

    fn user_queues_active(&mut self, file: slate_xtx::uapi::file::FileId, suspend: bool) -> bool {
        let running = self.running_queue == Some(file);
        if running && suspend {
            self.queue_suspensions += 1;
        }
        running
    }

    fn desktop_pages_alloc(&mut self, count: u64, cached: bool) -> Result<u64> {
        if self.desktop_pages < count {
            return self.pages_alloc(count, cached);
        }
        self.desktop_pages -= count;
        let fail = std::mem::replace(&mut self.fail_pages, false);
        let handle = self.pages_alloc(count, cached);
        self.fail_pages = fail;
        handle
    }

    fn pages_alloc_contiguous(&mut self, count: u64, cached: bool, desktop: bool) -> Result<u64> {
        self.contiguous_allocs += 1;
        if desktop {
            self.desktop_pages_alloc(count, cached)
        } else {
            self.pages_alloc(count, cached)
        }
    }

    fn pages_alloc_reserve(&mut self, count: u64, use_: ReserveUse) -> Result<u64> {
        if count > self.reserve_pages {
            return Err(Error::OutOfMemory);
        }

        self.reserve_pages -= count;
        self.reserve_taken.push((use_, count));

        let fail = std::mem::replace(&mut self.fail_pages, false);
        let handle = self.pages_alloc(count, true);
        self.fail_pages = fail;

        handle
    }

    fn pages_alloc(&mut self, count: u64, cached: bool) -> Result<u64> {
        if self.fail_pages {
            return Err(Error::OutOfMemory);
        }

        let handle = self.handle();
        let first_page = self.next_page;
        let scattered = self.scatter_pages;
        self.next_page += if scattered { count * 2 } else { count };
        self.pages.insert(
            handle,
            ModelPages { first_page, bytes: vec![0; (count * PAGE_BYTES) as usize], cached, scattered },
        );

        Ok(handle)
    }

    fn pages_bus_addresses(&mut self, handle: u64, first: u64, out: &mut [u64]) -> Result<()> {
        for (index, address) in out.iter_mut().enumerate() {
            *address = self.bus_address(handle, first + index as u64);
        }

        Ok(())
    }

    fn pages_write(&mut self, handle: u64, offset: u64, source: &[u8]) -> Result<()> {
        let pages = self.pages.get_mut(&handle).ok_or(Error::InvalidArgument)?;
        pages.bytes[offset as usize..offset as usize + source.len()].copy_from_slice(source);
        Ok(())
    }

    fn pages_read(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<()> {
        let pages = self.pages.get(&handle).ok_or(Error::InvalidArgument)?;
        destination.copy_from_slice(&pages.bytes[offset as usize..offset as usize + destination.len()]);
        Ok(())
    }

    fn gem_create(&mut self, size: u64, id: u64) -> Result<u64> {
        if self.fail_gem {
            return Err(Error::OutOfMemory);
        }

        let handle = self.handle();
        self.gems.insert(handle, ModelGem { size, id, references: 1, unmapped: 0 });

        Ok(handle)
    }

    fn gem_take_creation(&mut self, gem: u64) {
        assert_eq!(self.gems[&gem].references, 1);
    }

    fn gem_put(&mut self, gem: u64) {
        self.gems.get_mut(&gem).unwrap().references -= 1;
    }

    fn gem_lookup(&mut self, drm_file: u64, handle: u32) -> Result<u64> {
        let gem = self.handles.get(&(drm_file, handle)).ok_or(Error::NoEntry)?;

        Ok(self.gems[gem].id)
    }

    fn gem_mmap_offset(&mut self, gem: u64) -> Result<u64> {
        Ok(gem << 12)
    }

    fn gem_unmap_cpu(&mut self, gem: u64) {
        if let Some(object) = self.gems.get_mut(&gem) {
            object.unmapped += 1;
        }
    }

    fn release_fn(&self) -> ReleaseFn {
        record_release
    }

    fn copy_engine_ready(&self) -> bool {
        self.engine
    }

    fn engine_copy(&mut self, source: u64, destination: u64, bytes: u64) -> Result<FenceRef> {
        for index in 0..bytes {
            let byte = self.engine_byte(source + index, None);
            self.engine_byte(destination + index, Some(byte));
        }

        self.engine_jobs += 1;
        Ok(FenceRef::new(self.engine_ring_override.unwrap_or(ENGINE_RING), self.engine_jobs))
    }

    fn engine_copy_background(&mut self, source: u64, destination: u64, bytes: u64) -> Result<FenceRef> {
        self.engine_background_jobs += 1;
        self.engine_copy(source, destination, bytes)
    }

    fn engine_fill(&mut self, destination: u64, value: u32, bytes: u64) -> Result<FenceRef> {
        self.engine_fills += 1;
        let pattern = value.to_le_bytes();

        for index in 0..bytes {
            self.engine_byte(destination + index, Some(pattern[(index % 4) as usize]));
        }

        self.engine_jobs += 1;
        Ok(FenceRef::new(self.engine_ring_override.unwrap_or(ENGINE_RING), self.engine_jobs))
    }
}

impl GemPublisher for ModelBridge {
    fn publish_gem(&mut self, drm_file: u64, gem: u64) -> Result<u32> {
        if self.fail_publish {
            self.gem_put(gem);
            return Err(Error::OutOfMemory);
        }
        let handle = self.next_user_handle;
        self.next_user_handle += 1;
        self.handles.insert((drm_file, handle), gem);
        self.gems.get_mut(&gem).unwrap().references += 1;
        self.gem_put(gem);
        Ok(handle)
    }
}

impl UserBridge for ModelBridge {
    fn copy_to_user(&mut self, user: u64, source: &[u8]) -> Result<()> {
        for (index, byte) in source.iter().enumerate() {
            self.user.insert(user + index as u64, *byte);
        }

        Ok(())
    }

    fn copy_from_user(&mut self, user: u64, destination: &mut [u8]) -> Result<()> {
        for (index, byte) in destination.iter_mut().enumerate() {
            *byte = *self.user.get(&(user + index as u64)).ok_or(Error::Fault)?;
        }

        Ok(())
    }

    fn monotonic_ns(&mut self) -> u64 {
        self.now_ns
    }

    fn syncobj_check(&mut self, _drm_file: u64, handle: u32) -> Result<()> {
        self.syncobjs.get(&handle).map(|_| ()).ok_or(Error::NoEntry)
    }

    fn syncobj_wait(&mut self, drm_file: u64, handle: u32) -> Result<()> {
        self.syncobj_check(drm_file, handle)
    }

    fn syncobj_signal(&mut self, _drm_file: u64, handle: u32, point: u64) -> Result<()> {
        self.syncobjs.insert(handle, Some(point));
        Ok(())
    }
}

/// Fences signal when their sequence is at or below the ring's completed value.
#[derive(Default)]
pub struct ModelFences {
    pub completed: HashMap<u32, u64>,
    /// A wait completes the fence unless the ring is marked hung.
    pub hung: Vec<u32>,
    pub waits: u32,
}

impl FenceOps for ModelFences {
    fn is_signaled(&mut self, fence: &FenceRef) -> bool {
        self.completed.get(&fence.ring()).is_some_and(|done| *done >= fence.seqno())
    }

    fn wait(&mut self, fence: &FenceRef, _timeout_ms: u64) -> Result<()> {
        self.waits += 1;

        if self.hung.contains(&fence.ring()) {
            return Err(Error::TimedOut);
        }

        let done = self.completed.entry(fence.ring()).or_insert(0);
        *done = (*done).max(fence.seqno());

        Ok(())
    }
}

pub type Manager = MemoryManager<VecStorage>;

/// Storage sized like the defaults, scaled down to the model card.
pub fn parts(bos: usize, mappings: usize) -> MemoryParts<VecStorage> {
    let pages = VRAM_BYTES / PAGE_BYTES;

    MemoryParts {
        vram_words: vec![0; slate_xtx::memory::buddy::Buddy::<Vec<u64>>::storage_words(pages)],
        gtt_words: vec![0; slate_xtx::memory::buddy::Buddy::<Vec<u64>>::storage_words(GART_PAGES)],
        onchip_words: vec![0; slate_xtx::memory::onchip::ONCHIP_WORDS],
        doorbell_words: vec![0; slate_xtx::memory::doorbell::DoorbellPool::<Vec<u64>>::storage_words(DOORBELL_BYTES)],
        extents: vec![Extent::default(); 4096],
        bos: (0..bos).map(|_| BoRecord::default()).collect(),
        metadata: vec![Metadata::default(); 16],
        mappings: vec![Mapping::default(); mappings],
        directories: vec![Directory::default(); 64],
        files: vec![FileRecord::default(); 8],
        clients: vec![Client::default(); 8],
    }
}

pub fn config(reserved: &[(u64, u64)]) -> MemoryConfig<'_> {
    MemoryConfig {
        vram_bytes: VRAM_BYTES,
        visible_bytes: VRAM_BYTES,
        reserved,
        vram_start: VRAM_START,
        vram_base_offset: VRAM_BASE_OFFSET,
        max_pfn: MAX_PFN,
        gart: GartLayout {
            gart_start: GART_START,
            gart_pages: GART_PAGES,
            table_offset: GART_TABLE_OFFSET,
            dummy_page: DUMMY_PAGE,
        },
        gtt_limit_bytes: GTT_LIMIT,
        doorbell_bus: DOORBELL_BUS,
        doorbell_bytes: DOORBELL_BYTES,
        floor: KernelFloor::default(),
        reserved_vram: 0,
    }
}

pub const RESERVED: [(u64, u64); 2] = [(0, RESERVED_LOW), (VRAM_BYTES - RESERVED_HIGH, VRAM_BYTES)];

/// A manager over the model card with the default reserved ranges.
pub fn manager() -> Manager {
    MemoryManager::new(parts(256, 4096), &config(&RESERVED)).unwrap()
}
