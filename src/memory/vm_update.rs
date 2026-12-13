//! Module: slate_xtx::memory::vm_update
//! Purpose: page-table maintenance and the GEM_VA map, unmap, clear and replace steps.
//! Created: 2026-12-09
//! Ported from: amdgpu_vm.c (amdgpu_vm_bo_map, _unmap, _clear_mappings, _replace_map,
//! amdgpu_vm_bo_update), amdgpu_vm_pt.c (amdgpu_vm_pt_alloc, amdgpu_vm_ptes_update,
//! amdgpu_vm_pt_free_dfs) and amdgpu_vm_cpu.c, Linux 7.4-rc6.
//! Architecture: the MemoryManager half that writes page tables. Entries are written by
//! CPU through BAR 0 and committed with an HDP flush (amdgpu_vm_cpu_commit). Changes
//! that remove or alter translations first wait for the VM's jobs, then bump the VM's
//! TLB sequence so submit flushes the VMID before the next job.

use crate::error::{Error, Result};
use crate::memory::bo::{BoId, Domain};
use crate::memory::bridge::{read_entry, write_entries, MemoryBridge, SystemPages};
use crate::memory::fences::{FenceOps, Usage};
use crate::memory::gtt::GartRange;
use crate::memory::manager::{MemoryManager, MemoryStorage, VM_IDLE_WAIT_MS};
use crate::memory::mappings::{Mapping, NIL};
use crate::memory::pte::{
    backing_flags, bo_mapping_flags, mapping_flags, pde_entry, prt_entry, with_fragment, Backing, PDE_PTE, PTE_ADDR_MASK,
    PTE_VALID, VM_PAGE_PRT,
};
use crate::memory::vm::{
    level_index, Vm, DIRECTORY_LEVELS, ENTRY_BYTES, GPU_PAGE_BYTES, GPU_PAGE_SHIFT, HUGE_ENTRY, NO_TABLE, TABLE_ENTRIES,
    VA_HOLE_MASK,
};

/// Bytes one PDB0 entry maps as a huge page.
const HUGE_PAGE_BYTES: u64 = (TABLE_ENTRIES as u64) << GPU_PAGE_SHIFT;
use crate::memory::vram::{VRAM_PAGE_BYTES, VRAM_PAGE_SHIFT};
use crate::submit::fence::FenceRef;
use crate::uapi::file::FileId;

/// Entries computed and written per batch. Small, because these frames sit under the
/// copy engine's submit path, which the kernel stack check charges twice.
const PTE_BATCH: usize = 16;

/// Staging pages for page-table writes on the copy engine (amdgpu_vm_sdma uses an IB
/// per update). Each batch takes the next PTE_BATCH-entry slot; entering a page waits
/// for the newest copy from it, which covers every older slot (the ring is in order).
pub const PT_STAGING_PAGES: usize = 16;
const SLOT_BYTES: u64 = PTE_BATCH as u64 * ENTRY_BYTES;
const SLOTS_PER_PAGE: usize = (VRAM_PAGE_BYTES / SLOT_BYTES) as usize;

/// How long a page-table write waits for its staging page or its commit.
const PT_WAIT_MS: u64 = 10_000;

/// GART-bound system pages that page-table entries are copied from.
#[derive(Debug)]
pub struct PtStaging {
    pub(crate) pages: SystemPages,
    pub(crate) gart: GartRange,
    next: usize,
    in_flight: [Option<FenceRef>; PT_STAGING_PAGES],
}

/// The GEM_VA operations (AMDGPU_VA_OP_*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaOperation {
    Map = 1,
    Unmap = 2,
    Clear = 3,
    Replace = 4,
}

/// One GEM_VA request after the ioctl checks. bo is None for PRT and CLEAR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaRequest {
    pub operation: VaOperation,
    pub bo: Option<BoId>,
    pub va: u64,
    pub offset: u64,
    pub size: u64,
    pub flags: u32,
}

/// What a range of PTEs is set to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PteSource {
    Clear,
    Mapping(u32),
}

/// The PTE fragment of VA page va inside the contiguous range [start, end): the range is
/// cut from its start into the largest aligned power-of-two pieces it allows, and the
/// piece holding va sets its fragment (amdgpu_vm_pte_fragment, max fragment 31 on GFX11).
pub fn fragment_of(va: u64, start: u64, end: u64) -> u32 {
    const MAX_FRAGMENT: u32 = 31;
    let mut piece = start;

    loop {
        let fragment = piece.trailing_zeros().min(63 - (end - piece).leading_zeros()).min(MAX_FRAGMENT);
        let piece_end = piece + (1u64 << fragment);

        if va < piece_end || piece_end >= end {
            return fragment;
        }

        piece = piece_end;
    }
}

fn page_aligned(value: u64) -> bool {
    value & (GPU_PAGE_BYTES - 1) == 0
}

impl<S: MemoryStorage> MemoryManager<S> {
    /// True when page-table writes go to the copy engine (vm_update_mode SDMA).
    fn pt_on_engine<B: MemoryBridge>(&self, bridge: &B) -> bool {
        !self.pt_force_cpu && bridge.copy_engine_ready() && bridge.page_tables_on_engine()
    }

    /// Zeroes count entries of a table at a VRAM byte offset.
    fn pt_fill<B: MemoryBridge>(&mut self, bridge: &mut B, offset: u64, count: u64) -> Result<()> {
        if !self.pt_on_engine(bridge) {
            return bridge.vram_fill64(offset, 0, count);
        }

        self.pt_last = Some(bridge.engine_fill(self.vram_start + offset, 0, count * ENTRY_BYTES)?);

        Ok(())
    }

    /// Writes entries of a table at a VRAM byte offset: by CPU through BAR 0, or staged
    /// in GART-bound pages and copied by the engine.
    fn pt_write<B: MemoryBridge>(&mut self, bridge: &mut B, offset: u64, entries: &[u64]) -> Result<()> {
        if !self.pt_on_engine(bridge) {
            return write_entries(bridge, offset, entries);
        }

        if self.pt_staging.is_none() {
            // Page-table updates must not stall on a starved allocator: the staging pages
            // fall back to the emergency pool's page-table budget (RS01).
            let pages = match SystemPages::alloc(bridge, PT_STAGING_PAGES as u64, true) {
                Err(Error::OutOfMemory) => SystemPages::alloc_reserve(
                    bridge,
                    PT_STAGING_PAGES as u64,
                    crate::reserve::pool::ReserveUse::PageTables,
                )?,
                other => other?,
            };
            let gart = self.gtt.bind(bridge, &pages, true)?;
            self.pt_staging = Some(PtStaging { pages, gart, next: 0, in_flight: [None; PT_STAGING_PAGES] });
        }

        let mut done = 0;

        for piece in entries.chunks(PTE_BATCH) {
            let (slot, previous, handle, gart) = {
                let staging = self.pt_staging.as_mut().ok_or(Error::NoDevice)?;
                let slot = staging.next;
                let page = slot / SLOTS_PER_PAGE;
                staging.next = (slot + 1) % (PT_STAGING_PAGES * SLOTS_PER_PAGE);

                // A page is reused only after the newest copy from it finished.
                let previous = if slot % SLOTS_PER_PAGE == 0 { staging.in_flight[page].take() } else { None };
                (slot, previous, staging.pages.handle(), staging.gart)
            };

            if let Some(fence) = previous {
                bridge.engine_wait(&fence, PT_WAIT_MS)?;
            }

            // One entry per copy into the page keeps this frame small (see PTE_BATCH).
            let length = piece.len() as u64 * ENTRY_BYTES;
            let staged = slot as u64 * SLOT_BYTES;
            for (index, entry) in piece.iter().enumerate() {
                bridge.pages_write(handle, staged + index as u64 * ENTRY_BYTES, &entry.to_le_bytes())?;
            }

            let source = self.gtt.gpu_address(&gart) + staged;
            let destination = self.vram_start + offset + done * ENTRY_BYTES;
            let fence = bridge.engine_copy(source, destination, length)?;

            if let Some(staging) = self.pt_staging.as_mut() {
                staging.in_flight[slot / SLOTS_PER_PAGE] = Some(fence);
            }

            self.pt_last = Some(fence);
            done += piece.len() as u64;
        }

        Ok(())
    }

    /// Makes written entries visible to the GPU before the operation returns: an HDP
    /// flush after CPU writes, or a wait for the last engine write (the update stays
    /// synchronous, so update_pending has nothing to report).
    pub(crate) fn pt_commit<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<()> {
        match self.pt_last.take() {
            Some(fence) => bridge.engine_wait(&fence, PT_WAIT_MS),
            None => bridge.flush_hdp(),
        }
    }

    fn physical(&self, vram_page: u64) -> u64 {
        self.vram_base_offset + (vram_page << VRAM_PAGE_SHIFT)
    }

    /// Allocates and zeroes one table page in visible VRAM (amdgpu_vm_pt_create).
    fn new_table<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<u64> {
        let page = self.vram.alloc_page(self.vram.visible_pages())?;

        if let Err(error) = self.pt_fill(bridge, page << VRAM_PAGE_SHIFT, TABLE_ENTRIES as u64) {
            self.vram.free_page(page);
            return Err(error);
        }

        Ok(page)
    }

    /// Creates the root directory of a new VM (amdgpu_vm_init).
    pub(crate) fn create_root<B: MemoryBridge>(&mut self, bridge: &mut B, vm: &mut Vm) -> Result<()> {
        let page = self.new_table(bridge)?;

        let root = match self.directories.alloc(0, page as u32) {
            Ok(root) => root,
            Err(error) => {
                self.vram.free_page(page);
                return Err(error);
            }
        };

        vm.root = root;
        vm.root_physical = self.physical(page);
        vm.root_mc = self.vram_start + (page << VRAM_PAGE_SHIFT);

        self.pt_commit(bridge)
    }

    /// Writes one directory entry pointing at a table page.
    fn write_pde<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        directory_page: u64,
        index: usize,
        child_page: u64,
    ) -> Result<()> {
        let offset = (directory_page << VRAM_PAGE_SHIFT) + index as u64 * ENTRY_BYTES;

        let entry = pde_entry(self.physical(child_page));

        self.pt_write(bridge, offset, &[entry])
    }

    /// The last directory (PDB0) above a VA page, created with the directories above it
    /// when allocate is set.
    fn last_directory<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        page: u64,
        allocate: bool,
    ) -> Result<Option<u32>> {
        let mut directory = self.file(file)?.vm.root;

        for level in 0..DIRECTORY_LEVELS - 1 {
            let index = level_index(page, level);
            let child = self.directories.get(directory).children[index];

            if child != NO_TABLE {
                directory = child;
                continue;
            }

            if !allocate {
                return Ok(None);
            }

            // Zero the new table before its directory entry is written, so the walker
            // never sees an uninitialised table.
            let table_page = self.new_table(bridge)?;
            let directory_page = self.directories.get(directory).vram_page as u64;

            let child = match self.directories.alloc(level + 1, table_page as u32) {
                Ok(child) => child,
                Err(error) => {
                    self.vram.free_page(table_page);
                    return Err(error);
                }
            };

            if let Err(error) = self.write_pde(bridge, directory_page, index, table_page) {
                self.directories.free(child);
                self.vram.free_page(table_page);
                return Err(error);
            }

            let entry = self.directories.get_mut(directory);
            entry.children[index] = child;
            entry.used += 1;
            directory = child;
        }

        Ok(Some(directory))
    }

    /// The page table for a VA page, created with its directories when allocate is set.
    /// A 2 MiB entry in the way is split into a page table first, whatever allocate says.
    fn page_table<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        page: u64,
        allocate: bool,
    ) -> Result<Option<u64>> {
        let directory = match self.last_directory(bridge, file, page, allocate)? {
            Some(directory) => directory,
            None => return Ok(None),
        };

        let index = level_index(page, DIRECTORY_LEVELS - 1);
        let child = self.directories.get(directory).children[index];

        if child == HUGE_ENTRY {
            return self.split_huge(bridge, file, directory, index, page & !(TABLE_ENTRIES as u64 - 1)).map(Some);
        }

        if child != NO_TABLE {
            return Ok(Some(child as u64));
        }

        if !allocate {
            return Ok(None);
        }

        let table_page = self.new_table(bridge)?;
        let directory_page = self.directories.get(directory).vram_page as u64;

        if let Err(error) = self.write_pde(bridge, directory_page, index, table_page) {
            self.vram.free_page(table_page);
            return Err(error);
        }

        let entry = self.directories.get_mut(directory);
        entry.children[index] = table_page as u32;
        entry.used += 1;
        self.file_mut(file)?.vm.page_tables += 1;

        Ok(Some(table_page))
    }

    /// The PDB0 entry mapping VA pages [page, page + 512) as one 2 MiB page
    /// (amdgpu_vm_ptes_update with frag >= the parent shift), when the mapping's VRAM
    /// there is one 2 MiB-aligned run; None when 4 KiB entries are needed.
    fn huge_entry(&self, index: u32, page: u64) -> Result<Option<u64>> {
        let mapping = *self.mappings.get(index);
        let record = match mapping.bo {
            Some(id) => self.record(id)?,
            None => return Ok(None),
        };

        if record.domain != Domain::Vram {
            return Ok(None);
        }

        let first_bo_page = mapping.offset >> GPU_PAGE_SHIFT;
        let bo_page = first_bo_page + (page - mapping.start);
        let (run_page, run_offset, run_pages) =
            self.vram.run_at(&record.vram, bo_page).ok_or(Error::InvalidArgument)?;

        if run_offset + run_pages < bo_page + TABLE_ENTRIES as u64 {
            return Ok(None);
        }

        let physical = self.physical(run_page + bo_page - run_offset);
        if physical & (HUGE_PAGE_BYTES - 1) != 0 {
            return Ok(None);
        }

        let va_of = |bo: u64| mapping.start + bo - first_bo_page;
        let run_start = va_of(run_offset.max(first_bo_page));
        let run_end = va_of(run_offset + run_pages).min(mapping.last + 1);
        let flags = bo_mapping_flags(backing_flags(Backing::Vram, false), mapping.flags, record.flags);

        Ok(Some(with_fragment((physical & PTE_ADDR_MASK) | flags, fragment_of(page, run_start, run_end)) | PDE_PTE))
    }

    /// Writes a 2 MiB entry where no page table exists yet; false when one does (it is
    /// kept and written instead, so no table is freed under the walker).
    fn write_huge<B: MemoryBridge>(&mut self, bridge: &mut B, file: FileId, page: u64, entry: u64) -> Result<bool> {
        let directory = self.last_directory(bridge, file, page, true)?.ok_or(Error::InvalidArgument)?;
        let index = level_index(page, DIRECTORY_LEVELS - 1);
        let child = self.directories.get(directory).children[index];

        if child != NO_TABLE && child != HUGE_ENTRY {
            return Ok(false);
        }

        let directory_page = self.directories.get(directory).vram_page as u64;
        self.pt_write(bridge, (directory_page << VRAM_PAGE_SHIFT) + index as u64 * ENTRY_BYTES, &[entry])?;

        let record = self.directories.get_mut(directory);
        if child == NO_TABLE {
            record.used += 1;
        }
        record.children[index] = HUGE_ENTRY;

        Ok(true)
    }

    /// Clears a 2 MiB entry covering exactly [page, page + 512); false when there is none.
    fn clear_huge<B: MemoryBridge>(&mut self, bridge: &mut B, file: FileId, page: u64) -> Result<bool> {
        let directory = match self.last_directory(bridge, file, page, false)? {
            Some(directory) => directory,
            None => return Ok(false),
        };
        let index = level_index(page, DIRECTORY_LEVELS - 1);

        if self.directories.get(directory).children[index] != HUGE_ENTRY {
            return Ok(false);
        }

        let directory_page = self.directories.get(directory).vram_page as u64;
        self.pt_fill(bridge, (directory_page << VRAM_PAGE_SHIFT) + index as u64 * ENTRY_BYTES, 1)?;

        let record = self.directories.get_mut(directory);
        record.children[index] = NO_TABLE;
        record.used -= 1;

        Ok(true)
    }

    /// Replaces a 2 MiB entry by a page table holding the same translations, built from
    /// the mappings over the 2 MiB, before part of it changes.
    fn split_huge<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        directory: u32,
        index: usize,
        base: u64,
    ) -> Result<u64> {
        let table_page = self.new_table(bridge)?;

        if let Err(error) = self.fill_split_table(bridge, file, table_page, base) {
            self.vram.free_page(table_page);
            return Err(error);
        }

        let directory_page = self.directories.get(directory).vram_page as u64;
        if let Err(error) = self.write_pde(bridge, directory_page, index, table_page) {
            self.vram.free_page(table_page);
            return Err(error);
        }

        self.directories.get_mut(directory).children[index] = table_page as u32;
        self.file_mut(file)?.vm.page_tables += 1;

        Ok(table_page)
    }

    fn fill_split_table<B: MemoryBridge>(&mut self, bridge: &mut B, file: FileId, table: u64, base: u64) -> Result<()> {
        let last = base + TABLE_ENTRIES as u64 - 1;
        let mut entries = [0u64; PTE_BATCH];
        let mut cursor = self.mappings.first_ending_at_or_after(self.file(file)?.vm.mappings, base);

        while cursor != NIL {
            let mapping = *self.mappings.get(cursor);

            if mapping.start > last {
                break;
            }

            let mut page = mapping.start.max(base);
            let end = mapping.last.min(last);

            while page <= end {
                let count = ((end - page + 1) as usize).min(PTE_BATCH);
                self.mapping_entries(bridge, cursor, page, &mut entries[..count])?;
                self.pt_write(bridge, (table << VRAM_PAGE_SHIFT) + (page - base) * ENTRY_BYTES, &entries[..count])?;
                page += count as u64;
            }

            cursor = self.mappings.successor(cursor);
        }

        Ok(())
    }

    /// Frees every table and directory of a VM, deepest first, without recursion
    /// (amdgpu_vm_pt_free_dfs).
    pub(crate) fn destroy_tables(&mut self, root: u32) {
        if root == NO_TABLE {
            return;
        }

        // stack[level] is the directory being walked at that level and next[level] the
        // next child index to visit.
        let mut stack = [NO_TABLE; DIRECTORY_LEVELS as usize];
        let mut next = [0usize; DIRECTORY_LEVELS as usize];
        let mut depth = 0usize;
        stack[0] = root;

        loop {
            let directory = stack[depth];

            if next[depth] == TABLE_ENTRIES {
                let page = self.directories.get(directory).vram_page as u64;
                self.directories.free(directory);
                self.vram.free_page(page);

                if depth == 0 {
                    break;
                }

                depth -= 1;
                continue;
            }

            let index = next[depth];
            next[depth] += 1;
            let child = self.directories.get(directory).children[index];

            if child == NO_TABLE {
                continue;
            }

            if depth + 1 == DIRECTORY_LEVELS as usize {
                if child != HUGE_ENTRY {
                    self.vram.free_page(child as u64);
                }
            } else {
                depth += 1;
                stack[depth] = child;
                next[depth] = 0;
            }
        }
    }

    /// Computes the PTEs of mapping pages [page, page + out.len()).
    fn mapping_entries<B: MemoryBridge>(&self, bridge: &mut B, index: u32, page: u64, out: &mut [u64]) -> Result<()> {
        let mapping = *self.mappings.get(index);

        let id = match mapping.bo {
            Some(id) => id,
            None => {
                out.fill(prt_entry(mapping.flags));
                return Ok(());
            }
        };

        let record = self.record(id)?;
        let bo_page = (mapping.offset >> GPU_PAGE_SHIFT) + (page - mapping.start);

        match record.domain {
            Domain::Vram => {
                let flags = bo_mapping_flags(backing_flags(Backing::Vram, false), mapping.flags, record.flags);
                let mut filled = 0;

                while filled < out.len() {
                    let offset = bo_page + filled as u64;
                    let (run_page, run_offset, run_pages) =
                        self.vram.run_at(&record.vram, offset).ok_or(Error::InvalidArgument)?;
                    let count = ((run_offset + run_pages - offset) as usize).min(out.len() - filled);

                    // The physically contiguous run as VA pages of this mapping.
                    let first_bo_page = mapping.offset >> GPU_PAGE_SHIFT;
                    let va_of = |bo: u64| mapping.start + bo - first_bo_page;
                    let run_start = va_of(run_offset.max(first_bo_page));
                    let run_end = va_of(run_offset + run_pages).min(mapping.last + 1);

                    for step in 0..count {
                        let va = page + (filled + step) as u64;
                        let physical = self.physical(run_page + offset - run_offset + step as u64);
                        let fragment = fragment_of(va, run_start, run_end);
                        out[filled + step] = with_fragment((physical & PTE_ADDR_MASK) | flags, fragment);
                    }

                    filled += count;
                }
            }
            Domain::Gtt => {
                let flags = bo_mapping_flags(
                    backing_flags(Backing::System { cached: record.cached() }, false),
                    mapping.flags,
                    record.flags,
                );
                let pages = record.pages.as_ref().ok_or(Error::InvalidArgument)?;
                pages.bus_addresses(bridge, bo_page, out)?;

                for entry in out.iter_mut() {
                    *entry = (*entry & PTE_ADDR_MASK) | flags;
                }
            }
            // Pages the GPU may not reach yet get invalid entries, as an unbound system
            // placement does upstream; CS validation moves the buffer into GTT first.
            // Doorbell pages: the BAR's bus address, system and uncached
            // (amdgpu_ttm_tt_pde_flags for AMDGPU_PL_DOORBELL).
            Domain::Doorbell => {
                let flags = mapping_flags(backing_flags(Backing::System { cached: false }, false), mapping.flags);
                let base = self.doorbell_bus + (record.onchip_start as u64 + bo_page) * GPU_PAGE_BYTES;

                for (step, entry) in out.iter_mut().enumerate() {
                    *entry = ((base + step as u64 * GPU_PAGE_BYTES) & PTE_ADDR_MASK) | flags;
                }
            }
            Domain::Cpu | Domain::None | Domain::OnChip(_) => out.fill(0),
        }

        Ok(())
    }

    /// Sets PTEs of VA pages [start, last] in a file's VM, one table at a time.
    fn write_range<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        start: u64,
        last: u64,
        source: PteSource,
    ) -> Result<()> {
        let previous = self.pt_force_cpu;
        self.pt_force_cpu = previous || self.vm(file)?.cpu_update;
        let result = self.write_range_entries(bridge, file, start, last, source);
        self.pt_force_cpu = previous;
        result
    }

    fn write_range_entries<B: MemoryBridge>(
        &mut self,
        bridge: &mut B,
        file: FileId,
        start: u64,
        last: u64,
        source: PteSource,
    ) -> Result<()> {
        let mut entries = [0u64; PTE_BATCH];
        let mut page = start;

        while page <= last {
            let table_end = (page | (TABLE_ENTRIES as u64 - 1)).min(last);
            let whole_table = page & (TABLE_ENTRIES as u64 - 1) == 0 && table_end - page + 1 == TABLE_ENTRIES as u64;

            // A whole 2 MiB of one contiguous VRAM run goes in the PDB0 entry itself.
            if whole_table {
                let done = match source {
                    PteSource::Clear => self.clear_huge(bridge, file, page)?,
                    PteSource::Mapping(index) => match self.huge_entry(index, page)? {
                        Some(entry) => self.write_huge(bridge, file, page, entry)?,
                        None => false,
                    },
                };

                if done {
                    page += TABLE_ENTRIES as u64;
                    continue;
                }
            }

            let count = ((table_end - page + 1) as usize).min(PTE_BATCH);
            let allocate = source != PteSource::Clear;

            if let Some(table) = self.page_table(bridge, file, page, allocate)? {
                let offset = (table << VRAM_PAGE_SHIFT) + level_index(page, DIRECTORY_LEVELS) as u64 * ENTRY_BYTES;

                match source {
                    PteSource::Clear => self.pt_fill(bridge, offset, count as u64)?,
                    PteSource::Mapping(index) => {
                        self.mapping_entries(bridge, index, page, &mut entries[..count])?;
                        self.pt_write(bridge, offset, &entries[..count])?;
                    }
                }
            }

            page += count as u64;
        }

        Ok(())
    }

    /// Compare the VRAM entries for one mapped address with the software VM.
    /// Used to distinguish a bad CPU command header from broken page-table writes.
    pub fn check_vm_entries<B: MemoryBridge>(&self, bridge: &mut B, file: FileId, va: u64) -> Result<bool> {
        let vm = &self.file(file)?.vm;
        let page = (va & VA_HOLE_MASK) >> GPU_PAGE_SHIFT;
        let mapping = self.mappings.find(vm.mappings, page).ok_or(Error::NoEntry)?;
        let mut directory = vm.root;

        for level in 0..DIRECTORY_LEVELS {
            let record = self.directories.get(directory);
            let index = level_index(page, level);
            let offset = (u64::from(record.vram_page) << VRAM_PAGE_SHIFT) + index as u64 * ENTRY_BYTES;
            let observed = read_entry(bridge, offset)?;
            let child = record.children[index];

            if child == NO_TABLE {
                return Ok(false);
            }
            if level + 1 == DIRECTORY_LEVELS {
                if child == HUGE_ENTRY {
                    let start = page & !(TABLE_ENTRIES as u64 - 1);
                    return Ok(self.huge_entry(mapping, start)? == Some(observed));
                }
                if observed != pde_entry(self.physical(u64::from(child))) {
                    return Ok(false);
                }
                let pte = (u64::from(child) << VRAM_PAGE_SHIFT)
                    + level_index(page, DIRECTORY_LEVELS) as u64 * ENTRY_BYTES;
                let mut expected = [0];
                self.mapping_entries(bridge, mapping, page, &mut expected)?;
                return Ok(read_entry(bridge, pte)? == expected[0] && expected[0] & PTE_VALID != 0);
            }
            directory = child;
            if observed != pde_entry(self.physical(u64::from(self.directories.get(child).vram_page))) {
                return Ok(false);
            }
        }

        Ok(false)
    }

    /// Physical address of a VRAM page, as directory entries hold it.
    pub(crate) fn vram_page_physical(&self, vram_page: u64) -> u64 {
        self.physical(vram_page)
    }

    /// Writes the PTEs of one mapping again, creating any missing tables.
    pub(crate) fn rewrite_mapping<B: MemoryBridge>(&mut self, bridge: &mut B, file: FileId, index: u32) -> Result<()> {
        let mapping = *self.mappings.get(index);

        self.write_range(bridge, file, mapping.start, mapping.last, PteSource::Mapping(index))
    }

    /// Waits for the jobs of a VM before translations are removed or changed.
    fn wait_vm_idle<F: FenceOps>(&mut self, fences: &mut F, file: FileId) -> Result<()> {
        self.file_mut(file)?.vm.fences.wait(fences, Usage::Read, VM_IDLE_WAIT_MS)
    }

    /// Takes a mapping out of its tree and buffer list and frees the record.
    pub(crate) fn drop_mapping(&mut self, root: &mut u32, index: u32) {
        let mapping = *self.mappings.get(index);
        self.mappings.remove(root, index);

        if let Some(id) = mapping.bo {
            if let Ok(record) = self.record_mut(id) {
                let mut head = record.mappings;
                self.mappings.unlink_bo(&mut head, index);
                self.bos[id.slot as usize].mappings = head;
            }
        }

        self.mappings.free(index);
    }

    /// Removes one mapping of a file and clears its PTEs (amdgpu_vm_bo_unmap, then
    /// clear_freed).
    pub(crate) fn unmap_one<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        index: u32,
    ) -> Result<()> {
        self.wait_vm_idle(fences, file)?;

        let mapping = *self.mappings.get(index);
        let cleared = self.write_range(bridge, file, mapping.start, mapping.last, PteSource::Clear);
        self.file_mut(file)?.vm.tlb_sequence += 1;
        if let Err(error) = cleared.and(self.pt_commit(bridge)) {
            // A partially cleared range cannot be submitted. Retain its link
            // so release can retry without recycling a GPU-visible page.
            self.file_mut(file)?.vm.valid = false;
            return Err(error);
        }

        let mut root = self.file(file)?.vm.mappings;
        self.drop_mapping(&mut root, index);
        self.file_mut(file)?.vm.mappings = root;
        Ok(())
    }

    /// Optional placement changes must never wait for GPU users while
    /// holding the memory lock. A buffer can be busy through any mapped VM
    /// even when its own fence set is empty.
    pub(crate) fn idle_for_move<F: FenceOps>(&mut self, fences: &mut F, slot: usize) -> bool {
        if !self.bos[slot].fences.is_idle(fences, Usage::Read) {
            return false;
        }
        let mut cursor = self.bos[slot].mappings;
        while cursor != NIL {
            let file = self.mappings.get(cursor).file;
            if !self.file_mut(file).is_ok_and(|record| record.vm.fences.is_idle(fences, Usage::Read)) {
                return false;
            }
            cursor = self.mappings.next_of_bo(cursor);
        }
        true
    }

    /// A VM fence also covers buffers omitted from the job's explicit list.
    /// Wait before detaching any backing, while the old PTEs are still usable.
    /// The memory lock prevents new submissions between this check and remap.
    pub(crate) fn wait_mapped_vms<F: FenceOps>(&mut self, fences: &mut F, id: BoId) -> Result<()> {
        let mut cursor = self.record(id)?.mappings;
        while cursor != NIL {
            let file = self.mappings.get(cursor).file;
            self.wait_vm_idle(fences, file)?;
            cursor = self.mappings.next_of_bo(cursor);
        }
        Ok(())
    }

    /// Rewrite mappings after wait_mapped_vms and the backing change.
    pub(crate) fn remap_bo<B: MemoryBridge>(&mut self, bridge: &mut B, id: BoId) -> Result<()> {
        let mut cursor = self.record(id)?.mappings;
        let mut result = Ok(());

        while cursor != NIL {
            let mapping = *self.mappings.get(cursor);
            let index = cursor;
            cursor = self.mappings.next_of_bo(index);

            // A shared BO may span CPU and SDMA VMs. Finish each update with
            // its own HDP flush or engine wait, including partial writes.
            let written = self.write_range(bridge, mapping.file, mapping.start, mapping.last, PteSource::Mapping(index));
            let written = written.and(self.pt_commit(bridge));

            if let Ok(record) = self.file_mut(mapping.file) {
                record.vm.tlb_sequence += 1;

                if written.is_err() {
                    record.vm.valid = false;
                }
            }

            if result.is_ok() {
                result = written;
            }
        }

        result
    }

    /// Runs one GEM_VA operation in a file's VM.
    pub fn gem_va<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        request: &VaRequest,
    ) -> Result<()> {
        self.file(file)?;

        match request.operation {
            VaOperation::Map => self.va_map(bridge, file, request),
            VaOperation::Unmap => self.va_unmap(bridge, fences, file, request),
            VaOperation::Clear => self.va_clear(bridge, fences, file, request.va, request.size),
            VaOperation::Replace => {
                self.check_map(request)?;
                self.va_clear(bridge, fences, file, request.va, request.size)?;
                self.va_map(bridge, file, request)
            }
        }
    }

    /// amdgpu_vm_bo_map's argument checks; returns the first and last VA page.
    fn check_map(&self, request: &VaRequest) -> Result<(u64, u64)> {
        let aligned = page_aligned(request.va) && page_aligned(request.offset) && page_aligned(request.size);
        let end = request.offset.checked_add(request.size).ok_or(Error::InvalidArgument)?;
        let va_end = request.va.checked_add(request.size).ok_or(Error::InvalidArgument)?;

        if !aligned || request.size == 0 {
            return Err(Error::InvalidArgument);
        }

        if let Some(id) = request.bo {
            if end > self.record(id)?.size {
                return Err(Error::InvalidArgument);
            }
        }

        if va_end > self.max_pfn << GPU_PAGE_SHIFT {
            return Err(Error::InvalidArgument);
        }

        Ok((request.va >> GPU_PAGE_SHIFT, (va_end >> GPU_PAGE_SHIFT) - 1))
    }

    fn va_map<B: MemoryBridge>(&mut self, bridge: &mut B, file: FileId, request: &VaRequest) -> Result<()> {
        let (start, last) = self.check_map(request)?;
        let mut root = self.file(file)?.vm.mappings;

        // amdgpu_vm_verify_parameters: the new range may not overlap a mapping.
        if self.mappings.overlaps(root, start, last) {
            return Err(Error::InvalidArgument);
        }

        let bo = if request.flags & VM_PAGE_PRT != 0 { None } else { request.bo };
        let mapping = Mapping::new(start, last, request.offset, request.flags, bo, file);
        let index = self.mappings.alloc(mapping)?;

        self.mappings.insert(&mut root, index);
        self.file_mut(file)?.vm.mappings = root;

        if let Some(id) = bo {
            let mut head = self.record(id)?.mappings;
            self.mappings.link_bo(&mut head, index);
            self.bos[id.slot as usize].mappings = head;
        }

        let written = self.write_range(bridge, file, start, last, PteSource::Mapping(index));
        let committed = self.pt_commit(bridge);
        if let Err(error) = written.and(committed) {
            // The new range had no prior mapping. Keep its backing linked
            // until the rollback has reached the GPU.
            let cleared = self.write_range(bridge, file, start, last, PteSource::Clear);
            let flushed = self.pt_commit(bridge);
            self.file_mut(file)?.vm.tlb_sequence += 1;

            if cleared.and(flushed).is_ok() {
                let mut root = self.file(file)?.vm.mappings;
                self.drop_mapping(&mut root, index);
                self.file_mut(file)?.vm.mappings = root;
            } else {
                self.file_mut(file)?.vm.valid = false;
            }

            return Err(error);
        }

        Ok(())
    }

    /// amdgpu_vm_bo_unmap: the mapping must start exactly at va and belong to the buffer.
    fn va_unmap<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        request: &VaRequest,
    ) -> Result<()> {
        let page = request.va >> GPU_PAGE_SHIFT;
        let root = self.file(file)?.vm.mappings;
        let bo = if request.flags & VM_PAGE_PRT != 0 { None } else { request.bo };

        let index = self.mappings.find(root, page).ok_or(Error::NoEntry)?;
        let mapping = self.mappings.get(index);

        if mapping.start != page || mapping.bo != bo {
            return Err(Error::NoEntry);
        }

        self.unmap_one(bridge, fences, file, index)
    }

    /// amdgpu_vm_bo_clear_mappings: removes [va, va + size) from every mapping it
    /// touches, keeping the parts outside the range as new mappings.
    fn va_clear<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        file: FileId,
        va: u64,
        size: u64,
    ) -> Result<()> {
        if !page_aligned(va) || !page_aligned(size) || size == 0 {
            return Err(Error::InvalidArgument);
        }

        let start = va >> GPU_PAGE_SHIFT;
        let last = start + (size >> GPU_PAGE_SHIFT) - 1;
        let mut root = self.file(file)?.vm.mappings;
        let mut cursor = self.mappings.first_ending_at_or_after(root, start);

        if cursor == NIL || self.mappings.get(cursor).start > last {
            return Ok(());
        }

        // A split can leave two pieces, so make sure the arena has room for them.
        if self.mappings.free_count() < 2 {
            return Err(Error::OutOfMemory);
        }

        self.wait_vm_idle(fences, file)?;

        let mut result = Ok(());

        while cursor != NIL && self.mappings.get(cursor).start <= last {
            let mapping = *self.mappings.get(cursor);
            let index = cursor;
            cursor = self.mappings.successor(index);

            self.drop_mapping(&mut root, index);

            let mut pieces = [None; 2];
            if mapping.start < start {
                let before = mapping.piece(mapping.start, start - 1);
                pieces[0] = Some(self.add_piece(&mut root, before)?);
            }

            if mapping.last > last {
                let after = mapping.piece(last + 1, mapping.last);
                pieces[1] = Some(self.add_piece(&mut root, after)?);
            }

            self.file_mut(file)?.vm.mappings = root;
            let cleared =
                self.write_range(bridge, file, mapping.start.max(start), mapping.last.min(last), PteSource::Clear);

            result = result.and(cleared);
            // A VRAM fragment can cover both sides of the cut, even across
            // PDB0 entries. Recompute its bounds after installing both pieces.
            if pieces != [None; 2] && mapping.bo.is_some_and(|id| self.bos[id.slot as usize].domain == Domain::Vram) {
                for piece in pieces.into_iter().flatten() {
                    result = result.and(self.rewrite_mapping(bridge, file, piece));
                }
            }
        }

        self.file_mut(file)?.vm.mappings = root;
        self.file_mut(file)?.vm.tlb_sequence += 1;
        result = result.and(self.pt_commit(bridge));
        if result.is_err() {
            // Do not submit through a partially updated translation.
            self.file_mut(file)?.vm.valid = false;
        }
        result
    }

    /// Insert a surviving piece and return its index for fragment updates.
    fn add_piece(&mut self, root: &mut u32, piece: Mapping) -> Result<u32> {
        let index = self.mappings.alloc(piece)?;
        self.mappings.insert(root, index);

        if let Some(id) = piece.bo {
            let mut head = self.record(id)?.mappings;
            self.mappings.link_bo(&mut head, index);
            self.bos[id.slot as usize].mappings = head;
        }

        Ok(index)
    }

    /// The mappings of a buffer in a file's VM, for GEM_OP GET_MAPPING_INFO: calls visit
    /// with (sign-extended start address, size, offset, flags) and returns the count.
    pub fn for_each_mapping<V: FnMut(u64, u64, u64, u64)>(&self, file: FileId, id: BoId, mut visit: V) -> Result<u32> {
        let mut cursor = self.record(id)?.mappings;
        let mut count = 0;

        while cursor != NIL {
            let mapping = self.mappings.get(cursor);

            if mapping.file == file {
                let address = crate::memory::vm::sign_extend(mapping.start << GPU_PAGE_SHIFT);
                visit(address, mapping.pages() << GPU_PAGE_SHIFT, mapping.offset, mapping.flags as u64);
                count += 1;
            }

            cursor = self.mappings.next_of_bo(cursor);
        }

        Ok(count)
    }
}
