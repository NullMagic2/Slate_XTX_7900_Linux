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
use crate::memory::bridge::{read_entry, write_entries, MemoryBridge};
use crate::memory::fences::{FenceOps, Usage};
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
use crate::memory::vram::VRAM_PAGE_SHIFT;
use crate::uapi::file::FileId;

/// Bytes one PDB0 entry maps as a huge page.
const HUGE_PAGE_BYTES: u64 = (TABLE_ENTRIES as u64) << GPU_PAGE_SHIFT;

/// Entries computed and written per batch.
const PTE_BATCH: usize = 32;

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
    fragment_of_aligned(va, va, start, end, 31)
}

/// Computes a hardware-safe PTE fragment bounded by both VA alignment and physical VRAM
/// page alignment, capped at max_fragment. On GFX11 UTCL2, a fragment of f masks the
/// low f page bits of the physical address, so (va ^ phys_page) must have at least f
/// trailing zeros or the GPU will alias onto neighboring VRAM pages.
pub fn fragment_of_aligned(va: u64, phys_page: u64, start: u64, end: u64, max_fragment: u32) -> u32 {
    let align_cap = (va ^ phys_page).trailing_zeros().min(max_fragment);
    let mut piece = start;

    loop {
        let fragment = piece.trailing_zeros().min(63 - (end - piece).leading_zeros()).min(align_cap);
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
    /// Zeroes count entries of a table at a VRAM byte offset through BAR 0.
    fn pt_fill<B: MemoryBridge>(&mut self, bridge: &mut B, offset: u64, count: u64) -> Result<()> {
        bridge.vram_fill64(offset, 0, count)
    }

    /// Writes entries of a table at a VRAM byte offset through BAR 0.
    fn pt_write<B: MemoryBridge>(&mut self, bridge: &mut B, offset: u64, entries: &[u64]) -> Result<()> {
        write_entries(bridge, offset, entries)
    }

    /// Makes CPU-written page-table entries visible to the GPU via an HDP flush.
    pub(crate) fn pt_commit<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<()> {
        bridge.flush_hdp()
    }

    fn physical(&self, vram_page: u64) -> u64 {
        self.vram_base_offset + (vram_page << VRAM_PAGE_SHIFT)
    }

    /// Allocates and zeroes one table page in visible VRAM (amdgpu_vm_pt_create).
    fn new_table<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<u64> {
        let low = self.floor.window_end >> VRAM_PAGE_SHIFT;
        let page = self.vram.alloc_page_above(low, self.vram.visible_pages())?;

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

            // Flush the zeroed table out of WC/HDP before writing the parent PDE so a
            // live GPU/KFD page-table walker never sees stale VRAM behind the new entry.
            if let Err(error) = self.pt_commit(bridge).and_then(|()| self.write_pde(bridge, directory_page, index, table_page)) {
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

        if let Err(error) = self.pt_commit(bridge).and_then(|()| self.write_pde(bridge, directory_page, index, table_page)) {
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
    /// (amdgpu_vm_ptes_update with frag >= the parent shift), when the mapping's backing
    /// there is one 2 MiB-aligned contiguous run; None when 4 KiB entries are needed.
    #[inline(never)]
    fn huge_entry<B: MemoryBridge>(&self, bridge: &mut B, index: u32, page: u64) -> Result<Option<u64>> {
        let mapping = *self.mappings.get(index);
        let record = match mapping.bo {
            Some(id) => self.record(id)?,
            None => return Ok(None),
        };

        let first_bo_page = mapping.offset >> GPU_PAGE_SHIFT;
        let bo_page = first_bo_page + (page - mapping.start);

        match record.domain {
            Domain::Vram => {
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
                let phys_page = physical >> GPU_PAGE_SHIFT;
                let fragment =
                    fragment_of_aligned(page, phys_page, run_start, run_end, crate::ip::gmc11::VM_BLOCK_SIZE);

                Ok(Some(with_fragment((physical & PTE_ADDR_MASK) | flags, fragment) | PDE_PTE))
            }
            Domain::Gtt => {
                let pages = record.pages.as_ref().ok_or(Error::InvalidArgument)?;
                if bo_page + TABLE_ENTRIES as u64 > pages.count() {
                    return Ok(None);
                }

                let mut batch = [0u64; PTE_BATCH];
                let mut base = 0u64;
                let mut offset = 0usize;

                while offset < TABLE_ENTRIES {
                    let count = (TABLE_ENTRIES - offset).min(PTE_BATCH);
                    pages.bus_addresses(bridge, bo_page + offset as u64, &mut batch[..count])?;
                    if offset == 0 {
                        base = batch[0];
                        if base & (HUGE_PAGE_BYTES - 1) != 0 {
                            return Ok(None);
                        }
                    }
                    for (step, &addr) in batch[..count].iter().enumerate() {
                        if addr != base + ((offset + step) as u64) * GPU_PAGE_BYTES {
                            return Ok(None);
                        }
                    }
                    offset += count;
                }

                let flags = bo_mapping_flags(
                    backing_flags(Backing::System { cached: record.cached() }, false),
                    mapping.flags,
                    record.flags,
                );
                let phys_page = base >> GPU_PAGE_SHIFT;
                let fragment = fragment_of_aligned(
                    page,
                    phys_page,
                    page,
                    page + TABLE_ENTRIES as u64,
                    crate::ip::gmc11::VM_BLOCK_SIZE,
                );

                Ok(Some(with_fragment((base & PTE_ADDR_MASK) | flags, fragment) | PDE_PTE))
            }
            _ => Ok(None),
        }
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
        if let Err(error) = self.pt_commit(bridge).and_then(|()| self.write_pde(bridge, directory_page, index, table_page)) {
            self.vram.free_page(table_page);
            return Err(error);
        }

        self.directories.get_mut(directory).children[index] = table_page as u32;
        self.file_mut(file)?.vm.page_tables += 1;

        Ok(table_page)
    }

    #[inline(never)]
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
                        let phys_page = physical >> GPU_PAGE_SHIFT;
                        let fragment =
                            fragment_of_aligned(va, phys_page, run_start, run_end, crate::ip::gmc11::VM_BLOCK_SIZE);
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

                let first_bo_page = mapping.offset >> GPU_PAGE_SHIFT;
                let table_base = page & !(TABLE_ENTRIES as u64 - 1);
                let lo = mapping.start.max(table_base);
                let hi = (mapping.last + 1).min(table_base + TABLE_ENTRIES as u64);

                let mut sub_start = 0;
                while sub_start < out.len() {
                    let base_addr = out[sub_start];
                    let mut sub_end = sub_start + 1;
                    while sub_end < out.len()
                        && out[sub_end] == base_addr.wrapping_add(((sub_end - sub_start) as u64) * GPU_PAGE_BYTES)
                    {
                        sub_end += 1;
                    }

                    let (run_start, run_end) = Self::gtt_run_bounds(
                        bridge,
                        pages,
                        mapping.start,
                        first_bo_page,
                        lo,
                        hi,
                        page + sub_start as u64,
                        page + sub_end as u64,
                        base_addr,
                        sub_start == 0,
                        sub_end == out.len(),
                    )?;

                    for (offset, entry) in out[sub_start..sub_end].iter_mut().enumerate() {
                        let va = page + (sub_start + offset) as u64;
                        let physical = *entry;
                        let phys_page = physical >> GPU_PAGE_SHIFT;
                        let fragment =
                            fragment_of_aligned(va, phys_page, run_start, run_end, crate::ip::gmc11::VM_BLOCK_SIZE);
                        *entry = with_fragment((physical & PTE_ADDR_MASK) | flags, fragment);
                    }

                    sub_start = sub_end;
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

    /// Extends a contiguous GTT DMA sub-run backward and/or forward up to [lo, hi)
    /// (the mapping clamped to one 512-page leaf table) so PTE fragments match across
    /// PTE_BATCH boundaries.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn gtt_run_bounds<B: MemoryBridge>(
        bridge: &mut B,
        pages: &crate::memory::bridge::SystemPages,
        mapping_start: u64,
        first_bo_page: u64,
        lo: u64,
        hi: u64,
        base_va: u64,
        mut run_end: u64,
        base_addr: u64,
        extend_back: bool,
        extend_fwd: bool,
    ) -> Result<(u64, u64)> {
        let mut run_start = base_va;
        let mut probe = [0u64; PTE_BATCH];

        if extend_back {
            'back: while run_start > lo {
                let chunk = ((run_start - lo) as usize).min(PTE_BATCH);
                let probe_va = run_start - chunk as u64;
                let probe_bo = first_bo_page + (probe_va - mapping_start);
                pages.bus_addresses(bridge, probe_bo, &mut probe[..chunk])?;
                for i in (0..chunk).rev() {
                    let va = probe_va + i as u64;
                    let expected = base_addr.checked_sub((base_va - va) * GPU_PAGE_BYTES);
                    if expected == Some(probe[i]) {
                        run_start = va;
                    } else {
                        break 'back;
                    }
                }
            }
        }

        if extend_fwd {
            'fwd: while run_end < hi {
                let chunk = ((hi - run_end) as usize).min(PTE_BATCH);
                let probe_va = run_end;
                let probe_bo = first_bo_page + (probe_va - mapping_start);
                pages.bus_addresses(bridge, probe_bo, &mut probe[..chunk])?;
                for (i, &addr) in probe[..chunk].iter().enumerate() {
                    let va = probe_va + i as u64;
                    let expected = base_addr.checked_add((va - base_va) * GPU_PAGE_BYTES);
                    if expected == Some(addr) {
                        run_end = va + 1;
                    } else {
                        break 'fwd;
                    }
                }
            }
        }

        Ok((run_start, run_end))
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
        let mut entries = [0u64; PTE_BATCH];
        let mut page = start;

        while page <= last {
            let table_end = (page | (TABLE_ENTRIES as u64 - 1)).min(last);
            let whole_table = page & (TABLE_ENTRIES as u64 - 1) == 0 && table_end - page + 1 == TABLE_ENTRIES as u64;

            // A whole 2 MiB of one contiguous VRAM run goes in the PDB0 entry itself.
            if whole_table {
                let done = match source {
                    PteSource::Clear => self.clear_huge(bridge, file, page)?,
                    PteSource::Mapping(index) => match self.huge_entry(bridge, index, page)? {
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
                    return Ok(self.huge_entry(bridge, mapping, start)? == Some(observed));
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

        // Flush UTCL2/PDE caches on the next submit so newly populated page table
        // entries are visible to GPU rings reusing this VMID.
        self.file_mut(file)?.vm.tlb_sequence += 1;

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
            // A VRAM or GTT fragment can cover both sides of the cut, even across
            // PDB0 entries. Recompute its bounds after installing both pieces.
            if pieces != [None; 2]
                && mapping.bo.is_some_and(|id| matches!(self.bos[id.slot as usize].domain, Domain::Vram | Domain::Gtt))
            {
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
