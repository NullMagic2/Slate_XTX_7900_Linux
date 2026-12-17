//! Module: slate_xtx::memory::vm
//! Purpose: per-file GPU virtual memory: page-directory tree, VA limits and VM state.
//! Created: 2026-12-09
//! Ported from: amdgpu_vm.c (amdgpu_vm_init, amdgpu_vm_bo_map checks), amdgpu_vm_pt.c
//! (level shifts, amdgpu_vm_pt_create) and amdgpu_vm_cpu.c, Linux 7.4-rc6.
//! Architecture: every DRM file gets one Vm with a root directory in VRAM. GC 11 uses a
//! 48-bit space with three directory levels and 512-entry tables (gmc11 VM_NUM_LEVEL,
//! VM_BLOCK_SIZE). Tables are pinned 4 KiB VRAM pages updated by CPU through BAR 0
//! (vm_update_mode CPU) until the SDMA path lands; the tree shape is mirrored in RAM.

use core::ops::DerefMut;

use crate::error::{Error, Result};
use crate::ip::gmc11::{GMC_HOLE_START, VM_BLOCK_SIZE, VM_NUM_LEVEL};
use crate::memory::fences::FenceSet;

/// Entries per directory or table (2^VM_BLOCK_SIZE).
pub const TABLE_ENTRIES: usize = 1 << VM_BLOCK_SIZE;

/// Bytes of one table entry.
pub const ENTRY_BYTES: u64 = 8;

/// GPU page shift (AMDGPU_GPU_PAGE_SHIFT).
pub const GPU_PAGE_SHIFT: u32 = 12;
pub const GPU_PAGE_BYTES: u64 = 1 << GPU_PAGE_SHIFT;

/// Directory levels above the page tables; the root is level 0 (AMDGPU_VM_PDB2).
pub const DIRECTORY_LEVELS: u32 = VM_NUM_LEVEL;

/// Reserved VA at the bottom and the top (AMDGPU_VA_RESERVED_BOTTOM and _TOP: the
/// trap handler, seq64 and CSA areas at the top of the space).
pub const VA_RESERVED_BOTTOM: u64 = 1 << 16;
pub const VA_RESERVED_TRAP_SIZE: u64 = 1 << 16;
pub const VA_RESERVED_SEQ64_SIZE: u64 = 2 << 20;
pub const VA_RESERVED_CSA_SIZE: u64 = 2 << 20;
pub const VA_RESERVED_TOP: u64 = VA_RESERVED_TRAP_SIZE + VA_RESERVED_SEQ64_SIZE + VA_RESERVED_CSA_SIZE;

/// The VA hole of a 48-bit space and the mask applied to user addresses
/// (AMDGPU_GMC_HOLE_START, _END and _MASK for max_level 3).
pub const VA_HOLE_START: u64 = GMC_HOLE_START;
pub const VA_HOLE_END: u64 = 0xffff_8000_0000_0000;
pub const VA_HOLE_MASK: u64 = 0x0000_ffff_ffff_ffff;

/// No directory, or no table below an entry.
pub const NO_TABLE: u32 = 0;

/// A last-level directory child that is no table: the entry maps a 2 MiB page itself
/// (PDE_PTE). Never a VRAM page index, since VRAM has far fewer pages.
pub const HUGE_ENTRY: u32 = u32::MAX;

/// Page shift of the VA covered by one entry at a directory level (in GPU pages).
pub const fn level_shift(level: u32) -> u32 {
    (DIRECTORY_LEVELS - level) * VM_BLOCK_SIZE
}

/// Entry index of a VA page at a level.
pub const fn level_index(page: u64, level: u32) -> usize {
    ((page >> level_shift(level)) as usize) & (TABLE_ENTRIES - 1)
}

/// Sign-extends an address in the upper half for userspace (amdgpu_gmc_sign_extend).
pub const fn sign_extend(address: u64) -> u64 {
    if address >= VA_HOLE_START {
        address | VA_HOLE_END
    } else {
        address
    }
}

/// One directory: its VRAM page and its children. At the last directory level the
/// children are page-table VRAM pages; above it they are directory indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Directory {
    pub in_use: bool,
    pub level: u8,
    pub vram_page: u32,
    pub used: u16,
    pub children: [u32; TABLE_ENTRIES],
}

impl Default for Directory {
    fn default() -> Directory {
        Directory { in_use: false, level: 0, vram_page: 0, used: 0, children: [NO_TABLE; TABLE_ENTRIES] }
    }
}

impl Directory {
    /// Resets a directory in place; a whole-struct write would put 2 KiB on the stack.
    fn reset(&mut self, in_use: bool, level: u8, vram_page: u32) {
        self.in_use = in_use;
        self.level = level;
        self.vram_page = vram_page;
        self.used = 0;
        self.children.fill(NO_TABLE);
    }
}

/// The directory arena shared by every VM of a device.
pub struct Directories<S: DerefMut<Target = [Directory]>> {
    entries: S,
    hint: usize,
    used: u32,
}

impl<S: DerefMut<Target = [Directory]>> Directories<S> {
    pub fn new(mut entries: S) -> Result<Directories<S>> {
        if entries.len() < 2 {
            return Err(Error::InvalidArgument);
        }

        for entry in entries.iter_mut() {
            entry.reset(false, 0, 0);
        }

        Ok(Directories { entries, hint: 1, used: 0 })
    }

    pub fn used(&self) -> u32 {
        self.used
    }

    /// Directory slots the arena holds; index 0 stays unused.
    pub fn capacity(&self) -> u32 {
        self.entries.len() as u32 - 1
    }

    /// Takes a free directory slot; index 0 stays unused so NO_TABLE means none.
    pub fn alloc(&mut self, level: u32, vram_page: u32) -> Result<u32> {
        let count = self.entries.len();

        for step in 0..count {
            let index = 1 + (self.hint - 1 + step) % (count - 1);

            if !self.entries[index].in_use {
                self.entries[index].reset(true, level as u8, vram_page);
                self.hint = index;
                self.used += 1;

                return Ok(index as u32);
            }
        }

        Err(Error::OutOfMemory)
    }

    pub fn free(&mut self, index: u32) {
        self.entries[index as usize].reset(false, 0, 0);
        self.used -= 1;
    }

    pub fn get(&self, index: u32) -> &Directory {
        &self.entries[index as usize]
    }

    pub fn get_mut(&mut self, index: u32) -> &mut Directory {
        &mut self.entries[index as usize]
    }
}

/// The VM of one DRM file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vm {
    /// Root directory index, NO_TABLE before init.
    pub root: u32,
    /// Root of the mapping tree.
    pub mappings: u32,
    /// Job fences of this VM; page-table changes that remove translations wait here
    /// (amdgpu_vm_cpu_prepare syncs to the root reservation).
    pub fences: FenceSet,
    /// VM_ALWAYS_VALID buffers may be absent from CS lists. Track their initial
    /// async clear fences per timeline so multiple clears never overwrite one another.
    pub(crate) pending_clears: FenceSet,
    /// True after a completed `pending_clears` SDMA fence was pruned before CS,
    /// ensuring the next submission still performs one cache invalidation.
    pub(crate) clear_sync_pending: bool,
    /// Bumped when translations were removed or changed; a job must flush its VMID's TLB
    /// when this differs from the value it last flushed for (vm->tlb_seq).
    pub tlb_sequence: u64,
    /// Bumped when a buffer of this VM was evicted (CS retries on change).
    pub evictions: u64,
    /// VM_ALWAYS_VALID buffers of this VM evicted since the last CS validated them.
    pub always_valid_evicted: u32,
    pub page_tables: u32,
    /// Physical address of the root directory, for VM_CONTEXT base registers.
    pub root_physical: u64,
    /// MC address of the root directory (amdgpu_bo_gpu_offset of the root).
    pub root_mc: u64,
    /// False once page tables could not be kept consistent; CS refuses the VM then.
    pub valid: bool,
    /// A GEM_VA in this VM failed to update its tables, or a deferred update is due.
    pub update_due: bool,
    /// The last GPU page fault in this VM and its report rate limit.
    pub fault: crate::memory::vm_fault::VmFault,
}

impl Vm {
    /// amdgpu_gmc_pd_addr: what VM_CONTEXT*_PAGE_TABLE_BASE and MES's
    /// page_table_base_addr take, the root's physical address with the valid bit
    /// (gmc_v11_0_get_vm_pde turns the MC address into a physical one).
    pub fn pd_address(&self) -> u64 {
        crate::memory::pte::pde_entry(self.root_physical)
    }
}

/// Address-range check of GEM_VA (amdgpu_gem_va_ioctl): returns the masked VA.
pub fn check_va_range(va: u64, size: u64, max_pfn: u64) -> Result<u64> {
    if va < VA_RESERVED_BOTTOM {
        return Err(Error::InvalidArgument);
    }

    if (VA_HOLE_START..VA_HOLE_END).contains(&va) {
        return Err(Error::InvalidArgument);
    }

    let va = va & VA_HOLE_MASK;
    let vm_size = (max_pfn * GPU_PAGE_BYTES).saturating_sub(VA_RESERVED_TOP);
    let end = va.checked_add(size).ok_or(Error::InvalidArgument)?;

    if end > vm_size {
        return Err(Error::InvalidArgument);
    }

    Ok(va)
}
