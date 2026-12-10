//! Module: slate_xtx::memory::pte
//! Purpose: GPU page-table entry bits and the PTE values for VRAM and system pages.
//! Created: 2026-12-09
//! Ported from: amdgpu_vm.h AMDGPU_PTE_*, amdgpu_ttm.c amdgpu_ttm_tt_pte_flags and
//! gmc_v11_0.c gmc_v11_0_get_vm_pte, get_vm_pde, Linux 7.4-rc6.
//! Architecture: gtt.rs builds GART entries and vm.rs builds per-file PTEs and PDEs
//! here, so both encode memory types the same way. The bits gmc11 already defines
//! (valid, executable, address mask, the MTYPE shift) are imported, not repeated.

use crate::ip::gmc11::gart_pte_flags;
pub use crate::ip::gmc11::{PTE_ADDR_MASK, PTE_EXECUTABLE, PTE_MTYPE_SHIFT, PTE_VALID};
use crate::ip::vmhub::MTYPE_UC;

pub const PTE_SYSTEM: u64 = 1 << 1;
pub const PTE_SNOOPED: u64 = 1 << 2;
pub const PTE_TMZ: u64 = 1 << 3;
pub const PTE_READABLE: u64 = 1 << 5;
pub const PTE_WRITEABLE: u64 = 1 << 6;
pub const PTE_FRAG_SHIFT: u32 = 7;
pub const PTE_FRAG_MASK: u64 = 0x1f;
pub const PTE_PRT: u64 = 1 << 51;
/// A PDB0 entry that maps a 2 MiB page itself instead of pointing at a page table
/// (AMDGPU_PDE_PTE on GC 9 to 11).
pub const PDE_PTE: u64 = 1 << 54;
pub const PTE_LOG: u64 = 1 << 55;
pub const PTE_NOALLOC: u64 = 1 << 58;

/// The three-bit NV10 memory type field.
pub const PTE_MTYPE_MASK: u64 = 0x7 << PTE_MTYPE_SHIFT;

/// Memory types (soc21_enum.h MTYPE_*); UC comes from the hub module.
pub const MTYPE_NC: u32 = 0;
pub const MTYPE_WC: u32 = 1;
pub const MTYPE_CC: u32 = 2;

/// amdgpu_drm.h AMDGPU_VM_PAGE_* and AMDGPU_VM_MTYPE_* mapping flags.
pub const VM_PAGE_READABLE: u32 = 1 << 1;
pub const VM_PAGE_WRITEABLE: u32 = 1 << 2;
pub const VM_PAGE_EXECUTABLE: u32 = 1 << 3;
pub const VM_PAGE_PRT: u32 = 1 << 4;
pub const VM_MTYPE_SHIFT: u32 = 5;
pub const VM_MTYPE_MASK: u32 = 0xf << VM_MTYPE_SHIFT;
pub const VM_MTYPE_DEFAULT: u32 = 0;
pub const VM_MTYPE_NC: u32 = 1 << VM_MTYPE_SHIFT;
pub const VM_MTYPE_WC: u32 = 2 << VM_MTYPE_SHIFT;
pub const VM_MTYPE_CC: u32 = 3 << VM_MTYPE_SHIFT;
pub const VM_MTYPE_UC: u32 = 4 << VM_MTYPE_SHIFT;
pub const VM_MTYPE_RW: u32 = 5 << VM_MTYPE_SHIFT;
pub const VM_PAGE_NOALLOC: u32 = 1 << 9;

/// Replaces the memory type of a PTE (AMDGPU_PTE_MTYPE_NV10).
pub const fn with_mtype(flags: u64, mtype: u32) -> u64 {
    (flags & !PTE_MTYPE_MASK) | ((mtype as u64) << PTE_MTYPE_SHIFT)
}

/// Where the pages behind a PTE live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// VRAM, addressed by physical offset (vram_base_offset + offset).
    Vram,
    /// System pages by bus address; cached pages are snooped.
    System { cached: bool },
}

/// amdgpu_ttm_tt_pde_flags plus pte_flags without the GART bits: valid, system and
/// snoop by backing, readable, writeable unless read-only.
pub const fn backing_flags(backing: Backing, read_only: bool) -> u64 {
    let mut flags = PTE_VALID | PTE_READABLE;

    if !read_only {
        flags |= PTE_WRITEABLE;
    }

    if let Backing::System { cached } = backing {
        flags |= PTE_SYSTEM;

        if cached {
            flags |= PTE_SNOOPED;
        }
    }

    flags
}

/// A GART entry for one system page (amdgpu_ttm_tt_pte_flags with gart_pte_flags).
pub const fn gart_entry(bus_address: u64, cached: bool) -> u64 {
    (bus_address & PTE_ADDR_MASK) | backing_flags(Backing::System { cached }, false) | gart_pte_flags()
}

/// Applies the mapping flags of GEM_VA to a PTE (amdgpu_gem_va_map_flags, then
/// gmc_v11_0_get_vm_pte). The mapping can only remove read or write permission the
/// backing grants, as amdgpu_vm_bo_update filters them.
pub const fn mapping_flags(base: u64, vm_flags: u32) -> u64 {
    let mut flags = base & !(PTE_READABLE | PTE_WRITEABLE | PTE_EXECUTABLE);

    if vm_flags & VM_PAGE_READABLE != 0 {
        flags |= base & PTE_READABLE;
    }

    if vm_flags & VM_PAGE_WRITEABLE != 0 {
        flags |= base & PTE_WRITEABLE;
    }

    if vm_flags & VM_PAGE_EXECUTABLE != 0 {
        flags |= PTE_EXECUTABLE;
    }

    flags = match vm_flags & VM_MTYPE_MASK {
        VM_MTYPE_WC => with_mtype(flags, MTYPE_WC),
        VM_MTYPE_CC => with_mtype(flags, MTYPE_CC),
        VM_MTYPE_UC => with_mtype(flags, MTYPE_UC),
        _ => with_mtype(flags, MTYPE_NC),
    };

    if vm_flags & VM_PAGE_NOALLOC != 0 {
        flags |= PTE_NOALLOC;
    } else {
        flags &= !PTE_NOALLOC;
    }

    if vm_flags & VM_PAGE_PRT != 0 {
        flags |= PTE_PRT | PTE_SNOOPED | PTE_LOG | PTE_SYSTEM;
        flags &= !PTE_VALID;
    }

    flags
}

/// mapping_flags for a buffer's pages, with the last step of gmc_v11_0_get_vm_pte: a
/// buffer created coherent, ext-coherent or uncached is mapped MTYPE_UC whatever the
/// mapping asked, so the GPU's caches never hold its lines (KFD signals, AQL rings).
pub const fn bo_mapping_flags(base: u64, vm_flags: u32, bo_flags: u64) -> u64 {
    use crate::memory::bo::create;
    let flags = mapping_flags(base, vm_flags);

    if bo_flags & (create::COHERENT | create::EXT_COHERENT | create::UNCACHED) != 0 {
        with_mtype(flags, MTYPE_UC)
    } else {
        flags
    }
}

/// The PRT entry: an unmapped page of a partially resident texture (no backing).
pub const fn prt_entry(vm_flags: u32) -> u64 {
    mapping_flags(0, vm_flags | VM_PAGE_PRT)
}

/// The fragment field of a PTE for a run of 2^fragment pages that is aligned in both
/// the VA and the backing (amdgpu_vm_pte_fragment).
pub const fn with_fragment(flags: u64, fragment: u32) -> u64 {
    (flags & !(PTE_FRAG_MASK << PTE_FRAG_SHIFT)) | (((fragment as u64) & PTE_FRAG_MASK) << PTE_FRAG_SHIFT)
}

/// A page directory entry pointing at the next level, by its physical VRAM address
/// (gmc_v11_0_get_vm_pde without translate_further, which bare-metal GC 11 leaves off).
pub const fn pde_entry(physical: u64) -> u64 {
    (physical & PTE_ADDR_MASK) | PTE_VALID
}
