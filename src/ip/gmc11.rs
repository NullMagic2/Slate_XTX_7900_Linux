//! Module: slate_xtx::ip::gmc11
//! Purpose: the GMC 11 block: VRAM sizing, GPU address placement, the GART table and
//! the MMHUB enable that makes GPU memory usable.
//! Created: 2026-12-09
//! Ported from: gmc_v11_0.c (mc_init, vram_gtt_location, gart_init, hw_init, hw_fini),
//! amdgpu_gmc.c (vram_location, gart_location, set_agp_default, set_gart_size) and
//! amdgpu_vm_adjust_size for GC 11, Linux 7.4-rc6.
//! Architecture: registered second in the IP lifecycle, after COMMON. It computes the
//! layout in sw_init and programs the MMHUB through vmhub in hw_init; the GFXHUB is
//! enabled by the GFX block with the same vmhub sequence and this block's config.

use super::soc21::{cg, flush_hdp};
use super::vmhub::{self, HubConfig, MMHUB_REGS};
use super::Hardware;
use crate::device::ip::{BlockType, GatingState, IpBlock, LifecycleHooks};
use crate::error::Result;
use crate::memory::layout::KernelVram;
use crate::regs::athub_3_0_0::{athub_misc_cntl, ATHUB_MISC_CNTL};
use crate::regs::mmhub_3_0_0::{mm_atc_l2_misc_cg, MM_ATC_L2_MISC_CG};
use crate::regs::nbio_4_3_0::RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE;
use crate::regs::{Field, Reg};

/// What GMC needs from the device beyond register access.
pub trait GmcContext: Hardware + LifecycleHooks {
    /// CPU-visible VRAM: the length of BAR 0 after any resize.
    fn aperture_size(&self) -> u64;
    /// Start of the region the VBIOS reserves at the top of VRAM, if it names one.
    fn firmware_top(&self) -> Option<u64>;
    /// Bus address of the zeroed system page that faulting accesses are sent to.
    fn dummy_page(&mut self) -> Result<u64>;
    /// Bus address of the kernel's host pool, allocated on first use; 0 without one.
    fn host_pool(&mut self) -> Result<u64> {
        Ok(0)
    }

    /// Keeps the layout and the remaining kernel VRAM for blocks that come up after GMC,
    /// such as PSP, so every fixed range comes from the same allocator.
    fn keep_vram_layout(&mut self, _layout: McLayout, _vram: KernelVram) {}
    /// Keeps the hub configuration so GFX can enable the GFXHUB with the same values.
    fn keep_hub_config(&mut self, _config: HubConfig) {}
    /// adev->cg_flags and pg_flags after the cg_mask and pg_mask parameters.
    fn gating_flags(&self) -> (u64, u32) {
        (0, 0)
    }
}

/// Sets or clears one gating field, writing only when the register changes.
fn update_field<H: Hardware + ?Sized>(hw: &mut H, reg: Reg, field: Field, enable: bool) -> Result<()> {
    let old = hw.read(reg)?;
    let new = field.set(old, enable as u32);
    if new != old {
        hw.write(reg, new)?;
    }
    Ok(())
}

/// RCC_CONFIG_MEMSIZE counts MiB.
const MEMSIZE_UNIT_SHIFT: u32 = 20;

/// amdgpu_gmc_set_gart_size default for GMC 11 (amdgpu_gart_size = -1).
pub const DEFAULT_GART_SIZE: u64 = 512 << 20;

/// GPU page size and the bytes one GART entry takes.
pub const GPU_PAGE_SIZE: u64 = 4096;
pub const GART_ENTRY_BYTES: u64 = 8;

/// 48-bit MC address space; with three page-table levels the hole starts at bit 47.
pub const MC_MASK: u64 = 0xffff_ffff_ffff;
pub const GMC_HOLE_START: u64 = 0x0000_8000_0000_0000;

/// GART placement aligns to 4 GiB so no buffer crosses a 4 GiB segment.
const GART_ALIGN: u64 = 4 << 30;

/// amdgpu_gmc_tmz_set: GC 11.0.0 is not in its TMZ list, so the trusted memory zone is
/// off whatever the tmz parameter says; secure rings and encrypted buffers follow it.
pub const TMZ_ENABLED: bool = false;

/// AGP is disabled by default: start above end (amdgpu_gmc_set_agp_default).
pub const AGP_DISABLED_START: u64 = 0xffff_ffff_ffff;

/// amdgpu_vm_adjust_size(adev, 256 * 1024, 9, 3, 48) on GC 11: a 256 TiB VM with three
/// page-table levels below the root and 512-entry blocks.
pub const VM_SIZE_GIB: u64 = 256 * 1024;
pub const VM_NUM_LEVEL: u32 = 3;
pub const VM_BLOCK_SIZE: u32 = 9;
const GIB_TO_PAGES_SHIFT: u32 = 18;

/// PTE and PDE bits (amdgpu_vm.h): valid, executable, and the NV10 memory type field.
pub const PTE_VALID: u64 = 1 << 0;
pub const PTE_EXECUTABLE: u64 = 1 << 4;
pub const PTE_MTYPE_SHIFT: u32 = 48;

/// Physical address bits a PTE carries (adev->gmc.pte_addr_mask).
pub const PTE_ADDR_MASK: u64 = 0x0000_FFFF_FFFF_F000;

/// The default page for unmapped system-aperture accesses is one GPU page of VRAM.
pub const MEM_SCRATCH_SIZE: u64 = GPU_PAGE_SIZE;
/// GART pages of the kernel's host pool (submit::host).
pub const HOST_POOL_PAGES: u64 = crate::submit::host::HOST_POOL_BYTES / GPU_PAGE_SIZE;

/// No-retry faults are on for GMC 11 by default (amdgpu_noretry = -1).
const NORETRY_DEFAULT: bool = true;

/// Flush type 0 is a legacy flush.
pub const FLUSH_TYPE_LEGACY: u32 = 0;

/// VMID 0 is the kernel's GART context.
const GART_VMID: u32 = 0;

/// Memory controller layout (the parts of struct amdgpu_gmc GMC 11 fills).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct McLayout {
    pub mc_vram_size: u64,
    pub real_vram_size: u64,
    pub visible_vram_size: u64,
    pub vram_start: u64,
    pub vram_end: u64,
    pub fb_start: u64,
    pub fb_end: u64,
    pub gart_size: u64,
    pub gart_start: u64,
    pub gart_end: u64,
    pub agp_start: u64,
    pub agp_end: u64,
    pub vram_base_offset: u64,
    pub max_pfn: u64,
}

impl McLayout {
    /// An all-zero layout, usable in a static.
    pub const EMPTY: McLayout = McLayout {
        mc_vram_size: 0,
        real_vram_size: 0,
        visible_vram_size: 0,
        vram_start: 0,
        vram_end: 0,
        fb_start: 0,
        fb_end: 0,
        gart_size: 0,
        gart_start: 0,
        gart_end: 0,
        agp_start: 0,
        agp_end: 0,
        vram_base_offset: 0,
        max_pfn: 0,
    };

    /// Computes the layout from the hardware facts, as gmc_v11_0_mc_init and
    /// gmc_v11_0_vram_gtt_location do.
    pub fn new(memsize_mib: u32, aperture: u64, fb_base: u64, fb_offset: u64) -> McLayout {
        let mc_vram_size = (memsize_mib as u64) << MEMSIZE_UNIT_SHIFT;
        let vram_start = fb_base;
        let vram_end = vram_start + mc_vram_size - 1;
        let max_mc_address = MC_MASK.min(GMC_HOLE_START - 1);

        // GART at the top of the MC space, shrunk if neither side of VRAM can hold it.
        let size_below = vram_start;
        let size_above = max_mc_address + 1 - (vram_end + 1).next_multiple_of(GART_ALIGN);
        let gart_size = DEFAULT_GART_SIZE.min(size_below.max(size_above));
        let gart_start = (max_mc_address - gart_size + 1) & !(GART_ALIGN - 1);

        McLayout {
            mc_vram_size,
            real_vram_size: mc_vram_size,
            visible_vram_size: aperture.min(mc_vram_size),
            vram_start,
            vram_end,
            fb_start: vram_start,
            fb_end: vram_end,
            gart_size,
            gart_start,
            gart_end: gart_start + gart_size - 1,
            agp_start: AGP_DISABLED_START,
            agp_end: 0,
            vram_base_offset: fb_offset,
            max_pfn: VM_SIZE_GIB << GIB_TO_PAGES_SHIFT,
        }
    }

    /// Physical address of a VRAM MC address (amdgpu_gmc_vram_mc2pa).
    pub fn mc_to_pa(&self, mc: u64) -> u64 {
        mc - self.vram_start + self.vram_base_offset
    }

    /// Number of GPU pages the GART maps.
    pub fn gart_pages(&self) -> u64 {
        self.gart_size / GPU_PAGE_SIZE
    }

    /// The GART pages below the kernel's host pool, which the GTT manager hands out.
    pub fn user_gart_pages(&self) -> u64 {
        self.gart_pages().saturating_sub(HOST_POOL_PAGES)
    }

    /// GPU address of the host pool: the top HOST_POOL_PAGES of the GART.
    pub fn host_pool_start(&self) -> u64 {
        self.gart_start + self.user_gart_pages() * GPU_PAGE_SIZE
    }
}

/// Flags of a kernel GART PTE: uncached and executable (gmc_v11_0_gart_init).
pub const fn gart_pte_flags() -> u64 {
    ((vmhub::MTYPE_UC as u64) << PTE_MTYPE_SHIFT) | PTE_EXECUTABLE
}

/// The GMC 11 block and the layout it owns.
#[derive(Debug, Default)]
pub struct Gmc11 {
    pub layout: McLayout,
    /// VRAM offsets of the GART table and the default page.
    pub gart_table: u64,
    pub mem_scratch: u64,
    pub dummy_page: u64,
    /// Bus address of the kernel's host pool; 0 on a device without one.
    pub host_pool: u64,
}

impl Gmc11 {
    /// The hub configuration both hubs are programmed with.
    pub fn hub_config(&self) -> HubConfig {
        let layout = &self.layout;

        HubConfig {
            gart_table_pd: layout.mc_to_pa(layout.vram_start + self.gart_table) | PTE_VALID,
            gart_start: layout.gart_start,
            gart_end: layout.gart_end,
            agp_start: layout.agp_start,
            agp_end: layout.agp_end,
            fb_start: layout.fb_start,
            fb_end: layout.fb_end,
            default_page: layout.mc_to_pa(layout.vram_start + self.mem_scratch),
            dummy_page: self.dummy_page,
            num_level: VM_NUM_LEVEL,
            block_size: VM_BLOCK_SIZE,
            max_pfn: layout.max_pfn,
            noretry: NORETRY_DEFAULT,
        }
    }

    /// Points every GART entry at the dummy page, as amdgpu_gart_unbind leaves unused ones.
    fn clear_gart<C: GmcContext>(&self, hw: &mut C) -> Result<()> {
        hw.vram_fill64(self.gart_table, self.dummy_page & PTE_ADDR_MASK, self.layout.gart_pages())
    }

    /// Maps the host pool at the top of the GART, as amdgpu_ttm_alloc_gart does for a
    /// kernel GTT buffer. The pool never moves, so this runs once per hardware init.
    fn bind_host_pool<C: GmcContext>(&self, hw: &mut C) -> Result<()> {
        if self.host_pool == 0 {
            return Ok(());
        }

        let first = self.gart_table + self.layout.user_gart_pages() * GART_ENTRY_BYTES;
        for page in 0..HOST_POOL_PAGES {
            let entry = crate::memory::pte::gart_entry(self.host_pool + page * GPU_PAGE_SIZE, true);
            hw.vram_fill64(first + page * GART_ENTRY_BYTES, entry, 1)?;
        }

        Ok(())
    }
}

impl<C: GmcContext> IpBlock<C> for Gmc11 {
    fn block_type(&self) -> BlockType {
        BlockType::Gmc
    }

    fn name(&self) -> &'static str {
        "gmc_v11_0"
    }

    fn sw_init(&mut self, hw: &mut C) -> Result<()> {
        let memsize = hw.read(RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE)?;
        let fb_base = vmhub::fb_location(hw, &MMHUB_REGS)?;
        let fb_offset = vmhub::mc_fb_offset(hw, &MMHUB_REGS)?;
        self.layout = McLayout::new(memsize, hw.aperture_size(), fb_base, fb_offset);

        // The GART table and default page are fixed kernel ranges in visible VRAM.
        let mut vram = KernelVram::new(self.layout.real_vram_size, self.layout.visible_vram_size, hw.firmware_top())?;
        self.gart_table = vram.reserve(self.layout.gart_pages() * GART_ENTRY_BYTES, GPU_PAGE_SIZE)?;
        self.mem_scratch = vram.reserve(MEM_SCRATCH_SIZE, GPU_PAGE_SIZE)?;
        self.dummy_page = hw.dummy_page()?;
        self.host_pool = hw.host_pool()?;
        hw.keep_vram_layout(self.layout, vram);

        Ok(())
    }

    fn hw_init(&mut self, hw: &mut C) -> Result<()> {
        hw.keep_hub_config(self.hub_config());
        self.clear_gart(hw)?;
        self.bind_host_pool(hw)?;
        vmhub::gart_enable(hw, &MMHUB_REGS, &self.hub_config())?;

        // Flush HDP after the hub is up, then report faults and continue (vm_fault_stop 0).
        flush_hdp(hw)?;
        vmhub::set_fault_enable_default(hw, &MMHUB_REGS, true)?;
        vmhub::flush_tlb(hw, &MMHUB_REGS, GART_VMID, FLUSH_TYPE_LEGACY)
    }

    fn hw_fini(&mut self, hw: &mut C) -> Result<()> {
        vmhub::gart_disable(hw, &MMHUB_REGS)
    }

    fn suspend(&mut self, hw: &mut C) -> Result<()> {
        vmhub::gart_disable(hw, &MMHUB_REGS)
    }

    fn resume(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_init(self, hw)
    }

    /// gmc_v11_0_set_clockgating_state: mmhub_v3_0_set_clockgating (MC MGCG and LS on
    /// MM_ATC_L2_MISC_CG), then athub_v3_0_set_clockgating (ATHUB 3.0.0: MGCG and LS).
    fn set_clockgating_state(&mut self, hw: &mut C, state: GatingState) -> Result<()> {
        let (cg_flags, _) = hw.gating_flags();
        let gate = state == GatingState::Gate;

        if cg_flags & cg::MC_MGCG != 0 {
            update_field(hw, MM_ATC_L2_MISC_CG, mm_atc_l2_misc_cg::ENABLE, gate)?;
        }
        if cg_flags & cg::MC_LS != 0 {
            update_field(hw, MM_ATC_L2_MISC_CG, mm_atc_l2_misc_cg::MEM_LS_ENABLE, gate)?;
        }

        let athub_mgcg = gate && cg_flags & cg::ATHUB_MGCG != 0;
        update_field(hw, ATHUB_MISC_CNTL, athub_misc_cntl::CG_ENABLE, athub_mgcg)?;
        let athub_ls = gate && cg_flags & cg::ATHUB_LS != 0;
        update_field(hw, ATHUB_MISC_CNTL, athub_misc_cntl::CG_MEM_LS_ENABLE, athub_ls)
    }

    /// gmc_v11_0_get_clockgating_state.
    fn get_clockgating_state(&mut self, hw: &mut C) -> u64 {
        let mut flags = 0;
        if let Ok(data) = hw.read(MM_ATC_L2_MISC_CG) {
            if data & mm_atc_l2_misc_cg::ENABLE.mask != 0 {
                flags |= cg::MC_MGCG;
            }
            if data & mm_atc_l2_misc_cg::MEM_LS_ENABLE.mask != 0 {
                flags |= cg::MC_LS;
            }
        }
        if let Ok(data) = hw.read(ATHUB_MISC_CNTL) {
            if data & athub_misc_cntl::CG_ENABLE.mask != 0 {
                flags |= cg::ATHUB_MGCG;
            }
            if data & athub_misc_cntl::CG_MEM_LS_ENABLE.mask != 0 {
                flags |= cg::ATHUB_LS;
            }
        }
        flags
    }
}
