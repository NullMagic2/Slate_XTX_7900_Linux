//! Module: slate_xtx::ip::vmhub
//! Purpose: program a VM hub (MMHUB 3.0 or GFXHUB 3.0): GART aperture, system aperture,
//! TLB and L2 cache, VM contexts, invalidation engines and TLB flushes.
//! Created: 2026-12-09
//! Ported from: mmhub_v3_0.c, gfxhub_v3_0.c and gmc_v11_0.c flush_gpu_tlb, Linux 7.4-rc6.
//! Architecture: gmc11 enables the MMHUB at GMC hw_init; the GFX block (M04) will call
//! the same sequence for the GFXHUB. The two hubs differ only in register names and two
//! fault-control details, so one sequence takes a HubRegs table; field layouts come
//! from the MMHUB tables, and tests check the GC tables use the same layouts.

use super::Hardware;
use crate::error::{Error, Result};
use crate::regs::gc_11_0_0 as gc;
use crate::regs::mmhub_3_0_0 as mm;
use crate::regs::Reg;

/// Every register the sequence touches, for one hub.
#[derive(Clone, Copy, Debug)]
pub struct HubRegs {
    pub kind: HubKind,
    pub fb_location_base: Reg,
    pub fb_offset: Reg,
    pub agp_base: Reg,
    pub agp_bot: Reg,
    pub agp_top: Reg,
    pub aperture_low: Reg,
    pub aperture_high: Reg,
    pub aperture_default_lsb: Reg,
    pub aperture_default_msb: Reg,
    pub l1_tlb_cntl: Reg,
    pub ctx0_base_lo: Reg,
    pub ctx0_base_hi: Reg,
    pub ctx0_start_lo: Reg,
    pub ctx0_start_hi: Reg,
    pub ctx0_end_lo: Reg,
    pub ctx0_end_hi: Reg,
    pub fault_default_lo: Reg,
    pub fault_default_hi: Reg,
    pub fault_cntl: Reg,
    /// VM_L2_PROTECTION_FAULT_STATUS, read and cleared per fault (gmc_v11_0_process_interrupt).
    pub fault_status: Reg,
    pub fault_cntl2: Reg,
    pub l2_cntl: Reg,
    pub l2_cntl2: Reg,
    pub l2_cntl3: Reg,
    pub l2_cntl4: Reg,
    pub l2_cntl5: Reg,
    pub ctx0_cntl: Reg,
    pub ctx1_cntl: Reg,
    pub identity_low_lo: Reg,
    pub identity_low_hi: Reg,
    pub identity_high_lo: Reg,
    pub identity_high_hi: Reg,
    pub identity_offset_lo: Reg,
    pub identity_offset_hi: Reg,
    pub ctx1_base_lo: Reg,
    pub ctx1_start_lo: Reg,
    pub ctx1_start_hi: Reg,
    pub ctx1_end_lo: Reg,
    pub ctx1_end_hi: Reg,
    pub eng0_range_lo: Reg,
    pub eng0_range_hi: Reg,
    pub eng1_range_lo: Reg,
    pub eng0_req: Reg,
    pub eng1_req: Reg,
    pub eng0_sem: Reg,
    pub eng0_ack: Reg,
    pub bank_select_reserved_cid2: Reg,
}

/// Which hub a table describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HubKind {
    Mmhub,
    Gfxhub,
}

/// MMHUB 3.0.0 registers.
pub const MMHUB_REGS: HubRegs = HubRegs {
    kind: HubKind::Mmhub,
    fb_location_base: mm::MMMC_VM_FB_LOCATION_BASE,
    fb_offset: mm::MMMC_VM_FB_OFFSET,
    agp_base: mm::MMMC_VM_AGP_BASE,
    agp_bot: mm::MMMC_VM_AGP_BOT,
    agp_top: mm::MMMC_VM_AGP_TOP,
    aperture_low: mm::MMMC_VM_SYSTEM_APERTURE_LOW_ADDR,
    aperture_high: mm::MMMC_VM_SYSTEM_APERTURE_HIGH_ADDR,
    aperture_default_lsb: mm::MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB,
    aperture_default_msb: mm::MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB,
    l1_tlb_cntl: mm::MMMC_VM_MX_L1_TLB_CNTL,
    ctx0_base_lo: mm::MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,
    ctx0_base_hi: mm::MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,
    ctx0_start_lo: mm::MMVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32,
    ctx0_start_hi: mm::MMVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32,
    ctx0_end_lo: mm::MMVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32,
    ctx0_end_hi: mm::MMVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32,
    fault_default_lo: mm::MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32,
    fault_default_hi: mm::MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32,
    fault_cntl: mm::MMVM_L2_PROTECTION_FAULT_CNTL,
    fault_status: mm::MMVM_L2_PROTECTION_FAULT_STATUS,
    fault_cntl2: mm::MMVM_L2_PROTECTION_FAULT_CNTL2,
    l2_cntl: mm::MMVM_L2_CNTL,
    l2_cntl2: mm::MMVM_L2_CNTL2,
    l2_cntl3: mm::MMVM_L2_CNTL3,
    l2_cntl4: mm::MMVM_L2_CNTL4,
    l2_cntl5: mm::MMVM_L2_CNTL5,
    ctx0_cntl: mm::MMVM_CONTEXT0_CNTL,
    ctx1_cntl: mm::MMVM_CONTEXT1_CNTL,
    identity_low_lo: mm::MMVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_LO32,
    identity_low_hi: mm::MMVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_HI32,
    identity_high_lo: mm::MMVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_LO32,
    identity_high_hi: mm::MMVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_HI32,
    identity_offset_lo: mm::MMVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_LO32,
    identity_offset_hi: mm::MMVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_HI32,
    ctx1_base_lo: mm::MMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32,
    ctx1_start_lo: mm::MMVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32,
    ctx1_start_hi: mm::MMVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32,
    ctx1_end_lo: mm::MMVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32,
    ctx1_end_hi: mm::MMVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32,
    eng0_range_lo: mm::MMVM_INVALIDATE_ENG0_ADDR_RANGE_LO32,
    eng0_range_hi: mm::MMVM_INVALIDATE_ENG0_ADDR_RANGE_HI32,
    eng1_range_lo: mm::MMVM_INVALIDATE_ENG1_ADDR_RANGE_LO32,
    eng0_req: mm::MMVM_INVALIDATE_ENG0_REQ,
    eng1_req: mm::MMVM_INVALIDATE_ENG1_REQ,
    eng0_sem: mm::MMVM_INVALIDATE_ENG0_SEM,
    eng0_ack: mm::MMVM_INVALIDATE_ENG0_ACK,
    bank_select_reserved_cid2: mm::MMVM_L2_BANK_SELECT_RESERVED_CID2,
};

/// GFXHUB 3.0 registers, which live in GC 11.0.0.
pub const GFXHUB_REGS: HubRegs = HubRegs {
    kind: HubKind::Gfxhub,
    fb_location_base: gc::GCMC_VM_FB_LOCATION_BASE,
    fb_offset: gc::GCMC_VM_FB_OFFSET,
    agp_base: gc::GCMC_VM_AGP_BASE,
    agp_bot: gc::GCMC_VM_AGP_BOT,
    agp_top: gc::GCMC_VM_AGP_TOP,
    aperture_low: gc::GCMC_VM_SYSTEM_APERTURE_LOW_ADDR,
    aperture_high: gc::GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR,
    aperture_default_lsb: gc::GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB,
    aperture_default_msb: gc::GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB,
    l1_tlb_cntl: gc::GCMC_VM_MX_L1_TLB_CNTL,
    ctx0_base_lo: gc::GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,
    ctx0_base_hi: gc::GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,
    ctx0_start_lo: gc::GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32,
    ctx0_start_hi: gc::GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32,
    ctx0_end_lo: gc::GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32,
    ctx0_end_hi: gc::GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32,
    fault_default_lo: gc::GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32,
    fault_default_hi: gc::GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32,
    fault_cntl: gc::GCVM_L2_PROTECTION_FAULT_CNTL,
    fault_status: gc::GCVM_L2_PROTECTION_FAULT_STATUS,
    fault_cntl2: gc::GCVM_L2_PROTECTION_FAULT_CNTL2,
    l2_cntl: gc::GCVM_L2_CNTL,
    l2_cntl2: gc::GCVM_L2_CNTL2,
    l2_cntl3: gc::GCVM_L2_CNTL3,
    l2_cntl4: gc::GCVM_L2_CNTL4,
    l2_cntl5: gc::GCVM_L2_CNTL5,
    ctx0_cntl: gc::GCVM_CONTEXT0_CNTL,
    ctx1_cntl: gc::GCVM_CONTEXT1_CNTL,
    identity_low_lo: gc::GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_LO32,
    identity_low_hi: gc::GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_HI32,
    identity_high_lo: gc::GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_LO32,
    identity_high_hi: gc::GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_HI32,
    identity_offset_lo: gc::GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_LO32,
    identity_offset_hi: gc::GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_HI32,
    ctx1_base_lo: gc::GCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32,
    ctx1_start_lo: gc::GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32,
    ctx1_start_hi: gc::GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32,
    ctx1_end_lo: gc::GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32,
    ctx1_end_hi: gc::GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32,
    eng0_range_lo: gc::GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32,
    eng0_range_hi: gc::GCVM_INVALIDATE_ENG0_ADDR_RANGE_HI32,
    eng1_range_lo: gc::GCVM_INVALIDATE_ENG1_ADDR_RANGE_LO32,
    eng0_req: gc::GCVM_INVALIDATE_ENG0_REQ,
    eng1_req: gc::GCVM_INVALIDATE_ENG1_REQ,
    eng0_sem: gc::GCVM_INVALIDATE_ENG0_SEM,
    eng0_ack: gc::GCVM_INVALIDATE_ENG0_ACK,
    bank_select_reserved_cid2: gc::GCVM_L2_BANK_SELECT_RESERVED_CID2,
};

/// Register strides between per-context and per-engine copies, from the tables.
impl HubRegs {
    pub const fn ctx_distance(&self) -> u32 {
        self.ctx1_cntl.offset - self.ctx0_cntl.offset
    }

    pub const fn ctx_addr_distance(&self) -> u32 {
        self.ctx1_base_lo.offset - self.ctx0_base_lo.offset
    }

    pub const fn eng_distance(&self) -> u32 {
        self.eng1_req.offset - self.eng0_req.offset
    }

    pub const fn eng_addr_distance(&self) -> u32 {
        self.eng1_range_lo.offset - self.eng0_range_lo.offset
    }
}

/// Values the sequence programs, computed by gmc11.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HubConfig {
    /// Page directory address of the GART table with its PDE flags (amdgpu_gmc_pd_addr).
    pub gart_table_pd: u64,
    pub gart_start: u64,
    pub gart_end: u64,
    pub agp_start: u64,
    pub agp_end: u64,
    pub fb_start: u64,
    pub fb_end: u64,
    /// Physical address of the default page for unmapped system-aperture accesses.
    pub default_page: u64,
    /// Bus address of the dummy system page used for protection faults.
    pub dummy_page: u64,
    pub num_level: u32,
    pub block_size: u32,
    pub max_pfn: u64,
    pub noretry: bool,
}

/// The default values upstream writes into L2 CNTL3 to CNTL5 before setting fields.
const L2_CNTL3_DEFAULT: u32 = 0x8010_0007;
const L2_CNTL4_DEFAULT: u32 = 0x0000_00c1;
const L2_CNTL5_DEFAULT: u32 = 0x0000_3fe0;

/// L2 bank select and big-K fragment size without translate_further, which GC 11 leaves off.
const L2_BANK_SELECT: u32 = 9;
const L2_BIGK_FRAGMENT_SIZE: u32 = 6;

/// System access mode 3: system addresses go through the system aperture or the GART.
const SYSTEM_ACCESS_MODE_APERTURE_OR_GART: u32 = 3;

/// navi10_enum.h MTYPE_UC: uncached.
pub const MTYPE_UC: u32 = 3;

/// Page table blocks are 512 entries, so PAGE_TABLE_BLOCK_SIZE counts from 9 bits.
const PAGE_TABLE_BLOCK_SIZE_BASE: u32 = 9;

/// VMIDs 1 to 15 are configured; VMID 0 is the system context.
const USER_CONTEXTS: u32 = 15;

/// Invalidation engines and the address range each covers (all of it).
const INVALIDATION_ENGINES: u32 = 18;
const INVALIDATE_RANGE_LO: u32 = 0xffff_ffff;
const INVALIDATE_RANGE_HI: u32 = 0x1f;

/// Contexts disabled at gart_disable.
const ALL_CONTEXTS: u32 = 16;

/// Identity aperture disabled by putting its low end above its high end.
const IDENTITY_LOW_LO_DISABLED: u32 = 0xFFFF_FFFF;
const IDENTITY_LOW_HI_DISABLED: u32 = 0x0000_000F;

/// Address shifts the registers use: 4 KiB pages, 16 MiB AGP units, 256 KiB aperture
/// units, and the high half of a 44-bit page number.
const PAGE_SHIFT: u32 = 12;
const HIGH_PAGE_SHIFT: u32 = 44;
const AGP_SHIFT: u32 = 24;
const APERTURE_SHIFT: u32 = 18;
const FB_LOCATION_SHIFT: u32 = 24;

/// GART flushes use invalidation engine 17 (gmc_v11_0_flush_gpu_tlb).
pub const GART_INVALIDATION_ENGINE: u32 = 17;

/// adev->usec_timeout: each semaphore or ACK wait gives up after this long.
pub const INVALIDATE_TIMEOUT_US: u32 = 100_000;
const POLL_INTERVAL_US: u32 = 1;

/// The private invalidation bit in L2_BANK_SELECT_RESERVED_CID2 (bit 25 upstream).
const RESERVED_CACHE_PRIVATE_INVALIDATION: u32 = 1 << 25;

fn lo32(value: u64) -> u32 {
    value as u32
}

fn hi32(value: u64) -> u32 {
    (value >> u32::BITS) as u32
}

fn set(value: u32, field: crate::regs::Field, field_value: u32) -> u32 {
    field.set(value, field_value)
}

/// Base address of VRAM in the GPU address space (get_fb_location).
pub fn fb_location<H: Hardware>(hw: &mut H, hub: &HubRegs) -> Result<u64> {
    let base = mm::mmmc_vm_fb_location_base::FB_BASE.get(hw.read(hub.fb_location_base)?) as u64;

    Ok(base << FB_LOCATION_SHIFT)
}

/// Offset of VRAM pages in the physical address space (get_mc_fb_offset).
pub fn mc_fb_offset<H: Hardware>(hw: &mut H, hub: &HubRegs) -> Result<u64> {
    Ok((hw.read(hub.fb_offset)? as u64) << FB_LOCATION_SHIFT)
}

fn init_gart_aperture_regs<H: Hardware>(hw: &mut H, hub: &HubRegs, config: &HubConfig) -> Result<()> {
    hw.write(hub.ctx0_base_lo, lo32(config.gart_table_pd))?;
    hw.write(hub.ctx0_base_hi, hi32(config.gart_table_pd))?;
    hw.write(hub.ctx0_start_lo, (config.gart_start >> PAGE_SHIFT) as u32)?;
    hw.write(hub.ctx0_start_hi, (config.gart_start >> HIGH_PAGE_SHIFT) as u32)?;
    hw.write(hub.ctx0_end_lo, (config.gart_end >> PAGE_SHIFT) as u32)?;
    hw.write(hub.ctx0_end_hi, (config.gart_end >> HIGH_PAGE_SHIFT) as u32)
}

fn init_system_aperture_regs<H: Hardware>(hw: &mut H, hub: &HubRegs, config: &HubConfig) -> Result<()> {
    hw.write(hub.agp_base, 0)?;
    hw.write(hub.agp_bot, (config.agp_start >> AGP_SHIFT) as u32)?;
    hw.write(hub.agp_top, (config.agp_end >> AGP_SHIFT) as u32)?;
    hw.write(hub.aperture_low, (config.fb_start.min(config.agp_start) >> APERTURE_SHIFT) as u32)?;
    hw.write(hub.aperture_high, (config.fb_end.max(config.agp_end) >> APERTURE_SHIFT) as u32)?;
    hw.write(hub.aperture_default_lsb, (config.default_page >> PAGE_SHIFT) as u32)?;
    hw.write(hub.aperture_default_msb, (config.default_page >> HIGH_PAGE_SHIFT) as u32)?;
    hw.write(hub.fault_default_lo, (config.dummy_page >> PAGE_SHIFT) as u32)?;
    hw.write(hub.fault_default_hi, (config.dummy_page >> HIGH_PAGE_SHIFT) as u32)?;

    let mut value = hw.read(hub.fault_cntl2)?;
    value = set(value, mm::mmvm_l2_protection_fault_cntl2::ACTIVE_PAGE_MIGRATION_PTE_READ_RETRY, 1);

    // Only the GFXHUB raises interrupts for retry faults (gfxhub_v3_0).
    if hub.kind == HubKind::Gfxhub {
        value = set(value, gc::gcvm_l2_protection_fault_cntl2::ENABLE_RETRY_FAULT_INTERRUPT, 1);
    }

    hw.write(hub.fault_cntl2, value)
}

fn init_tlb_regs<H: Hardware>(hw: &mut H, hub: &HubRegs) -> Result<()> {
    use mm::mmmc_vm_mx_l1_tlb_cntl as tlb;

    let mut value = hw.read(hub.l1_tlb_cntl)?;
    value = set(value, tlb::ENABLE_L1_TLB, 1);
    value = set(value, tlb::SYSTEM_ACCESS_MODE, SYSTEM_ACCESS_MODE_APERTURE_OR_GART);
    value = set(value, tlb::ENABLE_ADVANCED_DRIVER_MODEL, 1);
    value = set(value, tlb::SYSTEM_APERTURE_UNMAPPED_ACCESS, 0);
    value = set(value, tlb::ECO_BITS, 0);
    value = set(value, tlb::MTYPE, MTYPE_UC);

    hw.write(hub.l1_tlb_cntl, value)
}

fn init_cache_regs<H: Hardware>(hw: &mut H, hub: &HubRegs) -> Result<()> {
    use mm::{mmvm_l2_cntl as cntl, mmvm_l2_cntl2 as cntl2, mmvm_l2_cntl3 as cntl3};
    use mm::{mmvm_l2_cntl4 as cntl4, mmvm_l2_cntl5 as cntl5};

    let mut value = hw.read(hub.l2_cntl)?;
    value = set(value, cntl::ENABLE_L2_CACHE, 1);
    value = set(value, cntl::ENABLE_L2_FRAGMENT_PROCESSING, 0);
    value = set(value, cntl::ENABLE_DEFAULT_PAGE_OUT_TO_SYSTEM_MEMORY, 1);
    value = set(value, cntl::L2_PDE0_CACHE_TAG_GENERATION_MODE, 0);
    value = set(value, cntl::PDE_FAULT_CLASSIFICATION, 0);
    value = set(value, cntl::CONTEXT1_IDENTITY_ACCESS_MODE, 1);
    value = set(value, cntl::IDENTITY_MODE_FRAGMENT_SIZE, 0);
    hw.write(hub.l2_cntl, value)?;

    let mut value = hw.read(hub.l2_cntl2)?;
    value = set(value, cntl2::INVALIDATE_ALL_L1_TLBS, 1);
    value = set(value, cntl2::INVALIDATE_L2_CACHE, 1);
    hw.write(hub.l2_cntl2, value)?;

    let mut value = set(L2_CNTL3_DEFAULT, cntl3::BANK_SELECT, L2_BANK_SELECT);
    value = set(value, cntl3::L2_CACHE_BIGK_FRAGMENT_SIZE, L2_BIGK_FRAGMENT_SIZE);
    hw.write(hub.l2_cntl3, value)?;

    let mut value = set(L2_CNTL4_DEFAULT, cntl4::VMC_TAP_PDE_REQUEST_PHYSICAL, 0);
    value = set(value, cntl4::VMC_TAP_PTE_REQUEST_PHYSICAL, 0);
    hw.write(hub.l2_cntl4, value)?;

    hw.write(hub.l2_cntl5, set(L2_CNTL5_DEFAULT, cntl5::L2_CACHE_SMALLK_FRAGMENT_SIZE, 0))
}

// amdgpu_gmc_set_vm_fault_masks enables these interrupts for every VMID.
const VM_FAULT_IRQS: u32 = {
    use mm::mmvm_context1_cntl as ctx;
    ctx::RANGE_PROTECTION_FAULT_ENABLE_INTERRUPT.mask
        | ctx::DUMMY_PAGE_PROTECTION_FAULT_ENABLE_INTERRUPT.mask
        | ctx::PDE0_PROTECTION_FAULT_ENABLE_INTERRUPT.mask
        | ctx::VALID_PROTECTION_FAULT_ENABLE_INTERRUPT.mask
        | ctx::READ_PROTECTION_FAULT_ENABLE_INTERRUPT.mask
        | ctx::WRITE_PROTECTION_FAULT_ENABLE_INTERRUPT.mask
        | ctx::EXECUTE_PROTECTION_FAULT_ENABLE_INTERRUPT.mask
};

fn enable_system_domain<H: Hardware>(hw: &mut H, hub: &HubRegs) -> Result<()> {
    use mm::mmvm_context0_cntl as cntl;

    let mut value = hw.read(hub.ctx0_cntl)?;
    value = set(value, cntl::ENABLE_CONTEXT, 1);
    value = set(value, cntl::PAGE_TABLE_DEPTH, 0);
    value = set(value, cntl::RETRY_PERMISSION_OR_INVALID_PAGE_FAULT, 0);

    hw.write(hub.ctx0_cntl, value | VM_FAULT_IRQS)
}

fn disable_identity_aperture<H: Hardware>(hw: &mut H, hub: &HubRegs) -> Result<()> {
    hw.write(hub.identity_low_lo, IDENTITY_LOW_LO_DISABLED)?;
    hw.write(hub.identity_low_hi, IDENTITY_LOW_HI_DISABLED)?;
    hw.write(hub.identity_high_lo, 0)?;
    hw.write(hub.identity_high_hi, 0)?;
    hw.write(hub.identity_offset_lo, 0)?;
    hw.write(hub.identity_offset_hi, 0)
}

fn setup_vmid_config<H: Hardware>(hw: &mut H, hub: &HubRegs, config: &HubConfig) -> Result<()> {
    use mm::mmvm_context1_cntl as cntl;

    let last_page = config.max_pfn - 1;

    for context in 0..USER_CONTEXTS {
        let ctx = context * hub.ctx_distance();
        let addr = context * hub.ctx_addr_distance();

        let mut value = hw.read_at(hub.ctx1_cntl, ctx)?;
        value = set(value, cntl::ENABLE_CONTEXT, 1);
        value = set(value, cntl::PAGE_TABLE_DEPTH, config.num_level);
        value = set(value, cntl::RANGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1);
        value = set(value, cntl::DUMMY_PAGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1);
        value = set(value, cntl::PDE0_PROTECTION_FAULT_ENABLE_DEFAULT, 1);
        value = set(value, cntl::VALID_PROTECTION_FAULT_ENABLE_DEFAULT, 1);
        value = set(value, cntl::READ_PROTECTION_FAULT_ENABLE_DEFAULT, 1);
        value = set(value, cntl::WRITE_PROTECTION_FAULT_ENABLE_DEFAULT, 1);
        value = set(value, cntl::EXECUTE_PROTECTION_FAULT_ENABLE_DEFAULT, 1);
        value = set(value, cntl::PAGE_TABLE_BLOCK_SIZE, config.block_size - PAGE_TABLE_BLOCK_SIZE_BASE);
        // No-retry XNACK on faults suppresses VM fault storms.
        value = set(value, cntl::RETRY_PERMISSION_OR_INVALID_PAGE_FAULT, !config.noretry as u32);
        hw.write_at(hub.ctx1_cntl, ctx, value | VM_FAULT_IRQS)?;

        hw.write_at(hub.ctx1_start_lo, addr, 0)?;
        hw.write_at(hub.ctx1_start_hi, addr, 0)?;
        hw.write_at(hub.ctx1_end_lo, addr, lo32(last_page))?;
        hw.write_at(hub.ctx1_end_hi, addr, hi32(last_page))?;
    }

    Ok(())
}

fn program_invalidation<H: Hardware>(hw: &mut H, hub: &HubRegs) -> Result<()> {
    for engine in 0..INVALIDATION_ENGINES {
        let offset = engine * hub.eng_addr_distance();

        hw.write_at(hub.eng0_range_lo, offset, INVALIDATE_RANGE_LO)?;
        hw.write_at(hub.eng0_range_hi, offset, INVALIDATE_RANGE_HI)?;
    }

    Ok(())
}

/// GART enable for one hub, in the upstream order (mmhub_v3_0_gart_enable).
pub fn gart_enable<H: Hardware>(hw: &mut H, hub: &HubRegs, config: &HubConfig) -> Result<()> {
    init_gart_aperture_regs(hw, hub, config)?;
    init_system_aperture_regs(hw, hub, config)?;
    init_tlb_regs(hw, hub)?;
    init_cache_regs(hw, hub)?;
    enable_system_domain(hw, hub)?;
    disable_identity_aperture(hw, hub)?;
    setup_vmid_config(hw, hub, config)?;
    program_invalidation(hw, hub)
}

/// Disables every context, the L1 TLB and the L2 cache (mmhub_v3_0_gart_disable).
pub fn gart_disable<H: Hardware>(hw: &mut H, hub: &HubRegs) -> Result<()> {
    use mm::{mmmc_vm_mx_l1_tlb_cntl as tlb, mmvm_l2_cntl as cntl};

    for context in 0..ALL_CONTEXTS {
        hw.write_at(hub.ctx0_cntl, context * hub.ctx_distance(), 0)?;
    }

    let mut value = hw.read(hub.l1_tlb_cntl)?;
    value = set(value, tlb::ENABLE_L1_TLB, 0);
    value = set(value, tlb::ENABLE_ADVANCED_DRIVER_MODEL, 0);
    hw.write(hub.l1_tlb_cntl, value)?;

    let value = set(hw.read(hub.l2_cntl)?, cntl::ENABLE_L2_CACHE, 0);
    hw.write(hub.l2_cntl, value)?;

    hw.write(hub.l2_cntl3, 0)
}

/// Default fault behaviour: report and continue (value true) or crash on faults.
pub fn set_fault_enable_default<H: Hardware>(hw: &mut H, hub: &HubRegs, value: bool) -> Result<()> {
    use mm::mmvm_l2_protection_fault_cntl as fault;

    // The GFXHUB must not halt the CP on a UTCL1 error (gfxhub_v3_0).
    if hub.kind == HubKind::Gfxhub {
        let debug = set(hw.read(gc::CP_DEBUG)?, gc::cp_debug::CPG_UTCL1_ERROR_HALT_DISABLE, 1);
        hw.write(gc::CP_DEBUG, debug)?;
    }

    let enable = value as u32;
    let mut cntl = hw.read(hub.fault_cntl)?;

    for field in [
        fault::RANGE_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::PDE0_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::PDE1_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::PDE2_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::TRANSLATE_FURTHER_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::NACK_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::DUMMY_PAGE_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::VALID_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::READ_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::WRITE_PROTECTION_FAULT_ENABLE_DEFAULT,
        fault::EXECUTE_PROTECTION_FAULT_ENABLE_DEFAULT,
    ] {
        cntl = set(cntl, field, enable);
    }

    // The MMHUB sets the crash bits only when faults stop; the GFXHUB always writes them.
    if hub.kind == HubKind::Gfxhub || !value {
        cntl = set(cntl, fault::CRASH_ON_NO_RETRY_FAULT, !value as u32);
        cntl = set(cntl, fault::CRASH_ON_RETRY_FAULT, !value as u32);
    }

    hw.write(hub.fault_cntl, cntl)
}

/// The legacy invalidation request for one VMID (get_invalidate_req).
pub fn invalidate_request(vmid: u32, flush_type: u32) -> u32 {
    use mm::mmvm_invalidate_eng0_req as req;

    let mut value = set(0, req::PER_VMID_INVALIDATE_REQ, 1 << vmid);
    value = set(value, req::FLUSH_TYPE, flush_type);
    value = set(value, req::INVALIDATE_L2_PTES, 1);
    value = set(value, req::INVALIDATE_L2_PDE0, 1);
    value = set(value, req::INVALIDATE_L2_PDE1, 1);
    value = set(value, req::INVALIDATE_L2_PDE2, 1);
    value = set(value, req::INVALIDATE_L1_PTES, 1);

    set(value, req::CLEAR_PROTECTION_FAULT_STATUS_ADDR, 0)
}

fn poll<H: Hardware>(hw: &mut H, dword: u32, mask: u32) -> Result<()> {
    for _ in 0..INVALIDATE_TIMEOUT_US / POLL_INTERVAL_US {
        if hw.read_dword(dword)? & mask != 0 {
            return Ok(());
        }

        hw.delay_us(POLL_INTERVAL_US);
    }

    Err(Error::TimedOut)
}

/// Invalidates the MMHUB's private L2 cache (CID2) and reads back to complete it
/// (gmc_v11_0_flush_gpu_tlb / mmhub_v3_0).
pub fn invalidate_mmhub_private_l2<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    let private = hw.read(MMHUB_REGS.bank_select_reserved_cid2)? | RESERVED_CACHE_PRIVATE_INVALIDATION;
    hw.write(MMHUB_REGS.bank_select_reserved_cid2, private)?;
    hw.read(MMHUB_REGS.bank_select_reserved_cid2)?;
    Ok(())
}

/// Flushes the TLB of one VMID through engine 17 with register writes, the path upstream
/// uses before KIQ or MES run. The MMHUB brackets it with the engine semaphore.
pub fn flush_tlb<H: Hardware>(hw: &mut H, hub: &HubRegs, vmid: u32, flush_type: u32) -> Result<()> {
    let engine = GART_INVALIDATION_ENGINE * hub.eng_distance();
    let sem = hw.reg_offset(hub.eng0_sem, engine)?;
    let req = hw.reg_offset(hub.eng0_req, engine)?;
    let ack = hw.reg_offset(hub.eng0_ack, engine)?;
    let use_semaphore = hub.kind == HubKind::Mmhub;

    if use_semaphore {
        poll(hw, sem, 1)?;
    }

    hw.write_dword(req, invalidate_request(vmid, flush_type))?;
    let acked = poll(hw, ack, 1 << vmid);

    if use_semaphore {
        hw.write_dword(sem, 0)?;
    }

    // The MMHUB also needs a private L2 invalidation, read back to complete it.
    if hub.kind == HubKind::Mmhub {
        invalidate_mmhub_private_l2(hw)?;
    }

    acked
}
