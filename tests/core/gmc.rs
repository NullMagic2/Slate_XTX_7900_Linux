//! Module: tests::core::gmc
//! Purpose: unit suite for GMC 11 layout, the VM hub sequence, TLB flushes and the
//! probe-time VRAM layout.
//! Created: 2026-12-09
//! Architecture: runs ip::gmc11 and ip::vmhub against a register double that uses the
//! reference card's IP base addresses; selected with test.sh core:unit gmc.

#[path = "support/discovery_image.rs"]
mod discovery_image;

use std::collections::HashMap;

use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::device::ip::{IpBlock, LifecycleHooks};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::gmc11::{gart_pte_flags, Gmc11, GmcContext, McLayout, DEFAULT_GART_SIZE, PTE_VALID};
use slate_xtx::ip::vmhub::{self, GART_INVALIDATION_ENGINE, GFXHUB_REGS, MMHUB_REGS};
use slate_xtx::ip::Hardware;
use slate_xtx::memory::layout::{KernelVram, DISCOVERY_TMR_OFFSET, VBIOS_VGA_ALLOCATION};
use slate_xtx::regs::gc_11_0_0 as gc;
use slate_xtx::regs::mmhub_3_0_0 as mm;
use slate_xtx::regs::nbio_4_3_0::RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE;
use slate_xtx::regs::resolve;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// The reference card: 24,560 MiB of VRAM, as mem_info_vram_total reports.
const REFERENCE_MEMSIZE_MIB: u32 = 24_560;
const REFERENCE_VRAM_BYTES: u64 = 25_753_026_560;

/// FB_LOCATION_BASE and FB_OFFSET values firmware typically leaves (16 MiB units).
const FB_BASE_UNITS: u32 = 0x8000;
const FB_OFFSET_UNITS: u32 = 0;
const FB_UNIT_SHIFT: u32 = 24;

const DUMMY_PAGE_BUS: u64 = 0x1_2345_6000;

struct FakeHw {
    map: IpMap,
    registers: HashMap<u32, u32>,
    writes: Vec<(u32, u32)>,
    fills: Vec<(u64, u64, u64)>,
    aperture: u64,
    ack_ready: bool,
}

impl FakeHw {
    fn new(aperture: u64) -> FakeHw {
        let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), 3, &[]);
        let mut map = IpMap::new();
        parse(&image, &mut map).unwrap();

        let mut hw =
            FakeHw { map, registers: HashMap::new(), writes: Vec::new(), fills: Vec::new(), aperture, ack_ready: true };
        hw.set(RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE, REFERENCE_MEMSIZE_MIB);
        hw.set(mm::MMMC_VM_FB_LOCATION_BASE, FB_BASE_UNITS);
        hw.set(mm::MMMC_VM_FB_OFFSET, FB_OFFSET_UNITS);
        hw
    }

    fn at(&self, reg: slate_xtx::regs::Reg) -> u32 {
        resolve(&self.map, reg, 0).unwrap()
    }

    fn set(&mut self, reg: slate_xtx::regs::Reg, value: u32) {
        let dword = self.at(reg);
        self.registers.insert(dword, value);
    }

    fn written(&self, reg: slate_xtx::regs::Reg) -> Option<u32> {
        let dword = self.at(reg);
        self.writes.iter().rev().find(|(at, _)| *at == dword).map(|(_, value)| *value)
    }
}

impl Hardware for FakeHw {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        let engine = |reg| resolve(&self.map, reg, 0).unwrap() + GART_INVALIDATION_ENGINE * MMHUB_REGS.eng_distance();
        if self.ack_ready
            && (dword == engine(mm::MMVM_INVALIDATE_ENG0_SEM) || dword == engine(mm::MMVM_INVALIDATE_ENG0_ACK))
        {
            return Ok(1);
        }

        Ok(*self.registers.get(&dword).unwrap_or(&0))
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        self.registers.insert(dword, value);
        self.writes.push((dword, value));
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.fills.push((offset, value, count));
        Ok(())
    }
}

impl LifecycleHooks for FakeHw {}

impl GmcContext for FakeHw {
    fn aperture_size(&self) -> u64 {
        self.aperture
    }

    fn firmware_top(&self) -> Option<u64> {
        None
    }

    fn dummy_page(&mut self) -> Result<u64> {
        Ok(DUMMY_PAGE_BUS)
    }
}

#[test]
fn layout_matches_the_reference_card() {
    let base = (FB_BASE_UNITS as u64) << FB_UNIT_SHIFT;
    let layout = McLayout::new(REFERENCE_MEMSIZE_MIB, 32 * GIB, base, 0);

    assert_eq!(layout.real_vram_size, REFERENCE_VRAM_BYTES, "matches mem_info_vram_total");
    assert_eq!(layout.visible_vram_size, REFERENCE_VRAM_BYTES);
    assert_eq!(layout.vram_start, base);
    assert_eq!(layout.gart_size, DEFAULT_GART_SIZE);
    assert_eq!(layout.gart_start % (4 * GIB), 0, "GART is 4 GiB aligned");
    assert!(layout.gart_end < 0x0000_8000_0000_0000, "GART sits below the address hole");
    assert!(layout.agp_start > layout.agp_end, "AGP is off by default");

    let small = McLayout::new(REFERENCE_MEMSIZE_MIB, 256 * MIB, base, 0);
    assert_eq!(small.visible_vram_size, 256 * MIB);
}

#[test]
fn kernel_ranges_come_from_the_top_of_visible_vram() {
    let mut full = KernelVram::new(REFERENCE_VRAM_BYTES, REFERENCE_VRAM_BYTES, None).unwrap();
    let first = full.reserve(MIB, 4096).unwrap();
    assert_eq!(first, REFERENCE_VRAM_BYTES - DISCOVERY_TMR_OFFSET - MIB);

    let mut small = KernelVram::new(REFERENCE_VRAM_BYTES, 256 * MIB, None).unwrap();
    let range = small.reserve(MIB, 4096).unwrap();
    assert!(range + MIB <= 256 * MIB, "kernel ranges stay CPU-visible with ReBAR off");
    assert!(range >= VBIOS_VGA_ALLOCATION);

    assert_eq!(small.reserve(1 << 40, 4096), Err(Error::OutOfMemory));
}

#[test]
fn hw_init_programs_the_mmhub_and_fills_the_gart() {
    let mut hw = FakeHw::new(32 * GIB);
    let mut gmc = Gmc11::default();

    IpBlock::<FakeHw>::sw_init(&mut gmc, &mut hw).unwrap();
    IpBlock::<FakeHw>::hw_init(&mut gmc, &mut hw).unwrap();

    let config = gmc.hub_config();
    assert_eq!(config.gart_table_pd & PTE_VALID, PTE_VALID);
    assert_eq!(hw.written(mm::MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32), Some(config.gart_table_pd as u32));
    assert_eq!(hw.written(mm::MMVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32), Some((config.gart_start >> 12) as u32));
    assert_eq!(hw.fills, vec![(gmc.gart_table, DUMMY_PAGE_BUS, DEFAULT_GART_SIZE / 4096)]);

    let l2 = hw.written(mm::MMVM_L2_CNTL).unwrap();
    assert_eq!(mm::mmvm_l2_cntl::ENABLE_L2_CACHE.get(l2), 1);
    let context0 = hw.written(mm::MMVM_CONTEXT0_CNTL).unwrap();
    assert_eq!(mm::mmvm_context0_cntl::ENABLE_CONTEXT.get(context0), 1);

    // Contexts 1 to 15 cover the whole 256 TiB VM with three levels.
    let last_context = 14 * MMHUB_REGS.ctx_distance();
    let context15 = hw.registers[&(hw.at(mm::MMVM_CONTEXT1_CNTL) + last_context)];
    assert_eq!(mm::mmvm_context1_cntl::PAGE_TABLE_DEPTH.get(context15), 3);

    // The TLB flush takes and releases the engine 17 semaphore.
    let sem = hw.at(mm::MMVM_INVALIDATE_ENG0_SEM) + GART_INVALIDATION_ENGINE * MMHUB_REGS.eng_distance();
    assert_eq!(hw.writes.iter().rev().find(|(at, _)| *at == sem), Some(&(sem, 0)));
    assert_ne!(gart_pte_flags(), 0);
}

#[test]
fn tlb_flush_times_out_without_an_ack_and_still_releases_the_semaphore() {
    let mut hw = FakeHw::new(32 * GIB);
    hw.ack_ready = false;
    let sem = hw.at(mm::MMVM_INVALIDATE_ENG0_SEM) + GART_INVALIDATION_ENGINE * MMHUB_REGS.eng_distance();
    hw.registers.insert(sem, 1);

    assert_eq!(vmhub::flush_tlb(&mut hw, &MMHUB_REGS, 0, 0), Err(Error::TimedOut));
    assert_eq!(hw.writes.iter().rev().find(|(at, _)| *at == sem), Some(&(sem, 0)));
}

#[test]
fn cold_and_resumed_hubs_report_vm_faults_for_every_context() {
    let mut hw = FakeHw::new(32 * GIB);
    let mut gmc = Gmc11::default();
    IpBlock::<FakeHw>::sw_init(&mut gmc, &mut hw).unwrap();
    for hub in [&MMHUB_REGS, &GFXHUB_REGS] {
        let ctx0 = hw.at(hub.ctx0_cntl);
        // Seven interrupt bits at positions 9, 11, ..., 21 in both hubs.
        let fault_mask = 0x002a_aa00;
        for _ in 0..2 {
            vmhub::gart_enable(&mut hw, hub, &gmc.hub_config()).unwrap();
            for vmid in 0..16 {
                let addr = ctx0 + vmid * hub.ctx_distance();
                assert_eq!(hw.registers[&addr] & fault_mask, fault_mask);
            }
            vmhub::gart_disable(&mut hw, hub).unwrap();
        }
    }
}

#[test]
fn gart_disable_turns_every_context_off() {
    let mut hw = FakeHw::new(32 * GIB);
    vmhub::gart_disable(&mut hw, &MMHUB_REGS).unwrap();

    let context0 = hw.at(mm::MMVM_CONTEXT0_CNTL);
    for context in 0..16 {
        let at = context0 + context * MMHUB_REGS.ctx_distance();
        assert!(hw.writes.contains(&(at, 0)), "context {context} disabled");
    }
}

#[test]
fn gfxhub_fields_match_the_mmhub_layouts_the_sequence_uses() {
    assert_eq!(gc::gcvm_l2_cntl::ENABLE_L2_CACHE, mm::mmvm_l2_cntl::ENABLE_L2_CACHE);
    assert_eq!(gc::gcvm_l2_cntl::CONTEXT1_IDENTITY_ACCESS_MODE, mm::mmvm_l2_cntl::CONTEXT1_IDENTITY_ACCESS_MODE);
    assert_eq!(gc::gcvm_l2_cntl3::BANK_SELECT, mm::mmvm_l2_cntl3::BANK_SELECT);
    assert_eq!(gc::gcvm_l2_cntl3::L2_CACHE_BIGK_FRAGMENT_SIZE, mm::mmvm_l2_cntl3::L2_CACHE_BIGK_FRAGMENT_SIZE);
    assert_eq!(gc::gcvm_l2_cntl4::VMC_TAP_PTE_REQUEST_PHYSICAL, mm::mmvm_l2_cntl4::VMC_TAP_PTE_REQUEST_PHYSICAL);
    assert_eq!(gc::gcvm_l2_cntl5::L2_CACHE_SMALLK_FRAGMENT_SIZE, mm::mmvm_l2_cntl5::L2_CACHE_SMALLK_FRAGMENT_SIZE);
    assert_eq!(gc::gcmc_vm_mx_l1_tlb_cntl::MTYPE, mm::mmmc_vm_mx_l1_tlb_cntl::MTYPE);
    assert_eq!(gc::gcmc_vm_mx_l1_tlb_cntl::SYSTEM_ACCESS_MODE, mm::mmmc_vm_mx_l1_tlb_cntl::SYSTEM_ACCESS_MODE);
    assert_eq!(gc::gcvm_context0_cntl::PAGE_TABLE_DEPTH, mm::mmvm_context0_cntl::PAGE_TABLE_DEPTH);
    assert_eq!(gc::gcvm_context1_cntl::PAGE_TABLE_BLOCK_SIZE, mm::mmvm_context1_cntl::PAGE_TABLE_BLOCK_SIZE);
    assert_eq!(
        gc::gcvm_context1_cntl::RETRY_PERMISSION_OR_INVALID_PAGE_FAULT,
        mm::mmvm_context1_cntl::RETRY_PERMISSION_OR_INVALID_PAGE_FAULT
    );
    assert_eq!(
        gc::gcvm_l2_protection_fault_cntl::CRASH_ON_RETRY_FAULT,
        mm::mmvm_l2_protection_fault_cntl::CRASH_ON_RETRY_FAULT
    );
    assert_eq!(gc::gcvm_invalidate_eng0_req::INVALIDATE_L1_PTES, mm::mmvm_invalidate_eng0_req::INVALIDATE_L1_PTES);
    assert_eq!(gc::gcmc_vm_fb_location_base::FB_BASE, mm::mmmc_vm_fb_location_base::FB_BASE);
    assert_eq!(GFXHUB_REGS.ctx_distance(), MMHUB_REGS.ctx_distance());
}
