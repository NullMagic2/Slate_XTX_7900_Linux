//! Module: tests::core::soc21
//! Purpose: unit suite for the SoC21 COMMON block: ASPM, NBIO init, HDP remap,
//! doorbell apertures, clock and power gating, and resume after an aborted S3.
//! Created: 2026-12-09
//! Architecture: runs ip::soc21 alone and through the IP lifecycle against a register
//! double that uses the reference card's IP map; selected with test.sh core:unit soc21.

#[path = "support/discovery_image.rs"]
mod discovery_image;

use std::collections::HashMap;

use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::device::ip::{IpBlock, IpLifecycle, LifecycleHooks};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::soc21::{
    cg, should_use_aspm, AspmFacts, CommonContext, Soc21Common, GC_11_0_0_CG_FLAGS, GC_11_0_0_PG_FLAGS,
    KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL, MMIO_REG_HOLE_OFFSET,
};
use slate_xtx::ip::Hardware;
use slate_xtx::regs::hdp_6_0_0 as hdp;
use slate_xtx::regs::lsdma_6_0_0 as lsdma;
use slate_xtx::regs::mp0_13_0_0::MP0_SMN_C2PMSG_81;
use slate_xtx::regs::nbio_4_3_0 as nbio;
use slate_xtx::regs::{resolve, Reg};

const DOORBELL_BUS: u64 = 0x0000_0012_fc00_0000;

/// The ATI revision strap (a 4-bit field) the double reports, and a quirky Intel model.
const STRAP_REVISION: u32 = 0x3;
const ALDER_LAKE: u32 = 0x97;

struct FakeHw {
    map: IpMap,
    registers: HashMap<u32, u32>,
    writes: Vec<(u32, u32)>,
    aspm: AspmFacts,
    in_s3: bool,
    /// Values the PSP sign-of-life register returns, one per read.
    sol: Vec<u32>,
    resets: u32,
    slept_ms: u32,
}

impl FakeHw {
    fn new() -> FakeHw {
        let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), 3, &[]);
        let mut map = IpMap::new();
        parse(&image, &mut map).unwrap();

        let aspm = AspmFacts { link_enabled: true, ltr_path: true, cpu_intel: false, cpu_model: 0 };
        let mut hw = FakeHw {
            map,
            registers: HashMap::new(),
            writes: Vec::new(),
            aspm,
            in_s3: false,
            sol: Vec::new(),
            resets: 0,
            slept_ms: 0,
        };
        let revision = nbio::rcc_strap0_rcc_dev0_epf0_strap0::STRAP_ATI_REV_ID_DEV0_F0.set(0, STRAP_REVISION);
        hw.set(nbio::RCC_STRAP0_RCC_DEV0_EPF0_STRAP0, revision);
        hw.set(nbio::RCC_DEV0_EPF2_STRAP2, nbio::rcc_dev0_epf2_strap2::STRAP_NO_SOFT_RESET_DEV0_F2.mask);
        hw.set(nbio::PCIE_LC_CNTL, nbio::pcie_lc_cntl::LC_L1_INACTIVITY.mask);
        hw.set(hdp::HDP_MEM_POWER_CTRL, hdp::hdp_mem_power_ctrl::ATOMIC_MEM_POWER_LS_EN.mask);
        hw
    }

    fn at(&self, reg: Reg) -> u32 {
        resolve(&self.map, reg, 0).unwrap()
    }

    fn set(&mut self, reg: Reg, value: u32) {
        let dword = self.at(reg);
        self.registers.insert(dword, value);
    }

    fn get(&self, reg: Reg) -> u32 {
        *self.registers.get(&self.at(reg)).unwrap_or(&0)
    }

    fn writes_to(&self, reg: Reg) -> Vec<u32> {
        let dword = self.at(reg);
        self.writes.iter().filter(|(at, _)| *at == dword).map(|(_, value)| *value).collect()
    }
}

impl Hardware for FakeHw {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        if dword == resolve(&self.map, MP0_SMN_C2PMSG_81, 0).unwrap() && !self.sol.is_empty() {
            return Ok(self.sol.remove(0));
        }

        Ok(*self.registers.get(&dword).unwrap_or(&0))
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        self.registers.insert(dword, value);
        self.writes.push((dword, value));
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn vram_fill64(&mut self, _offset: u64, _value: u64, _count: u64) -> Result<()> {
        Ok(())
    }
}

impl LifecycleHooks for FakeHw {}

impl CommonContext for FakeHw {
    fn doorbell_base(&mut self) -> Result<u64> {
        Ok(DOORBELL_BUS)
    }

    fn aspm_facts(&mut self) -> Result<AspmFacts> {
        Ok(self.aspm)
    }

    fn resuming_from_s3(&self) -> bool {
        self.in_s3
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        self.slept_ms += milliseconds;
    }

    fn reset_asic(&mut self) -> Result<()> {
        self.resets += 1;
        Ok(())
    }
}

/// Runs early, sw, hw and late init for COMMON alone through the lifecycle.
fn bring_up(hw: &mut FakeHw, common: &mut Soc21Common) {
    let mut lifecycle = IpLifecycle::new();
    lifecycle.add(common).unwrap();
    lifecycle.early_init(hw).unwrap();
    lifecycle.init(hw).unwrap();
    lifecycle.late_init(hw).unwrap();
}

#[test]
fn early_init_takes_gc_11_0_0_flags_and_revision() {
    let mut hw = FakeHw::new();
    let mut common = Soc21Common::EMPTY;
    IpBlock::<FakeHw>::early_init(&mut common, &mut hw).unwrap();

    assert_eq!(common.cg_flags, GC_11_0_0_CG_FLAGS);
    assert_eq!(common.pg_flags, GC_11_0_0_PG_FLAGS);
    assert_eq!(common.rev_id, STRAP_REVISION);
    assert_eq!(common.external_rev_id, STRAP_REVISION + 1);
    assert_eq!(common.cg_flags & (cg::BIF_MGCG | cg::BIF_LS), 0, "GC 11.0.0 leaves NBIO gating off");
}

#[test]
fn hw_init_programs_aspm_nbio_hdp_remap_and_the_doorbell_aperture() {
    let mut hw = FakeHw::new();
    IpBlock::<FakeHw>::hw_init(&mut Soc21Common::default(), &mut hw).unwrap();

    // ASPM: final L1 inactivity 9 with PMI-to-L1 allowed, LTR on, timers set.
    let lc = hw.get(nbio::PCIE_LC_CNTL);
    assert_eq!(nbio::pcie_lc_cntl::LC_L1_INACTIVITY.get(lc), 9);
    assert_eq!(lc & nbio::pcie_lc_cntl::LC_PMI_TO_L1_DIS.mask, 0);
    assert_eq!(hw.get(nbio::BIF_CFG_DEV0_EPF0_PCIE_LTR_CAP), 0x1001_1001);
    assert_ne!(hw.get(nbio::BIF_CFG_DEV0_EPF0_DEVICE_CNTL2) & nbio::bif_cfg_dev0_epf0_device_cntl2::LTR_EN.mask, 0);
    let strap3 = hw.get(nbio::RCC_STRAP0_RCC_BIF_STRAP3);
    assert_eq!(nbio::rcc_strap0_rcc_bif_strap3::STRAP_VLINK_ASPM_IDLE_TIMER.get(strap3), 0x5DE0);
    assert_eq!(nbio::rcc_strap0_rcc_bif_strap3::STRAP_VLINK_PM_L1_ENTRY_TIMER.get(strap3), 0x10);
    assert_eq!(hw.get(nbio::PCIE_LC_CNTL3), 0, "the L23 hold is released at the end");

    // NBIO init, HDP remap and the doorbell aperture.
    assert_eq!(hw.get(nbio::RCC_DEV0_EPF2_STRAP2), 0);
    assert_eq!(
        hw.get(nbio::BIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL),
        MMIO_REG_HOLE_OFFSET + KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL
    );
    assert_eq!(hw.get(nbio::RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN), 1);
}

#[test]
fn aspm_is_left_alone_on_quirky_intel_cpus_and_disabled_links() {
    let quirk = AspmFacts { link_enabled: true, ltr_path: false, cpu_intel: true, cpu_model: ALDER_LAKE };
    assert!(!should_use_aspm(&quirk));
    assert!(!should_use_aspm(&AspmFacts { link_enabled: false, ..quirk }));
    assert!(should_use_aspm(&AspmFacts { cpu_intel: false, ..quirk }));

    let mut hw = FakeHw::new();
    hw.aspm = quirk;
    IpBlock::<FakeHw>::hw_init(&mut Soc21Common::default(), &mut hw).unwrap();

    assert!(hw.writes_to(nbio::PCIE_LC_CNTL).is_empty());
    assert!(hw.writes_to(nbio::BIF_CFG_DEV0_EPF0_PCIE_LTR_CAP).is_empty());
    assert_eq!(hw.get(nbio::RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN), 1);
}

#[test]
fn late_init_opens_the_self_ring_aperture_and_gates_hdp_and_lsdma() {
    let mut hw = FakeHw::new();
    let mut common = Soc21Common::EMPTY;
    bring_up(&mut hw, &mut common);

    use nbio::bif_bx_pf0_doorbell_selfring_gpa_aper_cntl as aper;
    let control = hw.get(nbio::BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_CNTL);
    assert_eq!(aper::DOORBELL_SELFRING_GPA_APER_EN.get(control), 1);
    assert_eq!(aper::DOORBELL_SELFRING_GPA_APER_MODE.get(control), 1);
    assert_eq!(hw.get(nbio::BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_BASE_LOW), 0xfc00_0000);
    assert_eq!(hw.get(nbio::BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_BASE_HIGH), 0x12);

    // HDP: the old LS mode is replaced by SD, with the RC clock override released.
    use hdp::hdp_mem_power_ctrl as power;
    let memory = hw.get(hdp::HDP_MEM_POWER_CTRL);
    assert_eq!(memory & power::ATOMIC_MEM_POWER_LS_EN.mask, 0);
    for field in [power::ATOMIC_MEM_POWER_SD_EN, power::RC_MEM_POWER_SD_EN, power::ATOMIC_MEM_POWER_CTRL_EN] {
        assert_eq!(field.get(memory), 1);
    }
    let overrides = hw.writes_to(hdp::HDP_CLK_CNTL);
    assert_eq!(overrides.first().map(|v| hdp::hdp_clk_cntl::RC_MEM_CLK_SOFT_OVERRIDE.get(*v)), Some(1));
    assert_eq!(hdp::hdp_clk_cntl::RC_MEM_CLK_SOFT_OVERRIDE.get(hw.get(hdp::HDP_CLK_CNTL)), 0);

    assert_eq!(hw.get(lsdma::LSDMA_MEM_POWER_CTRL), lsdma::lsdma_mem_power_ctrl::MEM_POWER_CTRL_EN.mask);
    assert!(hw.writes_to(nbio::CPM_CONTROL).is_empty(), "NBIO MGCG is unsupported, so gating leaves it");
    assert_eq!(IpBlock::<FakeHw>::get_clockgating_state(&mut common, &mut hw), cg::HDP_SD);
}

#[test]
fn fini_ungates_then_closes_both_doorbell_apertures() {
    let mut hw = FakeHw::new();
    let mut common = Soc21Common::EMPTY;
    let mut lifecycle = IpLifecycle::new();
    lifecycle.add(&mut common).unwrap();
    lifecycle.early_init(&mut hw).unwrap();
    lifecycle.init(&mut hw).unwrap();
    lifecycle.late_init(&mut hw).unwrap();
    hw.set(nbio::CPM_CONTROL, nbio::cpm_control::LCLK_DYN_GATE_ENABLE.mask);

    lifecycle.fini(&mut hw);

    assert_eq!(hw.get(hdp::HDP_MEM_POWER_CTRL), 0);
    assert_eq!(hw.get(lsdma::LSDMA_MEM_POWER_CTRL), 0);
    assert_eq!(hw.get(nbio::CPM_CONTROL), 0, "ungating clears NBIO gates even when unsupported");
    assert_eq!(hw.get(nbio::RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN), 0);
    assert_eq!(hw.get(nbio::BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_CNTL), 0);
}

#[test]
fn resume_resets_only_after_an_aborted_s3_suspend() {
    let mut hw = FakeHw::new();
    let mut common = Soc21Common::EMPTY;

    IpBlock::<FakeHw>::resume(&mut common, &mut hw).unwrap();
    assert_eq!((hw.resets, hw.slept_ms), (0, 0), "no S3, no sampling");

    hw.in_s3 = true;
    hw.sol = vec![5, 5];
    IpBlock::<FakeHw>::resume(&mut common, &mut hw).unwrap();
    assert_eq!((hw.resets, hw.slept_ms), (0, 100), "a still sign of life means a clean S3");

    hw.sol = vec![5, 6];
    IpBlock::<FakeHw>::resume(&mut common, &mut hw).unwrap();
    assert_eq!(hw.resets, 1, "a moving sign of life means the PSP kept running");
    assert_eq!(hw.get(nbio::RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN), 1);
}

#[test]
fn early_init_refuses_other_gc_versions() {
    // The same card reporting GC 11.0.2 (Navi 33), whose flags this port does not carry.
    let mut rows = discovery_image::fixture("navi31_sapphire_pulse");
    for row in rows.iter_mut().filter(|row| row.hw_id == slate_xtx::device::discovery::GC_HWID) {
        row.revision = 2;
    }
    let mut hw = FakeHw::new();
    hw.map = IpMap::new();
    parse(&discovery_image::build(&rows, 3, &[]), &mut hw.map).unwrap();

    let result = IpBlock::<FakeHw>::early_init(&mut Soc21Common::default(), &mut hw);
    assert_eq!(result, Err(Error::InvalidArgument));
}
