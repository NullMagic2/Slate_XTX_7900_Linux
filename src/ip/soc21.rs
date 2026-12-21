//! Module: slate_xtx::ip::soc21
//! Purpose: the SoC21 COMMON block with the NBIO 4.3, HDP 6.0 and LSDMA 6.0 helpers it
//! drives: ASPM, NBIO init, HDP remap and flush, doorbell apertures and gating.
//! Created: 2026-12-09
//! Ported from: soc21.c (common ip funcs), nbio_v4_3.c, hdp_v6_0.c, lsdma_v6_0.c
//! update_memory_power_gating, amdgpu_nbio.c and amdgpu_device_should_use_aspm, 7.4-rc6.
//! Architecture: registered first in the IP lifecycle. Device-wide facts it needs (the
//! doorbell BAR address, ASPM facts, S3 state) come through CommonContext.

use super::Hardware;
use crate::device::discovery::{IpMap, LSDMA_HWID, NBIF_HWID, PCIE_HWID};
use crate::device::ip::{BlockType, GatingState, IpBlock, LifecycleHooks};
use crate::error::{Error, Result};
use crate::regs::hdp_6_0_0 as hdp;
use crate::regs::lsdma_6_0_0 as lsdma;
use crate::regs::mp0_13_0_0::MP0_SMN_C2PMSG_81;
use crate::regs::nbio_4_3_0 as nbio;
use crate::regs::{Field, Reg};

/// The 4 KiB MMIO hole at the top of the first 512 KiB of the register BAR, where
/// NBIO 4.3 remaps the HDP flush registers (MMIO_REG_HOLE_OFFSET in nbio_v4_3.c).
pub const MMIO_REG_HOLE_OFFSET: u32 = 0x80000 - 4096;

/// Byte offsets of the flush registers inside the hole (KFD_MMIO_REMAP_* in kfd_ioctl.h).
pub const KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL: u32 = 0;
pub const KFD_MMIO_REMAP_HDP_REG_FLUSH_CNTL: u32 = 4;

const DWORD_BYTES: u32 = 4;

/// Clock gating support bits (AMD_CG_SUPPORT_* in amd_shared.h).
pub mod cg {
    pub const GFX_MGCG: u64 = 1 << 0;
    pub const GFX_CGCG: u64 = 1 << 2;
    pub const GFX_CGLS: u64 = 1 << 3;
    pub const MC_LS: u64 = 1 << 8;
    pub const MC_MGCG: u64 = 1 << 9;
    pub const BIF_LS: u64 = 1 << 12;
    pub const HDP_LS: u64 = 1 << 15;
    pub const BIF_MGCG: u64 = 1 << 19;
    pub const VCN_MGCG: u64 = 1 << 24;
    pub const HDP_DS: u64 = 1 << 25;
    pub const HDP_SD: u64 = 1 << 26;
    pub const IH_CG: u64 = 1 << 27;
    pub const ATHUB_LS: u64 = 1 << 28;
    pub const ATHUB_MGCG: u64 = 1 << 29;
    pub const JPEG_MGCG: u64 = 1 << 30;
    pub const GFX_FGCG: u64 = 1 << 31;
    pub const REPEATER_FGCG: u64 = 1 << 32;
    pub const GFX_PERF_CLK: u64 = 1 << 33;
}

/// Power gating support bits (AMD_PG_SUPPORT_* in amd_shared.h).
pub mod pg {
    pub const MMHUB: u32 = 1 << 13;
    pub const VCN: u32 = 1 << 14;
    pub const VCN_DPG: u32 = 1 << 15;
    pub const ATHUB: u32 = 1 << 16;
    pub const JPEG: u32 = 1 << 17;
}

/// soc21_common_early_init for GC 11.0.0; 3D CGCG and CGLS stay off, as upstream has them.
pub const GC_11_0_0_CG_FLAGS: u64 = cg::GFX_CGCG
    | cg::GFX_CGLS
    | cg::GFX_MGCG
    | cg::REPEATER_FGCG
    | cg::GFX_FGCG
    | cg::GFX_PERF_CLK
    | cg::VCN_MGCG
    | cg::JPEG_MGCG
    | cg::ATHUB_MGCG
    | cg::ATHUB_LS
    | cg::MC_MGCG
    | cg::MC_LS
    | cg::IH_CG
    | cg::HDP_SD;
pub const GC_11_0_0_PG_FLAGS: u32 = pg::VCN | pg::VCN_DPG | pg::JPEG | pg::ATHUB | pg::MMHUB;

/// GC 11.0.0 reports its external revision one above the strap revision.
const GC_11_0_0_EXTERNAL_REV_OFFSET: u32 = 1;

/// IP versions the helpers select on: GC 11.0.0, NBIO 4.3.0, PCIE 7.4.0 and 7.6.0, and
/// LSDMA 6.0.0 and 6.0.2.
const GC_11_0_0: (u8, u8, u8) = (11, 0, 0);
const NBIO_4_3_0: (u8, u8, u8) = (4, 3, 0);
const ASPM_PCIE_VERSIONS: [(u8, u8, u8); 2] = [(7, 4, 0), (7, 6, 0)];
const LSDMA_GATED_VERSIONS: [(u8, u8, u8); 2] = [(6, 0, 0), (6, 0, 2)];

/// Intel models where ASPM hangs AMD cards (amdgpu_device_aspm_support_quirk): Alder
/// Lake, Alder Lake L, Raptor Lake, Raptor Lake P and S, Tiger Lake and Tiger Lake L.
pub const ASPM_QUIRK_INTEL_MODELS: [u32; 7] = [0x97, 0x9A, 0xB7, 0xBA, 0xBF, 0x8D, 0x8C];

/// LTR and link timer values nbio_v4_3_program_aspm writes.
const LTR_CNTL_DEFAULT: u32 = 0x35EB;
const PCIE_LTR_CAP_VALUE: u32 = 0x1001_1001;
const VLINK_ASPM_IDLE_TIMER: u32 = 0x5DE0;
const VLINK_PM_L1_ENTRY_TIMER: u32 = 0x0010;
const VLINK_LDN_ENTRY_TIMER: u32 = 0x0010;
const LC_L0S_INACTIVITY: u32 = 0x0;
const LC_L1_INACTIVITY: u32 = 0x9;

/// The self-ring aperture as nbio_v4_3_enable_doorbell_selfring_aperture sets it.
const SELFRING_APER_MODE: u32 = 1;
const SELFRING_APER_SIZE: u32 = 0;

/// soc21_need_reset_on_resume samples the PSP sign-of-life register twice, 100 ms apart.
const SOL_SAMPLE_GAP_MS: u32 = 100;

const LOW_32_MASK: u64 = 0xffff_ffff;
const HIGH_32_SHIFT: u32 = 32;

/// What the kernel knows about the PCIe link and CPU for the ASPM decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AspmFacts {
    /// The kernel enabled ASPM on the host-facing link, which has an upstream bridge.
    pub link_enabled: bool,
    /// The path to the root supports Latency Tolerance Reporting (pdev->ltr_path).
    pub ltr_path: bool,
    pub cpu_intel: bool,
    pub cpu_model: u32,
}

/// amdgpu_device_should_use_aspm with amdgpu_aspm left at auto, for a discrete card.
pub fn should_use_aspm(facts: &AspmFacts) -> bool {
    if facts.cpu_intel && ASPM_QUIRK_INTEL_MODELS.contains(&facts.cpu_model) {
        return false;
    }

    facts.link_enabled
}

/// What the COMMON block needs from the device beyond register access.
pub trait CommonContext: Hardware + LifecycleHooks {
    /// Bus address of the doorbell BAR (adev->doorbell.base), read after any resize.
    fn doorbell_base(&mut self) -> Result<u64>;
    fn aspm_facts(&mut self) -> Result<AspmFacts>;
    /// True while resuming from S3 (adev->in_s3).
    fn resuming_from_s3(&self) -> bool;
    fn sleep_ms(&mut self, milliseconds: u32);
    /// amdgpu_cg_mask and amdgpu_pg_mask, applied to the flags after early_init.
    fn gating_masks(&self) -> (u64, u32) {
        (u64::MAX, u32::MAX)
    }
}

/// Writes the HDP memory flush register through the remapped hole (hdp_v6_0_flush_hdp).
/// amdgpu_hdp_generic_flush (hdp_v6_0): the write goes through the remapped hole, then
/// a read of RCC_CONFIG_MEMSIZE (nbio get_memsize) posts it before anything the GPU
/// is told to fetch.
pub fn flush_hdp<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    hw.write_dword((MMIO_REG_HOLE_OFFSET + KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL) / DWORD_BYTES, 0)?;
    hw.read(nbio::RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE).map(|_| ())
}

fn version_is(map: &IpMap, hw_id: u16, wanted: (u8, u8, u8)) -> bool {
    map.find(hw_id, 0).is_some_and(|entry| {
        let version = entry.version;
        (version.major, version.minor, version.revision) == wanted
    })
}

/// Read-modify-write that skips the write when nothing changed, as upstream's def/data idiom.
fn update<H: Hardware>(hw: &mut H, reg: Reg, change: impl FnOnce(u32) -> u32) -> Result<()> {
    let old = hw.read(reg)?;
    let new = change(old);

    if new != old {
        hw.write(reg, new)?;
    }

    Ok(())
}

fn set_bits(value: u32, fields: &[Field]) -> u32 {
    fields.iter().fold(value, |value, field| value | field.mask)
}

fn clear_bits(value: u32, fields: &[Field]) -> u32 {
    fields.iter().fold(value, |value, field| value & !field.mask)
}

/// nbio_v4_3_remap_hdp_registers: the flush registers move into the MMIO hole.
fn remap_hdp_registers<H: Hardware>(hw: &mut H) -> Result<()> {
    hw.write(nbio::BIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL, MMIO_REG_HOLE_OFFSET + KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL)?;
    hw.write(nbio::BIF_BX0_REMAP_HDP_REG_FLUSH_CNTL, MMIO_REG_HOLE_OFFSET + KFD_MMIO_REMAP_HDP_REG_FLUSH_CNTL)
}

/// nbio_v4_3_init_registers: NBIO 4.3.0 clears the no-soft-reset strap of function 2.
fn init_registers<H: Hardware>(hw: &mut H) -> Result<()> {
    if !version_is(hw.ip_map(), NBIF_HWID, NBIO_4_3_0) {
        return Ok(());
    }

    let data = hw.read(nbio::RCC_DEV0_EPF2_STRAP2)?;
    hw.write(nbio::RCC_DEV0_EPF2_STRAP2, data & !nbio::rcc_dev0_epf2_strap2::STRAP_NO_SOFT_RESET_DEV0_F2.mask)
}

/// nbio_v4_3_enable_doorbell_aperture.
pub fn enable_doorbell_aperture<H: Hardware>(hw: &mut H, enable: bool) -> Result<()> {
    let field = nbio::rcc_dev0_epf0_rcc_doorbell_aper_en::BIF_DOORBELL_APER_EN;
    let value = hw.read(nbio::RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN)?;

    hw.write(nbio::RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN, field.set(value, enable as u32))
}

/// nbio_v4_3_enable_doorbell_selfring_aperture: lets the GPU ring its own doorbells
/// through the doorbell BAR's bus address.
pub fn enable_doorbell_selfring_aperture<H: Hardware>(hw: &mut H, base: Option<u64>) -> Result<()> {
    use nbio::bif_bx_pf0_doorbell_selfring_gpa_aper_cntl as aper;
    let mut control = 0;

    if let Some(base) = base {
        control = aper::DOORBELL_SELFRING_GPA_APER_EN.set(control, 1);
        control = aper::DOORBELL_SELFRING_GPA_APER_MODE.set(control, SELFRING_APER_MODE);
        control = aper::DOORBELL_SELFRING_GPA_APER_SIZE.set(control, SELFRING_APER_SIZE);
        hw.write(nbio::BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_BASE_LOW, (base & LOW_32_MASK) as u32)?;
        hw.write(nbio::BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_BASE_HIGH, (base >> HIGH_32_SHIFT) as u32)?;
    }

    hw.write(nbio::BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_CNTL, control)
}

/// nbio_v4_3_program_ltr.
fn program_ltr<H: Hardware>(hw: &mut H, ltr_path: bool) -> Result<()> {
    use nbio::rcc_ep_dev0_0_ep_pcie_tx_ltr_cntl as ltr;
    let tx = clear_bits(LTR_CNTL_DEFAULT, &[ltr::LTR_PRIV_MSG_DIS_IN_PM_NON_D0, ltr::LTR_PRIV_RST_LTR_IN_DL_DOWN]);
    update(hw, nbio::RCC_EP_DEV0_0_EP_PCIE_TX_LTR_CNTL, |_| tx)?;

    update(hw, nbio::RCC_STRAP0_RCC_BIF_STRAP2, |data| {
        clear_bits(data, &[nbio::rcc_strap0_rcc_bif_strap2::STRAP_LTR_IN_ASPML1_DIS])
    })?;

    let ltr_en = [nbio::bif_cfg_dev0_epf0_device_cntl2::LTR_EN];
    update(hw, nbio::BIF_CFG_DEV0_EPF0_DEVICE_CNTL2, |data| {
        if ltr_path {
            set_bits(data, &ltr_en)
        } else {
            clear_bits(data, &ltr_en)
        }
    })
}

/// nbio_v4_3_program_aspm: link power states for PCIE 7.4.0 and 7.6.0. The two passes
/// over the straps and LC_CNTL are upstream's: clear first, then set the final values.
fn program_aspm<H: Hardware>(hw: &mut H, ltr_path: bool) -> Result<()> {
    use nbio::{pcie_lc_cntl as lc, rcc_strap0_rcc_bif_strap3 as strap3, rcc_strap0_rcc_bif_strap5 as strap5};

    if !ASPM_PCIE_VERSIONS.iter().any(|&version| version_is(hw.ip_map(), PCIE_HWID, version)) {
        return Ok(());
    }

    update(hw, nbio::PCIE_LC_CNTL, |data| {
        set_bits(clear_bits(data, &[lc::LC_L1_INACTIVITY, lc::LC_L0S_INACTIVITY]), &[lc::LC_PMI_TO_L1_DIS])
    })?;
    update(hw, nbio::PCIE_LC_CNTL7, |data| set_bits(data, &[nbio::pcie_lc_cntl7::LC_NBIF_ASPM_INPUT_EN]))?;
    let dont_enter_l23 = [nbio::pcie_lc_cntl3::LC_DSC_DONT_ENTER_L23_AFTER_PME_ACK];
    update(hw, nbio::PCIE_LC_CNTL3, |data| set_bits(data, &dont_enter_l23))?;
    update(hw, nbio::RCC_STRAP0_RCC_BIF_STRAP3, |data| {
        clear_bits(data, &[strap3::STRAP_VLINK_ASPM_IDLE_TIMER, strap3::STRAP_VLINK_PM_L1_ENTRY_TIMER])
    })?;
    update(hw, nbio::RCC_STRAP0_RCC_BIF_STRAP5, |data| clear_bits(data, &[strap5::STRAP_VLINK_LDN_ENTRY_TIMER]))?;
    let ltr_en = [nbio::bif_cfg_dev0_epf0_device_cntl2::LTR_EN];
    update(hw, nbio::BIF_CFG_DEV0_EPF0_DEVICE_CNTL2, |data| clear_bits(data, &ltr_en))?;
    hw.write(nbio::BIF_CFG_DEV0_EPF0_PCIE_LTR_CAP, PCIE_LTR_CAP_VALUE)?;

    update(hw, nbio::PSWUSP0_PCIE_LC_CNTL2, |data| {
        use nbio::pswusp0_pcie_lc_cntl2 as lc2;
        let data = set_bits(data, &[lc2::LC_ALLOW_PDWN_IN_L1, lc2::LC_ALLOW_PDWN_IN_L23]);
        clear_bits(data, &[lc2::LC_RCV_L0_TO_RCV_L0S_DIS])
    })?;
    update(hw, nbio::PCIE_LC_CNTL4, |data| set_bits(data, &[nbio::pcie_lc_cntl4::LC_L1_POWERDOWN]))?;
    update(hw, nbio::PCIE_LC_RXRECOVER_RXSTANDBY_CNTL, |data| {
        set_bits(data, &[nbio::pcie_lc_rxrecover_rxstandby_cntl::LC_RX_L0S_STANDBY_EN])
    })?;

    program_ltr(hw, ltr_path)?;

    // Upstream ORs the shifted values without masking; the fields were cleared above.
    update(hw, nbio::RCC_STRAP0_RCC_BIF_STRAP3, |data| {
        data | (VLINK_ASPM_IDLE_TIMER << strap3::STRAP_VLINK_ASPM_IDLE_TIMER.shift)
            | (VLINK_PM_L1_ENTRY_TIMER << strap3::STRAP_VLINK_PM_L1_ENTRY_TIMER.shift)
    })?;
    update(hw, nbio::RCC_STRAP0_RCC_BIF_STRAP5, |data| {
        data | (VLINK_LDN_ENTRY_TIMER << strap5::STRAP_VLINK_LDN_ENTRY_TIMER.shift)
    })?;
    update(hw, nbio::PCIE_LC_CNTL, |data| {
        let data = data
            | (LC_L0S_INACTIVITY << lc::LC_L0S_INACTIVITY.shift)
            | (LC_L1_INACTIVITY << lc::LC_L1_INACTIVITY.shift);
        clear_bits(data, &[lc::LC_PMI_TO_L1_DIS])
    })?;
    update(hw, nbio::PCIE_LC_CNTL3, |data| clear_bits(data, &dont_enter_l23))
}

/// The CPM_CONTROL gates nbio_v4_3_update_medium_grain_clock_gating toggles.
const CPM_GATES: [Field; 6] = [
    nbio::cpm_control::LCLK_DYN_GATE_ENABLE,
    nbio::cpm_control::TXCLK_DYN_GATE_ENABLE,
    nbio::cpm_control::TXCLK_LCNT_GATE_ENABLE,
    nbio::cpm_control::TXCLK_REGS_GATE_ENABLE,
    nbio::cpm_control::TXCLK_PRBS_GATE_ENABLE,
    nbio::cpm_control::REFCLK_REGS_GATE_ENABLE,
];

/// nbio_v4_3_update_medium_grain_clock_gating.
fn nbio_medium_grain_clock_gating<H: Hardware>(hw: &mut H, cg_flags: u64, enable: bool) -> Result<()> {
    if enable && cg_flags & cg::BIF_MGCG == 0 {
        return Ok(());
    }

    update(hw, nbio::CPM_CONTROL, |data| if enable { set_bits(data, &CPM_GATES) } else { clear_bits(data, &CPM_GATES) })
}

/// nbio_v4_3_update_medium_grain_light_sleep.
fn nbio_medium_grain_light_sleep<H: Hardware>(hw: &mut H, cg_flags: u64, enable: bool) -> Result<()> {
    if enable && cg_flags & cg::BIF_LS == 0 {
        return Ok(());
    }

    let sleep = [nbio::pcie_cntl2::SLV_MEM_LS_EN];
    update(hw, nbio::PCIE_CNTL2, |data| if enable { set_bits(data, &sleep) } else { clear_bits(data, &sleep) })
}

/// The HDP memory power fields hdp_v6_0_update_clock_gating clears before any change.
const HDP_POWER_FIELDS: [Field; 8] = [
    hdp::hdp_mem_power_ctrl::ATOMIC_MEM_POWER_CTRL_EN,
    hdp::hdp_mem_power_ctrl::ATOMIC_MEM_POWER_LS_EN,
    hdp::hdp_mem_power_ctrl::ATOMIC_MEM_POWER_DS_EN,
    hdp::hdp_mem_power_ctrl::ATOMIC_MEM_POWER_SD_EN,
    hdp::hdp_mem_power_ctrl::RC_MEM_POWER_CTRL_EN,
    hdp::hdp_mem_power_ctrl::RC_MEM_POWER_LS_EN,
    hdp::hdp_mem_power_ctrl::RC_MEM_POWER_DS_EN,
    hdp::hdp_mem_power_ctrl::RC_MEM_POWER_SD_EN,
];

/// hdp_v6_0_update_clock_gating: with the RC clock forced on, clear every memory power
/// mode, then enable the one mode the flags name (SD before LS before DS).
fn hdp_clock_gating<H: Hardware>(hw: &mut H, cg_flags: u64, enable: bool) -> Result<()> {
    use hdp::hdp_mem_power_ctrl as power;
    let override_field = hdp::hdp_clk_cntl::RC_MEM_CLK_SOFT_OVERRIDE;

    if cg_flags & (cg::HDP_LS | cg::HDP_DS | cg::HDP_SD) == 0 {
        return Ok(());
    }

    let clock = hw.read(hdp::HDP_CLK_CNTL)?;
    let mut memory = hw.read(hdp::HDP_MEM_POWER_CTRL)?;
    hw.write(hdp::HDP_CLK_CNTL, override_field.set(clock, 1))?;

    memory = clear_bits(memory, &HDP_POWER_FIELDS);
    hw.write(hdp::HDP_MEM_POWER_CTRL, memory)?;

    if enable {
        let mode = if cg_flags & cg::HDP_SD != 0 {
            [power::ATOMIC_MEM_POWER_SD_EN, power::RC_MEM_POWER_SD_EN]
        } else if cg_flags & cg::HDP_LS != 0 {
            [power::ATOMIC_MEM_POWER_LS_EN, power::RC_MEM_POWER_LS_EN]
        } else {
            [power::ATOMIC_MEM_POWER_DS_EN, power::RC_MEM_POWER_DS_EN]
        };
        memory = set_bits(memory, &mode);
        memory = set_bits(memory, &[power::ATOMIC_MEM_POWER_CTRL_EN, power::RC_MEM_POWER_CTRL_EN]);
        hw.write(hdp::HDP_MEM_POWER_CTRL, memory)?;
    }

    hw.write(hdp::HDP_CLK_CNTL, override_field.set(clock, 0))
}

/// lsdma_v6_0_update_memory_power_gating: off first, then the requested state.
fn lsdma_memory_power_gating<H: Hardware>(hw: &mut H, enable: bool) -> Result<()> {
    let field = lsdma::lsdma_mem_power_ctrl::MEM_POWER_CTRL_EN;
    let value = field.set(hw.read(lsdma::LSDMA_MEM_POWER_CTRL)?, 0);

    hw.write(lsdma::LSDMA_MEM_POWER_CTRL, value)?;
    hw.write(lsdma::LSDMA_MEM_POWER_CTRL, field.set(value, enable as u32))
}

/// The SoC21 COMMON block and the device-wide facts its early_init sets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Soc21Common {
    /// adev->rev_id from the strap, and the external revision userspace sees.
    pub rev_id: u32,
    pub external_rev_id: u32,
    /// adev->cg_flags and adev->pg_flags: which gating features this part supports.
    pub cg_flags: u64,
    pub pg_flags: u32,
    /// Set by `resume_blocks` after checking/resetting an active PSP on S3/s2idle wake
    /// so `resume` skips a redundant 100 ms SOL sample.
    pub reset_done_for_resume: bool,
}

impl Soc21Common {
    /// A block before early_init, usable in a static.
    pub const EMPTY: Soc21Common =
        Soc21Common { rev_id: 0, external_rev_id: 0, cg_flags: 0, pg_flags: 0, reset_done_for_resume: false };

    /// soc21_need_reset_on_resume: samples the PSP sign-of-life register twice, 100 ms
    /// apart. A moving counter means PSP is still running (s2idle or aborted S3), so a
    /// Mode1 reset is required before re-initializing IP blocks.
    pub fn need_reset_on_resume<C: CommonContext + ?Sized>(hw: &mut C) -> Result<bool> {
        let first = hw.read(MP0_SMN_C2PMSG_81)?;
        hw.sleep_ms(SOL_SAMPLE_GAP_MS);
        Ok(hw.read(MP0_SMN_C2PMSG_81)? != first)
    }

    /// soc21_need_reset_on_resume: a dGPU whose S3 suspend was aborted still has the
    /// PSP running, so its sign-of-life register moves between two samples.
    fn aborted_s3<C: CommonContext>(hw: &mut C) -> Result<bool> {
        if !hw.resuming_from_s3() {
            return Ok(false);
        }

        Self::need_reset_on_resume(hw)
    }
}

impl<C: CommonContext> IpBlock<C> for Soc21Common {
    fn block_type(&self) -> BlockType {
        BlockType::Common
    }

    fn name(&self) -> &'static str {
        "soc21_common"
    }

    /// Picks the gating flags by GC version; Slate claims only GC 11.0.0.
    fn early_init(&mut self, hw: &mut C) -> Result<()> {
        if !version_is(hw.ip_map(), crate::device::discovery::GC_HWID, GC_11_0_0) {
            return Err(Error::InvalidArgument);
        }

        (self.rev_id, self.external_rev_id) = read_revision(hw)?;
        let (cg_mask, pg_mask) = hw.gating_masks();
        self.cg_flags = GC_11_0_0_CG_FLAGS & cg_mask;
        self.pg_flags = GC_11_0_0_PG_FLAGS & pg_mask;

        Ok(())
    }

    /// The self-ring aperture opens late because the doorbell BAR may move when GMC
    /// resizes BARs. The athub RAS interrupt is only wired on ECC parts, never Navi 31.
    fn late_init(&mut self, hw: &mut C) -> Result<()> {
        let base = hw.doorbell_base()?;
        enable_doorbell_selfring_aperture(hw, Some(base))
    }

    fn hw_init(&mut self, hw: &mut C) -> Result<()> {
        let facts = hw.aspm_facts()?;

        if should_use_aspm(&facts) {
            program_aspm(hw, facts.ltr_path)?;
        }

        init_registers(hw)?;
        remap_hdp_registers(hw)?;
        enable_doorbell_aperture(hw, true)
    }

    fn hw_fini(&mut self, hw: &mut C) -> Result<()> {
        enable_doorbell_aperture(hw, false)?;
        enable_doorbell_selfring_aperture(hw, None)
    }

    fn suspend(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_fini(self, hw)
    }

    fn resume(&mut self, hw: &mut C) -> Result<()> {
        let already_checked = core::mem::take(&mut self.reset_done_for_resume);
        if !already_checked && Self::aborted_s3(hw)? {
            // Do not initialize blocks over a half-suspended running PSP.
            return Err(Error::NoDevice);
        }

        IpBlock::<C>::hw_init(self, hw)
    }

    fn set_clockgating_state(&mut self, hw: &mut C, state: GatingState) -> Result<()> {
        if !version_is(hw.ip_map(), NBIF_HWID, NBIO_4_3_0) {
            return Ok(());
        }

        let gate = state == GatingState::Gate;
        nbio_medium_grain_clock_gating(hw, self.cg_flags, gate)?;
        nbio_medium_grain_light_sleep(hw, self.cg_flags, gate)?;
        hdp_clock_gating(hw, self.cg_flags, gate)
    }

    fn set_powergating_state(&mut self, hw: &mut C, state: GatingState) -> Result<()> {
        if !LSDMA_GATED_VERSIONS.iter().any(|&version| version_is(hw.ip_map(), LSDMA_HWID, version)) {
            return Ok(());
        }

        lsdma_memory_power_gating(hw, state == GatingState::Gate)
    }

    /// nbio_v4_3_get_clockgating_state and hdp_v6_0_get_clockgating_state.
    fn get_clockgating_state(&mut self, hw: &mut C) -> u64 {
        let mut flags = 0;

        if hw.read(nbio::CPM_CONTROL).is_ok_and(|data| data & nbio::cpm_control::LCLK_DYN_GATE_ENABLE.mask != 0) {
            flags |= cg::BIF_MGCG;
        }

        if hw.read(nbio::PCIE_CNTL2).is_ok_and(|data| data & nbio::pcie_cntl2::SLV_MEM_LS_EN.mask != 0) {
            flags |= cg::BIF_LS;
        }

        if let Ok(power) = hw.read(hdp::HDP_MEM_POWER_CTRL) {
            use hdp::hdp_mem_power_ctrl as fields;

            if power & fields::ATOMIC_MEM_POWER_LS_EN.mask != 0 {
                flags |= cg::HDP_LS;
            } else if power & fields::ATOMIC_MEM_POWER_DS_EN.mask != 0 {
                flags |= cg::HDP_DS;
            } else if power & fields::ATOMIC_MEM_POWER_SD_EN.mask != 0 {
                flags |= cg::HDP_SD;
            }
        }

        flags
    }
}

/// nbio_v4_3_ih_control: interrupts that find no ring read the dummy page, and MSI
/// controls the dummy read; the IH ring lives in VRAM, so requests are snooped.
pub fn ih_control<H: Hardware>(hw: &mut H, dummy_page: u64) -> Result<()> {
    use nbio::bif_bx0_interrupt_cntl as cntl;
    hw.write(nbio::BIF_BX0_INTERRUPT_CNTL2, (dummy_page >> DUMMY_PAGE_SHIFT) as u32)?;

    let value = hw.read(nbio::BIF_BX0_INTERRUPT_CNTL)?;
    let value = cntl::IH_DUMMY_RD_OVERRIDE.set(value, 0);
    hw.write(nbio::BIF_BX0_INTERRUPT_CNTL, cntl::IH_REQ_NONSNOOP_EN.set(value, 0))
}

/// INTERRUPT_CNTL2 holds the dummy page address in 256-byte units.
const DUMMY_PAGE_SHIFT: u32 = 8;

/// Doorbell port values nbio_v4_3 programs: AWID, range size and address nibble.
const IH_DOORBELL_RANGE_SIZE: u32 = 8;
const SDMA_DOORBELL_AWID: u32 = 0xe;
const SDMA_DOORBELL_AWADDR: u32 = 0x3;

/// nbio_v4_3_ih_doorbell_range: S2A port 1 forwards the IH doorbells.
pub fn ih_doorbell_range<H: Hardware>(hw: &mut H, doorbell_index: Option<u32>) -> Result<()> {
    use nbio::s2a_doorbell_entry_1_ctrl as port;
    let mut value = hw.read(nbio::S2A_DOORBELL_ENTRY_1_CTRL)?;

    value = match doorbell_index {
        Some(index) => {
            value = port::S2A_DOORBELL_PORT1_ENABLE.set(value, 1);
            value = port::S2A_DOORBELL_PORT1_AWID.set(value, 0);
            value = port::S2A_DOORBELL_PORT1_RANGE_OFFSET.set(value, index);
            value = port::S2A_DOORBELL_PORT1_RANGE_SIZE.set(value, IH_DOORBELL_RANGE_SIZE);
            port::S2A_DOORBELL_PORT1_AWADDR_31_28_VALUE.set(value, 0)
        }
        None => port::S2A_DOORBELL_PORT1_RANGE_SIZE.set(value, 0),
    };

    hw.write(nbio::S2A_DOORBELL_ENTRY_1_CTRL, value)
}

/// nbio_v4_3_sdma_doorbell_range: only instance 0 programs port 2, covering both engines.
pub fn sdma_doorbell_range<H: Hardware>(hw: &mut H, instance: u32, doorbell: Option<(u32, u32)>) -> Result<()> {
    use nbio::s2a_doorbell_entry_2_ctrl as port;

    if instance != 0 {
        return Ok(());
    }

    let mut value = hw.read(nbio::S2A_DOORBELL_ENTRY_2_CTRL)?;
    value = match doorbell {
        Some((index, size)) => {
            value = port::S2A_DOORBELL_PORT2_ENABLE.set(value, 1);
            value = port::S2A_DOORBELL_PORT2_AWID.set(value, SDMA_DOORBELL_AWID);
            value = port::S2A_DOORBELL_PORT2_RANGE_OFFSET.set(value, index);
            value = port::S2A_DOORBELL_PORT2_RANGE_SIZE.set(value, size);
            port::S2A_DOORBELL_PORT2_AWADDR_31_28_VALUE.set(value, SDMA_DOORBELL_AWADDR)
        }
        None => port::S2A_DOORBELL_PORT2_RANGE_SIZE.set(value, 0),
    };

    hw.write(nbio::S2A_DOORBELL_ENTRY_2_CTRL, value)
}

/// nbio_v4_3_vcn_doorbell_range: S2A port 4 (instance 0) or 5 (instance 1) forwards the
/// VCN and JPEG doorbells; AWID and address nibble are 4 for instance 0 and 7 for 1.
const VCN_DOORBELL_RANGE_SIZE: u32 = 8;
const VCN0_DOORBELL_AWID: u32 = 0x4;
const VCN1_DOORBELL_AWID: u32 = 0x7;

pub fn vcn_doorbell_range<H: Hardware + ?Sized>(hw: &mut H, instance: u32, doorbell_index: Option<u32>) -> Result<()> {
    // Ports 4 and 5 share one field layout; nbio_v4_3 sets both through ENTRY_4's fields.
    use nbio::s2a_doorbell_entry_4_ctrl as port;
    let register = if instance != 0 { nbio::S2A_DOORBELL_ENTRY_5_CTRL } else { nbio::S2A_DOORBELL_ENTRY_4_CTRL };
    let awid = if instance != 0 { VCN1_DOORBELL_AWID } else { VCN0_DOORBELL_AWID };
    let mut value = hw.read(register)?;

    value = match doorbell_index {
        Some(index) => {
            value = port::S2A_DOORBELL_PORT4_ENABLE.set(value, 1);
            value = port::S2A_DOORBELL_PORT4_AWID.set(value, awid);
            value = port::S2A_DOORBELL_PORT4_RANGE_OFFSET.set(value, index);
            value = port::S2A_DOORBELL_PORT4_RANGE_SIZE.set(value, VCN_DOORBELL_RANGE_SIZE);
            port::S2A_DOORBELL_PORT4_AWADDR_31_28_VALUE.set(value, awid)
        }
        None => port::S2A_DOORBELL_PORT4_RANGE_SIZE.set(value, 0),
    };

    hw.write(register, value)
}

/// nbio_v4_3_gc_doorbell_init: ports 0 and 3 forward CP doorbells (fixed upstream values).
const GC_DOORBELL_PORT0: u32 = 0x3000_0007;
const GC_DOORBELL_PORT3: u32 = 0x3000_000d;

pub fn gc_doorbell_init<H: Hardware>(hw: &mut H) -> Result<()> {
    hw.write(nbio::S2A_DOORBELL_ENTRY_0_CTRL, GC_DOORBELL_PORT0)?;
    hw.write(nbio::S2A_DOORBELL_ENTRY_3_CTRL, GC_DOORBELL_PORT3)
}

/// Registers of the GPU HDP flush handshake rings use (nbio_v4_3 hdp_flush_req and done).
pub fn hdp_flush_registers<H: Hardware>(hw: &H) -> Result<(u32, u32)> {
    Ok((hw.reg_offset(nbio::BIF_BX_PF0_GPU_HDP_FLUSH_REQ, 0)?, hw.reg_offset(nbio::BIF_BX_PF0_GPU_HDP_FLUSH_DONE, 0)?))
}

/// soc21_grbm_select: points GC register windows at one micro engine, pipe, queue and
/// VMID; every caller selects 0, 0, 0, 0 again when done.
pub fn grbm_select<H: Hardware + ?Sized>(hw: &mut H, me: u32, pipe: u32, queue: u32, vmid: u32) -> Result<()> {
    use crate::regs::gc_11_0_0::{grbm_gfx_cntl as cntl, GRBM_GFX_CNTL};
    let mut value = cntl::PIPEID.set(0, pipe);
    value = cntl::MEID.set(value, me);
    value = cntl::VMID.set(value, vmid);
    value = cntl::QUEUEID.set(value, queue);

    hw.write(GRBM_GFX_CNTL, value)
}

/// The strap's revision (adev->rev_id) and the external revision userspace and DC see
/// (soc21_common_early_init); the display block reads it too, before COMMON's state is lent.
pub fn read_revision<H: Hardware + ?Sized>(hw: &mut H) -> Result<(u32, u32)> {
    let strap = hw.read(nbio::RCC_STRAP0_RCC_DEV0_EPF0_STRAP0)?;
    let rev_id = nbio::rcc_strap0_rcc_dev0_epf0_strap0::STRAP_ATI_REV_ID_DEV0_F0.get(strap);

    Ok((rev_id, rev_id + GC_11_0_0_EXTERNAL_REV_OFFSET))
}
