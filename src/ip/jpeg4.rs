//! Module: slate_xtx::ip::jpeg4
//! Purpose: JPEG 4.0 on Navi 31: one decode ring on VCN instance 0 with its start, stop,
//! power gating state, ring callbacks, ring test and per-ring reset (RC06).
//! Created: 2026-12-09
//! Ported from: jpeg_v4_0.c (early_init, sw_init, hw_init, hw_fini, suspend, resume,
//! clock gating, static power gating, start, stop, ring pointers, set_powergating_state,
//! ring_reset), jpeg_v2_0.c and jpeg_v2_0.h (decode ring emitters and internal offsets),
//! amdgpu_jpeg.c (dec_ring_test_ring) and soc15d.h (PACKET0, PACKETJ), Linux 7.4-rc6.
//! Architecture: JPEG registers sit in the VCN register space of instance 0. Navi 31 has
//! JPEG and JPEG_MGCG but no JPEG_DPG, so start and stop are plain register sequences;
//! like VCN, the block stays gated after hw_init until a ring test or reset ungates it.

use super::gfx11::{MMHUB, USEC_TIMEOUT};
use super::soc21::vcn_doorbell_range;
use super::vcn4::{doorbell_range_base, rreg, wait_on, wreg, wreg_p, DOORBELL64_VCN0_1};
use super::Hardware;
use crate::device::ip::{BlockType, IpBlock, LifecycleHooks};
use crate::error::{Error, Result};
use crate::regs::gc_11_0_0 as gc;
use crate::regs::vcn_4_0_0 as vcn;
use crate::submit::ib::{JobDesc, IB_TEST_TIMEOUT_US};
use crate::submit::ring::{IbRef, Ring, RingFuncs, RingPlace, RingType, DEFAULT_HW_SUBMISSION};
use crate::submit::state::{SubmitState, RING_JPEG};
use crate::submit::{read_vram32, write_vram32, GpuMemory, RingHardware};

/// JPEG lives on VCN instance 0.
const INSTANCE: u32 = 0;

/// The decode ring's doorbell: (vcn_ring0_1 << 1) + 1.
pub const RING_DOORBELL: u32 = (DOORBELL64_VCN0_1 << 1) + 1;
/// MMHUB invalidation engine of the decode ring: after the two VCN rings take 0 and 1,
/// the next free bit of the MMHUB bitmap (2 and 3 are not in it).
const JPEG_INV_ENG: u32 = 4;

/// IH client and source of the decode trap (SOC15_IH_CLIENTID_VCN, JPEG_DECODE).
pub const IH_CLIENT_JPEG: u32 = 0x10;
pub const SRC_JPEG_DECODE: u32 = 153;

/// soc15d.h packet headers.
const PACKET_TYPE0: u32 = 0;
pub const fn packet0(reg: u32, count: u32) -> u32 {
    (PACKET_TYPE0 << 30) | (reg & 0xFFFF) | ((count & 0x3FFF) << 16)
}

pub const PACKETJ_TYPE0: u32 = 0;
pub const PACKETJ_TYPE2: u32 = 2;
pub const PACKETJ_TYPE3: u32 = 3;
pub const PACKETJ_TYPE4: u32 = 4;
pub const PACKETJ_TYPE6: u32 = 6;
pub const PACKETJ_TYPE7: u32 = 7;
pub const PACKETJ_CONDITION_CHECK0: u32 = 0;
pub const PACKETJ_CONDITION_CHECK3: u32 = 3;

pub const fn packetj(reg: u32, r: u32, cond: u32, kind: u32) -> u32 {
    (reg & 0x3FFFF) | ((r & 0x3F) << 18) | ((cond & 0xF) << 24) | ((kind & 0xF) << 28)
}

/// jpeg_v2_0.h internal offsets the decode ring writes, and the external write window.
const JRBC_EXTERNAL_REG_INTERNAL_OFFSET: u32 = 0x1bfff;
const JPEG_GPCOM_CMD_INTERNAL_OFFSET: u32 = 0x4029;
const JPEG_GPCOM_DATA0_INTERNAL_OFFSET: u32 = 0x402a;
const JPEG_GPCOM_DATA1_INTERNAL_OFFSET: u32 = 0x402b;
const LMI_JRBC_RB_MEM_WR_64BIT_BAR_LOW_INTERNAL_OFFSET: u32 = 0x40ea;
const LMI_JRBC_RB_MEM_WR_64BIT_BAR_HIGH_INTERNAL_OFFSET: u32 = 0x40eb;
const LMI_JRBC_IB_VMID_INTERNAL_OFFSET: u32 = 0x40cf;
const LMI_JPEG_VMID_INTERNAL_OFFSET: u32 = 0x40d1;
const LMI_JRBC_IB_64BIT_BAR_LOW_INTERNAL_OFFSET: u32 = 0x40e8;
const LMI_JRBC_IB_64BIT_BAR_HIGH_INTERNAL_OFFSET: u32 = 0x40e9;
const JRBC_IB_SIZE_INTERNAL_OFFSET: u32 = 0x4082;
const LMI_JRBC_RB_MEM_RD_64BIT_BAR_LOW_INTERNAL_OFFSET: u32 = 0x40ec;
const LMI_JRBC_RB_MEM_RD_64BIT_BAR_HIGH_INTERNAL_OFFSET: u32 = 0x40ed;
const JRBC_RB_COND_RD_TIMER_INTERNAL_OFFSET: u32 = 0x4085;
const JRBC_RB_REF_DATA_INTERNAL_OFFSET: u32 = 0x4084;
const JRBC_STATUS_INTERNAL_OFFSET: u32 = 0x4089;
const JPEG_IH_CTRL_INTERNAL_OFFSET: u32 = 0x4149;
const JRBC_DEC_EXTERNAL_REG_WRITE_ADDR: u32 = 0x18000;
/// regUVD_JPEG_PITCH_INTERNAL_OFFSET of jpeg_v4_0.c, which the ring test writes.
pub const JPEG_PITCH_INTERNAL_OFFSET: u32 = 0x401f;

/// The constants the v2 emitters write.
const EXTERNAL_REG_SELECT: u32 = 0x68e04;
const START_TRAP: u32 = 0x8001_0000;
const END_TRAP: u32 = 0x0001_0000;
const GPCOM_FENCE: u32 = 0x8;
const FENCE_EXTERNAL_REG: u32 = 0x3fbc;
const COND_RD_TIMER: u32 = 0x0140_0200;
const RB_REF_DATA_IB_DONE: u32 = 0x2;
/// Register byte offsets the external window reaches without the indirect write.
const DIRECT_WINDOW: core::ops::RangeInclusive<u32> = 0x10000..=0x105ff;

/// The ring test's patterns.
const PITCH_BEFORE: u32 = 0xCAFE_DEAD;
const PITCH_AFTER: u32 = 0xABAD_CAFE;

/// UVD_PGFSM_CONFIG UVDJ_PWR_CONFIG values and the status they lead to.
const UVDJ_PWR_ON_CONFIG: u32 = 1;
const UVDJ_PWR_OFF_CONFIG: u32 = 2;
const UVD_PGFSM_STATUS_UVDJ_PWR_ON: u32 = 0;
const UVDJ_PWR_OFF_STATUS: u32 = 2;
/// JPEG_CGC_CTRL clock gate delay and off delay.
const CLK_GATE_DLY_TIMER: u32 = 1;
const CLK_OFF_DELAY: u32 = 4;
/// UVD_JRBC_RB_CNTL: no fetch and no update while the ring is programmed, then update.
const RB_NO_FETCH: u32 = 0x1;
const RB_RPTR_WR_EN: u32 = 0x2;

/// CP_PACKETJ_NOP and the CP_PACKETJ_GET_* fields amdgpu_jpeg_dec_parse_cs decodes.
const CP_PACKETJ_NOP: u32 = 0x6000_0000;
const PACKETJ_REG_MASK: u32 = 0x3FFFF;
const PACKETJ_RES_SHIFT: u32 = 18;
const PACKETJ_RES_MASK: u32 = 0x3F;
const PACKETJ_COND_SHIFT: u32 = 24;
const PACKETJ_COND_MASK: u32 = 0xF;
const PACKETJ_TYPE_SHIFT: u32 = 28;
/// amdgpu_jpeg.h: the registers a user IB may write, without the atomic range.
const JPEG_REG_RANGE: core::ops::RangeInclusive<u32> = 0x4000..=0x41c2;
const JPEG_ATOMIC_RANGE: core::ops::RangeInclusive<u32> = 0x4120..=0x412A;

/// amdgpu_jpeg_reg_valid.
fn jpeg_reg_valid(reg: u32) -> bool {
    JPEG_REG_RANGE.contains(&reg) && !JPEG_ATOMIC_RANGE.contains(&reg)
}

/// amdgpu_jpeg_dec_parse_cs: only register writes (type 0 with condition 0, type 3 with
/// condition 3) to the JPEG range and NOPs, two dwords per packet; anything else EINVAL.
pub fn dec_parse_cs(words: &[u32]) -> Result<()> {
    for header in words.iter().step_by(2).copied() {
        let reg = header & PACKETJ_REG_MASK;
        let res = (header >> PACKETJ_RES_SHIFT) & PACKETJ_RES_MASK;
        let cond = (header >> PACKETJ_COND_SHIFT) & PACKETJ_COND_MASK;
        let kind = header >> PACKETJ_TYPE_SHIFT;

        let valid = res == 0
            && match kind {
                PACKETJ_TYPE0 => cond == PACKETJ_CONDITION_CHECK0 && jpeg_reg_valid(reg),
                PACKETJ_TYPE3 => cond == PACKETJ_CONDITION_CHECK3 && jpeg_reg_valid(reg),
                PACKETJ_TYPE6 => header == CP_PACKETJ_NOP,
                _ => false,
            };
        if !valid {
            return Err(Error::InvalidArgument);
        }
    }

    Ok(())
}

/// What JPEG needs from the device.
pub trait JpegContext: Hardware + GpuMemory + LifecycleHooks {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R;
    /// adev->pm.dpm_enabled.
    fn jpeg_dpm_enabled(&self) -> bool;
    /// amdgpu_dpm_enable_jpeg: SMU PowerUpJpeg or PowerDownJpeg.
    fn set_jpeg_power(&mut self, on: bool) -> Result<()>;
}

/// The JPEG block: present when VCN instance 0 is, and whether it is ungated
/// (adev->jpeg.cur_state starts at AMD_PG_STATE_GATE).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Jpeg4 {
    pub present: bool,
    pub ungated: bool,
    pub dpm_enabled: bool,
    pub gb_addr_config: u32,
}

/// jpeg_v4_0_disable_clock_gating with JPEG_MGCG.
fn disable_clock_gating<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    use vcn::jpeg_cgc_ctrl as ctrl;
    use vcn::jpeg_cgc_gate as gate;

    let mut value = rreg(hw, vcn::JPEG_CGC_CTRL, INSTANCE)?;
    value |= ctrl::DYN_CLOCK_MODE.set(0, 1);
    value &= !ctrl::JPEG_DEC_MODE.mask;
    value |= ctrl::CLK_GATE_DLY_TIMER.set(0, CLK_GATE_DLY_TIMER);
    value |= ctrl::CLK_OFF_DELAY.set(0, CLK_OFF_DELAY);
    wreg(hw, vcn::JPEG_CGC_CTRL, INSTANCE, value)?;

    let value = rreg(hw, vcn::JPEG_CGC_GATE, INSTANCE)?
        & !(gate::JPEG_DEC.mask | gate::JPEG2_DEC.mask | gate::JMCIF.mask | gate::JRBBM.mask);
    wreg(hw, vcn::JPEG_CGC_GATE, INSTANCE, value)
}

/// jpeg_v4_0_enable_clock_gating with JPEG_MGCG.
fn enable_clock_gating<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    use vcn::jpeg_cgc_ctrl as ctrl;
    use vcn::jpeg_cgc_gate as gate;

    let mut value = rreg(hw, vcn::JPEG_CGC_CTRL, INSTANCE)?;
    value |= ctrl::DYN_CLOCK_MODE.set(0, 1);
    value |= ctrl::JPEG_DEC_MODE.mask;
    value |= ctrl::CLK_GATE_DLY_TIMER.set(0, CLK_GATE_DLY_TIMER);
    value |= ctrl::CLK_OFF_DELAY.set(0, CLK_OFF_DELAY);
    wreg(hw, vcn::JPEG_CGC_CTRL, INSTANCE, value)?;

    let value = rreg(hw, vcn::JPEG_CGC_GATE, INSTANCE)?
        | gate::JPEG_DEC.mask
        | gate::JPEG2_DEC.mask
        | gate::JMCIF.mask
        | gate::JRBBM.mask;
    wreg(hw, vcn::JPEG_CGC_GATE, INSTANCE, value)
}

/// jpeg_v4_0_disable_static_power_gating with JPEG in pg_flags.
fn disable_static_power_gating<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    use vcn::uvd_jpeg_power_status as power;

    wreg(hw, vcn::UVD_PGFSM_CONFIG, INSTANCE, vcn::uvd_pgfsm_config::UVDJ_PWR_CONFIG.set(0, UVDJ_PWR_ON_CONFIG))?;
    wait_on(
        hw,
        vcn::UVD_PGFSM_STATUS,
        INSTANCE,
        UVD_PGFSM_STATUS_UVDJ_PWR_ON,
        vcn::uvd_pgfsm_status::UVDJ_PWR_STATUS.mask,
    )?;

    // Anti-hang off, and the block kept in static PG mode.
    wreg_p(hw, vcn::UVD_JPEG_POWER_STATUS, INSTANCE, 0, !power::JPEG_POWER_STATUS.mask)?;
    wreg_p(hw, vcn::UVD_JPEG_POWER_STATUS, INSTANCE, 0, !power::JPEG_PG_MODE.mask)
}

/// jpeg_v4_0_enable_static_power_gating with JPEG in pg_flags.
fn enable_static_power_gating<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    use vcn::uvd_jpeg_power_status as power;
    use vcn::uvd_pgfsm_status as status;

    wreg_p(hw, vcn::UVD_JPEG_POWER_STATUS, INSTANCE, power::JPEG_POWER_STATUS.mask, !power::JPEG_POWER_STATUS.mask)?;
    wreg(hw, vcn::UVD_PGFSM_CONFIG, INSTANCE, vcn::uvd_pgfsm_config::UVDJ_PWR_CONFIG.set(0, UVDJ_PWR_OFF_CONFIG))?;
    wait_on(
        hw,
        vcn::UVD_PGFSM_STATUS,
        INSTANCE,
        status::UVDJ_PWR_STATUS.set(0, UVDJ_PWR_OFF_STATUS),
        status::UVDJ_PWR_STATUS.mask,
    )
}

impl Jpeg4 {
    /// jpeg_v4_0_start.
    pub fn start<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        ring: &mut Ring,
        power: &mut dyn FnMut(&mut H, bool) -> Result<()>,
    ) -> Result<()> {
        if self.dpm_enabled {
            power(hw, true)?;
        }

        disable_static_power_gating(hw)?;
        disable_clock_gating(hw)?;

        // VCN shares this register bank and can reset it before JPEG first use.
        use vcn::vcn_jpeg_db_ctrl as db;
        wreg(hw, vcn::VCN_JPEG_DB_CTRL, INSTANCE, db::OFFSET.set(0, RING_DOORBELL) | db::EN.mask)?;
        wreg(hw, vcn::JPEG_DEC_GFX10_ADDR_CONFIG, INSTANCE, self.gb_addr_config)?;
        wreg_p(hw, vcn::UVD_JMI_CNTL, INSTANCE, 0, !vcn::uvd_jmi_cntl::SOFT_RESET.mask)?;
        let djrbc = vcn::jpeg_sys_int_en::DJRBC.mask;
        wreg_p(hw, vcn::JPEG_SYS_INT_EN, INSTANCE, djrbc, !djrbc)?;

        wreg(hw, vcn::UVD_LMI_JRBC_RB_VMID, INSTANCE, 0)?;
        wreg(hw, vcn::UVD_JRBC_RB_CNTL, INSTANCE, RB_NO_FETCH | RB_RPTR_WR_EN)?;
        wreg(hw, vcn::UVD_LMI_JRBC_RB_64BIT_BAR_LOW, INSTANCE, ring.gpu_addr as u32)?;
        wreg(hw, vcn::UVD_LMI_JRBC_RB_64BIT_BAR_HIGH, INSTANCE, (ring.gpu_addr >> 32) as u32)?;
        wreg(hw, vcn::UVD_JRBC_RB_RPTR, INSTANCE, 0)?;
        wreg(hw, vcn::UVD_JRBC_RB_WPTR, INSTANCE, 0)?;
        wreg(hw, vcn::UVD_JRBC_RB_CNTL, INSTANCE, RB_RPTR_WR_EN)?;
        wreg(hw, vcn::UVD_JRBC_RB_SIZE, INSTANCE, ring.ring_size / 4)?;
        ring.wptr = rreg(hw, vcn::UVD_JRBC_RB_WPTR, INSTANCE)? as u64;

        Ok(())
    }

    /// jpeg_v4_0_stop.
    pub fn stop<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        power: &mut dyn FnMut(&mut H, bool) -> Result<()>,
    ) -> Result<()> {
        let reset = vcn::uvd_jmi_cntl::SOFT_RESET.mask;
        wreg_p(hw, vcn::UVD_JMI_CNTL, INSTANCE, reset, !reset)?;

        enable_clock_gating(hw)?;
        enable_static_power_gating(hw)?;

        if self.dpm_enabled {
            power(hw, false)?;
        }
        Ok(())
    }

    /// jpeg_v4_0_set_powergating_state.
    pub fn set_pg_state<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        gate: bool,
        power: &mut dyn FnMut(&mut H, bool) -> Result<()>,
    ) -> Result<()> {
        if !self.present || self.ungated != gate {
            return Ok(());
        }

        if gate {
            self.stop(hw, power)?;
        } else {
            self.start(hw, &mut s.jpeg, power)?;
        }

        self.ungated = !gate;
        s.set_power_gated(RING_JPEG, gate);
        Ok(())
    }

    pub fn is_gated(&self) -> bool {
        !self.ungated
    }

    /// The hw_init ring test through begin_use and the idle work: ungate, test, gate.
    pub fn first_use_test<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        power: &mut dyn FnMut(&mut H, bool) -> Result<()>,
    ) -> Result<()> {
        if !self.present {
            return Ok(());
        }

        let tested = self
            .set_pg_state(hw, s, false, power)
            .and_then(|()| ring_test(hw, &mut s.jpeg))
            .and_then(|()| test_ib(hw, s, IB_TEST_TIMEOUT_US));
        s.set_ready(RING_JPEG, tested.is_ok());
        if tested.is_err() {
            // amdgpu_fence_driver_force_completion, as for VCN: no work will follow.
            s.jpeg.fence.realign_writeback(hw)?;
        }
        let gated = self.set_pg_state(hw, s, true, power);
        tested.and(gated)
    }

    /// jpeg_v4_0_ring_reset: stop, start, ring test. The block must be ungated.
    pub fn ring_reset<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        power: &mut dyn FnMut(&mut H, bool) -> Result<()>,
    ) -> Result<()> {
        s.set_ready(RING_JPEG, false);
        s.set_resetting(RING_JPEG, true);

        let result = self.stop(hw, power).and_then(|()| {
            s.jpeg.clear(hw)?;
            self.start(hw, &mut s.jpeg, power)?;
            ring_test(hw, &mut s.jpeg)
        });

        s.set_resetting(RING_JPEG, false);
        s.set_ready(RING_JPEG, result.is_ok());
        result
    }
}

/// amdgpu_jpeg_dec_set_reg's IB: UVD_JPEG_PITCH written through an IB, then NOP pairs.
const TEST_IB_DWORDS: usize = 16;
const TEST_IB_PITCH: u32 = 0xDEAD_BEEF;
const POLL_STEP_US: u32 = 2;

/// amdgpu_jpeg_dec_ring_test_ib: the IB's pitch write must land once its fence passed.
pub fn test_ib<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, timeout_us: u32) -> Result<()> {
    let mut words = [0u32; TEST_IB_DWORDS];
    words[0] = packetj(JPEG_PITCH_INTERNAL_OFFSET, 0, 0, PACKETJ_TYPE0);
    words[1] = TEST_IB_PITCH;
    for pair in words[2..].chunks_mut(2) {
        pair[0] = packetj(0, 0, 0, PACKETJ_TYPE6);
    }

    let ib = s.alloc_ib(TEST_IB_DWORDS as u32)?;
    let job = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: TEST_IB_DWORDS as u32, flags: 0 });
    let scheduled =
        crate::submit::ib::write_ib(hw, &ib, &words).and_then(|()| crate::submit::ib::schedule(hw, &mut s.jpeg, &job));
    let seq = match scheduled {
        Ok(seq) => seq,
        Err(error) => {
            s.ib_pool.release(&ib);
            return Err(error);
        }
    };
    s.ib_pool.retire(&ib, RING_JPEG, seq);
    s.jpeg.fence.wait_polling(hw, seq, timeout_us, POLL_STEP_US)?;

    for _ in 0..USEC_TIMEOUT {
        if rreg(hw, vcn::UVD_JPEG_PITCH, INSTANCE)? == TEST_IB_PITCH {
            return Ok(());
        }
        hw.delay_us(1);
    }
    Err(Error::TimedOut)
}

/// amdgpu_jpeg_dec_ring_test_ring: the ring writes 0xABADCAFE into UVD_JPEG_PITCH.
pub fn ring_test<H: Hardware + GpuMemory>(hw: &mut H, ring: &mut Ring) -> Result<()> {
    ring.alloc(3)?;
    wreg(hw, vcn::UVD_JPEG_PITCH, INSTANCE, PITCH_BEFORE)?;
    rreg(hw, vcn::UVD_JPEG_PITCH, INSTANCE)?;

    ring.write(packet0(JPEG_PITCH_INTERNAL_OFFSET, 0));
    ring.write(PITCH_AFTER);
    ring.commit(hw)?;

    for _ in 0..USEC_TIMEOUT {
        if rreg(hw, vcn::UVD_JPEG_PITCH, INSTANCE)? == PITCH_AFTER {
            return Ok(());
        }
        hw.delay_us(1);
    }

    Err(Error::TimedOut)
}

impl<C: JpegContext> IpBlock<C> for Jpeg4 {
    fn block_type(&self) -> BlockType {
        BlockType::Jpeg
    }

    fn name(&self) -> &'static str {
        "jpeg_v4_0"
    }

    /// One instance, one ring; present when VCN instance 0 is not harvested.
    fn early_init(&mut self, hw: &mut C) -> Result<()> {
        self.present = crate::firmware::catalog::vcn_fw_instances(hw.ip_map())[0];
        self.dpm_enabled = hw.jpeg_dpm_enabled();
        Ok(())
    }

    /// The decode ring on MMHUB with its doorbell.
    fn sw_init(&mut self, hw: &mut C) -> Result<()> {
        if !self.present {
            return Ok(());
        }

        let mut regs = super::gfx11::hub_flush_regs(hw, &super::vmhub::MMHUB_REGS)?;
        let distance = super::vmhub::MMHUB_REGS.eng_distance();
        regs.use_semaphore = true;
        regs.inv_eng_req += distance * JPEG_INV_ENG;
        regs.inv_eng_ack += distance * JPEG_INV_ENG;
        regs.inv_eng_sem += distance * JPEG_INV_ENG;

        hw.with_submit(|hw, s| {
            let place = RingPlace { me: 0, pipe: 0, queue: 0, instance: 0, doorbell_index: Some(RING_DOORBELL) };
            s.jpeg.init(hw, &mut s.wb, "jpeg_dec", place, DEFAULT_HW_SUBMISSION)?;
            s.jpeg.regs = regs;
            s.jpeg.vm_hub = MMHUB;
            s.jpeg.vm_inv_eng = JPEG_INV_ENG;
            Ok(())
        })
    }

    fn sw_fini(&mut self, hw: &mut C) -> Result<()> {
        hw.with_submit(|_, s| s.jpeg.fini(&mut s.wb));
        Ok(())
    }

    /// jpeg_v4_0_hw_init without the ring test: doorbell range of instance 0 and the
    /// decode doorbell range. The doorbell itself is programmed at start.
    fn hw_init(&mut self, hw: &mut C) -> Result<()> {
        if !self.present {
            return Ok(());
        }

        self.gb_addr_config = hw.read(gc::GB_ADDR_CONFIG)?;
        vcn_doorbell_range(hw, 0, Some(doorbell_range_base(0)))
    }

    /// jpeg_v4_0_hw_fini: gate when ungated and the ring still reports status.
    fn hw_fini(&mut self, hw: &mut C) -> Result<()> {
        if self.present && self.ungated && rreg(hw, vcn::UVD_JRBC_STATUS, INSTANCE)? != 0 {
            let mut power = |hw: &mut C, on: bool| hw.set_jpeg_power(on);
            self.stop(hw, &mut power)?;
            self.ungated = false;
        }
        let gated = !self.ungated;
        hw.with_submit(|_, s| {
            s.set_ready(RING_JPEG, false);
            s.set_power_gated(RING_JPEG, gated);
        });
        Ok(())
    }

    fn suspend(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_fini(self, hw)
    }

    fn resume(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_init(self, hw)
    }
}

/// jpeg_v4_0_dec_ring_get_rptr.
fn get_rptr(_ring: &Ring, hw: &mut dyn RingHardware) -> Result<u64> {
    Ok(rreg(hw, vcn::UVD_JRBC_RB_RPTR, INSTANCE)? as u64)
}

/// jpeg_v4_0_dec_ring_get_wptr.
fn get_wptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<u64> {
    match ring.place.doorbell_index {
        Some(_) => Ok(read_vram32(hw, ring.wptr_vram)? as u64),
        None => Ok(rreg(hw, vcn::UVD_JRBC_RB_WPTR, INSTANCE)? as u64),
    }
}

/// jpeg_v4_0_dec_ring_set_wptr.
fn set_wptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<()> {
    let wptr = ring.wptr as u32;
    match ring.place.doorbell_index {
        Some(index) => {
            write_vram32(hw, ring.wptr_vram, wptr)?;
            super::soc21::flush_hdp(hw)?;
            hw.write_doorbell32(index, wptr)
        }
        None => wreg(hw, vcn::UVD_JRBC_RB_WPTR, INSTANCE, wptr),
    }
}

/// jpeg_v2_0_dec_ring_nop: TYPE6 pairs.
fn insert_nop(ring: &mut Ring, count: u32) {
    for _ in 0..count / 2 {
        ring.write(packetj(0, 0, 0, PACKETJ_TYPE6));
        ring.write(0);
    }
}

/// jpeg_v2_0_dec_ring_insert_start.
fn insert_start(ring: &mut Ring) {
    ring.write(packetj(JRBC_EXTERNAL_REG_INTERNAL_OFFSET, 0, 0, PACKETJ_TYPE0));
    ring.write(EXTERNAL_REG_SELECT);
    ring.write(packetj(JRBC_DEC_EXTERNAL_REG_WRITE_ADDR, 0, 0, PACKETJ_TYPE0));
    ring.write(START_TRAP);
}

/// jpeg_v2_0_dec_ring_insert_end.
fn insert_end(ring: &mut Ring) {
    ring.write(packetj(JRBC_EXTERNAL_REG_INTERNAL_OFFSET, 0, 0, PACKETJ_TYPE0));
    ring.write(EXTERNAL_REG_SELECT);
    ring.write(packetj(JRBC_DEC_EXTERNAL_REG_WRITE_ADDR, 0, 0, PACKETJ_TYPE0));
    ring.write(END_TRAP);
}

/// jpeg_v2_0_dec_ring_emit_fence: 32-bit sequence through GPCOM, then a trap.
fn emit_fence(ring: &mut Ring, address: u64, seq: u64, _flags: u32) {
    let type0 = |reg: u32| packetj(reg, 0, 0, PACKETJ_TYPE0);

    ring.write(type0(JPEG_GPCOM_DATA0_INTERNAL_OFFSET));
    ring.write(seq as u32);
    ring.write(type0(JPEG_GPCOM_DATA1_INTERNAL_OFFSET));
    ring.write(seq as u32);
    ring.write(type0(LMI_JRBC_RB_MEM_WR_64BIT_BAR_LOW_INTERNAL_OFFSET));
    ring.write(address as u32);
    ring.write(type0(LMI_JRBC_RB_MEM_WR_64BIT_BAR_HIGH_INTERNAL_OFFSET));
    ring.write((address >> 32) as u32);
    ring.write(type0(JPEG_GPCOM_CMD_INTERNAL_OFFSET));
    ring.write(GPCOM_FENCE);
    ring.write(packetj(JPEG_GPCOM_CMD_INTERNAL_OFFSET, 0, PACKETJ_CONDITION_CHECK0, PACKETJ_TYPE4));
    ring.write(0);
    ring.write(type0(JRBC_EXTERNAL_REG_INTERNAL_OFFSET));
    ring.write(FENCE_EXTERNAL_REG);
    ring.write(type0(JRBC_DEC_EXTERNAL_REG_WRITE_ADDR));
    ring.write(0x1);
    ring.write(packetj(0, 0, 0, PACKETJ_TYPE7));
    ring.write(0);
}

/// jpeg_v2_0_dec_ring_emit_ib; the JPEG 4.0 ring parses CS, so the IB VMID register
/// takes 0.
fn emit_ib(ring: &mut Ring, ib: &IbRef, vmid: u32) {
    let type0 = |reg: u32| packetj(reg, 0, 0, PACKETJ_TYPE0);
    let vmids = vmid | (vmid << 4) | (vmid << 8);

    ring.write(type0(JPEG_IH_CTRL_INTERNAL_OFFSET));
    ring.write(vcn::jpeg_ih_ctrl::IH_VMID.set(0, vmid));
    ring.write(type0(LMI_JRBC_IB_VMID_INTERNAL_OFFSET));
    ring.write(0);
    ring.write(type0(LMI_JPEG_VMID_INTERNAL_OFFSET));
    ring.write(vmids);
    ring.write(type0(LMI_JRBC_IB_64BIT_BAR_LOW_INTERNAL_OFFSET));
    ring.write(ib.gpu_address as u32);
    ring.write(type0(LMI_JRBC_IB_64BIT_BAR_HIGH_INTERNAL_OFFSET));
    ring.write((ib.gpu_address >> 32) as u32);
    ring.write(type0(JRBC_IB_SIZE_INTERNAL_OFFSET));
    ring.write(ib.length_dw);
    let ring_address = ring.gpu_addr;
    ring.write(type0(LMI_JRBC_RB_MEM_RD_64BIT_BAR_LOW_INTERNAL_OFFSET));
    ring.write(ring_address as u32);
    ring.write(type0(LMI_JRBC_RB_MEM_RD_64BIT_BAR_HIGH_INTERNAL_OFFSET));
    ring.write((ring_address >> 32) as u32);
    ring.write(packetj(0, 0, PACKETJ_CONDITION_CHECK0, PACKETJ_TYPE2));
    ring.write(0);
    ring.write(type0(JRBC_RB_COND_RD_TIMER_INTERNAL_OFFSET));
    ring.write(COND_RD_TIMER);
    ring.write(type0(JRBC_RB_REF_DATA_INTERNAL_OFFSET));
    ring.write(RB_REF_DATA_IB_DONE);
    ring.write(packetj(JRBC_STATUS_INTERNAL_OFFSET, 0, PACKETJ_CONDITION_CHECK3, PACKETJ_TYPE3));
    ring.write(RB_REF_DATA_IB_DONE);
}

/// jpeg_v2_0_dec_ring_emit_reg_wait.
fn emit_reg_wait(ring: &mut Ring, reg: u32, value: u32, mask: u32) {
    let offset = reg << 2;

    ring.write(packetj(JRBC_RB_COND_RD_TIMER_INTERNAL_OFFSET, 0, 0, PACKETJ_TYPE0));
    ring.write(COND_RD_TIMER);
    ring.write(packetj(JRBC_RB_REF_DATA_INTERNAL_OFFSET, 0, 0, PACKETJ_TYPE0));
    ring.write(value);
    ring.write(packetj(JRBC_EXTERNAL_REG_INTERNAL_OFFSET, 0, 0, PACKETJ_TYPE0));
    if DIRECT_WINDOW.contains(&offset) {
        ring.write(0);
        ring.write(packetj(offset >> 2, 0, 0, PACKETJ_TYPE3));
    } else {
        ring.write(offset);
        ring.write(packetj(JRBC_DEC_EXTERNAL_REG_WRITE_ADDR, 0, 0, PACKETJ_TYPE3));
    }
    ring.write(mask);
}

/// jpeg_v2_0_dec_ring_emit_wreg.
fn emit_wreg(ring: &mut Ring, reg: u32, value: u32) {
    let offset = reg << 2;

    ring.write(packetj(JRBC_EXTERNAL_REG_INTERNAL_OFFSET, 0, 0, PACKETJ_TYPE0));
    if DIRECT_WINDOW.contains(&offset) {
        ring.write(0);
        ring.write(packetj(offset >> 2, 0, 0, PACKETJ_TYPE0));
    } else {
        ring.write(offset);
        ring.write(packetj(JRBC_DEC_EXTERNAL_REG_WRITE_ADDR, 0, 0, PACKETJ_TYPE0));
    }
    ring.write(value);
}

/// amdgpu_ring_emit_reg_write_reg_wait_helper.
fn emit_reg_write_reg_wait(ring: &mut Ring, reg0: u32, reg1: u32, reference: u32, mask: u32) {
    emit_wreg(ring, reg0, reference);
    emit_reg_wait(ring, reg1, mask, mask);
}

/// jpeg_v2_0_dec_ring_emit_vm_flush.
fn emit_vm_flush(ring: &mut Ring, vmid: u32, pd_address: u64) {
    super::gfx11_rings::emit_flush_gpu_tlb(ring, vmid, pd_address, emit_wreg, emit_reg_wait, emit_reg_write_reg_wait);
    let regs = ring.regs;
    emit_reg_wait(ring, regs.ctx0_ptb_lo + vmid * regs.ctx_addr_distance, pd_address as u32, 0xFFFF_FFFF);
}

/// amdgpu_ring_generic_pad_ib with the ring's nop, which JPEG 4.0 leaves at 0.
pub fn pad_ib(ib: &mut [u32], length: usize) -> usize {
    crate::submit::ring::pad_ib_with(ib, length, 0)
}

const FLUSH_GPU_TLB_NUM_WREG: u32 = 6;
const FLUSH_GPU_TLB_NUM_REG_WAIT: u32 = 3;

/// jpeg_v4_0_dec_ring_vm_funcs.
pub static JPEG_FUNCS: RingFuncs = RingFuncs {
    ring_type: RingType::VcnJpeg,
    align_mask: 0xf,
    nop: 0,
    support_64bit_ptrs: false,
    emit_frame_size: FLUSH_GPU_TLB_NUM_WREG * 6 + FLUSH_GPU_TLB_NUM_REG_WAIT * 8 + 8 + 18 + 18 + 8 + 16,
    emit_ib_size: 22,
    get_rptr,
    get_wptr,
    set_wptr,
    emit_ib,
    emit_fence,
    insert_nop,
    emit_hdp_flush: None,
    emit_vm_flush: Some(emit_vm_flush),
    emit_pipeline_sync: None,
    emit_wreg: Some(emit_wreg),
    emit_reg_wait: Some(emit_reg_wait),
    emit_mem_sync: None,
    insert_start: Some(insert_start),
    insert_end: Some(insert_end),
    pad_ib,
    secure_submission_supported: false,
};
