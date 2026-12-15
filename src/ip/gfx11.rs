//! Module: slate_xtx::ip::gfx11
//! Purpose: the GFX 11 block on PSP-loaded firmware: RLC autoload wait, RS64 program
//! counters, GFXHUB, golden and constant registers, clear state, kernel gfx and compute
//! queues through MES, ring tests, fault and EOP interrupts, and clock gating.
//! Created: 2026-12-09
//! Ported from: gfx_v11_0.c (sw_init, hw_init, cp_resume, mqd_init, rlc, gating, irq)
//! and amdgpu_gfx.c (queue acquire, enable_kcq and kgq, MES variants), 7.4-rc6.
//! Architecture: rings and MES state live in SubmitState; GmcContext's hub config
//! feeds the GFXHUB; firmware facts come from the PSP's catalog through GfxContext.

use super::gfx11_data::{CLEANER_SHADER, CLEAR_STATE_EXTENTS};
use super::gfx11_rings::{self, kiq_map_queues, kiq_set_resources, MAP_QUEUES_SIZE, SET_RESOURCES_SIZE};
use super::mes11;
use super::pm4::*;
use super::soc21::{cg, flush_hdp, gc_doorbell_init, grbm_select, hdp_flush_registers};
use super::vmhub::{self, HubRegs, GFXHUB_REGS};
use super::Hardware;
use crate::device::discovery::{GcInfo, GC_HWID};
use crate::device::ip::{BlockType, GatingState, IpBlock, LifecycleHooks};
use crate::error::{Error, Result};
use crate::regs::gc_11_0_0 as gc;
use crate::regs::{resolve, Field, Reg};
use crate::submit::ring::{MqdProps, Ring, RingPlace, RingRegs, RingType, DEFAULT_HW_SUBMISSION};
use crate::submit::state::{SubmitState, NUM_COMPUTE_RINGS, RING_COMPUTE0, RING_GFX0, RING_KIQ};
use crate::submit::{write_vram32, GpuMemory};

/// adev->usec_timeout.
pub const USEC_TIMEOUT: u32 = 100_000;

/// The GFXHUB is hub index 0, the MMHUB index 8 (AMDGPU_GFXHUB(0), AMDGPU_MMHUB0(0)).
pub const GFXHUB: u32 = 0;
pub const MMHUB: u32 = 8;

/// GFX11_MEC_HPD_SIZE: the EOP buffer each compute queue takes.
pub const MEC_HPD_SIZE: u64 = 2048;

/// gfx_v11_0_get_gfx_shadow_info: the shadow and firmware work area (CSA) a gfx user
/// queue supplies, and the EOP buffer of a compute user queue, with their alignments.
pub const USERQ_SHADOW_SIZE: u64 = 73728;
pub const USERQ_SHADOW_ALIGNMENT: u64 = 256;
pub const USERQ_CSA_SIZE: u64 = 484;
pub const USERQ_CSA_ALIGNMENT: u64 = 256;
pub const USERQ_EOP_SIZE: u64 = MEC_HPD_SIZE;
pub const USERQ_EOP_ALIGNMENT: u64 = 256;

/// enum amdgpu_gfx_pipe_priority and the AMDGPU_GFX_QUEUE_PRIORITY range.
pub const PIPE_PRIO_NORMAL: u32 = 1;
pub const PIPE_PRIO_HIGH: u32 = 2;
pub const QUEUE_PRIORITY_MINIMUM: u32 = 0;
pub const QUEUE_PRIORITY_MAXIMUM: u32 = 15;
const PAGE_BYTES: u64 = 4096;

/// Doorbells (AMDGPU_NAVI10_DOORBELL_*): 64-bit indices, doubled for dword offsets.
pub const DOORBELL_KIQ: u32 = 0x000;
pub const DOORBELL_MEC_RING0: u32 = 0x003;
pub const DOORBELL_USERQUEUE_END: u32 = 0x08A;
pub const DOORBELL_GFX_RING0: u32 = 0x08B;
pub const DOORBELL_GFX_USERQUEUE_END: u32 = 0x0FF;

/// Queue shape on GC 11.0.0 with RS64: one ME pipe with two queues, one MEC with four
/// pipes of four queues; amdgpu keeps one kernel gfx queue and eight compute queues.
pub const NUM_PIPE_PER_ME: u32 = 1;
pub const NUM_QUEUE_PER_ME_PIPE: u32 = 2;
pub const NUM_PIPE_PER_MEC: u32 = 4;
pub const NUM_QUEUE_PER_MEC_PIPE: u32 = 4;

/// gfx_v11_0_gpu_early_init for GC 11.0.0.
const MAX_HW_CONTEXTS: u32 = 8;

/// gmc_v11_0 apertures SH_MEM_BASES points at for VMIDs 1-15.
const SHARED_APERTURE_START: u64 = 0x2000_0000_0000_0000;
const PRIVATE_APERTURE_START: u64 = 0x1000_0000_0000_0000;
const APERTURE_BASE_SHIFT: u32 = 48;

/// DEFAULT_SH_MEM_CONFIG: 64-bit addressing, unaligned mode, instruction prefetch 3.
const SH_MEM_ADDRESS_MODE_64: u32 = 0;
const SH_MEM_ALIGNMENT_MODE_UNALIGNED: u32 = 3;
const SH_MEM_INITIAL_INST_PREFETCH: u32 = 3;
/// KFD VMIDs (8-15) get LDS and scratch apertures at 0x6000'0001 and 0x6000'0002.
const FIRST_KFD_VMID: u32 = 8;
const NUM_VMID: u32 = 16;
const LDS_APP_BASE: u32 = 0x1;
const SCRATCH_APP_BASE: u32 = 0x2;
const GRBM_READ_TIMEOUT: u32 = 0xff;

/// The CP's cleaner shader needs these firmware versions on GC 11.0.0.
const CLEANER_ME_VERSION: u32 = 2280;
const CLEANER_PFP_VERSION: u32 = 2370;
const CLEANER_MEC_VERSION: u32 = 2450;
const CLEANER_MES_VERSION: u32 = 99;

/// golden_settings_gc_11_0: TCP_CNTL bit 29.
const TCP_CNTL_GOLDEN_MASK: u32 = 0x2000_0000;
const TCP_CNTL_GOLDEN_VALUE: u32 = 0x2000_0000;

/// Interrupt sources (SOC21 IH clients and GFX 11 source ids).
pub const IH_CLIENT_GRBM_CP: u32 = 0x14;
pub const SRC_CP_EOP: u32 = 181;
pub const SRC_CP_BAD_OPCODE: u32 = 183;
pub const SRC_CP_PRIV_REG_FAULT: u32 = 184;
pub const SRC_CP_PRIV_INSTR_FAULT: u32 = 185;

/// RLC SPM VMID starts at 0xf (no VMID).
const SPM_VMID_NONE: u32 = 0xf;
/// RLC safe mode request message 1 with the command bit.
const SAFE_MODE_MESSAGE: u32 = 1;

/// Clock gating values gfx_v11_0_update_coarse_grain_clock_gating programs.
const CGCG_IDLE_THRESHOLD: u32 = 0x36;
const CGLS_REP_COMPANSAT_DELAY: u32 = 0xF;
const POLL_FREQUENCY: u32 = 0x0100;
const IDLE_POLL_COUNT: u32 = 0x0090;

/// HDP flush done bits of the CP: CP0 for gfx pipes, CP2 for compute, CP9 for the KIQ.
const HDP_FLUSH_CP0: u32 = 1 << 0;
const HDP_FLUSH_CP2: u32 = 1 << 2;
const HDP_FLUSH_CP9: u32 = 1 << 9;

/// VM invalidation engines amdgpu_gmc_allocate_vm_inv_eng hands out on the GFXHUB:
/// 0x1FFF3 without engine 5 (MES), in ring registration order.
const GFX_INV_ENG: u32 = 0;
const COMPUTE_INV_ENG: [u32; NUM_COMPUTE_RINGS] = [1, 4, 6, 7, 8, 9, 10, 11];
const KIQ_INV_ENG: u32 = 14;

/// Firmware facts GFX needs from the PSP catalog.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpFirmware {
    /// ucode_start_addr_lo and _hi of the RS64 PFP, ME and MEC images.
    pub pfp_start: (u32, u32),
    pub me_start: (u32, u32),
    pub mec_start: (u32, u32),
    pub pfp_version: u32,
    pub me_version: u32,
    pub mec_version: u32,
    pub mes_version: u32,
}

/// What GFX needs from the device.
pub trait GfxContext: Hardware + GpuMemory + LifecycleHooks {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R;
    fn gc_info(&self) -> Option<GcInfo>;
    fn cp_firmware(&mut self) -> Result<CpFirmware>;
    /// adev->cg_flags and pg_flags from the COMMON block.
    fn gating_flags(&self) -> (u64, u32);
    /// amdgpu_gfx_off_ctrl through the SMU; without power management it does nothing.
    fn gfx_off(&mut self, _allow: bool) {}
    /// True on resume and after a reset, when queues restart instead of starting.
    fn restarting(&self) -> bool {
        false
    }
}

/// adev->gfx.config: the parts the driver programs from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GfxConfig {
    pub gc: GcInfo,
    pub gb_addr_config: u32,
    pub backend_enable_mask: u32,
    pub num_rbs: u32,
    pub tcc_disabled_mask: u32,
    pub ta_cntl2_truncate_coord_mode: u32,
    pub cu_bitmap: [[u32; 4]; 4],
    pub active_cu_number: u32,
    pub gds_compute_max_wave_id: u32,
}

/// Bring-up aid: the gfx_v11_0_hw_init step running now, an index into HW_INIT_STEPS,
/// so a probe failure can name where GFX stopped.
pub static HW_INIT_STEP: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
pub const HW_INIT_STEPS: [&str; 17] = ["start", "rlc autoload", "gb_addr_config", "rs64 config", "gfxhub enable", "golden/constants/doorbell/spm", "rlc resume", "cp enable", "kiq hw_init", "init queues", "enable kcq", "enable kgq", "cp gfx start", "gfx ring test", "compute ring test", "interrupts", "done"];

fn step(index: u32) {
    HW_INIT_STEP.store(index, core::sync::atomic::Ordering::Relaxed);
}


/// The GFX 11 block's own state; rings are in SubmitState.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gfx11 {
    pub config: GfxConfig,
    pub firmware: CpFirmware,
    pub csb_vram: u64,
    pub csb_gpu: u64,
    pub csb_dwords: u32,
    pub hpd_eop_gpu: u64,
    pub cleaner_shader_vram: Option<u64>,
    pub cleaner_shader_gpu: u64,
    pub cg_flags: u64,
    pub is_poweron: bool,
    pub fault_interrupts: bool,
}

/// One kernel compute queue: (pipe, queue), spread across pipes first
/// (amdgpu_gfx_compute_queue_acquire with the multipipe policy).
pub fn compute_queue(index: u32) -> (u32, u32) {
    (index % NUM_PIPE_PER_MEC, (index / NUM_PIPE_PER_MEC) % NUM_QUEUE_PER_MEC_PIPE)
}

/// The registers a ring's VM flush uses on one hub, with its invalidation engine.
pub fn hub_flush_regs<H: Hardware + ?Sized>(hw: &H, hub: &HubRegs) -> Result<RingRegs> {
    let at = |reg: Reg| resolve(hw.ip_map(), reg, 0).map_err(|_| Error::NoDevice);

    Ok(RingRegs {
        ctx0_ptb_lo: at(hub.ctx0_base_lo)?,
        ctx0_ptb_hi: at(hub.ctx0_base_hi)?,
        ctx_addr_distance: hub.ctx_addr_distance(),
        inv_eng_req: at(hub.eng0_req)?,
        inv_eng_ack: at(hub.eng0_ack)?,
        inv_eng_sem: at(hub.eng0_sem)?,
        ..RingRegs::EMPTY
    })
}

/// Per-ring registers once the invalidation engine is known.
fn ring_regs<H: Hardware>(hw: &H, eng: u32, hdp_mask: u32, hdp_engine: u32) -> Result<RingRegs> {
    let mut regs = hub_flush_regs(hw, &GFXHUB_REGS)?;
    let (flush_req, flush_done) = hdp_flush_registers(hw)?;
    let distance = GFXHUB_REGS.eng_distance();

    regs.inv_eng_req += distance * eng;
    regs.inv_eng_ack += distance * eng;
    regs.inv_eng_sem += distance * eng;
    regs.hdp_flush_req = flush_req;
    regs.hdp_flush_done = flush_done;
    regs.hdp_ref_mask = hdp_mask;
    regs.hdp_engine = hdp_engine;
    regs.scratch = hw.reg_offset(gc::SCRATCH_REG0, 0)?;
    regs.cpc_int_status = hw.reg_offset(gc::CPC_INT_STATUS, 0)?;
    // GDS_COMPUTE_MAX_WAVE_ID goes in SET_CONFIG_REG by its raw header offset.
    regs.gds_max_wave_id_reg = gc::GDS_COMPUTE_MAX_WAVE_ID.offset;
    Ok(regs)
}

/// gfx_v11_0_ring_test_ring: a scratch register write through the ring.
pub fn ring_test<H: Hardware + GpuMemory>(hw: &mut H, ring: &mut Ring) -> Result<()> {
    ring_test_pattern(hw, ring, 0xDEAD_BEEF)
}

fn ring_test_pattern<H: Hardware + GpuMemory>(hw: &mut H, ring: &mut Ring, after: u32) -> Result<()> {
    const BEFORE: u32 = 0xCAFE_DEAD;
    let scratch = ring.regs.scratch;

    hw.write_dword(scratch, BEFORE)?;
    ring.alloc(5)?;

    if ring.funcs.ring_type == RingType::Kiq {
        gfx11_rings::emit_wreg(ring, scratch, after);
    } else {
        ring.write(packet3(SET_UCONFIG_REG, 1));
        ring.write(scratch - SET_UCONFIG_REG_START);
        ring.write(after);
    }
    ring.commit(hw)?;

    for _ in 0..USEC_TIMEOUT {
        if hw.read_dword(scratch)? == after {
            return Ok(());
        }
        hw.delay_us(1);
    }

    Err(Error::TimedOut)
}

/// amdgpu_gfx_create_bitmask.
fn bitmask(bits: u32) -> u32 {
    if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    }
}

/// soc15_program_register_sequence for one golden entry.
fn golden<H: Hardware + ?Sized>(hw: &mut H, reg: Reg, and_mask: u32, or_mask: u32) -> Result<()> {
    let value = if and_mask == u32::MAX { or_mask } else { (hw.read(reg)? & !and_mask) | (or_mask & and_mask) };
    hw.write(reg, value)
}

/// Read-modify-write that skips unchanged writes.
fn update<H: Hardware + ?Sized>(hw: &mut H, reg: Reg, change: impl FnOnce(u32) -> u32) -> Result<()> {
    let old = hw.read(reg)?;
    let new = change(old);
    if new != old {
        hw.write(reg, new)?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CpStart {
    Boot,
    PowerResume,
    EngineRestart,
}

/// A transport error is never evidence that a queue reset completed.
pub(crate) enum QueueRecovery {
    Ready,
    Stalled(Error),
}

impl Gfx11 {
    pub const EMPTY: Gfx11 = Gfx11 {
        config: GfxConfig {
            gc: GcInfo {
                max_shader_engines: 0,
                max_cu_per_sh: 0,
                max_sh_per_se: 0,
                max_backends_per_se: 0,
                max_texture_channel_caches: 0,
                max_gprs: 0,
                wave_front_size: 0,
                max_waves_per_simd: 0,
                max_scratch_slots_per_cu: 0,
                lds_size: 0,
                num_sc_per_sh: 0,
                num_packer_per_sc: 0,
            },
            gb_addr_config: 0,
            backend_enable_mask: 0,
            num_rbs: 0,
            tcc_disabled_mask: 0,
            ta_cntl2_truncate_coord_mode: 0,
            cu_bitmap: [[0; 4]; 4],
            active_cu_number: 0,
            gds_compute_max_wave_id: 0,
        },
        firmware: CpFirmware {
            pfp_start: (0, 0),
            me_start: (0, 0),
            mec_start: (0, 0),
            pfp_version: 0,
            me_version: 0,
            mec_version: 0,
            mes_version: 0,
        },
        csb_vram: 0,
        csb_gpu: 0,
        csb_dwords: 0,
        hpd_eop_gpu: 0,
        cleaner_shader_vram: None,
        cleaner_shader_gpu: 0,
        cg_flags: 0,
        is_poweron: false,
        fault_interrupts: false,
    };

    /// gfx_v11_0_select_se_sh: 0xffffffff broadcasts.
    pub fn select_se_sh<H: Hardware + ?Sized>(hw: &mut H, se: u32, sh: u32, instance: u32) -> Result<()> {
        use gc::grbm_gfx_index as index;
        let mut data = if instance == u32::MAX {
            index::INSTANCE_BROADCAST_WRITES.set(0, 1)
        } else {
            index::INSTANCE_INDEX.set(0, instance)
        };
        data = if se == u32::MAX { index::SE_BROADCAST_WRITES.set(data, 1) } else { index::SE_INDEX.set(data, se) };
        data = if sh == u32::MAX { index::SA_BROADCAST_WRITES.set(data, 1) } else { index::SA_INDEX.set(data, sh) };
        hw.write(gc::GRBM_GFX_INDEX, data)
    }

    fn sa_active_bitmap<H: Hardware + ?Sized>(&self, hw: &mut H) -> Result<u32> {
        let disabled = gc::cc_gc_sa_unit_disable::SA_DISABLE.get(hw.read(gc::CC_GC_SA_UNIT_DISABLE)?);
        let user = gc::gc_user_sa_unit_disable::SA_DISABLE.get(hw.read(gc::GC_USER_SA_UNIT_DISABLE)?);
        let gc = self.config.gc;
        Ok(bitmask(gc.max_sh_per_se * gc.max_shader_engines) & !(disabled | user))
    }

    fn rb_active_bitmap<H: Hardware + ?Sized>(&self, hw: &mut H) -> Result<u32> {
        let disabled = gc::cc_rb_backend_disable::BACKEND_DISABLE.get(hw.read(gc::CC_RB_BACKEND_DISABLE)?);
        let user = gc::gc_user_rb_backend_disable::BACKEND_DISABLE.get(hw.read(gc::GC_USER_RB_BACKEND_DISABLE)?);
        let gc = self.config.gc;
        Ok(bitmask(gc.max_backends_per_se * gc.max_shader_engines) & !(disabled | user))
    }

    /// gfx_v11_0_setup_rb.
    fn setup_rb<H: Hardware + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        let sa = self.sa_active_bitmap(hw)?;
        let global = self.rb_active_bitmap(hw)?;
        let gc = self.config.gc;
        let max_sa = gc.max_shader_engines * gc.max_sh_per_se;
        let width = gc.max_backends_per_se.checked_div(gc.max_sh_per_se).unwrap_or(0);
        let per_sa = bitmask(width);
        let mut active = 0;

        for index in 0..max_sa {
            if sa & (1 << index) != 0 {
                active |= per_sa.checked_shl(index * width).unwrap_or(0);
            }
        }

        active &= global;
        self.config.backend_enable_mask = active;
        self.config.num_rbs = active.count_ones();
        Ok(())
    }

    /// gfx_v11_0_get_cu_info: two CUs per active WGP in every active shader array.
    fn get_cu_info<H: Hardware + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        let gc = self.config.gc;
        let sa = self.sa_active_bitmap(hw)?;
        let mut active = 0;

        for se in 0..gc.max_shader_engines {
            for sh in 0..gc.max_sh_per_se {
                if (sa >> (se * gc.max_sh_per_se + sh)) & 1 == 0 {
                    continue;
                }

                Self::select_se_sh(hw, se, sh, u32::MAX)?;
                let inactive = hw.read(gc::CC_GC_SHADER_ARRAY_CONFIG)? | hw.read(gc::GC_USER_SHADER_ARRAY_CONFIG)?;
                let inactive_wgps = gc::cc_gc_shader_array_config::INACTIVE_WGPS.get(inactive);
                let wgps = !inactive_wgps & bitmask(gc.max_cu_per_sh >> 1);
                let mut cus = 0u32;
                for wgp in 0..16 {
                    if wgps & (1 << wgp) != 0 {
                        cus |= 3 << (2 * wgp);
                    }
                }

                if se < 8 && sh < 2 {
                    self.config.cu_bitmap[(se % 4) as usize][(sh + (se / 4) * 2) as usize] = cus;
                }
                active += (cus & bitmask(gc.max_cu_per_sh)).count_ones();
            }
        }

        Self::select_se_sh(hw, u32::MAX, u32::MAX, u32::MAX)?;
        self.config.active_cu_number = active;
        Ok(())
    }

    /// gfx_v11_0_constants_init.
    fn constants_init<H: Hardware + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        update(hw, gc::GRBM_CNTL, |v| gc::grbm_cntl::READ_TIMEOUT.set(v, GRBM_READ_TIMEOUT))?;
        self.setup_rb(hw)?;
        self.get_cu_info(hw)?;

        let tcc = hw.read(gc::CGTS_TCC_DISABLE)? | hw.read(gc::CGTS_USER_TCC_DISABLE)?;
        self.config.tcc_disabled_mask =
            gc::cgts_tcc_disable::TCC_DISABLE.get(tcc) | (gc::cgts_tcc_disable::HI_TCC_DISABLE.get(tcc) << 16);
        self.config.ta_cntl2_truncate_coord_mode = gc::ta_cntl2::TRUNCATE_COORD_MODE.get(hw.read(gc::TA_CNTL2)?);

        self.restore_gfx_vmids(hw)
    }

    /// Programs GFX/compute VMID apertures and occlusion routing (reused after SOFT_RESET_GFX).
    fn restore_gfx_vmids<H: Hardware + ?Sized>(&self, hw: &mut H) -> Result<()> {
        // One gfx pipe: all occlusion counters go to pipe 0.
        let counter = if NUM_PIPE_PER_ME > 1 { 0 } else { 1 };
        update(hw, gc::DB_RING_CONTROL, |v| gc::db_ring_control::COUNTER_CONTROL.set(v, counter))?;

        let sh_mem_config = default_sh_mem_config();
        for vmid in 0..FIRST_KFD_VMID {
            grbm_select(hw, 0, 0, 0, vmid)?;
            hw.write(gc::SH_MEM_CONFIG, sh_mem_config)?;
            if vmid != 0 {
                let mut bases =
                    gc::sh_mem_bases::PRIVATE_BASE.set(0, (PRIVATE_APERTURE_START >> APERTURE_BASE_SHIFT) as u32);
                bases = gc::sh_mem_bases::SHARED_BASE.set(bases, (SHARED_APERTURE_START >> APERTURE_BASE_SHIFT) as u32);
                hw.write(gc::SH_MEM_BASES, bases)?;
            }
        }
        grbm_select(hw, 0, 0, 0, 0)?;

        self.init_compute_vmid(hw)?;
        Self::init_gds_vmid(hw)
    }

    /// gfx_v11_0_init_compute_vmid: KFD VMIDs get LDS and scratch apertures and traps.
    fn init_compute_vmid<H: Hardware + ?Sized>(&self, hw: &mut H) -> Result<()> {
        let bases = gc::sh_mem_bases::SHARED_BASE.set(0, LDS_APP_BASE) | SCRATCH_APP_BASE;

        for vmid in FIRST_KFD_VMID..NUM_VMID {
            grbm_select(hw, 0, 0, 0, vmid)?;
            hw.write(gc::SH_MEM_CONFIG, default_sh_mem_config())?;
            hw.write(gc::SH_MEM_BASES, bases)?;
            update(hw, gc::SPI_GDBG_PER_VMID_CNTL, |v| gc::spi_gdbg_per_vmid_cntl::TRAP_EN.set(v, 1))?;
        }
        grbm_select(hw, 0, 0, 0, 0)?;

        for vmid in FIRST_KFD_VMID..NUM_VMID {
            Self::clear_gds_vmid(hw, vmid)?;
        }
        Ok(())
    }

    fn clear_gds_vmid<H: Hardware + ?Sized>(hw: &mut H, vmid: u32) -> Result<()> {
        hw.write_at(gc::GDS_VMID0_BASE, 2 * vmid, 0)?;
        hw.write_at(gc::GDS_VMID0_SIZE, 2 * vmid, 0)?;
        hw.write_at(gc::GDS_GWS_VMID0, vmid, 0)?;
        hw.write_at(gc::GDS_OA_VMID0, vmid, 0)
    }

    /// gfx_v11_0_init_gds_vmid: VMIDs 1-15 lose GDS, GWS and OA access.
    fn init_gds_vmid<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        for vmid in 1..NUM_VMID {
            Self::clear_gds_vmid(hw, vmid)?;
        }
        Ok(())
    }

    /// gfx_v11_0_get_csb_size: preamble, context control, every context extent, the
    /// tile steering override, the end of the preamble and CLEAR_STATE.
    pub fn csb_size() -> u32 {
        let extents: u32 = CLEAR_STATE_EXTENTS.iter().map(|(_, values)| 2 + values.len() as u32).sum();
        2 + 3 + extents + 3 + 2 + 2
    }

    /// gfx_v11_0_get_csb_buffer into kernel VRAM (amdgpu_gfx_csb_preamble_start,
    /// data_parser and preamble_end), and init_csb pointing the RLC at it.
    fn init_csb<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        let mut offset = self.csb_vram;
        let mut put = |hw: &mut H, value: u32| -> Result<()> {
            write_vram32(hw, offset, value)?;
            offset += 4;
            Ok(())
        };

        put(hw, packet3(PREAMBLE_CNTL, 0))?;
        put(hw, PREAMBLE_BEGIN_CLEAR_STATE)?;
        put(hw, packet3(CONTEXT_CONTROL, 1))?;
        put(hw, 0x8000_0000)?;
        put(hw, 0x8000_0000)?;

        for (index, values) in CLEAR_STATE_EXTENTS {
            put(hw, packet3(SET_CONTEXT_REG, values.len() as u32))?;
            put(hw, index - SET_CONTEXT_REG_START)?;
            for value in values.iter() {
                put(hw, *value)?;
            }
        }

        let steering = hw.reg_offset(gc::PA_SC_TILE_STEERING_OVERRIDE, 0)? - SET_CONTEXT_REG_START;
        put(hw, packet3(SET_CONTEXT_REG, 1))?;
        put(hw, steering)?;
        put(hw, 0)?;
        put(hw, packet3(PREAMBLE_CNTL, 0))?;
        put(hw, PREAMBLE_END_CLEAR_STATE)?;
        put(hw, packet3(CLEAR_STATE, 0))?;
        put(hw, 0)?;

        hw.write(gc::RLC_CSIB_ADDR_HI, (self.csb_gpu >> 32) as u32)?;
        hw.write(gc::RLC_CSIB_ADDR_LO, self.csb_gpu as u32 & 0xffff_fffc)?;
        hw.write(gc::RLC_CSIB_LENGTH, self.csb_dwords)
    }

    /// gfx_v11_0_rlc_resume on PSP-loaded firmware: CSB and the save-restore machine.
    fn rlc_resume<H: Hardware + GpuMemory + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        self.init_csb(hw)?;
        let value =
            hw.read(gc::RLC_SRM_CNTL)? | gc::rlc_srm_cntl::AUTO_INCR_ADDR.mask | gc::rlc_srm_cntl::SRM_ENABLE.mask;
        hw.write(gc::RLC_SRM_CNTL, value)
    }

    /// gfx_v11_0_wait_for_rlc_autoload_complete: CP idle and the RLC bootload done.
    fn wait_for_rlc_autoload<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        for _ in 0..USEC_TIMEOUT {
            let cp = hw.read(gc::CP_STAT)?;
            let bootload = gc::rlc_rlcs_bootload_status::BOOTLOAD_COMPLETE.get(hw.read(gc::RLC_RLCS_BOOTLOAD_STATUS)?);
            if cp == 0 && bootload == 1 {
                return Ok(());
            }
            hw.delay_us(1);
        }

        Err(Error::TimedOut)
    }

    /// get_gb_addr_config: zero means the firmware did not program it (a warning upstream).
    fn get_gb_addr_config<H: Hardware + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        self.config.gb_addr_config = hw.read(gc::GB_ADDR_CONFIG)?;
        Ok(())
    }

    /// gfx_v11_0_config_gfx_rs64: program counters of PFP, ME and MEC pipes, each
    /// followed by a pipe reset pulse.
    fn config_gfx_rs64<H: Hardware + ?Sized>(&self, hw: &mut H) -> Result<()> {
        use gc::{cp_me_cntl as me, cp_mec_rs64_cntl as mec};
        let fw = self.firmware;
        let start = |(lo, hi): (u32, u32)| ((hi << 30) | (lo >> 2), hi >> 2);

        for pipe in 0..2 {
            grbm_select(hw, 0, pipe, 0, 0)?;
            let (lo, hi) = start(fw.pfp_start);
            hw.write(gc::CP_PFP_PRGRM_CNTR_START, lo)?;
            hw.write(gc::CP_PFP_PRGRM_CNTR_START_HI, hi)?;
        }
        grbm_select(hw, 0, 0, 0, 0)?;
        Self::pulse(hw, gc::CP_ME_CNTL, &[me::PFP_PIPE0_RESET, me::PFP_PIPE1_RESET])?;

        for pipe in 0..2 {
            grbm_select(hw, 0, pipe, 0, 0)?;
            let (lo, hi) = start(fw.me_start);
            hw.write(gc::CP_ME_PRGRM_CNTR_START, lo)?;
            hw.write(gc::CP_ME_PRGRM_CNTR_START_HI, hi)?;
        }
        grbm_select(hw, 0, 0, 0, 0)?;
        Self::pulse(hw, gc::CP_ME_CNTL, &[me::ME_PIPE0_RESET, me::ME_PIPE1_RESET])?;

        for pipe in 0..NUM_PIPE_PER_MEC {
            grbm_select(hw, 1, pipe, 0, 0)?;
            let (lo, hi) = start(fw.mec_start);
            hw.write(gc::CP_MEC_RS64_PRGRM_CNTR_START, lo)?;
            hw.write(gc::CP_MEC_RS64_PRGRM_CNTR_START_HI, hi)?;
        }
        grbm_select(hw, 0, 0, 0, 0)?;
        Self::pulse(
            hw,
            gc::CP_MEC_RS64_CNTL,
            &[mec::MEC_PIPE0_RESET, mec::MEC_PIPE1_RESET, mec::MEC_PIPE2_RESET, mec::MEC_PIPE3_RESET],
        )
    }

    /// Sets the reset fields, then clears them.
    fn pulse<H: Hardware + ?Sized>(hw: &mut H, reg: Reg, fields: &[Field]) -> Result<()> {
        let mut value = hw.read(reg)?;
        for field in fields {
            value = field.set(value, 1);
        }
        hw.write(reg, value)?;
        for field in fields {
            value = field.set(value, 0);
        }
        hw.write(reg, value)
    }

    /// gfx_v11_0_gfxhub_enable: the GART on the GFXHUB, HDP flush, fault default, TLB flush.
    fn gfxhub_enable<H: Hardware + GpuMemory>(hw: &mut H, config: &vmhub::HubConfig) -> Result<()> {
        vmhub::gart_enable(hw, &GFXHUB_REGS, config)?;
        flush_hdp(hw)?;
        vmhub::set_fault_enable_default(hw, &GFXHUB_REGS, true)?;
        vmhub::flush_tlb(hw, &GFXHUB_REGS, 0, 0)
    }

    /// gfx_v11_0_enable_gui_idle_interrupt on the gfx pipe.
    fn enable_gui_idle_interrupt<H: Hardware + ?Sized>(hw: &mut H, on: bool) -> Result<()> {
        use gc::cp_int_cntl_ring0 as int;
        let bit = on as u32;
        update(hw, gc::CP_INT_CNTL_RING0, |v| {
            let v = int::CNTX_BUSY_INT_ENABLE.set(v, bit);
            let v = int::CNTX_EMPTY_INT_ENABLE.set(v, bit);
            let v = int::CMP_BUSY_INT_ENABLE.set(v, bit);
            int::GFX_IDLE_INT_ENABLE.set(v, bit)
        })
    }

    /// gfx_v11_0_cp_set_doorbell_range.
    fn cp_set_doorbell_range<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        hw.write(gc::CP_RB_DOORBELL_RANGE_LOWER, (DOORBELL_GFX_RING0 * 2) << 2)?;
        hw.write(gc::CP_RB_DOORBELL_RANGE_UPPER, (DOORBELL_GFX_USERQUEUE_END * 2) << 2)?;
        hw.write(gc::CP_MEC_DOORBELL_RANGE_LOWER, (DOORBELL_KIQ * 2) << 2)?;
        hw.write(gc::CP_MEC_DOORBELL_RANGE_UPPER, (DOORBELL_USERQUEUE_END * 2) << 2)
    }

    /// gfx_v11_0_cp_compute_enable on RS64.
    pub fn cp_compute_enable<H: Hardware + ?Sized>(hw: &mut H, on: bool) -> Result<()> {
        use gc::cp_mec_rs64_cntl as mec;
        let reset = (!on) as u32;
        let active = on as u32;
        update(hw, gc::CP_MEC_RS64_CNTL, |v| {
            let mut v = mec::MEC_INVALIDATE_ICACHE.set(v, reset);
            for field in [mec::MEC_PIPE0_RESET, mec::MEC_PIPE1_RESET, mec::MEC_PIPE2_RESET, mec::MEC_PIPE3_RESET] {
                v = field.set(v, reset);
            }
            for field in [mec::MEC_PIPE0_ACTIVE, mec::MEC_PIPE1_ACTIVE, mec::MEC_PIPE2_ACTIVE, mec::MEC_PIPE3_ACTIVE] {
                v = field.set(v, active);
            }
            mec::MEC_HALT.set(v, reset)
        })?;
        hw.delay_us(50);
        Ok(())
    }

    /// gfx_v11_0_cp_gfx_enable: unhalts or halts ME and PFP and waits for CP_STAT.
    pub fn cp_gfx_enable<H: Hardware + ?Sized>(hw: &mut H, on: bool) -> Result<()> {
        use gc::cp_me_cntl as me;
        let halt = (!on) as u32;
        let value = me::PFP_HALT.set(me::ME_HALT.set(hw.read(gc::CP_ME_CNTL)?, halt), halt);
        hw.write(gc::CP_ME_CNTL, value)?;

        for _ in 0..USEC_TIMEOUT {
            if hw.read(gc::CP_STAT)? == 0 {
                return Ok(());
            }
            hw.delay_us(1);
        }

        // Upstream logs and carries on.
        Ok(())
    }

    /// gfx_v11_0_gfx_mqd_init into the MQD at props.mqd_vram; kernel rings and user
    /// queues share it (a user queue is unprivileged and carries shadow, CSA and fence).
    pub fn gfx_mqd_init<H: Hardware + GpuMemory + ?Sized>(hw: &mut H, props: &MqdProps) -> Result<()> {
        use super::mqd_v11::gfx as m;
        use gc::{cp_gfx_hqd_cntl as cntl, cp_gfx_mqd_control as mqd_control, cp_rb_doorbell_control as db};

        hw.fill_vram64(props.mqd_vram, 0, (m::SIZE_DW * 4 / 8) as u64)?;

        let rb_bufsz = (props.queue_size / 4).trailing_zeros() - 1;
        let mut hqd_cntl = cntl::RB_BUFSZ.set(gc::CP_GFX_HQD_CNTL_DEFAULT, rb_bufsz);
        hqd_cntl = cntl::RB_BLKSZ.set(hqd_cntl, rb_bufsz - 2);
        hqd_cntl = cntl::KMD_QUEUE.set(hqd_cntl, props.kernel_queue as u32);
        if props.tmz_queue {
            hqd_cntl = cntl::TMZ_MATCH.set(hqd_cntl, 1);
        }
        if !props.kernel_queue {
            hqd_cntl = cntl::RB_NON_PRIV.set(hqd_cntl, 1);
        }
        let mut control = mqd_control::VMID.set(gc::CP_GFX_MQD_CONTROL_DEFAULT, 0);
        control = mqd_control::PRIV_STATE.set(control, 1);
        control = mqd_control::CACHE_POLICY.set(control, 0);
        let doorbell = match props.doorbell_index {
            Some(index) => db::DOORBELL_EN.set(db::DOORBELL_OFFSET.set(gc::CP_RB_DOORBELL_CONTROL_DEFAULT, index), 1),
            None => db::DOORBELL_EN.set(gc::CP_RB_DOORBELL_CONTROL_DEFAULT, 0),
        };
        let base = props.hqd_base_gpu_addr >> 8;
        // gfx_v11_0_gfx_mqd_set_priority: only the maximum queue priority is "high".
        let priority = (props.hqd_queue_priority == QUEUE_PRIORITY_MAXIMUM) as u32;

        let fields = [
            (m::CP_MQD_BASE_ADDR, props.mqd_gpu_addr as u32 & 0xffff_fffc),
            (m::CP_MQD_BASE_ADDR_HI, (props.mqd_gpu_addr >> 32) as u32),
            (m::CP_GFX_MQD_CONTROL, control),
            (m::CP_GFX_HQD_VMID, 0),
            (
                m::CP_GFX_HQD_QUEUE_PRIORITY,
                gc::cp_gfx_hqd_queue_priority::PRIORITY_LEVEL.set(gc::CP_GFX_HQD_QUEUE_PRIORITY_DEFAULT, priority),
            ),
            (m::CP_GFX_HQD_QUANTUM, gc::cp_gfx_hqd_quantum::QUANTUM_EN.set(gc::CP_GFX_HQD_QUANTUM_DEFAULT, 1)),
            (m::CP_GFX_HQD_BASE, base as u32),
            (m::CP_GFX_HQD_BASE_HI, (base >> 32) as u32),
            (m::CP_GFX_HQD_RPTR_ADDR, props.rptr_gpu_addr as u32 & 0xffff_fffc),
            (m::CP_GFX_HQD_RPTR_ADDR_HI, (props.rptr_gpu_addr >> 32) as u32 & 0xffff),
            (m::CP_RB_WPTR_POLL_ADDR_LO, props.wptr_gpu_addr as u32 & 0xffff_fffc),
            (m::CP_RB_WPTR_POLL_ADDR_HI, (props.wptr_gpu_addr >> 32) as u32 & 0xffff),
            (m::CP_GFX_HQD_CNTL, hqd_cntl),
            (m::CP_RB_DOORBELL_CONTROL, doorbell),
            (m::CP_GFX_HQD_RPTR, gc::CP_GFX_HQD_RPTR_DEFAULT),
            (m::CP_GFX_HQD_ACTIVE, 1),
            (m::SHADOW_BASE_LO, props.shadow_addr as u32),
            (m::SHADOW_BASE_HI, (props.shadow_addr >> 32) as u32),
            (m::GDS_BKUP_BASE_LO, props.gds_bkup_addr as u32),
            (m::GDS_BKUP_BASE_HI, (props.gds_bkup_addr >> 32) as u32),
            (m::FW_WORK_AREA_BASE_LO, props.csa_addr as u32),
            (m::FW_WORK_AREA_BASE_HI, (props.csa_addr >> 32) as u32),
            (m::FENCE_ADDRESS_LO, props.fence_address as u32),
            (m::FENCE_ADDRESS_HI, (props.fence_address >> 32) as u32),
        ];

        for (index, value) in fields {
            write_vram32(hw, props.mqd_vram + index as u64 * 4, value)?;
        }
        Ok(())
    }

    /// gfx_v11_0_compute_mqd_init into the MQD at props.mqd_vram, for a kernel ring or a
    /// user queue; a user queue is neither privileged nor a KMD queue.
    pub fn compute_mqd_init<H: Hardware + GpuMemory + ?Sized>(hw: &mut H, props: &MqdProps) -> Result<()> {
        use super::mqd_v11::compute as m;
        use gc::{cp_hqd_eop_control as eop, cp_hqd_pq_control as pq, cp_hqd_pq_doorbell_control as db};

        hw.fill_vram64(props.mqd_vram, 0, (m::SIZE_DW * 4 / 8) as u64)?;

        let eop_base = props.eop_gpu_addr >> 8;
        let hqd_base = props.hqd_base_gpu_addr >> 8;
        let doorbell = match props.doorbell_index {
            Some(index) => {
                db::DOORBELL_EN.set(db::DOORBELL_OFFSET.set(gc::CP_HQD_PQ_DOORBELL_CONTROL_DEFAULT, index), 1)
            }
            None => 0,
        };
        let mut pq_control =
            pq::QUEUE_SIZE.set(gc::CP_HQD_PQ_CONTROL_DEFAULT, (props.queue_size / 4).trailing_zeros() - 1);
        pq_control = pq::RPTR_BLOCK_SIZE.set(pq_control, (PAGE_BYTES / 4).trailing_zeros() - 1);
        pq_control = pq::UNORD_DISPATCH.set(pq_control, 1);
        pq_control = pq::TUNNEL_DISPATCH.set(pq_control, props.allow_tunneling as u32);
        if props.kernel_queue {
            pq_control = pq::PRIV_STATE.set(pq_control, 1);
            pq_control = pq::KMD_QUEUE.set(pq_control, 1);
        }
        if props.tmz_queue {
            pq_control = pq::TMZ.set(pq_control, 1);
        }
        let mut quantum = gc::cp_hqd_quantum::QUANTUM_EN.set(0, 1);
        quantum = gc::cp_hqd_quantum::QUANTUM_SCALE.set(quantum, 1);
        quantum = gc::cp_hqd_quantum::QUANTUM_DURATION.set(quantum, 1);

        let fields = [
            (m::HEADER, 0xC031_0800),
            (m::COMPUTE_PIPELINESTAT_ENABLE, 1),
            (m::COMPUTE_STATIC_THREAD_MGMT_SE0, 0xffff_ffff),
            (m::COMPUTE_STATIC_THREAD_MGMT_SE1, 0xffff_ffff),
            (m::COMPUTE_STATIC_THREAD_MGMT_SE2, 0xffff_ffff),
            (m::COMPUTE_STATIC_THREAD_MGMT_SE3, 0xffff_ffff),
            (m::COMPUTE_MISC_RESERVED, 7),
            (m::CP_HQD_EOP_BASE_ADDR_LO, eop_base as u32),
            (m::CP_HQD_EOP_BASE_ADDR_HI, (eop_base >> 32) as u32),
            (
                m::CP_HQD_EOP_CONTROL,
                eop::EOP_SIZE.set(gc::CP_HQD_EOP_CONTROL_DEFAULT, (MEC_HPD_SIZE / 4).trailing_zeros() - 1),
            ),
            (m::CP_MQD_BASE_ADDR_LO, props.mqd_gpu_addr as u32 & 0xffff_fffc),
            (m::CP_MQD_BASE_ADDR_HI, (props.mqd_gpu_addr >> 32) as u32),
            (m::CP_MQD_CONTROL, gc::cp_mqd_control::VMID.set(gc::CP_MQD_CONTROL_DEFAULT, 0)),
            (m::CP_HQD_PQ_BASE_LO, hqd_base as u32),
            (m::CP_HQD_PQ_BASE_HI, (hqd_base >> 32) as u32),
            (m::CP_HQD_PQ_CONTROL, pq_control),
            (m::CP_HQD_PQ_RPTR_REPORT_ADDR_LO, props.rptr_gpu_addr as u32 & 0xffff_fffc),
            (m::CP_HQD_PQ_RPTR_REPORT_ADDR_HI, (props.rptr_gpu_addr >> 32) as u32 & 0xffff),
            (m::CP_HQD_PQ_WPTR_POLL_ADDR_LO, props.wptr_gpu_addr as u32 & 0xffff_fffc),
            (m::CP_HQD_PQ_WPTR_POLL_ADDR_HI, (props.wptr_gpu_addr >> 32) as u32 & 0xffff),
            (m::CP_HQD_PQ_DOORBELL_CONTROL, doorbell),
            (m::CP_HQD_PQ_RPTR, gc::CP_HQD_PQ_RPTR_DEFAULT),
            (
                m::CP_HQD_PERSISTENT_STATE,
                gc::cp_hqd_persistent_state::PRELOAD_SIZE.set(gc::CP_HQD_PERSISTENT_STATE_DEFAULT, 0x55),
            ),
            (m::CP_HQD_IB_CONTROL, gc::cp_hqd_ib_control::MIN_IB_AVAIL_SIZE.set(gc::CP_HQD_IB_CONTROL_DEFAULT, 3)),
            (m::CP_HQD_PIPE_PRIORITY, props.hqd_pipe_priority),
            (m::CP_HQD_QUEUE_PRIORITY, props.hqd_queue_priority),
            (m::CP_HQD_QUANTUM, quantum),
            (m::CP_HQD_ACTIVE, props.hqd_active as u32),
            (m::FENCE_ADDRESS_LO, props.fence_address as u32),
            (m::FENCE_ADDRESS_HI, (props.fence_address >> 32) as u32),
        ];

        for (index, value) in fields {
            write_vram32(hw, props.mqd_vram + index as u64 * 4, value)?;
        }
        Ok(())
    }

    /// The properties of kernel compute ring index: the first one is the high-priority
    /// queue, with tunneling (AMDGPU_GFX_PIPE_PRIO_HIGH, AMDGPU_GFX_QUEUE_PRIORITY_MAXIMUM).
    fn compute_ring_props(ring: &Ring, high_priority: bool, active: bool) -> MqdProps {
        // Other kernel queues keep amdgpu_ring_init_mqd's zeroed priorities.
        let (pipe_priority, queue_priority) =
            if high_priority { (PIPE_PRIO_HIGH, QUEUE_PRIORITY_MAXIMUM) } else { (0, 0) };

        MqdProps {
            allow_tunneling: high_priority,
            hqd_pipe_priority: pipe_priority,
            hqd_queue_priority: queue_priority,
            hqd_active: active,
            ..MqdProps::from_ring(ring)
        }
    }

    /// gfx_v11_0_cp_gfx_start: CP limits and the clear state on the gfx ring.
    fn cp_gfx_start<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
        hw.write(gc::CP_MAX_CONTEXT, MAX_HW_CONTEXTS - 1)?;
        hw.write(gc::CP_DEVICE_ID, 1)?;

        let steering = hw.reg_offset(gc::PA_SC_TILE_STEERING_OVERRIDE, 0)? - SET_CONTEXT_REG_START;
        let ring = &mut s.gfx[0];
        ring.alloc(Self::csb_size())?;
        ring.write(packet3(PREAMBLE_CNTL, 0));
        ring.write(PREAMBLE_BEGIN_CLEAR_STATE);
        ring.write(packet3(CONTEXT_CONTROL, 1));
        ring.write(0x8000_0000);
        ring.write(0x8000_0000);

        for (index, values) in CLEAR_STATE_EXTENTS {
            ring.write(packet3(SET_CONTEXT_REG, values.len() as u32));
            ring.write(index - SET_CONTEXT_REG_START);
            ring.write_all(values);
        }

        ring.write(packet3(SET_CONTEXT_REG, 1));
        ring.write(steering);
        ring.write(0);
        ring.write(packet3(PREAMBLE_CNTL, 0));
        ring.write(PREAMBLE_END_CLEAR_STATE);
        ring.write(packet3(CLEAR_STATE, 0));
        ring.write(0);
        ring.commit(hw)
    }

    /// gfx_v11_0_kcq_init_queue and kgq_init_queue: MQDs built with GRBM pointed at
    /// the queue. On restart the ring is cleared and the same MQD written again.
    fn init_queues<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, restarting: bool) -> Result<()> {
        for index in 0..NUM_COMPUTE_RINGS {
            let ring = &mut s.compute[index];
            if restarting {
                ring.restart(hw)?;
            }
            ring.wptr = 0;
            grbm_select(hw, ring.place.me, ring.place.pipe, ring.place.queue, 0)?;
            Self::compute_mqd_init(hw, &Self::compute_ring_props(ring, index == 0, false))?;
            grbm_select(hw, 0, 0, 0, 0)?;
        }

        Self::init_gfx_queue(hw, &mut s.gfx[0], restarting)
    }

    fn init_gfx_queue<H: Hardware + GpuMemory>(hw: &mut H, ring: &mut Ring, restarting: bool) -> Result<()> {
        if restarting {
            ring.restart(hw)?;
        }
        ring.wptr = 0;
        grbm_select(hw, ring.place.me, ring.place.pipe, ring.place.queue, 0)?;
        // Prioritize the kernel graphics queue over background compute queues so
        // desktop compositing stays responsive while heavy KFD compute runs.
        let props = MqdProps { hqd_queue_priority: QUEUE_PRIORITY_MAXIMUM, ..MqdProps::from_ring(ring) };
        let result = Self::gfx_mqd_init(hw, &props);
        grbm_select(hw, 0, 0, 0, 0)?;
        result
    }

    /// amdgpu_gfx_enable_kcq: through MES legacy mapping, or KIQ packets on older MES.
    fn enable_kcq<H: Hardware + GpuMemory>(&self, hw: &mut H, s: &mut SubmitState) -> Result<()> {
        flush_hdp(hw)?;

        if s.mes.enable_legacy_queue_map {
            // amdgpu_gfx_mes_enable_kcq: SET_RESOURCES with every queue, then MES maps.
            s.kiq.alloc(SET_RESOURCES_SIZE)?;
            kiq_set_resources(&mut s.kiq, u64::MAX, self.cleaner_shader_gpu);
            s.kiq.commit(hw)?;
            let _ = ring_test(hw, &mut s.kiq);

            for index in 0..NUM_COMPUTE_RINGS as u32 {
                mes11::map_legacy_queue(hw, s, RING_COMPUTE0 + index)?;
            }
            return Ok(());
        }

        let mut mask = 0u64;
        for index in 0..NUM_COMPUTE_RINGS as u32 {
            let (pipe, queue) = compute_queue(index);
            mask |= 1 << (pipe * NUM_QUEUE_PER_MEC_PIPE + queue);
        }

        s.kiq.alloc(MAP_QUEUES_SIZE * NUM_COMPUTE_RINGS as u32 + SET_RESOURCES_SIZE)?;
        kiq_set_resources(&mut s.kiq, mask, self.cleaner_shader_gpu);
        for index in 0..NUM_COMPUTE_RINGS {
            let compute = &s.compute[index];
            kiq_map_queues(&mut s.kiq, compute);
        }
        s.kiq.commit(hw)?;
        ring_test(hw, &mut s.kiq)
    }

    /// amdgpu_gfx_enable_kgq.
    fn enable_kgq<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
        flush_hdp(hw)?;

        if s.mes.enable_legacy_queue_map {
            return mes11::map_legacy_queue(hw, s, RING_GFX0);
        }

        s.kiq.alloc(MAP_QUEUES_SIZE)?;
        kiq_map_queues(&mut s.kiq, &s.gfx[0]);
        s.kiq.commit(hw)?;
        ring_test(hw, &mut s.kiq)
    }

    /// gfx_v11_0_cp_resume with async gfx rings and MES-run KIQ.
    fn cp_resume<H: Hardware + GpuMemory>(&self, hw: &mut H, s: &mut SubmitState, start: CpStart) -> Result<()> {
        let restarting = start != CpStart::Boot;
        step(7);
        Self::enable_gui_idle_interrupt(hw, false)?;
        Self::cp_set_doorbell_range(hw)?;
        Self::cp_compute_enable(hw, true)?;
        Self::cp_gfx_enable(hw, true)?;

        // Only power resume may restore all drained writebacks. CP restart
        // must leave live SDMA and video timelines untouched.
        if start == CpStart::PowerResume {
            s.realign_fences_after_reset(hw)?;
        }
        step(8);
        mes11::kiq_hw_init(hw, s, restarting)?;
        step(9);
        Self::init_queues(hw, s, restarting)?;
        step(10);
        self.enable_kcq(hw, s)?;
        step(11);
        Self::enable_kgq(hw, s)?;
        step(12);
        Self::cp_gfx_start(hw, s)?;

        step(13);
        let tested = ring_test_pattern(
            hw,
            &mut s.gfx[0],
            if start == CpStart::EngineRestart { 0xC0DE_CAFE } else { 0xDEAD_BEEF },
        );
        s.set_ready(RING_GFX0, tested.is_ok());
        tested?;

        step(14);
        for index in 0..NUM_COMPUTE_RINGS {
            let tested = ring_test(hw, &mut s.compute[index]);
            s.set_ready(RING_COMPUTE0 + index as u32, tested.is_ok());
            tested?;
        }

        Ok(())
    }

    // gfx_v11_0_soft_reset. Only GFX and the command processors share this
    // reset domain. Do not reset RLC, the memory hubs, display or SDMA.
    fn dequeue_cp<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        for queue in 0..NUM_QUEUE_PER_MEC_PIPE {
            for pipe in 0..NUM_PIPE_PER_MEC {
                grbm_select(hw, 1, pipe, queue, 0)?;
                hw.write(gc::CP_HQD_DEQUEUE_REQUEST, 2)?;
                hw.write(gc::SPI_COMPUTE_QUEUE_RESET, 1)?;
            }
        }
        for queue in 0..NUM_QUEUE_PER_ME_PIPE {
            for pipe in 0..NUM_PIPE_PER_ME {
                grbm_select(hw, 0, pipe, queue, 0)?;
                hw.write(gc::CP_GFX_HQD_DEQUEUE_REQUEST, 1)?;
            }
        }
        Ok(())
    }

    fn wait_cp_release<H: Hardware + ?Sized>(
        hw: &mut H,
        trace: &mut impl FnMut(core::fmt::Arguments<'_>),
    ) -> Result<()> {
        // Confirm every unrelated HQD (secondary GFX queues and all MEC compute
        // queues) has deactivated before pulsing GRBM_SOFT_RESET. Use one shared
        // time budget across all queues.
        let mut budget = USEC_TIMEOUT;
        for (me, pipes, queues, active) in [
            (0, NUM_PIPE_PER_ME, NUM_QUEUE_PER_ME_PIPE, gc::CP_GFX_HQD_ACTIVE),
            (1, NUM_PIPE_PER_MEC, NUM_QUEUE_PER_MEC_PIPE, gc::CP_HQD_ACTIVE),
        ] {
            for queue in 0..queues {
                for pipe in 0..pipes {
                    if (me, pipe, queue) == (0, 0, 0) {
                        continue;
                    }
                    grbm_select(hw, me, pipe, queue, 0)?;
                    while hw.read(active)? & 1 != 0 {
                        if budget == 0 {
                            trace(format_args!("CP restart: HQD {}.{}.{} still active after dequeue", me, pipe, queue));
                            return Err(Error::TimedOut);
                        }
                        budget -= 1;
                        hw.delay_us(1);
                    }
                }
            }
        }

        // Finally poll the primary graphics queue (HQD 0.0.0) that triggered the
        // restart. When a CP fault (e.g. PrivilegedRegister / BadOpcode) wedges
        // PFP/ME on 0.0.0, CP_VMID_RESET cannot deactivate it on its own; once
        // every other HQD is confirmed inactive, proceeding to GRBM_SOFT_RESET
        // breaks the wedge instead of permanently quarantining RING_GFX0.
        grbm_select(hw, 0, 0, 0, 0)?;
        while hw.read(gc::CP_GFX_HQD_ACTIVE)? & 1 != 0 {
            if budget == 0 {
                trace(format_args!("CP restart: HQD 0.0.0 still active after dequeue; pulsing GRBM_SOFT_RESET"));
                break;
            }
            budget -= 1;
            hw.delay_us(1);
        }
        Ok(())
    }

    fn halt_cp_for_reset<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        use gc::cp_me_cntl as me;
        let value = me::PFP_HALT.set(me::ME_HALT.set(hw.read(gc::CP_ME_CNTL)?, 1), 1);
        hw.write(gc::CP_ME_CNTL, value)?;
        Self::cp_compute_enable(hw, false)
    }

    fn pulse_grbm_soft_reset<H: Hardware + ?Sized>(hw: &mut H, mask: u32, hold_us: u32) -> Result<()> {
        let saved = hw.read(gc::GRBM_SOFT_RESET)?;
        if saved & mask != 0 {
            return Err(Error::Busy);
        }
        hw.write(gc::GRBM_SOFT_RESET, saved | mask)?;
        // Even a failed posting read must not leave the CP held in reset.
        let read = hw.read(gc::GRBM_SOFT_RESET).map(|_| ());
        hw.delay_us(hold_us);
        let cleared = hw.write(gc::GRBM_SOFT_RESET, saved);
        read.and(cleared)?;
        let _ = hw.read(gc::GRBM_SOFT_RESET)?;
        hw.delay_us(50);
        Ok(())
    }

    fn write_vmid_reset<H: Hardware + ?Sized>(hw: &mut H, value: u32) -> Result<()> {
        mes11::gfx_index_mutex(hw, true)?;
        let requested = (|| {
            let saved_index = hw.read(gc::GRBM_GFX_INDEX)?;
            hw.write(gc::GRBM_GFX_INDEX, gc::grbm_gfx_index::SE_BROADCAST_WRITES.mask)?;
            let write = hw.write(gc::CP_VMID_RESET, value);
            let reads = write.and_then(|()| {
                // AMD requires three posted reads before polling HQD release.
                for _ in 0..3 {
                    hw.read(gc::CP_VMID_RESET)?;
                }
                Ok(())
            });
            reads.and(hw.write(gc::GRBM_GFX_INDEX, saved_index))
        })();
        requested.and(mes11::gfx_index_mutex(hw, false))
    }

    fn reset_cp<H: Hardware + ?Sized>(
        &self,
        hw: &mut H,
        trace: &mut impl FnMut(core::fmt::Arguments<'_>),
    ) -> Result<()> {
        use gc::grbm_soft_reset as sr;
        Self::dequeue_cp(hw).and(grbm_select(hw, 0, 0, 0, 0))?;
        // Upstream gfx_v11_0_soft_reset writes 0xffff_fffe (VMIDs 1..=15 and all GFX
        // pipes). Bit 0 (VMID 0) is not cleared by GFX11 firmware and leaves
        // CP_VMID_RESET stuck non-zero on Navi 31.
        Self::write_vmid_reset(hw, 0xffff_fffe)?;

        let released = Self::wait_cp_release(hw, trace);
        let deselect = grbm_select(hw, 0, 0, 0, 0);
        released.and(deselect)?;
        let mask = sr::SOFT_RESET_CP.mask
            | sr::SOFT_RESET_GFX.mask
            | sr::SOFT_RESET_CPF.mask
            | sr::SOFT_RESET_CPC.mask
            | sr::SOFT_RESET_CPG.mask;
        for (attempt, hold_us) in [(0u8, 50u32), (1u8, 100u32)] {
            Self::halt_cp_for_reset(hw)?;
            Self::pulse_grbm_soft_reset(hw, mask, hold_us)?;
            update(hw, gc::CP_SOFT_RESET_CNTL, |v| v | gc::cp_soft_reset_cntl::CMP_HQD_REG_RESET.mask)?;
            // GRBM_SOFT_RESET wipes PFP/ME/MEC RS64 program counters; reload them before
            // unhalting so firmware boots and clears CP_VMID_RESET instead of spinning at PC=0.
            self.config_gfx_rs64(hw)?;
            Self::cp_compute_enable(hw, true)?;
            Self::cp_gfx_enable(hw, true)?;
            for _ in 0..USEC_TIMEOUT {
                if hw.read(gc::CP_VMID_RESET)? == 0 {
                    return Ok(());
                }
                hw.delay_us(1);
            }
            let pending = hw.read(gc::CP_VMID_RESET)?;
            let cp_stat = hw.read(gc::CP_STAT).unwrap_or(0);
            let grbm = hw.read(gc::GRBM_STATUS).unwrap_or(0);
            // If PFP/ME booted cleanly (CP_STAT == 0) yet pre-reset bits remain latched in
            // CP_VMID_RESET, reissue 0xffff_fffe with firmware running so PFP clears them.
            if cp_stat == 0 {
                let _ = Self::write_vmid_reset(hw, 0xffff_fffe);
                for _ in 0..10_000 {
                    if hw.read(gc::CP_VMID_RESET)? == 0 {
                        return Ok(());
                    }
                    hw.delay_us(1);
                }
            }
            if attempt == 0 {
                trace(format_args!(
                    "CP restart: VMID reset pending ({:#x}, CP_STAT={:#x}); retrying GRBM_SOFT_RESET",
                    pending, cp_stat
                ));
            } else {
                trace(format_args!(
                    "CP restart: VMID reset did not complete (CP_VMID_RESET={:#x} GRBM_STATUS={:#x} CP_STAT={:#x})",
                    pending, grbm, cp_stat
                ));
            }
        }
        Err(Error::TimedOut)
    }

    /// A failed safe-mode handshake leaves compute untouched. Once the first
    /// dequeue can be issued the caller must treat the entire CP as unavailable
    /// until both MES and all of the kernel queues have passed their tests.
    pub(crate) fn restart_cp<H: Hardware + GpuMemory>(
        &self,
        hw: &mut H,
        s: &mut SubmitState,
        mut trace: impl FnMut(core::fmt::Arguments<'_>),
    ) -> Result<()> {
        use gc::cp_int_cntl as int;
        let mask = int::CMP_BUSY_INT_ENABLE.mask
            | int::CNTX_BUSY_INT_ENABLE.mask
            | int::CNTX_EMPTY_INT_ENABLE.mask
            | int::GFX_IDLE_INT_ENABLE.mask;
        Self::set_safe_mode(hw).inspect_err(|error| trace(format_args!("CP restart: RLC safe mode {:?}", error)))?;
        let reset = (|| {
            let saved = hw.read(gc::CP_INT_CNTL)?;
            hw.write(gc::CP_INT_CNTL, saved & !mask)?;
            s.mes.sched_ready = false;
            s.set_ready(crate::submit::state::RING_MES, false);
            let reset = self.reset_cp(hw, &mut trace).and_then(|()| mes11::halt_for_cp_restart(hw, s));
            let restore = update(hw, gc::CP_INT_CNTL, |v| (v & !mask) | (saved & mask));
            reset.and(restore)
        })();
        reset.and(Self::unset_safe_mode(hw))?;
        let resumed = (|| {
            golden(hw, gc::TCP_CNTL, TCP_CNTL_GOLDEN_MASK, TCP_CNTL_GOLDEN_VALUE)?;
            self.restore_gfx_vmids(hw)?;
            gc_doorbell_init(hw)?;
            Self::init_spm_vmid(hw)?;
            let cp = self.cp_resume(hw, s, CpStart::EngineRestart);
            let deselect = grbm_select(hw, 0, 0, 0, 0);
            cp.inspect_err(|error| {
                let step = HW_INIT_STEP.load(core::sync::atomic::Ordering::Relaxed) as usize;
                let stage = HW_INIT_STEPS.get(step).unwrap_or(&"unknown");
                trace(format_args!("CP restart: {} failed ({:?})", stage, error));
            }).and(deselect)?;
            mes11::resume_all(hw, s).inspect_err(|error| trace(format_args!("CP restart: MES resume {:?}", error)))?;
            mes11::health_check(hw, s).inspect_err(|error| trace(format_args!("CP restart: MES health {:?}", error)))?;
            Self::enable_cp_interrupts(hw)
        })();
        if resumed.is_err() {
            s.mes.sched_ready = false;
        }
        resumed
    }

    fn enable_cp_interrupts<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        Self::set_fault_interrupts(hw, true)?;

        // amdgpu_fence_driver_start_ring takes the EOP interrupt of each ring's pipe.
        Self::set_eop_interrupt(hw, 0, 0, true)?;
        for pipe in 0..NUM_PIPE_PER_MEC {
            Self::set_eop_interrupt(hw, 1, pipe, true)?;
        }
        Ok(())
    }

    pub fn reset_kgq<H: Hardware + GpuMemory>(
        hw: &mut H,
        s: &mut SubmitState,
        vmid: u32,
        cp_fault: bool,
        trace: impl FnMut(core::fmt::Arguments<'_>),
    ) -> Result<()> {
        match Self::try_reset_kgq(hw, s, vmid, cp_fault, trace)? {
            QueueRecovery::Ready => Ok(()),
            QueueRecovery::Stalled(error) => Err(error),
        }
    }

    pub(crate) fn try_reset_kgq<H: Hardware + GpuMemory>(
        hw: &mut H,
        s: &mut SubmitState,
        vmid: u32,
        cp_fault: bool,
        mut trace: impl FnMut(core::fmt::Arguments<'_>),
    ) -> Result<QueueRecovery> {
        if !s.mes.sched_ready || !s.mes.enable_legacy_queue_map {
            return Err(Error::NoDevice);
        }

        s.set_ready(RING_GFX0, false);
        if cp_fault {
            trace(format_args!("graphics CP fault: direct queue reset vmid={}", vmid));
            if !mes11::reset_queue_mmio_traced(hw, s, RING_GFX0, vmid, &mut trace)? {
                return Ok(QueueRecovery::Stalled(Error::TimedOut));
            }
        } else {
            match mes11::reset_legacy_queue(hw, s, RING_GFX0, vmid) {
                Ok(()) => match Self::cp_gfx_start(hw, s).and_then(|()| ring_test(hw, &mut s.gfx[0])) {
                    Ok(()) => {
                        s.set_ready(RING_GFX0, true);
                        return Ok(QueueRecovery::Ready);
                    }
                    Err(Error::TimedOut) => {
                        trace(format_args!("MES reset acknowledged, graphics test stalled, rebuilding queue"))
                    }
                    Err(error) => return Err(error),
                },
                Err(error) => {
                    trace(format_args!("MES graphics reset failed: {:?}", error));
                    let mes_seq = s.mes_ring.fence.sync_seq();
                    if !s.mes_ring.fence.signaled(hw, mes_seq).unwrap_or(false) {
                        return Err(error);
                    }
                    if (1..16).contains(&vmid) {
                        trace(format_args!("MES reset NACKed, trying direct queue reset vmid={}", vmid));
                        if !mes11::reset_queue_mmio_traced(hw, s, RING_GFX0, vmid, &mut trace)? {
                            return Ok(QueueRecovery::Stalled(Error::TimedOut));
                        }
                    } else {
                        return Ok(QueueRecovery::Stalled(error));
                    }
                }
            }
        }

        // MES must give up the mapping and hardware must release the queue
        // before its ring or MQD can be overwritten.
        if let Err(error) = mes11::unmap_legacy_queue(hw, s, RING_GFX0, mes11::RESET_QUEUES, (0, 0)) {
            trace(format_args!("graphics reset: MES unmap failed"));
            let mes_seq = s.mes_ring.fence.sync_seq();
            if s.mes_ring.fence.signaled(hw, mes_seq).unwrap_or(false) {
                return Ok(QueueRecovery::Stalled(error));
            }
            return Err(error);
        }
        let place = s.gfx[0].place;
        grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
        let active = hw.read(gc::CP_GFX_HQD_ACTIVE);
        grbm_select(hw, 0, 0, 0, 0)?;
        if active? & 1 != 0 {
            trace(format_args!("graphics queue still active after unmap"));
            return Ok(QueueRecovery::Stalled(Error::Busy));
        }
        Self::init_gfx_queue(hw, &mut s.gfx[0], true)?;
        Self::enable_kgq(hw, s).inspect_err(|_| trace(format_args!("graphics reset: MES remap failed")))?;
        Self::cp_gfx_start(hw, s)?;
        // A delayed write from the first test cannot pass this one.
        match ring_test_pattern(hw, &mut s.gfx[0], 0xBEEF_CAFE) {
            Err(Error::TimedOut) => {
                trace(format_args!("graphics reset: remapped queue failed scratch test"));
                // Reset VMID 0 on the stalled HQD before unmapping from MES so
                // CP restart can observe HQD 0.0.0 inactive during wait_cp_release.
                let _ = (|| -> Result<()> {
                    grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
                    hw.write(gc::CP_GFX_HQD_DEQUEUE_REQUEST, 1)?;
                    grbm_select(hw, 0, 0, 0, 0)?;
                    mes11::gfx_index_mutex(hw, true)?;
                    let reset = (|| {
                        let saved_index = hw.read(gc::GRBM_GFX_INDEX)?;
                        hw.write(gc::GRBM_GFX_INDEX, gc::grbm_gfx_index::SE_BROADCAST_WRITES.mask)?;
                        let queue_field = if place.pipe == 0 {
                            gc::cp_vmid_reset::PIPE0_QUEUES
                        } else {
                            gc::cp_vmid_reset::PIPE1_QUEUES
                        };
                        let value = queue_field.set(gc::cp_vmid_reset::RESET_REQUEST.set(0, 1), 1 << place.queue);
                        hw.write(gc::CP_VMID_RESET, value).and(hw.write(gc::GRBM_GFX_INDEX, saved_index))
                    })();
                    let _ = reset.and(mes11::gfx_index_mutex(hw, false));
                    grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
                    for _ in 0..USEC_TIMEOUT {
                        if hw.read(gc::CP_GFX_HQD_ACTIVE)? & 1 == 0 {
                            break;
                        }
                        hw.delay_us(1);
                    }
                    grbm_select(hw, 0, 0, 0, 0)
                })();
                let _ = mes11::unmap_legacy_queue(hw, s, RING_GFX0, mes11::RESET_QUEUES, (0, 0));
                return Ok(QueueRecovery::Stalled(Error::TimedOut));
            }
            other => other?,
        }
        s.set_ready(RING_GFX0, true);
        Ok(QueueRecovery::Ready)
    }

    /// gfx_v11_0_reset_kcq through amdgpu_gfx_mes_reset_queue_start (RC04): GFX 11 resets
    /// compute queues by MMIO (dequeue request and SPI queue reset on that HQD only, so
    /// user queues on other HQDs keep running), then MES unmaps the queue with
    /// RESET_QUEUES, the MQD and ring are restored (amdgpu_gfx_mqd_reset_restore), MES
    /// maps it again and the ring must pass its test.
    pub fn reset_kcq<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, ring_id: u32) -> Result<()> {
        if !s.mes.sched_ready || !s.mes.enable_legacy_queue_map {
            return Err(Error::NoDevice);
        }

        let index = ring_id
            .checked_sub(RING_COMPUTE0)
            .filter(|&index| (index as usize) < NUM_COMPUTE_RINGS)
            .ok_or(Error::InvalidArgument)? as usize;

        mes11::reset_queue_mmio(hw, s, ring_id, 0)?;
        mes11::unmap_legacy_queue(hw, s, ring_id, mes11::RESET_QUEUES, (0, 0))?;

        let ring = &mut s.compute[index];
        ring.restart(hw)?;
        grbm_select(hw, ring.place.me, ring.place.pipe, ring.place.queue, 0)?;
        Self::compute_mqd_init(hw, &Self::compute_ring_props(ring, index == 0, false))?;
        grbm_select(hw, 0, 0, 0, 0)?;
        flush_hdp(hw)?;

        mes11::map_legacy_queue(hw, s, ring_id)?;
        let tested = ring_test(hw, &mut s.compute[index]);
        s.set_ready(ring_id, tested.is_ok());
        tested
    }

    /// gfx_v11_0_set_*_fault_state for every gfx and compute pipe amdgpu owns.
    fn set_fault_interrupts<H: Hardware + ?Sized>(hw: &mut H, on: bool) -> Result<()> {
        let bit = on as u32;
        update(hw, gc::CP_INT_CNTL_RING0, |v| {
            let v = gc::cp_int_cntl_ring0::PRIV_REG_INT_ENABLE.set(v, bit);
            let v = gc::cp_int_cntl_ring0::OPCODE_ERROR_INT_ENABLE.set(v, bit);
            gc::cp_int_cntl_ring0::PRIV_INSTR_INT_ENABLE.set(v, bit)
        })?;

        for reg in
            [gc::CP_ME1_PIPE0_INT_CNTL, gc::CP_ME1_PIPE1_INT_CNTL, gc::CP_ME1_PIPE2_INT_CNTL, gc::CP_ME1_PIPE3_INT_CNTL]
        {
            update(hw, reg, |v| {
                let v = gc::cp_me1_pipe0_int_cntl::PRIV_REG_INT_ENABLE.set(v, bit);
                gc::cp_me1_pipe0_int_cntl::OPCODE_ERROR_INT_ENABLE.set(v, bit)
            })?;
        }

        Ok(())
    }

    /// gfx_v11_0_set_eop_interrupt_state: timestamp and generic0 interrupts of a pipe.
    pub fn set_eop_interrupt<H: Hardware + ?Sized>(hw: &mut H, me: u32, pipe: u32, on: bool) -> Result<()> {
        let bit = on as u32;
        let reg = match (me, pipe) {
            (0, 0) => gc::CP_INT_CNTL_RING0,
            (0, 1) => gc::CP_INT_CNTL_RING1,
            (1, 0) => gc::CP_ME1_PIPE0_INT_CNTL,
            (1, 1) => gc::CP_ME1_PIPE1_INT_CNTL,
            (1, 2) => gc::CP_ME1_PIPE2_INT_CNTL,
            (1, 3) => gc::CP_ME1_PIPE3_INT_CNTL,
            _ => return Ok(()),
        };

        // Both interrupt-control layouts put these two fields at the same bits.
        update(hw, reg, |v| {
            let v = gc::cp_int_cntl_ring0::TIME_STAMP_INT_ENABLE.set(v, bit);
            gc::cp_int_cntl_ring0::GENERIC0_INT_ENABLE.set(v, bit)
        })
    }

    /// gfx_v11_0_set_safe_mode and unset_safe_mode.
    pub fn set_safe_mode<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        use gc::rlc_safe_mode as mode;
        hw.write(gc::RLC_SAFE_MODE, mode::MESSAGE.set(mode::CMD.mask, SAFE_MODE_MESSAGE))?;

        for _ in 0..USEC_TIMEOUT {
            match hw.read(gc::RLC_SAFE_MODE) {
                Ok(value) if mode::CMD.get(value) == 0 => return Ok(()),
                Ok(_) => hw.delay_us(1),
                Err(error) => {
                    let _ = Self::unset_safe_mode(hw);
                    return Err(error);
                }
            }
        }

        let _ = Self::unset_safe_mode(hw);
        Err(Error::TimedOut)
    }

    pub fn unset_safe_mode<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        hw.write(gc::RLC_SAFE_MODE, gc::rlc_safe_mode::CMD.mask)
    }

    /// gfx_v11_0_update_gfx_clock_gating: coarse, medium, repeater and SRAM fine grain,
    /// perfmon clock, and the GUI idle interrupt, inside RLC safe mode.
    fn update_clock_gating<H: Hardware + ?Sized>(&self, hw: &mut H, on: bool) -> Result<()> {
        use gc::{rlc_cgcg_cgls_ctrl as ctrl, rlc_cgtt_mgcg_override as ovr};
        let flags = self.cg_flags;
        Self::set_safe_mode(hw)?;

        if flags & (cg::GFX_CGCG | cg::GFX_CGLS) != 0 {
            if on {
                update(hw, gc::RLC_CGTT_MGCG_OVERRIDE, |mut v| {
                    if flags & cg::GFX_CGCG != 0 {
                        v &= !ovr::GFXIP_CGCG_OVERRIDE.mask;
                    }
                    if flags & cg::GFX_CGLS != 0 {
                        v &= !ovr::GFXIP_CGLS_OVERRIDE.mask;
                    }
                    v
                })?;
                update(hw, gc::RLC_CGCG_CGLS_CTRL, |mut v| {
                    if flags & cg::GFX_CGCG != 0 {
                        v = ctrl::CGCG_GFX_IDLE_THRESHOLD.set(v, CGCG_IDLE_THRESHOLD) | ctrl::CGCG_EN.mask;
                    }
                    if flags & cg::GFX_CGLS != 0 {
                        v = ctrl::CGLS_REP_COMPANSAT_DELAY.set(v, CGLS_REP_COMPANSAT_DELAY) | ctrl::CGLS_EN.mask;
                    }
                    v
                })?;
                update(hw, gc::CP_RB_WPTR_POLL_CNTL, |v| {
                    let v = gc::cp_rb_wptr_poll_cntl::POLL_FREQUENCY.set(v, POLL_FREQUENCY);
                    gc::cp_rb_wptr_poll_cntl::IDLE_POLL_COUNT.set(v, IDLE_POLL_COUNT)
                })?;
                update(hw, gc::CP_INT_CNTL, |v| {
                    let v = gc::cp_int_cntl::CNTX_BUSY_INT_ENABLE.set(v, 1);
                    let v = gc::cp_int_cntl::CNTX_EMPTY_INT_ENABLE.set(v, 1);
                    let v = gc::cp_int_cntl::CMP_BUSY_INT_ENABLE.set(v, 1);
                    gc::cp_int_cntl::GFX_IDLE_INT_ENABLE.set(v, 1)
                })?;
                for reg in [gc::SDMA0_RLC_CGCG_CTRL, gc::SDMA1_RLC_CGCG_CTRL] {
                    update(hw, reg, |v| gc::sdma0_rlc_cgcg_ctrl::CGCG_INT_ENABLE.set(v, 1))?;
                }
            } else {
                update(hw, gc::RLC_CGCG_CGLS_CTRL, |mut v| {
                    if flags & cg::GFX_CGCG != 0 {
                        v &= !ctrl::CGCG_EN.mask;
                    }
                    if flags & cg::GFX_CGLS != 0 {
                        v &= !ctrl::CGLS_EN.mask;
                    }
                    v
                })?;
                for reg in [gc::SDMA0_RLC_CGCG_CTRL, gc::SDMA1_RLC_CGCG_CTRL] {
                    update(hw, reg, |v| gc::sdma0_rlc_cgcg_ctrl::CGCG_INT_ENABLE.set(v, 0))?;
                }
            }
        }

        if flags & cg::GFX_MGCG != 0 {
            let mask =
                ovr::GRBM_CGTT_SCLK_OVERRIDE.mask | ovr::RLC_CGTT_SCLK_OVERRIDE.mask | ovr::GFXIP_MGCG_OVERRIDE.mask;
            update(hw, gc::RLC_CGTT_MGCG_OVERRIDE, |v| if on { v & !mask } else { v | mask })?;
        }

        for (flag, field) in [
            (cg::REPEATER_FGCG, ovr::GFXIP_REPEATER_FGCG_OVERRIDE),
            (cg::GFX_FGCG, ovr::GFXIP_FGCG_OVERRIDE),
            (cg::GFX_PERF_CLK, ovr::PERFMON_CLOCK_STATE),
        ] {
            if flags & flag != 0 {
                update(hw, gc::RLC_CGTT_MGCG_OVERRIDE, |v| if on { v & !field.mask } else { v | field.mask })?;
            }
        }

        if flags & (cg::GFX_MGCG | cg::GFX_CGLS | cg::GFX_CGCG) != 0 {
            Self::enable_gui_idle_interrupt(hw, on)?;
        }

        Self::unset_safe_mode(hw)
    }

    /// The SPM VMID starts at 0xf (gfx_v11_0_update_spm_vmid from rlc_init).
    fn init_spm_vmid<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
        update(hw, gc::RLC_SPM_MC_CNTL, |v| gc::rlc_spm_mc_cntl::RLC_SPM_VMID.set(v, SPM_VMID_NONE))
    }
}

/// DEFAULT_SH_MEM_CONFIG.
fn default_sh_mem_config() -> u32 {
    let mut value = gc::sh_mem_config::ADDRESS_MODE.set(0, SH_MEM_ADDRESS_MODE_64);
    value = gc::sh_mem_config::ALIGNMENT_MODE.set(value, SH_MEM_ALIGNMENT_MODE_UNALIGNED);
    gc::sh_mem_config::INITIAL_INST_PREFETCH.set(value, SH_MEM_INITIAL_INST_PREFETCH)
}

impl<C: GfxContext> IpBlock<C> for Gfx11 {
    fn block_type(&self) -> BlockType {
        BlockType::Gfx
    }

    fn name(&self) -> &'static str {
        "gfx_v11_0"
    }

    /// gfx_v11_0_early_init and gpu_early_init: GC 11.0.0 only, shape from discovery.
    fn early_init(&mut self, hw: &mut C) -> Result<()> {
        let gc_info = hw.gc_info().ok_or(Error::NoDevice)?;
        let version = hw.ip_map().find(GC_HWID, 0).map(|entry| entry.version).ok_or(Error::NoDevice)?;

        if (version.major, version.minor, version.revision) != (11, 0, 0) {
            return Err(Error::InvalidArgument);
        }

        self.config.gc = gc_info;
        let total_cu = gc_info.max_cu_per_sh * gc_info.max_sh_per_se * gc_info.max_shader_engines;
        self.config.gds_compute_max_wave_id = total_cu * 32 - 1;
        Ok(())
    }

    /// gfx_v11_0_sw_init: firmware facts, cleaner shader, clear state buffer, compute
    /// EOP buffers, the gfx ring and eight compute rings with their MQDs.
    fn sw_init(&mut self, hw: &mut C) -> Result<()> {
        self.firmware = hw.cp_firmware()?;
        let fw = self.firmware;

        if fw.me_version >= CLEANER_ME_VERSION
            && fw.pfp_version >= CLEANER_PFP_VERSION
            && fw.mec_version >= CLEANER_MEC_VERSION
            && fw.mes_version >= CLEANER_MES_VERSION
        {
            let bytes = (CLEANER_SHADER.len() * 4) as u64;
            let vram = hw.reserve_vram(bytes.next_multiple_of(PAGE_BYTES), PAGE_BYTES)?;
            self.cleaner_shader_vram = Some(vram);
            self.cleaner_shader_gpu = hw.vram_gpu_address(vram);
        }

        self.csb_dwords = Self::csb_size();
        self.csb_vram = hw.reserve_vram((self.csb_dwords as u64 * 4).next_multiple_of(PAGE_BYTES), PAGE_BYTES)?;
        self.csb_gpu = hw.vram_gpu_address(self.csb_vram);

        let hpd_bytes = NUM_COMPUTE_RINGS as u64 * MEC_HPD_SIZE;
        let hpd = hw.reserve_vram(hpd_bytes, PAGE_BYTES)?;
        hw.fill_vram64(hpd, 0, hpd_bytes / 8)?;
        self.hpd_eop_gpu = hw.vram_gpu_address(hpd);

        let gfx_regs = ring_regs(hw, GFX_INV_ENG, HDP_FLUSH_CP0, 1)?;
        let mut compute_regs = [RingRegs::EMPTY; NUM_COMPUTE_RINGS];
        for (index, regs) in compute_regs.iter_mut().enumerate() {
            let (pipe, _) = compute_queue(index as u32);
            *regs = ring_regs(hw, COMPUTE_INV_ENG[index], HDP_FLUSH_CP2 << pipe, 0)?;
            regs.gds_max_wave_id = self.config.gds_compute_max_wave_id;
        }
        let kiq_regs = ring_regs(hw, KIQ_INV_ENG, HDP_FLUSH_CP9, 0)?;
        let hpd_eop = self.hpd_eop_gpu;

        hw.with_submit(|hw, s| {
            if s.wb == crate::submit::wb::Writeback::EMPTY {
                return Err(Error::Busy);
            }

            let place =
                RingPlace { me: 0, pipe: 0, queue: 0, instance: 0, doorbell_index: Some(DOORBELL_GFX_RING0 << 1) };
            s.gfx[0].init(hw, &mut s.wb, "gfx_0.0.0", place, DEFAULT_HW_SUBMISSION)?;
            s.gfx[0].regs = gfx_regs;
            s.gfx[0].vm_inv_eng = GFX_INV_ENG;
            s.gfx[0].vm_hub = GFXHUB;

            for index in 0..NUM_COMPUTE_RINGS {
                let (pipe, queue) = compute_queue(index as u32);
                let place = RingPlace {
                    me: 1,
                    pipe,
                    queue,
                    instance: 0,
                    doorbell_index: Some((DOORBELL_MEC_RING0 + index as u32) << 1),
                };
                let ring = &mut s.compute[index];
                ring.eop_gpu_addr = hpd_eop + index as u64 * MEC_HPD_SIZE;
                ring.init(hw, &mut s.wb, COMPUTE_NAMES[index], place, DEFAULT_HW_SUBMISSION)?;
                ring.regs = compute_regs[index];
                ring.vm_inv_eng = COMPUTE_INV_ENG[index];
                ring.vm_hub = GFXHUB;
            }

            for ring in s.compute.iter_mut().chain(s.gfx.iter_mut()) {
                let mqd = hw.reserve_vram(PAGE_BYTES, PAGE_BYTES)?;
                ring.mqd_vram = mqd;
                ring.mqd_gpu_addr = hw.vram_gpu_address(mqd);
            }

            // The MES block initialises the KIQ ring itself; its registers come from here.
            s.kiq.regs = kiq_regs;
            s.kiq.vm_inv_eng = KIQ_INV_ENG;
            s.kiq.vm_hub = GFXHUB;
            Ok(())
        })
    }

    fn sw_fini(&mut self, hw: &mut C) -> Result<()> {
        hw.with_submit(|_, s| {
            for ring in s.gfx.iter_mut().chain(s.compute.iter_mut()) {
                ring.fini(&mut s.wb);
            }
        });
        Ok(())
    }

    /// gfx_v11_0_hw_init on PSP-loaded firmware.
    fn hw_init(&mut self, hw: &mut C) -> Result<()> {
        if let Some(vram) = self.cleaner_shader_vram {
            for (index, word) in CLEANER_SHADER.iter().enumerate() {
                write_vram32(hw, vram + index as u64 * 4, *word)?;
            }
        }

        step(1);
        Self::wait_for_rlc_autoload(hw)?;
        self.is_poweron = true;
        step(2);
        self.get_gb_addr_config(hw)?;
        step(3);
        self.config_gfx_rs64(hw)?;

        step(4);
        let config = hw.with_submit(|_, s| s.hub_config).ok_or(Error::NoDevice)?;
        Self::gfxhub_enable(hw, &config)?;

        step(5);
        golden(hw, gc::TCP_CNTL, TCP_CNTL_GOLDEN_MASK, TCP_CNTL_GOLDEN_VALUE)?;
        self.constants_init(hw)?;
        gc_doorbell_init(hw)?;
        Self::init_spm_vmid(hw)?;
        step(6);
        self.rlc_resume(hw)?;

        let restarting = hw.restarting();
        let this = *self;
        let start = if restarting { CpStart::PowerResume } else { CpStart::Boot };
        hw.with_submit(|hw, s| this.cp_resume(hw, s, start))?;

        step(15);
        Self::enable_cp_interrupts(hw)?;
        self.fault_interrupts = true;
        step(16);
        Ok(())
    }

    /// gfx_v11_0_hw_fini: unmap kernel queues through MES, stop MES, halt the CP and
    /// disable the GFXHUB.
    fn hw_fini(&mut self, hw: &mut C) -> Result<()> {
        Self::set_fault_interrupts(hw, false)?;
        self.fault_interrupts = false;
        Self::set_eop_interrupt(hw, 0, 0, false)?;
        for pipe in 0..NUM_PIPE_PER_MEC {
            Self::set_eop_interrupt(hw, 1, pipe, false)?;
        }

        hw.with_submit(|hw, s| {
            if s.mes.sched_ready && s.mes.enable_legacy_queue_map {
                // amdgpu_gfx_disable_kgq preempts the gfx queue; disable_kcq resets compute.
                let _ = mes11::unmap_legacy_queue(hw, s, RING_GFX0, mes11::PREEMPT_QUEUES, (0, 0));
                for index in 0..NUM_COMPUTE_RINGS as u32 {
                    let _ = mes11::unmap_legacy_queue(hw, s, RING_COMPUTE0 + index, mes11::RESET_QUEUES, (0, 0));
                }
            }
            let _ = mes11::kiq_hw_fini(hw, s);

            for id in [RING_GFX0, RING_KIQ].into_iter().chain((0..NUM_COMPUTE_RINGS as u32).map(|i| RING_COMPUTE0 + i))
            {
                s.set_ready(id, false);
            }
        });

        Self::cp_gfx_enable(hw, false)?;
        Self::cp_compute_enable(hw, false)?;
        Self::enable_gui_idle_interrupt(hw, false)?;
        vmhub::gart_disable(hw, &GFXHUB_REGS)?;
        self.is_poweron = false;
        Ok(())
    }

    fn suspend(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_fini(self, hw)
    }

    fn resume(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_init(self, hw)
    }

    /// gfx_v11_0_wait_for_idle: GRBM_STATUS GUI_ACTIVE clear.
    fn wait_for_idle(&mut self, hw: &mut C) -> Result<()> {
        for _ in 0..USEC_TIMEOUT {
            if gc::grbm_status::GUI_ACTIVE.get(hw.read(gc::GRBM_STATUS)?) == 0 {
                return Ok(());
            }
            hw.delay_us(1);
        }
        Err(Error::TimedOut)
    }

    fn set_clockgating_state(&mut self, hw: &mut C, state: GatingState) -> Result<()> {
        self.cg_flags = hw.gating_flags().0;
        self.update_clock_gating(hw, state == GatingState::Gate)
    }

    /// GC 11.0.0 power gating is GFXOFF, which the SMU grants.
    fn set_powergating_state(&mut self, hw: &mut C, state: GatingState) -> Result<()> {
        hw.gfx_off(state == GatingState::Gate);
        Ok(())
    }

    /// gfx_v11_0_get_clockgating_state.
    fn get_clockgating_state(&mut self, hw: &mut C) -> u64 {
        use gc::{rlc_cgcg_cgls_ctrl as ctrl, rlc_cgtt_mgcg_override as ovr};
        let mut flags = 0;

        if let Ok(data) = hw.read(gc::RLC_CGTT_MGCG_OVERRIDE) {
            for (field, flag) in [
                (ovr::GFXIP_MGCG_OVERRIDE, cg::GFX_MGCG),
                (ovr::GFXIP_REPEATER_FGCG_OVERRIDE, cg::REPEATER_FGCG),
                (ovr::GFXIP_FGCG_OVERRIDE, cg::GFX_FGCG),
                (ovr::PERFMON_CLOCK_STATE, cg::GFX_PERF_CLK),
            ] {
                if data & field.mask == 0 {
                    flags |= flag;
                }
            }
        }

        if let Ok(data) = hw.read(gc::RLC_CGCG_CGLS_CTRL) {
            if data & ctrl::CGCG_EN.mask != 0 {
                flags |= cg::GFX_CGCG;
            }
            if data & ctrl::CGLS_EN.mask != 0 {
                flags |= cg::GFX_CGLS;
            }
        }

        flags
    }
}

const COMPUTE_NAMES: [&str; NUM_COMPUTE_RINGS] =
    ["comp_1.0.0", "comp_1.1.0", "comp_1.2.0", "comp_1.3.0", "comp_1.0.1", "comp_1.1.1", "comp_1.2.1", "comp_1.3.1"];

/// The ring an EOP interrupt names: me, pipe and queue in ring_id (gfx_v11_0_eop_irq).
pub fn eop_ring(s: &SubmitState, ring_id: u32) -> Option<u32> {
    let me = (ring_id & 0x0c) >> 2;
    let pipe = ring_id & 0x03;
    let queue = (ring_id & 0x70) >> 4;

    match me {
        0 => s
            .gfx
            .iter()
            .position(|r| r.place.me == me && r.place.pipe == pipe && r.place.queue == queue)
            .map(|_| RING_GFX0),
        1 | 2 => s
            .compute
            .iter()
            .position(|r| r.place.me == me && r.place.pipe == pipe && r.place.queue == queue)
            .map(|index| RING_COMPUTE0 + index as u32),
        _ => None,
    }
}
