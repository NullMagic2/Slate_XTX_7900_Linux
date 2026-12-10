//! Module: slate_xtx::ip::vcn4
//! Purpose: VCN 4.0 on Navi 31, two instances with one unified ring each: buffers, the
//! DPG start and stop with the indirect SRAM PSP loads, pause, power gating state, the
//! unified ring callbacks, the ring test and the per-ring reset (RC06).
//! Created: 2026-12-09
//! Ported from: vcn_v4_0.c (fw_shared_init, sw_init, hw_init, hw_fini, suspend, resume,
//! mc_resume_dpg_mode, disable_clock_gating_dpg_mode, enable_ras, start_dpg_mode, start,
//! stop_dpg_mode, stop, pause_dpg_mode, unified ring pointers, set_pg_state, ring_reset),
//! vcn_v2_0.c (enc ring emitters), amdgpu_vcn.c (sw_init, resume, enc_ring_test_ring,
//! psp_update_sram) and amdgpu_vcn.h, Linux 7.4-rc6.
//! Architecture: Navi 31 has VCN_DPG in its pg_flags and loads firmware through PSP, so
//! every start goes through start_dpg_mode with indirect SRAM. The SRAM table is written
//! straight into its VRAM buffer and handed to PSP as VCN0_RAM or VCN1_RAM. PSP is another
//! block, so starting an instance takes a loader callback; the lifecycle only programs
//! doorbells and leaves the instances gated, and the first ungate happens in
//! first_use_test (upstream's ring test through begin_use) and in the reset paths.

use super::gfx11::{MMHUB, USEC_TIMEOUT};
use super::gmc11::TMZ_ENABLED;
use super::soc21::vcn_doorbell_range;
use super::Hardware;
use crate::device::ip::{BlockType, IpBlock, LifecycleHooks};
use crate::error::{Error, Result};
use crate::firmware::catalog::vcn_fw_instances;
use crate::firmware::ucode::UcodeId;
use crate::regs::gc_11_0_0 as gc;
use crate::regs::vcn_4_0_0 as vcn;
use crate::regs::{resolve, Reg};
use crate::submit::ib::{IbAlloc, JobDesc, IB_TEST_TIMEOUT_US};
use crate::submit::ring::{IbRef, Ring, RingFuncs, RingPlace, RingType, DEFAULT_HW_SUBMISSION};
use crate::submit::state::{SubmitState, RING_VCN0};
use crate::submit::{read_vram32, write_vram32, GpuMemory, RingHardware};

pub const NUM_VCN_INSTANCES: usize = 2;

/// AMDGPU_VCN_STACK_SIZE and AMDGPU_VCN_CONTEXT_SIZE.
pub const STACK_SIZE: u32 = 128 * 1024;
pub const CONTEXT_SIZE: u32 = 512 * 1024;
/// sizeof(struct amdgpu_vcn4_fw_shared) is 148 bytes, one GPU page once aligned.
pub const FW_SHARED_SIZE: u32 = 4096;
/// The vcpu buffer with PSP loading: stack, context, then fw_shared at the end.
pub const VCPU_BO_SIZE: u64 = STACK_SIZE as u64 + CONTEXT_SIZE as u64 + FW_SHARED_SIZE as u64;
/// The DPG SRAM buffer: 64 * 2 * 4 bytes, so 64 offset/value pairs.
pub const DPG_SRAM_BYTES: u64 = 64 * 2 * 4;
const DPG_SRAM_DWORDS: u32 = (DPG_SRAM_BYTES / 4) as u32;
const BUFFER_ALIGN: u64 = 4096;

/// Byte offsets in struct amdgpu_vcn4_fw_shared.
const FW_SHARED_PRESENT_FLAG_0: u64 = 0;
const FW_SHARED_SQ_IS_ENABLED: u64 = 16;
const FW_SHARED_SQ_QUEUE_MODE: u64 = 17;
const FW_SHARED_SMU_INTERFACE_TYPE: u64 = 120;
/// struct amdgpu_fw_shared_fw_logging inside amdgpu_vcn4_fw_shared.
const FW_SHARED_LOG_ENABLED: u64 = 32;
const FW_SHARED_LOG_ADDR_LO: u64 = 36;
const FW_SHARED_LOG_ADDR_HI: u64 = 40;
const FW_SHARED_LOG_SIZE: u64 = 44;
/// AMDGPU_VCNFW_LOG_SIZE and AMDGPU_VCN_FW_LOGGING_FLAG.
pub const FW_LOG_SIZE: u32 = 32 * 1024;
const FW_LOGGING_FLAG: u32 = 1 << 10;
/// struct amdgpu_vcn_fwlog at the start of the log: read and write pointers, buffer and
/// header sizes, the wrapped flag; the header is 20 bytes.
const LOG_RPTR: u64 = 0;
const LOG_WPTR: u64 = 4;
const LOG_BUFFER_SIZE: u64 = 8;
const LOG_HEADER_SIZE: u64 = 12;
const LOG_WRAPPED: u64 = 16;
const LOG_HEADER_BYTES: u32 = 20;
/// AMDGPU_FW_SHARED_FLAG_0_UNIFIED_QUEUE and AMDGPU_VCN_SMU_DPM_INTERFACE_FLAG.
const FLAG_0_UNIFIED_QUEUE: u32 = 1 << 2;
const SMU_DPM_INTERFACE_FLAG: u32 = 1 << 11;
const SMU_DPM_INTERFACE_DGPU: u8 = 0;
/// enum fw_queue_mode.
pub const FW_QUEUE_RING_RESET: u8 = 1;
pub const FW_QUEUE_DPG_HOLD_OFF: u8 = 2;

/// AMDGPU_NAVI10_DOORBELL64_VCN0_1 (64-bit index; VCN doorbells are 32-bit dwords).
pub const DOORBELL64_VCN0_1: u32 = 0x188;
/// MMHUB invalidation engines amdgpu_gmc_allocate_vm_inv_eng gives the two unified
/// rings (the first free ones of the MMHUB bitmap, in ring order).
const VCN_INV_ENG: [u32; NUM_VCN_INSTANCES] = [0, 1];

/// The doorbell range base of an instance (vcn_ring0_1 << 1) + 8 * i.
pub const fn doorbell_range_base(instance: u32) -> u32 {
    (DOORBELL64_VCN0_1 << 1) + 8 * instance
}

/// The unified ring's doorbell: (vcn_ring0_1 << 1) + 2 + 8 * i.
pub const fn ring_doorbell(instance: u32) -> u32 {
    (DOORBELL64_VCN0_1 << 1) + 2 + 8 * instance
}

/// SOC15_DPG_MODE_OFFSET windows (vcn_v4_0.c and amdgpu_vcn.h).
const VCN_VID_SOC_ADDRESS_2_0: u32 = 0x1fb00;
const VCN1_VID_SOC_ADDRESS_3_0: u32 = 0x48300;
const VCN_AON_SOC_ADDRESS_2_0: u32 = 0x1f800;
const VCN1_AON_SOC_ADDRESS_3_0: u32 = 0x48000;
const VCN_VID_IP_ADDRESS_2_0: u32 = 0x0;
const VCN_AON_IP_ADDRESS_2_0: u32 = 0x30000;
const VID_WINDOW_BYTES: u32 = 0x2600;
const AON_WINDOW_BYTES: u32 = 0x600;
const SOC_ADDRESS_MASK: u32 = 0xFFFFF;

/// VCN_ENC_CMD_* (amdgpu_vcn.h).
pub const ENC_CMD_NO_OP: u32 = 0x0;
pub const ENC_CMD_END: u32 = 0x1;
pub const ENC_CMD_IB: u32 = 0x2;
pub const ENC_CMD_FENCE: u32 = 0x3;
pub const ENC_CMD_TRAP: u32 = 0x4;
pub const ENC_CMD_REG_WRITE: u32 = 0xb;
pub const ENC_CMD_REG_WAIT: u32 = 0xc;

/// IH client ids of the two instances (amdgpu_ih_clientid_vcns) and the unified trap.
pub const IH_CLIENT_VCN: [u32; NUM_VCN_INSTANCES] = [0x10, 0x0e];
pub const SRC_UVD_ENC_GENERAL_PURPOSE: u32 = 119;

/// UVD_PGFSM_CONFIG__UVDM_UVDU_PWR_ON, the power status pause waits for.
const UVDM_UVDU_PWR_ON: u32 = 2;
/// The LMI write-clean timer and MIF request count start_dpg_mode programs.
const LMI_WRITE_CLEAN_TIMER: u32 = 8;
const LMI_CTRL_DISABLE_ON_FWV_FAIL: u32 = 0x0010_0000;
const PRB_TIMEOUT_VAL: u32 = 0xFF;
const RE_OFLD_MIF_WR_REQ_NUM: u32 = 0x1f;
const MPC_REPLACEMENT_MODE: u32 = 0x2;

/// One instance's buffers: the vcpu buffer (fw_shared at its end) and the SRAM table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcnBuffers {
    pub vcpu_vram: u64,
    pub vcpu_gpu: u64,
    pub fw_shared_vram: u64,
    pub fw_shared_gpu: u64,
    pub sram_vram: u64,
    pub sram_gpu: u64,
    /// The firmware log right after fw_shared (vcnfw_log), zero bytes when it is off.
    pub log_bytes: u32,
}

impl VcnBuffers {
    /// The vcpu buffer's size: stack, context, fw_shared and the firmware log.
    pub const fn vcpu_bytes(&self) -> u64 {
        VCPU_BO_SIZE + self.log_bytes as u64
    }

    pub const fn log_vram(&self) -> u64 {
        self.fw_shared_vram + FW_SHARED_SIZE as u64
    }

    pub const fn log_gpu(&self) -> u64 {
        self.fw_shared_gpu + FW_SHARED_SIZE as u64
    }
}

/// Per-instance state (struct amdgpu_vcn_inst): present unless harvested, gated or not
/// (cur_state starts at AMD_PG_STATE_GATE), the DPG pause state and fw_shared queue_mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcnInstance {
    pub present: bool,
    pub buffers: Option<VcnBuffers>,
    pub ungated: bool,
    pub paused: bool,
    pub queue_mode: u8,
    /// Dwords written to the SRAM table since start_dpg_mode began.
    pub sram_dwords: u32,
}

/// What a start or stop needs besides registers and memory: whether the SMU takes
/// VCN power messages (adev->pm.dpm_enabled) and whether VCN RAS is supported.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcnPolicy {
    pub dpm_enabled: bool,
    pub ras_supported: bool,
    /// The vcnfw_log parameter: the firmware writes its log for debugfs (off by default).
    pub fw_log: bool,
}

/// PSP's psp_execute_ip_fw_load for the DPG SRAM table: ucode id, GPU address, bytes.
pub type SramLoader<'a, H> = &'a mut dyn FnMut(&mut H, UcodeId, u64, u32) -> Result<()>;

/// What VCN needs from the device.
pub trait VcnContext: Hardware + GpuMemory + LifecycleHooks {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R;
    fn vcn_policy(&self) -> VcnPolicy;
    /// amdgpu_dpm_enable_vcn: SMU PowerUpVcn or PowerDownVcn for an instance.
    fn set_vcn_power(&mut self, instance: u32, on: bool) -> Result<()>;
}

/// The register dword of reg on one VCN instance.
pub fn reg_dword<H: Hardware + ?Sized>(hw: &H, register: Reg, instance: u32) -> Result<u32> {
    resolve(hw.ip_map(), register, instance as u8).map_err(|_| Error::NoDevice)
}

pub fn rreg<H: Hardware + ?Sized>(hw: &mut H, register: Reg, instance: u32) -> Result<u32> {
    let dword = reg_dword(hw, register, instance)?;
    hw.read_dword(dword)
}

pub fn wreg<H: Hardware + ?Sized>(hw: &mut H, register: Reg, instance: u32, value: u32) -> Result<()> {
    let dword = reg_dword(hw, register, instance)?;
    hw.write_dword(dword, value)
}

/// WREG32_P: keeps the bits in mask, takes the rest from value.
pub fn wreg_p<H: Hardware + ?Sized>(hw: &mut H, register: Reg, instance: u32, value: u32, mask: u32) -> Result<()> {
    let current = rreg(hw, register, instance)?;
    wreg(hw, register, instance, (current & mask) | (value & !mask))
}

/// SOC15_WAIT_ON_RREG: polls for usec_timeout microseconds.
pub fn wait_on<H: Hardware + ?Sized>(hw: &mut H, register: Reg, instance: u32, expected: u32, mask: u32) -> Result<()> {
    for _ in 0..USEC_TIMEOUT {
        if rreg(hw, register, instance)? & mask == expected {
            return Ok(());
        }
        hw.delay_us(1);
    }

    Err(Error::TimedOut)
}

/// SOC15_DPG_MODE_OFFSET: the VCN-internal dword offset of a register.
pub fn dpg_offset<H: Hardware + ?Sized>(hw: &H, register: Reg, instance: u32) -> Result<u32> {
    let address = (reg_dword(hw, register, instance)? << 2) & SOC_ADDRESS_MASK;
    let within = |start: u32, size: u32| address >= start && address < start + size;

    let internal = if within(VCN_VID_SOC_ADDRESS_2_0, VID_WINDOW_BYTES) {
        address - VCN_VID_SOC_ADDRESS_2_0 + VCN_VID_IP_ADDRESS_2_0
    } else if within(VCN_AON_SOC_ADDRESS_2_0, AON_WINDOW_BYTES) {
        address - VCN_AON_SOC_ADDRESS_2_0 + VCN_AON_IP_ADDRESS_2_0
    } else if within(VCN1_VID_SOC_ADDRESS_3_0, VID_WINDOW_BYTES) {
        address - VCN1_VID_SOC_ADDRESS_3_0 + VCN_VID_IP_ADDRESS_2_0
    } else if within(VCN1_AON_SOC_ADDRESS_3_0, AON_WINDOW_BYTES) {
        address - VCN1_AON_SOC_ADDRESS_3_0 + VCN_AON_IP_ADDRESS_2_0
    } else {
        address
    };

    Ok(internal >> 2)
}

/// WREG32_SOC15_DPG_MODE with mask_en 0: a pair in the SRAM table when indirect,
/// otherwise a write through the LMA mailbox. offset_instance is the instance the
/// offset is computed on (enable_ras always uses 0, as upstream).
fn dpg_write<H: Hardware + GpuMemory>(
    hw: &mut H,
    state: &mut VcnInstance,
    instance: u32,
    offset_instance: u32,
    register: Reg,
    value: u32,
    indirect: bool,
) -> Result<()> {
    let offset = dpg_offset(hw, register, offset_instance)?;

    if indirect {
        let buffers = state.buffers.ok_or(Error::NoDevice)?;
        if state.sram_dwords + 2 > DPG_SRAM_DWORDS {
            return Err(Error::OutOfMemory);
        }
        let at = buffers.sram_vram + state.sram_dwords as u64 * 4;
        write_vram32(hw, at, offset)?;
        write_vram32(hw, at + 4, value)?;
        state.sram_dwords += 2;
        return Ok(());
    }

    use vcn::uvd_dpg_lma_ctl as lma;
    wreg(hw, vcn::UVD_DPG_LMA_DATA, instance, value)?;
    wreg(hw, vcn::UVD_DPG_LMA_CTL, instance, lma::READ_WRITE.set(0, 1) | lma::READ_WRITE_ADDR.set(0, offset))
}

fn write_fw_shared_byte<H: GpuMemory + ?Sized>(hw: &mut H, state: &VcnInstance, offset: u64, value: u8) -> Result<()> {
    let buffers = state.buffers.ok_or(Error::NoDevice)?;
    hw.write_vram(buffers.fw_shared_vram + offset, &[value])
}

fn set_queue_mode<H: GpuMemory + ?Sized>(hw: &mut H, state: &mut VcnInstance, mode: u8) -> Result<()> {
    state.queue_mode = mode;
    write_fw_shared_byte(hw, state, FW_SHARED_SQ_QUEUE_MODE, mode)
}

/// vcn_v4_0_fw_shared_init on dGPU 4.0.0, with amdgpu_vcn_fwlog_init when the log is on.
fn fw_shared_init<H: GpuMemory + ?Sized>(hw: &mut H, state: &mut VcnInstance) -> Result<()> {
    let buffers = state.buffers.ok_or(Error::NoDevice)?;
    let mut flags = FLAG_0_UNIFIED_QUEUE | SMU_DPM_INTERFACE_FLAG;
    if buffers.log_bytes != 0 {
        flags |= FW_LOGGING_FLAG;
    }

    write_vram32(hw, buffers.fw_shared_vram + FW_SHARED_PRESENT_FLAG_0, flags)?;
    write_fw_shared_byte(hw, state, FW_SHARED_SQ_IS_ENABLED, 1)?;
    write_fw_shared_byte(hw, state, FW_SHARED_SMU_INTERFACE_TYPE, SMU_DPM_INTERFACE_DGPU)?;

    if buffers.log_bytes != 0 {
        let log = buffers.log_gpu();
        write_fw_shared_byte(hw, state, FW_SHARED_LOG_ENABLED, 1)?;
        write_vram32(hw, buffers.fw_shared_vram + FW_SHARED_LOG_ADDR_LO, log as u32)?;
        write_vram32(hw, buffers.fw_shared_vram + FW_SHARED_LOG_ADDR_HI, (log >> 32) as u32)?;
        write_vram32(hw, buffers.fw_shared_vram + FW_SHARED_LOG_SIZE, buffers.log_bytes)?;

        let header = buffers.log_vram();
        write_vram32(hw, header + LOG_HEADER_SIZE, LOG_HEADER_BYTES)?;
        write_vram32(hw, header + LOG_BUFFER_SIZE, buffers.log_bytes)?;
        write_vram32(hw, header + LOG_RPTR, LOG_HEADER_BYTES)?;
        write_vram32(hw, header + LOG_WPTR, LOG_HEADER_BYTES)?;
        hw.write_vram(header + LOG_WRAPPED, &[0])?;
    }
    Ok(())
}

/// amdgpu_debugfs_vcn_fwlog_read: copies the unread part of an instance's firmware log
/// into out (one or two pieces around the wrap) and moves the read pointer past it.
/// EFAULT when the log is off or its pointers are out of range, as upstream.
pub fn read_fw_log<H: GpuMemory + ?Sized>(hw: &mut H, state: &VcnInstance, out: &mut [u8]) -> Result<usize> {
    let buffers = state.buffers.filter(|buffers| buffers.log_bytes != 0).ok_or(Error::Fault)?;
    let log = buffers.log_vram();
    let size = buffers.log_bytes;
    let mut read = read_vram32(hw, log + LOG_RPTR)?;
    let write = read_vram32(hw, log + LOG_WPTR)?;
    let header = read_vram32(hw, log + LOG_HEADER_SIZE)?;

    if read > size || write > size {
        return Err(Error::Fault);
    }
    let wanted = out.len() as u32;
    if wanted == 0 || read == write {
        return Ok(0);
    }

    let mut pieces = [0u32; 2];
    if write > read {
        pieces[0] = wanted.min(write - read);
    } else {
        pieces[0] = size - read;
        let available = pieces[0] + write - header;
        if wanted > available {
            pieces[1] = write - header;
        } else if wanted > pieces[0] {
            pieces[1] = wanted - pieces[0];
        } else {
            pieces[0] = wanted;
        }
    }

    let mut done = 0usize;
    for piece in pieces.into_iter().filter(|piece| *piece != 0) {
        if read == size {
            read = header;
        }
        let target = out.get_mut(done..done + piece as usize).ok_or(Error::Fault)?;
        hw.read_vram(log + read as u64, target)?;
        done += piece as usize;
        read += piece;
    }

    write_vram32(hw, log + LOG_RPTR, read)?;
    Ok(done)
}

/// vcn_v4_0_mc_resume_dpg_mode with PSP loading: the firmware window is PSP's when
/// indirect, else the TMR copy of the instance's ucode (tmr_address).
fn mc_resume_dpg_mode<H: Hardware + GpuMemory>(
    hw: &mut H,
    state: &mut VcnInstance,
    instance: u32,
    indirect: bool,
    tmr_address: u64,
    fw_size: u32,
    gb_addr_config: u32,
) -> Result<()> {
    let buffers = state.buffers.ok_or(Error::NoDevice)?;
    let write = |hw: &mut H, state: &mut VcnInstance, register: Reg, value: u32| {
        dpg_write(hw, state, instance, instance, register, value, indirect)
    };

    // Cache window 0: firmware.
    let (fw_low, fw_high) = if indirect { (0, 0) } else { (tmr_address as u32, (tmr_address >> 32) as u32) };
    write(hw, state, vcn::UVD_LMI_VCPU_CACHE_64BIT_BAR_LOW, fw_low)?;
    write(hw, state, vcn::UVD_LMI_VCPU_CACHE_64BIT_BAR_HIGH, fw_high)?;
    write(hw, state, vcn::UVD_VCPU_CACHE_OFFSET0, 0)?;
    write(hw, state, vcn::UVD_VCPU_CACHE_SIZE0, if indirect { 0 } else { fw_size })?;

    // Cache window 1: stack (offset 0 with PSP loading).
    let stack = buffers.vcpu_gpu;
    let (stack_low, stack_high) = if indirect { (0, 0) } else { (stack as u32, (stack >> 32) as u32) };
    write(hw, state, vcn::UVD_LMI_VCPU_CACHE1_64BIT_BAR_LOW, stack_low)?;
    write(hw, state, vcn::UVD_LMI_VCPU_CACHE1_64BIT_BAR_HIGH, stack_high)?;
    write(hw, state, vcn::UVD_VCPU_CACHE_OFFSET1, 0)?;
    write(hw, state, vcn::UVD_VCPU_CACHE_SIZE1, STACK_SIZE)?;

    // Cache window 2: context.
    let context = buffers.vcpu_gpu + STACK_SIZE as u64;
    write(hw, state, vcn::UVD_LMI_VCPU_CACHE2_64BIT_BAR_LOW, context as u32)?;
    write(hw, state, vcn::UVD_LMI_VCPU_CACHE2_64BIT_BAR_HIGH, (context >> 32) as u32)?;
    write(hw, state, vcn::UVD_VCPU_CACHE_OFFSET2, 0)?;
    write(hw, state, vcn::UVD_VCPU_CACHE_SIZE2, CONTEXT_SIZE)?;

    // Non-cache window: fw_shared.
    write(hw, state, vcn::UVD_LMI_VCPU_NC0_64BIT_BAR_LOW, buffers.fw_shared_gpu as u32)?;
    write(hw, state, vcn::UVD_LMI_VCPU_NC0_64BIT_BAR_HIGH, (buffers.fw_shared_gpu >> 32) as u32)?;
    write(hw, state, vcn::UVD_VCPU_NONCACHE_OFFSET0, 0)?;
    write(hw, state, vcn::UVD_VCPU_NONCACHE_SIZE0, FW_SHARED_SIZE)?;

    // Global tiling.
    write(hw, state, vcn::UVD_GFX10_ADDR_CONFIG, gb_addr_config)
}

/// vcn_v4_0_enable_ras.
fn enable_ras<H: Hardware + GpuMemory>(
    hw: &mut H,
    state: &mut VcnInstance,
    instance: u32,
    indirect: bool,
    supported: bool,
) -> Result<()> {
    if !supported {
        return Ok(());
    }

    use vcn::vcn_ras_cntl as ras;
    let value = ras::VCPU_VCODEC_REARM.mask
        | ras::VCPU_VCODEC_IH_EN.mask
        | ras::VCPU_VCODEC_PMI_EN.mask
        | ras::VCPU_VCODEC_STALL_EN.mask;
    dpg_write(hw, state, instance, 0, vcn::VCN_RAS_CNTL, value, indirect)?;
    dpg_write(hw, state, instance, 0, vcn::UVD_SYS_INT_EN, vcn::uvd_sys_int_en::RASCNTL_VCPU_VCODEC_EN.mask, indirect)
}

/// Everything start_dpg_mode takes besides the instance.
pub struct StartInputs<'a, H> {
    pub indirect: bool,
    pub ras_supported: bool,
    pub gb_addr_config: u32,
    pub tmr_address: u64,
    pub fw_size: u32,
    pub load: SramLoader<'a, H>,
}

/// vcn_v4_0_start_dpg_mode.
pub fn start_dpg_mode<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    state: &mut VcnInstance,
    instance: u32,
    inputs: &mut StartInputs<'_, H>,
) -> Result<()> {
    use vcn::uvd_power_status as power;
    let indirect = inputs.indirect;

    // Register anti-hang off, then dynamic power gating on.
    wreg_p(hw, vcn::UVD_POWER_STATUS, instance, 1, !power::UVD_POWER_STATUS.mask)?;
    let value = rreg(hw, vcn::UVD_POWER_STATUS, instance)? | power::UVD_PG_MODE.mask | power::UVD_PG_EN.mask;
    wreg(hw, vcn::UVD_POWER_STATUS, instance, value)?;

    if indirect {
        state.sram_dwords = 0;
    }

    // disable_clock_gating_dpg_mode returns at once: Navi 31 has VCN_MGCG in cg_flags.

    let write = |hw: &mut H, state: &mut VcnInstance, register: Reg, value: u32| {
        dpg_write(hw, state, instance, instance, register, value, indirect)
    };

    use vcn::uvd_vcpu_cntl as vcpu;
    let clock = vcpu::PRB_TIMEOUT_VAL.set(0, PRB_TIMEOUT_VAL) | vcpu::CLK_EN.mask;
    write(hw, state, vcn::UVD_VCPU_CNTL, clock | vcpu::BLK_RST.mask)?;
    write(hw, state, vcn::UVD_MASTINT_EN, 0)?;

    use vcn::uvd_lmi_ctrl as lmi;
    let lmi_ctrl = lmi::WRITE_CLEAN_TIMER_EN.mask
        | lmi::REQ_MODE.mask
        | lmi::CRC_RESET.mask
        | lmi::MASK_MC_URGENT.mask
        | lmi::DATA_COHERENCY_EN.mask
        | lmi::VCPU_DATA_COHERENCY_EN.mask
        | lmi::WRITE_CLEAN_TIMER.set(0, LMI_WRITE_CLEAN_TIMER)
        | LMI_CTRL_DISABLE_ON_FWV_FAIL;
    write(hw, state, vcn::UVD_LMI_CTRL, lmi_ctrl)?;

    write(hw, state, vcn::UVD_MPC_CNTL, vcn::uvd_mpc_cntl::REPLACEMENT_MODE.set(0, MPC_REPLACEMENT_MODE))?;

    use vcn::uvd_mpc_set_muxa0 as muxa;
    let mux_a = muxa::VARA_1.set(0, 1) | muxa::VARA_2.set(0, 2) | muxa::VARA_3.set(0, 3) | muxa::VARA_4.set(0, 4);
    write(hw, state, vcn::UVD_MPC_SET_MUXA0, mux_a)?;
    use vcn::uvd_mpc_set_muxb0 as muxb;
    let mux_b = muxb::VARB_1.set(0, 1) | muxb::VARB_2.set(0, 2) | muxb::VARB_3.set(0, 3) | muxb::VARB_4.set(0, 4);
    write(hw, state, vcn::UVD_MPC_SET_MUXB0, mux_b)?;
    use vcn::uvd_mpc_set_mux as mux;
    write(hw, state, vcn::UVD_MPC_SET_MUX, mux::SET_0.set(0, 0) | mux::SET_1.set(0, 1) | mux::SET_2.set(0, 2))?;

    mc_resume_dpg_mode(hw, state, instance, indirect, inputs.tmr_address, inputs.fw_size, inputs.gb_addr_config)?;

    let write = |hw: &mut H, state: &mut VcnInstance, register: Reg, value: u32| {
        dpg_write(hw, state, instance, instance, register, value, indirect)
    };
    write(hw, state, vcn::UVD_VCPU_CNTL, clock)?;
    write(hw, state, vcn::UVD_LMI_CTRL2, vcn::uvd_lmi_ctrl2::RE_OFLD_MIF_WR_REQ_NUM.set(0, RE_OFLD_MIF_WR_REQ_NUM))?;

    enable_ras(hw, state, instance, indirect, inputs.ras_supported)?;

    dpg_write(hw, state, instance, instance, vcn::UVD_MASTINT_EN, vcn::uvd_mastint_en::VCPU_EN.mask, indirect)?;

    if indirect {
        // amdgpu_vcn_psp_update_sram.
        let buffers = state.buffers.ok_or(Error::NoDevice)?;
        let id = if instance == 0 { UcodeId::Vcn0Ram } else { UcodeId::Vcn1Ram };
        (inputs.load)(hw, id, buffers.sram_gpu, state.sram_dwords * 4)?;
    }

    let ring = &mut s.vcn[instance as usize];
    wreg(hw, vcn::UVD_RB_BASE_LO, instance, ring.gpu_addr as u32)?;
    wreg(hw, vcn::UVD_RB_BASE_HI, instance, (ring.gpu_addr >> 32) as u32)?;
    wreg(hw, vcn::UVD_RB_SIZE, instance, ring.ring_size / 4)?;

    use vcn::vcn_rb_enable as rb;
    let enable = rreg(hw, vcn::VCN_RB_ENABLE, instance)? & !rb::RB1_EN.mask;
    wreg(hw, vcn::VCN_RB_ENABLE, instance, enable)?;
    set_queue_mode(hw, state, state.queue_mode | FW_QUEUE_RING_RESET)?;
    wreg(hw, vcn::UVD_RB_RPTR, instance, 0)?;
    wreg(hw, vcn::UVD_RB_WPTR, instance, 0)?;

    let rptr = rreg(hw, vcn::UVD_RB_RPTR, instance)?;
    wreg(hw, vcn::UVD_RB_WPTR, instance, rptr)?;
    ring.wptr = rreg(hw, vcn::UVD_RB_WPTR, instance)? as u64;

    let enable = rreg(hw, vcn::VCN_RB_ENABLE, instance)? | rb::RB1_EN.mask;
    wreg(hw, vcn::VCN_RB_ENABLE, instance, enable)?;
    set_queue_mode(hw, state, state.queue_mode & !(FW_QUEUE_RING_RESET | FW_QUEUE_DPG_HOLD_OFF))?;

    use vcn::vcn_rb1_db_ctrl as db;
    let doorbell = ring.place.doorbell_index.unwrap_or(0);
    wreg(hw, vcn::VCN_RB1_DB_CTRL, instance, db::OFFSET.set(0, doorbell) | db::EN.mask)?;

    // One read-back so every write has landed.
    rreg(hw, vcn::UVD_STATUS, instance).map(|_| ())
}

/// vcn_v4_0_pause_dpg_mode.
pub fn pause_dpg_mode<H: Hardware + ?Sized>(
    hw: &mut H,
    state: &mut VcnInstance,
    instance: u32,
    pause: bool,
) -> Result<()> {
    use vcn::uvd_dpg_pause as dpg;
    use vcn::uvd_power_status as power;

    if state.paused == pause {
        return Ok(());
    }

    let mut value = rreg(hw, vcn::UVD_DPG_PAUSE, instance)? & !dpg::NJ_PAUSE_DPG_ACK.mask;
    if pause {
        if wait_on(hw, vcn::UVD_POWER_STATUS, instance, 1, power::UVD_POWER_STATUS.mask).is_ok() {
            value |= dpg::NJ_PAUSE_DPG_REQ.mask;
            wreg(hw, vcn::UVD_DPG_PAUSE, instance, value)?;
            let _ = wait_on(hw, vcn::UVD_DPG_PAUSE, instance, dpg::NJ_PAUSE_DPG_ACK.mask, dpg::NJ_PAUSE_DPG_ACK.mask);
            let _ = wait_on(hw, vcn::UVD_POWER_STATUS, instance, UVDM_UVDU_PWR_ON, power::UVD_POWER_STATUS.mask);
        }
    } else {
        value &= !dpg::NJ_PAUSE_DPG_REQ.mask;
        wreg(hw, vcn::UVD_DPG_PAUSE, instance, value)?;
    }

    state.paused = pause;
    Ok(())
}

/// vcn_v4_0_stop_dpg_mode. The waits time out on a hung ring and the stop goes on, as
/// upstream ignores them; that is what lets a ring reset clear a stuck decode.
pub fn stop_dpg_mode<H: Hardware + ?Sized>(hw: &mut H, state: &mut VcnInstance, instance: u32) -> Result<()> {
    use vcn::uvd_power_status as power;

    pause_dpg_mode(hw, state, instance, false)?;
    let _ = wait_on(hw, vcn::UVD_POWER_STATUS, instance, 1, power::UVD_POWER_STATUS.mask);

    let wptr = rreg(hw, vcn::UVD_RB_WPTR, instance)?;
    let _ = wait_on(hw, vcn::UVD_RB_RPTR, instance, wptr, 0xFFFF_FFFF);
    let _ = wait_on(hw, vcn::UVD_POWER_STATUS, instance, 1, power::UVD_POWER_STATUS.mask);

    wreg_p(hw, vcn::UVD_POWER_STATUS, instance, 0, !power::UVD_PG_MODE.mask)?;
    rreg(hw, vcn::UVD_STATUS, instance).map(|_| ())
}

/// The VCN block: both instances, and whether start uses the indirect SRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vcn4 {
    pub instances: [VcnInstance; NUM_VCN_INSTANCES],
    pub indirect_sram: bool,
    pub gb_addr_config: u32,
    pub policy: VcnPolicy,
    /// adev->vcn.workload_profile_active: the video power profile is held (VD03).
    pub workload_profile_active: bool,
}

impl Default for Vcn4 {
    fn default() -> Vcn4 {
        Vcn4::EMPTY
    }
}

/// What starting an instance needs from PSP: the SRAM loader and, for direct DPG
/// writes, the TMR copy of the instance's firmware.
pub struct PspAccess<'a, H> {
    pub load: SramLoader<'a, H>,
    pub tmr_address: [u64; NUM_VCN_INSTANCES],
    pub fw_size: u32,
}

impl Vcn4 {
    pub const EMPTY: Vcn4 = Vcn4 {
        instances: [VcnInstance {
            present: false,
            buffers: None,
            ungated: false,
            paused: false,
            queue_mode: 0,
            sram_dwords: 0,
        }; NUM_VCN_INSTANCES],
        // amdgpu_vcn_sw_init: PSP loading with VCN_DPG in pg_flags.
        indirect_sram: true,
        gb_addr_config: 0,
        policy: VcnPolicy { dpm_enabled: false, ras_supported: false, fw_log: false },
        workload_profile_active: false,
    };

    /// vcn_v4_0_start: SMU power-up when DPM runs, then start_dpg_mode.
    pub fn start<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        instance: u32,
        psp: &mut PspAccess<'_, H>,
        power: &mut dyn FnMut(&mut H, u32, bool) -> Result<()>,
    ) -> Result<()> {
        let state = self.instances.get_mut(instance as usize).ok_or(Error::InvalidArgument)?;
        if !state.present {
            return Ok(());
        }

        if self.policy.dpm_enabled {
            power(hw, instance, true)?;
        }

        let mut inputs = StartInputs {
            indirect: self.indirect_sram,
            ras_supported: self.policy.ras_supported,
            gb_addr_config: self.gb_addr_config,
            tmr_address: psp.tmr_address[instance as usize],
            fw_size: psp.fw_size,
            load: &mut *psp.load,
        };
        start_dpg_mode(hw, s, state, instance, &mut inputs)
    }

    /// vcn_v4_0_stop: hold the firmware off, stop DPG, then SMU power-down.
    pub fn stop<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        instance: u32,
        power: &mut dyn FnMut(&mut H, u32, bool) -> Result<()>,
    ) -> Result<()> {
        let state = self.instances.get_mut(instance as usize).ok_or(Error::InvalidArgument)?;
        if !state.present {
            return Ok(());
        }

        set_queue_mode(hw, state, state.queue_mode | FW_QUEUE_DPG_HOLD_OFF)?;
        stop_dpg_mode(hw, state, instance)?;

        if self.policy.dpm_enabled {
            power(hw, instance, false)?;
        }
        Ok(())
    }

    /// vcn_v4_0_set_pg_state: gate stops, ungate starts; the state moves only on success.
    pub fn set_pg_state<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        instance: u32,
        gate: bool,
        psp: &mut PspAccess<'_, H>,
        power: &mut dyn FnMut(&mut H, u32, bool) -> Result<()>,
    ) -> Result<()> {
        let state = self.instances.get(instance as usize).ok_or(Error::InvalidArgument)?;
        if state.ungated != gate {
            return Ok(());
        }

        if gate {
            self.stop(hw, instance, power)?;
        } else {
            self.start(hw, s, instance, psp, power)?;
        }

        self.instances[instance as usize].ungated = !gate;
        s.set_power_gated(RING_VCN0 + instance, gate);
        Ok(())
    }

    pub fn is_gated(&self, instance: u32) -> bool {
        self.instances.get(instance as usize).is_none_or(|state| !state.ungated)
    }

    /// Upstream's first ring test in hw_init and the IB test of amdgpu_ib_ring_tests, each
    /// through begin_use, run in one ungated window; the idle work would gate it after.
    /// The ring is ready only if both passed.
    pub fn first_use_test<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        psp: &mut PspAccess<'_, H>,
        power: &mut dyn FnMut(&mut H, u32, bool) -> Result<()>,
    ) -> Result<()> {
        let mut result = Ok(());

        for instance in 0..NUM_VCN_INSTANCES as u32 {
            if !self.instances[instance as usize].present {
                continue;
            }

            let tested = self
                .set_pg_state(hw, s, instance, false, psp, power)
                .and_then(|()| ring_test(hw, &mut s.vcn[instance as usize]))
                .and_then(|()| test_ib(hw, s, instance, IB_TEST_TIMEOUT_US));
            s.set_ready(RING_VCN0 + instance, tested.is_ok());
            if tested.is_err() {
                // amdgpu_fence_driver_force_completion: the ring takes no more work, so the
                // test's fences are completed here, or their pool IBs would never come back.
                if let Some(ring) = s.ring_mut(RING_VCN0 + instance) {
                    ring.fence.realign_writeback(hw)?;
                }
            }
            let gated = self.set_pg_state(hw, s, instance, true, psp, power);

            if result.is_ok() {
                result = tested.and(gated);
            }
        }

        result
    }

    /// vcn_v4_0_ring_reset: stop, start, ring test (amdgpu_ring_reset_helper_end tests
    /// before the scheduler re-emits). The instance must be ungated.
    pub fn ring_reset<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        s: &mut SubmitState,
        instance: u32,
        psp: &mut PspAccess<'_, H>,
        power: &mut dyn FnMut(&mut H, u32, bool) -> Result<()>,
    ) -> Result<()> {
        let id = RING_VCN0 + instance;
        s.set_ready(id, false);
        s.set_resetting(id, true);

        let result =
            self.stop(hw, instance, power).and_then(|()| self.start(hw, s, instance, psp, power)).and_then(|()| {
                let ring = s.ring_mut(id).ok_or(Error::InvalidArgument)?;
                ring.clear(hw)?;
                ring.wptr = rreg(hw, vcn::UVD_RB_WPTR, instance)? as u64;
                ring_test(hw, ring)
            });

        s.set_resetting(id, false);
        s.set_ready(id, result.is_ok());
        result
    }
}

/// The unified queue IB header (amdgpu_vcn_unified_ring_ib_header): the single queue
/// checksum parameter, then engine info; the checksum sums the packed dwords after it.
const SINGLE_QUEUE_CHECKSUM: u32 = 0x3000_0002;
const UNIFIED_PARAM_BYTES: u32 = 0x10;
const UNIFIED_HEADER_DWORDS: usize = 8;
const UNIFIED_CHECKSUM_DWORD: usize = 2;
const UNIFIED_PACKED_START: usize = 4;
/// Encode test messages: session info, task info and the initialize or close op.
const ENC_TEST_IB_DWORDS: usize = 16 + UNIFIED_HEADER_DWORDS;
const ENC_TEST_PACKED_DWORDS: u32 = 0x11;
const ENC_SESSION_INFO: [u32; 2] = [0x18, 0x1];
const ENC_TASK_INFO: [u32; 5] = [0x14, 0x2, 0x1c, 0, 0];
const ENC_OP_INITIALIZE: [u32; 2] = [0x8, 0x0800_0001];
const ENC_OP_CLOSE_SESSION: [u32; 2] = [0x8, 0x0800_0002];
/// The encode test's message buffer: 128 KiB plus a GPU page (amdgpu_vcn_enc_ring_test_ib).
const ENC_TEST_MSG_BYTES: u32 = (128 << 10) + GPU_PAGE_BYTES;
/// Decode test: two GPU pages of message, a 64-dword IB plus the unified header, and the
/// decode buffer of struct amdgpu_vcn_decode_buffer (33 dwords) behind its two-dword tag.
const DEC_TEST_MSG_BYTES: u32 = 2 * GPU_PAGE_BYTES;
const DEC_TEST_IB_DWORDS: usize = 64 + UNIFIED_HEADER_DWORDS;
const DECODE_BUFFER_DWORDS: u32 = 33;
const DEC_TEST_PACKED_DWORDS: u32 = DECODE_BUFFER_DWORDS + 4 + 2;
const IB_FLAG_DECODE_BUFFER: u32 = 0x1;
const DEC_CREATE_MSG: [u32; 14] =
    [0x28, 0x38, 0x1, 0x0, TEST_HANDLE, 0x0, 0x1, 0x28, 0x10, 0x0, 0x7, 0x0, 0x780, 0x440];
const DEC_DESTROY_MSG: [u32; 6] = [0x28, 0x18, 0x0, 0x2, TEST_HANDLE, 0x0];
/// The session handle the tests use, the GPU page size, and the fence poll step.
const TEST_HANDLE: u32 = 1;
const GPU_PAGE_BYTES: u32 = 4096;
const POLL_STEP_US: u32 = 2;
/// The decode messages' 1024 dwords (amdgpu_vcn_dec_get_create_msg and _destroy_msg).
const MSG_PAGE_DWORDS: usize = 1024;

/// Writes the unified header into an IB that holds the rest from dword 8, then its checksum.
fn unified_ib(ib: &mut [u32], packed_dwords: u32, encode: bool) {
    let engine = if encode { RADEON_VCN_ENGINE_TYPE_ENCODE } else { RADEON_VCN_ENGINE_TYPE_DECODE };
    ib[..UNIFIED_HEADER_DWORDS].copy_from_slice(&[
        UNIFIED_PARAM_BYTES,
        SINGLE_QUEUE_CHECKSUM,
        0,
        packed_dwords,
        UNIFIED_PARAM_BYTES,
        RADEON_VCN_ENGINE_INFO,
        engine,
        packed_dwords * 4,
    ]);
    let packed = &ib[UNIFIED_PACKED_START..UNIFIED_PACKED_START + packed_dwords as usize];
    ib[UNIFIED_CHECKSUM_DWORD] = packed.iter().fold(0u32, |sum, word| sum.wrapping_add(*word));
}

/// amdgpu_job_submit_direct of one kernel IB on a video ring; returns its fence seq.
fn submit_direct<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, ring_id: u32, words: &[u32]) -> Result<u32> {
    let ib = s.alloc_ib(words.len() as u32)?;
    let job = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: words.len() as u32, flags: 0 });
    let scheduled = crate::submit::ib::write_ib(hw, &ib, words)
        .and_then(|()| s.ring_mut(ring_id).ok_or(Error::InvalidArgument))
        .and_then(|ring| crate::submit::ib::schedule(hw, ring, &job));
    match scheduled {
        Ok(seq) => {
            s.ib_pool.retire(&ib, ring_id, seq);
            Ok(seq)
        }
        // A piece no job took goes back, or the pool's in-order reclaim stops at it.
        Err(error) => {
            s.ib_pool.release(&ib);
            Err(error)
        }
    }
}

/// A message buffer from the direct pool and its GPU-page-aligned address; the decode
/// messages are written as a full page of dwords, zeros after their header.
fn message_buffer<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    bytes: u32,
    message: &[u32],
) -> Result<(IbAlloc, u64)> {
    let ib = s.alloc_ib(bytes / 4)?;
    let address = ib.gpu.next_multiple_of(GPU_PAGE_BYTES as u64);
    let offset_dw = ((address - ib.gpu) / 4) as u32;

    if !message.is_empty() {
        // Zeros in small pieces after the header: the kernel stack stays small.
        const ZEROS: [u32; 64] = [0; 64];
        let mut written = crate::submit::ib::write_ib_at(hw, &ib, offset_dw, message);
        let mut at = message.len();
        while written.is_ok() && at < MSG_PAGE_DWORDS {
            let count = ZEROS.len().min(MSG_PAGE_DWORDS - at);
            written = crate::submit::ib::write_ib_at(hw, &ib, offset_dw + at as u32, &ZEROS[..count]);
            at += count;
        }
        if let Err(error) = written {
            s.ib_pool.release(&ib);
            return Err(error);
        }
    }
    Ok((ib, address))
}

/// amdgpu_vcn_enc_ring_test_ib: open and close an encode session.
fn enc_test_ib<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, ring_id: u32, timeout_us: u32) -> Result<()> {
    let (message, address) = message_buffer(hw, s, ENC_TEST_MSG_BYTES, &[])?;
    let mut seq = 0;

    for op in [ENC_OP_INITIALIZE, ENC_OP_CLOSE_SESSION] {
        let mut ib = [0u32; ENC_TEST_IB_DWORDS];
        let body = &mut ib[UNIFIED_HEADER_DWORDS..];
        body[..2].copy_from_slice(&ENC_SESSION_INFO);
        body[2..6].copy_from_slice(&[TEST_HANDLE, (address >> 32) as u32, address as u32, 0]);
        body[6..11].copy_from_slice(&ENC_TASK_INFO);
        body[11..13].copy_from_slice(&op);
        unified_ib(&mut ib, ENC_TEST_PACKED_DWORDS, true);
        seq = match submit_direct(hw, s, ring_id, &ib[..UNIFIED_PACKED_START + ENC_TEST_PACKED_DWORDS as usize]) {
            Ok(seq) => seq,
            // The first command may be on the ring: the message piece waits for its fence.
            Err(error) if seq != 0 => {
                s.ib_pool.retire(&message, ring_id, seq);
                return Err(error);
            }
            Err(error) => {
                s.ib_pool.release(&message);
                return Err(error);
            }
        };
    }

    s.ib_pool.retire(&message, ring_id, seq);
    let ring = s.ring_mut(ring_id).ok_or(Error::InvalidArgument)?;
    ring.fence.wait_polling(hw, seq, timeout_us, POLL_STEP_US)
}

/// amdgpu_vcn_dec_sw_ring_test_ib: create and destroy a decode session through decode
/// buffer messages.
fn dec_sw_test_ib<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    ring_id: u32,
    timeout_us: u32,
) -> Result<()> {
    let mut seq = 0;

    for message in [&DEC_CREATE_MSG[..], &DEC_DESTROY_MSG[..]] {
        let (buffer, address) = message_buffer(hw, s, DEC_TEST_MSG_BYTES, message)?;
        let mut ib = [0u32; DEC_TEST_IB_DWORDS];
        let body = &mut ib[UNIFIED_HEADER_DWORDS..];
        body[0] = DECODE_BUFFER_DWORDS * 4 + 8;
        body[1] = IB_FLAG_DECODE_BUFFER;
        body[2..5].copy_from_slice(&[CMD_FLAG_MSG_BUFFER, (address >> 32) as u32, address as u32]);
        unified_ib(&mut ib, DEC_TEST_PACKED_DWORDS, false);
        seq = match submit_direct(hw, s, ring_id, &ib[..UNIFIED_PACKED_START + DEC_TEST_PACKED_DWORDS as usize]) {
            Ok(seq) => seq,
            Err(error) => {
                s.ib_pool.release(&buffer);
                return Err(error);
            }
        };
        s.ib_pool.retire(&buffer, ring_id, seq);
    }

    let ring = s.ring_mut(ring_id).ok_or(Error::InvalidArgument)?;
    ring.fence.wait_polling(hw, seq, timeout_us, POLL_STEP_US)
}

/// amdgpu_vcn_unified_ring_test_ib: VCN 4.0.0 runs the encode test, then the decode one.
pub fn test_ib<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, instance: u32, timeout_us: u32) -> Result<()> {
    let ring_id = RING_VCN0 + instance;
    enc_test_ib(hw, s, ring_id, timeout_us)?;
    dec_sw_test_ib(hw, s, ring_id, timeout_us)
}

/// amdgpu_vcn_enc_ring_test_ring: an END command must move the read pointer.
pub fn ring_test<H: Hardware + GpuMemory>(hw: &mut H, ring: &mut Ring) -> Result<()> {
    ring.alloc(16)?;
    let rptr = (ring.funcs.get_rptr)(ring, hw)?;
    ring.write(ENC_CMD_END);
    ring.commit(hw)?;

    for _ in 0..USEC_TIMEOUT {
        if (ring.funcs.get_rptr)(ring, hw)? != rptr {
            return Ok(());
        }
        hw.delay_us(1);
    }

    Err(Error::TimedOut)
}

/// What vcn_v4_0_ring_patch_cs_in_place reads: the IB's dwords (0 past its end, as
/// amdgpu_ib_get_value) and other mapped buffers of the submitting VM.
pub trait CsReader {
    fn ib_value(&mut self, index: u32) -> Result<u32>;
    /// Bytes from va to the end of its mapping (EINVAL when unmapped).
    fn mapped_bytes_from(&mut self, va: u64) -> Result<u64>;
    fn read_u32(&mut self, va: u64) -> Result<u32>;
}

/// RADEON_VCN_* and RENCODE_* ids of the unified queue IB parameters.
const RADEON_VCN_ENGINE_INFO: u32 = 0x3000_0001;
const RADEON_VCN_ENGINE_TYPE_ENCODE: u32 = 0x2;
const RADEON_VCN_ENGINE_TYPE_DECODE: u32 = 0x3;
const RENCODE_IB_PARAM_SESSION_INIT: u32 = 0x3;
const RENCODE_ENCODE_STANDARD_AV1: u32 = 2;
/// A parameter is at least its size and id dwords.
const IB_PARAM_MIN_BYTES: u32 = 8;
/// Dword positions in the engine info and session init parameters: engine type, the
/// decode buffer's valid flags and message address, and the encode standard.
const ENGINE_TYPE_DWORD: u32 = 2;
const DECODE_VALID_FLAGS_DWORD: u32 = 6;
const DECODE_MSG_ADDRESS_HI_DWORD: u32 = 7;
const DECODE_MSG_ADDRESS_LO_DWORD: u32 = 8;
const SESSION_STANDARD_DWORD: u32 = 2;
/// AMDGPU_VCN_CMD_FLAG_MSG_BUFFER.
const CMD_FLAG_MSG_BUFFER: u32 = 0x1;
/// The decode message: 8-byte aligned, at least 4 dwords; a header of 6 dwords (size at
/// 1, buffer count at 2, type at 3), then 4 dwords per buffer (type, offset, size).
const MSG_ALIGN_MASK: u64 = 0x7;
const MSG_MIN_BYTES: u64 = 16;
const MSG_SIZE_DWORD: u64 = 1;
const MSG_NUM_BUFFERS_DWORD: u64 = 2;
const MSG_TYPE_DWORD: u64 = 3;
const MSG_HEADER_DWORDS: u32 = 6;
const MSG_BUFFER_DWORDS: u32 = 4;
const MSG_BUFFER_OFFSET_DWORD: u64 = 1;
const MSG_BUFFER_SIZE_DWORD: u64 = 2;
/// RDECODE_MSG_CREATE and RDECODE_MESSAGE_CREATE.
const RDECODE_MSG_CREATE: u32 = 0x0;
const RDECODE_MESSAGE_CREATE: u32 = 0x1;
/// The smallest create buffer, and the codecs (H.264, HEVC, VP9) any instance runs.
const CREATE_MIN_BYTES: u32 = 4;
const ANY_INSTANCE_CODECS: [u32; 3] = [0x7, 0x10, 0x11];

/// vcn_v4_0_enc_find_ib_param: the dword index of parameter id from start, or None.
fn find_ib_param<R: CsReader + ?Sized>(reader: &mut R, id: u32, start: u32) -> Result<Option<(u32, u32)>> {
    let mut index = start;
    loop {
        let length = reader.ib_value(index)?;
        if length < IB_PARAM_MIN_BYTES {
            return Ok(None);
        }
        if reader.ib_value(index + 1)? == id {
            return Ok(Some((index, length)));
        }
        index = index.checked_add(length / 4).ok_or(Error::InvalidArgument)?;
    }
}

/// vcn_v4_0_dec_msg: true when a create message names a codec only instance 0 runs.
fn dec_msg<R: CsReader + ?Sized>(reader: &mut R, address: u64) -> Result<bool> {
    let address = address & crate::memory::vm::VA_HOLE_MASK;
    let available = reader.mapped_bytes_from(address)?;
    if address & MSG_ALIGN_MASK != 0 || available < MSG_MIN_BYTES {
        return Err(Error::InvalidArgument);
    }

    let dword = |reader: &mut R, index: u64| reader.read_u32(address + index * 4);
    let size = dword(reader, MSG_SIZE_DWORD)?;
    if size as u64 > available {
        return Err(Error::InvalidArgument);
    }
    if dword(reader, MSG_TYPE_DWORD)? != RDECODE_MSG_CREATE {
        return Ok(false);
    }

    // Every index must fit within the claimed length; trailing dwords are ignored.
    let length_dw = size / 4;
    let buffers = dword(reader, MSG_NUM_BUFFERS_DWORD)?;
    if length_dw < MSG_HEADER_DWORDS || buffers > (length_dw - MSG_HEADER_DWORDS) / MSG_BUFFER_DWORDS {
        return Err(Error::InvalidArgument);
    }

    let mut first_instance = false;
    for buffer in 0..buffers as u64 {
        let base = MSG_HEADER_DWORDS as u64 + buffer * MSG_BUFFER_DWORDS as u64;
        if dword(reader, base)? != RDECODE_MESSAGE_CREATE {
            continue;
        }
        let offset = dword(reader, base + MSG_BUFFER_OFFSET_DWORD)?;
        let size = dword(reader, base + MSG_BUFFER_SIZE_DWORD)?;
        let end = offset.checked_add(size);
        if size < CREATE_MIN_BYTES || end.is_none_or(|end| end as u64 > available) {
            return Err(Error::InvalidArgument);
        }

        let codec = reader.read_u32(address + offset as u64)?;
        first_instance |= !ANY_INSTANCE_CODECS.contains(&codec);
    }

    Ok(first_instance)
}

/// vcn_v4_0_ring_patch_cs_in_place for an IB on instance 1: true when the stream must
/// move to instance 0 (vcn_v4_0_limit_sched): a decode of a codec beyond H.264, HEVC and
/// VP9, or an AV1 encode. The caller skips it on instance 0, which decodes anything.
pub fn patch_cs_in_place<R: CsReader + ?Sized>(reader: &mut R) -> Result<bool> {
    let mut index = 0;

    while let Some((found, length)) = find_ib_param(reader, RADEON_VCN_ENGINE_INFO, index)? {
        match reader.ib_value(found + ENGINE_TYPE_DWORD)? {
            RADEON_VCN_ENGINE_TYPE_DECODE => {
                if reader.ib_value(found + DECODE_VALID_FLAGS_DWORD)? & CMD_FLAG_MSG_BUFFER == 0 {
                    return Ok(false);
                }
                let high = reader.ib_value(found + DECODE_MSG_ADDRESS_HI_DWORD)? as u64;
                let low = reader.ib_value(found + DECODE_MSG_ADDRESS_LO_DWORD)? as u64;
                return dec_msg(reader, high << 32 | low);
            }
            RADEON_VCN_ENGINE_TYPE_ENCODE => {
                let session = find_ib_param(reader, RENCODE_IB_PARAM_SESSION_INIT, found)?;
                if let Some((session, _)) = session {
                    if reader.ib_value(session + SESSION_STANDARD_DWORD)? == RENCODE_ENCODE_STANDARD_AV1 {
                        return Ok(true);
                    }
                }
            }
            _ => {}
        }
        index = found.checked_add(length / 4).ok_or(Error::InvalidArgument)?;
    }

    Ok(false)
}

/// The amount of VRAM sw_init reserves for one instance, for budgets and tests (the
/// firmware log adds FW_LOG_SIZE when vcnfw_log is set).
pub const INSTANCE_VRAM_BYTES: u64 = VCPU_BO_SIZE + BUFFER_ALIGN;

impl<C: VcnContext> IpBlock<C> for Vcn4 {
    fn block_type(&self) -> BlockType {
        BlockType::Vcn
    }

    fn name(&self) -> &'static str {
        "vcn_v4_0"
    }

    /// Harvesting comes from discovery; policy from the device.
    fn early_init(&mut self, hw: &mut C) -> Result<()> {
        let present = vcn_fw_instances(hw.ip_map());
        for (state, present) in self.instances.iter_mut().zip(present) {
            state.present = present;
        }
        self.policy = hw.vcn_policy();
        Ok(())
    }

    /// amdgpu_vcn_sw_init, amdgpu_vcn_resume (zeroed buffer), the unified ring on MMHUB,
    /// and vcn_v4_0_fw_shared_init.
    fn sw_init(&mut self, hw: &mut C) -> Result<()> {
        let mut vm = super::gfx11::hub_flush_regs(hw, &super::vmhub::MMHUB_REGS)?;
        let distance = super::vmhub::MMHUB_REGS.eng_distance();
        vm.use_semaphore = true;

        for (instance, inv_eng) in VCN_INV_ENG.iter().copied().enumerate() {
            if !self.instances[instance].present {
                continue;
            }

            // With vcnfw_log the log follows fw_shared at the end of the vcpu buffer.
            let log_bytes = if self.policy.fw_log { FW_LOG_SIZE } else { 0 };
            let vcpu_bytes = VCPU_BO_SIZE + log_bytes as u64;
            let vcpu_vram = hw.reserve_vram(vcpu_bytes, BUFFER_ALIGN)?;
            let sram_vram = hw.reserve_vram(DPG_SRAM_BYTES, BUFFER_ALIGN)?;
            hw.fill_vram64(vcpu_vram, 0, vcpu_bytes / 8)?;
            hw.fill_vram64(sram_vram, 0, DPG_SRAM_BYTES / 8)?;

            let fw_shared_vram = vcpu_vram + vcpu_bytes - log_bytes as u64 - FW_SHARED_SIZE as u64;
            let state = &mut self.instances[instance];
            state.buffers = Some(VcnBuffers {
                vcpu_vram,
                vcpu_gpu: hw.vram_gpu_address(vcpu_vram),
                fw_shared_vram,
                fw_shared_gpu: hw.vram_gpu_address(fw_shared_vram),
                sram_vram,
                sram_gpu: hw.vram_gpu_address(sram_vram),
                log_bytes,
            });
            fw_shared_init(hw, state)?;

            let mut regs = vm;
            regs.inv_eng_req += distance * inv_eng;
            regs.inv_eng_ack += distance * inv_eng;
            regs.inv_eng_sem += distance * inv_eng;

            hw.with_submit(|hw, s| {
                let place = RingPlace {
                    me: instance as u32,
                    pipe: 0,
                    queue: 0,
                    instance: instance as u32,
                    doorbell_index: Some(ring_doorbell(instance as u32)),
                };
                let name = if instance == 0 { "vcn_unified_0" } else { "vcn_unified_1" };
                s.vcn[instance].init(hw, &mut s.wb, name, place, DEFAULT_HW_SUBMISSION)?;
                let ring = &mut s.vcn[instance];
                ring.funcs = if TMZ_ENABLED { &VCN_FUNCS_SECURE } else { &VCN_FUNCS };
                ring.regs = regs;
                ring.vm_hub = MMHUB;
                ring.vm_inv_eng = inv_eng;
                Ok(())
            })?;
        }

        Ok(())
    }

    fn sw_fini(&mut self, hw: &mut C) -> Result<()> {
        for state in self.instances.iter_mut().filter(|state| state.present) {
            if state.buffers.is_some() {
                write_vram32(hw, state.buffers.map_or(0, |b| b.fw_shared_vram) + FW_SHARED_PRESENT_FLAG_0, 0)?;
                write_fw_shared_byte(hw, state, FW_SHARED_SQ_IS_ENABLED, 0)?;
            }
        }
        hw.with_submit(|_, s| {
            for ring in s.vcn.iter_mut() {
                ring.fini(&mut s.wb);
            }
        });
        Ok(())
    }

    /// vcn_v4_0_hw_init without the ring test: the doorbell range of each instance. The
    /// instances stay gated; first_use_test runs the test once PSP can load the SRAM.
    fn hw_init(&mut self, hw: &mut C) -> Result<()> {
        self.gb_addr_config = hw.read(gc::GB_ADDR_CONFIG)?;

        for instance in 0..NUM_VCN_INSTANCES as u32 {
            if self.instances[instance as usize].present {
                vcn_doorbell_range(hw, instance, Some(doorbell_range_base(instance)))?;
            }
        }
        Ok(())
    }

    /// vcn_v4_0_hw_fini: DPG parts always gate (a gated instance is left alone).
    fn hw_fini(&mut self, hw: &mut C) -> Result<()> {
        for instance in 0..NUM_VCN_INSTANCES as u32 {
            let state = self.instances[instance as usize];
            if state.present && state.ungated {
                let mut power = |hw: &mut C, instance: u32, on: bool| hw.set_vcn_power(instance, on);
                self.stop(hw, instance, &mut power)?;
                self.instances[instance as usize].ungated = false;
            }
            let gated = !self.instances[instance as usize].ungated;
            hw.with_submit(|_, s| {
                s.set_ready(RING_VCN0 + instance, false);
                s.set_power_gated(RING_VCN0 + instance, gated);
            });
        }
        Ok(())
    }

    /// vcn_v4_0_suspend: hw_fini; the buffers stay in kernel VRAM.
    fn suspend(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_fini(self, hw)
    }

    /// vcn_v4_0_resume: amdgpu_vcn_resume zeroes the buffer (VRAM may be lost), fw_shared
    /// is set again, then hw_init.
    fn resume(&mut self, hw: &mut C) -> Result<()> {
        for state in self.instances.iter_mut().filter(|state| state.present) {
            let buffers = state.buffers.ok_or(Error::NoDevice)?;
            hw.fill_vram64(buffers.vcpu_vram, 0, buffers.vcpu_bytes() / 8)?;
            state.queue_mode = 0;
            state.paused = false;
            fw_shared_init(hw, state)?;
        }
        IpBlock::<C>::hw_init(self, hw)
    }
}

fn instance_of(ring: &Ring) -> u32 {
    ring.place.instance
}

/// vcn_v4_0_unified_ring_get_rptr.
fn get_rptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<u64> {
    Ok(rreg(hw, vcn::UVD_RB_RPTR, instance_of(ring))? as u64)
}

/// vcn_v4_0_unified_ring_get_wptr: the writeback copy with doorbells.
fn get_wptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<u64> {
    match ring.place.doorbell_index {
        Some(_) => Ok(read_vram32(hw, ring.wptr_vram)? as u64),
        None => Ok(rreg(hw, vcn::UVD_RB_WPTR, instance_of(ring))? as u64),
    }
}

/// vcn_v4_0_unified_ring_set_wptr.
fn set_wptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<()> {
    let wptr = ring.wptr as u32;
    match ring.place.doorbell_index {
        Some(index) => {
            write_vram32(hw, ring.wptr_vram, wptr)?;
            super::soc21::flush_hdp(hw)?;
            hw.write_doorbell32(index, wptr)
        }
        None => wreg(hw, vcn::UVD_RB_WPTR, instance_of(ring), wptr),
    }
}

/// amdgpu_ring_insert_nop with VCN_ENC_CMD_NO_OP.
fn insert_nop(ring: &mut Ring, count: u32) {
    ring.fill_nop(count);
}

/// vcn_v2_0_enc_ring_emit_ib.
fn emit_ib(ring: &mut Ring, ib: &IbRef, vmid: u32) {
    ring.write(ENC_CMD_IB);
    ring.write(vmid);
    ring.write(ib.gpu_address as u32);
    ring.write((ib.gpu_address >> 32) as u32);
    ring.write(ib.length_dw);
}

/// vcn_v2_0_enc_ring_emit_fence: 32-bit fence then a trap.
fn emit_fence(ring: &mut Ring, address: u64, seq: u64, _flags: u32) {
    ring.write(ENC_CMD_FENCE);
    ring.write(address as u32);
    ring.write((address >> 32) as u32);
    ring.write(seq as u32);
    ring.write(ENC_CMD_TRAP);
}

/// vcn_v2_0_enc_ring_insert_end.
pub fn insert_end(ring: &mut Ring) {
    ring.write(ENC_CMD_END);
}

/// vcn_v2_0_enc_ring_emit_wreg.
fn emit_wreg(ring: &mut Ring, reg: u32, value: u32) {
    ring.write(ENC_CMD_REG_WRITE);
    ring.write(reg << 2);
    ring.write(value);
}

/// vcn_v2_0_enc_ring_emit_reg_wait.
fn emit_reg_wait(ring: &mut Ring, reg: u32, value: u32, mask: u32) {
    ring.write(ENC_CMD_REG_WAIT);
    ring.write(reg << 2);
    ring.write(mask);
    ring.write(value);
}

/// amdgpu_ring_emit_reg_write_reg_wait_helper.
fn emit_reg_write_reg_wait(ring: &mut Ring, reg0: u32, reg1: u32, reference: u32, mask: u32) {
    emit_wreg(ring, reg0, reference);
    emit_reg_wait(ring, reg1, mask, mask);
}

/// vcn_v2_0_enc_ring_emit_vm_flush: the GMC flush, then a wait for the page table base.
fn emit_vm_flush(ring: &mut Ring, vmid: u32, pd_address: u64) {
    super::gfx11_rings::emit_flush_gpu_tlb(ring, vmid, pd_address, emit_wreg, emit_reg_wait, emit_reg_write_reg_wait);
    let regs = ring.regs;
    emit_reg_wait(ring, regs.ctx0_ptb_lo + vmid * regs.ctx_addr_distance, pd_address as u32, 0xFFFF_FFFF);
}

/// amdgpu_ring_generic_pad_ib with VCN_ENC_CMD_NO_OP.
pub fn pad_ib(ib: &mut [u32], length: usize) -> usize {
    crate::submit::ring::pad_ib_with(ib, length, ENC_CMD_NO_OP)
}

/// SOC15_FLUSH_GPU_TLB_NUM_WREG and _NUM_REG_WAIT.
const FLUSH_GPU_TLB_NUM_WREG: u32 = 6;
const FLUSH_GPU_TLB_NUM_REG_WAIT: u32 = 3;

/// vcn_v4_0_unified_ring_vm_funcs.
pub static VCN_FUNCS: RingFuncs = RingFuncs {
    ring_type: RingType::VcnEnc,
    align_mask: 0x3f,
    nop: ENC_CMD_NO_OP,
    support_64bit_ptrs: false,
    emit_frame_size: FLUSH_GPU_TLB_NUM_WREG * 3 + FLUSH_GPU_TLB_NUM_REG_WAIT * 4 + 4 + 5 + 5 + 1,
    emit_ib_size: 5,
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
    insert_start: None,
    insert_end: Some(insert_end),
    pad_ib,
    secure_submission_supported: false,
};

/// vcn_v4_0_unified_ring_vm_funcs_secure: the same ring, taking secure IBs; used when
/// TMZ is enabled (never on GC 11.0.0, as upstream).
pub static VCN_FUNCS_SECURE: RingFuncs = RingFuncs {
    ring_type: RingType::VcnEnc,
    align_mask: 0x3f,
    nop: ENC_CMD_NO_OP,
    support_64bit_ptrs: false,
    emit_frame_size: FLUSH_GPU_TLB_NUM_WREG * 3 + FLUSH_GPU_TLB_NUM_REG_WAIT * 4 + 4 + 5 + 5 + 1,
    emit_ib_size: 5,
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
    insert_start: None,
    insert_end: Some(insert_end),
    pad_ib,
    secure_submission_supported: true,
};
