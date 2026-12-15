//! Module: slate_xtx::ip::mes11
//! Purpose: the MES 11 client: scheduler and KIQ pipes, their MQDs and queues, the API
//! frames (hardware resources, legacy queue map and unmap, status, and the user-queue
//! add, remove, suspend, resume and reset) and health polling.
//! Created: 2026-12-09
//! Ported from: mes_v11_0.c (enable, mqd_init, queue_init, kiq_hw_init, hw_init, the
//! API frames and submit_pkt_and_poll_completion) and amdgpu_mes.c init, 7.4-rc6.
//! Architecture: the MES block owns no rings itself: SubmitState holds the scheduler
//! ring, the KIQ ring and MesState, which GFX reaches during its own hw_init.

use super::gfx11_rings::{self, kiq_map_queues, MAP_QUEUES_SIZE};
use super::mes11_api as api;
use super::soc21::{flush_hdp, grbm_select};
use super::Hardware;
use crate::device::discovery::{IpMap, GC_HWID, MMHUB_HWID, OSSSYS_HWID};
use crate::device::ip::{BlockType, IpBlock, LifecycleHooks};
use crate::error::{Error, Result};
use crate::regs::gc_11_0_0 as gc;
use crate::submit::ring::{IbRef, Ring, RingFuncs, RingPlace, RingType, MES_HW_SUBMISSION};
use crate::submit::state::SubmitState;
use crate::submit::{read_vram32, read_vram64, write_vram32, write_vram64, GpuMemory};

/// MES_EOP_SIZE, the MQD size, and the 1-page resource_1 buffer of MES 11.
pub const MES_EOP_SIZE: u64 = 2048;
pub const MQD_BYTES: u64 = (super::mqd_v11::compute::SIZE_DW * 4) as u64;
const PAGE_BYTES: u64 = 4096;

/// AMDGPU_MES_SCHED_PIPE and AMDGPU_MES_KIQ_PIPE, the two MES pipes MES 11 runs.
pub const SCHED_PIPE: usize = 0;
pub const KIQ_PIPE: usize = 1;
pub const MAX_MES_PIPES: usize = 2;

/// The MES micro engine id.
pub const MES_ME: u32 = 3;

/// AMDGPU_NAVI10_DOORBELL_MES_RING0 and _RING1 (64-bit indices).
pub const DOORBELL_MES_RING0: u32 = 0x00B;
pub const DOORBELL_MES_RING1: u32 = 0x00C;

/// MES versions: low 12 bits firmware revision, next 12 the API version.
pub const VERSION_MASK: u32 = 0x0000_0fff;
/// Firmware 0x47 and later map kernel queues itself (enable_legacy_queue_map), and
/// 0x52 and later take SET_HW_RESOURCES_1.
const LEGACY_QUEUE_MAP_VERSION: u32 = 0x47;
const HW_RESOURCES_1_VERSION: u32 = 0x52;

/// MES_API_TYPE_SCHEDULER and the opcodes the driver sends.
const API_TYPE_SCHEDULER: u32 = 1;
const OP_SET_HW_RSRC: u32 = 0;
const OP_ADD_QUEUE: u32 = 2;
const OP_REMOVE_QUEUE: u32 = 3;
const OP_QUERY_SCHEDULER_STATUS: u32 = 11;
const OP_SET_HW_RSRC_1: u32 = 19;
const OP_RESET: u32 = 8;
const OP_SUSPEND: u32 = 6;
const OP_RESUME: u32 = 7;
const OP_MISC: u32 = 14;
/// MESAPI_MISC__SET_SHADER_DEBUGGER.
const MISC_SET_SHADER_DEBUGGER: u32 = 5;
/// From API version 14, SET_SHADER_DEBUGGER carries trap_en (amdgpu_mes_set_shader_debugger).
const SHADER_DEBUGGER_TRAP_EN_API_VERSION: u32 = 14;
/// The process_ctx_flush flag is a separate request upstream (mes_flush_shader_debugger).
const SHADER_DEBUGGER_FLAG_PROCESS_CTX_FLUSH: u32 = 1 << 31;

/// MES_QUEUE_TYPE.
const QUEUE_TYPE_GFX: u32 = 0;
const QUEUE_TYPE_COMPUTE: u32 = 1;
const QUEUE_TYPE_SDMA: u32 = 2;

/// AMD_PRIORITY_NUM_LEVELS aggregated doorbells, two dwords apart.
pub const PRIORITY_LEVELS: usize = 5;
/// Kernel doorbells end at a page boundary past NAVI10 max assignment plus the
/// Vega paging page; MES aggregated doorbells start there (amdgpu_doorbell_mgr.c).
pub const MES_DOORBELL_START_DW: u32 = 0x800;

/// GPU VMIDs 8-15 are left to user queues and KFD on both hubs.
pub const VMID_UQ_MASK: u32 = 0xFF00;
/// adev->gds.gds_size on GFX 11.
pub const GDS_SIZE: u32 = 0x1000;
/// SDMA HQDs MES may use on each engine.
const SDMA_HQD_MASK: u32 = 0xfc;
/// MES_MAX_HWIP_SEGMENT bases passed per IP.
const MAX_HWIP_SEGMENT: usize = 8;

/// The API poll: 2100 ms in 2 us steps, as submit_pkt_and_poll_completion.
const API_TIMEOUT_US: u32 = 2_100_000;
/// Short health-check deadline before recovery trusts MES (RC07: under 1 s).
pub const HEALTH_CHECK_TIMEOUT_US: u32 = 250_000;
const POLL_STEP_US: u32 = 2;
/// adev->usec_timeout for register polls.
const USEC_TIMEOUT: u32 = 100_000;
/// Halted MES needs 500 us to come up after its pipes are activated.
const MES_START_DELAY_US: u32 = 500;

/// MQD and HQD constants mes_v11_0_mqd_init programs.
const MQD_HEADER: u32 = 0xC031_0800;
const COMPUTE_MISC_RESERVED: u32 = 0x0000_0007;
const PRELOAD_SIZE: u32 = 0x55;
const RPTR_BLOCK_SHIFT: u32 = 8;
const ADDRESS_SHIFT: u32 = 8;

/// RLC_CP_SCHEDULERS: KIQ queue field and its valid bit.
const SCHEDULER0_MASK: u32 = 0xff;
const SCHEDULER0_VALID: u32 = 0x80;

/// The MES ring: no packets of its own, only API frames, with 64-bit pointers.
pub static MES_FUNCS: RingFuncs = RingFuncs {
    ring_type: RingType::Mes,
    align_mask: 1,
    nop: 0,
    support_64bit_ptrs: true,
    emit_frame_size: 0,
    emit_ib_size: 0,
    get_rptr: gfx11_rings::get_rptr,
    get_wptr: gfx11_rings::get_wptr,
    set_wptr: gfx11_rings::set_wptr,
    emit_ib: no_ib,
    emit_fence: no_fence,
    insert_nop: gfx11_rings::plain_nop,
    emit_hdp_flush: None,
    emit_vm_flush: None,
    emit_pipeline_sync: None,
    emit_wreg: None,
    emit_reg_wait: None,
    emit_mem_sync: None,
    insert_start: None,
    insert_end: None,
    pad_ib: pad_zero,
    secure_submission_supported: false,
};

fn no_ib(_ring: &mut Ring, _ib: &IbRef, _vmid: u32) {}

fn no_fence(_ring: &mut Ring, _address: u64, _seq: u64, _flags: u32) {}

fn pad_zero(ib: &mut [u32], length: usize) -> usize {
    crate::submit::ring::pad_ib_with(ib, length, 0)
}

/// Firmware facts MES needs: each pipe's ucode start address and version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MesFirmware {
    pub uc_start_addr: [u64; MAX_MES_PIPES],
    pub fw_version: [u32; MAX_MES_PIPES],
}

/// struct amdgpu_mes, for one XCC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MesState {
    pub eop_vram: [u64; MAX_MES_PIPES],
    pub eop_gpu: [u64; MAX_MES_PIPES],
    pub sch_ctx_slot: [u32; MAX_MES_PIPES],
    pub query_status_slot: [u32; MAX_MES_PIPES],
    pub resource_1_gpu: u64,
    pub gfx_hqd_mask: [u32; 2],
    pub compute_hqd_mask: [u32; 8],
    pub sdma_hqd_mask: [u32; 2],
    pub aggregated_doorbells: [u32; PRIORITY_LEVELS],
    pub firmware: MesFirmware,
    pub sched_version: u32,
    pub kiq_version: u32,
    pub enable_legacy_queue_map: bool,
    pub sched_ready: bool,
    pub vm_context_cntl: u32,
    pub initialized: bool,
}

impl MesState {
    pub const EMPTY: MesState = MesState {
        eop_vram: [0; MAX_MES_PIPES],
        eop_gpu: [0; MAX_MES_PIPES],
        sch_ctx_slot: [0; MAX_MES_PIPES],
        query_status_slot: [0; MAX_MES_PIPES],
        resource_1_gpu: 0,
        gfx_hqd_mask: [0; 2],
        compute_hqd_mask: [0; 8],
        sdma_hqd_mask: [0; 2],
        aggregated_doorbells: [0; PRIORITY_LEVELS],
        firmware: MesFirmware { uc_start_addr: [0; MAX_MES_PIPES], fw_version: [0; MAX_MES_PIPES] },
        sched_version: 0,
        kiq_version: 0,
        enable_legacy_queue_map: false,
        sched_ready: false,
        vm_context_cntl: 0,
        initialized: false,
    };
}

/// What MES needs from the device.
pub trait MesContext: Hardware + GpuMemory + LifecycleHooks {
    /// Runs f with the registers and memory and the submission state, borrowed apart.
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R;
    fn mes_firmware(&mut self) -> Result<MesFirmware>;
}

/// amdgpu_mes_get_hqd_mask: the HQDs per pipe kernel queues leave to MES.
pub fn hqd_mask(num_pipe: u32, hqd_per_pipe: u32, reserved_hqd: u32) -> u32 {
    if num_pipe == 0 {
        return 0;
    }

    let total = ((1u64 << hqd_per_pipe) - 1) as u32;
    let reserved = ((1u64 << reserved_hqd.div_ceil(num_pipe)) - 1) as u32;
    total & !reserved
}

/// amdgpu_mes_init and mes_v11_0_sw_init: masks, writeback slots, doorbells, EOP
/// buffers, MQDs and both rings in kernel VRAM.
pub fn sw_init<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, firmware: MesFirmware) -> Result<()> {
    let mes = &mut s.mes;
    mes.firmware = firmware;
    // One gfx pipe of two HQDs with one kernel queue; four compute pipes of four HQDs
    // with eight kernel queues spread over them; two SDMA engines.
    mes.gfx_hqd_mask = [hqd_mask(1, 2, 1), 0];
    mes.compute_hqd_mask = [0; 8];
    for pipe in 0..4 {
        mes.compute_hqd_mask[pipe] = hqd_mask(4, 4, 8);
    }
    mes.sdma_hqd_mask = [SDMA_HQD_MASK; 2];

    for pipe in 0..MAX_MES_PIPES {
        mes.sch_ctx_slot[pipe] = s.wb.get()?;
        mes.query_status_slot[pipe] = s.wb.get()?;
    }

    for (level, doorbell) in mes.aggregated_doorbells.iter_mut().enumerate() {
        *doorbell = MES_DOORBELL_START_DW + level as u32 * 2;
    }

    for pipe in 0..MAX_MES_PIPES {
        let eop = hw.reserve_vram(MES_EOP_SIZE, PAGE_BYTES)?;
        hw.fill_vram64(eop, 0, MES_EOP_SIZE / 8)?;
        s.mes.eop_vram[pipe] = eop;
        s.mes.eop_gpu[pipe] = hw.vram_gpu_address(eop);
    }

    let kiq_place = RingPlace {
        me: MES_ME,
        pipe: KIQ_PIPE as u32,
        queue: 0,
        instance: 0,
        doorbell_index: Some(DOORBELL_MES_RING1 << 1),
    };
    s.kiq.eop_gpu_addr = s.mes.eop_gpu[KIQ_PIPE];
    s.kiq.init(hw, &mut s.wb, "mes_kiq_3.1.0", kiq_place, crate::submit::ring::KIQ_HW_SUBMISSION)?;

    let sched_place = RingPlace {
        me: MES_ME,
        pipe: SCHED_PIPE as u32,
        queue: 0,
        instance: 0,
        doorbell_index: Some(DOORBELL_MES_RING0 << 1),
    };
    s.mes_ring.eop_gpu_addr = s.mes.eop_gpu[SCHED_PIPE];
    s.mes_ring.init(hw, &mut s.wb, "mes_3.0.0", sched_place, MES_HW_SUBMISSION)?;

    for ring in [&mut s.kiq, &mut s.mes_ring] {
        let mqd = hw.reserve_vram(PAGE_BYTES, PAGE_BYTES)?;
        hw.fill_vram64(mqd, 0, PAGE_BYTES / 8)?;
        ring.mqd_vram = mqd;
        ring.mqd_gpu_addr = hw.vram_gpu_address(mqd);
    }

    let resource_1 = hw.reserve_vram(PAGE_BYTES, PAGE_BYTES)?;
    hw.fill_vram64(resource_1, 0, PAGE_BYTES / 8)?;
    s.mes.resource_1_gpu = hw.vram_gpu_address(resource_1);
    s.mes.initialized = true;

    Ok(())
}

/// mes_v11_0_sw_fini: writeback slots back; VRAM ranges stay with the kernel floor.
pub fn sw_fini(s: &mut SubmitState) {
    if !s.mes.initialized {
        return;
    }

    for pipe in 0..MAX_MES_PIPES {
        s.wb.free(s.mes.sch_ctx_slot[pipe]);
        s.wb.free(s.mes.query_status_slot[pipe]);
    }

    s.kiq.fini(&mut s.wb);
    s.mes_ring.fini(&mut s.wb);
    s.mes = MesState::EMPTY;
}

/// mes_v11_0_enable: points both pipes at their ucode and unhalts them, or halts.
pub fn enable<H: Hardware + ?Sized>(hw: &mut H, firmware: &MesFirmware, on: bool) -> Result<()> {
    use gc::cp_mes_cntl as cntl;

    if on {
        let mut data = hw.read(gc::CP_MES_CNTL)?;
        data = cntl::MES_PIPE0_RESET.set(data, 1);
        data = cntl::MES_PIPE1_RESET.set(data, 1);
        hw.write(gc::CP_MES_CNTL, data)?;

        for pipe in 0..MAX_MES_PIPES {
            grbm_select(hw, MES_ME, pipe as u32, 0, 0)?;
            let address = firmware.uc_start_addr[pipe] >> 2;
            hw.write(gc::CP_MES_PRGRM_CNTR_START, address as u32)?;
            hw.write(gc::CP_MES_PRGRM_CNTR_START_HI, (address >> 32) as u32)?;
        }
        grbm_select(hw, 0, 0, 0, 0)?;

        let data = cntl::MES_PIPE1_ACTIVE.set(cntl::MES_PIPE0_ACTIVE.set(0, 1), 1);
        hw.write(gc::CP_MES_CNTL, data)?;
        hw.delay_us(MES_START_DELAY_US);
    } else {
        let mut data = hw.read(gc::CP_MES_CNTL)?;
        data = cntl::MES_PIPE0_ACTIVE.set(data, 0);
        data = cntl::MES_PIPE1_ACTIVE.set(data, 0);
        data = cntl::MES_INVALIDATE_ICACHE.set(data, 1);
        data = cntl::MES_PIPE0_RESET.set(data, 1);
        data = cntl::MES_PIPE1_RESET.set(data, 1);
        data = cntl::MES_HALT.set(data, 1);
        hw.write(gc::CP_MES_CNTL, data)?;
    }

    Ok(())
}

/// mes_v11_0_get_fw_version: GP3_LO of each pipe holds the running version.
fn read_versions<H: Hardware + ?Sized>(hw: &mut H, mes: &mut MesState) -> Result<()> {
    if mes.sched_version != 0 && mes.kiq_version != 0 {
        return Ok(());
    }

    grbm_select(hw, MES_ME, SCHED_PIPE as u32, 0, 0)?;
    mes.sched_version = hw.read(gc::CP_MES_GP3_LO)?;
    grbm_select(hw, MES_ME, KIQ_PIPE as u32, 0, 0)?;
    mes.kiq_version = hw.read(gc::CP_MES_GP3_LO)?;
    grbm_select(hw, 0, 0, 0, 0)
}

/// Writes one MQD dword.
fn mqd_write<H: GpuMemory + ?Sized>(hw: &mut H, ring: &Ring, index: usize, value: u32) -> Result<()> {
    write_vram32(hw, ring.mqd_vram + index as u64 * 4, value)
}

fn order_base_2(value: u64) -> u32 {
    value.next_power_of_two().trailing_zeros()
}

/// mes_v11_0_mqd_init: the compute MQD of a MES pipe queue, written field by field.
fn mqd_init<H: Hardware + GpuMemory>(hw: &mut H, ring: &mut Ring, eop_size: u64) -> Result<()> {
    use super::mqd_v11::compute as m;
    use gc::{cp_hqd_eop_control as eop, cp_hqd_pq_control as pq, cp_hqd_pq_doorbell_control as db};

    hw.fill_vram64(ring.mqd_vram, 0, MQD_BYTES / 8)?;
    ring.wptr = 0;

    let eop_base = ring.eop_gpu_addr >> ADDRESS_SHIFT;
    let hqd_base = ring.gpu_addr >> ADDRESS_SHIFT;
    let eop_control = eop::EOP_SIZE.set(gc::CP_HQD_EOP_CONTROL_DEFAULT, order_base_2(eop_size / 4) - 1);
    let mut pq_control = gc::CP_HQD_PQ_CONTROL_DEFAULT;
    pq_control = pq::QUEUE_SIZE.set(pq_control, order_base_2(ring.ring_size as u64 / 4) - 1);
    pq_control = pq::RPTR_BLOCK_SIZE.set(pq_control, (order_base_2(PAGE_BYTES / 4) - 1) << RPTR_BLOCK_SHIFT);
    pq_control = pq::UNORD_DISPATCH.set(pq_control, 1);
    pq_control = pq::TUNNEL_DISPATCH.set(pq_control, 0);
    pq_control = pq::PRIV_STATE.set(pq_control, 1);
    pq_control = pq::KMD_QUEUE.set(pq_control, 1);
    pq_control = pq::NO_UPDATE_RPTR.set(pq_control, 1);
    let doorbell = match ring.place.doorbell_index {
        Some(index) => db::DOORBELL_EN.set(db::DOORBELL_OFFSET.set(0, index), 1),
        None => 0,
    };
    let persistent = gc::cp_hqd_persistent_state::PRELOAD_SIZE.set(gc::CP_HQD_PERSISTENT_STATE_DEFAULT, PRELOAD_SIZE);

    let fields = [
        (m::HEADER, MQD_HEADER),
        (m::COMPUTE_PIPELINESTAT_ENABLE, 1),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE0, 0xffff_ffff),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE1, 0xffff_ffff),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE2, 0xffff_ffff),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE3, 0xffff_ffff),
        (m::COMPUTE_MISC_RESERVED, COMPUTE_MISC_RESERVED),
        (m::CP_HQD_EOP_BASE_ADDR_LO, eop_base as u32),
        (m::CP_HQD_EOP_BASE_ADDR_HI, (eop_base >> 32) as u32),
        (m::CP_HQD_EOP_CONTROL, eop_control),
        (m::CP_MQD_BASE_ADDR_LO, ring.mqd_gpu_addr as u32 & 0xffff_fffc),
        (m::CP_MQD_BASE_ADDR_HI, (ring.mqd_gpu_addr >> 32) as u32),
        (m::CP_MQD_CONTROL, gc::cp_mqd_control::VMID.set(gc::CP_MQD_CONTROL_DEFAULT, 0)),
        (m::CP_HQD_PQ_BASE_LO, hqd_base as u32),
        (m::CP_HQD_PQ_BASE_HI, (hqd_base >> 32) as u32),
        (m::CP_HQD_PQ_RPTR_REPORT_ADDR_LO, ring.rptr_gpu_addr as u32 & 0xffff_fffc),
        (m::CP_HQD_PQ_RPTR_REPORT_ADDR_HI, (ring.rptr_gpu_addr >> 32) as u32 & 0xffff),
        (m::CP_HQD_PQ_WPTR_POLL_ADDR_LO, ring.wptr_gpu_addr as u32 & 0xffff_fff8),
        (m::CP_HQD_PQ_WPTR_POLL_ADDR_HI, (ring.wptr_gpu_addr >> 32) as u32 & 0xffff),
        (m::CP_HQD_PQ_CONTROL, pq_control),
        (m::CP_HQD_PQ_DOORBELL_CONTROL, doorbell),
        (m::CP_HQD_ACTIVE, 1),
        (m::CP_HQD_PERSISTENT_STATE, persistent),
        (m::CP_HQD_IB_CONTROL, gc::CP_HQD_IB_CONTROL_DEFAULT),
        (m::CP_HQD_IQ_TIMER, gc::CP_HQD_IQ_TIMER_DEFAULT),
        (m::CP_HQD_QUANTUM, gc::CP_HQD_QUANTUM_DEFAULT),
    ];

    for (index, value) in fields {
        mqd_write(hw, ring, index, value)?;
    }

    flush_hdp(hw)
}

/// Reads one MQD dword back, for programming the HQD registers from it.
fn mqd_read<H: GpuMemory + ?Sized>(hw: &mut H, ring: &Ring, index: usize) -> Result<u32> {
    read_vram32(hw, ring.mqd_vram + index as u64 * 4)
}

/// mes_v11_0_queue_init_register: programs the KIQ pipe HQD straight from its MQD.
fn queue_init_register<H: Hardware + GpuMemory + ?Sized>(hw: &mut H, ring: &Ring) -> Result<()> {
    use super::mqd_v11::compute as m;
    grbm_select(hw, MES_ME, ring.place.pipe, 0, 0)?;

    let vmid = gc::cp_hqd_vmid::VMID.set(hw.read(gc::CP_HQD_VMID)?, 0);
    hw.write(gc::CP_HQD_VMID, vmid)?;
    let doorbell = gc::cp_hqd_pq_doorbell_control::DOORBELL_EN.set(hw.read(gc::CP_HQD_PQ_DOORBELL_CONTROL)?, 0);
    hw.write(gc::CP_HQD_PQ_DOORBELL_CONTROL, doorbell)?;

    let copies = [(gc::CP_MQD_BASE_ADDR, m::CP_MQD_BASE_ADDR_LO), (gc::CP_MQD_BASE_ADDR_HI, m::CP_MQD_BASE_ADDR_HI)];
    for (reg, index) in copies {
        let value = mqd_read(hw, ring, index)?;
        hw.write(reg, value)?;
    }

    // Upstream reads CP_MQD_CONTROL, sets VMID 0, and then writes a plain 0.
    hw.write(gc::CP_MQD_CONTROL, 0)?;

    let copies = [
        (gc::CP_HQD_PQ_BASE, m::CP_HQD_PQ_BASE_LO),
        (gc::CP_HQD_PQ_BASE_HI, m::CP_HQD_PQ_BASE_HI),
        (gc::CP_HQD_PQ_RPTR_REPORT_ADDR, m::CP_HQD_PQ_RPTR_REPORT_ADDR_LO),
        (gc::CP_HQD_PQ_RPTR_REPORT_ADDR_HI, m::CP_HQD_PQ_RPTR_REPORT_ADDR_HI),
        (gc::CP_HQD_PQ_CONTROL, m::CP_HQD_PQ_CONTROL),
        (gc::CP_HQD_PQ_WPTR_POLL_ADDR, m::CP_HQD_PQ_WPTR_POLL_ADDR_LO),
        (gc::CP_HQD_PQ_WPTR_POLL_ADDR_HI, m::CP_HQD_PQ_WPTR_POLL_ADDR_HI),
        (gc::CP_HQD_PQ_DOORBELL_CONTROL, m::CP_HQD_PQ_DOORBELL_CONTROL),
        (gc::CP_HQD_PERSISTENT_STATE, m::CP_HQD_PERSISTENT_STATE),
        (gc::CP_HQD_ACTIVE, m::CP_HQD_ACTIVE),
    ];
    for (reg, index) in copies {
        let value = mqd_read(hw, ring, index)?;
        hw.write(reg, value)?;
    }

    grbm_select(hw, 0, 0, 0, 0)
}

/// gfx11 ring test helper for the KIQ: a scratch register write through the ring.
pub fn ring_test<H: Hardware + GpuMemory>(hw: &mut H, ring: &mut Ring) -> Result<()> {
    super::gfx11::ring_test(hw, ring)
}

/// mes_v11_0_kiq_enable_queue: the KIQ maps the scheduler queue.
fn kiq_enable_queue<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    s.kiq.alloc(MAP_QUEUES_SIZE)?;
    kiq_map_queues(&mut s.kiq, &s.mes_ring);
    s.kiq.commit(hw)?;
    ring_test(hw, &mut s.kiq)
}

/// mes_v11_0_queue_init.
fn queue_init<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, pipe: usize, resuming: bool) -> Result<()> {
    let ring = if pipe == SCHED_PIPE { &mut s.mes_ring } else { &mut s.kiq };
    if resuming {
        ring.restart(hw)?;
    }
    mqd_init(hw, ring, MES_EOP_SIZE)?;
    if pipe == SCHED_PIPE {
        kiq_enable_queue(hw, s)
    } else {
        queue_init_register(hw, ring)
    }
}

/// mes_v11_0_kiq_setting: tells the RLC which queue is the KIQ.
fn kiq_setting<H: Hardware + ?Sized>(hw: &mut H, ring: &Ring) -> Result<()> {
    let mut value = hw.read(gc::RLC_CP_SCHEDULERS)? & !SCHEDULER0_MASK;
    value |= (ring.place.me << 5) | (ring.place.pipe << 3) | ring.place.queue;
    hw.write(gc::RLC_CP_SCHEDULERS, value | SCHEDULER0_VALID)
}

/// mes_v11_0_kiq_hw_init: run from GFX cp_resume. Starts both pipes, the KIQ queue
/// and, on firmware that maps kernel queues itself, the scheduler.
/// Bring-up aid: the MES bring-up step running now (an index into BRINGUP_STEPS) and the
/// scheduler and KIQ firmware versions read from GP3_LO, for the probe's failure log.
pub static BRINGUP_STEP: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
/// Bring-up aid filled when a MES API frame times out: [which wait (1 previous fence,
/// 2 own fence, 3 status word), fence value, ring rptr, ring wptr, CP_MES_CNTL,
/// HQD active, HQD rptr, HQD doorbell control, doorbell index, GCVM L2 protection fault
/// status, CP_STAT, GRBM_STATUS, KIQ rptr writeback, KIQ HQD rptr, wb gpu address of the
/// fence, ring gpu address].
pub static BRINGUP_TIMEOUT: [core::sync::atomic::AtomicU64; 16] = [const { core::sync::atomic::AtomicU64::new(0) }; 16];
pub static BRINGUP_VERSIONS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub const BRINGUP_STEPS: [&str; 9] = [
    "start",
    "mes enable",
    "read versions",
    "kiq setting",
    "kiq queue init",
    "sched queue init",
    "set hw resources",
    "query sched status",
    "done",
];

fn bringup_step(index: u32) {
    BRINGUP_STEP.store(index, core::sync::atomic::Ordering::Relaxed);
}

pub fn kiq_hw_init<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, resuming: bool) -> Result<()> {
    let firmware = s.mes.firmware;
    bringup_step(1);
    enable(hw, &firmware, true)?;
    bringup_step(2);
    read_versions(hw, &mut s.mes)?;
    BRINGUP_VERSIONS
        .store((s.mes.sched_version as u64) << 32 | s.mes.kiq_version as u64, core::sync::atomic::Ordering::Relaxed);
    bringup_step(3);
    kiq_setting(hw, &s.kiq)?;

    bringup_step(4);
    queue_init(hw, s, KIQ_PIPE, resuming)?;
    s.mes.enable_legacy_queue_map = s.mes.sched_version & VERSION_MASK >= LEGACY_QUEUE_MAP_VERSION;

    if s.mes.enable_legacy_queue_map {
        hw_init(hw, s, resuming)?;
    }

    Ok(())
}

/// mes_v11_0_kiq_dequeue.
fn kiq_dequeue<H: Hardware + ?Sized>(hw: &mut H, ring: &Ring) -> Result<()> {
    use gc::cp_hqd_pq_doorbell_control as db;
    grbm_select(hw, MES_ME, ring.place.pipe, 0, 0)?;

    if hw.read(gc::CP_HQD_ACTIVE)? & 1 != 0 {
        hw.write(gc::CP_HQD_DEQUEUE_REQUEST, 1)?;

        for _ in 0..USEC_TIMEOUT {
            if hw.read(gc::CP_HQD_ACTIVE)? & 1 == 0 {
                break;
            }
            hw.delay_us(1);
        }
    }

    let value = db::DOORBELL_HIT.set(db::DOORBELL_EN.set(hw.read(gc::CP_HQD_PQ_DOORBELL_CONTROL)?, 0), 1);
    hw.write(gc::CP_HQD_PQ_DOORBELL_CONTROL, value)?;
    hw.write(gc::CP_HQD_PQ_DOORBELL_CONTROL, 0)?;
    hw.write(gc::CP_HQD_PQ_WPTR_LO, 0)?;
    hw.write(gc::CP_HQD_PQ_WPTR_HI, 0)?;
    hw.write(gc::CP_HQD_PQ_RPTR, 0)?;

    grbm_select(hw, 0, 0, 0, 0)
}

/// mes_v11_0_kiq_hw_fini: dequeues the scheduler queue and halts MES.
pub fn kiq_hw_fini<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    if s.mes.sched_ready {
        kiq_dequeue(hw, &s.mes_ring)?;
        s.mes.sched_ready = false;
    }

    let firmware = s.mes.firmware;
    enable(hw, &firmware, false)
}

/// Dequeues the MES scheduler pipe HQD and halts MES before a CP restart re-maps
/// s.mes_ring at wptr/rptr 0, even after sched_ready was cleared in software.
pub(super) fn halt_for_cp_restart<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    kiq_dequeue(hw, &s.mes_ring)?;
    let firmware = s.mes.firmware;
    enable(hw, &firmware, false)
}

/// mes_v11_0_hw_init: the scheduler queue, hardware resources and a status check.
/// After it the driver stops using the KIQ ring, which MES owns.
pub fn hw_init<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, resuming: bool) -> Result<()> {
    if s.mes.sched_ready {
        return Ok(());
    }

    bringup_step(5);
    queue_init(hw, s, SCHED_PIPE, resuming)?;
    bringup_step(6);
    set_hw_resources(hw, s)?;

    if s.mes.sched_version & VERSION_MASK >= HW_RESOURCES_1_VERSION {
        set_hw_resources_1(hw, s)?;
    }

    bringup_step(7);
    query_sched_status(hw, s)?;
    bringup_step(8);
    s.set_ready(crate::submit::state::RING_KIQ, false);
    // Keep the programmed GFXHUB value while graphics is still powered.
    // A later ADD_QUEUE may run during GFXOFF, including an SVM restore.
    s.mes.vm_context_cntl = hw.read(gc::GCVM_CONTEXT1_CNTL)?;
    s.mes.sched_ready = true;
    s.set_ready(crate::submit::state::RING_MES, true);
    Ok(())
}

/// A zeroed API frame with its header set.
fn frame(opcode: u32) -> [u32; api::API_FRAME_SIZE_IN_DWORDS] {
    let mut dw = [0u32; api::API_FRAME_SIZE_IN_DWORDS];
    dw[0] = API_TYPE_SCHEDULER | (opcode << 4) | ((api::API_FRAME_SIZE_IN_DWORDS as u32) << 12);
    dw
}

fn put32(dw: &mut [u32], byte_offset: usize, value: u32) {
    dw[byte_offset / 4] = value;
}

fn put64(dw: &mut [u32], byte_offset: usize, value: u64) {
    dw[byte_offset / 4] = value as u32;
    dw[byte_offset / 4 + 1] = (value >> 32) as u32;
}

fn set_bit(dw: &mut [u32], field: (usize, u32, u32), value: u32) {
    let (index, shift, width) = field;
    let mask = (((1u64 << width) - 1) as u32) << shift;
    dw[index] = (dw[index] & !mask) | ((value << shift) & mask);
}

/// mes_v11_0_submit_pkt_and_poll_completion: the frame, then a status query fenced on
/// the MES ring; waits for both and for the API status word in writeback.
pub fn submit_and_poll<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    frame: &mut [u32; api::API_FRAME_SIZE_IN_DWORDS],
    api_status: usize,
) -> Result<()> {
    submit_and_poll_timeout(hw, s, frame, api_status, API_TIMEOUT_US)
}

/// Same as submit_and_poll with a caller-supplied bounded timeout in microseconds.
pub fn submit_and_poll_timeout<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    frame: &mut [u32; api::API_FRAME_SIZE_IN_DWORDS],
    api_status: usize,
    timeout_us: u32,
) -> Result<()> {
    let status_slot = s.wb.get()?;
    let status_gpu = s.wb.gpu_address(status_slot);
    let status_vram = s.wb.vram_offset(status_slot);
    let result = submit_with_status(hw, s, frame, api_status, status_gpu, status_vram, timeout_us);
    if result == Err(Error::TimedOut) {
        record_timeout(hw, s);
    }

    s.wb.free(status_slot);
    result
}

/// BRING-UP (temporary): MES program counters of the scheduler pipe, sampled three
/// times, then the KIQ pipe; and the first dwords of sch_ctx and the query fence slot.
pub static BRINGUP_MES_PC: [core::sync::atomic::AtomicU64; 8] = [const { core::sync::atomic::AtomicU64::new(0) }; 8];

/// Fills BRINGUP_TIMEOUT (all reads best effort).
fn record_timeout<H: Hardware + GpuMemory>(hw: &mut H, s: &SubmitState) {
    use core::sync::atomic::Ordering::Relaxed;
    let ring = &s.mes_ring;
    let fence = read_vram32(hw, ring.fence.vram_offset()).unwrap_or(u32::MAX) as u64;
    let rptr = read_vram64(hw, ring.rptr_vram).unwrap_or(u64::MAX);
    let mes_cntl = hw.read(gc::CP_MES_CNTL).unwrap_or(u32::MAX) as u64;
    let _ = grbm_select(hw, MES_ME, SCHED_PIPE as u32, 0, 0);
    let active = hw.read(gc::CP_HQD_ACTIVE).unwrap_or(u32::MAX) as u64;
    let hqd_rptr = hw.read(gc::CP_HQD_PQ_RPTR).unwrap_or(u32::MAX) as u64;
    let doorbell = hw.read(gc::CP_HQD_PQ_DOORBELL_CONTROL).unwrap_or(u32::MAX) as u64;
    {
        use core::sync::atomic::Ordering::Relaxed;
        let instr_pntr = crate::regs::Reg::new(GC_HWID, 0x2813, 1);
        for sample in &BRINGUP_MES_PC[..3] {
            sample.store(hw.read(instr_pntr).unwrap_or(u32::MAX) as u64, Relaxed);
            hw.delay_us(100);
        }
        let _ = grbm_select(hw, MES_ME, KIQ_PIPE as u32, 0, 0);
        BRINGUP_MES_PC[3].store(hw.read(instr_pntr).unwrap_or(u32::MAX) as u64, Relaxed);
        let _ = grbm_select(hw, MES_ME, SCHED_PIPE as u32, 0, 0);
        let sch = s.wb.vram_offset(s.mes.sch_ctx_slot[SCHED_PIPE]);
        let fence = s.wb.vram_offset(s.mes.query_status_slot[SCHED_PIPE]);
        BRINGUP_MES_PC[4].store(read_vram64(hw, sch).unwrap_or(u64::MAX), Relaxed);
        BRINGUP_MES_PC[5].store(read_vram64(hw, sch + 8).unwrap_or(u64::MAX), Relaxed);
        BRINGUP_MES_PC[6].store(read_vram64(hw, fence).unwrap_or(u64::MAX), Relaxed);
        BRINGUP_MES_PC[7].store(hw.read(gc::CP_MES_CNTL).unwrap_or(u32::MAX) as u64, Relaxed);
    }
    let _ = grbm_select(hw, MES_ME, KIQ_PIPE as u32, 0, 0);
    let kiq_hqd_rptr = hw.read(gc::CP_HQD_PQ_RPTR).unwrap_or(u32::MAX) as u64;
    let _ = grbm_select(hw, 0, 0, 0, 0);
    let kiq_rptr = read_vram64(hw, s.kiq.rptr_vram).unwrap_or(u64::MAX);
    let values = [
        fence,
        rptr,
        ring.wptr,
        mes_cntl,
        active,
        hqd_rptr,
        doorbell,
        ring.place.doorbell_index.unwrap_or(u32::MAX) as u64,
        hw.read(gc::GCVM_L2_PROTECTION_FAULT_STATUS).unwrap_or(u32::MAX) as u64,
        hw.read(gc::CP_STAT).unwrap_or(u32::MAX) as u64,
        hw.read(gc::GRBM_STATUS).unwrap_or(u32::MAX) as u64,
        kiq_rptr,
        kiq_hqd_rptr,
        ring.fence.gpu_address(),
        ring.gpu_addr,
    ];
    for (slot, value) in BRINGUP_TIMEOUT[1..].iter().zip(values) {
        slot.store(value, Relaxed);
    }
}

fn submit_with_status<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    frame: &mut [u32; api::API_FRAME_SIZE_IN_DWORDS],
    api_status: usize,
    status_gpu: u64,
    status_vram: u64,
    timeout_us: u32,
) -> Result<()> {
    write_vram64(hw, status_vram, 0)?;

    let ring = &mut s.mes_ring;
    ring.alloc((2 * api::API_FRAME_SIZE_IN_DWORDS) as u32)?;
    let seq = ring.fence.next_seq();
    let previous = seq.wrapping_sub(MES_HW_SUBMISSION * 2 - 1);

    if let Err(error) = ring.fence.wait_polling(hw, previous, timeout_us, POLL_STEP_US) {
        ring.undo();
        BRINGUP_TIMEOUT[0].store(1, core::sync::atomic::Ordering::Relaxed);
        return Err(error);
    }

    put64(frame, api_status, status_gpu);
    put64(frame, api_status + 8, 1);
    ring.write_all(frame);

    let mut status = self::frame(OP_QUERY_SCHEDULER_STATUS);
    put64(&mut status, api::query_mes_status::API_STATUS, ring.fence.gpu_address());
    put64(&mut status, api::query_mes_status::API_STATUS + 8, seq as u64);
    ring.write_all(&status);
    ring.commit(hw)?;

    BRINGUP_TIMEOUT[0].store(2, core::sync::atomic::Ordering::Relaxed);
    ring.fence.wait_polling(hw, seq, timeout_us, POLL_STEP_US)?;

    if read_vram64(hw, status_vram)? == 0 {
        BRINGUP_TIMEOUT[0].store(3, core::sync::atomic::Ordering::Relaxed);
        return Err(Error::TimedOut);
    }

    Ok(())
}

/// Register segment bases of one IP, as reg_offset[IP][0][i].
fn bases(map: &IpMap, hw_id: u16) -> [u32; MAX_HWIP_SEGMENT] {
    let mut out = [0; MAX_HWIP_SEGMENT];

    if let Some(entry) = map.find(hw_id, 0) {
        for (index, base) in entry.bases[..entry.base_count as usize].iter().enumerate().take(MAX_HWIP_SEGMENT) {
            out[index] = *base;
        }
    }

    out
}

/// AMDGPU_MES_PRIORITY levels map one to one onto MES levels in SET_HW_RESOURCES.
const SEGMENTS_SENT: usize = 5;

/// mes_v11_0_set_hw_resources.
pub fn set_hw_resources<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    use api::set_hw_resources as f;
    let mut dw = frame(OP_SET_HW_RSRC);
    let mes = s.mes;

    put32(&mut dw, f::VMID_MASK_MMHUB, VMID_UQ_MASK);
    put32(&mut dw, f::VMID_MASK_GFXHUB, VMID_UQ_MASK);
    put32(&mut dw, f::GDS_SIZE, GDS_SIZE);
    put32(&mut dw, f::PAGING_VMID, 0);
    put64(&mut dw, f::G_SCH_CTX_GPU_MC_PTR, s.wb.gpu_address(mes.sch_ctx_slot[SCHED_PIPE]));
    put64(&mut dw, f::QUERY_STATUS_FENCE_GPU_MC_PTR, s.wb.gpu_address(mes.query_status_slot[SCHED_PIPE]));

    for (pipe, mask) in mes.compute_hqd_mask.iter().enumerate() {
        put32(&mut dw, f::COMPUTE_HQD_MASK + pipe * 4, *mask);
    }
    for (pipe, mask) in mes.gfx_hqd_mask.iter().enumerate() {
        put32(&mut dw, f::GFX_HQD_MASK + pipe * 4, *mask);
    }
    for (pipe, mask) in mes.sdma_hqd_mask.iter().enumerate() {
        put32(&mut dw, f::SDMA_HQD_MASK + pipe * 4, *mask);
    }
    for (level, doorbell) in mes.aggregated_doorbells.iter().enumerate() {
        put32(&mut dw, f::AGGREGATED_DOORBELLS + level * 4, *doorbell);
    }

    let (gc_bases, mmhub_bases, oss_bases) =
        (bases(hw.ip_map(), GC_HWID), bases(hw.ip_map(), MMHUB_HWID), bases(hw.ip_map(), OSSSYS_HWID));
    for segment in 0..SEGMENTS_SENT {
        put32(&mut dw, f::GC_BASE + segment * 4, gc_bases[segment]);
        put32(&mut dw, f::MMHUB_BASE + segment * 4, mmhub_bases[segment]);
        put32(&mut dw, f::OSSSYS_BASE + segment * 4, oss_bases[segment]);
    }

    set_bit(&mut dw, f::DISABLE_RESET, 1);
    set_bit(&mut dw, f::DISABLE_MES_LOG, 1);
    set_bit(&mut dw, f::USE_DIFFERENT_VMID_COMPUTE, 1);
    set_bit(&mut dw, f::ENABLE_REG_ACTIVE_POLL, 1);
    set_bit(&mut dw, f::ENABLE_LEVEL_PROCESS_QUANTUM_CHECK, 1);

    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// mes_v11_0_set_hw_resources_1: the cleaner shader fence lives in resource_1.
pub fn set_hw_resources_1<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    use api::set_hw_resources_1 as f;
    let mut dw = frame(OP_SET_HW_RSRC_1);
    put64(&mut dw, f::CLEANER_SHADER_FENCE_MC_ADDR, s.mes.resource_1_gpu);

    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// mes_v11_0_query_sched_status: MES answers, or the scheduler is busy.
pub fn query_sched_status<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    let mut dw = frame(OP_QUERY_SCHEDULER_STATUS);
    submit_and_poll(hw, s, &mut dw, api::query_mes_status::API_STATUS)
}

/// Short-deadline MES health probe used before recovery trusts MES (RC07).
/// Returns NoDevice when MES is not running, or TimedOut when MES does not answer
/// within HEALTH_CHECK_TIMEOUT_US so recovery leaves the unconfirmed queue alone.
pub fn health_check<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }

    let mut dw = frame(OP_QUERY_SCHEDULER_STATUS);
    submit_and_poll_timeout(hw, s, &mut dw, api::query_mes_status::API_STATUS, HEALTH_CHECK_TIMEOUT_US)
}

/// mes_v11_0_reset_hw_queue through the API (use_mmio false), as amdgpu_mes_reset_legacy_queue
/// sends it: a legacy gfx queue is named by pipe, queue, MQD, write pointer and VMID;
/// other queues by doorbell. Bounded by the API deadline.
pub fn reset_legacy_queue<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    ring_id: u32,
    vmid: u32,
) -> Result<()> {
    use api::reset as f;
    let ring = s.ring_mut(ring_id).ok_or(Error::InvalidArgument)?;
    let mut dw = frame(OP_RESET);
    let doorbell = ring.place.doorbell_index.unwrap_or(0);

    put32(&mut dw, f::QUEUE_TYPE, queue_type(ring));
    if ring.funcs.ring_type == RingType::Gfx {
        set_bit(&mut dw, f::RESET_LEGACY_GFX, 1);
        put32(&mut dw, f::PIPE_ID_LP, ring.place.pipe);
        put32(&mut dw, f::QUEUE_ID_LP, ring.place.queue);
        put64(&mut dw, f::MQD_MC_ADDR_LP, ring.mqd_gpu_addr);
        put32(&mut dw, f::DOORBELL_OFFSET_LP, doorbell);
        put64(&mut dw, f::WPTR_ADDR_LP, ring.wptr_gpu_addr);
        put32(&mut dw, f::VMID_ID_LP, vmid);
    } else {
        set_bit(&mut dw, f::RESET_QUEUE_ONLY, 1);
        put32(&mut dw, f::DOORBELL_OFFSET, doorbell);
    }

    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// Polls a register until the bits of mask clear, adev->usec_timeout times 1 us apart.
fn wait_clear<H: Hardware + ?Sized>(hw: &mut H, dword: u32, mask: u32) -> Result<()> {
    for _ in 0..USEC_TIMEOUT {
        if hw.read_dword(dword)? & mask == 0 {
            return Ok(());
        }
        hw.delay_us(1);
    }

    Err(Error::TimedOut)
}

/// HQD_ACTIVE bit 0, and the CP_HQD_DEQUEUE_REQUEST and SPI values of a compute reset.
const HQD_ACTIVE: u32 = 1;
const DEQUEUE_REQUEST_RESET: u32 = 0x2;
const SPI_QUEUE_RESET: u32 = 0x1;

/// mes_v11_0_reset_queue_mmio for kernel queues: a gfx queue through CP_VMID_RESET, a
/// compute queue by dequeue request and SPI reset (GFX 11 compute uses MMIO for reset),
/// an SDMA queue by its reset request; each waits for the hardware to let go.
pub fn reset_queue_mmio<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    ring_id: u32,
    vmid: u32,
) -> Result<()> {
    if reset_queue_mmio_traced(hw, s, ring_id, vmid, |_| {})? {
        Ok(())
    } else {
        Err(Error::TimedOut)
    }
}

/// False only after a confirmed direct request failed both release polls.
pub(super) fn reset_queue_mmio_traced<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    ring_id: u32,
    vmid: u32,
    mut trace: impl FnMut(core::fmt::Arguments<'_>),
) -> Result<bool> {
    let ring = s.ring(ring_id).ok_or(Error::InvalidArgument)?;
    let (ring_type, place) = (ring.funcs.ring_type, ring.place);

    match ring_type {
        RingType::Gfx | RingType::Compute => {
            super::gfx11::Gfx11::set_safe_mode(hw)
                .inspect_err(|error| trace(format_args!("queue reset: RLC safe mode {:?}", error)))?;
            let reset = reset_cp_queue_mmio(hw, ring_type, place, vmid, &mut trace);
            let deselect = grbm_select(hw, 0, 0, 0, 0);
            let exit = super::gfx11::Gfx11::unset_safe_mode(hw);
            let pending = reset?;
            deselect.and(exit)?;
            if let Some(mask) = pending {
                // A direct GFX reset may finish after RLC leaves safe mode.
                // Observe the original request only. Never send a second reset
                // or let MES reuse the queue while either indicator is busy.
                grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
                let released = wait_late_gfx_release(hw, mask);
                let deselect = grbm_select(hw, 0, 0, 0, 0);
                deselect?;
                match released {
                    Err(Error::TimedOut) => {
                        // An inactive queue with a pending VMID request is
                        // ambiguous. Do not issue a competing engine reset.
                        grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
                        let active = hw.read(gc::CP_GFX_HQD_ACTIVE);
                        grbm_select(hw, 0, 0, 0, 0)?;
                        if active? & HQD_ACTIVE == 0 {
                            return Err(Error::TimedOut);
                        }
                        return Ok(false);
                    }
                    other => other?,
                }
                trace(format_args!("graphics reset: queue released after safe mode"));
            }
            Ok(true)
        }
        RingType::Sdma => {
            let register = if place.instance == 0 { gc::SDMA0_QUEUE_RESET_REQ } else { gc::SDMA1_QUEUE_RESET_REQ };
            let dword = hw.reg_offset(register, 0)?;
            let request = 1 << place.queue;
            hw.write_dword(dword, request)?;
            wait_clear(hw, dword, request).map(|()| true)
        }
        _ => Err(Error::InvalidArgument),
    }
}

fn wait_late_gfx_release<H: Hardware + ?Sized>(hw: &mut H, mask: u32) -> Result<()> {
    for _ in 0..10_000 {
        if hw.read(gc::CP_VMID_RESET)? & mask == 0 && hw.read(gc::CP_GFX_HQD_ACTIVE)? & HQD_ACTIVE == 0 {
            return Ok(());
        }
        hw.delay_us(1);
    }
    Err(Error::TimedOut)
}

/// Return a queue mask only when a direct reset was issued but HQD is still active.
fn reset_cp_queue_mmio<H: Hardware + ?Sized>(
    hw: &mut H,
    ring_type: RingType,
    place: RingPlace,
    vmid: u32,
    trace: &mut impl FnMut(core::fmt::Arguments<'_>),
) -> Result<Option<u32>> {
    if ring_type == RingType::Compute {
        grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
        hw.write(gc::CP_HQD_DEQUEUE_REQUEST, DEQUEUE_REQUEST_RESET)?;
        hw.write(gc::SPI_COMPUTE_QUEUE_RESET, SPI_QUEUE_RESET)?;
        let active = hw.reg_offset(gc::CP_HQD_ACTIVE, 0)?;
        return wait_clear(hw, active, HQD_ACTIVE).map(|()| None);
    }

    if !(1..16).contains(&vmid) || place.pipe > 1 || place.queue >= 8 {
        return Err(Error::InvalidArgument);
    }
    let queue = if place.pipe == 0 { gc::cp_vmid_reset::PIPE0_QUEUES } else { gc::cp_vmid_reset::PIPE1_QUEUES };
    let request = gc::cp_vmid_reset::RESET_REQUEST.set(0, 1 << vmid);
    gfx_index_mutex(hw, true).inspect_err(|_| trace(format_args!("graphics reset: index mutex unavailable")))?;
    let reset = (|| {
        grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
        let saved = hw.read(gc::GRBM_GFX_INDEX)?;
        hw.write(gc::GRBM_GFX_INDEX, gc::grbm_gfx_index::SE_BROADCAST_WRITES.mask)?;
        let write = hw.write(gc::CP_VMID_RESET, queue.set(request, 1 << place.queue));
        write.and(hw.write(gc::GRBM_GFX_INDEX, saved))
    })();
    let deselect = grbm_select(hw, 0, 0, 0, 0);
    let unlock = gfx_index_mutex(hw, false).inspect_err(|_| trace(format_args!("graphics reset: mutex release failed")));
    reset.and(deselect).and(unlock)?;

    grbm_select(hw, place.me, place.pipe, place.queue, 0)?;
    let active = hw.reg_offset(gc::CP_GFX_HQD_ACTIVE, 0)?;
    match wait_clear(hw, active, HQD_ACTIVE) {
        Ok(()) => Ok(None),
        Err(Error::TimedOut) => {
            let pending = hw.read(gc::CP_VMID_RESET)?;
            trace(format_args!("graphics reset: HQD release pending, CP_VMID_RESET={:x}", pending));
            Ok(Some(queue.set(0, 1 << place.queue)))
        }
        Err(error) => Err(error),
    }
}

/// Serialize indexed graphics writes with firmware (ME 2, pipe 0).
/// On release firmware may have already taken ownership.
pub(super) fn gfx_index_mutex<H: Hardware + ?Sized>(hw: &mut H, acquire: bool) -> Result<()> {
    use gc::cp_gfx_index_mutex as mutex;
    let client = mutex::CLIENTID.set(0, 4);
    let owned = client | mutex::REQUEST.mask;
    for _ in 0..USEC_TIMEOUT {
        hw.write(gc::CP_GFX_INDEX_MUTEX, if acquire { owned } else { client })?;
        if (hw.read(gc::CP_GFX_INDEX_MUTEX)? == owned) == acquire {
            return Ok(());
        }
        hw.delay_us(1);
    }
    Err(Error::TimedOut)
}

/// MES 0x63 and later take SUSPEND and RESUME of all gangs (amdgpu_mes_suspend_resume_all_supported).
const SUSPEND_RESUME_ALL_VERSION: u32 = 0x63;
/// MES11_HUNG_DB_OFFSET_ARRAY_SIZE: doorbells of hung queues in [0..4], their HQD info in [4..8].
pub const HUNG_DB_ARRAY_DWORDS: usize = 8;
pub const HUNG_HQD_INFO_OFFSET: usize = 4;
/// AMDGPU_MES_INVALID_DB_OFFSET: an unused entry of the hung-queue array.
pub const INVALID_DB_OFFSET: u32 = 0xffff_ffff;

/// True when this MES can suspend and resume every gang at once.
pub fn suspend_resume_all_supported(s: &SubmitState) -> bool {
    s.mes.sched_version & VERSION_MASK >= SUSPEND_RESUME_ALL_VERSION
}

/// amdgpu_mes_suspend: MES preempts every gang. Success means no queue is hung on the
/// pipes MES owns; a failure means some queue would not let go.
pub fn suspend_all<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    use api::suspend as f;
    if !suspend_resume_all_supported(s) {
        return Ok(());
    }

    let mut dw = frame(OP_SUSPEND);
    set_bit(&mut dw, f::SUSPEND_ALL_GANGS, 1);
    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// amdgpu_mes_resume: every gang that is not hung runs again.
pub fn resume_all<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState) -> Result<()> {
    use api::resume as f;
    if !suspend_resume_all_supported(s) {
        return Ok(());
    }

    let mut dw = frame(OP_RESUME);
    set_bit(&mut dw, f::RESUME_ALL_GANGS, 1);
    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// Doorbells of queues MES found hung, and each one's HQD info word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HungQueues {
    pub doorbells: [u32; HUNG_HQD_INFO_OFFSET],
    pub hqd_info: [u32; HUNG_HQD_INFO_OFFSET],
    pub count: usize,
}

/// amdgpu_mes_detect_and_reset_hung_queues with detect_only: MES writes the doorbell of
/// every hung queue of the type into a writeback slot the driver cleared first.
pub fn detect_hung_queues<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    ring_type: RingType,
) -> Result<HungQueues> {
    use api::reset as f;
    let queue_type = match ring_type {
        RingType::Gfx => QUEUE_TYPE_GFX,
        RingType::Compute => QUEUE_TYPE_COMPUTE,
        RingType::Sdma => QUEUE_TYPE_SDMA,
        _ => return Err(Error::InvalidArgument),
    };

    let slot = s.wb.get()?;
    let vram = s.wb.vram_offset(slot);
    let found = (|| {
        for index in 0..HUNG_DB_ARRAY_DWORDS {
            write_vram32(hw, vram + index as u64 * 4, INVALID_DB_OFFSET)?;
        }

        let mut dw = frame(OP_RESET);
        put32(&mut dw, f::QUEUE_TYPE, queue_type);
        put64(&mut dw, f::DOORBELL_OFFSET_ADDR, s.wb.gpu_address(slot));
        set_bit(&mut dw, f::HANG_DETECT_ONLY, 1);
        submit_and_poll(hw, s, &mut dw, f::API_STATUS)?;

        let mut hung = HungQueues::default();
        for index in 0..HUNG_HQD_INFO_OFFSET {
            let doorbell = read_vram32(hw, vram + index as u64 * 4)?;
            if doorbell != INVALID_DB_OFFSET {
                hung.doorbells[hung.count] = doorbell;
                hung.hqd_info[hung.count] = read_vram32(hw, vram + (HUNG_HQD_INFO_OFFSET + index) as u64 * 4)?;
                hung.count += 1;
            }
        }
        Ok(hung)
    })();

    s.wb.free(slot);
    found
}

/// AMDGPU_HW_IP_GFX, _COMPUTE and _DMA: the queue_type amdgpu_mes passes for user
/// queues, converted to MES_QUEUE_TYPE as convert_to_mes_queue_type does.
pub const fn user_queue_type(hw_ip: u32) -> u32 {
    match hw_ip {
        1 => QUEUE_TYPE_COMPUTE,
        2 => QUEUE_TYPE_SDMA,
        _ => QUEUE_TYPE_GFX,
    }
}

/// struct mes_add_queue_input as mes_userq_map fills it for a user queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AddQueue {
    pub process_id: u32,
    pub page_table_base_addr: u64,
    pub process_va_start: u64,
    pub process_va_end: u64,
    pub process_quantum: u64,
    pub process_context_addr: u64,
    pub gang_quantum: u64,
    pub gang_context_addr: u64,
    /// AMDGPU_MES_PRIORITY_LEVEL_*, the same numbers as MES_AMD_PRIORITY_LEVEL.
    pub inprocess_gang_priority: u32,
    pub gang_global_priority_level: u32,
    pub doorbell_offset: u32,
    pub mqd_addr: u64,
    /// The user's write pointer VA and the MC address MES polls (API 2 and later).
    pub wptr_addr: u64,
    pub wptr_mc_addr: u64,
    /// AMDGPU_HW_IP_* of the queue.
    pub hw_ip: u32,
    /// The dword ring size MES keeps for AQL queues in the gds_size field.
    pub queue_size_dw: u32,
    /// KFD queues (add_queue_mes): the process is KFD's, the queue may be AQL, and the
    /// CWSR trap handler and its TMA run on the queue's waves.
    pub is_kfd_process: bool,
    pub is_aql_queue: bool,
    pub trap_handler_addr: u64,
    pub tma_addr: u64,
    pub trap_en: bool,
    /// The process context keeps what SET_SHADER_DEBUGGER stored (a debugged runtime).
    pub skip_process_ctx_clear: bool,
    /// A queue holding GWS runs alone on its pipe.
    pub exclusively_scheduled: bool,
}

/// The API version is the field above the firmware revision (AMDGPU_MES_API_VERSION).
const API_VERSION_SHIFT: u32 = 12;
const API_VERSION_FIELD: u32 = 0x00ff_f000;
/// From API version 2, ADD_QUEUE takes the write pointer's MC address.
const WPTR_MC_API_VERSION: u32 = 2;

/// mes_v11_0_add_hw_queue.
pub fn add_hw_queue<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, input: &AddQueue) -> Result<()> {
    use api::add_queue as f;

    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }

    let mut dw = frame(OP_ADD_QUEUE);
    put32(&mut dw, f::PROCESS_ID, input.process_id);
    put64(&mut dw, f::PAGE_TABLE_BASE_ADDR, input.page_table_base_addr);
    put64(&mut dw, f::PROCESS_VA_START, input.process_va_start);
    put64(&mut dw, f::PROCESS_VA_END, input.process_va_end);
    put64(&mut dw, f::PROCESS_QUANTUM, input.process_quantum);
    put64(&mut dw, f::PROCESS_CONTEXT_ADDR, input.process_context_addr);
    put64(&mut dw, f::GANG_QUANTUM, input.gang_quantum);
    put64(&mut dw, f::GANG_CONTEXT_ADDR, input.gang_context_addr);
    put32(&mut dw, f::INPROCESS_GANG_PRIORITY, input.inprocess_gang_priority);
    put32(&mut dw, f::GANG_GLOBAL_PRIORITY_LEVEL, input.gang_global_priority_level);
    put32(&mut dw, f::DOORBELL_OFFSET, input.doorbell_offset);
    put64(&mut dw, f::MQD_ADDR, input.mqd_addr);

    let api_version = (s.mes.sched_version & API_VERSION_FIELD) >> API_VERSION_SHIFT;
    let wptr = if api_version >= WPTR_MC_API_VERSION { input.wptr_mc_addr } else { input.wptr_addr };
    put64(&mut dw, f::WPTR_ADDR, wptr);
    put32(&mut dw, f::QUEUE_TYPE, user_queue_type(input.hw_ip));
    put32(&mut dw, f::VM_CONTEXT_CNTL, s.mes.vm_context_cntl);
    // For KFD gds_size carries the AQL ring size; amdgpu sets it for every queue.
    put32(&mut dw, f::GDS_SIZE, input.queue_size_dw);
    put64(&mut dw, f::TRAP_HANDLER_ADDR, input.trap_handler_addr);
    put64(&mut dw, f::TMA_ADDR, input.tma_addr);
    set_bit(&mut dw, f::IS_KFD_PROCESS, input.is_kfd_process as u32);
    set_bit(&mut dw, f::IS_AQL_QUEUE, input.is_aql_queue as u32);
    set_bit(&mut dw, f::TRAP_EN, input.trap_en as u32);
    set_bit(&mut dw, f::SKIP_PROCESS_CTX_CLEAR, input.skip_process_ctx_clear as u32);
    set_bit(&mut dw, f::EXCLUSIVELY_SCHEDULED, input.exclusively_scheduled as u32);

    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// What SET_SHADER_DEBUGGER sends for one process (amdgpu_mes_set_shader_debugger).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderDebugger {
    pub process_context_addr: u64,
    /// SQ_DEBUG single_memop and single_alu_op (KFD_DBG_TRAP_FLAG_*).
    pub flags: u32,
    pub spi_gdbg_per_vmid_cntl: u32,
    pub tcp_watch_cntl: [u32; 4],
    pub trap_en: bool,
}

/// gmc_v11_0_flush_gpu_tlb: once MES runs it owns the invalidate and
/// acknowledgement pair so GFXOFF cannot interrupt a CPU register poll.
pub fn flush_tlb<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, vmid: u32, flush_type: u32) -> Result<()> {
    use super::vmhub::{invalidate_request, GART_INVALIDATION_ENGINE, GFXHUB_REGS, MMHUB_REGS};
    use api::misc as f;

    const MISC_WAIT_REG_MEM: u32 = 4;
    const WRM_OPERATION_WR_WAIT_WR_REG: u32 = 1;
    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }
    if vmid >= 16 {
        return Err(Error::InvalidArgument);
    }
    for hub in [&MMHUB_REGS, &GFXHUB_REGS] {
        let engine = GART_INVALIDATION_ENGINE * hub.eng_distance();
        let mut dw = frame(OP_MISC);
        put32(&mut dw, f::OPCODE, MISC_WAIT_REG_MEM);
        put32(&mut dw, f::WAIT_REG_MEM_OP, WRM_OPERATION_WR_WAIT_WR_REG);
        put32(&mut dw, f::WAIT_REG_MEM_REFERENCE, invalidate_request(vmid, flush_type));
        put32(&mut dw, f::WAIT_REG_MEM_MASK, 1 << vmid);
        put32(&mut dw, f::WAIT_REG_MEM_REG_OFFSET1, hw.reg_offset(hub.eng0_req, engine)?);
        put32(&mut dw, f::WAIT_REG_MEM_REG_OFFSET2, hw.reg_offset(hub.eng0_ack, engine)?);
        submit_and_poll(hw, s, &mut dw, f::API_STATUS)?;
        if hub.kind == super::vmhub::HubKind::Mmhub {
            super::vmhub::invalidate_mmhub_private_l2(hw)?;
        }
    }
    Ok(())
}

/// mes_v11_0_misc_op(MES_MISC_OP_SET_SHADER_DEBUGGER): the process's debug registers,
/// which MES loads whenever it maps the process. trap_en goes only to API 14 and later.
pub fn set_shader_debugger<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    input: &ShaderDebugger,
) -> Result<()> {
    use api::misc as f;

    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }
    if input.flags & SHADER_DEBUGGER_FLAG_PROCESS_CTX_FLUSH != 0 {
        return Err(Error::InvalidArgument);
    }

    let mut dw = frame(OP_MISC);
    put32(&mut dw, f::OPCODE, MISC_SET_SHADER_DEBUGGER);
    put64(&mut dw, f::SET_SHADER_DEBUGGER_PROCESS_CONTEXT_ADDR, input.process_context_addr);
    put32(&mut dw, f::SET_SHADER_DEBUGGER_FLAGS, input.flags);
    put32(&mut dw, f::SET_SHADER_DEBUGGER_SPI_GDBG_PER_VMID_CNTL, input.spi_gdbg_per_vmid_cntl);
    for (index, cntl) in input.tcp_watch_cntl.iter().enumerate() {
        put32(&mut dw, f::SET_SHADER_DEBUGGER_TCP_WATCH_CNTL + index * 4, *cntl);
    }
    let api_version = (s.mes.sched_version & API_VERSION_FIELD) >> API_VERSION_SHIFT;
    if api_version >= SHADER_DEBUGGER_TRAP_EN_API_VERSION {
        put32(&mut dw, f::SET_SHADER_DEBUGGER_TRAP_EN, input.trap_en as u32);
    }

    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// amdgpu_mes_flush_shader_debugger: tells MES to drop its cached pointer to a
/// closing process's context page before the page is retired or reused.
pub fn flush_process_ctx<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    process_context_addr: u64,
) -> Result<()> {
    use api::misc as f;

    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }

    let mut dw = frame(OP_MISC);
    put32(&mut dw, f::OPCODE, MISC_SET_SHADER_DEBUGGER);
    put64(&mut dw, f::SET_SHADER_DEBUGGER_PROCESS_CONTEXT_ADDR, process_context_addr);
    put32(&mut dw, f::SET_SHADER_DEBUGGER_FLAGS, SHADER_DEBUGGER_FLAG_PROCESS_CTX_FLUSH);
    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// mes_v11_0_remove_hw_queue: normal removal only needs doorbell and gang.
pub fn remove_hw_queue<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    doorbell_offset: u32,
    gang_context_addr: u64,
) -> Result<()> {
    use api::remove_queue as f;

    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }

    let mut dw = frame(OP_REMOVE_QUEUE);
    put32(&mut dw, f::DOORBELL_OFFSET, doorbell_offset);
    put64(&mut dw, f::GANG_CONTEXT_ADDR, gang_context_addr);
    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// mes_v11_0_suspend_gang for one gang: MES preempts it and then writes value to the
/// fence address, which the caller polls (mes_userq_preempt).
pub fn suspend_gang<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    gang_context_addr: u64,
    fence_addr: u64,
    fence_value: u32,
    timeout_us: u32,
) -> Result<()> {
    use api::suspend as f;

    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }

    let mut dw = frame(OP_SUSPEND);
    put64(&mut dw, f::GANG_CONTEXT_ADDR, gang_context_addr);
    put64(&mut dw, f::SUSPEND_FENCE_ADDR, fence_addr);
    put32(&mut dw, f::SUSPEND_FENCE_VALUE, fence_value);

    submit_and_poll_timeout(hw, s, &mut dw, f::API_STATUS, timeout_us)
}

/// mes_v11_0_resume_gang for one gang.
pub fn resume_gang<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    gang_context_addr: u64,
    timeout_us: u32,
) -> Result<()> {
    use api::resume as f;

    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }

    let mut dw = frame(OP_RESUME);
    put64(&mut dw, f::GANG_CONTEXT_ADDR, gang_context_addr);

    submit_and_poll_timeout(hw, s, &mut dw, f::API_STATUS, timeout_us)
}

/// mes_userq_reset_hw: mes_v11_0_reset_hw_queue for a user queue (reset_queue_only by
/// doorbell), then remove_hw_queue. Each frame has the short health-check deadline, so a
/// wedged MES fails fast and the caller escalates (RC16).
pub fn reset_user_queue<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    doorbell_offset: u32,
    gang_context_addr: u64,
    hw_ip: u32,
) -> Result<()> {
    if !s.mes.sched_ready {
        return Err(Error::NoDevice);
    }

    {
        use api::reset as f;
        let mut dw = frame(OP_RESET);
        put32(&mut dw, f::QUEUE_TYPE, user_queue_type(hw_ip));
        set_bit(&mut dw, f::RESET_QUEUE_ONLY, 1);
        put32(&mut dw, f::DOORBELL_OFFSET, doorbell_offset);
        submit_and_poll_timeout(hw, s, &mut dw, f::API_STATUS, HEALTH_CHECK_TIMEOUT_US)?;
    }

    use api::remove_queue as f;
    let mut dw = frame(OP_REMOVE_QUEUE);
    put32(&mut dw, f::DOORBELL_OFFSET, doorbell_offset);
    put64(&mut dw, f::GANG_CONTEXT_ADDR, gang_context_addr);
    put32(&mut dw, f::QUEUE_TYPE, user_queue_type(hw_ip));
    if s.mes.sched_version & VERSION_MASK >= REMOVE_AFTER_RESET_VERSION {
        set_bit(&mut dw, f::REMOVE_QUEUE_AFTER_RESET, 1);
    }

    submit_and_poll_timeout(hw, s, &mut dw, f::API_STATUS, HEALTH_CHECK_TIMEOUT_US)
}

/// convert_to_mes_queue_type.
fn queue_type(ring: &Ring) -> u32 {
    match ring.funcs.ring_type {
        RingType::Compute => QUEUE_TYPE_COMPUTE,
        RingType::Sdma => QUEUE_TYPE_SDMA,
        _ => QUEUE_TYPE_GFX,
    }
}

/// mes_v11_0_map_legacy_queue: MES maps a kernel queue from its MQD.
pub fn map_legacy_queue<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, ring_id: u32) -> Result<()> {
    use api::add_queue as f;
    let ring = s.ring_mut(ring_id).ok_or(Error::InvalidArgument)?;
    let mut dw = frame(OP_ADD_QUEUE);

    put32(&mut dw, f::PIPE_ID, ring.place.pipe);
    put32(&mut dw, f::QUEUE_ID, ring.place.queue);
    put32(&mut dw, f::DOORBELL_OFFSET, ring.place.doorbell_index.unwrap_or(0));
    put64(&mut dw, f::MQD_ADDR, ring.mqd_gpu_addr);
    put64(&mut dw, f::WPTR_ADDR, ring.wptr_gpu_addr);
    put32(&mut dw, f::QUEUE_TYPE, queue_type(ring));
    set_bit(&mut dw, f::MAP_LEGACY_KQ, 1);

    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// Unmap actions (enum amdgpu_unmap_queues_action) legacy unmapping uses.
pub const PREEMPT_QUEUES: u32 = 0;
pub const PREEMPT_QUEUES_NO_UNMAP: u32 = 3;
pub const RESET_QUEUES: u32 = 1;
const REMOVE_AFTER_RESET_VERSION: u32 = 0x60;

/// mes_v11_0_unmap_legacy_queue.
pub fn unmap_legacy_queue<H: Hardware + GpuMemory>(
    hw: &mut H,
    s: &mut SubmitState,
    ring_id: u32,
    action: u32,
    trail_fence: (u64, u64),
) -> Result<()> {
    use api::remove_queue as f;
    let sched_version = s.mes.sched_version;
    let ring = s.ring_mut(ring_id).ok_or(Error::InvalidArgument)?;
    let mut dw = frame(OP_REMOVE_QUEUE);

    put32(&mut dw, f::DOORBELL_OFFSET, ring.place.doorbell_index.unwrap_or(0));
    put32(&mut dw, f::PIPE_ID, ring.place.pipe);
    put32(&mut dw, f::QUEUE_ID, ring.place.queue);

    if action == PREEMPT_QUEUES_NO_UNMAP {
        set_bit(&mut dw, f::PREEMPT_LEGACY_GFX_QUEUE, 1);
        put64(&mut dw, f::TF_ADDR, trail_fence.0);
        put32(&mut dw, f::TF_DATA, trail_fence.1 as u32);
    } else {
        set_bit(&mut dw, f::UNMAP_LEGACY_QUEUE, 1);
        put32(&mut dw, f::QUEUE_TYPE, queue_type(ring));
    }

    if action == RESET_QUEUES && sched_version & VERSION_MASK >= REMOVE_AFTER_RESET_VERSION {
        set_bit(&mut dw, f::REMOVE_QUEUE_AFTER_RESET, 1);
    }

    submit_and_poll(hw, s, &mut dw, f::API_STATUS)
}

/// The MES block: init and fini only; the KIQ path runs from GFX cp_resume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mes11 {
    pub resuming: bool,
}

impl<C: MesContext> IpBlock<C> for Mes11 {
    fn block_type(&self) -> BlockType {
        BlockType::Mes
    }

    fn name(&self) -> &'static str {
        "mes_v11_0"
    }

    fn sw_init(&mut self, hw: &mut C) -> Result<()> {
        let firmware = hw.mes_firmware()?;
        hw.with_submit(|hw, s| {
            if s.mes.initialized {
                return Ok(());
            }
            sw_init(hw, s, firmware)
        })
    }

    fn sw_fini(&mut self, hw: &mut C) -> Result<()> {
        hw.with_submit(|_, s| sw_fini(s));
        Ok(())
    }

    fn hw_init(&mut self, hw: &mut C) -> Result<()> {
        let resuming = self.resuming;
        hw.with_submit(|hw, s| hw_init(hw, s, resuming))
    }

    /// mes_v11_0_hw_fini only stops the debug extension, which Slate does not start.
    fn hw_fini(&mut self, _hw: &mut C) -> Result<()> {
        Ok(())
    }

    fn suspend(&mut self, _hw: &mut C) -> Result<()> {
        self.resuming = true;
        Ok(())
    }

    fn resume(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_init(self, hw)
    }
}

/// Reads the rptr the MES pipe reports, for health checks.
pub fn ring_rptr<M: GpuMemory + ?Sized>(mem: &mut M, ring: &Ring) -> Result<u32> {
    read_vram32(mem, ring.rptr_vram)
}
