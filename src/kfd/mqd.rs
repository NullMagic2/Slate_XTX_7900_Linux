//! Module: slate_xtx::kfd::mqd
//! Purpose: the MQDs of KFD compute (PM4 and AQL) and SDMA queues for GC 11, the CU
//! mask mapping and the wave state read back from a compute MQD.
//! Created: 2026-12-09
//! Ported from: kfd_mqd_manager_v11.c (init_mqd, update_mqd, update_cu_mask,
//! get_wave_state, init_mqd_sdma, update_mqd_sdma) and kfd_mqd_manager.c
//! (mqd_symmetrically_map_cu_mask, pipe_priority_map), Linux 7.4-rc6.
//! Architecture: src/userq/manager.rs calls write_compute or write_sdma when it maps a
//! KFD queue; the MQD lives in a kernel VRAM page written through GpuMemory.

use crate::error::{Error, Result};
use crate::ip::mqd_v11;
use crate::regs::gc_11_0_0 as gc;
use crate::submit::{read_vram32, write_vram32, GpuMemory};

/// What the MQD writers need of a queue (struct queue_properties).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MqdQueue {
    pub aql: bool,
    pub queue_address: u64,
    pub queue_size: u64,
    pub read_ptr: u64,
    pub write_ptr: u64,
    /// The doorbell's dword index on the BAR (q->doorbell_off).
    pub doorbell_index: u32,
    pub eop_address: u64,
    pub eop_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub priority: u32,
    /// COMPUTE_STATIC_THREAD_MGMT_SE0..7 from the CU mask, all ones when none is set.
    pub se_mask: [u32; MAX_SE],
    pub sdma_engine_id: u32,
    pub sdma_queue_id: u32,
    /// compute_perfcount_enable: a process of the device holds the profiler lock.
    pub perfcount: bool,
}

/// KFD_MAX_NUM_SE and KFD_MAX_NUM_SH_PER_SE.
pub const MAX_SE: usize = 8;
pub const MAX_SH_PER_SE: usize = 2;
/// The SE masks of a queue with every CU enabled.
pub const ALL_CUS: [u32; MAX_SE] = [u32::MAX; MAX_SE];

/// The MQD header and the PM4 PERSISTENT_STATE preload size init_mqd writes.
const MQD_HEADER: u32 = 0xC031_0800;
const PRELOAD_SIZE: u32 = 0x55;
/// The PQ RPTR block size: 2^5 dwords between read pointer reports.
const RPTR_BLOCK_SIZE_LOG2: u32 = 5;
/// cp_hqd_hq_status0 bit 14 makes CP set up DISPATCH_PTR (the debugger needs it) and
/// bit 29 acknowledges PCIe atomics (GFX 11 RS64 MEC 509 and later). Neither bit has a
/// name in gc_11_0_0_sh_mask.h, so upstream writes them as literals too.
const HQ_STATUS0_DISPATCH_PTR: u32 = 1 << 14;
const HQ_STATUS0_ATOMICS_ACK: u32 = 1 << 29;
/// MEC firmware that acknowledges PCIe atomics (no_atomic_fw_version for RS64 GFX 11).
pub const MEC_ATOMICS_ACK_VERSION: u32 = 509;
/// The largest EOP_CONTROL size field (0xFF EOP entries, see update_mqd).
const EOP_SIZE_FIELD_MAX: u32 = 0xA;
/// The AQL slot-based write pointer mode (2) of CP_HQD_PQ_CONTROL.
const SLOT_BASED_WPTR_AQL: u32 = 2;
/// KFD_PIPE_PRIORITY_CS_LOW, _MEDIUM and _HIGH by KFD queue priority 0..15.
const PIPE_PRIORITY_MAP: [u32; 16] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2];
/// amdgpu_sdma_phase_quantum's default, the RPTR writeback timer and the dummy register
/// value update_mqd_sdma programs.
const SDMA_PHASE_QUANTUM: u32 = 32;
const SDMA_RPTR_WRITEBACK_TIMER: u32 = 6;
const SDMA_RLC_DUMMY_DEFAULT: u32 = 0xf;

fn write_fields<M: GpuMemory + ?Sized>(mem: &mut M, mqd_vram: u64, fields: &[(usize, u32)]) -> Result<()> {
    for (index, value) in fields {
        write_vram32(mem, mqd_vram + *index as u64 * 4, *value)?;
    }

    Ok(())
}

/// init_mqd and update_mqd of kfd_mqd_manager_v11 for a compute queue under MES (VMID
/// is MES's to set, so it stays zero). CWSR is always on for GFX 11 dGPUs.
pub fn write_compute<M: GpuMemory + ?Sized>(
    mem: &mut M,
    mqd_vram: u64,
    mqd_gpu_addr: u64,
    queue: &MqdQueue,
    mec_fw_version: u32,
) -> Result<()> {
    use gc::cp_hqd_pq_control as pq;
    use gc::cp_hqd_pq_doorbell_control as db;
    use mqd_v11::compute as m;

    if queue.queue_size != 0 && !queue.queue_size.is_power_of_two() {
        return Err(Error::InvalidArgument);
    }

    mem.fill_vram64(mqd_vram, 0, (m::SIZE_DW * 4 / 8) as u64)?;

    let mut persistent = gc::cp_hqd_persistent_state::PRELOAD_REQ.set(0, 1);
    persistent = gc::cp_hqd_persistent_state::PRELOAD_SIZE.set(persistent, PRELOAD_SIZE);
    persistent = gc::cp_hqd_persistent_state::QSWITCH_MODE.set(persistent, 1);

    let mut quantum = gc::cp_hqd_quantum::QUANTUM_EN.set(0, 1);
    quantum = gc::cp_hqd_quantum::QUANTUM_SCALE.set(quantum, 1);
    quantum = gc::cp_hqd_quantum::QUANTUM_DURATION.set(quantum, 1);

    let mut hq_status0 = HQ_STATUS0_DISPATCH_PTR;
    if mec_fw_version >= MEC_ATOMICS_ACK_VERSION {
        hq_status0 |= HQ_STATUS0_ATOMICS_ACK;
    }

    // update_mqd: ffs(queue_size / 4) - 1 - 1 is the log2 of the dword size minus one.
    let size_field = match queue.queue_size {
        0 => 0,
        size => (size / 4).trailing_zeros() - 1,
    };
    let mut pq_control = pq::RPTR_BLOCK_SIZE.set(0, RPTR_BLOCK_SIZE_LOG2);
    pq_control = pq::UNORD_DISPATCH.set(pq_control, 1);
    pq_control = pq::QUEUE_SIZE.set(pq_control, size_field);

    let mut doorbell = db::DOORBELL_OFFSET.set(0, queue.doorbell_index);
    let mut aql_control = 0;
    if queue.aql {
        pq_control = pq::NO_UPDATE_RPTR.set(pq_control, 1);
        pq_control = pq::SLOT_BASED_WPTR.set(pq_control, SLOT_BASED_WPTR_AQL);
        pq_control = pq::QUEUE_FULL_EN.set(pq_control, 1);
        doorbell = db::DOORBELL_BIF_DROP.set(doorbell, 1);
        aql_control = gc::cp_hqd_aql_control::CONTROL0.set(0, 1);
    }

    // ffs(eop_size / 4 / 4), capped: the per-SE EOP done count is 8 bits wide.
    let eop_dwords_quarter = (queue.eop_size / 4 / 4) as u32;
    let eop_control = match eop_dwords_quarter {
        0 => 0,
        value => (value.trailing_zeros() + 1).min(EOP_SIZE_FIELD_MAX),
    };
    let queue_base = queue.queue_address >> 8;
    let eop_base = queue.eop_address >> 8;
    let ib_control = gc::cp_hqd_ib_control::MIN_IB_AVAIL_SIZE.set(0, 3);
    let pipe_priority = PIPE_PRIORITY_MAP[(queue.priority as usize).min(PIPE_PRIORITY_MAP.len() - 1)];

    let fields = [
        (m::HEADER, MQD_HEADER),
        (m::COMPUTE_PIPELINESTAT_ENABLE, 1),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE0, queue.se_mask[0]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE1, queue.se_mask[1]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE2, queue.se_mask[2]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE3, queue.se_mask[3]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE4, queue.se_mask[4]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE5, queue.se_mask[5]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE6, queue.se_mask[6]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE7, queue.se_mask[7]),
        (m::CP_HQD_PERSISTENT_STATE, persistent),
        (m::CP_MQD_CONTROL, gc::cp_mqd_control::PRIV_STATE.set(0, 1)),
        (m::CP_MQD_BASE_ADDR_LO, mqd_gpu_addr as u32),
        (m::CP_MQD_BASE_ADDR_HI, (mqd_gpu_addr >> 32) as u32),
        (m::CP_HQD_QUANTUM, quantum),
        (m::CP_HQD_HQ_STATUS0, hq_status0),
        (m::CP_HQD_AQL_CONTROL, aql_control),
        (m::CP_HQD_CTX_SAVE_BASE_ADDR_LO, queue.ctx_save_restore_address as u32),
        (m::CP_HQD_CTX_SAVE_BASE_ADDR_HI, (queue.ctx_save_restore_address >> 32) as u32),
        (m::CP_HQD_CTX_SAVE_SIZE, queue.ctx_save_restore_size),
        (m::CP_HQD_CNTL_STACK_SIZE, queue.ctl_stack_size),
        (m::CP_HQD_CNTL_STACK_OFFSET, queue.ctl_stack_size),
        (m::CP_HQD_WG_STATE_OFFSET, queue.ctl_stack_size),
        (m::CP_HQD_CTX_SAVE_CONTROL, 0),
        (m::CP_HQD_PQ_CONTROL, pq_control),
        (m::CP_HQD_PQ_BASE_LO, queue_base as u32),
        (m::CP_HQD_PQ_BASE_HI, (queue_base >> 32) as u32),
        (m::CP_HQD_PQ_RPTR_REPORT_ADDR_LO, queue.read_ptr as u32),
        (m::CP_HQD_PQ_RPTR_REPORT_ADDR_HI, (queue.read_ptr >> 32) as u32),
        (m::CP_HQD_PQ_WPTR_POLL_ADDR_LO, queue.write_ptr as u32),
        (m::CP_HQD_PQ_WPTR_POLL_ADDR_HI, (queue.write_ptr >> 32) as u32),
        (m::CP_HQD_PQ_DOORBELL_CONTROL, doorbell),
        (m::CP_HQD_IB_CONTROL, ib_control),
        (m::CP_HQD_EOP_CONTROL, eop_control),
        (m::CP_HQD_EOP_BASE_ADDR_LO, eop_base as u32),
        (m::CP_HQD_EOP_BASE_ADDR_HI, (eop_base >> 32) as u32),
        (m::CP_HQD_IQ_TIMER, 0),
        (m::CP_HQD_VMID, 0),
        (m::CP_HQD_PIPE_PRIORITY, pipe_priority),
        (m::COMPUTE_PERFCOUNT_ENABLE, queue.perfcount as u32),
    ];

    write_fields(mem, mqd_vram, &fields)
}

/// update_cu_mask on a written compute MQD (SET_CU_MASK on a live queue).
pub fn write_cu_mask<M: GpuMemory + ?Sized>(mem: &mut M, mqd_vram: u64, se_mask: &[u32; MAX_SE]) -> Result<()> {
    use mqd_v11::compute as m;

    let fields = [
        (m::COMPUTE_STATIC_THREAD_MGMT_SE0, se_mask[0]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE1, se_mask[1]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE2, se_mask[2]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE3, se_mask[3]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE4, se_mask[4]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE5, se_mask[5]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE6, se_mask[6]),
        (m::COMPUTE_STATIC_THREAD_MGMT_SE7, se_mask[7]),
    ];

    write_fields(mem, mqd_vram, &fields)
}

/// init_mqd_sdma and update_mqd_sdma: under MES the whole page is cleared first.
pub fn write_sdma<M: GpuMemory + ?Sized>(mem: &mut M, mqd_vram: u64, page_bytes: u64, queue: &MqdQueue) -> Result<()> {
    use gc::sdma0_queue0_rb_cntl as rb;
    use mqd_v11::sdma as m;

    if !queue.queue_size.is_power_of_two() {
        return Err(Error::InvalidArgument);
    }

    mem.fill_vram64(mqd_vram, 0, page_bytes / 8)?;

    // ffs(queue_size / 4) - 1: the log2 of the ring size in dwords.
    let mut rb_cntl = rb::RB_SIZE.set(0, (queue.queue_size / 4).trailing_zeros());
    rb_cntl = rb::RPTR_WRITEBACK_ENABLE.set(rb_cntl, 1);
    rb_cntl = rb::RPTR_WRITEBACK_TIMER.set(rb_cntl, SDMA_RPTR_WRITEBACK_TIMER);
    rb_cntl = rb::F32_WPTR_POLL_ENABLE.set(rb_cntl, 1);
    let base = queue.queue_address >> 8;
    let doorbell = gc::sdma0_queue0_doorbell_offset::OFFSET.set(0, queue.doorbell_index);
    let schedule = gc::sdma0_queue0_schedule_cntl::CONTEXT_QUANTUM.set(0, SDMA_PHASE_QUANTUM);

    let fields = [
        (m::SDMAX_RLCX_RB_CNTL, rb_cntl),
        (m::SDMAX_RLCX_RB_BASE, base as u32),
        (m::SDMAX_RLCX_RB_BASE_HI, (base >> 32) as u32),
        (m::SDMAX_RLCX_RB_RPTR_ADDR_LO, queue.read_ptr as u32),
        (m::SDMAX_RLCX_RB_RPTR_ADDR_HI, (queue.read_ptr >> 32) as u32),
        (m::SDMAX_RLCX_RB_WPTR_POLL_ADDR_LO, queue.write_ptr as u32),
        (m::SDMAX_RLCX_RB_WPTR_POLL_ADDR_HI, (queue.write_ptr >> 32) as u32),
        (m::SDMAX_RLCX_DOORBELL_OFFSET, doorbell),
        (m::SDMAX_RLCX_SCHED_CNTL, schedule),
        (m::SDMA_ENGINE_ID, queue.sdma_engine_id),
        (m::SDMA_QUEUE_ID, queue.sdma_queue_id),
        (m::SDMAX_RLCX_DUMMY_REG, SDMA_RLC_DUMMY_DEFAULT),
    ];

    write_fields(mem, mqd_vram, &fields)
}

/// The CU layout mqd_symmetrically_map_cu_mask needs: SE and SH counts and the active
/// CU bitmap as gfx_v11_0_get_cu_info lays it out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CuLayout {
    pub shader_engines: u32,
    pub sh_per_se: u32,
    pub active_cus: u32,
    pub cu_bitmap: [[u32; 4]; 4],
}

/// mqd_symmetrically_map_cu_mask for one XCC in WGP mode: the user's CU mask is spread
/// over SEs first, then SHs, then CUs, two CUs (one WGP) per bit pair.
pub fn map_cu_mask(layout: &CuLayout, cu_mask: &[u32], cu_mask_count: u32) -> [u32; MAX_SE] {
    // GFX 11 stores the second SH of SEs 4..7 two columns over (cu_bitmap_sh_mul = 2).
    const SH_MUL: u32 = 2;
    // WGP mode: a pair of CUs is enabled together.
    const EN_MASK: u32 = 0x3;
    const CU_INC: u32 = 2;
    const CUS_PER_HALF: u32 = 16;

    let mut se_mask = [0u32; MAX_SE];
    let count = cu_mask_count.min(layout.active_cus);
    let ses = (layout.shader_engines as usize).min(MAX_SE);
    let shs = (layout.sh_per_se as usize).min(MAX_SH_PER_SE);
    let mut cu_per_sh = [[0u32; MAX_SH_PER_SE]; MAX_SE];

    for (se, row) in cu_per_sh.iter_mut().enumerate().take(ses) {
        for (sh, slot) in row.iter_mut().enumerate().take(shs) {
            let column = sh + (se / 4) * SH_MUL as usize;
            *slot = layout.cu_bitmap[se % 4].get(column).copied().unwrap_or(0).count_ones();
        }
    }

    let mut bit = 0u32;
    let mut cu = 0;
    while cu < CUS_PER_HALF {
        for sh in 0..shs {
            for (se, counts) in cu_per_sh.iter().enumerate().take(ses) {
                if counts[sh] <= cu {
                    continue;
                }
                let word = cu_mask.get((bit / 32) as usize).copied().unwrap_or(0);
                if word & (EN_MASK << (bit % 32)) != 0 {
                    se_mask[se] |= EN_MASK << (cu + sh as u32 * CUS_PER_HALF);
                }
                bit += CU_INC;
                if bit >= count {
                    return se_mask;
                }
            }
        }
        cu += CU_INC;
    }

    se_mask
}

/// What get_wave_state reads from a compute MQD after a preemption saved its waves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaveState {
    pub ctl_stack_used_size: u32,
    pub save_area_used_size: u32,
    pub control_stack_offset: u32,
    pub wave_state_offset: u32,
}

/// get_wave_state: the control stack grows down, the work-group data up, both from
/// cp_hqd_cntl_stack_size.
pub fn read_wave_state<M: GpuMemory + ?Sized>(mem: &mut M, mqd_vram: u64) -> Result<WaveState> {
    use mqd_v11::compute as m;

    let field = |mem: &mut M, index: usize| read_vram32(mem, mqd_vram + index as u64 * 4);
    let stack_size = field(mem, m::CP_HQD_CNTL_STACK_SIZE)?;
    let stack_offset = field(mem, m::CP_HQD_CNTL_STACK_OFFSET)?;
    let wg_offset = field(mem, m::CP_HQD_WG_STATE_OFFSET)?;

    Ok(WaveState {
        ctl_stack_used_size: stack_size.wrapping_sub(stack_offset),
        save_area_used_size: wg_offset.wrapping_sub(stack_size),
        control_stack_offset: stack_offset,
        wave_state_offset: wg_offset,
    })
}

/// sizeof(struct v11_compute_mqd) and sizeof(struct v11_sdma_mqd): the MQD images a
/// CRIU checkpoint records.
pub const COMPUTE_MQD_BYTES: u32 = (mqd_v11::compute::SIZE_DW * 4) as u32;
pub const SDMA_MQD_BYTES: u32 = (mqd_v11::sdma::SIZE_DW * 4) as u32;

/// checkpoint_mqd and checkpoint_mqd_sdma: the MQD as MES left it when the queue came
/// off (its saved HQD state and wave pointers).
pub fn read_image<M: GpuMemory + ?Sized>(mem: &mut M, mqd_vram: u64, out: &mut [u8]) -> Result<()> {
    mem.read_vram(mqd_vram, out)
}

/// restore_mqd of kfd_mqd_manager_v11: the image comes back, the control stack is kept
/// inside the node's size, and the doorbell and MQD base are the new queue's (the
/// doorbell offset field alone changes, so an AQL queue keeps DOORBELL_BIF_DROP).
pub fn restore_compute<M: GpuMemory + ?Sized>(
    mem: &mut M,
    mqd_vram: u64,
    mqd_gpu_addr: u64,
    image: &[u8],
    doorbell_index: u32,
    ctl_stack_size: u32,
) -> Result<()> {
    use gc::cp_hqd_pq_doorbell_control as db;
    use mqd_v11::compute as m;

    if image.len() != COMPUTE_MQD_BYTES as usize {
        return Err(Error::InvalidArgument);
    }
    mem.write_vram(mqd_vram, image)?;

    let field = |mem: &mut M, index: usize| read_vram32(mem, mqd_vram + index as u64 * 4);
    let offset = field(mem, m::CP_HQD_CNTL_STACK_OFFSET)?;
    let wg_offset = field(mem, m::CP_HQD_WG_STATE_OFFSET)?;
    let doorbell = field(mem, m::CP_HQD_PQ_DOORBELL_CONTROL)?;
    let (size, offset, wg_offset) = crate::kfd::criu::restore_ctl_stack(offset, wg_offset, ctl_stack_size);

    let fields = [
        (m::CP_HQD_CNTL_STACK_SIZE, size),
        (m::CP_HQD_CNTL_STACK_OFFSET, offset),
        (m::CP_HQD_WG_STATE_OFFSET, wg_offset),
        (m::CP_HQD_PQ_DOORBELL_CONTROL, db::DOORBELL_OFFSET.set(doorbell, doorbell_index)),
        (m::CP_MQD_BASE_ADDR_LO, mqd_gpu_addr as u32),
        (m::CP_MQD_BASE_ADDR_HI, (mqd_gpu_addr >> 32) as u32),
    ];
    write_fields(mem, mqd_vram, &fields)
}

/// restore_mqd_sdma: the image comes back with the new queue's doorbell offset.
pub fn restore_sdma<M: GpuMemory + ?Sized>(
    mem: &mut M,
    mqd_vram: u64,
    image: &[u8],
    doorbell_index: u32,
) -> Result<()> {
    use mqd_v11::sdma as m;

    if image.len() != SDMA_MQD_BYTES as usize {
        return Err(Error::InvalidArgument);
    }
    mem.write_vram(mqd_vram, image)?;
    let doorbell = gc::sdma0_queue0_doorbell_offset::OFFSET.set(0, doorbell_index);
    write_fields(mem, mqd_vram, &[(m::SDMAX_RLCX_DOORBELL_OFFSET, doorbell)])
}
