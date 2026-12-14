//! Module: slate_xtx::ip::gfx11_rings
//! Purpose: the GFX 11 gfx, compute and KIQ ring callbacks: pointers, IBs, fences,
//! pipeline sync, VM flushes, register writes and waits, HDP flushes and KIQ packets.
//! Created: 2026-12-09
//! Ported from: gfx_v11_0.c ring_funcs_gfx, ring_funcs_compute, ring_funcs_kiq, the
//! kiq_pm4_funcs and gmc_v11_0_emit_flush_gpu_tlb, Linux 7.4-rc6.
//! Architecture: plain functions over submit::Ring, so the ring core stays engine
//! neutral; registers come pre-resolved in Ring::regs.

use super::pm4::*;
use crate::error::Result;
use crate::submit::ring::{
    pad_ib_with, IbRef, Ring, RingFuncs, RingType, FENCE_FLAG_64BIT, FENCE_FLAG_INT, FENCE_FLAG_TC_WB_ONLY,
};
use crate::submit::{read_vram32, read_vram64, write_vram64, RingHardware};

/// SOC15_FLUSH_GPU_TLB_NUM_WREG and _NUM_REG_WAIT: dwords a VM flush may take.
const FLUSH_TLB_WREG: u32 = 6;
const FLUSH_TLB_REG_WAIT: u32 = 3;

/// Every GFX 11 ring pads to 256 dwords and uses the one-dword maximal NOP.
const ALIGN_MASK: u32 = 0xff;

/// IB flags (AMDGPU_IB_FLAG_*) the emitters look at.
pub const IB_FLAG_RESET_GDS_MAX_WAVE_ID: u32 = 1 << 4;

/// AMDGPU_HAVE_CTX_SWITCH for emit_cntxcntl.
pub const HAVE_CTX_SWITCH: u32 = 1 << 2;

/// Poll interval of register and memory waits, in CP clocks (0x20) and for the
/// pipeline sync (4).
const WAIT_POLL_INTERVAL: u32 = 0x20;
const PIPELINE_SYNC_POLL_INTERVAL: u32 = 4;

/// RELEASE_MEM: cache policy 3 (bypass), event index 5 (end of pipe), and the data
/// and interrupt selectors for 32 or 64-bit writes with or without an interrupt.
const RELEASE_MEM_CACHE_POLICY_BYPASS: u32 = 3;
const RELEASE_MEM_EVENT_INDEX_EOP: u32 = 5;
const DATA_SEL_32: u32 = 1;
const DATA_SEL_64: u32 = 2;
const INT_SEL_AFTER_WRITE: u32 = 2;

/// CONTEXT_CONTROL dword 2: load enable, global config and uconfig, CS sh registers,
/// per-context state and gfx sh registers.
const CNTXCNTL_LOAD_ENABLE: u32 = 0x8000_0000;
const CNTXCNTL_LOAD_GLOBAL: u32 = 0x8001;
const CNTXCNTL_LOAD_CS_SH: u32 = 0x0100_0000;
const CNTXCNTL_LOAD_PER_CONTEXT: u32 = 0x10002;

/// KIQ fences raise source 178 through CPC_INT_STATUS bit 29.
const CPC_INT_STATUS_GENERIC0: u32 = 0x2000_0000;

/// ACQUIRE_MEM ranges cover everything; the poll interval is 10.
const COHER_SIZE_ALL: u32 = 0xffff_ffff;
const COHER_SIZE_HI_ALL: u32 = 0x00ff_ffff;
const ACQUIRE_POLL_INTERVAL: u32 = 0x0000_000A;

const MEM_SYNC_GCR: u32 = ACQUIRE_MEM_GCR_GL2_INV
    | ACQUIRE_MEM_GCR_GL2_WB
    | ACQUIRE_MEM_GCR_GLM_INV
    | ACQUIRE_MEM_GCR_GLM_WB
    | ACQUIRE_MEM_GCR_GL1_INV
    | ACQUIRE_MEM_GCR_GLV_INV
    | ACQUIRE_MEM_GCR_GLK_INV
    | ACQUIRE_MEM_GCR_GLI_INV;

const RUN_CLEANER_SHADER: u32 = 0xD2;

pub static GFX_FUNCS: RingFuncs = RingFuncs {
    ring_type: RingType::Gfx,
    align_mask: ALIGN_MASK,
    nop: RING_NOP,
    support_64bit_ptrs: true,
    emit_frame_size: 5
        + 5
        + 22
        + 7
        + FLUSH_TLB_WREG * 5
        + FLUSH_TLB_REG_WAIT * 7
        + 4
        + 8
        + 8
        + 20
        + 5
        + 7
        + 4
        + 31
        + 3
        + 5
        + 22
        + 8
        + 8
        + 8
        + 2
        + 4,
    emit_ib_size: 4,
    get_rptr,
    get_wptr,
    set_wptr,
    emit_ib: emit_ib_gfx,
    emit_fence,
    insert_nop,
    emit_hdp_flush: Some(emit_hdp_flush),
    emit_vm_flush: Some(emit_vm_flush),
    emit_pipeline_sync: Some(emit_pipeline_sync),
    emit_wreg: Some(emit_wreg),
    emit_reg_wait: Some(emit_reg_wait),
    emit_mem_sync: Some(emit_mem_sync),
    insert_start: None,
    insert_end: None,
    pad_ib,
    secure_submission_supported: true,
};

pub static COMPUTE_FUNCS: RingFuncs = RingFuncs {
    ring_type: RingType::Compute,
    align_mask: ALIGN_MASK,
    nop: RING_NOP,
    support_64bit_ptrs: true,
    emit_frame_size: 5 + 20 + 7 + 5 + 7 + FLUSH_TLB_WREG * 5 + FLUSH_TLB_REG_WAIT * 7 + 2 + 8 + 8 + 8 + 8 + 8 + 2,
    emit_ib_size: 7,
    get_rptr,
    get_wptr,
    set_wptr,
    emit_ib: emit_ib_compute,
    emit_fence,
    insert_nop,
    emit_hdp_flush: Some(emit_hdp_flush),
    emit_vm_flush: Some(emit_vm_flush),
    emit_pipeline_sync: Some(emit_pipeline_sync),
    emit_wreg: Some(emit_wreg),
    emit_reg_wait: Some(emit_reg_wait),
    emit_mem_sync: Some(emit_mem_sync),
    insert_start: None,
    insert_end: None,
    pad_ib,
    secure_submission_supported: false,
};

pub static KIQ_FUNCS: RingFuncs = RingFuncs {
    ring_type: RingType::Kiq,
    align_mask: ALIGN_MASK,
    nop: RING_NOP,
    support_64bit_ptrs: true,
    emit_frame_size: 20 + 7 + 5 + 7 + FLUSH_TLB_WREG * 5 + FLUSH_TLB_REG_WAIT * 7 + 8 + 8 + 8,
    emit_ib_size: 7,
    get_rptr,
    get_wptr,
    set_wptr,
    emit_ib: emit_ib_compute,
    emit_fence: emit_fence_kiq,
    insert_nop: plain_nop,
    emit_hdp_flush: Some(emit_hdp_flush),
    emit_vm_flush: None,
    emit_pipeline_sync: None,
    emit_wreg: Some(emit_wreg),
    emit_reg_wait: Some(emit_reg_wait),
    emit_mem_sync: None,
    insert_start: None,
    insert_end: None,
    pad_ib,
    secure_submission_supported: false,
};

/// GFX 11 read pointers are 32 bits, written back by the CP.
pub fn get_rptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<u64> {
    Ok(read_vram32(hw, ring.rptr_vram)? as u64)
}

/// With doorbells the write pointer lives in its writeback slot.
pub fn get_wptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<u64> {
    read_vram64(hw, ring.wptr_vram)
}

/// Updates the polled write pointer, then rings the 64-bit doorbell.
pub fn set_wptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<()> {
    write_vram64(hw, ring.wptr_vram, ring.wptr)?;
    // An aligned coherent writeback slot needs only the doorbell write barrier.
    // Keep the existing HDP posting for VRAM and queues without a doorbell.
    if !ring.coherent_queue() {
        super::soc21::flush_hdp(hw)?;
    }

    match ring.place.doorbell_index {
        Some(index) => hw.write_doorbell64(index, ring.wptr),
        None => Ok(()),
    }
}

/// gfx_v11_ring_insert_nop: one NOP header covering the run, then filler.
pub fn insert_nop(ring: &mut Ring, count: u32) {
    if count == 0 {
        return;
    }

    if count == 1 {
        ring.write(ring.funcs.nop);
        return;
    }

    ring.write(packet3(NOP, (count - 2).min(MAX_NOP_PAYLOAD)));
    ring.fill_nop(count - 1);
}

/// amdgpu_ring_insert_nop, which the KIQ keeps.
pub fn plain_nop(ring: &mut Ring, count: u32) {
    ring.fill_nop(count);
}

/// amdgpu_ring_generic_pad_ib.
pub fn pad_ib(ib: &mut [u32], length: usize) -> usize {
    pad_ib_with(ib, length, RING_NOP)
}

/// gfx_v11_0_ring_emit_ib_gfx (mid-command-buffer preemption is off on bare metal).
pub fn emit_ib_gfx(ring: &mut Ring, ib: &IbRef, vmid: u32) {
    ring.write(packet3(INDIRECT_BUFFER, 2));
    ring.write(ib.gpu_address as u32);
    ring.write((ib.gpu_address >> 32) as u32);
    ring.write(ib.length_dw | (vmid << IB_VMID_SHIFT));
}

/// gfx_v11_0_ring_emit_ib_compute: optionally resets the GDS wave counters first.
pub fn emit_ib_compute(ring: &mut Ring, ib: &IbRef, vmid: u32) {
    if ib.flags & IB_FLAG_RESET_GDS_MAX_WAVE_ID != 0 {
        ring.write(packet3(SET_CONFIG_REG, 1));
        ring.write(ring.regs.gds_max_wave_id_reg);
        ring.write(ring.regs.gds_max_wave_id);
    }

    ring.write(packet3(INDIRECT_BUFFER, 2));
    ring.write(ib.gpu_address as u32);
    ring.write((ib.gpu_address >> 32) as u32);
    ring.write(INDIRECT_BUFFER_VALID | ib.length_dw | (vmid << IB_VMID_SHIFT));
}

/// gfx_v11_0_ring_emit_fence: RELEASE_MEM flushes caches and writes the sequence.
pub fn emit_fence(ring: &mut Ring, address: u64, seq: u64, flags: u32) {
    let write64 = flags & FENCE_FLAG_64BIT != 0;
    let interrupt = flags & FENCE_FLAG_INT != 0;
    let gl2_inv = if flags & FENCE_FLAG_TC_WB_ONLY == 0 { RELEASE_MEM_GCR_GL2_INV } else { 0 };

    ring.write(packet3(RELEASE_MEM, 6));
    ring.write(
        RELEASE_MEM_GCR_SEQ
            | RELEASE_MEM_GCR_GL2_WB
            | gl2_inv
            | RELEASE_MEM_GCR_GLM_INV
            | RELEASE_MEM_GCR_GLM_WB
            | release_mem_cache_policy(RELEASE_MEM_CACHE_POLICY_BYPASS)
            | release_mem_event_type(CACHE_FLUSH_AND_INV_TS_EVENT)
            | release_mem_event_index(RELEASE_MEM_EVENT_INDEX_EOP),
    );
    ring.write(
        release_mem_data_sel(if write64 { DATA_SEL_64 } else { DATA_SEL_32 })
            | release_mem_int_sel(if interrupt { INT_SEL_AFTER_WRITE } else { 0 }),
    );
    ring.write(address as u32);
    ring.write((address >> 32) as u32);
    ring.write(seq as u32);
    ring.write((seq >> 32) as u32);
    ring.write(0);
}

/// gfx_v11_0_ring_emit_fence_kiq: a WRITE_DATA, plus a CPC interrupt when asked.
pub fn emit_fence_kiq(ring: &mut Ring, address: u64, seq: u64, flags: u32) {
    ring.write(packet3(WRITE_DATA, 3));
    ring.write(write_data_engine_sel(0) | write_data_dst_sel(DST_SEL_MEMORY) | WR_CONFIRM);
    ring.write(address as u32);
    ring.write((address >> 32) as u32);
    ring.write(seq as u32);

    if flags & FENCE_FLAG_INT != 0 {
        ring.write(packet3(WRITE_DATA, 3));
        ring.write(write_data_engine_sel(0) | write_data_dst_sel(DST_SEL_REGISTER) | WR_CONFIRM);
        ring.write(ring.regs.cpc_int_status);
        ring.write(0);
        ring.write(CPC_INT_STATUS_GENERIC0);
    }
}

/// gfx_v11_0_wait_reg_mem.
#[allow(clippy::too_many_arguments)]
pub fn wait_reg_mem(
    ring: &mut Ring,
    engine: u32,
    mem_space: u32,
    operation: u32,
    addr0: u32,
    addr1: u32,
    reference: u32,
    mask: u32,
    interval: u32,
) {
    ring.write(packet3(WAIT_REG_MEM, 5));
    ring.write(
        wait_reg_mem_mem_space(mem_space)
            | wait_reg_mem_operation(operation)
            | wait_reg_mem_function(WAIT_FUNCTION_EQUAL)
            | wait_reg_mem_engine(engine),
    );
    ring.write(addr0);
    ring.write(addr1);
    ring.write(reference);
    ring.write(mask);
    ring.write(interval);
}

/// WAIT_REG_MEM on a memory dword in an IB (gfx_v11_0_wait_reg_mem's packet, memory
/// space, function equal), polled every interval; returns its length. Recovery's fault
/// injection hangs a CP queue with it.
pub fn wait_memory(ib: &mut [u32], pfp: bool, address: u64, reference: u32, interval: u32) -> usize {
    let words = [
        packet3(WAIT_REG_MEM, 5),
        wait_reg_mem_mem_space(1) | wait_reg_mem_function(WAIT_FUNCTION_EQUAL) | wait_reg_mem_engine(pfp as u32),
        address as u32 & 0xffff_fffc,
        (address >> 32) as u32,
        reference,
        0xffff_ffff,
        interval,
    ];
    ib[..words.len()].copy_from_slice(&words);
    words.len()
}

/// The PFP waits on gfx rings; compute and KIQ wait in the ME.
fn uses_pfp(ring: &Ring) -> u32 {
    (ring.funcs.ring_type == RingType::Gfx) as u32
}

/// gfx_v11_0_ring_emit_pipeline_sync: wait for this ring's last fence in memory.
pub fn emit_pipeline_sync(ring: &mut Ring) {
    let seq = ring.fence.sync_seq();
    let address = ring.fence.gpu_address();
    let engine = uses_pfp(ring);

    wait_reg_mem(
        ring,
        engine,
        1,
        0,
        address as u32,
        (address >> 32) as u32,
        seq,
        0xffff_ffff,
        PIPELINE_SYNC_POLL_INTERVAL,
    );
}

/// gfx_v11_0_ring_emit_wreg.
pub fn emit_wreg(ring: &mut Ring, reg: u32, value: u32) {
    let command = match ring.funcs.ring_type {
        RingType::Gfx => write_data_engine_sel(1) | WR_CONFIRM,
        RingType::Kiq => WRITE_DATA_NO_INCREMENT,
        _ => WR_CONFIRM,
    };

    ring.write(packet3(WRITE_DATA, 3));
    ring.write(command);
    ring.write(reg);
    ring.write(0);
    ring.write(value);
}

/// gfx_v11_0_ring_emit_reg_wait.
pub fn emit_reg_wait(ring: &mut Ring, reg: u32, value: u32, mask: u32) {
    wait_reg_mem(ring, 0, 0, 0, reg, 0, value, mask, WAIT_POLL_INTERVAL);
}

/// gfx_v11_0_ring_emit_reg_write_reg_wait: write reg0, then wait on reg1.
pub fn emit_reg_write_reg_wait(ring: &mut Ring, reg0: u32, reg1: u32, reference: u32, mask: u32) {
    let engine = uses_pfp(ring);
    wait_reg_mem(ring, engine, 0, 1, reg0, reg1, reference, mask, WAIT_POLL_INTERVAL);
}

/// gfx_v11_0_ring_emit_hdp_flush through the NBIO request and done registers.
pub fn emit_hdp_flush(ring: &mut Ring) {
    let regs = ring.regs;
    wait_reg_mem(
        ring,
        regs.hdp_engine,
        0,
        1,
        regs.hdp_flush_req,
        regs.hdp_flush_done,
        regs.hdp_ref_mask,
        regs.hdp_ref_mask,
        WAIT_POLL_INTERVAL,
    );
}

/// gmc_v11_0_emit_flush_gpu_tlb then the PFP sync gfx rings need.
pub fn emit_vm_flush(ring: &mut Ring, vmid: u32, pd_address: u64) {
    emit_flush_gpu_tlb(ring, vmid, pd_address, emit_wreg, emit_reg_wait, emit_reg_write_reg_wait);

    if ring.funcs.ring_type == RingType::Gfx {
        ring.write(packet3(PFP_SYNC_ME, 0));
        ring.write(0);
    }
}

/// gmc_v11_0_emit_flush_gpu_tlb, shared by every engine through its own write and
/// wait emitters: semaphore (MMHUB), page table base, invalidate and ack, release.
pub fn emit_flush_gpu_tlb(
    ring: &mut Ring,
    vmid: u32,
    pd_address: u64,
    wreg: fn(&mut Ring, u32, u32),
    reg_wait: fn(&mut Ring, u32, u32, u32),
    write_wait: fn(&mut Ring, u32, u32, u32, u32),
) {
    let regs = ring.regs;
    let request = super::vmhub::invalidate_request(vmid, 0);

    if regs.use_semaphore {
        reg_wait(ring, regs.inv_eng_sem, 1, 1);
    }

    wreg(ring, regs.ctx0_ptb_lo + regs.ctx_addr_distance * vmid, pd_address as u32);
    wreg(ring, regs.ctx0_ptb_hi + regs.ctx_addr_distance * vmid, (pd_address >> 32) as u32);
    write_wait(ring, regs.inv_eng_req, regs.inv_eng_ack, request, 1 << vmid);

    if regs.use_semaphore {
        wreg(ring, regs.inv_eng_sem, 0);
    }
}

/// gfx_v11_0_emit_mem_sync: ACQUIRE_MEM invalidating and writing back every cache.
/// On GFX rings, sync PFP to ME afterward so PFP cannot prefetch subsequent IB packets
/// or descriptors before ME completes the GL2/GL1/GLK/GLV/GLI invalidation.
pub fn emit_mem_sync(ring: &mut Ring) {
    ring.write(packet3(ACQUIRE_MEM, 6));
    ring.write(0);
    ring.write(COHER_SIZE_ALL);
    ring.write(COHER_SIZE_HI_ALL);
    ring.write(0);
    ring.write(0);
    ring.write(ACQUIRE_POLL_INTERVAL);
    ring.write(MEM_SYNC_GCR);
    if ring.funcs.ring_type == RingType::Gfx {
        ring.write(packet3(PFP_SYNC_ME, 0));
        ring.write(0);
    }
}

/// gfx_v11_0_ring_emit_cntxcntl.
pub fn emit_cntxcntl(ring: &mut Ring, flags: u32) {
    let mut dw2 = CNTXCNTL_LOAD_ENABLE;

    if flags & HAVE_CTX_SWITCH != 0 {
        dw2 |= CNTXCNTL_LOAD_GLOBAL | CNTXCNTL_LOAD_CS_SH | CNTXCNTL_LOAD_PER_CONTEXT;
    }

    ring.write(packet3(CONTEXT_CONTROL, 1));
    ring.write(dw2);
    ring.write(0);
}

/// gfx_v11_0_ring_emit_frame_cntl.
pub fn emit_frame_cntl(ring: &mut Ring, start: bool, secure: bool) {
    ring.write(packet3(FRAME_CONTROL, 0));
    ring.write(if secure { FRAME_TMZ } else { 0 } | frame_cmd(if start { 0 } else { 1 }));
}

/// gfx_v11_0_ring_emit_cleaner_shader.
pub fn emit_cleaner_shader(ring: &mut Ring) {
    ring.write(packet3(RUN_CLEANER_SHADER, 0));
    ring.write(0);
}

/// gfx_v11_0_write_data_to_reg.
fn write_data_to_reg(ring: &mut Ring, reg: u32, value: u32) {
    ring.write(packet3(WRITE_DATA, 3));
    ring.write(write_data_engine_sel(0) | write_data_dst_sel(DST_SEL_REGISTER));
    ring.write(reg);
    ring.write(0);
    ring.write(value);
}

/// GDS register dwords and limits gds_switch needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdsRegs {
    pub vmid0_base: u32,
    pub vmid0_size: u32,
    pub gws_vmid0: u32,
    pub oa_vmid0: u32,
}

/// GDS_GWS_VMID0 SIZE field shift.
const GWS_SIZE_SHIFT: u32 = 16;

/// gfx_v11_0_ring_emit_gds_switch.
#[allow(clippy::too_many_arguments)]
pub fn emit_gds_switch(
    ring: &mut Ring,
    gds: &GdsRegs,
    vmid: u32,
    gds_base: u32,
    gds_size: u32,
    gws_base: u32,
    gws_size: u32,
    oa_base: u32,
    oa_size: u32,
) {
    write_data_to_reg(ring, gds.vmid0_base + 2 * vmid, gds_base);
    write_data_to_reg(ring, gds.vmid0_size + 2 * vmid, gds_size);
    write_data_to_reg(ring, gds.gws_vmid0 + vmid, (gws_size << GWS_SIZE_SHIFT) | gws_base);
    write_data_to_reg(ring, gds.oa_vmid0 + vmid, (1u32 << (oa_size + oa_base)).wrapping_sub(1 << oa_base));
}

/// Engine select of MAP, UNMAP and QUERY packets: compute 0, gfx 4, MES 5.
fn engine_select(ring: &Ring) -> (u32, u32) {
    match ring.funcs.ring_type {
        RingType::Gfx => (0, 4),
        RingType::Mes => (2, 5),
        _ => (1, 0),
    }
}

/// kiq_pm4_funcs sizes: set_resources 8, map_queues 7, unmap 6, query 7, tlbs 2.
pub const SET_RESOURCES_SIZE: u32 = 8;
pub const MAP_QUEUES_SIZE: u32 = 7;
pub const UNMAP_QUEUES_SIZE: u32 = 6;
pub const QUERY_STATUS_SIZE: u32 = 7;
pub const INVALIDATE_TLBS_SIZE: u32 = 2;

/// Unmap latency of 0xa, about one second.
const UNMAP_LATENCY: u32 = 0xa;
const CLEANER_ADDRESS_SHIFT: u32 = 8;

/// gfx11_kiq_set_resources.
pub fn kiq_set_resources(kiq: &mut Ring, queue_mask: u64, cleaner_shader_address: u64) {
    let shader = cleaner_shader_address >> CLEANER_ADDRESS_SHIFT;

    kiq.write(packet3(SET_RESOURCES, 6));
    kiq.write(set_resources_vmid_mask(0) | set_resources_unmap_latency(UNMAP_LATENCY) | set_resources_queue_type(0));
    kiq.write_u64(queue_mask);
    kiq.write_u64(shader);
    kiq.write(0);
    kiq.write(0);
}

/// gfx11_kiq_map_queues.
pub fn kiq_map_queues(kiq: &mut Ring, ring: &Ring) {
    let (me, engine) = engine_select(ring);

    kiq.write(packet3(MAP_QUEUES, 5));
    kiq.write(
        map_queues_queue_sel(0)
            | map_queues_vmid(0)
            | map_queues_queue(ring.place.queue)
            | map_queues_pipe(ring.place.pipe)
            | map_queues_me(me)
            | map_queues_queue_type(0)
            | map_queues_alloc_format(0)
            | map_queues_engine_sel(engine)
            | map_queues_num_queues(1),
    );
    kiq.write(map_queues_doorbell_offset(ring.place.doorbell_index.unwrap_or(0)));
    kiq.write_u64(ring.mqd_gpu_addr);
    kiq.write_u64(ring.wptr_gpu_addr);
}

/// gfx11_kiq_unmap_queues.
pub fn kiq_unmap_queues(kiq: &mut Ring, ring: &Ring, action: u32, gpu_address: u64, seq: u64) {
    let engine = if ring.funcs.ring_type == RingType::Gfx { 4 } else { 0 };

    kiq.write(packet3(UNMAP_QUEUES, 4));
    kiq.write(
        unmap_queues_action(action)
            | unmap_queues_queue_sel(0)
            | unmap_queues_engine_sel(engine)
            | unmap_queues_num_queues(1),
    );
    kiq.write(unmap_queues_doorbell_offset0(ring.place.doorbell_index.unwrap_or(0)));

    if action == PREEMPT_QUEUES_NO_UNMAP {
        kiq.write_u64(gpu_address);
        kiq.write(seq as u32);
    } else {
        kiq.write(0);
        kiq.write(0);
        kiq.write(0);
    }
}

/// gfx11_kiq_query_status.
pub fn kiq_query_status(kiq: &mut Ring, ring: &Ring, address: u64, seq: u64) {
    let engine = if ring.funcs.ring_type == RingType::Gfx { 4 } else { 0 };

    kiq.write(packet3(QUERY_STATUS, 5));
    kiq.write(query_status_context_id(0) | query_status_interrupt_sel(0) | query_status_command(2));
    kiq.write(query_status_doorbell_offset(ring.place.doorbell_index.unwrap_or(0)) | query_status_eng_sel(engine));
    kiq.write_u64(address);
    kiq.write_u64(seq);
}

/// gfx_v11_0_ring_invalidate_tlbs.
pub fn invalidate_tlbs(ring: &mut Ring, pasid: u16, flush_type: u32, all_hub: bool, dst_sel: u32) {
    ring.write(packet3(INVALIDATE_TLBS, 0));
    ring.write(
        invalidate_tlbs_dst_sel(dst_sel)
            | invalidate_tlbs_all_hub(all_hub as u32)
            | invalidate_tlbs_pasid(pasid as u32)
            | invalidate_tlbs_flush_type(flush_type),
    );
}
