//! Module: slate_xtx::ip::sdma6
//! Purpose: the SDMA 6 block: two engines with one kernel gfx queue each, their ring
//! callbacks, the copy, fill and page-table packets memory management uses, and the
//! user-queue MQD MES loads (M12).
//! Created: 2026-12-09
//! Ported from: sdma_v6_0.c (ring funcs, gfx_resume_instance, start, enable, hw_init and
//! fini, trap interrupts, buffer and vm_pte funcs, mqd_init) and amdgpu_sdma.c, Linux 7.4-rc6.
//! Architecture: rings live in SubmitState; the packet builders write into any dword
//! slice, so IB builders in memory and submit can share them.

use super::soc21::sdma_doorbell_range;
use super::Hardware;
use crate::device::ip::{BlockType, IpBlock, LifecycleHooks};
use crate::error::Result;
use crate::regs::gc_11_0_0 as gc;
use crate::regs::Reg;
use crate::submit::ring::{
    IbRef, MqdProps, Ring, RingFuncs, RingPlace, RingType, DEFAULT_HW_SUBMISSION, FENCE_FLAG_64BIT, FENCE_FLAG_INT,
};
use crate::submit::state::{SubmitState, NUM_SDMA_RINGS, RING_SDMA0};
use crate::submit::{read_vram32, read_vram64, write_vram32, write_vram64, GpuMemory, RingHardware};

/// SDMA opcodes and sub-opcodes (sdma_v6_0_0_pkt_open.h).
pub const OP_NOP: u32 = 0;
pub const OP_COPY: u32 = 1;
pub const OP_WRITE: u32 = 2;
pub const OP_INDIRECT: u32 = 4;
pub const OP_FENCE: u32 = 5;
pub const OP_TRAP: u32 = 6;
pub const OP_POLL_REGMEM: u32 = 8;
pub const OP_COND_EXE: u32 = 9;
pub const OP_CONST_FILL: u32 = 11;
pub const OP_PTEPDE: u32 = 12;
pub const OP_SRBM_WRITE: u32 = 14;
pub const OP_GCR_REQ: u32 = 17;
pub const SUBOP_COPY_LINEAR: u32 = 0;
pub const SUBOP_WRITE_LINEAR: u32 = 0;
pub const SUBOP_VM_INVALIDATION: u32 = 4;

/// Header fields.
const SUB_OP_SHIFT: u32 = 8;
const TMZ_SHIFT: u32 = 18;
const NOP_COUNT_SHIFT: u32 = 16;
const NOP_COUNT_MASK: u32 = 0x3FFF;
const INDIRECT_VMID_SHIFT: u32 = 16;
const POLL_HDP_FLUSH_SHIFT: u32 = 26;
const POLL_FUNC_SHIFT: u32 = 28;
const POLL_MEM_SHIFT: u32 = 31;
const POLL_RETRY_SHIFT: u32 = 16;
const FENCE_MTYPE_SHIFT: u32 = 16;
const SRBM_BYTE_EN_SHIFT: u32 = 28;
const INV_GFX_ENG_SHIFT: u32 = 16;
const INV_MM_ENG_SHIFT: u32 = 24;
const INV_RANGE_HI_SHIFT: u32 = 16;
const GCR_CONTROL_LO_SHIFT: u32 = 16;
const GCR_CONTROL_LO_MASK: u32 = 0xFFFF;

const fn header(op: u32, sub_op: u32) -> u32 {
    op | (sub_op << SUB_OP_SHIFT)
}

/// SDMA_GCR_* cache controls for the full flush emit_mem_sync asks.
const GCR_GL2_WB: u32 = 1 << 15;
const GCR_GL2_INV: u32 = 1 << 14;
const GCR_GL1_INV: u32 = 1 << 9;
const GCR_GLV_INV: u32 = 1 << 8;
const GCR_GLK_INV: u32 = 1 << 7;
const GCR_GLM_INV: u32 = 1 << 5;
const GCR_GLI_INV_1: u32 = 1;
const MEM_SYNC_GCR: u32 =
    GCR_GL2_INV | GCR_GL2_WB | GCR_GLM_INV | GCR_GL1_INV | GCR_GLV_INV | GCR_GLK_INV | GCR_GLI_INV_1;

/// Polls compare "equal", retry 0xfff times, every 10 (or 4 for the pipeline sync).
const POLL_EQUAL: u32 = 3;
const POLL_RETRY: u32 = 0xfff;
const POLL_INTERVAL: u32 = 10;
const SYNC_POLL_INTERVAL: u32 = 4;
/// Uncached fence writes, every byte enabled for SRBM writes.
const MTYPE_UC: u32 = 3;
const SRBM_ALL_BYTES: u32 = 0xf;
/// VM invalidation: the MM engine field is 0x1f (none) and the range covers all.
const NO_MM_ENGINE: u32 = 0x1f;
const FULL_RANGE_HI: u32 = 0x1F;

/// Engine layout: SDMA1 registers sit 0x600 dwords after SDMA0, except the hypervisor
/// decoded block (0x5880-0x589a on base 1), which steps 0x20 per engine.
const SDMA1_REG_OFFSET: u32 = 0x600;
const HYP_DEC_REG_START: u32 = 0x5880;
const HYP_DEC_REG_END: u32 = 0x589a;
const HYP_DEC_REG_STEP: u32 = 0x20;

/// AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 and 1, and the range each engine owns.
pub const DOORBELL_SDMA_ENGINE: [u32; NUM_SDMA_RINGS] = [0x100, 0x10A];
/// soc21_init_doorbell_index: sdma_doorbell_range = 20, in 32-bit doorbell units, so the
/// NBIO S2A window (20 x 2 engines from 0x200) reaches engine 1's 64-bit doorbell at
/// 0x214. Half of it (the 64-bit spacing, 10) left engine 1 outside and deaf.
const SDMA_DOORBELL_RANGE: u32 = 20;

/// Watchdog units are 100 ms; usec_timeout is 100 ms, so one unit.
const QUEUE_HANG_COUNT: u32 = 1;
/// UTCL1: response mode 3 (no copy), redo delay 9, and default L2 policies.
const UTCL1_RESP_MODE: u32 = 3;
const UTCL1_REDO_DELAY: u32 = 9;
const UTCL1_PAGE_KEEP_MASK: u32 = 0xFF0FFF;
const CACHE_READ_POLICY_L2_DEFAULT: u32 = 2;
const CACHE_WRITE_POLICY_L2_DEFAULT: u32 = 3;
const READ_POLICY_SHIFT: u32 = 12;
const WRITE_POLICY_SHIFT: u32 = 14;
const LLC_NOALLOC: u32 = 0x0100_0000;

/// GPU_HDP_FLUSH_DONE bit of SDMA0; SDMA1 is the next bit.
const SDMA0_HDP_FLUSH_MASK: u32 = 0x400;
/// GFXHUB invalidation engines amdgpu_gmc_allocate_vm_inv_eng gives the SDMA rings,
/// after the gfx and eight compute rings take 0, 1 and 4 to 11.
const SDMA_INV_ENG: [u32; NUM_SDMA_RINGS] = [12, 13];

/// Burst NOPs need SDMA firmware feature version 20.
pub const BURST_NOP_FEATURE: u32 = 20;
const RB_BASE_SHIFT: u32 = 8;
const RB_BASE_HI_SHIFT: u32 = 40;

/// The register dword of an SDMA register on one engine (sdma_v6_0_get_reg_offset).
pub fn reg<H: Hardware + ?Sized>(hw: &H, register: Reg, instance: u32) -> Result<u32> {
    let step = if (HYP_DEC_REG_START..=HYP_DEC_REG_END).contains(&register.offset) {
        HYP_DEC_REG_STEP
    } else {
        SDMA1_REG_OFFSET
    };

    hw.reg_offset(register, step * instance)
}

fn read<H: Hardware + ?Sized>(hw: &mut H, register: Reg, instance: u32) -> Result<u32> {
    let dword = reg(hw, register, instance)?;
    hw.read_dword(dword)
}

fn write<H: Hardware + ?Sized>(hw: &mut H, register: Reg, instance: u32, value: u32) -> Result<()> {
    let dword = reg(hw, register, instance)?;
    hw.write_dword(dword, value)
}

pub static SDMA_FUNCS: RingFuncs = RingFuncs {
    ring_type: RingType::Sdma,
    align_mask: 0xf,
    nop: header(OP_NOP, 0),
    support_64bit_ptrs: true,
    emit_frame_size: 5 + 6 + 6 + 6 * 3 + 3 * 6 + 10 + 10 + 10,
    emit_ib_size: 5 + 7 + 6,
    get_rptr,
    get_wptr,
    set_wptr,
    emit_ib,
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

/// SDMA pointers count bytes; rings count dwords.
fn get_rptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<u64> {
    Ok(read_vram64(hw, ring.rptr_vram)? >> 2)
}

fn get_wptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<u64> {
    Ok(read_vram64(hw, ring.wptr_vram)? >> 2)
}

fn set_wptr(ring: &Ring, hw: &mut dyn RingHardware) -> Result<()> {
    write_vram64(hw, ring.wptr_vram, ring.wptr << 2)?;
    super::soc21::flush_hdp(hw)?;

    match ring.place.doorbell_index {
        Some(index) => hw.write_doorbell64(index, ring.wptr << 2),
        None => Ok(()),
    }
}

/// sdma_v6_0_ring_insert_nop: one counted NOP when bursts are supported, then filler.
fn insert_nop(ring: &mut Ring, count: u32) {
    let mut count = count;
    let nop = ring.funcs.nop;

    if count != 0 && ring.regs.burst_nop {
        count -= 1;
        ring.write(nop | ((count & NOP_COUNT_MASK) << NOP_COUNT_SHIFT));
    }

    ring.fill_nop(count);
}

/// sdma_v6_0_ring_pad_ib with burst NOPs.
pub fn pad_ib(ib: &mut [u32], length: usize) -> usize {
    let pad = (length.wrapping_neg()) & 0x7;
    let mut length = length;

    for index in 0..pad {
        if length >= ib.len() {
            break;
        }
        ib[length] =
            if index == 0 { header(OP_NOP, 0) | ((pad as u32 - 1) << NOP_COUNT_SHIFT) } else { header(OP_NOP, 0) };
        length += 1;
    }

    length
}

/// sdma_v6_0_ring_emit_ib: the 6-dword packet must end on an 8-dword boundary; the
/// CSA address is zero without mid-command-buffer preemption.
fn emit_ib(ring: &mut Ring, ib: &IbRef, vmid: u32) {
    let pad = (2u32.wrapping_sub(ring.wptr as u32)) & 7;
    (ring.funcs.insert_nop)(ring, pad);

    ring.write(header(OP_INDIRECT, 0) | ((vmid & 0xf) << INDIRECT_VMID_SHIFT));
    ring.write(ib.gpu_address as u32 & 0xffff_ffe0);
    ring.write((ib.gpu_address >> 32) as u32);
    ring.write(ib.length_dw);
    ring.write(0);
    ring.write(0);
}

/// sdma_v6_0_ring_emit_mem_sync: a GCR request flushing every cache level.
fn emit_mem_sync(ring: &mut Ring) {
    ring.write(header(OP_GCR_REQ, 0));
    ring.write(0);
    ring.write((MEM_SYNC_GCR & GCR_CONTROL_LO_MASK) << GCR_CONTROL_LO_SHIFT);
    ring.write(MEM_SYNC_GCR >> 16);
    ring.write(0);
}

/// sdma_v6_0_ring_emit_hdp_flush: POLL_REGMEM with the HDP flush handshake.
fn emit_hdp_flush(ring: &mut Ring) {
    let regs = ring.regs;
    ring.write(header(OP_POLL_REGMEM, 0) | (1 << POLL_HDP_FLUSH_SHIFT) | (POLL_EQUAL << POLL_FUNC_SHIFT));
    ring.write(regs.hdp_flush_done << 2);
    ring.write(regs.hdp_flush_req << 2);
    ring.write(regs.hdp_ref_mask);
    ring.write(regs.hdp_ref_mask);
    ring.write((POLL_RETRY << POLL_RETRY_SHIFT) | POLL_INTERVAL);
}

/// sdma_v6_0_ring_emit_fence: the low dword, optionally the high one, and a trap.
fn emit_fence(ring: &mut Ring, address: u64, seq: u64, flags: u32) {
    ring.write(header(OP_FENCE, 0) | (MTYPE_UC << FENCE_MTYPE_SHIFT));
    ring.write(address as u32);
    ring.write((address >> 32) as u32);
    ring.write(seq as u32);

    if flags & FENCE_FLAG_64BIT != 0 {
        let high = address + 4;
        ring.write(header(OP_FENCE, 0) | (MTYPE_UC << FENCE_MTYPE_SHIFT));
        ring.write(high as u32);
        ring.write((high >> 32) as u32);
        ring.write((seq >> 32) as u32);
    }

    if flags & FENCE_FLAG_INT != 0 {
        ring.write(header(OP_TRAP, 0));
        ring.write(0);
    }
}

/// sdma_v6_0_ring_emit_pipeline_sync: poll this ring's fence in memory.
fn emit_pipeline_sync(ring: &mut Ring) {
    let seq = ring.fence.sync_seq();
    let address = ring.fence.gpu_address();
    ring.write(header(OP_POLL_REGMEM, 0) | (POLL_EQUAL << POLL_FUNC_SHIFT) | (1 << POLL_MEM_SHIFT));
    ring.write(address as u32 & 0xffff_fffc);
    ring.write((address >> 32) as u32);
    ring.write(seq);
    ring.write(0xffff_ffff);
    ring.write((POLL_RETRY << POLL_RETRY_SHIFT) | SYNC_POLL_INTERVAL);
}

/// A POLL_REGMEM packet in an IB that waits until a memory dword equals value, with the
/// endless retry count; returns its length. Recovery's fault injection hangs SDMA with it.
pub fn poll_memory(ib: &mut [u32], address: u64, value: u32) -> usize {
    let words = [
        header(OP_POLL_REGMEM, 0) | (POLL_EQUAL << POLL_FUNC_SHIFT) | (1 << POLL_MEM_SHIFT),
        address as u32 & 0xffff_fffc,
        (address >> 32) as u32,
        value,
        0xffff_ffff,
        (POLL_RETRY << POLL_RETRY_SHIFT) | SYNC_POLL_INTERVAL,
    ];
    ib[..words.len()].copy_from_slice(&words);
    words.len()
}

/// sdma_v6_0_ring_emit_vm_flush: page table base through SRBM writes, then the SDMA
/// VM invalidation packet on the ring's engine.
fn emit_vm_flush(ring: &mut Ring, vmid: u32, pd_address: u64) {
    let regs = ring.regs;
    let request = super::vmhub::invalidate_request(vmid, 0);

    emit_wreg(ring, regs.ctx0_ptb_lo + regs.ctx_addr_distance * vmid, pd_address as u32);
    emit_wreg(ring, regs.ctx0_ptb_hi + regs.ctx_addr_distance * vmid, (pd_address >> 32) as u32);

    ring.write(
        header(OP_POLL_REGMEM, SUBOP_VM_INVALIDATION)
            | (ring.vm_inv_eng << INV_GFX_ENG_SHIFT)
            | (NO_MM_ENGINE << INV_MM_ENG_SHIFT),
    );
    ring.write(request);
    ring.write(0xFFFF_FFFF);
    ring.write((1 << vmid) | (FULL_RANGE_HI << INV_RANGE_HI_SHIFT));
}

/// sdma_v6_0_ring_emit_wreg.
fn emit_wreg(ring: &mut Ring, reg: u32, value: u32) {
    ring.write(header(OP_SRBM_WRITE, 0) | (SRBM_ALL_BYTES << SRBM_BYTE_EN_SHIFT));
    ring.write(reg);
    ring.write(value);
}

/// sdma_v6_0_ring_emit_reg_wait.
fn emit_reg_wait(ring: &mut Ring, reg: u32, value: u32, mask: u32) {
    ring.write(header(OP_POLL_REGMEM, 0) | (POLL_EQUAL << POLL_FUNC_SHIFT));
    ring.write(reg << 2);
    ring.write(0);
    ring.write(value);
    ring.write(mask);
    ring.write((POLL_RETRY << POLL_RETRY_SHIFT) | POLL_INTERVAL);
}

/// sdma_v6_0_ring_emit_reg_write_reg_wait: write, a cycle to reset the ack, then wait.
pub fn emit_reg_write_reg_wait(ring: &mut Ring, reg0: u32, reg1: u32, reference: u32, mask: u32) {
    emit_wreg(ring, reg0, reference);
    emit_reg_wait(ring, reg0, 0, 0);
    emit_reg_wait(ring, reg1, mask, mask);
}

/// sdma_v6_0_emit_copy_buffer: up to 1 GiB per packet; returns dwords written.
pub const COPY_MAX_BYTES: u32 = 1 << 30;
pub const COPY_NUM_DW: usize = 7;

pub fn emit_copy_buffer(ib: &mut [u32], source: u64, destination: u64, bytes: u32, tmz: bool) -> usize {
    ib[0] = header(OP_COPY, SUBOP_COPY_LINEAR) | ((tmz as u32) << TMZ_SHIFT);
    ib[1] = bytes - 1;
    ib[2] = 0;
    ib[3] = source as u32;
    ib[4] = (source >> 32) as u32;
    ib[5] = destination as u32;
    ib[6] = (destination >> 32) as u32;
    COPY_NUM_DW
}

/// sdma_v6_0_emit_fill_buffer.
pub const FILL_MAX_BYTES: u32 = 1 << 30;
pub const FILL_NUM_DW: usize = 5;

pub fn emit_fill_buffer(ib: &mut [u32], value: u32, destination: u64, bytes: u32) -> usize {
    ib[0] = header(OP_CONST_FILL, 0);
    ib[1] = destination as u32;
    ib[2] = (destination >> 32) as u32;
    ib[3] = value;
    ib[4] = bytes - 1;
    FILL_NUM_DW
}

/// sdma_v6_0_vm_copy_pte: copies count PTEs from GART-visible memory.
pub fn vm_copy_pte(ib: &mut [u32], pe: u64, source: u64, count: u32) -> usize {
    emit_copy_buffer(ib, source, pe, count * 8, false)
}

/// sdma_v6_0_vm_write_pte: writes count PTEs inline, value stepping by increment.
pub fn vm_write_pte(ib: &mut [u32], pe: u64, value: u64, count: u32, increment: u32) -> usize {
    let ndw = count * 2;
    ib[0] = header(OP_WRITE, SUBOP_WRITE_LINEAR);
    ib[1] = pe as u32;
    ib[2] = (pe >> 32) as u32;
    ib[3] = ndw - 1;

    let mut value = value;
    for entry in 0..count as usize {
        ib[4 + entry * 2] = value as u32;
        ib[5 + entry * 2] = (value >> 32) as u32;
        value += increment as u64;
    }

    4 + ndw as usize
}

/// sdma_v6_0_vm_set_pte_pde: the hardware generates count entries for contiguous memory.
pub fn vm_set_pte_pde(ib: &mut [u32], pe: u64, address: u64, count: u32, increment: u32, flags: u64) -> usize {
    ib[0] = header(OP_PTEPDE, 0);
    ib[1] = pe as u32;
    ib[2] = (pe >> 32) as u32;
    ib[3] = flags as u32;
    ib[4] = (flags >> 32) as u32;
    ib[5] = address as u32;
    ib[6] = (address >> 32) as u32;
    ib[7] = increment;
    ib[8] = 0;
    ib[9] = count - 1;
    10
}

/// Packets the ring and IB tests write: one dword to memory.
pub fn write_linear(ib: &mut [u32], address: u64, value: u32) -> usize {
    ib[0] = header(OP_WRITE, SUBOP_WRITE_LINEAR);
    ib[1] = address as u32;
    ib[2] = (address >> 32) as u32;
    ib[3] = 0;
    ib[4] = value;
    5
}

/// What SDMA needs from the device.
pub trait SdmaContext: Hardware + GpuMemory + LifecycleHooks {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R;
    /// The SDMA firmware feature version (sdma_firmware_header_v2_0).
    fn sdma_feature_version(&mut self) -> Result<u32>;
}

/// sdma_v6_0_gfx_stop and _enable.
fn enable<H: Hardware + ?Sized>(hw: &mut H, on: bool) -> Result<()> {
    if !on {
        for instance in 0..NUM_SDMA_RINGS as u32 {
            let rb = gc::sdma0_queue0_rb_cntl::RB_ENABLE.set(read(hw, gc::SDMA0_QUEUE0_RB_CNTL, instance)?, 0);
            write(hw, gc::SDMA0_QUEUE0_RB_CNTL, instance, rb)?;
            let ib = gc::sdma0_queue0_ib_cntl::IB_ENABLE.set(read(hw, gc::SDMA0_QUEUE0_IB_CNTL, instance)?, 0);
            write(hw, gc::SDMA0_QUEUE0_IB_CNTL, instance, ib)?;
        }
    }

    for instance in 0..NUM_SDMA_RINGS as u32 {
        let value = gc::sdma0_f32_cntl::HALT.set(read(hw, gc::SDMA0_F32_CNTL, instance)?, (!on) as u32);
        write(hw, gc::SDMA0_F32_CNTL, instance, value)?;
    }

    Ok(())
}

/// sdma_v6_0_ctxempty_int_enable.
fn ctxempty_int_enable<H: Hardware + ?Sized>(hw: &mut H, on: bool) -> Result<()> {
    for instance in 0..NUM_SDMA_RINGS as u32 {
        let value = gc::sdma0_cntl::CTXEMPTY_INT_ENABLE.set(read(hw, gc::SDMA0_CNTL, instance)?, on as u32);
        write(hw, gc::SDMA0_CNTL, instance, value)?;
    }

    Ok(())
}

/// sdma_v6_0_get_csa_info: the CSA an SDMA user queue supplies, and its alignment.
pub const USERQ_CSA_SIZE: u64 = 32;
pub const USERQ_CSA_ALIGNMENT: u64 = 4;

/// SDMA0_QUEUE0_RB_CNTL RPTR_WRITEBACK_TIMER of a user queue's MQD (sdma_v6_0_mqd_init).
const MQD_RPTR_WRITEBACK_TIMER: u32 = 4;

/// sdma_v6_0_mqd_init: the MQD MES loads into an SDMA user queue's HQD. RB_SIZE is the
/// log2 of the ring's dword count, unlike the kernel ring's RB_CNTL; IB_CNTL is the live
/// value of queue 0 of engine 0, as upstream reads it.
pub fn user_mqd_init<H: Hardware + GpuMemory + ?Sized>(hw: &mut H, props: &MqdProps) -> Result<()> {
    use super::mqd_v11::sdma as m;
    use gc::sdma0_queue0_rb_cntl as rb;

    hw.fill_vram64(props.mqd_vram, 0, (m::SIZE_DW * 4 / 8) as u64)?;

    let mut rb_cntl = rb::RB_SIZE.set(0, (props.queue_size / 4).trailing_zeros());
    rb_cntl = rb::RPTR_WRITEBACK_ENABLE.set(rb_cntl, 1);
    rb_cntl = rb::RPTR_WRITEBACK_TIMER.set(rb_cntl, MQD_RPTR_WRITEBACK_TIMER);
    rb_cntl = rb::F32_WPTR_POLL_ENABLE.set(rb_cntl, 1);
    let base = props.hqd_base_gpu_addr >> 8;
    let doorbell_offset = gc::sdma0_queue0_doorbell_offset::OFFSET.set(0, props.doorbell_index.unwrap_or(0));
    let ib_cntl = read(hw, gc::SDMA0_QUEUE0_IB_CNTL, 0)?;

    let fields = [
        (m::SDMAX_RLCX_RB_CNTL, rb_cntl),
        (m::SDMAX_RLCX_RB_BASE, base as u32),
        (m::SDMAX_RLCX_RB_BASE_HI, (base >> 32) as u32),
        (m::SDMAX_RLCX_RB_WPTR_POLL_ADDR_LO, props.wptr_gpu_addr as u32),
        (m::SDMAX_RLCX_RB_WPTR_POLL_ADDR_HI, (props.wptr_gpu_addr >> 32) as u32),
        (m::SDMAX_RLCX_RB_RPTR_ADDR_LO, props.rptr_gpu_addr as u32),
        (m::SDMAX_RLCX_RB_RPTR_ADDR_HI, (props.rptr_gpu_addr >> 32) as u32),
        (m::SDMAX_RLCX_IB_CNTL, ib_cntl),
        (m::SDMAX_RLCX_DOORBELL_OFFSET, doorbell_offset),
        (m::SDMAX_RLCX_DOORBELL, gc::sdma0_queue0_doorbell::ENABLE.set(0, 1)),
        (m::SDMAX_RLCX_RB_AQL_CNTL, gc::SDMA0_QUEUE0_RB_AQL_CNTL_DEFAULT),
        (m::SDMAX_RLCX_DUMMY_REG, gc::SDMA0_QUEUE0_DUMMY_REG_DEFAULT),
        (m::SDMAX_RLCX_CSA_ADDR_LO, props.csa_addr as u32),
        (m::SDMAX_RLCX_CSA_ADDR_HI, (props.csa_addr >> 32) as u32),
        (m::SDMAX_RLCX_F32_DBG0, props.fence_address as u32),
        (m::SDMAX_RLCX_F32_DBG1, (props.fence_address >> 32) as u32),
    ];

    for (index, value) in fields {
        write_vram32(hw, props.mqd_vram + index as u64 * 4, value)?;
    }
    Ok(())
}

/// sdma_v6_0_set_trap_irq_state.
pub fn set_trap_irq<H: Hardware + ?Sized>(hw: &mut H, instance: u32, on: bool) -> Result<()> {
    let value = gc::sdma0_cntl::TRAP_ENABLE.set(read(hw, gc::SDMA0_CNTL, instance)?, on as u32);
    write(hw, gc::SDMA0_CNTL, instance, value)
}

/// sdma_v6_0_gfx_resume_instance without restore: programs the ring, doorbell,
/// watchdog and UTCL1, unhalts the engine and enables ring and IBs, then tests it.
fn gfx_resume_instance<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, instance: u32) -> Result<()> {
    use gc::sdma0_queue0_rb_cntl as rb;
    let ring = &mut s.sdma[instance as usize];

    write(hw, gc::SDMA0_SEM_WAIT_FAIL_TIMER_CNTL, instance, 0)?;

    let rb_bufsz = (ring.ring_size / 4).trailing_zeros();
    let mut rb_cntl = rb::RB_SIZE.set(read(hw, gc::SDMA0_QUEUE0_RB_CNTL, instance)?, rb_bufsz);
    rb_cntl = rb::RB_PRIV.set(rb_cntl, 1);
    write(hw, gc::SDMA0_QUEUE0_RB_CNTL, instance, rb_cntl)?;

    for register in
        [gc::SDMA0_QUEUE0_RB_RPTR, gc::SDMA0_QUEUE0_RB_RPTR_HI, gc::SDMA0_QUEUE0_RB_WPTR, gc::SDMA0_QUEUE0_RB_WPTR_HI]
    {
        write(hw, register, instance, 0)?;
    }

    write(hw, gc::SDMA0_QUEUE0_RB_WPTR_POLL_ADDR_LO, instance, ring.wptr_gpu_addr as u32)?;
    write(hw, gc::SDMA0_QUEUE0_RB_WPTR_POLL_ADDR_HI, instance, (ring.wptr_gpu_addr >> 32) as u32)?;
    write(hw, gc::SDMA0_QUEUE0_RB_RPTR_ADDR_HI, instance, (ring.rptr_gpu_addr >> 32) as u32)?;
    write(hw, gc::SDMA0_QUEUE0_RB_RPTR_ADDR_LO, instance, ring.rptr_gpu_addr as u32 & 0xFFFF_FFFC)?;

    rb_cntl = rb::RPTR_WRITEBACK_ENABLE.set(rb_cntl, 1);
    rb_cntl = rb::WPTR_POLL_ENABLE.set(rb_cntl, 0);
    rb_cntl = rb::F32_WPTR_POLL_ENABLE.set(rb_cntl, 1);

    write(hw, gc::SDMA0_QUEUE0_RB_BASE, instance, (ring.gpu_addr >> RB_BASE_SHIFT) as u32)?;
    write(hw, gc::SDMA0_QUEUE0_RB_BASE_HI, instance, (ring.gpu_addr >> RB_BASE_HI_SHIFT) as u32)?;
    ring.wptr = 0;

    write(hw, gc::SDMA0_QUEUE0_MINOR_PTR_UPDATE, instance, 1)?;
    write(hw, gc::SDMA0_QUEUE0_RB_WPTR, instance, 0)?;
    write(hw, gc::SDMA0_QUEUE0_RB_WPTR_HI, instance, 0)?;

    let doorbell_index = ring.place.doorbell_index;
    let mut doorbell = read(hw, gc::SDMA0_QUEUE0_DOORBELL, instance)?;
    let mut offset = read(hw, gc::SDMA0_QUEUE0_DOORBELL_OFFSET, instance)?;
    match doorbell_index {
        Some(index) => {
            doorbell = gc::sdma0_queue0_doorbell::ENABLE.set(doorbell, 1);
            offset = gc::sdma0_queue0_doorbell_offset::OFFSET.set(offset, index);
        }
        None => doorbell = gc::sdma0_queue0_doorbell::ENABLE.set(doorbell, 0),
    }
    write(hw, gc::SDMA0_QUEUE0_DOORBELL, instance, doorbell)?;
    write(hw, gc::SDMA0_QUEUE0_DOORBELL_OFFSET, instance, offset)?;

    if instance == 0 {
        sdma_doorbell_range(hw, 0, doorbell_index.map(|index| (index, SDMA_DOORBELL_RANGE * NUM_SDMA_RINGS as u32)))?;
    }

    write(hw, gc::SDMA0_QUEUE0_MINOR_PTR_UPDATE, instance, 0)?;

    let watchdog =
        gc::sdma0_watchdog_cntl::QUEUE_HANG_COUNT.set(read(hw, gc::SDMA0_WATCHDOG_CNTL, instance)?, QUEUE_HANG_COUNT);
    write(hw, gc::SDMA0_WATCHDOG_CNTL, instance, watchdog)?;

    let mut utcl1 = gc::sdma0_utcl1_cntl::RESP_MODE.set(read(hw, gc::SDMA0_UTCL1_CNTL, instance)?, UTCL1_RESP_MODE);
    utcl1 = gc::sdma0_utcl1_cntl::REDO_DELAY.set(utcl1, UTCL1_REDO_DELAY);
    write(hw, gc::SDMA0_UTCL1_CNTL, instance, utcl1)?;

    let mut page = read(hw, gc::SDMA0_UTCL1_PAGE, instance)? & UTCL1_PAGE_KEEP_MASK;
    page |= (CACHE_READ_POLICY_L2_DEFAULT << READ_POLICY_SHIFT)
        | (CACHE_WRITE_POLICY_L2_DEFAULT << WRITE_POLICY_SHIFT)
        | LLC_NOALLOC;
    write(hw, gc::SDMA0_UTCL1_PAGE, instance, page)?;

    let mut f32_cntl = gc::sdma0_f32_cntl::HALT.set(read(hw, gc::SDMA0_F32_CNTL, instance)?, 0);
    f32_cntl = gc::sdma0_f32_cntl::TH1_RESET.set(f32_cntl, 0);
    write(hw, gc::SDMA0_F32_CNTL, instance, f32_cntl)?;

    write(hw, gc::SDMA0_QUEUE0_RB_CNTL, instance, rb::RB_ENABLE.set(rb_cntl, 1))?;
    let ib_cntl = gc::sdma0_queue0_ib_cntl::IB_ENABLE.set(read(hw, gc::SDMA0_QUEUE0_IB_CNTL, instance)?, 1);
    write(hw, gc::SDMA0_QUEUE0_IB_CNTL, instance, ib_cntl)?;

    // amdgpu_ring_test_helper: the ring is ready only when its test passes.
    let tested = ring_test(hw, s, instance);
    s.set_ready(RING_SDMA0 + instance, tested.is_ok());
    tested
}

/// Stops one SDMA instance's ring, IBs and F32 engine before a queue reset.
fn stop_instance<H: Hardware + ?Sized>(hw: &mut H, instance: u32) -> Result<()> {
    let rb = gc::sdma0_queue0_rb_cntl::RB_ENABLE.set(read(hw, gc::SDMA0_QUEUE0_RB_CNTL, instance)?, 0);
    write(hw, gc::SDMA0_QUEUE0_RB_CNTL, instance, rb)?;
    let ib = gc::sdma0_queue0_ib_cntl::IB_ENABLE.set(read(hw, gc::SDMA0_QUEUE0_IB_CNTL, instance)?, 0);
    write(hw, gc::SDMA0_QUEUE0_IB_CNTL, instance, ib)?;
    let halt = gc::sdma0_f32_cntl::HALT.set(read(hw, gc::SDMA0_F32_CNTL, instance)?, 1);
    write(hw, gc::SDMA0_F32_CNTL, instance, halt)
}

/// sdma_v6_0_reset_queue: resets the legacy SDMA queue by MMIO (as MES's use_mmio path),
/// clears the ring and resumes that SDMA instance with a ring test (RC05).
pub fn reset_queue<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, instance: u32) -> Result<()> {
    if instance as usize >= NUM_SDMA_RINGS {
        return Err(crate::error::Error::InvalidArgument);
    }
    if !s.mes.sched_ready {
        return Err(crate::error::Error::NoDevice);
    }

    // amdgpu_mes_reset_legacy_queue with use_mmio: the queue's reset request, then the
    // instance is stopped and resumed from a clean ring.
    let ring_id = RING_SDMA0 + instance;
    super::mes11::reset_queue_mmio(hw, s, ring_id, 0)?;
    stop_instance(hw, instance)?;

    s.sdma[instance as usize].restart(hw)?;

    gfx_resume_instance(hw, s, instance)?;
    set_trap_irq(hw, instance, true)
}

/// sdma_v6_0_ring_test_ring: one linear write into a writeback slot.
pub fn ring_test<H: Hardware + GpuMemory>(hw: &mut H, s: &mut SubmitState, instance: u32) -> Result<()> {
    const PATTERN_BEFORE: u32 = 0xCAFE_DEAD;
    const PATTERN_AFTER: u32 = 0xDEAD_BEEF;
    let slot = s.wb.get()?;
    let address = s.wb.gpu_address(slot);
    let vram = s.wb.vram_offset(slot);
    write_vram32(hw, vram, PATTERN_BEFORE)?;

    let result = (|| {
        let ring = &mut s.sdma[instance as usize];
        ring.alloc(5)?;
        let mut packet = [0u32; 5];
        write_linear(&mut packet, address, PATTERN_AFTER);
        ring.write_all(&packet);
        ring.commit(hw)?;

        for _ in 0..super::gfx11::USEC_TIMEOUT {
            if read_vram32(hw, vram)? == PATTERN_AFTER {
                return Ok(());
            }
            hw.delay_us(1);
        }

        Err(crate::error::Error::TimedOut)
    })();

    if result.is_err() {
        use core::sync::atomic::Ordering::Relaxed;
        let ring = &s.sdma[instance as usize];
        let values = [
            instance as u64,
            read(hw, gc::SDMA0_QUEUE0_RB_RPTR, instance).unwrap_or(u32::MAX) as u64,
            read(hw, gc::SDMA0_QUEUE0_RB_WPTR, instance).unwrap_or(u32::MAX) as u64,
            read(hw, gc::SDMA0_QUEUE0_RB_CNTL, instance).unwrap_or(u32::MAX) as u64,
            read(hw, gc::SDMA0_STATUS_REG, instance).unwrap_or(u32::MAX) as u64,
            read(hw, gc::SDMA0_F32_CNTL, instance).unwrap_or(u32::MAX) as u64,
            super::super::submit::read_vram64(hw, ring.wptr_vram).unwrap_or(u64::MAX),
            super::super::submit::read_vram64(hw, ring.rptr_vram).unwrap_or(u64::MAX),
            read_vram32(hw, vram).unwrap_or(u32::MAX) as u64,
            ring.gpu_addr,
        ];
        for (slot, value) in BRINGUP_RING_TEST.iter().zip(values) {
            slot.store(value, Relaxed);
        }
    }

    s.wb.free(slot);
    result
}

/// BRING-UP (temporary): a failed SDMA ring test's state: [instance, RB_RPTR, RB_WPTR,
/// RB_CNTL, STATUS_REG, F32_CNTL, wptr poll copy, rptr writeback, test slot, ring gpu].
pub static BRINGUP_RING_TEST: [core::sync::atomic::AtomicU64; 10] = [const { core::sync::atomic::AtomicU64::new(0) }; 10];

/// The SDMA block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sdma6 {
    pub burst_nop: bool,
}

impl<C: SdmaContext> IpBlock<C> for Sdma6 {
    fn block_type(&self) -> BlockType {
        BlockType::Sdma
    }

    fn name(&self) -> &'static str {
        "sdma_v6_0"
    }

    fn early_init(&mut self, hw: &mut C) -> Result<()> {
        self.burst_nop = hw.sdma_feature_version()? >= BURST_NOP_FEATURE;
        Ok(())
    }

    /// Both engines' rings on the GFXHUB, doorbells SDMA_ENGINE0 and 1.
    fn sw_init(&mut self, hw: &mut C) -> Result<()> {
        let burst_nop = self.burst_nop;
        let (flush_req, flush_done) = super::soc21::hdp_flush_registers(hw)?;
        let vm = super::gfx11::hub_flush_regs(hw, &super::vmhub::GFXHUB_REGS)?;

        hw.with_submit(|hw, s| {
            for instance in 0..NUM_SDMA_RINGS {
                let place = RingPlace {
                    me: instance as u32,
                    pipe: 0,
                    queue: 0,
                    instance: instance as u32,
                    doorbell_index: Some(DOORBELL_SDMA_ENGINE[instance] << 1),
                };
                let name = if instance == 0 { "sdma0" } else { "sdma1" };
                s.sdma[instance].init(hw, &mut s.wb, name, place, DEFAULT_HW_SUBMISSION)?;
                let ring = &mut s.sdma[instance];
                ring.regs = vm;
                ring.regs.hdp_flush_req = flush_req;
                ring.regs.hdp_flush_done = flush_done;
                ring.regs.hdp_ref_mask = SDMA0_HDP_FLUSH_MASK << instance;
                ring.regs.burst_nop = burst_nop;
                ring.vm_inv_eng = SDMA_INV_ENG[instance];
                ring.vm_hub = super::gfx11::GFXHUB;
            }
            Ok(())
        })
    }

    fn sw_fini(&mut self, hw: &mut C) -> Result<()> {
        hw.with_submit(|_, s| {
            for ring in s.sdma.iter_mut() {
                ring.fini(&mut s.wb);
            }
        });
        Ok(())
    }

    /// sdma_v6_0_start: unhalt, enable context-empty preemption, resume both rings.
    fn hw_init(&mut self, hw: &mut C) -> Result<()> {
        enable(hw, true)?;
        ctxempty_int_enable(hw, true)?;

        hw.with_submit(|hw, s| {
            for instance in 0..NUM_SDMA_RINGS as u32 {
                gfx_resume_instance(hw, s, instance)?;
                // The fence driver takes the engine's trap interrupt.
                set_trap_irq(hw, instance, true)?;
            }
            Ok(())
        })
    }

    fn hw_fini(&mut self, hw: &mut C) -> Result<()> {
        for instance in 0..NUM_SDMA_RINGS as u32 {
            set_trap_irq(hw, instance, false)?;
        }
        ctxempty_int_enable(hw, false)?;
        enable(hw, false)?;
        hw.with_submit(|_, s| {
            for instance in 0..NUM_SDMA_RINGS as u32 {
                s.set_ready(RING_SDMA0 + instance, false);
            }
        });
        Ok(())
    }

    fn suspend(&mut self, hw: &mut C) -> Result<()> {
        IpBlock::<C>::hw_fini(self, hw)
    }

    fn resume(&mut self, hw: &mut C) -> Result<()> {
        // F32 polls the VRAM write pointer. Discard the previous queue's
        // cursor before unhalting either engine, just as for a queue reset.
        hw.with_submit(|hw, s| s.sdma.iter_mut().try_for_each(|ring| ring.restart(hw)))?;
        IpBlock::<C>::hw_init(self, hw)
    }

    /// sdma_v6_0_wait_for_idle: both engines report IDLE.
    fn wait_for_idle(&mut self, hw: &mut C) -> Result<()> {
        for _ in 0..super::gfx11::USEC_TIMEOUT {
            let idle0 = gc::sdma0_status_reg::IDLE.get(hw.read(gc::SDMA0_STATUS_REG)?);
            let idle1 = gc::sdma1_status_reg::IDLE.get(hw.read(gc::SDMA1_STATUS_REG)?);

            if idle0 & idle1 != 0 {
                return Ok(());
            }
            hw.delay_us(1);
        }

        Err(crate::error::Error::TimedOut)
    }
}
