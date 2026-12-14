//! Module: slate_xtx::ip::pm4
//! Purpose: PM4 type-3 packet headers and field encoders the GFX 11 command processor
//! and the KIQ understand.
//! Created: 2026-12-09
//! Ported from: nvd.h (PACKET3 opcodes and fields) and navi10_enum.h event types, 7.4-rc6.
//! Architecture: gfx11 and mes11 build ring contents with these; values are the
//! upstream encodings, so packets match what amdgpu emits dword for dword.

/// PACKET3(op, n): type 3, opcode, and n + 1 payload dwords.
pub const fn packet3(op: u32, count: u32) -> u32 {
    (PACKET_TYPE3 << 30) | ((op & 0xFF) << 8) | ((count & 0x3FFF) << 16)
}

pub const PACKET_TYPE3: u32 = 3;

pub const NOP: u32 = 0x10;
pub const CLEAR_STATE: u32 = 0x12;
pub const COND_EXEC: u32 = 0x22;
pub const CONTEXT_CONTROL: u32 = 0x28;
pub const WRITE_DATA: u32 = 0x37;
pub const WAIT_REG_MEM: u32 = 0x3C;
pub const INDIRECT_BUFFER: u32 = 0x3F;
pub const COPY_DATA: u32 = 0x40;
pub const PFP_SYNC_ME: u32 = 0x42;
pub const RELEASE_MEM: u32 = 0x49;
pub const PREAMBLE_CNTL: u32 = 0x4A;
pub const ACQUIRE_MEM: u32 = 0x58;
pub const SET_CONFIG_REG: u32 = 0x68;
pub const SET_CONTEXT_REG: u32 = 0x69;
pub const SET_UCONFIG_REG: u32 = 0x79;
pub const FRAME_CONTROL: u32 = 0x90;
pub const INVALIDATE_TLBS: u32 = 0x98;
pub const SET_RESOURCES: u32 = 0xA0;
pub const MAP_QUEUES: u32 = 0xA2;
pub const UNMAP_QUEUES: u32 = 0xA3;
pub const QUERY_STATUS: u32 = 0xA4;

/// Register windows SET_*_REG packets address relative to.
pub const SET_CONFIG_REG_START: u32 = 0x0000_2000;
pub const SET_CONTEXT_REG_START: u32 = 0x0000_a000;
pub const SET_UCONFIG_REG_START: u32 = 0x0000_c000;

/// The single-dword ring NOP: a NOP header claiming the largest count.
pub const RING_NOP: u32 = packet3(NOP, 0x3FFF);
/// insert_nop folds runs into one NOP of at most this many payload dwords.
pub const MAX_NOP_PAYLOAD: u32 = 0x3FFE;

pub const PREAMBLE_BEGIN_CLEAR_STATE: u32 = 2 << 28;
pub const PREAMBLE_END_CLEAR_STATE: u32 = 3 << 28;

pub const fn write_data_dst_sel(x: u32) -> u32 {
    x << 8
}

pub const WR_CONFIRM: u32 = 1 << 20;
/// WRITE_DATA without address increment (the KIQ register-write form).
pub const WRITE_DATA_NO_INCREMENT: u32 = 1 << 16;

pub const fn write_data_engine_sel(x: u32) -> u32 {
    x << 30
}

/// WRITE_DATA destinations: a register, or memory through the GPU address.
pub const DST_SEL_REGISTER: u32 = 0;
pub const DST_SEL_MEMORY: u32 = 5;

pub const fn wait_reg_mem_function(x: u32) -> u32 {
    x
}

pub const fn wait_reg_mem_mem_space(x: u32) -> u32 {
    x << 4
}

pub const fn wait_reg_mem_operation(x: u32) -> u32 {
    x << 6
}

pub const fn wait_reg_mem_engine(x: u32) -> u32 {
    x << 8
}

/// WAIT_REG_MEM compare function 3 is "equal".
pub const WAIT_FUNCTION_EQUAL: u32 = 3;

pub const INDIRECT_BUFFER_VALID: u32 = 1 << 23;
/// IB control: VMID in bits 27:24.
pub const IB_VMID_SHIFT: u32 = 24;

pub const RELEASE_MEM_GCR_GLM_WB: u32 = 1 << 12;
pub const RELEASE_MEM_GCR_GLM_INV: u32 = 1 << 13;
pub const RELEASE_MEM_GCR_GL2_INV: u32 = 1 << 20;
pub const RELEASE_MEM_GCR_GL2_WB: u32 = 1 << 21;
pub const RELEASE_MEM_GCR_SEQ: u32 = 1 << 22;

pub const fn release_mem_event_type(x: u32) -> u32 {
    x
}

pub const fn release_mem_event_index(x: u32) -> u32 {
    x << 8
}

pub const fn release_mem_cache_policy(x: u32) -> u32 {
    x << 25
}

pub const fn release_mem_data_sel(x: u32) -> u32 {
    x << 29
}

pub const fn release_mem_int_sel(x: u32) -> u32 {
    x << 24
}

/// CACHE_FLUSH_AND_INV_TS_EVENT (navi10_enum.h VGT_EVENT_TYPE).
pub const CACHE_FLUSH_AND_INV_TS_EVENT: u32 = 0x14;

pub const ACQUIRE_MEM_GCR_GLI_INV: u32 = 1 << 0;
pub const ACQUIRE_MEM_GCR_GLM_WB: u32 = 1 << 4;
pub const ACQUIRE_MEM_GCR_GLM_INV: u32 = 1 << 5;
pub const ACQUIRE_MEM_GCR_GLK_INV: u32 = 1 << 7;
pub const ACQUIRE_MEM_GCR_GLV_INV: u32 = 1 << 8;
pub const ACQUIRE_MEM_GCR_GL1_INV: u32 = 1 << 9;
pub const ACQUIRE_MEM_GCR_GL2_INV: u32 = 1 << 14;
pub const ACQUIRE_MEM_GCR_GL2_WB: u32 = 1 << 15;

pub const FRAME_TMZ: u32 = 1 << 0;

pub const fn frame_cmd(x: u32) -> u32 {
    x << 28
}

pub const fn invalidate_tlbs_dst_sel(x: u32) -> u32 {
    x
}

pub const fn invalidate_tlbs_all_hub(x: u32) -> u32 {
    x << 4
}

pub const fn invalidate_tlbs_pasid(x: u32) -> u32 {
    x << 5
}

pub const fn invalidate_tlbs_flush_type(x: u32) -> u32 {
    x << 29
}

pub const fn set_resources_vmid_mask(x: u32) -> u32 {
    x
}

pub const fn set_resources_unmap_latency(x: u32) -> u32 {
    x << 16
}

pub const fn set_resources_queue_type(x: u32) -> u32 {
    x << 29
}

pub const fn map_queues_queue_sel(x: u32) -> u32 {
    x << 4
}

pub const fn map_queues_vmid(x: u32) -> u32 {
    x << 8
}

pub const fn map_queues_queue(x: u32) -> u32 {
    x << 13
}

pub const fn map_queues_pipe(x: u32) -> u32 {
    x << 16
}

pub const fn map_queues_me(x: u32) -> u32 {
    x << 18
}

pub const fn map_queues_queue_type(x: u32) -> u32 {
    x << 21
}

pub const fn map_queues_alloc_format(x: u32) -> u32 {
    x << 24
}

pub const fn map_queues_engine_sel(x: u32) -> u32 {
    x << 26
}

pub const fn map_queues_num_queues(x: u32) -> u32 {
    x << 29
}

pub const fn map_queues_doorbell_offset(x: u32) -> u32 {
    x << 2
}

pub const fn unmap_queues_action(x: u32) -> u32 {
    x
}

pub const fn unmap_queues_queue_sel(x: u32) -> u32 {
    x << 4
}

pub const fn unmap_queues_engine_sel(x: u32) -> u32 {
    x << 26
}

pub const fn unmap_queues_num_queues(x: u32) -> u32 {
    x << 29
}

pub const fn unmap_queues_doorbell_offset0(x: u32) -> u32 {
    x << 2
}

pub const fn query_status_context_id(x: u32) -> u32 {
    x
}

pub const fn query_status_interrupt_sel(x: u32) -> u32 {
    x << 28
}

pub const fn query_status_command(x: u32) -> u32 {
    x << 30
}

pub const fn query_status_doorbell_offset(x: u32) -> u32 {
    x << 2
}

pub const fn query_status_eng_sel(x: u32) -> u32 {
    x << 25
}

/// amdgpu_unmap_queues_action.
pub const PREEMPT_QUEUES: u32 = 0;
pub const RESET_QUEUES: u32 = 1;
pub const DISABLE_PROCESS_QUEUES: u32 = 2;
pub const PREEMPT_QUEUES_NO_UNMAP: u32 = 3;
