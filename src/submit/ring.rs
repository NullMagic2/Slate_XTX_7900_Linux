//! Module: slate_xtx::submit::ring
//! Purpose: the generic ring: buffer, write pointer, staged writes,
//! padding and commit; engines plug in their packets through RingFuncs.
//! Created: 2026-12-09
//! Ported from: amdgpu_ring.c (init, alloc, insert_nop, commit, undo, fini) and the
//! amdgpu_ring.h inline writers, Linux 7.4-rc6.
//! Architecture: commit copies staged commands in one or two spans. The graphics
//! ring uses coherent system memory when available. Other rings stay in VRAM.

use super::fence::FenceDriver;
use super::wb::Writeback;
use super::{write_vram32, write_vram64, GpuMemory, RingHardware};
use crate::error::{Error, Result};

/// Ring types (AMDGPU_RING_TYPE_*); the scheduler and the reset code select on these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingType {
    Gfx,
    Compute,
    Sdma,
    Kiq,
    Mes,
    /// The VCN 4.0 unified ring (AMDGPU_RING_TYPE_VCN_ENC).
    VcnEnc,
    /// The JPEG 4.0 decode ring (AMDGPU_RING_TYPE_VCN_JPEG).
    VcnJpeg,
}

/// An IB as rings emit it: GPU address, length in dwords and the owning VMID.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IbRef {
    pub gpu_address: u64,
    pub length_dw: u32,
    pub flags: u32,
}

/// Fence flags (AMDGPU_FENCE_FLAG_*): a 64-bit write, an interrupt, and a TC writeback.
pub const FENCE_FLAG_64BIT: u32 = 1 << 0;
pub const FENCE_FLAG_INT: u32 = 1 << 1;
pub const FENCE_FLAG_TC_WB_ONLY: u32 = 1 << 2;
pub const FENCE_FLAG_EXEC: u32 = 1 << 3;

/// The per-engine half of a ring (struct amdgpu_ring_funcs). Emitters only append
/// dwords; pointer callbacks reach registers, doorbells and writeback memory.
pub struct RingFuncs {
    pub ring_type: RingType,
    pub align_mask: u32,
    pub nop: u32,
    pub support_64bit_ptrs: bool,
    /// Dwords one job frame needs besides its IBs, and dwords per IB.
    pub emit_frame_size: u32,
    pub emit_ib_size: u32,
    pub get_rptr: fn(&Ring, &mut dyn RingHardware) -> Result<u64>,
    pub get_wptr: fn(&Ring, &mut dyn RingHardware) -> Result<u64>,
    pub set_wptr: fn(&Ring, &mut dyn RingHardware) -> Result<()>,
    pub emit_ib: fn(&mut Ring, &IbRef, u32),
    pub emit_fence: fn(&mut Ring, u64, u64, u32),
    pub insert_nop: fn(&mut Ring, u32),
    pub emit_hdp_flush: Option<fn(&mut Ring)>,
    pub emit_vm_flush: Option<fn(&mut Ring, u32, u64)>,
    pub emit_pipeline_sync: Option<fn(&mut Ring)>,
    pub emit_wreg: Option<fn(&mut Ring, u32, u32)>,
    pub emit_reg_wait: Option<fn(&mut Ring, u32, u32, u32)>,
    pub emit_mem_sync: Option<fn(&mut Ring)>,
    /// Frame start and end markers (VCN END, JPEG start and end), before the VM flush
    /// and after the fences, as amdgpu_ib_schedule places them.
    pub insert_start: Option<fn(&mut Ring)>,
    pub insert_end: Option<fn(&mut Ring)>,
    /// Pads an IB to the engine's alignment with its own NOP form.
    pub pad_ib: fn(&mut [u32], usize) -> usize,
    /// The ring runs AMDGPU_IB_FLAGS_SECURE IBs (secure_submission_supported).
    pub secure_submission_supported: bool,
}

/// Largest single allocation a ring accepts (ring->max_dw for every Navi 31 ring).
pub const MAX_DW: u32 = 1024;
const DWORD_BYTES: u64 = 4;
const RING_ALIGN: u64 = 4096;

/// amdgpu_sched_hw_submission default, and the per-type overrides of amdgpu_ring_init.
pub const DEFAULT_HW_SUBMISSION: u32 = 2;
pub const KIQ_HW_SUBMISSION: u32 = 256;
pub const MES_HW_SUBMISSION: u32 = 8;

/// Where a ring sits on the hardware: micro engine, pipe, queue, and its doorbell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingPlace {
    pub me: u32,
    pub pipe: u32,
    pub queue: u32,
    pub instance: u32,
    pub doorbell_index: Option<u32>,
}

/// struct amdgpu_mqd_prop: what an MQD writer needs, for a kernel ring or a user queue.
/// The MQD itself sits at mqd_vram in CPU-visible VRAM, written through BAR 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MqdProps {
    pub mqd_vram: u64,
    pub mqd_gpu_addr: u64,
    pub hqd_base_gpu_addr: u64,
    pub queue_size: u32,
    pub rptr_gpu_addr: u64,
    pub wptr_gpu_addr: u64,
    pub eop_gpu_addr: u64,
    pub doorbell_index: Option<u32>,
    pub kernel_queue: bool,
    pub tmz_queue: bool,
    pub allow_tunneling: bool,
    pub hqd_pipe_priority: u32,
    pub hqd_queue_priority: u32,
    pub hqd_active: bool,
    /// User-queue items: the gfx shadow, GDS backup and CSA (firmware work area), and the
    /// fence address the firmware reports to.
    pub shadow_addr: u64,
    pub gds_bkup_addr: u64,
    pub csa_addr: u64,
    pub fence_address: u64,
}

impl MqdProps {
    /// amdgpu_ring_init_mqd: the properties of a kernel ring.
    pub fn from_ring(ring: &Ring) -> MqdProps {
        MqdProps {
            mqd_vram: ring.mqd_vram,
            mqd_gpu_addr: ring.mqd_gpu_addr,
            hqd_base_gpu_addr: ring.gpu_addr,
            queue_size: ring.ring_size,
            rptr_gpu_addr: ring.rptr_gpu_addr,
            wptr_gpu_addr: ring.wptr_gpu_addr,
            eop_gpu_addr: ring.eop_gpu_addr,
            doorbell_index: ring.place.doorbell_index,
            kernel_queue: true,
            ..MqdProps::default()
        }
    }
}

/// Writeback slots a ring takes (rptr, wptr, fence, trail fence, cond exec).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingSlots {
    pub rptr: u32,
    pub wptr: u32,
    pub fence: u32,
    pub trail_fence: u32,
    pub cond_exe: u32,
}

/// Register dwords a ring's emitters write or poll, resolved once at init: the HDP
/// flush handshake and the VM invalidation engine of the ring's hub.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingRegs {
    pub hdp_flush_req: u32,
    pub hdp_flush_done: u32,
    pub hdp_ref_mask: u32,
    /// 1 when the PFP waits (gfx), 0 for the ME.
    pub hdp_engine: u32,
    pub ctx0_ptb_lo: u32,
    pub ctx0_ptb_hi: u32,
    pub ctx_addr_distance: u32,
    pub inv_eng_req: u32,
    pub inv_eng_ack: u32,
    pub inv_eng_sem: u32,
    /// MMHUB flushes take the engine semaphore around the invalidation.
    pub use_semaphore: bool,
    /// Ring tests write this scratch register; KIQ fences raise CPC_INT_STATUS.
    pub scratch: u32,
    pub cpc_int_status: u32,
    /// GDS_COMPUTE_MAX_WAVE_ID as SET_CONFIG_REG addresses it, and the value written.
    pub gds_max_wave_id_reg: u32,
    pub gds_max_wave_id: u32,
    /// SDMA firmware with feature version 20 or later takes counted burst NOPs.
    pub burst_nop: bool,
}

impl RingRegs {
    pub const EMPTY: RingRegs = RingRegs {
        hdp_flush_req: 0,
        hdp_flush_done: 0,
        hdp_ref_mask: 0,
        hdp_engine: 0,
        ctx0_ptb_lo: 0,
        ctx0_ptb_hi: 0,
        ctx_addr_distance: 0,
        inv_eng_req: 0,
        inv_eng_ack: 0,
        inv_eng_sem: 0,
        use_semaphore: false,
        scratch: 0,
        cpc_int_status: 0,
        gds_max_wave_id_reg: 0,
        gds_max_wave_id: 0,
        burst_nop: false,
    };
}

/// One hardware ring (struct amdgpu_ring).
pub struct Ring {
    pub funcs: &'static RingFuncs,
    pub name: &'static str,
    pub place: RingPlace,
    pub slots: RingSlots,
    /// GPU addresses of the writeback slots, and the VRAM offsets the CPU reads.
    pub rptr_gpu_addr: u64,
    pub wptr_gpu_addr: u64,
    pub wptr_vram: u64,
    pub rptr_vram: u64,
    pub trail_fence_gpu_addr: u64,
    pub cond_exe_gpu_addr: u64,
    /// Ring buffer location and size.
    pub vram_offset: u64,
    pub gpu_addr: u64,
    pub ring_size: u32,
    pub buf_mask: u32,
    pub ptr_mask: u64,
    pub max_dw: u32,
    pub wptr: u64,
    pub wptr_old: u64,
    count_dw: u32,
    pub fence: FenceDriver,
    pub ready: bool,
    /// Engine extras: EOP buffer and MQD for compute and gfx queues, VMID hub base.
    pub eop_gpu_addr: u64,
    pub mqd_vram: u64,
    pub mqd_gpu_addr: u64,
    pub vm_hub: u32,
    pub vm_inv_eng: u32,
    pub regs: RingRegs,
    /// The fence context of the last job, to spot context switches (current_ctx).
    pub current_ctx: u64,
    staged: [[u8; 4]; MAX_DW as usize],
    staged_count: usize,
}

impl Ring {
    /// An uninitialised ring, so device state can hold rings in place.
    pub const fn empty(funcs: &'static RingFuncs) -> Ring {
        Ring {
            funcs,
            name: "",
            place: RingPlace { me: 0, pipe: 0, queue: 0, instance: 0, doorbell_index: None },
            slots: RingSlots { rptr: 0, wptr: 0, fence: 0, trail_fence: 0, cond_exe: 0 },
            rptr_gpu_addr: 0,
            wptr_gpu_addr: 0,
            wptr_vram: 0,
            rptr_vram: 0,
            trail_fence_gpu_addr: 0,
            cond_exe_gpu_addr: 0,
            vram_offset: 0,
            gpu_addr: 0,
            ring_size: 0,
            buf_mask: 0,
            ptr_mask: 0,
            max_dw: 0,
            wptr: 0,
            wptr_old: 0,
            count_dw: 0,
            fence: FenceDriver::EMPTY,
            ready: false,
            eop_gpu_addr: 0,
            mqd_vram: 0,
            mqd_gpu_addr: 0,
            vm_hub: 0,
            vm_inv_eng: 0,
            regs: RingRegs::EMPTY,
            current_ctx: 0,
            staged: [[0; 4]; MAX_DW as usize],
            staged_count: 0,
        }
    }

    /// amdgpu_ring_init: writeback slots, the fence driver, and a NOP-filled buffer.
    /// The size is max_dw times hw_submission, rounded up to a power of two.
    pub fn init(
        &mut self,
        mem: &mut impl GpuMemory,
        wb: &mut Writeback,
        name: &'static str,
        place: RingPlace,
        hw_submission: u32,
    ) -> Result<()> {
        let funcs = self.funcs;
        self.name = name;
        self.place = place;

        self.slots = RingSlots {
            rptr: wb.get()?,
            wptr: wb.get()?,
            fence: wb.get()?,
            trail_fence: wb.get()?,
            cond_exe: wb.get()?,
        };
        self.rptr_gpu_addr = wb.gpu_address(self.slots.rptr);
        self.wptr_gpu_addr = wb.gpu_address(self.slots.wptr);
        self.rptr_vram = wb.vram_offset(self.slots.rptr);
        self.wptr_vram = wb.vram_offset(self.slots.wptr);
        self.trail_fence_gpu_addr = wb.gpu_address(self.slots.trail_fence);
        self.cond_exe_gpu_addr = wb.gpu_address(self.slots.cond_exe);

        // Cond exec polling always continues.
        write_vram32(mem, wb.vram_offset(self.slots.cond_exe), 1)?;

        let polling = matches!(funcs.ring_type, RingType::Kiq);
        self.fence.init(wb.gpu_address(self.slots.fence), wb.vram_offset(self.slots.fence), hw_submission, polling)?;

        let max_ibs_dw = (funcs.emit_frame_size + funcs.emit_ib_size + funcs.align_mask) & !funcs.align_mask;
        self.max_dw = MAX_DW.max(max_ibs_dw).min(MAX_DW);
        self.ring_size = (self.max_dw * DWORD_BYTES as u32 * hw_submission).next_power_of_two();
        self.buf_mask = self.ring_size / DWORD_BYTES as u32 - 1;
        self.ptr_mask = if funcs.support_64bit_ptrs { u64::MAX } else { self.buf_mask as u64 };

        // amdgpu_ring_init puts the graphics queue in GTT. Use the existing
        // coherent GART mapping only when the polled pointer also lives there.
        self.vram_offset = if funcs.ring_type == RingType::Gfx
            && place.doorbell_index.is_some()
            && super::host::host_offset(self.wptr_vram).is_some()
        {
            mem.reserve_host(self.ring_size as u64, RING_ALIGN)?
        } else {
            mem.reserve_vram(self.ring_size as u64, RING_ALIGN)?
        };
        self.gpu_addr = mem.vram_gpu_address(self.vram_offset);
        self.clear(mem)
    }

    /// Reset a stopped queue before hardware can poll its pointers.
    pub fn restart(&mut self, mem: &mut impl GpuMemory) -> Result<()> {
        write_vram64(mem, self.wptr_vram, 0)?;
        write_vram64(mem, self.rptr_vram, 0)?;
        self.clear(mem)
    }

    /// amdgpu_ring_clear_ring: NOPs everywhere and reset the software cursor.
    pub fn clear(&mut self, mem: &mut impl GpuMemory) -> Result<()> {
        let nop = self.funcs.nop as u64;
        mem.fill_vram64(self.vram_offset, nop | (nop << 32), self.ring_size as u64 / 8)?;
        self.wptr = 0;
        self.wptr_old = 0;
        self.current_ctx = 0;
        self.staged_count = 0;

        Ok(())
    }

    /// amdgpu_ring_alloc: room for ndw dwords, rounded up to the alignment.
    pub fn alloc(&mut self, ndw: u32) -> Result<()> {
        let align_mask = self.funcs.align_mask;
        let ndw = (ndw + align_mask) & !align_mask;

        if ndw > self.max_dw || self.staged_count != 0 {
            return Err(Error::OutOfMemory);
        }

        self.count_dw = ndw;
        self.wptr_old = self.wptr;

        Ok(())
    }

    /// amdgpu_ring_write.
    pub fn write(&mut self, value: u32) {
        if self.staged_count < self.staged.len() {
            self.staged[self.staged_count] = value.to_le_bytes();
            self.staged_count += 1;
        }

        self.wptr = (self.wptr + 1) & self.ptr_mask;
        self.count_dw = self.count_dw.saturating_sub(1);
    }

    /// Writes a 64-bit address as low then high dword.
    pub fn write_u64(&mut self, value: u64) {
        self.write(value as u32);
        self.write((value >> 32) as u32);
    }

    /// amdgpu_ring_write_multiple.
    pub fn write_all(&mut self, values: &[u32]) {
        for value in values {
            self.write(*value);
        }
    }

    /// Dwords still free in the current allocation.
    pub fn count_dw(&self) -> u32 {
        self.count_dw
    }

    /// amdgpu_ring_insert_nop with the ring's single-dword NOP.
    pub fn fill_nop(&mut self, count: u32) {
        for _ in 0..count {
            self.write(self.funcs.nop);
        }
    }

    /// amdgpu_ring_commit: pads to the alignment, copies the staged dwords into the
    /// ring buffer (wrapping once at most) and moves the hardware write pointer.
    pub fn commit(&mut self, hw: &mut dyn RingHardware) -> Result<()> {
        self.stage(hw)?;
        (self.funcs.set_wptr)(self, hw)
    }

    /// Up to this point the hardware still sees the previous write pointer.
    pub(super) fn stage(&mut self, hw: &mut dyn RingHardware) -> Result<()> {
        let align = self.funcs.align_mask as u64 + 1;
        let pad = ((align - (self.wptr & self.funcs.align_mask as u64)) % align) as u32;
        (self.funcs.insert_nop)(self, pad);

        self.flush_staged(hw)?;
        // Post BAR writes before the engine can see the pointer. A coherent ring
        // is ordered by the DMA bridge's barrier before publishing the write pointer.
        // The GPU-side HDP packet before IB fetch is independent of these stores.
        if !self.coherent_queue() {
            crate::ip::soc21::flush_hdp(hw)?;
        }
        Ok(())
    }

    /// Only skip CPU HDP posting when both the commands and the polled
    /// write pointer use coherent memory and a doorbell publishes the work.
    pub(crate) fn coherent_queue(&self) -> bool {
        self.place.doorbell_index.is_some()
            && super::host::host_offset(self.vram_offset).is_some()
            && super::host::host_offset(self.wptr_vram).is_some()
    }

    fn flush_staged(&mut self, hw: &mut dyn RingHardware) -> Result<()> {
        // Stage in GPU byte order so each contiguous span goes straight to
        // the ring. An allocation fits in the ring and can wrap only once.
        let start = self.wptr_old as usize & self.buf_mask as usize;
        let words = &self.staged[..self.staged_count];
        let (tail, head) = words.split_at(words.len().min(self.buf_mask as usize + 1 - start));
        if !tail.is_empty() {
            hw.write_vram(self.vram_offset + start as u64 * DWORD_BYTES, tail.as_flattened())?;
        }
        if !head.is_empty() {
            hw.write_vram(self.vram_offset, head.as_flattened())?;
        }

        self.staged_count = 0;
        Ok(())
    }

    /// amdgpu_ring_undo: drops everything written since alloc.
    pub fn undo(&mut self) {
        self.wptr = self.wptr_old;
        self.staged_count = 0;
    }

    /// GPU address of the ring dword at the current write position.
    pub fn wptr_gpu_address(&self) -> u64 {
        self.gpu_addr + (self.wptr & self.buf_mask as u64) * DWORD_BYTES
    }

    /// amdgpu_fence_emit through this ring's emitter; returns the new sequence.
    pub fn emit_fence(&mut self, flags: u32) -> u32 {
        let seq = self.fence.next_seq();
        let address = self.fence.gpu_address();
        (self.funcs.emit_fence)(self, address, seq as u64, flags | FENCE_FLAG_INT);
        seq
    }

    /// amdgpu_fence_emit_polling: a fence nothing waits on by interrupt.
    pub fn emit_fence_polling(&mut self) -> u32 {
        let seq = self.fence.next_seq();
        let address = self.fence.gpu_address();
        (self.funcs.emit_fence)(self, address, seq as u64, 0);
        seq
    }

    /// Releases the writeback slots; the VRAM range stays with the kernel floor.
    pub fn fini(&mut self, wb: &mut Writeback) {
        if self.ring_size == 0 {
            return;
        }

        for slot in [self.slots.rptr, self.slots.wptr, self.slots.fence, self.slots.trail_fence, self.slots.cond_exe] {
            wb.free(slot);
        }

        self.ready = false;
        self.ring_size = 0;
    }
}

/// amdgpu_ring_generic_pad_ib: pads with the given NOP until the length is a multiple of 8.
pub fn pad_ib_with(ib: &mut [u32], length: usize, nop: u32) -> usize {
    let mut length = length;

    while !length.is_multiple_of(8) && length < ib.len() {
        ib[length] = nop;
        length += 1;
    }

    length
}
