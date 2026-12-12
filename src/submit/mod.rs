//! Module: slate_xtx::submit
//! Purpose: command submission: rings, fences, writeback slots, IBs, the scheduler,
//! contexts, BO lists and the CS parser.
//! Created: 2026-12-09
//! Ported from: amdgpu_ring.c, amdgpu_fence.c, amdgpu_ib.c and amdgpu_device.c wb, 7.4-rc6.
//! Architecture: engines (ip::gfx11, sdma6, mes11) describe their rings with RingFuncs
//! and the core here owns ring memory, write pointers and fence sequences. The graphics
//! ring can use the host pool. VRAM-backed queues use BAR 0.

pub mod bo_list;
pub mod copy;
pub mod cs;
pub mod ctx;
pub mod fence;
pub mod host;
pub mod ib;
pub mod irq;
pub mod ring;
pub mod sched;
pub mod state;
pub mod sync;
pub mod wb;

use crate::error::Result;
use crate::ip::Hardware;

/// Memory and doorbell access rings need, on top of register access.
pub trait GpuMemory {
    /// Reserves a fixed kernel range of CPU-visible VRAM; returns its VRAM offset.
    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64>;
    /// Reserve coherent system memory when available, falling back to kernel VRAM.
    /// Host offsets carry host::HOST_TAG. The bridge must publish aligned 64-bit
    /// writes in one store after preceding data, before the doorbell barrier.
    fn reserve_host(&mut self, size: u64, align: u64) -> Result<u64> {
        self.reserve_vram(size, align)
    }
    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()>;
    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()>;
    /// Writes count copies of a 64-bit value at a VRAM byte offset.
    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<()>;
    /// The GPU (MC) address of a VRAM offset: the framebuffer aperture start plus it.
    fn vram_gpu_address(&self, offset: u64) -> u64;
    /// Doorbell writes after a write barrier, so ring contents land first. The index
    /// counts dwords from the start of the doorbell BAR, as ring->doorbell_index does.
    fn write_doorbell32(&mut self, index: u32, value: u32) -> Result<()>;
    fn write_doorbell64(&mut self, index: u32, value: u64) -> Result<()>;
}

/// What ring callbacks reach: registers and GPU memory, as one object-safe trait.
pub trait RingHardware: Hardware + GpuMemory {}

impl<T: Hardware + GpuMemory> RingHardware for T {}

const DWORD_BYTES: u64 = 4;

/// Reads one dword of kernel VRAM.
pub fn read_vram32(mem: &mut (impl GpuMemory + ?Sized), offset: u64) -> Result<u32> {
    let mut bytes = [0u8; DWORD_BYTES as usize];
    mem.read_vram(offset, &mut bytes)?;

    Ok(u32::from_le_bytes(bytes))
}

/// Writes one dword of kernel VRAM.
pub fn write_vram32(mem: &mut (impl GpuMemory + ?Sized), offset: u64, value: u32) -> Result<()> {
    mem.write_vram(offset, &value.to_le_bytes())
}

/// Reads one 64-bit value of kernel VRAM.
pub fn read_vram64(mem: &mut (impl GpuMemory + ?Sized), offset: u64) -> Result<u64> {
    let mut bytes = [0u8; 8];
    mem.read_vram(offset, &mut bytes)?;

    Ok(u64::from_le_bytes(bytes))
}

/// Writes one 64-bit value of kernel VRAM.
pub fn write_vram64(mem: &mut (impl GpuMemory + ?Sized), offset: u64, value: u64) -> Result<()> {
    mem.write_vram(offset, &value.to_le_bytes())
}
