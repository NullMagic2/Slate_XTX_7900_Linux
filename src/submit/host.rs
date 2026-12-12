//! Module: slate_xtx::submit::host
//! Purpose: the kernel's system-memory pool: what the CPU reads back from the GPU
//! (writeback slots, the IH rings) lives in RAM the GART maps, not in VRAM.
//! Created: 2026-12-11
//! Ported from: amdgpu_device_wb_init and amdgpu_ih_ring_init, which place both in
//! GTT (amdgpu_bo_create_kernel with AMDGPU_GEM_DOMAIN_GTT), Linux 7.4-rc6.
//! Architecture: one coherent DMA buffer GMC maps at the top of the GART. Ranges come
//! from a bump allocator and never go back; their offsets carry HOST_TAG, so the
//! GpuMemory read, write and address calls of the hardware views reach either kind of
//! kernel memory through the same offset.

use crate::error::{Error, Result};
use crate::owners::objects::{DmaBuffer, ObjectBridge};

/// Marks a kernel memory offset as one into the host pool. VRAM offsets stay far below.
pub const HOST_TAG: u64 = 1 << 62;
/// The writeback page (32 KiB), two 256 KiB IH rings and the 16 KiB soft ring fit twice.
pub const HOST_POOL_BYTES: u64 = 1 << 20;
const FILL_CHUNK_WORDS: usize = 64;

/// The pool offset a tagged kernel memory offset names, if it is one.
pub const fn host_offset(offset: u64) -> Option<u64> {
    if offset & HOST_TAG != 0 {
        Some(offset & !HOST_TAG)
    } else {
        None
    }
}

/// The pool and how much of it is taken.
#[derive(Debug)]
pub struct HostPool {
    buffer: DmaBuffer,
    next: u64,
}

impl HostPool {
    pub fn alloc<B: ObjectBridge>(bridge: &mut B) -> Result<HostPool> {
        Ok(HostPool { buffer: DmaBuffer::alloc(bridge, HOST_POOL_BYTES)?, next: 0 })
    }

    /// Device-visible address of the first byte, for the GART entries.
    pub fn bus_address(&self) -> u64 {
        self.buffer.bus_address()
    }

    /// Takes a zeroed range; returns its tagged offset. align is a power of two.
    pub fn reserve(&mut self, size: u64, align: u64) -> Result<u64> {
        let start = self.next.next_multiple_of(align.max(1));
        let end = start.checked_add(size).filter(|end| *end <= self.buffer.size()).ok_or(Error::OutOfMemory)?;
        self.next = end;

        Ok(HOST_TAG | start)
    }

    /// What reads and writes need, for hardware views that cannot borrow the pool.
    pub fn view(&self, gpu_base: u64) -> HostView {
        HostView { handle: self.buffer.handle(), size: self.buffer.size(), gpu_base }
    }
}

/// Access to the pool's memory by pool offset.
#[derive(Clone, Copy, Debug)]
pub struct HostView {
    handle: u64,
    size: u64,
    gpu_base: u64,
}

impl HostView {
    fn check(&self, offset: u64, length: u64) -> Result<()> {
        match offset.checked_add(length) {
            Some(end) if end <= self.size => Ok(()),
            _ => Err(Error::InvalidArgument),
        }
    }

    pub fn read<B: ObjectBridge>(&self, bridge: &mut B, offset: u64, bytes: &mut [u8]) -> Result<()> {
        self.check(offset, bytes.len() as u64)?;
        bridge.read_dma_buffer(self.handle, offset, bytes)
    }

    pub fn write<B: ObjectBridge>(&self, bridge: &mut B, offset: u64, bytes: &[u8]) -> Result<()> {
        self.check(offset, bytes.len() as u64)?;
        bridge.write_dma_buffer(self.handle, offset, bytes)
    }

    pub fn fill64<B: ObjectBridge>(&self, bridge: &mut B, offset: u64, value: u64, count: u64) -> Result<()> {
        self.check(offset, count.checked_mul(8).ok_or(Error::InvalidArgument)?)?;

        let mut chunk = [0u8; FILL_CHUNK_WORDS * 8];
        for (word, _) in chunk.as_chunks_mut::<8>().0.iter_mut().zip(0..FILL_CHUNK_WORDS) {
            *word = value.to_le_bytes();
        }

        let mut done = 0;
        while done < count {
            let words = (count - done).min(FILL_CHUNK_WORDS as u64);
            bridge.write_dma_buffer(self.handle, offset + done * 8, &chunk[..words as usize * 8])?;
            done += words;
        }

        Ok(())
    }

    /// The GPU (GART) address of a pool offset.
    pub fn gpu_address(&self, offset: u64) -> u64 {
        self.gpu_base + offset
    }
}
