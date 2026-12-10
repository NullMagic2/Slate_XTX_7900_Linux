//! Module: slate_xtx::display::pool
//! Purpose: the display's GPU memory: one fixed kernel VRAM range, carved into the
//! DMUB windows and the buffers DC asks for (watermark tables, SubVP and cursor data).
//! Created: 2026-12-09
//! Ported from: amdgpu_dm_services.c dm_allocate_gpu_mem and dm_free_gpu_mem, and the
//! dmub_bo of amdgpu_dm_dmub.c dm_dmub_sw_init, Linux 7.4-rc6.
//! Architecture: display::Display reserves the range at sw_init; kernel/display.rs keeps
//! one pool per device and serves the DM's allocation callbacks from it. Upstream makes a
//! kernel BO per request; one range keeps the display inside the kernel VRAM floor.

use crate::error::{Error, Result};

/// Bytes the display reserves: DMUB windows (about 2 MiB with the VBIOS copy) plus DC's
/// own requests, with room for the largest SubVP and cursor offload buffers.
pub const DISPLAY_POOL_BYTES: u64 = 16 << 20;

/// Allocation granule and minimum alignment, one GPU page.
pub const POOL_GRANULE: u64 = 4096;

/// Most live allocations: DMUB takes one, DC a handful per pipe.
pub const MAX_POOL_ALLOCATIONS: usize = 64;

/// One allocation: byte offset inside the pool and length in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extent {
    pub offset: u64,
    pub bytes: u64,
}

/// First-fit allocator over [0, size); extents are kept sorted by offset.
#[derive(Clone, Copy, Debug)]
pub struct GpuPool {
    size: u64,
    extents: [Extent; MAX_POOL_ALLOCATIONS],
    count: usize,
    peak_bytes: u64,
}

impl GpuPool {
    /// A pool with no memory, usable in a static until the display reserves its range.
    pub const EMPTY: GpuPool =
        GpuPool { size: 0, extents: [Extent { offset: 0, bytes: 0 }; MAX_POOL_ALLOCATIONS], count: 0, peak_bytes: 0 };

    /// A pool over size bytes, all free.
    pub fn new(size: u64) -> GpuPool {
        GpuPool { size, ..GpuPool::EMPTY }
    }

    /// Total bytes the pool covers.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Bytes handed out and not freed.
    pub fn used_bytes(&self) -> u64 {
        self.extents[..self.count].iter().map(|extent| extent.bytes).sum()
    }

    /// Most bytes ever in use at once.
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes
    }

    /// Live allocations.
    pub fn live(&self) -> usize {
        self.count
    }

    /// Allocates bytes at a power-of-two alignment of at least one page; returns the offset.
    pub fn alloc(&mut self, bytes: u64, align: u64) -> Result<u64> {
        if bytes == 0 || (align != 0 && !align.is_power_of_two()) {
            return Err(Error::InvalidArgument);
        }

        if self.count == MAX_POOL_ALLOCATIONS {
            return Err(Error::OutOfMemory);
        }

        let align = align.max(POOL_GRANULE);
        let bytes = bytes.checked_next_multiple_of(POOL_GRANULE).ok_or(Error::InvalidArgument)?;
        let mut cursor = 0u64;
        let mut slot = self.count;

        for (index, extent) in self.extents[..self.count].iter().enumerate() {
            let start = cursor.next_multiple_of(align);

            if start + bytes <= extent.offset {
                slot = index;
                cursor = start;
                break;
            }

            cursor = extent.offset + extent.bytes;
        }

        if slot == self.count {
            cursor = cursor.next_multiple_of(align);
        }

        if cursor + bytes > self.size {
            return Err(Error::OutOfMemory);
        }

        self.extents.copy_within(slot..self.count, slot + 1);
        self.extents[slot] = Extent { offset: cursor, bytes };
        self.count += 1;
        self.peak_bytes = self.peak_bytes.max(self.used_bytes());

        Ok(cursor)
    }

    /// Frees the allocation that starts at offset; an unknown offset is refused.
    pub fn free(&mut self, offset: u64) -> Result<()> {
        let index =
            self.extents[..self.count].iter().position(|extent| extent.offset == offset).ok_or(Error::NoEntry)?;

        self.extents.copy_within(index + 1..self.count, index);
        self.count -= 1;

        Ok(())
    }

    /// Forgets every allocation, as after the display manager is torn down.
    pub fn clear(&mut self) {
        self.count = 0;
    }
}
