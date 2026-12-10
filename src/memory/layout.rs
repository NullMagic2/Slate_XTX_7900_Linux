//! Module: slate_xtx::memory::layout
//! Purpose: the fixed VRAM layout at probe: regions firmware owns and kernel ranges.
//! Created: 2026-12-09
//! Ported from: amdgpu.h AMDGPU_VBIOS_VGA_ALLOCATION and amdgpu_discovery.h
//! DISCOVERY_TMR_OFFSET (the regions upstream keeps away from allocations), 7.4-rc6.
//! Architecture: gmc11 asks for its GART table and default page here. Ranges are taken
//! top-down from the end of CPU-visible VRAM, below what firmware reserves, so the CPU
//! can fill them through BAR 0 even when ReBAR is off.

use crate::error::{Error, Result};

/// VGA emulation (8 MiB) and the pre-OS framebuffer (1 MiB) at the start of VRAM.
pub const VBIOS_VGA_ALLOCATION: u64 = 9 * 1024 * 1024;

/// The discovery table and the firmware data around it at the top of VRAM.
pub const DISCOVERY_TMR_OFFSET: u64 = 64 << 10;

/// Kernel ranges are at least page aligned.
pub const KERNEL_RANGE_ALIGN: u64 = 4096;

/// Probe-time VRAM layout; offsets are bytes from the start of VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelVram {
    /// Lowest offset kernel ranges may use.
    bottom: u64,
    /// Next free offset, counting down; everything at or above it is taken.
    next: u64,
    /// Where kernel ranges started, and where the firmware region and the end of VRAM are.
    top: u64,
    firmware_start: u64,
    vram: u64,
}

impl KernelVram {
    /// Lays out VRAM of vram bytes with visible bytes reachable through BAR 0.
    /// firmware_top is the start of the region the VBIOS reserves at the top, if any.
    pub fn new(vram: u64, visible: u64, firmware_top: Option<u64>) -> Result<KernelVram> {
        let protected_top = vram.checked_sub(DISCOVERY_TMR_OFFSET).ok_or(Error::InvalidArgument)?;
        let top = firmware_top.unwrap_or(protected_top).min(protected_top).min(visible.min(vram));

        if top <= VBIOS_VGA_ALLOCATION {
            return Err(Error::OutOfMemory);
        }

        let firmware_start = firmware_top.unwrap_or(protected_top).min(protected_top);

        Ok(KernelVram { bottom: VBIOS_VGA_ALLOCATION, next: top, top, firmware_start, vram })
    }

    /// Reserves size bytes aligned to align (a power of two of at least a page).
    pub fn reserve(&mut self, size: u64, align: u64) -> Result<u64> {
        let align = align.max(KERNEL_RANGE_ALIGN);

        if !align.is_power_of_two() || size == 0 {
            return Err(Error::InvalidArgument);
        }

        let start = self.next.checked_sub(size).ok_or(Error::OutOfMemory)? & !(align - 1);

        if start < self.bottom {
            return Err(Error::OutOfMemory);
        }

        self.next = start;

        Ok(start)
    }

    /// Byte ranges buffers may never use: the VGA area, the kernel ranges taken so far and
    /// the firmware region at the top. The memory manager claims them when it starts.
    pub fn taken_ranges(&self) -> [(u64, u64); 3] {
        [(0, self.bottom), (self.next, self.top), (self.firmware_start, self.vram)]
    }

    /// Bytes still free for kernel ranges.
    pub fn free(&self) -> u64 {
        self.next - self.bottom
    }
}
