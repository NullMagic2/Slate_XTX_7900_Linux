//! Module: slate_xtx::reserve::floor
//! Purpose: the kernel VRAM floor: what firmware, the kernel ranges, the scanout
//! re-pin window and the page-table headroom take before any user allocation.
//! Created: 2026-12-09
//! Ported from: amdgpu_vram_mgr.c amdgpu_vram_mgr_reserve_range (ranges kept from
//! allocation) and AMDGPU_VM_RESERVED_VRAM, Linux 7.4-rc6; the scanout window has no
//! upstream equivalent. Architecture: probe sizes the floor from its KernelVram layout
//! once every block reserved its ranges; the memory manager keeps ordinary buffers out
//! of the window and the ledger counts the floor first.

use crate::error::{Error, Result};
use crate::memory::layout::KernelVram;
use crate::memory::vram::VM_RESERVED_VRAM;

/// Display pipes of DCN 3.2 on Navi 31; each may scan out one surface.
pub const DISPLAY_PIPES: u64 = 4;

/// Block size the window is aligned to (the VRAM manager's 2 MiB blocks).
pub const WINDOW_ALIGN: u64 = 2 << 20;

/// One 3840x2160 surface at 4 bytes per pixel, rounded up to the window alignment.
pub const SCANOUT_SURFACE_BYTES: u64 = (3840 * 2160 * 4u64).next_multiple_of(WINDOW_ALIGN);

/// The window is sized so every pipe can re-pin one 4K surface after a reset or when
/// user buffers fill VRAM (RS02).
pub const SCANOUT_WINDOW_BYTES: u64 = DISPLAY_PIPES * SCANOUT_SURFACE_BYTES;

/// The whole floor stays under 1/16 of VRAM; on a harvested SKU with less VRAM the
/// window shrinks first, down to one surface.
pub const FLOOR_MAX_DIVISOR: u64 = 16;

/// The kernel floor of one device, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelFloor {
    /// The VGA area at the bottom and the firmware region at the top.
    pub firmware: u64,
    /// GART table, PSP, TMR, rings, MQDs, IH, writeback and the IB pool.
    pub kernel_ranges: u64,
    /// [start, end) of the scanout re-pin window, byte offsets in VRAM.
    pub window_start: u64,
    pub window_end: u64,
    /// Headroom kept for page tables (VM_RESERVED_VRAM).
    pub headroom: u64,
    /// True when the window had to shrink to keep the floor under its cap.
    pub shrunk: bool,
}

impl KernelFloor {
    pub fn window(&self) -> u64 {
        self.window_end - self.window_start
    }

    /// The floor the ledger counts: everything user buffers can never have.
    pub fn total(&self) -> u64 {
        self.firmware + self.kernel_ranges + self.window() + self.headroom
    }

    /// Sizes the floor from the probe layout of vram_bytes of VRAM. The window sits
    /// just above the VGA area, below the kernel ranges, so it stays CPU visible.
    pub fn plan(layout: &KernelVram, vram_bytes: u64) -> Result<KernelFloor> {
        let [(_, bottom), (next, top), (firmware_start, end)] = layout.taken_ranges();
        let firmware = bottom + (end - firmware_start);
        let kernel_ranges = top - next;
        let fixed = firmware + kernel_ranges + VM_RESERVED_VRAM;
        let window_start = bottom.next_multiple_of(WINDOW_ALIGN);
        let cap = vram_bytes / FLOOR_MAX_DIVISOR;

        // Room the layout leaves between the VGA area and the kernel ranges.
        let room = next.saturating_sub(window_start) & !(WINDOW_ALIGN - 1);
        let wanted = SCANOUT_WINDOW_BYTES.min(cap.saturating_sub(fixed) & !(WINDOW_ALIGN - 1));
        let window = wanted.max(SCANOUT_SURFACE_BYTES);

        if window > room {
            return Err(Error::OutOfMemory);
        }

        Ok(KernelFloor {
            firmware,
            kernel_ranges,
            window_start,
            window_end: window_start + window,
            headroom: VM_RESERVED_VRAM,
            shrunk: window < SCANOUT_WINDOW_BYTES,
        })
    }
}
