//! Module: slate_xtx::device::bars
//! Purpose: PCI BAR layout of Navi 31 and the decision to resize the VRAM BAR.
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_device_resize_fb_bar and include/linux/pci.h
//! pci_rebar_bytes_to_size, Linux 7.4-rc6.
//! Architecture: device::probe asks the bridge for plain facts about BAR 0 (its length,
//! the resizable sizes, whether the root bus has a 64-bit window) and this module
//! decides whether to resize; the bridge then performs the resize it is told to.

/// BAR 0 is the CPU-visible VRAM aperture, BAR 2 the doorbells, BAR 5 the registers.
pub const VRAM_BAR_INDEX: u32 = 0;
pub const DOORBELL_BAR_INDEX: u32 = 2;
pub const REGISTER_BAR_INDEX: u32 = 5;

/// Resizable BAR size index 0 means 1 MiB; each step doubles it (PCIe ReBAR encoding).
pub const REBAR_SIZE_INDEX_BASE_SHIFT: u32 = 20;

/// RCC_CONFIG_MEMSIZE counts MiB.
pub const MEMSIZE_UNIT_SHIFT: u32 = 20;

/// What the bridge reports about the VRAM BAR before any resize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBarFacts {
    /// Current length of BAR 0 in bytes.
    pub length: u64,
    /// Bit n set when the device supports a BAR 0 of 1 MiB shifted left by n.
    pub possible_sizes: u64,
    /// True when the root bus has a memory window above 4 GiB to place a large BAR in.
    pub root_window_above_4g: bool,
}

/// VRAM size in bytes from the RCC_CONFIG_MEMSIZE value.
pub const fn vram_bytes(memsize_mib: u32) -> u64 {
    (memsize_mib as u64) << MEMSIZE_UNIT_SHIFT
}

/// Byte size of a resizable BAR size index.
pub const fn rebar_index_bytes(index: u32) -> u64 {
    1u64 << (index + REBAR_SIZE_INDEX_BASE_SHIFT)
}

/// The smallest ReBAR size index whose BAR covers bytes, like pci_rebar_bytes_to_size.
pub fn rebar_index_for(bytes: u64) -> u32 {
    let rounded = bytes.max(1).next_power_of_two();

    rounded.ilog2().max(REBAR_SIZE_INDEX_BASE_SHIFT) - REBAR_SIZE_INDEX_BASE_SHIFT
}

/// Returns the size index to resize BAR 0 to, or None to keep it, following upstream:
/// keep a BAR that already covers VRAM, keep it without a root window above 4 GiB, and
/// never ask for more than the device supports.
pub fn plan_vram_bar_resize(vram: u64, facts: &VramBarFacts) -> Option<u32> {
    if vram == 0 || facts.length >= vram || !facts.root_window_above_4g || facts.possible_sizes == 0 {
        return None;
    }

    let largest_supported = u64::BITS - 1 - facts.possible_sizes.leading_zeros();
    let index = rebar_index_for(vram).min(largest_supported);

    if rebar_index_bytes(index) <= facts.length {
        return None;
    }

    Some(index)
}
