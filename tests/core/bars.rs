//! Module: tests::core::bars
//! Purpose: unit suite for the VRAM BAR resize decision.
//! Created: 2026-12-09
//! Architecture: exercises device::bars::plan_vram_bar_resize with the reference card's
//! sizes; selected with test.sh core:unit bars.

use slate_xtx::device::bars::{plan_vram_bar_resize, rebar_index_bytes, rebar_index_for, vram_bytes, VramBarFacts};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// RCC_CONFIG_MEMSIZE of the reference 24 GiB card.
const REFERENCE_MEMSIZE_MIB: u32 = 24 * 1024;

/// ReBAR sizes 1 MiB to 32 GiB, as Navi 31 advertises.
const NAVI31_SIZES: u64 = 0xFFFF;

fn facts(length: u64, possible_sizes: u64, root_window_above_4g: bool) -> VramBarFacts {
    VramBarFacts { length, possible_sizes, root_window_above_4g }
}

#[test]
fn size_index_rounds_up_like_the_kernel() {
    assert_eq!(rebar_index_for(MIB), 0);
    assert_eq!(rebar_index_for(256 * MIB), 8);
    assert_eq!(rebar_index_for(24 * GIB), 15);
    assert_eq!(rebar_index_for(1), 0);
    assert_eq!(rebar_index_bytes(15), 32 * GIB);
}

#[test]
fn large_bar_from_firmware_is_kept() {
    let vram = vram_bytes(REFERENCE_MEMSIZE_MIB);

    assert_eq!(plan_vram_bar_resize(vram, &facts(32 * GIB, NAVI31_SIZES, true)), None);
}

#[test]
fn small_bar_grows_to_cover_vram() {
    let vram = vram_bytes(REFERENCE_MEMSIZE_MIB);

    assert_eq!(plan_vram_bar_resize(vram, &facts(256 * MIB, NAVI31_SIZES, true)), Some(15));
}

#[test]
fn resize_is_capped_at_the_largest_supported_size() {
    let vram = vram_bytes(REFERENCE_MEMSIZE_MIB);
    let up_to_8_gib = (1 << 14) - 1;

    assert_eq!(plan_vram_bar_resize(vram, &facts(256 * MIB, up_to_8_gib, true)), Some(13));
}

#[test]
fn no_resize_without_a_window_above_4_gib_or_rebar_support() {
    let vram = vram_bytes(REFERENCE_MEMSIZE_MIB);

    assert_eq!(plan_vram_bar_resize(vram, &facts(256 * MIB, NAVI31_SIZES, false)), None);
    assert_eq!(plan_vram_bar_resize(vram, &facts(256 * MIB, 0, true)), None);
}

#[test]
fn no_resize_when_the_largest_size_is_not_bigger() {
    let vram = vram_bytes(REFERENCE_MEMSIZE_MIB);
    let only_256_mib = 1 << 8;

    assert_eq!(plan_vram_bar_resize(vram, &facts(256 * MIB, only_256_mib, true)), None);
}
