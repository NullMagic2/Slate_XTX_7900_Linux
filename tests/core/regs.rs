//! Module: tests::core::regs
//! Purpose: unit suite for register resolution, and the check that hand-written early
//! register offsets equal the generated tables.
//! Created: 2026-12-09
//! Architecture: resolves generated src/regs constants with the reference card's real
//! base addresses (tests/fixtures/discovery); selected with test.sh core:unit regs.

#[path = "support/discovery_image.rs"]
mod discovery_image;

use slate_xtx::device::discovery::{parse, IpMap, GC_HWID, NBIF_HWID};
use slate_xtx::device::discovery_read::{
    MM_DATA, MM_DRIVER_SCRATCH_0, MM_DRIVER_SCRATCH_1, MM_DRIVER_SCRATCH_2, MM_INDEX, MM_INDEX_HI, MM_INDEX_HI_SHIFT,
    MM_INDEX_VRAM_APERTURE, MM_RCC_CONFIG_MEMSIZE,
};
use slate_xtx::regs::nbio_4_3_0::{self, bif_bx_pf0_mm_index};
use slate_xtx::regs::{gc_11_0_0, resolve, Field, Reg, ResolveError};

/// IP table version the reference image is built with.
const TABLE_VERSION: u16 = 3;

fn reference_map() -> IpMap {
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), TABLE_VERSION, &[]);
    let mut map = IpMap::new();
    parse(&image, &mut map).unwrap();

    map
}

fn absolute(map: &IpMap, reg: Reg) -> u32 {
    resolve(map, reg, 0).unwrap()
}

#[test]
fn hand_written_discovery_offsets_match_generated_tables() {
    let map = reference_map();
    let pairs = [
        ("RCC_CONFIG_MEMSIZE", MM_RCC_CONFIG_MEMSIZE, nbio_4_3_0::RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE),
        ("MM_INDEX", MM_INDEX, nbio_4_3_0::BIF_BX_PF0_MM_INDEX),
        ("MM_DATA", MM_DATA, nbio_4_3_0::BIF_BX_PF0_MM_DATA),
        ("MM_INDEX_HI", MM_INDEX_HI, nbio_4_3_0::BIF_BX_PF0_MM_INDEX_HI),
        ("DRIVER_SCRATCH_0", MM_DRIVER_SCRATCH_0, nbio_4_3_0::BIF_BX0_DRIVER_SCRATCH_0),
        ("DRIVER_SCRATCH_1", MM_DRIVER_SCRATCH_1, nbio_4_3_0::BIF_BX0_DRIVER_SCRATCH_1),
        ("DRIVER_SCRATCH_2", MM_DRIVER_SCRATCH_2, nbio_4_3_0::BIF_BX0_DRIVER_SCRATCH_2),
    ];

    for (name, hand_written, generated) in pairs {
        assert_eq!(generated.hw_id, NBIF_HWID, "{name} is not an NBIF register");
        assert_eq!(absolute(&map, generated), hand_written, "{name} differs from nbio_4_3_0");
    }
}

#[test]
fn mm_index_bits_match_generated_fields() {
    assert_eq!(MM_INDEX_VRAM_APERTURE, bif_bx_pf0_mm_index::MM_APER.mask);
    assert_eq!(MM_INDEX_HI_SHIFT, bif_bx_pf0_mm_index::MM_APER.shift);
    assert_eq!(bif_bx_pf0_mm_index::MM_OFFSET.mask, MM_INDEX_VRAM_APERTURE - 1);
}

#[test]
fn registers_resolve_through_their_own_ip_base() {
    let map = reference_map();
    let gc_base_0 = map.find(GC_HWID, 0).unwrap().base(0).unwrap();

    assert_eq!(absolute(&map, gc_11_0_0::GRBM_STATUS), gc_base_0 + gc_11_0_0::GRBM_STATUS.offset);
}

#[test]
fn missing_ip_or_base_is_an_error() {
    let map = reference_map();
    let absent_instance = 7;
    let beyond_bases = Reg::new(GC_HWID, 0, 7);

    assert_eq!(
        resolve(&map, gc_11_0_0::GRBM_STATUS, absent_instance),
        Err(ResolveError::MissingIp(GC_HWID, absent_instance))
    );
    assert_eq!(resolve(&map, beyond_bases, 0), Err(ResolveError::MissingBase(GC_HWID, 0, 7)));
}

#[test]
fn fields_extract_and_insert_values() {
    let field = Field::new(4, 0x0000_0FF0);

    assert_eq!(field.get(0x1234_5678), 0x67);
    assert_eq!(field.set(0xFFFF_FFFF, 0x12), 0xFFFF_F12F);
}
