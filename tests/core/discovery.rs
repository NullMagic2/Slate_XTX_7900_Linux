//! Module: tests::core::discovery
//! Purpose: unit suite for the IP discovery parser and the Navi 31 ownership check.
//! Created: 2026-12-09
//! Architecture: builds discovery binaries from the reference card's sysfs map in
//! tests/fixtures/discovery; selected with test.sh core:unit discovery.

#[path = "support/discovery_image.rs"]
mod discovery_image;

#[path = "support/vram.rs"]
mod vram;

use discovery_image::{build, fixture, reseal, reseal_table, Row, DIE_OFFSET, IP_TABLE_OFFSET};
use slate_xtx::device::discovery::{
    parse, DiscoveryError, IpMap, IpVersion, GC_HWID, MAX_IP_ENTRIES, SDMA1_HWID, VCN_HWID,
};
use slate_xtx::device::discovery_read::{read_binary, ReadError, DISCOVERY_TMR_SIZE};
use slate_xtx::device::ownership::{check_ip_map, Claim, Refusal};
use vram::Vram;

const REFERENCE: &str = "navi31_sapphire_pulse";

/// IP table version without the per-IP harvest nibble, as GC 11 parts use.
const TABLE_VERSION_HARVEST_TABLE: u16 = 3;

/// IP table version that still carries the harvest nibble.
const TABLE_VERSION_HARVEST_NIBBLE: u16 = 2;

fn parsed(image: &[u8]) -> Result<IpMap, DiscoveryError> {
    let mut map = IpMap::new();
    parse(image, &mut map)?;

    Ok(map)
}

fn reference_rows() -> Vec<Row> {
    fixture(REFERENCE)
}

fn edit(rows: &mut [Row], hw_id: u16, instance: u8, change: impl Fn(&mut Row)) {
    let row = rows.iter_mut().find(|row| row.hw_id == hw_id && row.instance == instance).unwrap();
    change(row);
}

#[test]
fn reference_card_map_is_parsed_completely() {
    let rows = reference_rows();
    let map = parsed(&build(&rows, TABLE_VERSION_HARVEST_TABLE, &[])).unwrap();

    assert_eq!(map.entries().len(), rows.len());
    assert_eq!(map.find(GC_HWID, 0).unwrap().version, IpVersion { major: 11, minor: 0, revision: 0 });
    assert_eq!(map.find(VCN_HWID, 1).unwrap().version, IpVersion { major: 4, minor: 0, revision: 1 });
}

#[test]
fn reference_card_is_accepted() {
    let map = parsed(&build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[])).unwrap();

    assert_eq!(check_ip_map(&map), Claim::Accept);
}

#[test]
fn bad_signatures_and_checksums_are_rejected() {
    let good = build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[]);

    let mut image = good.clone();
    image[0] ^= 0xFF;
    assert_eq!(parsed(&image).unwrap_err(), DiscoveryError::BadBinarySignature);

    let mut image = good.clone();
    image[DIE_OFFSET + 8] ^= 0x01;
    assert_eq!(parsed(&image).unwrap_err(), DiscoveryError::BadBinaryChecksum);

    let mut image = good.clone();
    image[DIE_OFFSET + 8] ^= 0x01;
    reseal(&mut image);
    assert_eq!(parsed(&image).unwrap_err(), DiscoveryError::BadTableChecksum);

    let mut image = good;
    image[IP_TABLE_OFFSET] ^= 0xFF;
    reseal(&mut image);
    assert_eq!(parsed(&image).unwrap_err(), DiscoveryError::BadTableSignature);
}

#[test]
fn truncated_images_are_rejected_without_panicking() {
    let good = build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[]);

    for length in 0..good.len() {
        assert!(parsed(&good[..length]).is_err(), "length {length} accepted");
    }
}

#[test]
fn wrong_die_id_is_rejected() {
    let mut image = build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[]);
    image[DIE_OFFSET] = 1;
    reseal_table(&mut image);

    assert_eq!(parsed(&image).unwrap_err(), DiscoveryError::BadDieId);
}

#[test]
fn too_many_entries_are_rejected() {
    let rows: Vec<Row> = (0..=MAX_IP_ENTRIES)
        .map(|index| Row {
            hw_id: 1000,
            instance: index as u8,
            major: 1,
            minor: 0,
            revision: 0,
            harvest: 0,
            bases: vec![0x1000],
        })
        .collect();

    assert_eq!(parsed(&build(&rows, TABLE_VERSION_HARVEST_TABLE, &[])).unwrap_err(), DiscoveryError::TooManyEntries);
}

#[test]
fn harvested_second_vcn_is_still_accepted() {
    let map = parsed(&build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[(VCN_HWID, 1)])).unwrap();

    assert!(map.find(VCN_HWID, 1).unwrap().harvested);
    assert_eq!(check_ip_map(&map), Claim::Accept);
}

#[test]
fn harvested_sdma_engine_is_refused() {
    let map = parsed(&build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[(SDMA1_HWID, 0)])).unwrap();

    assert_eq!(check_ip_map(&map), Claim::Refuse(Refusal::MissingIp(SDMA1_HWID)));
}

#[test]
fn harvest_nibble_counts_only_on_old_table_versions() {
    let mut rows = reference_rows();
    edit(&mut rows, SDMA1_HWID, 0, |row| row.harvest = 1);

    let old = parsed(&build(&rows, TABLE_VERSION_HARVEST_NIBBLE, &[])).unwrap();
    assert_eq!(check_ip_map(&old), Claim::Refuse(Refusal::MissingIp(SDMA1_HWID)));

    let new = parsed(&build(&rows, TABLE_VERSION_HARVEST_TABLE, &[])).unwrap();
    assert_eq!(check_ip_map(&new), Claim::Accept);
}

#[test]
fn other_gc_versions_are_refused() {
    let mut rows = reference_rows();
    edit(&mut rows, GC_HWID, 0, |row| row.revision = 1);

    let map = parsed(&build(&rows, TABLE_VERSION_HARVEST_TABLE, &[])).unwrap();
    let phoenix_gc = IpVersion { major: 11, minor: 0, revision: 1 };

    assert_eq!(check_ip_map(&map), Claim::Refuse(Refusal::WrongVersion(GC_HWID, 0, phoenix_gc)));
}

#[test]
fn second_instance_with_other_minor_version_is_refused() {
    let mut rows = reference_rows();
    edit(&mut rows, VCN_HWID, 1, |row| row.minor = 1);

    let map = parsed(&build(&rows, TABLE_VERSION_HARVEST_TABLE, &[])).unwrap();
    let wrong = IpVersion { major: 4, minor: 1, revision: 1 };

    assert_eq!(check_ip_map(&map), Claim::Refuse(Refusal::WrongVersion(VCN_HWID, 1, wrong)));
}

#[test]
fn binary_is_read_from_the_top_of_vram_and_parses() {
    let image = build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[]);
    let mut vram = Vram::with_discovery(&image);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];

    read_binary(&mut vram, &mut buffer).unwrap();

    assert_eq!(&buffer[..image.len()], &image[..]);
    assert_eq!(vram.registers_only_reads, 0, "every MM_DATA read must select VRAM");
    assert_eq!(vram.index_high_writes, 1, "MM_INDEX_HI is written only when it changes");
    assert_eq!(check_ip_map(&parsed(&buffer).unwrap()), Claim::Accept);
}

#[test]
fn missing_or_dead_vram_size_is_refused() {
    let image = build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[]);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];

    for memsize in [0, u32::MAX] {
        let mut vram = Vram::with_discovery(&image);
        vram.memsize_mib = memsize;

        assert_eq!(read_binary(&mut vram, &mut buffer).unwrap_err(), ReadError::NoVramSize);
    }
}

#[test]
fn wrong_buffer_size_is_refused() {
    let mut vram = Vram::with_discovery(&[]);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE - 4];

    assert_eq!(read_binary(&mut vram, &mut buffer).unwrap_err(), ReadError::BadBuffer);
}

#[test]
fn empty_vram_window_without_scratch_location_is_not_found() {
    let mut vram = Vram::with_discovery(&[]);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];

    assert_eq!(read_binary(&mut vram, &mut buffer).unwrap_err(), ReadError::NotFound);
}

/// Address firmware might report for a relocated table, above 4 GiB to exercise MM_INDEX_HI.
const RELOCATED_TABLE_ADDRESS: u64 = 0x2_4000_0000;

#[test]
fn table_reported_in_scratch_registers_is_used() {
    let image = build(&reference_rows(), TABLE_VERSION_HARVEST_TABLE, &[]);
    let mut vram = Vram::with_discovery(&image);
    vram.relocate(RELOCATED_TABLE_ADDRESS, DISCOVERY_TMR_SIZE as u32);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];

    read_binary(&mut vram, &mut buffer).unwrap();

    assert_eq!(check_ip_map(&parsed(&buffer).unwrap()), Claim::Accept);
}

#[test]
fn base_addresses_are_kept_per_instance() {
    let rows = reference_rows();
    let map = parsed(&build(&rows, TABLE_VERSION_HARVEST_TABLE, &[])).unwrap();

    for row in &rows {
        let entry = map.find(row.hw_id, row.instance).unwrap();
        let kept: Vec<u32> = (0..entry.base_count as usize).map(|index| entry.base(index).unwrap()).collect();
        assert_eq!(kept, row.bases, "hw_id {} instance {}", row.hw_id, row.instance);
    }
}
