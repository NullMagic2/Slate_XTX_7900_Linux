//! Module: tests::core::support::discovery_image
//! Purpose: build IP discovery binaries for the unit suites, with valid checksums.
//! Created: 2026-12-09
//! Architecture: included by tests/core/discovery.rs and tests/core/device.rs with a
//! path attribute; reads tests/fixtures/discovery for the reference card's IP map.

#![allow(dead_code)]

use std::fs;
use std::path::Path;

use slate_xtx::device::discovery::{checksum, BINARY_SIGNATURE, DISCOVERY_TABLE_SIGNATURE, HARVEST_TABLE_SIGNATURE};

/// Byte offsets of the image this builder writes.
pub const IP_TABLE_OFFSET: usize = 80;
pub const IHDR_BYTES: usize = 80;
pub const DIE_OFFSET: usize = IP_TABLE_OFFSET + IHDR_BYTES;
const BINARY_HEADER_TABLES: usize = 12;
const TABLE_INFO_BYTES: usize = 8;
const HARVEST_TABLE_INDEX: usize = 2;
const HARVEST_SLOTS: usize = 32;
const IP_HEADER_BYTES: usize = 8;
const BASE_BYTES: usize = 4;

/// One row of the fixture: hw_id, instance, major, minor, revision, harvest nibble, bases.
#[derive(Clone, Debug)]
pub struct Row {
    pub hw_id: u16,
    pub instance: u8,
    pub major: u8,
    pub minor: u8,
    pub revision: u8,
    pub harvest: u8,
    pub bases: Vec<u32>,
}

/// Reads tests/fixtures/discovery/NAME.txt.
pub fn fixture(name: &str) -> Vec<Row> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/discovery").join(format!("{name}.txt"));
    let text = fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let number = |index: usize| -> u32 {
                let field = fields[index];
                match field.strip_prefix("0x") {
                    Some(hex) => u32::from_str_radix(hex, 16).unwrap(),
                    None => field.parse().unwrap(),
                }
            };

            Row {
                hw_id: number(0) as u16,
                instance: number(1) as u8,
                major: number(2) as u8,
                minor: number(3) as u8,
                revision: number(4) as u8,
                harvest: number(5) as u8,
                bases: fields
                    .get(6)
                    .map(|list| list.split(',').map(|base| u32::from_str_radix(&base[2..], 16).unwrap()).collect())
                    .unwrap_or_default(),
            }
        })
        .collect()
}

fn put16(image: &mut [u8], offset: usize, value: u16) {
    image[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put32(image: &mut [u8], offset: usize, value: u32) {
    image[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// The GC info table: table id 1, 12-byte header and 19 gc_info_v1_0 fields.
const GC_TABLE_INDEX: usize = 1;
const GC_TABLE_ID: u32 = 1;
const GC_INFO_BYTES: usize = 12 + 19 * 4;
/// gc_num_se 6, 4 + 0 WGPs per SA, 4 RBs per SE, 24 GL2C, 1536 GPRs, then the GS,
/// parameter cache, wave, scratch, LDS, SC, SA, packer and GL2A counts.
pub const NAVI31_GC_INFO: [u32; 19] = [6, 4, 0, 4, 24, 1536, 32, 32, 1792, 1024, 1, 32, 16, 32, 64, 2, 2, 2, 4];

/// Builds a version-1 binary with one die, the given IP table version and a harvest table.
pub fn build(rows: &[Row], table_version: u16, harvested: &[(u16, u8)]) -> Vec<u8> {
    let ip_bytes: usize = rows.iter().map(|row| IP_HEADER_BYTES + row.bases.len() * BASE_BYTES).sum();
    let table_end = DIE_OFFSET + 4 + ip_bytes;
    let harvest_offset = table_end;
    let gc_offset = harvest_offset + 8 + HARVEST_SLOTS * 4;
    let total = gc_offset + GC_INFO_BYTES;
    let mut image = vec![0u8; total];

    put32(&mut image, 0, BINARY_SIGNATURE);
    put16(&mut image, 4, 1);
    put16(&mut image, 10, total as u16);

    put32(&mut image, IP_TABLE_OFFSET, DISCOVERY_TABLE_SIGNATURE);
    put16(&mut image, IP_TABLE_OFFSET + 4, table_version);
    put16(&mut image, IP_TABLE_OFFSET + 6, (table_end - IP_TABLE_OFFSET) as u16);
    put16(&mut image, IP_TABLE_OFFSET + 12, 1);
    put16(&mut image, IP_TABLE_OFFSET + 14, 0);
    put16(&mut image, IP_TABLE_OFFSET + 16, DIE_OFFSET as u16);

    put16(&mut image, DIE_OFFSET, 0);
    put16(&mut image, DIE_OFFSET + 2, rows.len() as u16);

    let mut entry = DIE_OFFSET + 4;

    for row in rows {
        put16(&mut image, entry, row.hw_id);
        image[entry + 2] = row.instance;
        image[entry + 3] = row.bases.len() as u8;
        image[entry + 4] = row.major;
        image[entry + 5] = row.minor;
        image[entry + 6] = row.revision;
        image[entry + 7] = row.harvest;

        for (index, base) in row.bases.iter().enumerate() {
            put32(&mut image, entry + IP_HEADER_BYTES + index * BASE_BYTES, *base);
        }

        entry += IP_HEADER_BYTES + row.bases.len() * BASE_BYTES;
    }

    put32(&mut image, harvest_offset, HARVEST_TABLE_SIGNATURE);
    for (index, (hw_id, instance)) in harvested.iter().enumerate() {
        put16(&mut image, harvest_offset + 8 + index * 4, *hw_id);
        image[harvest_offset + 8 + index * 4 + 2] = *instance;
    }

    let ip_info = BINARY_HEADER_TABLES;
    put16(&mut image, ip_info, IP_TABLE_OFFSET as u16);
    put16(&mut image, ip_info + 4, (table_end - IP_TABLE_OFFSET) as u16);
    let table_sum = checksum(&image[IP_TABLE_OFFSET..table_end]);
    put16(&mut image, ip_info + 2, table_sum);

    let harvest_info = BINARY_HEADER_TABLES + HARVEST_TABLE_INDEX * TABLE_INFO_BYTES;
    put16(&mut image, harvest_info, harvest_offset as u16);

    // gc_info v1.0 with the Navi 31 shader array shape.
    put32(&mut image, gc_offset, GC_TABLE_ID);
    put16(&mut image, gc_offset + 4, 1);
    put16(&mut image, gc_offset + 6, 0);
    put32(&mut image, gc_offset + 8, GC_INFO_BYTES as u32);
    for (index, value) in NAVI31_GC_INFO.iter().enumerate() {
        put32(&mut image, gc_offset + 12 + index * 4, *value);
    }
    let gc_info = BINARY_HEADER_TABLES + GC_TABLE_INDEX * TABLE_INFO_BYTES;
    put16(&mut image, gc_info, gc_offset as u16);
    let gc_sum = checksum(&image[gc_offset..gc_offset + GC_INFO_BYTES]);
    put16(&mut image, gc_info + 2, gc_sum);

    reseal(&mut image);
    image
}

/// Recomputes the IP table checksum and then the binary checksum after an edit.
pub fn reseal_table(image: &mut [u8]) {
    let table_bytes = u16::from_le_bytes([image[IP_TABLE_OFFSET + 6], image[IP_TABLE_OFFSET + 7]]) as usize;
    let sum = checksum(&image[IP_TABLE_OFFSET..IP_TABLE_OFFSET + table_bytes]);
    put16(image, BINARY_HEADER_TABLES + 2, sum);
    reseal(image);
}

/// Recomputes the binary checksum after a test edits the image.
pub fn reseal(image: &mut [u8]) {
    let sum = checksum(&image[10..]);
    put16(image, 8, sum);
}
