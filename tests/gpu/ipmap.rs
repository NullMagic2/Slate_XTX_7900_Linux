//! Module: tests::gpu::ipmap
//! Purpose: check the ownership rule against every installed Navi 31 card's real IP map.
//! Created: 2026-12-09
//! Architecture: read-only hardware suite. It reads the ip_discovery tree that upstream
//! amdgpu exports in sysfs, so it runs while amdgpu owns the card and never binds,
//! unbinds or touches any GPU. Selected with test.sh gpu:ipmap.

use std::fs;
use std::path::{Path, PathBuf};

use slate_xtx::device::discovery::{IpEntry, IpMap, IpVersion, MAX_BASE_ADDRESSES};
use slate_xtx::device::identity::{PCI_DEVICE_ID_NAVI31, PCI_VENDOR_ID_ATI};
use slate_xtx::device::ownership::{check_ip_map, Claim};

const PCI_DEVICES: &str = "/sys/bus/pci/devices";
const DIE_ZERO: &str = "ip_discovery/die/0";

fn read_number(path: &Path) -> u32 {
    let text = fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let text = text.trim();

    match text.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).unwrap(),
        None => text.parse().unwrap(),
    }
}

fn navi31_cards() -> Vec<PathBuf> {
    let mut cards = Vec::new();

    for entry in fs::read_dir(PCI_DEVICES).expect("sysfs PCI devices") {
        let device = entry.unwrap().path();
        let vendor = read_number(&device.join("vendor"));
        let id = read_number(&device.join("device"));

        if vendor == PCI_VENDOR_ID_ATI as u32 && id == PCI_DEVICE_ID_NAVI31 as u32 {
            cards.push(device);
        }
    }

    cards
}

/// Numeric subdirectories: hardware ids under die 0, instances under a hardware id.
fn numbered(directory: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.file_name().unwrap().to_string_lossy().parse::<u32>().is_ok())
        .collect();

    paths.sort();
    paths
}

fn sysfs_map(card: &Path) -> IpMap {
    let die = card.join(DIE_ZERO);
    let mut map = IpMap::new();

    for hardware in numbered(&die) {
        for instance in numbered(&hardware) {
            let text = fs::read_to_string(instance.join("base_addr")).unwrap();
            let listed: Vec<u32> = text
                .split_whitespace()
                .map(|base| u32::from_str_radix(base.trim_start_matches("0x"), 16).unwrap())
                .collect();
            let mut bases = [0u32; MAX_BASE_ADDRESSES];
            bases[..listed.len()].copy_from_slice(&listed);

            map.push(IpEntry {
                hw_id: read_number(&instance.join("hw_id")) as u16,
                instance: read_number(&instance.join("num_instance")) as u8,
                version: IpVersion {
                    major: read_number(&instance.join("major")) as u8,
                    minor: read_number(&instance.join("minor")) as u8,
                    revision: read_number(&instance.join("revision")) as u8,
                },
                harvested: read_number(&instance.join("harvest")) != 0,
                bases,
                base_count: listed.len() as u8,
            })
            .unwrap();
        }
    }

    map
}

#[test]
#[ignore = "reads real hardware state; run with test.sh gpu:ipmap"]
fn every_navi31_card_passes_the_ownership_check() {
    let cards = navi31_cards();
    assert!(!cards.is_empty(), "no 1002:744c device found");

    for card in cards {
        if !card.join(DIE_ZERO).is_dir() {
            panic!("{}: no ip_discovery tree; amdgpu must own the card for this suite", card.display());
        }

        let map = sysfs_map(&card);
        println!("{}: {} IP instances", card.display(), map.entries().len());
        assert_eq!(check_ip_map(&map), Claim::Accept, "{}", card.display());
    }
}
