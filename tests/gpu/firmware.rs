//! Module: tests::gpu::firmware
//! Purpose: check that the versions Slate reads from the installed firmware files equal
//! what upstream amdgpu reports for every Navi 31 card it drives.
//! Created: 2026-12-09
//! Architecture: read-only hardware suite. It parses the decompressed blobs in
//! SLATE_XTX_FIRMWARE_DIR with firmware::catalog and reads the fw_version files amdgpu
//! exports in sysfs, so amdgpu stays bound and no GPU is touched. Selected with
//! test.sh gpu:firmware, which decompresses /lib/firmware/amdgpu into a temporary folder.

#[path = "../core/support/discovery_image.rs"]
mod discovery_image;

#[path = "../core/support/firmware_files.rs"]
mod firmware_files;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use firmware_files::FakeFirmware;
use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::device::identity::{PciIdentity, PCI_DEVICE_ID_NAVI31, PCI_VENDOR_ID_ATI};
use slate_xtx::firmware::catalog::{self, names, CatalogInput, Firmware};

const PCI_DEVICES: &str = "/sys/bus/pci/devices";

fn read_number(path: &Path) -> Option<u32> {
    let text = fs::read_to_string(path).ok()?;
    let text = text.trim();

    match text.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

fn navi31_cards() -> Vec<PathBuf> {
    fs::read_dir(PCI_DEVICES)
        .expect("sysfs PCI devices")
        .map(|entry| entry.unwrap().path())
        .filter(|device| {
            read_number(&device.join("vendor")) == Some(PCI_VENDOR_ID_ATI as u32)
                && read_number(&device.join("device")) == Some(PCI_DEVICE_ID_NAVI31 as u32)
        })
        .collect()
}

fn installed_files(directory: &str) -> HashMap<&'static str, Vec<u8>> {
    let all = [
        names::PSP_SOS,
        names::PSP_TA,
        names::GC_PFP,
        names::GC_ME,
        names::GC_MEC,
        names::GC_RLC,
        names::GC_IMU,
        names::GC_MES_SCHED,
        names::GC_MES_KIQ,
        names::SDMA,
        names::SMU,
        names::VCN,
        names::DMCUB,
    ];

    all.iter()
        .filter_map(|name| {
            let path = format!("{}/{}", directory, name.trim_start_matches("amdgpu/"));
            fs::read(path).ok().map(|bytes| (*name, bytes))
        })
        .collect()
}

#[test]
#[ignore]
fn file_versions_match_what_amdgpu_reports() {
    let directory = std::env::var("SLATE_XTX_FIRMWARE_DIR").expect("set SLATE_XTX_FIRMWARE_DIR");
    let cards = navi31_cards();
    assert!(!cards.is_empty(), "no Navi 31 card found");

    let mut map = IpMap::new();
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), 3, &[]);
    parse(&image, &mut map).unwrap();

    for card in cards {
        let revision = read_number(&card.join("revision")).unwrap_or(0) as u8;
        let identity = PciIdentity { vendor: PCI_VENDOR_ID_ATI, device: PCI_DEVICE_ID_NAVI31, revision };
        let mut bridge = FakeFirmware::new(installed_files(&directory));
        let mut firmware = Firmware::empty();
        catalog::load(&mut bridge, &CatalogInput { identity, ip_map: &map }, &mut firmware).expect("files parse");

        let versions = firmware.versions;
        let expected = [
            ("sos_fw_version", versions.sos),
            ("pfp_fw_version", versions.pfp),
            ("me_fw_version", versions.me),
            ("mec_fw_version", versions.mec),
            ("rlc_fw_version", versions.rlc),
            ("imu_fw_version", versions.imu),
            ("mes_fw_version", versions.mes),
            ("mes_kiq_fw_version", versions.mes_kiq),
            ("sdma_fw_version", versions.sdma),
            ("smc_fw_version", versions.smc),
            ("vcn_fw_version", versions.vcn),
            ("dmcub_fw_version", versions.dmcub),
            ("asd_fw_version", firmware.ta.asd.fw_version),
            ("ta_ras_fw_version", firmware.ta.ras.fw_version),
        ];

        for (file, ours) in expected {
            match read_number(&card.join("fw_version").join(file)) {
                Some(reported) => {
                    println!("{} {}: amdgpu {:#x}, Slate {:#x}", card.display(), file, reported, ours);
                    assert_eq!(reported, ours, "{} differs", file);
                }
                None => println!("{} {}: not reported by amdgpu", card.display(), file),
            }
        }
    }
}
