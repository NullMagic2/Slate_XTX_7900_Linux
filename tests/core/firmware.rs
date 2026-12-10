//! Module: tests::core::firmware
//! Purpose: unit suite for firmware headers, the Navi 31 catalog, the ucode table and the
//! version gates, plus an optional check of the real files on disk.
//! Created: 2026-12-09
//! Architecture: runs firmware::catalog against synthetic files from support and, when
//! SLATE_XTX_FIRMWARE_DIR names a directory of decompressed amdgpu blobs, against them;
//! selected with test.sh core:unit firmware (or firmware:files for the real blobs).

#[path = "support/discovery_image.rs"]
mod discovery_image;

#[path = "support/firmware_files.rs"]
mod firmware_files;

use firmware_files::*;
use slate_xtx::device::discovery::{parse, IpMap, VCN_HWID};
use slate_xtx::device::identity::PciIdentity;
use slate_xtx::error::Error;
use slate_xtx::firmware::catalog::{self, names, CatalogInput, FailureReason, Firmware};
use slate_xtx::firmware::gates::{self, GateId, GateInputs, GateState, GATES};
use slate_xtx::firmware::header::{crc32, CommonHeader, HeaderError, Section, SliceSource};
use slate_xtx::firmware::ucode::{fw_type, BlobId, UcodeId, UcodeTable, BLOB_IDS, UCODE_ALIGN, UCODE_IDS};

const NAVI31: PciIdentity = PciIdentity { vendor: 0x1002, device: 0x744C, revision: 0xC8 };

fn reference_map() -> IpMap {
    let mut map = IpMap::new();
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), 3, &[]);
    parse(&image, &mut map).expect("reference discovery map");
    map
}

fn load(
    files: std::collections::HashMap<&'static str, Vec<u8>>,
) -> (Result<(), catalog::FirmwareFailure>, Firmware, FakeFirmware) {
    let map = reference_map();
    let mut bridge = FakeFirmware::new(files);
    let mut firmware = Firmware::empty();
    let input = CatalogInput { identity: NAVI31, ip_map: &map };
    let result = catalog::load(&mut bridge, &input, &mut firmware);

    (result, firmware, bridge)
}

#[test]
fn common_header_accepts_a_consistent_file() {
    let bytes = vcn();
    let header = CommonHeader::read(&mut SliceSource(&bytes)).expect("valid header");

    assert_eq!(header.file_size, bytes.len() as u64);
    assert_eq!(header.ucode_version, VCN_VERSION);
    assert_eq!(header.payload().unwrap(), Section { offset: UCODE_ARRAY_OFFSET as u64, size: 395_408 });
}

#[test]
fn truncated_or_resized_files_are_refused() {
    let bytes = vcn();

    assert_eq!(CommonHeader::read(&mut SliceSource(&bytes[..16])), Err(HeaderError::Truncated));
    assert!(matches!(
        CommonHeader::read(&mut SliceSource(&bytes[..bytes.len() - 4])),
        Err(HeaderError::SizeMismatch { .. })
    ));
}

#[test]
fn payload_past_the_end_is_refused() {
    let mut bytes = vcn();
    let too_big = bytes.len() as u32;
    bytes[20..24].copy_from_slice(&too_big.to_le_bytes());

    assert!(matches!(CommonHeader::read(&mut SliceSource(&bytes)), Err(HeaderError::RangeOutsideFile { .. })));
}

#[test]
fn header_size_outside_the_file_is_refused() {
    let mut bytes = vcn();
    bytes[4..8].copy_from_slice(&8u32.to_le_bytes());

    assert_eq!(CommonHeader::read(&mut SliceSource(&bytes)), Err(HeaderError::BadHeaderSize(8)));
}

#[test]
fn crc32_matches_the_reference_check_value() {
    // The CRC-32 check value of "123456789" is 0xCBF43926.
    let bytes = b"123456789";
    let section = Section { offset: 0, size: bytes.len() as u32 };

    assert_eq!(crc32(&mut SliceSource(bytes), section), Ok(0xCBF4_3926));
}

#[test]
fn catalog_requests_every_file_in_upstream_order() {
    let (result, _, bridge) = load(navi31_files());

    assert_eq!(result, Ok(()));
    assert_eq!(
        bridge.requested(),
        [
            names::PSP_SOS,
            names::PSP_TA,
            names::SMU,
            names::DMCUB,
            names::GC_PFP,
            names::GC_ME,
            names::GC_RLC,
            names::GC_MEC,
            names::GC_IMU,
            names::SDMA,
            names::GC_MES_SCHED,
            names::GC_MES_KIQ,
            names::VCN,
        ]
    );
}

#[test]
fn catalog_fills_the_ucode_table_like_upstream() {
    let (result, firmware, _) = load(navi31_files());
    result.expect("catalog");
    let table = &firmware.ucode;

    let section = |id| table.get(id).map(|entry| entry.section);
    assert_eq!(section(UcodeId::CpRs64Pfp), Some(Section { offset: 0x100, size: 0x169a0 }));
    assert_eq!(section(UcodeId::CpRs64PfpP0Stack), Some(Section { offset: 0x100 + 0x169a0, size: 0x22000 }));
    assert_eq!(section(UcodeId::CpRs64MecP3Stack).map(|section| section.size), Some(0x22000));
    assert_eq!(section(UcodeId::CpRs64MecP4Stack), None);
    assert_eq!(section(UcodeId::SdmaUcodeTh0), Some(Section { offset: 0x100, size: 0x4400 }));
    assert_eq!(section(UcodeId::SdmaUcodeTh1), Some(Section { offset: 0x4500, size: 0x4200 }));
    assert_eq!(section(UcodeId::ImuD), Some(Section { offset: 0x100 + 0x10200, size: 0x10200 }));
    assert_eq!(section(UcodeId::RlcRestoreListCntl), None);
    assert_eq!(section(UcodeId::RlcRestoreListGpmMem), Some(Section { offset: 0x6300, size: 0x0a00 }));
    assert_eq!(section(UcodeId::RlcP), Some(Section { offset: 0x28020, size: 0x2200 }));
    assert_eq!(section(UcodeId::RlcG), Some(Section { offset: 0x100, size: 25_088 }));
    assert_eq!(section(UcodeId::CpMes), Some(Section { offset: 0x100, size: 0x1f4f0 }));
    assert_eq!(section(UcodeId::CpMesData), Some(Section { offset: 0x1f5f0, size: 0x20000 }));
    assert_eq!(section(UcodeId::Smc).map(|section| section.size), Some(261_632));
    assert_eq!(section(UcodeId::Dmcub).map(|section| section.size), Some(200_000));
    assert!(table.get(UcodeId::Vcn).is_some() && table.get(UcodeId::Vcn1).is_some());
    assert!(table.get(UcodeId::CpMec1).is_none(), "RS64 parts have no legacy MEC");

    let versions = firmware.versions;
    assert!(versions.rs64);
    assert_eq!(
        (versions.pfp, versions.me, versions.mec, versions.mes),
        (PFP_VERSION, ME_VERSION, MEC_VERSION, MES_VERSION)
    );
    assert_eq!((versions.sos, versions.smc, versions.vcn), (SOS_VERSION, SMC_VERSION, VCN_VERSION));
}

#[test]
fn sos_and_ta_descriptors_are_indexed() {
    let (result, firmware, _) = load(navi31_files());
    result.expect("catalog");
    let sos = firmware.sos;

    assert_eq!(sos.sys.section, Section { offset: 0x100, size: 157_584 });
    assert_eq!(sos.sos.section.offset, 0x100 + 157_584);
    assert!(sos.kdb.is_valid() && sos.spl.is_valid() && sos.toc.is_valid() && sos.rl.is_valid());
    assert!(!sos.soc_drv.is_valid() && !sos.spdm_drv.is_valid());
    assert!(firmware.ta.asd.is_valid() && firmware.ta.hdcp.is_valid() && firmware.ta.dtm.is_valid());
    assert!(!firmware.ta.rap.is_valid() && !firmware.ta.securedisplay.is_valid());
}

#[test]
fn a_missing_required_file_fails_naming_it() {
    let mut files = navi31_files();
    files.remove(names::GC_MEC);
    let (result, _, _) = load(files);
    let failure = result.expect_err("MEC is required");

    assert_eq!(failure.name, names::GC_MEC);
    assert_eq!(failure.reason, FailureReason::Missing(Error::NoDevice));
    assert_eq!(failure.to_error(), Error::NoDevice);
}

#[test]
fn a_corrupt_file_fails_naming_it() {
    let mut files = navi31_files();
    let rlc = files.get_mut(names::GC_RLC).unwrap();
    rlc[0] ^= 0xff;
    let (result, _, _) = load(files);
    let failure = result.expect_err("size field corrupted");

    assert_eq!(failure.name, names::GC_RLC);
    assert!(matches!(failure.reason, FailureReason::Header(HeaderError::SizeMismatch { .. })));
}

#[test]
fn ta_and_dmcub_files_are_optional() {
    let mut files = navi31_files();
    files.remove(names::PSP_TA);
    files.remove(names::DMCUB);
    let (result, firmware, _) = load(files);

    assert_eq!(result, Ok(()));
    assert!(!firmware.ta.asd.is_valid());
    assert!(firmware.ucode.get(UcodeId::Dmcub).is_none());
}

#[test]
fn the_older_mes_name_is_tried_when_mes_2_is_missing() {
    let mut files = navi31_files();
    let mes = files.remove(names::GC_MES_SCHED).unwrap();
    files.insert(names::GC_MES_SCHED_FALLBACK, mes);
    let (result, _, bridge) = load(files);

    assert_eq!(result, Ok(()));
    assert!(bridge.requested().iter().any(|name| name == names::GC_MES_SCHED_FALLBACK));
}

#[test]
fn kicker_parts_use_the_kicker_files() {
    let kicker = PciIdentity { vendor: 0x1002, device: 0x744B, revision: 0x00 };
    assert!(catalog::is_kicker(&kicker));
    assert!(!catalog::is_kicker(&NAVI31));
}

#[test]
fn a_harvested_vcn_instance_gets_no_ucode() {
    let mut map = reference_map();
    let mut harvested = IpMap::new();

    for entry in map.entries() {
        let mut copy = *entry;
        if entry.hw_id == VCN_HWID && entry.instance == 1 {
            copy.harvested = true;
        }
        harvested.push(copy).unwrap();
    }
    map = harvested;

    let mut bridge = FakeFirmware::new(navi31_files());
    let mut firmware = Firmware::empty();
    catalog::load(&mut bridge, &CatalogInput { identity: NAVI31, ip_map: &map }, &mut firmware).expect("catalog");

    assert!(firmware.ucode.get(UcodeId::Vcn).is_some());
    assert!(firmware.ucode.get(UcodeId::Vcn1).is_none());
}

#[test]
fn ucode_layout_follows_identifier_order_on_page_boundaries() {
    let mut table = UcodeTable::EMPTY;
    table.set(UcodeId::RlcG, BlobId::Rlc, Section { offset: 0x100, size: 5000 });
    table.set(UcodeId::SdmaUcodeTh0, BlobId::Sdma, Section { offset: 0x100, size: 100 });
    table.set(UcodeId::CpMes, BlobId::MesSched, Section { offset: 0x100, size: 0 });

    let layout: Vec<_> = table.layout().map(|(id, _, offset)| (id, offset)).collect();
    assert_eq!(layout, [(UcodeId::SdmaUcodeTh0, 0), (UcodeId::RlcG, UCODE_ALIGN)]);
    assert_eq!(table.buffer_size(), 3 * UCODE_ALIGN);
}

#[test]
fn ucode_identifiers_keep_upstream_values_and_psp_types() {
    assert_eq!(UcodeId::SdmaUcodeTh0 as u8, 10);
    assert_eq!(UcodeId::CpRs64Pfp as u8, 16);
    assert_eq!(UcodeId::RlcG as u8, 55);
    assert_eq!(UcodeId::Smc as u8, 57);
    assert_eq!(UcodeId::Isp as u8, 77);
    assert!(UCODE_IDS.windows(2).all(|pair| (pair[0] as u8) + 1 == pair[1] as u8));
    assert_eq!(UcodeId::CpRs64MecP3Stack.psp_fw_type(), Some(fw_type::RS64_MEC_P3_STACK));
    assert_eq!(UcodeId::CpMes1.psp_fw_type(), Some(fw_type::CP_MES_KIQ));
    assert_eq!(UcodeId::Storage.psp_fw_type(), None);
    assert_eq!(UcodeId::SdmaUcodeTh1.name(), "SDMA_CTL");
    assert_eq!(BLOB_IDS.len(), 13);
}

fn inputs(me: u32, pfp: u32, mec: u32, mes: u32, sched: Option<u32>) -> GateInputs {
    let mut files = Firmware::empty().versions;
    files.me = me;
    files.pfp = pfp;
    files.mec = mec;
    files.mes = mes;

    GateInputs { files, mes_sched_version: sched }
}

#[test]
fn reference_firmware_opens_per_queue_reset_but_not_user_queues() {
    let reference = inputs(ME_VERSION, PFP_VERSION, MEC_VERSION, MES_VERSION, None);

    assert!(gates::is_open(GateId::PerQueueReset, &reference));
    assert!(gates::is_open(GateId::CleanerShader, &reference));
    assert!(!gates::is_open(GateId::UserQueues, &reference));
    assert!(!gates::is_open(GateId::CpGfxShadow, &reference), "SR-IOV only");
    assert_eq!(gates::evaluate(&GATES[GateId::MesQueueReset as usize], &reference), GateState::Unknown);
}

#[test]
fn old_firmware_closes_every_gate_without_errors() {
    let old = inputs(1500, 1500, 500, 50, Some(0x40));

    for gate in GATES.iter() {
        assert_eq!(gates::evaluate(gate, &old), GateState::Closed, "{}", gate.name);
    }
}

#[test]
fn mes_runtime_gates_read_revision_and_api_level() {
    // API level 0x15 in bits 12..23, revision 0x8c in bits 0..11.
    let running = inputs(3100, 3200, 3500, 150, Some(0x0001_508c));

    assert!(gates::is_open(GateId::UserQueues, &running));
    assert!(gates::is_open(GateId::MesQueueReset, &running));
    assert!(gates::is_open(GateId::MesShaderDebuggerTrap, &running));
}

#[test]
fn gate_report_lists_every_gate() {
    let mut text = String::new();
    gates::report(&mut text, &inputs(ME_VERSION, PFP_VERSION, MEC_VERSION, MES_VERSION, None)).unwrap();

    assert_eq!(text.lines().count(), GATES.len());
    assert!(text.contains("gate per_queue_reset open: me>=2280 (2470) mec>=2410 (2680)"));
    assert!(text.contains("gate mes_queue_reset unknown"));
}

/// Real files, decompressed from /lib/firmware/amdgpu by test.sh firmware:files.
#[test]
#[ignore]
fn real_firmware_files_parse() {
    let directory = std::env::var("SLATE_XTX_FIRMWARE_DIR").expect("set SLATE_XTX_FIRMWARE_DIR");
    let mut files = std::collections::HashMap::new();

    for name in [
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
    ] {
        let file = name.trim_start_matches("amdgpu/");
        let bytes = std::fs::read(format!("{}/{}", directory, file)).unwrap_or_else(|_| panic!("{} missing", file));
        files.insert(name, bytes);
    }

    let (result, firmware, _) = load(files);
    result.expect("every real file parses");

    for (id, entry, offset) in firmware.ucode.layout() {
        println!("{:>20} {:>8} bytes from {:?} at {:#x}", id.name(), entry.section.size, entry.blob, offset);
    }

    let versions = firmware.versions;
    println!("versions {:?}", versions);
    println!("firmware buffer {} KiB", firmware.ucode.buffer_size() >> 10);
    assert!(versions.rs64);
    assert!(gates::is_open(GateId::PerQueueReset, &GateInputs { files: versions, mes_sched_version: None }));
}
