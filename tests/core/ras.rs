//! Module: tests::core::ras
//! Purpose: the RAS pieces M14 round 2 adds, without a device: the SMU I2C request
//! encoding, the EEPROM bad-page table (create, append, wrap, checksum, BADG and RMA,
//! reload), the RAS TA shared-memory layouts, ras_ctrl parsing and page save bookkeeping.
//! Created: 2026-12-09
//! Architecture: calls slate_xtx::power::smu_i2c, ras::eeprom, ras::ctrl, ras and
//! ip::psp13 directly; the EEPROM is a byte array behind an I2cBus double that decodes
//! the two-message transfers the driver sends. Selected with test.sh core:unit ras.

use slate_xtx::device::discovery::IpVersion;
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::psp13::{RasTaInit, RasTriggerError};
use slate_xtx::ip::umc810::ErrorRecord;
use slate_xtx::power::smu_i2c::{self, I2cMessage, MAX_SW_I2C_COMMANDS, RAS_EEPROM_PORT, REQUEST_BYTES};
use slate_xtx::ras::ctrl::{self, Command};
use slate_xtx::ras::eeprom::{
    self, EepromTable, I2cBus, Record, Threshold, EEPROM_I2C_MADDR_0, EEPROM_I2C_MADDR_4, RAS_TABLE_HDR_BAD,
    RAS_TABLE_HDR_VAL, RAS_TABLE_VER_V2_1, UMC_NPS_SHIFT,
};
use slate_xtx::ras::{self, RasState, ThresholdMode};

/// A 512 KiB I2C EEPROM: device addresses 0x50..0x57 select 64 KiB banks.
struct FakeEeprom {
    bytes: Vec<u8>,
    transfers: usize,
    slept_ms: u32,
    fail: bool,
}

const EEPROM_BYTES: usize = 512 * 1024;
const BANK_SHIFT: u32 = 16;

impl FakeEeprom {
    fn blank() -> FakeEeprom {
        FakeEeprom { bytes: vec![0xFF; EEPROM_BYTES], transfers: 0, slept_ms: 0, fail: false }
    }
}

impl I2cBus for FakeEeprom {
    fn transfer(&mut self, messages: &mut [I2cMessage<'_>]) -> Result<()> {
        if self.fail {
            return Err(Error::Io);
        }
        assert_eq!(messages.len(), 2, "an offset write, then the data");
        assert!(!messages[0].read && messages[0].data.len() == 2);
        assert_eq!(messages[0].address >> 3, 0xA, "EEPROM device type 1010b");
        assert!(messages[0].data.len() + messages[1].data.len() <= MAX_SW_I2C_COMMANDS);
        let bank = (messages[0].address & 0x7) as usize;
        let offset = (messages[0].data[0] as usize) << 8 | messages[0].data[1] as usize;
        let at = bank << BANK_SHIFT | offset;
        let data = &mut messages[1].data;
        if messages[1].read {
            data.copy_from_slice(&self.bytes[at..at + data.len()]);
        } else {
            assert_eq!(at / 256, (at + data.len() - 1) / 256, "writes stay inside one EEPROM page");
            self.bytes[at..at + data.len()].copy_from_slice(data);
        }
        self.transfers += 1;
        Ok(())
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        self.slept_ms += milliseconds;
    }
}

const WARN: Threshold = Threshold { count: 0, halts: false, disabled: false };

fn record(page: u64) -> Record {
    Record {
        err_type: eeprom::ERR_NON_RECOVERABLE,
        bank: 0,
        ts: 1_765_000_000 + page,
        offset: page << 12 | 0x40,
        mem_channel: (page % 24) as u8,
        mcumc_id: 1,
        retired_page: page,
    }
}

fn byte_sum(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte))
}

// ---- SMU I2C

#[test]
fn smu_i2c_request_follows_smu_v13_0_0_i2c_xfer() {
    let mut offset = [0x12, 0x34];
    let mut data = [0u8; 3];
    let messages = [
        I2cMessage { address: 0x54, read: false, stop: false, data: &mut offset },
        I2cMessage { address: 0x54, read: true, stop: false, data: &mut data },
    ];
    let request = smu_i2c::encode(RAS_EEPROM_PORT, &messages).unwrap();
    assert_eq!(&request[..4], &[1, 2, 0xA8, 5], "port, 400 kHz, 8-bit address, five commands");
    // Writes carry their byte with the write bit; the first read restarts; the last stops.
    assert_eq!(&request[4..14], &[0x12, 0x04, 0x34, 0x04, 0, 0x02, 0, 0, 0, 0x01]);

    let mut response = [0u8; REQUEST_BYTES];
    response[4 + 2 * 2] = 0xAA;
    response[4 + 3 * 2] = 0xBB;
    response[4 + 4 * 2] = 0xCC;
    let (mut offset, mut data) = ([0x12, 0x34], [0u8; 3]);
    let mut messages = [
        I2cMessage { address: 0x54, read: false, stop: false, data: &mut offset },
        I2cMessage { address: 0x54, read: true, stop: false, data: &mut data },
    ];
    smu_i2c::decode(&response, &mut messages);
    assert_eq!(data, [0xAA, 0xBB, 0xCC]);

    let mut too_long = [0u8; MAX_SW_I2C_COMMANDS + 1];
    let messages = [I2cMessage { address: 0x50, read: true, stop: false, data: &mut too_long }];
    assert_eq!(smu_i2c::encode(RAS_EEPROM_PORT, &messages), Err(Error::InvalidArgument));
    assert_eq!(smu_i2c::encode(RAS_EEPROM_PORT, &[]), Err(Error::InvalidArgument));
}

// ---- EEPROM transfers and table

#[test]
fn eeprom_transfers_split_at_the_adapter_limit_and_pages() {
    let mut bus = FakeEeprom::blank();
    let data: Vec<u8> = (0..100u8).collect();
    eeprom::eeprom_write(&mut bus, 0x4_00F0, &data).unwrap();
    let mut back = vec![0u8; 100];
    eeprom::eeprom_read(&mut bus, 0x4_00F0, &mut back).unwrap();
    assert_eq!(back, data);
    assert_eq!(&bus.bytes[0x4_00F0..0x4_00F0 + 100], &data[..], "bank 4 of the 19-bit space");
    assert!(bus.slept_ms >= 10 * 5, "a write cycle wait after every written chunk");
}

#[test]
fn table_address_follows_vbios_and_part_number() {
    assert_eq!(eeprom::table_address(None, b"113-D7020100-0"), EEPROM_I2C_MADDR_4);
    assert_eq!(eeprom::table_address(None, b"113-D70701-00"), EEPROM_I2C_MADDR_0);
    assert_eq!(eeprom::table_address(Some(0xA8), b"113-D70701-00"), 0x40000, "wire 0xA8 is 0x54, bank 4");
    assert_eq!(eeprom::table_address(Some(0xA0), b""), 0);
}

#[test]
fn record_layout_round_trips() {
    let original = Record { retired_page: 0x1234_5678 | 1 << UMC_NPS_SHIFT, ..record(9) };
    let bytes = original.encode();
    assert_eq!(bytes.len(), 24);
    assert_eq!(bytes[0], eeprom::ERR_NON_RECOVERABLE);
    assert_eq!(&bytes[2..10], &original.ts.to_le_bytes());
    assert_eq!(Record::decode(&bytes), original);
    assert_eq!(Record::decode(&bytes).page(), 0x1234_5678);
}

#[test]
fn a_blank_eeprom_gets_an_empty_v2_1_table() {
    let mut bus = FakeEeprom::blank();
    let mut table = EepromTable::default();
    assert_eq!(table.init(&mut bus, EEPROM_I2C_MADDR_4, &WARN), Ok(true));

    let header = &bus.bytes[0x40000..0x40000 + 20];
    assert_eq!(u32::from_le_bytes(header[..4].try_into().unwrap()), RAS_TABLE_HDR_VAL);
    assert_eq!(u32::from_le_bytes(header[4..8].try_into().unwrap()), RAS_TABLE_VER_V2_1);
    assert_eq!(u32::from_le_bytes(header[8..12].try_into().unwrap()), 276, "records after header and info");
    assert_eq!(u32::from_le_bytes(header[12..16].try_into().unwrap()), 276);
    assert_eq!(bus.bytes[0x40000 + 21], 100, "fully healthy");
    assert_eq!(byte_sum(&bus.bytes[0x40000..0x40000 + 276]), 0, "the checksum balances the table");

    let outcome = table.check(&mut bus, &WARN).unwrap();
    assert!(table.valid && !outcome.rma);
    assert_eq!(table.max_records, eeprom::RAS_MAX_RECORD_COUNT_V2_1);
}

#[test]
fn appended_records_survive_a_reload() {
    let mut bus = FakeEeprom::blank();
    let mut table = EepromTable::default();
    table.init(&mut bus, EEPROM_I2C_MADDR_0, &WARN).unwrap();
    table.check(&mut bus, &WARN).unwrap();

    let records: Vec<Record> = (1..=10).map(record).collect();
    assert_eq!(table.append(&mut bus, &records, &WARN), Ok(false));
    assert_eq!((table.num_recs, table.fri, table.num_bad_pages), (10, 0, 10));
    assert_eq!(byte_sum(&bus.bytes[..276 + 10 * 24]), 0);

    // A new boot reads the same table back.
    let mut again = EepromTable::default();
    assert_eq!(again.init(&mut bus, EEPROM_I2C_MADDR_0, &WARN), Ok(false));
    assert!(!again.check(&mut bus, &WARN).unwrap().rma);
    assert_eq!(again.num_recs, 10);
    let first = again.read_record(&mut bus, 0).unwrap();
    assert_eq!(first.page(), 1);
    assert_eq!(first.retired_page >> UMC_NPS_SHIFT, 1, "saved with the NPS1 flag");
    assert_eq!(again.read_record(&mut bus, 10), Err(Error::InvalidArgument));

    // A broken checksum is refused.
    bus.bytes[276] ^= 0xFF;
    let mut broken = EepromTable::default();
    broken.init(&mut bus, EEPROM_I2C_MADDR_0, &WARN).unwrap();
    assert_eq!(broken.check(&mut bus, &WARN), Err(Error::InvalidArgument));
    assert!(!broken.valid);
}

#[test]
fn the_record_ring_wraps_and_moves_its_first_index() {
    let mut bus = FakeEeprom::blank();
    let mut table = EepromTable::default();
    table.init(&mut bus, EEPROM_I2C_MADDR_0, &WARN).unwrap();
    table.check(&mut bus, &WARN).unwrap();
    table.max_records = 5;

    table.append(&mut bus, &(1..=4).map(record).collect::<Vec<_>>(), &WARN).unwrap();
    assert_eq!((table.num_recs, table.fri), (4, 0));
    table.append(&mut bus, &(5..=7).map(record).collect::<Vec<_>>(), &WARN).unwrap();
    assert_eq!((table.num_recs, table.fri), (5, 2), "two oldest overwritten");
    assert_eq!(table.header.first_rec_offset, 276, "upstream never moves first_rec_offset");
    let pages: Vec<u64> = (0..5).map(|position| table.read_record(&mut bus, position).unwrap().page()).collect();
    assert_eq!(pages, [3, 4, 5, 6, 7]);

    table.append(&mut bus, &(8..=8).map(record).collect::<Vec<_>>(), &WARN).unwrap();
    assert_eq!((table.num_recs, table.fri), (5, 3));
    assert_eq!(table.read_record(&mut bus, 4).unwrap().page(), 8);
}

#[test]
fn a_user_threshold_tags_the_table_bad_and_reports_rma() {
    let halts = Threshold { count: 2, halts: true, disabled: false };
    let mut bus = FakeEeprom::blank();
    let mut table = EepromTable::default();
    table.init(&mut bus, EEPROM_I2C_MADDR_0, &halts).unwrap();
    table.check(&mut bus, &halts).unwrap();

    assert_eq!(table.append(&mut bus, &(1..=2).map(record).collect::<Vec<_>>(), &halts), Ok(false));
    assert_eq!(bus.bytes[21], 0, "health falls to zero at the threshold");
    assert_eq!(table.append(&mut bus, &(3..=3).map(record).collect::<Vec<_>>(), &halts), Ok(true));
    assert_eq!(table.header.header, RAS_TABLE_HDR_BAD);
    assert_eq!(bus.bytes[20], 2, "rma_status GPU_RETIRED__ECC_REACH_THRESHOLD");
    assert_eq!(byte_sum(&bus.bytes[..276 + 3 * 24]), 0);

    // Next boot with the same threshold: RMA; with a raised one: tagged VAL again.
    let mut reload = EepromTable::default();
    reload.init(&mut bus, EEPROM_I2C_MADDR_0, &halts).unwrap();
    assert!(reload.check(&mut bus, &halts).unwrap().rma);
    let raised = Threshold { count: 10, ..halts };
    let mut reload = EepromTable::default();
    reload.init(&mut bus, EEPROM_I2C_MADDR_0, &raised).unwrap();
    let outcome = reload.check(&mut bus, &raised).unwrap();
    assert!(outcome.retagged && !outcome.rma);
    assert_eq!(u32::from_le_bytes(bus.bytes[..4].try_into().unwrap()), RAS_TABLE_HDR_VAL);
    assert_eq!(byte_sum(&bus.bytes[..276 + 3 * 24]), 0, "retagging keeps the checksum");
}

#[test]
fn reset_empties_the_table_and_bus_errors_surface() {
    let mut bus = FakeEeprom::blank();
    let mut table = EepromTable::default();
    table.init(&mut bus, EEPROM_I2C_MADDR_0, &WARN).unwrap();
    table.check(&mut bus, &WARN).unwrap();
    table.append(&mut bus, &(1..=3).map(record).collect::<Vec<_>>(), &WARN).unwrap();
    table.reset(&mut bus, &WARN).unwrap();
    assert_eq!((table.num_recs, table.fri), (0, 0));
    assert_eq!(u32::from_le_bytes(bus.bytes[12..16].try_into().unwrap()), 276);

    bus.fail = true;
    let mut failing = EepromTable::default();
    assert_eq!(failing.init(&mut bus, 0, &WARN), Err(Error::Io));
    assert_eq!(table.append(&mut bus, &[record(1)], &WARN), Err(Error::Io));
}

// ---- RAS TA layouts

#[test]
fn ras_ta_shared_memory_layouts_match_ta_ras_if() {
    let init = RasTaInit {
        poison_mode: true,
        dgpu_mode: true,
        xcc_mask: 1,
        channel_dis_num: 2,
        nps_mode: 0,
        active_umc_mask: 0x1_0000_003F,
        vram_type: 9,
        ..RasTaInit::default()
    };
    let bytes = init.encode();
    assert_eq!(&bytes[..6], &[1, 1, 1, 0, 2, 0]);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 0x3F, "active_umc_mask at 8");
    assert_eq!(bytes[12], 9, "vram_type at 12");
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 1, "ext_umc_mask at 16");

    let trigger = RasTriggerError { block_id: 0, error_type: 4, sub_block_index: 5, address: 0x1000, value: 7 };
    let bytes = trigger.encode();
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 4);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 5);
    assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 0x1000, "address aligned at 16");
    assert_eq!(u64::from_le_bytes(bytes[24..32].try_into().unwrap()), 7);
}

// ---- ras_ctrl

#[test]
fn ras_ctrl_parses_upstream_commands() {
    assert_eq!(ctrl::parse(b"disable umc"), Ok(Command::Disable { block: 0 }));
    assert_eq!(
        ctrl::parse(b"enable gfx ce\n"),
        Ok(Command::Enable { block: 2, error: ctrl::ERROR_SINGLE_CORRECTABLE })
    );
    assert_eq!(
        ctrl::parse(b"inject umc ue 0x0 0x1000 0x0"),
        Ok(Command::Inject { block: 0, error: 4, sub_block: 0, address: 0x1000, value: 0, instance_mask: 0 })
    );
    assert_eq!(
        ctrl::parse(b"inject umc poison 1 4096 2 3"),
        Ok(Command::Inject { block: 0, error: 8, sub_block: 1, address: 4096, value: 2, instance_mask: 3 })
    );
    assert_eq!(ctrl::parse(b"retire_page 0x2000"), Ok(Command::RetirePage { address: 0x2000 }));
    assert_eq!(ctrl::parse(b"check_address 8192 1"), Ok(Command::CheckAddress { address: 8192, value: 1 }));

    for bad in
        [&b"inject umc xx 0 0 0"[..], b"inject nope ue 0 0 0", b"inject umc ue 0x0 4096 0", b"enable umc", b"hello"]
    {
        assert_eq!(ctrl::parse(bad), Err(Error::InvalidArgument), "{:?}", core::str::from_utf8(bad));
    }
    assert_eq!(ctrl::parse(b"inject umc ue 0x0 0x1000"), Err(Error::InvalidArgument), "three numbers needed");
    assert_eq!(ctrl::parse(&[0xFF, 0xFE, b' ', b'x']), Err(Error::InvalidArgument), "not text, no panic");

    // The binary struct ras_debug_if: inject (op 2) with the inject_if fields.
    let mut binary = [0u8; ctrl::DEBUG_IF_BYTES];
    binary[4..8].copy_from_slice(&4u32.to_le_bytes());
    binary[8..12].copy_from_slice(&7u32.to_le_bytes());
    binary[48..56].copy_from_slice(&0x2000u64.to_le_bytes());
    binary[56..64].copy_from_slice(&3u64.to_le_bytes());
    binary[64..68].copy_from_slice(&1u32.to_le_bytes());
    binary[72..76].copy_from_slice(&2i32.to_le_bytes());
    assert_eq!(
        ctrl::parse(&binary),
        Ok(Command::Inject { block: 0, error: 4, sub_block: 7, address: 0x2000, value: 3, instance_mask: 1 })
    );
    binary[72..76].copy_from_slice(&3i32.to_le_bytes());
    assert_eq!(ctrl::parse(&binary), Ok(Command::RetirePage { address: 0x2000 }));
    binary[72..76].copy_from_slice(&9i32.to_le_bytes());
    assert_eq!(ctrl::parse(&binary), Err(Error::InvalidArgument), "unknown op");
    assert_eq!(ctrl::parse(&binary[..79]), Err(Error::InvalidArgument), "a short struct is refused");
}

// ---- page bookkeeping

fn error_record(page: u64) -> ErrorRecord {
    ErrorRecord { normal_address: page << 12, physical_address: page << 12, channel: 3, umc: 1 }
}

#[test]
fn ras_state_saves_loads_and_checks_pages() {
    let mut state = Box::new(RasState::OFF);
    assert!(state.add_page(&error_record(5)));
    assert!(state.add_page(&error_record(6)));
    assert!(state.has_unsaved());

    let mut records = [Record::default(); 4];
    assert_eq!(state.unsaved_records(&mut records, 1234), 2);
    assert_eq!((records[0].retired_page, records[0].ts, records[0].mem_channel), (5, 1234, 3));
    state.mark_saved(2);
    assert!(!state.has_unsaved());
    state.forget_saved();
    assert!(state.has_unsaved(), "after an EEPROM reset every page is saved again");

    assert!(state.add_saved(&record(9)));
    assert!(!state.add_saved(&record(9)), "a page is listed once");
    assert_eq!(state.unsaved_records(&mut records, 1), 2, "the loaded page is already saved");

    let vram = 24u64 << 30;
    assert_eq!(state.is_bad_address(9 << 12 | 0x10, vram), Ok(true));
    assert_eq!(state.is_bad_address(10 << 12, vram), Ok(false));
    assert_eq!(state.is_bad_address(vram, vram), Err(Error::InvalidArgument));
    assert_eq!(state.add_direct(vram + 1, vram), Err(Error::InvalidArgument));
    assert_eq!(state.add_direct(11 << 12, vram), Ok(true));

    state.set_feature(2, true);
    assert_eq!(state.features & 0b100, 0b100);
    state.set_feature(2, false);
    assert_eq!(state.features & 0b100, 0);
    let threshold = state.eeprom_threshold();
    assert_eq!((threshold.halts, threshold.disabled), (state.mode == ThresholdMode::Halt, false));
}

#[test]
fn only_mp1_13_0_10_exports_the_ecc_table() {
    let version = |major, minor, revision| Some(IpVersion { major, minor, revision });
    assert!(!ras::smu_ecc_table_supported(version(13, 0, 0), 0x004E_7E00), "Navi 31 reads the MCA banks");
    assert!(!ras::smu_ecc_table_supported(version(13, 0, 10), 0x0050_21FF));
    assert!(ras::smu_ecc_table_supported(version(13, 0, 10), 0x0050_2200));
    assert!(!ras::smu_ecc_table_supported(None, u32::MAX));
}

#[test]
fn poison_needs_a_df_query_and_navi_31_has_none() {
    let version = |major, minor, revision| Some(IpVersion { major, minor, revision });
    assert!(!ras::poison_supported(version(4, 2, 0), None), "Navi 31: no DF funcs, poison off");
    assert!(!ras::poison_supported(version(4, 2, 0), Some(true)));
    assert!(ras::poison_supported(version(4, 3, 0), Some(true)), "DF and UMC both say poison");
    assert!(!ras::poison_supported(version(4, 3, 0), Some(false)));
}
