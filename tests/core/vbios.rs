//! Module: tests::core::vbios
//! Purpose: unit suite for VBIOS validation, VFCT lookup, firmware info, the ATOM
//! interpreter and the post sequence.
//! Created: 2026-12-09
//! Architecture: runs hand-assembled command tables from tests/core/support/atom_image.rs
//! against a recording card; selected with test.sh core:unit vbios.

#[path = "support/atom_image.rs"]
mod atom_image;

#[path = "support/discovery_image.rs"]
mod discovery_image;

use atom_image::*;
use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::regs::mp0_13_0_0::MP0_SMN_C2PMSG_35;
use slate_xtx::regs::resolve;
use slate_xtx::vbios::atom::{AtomBios, AtomError, AtomExecutor, WS_POOL_DWORDS};
use slate_xtx::vbios::post::{asic_init, need_post, post, PostError, PSP_BOOTLOADER_READY};
use slate_xtx::vbios::{
    check_atom_bios, fb_scratch_bytes, find_vfct_image, firmware_info, PciLocation, VbiosError,
    ATOM_S7_ASIC_INIT_COMPLETE_MASK, DEFAULT_FB_SCRATCH_BYTES,
};

const SCRATCH_DWORDS: usize = DEFAULT_FB_SCRATCH_BYTES / 4;

fn reference_map() -> IpMap {
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), 3, &[]);
    let mut map = IpMap::new();
    parse(&image, &mut map).unwrap();
    map
}

#[test]
fn image_checks_follow_check_atom_bios() {
    let image = Image::new(0);
    assert_eq!(check_atom_bios(&image.bytes), Ok(()));
    assert_eq!(check_atom_bios(&image.bytes[..0x40]), Err(VbiosError::TooShort));

    let mut bad = image.bytes.clone();
    bad[0] = 0;
    assert_eq!(check_atom_bios(&bad), Err(VbiosError::BadSignature));

    let mut not_atom = image.bytes.clone();
    not_atom[ROM_HEADER + 4] = b'X';
    assert_eq!(check_atom_bios(&not_atom), Err(VbiosError::NotAtom));
    assert_eq!(AtomBios::parse(&not_atom).err(), Some(AtomError::BadAtomMagic));
}

#[test]
fn firmware_info_and_scratch_size_are_read() {
    let image = Image::new(0);
    let bios = AtomBios::parse(&image.bytes).unwrap();
    let info = firmware_info(&bios).unwrap();

    assert_eq!(info.bootup_sclk_10khz, BOOT_SCLK_10KHZ);
    assert_eq!(info.bootup_mclk_10khz, BOOT_MCLK_10KHZ);
    assert_eq!(info.scratch_register_start, SCRATCH_REGISTER_START);
    assert_eq!(fb_scratch_bytes(&bios), DEFAULT_FB_SCRATCH_BYTES);

    let requested = Image::new(64);
    assert_eq!(fb_scratch_bytes(&AtomBios::parse(&requested.bytes).unwrap()), 64 << 10);
}

#[test]
fn need_post_reads_bios_scratch_seven() {
    let image = Image::new(0);
    let info = firmware_info(&AtomBios::parse(&image.bytes).unwrap()).unwrap();
    let mut card = FakeCard::default();

    assert!(need_post(&mut card, &info).unwrap());

    card.registers.insert(SCRATCH_REGISTER_START + 7, ATOM_S7_ASIC_INIT_COMPLETE_MASK);
    assert!(!need_post(&mut card, &info).unwrap());
}

#[test]
fn asic_init_program_runs_loops_calls_and_delays() {
    let image = program();
    let bios = AtomBios::parse(&image.bytes).unwrap();
    let mut card = FakeCard::default();
    let mut scratch = vec![0u32; SCRATCH_DWORDS];
    let mut ws = vec![0u32; WS_POOL_DWORDS];

    asic_init(&bios, &mut card, &mut scratch, &mut ws, true).unwrap();

    assert_eq!(card.registers[&(REG_SCLK as u32)], BOOT_SCLK_10KHZ);
    assert_eq!(card.registers[&(REG_COUNTER as u32)], LOOP_COUNT);
    assert_eq!(card.registers[&(REG_HELPER as u32)], HELPER_VALUE);
    assert_eq!(card.delays_us, DELAY_US as u32);
}

#[test]
fn runaway_nesting_is_stopped() {
    let mut image = Image::new(0);
    image.table(0, 1, 0, &[OP_CALL_TABLE, 0, OP_EOT]);
    let bios = AtomBios::parse(&image.bytes).unwrap();
    let mut card = FakeCard::default();
    let (mut scratch, mut ws) = (vec![0u32; SCRATCH_DWORDS], vec![0u32; WS_POOL_DWORDS]);
    let mut ps = [0u32; 18];

    let result = AtomExecutor::new(&bios, &mut card, &mut scratch, &mut ws).execute_table(0, &mut ps);

    assert_eq!(result, Err(AtomError::NestingTooDeep));
}

#[test]
fn table_stuck_in_a_loop_is_aborted() {
    let mut image = Image::new(0);
    let mut code = vec![OP_JUMP_ALWAYS];
    code.extend(le16(code_offset(0)));
    image.table(0, 0, 0, &code);
    let bios = AtomBios::parse(&image.bytes).unwrap();
    let mut card = FakeCard { clock_step_ms: 1000, ..FakeCard::default() };
    let (mut scratch, mut ws) = (vec![0u32; SCRATCH_DWORDS], vec![0u32; WS_POOL_DWORDS]);
    let mut ps = [0u32; 18];

    let result = AtomExecutor::new(&bios, &mut card, &mut scratch, &mut ws).execute_table(0, &mut ps);

    assert_eq!(result, Err(AtomError::StuckInLoop));
}

#[test]
fn code_running_off_the_image_is_an_error() {
    let mut image = Image::new(0);
    let base = image.table(0, 0, 0, &[OP_MOVE_REG, ATTR_IMM_DWORD]);
    image.bytes.truncate(base + 8);
    let bios = AtomBios::parse(&image.bytes).unwrap();
    let mut card = FakeCard::default();
    let (mut scratch, mut ws) = (vec![0u32; SCRATCH_DWORDS], vec![0u32; WS_POOL_DWORDS]);
    let mut ps = [0u32; 18];

    let result = AtomExecutor::new(&bios, &mut card, &mut scratch, &mut ws).execute_table(0, &mut ps);

    assert_eq!(result, Err(AtomError::OutOfBounds));
}

#[test]
fn post_waits_for_the_psp_bootloader_first() {
    let image = program();
    let bios = AtomBios::parse(&image.bytes).unwrap();
    let map = reference_map();
    let (mut scratch, mut ws) = (vec![0u32; SCRATCH_DWORDS], vec![0u32; WS_POOL_DWORDS]);

    let mut silent = FakeCard::default();
    assert_eq!(post(&bios, &map, &mut silent, &mut scratch, &mut ws), Err(PostError::PspBootloaderTimeout));
    assert!(silent.writes.is_empty(), "asic_init must not run before the bootloader is ready");

    let mut ready = FakeCard::default();
    ready.registers.insert(resolve(&map, MP0_SMN_C2PMSG_35, 0).unwrap(), PSP_BOOTLOADER_READY);
    post(&bios, &map, &mut ready, &mut scratch, &mut ws).unwrap();
    assert_eq!(ready.registers[&(REG_HELPER as u32)], HELPER_VALUE);
}

/// VFCT header offsets, from atombios.h.
const VFCT_TABLE_BYTES: usize = 0x4C;

#[test]
fn vfct_image_for_this_card_is_found() {
    let rom = Image::new(0).bytes;
    let location = PciLocation { firmware_bus: 3, slot: 0, function: 0, vendor: 0x1002, device: 0x744C };
    let mut table = vec![0u8; VFCT_TABLE_BYTES];
    table[0x34..0x38].copy_from_slice(&le32(VFCT_TABLE_BYTES as u32));

    let mut entry = |bus: u32, device: u16, image: &[u8]| {
        table.extend(le32(bus));
        table.extend(le32(0));
        table.extend(le32(0));
        table.extend(le16(0x1002));
        table.extend(le16(device));
        table.extend([0u8; 8]);
        table.extend(le32(image.len() as u32));
        table.extend(image);
    };

    entry(17, 0x15BF, &rom);
    entry(3, 0x744C, &rom);

    let (offset, length) = find_vfct_image(&table, &location).unwrap();
    assert_eq!(length, rom.len());
    assert_eq!(&table[offset..offset + length], &rom[..]);

    let elsewhere = PciLocation { firmware_bus: 4, ..location };
    assert_eq!(find_vfct_image(&table, &elsewhere), Err(VbiosError::NoVfctImage));
}

/// SPI ROM double: ROM_INDEX selects a byte offset, each ROM_DATA read returns the next dword.
struct RomCard {
    rom: Vec<u8>,
    index_register: u32,
    data_register: u32,
    offset_control_register: u32,
    rom_offset_units: u32,
    cursor: usize,
}

impl slate_xtx::vbios::atom::AtomCard for RomCard {
    fn reg_read(&mut self, dword: u32) -> Result<u32, slate_xtx::error::Error> {
        if dword == self.offset_control_register {
            return Ok(self.rom_offset_units);
        }

        assert_eq!(dword, self.data_register);
        let mut word = [0u8; 4];
        for (index, byte) in word.iter_mut().enumerate() {
            *byte = *self.rom.get(self.cursor + index).unwrap_or(&0xFF);
        }
        self.cursor += 4;

        Ok(u32::from_le_bytes(word))
    }

    fn reg_write(&mut self, dword: u32, value: u32) -> Result<(), slate_xtx::error::Error> {
        assert_eq!(dword, self.index_register);
        self.cursor = value as usize;
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn sleep_ms(&mut self, _milliseconds: u32) {}

    fn now_ms(&mut self) -> u64 {
        0
    }
}

/// REGS_ROM_OFFSET_CTRL counts 128 KiB units.
const ROM_OFFSET_UNIT_BYTES: usize = 128 * 1024;

#[test]
fn smuio_rom_read_finds_the_image_at_the_strapped_offset() {
    use slate_xtx::regs::nbio_4_3_0::REGS_ROM_OFFSET_CTRL;
    use slate_xtx::regs::smuio_13_0_6::{ROM_DATA, ROM_INDEX};
    use slate_xtx::vbios::sources::{read_smuio_rom, rom_image_length, smuio_rom_length};

    let map = reference_map();
    let mut image = program().bytes;
    image[2] = (image.len() >> 9) as u8;
    let mut rom = vec![0xFFu8; ROM_OFFSET_UNIT_BYTES];
    rom.extend(&image);

    let mut card = RomCard {
        rom,
        index_register: resolve(&map, ROM_INDEX, 0).unwrap(),
        data_register: resolve(&map, ROM_DATA, 0).unwrap(),
        offset_control_register: resolve(&map, REGS_ROM_OFFSET_CTRL, 0).unwrap(),
        rom_offset_units: 1,
        cursor: 0,
    };

    let length = smuio_rom_length(&mut card, &map).unwrap();
    assert_eq!(length, image.len());

    let mut copy = vec![0u8; length];
    read_smuio_rom(&mut card, &map, &mut copy).unwrap();
    assert_eq!(copy, image);
    assert_eq!(check_atom_bios(&copy), Ok(()));

    assert_eq!(rom_image_length(&[0u8; 0x3C]), None, "a blank ROM has no image");
}
