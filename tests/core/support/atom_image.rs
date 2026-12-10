//! Module: tests::core::support::atom_image
//! Purpose: build small ATOM BIOS images and a recording card for the VBIOS suites.
//! Created: 2026-12-09
//! Architecture: included by tests/core/vbios.rs; lays out the ROM header, master tables,
//! firmware info and command tables at fixed offsets so tests can write bytecode.

#![allow(dead_code)]

use std::collections::HashMap;

use slate_xtx::error::Error;
use slate_xtx::vbios::atom::AtomCard;

pub const ROM_HEADER: usize = 0x100;
pub const DATA_MASTER: usize = 0x200;
pub const COMMAND_MASTER: usize = 0x280;
pub const FIRMWARE_INFO: usize = 0x300;
pub const VRAM_USAGE: usize = 0x340;
pub const IIO_TABLE: usize = 0x380;
pub const CODE_START: usize = 0x400;
pub const IMAGE_BYTES: usize = 0x1000;

/// Data master index of the indirect IO table: byte offset 0x32 after a 4-byte header.
const IIO_DATA_INDEX: usize = (0x32 - 4) / 2;

/// Opcodes used by the tests, numbered as in atom.c's opcode_table.
pub const OP_MOVE_REG: u8 = 1;
pub const OP_MOVE_PS: u8 = 2;
pub const OP_MOVE_WS: u8 = 3;
pub const OP_ADD_REG: u8 = 43;
pub const OP_SUB_WS: u8 = 51;
pub const OP_SET_PORT_ATI: u8 = 55;
pub const OP_COMPARE_WS: u8 = 62;
pub const OP_JUMP_ALWAYS: u8 = 67;
pub const OP_JUMP_NOT_EQUAL: u8 = 73;
pub const OP_DELAY_MS: u8 = 80;
pub const OP_DELAY_US: u8 = 81;
pub const OP_CALL_TABLE: u8 = 82;
pub const OP_EOT: u8 = 91;

/// Operand attribute: an immediate dword source; with a PS source.
pub const ATTR_IMM_DWORD: u8 = 0x05;
pub const ATTR_PS_DWORD: u8 = 0x01;

/// Boot clocks and scratch base written into the firmware info table.
pub const BOOT_SCLK_10KHZ: u32 = 50_000;
pub const BOOT_MCLK_10KHZ: u32 = 125_000;
pub const SCRATCH_REGISTER_START: u32 = 0x5C9;

pub struct Image {
    pub bytes: Vec<u8>,
    next_code: usize,
}

fn put16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

impl Image {
    /// An ATOM ROM with firmware info v3.4, VRAM usage v2.1 and no command tables yet.
    pub fn new(driver_scratch_kb: u16) -> Image {
        let mut bytes = vec![0u8; IMAGE_BYTES];
        bytes[0] = 0x55;
        bytes[1] = 0xAA;
        bytes[0x30..0x30 + 10].copy_from_slice(b" 761295520");
        put16(&mut bytes, 0x48, ROM_HEADER as u16);
        bytes[ROM_HEADER + 4..ROM_HEADER + 8].copy_from_slice(b"ATOM");
        put16(&mut bytes, ROM_HEADER + 0x1E, COMMAND_MASTER as u16);
        put16(&mut bytes, ROM_HEADER + 0x20, DATA_MASTER as u16);

        put16(&mut bytes, DATA_MASTER + 4 + 2 * 4, FIRMWARE_INFO as u16);
        put16(&mut bytes, DATA_MASTER + 4 + 2 * 11, VRAM_USAGE as u16);
        put16(&mut bytes, DATA_MASTER + 4 + 2 * IIO_DATA_INDEX, IIO_TABLE as u16);

        bytes[FIRMWARE_INFO + 2] = 3;
        bytes[FIRMWARE_INFO + 3] = 4;
        put32(&mut bytes, FIRMWARE_INFO + 8, BOOT_SCLK_10KHZ);
        put32(&mut bytes, FIRMWARE_INFO + 12, BOOT_MCLK_10KHZ);
        put32(&mut bytes, FIRMWARE_INFO + 24, SCRATCH_REGISTER_START);

        bytes[VRAM_USAGE + 2] = 2;
        bytes[VRAM_USAGE + 3] = 1;
        put16(&mut bytes, VRAM_USAGE + 10, driver_scratch_kb);

        Image { bytes, next_code: CODE_START }
    }

    /// Adds command table index with the given workspace and parameter sizes and code.
    pub fn table(&mut self, index: usize, ws_dwords: u8, ps_bytes: u8, code: &[u8]) -> usize {
        let base = self.next_code;
        let length = 6 + code.len();

        put16(&mut self.bytes, base, length as u16);
        self.bytes[base + 2] = 2;
        self.bytes[base + 3] = 1;
        self.bytes[base + 4] = ws_dwords;
        self.bytes[base + 5] = ps_bytes;
        self.bytes[base + 6..base + length].copy_from_slice(code);
        put16(&mut self.bytes, COMMAND_MASTER + 4 + 2 * index, base as u16);
        self.next_code += length;

        base
    }
}

/// Code offset inside a table, for jump targets: code starts 6 bytes into the table.
pub const fn code_offset(position: usize) -> u16 {
    (6 + position) as u16
}

/// Card double: registers in a map, a write log, delays and a clock that tests can move.
#[derive(Default)]
pub struct FakeCard {
    pub registers: HashMap<u32, u32>,
    pub writes: Vec<(u32, u32)>,
    pub delays_us: u32,
    pub sleeps_ms: u32,
    pub clock_ms: u64,
    pub clock_step_ms: u64,
}

impl AtomCard for FakeCard {
    fn reg_read(&mut self, dword: u32) -> Result<u32, Error> {
        Ok(*self.registers.get(&dword).unwrap_or(&0))
    }

    fn reg_write(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        self.registers.insert(dword, value);
        self.writes.push((dword, value));
        Ok(())
    }

    fn delay_us(&mut self, microseconds: u32) {
        self.delays_us += microseconds;
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        self.sleeps_ms += milliseconds;
    }

    fn now_ms(&mut self) -> u64 {
        self.clock_ms += self.clock_step_ms;
        self.clock_ms
    }
}

/// Registers the test programs write.
pub const REG_SCLK: u16 = 0x40;
pub const REG_COUNTER: u16 = 0x41;
pub const REG_HELPER: u16 = 0x42;
pub const HELPER_VALUE: u32 = 0xABCD;
pub const LOOP_COUNT: u32 = 3;
pub const DELAY_US: u8 = 5;

pub fn le16(value: u16) -> [u8; 2] {
    value.to_le_bytes()
}

pub fn le32(value: u32) -> [u8; 4] {
    value.to_le_bytes()
}

/// asic_init: write the boot sclk, count a register up in a loop, call table 1, delay.
pub fn program() -> Image {
    let mut image = Image::new(0);
    let mut code = Vec::new();

    code.extend([OP_MOVE_REG, ATTR_PS_DWORD]);
    code.extend(le16(REG_SCLK));
    code.push(0);

    code.extend([OP_MOVE_WS, ATTR_IMM_DWORD, 0]);
    code.extend(le32(LOOP_COUNT));

    let loop_start = code.len();
    code.extend([OP_SUB_WS, ATTR_IMM_DWORD, 0]);
    code.extend(le32(1));
    code.extend([OP_ADD_REG, ATTR_IMM_DWORD]);
    code.extend(le16(REG_COUNTER));
    code.extend(le32(1));
    code.extend([OP_COMPARE_WS, ATTR_IMM_DWORD, 0]);
    code.extend(le32(0));
    code.push(OP_JUMP_NOT_EQUAL);
    code.extend(le16(code_offset(loop_start)));

    code.extend([OP_CALL_TABLE, 1]);
    code.extend([OP_DELAY_US, DELAY_US]);
    code.push(OP_EOT);
    image.table(0, 1, 8, &code);

    let mut helper = vec![OP_MOVE_REG, ATTR_IMM_DWORD];
    helper.extend(le16(REG_HELPER));
    helper.extend(le32(HELPER_VALUE));
    helper.push(OP_EOT);
    image.table(1, 0, 0, &helper);

    image
}
