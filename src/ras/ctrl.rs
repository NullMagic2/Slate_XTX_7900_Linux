//! Module: slate_xtx::ras::ctrl
//! Purpose: the text commands of debugfs ras/ras_ctrl: enable, disable and inject for a
//! RAS block, retire_page and check_address, parsed as upstream's sscanf patterns do.
//! Created: 2026-12-09
//! Ported from: amdgpu_ras.c amdgpu_ras_debugfs_ctrl_parse_data, ras_block_string and
//! amdgpu_ras_find_block_id_by_name, Linux 7.4-rc6.
//! Architecture: kernel/observe.rs parses a write with parse and carries the command out
//! (feature bits in crate::ras, injection through the PSP RAS TA). Text commands come
//! first; a write that is not text is read as the binary struct ras_debug_if.

use crate::error::{Error, Result};

/// ras_block_string, indexed by AMDGPU_RAS_BLOCK__*.
pub const BLOCK_NAMES: [&str; 20] = [
    "umc",
    "sdma",
    "gfx",
    "mmhub",
    "athub",
    "pcie_bif",
    "hdp",
    "xgmi_wafl",
    "df",
    "smn",
    "sem",
    "mp0",
    "mp1",
    "fuse",
    "mca",
    "vcn",
    "jpeg",
    "ih",
    "mpio",
    "mmsch",
];

/// AMDGPU_RAS_ERROR__* (the TA uses the same values).
pub const ERROR_SINGLE_CORRECTABLE: u32 = 2;
pub const ERROR_MULTI_UNCORRECTABLE: u32 = 4;
pub const ERROR_POISON: u32 = 8;

/// The text parser reads at most 64 bytes of the write; the binary form is a whole
/// struct ras_debug_if (a 72-byte ras_inject_if union, then op, padded to 80).
pub const MAX_COMMAND_BYTES: usize = 64;
pub const DEBUG_IF_BYTES: usize = 80;
/// The text check: four non-zero leading bytes mean "text that matched nothing".
const TEXT_PROBE_BYTES: usize = 4;
mod debug_if {
    pub const BLOCK: usize = 0;
    pub const TYPE: usize = 4;
    pub const SUB_BLOCK: usize = 8;
    pub const ADDRESS: usize = 48;
    pub const VALUE: usize = 56;
    pub const INSTANCE_MASK: usize = 64;
    pub const OP: usize = 72;
}
/// struct ras_debug_if op values.
const OP_DISABLE: i32 = 0;
const OP_ENABLE: i32 = 1;
const OP_INJECT: i32 = 2;
const OP_RETIRE_PAGE: i32 = 3;
const OP_CHECK_ADDRESS: i32 = 4;
const BLOCK_NAME_MAX: usize = 32;
const ERROR_NAME_MAX: usize = 8;
const HEX_PREFIX: &[u8] = b"0x";
const HEX_RADIX: u32 = 16;
const DECIMAL_RADIX: u32 = 10;

/// One ras_ctrl command (struct ras_debug_if with its op).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Disable { block: u32 },
    Enable { block: u32, error: u32 },
    Inject { block: u32, error: u32, sub_block: u32, address: u64, value: u64, instance_mask: u32 },
    RetirePage { address: u64 },
    CheckAddress { address: u64, value: u64 },
}

fn block_id(name: &[u8]) -> Result<u32> {
    if name.len() > BLOCK_NAME_MAX {
        return Err(Error::InvalidArgument);
    }
    BLOCK_NAMES
        .iter()
        .position(|known| known.as_bytes() == name)
        .map(|index| index as u32)
        .ok_or(Error::InvalidArgument)
}

/// Only ue, ce and poison are accepted, matched on their prefix as memcmp does.
fn error_type(name: &[u8]) -> Result<u32> {
    let name = name.get(..name.len().min(ERROR_NAME_MAX)).unwrap_or(&[]);
    if name.starts_with(b"ue") {
        Ok(ERROR_MULTI_UNCORRECTABLE)
    } else if name.starts_with(b"ce") {
        Ok(ERROR_SINGLE_CORRECTABLE)
    } else if name.starts_with(b"poison") {
        Ok(ERROR_POISON)
    } else {
        Err(Error::InvalidArgument)
    }
}

/// One unsigned number in a radix, the whole token, without overflow.
fn number(digits: &[u8], radix: u32) -> Result<u64> {
    if digits.is_empty() {
        return Err(Error::InvalidArgument);
    }
    digits.iter().try_fold(0u64, |value, byte| {
        let digit = (*byte as char).to_digit(radix).ok_or(Error::InvalidArgument)?;
        value.checked_mul(radix as u64).and_then(|value| value.checked_add(digit as u64)).ok_or(Error::InvalidArgument)
    })
}

/// The numbers of one pattern: every one with 0x (the hex pattern) or none (decimal).
fn numbers<const N: usize>(tokens: &[&[u8]], required: usize) -> Result<([u64; N], usize)> {
    if tokens.len() < required || tokens.len() > N {
        return Err(Error::InvalidArgument);
    }
    let hex = tokens.first().is_some_and(|token| token.starts_with(HEX_PREFIX));
    let mut values = [0u64; N];
    for (slot, token) in values.iter_mut().zip(tokens) {
        *slot = if hex {
            number(token.strip_prefix(HEX_PREFIX).ok_or(Error::InvalidArgument)?, HEX_RADIX)?
        } else {
            number(token, DECIMAL_RADIX)?
        };
    }
    Ok((values, tokens.len()))
}

fn contains(text: &[u8], word: &[u8]) -> bool {
    text.windows(word.len()).any(|window| window == word)
}

/// amdgpu_ras_debugfs_ctrl_parse_data: a text command, else, when the write does not
/// start with four non-zero bytes and holds a whole ras_debug_if, the binary form.
/// Works on bytes, so no step can panic on a character boundary.
pub fn parse(bytes: &[u8]) -> Result<Command> {
    let head = bytes.get(..bytes.len().min(MAX_COMMAND_BYTES)).unwrap_or(&[]);
    if let Some(command) = parse_text(head) {
        return command;
    }
    let text_like = head.len() >= TEXT_PROBE_BYTES && head[..TEXT_PROBE_BYTES].iter().all(|byte| *byte != 0);
    if text_like || bytes.len() < DEBUG_IF_BYTES {
        return Err(Error::InvalidArgument);
    }
    parse_binary(&bytes[..DEBUG_IF_BYTES])
}

fn field_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn field_u64(bytes: &[u8], at: usize) -> u64 {
    field_u32(bytes, at) as u64 | (field_u32(bytes, at + 4) as u64) << u32::BITS
}

/// The binary struct ras_debug_if; the block and type are taken as written, as upstream.
fn parse_binary(bytes: &[u8]) -> Result<Command> {
    let block = field_u32(bytes, debug_if::BLOCK);
    let error = field_u32(bytes, debug_if::TYPE);
    let address = field_u64(bytes, debug_if::ADDRESS);
    let value = field_u64(bytes, debug_if::VALUE);
    match field_u32(bytes, debug_if::OP) as i32 {
        OP_DISABLE => Ok(Command::Disable { block }),
        OP_ENABLE => Ok(Command::Enable { block, error }),
        OP_INJECT => Ok(Command::Inject {
            block,
            error,
            sub_block: field_u32(bytes, debug_if::SUB_BLOCK),
            address,
            value,
            instance_mask: field_u32(bytes, debug_if::INSTANCE_MASK),
        }),
        OP_RETIRE_PAGE => Ok(Command::RetirePage { address }),
        OP_CHECK_ADDRESS => Ok(Command::CheckAddress { address, value }),
        _ => Err(Error::InvalidArgument),
    }
}

/// The text patterns; None when none of them matched.
fn parse_text(bytes: &[u8]) -> Option<Result<Command>> {
    let text = bytes.split(|byte| *byte == 0).next().unwrap_or(&[]);
    let mut tokens: [&[u8]; 8] = [&[]; 8];
    let mut count = 0;
    for token in text.split(|byte| byte.is_ascii_whitespace()).filter(|token| !token.is_empty()) {
        if count == tokens.len() {
            return Some(Err(Error::InvalidArgument));
        }
        tokens[count] = token;
        count += 1;
    }
    let tokens = &tokens[..count];
    let first = tokens.first().copied().unwrap_or(&[]);

    if first == b"disable" && tokens.len() >= 2 {
        return Some(block_id(tokens[1]).map(|block| Command::Disable { block }));
    }
    if first == b"enable" && tokens.len() >= 3 {
        return Some(enable(tokens[1], tokens[2]));
    }
    if first == b"inject" && tokens.len() >= 3 {
        return Some(inject(tokens));
    }
    if contains(text, b"retire_page") {
        return Some(
            numbers::<1>(tokens.get(1..2).unwrap_or(&[]), 1)
                .map(|(values, _)| Command::RetirePage { address: values[0] }),
        );
    }
    if contains(text, b"check_address") {
        return Some(
            numbers::<2>(tokens.get(1..3).unwrap_or(&[]), 2)
                .map(|(values, _)| Command::CheckAddress { address: values[0], value: values[1] }),
        );
    }
    None
}

fn enable(block: &[u8], error: &[u8]) -> Result<Command> {
    Ok(Command::Enable { block: block_id(block)?, error: error_type(error)? })
}

fn inject(tokens: &[&[u8]]) -> Result<Command> {
    let (block, error) = (block_id(tokens[1])?, error_type(tokens[2])?);
    let (values, given) = numbers::<4>(&tokens[3..], 3)?;
    let small = |value: u64| u32::try_from(value).map_err(|_| Error::InvalidArgument);
    Ok(Command::Inject {
        block,
        error,
        sub_block: small(values[0])?,
        address: values[1],
        value: values[2],
        instance_mask: if given == 4 { small(values[3])? } else { 0 },
    })
}
