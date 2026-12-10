//! Module: slate_xtx::vbios::atom
//! Purpose: parse an ATOM BIOS image and execute its command tables.
//! Created: 2026-12-09
//! Ported from: amdgpu/atom.c, atom.h and include/atom-bits.h, Linux 7.4-rc6.
//! Architecture: vbios::post runs asic_init through this interpreter during probe. The
//! card (register access, delays, clock) comes from an AtomCard the caller supplies;
//! every byte read is bounds-checked, nested tables use an explicit frame stack instead
//! of recursion, and workspace comes from a caller-owned pool, so nothing is allocated.

use crate::error::Error;

/// ROM header layout from atom.h.
const ATOM_BIOS_MAGIC: u16 = 0xAA55;
const ATOM_ATI_MAGIC_PTR: usize = 0x30;
const ATOM_ATI_MAGIC: &[u8] = b" 761295520";
const ATOM_ROM_TABLE_PTR: usize = 0x48;
const ATOM_ROM_MAGIC_PTR: usize = 4;
const ATOM_ROM_MAGIC: &[u8] = b"ATOM";
const ATOM_ROM_CMD_PTR: usize = 0x1E;
const ATOM_ROM_DATA_PTR: usize = 0x20;
const ATOM_DATA_IIO_PTR: usize = 0x32;

/// Master tables start with a 4-byte common header, then one u16 offset per entry.
const MASTER_TABLE_HEADER_BYTES: usize = 4;

/// Command table header from atom.h: size (unused here), workspace, parameter space, code.
const ATOM_CT_WS_PTR: usize = 4;
const ATOM_CT_PS_PTR: usize = 5;
const ATOM_CT_PS_MASK: u8 = 0x7F;
const ATOM_CT_CODE_PTR: usize = 6;

/// Every table header carries format and content revisions after its size.
const TABLE_FORMAT_REVISION: usize = 2;
const TABLE_CONTENT_REVISION: usize = 3;

/// Opcode range and the end-of-table opcode.
const ATOM_OP_CNT: u8 = 127;
const ATOM_OP_EOT: u8 = 91;

const ATOM_CASE_MAGIC: u8 = 0x63;
const ATOM_CASE_END: u16 = 0x5A5A;

/// Operand classes.
const ATOM_ARG_REG: u8 = 0;
const ATOM_ARG_PS: u8 = 1;
const ATOM_ARG_WS: u8 = 2;
const ATOM_ARG_FB: u8 = 3;
const ATOM_ARG_ID: u8 = 4;
const ATOM_ARG_IMM: u8 = 5;
const ATOM_ARG_PLL: u8 = 6;
const ATOM_ARG_MC: u8 = 7;

/// Source alignments.
const ATOM_SRC_DWORD: u8 = 0;
const ATOM_SRC_WORD0: u8 = 1;
const ATOM_SRC_WORD16: u8 = 3;
const ATOM_SRC_BYTE0: u8 = 4;

/// Special workspace indices.
const ATOM_WS_QUOTIENT: u8 = 0x40;
const ATOM_WS_REMAINDER: u8 = 0x41;
const ATOM_WS_DATAPTR: u8 = 0x42;
const ATOM_WS_SHIFT: u8 = 0x43;
const ATOM_WS_OR_MASK: u8 = 0x44;
const ATOM_WS_AND_MASK: u8 = 0x45;
const ATOM_WS_FB_WINDOW: u8 = 0x46;
const ATOM_WS_ATTRIBUTES: u8 = 0x47;
const ATOM_WS_REGPTR: u8 = 0x48;

/// Indirect IO opcodes.
const ATOM_IIO_NOP: u8 = 0;
const ATOM_IIO_START: u8 = 1;
const ATOM_IIO_READ: u8 = 2;
const ATOM_IIO_WRITE: u8 = 3;
const ATOM_IIO_CLEAR: u8 = 4;
const ATOM_IIO_SET: u8 = 5;
const ATOM_IIO_MOVE_INDEX: u8 = 6;
const ATOM_IIO_MOVE_ATTR: u8 = 7;
const ATOM_IIO_MOVE_DATA: u8 = 8;
const ATOM_IIO_END: u8 = 9;
const ATOM_IIO_LEN: [usize; 10] = [1, 2, 3, 3, 3, 3, 4, 4, 4, 3];
const IIO_METHODS: usize = 256;

/// IO modes.
const ATOM_IO_MM: u32 = 0;
const ATOM_IO_PCI: u32 = 1;
const ATOM_IO_SYSIO: u32 = 2;
const ATOM_IO_IIO: u32 = 0x80;
const ATOM_IO_IIO_INDEX_MASK: u32 = 0x7F;
const ATOM_IO_WRITE_INDEX_MASK: u32 = 0xFF;

/// Port classes of the setport opcode.
const ATOM_PORT_ATI: u8 = 0;
const ATOM_PORT_PCI: u8 = 1;
const ATOM_PORT_SYSIO: u8 = 2;

/// Jump conditions.
const ATOM_COND_ABOVE: u8 = 0;
const ATOM_COND_ABOVEOREQUAL: u8 = 1;
const ATOM_COND_ALWAYS: u8 = 2;
const ATOM_COND_BELOW: u8 = 3;
const ATOM_COND_BELOWOREQUAL: u8 = 4;
const ATOM_COND_EQUAL: u8 = 5;
const ATOM_COND_NOTEQUAL: u8 = 6;

/// Delay units.
const ATOM_UNIT_MICROSEC: u8 = 0;
const ATOM_UNIT_MILLISEC: u8 = 1;

/// setdatablock values: 0 clears the block, 255 points it at the running table.
const DATA_BLOCK_NONE: u8 = 0;
const DATA_BLOCK_CURRENT_TABLE: u8 = 255;

/// What a read of an unset or out-of-range operand returns, as upstream.
const POISON: u32 = 0xCDCD_CDCD;

/// Attribute fields of an opcode's operand byte.
const ATTR_ARG_MASK: u8 = 7;
const ATTR_ALIGN_SHIFT: u8 = 3;
const ATTR_DST_ALIGN_SHIFT: u8 = 6;
const ATTR_DST_ALIGN_MASK: u8 = 3;
const ATTR_SRC_ALIGN_FIELD: u8 = 0x38;

const ATOM_ARG_MASK: [u32; 8] = [0xFFFF_FFFF, 0xFFFF, 0xFF_FF00, 0xFFFF_0000, 0xFF, 0xFF00, 0xFF_0000, 0xFF00_0000];
const ATOM_ARG_SHIFT: [u32; 8] = [0, 0, 8, 16, 0, 8, 16, 24];
const ATOM_DST_TO_SRC: [[u8; 4]; 8] =
    [[0, 0, 0, 0], [1, 2, 3, 0], [1, 2, 3, 0], [1, 2, 3, 0], [4, 5, 6, 7], [4, 5, 6, 7], [4, 5, 6, 7], [4, 5, 6, 7]];
const ATOM_DEF_DST: [u8; 8] = [0, 0, 1, 2, 0, 1, 2, 3];

/// Command table nesting limit (ATOM_EXECUTE_MAX_DEPTH).
pub const ATOM_EXECUTE_MAX_DEPTH: usize = 32;

/// A jump that keeps returning to the same target for this long aborts the table.
pub const ATOM_CMD_TIMEOUT_MS: u64 = 20_000;

/// A table's workspace size is one byte, so a frame needs at most 255 dwords.
pub const WS_DWORDS_PER_FRAME: usize = 256;

/// Workspace pool that covers the deepest allowed nesting.
pub const WS_POOL_DWORDS: usize = ATOM_EXECUTE_MAX_DEPTH * WS_DWORDS_PER_FRAME;

/// Why an image was rejected or a table failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomError {
    BadBiosMagic,
    BadAtiMagic,
    BadAtomMagic,
    /// A read fell outside the image.
    OutOfBounds,
    /// The command table index has no entry.
    MissingTable(u8),
    NestingTooDeep,
    StuckInLoop,
    WorkspaceExhausted,
    Register(Error),
}

/// The card the interpreter drives.
pub trait AtomCard {
    fn reg_read(&mut self, dword: u32) -> Result<u32, Error>;
    fn reg_write(&mut self, dword: u32, value: u32) -> Result<(), Error>;
    fn delay_us(&mut self, microseconds: u32);
    fn sleep_ms(&mut self, milliseconds: u32);
    fn now_ms(&mut self) -> u64;
}

/// A validated ATOM BIOS image and its master table locations.
pub struct AtomBios<'a> {
    bios: &'a [u8],
    cmd_table: usize,
    data_table: usize,
    iio: [u16; IIO_METHODS],
}

impl<'a> AtomBios<'a> {
    /// Checks the magics and indexes the indirect IO methods, as amdgpu_atom_parse does.
    pub fn parse(bios: &'a [u8]) -> Result<AtomBios<'a>, AtomError> {
        let mut parsed = AtomBios { bios, cmd_table: 0, data_table: 0, iio: [0; IIO_METHODS] };

        if parsed.u16(0)? != ATOM_BIOS_MAGIC {
            return Err(AtomError::BadBiosMagic);
        }

        if parsed.bytes(ATOM_ATI_MAGIC_PTR, ATOM_ATI_MAGIC.len())? != ATOM_ATI_MAGIC {
            return Err(AtomError::BadAtiMagic);
        }

        let base = parsed.u16(ATOM_ROM_TABLE_PTR)? as usize;

        if parsed.bytes(base + ATOM_ROM_MAGIC_PTR, ATOM_ROM_MAGIC.len())? != ATOM_ROM_MAGIC {
            return Err(AtomError::BadAtomMagic);
        }

        parsed.cmd_table = parsed.u16(base + ATOM_ROM_CMD_PTR)? as usize;
        parsed.data_table = parsed.u16(base + ATOM_ROM_DATA_PTR)? as usize;

        let iio_table = parsed.u16(parsed.data_table + ATOM_DATA_IIO_PTR)? as usize;
        parsed.index_iio(iio_table + MASTER_TABLE_HEADER_BYTES);

        Ok(parsed)
    }

    /// The whole image.
    pub fn image(&self) -> &'a [u8] {
        self.bios
    }

    pub fn u8(&self, offset: usize) -> Result<u8, AtomError> {
        self.bios.get(offset).copied().ok_or(AtomError::OutOfBounds)
    }

    pub fn u16(&self, offset: usize) -> Result<u16, AtomError> {
        Ok(self.u8(offset)? as u16 | (self.u8(offset + 1)? as u16) << 8)
    }

    pub fn u32(&self, offset: usize) -> Result<u32, AtomError> {
        Ok(self.u16(offset)? as u32 | (self.u16(offset + 2)? as u32) << 16)
    }

    fn bytes(&self, offset: usize, length: usize) -> Result<&'a [u8], AtomError> {
        self.bios.get(offset..offset.checked_add(length).ok_or(AtomError::OutOfBounds)?).ok_or(AtomError::OutOfBounds)
    }

    /// Records where each well-formed indirect IO method starts, as atom_index_iio does.
    fn index_iio(&mut self, mut base: usize) {
        while base + 1 < self.bios.len() && self.bios[base] == ATOM_IIO_START {
            let index = self.bios[base + 1] as usize;
            let start = base + 2;
            base += 2;

            while base < self.bios.len() && self.bios[base] != ATOM_IIO_END {
                match ATOM_IIO_LEN.get(self.bios[base] as usize) {
                    Some(length) => base += length,
                    None => return,
                }
            }

            if base >= self.bios.len() {
                return;
            }

            self.iio[index] = start as u16;
            base += ATOM_IIO_LEN[ATOM_IIO_END as usize];
        }
    }

    /// Offset of a data table from the master data table, or None when absent.
    pub fn data_table(&self, index: usize) -> Option<usize> {
        let offset = self.u16(self.data_table + MASTER_TABLE_HEADER_BYTES + 2 * index).ok()? as usize;

        if offset == 0 {
            None
        } else {
            Some(offset)
        }
    }

    /// Offset of a command table from the master command table, or None when absent.
    pub fn command_table(&self, index: usize) -> Option<usize> {
        let offset = self.u16(self.cmd_table + MASTER_TABLE_HEADER_BYTES + 2 * index).ok()? as usize;

        if offset == 0 {
            None
        } else {
            Some(offset)
        }
    }

    /// Format and content revision of a table at offset.
    pub fn revision(&self, offset: usize) -> Option<(u8, u8)> {
        Some((self.u8(offset + TABLE_FORMAT_REVISION).ok()?, self.u8(offset + TABLE_CONTENT_REVISION).ok()?))
    }
}

/// One executing command table. Offsets are 32-bit and workspace or parameter indices
/// 16-bit, so the 32-deep frame stack stays small on the kernel stack.
#[derive(Clone, Copy, Default)]
struct Frame {
    start: u32,
    ptr: u32,
    ps_base: u16,
    ps_shift: u16,
    ws_base: u16,
    ws_size: u16,
    last_jump: u32,
    last_jump_ms: u64,
}

/// Interpreter state shared by every table of one execute call (struct atom_context).
pub struct AtomExecutor<'p, 'a, C: AtomCard> {
    bios: &'p AtomBios<'a>,
    card: &'p mut C,
    scratch: &'p mut [u32],
    ws_pool: &'p mut [u32],
    frames: [Frame; ATOM_EXECUTE_MAX_DEPTH],
    depth: usize,
    data_block: u16,
    fb_base: u32,
    divmul: [u32; 2],
    io_attr: u16,
    reg_block: u16,
    shift: u8,
    cs_equal: bool,
    cs_above: bool,
    io_mode: u32,
}

impl<'p, 'a, C: AtomCard> AtomExecutor<'p, 'a, C> {
    /// scratch is the ATOM framebuffer scratch area; ws_pool needs WS_POOL_DWORDS dwords.
    pub fn new(
        bios: &'p AtomBios<'a>,
        card: &'p mut C,
        scratch: &'p mut [u32],
        ws_pool: &'p mut [u32],
    ) -> AtomExecutor<'p, 'a, C> {
        AtomExecutor {
            bios,
            card,
            scratch,
            ws_pool,
            frames: [Frame::default(); ATOM_EXECUTE_MAX_DEPTH],
            depth: 0,
            data_block: 0,
            fb_base: 0,
            divmul: [0; 2],
            io_attr: 0,
            reg_block: 0,
            shift: 0,
            cs_equal: false,
            cs_above: false,
            io_mode: ATOM_IO_MM,
        }
    }

    /// Runs command table index with the parameter space ps, as amdgpu_atom_execute_table.
    pub fn execute_table(&mut self, index: u8, ps: &mut [u32]) -> Result<(), AtomError> {
        self.data_block = 0;
        self.reg_block = 0;
        self.fb_base = 0;
        self.io_mode = ATOM_IO_MM;
        self.divmul = [0; 2];
        self.depth = 0;

        self.push_frame(index, 0)?;

        while self.depth > 0 {
            self.step(ps)?;
        }

        Ok(())
    }

    fn push_frame(&mut self, index: u8, ps_base: usize) -> Result<(), AtomError> {
        let base = self.bios.command_table(index as usize).ok_or(AtomError::MissingTable(index))?;

        if self.depth >= ATOM_EXECUTE_MAX_DEPTH {
            return Err(AtomError::NestingTooDeep);
        }

        let ws_size = self.bios.u8(base + ATOM_CT_WS_PTR)? as usize;
        let ps_bytes = (self.bios.u8(base + ATOM_CT_PS_PTR)? & ATOM_CT_PS_MASK) as usize;
        let ws_base = match self.depth {
            0 => 0,
            depth => self.frames[depth - 1].ws_base as usize + self.frames[depth - 1].ws_size as usize,
        };

        let workspace = self.ws_pool.get_mut(ws_base..ws_base + ws_size).ok_or(AtomError::WorkspaceExhausted)?;
        workspace.fill(0);

        self.frames[self.depth] = Frame {
            start: base as u32,
            ptr: (base + ATOM_CT_CODE_PTR) as u32,
            ps_base: ps_base as u16,
            ps_shift: (ps_bytes / 4) as u16,
            ws_base: ws_base as u16,
            ws_size: ws_size as u16,
            last_jump: 0,
            last_jump_ms: 0,
        };
        self.depth += 1;

        Ok(())
    }

    fn top(&self) -> Frame {
        self.frames[self.depth - 1]
    }

    /// Executes one opcode of the innermost table.
    fn step(&mut self, ps: &mut [u32]) -> Result<(), AtomError> {
        let mut ptr = self.top().ptr as usize;
        let op = self.bios.u8(ptr)?;
        ptr += 1;

        if op == 0 || op >= ATOM_OP_CNT {
            self.depth -= 1;
            return Ok(());
        }

        let (kind, arg) = OPCODES[op as usize];
        let depth_before = self.depth;
        self.run_op(kind, arg, &mut ptr, ps)?;

        // A calltable pushed a frame; the caller resumes after the call when it returns.
        let caller = depth_before - 1;
        self.frames[caller].ptr = ptr as u32;

        if op == ATOM_OP_EOT && self.depth == depth_before {
            self.depth -= 1;
        }

        Ok(())
    }

    fn read(&self, ptr: &mut usize, width: usize) -> Result<u32, AtomError> {
        let value = match width {
            1 => self.bios.u8(*ptr)? as u32,
            2 => self.bios.u16(*ptr)? as u32,
            _ => self.bios.u32(*ptr)?,
        };
        *ptr += width;

        Ok(value)
    }

    fn reg_read(&mut self, dword: u32) -> Result<u32, AtomError> {
        self.card.reg_read(dword).map_err(AtomError::Register)
    }

    fn reg_write(&mut self, dword: u32, value: u32) -> Result<(), AtomError> {
        self.card.reg_write(dword, value).map_err(AtomError::Register)
    }

    fn iio_execute(&mut self, mut base: usize, index: u32, data: u32) -> Result<u32, AtomError> {
        let mut temp = POISON;
        let bios = self.bios;
        let width_mask = |bits: u8| -> u32 { u32::MAX >> (32 - bits as u32) };

        while base + 3 < bios.image().len() {
            match bios.u8(base)? {
                ATOM_IIO_NOP => base += 1,
                ATOM_IIO_READ => {
                    temp = self.reg_read(bios.u16(base + 1)? as u32)?;
                    base += 3;
                }
                ATOM_IIO_WRITE => {
                    self.reg_write(bios.u16(base + 1)? as u32, temp)?;
                    base += 3;
                }
                ATOM_IIO_CLEAR => {
                    temp &= !(width_mask(bios.u8(base + 1)?) << bios.u8(base + 2)?);
                    base += 3;
                }
                ATOM_IIO_SET => {
                    temp |= width_mask(bios.u8(base + 1)?) << bios.u8(base + 2)?;
                    base += 3;
                }
                op @ (ATOM_IIO_MOVE_INDEX | ATOM_IIO_MOVE_DATA | ATOM_IIO_MOVE_ATTR) => {
                    let mask = width_mask(bios.u8(base + 1)?);
                    let source = match op {
                        ATOM_IIO_MOVE_INDEX => index,
                        ATOM_IIO_MOVE_DATA => data,
                        _ => self.io_attr as u32,
                    };
                    let to = bios.u8(base + 3)?;

                    temp &= !(mask << to);
                    temp |= ((source >> bios.u8(base + 2)?) & mask) << to;
                    base += 4;
                }
                ATOM_IIO_END => return Ok(temp),
                _ => return Ok(0),
            }
        }

        Ok(0)
    }

    fn ps_get(&self, ps: &[u32], index: usize) -> u32 {
        ps.get(self.top().ps_base as usize + index).copied().unwrap_or(POISON)
    }

    fn get_src_int(&mut self, attr: u8, ptr: &mut usize, saved: &mut u32, ps: &[u32]) -> Result<u32, AtomError> {
        let arg = attr & ATTR_ARG_MASK;
        let align = ((attr >> ATTR_ALIGN_SHIFT) & ATTR_ARG_MASK) as usize;

        let value = match arg {
            ATOM_ARG_REG => {
                let index = self.read(ptr, 2)? + self.reg_block as u32;

                match self.io_mode {
                    ATOM_IO_MM => self.reg_read(index)?,
                    ATOM_IO_PCI | ATOM_IO_SYSIO => return Ok(0),
                    mode => {
                        let method = self.bios.iio[(mode & ATOM_IO_IIO_INDEX_MASK) as usize] as usize;

                        if mode & ATOM_IO_IIO == 0 || method == 0 {
                            return Ok(0);
                        }

                        self.iio_execute(method, index, 0)?
                    }
                }
            }
            ATOM_ARG_PS => {
                let index = self.read(ptr, 1)? as usize;
                self.ps_get(ps, index)
            }
            ATOM_ARG_WS => {
                let index = self.read(ptr, 1)? as u8;

                match index {
                    ATOM_WS_QUOTIENT => self.divmul[0],
                    ATOM_WS_REMAINDER => self.divmul[1],
                    ATOM_WS_DATAPTR => self.data_block as u32,
                    ATOM_WS_SHIFT => self.shift as u32,
                    ATOM_WS_OR_MASK => 1u32.wrapping_shl(self.shift as u32),
                    ATOM_WS_AND_MASK => !1u32.wrapping_shl(self.shift as u32),
                    ATOM_WS_FB_WINDOW => self.fb_base,
                    ATOM_WS_ATTRIBUTES => self.io_attr as u32,
                    ATOM_WS_REGPTR => self.reg_block as u32,
                    _ => {
                        let frame = self.top();

                        if (index as usize) < frame.ws_size as usize {
                            self.ws_pool[frame.ws_base as usize + index as usize]
                        } else {
                            POISON
                        }
                    }
                }
            }
            ATOM_ARG_ID => {
                let index = self.read(ptr, 2)? as usize;
                self.bios.u32(index + self.data_block as usize)?
            }
            ATOM_ARG_FB => {
                let index = self.read(ptr, 1)? as usize;
                self.scratch.get(self.fb_base as usize / 4 + index).copied().unwrap_or(0)
            }
            ATOM_ARG_IMM => {
                let width = immediate_width(align as u8);
                return self.read(ptr, width);
            }
            _ => {
                // PLL and MC spaces do not exist on SOC15 and later; upstream reads 0.
                self.read(ptr, 1)?;
                0
            }
        };

        *saved = value;

        Ok((value & ATOM_ARG_MASK[align]) >> ATOM_ARG_SHIFT[align])
    }

    fn get_src(&mut self, attr: u8, ptr: &mut usize, ps: &[u32]) -> Result<u32, AtomError> {
        let mut saved = 0;

        self.get_src_int(attr, ptr, &mut saved, ps)
    }

    fn get_src_direct(&self, align: u8, ptr: &mut usize) -> Result<u32, AtomError> {
        self.read(ptr, immediate_width(align))
    }

    fn get_dst(&mut self, arg: u8, attr: u8, ptr: &mut usize, saved: &mut u32, ps: &[u32]) -> Result<u32, AtomError> {
        self.get_src_int(arg | dst_align(attr) << ATTR_ALIGN_SHIFT, ptr, saved, ps)
    }

    fn skip_dst(&self, arg: u8, attr: u8, ptr: &mut usize) -> Result<(), AtomError> {
        let align = dst_align(attr);

        *ptr += match arg {
            ATOM_ARG_REG | ATOM_ARG_ID => 2,
            ATOM_ARG_IMM => immediate_width(align),
            _ => 1,
        };

        Ok(())
    }

    fn put_dst(
        &mut self,
        arg: u8,
        attr: u8,
        ptr: &mut usize,
        value: u32,
        saved: u32,
        ps: &mut [u32],
    ) -> Result<(), AtomError> {
        let align = dst_align(attr) as usize;
        let merged = ((value << ATOM_ARG_SHIFT[align]) & ATOM_ARG_MASK[align]) | (saved & !ATOM_ARG_MASK[align]);

        match arg {
            ATOM_ARG_REG => {
                let index = self.read(ptr, 2)? + self.reg_block as u32;

                match self.io_mode {
                    // Register 0 is written shifted, exactly as atom_put_dst does.
                    ATOM_IO_MM if index == 0 => self.reg_write(index, merged << 2)?,
                    ATOM_IO_MM => self.reg_write(index, merged)?,
                    ATOM_IO_PCI | ATOM_IO_SYSIO => {}
                    mode => {
                        let method = self.bios.iio[(mode & ATOM_IO_WRITE_INDEX_MASK) as usize] as usize;

                        if mode & ATOM_IO_IIO != 0 && method != 0 {
                            self.iio_execute(method, index, merged)?;
                        }
                    }
                }
            }
            ATOM_ARG_PS => {
                let index = self.read(ptr, 1)? as usize;
                let at = self.top().ps_base as usize + index;

                if let Some(slot) = ps.get_mut(at) {
                    *slot = merged;
                }
            }
            ATOM_ARG_WS => {
                let index = self.read(ptr, 1)? as u8;

                match index {
                    ATOM_WS_QUOTIENT => self.divmul[0] = merged,
                    ATOM_WS_REMAINDER => self.divmul[1] = merged,
                    ATOM_WS_DATAPTR => self.data_block = merged as u16,
                    ATOM_WS_SHIFT => self.shift = merged as u8,
                    ATOM_WS_OR_MASK | ATOM_WS_AND_MASK => {}
                    ATOM_WS_FB_WINDOW => self.fb_base = merged,
                    ATOM_WS_ATTRIBUTES => self.io_attr = merged as u16,
                    ATOM_WS_REGPTR => self.reg_block = merged as u16,
                    _ => {
                        let frame = self.top();

                        if (index as usize) < frame.ws_size as usize {
                            self.ws_pool[frame.ws_base as usize + index as usize] = merged;
                        }
                    }
                }
            }
            ATOM_ARG_FB => {
                let index = self.read(ptr, 1)? as usize;

                if let Some(slot) = self.scratch.get_mut(self.fb_base as usize / 4 + index) {
                    *slot = merged;
                }
            }
            _ => {
                // PLL and MC writes go nowhere on SOC15 and later.
                self.read(ptr, 1)?;
            }
        }

        Ok(())
    }

    /// The read-modify-write shape shared by add, and, or, sub and xor.
    fn arithmetic(
        &mut self,
        arg: u8,
        ptr: &mut usize,
        ps: &mut [u32],
        apply: fn(u32, u32) -> u32,
    ) -> Result<(), AtomError> {
        let attr = self.read(ptr, 1)? as u8;
        let mut dptr = *ptr;
        let mut saved = 0;
        let dst = self.get_dst(arg, attr, ptr, &mut saved, ps)?;
        let src = self.get_src(attr, ptr, ps)?;

        self.put_dst(arg, attr, &mut dptr, apply(dst, src), saved, ps)
    }

    fn run_op(&mut self, kind: OpKind, arg: u8, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        match kind {
            OpKind::Add => self.arithmetic(arg, ptr, ps, u32::wrapping_add),
            OpKind::Sub => self.arithmetic(arg, ptr, ps, u32::wrapping_sub),
            OpKind::And => self.arithmetic(arg, ptr, ps, |dst, src| dst & src),
            OpKind::Or => self.arithmetic(arg, ptr, ps, |dst, src| dst | src),
            OpKind::Xor => self.arithmetic(arg, ptr, ps, |dst, src| dst ^ src),
            OpKind::Move => self.op_move(arg, ptr, ps),
            OpKind::Clear => self.op_clear(arg, ptr, ps),
            OpKind::Compare | OpKind::Test => self.op_compare(kind, arg, ptr, ps),
            OpKind::Mul | OpKind::Div | OpKind::Mul32 | OpKind::Div32 => self.op_muldiv(kind, arg, ptr, ps),
            OpKind::Mask => self.op_mask(arg, ptr, ps),
            OpKind::ShiftLeft | OpKind::ShiftRight => self.op_shift_byte(kind, arg, ptr, ps),
            OpKind::Shl | OpKind::Shr => self.op_shift_full(kind, arg, ptr, ps),
            OpKind::Jump => self.op_jump(arg, ptr),
            OpKind::Switch => self.op_switch(ptr, ps),
            OpKind::CallTable => {
                let index = self.read(ptr, 1)? as u8;
                let caller = self.top();

                if self.bios.command_table(index as usize).is_some() {
                    self.frames[self.depth - 1].ptr = *ptr as u32;
                    self.push_frame(index, caller.ps_base as usize + caller.ps_shift as usize)?;
                }

                Ok(())
            }
            OpKind::Delay => {
                let count = self.read(ptr, 1)?;

                if arg == ATOM_UNIT_MICROSEC {
                    self.card.delay_us(count);
                } else {
                    self.card.sleep_ms(count);
                }

                Ok(())
            }
            OpKind::SetPort => {
                match arg {
                    ATOM_PORT_ATI => {
                        let port = self.read(ptr, 2)?;
                        self.io_mode = if port == 0 { ATOM_IO_MM } else { ATOM_IO_IIO | port };
                    }
                    ATOM_PORT_PCI => {
                        self.io_mode = ATOM_IO_PCI;
                        *ptr += 1;
                    }
                    _ => {
                        self.io_mode = ATOM_IO_SYSIO;
                        *ptr += 1;
                    }
                }

                Ok(())
            }
            OpKind::SetRegBlock => {
                self.reg_block = self.read(ptr, 2)? as u16;
                Ok(())
            }
            OpKind::SetFbBase => {
                let attr = self.read(ptr, 1)? as u8;
                self.fb_base = self.get_src(attr, ptr, ps)?;
                Ok(())
            }
            OpKind::SetDataBlock => {
                let index = self.read(ptr, 1)? as u8;

                self.data_block = match index {
                    DATA_BLOCK_NONE => 0,
                    DATA_BLOCK_CURRENT_TABLE => self.top().start as u16,
                    _ => self.bios.data_table(index as usize).unwrap_or(0) as u16,
                };

                Ok(())
            }
            OpKind::ProcessDs => {
                let length = self.read(ptr, 2)? as usize;
                *ptr += length;
                Ok(())
            }
            OpKind::PostCard | OpKind::Debug => {
                *ptr += 1;
                Ok(())
            }
            OpKind::Eot | OpKind::Nop | OpKind::Beep | OpKind::Repeat | OpKind::SaveReg | OpKind::RestoreReg => Ok(()),
        }
    }

    fn op_move(&mut self, arg: u8, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        let attr = self.read(ptr, 1)? as u8;
        let mut dptr = *ptr;
        let mut saved = POISON;

        if (attr >> ATTR_ALIGN_SHIFT) & ATTR_ARG_MASK != ATOM_SRC_DWORD {
            self.get_dst(arg, attr, ptr, &mut saved, ps)?;
        } else {
            self.skip_dst(arg, attr, ptr)?;
        }

        let src = self.get_src(attr, ptr, ps)?;
        self.put_dst(arg, attr, &mut dptr, src, saved, ps)
    }

    fn op_clear(&mut self, arg: u8, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        let raw = self.read(ptr, 1)? as u8 & ATTR_SRC_ALIGN_FIELD;
        let attr = raw | ATOM_DEF_DST[(raw >> ATTR_ALIGN_SHIFT) as usize] << ATTR_DST_ALIGN_SHIFT;
        let mut dptr = *ptr;
        let mut saved = 0;

        self.get_dst(arg, attr, ptr, &mut saved, ps)?;
        self.put_dst(arg, attr, &mut dptr, 0, saved, ps)
    }

    fn op_compare(&mut self, kind: OpKind, arg: u8, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        let attr = self.read(ptr, 1)? as u8;
        let mut saved = 0;
        let dst = self.get_dst(arg, attr, ptr, &mut saved, ps)?;
        let src = self.get_src(attr, ptr, ps)?;

        if kind == OpKind::Test {
            self.cs_equal = dst & src == 0;
        } else {
            self.cs_equal = dst == src;
            self.cs_above = dst > src;
        }

        Ok(())
    }

    fn op_muldiv(&mut self, kind: OpKind, arg: u8, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        let attr = self.read(ptr, 1)? as u8;
        let mut saved = 0;
        let dst = self.get_dst(arg, attr, ptr, &mut saved, ps)?;
        let src = self.get_src(attr, ptr, ps)?;

        match kind {
            OpKind::Mul => self.divmul[0] = dst.wrapping_mul(src),
            OpKind::Mul32 => {
                let product = dst as u64 * src as u64;
                self.divmul = [product as u32, (product >> u32::BITS) as u32];
            }
            OpKind::Div if src != 0 => self.divmul = [dst / src, dst % src],
            OpKind::Div32 if src != 0 => {
                let quotient = ((self.divmul[1] as u64) << u32::BITS | dst as u64) / src as u64;
                self.divmul = [quotient as u32, (quotient >> u32::BITS) as u32];
            }
            _ => self.divmul = [0, 0],
        }

        Ok(())
    }

    fn op_mask(&mut self, arg: u8, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        let attr = self.read(ptr, 1)? as u8;
        let mut dptr = *ptr;
        let mut saved = 0;
        let dst = self.get_dst(arg, attr, ptr, &mut saved, ps)?;
        let mask = self.get_src_direct((attr >> ATTR_ALIGN_SHIFT) & ATTR_ARG_MASK, ptr)?;
        let src = self.get_src(attr, ptr, ps)?;

        self.put_dst(arg, attr, &mut dptr, (dst & mask) | src, saved, ps)
    }

    fn op_shift_byte(&mut self, kind: OpKind, arg: u8, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        let raw = self.read(ptr, 1)? as u8 & ATTR_SRC_ALIGN_FIELD;
        let attr = raw | ATOM_DEF_DST[(raw >> ATTR_ALIGN_SHIFT) as usize] << ATTR_DST_ALIGN_SHIFT;
        let mut dptr = *ptr;
        let mut saved = 0;
        let dst = self.get_dst(arg, attr, ptr, &mut saved, ps)?;
        let shift = self.get_src_direct(ATOM_SRC_BYTE0, ptr)?;
        let shifted = if kind == OpKind::ShiftLeft { dst.wrapping_shl(shift) } else { dst.wrapping_shr(shift) };

        self.put_dst(arg, attr, &mut dptr, shifted, saved, ps)
    }

    fn op_shift_full(&mut self, kind: OpKind, arg: u8, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        let attr = self.read(ptr, 1)? as u8;
        let mut dptr = *ptr;
        let mut saved = 0;
        let align = dst_align(attr) as usize;

        // These ops work on the whole destination register, not the aligned field.
        self.get_dst(arg, attr, ptr, &mut saved, ps)?;
        let shift = self.get_src(attr, ptr, ps)?;
        let shifted = if kind == OpKind::Shl { saved.wrapping_shl(shift) } else { saved.wrapping_shr(shift) };
        let field = (shifted & ATOM_ARG_MASK[align]) >> ATOM_ARG_SHIFT[align];

        self.put_dst(arg, attr, &mut dptr, field, saved, ps)
    }

    fn op_jump(&mut self, arg: u8, ptr: &mut usize) -> Result<(), AtomError> {
        let target = self.read(ptr, 2)? as usize;
        let execute = match arg {
            ATOM_COND_ABOVE => self.cs_above,
            ATOM_COND_ABOVEOREQUAL => self.cs_above || self.cs_equal,
            ATOM_COND_ALWAYS => true,
            ATOM_COND_BELOW => !(self.cs_above || self.cs_equal),
            ATOM_COND_BELOWOREQUAL => !self.cs_above,
            ATOM_COND_EQUAL => self.cs_equal,
            ATOM_COND_NOTEQUAL => !self.cs_equal,
            _ => false,
        };

        if !execute {
            return Ok(());
        }

        let now = self.card.now_ms();
        let frame = &mut self.frames[self.depth - 1];
        let destination = frame.start as usize + target;

        // A table that keeps jumping to the same place for 20 s is stuck: abort it.
        if frame.last_jump as usize == destination {
            if now.saturating_sub(frame.last_jump_ms) > ATOM_CMD_TIMEOUT_MS {
                return Err(AtomError::StuckInLoop);
            }
        } else {
            frame.last_jump = destination as u32;
            frame.last_jump_ms = now;
        }

        *ptr = destination;

        Ok(())
    }

    fn op_switch(&mut self, ptr: &mut usize, ps: &mut [u32]) -> Result<(), AtomError> {
        let attr = self.read(ptr, 1)? as u8;
        let src = self.get_src(attr, ptr, ps)?;

        while self.bios.u16(*ptr)? != ATOM_CASE_END {
            if self.bios.u8(*ptr)? != ATOM_CASE_MAGIC {
                return Ok(());
            }

            *ptr += 1;
            let value = self.get_src((attr & ATTR_SRC_ALIGN_FIELD) | ATOM_ARG_IMM, ptr, ps)?;
            let target = self.bios.u16(*ptr)? as usize;

            if value == src {
                *ptr = self.top().start as usize + target;
                return Ok(());
            }

            *ptr += 2;
        }

        *ptr += 2;

        Ok(())
    }
}

fn dst_align(attr: u8) -> u8 {
    ATOM_DST_TO_SRC[((attr >> ATTR_ALIGN_SHIFT) & ATTR_ARG_MASK) as usize]
        [((attr >> ATTR_DST_ALIGN_SHIFT) & ATTR_DST_ALIGN_MASK) as usize]
}

fn immediate_width(align: u8) -> usize {
    match align {
        ATOM_SRC_DWORD => 4,
        ATOM_SRC_WORD0..=ATOM_SRC_WORD16 => 2,
        _ => 1,
    }
}

/// What each opcode does; the argument says which operand space or condition it uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpKind {
    Move,
    And,
    Or,
    ShiftLeft,
    ShiftRight,
    Mul,
    Div,
    Add,
    Sub,
    SetPort,
    SetRegBlock,
    SetFbBase,
    Compare,
    Switch,
    Jump,
    Test,
    Delay,
    CallTable,
    Repeat,
    Clear,
    Nop,
    Eot,
    Mask,
    PostCard,
    Beep,
    SaveReg,
    RestoreReg,
    SetDataBlock,
    Xor,
    Shl,
    Shr,
    Debug,
    ProcessDs,
    Mul32,
    Div32,
}

/// The six operand spaces most opcodes come in, in opcode order.
const SPACES: [u8; 6] = [ATOM_ARG_REG, ATOM_ARG_PS, ATOM_ARG_WS, ATOM_ARG_FB, ATOM_ARG_PLL, ATOM_ARG_MC];

/// Jump conditions in opcode order.
const JUMPS: [u8; 7] = [
    ATOM_COND_ALWAYS,
    ATOM_COND_EQUAL,
    ATOM_COND_BELOW,
    ATOM_COND_ABOVE,
    ATOM_COND_BELOWOREQUAL,
    ATOM_COND_ABOVEOREQUAL,
    ATOM_COND_NOTEQUAL,
];

/// One opcode per entry in the order of opcode_table in atom.c. Each entry is the
/// operation and how many consecutive opcodes it covers with the given arguments.
const LAYOUT: [(OpKind, &[u8]); 35] = [
    (OpKind::Move, &SPACES),
    (OpKind::And, &SPACES),
    (OpKind::Or, &SPACES),
    (OpKind::ShiftLeft, &SPACES),
    (OpKind::ShiftRight, &SPACES),
    (OpKind::Mul, &SPACES),
    (OpKind::Div, &SPACES),
    (OpKind::Add, &SPACES),
    (OpKind::Sub, &SPACES),
    (OpKind::SetPort, &[ATOM_PORT_ATI, ATOM_PORT_PCI, ATOM_PORT_SYSIO]),
    (OpKind::SetRegBlock, &[0]),
    (OpKind::SetFbBase, &[0]),
    (OpKind::Compare, &SPACES),
    (OpKind::Switch, &[0]),
    (OpKind::Jump, &JUMPS),
    (OpKind::Test, &SPACES),
    (OpKind::Delay, &[ATOM_UNIT_MILLISEC, ATOM_UNIT_MICROSEC]),
    (OpKind::CallTable, &[0]),
    (OpKind::Repeat, &[0]),
    (OpKind::Clear, &SPACES),
    (OpKind::Nop, &[0]),
    (OpKind::Eot, &[0]),
    (OpKind::Mask, &SPACES),
    (OpKind::PostCard, &[0]),
    (OpKind::Beep, &[0]),
    (OpKind::SaveReg, &[0]),
    (OpKind::RestoreReg, &[0]),
    (OpKind::SetDataBlock, &[0]),
    (OpKind::Xor, &SPACES),
    (OpKind::Shl, &SPACES),
    (OpKind::Shr, &SPACES),
    (OpKind::Debug, &[0]),
    (OpKind::ProcessDs, &[0]),
    (OpKind::Mul32, &[ATOM_ARG_PS, ATOM_ARG_WS]),
    (OpKind::Div32, &[ATOM_ARG_PS, ATOM_ARG_WS]),
];

const fn build_opcodes() -> [(OpKind, u8); ATOM_OP_CNT as usize] {
    let mut table = [(OpKind::Nop, 0u8); ATOM_OP_CNT as usize];
    let mut opcode = 1;
    let mut group = 0;

    while group < LAYOUT.len() {
        let (kind, args) = LAYOUT[group];
        let mut index = 0;

        while index < args.len() {
            table[opcode] = (kind, args[index]);
            opcode += 1;
            index += 1;
        }

        group += 1;
    }

    assert!(opcode == ATOM_OP_CNT as usize);
    assert!(matches!(table[ATOM_OP_EOT as usize].0, OpKind::Eot));
    table
}

/// Opcode table; entry 0 is unused because opcode 0 ends a table.
static OPCODES: [(OpKind, u8); ATOM_OP_CNT as usize] = build_opcodes();
