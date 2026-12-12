//! Module: tests::core::support::psp_model
//! Purpose: a PSP 13 model for the unit suites: bootloader mailbox, sOS sign of life, the
//! KM ring and its fences, and the sparse VRAM the driver stages firmware in.
//! Created: 2026-12-09
//! Architecture: tests/core/psp.rs drives ip::psp13 against it directly; tests/core/device.rs
//! routes MP0 registers and VRAM byte copies of its bridge double through it, so a full
//! probe can load firmware. Answers as psp_v13_0 and the sOS do for a healthy part.

#![allow(dead_code)]

use std::collections::HashMap;

use slate_xtx::device::discovery::IpMap;
use slate_xtx::ip::psp13::{bootloader_cmd, gfx_cmd};
use slate_xtx::regs::mp0_13_0_0 as mp0;
use slate_xtx::regs::{resolve, Reg};

pub const PAGE: u64 = 4096;
/// TMR size the model reports for the TOC.
pub const TOC_TMR_SIZE: u32 = 0x80_0000;
/// sOS version the model reports in C2PMSG_58.
pub const SOS_VERSION_IN_HW: u32 = 0x0031_0035;

/// One ring command the model received: its id and the first command dwords.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Command {
    pub id: u32,
    pub args: [u32; 6],
}

pub struct PspModel {
    pub vram_start: u64,
    pub vram: HashMap<u64, Box<[u8; PAGE as usize]>>,
    /// System memory the GART maps: its first MC offset and its bytes, shared with the
    /// driver's DMA buffer so the model GPU and the CPU see the same contents.
    pub host: Option<(u64, std::rc::Rc<std::cell::RefCell<Vec<u8>>>)>,
    pub registers: HashMap<u32, u32>,
    pub reg35: u32,
    pub reg36: u32,
    pub reg58: u32,
    pub reg64: u32,
    pub reg67: u32,
    pub reg69: u32,
    pub reg70: u32,
    pub reg71: u32,
    pub reg81: u32,
    pub sos_alive: bool,
    sos_pending: bool,
    /// A hung sOS consumes no ring frames, so fences never signal.
    pub hang: bool,
    pub bootloader: Vec<(u32, u32)>,
    pub mailbox: Vec<u32>,
    pub commands: Vec<Command>,
}

impl PspModel {
    /// A model on the card described by map, whose VRAM starts at MC address vram_start.
    pub fn new(map: &IpMap, vram_start: u64) -> PspModel {
        let dword = |reg: Reg| resolve(map, reg, 0).unwrap();

        PspModel {
            vram_start,
            vram: HashMap::new(),
            host: None,
            registers: HashMap::new(),
            reg35: dword(mp0::MP0_SMN_C2PMSG_35),
            reg36: dword(mp0::MP0_SMN_C2PMSG_36),
            reg58: dword(mp0::MP0_SMN_C2PMSG_58),
            reg64: dword(mp0::MP0_SMN_C2PMSG_64),
            reg67: dword(mp0::MP0_SMN_C2PMSG_67),
            reg69: dword(mp0::MP0_SMN_C2PMSG_69),
            reg70: dword(mp0::MP0_SMN_C2PMSG_70),
            reg71: dword(mp0::MP0_SMN_C2PMSG_71),
            reg81: dword(mp0::MP0_SMN_C2PMSG_81),
            sos_alive: false,
            sos_pending: false,
            hang: false,
            bootloader: Vec::new(),
            mailbox: Vec::new(),
            commands: Vec::new(),
        }
    }

    fn is_mp0(&self, dword: u32) -> bool {
        [self.reg35, self.reg36, self.reg58, self.reg64, self.reg67, self.reg69, self.reg70, self.reg71, self.reg81]
            .contains(&dword)
    }

    /// The value of an MP0 mailbox register, or None for any other register.
    pub fn read(&mut self, dword: u32) -> Option<u32> {
        if !self.is_mp0(dword) {
            return None;
        }

        // The bootloader is always ready and the sOS mailbox always answers.
        if dword == self.reg35 || dword == self.reg64 {
            return Some(0x8000_0000);
        }

        if dword == self.reg58 {
            return Some(SOS_VERSION_IN_HW);
        }

        if dword == self.reg81 {
            // After LOAD_SOSDRV the first read still sees the old value, the next one life.
            if self.sos_pending {
                self.sos_pending = false;
                self.sos_alive = true;
                return Some(0);
            }

            return Some(self.sos_alive as u32);
        }

        Some(self.registers.get(&dword).copied().unwrap_or(0))
    }

    /// Takes a write to an MP0 mailbox register; false for any other register.
    pub fn write(&mut self, dword: u32, value: u32) -> bool {
        if !self.is_mp0(dword) {
            return false;
        }

        if dword == self.reg35 {
            let address = self.registers.get(&self.reg36).copied().unwrap_or(0);
            self.bootloader.push((value, address));

            if value == bootloader_cmd::LOAD_SOSDRV {
                self.sos_pending = true;
            }
        }

        if dword == self.reg64 {
            self.mailbox.push(value);
        }

        let old = self.registers.insert(dword, value).unwrap_or(0);

        if dword == self.reg67 {
            self.process_frame(old);
        }

        true
    }

    fn host_index(&self, offset: u64) -> Option<usize> {
        let (start, bytes) = self.host.as_ref()?;
        // The driver's own offsets into the pool carry its tag; the GPU's are MC addresses.
        let index = match slate_xtx::submit::host::host_offset(offset) {
            Some(index) => index,
            None => offset.checked_sub(*start)?,
        };

        (index < bytes.borrow().len() as u64).then_some(index as usize)
    }

    pub fn byte(&self, offset: u64) -> u8 {
        if let (Some(index), Some((_, bytes))) = (self.host_index(offset), self.host.as_ref()) {
            return bytes.borrow()[index];
        }
        self.vram.get(&(offset / PAGE)).map(|page| page[(offset % PAGE) as usize]).unwrap_or(0)
    }

    pub fn bytes(&self, offset: u64, length: usize) -> Vec<u8> {
        (0..length as u64).map(|index| self.byte(offset + index)).collect()
    }

    pub fn set(&mut self, offset: u64, bytes: &[u8]) {
        for (index, byte) in bytes.iter().enumerate() {
            let at = offset + index as u64;
            if let (Some(host), Some((_, bytes))) = (self.host_index(at), self.host.as_ref()) {
                bytes.borrow_mut()[host] = *byte;
                continue;
            }
            let page = self.vram.entry(at / PAGE).or_insert_with(|| Box::new([0; PAGE as usize]));
            page[(at % PAGE) as usize] = *byte;
        }
    }

    pub fn fill64(&mut self, offset: u64, value: u64, count: u64) {
        for index in 0..count {
            self.set(offset + index * 8, &value.to_le_bytes());
        }
    }

    pub fn u32_at(&self, offset: u64) -> u32 {
        let bytes = self.bytes(offset, 4);
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    fn to_offset(&self, mc: u64) -> u64 {
        mc - self.vram_start
    }

    /// Consumes the frame at the old write pointer and answers it, as the sOS does.
    fn process_frame(&mut self, old_wptr: u32) {
        if self.hang {
            return;
        }

        let ring_mc = ((self.registers.get(&self.reg70).copied().unwrap_or(0) as u64) << 32)
            | self.registers.get(&self.reg69).copied().unwrap_or(0) as u64;
        let frame_index = if old_wptr.is_multiple_of(1024) { 0 } else { old_wptr / 16 };
        let frame = self.to_offset(ring_mc) + frame_index as u64 * 64;
        let cmd_mc = ((self.u32_at(frame + 4) as u64) << 32) | self.u32_at(frame) as u64;
        let fence_mc = ((self.u32_at(frame + 16) as u64) << 32) | self.u32_at(frame + 12) as u64;
        let fence_value = self.u32_at(frame + 20);
        let cmd = self.to_offset(cmd_mc);

        let mut args = [0; 6];
        for (index, arg) in args.iter_mut().enumerate() {
            *arg = self.u32_at(cmd + 28 + index as u64 * 4);
        }

        let id = self.u32_at(cmd + 8);
        self.commands.push(Command { id, args });

        let serial = self.commands.len() as u32;
        let tmr_size = if id == gfx_cmd::LOAD_TOC { TOC_TMR_SIZE } else { 0 };
        self.set(cmd + 864, &0u32.to_le_bytes());
        self.set(cmd + 868, &(0x100 + serial).to_le_bytes());
        self.set(cmd + 872, &(0xA000_0000 + serial * 0x1000).to_le_bytes());
        self.set(cmd + 880, &tmr_size.to_le_bytes());
        let fence = self.to_offset(fence_mc);
        self.set(fence, &fence_value.to_le_bytes());
    }

    pub fn command_ids(&self) -> Vec<u32> {
        self.commands.iter().map(|command| command.id).collect()
    }

    /// The firmware types of every LOAD_IP_FW, in order.
    pub fn loaded_types(&self) -> Vec<u32> {
        self.commands
            .iter()
            .filter(|command| command.id == gfx_cmd::LOAD_IP_FW)
            .map(|command| command.args[3])
            .collect()
    }
}
