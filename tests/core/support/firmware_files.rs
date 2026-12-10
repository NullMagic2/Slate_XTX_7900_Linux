//! Module: tests::core::support::firmware_files
//! Purpose: synthetic Navi 31 firmware files and a firmware-only object bridge for tests.
//! Created: 2026-12-09
//! Architecture: tests/core/firmware.rs and tests/core/psp.rs build every file the
//! catalog requests with the header layouts of amdgpu_ucode.h, using the sizes and
//! versions of linux-firmware 20260319, and serve them by name through FakeFirmware.

#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use slate_xtx::error::{Error, Result};
use slate_xtx::firmware::catalog::names;
use slate_xtx::owners::objects::{CallbackFn, ObjectBridge};
use slate_xtx::owners::{OwnerKind, ReleaseFn};

pub const UCODE_ARRAY_OFFSET: usize = 0x100;

/// Versions of the reference firmware files (linux-firmware 20260319).
pub const PFP_VERSION: u32 = 2640;
pub const ME_VERSION: u32 = 2470;
pub const MEC_VERSION: u32 = 2680;
pub const MES_VERSION: u32 = 0x86;
pub const SOS_VERSION: u32 = 0x0031_0035;
pub const SMC_VERSION: u32 = 0x004e_8300;
pub const VCN_VERSION: u32 = 0x0911_8010;

/// enum psp_fw_type and enum ta_fw_type values.
pub const PSP_SOS: u32 = 1;
pub const PSP_SYS: u32 = 2;
pub const PSP_KDB: u32 = 3;
pub const PSP_TOC: u32 = 4;
pub const PSP_SPL: u32 = 5;
pub const PSP_RL: u32 = 6;
pub const TA_ASD: u32 = 1;
pub const TA_RAS: u32 = 3;
pub const TA_HDCP: u32 = 4;
pub const TA_DTM: u32 = 5;

fn put32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

/// A file with a common header; the payload after the header is filled with a pattern
/// derived from seed, so staged copies can be compared byte for byte.
pub fn common(
    total: usize,
    header_size: u32,
    major: u16,
    minor: u16,
    version: u32,
    ucode_size: u32,
    seed: u8,
) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..total).map(|index| (index as u8).wrapping_mul(31).wrapping_add(seed)).collect();
    bytes[..UCODE_ARRAY_OFFSET].fill(0);

    put32(&mut bytes, 0, total as u32);
    put32(&mut bytes, 4, header_size);
    put16(&mut bytes, 8, major);
    put16(&mut bytes, 10, minor);
    put32(&mut bytes, 16, version);
    put32(&mut bytes, 20, ucode_size);
    put32(&mut bytes, 24, UCODE_ARRAY_OFFSET as u32);

    bytes
}

/// A 2.0 packed file (SOS or TA): descriptors of (type, version, size), laid out in order.
pub fn packed_v2(bins: &[(u32, u32, u32)], version: u32, seed: u8) -> Vec<u8> {
    let payload: u32 = bins.iter().map(|bin| bin.2).sum();
    let total = UCODE_ARRAY_OFFSET + payload as usize;
    let mut bytes = common(total, 36, 2, 0, version, payload, seed);
    put32(&mut bytes, 32, bins.len() as u32);

    let mut offset = 0;
    for (index, (fw_type, fw_version, size)) in bins.iter().enumerate() {
        let at = 36 + index * 16;
        put32(&mut bytes, at, *fw_type);
        put32(&mut bytes, at + 4, *fw_version);
        put32(&mut bytes, at + 8, offset);
        put32(&mut bytes, at + 12, *size);
        offset += size;
    }

    bytes
}

/// The SOS file of the reference card: SYS, SOS, TOC, KDB, SPL and RL.
pub fn sos() -> Vec<u8> {
    packed_v2(
        &[
            (PSP_SYS, SOS_VERSION, 157_584),
            (PSP_SOS, SOS_VERSION, 99_200),
            (PSP_TOC, 0xc, 2304),
            (PSP_KDB, 0x0400_3100, 5888),
            (PSP_SPL, 0x0100_31c0, 672),
            (PSP_RL, 0x0700_1c00, 2400),
        ],
        SOS_VERSION,
        1,
    )
}

/// The TA file of the reference card: ASD, HDCP, DTM and RAS.
pub fn ta() -> Vec<u8> {
    packed_v2(
        &[
            (TA_ASD, 0x2100_0109, 205_056),
            (TA_HDCP, 0x1700_004d, 28_928),
            (TA_DTM, 0x1200_001d, 8448),
            (TA_RAS, 0x1b00_0205, 24_832),
        ],
        0,
        2,
    )
}

/// RS64 CP microcode (gfx header 2.0): ucode then a stack image.
pub fn gfx_v2(version: u32, ucode_size: u32, data_size: u32, seed: u8) -> Vec<u8> {
    let total = UCODE_ARRAY_OFFSET + (ucode_size + data_size) as usize;
    let mut bytes = common(total, 60, 2, 0, version, ucode_size + data_size, seed);
    put32(&mut bytes, 32, 0x1d);
    put32(&mut bytes, 36, ucode_size);
    put32(&mut bytes, 40, UCODE_ARRAY_OFFSET as u32);
    put32(&mut bytes, 44, data_size);
    put32(&mut bytes, 48, UCODE_ARRAY_OFFSET as u32 + ucode_size);

    bytes
}

/// RLC 2.3 with the reference card's section sizes.
pub fn rlc_v2_3() -> Vec<u8> {
    let rlc_g = 25_088u32;
    let sections = [
        (0x0a00u32, 0x6300u32),
        (0x8f20, 0x6d00),
        (0x10200, 0xfc20),
        (0x8200, 0x1fe20),
        (0x2200, 0x28020),
        (0x3200, 0x2a220),
    ];
    let total = 185_376;
    let mut bytes = common(total, 204, 2, 3, 0x80, rlc_g, 3);
    put32(&mut bytes, 32, 1);
    // save-restore lists: CNTL empty, GPM and SRM present
    put32(&mut bytes, 116, 0);
    put32(&mut bytes, 120, 0x6300);
    put32(&mut bytes, 132, sections[0].0);
    put32(&mut bytes, 136, sections[0].1);
    put32(&mut bytes, 148, sections[1].0);
    put32(&mut bytes, 152, sections[1].1);
    put32(&mut bytes, 156, sections[2].0);
    put32(&mut bytes, 160, sections[2].1);
    put32(&mut bytes, 164, sections[3].0);
    put32(&mut bytes, 168, sections[3].1);
    put32(&mut bytes, 172, 0x19);
    put32(&mut bytes, 180, sections[4].0);
    put32(&mut bytes, 184, sections[4].1);
    put32(&mut bytes, 188, 0x22);
    put32(&mut bytes, 196, sections[5].0);
    put32(&mut bytes, 200, sections[5].1);

    bytes
}

pub fn imu_v1() -> Vec<u8> {
    let iram = 0x10200u32;
    let dram = 0x10200u32;
    let mut bytes = common(UCODE_ARRAY_OFFSET + (iram + dram) as usize, 48, 1, 0, 0x0b1f_4b00, iram + dram, 4);
    put32(&mut bytes, 32, iram);
    put32(&mut bytes, 40, dram);

    bytes
}

/// MES 1.0 with the firmware version in dword 24 after the header union.
pub fn mes_v1(ucode_size: u32, data_size: u32, version: u32, seed: u8) -> Vec<u8> {
    let total = UCODE_ARRAY_OFFSET + (ucode_size + data_size) as usize;
    let mut bytes = common(total, 72, 1, 0, 0, ucode_size + data_size, seed);
    put32(&mut bytes, 36, ucode_size);
    put32(&mut bytes, 40, UCODE_ARRAY_OFFSET as u32);
    put32(&mut bytes, 48, data_size);
    put32(&mut bytes, 52, UCODE_ARRAY_OFFSET as u32 + ucode_size);
    put32(&mut bytes, UCODE_ARRAY_OFFSET + 96, 0x0010_0000 | version);

    bytes
}

/// SDMA 2.0: context thread at the payload start, control thread at an absolute offset.
pub fn sdma_v2() -> Vec<u8> {
    let mut bytes = common(34_560, 64, 2, 0, 0x1b, 34_304, 5);
    put32(&mut bytes, 32, 0x3c);
    put32(&mut bytes, 36, 0x4400);
    put32(&mut bytes, 48, 0x4500);
    put32(&mut bytes, 52, 0x4200);

    bytes
}

pub fn smc() -> Vec<u8> {
    common(292_452, 44, 2, 1, SMC_VERSION, 261_632, 6)
}

pub fn vcn() -> Vec<u8> {
    common(395_664, 32, 1, 0, VCN_VERSION, 395_408, 7)
}

pub fn dmcub() -> Vec<u8> {
    let mut bytes = common(284_432, 40, 1, 0, 0x0700_2f00, 284_176, 8);
    put32(&mut bytes, 32, 200_000);
    put32(&mut bytes, 36, 84_176);

    bytes
}

/// Every file the catalog requests for the reference card, by name.
pub fn navi31_files() -> HashMap<&'static str, Vec<u8>> {
    let mut files = HashMap::new();

    files.insert(names::PSP_SOS, sos());
    files.insert(names::PSP_TA, ta());
    files.insert(names::GC_PFP, gfx_v2(PFP_VERSION, 0x169a0, 0x22000, 9));
    files.insert(names::GC_ME, gfx_v2(ME_VERSION, 0x16000, 0x22000, 10));
    files.insert(names::GC_MEC, gfx_v2(MEC_VERSION, 0x30000, 0x22000, 11));
    files.insert(names::GC_RLC, rlc_v2_3());
    files.insert(names::GC_IMU, imu_v1());
    files.insert(names::GC_MES_SCHED, mes_v1(0x1f4f0, 0x20000, MES_VERSION, 12));
    files.insert(names::GC_MES_KIQ, mes_v1(0x1a000, 0x10000, 0x70, 13));
    files.insert(names::SDMA, sdma_v2());
    files.insert(names::SMU, smc());
    files.insert(names::VCN, vcn());
    files.insert(names::DMCUB, dmcub());

    files
}

fn release_nothing(_kind: OwnerKind, _handle: u64) {}

struct Served {
    files: HashMap<&'static str, Vec<u8>>,
    by_handle: HashMap<u64, Vec<u8>>,
    next: u64,
    requested: Vec<String>,
}

/// An object bridge that serves firmware files from memory and refuses everything else.
/// Clones share one store, as every KernelObjects value reaches the same kernel.
#[derive(Clone)]
pub struct FakeFirmware(Rc<RefCell<Served>>);

impl FakeFirmware {
    pub fn new(files: HashMap<&'static str, Vec<u8>>) -> FakeFirmware {
        FakeFirmware(Rc::new(RefCell::new(Served { files, by_handle: HashMap::new(), next: 1, requested: Vec::new() })))
    }

    /// Every name requested so far, in order.
    pub fn requested(&self) -> Vec<String> {
        self.0.borrow().requested.clone()
    }

    /// Images still held (requested and not yet released are not tracked separately).
    pub fn file(&self, name: &str) -> Option<Vec<u8>> {
        self.0.borrow().files.get(name).cloned()
    }
}

impl ObjectBridge for FakeFirmware {
    fn request_firmware(&mut self, name: &[u8]) -> Result<(u64, u64)> {
        let name = std::str::from_utf8(name).map_err(|_| Error::InvalidArgument)?;
        let mut served = self.0.borrow_mut();
        served.requested.push(name.to_string());
        let bytes = served.files.get(name).ok_or(Error::NoDevice)?.clone();
        let handle = served.next;
        served.next += 1;
        let size = bytes.len() as u64;
        served.by_handle.insert(handle, bytes);

        Ok((handle, size))
    }

    fn copy_firmware(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<()> {
        let served = self.0.borrow();
        let bytes = served.by_handle.get(&handle).ok_or(Error::InvalidArgument)?;
        let start = offset as usize;
        destination.copy_from_slice(&bytes[start..start + destination.len()]);

        Ok(())
    }

    fn alloc_dma_buffer(&mut self, _size: u64) -> Result<(u64, u64)> {
        Err(Error::OutOfMemory)
    }

    fn write_dma_buffer(&mut self, _handle: u64, _offset: u64, _source: &[u8]) -> Result<()> {
        Err(Error::InvalidArgument)
    }

    fn read_dma_buffer(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Err(Error::InvalidArgument)
    }

    fn alloc_dma_page(&mut self) -> Result<(u64, u64)> {
        Err(Error::OutOfMemory)
    }

    fn alloc_irq_vectors(&mut self, _minimum: u32, _maximum: u32) -> Result<(u64, u32)> {
        Err(Error::NoDevice)
    }

    fn request_irq(&mut self, _vectors: u64, _index: u32, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }

    fn create_work(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }

    fn queue_work(&mut self, _handle: u64) -> bool {
        false
    }

    fn create_timer(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }

    fn arm_timer(&mut self, _handle: u64, _delay_ns: u64) {}

    fn cancel_timer(&mut self, _handle: u64) -> bool {
        false
    }

    fn alloc_fence_context(&mut self) -> u64 {
        0
    }

    fn create_fence(&mut self, _context: u64, _seqno: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }

    fn signal_fence(&mut self, _handle: u64, _error: i32) {}

    fn fence_signaled(&mut self, _handle: u64) -> bool {
        false
    }

    fn create_buffer_object(&mut self, _drm: u64, _size: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }

    fn release_fn(&self) -> ReleaseFn {
        release_nothing
    }
}
