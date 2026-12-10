//! Module: slate_xtx::vbios::post
//! Purpose: decide whether the card needs posting and post it through asic_init.
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_device_need_post and amdgpu_device_asic_init,
//! psp_v13_0.c psp_v13_0_wait_for_bootloader, amdgpu_atomfirmware_asic_init, 7.4-rc6.
//! Architecture: device::probe calls need_post and then post with an AtomCard that reaches
//! registers through the bridge. Every wait here has a named timeout; a timeout is a
//! typed error that refuses the device instead of driving a half-posted GPU.

use super::atom::{AtomBios, AtomCard, AtomError, AtomExecutor};
use super::{
    firmware_info, scratch_needs_asic_init, FirmwareInfo, VbiosError, BIOS_SCRATCH_ASIC_INIT_REGISTER,
    COMMAND_ASIC_INIT,
};
use crate::device::discovery::IpMap;
use crate::regs::mp0_13_0_0::MP0_SMN_C2PMSG_35;
use crate::regs::{resolve, ResolveError};

/// The PSP bootloader sets bit 31 of C2PMSG_35, and clears every other bit, when ready.
pub const PSP_BOOTLOADER_READY: u32 = 0x8000_0000;
pub const PSP_BOOTLOADER_READY_MASK: u32 = 0xFFFF_FFFF;

/// psp_v13_0_wait_for_bootloader tries 10 times on MP0 13.0.0.
pub const PSP_BOOTLOADER_RETRIES: u32 = 10;

/// Each try lasts adev->usec_timeout, which defaults to AMDGPU_MAX_USEC_TIMEOUT.
pub const PSP_WAIT_TIMEOUT_US: u32 = 100_000;

/// Poll interval inside one try; upstream polls every microsecond.
pub const PSP_POLL_INTERVAL_US: u32 = 10;

/// asic_init_ps_allocation_v2_1: two parameter dwords and 16 reserved ones.
pub const ASIC_INIT_PS_DWORDS: usize = 18;

/// asic_init needs command table format 2, content 1 or later.
const ASIC_INIT_FORMAT_REVISION: u8 = 2;
const ASIC_INIT_MIN_CONTENT_REVISION: u8 = 1;

/// Each asic_init parameter packs a 24-bit clock in 10 kHz units and an 8-bit flag.
const CLOCK_FIELD_MASK: u32 = 0x00FF_FFFF;
const FLAG_FIELD_SHIFT: u32 = 24;

/// atom_asic_init_engine_flag and atom_asic_init_mem_flag values.
const B3_NORMAL_ENGINE_INIT: u32 = 0;
const B3_DRAM_SELF_REFRESH_EXIT: u32 = 0x20;

/// Why posting failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostError {
    PspBootloaderTimeout,
    MissingRegister(ResolveError),
    NoAsicInitTable,
    UnsupportedAsicInit(u8, u8),
    Vbios(VbiosError),
    Atom(AtomError),
}

/// True when BIOS scratch register 7 says asic_init has not run (need_post on CIK+).
pub fn need_post<C: AtomCard>(card: &mut C, info: &FirmwareInfo) -> Result<bool, PostError> {
    let register = info.scratch_register_start + BIOS_SCRATCH_ASIC_INIT_REGISTER;
    let value = card.reg_read(register).map_err(|error| PostError::Atom(AtomError::Register(error)))?;

    Ok(scratch_needs_asic_init(value))
}

/// Waits for the PSP bootloader, as amdgpu_device_asic_init does before asic_init on GC 11.
pub fn wait_for_psp_bootloader<C: AtomCard>(card: &mut C, map: &IpMap) -> Result<(), PostError> {
    let register = resolve(map, MP0_SMN_C2PMSG_35, 0).map_err(PostError::MissingRegister)?;
    let polls = PSP_WAIT_TIMEOUT_US / PSP_POLL_INTERVAL_US;

    for _ in 0..PSP_BOOTLOADER_RETRIES {
        for _ in 0..polls {
            let value = card.reg_read(register).map_err(|error| PostError::Atom(AtomError::Register(error)))?;

            if value & PSP_BOOTLOADER_READY_MASK == PSP_BOOTLOADER_READY {
                return Ok(());
            }

            card.delay_us(PSP_POLL_INTERVAL_US);
        }
    }

    Err(PostError::PspBootloaderTimeout)
}

/// Builds the asic_init v2.1 parameter space from the boot clocks.
pub fn asic_init_parameters(info: &FirmwareInfo, fb_reset: bool) -> [u32; ASIC_INIT_PS_DWORDS] {
    let memory_flag = if fb_reset { 0 } else { B3_DRAM_SELF_REFRESH_EXIT };
    let mut ps = [0u32; ASIC_INIT_PS_DWORDS];

    ps[0] = (info.bootup_sclk_10khz & CLOCK_FIELD_MASK) | B3_NORMAL_ENGINE_INIT << FLAG_FIELD_SHIFT;
    ps[1] = (info.bootup_mclk_10khz & CLOCK_FIELD_MASK) | memory_flag << FLAG_FIELD_SHIFT;

    ps
}

/// Runs asic_init through the interpreter, as amdgpu_atomfirmware_asic_init does.
pub fn asic_init<C: AtomCard>(
    bios: &AtomBios<'_>,
    card: &mut C,
    scratch: &mut [u32],
    ws_pool: &mut [u32],
    fb_reset: bool,
) -> Result<(), PostError> {
    let info = firmware_info(bios).map_err(PostError::Vbios)?;
    let table = bios.command_table(COMMAND_ASIC_INIT as usize).ok_or(PostError::NoAsicInitTable)?;
    let (format, content) = bios.revision(table).ok_or(PostError::NoAsicInitTable)?;

    if format != ASIC_INIT_FORMAT_REVISION || content < ASIC_INIT_MIN_CONTENT_REVISION {
        return Err(PostError::UnsupportedAsicInit(format, content));
    }

    let mut ps = asic_init_parameters(&info, fb_reset);
    let mut executor = AtomExecutor::new(bios, card, scratch, ws_pool);

    executor.execute_table(COMMAND_ASIC_INIT, &mut ps).map_err(PostError::Atom)
}

/// Posts the card: PSP bootloader wait, then asic_init with a framebuffer reset.
pub fn post<C: AtomCard>(
    bios: &AtomBios<'_>,
    map: &IpMap,
    card: &mut C,
    scratch: &mut [u32],
    ws_pool: &mut [u32],
) -> Result<(), PostError> {
    wait_for_psp_bootloader(card, map)?;

    asic_init(bios, card, scratch, ws_pool, true)
}
