//! Module: slate_xtx::recovery::mode1
//! Purpose: Navi 31 Mode1 ASIC reset with SMU primary trigger and PSP fallback.
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_device_mode1_reset, smu_v13_0_0_ppt.c
//! smu_v13_0_0_mode1_reset (debug mailbox), and psp_v11_0_mode1_reset's sOS command for
//! the PSP path (psp_v13_0 leaves that hook empty), Linux 7.4-rc6.
//! Architecture: recovery::ladder calls mode1_reset during the AsicReset state.
//! PCI state save, bus-master clear, sleep and PCI restore go through Mode1Bridge;
//! register handshakes go through Hardware to smu13, psp13 and nbio_4_3_0.

use crate::device::discovery::IpMap;
use crate::error::{Error, Result};
use crate::ip::{psp13, smu13, Hardware};
use crate::regs::nbio_4_3_0::RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE;

/// Bounded poll for RCC_CONFIG_MEMSIZE after PCI restore and bootloader ready (RC09).
pub const MEMSIZE_POLL_TIMEOUT_MS: u32 = 5_000;
pub const MEMSIZE_POLL_STEP_MS: u32 = 10;

/// PCI read of an unready or disconnected device returns all ones.
const PCI_INVALID_READ: u32 = u32::MAX;

/// Which firmware accepted the Mode1 reset request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode1Method {
    Smu,
    PspFallback,
}

/// PCI and sleep actions Mode1 reset asks the C bridge to perform.
pub trait Mode1Bridge {
    /// Caches PCI configuration space (pci_save_state).
    fn pci_save_state(&mut self) -> Result<()>;
    /// Clears PCI bus mastering so the card cannot DMA during reset (pci_clear_master).
    fn pci_clear_master(&mut self) -> Result<()>;
    /// Restores cached PCI configuration space after reset settles (pci_restore_state).
    fn pci_restore_state(&mut self) -> Result<()>;
    /// Sleeps in process context for milliseconds.
    fn sleep_ms(&mut self, milliseconds: u32);
}

/// Polls RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE until it reads a valid non-zero VRAM size.
pub fn poll_memsize<D: Hardware + Mode1Bridge + ?Sized>(device: &mut D) -> Result<u32> {
    let mut waited = 0u32;

    loop {
        if let Ok(value) = device.read(RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE) {
            if value != 0 && value != PCI_INVALID_READ {
                return Ok(value);
            }
        }

        if waited >= MEMSIZE_POLL_TIMEOUT_MS {
            return Err(Error::TimedOut);
        }

        device.sleep_ms(MEMSIZE_POLL_STEP_MS);
        waited = waited.saturating_add(MEMSIZE_POLL_STEP_MS);
    }
}

/// Runs the full Mode1 ASIC reset sequence (RC09), as amdgpu_device_mode1_reset: save PCI
/// state and clear bus mastering; when the SMU answers its health check, Mode1 goes
/// through its debug mailbox (the RAS fatal flag on PMFW 78.77+ after a fatal error) and
/// the PMFW gets 500 ms; otherwise the PSP sOS takes the Mode1 command, gets 500 ms and
/// reports completion. Then PCI state comes back, the bootloader and memsize are polled.
pub fn mode1_reset<H: Hardware + ?Sized, B: Mode1Bridge + ?Sized>(
    hw: &mut H,
    bridge: &mut B,
    fatal_error: bool,
    force_psp: bool,
) -> Result<Mode1Method> {
    mode1_reset_device(&mut Pair { hw, bridge }, fatal_error, force_psp)
}

/// The same sequence for one value that is both the registers and the PCI ops (the
/// probe's reset on init, which has a single bridge for both).
pub fn mode1_reset_device<D: Hardware + Mode1Bridge + ?Sized>(
    device: &mut D,
    fatal_error: bool,
    force_psp: bool,
) -> Result<Mode1Method> {
    // The health check also reads the PMFW version the parameter rule needs; fault
    // injection's force_psp treats the SMU as dead.
    let smu = if force_psp { Err(Error::NoDevice) } else { smu13::health_check(device) };

    device.pci_save_state()?;
    device.pci_clear_master()?;

    // The debug mailbox takes Mode1 even when the regular one rejects everything (after
    // PrepareMp1ForUnload, or a wedged PMFW), as amdgpu sends it with no health check; a
    // failed health check only costs the fatal-error parameter. psp_v13_0 has no Mode1
    // command: the psp_v11 one wedges the sOS on Navi 31 (seen on hardware 2026-12-10),
    // so the PSP path stays for fault injection only.
    let smu = if force_psp { smu } else { Ok(smu.unwrap_or(0)) };
    let method = match smu {
        Ok(pmfw_version) if smu13::mode1_reset(device, pmfw_version, fatal_error).is_ok() => {
            device.sleep_ms(smu13::MODE1_RESET_WAIT_MS);
            Mode1Method::Smu
        }
        _ => {
            psp13::mode1_reset(device)?;
            device.sleep_ms(psp13::PSP_MODE1_WAIT_MS);
            psp13::wait_mode1_done(device)?;
            Mode1Method::PspFallback
        }
    };

    device.pci_restore_state()?;
    psp13::wait_for_bootloader(device)?;
    poll_memsize(device)?;

    Ok(method)
}

/// Registers and PCI ops held as two values, seen as one device.
struct Pair<'a, H: Hardware + ?Sized, B: Mode1Bridge + ?Sized> {
    hw: &'a mut H,
    bridge: &'a mut B,
}

impl<H: Hardware + ?Sized, B: Mode1Bridge + ?Sized> Hardware for Pair<'_, H, B> {
    fn ip_map(&self) -> &IpMap {
        self.hw.ip_map()
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        self.hw.read_dword(dword)
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        self.hw.write_dword(dword, value)
    }

    fn delay_us(&mut self, microseconds: u32) {
        self.hw.delay_us(microseconds)
    }

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.hw.vram_fill64(offset, value, count)
    }
}

impl<H: Hardware + ?Sized, B: Mode1Bridge + ?Sized> Mode1Bridge for Pair<'_, H, B> {
    fn pci_save_state(&mut self) -> Result<()> {
        self.bridge.pci_save_state()
    }

    fn pci_clear_master(&mut self) -> Result<()> {
        self.bridge.pci_clear_master()
    }

    fn pci_restore_state(&mut self) -> Result<()> {
        self.bridge.pci_restore_state()
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        self.bridge.sleep_ms(milliseconds)
    }
}
