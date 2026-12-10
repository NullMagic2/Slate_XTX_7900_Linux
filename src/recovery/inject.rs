//! Module: slate_xtx::recovery::inject
//! Purpose: fault injection for the recovery suites: the debugfs commands that hang one
//! ring class, halt MES, or force a full reset through the SMU or the PSP.
//! Created: 2026-12-09
//! Architecture: kernel/recovery.rs parses what root writes to the debugfs recovery file
//! and runs the command under the device lock. A hang is a kernel job whose IB waits on a
//! writeback dword nothing writes, so the watchdog and the ladder see a real stuck queue.

use crate::error::{Error, Result};
use crate::ip::{gfx11_rings, mes11, sdma6, Hardware};
use crate::owners::objects::ObjectBridge;
use crate::submit::ib::{write_ib, JobDesc};
use crate::submit::ring::{IbRef, RingType};
use crate::submit::sched::Scheduler;
use crate::submit::state::{SubmitState, RING_COMPUTE0, RING_GFX0, RING_SDMA0};
use crate::submit::{write_vram32, GpuMemory};

/// The longest command accepted.
pub const MAX_COMMAND_BYTES: usize = 32;
/// Dwords of a hang IB, padding included.
pub const HANG_IB_DW: usize = 8;
/// The value the hang waits for; the writeback dword holds zero and is never written.
pub const NEVER_WRITTEN: u32 = 0xDEAD_0001;
/// WAIT_REG_MEM poll interval of the CP hang, in the packet's units.
const CP_POLL_INTERVAL: u32 = 0x4;

/// One fault-injection command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Injection {
    /// A full reset, Mode1 through the SMU when it answers ("reset").
    Reset,
    /// A full reset with the SMU treated as dead, so Mode1 goes through the PSP.
    ResetThroughPsp,
    /// MES pipes halted: queue resets must see the failed health check ("halt-mes").
    HaltMes,
    /// A job that never finishes on the first ring of a class ("hang-gfx" and so on).
    Hang(RingType),
}

/// Parses a command; surrounding whitespace and a trailing newline are ignored.
pub fn parse(text: &[u8]) -> Result<Injection> {
    if text.len() > MAX_COMMAND_BYTES {
        return Err(Error::InvalidArgument);
    }

    match text.trim_ascii() {
        b"reset" => Ok(Injection::Reset),
        b"reset-psp" => Ok(Injection::ResetThroughPsp),
        b"halt-mes" => Ok(Injection::HaltMes),
        b"hang-gfx" => Ok(Injection::Hang(RingType::Gfx)),
        b"hang-compute" => Ok(Injection::Hang(RingType::Compute)),
        b"hang-sdma" => Ok(Injection::Hang(RingType::Sdma)),
        _ => Err(Error::InvalidArgument),
    }
}

/// The ring a hang of a class goes to.
pub fn hang_ring(class: RingType) -> Result<u32> {
    match class {
        RingType::Gfx => Ok(RING_GFX0),
        RingType::Compute => Ok(RING_COMPUTE0),
        RingType::Sdma => Ok(RING_SDMA0),
        _ => Err(Error::InvalidArgument),
    }
}

/// The IB of a hang: a wait for NEVER_WRITTEN at address, padded for the engine.
pub fn hang_ib(class: RingType, address: u64, ib: &mut [u32; HANG_IB_DW]) -> Result<usize> {
    let length = match class {
        RingType::Gfx => gfx11_rings::wait_memory(ib, true, address, NEVER_WRITTEN, CP_POLL_INTERVAL),
        RingType::Compute => gfx11_rings::wait_memory(ib, false, address, NEVER_WRITTEN, CP_POLL_INTERVAL),
        RingType::Sdma => sdma6::poll_memory(ib, address, NEVER_WRITTEN),
        _ => return Err(Error::InvalidArgument),
    };

    Ok(match class {
        RingType::Sdma => sdma6::pad_ib(ib, length),
        _ => gfx11_rings::pad_ib(ib, length),
    })
}

/// Pushes a hang onto the first ring of a class as a kernel job. Returns the writeback
/// slot the job polls, which the caller frees once recovery ran.
pub fn push_hang<H: Hardware + GpuMemory, B: ObjectBridge>(
    hw: &mut H,
    s: &mut SubmitState,
    sched: &mut Scheduler,
    bridge: &mut B,
    class: RingType,
) -> Result<u32> {
    let ring = hang_ring(class)?;
    if !s.is_ready(ring) {
        return Err(Error::NoDevice);
    }

    let slot = s.wb.get()?;
    let pushed = (|| {
        write_vram32(hw, s.wb.vram_offset(slot), 0)?;
        let mut words = [0u32; HANG_IB_DW];
        let length = hang_ib(class, s.wb.gpu_address(slot), &mut words)?;
        let ib = s.alloc_ib(length as u32)?;
        let desc = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: length as u32, flags: 0 });
        let pushed = write_ib(hw, &ib, &words[..length]).and_then(|()| sched.push_kernel(bridge, ring, &desc, ib));
        if pushed.is_err() {
            s.ib_pool.release(&ib);
        }
        pushed
    })();

    match pushed {
        Ok(_) => Ok(slot),
        Err(error) => {
            s.wb.free(slot);
            Err(error)
        }
    }
}

/// Halts both MES pipes, so the next health check times out (RC07 fault injection).
pub fn halt_mes<H: Hardware + ?Sized>(hw: &mut H, s: &SubmitState) -> Result<()> {
    mes11::enable(hw, &s.mes.firmware, false)
}
