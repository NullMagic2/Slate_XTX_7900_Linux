//! Module: slate_xtx::submit::irq
//! Purpose: routes decoded interrupt vectors to their handlers: CP end-of-pipe and SDMA
//! traps to the ring's fence driver, CP faults to queue recovery, VM faults (including
//! retry soft-ring delegation) to MM07, thermal/SMU events to smu13, and RAS fatal
//! interrupts to full recovery.
//! Created: 2026-12-09
//! Ported from: amdgpu_irq.c amdgpu_irq_dispatch, gfx_v11_0.c (eop, priv_reg, priv_inst,
//! bad_op, rlc_gc_fed), sdma_v6_0_process_trap_irq, gmc_v11_0_process_interrupt,
//! smu_v13_0_irq_process and ih_v6_0_self_irq, Linux 7.4-rc6.
//! Architecture: a fixed source table instead of registered callbacks; the IH block
//! drains primary, ring 1 and the soft ring and hands every IV here under the device lock.

use super::state::{SubmitState, RING_JPEG, RING_SDMA0, RING_VCN0};
use super::GpuMemory;
use crate::display::irq::{self as display_irq, DisplayIrq, DisplayIrqQueue, DISPLAY_IRQ_QUEUE};
use crate::error::Result;
use crate::ip::gfx11::{
    self, IH_CLIENT_GRBM_CP, SRC_CP_BAD_OPCODE, SRC_CP_EOP, SRC_CP_PRIV_INSTR_FAULT, SRC_CP_PRIV_REG_FAULT,
};
use crate::ip::ih6::{IhRingId, IvEntry, RETRY_CAM_DOORBELL};
use crate::ip::smu13::{self, SmuIrqEvent, SmuIrqState, IH_CLIENT_THM};
use crate::ip::vmhub::{GFXHUB_REGS, MMHUB_REGS};
use crate::ip::Hardware;
use crate::ip::{jpeg4, vcn4};
use crate::kfd::interrupt::{self as kfd_irq, KfdIrqQueue};
use crate::owners::objects::ObjectBridge;

/// SOC21 IH clients and sources outside GFX and SMU's own tables (soc21_ih_clientid).
pub const IH_CLIENT_IH: u32 = 0x00;
pub const IH_CLIENT_RLC: u32 = 0x07;
pub const IH_CLIENT_GFX: u32 = 0x0a;
pub const IH_CLIENT_VMC: u32 = 0x12;
pub const IH_CLIENT_DF: u32 = 0x17;
pub const IH_CLIENT_MP0: u32 = 0x1e;

pub const SRC_SDMA_TRAP: u32 = 49;
/// GFX_11_0_0__SRCID__SDMA_FENCE: a user-queue fence of an SDMA user queue.
pub const SRC_SDMA_FENCE: u32 = 67;
/// The MES micro engine in an EOP ring_id; its EOPs carry MES messages, not fences.
const MES_EOP_ME: u32 = 3;
/// GPU page faults: VMC (MMHUB) and UTCL2 (GFXHUB) both use source 0.
pub const SRC_VM_FAULT: u32 = 0;
/// Fatal RAS interrupts (IQ06): RLC GC FED (GFX_11_0_0__SRCID__RLC_GC_FED_INTERRUPT,
/// client GFX), the UMC ECC interrupt gmc_v11_0 registers on client DF source 0, and
/// MP0 uncorrectable RAS errors.
pub const SRC_RLC_GC_FED: u32 = 128;
pub const SRC_DF_ECC: u32 = 0;
pub const SRC_MP0_RAS_ERROR: u32 = 1;
/// The retry CAM index of a retry fault is in the low 10 bits of src_data[2].
const RETRY_CAM_INDEX_MASK: u32 = 0x3ff;

/// Fault source data bits (AMDGPU_GMC9_FAULT_SOURCE_DATA_RETRY and _WRITE).
pub const FAULT_SOURCE_DATA_RETRY: u32 = 0x80;
pub const FAULT_SOURCE_DATA_WRITE: u32 = 0x20;
/// The low bit of VM_L2_PROTECTION_FAULT_CNTL clears the latched status.
const FAULT_CNTL_CLEAR_STATUS: u32 = 1;

/// Bounded per-service queues for faults, SMU alerts and retry-fault storm filtering.
pub const VM_FAULT_QUEUE: usize = 8;
pub const CP_FAULT_QUEUE: usize = 8;
pub const SMU_EVENT_QUEUE: usize = 8;
const RETRY_FILTER_SLOTS: usize = 16;

/// Source of a fatal RAS interrupt that triggers full recovery with source RAS (IQ06).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasSource {
    RlcGcFed,
    /// UMC ECC reported through DF (gmc_v11_0 ecc_irq).
    DfEcc,
    Mp0Ras,
}

/// Decoded fatal RAS interrupt details (IQ06).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasFault {
    pub source: RasSource,
    pub client_id: u32,
    pub src_id: u32,
    pub node_id: u32,
    pub data: u32,
}

/// What one vector did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrqOutcome {
    /// A ring's fences moved; the scheduler may run more work on it.
    Fence(u32),
    /// The fence sequence did not move, or the ring is currently being reset.
    Quiet(u32),
    /// A command stream fault on a ring (privileged register, instruction, opcode).
    Fault(Fault),
    /// IH ring 1 has new vectors to drain (ih_v6_0_self_irq).
    DrainRing1(u32),
    /// A non-retry or soft-ring GPU page fault; MM07 records it and the job fails.
    VmFault(VmFault),
    /// A retry VM fault seen on primary/ring 1 that must be delegated to the soft ring.
    RetryFaultDelegate(IvEntry),
    /// A duplicate retry VM fault suppressed by the storm filter.
    RetryFaultFiltered,
    /// A thermal, GPIO19 AC/DC or MP1 notification handled by smu13 (IQ05).
    Smu(SmuIrqEvent),
    /// A fatal RAS error (RLC GC FED or DF ECC) requiring RAS-driven recovery (IQ06).
    FatalRas(RasFault),
    /// A display controller vector, queued for kernel/dm (M10).
    Display,
    /// A user queue's fence interrupt, by doorbell index (amdgpu_userq_process_fence_irq).
    UserQueueFence(u32),
    /// A source nothing handles yet.
    Unhandled,
}

/// A decoded GPU page fault (gmc_v11_0_process_interrupt).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmFault {
    /// True on the MMHUB, false on the GFXHUB.
    pub mmhub: bool,
    pub vmid: u32,
    pub pasid: u32,
    pub address: u64,
    pub status: u32,
    pub write: bool,
    pub retry: bool,
    /// The scheduler's VM id (file index + 1) that held the VMID, 0 when unknown;
    /// filled by the caller from the scheduler.
    pub vm_id: u64,
}

/// A CP command stream fault (amdgpu_gfx_handle_priv_fault).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    pub kind: FaultKind,
    pub vmid: u32,
    pub pasid: u32,
    pub src_data: [u32; 4],
    pub me: u32,
    pub pipe: u32,
    pub queue: u32,
    pub ring: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    PrivilegedRegister,
    PrivilegedInstruction,
    BadOpcode,
}

/// Compact key for filtering repeated retry faults during a fault storm (IQ04).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RetryFaultKey {
    valid: bool,
    vmid: u32,
    pasid: u32,
    address: u64,
}

/// Counters and pending events the debug report, memory manager and recovery read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IrqStats {
    pub fences: u64,
    pub faults: u64,
    pub unhandled: u64,
    /// (client_id, src_id, ring_id, src_data[0]) of the latest vector nothing consumed,
    /// KFD's included, for the debugfs report.
    pub last_unhandled: Option<(u32, u32, u32, u32)>,
    pub last_fault: Option<Fault>,
    pub vm_faults: u64,
    pub retry_delegated: u64,
    pub retry_filtered: u64,
    pub ras_faults: u64,
    pub last_ras: Option<RasFault>,
    pub smu: SmuIrqState,
    /// Faults not yet handed to memory and the scheduler; a storm overwrites the oldest.
    pub pending_vm_faults: [Option<VmFault>; VM_FAULT_QUEUE],
    /// CP faults not yet handed to queue recovery; deduplicated per ring (IQ03).
    pub pending_cp_faults: [Option<Fault>; CP_FAULT_QUEUE],
    /// Thermal/SMU events not yet logged by the kernel layer (IQ05).
    pub pending_smu_events: [Option<SmuIrqEvent>; SMU_EVENT_QUEUE],
    /// Most recent fatal RAS interrupt not yet consumed by recovery (IQ06).
    pub pending_ras_fault: Option<RasFault>,
    /// Display vectors for kernel/dm, handed over after the device lock is dropped (M10).
    pub display: DisplayIrqQueue,
    /// Vectors for KFD (signals, faults, bad opcodes of KFD queues), handed to the KFD
    /// work after the device lock is dropped (M15).
    pub kfd: KfdIrqQueue,
    retry_filter: [RetryFaultKey; RETRY_FILTER_SLOTS],
    retry_filter_next: usize,
}

impl IrqStats {
    pub const EMPTY: IrqStats = IrqStats {
        fences: 0,
        faults: 0,
        unhandled: 0,
        last_unhandled: None,
        last_fault: None,
        vm_faults: 0,
        retry_delegated: 0,
        retry_filtered: 0,
        ras_faults: 0,
        last_ras: None,
        smu: SmuIrqState::EMPTY,
        pending_vm_faults: [None; VM_FAULT_QUEUE],
        pending_cp_faults: [None; CP_FAULT_QUEUE],
        pending_smu_events: [None; SMU_EVENT_QUEUE],
        pending_ras_fault: None,
        display: DisplayIrqQueue::EMPTY,
        kfd: KfdIrqQueue::EMPTY,
        retry_filter: [RetryFaultKey { valid: false, vmid: 0, pasid: 0, address: 0 }; RETRY_FILTER_SLOTS],
        retry_filter_next: 0,
    };

    /// Takes the queued VM faults, oldest first.
    pub fn take_vm_faults(&mut self) -> [Option<VmFault>; VM_FAULT_QUEUE] {
        core::mem::replace(&mut self.pending_vm_faults, [None; VM_FAULT_QUEUE])
    }

    /// Takes the queued CP faults awaiting queue recovery, oldest first (IQ03).
    pub fn take_cp_faults(&mut self) -> [Option<Fault>; CP_FAULT_QUEUE] {
        core::mem::replace(&mut self.pending_cp_faults, [None; CP_FAULT_QUEUE])
    }

    /// Takes the queued SMU/thermal events awaiting logging (IQ05).
    pub fn take_smu_events(&mut self) -> [Option<SmuIrqEvent>; SMU_EVENT_QUEUE] {
        core::mem::replace(&mut self.pending_smu_events, [None; SMU_EVENT_QUEUE])
    }

    /// Takes the queued display vectors, oldest first (M10).
    pub fn take_display_irqs(&mut self) -> [Option<DisplayIrq>; DISPLAY_IRQ_QUEUE] {
        self.display.take()
    }

    /// Takes a pending fatal RAS fault that needs RAS-driven full recovery (IQ06).
    pub fn take_ras_fault(&mut self) -> Option<RasFault> {
        self.pending_ras_fault.take()
    }

    /// Clears the retry-fault storm filter (called after a reset or soft-ring drain).
    pub fn clear_retry_filter(&mut self) {
        self.retry_filter = [RetryFaultKey { valid: false, vmid: 0, pasid: 0, address: 0 }; RETRY_FILTER_SLOTS];
        self.retry_filter_next = 0;
    }

    fn queue_vm_fault(&mut self, fault: VmFault) {
        self.vm_faults += 1;

        match self.pending_vm_faults.iter_mut().find(|slot| slot.is_none()) {
            Some(slot) => *slot = Some(fault),
            None => {
                self.pending_vm_faults.rotate_left(1);
                self.pending_vm_faults[VM_FAULT_QUEUE - 1] = Some(fault);
            }
        }
    }

    /// Queues a CP fault unless a fault for the same ring is already pending (IQ03).
    fn queue_cp_fault(&mut self, fault: Fault) {
        self.faults += 1;
        self.last_fault = Some(fault);

        if self.pending_cp_faults.iter().flatten().any(|existing| existing.ring == fault.ring) {
            return;
        }

        match self.pending_cp_faults.iter_mut().find(|slot| slot.is_none()) {
            Some(slot) => *slot = Some(fault),
            None => {
                self.pending_cp_faults.rotate_left(1);
                self.pending_cp_faults[CP_FAULT_QUEUE - 1] = Some(fault);
            }
        }
    }

    fn queue_smu_event(&mut self, event: SmuIrqEvent) {
        match self.pending_smu_events.iter_mut().find(|slot| slot.is_none()) {
            Some(slot) => *slot = Some(event),
            None => {
                self.pending_smu_events.rotate_left(1);
                self.pending_smu_events[SMU_EVENT_QUEUE - 1] = Some(event);
            }
        }
    }

    /// Returns true if this retry fault is a duplicate of one already cached (IQ04).
    fn filter_retry_fault(&mut self, entry: &IvEntry) -> bool {
        let address = decode_fault_address(entry);
        let key = RetryFaultKey { valid: true, vmid: entry.vmid, pasid: entry.pasid, address };

        if self.retry_filter.contains(&key) {
            self.retry_filtered += 1;
            return true;
        }

        self.retry_filter[self.retry_filter_next] = key;
        self.retry_filter_next = (self.retry_filter_next + 1) % RETRY_FILTER_SLOTS;
        self.retry_delegated += 1;
        false
    }
}

fn decode_fault_address(entry: &IvEntry) -> u64 {
    ((entry.src_data[0] as u64) << 12) | (((entry.src_data[1] & 0xf) as u64) << 44)
}

/// gmc_v11_0_process_interrupt: decodes the address, reads and clears the hub's fault
/// status. Retry faults seen on primary or ring 1 delegate to the 16 KiB soft ring;
/// from the soft ring they are acknowledged in the retry CAM (amdgpu_gmc_handle_retry_fault
/// writes the CAM index to its doorbell) so the hardware can raise that fault again,
/// then reported like any fault, since no Slate VM recovers faults by filling PTEs.
fn vm_fault<M: Hardware + GpuMemory + ?Sized>(
    hw: &mut M,
    stats: &mut IrqStats,
    ring_id: IhRingId,
    entry: &IvEntry,
) -> Result<IrqOutcome> {
    let retry = entry.src_data[1] & FAULT_SOURCE_DATA_RETRY != 0;

    if retry && ring_id != IhRingId::Soft {
        if stats.filter_retry_fault(entry) {
            return Ok(IrqOutcome::RetryFaultFiltered);
        }
        return Ok(IrqOutcome::RetryFaultDelegate(*entry));
    }

    if retry {
        hw.write_doorbell32(RETRY_CAM_DOORBELL, entry.src_data[2] & RETRY_CAM_INDEX_MASK)?;
    }

    let mmhub = entry.client_id == IH_CLIENT_VMC;
    let hub = if mmhub { &MMHUB_REGS } else { &GFXHUB_REGS };
    let address = decode_fault_address(entry);

    // A dummy read first, so the GFX status register has caught up (fast GRBM interface).
    if !mmhub {
        hw.read(hub.fault_status)?;
    }

    let status = hw.read(hub.fault_status)?;
    let control = hw.read(hub.fault_cntl)?;
    hw.write(hub.fault_cntl, control | FAULT_CNTL_CLEAR_STATUS)?;

    Ok(IrqOutcome::VmFault(VmFault {
        mmhub,
        vmid: entry.vmid,
        pasid: entry.pasid,
        address,
        status,
        write: entry.src_data[1] & FAULT_SOURCE_DATA_WRITE != 0,
        retry,
        vm_id: 0,
    }))
}

/// amdgpu_irq_dispatch for every Navi 31 source Slate handles, using Primary as default ring.
pub fn dispatch<M: GpuMemory + Hardware + ?Sized, B: ObjectBridge>(
    mem: &mut M,
    bridge: &mut B,
    s: &mut SubmitState,
    stats: &mut IrqStats,
    entry: &IvEntry,
) -> Result<IrqOutcome> {
    dispatch_from_ring(mem, bridge, s, stats, IhRingId::Primary, entry)
}

/// Ring-aware amdgpu_irq_dispatch: primary/ring 1 delegate retry faults to the soft ring,
/// while vectors read from the soft ring run the VM fault handler directly.
pub fn dispatch_from_ring<M: GpuMemory + Hardware + ?Sized, B: ObjectBridge>(
    mem: &mut M,
    bridge: &mut B,
    s: &mut SubmitState,
    stats: &mut IrqStats,
    ring_id: IhRingId,
    entry: &IvEntry,
) -> Result<IrqOutcome> {
    let outcome = match (entry.client_id, entry.src_id) {
        // gfx_v11_0_eop_irq: a kernel ring by (me, pipe, queue); otherwise the doorbell in
        // src_data[0] names a user queue. MES's own EOPs are messages, not fences.
        (IH_CLIENT_GRBM_CP, SRC_CP_EOP) => match gfx11::eop_ring(s, entry.ring_id) {
            Some(ring) => process_ring(mem, bridge, s, ring)?,
            None if (entry.ring_id & 0x0c) >> 2 != MES_EOP_ME && entry.src_data[0] != 0 => {
                IrqOutcome::UserQueueFence(entry.src_data[0])
            }
            None => IrqOutcome::Unhandled,
        },
        // sdma_v6_0_process_fence_irq: the doorbell is in SDMA0_QUEUE0_DOORBELL_OFFSET form.
        (IH_CLIENT_GFX, SRC_SDMA_FENCE) if entry.src_data[0] != 0 => IrqOutcome::UserQueueFence(
            crate::regs::gc_11_0_0::sdma0_queue0_doorbell_offset::OFFSET.get(entry.src_data[0]),
        ),
        (IH_CLIENT_GRBM_CP, SRC_CP_PRIV_REG_FAULT) => fault(s, FaultKind::PrivilegedRegister, entry),
        (IH_CLIENT_GRBM_CP, SRC_CP_PRIV_INSTR_FAULT) => fault(s, FaultKind::PrivilegedInstruction, entry),
        (IH_CLIENT_GRBM_CP, SRC_CP_BAD_OPCODE) => fault(s, FaultKind::BadOpcode, entry),
        (IH_CLIENT_GFX, SRC_RLC_GC_FED) => ras_fault(RasSource::RlcGcFed, entry),
        (IH_CLIENT_DF, SRC_DF_ECC) => ras_fault(RasSource::DfEcc, entry),
        (IH_CLIENT_MP0, SRC_MP0_RAS_ERROR) => ras_fault(RasSource::Mp0Ras, entry),
        (IH_CLIENT_GFX, SRC_SDMA_TRAP) => {
            let queue = entry.ring_id & 0xf;
            let instance = (entry.ring_id & 0xf0) >> 4;

            if instance > 1 || queue != 0 {
                IrqOutcome::Unhandled
            } else {
                process_ring(mem, bridge, s, RING_SDMA0 + instance)?
            }
        }
        // vcn_v4_0_process_interrupt and jpeg_v4_0_process_interrupt: the traps.
        (client, vcn4::SRC_UVD_ENC_GENERAL_PURPOSE) if client == vcn4::IH_CLIENT_VCN[0] => {
            process_ring(mem, bridge, s, RING_VCN0)?
        }
        (client, vcn4::SRC_UVD_ENC_GENERAL_PURPOSE) if client == vcn4::IH_CLIENT_VCN[1] => {
            process_ring(mem, bridge, s, RING_VCN0 + 1)?
        }
        (jpeg4::IH_CLIENT_JPEG, jpeg4::SRC_JPEG_DECODE) => process_ring(mem, bridge, s, RING_JPEG)?,
        (display_irq::IH_CLIENT_DCE, source) => {
            stats.display.push(source, entry.src_data[0]);
            IrqOutcome::Display
        }
        (IH_CLIENT_IH, 0) if entry.ring_id == 1 => IrqOutcome::DrainRing1(entry.src_data[0]),
        (IH_CLIENT_VMC, SRC_VM_FAULT) | (IH_CLIENT_GFX, SRC_VM_FAULT) => vm_fault(mem, stats, ring_id, entry)?,
        (client, source) if client == IH_CLIENT_THM || smu13::is_irq_source(client, source) => {
            match smu13::handle_irq(mem, &mut stats.smu, entry)? {
                Some(event) => IrqOutcome::Smu(event),
                None => IrqOutcome::Unhandled,
            }
        }
        _ => IrqOutcome::Unhandled,
    };

    // amdgpu_irq_dispatch hands KFD every vector it did not consume; KFD picks its own
    // (a user-queue EOP is both a DRM user fence and a KFD signal, as upstream).
    let for_kfd = kfd_irq::filter(entry);
    let kfd_took = for_kfd.is_some();
    if let Some(irq) = for_kfd {
        stats.kfd.push(irq);
    }

    match outcome {
        IrqOutcome::Fence(_) => stats.fences += 1,
        IrqOutcome::Fault(fault) => stats.queue_cp_fault(fault),
        IrqOutcome::Unhandled => {
            stats.unhandled += 1;
            if !kfd_took {
                stats.last_unhandled = Some((entry.client_id, entry.src_id, entry.ring_id, entry.src_data[0]));
            }
        }
        IrqOutcome::VmFault(fault) => stats.queue_vm_fault(fault),
        IrqOutcome::Smu(event) => stats.queue_smu_event(event),
        IrqOutcome::FatalRas(ras) => {
            stats.ras_faults += 1;
            stats.last_ras = Some(ras);
            stats.pending_ras_fault = Some(ras);
        }
        _ => {}
    }

    Ok(outcome)
}

/// amdgpu_fence_process for one ring; ignores rings currently undergoing reset (IQ02).
fn process_ring<M: GpuMemory + ?Sized, B: ObjectBridge>(
    mem: &mut M,
    bridge: &mut B,
    s: &mut SubmitState,
    id: u32,
) -> Result<IrqOutcome> {
    if s.is_resetting(id) {
        return Ok(IrqOutcome::Quiet(id));
    }

    let ring = match s.ring_mut(id) {
        Some(ring) => ring,
        None => return Ok(IrqOutcome::Unhandled),
    };

    if !ring.fence.is_initialized() {
        return Ok(IrqOutcome::Quiet(id));
    }

    Ok(if ring.fence.process(mem, bridge)? { IrqOutcome::Fence(id) } else { IrqOutcome::Quiet(id) })
}

/// gfx_v11_0_handle_priv_fault: names the queue; recovery decides what to reset.
fn fault(s: &SubmitState, kind: FaultKind, entry: &IvEntry) -> IrqOutcome {
    let ring_id = entry.ring_id;
    let me = (ring_id & 0x0c) >> 2;
    let pipe = ring_id & 0x03;
    let queue = (ring_id & 0x70) >> 4;

    IrqOutcome::Fault(Fault {
        kind,
        vmid: entry.vmid,
        pasid: entry.pasid,
        src_data: entry.src_data,
        me,
        pipe,
        queue,
        ring: gfx11::eop_ring(s, ring_id),
    })
}

fn ras_fault(source: RasSource, entry: &IvEntry) -> IrqOutcome {
    IrqOutcome::FatalRas(RasFault {
        source,
        client_id: entry.client_id,
        src_id: entry.src_id,
        node_id: entry.node_id,
        data: entry.src_data[0],
    })
}
