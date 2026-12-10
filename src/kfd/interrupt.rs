//! Module: slate_xtx::kfd::interrupt
//! Purpose: pick the IH vectors KFD cares about and queue them, decoded, for the KFD
//! interrupt work: event signals from CP, SDMA and SQ, and GPU page faults.
//! Created: 2026-12-09
//! Ported from: kfd_int_process_v11.c (event_interrupt_isr_v11, event_interrupt_wq_v11)
//! and kfd_interrupt.c (the interrupt ring and its work), Linux 7.4-rc6.
//! Architecture: submit::irq::dispatch_from_ring calls filter for every vector under
//! the device lock and pushes the result here without allocating; kernel/kfd.rs takes
//! the queue after the device lock is dropped and signals events under the KFD lock.

use crate::ip::gfx11::{IH_CLIENT_GRBM_CP, SRC_CP_BAD_OPCODE, SRC_CP_EOP};
use crate::ip::ih6::IvEntry;
use crate::submit::irq::{IH_CLIENT_GFX, IH_CLIENT_VMC, SRC_SDMA_TRAP, SRC_VM_FAULT};

/// SOC15_INTSRC_SQ_INTERRUPT_MSG.
pub const SRC_SQ_INTERRUPT_MSG: u32 = 239;
/// AMDGPU_FENCE_MES_QUEUE_FLAG: an EOP of a kernel queue MES runs, not a KFD signal.
const FENCE_MES_QUEUE_FLAG: u32 = 0x0100_0000;
/// The context id bits each source carries (kfd_signal_event_interrupt's valid_id_bits).
const EOP_ID_BITS: u32 = 32;
const SDMA_ID_BITS: u32 = 28;
const SDMA_ID_MASK: u32 = 0x0fff_ffff;
const SQ_ID_BITS: u32 = 24;
const SQ_ID_MASK: u32 = 0x00ff_ffff;
/// The SQ interrupt word's encoding in context_id1 bits 7:6, and the error type.
const SQ_ENCODING_SHIFT: u32 = 6;
const SQ_ENCODING_MASK: u32 = 0xc0;
const SQ_ENCODING_INST: u32 = 1;
const SQ_ENCODING_ERROR: u32 = 2;
/// SQ_INTERRUPT_WORD_WAVE_CTXID0.PRIV: an s_sendmsg from inside the trap handler, which
/// is how the debugger's trap handler reports a trap (its code in bits 23:10).
const SQ_PRIV_MASK: u32 = 0x0400_0000;
/// KFD_CTXID0_TRAP_CODE and KFD_CTXID0_CP_BAD_OP_ECODE (v11).
const TRAP_CODE_MASK: u32 = 0x00ff_fc00;
const BAD_OP_ECODE_MASK: u32 = 0x03ff_ffff;
const CODE_SHIFT: u32 = 10;
const SQ_ERROR_TYPE_SHIFT: u32 = 21;
const SQ_ERROR_TYPE_MASK: u32 = 0x01e0_0000;
const SQ_ERROR_ILLEGAL_INST: u32 = 1;
const SQ_ERROR_MEMVIOL: u32 = 2;
/// The VM fault ring_id bits: protection valid and write (info.prot_*).
const FAULT_PROT_VALID: u32 = 0x08;
const FAULT_PROT_WRITE: u32 = 0x20;
/// The fault page number spans src_data[0] and the low nibble of src_data[1].
const FAULT_PAGE_HIGH_MASK: u32 = 0xf;
const CPU_PAGE_SHIFT: u32 = 12;
/// KFD_CTXID0_DOORBELL_ID_MASK for a CP bad opcode.
const DOORBELL_ID_MASK: u32 = 0x3ff;

/// What one vector asks of KFD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KfdIrqKind {
    /// kfd_signal_event_interrupt(pasid, partial_id, valid_bits).
    Signal { partial_id: u32, valid_bits: u32 },
    /// A GPU page fault in the process's VM: memory exception events and eviction.
    VmFault { va: u64, not_present: bool, write: bool },
    /// A CP bad opcode on one of the process's queues (by doorbell id), with its
    /// packet exception code (EC_QUEUE_PACKET_*).
    BadOpcode { doorbell_id: u32, ecode: u32 },
    /// A wave trap the trap handler reported for the debugger: trap_mask is the
    /// exception mask it sent; partial_id is the event signal to send otherwise.
    WaveTrap { doorbell_id: u32, trap_mask: u64, partial_id: u32 },
    /// An SQ error the hardware cannot attribute (EDC): the process's queues are reset.
    Poison,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KfdIrq {
    pub pasid: u32,
    pub kind: KfdIrqKind,
}

/// event_interrupt_isr_v11 and event_interrupt_wq_v11 in one: None for vectors KFD
/// leaves alone. Only vectors with a PASID qualify; the work drops PASIDs it does not own.
pub fn filter(entry: &IvEntry) -> Option<KfdIrq> {
    if entry.pasid == 0 {
        return None;
    }

    let context_id0 = entry.src_data[0];
    let kind = match (entry.client_id, entry.src_id) {
        (IH_CLIENT_VMC, SRC_VM_FAULT) | (IH_CLIENT_GFX, SRC_VM_FAULT) => {
            let page = entry.src_data[0] as u64 | ((entry.src_data[1] & FAULT_PAGE_HIGH_MASK) as u64) << 32;
            KfdIrqKind::VmFault {
                va: page << CPU_PAGE_SHIFT,
                not_present: entry.ring_id & FAULT_PROT_VALID != 0,
                write: entry.ring_id & FAULT_PROT_WRITE != 0,
            }
        }
        (IH_CLIENT_GRBM_CP, SRC_CP_EOP) | (IH_CLIENT_GFX, SRC_CP_EOP) => {
            if context_id0 & FENCE_MES_QUEUE_FLAG != 0 {
                return None;
            }
            KfdIrqKind::Signal { partial_id: context_id0, valid_bits: EOP_ID_BITS }
        }
        (IH_CLIENT_GRBM_CP, SRC_CP_BAD_OPCODE) | (IH_CLIENT_GFX, SRC_CP_BAD_OPCODE) => {
            let ecode = (context_id0 & BAD_OP_ECODE_MASK) >> CODE_SHIFT;
            if !crate::kfd::debug::ec_is_packet(ecode) {
                return None;
            }
            KfdIrqKind::BadOpcode { doorbell_id: context_id0 & DOORBELL_ID_MASK, ecode }
        }
        (IH_CLIENT_GRBM_CP, SRC_SDMA_TRAP) | (IH_CLIENT_GFX, SRC_SDMA_TRAP) => {
            KfdIrqKind::Signal { partial_id: context_id0 & SDMA_ID_MASK, valid_bits: SDMA_ID_BITS }
        }
        (IH_CLIENT_GRBM_CP, SRC_SQ_INTERRUPT_MSG) | (IH_CLIENT_GFX, SRC_SQ_INTERRUPT_MSG) => {
            let encoding = (entry.src_data[1] & SQ_ENCODING_MASK) >> SQ_ENCODING_SHIFT;
            let error_type = (context_id0 & SQ_ERROR_TYPE_MASK) >> SQ_ERROR_TYPE_SHIFT;

            if encoding == SQ_ENCODING_ERROR && error_type != SQ_ERROR_ILLEGAL_INST && error_type != SQ_ERROR_MEMVIOL {
                KfdIrqKind::Poison
            } else if encoding == SQ_ENCODING_INST && context_id0 & SQ_PRIV_MASK != 0 {
                KfdIrqKind::WaveTrap {
                    doorbell_id: context_id0 & DOORBELL_ID_MASK,
                    trap_mask: ((context_id0 & TRAP_CODE_MASK) >> CODE_SHIFT) as u64,
                    partial_id: context_id0 & SQ_ID_MASK,
                }
            } else {
                KfdIrqKind::Signal { partial_id: context_id0 & SQ_ID_MASK, valid_bits: SQ_ID_BITS }
            }
        }
        _ => return None,
    };

    Some(KfdIrq { pasid: entry.pasid, kind })
}

/// Vectors held between the interrupt and the KFD work (KFD_IH_NUM_ENTRIES is 8192
/// upstream; a full queue only sets overflow, and the work then scans every process).
pub const KFD_IRQ_QUEUE: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KfdIrqQueue {
    entries: [Option<KfdIrq>; KFD_IRQ_QUEUE],
    count: usize,
    pub overflow: bool,
    pub total: u64,
}

impl KfdIrqQueue {
    pub const EMPTY: KfdIrqQueue = KfdIrqQueue { entries: [None; KFD_IRQ_QUEUE], count: 0, overflow: false, total: 0 };

    /// Queues one vector; signals of the same PASID and id are merged, since one scan
    /// finds every slot the GPU wrote.
    pub fn push(&mut self, irq: KfdIrq) {
        self.total += 1;

        if self.entries[..self.count].contains(&Some(irq)) {
            return;
        }

        if self.count == KFD_IRQ_QUEUE {
            self.overflow = true;
            return;
        }

        self.entries[self.count] = Some(irq);
        self.count += 1;
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0 && !self.overflow
    }

    /// Moves everything queued into out (the work's own buffer) and returns whether
    /// vectors were lost, leaving the queue empty.
    pub fn drain(&mut self, out: &mut [Option<KfdIrq>; KFD_IRQ_QUEUE]) -> bool {
        let overflow = self.overflow;

        *out = self.entries;
        self.entries = [None; KFD_IRQ_QUEUE];
        self.count = 0;
        self.overflow = false;
        overflow
    }

    pub fn iter(&self) -> impl Iterator<Item = &KfdIrq> + '_ {
        self.entries[..self.count].iter().flatten()
    }
}

impl Default for KfdIrqQueue {
    fn default() -> KfdIrqQueue {
        KfdIrqQueue::EMPTY
    }
}
