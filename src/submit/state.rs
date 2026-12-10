//! Module: slate_xtx::submit::state
//! Purpose: the device's submission state: writeback slots, every kernel ring, and the
//! MES client state, with the ring index FenceRef uses.
//! Created: 2026-12-09
//! Ported from: the ring arrays of struct amdgpu_device (gfx.gfx_ring, compute_ring,
//! kiq, sdma.instance, mes.ring) and amdgpu_device.c wb, Linux 7.4-rc6.
//! Architecture: lives in ProbedDevice; IP blocks reach it through their context's
//! with_submit, so blocks stay small and share rings without aliasing.

use super::ib::IbPool;
use super::ring::{Ring, RingType};
use super::wb::Writeback;
use crate::error::{Error, Result};
use crate::ip::gfx11_rings::{COMPUTE_FUNCS, GFX_FUNCS, KIQ_FUNCS};
use crate::ip::jpeg4::JPEG_FUNCS;
use crate::ip::mes11::{MesState, MES_FUNCS};
use crate::ip::sdma6::SDMA_FUNCS;
use crate::ip::vcn4::VCN_FUNCS;
use crate::ip::vmhub::HubConfig;
use crate::owners::objects::ObjectBridge;
use crate::submit::{write_vram32, GpuMemory};

pub const NUM_GFX_RINGS: usize = 1;
pub const NUM_COMPUTE_RINGS: usize = 8;
pub const NUM_SDMA_RINGS: usize = 2;
pub const NUM_VCN_RINGS: usize = 2;

/// Ring indices in FenceRef: gfx, compute 0-7, KIQ, SDMA 0-1, MES, VCN 0-1, JPEG.
pub const RING_GFX0: u32 = 0;
pub const RING_COMPUTE0: u32 = 1;
pub const RING_KIQ: u32 = RING_COMPUTE0 + NUM_COMPUTE_RINGS as u32;
pub const RING_SDMA0: u32 = RING_KIQ + 1;
pub const RING_MES: u32 = RING_SDMA0 + NUM_SDMA_RINGS as u32;
pub const RING_VCN0: u32 = RING_MES + 1;
pub const RING_JPEG: u32 = RING_VCN0 + NUM_VCN_RINGS as u32;
pub const NUM_RINGS: u32 = RING_JPEG + 1;
/// The VCN and JPEG rings, whose instances power gate when idle (VD03).
pub const VIDEO_RINGS: u32 = (((1 << NUM_VCN_RINGS) - 1) << RING_VCN0) | 1 << RING_JPEG;

/// Reset participation of every ring in RING_TABLE (RC10). Every variant participates
/// in pre-reset fence force-completion, so no ring can opt out or be missed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetParticipation {
    /// A scheduler-managed ring (GFX, compute, SDMA, VCN, JPEG).
    ScheduledRing,
    /// A kernel control ring without a scheduler (KIQ, MES — CVE-2026-89812).
    ControlRing,
}

/// One entry in the single device ring registry (RC10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingTableEntry {
    pub id: u32,
    pub ring_type: RingType,
    pub participation: ResetParticipation,
}

/// Complete registry of every ring the driver owns, in ring-index order.
/// Pre-reset walks this table so MES and KIQ are always realigned alongside
/// scheduled rings. Adding a ring updates NUM_RINGS and this table together.
pub const RING_TABLE: [RingTableEntry; NUM_RINGS as usize] = [
    RingTableEntry { id: RING_GFX0, ring_type: RingType::Gfx, participation: ResetParticipation::ScheduledRing },
    RingTableEntry {
        id: RING_COMPUTE0,
        ring_type: RingType::Compute,
        participation: ResetParticipation::ScheduledRing,
    },
    RingTableEntry {
        id: RING_COMPUTE0 + 1,
        ring_type: RingType::Compute,
        participation: ResetParticipation::ScheduledRing,
    },
    RingTableEntry {
        id: RING_COMPUTE0 + 2,
        ring_type: RingType::Compute,
        participation: ResetParticipation::ScheduledRing,
    },
    RingTableEntry {
        id: RING_COMPUTE0 + 3,
        ring_type: RingType::Compute,
        participation: ResetParticipation::ScheduledRing,
    },
    RingTableEntry {
        id: RING_COMPUTE0 + 4,
        ring_type: RingType::Compute,
        participation: ResetParticipation::ScheduledRing,
    },
    RingTableEntry {
        id: RING_COMPUTE0 + 5,
        ring_type: RingType::Compute,
        participation: ResetParticipation::ScheduledRing,
    },
    RingTableEntry {
        id: RING_COMPUTE0 + 6,
        ring_type: RingType::Compute,
        participation: ResetParticipation::ScheduledRing,
    },
    RingTableEntry {
        id: RING_COMPUTE0 + 7,
        ring_type: RingType::Compute,
        participation: ResetParticipation::ScheduledRing,
    },
    RingTableEntry { id: RING_KIQ, ring_type: RingType::Kiq, participation: ResetParticipation::ControlRing },
    RingTableEntry { id: RING_SDMA0, ring_type: RingType::Sdma, participation: ResetParticipation::ScheduledRing },
    RingTableEntry { id: RING_SDMA0 + 1, ring_type: RingType::Sdma, participation: ResetParticipation::ScheduledRing },
    RingTableEntry { id: RING_MES, ring_type: RingType::Mes, participation: ResetParticipation::ControlRing },
    RingTableEntry { id: RING_VCN0, ring_type: RingType::VcnEnc, participation: ResetParticipation::ScheduledRing },
    RingTableEntry { id: RING_VCN0 + 1, ring_type: RingType::VcnEnc, participation: ResetParticipation::ScheduledRing },
    RingTableEntry { id: RING_JPEG, ring_type: RingType::VcnJpeg, participation: ResetParticipation::ScheduledRing },
];

// Compile-time check: every slot index matches its ring id so no ring is skipped.
const _: () = {
    let mut index = 0usize;
    while index < RING_TABLE.len() {
        assert!(RING_TABLE[index].id == index as u32);
        index += 1;
    }
};

/// Everything command submission keeps per device.
pub struct SubmitState {
    pub wb: Writeback,
    pub gfx: [Ring; NUM_GFX_RINGS],
    pub compute: [Ring; NUM_COMPUTE_RINGS],
    pub kiq: Ring,
    pub sdma: [Ring; NUM_SDMA_RINGS],
    pub mes_ring: Ring,
    pub mes: MesState,
    /// The VCN 4.0 unified rings and the JPEG 4.0 decode ring.
    pub vcn: [Ring; NUM_VCN_RINGS],
    pub jpeg: Ring,
    /// Rings that passed their ring test and may take jobs (ring->sched.ready).
    pub ready: u32,
    /// Rings currently undergoing per-queue or full reset; IRQs for them are ignored.
    pub resetting: u32,
    /// The hub configuration GMC programmed, which GFX repeats on the GFXHUB.
    pub hub_config: Option<HubConfig>,
    /// The kernel IB pool, and whether every IB test passed on the gfx ring.
    pub ib_pool: IbPool,
    pub accel_working: bool,
    /// Video rings whose instance is power gated: the scheduler keeps their jobs queued
    /// and records them in wants_ungate, so the device ungates first (begin_use).
    pub power_gated: u32,
    pub wants_ungate: u32,
    /// Video rings that took a job since the device last stamped them (end_use), and
    /// when each video ring was last used, for the idle work.
    pub video_used: u32,
    pub video_last_use_ms: [u64; NUM_RINGS as usize],
}

impl SubmitState {
    pub const EMPTY: SubmitState = SubmitState {
        wb: Writeback::EMPTY,
        gfx: [Ring::empty(&GFX_FUNCS)],
        compute: [const { Ring::empty(&COMPUTE_FUNCS) }; NUM_COMPUTE_RINGS],
        kiq: Ring::empty(&KIQ_FUNCS),
        sdma: [const { Ring::empty(&SDMA_FUNCS) }; NUM_SDMA_RINGS],
        mes_ring: Ring::empty(&MES_FUNCS),
        mes: MesState::EMPTY,
        vcn: [const { Ring::empty(&VCN_FUNCS) }; NUM_VCN_RINGS],
        jpeg: Ring::empty(&JPEG_FUNCS),
        ready: 0,
        resetting: 0,
        hub_config: None,
        ib_pool: IbPool::EMPTY,
        accel_working: false,
        power_gated: 0,
        wants_ungate: 0,
        video_used: 0,
        video_last_use_ms: [0; NUM_RINGS as usize],
    };

    /// The ring a FenceRef or job names.
    pub fn ring_mut(&mut self, id: u32) -> Option<&mut Ring> {
        match id {
            RING_GFX0 => Some(&mut self.gfx[0]),
            id if (RING_COMPUTE0..RING_KIQ).contains(&id) => Some(&mut self.compute[(id - RING_COMPUTE0) as usize]),
            RING_KIQ => Some(&mut self.kiq),
            id if (RING_SDMA0..RING_MES).contains(&id) => Some(&mut self.sdma[(id - RING_SDMA0) as usize]),
            RING_MES => Some(&mut self.mes_ring),
            id if (RING_VCN0..RING_JPEG).contains(&id) => Some(&mut self.vcn[(id - RING_VCN0) as usize]),
            RING_JPEG => Some(&mut self.jpeg),
            _ => None,
        }
    }

    /// The ring a FenceRef names, for reading.
    pub fn ring(&self, id: u32) -> Option<&Ring> {
        match id {
            RING_GFX0 => Some(&self.gfx[0]),
            id if (RING_COMPUTE0..RING_KIQ).contains(&id) => Some(&self.compute[(id - RING_COMPUTE0) as usize]),
            RING_KIQ => Some(&self.kiq),
            id if (RING_SDMA0..RING_MES).contains(&id) => Some(&self.sdma[(id - RING_SDMA0) as usize]),
            RING_MES => Some(&self.mes_ring),
            id if (RING_VCN0..RING_JPEG).contains(&id) => Some(&self.vcn[(id - RING_VCN0) as usize]),
            RING_JPEG => Some(&self.jpeg),
            _ => None,
        }
    }

    /// Takes an IB from the kernel pool, reclaiming pieces whose fences have passed.
    pub fn alloc_ib(&mut self, size_dw: u32) -> crate::error::Result<super::ib::IbAlloc> {
        let mut seqs = [0u32; NUM_RINGS as usize];
        for (id, seq) in seqs.iter_mut().enumerate() {
            *seq = self.observed_seq(id as u32);
        }

        self.ib_pool.alloc(size_dw, |ring| seqs.get(ring as usize).copied().unwrap_or(0))
    }

    /// The newest fence sequence seen on a ring.
    pub fn observed_seq(&self, id: u32) -> u32 {
        self.ring(id).map(|ring| ring.fence.observed_seq()).unwrap_or(0)
    }

    pub fn is_ready(&self, id: u32) -> bool {
        id < NUM_RINGS && self.ready & (1 << id) != 0
    }

    pub fn set_ready(&mut self, id: u32, ready: bool) {
        if id < NUM_RINGS {
            if ready {
                self.ready |= 1 << id;
            } else {
                self.ready &= !(1 << id);
            }
        }
    }

    pub fn is_power_gated(&self, id: u32) -> bool {
        id < NUM_RINGS && self.power_gated & (1 << id) != 0
    }

    /// Records an instance's power gating state for its ring (vcn and jpeg set_pg_state).
    pub fn set_power_gated(&mut self, id: u32, gated: bool) {
        if id < NUM_RINGS {
            if gated {
                self.power_gated |= 1 << id;
            } else {
                self.power_gated &= !(1 << id);
                self.wants_ungate &= !(1 << id);
            }
        }
    }

    pub fn is_resetting(&self, id: u32) -> bool {
        id < NUM_RINGS && self.resetting & (1 << id) != 0
    }

    pub fn set_resetting(&mut self, id: u32, resetting: bool) {
        if id < NUM_RINGS {
            if resetting {
                self.resetting |= 1 << id;
            } else {
                self.resetting &= !(1 << id);
            }
        }
    }

    /// Walks RING_TABLE and force-completes every initialized ring, including MES and
    /// KIQ, so no fence stays misaligned across a Mode1 reset (RC10, CVE-2026-89812).
    /// Returns the number of rings realigned.
    pub fn force_complete_all_rings<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        error: Option<Error>,
    ) -> u32 {
        let mut count = 0u32;

        for entry in RING_TABLE {
            if let Some(ring) = self.ring_mut(entry.id) {
                if ring.fence.is_initialized() {
                    let _ = ring.fence.force_completion(mem, bridge, error);
                    ring.ready = false;
                    count += 1;
                }
            }
            self.set_ready(entry.id, false);
        }

        count
    }

    /// Rewrites every initialized ring's fence writeback and cond_exe slots in VRAM
    /// after power loss or Mode1 reset. Jobs must be drained or canceled first.
    pub fn realign_fences_after_reset<M: GpuMemory + ?Sized>(&mut self, mem: &mut M) -> Result<u32> {
        let mut count = 0u32;

        for entry in RING_TABLE {
            let cond_slot = if let Some(ring) = self.ring_mut(entry.id) {
                if ring.fence.is_initialized() {
                    ring.fence.realign_writeback(mem)?;
                    count += 1;
                    Some(ring.slots.cond_exe)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(slot) = cond_slot {
                let cond_vram = self.wb.vram_offset(slot);
                write_vram32(mem, cond_vram, 1)?;
            }
        }

        Ok(count)
    }
}

impl core::fmt::Debug for SubmitState {
    /// A summary: rings carry staging buffers too large to print usefully.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SubmitState")
            .field("ready", &format_args!("{:#x}", self.ready))
            .field("writeback_in_use", &self.wb.in_use())
            .field("mes", &self.mes)
            .finish()
    }
}
