//! Module: slate_xtx::observe::reset_mask
//! Purpose: the gfx, compute, sdma, vcn and jpeg reset_mask sysfs files: which resets
//! each engine supports, derived from the firmware gate table as upstream derives them.
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_get_soft_full_reset_mask and amdgpu_show_reset_mask,
//! gfx_v11_0.c, sdma_v6_0.c, vcn_v4_0.c and jpeg_v4_0.c sw_init, Linux 7.4-rc6.
//! Architecture: kernel/observe.rs answers the sysfs reads with masks computed here from
//! firmware::gates; the recovery ladder decides from the same gate, so the files and the
//! resets the driver really performs agree.

use core::fmt::{self, Write};

use crate::firmware::gates::{is_open, GateId, GateInputs};

/// AMDGPU_RESET_TYPE_* bits.
pub const RESET_TYPE_FULL: u32 = 1 << 0;
pub const RESET_TYPE_SOFT_RECOVERY: u32 = 1 << 1;
pub const RESET_TYPE_PER_QUEUE: u32 = 1 << 2;
pub const RESET_TYPE_PER_PIPE: u32 = 1 << 3;

/// The engines with a reset_mask file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Engine {
    Gfx = 0,
    Compute,
    Sdma,
    Vcn,
    Jpeg,
}

impl Engine {
    pub const ALL: [Engine; 5] = [Engine::Gfx, Engine::Compute, Engine::Sdma, Engine::Vcn, Engine::Jpeg];

    pub fn from_index(index: u32) -> Option<Engine> {
        Engine::ALL.get(index as usize).copied()
    }

    /// The sysfs file name.
    pub fn file_name(self) -> &'static str {
        match self {
            Engine::Gfx => "gfx_reset_mask",
            Engine::Compute => "compute_reset_mask",
            Engine::Sdma => "sdma_reset_mask",
            Engine::Vcn => "vcn_reset_mask",
            Engine::Jpeg => "jpeg_reset_mask",
        }
    }
}

/// What the masks depend on besides the gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskInputs {
    pub gates: GateInputs,
    /// amdgpu_device_should_recover_gpu: Slate always recovers a hung GPU.
    pub recovery_enabled: bool,
}

/// The supported_reset mask of one engine. GFX 11 rings have no soft_recovery hook, so
/// no engine reports it; per-queue reset on GFX and compute needs the ME 2280 and MEC 2410
/// gate, while SDMA 6, VCN 4 and JPEG 4 reset their queues on bare metal unconditionally.
pub fn supported_reset(engine: Engine, inputs: &MaskInputs) -> u32 {
    let mut mask = if inputs.recovery_enabled { RESET_TYPE_FULL } else { 0 };

    let per_queue = match engine {
        Engine::Gfx | Engine::Compute => is_open(GateId::PerQueueReset, &inputs.gates),
        Engine::Sdma | Engine::Vcn | Engine::Jpeg => true,
    };
    if per_queue {
        mask |= RESET_TYPE_PER_QUEUE;
    }
    mask
}

/// amdgpu_show_reset_mask: the names in upstream's order, or unsupported.
pub fn write_mask<W: Write + ?Sized>(out: &mut W, mask: u32) -> fmt::Result {
    if mask == 0 {
        return writeln!(out, "unsupported");
    }

    for (bit, name) in [
        (RESET_TYPE_SOFT_RECOVERY, "soft_recovery"),
        (RESET_TYPE_PER_QUEUE, "queue"),
        (RESET_TYPE_PER_PIPE, "pipe"),
        (RESET_TYPE_FULL, "full"),
    ] {
        if mask & bit != 0 {
            write!(out, "{} ", name)?;
        }
    }
    writeln!(out)
}
