//! Module: slate_xtx::firmware::gates
//! Purpose: the one table of firmware version gates for GC 11.0.0 and their results.
//! Created: 2026-12-09
//! Ported from: gfx_v11_0.c sw_init (per-queue reset, user queues, cleaner shader),
//! gfx_v11_0_check_fw_cp_gfx_shadow, amdgpu_mes.c and mes_v11_0.c (MES scheduler
//! version and API gates), Linux 7.4-rc6.
//! Architecture: GFX, MES, recovery and the user-queue manager ask is_open for their gate
//! instead of comparing versions themselves; the debugfs firmware file prints report.
//! File versions come from firmware::catalog; MES runtime versions arrive when MES runs.

use core::fmt::{self, Write};

use super::catalog::FirmwareVersions;
use super::catalog::MES_VERSION_MASK;

/// AMDGPU_MES_API_VERSION_MASK and its shift: the API level in the MES status word.
pub const MES_API_VERSION_MASK: u32 = 0x00ff_f000;
pub const MES_API_VERSION_SHIFT: u32 = 12;

/// Where a gate reads a version from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VersionSource {
    Me,
    Pfp,
    Mec,
    /// adev->mes.fw_version[0], read from the scheduler ucode file.
    MesUcode,
    /// adev->mes.sched_version masked to the firmware revision, read back from MES.
    MesSchedRuntime,
    /// The API level in adev->mes.sched_version.
    MesApiRuntime,
}

/// One minimum: the version a source must reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Minimum {
    pub source: VersionSource,
    pub at_least: u32,
}

/// Gates the port uses, one per feature with a firmware minimum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GateId {
    PerQueueReset = 0,
    UserQueues,
    CleanerShader,
    CpGfxShadow,
    MesLegacyQueueMap,
    MesHwResources1,
    MesRemoveQueueAfterReset,
    MesSuspendResumeAll,
    MesChangeConfig,
    MesNotifyUnmappedQueue,
    MesQueueReset,
    MesAddQueueWptrAddress,
    MesShaderDebuggerTrap,
}

/// A gate: the feature, who consults it, and every minimum it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gate {
    pub id: GateId,
    pub name: &'static str,
    pub consumer: &'static str,
    pub minimums: &'static [Minimum],
    /// False when upstream enables the feature only for SR-IOV functions.
    pub bare_metal: bool,
}

const fn at_least(source: VersionSource, version: u32) -> Minimum {
    Minimum { source, at_least: version }
}

use VersionSource::{Me, Mec, MesApiRuntime, MesSchedRuntime, MesUcode, Pfp};

/// Per-queue reset through MES: ME 2280 and MEC 2410 (gfx_v11_0_sw_init).
pub const PER_QUEUE_RESET_ME: u32 = 2280;
pub const PER_QUEUE_RESET_MEC: u32 = 2410;
/// User queues: ME 3090, PFP 3190, MEC 3450 and MES 147.
pub const USER_QUEUES_ME: u32 = 3090;
pub const USER_QUEUES_PFP: u32 = 3190;
pub const USER_QUEUES_MEC: u32 = 3450;
pub const USER_QUEUES_MES: u32 = 147;
/// Cleaner shader: ME 2280, PFP 2370, MEC 2450 and MES 99.
pub const CLEANER_SHADER_ME: u32 = 2280;
pub const CLEANER_SHADER_PFP: u32 = 2370;
pub const CLEANER_SHADER_MEC: u32 = 2450;
pub const CLEANER_SHADER_MES: u32 = 99;
/// CP gfx shadow: ME 1505, PFP 1600, MEC 512, enabled only under SR-IOV upstream.
pub const CP_GFX_SHADOW_ME: u32 = 1505;
pub const CP_GFX_SHADOW_PFP: u32 = 1600;
pub const CP_GFX_SHADOW_MEC: u32 = 512;
/// MES scheduler revisions (sched_version and AMDGPU_MES_VERSION_MASK).
pub const MES_LEGACY_QUEUE_MAP: u32 = 0x47;
pub const MES_HW_RESOURCES_1: u32 = 0x52;
pub const MES_REMOVE_QUEUE_AFTER_RESET: u32 = 0x60;
pub const MES_SUSPEND_RESUME_ALL: u32 = 0x63;
pub const MES_CHANGE_CONFIG: u32 = 0x63;
pub const MES_NOTIFY_UNMAPPED_QUEUE: u32 = 0x70;
pub const MES_QUEUE_RESET_GC11: u32 = 0x8c;
/// MES API levels.
pub const MES_API_ADD_QUEUE_WPTR_ADDRESS: u32 = 2;
pub const MES_API_SHADER_DEBUGGER_TRAP: u32 = 14;

/// Every gate for GC 11.0.0, in GateId order.
pub const GATES: [Gate; GATE_COUNT] = [
    Gate {
        id: GateId::PerQueueReset,
        name: "per_queue_reset",
        consumer: "recovery (RC03), compute and gfx reset masks",
        minimums: &[at_least(Me, PER_QUEUE_RESET_ME), at_least(Mec, PER_QUEUE_RESET_MEC)],
        bare_metal: true,
    },
    Gate {
        id: GateId::UserQueues,
        name: "user_queues",
        consumer: "user queues (UQ01)",
        minimums: &[
            at_least(Me, USER_QUEUES_ME),
            at_least(Pfp, USER_QUEUES_PFP),
            at_least(Mec, USER_QUEUES_MEC),
            at_least(MesUcode, USER_QUEUES_MES),
        ],
        bare_metal: true,
    },
    Gate {
        id: GateId::CleanerShader,
        name: "cleaner_shader",
        consumer: "gfx (process isolation)",
        minimums: &[
            at_least(Me, CLEANER_SHADER_ME),
            at_least(Pfp, CLEANER_SHADER_PFP),
            at_least(Mec, CLEANER_SHADER_MEC),
            at_least(MesUcode, CLEANER_SHADER_MES),
        ],
        bare_metal: true,
    },
    Gate {
        id: GateId::CpGfxShadow,
        name: "cp_gfx_shadow",
        consumer: "gfx (SR-IOV only)",
        minimums: &[at_least(Me, CP_GFX_SHADOW_ME), at_least(Pfp, CP_GFX_SHADOW_PFP), at_least(Mec, CP_GFX_SHADOW_MEC)],
        bare_metal: false,
    },
    Gate {
        id: GateId::MesLegacyQueueMap,
        name: "mes_legacy_queue_map",
        consumer: "MES (CS06)",
        minimums: &[at_least(MesSchedRuntime, MES_LEGACY_QUEUE_MAP)],
        bare_metal: true,
    },
    Gate {
        id: GateId::MesHwResources1,
        name: "mes_set_hw_resources_1",
        consumer: "MES (CS06)",
        minimums: &[at_least(MesSchedRuntime, MES_HW_RESOURCES_1)],
        bare_metal: true,
    },
    Gate {
        id: GateId::MesRemoveQueueAfterReset,
        name: "mes_remove_queue_after_reset",
        consumer: "MES queue reset (RC03)",
        minimums: &[at_least(MesSchedRuntime, MES_REMOVE_QUEUE_AFTER_RESET)],
        bare_metal: true,
    },
    Gate {
        id: GateId::MesSuspendResumeAll,
        name: "mes_suspend_resume_all",
        consumer: "MES suspend and user-queue eviction (UQ03)",
        minimums: &[at_least(MesSchedRuntime, MES_SUSPEND_RESUME_ALL)],
        bare_metal: true,
    },
    Gate {
        id: GateId::MesChangeConfig,
        name: "mes_change_config",
        consumer: "MES limit-single-process option",
        minimums: &[at_least(MesSchedRuntime, MES_CHANGE_CONFIG)],
        bare_metal: true,
    },
    Gate {
        id: GateId::MesNotifyUnmappedQueue,
        name: "mes_notify_unmapped_queue",
        consumer: "user queues (UQ01)",
        minimums: &[at_least(MesSchedRuntime, MES_NOTIFY_UNMAPPED_QUEUE)],
        bare_metal: true,
    },
    Gate {
        id: GateId::MesQueueReset,
        name: "mes_queue_reset",
        consumer: "recovery (RC03, RC04)",
        minimums: &[at_least(MesSchedRuntime, MES_QUEUE_RESET_GC11)],
        bare_metal: true,
    },
    Gate {
        id: GateId::MesAddQueueWptrAddress,
        name: "mes_add_queue_wptr_address",
        consumer: "MES (CS06)",
        minimums: &[at_least(MesApiRuntime, MES_API_ADD_QUEUE_WPTR_ADDRESS)],
        bare_metal: true,
    },
    Gate {
        id: GateId::MesShaderDebuggerTrap,
        name: "mes_shader_debugger_trap",
        consumer: "debugger support",
        minimums: &[at_least(MesApiRuntime, MES_API_SHADER_DEBUGGER_TRAP)],
        bare_metal: true,
    },
];

/// Number of gates.
pub const GATE_COUNT: usize = GateId::MesShaderDebuggerTrap as usize + 1;

/// The result of one gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateState {
    /// Every minimum is met.
    Open,
    /// A minimum is not met, or the feature is SR-IOV only; the feature stays off.
    Closed,
    /// A version the gate needs is not known yet (MES has not reported); treated as closed.
    Unknown,
}

/// Every version the gates read: file versions plus what MES reports once running.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GateInputs {
    pub files: FirmwareVersions,
    /// adev->mes.sched_version as MES reported it, if it has.
    pub mes_sched_version: Option<u32>,
}

impl GateInputs {
    fn version(&self, source: VersionSource) -> Option<u32> {
        match source {
            VersionSource::Me => Some(self.files.me),
            VersionSource::Pfp => Some(self.files.pfp),
            VersionSource::Mec => Some(self.files.mec),
            VersionSource::MesUcode => Some(self.files.mes),
            VersionSource::MesSchedRuntime => self.mes_sched_version.map(|version| version & MES_VERSION_MASK),
            VersionSource::MesApiRuntime => {
                self.mes_sched_version.map(|version| (version & MES_API_VERSION_MASK) >> MES_API_VERSION_SHIFT)
            }
        }
    }
}

/// Evaluates one gate. A file with no version (zero) never opens a gate.
pub fn evaluate(gate: &Gate, inputs: &GateInputs) -> GateState {
    let mut state = GateState::Open;

    for minimum in gate.minimums {
        match inputs.version(minimum.source) {
            None => {
                if state == GateState::Open {
                    state = GateState::Unknown;
                }
            }
            Some(version) if version < minimum.at_least => return GateState::Closed,
            Some(_) => {}
        }
    }

    if state == GateState::Open && !gate.bare_metal {
        return GateState::Closed;
    }

    state
}

/// True only when the gate is open; consumers use this and nothing else.
pub fn is_open(id: GateId, inputs: &GateInputs) -> bool {
    evaluate(&GATES[id as usize], inputs) == GateState::Open
}

fn source_name(source: VersionSource) -> &'static str {
    match source {
        VersionSource::Me => "me",
        VersionSource::Pfp => "pfp",
        VersionSource::Mec => "mec",
        VersionSource::MesUcode => "mes",
        VersionSource::MesSchedRuntime => "mes_sched",
        VersionSource::MesApiRuntime => "mes_api",
    }
}

/// Writes one line per gate: name, result, each minimum with the version seen, consumer.
pub fn report<W: Write + ?Sized>(out: &mut W, inputs: &GateInputs) -> fmt::Result {
    for gate in GATES.iter() {
        let state = match evaluate(gate, inputs) {
            GateState::Open => "open",
            GateState::Closed => "closed",
            GateState::Unknown => "unknown",
        };

        write!(out, "gate {} {}:", gate.name, state)?;

        for minimum in gate.minimums {
            match inputs.version(minimum.source) {
                Some(version) => write!(out, " {}>={} ({})", source_name(minimum.source), minimum.at_least, version)?,
                None => write!(out, " {}>={} (not reported)", source_name(minimum.source), minimum.at_least)?,
            }
        }

        if !gate.bare_metal {
            write!(out, " sr-iov only")?;
        }

        writeln!(out, "; used by {}", gate.consumer)?;
    }

    Ok(())
}
