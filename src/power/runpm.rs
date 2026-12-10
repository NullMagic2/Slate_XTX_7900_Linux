//! Module: slate_xtx::power::runpm
//! Purpose: runtime power management: the mode choice, the idle checks and the BACO
//! and BAMACO entry and exit sequences (PM05).
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_device_detect_runtime_pm_mode, amdgpu_drv.c
//! amdgpu_pmops_runtime_checks, smu_v13_0.c get_bamaco_support, baco_enter, baco_exit
//! and baco_set_state, Linux 7.4-rc6.
//! Architecture: the kernel layer's runtime_suspend runs the checks here, then the
//! device suspend (as system suspend does), then baco_enter; runtime_resume mirrors it.

use crate::error::{Error, Result};
use crate::ip::smu13::{features, SmuMailbox, BACO_SEQ_BACO, BACO_SEQ_BAMACO, BACO_SEQ_ULPS};
use crate::ip::smu13::{PPSMC_MSG_ARM_D3, PPSMC_MSG_ENTER_BACO, PPSMC_MSG_EXIT_BACO};
use crate::ip::Hardware;

/// amdgpu_runtime_pm values: -2 auto ignoring displays, -1 auto, 0 off, 1 BACO, 2 BAMACO.
pub const RUNPM_PARAM_AUTO_IGNORE_DISPLAYS: i32 = -2;
pub const RUNPM_PARAM_AUTO: i32 = -1;
pub const RUNPM_PARAM_OFF: i32 = 0;
pub const RUNPM_PARAM_BACO: i32 = 1;
pub const RUNPM_PARAM_BAMACO: i32 = 2;

/// The autosuspend delay amdgpu_driver_load_kms sets (5 s).
pub const RUNPM_AUTOSUSPEND_DELAY_MS: u32 = 5_000;

/// usleep_range(10000, 11000) after EnterBaco, and before ArmD3 ULPS on exit.
pub const BACO_SETTLE_MS: u32 = 10;

/// BACO_SUPPORT and MACO_SUPPORT of smu_v13_0_get_bamaco_support.
pub const BACO_SUPPORT: u32 = 1 << 0;
pub const MACO_SUPPORT: u32 = 1 << 1;

/// adev->pm.rpm_mode for a discrete card without ATPX or BOCO.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunpmMode {
    #[default]
    None,
    Baco,
    Bamaco,
}

impl RunpmMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            RunpmMode::None => "none",
            RunpmMode::Baco => "baco",
            RunpmMode::Bamaco => "bamaco",
        }
    }

    /// The EnterBaco and ArmD3 sequence for this mode.
    pub const fn sequence(self) -> u32 {
        match self {
            RunpmMode::Bamaco => BACO_SEQ_BAMACO,
            _ => BACO_SEQ_BACO,
        }
    }
}

/// smu_baco_context: board support from the powerplay caps and the current state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BacoState {
    pub platform_support: bool,
    pub maco_support: bool,
    pub entered: bool,
    pub mode: RunpmMode,
    pub in_runpm: bool,
    pub suspends: u64,
    pub resumes: u64,
}

impl BacoState {
    pub const INITIAL: BacoState = BacoState {
        platform_support: false,
        maco_support: false,
        entered: false,
        mode: RunpmMode::None,
        in_runpm: false,
        suspends: 0,
        resumes: 0,
    };

    /// smu_v13_0_get_bamaco_support: none without board support; BACO also needs the
    /// BACO feature running when the SKU has it.
    pub const fn bamaco_support(&self, supported: u64, enabled: u64) -> u32 {
        if !self.platform_support {
            return 0;
        }
        let maco = if self.maco_support { MACO_SUPPORT } else { 0 };
        if self.entered {
            return maco | BACO_SUPPORT;
        }
        if supported & features::BACO != 0 && enabled & features::BACO == 0 {
            return 0;
        }
        maco | BACO_SUPPORT
    }

    /// amdgpu_device_detect_runtime_pm_mode for a fixed (not removable) dGPU.
    pub fn detect_mode(&mut self, param: i32, removable: bool, support: u32) -> RunpmMode {
        self.mode = if removable {
            RunpmMode::None
        } else {
            match param {
                RUNPM_PARAM_BAMACO if support & MACO_SUPPORT != 0 => RunpmMode::Bamaco,
                RUNPM_PARAM_BAMACO if support == BACO_SUPPORT => RunpmMode::Baco,
                RUNPM_PARAM_BACO if support & BACO_SUPPORT != 0 => RunpmMode::Baco,
                RUNPM_PARAM_AUTO | RUNPM_PARAM_AUTO_IGNORE_DISPLAYS if support & MACO_SUPPORT != 0 => RunpmMode::Bamaco,
                RUNPM_PARAM_AUTO | RUNPM_PARAM_AUTO_IGNORE_DISPLAYS if support != 0 => RunpmMode::Baco,
                _ => RunpmMode::None,
            }
        };
        self.mode
    }

    /// smu_v13_0_baco_enter: with the HDMI audio function awake during runtime PM,
    /// PMFW enters through ArmD3; otherwise EnterBaco, then a 10 ms settle.
    pub fn enter<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        audio_function: bool,
        sleep_ms: &mut dyn FnMut(u32),
    ) -> Result<()> {
        if self.mode == RunpmMode::None {
            return Err(Error::NotSupported);
        }

        if self.in_runpm && audio_function {
            mailbox.send(hw, PPSMC_MSG_ARM_D3, self.mode.sequence())?;
        } else if !self.entered {
            mailbox.send(hw, PPSMC_MSG_ENTER_BACO, self.mode.sequence())?;
            sleep_ms(BACO_SETTLE_MS);
        }

        self.entered = true;
        self.suspends = self.suspends.saturating_add(1);
        Ok(())
    }

    /// smu_v13_0_baco_exit: ArmD3 ULPS after a settle, or ExitBaco and the VBIOS
    /// scratch registers 6 and 7 cleared for the coming re-init.
    pub fn exit<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        mailbox: &mut SmuMailbox,
        audio_function: bool,
        scratch_dword: u32,
        sleep_ms: &mut dyn FnMut(u32),
    ) -> Result<()> {
        if self.in_runpm && audio_function {
            sleep_ms(BACO_SETTLE_MS);
            mailbox.send(hw, PPSMC_MSG_ARM_D3, BACO_SEQ_ULPS)?;
            mailbox.restart();
        } else if self.entered {
            mailbox.send(hw, PPSMC_MSG_EXIT_BACO, 0)?;
            mailbox.restart();
            hw.write_dword(scratch_dword + SCRATCH_CLEARED_FIRST, 0)?;
            hw.write_dword(scratch_dword + SCRATCH_CLEARED_FIRST + 1, 0)?;
        }

        self.entered = false;
        self.resumes = self.resumes.saturating_add(1);
        Ok(())
    }
}

/// The first VBIOS scratch register cleared after BACO exit (scratch 6, then 7).
const SCRATCH_CLEARED_FIRST: u32 = 6;

/// What amdgpu_pmops_runtime_checks looks at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunpmFacts {
    /// A connector reports connected; ignored when runpm is -2.
    pub displays_connected: bool,
    /// A CRTC is active.
    pub crtc_active: bool,
    /// User queues hold doorbells.
    pub user_queues: bool,
}

/// amdgpu_pmops_runtime_checks: Busy keeps the device awake.
pub fn runtime_checks(mode: RunpmMode, param: i32, facts: &RunpmFacts) -> Result<()> {
    if mode == RunpmMode::None {
        return Err(Error::Busy);
    }
    if param != RUNPM_PARAM_AUTO_IGNORE_DISPLAYS && facts.displays_connected {
        return Err(Error::Busy);
    }
    if facts.crtc_active || facts.user_queues {
        return Err(Error::Busy);
    }
    Ok(())
}
