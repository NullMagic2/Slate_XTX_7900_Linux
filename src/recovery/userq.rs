//! Module: slate_xtx::recovery::userq
//! Purpose: the user_queue parameter and which engines take user queues (RC16).
//! Created: 2026-12-09
//! Ported from: the user_queue parameter as amdgpu_drv.c, gfx_v11_0.c (early_init,
//! sw_init) and sdma_v6_0.c (early_init, sw_init) read it, Linux 7.4-rc6.
//! Architecture: kernel/recovery.rs resolves the policy at probe against the firmware
//! gates; userq::manager takes queues only on the engines it allows. Hang detection,
//! the MES queue reset and the USERQ escalation live in userq::manager (M12).

use crate::firmware::catalog::FirmwareVersions;
use crate::firmware::gates::{USER_QUEUES_ME, USER_QUEUES_MEC, USER_QUEUES_MES, USER_QUEUES_PFP};

/// The user_queue module parameter (amdgpu_user_queue): -1 auto, the default, and 0
/// disable; 1 enables user queues beside kernel queues; 2 enables them without kernel
/// queues. Any other value takes the default branch, as upstream's switch does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserQueueParam {
    Auto,
    Disabled,
    Enabled,
    EnabledWithoutKernelQueues,
}

impl UserQueueParam {
    pub const DEFAULT: i32 = -1;

    pub const fn from_param(value: i32) -> UserQueueParam {
        match value {
            -1 => UserQueueParam::Auto,
            1 => UserQueueParam::Enabled,
            2 => UserQueueParam::EnabledWithoutKernelQueues,
            _ => UserQueueParam::Disabled,
        }
    }

    /// disable_uq of gfx_v11_0 and sdma_v6_0 early_init: only 1 and 2 enable.
    pub const fn disables_user_queues(self) -> bool {
        matches!(self, UserQueueParam::Auto | UserQueueParam::Disabled)
    }
}

/// SDMA 6.0.0 user queues need SDMA firmware 27 (sdma_v6_0_sw_init).
pub const USER_QUEUES_SDMA: u32 = 27;

/// Which engines take user queues (adev->userq_funcs), and whether kernel queues were
/// asked off. Kernel queues stay either way: Slate's own submission needs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserQueuePolicy {
    pub param: UserQueueParam,
    pub gfx_compute: bool,
    pub sdma: bool,
    pub kernel_queues_off_requested: bool,
}

impl UserQueuePolicy {
    pub const DEFAULT: UserQueuePolicy = UserQueuePolicy {
        param: UserQueueParam::Auto,
        gfx_compute: false,
        sdma: false,
        kernel_queues_off_requested: false,
    };

    /// gfx_v11_0_sw_init for GC 11.0.0 and sdma_v6_0_sw_init for SDMA 6.0.0.
    pub fn new(param: UserQueueParam, firmware: &FirmwareVersions) -> UserQueuePolicy {
        let enabled = !param.disables_user_queues();

        UserQueuePolicy {
            param,
            gfx_compute: enabled
                && firmware.me >= USER_QUEUES_ME
                && firmware.pfp >= USER_QUEUES_PFP
                && firmware.mec >= USER_QUEUES_MEC
                && firmware.mes >= USER_QUEUES_MES,
            sdma: enabled && firmware.sdma >= USER_QUEUES_SDMA,
            kernel_queues_off_requested: param == UserQueueParam::EnabledWithoutKernelQueues,
        }
    }

    /// Whether any engine would take user queues, so the hang detector has work.
    pub const fn any(&self) -> bool {
        self.gfx_compute || self.sdma
    }
}

impl Default for UserQueuePolicy {
    fn default() -> UserQueuePolicy {
        UserQueuePolicy::DEFAULT
    }
}
