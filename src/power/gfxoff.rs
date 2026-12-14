//! Module: slate_xtx::power::gfxoff
//! Purpose: the reference-counted GFXOFF control with the 100 ms enable delay (PM03).
//! Created: 2026-12-09
//! Ported from: amdgpu_gfx.c amdgpu_gfx_off_ctrl and amdgpu_gfx_off_delay_work_handler,
//! smu_v13_0.c smu_v13_0_gfx_off_control, Linux 7.4-rc6.
//! Architecture: a request (count up) disallows GFXOFF at once; the release that brings
//! the count to zero asks the kernel layer to arm a 100 ms delayed work, which then
//! allows GFXOFF under the device lock. Register access and resets hold a request.

use crate::error::{Error, Result};
use crate::ip::smu13::{SmuMailbox, PPSMC_MSG_ALLOW_GFX_OFF, PPSMC_MSG_DISALLOW_GFX_OFF};
use crate::ip::Hardware;

/// GFX_OFF_DELAY_ENABLE: the delay before GFXOFF is allowed again.
pub const GFXOFF_DELAY_MS: u64 = 100;
pub const GFXOFF_DELAY_NS: u64 = GFXOFF_DELAY_MS * 1_000_000;

/// PMFW 78.58.0: older SMU 13.0.0 firmware keeps FEATURE_GFXOFF out of the allowed
/// mask (smu_v13_0_0_init_allowed_features).
pub const GFXOFF_MIN_PMFW: u32 = 0x004e_3a00;

/// What the kernel layer must do with the delayed work after a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GfxoffAction {
    None,
    /// Arm (or re-arm) the delayed enable work.
    ArmDelay,
    /// Cancel the delayed enable work.
    CancelDelay,
}

/// adev->gfx.gfx_off_* state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GfxoffControl {
    /// pp_feature has PP_GFXOFF_MASK (the gfxoff parameter) and PMFW is new enough.
    pub supported: bool,
    /// gfx_off_req_count: amdgpu_device_init starts it at 1.
    pub req_count: u32,
    /// gfx_off_state: AllowGfxOff was sent and not withdrawn.
    pub state: bool,
    pub delay_pending: bool,
    /// Earliest monotonic ms at which the pending GFXOFF enable may fire.
    pub delay_deadline_ms: Option<u64>,
    pub allow_count: u64,
    pub disallow_count: u64,
}

impl GfxoffControl {
    pub const INITIAL: GfxoffControl = GfxoffControl {
        supported: false,
        req_count: 1,
        state: false,
        delay_pending: false,
        delay_deadline_ms: None,
        allow_count: 0,
        disallow_count: 0,
    };

    /// amdgpu_gfx_off_ctrl(adev, false): one more request; the first one cancels the
    /// delayed enable and, if GFXOFF was allowed, disallows it (waking GFX).
    pub fn request<H: Hardware + ?Sized>(&mut self, hw: &mut H, mailbox: &mut SmuMailbox) -> Result<GfxoffAction> {
        let mut action = GfxoffAction::None;

        if self.req_count == 0 {
            if self.delay_pending {
                self.delay_pending = false;
                self.delay_deadline_ms = None;
                action = GfxoffAction::CancelDelay;
            }
            if self.state && self.supported {
                mailbox.send(hw, PPSMC_MSG_DISALLOW_GFX_OFF, 0)?;
                self.disallow_count = self.disallow_count.saturating_add(1);
            }
            self.state = false;
        }

        self.req_count = self.req_count.saturating_add(1);
        Ok(action)
    }

    /// amdgpu_gfx_off_ctrl(adev, true): one request fewer; at zero, the delayed enable.
    pub fn release(&mut self) -> Result<GfxoffAction> {
        if self.req_count == 0 {
            return Err(Error::InvalidArgument);
        }

        self.req_count -= 1;
        if self.req_count == 0 && !self.state {
            self.delay_pending = true;
            self.delay_deadline_ms = None;
            return Ok(GfxoffAction::ArmDelay);
        }
        Ok(GfxoffAction::None)
    }

    /// Remaining ms before a pending GFXOFF enable may fire, stamping a fresh
    /// `GFXOFF_DELAY_MS` deadline when the release has not yet been timed.
    pub fn remaining_delay_ms(&mut self, now_ms: u64) -> Option<u64> {
        if !self.delay_pending || self.req_count != 0 || self.state {
            return None;
        }
        let deadline = *self.delay_deadline_ms.get_or_insert_with(|| now_ms.saturating_add(GFXOFF_DELAY_MS));
        Some(deadline.saturating_sub(now_ms))
    }

    /// amdgpu_gfx_off_delay_work_handler: allows GFXOFF if nothing asked for GFX since.
    pub fn delay_expired<H: Hardware + ?Sized>(&mut self, hw: &mut H, mailbox: &mut SmuMailbox) -> Result<bool> {
        if !self.delay_pending {
            return Ok(false);
        }
        self.delay_pending = false;
        self.delay_deadline_ms = None;

        if self.state || self.req_count != 0 {
            return Ok(false);
        }
        if self.supported {
            mailbox.send(hw, PPSMC_MSG_ALLOW_GFX_OFF, 0)?;
            self.allow_count = self.allow_count.saturating_add(1);
        }
        self.state = true;
        Ok(true)
    }

    /// After a reset or resume PMFW restarted with GFXOFF disallowed; an armed delay
    /// stays armed so it is sent again.
    pub fn firmware_restarted(&mut self) {
        self.state = false;
        self.delay_deadline_ms = None;
    }
}
