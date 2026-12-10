//! Module: slate_xtx::device::ip
//! Purpose: the IP block trait and the ordered lifecycle every block goes through.
//! Created: 2026-12-09
//! Ported from: amd_shared.h amd_ip_funcs and amdgpu_device.c (ip_early_init, ip_init,
//! hw_init_phase1/2, fw_loading, ip_late_init, ip_fini_early, ip_fini, suspend and
//! resume phases), Linux 7.4-rc6.
//! Architecture: device code registers blocks in the upstream discovery order; this
//! module owns the order, the per-block status and partial unwinding. Blocks own their
//! hardware sequences and reach registers through the context type C.

use crate::error::{Error, Result};

/// Block types, as AMD_IP_BLOCK_TYPE_*; the phase tables select blocks by type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockType {
    Common,
    Gmc,
    Ih,
    Smc,
    Psp,
    Dce,
    Gfx,
    Sdma,
    Vcn,
    Jpeg,
    Mes,
    Ras,
}

/// Clock and power gating requests (AMD_CG_STATE_* and AMD_PG_STATE_*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatingState {
    Gate,
    Ungate,
}

/// The upstream amd_ip_funcs hooks. Every hook has a default that does nothing, so a
/// block implements only what it needs. early_init returns Error::NoDevice when the
/// block is absent on this part, as upstream's -ENOENT, which marks it invalid.
pub trait IpBlock<C> {
    fn block_type(&self) -> BlockType;
    fn name(&self) -> &'static str;

    fn early_init(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn late_init(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn sw_init(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn sw_fini(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn early_fini(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn hw_init(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn hw_fini(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn late_fini(&mut self, _context: &mut C) {}

    fn prepare_suspend(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn suspend(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn resume(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn complete(&mut self, _context: &mut C) {}

    fn wait_for_idle(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn soft_reset(&mut self, _context: &mut C) -> Result<()> {
        Ok(())
    }

    fn set_clockgating_state(&mut self, _context: &mut C, _state: GatingState) -> Result<()> {
        Ok(())
    }

    fn set_powergating_state(&mut self, _context: &mut C, _state: GatingState) -> Result<()> {
        Ok(())
    }

    fn get_clockgating_state(&mut self, _context: &mut C) -> u64 {
        0
    }

    fn dump_ip_state(&mut self, _context: &mut C) {}

    /// Writes a readable state summary into output and returns the bytes used.
    fn print_ip_state(&mut self, _context: &mut C, _output: &mut [u8]) -> usize {
        0
    }
}

/// Per-block status (struct amdgpu_ip_block_status). It is what makes teardown
/// idempotent: every fini step runs only for blocks whose flag says it is needed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockStatus {
    pub valid: bool,
    pub sw: bool,
    pub hw: bool,
    pub late_initialized: bool,
    pub hang: bool,
}

impl BlockStatus {
    /// A block that has not been through any step.
    pub const EMPTY: BlockStatus =
        BlockStatus { valid: false, sw: false, hw: false, late_initialized: false, hang: false };
}

/// Device-wide steps the lifecycle runs between blocks, as upstream does inline.
pub trait LifecycleHooks {
    /// After GMC hw_init: scratch memory, writeback slots and other GPU memory users.
    fn after_gmc_hw_init(&mut self) -> Result<()> {
        Ok(())
    }

    /// After the PSP step of fw_loading: amdgpu_pm_load_smu_firmware.
    fn load_smu_firmware(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Blocks a device can register; Navi 31 has eleven.
pub const MAX_IP_BLOCKS: usize = 16;

/// Which half of a device-level failure an unwind reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockFailure {
    pub block: BlockType,
    pub step: Step,
    pub error: Error,
}

/// The lifecycle step a failure happened in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    EarlyInit,
    SwInit,
    HwInit,
    LateInit,
    Suspend,
    Resume,
    Gating,
}

/// The ordered set of blocks of one device and their status.
pub struct IpLifecycle<'b, C> {
    blocks: [Option<&'b mut dyn IpBlock<C>>; MAX_IP_BLOCKS],
    status: [BlockStatus; MAX_IP_BLOCKS],
    count: usize,
}

impl<'b, C: LifecycleHooks> IpLifecycle<'b, C> {
    /// An empty set.
    pub fn new() -> IpLifecycle<'b, C> {
        IpLifecycle {
            blocks: [const { None }; MAX_IP_BLOCKS],
            status: [BlockStatus::default(); MAX_IP_BLOCKS],
            count: 0,
        }
    }

    /// A set whose blocks resume from a saved status, so a device keeps its block state
    /// between probe, suspend and remove while the lifecycle itself is rebuilt each time.
    pub fn with_status(status: [BlockStatus; MAX_IP_BLOCKS]) -> IpLifecycle<'b, C> {
        IpLifecycle { blocks: [const { None }; MAX_IP_BLOCKS], status, count: 0 }
    }

    /// The status of every slot, to save across lifecycle rebuilds.
    pub fn statuses(&self) -> [BlockStatus; MAX_IP_BLOCKS] {
        self.status
    }

    /// Appends a block; registration order is the init order (amdgpu_device_ip_block_add).
    pub fn add(&mut self, block: &'b mut dyn IpBlock<C>) -> Result<()> {
        if self.count == MAX_IP_BLOCKS {
            return Err(Error::Busy);
        }

        self.blocks[self.count] = Some(block);
        self.count += 1;

        Ok(())
    }

    /// Status of block index.
    pub fn status(&self, index: usize) -> BlockStatus {
        self.status[index]
    }

    /// Type of block index.
    pub fn block_type(&self, index: usize) -> Option<BlockType> {
        self.blocks.get(index)?.as_ref().map(|block| block.block_type())
    }

    /// Number of registered blocks.
    pub fn len(&self) -> usize {
        self.count
    }

    /// True when no block is registered.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn block(&mut self, index: usize) -> &mut dyn IpBlock<C> {
        self.blocks[index].as_deref_mut().expect("registered block")
    }

    fn fail(&self, index: usize, step: Step, error: Error) -> BlockFailure {
        BlockFailure { block: self.block_type(index).unwrap_or(BlockType::Common), step, error }
    }

    /// early_init for every block; NoDevice marks a block invalid, other errors fail.
    pub fn early_init(&mut self, context: &mut C) -> core::result::Result<(), BlockFailure> {
        for index in 0..self.count {
            match self.block(index).early_init(context) {
                Ok(()) => self.status[index].valid = true,
                Err(Error::NoDevice) => self.status[index].valid = false,
                Err(error) => return Err(self.fail(index, Step::EarlyInit, error)),
            }
        }

        Ok(())
    }

    fn hw_init_block(&mut self, index: usize, context: &mut C) -> core::result::Result<(), BlockFailure> {
        self.block(index).hw_init(context).map_err(|error| self.fail(index, Step::HwInit, error))?;
        self.status[index].hw = true;

        Ok(())
    }

    /// sw_init in order, with COMMON and GMC brought up early (amdgpu_device_ip_init),
    /// then hardware phase 1, firmware loading and phase 2. On failure every block that
    /// came up is taken down again in reverse, so the device is left as before.
    pub fn init(&mut self, context: &mut C) -> core::result::Result<(), BlockFailure> {
        let result = self.init_steps(context);

        if result.is_err() {
            self.fini(context);
        }

        result
    }

    fn init_steps(&mut self, context: &mut C) -> core::result::Result<(), BlockFailure> {
        for index in 0..self.count {
            if !self.status[index].valid {
                continue;
            }

            self.block(index).sw_init(context).map_err(|error| self.fail(index, Step::SwInit, error))?;
            self.status[index].sw = true;

            match self.block_type(index) {
                // COMMON first so GMC finds the SoC set up; GMC early so GPU memory works.
                Some(BlockType::Common) => self.hw_init_block(index, context)?,
                Some(BlockType::Gmc) => {
                    self.hw_init_block(index, context)?;
                    context.after_gmc_hw_init().map_err(|error| self.fail(index, Step::HwInit, error))?;
                }
                _ => {}
            }
        }

        self.hw_init_phase(context, HwPhase::One)?;
        self.fw_loading(context)?;
        self.hw_init_phase(context, HwPhase::Two)
    }

    fn hw_init_phase(&mut self, context: &mut C, phase: HwPhase) -> core::result::Result<(), BlockFailure> {
        for index in 0..self.count {
            let status = self.status[index];

            if !status.sw || status.hw {
                continue;
            }

            let in_phase_one = matches!(self.block_type(index), Some(BlockType::Common | BlockType::Ih));

            if phase == HwPhase::Two || in_phase_one {
                self.hw_init_block(index, context)?;
            }
        }

        Ok(())
    }

    /// PSP hw_init, or resume after a reset or suspend, then the SMU firmware load.
    fn fw_loading(&mut self, context: &mut C) -> core::result::Result<(), BlockFailure> {
        self.psp_step(context, false)?;

        context.load_smu_firmware().map_err(|error| BlockFailure { block: BlockType::Smc, step: Step::HwInit, error })
    }

    fn psp_step(&mut self, context: &mut C, resuming: bool) -> core::result::Result<(), BlockFailure> {
        for index in 0..self.count {
            if self.block_type(index) != Some(BlockType::Psp) || !self.status[index].sw {
                continue;
            }

            if self.status[index].hw {
                break;
            }

            if resuming {
                self.resume_block(index, context)?;
            } else {
                self.hw_init_block(index, context)?;
            }

            break;
        }

        Ok(())
    }

    /// late_init for every block that came up (amdgpu_device_ip_late_init).
    pub fn late_init(&mut self, context: &mut C) -> core::result::Result<(), BlockFailure> {
        for index in 0..self.count {
            if !self.status[index].hw {
                continue;
            }

            self.block(index).late_init(context).map_err(|error| self.fail(index, Step::LateInit, error))?;
            self.status[index].late_initialized = true;
        }

        self.set_cg_state(context, GatingState::Gate)?;
        self.set_pg_state(context, GatingState::Gate)
    }

    /// Clock gating for every late-initialized block: forward to gate, in reverse to
    /// ungate (amdgpu_device_set_cg_state). VCN and JPEG gate themselves.
    pub fn set_cg_state(&mut self, context: &mut C, state: GatingState) -> core::result::Result<(), BlockFailure> {
        for position in 0..self.count {
            let index = if state == GatingState::Gate { position } else { self.count - position - 1 };

            if self.gating_applies(index) {
                self.block(index)
                    .set_clockgating_state(context, state)
                    .map_err(|error| self.fail(index, Step::Gating, error))?;
            }
        }

        Ok(())
    }

    /// Power gating, in the same order and with the same skips (amdgpu_device_set_pg_state).
    pub fn set_pg_state(&mut self, context: &mut C, state: GatingState) -> core::result::Result<(), BlockFailure> {
        for position in 0..self.count {
            let index = if state == GatingState::Gate { position } else { self.count - position - 1 };

            if self.gating_applies(index) {
                self.block(index)
                    .set_powergating_state(context, state)
                    .map_err(|error| self.fail(index, Step::Gating, error))?;
            }
        }

        Ok(())
    }

    fn gating_applies(&self, index: usize) -> bool {
        self.status[index].late_initialized && !matches!(self.block_type(index), Some(BlockType::Vcn | BlockType::Jpeg))
    }

    /// Full teardown in upstream order: early_fini, hw_fini in reverse, sw_fini in
    /// reverse, late_fini in reverse. Each step checks the status flags, so calling
    /// this twice, or after a partial init, never repeats or skips a step.
    pub fn fini(&mut self, context: &mut C) {
        // amdgpu_device_fini_hw ungates power, then clocks, before any block stops.
        let _ = self.set_pg_state(context, GatingState::Ungate);
        let _ = self.set_cg_state(context, GatingState::Ungate);

        for index in 0..self.count {
            if self.status[index].valid {
                let _ = self.block(index).early_fini(context);
            }
        }

        for index in (0..self.count).rev() {
            if self.status[index].hw {
                let _ = self.block(index).hw_fini(context);
                self.status[index].hw = false;
            }
        }

        for index in (0..self.count).rev() {
            if self.status[index].sw {
                let _ = self.block(index).sw_fini(context);
                self.status[index].sw = false;
                self.status[index].valid = false;
            }
        }

        for index in (0..self.count).rev() {
            if self.status[index].late_initialized {
                self.block(index).late_fini(context);
                self.status[index].late_initialized = false;
            }
        }
    }

    fn suspend_block(&mut self, index: usize, context: &mut C) -> core::result::Result<(), BlockFailure> {
        self.block(index).suspend(context).map_err(|error| self.fail(index, Step::Suspend, error))?;
        self.status[index].hw = false;

        Ok(())
    }

    fn resume_block(&mut self, index: usize, context: &mut C) -> core::result::Result<(), BlockFailure> {
        self.block(index).resume(context).map_err(|error| self.fail(index, Step::Resume, error))?;
        self.status[index].hw = true;

        Ok(())
    }

    /// amdgpu_device_ip_suspend before an ASIC reset: every running block is suspended in
    /// reverse and marked down even when its suspend fails, since the hardware is hung
    /// and the reset follows anyway; nothing resumes on failure. Returns the first failure.
    pub fn suspend_for_reset(&mut self, context: &mut C) -> Option<BlockFailure> {
        let _ = self.set_pg_state(context, GatingState::Ungate);
        let _ = self.set_cg_state(context, GatingState::Ungate);
        let mut first = None;

        for index in (0..self.count).rev() {
            if !self.status[index].valid || !self.status[index].hw {
                continue;
            }

            if let Err(error) = self.block(index).suspend(context) {
                first = first.or(Some(self.fail(index, Step::Suspend, error)));
            }
            self.status[index].hw = false;
        }

        first
    }

    /// Suspend phase 1: display blocks in reverse; on failure display resumes again.
    pub fn suspend_phase1(&mut self, context: &mut C) -> core::result::Result<(), BlockFailure> {
        self.set_pg_state(context, GatingState::Ungate)?;
        self.set_cg_state(context, GatingState::Ungate)?;

        for index in (0..self.count).rev() {
            if !self.status[index].valid || self.block_type(index) != Some(BlockType::Dce) {
                continue;
            }

            if let Err(failure) = self.suspend_block(index, context) {
                let _ = self.resume_phase(context, ResumePhase::Three);
                let _ = self.set_pg_state(context, GatingState::Gate);
                let _ = self.set_cg_state(context, GatingState::Gate);
                return Err(failure);
            }
        }

        Ok(())
    }

    /// Suspend phase 2: every other running block in reverse; on failure the blocks
    /// already suspended resume through phases 1 and 2, as upstream's unwind does.
    pub fn suspend_phase2(&mut self, context: &mut C) -> core::result::Result<(), BlockFailure> {
        for index in (0..self.count).rev() {
            let status = self.status[index];

            if !status.valid || !status.hw || self.block_type(index) == Some(BlockType::Dce) {
                continue;
            }

            if let Err(failure) = self.suspend_block(index, context) {
                let _ = self.resume_phase(context, ResumePhase::One);
                let _ = self.psp_step(context, true);
                let _ = self.resume_phase(context, ResumePhase::Two);
                return Err(failure);
            }
        }

        Ok(())
    }

    /// Resume in the upstream order: COMMON, GMC and IH; firmware loading; everything
    /// else; display last. Post-reset re-init uses the same phases.
    pub fn resume(&mut self, context: &mut C) -> core::result::Result<(), BlockFailure> {
        self.resume_phase(context, ResumePhase::One)?;
        self.psp_step(context, true)?;
        context.load_smu_firmware().map_err(|error| BlockFailure {
            block: BlockType::Smc,
            step: Step::Resume,
            error,
        })?;
        self.resume_phase(context, ResumePhase::Two)?;
        self.resume_phase(context, ResumePhase::Three)
    }

    /// One resume phase (amdgpu_device_ip_resume_phase1, 2 or 3).
    pub fn resume_phase(&mut self, context: &mut C, phase: ResumePhase) -> core::result::Result<(), BlockFailure> {
        for index in 0..self.count {
            let status = self.status[index];

            if !status.valid || status.hw {
                continue;
            }

            let selected = match (phase, self.block_type(index)) {
                (ResumePhase::One, Some(BlockType::Common | BlockType::Gmc | BlockType::Ih)) => true,
                (ResumePhase::Two, Some(BlockType::Common | BlockType::Gmc | BlockType::Ih)) => false,
                (ResumePhase::Two, Some(BlockType::Dce | BlockType::Psp)) => false,
                (ResumePhase::Two, _) => true,
                (ResumePhase::Three, Some(BlockType::Dce)) => true,
                _ => false,
            };

            if selected {
                self.resume_block(index, context)?;
            }
        }

        Ok(())
    }
}

impl<C: LifecycleHooks> Default for IpLifecycle<'_, C> {
    fn default() -> Self {
        IpLifecycle::new()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HwPhase {
    One,
    Two,
}

/// Resume phases: 1 is COMMON, GMC and IH; 2 is the rest but PSP and display; 3 is display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumePhase {
    One,
    Two,
    Three,
}

/// The Navi 31 registration order (amdgpu_discovery_set_ip_blocks, bare metal, PSP
/// firmware loading): COMMON, GMC, IH, PSP, SMU, display, GFX, SDMA, VCN and JPEG, MES.
pub const NAVI31_BLOCK_ORDER: [BlockType; 11] = [
    BlockType::Common,
    BlockType::Gmc,
    BlockType::Ih,
    BlockType::Psp,
    BlockType::Smc,
    BlockType::Dce,
    BlockType::Gfx,
    BlockType::Sdma,
    BlockType::Vcn,
    BlockType::Jpeg,
    BlockType::Mes,
];
