//! Module: slate_xtx::display
//! Purpose: the display block (DCN 3.2): its place in the IP lifecycle, the state it
//! owns around the vendored display core, and the freeze and replay across resets.
//! Created: 2026-12-09
//! Ported from: amdgpu_dm.c (dm_early_init, dm_sw_init, dm_hw_init, dm_hw_fini,
//! dm_suspend and dm_resume with their reset branches) and amdgpu_dm_dmub.c
//! (dm_init_microcode), Linux 7.4-rc6.
//! Architecture: device::probe registers Display last, so the resume phases run it in
//! phase 3. Each hook asks kernel/dm, through DisplayContext, to run one step on the
//! display thread, where DC has a fresh stack. Rust owns every object that outlives a
//! step: the manager, the frozen state of a reset and the saved state of a suspend.

pub mod arena;
pub mod edid;
pub mod irq;
pub mod mst;
pub mod pool;
pub mod timing;
pub mod vrr;

use crate::device::discovery::{IpMap, CLKA_HWID, DMU_HWID, MAX_BASE_ADDRESSES, NBIF_HWID};
use crate::device::ip::{BlockType, IpBlock};
use crate::error::{Error, Result};
use crate::firmware::catalog::names;
use crate::ip::gmc11::McLayout;
use crate::ip::Hardware;
use crate::owners::objects::{FirmwareImage, ObjectBridge};
use crate::owners::{BridgeObject, OwnerKind, ReleaseFn};
use crate::regs::gc_11_0_0::{self as gc, gb_addr_config};
use crate::submit::GpuMemory;
use pool::DISPLAY_POOL_BYTES;

/// DCN 3.2.0, the only display IP Slate drives.
pub const DCN_MAJOR: u8 = 3;
pub const DCN_MINOR: u8 = 2;
pub const DCN_REVISION: u8 = 0;

/// The pool sits on a 2 MiB boundary, as the VRAM manager's blocks do.
pub const POOL_ALIGN: u64 = 2 << 20;

/// Byte offsets in struct dmcub_firmware_header_v1_0 (amdgpu_ucode.h): the common
/// header's ucode_version and ucode_array_offset_bytes, then the DMCUB fields.
const DMCUB_UCODE_VERSION: usize = 16;
const DMCUB_ARRAY_OFFSET: usize = 24;
const DMCUB_INST_CONST_BYTES: usize = 32;
const DMCUB_BSS_DATA_BYTES: usize = 36;
const DMCUB_HEADER_BYTES: usize = 40;

/// The steps kernel/dm runs on its display thread; values mirror bridge.h.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DisplayOp {
    /// dm_hw_init: create DC, start DMUB, initialise the hardware, detect every link.
    HwInit = 1,
    /// dm_hw_fini: interrupts off, streams off, DMUB stopped.
    HwFini = 2,
    /// dm_suspend for S3 or hibernation; returns the saved atomic state.
    Suspend = 3,
    /// dm_resume; the argument is the saved atomic state, or 0.
    Resume = 4,
    /// dm_suspend before a reset: copy DC's state, commit zero streams, interrupts off;
    /// returns the copy.
    Freeze = 5,
    /// dm_resume after a reset: replay the copy (the argument) or, with 0, start empty.
    Replay = 6,
    /// RC14: the device is lost; stop touching DCN and leave the last frame up.
    HoldStatic = 7,
}

/// Where the display is in its life.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisplayPhase {
    /// No hardware state: before hw_init or after hw_fini.
    #[default]
    Off,
    Running,
    /// Between the halt and re-init of a full reset (DP05).
    Frozen,
    /// System suspend (DP06).
    Suspended,
    /// The device was lost; scanout is left as it was.
    Lost,
}

/// Facts probe hands the block before the lifecycle runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayPrepare {
    pub cookie: u64,
    pub pdev: u64,
    pub registers: u64,
    pub vram_bar: u64,
    pub vbios: u64,
    pub vbios_offset: u64,
    pub vbios_length: u64,
    pub atom_scratch: u64,
    pub chip_id: u16,
    pub revision: u8,
}

/// The parts of the DMCUB file DM needs: PSP loads the instructions, DM copies the
/// BSS data and checks the version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmcubLayout {
    pub version: u32,
    pub inst_const_offset: u32,
    pub inst_const_bytes: u32,
    pub bss_data_offset: u32,
    pub bss_data_bytes: u32,
}

/// Everything kernel/dm needs to create DC; mirrors struct slate_xtx_display_setup.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplaySetup {
    pub cookie: u64,
    pub pdev: u64,
    pub registers: u64,
    pub vram_bar: u64,
    pub vbios: u64,
    pub vbios_offset: u64,
    pub vbios_length: u64,
    pub dmcub_firmware: u64,
    pub fb_start: u64,
    pub fb_offset: u64,
    pub pool_offset: u64,
    pub pool_bytes: u64,
    pub pool_gpu_address: u64,
    pub dcn_bases: [u32; MAX_BASE_ADDRESSES],
    pub nbio_bases: [u32; MAX_BASE_ADDRESSES],
    pub clk_bases: [u32; MAX_BASE_ADDRESSES],
    pub dmcub_version: u32,
    pub dmcub_inst_const_offset: u32,
    pub dmcub_inst_const_bytes: u32,
    pub dmcub_bss_data_offset: u32,
    pub dmcub_bss_data_bytes: u32,
    pub external_rev_id: u32,
    pub chip_id: u32,
    pub revision: u32,
    pub tiling: TilingFacts,
    /// The ATOM scratch area, for Rust's interpreter only; kernel/dm ignores it.
    pub atom_scratch: u64,
}

/// GFX 11 tiling facts DC needs for every tiled surface (gb_addr_config_fields).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TilingFacts {
    pub num_pipes: u32,
    pub num_pkrs: u32,
    pub num_se: u32,
    pub num_rb_per_se: u32,
    pub max_compress_frags: u32,
    pub pipe_interleave: u32,
}

impl TilingFacts {
    /// gfx_v11_0_gpu_early_init's decoding of GB_ADDR_CONFIG.
    pub fn decode(gb_addr_config: u32) -> TilingFacts {
        let gb_addr_config = if gb_addr_config == 0 {
            gc::GB_ADDR_CONFIG_DEFAULT
        } else {
            gb_addr_config
        };

        TilingFacts {
            num_pipes: 1 << gb_addr_config::NUM_PIPES.get(gb_addr_config),
            num_pkrs: 1 << gb_addr_config::NUM_PKRS.get(gb_addr_config),
            num_se: 1 << gb_addr_config::NUM_SHADER_ENGINES.get(gb_addr_config),
            num_rb_per_se: 1 << gb_addr_config::NUM_RB_PER_SE.get(gb_addr_config),
            max_compress_frags: 1 << gb_addr_config::MAX_COMPRESSED_FRAGS.get(gb_addr_config),
            pipe_interleave: 1 << (8 + gb_addr_config::PIPE_INTERLEAVE_SIZE.get(gb_addr_config)),
        }
    }
}

/// What the display block reaches beyond registers and kernel VRAM.
pub trait DisplayContext: Hardware + GpuMemory {
    type Objects: ObjectBridge;

    fn display_objects(&mut self) -> Self::Objects;
    /// False when the bridge has no display manager; the block then stays absent.
    fn display_supported(&self) -> bool;
    fn display_layout(&self) -> Option<McLayout>;
    /// GC 11.0.0's external revision (adev->external_rev_id), which DC decodes.
    fn display_external_rev(&mut self) -> Result<u32>;
    /// Creates the display manager; returns its handle for a DisplayManager owner.
    fn display_create(&mut self, setup: &DisplaySetup) -> Result<u64>;
    /// Runs one step on the display thread and returns its result handle, or 0.
    fn display_op(&mut self, manager: u64, op: DisplayOp, argument: u64) -> Result<u64>;
    fn display_release(&self) -> ReleaseFn;
    /// Forgets the kernel side of a device whose manager was released.
    fn display_teardown(&mut self, _cookie: u64) {}
}

/// Counters for the debugfs display file and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayStats {
    pub freezes: u64,
    pub replays: u64,
    pub replay_failures: u64,
    pub suspends: u64,
    pub resumes: u64,
    pub static_holds: u64,
}

/// The display block of one device.
#[derive(Debug, Default)]
pub struct Display {
    prepare: DisplayPrepare,
    firmware: Option<FirmwareImage>,
    dmcub: DmcubLayout,
    pool_offset: Option<u64>,
    manager: Option<BridgeObject>,
    frozen: Option<BridgeObject>,
    saved: Option<BridgeObject>,
    reset_mode: bool,
    phase: DisplayPhase,
    pub stats: DisplayStats,
}

impl Display {
    pub const fn new() -> Display {
        Display {
            prepare: DisplayPrepare {
                cookie: 0,
                pdev: 0,
                registers: 0,
                vram_bar: 0,
                vbios: 0,
                vbios_offset: 0,
                vbios_length: 0,
                atom_scratch: 0,
                chip_id: 0,
                revision: 0,
            },
            firmware: None,
            dmcub: DmcubLayout {
                version: 0,
                inst_const_offset: 0,
                inst_const_bytes: 0,
                bss_data_offset: 0,
                bss_data_bytes: 0,
            },
            pool_offset: None,
            manager: None,
            frozen: None,
            saved: None,
            reset_mode: false,
            phase: DisplayPhase::Off,
            stats: DisplayStats {
                freezes: 0,
                replays: 0,
                replay_failures: 0,
                suspends: 0,
                resumes: 0,
                static_holds: 0,
            },
        }
    }

    /// Records what probe learned before the lifecycle starts.
    pub fn prepare(&mut self, prepare: DisplayPrepare) {
        self.prepare = prepare;
    }

    /// The reset path sets this around halt and re-init, so suspend and resume freeze
    /// and replay instead of saving an atomic state for S3.
    pub fn set_reset_mode(&mut self, reset: bool) {
        self.reset_mode = reset;
    }

    pub fn phase(&self) -> DisplayPhase {
        self.phase
    }

    /// The manager's handle, for interrupts and the KMS hooks; None without display.
    pub fn manager(&self) -> Option<u64> {
        self.manager.as_ref().map(BridgeObject::handle)
    }

    /// True while a reset's frozen copy is held.
    pub fn is_frozen(&self) -> bool {
        self.frozen.is_some()
    }

    pub fn dmcub(&self) -> DmcubLayout {
        self.dmcub
    }

    /// Forgets everything, as ProbedDevice::reset does after remove.
    pub fn reset(&mut self) {
        self.frozen = None;
        self.saved = None;
        self.manager = None;
        self.firmware = None;
        self.pool_offset = None;
        self.phase = DisplayPhase::Off;
        self.reset_mode = false;
    }

    /// RC14: the device is lost. The frozen copy is freed, since nothing will replay
    /// it, and the manager stops programming DCN so the last frame stays up.
    pub fn hold_static_frame<C: DisplayContext>(&mut self, context: &mut C) {
        self.frozen = None;
        self.saved = None;

        if let Some(manager) = self.manager() {
            let _ = context.display_op(manager, DisplayOp::HoldStatic, 0);
            self.stats.static_holds += 1;
        }

        self.phase = DisplayPhase::Lost;
    }

    fn op<C: DisplayContext>(&self, context: &mut C, op: DisplayOp, argument: u64) -> Result<u64> {
        let manager = self.manager().ok_or(Error::NoDevice)?;

        context.display_op(manager, op, argument)
    }

    /// Adopts a handle a step returned; zero means the step had nothing to keep.
    fn adopt<C: DisplayContext>(context: &C, kind: OwnerKind, handle: u64) -> Option<BridgeObject> {
        if handle == 0 {
            return None;
        }

        Some(BridgeObject::adopt(kind, handle, context.display_release()))
    }

    fn setup<C: DisplayContext>(&self, context: &mut C, pool_offset: u64) -> Result<DisplaySetup> {
        let layout = context.display_layout().ok_or(Error::Busy)?;
        let map = context.ip_map();
        let dmcub_firmware = self.firmware.as_ref().map(FirmwareImage::handle).ok_or(Error::NoDevice)?;

        Ok(DisplaySetup {
            cookie: self.prepare.cookie,
            pdev: self.prepare.pdev,
            registers: self.prepare.registers,
            vram_bar: self.prepare.vram_bar,
            vbios: self.prepare.vbios,
            vbios_offset: self.prepare.vbios_offset,
            vbios_length: self.prepare.vbios_length,
            dmcub_firmware,
            fb_start: layout.fb_start,
            fb_offset: layout.vram_base_offset,
            pool_offset,
            pool_bytes: DISPLAY_POOL_BYTES,
            pool_gpu_address: context.vram_gpu_address(pool_offset),
            dcn_bases: ip_bases(map, DMU_HWID),
            nbio_bases: ip_bases(map, NBIF_HWID),
            clk_bases: ip_bases(map, CLKA_HWID),
            dmcub_version: self.dmcub.version,
            dmcub_inst_const_offset: self.dmcub.inst_const_offset,
            dmcub_inst_const_bytes: self.dmcub.inst_const_bytes,
            dmcub_bss_data_offset: self.dmcub.bss_data_offset,
            dmcub_bss_data_bytes: self.dmcub.bss_data_bytes,
            external_rev_id: context.display_external_rev()?,
            chip_id: self.prepare.chip_id as u32,
            revision: self.prepare.revision as u32,
            // Read here, as amdgpu_dm does, since GFX has not run hw_init yet.
            tiling: TilingFacts::decode(context.read(gc::GB_ADDR_CONFIG)?),
            atom_scratch: self.prepare.atom_scratch,
        })
    }
}

/// Register bases of instance 0 of an IP, zero where the IP reported fewer.
pub fn ip_bases(map: &IpMap, hw_id: u16) -> [u32; MAX_BASE_ADDRESSES] {
    let mut bases = [0; MAX_BASE_ADDRESSES];

    if let Some(entry) = map.find(hw_id, 0) {
        for (index, base) in bases.iter_mut().enumerate() {
            *base = entry.base(index).unwrap_or(0);
        }
    }

    bases
}

/// True when the map has a usable DCN 3.2.0 (not harvested).
pub fn dcn_present(map: &IpMap) -> bool {
    match map.find(DMU_HWID, 0) {
        Some(entry) => {
            let version = entry.version;

            !entry.harvested
                && version.major == DCN_MAJOR
                && version.minor == DCN_MINOR
                && version.revision == DCN_REVISION
        }
        None => false,
    }
}

/// Reads the DMCUB header fields DM needs (dm_init_microcode and dm_dmub_sw_init).
pub fn parse_dmcub_header(header: &[u8], file_bytes: u64) -> Result<DmcubLayout> {
    if header.len() < DMCUB_HEADER_BYTES {
        return Err(Error::InvalidArgument);
    }

    let field = |offset: usize| {
        u32::from_le_bytes([header[offset], header[offset + 1], header[offset + 2], header[offset + 3]])
    };
    let array = field(DMCUB_ARRAY_OFFSET);
    let inst_const_bytes = field(DMCUB_INST_CONST_BYTES);
    let bss_data_bytes = field(DMCUB_BSS_DATA_BYTES);
    let end = array as u64 + inst_const_bytes as u64 + bss_data_bytes as u64;

    if inst_const_bytes == 0 || end > file_bytes {
        return Err(Error::InvalidArgument);
    }

    Ok(DmcubLayout {
        version: field(DMCUB_UCODE_VERSION),
        inst_const_offset: array,
        inst_const_bytes,
        bss_data_offset: array + inst_const_bytes,
        bss_data_bytes,
    })
}

impl<C: DisplayContext> IpBlock<C> for Display {
    fn block_type(&self) -> BlockType {
        BlockType::Dce
    }

    fn name(&self) -> &'static str {
        "dm"
    }

    /// dm_early_init and dm_init_microcode: DCN 3.2 must be present and its DMUB
    /// firmware readable; without either the card runs headless, as with dc=0.
    fn early_init(&mut self, context: &mut C) -> Result<()> {
        if !context.display_supported() || !dcn_present(context.ip_map()) || self.prepare.cookie == 0 {
            return Err(Error::NoDevice);
        }

        let mut objects = context.display_objects();
        let image = FirmwareImage::request(&mut objects, names::DMCUB).map_err(|_| Error::NoDevice)?;
        let mut header = [0u8; DMCUB_HEADER_BYTES];

        image.copy(&mut objects, 0, &mut header)?;
        self.dmcub = parse_dmcub_header(&header, image.size())?;
        self.firmware = Some(image);

        Ok(())
    }

    /// dm_sw_init: the GPU memory DC and DMUB use, then the manager, DMUB's service
    /// and its windows inside that memory.
    fn sw_init(&mut self, context: &mut C) -> Result<()> {
        let pool_offset = context.reserve_vram(DISPLAY_POOL_BYTES, POOL_ALIGN)?;
        let setup = self.setup(context, pool_offset)?;
        let handle = context.display_create(&setup)?;

        self.pool_offset = Some(pool_offset);
        self.manager = Some(BridgeObject::adopt(OwnerKind::DisplayManager, handle, context.display_release()));

        Ok(())
    }

    fn sw_fini(&mut self, context: &mut C) -> Result<()> {
        self.frozen = None;
        self.saved = None;

        if self.manager.take().is_some() {
            context.display_teardown(self.prepare.cookie);
        }

        self.firmware = None;
        self.pool_offset = None;

        Ok(())
    }

    /// dm_hw_init: amdgpu_dm_init's DC create, DMUB start and hardware init.
    /// Refresh GB_ADDR_CONFIG now that PSP and GFX hw_init (RLC autoload) have run.
    fn hw_init(&mut self, context: &mut C) -> Result<()> {
        let gb_addr_config = match context.read(gc::GB_ADDR_CONFIG)? {
            0 => gc::GB_ADDR_CONFIG_DEFAULT,
            value => value,
        };
        self.op(context, DisplayOp::HwInit, gb_addr_config as u64)?;
        self.phase = DisplayPhase::Running;

        Ok(())
    }

    /// dm_hw_fini; a held copy or saved state is freed with the hardware state.
    fn hw_fini(&mut self, context: &mut C) -> Result<()> {
        self.frozen = None;
        self.saved = None;

        let result = match self.phase {
            DisplayPhase::Lost => Ok(0),
            _ => self.op(context, DisplayOp::HwFini, 0),
        };

        self.phase = DisplayPhase::Off;
        result.map(|_| ())
    }

    /// dm_suspend: before a reset the state is frozen into a copy the block owns
    /// (DP05); for S3 the atomic state is saved instead (DP06).
    fn suspend(&mut self, context: &mut C) -> Result<()> {
        if self.phase == DisplayPhase::Lost {
            return Ok(());
        }

        if self.reset_mode {
            self.frozen = None;

            // The bridge freezes commits before allocating its state copy.
            // Even a failed copy needs Replay(0) to wake those waiters.
            self.phase = DisplayPhase::Frozen;
            let handle = self.op(context, DisplayOp::Freeze, 0)?;

            self.frozen = Display::adopt(context, OwnerKind::DisplayState, handle);
            self.stats.freezes += 1;
        } else {
            self.saved = None;

            let handle = self.op(context, DisplayOp::Suspend, 0)?;

            self.saved = Display::adopt(context, OwnerKind::DisplayAtomicState, handle);
            self.stats.suspends += 1;
            self.phase = DisplayPhase::Suspended;
        }

        Ok(())
    }

    /// dm_resume: replays the frozen copy after a reset, or restores the saved atomic
    /// state after S3. The copy or state is freed whether the step worked or not.
    fn resume(&mut self, context: &mut C) -> Result<()> {
        if self.phase == DisplayPhase::Lost {
            return Ok(());
        }

        // The reset flag only covers halt. The phase survives through re-init.
        let result = if self.phase == DisplayPhase::Frozen {
            let frozen = self.frozen.take();
            let handle = frozen.as_ref().map(BridgeObject::handle).unwrap_or(0);
            let result = self.op(context, DisplayOp::Replay, handle);

            drop(frozen);
            self.stats.replays += 1;

            if result.is_err() {
                self.stats.replay_failures += 1;
            }

            result
        } else {
            let saved = self.saved.take();
            let handle = saved.as_ref().map(BridgeObject::handle).unwrap_or(0);
            let result = self.op(context, DisplayOp::Resume, handle);

            drop(saved);
            self.stats.resumes += 1;
            result
        };

        self.phase = DisplayPhase::Running;
        result.map(|_| ())
    }
}
