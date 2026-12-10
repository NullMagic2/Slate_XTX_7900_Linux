//! Module: slate_xtx::display::arena
//! Purpose: the validation arena of one atomic check (DP08): every DC object the check
//! creates is held here and released when the check ends, whether it passed or not.
//! Created: 2026-12-09
//! Ported from: none upstream; it replaces amdgpu_dm_atomic_check's per-path cleanup,
//! whose missed releases leaked phantom streams and transfer functions (drm/amd #3094).
//! Architecture: kernel/dm calls arena_begin, hold for each dc_state, stream, plane
//! state and transfer function it creates, and arena_end. The arena owns one reference
//! per object as a BridgeObject, so dropping it releases them through the bridge; DRM
//! states that keep an object took their own reference first.

use crate::error::{Error, Result};
use crate::owners::{BridgeObject, OwnerKind, ReleaseFn};

/// Objects one check may create: a state, then per CRTC a stream, a plane state for
/// each of up to four planes and their transfer functions, with headroom.
pub const ARENA_CAPACITY: usize = 96;

/// Checks that may run at once; DRM serialises checks that share a CRTC.
pub const ARENA_SLOTS: usize = 8;

/// What kind of DC object an arena entry holds; the bridge picks the release call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DcObjectKind {
    State = 1,
    Stream = 2,
    PlaneState = 3,
    TransferFunc = 4,
    Sink = 5,
}

impl DcObjectKind {
    /// Decodes the kind the bridge passes; None for an unknown value.
    pub fn from_raw(raw: u32) -> Option<DcObjectKind> {
        match raw {
            1 => Some(DcObjectKind::State),
            2 => Some(DcObjectKind::Stream),
            3 => Some(DcObjectKind::PlaneState),
            4 => Some(DcObjectKind::TransferFunc),
            5 => Some(DcObjectKind::Sink),
            _ => None,
        }
    }
}

/// Bridge handles carry the DC kind in the top byte, so one release function can
/// tell a stream from a plane state; DC pointers are kernel addresses below it.
pub const KIND_SHIFT: u32 = 56;

/// Top byte of every x86_64 kernel address, which the tag temporarily replaces.
const KERNEL_TOP_BYTE: u64 = 0xff;

/// The handle a BridgeObject keeps for one DC object reference; only kernel
/// addresses are accepted, since their top byte is known and can be restored.
pub fn tagged_handle(kind: DcObjectKind, pointer: u64) -> Result<u64> {
    if pointer >> KIND_SHIFT != KERNEL_TOP_BYTE {
        return Err(Error::InvalidArgument);
    }

    Ok((pointer & ((1u64 << KIND_SHIFT) - 1)) | ((kind as u64) << KIND_SHIFT))
}

/// Splits a tagged handle into its kind and the DC pointer with the kernel's top bits.
pub fn untag_handle(handle: u64) -> Option<(DcObjectKind, u64)> {
    let kind = DcObjectKind::from_raw((handle >> KIND_SHIFT) as u32)?;
    let pointer = (handle & ((1u64 << KIND_SHIFT) - 1)) | (KERNEL_TOP_BYTE << KIND_SHIFT);

    Some((kind, pointer))
}

/// Totals the debugfs display file reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    pub checks: u64,
    pub objects: u64,
    pub peak: usize,
    pub overflows: u64,
}

/// The references one check holds.
pub struct ValidationArena {
    entries: [Option<BridgeObject>; ARENA_CAPACITY],
    count: usize,
}

impl ValidationArena {
    pub const EMPTY: ValidationArena = ValidationArena { entries: [const { None }; ARENA_CAPACITY], count: 0 };

    /// Objects currently held.
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Takes over one reference to a DC object. When the arena is full the reference
    /// is released at once and the caller fails the check, so nothing leaks either way.
    pub fn hold(&mut self, kind: DcObjectKind, pointer: u64, release: ReleaseFn, stats: &mut ArenaStats) -> Result<()> {
        let handle = tagged_handle(kind, pointer)?;
        let object = BridgeObject::adopt(OwnerKind::DcObject, handle, release);

        if self.count == ARENA_CAPACITY {
            stats.overflows += 1;
            drop(object);

            return Err(Error::OutOfMemory);
        }

        self.entries[self.count] = Some(object);
        self.count += 1;
        stats.objects += 1;
        stats.peak = stats.peak.max(self.count);

        Ok(())
    }

    /// Ends the check: every reference is released, newest first, as a stack unwinds.
    pub fn release_all(&mut self) {
        while self.count > 0 {
            self.count -= 1;
            self.entries[self.count] = None;
        }
    }
}

impl Drop for ValidationArena {
    fn drop(&mut self) {
        self.release_all();
    }
}
