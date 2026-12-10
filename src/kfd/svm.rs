//! Module: slate_xtx::kfd::svm
//! Purpose: the SVM range table of a KFD process (KF11) without hardware: the SVM
//! ioctl's argument layout, attribute checks, set_attr's split, fill and apply over
//! the page ranges of the process, and get_attr's intersection over a span.
//! Created: 2026-12-10
//! Ported from: kfd_svm.c (svm_range_check_attr, svm_range_add, svm_range_apply_attrs,
//! svm_range_get_attr, svm_range_set_default_attributes), kfd_chardev.c (kfd_ioctl_svm),
//! Linux 7.4-rc6.
//! Architecture: one process has one GPU, so the per-GPU bitmaps of upstream are single
//! flags. The table is a sorted array of non-overlapping page ranges in a buffer the
//! kernel allocates; set_attr checks its room before changing anything, so a failed
//! call leaves the table as it was (upstream's transaction lists). Mapping, HMM and the
//! MMU notifiers belong to the kernel side.

use crate::error::{Error, Result};
use crate::memory::bo::BoId;
use crate::memory::pte::{VM_MTYPE_UC, VM_PAGE_EXECUTABLE, VM_PAGE_READABLE, VM_PAGE_WRITEABLE};
use crate::uapi::kfd::{read_u32, read_u64, write_u32};

/// kfd_ioctl_svm_args: start_addr, size, op, nattr, then the attribute pairs.
pub const ARGS_BYTES: usize = 24;
pub const ATTR_BYTES: usize = 8;

pub const OP_SET_ATTR: u32 = 0;
pub const OP_GET_ATTR: u32 = 1;

/// enum kfd_ioctl_svm_attr_type.
pub const ATTR_PREFERRED_LOC: u32 = 0;
pub const ATTR_PREFETCH_LOC: u32 = 1;
pub const ATTR_ACCESS: u32 = 2;
pub const ATTR_ACCESS_IN_PLACE: u32 = 3;
pub const ATTR_NO_ACCESS: u32 = 4;
pub const ATTR_SET_FLAGS: u32 = 5;
pub const ATTR_CLR_FLAGS: u32 = 6;
pub const ATTR_GRANULARITY: u32 = 7;

pub const LOCATION_SYSMEM: u32 = 0;
pub const LOCATION_UNDEFINED: u32 = 0xffff_ffff;

pub const FLAG_HOST_ACCESS: u32 = 0x1;
pub const FLAG_COHERENT: u32 = 0x2;
pub const FLAG_GPU_RO: u32 = 0x8;
pub const FLAG_GPU_EXEC: u32 = 0x10;
pub const FLAG_GPU_ALWAYS_MAPPED: u32 = 0x40;
pub const FLAG_EXT_COHERENT: u32 = 0x80;

/// amdgpu_svm_default_granularity (9: 2 MiB), capped at 0x1b; set_attr caps at 0x3f.
pub const DEFAULT_GRANULARITY: u8 = 9;
const MAX_GRANULARITY: u32 = 0x3f;

/// The CPU page the ioctl counts in.
pub const PAGE_SHIFT: u32 = 12;

/// One svm_range: pages start..=last of the process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvmRange {
    pub used: bool,
    pub start: u64,
    pub last: u64,
    pub preferred_loc: u32,
    pub prefetch_loc: u32,
    pub flags: u32,
    pub granularity: u8,
    /// bitmap_access and bitmap_aip for the process's GPU.
    pub access: bool,
    pub access_in_place: bool,
    /// Mapped on the GPU, and to be unmapped after NO_ACCESS (bitmap_mapped,
    /// bitmap_needs_unmap).
    pub mapped: bool,
    pub needs_unmap: bool,
    /// The attributes changed since the range was last mapped.
    pub needs_map: bool,
    /// What maps the range on the GPU, and the MMU notifier that watches its pages.
    pub backing: Option<SvmBacking>,
}

/// The GPU side of a mapped range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvmBacking {
    /// The buffer mapped at the range: its HMM-faulted system pages as a buffer of the
    /// process's render-node file, or the VRAM buffer it migrated to.
    pub bo: BoId,
    /// The GEM handle of a system-pages buffer; 0 for VRAM, which the range table owns.
    pub gem_handle: u32,
    pub notifier: u64,
    /// The notifier sequence the pages were faulted at: a newer one means they changed.
    pub seq: u64,
    /// VRAM residency: the device's SVM buffer slot and the range's first page in it.
    pub vram: Option<SvmVram>,
}

/// Where a range lies in VRAM (svm_range's svm_bo and offset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvmVram {
    pub slot: u32,
    pub first_page: u64,
}

impl SvmRange {
    pub const EMPTY: SvmRange = SvmRange {
        used: false,
        start: 0,
        last: 0,
        preferred_loc: LOCATION_UNDEFINED,
        prefetch_loc: LOCATION_UNDEFINED,
        flags: FLAG_HOST_ACCESS | FLAG_COHERENT,
        granularity: DEFAULT_GRANULARITY,
        access: false,
        access_in_place: false,
        mapped: false,
        needs_unmap: false,
        needs_map: false,
        backing: None,
    };

    /// svm_range_new with svm_range_set_default_attributes.
    pub const fn new(start: u64, last: u64) -> SvmRange {
        SvmRange { used: true, start, last, ..SvmRange::EMPTY }
    }

    /// Whether the GPU should see the range (access or access in place granted).
    pub fn gpu_visible(&self) -> bool {
        self.access || self.access_in_place
    }

    pub fn pages(&self) -> u64 {
        self.last - self.start + 1
    }

    /// The GPU page flags of the range: readable, writable unless GPU_RO, executable
    /// with GPU_EXEC (svm_range_get_pte_flags for system memory).
    pub fn map_flags(&self) -> u32 {
        let mut flags = VM_PAGE_READABLE;
        // GC 11 uses uncached GPU mappings for coherent SVM ranges.
        if self.flags & (FLAG_COHERENT | FLAG_EXT_COHERENT) != 0 {
            flags |= VM_MTYPE_UC;
        }
        if self.flags & FLAG_GPU_RO == 0 {
            flags |= VM_PAGE_WRITEABLE;
        }
        if self.flags & FLAG_GPU_EXEC != 0 {
            flags |= VM_PAGE_EXECUTABLE;
        }
        flags
    }
}

impl Default for SvmRange {
    fn default() -> SvmRange {
        SvmRange::EMPTY
    }
}

/// One attribute pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attr {
    pub kind: u32,
    pub value: u32,
}

/// The ioctl's fixed part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvmArgs {
    /// In pages.
    pub start: u64,
    pub pages: u64,
    pub op: u32,
    pub nattr: u32,
}

/// kfd_ioctl_svm's checks: page aligned, non-zero, the attributes inside the argument
/// the user passed (the size in the command number covers them).
pub fn parse_args(arg: &[u8]) -> Result<SvmArgs> {
    let start = read_u64(arg, 0)?;
    let size = read_u64(arg, 8)?;
    let op = read_u32(arg, 16)?;
    let nattr = read_u32(arg, 20)?;
    let page_mask = (1u64 << PAGE_SHIFT) - 1;

    if start & page_mask != 0 || size & page_mask != 0 || start == 0 || size == 0 {
        return Err(Error::InvalidArgument);
    }
    let needed = (nattr as usize).checked_mul(ATTR_BYTES).and_then(|bytes| bytes.checked_add(ARGS_BYTES));
    if needed.is_none_or(|needed| needed > arg.len()) {
        return Err(Error::InvalidArgument);
    }
    Ok(SvmArgs { start: start >> PAGE_SHIFT, pages: size >> PAGE_SHIFT, op, nattr })
}

pub fn read_attr(arg: &[u8], index: usize) -> Result<Attr> {
    let offset = ARGS_BYTES + index * ATTR_BYTES;
    Ok(Attr { kind: read_u32(arg, offset)?, value: read_u32(arg, offset + 4)? })
}

pub fn write_attr(arg: &mut [u8], index: usize, attr: Attr) -> Result<()> {
    let offset = ARGS_BYTES + index * ATTR_BYTES;
    write_u32(arg, offset, attr.kind)?;
    write_u32(arg, offset + 4, attr.value)
}

/// svm_range_check_attr: every GPU an attribute names must be the process's.
pub fn check_attrs(attrs: &[Attr], gpu_id: u32) -> Result<()> {
    for attr in attrs {
        let names_gpu = match attr.kind {
            ATTR_PREFERRED_LOC => attr.value != LOCATION_SYSMEM && attr.value != LOCATION_UNDEFINED,
            ATTR_PREFETCH_LOC => attr.value != LOCATION_SYSMEM,
            ATTR_ACCESS | ATTR_ACCESS_IN_PLACE | ATTR_NO_ACCESS => true,
            ATTR_SET_FLAGS | ATTR_CLR_FLAGS | ATTR_GRANULARITY => false,
            _ => return Err(Error::InvalidArgument),
        };
        if names_gpu && attr.value != gpu_id {
            return Err(Error::InvalidArgument);
        }
    }
    Ok(())
}

/// svm_range_apply_attrs for one range; returns whether its GPU mapping must be
/// updated (XNACK is off on GC 11.0.0, so access changes map at once).
pub fn apply_attrs(range: &mut SvmRange, attrs: &[Attr]) -> bool {
    let mut update = false;

    for attr in attrs {
        match attr.kind {
            ATTR_PREFERRED_LOC => range.preferred_loc = attr.value,
            ATTR_PREFETCH_LOC => range.prefetch_loc = attr.value,
            ATTR_ACCESS => {
                update = true;
                range.access = true;
                range.access_in_place = false;
            }
            ATTR_ACCESS_IN_PLACE => {
                update = true;
                range.access = false;
                range.access_in_place = true;
            }
            ATTR_NO_ACCESS => {
                update = true;
                range.access = false;
                range.access_in_place = false;
                if range.mapped {
                    range.needs_unmap = true;
                }
            }
            ATTR_SET_FLAGS => {
                update = true;
                range.flags |= attr.value;
            }
            ATTR_CLR_FLAGS => {
                update = true;
                range.flags &= !attr.value;
            }
            ATTR_GRANULARITY => range.granularity = attr.value.min(MAX_GRANULARITY) as u8,
            _ => {}
        }
    }

    if update {
        range.needs_map = true;
    }
    update
}

/// The process's ranges: a sorted, non-overlapping array in a kernel buffer.
pub struct SvmTable<'a> {
    pub ranges: &'a mut [SvmRange],
}

impl SvmTable<'_> {
    pub fn count(&self) -> usize {
        self.ranges.iter().take_while(|range| range.used).count()
    }

    /// Adjacent unaligned HIP transfers share an edge page. Leave a matching
    /// mapping intact while SDMA is still using the rest of the first buffer.
    pub fn changed_span(&self, mut start: u64, mut last: u64, attrs: &[Attr]) -> Option<(u64, u64)> {
        // Repeating a prefetch can request another migration.
        if attrs.iter().any(|attr| attr.kind == ATTR_PREFETCH_LOC) {
            return Some((start, last));
        }
        let unchanged = |range: &SvmRange| {
            let mut next = *range;
            apply_attrs(&mut next, attrs);
            next.needs_map = range.needs_map;
            range.mapped && next == *range
        };
        let ranges = &self.ranges[..self.count()];
        for range in ranges {
            if range.last < start {
                continue;
            }
            if range.start > start || !unchanged(range) {
                break;
            }
            if range.last >= last {
                return None;
            }
            start = range.last + 1;
        }
        for range in ranges.iter().rev() {
            if range.start > last {
                continue;
            }
            if range.last < last || !unchanged(range) {
                break;
            }
            if range.start <= start {
                return None;
            }
            last = range.start - 1;
        }
        Some((start, last))
    }

    fn insert_at(&mut self, index: usize, range: SvmRange) -> Result<()> {
        let count = self.count();
        if count == self.ranges.len() {
            return Err(Error::OutOfMemory);
        }
        self.ranges.copy_within(index..count, index + 1);
        self.ranges[index] = range;
        Ok(())
    }

    /// Removes the range at index, keeping the order.
    pub fn remove_at(&mut self, index: usize) {
        let count = self.count();
        if index < count {
            self.ranges.copy_within(index + 1..count, index);
            self.ranges[count - 1] = SvmRange::EMPTY;
        }
    }

    /// How many new entries set_attr over start..=last needs: one per split edge and
    /// one per gap.
    fn entries_needed(&self, start: u64, last: u64) -> usize {
        let mut needed = 0;
        let mut cursor = start;

        for range in self.ranges.iter().take_while(|range| range.used) {
            if range.last < start || range.start > last {
                continue;
            }
            if range.start < start {
                needed += 1;
            }
            if range.last > last {
                needed += 1;
            }
            if range.start > cursor {
                needed += 1;
            }
            cursor = range.last.saturating_add(1);
        }
        if cursor <= last {
            needed += 1;
        }
        needed
    }

    /// Splits the range holding page so that one range ends at page - 1 (svm_range_split
    /// head and tail): both halves keep the attributes and the mapping state.
    fn split_before(&mut self, page: u64) -> Result<()> {
        let count = self.count();
        let Some(index) = self.ranges[..count].iter().position(|range| range.start < page && range.last >= page) else {
            return Ok(());
        };

        let mut tail = self.ranges[index];
        tail.start = page;
        self.ranges[index].last = page - 1;
        self.insert_at(index + 1, tail)
    }

    /// Splits an unmapped range at page, both halves keeping its attributes and wanting
    /// a mapping (a range whose pages are split between VRAM and system memory).
    /// ENOMEM when the table is full; nothing changes then.
    pub fn split_at(&mut self, page: u64) -> Result<()> {
        let held =
            self.ranges.iter().take_while(|range| range.used).find(|range| range.start < page && range.last >= page);
        if held.is_some_and(|range| range.backing.is_some()) {
            return Err(Error::Busy);
        }
        // split_before shortens the head before it inserts the tail.
        if self.count() == self.ranges.len() {
            return Err(Error::OutOfMemory);
        }
        self.split_before(page)
    }

    /// svm_range_add and svm_range_apply_attrs: the span is split out of the ranges it
    /// touches, gaps get new ranges with default attributes, and every range of the
    /// span takes the attributes. ENOMEM before any change when the table is full.
    /// Returns how many ranges of the span need their mapping updated.
    pub fn set_attr(&mut self, start: u64, pages: u64, attrs: &[Attr]) -> Result<u32> {
        let last = start.checked_add(pages).and_then(|end| end.checked_sub(1)).ok_or(Error::InvalidArgument)?;
        if self.count() + self.entries_needed(start, last) > self.ranges.len() {
            return Err(Error::OutOfMemory);
        }

        self.split_before(start)?;
        if let Some(end) = last.checked_add(1) {
            self.split_before(end)?;
        }

        // Fill the gaps of the span.
        let mut cursor = start;
        loop {
            let count = self.count();
            let index = self.ranges[..count].iter().position(|range| range.last >= cursor).unwrap_or(count);
            let next = (index < count && self.ranges[index].start <= last).then(|| self.ranges[index]);
            let resume = match next {
                Some(range) if range.start <= cursor => range.last.checked_add(1),
                Some(range) => {
                    self.insert_at(index, SvmRange::new(cursor, range.start - 1))?;
                    Some(range.start)
                }
                None => {
                    self.insert_at(index, SvmRange::new(cursor, last))?;
                    None
                }
            };
            match resume {
                Some(page) if page <= last => cursor = page,
                _ => break,
            }
        }

        let mut updates = 0;
        let count = self.count();
        for range in self.ranges[..count].iter_mut().filter(|range| range.start >= start && range.last <= last) {
            if apply_attrs(range, attrs) {
                updates += 1;
            }
        }
        Ok(updates)
    }

    /// svm_range_get_attr over start..=last: locations agree or are undefined, access is
    /// the intersection, flags come back as (and, !or), granularity is the smallest.
    /// A span without ranges reports the defaults with no access (XNACK off).
    pub fn get_attr(&self, start: u64, pages: u64, gpu_id: u32, attrs: &mut [Attr]) -> Result<()> {
        let last = start.checked_add(pages).and_then(|end| end.checked_sub(1)).ok_or(Error::InvalidArgument)?;
        for attr in attrs.iter() {
            match attr.kind {
                ATTR_PREFERRED_LOC | ATTR_PREFETCH_LOC | ATTR_ACCESS | ATTR_SET_FLAGS | ATTR_CLR_FLAGS
                | ATTR_GRANULARITY => {}
                _ => return Err(Error::InvalidArgument),
            }
        }

        let mut location = LOCATION_UNDEFINED;
        let mut prefetch = LOCATION_UNDEFINED;
        let (mut want_location, mut want_prefetch) = (true, true);
        let mut granularity = u8::MAX;
        let (mut flags_and, mut flags_or) = (u32::MAX, 0u32);
        let (mut access, mut in_place) = (true, true);
        let mut found = false;

        for range in self.ranges.iter().take_while(|range| range.used) {
            if range.last < start || range.start > last {
                continue;
            }
            if !found {
                location = range.preferred_loc;
                prefetch = range.prefetch_loc;
            }
            found = true;
            if want_location && (range.preferred_loc == LOCATION_UNDEFINED || range.preferred_loc != location) {
                location = LOCATION_UNDEFINED;
                want_location = false;
            }
            if want_prefetch && (range.prefetch_loc == LOCATION_UNDEFINED || range.prefetch_loc != prefetch) {
                prefetch = LOCATION_UNDEFINED;
                want_prefetch = false;
            }
            access &= range.access;
            in_place &= range.access_in_place;
            flags_and &= range.flags;
            flags_or |= range.flags;
            granularity = granularity.min(range.granularity);
        }

        if !found {
            let defaults = SvmRange::EMPTY;
            location = defaults.preferred_loc;
            prefetch = defaults.prefetch_loc;
            granularity = defaults.granularity;
            flags_and = defaults.flags;
            flags_or = defaults.flags;
            access = false;
            in_place = false;
        }

        for attr in attrs.iter_mut() {
            match attr.kind {
                ATTR_PREFERRED_LOC => attr.value = location,
                ATTR_PREFETCH_LOC => attr.value = prefetch,
                ATTR_ACCESS => {
                    if attr.value != gpu_id {
                        return Err(Error::InvalidArgument);
                    }
                    attr.kind = if access {
                        ATTR_ACCESS
                    } else if in_place {
                        ATTR_ACCESS_IN_PLACE
                    } else {
                        ATTR_NO_ACCESS
                    };
                }
                ATTR_SET_FLAGS => attr.value = flags_and,
                ATTR_CLR_FLAGS => attr.value = !flags_or,
                ATTR_GRANULARITY => attr.value = granularity as u32,
                _ => {}
            }
        }
        Ok(())
    }

    /// svm_range_unmap_from_cpu: munmap of start..=last drops those pages from every
    /// range (splitting the ones that straddle it). Returns how many ranges were mapped
    /// on the GPU there, which the kernel unmaps first.
    pub fn unmap_from_cpu(&mut self, start: u64, last: u64) -> Result<u32> {
        if self.count() + 2 > self.ranges.len() {
            return Err(Error::OutOfMemory);
        }
        self.split_before(start)?;
        if let Some(end) = last.checked_add(1) {
            self.split_before(end)?;
        }

        let mut mapped = 0;
        let mut index = 0;
        while index < self.count() {
            let range = self.ranges[index];
            if range.start >= start && range.last <= last {
                mapped += (range.mapped || range.backing.is_some()) as u32;
                self.remove_at(index);
            } else {
                index += 1;
            }
        }
        Ok(mapped)
    }

    /// The mapped ranges a span touches (their backing is released before the span is
    /// split or changed, so no piece keeps a part of a buffer).
    pub fn mapped_in(&self, start: u64, last: u64) -> impl Iterator<Item = (usize, SvmBacking)> + '_ {
        self.ranges
            .iter()
            .take_while(|range| range.used)
            .enumerate()
            .filter(move |(_, range)| range.start <= last && range.last >= start)
            .filter_map(|(index, range)| range.backing.map(|backing| (index, backing)))
    }

    /// The range whose backing this notifier watches.
    pub fn by_notifier(&self, notifier: u64) -> Option<usize> {
        let count = self.count();
        self.ranges[..count].iter().position(|range| range.backing.is_some_and(|backing| backing.notifier == notifier))
    }

    /// The ranges that should be mapped on the GPU and are not up to date.
    pub fn pending_maps(&self) -> impl Iterator<Item = (usize, &SvmRange)> + '_ {
        self.ranges
            .iter()
            .take_while(|range| range.used)
            .enumerate()
            .filter(|(_, range)| range.needs_map || range.needs_unmap)
    }
}
