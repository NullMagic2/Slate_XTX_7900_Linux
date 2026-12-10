//! Module: slate_xtx::submit::bo_list
//! Purpose: buffer lists: the BO_LIST ioctl's per-file lists and the entry arrays CS
//! reads from BO_HANDLES chunks or a list handle.
//! Created: 2026-12-09
//! Ported from: amdgpu_bo_list.c (create_list_entry_array, list_create, bo_list_ioctl),
//! Linux 7.4-rc6.
//! Architecture: lists keep generation-checked buffer ids, not references; a buffer
//! freed after the list was made fails the submit with ENOENT. Guarded by the memory lock.

use core::ops::DerefMut;

use crate::error::{Error, Result};
use crate::memory::bo::BoId;

/// AMDGPU_BO_LIST_OP_*.
pub const OP_CREATE: u32 = 0;
pub const OP_DESTROY: u32 = 1;
pub const OP_UPDATE: u32 = 2;

/// struct drm_amdgpu_bo_list_entry is bo_handle and bo_priority.
pub const USER_ENTRY_BYTES: u32 = 8;
/// union drm_amdgpu_bo_list: in is operation, list_handle, bo_number, bo_info_size,
/// bo_info_ptr; out is list_handle.
pub const BO_LIST_ARG_BYTES: usize = 24;
/// AMDGPU_BO_LIST_MAX_PRIORITY.
pub const MAX_PRIORITY: u32 = 32;
/// Entries one list may hold.
pub const MAX_LIST_ENTRIES: u32 = 32768;
/// Lists per device across every file.
pub const MAX_LISTS: usize = 1024;

/// One buffer of a list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoListEntry {
    pub raw_id: u64,
    pub priority: u32,
}

impl BoListEntry {
    pub fn id(&self) -> Option<BoId> {
        BoId::from_raw(self.raw_id)
    }
}

/// Where one list sits in the entry pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListHeader {
    in_use: bool,
    file: u32,
    handle: u32,
    start: u32,
    len: u32,
}

const EMPTY_HEADER: ListHeader = ListHeader { in_use: false, file: 0, handle: 0, start: 0, len: 0 };

/// Every list of a device, with its entries in one pool; both tables are storage the
/// caller provides (kernel buffers), so nothing list-sized lives on the stack.
pub struct BoLists<H: DerefMut<Target = [ListHeader]>, S: DerefMut<Target = [BoListEntry]>> {
    headers: H,
    pool: S,
}

impl<H: DerefMut<Target = [ListHeader]>, S: DerefMut<Target = [BoListEntry]>> BoLists<H, S> {
    /// headers bounds the lists (MAX_LISTS is the kernel's size), pool the entries.
    pub fn new(mut headers: H, pool: S) -> BoLists<H, S> {
        headers.fill(EMPTY_HEADER);
        BoLists { headers, pool }
    }

    fn find(&self, file: u32, handle: u32) -> Option<usize> {
        self.headers.iter().position(|list| list.in_use && list.file == file && list.handle == handle)
    }

    /// The first gap of len entries in the pool, scanning lists in pool order.
    fn gap(&self, len: u32) -> Option<u32> {
        let mut start = 0u32;

        loop {
            let end = start.checked_add(len)?;
            if end as usize > self.pool.len() {
                return None;
            }
            let blocker = self
                .headers
                .iter()
                .filter(|list| list.in_use && list.len > 0 && list.start < end && start < list.start + list.len)
                .map(|list| list.start + list.len)
                .max();
            match blocker {
                Some(next) => start = next,
                None => return Some(start),
            }
        }
    }

    fn store(&mut self, entries: &[BoListEntry]) -> Result<(u32, u32)> {
        let len = entries.len() as u32;
        let start = if len == 0 { 0 } else { self.gap(len).ok_or(Error::OutOfMemory)? };

        for (index, entry) in entries.iter().enumerate() {
            self.pool[start as usize + index] =
                BoListEntry { raw_id: entry.raw_id, priority: entry.priority.min(MAX_PRIORITY) };
        }
        Ok((start, len))
    }

    /// OP_CREATE: handles per file start at 1 (xa_alloc with XA_FLAGS_ALLOC1).
    pub fn create(&mut self, file: u32, entries: &[BoListEntry]) -> Result<u32> {
        let slot = self.headers.iter().position(|list| !list.in_use).ok_or(Error::OutOfMemory)?;
        let handle = (1..=u32::MAX).find(|handle| self.find(file, *handle).is_none()).ok_or(Error::OutOfMemory)?;
        let (start, len) = self.store(entries)?;

        self.headers[slot] = ListHeader { in_use: true, file, handle, start, len };
        Ok(handle)
    }

    /// OP_UPDATE: replaces the entries of an existing list (ENOENT when absent).
    pub fn update(&mut self, file: u32, handle: u32, entries: &[BoListEntry]) -> Result<()> {
        let slot = self.find(file, handle).ok_or(Error::NoEntry)?;
        let old = self.headers[slot];

        // The old range is free while the new one is placed, so a list may shrink in place.
        self.headers[slot].in_use = false;
        match self.store(entries) {
            Ok((start, len)) => {
                self.headers[slot] = ListHeader { in_use: true, file, handle, start, len };
                Ok(())
            }
            Err(error) => {
                self.headers[slot] = old;
                Err(error)
            }
        }
    }

    /// OP_DESTROY; a missing handle is not an error, as upstream.
    pub fn destroy(&mut self, file: u32, handle: u32) {
        if let Some(slot) = self.find(file, handle) {
            self.headers[slot] = EMPTY_HEADER;
        }
    }

    /// Drops every list of a closing file.
    pub fn close_file(&mut self, file: u32) {
        for list in self.headers.iter_mut().filter(|list| list.in_use && list.file == file) {
            *list = EMPTY_HEADER;
        }
    }

    /// The entries of a list (amdgpu_bo_list_get).
    pub fn entries(&self, file: u32, handle: u32) -> Result<&[BoListEntry]> {
        let list = self.headers[self.find(file, handle).ok_or(Error::NoEntry)?];
        Ok(&self.pool[list.start as usize..(list.start + list.len) as usize])
    }

    pub fn lists_in_use(&self) -> usize {
        self.headers.iter().filter(|list| list.in_use).count()
    }
}

/// amdgpu_bo_create_list_entry_array's checks on bo_number and bo_info_size.
pub fn check_user_array(bo_number: u32, bo_info_size: u32) -> Result<()> {
    if bo_number > MAX_LIST_ENTRIES || bo_info_size != USER_ENTRY_BYTES {
        return Err(Error::InvalidArgument);
    }
    Ok(())
}
