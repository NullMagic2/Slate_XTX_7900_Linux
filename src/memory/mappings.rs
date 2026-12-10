//! Module: slate_xtx::memory::mappings
//! Purpose: GPU VA mappings: an ordered tree per VM and a list per buffer.
//! Created: 2026-12-09
//! Ported from: amdgpu_vm.c struct amdgpu_bo_va_mapping and its interval tree (va),
//! Linux 7.4-rc6.
//! Architecture: vm.rs keeps each file's mappings in a treap keyed by start page and
//! links every mapping of a buffer, so moves and handle closes find them. Records live
//! in one fixed arena; tree walks are iterative (parent links), because the kernel
//! stack check rejects recursion.

use core::ops::DerefMut;

use crate::error::{Error, Result};
use crate::memory::bo::BoId;
use crate::uapi::file::FileId;

/// Index 0 is never used, so zero is "no mapping".
pub const NIL: u32 = 0;

/// One mapping of [start, last] GPU pages to a buffer at a byte offset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mapping {
    pub in_use: bool,
    pub start: u64,
    pub last: u64,
    pub offset: u64,
    /// AMDGPU_VM_PAGE_* flags of the GEM_VA request.
    pub flags: u32,
    /// The buffer, or None for a PRT mapping with no backing.
    pub bo: Option<BoId>,
    pub file: FileId,
    left: u32,
    right: u32,
    parent: u32,
    bo_next: u32,
    bo_prev: u32,
}

impl Mapping {
    /// A mapping not yet in any tree or list.
    pub fn new(start: u64, last: u64, offset: u64, flags: u32, bo: Option<BoId>, file: FileId) -> Mapping {
        Mapping { in_use: false, start, last, offset, flags, bo, file, ..Mapping::default() }
    }

    /// The part [start, last] of this mapping with its matching buffer offset.
    pub fn piece(&self, start: u64, last: u64) -> Mapping {
        let offset = self.offset + ((start - self.start) << crate::memory::vm::GPU_PAGE_SHIFT);

        Mapping::new(start, last, offset, self.flags, self.bo, self.file)
    }

    pub fn pages(&self) -> u64 {
        self.last - self.start + 1
    }
}

/// Treap priority of a record, a fixed hash of its index.
fn priority(index: u32) -> u32 {
    let mixed = index.wrapping_mul(0x9E37_79B1);

    mixed ^ (mixed >> 15)
}

/// The mapping arena shared by every VM of a device.
pub struct MappingArena<S: DerefMut<Target = [Mapping]>> {
    entries: S,
    /// Free records are chained through bo_next.
    free_head: u32,
    used: u32,
}

impl<S: DerefMut<Target = [Mapping]>> MappingArena<S> {
    pub fn new(mut entries: S) -> Result<MappingArena<S>> {
        let count = entries.len().min(u32::MAX as usize);

        if count < 2 {
            return Err(Error::InvalidArgument);
        }

        for index in 1..count {
            let next = if index + 1 < count { index as u32 + 1 } else { NIL };
            entries[index] = Mapping { bo_next: next, ..Mapping::default() };
        }

        Ok(MappingArena { entries, free_head: 1, used: 0 })
    }

    pub fn used(&self) -> u32 {
        self.used
    }

    /// Records still free.
    pub fn free_count(&self) -> u32 {
        (self.entries.len() as u32 - 1) - self.used
    }

    pub fn get(&self, index: u32) -> &Mapping {
        &self.entries[index as usize]
    }

    pub fn get_mut(&mut self, index: u32) -> &mut Mapping {
        &mut self.entries[index as usize]
    }

    /// Takes a record for a new mapping; it is in no tree or list yet.
    pub fn alloc(&mut self, mapping: Mapping) -> Result<u32> {
        let index = self.free_head;

        if index == NIL {
            return Err(Error::OutOfMemory);
        }

        self.free_head = self.entries[index as usize].bo_next;
        self.entries[index as usize] =
            Mapping { in_use: true, left: NIL, right: NIL, parent: NIL, bo_next: NIL, bo_prev: NIL, ..mapping };
        self.used += 1;

        Ok(index)
    }

    /// Returns a record that was removed from its tree and list.
    pub fn free(&mut self, index: u32) {
        self.entries[index as usize] = Mapping { bo_next: self.free_head, ..Mapping::default() };
        self.free_head = index;
        self.used -= 1;
    }

    // ---- per-buffer lists

    /// Links a mapping at the head of a buffer's list.
    pub fn link_bo(&mut self, head: &mut u32, index: u32) {
        self.entries[index as usize].bo_next = *head;
        self.entries[index as usize].bo_prev = NIL;

        if *head != NIL {
            self.entries[*head as usize].bo_prev = index;
        }

        *head = index;
    }

    pub fn unlink_bo(&mut self, head: &mut u32, index: u32) {
        let (prev, next) = (self.entries[index as usize].bo_prev, self.entries[index as usize].bo_next);

        if prev == NIL {
            *head = next;
        } else {
            self.entries[prev as usize].bo_next = next;
        }

        if next != NIL {
            self.entries[next as usize].bo_prev = prev;
        }

        self.entries[index as usize].bo_next = NIL;
        self.entries[index as usize].bo_prev = NIL;
    }

    /// The next mapping in a buffer's list.
    pub fn next_of_bo(&self, index: u32) -> u32 {
        self.entries[index as usize].bo_next
    }

    // ---- per-VM treap

    fn set_child(&mut self, root: &mut u32, parent: u32, old: u32, new: u32) {
        if parent == NIL {
            *root = new;
        } else if self.entries[parent as usize].left == old {
            self.entries[parent as usize].left = new;
        } else {
            self.entries[parent as usize].right = new;
        }

        if new != NIL {
            self.entries[new as usize].parent = parent;
        }
    }

    /// Rotates child above its parent, keeping in-order sequence.
    fn rotate_up(&mut self, root: &mut u32, child: u32) {
        let parent = self.entries[child as usize].parent;
        let grandparent = self.entries[parent as usize].parent;

        if self.entries[parent as usize].left == child {
            let moved = self.entries[child as usize].right;
            self.entries[parent as usize].left = moved;
            if moved != NIL {
                self.entries[moved as usize].parent = parent;
            }
            self.entries[child as usize].right = parent;
        } else {
            let moved = self.entries[child as usize].left;
            self.entries[parent as usize].right = moved;
            if moved != NIL {
                self.entries[moved as usize].parent = parent;
            }
            self.entries[child as usize].left = parent;
        }

        self.entries[parent as usize].parent = child;
        self.set_child(root, grandparent, parent, child);
    }

    /// Inserts a mapping into a VM tree; overlap was checked by the caller.
    pub fn insert(&mut self, root: &mut u32, index: u32) {
        let key = self.entries[index as usize].start;
        let mut parent = NIL;
        let mut cursor = *root;

        while cursor != NIL {
            parent = cursor;
            cursor = if key < self.entries[cursor as usize].start {
                self.entries[cursor as usize].left
            } else {
                self.entries[cursor as usize].right
            };
        }

        self.entries[index as usize].parent = parent;
        self.entries[index as usize].left = NIL;
        self.entries[index as usize].right = NIL;

        if parent == NIL {
            *root = index;
        } else if key < self.entries[parent as usize].start {
            self.entries[parent as usize].left = index;
        } else {
            self.entries[parent as usize].right = index;
        }

        while self.entries[index as usize].parent != NIL {
            let up = self.entries[index as usize].parent;

            if priority(up) >= priority(index) {
                break;
            }

            self.rotate_up(root, index);
        }
    }

    /// Removes a mapping from its VM tree by rotating it down to a leaf.
    pub fn remove(&mut self, root: &mut u32, index: u32) {
        loop {
            let (left, right) = (self.entries[index as usize].left, self.entries[index as usize].right);

            let child = match (left, right) {
                (NIL, NIL) => break,
                (NIL, only) | (only, NIL) => only,
                (left, right) => {
                    if priority(left) > priority(right) {
                        left
                    } else {
                        right
                    }
                }
            };

            self.rotate_up(root, child);
        }

        let parent = self.entries[index as usize].parent;
        self.set_child(root, parent, index, NIL);
        self.entries[index as usize].parent = NIL;
    }

    fn leftmost(&self, mut index: u32) -> u32 {
        while index != NIL && self.entries[index as usize].left != NIL {
            index = self.entries[index as usize].left;
        }

        index
    }

    /// The in-order successor of a mapping in its tree.
    pub fn successor(&self, index: u32) -> u32 {
        let right = self.entries[index as usize].right;

        if right != NIL {
            return self.leftmost(right);
        }

        let mut child = index;
        let mut parent = self.entries[index as usize].parent;

        while parent != NIL && self.entries[parent as usize].right == child {
            child = parent;
            parent = self.entries[parent as usize].parent;
        }

        parent
    }

    /// The first mapping in a tree.
    pub fn first(&self, root: u32) -> u32 {
        self.leftmost(root)
    }

    /// The first mapping whose last page is at or after page, in start order
    /// (amdgpu_vm_it_iter_first): the candidate for an overlap with [page, ...].
    pub fn first_ending_at_or_after(&self, root: u32, page: u64) -> u32 {
        // Mappings do not overlap, so the one with the greatest start <= page is the
        // only earlier one that can reach page; otherwise take the first start > page.
        let mut cursor = root;
        let mut floor = NIL;
        let mut ceiling = NIL;

        while cursor != NIL {
            let entry = &self.entries[cursor as usize];

            if entry.start <= page {
                floor = cursor;
                cursor = entry.right;
            } else {
                ceiling = cursor;
                cursor = entry.left;
            }
        }

        if floor != NIL && self.entries[floor as usize].last >= page {
            return floor;
        }

        if floor != NIL {
            return self.successor(floor);
        }

        ceiling
    }

    /// The mapping containing page, if any.
    pub fn find(&self, root: u32, page: u64) -> Option<u32> {
        let index = self.first_ending_at_or_after(root, page);

        if index != NIL && self.entries[index as usize].start <= page {
            Some(index)
        } else {
            None
        }
    }

    /// True when any mapping overlaps [start, last].
    pub fn overlaps(&self, root: u32, start: u64, last: u64) -> bool {
        let index = self.first_ending_at_or_after(root, start);

        index != NIL && self.entries[index as usize].start <= last
    }
}
