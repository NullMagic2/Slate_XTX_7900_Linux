//! Module: slate_xtx::memory::suspend
//! Purpose: suspend pre-eviction sized before it starts, and page-table rebuild on resume.
//! Created: 2026-12-09
//! Ported from: amdgpu_device.c amdgpu_device_evict_resources and amdgpu_device_prepare
//! (prepare_suspend eviction), amdgpu_vm.c page-table restore after VRAM loss, 7.4-rc6.
//! Architecture: the power code (PM06) calls plan_suspend and evict_for_suspend from
//! prepare_suspend and rebuild_after_vram_loss after resume. Unlike upstream, the move is
//! sized against free RAM first and refused cleanly when it would push the machine into
//! swap (Areas for Improvement 2); pinned buffers such as scanout stay in VRAM, and for
//! hibernation their contents are also saved to RAM (backup_pinned, from freeze) and
//! written back after the hardware resumes (restore_pinned), as amdgpu_bo_evict_vram
//! plus the hibernation backup of pinned objects does upstream.

use crate::error::{Error, Result};
use crate::memory::bo::{BoId, BoState, Domain};
use crate::memory::bridge::{MemoryBridge, SystemPages};
use crate::memory::extents::Chain;
use crate::memory::fences::FenceOps;
use crate::memory::manager::{MemoryManager, MemoryStorage, MOVE_IDLE_WAIT_MS};
use crate::memory::mappings::NIL;
use crate::memory::pte::pde_entry;
use crate::memory::vm::{DIRECTORY_LEVELS, HUGE_ENTRY, NO_TABLE, TABLE_ENTRIES};
use crate::memory::vram::{VRAM_PAGE_BYTES, VRAM_PAGE_SHIFT};

/// CPU copy chunk for the hibernation backup when the copy engine is down.
const BACKUP_CHUNK_BYTES: usize = 256;

/// RAM kept free after the move, so suspend itself and the resume path never swap.
pub const SUSPEND_RAM_MARGIN: u64 = 256 << 20;

/// What suspend would move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SuspendPlan {
    pub buffers: u32,
    pub bytes: u64,
    /// Pinned VRAM that stays (and loses its contents on S3 and hibernation).
    pub pinned_bytes: u64,
}

impl<S: MemoryStorage> MemoryManager<S> {
    /// Sizes the move of every unpinned VRAM buffer to system RAM and refuses it, with
    /// OutOfMemory, when available_ram minus the margin cannot hold it.
    pub fn plan_suspend(&self, available_ram: u64) -> Result<SuspendPlan> {
        let mut plan = SuspendPlan::default();

        for record in self.bos.iter() {
            if record.state == BoState::Free || record.domain != Domain::Vram {
                continue;
            }

            if record.is_pinned() {
                plan.pinned_bytes += record.size;
            } else {
                plan.buffers += 1;
                plan.bytes += record.size;
            }
        }

        if plan.bytes.saturating_add(SUSPEND_RAM_MARGIN) > available_ram {
            return Err(Error::OutOfMemory);
        }

        Ok(plan)
    }

    /// plan_suspend for hibernation: pinned VRAM must fit in RAM too, since it is saved
    /// beside the evicted buffers.
    pub fn plan_hibernate(&self, available_ram: u64) -> Result<SuspendPlan> {
        let plan = self.plan_suspend(available_ram.saturating_sub(self.pinned_vram_bytes()))?;

        Ok(SuspendPlan { pinned_bytes: self.pinned_vram_bytes(), ..plan })
    }

    fn pinned_vram_bytes(&self) -> u64 {
        self.bos
            .iter()
            .filter(|record| record.state != BoState::Free && record.domain == Domain::Vram && record.is_pinned())
            .map(|record| record.size)
            .sum()
    }

    /// Saves every pinned VRAM buffer to system pages (hibernation freeze). Buffers
    /// already saved are skipped, so a retry after a failure continues where it stopped.
    pub fn backup_pinned<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F) -> Result<u32> {
        let mut saved = 0;

        for slot in 0..self.bos.len() {
            let record = &self.bos[slot];

            if record.state == BoState::Free
                || record.domain != Domain::Vram
                || !record.is_pinned()
                || record.backup.is_some()
            {
                continue;
            }

            let chain = record.vram;
            let pages = SystemPages::alloc(bridge, record.pages_count(), true)?;
            self.copy_vram_pages(bridge, fences, &chain, &pages, false)?;
            self.bos[slot].backup = Some(pages);
            saved += 1;
        }

        Ok(saved)
    }

    /// Writes the saved contents back into the same VRAM and frees the copies; called
    /// after the hardware and the page tables are back (PM06 restore).
    pub fn restore_pinned<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F) -> Result<u32> {
        let mut restored = 0;

        for slot in 0..self.bos.len() {
            let pages = match self.bos[slot].backup.take() {
                Some(pages) => pages,
                None => continue,
            };

            let chain = self.bos[slot].vram;
            let result = self.copy_vram_pages(bridge, fences, &chain, &pages, true);
            if result.is_err() {
                // Kept for a retry rather than lost.
                self.bos[slot].backup = Some(pages);
                return result.map(|_| restored);
            }

            restored += 1;
        }

        Ok(restored)
    }

    /// Thaw after the hibernation image was written: VRAM kept its contents, so the
    /// copies are dropped (the image holds them in case the machine restores from it).
    pub fn drop_pinned_backups(&mut self) -> u32 {
        let mut dropped = 0;

        for record in self.bos.iter_mut() {
            if record.backup.take().is_some() {
                dropped += 1;
            }
        }

        dropped
    }

    /// Copies a VRAM chain to or from system pages: by the copy engine through a GART
    /// window when it runs, else by the CPU through the BAR.
    fn copy_vram_pages<B: MemoryBridge, F: FenceOps>(
        &mut self,
        bridge: &mut B,
        fences: &mut F,
        chain: &Chain,
        pages: &SystemPages,
        to_vram: bool,
    ) -> Result<()> {
        if bridge.copy_engine_ready() {
            let mut window = self.gtt.bind(bridge, pages, true)?;
            let gart = self.gtt.gpu_address(&window);
            let base = self.vram_start;
            let mut last = None;
            let mut offset = 0;

            let issued = self.vram.for_each_run(chain, |first, run| {
                let vram_address = base + (first << VRAM_PAGE_SHIFT);
                let bytes = run << VRAM_PAGE_SHIFT;
                let (source, destination) =
                    if to_vram { (gart + offset, vram_address) } else { (vram_address, gart + offset) };

                last = Some(bridge.engine_copy(source, destination, bytes)?);
                offset += bytes;
                Ok(())
            });

            let waited = match last {
                Some(fence) => fences.wait(&fence, MOVE_IDLE_WAIT_MS),
                None => Ok(()),
            };
            let unbound = self.gtt.unbind(bridge, &mut window);

            return issued.and(waited).and(unbound);
        }

        let mut buffer = [0u8; BACKUP_CHUNK_BYTES];

        for page in 0..chain.pages() {
            let (vram_page, _) = self.vram.page_at(chain, page).ok_or(Error::InvalidArgument)?;
            let mut done = 0;

            while done < VRAM_PAGE_BYTES {
                let vram_offset = (vram_page << VRAM_PAGE_SHIFT) + done;
                let page_offset = page * VRAM_PAGE_BYTES + done;

                if to_vram {
                    bridge.pages_read(pages.handle(), page_offset, &mut buffer)?;
                    bridge.vram_write(vram_offset, &buffer)?;
                } else {
                    bridge.vram_read(vram_offset, &mut buffer)?;
                    bridge.pages_write(pages.handle(), page_offset, &buffer)?;
                }

                done += BACKUP_CHUNK_BYTES as u64;
            }
        }

        bridge.flush_hdp()
    }

    /// Moves every unpinned VRAM buffer to system pages (the CPU domain, outside the GTT
    /// budget), as TTM evicts VRAM to system for suspend. Stops at the first failure,
    /// leaving the rest in VRAM, so the caller can abort the suspend.
    pub fn evict_for_suspend<B: MemoryBridge, F: FenceOps>(&mut self, bridge: &mut B, fences: &mut F) -> Result<u32> {
        let mut moved = 0;

        for slot in 0..self.bos.len() {
            let record = &self.bos[slot];

            if record.state == BoState::Free || record.domain != Domain::Vram || record.is_pinned() {
                continue;
            }

            let id = BoId { slot: slot as u32, generation: record.generation };
            self.move_with::<false, B, F>(bridge, fences, id, Domain::Cpu)?;
            moved += 1;
        }

        Ok(moved)
    }

    /// Rewrites every directory and page table after VRAM lost its contents (S3, Mode1):
    /// tables keep their VRAM pages, so the RAM mirror and the mapping trees are enough.
    pub fn rebuild_page_tables<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<()> {
        // VRAM lost its contents: no free page is known to be zero any more.
        self.clean.forget();
        self.clear_fence = None;

        // The copy engine may not be back yet; tables are visible, so the CPU rebuilds.
        self.pt_force_cpu = true;
        let result = self.rebuild_all_tables(bridge);
        self.pt_force_cpu = false;

        result
    }

    /// GMC clears the GART on every hardware resume. As in amdgpu_gtt_mgr_recover,
    /// restore existing MC addresses before the next GPU access. This includes
    /// GEM user fences and queue buffers as well as the page-table staging area.
    pub fn rebuild_after_vram_loss<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<()> {
        if let Some(staging) = self.pt_staging.as_ref() {
            let (range, pages) = (staging.gart, &staging.pages);
            self.gtt.rewrite(bridge, &range, pages, true)?;
        }

        for bo in self.bos.iter().filter(|bo| bo.gart.pages != 0) {
            let pages = bo.pages.as_ref().ok_or(Error::InvalidArgument)?;
            self.gtt.rewrite(bridge, &bo.gart, pages, bo.cached())?;
        }

        self.rebuild_page_tables(bridge)
    }

    fn rebuild_all_tables<B: MemoryBridge>(&mut self, bridge: &mut B) -> Result<()> {
        for index in 0..self.files.len() {
            if !self.files[index].open {
                continue;
            }

            let root = self.files[index].vm.root;
            self.rebuild_directory_tree(bridge, root)?;

            let mut cursor = self.mappings.first(self.files[index].vm.mappings);

            while cursor != NIL {
                let mapping = *self.mappings.get(cursor);
                self.rewrite_mapping(bridge, mapping.file, cursor)?;
                cursor = self.mappings.successor(cursor);
            }

            self.files[index].vm.tlb_sequence += 1;
        }

        bridge.flush_hdp()
    }

    /// Zeroes each directory and page table of one VM and rewrites the directory entries,
    /// walking the fixed-depth tree without recursion.
    fn rebuild_directory_tree<B: MemoryBridge>(&mut self, bridge: &mut B, root: u32) -> Result<()> {
        if root == NO_TABLE {
            return Ok(());
        }

        let mut stack = [NO_TABLE; DIRECTORY_LEVELS as usize];
        let mut next = [0usize; DIRECTORY_LEVELS as usize];
        let mut depth = 0usize;
        stack[0] = root;
        self.zero_table(bridge, self.directories.get(root).vram_page as u64)?;

        loop {
            if next[depth] == TABLE_ENTRIES {
                if depth == 0 {
                    return Ok(());
                }

                depth -= 1;
                continue;
            }

            let directory = stack[depth];
            let entry = next[depth];
            next[depth] += 1;
            let child = self.directories.get(directory).children[entry];

            if child == NO_TABLE {
                continue;
            }

            let last = depth + 1 == DIRECTORY_LEVELS as usize;

            // A 2 MiB entry is written again by the mapping rewrite that follows.
            if last && child == HUGE_ENTRY {
                let record = self.directories.get_mut(directory);
                record.children[entry] = NO_TABLE;
                record.used -= 1;
                continue;
            }
            let child_page = if last { child as u64 } else { self.directories.get(child).vram_page as u64 };
            let directory_page = self.directories.get(directory).vram_page as u64;

            self.zero_table(bridge, child_page)?;
            let offset = (directory_page << VRAM_PAGE_SHIFT) + entry as u64 * crate::memory::vm::ENTRY_BYTES;
            crate::memory::bridge::write_entries(bridge, offset, &[pde_entry(self.vram_page_physical(child_page))])?;

            if !last {
                depth += 1;
                stack[depth] = child;
                next[depth] = 0;
            }
        }
    }

    fn zero_table<B: MemoryBridge>(&self, bridge: &mut B, page: u64) -> Result<()> {
        bridge.vram_fill64(page << VRAM_PAGE_SHIFT, 0, TABLE_ENTRIES as u64)
    }
}
