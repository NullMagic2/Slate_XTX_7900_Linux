//! Module: slate_xtx::userq::fence
//! Purpose: user-queue fence drivers on seq64 slots, the dma_fences the SIGNAL ioctl
//! creates, their processing on interrupts and their force completion.
//! Created: 2026-12-09
//! Ported from: amdgpu_userq_fence.c (fence_driver_alloc, _process, _destroy,
//! _force_completion, fence_alloc and fence_init) and amdgpu_seq64.c, Linux 7.4-rc6.
//! Architecture: the manager owns one table of drivers and a pool of pending fences.
//! A driver's value lives in the seq64 page (written by the user queue, read through
//! BAR 0); its references are the queue's own and those WAIT gives to waiting queues.
//! Memory keeps these fences as FenceRefs on a timeline above every job timeline.

use crate::error::{Error, Result};
use crate::owners::objects::{Fence, ObjectBridge};
use crate::submit::fence::FenceRef;
use crate::submit::{read_vram64, write_vram64, GpuMemory};

/// Fence drivers (seq64 slots) per device: one page of 64-bit values. A driver
/// outlives its queue while a waiting queue still polls its slot.
pub const MAX_FENCE_DRIVERS: usize = 512;
pub const SEQ64_BYTES: u64 = (MAX_FENCE_DRIVERS * SEQ64_SLOT_BYTES as usize) as u64;
pub const SEQ64_SLOT_BYTES: u64 = 8;

/// Unsignalled user-queue fences per device. A SIGNAL that finds the pool full after
/// processing returns EBUSY; userspace retries after its queues make progress.
pub const MAX_PENDING_FENCES: usize = 1024;

/// Other queues' drivers one queue may hold for its next fence (fence_drv_xa).
pub const MAX_WAIT_REFS: usize = 16;

/// FenceRef timelines from here on are user-queue fence drivers; job timelines are
/// entity indices and stay far below.
pub const USERQ_TIMELINE_BASE: u32 = 0x0001_0000;

/// No driver.
pub const NO_DRIVER: u16 = u16::MAX;

/// The seq64 page: where the CPU reads it, the MC address the queue firmware is told,
/// and the VA every VM with user queues maps it at (sign-extended for userspace).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seq64Area {
    pub vram_offset: u64,
    pub gpu_addr: u64,
    pub va_base: u64,
}

/// struct amdgpu_userq_fence_driver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FenceDriver {
    pub used: bool,
    pub refs: u32,
    /// The dma_fence context of this driver's fences.
    pub context: u64,
}

/// What amdgpu_userq_fence_driver_process found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Processed {
    /// Nothing signalled (-ENOENT).
    Nothing,
    /// Some signalled and none is left (0).
    Idle,
    /// Some signalled and more are pending (1).
    MorePending,
}

/// What SIGNAL publishes: a pending fence's dma_fence, or nothing left to wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Created {
    Pending(u64),
    Signaled,
}

/// One unsignalled fence and the drivers its queue waited on, kept until it signals.
#[derive(Debug)]
struct PendingFence {
    driver: u16,
    fence: Fence,
    wait_refs: [u16; MAX_WAIT_REFS],
}

/// The device's fence drivers and pending user-queue fences.
#[derive(Debug)]
pub struct FenceDrivers {
    area: Option<Seq64Area>,
    drivers: [FenceDriver; MAX_FENCE_DRIVERS],
    pending: [Option<PendingFence>; MAX_PENDING_FENCES],
}

const EMPTY_DRIVER: FenceDriver = FenceDriver { used: false, refs: 0, context: 0 };

impl FenceDrivers {
    pub const EMPTY: FenceDrivers = FenceDrivers {
        area: None,
        drivers: [EMPTY_DRIVER; MAX_FENCE_DRIVERS],
        pending: [const { None }; MAX_PENDING_FENCES],
    };

    /// amdgpu_seq64_init: the page every driver lives in, created on first use.
    pub fn set_area(&mut self, area: Seq64Area) {
        self.area = Some(area);
    }

    pub fn area(&self) -> Option<Seq64Area> {
        self.area
    }

    /// Takes the area back once no driver uses it (remove), so its buffer can go.
    pub fn take_area(&mut self) -> Option<Seq64Area> {
        if self.drivers.iter().any(|driver| driver.used) {
            return None;
        }

        self.area.take()
    }

    /// amdgpu_userq_fence_driver_alloc: a slot cleared to zero and a fence context.
    pub fn alloc<M: GpuMemory + ?Sized, B: ObjectBridge>(&mut self, mem: &mut M, bridge: &mut B) -> Result<u16> {
        let area = self.area.ok_or(Error::NoDevice)?;
        let index = self.drivers.iter().position(|driver| !driver.used).ok_or(Error::NoSpace)?;

        write_vram64(mem, area.vram_offset + index as u64 * SEQ64_SLOT_BYTES, 0)?;
        self.drivers[index] = FenceDriver { used: true, refs: 1, context: bridge.alloc_fence_context() };

        Ok(index as u16)
    }

    /// The address userspace polls for a driver (drm_amdgpu_userq_fence_info.va).
    pub fn va(&self, driver: u16) -> Option<u64> {
        let area = self.area?;
        self.get(driver)?;

        Some(area.va_base + driver as u64 * SEQ64_SLOT_BYTES)
    }

    /// The MC address the queue's MQD reports fences to (fence_drv->gpu_addr).
    pub fn gpu_addr(&self, driver: u16) -> Option<u64> {
        let area = self.area?;
        self.get(driver)?;

        Some(area.gpu_addr + driver as u64 * SEQ64_SLOT_BYTES)
    }

    pub fn get(&self, driver: u16) -> Option<&FenceDriver> {
        self.drivers.get(driver as usize).filter(|entry| entry.used)
    }

    /// The driver whose fences use this dma_fence context, for WAIT.
    pub fn by_context(&self, context: u64) -> Option<u16> {
        self.drivers.iter().position(|driver| driver.used && driver.context == context).map(|index| index as u16)
    }

    /// The value the queue last wrote to the slot.
    pub fn read<M: GpuMemory + ?Sized>(&self, mem: &mut M, driver: u16) -> Result<u64> {
        let area = self.area.ok_or(Error::NoDevice)?;
        self.get(driver).ok_or(Error::NoEntry)?;

        read_vram64(mem, area.vram_offset + driver as u64 * SEQ64_SLOT_BYTES)
    }

    /// amdgpu_userq_fence_driver_get.
    pub fn get_ref(&mut self, driver: u16) -> Result<()> {
        let entry = self.drivers.get_mut(driver as usize).filter(|entry| entry.used).ok_or(Error::NoEntry)?;
        entry.refs += 1;

        Ok(())
    }

    /// amdgpu_userq_fence_driver_put: the last reference cancels the driver's pending
    /// fences with ECANCELED (amdgpu_userq_fence_driver_destroy) and frees the slot.
    pub fn put<B: ObjectBridge>(&mut self, bridge: &mut B, driver: u16) {
        let entry = match self.drivers.get_mut(driver as usize).filter(|entry| entry.used) {
            Some(entry) => entry,
            None => return,
        };

        entry.refs = entry.refs.saturating_sub(1);
        if entry.refs > 0 {
            return;
        }

        *entry = EMPTY_DRIVER;
        for index in 0..MAX_PENDING_FENCES {
            if self.pending[index].as_ref().is_some_and(|pending| pending.driver == driver) {
                if let Some(pending) = self.pending[index].take() {
                    pending.fence.fail(bridge, Error::Canceled);
                    self.drop_wait_refs(bridge, &pending.wait_refs);
                }
            }
        }
    }

    /// The FenceRef memory keeps for a user-queue fence.
    pub const fn fence_ref(driver: u16, seqno: u64) -> FenceRef {
        FenceRef::new(USERQ_TIMELINE_BASE + driver as u32, seqno)
    }

    /// The driver of a FenceRef on a user-queue timeline.
    pub fn driver_of(fence: &FenceRef) -> Option<u16> {
        match fence.ring().checked_sub(USERQ_TIMELINE_BASE) {
            Some(driver) if (driver as usize) < MAX_FENCE_DRIVERS => Some(driver as u16),
            _ => None,
        }
    }

    /// True once the slot reached seqno (amdgpu_userq_fence_signaled); a freed driver
    /// counts as signalled, its fences having been cancelled.
    pub fn is_signaled<M: GpuMemory + ?Sized>(&self, mem: &mut M, driver: u16, seqno: u64) -> bool {
        match self.read(mem, driver) {
            Ok(value) => value >= seqno,
            // A transient writeback error provides no completion evidence.
            // A canceled or retired fence no longer has a pending handle.
            Err(_) => self.pending_handle(driver, seqno).is_none(),
        }
    }

    /// The dma_fence handle of a pending fence, for waits; None once it signalled.
    pub fn pending_handle(&self, driver: u16, seqno: u64) -> Option<u64> {
        self.pending
            .iter()
            .flatten()
            .find(|pending| pending.driver == driver && pending.fence.seqno() == seqno)
            .map(|pending| pending.fence.handle())
    }

    /// True when the driver has fences that have not signalled.
    pub fn has_pending(&self, driver: u16) -> bool {
        self.pending.iter().flatten().any(|pending| pending.driver == driver)
    }

    /// amdgpu_userq_fence_alloc and fence_init: a fence for seqno (the queue's write
    /// pointer) that carries the drivers the queue waited on until it signals. A seqno
    /// already reached gives Signaled, and the caller publishes the signalled stub; a
    /// pending fence's handle stays valid while the device lock is held.
    pub fn create<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        driver: u16,
        seqno: u64,
        wait_refs: [u16; MAX_WAIT_REFS],
    ) -> Result<Created> {
        let context = self.get(driver).ok_or(Error::NoEntry)?.context;

        if self.is_signaled(mem, driver, seqno) {
            self.drop_wait_refs(bridge, &wait_refs);
            return Ok(Created::Signaled);
        }

        let slot = self.pending.iter().position(|pending| pending.is_none()).ok_or(Error::Busy)?;
        let fence = Fence::create(bridge, context, seqno)?;
        let handle = fence.handle();
        self.drivers[driver as usize].refs += 1;
        self.pending[slot] = Some(PendingFence { driver, fence, wait_refs });

        Ok(Created::Pending(handle))
    }

    /// amdgpu_userq_fence_driver_process: signals, in order, every fence of the driver
    /// the slot value has reached, and drops what each held.
    pub fn process<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        driver: u16,
    ) -> Processed {
        let value = match self.read(mem, driver) {
            Ok(value) => value,
            Err(_) => return Processed::Nothing,
        };
        let mut signalled = false;

        while let Some(index) = self.oldest_reached(driver, value) {
            if let Some(pending) = self.pending[index].take() {
                pending.fence.signal(bridge);
                self.drop_wait_refs(bridge, &pending.wait_refs);
                self.put(bridge, driver);
                signalled = true;
            }
        }

        match (signalled, self.has_pending(driver)) {
            (false, _) => Processed::Nothing,
            (true, true) => Processed::MorePending,
            (true, false) => Processed::Idle,
        }
    }

    /// amdgpu_userq_fence_driver_force_completion: the last fence fails with ECANCELED,
    /// the slot is advanced to it, and everything up to it signals.
    pub fn force_completion<M: GpuMemory + ?Sized, B: ObjectBridge>(
        &mut self,
        mem: &mut M,
        bridge: &mut B,
        driver: u16,
        last_seqno: u64,
    ) -> Result<()> {
        let area = self.area.ok_or(Error::NoDevice)?;
        self.get(driver).ok_or(Error::NoEntry)?;

        if let Some(pending) = self
            .pending
            .iter()
            .flatten()
            .find(|pending| pending.driver == driver && pending.fence.seqno() == last_seqno)
        {
            pending.fence.fail(bridge, Error::Canceled);
        }

        let current = self.read(mem, driver)?;
        if current < last_seqno {
            write_vram64(mem, area.vram_offset + driver as u64 * SEQ64_SLOT_BYTES, last_seqno)?;
        }

        self.process(mem, bridge, driver);
        Ok(())
    }

    /// Pending fences across drivers, for debugfs and leak checks.
    pub fn pending_count(&self) -> usize {
        self.pending.iter().flatten().count()
    }

    /// Drivers in use.
    pub fn used_count(&self) -> usize {
        self.drivers.iter().filter(|driver| driver.used).count()
    }

    fn oldest_reached(&self, driver: u16, value: u64) -> Option<usize> {
        let mut best: Option<(usize, u64)> = None;

        for (index, pending) in self.pending.iter().enumerate() {
            if let Some(pending) = pending {
                let seqno = pending.fence.seqno();
                if pending.driver == driver && seqno <= value && best.is_none_or(|(_, held)| seqno < held) {
                    best = Some((index, seqno));
                }
            }
        }

        best.map(|(index, _)| index)
    }

    fn drop_wait_refs<B: ObjectBridge>(&mut self, bridge: &mut B, refs: &[u16; MAX_WAIT_REFS]) {
        for driver in refs.iter().copied().filter(|driver| *driver != NO_DRIVER) {
            self.put(bridge, driver);
        }
    }

    /// Signals and forgets every pending fence and frees every driver (remove). Entries
    /// are cleared one by one: the tables are too large to build on a kernel stack.
    pub fn clear<B: ObjectBridge>(&mut self, bridge: &mut B) {
        for pending in self.pending.iter_mut() {
            if let Some(pending) = pending.take() {
                pending.fence.fail(bridge, Error::NoDevice);
            }
        }

        self.forget();
    }

    /// Drops everything without a bridge; a dropped pending fence signals with
    /// FENCE_DROP_ERROR through its owner.
    pub fn forget(&mut self) {
        for pending in self.pending.iter_mut() {
            *pending = None;
        }

        for driver in self.drivers.iter_mut() {
            *driver = EMPTY_DRIVER;
        }

        self.area = None;
    }
}
