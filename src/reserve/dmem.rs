//! Module: slate_xtx::reserve::dmem
//! Purpose: the owner of one dmem cgroup charge for a buffer's VRAM backing.
//! Created: 2026-12-09
//! Ported from: ttm_resource.c ttm_resource_alloc (dmem_cgroup_try_charge) and
//! ttm_bo_evict_valuable (dmem_cgroup_state_evict_valuable), Linux 7.4-rc6.
//! Architecture: placement charges VRAM here when the kernel has the dmem controller
//! (6.14+); the charge travels with the buffer's VRAM chain and dropping it uncharges.
//! On older kernels the bridge reports no controller and the ledger alone protects.

use crate::error::Result;
use crate::memory::bridge::MemoryBridge;
use crate::owners::{BridgeObject, OwnerKind};

/// VRAM bytes charged to the cgroup of the task that placed the buffer.
#[derive(Debug)]
pub struct DmemCharge {
    object: BridgeObject,
}

impl DmemCharge {
    /// Charges bytes; None when the kernel has no dmem controller. A cgroup over its
    /// dmem.max fails with NoSpace, and the caller places the buffer elsewhere.
    pub fn charge<B: MemoryBridge>(bridge: &mut B, bytes: u64) -> Result<Option<DmemCharge>> {
        let handle = match bridge.dmem_charge(bytes)? {
            Some(handle) => handle,
            None => return Ok(None),
        };
        let release = bridge.release_fn();

        Ok(Some(DmemCharge { object: BridgeObject::adopt(OwnerKind::DmemCharge, handle, release) }))
    }

    /// True while the charged cgroup is under its effective dmem.min or dmem.low, so
    /// evicting this buffer for someone else is not allowed.
    pub fn protected<B: MemoryBridge>(&self, bridge: &mut B) -> bool {
        bridge.dmem_protected(self.object.handle())
    }
}
