//! Module: slate_xtx::submit::sync
//! Purpose: sync objects and dma_fence interop: syncobj lookups and signals, foreign
//! fences as job dependencies with wakeup callbacks, and fence exports to handles.
//! Created: 2026-12-09
//! Ported from: amdgpu_cs.c (syncobj_lookup_and_add, post dependencies, fence_to_handle)
//! and drm_syncobj.c usage, Linux 7.4-rc6.
//! Architecture: the bridge does each kernel call; every fence it returns carries one
//! reference owned here as a FenceReference, so no fence outlives its Rust owner.

use super::sched::Dependency;
use crate::error::{Error, Result};
use crate::owners::{BridgeObject, OwnerKind, ReleaseFn};

/// AMDGPU_FENCE_TO_HANDLE_GET_*.
pub const FENCE_TO_HANDLE_GET_SYNCOBJ: u32 = 0;
pub const FENCE_TO_HANDLE_GET_SYNCOBJ_FD: u32 = 1;
pub const FENCE_TO_HANDLE_GET_SYNC_FILE_FD: u32 = 2;

/// Kernel services for sync objects and fences; every returned fence is referenced.
pub trait SyncBridge {
    /// drm_syncobj_find_fence at point with DRM_SYNCOBJ_WAIT_FLAGS_*.
    fn syncobj_fence(&mut self, drm_file: u64, handle: u32, point: u64, flags: u32) -> Result<u64>;
    /// drm_syncobj_find: Ok when the handle names a syncobj of the file.
    fn syncobj_exists(&mut self, drm_file: u64, handle: u32) -> Result<()>;
    /// drm_syncobj_replace_fence.
    fn syncobj_replace(&mut self, drm_file: u64, handle: u32, fence: u64) -> Result<()>;
    /// drm_syncobj_add_point with a new dma_fence_chain.
    fn syncobj_add_point(&mut self, drm_file: u64, handle: u32, point: u64, fence: u64) -> Result<()>;
    /// dma_fence_get.
    fn fence_get(&mut self, fence: u64) -> u64;
    /// dma_fence_get_stub: an already signalled fence.
    fn fence_stub(&mut self) -> u64;
    /// Adds a callback that wakes the device of token when fence signals; zero when
    /// it already signalled.
    fn fence_watch(&mut self, fence: u64, token: u64) -> Result<u64>;
    /// dma_fence_wait_timeout, interruptible; true once signalled, false on timeout.
    fn fence_wait(&mut self, fence: u64, timeout_ns: u64) -> Result<bool>;
    fn fence_signaled(&mut self, fence: u64) -> bool;
    /// True when `fence` is the kernel's pre-signaled global stub fence (no GPU producer).
    fn fence_is_stub(&mut self, _fence: u64) -> bool {
        false
    }
    /// Recognises a single fence or single-context dma_fence_chain owned by this device's
    /// scheduler, returning `(fence_context, seqno)` so same-device syncobjs can pipeline.
    fn fence_own(&mut self, _fence: u64) -> Option<(u64, u64)> {
        None
    }
    /// The fence's error once signalled (a negative errno), or zero.
    fn fence_error(&mut self, fence: u64) -> i32;
    /// The monotonic clock in nanoseconds (ktime_get_ns), for absolute timeouts.
    fn now_ns(&mut self) -> u64;
    /// drm_syncobj_create plus a handle in the file, or a file descriptor.
    fn syncobj_create(&mut self, drm_file: u64, fence: u64) -> Result<u32>;
    fn syncobj_create_fd(&mut self, fence: u64) -> Result<u32>;
    /// sync_file_create and an installed descriptor.
    fn sync_file_fd(&mut self, fence: u64) -> Result<u32>;
    fn release_fn(&self) -> ReleaseFn;
}

/// One fence reference this crate owns.
#[derive(Debug)]
pub struct FenceHold {
    object: BridgeObject,
}

impl FenceHold {
    /// Adopts a fence the bridge already referenced.
    pub fn adopt<S: SyncBridge>(sync: &S, fence: u64) -> Result<FenceHold> {
        Ok(FenceHold { object: BridgeObject::adopt_checked(OwnerKind::FenceReference, fence, sync.release_fn())? })
    }

    /// Takes a new reference to a fence another owner holds.
    pub fn get<S: SyncBridge>(sync: &mut S, fence: u64) -> Result<FenceHold> {
        let fence = sync.fence_get(fence);
        FenceHold::adopt(sync, fence)
    }

    pub fn handle(&self) -> u64 {
        self.object.handle()
    }

    pub fn into_object(self) -> BridgeObject {
        self.object
    }
}

/// A syncobj fence as a job dependency (amdgpu_syncobj_lookup_and_add); None when it
/// already signalled, so the job does not wait at all.
pub fn syncobj_dependency<S: SyncBridge>(
    sync: &mut S,
    drm_file: u64,
    handle: u32,
    point: u64,
    flags: u32,
    token: u64,
) -> Result<Option<Dependency>> {
    let handle = sync.syncobj_fence(drm_file, handle, point, flags)?;
    let fence = FenceHold::adopt(sync, handle)?;
    foreign_dependency(sync, fence, token)
}

/// Any foreign fence as a dependency with a wakeup callback.
pub fn foreign_dependency<S: SyncBridge>(sync: &mut S, fence: FenceHold, token: u64) -> Result<Option<Dependency>> {
    if sync.fence_signaled(fence.handle()) {
        return Ok(None);
    }

    let watch = match sync.fence_watch(fence.handle(), token)? {
        0 => return Ok(None),
        handle => Some(BridgeObject::adopt_checked(OwnerKind::FenceWatch, handle, sync.release_fn())?),
    };

    Ok(Some(Dependency::Foreign { fence: fence.into_object(), watch }))
}

/// A syncobj the job signals: binary (point 0) or a timeline point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostDep {
    pub handle: u32,
    pub point: u64,
}

/// amdgpu_cs_post_dependencies: puts the job's fence into each syncobj.
pub fn signal_post_deps<S: SyncBridge>(sync: &mut S, drm_file: u64, deps: &[PostDep], fence: u64) -> Result<()> {
    for dep in deps {
        if dep.point == 0 {
            sync.syncobj_replace(drm_file, dep.handle, fence)?;
        } else {
            sync.syncobj_add_point(drm_file, dep.handle, dep.point, fence)?;
        }
    }
    Ok(())
}

/// amdgpu_fence_to_handle_ioctl after the fence is found: a syncobj handle, a syncobj
/// file descriptor or a sync_file descriptor.
pub fn fence_to_handle<S: SyncBridge>(sync: &mut S, drm_file: u64, fence: u64, what: u32) -> Result<u32> {
    match what {
        FENCE_TO_HANDLE_GET_SYNCOBJ => sync.syncobj_create(drm_file, fence),
        FENCE_TO_HANDLE_GET_SYNCOBJ_FD => sync.syncobj_create_fd(fence),
        FENCE_TO_HANDLE_GET_SYNC_FILE_FD => sync.sync_file_fd(fence),
        _ => Err(Error::InvalidArgument),
    }
}
