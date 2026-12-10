//! Module: slate_xtx::reserve
//! Purpose: the reserve that keeps the desktop responsive: the RAM emergency pool, the
//! kernel VRAM floor, the protected-VRAM ledger and the anti-thrash rules (M06).
//! Created: 2026-12-09
//! Architecture: pool is used by kernel/reserve.rs under the page pool lock; ledger,
//! floor and throttle live in the memory manager under the memory lock, and protect and
//! restore are the manager's impl blocks that placement and eviction call. dmem wraps
//! the kernel's dmem cgroup charge; telemetry formats the sysfs files.

pub mod dmem;
pub mod floor;
pub mod ledger;
pub mod pool;
pub mod protect;
pub mod restore;
pub mod telemetry;
pub mod throttle;
