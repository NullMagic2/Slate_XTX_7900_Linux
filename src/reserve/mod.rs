//! Module: slate_xtx::reserve
//! Purpose: the reserve that keeps the desktop responsive: the RAM emergency pool, the
//! kernel VRAM floor, the protected-VRAM ledger and the anti-thrash rules (M06).
//! Created: 2026-12-09
//! Architecture: pool is used by kernel/reserve.rs under the page pool lock; ledger
//! (with KernelFloor and DmemCharge) and pressure (Throttle and background restore) live
//! in MemoryManager under the memory lock; protect wires them into placement/eviction,
//! and telemetry formats the sysfs files.

pub mod ledger;
pub mod pool;
pub mod pressure;
pub mod protect;
pub mod telemetry;
