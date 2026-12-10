//! Module: slate_xtx::observe
//! Purpose: the observability output tools and bug reports read: upstream-format debugfs
//! files (firmware info, fence info, ring dumps) and the per-engine reset masks.
//! Created: 2026-12-09
//! Architecture: kernel/observe.rs calls these formatters under the device lock and copies
//! their bytes to userspace after it; observe_bridge.c only creates the files. RAS text is
//! in crate::ras, recovery state in crate::recovery; this module owns no device state.

pub mod firmware_info;
pub mod reset_mask;
pub mod rings;
