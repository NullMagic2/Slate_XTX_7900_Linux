//! Module: slate_xtx::recovery
//! Purpose: GPU hang detection, queue-local recovery and reserve-backed coredumps.
//! Created: 2026-12-09
//! Architecture: owns all M07 recovery policy in safe no_std Rust. kernel/recovery.rs
//! supplies the watchdog timer, recovery work item and bridge calls through RecoveryOps;
//! memory reserves pages through budget::RecoveryGrant and CoredumpGrant.

pub mod budget;
pub mod coredump;
pub mod inject;
pub mod ladder;
// Historical mailbox model for hosted tests only. No adapter reset in the driver.
#[cfg(not(target_os = "none"))]
pub mod mode1;
pub mod timeout;
pub mod userq;
pub mod vram_magic;
