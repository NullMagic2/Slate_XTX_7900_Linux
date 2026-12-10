//! Module: slate_xtx::recovery
//! Purpose: GPU hang detection, per-queue and full adapter reset state machine, Mode1
//! reset with PSP fallback, VRAM-lost magic, reserve-only coredump and userq hang checks.
//! Created: 2026-12-09
//! Architecture: owns all M07 recovery policy in safe no_std Rust. kernel/recovery.rs
//! supplies the watchdog timer, recovery work item and bridge calls through RecoveryOps;
//! memory reserves pages through budget::RecoveryGrant and CoredumpGrant.

pub mod budget;
pub mod coredump;
pub mod inject;
pub mod ladder;
pub mod mode1;
pub mod timeout;
pub mod userq;
pub mod vram_magic;
