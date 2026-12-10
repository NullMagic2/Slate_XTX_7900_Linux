//! Module: slate_xtx::device
//! Purpose: device identity, the Navi 31 ownership check and the probe state machine.
//! Created: 2026-12-09
//! Architecture: kernel/freestanding.rs calls these modules from the bridge probe and
//! remove callbacks. identity checks the PCI id, discovery_read copies the IP table
//! from VRAM, discovery parses it and ownership decides whether to claim. probe
//! records each completed step so remove and failed probes undo it in reverse.

pub mod bars;
pub mod discovery;
pub mod discovery_read;
pub mod identity;
pub mod info;
pub mod ip;
pub mod ownership;
pub mod probe;
pub mod video;
