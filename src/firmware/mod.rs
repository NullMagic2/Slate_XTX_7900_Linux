//! Module: slate_xtx::firmware
//! Purpose: firmware files, their headers, the ucode table and the version gates.
//! Created: 2026-12-09
//! Architecture: ip::psp13 asks catalog to load every Navi 31 file at early_init and
//! stages the ucode table through PSP at hw_init. header owns checked reads, ucode the
//! identifiers and PSP types, gates the one table of firmware minimums that GFX, MES,
//! recovery and user queues consult. Nothing here touches hardware.

pub mod catalog;
pub mod gates;
pub mod header;
pub mod ucode;
