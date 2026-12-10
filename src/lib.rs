//! Module: slate_xtx
//! Purpose: root of the no_std core crate that owns every driver decision.
//! Created: 2026-12-09
//! Architecture: kernel/freestanding.rs links this crate into slate_xtx_7900.ko and
//! translates C bridge calls into calls on these modules; tests/core links the
//! same crate on the host. The crate never calls the kernel directly: it reaches
//! the bridge only through function values the kernel layer hands it.

#![no_std]
#![deny(unsafe_code)]

// The project targets 64-bit Linux only; this is the single place the
// assumption is checked, so no other module carries 32-bit conversions.
const _: () = assert!(usize::BITS == 64);

pub mod device;
pub mod display;
pub mod error;
pub mod firmware;
pub mod ip;
pub mod kfd;
pub mod memory;
pub mod observe;
pub mod owners;
pub mod power;
pub mod ras;
pub mod recovery;
pub mod regs;
pub mod reserve;
pub mod submit;
pub mod uapi;
pub mod userq;
pub mod vbios;
