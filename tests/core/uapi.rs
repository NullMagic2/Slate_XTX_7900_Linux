//! Module: tests::core::uapi
//! Purpose: unit suite for the amdgpu UAPI identity and the ioctl dispatcher.
//! Created: 2026-12-09
//! Architecture: links the hosted slate_xtx crate; selected with test.sh core:unit uapi.
//! Checks that unimplemented ioctls fail with upstream's EINVAL, never a new code.

use slate_xtx::error::EINVAL;
use slate_xtx::uapi::{dispatch, AmdgpuIoctl, AMDGPU_IOCTLS, DRIVER_NAME};

/// First number after the last ioctl in the reference header.
const FIRST_UNKNOWN_IOCTL: u32 = 0x20;

#[test]
fn driver_registers_as_amdgpu() {
    assert_eq!(DRIVER_NAME, "amdgpu");
}

#[test]
fn every_registered_ioctl_round_trips_its_number() {
    for ioctl in AMDGPU_IOCTLS {
        assert_eq!(AmdgpuIoctl::from_number(ioctl as u32), Some(ioctl));
    }
}

#[test]
fn unimplemented_and_unknown_ioctls_return_einval() {
    let mut argument = [0u8; 64];

    for ioctl in AMDGPU_IOCTLS {
        assert_eq!(dispatch(ioctl as u32, &mut argument).unwrap_err().to_errno(), -EINVAL);
    }

    assert_eq!(dispatch(FIRST_UNKNOWN_IOCTL, &mut argument).unwrap_err().to_errno(), -EINVAL);
}
