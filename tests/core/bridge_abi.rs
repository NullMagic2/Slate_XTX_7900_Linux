//! Module: tests::core::bridge_abi
//! Purpose: check that values defined in both languages agree across the C ABI.
//! Created: 2026-12-09
//! Architecture: reads kernel/bridge.h, kernel/freestanding.rs, kernel/drm_bridge.c and the
//! vendored UAPI header as text and compares them with the core crate's constants, so
//! a value mirrored in C cannot drift. Selected with test.sh core:unit bridge_abi.

use std::fs;
use std::path::Path;

use slate_xtx::device::bars::{DOORBELL_BAR_INDEX, REGISTER_BAR_INDEX, VRAM_BAR_INDEX};
use slate_xtx::device::identity::{PCI_DEVICE_ID_NAVI31, PCI_VENDOR_ID_ATI};
use slate_xtx::uapi::{
    AMDGPU_IOCTLS, DRIVER_DESC, DRIVER_NAME, KMS_DRIVER_MAJOR, KMS_DRIVER_MINOR, KMS_DRIVER_PATCHLEVEL,
};

fn read(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);

    fs::read_to_string(&path).unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()))
}

/// Returns the token after "#define NAME" in a C header.
fn define(text: &str, name: &str) -> String {
    let prefix = format!("#define {name} ");

    text.lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .map(|value| value.trim().to_string())
        .unwrap_or_else(|| panic!("{name} is not defined"))
}

fn number(token: &str) -> u64 {
    match token.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).unwrap(),
        None => token.parse().unwrap(),
    }
}

fn marked_names(header: &str, marker: &str) -> Vec<String> {
    header
        .lines()
        .filter(|line| line.starts_with(marker))
        .map(|line| {
            let before_paren = &line[..line.find('(').unwrap()];
            before_paren.rsplit(' ').next().unwrap().to_string()
        })
        .collect()
}

#[test]
fn pci_identity_matches_bridge_table() {
    let header = read("kernel/bridge.h");

    assert_eq!(number(&define(&header, "SLATE_XTX_PCI_VENDOR_ATI")), PCI_VENDOR_ID_ATI as u64);
    assert_eq!(number(&define(&header, "SLATE_XTX_PCI_DEVICE_NAVI31")), PCI_DEVICE_ID_NAVI31 as u64);
}

#[test]
fn drm_identity_matches_uapi_module() {
    let header = read("kernel/bridge.h");

    assert_eq!(define(&header, "SLATE_XTX_DRM_NAME"), format!("\"{DRIVER_NAME}\""));
    assert_eq!(define(&header, "SLATE_XTX_DRM_DESC"), format!("\"{DRIVER_DESC}\""));
    assert_eq!(number(&define(&header, "SLATE_XTX_KMS_MAJOR")), KMS_DRIVER_MAJOR as u64);
    assert_eq!(number(&define(&header, "SLATE_XTX_KMS_MINOR")), KMS_DRIVER_MINOR as u64);
    assert_eq!(number(&define(&header, "SLATE_XTX_KMS_PATCHLEVEL")), KMS_DRIVER_PATCHLEVEL as u64);
}

#[test]
fn log_levels_match_freestanding_layer() {
    let header = read("kernel/bridge.h");
    let rust = read("kernel/freestanding.rs");

    for level in ["ERROR", "WARNING", "INFO"] {
        let value = define(&header, &format!("SLATE_XTX_LOG_{level}"));
        assert!(rust.contains(&format!("const LOG_{level}: u32 = {value};")), "LOG_{level} differs");
    }
}

#[test]
fn every_marked_function_is_wired_in_rust() {
    let header = read("kernel/bridge.h");
    let rust = read("kernel/freestanding.rs");

    for name in marked_names(&header, "SLATE_BRIDGE_CALLBACK") {
        assert!(rust.contains(&format!("fn {name}(")), "{name} is not declared in freestanding.rs");
    }

    for name in marked_names(&header, "SLATE_RUST_EXPORT") {
        // Entry points taking raw pointers are unsafe extern fns (clippy not_unsafe_ptr_arg_deref).
        let exported = rust.contains(&format!("pub extern \"C\" fn {name}("))
            || rust.contains(&format!("pub unsafe extern \"C\" fn {name}("));
        assert!(exported, "{name} is not exported by Rust");
    }
}

#[test]
fn ioctl_numbers_match_vendored_uapi_and_bridge_table() {
    let uapi = read("kernel/uapi/drm/amdgpu_drm.h");
    let bridge = read("kernel/drm_bridge.c");
    let defined: Vec<(String, u64)> = uapi
        .lines()
        .filter_map(|line| line.strip_prefix("#define DRM_AMDGPU_"))
        .filter_map(|rest| {
            let mut fields = rest.split_whitespace();
            let name = fields.next()?.to_string();
            let value = fields.next()?;
            value.starts_with("0x").then(|| (name, number(value)))
        })
        .collect();

    assert_eq!(defined.len(), AMDGPU_IOCTLS.len(), "vendored header and AMDGPU_IOCTLS disagree on count");

    for ioctl in AMDGPU_IOCTLS {
        let (name, _) = defined
            .iter()
            .find(|(_, value)| *value == ioctl as u64)
            .unwrap_or_else(|| panic!("{ioctl:?} missing from the vendored header"));

        assert!(bridge.contains(&format!("DRM_IOCTL_DEF_DRV(AMDGPU_{name},")), "{name} missing from the bridge table");
    }
}

#[test]
fn bar_indices_match_bridge() {
    let header = read("kernel/bridge.h");

    assert_eq!(number(&define(&header, "SLATE_XTX_VRAM_BAR")), VRAM_BAR_INDEX as u64);
    assert_eq!(number(&define(&header, "SLATE_XTX_DOORBELL_BAR")), DOORBELL_BAR_INDEX as u64);
    assert_eq!(number(&define(&header, "SLATE_XTX_REGISTER_BAR")), REGISTER_BAR_INDEX as u64);
}
