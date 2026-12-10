//! Module: tests::build::fixtures::stray_extern
//! Purpose: object that calls a kernel function not declared in bridge.h.
//! Created: 2026-12-09
//! Architecture: compiled by tests/build/run_checks.sh; check_symbols.sh must reject
//! it and name printk, while the clean fixture below the same flag passes.

#![no_std]

extern "C" {
    fn slate_xtx_bridge_log(level: u32, message: *const u8, length: u64);
    #[cfg(stray)]
    fn printk(format: *const u8, ...) -> i32;
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_init() -> i32 {
    let message = b"fixture";

    // SAFETY: never executed; the fixture exists only to be inspected with nm.
    unsafe {
        slate_xtx_bridge_log(0, message.as_ptr(), message.len() as u64);
        #[cfg(stray)]
        printk(message.as_ptr());
    }

    0
}
