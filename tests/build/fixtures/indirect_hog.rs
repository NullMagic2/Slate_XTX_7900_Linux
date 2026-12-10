//! Module: tests::build::fixtures::indirect_hog
//! Purpose: entry point that reaches a 12 KiB frame only through a function pointer.
//! Created: 2026-12-09
//! Architecture: compiled by tests/build/run_checks.sh; check_stack.py must charge the
//! indirect call with the address-taken function and reject the entry point.

#![no_std]

/// Size of the on-stack array; above the 10 KiB budget in kernel/check_stack.py.
const HOG_BYTES: usize = 12 * 1024;

#[inline(never)]
fn fill_through_pointer(seed: u8) -> u8 {
    let mut buffer = [0u8; HOG_BYTES];

    for (index, byte) in buffer.iter_mut().enumerate() {
        *byte = seed.wrapping_add(index as u8);
    }

    core::hint::black_box(&mut buffer);
    buffer[HOG_BYTES - 1]
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_init() -> i32 {
    let handler: fn(u8) -> u8 = core::hint::black_box(fill_through_pointer);

    handler(core::hint::black_box(7)) as i32
}
