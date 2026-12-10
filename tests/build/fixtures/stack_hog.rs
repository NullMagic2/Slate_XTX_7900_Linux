//! Module: tests::build::fixtures::stack_hog
//! Purpose: object whose entry point needs more stack than the 10 KiB budget.
//! Created: 2026-12-09
//! Architecture: compiled by tests/build/run_checks.sh; check_stack.py must reject it
//! and name the function holding the 12 KiB array.

#![no_std]

/// Size of the on-stack array; above the 10 KiB budget in kernel/check_stack.py.
const HOG_BYTES: usize = 12 * 1024;

#[inline(never)]
fn fill_large_frame(seed: u8) -> u8 {
    let mut buffer = [0u8; HOG_BYTES];

    for (index, byte) in buffer.iter_mut().enumerate() {
        *byte = seed.wrapping_add(index as u8);
    }

    core::hint::black_box(&mut buffer);
    buffer[HOG_BYTES - 1]
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_init() -> i32 {
    fill_large_frame(core::hint::black_box(7)) as i32
}
