/* SPDX-License-Identifier: MIT OR GPL-2.0-only */
/*
 * Module: tests.build.fixtures.bridge_abi
 * Purpose: minimal bridge header naming the fixture entry point for check_stack.py.
 * Created: 2026-12-09
 * Architecture: used only by tests/build/run_checks.sh with stack_hog.rs.
 */

SLATE_RUST_EXPORT int slate_xtx_rust_init(void);
