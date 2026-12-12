"""Link the actual Rust vblank exports to the simulated DRM calls in both bridge tests."""
from pathlib import Path
import subprocess


def compile_vblank(tmp):
    root = Path(__file__).resolve().parents[2]
    abi = (root / "kernel/freestanding.rs").read_text()
    callbacks = "\n".join(line for line in abi.splitlines() if line.startswith("    fn slate_xtx_bridge_replay_"))
    exports = abi[abi.index('#[no_mangle]\npub extern "C" fn slate_xtx_rust_vblank_count'):
                  abi.index('#[no_mangle]\npub extern "C" fn slate_xtx_rust_display_vrr(')]
    harness = f'''
#![no_std]
#![allow(dead_code)]
#[path = "{root}/src/error.rs"] mod error;
use error::Error;
mod slate_xtx {{pub mod display {{#[path = "{root}/src/display/timing.rs"] pub mod timing;}}}}
extern "C" {{ {callbacks} }}
{exports}
'''
    obj = Path(tmp) / "timing.o"
    subprocess.run(["rustc", "--edition=2021", "--crate-type=lib", "--emit=obj", "-Cpanic=abort", "-O",
                    "-", "-o", obj], input=harness, text=True, check=True)
    return obj
