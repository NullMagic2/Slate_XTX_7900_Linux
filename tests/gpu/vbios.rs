//! Module: tests::gpu::vbios
//! Purpose: check the VBIOS code against a real Navi 31 VBIOS image dumped from the card.
//! Created: 2026-12-09
//! Architecture: reads the file named by SLATE_XTX_VBIOS (never committed: it is AMD's
//! binary) and runs the parser, firmware info and asic_init through the interpreter
//! against a recording card, without touching hardware. Selected with test.sh gpu:vbios.

use std::collections::HashMap;
use std::fs;

use slate_xtx::error::Error;
use slate_xtx::vbios::atom::{AtomBios, AtomCard, AtomError, WS_POOL_DWORDS};
use slate_xtx::vbios::post::{asic_init, PostError};
use slate_xtx::vbios::{check_atom_bios, fb_scratch_bytes, firmware_info, COMMAND_ASIC_INIT};

const IMAGE_VARIABLE: &str = "SLATE_XTX_VBIOS";

/// Each clock read advances 1 s, so a poll loop on a register that never changes is
/// declared stuck after about 20 reads instead of 20 real seconds.
const CLOCK_STEP_MS: u64 = 1000;

/// Card double: registers read back what was written, zero otherwise.
#[derive(Default)]
struct RecordingCard {
    registers: HashMap<u32, u32>,
    writes: usize,
    clock_ms: u64,
}

impl AtomCard for RecordingCard {
    fn reg_read(&mut self, dword: u32) -> Result<u32, Error> {
        Ok(*self.registers.get(&dword).unwrap_or(&0))
    }

    fn reg_write(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        self.registers.insert(dword, value);
        self.writes += 1;
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn sleep_ms(&mut self, _milliseconds: u32) {}

    fn now_ms(&mut self) -> u64 {
        self.clock_ms += CLOCK_STEP_MS;
        self.clock_ms
    }
}

#[test]
#[ignore = "needs a VBIOS dump; run with test.sh gpu:vbios FILE"]
fn real_vbios_parses_and_asic_init_decodes() {
    let path = std::env::var(IMAGE_VARIABLE).expect("set SLATE_XTX_VBIOS to the dumped image");
    let image = fs::read(&path).unwrap_or_else(|error| panic!("{path}: {error}"));

    check_atom_bios(&image).expect("ATOM option ROM");
    let bios = AtomBios::parse(&image).expect("ATOM tables");
    let info = firmware_info(&bios).expect("firmware info table");
    let table = bios.command_table(COMMAND_ASIC_INIT as usize).expect("asic_init table");

    println!("image: {} bytes", image.len());
    println!("firmware info: {info:?}");
    println!("asic_init revision: {:?}", bios.revision(table));
    println!("fb scratch: {} bytes", fb_scratch_bytes(&bios));

    assert_ne!(info.scratch_register_start, 0, "BIOS scratch registers must be located");

    let mut card = RecordingCard::default();
    let mut scratch = vec![0u32; fb_scratch_bytes(&bios) / 4];
    let mut workspace = vec![0u32; WS_POOL_DWORDS];
    let result = asic_init(&bios, &mut card, &mut scratch, &mut workspace, true);
    println!("asic_init without hardware: {result:?} after {} register writes", card.writes);

    // Without a GPU, polls on status registers never finish; that is the only failure
    // allowed. Any decode or bounds error means the interpreter mishandles this VBIOS.
    match result {
        Ok(()) | Err(PostError::Atom(AtomError::StuckInLoop)) => {}
        Err(error) => panic!("interpreter failed on the real VBIOS: {error:?}"),
    }
}
