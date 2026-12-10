//! Module: tests::core::ip
//! Purpose: unit suite for the IP block lifecycle: init order, phases, unwinding.
//! Created: 2026-12-09
//! Architecture: registers recording blocks in the Navi 31 order and drives
//! device::ip::IpLifecycle through init, late init, suspend, resume and fini;
//! selected with test.sh core:unit ip.

use slate_xtx::device::ip::{BlockFailure, BlockType, IpBlock, IpLifecycle, LifecycleHooks, Step, NAVI31_BLOCK_ORDER};
use slate_xtx::error::{Error, Result};

/// Context double: a log of every hook call as "type:hook".
#[derive(Default)]
struct Trace {
    events: Vec<String>,
    fail: Option<(BlockType, &'static str)>,
    absent: Option<BlockType>,
}

impl LifecycleHooks for Trace {
    fn after_gmc_hw_init(&mut self) -> Result<()> {
        self.events.push("device:gmc_memory".to_string());
        Ok(())
    }

    fn load_smu_firmware(&mut self) -> Result<()> {
        self.events.push("device:smu_firmware".to_string());
        Ok(())
    }
}

struct Recorder(BlockType);

impl Recorder {
    fn hook(&self, trace: &mut Trace, hook: &'static str) -> Result<()> {
        trace.events.push(format!("{:?}:{hook}", self.0));

        if trace.fail == Some((self.0, hook)) {
            return Err(Error::TimedOut);
        }

        Ok(())
    }
}

impl IpBlock<Trace> for Recorder {
    fn block_type(&self) -> BlockType {
        self.0
    }

    fn name(&self) -> &'static str {
        "recorder"
    }

    fn early_init(&mut self, trace: &mut Trace) -> Result<()> {
        if trace.absent == Some(self.0) {
            return Err(Error::NoDevice);
        }

        self.hook(trace, "early_init")
    }

    fn sw_init(&mut self, trace: &mut Trace) -> Result<()> {
        self.hook(trace, "sw_init")
    }

    fn hw_init(&mut self, trace: &mut Trace) -> Result<()> {
        self.hook(trace, "hw_init")
    }

    fn late_init(&mut self, trace: &mut Trace) -> Result<()> {
        self.hook(trace, "late_init")
    }

    fn hw_fini(&mut self, trace: &mut Trace) -> Result<()> {
        self.hook(trace, "hw_fini")
    }

    fn sw_fini(&mut self, trace: &mut Trace) -> Result<()> {
        self.hook(trace, "sw_fini")
    }

    fn suspend(&mut self, trace: &mut Trace) -> Result<()> {
        self.hook(trace, "suspend")
    }

    fn resume(&mut self, trace: &mut Trace) -> Result<()> {
        self.hook(trace, "resume")
    }
}

fn blocks() -> Vec<Recorder> {
    NAVI31_BLOCK_ORDER.iter().map(|block| Recorder(*block)).collect()
}

fn calls(trace: &Trace, hook: &str) -> Vec<String> {
    trace
        .events
        .iter()
        .filter(|event| event.ends_with(hook))
        .map(|event| event.split(':').next().unwrap().to_string())
        .collect()
}

fn names(types: &[&str]) -> Vec<String> {
    types.iter().map(|name| name.to_string()).collect()
}

#[test]
fn init_runs_common_and_gmc_early_then_phase_one_firmware_and_phase_two() {
    let mut storage = blocks();
    let mut lifecycle = IpLifecycle::new();
    for block in storage.iter_mut() {
        lifecycle.add(block).unwrap();
    }
    let mut trace = Trace::default();

    lifecycle.early_init(&mut trace).unwrap();
    lifecycle.init(&mut trace).unwrap();

    assert_eq!(
        calls(&trace, "hw_init"),
        names(&["Common", "Gmc", "Ih", "Psp", "Smc", "Dce", "Gfx", "Sdma", "Vcn", "Jpeg", "Mes"])
    );
    let gmc_memory = trace.events.iter().position(|event| event == "device:gmc_memory").unwrap();
    let ih_hw = trace.events.iter().position(|event| event == "Ih:hw_init").unwrap();
    let smu_firmware = trace.events.iter().position(|event| event == "device:smu_firmware").unwrap();
    let psp_hw = trace.events.iter().position(|event| event == "Psp:hw_init").unwrap();
    let smc_hw = trace.events.iter().position(|event| event == "Smc:hw_init").unwrap();
    assert!(gmc_memory < ih_hw, "GPU memory is ready before phase 1");
    assert!(psp_hw < smu_firmware && smu_firmware < smc_hw, "firmware loads between the phases");

    lifecycle.late_init(&mut trace).unwrap();
    assert_eq!(calls(&trace, "late_init").len(), NAVI31_BLOCK_ORDER.len());
}

#[test]
fn absent_block_is_skipped_everywhere() {
    let mut storage = blocks();
    let mut lifecycle = IpLifecycle::new();
    for block in storage.iter_mut() {
        lifecycle.add(block).unwrap();
    }
    let mut trace = Trace { absent: Some(BlockType::Jpeg), ..Trace::default() };

    lifecycle.early_init(&mut trace).unwrap();
    lifecycle.init(&mut trace).unwrap();

    assert!(!calls(&trace, "sw_init").contains(&"Jpeg".to_string()));
    assert!(!lifecycle.status(9).valid);
}

#[test]
fn failure_at_each_hw_init_unwinds_only_blocks_that_came_up() {
    for (position, failing) in NAVI31_BLOCK_ORDER.iter().enumerate() {
        let mut storage = blocks();
        let mut lifecycle = IpLifecycle::new();
        for block in storage.iter_mut() {
            lifecycle.add(block).unwrap();
        }
        let mut trace = Trace { fail: Some((*failing, "hw_init")), ..Trace::default() };
        lifecycle.early_init(&mut trace).unwrap();

        let failure = lifecycle.init(&mut trace).unwrap_err();

        assert_eq!(failure, BlockFailure { block: *failing, step: Step::HwInit, error: Error::TimedOut });
        let started = calls(&trace, "hw_init");
        let finished: Vec<String> = calls(&trace, "hw_fini").into_iter().rev().collect();
        let came_up: Vec<String> = started[..position].to_vec();
        assert_eq!(finished, came_up, "hw_fini mirrors the successful hw_inits for {failing:?}");
        // COMMON and GMC come up inside the sw_init pass, so a failure there stops it early.
        let software: Vec<String> = calls(&trace, "sw_init").into_iter().rev().collect();
        assert_eq!(calls(&trace, "sw_fini"), software, "sw_fini mirrors sw_init for {failing:?}");
        for index in 0..lifecycle.len() {
            assert!(!lifecycle.status(index).hw && !lifecycle.status(index).sw);
        }

        // Teardown is idempotent: a second fini does nothing.
        let before = trace.events.len();
        lifecycle.fini(&mut trace);
        assert_eq!(trace.events.len() - before, 0);
    }
}

#[test]
fn failure_in_sw_init_unwinds_earlier_blocks_only() {
    let mut storage = blocks();
    let mut lifecycle = IpLifecycle::new();
    for block in storage.iter_mut() {
        lifecycle.add(block).unwrap();
    }
    let mut trace = Trace { fail: Some((BlockType::Psp, "sw_init")), ..Trace::default() };
    lifecycle.early_init(&mut trace).unwrap();

    lifecycle.init(&mut trace).unwrap_err();

    assert_eq!(calls(&trace, "sw_fini"), names(&["Ih", "Gmc", "Common"]));
    assert_eq!(calls(&trace, "hw_fini"), names(&["Gmc", "Common"]));
}

#[test]
fn suspend_and_resume_follow_the_phase_tables() {
    let mut storage = blocks();
    let mut lifecycle = IpLifecycle::new();
    for block in storage.iter_mut() {
        lifecycle.add(block).unwrap();
    }
    let mut trace = Trace::default();
    lifecycle.early_init(&mut trace).unwrap();
    lifecycle.init(&mut trace).unwrap();
    trace.events.clear();

    lifecycle.suspend_phase1(&mut trace).unwrap();
    lifecycle.suspend_phase2(&mut trace).unwrap();
    assert_eq!(
        calls(&trace, "suspend"),
        names(&["Dce", "Mes", "Jpeg", "Vcn", "Sdma", "Gfx", "Smc", "Psp", "Ih", "Gmc", "Common"])
    );

    trace.events.clear();
    lifecycle.resume(&mut trace).unwrap();
    assert_eq!(
        calls(&trace, "resume"),
        names(&["Common", "Gmc", "Ih", "Psp", "Smc", "Gfx", "Sdma", "Vcn", "Jpeg", "Mes", "Dce"])
    );
}

#[test]
fn failed_suspend_resumes_what_was_already_suspended() {
    let mut storage = blocks();
    let mut lifecycle = IpLifecycle::new();
    for block in storage.iter_mut() {
        lifecycle.add(block).unwrap();
    }
    let mut trace = Trace::default();
    lifecycle.early_init(&mut trace).unwrap();
    lifecycle.init(&mut trace).unwrap();
    trace.fail = Some((BlockType::Gfx, "suspend"));
    trace.events.clear();

    lifecycle.suspend_phase2(&mut trace).unwrap_err();

    assert_eq!(calls(&trace, "resume"), names(&["Sdma", "Vcn", "Jpeg", "Mes"]));
    for index in 0..lifecycle.len() {
        assert!(lifecycle.status(index).hw, "block {index} is running again");
    }
}
