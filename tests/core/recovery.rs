//! Module: tests::core::recovery
//! Purpose: unit suite for M07 GPU recovery (RC01-RC17): lockup timeouts, reserve-backed
//! devcoredump, per-queue resets (GFX/Compute/SDMA/video), MES 250 ms health probe,
//! failed queue isolation, Mode1 SMU/PSP fallback, CVE-2026-89812 fence realignment,
//! VRAM-lost magic, context guilt, wedged events, device-lost, CPU revocation and userq.
//! Created: 2026-12-09
//! Architecture: exercises slate_xtx::recovery and its submit/ip hooks against an
//! in-memory hardware/bridge double and a real RS01 EmergencyPool; selected via
//! test.sh core:unit recovery.

#[path = "support/discovery_image.rs"]
mod discovery_image;

use std::collections::HashMap;
use std::sync::Mutex;

use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::error::{Error, Result};
use slate_xtx::firmware::catalog::FirmwareVersions;
use slate_xtx::firmware::gates::GateInputs;
use slate_xtx::ip::mes11::{self, HEALTH_CHECK_TIMEOUT_US};
use slate_xtx::ip::smu13::{
    DEBUGSMC_MSG_MODE1_RESET, MODE1_PARAM_MIN_PMFW, PPSMC_MSG_GET_SMU_VERSION, SMU_RESULT_OK,
};
use slate_xtx::ip::Hardware;
use slate_xtx::owners::objects::{CallbackFn, ObjectBridge};
use slate_xtx::owners::{self, OwnerKind, ReleaseFn};
use slate_xtx::recovery::budget::{CoredumpGrant, RecoveryGrant, COREDUMP_BUDGET_PAGES, RECOVERY_BUDGET_PAGES};
use slate_xtx::recovery::coredump::{capture_snapshot, CoredumpHeader, CoredumpState, COREDUMP_MAX_BYTES};
use slate_xtx::recovery::ladder::{
    recover, write_report, RecoveryOps, RecoveryState, ResetOutcome, ResetSource, ResetState, VideoRingKind,
};
use slate_xtx::recovery::timeout::parse_lockup_timeout;
use slate_xtx::recovery::vram_magic::VramResetMagic;
use slate_xtx::regs::gc_11_0_0::{SCRATCH_REG0, SDMA0_QUEUE_RESET_REQ, SDMA1_QUEUE_RESET_REQ};
use slate_xtx::regs::mp0_13_0_0::{MP0_SMN_C2PMSG_33, MP0_SMN_C2PMSG_35, MP0_SMN_C2PMSG_64};
use slate_xtx::regs::mp1_13_0_0::{
    MP1_SMN_C2PMSG_53, MP1_SMN_C2PMSG_54, MP1_SMN_C2PMSG_66, MP1_SMN_C2PMSG_75, MP1_SMN_C2PMSG_82, MP1_SMN_C2PMSG_90,
};
use slate_xtx::regs::nbio_4_3_0::RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE;
use slate_xtx::regs::resolve;
use slate_xtx::reserve::pool::{reserve_pages, EmergencyPool, ReserveUse, DEFAULT_RESERVE_MB};
use slate_xtx::submit::ctx::{
    Caller, ContextManager, FileId, GUILTY_RESET, HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX, INNOCENT_RESET, NO_RESET,
    PRIORITY_NORMAL, QUERY2_FLAGS_GUILTY, QUERY2_FLAGS_RESET, QUERY2_FLAGS_VRAMLOST,
};
use slate_xtx::submit::ib::{IbPool, JobDesc};
use slate_xtx::submit::irq::{RasFault, RasSource};
use slate_xtx::submit::ring::{IbRef, RingPlace, DEFAULT_HW_SUBMISSION};
use slate_xtx::submit::sched::{Scheduler, TimeoutConfig, DEFAULT_LOCKUP_TIMEOUT_MS, DESKTOP_WAIT_MS, SLOW_JOB_MS, TAKE_TURNS_MS};
use slate_xtx::submit::state::{
    SubmitState, NUM_RINGS, RING_COMPUTE0, RING_GFX0, RING_KIQ, RING_MES, RING_SDMA0, RING_TABLE, RING_VCN0,
};
use slate_xtx::submit::wb::Writeback;
use slate_xtx::submit::{read_vram32, write_vram32, write_vram64, GpuMemory};
use slate_xtx::uapi::{is_vram_lost_info, AmdgpuIoctl, INFO_VRAM_LOST_COUNTER};

static SERIAL: Mutex<()> = Mutex::new(());

const TABLE_VERSION: u16 = 3;
const VRAM_BASE: u64 = 0x8000_0000;
const VRAM_SIZE_MB_VALUE: u32 = 24 * 1024;
const BOOTLOADER_READY_BIT: u32 = 1 << 31;
const PSP_MODE1_CMD_ID: u32 = 0x0007_0000;
const MES_SCHED_VERSION_RESET_OK: u32 = 0x64;
const MES_DOORBELL_INDEX: u32 = 0x200;
const FENCE_HANDLE_BASE: u64 = 0x7000;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn reference_map() -> IpMap {
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), TABLE_VERSION, &[]);
    let mut map = IpMap::new();
    parse(&image, &mut map).unwrap();
    map
}

fn open_gates() -> GateInputs {
    GateInputs {
        files: FirmwareVersions { me: 2300, pfp: 2300, mec: 2500, mes: 0x64, ..FirmwareVersions::default() },
        mes_sched_version: Some(MES_SCHED_VERSION_RESET_OK),
    }
}

/// Hardware/VRAM double with configurable MES, SMU, PSP and memsize behaviour.
struct MockHw {
    fail_read: Option<u32>,
    fail_fill_at: Option<u64>,
    map: IpMap,
    regs: HashMap<u32, u32>,
    vram: Vec<u8>,
    next_vram: u64,
    mes_fence_vram: u64,
    mes_status_vram: u64,
    wb_vram_start: u64,
    wb_vram_end: u64,
    mes_auto_ack: bool,
    stall_mes_reset_at: Option<u64>,
    gfx_deactivates: bool,
    ack_safe_mode: bool,
    release_on_exit: bool,
    keep_reset_pending: bool,
    scratch_replies: std::collections::VecDeque<u32>,
    mes_ack_delay_us: u32,
    finish_on_ack: Option<(u32, u64, u32)>,
    mes_pending_ack: Option<u32>,
    smu_reply: u32,
    /// The PMFW version GetSmuVersion answers with.
    smu_version: u32,
    smu_mode1_param_seen: Option<u32>,
    psp_mode1_seen: bool,
    psp_bootloader_ready: bool,
    memsize_value: u32,
    total_delay_us: u64,
    wipe_vram_on_mode1: bool,
    corrupt_magic_word: Option<u64>,
    magic_offset_for_wipe: Option<u64>,
}

impl MockHw {
    fn new() -> MockHw {
        let map = reference_map();
        let mut hw = MockHw {
            fail_read: None,
            fail_fill_at: None,
            map,
            regs: HashMap::new(),
            vram: vec![0u8; 4 * 1024 * 1024],
            next_vram: 0x10000,
            mes_fence_vram: 0,
            mes_status_vram: 0,
            wb_vram_start: 0,
            wb_vram_end: 0,
            mes_auto_ack: true,
            stall_mes_reset_at: None,
            gfx_deactivates: true,
            ack_safe_mode: true,
            release_on_exit: false,
            keep_reset_pending: false,
            scratch_replies: Default::default(),
            mes_ack_delay_us: 0,
            finish_on_ack: None,
            mes_pending_ack: None,
            smu_reply: SMU_RESULT_OK,
            smu_version: MODE1_PARAM_MIN_PMFW,
            smu_mode1_param_seen: None,
            psp_mode1_seen: false,
            psp_bootloader_ready: true,
            memsize_value: VRAM_SIZE_MB_VALUE,
            total_delay_us: 0,
            wipe_vram_on_mode1: false,
            corrupt_magic_word: None,
            magic_offset_for_wipe: None,
        };
        let bl = resolve(&hw.map, MP0_SMN_C2PMSG_35, 0).unwrap();
        hw.regs.insert(bl, BOOTLOADER_READY_BIT);
        let mem = resolve(&hw.map, RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE, 0).unwrap();
        hw.regs.insert(mem, hw.memsize_value);
        let smu_resp = resolve(&hw.map, MP1_SMN_C2PMSG_90, 0).unwrap();
        hw.regs.insert(smu_resp, SMU_RESULT_OK);
        // The PSP sOS mailbox is idle, and its Mode1 status reads done.
        let psp_cmd = resolve(&hw.map, MP0_SMN_C2PMSG_64, 0).unwrap();
        hw.regs.insert(psp_cmd, BOOTLOADER_READY_BIT);
        let psp_done = resolve(&hw.map, MP0_SMN_C2PMSG_33, 0).unwrap();
        hw.regs.insert(psp_done, BOOTLOADER_READY_BIT);
        hw
    }

    /// Stands in for the engines running their ring tests: an SDMA or CP queue doorbell
    /// writes the ring test's pattern where the driver wrote the "before" value.
    fn run_ring_tests(&mut self) {
        const BEFORE: u32 = 0xCAFE_DEAD;
        const AFTER: u32 = 0xDEAD_BEEF;
        let scratch = resolve(&self.map, SCRATCH_REG0, 0).unwrap();
        if self.regs.get(&scratch) == Some(&BEFORE) {
            self.regs.insert(scratch, self.scratch_replies.pop_front().unwrap_or(AFTER));
        }
        let mut offset = self.wb_vram_start;
        while offset + 4 <= self.wb_vram_end {
            if read_vram32(self, offset).unwrap_or(0) == BEFORE {
                let _ = write_vram32(self, offset, AFTER);
            }
            offset += 4;
        }
    }

    fn simulate_mode1_side_effects(&mut self) {
        if self.wipe_vram_on_mode1 {
            self.vram.fill(0);
        } else if let (Some(base), Some(delta)) = (self.magic_offset_for_wipe, self.corrupt_magic_word) {
            let _ = write_vram64(self, base + delta, 0xDEAD_BEEF_CAFE_BABEu64);
        }
        let bl = resolve(&self.map, MP0_SMN_C2PMSG_35, 0).unwrap();
        self.regs.insert(bl, if self.psp_bootloader_ready { BOOTLOADER_READY_BIT } else { 0 });
        let mem = resolve(&self.map, RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE, 0).unwrap();
        self.regs.insert(mem, self.memsize_value);
    }
    fn complete_mes_ack(&mut self) {
        if let Some((left, offset, seq)) = self.finish_on_ack.take() {
            if left == 1 {
                write_vram32(self, offset, seq).unwrap();
            } else {
                self.finish_on_ack = Some((left - 1, offset, seq));
            }
        }
        if self.mes_fence_vram != 0 {
            let cur = read_vram32(self, self.mes_fence_vram).unwrap_or(0);
            let _ = write_vram32(self, self.mes_fence_vram, cur.wrapping_add(1));
        }
        if self.mes_status_vram != 0 {
            let _ = write_vram64(self, self.mes_status_vram, 1);
        }
    }
}

#[test]
fn compute_ib_capture_restores_queue_selector() {
    use slate_xtx::regs::gc_11_0_0 as gc;
    let mut hw = MockHw::new();
    let regs = [
        gc::CP_HQD_IB_BASE_ADDR,
        gc::CP_HQD_IB_BASE_ADDR_HI,
        gc::CP_HQD_IB_RPTR,
        gc::CP_HQD_IB_CONTROL,
        gc::CP_HQD_VMID,
    ];
    let expected = [0x18000, 0x8001, 4, 0x80000068, 8];
    for (reg, value) in regs.into_iter().zip(expected) {
        hw.write(reg, value).unwrap();
    }
    hw.write(gc::GRBM_GFX_CNTL, 0x1234).unwrap();
    let place = RingPlace { me: 1, pipe: 1, queue: 2, ..RingPlace::default() };
    let captured = slate_xtx::recovery::coredump::compute_ib_registers(&mut hw, place).unwrap();
    assert_eq!(captured, expected);
    assert_eq!(hw.read(gc::GRBM_GFX_CNTL).unwrap(), 0x1234);
}

#[test]
fn gfx_fault_capture_reads_both_header_histories_and_restores_the_selector() {
    use slate_xtx::recovery::coredump::{gfx_ib_position, gfx_ib_registers};
    use slate_xtx::regs::gc_11_0_0 as gc;

    let mut hw = MockHw::new();
    let place = RingPlace::default();
    for (register, value) in [
        (gc::GRBM_GFX_CNTL, 0x1234),
        (gc::CP_IB1_BASE_LO, 0x10000),
        (gc::CP_IB1_BASE_HI, 0x8001),
        (gc::CP_IB1_BUFSZ, 240),
        (gc::CP_PFP_HEADER_DUMP, 0xc0012800),
        (gc::CP_ME_HEADER_DUMP, 0xc0023f00),
    ] {
        hw.write(register, value).unwrap();
    }
    let snapshot = gfx_ib_registers(&mut hw, place).unwrap();
    assert_eq!(snapshot.base, 0x8001_0001_0000);
    assert_eq!(snapshot.raw_size, 240);
    assert_eq!(snapshot.pfp_headers, [0xc0012800; 8]);
    assert_eq!(snapshot.me_headers, [0xc0023f00; 8]);
    assert_eq!(hw.read(gc::GRBM_GFX_CNTL).unwrap(), 0x1234);

    hw.fail_read = Some(resolve(&hw.map, gc::CP_ME_HEADER_DUMP, 0).unwrap());
    // A watchdog sample must not read the destructive header histories.
    assert_eq!(gfx_ib_position(&mut hw, place).unwrap(), Some((snapshot.base, 240)));
    assert_eq!(hw.read(gc::GRBM_GFX_CNTL).unwrap(), 0x1234);
    assert!(gfx_ib_registers(&mut hw, place).is_err());
    hw.fail_read = Some(resolve(&hw.map, gc::CP_IB1_BUFSZ, 0).unwrap());
    assert!(gfx_ib_position(&mut hw, place).is_err());
    assert_eq!(hw.read(gc::GRBM_GFX_CNTL).unwrap(), 0x1234);
}

impl Hardware for MockHw {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        if self.fail_read == Some(dword) {
            return Err(Error::Io);
        }
        let resp_reg = resolve(&self.map, MP1_SMN_C2PMSG_90, 0).unwrap();
        if dword == resp_reg {
            return Ok(*self.regs.get(&dword).unwrap_or(&SMU_RESULT_OK));
        }
        Ok(*self.regs.get(&dword).unwrap_or(&0))
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        use slate_xtx::regs::gc_11_0_0 as gc;
        self.regs.insert(dword, value);
        if dword == resolve(&self.map, gc::RLC_SAFE_MODE, 0).unwrap() {
            if self.ack_safe_mode {
                self.regs.insert(dword, value & !gc::rlc_safe_mode::CMD.mask);
            }
            if self.release_on_exit && value == gc::rlc_safe_mode::CMD.mask {
                self.regs.insert(resolve(&self.map, gc::CP_GFX_HQD_ACTIVE, 0).unwrap(), 0);
                if !self.keep_reset_pending {
                    self.regs.insert(resolve(&self.map, gc::CP_VMID_RESET, 0).unwrap(), 0);
                }
            }
        }
        if dword == resolve(&self.map, gc::CP_VMID_RESET, 0).unwrap() {
            assert_eq!(self.read(gc::CP_GFX_INDEX_MUTEX)?, 9);
            assert_eq!(self.read(gc::GRBM_GFX_INDEX)?, gc::grbm_gfx_index::SE_BROADCAST_WRITES.mask);
            if self.gfx_deactivates {
                self.regs.insert(resolve(&self.map, gc::CP_GFX_HQD_ACTIVE, 0).unwrap(), 0);
            }
        }

        let smu_msg = resolve(&self.map, MP1_SMN_C2PMSG_66, 0).unwrap();
        let smu_param = resolve(&self.map, MP1_SMN_C2PMSG_82, 0).unwrap();
        let smu_resp = resolve(&self.map, MP1_SMN_C2PMSG_90, 0).unwrap();
        let debug_msg = resolve(&self.map, MP1_SMN_C2PMSG_75, 0).unwrap();
        let debug_param = resolve(&self.map, MP1_SMN_C2PMSG_53, 0).unwrap();
        let _debug_resp = resolve(&self.map, MP1_SMN_C2PMSG_54, 0).unwrap();
        let psp_cmd = resolve(&self.map, MP0_SMN_C2PMSG_64, 0).unwrap();
        let sdma_reset = [
            resolve(&self.map, SDMA0_QUEUE_RESET_REQ, 0).unwrap(),
            resolve(&self.map, SDMA1_QUEUE_RESET_REQ, 0).unwrap(),
        ];

        if sdma_reset.contains(&dword) {
            // The queue reset completes at once: the request bits read back clear.
            self.regs.insert(dword, 0);
        } else if dword == smu_msg {
            if value == PPSMC_MSG_GET_SMU_VERSION && self.smu_reply == SMU_RESULT_OK {
                self.regs.insert(smu_param, self.smu_version);
            }
            self.regs.insert(smu_resp, self.smu_reply);
        } else if dword == debug_msg && value == DEBUGSMC_MSG_MODE1_RESET {
            // The debug mailbox never answers; a live PMFW resets the ASIC.
            self.smu_mode1_param_seen = Some(*self.regs.get(&debug_param).unwrap_or(&0));
            if self.smu_reply == SMU_RESULT_OK {
                self.simulate_mode1_side_effects();
            }
        } else if dword == psp_cmd && value == PSP_MODE1_CMD_ID {
            self.psp_mode1_seen = true;
            self.simulate_mode1_side_effects();
            self.regs.insert(psp_cmd, BOOTLOADER_READY_BIT);
        }

        Ok(())
    }

    fn delay_us(&mut self, microseconds: u32) {
        self.total_delay_us += microseconds as u64;
        if let Some(remaining) = self.mes_pending_ack {
            if remaining <= microseconds {
                self.complete_mes_ack();
                self.mes_pending_ack = None;
            } else {
                self.mes_pending_ack = Some(remaining - microseconds);
            }
        }
    }

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        let bytes = value.to_le_bytes();
        let start = offset as usize;
        for step in 0..count as usize {
            let pos = start + step * 8;
            self.vram[pos..pos + 8].copy_from_slice(&bytes);
        }
        Ok(())
    }
}

impl GpuMemory for MockHw {
    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64> {
        let aligned = self.next_vram.next_multiple_of(align.max(1));
        if aligned + size > self.vram.len() as u64 {
            return Err(Error::OutOfMemory);
        }
        self.next_vram = aligned + size;
        Ok(aligned)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        let start = offset as usize;
        self.vram[start..start + bytes.len()].copy_from_slice(bytes);
        if bytes.len() == 8
            && bytes == [0u8; 8]
            && offset >= self.wb_vram_start
            && offset < self.wb_vram_end
            && offset != self.mes_fence_vram
        {
            self.mes_status_vram = offset;
        }
        Ok(())
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        let start = offset as usize;
        bytes.copy_from_slice(&self.vram[start..start + bytes.len()]);
        Ok(())
    }

    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        if self.fail_fill_at == Some(offset) {
            return Err(Error::Io);
        }
        self.vram_fill64(offset, value, count)
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        VRAM_BASE + offset
    }

    fn write_doorbell32(&mut self, _index: u32, _value: u32) -> Result<()> {
        self.run_ring_tests();
        Ok(())
    }

    fn write_doorbell64(&mut self, index: u32, wptr: u64) -> Result<()> {
        if index != MES_DOORBELL_INDEX {
            self.run_ring_tests();
        }
        if index == MES_DOORBELL_INDEX && self.mes_auto_ack && self.mes_fence_vram != 0 {
            if let Some(base) = self.stall_mes_reset_at {
                // Each request is followed by one 64-dword status query.
                let header = read_vram32(self, base + (wptr - 128) * 4)?;
                if (header >> 4) & 0xff == 8 {
                    return Ok(()); // MES_SCH_API_RESET never completes.
                }
            }
            if self.mes_ack_delay_us == 0 {
                self.complete_mes_ack();
            } else {
                self.mes_pending_ack = Some(self.mes_ack_delay_us);
            }
        }
        Ok(())
    }
}

/// Minimal ObjectBridge tracking signaled fences without leaking owners.
struct MockObjects {
    next_handle: u64,
    next_fence_ctx: u64,
    fences: HashMap<u64, Option<i32>>,
}

impl MockObjects {
    fn new() -> MockObjects {
        MockObjects { next_handle: FENCE_HANDLE_BASE, next_fence_ctx: 10, fences: HashMap::new() }
    }
}

fn noop_release(_kind: OwnerKind, _handle: u64) {}

impl ObjectBridge for MockObjects {
    fn request_firmware(&mut self, _name: &[u8]) -> Result<(u64, u64)> {
        Err(Error::NoEntry)
    }

    fn copy_firmware(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Err(Error::NoEntry)
    }

    fn alloc_dma_buffer(&mut self, _size: u64) -> Result<(u64, u64)> {
        self.next_handle += 1;
        Ok((self.next_handle, 0x3000_0000 + self.next_handle * 4096))
    }

    fn write_dma_buffer(&mut self, _handle: u64, _offset: u64, _source: &[u8]) -> Result<()> {
        Ok(())
    }

    fn read_dma_buffer(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn alloc_dma_page(&mut self) -> Result<(u64, u64)> {
        self.next_handle += 1;
        Ok((self.next_handle, 0x2000_0000 + self.next_handle * 4096))
    }

    fn alloc_irq_vectors(&mut self, _min: u32, max: u32) -> Result<(u64, u32)> {
        self.next_handle += 1;
        Ok((self.next_handle, max))
    }

    fn request_irq(&mut self, _vectors: u64, _index: u32, _handler: CallbackFn, _cookie: u64) -> Result<u64> {
        self.next_handle += 1;
        Ok(self.next_handle)
    }

    fn create_work(&mut self, _callback: CallbackFn, _cookie: u64) -> Result<u64> {
        self.next_handle += 1;
        Ok(self.next_handle)
    }

    fn queue_work(&mut self, _handle: u64) -> bool {
        true
    }

    fn create_timer(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64> {
        self.next_handle += 1;
        Ok(self.next_handle)
    }

    fn arm_timer(&mut self, _handle: u64, _delay_ns: u64) {}

    fn cancel_timer(&mut self, _handle: u64) -> bool {
        false
    }

    fn alloc_fence_context(&mut self) -> u64 {
        self.next_fence_ctx += 1;
        self.next_fence_ctx
    }

    fn create_fence(&mut self, _context: u64, _seqno: u64) -> Result<u64> {
        self.next_handle += 1;
        self.fences.insert(self.next_handle, None);
        Ok(self.next_handle)
    }

    fn signal_fence(&mut self, handle: u64, error: i32) {
        self.fences.insert(handle, Some(error));
    }

    fn fence_signaled(&mut self, handle: u64) -> bool {
        matches!(self.fences.get(&handle), Some(Some(_)))
    }

    fn create_buffer_object(&mut self, _drm: u64, _size: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }

    fn release_fn(&self) -> ReleaseFn {
        noop_release
    }
}

/// Recording RecoveryOps backed by a real RS01 EmergencyPool.
struct MockOps {
    clock_ms: u64,
    gates: GateInputs,
    pool: EmergencyPool<Vec<u64>>,
    events: Vec<&'static str>,
    wedged: Vec<(bool, u64)>,
    coredump_bytes: Vec<u8>,
    finish_during_dump: Option<(u64, u32)>,
    video_gated: bool,
    video_gate_calls: Vec<bool>,
    video_reset_result: Result<()>,
    irq_in_reset: bool,
    killable_pids: Vec<u64>,
    killed_pids: Vec<u64>,
}

impl MockOps {
    fn new() -> MockOps {
        let target = reserve_pages(DEFAULT_RESERVE_MB);
        let mut pool = EmergencyPool::new(vec![0u64; target as usize], target).unwrap();
        let pages: Vec<u64> = (1..=target).collect();
        pool.refill(&pages);

        MockOps {
            clock_ms: 10_000,
            gates: open_gates(),
            pool,
            events: Vec::new(),
            wedged: Vec::new(),
            coredump_bytes: Vec::new(),
            finish_during_dump: None,
            video_gated: false,
            video_gate_calls: Vec::new(),
            video_reset_result: Ok(()),
            irq_in_reset: false,
            killable_pids: Vec::new(),
            killed_pids: Vec::new(),
        }
    }
}

impl RecoveryOps for MockOps {
    fn now_ms(&mut self) -> u64 {
        self.clock_ms
    }

    fn gate_inputs(&self) -> GateInputs {
        self.gates
    }

    fn acquire_recovery_grant(&mut self) -> Result<RecoveryGrant> {
        RecoveryGrant::take(&mut self.pool, RECOVERY_BUDGET_PAGES)
    }

    fn release_recovery_grant(&mut self, grant: RecoveryGrant) {
        let _ = grant.release(&mut self.pool);
    }

    fn acquire_coredump_grant(&mut self) -> Result<CoredumpGrant> {
        CoredumpGrant::take(&mut self.pool, COREDUMP_BUDGET_PAGES)
    }

    fn release_coredump_grant(&mut self, grant: CoredumpGrant) {
        let _ = grant.release(&mut self.pool);
    }

    fn consume_coredump_grant(&mut self, grant: CoredumpGrant, used: usize) {
        grant.consume(&mut self.pool, used);
    }

    fn submit_coredump(
        &mut self,
        hw: &mut (impl Hardware + GpuMemory),
        s: &SubmitState,
        state: &mut CoredumpState,
        header: &CoredumpHeader<'_>,
        _grant: &CoredumpGrant,
    ) -> bool {
        self.events.push("coredump");
        if let Some((offset, seq)) = self.finish_during_dump.take() {
            write_vram32(hw, offset, seq).unwrap();
        }
        let mut buf = vec![0u8; COREDUMP_MAX_BYTES];
        match capture_snapshot(hw, s, state, header, "gfx11=ok sdma6=ok mes11=ok", &mut buf) {
            Some(bytes) => {
                buf.truncate(bytes);
                self.coredump_bytes = buf;
                true
            }
            None => false,
        }
    }

    fn set_irq_in_reset(&mut self, in_reset: bool) {
        self.irq_in_reset = in_reset;
    }

    fn hold_display_static_frame(&mut self) {
        self.events.push("hold_display");
    }

    fn revoke_cpu_mappings(&mut self) {
        self.events.push("revoke_cpu");
    }

    fn send_wedged(&mut self, needs_rebind: bool, guilty_pid: u64) {
        self.events.push(if needs_rebind { "wedged_rebind" } else { "wedged_none" });
        self.wedged.push((needs_rebind, guilty_pid));
    }

    fn terminate_guilty_process(&mut self, pid: u64) -> bool {
        if self.killable_pids.contains(&pid) {
            self.killed_pids.push(pid);
            true
        } else {
            false
        }
    }

    fn video_is_power_gated(&mut self, _kind: VideoRingKind, _instance: u32) -> bool {
        self.video_gated
    }

    fn video_set_power_gating(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        _s: &mut SubmitState,
        _kind: VideoRingKind,
        _instance: u32,
        gate: bool,
    ) -> Result<()> {
        self.video_gate_calls.push(gate);
        self.video_gated = gate;
        Ok(())
    }

    fn video_ring_reset(
        &mut self,
        _hw: &mut (impl Hardware + GpuMemory),
        _s: &mut SubmitState,
        _kind: VideoRingKind,
        _instance: u32,
    ) -> Result<()> {
        self.events.push("video_ring_reset");
        self.video_reset_result
    }
}

/// Complete recovery test harness with initialized GFX, Compute, SDMA, KIQ and MES rings.
struct TestRig {
    hw: MockHw,
    objects: MockObjects,
    submit: SubmitState,
    sched: Scheduler,
    contexts: ContextManager,
    recovery: RecoveryState,
    ops: MockOps,
    next_file: u32,
}

impl TestRig {
    fn new() -> TestRig {
        let mut hw = MockHw::new();
        let mut objects = MockObjects::new();
        let mut submit = SubmitState::EMPTY;
        submit.wb = Writeback::init(&mut hw).unwrap();
        submit.ib_pool = IbPool::init(&mut hw).unwrap();

        let configs: [(u32, &'static str, u32, u32); 6] = [
            (RING_GFX0, "gfx_0.0.0", 0x0, 0),
            (RING_COMPUTE0, "comp_1.0.0", 0x10, 0),
            (RING_COMPUTE0 + 1, "comp_1.1.0", 0x12, 1),
            (RING_SDMA0, "sdma0", 0x100, 0),
            (RING_KIQ, "kiq_0.1.0", 0x180, 1),
            (RING_MES, "mes_kiq_3.1.0", MES_DOORBELL_INDEX, 0),
        ];

        for (id, name, db, pipe) in configs {
            let place = RingPlace { me: 0, pipe, queue: 0, instance: 0, doorbell_index: Some(db) };
            let mut wb = submit.wb;
            let ring = submit.ring_mut(id).unwrap();
            ring.init(&mut hw, &mut wb, name, place, DEFAULT_HW_SUBMISSION).unwrap();
            // CP ring tests write SCRATCH_REG0 (gfx11::ring_regs resolves it at sw_init).
            ring.regs.scratch = resolve(&hw.map, SCRATCH_REG0, 0).unwrap();
            submit.wb = wb;
            submit.set_ready(id, true);
        }

        // Configure MES so health_check and queue reset packets can execute.
        let status_slot = submit.wb.get().unwrap();
        submit.mes.initialized = true;
        submit.mes.sched_ready = true;
        submit.mes.sched_version = MES_SCHED_VERSION_RESET_OK;
        submit.mes.query_status_slot[0] = status_slot;
        submit.mes.enable_legacy_queue_map = true;
        hw.wb_vram_start = submit.wb.vram_offset(0);
        hw.wb_vram_end = hw.wb_vram_start + slate_xtx::submit::wb::WB_BYTES;
        hw.mes_fence_vram = submit.wb.vram_offset(submit.ring(RING_MES).unwrap().slots.fence);
        hw.mes_status_vram = submit.wb.vram_offset(status_slot);

        let mut sched = Scheduler::EMPTY;
        sched.init(&mut objects);
        // Prime Scheduler::ready_rings from SubmitState::ready before entities bind.
        sched.run_at(&mut hw, &mut submit, &mut objects, 0).unwrap();

        let mut recovery = RecoveryState::EMPTY;
        let magic_off = recovery.vram_magic.init(&mut hw).unwrap();
        hw.magic_offset_for_wipe = Some(magic_off);

        TestRig {
            hw,
            objects,
            submit,
            sched,
            contexts: ContextManager::EMPTY,
            recovery,
            ops: MockOps::new(),
            next_file: 1,
        }
    }

    fn fence_vram_offset(&self, ring_id: u32) -> u64 {
        self.submit.wb.vram_offset(self.submit.ring(ring_id).unwrap().slots.fence)
    }

    fn alloc_user_context(&mut self, pid: u64, hw_ip: u32) -> (FileId, u32, usize) {
        let file = self.next_file;
        self.next_file += 1;
        let caller = Caller { file, may_raise_priority: false };
        let ctx_id = self.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
        self.contexts.set_owner_pid(file, ctx_id, pid);
        let entity = self.contexts.entity(&mut self.sched, &mut self.objects, file, ctx_id, (hw_ip, 0, 0)).unwrap();
        (file, ctx_id, entity)
    }

    fn submit_user_job(&mut self, entity: usize, ring_id: u32, now_ms: u64) -> (usize, u32) {
        let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
        let _ = self.sched.push(&mut self.objects, entity, &desc, None, &mut [], 0).unwrap();
        self.sched.run_at(&mut self.hw, &mut self.submit, &mut self.objects, now_ms).unwrap();
        let oldest = self.sched.oldest_inflight(&self.submit, ring_id).unwrap();
        (oldest.slot, oldest.hw_seq)
    }
}

// ---- RC01: lockup timeout defaults, parsing and already-signaled race

#[test]
fn rc01_lockup_timeout_default_and_parsing() {
    assert_eq!(DEFAULT_LOCKUP_TIMEOUT_MS, 2_000);
    assert_eq!(parse_lockup_timeout("").unwrap(), TimeoutConfig::DEFAULT);
    assert_eq!(
        parse_lockup_timeout("5000").unwrap(),
        TimeoutConfig { gfx_ms: Some(5000), compute_ms: Some(5000), sdma_ms: Some(5000), video_ms: Some(5000) }
    );
    assert_eq!(
        parse_lockup_timeout("-1").unwrap(),
        TimeoutConfig { gfx_ms: None, compute_ms: None, sdma_ms: None, video_ms: None }
    );
    assert_eq!(parse_lockup_timeout("0").unwrap(), TimeoutConfig::DEFAULT);
    assert_eq!(
        parse_lockup_timeout("1500, 3000, -1, 0").unwrap(),
        TimeoutConfig { gfx_ms: Some(1500), compute_ms: Some(3000), sdma_ms: None, video_ms: Some(2000) }
    );
    // Upstream reads entries past the fourth and ignores them, stops at an empty entry,
    // and takes kstrtol's base-0 numbers.
    assert_eq!(
        parse_lockup_timeout("1,2,3,4,5").unwrap(),
        TimeoutConfig { gfx_ms: Some(1), compute_ms: Some(2), sdma_ms: Some(3), video_ms: Some(4) }
    );
    assert_eq!(
        parse_lockup_timeout("100,,300").unwrap(),
        TimeoutConfig { gfx_ms: Some(100), compute_ms: Some(100), sdma_ms: Some(100), video_ms: Some(100) }
    );
    assert_eq!(
        parse_lockup_timeout("0x10,010\n").unwrap(),
        TimeoutConfig { gfx_ms: Some(16), compute_ms: Some(8), sdma_ms: Some(2000), video_ms: Some(2000) }
    );
    assert_eq!(parse_lockup_timeout("abc"), Err(Error::InvalidArgument));
    assert_eq!(parse_lockup_timeout("100ms"), Err(Error::InvalidArgument));
    assert_eq!(parse_lockup_timeout("1,2,3,4,x"), Err(Error::InvalidArgument));
}

#[test]
fn fault_injection_commands_parse_and_build_hang_ibs() {
    use slate_xtx::recovery::inject::{hang_ib, hang_ring, parse, Injection, HANG_IB_DW, NEVER_WRITTEN};
    use slate_xtx::submit::ring::RingType;

    assert_eq!(parse(b"reset\n"), Err(Error::NotSupported));
    assert_eq!(parse(b" reset-psp "), Err(Error::NotSupported));
    assert_eq!(parse(b"halt-mes"), Ok(Injection::HaltMes));
    assert_eq!(parse(b"hang-gfx"), Ok(Injection::Hang(RingType::Gfx)));
    assert_eq!(parse(b"hang-compute"), Ok(Injection::Hang(RingType::Compute)));
    assert_eq!(parse(b"hang-sdma"), Ok(Injection::Hang(RingType::Sdma)));
    assert_eq!(parse(b"hang-mes"), Err(Error::InvalidArgument));
    assert_eq!(parse(&[b'x'; 64]), Err(Error::InvalidArgument));

    assert_eq!(hang_ring(RingType::Gfx), Ok(RING_GFX0));
    assert_eq!(hang_ring(RingType::Compute), Ok(RING_COMPUTE0));
    assert_eq!(hang_ring(RingType::Sdma), Ok(RING_SDMA0));
    assert_eq!(hang_ring(RingType::Kiq), Err(Error::InvalidArgument));

    // Each hang waits for a value nothing writes, padded to the engine's IB alignment.
    for class in [RingType::Gfx, RingType::Compute, RingType::Sdma] {
        let mut ib = [0u32; HANG_IB_DW];
        let length = hang_ib(class, 0x1000_0040, &mut ib).unwrap();
        assert_eq!(length, HANG_IB_DW, "{class:?}");
        assert!(ib.contains(&NEVER_WRITTEN), "{class:?}");
        assert!(ib.contains(&0x1000_0040), "{class:?}");
    }
}

#[test]
fn rc01_already_signaled_job_is_not_a_reset() {
    check_late_completion(false);
}

#[test]
fn completion_during_dump_prevents_even_a_full_reset_with_old_firmware() {
    check_late_completion(true);
}

fn check_late_completion(during_dump: bool) {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_file, _ctx, entity) = rig.alloc_user_context(101, HW_IP_GFX);
    let (slot, hw_seq) = rig.submit_user_job(entity, RING_GFX0, 1_000);

    let wb_off = rig.fence_vram_offset(RING_GFX0);
    if during_dump {
        rig.ops.gates.files.me = 1000; // No per-queue reset available.
        rig.ops.finish_during_dump = Some((wb_off, hw_seq));
    } else {
        write_vram32(&mut rig.hw, wb_off, hw_seq).unwrap();
    }

    let source = ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity, is_kernel: false };
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        source,
        &mut |_| {},
    )
    .unwrap();

    assert_eq!(outcome, ResetOutcome::JobAlreadySignaled);
    assert_eq!(rig.recovery.total_queue_resets, 0);
    assert_no_adapter_reset(&rig);
    assert_eq!(rig.recovery.coredump.captured, u64::from(during_dump));
    assert!(!rig.recovery.in_progress);
    assert_eq!(rig.contexts.counters.gpu_reset, 0);
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |job| assert_eq!(job.error, None)), 1);
    assert!(rig.ops.wedged.is_empty());
}

#[test]
fn a_program_cannot_hold_graphics_while_the_desktop_waits() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
    let (_, _, shell) = rig.alloc_user_context(102, HW_IP_GFX);
    rig.sched.mark_desktop(shell);
    let (_, seq) = rig.submit_user_job(app, RING_GFX0, 100);
    // Nothing on screen waits yet, so the job keeps the ordinary limit.
    assert_eq!(rig.sched.next_deadline(), Some(2100));

    rig.submit_user_job(shell, RING_GFX0, 1000);
    assert_eq!(rig.sched.next_deadline(), Some(1000 + DESKTOP_WAIT_MS));
    // More desktop work must not move the limit back.
    rig.submit_user_job(shell, RING_GFX0, 1400);
    let limit = 1000 + DESKTOP_WAIT_MS;
    assert_eq!(rig.sched.next_deadline(), Some(limit));

    // Progress does not buy more time, unlike on an idle screen.
    let head = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
    let start = rig.sched.dispatch_trace(&head.fence).unwrap().start_dw;
    let offset = rig.submit.ring(RING_GFX0).unwrap().rptr_vram;
    write_vram32(&mut rig.hw, offset, start).unwrap();
    assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, limit, None).is_none());
    write_vram32(&mut rig.hw, offset, start + 2).unwrap();
    let held = rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, limit + 20, None).unwrap();
    assert_eq!((held.entity, held.hw_seq), (app, seq));

    // The desktop's jobs replay, under the ordinary limit of their own.
    rig.ops.clock_ms = limit + 20;
    let source =
        ResetSource::JobTimeout { ring: RING_GFX0, slot: held.slot, hw_seq: seq, entity: app, is_kernel: false };
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        source,
        &mut |_| {},
    );
    assert_eq!(outcome, Ok(ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 2 }));
    assert_eq!(rig.sched.entity_error(shell), None);
    let head = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
    assert_eq!(head.entity, shell);
    assert!(rig.sched.next_deadline().unwrap() >= limit + 20 + DEFAULT_LOCKUP_TIMEOUT_MS);
}

#[test]
fn desktop_wait_limit_spares_quick_programs_and_the_desktop_itself() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
    let (_, _, shell) = rig.alloc_user_context(102, HW_IP_GFX);
    rig.sched.mark_desktop(shell);
    let wb = rig.fence_vram_offset(RING_GFX0);

    // A slow desktop job ahead of a program is nobody's fault but its own.
    let (_, first) = rig.submit_user_job(shell, RING_GFX0, 100);
    rig.submit_user_job(app, RING_GFX0, 100);
    assert_eq!(rig.sched.next_deadline(), Some(2100));
    let queued = rig.submit.gfx[0].fence.sync_seq();
    rig.submit_user_job(shell, RING_GFX0, 200);
    assert_eq!(rig.sched.next_deadline(), Some(2100));

    // Once the program reaches the head, its limit starts from that moment.
    write_vram32(&mut rig.hw, wb, first).unwrap();
    rig.submit.gfx[0].fence.signaled(&mut rig.hw, first).unwrap();
    assert_eq!(rig.sched.retire_at(&rig.submit, &mut rig.objects, 900, &mut |_| {}), 1);
    assert_eq!(rig.sched.next_deadline(), Some(900 + DESKTOP_WAIT_MS));

    // Finishing in time costs it nothing, and the desktop job behind gets a full limit.
    write_vram32(&mut rig.hw, wb, queued).unwrap();
    rig.submit.gfx[0].fence.signaled(&mut rig.hw, queued).unwrap();
    assert_eq!(rig.sched.retire_at(&rig.submit, &mut rig.objects, 940, &mut |_| {}), 1);
    assert_eq!(rig.sched.entity_error(app), None);
    assert_eq!(rig.sched.next_deadline(), Some(2940));
}

#[test]
fn a_program_that_held_up_the_desktop_takes_turns_with_it() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
    let (_, _, shell) = rig.alloc_user_context(102, HW_IP_GFX);
    rig.sched.mark_desktop(shell);
    let wb = rig.fence_vram_offset(RING_GFX0);
    let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
    let finish_head = |rig: &mut TestRig, now_ms: u64| {
        let head = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
        write_vram32(&mut rig.hw, wb, head.hw_seq).unwrap();
        rig.submit.gfx[0].fence.signaled(&mut rig.hw, head.hw_seq).unwrap();
        assert_eq!(rig.sched.retire_at(&rig.submit, &mut rig.objects, now_ms, &mut |_| {}), 1);
        rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, now_ms).unwrap();
        head.entity
    };

    // A quick job behind which the desktop waits briefly changes nothing.
    rig.submit_user_job(app, RING_GFX0, 100);
    rig.submit_user_job(shell, RING_GFX0, 100);
    assert_eq!(finish_head(&mut rig, 100 + SLOW_JOB_MS - 1), app);
    assert_eq!(finish_head(&mut rig, 150), shell);
    for _ in 0..3 {
        rig.sched.push(&mut rig.objects, app, &desc, None, &mut [], 0).unwrap();
    }
    assert_eq!(rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 200).unwrap(), 3);

    // Now its jobs are slow while the desktop waits behind all three.
    rig.submit_user_job(shell, RING_GFX0, 200);
    assert_eq!([400, 600, 800].map(|now| finish_head(&mut rig, now)), [app; 3]);
    assert_eq!(finish_head(&mut rig, 801), shell);

    // From here one job of it runs at a time, and a desktop frame gets in between.
    for _ in 0..3 {
        rig.sched.push(&mut rig.objects, app, &desc, None, &mut [], 0).unwrap();
    }
    assert_eq!(rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 810).unwrap(), 1);
    rig.submit_user_job(shell, RING_GFX0, 820);
    let order = [900, 901, 1000, 1100].map(|now| finish_head(&mut rig, now));
    assert_eq!(order, [app, shell, app, app]);
    assert_eq!(rig.sched.entity_error(app), None);
    assert_eq!(rig.sched.jobs_in_use(), 0);

    // The penalty ends by itself.
    for _ in 0..3 {
        rig.sched.push(&mut rig.objects, app, &desc, None, &mut [], 0).unwrap();
    }
    let later = 1100 + TAKE_TURNS_MS;
    assert_eq!(rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, later).unwrap(), 3);
}

#[test]
fn watchdog_requires_stalled_head_and_ignores_progress_past_its_frame() {
    let _guard = serial();
    for (first, second, progress) in [(1, 1, false), (2, 1, false), (0, 2, true), (0, u32::MAX, false)] {
        let mut rig = TestRig::new();
        let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
        let (_, _, peer) = rig.alloc_user_context(102, HW_IP_GFX);
        let (_, seq) = rig.submit_user_job(app, RING_GFX0, 100);
        rig.submit_user_job(peer, RING_GFX0, 100);
        let head = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
        let trace = rig.sched.dispatch_trace(&head.fence).unwrap();
        let offset = rig.submit.ring(RING_GFX0).unwrap().rptr_vram;
        write_vram32(&mut rig.hw, offset, trace.start_dw + first).unwrap();
        assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 2100, None).is_none());
        assert_eq!(rig.sched.next_deadline(), Some(2120));
        let value = if second == u32::MAX { trace.end_dw + 1 } else { trace.start_dw + second };
        write_vram32(&mut rig.hw, offset, value).unwrap();
        if progress {
            assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 2120, None).is_none());
            assert_eq!(rig.sched.next_deadline(), Some(4120));
        }
        let now = if progress { 4120 } else { 2120 };
        let stalled = rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, now, None).unwrap();
        assert_eq!((stalled.entity, stalled.hw_seq), (app, seq));
    }
}

#[test]
fn watchdog_follows_work_inside_the_same_gfx_ib_with_stationary_ring_pointer() {
    let _guard = serial();
    // One of the observed sign-extended Mesa addresses. A stalled read
    // pointer alone cannot distinguish a long draw from a wedged queue.
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
    let desc = JobDesc::direct(IbRef { gpu_address: 0xffff_8001_0005_9800, length_dw: 4216, flags: 8 });
    rig.sched.push(&mut rig.objects, app, &desc, None, &mut [], 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 100).unwrap();
    let sample = |size| Some((0x8001_0005_9800, size));
    for (now, remaining, deadline) in [(2099, 2200, 2100), (2100, 2000, 2200), (2200, 1656, 4200), (4200, 600, 6200)] {
        assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, now, sample(remaining)).is_none());
        assert_eq!(rig.sched.next_deadline(), Some(deadline));
    }
    let stuck = rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 6200, sample(600)).unwrap();
    assert_eq!(stuck.entity, app);
}

#[test]
fn watchdog_rejects_unrelated_rewound_and_unreadable_gfx_samples() {
    let _guard = serial();
    let base = VRAM_BASE + 0x4000;
    for next in [Some((base + 4096, 1)), Some((base, 0)), Some((base, 4)), Some((base, u32::MAX)), None] {
        let mut rig = TestRig::new();
        let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
        let (_, seq) = rig.submit_user_job(app, RING_GFX0, 100);
        assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 2100, Some((base, 3))).is_none());
        assert_eq!(rig.sched.next_deadline(), Some(2200));
        assert_eq!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 2200, next).unwrap().hw_seq, seq);
    }
}

#[test]
fn watchdog_credits_the_jobs_flush_fence_once_then_stops_on_retirement() {
    use slate_xtx::submit::sched::VmBinding;
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
    let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
    let vm = VmBinding { vm_id: 101, pd_address: VRAM_BASE + 0x8000, generation: 1 };
    rig.sched.push(&mut rig.objects, app, &desc, Some(vm), &mut [], 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 100).unwrap();
    let job = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
    let flush = rig.sched.dispatch_trace(&job.fence).unwrap().flush_fence.unwrap();
    let wb = rig.fence_vram_offset(RING_GFX0);
    assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 2100, None).is_none());
    write_vram32(&mut rig.hw, wb, flush).unwrap();
    assert!(!rig.submit.gfx[0].fence.signaled(&mut rig.hw, job.hw_seq).unwrap());
    assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 2120, None).is_none());
    assert_eq!(rig.sched.next_deadline(), Some(4120));
    assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 4120, None).is_some());
    write_vram32(&mut rig.hw, wb, job.hw_seq).unwrap();
    assert!(rig.submit.gfx[0].fence.signaled(&mut rig.hw, job.hw_seq).unwrap());
    assert_eq!(rig.sched.retire_at(&rig.submit, &mut rig.objects, 4121, &mut |_| {}), 1);
    assert_eq!(rig.sched.next_deadline(), None);
    assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 9999, None).is_none());
}

#[test]
fn watchdog_does_not_extend_an_explicit_fault_on_ib_motion() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
    let (_, seq) = rig.submit_user_job(app, RING_GFX0, 100);
    rig.sched.fault_ring(&rig.submit, RING_GFX0, 0);
    assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 101, Some((VRAM_BASE + 0x4000, 4))).is_none());
    assert_eq!(rig.sched.next_deadline(), Some(121));
    let due = rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 121, Some((VRAM_BASE + 0x4000, 1))).unwrap();
    assert_eq!(due.hw_seq, seq);
}

#[test]
fn late_head_completion_renews_only_the_next_job_on_its_ring() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
    let (_, _, other) = rig.alloc_user_context(102, HW_IP_COMPUTE);
    let (_, seq) = rig.submit_user_job(app, RING_GFX0, 100);
    rig.submit_user_job(app, RING_GFX0, 101);
    rig.submit_user_job(other, RING_COMPUTE0 + 1, 102);
    assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 2100, None).is_none());
    let wb = rig.fence_vram_offset(RING_GFX0);
    write_vram32(&mut rig.hw, wb, seq).unwrap();
    rig.submit.ring_mut(RING_GFX0).unwrap().fence.signaled(&mut rig.hw, seq).unwrap();
    assert_eq!(rig.sched.retire_at(&rig.submit, &mut rig.objects, 2110, &mut |_| {}), 1);
    assert_eq!(rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap().deadline_ms, 4110);
    assert_eq!(rig.sched.next_deadline(), Some(2102));
}

#[test]
fn repeated_cp_interrupt_cannot_postpone_confirmation_or_reset_a_successor() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, entity) = rig.alloc_user_context(101, HW_IP_GFX);
    let (_, seq) = rig.submit_user_job(entity, RING_GFX0, 100);
    rig.sched.fault_ring(&rig.submit, RING_GFX0, 0);
    assert!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 101, None).is_none());
    rig.sched.fault_ring(&rig.submit, RING_GFX0, 0);
    assert_eq!(rig.sched.next_deadline(), Some(121));
    assert_eq!(rig.sched.watchdog_timeout(&mut rig.hw, &rig.submit, 121, None).unwrap().hw_seq, seq);
}

#[test]
fn completion_during_health_check_or_compute_preemption_skips_reset() {
    let _guard = serial();
    for (ip, ring, ack) in [(HW_IP_GFX, RING_GFX0, 1), (HW_IP_COMPUTE, RING_COMPUTE0 + 1, 2)] {
        let mut rig = TestRig::new();
        let (file, ctx, entity) = rig.alloc_user_context(101, ip);
        let (slot, hw_seq) = rig.submit_user_job(entity, ring, 100);
        rig.hw.finish_on_ack = Some((ack, rig.fence_vram_offset(ring), hw_seq));
        let source = ResetSource::JobTimeout { ring, slot, hw_seq, entity, is_kernel: false };
        let outcome = recover(
            &mut rig.recovery,
            &mut rig.hw,
            &mut rig.submit,
            &mut rig.sched,
            &mut rig.contexts,
            &mut rig.objects,
            &mut rig.ops,
            source,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(outcome, ResetOutcome::JobAlreadySignaled);
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
        assert_eq!(rig.recovery.total_queue_resets, 0);
        assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |j| assert_eq!(j.error, None)), 1);
    }
}

#[test]
fn cp_fault_expires_only_the_job_present_on_its_ring() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, entity) = rig.alloc_user_context(101, HW_IP_GFX);

    rig.sched.fault_ring(&rig.submit, RING_GFX0, 0);
    let (_, seq) = rig.submit_user_job(entity, RING_GFX0, 100);
    rig.sched.fault_ring(&rig.submit, RING_COMPUTE0, 0);
    rig.sched.fault_ring(&rig.submit, RING_GFX0, 3); // A different VM's interrupt.
    assert!(rig.sched.find_timed_out(&rig.submit, 101).is_none());

    rig.sched.fault_ring(&rig.submit, RING_GFX0, 0);
    assert_eq!(rig.sched.find_timed_out(&rig.submit, 101).unwrap().hw_seq, seq);

    // Keep a second job in flight while retiring the first, then reuse its
    // slot for a third. Array slot order now differs from hardware fence order.
    rig.submit_user_job(entity, RING_GFX0, 101);
    let wb = rig.fence_vram_offset(RING_GFX0);
    write_vram32(&mut rig.hw, wb, seq).unwrap();
    assert!(rig.submit.ring_mut(RING_GFX0).unwrap().fence.signaled(&mut rig.hw, seq).unwrap());
    assert!(rig.sched.find_timed_out(&rig.submit, 101).is_none());
    rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {});
    let second = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
    rig.submit_user_job(entity, RING_GFX0, 102);
    assert!(rig.sched.find_timed_out(&rig.submit, 103).is_none());
    rig.sched.fault_ring(&rig.submit, RING_GFX0, 0);
    assert_eq!(rig.sched.find_timed_out(&rig.submit, 103).unwrap().hw_seq, second.hw_seq);
}

#[test]
fn timeout_blames_hardware_head_even_when_desktop_reuses_the_lower_slot() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(101, HW_IP_GFX);
    let (file, ctx, desktop) = rig.alloc_user_context(102, HW_IP_GFX);
    let (_, first) = rig.submit_user_job(app, RING_GFX0, 100);
    rig.submit_user_job(app, RING_GFX0, 101);
    let wb = rig.fence_vram_offset(RING_GFX0);
    write_vram32(&mut rig.hw, wb, first).unwrap();
    rig.submit.ring_mut(RING_GFX0).unwrap().fence.signaled(&mut rig.hw, first).unwrap();
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {}), 1);

    // Same millisecond and deadline as the older job, but behind it in hardware.
    rig.submit_user_job(desktop, RING_GFX0, 101);
    let job = rig.sched.find_timed_out(&rig.submit, 2101).unwrap();
    assert_eq!(job.entity, app);
    let source =
        ResetSource::JobTimeout { ring: RING_GFX0, slot: job.slot, hw_seq: job.hw_seq, entity: app, is_kernel: false };
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        source,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(outcome, ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 1 });
    assert_eq!(rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap().entity, desktop);
    assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
    assert_eq!(rig.contexts.query(file, ctx).unwrap().2, INNOCENT_RESET);
}

#[test]
fn queue_reset_drops_work_that_depended_on_the_interrupted_job() {
    use slate_xtx::submit::sched::{Dependency, VmBinding};

    let _guard = serial();
    for explicit in [true, false] {
        let mut rig = TestRig::new();
        let (_, _, app) = rig.alloc_user_context(201, HW_IP_GFX);
        let (_, _, desktop) = rig.alloc_user_context(202, HW_IP_GFX);
        let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
        let vm = VmBinding { vm_id: 201, pd_address: VRAM_BASE + 0x8000, generation: 1 };
        let producer = rig.sched.push(&mut rig.objects, app, &desc, Some(vm), &mut [], 0).unwrap();
        let dep = if explicit {
            Dependency::Job(producer)
        } else {
            let handle = rig.sched.dma_fence(&producer).unwrap();
            let fence = slate_xtx::owners::BridgeObject::adopt(OwnerKind::Fence, handle, noop_release);
            Dependency::Reservation { fence, watch: None }
        };
        let consumer = rig.sched.push(&mut rig.objects, desktop, &desc, Some(vm), &mut [Some(dep)], 0).unwrap();
        assert_eq!(rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 100), Ok(2));
        let head = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
        assert_eq!(head.fence, producer);

        let mut done = Vec::new();
        assert_eq!(
            rig.sched.recover_ring_after_queue_reset(
                &mut rig.hw, &mut rig.submit, &mut rig.objects, RING_GFX0, Some(head.slot), 200,
                &mut |job| done.push((job.fence, job.error)),
            ),
            Ok(0),
        );
        assert_eq!(done, [(producer, Some(Error::TimedOut)), (consumer, Some(Error::Canceled))]);
        assert_eq!(rig.sched.entity_error(desktop), None);
        assert!(rig.sched.push(&mut rig.objects, desktop, &desc, Some(vm), &mut [], 0).is_ok());
    }
}

#[test]
fn replay_failure_keeps_innocent_fences_reachable_for_full_reset() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(201, HW_IP_GFX);
    let (_, _, desktop) = rig.alloc_user_context(202, HW_IP_GFX);
    let (slot, _) = rig.submit_user_job(app, RING_GFX0, 100);
    rig.submit_user_job(desktop, RING_GFX0, 101);
    let mut done = Vec::new();
    rig.submit.gfx[0].max_dw = 0;
    let replay = rig.sched.recover_ring_after_queue_reset(
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.objects,
        RING_GFX0,
        Some(slot),
        102,
        &mut |job| done.push(job.error),
    );
    assert_eq!(replay, Err(Error::OutOfMemory));
    rig.sched.abort_inflight_for_full_reset(&mut rig.objects, Some(app), true, &mut |job| done.push(job.error));
    assert_eq!(done, [Some(Error::TimedOut), Some(Error::Canceled)]);
    assert_eq!(rig.sched.jobs_in_use(), 0);
}

#[test]
fn desktop_recovery_with_43_or_zero_intervening_frames() {
    let _guard = serial();
    for progress in [43, 0] {
        let mut rig = TestRig::new();
        let (file, ctx, entity) = rig.alloc_user_context(5782, HW_IP_GFX);
        rig.sched.mark_desktop(entity);
        let wb = rig.fence_vram_offset(RING_GFX0);
        // Replay the observed intervals, then repeat inside the same minute.
        for (pass, elapsed, jobs) in [(1, 0, 0), (2, 79_487, 255), (3, 2_749, progress), (4, 2_749, progress)] {
            for _ in 0..jobs {
                let (_, seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
                write_vram32(&mut rig.hw, wb, seq).unwrap();
                rig.submit.gfx[0].fence.signaled(&mut rig.hw, seq).unwrap();
                assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {}), 1);
            }
            rig.ops.clock_ms += elapsed;
            let (slot, hw_seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
            let source = ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity, is_kernel: false };
            reset_gfx(&mut rig, source);
            assert_eq!(rig.contexts.query(file, ctx).unwrap().1, pass);
            assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()), "pass {pass}");
            assert_eq!(rig.sched.entity_error(entity), None);
        }
    }
}

#[test]
fn desktop_can_submit_repeatedly_when_the_recovered_queue_ran_another_client() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx, desktop) = rig.alloc_user_context(5780, HW_IP_GFX);
    rig.sched.mark_desktop(desktop);
    let (_, _, other) = rig.alloc_user_context(5781, HW_IP_GFX);
    let wb = rig.fence_vram_offset(RING_GFX0);
    // The compositor's first fresh frame also stalls. Between timeouts the
    // recovered queue completes another client's job, but no compositor job.
    for pass in 1..=8 {
        let (slot, hw_seq) = rig.submit_user_job(desktop, RING_GFX0, rig.ops.clock_ms);
        rig.submit_user_job(other, RING_GFX0, rig.ops.clock_ms);
        rig.ops.clock_ms += 2_361;
        let mut failed = Vec::new();
        let result = recover(
            &mut rig.recovery,
            &mut rig.hw,
            &mut rig.submit,
            &mut rig.sched,
            &mut rig.contexts,
            &mut rig.objects,
            &mut rig.ops,
            ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity: desktop, is_kernel: false },
            &mut |job| failed.push(job.error),
        );
        assert_eq!(result, Ok(ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 1 }));
        assert_eq!(failed, [Some(Error::TimedOut)]);
        assert_eq!(rig.contexts.query(file, ctx).unwrap().1, pass);
        let replay = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
        assert_eq!(replay.entity, other);
        write_vram32(&mut rig.hw, wb, replay.hw_seq).unwrap();
        rig.submit.gfx[0].fence.signaled(&mut rig.hw, replay.hw_seq).unwrap();
        assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |job| assert_eq!(job.error, None)), 1);
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()), "pass {pass}");
        assert_eq!(rig.sched.entity_error(desktop), None);
    }
    // A fresh frame must really reach hardware and signal its fence.
    let (_, seq) = rig.submit_user_job(desktop, RING_GFX0, rig.ops.clock_ms);
    write_vram32(&mut rig.hw, wb, seq).unwrap();
    rig.submit.gfx[0].fence.signaled(&mut rig.hw, seq).unwrap();
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |job| assert_eq!(job.error, None)), 1);
    assert_eq!(rig.sched.jobs_in_use(), 0);
}

#[test]
fn other_clients_faults_do_not_limit_desktop_recovery() {
    use slate_xtx::submit::sched::VmBinding;
    let _guard = serial();
    for (ip, ring) in [(HW_IP_COMPUTE, RING_COMPUTE0 + 1), (HW_IP_GFX, RING_GFX0)] {
        let mut rig = TestRig::new();
        let (file, ctx, desktop) = rig.alloc_user_context(101, HW_IP_GFX);
        rig.sched.mark_desktop(desktop);
        let (_, _, other) = rig.alloc_user_context(102, ip);
        let (slot, hw_seq) = rig.submit_user_job(desktop, RING_GFX0, 100);
        reset_gfx(
            &mut rig,
            ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity: desktop, is_kernel: false },
        );
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));

        let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
        let vm = VmBinding { vm_id: 102, pd_address: VRAM_BASE + 0x8000, generation: 1 };
        rig.sched.push(&mut rig.objects, other, &desc, Some(vm), &mut [], 0).unwrap();
        rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 200).unwrap();
        let job = rig.sched.oldest_inflight(&rig.submit, ring).unwrap();
        if ring == RING_GFX0 {
            assert_eq!(rig.sched.mark_vm_fault(rig.sched.job_vmid(job.slot)), Some(102));
        }
        let wb = rig.fence_vram_offset(ring);
        write_vram32(&mut rig.hw, wb, job.hw_seq).unwrap();
        rig.submit.ring_mut(ring).unwrap().fence.signaled(&mut rig.hw, job.hw_seq).unwrap();
        let error = (ring == RING_GFX0).then_some(Error::Fault);
        assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |job| assert_eq!(job.error, error)), 1);

        let (slot, hw_seq) = rig.submit_user_job(desktop, RING_GFX0, 300);
        reset_gfx(
            &mut rig,
            ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity: desktop, is_kernel: false },
        );
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
    }
}

#[test]
fn successful_frames_let_a_desktop_recover_again_inside_a_minute() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx, entity) = rig.alloc_user_context(203, HW_IP_GFX);
    for pass in 0..2 {
        let (slot, hw_seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
        let source = ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity, is_kernel: false };
        reset_gfx(&mut rig, source);
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()), "pass {pass}");
        assert_eq!(rig.contexts.query(file, ctx).unwrap().1, pass + 1);
        let wb = rig.fence_vram_offset(RING_GFX0);
        for _ in 0..60 {
            rig.ops.clock_ms += 16;
            let (_, seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
            write_vram32(&mut rig.hw, wb, seq).unwrap();
            rig.submit.gfx[0].fence.signaled(&mut rig.hw, seq).unwrap();
            assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {}), 1);
        }
    }
}

#[test]
fn sdma_copy_and_fill_packets_survive_multiple_staging_batches() {
    use slate_xtx::ip::sdma6;
    use slate_xtx::submit::copy::{submit_engine, EngineOp};
    let _guard = serial();
    let source = 0x1000_0000;
    let destination = 0x4_0000_0000;
    for op in [EngineOp::Copy { source, destination }, EngineOp::Fill { destination, value: 0x88 }] {
        let mut rig = TestRig::new();
        rig.submit.accel_working = true;
        let step = 1u64 << 30;
        let bytes = 9 * step + 256;
        submit_engine(&mut rig.sched, &mut rig.submit, &mut rig.hw, &mut rig.objects, op, bytes).unwrap();
        let job = rig.sched.oldest_inflight(&rig.submit, RING_SDMA0).unwrap();
        let ib = rig.sched.job_ibs(job.slot)[0];
        let mut expected = [0u32; 80];
        let mut used = 0;
        for offset in (0..bytes).step_by(step as usize) {
            let count = (bytes - offset).min(step) as u32;
            used += match op {
                EngineOp::Copy { .. } => {
                    sdma6::emit_copy_buffer(&mut expected[used..], source + offset, destination + offset, count, false)
                }
                EngineOp::Fill { value, .. } => {
                    sdma6::emit_fill_buffer(&mut expected[used..], value, destination + offset, count)
                }
            };
        }
        let end = sdma6::pad_ib(&mut expected, used);
        assert_eq!(ib.length_dw as usize, end);
        for (i, &word) in expected[..end].iter().enumerate() {
            assert_eq!(read_vram32(&mut rig.hw, ib.gpu_address - VRAM_BASE + i as u64 * 4).unwrap(), word);
        }
    }
}

#[test]
fn full_reset_discards_queued_kernel_copies_before_their_addresses_go_stale() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let engine = Scheduler::kernel_entity(RING_SDMA0);
    let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
    let pending = rig.sched.push(&mut rig.objects, engine, &desc, None, &mut [], 0).unwrap();
    let mut finished = Vec::new();
    rig.sched.abort_inflight_for_full_reset(&mut rig.objects, None, true, &mut |job| finished.push(job));
    assert_eq!(rig.sched.jobs_in_use(), 0);
    assert_eq!(finished[0].fence, pending);
    assert_eq!(finished[0].error, Some(Error::Canceled));
    // The engine itself must accept the next legitimate kernel copy.
    rig.sched.push(&mut rig.objects, engine, &desc, None, &mut [], 0).unwrap();
}

#[test]
fn watchdog_never_replays_a_second_job_with_a_memory_fault() {
    use slate_xtx::submit::sched::VmBinding;
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, app) = rig.alloc_user_context(301, HW_IP_GFX);
    let (_, _, second) = rig.alloc_user_context(302, HW_IP_GFX);
    let (slot, _) = rig.submit_user_job(app, RING_GFX0, 100);
    let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
    let vm = VmBinding { vm_id: 302, pd_address: VRAM_BASE + 0x8000, generation: 1 };
    rig.sched.push(&mut rig.objects, second, &desc, Some(vm), &mut [], 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 101).unwrap();
    assert_eq!(rig.sched.mark_vm_fault(1), Some(302));
    let mut done = Vec::new();
    let replayed = rig
        .sched
        .recover_ring_after_queue_reset(
            &mut rig.hw,
            &mut rig.submit,
            &mut rig.objects,
            RING_GFX0,
            Some(slot),
            102,
            &mut |job| done.push(job.error),
        )
        .unwrap();
    assert_eq!(replayed, 0);
    assert_eq!(done, [Some(Error::TimedOut), Some(Error::Fault)]);
    assert_eq!(rig.sched.jobs_in_use(), 0);
}

#[test]
fn command_fault_via_watchdog_is_not_a_clean_graphics_timeout() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx, entity) = rig.alloc_user_context(303, HW_IP_GFX);
    let (slot, hw_seq) = rig.submit_user_job(entity, RING_GFX0, 100);
    rig.sched.fault_ring(&rig.submit, RING_GFX0, 0);
    assert_eq!(rig.sched.find_timed_out(&rig.submit, 101).unwrap().hw_seq, hw_seq);
    reset_gfx(&mut rig, ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity, is_kernel: false });
    assert_eq!(rig.contexts.check_submit(file, ctx), Err(Error::Canceled));
}

#[test]
fn queue_reset_replays_in_hardware_order_after_a_credit_slot_is_reused() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, entity) = rig.alloc_user_context(100, HW_IP_GFX);
    let (_, first_seq) = rig.submit_user_job(entity, RING_GFX0, 100);
    rig.submit_user_job(entity, RING_GFX0, 101);
    let wb = rig.fence_vram_offset(RING_GFX0);
    write_vram32(&mut rig.hw, wb, first_seq).unwrap();
    rig.submit.ring_mut(RING_GFX0).unwrap().fence.signaled(&mut rig.hw, first_seq).unwrap();
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {}), 1);
    let older = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap().fence;
    rig.submit_user_job(entity, RING_GFX0, 102);

    let replayed = rig
        .sched
        .recover_ring_after_queue_reset(
            &mut rig.hw,
            &mut rig.submit,
            &mut rig.objects,
            RING_GFX0,
            None,
            103,
            &mut |_| {},
        )
        .unwrap();
    assert_eq!(replayed, 2);
    assert_eq!(rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap().fence, older);
}

#[test]
fn memory_wait_sample_is_exact_and_clears_on_error() {
    use slate_xtx::memory::fences::MemoryWait;
    use slate_xtx::submit::fence::FenceRef;
    let sample = MemoryWait::idle();
    let first = Scheduler::fence_ref(40, u64::MAX - 1);
    let next = FenceRef::new(slate_xtx::userq::fence::USERQ_TIMELINE_BASE + 3, 0);
    assert_eq!(sample.snapshot(), None);
    let result = sample.during(77, first, || {
        std::thread::scope(|scope| {
            scope.spawn(|| assert_eq!(sample.snapshot(), Some((77, first))));
        });
        Err::<(), _>(Error::TimedOut)
    });
    assert_eq!(result, Err(Error::TimedOut));
    assert_eq!(sample.snapshot(), None);
    sample.during(90, next, || assert_eq!(sample.snapshot(), Some((90, next))));
    assert_eq!(sample.snapshot(), None);
}

#[test]
fn concurrent_memory_wait_samples_never_mix_fences() {
    use slate_xtx::memory::fences::MemoryWait;
    let sample = MemoryWait::idle();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for point in 1..=100_000 {
                let fence = Scheduler::fence_ref((point % 96) as usize, point);
                sample.during(point, fence, std::hint::spin_loop);
            }
        });
        for _ in 0..100_000 {
            if let Some((pid, fence)) = sample.snapshot() {
                assert_eq!(fence, Scheduler::fence_ref((pid % 96) as usize, pid));
            }
        }
    });
    assert_eq!(sample.snapshot(), None);
}

#[test]
fn stalled_dispatch_trace_matches_the_gfx_packets_and_software_fence() {
    use slate_xtx::submit::sched::{Dependency, VmBinding};
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, entity) = rig.alloc_user_context(301, HW_IP_GFX);
    let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 3432, flags: 8 });
    let vm = VmBinding { vm_id: 301, pd_address: VRAM_BASE + 0x8000, generation: 1 };
    let first = rig.sched.push(&mut rig.objects, entity, &desc, Some(vm), &mut [], 0).unwrap();
    assert_eq!(rig.sched.dispatch_trace(&first), None);
    let mut deps = [Some(Dependency::Job(first))];
    let second = rig.sched.push(&mut rig.objects, entity, &desc, Some(vm), &mut deps, 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 100).unwrap();
    let head = rig.sched.find_timed_out(&rig.submit, 2100).unwrap();
    assert_eq!(head.fence, first);
    let trace = rig.sched.dispatch_trace(&first).unwrap();
    let tail = rig.sched.dispatch_trace(&second).unwrap();
    assert!(trace.context_switch && !trace.dependency);
    assert_eq!(trace.pipeline_wait, Some(head.hw_seq.wrapping_sub(2)));
    assert_eq!(trace.flush_fence, Some(head.hw_seq.wrapping_sub(1)));
    assert_eq!(trace.end_dw, tail.start_dw);
    assert!(!tail.context_switch && tail.dependency);
    assert_eq!(tail.pipeline_wait, Some(head.hw_seq));
    assert_eq!(tail.flush_fence, None);
    let ring = &rig.submit.gfx[0];
    for frame in [trace, tail] {
        let address = ring.vram_offset + u64::from(frame.start_dw) * 4;
        assert_eq!(read_vram32(&mut rig.hw, address).unwrap(), 0xc005_3c00);
        assert_eq!(read_vram32(&mut rig.hw, address + 16).unwrap(), frame.pipeline_wait.unwrap());
    }
}

// ---- RC02: reserve-backed devcoredump capture, 64 KiB cap and duplicate suppression

#[test]
fn gfx_dump_covers_both_submissions_when_the_read_pointer_lags() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let ring = &mut rig.submit.gfx[0];
    // The read pointer still points into the preceding frame's padding.
    ring.wptr = 0x229_e600;
    write_vram32(&mut rig.hw, ring.rptr_vram, 0x329).unwrap();
    for index in [0x400, 0x500] {
        write_vram32(&mut rig.hw, ring.vram_offset + index * 4, 0xc002_3f00).unwrap();
    }
    let header = CoredumpHeader {
        trigger: "job_timeout",
        timestamp_ms: 0,
        ring_id: Some(RING_GFX0),
        guilty_pid: 1,
        gpu_reset_count: 0,
        vram_lost_count: 0,
    };
    let mut state = CoredumpState::EMPTY;
    let mut data = vec![0; COREDUMP_MAX_BYTES];
    let used = capture_snapshot(&mut rig.hw, &rig.submit, &mut state, &header, "", &mut data).unwrap();
    let dump = core::str::from_utf8(&data[..used]).unwrap();
    assert!(dump.contains("rptr: 0x329"));
    assert!(dump.contains("0400: c0023f00"));
    assert!(dump.contains("0500: c0023f00"));
}

#[test]
fn rc02_coredump_capture_cap_and_duplicate_suppression() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let mut state = CoredumpState::EMPTY;
    let header = CoredumpHeader {
        trigger: "job_timeout",
        timestamp_ms: 42_000,
        ring_id: Some(RING_GFX0),
        guilty_pid: 777,
        gpu_reset_count: 1,
        vram_lost_count: 0,
    };

    let ring = &rig.submit.gfx[0];
    write_vram32(&mut rig.hw, ring.rptr_vram, 0).unwrap();
    let producer = ring.buf_mask + 1 - 2 * (ring.funcs.align_mask + 1);
    write_vram32(&mut rig.hw, ring.vram_offset + u64::from(producer) * 4, 0xc002_3f00).unwrap();
    write_vram32(&mut rig.hw, ring.vram_offset + u64::from(ring.buf_mask) * 4, 0x1234_abcd).unwrap();
    write_vram32(&mut rig.hw, ring.vram_offset, 0x9876_fedc).unwrap();
    state.gfx_headers = Some(slate_xtx::recovery::coredump::GfxIbSnapshot {
        base: 0x8001_0003_ab00,
        raw_size: 0x6e8,
        pfp_headers: [0xc008_7600; 8],
        me_headers: [0xc006_4900; 8],
    });
    let huge_ip = "X".repeat(COREDUMP_MAX_BYTES * 2);
    let mut oversized = vec![0u8; COREDUMP_MAX_BYTES + 4096];
    let written = capture_snapshot(&mut rig.hw, &rig.submit, &mut state, &header, &huge_ip, &mut oversized).unwrap();

    assert_eq!(written, COREDUMP_MAX_BYTES);
    assert!(state.active);
    assert_eq!(state.captured, 1);
    let text = core::str::from_utf8(&oversized[..written]).unwrap();
    let producer_line = format!("{producer:04x}: c0023f00");
    assert!(text.contains(&producer_line));
    assert_eq!(text.matches("c0087600").count(), 8);
    assert_eq!(text.matches("c0064900").count(), 8);
    assert!(text.contains("trigger: job_timeout"));
    assert!(text.contains("guilty_pid: 777"));
    assert!(text.contains("[ring]"));
    assert!(text.contains("1234abcd\n  0000: 9876fedc"));
    assert!(text.contains("[registers]"));

    let dup = capture_snapshot(&mut rig.hw, &rig.submit, &mut state, &header, "ok", &mut oversized);
    assert_eq!(dup, None);
    assert_eq!(state.skipped_duplicates, 1);
    assert_eq!(state.captured, 1);

    state.mark_freed();
    let small = capture_snapshot(&mut rig.hw, &rig.submit, &mut state, &header, "gfx=ok", &mut oversized).unwrap();
    assert!(small > 0 && small < COREDUMP_MAX_BYTES);
    assert_eq!(state.captured, 2);
}

// ---- RC03, RC04, RC05: per-queue resets for GFX, Compute and SDMA

#[test]
fn gfx_fault_rebuilds_an_unresponsive_queue_and_replays_the_desktop() {
    check_gfx_replay(false, false);
}

#[test]
fn matched_cp_fault_preserves_the_desktop_when_mes_reset_would_stall() {
    check_gfx_replay(true, false);
}

#[test]
fn queue_reset_requires_safe_mode_acknowledgment() {
    use slate_xtx::ip::mes11::reset_queue_mmio;
    use slate_xtx::regs::gc_11_0_0 as gc;

    let _guard = serial();
    let mut rig = TestRig::new();
    rig.hw.ack_safe_mode = false;
    rig.hw.write(gc::GRBM_GFX_INDEX, 0xe000_0000).unwrap();
    rig.hw.write(gc::CP_GFX_HQD_ACTIVE, 1).unwrap();

    for ring in [RING_GFX0, RING_COMPUTE0] {
        assert_eq!(reset_queue_mmio(&mut rig.hw, &mut rig.submit, ring, 2), Err(Error::TimedOut));
        assert_eq!(rig.hw.read(gc::RLC_SAFE_MODE).unwrap(), gc::rlc_safe_mode::CMD.mask);
    }
    assert_eq!(rig.hw.read(gc::CP_GFX_HQD_ACTIVE).unwrap(), 1);
    assert_eq!(rig.hw.read(gc::CP_VMID_RESET).unwrap(), 0);
    assert_eq!(rig.hw.read(gc::CP_HQD_DEQUEUE_REQUEST).unwrap(), 0);
}

#[test]
fn late_gfx_release_after_safe_mode_replays_the_desktop_without_mode1() {
    check_gfx_replay(true, true);
}

fn check_gfx_replay(user_vm: bool, late_release: bool) {
    use slate_xtx::regs::gc_11_0_0 as gc;
    use slate_xtx::submit::sched::VmBinding;
    let _guard = serial();
    let mut rig = TestRig::new();
    let (app, app_ctx, guilty) = rig.alloc_user_context(301, HW_IP_GFX);
    let (desktop, desktop_ctx, shell) = rig.alloc_user_context(302, HW_IP_GFX);
    rig.hw.gfx_deactivates = !late_release;
    rig.hw.release_on_exit = late_release;
    let (slot, hw_seq) = if user_vm {
        let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
        let vm = VmBinding { vm_id: 301, pd_address: VRAM_BASE + 0x8000, generation: 1 };
        rig.sched.push(&mut rig.objects, guilty, &desc, Some(vm), &mut [], 0).unwrap();
        rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 100).unwrap();
        let job = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
        rig.hw.stall_mes_reset_at = Some(rig.submit.mes_ring.vram_offset);
        rig.hw.write(gc::CP_GFX_HQD_ACTIVE, 1).unwrap();
        rig.hw.write(gc::GRBM_GFX_INDEX, 0xe000_0000).unwrap();
        rig.hw.scratch_replies = [0xBEEF_CAFE].into();
        (job.slot, job.hw_seq)
    } else {
        // VMID zero must stay on the firmware path even for a CP interrupt.
        rig.hw.scratch_replies = [0, 0xBEEF_CAFE].into();
        rig.submit_user_job(guilty, RING_GFX0, 100)
    };
    let vmid = rig.sched.job_vmid(slot);
    assert_eq!(vmid, u32::from(user_vm));
    rig.sched.fault_ring(&rig.submit, RING_GFX0, vmid);
    let desktop_job = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x5000, length_dw: 4, flags: 0 });
    let desktop_vm = VmBinding { vm_id: 302, pd_address: VRAM_BASE + 0xc000, generation: 1 };
    rig.sched.push(&mut rig.objects, shell, &desktop_job, Some(desktop_vm), &mut [], 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 101).unwrap();
    let mqd = rig.hw.reserve_vram(4096, 4096).unwrap();
    rig.submit.gfx[0].mqd_vram = mqd;
    rig.submit.gfx[0].mqd_gpu_addr = VRAM_BASE + mqd;
    let mut finished = Vec::new();
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity: guilty, is_kernel: false },
        &mut |job| finished.push(job.error),
    );
    assert_eq!(outcome, Ok(ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 1 }));
    assert_eq!(finished, [Some(Error::TimedOut)]);
    assert_no_adapter_reset(&rig);
    assert!(rig.hw.scratch_replies.is_empty());
    assert_eq!(rig.hw.read(gc::CP_VMID_RESET).unwrap(), if user_vm && !late_release { 0x0001_0002 } else { 0 });
    if user_vm {
        assert_eq!(rig.hw.read(gc::GRBM_GFX_INDEX).unwrap(), 0xe000_0000);
        assert_eq!(rig.hw.read(gc::CP_GFX_INDEX_MUTEX).unwrap() & 1, 0);
    }
    let flags = rig.contexts.query2(&rig.sched, desktop, desktop_ctx).unwrap();
    assert_eq!(flags & (QUERY2_FLAGS_GUILTY | QUERY2_FLAGS_VRAMLOST), 0);
    assert_eq!(rig.contexts.check_submit(app, app_ctx), Err(Error::Canceled));
    assert_eq!(rig.contexts.check_submit(desktop, desktop_ctx), Ok(()));
    assert_eq!(rig.contexts.counters.vram_lost, 0);
    let replay = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
    assert_eq!(replay.entity, shell);
    let trace = rig.sched.dispatch_trace(&replay.fence).unwrap();
    assert_eq!(trace.flush_fence, Some(replay.hw_seq.wrapping_sub(1)));
    assert_eq!(trace.pipeline_wait, Some(replay.hw_seq.wrapping_sub(2)));
    let wb = rig.fence_vram_offset(RING_GFX0);
    write_vram32(&mut rig.hw, wb, replay.hw_seq).unwrap();
    assert!(rig.submit.gfx[0].fence.signaled(&mut rig.hw, replay.hw_seq).unwrap());
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |job| finished.push(job.error)), 1);
    assert_eq!(finished, [Some(Error::TimedOut), None]);

    assert_eq!(rig.sched.dispatch_trace(&replay.fence), None);
    // The same desktop context and VM can submit and retire a new frame.
    rig.contexts.check_submit(desktop, desktop_ctx).unwrap();
    rig.sched.push(&mut rig.objects, shell, &desktop_job, Some(desktop_vm), &mut [], 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 3000).unwrap();
    let next = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
    assert_eq!(next.entity, shell);
    assert_ne!(next.hw_seq, replay.hw_seq);
    write_vram32(&mut rig.hw, wb, next.hw_seq).unwrap();
    assert!(rig.submit.gfx[0].fence.signaled(&mut rig.hw, next.hw_seq).unwrap());
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |job| finished.push(job.error)), 1);
    assert_eq!(finished, [Some(Error::TimedOut), None, None]);
}

#[test]
fn direct_reset_requires_both_hardware_release_and_mes_removal() {
    use slate_xtx::ip::gfx11::Gfx11;
    use slate_xtx::regs::gc_11_0_0 as gc;
    let _guard = serial();
    for deactivates in [false, true] {
        let mut rig = TestRig::new();
        let (_, _, entity) = rig.alloc_user_context(304, HW_IP_GFX);
        rig.submit_user_job(entity, RING_GFX0, 100);
        let wptr = rig.submit.gfx[0].wptr;
        rig.hw.gfx_deactivates = deactivates;
        rig.hw.mes_auto_ack = false;
        rig.hw.write(gc::CP_GFX_HQD_ACTIVE, 1).unwrap();
        rig.hw.write(gc::GRBM_GFX_INDEX, 0xe000_0000).unwrap();
        let mut messages = Vec::new();
        let reset = Gfx11::reset_kgq(&mut rig.hw, &mut rig.submit, 2, true, |msg| messages.push(msg.to_string()));
        assert_eq!(reset, Err(Error::TimedOut));
        let stage = if deactivates { "MES unmap failed" } else { "HQD release pending" };
        assert!(messages.last().unwrap().contains(stage), "{messages:?}");
        assert_eq!(rig.hw.read(gc::CP_VMID_RESET).unwrap(), 0x0001_0004);
        assert_eq!(rig.hw.read(gc::GRBM_GFX_INDEX).unwrap(), 0xe000_0000);
        assert_eq!(rig.hw.read(gc::CP_GFX_INDEX_MUTEX).unwrap() & 1, 0);
        assert_eq!(rig.submit.mes_ring.wptr != 0, deactivates);
        assert_eq!(rig.submit.gfx[0].wptr, wptr);
        assert!(!rig.submit.is_ready(RING_GFX0));
    }
}

#[test]
fn gfx_reset_requires_a_firmware_ack_before_touching_the_ring() {
    use slate_xtx::ip::gfx11::Gfx11;
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, entity) = rig.alloc_user_context(303, HW_IP_GFX);
    rig.submit_user_job(entity, RING_GFX0, 100);
    let wptr = rig.submit.gfx[0].wptr;
    assert_ne!(wptr, 0);
    rig.hw.stall_mes_reset_at = Some(rig.submit.mes_ring.vram_offset);
    assert_eq!(Gfx11::reset_kgq(&mut rig.hw, &mut rig.submit, 6, false, |_| {}), Err(Error::TimedOut));
    assert_eq!(rig.submit.gfx[0].wptr, wptr);
    assert!(!rig.submit.is_ready(RING_GFX0));
}

#[test]
fn gfx_rebuild_never_clears_an_active_queue_or_accepts_an_old_scratch_write() {
    use slate_xtx::ip::gfx11::Gfx11;
    use slate_xtx::regs::gc_11_0_0::CP_GFX_HQD_ACTIVE;
    let _guard = serial();
    let mut rig = TestRig::new();
    let mqd = rig.hw.reserve_vram(4096, 4096).unwrap();
    rig.submit.gfx[0].mqd_vram = mqd;
    rig.submit.gfx[0].mqd_gpu_addr = VRAM_BASE + mqd;
    write_vram32(&mut rig.hw, mqd, 0x12345678).unwrap();
    rig.hw.write(CP_GFX_HQD_ACTIVE, 1).unwrap();
    rig.hw.scratch_replies = [0].into();
    assert_eq!(Gfx11::reset_kgq(&mut rig.hw, &mut rig.submit, 6, false, |_| {}), Err(Error::Busy));
    assert_eq!(read_vram32(&mut rig.hw, mqd), Ok(0x12345678));
    assert!(!rig.submit.is_ready(RING_GFX0));

    rig.hw.write(CP_GFX_HQD_ACTIVE, 0).unwrap();
    rig.hw.scratch_replies = [0, 0xDEAD_BEEF].into();
    assert_eq!(Gfx11::reset_kgq(&mut rig.hw, &mut rig.submit, 6, false, |_| {}), Err(Error::TimedOut));
    assert!(rig.hw.scratch_replies.is_empty());
    assert!(!rig.submit.is_ready(RING_GFX0));
}

#[test]
fn rc03_gfx_per_queue_reset_and_fw06_gate_isolation() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (guilty_file, guilty_ctx, guilty_entity) = rig.alloc_user_context(1001, HW_IP_GFX);
    let (innocent_file, innocent_ctx, innocent_entity) = rig.alloc_user_context(2002, HW_IP_GFX);

    let (guilty_slot, guilty_seq) = rig.submit_user_job(guilty_entity, RING_GFX0, 1_000);
    let _ = rig.submit_user_job(innocent_entity, RING_GFX0, 1_005);

    let mut finished = Vec::new();
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout {
            ring: RING_GFX0,
            slot: guilty_slot,
            hw_seq: guilty_seq,
            entity: guilty_entity,
            is_kernel: false,
        },
        &mut |done| finished.push(done),
    )
    .unwrap();

    assert_eq!(outcome, ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 1 });
    assert_eq!(rig.recovery.total_queue_resets, 1);
    assert_no_adapter_reset(&rig);
    assert_eq!(rig.ops.wedged, vec![(false, 1001)]);
    assert_eq!(finished.len(), 1);
    // The guilty job's fence fails with TimedOut; the innocent one is re-emitted.
    assert_eq!(finished[0].error, Some(Error::TimedOut));

    // Hang reporting remains accurate even when both clients can keep submitting.
    assert_eq!(rig.contexts.query(guilty_file, guilty_ctx).unwrap().2, GUILTY_RESET);
    let flags = rig.contexts.query2(&rig.sched, guilty_file, guilty_ctx).unwrap();
    assert_ne!(flags & QUERY2_FLAGS_GUILTY, 0);
    assert_ne!(flags & QUERY2_FLAGS_RESET, 0);
    assert_eq!(flags & QUERY2_FLAGS_VRAMLOST, 0);
    assert_eq!(rig.contexts.check_submit(guilty_file, guilty_ctx), Ok(()));
    assert_eq!(rig.contexts.query(innocent_file, innocent_ctx).unwrap().2, INNOCENT_RESET);
    assert_eq!(rig.contexts.check_submit(innocent_file, innocent_ctx), Ok(()));

    // With FW06 closed the original writeback remains valid.
    rig.ops.gates.files.me = 2000;
    let (_file3, _ctx3, entity3) = rig.alloc_user_context(3003, HW_IP_GFX);
    let (slot3, seq3) = rig.submit_user_job(entity3, RING_GFX0, 2_000);

    let escalated = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout { ring: RING_GFX0, slot: slot3, hw_seq: seq3, entity: entity3, is_kernel: false },
        &mut |_| {},
    );
    assert_eq!(escalated, Err(Error::NotSupported));
    assert!(!rig.sched.quarantined(RING_GFX0));
    assert_eq!(rig.contexts.check_submit(innocent_file, innocent_ctx), Ok(()));
    assert_no_adapter_reset(&rig);
}

fn assert_no_adapter_reset(rig: &TestRig) {
    assert_eq!(rig.hw.smu_mode1_param_seen, None);
    assert!(!rig.hw.psp_mode1_seen);
    assert!(!rig.ops.events.contains(&"pci_clear_master"));
    assert_eq!(rig.contexts.counters.vram_lost, 0);
    assert!(!rig.recovery.in_progress);
}

fn reset_gfx(rig: &mut TestRig, source: ResetSource) {
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        source,
        &mut |_| {},
    );
    assert_eq!(outcome, Ok(ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 0 }));
}

#[test]
fn rc03_repeated_clean_gfx_timeouts_preserve_context_and_fresh_preamble() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx, entity) = rig.alloc_user_context(55, HW_IP_GFX);
    assert!(rig.contexts.first_preamble(file, ctx));
    rig.sched.mark_desktop(entity);
    // One desktop may live for days. Preserve its hang count across recoveries.
    for hang in 1..=32 {
        let (slot, hw_seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
        let source = ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity, is_kernel: false };
        reset_gfx(&mut rig, source);
        assert_eq!(rig.submit.gfx[0].current_ctx, 0);
        assert_eq!(rig.contexts.query(file, ctx).unwrap().1, hang);
        assert!(rig.contexts.first_preamble(file, ctx));
        assert_eq!(rig.sched.entity_error(entity), None);
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
    }
}

#[test]
fn rc03_interleaved_stalls_do_not_require_own_progress() {
    let _guard = serial();
    for own_progress in [false, true] {
        let mut rig = TestRig::new();
        let (file, ctx, app) = rig.alloc_user_context(55, HW_IP_GFX);
        let (_, _, other) = rig.alloc_user_context(56, HW_IP_GFX);
        let wb = rig.fence_vram_offset(RING_GFX0);
        for pass in 1..=3 {
            rig.ops.clock_ms += 2_000;
            let (slot, hw_seq) = rig.submit_user_job(app, RING_GFX0, rig.ops.clock_ms);
            let source = ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity: app, is_kernel: false };
            reset_gfx(&mut rig, source);
            assert_eq!(rig.contexts.query(file, ctx).unwrap().1, pass);
            assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
            let client = if own_progress { app } else { other };
            let (_, seq) = rig.submit_user_job(client, RING_GFX0, rig.ops.clock_ms);
            write_vram32(&mut rig.hw, wb, seq).unwrap();
            rig.submit.gfx[0].fence.signaled(&mut rig.hw, seq).unwrap();
            assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {}), 1);
            // Model a separate client timing out on the same graphics ring,
            // as happened between the two application timeouts.
            let (slot, hw_seq) = rig.submit_user_job(other, RING_GFX0, rig.ops.clock_ms);
            let source = ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity: other, is_kernel: false };
            reset_gfx(&mut rig, source);
        }
    }
}

#[test]
fn rc03_gfx_timeout_with_a_vm_fault_stays_blocked() {
    use slate_xtx::submit::sched::VmBinding;
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx, entity) = rig.alloc_user_context(56, HW_IP_GFX);
    let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
    let vm = VmBinding { vm_id: 56, pd_address: VRAM_BASE + 0x8000, generation: 1 };
    rig.sched.push(&mut rig.objects, entity, &desc, Some(vm), &mut [], 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 1000).unwrap();
    let job = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
    assert_eq!(rig.sched.mark_vm_fault(rig.sched.job_vmid(job.slot)), Some(56));
    assert_eq!(rig.sched.job_fault(job.slot), Some(Error::Fault));
    let source =
        ResetSource::JobTimeout { ring: RING_GFX0, slot: job.slot, hw_seq: job.hw_seq, entity, is_kernel: false };
    reset_gfx(&mut rig, source);
    assert_eq!(rig.contexts.check_submit(file, ctx), Err(Error::Canceled));
    assert_eq!(rig.sched.entity_error(entity), Some(Error::TimedOut));
}

#[test]
fn rc03_gfx_cp_fault_stays_blocked() {
    use slate_xtx::submit::irq::{Fault, FaultKind};
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx, entity) = rig.alloc_user_context(57, HW_IP_GFX);
    rig.submit_user_job(entity, RING_GFX0, 1000);
    let ring = Some(RING_GFX0);
    let fault =
        Fault { kind: FaultKind::BadOpcode, vmid: 1, pasid: 0, src_data: [0; 4], me: 0, pipe: 0, queue: 0, ring };
    reset_gfx(&mut rig, ResetSource::CpFault { ring, fault });
    assert_eq!(rig.contexts.check_submit(file, ctx), Err(Error::Canceled));
    assert_eq!(rig.sched.entity_error(entity), Some(Error::TimedOut));
}

#[test]
fn rc04_compute_per_queue_reset_through_mes() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (gf, gc, guilty_entity) = rig.alloc_user_context(4100, HW_IP_COMPUTE);
    let (_if, _ic, innocent_entity) = rig.alloc_user_context(4200, HW_IP_COMPUTE);

    // Normal-priority compute contexts never use RING_COMPUTE0, which is kept for high
    // priority (entity_rings); both land on the next compute ring.
    let ring = RING_COMPUTE0 + 1;
    let (guilty_slot, guilty_seq) = rig.submit_user_job(guilty_entity, ring, 1_000);
    let _ = rig.submit_user_job(innocent_entity, ring, 1_010);

    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout {
            ring,
            slot: guilty_slot,
            hw_seq: guilty_seq,
            entity: guilty_entity,
            is_kernel: false,
        },
        &mut |_| {},
    )
    .unwrap();

    assert_eq!(outcome, ResetOutcome::QueueReset { ring: Some(ring), reemitted: 1 });
    assert_eq!(rig.ops.wedged, vec![(false, 4100)]);
    assert_eq!(rig.contexts.check_submit(gf, gc), Err(Error::Canceled));
}

#[test]
fn replayed_copy_keeps_its_command_buffer_until_the_new_fence_signals() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, client) = rig.alloc_user_context(5110, HW_IP_DMA);
    let (stuck, _) = rig.submit_user_job(client, RING_SDMA0, 100);
    let ib = rig.submit.alloc_ib(8).unwrap();
    let desc = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: 8, flags: 0 });
    rig.sched.push_kernel(&mut rig.objects, RING_SDMA0, &desc, ib).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 101).unwrap();
    let old_seq = rig.submit.sdma[0].fence.sync_seq();

    let count = rig
        .sched
        .recover_ring_after_queue_reset(
            &mut rig.hw,
            &mut rig.submit,
            &mut rig.objects,
            RING_SDMA0,
            Some(stuck),
            2100,
            &mut |_| {},
        )
        .unwrap();
    assert_eq!(count, 1);
    let replay = rig.sched.oldest_inflight(&rig.submit, RING_SDMA0).unwrap();
    assert_ne!(old_seq, replay.hw_seq);
    assert_eq!(rig.submit.observed_seq(RING_SDMA0), old_seq);
    let next = rig.submit.alloc_ib(8).unwrap();
    assert_ne!(next.gpu, ib.gpu, "the old fence cannot release a replayed IB");
    rig.submit.ib_pool.release(&next);

    write_vram32(&mut rig.hw, rig.submit.sdma[0].fence.vram_offset(), replay.hw_seq).unwrap();
    assert!(rig.submit.sdma[0].fence.signaled(&mut rig.hw, replay.hw_seq).unwrap());
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {}), 1);
    assert_eq!(rig.submit.alloc_ib(8).unwrap().gpu, ib.gpu);
}

#[test]
fn failed_copy_replay_holds_the_buffer_until_teardown() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let ib = rig.submit.alloc_ib(8).unwrap();
    let desc = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: 8, flags: 0 });
    rig.sched.push_kernel(&mut rig.objects, RING_SDMA0, &desc, ib).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 100).unwrap();
    rig.submit.sdma[0].max_dw = 0;
    let result = rig.sched.recover_ring_after_queue_reset(
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.objects,
        RING_SDMA0,
        None,
        2100,
        &mut |_| {},
    );
    assert_eq!(result, Err(Error::OutOfMemory));
    let next = rig.submit.alloc_ib(8).unwrap();
    assert_ne!(next.gpu, ib.gpu);
    rig.submit.ib_pool.release(&next);
    rig.sched.shutdown(&mut rig.objects, Error::Canceled, &mut |_| {});
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 2200).unwrap();
    assert_eq!(rig.submit.alloc_ib(8).unwrap().gpu, ib.gpu);
}

#[test]
fn repeated_queue_replay_cannot_free_a_buffer_on_another_ring() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let a = rig.submit.alloc_ib(8).unwrap();
    let b = rig.submit.alloc_ib(8).unwrap();
    for (ring, ib) in [(RING_GFX0, a), (RING_SDMA0, b)] {
        let desc = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: 8, flags: 0 });
        rig.sched.push_kernel(&mut rig.objects, ring, &desc, ib).unwrap();
    }
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 100).unwrap();
    let gfx_seq = rig.submit.gfx[0].fence.sync_seq();
    assert_eq!(gfx_seq, rig.submit.sdma[0].fence.sync_seq());
    for now in [2100, 4100] {
        assert_eq!(
            rig.sched.recover_ring_after_queue_reset(
                &mut rig.hw,
                &mut rig.submit,
                &mut rig.objects,
                RING_SDMA0,
                None,
                now,
                &mut |_| {},
            ),
            Ok(1)
        );
    }
    write_vram32(&mut rig.hw, rig.submit.gfx[0].fence.vram_offset(), gfx_seq).unwrap();
    assert!(rig.submit.gfx[0].fence.signaled(&mut rig.hw, gfx_seq).unwrap());
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {}), 1);
    let probe = rig.submit.alloc_ib(8).unwrap();
    assert_eq!(rig.submit.ib_pool.in_use(), 2, "only the replay and probe should remain");
    assert_ne!(probe.gpu, b.gpu);
}

#[test]
fn rc05_sdma_queue_reset_for_user_and_kernel_jobs() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_uf, _uc, user_entity) = rig.alloc_user_context(5100, HW_IP_DMA);

    let (slot, seq) = rig.submit_user_job(user_entity, RING_SDMA0, 1_000);
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout { ring: RING_SDMA0, slot, hw_seq: seq, entity: user_entity, is_kernel: false },
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(outcome, ResetOutcome::QueueReset { ring: Some(RING_SDMA0), reemitted: 0 });

    // A hung kernel SDMA job (a move or page-table update) is reset the same way, with
    // no Mode1: the queue reset clears it and memory moves continue (RC05).
    let ib = rig.submit.alloc_ib(4).unwrap();
    let desc = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: 4, flags: 0 });
    let _ = rig.sched.push_kernel(&mut rig.objects, RING_SDMA0, &desc, ib).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 2_000).unwrap();
    let kjob = rig.sched.oldest_inflight(&rig.submit, RING_SDMA0).unwrap();

    let kernel_reset = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout {
            ring: RING_SDMA0,
            slot: kjob.slot,
            hw_seq: kjob.hw_seq,
            entity: kjob.entity,
            is_kernel: true,
        },
        &mut |_| {},
    )
    .unwrap();

    assert_eq!(kernel_reset, ResetOutcome::QueueReset { ring: Some(RING_SDMA0), reemitted: 0 });
    assert_no_adapter_reset(&rig);
    assert!(rig.submit.is_ready(RING_SDMA0), "the SDMA ring passed its test after the reset");
}

// ---- RC06: VCN/JPEG video ring reset with power-gating unwrap

#[test]
fn rc06_video_ring_reset_ungates_and_isolates_on_failure() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_f, _c, entity) = rig.alloc_user_context(6100, HW_IP_GFX);
    rig.ops.video_gated = true;
    rig.ops.video_reset_result = Ok(());

    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::VideoTimeout { kind: VideoRingKind::Vcn, instance: 0, entity: Some(entity) },
        &mut |_| {},
    )
    .unwrap();

    assert_eq!(outcome, ResetOutcome::QueueReset { ring: Some(RING_VCN0), reemitted: 0 });
    assert_eq!(rig.ops.video_gate_calls, vec![false, true]);
    assert!(rig.ops.video_gated);

    // When video ring reset fails, it still re-gates without disturbing graphics.
    rig.ops.video_gate_calls.clear();
    rig.ops.video_reset_result = Err(Error::TimedOut);
    let escalated = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::VideoTimeout { kind: VideoRingKind::Jpeg, instance: 0, entity: None },
        &mut |_| {},
    );
    assert_eq!(escalated, Err(Error::TimedOut));
    assert!(rig.sched.quarantined(slate_xtx::submit::state::RING_JPEG));
    assert!(!rig.sched.quarantined(RING_GFX0));
    assert_no_adapter_reset(&rig);
    assert_eq!(rig.ops.video_gate_calls, vec![false, true]);
    assert!(rig.ops.video_gated);
}

// ---- RC07: MES health check 250 ms short deadline and late completion

#[test]
fn rc07_mes_health_check_250ms_deadline_and_late_completion() {
    let _guard = serial();
    assert_eq!(HEALTH_CHECK_TIMEOUT_US, 250_000);

    let mut rig = TestRig::new();
    let (_f, _c, entity) = rig.alloc_user_context(7100, HW_IP_GFX);
    let (slot, seq) = rig.submit_user_job(entity, RING_GFX0, 1_000);

    // Slow but alive MES (100 ms < 250 ms) passes health check.
    rig.hw.mes_auto_ack = true;
    rig.hw.mes_ack_delay_us = 100_000;
    assert_eq!(mes11::health_check(&mut rig.hw, &mut rig.submit), Ok(()));
    assert!(rig.hw.total_delay_us >= 100_000 && rig.hw.total_delay_us < HEALTH_CHECK_TIMEOUT_US as u64);

    // Frozen MES (no ack) times out at 250 ms before touching the ring.
    rig.hw.total_delay_us = 0;
    rig.hw.mes_auto_ack = false;
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq: seq, entity, is_kernel: false },
        &mut |_| {},
    );
    assert!(outcome.is_err());
    assert_no_adapter_reset(&rig);
    assert_eq!(rig.recovery.total_queue_resets, 0);
    assert!(rig.hw.total_delay_us >= HEALTH_CHECK_TIMEOUT_US as u64);
    assert!(rig.hw.total_delay_us < 500_000);
    assert!(!rig.sched.quarantined(RING_GFX0));
    assert!(rig.sched.next_deadline().unwrap() > rig.ops.clock_ms);
    let wb = rig.fence_vram_offset(RING_GFX0);
    write_vram32(&mut rig.hw, wb, seq).unwrap();
    rig.submit.gfx[0].fence.signaled(&mut rig.hw, seq).unwrap();
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |job| assert_eq!(job.error, None)), 1);
    assert_eq!(rig.sched.jobs_in_use(), 0);
}

#[test]
fn failed_graphics_reset_holds_buffers_while_sdma_completes() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, entity) = rig.alloc_user_context(7100, HW_IP_GFX);
    let (slot, seq) = rig.submit_user_job(entity, RING_GFX0, 1_000);
    rig.hw.stall_mes_reset_at = Some(rig.submit.mes_ring.vram_offset);
    let source = ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq: seq, entity, is_kernel: false };
    for expected in [Error::TimedOut, Error::Io] {
        let result = recover(
            &mut rig.recovery,
            &mut rig.hw,
            &mut rig.submit,
            &mut rig.sched,
            &mut rig.contexts,
            &mut rig.objects,
            &mut rig.ops,
            source,
            &mut |_| panic!("unsafe fence completion"),
        );
        assert_eq!(result, Err(expected));
        assert_no_adapter_reset(&rig);
    }
    assert_eq!(rig.recovery.failed_attempts, 1);
    assert!(!rig.recovery.device_lost && !rig.recovery.cpu_mappings_revoked);
    assert!(rig.sched.quarantined(RING_GFX0));
    assert_eq!(rig.sched.jobs_in_use(), 1);
    assert_eq!(rig.sched.next_deadline(), None);
    assert!(rig.sched.find_timed_out(&rig.submit, u64::MAX).is_none());
    assert_eq!(
        rig.sched
            .push(
                &mut rig.objects,
                entity,
                &JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 }),
                None,
                &mut [],
                0
            )
            .unwrap_err(),
        Error::Io
    );
    // Even stale writeback must not free a buffer on the wedged queue.
    let wb = rig.fence_vram_offset(RING_GFX0);
    write_vram32(&mut rig.hw, wb, seq).unwrap();
    rig.submit.gfx[0].fence.signaled(&mut rig.hw, seq).unwrap();
    let (_, _, copy) = rig.alloc_user_context(7101, HW_IP_DMA);
    let (_, seq) = rig.submit_user_job(copy, RING_SDMA0, 10_000);
    assert!(rig.sched.next_deadline().is_some());
    let wb = rig.fence_vram_offset(RING_SDMA0);
    write_vram32(&mut rig.hw, wb, seq).unwrap();
    rig.submit.ring_mut(RING_SDMA0).unwrap().fence.signaled(&mut rig.hw, seq).unwrap();
    assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |job| assert_eq!(job.error, None)), 1);
    assert_eq!(rig.sched.jobs_in_use(), 1);
    assert_eq!(rig.sched.next_deadline(), None);
}

// ---- RC08: coalescing and fatal RAS containment

#[test]
fn rc08_coalescing_and_fatal_ras_stop_without_reset() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx_id, _) = rig.alloc_user_context(8100, HW_IP_GFX);

    // Concurrent reset while in_progress returns Busy and coalesces.
    rig.recovery.in_progress = true;
    assert_eq!(
        recover(
            &mut rig.recovery,
            &mut rig.hw,
            &mut rig.submit,
            &mut rig.sched,
            &mut rig.contexts,
            &mut rig.objects,
            &mut rig.ops,
            ResetSource::Manual,
            &mut |_| {},
        ),
        Err(Error::Busy)
    );
    assert_eq!(rig.recovery.coalesced_requests, 1);
    rig.recovery.in_progress = false;

    // Uncorrectable hardware errors stop access without resetting the ASIC.
    let ras = RasFault { source: RasSource::RlcGcFed, client_id: 0x1e, src_id: 128, node_id: 0, data: 1 };
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::Ras(ras),
        &mut |_| {},
    );
    assert_eq!(outcome, Err(Error::NoDevice));
    assert!(rig.recovery.device_lost && rig.recovery.cpu_mappings_revoked);
    assert_eq!(rig.recovery.state, ResetState::DeviceLost);
    assert!(rig.ops.irq_in_reset);
    assert!(rig.ops.events.contains(&"hold_display"));
    assert!(rig.ops.events.contains(&"revoke_cpu"));
    assert_eq!(rig.contexts.query(file, ctx_id).unwrap().2, NO_RESET);
    assert_no_adapter_reset(&rig);
}

// ---- RC10: RING_TABLE completeness and CVE-2026-89812 MES fence realignment

#[test]
fn rc10_ring_table_covers_mes_and_kiq_and_cve_2026_89812_realignment() {
    let _guard = serial();
    assert_eq!(RING_TABLE.len(), NUM_RINGS as usize);
    assert!(RING_TABLE.iter().any(|entry| entry.id == RING_KIQ));
    assert!(RING_TABLE.iter().any(|entry| entry.id == RING_MES));

    let mut rig = TestRig::new();
    for ring_id in [RING_MES, RING_KIQ, RING_GFX0] {
        let ring = rig.submit.ring_mut(ring_id).unwrap();
        let _ = ring.fence.next_seq();
        let _ = ring.fence.next_seq();
    }

    let mes_seq_before = rig.submit.ring(RING_MES).unwrap().fence.sync_seq();
    let kiq_seq_before = rig.submit.ring(RING_KIQ).unwrap().fence.sync_seq();
    assert_eq!(mes_seq_before, 2);
    assert_eq!(kiq_seq_before, 2);

    assert!(rig.submit.realign_fences_after_reset(&mut rig.hw).unwrap() >= 5);
    // After ReInit, VRAM writeback for MES and KIQ must match sync_seq (CVE-2026-89812).
    let mes_wb_off = rig.fence_vram_offset(RING_MES);
    let kiq_wb_off = rig.fence_vram_offset(RING_KIQ);
    assert_eq!(read_vram32(&mut rig.hw, mes_wb_off).unwrap(), mes_seq_before);
    assert_eq!(read_vram32(&mut rig.hw, kiq_wb_off).unwrap(), kiq_seq_before);

    // First MES submission after Mode1 reset succeeds cleanly.
    rig.hw.mes_auto_ack = true;
    assert_eq!(mes11::health_check(&mut rig.hw, &mut rig.submit), Ok(()));
}

// ---- RC11: VRAM reset magic (full and partial loss) + INFO_VRAM_LOST_COUNTER

#[test]
fn rc11_vram_reset_magic_full_and_partial_loss() {
    let _guard = serial();
    let mut info_arg = [0u8; 32];
    info_arg[12..16].copy_from_slice(&INFO_VRAM_LOST_COUNTER.to_le_bytes());
    assert!(is_vram_lost_info(AmdgpuIoctl::Info, &info_arg));

    let mut hw = MockHw::new();
    let mut magic = VramResetMagic::EMPTY;
    let offset = magic.init(&mut hw).unwrap();
    assert!(!magic.check_and_rewrite(&mut hw).unwrap());

    // Partial corruption: flip just one sentinel word at +2048.
    write_vram64(&mut hw, offset + 2048, 0x1122_3344_5566_7788).unwrap();
    assert!(magic.check_and_rewrite(&mut hw).unwrap());
    assert!(!magic.check_and_rewrite(&mut hw).unwrap());
}

#[test]
fn unscoped_requests_cannot_reset_the_adapter_or_cancel_work() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx, entity) = rig.alloc_user_context(121, HW_IP_GFX);
    let _ = rig.submit_user_job(entity, RING_GFX0, 200);
    for source in [
        ResetSource::Manual,
        ResetSource::Resume,
        ResetSource::UserQueue { queue_id: 9, owner_pid: 121 },
        ResetSource::KfdQueue { doorbell: 8, owner_pid: 121 },
    ] {
        rig.ops.gates.mes_sched_version = None;
        let result = recover(
            &mut rig.recovery,
            &mut rig.hw,
            &mut rig.submit,
            &mut rig.sched,
            &mut rig.contexts,
            &mut rig.objects,
            &mut rig.ops,
            source,
            &mut |_| panic!("unexpected cancellation"),
        );
        assert_eq!(result, Err(Error::NotSupported));
        assert!(!rig.sched.quarantined(RING_GFX0));
        assert_eq!(rig.sched.jobs_in_use(), 1);
        assert!(rig.ops.wedged.is_empty());
        assert!(!rig.recovery.cpu_mappings_revoked && !rig.recovery.device_lost);
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
        assert_no_adapter_reset(&rig);
    }
    let mut text = String::new();
    write_report(&mut text, &rig.recovery, &rig.sched.timeouts, &rig.contexts.counters).unwrap();
    assert!(text.contains("full_resets=0"));
}

#[test]
fn rc17_reserve_exhaustion_does_not_revoke_the_desktop() {
    let _guard = serial();
    let mut rig = TestRig::new();

    let before_avail = rig.ops.pool.available();
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::VideoTimeout { kind: VideoRingKind::Vcn, instance: 0, entity: None },
        &mut |_| {},
    )
    .unwrap();
    assert!(matches!(outcome, ResetOutcome::QueueReset { .. }));

    // Only the pages actually passed to devcoredump leave the pool.
    let used = rig.ops.coredump_bytes.len().div_ceil(4096);
    assert!((1..COREDUMP_BUDGET_PAGES).contains(&used));
    assert_eq!(rig.ops.pool.available(), before_avail - used as u64);
    assert_eq!(rig.ops.pool.stats().budgets[ReserveUse::Coredump.index()].held, 0);
    assert_eq!(rig.ops.pool.stats().budgets[ReserveUse::Recovery.index()].held, 0);

    // Exhaust the Recovery sub-budget completely; the rest of the device remains usable.
    let rec_quota = rig.ops.pool.stats().budgets[ReserveUse::Recovery.index()].quota as usize;
    let mut drained = vec![0u64; rec_quota];
    let hold = rig.ops.pool.take(ReserveUse::Recovery, &mut drained).unwrap();

    let err = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::VideoTimeout { kind: VideoRingKind::Vcn, instance: 0, entity: None },
        &mut |_| {},
    );
    assert_eq!(err, Err(Error::OutOfMemory));
    assert!(!rig.recovery.device_lost);
    assert_no_adapter_reset(&rig);

    rig.ops.pool.give(hold, &drained).unwrap();
    assert_eq!(owners::next_leak(0), None);
}

// ---- RC16: the user_queue parameter, resolved as gfx_v11_0 and sdma_v6_0 do

#[test]
fn rc16_user_queue_parameter_defaults_off_and_follows_the_firmware_minimums() {
    use slate_xtx::firmware::catalog::FirmwareVersions;
    use slate_xtx::recovery::userq::{UserQueueParam, UserQueuePolicy};

    // The reference card's firmware: too old for gfx/compute user queues, new enough
    // for SDMA ones.
    let installed =
        FirmwareVersions { me: 2470, pfp: 2640, mec: 2680, mes: 0x86, sdma: 27, ..FirmwareVersions::default() };
    let current =
        FirmwareVersions { me: 3090, pfp: 3190, mec: 3450, mes: 147, sdma: 27, ..FirmwareVersions::default() };

    for value in [UserQueueParam::DEFAULT, 0, 7, -5] {
        let policy = UserQueuePolicy::new(UserQueueParam::from_param(value), &current);
        assert!(!policy.any(), "user_queue={value} keeps user queues off");
        assert!(!policy.kernel_queues_off_requested);
    }
    assert_eq!(UserQueueParam::from_param(-1), UserQueueParam::Auto);

    let on = UserQueuePolicy::new(UserQueueParam::from_param(1), &installed);
    assert!(!on.gfx_compute && on.sdma, "only SDMA user queues pass on the installed firmware");
    let on = UserQueuePolicy::new(UserQueueParam::from_param(1), &current);
    assert!(on.gfx_compute && on.sdma && !on.kernel_queues_off_requested);
    let no_kq = UserQueuePolicy::new(UserQueueParam::from_param(2), &current);
    assert!(no_kq.kernel_queues_off_requested);

    let mut recovery = RecoveryState::EMPTY;
    let mut report = String::new();
    write_report(&mut report, &recovery, &TimeoutConfig::DEFAULT, &TestRig::new().contexts.counters).unwrap();
    assert!(report.contains("user_queue: Auto gfx_compute=false sdma=false"), "{report}");
    recovery.user_queues = on;
    recovery.reset();
    assert_eq!(recovery.user_queues, UserQueuePolicy::DEFAULT);
}

#[test]
fn pm4_fault_trace_skips_payload_and_bounds_reads() {
    use slate_xtx::recovery::coredump::{inspect_pm4, PacketWalk::*};
    let packets = [0xc0023f00, 0, 0, 0, 0xffff1000, 0x80000000];
    let mut reads = Vec::new();
    assert_eq!(
        inspect_pm4(6, |i| {
            reads.push(i);
            Ok(packets[i as usize])
        }),
        Ok(Complete(3))
    );
    assert_eq!(reads, [0, 4, 5]);
    assert_eq!(inspect_pm4(1, |_| Ok(0)), Ok(UnexpectedType { dw: 0, kind: 0 }));
    assert_eq!(inspect_pm4(3, |_| Ok(packets[0])), Ok(Truncated { dw: 0, opcode: 0x3f, words: 4 }));
    assert_eq!(inspect_pm4(256, |_| Ok(0xffff1000)), Ok(Complete(256)));
    assert_eq!(inspect_pm4(u32::MAX, |_| Ok(0xffff1000)), Ok(Limit(256)));
    assert_eq!(inspect_pm4(4, |_| Err(Error::NoEntry)), Err(Error::NoEntry));
}

#[test]
fn fast_clients_can_resume_without_a_cooldown() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let (file, ctx, entity) = rig.alloc_user_context(204, HW_IP_GFX);
    // More than the old 60-frame allowance can retire in under a second.
    for (pass, completions) in [0, 175].into_iter().enumerate() {
        let wb = rig.fence_vram_offset(RING_GFX0);
        for _ in 0..completions {
            rig.ops.clock_ms += 1;
            let (_, seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
            write_vram32(&mut rig.hw, wb, seq).unwrap();
            rig.submit.gfx[0].fence.signaled(&mut rig.hw, seq).unwrap();
            assert_eq!(rig.sched.retire(&rig.submit, &mut rig.objects, &mut |_| {}), 1);
        }
        let (slot, hw_seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
        rig.ops.clock_ms += 2000;
        reset_gfx(&mut rig, ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity, is_kernel: false });
        assert_eq!(rig.contexts.query(file, ctx).unwrap().1, pass as u32 + 1);
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
    }
}

#[test]
fn gfx_trace_only_accepts_a_bounded_indirect_buffer() {
    use slate_xtx::recovery::coredump::leading_indirect_buffer;
    let header = 0xc0023f00;
    assert_eq!(leading_indirect_buffer([header, 0x00197000, 0xffff8001, 0x04000038]), Some((0x800100197000, 56)));
    assert_eq!(leading_indirect_buffer([0xc0013f00, 0x1000, 0, 56]), None);
    assert_eq!(leading_indirect_buffer([header, 0x1002, 0, 56]), None);
    assert_eq!(leading_indirect_buffer([header, 0x1000, 0, 0x04000000]), None);
    assert_eq!(leading_indirect_buffer([header, 0xfffffffc, 0xffff, 2]), None);
}

#[test]
fn fence_poll_ignores_writeback_beyond_submitted_work() {
    let _guard = serial();
    let mut rig = TestRig::new();
    let wb = rig.fence_vram_offset(RING_GFX0);
    let fence = &mut rig.submit.gfx[0].fence;
    let seq = fence.next_seq();
    write_vram32(&mut rig.hw, wb, seq.wrapping_add(1)).unwrap();
    assert!(!fence.signaled(&mut rig.hw, seq).unwrap());
    write_vram32(&mut rig.hw, wb, seq).unwrap();
    assert!(fence.signaled(&mut rig.hw, seq).unwrap());
}

#[test]
fn late_gfx_release_with_pending_reset_cannot_reuse_the_ring() {
    use slate_xtx::ip::gfx11::Gfx11;
    use slate_xtx::regs::gc_11_0_0 as gc;
    let _guard = serial();
    let mut rig = TestRig::new();
    rig.hw.gfx_deactivates = false;
    rig.hw.release_on_exit = true;
    rig.hw.keep_reset_pending = true;
    rig.hw.write(gc::CP_GFX_HQD_ACTIVE, 1).unwrap();
    let old = rig.submit.gfx[0].wptr;
    assert_eq!(Gfx11::reset_kgq(&mut rig.hw, &mut rig.submit, 5, true, |_| {}), Err(Error::TimedOut));
    assert_eq!(rig.hw.read(gc::CP_VMID_RESET), Ok(0x10020));
    assert_eq!(rig.submit.mes_ring.wptr, 0);
    assert_eq!(rig.submit.gfx[0].wptr, old);
    assert!(!rig.submit.is_ready(RING_GFX0));
}

#[test]
fn last_resort_kill_targets_only_runaway_or_unrecoverable_non_desktop_processes() {
    use slate_xtx::recovery::ladder::{CONTEXT_BLOCK_HANGS, PROCESS_KILL_HANGS, RAPID_HANG_WINDOW_MS};
    let _guard = serial();
    let mut rig = TestRig::new();
    let (mut file, mut ctx, mut entity) = rig.alloc_user_context(4242, HW_IP_GFX);
    rig.ops.killable_pids.push(4242);

    // Spaced-out hangs beyond the rapid window never trigger last-resort termination.
    for _ in 0..4 {
        rig.ops.clock_ms += RAPID_HANG_WINDOW_MS + 1_000;
        let (slot, hw_seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
        reset_gfx(&mut rig, ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity, is_kernel: false });
        assert!(rig.ops.killed_pids.is_empty());
        assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
    }

    // Short bursts of recoverable hangs (e.g. 4 hangs on WebKitWebProcess) must NOT
    // SIGKILL the process; only a sustained runaway up to PROCESS_KILL_HANGS (12) does.
    const { assert!(PROCESS_KILL_HANGS >= 12) };
    rig.ops.clock_ms += RAPID_HANG_WINDOW_MS + 1_000;
    for pass in 1..=PROCESS_KILL_HANGS {
        rig.ops.clock_ms += 2_000;
        let (slot, hw_seq) = rig.submit_user_job(entity, RING_GFX0, rig.ops.clock_ms);
        reset_gfx(&mut rig, ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity, is_kernel: false });
        if pass < CONTEXT_BLOCK_HANGS {
            assert!(rig.ops.killed_pids.is_empty());
            assert_eq!(rig.contexts.check_submit(file, ctx), Ok(()));
        } else if pass < PROCESS_KILL_HANGS {
            // The context is gone, yet the program lives and may open another.
            assert!(rig.ops.killed_pids.is_empty());
            assert_eq!(rig.contexts.check_submit(file, ctx), Err(Error::Canceled));
            (file, ctx, entity) = rig.alloc_user_context(4242, HW_IP_GFX);
        } else {
            assert_eq!(rig.ops.killed_pids, [4242]);
            assert_eq!(rig.recovery.killed_processes, 1);
            assert_eq!(rig.contexts.check_submit(file, ctx), Err(Error::Canceled));
        }
    }

    // A failed queue reset triggers last-resort termination for an unrecoverable client.
    let (_, _, wedged_entity) = rig.alloc_user_context(9001, HW_IP_GFX);
    rig.ops.killable_pids.push(9001);
    rig.hw.mes_auto_ack = false;
    let (slot, hw_seq) = rig.submit_user_job(wedged_entity, RING_GFX0, rig.ops.clock_ms);
    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity: wedged_entity, is_kernel: false },
        &mut |_| {},
    );
    assert!(outcome.is_err());
    assert_eq!(rig.ops.killed_pids, [4242, 9001]);
    assert_eq!(rig.recovery.killed_processes, 2);
}

#[test]
fn malformed_type1_pm4_header_on_gfx_timeout_uses_direct_reset_and_blocks_context() {
    use slate_xtx::recovery::coredump::GfxIbSnapshot;
    use slate_xtx::regs::gc_11_0_0 as gc;
    use slate_xtx::submit::sched::VmBinding;

    let _guard = serial();
    let mut rig = TestRig::new();
    let (app, app_ctx, guilty) = rig.alloc_user_context(75059, HW_IP_GFX);
    let (desktop, desktop_ctx, shell) = rig.alloc_user_context(1000, HW_IP_GFX);

    let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 56, flags: 0 });
    let vm = VmBinding { vm_id: 75059, pd_address: VRAM_BASE + 0x8000, generation: 1 };
    rig.sched.push(&mut rig.objects, guilty, &desc, Some(vm), &mut [], 0).unwrap();
    let shell_vm = VmBinding { vm_id: 1000, pd_address: VRAM_BASE + 0xc000, generation: 1 };
    rig.sched.push(&mut rig.objects, shell, &desc, Some(shell_vm), &mut [], 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 100).unwrap();
    let job = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();

    // Type 1 PM4 word (0x7c8fc000) wedges PFP without firing SRC_CP_BAD_OPCODE (job.guilty == false),
    // and firmware MES OP_RESET would stall if called.
    rig.hw.stall_mes_reset_at = Some(rig.submit.mes_ring.vram_offset);
    rig.hw.write(gc::CP_GFX_HQD_ACTIVE, 1).unwrap();
    rig.hw.write(gc::GRBM_GFX_INDEX, 0xe000_0000).unwrap();
    rig.hw.scratch_replies = [0xBEEF_CAFE].into();
    let mqd = rig.hw.reserve_vram(4096, 4096).unwrap();
    rig.submit.gfx[0].mqd_vram = mqd;
    rig.submit.gfx[0].mqd_gpu_addr = VRAM_BASE + mqd;

    let snapshot = GfxIbSnapshot {
        base: 0x8001_0006_a000,
        raw_size: 0,
        pfp_headers: [0x7c8fc000, 0xc0023f00, 0xc0023f00, 0xc0009000, 0, 0, 0, 0],
        me_headers: [0x7c8fc000, 0xc0023f00, 0xc00f1000, 0xc0023f00, 0, 0, 0, 0],
    };
    assert!(snapshot.has_invalid_pm4_header());
    rig.recovery.coredump.gfx_headers = Some(snapshot);

    let outcome = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout {
            ring: RING_GFX0,
            slot: job.slot,
            hw_seq: job.hw_seq,
            entity: guilty,
            is_kernel: false,
        },
        &mut |_| {},
    );
    assert_eq!(outcome, Ok(ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 1 }));
    assert!(!rig.sched.quarantined(RING_GFX0));
    assert_eq!(rig.contexts.check_submit(app, app_ctx), Err(Error::Canceled));
    assert_eq!(rig.contexts.check_submit(desktop, desktop_ctx), Ok(()));
}

#[test]
fn quarantined_ring_fails_unrun_and_dependent_idle_entities_without_advancing_inflight() {
    use slate_xtx::submit::sched::Dependency;

    let _guard = serial();
    let mut rig = TestRig::new();
    let (_, _, gfx_stuck) = rig.alloc_user_context(50, HW_IP_GFX);
    let (_, _, gfx_second) = rig.alloc_user_context(51, HW_IP_GFX);
    let (_, _, gfx_idle_queued) = rig.alloc_user_context(52, HW_IP_GFX);
    let (_, _, compute_waiter) = rig.alloc_user_context(53, HW_IP_COMPUTE);

    // Fill both hardware slots on RING_GFX0 so subsequent jobs stay queued.
    let desc = JobDesc::direct(IbRef { gpu_address: VRAM_BASE + 0x4000, length_dw: 4, flags: 0 });
    let inflight1 = rig.sched.push(&mut rig.objects, gfx_stuck, &desc, None, &mut [], 0).unwrap();
    let inflight2 = rig.sched.push(&mut rig.objects, gfx_second, &desc, None, &mut [], 0).unwrap();
    rig.sched.run_at(&mut rig.hw, &mut rig.submit, &mut rig.objects, 1_000).unwrap();

    // Queue a job on an idle GFX entity and a cross-ring Compute job waiting on inflight1.
    let unrun_gfx = rig.sched.push(&mut rig.objects, gfx_idle_queued, &desc, None, &mut [], 0).unwrap();
    let mut deps = [Some(Dependency::Job(inflight1))];
    let unrun_compute = rig.sched.push(&mut rig.objects, compute_waiter, &desc, None, &mut deps, 0).unwrap();

    // Force RING_GFX0 quarantine (unacknowledged MES reset).
    rig.hw.stall_mes_reset_at = Some(rig.submit.mes_ring.vram_offset);
    let head = rig.sched.oldest_inflight(&rig.submit, RING_GFX0).unwrap();
    let mut finished = Vec::new();
    let result = recover(
        &mut rig.recovery,
        &mut rig.hw,
        &mut rig.submit,
        &mut rig.sched,
        &mut rig.contexts,
        &mut rig.objects,
        &mut rig.ops,
        ResetSource::JobTimeout {
            ring: RING_GFX0,
            slot: head.slot,
            hw_seq: head.hw_seq,
            entity: head.entity,
            is_kernel: false,
        },
        &mut |done| finished.push((done.fence, done.error)),
    );
    assert_eq!(result, Err(Error::TimedOut));
    assert!(rig.sched.quarantined(RING_GFX0));

    // In-flight hardware jobs on RING_GFX0 must stay unsignaled so DMA buffers stay pinned.
    assert!(!rig.sched.is_signaled(&inflight1));
    assert!(!rig.sched.is_signaled(&inflight2));

    // Both idle entities' unrun jobs fail immediately with Error::Io, waking fence waiters.
    assert!(rig.sched.is_signaled(&unrun_gfx));
    assert!(rig.sched.is_signaled(&unrun_compute));
    assert!(finished.contains(&(unrun_gfx, Some(Error::Io))));
    assert!(finished.contains(&(unrun_compute, Some(Error::Io))));

    // The healthy Compute entity still accepts independent compute work.
    let fresh_compute = rig.sched.push(&mut rig.objects, compute_waiter, &desc, None, &mut [], 0).unwrap();
    assert!(!rig.sched.is_signaled(&fresh_compute));
}

#[test]
fn rc03_gfx_queue_reset_invalidates_innocent_preambles_and_emits_clear_state() {
    use slate_xtx::ip::pm4::{packet3, CLEAR_STATE};

    let _guard = serial();
    let mut rig = TestRig::new();
    let (guilty_file, guilty_ctx, guilty_entity) = rig.alloc_user_context(60, HW_IP_GFX);
    let (desktop_file, desktop_ctx, _desktop_entity) = rig.alloc_user_context(61, HW_IP_GFX);

    // Mark both contexts as having already presented their initial preamble IB.
    assert!(rig.contexts.first_preamble(guilty_file, guilty_ctx));
    assert!(!rig.contexts.first_preamble(guilty_file, guilty_ctx));
    assert!(rig.contexts.first_preamble(desktop_file, desktop_ctx));
    assert!(!rig.contexts.first_preamble(desktop_file, desktop_ctx));

    let (slot, hw_seq) = rig.submit_user_job(guilty_entity, RING_GFX0, rig.ops.clock_ms);
    let wptr_before = rig.submit.gfx[0].wptr;
    let source = ResetSource::JobTimeout { ring: RING_GFX0, slot, hw_seq, entity: guilty_entity, is_kernel: false };
    reset_gfx(&mut rig, source);

    // Innocent desktop context must be forced to re-emit its preamble IB after RING_GFX0 reset.
    assert!(
        rig.contexts.first_preamble(desktop_file, desktop_ctx),
        "innocent GFX context must re-emit its preamble IB after RING_GFX0 queue reset"
    );

    // Verify CLEAR_STATE (cp_gfx_start) was emitted onto RING_GFX0 during the reset.
    let ring = &rig.submit.gfx[0];
    let wptr_after = ring.wptr;
    assert!(wptr_after > wptr_before);
    let clear_state_hdr = packet3(CLEAR_STATE, 0);
    let mut saw_clear_state = false;
    for dw in wptr_before..wptr_after {
        let idx = (dw as u32 & ring.buf_mask) as u64;
        if read_vram32(&mut rig.hw, ring.vram_offset + idx * 4).unwrap() == clear_state_hdr {
            saw_clear_state = true;
            break;
        }
    }
    assert!(saw_clear_state, "RING_GFX0 queue reset must emit CLEAR_STATE before resuming submissions");
}
