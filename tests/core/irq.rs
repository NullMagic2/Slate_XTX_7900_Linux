//! Module: tests::core::irq
//! Purpose: unit tests for M08 interrupts and faults (IQ01-IQ06): primary, ring 1 and
//! 16 KiB soft ring, overflow storm recovery, ring-reset guard, CP error fault recovery
//! queueing, VM retry-fault soft-ring delegation, thermal/SMU alerts and fatal RAS IRQs.
//! Created: 2026-12-09
//! Architecture: drives ip::ih6 and submit::irq against an in-memory hardware/VRAM
//! double without real hardware; selected with test.sh core:unit irq.

#[path = "support/discovery_image.rs"]
mod discovery_image;

use std::collections::HashMap;

use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::device::ip::{IpBlock, LifecycleHooks};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::gfx11::{
    IH_CLIENT_GRBM_CP, SRC_CP_BAD_OPCODE, SRC_CP_EOP, SRC_CP_PRIV_INSTR_FAULT, SRC_CP_PRIV_REG_FAULT,
};
use slate_xtx::ip::ih6::{
    decode_iv, encode_iv, Ih6, IhContext, IhRingId, IvEntry, IH_RING_SIZE, IH_SW_RING_SIZE, IV_BYTES,
    RETRY_CAM_DOORBELL,
};
use slate_xtx::ip::pptable13::{self, ThermalFields, POWERPLAY_TABLE_BYTES};
use slate_xtx::ip::smu13::{
    self, SmuIrqEvent, SmuIrqState, CONTEXT_AC, CONTEXT_DC, CONTEXT_FAN_ABNORMAL, CONTEXT_FAN_RECOVERY,
    CONTEXT_THERMAL_THROTTLING, IH_CLIENT_MP1, IH_CLIENT_ROM_SMUIO, IH_CLIENT_THM, SRC_MP1_TO_DRIVER, SRC_SMUIO_GPIO19,
    SRC_THM_DIG_THERM_H2L, SRC_THM_DIG_THERM_L2H,
};
use slate_xtx::ip::thermal13::{self, ThermalRange};
use slate_xtx::ip::vmhub::{GFXHUB_REGS, MMHUB_REGS};
use slate_xtx::ip::Hardware;
use slate_xtx::owners::objects::{CallbackFn, ObjectBridge};
use slate_xtx::owners::{OwnerKind, ReleaseFn};
use slate_xtx::regs::mp1_13_0_0;
use slate_xtx::regs::mp1_ih_13_0_2 as mp1;
use slate_xtx::regs::osssys_6_0_0 as oss;
use slate_xtx::regs::thm_13_0_2 as thm;
use slate_xtx::regs::{resolve, Reg};
use slate_xtx::submit::irq::{
    dispatch, dispatch_from_ring, FaultKind, IrqOutcome, IrqStats, RasSource, FAULT_SOURCE_DATA_RETRY,
    FAULT_SOURCE_DATA_WRITE, IH_CLIENT_DF, IH_CLIENT_GFX, IH_CLIENT_IH, IH_CLIENT_RLC, IH_CLIENT_VMC, SRC_DF_ECC,
    SRC_RLC_GC_FED, SRC_SDMA_TRAP, SRC_VM_FAULT,
};
use slate_xtx::submit::ring::{RingPlace, DEFAULT_HW_SUBMISSION};
use slate_xtx::submit::state::{SubmitState, RING_GFX0, RING_SDMA0};
use slate_xtx::submit::wb::Writeback;
use slate_xtx::submit::{write_vram32, GpuMemory};

const TABLE_VERSION: u16 = 3;
const VRAM_BASE: u64 = 0x8000_0000;
const DUMMY_PAGE_BUS: u64 = 0x1000_0000;

fn reference_map() -> IpMap {
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), TABLE_VERSION, &[]);
    let mut map = IpMap::new();
    parse(&image, &mut map).unwrap();
    map
}

struct MockHw {
    map: IpMap,
    regs: HashMap<u32, u32>,
    vram: Vec<u8>,
    next_vram: u64,
    writes: Vec<(u64, usize)>,
    wb: Writeback,
    doorbells: Vec<(u32, u64)>,
    /// SMU mailbox double: messages with their parameters, the driver table address
    /// PMFW was given, and the combo pptable it copies there on TransferTableSmu2Dram.
    smu_messages: Vec<(u32, u32)>,
    smu_param: u32,
    driver_table: u64,
    combo_pptable: Option<Vec<u8>>,
}

impl MockHw {
    fn new() -> MockHw {
        let mut hw = MockHw {
            map: reference_map(),
            regs: HashMap::new(),
            vram: vec![0u8; 4 * 1024 * 1024],
            next_vram: 0x10000,
            writes: Vec::new(),
            wb: Writeback::EMPTY,
            doorbells: Vec::new(),
            smu_messages: Vec::new(),
            smu_param: 0,
            driver_table: 0,
            combo_pptable: None,
        };
        hw.wb = Writeback::init(&mut hw).unwrap();
        // PMFW is up and idle: its last response was OK.
        let response = resolve(&hw.map, mp1_13_0_0::MP1_SMN_C2PMSG_90, 0).unwrap();
        hw.regs.insert(response, 1);
        hw
    }

    fn write_iv_to_ring(&mut self, base: u64, wptr: u32, entry: &IvEntry) {
        let dw = encode_iv(entry);
        let mut bytes = [0u8; IV_BYTES as usize];
        for (index, word) in dw.iter().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        self.write_vram(base + wptr as u64, &bytes).unwrap();
    }
}

impl MockHw {
    fn at(&self, reg: Reg) -> u32 {
        resolve(&self.map, reg, 0).unwrap()
    }

    fn reg(&self, reg: Reg) -> u32 {
        *self.regs.get(&self.at(reg)).unwrap_or(&0)
    }

    fn set_reg(&mut self, reg: Reg, value: u32) {
        let dword = self.at(reg);
        self.regs.insert(dword, value);
    }
}

impl MockHw {
    /// PMFW answering one mailbox message: OK in C2PMSG_90, and the side effects of the
    /// driver-table messages.
    fn smu_message(&mut self, message: u32) {
        let param = self.smu_param;
        self.smu_messages.push((message, param));

        match message {
            pptable13::MSG_SET_DRIVER_DRAM_ADDR_HIGH => {
                self.driver_table = (self.driver_table & 0xffff_ffff) | ((param as u64) << 32)
            }
            pptable13::MSG_SET_DRIVER_DRAM_ADDR_LOW => {
                self.driver_table = (self.driver_table & !0xffff_ffff) | param as u64
            }
            pptable13::MSG_TRANSFER_TABLE_SMU2DRAM => {
                if let Some(table) = self.combo_pptable.clone() {
                    let offset = self.driver_table - VRAM_BASE;
                    self.write_vram(offset, &table).unwrap();
                }
            }
            _ => {}
        }

        let response = resolve(&self.map, mp1_13_0_0::MP1_SMN_C2PMSG_90, 0).unwrap();
        self.regs.insert(response, 1);
    }
}

impl LifecycleHooks for MockHw {}

impl Hardware for MockHw {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        Ok(*self.regs.get(&dword).unwrap_or(&0))
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        self.regs.insert(dword, value);

        if dword == resolve(&self.map, mp1_13_0_0::MP1_SMN_C2PMSG_82, 0).unwrap() {
            self.smu_param = value;
        }
        if dword == resolve(&self.map, mp1_13_0_0::MP1_SMN_C2PMSG_66, 0).unwrap() {
            self.smu_message(value);
        }
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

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
        self.writes.push((offset, bytes.len()));
        let start = offset as usize;
        self.vram[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        let start = offset as usize;
        bytes.copy_from_slice(&self.vram[start..start + bytes.len()]);
        Ok(())
    }

    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.vram_fill64(offset, value, count)
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        VRAM_BASE + offset
    }

    fn write_doorbell32(&mut self, index: u32, value: u32) -> Result<()> {
        self.doorbells.push((index, value as u64));
        Ok(())
    }

    fn write_doorbell64(&mut self, index: u32, value: u64) -> Result<()> {
        self.doorbells.push((index, value));
        Ok(())
    }
}

impl IhContext for MockHw {
    fn writeback(&mut self) -> &mut Writeback {
        &mut self.wb
    }

    fn dummy_page_bus(&self) -> u64 {
        DUMMY_PAGE_BUS
    }

    fn set_bus_master(&mut self) -> Result<()> {
        Ok(())
    }

    fn msi_enabled(&self) -> bool {
        true
    }

    fn gating_flags(&self) -> (u64, u32) {
        (0, 0)
    }
}

struct NoopObjects;

fn noop_release(_kind: OwnerKind, _handle: u64) {}

impl ObjectBridge for NoopObjects {
    fn request_firmware(&mut self, _name: &[u8]) -> Result<(u64, u64)> {
        Err(Error::NoDevice)
    }
    fn copy_firmware(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Err(Error::NoDevice)
    }
    fn alloc_dma_buffer(&mut self, _size: u64) -> Result<(u64, u64)> {
        Err(Error::NoDevice)
    }
    fn write_dma_buffer(&mut self, _handle: u64, _offset: u64, _source: &[u8]) -> Result<()> {
        Err(Error::NoDevice)
    }
    fn read_dma_buffer(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Err(Error::NoDevice)
    }
    fn alloc_dma_page(&mut self) -> Result<(u64, u64)> {
        Err(Error::NoDevice)
    }
    fn alloc_irq_vectors(&mut self, _minimum: u32, _maximum: u32) -> Result<(u64, u32)> {
        Err(Error::NoDevice)
    }
    fn request_irq(&mut self, _vectors: u64, _index: u32, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn create_work(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn queue_work(&mut self, _handle: u64) -> bool {
        false
    }
    fn create_timer(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn arm_timer(&mut self, _handle: u64, _delay_ns: u64) {}
    fn cancel_timer(&mut self, _handle: u64) -> bool {
        false
    }
    fn alloc_fence_context(&mut self) -> u64 {
        1
    }
    fn create_fence(&mut self, _context: u64, _seqno: u64) -> Result<u64> {
        Ok(1)
    }
    fn signal_fence(&mut self, _handle: u64, _error: i32) {}
    fn fence_signaled(&mut self, _handle: u64) -> bool {
        false
    }
    fn create_buffer_object(&mut self, _drm: u64, _size: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn release_fn(&self) -> ReleaseFn {
        noop_release
    }
}

fn setup_ih() -> (MockHw, Ih6) {
    let mut hw = MockHw::new();
    let mut ih = Ih6::EMPTY;
    ih.sw_init(&mut hw).unwrap();
    ih.hw_init(&mut hw).unwrap();
    assert_eq!(ih.ih.ring_size, IH_RING_SIZE);
    assert_eq!(ih.ih1.ring_size, IH_RING_SIZE);
    assert_eq!(ih.soft.ring_size, IH_SW_RING_SIZE);
    assert!(ih.soft.enabled);
    (hw, ih)
}

#[test]
fn iq01_iv_roundtrip_and_soft_ring_write_drain_and_full_overflow() {
    let (mut hw, mut ih) = setup_ih();

    let sample = IvEntry {
        client_id: IH_CLIENT_GFX,
        src_id: SRC_VM_FAULT,
        ring_id: 2,
        vmid: 5,
        vmid_src: 1,
        timestamp: 0x1234_5678_9abc,
        timestamp_src: 1,
        pasid: 0x0456,
        node_id: 0x22,
        src_data: [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888],
    };
    assert_eq!(decode_iv(&encode_iv(&sample)), sample);

    // Fill the 16 KiB soft ring to its maximum capacity (511 entries: 1 slot sentinel).
    let max_entries = (IH_SW_RING_SIZE / IV_BYTES) - 1;
    for index in 0..max_entries {
        let mut entry = sample;
        entry.src_data[0] = index;
        assert!(ih.write_soft(&mut hw, &entry).unwrap());
    }
    // One more must not overwrite unread entries and must bump soft.overflows.
    assert!(!ih.write_soft(&mut hw, &sample).unwrap());
    assert_eq!(ih.soft.overflows, 1);
    assert!(ih.has_soft_pending(&mut hw).unwrap());

    let mut seen = Vec::new();
    let handled = ih
        .process(&mut hw, IhRingId::Soft, &mut |_, ring, entry| {
            assert_eq!(ring, IhRingId::Soft);
            seen.push(entry.src_data[0]);
        })
        .unwrap();
    assert_eq!(handled, max_entries);
    assert_eq!(seen.len(), max_entries as usize);
    assert_eq!(seen[0], 0);
    assert_eq!(seen[seen.len() - 1], max_entries - 1);
    assert!(!ih.has_soft_pending(&mut hw).unwrap());
}

#[test]
fn iq01_primary_overflow_storm_recovers_and_in_reset_ignores_vectors() {
    let (mut hw, mut ih) = setup_ih();
    let wptr_reg = resolve(hw.ip_map(), oss::IH_RB_WPTR, 0).unwrap();
    let overflow_bit = oss::ih_rb_wptr::RB_OVERFLOW.mask;

    // Simulate primary ring overflow at wptr = 64 with valid vector at 96..128.
    let wptr_val = 2 * IV_BYTES;
    write_vram32(&mut hw, ih.ih.wptr_vram, wptr_val | overflow_bit).unwrap();
    hw.write_dword(wptr_reg, wptr_val | overflow_bit).unwrap();

    // Place a fence vector at the recovered oldest entry right after wptr.
    let recovered_entry = IvEntry { client_id: IH_CLIENT_GRBM_CP, src_id: SRC_CP_EOP, ..IvEntry::default() };
    let start_pos = (wptr_val + IV_BYTES) & ih.ih.ptr_mask;
    hw.write_iv_to_ring(ih.ih.vram_offset, start_pos, &recovered_entry);
    // Advance wptr past start_pos after clearing overflow to simulate a subsequent fence.
    let after_wptr = (start_pos + IV_BYTES) & ih.ih.ptr_mask;

    let first_wptr = ih.get_wptr(&mut hw, IhRingId::Primary).unwrap();
    assert_eq!(first_wptr, wptr_val);
    assert_eq!(ih.ih.overflows, 1);
    assert_eq!(ih.ih.rptr, start_pos);

    write_vram32(&mut hw, ih.ih.wptr_vram, after_wptr).unwrap();
    let mut got = 0u32;
    let count = ih
        .process(&mut hw, IhRingId::Primary, &mut |_, _, entry| {
            assert_eq!(entry.src_id, SRC_CP_EOP);
            got += 1;
        })
        .unwrap();
    assert_eq!(count, 1);
    assert_eq!(got, 1);

    // During reset, process returns 0 without reading vectors or mutating rptr.
    ih.in_reset = true;
    write_vram32(&mut hw, ih.ih.wptr_vram, (after_wptr + IV_BYTES) & ih.ih.ptr_mask).unwrap();
    assert_eq!(ih.process(&mut hw, IhRingId::Primary, &mut |_, _, _| panic!("must ignore during reset")).unwrap(), 0);
}

#[test]
fn gfx_commit_copies_each_contiguous_span_once_before_the_doorbell() {
    let mut hw = MockHw::new();
    let mut submit = SubmitState::EMPTY;
    submit.wb = Writeback::init(&mut hw).unwrap();
    let ring = &mut submit.gfx[0];
    let place = RingPlace { me: 0, pipe: 0, queue: 0, instance: 0, doorbell_index: Some(10) };
    ring.init(&mut hw, &mut submit.wb, "gfx0", place, DEFAULT_HW_SUBMISSION).unwrap();
    let words: Vec<u32> = (0..512).map(|i| 0x1122_3300 + i).collect();
    for start in [0, ring.buf_mask + 1 - 256] {
        hw.writes.clear();
        ring.wptr = u64::from(start);
        ring.alloc(512).unwrap();
        ring.write_all(&words);
        ring.commit(&mut hw).unwrap();
        let offset = ring.vram_offset;
        let mut expected =
            if start == 0 { vec![(offset, 2048)] } else { vec![(offset + u64::from(start) * 4, 1024), (offset, 1024)] };
        expected.push((ring.wptr_vram, 8));
        assert_eq!(hw.writes, expected);
        assert_eq!(hw.doorbells.last(), Some(&(10, u64::from(start) + 512)));
        for (i, word) in words.iter().enumerate() {
            let pos = offset as usize + ((start as usize + i) & ring.buf_mask as usize) * 4;
            assert_eq!(&hw.vram[pos..pos + 4], &word.to_le_bytes());
        }
    }
}

#[test]
fn iq02_eop_and_sdma_trap_route_to_rings_and_ignore_resetting_ring() {
    let mut hw = MockHw::new();
    let mut submit = SubmitState::EMPTY;
    submit.wb = Writeback::init(&mut hw).unwrap();
    submit.gfx[0]
        .init(
            &mut hw,
            &mut submit.wb,
            "gfx0",
            RingPlace { me: 0, pipe: 0, queue: 0, instance: 0, doorbell_index: None },
            DEFAULT_HW_SUBMISSION,
        )
        .unwrap();
    submit.sdma[0]
        .init(
            &mut hw,
            &mut submit.wb,
            "sdma0",
            RingPlace { me: 0, pipe: 0, queue: 0, instance: 0, doorbell_index: None },
            DEFAULT_HW_SUBMISSION,
        )
        .unwrap();
    submit.sdma[1]
        .init(
            &mut hw,
            &mut submit.wb,
            "sdma1",
            RingPlace { me: 1, pipe: 0, queue: 0, instance: 1, doorbell_index: None },
            DEFAULT_HW_SUBMISSION,
        )
        .unwrap();

    // Advance GFX and SDMA1 fences in hardware writeback.
    let gfx_seq = submit.gfx[0].fence.next_seq();
    write_vram32(&mut hw, submit.wb.vram_offset(submit.gfx[0].slots.fence), gfx_seq).unwrap();
    let sdma1_seq = submit.sdma[1].fence.next_seq();
    write_vram32(&mut hw, submit.wb.vram_offset(submit.sdma[1].slots.fence), sdma1_seq).unwrap();

    let mut stats = IrqStats::EMPTY;
    let mut objects = NoopObjects;

    // GFX EOP while ring is being reset must be safely ignored as Quiet (IQ02 edge case).
    submit.set_resetting(RING_GFX0, true);
    let eop = IvEntry { client_id: IH_CLIENT_GRBM_CP, src_id: SRC_CP_EOP, ring_id: 0, ..IvEntry::default() };
    assert_eq!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &eop).unwrap(), IrqOutcome::Quiet(RING_GFX0));
    assert_eq!(submit.gfx[0].fence.last_seq(), 0);

    // Once reset completes, EOP processes the fence.
    submit.set_resetting(RING_GFX0, false);
    assert_eq!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &eop).unwrap(), IrqOutcome::Fence(RING_GFX0));
    assert_eq!(submit.gfx[0].fence.last_seq(), gfx_seq);

    // SDMA1 trap (instance 1 in high nibble of ring_id) routes to RING_SDMA0 + 1.
    let trap = IvEntry { client_id: IH_CLIENT_GFX, src_id: SRC_SDMA_TRAP, ring_id: 0x10, ..IvEntry::default() };
    assert_eq!(
        dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &trap).unwrap(),
        IrqOutcome::Fence(RING_SDMA0 + 1)
    );
    assert_eq!(submit.sdma[1].fence.last_seq(), sdma1_seq);
    assert_eq!(stats.fences, 2);

    // IH self-interrupt requests Ring1 drain.
    let self_iv =
        IvEntry { client_id: IH_CLIENT_IH, src_id: 0, ring_id: 1, src_data: [7, 0, 0, 0], ..IvEntry::default() };
    assert_eq!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &self_iv).unwrap(), IrqOutcome::DrainRing1(7));
}

#[test]
fn iq03_cp_error_interrupts_queue_deduplicated_recovery_for_their_ring() {
    let mut hw = MockHw::new();
    let mut submit = SubmitState::EMPTY;
    submit.wb = Writeback::init(&mut hw).unwrap();
    submit.gfx[0]
        .init(
            &mut hw,
            &mut submit.wb,
            "gfx0",
            RingPlace { me: 0, pipe: 0, queue: 0, instance: 0, doorbell_index: None },
            DEFAULT_HW_SUBMISSION,
        )
        .unwrap();
    submit.compute[0]
        .init(
            &mut hw,
            &mut submit.wb,
            "comp0",
            RingPlace { me: 1, pipe: 0, queue: 0, instance: 0, doorbell_index: None },
            DEFAULT_HW_SUBMISSION,
        )
        .unwrap();

    let mut stats = IrqStats::EMPTY;
    let mut objects = NoopObjects;

    // Repeated bad-opcode and priv-reg faults on GFX0 deduplicate to one pending entry.
    let bad_op = IvEntry {
        client_id: IH_CLIENT_GRBM_CP,
        src_id: SRC_CP_BAD_OPCODE,
        vmid: 3,
        pasid: 42,
        src_data: [1, 2, 3, 4],
        ..IvEntry::default()
    };
    let priv_reg =
        IvEntry { client_id: IH_CLIENT_GRBM_CP, src_id: SRC_CP_PRIV_REG_FAULT, ring_id: 0, ..IvEntry::default() };
    let priv_instr =
        IvEntry { client_id: IH_CLIENT_GRBM_CP, src_id: SRC_CP_PRIV_INSTR_FAULT, ring_id: 0x04, ..IvEntry::default() };

    assert!(
        matches!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &bad_op).unwrap(), IrqOutcome::Fault(f) if f.kind == FaultKind::BadOpcode && f.ring == Some(RING_GFX0))
    );
    assert!(
        matches!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &priv_reg).unwrap(), IrqOutcome::Fault(f) if f.kind == FaultKind::PrivilegedRegister && f.ring == Some(RING_GFX0))
    );
    assert!(
        matches!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &priv_instr).unwrap(), IrqOutcome::Fault(f) if f.kind == FaultKind::PrivilegedInstruction && f.ring == Some(1))
    );

    assert_eq!(stats.faults, 3);
    let queued = stats.take_cp_faults();
    let items: Vec<_> = queued.into_iter().flatten().collect();
    assert_eq!(items.len(), 2, "repeated faults on GFX0 must deduplicate");
    assert_eq!(items[0].ring, Some(RING_GFX0));
    assert_eq!((items[0].vmid, items[0].pasid, items[0].src_data), (3, 42, [1, 2, 3, 4]));
    assert_eq!(items[1].ring, Some(1));
}

#[test]
fn iq04_vm_fault_routes_nonretry_directly_and_retry_via_soft_ring_with_filter() {
    let (mut hw, mut ih) = setup_ih();
    let mut submit = SubmitState::EMPTY;
    let mut stats = IrqStats::EMPTY;
    let mut objects = NoopObjects;

    let mmhub_status_reg = resolve(hw.ip_map(), MMHUB_REGS.fault_status, 0).unwrap();
    let gfxhub_status_reg = resolve(hw.ip_map(), GFXHUB_REGS.fault_status, 0).unwrap();
    hw.write_dword(mmhub_status_reg, 0x0000_0042).unwrap();
    hw.write_dword(gfxhub_status_reg, 0x0000_0099).unwrap();

    // Non-retry VMC fault goes directly to MM07 queue.
    let vmc_fault = IvEntry {
        client_id: IH_CLIENT_VMC,
        src_id: SRC_VM_FAULT,
        vmid: 3,
        pasid: 12,
        src_data: [0x0000_0100, FAULT_SOURCE_DATA_WRITE, 0, 0],
        ..IvEntry::default()
    };
    let out =
        dispatch_from_ring(&mut hw, &mut objects, &mut submit, &mut stats, IhRingId::Primary, &vmc_fault).unwrap();
    assert!(matches!(out, IrqOutcome::VmFault(f) if f.mmhub && f.write && !f.retry && f.status == 0x42));

    // Retry UTCL2 fault on Ring1 delegates to the 16 KiB soft ring; duplicate is filtered.
    let retry_fault = IvEntry {
        client_id: IH_CLIENT_GFX,
        src_id: SRC_VM_FAULT,
        vmid: 4,
        pasid: 21,
        src_data: [0x0000_0200, FAULT_SOURCE_DATA_RETRY, 0x2a7, 0],
        ..IvEntry::default()
    };
    let out1 =
        dispatch_from_ring(&mut hw, &mut objects, &mut submit, &mut stats, IhRingId::Ring1, &retry_fault).unwrap();
    assert!(matches!(out1, IrqOutcome::RetryFaultDelegate(_)));
    let out2 =
        dispatch_from_ring(&mut hw, &mut objects, &mut submit, &mut stats, IhRingId::Ring1, &retry_fault).unwrap();
    assert_eq!(out2, IrqOutcome::RetryFaultFiltered);
    assert_eq!(stats.retry_delegated, 1);
    assert_eq!(stats.retry_filtered, 1);

    // Writing to soft ring and draining it delivers the decoded VmFault to MM07.
    assert!(ih.write_soft(&mut hw, &retry_fault).unwrap());
    let mut delivered = 0u32;
    ih.process(&mut hw, IhRingId::Soft, &mut |hw, ring, entry| {
        if let Ok(IrqOutcome::VmFault(f)) = dispatch_from_ring(hw, &mut objects, &mut submit, &mut stats, ring, entry) {
            assert!(!f.mmhub && f.retry && f.vmid == 4 && f.status == 0x99);
            delivered += 1;
        }
    })
    .unwrap();
    assert_eq!(delivered, 1);
    assert_eq!(stats.vm_faults, 2);

    // Only the soft-ring pass acknowledged the CAM entry, with the IV's CAM index.
    let cam: Vec<_> = hw.doorbells.iter().filter(|(index, _)| *index == RETRY_CAM_DOORBELL).collect();
    assert_eq!(cam, vec![&(RETRY_CAM_DOORBELL, 0x2a7)]);
}

#[test]
fn iq05_thermal_gpio19_and_mp1_interrupts_reach_smu_module() {
    let mut hw = MockHw::new();
    let mut submit = SubmitState::EMPTY;
    let mut stats = IrqStats::EMPTY;
    let mut objects = NoopObjects;
    stats.smu.range.software_shutdown_temp_offset = 10;

    let thm = |src_id| IvEntry { client_id: IH_CLIENT_THM, src_id, ..IvEntry::default() };
    let mp1 = |context| IvEntry {
        client_id: IH_CLIENT_MP1,
        src_id: SRC_MP1_TO_DRIVER,
        src_data: [context, 0, 0, 0],
        ..IvEntry::default()
    };
    let cases = [
        (thm(SRC_THM_DIG_THERM_L2H), SmuIrqEvent::ThermalHigh),
        (thm(SRC_THM_DIG_THERM_H2L), SmuIrqEvent::ThermalLow),
        (thm(2), SmuIrqEvent::UnknownThermal { src_id: 2 }),
        (
            IvEntry { client_id: IH_CLIENT_ROM_SMUIO, src_id: SRC_SMUIO_GPIO19, ..IvEntry::default() },
            SmuIrqEvent::HardwareCtf,
        ),
        (mp1(CONTEXT_DC), SmuIrqEvent::PowerSource { on_dc: true }),
        (mp1(CONTEXT_AC), SmuIrqEvent::PowerSource { on_dc: false }),
        (mp1(CONTEXT_THERMAL_THROTTLING), SmuIrqEvent::Throttling),
        (mp1(CONTEXT_FAN_ABNORMAL), SmuIrqEvent::FanAbnormal { limit: 128 }),
        (mp1(CONTEXT_FAN_RECOVERY), SmuIrqEvent::FanRecovery { limit: 118 }),
        (mp1(0x5), SmuIrqEvent::Mp1Notification { ctx_id: 0x5 }),
    ];

    for (entry, expected) in cases {
        hw.set_reg(mp1::MP1_SMN_IH_SW_INT_CTRL, 0);
        assert_eq!(
            dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &entry).unwrap(),
            IrqOutcome::Smu(expected)
        );

        // Every MP1 notification is acknowledged; nothing else touches the ack.
        let acked = mp1::mp1_smn_ih_sw_int_ctrl::INT_ACK.get(hw.reg(mp1::MP1_SMN_IH_SW_INT_CTRL)) == 1;
        assert_eq!(acked, entry.client_id == IH_CLIENT_MP1, "{expected:?}");
    }

    // The fan notifications left the high alert at the recovered limit.
    assert_eq!(thm::thm_thermal_int_ctrl::DIG_THERM_INTH.get(hw.reg(thm::THM_THERMAL_INT_CTRL)), 118);
    assert_eq!(stats.smu.thermal_high, 1);
    assert_eq!(stats.smu.thermal_low, 1);
    assert_eq!(stats.smu.thermal_shutdown, 1);
    assert_eq!(stats.smu.acdc_events, 2);
    assert!(!stats.smu.on_dc_power && stats.smu.acdc_reenable_pending);
    assert_eq!(stats.smu.throttle_interrupts, 1);
    assert_eq!(stats.smu.fan_events, 2);
    assert_eq!(stats.smu.mp1_notifications, 1);
    assert!(stats.smu.critical_shutdown_triggered);
    assert_eq!(stats.unhandled, 0);

    // An MP1 vector with another source id, or the old THM client number, is not ours.
    let other = IvEntry { client_id: IH_CLIENT_MP1, src_id: 0, ..IvEntry::default() };
    assert_eq!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &other).unwrap(), IrqOutcome::Unhandled);
    let imu = IvEntry { client_id: 0x0b, src_id: SRC_THM_DIG_THERM_L2H, ..IvEntry::default() };
    assert_eq!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &imu).unwrap(), IrqOutcome::Unhandled);
}

#[test]
fn iq05_thermal_alert_enable_programs_the_window_and_disable_masks_everything() {
    let mut hw = MockHw::new();
    let mut state = SmuIrqState::EMPTY;
    use thm::thm_thermal_int_ctrl as ctrl;
    hw.set_reg(thm::THM_THERMAL_INT_CTRL, ctrl::THERM_TRIGGER_MASK.set(0, 1) | ctrl::THERM_INTH_MASK.set(0, 1));
    hw.set_reg(mp1::MP1_SMN_IH_SW_INT_CTRL, 1);

    smu13::set_thermal_alert(&mut hw, &mut state, true).unwrap();
    let value = hw.reg(thm::THM_THERMAL_INT_CTRL);
    assert_eq!(ctrl::DIG_THERM_INTH.get(value), 118);
    assert_eq!(ctrl::DIG_THERM_INTL.get(value), 0);
    assert_eq!(ctrl::MAX_IH_CREDIT.get(value), 5);
    assert_eq!(ctrl::THERM_IH_HW_ENA.get(value), 1);
    assert_eq!(ctrl::THERM_INTH_MASK.get(value) | ctrl::THERM_INTL_MASK.get(value), 0);
    assert_eq!(ctrl::THERM_TRIGGER_MASK.get(value), 0);
    assert_eq!(hw.reg(thm::THM_THERMAL_INT_ENA), 0b11_1000);
    assert_eq!(mp1::mp1_smn_ih_sw_int::ID.get(hw.reg(mp1::MP1_SMN_IH_SW_INT)), 0xfe);
    assert_eq!(mp1::mp1_smn_ih_sw_int_ctrl::INT_MASK.get(hw.reg(mp1::MP1_SMN_IH_SW_INT_CTRL)), 0);
    assert!(state.alerts_enabled);

    smu13::set_thermal_alert(&mut hw, &mut state, false).unwrap();
    let value = hw.reg(thm::THM_THERMAL_INT_CTRL);
    assert_eq!(ctrl::THERM_INTH_MASK.get(value) & ctrl::THERM_INTL_MASK.get(value), 1);
    assert_eq!(hw.reg(thm::THM_THERMAL_INT_ENA), 0);
    assert_eq!(mp1::mp1_smn_ih_sw_int_ctrl::INT_MASK.get(hw.reg(mp1::MP1_SMN_IH_SW_INT_CTRL)), 1);
    assert!(!state.alerts_enabled);

    // A table limit above the alert scale is clamped to 255; a positive minimum is used.
    let range = ThermalRange { min_millidegrees: 5_500, software_shutdown_temp: 300, software_shutdown_temp_offset: 0 };
    assert_eq!(range.alert_window(), (5, 255));
}

#[test]
fn iq05_software_ctf_recheck_powers_off_only_when_still_hot_or_unreadable() {
    let mut hw = MockHw::new();
    use thm::thm_tcon_cur_tmp as cur;
    let range = ThermalRange::FALLBACK;

    // 119.5 degrees in eighths, then the same reading on the -49 scale.
    hw.set_reg(thm::THM_TCON_CUR_TMP, cur::CUR_TEMP.set(0, 956));
    assert_eq!(thermal13::read_temperature(&mut hw).unwrap(), 119);
    hw.set_reg(thm::THM_TCON_CUR_TMP, cur::CUR_TEMP_RANGE_SEL.set(cur::CUR_TEMP.set(0, 956), 1));
    assert_eq!(thermal13::read_temperature(&mut hw).unwrap(), 70);

    assert!(thermal13::swctf_confirmed(&range, Ok(118)));
    assert!(thermal13::swctf_confirmed(&range, Ok(130)));
    assert!(!thermal13::swctf_confirmed(&range, Ok(117)));
    assert!(thermal13::swctf_confirmed(&range, Err(Error::NoDevice)));
    let no_limit = ThermalRange { software_shutdown_temp: 0, ..range };
    assert!(thermal13::swctf_confirmed(&no_limit, Ok(20)));
}

#[test]
fn iq06_fatal_ras_interrupts_route_to_ras_recovery() {
    let mut hw = MockHw::new();
    let mut submit = SubmitState::EMPTY;
    let mut stats = IrqStats::EMPTY;
    let mut objects = NoopObjects;

    // A THM over-temperature alert shares source 0 with DF ECC but is never fatal.
    let thm_alert = IvEntry { client_id: IH_CLIENT_THM, src_id: SRC_THM_DIG_THERM_L2H, ..IvEntry::default() };
    let out = dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &thm_alert).unwrap();
    assert_eq!(out, IrqOutcome::Smu(SmuIrqEvent::ThermalHigh));
    assert!(stats.take_ras_fault().is_none());

    // gfx_v11_0 registers the FED interrupt on client GFX, not RLC.
    let rlc = IvEntry { client_id: IH_CLIENT_RLC, src_id: SRC_RLC_GC_FED, ..IvEntry::default() };
    assert_eq!(dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &rlc).unwrap(), IrqOutcome::Unhandled);

    let fed = IvEntry {
        client_id: IH_CLIENT_GFX,
        src_id: SRC_RLC_GC_FED,
        node_id: 1,
        src_data: [0xaa, 0, 0, 0],
        ..IvEntry::default()
    };
    let out = dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &fed).unwrap();
    assert!(matches!(out, IrqOutcome::FatalRas(r) if r.source == RasSource::RlcGcFed && r.data == 0xaa));
    assert_eq!(stats.take_ras_fault().unwrap().source, RasSource::RlcGcFed);

    let df = IvEntry {
        client_id: IH_CLIENT_DF,
        src_id: SRC_DF_ECC,
        node_id: 2,
        src_data: [0xbb, 0, 0, 0],
        ..IvEntry::default()
    };
    let out = dispatch(&mut hw, &mut objects, &mut submit, &mut stats, &df).unwrap();
    assert!(matches!(out, IrqOutcome::FatalRas(r) if r.source == RasSource::DfEcc && r.data == 0xbb));
    assert_eq!(stats.ras_faults, 2);
    assert_eq!(stats.take_ras_fault().unwrap().source, RasSource::DfEcc);
}

/// A combo powerplay table with the upstream layout: structuresize, format revision 15,
/// software_shutdown_temp at 29 and SkuTable.FanAbnormalTempLimitOffset at 832 + 1412.
fn combo_pptable(shutdown: u16, fan_offset: u16) -> Vec<u8> {
    let mut table = vec![0u8; POWERPLAY_TABLE_BYTES];
    table[0..2].copy_from_slice(&(POWERPLAY_TABLE_BYTES as u16).to_le_bytes());
    table[2] = pptable13::POWERPLAY_FORMAT_REVISION;
    table[29..31].copy_from_slice(&shutdown.to_le_bytes());
    table[2244..2246].copy_from_slice(&fan_offset.to_le_bytes());
    table
}

#[test]
fn iq05_powerplay_table_from_pmfw_sets_the_sw_ctf_limit_and_fan_offset() {
    let mut hw = MockHw::new();
    let table = hw.reserve_vram(pptable13::DRIVER_TABLE_BYTES, pptable13::DRIVER_TABLE_ALIGN).unwrap();
    hw.combo_pptable = Some(combo_pptable(105, 7));

    let fields = pptable13::read_thermal_fields(&mut hw, table).unwrap();
    let range = pptable13::thermal_range(&fields).unwrap();
    assert_eq!(range.software_shutdown_temp, 105);
    assert_eq!(range.software_shutdown_temp_offset, 7);
    assert_eq!(range.min_millidegrees, ThermalRange::FALLBACK.min_millidegrees);
    assert_eq!(range.alert_window(), (0, 105));
    assert_eq!(range.fan_limits(), (112, 105));

    // smu_v13_0_set_driver_table_location, then smu_cmn_update_table for the combo table.
    let address = VRAM_BASE + table;
    assert_eq!(
        hw.smu_messages,
        vec![
            (pptable13::MSG_SET_DRIVER_DRAM_ADDR_HIGH, (address >> 32) as u32),
            (pptable13::MSG_SET_DRIVER_DRAM_ADDR_LOW, address as u32),
            (pptable13::MSG_TRANSFER_TABLE_SMU2DRAM, pptable13::TABLE_COMBO_PPTABLE),
        ]
    );

    // smu_v13_0_interrupt_work.
    pptable13::reenable_acdc_interrupt(&mut hw).unwrap();
    assert_eq!(hw.smu_messages.last(), Some(&(pptable13::MSG_REENABLE_AC_DC_INTERRUPT, 0)));
}

#[test]
fn iq05_malformed_powerplay_tables_keep_the_fallback() {
    let fields = |table: &[u8]| ThermalFields {
        header: table[..32].try_into().unwrap(),
        fan_abnormal_offset: i16::from_le_bytes([table[2244], table[2245]]),
    };

    // The format revision is not checked, as upstream: PMFW 78.131 on a 7900 XTX reports
    // 20, with the same layout. A negative fan offset lowers the abnormal limit.
    let mut revision_20 = combo_pptable(105, 0);
    revision_20[2] = 20;
    revision_20[2244..2246].copy_from_slice(&(-20i16).to_le_bytes());
    let range = pptable13::thermal_range(&fields(&revision_20)).unwrap();
    assert_eq!(range.software_shutdown_temp_offset, -20);
    assert_eq!(range.fan_limits(), (85, 105));

    // A table shorter than the SMU 13.0.0 layout, or no limit, is refused.
    let mut short = combo_pptable(105, 0);
    short[0..2].copy_from_slice(&64u16.to_le_bytes());
    for table in [short, combo_pptable(0, 0)] {
        assert_eq!(pptable13::thermal_range(&fields(&table)), Err(Error::InvalidArgument));
    }

    // PMFW that never copies the table leaves zeroes: refused too.
    let mut hw = MockHw::new();
    let table = hw.reserve_vram(pptable13::DRIVER_TABLE_BYTES, pptable13::DRIVER_TABLE_ALIGN).unwrap();
    let read = pptable13::read_thermal_fields(&mut hw, table).unwrap();
    assert!(pptable13::thermal_range(&read).is_err());
}

#[test]
fn iq05_ih_reserves_the_smu_table_and_asks_for_rearm_after_every_hw_init() {
    let (mut hw, mut ih) = setup_ih();
    let table = ih.smu_table.expect("SMU driver table reserved at sw_init");
    assert_eq!(table % pptable13::DRIVER_TABLE_ALIGN, 0);
    assert!(ih.thermal_rearm);

    ih.thermal_rearm = false;
    IpBlock::<MockHw>::resume(&mut ih, &mut hw).unwrap();
    assert!(ih.thermal_rearm);
    assert_eq!(ih.smu_table, Some(table));
}

#[test]
fn repeated_fence_polls_reuse_completion_without_consuming_the_irq() {
    let mut hw = MockHw::new();
    let mut fence = slate_xtx::submit::fence::FenceDriver::EMPTY;
    fence.init(VRAM_BASE, 0, 2, false).unwrap();
    let seq = fence.next_seq();
    hw.write_vram(0, &seq.to_le_bytes()).unwrap();
    assert!(fence.signaled(&mut hw, seq).unwrap());
    assert_eq!(fence.last_seq(), 0);
    // Simulate a stale read. Completion of this sequence cannot go backwards.
    hw.write_vram(0, &0u32.to_le_bytes()).unwrap();
    assert!(fence.signaled(&mut hw, seq).unwrap());
    let next = fence.next_seq();
    assert!(!fence.signaled(&mut hw, next).unwrap());
    hw.write_vram(0, &next.to_le_bytes()).unwrap();
    assert!(fence.signaled(&mut hw, next).unwrap());
    assert_eq!(fence.last_seq(), 0);
}
