//! Module: tests::core::userq
//! Purpose: unit suite for slate_xtx::userq (UQ01-UQ03, RC16): USERQ argument checks,
//! the state machine and its trace, MQDs, MES map/unmap/suspend/reset frames, user
//! fences, hang reset and escalation, eviction and restore, reset hooks, and the memory
//! services user queues use.
//! Created: 2026-12-09
//! Architecture: a register, VRAM and MES double in this file decodes the API frames
//! the driver writes to the MES ring and answers them; the memory tests run the real
//! MemoryManager over support/memory_model.rs. Selected with test.sh core:unit userq.

#[path = "support/discovery_image.rs"]
mod discovery_image;
#[path = "support/memory_model.rs"]
mod memory_model;

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::error::{Error, Result};
use slate_xtx::firmware::catalog::FirmwareVersions;
use slate_xtx::ip::mes11_api as api;
use slate_xtx::ip::mqd_v11;
use slate_xtx::ip::Hardware;
use slate_xtx::memory::bo::{create, BoId, Domain, DOMAIN_GTT, DOMAIN_VRAM};
use slate_xtx::memory::pte::{VM_PAGE_READABLE, VM_PAGE_WRITEABLE};
use slate_xtx::memory::vm_update::{VaOperation, VaRequest};
use slate_xtx::owners::objects::{CallbackFn, ObjectBridge};
use slate_xtx::owners::{OwnerKind, ReleaseFn};
use slate_xtx::recovery::userq::{UserQueueParam, UserQueuePolicy};
use slate_xtx::regs::gc_11_0_0 as gc;
use slate_xtx::submit::ctx::{HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX};
use slate_xtx::submit::fence::FenceRef;
use slate_xtx::submit::ring::{RingPlace, DEFAULT_HW_SUBMISSION};
use slate_xtx::submit::sched::TimeoutConfig;
use slate_xtx::submit::state::SubmitState;
use slate_xtx::submit::wb::Writeback;
use slate_xtx::submit::{read_vram32, write_vram64, GpuMemory};
use slate_xtx::uapi::userq::{self as args, SignalArgs, UserqIn, WaitArgs};
use slate_xtx::userq::fence::{Created, FenceDrivers, Seq64Area, SEQ64_SLOT_BYTES};
use slate_xtx::userq::manager::{
    mes_priority, HangOutcome, KernelPage, QueueDesc, QueueVas, UserQueues, PRIORITY_HIGH, PRIORITY_LOW,
};
use slate_xtx::userq::state::{transition, Operation, QueueState};

static SERIAL: Mutex<()> = Mutex::new(());

const TABLE_VERSION: u16 = 3;
const VRAM_BASE: u64 = 0x8000_0000;
const MES_DOORBELL: u32 = 0x200;
const MES_VERSION: u32 = 0x64;
const SEQ64_VRAM: u64 = 0x30_0000;
const SEQ64_VA: u64 = 0xffff_8000_0000_0000;
const FILE: u32 = 3;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn reference_map() -> IpMap {
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), TABLE_VERSION, &[]);
    let mut map = IpMap::new();
    parse(&image, &mut map).unwrap();
    map
}

/// One API frame MES received: its opcode and its dwords.
#[derive(Clone, Debug)]
struct Frame {
    opcode: u32,
    dw: Vec<u32>,
}

impl Frame {
    fn u32(&self, byte: usize) -> u32 {
        self.dw[byte / 4]
    }

    fn u64(&self, byte: usize) -> u64 {
        self.dw[byte / 4] as u64 | ((self.dw[byte / 4 + 1] as u64) << 32)
    }

    fn bit(&self, field: (usize, u32, u32)) -> u32 {
        (self.dw[field.0] >> field.1) & 1
    }
}

/// Registers, VRAM and a MES that decodes and answers the frames on its ring.
struct Model {
    map: IpMap,
    regs: HashMap<u32, u32>,
    vram: Vec<u8>,
    fail_read: bool,
    next_vram: u64,
    mes_ring_vram: u64,
    mes_ring_mask: u64,
    mes_read: u64,
    frames: Vec<Frame>,
    /// Opcodes MES does not answer, as a wedged MES.
    refuse: HashSet<u32>,
    refuse_once: Option<u32>,
    finish_on_suspend: Option<(u64, u64)>,
}

impl Model {
    fn new() -> Model {
        Model {
            map: reference_map(),
            regs: HashMap::new(),
            vram: vec![0u8; 4 << 20],
            fail_read: false,
            next_vram: 0x1_0000,
            mes_ring_vram: 0,
            mes_ring_mask: 0,
            mes_read: 0,
            frames: Vec::new(),
            refuse: HashSet::new(),
            refuse_once: None,
            finish_on_suspend: None,
        }
    }

    fn status_of(opcode: u32) -> Option<usize> {
        match opcode {
            2 => Some(api::add_queue::API_STATUS),
            3 => Some(api::remove_queue::API_STATUS),
            6 => Some(api::suspend::API_STATUS),
            7 => Some(api::resume::API_STATUS),
            8 => Some(api::reset::API_STATUS),
            11 => Some(api::query_mes_status::API_STATUS),
            14 => Some(api::misc::API_STATUS),
            _ => None,
        }
    }

    fn put64(&mut self, gpu: u64, value: u64) {
        let offset = (gpu - VRAM_BASE) as usize;
        self.vram[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    /// Runs the frames written since the last doorbell; a refused frame stops MES.
    fn run_mes(&mut self, wptr: u64) {
        while self.mes_read + api::API_FRAME_SIZE_IN_DWORDS as u64 <= wptr {
            let mut dw = Vec::with_capacity(api::API_FRAME_SIZE_IN_DWORDS);
            for index in 0..api::API_FRAME_SIZE_IN_DWORDS as u64 {
                let offset = self.mes_ring_vram + ((self.mes_read + index) & self.mes_ring_mask) * 4;
                dw.push(read_vram32(self, offset).unwrap());
            }
            self.mes_read += api::API_FRAME_SIZE_IN_DWORDS as u64;

            let frame = Frame { opcode: (dw[0] >> 4) & 0xff, dw };
            if self.refuse.contains(&frame.opcode) || self.refuse_once == Some(frame.opcode) {
                self.refuse_once = None;
                self.mes_read = wptr;
                return;
            }

            if frame.opcode == 6 {
                if let Some((offset, value)) = self.finish_on_suspend.take() {
                    write_vram64(self, offset, value).unwrap();
                }
                let address = frame.u64(api::suspend::SUSPEND_FENCE_ADDR);
                let value = frame.u32(api::suspend::SUSPEND_FENCE_VALUE) as u64;
                self.put64(address, value);
            }
            if let Some(status) = Self::status_of(frame.opcode) {
                let (address, value) = (frame.u64(status), frame.u64(status + 8));
                if address != 0 {
                    self.put64(address, value);
                }
            }
            if frame.opcode != 11 {
                self.frames.push(frame);
            }
        }
    }

    fn opcodes(&self) -> Vec<u32> {
        self.frames.iter().map(|frame| frame.opcode).collect()
    }
}

impl Hardware for Model {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        Ok(*self.regs.get(&dword).unwrap_or(&0))
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        self.regs.insert(dword, value);
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        for step in 0..count {
            let start = (offset + step * 8) as usize;
            self.vram[start..start + 8].copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}

impl GpuMemory for Model {
    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64> {
        let start = self.next_vram.next_multiple_of(align.max(1));
        self.next_vram = start + size;
        Ok(start)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.vram[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        if self.fail_read {
            return Err(Error::NoDevice);
        }
        bytes.copy_from_slice(&self.vram[offset as usize..offset as usize + bytes.len()]);
        Ok(())
    }

    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.vram_fill64(offset, value, count)
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        VRAM_BASE + offset
    }

    fn write_doorbell32(&mut self, _index: u32, _value: u32) -> Result<()> {
        Ok(())
    }

    fn write_doorbell64(&mut self, index: u32, value: u64) -> Result<()> {
        if index == MES_DOORBELL {
            self.run_mes(value);
        }
        Ok(())
    }
}

/// Fences and contexts; every other object kind is refused.
#[derive(Default)]
struct Objects {
    next: u64,
    next_context: u64,
    fences: HashMap<u64, Option<i32>>,
}

fn no_release(_kind: OwnerKind, _handle: u64) {}

impl ObjectBridge for Objects {
    fn request_firmware(&mut self, _name: &[u8]) -> Result<(u64, u64)> {
        Err(Error::NoEntry)
    }
    fn copy_firmware(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Err(Error::NoEntry)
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
        self.next_context += 1;
        self.next_context
    }
    fn create_fence(&mut self, _context: u64, _seqno: u64) -> Result<u64> {
        self.next += 1;
        self.fences.insert(self.next, None);
        Ok(self.next)
    }
    fn signal_fence(&mut self, handle: u64, error: i32) {
        let entry = self.fences.entry(handle).or_insert(None);
        if entry.is_none() {
            *entry = Some(error);
        }
    }
    fn fence_signaled(&mut self, handle: u64) -> bool {
        matches!(self.fences.get(&handle), Some(Some(_)))
    }
    fn create_buffer_object(&mut self, _drm: u64, _size: u64) -> Result<u64> {
        Err(Error::NoDevice)
    }
    fn release_fn(&self) -> ReleaseFn {
        no_release
    }
}

/// The MES ring, writeback and the seq64 page, with gfx/compute and SDMA user queues on.
struct Rig {
    hw: Model,
    s: SubmitState,
    objects: Objects,
    userq: Box<UserQueues>,
    next_vram: u64,
}

fn open_policy() -> UserQueuePolicy {
    let firmware =
        FirmwareVersions { me: 3090, pfp: 3190, mec: 3450, mes: 147, sdma: 27, ..FirmwareVersions::default() };
    UserQueuePolicy::new(UserQueueParam::Enabled, &firmware)
}

impl Rig {
    fn new() -> Rig {
        let mut hw = Model::new();
        let mut s = SubmitState::EMPTY;
        s.wb = Writeback::init(&mut hw).unwrap();

        let place = RingPlace { me: 3, pipe: 0, queue: 0, instance: 0, doorbell_index: Some(MES_DOORBELL) };
        let mut wb = s.wb;
        s.mes_ring.init(&mut hw, &mut wb, "mes", place, DEFAULT_HW_SUBMISSION).unwrap();
        s.wb = wb;
        s.mes.sched_ready = true;
        s.mes.sched_version = MES_VERSION;
        hw.mes_ring_vram = s.mes_ring.vram_offset;
        hw.mes_ring_mask = s.mes_ring.buf_mask as u64;

        let mut userq = Box::new(UserQueues::EMPTY);
        userq.policy = open_policy();
        userq.max_pfn = 1 << 36;
        userq.fences.set_area(Seq64Area {
            vram_offset: SEQ64_VRAM,
            gpu_addr: VRAM_BASE + SEQ64_VRAM,
            va_base: SEQ64_VA,
        });

        Rig { hw, s, objects: Objects::default(), userq, next_vram: 0x20_0000 }
    }

    fn page(&mut self) -> KernelPage {
        let vram_offset = self.next_vram;
        self.next_vram += 0x2000;
        KernelPage {
            bo: BoId { slot: (vram_offset >> 13) as u32, generation: 1 },
            vram_offset,
            gpu_addr: VRAM_BASE + vram_offset,
        }
    }

    fn desc(&mut self, hw_ip: u32, doorbell_index: u32) -> QueueDesc {
        let mqd = self.page();
        let gang_ctx = self.page();
        QueueDesc {
            file: FILE,
            hw_ip,
            priority: 0,
            secure: false,
            queue_va: 0x1_0000_0000,
            queue_size: 0x1_0000,
            rptr_va: 0x1_0001_0000,
            wptr_va: 0x1_0001_0008,
            doorbell_index,
            doorbell_offset: 0,
            doorbell_bo: BoId { slot: 9, generation: 1 },
            mqd,
            gang_ctx,
            wptr_bo: BoId { slot: 10, generation: 1 },
            wptr_mc_addr: 0x4000_1000,
            vas: QueueVas {
                queue: 0x1_0000_0000,
                wptr: 0x1_0001_0008,
                rptr: 0x1_0001_0000,
                eop: if hw_ip == HW_IP_COMPUTE { 0x1_0002_0000 } else { 0 },
                ..QueueVas::default()
            },
            eop_va: 0x1_0002_0000,
            shadow_va: 0x1_0003_0000,
            csa_va: 0x1_0004_0000,
            owner_pid: 4242,
            kfd: None,
        }
    }

    fn open(&mut self) {
        let proc_ctx = self.page();
        let process = self.userq.open_process(FILE).unwrap();
        process.proc_ctx = Some(proc_ctx);
        process.pd_addr = 0x7_0000_0001;
    }

    fn insert(&mut self, hw_ip: u32, doorbell_index: u32) -> (usize, u32) {
        let desc = self.desc(hw_ip, doorbell_index);
        self.userq.insert(&mut self.hw, &mut self.s, &mut self.objects, desc).unwrap()
    }

    /// The queue writes its fence value to its seq64 slot.
    fn write_seq64(&mut self, slot: usize, value: u64) {
        let driver = self.userq.queue(slot).unwrap().driver;
        write_vram64(&mut self.hw, SEQ64_VRAM + driver as u64 * SEQ64_SLOT_BYTES, value).unwrap();
    }
}

fn mqd_dword(rig: &mut Rig, slot: usize, index: usize) -> u32 {
    let vram = rig.userq.queue(slot).unwrap().desc.mqd.vram_offset;
    read_vram32(&mut rig.hw, vram + index as u64 * 4).unwrap()
}

// ---- UQ01: USERQ arguments

fn userq_bytes(input: &UserqIn) -> Vec<u8> {
    let mut bytes = vec![0u8; args::USERQ_ARGS_BYTES];
    let words32 = [input.op, input.queue_id, input.ip_type, input.doorbell_handle, input.doorbell_offset, input.flags];
    for (index, value) in words32.iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let words64 = [input.queue_va, input.queue_size, input.rptr_va, input.wptr_va, input.mqd, input.mqd_size];
    for (index, value) in words64.iter().enumerate() {
        bytes[24 + index * 8..32 + index * 8].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn good_create() -> UserqIn {
    UserqIn {
        op: args::OP_CREATE,
        ip_type: HW_IP_GFX,
        doorbell_handle: 1,
        queue_va: 0x10_0000,
        queue_size: 0x1_0000,
        rptr_va: 0x20_0000,
        wptr_va: 0x20_0008,
        mqd: 0x30_0000,
        mqd_size: args::MQD_GFX11_BYTES,
        ..UserqIn::default()
    }
}

/// One edit of a good CREATE argument set.
type Change = fn(&mut UserqIn);

#[test]
fn uq01_userq_args_parse_and_validate_as_upstream() {
    let input = good_create();
    let parsed = UserqIn::parse(&userq_bytes(&input)).unwrap();
    assert_eq!(parsed, input);
    assert_eq!(parsed.validate(false), Ok(()));
    assert_eq!(UserqIn::parse(&[0u8; 8]), Err(Error::InvalidArgument));

    let cases: [(Change, Error); 9] = [
        (|i| i.flags = 1 << 5, Error::InvalidArgument),
        (|i| i.ip_type = 4, Error::InvalidArgument),
        (|i| i.queue_va = 0, Error::InvalidArgument),
        (|i| i.queue_size = 0x1_8000, Error::InvalidArgument),
        (|i| i.queue_size = 2048, Error::InvalidArgument),
        (|i| i.wptr_va = 0, Error::InvalidArgument),
        (|i| i.rptr_va = 0x20_0004, Error::InvalidArgument),
        (
            |i| {
                i.ip_type = HW_IP_DMA;
                i.flags = args::FLAGS_SECURE;
            },
            Error::InvalidArgument,
        ),
        (|i| i.op = 7, Error::InvalidArgument),
    ];
    for (change, error) in cases {
        let mut bad = input;
        change(&mut bad);
        assert_eq!(bad.validate(false), Err(error), "{:?}", bad);
    }

    // FREE takes only the queue id.
    let free = UserqIn { op: args::OP_FREE, queue_id: 4, ..UserqIn::default() };
    assert_eq!(free.validate(false), Ok(()));
    assert_eq!(UserqIn { doorbell_handle: 1, ..free }.validate(false), Err(Error::InvalidArgument));

    // HIGH needs CAP_SYS_NICE or the DRM master (amdgpu_userq_priority_permit).
    assert_eq!(args::priority_permitted(PRIORITY_HIGH, false, false), Err(Error::PermissionDenied));
    assert_eq!(args::priority_permitted(PRIORITY_HIGH, false, true), Ok(()));
    assert_eq!(args::priority_permitted(2, false, false), Ok(()));
    assert_eq!(mes_priority(PRIORITY_LOW), 0);
    assert_eq!(mes_priority(0), 1);
    assert_eq!(mes_priority(2), 2);
    assert_eq!(mes_priority(PRIORITY_HIGH), 3);
}

#[test]
fn uq01_signal_and_wait_layouts() {
    let mut signal = vec![0u8; args::SIGNAL_ARGS_BYTES];
    signal[0..4].copy_from_slice(&7u32.to_le_bytes());
    signal[16..18].copy_from_slice(&3u16.to_le_bytes());
    signal[40..44].copy_from_slice(&2u32.to_le_bytes());
    signal[44..48].copy_from_slice(&1u32.to_le_bytes());
    let parsed = SignalArgs::parse(&signal).unwrap();
    assert_eq!((parsed.queue_id, parsed.num_syncobj_handles), (7, 3));
    assert_eq!((parsed.num_bo_read_handles, parsed.num_bo_write_handles), (2, 1));
    signal[40..44].copy_from_slice(&(args::MAX_HANDLES + 1).to_le_bytes());
    assert_eq!(SignalArgs::parse(&signal), Err(Error::InvalidArgument));

    let mut wait = vec![0u8; args::WAIT_ARGS_BYTES];
    wait[48..50].copy_from_slice(&2u16.to_le_bytes());
    wait[50..52].copy_from_slice(&5u16.to_le_bytes());
    wait[52..54].copy_from_slice(&1u16.to_le_bytes());
    wait[64..72].copy_from_slice(&0xabcdu64.to_le_bytes());
    let parsed = WaitArgs::parse(&wait).unwrap();
    assert_eq!((parsed.num_syncobj_timeline_handles, parsed.num_fences, parsed.num_syncobj_handles), (2, 5, 1));
    assert_eq!(parsed.out_fences, 0xabcd);
    WaitArgs::write_num_fences(&mut wait, 9).unwrap();
    assert_eq!(WaitArgs::parse(&wait).unwrap().num_fences, 9);
    assert_eq!(&args::fence_info_bytes(1, 2)[..], &[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0][..]);
}

#[test]
fn uq01_policy_gates_the_supported_ip_mask() {
    let mut userq = Box::new(UserQueues::EMPTY);
    assert!(!userq.enabled());
    assert_eq!(userq.supported_ip_mask(), 0);

    userq.policy = open_policy();
    assert_eq!(userq.supported_ip_mask(), 0b111);

    // Carlos's firmware: SDMA new enough, GFX/compute not (gfx_v11_0_sw_init gates).
    let old = FirmwareVersions { me: 2000, pfp: 2000, mec: 2000, mes: 0x40, sdma: 27, ..FirmwareVersions::default() };
    userq.policy = UserQueuePolicy::new(UserQueueParam::Enabled, &old);
    assert_eq!(userq.supported_ip_mask(), 1 << HW_IP_DMA);
    userq.policy = UserQueuePolicy::new(UserQueueParam::Auto, &old);
    assert!(!userq.enabled());
}

// ---- UQ02: states

#[test]
fn uq02_transitions_follow_the_upstream_helpers() {
    use Operation::*;
    use QueueState::*;

    assert_eq!(transition(Unmapped, Map, true), Some(Mapped));
    assert_eq!(transition(Unmapped, Map, false), Some(Hung));
    assert_eq!(transition(Mapped, Map, true), None);
    assert_eq!(transition(Mapped, Unmap, true), Some(Unmapped));
    assert_eq!(transition(Preempted, Unmap, true), Some(Unmapped));
    assert_eq!(transition(Mapped, Unmap, false), Some(Hung));
    assert_eq!(transition(Hung, Unmap, true), None);
    assert_eq!(transition(Mapped, Preempt, true), Some(Preempted));
    assert_eq!(transition(Preempted, Restore, false), Some(Hung));
    assert_eq!(transition(Mapped, Reset, true), Some(Hung));
    assert_eq!(transition(Hung, Reset, true), None);
    assert_eq!(transition(Unmapped, InvalidateVa, true), Some(InvalidVa));
    assert_eq!(transition(InvalidVa, Map, true), None);
    assert_eq!(transition(Mapped, PreReset, true), Some(Hung));
    assert_eq!(transition(Hung, PostResetMap, true), Some(Mapped));
    assert_eq!(transition(Hung, PostResetMap, false), None);
}

// ---- UQ01: create, MQDs and MES frames

#[test]
fn uq01_create_writes_mqds_and_maps_through_mes() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();

    rig.s.mes.vm_context_cntl = 0x1234_5678;
    let (gfx, gfx_id) = rig.insert(HW_IP_GFX, 0x400);
    let (compute, compute_id) = rig.insert(HW_IP_COMPUTE, 0x402);
    let (sdma, sdma_id) = rig.insert(HW_IP_DMA, 0x404);
    assert_eq!((gfx_id, compute_id, sdma_id), (1, 2, 3));
    assert_eq!(rig.hw.opcodes(), vec![2, 2, 2]);
    assert!(rig.userq.any_mapped());

    // ADD_QUEUE: the process's PASID and page directory, the queue's doorbell and MQD.
    let add = rig.hw.frames[0].clone();
    let desc = rig.userq.queue(gfx).unwrap().desc;
    assert_eq!(add.u32(api::add_queue::PROCESS_ID), rig.userq.process(FILE).unwrap().pasid);
    assert_eq!(add.u64(api::add_queue::PAGE_TABLE_BASE_ADDR), 0x7_0000_0001);
    assert_eq!(add.u32(api::add_queue::DOORBELL_OFFSET), 0x400);
    assert_eq!(add.u64(api::add_queue::MQD_ADDR), desc.mqd.gpu_addr);
    assert_eq!(add.u64(api::add_queue::GANG_CONTEXT_ADDR), desc.gang_ctx.gpu_addr);
    assert_eq!(add.u64(api::add_queue::WPTR_ADDR), desc.wptr_va);
    assert_eq!(add.u32(api::add_queue::QUEUE_TYPE), 0);
    assert_eq!(add.u32(api::add_queue::GANG_GLOBAL_PRIORITY_LEVEL), 1);
    assert_eq!(add.u32(api::add_queue::GDS_SIZE), 0x1_0000 >> 2);
    assert_eq!(add.bit(api::add_queue::MAP_LEGACY_KQ), 0);
    assert_eq!(rig.hw.frames[1].u32(api::add_queue::QUEUE_TYPE), 1);
    assert_eq!(rig.hw.frames[2].u32(api::add_queue::QUEUE_TYPE), 2);

    assert_eq!(rig.hw.frames[1].u32(api::add_queue::VM_CONTEXT_CNTL), 0x1234_5678);

    // A gfx user MQD is unprivileged and carries shadow, CSA and the fence address.
    let fence = rig.userq.fences.gpu_addr(rig.userq.queue(gfx).unwrap().driver).unwrap();
    let cntl = mqd_dword(&mut rig, gfx, mqd_v11::gfx::CP_GFX_HQD_CNTL);
    assert_eq!(gc::cp_gfx_hqd_cntl::RB_NON_PRIV.get(cntl), 1);
    assert_eq!(gc::cp_gfx_hqd_cntl::KMD_QUEUE.get(cntl), 0);
    assert_eq!(mqd_dword(&mut rig, gfx, mqd_v11::gfx::SHADOW_BASE_LO), 0x0003_0000);
    assert_eq!(mqd_dword(&mut rig, gfx, mqd_v11::gfx::FW_WORK_AREA_BASE_HI), 1);
    assert_eq!(mqd_dword(&mut rig, gfx, mqd_v11::gfx::FENCE_ADDRESS_LO), fence as u32);

    // Compute: the user EOP buffer, normal pipe priority, no KMD bits.
    let pq = mqd_dword(&mut rig, compute, mqd_v11::compute::CP_HQD_PQ_CONTROL);
    assert_eq!(gc::cp_hqd_pq_control::KMD_QUEUE.get(pq), 0);
    assert_eq!(gc::cp_hqd_pq_control::PRIV_STATE.get(pq), 0);
    assert_eq!(mqd_dword(&mut rig, compute, mqd_v11::compute::CP_HQD_EOP_BASE_ADDR_LO), (0x1_0002_0000u64 >> 8) as u32);
    assert_eq!(mqd_dword(&mut rig, compute, mqd_v11::compute::CP_HQD_PIPE_PRIORITY), 1);

    // SDMA: doorbell offset in register form, CSA and fence in the debug dwords.
    let doorbell = mqd_dword(&mut rig, sdma, mqd_v11::sdma::SDMAX_RLCX_DOORBELL_OFFSET);
    assert_eq!(gc::sdma0_queue0_doorbell_offset::OFFSET.get(doorbell), 0x404);
    assert_eq!(mqd_dword(&mut rig, sdma, mqd_v11::sdma::SDMAX_RLCX_CSA_ADDR_LO), 0x0004_0000);
    let rb = mqd_dword(&mut rig, sdma, mqd_v11::sdma::SDMAX_RLCX_RB_CNTL);
    assert_eq!(gc::sdma0_queue0_rb_cntl::RB_SIZE.get(rb), (0x1_0000u32 / 4).trailing_zeros());

    // A doorbell in use, or an engine the firmware gates off, is refused.
    let duplicate = rig.desc(HW_IP_GFX, 0x400);
    assert_eq!(rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, duplicate), Err(Error::Busy));
    rig.userq.policy.gfx_compute = false;
    let gated = rig.desc(HW_IP_COMPUTE, 0x406);
    assert_eq!(rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, gated), Err(Error::InvalidArgument));
    rig.userq.unmap(&mut rig.hw, &mut rig.s, sdma).unwrap();
    let remove = rig.hw.frames.last().unwrap();
    assert_eq!(remove.u32(api::remove_queue::DOORBELL_OFFSET), 0x404);
    assert_eq!(remove.u32(api::remove_queue::QUEUE_TYPE), 0);
}

// ---- UQ01 and RC16: fences, hangs and destroy

#[test]
fn uq01_signal_process_and_destroy() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let timeouts = TimeoutConfig::DEFAULT;
    let (slot, queue_id) = rig.insert(HW_IP_GFX, 0x400);
    let driver = rig.userq.queue(slot).unwrap().driver;

    let first = rig.userq.signal(&mut rig.hw, &mut rig.objects, slot, 10, 1_000, &timeouts).unwrap();
    let second = rig.userq.signal(&mut rig.hw, &mut rig.objects, slot, 20, 1_100, &timeouts).unwrap();
    let (Created::Pending(first), Created::Pending(second)) = (first, second) else {
        panic!("fences should be pending");
    };
    assert_eq!(rig.userq.next_deadline(), Some(3_000));
    assert_eq!(rig.userq.fences.va(driver), Some(SEQ64_VA + driver as u64 * 8));

    // Losing access to writeback must not retire a still-pending buffer fence.
    rig.hw.fail_read = true;
    assert!(!rig.userq.fences.is_signaled(&mut rig.hw, driver, 20));
    rig.hw.fail_read = false;

    // The queue reached 10: the first fence signals, the deadline moves on.
    rig.write_seq64(slot, 10);
    assert!(rig.userq.process_doorbell(&mut rig.hw, &mut rig.objects, 0x400, 1_500, &timeouts));
    assert_eq!(rig.objects.fences[&first], Some(0));
    assert_eq!(rig.objects.fences[&second], None);
    assert_eq!(rig.userq.next_deadline(), Some(3_500));

    rig.write_seq64(slot, 20);
    rig.userq.process_all(&mut rig.hw, &mut rig.objects, 1_600, &timeouts);
    assert_eq!(rig.objects.fences[&second], Some(0));
    assert_eq!(rig.userq.next_deadline(), None);

    // A value already reached gives no fence to wait for.
    let reached = rig.userq.signal(&mut rig.hw, &mut rig.objects, slot, 15, 1_700, &timeouts).unwrap();
    assert_eq!(reached, Created::Signaled);

    // User fences are FenceRefs memory can keep.
    let fence = FenceDrivers::fence_ref(driver, 20);
    assert_eq!(FenceDrivers::driver_of(&fence), Some(driver));
    assert_eq!(FenceDrivers::driver_of(&FenceRef::new(3, 1)), None);
    assert!(rig.userq.fences.is_signaled(&mut rig.hw, driver, 20));

    // Destroy unmaps through MES and gives both pages and the driver back.
    rig.hw.frames.clear();
    let released = rig.userq.destroy(&mut rig.hw, &mut rig.s, &mut rig.objects, slot).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![3]);
    assert_eq!(released.pages.iter().flatten().count(), 2);
    assert!(!released.reset_needed);
    assert!(rig.userq.find(FILE, queue_id).is_none());
    assert_eq!(rig.userq.fences.used_count(), 0);
    let closed = rig.userq.close_process(FILE).unwrap();
    assert_eq!(closed.pages.iter().flatten().count(), 1);
}

#[test]
fn rc16_hung_user_queue_is_reset_and_its_fences_cancelled() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let timeouts = TimeoutConfig::DEFAULT;
    let (hung, _) = rig.insert(HW_IP_COMPUTE, 0x400);
    let (healthy, _) = rig.insert(HW_IP_GFX, 0x402);

    let Created::Pending(fence) = rig.userq.signal(&mut rig.hw, &mut rig.objects, hung, 8, 0, &timeouts).unwrap()
    else {
        panic!("pending");
    };
    let mut outcomes = [None; 4];

    // Not due yet: nothing happens.
    assert_eq!(rig.userq.check_hangs(&mut rig.hw, &mut rig.s, &mut rig.objects, 1_000, &timeouts, &mut outcomes), 0);

    rig.hw.frames.clear();
    assert_eq!(rig.userq.check_hangs(&mut rig.hw, &mut rig.s, &mut rig.objects, 2_000, &timeouts, &mut outcomes), 0);
    assert_eq!(rig.hw.opcodes(), vec![6, 7]);
    assert_eq!(rig.objects.fences[&fence], None);
    assert_eq!(rig.userq.next_deadline(), Some(4_000));
    rig.hw.frames.clear();
    assert_eq!(rig.userq.check_hangs(&mut rig.hw, &mut rig.s, &mut rig.objects, 4_000, &timeouts, &mut outcomes), 1);
    assert_eq!(outcomes[0], Some(HangOutcome::Reset { file: FILE, queue_id: 1, owner_pid: 4242 }));
    // RESET of the doorbell only, then REMOVE after reset.
    assert_eq!(rig.hw.opcodes(), vec![8, 3]);
    assert_eq!(rig.hw.frames[0].bit(api::reset::RESET_QUEUE_ONLY), 1);
    assert_eq!(rig.hw.frames[0].u32(api::reset::DOORBELL_OFFSET), 0x400);
    assert_eq!(rig.hw.frames[1].bit(api::remove_queue::REMOVE_QUEUE_AFTER_RESET), 1);
    assert_eq!(rig.userq.queue(hung).unwrap().state, QueueState::Hung);
    assert_eq!(rig.objects.fences[&fence], Some(Error::Canceled.to_errno()));
    assert_eq!(rig.userq.queue(healthy).unwrap().state, QueueState::Mapped);

    // A second hang, with MES no longer answering RESET: the outcome escalates.
    let (other, _) = rig.insert(HW_IP_DMA, 0x404);
    rig.userq.signal(&mut rig.hw, &mut rig.objects, other, 3, 5_000, &timeouts).unwrap();
    rig.hw.refuse.insert(8);
    rig.hw.refuse.insert(6);
    assert_eq!(rig.userq.check_hangs(&mut rig.hw, &mut rig.s, &mut rig.objects, 7_000, &timeouts, &mut outcomes), 1);
    assert_eq!(outcomes[0], Some(HangOutcome::Escalate { file: FILE, queue_id: 3, owner_pid: 4242 }));
    assert_eq!(rig.userq.stats.escalations, 1);
}

#[test]
fn missed_interrupt_and_completion_during_preempt_spare_a_user_queue() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let (slot, _) = rig.insert(HW_IP_GFX, 0x400);
    let driver = rig.userq.queue(slot).unwrap().driver;
    let mut timeouts = TimeoutConfig::DEFAULT;
    timeouts.gfx_ms = Some(120);
    let mut out = [None; 2];
    for value in [10, 20] {
        rig.userq.signal(&mut rig.hw, &mut rig.objects, slot, value, 0, &timeouts).unwrap();
    }
    rig.hw.frames.clear();
    rig.write_seq64(slot, 10);
    assert_eq!(rig.userq.check_hangs(&mut rig.hw, &mut rig.s, &mut rig.objects, 120, &timeouts, &mut out), 0);
    assert_eq!(rig.userq.next_deadline(), Some(240));
    assert!(rig.hw.frames.is_empty());

    rig.hw.finish_on_suspend = Some((SEQ64_VRAM + u64::from(driver) * SEQ64_SLOT_BYTES, 20));
    assert_eq!(rig.userq.check_hangs(&mut rig.hw, &mut rig.s, &mut rig.objects, 240, &timeouts, &mut out), 0);
    assert_eq!(rig.hw.opcodes(), vec![6, 7]);
    assert_eq!(rig.userq.next_deadline(), None);
    assert!(!rig.userq.fences.has_pending(driver));
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Mapped);
    assert_eq!(rig.userq.stats.queue_resets, 0);
}

#[test]
fn failed_preempt_needs_an_actual_queue_reset_ack() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let (slot, _) = rig.insert(HW_IP_GFX, 0x400);
    let timeouts = TimeoutConfig::DEFAULT;
    rig.userq.signal(&mut rig.hw, &mut rig.objects, slot, 10, 0, &timeouts).unwrap();
    rig.hw.frames.clear();
    rig.hw.refuse.insert(6);
    let mut out = [None; 1];
    assert_eq!(rig.userq.check_hangs(&mut rig.hw, &mut rig.s, &mut rig.objects, 2000, &timeouts, &mut out), 1);
    assert!(matches!(out[0], Some(HangOutcome::Reset { .. })));
    assert_eq!(rig.hw.opcodes(), vec![8, 3]);
}

#[test]
fn failed_eviction_requires_confirmed_release_before_moving_memory() {
    let _guard = serial();
    for stuck in [false, true] {
        let mut rig = Rig::new();
        rig.open();
        let (slot, _) = rig.insert(HW_IP_GFX, 0x400);
        rig.hw.frames.clear();
        rig.hw.refuse_once = Some(3);
        if stuck {
            rig.hw.refuse.insert(8);
        }
        assert_eq!(rig.userq.evict_process(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE, 10), stuck);
        assert_eq!(rig.userq.process(FILE).unwrap().eviction.is_armed(), stuck);
        if stuck {
            assert_eq!(rig.userq.restore_process(&mut rig.hw, &mut rig.s, FILE, 1, &mut |_| true, &mut |_| Some(8)),
                       Err(Error::Busy));
            assert!(rig.userq.evict_process(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE, 11));
            rig.userq.post_reset(&mut rig.hw, &mut rig.s, false).unwrap();
            assert!(rig.userq.process(FILE).unwrap().eviction.is_signaled());
            assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Unmapped);
        } else {
            assert_eq!(rig.hw.opcodes(), vec![8, 3]);
            assert_eq!(rig.userq.stats.queue_resets, 1);
            assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Hung);
        }
    }
}

// ---- UQ03: eviction fences

#[test]
fn uq03_eviction_unmaps_and_restore_marks_invalid_va() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let (kept, _) = rig.insert(HW_IP_GFX, 0x400);
    let (lost, _) = rig.insert(HW_IP_COMPUTE, 0x402);
    assert!(rig.userq.process(FILE).unwrap().eviction.is_armed());

    rig.hw.frames.clear();
    assert!(!rig.userq.evict_process(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE, 100));
    assert_eq!(rig.hw.opcodes(), vec![3, 3]);
    let process = *rig.userq.process(FILE).unwrap();
    assert!(process.restore_pending);
    assert!(process.eviction.is_signaled());
    assert_eq!(rig.userq.queue(kept).unwrap().state, QueueState::Unmapped);
    assert_eq!(rig.userq.restore_pending().collect::<Vec<_>>(), vec![FILE]);

    // A second eviction while evicted changes nothing.
    rig.hw.frames.clear();
    assert!(!rig.userq.evict_process(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE, 100));
    assert!(rig.hw.frames.is_empty());

    // The compute queue's EOP buffer was unmapped meanwhile.
    let lost_eop = rig.userq.queue(lost).unwrap().desc.vas.eop;
    let mut mapped = |va: u64| va != lost_eop;
    let mut wptr = |_bo: BoId| Some(0x4000_2000);
    rig.userq.restore_process(&mut rig.hw, &mut rig.s, FILE, 0x7_0000_0041, &mut mapped, &mut wptr).unwrap();
    assert_eq!(rig.userq.queue(kept).unwrap().state, QueueState::Mapped);
    assert_eq!(rig.userq.queue(lost).unwrap().state, QueueState::InvalidVa);
    assert_eq!(rig.hw.frames.last().unwrap().u64(api::add_queue::PAGE_TABLE_BASE_ADDR), 0x7_0000_0041);
    assert_eq!(
        rig.hw.frames.last().unwrap().u64(api::add_queue::WPTR_ADDR),
        rig.userq.queue(kept).unwrap().desc.wptr_va
    );
    let process = *rig.userq.process(FILE).unwrap();
    assert!(!process.restore_pending);
    assert!(process.eviction.is_armed());
    assert_eq!((process.eviction.evictions, process.eviction.restores), (1, 1));

    // The state trace records map, evict, restore and the invalid VA (UQ02).
    let mut trace = Vec::new();
    rig.userq.trace.for_each(|entry| trace.push((entry.queue_id, entry.from, entry.to)));
    use QueueState::*;
    assert_eq!(
        trace,
        vec![
            (1, Unmapped, Mapped),
            (2, Unmapped, Mapped),
            (1, Mapped, Unmapped),
            (2, Mapped, Unmapped),
            (1, Unmapped, Mapped),
            (2, Unmapped, InvalidVa)
        ]
    );

    // A closing file shuts its fence down: no restore follows a later eviction.
    rig.userq.process_mut(FILE).unwrap().eviction.shutdown();
    assert!(!rig.userq.process(FILE).unwrap().eviction.is_armed());
}

#[test]
fn cp_restart_restores_only_mapped_queues_and_refuses_preempted_gangs() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let (live, _) = rig.insert(HW_IP_GFX, 0x400);
    let (idle, _) = rig.insert(HW_IP_COMPUTE, 0x402);
    rig.userq.unmap(&mut rig.hw, &mut rig.s, idle).unwrap();
    rig.hw.frames.clear();
    let parked = rig.userq.park_for_cp_restart(&mut rig.hw, &mut rig.s).unwrap();
    assert_eq!(parked, 1 << live);
    rig.userq.restore_after_cp_restart(&mut rig.hw, &mut rig.s, parked).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![3, 2]);
    assert_eq!(rig.userq.queue(live).unwrap().state, QueueState::Mapped);
    assert_eq!(rig.userq.queue(idle).unwrap().state, QueueState::Unmapped);
    rig.userq.preempt(&mut rig.hw, &mut rig.s, live).unwrap();
    assert_eq!(rig.userq.park_for_cp_restart(&mut rig.hw, &mut rig.s), Err(Error::Busy));
}

#[test]
fn uq02_suspend_resume_and_full_reset_hooks() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let timeouts = TimeoutConfig::DEFAULT;
    let (slot, _) = rig.insert(HW_IP_GFX, 0x400);

    // s0ix preempts and restores the gang; S3 unmaps and maps.
    rig.hw.frames.clear();
    rig.userq.suspend(&mut rig.hw, &mut rig.s, true).unwrap();
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Preempted);
    rig.userq.resume(&mut rig.hw, &mut rig.s, true).unwrap();
    rig.userq.suspend(&mut rig.hw, &mut rig.s, false).unwrap();
    rig.userq.resume(&mut rig.hw, &mut rig.s, false).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![6, 7, 3, 2]);
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Mapped);

    // A full reset: mapped queues are hung and their fences complete before it, and
    // they map again after it only when VRAM survived.
    let Created::Pending(fence) = rig.userq.signal(&mut rig.hw, &mut rig.objects, slot, 4, 0, &timeouts).unwrap()
    else {
        panic!("pending");
    };
    rig.userq.pre_reset(&mut rig.hw, &mut rig.s, &mut rig.objects);
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Hung);
    assert_eq!(rig.objects.fences[&fence], Some(Error::Canceled.to_errno()));
    rig.userq.post_reset(&mut rig.hw, &mut rig.s, true).unwrap();
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Hung);
    rig.userq.post_reset(&mut rig.hw, &mut rig.s, false).unwrap();
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Mapped);

    // Remove drops everything without MES and hands every page back.
    rig.hw.frames.clear();
    let mut released = [Default::default(); 8];
    assert_eq!(rig.userq.teardown(&mut rig.objects, &mut released), 2);
    assert!(rig.hw.frames.is_empty());
    assert_eq!(rig.userq.active_count(), 0);
}

#[test]
fn uq01_wait_references_move_onto_the_next_fence() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let timeouts = TimeoutConfig::DEFAULT;
    let (producer, _) = rig.insert(HW_IP_GFX, 0x400);
    let (consumer, _) = rig.insert(HW_IP_COMPUTE, 0x402);
    let producer_driver = rig.userq.queue(producer).unwrap().driver;

    rig.userq.hold_driver(consumer, producer_driver).unwrap();
    rig.userq.hold_driver(consumer, producer_driver).unwrap();
    assert_eq!(rig.userq.fences.get(producer_driver).unwrap().refs, 2);

    // The producer goes; its driver lives while the consumer's fence still holds it.
    rig.userq.signal(&mut rig.hw, &mut rig.objects, consumer, 5, 0, &timeouts).unwrap();
    rig.userq.destroy(&mut rig.hw, &mut rig.s, &mut rig.objects, producer).unwrap();
    assert!(rig.userq.fences.get(producer_driver).is_some());

    rig.write_seq64(consumer, 5);
    rig.userq.process_queue(&mut rig.hw, &mut rig.objects, consumer, 10, &timeouts);
    assert!(rig.userq.fences.get(producer_driver).is_none());
}

// ---- memory services (UQ01, UQ03)

mod memory_services {
    use super::memory_model::*;
    use super::*;
    use slate_xtx::memory::bridge::MemoryBridge;
    use slate_xtx::memory::placement::CreateRequest;

    const DRM_FILE: u64 = 0xf11e;
    const PAGE: u64 = 4096;

    #[test]
    fn va_checks_doorbells_kernel_pages_and_reads() {
        let _guard = serial();
        let mut manager = manager();
        let mut bridge = ModelBridge::new();
        let mut fences = ModelFences::default();
        let file = manager.file_open(&mut bridge, DRM_FILE).unwrap();

        let request = CreateRequest { size: 4 * PAGE, alignment: 0, domains: DOMAIN_GTT, flags: create::VRAM_CLEARED };
        let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request).unwrap();
        let va = 0x10_0000;
        let map = VaRequest {
            operation: VaOperation::Map,
            bo: Some(bo),
            va,
            offset: 0,
            size: 4 * PAGE,
            flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE,
        };
        manager.gem_va(&mut bridge, &mut fences, file, &map).unwrap();

        // The span must lie in one mapping with a buffer behind it.
        assert_eq!(manager.userq_va_covered(file, va + PAGE, 2 * PAGE), Ok((va + PAGE, bo)));
        assert_eq!(manager.userq_va_covered(file, va + 3 * PAGE, 2 * PAGE), Err(Error::InvalidArgument));
        assert_eq!(manager.userq_va_covered(file, 0x90_0000, 8), Err(Error::InvalidArgument));
        assert_eq!(manager.userq_va_covered(file, va, 0), Err(Error::InvalidArgument));
        assert!(manager.userq_va_mapped(file, va));
        assert!(!manager.userq_va_mapped(file, 0x90_0000));

        // A doorbell must come from a doorbell-domain buffer; the index is in dwords.
        let (door, handle) = manager.create_doorbell(&mut bridge, file, PAGE, 0).unwrap();
        let bar = manager.bo_ref(door).unwrap().placement().offset;
        assert_eq!(manager.userq_doorbell_index(&mut bridge, file, handle, 3), Ok((door, ((bar + 24) / 4) as u32)));
        assert_eq!(manager.userq_doorbell_index(&mut bridge, file, handle, 512), Err(Error::InvalidArgument));

        // A kernel page: pinned, contiguous, visible VRAM that stays where it is.
        let (page, vram_offset, gpu_addr) = manager.create_kernel_page(&mut bridge, &mut fences, file, 6000).unwrap();
        let placed = manager.bo_ref(page).unwrap();
        assert_eq!(placed.placement().domain, Domain::Vram);
        assert_eq!(placed.placement().offset, vram_offset);
        assert_eq!(placed.gpu_address(), Some(gpu_addr));
        assert_eq!(placed.size(), 2 * PAGE);

        // The CPU reads the write pointer through the mapping (amdgpu_userq_fence_read_wptr).
        bridge.vram_write(vram_offset + 16, &0x1234u64.to_le_bytes()).unwrap();
        let wptr_va = 0x20_0000;
        let map = VaRequest {
            operation: VaOperation::Map,
            bo: Some(page),
            va: wptr_va,
            offset: 0,
            size: 2 * PAGE,
            flags: VM_PAGE_READABLE,
        };
        manager.gem_va(&mut bridge, &mut fences, file, &map).unwrap();
        assert_eq!(manager.userq_read_u64(&mut bridge, file, wptr_va + 16), Ok(0x1234));

        // A one-page write-pointer buffer gets an MC address; a bigger one is refused.
        let small = CreateRequest { size: PAGE, alignment: 0, domains: DOMAIN_VRAM, flags: create::VRAM_CLEARED };
        let (wptr_bo, _) = manager.create(&mut bridge, &mut fences, file, &small).unwrap();
        assert!(manager.userq_wptr_address(&mut bridge, &mut fences, wptr_bo).is_ok());
        assert_eq!(manager.userq_wptr_address(&mut bridge, &mut fences, bo), Err(Error::InvalidArgument));

        // A user fence on a buffer is seen by its fence set.
        let fence = FenceDrivers::fence_ref(4, 9);
        manager.userq_attach_fence(&mut fences, bo, &fence, slate_xtx::memory::fences::Usage::Write).unwrap();
        let mut seen = Vec::new();
        manager.for_each_fence(bo, |held, write| seen.push((*held, write))).unwrap();
        assert_eq!(seen, vec![(fence, true)]);

        manager.free_kernel_page(&mut bridge, &mut fences, page);
        assert!(manager.bo_ref(page).is_err());

        // Device-owned MES pool pages are uncharged (client 0), survive user file close,
        // and zero cleanly before reuse.
        let (mes_page, mes_vram, mes_gpu) = manager.create_device_kernel_page(&mut bridge, &mut fences, PAGE).unwrap();
        assert_eq!(manager.bo_ref(mes_page).unwrap().gpu_address(), Some(mes_gpu));
        bridge.vram_write(mes_vram, &0xdead_beef_u64.to_le_bytes()).unwrap();
        manager.zero_kernel_page(&mut bridge, mes_vram, PAGE).unwrap();
        let mut word = [0u8; 8];
        bridge.vram_read(mes_vram, &mut word).unwrap();
        assert_eq!(u64::from_le_bytes(word), 0);
        manager.free_kernel_page(&mut bridge, &mut fences, mes_page);
        assert!(manager.bo_ref(mes_page).is_err());

        // amdgpu_gmc_pd_addr: the root's physical address with the valid bit, not its MC address.
        assert_eq!(
            manager.userq_validate_vm(&mut bridge, &mut fences, file).unwrap(),
            manager.vm(file).unwrap().pd_address()
        );
        assert_eq!(manager.vm(file).unwrap().pd_address() & 1, 1);
    }
}

// ---- KFD debugger (M15 KF12): suspended queues and SET_SHADER_DEBUGGER

#[test]
fn mes_flushes_both_gart_hubs_and_waits_for_each_ack() {
    use slate_xtx::ip::vmhub::{invalidate_request, GFXHUB_REGS, MMHUB_REGS};
    let _guard = serial();
    let mut rig = Rig::new();
    let flush = slate_xtx::ip::mes11::flush_tlb;
    flush(&mut rig.hw, &mut rig.s, 0, slate_xtx::ip::gmc11::FLUSH_TYPE_LEGACY).unwrap();
    assert_eq!(rig.hw.opcodes(), [14, 14]);
    for (frame, hub) in rig.hw.frames.iter().zip([MMHUB_REGS, GFXHUB_REGS]) {
        let offset = 17 * hub.eng_distance();
        assert_eq!(frame.u32(4), 4);
        assert_eq!(frame.u32(24), 1);
        assert_eq!(frame.u32(28), invalidate_request(0, slate_xtx::ip::gmc11::FLUSH_TYPE_LEGACY));
        assert_eq!(frame.u32(32), 1);
        assert_eq!(frame.u32(36), rig.hw.reg_offset(hub.eng0_req, offset).unwrap());
        assert_eq!(frame.u32(40), rig.hw.reg_offset(hub.eng0_ack, offset).unwrap());
    }
    rig.hw.frames.clear();
    flush(&mut rig.hw, &mut rig.s, 15, 2).unwrap();
    assert_eq!(rig.hw.opcodes(), [14, 14]);
    for frame in &rig.hw.frames {
        assert_eq!(frame.u32(28), invalidate_request(15, 2));
        assert_eq!(frame.u32(32), 1 << 15);
    }
    let cid2 = rig.hw.reg_offset(MMHUB_REGS.bank_select_reserved_cid2, 0).unwrap();
    assert_ne!(
        rig.hw.regs.get(&cid2).copied().unwrap_or(0) & (1 << 25),
        0,
        "MMHUB private L2 invalidation bit must be pulsed during MES TLB flush"
    );
    assert_eq!(flush(&mut rig.hw, &mut rig.s, 16, 2), Err(Error::InvalidArgument));
}

#[test]
fn kfd_mes_priority_is_local_to_the_process() {
    use slate_xtx::userq::manager::KfdQueueDesc;

    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    for priority in 0..=15 {
        let mut desc = rig.desc(HW_IP_COMPUTE, 0x404);
        let mut kfd = KfdQueueDesc::default();
        kfd.mqd.priority = priority;
        desc.kfd = Some(kfd);
        let (slot, _) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();
        let add = rig.hw.frames.last().unwrap();
        let expected = if priority <= 4 { priority } else { 1 };
        assert_eq!(add.u32(api::add_queue::INPROCESS_GANG_PRIORITY), expected);
        assert_eq!(add.u32(api::add_queue::GANG_GLOBAL_PRIORITY_LEVEL), 1);
        rig.userq.destroy(&mut rig.hw, &mut rig.s, &mut rig.objects, slot).unwrap();
    }
}

#[test]
fn kfd_workload_tracks_live_queues_across_suspend_and_destroy() {
    use slate_xtx::userq::manager::KfdQueueDesc;

    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let regular = rig.desc(HW_IP_COMPUTE, 0x400);
    rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, regular).unwrap();
    assert!(!rig.userq.has_kfd_queues());
    let mut desc = rig.desc(HW_IP_COMPUTE, 0x404);
    desc.kfd = Some(KfdQueueDesc::default());
    let (slot, id) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();
    assert!(rig.userq.has_kfd_queues());
    rig.userq.kfd_suspend(&mut rig.hw, &mut rig.s, FILE, id).unwrap();
    assert!(rig.userq.has_kfd_queues());
    rig.userq.destroy(&mut rig.hw, &mut rig.s, &mut rig.objects, slot).unwrap();
    assert!(!rig.userq.has_kfd_queues());
}

#[test]
fn kf12_suspended_kfd_queues_stay_off_mes_until_resumed() {
    use slate_xtx::ip::mes11::{set_shader_debugger, ShaderDebugger};
    use slate_xtx::userq::manager::KfdQueueDesc;

    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let mut desc = rig.desc(HW_IP_COMPUTE, 0x404);
    desc.kfd = Some(KfdQueueDesc { trap_en: false, dbg_wa: true, ..KfdQueueDesc::default() });
    rig.userq.set_kfd_skip_ctx_clear(FILE, true);
    let (slot, queue_id) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();
    let add = rig.hw.frames.last().unwrap();
    assert_eq!(add.bit(api::add_queue::TRAP_EN), 0, "GC 11.0.0 keeps the trap off outside a session");
    assert_eq!(add.bit(api::add_queue::SKIP_PROCESS_CTX_CLEAR), 1);
    assert_eq!(add.bit(api::add_queue::IS_KFD_PROCESS), 1);
    assert_eq!(mqd_dword(&mut rig, slot, mqd_v11::compute::COMPUTE_STATIC_THREAD_MGMT_SE0), 0xffff, "debug workaround");

    rig.hw.frames.clear();
    rig.userq.kfd_suspend(&mut rig.hw, &mut rig.s, FILE, queue_id).unwrap();
    rig.userq.kfd_suspend(&mut rig.hw, &mut rig.s, FILE, queue_id).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![3], "suspended once");

    // An eviction and restore leave the suspended queue off MES.
    rig.userq.evict_process(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE, 10);
    let mut mapped = |_va: u64| true;
    let mut wptr = |_bo: BoId| Some(0x4000_2000);
    rig.userq.restore_process(&mut rig.hw, &mut rig.s, FILE, 0x7_0000_0001, &mut mapped, &mut wptr).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![3]);
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Unmapped);

    rig.userq.kfd_resume(&mut rig.hw, &mut rig.s, FILE, queue_id).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![3, 2]);
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Mapped);

    // SET_SHADER_DEBUGGER: MISC opcode 5, trap_en only from API 14.
    let proc_ctx = rig.userq.proc_ctx_addr(FILE).unwrap();
    let input = ShaderDebugger {
        process_context_addr: proc_ctx,
        flags: 0,
        spi_gdbg_per_vmid_cntl: 0x8,
        tcp_watch_cntl: [0x8000_0001, 0, 0, 0],
        trap_en: true,
    };
    rig.hw.frames.clear();
    set_shader_debugger(&mut rig.hw, &mut rig.s, &input).unwrap();
    rig.s.mes.sched_version = (14 << 12) | MES_VERSION;
    set_shader_debugger(&mut rig.hw, &mut rig.s, &input).unwrap();
    rig.s.mes.sched_version = MES_VERSION;
    let frames = &rig.hw.frames;
    assert_eq!(rig.hw.opcodes(), vec![14, 14]);
    assert_eq!(frames[0].u32(api::misc::OPCODE), 5);
    assert_eq!(frames[0].u64(api::misc::SET_SHADER_DEBUGGER_PROCESS_CONTEXT_ADDR), proc_ctx);
    assert_eq!(frames[0].u32(api::misc::SET_SHADER_DEBUGGER_SPI_GDBG_PER_VMID_CNTL), 0x8);
    assert_eq!(frames[0].u32(api::misc::SET_SHADER_DEBUGGER_TCP_WATCH_CNTL), 0x8000_0001);
    assert_eq!(frames[0].u32(api::misc::SET_SHADER_DEBUGGER_TRAP_EN), 0);
    assert_eq!(frames[1].u32(api::misc::SET_SHADER_DEBUGGER_TRAP_EN), 1);
    let flush = ShaderDebugger { flags: 1 << 31, ..input };
    assert_eq!(set_shader_debugger(&mut rig.hw, &mut rig.s, &flush), Err(Error::InvalidArgument));

    // Process teardown flushes MES's cached proc_ctx pointer via flush_process_ctx.
    rig.hw.frames.clear();
    slate_xtx::ip::mes11::flush_process_ctx(&mut rig.hw, &mut rig.s, proc_ctx).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![14]);
    assert_eq!(rig.hw.frames[0].u32(api::misc::OPCODE), 5);
    assert_eq!(rig.hw.frames[0].u64(api::misc::SET_SHADER_DEBUGGER_PROCESS_CONTEXT_ADDR), proc_ctx);
    assert_eq!(rig.hw.frames[0].u32(api::misc::SET_SHADER_DEBUGGER_FLAGS), 1 << 31);
}

// ---- KFD recovery (M15 KF09): reset_queues_mes

#[test]
fn kf09_a_kfd_queue_mes_would_not_take_off_is_reset_and_stays_off() {
    use slate_xtx::recovery::ladder::kfd_queue_reset_supported;
    use slate_xtx::userq::manager::KfdQueueDesc;

    // amdgpu_mes_queue_reset_by_mes_supported on GC 11: scheduler 0x8c and later.
    assert!(!kfd_queue_reset_supported(None));
    assert!(!kfd_queue_reset_supported(Some((1 << 12) | 0x86)), "this card's MES 134 falls back to a full reset");
    assert!(kfd_queue_reset_supported(Some(0x8c)));

    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let mut desc = rig.desc(HW_IP_COMPUTE, 0x404);
    desc.kfd = Some(KfdQueueDesc { trap_en: true, ..KfdQueueDesc::default() });
    let (slot, _) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();
    let mut other = rig.desc(HW_IP_COMPUTE, 0x406);
    other.kfd = Some(KfdQueueDesc { trap_en: true, ..KfdQueueDesc::default() });
    let (second, _) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, other).unwrap();
    assert!(rig.userq.is_kfd_doorbell(0x404));

    // MES refuses REMOVE_QUEUE: the eviction fails and leaves the queues hung.
    rig.hw.refuse.insert(3);
    assert!(rig.userq.evict_process(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE, 10));
    rig.hw.refuse.clear();
    assert_eq!(rig.userq.kfd_hung_doorbell(FILE), Some(0x404));
    assert!(rig.userq.process(FILE).unwrap().eviction.is_armed());

    // MES named the first hung: it is reset and removed, and never mapped again.
    rig.hw.frames.clear();
    assert_eq!(rig.userq.kfd_reset_by_doorbell(&mut rig.hw, &mut rig.s, 0x404), Ok(FILE));
    assert_eq!(rig.hw.opcodes(), vec![8, 3]);
    assert_eq!(rig.userq.kfd_hung_doorbell(FILE), Some(0x406));
    assert_eq!(rig.userq.pending_release(0x404), Some(0x406));
    assert_eq!(rig.userq.pending_release(0x408), None);
    assert!(rig.userq.restore_pending().next().is_none());
    assert!(rig.userq.process(FILE).unwrap().eviction.is_armed());
    // SUSPEND_ALL took the second off without a hang: it is removed and counts unmapped.
    rig.userq.kfd_remove_by_doorbell(&mut rig.hw, &mut rig.s, 0x406).unwrap();
    assert_eq!(rig.userq.queue(second).unwrap().state, QueueState::Unmapped);
    assert!(rig.userq.process(FILE).unwrap().eviction.is_signaled());
    assert_eq!(rig.userq.pending_release(0x404), None);
    assert_eq!(rig.userq.restore_pending().next(), Some(FILE));

    rig.hw.frames.clear();
    let mut mapped = |_va: u64| true;
    let mut wptr = |_bo: BoId| Some(0x4000_2000);
    rig.userq.restore_process(&mut rig.hw, &mut rig.s, FILE, 0x7_0000_0001, &mut mapped, &mut wptr).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![2], "only the queue that was not reset returns");
    rig.userq.post_reset(&mut rig.hw, &mut rig.s, false).unwrap();
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Hung);
    assert_eq!(rig.userq.kfd_reset_by_doorbell(&mut rig.hw, &mut rig.s, 0x404), Ok(FILE), "a second reset is a no-op");
    assert_eq!(rig.hw.opcodes(), vec![2]);
}

// ---- KFD CRIU (M15 KF13): paused processes and MQD images

#[test]
fn kf13_paused_kfd_queues_stay_off_mes_and_keep_their_mqd_images() {
    use slate_xtx::userq::manager::KfdQueueDesc;

    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let mut desc = rig.desc(HW_IP_COMPUTE, 0x404);
    desc.kfd = Some(KfdQueueDesc { trap_en: true, ..KfdQueueDesc::default() });
    let (slot, queue_id) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Mapped);

    // PROCESS_INFO: the queue comes off MES; a checkpoint may read its MQD only then.
    let mut image = vec![0u8; slate_xtx::kfd::mqd::COMPUTE_MQD_BYTES as usize];
    assert_eq!(rig.userq.kfd_checkpoint_mqd(&mut rig.hw, FILE, queue_id, &mut image), Err(Error::InvalidArgument));
    rig.hw.frames.clear();
    rig.userq.kfd_pause(&mut rig.hw, &mut rig.s, FILE).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![3]);
    rig.userq.kfd_checkpoint_mqd(&mut rig.hw, FILE, queue_id, &mut image).unwrap();
    assert_eq!(u32::from_le_bytes(image[..4].try_into().unwrap()), 0xC031_0800, "the MQD header");

    // A queue made while paused (a restore) is not added, nor is anything mapped by an
    // eviction's restore.
    let mut desc = rig.desc(HW_IP_COMPUTE, 0x406);
    desc.kfd = Some(KfdQueueDesc { trap_en: true, ..KfdQueueDesc::default() });
    let (second, second_id) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();
    rig.userq.evict_process(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE, 10);
    let mut mapped = |_va: u64| true;
    let mut wptr = |_bo: BoId| Some(0x4000_2000);
    rig.userq.restore_process(&mut rig.hw, &mut rig.s, FILE, 0x7_0000_0001, &mut mapped, &mut wptr).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![3]);
    assert_eq!(rig.userq.queue(second).unwrap().state, QueueState::Unmapped);

    // The restored queue takes the image: the control stack kept inside the node's size,
    // its own doorbell and MQD base.
    let stack = mqd_v11::compute::CP_HQD_CNTL_STACK_OFFSET * 4;
    image[stack..stack + 4].copy_from_slice(&0x9000u32.to_le_bytes());
    rig.userq.kfd_restore_mqd(&mut rig.hw, FILE, second_id, &image, 0x8000).unwrap();
    assert_eq!(mqd_dword(&mut rig, second, mqd_v11::compute::CP_HQD_CNTL_STACK_SIZE), 0x8000);
    assert_eq!(mqd_dword(&mut rig, second, mqd_v11::compute::CP_HQD_CNTL_STACK_OFFSET), 0x8000);
    let doorbell = mqd_dword(&mut rig, second, mqd_v11::compute::CP_HQD_PQ_DOORBELL_CONTROL);
    assert_eq!((doorbell >> 2) & 0x0fff_ffff, 0x406);
    let base = rig.userq.queue(second).unwrap().desc.mqd.gpu_addr;
    assert_eq!(mqd_dword(&mut rig, second, mqd_v11::compute::CP_MQD_BASE_ADDR_LO), base as u32);
    assert_eq!(
        rig.userq.kfd_restore_mqd(&mut rig.hw, FILE, second_id, &image[..16], 0x8000),
        Err(Error::InvalidArgument)
    );

    // UNPAUSE maps both.
    rig.userq.kfd_unpause(&mut rig.hw, &mut rig.s, FILE).unwrap();
    assert_eq!(rig.hw.opcodes(), vec![3, 2, 2]);
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Mapped);
    assert_eq!(rig.userq.queue(second).unwrap().state, QueueState::Mapped);
}

#[test]
fn failed_unmap_retains_mqd_gang_and_proc_ctx_pages() {
    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let desc = rig.desc(HW_IP_COMPUTE, 0x410);
    let (slot, _) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();

    // MES refuses REMOVE_QUEUE (opcode 3): destroy must flag reset_needed and keep
    // mqd, gang_ctx and proc_ctx pinned out of the free list while MES is live.
    rig.hw.refuse.insert(3);
    let released = rig.userq.destroy(&mut rig.hw, &mut rig.s, &mut rig.objects, slot).unwrap();
    rig.hw.refuse.clear();
    assert!(released.reset_needed);
    assert_eq!(released.pages.iter().flatten().count(), 0);

    let closed = rig.userq.close_process(FILE).unwrap();
    assert_eq!(closed.pages.iter().flatten().count(), 0);
}

#[test]
fn kfd_mm_release_unmaps_queues_and_blocks_all_remaps() {
    use slate_xtx::userq::manager::KfdQueueDesc;

    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let mut desc = rig.desc(HW_IP_COMPUTE, 0x420);
    desc.kfd = Some(KfdQueueDesc { trap_en: true, ..KfdQueueDesc::default() });
    let (slot, queue_id) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Mapped);
    assert!(rig.userq.file_has_live_hw_queues(FILE));

    // MMU_NOTIFY_RELEASE: queues come off MES immediately and eviction shuts down.
    rig.hw.frames.clear();
    let failed = rig.userq.kfd_release_mm(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE);
    assert!(!failed);
    assert_eq!(rig.hw.opcodes(), vec![3]);
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Unmapped);
    assert!(!rig.userq.file_has_live_hw_queues(FILE));
    assert!(rig.userq.process(FILE).unwrap().kfd_mm_released);
    assert!(rig.userq.process(FILE).unwrap().eviction.is_shutdown());
    assert!(rig.userq.restore_pending().next().is_none());

    // No path may ever map or restore queues of a process whose mm was released.
    rig.hw.frames.clear();
    let mut mapped = |_va: u64| true;
    let mut wptr = |_bo: BoId| Some(0x4000_2000);
    rig.userq.restore_process(&mut rig.hw, &mut rig.s, FILE, 0x7_0000_0001, &mut mapped, &mut wptr).unwrap();
    rig.userq.map(&mut rig.hw, &mut rig.s, slot).unwrap();
    rig.userq.kfd_unpause(&mut rig.hw, &mut rig.s, FILE).unwrap();
    rig.userq.resume(&mut rig.hw, &mut rig.s, false).unwrap();
    rig.userq.post_reset(&mut rig.hw, &mut rig.s, false).unwrap();
    assert_eq!(rig.hw.opcodes(), Vec::<u32>::new());
    assert_eq!(rig.userq.queue(slot).unwrap().state, QueueState::Unmapped);
    assert_eq!(rig.userq.kfd_update(&mut rig.hw, &mut rig.s, FILE, queue_id, |_| Ok(())), Err(Error::NoProcess));

    let mut second = rig.desc(HW_IP_COMPUTE, 0x422);
    second.kfd = Some(KfdQueueDesc { trap_en: true, ..KfdQueueDesc::default() });
    assert_eq!(rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, second), Err(Error::NoProcess));
}

#[test]
fn kfd_mm_release_failed_unmap_stays_off_after_post_reset() {
    use slate_xtx::userq::manager::KfdQueueDesc;

    let _guard = serial();
    let mut rig = Rig::new();
    rig.open();
    let mut desc = rig.desc(HW_IP_COMPUTE, 0x424);
    desc.kfd = Some(KfdQueueDesc { trap_en: true, ..KfdQueueDesc::default() });
    let (_slot, _) = rig.userq.insert(&mut rig.hw, &mut rig.s, &mut rig.objects, desc).unwrap();

    // MES refuses REMOVE_QUEUE during MMU_NOTIFY_RELEASE: queue stays release_pending
    // so the caller knows hardware has not confirmed release yet.
    rig.hw.frames.clear();
    rig.hw.refuse.insert(3);
    let failed = rig.userq.kfd_release_mm(&mut rig.hw, &mut rig.s, &mut rig.objects, FILE);
    rig.hw.refuse.clear();
    assert!(failed);
    assert!(rig.userq.file_has_live_hw_queues(FILE));
    assert!(rig.userq.process(FILE).unwrap().kfd_mm_released);

    // Full GPU reset completes: post_reset confirms release, shuts down eviction, and
    // MUST NOT remap the released process's queue back onto MES.
    rig.hw.frames.clear();
    rig.userq.post_reset(&mut rig.hw, &mut rig.s, false).unwrap();
    assert_eq!(rig.hw.opcodes(), Vec::<u32>::new());
    assert!(!rig.userq.file_has_live_hw_queues(FILE));
    assert!(rig.userq.process(FILE).unwrap().eviction.is_shutdown());
    assert!(rig.userq.restore_pending().next().is_none());
}
