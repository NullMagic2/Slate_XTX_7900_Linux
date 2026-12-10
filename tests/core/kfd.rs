//! Module: tests::core::kfd
//! Purpose: unit suite for slate_xtx::kfd and uapi::kfd (M15, KF01-KF12): the ioctl
//! table against kfd_ioctl.h, the topology against amdgpu's on the reference card,
//! MQDs, CU masks, events and waits, interrupt decoding, the process tables and the
//! debugger (exceptions, debug registers, suspend and resume, snapshots).
//! Created: 2026-12-09
//! Architecture: pure logic over a VRAM double in this file and the captured amdgpu
//! topology in tests/fixtures/kfd; selected with test.sh core:unit kfd.

use std::collections::HashMap;

use slate_xtx::device::discovery::{GcCaches, GcInfo};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::ih6::IvEntry;
use slate_xtx::ip::mqd_v11::{compute as m, sdma as ms};
use slate_xtx::kfd::events::{self, Event, EventState, SignalPage, EVENT_TABLE_ENTRIES, UNSIGNALED_EVENT_SLOT};
use slate_xtx::kfd::interrupt::{filter, KfdIrq, KfdIrqKind, KfdIrqQueue, KFD_IRQ_QUEUE};
use slate_xtx::kfd::mqd::{self, CuLayout, MqdQueue, ALL_CUS};
use slate_xtx::kfd::process::{self, Doorbells, KfdProcesses, SdmaSlots, DOORBELL_MIRROR_OFFSET};
use slate_xtx::kfd::topology::{self, CpuFacts, GpuIdInputs, TopologyFacts, TopologyFile};
use slate_xtx::memory::bo::{create, BoId, DOMAIN_GTT, DOMAIN_VRAM};
use slate_xtx::submit::GpuMemory;
use slate_xtx::uapi::kfd::{self as uapi, alloc_flags, KfdIoctl, QueueArgs, QueueFormat, QueueKind};

/// _IOC numbers of every AMDKFD_IOC_* in kfd_ioctl.h 1.23 (computed by compiling it).
const HEADER_COMMANDS: [u32; 40] = [
    0x80084b01, 0xc0604b02, 0xc0084b03, 0x40204b04, 0xc0284b05, 0x81904b06, 0x40184b07, 0xc0204b08, 0x40084b09,
    0x40084b0a, 0x40084b0b, 0xc0184b0c, 0x40084b0d, 0x40084b0e, 0x40104b0f, 0x40104b10, 0xc0104b11, 0xc0284b12,
    0x40184b13, 0xc0104b14, 0x40084b15, 0xc0284b16, 0x40084b17, 0xc0184b18, 0xc0184b19, 0x40104b1a, 0xc0184b1b,
    0xc0204b1c, 0xc0184b1d, 0xc0104b1e, 0xc0084b1f, 0xc0184b20, 0xc0044b21, 0xc0384b22, 0xc0104b23, 0xc0104b24,
    0xc0104b25, 0xc0204b26, 0x00004b27, 0xc0104b28,
];

#[test]
fn every_command_matches_kfd_ioctl_h() {
    for cmd in HEADER_COMMANDS {
        let number = cmd & 0xff;
        let size = (cmd >> 16) & 0x3fff;
        let dir = cmd >> 30;
        let command = uapi::command_of(number).unwrap();

        assert_eq!(command.ioctl as u32, number);
        assert_eq!((command.size, command.dir), (size, dir), "command {number:#x}");

        let shape = uapi::shape(number);
        assert_ne!(shape & uapi::SHAPE_VALID, 0);
        assert_eq!(shape & uapi::SIZE_MASK, size);
        assert_eq!(shape >> uapi::DIR_SHIFT, dir);
    }

    assert_eq!(uapi::shape(0), 0);
    assert_eq!(uapi::shape(uapi::COMMAND_END), 0);
    assert!(uapi::command_of(0x27).is_some_and(|command| command.ioctl == KfdIoctl::CreateProcess));
    assert_eq!((uapi::IOCTL_MAJOR_VERSION, uapi::IOCTL_MINOR_VERSION), (1, 23));
}

// ---- topology

/// The reference card: 6 SEs of 2 SAs with 8 CUs each, all active.
fn reference_facts() -> TopologyFacts {
    TopologyFacts {
        gpu_id: 0,
        gc: GcInfo {
            max_shader_engines: 6,
            max_cu_per_sh: 8,
            max_sh_per_se: 2,
            wave_front_size: 32,
            max_waves_per_simd: 16,
            max_scratch_slots_per_cu: 32,
            ..GcInfo::default()
        },
        caches: GcCaches {
            tcp_l1_size: 32,
            num_sqc_per_wgp: 1,
            l1_instruction_cache_size_per_sqc: 32,
            l1_data_cache_size_per_sqc: 16,
            gl1c_per_sa: 1,
            gl1c_size_per_instance: 256,
            gl2c_per_gpu: 6144,
            ..GcCaches::default()
        },
        cu_bitmap: [[0xff; 4]; 4],
        active_cu: 96,
        mall_size: 96 << 20,
        vendor_id: 0x1002,
        device_id: 0x744c,
        rev_id: 0xc8,
        location_id: 0x300,
        domain: 0,
        drm_render_minor: 128,
        max_engine_clk_mhz: 2371,
        local_mem_bytes: 22 << 30,
        large_bar: true,
        vram_width: 384,
        mem_clk_max_mhz: 1249,
        mec_fw_version: 2680,
        sdma_fw_version: 27,
        capability: 0,
        capability2: 0,
        debug_prop: 0,
        unique_id: 0,
        pcie_max_bandwidth: 16000,
        pcie_atomics: true,
        cpu: CpuFacts {
            cores: 16,
            ram_bytes: 64 << 30,
            max_clock_mhz: 5177,
            mem_width: 64,
            mem_clock_mhz: 3600,
            ..CpuFacts::default()
        },
    }
}

/// The "== name" sections of the captured amdgpu topology.
fn fixture() -> HashMap<String, String> {
    let text = include_str!("../fixtures/kfd/navi31_amdgpu_topology.txt");
    let mut sections = HashMap::new();
    let mut current: Option<(String, String)> = None;

    for line in text.lines().filter(|line| !line.starts_with('#')) {
        if let Some(name) = line.strip_prefix("== ") {
            if let Some((key, body)) = current.take() {
                sections.insert(key, body);
            }
            current = Some((name.to_string(), String::new()));
        } else if let Some((_, body)) = current.as_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some((key, body)) = current {
        sections.insert(key, body);
    }

    sections
}

fn show(facts: &TopologyFacts, file: TopologyFile, node: u32, index: u32) -> String {
    let mut text = String::new();
    topology::show(&mut text, facts, 1, file, node, index).unwrap();
    text
}

#[test]
fn caches_match_amdgpus_topology_of_the_reference_card() {
    let facts = reference_facts();
    let sections = fixture();

    assert_eq!(topology::cache_count(&facts, topology::GPU_NODE), 206);
    assert_eq!(topology::cache_count(&facts, topology::CPU_NODE), 0);

    for index in [0u32, 1, 95, 96, 143, 144, 191, 192, 203, 204, 205] {
        let expected = &sections[&format!("cache {index}")];
        assert_eq!(&show(&facts, TopologyFile::Cache, topology::GPU_NODE, index), expected, "cache {index}");
    }
}

#[test]
fn node_properties_match_amdgpu_where_the_hardware_decides() {
    let facts = reference_facts();
    let ours = show(&facts, TopologyFile::NodeProperties, topology::GPU_NODE, 0);
    let theirs = &fixture()["properties"];
    let value = |text: &str, key: &str| {
        text.lines().find_map(|line| line.strip_prefix(key).and_then(|rest| rest.strip_prefix(' '))).map(str::to_string)
    };

    for key in [
        "simd_count",
        "caches_count",
        "simd_id_base",
        "max_waves_per_simd",
        "lds_size_in_kb",
        "num_gws",
        "wave_front_size",
        "array_count",
        "simd_arrays_per_engine",
        "cu_per_simd_array",
        "simd_per_cu",
        "max_slots_scratch_cu",
        "gfx_target_version",
        "vendor_id",
        "device_id",
        "location_id",
        "drm_render_minor",
        "num_sdma_engines",
        "num_sdma_queues_per_engine",
        "num_cp_queues",
        "cwsr_size",
        "ctl_stack_size",
        "max_engine_clk_fcompute",
        "fw_version",
        "sdma_fw_version",
        "num_xcc",
    ] {
        assert_eq!(value(&ours, key), value(theirs, key), "{key}");
    }

    // Without the debugger (KF12) and SVM (KF11) bits nothing of either is advertised.
    let (capability, _) = topology::capabilities(0xc8, false, false, false, false);
    assert_eq!(capability & topology::cap::SVMAPI_SUPPORTED, 0);
    assert_eq!(capability & topology::cap::TRAP_DEBUG_SUPPORT, 0);
    let (full, debug_prop) = topology::capabilities(0xc8, true, true, true, true);
    let amdgpu: u32 = value(theirs, "capability").unwrap().parse().unwrap();
    // The fixture's 7.0 kernel predates per-queue reset on GC 11.0.0; 7.4-rc6 sets it.
    let amdgpu = amdgpu | topology::cap::PER_QUEUE_RESET_SUPPORTED;
    assert_eq!(full & !topology::cap::ASIC_REVISION_MASK, amdgpu & !topology::cap::ASIC_REVISION_MASK);
    assert_eq!(debug_prop.to_string(), value(theirs, "debug_prop").unwrap());
}

#[test]
fn context_save_sizes_follow_kfd_queue_ctx_save_restore_size() {
    let sizes = topology::cwsr_sizes(96);
    assert_eq!((sizes.ctl_stack_size, sizes.cwsr_size), (40960, 46047232));
    assert_eq!(sizes.debug_memory_size, 96 * 32 * 32);
    assert_eq!(sizes.eop_buffer_size, 4096);
}

#[test]
fn gpu_id_is_the_crc16_of_the_pci_identity() {
    // amdgpu's id for the reference card with its local memory size.
    let inputs = GpuIdInputs {
        devfn: 0,
        subsystem_vendor: 0x1da2,
        subsystem_device: 0x471e,
        domain: 0,
        device: 0x744c,
        bus: 3,
        local_mem_size: 25753026560,
    };
    let expected: u32 = fixture()["gpu_id"].trim().parse().unwrap();
    assert_eq!(topology::generate_gpu_id(&inputs), expected);
}

#[test]
fn cpu_node_and_links_describe_the_pcie_path() {
    let facts = reference_facts();
    let node = show(&facts, TopologyFile::NodeProperties, topology::CPU_NODE, 0);
    assert!(node.contains("cpu_cores_count 16\n"));
    assert!(node.contains("simd_count 0\n"));
    assert!(node.ends_with("max_engine_clk_ccompute 5177\n"));

    let link = show(&facts, TopologyFile::IoLink, topology::GPU_NODE, 0);
    assert!(link.contains("node_from 1\nnode_to 0\n") && link.ends_with("flags 1\n"));
    let back = show(&facts, TopologyFile::IoLink, topology::CPU_NODE, 0);
    assert!(back.contains("node_from 0\nnode_to 1\n") && back.ends_with("flags 3\n"));

    let bank = show(&facts, TopologyFile::MemBank, topology::GPU_NODE, 0);
    assert_eq!(bank, format!("heap_type 1\nsize_in_bytes {}\nflags 0\nwidth 384\nmem_clk_max 1249\n", 22u64 << 30));
    assert_eq!(show(&facts, TopologyFile::NodeName, topology::GPU_NODE, 0), "ip discovery\n");
    assert_eq!(topology::pcie_bandwidth_mbytes(4, 16), 32000);

    let mut text = String::new();
    assert!(topology::show(&mut text, &facts, 1, TopologyFile::Cache, topology::GPU_NODE, 206).is_err());
    assert!(topology::show(&mut text, &facts, 1, TopologyFile::NodeProperties, 2, 0).is_err());
}

// ---- queue arguments and MQDs

fn create_args(queue_type: u32, ring_size: u32) -> Vec<u8> {
    use uapi::create_queue as f;
    let mut arg = vec![0u8; 96];
    let put32 = |arg: &mut Vec<u8>, at: usize, value: u32| arg[at..at + 4].copy_from_slice(&value.to_le_bytes());
    let put64 = |arg: &mut Vec<u8>, at: usize, value: u64| arg[at..at + 8].copy_from_slice(&value.to_le_bytes());
    put64(&mut arg, f::RING_BASE_ADDRESS, 0x7f00_0000_0000);
    put64(&mut arg, f::WRITE_POINTER_ADDRESS, 0x7f00_0010_0038);
    put64(&mut arg, f::READ_POINTER_ADDRESS, 0x7f00_0010_0080);
    put32(&mut arg, f::RING_SIZE, ring_size);
    put32(&mut arg, f::QUEUE_TYPE, queue_type);
    put32(&mut arg, f::QUEUE_PERCENTAGE, 100);
    put32(&mut arg, f::QUEUE_PRIORITY, 7);
    arg
}

#[test]
fn queue_arguments_follow_set_queue_properties_from_user() {
    let mut arg = create_args(uapi::QUEUE_TYPE_COMPUTE_AQL, 0x10000);
    let args = QueueArgs::parse(&mut arg).unwrap();
    assert_eq!(
        (args.kind, args.format, args.queue_size, args.priority),
        (QueueKind::Compute, QueueFormat::Aql, 0x10000, 7)
    );

    // A small ring is clamped, and the clamp is written back.
    let mut arg = create_args(uapi::QUEUE_TYPE_SDMA, 256);
    assert_eq!(QueueArgs::parse(&mut arg).unwrap().queue_size, 1024);
    assert_eq!(u32::from_le_bytes(arg[32..36].try_into().unwrap()), 1024);

    assert_eq!(QueueArgs::parse(&mut create_args(uapi::QUEUE_TYPE_COMPUTE, 3000)), Err(Error::InvalidArgument));
    assert_eq!(QueueArgs::parse(&mut create_args(9, 4096)), Err(Error::KernelNotSupported));
    let mut arg = create_args(uapi::QUEUE_TYPE_COMPUTE, 4096);
    arg[48..52].copy_from_slice(&16u32.to_le_bytes());
    assert_eq!(QueueArgs::parse(&mut arg), Err(Error::InvalidArgument));
    let mut arg = create_args(uapi::QUEUE_TYPE_COMPUTE, 4096);
    arg[16..24].copy_from_slice(&(1u64 << 48).to_le_bytes());
    assert_eq!(QueueArgs::parse(&mut arg), Err(Error::Fault));
}

/// Plain VRAM for the MQD writers.
struct Vram(Vec<u8>);

impl GpuMemory for Vram {
    fn reserve_vram(&mut self, _size: u64, _align: u64) -> Result<u64> {
        Ok(0)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.0[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        bytes.copy_from_slice(&self.0[offset as usize..offset as usize + bytes.len()]);
        Ok(())
    }

    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        for index in 0..count {
            self.write_vram(offset + index * 8, &value.to_le_bytes())?;
        }
        Ok(())
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        0x80_0000_0000 + offset
    }

    fn write_doorbell32(&mut self, _index: u32, _value: u32) -> Result<()> {
        Ok(())
    }

    fn write_doorbell64(&mut self, _index: u32, _value: u64) -> Result<()> {
        Ok(())
    }
}

impl Vram {
    fn dword(&self, index: usize) -> u32 {
        u32::from_le_bytes(self.0[index * 4..index * 4 + 4].try_into().unwrap())
    }
}

fn aql_queue() -> MqdQueue {
    MqdQueue {
        aql: true,
        queue_address: 0x7f00_0000_0000,
        queue_size: 0x10000,
        read_ptr: 0x7f00_0010_0080,
        write_ptr: 0x7f00_0010_0038,
        doorbell_index: 0x1000,
        eop_address: 0x7f00_0020_0000,
        eop_size: 4096,
        ctx_save_restore_address: 0x7f00_4000_0000,
        ctx_save_restore_size: 46047232,
        ctl_stack_size: 40960,
        priority: 15,
        se_mask: ALL_CUS,
        sdma_engine_id: 0,
        sdma_queue_id: 0,
        perfcount: false,
    }
}

#[test]
fn compute_mqd_follows_kfd_mqd_manager_v11() {
    let mut vram = Vram(vec![0xaa; 8192]);
    mqd::write_compute(&mut vram, 0, 0x80_0000_0000, &aql_queue(), 2680).unwrap();

    assert_eq!(vram.dword(m::HEADER), 0xC031_0800);
    assert_eq!(vram.dword(m::CP_HQD_AQL_CONTROL), 1);
    // 0x10000 bytes: log2 of the dword count less one; AQL adds NO_UPDATE_RPTR,
    // SLOT_BASED_WPTR 2 and QUEUE_FULL_EN on top of RPTR_BLOCK_SIZE 5 and UNORD_DISPATCH.
    assert_eq!(vram.dword(m::CP_HQD_PQ_CONTROL), 13 | 5 << 8 | 1 << 28 | 1 << 27 | 2 << 18 | 1 << 14);
    assert_eq!(vram.dword(m::CP_HQD_PQ_DOORBELL_CONTROL), 0x1000 << 2 | 1 << 1);
    assert_eq!(vram.dword(m::CP_HQD_EOP_CONTROL), 9);
    assert_eq!(vram.dword(m::CP_HQD_CTX_SAVE_SIZE), 46047232);
    assert_eq!(vram.dword(m::CP_HQD_CNTL_STACK_SIZE), 40960);
    assert_eq!(vram.dword(m::CP_HQD_WG_STATE_OFFSET), 40960);
    assert_eq!(vram.dword(m::CP_HQD_HQ_STATUS0), 1 << 14 | 1 << 29);
    assert_eq!(vram.dword(m::CP_HQD_PIPE_PRIORITY), 2);
    assert_eq!(vram.dword(m::CP_HQD_PERSISTENT_STATE), 1 | 0x55 << 8 | 1 << 30);
    assert_eq!(vram.dword(m::COMPUTE_STATIC_THREAD_MGMT_SE7), u32::MAX);
    assert_eq!(vram.dword(m::CP_HQD_PQ_BASE_LO), (0x7f00_0000_0000u64 >> 8) as u32);
    assert_eq!(vram.dword(m::CP_HQD_VMID), 0);

    // Old MEC firmware gets no atomics acknowledgement; a PM4 queue no AQL bits.
    let pm4 = MqdQueue { aql: false, ..aql_queue() };
    mqd::write_compute(&mut vram, 0, 0x80_0000_0000, &pm4, 400).unwrap();
    assert_eq!(vram.dword(m::CP_HQD_HQ_STATUS0), 1 << 14);
    assert_eq!(vram.dword(m::CP_HQD_AQL_CONTROL), 0);
    assert!(mqd::write_compute(&mut vram, 0, 0, &MqdQueue { queue_size: 3000, ..aql_queue() }, 2680).is_err());

    // The wave state after a save: the stack grew down 0x100, the data up 0x2000.
    vram.write_vram(m::CP_HQD_CNTL_STACK_OFFSET as u64 * 4, &(40960u32 - 0x100).to_le_bytes()).unwrap();
    vram.write_vram(m::CP_HQD_WG_STATE_OFFSET as u64 * 4, &(40960u32 + 0x2000).to_le_bytes()).unwrap();
    let state = mqd::read_wave_state(&mut vram, 0).unwrap();
    assert_eq!((state.ctl_stack_used_size, state.save_area_used_size), (0x100, 0x2000));
}

#[test]
fn sdma_mqd_follows_update_mqd_sdma() {
    let mut vram = Vram(vec![0xaa; 4096]);
    let queue = MqdQueue {
        aql: false,
        queue_size: 0x1000,
        sdma_engine_id: 1,
        sdma_queue_id: 3,
        doorbell_index: 0x30a,
        ..aql_queue()
    };
    mqd::write_sdma(&mut vram, 0, 4096, &queue).unwrap();

    assert_eq!(vram.dword(ms::SDMAX_RLCX_RB_CNTL), 10 << 1 | 1 << 12 | 6 << 16 | 1 << 11);
    assert_eq!(vram.dword(ms::SDMAX_RLCX_DOORBELL_OFFSET), 0x30a << 2);
    assert_eq!(vram.dword(ms::SDMAX_RLCX_SCHED_CNTL), 32 << 8);
    assert_eq!((vram.dword(ms::SDMA_ENGINE_ID), vram.dword(ms::SDMA_QUEUE_ID)), (1, 3));
    assert_eq!(vram.dword(ms::SDMAX_RLCX_DUMMY_REG), 0xf);
    assert_eq!(vram.dword(1000), 0, "the whole page is cleared under MES");
}

#[test]
fn cu_masks_spread_over_engines_then_arrays() {
    let layout = CuLayout { shader_engines: 6, sh_per_se: 2, active_cus: 96, cu_bitmap: [[0xff; 4]; 4] };

    // Every CU: both halves of each SE get all 8 CUs.
    assert_eq!(mqd::map_cu_mask(&layout, &[u32::MAX; 3], 96)[..6], [0x00ff_00ff; 6]);
    // The first pair of bits goes to SE0 SH0's first WGP, the next pair to SE1.
    let mask = mqd::map_cu_mask(&layout, &[0b0011], 32);
    assert_eq!(mask[0], 0b11);
    assert_eq!(mask[1], 0);
    let mask = mqd::map_cu_mask(&layout, &[0b1100], 32);
    assert_eq!((mask[0], mask[1]), (0, 0b11));
}

// ---- events

/// An event page in plain memory.
struct Page(Vec<u64>);

impl SignalPage for Page {
    fn read_slot(&mut self, id: u32) -> Result<u64> {
        self.0.get(id as usize).copied().ok_or(Error::InvalidArgument)
    }

    fn write_slot(&mut self, id: u32, value: u64) -> Result<()> {
        *self.0.get_mut(id as usize).ok_or(Error::InvalidArgument)? = value;
        Ok(())
    }
}

fn event_setup() -> (EventState, Vec<Event>, Page) {
    let mut table = vec![Event::EMPTY; EVENT_TABLE_ENTRIES];
    let mut state = EventState::init(&mut table);
    let mut page = Page(vec![0; uapi::SIGNAL_EVENT_LIMIT as usize]);
    state.set_page(&mut page, 0x5678_0000_0003, uapi::SIGNAL_EVENT_LIMIT as u64 * 8).unwrap();
    (state, table, page)
}

#[test]
fn signal_events_take_slots_from_the_event_page() {
    let mut table = vec![Event::EMPTY; EVENT_TABLE_ENTRIES];
    let mut state = EventState::init(&mut table);
    let mut page = Page(vec![0; 4096]);

    // Without a page, signal events cannot be made; exception events can.
    assert_eq!(state.create(&mut table, &mut page, uapi::EVENT_SIGNAL, true).unwrap_err(), Error::OutOfMemory);
    let other = state.create(&mut table, &mut page, uapi::EVENT_MEMORY, false).unwrap();
    assert_eq!((other.id, other.page_offset), (events::FIRST_NONSIGNAL_EVENT_ID, 0));

    assert_eq!(state.set_page(&mut page, 1, 4095), Err(Error::InvalidArgument));
    state.set_page(&mut page, 1, 32768).unwrap();
    assert!(page.0.iter().all(|slot| *slot == UNSIGNALED_EVENT_SLOT));

    let first = state.create(&mut table, &mut page, uapi::EVENT_SIGNAL, true).unwrap();
    assert_eq!((first.id, first.slot, first.page_offset), (1, 1, uapi::MMAP_TYPE_EVENTS), "id 0 is reserved");
    state.destroy(&mut table, first.id).unwrap();
    assert_eq!(state.destroy(&mut table, first.id), Err(Error::InvalidArgument));
    assert_eq!(state.destroy(&mut table, 0), Err(Error::InvalidArgument));
}

#[test]
fn waits_see_interrupt_signals_and_auto_reset() {
    let (mut state, mut table, mut page) = event_setup();
    let id = state.create(&mut table, &mut page, uapi::EVENT_SIGNAL, true).unwrap().id;

    let mut waiters = [events::init_waiter(&mut table, id, 0).unwrap()];
    assert_eq!(events::test_condition(&table, &waiters, false), uapi::WAIT_TIMEOUT);

    // The CP wrote the slot and raised an EOP with the event id.
    page.0[id as usize] = 7;
    assert_eq!(events::signal_interrupt(&state, &mut table, &mut page, id, 32).unwrap(), 1);
    assert_eq!(page.0[id as usize], UNSIGNALED_EVENT_SLOT, "acknowledged");
    events::refresh(&table, &mut waiters);
    assert_eq!(events::test_condition(&table, &waiters, false), uapi::WAIT_COMPLETE);
    // Auto-reset with a waiter: the event did not stay signalled.
    assert!(!table[id as usize].signaled);
    events::release_waiters(&mut table, &waiters, false);
    assert_eq!(table[id as usize].waiters, 0);

    // A CPU set with nobody waiting stays signalled until a wait consumes it.
    events::cpu_set(&mut table, id).unwrap();
    let waiter = events::init_waiter(&mut table, id, 0).unwrap();
    assert!(waiter.activated && !table[id as usize].signaled);

    // A bogus context id falls back to scanning every slot.
    let second = state.create(&mut table, &mut page, uapi::EVENT_SIGNAL, false).unwrap().id;
    page.0[second as usize] = 1;
    assert_eq!(events::signal_interrupt(&state, &mut table, &mut page, 4000, 32).unwrap(), 1);
    assert!(table[second as usize].signaled);

    // Destroying an event fails its waiters.
    let mut waiters = [events::init_waiter(&mut table, id, 0).unwrap()];
    state.destroy(&mut table, id).unwrap();
    events::refresh(&table, &mut waiters);
    assert_eq!(events::test_condition(&table, &waiters, true), uapi::WAIT_FAIL);
}

#[test]
fn event_ages_and_exception_data_reach_the_waiter() {
    let (mut state, mut table, mut page) = event_setup();
    let id = state.create(&mut table, &mut page, uapi::EVENT_SIGNAL, false).unwrap().id;

    // last_event_age differs from the event's: the wait completes at once.
    let waiter = events::init_waiter(&mut table, id, 5).unwrap();
    assert!(waiter.activated && waiter.age_enabled);
    let mut out = [0u8; uapi::EVENT_DATA_BYTES];
    assert_eq!(events::signaled_data(&table, &waiter, &mut out).unwrap(), Some((0, 8)));
    assert_eq!(u64::from_le_bytes(out[..8].try_into().unwrap()), 1);

    let memory = state.create(&mut table, &mut page, uapi::EVENT_MEMORY, false).unwrap().id;
    let mut waiters = [events::init_waiter(&mut table, memory, 0).unwrap()];
    let data = events::memory_exception(0x1234_5000, 22753, true, false);
    assert!(events::signal_by_type(&mut table, uapi::EVENT_MEMORY, Some(&data)));
    events::refresh(&table, &mut waiters);
    assert_eq!(events::signaled_data(&table, &waiters[0], &mut out).unwrap(), Some((0, 32)));
    assert_eq!(u64::from_le_bytes(out[16..24].try_into().unwrap()), 0x1234_5000);
    assert!(!events::signal_by_type(&mut table, uapi::EVENT_HW_EXCEPTION, None), "no such event");
    assert_eq!(events::cpu_set(&mut table, memory), Err(Error::InvalidArgument), "only signal events are CPU-set");
}

// ---- interrupts

fn vector(client: u32, source: u32, pasid: u32, data0: u32) -> IvEntry {
    IvEntry { client_id: client, src_id: source, pasid, src_data: [data0, 0, 0, 0], ..IvEntry::default() }
}

#[test]
fn interrupts_for_kfd_are_picked_and_decoded() {
    const GRBM_CP: u32 = 0x14;
    const EOP: u32 = 181;

    assert_eq!(
        filter(&vector(GRBM_CP, EOP, 3, 42)),
        Some(KfdIrq { pasid: 3, kind: KfdIrqKind::Signal { partial_id: 42, valid_bits: 32 } })
    );
    assert_eq!(filter(&vector(GRBM_CP, EOP, 0, 42)), None, "kernel rings carry no PASID");
    assert_eq!(filter(&vector(GRBM_CP, EOP, 3, 0x0100_0000)), None, "MES queue fences are not KFD's");

    let mut fault = vector(0x12, 0, 4, 0x12345);
    fault.src_data[1] = 0x7;
    fault.ring_id = 0x08 | 0x20;
    assert_eq!(
        filter(&fault),
        Some(KfdIrq {
            pasid: 4,
            kind: KfdIrqKind::VmFault { va: 0x7_0001_2345 << 12, not_present: true, write: true }
        })
    );

    let mut queue = KfdIrqQueue::EMPTY;
    let irq = KfdIrq { pasid: 1, kind: KfdIrqKind::Signal { partial_id: 1, valid_bits: 32 } };
    queue.push(irq);
    queue.push(irq);
    for pasid in 2..40 {
        queue.push(KfdIrq { pasid, ..irq });
    }
    let mut out = [None; KFD_IRQ_QUEUE];
    assert!(queue.drain(&mut out), "a full queue reports the loss");
    assert_eq!(out.iter().flatten().count(), KFD_IRQ_QUEUE);
    assert_eq!(out[1].unwrap().pasid, 2, "duplicates merge");
    assert!(queue.is_empty());
}

// ---- processes

#[test]
fn processes_are_one_per_address_space() {
    let mut table = KfdProcesses::EMPTY;
    let (slot, created) = table.open(0x1000, 77).unwrap();
    assert!(created);
    assert_eq!(table.open(0x1000, 77).unwrap(), (slot, false));
    let generation = table.processes[slot].generation;

    assert!(!table.close(slot));
    assert!(table.close(slot), "the last close tears down");
    table.forget(slot);
    assert!(table.get(slot, generation).is_none());
    let (again, _) = table.open(0x1000, 77).unwrap();
    assert_ne!(table.processes[again].generation, generation, "a reused slot is a new process");
}

#[test]
fn doorbells_keep_the_non_cp_range_free() {
    let mut doorbells = Doorbells::new(BoId::default(), 1, 0x800);
    let mut ids = Vec::new();
    for _ in 0..300 {
        ids.push(doorbells.alloc_cp().unwrap());
    }
    assert_eq!(ids[255], 255);
    assert_eq!(ids[256], process::NON_CP_DOORBELLS_END + 1, "0x100..0x18f are SDMA, IH and VCN");
    assert_eq!(doorbells.dword_index(3), 0x800 + 6);

    doorbells.free(ids[0], QueueKind::Compute);
    assert_eq!(doorbells.alloc_cp().unwrap(), 0);

    assert_eq!(process::sdma_doorbell_id(0, 0).unwrap(), 0x100);
    assert_eq!(process::sdma_doorbell_id(1, 3).unwrap(), 0x10a + DOORBELL_MIRROR_OFFSET + 1);
    let mut slots = SdmaSlots::default();
    assert_eq!(slots.alloc(None).unwrap(), (0, 0));
    assert_eq!(slots.alloc(None).unwrap(), (1, 0));
    assert_eq!(slots.alloc(Some(1)).unwrap(), (1, 1));
}

#[test]
fn apertures_and_allocations_follow_gfx9_and_later() {
    let apertures = process::apertures(22753, 1 << 36);
    assert_eq!((apertures.lds_base, apertures.lds_limit), (1 << 48, (1 << 48) | 0xffff_ffff));
    assert_eq!((apertures.scratch_base, apertures.scratch_limit), (2 << 48, (2 << 48) | 0xffff_ffff));
    assert_eq!((apertures.gpuvm_base, apertures.gpuvm_limit), (1 << 16, (1 << 47) - 1));
    assert_eq!(process::cwsr_base(1 << 36), (1u64 << 48) - (4 << 20) - (1 << 16));

    let vram = process::gem_plan(alloc_flags::VRAM | alloc_flags::PUBLIC).unwrap();
    assert_eq!(vram.domain, DOMAIN_VRAM);
    assert_ne!(vram.flags & create::CPU_ACCESS_REQUIRED, 0);
    assert_ne!(vram.flags & create::VRAM_WIPE_ON_RELEASE, 0);
    assert_ne!(process::gem_plan(alloc_flags::VRAM).unwrap().flags & create::NO_CPU_ACCESS, 0);
    assert_eq!(process::gem_plan(alloc_flags::GTT | alloc_flags::UNCACHED).unwrap().domain, DOMAIN_GTT);
    assert_eq!(process::gem_plan(alloc_flags::USERPTR), Err(Error::InvalidArgument));

    let mut arg = vec![0u8; 40];
    arg[8..16].copy_from_slice(&4096u64.to_le_bytes());
    arg[36..40].copy_from_slice(&(alloc_flags::VRAM | alloc_flags::GTT).to_le_bytes());
    assert_eq!(uapi::AllocArgs::parse(&arg), Err(Error::InvalidArgument), "one memory type only");
    assert_eq!(uapi::make_handle(22753, 9) >> 32, 22753);
}

// ---- round 2

#[test]
fn smi_lines_follow_the_kfd_event_formats() {
    use slate_xtx::kfd::smi;

    let mut comm = [0u8; smi::COMM_BYTES];
    comm[..7].copy_from_slice(b"python3");
    assert_eq!(smi::process(true, 0x1234, &comm).as_bytes(), b"c 1234 python3\n");
    assert_eq!(smi::process(false, 0x1234, &comm).as_bytes(), b"d 1234 python3\n");
    assert_eq!(smi::vm_fault(0x99, &comm).as_bytes(), b"1 99:python3\n");
    let ring = smi::ResetCause::Job(Some("comp_1.0.0"));
    assert_eq!(smi::gpu_reset(false, 3, ring).as_bytes(), b"3 3 job hang on ring:comp_1.0.0\n");
    assert_eq!(smi::gpu_reset(false, 4, smi::ResetCause::Hws).as_bytes(), b"3 4 HWS hang\n");
    assert_eq!(smi::gpu_reset(true, 4, smi::ResetCause::None).as_bytes(), b"4 4 \n");
    assert_eq!(smi::queue_eviction(77, 42, 0x58e1, smi::EVICTION_TRIGGER_TTM).as_bytes(), b"9 77 -42 58e1 2\n");
    assert_eq!(smi::queue_eviction(78, 42, 0x58e1, smi::EVICTION_TRIGGER_USERPTR).as_bytes(), b"9 78 -42 58e1 1\n");
    assert_eq!(smi::queue_restore(79, 42, 0x58e1, false).as_bytes(), b"a 79 -42 58e1 0\n");
    assert_eq!(smi::queue_restore(80, 42, 0x58e1, true).as_bytes(), b"a 80 -42 58e1 R\n");

    // A long name is cut so the line fits KFD_SMI_EVENT_MSG_SIZE with its NUL.
    let long = smi::Line::new(1, format_args!("{}", "x".repeat(200)));
    assert_eq!(long.as_bytes().len(), smi::MESSAGE_BYTES - 1);
}

#[test]
fn coherent_host_mappings_bypass_gpu_caches() {
    use slate_xtx::memory::pte::{VM_MTYPE_MASK, VM_MTYPE_UC, VM_PAGE_EXECUTABLE, VM_PAGE_WRITEABLE};

    for policy in [alloc_flags::COHERENT, alloc_flags::EXT_COHERENT, alloc_flags::UNCACHED] {
        let flags = process::map_flags(alloc_flags::USERPTR | policy | alloc_flags::WRITABLE);
        assert_eq!(flags & VM_MTYPE_MASK, VM_MTYPE_UC);
        assert_ne!(flags & VM_PAGE_WRITEABLE, 0);
    }
    assert_eq!(process::map_flags(alloc_flags::USERPTR) & VM_MTYPE_MASK, 0);

    let mut range = SvmRange::new(1, 1);
    assert_eq!(range.map_flags() & VM_MTYPE_MASK, VM_MTYPE_UC);
    range.flags = svm::FLAG_EXT_COHERENT | svm::FLAG_GPU_RO | svm::FLAG_GPU_EXEC;
    assert_eq!(range.map_flags() & VM_MTYPE_MASK, VM_MTYPE_UC);
    assert_eq!(range.map_flags() & VM_PAGE_WRITEABLE, 0);
    assert_ne!(range.map_flags() & VM_PAGE_EXECUTABLE, 0);
    range.flags = 0;
    assert_eq!(range.map_flags() & VM_MTYPE_MASK, 0);
}

#[test]
fn register_pages_map_uncached() {
    use slate_xtx::memory::pte::{VM_MTYPE_MASK, VM_MTYPE_UC, VM_PAGE_WRITEABLE};

    let mmio = process::map_flags(alloc_flags::MMIO_REMAP | alloc_flags::WRITABLE);
    assert_eq!(mmio & VM_MTYPE_MASK, VM_MTYPE_UC);
    assert_ne!(mmio & VM_PAGE_WRITEABLE, 0);
    assert_eq!(process::map_flags(alloc_flags::DOORBELL) & VM_MTYPE_MASK, VM_MTYPE_UC);
    assert_eq!(process::map_flags(alloc_flags::VRAM) & VM_MTYPE_MASK, 0);
}

#[test]
fn every_kfd_command_has_a_handler_shape() {
    // Round 2 serves the dma-buf and SMI commands; the table still knows them all.
    for ioctl in [KfdIoctl::GetDmabufInfo, KfdIoctl::ImportDmabuf, KfdIoctl::ExportDmabuf, KfdIoctl::SmiEvents] {
        assert!(uapi::command_of(ioctl as u32).is_some());
    }
}

#[test]
fn secondary_processes_take_the_file_from_the_primary() {
    let mut table = KfdProcesses::EMPTY;
    let (primary, _) = table.open(0x2000, 9).unwrap();
    table.open(0x2000, 9).unwrap();
    let generation = table.processes[primary].generation;

    // The second file becomes a secondary context; the primary keeps the first file.
    let (secondary, gone) = table.create_secondary(primary, generation).unwrap();
    assert!(!gone);
    assert!(table.processes[secondary].secondary);
    assert_eq!(table.processes[secondary].mm, 0x2000);
    assert_eq!(table.open(0x2000, 9).unwrap().0, primary, "opens find the primary only");
    let secondary_generation = table.processes[secondary].generation;
    assert_eq!(table.create_secondary(secondary, secondary_generation), Err(Error::InvalidArgument));

    // A primary whose only file goes secondary is torn down.
    let (lone, _) = table.open(0x3000, 10).unwrap();
    let lone_generation = table.processes[lone].generation;
    assert!(table.create_secondary(lone, lone_generation).unwrap().1);
}

#[test]
fn create_process_number_matches_the_bridge() {
    let header = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/kernel/bridge.h")).unwrap();
    let line = header.lines().find(|line| line.starts_with("#define SLATE_XTX_KFD_CREATE_PROCESS")).unwrap();
    let value = u32::from_str_radix(line.rsplit("0x").next().unwrap().trim(), 16).unwrap();
    assert_eq!(value, KfdIoctl::CreateProcess as u32);
}

// ---- the debugger (KF12)

use slate_xtx::kfd::debug::{self as dbg, DebugState, ExceptionInfo, Raised, TrapOp};
use slate_xtx::kfd::process::{ProcessQueue, ProcessQueues, QueueShape, RuntimeState};

fn debug_queues() -> ProcessQueues {
    let mut queues = ProcessQueues::EMPTY;
    for (index, queue_id) in [0u32, 1, 2].into_iter().enumerate() {
        queues.entries[index] = ProcessQueue {
            used: true,
            queue_id,
            doorbell_id: 10 + queue_id,
            shape: QueueShape {
                ring_base: 0x1000 * (queue_id as u64 + 1),
                ring_size: 0x4000,
                aql: true,
                ..QueueShape::EMPTY
            },
            ..ProcessQueue::default()
        };
    }
    queues
}

#[test]
fn exception_masks_follow_kfd_ioctl_h() {
    assert_eq!(dbg::ec_mask(dbg::EC_QUEUE_NEW), 1 << 30);
    assert_eq!(dbg::ec_mask(dbg::EC_PROCESS_RUNTIME), 1 << 47);
    assert_eq!(dbg::EC_MASK_PACKET, 0x7f_8000);
    assert!(dbg::ec_is_queue(dbg::EC_QUEUE_WAVE_TRAP) && !dbg::ec_is_device(dbg::EC_QUEUE_WAVE_TRAP));
    assert!(dbg::ec_is_device(dbg::EC_DEVICE_MEMORY_VIOLATION));
    assert!(dbg::ec_is_process(dbg::EC_PROCESS_DEVICE_REMOVE));
    assert!(dbg::ec_is_packet(dbg::EC_QUEUE_PACKET_VENDOR_UNSUPPORTED) && !dbg::ec_is_packet(24));
    assert!(!dbg::ec_is_queue(0) && !dbg::ec_is_process(dbg::EC_MAX));
    assert_eq!(TrapOp::from_raw(14), Some(TrapOp::GetDeviceSnapshot));
    assert_eq!(TrapOp::from_raw(15), None);
    assert!(TrapOp::SuspendQueues.needs_runtime() && !TrapOp::QueryDebugEvent.needs_runtime());
    assert_eq!(Error::Exists.to_errno(), -17);
    assert_eq!(Error::Already.to_errno(), -114);
}

#[test]
fn raised_exceptions_are_found_by_queue_device_then_process() {
    let mut state = DebugState::EMPTY;
    let mut queues = debug_queues();
    let trap = dbg::ec_mask(dbg::EC_QUEUE_WAVE_TRAP);

    assert_eq!(dbg::raise(&mut state, &mut queues, trap, 11, None), Raised::NotDebugged);
    assert_eq!(dbg::query_event(&mut state, &mut queues, 7, 0), Err(Error::NoData));

    state.enabled = true;
    assert_eq!(dbg::raise(&mut state, &mut queues, trap, 11, None), Raised::Recorded, "doorbell 11 is queue 1");
    assert_eq!(queues.entries[1].exception_status, trap);
    assert_eq!(dbg::query_event(&mut state, &mut queues, 7, 0), Err(Error::Again), "not subscribed");

    let fault = [0x5au8; dbg::EXCEPTION_DATA_BYTES];
    let memory = dbg::ec_mask(dbg::EC_DEVICE_MEMORY_VIOLATION);
    assert!(!dbg::set_exceptions_enabled(&mut state, &queues, memory));
    assert_eq!(dbg::raise(&mut state, &mut queues, memory, u32::MAX, Some(&fault)), Raised::Notify);
    assert!(dbg::set_exceptions_enabled(&mut state, &queues, memory | trap), "pending trap wakes the debugger");

    assert_eq!(dbg::query_event(&mut state, &mut queues, 7, trap), Ok((1, 7, trap)));
    assert_eq!(dbg::query_event(&mut state, &mut queues, 7, 0), Ok((0, 7, memory)));
    assert_eq!(
        dbg::query_exception_info(&mut state, &mut queues, 7, 7, dbg::EC_DEVICE_MEMORY_VIOLATION, true),
        Ok(ExceptionInfo::Fault(fault))
    );
    assert_eq!(
        dbg::query_exception_info(&mut state, &mut queues, 7, 7, dbg::EC_DEVICE_MEMORY_VIOLATION, false),
        Err(Error::NoData)
    );
    assert_eq!(
        dbg::query_exception_info(&mut state, &mut queues, 7, 9, dbg::EC_QUEUE_WAVE_TRAP, false),
        Err(Error::InvalidArgument)
    );

    // EC_QUEUE_NEW names the queue by id, not doorbell.
    dbg::raise(&mut state, &mut queues, dbg::ec_mask(dbg::EC_QUEUE_NEW), 2, None);
    assert_eq!(queues.entries[2].exception_status, dbg::ec_mask(dbg::EC_QUEUE_NEW));

    state.runtime = dbg::RuntimeInfo { r_debug: 0x1234, state: RuntimeState::Enabled, ttmp_setup: true };
    dbg::raise(&mut state, &mut queues, dbg::ec_mask(dbg::EC_PROCESS_RUNTIME), 0, None);
    let info = dbg::query_exception_info(&mut state, &mut queues, 7, 0, dbg::EC_PROCESS_RUNTIME, true).unwrap();
    assert_eq!(info.bytes(), &[0x34, 0x12, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);

    state.clean_exceptions(&mut queues);
    assert!(queues.entries.iter().all(|queue| queue.exception_status == 0));
}

#[test]
fn debug_registers_follow_kgd_gfx_v11() {
    // TRAP_EN is bit 3 of SPI_GDBG_PER_VMID_CNTL.
    assert_eq!(dbg::trap_enabled_cntl(), 0x8);
    assert_eq!(dbg::validate_override(2), Err(Error::NotPermitted));
    assert_eq!(dbg::validate_override(dbg::TRAP_OVERRIDE_OR), Ok(0x1ff), "GC 11.0.0 has no wave start/end traps");
    assert_eq!(
        dbg::wave_launch_override(0, dbg::TRAP_OVERRIDE_OR, 0, dbg::TRAP_MASK_TRAP_ON_WAVE_START),
        Err(Error::PermissionDenied)
    );

    let request = dbg::TRAP_MASK_FP_INVALID | dbg::TRAP_MASK_DBG_ADDRESS_WATCH;
    let (cntl, previous, supported) =
        dbg::wave_launch_override(dbg::trap_enabled_cntl(), dbg::TRAP_OVERRIDE_REPLACE, request, request).unwrap();
    assert_eq!((previous, supported), (0, 0x1ff));
    assert_eq!(cntl, 0x8 | (request << 4) | (1 << 13));
    let (_, previous, _) =
        dbg::wave_launch_override(cntl, dbg::TRAP_OVERRIDE_OR, 0, dbg::TRAP_MASK_FP_INVALID).unwrap();
    assert_eq!(previous, request, "the old mask comes back");

    assert_eq!(dbg::wave_launch_mode(dbg::WAVE_LAUNCH_MODE_DEBUG), Ok(3 << 1));
    assert_eq!(dbg::wave_launch_mode(2), Err(Error::InvalidArgument));

    // TCP_WATCH0_CNTL: MODE 30:29, MASK in 128-byte units, VALID bit 31.
    let (watch, high, low) = dbg::address_watch(0x1234_5678_9abc_def0, 0xffff_ff80, 3);
    assert_eq!(watch, 0x8000_0000 | (3 << 29) | (0xffff_ff80u32 >> 7 & 0x7f_ffff));
    assert_eq!((high, low), (0x5678, 0x9abc_def0));

    let (mut device, mut mine, mut other) = (0u32, 0u32, 0u32);
    assert_eq!(dbg::alloc_watch_id(&mut device, &mut mine), Ok(0));
    assert_eq!(dbg::alloc_watch_id(&mut device, &mut other), Ok(1));
    dbg::free_watch_id(&mut device, &mut mine, 1);
    assert_eq!(device, 0b11, "only the owner frees an id");
    for _ in 0..2 {
        dbg::alloc_watch_id(&mut device, &mut mine).unwrap();
    }
    assert_eq!(dbg::alloc_watch_id(&mut device, &mut mine), Err(Error::OutOfMemory));

    assert_eq!(dbg::check_flags(dbg::FLAG_SINGLE_MEM_OP, 0, 0), Err(Error::PermissionDenied));
    assert_eq!(dbg::check_flags(dbg::FLAG_SINGLE_ALU_OP, dbg::CAP_PRECISE_ALU_OPERATIONS, 0), Ok(()));
    assert!(dbg::debug_firmware((14 << 12) | 134) && !dbg::debug_firmware((13 << 12) | 134));
    assert!(dbg::ttmps_always_setup(134) && !dbg::ttmps_always_setup(69));
}

#[test]
fn suspend_and_resume_mark_the_debuggers_queue_array() {
    let mut queues = debug_queues();
    queues.entries[2].exception_status = dbg::ec_mask(dbg::EC_QUEUE_NEW);
    let mut ids = [0u32, 2, 9];
    let mut calls = 0;

    let total = dbg::suspend_queues(&mut queues, &mut ids, 0, |_| {
        calls += 1;
        Ok(())
    });
    assert_eq!((total, calls), (1, 1));
    assert_eq!(ids, [0, 2 | dbg::QUEUE_INVALID_MASK, 9 | dbg::QUEUE_INVALID_MASK], "new and missing stay invalid");
    assert!(queues.entries[0].suspended && !queues.entries[2].suspended);

    let mut ids = [1u32];
    let total = dbg::suspend_queues(&mut queues, &mut ids, 0, |_| Err(Error::TimedOut));
    assert_eq!(total, 0);
    assert_eq!(ids[0], 1 | dbg::QUEUE_INVALID_MASK | dbg::QUEUE_ERROR_MASK);

    let mut ids = [0u32, 1];
    assert_eq!(dbg::resume_queues(&mut queues, Some(&mut ids), |_| Ok(())), 2);
    assert_eq!(ids, [0, 1]);
    assert!(queues.entries.iter().all(|queue| !queue.suspended));
    assert_eq!(dbg::resume_queues(&mut queues, None, |_| unreachable!()), 3, "nothing suspended: no MES call");
}

#[test]
fn snapshots_follow_the_uapi_entries() {
    let mut queue = debug_queues().entries[1];
    queue.exception_status = 0xabc;
    queue.shape.ctx_save_restore_address = 0x7000;
    queue.shape.ctx_save_restore_size = 0x2000;
    let entry = dbg::queue_snapshot(&queue, 0x4242);
    assert_eq!(u64::from_le_bytes(entry[0..8].try_into().unwrap()), 0xabc);
    assert_eq!(u64::from_le_bytes(entry[8..16].try_into().unwrap()), 0x2000);
    assert_eq!(u64::from_le_bytes(entry[32..40].try_into().unwrap()), 0x7000);
    assert_eq!(u32::from_le_bytes(entry[40..44].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(entry[44..48].try_into().unwrap()), 0x4242);
    assert_eq!(u32::from_le_bytes(entry[52..56].try_into().unwrap()), 2, "KFD_IOC_QUEUE_TYPE_COMPUTE_AQL");

    let info = dbg::DeviceInfo { gpu_id: 5, capability: 0x1111, capability2: 2, gpuvm_limit: 9, ..Default::default() };
    let device = dbg::device_snapshot(&info);
    assert_eq!(u64::from_le_bytes(device[48..56].try_into().unwrap()), 9);
    assert_eq!(u32::from_le_bytes(device[56..60].try_into().unwrap()), 5);
    assert_eq!(u32::from_le_bytes(device[112..116].try_into().unwrap()), 0x1111);
    assert_eq!(u32::from_le_bytes(device[120..124].try_into().unwrap()), 2);
    assert_eq!(dbg::snapshot_sizes(4, 1, 256, dbg::DEVICE_SNAPSHOT_BYTES), (1, 1, 128));
}

#[test]
fn debugger_interrupts_are_decoded() {
    const GRBM_CP: u32 = 0x14;
    const BAD_OPCODE: u32 = 183;
    const SQ_MSG: u32 = 239;

    // A packet exception code (EC 16) in bits 25:10 and doorbell 5.
    let bad = vector(GRBM_CP, BAD_OPCODE, 3, (16 << 10) | 5);
    assert_eq!(filter(&bad).unwrap().kind, KfdIrqKind::BadOpcode { doorbell_id: 5, ecode: 16 });
    assert_eq!(filter(&vector(GRBM_CP, BAD_OPCODE, 3, (2 << 10) | 5)), None, "only packet codes");

    let mut trap = vector(GRBM_CP, SQ_MSG, 3, 0x0400_0000 | (0x2 << 10) | 7);
    trap.src_data[1] = 1 << 6;
    assert_eq!(
        filter(&trap).unwrap().kind,
        KfdIrqKind::WaveTrap { doorbell_id: 7, trap_mask: 2, partial_id: (0x2 << 10) | 7 }
    );
}

// ---- SVM ranges (KF11)

use slate_xtx::kfd::svm::{self, Attr, SvmRange, SvmTable};

fn spans(table: &SvmTable) -> Vec<(u64, u64)> {
    table.ranges.iter().take_while(|range| range.used).map(|range| (range.start, range.last)).collect()
}

#[test]
fn svm_arguments_follow_kfd_ioctl_svm() {
    let mut arg = vec![0u8; svm::ARGS_BYTES + 2 * svm::ATTR_BYTES];
    arg[0..8].copy_from_slice(&0x10_0000u64.to_le_bytes());
    arg[8..16].copy_from_slice(&0x4000u64.to_le_bytes());
    arg[20..24].copy_from_slice(&2u32.to_le_bytes());
    let parsed = svm::parse_args(&arg).unwrap();
    assert_eq!((parsed.start, parsed.pages, parsed.op, parsed.nattr), (0x100, 4, svm::OP_SET_ATTR, 2));

    arg[20..24].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(svm::parse_args(&arg), Err(Error::InvalidArgument), "attributes past the argument");
    arg[20..24].copy_from_slice(&0u32.to_le_bytes());
    arg[0..8].copy_from_slice(&0x10_0010u64.to_le_bytes());
    assert_eq!(svm::parse_args(&arg), Err(Error::InvalidArgument), "unaligned");

    let gpu = 0x1234;
    assert!(svm::check_attrs(&[Attr { kind: svm::ATTR_ACCESS, value: gpu }], gpu).is_ok());
    assert!(svm::check_attrs(&[Attr { kind: svm::ATTR_PREFERRED_LOC, value: svm::LOCATION_UNDEFINED }], gpu).is_ok());
    assert_eq!(svm::check_attrs(&[Attr { kind: svm::ATTR_ACCESS, value: 7 }], gpu), Err(Error::InvalidArgument));
    assert_eq!(svm::check_attrs(&[Attr { kind: 8, value: 0 }], gpu), Err(Error::InvalidArgument));
}

#[test]
fn svm_overlapping_hip_chunks_keep_the_live_mapping() {
    let mut storage = [SvmRange::EMPTY; 4];
    let mut table = SvmTable { ranges: &mut storage };
    let clear = [Attr { kind: svm::ATTR_CLR_FLAGS, value: svm::FLAG_COHERENT | 0x80 }];
    let access = [Attr { kind: svm::ATTR_ACCESS_IN_PLACE, value: 1 }];
    // Two 32 MiB transfers starting at an offset within the page.
    table.set_attr(8192, 8193, &clear).unwrap();
    table.set_attr(8192, 8193, &access).unwrap();
    table.ranges[0].mapped = true;
    table.ranges[0].needs_map = false;
    for attrs in [&clear, &access] {
        assert_eq!(table.changed_span(16384, 24576, attrs), Some((16385, 24576)));
        assert_eq!(table.changed_span(0, 8192, attrs), Some((0, 8191)));
        assert_eq!(table.changed_span(8192, 16384, attrs), None);
    }
    for kind in [svm::ATTR_NO_ACCESS, svm::ATTR_SET_FLAGS, svm::ATTR_PREFETCH_LOC] {
        let attrs = [Attr { kind, value: svm::FLAG_COHERENT }];
        assert_eq!(table.changed_span(16384, 24576, &attrs), Some((16384, 24576)));
    }
}

#[test]
fn svm_set_attr_splits_fills_and_applies() {
    let gpu = 0x1234;
    let mut storage = [SvmRange::EMPTY; 8];
    let mut table = SvmTable { ranges: &mut storage };
    let access = [Attr { kind: svm::ATTR_ACCESS, value: gpu }];

    assert_eq!(table.set_attr(10, 10, &access), Ok(1));
    assert_eq!(spans(&table), vec![(10, 19)]);

    // A span over the middle and past the end: split head, apply, fill the gap.
    let flags =
        [Attr { kind: svm::ATTR_SET_FLAGS, value: svm::FLAG_GPU_RO }, Attr { kind: svm::ATTR_GRANULARITY, value: 99 }];
    assert_eq!(table.set_attr(15, 10, &flags), Ok(2));
    assert_eq!(spans(&table), vec![(10, 14), (15, 19), (20, 24)]);
    assert!(table.ranges[1].access && table.ranges[1].flags & svm::FLAG_GPU_RO != 0);
    assert!(!table.ranges[2].access, "the new range starts with no access");
    assert_eq!(table.ranges[1].granularity, 0x3f);
    assert_eq!(table.ranges[0].flags & svm::FLAG_GPU_RO, 0, "the split head keeps its attributes");

    // Inside one range: both ends split.
    table.set_attr(11, 2, &[Attr { kind: svm::ATTR_NO_ACCESS, value: gpu }]).unwrap();
    assert_eq!(spans(&table), vec![(10, 10), (11, 12), (13, 14), (15, 19), (20, 24)]);

    let mut attrs = [
        Attr { kind: svm::ATTR_ACCESS, value: gpu },
        Attr { kind: svm::ATTR_SET_FLAGS, value: 0 },
        Attr { kind: svm::ATTR_CLR_FLAGS, value: 0 },
        Attr { kind: svm::ATTR_GRANULARITY, value: 0 },
        Attr { kind: svm::ATTR_PREFERRED_LOC, value: 0 },
    ];
    table.get_attr(15, 5, gpu, &mut attrs).unwrap();
    assert_eq!(attrs[0].kind, svm::ATTR_ACCESS);
    assert_eq!(attrs[1].value, svm::FLAG_HOST_ACCESS | svm::FLAG_COHERENT | svm::FLAG_GPU_RO);
    assert_eq!(attrs[3].value, 0x3f);
    assert_eq!(attrs[4].value, svm::LOCATION_UNDEFINED);

    table.get_attr(10, 15, gpu, &mut attrs).unwrap();
    assert_eq!(attrs[0].kind, svm::ATTR_NO_ACCESS, "the intersection of access");
    assert_eq!(attrs[1].value, svm::FLAG_HOST_ACCESS | svm::FLAG_COHERENT);
    assert_eq!(attrs[2].value, !(svm::FLAG_HOST_ACCESS | svm::FLAG_COHERENT | svm::FLAG_GPU_RO));
    assert_eq!(attrs[3].value, 9);

    let mut empty = [Attr { kind: svm::ATTR_ACCESS, value: gpu }, Attr { kind: svm::ATTR_GRANULARITY, value: 0 }];
    table.get_attr(100, 4, gpu, &mut empty).unwrap();
    assert_eq!((empty[0].kind, empty[1].value), (svm::ATTR_NO_ACCESS, 9), "defaults outside any range");
    let mut bad = [Attr { kind: svm::ATTR_NO_ACCESS, value: gpu }];
    assert_eq!(table.get_attr(10, 1, gpu, &mut bad), Err(Error::InvalidArgument));

    // Full table: nothing changes.
    let before = spans(&table);
    assert_eq!(table.set_attr(30, 2, &access).map(|_| ()), Ok(()));
    assert_eq!(table.set_attr(40, 1, &access).map(|_| ()), Ok(()));
    assert_eq!(table.set_attr(50, 1, &access).map(|_| ()), Ok(()));
    assert_eq!(table.set_attr(60, 1, &access), Err(Error::OutOfMemory));
    assert_eq!(spans(&table)[..before.len()], before[..]);

    // munmap of 12..=16 drops those pages.
    table.ranges[1].mapped = true;
    assert_eq!(table.unmap_from_cpu(12, 16).map(|_| ()), Err(Error::OutOfMemory), "no room to split");
    table.remove_at(7);
    table.remove_at(6);
    assert_eq!(table.unmap_from_cpu(12, 16), Ok(1));
    assert_eq!(spans(&table), vec![(10, 10), (11, 11), (17, 19), (20, 24), (30, 31)]);
}

#[test]
fn smi_unmap_line_follows_kfd_event_fmt_unmap_from_gpu() {
    let line = slate_xtx::kfd::smi::unmap_from_gpu(12345, 77, 0x7f00_0000, 0x10, 0xbeef, 2);
    assert_eq!(line.as_bytes(), b"b 12345 -77 @7f000000(10) beef 2\n");
}

// ---- CRIU (KF13)

use slate_xtx::kfd::criu::{
    self, BoBucket, BoPriv, Counts, CriuArgs, Cursor, DeviceBucket, EventPriv, QueuePriv, SvmPriv,
};

#[test]
fn criu_layouts_follow_kfd_priv_h_and_kfd_ioctl_h() {
    // The sizes of the x86_64 structs, padding included.
    assert_eq!(uapi::command_of(KfdIoctl::CriuOp as u32).unwrap().size, 56);
    assert_eq!((criu::DEVICE_BUCKET_BYTES, criu::BO_BUCKET_BYTES), (16, 48));
    assert_eq!((criu::PROCESS_PRIV_BYTES, criu::DEVICE_PRIV_BYTES, criu::BO_PRIV_BYTES), (8, 8, 8 + 4 + 4 * 64 + 4));
    assert_eq!((criu::QUEUE_PRIV_BYTES, criu::EVENT_PRIV_BYTES, criu::SVM_PRIV_BYTES), (120, 64, 24 + 5 * 8));
    assert_eq!((mqd::COMPUTE_MQD_BYTES, mqd::SDMA_MQD_BYTES), (2048, 512));

    let mut arg = vec![0u8; 56];
    arg[..8].copy_from_slice(&0x1000u64.to_le_bytes());
    arg[48..52].copy_from_slice(&criu::OP_RESUME.to_le_bytes());
    arg[44..48].copy_from_slice(&77u32.to_le_bytes());
    let args = CriuArgs::parse(&arg).unwrap();
    assert_eq!((args.devices, args.op, args.pid), (0x1000, criu::OP_RESUME, 77));

    // PROCESS_INFO's sizes: process, device, BOs, queues with MQDs, events, ranges.
    let counts = Counts {
        devices: 1,
        bos: 3,
        queues: 2,
        queue_bytes: criu::queue_record_bytes(2048, 0) + criu::queue_record_bytes(512, 0),
        events: 4,
        svm_ranges: 1,
    };
    assert_eq!(counts.objects(), 7);
    assert_eq!(counts.priv_size(), 8 + 8 + 3 * 272 + 120 + 2048 + 120 + 512 + 4 * 64 + 64);
    assert_eq!(counts.bo_priv_offset(), 16);
    CriuArgs::write_info(&mut arg, &counts, 42).unwrap();
    let back = CriuArgs::parse(&arg).unwrap();
    assert!(counts.matches(&back));
    assert_eq!((back.num_bos, back.num_objects, back.pid), (3, 7, 42));
    assert!(!counts.matches(&CriuArgs { num_bos: 2, ..back }));

    let mut cursor = Cursor::new(10);
    assert_eq!(cursor.take(8), Ok(0));
    assert_eq!(cursor.take(4), Err(Error::InvalidArgument));
    assert_eq!(cursor.take(2), Ok(8));
    assert!(cursor.at_end());
}

#[test]
fn criu_records_round_trip_and_are_checked_on_restore() {
    let mut process = [0u8; 8];
    criu::write_process(&mut process).unwrap();
    assert_eq!(criu::check_process(&process), Ok(()));
    process[4] = 1;
    assert_eq!(criu::check_process(&process), Err(Error::NotPermitted), "no XNACK on GC 11.0.0");
    process[0] = 2;
    assert_eq!(criu::check_process(&process), Err(Error::InvalidArgument), "another private version");

    let mut bytes = [0u8; 16];
    let device = DeviceBucket { user_gpu_id: 0x1111, actual_gpu_id: 0x2222, drm_fd: 7 };
    device.write(&mut bytes).unwrap();
    assert_eq!(DeviceBucket::read(&bytes).unwrap(), device);

    let mut bytes = [0u8; 48];
    let bucket = BoBucket {
        addr: 0x7f00_0000,
        size: 0x2000,
        offset: 1 << 40,
        restored_offset: 0,
        gpu_id: 0x1111,
        alloc_flags: alloc_flags::VRAM | alloc_flags::WRITABLE,
        dmabuf_fd: criu::INVALID_FD,
    };
    bucket.write(&mut bytes).unwrap();
    assert_eq!(BoBucket::read(&bytes).unwrap(), bucket);
    assert!(bucket.has_dmabuf() && !bucket.is_userptr());

    // mapped_gpuids ends at its first zero and names only this GPU.
    let mut bytes = vec![0u8; criu::BO_PRIV_BYTES];
    let record = BoPriv { user_addr: 0x5000, idr_handle: 9, mapped_gpu_id: 0x1111 };
    record.write(&mut bytes).unwrap();
    assert_eq!(BoPriv::read(&bytes).unwrap(), record);
    bytes[16..20].copy_from_slice(&0x1111u32.to_le_bytes());
    assert_eq!(BoPriv::read(&bytes).unwrap(), record);
    bytes[16..20].copy_from_slice(&0x3333u32.to_le_bytes());
    assert_eq!(BoPriv::read(&bytes), Err(Error::InvalidArgument));

    let mut bytes = vec![0u8; criu::QUEUE_PRIV_BYTES];
    let queue = QueuePriv {
        q_address: 0x7f00_0000_0000,
        q_size: 0x10000,
        gpu_id: 0x1111,
        queue_type: criu::queue_type_of(QueueKind::Compute),
        format: criu::format_of(QueueFormat::Aql),
        q_id: 3,
        doorbell_id: 3,
        mqd_size: mqd::COMPUTE_MQD_BYTES,
        ..QueuePriv::default()
    };
    queue.write(&mut bytes).unwrap();
    assert_eq!(QueuePriv::read(&bytes).unwrap(), queue);
    assert_eq!(queue.kind(), Ok((QueueKind::Compute, QueueFormat::Aql)));
    assert_eq!(queue.check(0x1111, mqd::COMPUTE_MQD_BYTES, 0x9000), Ok(()));
    assert_eq!(queue.check(0x2222, mqd::COMPUTE_MQD_BYTES, 0x9000), Err(Error::InvalidArgument));
    assert_eq!(queue.check(0x1111, mqd::SDMA_MQD_BYTES, 0x9000), Err(Error::InvalidArgument));
    let big_stack = QueuePriv { ctl_stack_size: 0xa000, ..queue };
    assert_eq!(big_stack.check(0x1111, mqd::COMPUTE_MQD_BYTES, 0x9000), Err(Error::InvalidArgument));
    let xgmi = QueuePriv { queue_type: criu::QUEUE_TYPE_SDMA_XGMI, ..queue };
    assert_eq!(xgmi.kind(), Err(Error::InvalidArgument));
    assert_eq!(criu::queue_type_of(QueueKind::SdmaByEngineId), criu::QUEUE_TYPE_SDMA);
    assert_eq!(criu::object_type(&bytes, &Cursor::new(bytes.len())), Ok(criu::OBJECT_QUEUE));

    let mut bytes = vec![0u8; criu::EVENT_PRIV_BYTES];
    let event = EventPriv {
        user_handle: 0x1111_0000_0004,
        event_id: 4100,
        auto_reset: true,
        event_type: uapi::EVENT_MEMORY,
        signaled: true,
        data: events::memory_exception(0x7000, 0x1111, true, false),
    };
    event.write(&mut bytes).unwrap();
    assert_eq!(EventPriv::read(&bytes).unwrap(), event);
    assert_eq!(criu::object_type(&bytes, &Cursor::new(bytes.len())), Ok(criu::OBJECT_EVENT));
    // The exception data overlays kfd_criu_event_priv_data at byte 32.
    assert_eq!(u64::from_le_bytes(bytes[48..56].try_into().unwrap()), 0x7000);
}

#[test]
fn criu_svm_records_restore_with_clear_flags() {
    let mut record = SvmPriv::query(0x7f000, 16, 0x1111);
    let kinds: Vec<u32> = record.attrs.iter().map(|attr| attr.kind).collect();
    assert_eq!(
        kinds,
        vec![
            svm::ATTR_PREFERRED_LOC,
            svm::ATTR_PREFETCH_LOC,
            svm::ATTR_SET_FLAGS,
            svm::ATTR_GRANULARITY,
            svm::ATTR_ACCESS
        ]
    );

    // A checkpoint fills them from get_attr.
    let mut ranges = vec![SvmRange::EMPTY; 8];
    let mut table = SvmTable { ranges: &mut ranges };
    let attrs = [Attr { kind: svm::ATTR_ACCESS, value: 0x1111 }, Attr { kind: svm::ATTR_SET_FLAGS, value: 0x10 }];
    table.set_attr(0x7f000, 16, &attrs).unwrap();
    table.get_attr(0x7f000, 16, 0x1111, &mut record.attrs).unwrap();
    assert_eq!(record.attrs[1].value, svm::LOCATION_UNDEFINED);
    assert_eq!(record.attrs[2].value, svm::FLAG_HOST_ACCESS | svm::FLAG_COHERENT | 0x10);

    let mut bytes = vec![0u8; criu::SVM_PRIV_BYTES];
    record.write(&mut bytes).unwrap();
    assert_eq!(SvmPriv::read(&bytes).unwrap(), record);
    assert_eq!(criu::object_type(&bytes, &Cursor::new(bytes.len())), Ok(criu::OBJECT_SVM_RANGE));

    // kfd_criu_resume_svm: an undefined prefetch becomes a no-op and CLR_FLAGS clears
    // what the range did not have.
    let resume = record.resume_attrs();
    assert_eq!(resume[1], Attr { kind: svm::ATTR_SET_FLAGS, value: 0 });
    assert_eq!(
        resume[5],
        Attr { kind: svm::ATTR_CLR_FLAGS, value: !(svm::FLAG_HOST_ACCESS | svm::FLAG_COHERENT | 0x10) }
    );
    assert_eq!(svm::check_attrs(&resume, 0x1111), Ok(()));

    let mut restored = vec![SvmRange::EMPTY; 8];
    let mut table = SvmTable { ranges: &mut restored };
    table.set_attr(record.start, record.pages, &resume).unwrap();
    assert_eq!(table.ranges[0].flags, svm::FLAG_HOST_ACCESS | svm::FLAG_COHERENT | 0x10);
    assert!(table.ranges[0].access);
}

#[test]
fn criu_restores_events_doorbells_and_sdma_slots_by_id() {
    let (mut state, mut table, mut page) = event_setup();
    let none = [0u8; events::EXCEPTION_DATA_BYTES];
    state.restore(&mut table, &mut page, 5, uapi::EVENT_SIGNAL, false, true, &none).unwrap();
    assert!(table[5].used && table[5].signaled);
    assert_eq!(page.0[5], UNSIGNALED_EVENT_SLOT);
    assert_eq!(
        state.restore(&mut table, &mut page, 5, uapi::EVENT_SIGNAL, false, false, &none),
        Err(Error::InvalidArgument)
    );
    assert_eq!(
        state.restore(&mut table, &mut page, 0, uapi::EVENT_SIGNAL, false, false, &none),
        Err(Error::InvalidArgument)
    );

    let data = events::hw_exception(0x1111, true);
    let id = uapi::SIGNAL_EVENT_LIMIT + 2;
    state.restore(&mut table, &mut page, id, uapi::EVENT_HW_EXCEPTION, true, false, &data).unwrap();
    let restored: Vec<(u32, u32)> = events::checkpointed(&table).map(|(id, event)| (id, event.event_type)).collect();
    assert_eq!(restored, vec![(5, uapi::EVENT_SIGNAL), (id, uapi::EVENT_HW_EXCEPTION)]);
    assert_eq!(table[id as usize].data, data);
    assert_eq!(
        state.restore(&mut table, &mut page, 7, uapi::EVENT_HW_EXCEPTION, true, false, &data),
        Err(Error::InvalidArgument)
    );
    assert_eq!(
        state.restore(&mut table, &mut page, id + 1, uapi::EVENT_NODECHANGE, false, false, &none),
        Err(Error::InvalidArgument)
    );

    let mut doorbells = Doorbells::new(BoId::default(), 1, 0x800);
    doorbells.take_cp(4).unwrap();
    assert_eq!(doorbells.take_cp(4), Err(Error::InvalidArgument));
    assert_eq!(doorbells.take_cp(process::NON_CP_DOORBELLS_START), Err(Error::InvalidArgument), "SDMA's range");
    assert_eq!(doorbells.alloc_cp(), Ok(0));

    let mut slots = SdmaSlots::default();
    assert_eq!(slots.take(SdmaSlots::id_of(1, 2)), Ok((1, 2)));
    assert_eq!(slots.take(SdmaSlots::id_of(1, 2)), Err(Error::Busy));
    assert_eq!(slots.take(12), Err(Error::InvalidArgument));
    assert_eq!(slots.alloc(Some(1)), Ok((1, 0)));

    let queues = debug_queues();
    assert_eq!(queues.check_queue_id(0), Err(Error::InvalidArgument));
    assert_eq!(queues.check_queue_id(40), Ok(()));
}

#[test]
fn criu_restore_keeps_the_saved_mqd_with_new_doorbell_and_stack() {
    let mut vram = Vram(vec![0; 8192]);
    mqd::write_compute(&mut vram, 0, 0x80_0000_0000, &aql_queue(), 2680).unwrap();
    // A preempted queue: CP saved its stack and work-group state.
    vram.write_vram(m::CP_HQD_CNTL_STACK_OFFSET as u64 * 4, &0x9800u32.to_le_bytes()).unwrap();
    vram.write_vram(m::CP_HQD_WG_STATE_OFFSET as u64 * 4, &0xc000u32.to_le_bytes()).unwrap();
    let mut image = vec![0u8; mqd::COMPUTE_MQD_BYTES as usize];
    mqd::read_image(&mut vram, 0, &mut image).unwrap();

    let mut target = Vram(vec![0xaa; 8192]);
    mqd::restore_compute(&mut target, 0, 0x90_0000_0000, &image, 0x2002, 0xa000).unwrap();
    assert_eq!(target.dword(m::HEADER), 0xC031_0800);
    assert_eq!(target.dword(m::CP_HQD_CNTL_STACK_SIZE), 0xa000);
    assert_eq!(target.dword(m::CP_HQD_CNTL_STACK_OFFSET), 0x9800);
    assert_eq!(target.dword(m::CP_HQD_WG_STATE_OFFSET), 0xc000);
    assert_eq!(target.dword(m::CP_HQD_PQ_DOORBELL_CONTROL), 0x2002 << 2 | 1 << 1, "BIF_DROP stays for AQL");
    assert_eq!((target.dword(m::CP_MQD_BASE_ADDR_LO), target.dword(m::CP_MQD_BASE_ADDR_HI)), (0, 0x90));
    assert_eq!(target.dword(m::CP_HQD_PQ_BASE_LO), (0x7f00_0000_0000u64 >> 8) as u32);
    assert_eq!(criu::restore_ctl_stack(0xb000, 0x9000, 0xa000), (0xa000, 0xa000, 0xa000));

    let mut sdma = Vram(vec![0; 4096]);
    let queue = MqdQueue { aql: false, queue_size: 0x1000, doorbell_index: 0x30a, ..aql_queue() };
    mqd::write_sdma(&mut sdma, 0, 4096, &queue).unwrap();
    let mut image = vec![0u8; mqd::SDMA_MQD_BYTES as usize];
    mqd::read_image(&mut sdma, 0, &mut image).unwrap();
    let mut target = Vram(vec![0; 4096]);
    mqd::restore_sdma(&mut target, 0, &image, 0x10b).unwrap();
    assert_eq!(target.dword(ms::SDMAX_RLCX_DOORBELL_OFFSET), 0x10b << 2);
    assert_eq!(target.dword(ms::SDMAX_RLCX_SCHED_CNTL), 32 << 8);
    assert_eq!(mqd::restore_sdma(&mut target, 0, &image[..8], 0x10b), Err(Error::InvalidArgument));
}

#[test]
fn svm_mixed_ranges_split_by_residency_and_keep_their_attributes() {
    let gpu = 0x1234;
    let mut storage = [SvmRange::EMPTY; 3];
    let mut table = SvmTable { ranges: &mut storage };
    let attrs = [Attr { kind: svm::ATTR_ACCESS, value: gpu }, Attr { kind: svm::ATTR_PREFETCH_LOC, value: gpu }];
    table.set_attr(100, 64, &attrs).unwrap();

    // The first 16 pages came back to system memory: the range is cut after them.
    table.split_at(116).unwrap();
    assert_eq!(spans(&table), vec![(100, 115), (116, 163)]);
    assert!(table.ranges.iter().take(2).all(|range| range.access && range.prefetch_loc == gpu));
    let mut got = [Attr { kind: svm::ATTR_PREFETCH_LOC, value: 0 }];
    table.get_attr(100, 64, gpu, &mut got).unwrap();
    assert_eq!(got[0].value, gpu, "GET_ATTR still sees one prefetch location");

    // A mapped range is never split under its mapping, and a full table refuses.
    let backing = svm::SvmBacking { bo: BoId::default(), gem_handle: 0, notifier: 7, seq: 0, vram: None };
    table.ranges[1].backing = Some(backing);
    assert_eq!(table.split_at(130), Err(Error::Busy));
    table.ranges[1].backing = None;
    table.split_at(130).unwrap();
    assert_eq!(table.split_at(140), Err(Error::OutOfMemory));
    assert_eq!(spans(&table), vec![(100, 115), (116, 129), (130, 163)]);
}

#[test]
fn svm_backings_are_found_by_their_notifier_and_record_vram_runs() {
    use slate_xtx::kfd::svm::{SvmBacking, SvmVram};

    let gpu = 0x1111;
    let mut ranges = vec![SvmRange::EMPTY; 8];
    let mut table = SvmTable { ranges: &mut ranges };
    table.set_attr(10, 10, &[Attr { kind: svm::ATTR_ACCESS, value: gpu }]).unwrap();
    table.set_attr(30, 4, &[Attr { kind: svm::ATTR_ACCESS, value: gpu }]).unwrap();
    let vram = Some(SvmVram { slot: 3, first_page: 16 });
    table.ranges[1].backing = Some(SvmBacking { bo: BoId::default(), gem_handle: 0, notifier: 0x77, seq: 4, vram });
    assert_eq!(table.by_notifier(0x77), Some(1));
    assert_eq!(table.by_notifier(0x78), None);

    // A munmap of part of a range: its backing went first, the rest stays to be mapped.
    table.ranges[1].backing = None;
    table.ranges[1].needs_map = true;
    assert_eq!(table.unmap_from_cpu(31, 32), Ok(0));
    assert_eq!(spans(&table), vec![(10, 19), (30, 30), (33, 33)]);
    assert!(table.ranges[1].needs_map && table.ranges[2].needs_map);
}

// ---- round A: profiler, per-process files, SMI migration lines

#[test]
fn profiler_perfcount_reaches_the_compute_mqd() {
    let mut vram = Vram(vec![0; 8192]);
    mqd::write_compute(&mut vram, 0, 0x80_0000_0000, &aql_queue(), 2680).unwrap();
    assert_eq!(vram.dword(m::COMPUTE_PERFCOUNT_ENABLE), 0);
    mqd::write_compute(&mut vram, 0, 0x80_0000_0000, &MqdQueue { perfcount: true, ..aql_queue() }, 2680).unwrap();
    assert_eq!(vram.dword(m::COMPUTE_PERFCOUNT_ENABLE), 1);
    assert_eq!((uapi::PROFILER_PMC, uapi::PROFILER_VERSION, uapi::PROFILER_PTL_CONTROL), (0, 2, 3));
}

#[test]
fn per_process_files_follow_kfd_procfs() {
    use slate_xtx::kfd::procfs::{self, ProcFile};

    for kind in 0..11 {
        assert_eq!(ProcFile::from_raw(kind).map(|file| file as u32), Some(kind));
    }
    assert_eq!(ProcFile::from_raw(11), None);
    assert!(ProcFile::Vram.newline() && !ProcFile::QueueSize.newline());
    assert_eq!(procfs::SDMA_ACTIVITY_DIVISOR, 100);
    // The eight kernel compute rings sit on queues 0 and 1 of each MEC pipe (8 HQDs a pipe).
    assert_eq!(procfs::kernel_queue_mask(), 0x0303_0303);
}

#[test]
fn smi_migration_lines_follow_kfd_event_fmt_migrate() {
    use slate_xtx::kfd::smi::{self, Migration};

    let migration = Migration { ns: 77, pid: 12, start: 0x7f000, pages: 0x10, from: 0, to: 0xbeef, trigger: 0 };
    let start = smi::migrate_start(&migration, 0xbeef, 0xffff_ffff);
    assert_eq!(start.as_bytes(), b"5 77 -12 @7f000(10) 0->beef beef:ffffffff 0\n");
    let end = smi::migrate_end(&Migration { from: 0xbeef, to: 0, trigger: 2, ..migration }, -14);
    assert_eq!(end.as_bytes(), b"6 77 -12 @7f000(10) beef->0 2 -14\n");
}

#[test]
fn system_properties_carry_the_platform_oem_fields() {
    let mut facts = reference_facts();
    facts.cpu.platform_id = u64::from_le_bytes(*b"ALASKA\0\0");
    facts.cpu.platform_oem = u64::from_le_bytes(*b"A M I \0\0");
    facts.cpu.platform_rev = 2;
    let text = show(&facts, TopologyFile::SystemProperties, 0, 0);
    // The reference board's values, as amdgpu shows them.
    assert_eq!(text, "platform_oem 35498446626881\nplatform_id 71791775140929\nplatform_rev 2\n");
}
