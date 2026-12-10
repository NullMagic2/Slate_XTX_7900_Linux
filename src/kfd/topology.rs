//! Module: slate_xtx::kfd::topology
//! Purpose: the KFD topology a ROCm runtime reads from sysfs: system properties, the CPU
//! node and the Navi 31 node with its memory bank, caches and IO links.
//! Created: 2026-12-09
//! Ported from: kfd_topology.c (node_show, mem_show, kfd_cache_show, iolink_show,
//! kfd_generate_gpu_id, kfd_topology_add_device, kfd_fill_cache_non_crat_info),
//! kfd_crat.c (virtual CRAT, kfd_fill_gpu_cache_info_from_gfx_config) and kfd_queue.c
//! (kfd_queue_ctx_save_restore_size), Linux 7.4-rc6.
//! Architecture: kernel/kfd.rs builds TopologyFacts once at attach from the INFO
//! snapshot and the bridge's CPU facts; kernel/kfd_bridge.c shows each file by kind.

use core::fmt::{self, Write};

use crate::device::discovery::{GcCaches, GcInfo};

/// Node 0 is the CPU, node 1 the Navi 31 (the topology lists only Slate's card).
pub const CPU_NODE: u32 = 0;
pub const GPU_NODE: u32 = 1;
pub const NODE_COUNT: u32 = 2;

/// gfx_target_version of GC 11.0.0 (gfx1100).
pub const GFX_TARGET_VERSION: u32 = 110000;
/// amdgpu_asic_name[CHIP_IP_DISCOVERY], the node name upstream shows for Navi 31.
pub const GPU_NODE_NAME: &str = "ip discovery";
/// KFD_GPU_ID_HASH_WIDTH.
const GPU_ID_HASH_WIDTH: u32 = 16;
/// The first GPU processor id (KFD_CRAT VCRAT gpu_processor_id base, 0x80001000).
pub const GPU_PROCESSOR_ID_BASE: u32 = 0x8000_1000;
/// SIMDs per GFX 11 CU and the LDS per CU (64 KiB).
pub const SIMD_PER_CU: u32 = 2;
const LDS_SIZE_KB: u32 = 64;
/// num_of_watch_points on GFX 10 and later, and adev->gds.gws_size.
const WATCH_POINTS: u32 = 4;
pub const GWS_SIZE: u32 = 64;
/// SDMA engines, KFD's queues per engine after the reserved ones, and the MES CP
/// queues KFD may use on GC 11 (get_cp_queues_num over the MES queue bitmap).
pub const SDMA_ENGINES: u32 = 2;
pub const SDMA_QUEUES_PER_ENGINE: u32 = 6;
pub const CP_QUEUES: u32 = 8;

/// HSA_CAP_* bits this driver sets (kfd_sysfs.h).
pub mod cap {
    pub const WATCH_POINTS_SUPPORTED: u32 = 0x0000_0080;
    pub const WATCH_POINTS_TOTALBITS_SHIFT: u32 = 8;
    pub const WATCH_POINTS_TOTALBITS_MASK: u32 = 0x0000_0f00;
    pub const DOORBELL_TYPE_TOTALBITS_SHIFT: u32 = 12;
    pub const DOORBELL_TYPE_TOTALBITS_MASK: u32 = 0x0000_3000;
    pub const DOORBELL_TYPE_2_0: u32 = 0x2;
    pub const TRAP_DEBUG_SUPPORT: u32 = 0x0000_8000;
    pub const TRAP_DEBUG_WAVE_LAUNCH_TRAP_OVERRIDE_SUPPORTED: u32 = 0x0001_0000;
    pub const TRAP_DEBUG_WAVE_LAUNCH_MODE_SUPPORTED: u32 = 0x0002_0000;
    pub const ASIC_REVISION_SHIFT: u32 = 22;
    pub const ASIC_REVISION_MASK: u32 = 0x03c0_0000;
    pub const SVMAPI_SUPPORTED: u32 = 0x0800_0000;
    pub const TRAP_DEBUG_FIRMWARE_SUPPORTED: u32 = 0x2000_0000;
    pub const PER_QUEUE_RESET_SUPPORTED: u32 = 0x8000_0000;
}

/// HSA_DBG_WATCH_ADDR_MASK_LO_BIT_GFX10, _HI_BIT (field at bit 4) and
/// HSA_DBG_DISPATCH_INFO_ALWAYS_VALID (GFX 11 always sets up the trap temporaries).
const DBG_WATCH_ADDR_MASK_LO_BIT_GFX10: u64 = 7;
const DBG_WATCH_ADDR_MASK_HI_BIT: u64 = 29 << 4;
const DBG_DISPATCH_INFO_ALWAYS_VALID: u64 = 0x400;

/// HSA_MEM_HEAP_TYPE_SYSTEM, _FB_PUBLIC and _FB_PRIVATE.
pub const HEAP_TYPE_SYSTEM: u32 = 0;
pub const HEAP_TYPE_FB_PUBLIC: u32 = 1;
pub const HEAP_TYPE_FB_PRIVATE: u32 = 2;

/// CRAT_IOLINK_TYPE_PCIEXPRESS and the IO link flags.
pub const IOLINK_TYPE_PCIEXPRESS: u32 = 2;
pub const IOLINK_FLAGS_ENABLED: u32 = 1 << 0;
pub const IOLINK_FLAGS_NON_COHERENT: u32 = 1 << 1;
pub const IOLINK_FLAGS_NO_ATOMICS_32_BIT: u32 = 1 << 2;
pub const IOLINK_FLAGS_NO_ATOMICS_64_BIT: u32 = 1 << 3;
/// KFD_CRAT_INTRA_SOCKET_WEIGHT: the weight of a PCIe link to the CPU.
const PCIE_WEIGHT: u32 = 20;

/// HSA_CACHE_TYPE_* in the cache type field.
const CACHE_TYPE_DATA: u32 = 0x1;
const CACHE_TYPE_INSTRUCTION: u32 = 0x2;
const CACHE_TYPE_HSACU: u32 = 0x8;

/// The context save area sizing of kfd_queue_ctx_save_restore_size for gfx1100.
const VGPR_SIZE_PER_CU: u32 = 0x60000;
const SGPR_SIZE_PER_CU: u32 = 0x4000;
const LDS_SIZE_PER_CU: u32 = 0x10000;
const HWREG_SIZE_PER_CU: u32 = 0x1000;
const WAVES_PER_CU: u32 = 32;
const CNTL_STACK_BYTES_PER_WAVE: u32 = 12;
const CONTEXT_SAVE_AREA_HEADER_BYTES: u32 = 40;
const DEBUGGER_BYTES_PER_WAVE: u32 = 32;
const DEBUGGER_BYTES_ALIGN: u32 = 64;
/// The GPU page and the CPU page the areas are aligned to, and the EOP buffer size.
const GPU_PAGE_BYTES: u32 = 4096;
pub const EOP_BUFFER_SIZE: u32 = 4096;

/// What the bridge reports about the CPU side (kfd_create_vcrat_image_cpu inputs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFacts {
    pub cores: u32,
    pub ram_bytes: u64,
    /// cpufreq_quick_get_max(0) / 1000.
    pub max_clock_mhz: u32,
    /// From the DMI memory devices (0 when DMI has none).
    pub mem_width: u32,
    pub mem_clock_mhz: u32,
    /// The ACPI XSDT header's OEM id, table id and revision (zero without ACPI).
    pub platform_oem: u64,
    pub platform_id: u64,
    pub platform_rev: u64,
}

/// Everything the GPU node shows, fixed after attach.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopologyFacts {
    pub gpu_id: u32,
    pub gc: GcInfo,
    pub caches: GcCaches,
    pub cu_bitmap: [[u32; 4]; 4],
    pub active_cu: u32,
    pub mall_size: u64,
    pub vendor_id: u32,
    pub device_id: u32,
    pub rev_id: u32,
    pub location_id: u32,
    pub domain: u32,
    pub drm_render_minor: u32,
    pub max_engine_clk_mhz: u32,
    /// The VRAM KFD offers (total less the desktop floor), the visible part and its bus.
    pub local_mem_bytes: u64,
    pub large_bar: bool,
    pub vram_width: u32,
    pub mem_clk_max_mhz: u32,
    pub mec_fw_version: u32,
    pub sdma_fw_version: u32,
    pub capability: u32,
    pub capability2: u32,
    pub debug_prop: u64,
    pub unique_id: u64,
    /// PCIe bandwidth in MB/s for the GPU's link to the CPU.
    pub pcie_max_bandwidth: u32,
    /// AtomicOp requests to the root complex work (amdgpu have_atomics_support).
    pub pcie_atomics: bool,
    pub cpu: CpuFacts,
}

/// The per-node limits of the context save area (node_props cwsr_size, ctl_stack_size,
/// debug_memory_size and eop_buffer_size).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CwsrSizes {
    pub ctl_stack_size: u32,
    pub cwsr_size: u32,
    pub debug_memory_size: u32,
    pub eop_buffer_size: u32,
}

const fn align_up(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment) * alignment
}

/// kfd_queue_ctx_save_restore_size for gfx1100 with cu_count CUs.
pub fn cwsr_sizes(cu_count: u32) -> CwsrSizes {
    let waves = cu_count * WAVES_PER_CU;
    let per_cu = VGPR_SIZE_PER_CU + SGPR_SIZE_PER_CU + LDS_SIZE_PER_CU + HWREG_SIZE_PER_CU;
    let wg_data_size = align_up(cu_count * per_cu, GPU_PAGE_BYTES);
    let ctl_stack = waves * CNTL_STACK_BYTES_PER_WAVE + 8;
    let ctl_stack_size = align_up(CONTEXT_SAVE_AREA_HEADER_BYTES + ctl_stack, GPU_PAGE_BYTES);

    CwsrSizes {
        ctl_stack_size,
        cwsr_size: align_up(ctl_stack_size + wg_data_size, GPU_PAGE_BYTES),
        debug_memory_size: align_up(waves * DEBUGGER_BYTES_PER_WAVE, DEBUGGER_BYTES_ALIGN),
        eop_buffer_size: EOP_BUFFER_SIZE,
    }
}

/// CRC-16 with the kernel's crc16 table polynomial (0x8005 reflected, as lib/crc16.c).
fn crc16(mut crc: u16, bytes: &[u8]) -> u16 {
    for byte in bytes {
        crc ^= *byte as u16;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xa001 } else { crc >> 1 };
        }
    }

    crc
}

/// The PCI identity kfd_generate_gpu_id hashes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuIdInputs {
    pub devfn: u32,
    pub subsystem_vendor: u32,
    pub subsystem_device: u32,
    pub domain: u32,
    pub device: u32,
    pub bus: u32,
    pub local_mem_size: u64,
}

/// kfd_generate_gpu_id: the CRC-16 of the PCI identity, never zero. The topology holds
/// one GPU, so no uniqueness walk is needed.
pub fn generate_gpu_id(inputs: &GpuIdInputs) -> u32 {
    let words = [
        inputs.devfn,
        inputs.subsystem_vendor | inputs.subsystem_device << 16,
        inputs.domain,
        inputs.device,
        inputs.bus,
        inputs.local_mem_size as u32,
        (inputs.local_mem_size >> 32) as u32,
        // One XCC starting at 0: (ffs(xcc_mask) - 1) | (NUM_XCC << 16).
        1 << 16,
    ];
    let mut bytes = [0u8; 32];

    for (index, word) in words.iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }

    let id = crc16(0, &bytes) as u32 & ((1 << GPU_ID_HASH_WIDTH) - 1);
    id.max(1)
}

/// kfd_topology_set_capabilities and the rest of kfd_topology_add_device's bits for GC
/// 11.0.0. Debugger and SVM bits follow KF12 and KF11; per-queue reset is advertised for
/// GC 11.0.0 whatever the MES version, as upstream (reset_queues_mes falls back).
pub fn capabilities(rev_id: u32, debugger: bool, svm: bool, queue_reset: bool, debug_firmware: bool) -> (u32, u64) {
    let mut capability =
        (cap::DOORBELL_TYPE_2_0 << cap::DOORBELL_TYPE_TOTALBITS_SHIFT) & cap::DOORBELL_TYPE_TOTALBITS_MASK;
    let log_watch = WATCH_POINTS.trailing_zeros();

    capability |= cap::WATCH_POINTS_SUPPORTED;
    capability |= (log_watch << cap::WATCH_POINTS_TOTALBITS_SHIFT) & cap::WATCH_POINTS_TOTALBITS_MASK;
    capability |= (rev_id << cap::ASIC_REVISION_SHIFT) & cap::ASIC_REVISION_MASK;

    if debugger {
        capability |= cap::TRAP_DEBUG_SUPPORT
            | cap::TRAP_DEBUG_WAVE_LAUNCH_TRAP_OVERRIDE_SUPPORTED
            | cap::TRAP_DEBUG_WAVE_LAUNCH_MODE_SUPPORTED;
        if debug_firmware {
            capability |= cap::TRAP_DEBUG_FIRMWARE_SUPPORTED;
        }
    }

    if svm {
        capability |= cap::SVMAPI_SUPPORTED;
    }

    if queue_reset {
        capability |= cap::PER_QUEUE_RESET_SUPPORTED;
    }

    (capability, DBG_WATCH_ADDR_MASK_LO_BIT_GFX10 | DBG_WATCH_ADDR_MASK_HI_BIT | DBG_DISPATCH_INFO_ALWAYS_VALID)
}

/// One kfd_gpu_cache_info row (kfd_fill_gpu_cache_info_from_gfx_config with the GC 11
/// cache line sizes it hard-codes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CacheType {
    size_kb: u32,
    level: u32,
    line_size: u32,
    cache_type: u32,
    num_cu_shared: u32,
}

/// Cache types of GC 11: TCP, SQC instruction, SQC data, GL1, L2 and MALL.
const MAX_CACHE_TYPES: usize = 6;

fn cache_types(facts: &TopologyFacts) -> ([CacheType; MAX_CACHE_TYPES], usize) {
    let c = &facts.caches;
    let data = CACHE_TYPE_DATA | CACHE_TYPE_HSACU;
    let instruction = CACHE_TYPE_INSTRUCTION | CACHE_TYPE_HSACU;
    let max_cu_per_sh = facts.gc.max_cu_per_sh;
    let mut types = [CacheType::default(); MAX_CACHE_TYPES];
    let mut count = 0;
    let mut push = |entry: CacheType| {
        types[count] = entry;
        count += 1;
    };

    if c.tcp_l1_size != 0 {
        // num_cu_shared = gc_num_tcp_per_wpg / 2; GC 11 has two TCPs per WGP.
        push(CacheType { size_kb: c.tcp_l1_size, level: 1, line_size: 128, cache_type: data, num_cu_shared: 1 });
    }
    if c.l1_instruction_cache_size_per_sqc != 0 {
        push(CacheType {
            size_kb: c.l1_instruction_cache_size_per_sqc,
            level: 1,
            line_size: 128,
            cache_type: instruction,
            num_cu_shared: c.num_sqc_per_wgp * 2,
        });
    }
    if c.l1_data_cache_size_per_sqc != 0 {
        push(CacheType {
            size_kb: c.l1_data_cache_size_per_sqc,
            level: 1,
            line_size: 64,
            cache_type: data,
            num_cu_shared: c.num_sqc_per_wgp * 2,
        });
    }
    if c.gl1c_per_sa != 0 && c.gl1c_size_per_instance != 0 {
        push(CacheType {
            size_kb: c.gl1c_per_sa * c.gl1c_size_per_instance,
            level: 1,
            line_size: 128,
            cache_type: data,
            num_cu_shared: max_cu_per_sh,
        });
    }
    if c.gl2c_per_gpu != 0 {
        push(CacheType {
            size_kb: c.gl2c_per_gpu,
            level: 2,
            line_size: 128,
            cache_type: data,
            num_cu_shared: max_cu_per_sh,
        });
    }
    if facts.mall_size != 0 {
        push(CacheType {
            size_kb: (facts.mall_size / 1024) as u32,
            level: 3,
            line_size: 64,
            cache_type: data,
            num_cu_shared: max_cu_per_sh,
        });
    }

    (types, count)
}

/// One cache node of the GPU (struct kfd_cache_properties); sibling_map holds one bit
/// per CU slot, sibling_bits of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cache {
    pub processor_id_low: u32,
    pub level: u32,
    pub size_kb: u32,
    pub line_size: u32,
    pub cache_type: u32,
    pub sibling_map: [u8; MAX_SIBLING_BYTES],
    pub sibling_bytes: u32,
}

impl Default for Cache {
    fn default() -> Cache {
        Cache {
            processor_id_low: 0,
            level: 0,
            size_kb: 0,
            line_size: 0,
            cache_type: 0,
            sibling_map: [0; MAX_SIBLING_BYTES],
            sibling_bytes: 0,
        }
    }
}

/// Four bytes per SE and SH pair, as fill_in_l2_l3_pcache lays the map out.
pub const MAX_SIBLING_BYTES: usize = 4 * 4 * 4;

fn shared_mask(num_cu_shared: u32) -> u32 {
    if num_cu_shared >= 32 {
        u32::MAX
    } else {
        (1 << num_cu_shared) - 1
    }
}

/// cu_info->bitmap[0][i % 4][j + i / 4] as kfd_fill_cache_non_crat_info indexes it.
fn cu_bitmap(facts: &TopologyFacts, se: u32, sh: u32) -> u32 {
    let row = (se % 4) as usize;
    let column = (sh + se / 4) as usize;

    facts.cu_bitmap.get(row).and_then(|columns| columns.get(column)).copied().unwrap_or(0)
}

/// Walks every cache node in upstream order, calling visit with each; returns the count.
pub fn for_each_cache(facts: &TopologyFacts, mut visit: impl FnMut(u32, &Cache)) -> u32 {
    let (types, count) = cache_types(facts);
    let gc = &facts.gc;
    let mut index = 0;

    for kind in types[..count].iter() {
        let mut processor_id = GPU_PROCESSOR_ID_BASE;

        if kind.level == 1 {
            for se in 0..gc.max_shader_engines {
                for sh in 0..gc.max_sh_per_se {
                    let bitmap = cu_bitmap(facts, se, sh);
                    let mut cu = 0;

                    while cu < gc.max_cu_per_sh {
                        if let Some(cache) = l1_cache(kind, bitmap, processor_id, cu) {
                            visit(index, &cache);
                            index += 1;
                        }
                        let step = if cu + kind.num_cu_shared <= gc.max_cu_per_sh {
                            kind.num_cu_shared
                        } else {
                            gc.max_cu_per_sh - cu
                        };
                        processor_id += step;
                        cu += kind.num_cu_shared.max(1);
                    }
                }
            }
        } else if let Some(cache) = l2_l3_cache(facts, kind, processor_id) {
            visit(index, &cache);
            index += 1;
        }
    }

    index
}

/// fill_in_l1_pcache.
fn l1_cache(kind: &CacheType, bitmap: u32, processor_id: u32, cu_block: u32) -> Option<Cache> {
    let mask = (bitmap >> cu_block) & shared_mask(kind.num_cu_shared);
    if mask == 0 {
        return None;
    }

    let first = mask.trailing_zeros();
    let siblings = mask >> first;
    let mut cache = Cache {
        processor_id_low: processor_id + first,
        level: kind.level,
        size_kb: kind.size_kb,
        line_size: kind.line_size,
        cache_type: kind.cache_type,
        sibling_bytes: 4,
        ..Cache::default()
    };
    cache.sibling_map[..4].copy_from_slice(&siblings.to_le_bytes());

    Some(cache)
}

/// fill_in_l2_l3_pcache: one cache for the GPU, its map one word per SE and SH.
fn l2_l3_cache(facts: &TopologyFacts, kind: &CacheType, processor_id: u32) -> Option<Cache> {
    let gc = &facts.gc;
    let mut first_bitmap = 0;

    'search: for se in 0..gc.max_shader_engines {
        for sh in 0..gc.max_sh_per_se {
            let bitmap = facts.cu_bitmap[(se % 4) as usize][(sh % 4) as usize];
            if bitmap != 0 {
                first_bitmap = bitmap;
                break 'search;
            }
        }
    }

    let mut mask = first_bitmap & shared_mask(kind.num_cu_shared);
    if mask == 0 {
        return None;
    }

    let first = mask.trailing_zeros();
    mask >>= first;
    let mut cache = Cache {
        processor_id_low: processor_id + first,
        level: kind.level,
        size_kb: kind.size_kb,
        line_size: kind.line_size,
        cache_type: kind.cache_type,
        ..Cache::default()
    };
    let mut bytes = 0usize;

    for se in 0..gc.max_shader_engines {
        for sh in 0..gc.max_sh_per_se {
            if bytes + 4 > MAX_SIBLING_BYTES {
                break;
            }
            cache.sibling_map[bytes..bytes + 4].copy_from_slice(&mask.to_le_bytes());
            bytes += 4;
            mask = cu_bitmap(facts, se, sh) & shared_mask(kind.num_cu_shared);
        }
    }
    cache.sibling_bytes = bytes as u32;

    Some(cache)
}

/// The cache at index, walking the list again (sysfs reads are rare).
pub fn cache_at(facts: &TopologyFacts, wanted: u32) -> Option<Cache> {
    let mut found = None;

    for_each_cache(facts, |index, cache| {
        if index == wanted {
            found = Some(*cache);
        }
    });

    found
}

/// The number of caches of a node.
pub fn cache_count(facts: &TopologyFacts, node: u32) -> u32 {
    match node {
        GPU_NODE => for_each_cache(facts, |_, _| {}),
        _ => 0,
    }
}

// ---- file text

fn prop32(out: &mut dyn Write, name: &str, value: u32) -> fmt::Result {
    writeln!(out, "{name} {value}")
}

fn prop64(out: &mut dyn Write, name: &str, value: u64) -> fmt::Result {
    writeln!(out, "{name} {value}")
}

/// sysprops_show for generation_id.
pub fn write_generation(out: &mut dyn Write, generation: u32) -> fmt::Result {
    writeln!(out, "{generation}")
}

/// sysprops_show for system_properties.
pub fn write_system_properties(out: &mut dyn Write, facts: &TopologyFacts) -> fmt::Result {
    prop64(out, "platform_oem", facts.cpu.platform_oem)?;
    prop64(out, "platform_id", facts.cpu.platform_id)?;
    prop64(out, "platform_rev", facts.cpu.platform_rev)
}

/// node_show for gpu_id.
pub fn write_gpu_id(out: &mut dyn Write, facts: &TopologyFacts, node: u32) -> fmt::Result {
    let id = if node == GPU_NODE { facts.gpu_id } else { 0 };
    writeln!(out, "{id}")
}

/// node_show for name.
pub fn write_name(out: &mut dyn Write, node: u32) -> fmt::Result {
    let name = if node == GPU_NODE { GPU_NODE_NAME } else { "" };
    writeln!(out, "{name}")
}

/// node_show for properties.
pub fn write_node(out: &mut dyn Write, facts: &TopologyFacts, node: u32) -> fmt::Result {
    let gpu = node == GPU_NODE;
    let gc = &facts.gc;
    let cus = facts.active_cu;
    let sizes = cwsr_sizes(cus);
    let pick = |value: u32| if gpu { value } else { 0 };

    prop32(out, "cpu_cores_count", if gpu { 0 } else { facts.cpu.cores })?;
    prop32(out, "simd_count", pick(cus * SIMD_PER_CU))?;
    prop32(out, "mem_banks_count", 1)?;
    prop32(out, "caches_count", cache_count(facts, node))?;
    prop32(out, "io_links_count", 1)?;
    prop32(out, "p2p_links_count", 0)?;
    prop32(out, "cpu_core_id_base", 0)?;
    prop32(out, "simd_id_base", pick(GPU_PROCESSOR_ID_BASE))?;
    prop32(out, "max_waves_per_simd", pick(gc.max_waves_per_simd))?;
    prop32(out, "lds_size_in_kb", pick(LDS_SIZE_KB))?;
    prop32(out, "gds_size_in_kb", 0)?;
    prop32(out, "num_gws", pick(GWS_SIZE))?;
    prop32(out, "wave_front_size", pick(gc.wave_front_size))?;
    prop32(out, "array_count", pick(gc.max_shader_engines * gc.max_sh_per_se))?;
    prop32(out, "simd_arrays_per_engine", pick(gc.max_sh_per_se))?;
    prop32(out, "cu_per_simd_array", pick(gc.max_cu_per_sh))?;
    prop32(out, "simd_per_cu", pick(SIMD_PER_CU))?;
    prop32(out, "max_slots_scratch_cu", pick(gc.max_scratch_slots_per_cu))?;
    prop32(out, "gfx_target_version", pick(GFX_TARGET_VERSION))?;
    prop32(out, "vendor_id", pick(facts.vendor_id))?;
    prop32(out, "device_id", pick(facts.device_id))?;
    prop32(out, "location_id", pick(facts.location_id))?;
    prop32(out, "domain", pick(facts.domain))?;
    prop32(out, "drm_render_minor", pick(facts.drm_render_minor))?;
    prop64(out, "hive_id", 0)?;
    prop32(out, "num_sdma_engines", pick(SDMA_ENGINES))?;
    prop32(out, "num_sdma_xgmi_engines", 0)?;
    prop32(out, "num_sdma_queues_per_engine", pick(SDMA_QUEUES_PER_ENGINE))?;
    prop32(out, "num_cp_queues", pick(CP_QUEUES))?;
    prop32(out, "cwsr_size", pick(sizes.cwsr_size))?;
    prop32(out, "ctl_stack_size", pick(sizes.ctl_stack_size))?;

    if gpu {
        prop32(out, "max_engine_clk_fcompute", facts.max_engine_clk_mhz)?;
        prop64(out, "local_mem_size", 0)?;
        prop32(out, "fw_version", facts.mec_fw_version)?;
        prop32(out, "capability", facts.capability)?;
        prop32(out, "capability2", facts.capability2)?;
        prop64(out, "debug_prop", facts.debug_prop)?;
        prop32(out, "sdma_fw_version", facts.sdma_fw_version)?;
        prop64(out, "unique_id", facts.unique_id)?;
        prop32(out, "num_xcc", 1)?;
    }

    prop32(out, "max_engine_clk_ccompute", facts.cpu.max_clock_mhz)
}

/// mem_show for a node's only bank: system RAM for the CPU, local VRAM for the GPU.
pub fn write_mem_bank(out: &mut dyn Write, facts: &TopologyFacts, node: u32) -> fmt::Result {
    if node == GPU_NODE {
        let heap = if facts.large_bar { HEAP_TYPE_FB_PUBLIC } else { HEAP_TYPE_FB_PRIVATE };
        prop32(out, "heap_type", heap)?;
        prop64(out, "size_in_bytes", facts.local_mem_bytes)?;
        prop32(out, "flags", 0)?;
        prop32(out, "width", facts.vram_width)?;
        prop32(out, "mem_clk_max", facts.mem_clk_max_mhz)
    } else {
        prop32(out, "heap_type", HEAP_TYPE_SYSTEM)?;
        prop64(out, "size_in_bytes", facts.cpu.ram_bytes)?;
        prop32(out, "flags", 0)?;
        prop32(out, "width", facts.cpu.mem_width)?;
        prop32(out, "mem_clk_max", facts.cpu.mem_clock_mhz)
    }
}

/// kfd_cache_show.
pub fn write_cache(out: &mut dyn Write, cache: &Cache) -> fmt::Result {
    prop32(out, "processor_id_low", cache.processor_id_low)?;
    prop32(out, "level", cache.level)?;
    prop32(out, "size", cache.size_kb)?;
    prop32(out, "cache_line_size", cache.line_size)?;
    prop32(out, "cache_lines_per_tag", 0)?;
    prop32(out, "association", 0)?;
    prop32(out, "latency", 0)?;
    prop32(out, "type", cache.cache_type)?;
    out.write_str("sibling_map ")?;

    let bytes = &cache.sibling_map[..(cache.sibling_bytes as usize).min(MAX_SIBLING_BYTES)];
    let total = bytes.len() * 8;
    let mut written = 0;
    for byte in bytes {
        for bit in 0..8 {
            written += 1;
            let separator = if written == total { "\n" } else { "," };
            write!(out, "{}{separator}", (byte >> bit) & 1)?;
        }
    }

    Ok(())
}

/// iolink_show for the one PCIe link of a node: GPU to CPU, or its inbound twin. The
/// GPU side keeps atomics (MEC 2680 acknowledges PCIe atomics); the CPU side is non
/// coherent, as kfd_set_iolink_non_coherent marks a CPU to GPU PCIe link.
pub fn write_io_link(out: &mut dyn Write, facts: &TopologyFacts, node: u32) -> fmt::Result {
    // kfd_set_iolink_no_atomics: without PCIe atomics both directions say so.
    let no_atomics = if facts.pcie_atomics { 0 } else { IOLINK_FLAGS_NO_ATOMICS_32_BIT | IOLINK_FLAGS_NO_ATOMICS_64_BIT };
    let (from, to, flags) = if node == GPU_NODE {
        (GPU_NODE, CPU_NODE, IOLINK_FLAGS_ENABLED | no_atomics)
    } else {
        (CPU_NODE, GPU_NODE, IOLINK_FLAGS_ENABLED | IOLINK_FLAGS_NON_COHERENT | no_atomics)
    };

    prop32(out, "type", IOLINK_TYPE_PCIEXPRESS)?;
    prop32(out, "version_major", 0)?;
    prop32(out, "version_minor", 0)?;
    prop32(out, "node_from", from)?;
    prop32(out, "node_to", to)?;
    prop32(out, "weight", PCIE_WEIGHT)?;
    prop32(out, "min_latency", 0)?;
    prop32(out, "max_latency", 0)?;
    prop32(out, "min_bandwidth", 0)?;
    prop32(out, "max_bandwidth", facts.pcie_max_bandwidth)?;
    prop32(out, "recommended_transfer_size", 0)?;
    prop32(out, "recommended_sdma_engine_id_mask", (1 << SDMA_ENGINES) - 1)?;
    prop32(out, "flags", flags)
}

/// amdgpu_amdkfd_get_pcie_bandwidth_mbytes for a link of lanes at PCIe generation gen.
pub fn pcie_bandwidth_mbytes(gen: u32, lanes: u32) -> u32 {
    let mbits_per_lane = match gen {
        1 => 2500,
        2 => 5000,
        3 => 8000,
        4 => 16000,
        5 => 32000,
        _ => 0,
    };

    lanes * mbits_per_lane / 8
}

/// The sysfs files the bridge creates, each shown by show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TopologyFile {
    GenerationId = 0,
    SystemProperties = 1,
    NodeGpuId = 2,
    NodeName = 3,
    NodeProperties = 4,
    MemBank = 5,
    Cache = 6,
    IoLink = 7,
}

impl TopologyFile {
    pub fn from_raw(raw: u32) -> Option<TopologyFile> {
        const ALL: [TopologyFile; 8] = [
            TopologyFile::GenerationId,
            TopologyFile::SystemProperties,
            TopologyFile::NodeGpuId,
            TopologyFile::NodeName,
            TopologyFile::NodeProperties,
            TopologyFile::MemBank,
            TopologyFile::Cache,
            TopologyFile::IoLink,
        ];

        ALL.get(raw as usize).copied()
    }
}

/// Writes one file's text; index picks the cache (others have one entry per node).
pub fn show(
    out: &mut dyn Write,
    facts: &TopologyFacts,
    generation: u32,
    file: TopologyFile,
    node: u32,
    index: u32,
) -> fmt::Result {
    if node >= NODE_COUNT {
        return Err(fmt::Error);
    }

    match file {
        TopologyFile::GenerationId => write_generation(out, generation),
        TopologyFile::SystemProperties => write_system_properties(out, facts),
        TopologyFile::NodeGpuId => write_gpu_id(out, facts, node),
        TopologyFile::NodeName => write_name(out, node),
        TopologyFile::NodeProperties => write_node(out, facts, node),
        TopologyFile::MemBank => write_mem_bank(out, facts, node),
        TopologyFile::IoLink => write_io_link(out, facts, node),
        TopologyFile::Cache => match (node, cache_at(facts, index)) {
            (GPU_NODE, Some(cache)) => write_cache(out, &cache),
            _ => Err(fmt::Error),
        },
    }
}
