//! Module: tests::core::support::gpu_model
//! Purpose: a command processor double for submission tests: it finds queues from the
//! registers, KIQ packets and MES frames the driver writes, runs PM4, SDMA and MES work
//! on doorbell writes, writes fences and posts interrupt vectors to the IH ring.
//! Created: 2026-12-09
//! Architecture: VRAM lives in the PSP model's page store; the device double routes GC,
//! OSSSYS and doorbell traffic here. It answers the polls bring-up waits on.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

use slate_xtx::device::discovery::IpMap;
use slate_xtx::ip::mes11_api as api;
use slate_xtx::ip::mqd_v11;
use slate_xtx::ip::pm4;
use slate_xtx::ip::vmhub::{GART_INVALIDATION_ENGINE, GFXHUB_REGS};
use slate_xtx::regs::gc_11_0_0 as gc;
use slate_xtx::regs::osssys_6_0_0 as oss;
use slate_xtx::regs::vcn_4_0_0 as vcn;
use slate_xtx::regs::{resolve, Reg};

use super::psp_model::PspModel;

/// The MES scheduler firmware version the double reports through CP_MES_GP3_LO.
pub const MES_SCHED_VERSION: u32 = 0x86;

/// SOC21 IH clients and sources the double raises.
const CLIENT_GRBM_CP: u32 = 0x14;
const CLIENT_GFX: u32 = 0x0a;
const SRC_CP_EOP: u32 = 181;
const SRC_SDMA_TRAP: u32 = 49;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueKind {
    Cp {
        me: u32,
        pipe: u32,
        queue: u32,
    },
    Mes,
    Sdma(u32),
    /// A VCN 4.0 unified ring (instance) and the JPEG 4.0 decode ring.
    Vcn(u32),
    Jpeg,
}

/// SOC21 IH clients of the video engines and their trap sources.
const CLIENT_VCN: [u32; 2] = [0x10, 0x0e];
const SRC_VCN_ENC: u32 = 119;
const SRC_JPEG_DECODE: u32 = 153;
/// The JPEG decode ring's internal registers the double interprets.
const JPEG_PITCH_INTERNAL: u32 = 0x401f;
const JPEG_GPCOM_CMD_INTERNAL: u32 = 0x4029;
const JPEG_GPCOM_DATA0_INTERNAL: u32 = 0x402a;
const JPEG_WR_BAR_LOW_INTERNAL: u32 = 0x40ea;
const JPEG_WR_BAR_HIGH_INTERNAL: u32 = 0x40eb;
/// The decode ring's IB registers: address, size (which starts it) and the JPEG VMIDs.
const JPEG_IB_BAR_LOW_INTERNAL: u32 = 0x40e8;
const JPEG_IB_BAR_HIGH_INTERNAL: u32 = 0x40e9;
const JPEG_IB_SIZE_INTERNAL: u32 = 0x4082;
const JPEG_VMID_INTERNAL: u32 = 0x40d1;

/// One video ring as registers set it: base, size in dwords, doorbell.
#[derive(Clone, Copy, Debug, Default)]
struct VideoRing {
    base_mc: u64,
    size_dw: u64,
    doorbell: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Queue {
    pub kind: QueueKind,
    pub base_mc: u64,
    pub size_dw: u64,
    pub rptr: u64,
    pub rptr_report_mc: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Ih {
    base_mc: u64,
    size: u64,
    wptr: u64,
    wptr_mc: u64,
    enabled: bool,
}

/// One HQD's base, size, read-pointer report and write pointer, as registers set them.
type HqdState = (u64, u64, u64, u32);

pub struct GpuModel {
    vram_start: u64,
    dw: HashMap<&'static str, u32>,
    pub regs: HashMap<u32, u32>,
    pub queues: HashMap<u32, Queue>,
    pub doorbells: Vec<(u32, u64)>,
    pub mes_frames: Vec<u32>,
    pub interrupts: u32,
    pub hang: bool,
    /// Queues (by doorbell) that stop executing: their doorbells only record the write
    /// pointer, until a reset or a remap brings them back (recovery tests).
    pub hung: HashSet<u32>,
    pub stall_gfx_until_reset: bool,
    pub stuck_hqd: bool,
    pub stuck_primary_hqd: bool,
    pub stuck_direct: bool,
    pub drop_reset_ack: bool,
    pub nack_gfx_reset: bool,
    pub fail_cp_test: bool,
    pub cp_reset_writes: Vec<u32>,
    pub vmid_reset_writes: Vec<u32>,
    pub rs64_reloads: u32,
    pending: HashMap<u32, u64>,
    /// MES stops answering API frames (recovery tests).
    pub mes_frozen: bool,
    selected: (u32, u32, u32),
    hqd: HashMap<(u32, u32, u32), HqdState>,
    sdma: [(u64, u64, u64, u32); 2],
    ih: Ih,
    /// VCN instance 0 and 1 rings, then JPEG; register dwords per instance.
    video: [VideoRing; 3],
    vcn_dw: [HashMap<&'static str, u32>; 2],
    jpeg_internal: HashMap<u32, u32>,
    /// SRAM tables PSP loaded for VCN (VCN0_RAM, VCN1_RAM): every pair written.
    pub vcn_sram_loads: u32,
    /// Every video IB executed: VCN instance (2 for JPEG), VMID and its dwords.
    pub video_ibs: Vec<(u32, u32, Vec<u32>)>,
}

fn at(map: &IpMap, reg: Reg) -> u32 {
    resolve(map, reg, 0).unwrap()
}

impl GpuModel {
    pub fn new(map: &IpMap, vram_start: u64) -> GpuModel {
        let mut dw = HashMap::new();
        let regs: [(&'static str, Reg); 31] = [
            ("vmid_reset", gc::CP_VMID_RESET),
            ("pfp_pc", gc::CP_PFP_PRGRM_CNTR_START),
            ("safe_mode", gc::RLC_SAFE_MODE),
            ("soft_reset", gc::GRBM_SOFT_RESET),
            ("gfx_hqd_active", gc::CP_GFX_HQD_ACTIVE),
            ("sdma0_reset", gc::SDMA0_QUEUE_RESET_REQ),
            ("sdma1_reset", gc::SDMA1_QUEUE_RESET_REQ),
            ("cp_stat", gc::CP_STAT),
            ("bootload", gc::RLC_RLCS_BOOTLOAD_STATUS),
            ("gp3", gc::CP_MES_GP3_LO),
            ("grbm_cntl", gc::GRBM_GFX_CNTL),
            ("hqd_base", gc::CP_HQD_PQ_BASE),
            ("hqd_base_hi", gc::CP_HQD_PQ_BASE_HI),
            ("hqd_control", gc::CP_HQD_PQ_CONTROL),
            ("hqd_doorbell", gc::CP_HQD_PQ_DOORBELL_CONTROL),
            ("hqd_report", gc::CP_HQD_PQ_RPTR_REPORT_ADDR),
            ("hqd_report_hi", gc::CP_HQD_PQ_RPTR_REPORT_ADDR_HI),
            ("hqd_active", gc::CP_HQD_ACTIVE),
            ("sdma0_status", gc::SDMA0_STATUS_REG),
            ("sdma1_status", gc::SDMA1_STATUS_REG),
            ("grbm_status", gc::GRBM_STATUS),
            ("ih_base", oss::IH_RB_BASE),
            ("ih_base_hi", oss::IH_RB_BASE_HI),
            ("ih_cntl", oss::IH_RB_CNTL),
            ("ih_wptr_lo", oss::IH_RB_WPTR_ADDR_LO),
            ("ih_wptr_hi", oss::IH_RB_WPTR_ADDR_HI),
            ("sdma_rb_base", gc::SDMA0_QUEUE0_RB_BASE),
            ("sdma_rb_cntl", gc::SDMA0_QUEUE0_RB_CNTL),
            ("sdma_doorbell", gc::SDMA0_QUEUE0_DOORBELL_OFFSET),
            ("sdma_rptr_lo", gc::SDMA0_QUEUE0_RB_RPTR_ADDR_LO),
            ("sdma_rptr_hi", gc::SDMA0_QUEUE0_RB_RPTR_ADDR_HI),
        ];
        for (name, reg) in regs {
            dw.insert(name, at(map, reg));
        }

        let engine = |reg: Reg| at(map, reg) + GART_INVALIDATION_ENGINE * GFXHUB_REGS.eng_distance();
        dw.insert("gfx_sem", engine(gc::GCVM_INVALIDATE_ENG0_SEM));
        dw.insert("gfx_ack", engine(gc::GCVM_INVALIDATE_ENG0_ACK));
        dw.insert("scratch", at(map, gc::SCRATCH_REG0));

        let video_regs: [(&'static str, Reg); 16] = [
            ("rb_base_lo", vcn::UVD_RB_BASE_LO),
            ("rb_base_hi", vcn::UVD_RB_BASE_HI),
            ("rb_size", vcn::UVD_RB_SIZE),
            ("rb_rptr", vcn::UVD_RB_RPTR),
            ("rb_wptr", vcn::UVD_RB_WPTR),
            ("rb_db", vcn::VCN_RB1_DB_CTRL),
            ("jrbc_base_lo", vcn::UVD_LMI_JRBC_RB_64BIT_BAR_LOW),
            ("jrbc_base_hi", vcn::UVD_LMI_JRBC_RB_64BIT_BAR_HIGH),
            ("jrbc_size", vcn::UVD_JRBC_RB_SIZE),
            ("jrbc_rptr", vcn::UVD_JRBC_RB_RPTR),
            ("jrbc_wptr", vcn::UVD_JRBC_RB_WPTR),
            ("jpeg_db", vcn::VCN_JPEG_DB_CTRL),
            ("jpeg_pitch", vcn::UVD_JPEG_PITCH),
            ("pgfsm_config", vcn::UVD_PGFSM_CONFIG),
            ("pgfsm_status", vcn::UVD_PGFSM_STATUS),
            ("jrbc_status", vcn::UVD_JRBC_STATUS),
        ];
        let vcn_dw = [0u8, 1].map(|instance| {
            video_regs
                .iter()
                .filter_map(|(name, reg)| resolve(map, *reg, instance).ok().map(|dword| (*name, dword)))
                .collect()
        });

        GpuModel {
            vram_start,
            dw,
            regs: HashMap::new(),
            queues: HashMap::new(),
            doorbells: Vec::new(),
            mes_frames: Vec::new(),
            interrupts: 0,
            hang: false,
            hung: HashSet::new(),
            stall_gfx_until_reset: false,
            stuck_hqd: false,
            stuck_primary_hqd: false,
            stuck_direct: false,
            drop_reset_ack: false,
            nack_gfx_reset: false,
            fail_cp_test: false,
            cp_reset_writes: Vec::new(),
            vmid_reset_writes: Vec::new(),
            rs64_reloads: 0,
            pending: HashMap::new(),
            mes_frozen: false,
            selected: (0, 0, 0),
            hqd: HashMap::new(),
            sdma: [(0, 0, 0, 0); 2],
            ih: Ih::default(),
            video: [VideoRing::default(); 3],
            vcn_dw,
            jpeg_internal: HashMap::new(),
            vcn_sram_loads: 0,
            video_ibs: Vec::new(),
        }
    }

    fn is(&self, name: &str, dword: u32) -> bool {
        self.dw.get(name) == Some(&dword)
    }

    /// Answers the registers bring-up polls; None leaves the read to the next double.
    pub fn read(&mut self, dword: u32) -> Option<u32> {
        if self.stuck_direct && self.is("gfx_hqd_active", dword) {
            return Some(1);
        }
        if self.stuck_primary_hqd && self.selected == (0, 0, 0) && self.is("gfx_hqd_active", dword) {
            return Some(1);
        }
        if self.stuck_hqd && self.selected == (0, 0, 1) && self.is("gfx_hqd_active", dword) {
            return Some(1);
        }
        if self.is("safe_mode", dword)
            || self.is("vmid_reset", dword)
            || self.is("cp_stat", dword)
            || self.is("hqd_active", dword)
            || self.is("grbm_status", dword)
            || self.is("gfx_hqd_active", dword)
            || self.is("sdma0_reset", dword)
            || self.is("sdma1_reset", dword)
        {
            return Some(0);
        }
        if self.is("bootload", dword) {
            return Some(gc::rlc_rlcs_bootload_status::BOOTLOAD_COMPLETE.mask);
        }
        if self.is("gp3", dword) {
            return Some(MES_SCHED_VERSION);
        }
        if self.is("sdma0_status", dword) || self.is("sdma1_status", dword) {
            return Some(gc::sdma0_status_reg::IDLE.mask);
        }
        if self.is("gfx_sem", dword) || self.is("gfx_ack", dword) {
            return Some(1);
        }
        self.regs.get(&dword).copied()
    }

    /// Watches the writes that set up queues and the IH ring; also keeps the value.
    pub fn write(&mut self, dword: u32, value: u32) {
        if self.is("vmid_reset", dword) {
            self.vmid_reset_writes.push(value);
            if value & 0xffff_fffe == 0xffff_fffe {
                self.stuck_direct = false;
            }
        }
        if self.is("pfp_pc", dword) {
            self.rs64_reloads += 1;
        }
        if self.is("soft_reset", dword) {
            self.cp_reset_writes.push(value);
            if value & gc::grbm_soft_reset::SOFT_RESET_CP.mask != 0 {
                self.stuck_primary_hqd = false;
                self.stall_gfx_until_reset = self.fail_cp_test;
                self.queues.retain(|_, q| !matches!(q.kind, QueueKind::Cp { .. } | QueueKind::Mes));
                self.pending.retain(|index, _| self.queues.contains_key(index));
                self.hung.retain(|index| self.queues.contains_key(index));
            }
        }
        self.regs.insert(dword, value);
        self.write_video(dword, value);
        let names =
            ["hqd_base", "hqd_base_hi", "hqd_control", "hqd_report", "hqd_report_hi", "hqd_doorbell", "hqd_active"];
        let [b_base, b_base_hi, b_control, b_report, b_report_hi, b_doorbell, b_active] =
            names.map(|name| self.dw[name]);

        if self.is("grbm_cntl", dword) {
            let me = gc::grbm_gfx_cntl::MEID.get(value);
            let pipe = gc::grbm_gfx_cntl::PIPEID.get(value);
            let queue = gc::grbm_gfx_cntl::QUEUEID.get(value);
            self.selected = (me, pipe, queue);
            return;
        }

        let key = self.selected;
        let hqd = self.hqd.entry(key).or_insert((0, 0, 0, 0));
        if dword == b_base {
            hqd.0 = (hqd.0 & !0xffff_ffff) | value as u64;
        } else if dword == b_base_hi {
            hqd.0 = (hqd.0 & 0xffff_ffff) | ((value as u64) << 32);
        } else if dword == b_control {
            hqd.1 = 2u64 << gc::cp_hqd_pq_control::QUEUE_SIZE.get(value);
        } else if dword == b_report {
            hqd.2 = (hqd.2 & !0xffff_ffff) | value as u64;
        } else if dword == b_report_hi {
            hqd.2 = (hqd.2 & 0xffff_ffff) | ((value as u64) << 32);
        } else if dword == b_doorbell {
            hqd.3 = gc::cp_hqd_pq_doorbell_control::DOORBELL_OFFSET.get(value);
        } else if dword == b_active && value & 1 != 0 {
            let (base_256, size_dw, report, doorbell) = *hqd;
            let (me, pipe, queue) = key;
            self.queues.insert(
                doorbell,
                Queue {
                    kind: QueueKind::Cp { me, pipe, queue },
                    base_mc: base_256 << 8,
                    size_dw,
                    rptr: 0,
                    rptr_report_mc: report,
                },
            );
        }

        for instance in 0..2u32 {
            let step = instance * 0x600;
            let sdma = &mut self.sdma[instance as usize];
            if dword == self.dw["sdma_rb_base"] + step {
                sdma.0 = (value as u64) << 8;
            } else if dword == self.dw["sdma_rb_cntl"] + step {
                sdma.1 = 1u64 << gc::sdma0_queue0_rb_cntl::RB_SIZE.get(value);
                if gc::sdma0_queue0_rb_cntl::RB_ENABLE.get(value) != 0 {
                    let (base_mc, size_dw, report, doorbell) = *sdma;
                    self.hung.remove(&doorbell);
                    self.queues.insert(
                        doorbell,
                        Queue { kind: QueueKind::Sdma(instance), base_mc, size_dw, rptr: 0, rptr_report_mc: report },
                    );
                }
            } else if dword == self.dw["sdma_doorbell"] + step {
                sdma.3 = gc::sdma0_queue0_doorbell_offset::OFFSET.get(value);
            } else if dword == self.dw["sdma_rptr_lo"] + step {
                sdma.2 = (sdma.2 & !0xffff_ffff) | value as u64;
            } else if dword == self.dw["sdma_rptr_hi"] + step {
                sdma.2 = (sdma.2 & 0xffff_ffff) | ((value as u64) << 32);
            }
        }

        if self.is("ih_base", dword) {
            self.ih.base_mc = (self.ih.base_mc & !0xff_ffff_ffff) | ((value as u64) << 8);
        } else if self.is("ih_base_hi", dword) {
            self.ih.base_mc = (self.ih.base_mc & 0xff_ffff_ffff) | ((value as u64 & 0xff) << 40);
        } else if self.is("ih_cntl", dword) {
            self.ih.size = 4u64 << oss::ih_rb_cntl::RB_SIZE.get(value);
            self.ih.enabled = oss::ih_rb_cntl::RB_ENABLE.get(value) != 0;
        } else if self.is("ih_wptr_lo", dword) {
            self.ih.wptr_mc = (self.ih.wptr_mc & !0xffff_ffff) | value as u64;
        } else if self.is("ih_wptr_hi", dword) {
            self.ih.wptr_mc = (self.ih.wptr_mc & 0xffff_ffff) | ((value as u64) << 32);
        }
    }

    fn vcn_is(&self, instance: usize, name: &str, dword: u32) -> bool {
        self.vcn_dw[instance].get(name) == Some(&dword)
    }

    /// VCN and JPEG ring programming: a ring becomes a queue when its doorbell is enabled
    /// and comes back from a hang when start rewrites its pointers (a ring reset).
    fn write_video(&mut self, dword: u32, value: u32) {
        for instance in 0..2 {
            let ring = &mut self.video[instance];
            let names = &self.vcn_dw[instance];
            let is = |name: &str| names.get(name) == Some(&dword);

            if is("rb_base_lo") {
                ring.base_mc = (ring.base_mc & !0xffff_ffff) | value as u64;
            } else if is("rb_base_hi") {
                ring.base_mc = (ring.base_mc & 0xffff_ffff) | ((value as u64) << 32);
            } else if is("rb_size") {
                ring.size_dw = value as u64;
            } else if is("rb_db") && vcn::vcn_rb1_db_ctrl::EN.get(value) != 0 {
                ring.doorbell = vcn::vcn_rb1_db_ctrl::OFFSET.get(value);
                let ring = *ring;
                self.hung.remove(&ring.doorbell);
                self.pending.remove(&ring.doorbell);
                self.queues.insert(
                    ring.doorbell,
                    Queue {
                        kind: QueueKind::Vcn(instance as u32),
                        base_mc: ring.base_mc,
                        size_dw: ring.size_dw,
                        rptr: 0,
                        rptr_report_mc: 0,
                    },
                );
            }
        }

        let jpeg = &mut self.video[2];
        let names = &self.vcn_dw[0];
        let is = |name: &str| names.get(name) == Some(&dword);
        if is("jrbc_base_lo") {
            jpeg.base_mc = (jpeg.base_mc & !0xffff_ffff) | value as u64;
        } else if is("jrbc_base_hi") {
            jpeg.base_mc = (jpeg.base_mc & 0xffff_ffff) | ((value as u64) << 32);
        } else if is("jrbc_size") {
            jpeg.size_dw = value as u64;
            // jpeg_v4_0_start programs the size last: the ring restarts at zero.
            let ring = *jpeg;
            if ring.doorbell != 0 {
                self.hung.remove(&ring.doorbell);
                self.pending.remove(&ring.doorbell);
                self.queues.insert(
                    ring.doorbell,
                    Queue {
                        kind: QueueKind::Jpeg,
                        base_mc: ring.base_mc,
                        size_dw: ring.size_dw,
                        rptr: 0,
                        rptr_report_mc: 0,
                    },
                );
            }
        } else if is("jpeg_db") && vcn::vcn_jpeg_db_ctrl::EN.get(value) != 0 {
            jpeg.doorbell = vcn::vcn_jpeg_db_ctrl::OFFSET.get(value);
        } else if is("pgfsm_config") {
            // The UVDJ power state follows its config: 1 powers on (status 0), 2 off.
            let config = vcn::uvd_pgfsm_config::UVDJ_PWR_CONFIG.get(value);
            let status = if config == 2 { 2 } else { 0 };
            let dword = self.vcn_dw[0]["pgfsm_status"];
            let current = self.regs.get(&dword).copied().unwrap_or(0);
            self.regs.insert(dword, vcn::uvd_pgfsm_status::UVDJ_PWR_STATUS.set(current, status));
        }
    }

    /// Runs unified-queue commands: END, NO_OP, IB, FENCE, TRAP, REG_WRITE, REG_WAIT. An IB
    /// holds firmware parameters, not ring commands: the double records what it carried.
    fn run_vcn(&mut self, mem: &mut PspModel, words: &[u32], instance: u32) {
        let mut index = 0;
        while index < words.len() {
            let length = match words[index] {
                0x2 => 5,
                0x3 => 4,
                0xb => 3,
                0xc => 4,
                _ => 1,
            };
            let body = &words[index..(index + length).min(words.len())];
            match body[0] {
                0x2 if body.len() == 5 => {
                    let address = body[2] as u64 | ((body[3] as u64) << 32);
                    let ib: Vec<u32> = (0..body[4] as u64).map(|i| self.word(mem, address + i * 4)).collect();
                    self.video_ibs.push((instance, body[1], ib));
                }
                0x3 if body.len() == 4 => {
                    let address = body[1] as u64 | ((body[2] as u64) << 32);
                    self.put(mem, address, body[3]);
                }
                0x4 => self.interrupt(mem, CLIENT_VCN[instance as usize], SRC_VCN_ENC, 0),
                _ => {}
            }
            index += length;
        }
    }

    /// Runs JPEG decode-ring packets: PACKET0 and PACKETJ type 0 writes of internal
    /// registers, the GPCOM fence command and the type 7 trap.
    fn run_jpeg(&mut self, mem: &mut PspModel, words: &[u32]) {
        for pair in words.chunks(2) {
            let (header, value) = (pair[0], pair.get(1).copied().unwrap_or(0));
            let kind = header >> 28;
            let reg = header & 0x3ffff;

            if header >> 30 == 0 && reg == JPEG_PITCH_INTERNAL {
                let dword = self.vcn_dw[0]["jpeg_pitch"];
                self.regs.insert(dword, value);
                continue;
            }

            match kind {
                0 if reg == JPEG_IB_SIZE_INTERNAL => {
                    let low = self.jpeg_internal.get(&JPEG_IB_BAR_LOW_INTERNAL).copied().unwrap_or(0) as u64;
                    let high = self.jpeg_internal.get(&JPEG_IB_BAR_HIGH_INTERNAL).copied().unwrap_or(0) as u64;
                    let address = low | (high << 32);
                    let ib: Vec<u32> = (0..value as u64).map(|i| self.word(mem, address + i * 4)).collect();
                    self.video_ibs.push((
                        2,
                        self.jpeg_internal.get(&JPEG_VMID_INTERNAL).copied().unwrap_or(0),
                        ib.clone(),
                    ));
                    self.run_jpeg(mem, &ib);
                }
                0 => {
                    self.jpeg_internal.insert(reg, value);
                    if reg == JPEG_GPCOM_CMD_INTERNAL && value == 0x8 {
                        let low = self.jpeg_internal.get(&JPEG_WR_BAR_LOW_INTERNAL).copied().unwrap_or(0) as u64;
                        let high = self.jpeg_internal.get(&JPEG_WR_BAR_HIGH_INTERNAL).copied().unwrap_or(0) as u64;
                        let seq = self.jpeg_internal.get(&JPEG_GPCOM_DATA0_INTERNAL).copied().unwrap_or(0);
                        self.put(mem, low | (high << 32), seq);
                    }
                }
                7 => self.interrupt(mem, CLIENT_VCN[0], SRC_JPEG_DECODE, 0),
                _ => {}
            }
        }
    }

    fn offset(&self, mc: u64) -> u64 {
        mc - self.vram_start
    }

    fn word(&self, mem: &PspModel, mc: u64) -> u32 {
        mem.u32_at(self.offset(mc))
    }

    fn put(&self, mem: &mut PspModel, mc: u64, value: u32) {
        mem.set(self.offset(mc), &value.to_le_bytes());
    }

    fn put64(&self, mem: &mut PspModel, mc: u64, value: u64) {
        mem.set(self.offset(mc), &value.to_le_bytes());
    }

    /// Writes one interrupt vector into the IH ring and moves its write pointer.
    fn interrupt(&mut self, mem: &mut PspModel, client: u32, src: u32, ring_id: u32) {
        if !self.ih.enabled || self.ih.size == 0 {
            return;
        }

        let words = [client | (src << 8) | (ring_id << 16), 0, 0, 0, 0, 0, 0, 0];
        for (index, value) in words.iter().enumerate() {
            self.put(mem, self.ih.base_mc + self.ih.wptr + index as u64 * 4, *value);
        }
        self.ih.wptr = (self.ih.wptr + 32) % self.ih.size;
        self.put(mem, self.ih.wptr_mc, self.ih.wptr as u32);
        self.interrupts += 1;
    }

    /// A doorbell write: runs the named queue up to the new write pointer.
    pub fn doorbell(&mut self, mem: &mut PspModel, index: u32, value: u64) {
        self.doorbells.push((index, value));

        if self.hang {
            return;
        }
        if self.hung.contains(&index)
            || (self.stall_gfx_until_reset
                && self.queues.get(&index).is_some_and(|q| matches!(q.kind, QueueKind::Cp { me: 0, .. })))
        {
            self.pending.insert(index, value);
            return;
        }

        let mut queue = match self.queues.get(&index) {
            Some(queue) => *queue,
            None => return,
        };

        let wptr = match queue.kind {
            QueueKind::Sdma(_) => value >> 2,
            _ => value,
        };

        let mut words = Vec::new();
        while queue.rptr != wptr {
            let position = queue.rptr % queue.size_dw;
            words.push(self.word(mem, queue.base_mc + position * 4));
            queue.rptr += 1;
            // Video rings use ring-masked pointers (support_64bit_ptrs is false).
            if matches!(queue.kind, QueueKind::Vcn(_) | QueueKind::Jpeg) {
                queue.rptr %= queue.size_dw;
            }
        }

        match queue.kind {
            QueueKind::Cp { me, pipe, queue: q } => self.run_pm4(mem, &words, (me, pipe, q)),
            QueueKind::Mes => self.run_mes(mem, &words),
            QueueKind::Sdma(instance) => self.run_sdma(mem, &words, instance),
            QueueKind::Vcn(instance) => self.run_vcn(mem, &words, instance),
            QueueKind::Jpeg => self.run_jpeg(mem, &words),
        }

        match queue.kind {
            QueueKind::Sdma(_) => self.put64(mem, queue.rptr_report_mc, queue.rptr << 2),
            QueueKind::Vcn(instance) => {
                let names = &self.vcn_dw[instance as usize];
                let (rptr, wptr) = (names["rb_rptr"], names["rb_wptr"]);
                self.regs.insert(rptr, (queue.rptr % queue.size_dw) as u32);
                self.regs.insert(wptr, (queue.rptr % queue.size_dw) as u32);
            }
            QueueKind::Jpeg => {
                let names = &self.vcn_dw[0];
                let (rptr, wptr, status) = (names["jrbc_rptr"], names["jrbc_wptr"], names["jrbc_status"]);
                self.regs.insert(rptr, (queue.rptr % queue.size_dw) as u32);
                self.regs.insert(wptr, (queue.rptr % queue.size_dw) as u32);
                self.regs.insert(status, vcn::uvd_jrbc_status::RB_JOB_DONE.mask);
            }
            _ => self.put(mem, queue.rptr_report_mc, queue.rptr as u32),
        }
        self.queues.insert(index, queue);
    }

    /// Registers a queue from a compute or gfx MQD in VRAM.
    fn map_from_mqd(&mut self, mem: &PspModel, mqd_mc: u64, doorbell: u32, kind: QueueKind, gfx: bool) {
        let field = |index: usize| self.word(mem, mqd_mc + index as u64 * 4) as u64;
        let (base, size, report) = if gfx {
            use mqd_v11::gfx as m;
            let size = 2u64 << gc::cp_gfx_hqd_cntl::RB_BUFSZ.get(field(m::CP_GFX_HQD_CNTL) as u32);
            (
                (field(m::CP_GFX_HQD_BASE) | (field(m::CP_GFX_HQD_BASE_HI) << 32)) << 8,
                size,
                field(m::CP_GFX_HQD_RPTR_ADDR) | (field(m::CP_GFX_HQD_RPTR_ADDR_HI) << 32),
            )
        } else {
            use mqd_v11::compute as m;
            let size = 2u64 << gc::cp_hqd_pq_control::QUEUE_SIZE.get(field(m::CP_HQD_PQ_CONTROL) as u32);
            (
                (field(m::CP_HQD_PQ_BASE_LO) | (field(m::CP_HQD_PQ_BASE_HI) << 32)) << 8,
                size,
                field(m::CP_HQD_PQ_RPTR_REPORT_ADDR_LO) | (field(m::CP_HQD_PQ_RPTR_REPORT_ADDR_HI) << 32),
            )
        };

        self.hung.remove(&doorbell);
        self.queues.insert(doorbell, Queue { kind, base_mc: base, size_dw: size, rptr: 0, rptr_report_mc: report });
    }

    fn run_pm4(&mut self, mem: &mut PspModel, words: &[u32], place: (u32, u32, u32)) {
        let mut index = 0;

        while index < words.len() {
            let header = words[index];
            if header == pm4::RING_NOP {
                index += 1;
                continue;
            }

            let op = (header >> 8) & 0xff;
            let count = ((header >> 16) & 0x3fff) as usize + 1;
            let body = &words[(index + 1).min(words.len())..(index + 1 + count).min(words.len())];

            match op {
                pm4::SET_UCONFIG_REG if body.len() >= 2 => {
                    let reg = body[0] + pm4::SET_UCONFIG_REG_START;
                    self.regs.insert(reg, body[1]);
                }
                pm4::WRITE_DATA if body.len() >= 4 => {
                    let dst = (body[0] >> 8) & 0xf;
                    let address = body[1] as u64 | ((body[2] as u64) << 32);
                    if dst == 5 {
                        self.put(mem, address, body[3]);
                    } else {
                        self.regs.insert(body[1], body[3]);
                    }
                }
                // A failed memory equality wait blocks the following IB and fence.
                pm4::WAIT_REG_MEM
                    if body.len() >= 6
                        && body[0] & 0xff
                            == (pm4::wait_reg_mem_mem_space(1)
                                | pm4::wait_reg_mem_function(pm4::WAIT_FUNCTION_EQUAL)) =>
                {
                    let address = body[1] as u64 | ((body[2] as u64) << 32);
                    if self.word(mem, address) & body[4] != body[3] {
                        return;
                    }
                }
                pm4::RELEASE_MEM if body.len() >= 6 => {
                    let data_sel = body[1] >> 29;
                    let int_sel = (body[1] >> 24) & 0x7;
                    let address = body[2] as u64 | ((body[3] as u64) << 32);
                    let seq = body[4] as u64 | ((body[5] as u64) << 32);
                    if data_sel == 2 {
                        self.put64(mem, address, seq);
                    } else {
                        self.put(mem, address, seq as u32);
                    }
                    if int_sel != 0 {
                        let (me, pipe, queue) = place;
                        self.interrupt(mem, CLIENT_GRBM_CP, SRC_CP_EOP, (me << 2) | pipe | (queue << 4));
                    }
                }
                pm4::INDIRECT_BUFFER if body.len() >= 3 => {
                    let address = body[0] as u64 | ((body[1] as u64) << 32);
                    let length = (body[2] & 0xfffff) as u64;
                    let ib: Vec<u32> = (0..length).map(|i| self.word(mem, address + i * 4)).collect();
                    self.run_pm4(mem, &ib, place);
                }
                pm4::MAP_QUEUES if body.len() >= 6 => {
                    let me = (body[0] >> 18) & 0x3;
                    let doorbell = (body[1] >> 2) & 0x3ff_ffff;
                    let mqd = body[2] as u64 | ((body[3] as u64) << 32);
                    let kind = if me == 2 {
                        QueueKind::Mes
                    } else {
                        QueueKind::Cp { me, pipe: (body[0] >> 16) & 3, queue: (body[0] >> 13) & 7 }
                    };
                    self.map_from_mqd(mem, mqd, doorbell, kind, me == 0);
                }
                _ => {}
            }

            index += 1 + count;
        }
    }

    fn run_mes(&mut self, mem: &mut PspModel, words: &[u32]) {
        for frame in words.chunks(api::API_FRAME_SIZE_IN_DWORDS) {
            if frame.len() < api::API_FRAME_SIZE_IN_DWORDS {
                break;
            }

            if self.mes_frozen {
                return;
            }

            let opcode = (frame[0] >> 4) & 0xff;
            self.mes_frames.push(opcode);
            if self.drop_reset_ack && opcode == 8 {
                return;
            }
            if self.nack_gfx_reset && opcode == 8 {
                continue;
            }
            let field64 = |byte: usize| frame[byte / 4] as u64 | ((frame[byte / 4 + 1] as u64) << 32);
            let status = match opcode {
                0 => api::set_hw_resources::API_STATUS,
                19 => api::set_hw_resources_1::API_STATUS,
                2 => {
                    let (word, shift, _) = api::add_queue::MAP_LEGACY_KQ;
                    if (frame[word] >> shift) & 1 != 0 {
                        let doorbell = frame[api::add_queue::DOORBELL_OFFSET / 4];
                        let mqd = field64(api::add_queue::MQD_ADDR);
                        let queue_type = frame[api::add_queue::QUEUE_TYPE / 4];
                        let pipe = frame[api::add_queue::PIPE_ID / 4];
                        let queue = frame[api::add_queue::QUEUE_ID / 4];
                        let me = if queue_type == 0 { 0 } else { 1 };
                        self.map_from_mqd(mem, mqd, doorbell, QueueKind::Cp { me, pipe, queue }, queue_type == 0);
                    }
                    api::add_queue::API_STATUS
                }
                3 => api::remove_queue::API_STATUS,
                6 => {
                    // Suspend all gangs: a hung queue will not let go, so no status.
                    if !self.hung.is_empty() {
                        continue;
                    }
                    api::suspend::API_STATUS
                }
                7 => api::resume::API_STATUS,
                8 if (frame[api::reset::HANG_DETECT_ONLY.0] >> api::reset::HANG_DETECT_ONLY.1) & 1 != 0 => {
                    // Hang detection: the doorbells of hung queues go into the driver's array.
                    let array = field64(api::reset::DOORBELL_OFFSET_ADDR);
                    let mut hung: Vec<u32> = self.hung.iter().copied().collect();
                    hung.sort();
                    for (index, doorbell) in hung.iter().take(4).enumerate() {
                        self.put(mem, array + index as u64 * 4, *doorbell);
                    }
                    api::reset::API_STATUS
                }
                8 => {
                    // A queue reset drops the commands the hung queue never ran.
                    let (word, shift, _) = api::reset::RESET_LEGACY_GFX;
                    let doorbell = if (frame[word] >> shift) & 1 != 0 {
                        frame[api::reset::DOORBELL_OFFSET_LP / 4]
                    } else {
                        frame[api::reset::DOORBELL_OFFSET / 4]
                    };
                    self.hung.remove(&doorbell);
                    if let (Some(wptr), Some(queue)) = (self.pending.remove(&doorbell), self.queues.get_mut(&doorbell))
                    {
                        queue.rptr = wptr;
                    }
                    api::reset::API_STATUS
                }
                11 => api::query_mes_status::API_STATUS,
                _ => continue,
            };

            let address = field64(status);
            let value = field64(status + 8);
            if address != 0 {
                self.put64(mem, address, value);
            }
        }
    }

    fn run_sdma(&mut self, mem: &mut PspModel, words: &[u32], instance: u32) {
        let mut index = 0;

        while index < words.len() {
            let header = words[index];
            let op = header & 0xff;
            let length = match op {
                0 => 1 + ((header >> 16) & 0x3fff) as usize,
                1 => 7,
                2 => 4 + words.get(index + 3).map(|count| (count & 0xfffff) as usize + 1).unwrap_or(0),
                4 => 6,
                5 => 4,
                6 => 2,
                8 => 6,
                11 => 5,
                12 => 10,
                14 => 3,
                17 => 5,
                _ => 1,
            };
            let body = &words[index..(index + length).min(words.len())];

            match op {
                2 if body.len() >= 5 => {
                    let address = body[1] as u64 | ((body[2] as u64) << 32);
                    for (i, value) in body[4..].iter().enumerate() {
                        self.put(mem, address + i as u64 * 4, *value);
                    }
                }
                5 if body.len() >= 4 => {
                    let address = body[1] as u64 | ((body[2] as u64) << 32);
                    self.put(mem, address, body[3]);
                }
                6 => self.interrupt(mem, CLIENT_GFX, SRC_SDMA_TRAP, instance << 4),
                4 if body.len() >= 4 => {
                    let address = body[1] as u64 | ((body[2] as u64) << 32);
                    let ib: Vec<u32> = (0..body[3] as u64).map(|i| self.word(mem, address + i * 4)).collect();
                    self.run_sdma(mem, &ib, instance);
                }
                1 if body.len() >= 7 => {
                    let bytes = body[1] as u64 + 1;
                    let source = body[3] as u64 | ((body[4] as u64) << 32);
                    let destination = body[5] as u64 | ((body[6] as u64) << 32);
                    let data = mem.bytes(self.offset(source), bytes as usize);
                    mem.set(self.offset(destination), &data);
                }
                11 if body.len() >= 5 => {
                    let destination = body[1] as u64 | ((body[2] as u64) << 32);
                    for i in 0..(body[4] as u64 + 1) / 4 {
                        self.put(mem, destination + i * 4, body[3]);
                    }
                }
                _ => {}
            }

            index += length;
        }
    }
}
