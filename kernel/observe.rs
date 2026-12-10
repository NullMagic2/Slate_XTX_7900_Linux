//! Module: slate_xtx_kernel::observe
//! Purpose: kernel side of observability (M14): the upstream debugfs files in the DRM
//! minor's directory (ring, MQD and error files, the ras/ control files), the reset_mask
//! sysfs files and RAS with its per-device state, RAS TA and EEPROM bad-page table.
//! Created: 2026-12-09
//! Architecture: freestanding.rs attaches after probe and detaches first at remove;
//! observe_bridge.c creates the files and forwards reads here. Text is formatted under the
//! device lock into a kernel buffer the bridge copies out afterwards. RAS state lives in
//! a static per slot guarded by the device lock; page retirement takes the memory lock
//! first (memory, then device). The EEPROM goes over the SMU I2C bus with the power
//! manager lent under the device lock. A lost or reset device is reported from driver state.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

use slate_xtx::device::discovery::{IpVersion, DF_HWID, MP0_HWID, MP1_HWID, VCN_HWID};
use slate_xtx::device::info as device_info;
use slate_xtx::device::probe::{with_power, with_psp, with_submission, DeviceHardware, ProbeStage, ProbedDevice};
use slate_xtx::error::{Error, Result};
use slate_xtx::firmware::gates::GateInputs;
use slate_xtx::ip::psp13::{RasTaInit, RasTriggerError};
use slate_xtx::ip::smu13::TABLE_ECCINFO;
use slate_xtx::ip::umc810::{UmcConfig, ECC_INFO_TABLE_BYTES};
use slate_xtx::observe::reset_mask::{self, Engine, MaskInputs};
use slate_xtx::observe::{firmware_info, rings};
use slate_xtx::power::smu_i2c::{self, I2cMessage, RAS_EEPROM_PORT};
use slate_xtx::power::{tables, PowerManager};
use slate_xtx::ras::ctrl::{self, Command, ERROR_MULTI_UNCORRECTABLE};
use slate_xtx::ras::eeprom::{self, EepromTable, I2cBus, Record};
use slate_xtx::ras::{self, PageStatus, QueryOutcome, RasInputs, RasParams, RasState, BLOCK_GFX, BLOCK_UMC};
use slate_xtx::submit::irq::RasFault;
use slate_xtx::submit::state::{NUM_RINGS, RING_TABLE};
use slate_xtx::uapi::info::DeviceFacts;

use crate::memory::{with_memory, KernelSlice, MemoryState};
use crate::objects::format_report;
use crate::power::AwakeGuard;
use crate::recovery::is_device_lost;
use crate::{
    device_index, log, slate_xtx_bridge_observe_attach, slate_xtx_bridge_observe_detach,
    slate_xtx_bridge_observe_ring_file, slate_xtx_bridge_observe_work_cancel, slate_xtx_bridge_observe_work_queue,
    slate_xtx_bridge_param_bad_page_threshold, slate_xtx_bridge_param_ras_enable, slate_xtx_bridge_param_ras_mask,
    slate_xtx_bridge_real_seconds, slate_xtx_bridge_sleep_ms, with_device, KernelProbe, LOG_ERROR, LOG_INFO,
    LOG_WARNING, MAX_DEVICES,
};

/// The debugfs text files observe_bridge.c forwards (its SLATE_XTX_OBSERVE_* ids).
pub const TEXT_FIRMWARE_INFO: u32 = 0;
pub const TEXT_FENCE_INFO: u32 = 1;
pub const TEXT_RAS_REPORT: u32 = 2;
/// dri/N/ras/bad_page_cnt_threshold (u32), ras_hw_enabled and ras_enabled (x32).
pub const TEXT_BAD_PAGE_CNT_THRESHOLD: u32 = 3;
pub const TEXT_RAS_HW_ENABLED: u32 = 4;
pub const TEXT_RAS_ENABLED: u32 = 5;

/// The debugfs files that take writes: ras/ras_ctrl and ras/ras_eeprom_reset.
pub const WRITE_RAS_CTRL: u32 = 0;
pub const WRITE_RAS_EEPROM_RESET: u32 = 1;

/// The sysfs attributes: the five reset masks by Engine index, then the ras/ files.
pub const SHOW_RAS_FEATURES: u32 = 16;
pub const SHOW_RAS_UMC_ERR_COUNT: u32 = 17;
pub const SHOW_RAS_BAD_PAGES: u32 = 18;

/// A ring file's key: the cookie above the file kind and the ring id, so one pointer
/// names all three. Kinds: the ring dump, the MQD and the error file.
const RING_KEY_SHIFT: u32 = 8;
const RING_KIND_SHIFT: u32 = 6;
const RING_ID_MASK: u64 = (1 << RING_KIND_SHIFT) - 1;
const RING_KIND_MASK: u64 = 0x3;
const RING_FILE_DUMP: u32 = 0;
const RING_FILE_MQD: u32 = 1;
const RING_FILE_ERROR: u32 = 2;
/// AMDGPU_RAS_INST_SHIFT and AMDGPU_RAS_INST_MASK: the instance mask rides in sub_block.
const RAS_INST_SHIFT: u32 = 12;
const RAS_INST_MASK: u32 = 0xffff_f000;
/// Records appended to the EEPROM table per write.
const SAVE_BATCH: usize = 8;

fn ring_key(cookie: u64, kind: u32, ring: u32) -> u64 {
    cookie << RING_KEY_SHIFT | (kind as u64) << RING_KIND_SHIFT | ring as u64
}

/// RAS state per slot. The device lock guards the cell; attach and detach run while the
/// slot is owned by probe or remove, so they need no lock of their own.
struct RasSlot {
    attached: AtomicBool,
    /// UMC RAS is served: the ECC interrupt has a handler (adev->umc.ras_if is set).
    umc_ras: AtomicBool,
    /// An ECC interrupt waits for the RAS work; the work takes ecc_fault after clearing it.
    ecc_pending: AtomicBool,
    ecc_fault: UnsafeCell<Option<RasFault>>,
    state: UnsafeCell<RasState>,
}

// SAFETY: state is only touched under the device lock of its slot, or by probe and remove
// while they own the slot exclusively; ecc_fault is written only by the interrupt path
// that set ecc_pending and read by the work that cleared it; the rest is atomic.
unsafe impl Sync for RasSlot {}

static RAS_SLOTS: [RasSlot; MAX_DEVICES] = [const {
    RasSlot {
        attached: AtomicBool::new(false),
        umc_ras: AtomicBool::new(false),
        ecc_pending: AtomicBool::new(false),
        ecc_fault: UnsafeCell::new(None),
        state: UnsafeCell::new(RasState::OFF),
    }
}; MAX_DEVICES];

fn version(device: &ProbedDevice, hw_id: u16) -> Option<IpVersion> {
    device.ip_map.find(hw_id, 0).map(|entry| entry.version)
}

fn params() -> RasParams {
    // SAFETY: plain reads of module parameters.
    unsafe {
        RasParams {
            enable: slate_xtx_bridge_param_ras_enable(),
            mask: slate_xtx_bridge_param_ras_mask(),
            bad_page_threshold: slate_xtx_bridge_param_bad_page_threshold(),
        }
    }
}

/// The engines with a reset_mask file: GFX, compute and SDMA always, VCN and JPEG when
/// discovery found them (amdgpu_vcn and amdgpu_jpeg_sysfs_reset_mask_init).
fn mask_engines(device: &ProbedDevice) -> u32 {
    Engine::ALL
        .iter()
        .filter(|engine| match engine {
            Engine::Vcn => device.vcn.instances.iter().any(|instance| instance.present),
            Engine::Jpeg => device.jpeg.present,
            _ => true,
        })
        .fold(0, |mask, engine| mask | 1 << *engine as u32)
}

/// After probe, while the slot is still owned by it: decide RAS for the SKU, arm the UMC
/// counters when it is on, and create the files. Kept out of probe's own frame.
#[inline(never)]
pub(crate) fn attach(index: usize, cookie: u64, bridge: &mut KernelProbe, device: &mut ProbedDevice) {
    let Some(slot) = RAS_SLOTS.get(index) else {
        return;
    };
    let inputs = RasInputs {
        mp0: version(device, MP0_HWID),
        vcn: version(device, VCN_HWID),
        ecc: device.info.ecc,
        vram_bytes: device.vram_size,
        umc: UmcConfig::from_map(&device.ip_map),
        mp1: version(device, MP1_HWID),
        pmfw_version: device.smu.manager.mailbox.smu_version,
        df: version(device, DF_HWID),
        df_poison_mode: None,
    };
    // SAFETY: probe owns the slot, so nothing else reads the cell yet.
    let state = unsafe { &mut *slot.state.get() };
    state.configure(&params(), &inputs);

    if state.is_enabled() {
        log(LOG_INFO, format_args!("RAS enabled: {:#x}, features {:#x}", state.enabled, state.features));
        if let Err(error) = with_submission(bridge, device, |hw, _, _, _, _| state.init_hardware(hw)).and_then(|r| r) {
            log(LOG_WARNING, format_args!("UMC error counters not armed: {:?}", error));
        }
        attach_ras_ta(bridge, device, state);
        attach_eeprom(bridge, device, state);
    }
    slot.umc_ras.store(state.umc.is_some(), Ordering::Release);
    slot.attached.store(true, Ordering::Release);
    if state.has_pending() {
        // Pages from the EEPROM are reserved before any buffer can take them.
        let _ = with_memory(index, |memory| retire(memory, state));
    }

    let drm = device.objects.handle(ProbeStage::DrmRegistered).unwrap_or(0);
    if drm == 0 {
        return;
    }
    // SAFETY: drm is the device's registered DRM device; detach removes every file.
    let status = unsafe {
        slate_xtx_bridge_observe_attach(index as u32, drm, cookie, mask_engines(device), state.is_enabled() as u32)
    };
    if status < 0 {
        log(LOG_WARNING, format_args!("observability files incomplete ({})", status));
    }

    for entry in RING_TABLE.iter() {
        let files = [
            (RING_FILE_DUMP, rings::ring_file(&device.submit, entry.id)),
            (RING_FILE_MQD, rings::mqd_file(&device.submit, entry.id)),
            (RING_FILE_ERROR, rings::ring_file(&device.submit, entry.id)),
        ];
        for (kind, file) in files {
            let Some(file) = file else {
                continue;
            };
            let key = ring_key(cookie, kind, file.id);
            // SAFETY: the name is a static string; the bridge copies it into the dentry.
            unsafe {
                slate_xtx_bridge_observe_ring_file(
                    index as u32,
                    key,
                    kind,
                    file.name.as_ptr(),
                    file.name.len() as u64,
                    file.size,
                )
            };
        }
    }
}

/// psp_ras_initialize at attach: the init flags from the UMC layout, then the RAS TA and
/// the GECC boot setting. Resume and reset reload it from the same flags.
fn attach_ras_ta(bridge: &mut KernelProbe, device: &mut ProbedDevice, state: &mut RasState) {
    let init = RasTaInit {
        poison_mode: false,
        dgpu_mode: true,
        xcc_mask: 1,
        channel_dis_num: 0,
        nps_mode: 0,
        active_umc_mask: state.umc.map_or(0, |umc| umc.active_mask as u64),
        vram_type: device.info.vram_type as u8,
        dynamic_boot_config: device.info.dynamic_boot_config,
        default_ecc_enabled: device.info.ecc.default_ecc_enabled,
        ras_enable_param: params().enable,
        umc_supported: state.block_supported(BLOCK_UMC),
    };
    device.psp.ras = Some(init);
    match with_psp(bridge, device, |hw, psp| psp.ras_initialize(hw).map(|gecc| (gecc, psp.ras_ready()))) {
        Ok(Ok((gecc, ready))) => {
            state.ta_ready = ready;
            if let Some(gecc) = gecc {
                log(LOG_INFO, format_args!("RAS GECC: {:?}", gecc));
            }
        }
        Ok(Err(error)) | Err(error) => log(LOG_WARNING, format_args!("RAS TA not loaded: {:?}", error)),
    }
}

/// The RAS EEPROM on the SMU I2C bus (port 1), lent with the power manager.
struct SmuEeprom<'h, 'd> {
    hw: &'h mut DeviceHardware<'d, KernelProbe>,
    power: &'h mut PowerManager,
}

impl I2cBus for SmuEeprom<'_, '_> {
    fn transfer(&mut self, messages: &mut [I2cMessage<'_>]) -> Result<()> {
        let table = self.power.driver_table.ok_or(Error::NoDevice)?;
        let dpm = self.power.dpm_enabled;
        smu_i2c::transfer(self.hw, &mut self.power.mailbox, table, dpm, RAS_EEPROM_PORT, messages)
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        // SAFETY: process context; the device lock may be held, which the sleep allows.
        unsafe { slate_xtx_bridge_sleep_ms(milliseconds) };
    }
}

/// amdgpu_ras_recovery_init's EEPROM part: init and check the table, then load its pages.
#[inline(never)]
fn attach_eeprom(bridge: &mut KernelProbe, device: &mut ProbedDevice, state: &mut RasState) {
    if state.umc.is_none() {
        return;
    }
    let address = eeprom::table_address(device.info.ras_rom_i2c, &device.info.vbios.part_number);
    let threshold = state.eeprom_threshold();
    let mut table = EepromTable::default();

    let result = with_power(bridge, device, |hw, power, _| {
        let mut bus = SmuEeprom { hw, power };
        let created = table.init(&mut bus, address, &threshold)?;
        let check = table.check(&mut bus, &threshold)?;
        for position in 0..table.num_recs {
            let record = table.read_record(&mut bus, position)?;
            state.add_saved(&record);
        }
        Ok((created, check))
    });

    match result {
        Ok(Ok((created, check))) => {
            log(
                LOG_INFO,
                format_args!(
                    "RAS EEPROM at {:#x}: {} records{}",
                    address,
                    table.num_recs,
                    if created { ", new table" } else { "" }
                ),
            );
            if check.near_threshold {
                log(LOG_WARNING, format_args!("RAS records exceed 90% of the threshold {}", threshold.count));
            }
            if check.rma {
                state.rma = true;
                log(LOG_ERROR, format_args!("RAS bad pages exceed the user threshold: the GPU needs RMA"));
            }
            state.eeprom = Some(table);
        }
        Ok(Err(error)) | Err(error) => log(LOG_WARNING, format_args!("RAS EEPROM not usable: {:?}", error)),
    }
}

/// amdgpu_ras_save_bad_pages: unsaved pages go to the EEPROM in batches.
fn save_pages(bridge: &mut KernelProbe, device: &mut ProbedDevice, state: &mut RasState) {
    let Some(mut table) = state.eeprom else {
        return;
    };
    let threshold = state.eeprom_threshold();
    // SAFETY: a plain clock read.
    let now = unsafe { slate_xtx_bridge_real_seconds() };
    let mut records = [Record::default(); SAVE_BATCH];

    loop {
        let count = state.unsaved_records(&mut records, now);
        if count == 0 {
            break;
        }
        let saved = with_power(bridge, device, |hw, power, _| {
            let mut bus = SmuEeprom { hw, power };
            table.append(&mut bus, &records[..count], &threshold)
        });
        match saved {
            Ok(Ok(rma)) => {
                state.mark_saved(count);
                if rma && !state.rma {
                    state.rma = true;
                    log(LOG_ERROR, format_args!("saved bad pages reach the user threshold: the GPU needs RMA"));
                }
            }
            Ok(Err(error)) | Err(error) => {
                log(LOG_WARNING, format_args!("RAS EEPROM write failed: {:?}", error));
                break;
            }
        }
    }
    state.eeprom = Some(table);
}

/// Reserves pending bad pages in VRAM, with the memory lock held by the caller.
fn retire(memory: &mut MemoryState, state: &mut RasState) {
    state.retire_pending(|page| match memory.manager.retire_vram_page(page) {
        Ok(true) => PageStatus::Reserved,
        Ok(false) => PageStatus::Pending,
        Err(_) => PageStatus::Fault,
    });
}

/// First at remove: the files go before anything they read, and RAS reads stop.
pub(crate) fn detach(index: usize) {
    if let Some(slot) = RAS_SLOTS.get(index) {
        slot.umc_ras.store(false, Ordering::Release);
        slot.attached.store(false, Ordering::Release);
        // SAFETY: removes only this slot's files and cancels its RAS work; debugfs and
        // sysfs wait for open readers, cancel_work_sync for a running work.
        unsafe {
            slate_xtx_bridge_observe_detach(index as u32);
            slate_xtx_bridge_observe_work_cancel(index as u32);
        }
        slot.ecc_pending.store(false, Ordering::Release);
    }
}

/// The RAS state of a slot, with the device lock held by the caller.
fn ras_locked(index: usize) -> Option<&'static mut RasState> {
    let slot = RAS_SLOTS.get(index).filter(|slot| slot.attached.load(Ordering::Acquire))?;
    // SAFETY: every caller holds the slot's device lock (with_device), which serialises
    // all access to the cell after attach.
    Some(unsafe { &mut *slot.state.get() })
}

/// AMDGPU_INFO_RAS_ENABLED_FEATURES for kernel/info.rs, inside its with_device call.
pub(crate) fn ras_features_locked(index: usize) -> Option<u64> {
    ras_locked(index).and_then(|state| state.info_features())
}

/// Recovery's RAS path, under the device lock: read the UMC error addresses before Mode1.
pub(crate) fn before_ras_reset(index: usize, bridge: &mut KernelProbe, device: &mut ProbedDevice) {
    let Some(state) = ras_locked(index).filter(|state| state.is_enabled()) else {
        return;
    };
    match query_umc(bridge, device, state) {
        Ok(outcome) => report_threshold(state, outcome.threshold_exceeded),
        Err(error) => log(LOG_WARNING, format_args!("UMC error query failed: {:?}", error)),
    }
}

/// amdgpu_umc_handle_bad_pages: the PMFW ECC info table when this PMFW exports one
/// (amdgpu_dpm_get_ecc_info), else the UMC MCA banks directly.
fn query_umc(bridge: &mut KernelProbe, device: &mut ProbedDevice, state: &mut RasState) -> Result<QueryOutcome> {
    if state.ecc_table {
        let mut table = [0u8; ECC_INFO_TABLE_BYTES];
        with_power(bridge, device, |hw, power, _| {
            let offset = power.driver_table.ok_or(Error::NoDevice)?;
            tables::read_table(hw, &mut power.mailbox, offset, TABLE_ECCINFO, 0, &mut table)
        })??;
        return state.query_ecc_info(&table);
    }
    with_submission(bridge, device, |hw, _, _, _, _| state.query(hw))?
}

fn report_threshold(state: &RasState, exceeded: bool) {
    if !exceeded {
        return;
    }
    let level = if state.rma { LOG_ERROR } else { LOG_WARNING };
    log(level, format_args!("{} bad VRAM pages exceed the threshold {}", state.bad_page_total(), state.threshold));
}

/// One RAS pass under the memory lock, then the device lock: query UMC (when asked),
/// save new pages to the EEPROM (when the query found some, or save is forced), retire
/// pending pages. Without a memory manager the pages wait.
fn ras_update(index: usize, query: bool, save: bool) -> Result<u64> {
    let _awake = AwakeGuard::take(index)?;
    let lost = is_device_lost(index);
    let pass = |memory: Option<&mut MemoryState>| {
        with_device(index, |bridge, device| {
            let Some(state) = ras_locked(index).filter(|state| state.is_enabled()) else {
                return 0;
            };
            let mut new_pages = 0;
            let mut uncorrectable = 0;
            if query && !lost {
                match query_umc(bridge, device, state) {
                    Ok(outcome) => {
                        report_threshold(state, outcome.threshold_exceeded);
                        new_pages = outcome.new_pages;
                        uncorrectable = outcome.uncorrectable;
                    }
                    Err(error) => {
                        log(LOG_WARNING, format_args!("UMC error query failed: {:?}", error));
                    }
                }
            }
            if !lost && (new_pages != 0 || save) && state.has_unsaved() {
                save_pages(bridge, device, state);
            }
            if let Some(memory) = memory {
                retire(memory, state);
            }
            uncorrectable
        })
    };

    let done = match with_memory(index, |memory| pass(Some(memory))) {
        Some(done) => done,
        None => pass(None),
    };
    done.ok_or(Error::NoDevice)
}

/// After a recovery the work ran (recovery::work_run, no lock held): pages a RAS reset
/// found are saved and retired outside the recovery deadline.
pub(crate) fn after_recovery(index: usize) {
    let pending = with_device(index, |_, _| {
        ras_locked(index).is_some_and(|state| state.is_enabled() && (state.has_unsaved() || state.has_pending()))
    });
    if pending == Some(true) {
        let _ = ras_update(index, false, true);
    }
}

/// The UMC ECC interrupt (client DF, source 0: gmc_v11_0 ecc_irq). Without UMC RAS there
/// is no handler and upstream drops it; otherwise the RAS work queries and retires, as
/// amdgpu_ras_interrupt_dispatch hands it to the RAS IH work. Never touches hardware here.
pub(crate) fn ecc_interrupt(index: usize, fault: RasFault) {
    let Some(slot) = RAS_SLOTS.get(index) else {
        return;
    };
    if !slot.attached.load(Ordering::Acquire) || !slot.umc_ras.load(Ordering::Acquire) {
        log(LOG_WARNING, format_args!("UMC ECC interrupt without UMC RAS ignored (node {})", fault.node_id));
        return;
    }
    if slot.ecc_pending.swap(true, Ordering::AcqRel) {
        return;
    }
    // SAFETY: setting ecc_pending gave this path the cell until the work clears it.
    unsafe { *slot.ecc_fault.get() = Some(fault) };
    // SAFETY: the slot's own work item; detach cancels it.
    unsafe { slate_xtx_bridge_observe_work_queue(index as u32) };
}

/// The RAS work: amdgpu_umc_do_page_retirement. Errors are counted, UE pages retired and
/// saved; only uncorrectable errors (or an RMA state) send the GPU to a RAS reset.
pub(crate) fn work(index: usize) {
    let Some(slot) = RAS_SLOTS.get(index).filter(|slot| slot.attached.load(Ordering::Acquire)) else {
        return;
    };
    // SAFETY: the interrupt path wrote the cell before setting ecc_pending.
    let fault = unsafe { (*slot.ecc_fault.get()).take() };
    slot.ecc_pending.store(false, Ordering::Release);
    let Some(fault) = fault else {
        return;
    };

    let uncorrectable = match ras_update(index, true, true) {
        Ok(count) => count,
        Err(error) => {
            log(LOG_WARNING, format_args!("RAS work failed: {:?}", error));
            return;
        }
    };
    let rma = with_device(index, |_, _| ras_locked(index).is_some_and(|state| state.rma)) == Some(true);
    if uncorrectable != 0 || rma {
        log(LOG_ERROR, format_args!("{} uncorrectable VRAM errors; scheduling a RAS reset", uncorrectable));
        crate::recovery::schedule_ras_reset(index, fault);
    }
}

/// The text of one debugfs file into bytes; the length or a negative errno.
#[inline(never)]
pub(crate) fn text(cookie: u64, file: u32, bytes: &mut [u8]) -> i64 {
    let Some(index) = device_index(cookie) else {
        return Error::NoDevice.to_errno() as i64;
    };
    match file {
        TEXT_FIRMWARE_INFO => firmware_text(index, bytes),
        TEXT_FENCE_INFO => fence_text(index, bytes),
        TEXT_RAS_REPORT => with_device(index, |_, _| {
            let state = ras_locked(index).map(|state| &*state);
            format_report(bytes, |out| match state {
                Some(state) => ras::write_report(out, state),
                None => writeln!(out, "no RAS state"),
            }) as i64
        })
        .unwrap_or(Error::NoDevice.to_errno() as i64),
        TEXT_BAD_PAGE_CNT_THRESHOLD | TEXT_RAS_HW_ENABLED | TEXT_RAS_ENABLED => with_device(index, |_, _| {
            let Some(state) = ras_locked(index).map(|state| &*state) else {
                return Error::NoDevice.to_errno() as i64;
            };
            format_report(bytes, |out| match file {
                TEXT_BAD_PAGE_CNT_THRESHOLD => writeln!(out, "{}", state.threshold),
                TEXT_RAS_HW_ENABLED => writeln!(out, "0x{:08x}", state.hw_enabled),
                _ => writeln!(out, "0x{:08x}", state.enabled),
            }) as i64
        })
        .unwrap_or(Error::NoDevice.to_errno() as i64),
        _ => Error::InvalidArgument.to_errno() as i64,
    }
}

#[inline(never)]
fn firmware_text(index: usize, bytes: &mut [u8]) -> i64 {
    let Ok(mut facts) = KernelSlice::<DeviceFacts>::new(1) else {
        return Error::OutOfMemory.to_errno() as i64;
    };
    with_device(index, |bridge, device| {
        device_info::snapshot(bridge, device, &mut facts[0]);
        format_report(bytes, |out| firmware_info::write(out, &facts[0])) as i64
    })
    .unwrap_or(Error::NoDevice.to_errno() as i64)
}

#[inline(never)]
fn fence_text(index: usize, bytes: &mut [u8]) -> i64 {
    let awake = match AwakeGuard::take(index) {
        Ok(guard) => guard,
        Err(error) => return error.to_errno() as i64,
    };
    let lost = is_device_lost(index);
    let length = with_device(index, |bridge, device| {
        with_submission(bridge, device, |hw, s, _, _, _| {
            format_report(bytes, |out| rings::write_fence_info(out, s, hw, lost))
        })
        .map_or_else(|error| error.to_errno() as i64, |length| length as i64)
    })
    .unwrap_or(Error::NoDevice.to_errno() as i64);
    drop(awake);
    length
}

/// One chunk of an amdgpu_ring_NAME file: bytes written to out, or a negative errno.
#[inline(never)]
pub(crate) fn ring_read(key: u64, position: u64, out: &mut [u8]) -> i64 {
    let ring = (key & RING_ID_MASK) as u32;
    let kind = ((key >> RING_KIND_SHIFT) & RING_KIND_MASK) as u32;
    let Some(index) = device_index(key >> RING_KEY_SHIFT).filter(|_| ring < NUM_RINGS) else {
        return Error::NoDevice.to_errno() as i64;
    };
    let awake = match AwakeGuard::take(index) {
        Ok(guard) => guard,
        Err(error) => return error.to_errno() as i64,
    };
    let lost = is_device_lost(index);
    let result = with_device(index, |bridge, device| {
        with_submission(bridge, device, |hw, s, _, _, _| {
            if kind == RING_FILE_MQD {
                return rings::read_mqd(hw, s, ring, position, out);
            }
            let live = rings::ring_is_live(s, ring, lost);
            rings::read_ring(hw, s, ring, live, position, out)
        })
    });
    drop(awake);

    match result {
        Some(Ok(Ok(length))) => length as i64,
        Some(Ok(Err(error))) | Some(Err(error)) => error.to_errno() as i64,
        None => Error::NoDevice.to_errno() as i64,
    }
}

/// debugfs amdgpu_gpu_recover: the device stays awake while the reset runs; the reset's
/// result goes to value, and the return is 0 or a negative errno.
#[inline(never)]
pub(crate) fn gpu_recover(cookie: u64, value: Option<&mut i64>) -> i32 {
    let (Some(index), Some(value)) = (device_index(cookie), value) else {
        return Error::NoDevice.to_errno();
    };
    let awake = match AwakeGuard::take(index) {
        Ok(guard) => guard,
        Err(error) => return error.to_errno(),
    };
    let result = crate::recovery::gpu_recover(index);
    drop(awake);

    match result {
        Ok(reset_result) => {
            *value = reset_result;
            0
        }
        Err(error) => error.to_errno(),
    }
}

fn gate_inputs(device: &ProbedDevice) -> GateInputs {
    let sched = device.submit.mes.sched_version;
    GateInputs { files: device.psp.firmware.versions, mes_sched_version: (sched != 0).then_some(sched) }
}

/// One sysfs file: a reset mask or a ras/ file. The length or a negative errno.
#[inline(never)]
pub(crate) fn show(cookie: u64, attribute: u32, bytes: &mut [u8]) -> i64 {
    let Some(index) = device_index(cookie) else {
        return Error::NoDevice.to_errno() as i64;
    };

    if let Some(engine) = Engine::from_index(attribute) {
        return with_device(index, |_, device| {
            let inputs = MaskInputs { gates: gate_inputs(device), recovery_enabled: true };
            let mask = reset_mask::supported_reset(engine, &inputs);
            format_report(bytes, |out| reset_mask::write_mask(out, mask)) as i64
        })
        .unwrap_or(Error::NoDevice.to_errno() as i64);
    }

    if attribute != SHOW_RAS_FEATURES {
        if let Err(error) = ras_update(index, true, false) {
            return error.to_errno() as i64;
        }
    }
    with_device(index, |_, _| {
        let Some(state) = ras_locked(index).map(|state| &*state).filter(|state| state.is_enabled()) else {
            return Error::NoDevice.to_errno() as i64;
        };
        format_report(bytes, |out| match attribute {
            SHOW_RAS_FEATURES => ras::write_features(out, state),
            SHOW_RAS_UMC_ERR_COUNT => ras::write_umc_err_count(out, state),
            SHOW_RAS_BAD_PAGES => ras::write_bad_pages(out, state),
            _ => Ok(()),
        }) as i64
    })
    .unwrap_or(Error::NoDevice.to_errno() as i64)
}

/// A write to amdgpu_error_NAME (amdgpu_debugfs_ring_error): 0 or a negative errno.
#[inline(never)]
pub(crate) fn ring_error(key: u64, value: i64) -> i32 {
    let ring = (key & RING_ID_MASK) as u32;
    let Some(index) = device_index(key >> RING_KEY_SHIFT).filter(|_| ring < NUM_RINGS) else {
        return Error::NoDevice.to_errno();
    };
    let result = with_device(index, |bridge, device| {
        let mut objects = slate_xtx::device::probe::ProbeBridge::objects(bridge);
        rings::set_ring_error(&device.submit, ring, value, &mut objects)
    });
    match result {
        Some(Ok(())) => 0,
        Some(Err(error)) => error.to_errno(),
        None => Error::NoDevice.to_errno(),
    }
}

/// A write to ras/ras_ctrl or ras/ras_eeprom_reset: 0 for the whole write, a positive
/// byte count the write should report instead, or a negative errno.
#[inline(never)]
pub(crate) fn write(cookie: u64, file: u32, text: &[u8]) -> i64 {
    let Some(index) = device_index(cookie) else {
        return Error::NoDevice.to_errno() as i64;
    };
    let result = match file {
        WRITE_RAS_CTRL => ras_ctrl(index, text),
        WRITE_RAS_EEPROM_RESET => eeprom_reset(index).map(|()| None),
        _ => Err(Error::InvalidArgument),
    };
    match result {
        Ok(None) => 0,
        Ok(Some(count)) => count as i64,
        Err(error) => error.to_errno() as i64,
    }
}

/// amdgpu_ras_debugfs_ctrl_write returns 1 (one byte taken) when an injection names a
/// page already marked bad.
const ALREADY_BAD_RETURN: u64 = 1;

/// amdgpu_ras_debugfs_ctrl_write: one parsed command. Only UMC has a RAS block object
/// here, so injection into other blocks is refused, as upstream refuses a block without one.
fn ras_ctrl(index: usize, text: &[u8]) -> Result<Option<u64>> {
    let command = ctrl::parse(text)?;
    let _awake = AwakeGuard::take(index)?;
    if is_device_lost(index) {
        return Err(Error::NoDevice);
    }

    if let Command::RetirePage { address } = command {
        with_device(index, |_, device| {
            let state = ras_locked(index).filter(|state| state.is_enabled()).ok_or(Error::InvalidArgument)?;
            state.add_direct(address, device.vram_size).map(|_| ())
        })
        .ok_or(Error::NoDevice)??;
        return ras_update(index, false, true).map(|_| None);
    }

    with_device(index, |bridge, device| {
        let state = ras_locked(index).filter(|state| state.is_enabled()).ok_or(Error::InvalidArgument)?;
        match command {
            Command::CheckAddress { address, .. } => {
                if address < device.vram_size {
                    Ok(None)
                } else {
                    Err(Error::InvalidArgument)
                }
            }
            Command::Disable { block } => {
                set_feature(bridge, device, state, block, ERROR_MULTI_UNCORRECTABLE, false).map(|()| None)
            }
            Command::Enable { block, error } => set_feature(bridge, device, state, block, error, true).map(|()| None),
            Command::Inject { block, error, sub_block, address, value, instance_mask } => {
                if !state.block_supported(block) || block != BLOCK_UMC {
                    return Err(Error::InvalidArgument);
                }
                if state.is_bad_address(address, device.vram_size)? {
                    log(LOG_WARNING, format_args!("RAS inject: {:#x} has already been marked as bad", address));
                    return Ok(Some(ALREADY_BAD_RETURN));
                }
                let input = RasTriggerError {
                    block_id: block,
                    error_type: error,
                    sub_block_index: sub_block | ((instance_mask << RAS_INST_SHIFT) & RAS_INST_MASK),
                    address,
                    value,
                };
                with_psp(bridge, device, |hw, psp| psp.ras_trigger_error(hw, &input))?.map(|()| None)
            }
            Command::RetirePage { .. } => Ok(None),
        }
    })
    .ok_or(Error::NoDevice)?
}

/// amdgpu_ras_feature_enable: only GFX goes to the RAS TA; every block keeps its bit.
fn set_feature(
    bridge: &mut KernelProbe,
    device: &mut ProbedDevice,
    state: &mut RasState,
    block: u32,
    error: u32,
    enable: bool,
) -> Result<()> {
    if !state.block_supported(block) {
        return Err(Error::InvalidArgument);
    }
    if block == BLOCK_GFX {
        with_psp(bridge, device, |hw, psp| psp.ras_enable_features(hw, block, error, enable))??;
    }
    state.set_feature(block, enable);
    Ok(())
}

/// amdgpu_ras_debugfs_eeprom_write: an empty table; pages are saved again with the next error.
fn eeprom_reset(index: usize) -> Result<()> {
    let _awake = AwakeGuard::take(index)?;
    with_device(index, |bridge, device| {
        let state = ras_locked(index).filter(|state| state.is_enabled()).ok_or(Error::InvalidArgument)?;
        let mut table = state.eeprom.ok_or(Error::NoDevice)?;
        let threshold = state.eeprom_threshold();
        with_power(bridge, device, |hw, power, _| {
            let mut bus = SmuEeprom { hw, power };
            table.reset(&mut bus, &threshold)
        })??;
        table.valid = true;
        state.eeprom = Some(table);
        state.forget_saved();
        Ok(())
    })
    .ok_or(Error::NoDevice)?
}
