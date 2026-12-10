//! Module: slate_xtx::ip::smu13
//! Purpose: SMU 13.0.0 message channel, message and table identifiers, Mode1 reset and
//! the thermal and SMU interrupts.
//! Created: 2026-12-09
//! Ported from: smu_cmn.c (smu_msg_v1_send_msg, decode_response), smu_v13_0.c,
//! smu_v13_0_0_ppt.c, smu_v13_0_0_ppsmc.h and smu13_driver_if_v13_0_0.h, Linux 7.4-rc6.
//! Architecture: recovery::mode1 calls mode1_reset; submit::irq routes thermal, GPIO19
//! and MP1 vectors into handle_irq; power drives everything else through SmuMailbox.
//! The mailbox is serialised by the device lock, as smu_msg_ctl's mutex is upstream.

use super::ih6::IvEntry;
use super::thermal13::{self, ThermalRange};
use super::Hardware;
use crate::error::{Error, Result};
use crate::regs::mp1_13_0_0::{
    MP1_SMN_C2PMSG_53, MP1_SMN_C2PMSG_54, MP1_SMN_C2PMSG_66, MP1_SMN_C2PMSG_75, MP1_SMN_C2PMSG_82, MP1_SMN_C2PMSG_90,
};
use crate::regs::nbio_4_3_0::{BIF_BX_PF0_RSMU_DATA, BIF_BX_PF0_RSMU_INDEX};

/// Mailbox reply codes (SMU_RESP_* in smu_cmn.c, PPSMC_Result_* in smu_v13_0_0_ppsmc.h).
pub const SMU_RESULT_NONE: u32 = 0x00;
pub const SMU_RESULT_OK: u32 = 0x01;
pub const SMU_RESULT_FAILED: u32 = 0xFF;
pub const SMU_RESULT_UNKNOWN_CMD: u32 = 0xFE;
pub const SMU_RESULT_CMD_REJECTED_PREREQ: u32 = 0xFD;
pub const SMU_RESULT_CMD_REJECTED_BUSY: u32 = 0xFC;

/// Every PPSMC message of smu_v13_0_0_ppsmc.h, by its upstream value.
pub const PPSMC_MSG_TEST_MESSAGE: u32 = 0x01;
pub const PPSMC_MSG_GET_SMU_VERSION: u32 = 0x02;
pub const PPSMC_MSG_GET_DRIVER_IF_VERSION: u32 = 0x03;
pub const PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_LOW: u32 = 0x04;
pub const PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_HIGH: u32 = 0x05;
pub const PPSMC_MSG_ENABLE_ALL_SMU_FEATURES: u32 = 0x06;
pub const PPSMC_MSG_DISABLE_ALL_SMU_FEATURES: u32 = 0x07;
pub const PPSMC_MSG_ENABLE_SMU_FEATURES_LOW: u32 = 0x08;
pub const PPSMC_MSG_ENABLE_SMU_FEATURES_HIGH: u32 = 0x09;
pub const PPSMC_MSG_DISABLE_SMU_FEATURES_LOW: u32 = 0x0A;
pub const PPSMC_MSG_DISABLE_SMU_FEATURES_HIGH: u32 = 0x0B;
pub const PPSMC_MSG_GET_RUNNING_SMU_FEATURES_LOW: u32 = 0x0C;
pub const PPSMC_MSG_GET_RUNNING_SMU_FEATURES_HIGH: u32 = 0x0D;
pub const PPSMC_MSG_SET_DRIVER_DRAM_ADDR_HIGH: u32 = 0x0E;
pub const PPSMC_MSG_SET_DRIVER_DRAM_ADDR_LOW: u32 = 0x0F;
pub const PPSMC_MSG_SET_TOOLS_DRAM_ADDR_HIGH: u32 = 0x10;
pub const PPSMC_MSG_SET_TOOLS_DRAM_ADDR_LOW: u32 = 0x11;
pub const PPSMC_MSG_TRANSFER_TABLE_SMU2DRAM: u32 = 0x12;
pub const PPSMC_MSG_TRANSFER_TABLE_DRAM2SMU: u32 = 0x13;
pub const PPSMC_MSG_USE_DEFAULT_PPTABLE: u32 = 0x14;
pub const PPSMC_MSG_ENTER_BACO: u32 = 0x15;
pub const PPSMC_MSG_EXIT_BACO: u32 = 0x16;
pub const PPSMC_MSG_ARM_D3: u32 = 0x17;
pub const PPSMC_MSG_BACO_AUDIO_D3PME: u32 = 0x18;
pub const PPSMC_MSG_SET_SOFT_MIN_BY_FREQ: u32 = 0x19;
pub const PPSMC_MSG_SET_SOFT_MAX_BY_FREQ: u32 = 0x1A;
pub const PPSMC_MSG_SET_HARD_MIN_BY_FREQ: u32 = 0x1B;
pub const PPSMC_MSG_SET_HARD_MAX_BY_FREQ: u32 = 0x1C;
pub const PPSMC_MSG_GET_MIN_DPM_FREQ: u32 = 0x1D;
pub const PPSMC_MSG_GET_MAX_DPM_FREQ: u32 = 0x1E;
pub const PPSMC_MSG_GET_DPM_FREQ_BY_INDEX: u32 = 0x1F;
pub const PPSMC_MSG_OVERRIDE_PCIE_PARAMETERS: u32 = 0x20;
pub const PPSMC_MSG_DRAM_LOG_SET_DRAM_ADDR_HIGH: u32 = 0x21;
pub const PPSMC_MSG_DRAM_LOG_SET_DRAM_ADDR_LOW: u32 = 0x22;
pub const PPSMC_MSG_DRAM_LOG_SET_DRAM_SIZE: u32 = 0x23;
pub const PPSMC_MSG_SET_WORKLOAD_MASK: u32 = 0x24;
pub const PPSMC_MSG_GET_VOLTAGE_BY_DPM: u32 = 0x25;
pub const PPSMC_MSG_SET_VIDEO_FPS: u32 = 0x26;
pub const PPSMC_MSG_GET_DC_MODE_MAX_DPM_FREQ: u32 = 0x27;
pub const PPSMC_MSG_ALLOW_GFX_OFF: u32 = 0x28;
pub const PPSMC_MSG_DISALLOW_GFX_OFF: u32 = 0x29;
pub const PPSMC_MSG_POWER_UP_VCN: u32 = 0x2A;
pub const PPSMC_MSG_POWER_DOWN_VCN: u32 = 0x2B;
pub const PPSMC_MSG_POWER_UP_JPEG: u32 = 0x2C;
pub const PPSMC_MSG_POWER_DOWN_JPEG: u32 = 0x2D;
pub const PPSMC_MSG_PREPARE_MP1_FOR_UNLOAD: u32 = 0x2E;
pub const PPSMC_MSG_MODE1_RESET: u32 = 0x2F;
pub const PPSMC_MSG_SET_SYSTEM_VIRTUAL_DRAM_ADDR_HIGH: u32 = 0x30;
pub const PPSMC_MSG_SET_SYSTEM_VIRTUAL_DRAM_ADDR_LOW: u32 = 0x31;
pub const PPSMC_MSG_SET_PPT_LIMIT: u32 = 0x32;
pub const PPSMC_MSG_GET_PPT_LIMIT: u32 = 0x33;
pub const PPSMC_MSG_REENABLE_AC_DC_INTERRUPT: u32 = 0x34;
pub const PPSMC_MSG_NOTIFY_POWER_SOURCE: u32 = 0x35;
pub const PPSMC_MSG_RUN_DC_BTC: u32 = 0x36;
pub const PPSMC_MSG_GET_DEBUG_DATA: u32 = 0x37;
pub const PPSMC_MSG_SET_TEMPERATURE_INPUT_SELECT: u32 = 0x38;
pub const PPSMC_MSG_SET_FW_DSTATES_MASK: u32 = 0x39;
pub const PPSMC_MSG_SET_THROTTLER_MASK: u32 = 0x3A;
pub const PPSMC_MSG_SET_EXTERNAL_CLIENT_DF_CSTATE_ALLOW: u32 = 0x3B;
pub const PPSMC_MSG_SET_MGPU_FAN_BOOST_LIMIT_RPM: u32 = 0x3C;
pub const PPSMC_MSG_DUMP_STB_TO_DRAM: u32 = 0x3D;
pub const PPSMC_MSG_STB_TO_DRAM_LOG_SET_DRAM_ADDR_HIGH: u32 = 0x3E;
pub const PPSMC_MSG_STB_TO_DRAM_LOG_SET_DRAM_ADDR_LOW: u32 = 0x3F;
pub const PPSMC_MSG_STB_TO_DRAM_LOG_SET_DRAM_SIZE: u32 = 0x40;
pub const PPSMC_MSG_SET_GPO_ALLOW: u32 = 0x41;
pub const PPSMC_MSG_ALLOW_GFX_DCS: u32 = 0x42;
pub const PPSMC_MSG_DISALLOW_GFX_DCS: u32 = 0x43;
pub const PPSMC_MSG_ENABLE_AUDIO_STUTTER_WA: u32 = 0x44;
pub const PPSMC_MSG_POWER_UP_UMSCH: u32 = 0x45;
pub const PPSMC_MSG_POWER_DOWN_UMSCH: u32 = 0x46;
pub const PPSMC_MSG_SET_DCS_ARCH: u32 = 0x47;
pub const PPSMC_MSG_TRIGGER_VF_FLR: u32 = 0x48;
pub const PPSMC_MSG_SET_NUM_BAD_MEMORY_PAGES_RETIRED: u32 = 0x49;
pub const PPSMC_MSG_SET_BAD_MEMORY_PAGES_RETIRED_FLAGS_PER_CHANNEL: u32 = 0x4A;
pub const PPSMC_MSG_SET_PRIORITY_DELTA_GAIN: u32 = 0x4B;
pub const PPSMC_MSG_ALLOW_IH_HOST_INTERRUPT: u32 = 0x4C;
pub const PPSMC_MSG_DAL_NOT_PRESENT: u32 = 0x4E;
pub const PPSMC_MSG_MODE2_RESET: u32 = 0x4F;
pub const PPSMC_MSG_ENABLE_UCLK_SHADOW: u32 = 0x51;

/// Table identifiers for TransferTable (TABLE_* in smu13_driver_if_v13_0_0.h).
pub const TABLE_PPTABLE: u32 = 0;
pub const TABLE_COMBO_PPTABLE: u32 = 1;
pub const TABLE_WATERMARKS: u32 = 2;
pub const TABLE_AVFS_PSM_DEBUG: u32 = 3;
pub const TABLE_PMSTATUSLOG: u32 = 4;
pub const TABLE_SMU_METRICS: u32 = 5;
pub const TABLE_DRIVER_SMU_CONFIG: u32 = 6;
pub const TABLE_ACTIVITY_MONITOR_COEFF: u32 = 7;
pub const TABLE_OVERDRIVE: u32 = 8;
pub const TABLE_I2C_COMMANDS: u32 = 9;
pub const TABLE_DRIVER_INFO: u32 = 10;
pub const TABLE_ECCINFO: u32 = 11;
pub const TABLE_WIFIBAND: u32 = 12;

/// Clock identifiers (PPCLK_e in smu13_driver_if_v13_0_0.h).
pub const PPCLK_GFXCLK: u32 = 0;
pub const PPCLK_SOCCLK: u32 = 1;
pub const PPCLK_UCLK: u32 = 2;
pub const PPCLK_FCLK: u32 = 3;
pub const PPCLK_DCLK_0: u32 = 4;
pub const PPCLK_VCLK_0: u32 = 5;
pub const PPCLK_DCLK_1: u32 = 6;
pub const PPCLK_VCLK_1: u32 = 7;
pub const PPCLK_DISPCLK: u32 = 8;
pub const PPCLK_DPPCLK: u32 = 9;
pub const PPCLK_DPREFCLK: u32 = 10;
pub const PPCLK_DCFCLK: u32 = 11;
pub const PPCLK_DTBCLK: u32 = 12;
pub const PPCLK_COUNT: u32 = 13;

/// SMU13_0_0_DRIVER_IF_VERSION: the interface the tables here follow.
pub const DRIVER_IF_VERSION: u32 = 0x3D;

/// The GetDpmFreqByIndex index that asks for the level count; bit 31 of that answer
/// marks fine-grained DPM, and every frequency answer is masked to 31 bits.
pub const DPM_LEVEL_COUNT_QUERY: u32 = 0xFF;
pub const DPM_FINE_GRAINED_FLAG: u32 = 0x8000_0000;
pub const DPM_FREQ_MASK: u32 = 0x7FFF_FFFF;

/// enum smu_baco_seq (amdgpu_smu.h): EnterBaco and ArmD3 parameters.
pub const BACO_SEQ_BACO: u32 = 0;
pub const BACO_SEQ_MSR: u32 = 1;
pub const BACO_SEQ_BAMACO: u32 = 2;
pub const BACO_SEQ_ULPS: u32 = 3;

/// Power sources for NotifyPowerSource and GetPptLimit (POWER_SOURCE_e).
pub const POWER_SOURCE_AC: u32 = 0;
pub const POWER_SOURCE_DC: u32 = 1;

/// FEATURE_*_BIT of smu13_driver_if_v13_0_0.h as masks; DPM_VCLK and DPM_DCLK map to
/// MM_DPM and PPT to THROTTLERS, as smu_v13_0_0_feature_mask_map does.
pub mod features {
    pub const FW_DATA_READ: u64 = 1 << 0;
    pub const DPM_GFXCLK: u64 = 1 << 1;
    pub const DPM_GFX_POWER_OPTIMIZER: u64 = 1 << 2;
    pub const DPM_UCLK: u64 = 1 << 3;
    pub const DPM_FCLK: u64 = 1 << 4;
    pub const DPM_SOCCLK: u64 = 1 << 5;
    pub const DPM_MP0CLK: u64 = 1 << 6;
    pub const DPM_LINK: u64 = 1 << 7;
    pub const DPM_DCN: u64 = 1 << 8;
    pub const VMEMP_SCALING: u64 = 1 << 9;
    pub const VDDIO_MEM_SCALING: u64 = 1 << 10;
    pub const DS_GFXCLK: u64 = 1 << 11;
    pub const DS_SOCCLK: u64 = 1 << 12;
    pub const DS_FCLK: u64 = 1 << 13;
    pub const DS_LCLK: u64 = 1 << 14;
    pub const DS_DCFCLK: u64 = 1 << 15;
    pub const DS_UCLK: u64 = 1 << 16;
    pub const GFX_ULV: u64 = 1 << 17;
    pub const FW_DSTATE: u64 = 1 << 18;
    pub const GFXOFF: u64 = 1 << 19;
    pub const BACO: u64 = 1 << 20;
    pub const MM_DPM: u64 = 1 << 21;
    pub const SOC_MPCLK_DS: u64 = 1 << 22;
    pub const BACO_MPCLK_DS: u64 = 1 << 23;
    pub const THROTTLERS: u64 = 1 << 24;
    pub const SMARTSHIFT: u64 = 1 << 25;
    pub const GTHR: u64 = 1 << 26;
    pub const ACDC: u64 = 1 << 27;
    pub const VR0HOT: u64 = 1 << 28;
    pub const FW_CTF: u64 = 1 << 29;
    pub const FAN_CONTROL: u64 = 1 << 30;
    pub const GFX_DCS: u64 = 1 << 31;
    pub const GFX_IMU: u64 = 1 << 37;
    pub const SOC_CG: u64 = 1 << 40;
    pub const DF_CSTATE: u64 = 1 << 41;
    pub const DS_VCN: u64 = 1 << 45;
    pub const BACO_CG: u64 = 1 << 46;
    pub const MEM_TEMP_READ: u64 = 1 << 47;
    pub const ATHUB_MMHUB_PG: u64 = 1 << 48;
    pub const SOC_PCC: u64 = 1 << 49;
    pub const DPM_VCLK: u64 = MM_DPM;
    pub const DPM_DCLK: u64 = MM_DPM;
    pub const PPT: u64 = THROTTLERS;
    /// smu_v13_0_0_dpm_features: all of these running means DPM runs.
    pub const DPM_RUNNING: u64 = DPM_GFXCLK | DPM_UCLK | DPM_LINK | DPM_SOCCLK | DPM_FCLK | DPM_MP0CLK;
}

/// PMFW 78.77.0 and later take the RAS fatal-error flag with Mode1, and the flag
/// itself (smu_v13_0_0_set_mode1_reset_param). Without a fatal error the parameter is 0.
pub const MODE1_PARAM_MIN_PMFW: u32 = 0x004e_4d00;
pub const MODE1_RESET_MAGIC_PARAM: u32 = 1 << 16;

/// The debug-mailbox Mode1 message 13.0.0 sends (DEBUGSMC_MSG_Mode1Reset in
/// smu_v13_0_0_ppt.c); the debug mailbox never answers.
pub const DEBUGSMC_MSG_MODE1_RESET: u32 = 2;
/// SMU13_MODE1_RESET_WAIT_TIME_IN_MS: the PMFW needs this long after the Mode1 message.
pub const MODE1_RESET_WAIT_MS: u32 = 500;
/// The short deadline recovery gives the SMU health check before trusting it with Mode1.
pub const SMU_HEALTH_TIMEOUT_US: u32 = 100_000;

/// The mailbox deadline: smu_v13_0_init_msg_ctl uses adev->usec_timeout * 20, two
/// seconds, polled here in 10 us steps.
pub const SMU_MAILBOX_TIMEOUT_US: u32 = 2_000_000;
pub const SMU_POLL_STEP_US: u32 = 10;

/// MP1_Public | smnMP1_FIRMWARE_FLAGS, read through the RSMU index pair
/// (smu_v13_0_check_fw_status), and its INTERRUPTS_ENABLED bit.
pub const SMN_MP1_FIRMWARE_FLAGS: u32 = 0x03b0_0000 | 0x0301_0024;
pub const MP1_FIRMWARE_FLAGS_INTERRUPTS_ENABLED: u32 = 0x1;

const CLK_ID_SHIFT: u32 = 16;
const LOW_16_MASK: u32 = 0xFFFF;

/// SOC21 IH client IDs that reach the SMU module (soc15_ih_clientid.h).
pub const IH_CLIENT_THM: u32 = 0x0f;
pub const IH_CLIENT_ROM_SMUIO: u32 = 0x16;
pub const IH_CLIENT_MP1: u32 = 0x1f;

/// Sources smu_v13_0_register_irq_handler adds: THM_11_0__SRCID__THM_DIG_THERM_L2H and
/// _H2L, SMUIO_11_0__SRCID__SMUIO_GPIO19 (the hardware CTF) and the MP1 software
/// interrupt SMU_IH_INTERRUPT_ID_TO_DRIVER.
pub const SRC_THM_DIG_THERM_L2H: u32 = 0;
pub const SRC_THM_DIG_THERM_H2L: u32 = 1;
pub const SRC_SMUIO_GPIO19: u32 = 83;
pub const SRC_MP1_TO_DRIVER: u32 = thermal13::MP1_SW_INT_ID;

/// SMU_IH_INTERRUPT_CONTEXT_ID_* (smu_cmn.h), carried in src_data[0].
pub const CONTEXT_AC: u32 = 0x3;
pub const CONTEXT_DC: u32 = 0x4;
pub const CONTEXT_THERMAL_THROTTLING: u32 = 0x7;
pub const CONTEXT_FAN_ABNORMAL: u32 = 0x8;
pub const CONTEXT_FAN_RECOVERY: u32 = 0x9;

/// Decoded SMU or thermal interrupt event (IQ05), as smu_v13_0_irq_process reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmuIrqEvent {
    /// The temperature rose past the high alert: re-check after SWCTF_EXTRA_DELAY_MS
    /// and power off if it is still at the software CTF limit.
    ThermalHigh,
    /// The temperature fell below the low alert ("GPU under temperature range").
    ThermalLow,
    /// A THM source smu_v13_0 does not register.
    UnknownThermal { src_id: u32 },
    /// GPIO19: the hardware CTF fired; upstream powers the system off at once.
    HardwareCtf,
    /// The board switched to DC (true) or AC (false) power; the PM01 owner must send
    /// ReenableAcDcInterrupt (smu_v13_0_interrupt_work).
    PowerSource { on_dc: bool },
    /// The SMU throttled; counted, logged with a rate limit.
    Throttling,
    /// The fan is abnormal: the high alert dropped to this many degrees.
    FanAbnormal { limit: u32 },
    /// The fan recovered: the high alert is back at this many degrees.
    FanRecovery { limit: u32 },
    /// An MP1 context id nothing handles.
    Mp1Notification { ctx_id: u32 },
}

/// Per-device counters and latest alert state from SMU and thermal interrupts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmuIrqState {
    /// The alert window and fan limits (smu->thermal_range).
    pub range: ThermalRange,
    /// The THM and MP1 interrupts are enabled in hardware.
    pub alerts_enabled: bool,
    pub thermal_high: u64,
    pub thermal_low: u64,
    /// Hardware CTFs (GPIO19).
    pub thermal_shutdown: u64,
    pub acdc_events: u64,
    /// smu->throttle_int_counter.
    pub throttle_interrupts: u64,
    pub fan_events: u64,
    pub mp1_notifications: u64,
    pub thermal_alert_active: bool,
    pub critical_shutdown_triggered: bool,
    pub on_dc_power: bool,
    pub acdc_reenable_pending: bool,
    pub last_event: Option<SmuIrqEvent>,
}

impl SmuIrqState {
    pub const EMPTY: SmuIrqState = SmuIrqState {
        range: ThermalRange::FALLBACK,
        alerts_enabled: false,
        thermal_high: 0,
        thermal_low: 0,
        thermal_shutdown: 0,
        acdc_events: 0,
        throttle_interrupts: 0,
        fan_events: 0,
        mp1_notifications: 0,
        thermal_alert_active: false,
        critical_shutdown_triggered: false,
        on_dc_power: false,
        acdc_reenable_pending: false,
        last_event: None,
    };

    /// Records a decoded SMU or thermal interrupt event.
    pub fn record(&mut self, event: SmuIrqEvent) {
        match event {
            SmuIrqEvent::ThermalHigh => {
                self.thermal_high += 1;
                self.thermal_alert_active = true;
            }
            SmuIrqEvent::ThermalLow => {
                self.thermal_low += 1;
                self.thermal_alert_active = false;
            }
            SmuIrqEvent::UnknownThermal { .. } => {}
            SmuIrqEvent::HardwareCtf => {
                self.thermal_shutdown += 1;
                self.thermal_alert_active = true;
                self.critical_shutdown_triggered = true;
            }
            SmuIrqEvent::PowerSource { on_dc } => {
                self.acdc_events += 1;
                self.on_dc_power = on_dc;
                self.acdc_reenable_pending = true;
            }
            SmuIrqEvent::Throttling => self.throttle_interrupts += 1,
            SmuIrqEvent::FanAbnormal { .. } | SmuIrqEvent::FanRecovery { .. } => self.fan_events += 1,
            SmuIrqEvent::Mp1Notification { .. } => self.mp1_notifications += 1,
        }
        self.last_event = Some(event);
    }
}

/// True for the sources smu_v13_0_register_irq_handler adds.
pub fn is_irq_source(client_id: u32, src_id: u32) -> bool {
    matches!(
        (client_id, src_id),
        (IH_CLIENT_THM, SRC_THM_DIG_THERM_L2H)
            | (IH_CLIENT_THM, SRC_THM_DIG_THERM_H2L)
            | (IH_CLIENT_ROM_SMUIO, SRC_SMUIO_GPIO19)
            | (IH_CLIENT_MP1, SRC_MP1_TO_DRIVER)
    )
}

/// smu->smc_fw_state: the first message after the firmware starts skips the check for
/// a previous answer; an answer outside the protocol marks the SMU hung.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FwState {
    #[default]
    Init,
    Runtime,
    Hang,
}

/// The SMU message channel of one device (smu_msg_ctl, PM01): firmware state, the
/// versions read at start, and counters for debugfs. The device lock serialises it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmuMailbox {
    pub fw_state: FwState,
    pub timeout_us: u32,
    pub smu_version: u32,
    pub driver_if_version: u32,
    pub messages_sent: u64,
    pub errors: u64,
    pub timeouts: u64,
    pub last_msg: u32,
    pub last_param: u32,
    pub last_response: u32,
}

impl SmuMailbox {
    /// A channel whose firmware has just started, usable in a static.
    pub const EMPTY: SmuMailbox = SmuMailbox {
        fw_state: FwState::Init,
        timeout_us: SMU_MAILBOX_TIMEOUT_US,
        smu_version: 0,
        driver_if_version: 0,
        messages_sent: 0,
        errors: 0,
        timeouts: 0,
        last_msg: 0,
        last_param: 0,
        last_response: SMU_RESULT_NONE,
    };

    /// A channel with another deadline, for tests and short health checks.
    pub const fn with_timeout(timeout_us: u32) -> SmuMailbox {
        SmuMailbox { timeout_us, ..SmuMailbox::EMPTY }
    }

    /// smu_start_smc_engine: the firmware was (re)started, so the next message skips
    /// the pre-poll and a previous hang is forgotten.
    pub fn restart(&mut self) {
        self.fw_state = FwState::Init;
        self.last_response = SMU_RESULT_NONE;
    }

    /// True once a message got an answer outside the protocol.
    pub const fn is_hung(&self) -> bool {
        matches!(self.fw_state, FwState::Hang)
    }

    /// smu_msg_v1_send_msg: waits out the previous message (except right after start),
    /// clears the response, writes the argument and the message, polls the answer and
    /// returns the argument register. An undefined answer marks the SMU hung.
    pub fn send<H: Hardware + ?Sized>(&mut self, hw: &mut H, msg: u32, param: u32) -> Result<u32> {
        self.last_msg = msg;
        self.last_param = param;
        let outcome = self.send_inner(hw, msg, param);

        match outcome {
            Ok(_) => self.messages_sent = self.messages_sent.saturating_add(1),
            Err(error) => {
                self.errors = self.errors.saturating_add(1);
                if error == Error::TimedOut {
                    self.timeouts = self.timeouts.saturating_add(1);
                }
            }
        }
        outcome
    }

    fn send_inner<H: Hardware + ?Sized>(&mut self, hw: &mut H, msg: u32, param: u32) -> Result<u32> {
        match self.fw_state {
            FwState::Hang => return Err(Error::RemoteIo),
            FwState::Init => self.fw_state = FwState::Runtime,
            FwState::Runtime => {
                let previous = poll_response(hw, self.timeout_us)?;
                self.last_response = previous;
                let decoded = decode_response(previous);
                if previous == SMU_RESULT_NONE || decoded == Err(Error::RemoteIo) {
                    return Err(decoded.err().unwrap_or(Error::TimedOut));
                }
            }
        }

        hw.write(MP1_SMN_C2PMSG_90, SMU_RESULT_NONE)?;
        hw.write(MP1_SMN_C2PMSG_82, param)?;
        hw.write(MP1_SMN_C2PMSG_66, msg)?;

        let response = poll_response(hw, self.timeout_us)?;
        self.last_response = response;
        match decode_response(response) {
            Ok(()) => hw.read(MP1_SMN_C2PMSG_82),
            Err(Error::RemoteIo) => {
                self.fw_state = FwState::Hang;
                Err(Error::RemoteIo)
            }
            Err(error) => Err(error),
        }
    }

    /// smu_cmn_get_smc_version and smu_cmn_check_fw_version: the interface and PMFW
    /// versions. A different interface version is reported, not refused, as upstream.
    pub fn read_versions<H: Hardware + ?Sized>(&mut self, hw: &mut H) -> Result<()> {
        self.driver_if_version = self.send(hw, PPSMC_MSG_GET_DRIVER_IF_VERSION, 0)?;
        self.smu_version = self.send(hw, PPSMC_MSG_GET_SMU_VERSION, 0)?;
        Ok(())
    }

    /// smu_cmn_get_enabled_mask: the running feature mask, high half first.
    pub fn running_features<H: Hardware + ?Sized>(&mut self, hw: &mut H) -> Result<u64> {
        let high = self.send(hw, PPSMC_MSG_GET_RUNNING_SMU_FEATURES_HIGH, 0)? as u64;
        let low = self.send(hw, PPSMC_MSG_GET_RUNNING_SMU_FEATURES_LOW, 0)? as u64;
        Ok(high << 32 | low)
    }

    /// smu_v13_0_set_allowed_mask: high half first, as upstream.
    pub fn set_allowed_features<H: Hardware + ?Sized>(&mut self, hw: &mut H, mask: u64) -> Result<()> {
        self.send(hw, PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_HIGH, (mask >> 32) as u32)?;
        self.send(hw, PPSMC_MSG_SET_ALLOWED_FEATURES_MASK_LOW, mask as u32)?;
        Ok(())
    }

    /// smu_cmn_feature_update_enable_state: enables or disables the features in mask.
    pub fn update_features<H: Hardware + ?Sized>(&mut self, hw: &mut H, mask: u64, enable: bool) -> Result<()> {
        let (low_msg, high_msg) = if enable {
            (PPSMC_MSG_ENABLE_SMU_FEATURES_LOW, PPSMC_MSG_ENABLE_SMU_FEATURES_HIGH)
        } else {
            (PPSMC_MSG_DISABLE_SMU_FEATURES_LOW, PPSMC_MSG_DISABLE_SMU_FEATURES_HIGH)
        };
        self.send(hw, low_msg, mask as u32)?;
        self.send(hw, high_msg, (mask >> 32) as u32)?;
        Ok(())
    }

    /// smu_v13_0_set_driver_table_location (and the tools table, when there is one).
    pub fn set_driver_table<H: Hardware + ?Sized>(&mut self, hw: &mut H, gpu_address: u64) -> Result<()> {
        self.send(hw, PPSMC_MSG_SET_DRIVER_DRAM_ADDR_HIGH, (gpu_address >> 32) as u32)?;
        self.send(hw, PPSMC_MSG_SET_DRIVER_DRAM_ADDR_LOW, gpu_address as u32)?;
        Ok(())
    }

    /// The TransferTable parameter of smu_cmn_update_table: the argument (a workload
    /// for the activity monitor) in the high half, the table id in the low half.
    pub fn transfer_table<H: Hardware + ?Sized>(
        &mut self,
        hw: &mut H,
        table: u32,
        argument: u32,
        to_smu: bool,
    ) -> Result<()> {
        let msg = if to_smu { PPSMC_MSG_TRANSFER_TABLE_DRAM2SMU } else { PPSMC_MSG_TRANSFER_TABLE_SMU2DRAM };
        self.send(hw, msg, (argument & LOW_16_MASK) << CLK_ID_SHIFT | (table & LOW_16_MASK))?;
        Ok(())
    }

    /// smu_v13_0_get_dpm_freq_by_index for an enabled clock, masked to 31 bits.
    pub fn dpm_freq_by_index<H: Hardware + ?Sized>(&mut self, hw: &mut H, clk: u32, index: u32) -> Result<u32> {
        Ok(self.send(hw, PPSMC_MSG_GET_DPM_FREQ_BY_INDEX, encode_clk_param(clk, index))? & DPM_FREQ_MASK)
    }

    /// smu_v13_0_get_dpm_level_count and get_fine_grained_status in one answer.
    pub fn dpm_level_info<H: Hardware + ?Sized>(&mut self, hw: &mut H, clk: u32) -> Result<(u32, bool)> {
        let word = self.send(hw, PPSMC_MSG_GET_DPM_FREQ_BY_INDEX, encode_clk_param(clk, DPM_LEVEL_COUNT_QUERY))?;
        Ok((word & DPM_FREQ_MASK, word & DPM_FINE_GRAINED_FLAG != 0))
    }

    /// SetSoftMinByFreq or SetSoftMaxByFreq with (clk << 16) | MHz.
    pub fn set_soft_freq<H: Hardware + ?Sized>(&mut self, hw: &mut H, clk: u32, mhz: u32, max: bool) -> Result<()> {
        let msg = if max { PPSMC_MSG_SET_SOFT_MAX_BY_FREQ } else { PPSMC_MSG_SET_SOFT_MIN_BY_FREQ };
        self.send(hw, msg, encode_clk_param(clk, mhz))?;
        Ok(())
    }

    /// SetHardMinByFreq or SetHardMaxByFreq with (clk << 16) | MHz.
    pub fn set_hard_freq<H: Hardware + ?Sized>(&mut self, hw: &mut H, clk: u32, mhz: u32, max: bool) -> Result<()> {
        let msg = if max { PPSMC_MSG_SET_HARD_MAX_BY_FREQ } else { PPSMC_MSG_SET_HARD_MIN_BY_FREQ };
        self.send(hw, msg, encode_clk_param(clk, mhz))?;
        Ok(())
    }

    /// smu_v13_0_set_vcn_enable: PowerUpVcn or PowerDownVcn with the instance << 16.
    pub fn set_vcn_power<H: Hardware + ?Sized>(&mut self, hw: &mut H, instance: u32, power_up: bool) -> Result<()> {
        self.send(hw, vcn_power_msg(power_up), instance << 16)?;
        Ok(())
    }

    /// smu_v13_0_set_jpeg_enable: PowerUpJpeg or PowerDownJpeg with 0.
    pub fn set_jpeg_power<H: Hardware + ?Sized>(&mut self, hw: &mut H, power_up: bool) -> Result<()> {
        self.send(hw, jpeg_power_msg(power_up), 0)?;
        Ok(())
    }
}

/// The VCN power message for an instance (smu_v13_0_set_vcn_enable).
pub const fn vcn_power_msg(power_up: bool) -> u32 {
    if power_up {
        PPSMC_MSG_POWER_UP_VCN
    } else {
        PPSMC_MSG_POWER_DOWN_VCN
    }
}

/// The JPEG power message (smu_v13_0_set_jpeg_enable).
pub const fn jpeg_power_msg(power_up: bool) -> u32 {
    if power_up {
        PPSMC_MSG_POWER_UP_JPEG
    } else {
        PPSMC_MSG_POWER_DOWN_JPEG
    }
}

/// Packs (clk << 16) | value as the clock messages expect.
pub const fn encode_clk_param(clk: u32, value: u32) -> u32 {
    (clk & LOW_16_MASK) << CLK_ID_SHIFT | (value & LOW_16_MASK)
}

/// smu_msg_v1_decode_response: OK, then ETIME, EIO, EOPNOTSUPP, EINVAL, EBUSY, and
/// EREMOTEIO for anything else.
pub fn decode_response(response: u32) -> Result<()> {
    match response {
        SMU_RESULT_OK => Ok(()),
        SMU_RESULT_NONE => Err(Error::TimedOut),
        SMU_RESULT_FAILED => Err(Error::Io),
        SMU_RESULT_UNKNOWN_CMD => Err(Error::NotSupported),
        SMU_RESULT_CMD_REJECTED_PREREQ => Err(Error::InvalidArgument),
        SMU_RESULT_CMD_REJECTED_BUSY => Err(Error::Busy),
        _ => Err(Error::RemoteIo),
    }
}

/// Kept for callers that predate decode_response.
pub fn map_response(response: u32) -> Result<()> {
    decode_response(response)
}

/// __smu_msg_v1_poll_stat: MP1_SMN_C2PMSG_90 until non-zero or timeout_us passes; the
/// last value read comes back either way (zero on timeout).
pub fn poll_response<H: Hardware + ?Sized>(hw: &mut H, timeout_us: u32) -> Result<u32> {
    let mut waited = 0u32;

    loop {
        let value = hw.read(MP1_SMN_C2PMSG_90)?;
        if value != SMU_RESULT_NONE || waited >= timeout_us {
            return Ok(value);
        }

        hw.delay_us(SMU_POLL_STEP_US);
        waited = waited.saturating_add(SMU_POLL_STEP_US);
    }
}

/// Polls for an answer; a timeout is an error (smu_cmn_wait_for_response).
pub fn wait_for_response<H: Hardware + ?Sized>(hw: &mut H, timeout_us: u32) -> Result<u32> {
    match poll_response(hw, timeout_us)? {
        SMU_RESULT_NONE => Err(Error::TimedOut),
        value => Ok(value),
    }
}

/// One message without channel state, for recovery and the thermal path that run
/// outside the power block: always waits out the previous message first.
pub fn send_message<H: Hardware + ?Sized>(hw: &mut H, msg: u32, param: u32, timeout_us: u32) -> Result<u32> {
    let mut mailbox = SmuMailbox { fw_state: FwState::Runtime, ..SmuMailbox::with_timeout(timeout_us) };
    mailbox.send(hw, msg, param)
}

/// RREG32_PCIE through the NBIO RSMU index pair (amdgpu_device_indirect_rreg).
pub fn read_smn<H: Hardware + ?Sized>(hw: &mut H, address: u32) -> Result<u32> {
    hw.write(BIF_BX_PF0_RSMU_INDEX, address)?;
    let _ = hw.read(BIF_BX_PF0_RSMU_INDEX)?;
    hw.read(BIF_BX_PF0_RSMU_DATA)
}

/// WREG32_PCIE through the same index pair (amdgpu_device_indirect_wreg).
pub fn write_smn<H: Hardware + ?Sized>(hw: &mut H, address: u32, value: u32) -> Result<()> {
    hw.write(BIF_BX_PF0_RSMU_INDEX, address)?;
    let _ = hw.read(BIF_BX_PF0_RSMU_INDEX)?;
    hw.write(BIF_BX_PF0_RSMU_DATA, value)?;
    let _ = hw.read(BIF_BX_PF0_RSMU_DATA)?;
    Ok(())
}

/// Byte distance of the high dword of a 64-bit SMN register.
const SMN_HIGH_DWORD_BYTES: u32 = 4;

/// RREG64_PCIE (amdgpu_device_indirect_rreg64): the low dword, then the one after it.
pub fn read_smn64<H: Hardware + ?Sized>(hw: &mut H, address: u32) -> Result<u64> {
    let low = read_smn(hw, address)? as u64;
    let high = read_smn(hw, address + SMN_HIGH_DWORD_BYTES)? as u64;
    Ok(high << u32::BITS | low)
}

/// WREG64_PCIE (amdgpu_device_indirect_wreg64): low dword first.
pub fn write_smn64<H: Hardware + ?Sized>(hw: &mut H, address: u32, value: u64) -> Result<()> {
    write_smn(hw, address, value as u32)?;
    write_smn(hw, address + SMN_HIGH_DWORD_BYTES, (value >> u32::BITS) as u32)
}

/// smu_v13_0_check_fw_status: MP1 runs once its firmware flags show interrupts enabled.
pub fn check_fw_status<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    if read_smn(hw, SMN_MP1_FIRMWARE_FLAGS)? & MP1_FIRMWARE_FLAGS_INTERRUPTS_ENABLED != 0 {
        Ok(())
    } else {
        Err(Error::Io)
    }
}
/// smu_v13_0_0_set_mode1_reset_param: the fatal-error flag only after a RAS fatal error
/// and only on PMFW 78.77 or later; otherwise zero.
pub const fn mode1_reset_param(pmfw_version: u32, fatal_error: bool) -> u32 {
    if pmfw_version >= MODE1_PARAM_MIN_PMFW && fatal_error {
        MODE1_RESET_MAGIC_PARAM
    } else {
        0
    }
}

/// The SMU health check recovery runs before trusting the SMU with Mode1: a test message
/// and the PMFW version, each within SMU_HEALTH_TIMEOUT_US. Returns the PMFW version.
pub fn health_check<H: Hardware + ?Sized>(hw: &mut H) -> Result<u32> {
    send_message(hw, PPSMC_MSG_TEST_MESSAGE, 0, SMU_HEALTH_TIMEOUT_US)?;
    send_message(hw, PPSMC_MSG_GET_SMU_VERSION, 0, SMU_HEALTH_TIMEOUT_US)
}

/// smu_cmn_send_debug_smc_msg_with_param: parameter, message, then the response cleared;
/// the debug mailbox gives no answer to wait for.
pub fn send_debug_message<H: Hardware + ?Sized>(hw: &mut H, msg: u32, param: u32) -> Result<()> {
    hw.write(MP1_SMN_C2PMSG_53, param)?;
    hw.write(MP1_SMN_C2PMSG_75, msg)?;
    hw.write(MP1_SMN_C2PMSG_54, SMU_RESULT_NONE)
}

/// smu_v13_0_0_mode1_reset for MP1 13.0.0 (RC09): the Mode1 message goes through the
/// debug mailbox with the fatal-error parameter rule. The caller checked the SMU's
/// health first and waits MODE1_RESET_WAIT_MS afterwards.
pub fn mode1_reset<H: Hardware + ?Sized>(hw: &mut H, pmfw_version: u32, fatal_error: bool) -> Result<()> {
    send_debug_message(hw, DEBUGSMC_MSG_MODE1_RESET, mode1_reset_param(pmfw_version, fatal_error))
}

/// smu_v13_0_irq_process: decodes and records a THM, GPIO19 or MP1 vector,
/// acknowledges the MP1 interrupt and moves the high alert for the fan notifications.
/// Logging, the SW CTF re-check and power-off are the kernel layer's (kernel/irq.rs).
pub fn handle_irq<H: Hardware + ?Sized>(
    hw: &mut H,
    state: &mut SmuIrqState,
    entry: &IvEntry,
) -> Result<Option<SmuIrqEvent>> {
    let event = match (entry.client_id, entry.src_id) {
        (IH_CLIENT_THM, SRC_THM_DIG_THERM_L2H) => SmuIrqEvent::ThermalHigh,
        (IH_CLIENT_THM, SRC_THM_DIG_THERM_H2L) => SmuIrqEvent::ThermalLow,
        (IH_CLIENT_THM, src_id) => SmuIrqEvent::UnknownThermal { src_id },
        (IH_CLIENT_ROM_SMUIO, SRC_SMUIO_GPIO19) => SmuIrqEvent::HardwareCtf,
        (IH_CLIENT_MP1, SRC_MP1_TO_DRIVER) => {
            thermal13::ack_mp1(hw)?;
            let (abnormal, recovered) = state.range.fan_limits();

            match entry.src_data[0] {
                CONTEXT_AC => SmuIrqEvent::PowerSource { on_dc: false },
                CONTEXT_DC => SmuIrqEvent::PowerSource { on_dc: true },
                CONTEXT_THERMAL_THROTTLING => SmuIrqEvent::Throttling,
                CONTEXT_FAN_ABNORMAL => {
                    thermal13::set_high_alert(hw, abnormal)?;
                    SmuIrqEvent::FanAbnormal { limit: abnormal }
                }
                CONTEXT_FAN_RECOVERY => {
                    thermal13::set_high_alert(hw, recovered)?;
                    SmuIrqEvent::FanRecovery { limit: recovered }
                }
                ctx_id => SmuIrqEvent::Mp1Notification { ctx_id },
            }
        }
        _ => return Ok(None),
    };

    state.record(event);
    Ok(Some(event))
}

/// smu_v13_0_enable_thermal_alert and disable_thermal_alert.
pub fn set_thermal_alert<H: Hardware + ?Sized>(hw: &mut H, state: &mut SmuIrqState, enable: bool) -> Result<()> {
    thermal13::set_alert(hw, &state.range, enable)?;
    state.alerts_enabled = enable;
    Ok(())
}
