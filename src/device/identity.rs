//! Module: slate_xtx::device::identity
//! Purpose: PCI identity of the only device Slate XTX 7900 binds to.
//! Created: 2026-12-09
//! Ported from: amdgpu_drv.c pciidlist (CHIP_IP_DISCOVERY entry 0x744C), Linux 7.4-rc6.
//! Architecture: the C bridge's PCI id table uses the same values from kernel/bridge.h;
//! the core_bridge_abi suite checks both definitions agree. ownership makes the final
//! decision after IP discovery; this module only rejects foreign PCI ids early.

/// PCI vendor id of AMD (ATI) graphics devices.
pub const PCI_VENDOR_ID_ATI: u16 = 0x1002;

/// PCI device id shared by the Radeon RX 7900 XT and XTX (Navi 31).
pub const PCI_DEVICE_ID_NAVI31: u16 = 0x744C;

/// The PCI fields the bridge reads at probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciIdentity {
    pub vendor: u16,
    pub device: u16,
    pub revision: u8,
}

impl PciIdentity {
    /// True when the id is the Navi 31 device this driver supports.
    pub fn is_navi31(&self) -> bool {
        self.vendor == PCI_VENDOR_ID_ATI && self.device == PCI_DEVICE_ID_NAVI31
    }
}
