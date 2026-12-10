//! Module: slate_xtx::display::irq
//! Purpose: route the display controller's IH vectors (SOC21 client DCE) and queue them
//! for the display manager, merging repeats so a vblank storm cannot crowd out hotplug.
//! Created: 2026-12-09
//! Ported from: amdgpu_dm_irq.c (dcn10_register_irq_handlers sources, amdgpu_dm_irq_handler)
//! and irq_service_dcn32.c to_dal_irq_source_dcn32, Linux 7.4-rc6.
//! Architecture: submit::irq dispatches client DCE here while it drains IH under the
//! device lock; the kernel layer takes the queue after the lock is dropped and hands
//! each vector to kernel/dm, where DC acknowledges it and the DRM event is sent.

/// SOC21_IH_CLIENTID_DCE.
pub const IH_CLIENT_DCE: u32 = 0x04;

/// DCN_1_0__SRCID values DCN 3.2 raises (irqsrcs_dcn_1_0.h).
pub const SRC_HPD: u32 = 0x09;
pub const SRC_VLINE0_FIRST: u32 = 0x1E;
pub const SRC_VLINE0_OTG6: u32 = 0x38;
pub const SRC_VSTARTUP_FIRST: u32 = 0x3C;
pub const SRC_VSTARTUP_LAST: u32 = 0x41;
pub const SRC_FLIP_FIRST: u32 = 0x4F;
pub const SRC_FLIP_LAST: u32 = 0x54;
pub const SRC_VUPDATE_FIRST: u32 = 0x57;
pub const SRC_VUPDATE_LAST: u32 = 0x5C;
pub const SRC_DMCUB_OUTBOX: u32 = 0x68;

/// DCN_1_0__CTXID of HPD1..6 is 0..5 and of HPD1..6 RX is 6..11 (src_data[0]).
pub const HPD_RX_CONTEXT_BASE: u32 = 6;
pub const HPD_CONTEXTS: u32 = 12;

/// Vectors waiting for the display manager; one IH drain rarely brings more than
/// a vblank, a vupdate and a flip per pipe.
pub const DISPLAY_IRQ_QUEUE: usize = 32;

/// What one display vector means; DC owns the acknowledgement and the handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayIrqClass {
    /// Start of a new frame on an OTG (DC's VBLANK source).
    Vblank(u8),
    /// Vertical line 0 of an OTG, used for CRC windows and cursor offload.
    Vline0(u8),
    /// A HUBP accepted a flip.
    Flip(u8),
    /// Double-buffered registers latched (VRR above-range handling).
    Vupdate(u8),
    /// A connector's hotplug line changed.
    Hotplug(u8),
    /// A DP sink pulsed HPD for attention (link status, MST message).
    HotplugRx(u8),
    /// DMUB posted a notification (AUX reply, HPD from firmware, trace).
    DmubOutbox,
}

impl DisplayIrqClass {
    /// True for events that must not be merged or dropped: each one changes state.
    pub fn is_hotplug(self) -> bool {
        matches!(self, DisplayIrqClass::Hotplug(_) | DisplayIrqClass::HotplugRx(_) | DisplayIrqClass::DmubOutbox)
    }
}

/// Classifies a DCE vector by its source and context ids; None for ids DCN 3.2 never raises.
pub fn classify(src_id: u32, context: u32) -> Option<DisplayIrqClass> {
    match src_id {
        SRC_HPD if context < HPD_RX_CONTEXT_BASE => Some(DisplayIrqClass::Hotplug(context as u8)),
        SRC_HPD if context < HPD_CONTEXTS => Some(DisplayIrqClass::HotplugRx((context - HPD_RX_CONTEXT_BASE) as u8)),
        SRC_VLINE0_FIRST..=0x22 => Some(DisplayIrqClass::Vline0((src_id - SRC_VLINE0_FIRST) as u8)),
        SRC_VLINE0_OTG6 => Some(DisplayIrqClass::Vline0(5)),
        SRC_VSTARTUP_FIRST..=SRC_VSTARTUP_LAST => Some(DisplayIrqClass::Vblank((src_id - SRC_VSTARTUP_FIRST) as u8)),
        SRC_FLIP_FIRST..=SRC_FLIP_LAST => Some(DisplayIrqClass::Flip((src_id - SRC_FLIP_FIRST) as u8)),
        SRC_VUPDATE_FIRST..=SRC_VUPDATE_LAST => Some(DisplayIrqClass::Vupdate((src_id - SRC_VUPDATE_FIRST) as u8)),
        SRC_DMCUB_OUTBOX => Some(DisplayIrqClass::DmubOutbox),
        _ => None,
    }
}

/// One queued vector: the raw ids DC's irq service decodes, and Slate's class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayIrq {
    pub src_id: u32,
    pub context: u32,
    pub class: DisplayIrqClass,
}

/// Counters for the debugfs display file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayIrqStats {
    pub queued: u64,
    pub merged: u64,
    pub dropped: u64,
    pub unknown: u64,
    pub hotplugs: u64,
}

/// Pending display vectors, oldest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayIrqQueue {
    pending: [Option<DisplayIrq>; DISPLAY_IRQ_QUEUE],
    pub stats: DisplayIrqStats,
}

impl Default for DisplayIrqQueue {
    fn default() -> DisplayIrqQueue {
        DisplayIrqQueue::EMPTY
    }
}

impl DisplayIrqQueue {
    pub const EMPTY: DisplayIrqQueue = DisplayIrqQueue {
        pending: [None; DISPLAY_IRQ_QUEUE],
        stats: DisplayIrqStats { queued: 0, merged: 0, dropped: 0, unknown: 0, hotplugs: 0 },
    };

    /// Queues one vector. A repeat of a pending frame event is merged, since the
    /// handler reads the hardware state; when full, the oldest frame event gives way.
    pub fn push(&mut self, src_id: u32, context: u32) {
        let class = match classify(src_id, context) {
            Some(class) => class,
            None => {
                self.stats.unknown += 1;
                return;
            }
        };
        let irq = DisplayIrq { src_id, context, class };

        if class.is_hotplug() {
            self.stats.hotplugs += 1;
        } else if self.pending.iter().flatten().any(|pending| *pending == irq) {
            self.stats.merged += 1;
            return;
        }

        self.stats.queued += 1;

        if let Some(slot) = self.pending.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(irq);
            return;
        }

        let victim = self.pending.iter().position(|slot| matches!(slot, Some(pending) if !pending.class.is_hotplug()));

        // A queue full of hotplug events keeps them and drops the newcomer; the
        // handler re-reads every connector's state, so nothing is lost for good.
        if let Some(index) = victim {
            self.pending[index..].rotate_left(1);
            self.pending[DISPLAY_IRQ_QUEUE - 1] = Some(irq);
        }

        self.stats.dropped += 1;
    }

    /// Takes every pending vector, oldest first.
    pub fn take(&mut self) -> [Option<DisplayIrq>; DISPLAY_IRQ_QUEUE] {
        core::mem::replace(&mut self.pending, [None; DISPLAY_IRQ_QUEUE])
    }

    /// Vectors waiting.
    pub fn len(&self) -> usize {
        self.pending.iter().flatten().count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
