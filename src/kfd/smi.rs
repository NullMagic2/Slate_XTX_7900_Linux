//! Module: slate_xtx::kfd::smi
//! Purpose: the text lines of KFD's SMI event stream (AMDKFD_IOC_SMI_EVENTS readers).
//! Created: 2026-12-09
//! Ported from: kfd_smi_events.c (kfd_smi_event_add and its callers) and the
//! KFD_EVENT_FMT_* formats of kfd_ioctl.h, Linux 7.4-rc6.
//! Architecture: kernel/kfd.rs builds a line here and hands it to kernel/kfd_bridge.c,
//! which queues it on every reader that asked for the event and may see the process.

use core::fmt::{self, Write};

/// enum kfd_smi_event numbers this driver sends.
pub const EVENT_VMFAULT: u32 = 1;
pub const EVENT_MIGRATE_START: u32 = 5;
pub const EVENT_MIGRATE_END: u32 = 6;
pub const EVENT_GPU_PRE_RESET: u32 = 3;
pub const EVENT_GPU_POST_RESET: u32 = 4;
pub const EVENT_QUEUE_EVICTION: u32 = 9;
pub const EVENT_QUEUE_RESTORE: u32 = 10;
pub const EVENT_UNMAP_FROM_GPU: u32 = 11;
pub const EVENT_PROCESS_START: u32 = 12;
pub const EVENT_PROCESS_END: u32 = 13;
/// KFD_SMI_EVENT_MSG_SIZE: one line, including the event number.
pub const MESSAGE_BYTES: usize = 96;
/// The task name field (TASK_COMM_LEN).
pub const COMM_BYTES: usize = 16;

/// One line being written, truncated as scnprintf truncates (room for a final NUL).
pub struct Line {
    bytes: [u8; MESSAGE_BYTES],
    length: usize,
}

impl Write for Line {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let room = MESSAGE_BYTES - 1 - self.length;
        let taken = text.len().min(room);

        self.bytes[self.length..self.length + taken].copy_from_slice(&text.as_bytes()[..taken]);
        self.length += taken;
        Ok(())
    }
}

impl Line {
    /// kfd_smi_event_add: "%x " and the event's own format.
    pub fn new(event: u32, body: fmt::Arguments<'_>) -> Line {
        let mut line = Line { bytes: [0; MESSAGE_BYTES], length: 0 };
        let _ = write!(line, "{event:x} ");
        let _ = line.write_fmt(body);
        line
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.length]
    }
}

/// The task name up to its NUL, as %s prints it.
pub fn comm_text(comm: &[u8; COMM_BYTES]) -> &str {
    let end = comm.iter().position(|byte| *byte == 0).unwrap_or(COMM_BYTES);
    core::str::from_utf8(&comm[..end]).unwrap_or("?")
}

/// KFD_EVENT_FMT_PROCESS: "%x %s\n" (pid, task name).
pub fn process(start: bool, pid: u32, comm: &[u8; COMM_BYTES]) -> Line {
    let event = if start { EVENT_PROCESS_START } else { EVENT_PROCESS_END };
    Line::new(event, format_args!("{pid:x} {}\n", comm_text(comm)))
}

/// KFD_EVENT_FMT_VMFAULT: "%x:%s\n" (pid, task name).
pub fn vm_fault(pid: u32, comm: &[u8; COMM_BYTES]) -> Line {
    Line::new(EVENT_VMFAULT, format_args!("{pid:x}:{}\n", comm_text(comm)))
}

/// KFD_EVENT_FMT_UPDATE_GPU_RESET: "%x %s\n" (reset sequence number, cause).
pub fn gpu_reset(post: bool, sequence: u32, cause: impl fmt::Display) -> Line {
    let event = if post { EVENT_GPU_POST_RESET } else { EVENT_GPU_PRE_RESET };
    Line::new(event, format_args!("{sequence:x} {cause}\n"))
}

/// amdgpu_reset_get_desc: the cause a GPU_PRE_RESET line names (a POST_RESET line names
/// none, as upstream passes no reset context there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetCause<'a> {
    /// A job timed out, on the named ring when known.
    Job(Option<&'a str>),
    Ras,
    /// The KFD scheduler (MES under KFD) could not take a queue off.
    Hws,
    User,
    UserQueue,
    Unknown,
    /// The post-reset line.
    None,
}

impl fmt::Display for ResetCause<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResetCause::Job(Some(ring)) => write!(out, "job hang on ring:{ring}"),
            ResetCause::Job(None) => out.write_str("job hang"),
            ResetCause::Ras => out.write_str("RAS error"),
            ResetCause::Hws => out.write_str("HWS hang"),
            ResetCause::User => out.write_str("user trigger"),
            ResetCause::UserQueue => out.write_str("user queue trigger"),
            ResetCause::Unknown => out.write_str("unknown"),
            ResetCause::None => Ok(()),
        }
    }
}

/// KFD_EVENT_FMT_QUEUE_EVICTION: "%lld -%d %x %d\n" (ns, pid, GPU id, trigger).
pub fn queue_eviction(ns: u64, pid: u32, gpu_id: u32, trigger: u32) -> Line {
    Line::new(EVENT_QUEUE_EVICTION, format_args!("{ns} -{pid} {gpu_id:x} {trigger}\n"))
}

/// KFD_EVENT_FMT_QUEUE_RESTORE: "%lld -%d %x %c\n" (ns, pid, GPU id, and 'R' when the
/// restore was put off for another try, '0' otherwise).
pub fn queue_restore(ns: u64, pid: u32, gpu_id: u32, rescheduled: bool) -> Line {
    let mark = if rescheduled { 'R' } else { '0' };
    Line::new(EVENT_QUEUE_RESTORE, format_args!("{ns} -{pid} {gpu_id:x} {mark}\n"))
}

/// KFD_EVENT_FMT_UNMAP_FROM_GPU: "%lld -%d @%lx(%lx) %x %d\n" (ns, pid, first page,
/// pages, GPU id, trigger).
pub fn unmap_from_gpu(ns: u64, pid: u32, page: u64, pages: u64, gpu_id: u32, trigger: u32) -> Line {
    Line::new(EVENT_UNMAP_FROM_GPU, format_args!("{ns} -{pid} @{page:x}({pages:x}) {gpu_id:x} {trigger}\n"))
}

/// KFD_SVM_UNMAP_TRIGGER_UNMAP_FROM_CPU: munmap freed the range.
pub const UNMAP_TRIGGER_UNMAP_FROM_CPU: u32 = 2;

/// enum KFD_QUEUE_EVICTION_TRIGGERS: an SVM range or a userptr buffer's pages changed,
/// memory moved a buffer, the GPU suspends, or CRIU checkpoints or restores the process.
pub const EVICTION_TRIGGER_SVM: u32 = 0;
pub const EVICTION_TRIGGER_USERPTR: u32 = 1;
pub const EVICTION_TRIGGER_TTM: u32 = 2;
pub const EVICTION_TRIGGER_SUSPEND: u32 = 3;
pub const EVICTION_CRIU_CHECKPOINT: u32 = 4;
pub const EVICTION_CRIU_RESTORE: u32 = 5;

/// KFD_MIGRATE_TRIGGER_PREFETCH and KFD_MIGRATE_TRIGGER_PAGEFAULT_CPU.
pub const MIGRATE_TRIGGER_PREFETCH: u32 = 0;
pub const MIGRATE_TRIGGER_PAGEFAULT_CPU: u32 = 2;

/// What one migration line says: the pages, where from and to (0 is system memory, a
/// GPU id otherwise) and why.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Migration {
    pub ns: u64,
    pub pid: u32,
    pub start: u64,
    pub pages: u64,
    pub from: u32,
    pub to: u32,
    pub trigger: u32,
}

/// KFD_EVENT_FMT_MIGRATE_START: "%lld -%d @%lx(%lx) %x->%x %x:%x %d\n" (ns, pid, first
/// page, pages, from, to, prefetch and preferred location, trigger).
pub fn migrate_start(migration: &Migration, prefetch_loc: u32, preferred_loc: u32) -> Line {
    let Migration { ns, pid, start, pages, from, to, trigger } = *migration;
    Line::new(
        EVENT_MIGRATE_START,
        format_args!(
            "{ns} -{pid} @{start:x}({pages:x}) {from:x}->{to:x} {prefetch_loc:x}:{preferred_loc:x} {trigger}\n"
        ),
    )
}

/// KFD_EVENT_FMT_MIGRATE_END: "%lld -%d @%lx(%lx) %x->%x %d %d\n" (ns, pid, first page,
/// pages, from, to, trigger, error code).
pub fn migrate_end(migration: &Migration, error: i32) -> Line {
    let Migration { ns, pid, start, pages, from, to, trigger } = *migration;
    Line::new(EVENT_MIGRATE_END, format_args!("{ns} -{pid} @{start:x}({pages:x}) {from:x}->{to:x} {trigger} {error}\n"))
}
