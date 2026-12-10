//! Module: slate_xtx::kfd::criu
//! Purpose: checkpoint and restore of a KFD process (CRIU, KF13) without hardware: the
//! CRIU ioctl's argument, the device and BO buckets, the private data records of the
//! process, devices, BOs, queues, events and SVM ranges, their sizes and the checks a
//! restore makes on what the plugin hands back.
//! Created: 2026-12-10
//! Ported from: kfd_chardev.c (kfd_ioctl_criu, criu_*), kfd_priv.h (kfd_criu_*_priv_data),
//! kfd_process_queue_manager.c, kfd_events.c and kfd_svm.c (the CRIU records), Linux 7.4-rc6.
//! Architecture: kernel/kfd_criu.rs gathers a process into kernel buffers in these layouts
//! under the KFD lock and copies them out after it; a restore parses them back here first.

use crate::error::{Error, Result};
use crate::kfd::svm::{self, Attr};
use crate::uapi::kfd::{alloc_flags, read_u32, read_u64, write_u32, write_u64, QueueFormat, QueueKind};

/// enum kfd_criu_op.
pub const OP_PROCESS_INFO: u32 = 0;
pub const OP_CHECKPOINT: u32 = 1;
pub const OP_UNPAUSE: u32 = 2;
pub const OP_RESTORE: u32 = 3;
pub const OP_RESUME: u32 = 4;

/// KFD_CRIU_PRIV_VERSION: bumped upstream whenever a private record changes.
pub const PRIV_VERSION: u32 = 1;
/// KFD_INVALID_FD: a BO with no dma-buf (doorbell, MMIO, userptr).
pub const INVALID_FD: u32 = u32::MAX;
/// MAX_GPU_INSTANCE: the length of a BO record's mapped_gpuids array.
pub const MAX_GPU_INSTANCE: usize = 64;

/// sizeof the uapi buckets and the kfd_priv.h records (x86_64 layout and padding).
pub const DEVICE_BUCKET_BYTES: usize = 16;
pub const BO_BUCKET_BYTES: usize = 48;
pub const PROCESS_PRIV_BYTES: usize = 8;
pub const DEVICE_PRIV_BYTES: usize = 8;
pub const BO_PRIV_BYTES: usize = 272;
pub const QUEUE_PRIV_BYTES: usize = 120;
pub const EVENT_PRIV_BYTES: usize = 64;
pub const SVM_PRIV_HEADER_BYTES: usize = 24;

/// enum kfd_criu_object_type: the first word of a queue, event or SVM range record.
pub const OBJECT_QUEUE: u32 = 0;
pub const OBJECT_EVENT: u32 = 1;
pub const OBJECT_SVM_RANGE: u32 = 2;

/// enum kfd_queue_type and enum kfd_queue_format as queue records carry them.
pub const QUEUE_TYPE_COMPUTE: u32 = 0;
pub const QUEUE_TYPE_SDMA: u32 = 1;
pub const QUEUE_TYPE_SDMA_XGMI: u32 = 3;
pub const QUEUE_TYPE_MAX: u32 = 5;
pub const QUEUE_FORMAT_PM4: u32 = 0;
pub const QUEUE_FORMAT_AQL: u32 = 1;

/// The SVM attributes recorded for every range besides one access attribute per GPU
/// (svm_range_get_info's nattr_common): preferred and prefetch location, flags and
/// granularity.
pub const SVM_COMMON_ATTRS: usize = 4;
/// The GPUs a Slate process uses.
pub const DEVICES: usize = 1;
/// The attributes of one SVM range record, and the ones a resume sets (plus CLR_FLAGS).
pub const SVM_RECORD_ATTRS: usize = SVM_COMMON_ATTRS + DEVICES;
pub const SVM_RESUME_ATTRS: usize = SVM_RECORD_ATTRS + 1;
pub const SVM_PRIV_BYTES: usize = SVM_PRIV_HEADER_BYTES + SVM_RECORD_ATTRS * svm::ATTR_BYTES;

/// struct kfd_ioctl_criu_args.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CriuArgs {
    pub devices: u64,
    pub bos: u64,
    pub priv_data: u64,
    pub priv_data_size: u64,
    pub num_devices: u32,
    pub num_bos: u32,
    pub num_objects: u32,
    pub pid: u32,
    pub op: u32,
}

mod field {
    pub const DEVICES: usize = 0;
    pub const BOS: usize = 8;
    pub const PRIV_DATA: usize = 16;
    pub const PRIV_DATA_SIZE: usize = 24;
    pub const NUM_DEVICES: usize = 32;
    pub const NUM_BOS: usize = 36;
    pub const NUM_OBJECTS: usize = 40;
    pub const PID: usize = 44;
    pub const OP: usize = 48;
}

impl CriuArgs {
    pub fn parse(arg: &[u8]) -> Result<CriuArgs> {
        Ok(CriuArgs {
            devices: read_u64(arg, field::DEVICES)?,
            bos: read_u64(arg, field::BOS)?,
            priv_data: read_u64(arg, field::PRIV_DATA)?,
            priv_data_size: read_u64(arg, field::PRIV_DATA_SIZE)?,
            num_devices: read_u32(arg, field::NUM_DEVICES)?,
            num_bos: read_u32(arg, field::NUM_BOS)?,
            num_objects: read_u32(arg, field::NUM_OBJECTS)?,
            pid: read_u32(arg, field::PID)?,
            op: read_u32(arg, field::OP)?,
        })
    }

    /// PROCESS_INFO's outputs: the counts, the private data size and the pid.
    pub fn write_info(arg: &mut [u8], counts: &Counts, pid: u32) -> Result<()> {
        write_u64(arg, field::PRIV_DATA_SIZE, counts.priv_size())?;
        write_u32(arg, field::NUM_DEVICES, counts.devices)?;
        write_u32(arg, field::NUM_BOS, counts.bos)?;
        write_u32(arg, field::NUM_OBJECTS, counts.objects())?;
        write_u32(arg, field::PID, pid)
    }
}

/// What a process holds (criu_get_process_object_info).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub devices: u32,
    pub bos: u32,
    pub queues: u32,
    /// Queue records with their MQD and control stack images.
    pub queue_bytes: u64,
    pub events: u32,
    pub svm_ranges: u32,
}

impl Counts {
    pub fn objects(&self) -> u32 {
        self.queues + self.events + self.svm_ranges
    }

    /// The private data: process, devices, BOs, queues, events, then SVM ranges.
    pub fn priv_size(&self) -> u64 {
        PROCESS_PRIV_BYTES as u64
            + self.devices as u64 * DEVICE_PRIV_BYTES as u64
            + self.bos as u64 * BO_PRIV_BYTES as u64
            + self.queue_bytes
            + self.events as u64 * EVENT_PRIV_BYTES as u64
            + self.svm_ranges as u64 * SVM_PRIV_BYTES as u64
    }

    /// Where the BO records start in the private data.
    pub fn bo_priv_offset(&self) -> usize {
        PROCESS_PRIV_BYTES + self.devices as usize * DEVICE_PRIV_BYTES
    }

    /// CHECKPOINT runs only with the counts PROCESS_INFO reported.
    pub fn matches(&self, args: &CriuArgs) -> bool {
        args.num_devices == self.devices
            && args.num_bos == self.bos
            && args.num_objects == self.objects()
            && args.priv_data_size == self.priv_size()
    }
}

/// A queue record with its MQD image and control stack.
pub fn queue_record_bytes(mqd_size: u32, ctl_stack_size: u32) -> u64 {
    QUEUE_PRIV_BYTES as u64 + mqd_size as u64 + ctl_stack_size as u64
}

/// A cursor over the private data that never reads past its size (criu_restore's
/// max_priv_data_size checks).
pub struct Cursor {
    pub offset: usize,
    pub size: usize,
}

impl Cursor {
    pub fn new(size: usize) -> Cursor {
        Cursor { offset: 0, size }
    }

    /// The next length bytes: their start, or EINVAL when they run past the end.
    pub fn take(&mut self, length: usize) -> Result<usize> {
        let start = self.offset;
        let end = start.checked_add(length).filter(|end| *end <= self.size).ok_or(Error::InvalidArgument)?;
        self.offset = end;
        Ok(start)
    }

    pub fn at_end(&self) -> bool {
        self.offset == self.size
    }
}

/// struct kfd_criu_process_priv_data.
pub fn write_process(out: &mut [u8]) -> Result<()> {
    write_u32(out, 0, PRIV_VERSION)?;
    // GC 11.0.0 runs without XNACK, so the mode is always off.
    write_u32(out, 4, 0)
}

/// criu_restore_process: the version must match; XNACK cannot be turned on here.
pub fn check_process(record: &[u8]) -> Result<()> {
    if read_u32(record, 0)? != PRIV_VERSION {
        return Err(Error::InvalidArgument);
    }
    if read_u32(record, 4)? != 0 {
        return Err(Error::NotPermitted);
    }
    Ok(())
}

/// struct kfd_criu_device_bucket.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceBucket {
    pub user_gpu_id: u32,
    pub actual_gpu_id: u32,
    pub drm_fd: u32,
}

impl DeviceBucket {
    pub fn read(bucket: &[u8]) -> Result<DeviceBucket> {
        Ok(DeviceBucket {
            user_gpu_id: read_u32(bucket, 0)?,
            actual_gpu_id: read_u32(bucket, 4)?,
            drm_fd: read_u32(bucket, 8)?,
        })
    }

    pub fn write(&self, out: &mut [u8]) -> Result<()> {
        write_u32(out, 0, self.user_gpu_id)?;
        write_u32(out, 4, self.actual_gpu_id)?;
        write_u32(out, 8, self.drm_fd)?;
        write_u32(out, 12, 0)
    }
}

/// struct kfd_criu_bo_bucket.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoBucket {
    pub addr: u64,
    pub size: u64,
    pub offset: u64,
    pub restored_offset: u64,
    pub gpu_id: u32,
    pub alloc_flags: u32,
    pub dmabuf_fd: u32,
}

impl BoBucket {
    pub fn read(bucket: &[u8]) -> Result<BoBucket> {
        Ok(BoBucket {
            addr: read_u64(bucket, 0)?,
            size: read_u64(bucket, 8)?,
            offset: read_u64(bucket, 16)?,
            restored_offset: read_u64(bucket, 24)?,
            gpu_id: read_u32(bucket, 32)?,
            alloc_flags: read_u32(bucket, 36)?,
            dmabuf_fd: read_u32(bucket, 40)?,
        })
    }

    pub fn write(&self, out: &mut [u8]) -> Result<()> {
        write_u64(out, 0, self.addr)?;
        write_u64(out, 8, self.size)?;
        write_u64(out, 16, self.offset)?;
        write_u64(out, 24, self.restored_offset)?;
        write_u32(out, 32, self.gpu_id)?;
        write_u32(out, 36, self.alloc_flags)?;
        write_u32(out, 40, self.dmabuf_fd)?;
        write_u32(out, 44, 0)
    }

    /// VRAM and GTT buffers travel as dma-bufs (criu_get_prime_handle).
    pub fn has_dmabuf(&self) -> bool {
        self.alloc_flags & (alloc_flags::VRAM | alloc_flags::GTT) != 0
    }

    /// A userptr's pages come from the restored address space, so it waits for RESUME.
    pub fn is_userptr(&self) -> bool {
        self.alloc_flags & alloc_flags::USERPTR != 0
    }
}

/// struct kfd_criu_bo_priv_data with the one GPU a Slate process has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoPriv {
    pub user_addr: u64,
    pub idr_handle: u32,
    /// The GPU the buffer was mapped on (mapped_gpuids[0]), 0 when it was not mapped.
    pub mapped_gpu_id: u32,
}

const BO_PRIV_MAPPED: usize = 12;

impl BoPriv {
    /// The mapped list ends at its first zero; with one GPU any further entry must name
    /// that GPU again (criu_restore_bo maps once per named GPU).
    pub fn read(record: &[u8]) -> Result<BoPriv> {
        let mapped_gpu_id = read_u32(record, BO_PRIV_MAPPED)?;
        for index in 1..MAX_GPU_INSTANCE {
            let other = read_u32(record, BO_PRIV_MAPPED + index * 4)?;
            if other == 0 {
                break;
            }
            if other != mapped_gpu_id {
                return Err(Error::InvalidArgument);
            }
        }

        Ok(BoPriv { user_addr: read_u64(record, 0)?, idr_handle: read_u32(record, 8)?, mapped_gpu_id })
    }

    pub fn write(&self, out: &mut [u8]) -> Result<()> {
        out[..BO_PRIV_BYTES].fill(0);
        write_u64(out, 0, self.user_addr)?;
        write_u32(out, 8, self.idr_handle)?;
        write_u32(out, BO_PRIV_MAPPED, self.mapped_gpu_id)
    }
}

/// struct kfd_criu_queue_priv_data (the MQD image and control stack follow it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueuePriv {
    pub q_address: u64,
    pub q_size: u64,
    pub read_ptr_addr: u64,
    pub write_ptr_addr: u64,
    pub doorbell_off: u64,
    pub eop_ring_buffer_address: u64,
    pub ctx_save_restore_area_address: u64,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub format: u32,
    pub q_id: u32,
    pub priority: u32,
    pub q_percent: u32,
    pub doorbell_id: u32,
    pub gws: u32,
    pub sdma_id: u32,
    pub eop_ring_buffer_size: u32,
    pub ctx_save_restore_area_size: u32,
    pub ctl_stack_size: u32,
    pub mqd_size: u32,
}

impl QueuePriv {
    pub fn read(record: &[u8]) -> Result<QueuePriv> {
        if read_u32(record, 0)? != OBJECT_QUEUE {
            return Err(Error::InvalidArgument);
        }
        Ok(QueuePriv {
            q_address: read_u64(record, 8)?,
            q_size: read_u64(record, 16)?,
            read_ptr_addr: read_u64(record, 24)?,
            write_ptr_addr: read_u64(record, 32)?,
            doorbell_off: read_u64(record, 40)?,
            eop_ring_buffer_address: read_u64(record, 48)?,
            ctx_save_restore_area_address: read_u64(record, 56)?,
            gpu_id: read_u32(record, 64)?,
            queue_type: read_u32(record, 68)?,
            format: read_u32(record, 72)?,
            q_id: read_u32(record, 76)?,
            priority: read_u32(record, 80)?,
            q_percent: read_u32(record, 84)?,
            doorbell_id: read_u32(record, 88)?,
            gws: read_u32(record, 92)?,
            sdma_id: read_u32(record, 96)?,
            eop_ring_buffer_size: read_u32(record, 100)?,
            ctx_save_restore_area_size: read_u32(record, 104)?,
            ctl_stack_size: read_u32(record, 108)?,
            mqd_size: read_u32(record, 112)?,
        })
    }

    pub fn write(&self, out: &mut [u8]) -> Result<()> {
        out[..QUEUE_PRIV_BYTES].fill(0);
        write_u32(out, 0, OBJECT_QUEUE)?;
        write_u64(out, 8, self.q_address)?;
        write_u64(out, 16, self.q_size)?;
        write_u64(out, 24, self.read_ptr_addr)?;
        write_u64(out, 32, self.write_ptr_addr)?;
        write_u64(out, 40, self.doorbell_off)?;
        write_u64(out, 48, self.eop_ring_buffer_address)?;
        write_u64(out, 56, self.ctx_save_restore_area_address)?;
        write_u32(out, 64, self.gpu_id)?;
        write_u32(out, 68, self.queue_type)?;
        write_u32(out, 72, self.format)?;
        write_u32(out, 76, self.q_id)?;
        write_u32(out, 80, self.priority)?;
        write_u32(out, 84, self.q_percent)?;
        write_u32(out, 88, self.doorbell_id)?;
        write_u32(out, 92, self.gws)?;
        write_u32(out, 96, self.sdma_id)?;
        write_u32(out, 100, self.eop_ring_buffer_size)?;
        write_u32(out, 104, self.ctx_save_restore_area_size)?;
        write_u32(out, 108, self.ctl_stack_size)?;
        write_u32(out, 112, self.mqd_size)
    }

    /// The record's bytes past its header (MQD image, then control stack).
    pub fn extra_bytes(&self) -> u64 {
        self.mqd_size as u64 + self.ctl_stack_size as u64
    }

    /// The queue's engine and format: compute, or SDMA (XGMI SDMA has no engine on
    /// Navi 31, and HIQ is never a process's queue).
    pub fn kind(&self) -> Result<(QueueKind, QueueFormat)> {
        let format = match self.format {
            QUEUE_FORMAT_PM4 => QueueFormat::Pm4,
            QUEUE_FORMAT_AQL => QueueFormat::Aql,
            _ => return Err(Error::InvalidArgument),
        };
        match self.queue_type {
            QUEUE_TYPE_COMPUTE => Ok((QueueKind::Compute, format)),
            QUEUE_TYPE_SDMA => Ok((QueueKind::Sdma, QueueFormat::Pm4)),
            _ => Err(Error::InvalidArgument),
        }
    }

    /// kfd_criu_restore_queue's checks: the record's GPU, a known type, an MQD of the
    /// type's size and a control stack no larger than the node's.
    pub fn check(&self, gpu_id: u32, mqd_size: u32, ctl_stack_limit: u32) -> Result<()> {
        if self.gpu_id != gpu_id || self.queue_type >= QUEUE_TYPE_MAX {
            return Err(Error::InvalidArgument);
        }
        self.kind()?;
        if self.mqd_size != mqd_size || self.ctl_stack_size > ctl_stack_limit {
            return Err(Error::InvalidArgument);
        }
        Ok(())
    }
}

/// The record type of a queue's engine.
pub fn queue_type_of(kind: QueueKind) -> u32 {
    match kind {
        QueueKind::Compute => QUEUE_TYPE_COMPUTE,
        QueueKind::Sdma | QueueKind::SdmaByEngineId => QUEUE_TYPE_SDMA,
        QueueKind::SdmaXgmi => QUEUE_TYPE_SDMA_XGMI,
    }
}

pub fn format_of(format: QueueFormat) -> u32 {
    match format {
        QueueFormat::Pm4 => QUEUE_FORMAT_PM4,
        QueueFormat::Aql => QUEUE_FORMAT_AQL,
    }
}

/// struct kfd_criu_event_priv_data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventPriv {
    /// The event page's memory handle, carried by the first event only.
    pub user_handle: u64,
    pub event_id: u32,
    pub auto_reset: bool,
    pub event_type: u32,
    pub signaled: bool,
    /// The memory or hardware exception data.
    pub data: [u8; crate::kfd::events::EXCEPTION_DATA_BYTES],
}

const EVENT_PRIV_DATA: usize = 32;

impl EventPriv {
    pub fn read(record: &[u8]) -> Result<EventPriv> {
        if read_u32(record, 0)? != OBJECT_EVENT {
            return Err(Error::InvalidArgument);
        }
        let mut data = [0u8; crate::kfd::events::EXCEPTION_DATA_BYTES];
        let source = record.get(EVENT_PRIV_DATA..EVENT_PRIV_DATA + data.len()).ok_or(Error::InvalidArgument)?;
        data.copy_from_slice(source);

        let event_id = read_u32(record, 16)?;
        if event_id > i32::MAX as u32 {
            return Err(Error::InvalidArgument);
        }
        Ok(EventPriv {
            user_handle: read_u64(record, 8)?,
            event_id,
            auto_reset: read_u32(record, 20)? != 0,
            event_type: read_u32(record, 24)?,
            signaled: read_u32(record, 28)? != 0,
            data,
        })
    }

    pub fn write(&self, out: &mut [u8]) -> Result<()> {
        out[..EVENT_PRIV_BYTES].fill(0);
        write_u32(out, 0, OBJECT_EVENT)?;
        write_u64(out, 8, self.user_handle)?;
        write_u32(out, 16, self.event_id)?;
        write_u32(out, 20, self.auto_reset as u32)?;
        write_u32(out, 24, self.event_type)?;
        write_u32(out, 28, self.signaled as u32)?;
        out[EVENT_PRIV_DATA..EVENT_PRIV_DATA + self.data.len()].copy_from_slice(&self.data);
        Ok(())
    }
}

/// struct kfd_criu_svm_range_priv_data with its attributes: start and size in pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SvmPriv {
    pub start: u64,
    pub pages: u64,
    pub attrs: [Attr; SVM_RECORD_ATTRS],
}

impl SvmPriv {
    /// kfd_criu_checkpoint_svm's query: the common attributes, then access for the GPU.
    pub fn query(start: u64, pages: u64, gpu_id: u32) -> SvmPriv {
        let kinds = [svm::ATTR_PREFERRED_LOC, svm::ATTR_PREFETCH_LOC, svm::ATTR_SET_FLAGS, svm::ATTR_GRANULARITY];
        let mut attrs = [Attr::default(); SVM_RECORD_ATTRS];
        for (attr, kind) in attrs.iter_mut().zip(kinds) {
            attr.kind = kind;
        }
        attrs[SVM_COMMON_ATTRS] = Attr { kind: svm::ATTR_ACCESS, value: gpu_id };
        SvmPriv { start, pages, attrs }
    }

    pub fn read(record: &[u8]) -> Result<SvmPriv> {
        if read_u32(record, 0)? != OBJECT_SVM_RANGE {
            return Err(Error::InvalidArgument);
        }
        let mut attrs = [Attr::default(); SVM_RECORD_ATTRS];
        for (index, attr) in attrs.iter_mut().enumerate() {
            let offset = SVM_PRIV_HEADER_BYTES + index * svm::ATTR_BYTES;
            *attr = Attr { kind: read_u32(record, offset)?, value: read_u32(record, offset + 4)? };
        }
        let (start, pages) = (read_u64(record, 8)?, read_u64(record, 16)?);
        if pages == 0 || start.checked_add(pages).is_none() {
            return Err(Error::InvalidArgument);
        }
        Ok(SvmPriv { start, pages, attrs })
    }

    pub fn write(&self, out: &mut [u8]) -> Result<()> {
        out[..SVM_PRIV_BYTES].fill(0);
        write_u32(out, 0, OBJECT_SVM_RANGE)?;
        write_u64(out, 8, self.start)?;
        write_u64(out, 16, self.pages)?;
        for (index, attr) in self.attrs.iter().enumerate() {
            let offset = SVM_PRIV_HEADER_BYTES + index * svm::ATTR_BYTES;
            write_u32(out, offset, attr.kind)?;
            write_u32(out, offset + 4, attr.value)?;
        }
        Ok(())
    }

    /// kfd_criu_resume_svm's attributes: an undefined prefetch location becomes a
    /// no-op SET_FLAGS, and CLR_FLAGS clears every flag the range did not have.
    pub fn resume_attrs(&self) -> [Attr; SVM_RESUME_ATTRS] {
        let mut attrs = [Attr::default(); SVM_RESUME_ATTRS];
        let mut set_flags = u32::MAX;
        for (out, attr) in attrs.iter_mut().zip(self.attrs.iter()) {
            *out = *attr;
            match attr.kind {
                svm::ATTR_PREFETCH_LOC if attr.value == svm::LOCATION_UNDEFINED => {
                    *out = Attr { kind: svm::ATTR_SET_FLAGS, value: 0 };
                }
                svm::ATTR_SET_FLAGS => set_flags = attr.value,
                _ => {}
            }
        }
        attrs[SVM_RECORD_ATTRS] = Attr { kind: svm::ATTR_CLR_FLAGS, value: !set_flags };
        attrs
    }
}

/// The kind of the object record at the cursor (its first word), without consuming it.
pub fn object_type(data: &[u8], cursor: &Cursor) -> Result<u32> {
    if cursor.offset + 4 > cursor.size {
        return Err(Error::InvalidArgument);
    }
    read_u32(data, cursor.offset)
}

/// kfd_mqd_restore_ctl_stack: keep offset <= size <= work-group state offset, as
/// init_mqd and CP do, with the node's control stack size. Returns (size, offset, wg).
pub fn restore_ctl_stack(offset: u32, wg_offset: u32, ctl_stack_size: u32) -> (u32, u32, u32) {
    (ctl_stack_size, offset.min(ctl_stack_size), wg_offset.max(ctl_stack_size))
}
