//! Module: slate_xtx::error
//! Purpose: shared error type and its mapping to Linux errno values.
//! Created: 2026-12-09
//! Architecture: every core module returns these errors; the kernel layer in
//! kernel/freestanding.rs converts them to negative errno values for the C
//! bridge, which hands them to the kernel unchanged.

/// Linux errno values, from include/uapi/asm-generic/errno-base.h and errno.h.
pub const EPERM: i32 = 1;
pub const ENOENT: i32 = 2;
pub const ESRCH: i32 = 3;
pub const EIO: i32 = 5;
pub const EBADF: i32 = 9;
pub const EAGAIN: i32 = 11;
pub const ENOMEM: i32 = 12;
pub const EACCES: i32 = 13;
pub const EFAULT: i32 = 14;
pub const EBUSY: i32 = 16;
pub const EEXIST: i32 = 17;
pub const ENODEV: i32 = 19;
pub const EINVAL: i32 = 22;
pub const ENOSPC: i32 = 28;
pub const ENODATA: i32 = 61;
pub const EOPNOTSUPP: i32 = 95;
pub const ETIMEDOUT: i32 = 110;
pub const EALREADY: i32 = 114;
pub const EREMOTEIO: i32 = 121;
pub const ECANCELED: i32 = 125;
/// Kernel-internal: a signal interrupted a wait and the syscall restarts.
pub const ERESTARTSYS: i32 = 512;
/// Kernel-internal ENOTSUPP, which the user-queue ioctls return when no engine takes
/// user queues (amdgpu_userq_ioctl).
pub const ENOTSUPP: i32 = 524;

/// Errors that core modules report to their callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The device is absent, not ours, or failed a check that refuses binding.
    NoDevice,
    /// A request carried a value the driver does not accept.
    InvalidArgument,
    /// A bridge allocation or the reserve could not supply memory.
    OutOfMemory,
    /// The object is in use or a step ran out of order.
    Busy,
    /// A hardware or firmware deadline passed.
    TimedOut,
    /// Work was cancelled, as for jobs of a killed context.
    Canceled,
    /// Try again: a resource is temporarily exhausted or state changed under the call.
    Again,
    /// A user pointer could not be read or written.
    Fault,
    /// A handle names nothing.
    NoEntry,
    /// The caller may not ask for this, such as a high context priority.
    PermissionDenied,
    /// The object does not allow the operation, such as mapping a buffer with no CPU
    /// access (EPERM, where upstream returns it rather than EACCES).
    NotPermitted,
    /// A signal interrupted a wait; the ioctl restarts (ERESTARTSYS).
    Interrupted,
    /// A reservation or floor change does not fit in VRAM, or a dmem cgroup is at its
    /// limit (ENOSPC).
    NoSpace,
    /// A device command completed with a failure status, such as an SMU message the
    /// firmware ran and refused (EIO).
    Io,
    /// The device or its firmware does not support the request (EOPNOTSUPP).
    NotSupported,
    /// The firmware answered with something no protocol defines, so it is treated as
    /// hung (EREMOTEIO).
    RemoteIo,
    /// The kernel-internal ENOTSUPP some upstream ioctls return, such as USERQ without
    /// user-queue support; userspace sees 524 and falls back.
    KernelNotSupported,
    /// The query has no data on this device, such as UVD handle counts (ENODATA).
    NoData,
    /// The calling process has no KFD process data on the device (ESRCH).
    NoProcess,
    /// A KFD file used from a process other than the one that opened it (EBADF).
    BadFile,
    /// The object is already there (EEXIST), e.g. KFD queues before runtime enable.
    Exists,
    /// The operation is already done or in progress (EALREADY).
    Already,
}

impl Error {
    /// Returns the negative errno the kernel expects for this error.
    pub const fn to_errno(self) -> i32 {
        let positive = match self {
            Error::NoDevice => ENODEV,
            Error::InvalidArgument => EINVAL,
            Error::OutOfMemory => ENOMEM,
            Error::Busy => EBUSY,
            Error::TimedOut => ETIMEDOUT,
            Error::Canceled => ECANCELED,
            Error::Again => EAGAIN,
            Error::Fault => EFAULT,
            Error::NoEntry => ENOENT,
            Error::PermissionDenied => EACCES,
            Error::NotPermitted => EPERM,
            Error::Interrupted => ERESTARTSYS,
            Error::NoSpace => ENOSPC,
            Error::Io => EIO,
            Error::NotSupported => EOPNOTSUPP,
            Error::RemoteIo => EREMOTEIO,
            Error::KernelNotSupported => ENOTSUPP,
            Error::NoData => ENODATA,
            Error::NoProcess => ESRCH,
            Error::BadFile => EBADF,
            Error::Exists => EEXIST,
            Error::Already => EALREADY,
        };

        -positive
    }

    /// Maps a negative errno from a bridge call back to an error.
    pub const fn from_errno(errno: i64) -> Error {
        let positive = -errno;

        if positive == ENOMEM as i64 {
            Error::OutOfMemory
        } else if positive == EBUSY as i64 {
            Error::Busy
        } else if positive == ETIMEDOUT as i64 {
            Error::TimedOut
        } else if positive == EINVAL as i64 {
            Error::InvalidArgument
        } else if positive == ECANCELED as i64 {
            Error::Canceled
        } else if positive == EAGAIN as i64 {
            Error::Again
        } else if positive == EFAULT as i64 {
            Error::Fault
        } else if positive == ENOENT as i64 {
            Error::NoEntry
        } else if positive == EACCES as i64 {
            Error::PermissionDenied
        } else if positive == EPERM as i64 {
            Error::NotPermitted
        } else if positive == ERESTARTSYS as i64 {
            Error::Interrupted
        } else if positive == ENOSPC as i64 {
            Error::NoSpace
        } else if positive == EIO as i64 {
            Error::Io
        } else if positive == EOPNOTSUPP as i64 {
            Error::NotSupported
        } else if positive == EREMOTEIO as i64 {
            Error::RemoteIo
        } else if positive == ENOTSUPP as i64 {
            Error::KernelNotSupported
        } else if positive == ENODATA as i64 {
            Error::NoData
        } else if positive == ESRCH as i64 {
            Error::NoProcess
        } else if positive == EBADF as i64 {
            Error::BadFile
        } else if positive == EEXIST as i64 {
            Error::Exists
        } else if positive == EALREADY as i64 {
            Error::Already
        } else {
            Error::NoDevice
        }
    }
}

/// Result type used across the core crate.
pub type Result<T> = core::result::Result<T, Error>;
