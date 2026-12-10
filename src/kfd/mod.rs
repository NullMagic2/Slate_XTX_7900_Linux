//! Module: slate_xtx::kfd
//! Purpose: the KFD compute interface ROCm uses (M15): ioctl state, topology, queues
//! through MES, events and the CWSR trap handler.
//! Created: 2026-12-09
//! Ported from: drivers/gpu/drm/amd/amdkfd, Linux 7.4-rc6.
//! Architecture: kernel/kfd.rs and kernel/kfd_bridge.c serve /dev/slate_kfd. A KFD
//! process works through the render-node file it acquired: memory goes through the
//! memory manager and queues through userq::manager, so eviction, reset and teardown
//! treat KFD and DRM user queues alike.

pub mod criu;
pub mod cwsr_gfx11;
pub mod debug;
pub mod events;
pub mod interrupt;
pub mod mqd;
pub mod process;
pub mod procfs;
pub mod smi;
pub mod svm;
pub mod topology;
