//! Module: slate_xtx::userq
//! Purpose: user-mode queues: the manager, their states, fences and eviction fences.
//! Created: 2026-12-09
//! Ported from: amdgpu_userq.c, amdgpu_userq.h, amdgpu_userq_fence.c,
//! amdgpu_eviction_fence.c and mes_userqueue.c, Linux 7.4-rc6.
//! Architecture: ProbedDevice holds manager::UserQueues behind the device lock. The
//! USERQ, USERQ_SIGNAL and USERQ_WAIT ioctls (uapi::userq parses them) reach it from
//! kernel/userq.rs, which prepares buffers through memory::userq under the memory lock
//! first. Queues run through MES (ip::mes11); recovery calls the reset hooks.

pub mod eviction;
pub mod fence;
pub mod manager;
pub mod state;
