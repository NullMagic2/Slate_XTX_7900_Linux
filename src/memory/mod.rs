//! Module: slate_xtx::memory
//! Purpose: VRAM and GTT managers, buffer objects, GPU virtual memory and the layout.
//! Created: 2026-12-09
//! Architecture: layout reserves the fixed kernel ranges at probe; manager owns every
//! user buffer and per-file VM on top of the buddy-based VRAM manager (vram, buddy,
//! extents) and the GTT manager (gtt). placement and vm_update hold the placement and
//! page-table halves of the manager; bridge names the kernel services they use;
//! userq serves the user-queue manager (M12).

pub mod bo;
pub mod bridge;
pub mod buddy;
pub mod clean;
pub mod doorbell;
pub mod evict;
pub mod extents;
pub mod fences;
pub mod gtt;
pub mod kfd;
pub mod layout;
pub mod manager;
pub mod mappings;
pub mod onchip;
pub mod placement;
pub mod pool;
pub mod prime;
pub mod pte;
pub mod suspend;
pub mod userq;
pub mod vm;
pub mod vm_fault;
pub mod vm_update;
pub mod vram;
