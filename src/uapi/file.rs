//! Module: slate_xtx::uapi::file
//! Purpose: the id of an open DRM file, shared by every per-file table.
//! Created: 2026-12-09
//! Architecture: the bridge's drm_driver open callback asks Rust for an id, stores it in
//! drm_file driver_priv and passes it with every forwarded ioctl and GEM close; memory
//! keeps the file's VM under it and submit keeps its contexts and BO lists.

/// An open DRM file of one device; ids are reused after postclose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FileId(pub u32);

impl FileId {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}
