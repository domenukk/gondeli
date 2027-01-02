// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-overhead no-op [`PersistentBlockCache`] stub for targets without the native
//! `cit-runtime` backend (such as `wasm32` or interpreter-only builds).

#![forbid(unsafe_code)]

use std::path::Path;

use super::{BlockCacheStats, PersistentBlockCacheConfig};
use crate::error::JitError;

/// No-op persistent block cache stub when the native block cache is disabled.
#[derive(Debug, Default)]
pub struct PersistentBlockCache {
    stats: BlockCacheStats,
}

impl PersistentBlockCache {
    /// Creates a disabled block cache instance.
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Opens a persistent block cache directory (no-op on this target/feature configuration).
    ///
    /// # Errors
    /// Never returns an error in stub mode.
    pub fn open(_dir: &Path, _config: PersistentBlockCacheConfig) -> Result<Self, JitError> {
        Ok(Self::default())
    }

    /// Creates a no-op in-memory block cache.
    #[must_use]
    pub fn in_memory(_config: PersistentBlockCacheConfig) -> Self {
        Self::default()
    }

    /// Returns `false` in stub mode.
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        false
    }

    /// Returns cache statistics.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> BlockCacheStats {
        self.stats
    }

    /// No-op flush in stub mode.
    ///
    /// # Errors
    /// Never returns an error in stub mode.
    pub fn flush(&mut self) -> Result<usize, JitError> {
        Ok(0)
    }
}
