// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded Lua 5.4 payload transform ([`LuaPayloadTransform`]) for firmware de-obfuscation.

use core::fmt;
use std::sync::Arc;

use cit_lua::{LuaBytes, LuaValue};

use crate::runtime::{LuaConfig, LuaEngine, LuaError, MAX_STRING_BYTES_CAP};

/// Maximum permitted output length (`64 MiB`), matching `cit-lua`'s single-string ceiling
/// (strictly below `gndli_loader::MAX_TRANSFORM_BYTES`'s `128 MiB` cap; further bounded by
/// [`LuaConfig::max_memory_bytes`] when configured lower).
pub const MAX_TRANSFORM_BYTES: usize = MAX_STRING_BYTES_CAP;

/// Default per-transform output cap (`4 MiB`).
pub const DEFAULT_MAX_TRANSFORM_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

const TRANSFORM_FN: &str = "transform";

/// Sandboxed, bounded byte-slice transform executing `function transform(bytes) -> bytes`.
pub struct LuaPayloadTransform {
    engine: Arc<LuaEngine>,
    max_output_bytes: usize,
}

impl fmt::Debug for LuaPayloadTransform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaPayloadTransform")
            .field("engine", &self.engine)
            .field("max_output_bytes", &self.max_output_bytes)
            .finish()
    }
}

impl LuaPayloadTransform {
    /// Compile a [`LuaPayloadTransform`] from Lua source defining `function transform(bytes)`.
    pub fn from_source(
        source: &str,
        max_output_bytes: usize,
        config: LuaConfig,
    ) -> Result<Self, LuaError> {
        validate_max_output(max_output_bytes)?;
        let engine = Arc::new(LuaEngine::new(config)?);
        engine.exec(source)?;
        if !engine.has_function(TRANSFORM_FN)? {
            return Err(LuaError::NotFound(
                "payload transform script must define `transform(bytes)`".to_string(),
            ));
        }
        Ok(Self {
            engine,
            max_output_bytes,
        })
    }

    /// Compile a [`LuaPayloadTransform`] from a chunk returning `function(bytes) ... end`.
    pub fn from_closure(
        source: &str,
        max_output_bytes: usize,
        config: LuaConfig,
    ) -> Result<Self, LuaError> {
        let wrapped = format!(
            "{TRANSFORM_FN} = (function()\n{source}\nend)()\n\
             if type({TRANSFORM_FN}) ~= \"function\" then\n\
                 {TRANSFORM_FN} = nil\n\
                 error(\"payload transform closure must return a function\")\n\
             end\n"
        );
        Self::from_source(&wrapped, max_output_bytes, config)
    }

    /// Return the configured maximum output byte length.
    #[must_use]
    pub const fn max_output_bytes(&self) -> usize {
        self.max_output_bytes
    }

    /// Borrow the underlying [`LuaEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<LuaEngine> {
        &self.engine
    }

    /// Apply this Lua transform to `input`, enforcing [`Self::max_output_bytes`].
    pub fn apply(&self, input: &[u8]) -> Result<Vec<u8>, LuaError> {
        let ret = self.engine.call(TRANSFORM_FN, LuaBytes::from(input))?;
        let out = match ret {
            LuaValue::Bytes(bytes) => bytes,
            other => {
                return Err(LuaError::Runtime(format!(
                    "transform(bytes) must return a byte string, got {}",
                    other.type_name()
                )));
            }
        };
        if out.len() > self.max_output_bytes {
            return Err(LuaError::OutputTooLarge {
                actual: out.len(),
                limit: self.max_output_bytes,
            });
        }
        Ok(out)
    }
}

/// Apply a sequence of [`LuaPayloadTransform`] stages in order.
pub fn apply_chain(input: &[u8], transforms: &[LuaPayloadTransform]) -> Result<Vec<u8>, LuaError> {
    let mut current = input.to_vec();
    for stage in transforms {
        current = stage.apply(&current)?;
    }
    Ok(current)
}

fn validate_max_output(max_output_bytes: usize) -> Result<(), LuaError> {
    if max_output_bytes == 0 {
        return Err(LuaError::InvalidConfig(
            "max_output_bytes must be > 0".to_string(),
        ));
    }
    if max_output_bytes > MAX_TRANSFORM_BYTES {
        return Err(LuaError::InvalidConfig(format!(
            "max_output_bytes {max_output_bytes} exceeds cap of {MAX_TRANSFORM_BYTES}"
        )));
    }
    Ok(())
}
