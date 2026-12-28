// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in sandboxed pure-Rust Lua 5.4 mutator backed by `cit-lua` (`--features lua`).
//!
//! Zero C `liblua` dependency; strictly `MIT OR Apache-2.0` with deterministic per-call
//! instruction fuel and bounded output length.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::path::Path;

use cit_lua::{
    CompiledJitMutator, ExecutionMode, JitMutationOutcome, active_execution_mode, compile_lua,
};
use libafl::inputs::BytesInput;
use libafl::mutators::{MutationResult, Mutator};
use libafl::state::HasRand;
use libafl_bolts::Named;
use libafl_bolts::rands::Rand;

pub use crate::config::DEFAULT_LUA_MAX_FUEL;
use crate::config::{FuzzError, read_regular_file_bounded};

/// Maximum accepted Lua mutator script size on disk (`1 MiB`).
pub const MAX_LUA_SCRIPT_BYTES: u64 = 1024 * 1024;

/// `LibAFL` [`Mutator`] wrapping a sandboxed `cit-lua` [`CompiledJitMutator`].
#[derive(Debug)]
pub struct CitLuaMutator {
    compiled: CompiledJitMutator,
    max_size: usize,
    max_fuel: u32,
}

impl CitLuaMutator {
    /// Return the active `cit-lua` execution mode compiled into this binary.
    #[must_use]
    pub const fn execution_mode() -> ExecutionMode {
        active_execution_mode()
    }

    /// Fail closed if `cit-lua` was compiled with a native or Wasm JIT backend active.
    pub fn ensure_interpreter_only() -> Result<(), FuzzError> {
        if active_execution_mode() != ExecutionMode::Interpreter {
            return Err(FuzzError::Config(
                "sandbox violation: cit-lua JIT backend is active; refusing Lua mutator"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Compile a Lua 5.4 mutator script from UTF-8 source text.
    pub fn from_source(src: &str, max_size: usize, max_fuel: u32) -> Result<Self, FuzzError> {
        if src.trim().is_empty() {
            return Err(FuzzError::Config(
                "Lua mutator script must not be empty".to_string(),
            ));
        }
        if max_size == 0 {
            return Err(FuzzError::Config(
                "Lua mutator max_size must be > 0".to_string(),
            ));
        }
        if max_fuel == 0 {
            return Err(FuzzError::Config(
                "Lua mutator max_fuel must be > 0".to_string(),
            ));
        }
        let compiled = compile_lua(src)
            .map_err(|err| FuzzError::Config(format!("compile Lua mutator: {err}")))?;
        Ok(Self {
            compiled,
            max_size,
            max_fuel,
        })
    }

    /// Load and compile a bounded, regular non-symlink Lua mutator script from disk.
    pub fn from_file(path: &Path, max_size: usize, max_fuel: u32) -> Result<Self, FuzzError> {
        let bytes = read_regular_file_bounded(path, MAX_LUA_SCRIPT_BYTES, "Lua mutator")?;
        let src = std::str::from_utf8(&bytes).map_err(|err| {
            FuzzError::Config(format!(
                "Lua mutator `{}` is not valid UTF-8: {err}",
                path.display()
            ))
        })?;
        Self::from_source(src, max_size, max_fuel)
    }

    /// Execute the compiled Lua mutator in place against `buf`, advancing `seed`.
    pub fn mutate_bytes(
        &self,
        buf: &mut Vec<u8>,
        seed: &mut u64,
        donors: &[Vec<u8>],
    ) -> Result<MutationResult, FuzzError> {
        let outcome = self
            .compiled
            .mutate_vec_in_place(buf, self.max_size, seed, self.max_fuel, donors)
            .map_err(|err| FuzzError::Config(format!("Lua mutator runtime error: {err}")))?;
        Ok(match outcome {
            JitMutationOutcome::Mutated => MutationResult::Mutated,
            JitMutationOutcome::Skipped => MutationResult::Skipped,
        })
    }
}

impl Named for CitLuaMutator {
    fn name(&self) -> &Cow<'static, str> {
        static NAME: Cow<'static, str> = Cow::Borrowed("CitLuaMutator");
        &NAME
    }
}

impl<S: HasRand> Mutator<BytesInput, S> for CitLuaMutator {
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut BytesInput,
    ) -> Result<MutationResult, libafl::Error> {
        let mut seed = state.rand_mut().next();
        let mut buf = input.as_ref().to_vec();
        let res = self
            .mutate_bytes(&mut buf, &mut seed, &[])
            .map_err(|err| libafl::Error::unknown(err.to_string()))?;
        if res == MutationResult::Mutated {
            *input = BytesInput::new(buf);
        }
        Ok(res)
    }

    fn post_exec(
        &mut self,
        _state: &mut S,
        _new_corpus_id: Option<libafl::corpus::CorpusId>,
    ) -> Result<(), libafl::Error> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn cit_lua_mutator_runs_deterministically_and_enforces_fuel_and_symlinks() {
        let src = r#"
            return function(buf, max_size)
                if #buf + 2 <= max_size then
                    return buf .. "!!"
                end
                return buf
            end
        "#;
        assert_eq!(CitLuaMutator::execution_mode(), ExecutionMode::Interpreter);
        assert!(CitLuaMutator::ensure_interpreter_only().is_ok());

        let m = CitLuaMutator::from_source(src, 32, DEFAULT_LUA_MAX_FUEL).expect("compile");
        let mut buf = b"hi".to_vec();
        let mut seed = 42u64;
        let res = m.mutate_bytes(&mut buf, &mut seed, &[]).expect("mutate");
        assert_eq!(res, MutationResult::Mutated);
        assert_eq!(buf, b"hi!!");

        // Huge loop is terminated by fuel cap.
        let loop_src = r#"
            return function(buf, max_size)
                local tbl = {}
                for i = 1, 2000000000 do
                    tbl[i] = i & 0xFF
                end
                return buf
            end
        "#;
        let ml = CitLuaMutator::from_source(loop_src, 32, 200).expect("compile loop");
        let mut lbuf = b"x".to_vec();
        assert!(ml.mutate_bytes(&mut lbuf, &mut seed, &[]).is_err());

        // Symlink rejection.
        let dir = std::env::temp_dir().join(format!("gndli-lua-test-{}", std::process::id()));
        let _rm = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let real = dir.join("m.lua");
        fs::write(&real, src).expect("write");
        assert!(CitLuaMutator::from_file(&real, 32, DEFAULT_LUA_MAX_FUEL).is_ok());
        #[cfg(unix)]
        {
            let link = dir.join("link.lua");
            std::os::unix::fs::symlink(&real, &link).expect("symlink");
            assert!(CitLuaMutator::from_file(&link, 32, DEFAULT_LUA_MAX_FUEL).is_err());
        }
        let _rm2 = fs::remove_dir_all(&dir);
    }
}
