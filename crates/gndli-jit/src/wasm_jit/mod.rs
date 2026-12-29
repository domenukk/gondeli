// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dynamic WebAssembly 2.0 + SIMD128 JIT backend built on `cit::wasm::WasmJitModuleBuilder`.
//!
//! Compiles on **both** native hosts (for deterministic `.wasm` emission and cross-runtime
//! verification under `wasmtime` and V8) and `wasm32-unknown-unknown` (for live instantiation via
//! `cit::WasmJitArena` when `cit::is_wasm_jit_available()`).

#![cfg(feature = "cit-runtime")]

mod alu;
mod emit;
#[cfg(target_family = "wasm")]
pub(crate) mod exec;
mod float;
mod pin;
mod superblock;
mod tlb;

use cit::FunctionKind;
use cit::wasm::{
    BuiltWasmJitModule, ValType, WasmJitArena, WasmJitModuleBuilder, WasmMemoryLimits,
    is_wasm_jit_available,
};
use gndli_emu::Emulator;
use gndli_lift::BasicBlock;
use gndli_sleigh::IsaInfo;

use crate::error::JitError;
use crate::pcode_opt::{OptBlock, OptOptions, optimize_block};

pub use superblock::{
    WasmCodeRange, WasmCompiledUnit, compile_block_for_host, compile_opt_superblock_to_wasm,
    compile_opt_unit_for_host, compile_superblock_to_wasm,
};
pub use tlb::{
    WASM_TLB_BYTES, WASM_TLB_ENTRIES, WASM_TLB_ENTRY_SIZE, WASM_TLB_MASK, WASM_TLB_PERM_READ,
    WASM_TLB_PERM_WRITE, WasmTlbEntry,
};

/// Byte offsets of fields inside the compact `WasmJitCtx` struct stored in shared linear memory
/// at `ctx_base` (`40` bytes baseline; `48` bytes when the inline software TLB is enabled).
pub mod wasm_ctx_off {
    /// `u64` — next guest PC written on exit or bailout (`offset 0`).
    pub const NEXT_PC: u64 = 0;
    /// `u64` — guest instructions retired (`offset 8`).
    pub const INSNS_EXECUTED: u64 = 8;
    /// `u64` — remaining instruction budget (`offset 16`).
    pub const ICOUNT_BUDGET: u64 = 16;
    /// `u32` — base offset in linear memory of the packed `unique` scratch buffer (`offset 24`).
    pub const UNIQUE_BASE: u64 = 24;
    /// `u32` — `JitExitReason` discriminant written on exit (`offset 28`).
    pub const EXIT_REASON: u64 = 28;
    /// `u32` — low 32-bit word of `next_context` (`offset 32`).
    pub const NEXT_CTX_W0: u64 = 32;
    /// `u32` — non-zero when a store triggered SMC during the current instruction (`offset 36`).
    pub const SMC_PENDING: u64 = 36;
    /// Total byte size of the baseline `WasmJitCtx` layout (`40` bytes).
    pub const SIZE: u64 = 40;
    /// `u32` — base offset in linear memory of the 4 KiB `[WasmTlbEntry; 256]` table (`0` = off).
    pub const TLB_BASE: u64 = 40;
    /// Total byte size of `WasmJitCtx` including `TLB_BASE` (`48` bytes, 8-byte aligned).
    pub const SIZE_WITH_TLB: u64 = 48;
}

/// Optional host helper table indices bound into a compiled `.wasm` module's `"env"` imports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WasmHelperIndices {
    /// Table index for `mem_load(ctx_base: i32, addr: i64, size: i32) -> i64`.
    pub mem_load: u32,
    /// Table index for `mem_store(ctx_base: i32, addr: i64, val: i64, size: i32) -> i32`.
    pub mem_store: u32,
    /// Table index for `bailout(ctx_base: i32, inst_pc: i64) -> i32`.
    pub bailout: u32,
}

/// Configuration controlling Wasm JIT code generation (TLB, loops, and superblock bounds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasmCompileOptions {
    /// Optional host helper table indices bound into `"env"` imports.
    pub helpers: WasmHelperIndices,
    /// Emit inline 256-entry software TLB checks reading `wasm_ctx_off::TLB_BASE` (`SIZE_WITH_TLB`).
    pub enable_tlb: bool,
    /// Emit in-Wasm backward branches (`loop`/`br_if` and superblock back edges) with budget checks.
    pub enable_self_loop: bool,
    /// Enable extended lowering (scalar IEEE-754 float ops, ARM interworking returns, inline
    /// safe `CALLOTHER`s, `StoreRamSpan`/`StoreRamPair`, and guarded-trap `BailIfNonZero`).
    pub enable_extensions: bool,
    /// When `true`, emit NaN bailouts on float arithmetic/comparisons for exact softfloat flags.
    pub strict_fp: bool,
    /// Maximum basic blocks included in a compiled superblock (clamped to `1..=32`).
    pub max_superblock_blocks: usize,
    /// Maximum cumulative guest instructions traced into a superblock (clamped to `1..=256`).
    pub max_superblock_insns: usize,
}

impl Default for WasmCompileOptions {
    fn default() -> Self {
        Self {
            helpers: WasmHelperIndices::default(),
            enable_tlb: false,
            enable_self_loop: false,
            enable_extensions: false,
            strict_fp: true,
            max_superblock_blocks: 1,
            max_superblock_insns: 64,
        }
    }
}

impl WasmCompileOptions {
    /// Returns high-throughput options enabling the inline TLB, self-loops, extended float/ARM
    /// lowering, and `32`-block / `256`-instruction superblocks (requires a `48`-byte
    /// `WasmJitCtx`).
    #[inline]
    #[must_use]
    pub const fn fast() -> Self {
        Self {
            helpers: WasmHelperIndices {
                mem_load: 0,
                mem_store: 0,
                bailout: 0,
            },
            enable_tlb: true,
            enable_self_loop: true,
            enable_extensions: true,
            strict_fp: true,
            max_superblock_blocks: 32,
            max_superblock_insns: 256,
        }
    }
}

/// Exported entry symbol name emitted by [`compile_block_to_wasm`].
pub const WASM_ENTRY_EXPORT: &str = "run";

/// Helper function indices inside the emitted Wasm module (all declared before `run`).
#[derive(Clone, Copy)]
struct HelperFuncs {
    mem_load: u32,
    mem_store: u32,
    bailout: u32,
}

/// Output of encoding a selected slice of `OptBlock`s into a finished `.wasm` module.
struct BuiltUnitModule {
    module: BuiltWasmJitModule,
    has_self_loop: bool,
    exit_targets: Vec<u64>,
}

/// Builds a deterministic `.wasm` module for a validated, non-empty slice of `OptBlock`s.
fn build_wasm_unit_module(
    blocks: &[&OptBlock],
    opts: WasmCompileOptions,
    internal: emit::EmitInternalOpts<'_>,
) -> Result<BuiltUnitModule, JitError> {
    let mut builder = WasmJitModuleBuilder::new(1);
    let _b = builder
        .try_set_memory_limits(WasmMemoryLimits::Unshared {
            min_pages: 1,
            max_pages: None,
        })
        .map_err(|err| JitError::WasmBuild(err.to_string()))?;

    // All helper imports MUST be declared before any defined function.
    let mem_load = builder
        .try_import_helper(
            "mem_load",
            &[ValType::I32, ValType::I64, ValType::I32],
            &[ValType::I64],
            opts.helpers.mem_load,
        )
        .map_err(|err| JitError::WasmBuild(err.to_string()))?;
    let mem_store = builder
        .try_import_helper(
            "mem_store",
            &[ValType::I32, ValType::I64, ValType::I64, ValType::I32],
            &[ValType::I32],
            opts.helpers.mem_store,
        )
        .map_err(|err| JitError::WasmBuild(err.to_string()))?;
    let bailout = builder
        .try_import_helper(
            "bailout",
            &[ValType::I32, ValType::I64],
            &[ValType::I32],
            opts.helpers.bailout,
        )
        .map_err(|err| JitError::WasmBuild(err.to_string()))?;
    let helpers = HelperFuncs {
        mem_load,
        mem_store,
        bailout,
    };

    let emitted = emit::emit_unit_function(blocks, helpers, opts, internal);

    let _func_idx = builder
        .try_add_function_owned(
            Some(WASM_ENTRY_EXPORT),
            FunctionKind::User2,
            &[ValType::I32, ValType::I32],
            &[ValType::I32],
            emitted.func,
        )
        .map_err(|err| JitError::WasmBuild(err.to_string()))?;
    let module = builder
        .try_finish()
        .map_err(|err| JitError::WasmBuild(err.to_string()))?;
    Ok(BuiltUnitModule {
        module,
        has_self_loop: emitted.has_self_loop,
        exit_targets: emitted.exit_targets,
    })
}

/// Compiles `block` into a deterministic WebAssembly 2.0 binary module exporting
/// `run(regs_base: i32, ctx_base: i32) -> i32`.
///
/// Uses [`WasmCompileOptions::default()`] (TLB and self-loops disabled) so the baseline `40`-byte
/// `WasmJitCtx` remains fully compatible. The emitted module imports `("env", "memory")`
/// (unshared, `min_pages = 1`) and declares helper imports `mem_load`, `mem_store`, and `bailout`
/// strictly before the defined `run` function.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if `block` cannot be normalized (e.g. empty or
/// big-endian), or [`JitError::WasmBuild`] if `cit::wasm::WasmJitModuleBuilder` rejects any item.
pub fn compile_block_to_wasm(
    block: &BasicBlock,
    isa: &IsaInfo,
) -> Result<BuiltWasmJitModule, JitError> {
    let entry_pc = block.insts.first().map_or(0, |i| i.decoded.addr.offset);
    let opt =
        optimize_block(block, isa, OptOptions::default()).ok_or(JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "block ineligible for wasm jit",
        })?;
    compile_opt_block_to_wasm(&opt, WasmHelperIndices::default())
}

/// Compiles a pre-optimized [`OptBlock`] to a deterministic `.wasm` module using explicit
/// [`WasmHelperIndices`] and baseline `40`-byte `WasmJitCtx` options.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if `opt.insts` is empty, [`JitError::InvalidBlock`] if
/// instruction indices are out of range, or [`JitError::WasmBuild`] if module encoding fails.
pub fn compile_opt_block_to_wasm(
    opt: &OptBlock,
    indices: WasmHelperIndices,
) -> Result<BuiltWasmJitModule, JitError> {
    let opts = WasmCompileOptions {
        helpers: indices,
        ..WasmCompileOptions::default()
    };
    compile_opt_block_with_options(opt, opts)
}

/// Compiles a single pre-optimized [`OptBlock`] to a deterministic `.wasm` module using explicit
/// [`WasmCompileOptions`].
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if `opt.insts` is empty, [`JitError::InvalidBlock`] if
/// instruction indices are out of range, or [`JitError::WasmBuild`] if module encoding fails.
pub fn compile_opt_block_with_options(
    opt: &OptBlock,
    opts: WasmCompileOptions,
) -> Result<BuiltWasmJitModule, JitError> {
    superblock::compile_opt_superblock_to_wasm(core::slice::from_ref(opt), opts)
}

/// Runtime wrapper managing optional `wasm32` JIT compilation via [`WasmJitArena`].
#[derive(Debug)]
pub struct WasmJitBackend {
    arena: WasmJitArena,
    compiled_count: u64,
}

impl Default for WasmJitBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl WasmJitBackend {
    /// Creates a new [`WasmJitBackend`] backed by an isolated [`WasmJitArena`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            arena: WasmJitArena::new(),
            compiled_count: 0,
        }
    }

    /// Returns `true` when a dynamic WebAssembly host compiler is currently registered.
    #[inline]
    #[must_use]
    pub fn is_available() -> bool {
        is_wasm_jit_available()
    }

    /// Returns the total number of blocks compiled by this backend instance.
    #[inline]
    #[must_use]
    pub const fn compiled_count(&self) -> u64 {
        self.compiled_count
    }

    /// Returns a reference to the underlying [`WasmJitArena`].
    #[inline]
    #[must_use]
    pub const fn arena(&self) -> &WasmJitArena {
        &self.arena
    }

    /// Compiles `block` into a standalone `.wasm` module and bumps the compile counter.
    ///
    /// # Errors
    /// Propagates [`compile_block_to_wasm`] errors.
    pub fn compile_block(
        &mut self,
        block: &BasicBlock,
        isa: &IsaInfo,
    ) -> Result<BuiltWasmJitModule, JitError> {
        let built = compile_block_to_wasm(block, isa)?;
        self.compiled_count = self.compiled_count.saturating_add(1);
        Ok(built)
    }

    /// Traces and compiles a host-ready Wasm unit starting at `(entry_pc, ctx_w0)` and bumps the
    /// compile counter.
    ///
    /// # Errors
    /// Propagates [`compile_block_for_host`] errors.
    pub fn compile_unit(
        &mut self,
        emu: &mut Emulator,
        entry_pc: u64,
        ctx_w0: u32,
        opts: WasmCompileOptions,
    ) -> Result<WasmCompiledUnit, JitError> {
        let unit = superblock::compile_block_for_host(emu, entry_pc, ctx_w0, opts)?;
        self.compiled_count = self.compiled_count.saturating_add(1);
        Ok(unit)
    }
}
