//! Layer 3 multi-tier JIT runtime (native baseline, Cranelift `0.138`, and Wasm 2.0 JIT)
//! built exclusively on `domenukk/cit` (zero `cranelift-jit`, zero RWX mappings).

#[cfg(feature = "cit-runtime")]
pub use cit;

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub mod a64_asm;
pub mod abi;
pub mod block_cache;
#[cfg(all(
    not(target_family = "wasm"),
    any(
        test,
        all(
            feature = "cit-runtime",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    )
))]
mod block_cache_validate;
mod byte_set;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod code_paging;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod compile;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod compile_coalesce;
mod direct_ram;
pub mod engine;
mod engine_ctrl;
pub mod error;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod helpers;
#[cfg(feature = "cit-runtime")]
mod helpers_direct;
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    unix,
    not(target_family = "wasm")
))]
mod helpers_pa;
mod helpers_sysop;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod helpers_tlb;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod l1;
mod pcode_liveness;
pub mod pcode_opt;
mod pcode_passes;
mod pcode_types;
pub mod pinned_abi;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub mod runtime;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod runtime_inv;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod runtime_macos;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod superblock;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub mod tier1_a64;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod tier1_a64_alu;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod tier1_a64_ext;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod tier1_cache;
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) mod tier1_x86;
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
mod tier1_x86_cold;
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
mod tier1_x86_ext;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_alu;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) mod tier2_cranelift;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_emit;
mod tier2_float;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_fp_ext;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod tier2_ibtc;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_lazy;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_lower;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_lower_helpers;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_mem;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_mem_ext;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_mem_wide;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_pred;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
mod tier2_ras;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_shadow;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_shadow_mem;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_shadow_plan;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_simd_fp;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_simd_int;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod tier2_stubs;
pub mod tiering;
#[cfg(feature = "cit-runtime")]
pub mod wasm_jit;
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
pub(crate) mod x86_asm;

#[cfg(all(test, feature = "cranelift", not(target_family = "wasm")))]
mod superblock_tests;
#[cfg(test)]
mod tests_core;
#[cfg(all(
    test,
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
mod tests_tier1;
#[cfg(all(test, feature = "cit-runtime", not(target_family = "wasm")))]
mod tests_tier1_a64;

pub use abi::{
    BlockKey, CompactBlockKey, DEFAULT_HUGE_TLB_ENTRIES, DEFAULT_TLB_ENTRIES, ENABLE_FAST_SYSREGS,
    FAST_SYSREG_SLOTS, FastSysregState, GUEST_PAGE_OFFSET_MASK, GUEST_PAGE_SIZE,
    GUEST_PAGE_TAG_MASK, HUGE_PAGE_OFFSET_MASK, HUGE_PAGE_SHIFT, HUGE_PAGE_SIZE,
    HUGE_PAGE_TAG_MASK, INTERCEPT_A64_FP_CHECK, INTERCEPT_CALLOTHER, JitContext, JitEntryFn,
    JitExitReason, JitHelpers, JitMmioHook, JitStats, NativeTlbEntry, PINNED_GPR_COUNT,
    PinnedAbiId, RAS_ENTRIES, RAS_INVALID_PC, RAS_MASK, RasEntry, SECTION_PAGE_SHIFT,
    SECTION_PAGE_SIZE, STORE_STATUS_ABORT, STORE_STATUS_OK, STORE_STATUS_SMC, TLB_INVALID_TAG,
    fast_sysreg_off, ras_off,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub use abi::{ShadowJitFrame, shadow_frame_off};
pub use block_cache::{
    BlockCacheStats, PersistentBlockCache, PersistentBlockCacheConfig, SharedBlockCache,
};
pub use direct_ram::sysreg_fast as fast_sysreg_abi;
pub use engine::JitEngine;
pub use error::JitError;
pub use pcode_opt::{
    BranchTarget, FastSysregKind, MAX_UNDO_SLOTS, OptBlock, OptDest, OptInst, OptInstKind, OptOp,
    OptOperand, OptOptions, UndoSlot, eval_const_alu, is_scalar_size, optimize_block, sext_to_i64,
    width_mask,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub use runtime::{ChainExit, ChainKey, CompiledBlock, InsertBlockSpec, JitCodeCache};
pub use tiering::{ExecTier, JitConfig, TierController, TierPolicy, TierSample};
#[cfg(feature = "cit-runtime")]
pub use wasm_jit::{
    WASM_ENTRY_EXPORT, WASM_TLB_BYTES, WASM_TLB_ENTRIES, WASM_TLB_ENTRY_SIZE, WASM_TLB_MASK,
    WASM_TLB_PERM_READ, WASM_TLB_PERM_WRITE, WasmCodeRange, WasmCompileOptions, WasmCompiledUnit,
    WasmHelperIndices, WasmJitBackend, WasmTlbEntry, compile_block_for_host, compile_block_to_wasm,
    compile_opt_block_to_wasm, compile_opt_block_with_options, compile_opt_superblock_to_wasm,
    compile_opt_unit_for_host, compile_superblock_to_wasm, wasm_ctx_off,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 3;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-jit";

/// Direct internal workspace dependencies of `gndli-jit`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_lift::CRATE_NAME,
    gndli_emu::CRATE_NAME,
];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Returns the effective host SIMD capability tier name reported by `cit::simd_tier`
/// (`"scalar"`, `"simd128"`, `"avx2"`, or `"avx512"`), or `"scalar"` when `cit-runtime` is
/// disabled.
#[must_use]
pub fn host_simd_tier_name() -> &'static str {
    #[cfg(feature = "cit-runtime")]
    {
        cit::simd_tier::effective_tier().name()
    }
    #[cfg(not(feature = "cit-runtime"))]
    {
        "scalar"
    }
}

/// Audits the current process's virtual memory mappings for any simultaneous `W`+`X` (RWX) region.
///
/// Fails closed if `/proc/self/maps` cannot be read (returning a single diagnostic entry).
/// Always returns an empty vector on `wasm32` or when built with `--no-default-features`.
#[must_use]
pub fn check_no_rwx() -> Vec<String> {
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    {
        match cit::find_rwx_mappings() {
            Ok(mappings) => mappings,
            Err(err) => vec![format!("rwx audit failed: {err}")],
        }
    }
    #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
    {
        Vec::new()
    }
}
