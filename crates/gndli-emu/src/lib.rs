//! Layer 3 Tier-0 P-Code oracle interpreter, SoftMMU, TTD, and sanitizers.
//!
//! `gndli-emu` forbids `unsafe` code, uses strictly deterministic ordered collections
//! (`BTreeMap`/`BTreeSet`), avoids `Rc` so all snapshots are `Send + Sync`, and compiles
//! cleanly on `wasm32-unknown-unknown` (host snapshot file I/O is gated behind
//! `#[cfg(not(target_arch = "wasm32"))]`).

#![forbid(unsafe_code)]

pub mod alloc_detect;
pub mod alloc_dropin;
mod alloc_mem;
pub mod alloc_wire;
pub mod darwin_user;
pub mod elf_auxv;
pub mod elf_interp;
pub mod error;
pub mod float_ops;
mod fp_fast;
pub mod interp;
pub mod linux_abi_ext;
pub mod linux_user;
pub mod linux_user_config;
mod linux_user_errno;
mod linux_user_fd;
mod linux_user_fs;
mod linux_user_fs_open;
mod linux_user_fs_ops;
mod linux_user_helpers;
pub mod linux_user_hooks;
#[cfg(not(target_arch = "wasm32"))]
mod linux_user_hostfs;
mod linux_user_io;
pub mod linux_user_limits;
mod linux_user_mmap;
mod linux_user_net;
mod linux_user_proc;
mod linux_user_special_fds;
mod linux_user_stack;
mod linux_user_stat;
mod linux_user_syscalls;
mod linux_user_threads;
mod linux_user_tty;
pub mod linux_user_vfs;
pub mod mem;
mod overlay_a64_fp;
mod overlay_avx;
mod overlay_avx_alu;
mod overlay_avx_fp;
mod overlay_avx_gather;
mod overlay_avx_lane;
pub mod overlay_handlers;
mod overlay_riscv_fp;
mod overlay_rvv;
mod overlay_simd;
pub mod pac;
pub mod sanitizer;
pub mod sanitizer_filter;
pub mod shadow;
mod shadow_dag;
mod shadow_plane;
pub mod state;
pub mod symbiosis;
pub mod ttd;
mod unique_scratch;
pub mod user_sanitizers;
pub mod value;
pub mod vmi;
pub mod win32_user;

pub use alloc_detect::{
    AllocFamily, AllocKind, AllocOverride, AllocOverrideTable, AllocOverrideTarget, AllocScanner,
    DetectedAlloc, classify_symbol, normalize_symbol_name, parse_alloc_fn_spec,
};
pub use alloc_dropin::{
    DEFAULT_DROPIN_QUARANTINE, DEFAULT_DROPIN_QUARANTINE_BYTES, DEFAULT_DROPIN_REDZONE,
    DropInAllocator, DropInAllocatorConfig, DropInAllocatorMode, MAX_FAST_MEM_OP, POISON_FREED,
    POISON_REDZONE, POISON_UNINIT, guest_memcmp, guest_memcpy, guest_memmove, guest_memset,
    guest_strcmp, guest_strcpy, guest_strlen,
};
pub use alloc_wire::{
    AllocHookRouter, AllocPolicy, AllocWireConfig, DEFAULT_STACK_REDZONE, EmuExtras, FastMemOp,
    HookTarget, MAX_RUNTIME_PAGE_SIZE, MIN_RUNTIME_PAGE_SIZE, StackRedzoneTracker, StrippedFnHint,
    deep_detect_allocators, guest_bzero, guest_memchr, guest_strchr, guest_strncmp, guest_strncpy,
    guest_strnlen, read_call_arg, return_from_hook, validate_confined_preload_path,
    validate_preload_et_dyn,
};
pub use darwin_user::{
    DarwinExecRequest, DarwinLoadError, DarwinLoadReport, DarwinUserEnv, is_macho_image,
};
pub use elf_auxv::{AuxvPair, ElfAuxvInfo, ElfProgramHeader};
pub use elf_interp::{ElfExecRequest, ElfLoadError, ElfLoadReport};
pub use error::{EmuError, EmuExit, MemAccessFault, MemFaultKind, SanitizerKind};
pub use float_ops::{FloatEvalResult, eval_fcos, eval_float_op, eval_fscale, eval_fsin};
pub use interp::{
    DEFAULT_DECODE_CACHE_CAPACITY, DEFAULT_MAX_PCODE_OPS_PER_INSN, EmuSnapshot, Emulator,
    EmulatorConfig,
};
pub use linux_abi_ext::{ExtAbiRegs, ExtLinuxAbi, ExtSyscallResult, SyscallErrorConvention};
pub use linux_user::{
    AT_BASE, AT_CLKTCK, AT_EGID, AT_ENTRY, AT_EUID, AT_EXECFN, AT_FLAGS, AT_GID, AT_HWCAP, AT_NULL,
    AT_PAGESZ, AT_PHDR, AT_PHENT, AT_PHNUM, AT_RANDOM, AT_SECURE, AT_UID, DEFAULT_BRK_BASE,
    DEFAULT_MMAP_BASE, DEFAULT_STACK_TOP, LinuxUserEnv, set_tls_pointer,
};
pub use linux_user_config::{
    GuestInputSource, GuestOutputSink, HostFsMode, HostFsPolicy, LinuxNetMode, LinuxUserConfig,
    LinuxUserConfigError, ReaderSource, SharedInputSource, SharedOutputSink, WriterSink,
};
pub use linux_user_hooks::{
    DEFAULT_MAX_MOCK_NET_EVENTS, MockNetAction, MockNetEvent, MockSockAddr, SharedSyscallHook,
    SyscallEvent, SyscallHook, SyscallHookAction, SyscallTraceEntry,
};
pub use linux_user_limits::{
    DEFAULT_MAX_FDS, DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_MAX_PROCS, DEFAULT_MAX_VFS_BYTES,
    SECURE_DEFAULT_MAX_FDS, SECURE_DEFAULT_MAX_OUTPUT_BYTES, SECURE_DEFAULT_MAX_PROCS,
    SECURE_DEFAULT_MAX_RAM_BYTES, SECURE_DEFAULT_MAX_STEPS, SECURE_DEFAULT_MAX_VFS_BYTES,
    SECURE_DEFAULT_TIMEOUT_MS, UntrustedLimits, WASM_STEPS_PER_MS, run_emulator_with_limits,
};
pub use linux_user_proc::{is_shebang_script, parse_shebang};
pub use linux_user_vfs::{
    CowVfs, DevKind, RootfsLoadReport, VfsError, VfsTimes, load_rootfs_tar, load_rootfs_tar_path,
};
pub use mem::{
    DEFAULT_TLB_ENTRIES, DirtyLog, DirtyRestoreReport, FastReadPage, L1_ENTRIES, L1_SHIFT,
    MTE_GRANULE_SHIFT, MTE_GRANULE_SIZE, MemSnapshot, MemUndoChunk, PAGE_MASK, PAGE_SHIFT,
    PAGE_SIZE, PageData, PagePerm, PhysReadCallback, PhysWriteCallback, SharedCasResult,
    SharedDirectPage, SharedRamAttachment, SharedRamChunk, SharedRamChunkRecord,
    SharedRamDirectGuard, SharedRamEpochs, SharedRamPagePayload, SharedRamRegion,
    SharedRamRestoreBuilder, SharedRamSnapshot, SharedVaTlbHit, SoftMmu, VaAccess, VaTranslation,
    VaTranslator, WasmTlbPage, mte_ptr_tag, mte_strip_tag, mte_tag_ptr,
};
pub use overlay_handlers::{
    DefaultUserOpHandler, FidelityTracker, NondetSource, SyscallHandler, SyscallKind,
    UserOpContext, UserOpHandler, UserOpOutcome,
};
pub use pac::{
    PacAlgorithm, PacConfig, PacKey, PacKeys, PacState, add_pac, autda, autdb, auth_pac, autia,
    autib, pacda, pacdb, pacga, pacia, pacib, qarma64, strip_pac, try_eval_pac_userop, xpacd,
    xpaci,
};
pub use sanitizer::{
    AsanLite, CodeInjector, DEFAULT_ASAN_QUARANTINE_LIMIT, DEFAULT_ASAN_REDZONE,
    DEFAULT_SHADOW_STACK_DEPTH, MsanLite, MteLite, SanitizerConfig, ShadowCallStack,
};
pub use sanitizer_filter::{
    FilterSpan, SANITIZER_FILTER_BYTES, SANITIZER_FILTER_WORDS, SanitizerFastFilter, SpanEntry,
    SpanIndex,
};
pub use shadow::{
    AtomicShadowPlane, BITEXACT_PAGE_BYTES, BitExactPageSlot, LABEL_PAGE_WORDS, MAX_SHADOW_LABELS,
    ShadowLabelDag, ShadowLabelNode, ShadowPageSnapshot, ShadowPlaneSnapshot, ShadowSnapshot,
    ShadowState,
};
pub use state::{
    CpuState, DEFAULT_EXCLUSIVE_GRANULE, DEFAULT_REG_FILE_BYTES, DEFAULT_UNIQUE_FILE_BYTES,
    ExclusiveMonitor, FpConfig, FpFlags, RVV_NUM_REGS, RVV_VLENB, RegFile, RoundingMode, RvvState,
    SegBases, UndoLog, VcpuAbiState,
};
pub use symbiosis::TraceCollector;
pub use ttd::{
    DEFAULT_CHECKPOINT_INTERVAL, NondetEvent, NondetPayload, TtdCursor, TtdLog, TtdSession,
};
pub use user_sanitizers::{
    CxxEhBudget, DEFAULT_MAX_CXX_EH_DEPTH, DEFAULT_MAX_CXX_EH_STEPS, DEFAULT_MAX_CXX_EH_THROWS,
    DEFAULT_MAX_SANITIZER_FINDINGS, LeakedBlock, LsanReport, LsanScanner, Tsan4B, UbKind,
    UbsanChecker, UserSanitizerFinding, UserSanitizerKind, UserSanitizerSuite,
};
pub use value::{MAX_VALUE_BYTES, Value, sign_extend_u64, validate_width};
pub use vmi::{
    ASAN_POISON_BIT, AsanAndTaint, DEFAULT_VIOLATION_RING_CAPACITY, MAX_VIOLATION_RING_CAPACITY,
    TAINT_TAG_MASK, ViolationCode, ViolationRecord, ViolationRing, VmiBus, VmiCallback, VmiEvent,
    VmiGuestSyscall, VmiSubscriberId, VmiTopic,
};
pub use win32_user::{
    Win32ExecRequest, Win32LoadError, Win32LoadReport, Win32UserEnv, is_pe_image,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 3;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-emu";

/// Direct internal workspace dependencies of `gndli-emu`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_lift::CRATE_NAME,
];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_metadata_gndli_emu() {
        assert_eq!(CRATE_NAME, "gndli-emu");
        assert_eq!(LAYER, 3);
        assert!(!crate_version().is_empty());
        assert_eq!(DIRECT_DEPS.len(), 3);
        assert!(!gndli_core::CRATE_NAME.is_empty());
        assert!(!gndli_sleigh::CRATE_NAME.is_empty());
        assert!(!gndli_lift::CRATE_NAME.is_empty());
    }
}
