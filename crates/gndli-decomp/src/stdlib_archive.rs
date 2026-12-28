// SPDX-License-Identifier: MIT OR Apache-2.0
//! Declarative stdlib prototype archive, CRT boilerplate classifier, and SLEIGH `CALLOTHER`
//! user-op semantic tags shared across `crate::calls_fmt`, `crate::export`, and
//! `crate::lower_effects`.

use crate::ast::AstType;

/// Compact type descriptor used by the declarative [`StdlibEntry`] table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StdTy {
    /// C `void`.
    Void,
    /// C 32-bit signed integer (`int32_t` / `int`).
    Int32,
    /// C 32-bit unsigned integer (`uint32_t`).
    Uint32,
    /// C 64-bit signed integer (`int64_t`).
    Int64,
    /// C 64-bit unsigned integer (`uint64_t`).
    Uint64,
    /// Pointer-width unsigned size (`size_t`).
    Size,
    /// Pointer-width signed size (`ssize_t`).
    Ssize,
    /// Mutable C string pointer (`char *`).
    CharPtr,
    /// Immutable C string pointer (`const char *`).
    ConstCharPtr,
    /// Mutable untyped pointer (`void *`).
    VoidPtr,
    /// Immutable untyped pointer (`const void *`).
    ConstVoidPtr,
    /// IEEE-754 64-bit float (`double`).
    Double,
}

impl StdTy {
    /// Materialize this descriptor as an [`AstType`] for `ptr_bits` (`32` or `64`).
    #[must_use]
    pub fn to_ast(self, ptr_bits: u16) -> AstType {
        match self {
            Self::Void => AstType::Void,
            Self::Int32 => AstType::sint(32),
            Self::Uint32 => AstType::uint(32),
            Self::Int64 => AstType::sint(64),
            Self::Uint64 => AstType::uint(64),
            Self::Size => AstType::uint(ptr_bits),
            Self::Ssize => AstType::sint(ptr_bits),
            Self::CharPtr => AstType::c_mut_str(),
            Self::ConstCharPtr => AstType::c_str(),
            Self::VoidPtr => AstType::ptr(AstType::Void),
            Self::ConstVoidPtr => AstType::const_ptr(AstType::Void),
            Self::Double => AstType::Float { bits: 64 },
        }
    }
}

/// Declarative entry describing a standard C/POSIX library function signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StdlibEntry {
    /// Unversioned C symbol name (without `@GLIBC_*`).
    pub name: &'static str,
    /// Return type.
    pub ret: StdTy,
    /// Fixed parameter types in positional ABI order.
    pub params: &'static [StdTy],
    /// Whether the function accepts trailing variadic arguments.
    pub variadic: bool,
}

/// Built-in declarative POSIX/C11 prototype archive augmenting `calls_fmt`.
pub const STDLIB_ARCHIVE: &[StdlibEntry] = &[
    StdlibEntry {
        name: "strnlen",
        ret: StdTy::Size,
        params: &[StdTy::ConstCharPtr, StdTy::Size],
        variadic: false,
    },
    StdlibEntry {
        name: "memchr",
        ret: StdTy::VoidPtr,
        params: &[StdTy::ConstVoidPtr, StdTy::Int32, StdTy::Size],
        variadic: false,
    },
    StdlibEntry {
        name: "strchr",
        ret: StdTy::CharPtr,
        params: &[StdTy::ConstCharPtr, StdTy::Int32],
        variadic: false,
    },
    StdlibEntry {
        name: "strrchr",
        ret: StdTy::CharPtr,
        params: &[StdTy::ConstCharPtr, StdTy::Int32],
        variadic: false,
    },
    StdlibEntry {
        name: "strstr",
        ret: StdTy::CharPtr,
        params: &[StdTy::ConstCharPtr, StdTy::ConstCharPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "strdup",
        ret: StdTy::CharPtr,
        params: &[StdTy::ConstCharPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "strndup",
        ret: StdTy::CharPtr,
        params: &[StdTy::ConstCharPtr, StdTy::Size],
        variadic: false,
    },
    StdlibEntry {
        name: "strncpy",
        ret: StdTy::CharPtr,
        params: &[StdTy::CharPtr, StdTy::ConstCharPtr, StdTy::Size],
        variadic: false,
    },
    StdlibEntry {
        name: "strncat",
        ret: StdTy::CharPtr,
        params: &[StdTy::CharPtr, StdTy::ConstCharPtr, StdTy::Size],
        variadic: false,
    },
    StdlibEntry {
        name: "strcasecmp",
        ret: StdTy::Int32,
        params: &[StdTy::ConstCharPtr, StdTy::ConstCharPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "strncasecmp",
        ret: StdTy::Int32,
        params: &[StdTy::ConstCharPtr, StdTy::ConstCharPtr, StdTy::Size],
        variadic: false,
    },
    StdlibEntry {
        name: "read",
        ret: StdTy::Ssize,
        params: &[StdTy::Int32, StdTy::VoidPtr, StdTy::Size],
        variadic: false,
    },
    StdlibEntry {
        name: "write",
        ret: StdTy::Ssize,
        params: &[StdTy::Int32, StdTy::ConstVoidPtr, StdTy::Size],
        variadic: false,
    },
    StdlibEntry {
        name: "close",
        ret: StdTy::Int32,
        params: &[StdTy::Int32],
        variadic: false,
    },
    StdlibEntry {
        name: "open",
        ret: StdTy::Int32,
        params: &[StdTy::ConstCharPtr, StdTy::Int32],
        variadic: true,
    },
    StdlibEntry {
        name: "fopen",
        ret: StdTy::VoidPtr,
        params: &[StdTy::ConstCharPtr, StdTy::ConstCharPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "fclose",
        ret: StdTy::Int32,
        params: &[StdTy::VoidPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "fread",
        ret: StdTy::Size,
        params: &[StdTy::VoidPtr, StdTy::Size, StdTy::Size, StdTy::VoidPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "fwrite",
        ret: StdTy::Size,
        params: &[
            StdTy::ConstVoidPtr,
            StdTy::Size,
            StdTy::Size,
            StdTy::VoidPtr,
        ],
        variadic: false,
    },
    StdlibEntry {
        name: "fflush",
        ret: StdTy::Int32,
        params: &[StdTy::VoidPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "getenv",
        ret: StdTy::CharPtr,
        params: &[StdTy::ConstCharPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "strtod",
        ret: StdTy::Double,
        params: &[StdTy::ConstCharPtr, StdTy::VoidPtr],
        variadic: false,
    },
    StdlibEntry {
        name: "qsort",
        ret: StdTy::Void,
        params: &[
            StdTy::VoidPtr,
            StdTy::Size,
            StdTy::Size,
            StdTy::ConstVoidPtr,
        ],
        variadic: false,
    },
];

/// Look up an unversioned libc/POSIX function in [`STDLIB_ARCHIVE`].
#[must_use]
pub fn lookup_stdlib_entry(name: &str) -> Option<&'static StdlibEntry> {
    let base = name.split('@').next().unwrap_or(name);
    STDLIB_ARCHIVE.iter().find(|e| e.name == base)
}

/// Classification of compiler/CRT boilerplate symbols exempt from user-function export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrtBoilerplateKind {
    /// Entry/init/fini startup wrapper (`_start`, `_init`, `_fini`, `__libc_start_main`).
    Startup,
    /// Dynamic linker / transactional memory / weak-symbol hook (`register_tm_clones`, etc.).
    RuntimeHook,
    /// Unwind/stack-protector/mitigation thunk (`__stack_chk_fail`, `__x86_return_thunk`, etc.).
    MitigationOrUnwind,
}

/// Classify a compiler/CRT boilerplate symbol name, returning `None` for normal functions.
#[must_use]
pub fn classify_crt_boilerplate(name: &str) -> Option<CrtBoilerplateKind> {
    let base = name.split('@').next().unwrap_or(name);
    match base {
        "_start" | "_init" | "_fini" | "__libc_start_main" | "__libc_csu_init"
        | "__libc_csu_fini" | "_Exit" => Some(CrtBoilerplateKind::Startup),
        "register_tm_clones"
        | "deregister_tm_clones"
        | "__do_global_dtors_aux"
        | "frame_dummy"
        | "call_weak_fn"
        | "_dl_relocate_static_pie"
        | "__gmon_start__"
        | "__cxa_finalize"
        | "__cxa_atexit"
        | "atexit" => Some(CrtBoilerplateKind::RuntimeHook),
        "__stack_chk_fail"
        | "__aeabi_unwind_cpp_pr0"
        | "__aeabi_unwind_cpp_pr1"
        | "__x86_return_thunk" => Some(CrtBoilerplateKind::MitigationOrUnwind),
        _ => None,
    }
}

/// Declarative semantic tag for SLEIGH `CALLOTHER` architectural user-ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserOpSemantic {
    /// Benign architectural hint/prefix that carries no value-level effect (`LOCK`, `endbr64`).
    BenignHint,
    /// Memory fence or pipeline serialization barrier (`mfence`, `dmb`, `dsb`, `isb`, `fence`).
    MemoryBarrier,
    /// Non-returning trap or undefined instruction.
    Trap,
    /// Unclassified architectural user-op emitted as `intrinsic_<name>(...)`.
    Opaque,
}

/// Classify a SLEIGH `CALLOTHER` user-op name into its [`UserOpSemantic`] category.
#[must_use]
pub fn classify_user_op(op_name: &str) -> UserOpSemantic {
    match op_name {
        "LOCK" | "UNLOCK" | "endbr32" | "endbr64" | "setISAMode" | "hintPreloadData" | "Hint"
        | "nop" => UserOpSemantic::BenignHint,
        "mfence"
        | "lfence"
        | "sfence"
        | "fence"
        | "DataMemoryBarrier"
        | "DataSynchronizationBarrier"
        | "InstructionSynchronizationBarrier" => UserOpSemantic::MemoryBarrier,
        "swi" | "trap" | "halt" => UserOpSemantic::Trap,
        _ => UserOpSemantic::Opaque,
    }
}

/// Return the exact portable `static inline` C11 definition for a well-known statically linked
/// compiler-rt / libgcc integer division helper (e.g. ARM EABI `__aeabi_uidiv`, whose assembly
/// uses a computed `add pc, pc, ...` jump table).
///
/// Note: `__aeabi_uidivmod` / `__aeabi_idivmod` return only the 32-bit quotient in `r0` (not the
/// ARM EABI `(r0=q, r1=r)` pair), matching `gndli-decomp`'s single-return model and `calls_fmt`.
#[must_use]
pub(crate) fn format_c_compiler_rt_shim(name: &str) -> Option<String> {
    // Use a branch-free-of-`/` binary restoring loop so soft-div targets (e.g. ARMv7 without
    // hardware `udiv`) never lower `a / b` back into a self-recursive `__aeabi_uidiv` call.
    const ULOOP: &str = "uint32_t q=0U,r=0U;for(int i=31;i>=0;--i){r=(r<<1)|((ua>>i)&1U);if(r>=ub){r-=ub;q|=(1U<<i);}}";
    match name {
        "__aeabi_uidiv" | "__aeabi_uidivmod" | "__udivsi3" => Some(format!(
            "static inline uint32_t {name}(uint32_t ua, uint32_t ub) {{ if (!ub) return 0U; {ULOOP} return q; }}"
        )),
        "__umodsi3" => Some(format!(
            "static inline uint32_t {name}(uint32_t ua, uint32_t ub) {{ if (!ub) return 0U; {ULOOP} return r; }}"
        )),
        "__aeabi_idiv" | "__aeabi_idivmod" | "__divsi3" => Some(format!(
            "static inline int32_t {name}(int32_t a, int32_t b) {{ if (!b) return 0; if (a==(-2147483647-1)&&b==-1) return a; uint32_t ua=a<0?0U-(uint32_t)a:(uint32_t)a,ub=b<0?0U-(uint32_t)b:(uint32_t)b; {ULOOP} return (a<0)!=(b<0)?(int32_t)(0U-q):(int32_t)q; }}"
        )),
        "__modsi3" => Some(format!(
            "static inline int32_t {name}(int32_t a, int32_t b) {{ if (!b||(a==(-2147483647-1)&&b==-1)) return 0; uint32_t ua=a<0?0U-(uint32_t)a:(uint32_t)a,ub=b<0?0U-(uint32_t)b:(uint32_t)b; {ULOOP} return a<0?(int32_t)(0U-r):(int32_t)r; }}"
        )),
        _ => None,
    }
}

/// Return the Rust function body `{ ... }` for a portable compiler-rt integer division helper
/// (using `_a1` / `_a2` parameter names matching `export_rs`).
#[must_use]
pub(crate) fn rs_compiler_rt_shim_body(name: &str) -> Option<&'static str> {
    match name {
        "__aeabi_uidiv" | "__aeabi_uidivmod" | "__udivsi3" => {
            Some("{ if _a2 == 0 { 0 } else { _a1 / _a2 } }")
        }
        "__umodsi3" => Some("{ if _a2 == 0 { 0 } else { _a1 % _a2 } }"),
        "__aeabi_idiv" | "__aeabi_idivmod" | "__divsi3" => {
            Some("{ if _a2 == 0 { 0 } else { _a1.wrapping_div(_a2) } }")
        }
        "__modsi3" => Some("{ if _a2 == 0 { 0 } else { _a1.wrapping_rem(_a2) } }"),
        _ => None,
    }
}
