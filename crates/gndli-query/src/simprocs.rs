// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed symbolic/concolic `SimProcedure` summaries for core C library routines.
//!
//! Encodes `memcpy`, `memmove`, `memset`, `memcmp`, `strlen`, `strcmp`, `strncmp`, `malloc`,
//! `calloc`, and `free` into single-path `SymExpr` terms (using right-folded `ITE` chains instead
//! of branching per byte) to prevent path explosion during bounded concolic execution.

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, ProgramView, align_up_saturating};
use gndli_ir::{CallTarget, EffectId, MidFunc, ValueId, bit_mask};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;
use crate::facts::normalize_callee_name;
use crate::smt::{SymArena, SymBinaryOp, SymExprId};
use crate::symbex_mem::{MemFallback, SymMem};

/// Default maximum bytes copied or zero-filled by a single `memcpy`/`memmove`/`memset`/`calloc`.
pub const DEFAULT_SIMPROC_MAX_COPY_BYTES: usize = 256;
/// Default maximum bytes scanned by a single `memcmp`/`strlen`/`strcmp`/`strncmp`.
pub const DEFAULT_SIMPROC_MAX_SCAN_BYTES: usize = 128;
/// Default synthetic heap base address for 64-bit symbolic `malloc`/`calloc`.
pub const DEFAULT_SIMPROC_HEAP_BASE: u64 = 0x5555_0000_0000;
/// Default synthetic heap base address used automatically on `<= 32`-bit pointer targets.
pub const DEFAULT_SIMPROC_HEAP_BASE_32: u64 = 0x5555_0000;
/// Default synthetic heap allocation alignment (16 bytes, ABI max-align).
pub const DEFAULT_SIMPROC_HEAP_ALIGN: u64 = 16;
/// Default synthetic heap arena size (16 MiB).
pub const DEFAULT_SIMPROC_HEAP_LIMIT: u64 = 16 * 1024 * 1024;
/// Default maximum distinct heap allocations tracked per execution path.
pub const DEFAULT_SIMPROC_MAX_ALLOCS: usize = 1_024;

/// Default bit-width for `int` comparison results (`memcmp`, `strcmp`, `strncmp`).
const C_INT_BITS: u16 = 32;
/// Default bit-width for byte elements.
const BYTE_BITS: u16 = 8;
/// Default pointer / `size_t` bit-width when not supplied by the caller.
const DEFAULT_PTR_BITS: u16 = 64;
/// Byte count passed to `SymMem` for single-byte load/store operations.
const ONE_BYTE: u32 = 1;

/// Configuration bounds governing core libc [`SimProcedure`] execution.
// PUBLIC-SDK: configurable bounds for symbolic libc procedure summaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimProcConfig {
    /// Maximum byte length handled precisely by `memcpy`, `memmove`, `memset`, and `calloc`.
    pub max_copy_bytes: usize,
    /// Maximum byte length scanned by `memcmp`, `strlen`, `strcmp`, and `strncmp`.
    pub max_scan_bytes: usize,
    /// Base guest address of the synthetic symbolic heap.
    pub heap_base: u64,
    /// Alignment (power of two, >= 1) applied to each `malloc`/`calloc` allocation.
    pub heap_align: u64,
    /// Total byte capacity of the synthetic heap arena.
    pub heap_limit: u64,
    /// Maximum live + freed heap records tracked per execution state.
    pub max_allocations: usize,
}

impl Default for SimProcConfig {
    fn default() -> Self {
        Self {
            max_copy_bytes: DEFAULT_SIMPROC_MAX_COPY_BYTES,
            max_scan_bytes: DEFAULT_SIMPROC_MAX_SCAN_BYTES,
            heap_base: DEFAULT_SIMPROC_HEAP_BASE,
            heap_align: DEFAULT_SIMPROC_HEAP_ALIGN,
            heap_limit: DEFAULT_SIMPROC_HEAP_LIMIT,
            max_allocations: DEFAULT_SIMPROC_MAX_ALLOCS,
        }
    }
}

/// Built-in core libc routine identifier.
// PUBLIC-SDK: enumerates supported built-in symbolic libc summaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimProcKind {
    /// `void *memcpy(void *dst, const void *src, size_t n)`
    Memcpy,
    /// `void *memmove(void *dst, const void *src, size_t n)`
    Memmove,
    /// `void *memset(void *dst, int c, size_t n)`
    Memset,
    /// `int memcmp(const void *a, const void *b, size_t n)`
    Memcmp,
    /// `size_t strlen(const char *s)`
    Strlen,
    /// `int strcmp(const char *a, const char *b)`
    Strcmp,
    /// `int strncmp(const char *a, const char *b, size_t n)`
    Strncmp,
    /// `void *malloc(size_t size)`
    Malloc,
    /// `void *calloc(size_t nmemb, size_t size)`
    Calloc,
    /// `void free(void *ptr)`
    Free,
}

impl SimProcKind {
    /// Canonical lowercase C symbol name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Memcpy => "memcpy",
            Self::Memmove => "memmove",
            Self::Memset => "memset",
            Self::Memcmp => "memcmp",
            Self::Strlen => "strlen",
            Self::Strcmp => "strcmp",
            Self::Strncmp => "strncmp",
            Self::Malloc => "malloc",
            Self::Calloc => "calloc",
            Self::Free => "free",
        }
    }

    /// Resolve a raw or normalized symbol name (e.g. `"memcpy@plt"`, `"__imp_strlen"`) to a kind.
    ///
    /// Fortified `__*_chk` variants (e.g. `__memcpy_chk`) are intentionally excluded so they are
    /// not silently modeled as unchecked copies ignoring the trailing destination-size argument.
    #[must_use]
    pub fn from_symbol(raw: &str) -> Option<Self> {
        if is_fortified_chk_symbol(raw) {
            return None;
        }
        let norm = normalize_callee_name(raw);
        match norm.as_str() {
            "memcpy" => Some(Self::Memcpy),
            "memmove" => Some(Self::Memmove),
            "memset" => Some(Self::Memset),
            "memcmp" => Some(Self::Memcmp),
            "strlen" => Some(Self::Strlen),
            "strcmp" => Some(Self::Strcmp),
            "strncmp" => Some(Self::Strncmp),
            "malloc" => Some(Self::Malloc),
            "calloc" => Some(Self::Calloc),
            "free" => Some(Self::Free),
            _ => None,
        }
    }
}

/// Deterministic record for one synthetic heap chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeapAllocation {
    /// Requested byte size (or `0` when unknown/symbolic).
    pub size: u64,
    /// `true` once `free(ptr)` has been invoked on this chunk.
    pub freed: bool,
}

/// Per-path synthetic bump-allocator heap state shared across `malloc`/`calloc`/`free`.
// PUBLIC-SDK: tracks per-path symbolic heap allocations for `SimProcedure` callers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimHeapState {
    next_ptr: u64,
    allocs: BTreeMap<u64, HeapAllocation>,
    #[serde(skip)]
    last_fault: Option<HeapFault>,
}

impl SimHeapState {
    /// Construct an empty heap state initialized lazily on first allocation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_ptr: 0,
            allocs: BTreeMap::new(),
            last_fault: None,
        }
    }

    /// Take the most recent fault recorded by [`Self::free`], if any.
    pub fn take_last_fault(&mut self) -> Option<HeapFault> {
        self.last_fault.take()
    }

    /// Allocate `size` bytes under `config`, returning `None` if arena limits are exceeded.
    ///
    /// Never returns `Some(0)` (when `config.heap_base == 0`, allocation starts at `heap_align`).
    pub fn allocate(&mut self, size: u64, config: &SimProcConfig) -> Option<u64> {
        if self.allocs.len() >= config.max_allocations {
            return None;
        }
        let align = config.heap_align.max(1);
        let floor = config.heap_base.max(align);
        let cur = self.next_ptr.max(floor);
        let ptr = align_up_saturating(cur, align);
        if ptr == 0 {
            return None;
        }
        let span = align_up_saturating(size.max(1), align);
        let end = ptr.checked_add(span)?;
        let limit_end = config.heap_base.checked_add(config.heap_limit)?;
        if end > limit_end {
            return None;
        }
        self.next_ptr = end;
        let _prev = self
            .allocs
            .insert(ptr, HeapAllocation { size, freed: false });
        Some(ptr)
    }

    /// Mark `ptr` as freed, returning any detected double-free or invalid-free fault.
    pub fn free(&mut self, ptr: u64) -> Option<HeapFault> {
        if ptr == 0 {
            return None;
        }
        let fault = match self.allocs.get_mut(&ptr) {
            Some(entry) if entry.freed => Some(HeapFault::DoubleFree { ptr }),
            Some(entry) => {
                entry.freed = true;
                None
            }
            None => Some(HeapFault::InvalidFree { ptr }),
        };
        if fault.is_some() {
            self.last_fault = fault;
        }
        fault
    }

    /// Inspect an allocation record by base address.
    #[must_use]
    pub fn get(&self, ptr: u64) -> Option<HeapAllocation> {
        self.allocs.get(&ptr).copied()
    }

    /// Number of allocations recorded on this path.
    #[must_use]
    pub fn len(&self) -> usize {
        self.allocs.len()
    }

    /// Return `true` when zero allocations have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.allocs.is_empty()
    }
}

/// Heap misuse detected during a symbolic `free` call.
// PUBLIC-SDK: surfaced by `SimProcOutcome` when `free` observes an invalid or repeated pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeapFault {
    /// `free(ptr)` called on an already-freed synthetic allocation.
    DoubleFree {
        /// Pointer address passed to `free`.
        ptr: u64,
    },
    /// `free(ptr)` called on a non-null pointer never returned by `malloc`/`calloc`.
    InvalidFree {
        /// Pointer address passed to `free`.
        ptr: u64,
    },
}

/// Result produced by executing one [`SimProcedure`].
// PUBLIC-SDK: returned by `SimProcedure::apply` and `SimProcRegistry::apply_by_name`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimProcOutcome {
    /// Optional return value expression (resized by the caller to match the call's return width).
    pub return_val: Option<SymExprId>,
    /// `true` when the summary modeled the call without over-approximation or truncation.
    pub complete: bool,
    /// Short deterministic diagnostic label describing what occurred.
    pub summary: String,
    /// Optional heap fault detected during `free`.
    pub heap_fault: Option<HeapFault>,
}

/// Mutable symbolic state supplied to [`SimProcedure::apply`].
// PUBLIC-SDK: execution context passed into custom or built-in `SimProcedure` implementations.
pub struct SimProcContext<'a> {
    /// Symbolic expression arena.
    pub arena: &'a mut SymArena,
    /// Byte-accurate symbolic memory of the active path.
    pub mem: &'a mut SymMem,
    /// Synthetic heap allocator state of the active path.
    pub heap: &'a mut SimHeapState,
    /// Active path constraints (procedures may append constraints without branching).
    pub path_condition: &'a mut Vec<SymExprId>,
    /// Default data address space (`RAM`).
    pub space: AddressSpaceId,
    /// Optional static binary view for read-only fallback reads.
    pub view: Option<&'a ProgramView>,
    pub(crate) fallback: Option<&'a dyn MemFallback>,
    /// Evaluated symbolic call arguments.
    pub args: &'a [SymExprId],
    /// Expected return register bit-width (defaults to `64`).
    pub ret_bits: u16,
    /// Active bounds configuration.
    pub config: &'a SimProcConfig,
    /// Monotonic counter for allocating fresh symbolic byte/return names.
    pub fresh: &'a mut u32,
}

impl<'a> SimProcContext<'a> {
    /// Construct a standalone [`SimProcContext`] for direct invocation in callers or tests.
    // PUBLIC-SDK: constructs a `SimProcContext` without exposing internal `MemFallback`.
    #[must_use]
    pub fn standalone(parts: StandaloneSimProcParts<'a>) -> Self {
        Self {
            arena: parts.arena,
            mem: parts.mem,
            heap: parts.heap,
            path_condition: parts.path_condition,
            space: parts.space,
            view: parts.view,
            fallback: None,
            args: parts.args,
            ret_bits: parts.ret_bits.max(1),
            config: parts.config,
            fresh: parts.fresh,
        }
    }

    fn fresh_var(&mut self, prefix: &str, bits: u16) -> Result<SymExprId, QueryError> {
        let name = format!("simproc_{prefix}_{}", *self.fresh);
        *self.fresh = self.fresh.saturating_add(1);
        self.arena.var(name, bits)
    }

    fn load_byte(&mut self, addr: u64, tag: &str) -> Result<LoadedByte, QueryError> {
        match self.mem.load_with_fallback(
            self.arena,
            self.view,
            self.fallback,
            self.space,
            addr,
            ONE_BYTE,
        )? {
            Some(expr) => Ok(LoadedByte { expr, backed: true }),
            None => Ok(LoadedByte {
                expr: self.fresh_var(tag, BYTE_BITS)?,
                backed: false,
            }),
        }
    }
}

/// Named parameter bundle for [`SimProcContext::standalone`].
// PUBLIC-SDK: avoids positional multi-argument ambiguity when building `SimProcContext`.
pub struct StandaloneSimProcParts<'a> {
    /// Symbolic expression arena.
    pub arena: &'a mut SymArena,
    /// Symbolic memory.
    pub mem: &'a mut SymMem,
    /// Synthetic heap state.
    pub heap: &'a mut SimHeapState,
    /// Path constraint vector.
    pub path_condition: &'a mut Vec<SymExprId>,
    /// Data address space.
    pub space: AddressSpaceId,
    /// Optional read-only `ProgramView`.
    pub view: Option<&'a ProgramView>,
    /// Evaluated arguments.
    pub args: &'a [SymExprId],
    /// Return bit-width.
    pub ret_bits: u16,
    /// Configuration bounds.
    pub config: &'a SimProcConfig,
    /// Fresh variable counter.
    pub fresh: &'a mut u32,
}

#[derive(Clone, Copy)]
struct LoadedByte {
    expr: SymExprId,
    backed: bool,
}

#[derive(Clone, Copy)]
struct BytePair {
    a: SymExprId,
    b: SymExprId,
}

/// Trait implemented by symbolic/concolic function summaries.
// PUBLIC-SDK: extension point for registering custom symbolic function summaries.
pub trait SimProcedure: Send + Sync {
    /// Canonical lowercase name of this procedure (e.g. `"memcpy"`).
    fn name(&self) -> &'static str;

    /// Apply this procedure to `ctx` without splitting the symbolic execution path.
    fn apply(&self, ctx: &mut SimProcContext<'_>) -> Result<SimProcOutcome, QueryError>;
}

struct BuiltinSimProc {
    kind: SimProcKind,
}

impl SimProcedure for BuiltinSimProc {
    fn name(&self) -> &'static str {
        self.kind.as_str()
    }

    fn apply(&self, ctx: &mut SimProcContext<'_>) -> Result<SimProcOutcome, QueryError> {
        apply_builtin(self.kind, ctx)
    }
}

/// Deterministic registry mapping normalized symbol names to [`SimProcedure`] summaries.
// PUBLIC-SDK: holds active libc and custom symbolic summaries for `ConcolicEngine`.
#[derive(Clone)]
pub struct SimProcRegistry {
    config: SimProcConfig,
    procs: BTreeMap<String, Arc<dyn SimProcedure>>,
}

impl core::fmt::Debug for SimProcRegistry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SimProcRegistry")
            .field("config", &self.config)
            .field("count", &self.procs.len())
            .finish()
    }
}

impl Default for SimProcRegistry {
    fn default() -> Self {
        Self::core(SimProcConfig::default())
    }
}

impl SimProcRegistry {
    /// Construct an empty registry with `config`.
    #[must_use]
    pub fn empty(config: SimProcConfig) -> Self {
        Self {
            config,
            procs: BTreeMap::new(),
        }
    }

    /// Construct a registry pre-populated with all 10 core libc summaries.
    #[must_use]
    pub fn core(config: SimProcConfig) -> Self {
        let mut reg = Self::empty(config);
        let kinds = [
            SimProcKind::Memcpy,
            SimProcKind::Memmove,
            SimProcKind::Memset,
            SimProcKind::Memcmp,
            SimProcKind::Strlen,
            SimProcKind::Strcmp,
            SimProcKind::Strncmp,
            SimProcKind::Malloc,
            SimProcKind::Calloc,
            SimProcKind::Free,
        ];
        for kind in kinds {
            reg.register(kind.as_str(), Arc::new(BuiltinSimProc { kind }));
        }
        reg
    }

    /// Borrow the active [`SimProcConfig`].
    #[must_use]
    pub const fn config(&self) -> &SimProcConfig {
        &self.config
    }

    /// Register or replace a procedure under normalized `name`.
    pub fn register(&mut self, name: impl Into<String>, proc: Arc<dyn SimProcedure>) {
        let key = normalize_callee_name(&name.into());
        let _prev = self.procs.insert(key, proc);
    }

    /// Look up a procedure by raw or normalized symbol name.
    #[must_use]
    pub fn resolve(&self, raw_name: &str) -> Option<Arc<dyn SimProcedure>> {
        if is_fortified_chk_symbol(raw_name) {
            return None;
        }
        let key = normalize_callee_name(raw_name);
        self.procs.get(&key).cloned()
    }

    /// Resolve `raw_name` and execute it if registered, returning `Ok(None)` otherwise.
    pub fn apply_by_name(
        &self,
        raw_name: &str,
        ctx: &mut SimProcContext<'_>,
    ) -> Result<Option<SimProcOutcome>, QueryError> {
        let Some(proc) = self.resolve(raw_name) else {
            return Ok(None);
        };
        Ok(Some(proc.apply(ctx)?))
    }
}

fn is_fortified_chk_symbol(raw: &str) -> bool {
    let mut s = raw.trim();
    if let Some(before_at) = s.split('@').next() {
        s = before_at;
    }
    for prefix in ["plt.sec.", "plt.", "imp.", "j_", "__imp_"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    s.starts_with("__") && s.ends_with("_chk")
}

/// Apply one built-in [`SimProcKind`] directly without going through a registry.
// PUBLIC-SDK: direct invocation helper for core libc symbolic summaries.
pub fn apply_builtin(
    kind: SimProcKind,
    ctx: &mut SimProcContext<'_>,
) -> Result<SimProcOutcome, QueryError> {
    match kind {
        SimProcKind::Memcpy => sim_copy(ctx, "memcpy"),
        SimProcKind::Memmove => sim_copy(ctx, "memmove"),
        SimProcKind::Memset => sim_memset(ctx),
        SimProcKind::Memcmp => sim_memcmp(ctx),
        SimProcKind::Strlen => sim_strlen(ctx),
        SimProcKind::Strcmp => sim_strcmp(ctx, false),
        SimProcKind::Strncmp => sim_strcmp(ctx, true),
        SimProcKind::Malloc => sim_malloc(ctx),
        SimProcKind::Calloc => sim_calloc(ctx),
        SimProcKind::Free => sim_free(ctx),
    }
}

fn sim_copy(ctx: &mut SimProcContext<'_>, label: &str) -> Result<SimProcOutcome, QueryError> {
    let (Some(&dst_expr), Some(&src_expr), Some(&len_expr)) =
        (ctx.args.first(), ctx.args.get(1), ctx.args.get(2))
    else {
        return missing_args(ctx, label, 3);
    };
    let (Some((_, dst_u)), Some((_, src_u)), Some((_, len_u))) = (
        ctx.arena.as_const(dst_expr),
        ctx.arena.as_const(src_expr),
        ctx.arena.as_const(len_expr),
    ) else {
        return Ok(SimProcOutcome {
            return_val: Some(dst_expr),
            complete: false,
            summary: format!("{label}: symbolic pointer or length"),
            heap_fault: None,
        });
    };
    if len_u > ctx.config.max_copy_bytes as u128 {
        return Ok(SimProcOutcome {
            return_val: Some(dst_expr),
            complete: false,
            summary: format!(
                "{label}: length {len_u} exceeds max_copy_bytes {}",
                ctx.config.max_copy_bytes
            ),
            heap_fault: None,
        });
    }
    let len = len_u as usize;
    let dst = dst_u as u64;
    let src = src_u as u64;
    let mut staged = Vec::with_capacity(len);
    let mut complete = true;
    for i in 0..len {
        let Some(s_addr) = src.checked_add(i as u64) else {
            complete = false;
            break;
        };
        let b = ctx.load_byte(s_addr, label)?;
        if !b.backed {
            complete = false;
        }
        staged.push(b.expr);
    }
    for (i, byte_expr) in staged.into_iter().enumerate() {
        let Some(d_addr) = dst.checked_add(i as u64) else {
            complete = false;
            break;
        };
        ctx.mem
            .store(ctx.arena, ctx.space, d_addr, ONE_BYTE, byte_expr)?;
    }
    Ok(SimProcOutcome {
        return_val: Some(dst_expr),
        complete,
        summary: format!("{label}({dst:#x}, {src:#x}, {len})"),
        heap_fault: None,
    })
}

fn sim_memset(ctx: &mut SimProcContext<'_>) -> Result<SimProcOutcome, QueryError> {
    let (Some(&dst_expr), Some(&val_expr), Some(&len_expr)) =
        (ctx.args.first(), ctx.args.get(1), ctx.args.get(2))
    else {
        return missing_args(ctx, "memset", 3);
    };
    let (Some((_, dst_u)), Some((_, len_u))) =
        (ctx.arena.as_const(dst_expr), ctx.arena.as_const(len_expr))
    else {
        return Ok(SimProcOutcome {
            return_val: Some(dst_expr),
            complete: false,
            summary: "memset: symbolic destination or length".to_string(),
            heap_fault: None,
        });
    };
    if len_u > ctx.config.max_copy_bytes as u128 {
        return Ok(SimProcOutcome {
            return_val: Some(dst_expr),
            complete: false,
            summary: format!(
                "memset: length {len_u} exceeds max_copy_bytes {}",
                ctx.config.max_copy_bytes
            ),
            heap_fault: None,
        });
    }
    let byte_val = ctx.arena.extract(0, BYTE_BITS, val_expr)?;
    let dst = dst_u as u64;
    let len = len_u as usize;
    let mut complete = true;
    for i in 0..len {
        let Some(d_addr) = dst.checked_add(i as u64) else {
            complete = false;
            break;
        };
        ctx.mem
            .store(ctx.arena, ctx.space, d_addr, ONE_BYTE, byte_val)?;
    }
    Ok(SimProcOutcome {
        return_val: Some(dst_expr),
        complete,
        summary: format!("memset({dst:#x}, _, {len})"),
        heap_fault: None,
    })
}

fn sim_memcmp(ctx: &mut SimProcContext<'_>) -> Result<SimProcOutcome, QueryError> {
    let (Some(&a_expr), Some(&b_expr), Some(&len_expr)) =
        (ctx.args.first(), ctx.args.get(1), ctx.args.get(2))
    else {
        return missing_args(ctx, "memcmp", 3);
    };
    let (Some((_, a_u)), Some((_, b_u)), Some((_, len_u))) = (
        ctx.arena.as_const(a_expr),
        ctx.arena.as_const(b_expr),
        ctx.arena.as_const(len_expr),
    ) else {
        let fresh = ctx.fresh_var("memcmp", C_INT_BITS)?;
        return Ok(SimProcOutcome {
            return_val: Some(fresh),
            complete: false,
            summary: "memcmp: symbolic pointer or length".to_string(),
            heap_fault: None,
        });
    };
    let limit = ctx.config.max_scan_bytes;
    let truncated = len_u > limit as u128;
    let count = (len_u.min(limit as u128)) as usize;
    let a = a_u as u64;
    let b = b_u as u64;
    let mut pairs = Vec::with_capacity(count);
    let mut wrapped = false;
    let mut complete = !truncated;
    for i in 0..count {
        let (Some(aa), Some(ba)) = (a.checked_add(i as u64), b.checked_add(i as u64)) else {
            wrapped = true;
            complete = false;
            break;
        };
        let ba_sym = ctx.load_byte(aa, "memcmp_a")?;
        let bb_sym = ctx.load_byte(ba, "memcmp_b")?;
        if !ba_sym.backed || !bb_sym.backed {
            complete = false;
        }
        pairs.push(BytePair {
            a: ba_sym.expr,
            b: bb_sym.expr,
        });
    }
    let mut acc = if truncated || wrapped {
        ctx.fresh_var("memcmp_tail", C_INT_BITS)?
    } else {
        ctx.arena.bv_const(C_INT_BITS, 0)?
    };
    for pair in pairs.into_iter().rev() {
        let eq = ctx.arena.binary(SymBinaryOp::Eq, pair.a, pair.b)?;
        let aw = ctx.arena.zext(C_INT_BITS, pair.a)?;
        let bw = ctx.arena.zext(C_INT_BITS, pair.b)?;
        let diff = ctx.arena.binary(SymBinaryOp::Sub, aw, bw)?;
        acc = ctx.arena.ite(eq, acc, diff)?;
    }
    Ok(SimProcOutcome {
        return_val: Some(acc),
        complete,
        summary: format!("memcmp({a:#x}, {b:#x}, {count})"),
        heap_fault: None,
    })
}

fn sim_strlen(ctx: &mut SimProcContext<'_>) -> Result<SimProcOutcome, QueryError> {
    let Some(&s_expr) = ctx.args.first() else {
        return missing_args(ctx, "strlen", 1);
    };
    let ret_bits = ctx.ret_bits.max(C_INT_BITS);
    let Some((_, s_u)) = ctx.arena.as_const(s_expr) else {
        let fresh = ctx.fresh_var("strlen", ret_bits)?;
        return Ok(SimProcOutcome {
            return_val: Some(fresh),
            complete: false,
            summary: "strlen: symbolic pointer".to_string(),
            heap_fault: None,
        });
    };
    let s = s_u as u64;
    let limit = ctx.config.max_scan_bytes;
    let mut bytes = Vec::new();
    let mut saw_concrete_nul = false;
    let mut wrapped = false;
    let mut complete = true;
    for i in 0..limit {
        let Some(addr) = s.checked_add(i as u64) else {
            wrapped = true;
            complete = false;
            break;
        };
        let b = ctx.load_byte(addr, "strlen")?;
        if !b.backed {
            complete = false;
        }
        if ctx.arena.as_const(b.expr).is_some_and(|(_, v)| v == 0) {
            saw_concrete_nul = true;
            break;
        }
        bytes.push(b.expr);
    }
    let zero_byte = ctx.arena.bv_const(BYTE_BITS, 0)?;
    let scanned_len = bytes.len() as u128;
    let mut acc = if saw_concrete_nul {
        ctx.arena.bv_const(ret_bits, scanned_len)?
    } else {
        complete = false;
        let tail = ctx.fresh_var("strlen_tail", ret_bits)?;
        if !wrapped && scanned_len <= bit_mask(ret_bits) {
            let min_c = ctx.arena.bv_const(ret_bits, scanned_len)?;
            let ge = ctx.arena.binary(SymBinaryOp::UGe, tail, min_c)?;
            ctx.path_condition.push(ge);
        }
        tail
    };
    for (i, bi) in bytes.into_iter().enumerate().rev() {
        let is_nul = ctx.arena.binary(SymBinaryOp::Eq, bi, zero_byte)?;
        let idx_c = ctx.arena.bv_const(ret_bits, i as u128)?;
        acc = ctx.arena.ite(is_nul, idx_c, acc)?;
    }
    Ok(SimProcOutcome {
        return_val: Some(acc),
        complete,
        summary: format!("strlen({s:#x})"),
        heap_fault: None,
    })
}

fn sim_strcmp(ctx: &mut SimProcContext<'_>, bounded: bool) -> Result<SimProcOutcome, QueryError> {
    let label = if bounded { "strncmp" } else { "strcmp" };
    let need = if bounded { 3 } else { 2 };
    let (Some(&a_expr), Some(&b_expr)) = (ctx.args.first(), ctx.args.get(1)) else {
        return missing_args(ctx, label, need);
    };
    let (Some((_, a_u)), Some((_, b_u))) = (ctx.arena.as_const(a_expr), ctx.arena.as_const(b_expr))
    else {
        let fresh = ctx.fresh_var(label, C_INT_BITS)?;
        return Ok(SimProcOutcome {
            return_val: Some(fresh),
            complete: false,
            summary: format!("{label}: symbolic pointer"),
            heap_fault: None,
        });
    };
    let mut limit = ctx.config.max_scan_bytes;
    let mut complete = true;
    let mut has_exact_bound = false;
    if bounded {
        let Some(&n_expr) = ctx.args.get(2) else {
            return missing_args(ctx, label, need);
        };
        let Some((_, n_u)) = ctx.arena.as_const(n_expr) else {
            let fresh = ctx.fresh_var(label, C_INT_BITS)?;
            return Ok(SimProcOutcome {
                return_val: Some(fresh),
                complete: false,
                summary: "strncmp: symbolic bound".to_string(),
                heap_fault: None,
            });
        };
        if n_u == 0 {
            let zero = ctx.arena.bv_const(C_INT_BITS, 0)?;
            return Ok(SimProcOutcome {
                return_val: Some(zero),
                complete: true,
                summary: "strncmp(_, _, 0)".to_string(),
                heap_fault: None,
            });
        }
        if n_u > limit as u128 {
            complete = false;
        } else {
            limit = n_u as usize;
            has_exact_bound = true;
        }
    }

    let a = a_u as u64;
    let b = b_u as u64;
    let mut pairs = Vec::new();
    let mut saw_concrete_term = false;
    let mut wrapped = false;
    for i in 0..limit {
        let (Some(aa), Some(ba)) = (a.checked_add(i as u64), b.checked_add(i as u64)) else {
            wrapped = true;
            complete = false;
            break;
        };
        let ba_sym = ctx.load_byte(aa, "strcmp_a")?;
        let bb_sym = ctx.load_byte(ba, "strcmp_b")?;
        if !ba_sym.backed || !bb_sym.backed {
            complete = false;
        }
        let a_const = ctx.arena.as_const(ba_sym.expr).map(|(_, v)| v);
        let b_const = ctx.arena.as_const(bb_sym.expr).map(|(_, v)| v);
        pairs.push(BytePair {
            a: ba_sym.expr,
            b: bb_sym.expr,
        });
        if let (Some(av), Some(bv)) = (a_const, b_const) {
            if av != bv || av == 0 {
                saw_concrete_term = true;
                break;
            }
        } else if a_const == Some(0) || b_const == Some(0) {
            saw_concrete_term = true;
            break;
        }
    }
    let zero_byte = ctx.arena.bv_const(BYTE_BITS, 0)?;
    let zero_int = ctx.arena.bv_const(C_INT_BITS, 0)?;
    let mut acc = if saw_concrete_term || (has_exact_bound && !wrapped) {
        zero_int
    } else {
        complete = false;
        ctx.fresh_var(&format!("{label}_tail"), C_INT_BITS)?
    };
    for pair in pairs.into_iter().rev() {
        let eq = ctx.arena.binary(SymBinaryOp::Eq, pair.a, pair.b)?;
        let aw = ctx.arena.zext(C_INT_BITS, pair.a)?;
        let bw = ctx.arena.zext(C_INT_BITS, pair.b)?;
        let diff = ctx.arena.binary(SymBinaryOp::Sub, aw, bw)?;
        let is_nul = ctx.arena.binary(SymBinaryOp::Eq, pair.a, zero_byte)?;
        let when_eq = ctx.arena.ite(is_nul, zero_int, acc)?;
        acc = ctx.arena.ite(eq, when_eq, diff)?;
    }
    Ok(SimProcOutcome {
        return_val: Some(acc),
        complete,
        summary: format!("{label}({a:#x}, {b:#x})"),
        heap_fault: None,
    })
}

fn effective_ptr_bits(ret_bits: u16) -> u16 {
    if ret_bits == 0 {
        DEFAULT_PTR_BITS
    } else {
        ret_bits.min(DEFAULT_PTR_BITS)
    }
}

fn effective_heap_config(config: &SimProcConfig, ptr_bits: u16) -> Option<SimProcConfig> {
    let mut cfg = *config;
    if ptr_bits <= C_INT_BITS && cfg.heap_base == DEFAULT_SIMPROC_HEAP_BASE {
        cfg.heap_base = DEFAULT_SIMPROC_HEAP_BASE_32;
    }
    let max_addr = bit_mask(ptr_bits) as u64;
    if cfg.heap_base >= max_addr {
        return None;
    }
    let avail = max_addr.saturating_sub(cfg.heap_base);
    cfg.heap_limit = cfg.heap_limit.min(avail);
    Some(cfg)
}

fn null_outcome(
    ctx: &mut SimProcContext<'_>,
    ptr_bits: u16,
    complete: bool,
    summary: String,
) -> Result<SimProcOutcome, QueryError> {
    Ok(SimProcOutcome {
        return_val: Some(ctx.arena.bv_const(ptr_bits, 0)?),
        complete,
        summary,
        heap_fault: None,
    })
}

fn sim_malloc(ctx: &mut SimProcContext<'_>) -> Result<SimProcOutcome, QueryError> {
    let Some(&size_expr) = ctx.args.first() else {
        return missing_args(ctx, "malloc", 1);
    };
    let ptr_bits = effective_ptr_bits(ctx.ret_bits);
    let max_size = bit_mask(ptr_bits);
    let (alloc_size, complete) = match ctx.arena.as_const(size_expr) {
        Some((_, s)) if s <= max_size => (s as u64, true),
        Some(_) => {
            return null_outcome(ctx, ptr_bits, true, "malloc: size overflow -> NULL".into());
        }
        // Symbolic size: allocate a bounded backing chunk without narrowing `path_condition`
        // so reachable `size > max_copy_bytes` paths are never silently pruned.
        None => (ctx.config.max_copy_bytes as u64, false),
    };
    let Some(heap_cfg) = effective_heap_config(ctx.config, ptr_bits) else {
        return null_outcome(
            ctx,
            ptr_bits,
            false,
            format!("malloc({alloc_size}) -> NULL (heap_base outside {ptr_bits}-bit space)"),
        );
    };
    match ctx.heap.allocate(alloc_size, &heap_cfg) {
        Some(ptr) => Ok(SimProcOutcome {
            return_val: Some(ctx.arena.bv_const(ptr_bits, u128::from(ptr))?),
            complete,
            summary: format!("malloc({alloc_size}) -> {ptr:#x}"),
            heap_fault: None,
        }),
        None => null_outcome(
            ctx,
            ptr_bits,
            false,
            format!("malloc({alloc_size}) -> NULL (heap exhausted)"),
        ),
    }
}

fn sim_calloc(ctx: &mut SimProcContext<'_>) -> Result<SimProcOutcome, QueryError> {
    let (Some(&nmemb_expr), Some(&size_expr)) = (ctx.args.first(), ctx.args.get(1)) else {
        return missing_args(ctx, "calloc", 2);
    };
    let ptr_bits = effective_ptr_bits(ctx.ret_bits);
    let max_size = bit_mask(ptr_bits);
    let (total, mut complete) = match (
        ctx.arena.as_const(nmemb_expr),
        ctx.arena.as_const(size_expr),
    ) {
        (Some((_, n)), Some((_, s))) => match n.checked_mul(s) {
            Some(v) if v <= max_size => (v as u64, true),
            _ => {
                return null_outcome(
                    ctx,
                    ptr_bits,
                    true,
                    "calloc: nmemb * size overflow -> NULL".into(),
                );
            }
        },
        _ => (ctx.config.max_copy_bytes as u64, false),
    };
    let Some(heap_cfg) = effective_heap_config(ctx.config, ptr_bits) else {
        return null_outcome(
            ctx,
            ptr_bits,
            false,
            format!("calloc({total}) -> NULL (heap_base outside {ptr_bits}-bit space)"),
        );
    };
    let Some(ptr) = ctx.heap.allocate(total, &heap_cfg) else {
        return null_outcome(
            ctx,
            ptr_bits,
            false,
            format!("calloc({total}) -> NULL (heap exhausted)"),
        );
    };
    let zero_len = total.min(ctx.config.max_copy_bytes as u64) as usize;
    if total > ctx.config.max_copy_bytes as u64 {
        complete = false;
    }
    let zero_byte = ctx.arena.bv_const(BYTE_BITS, 0)?;
    for i in 0..zero_len {
        if let Some(addr) = ptr.checked_add(i as u64) {
            ctx.mem
                .store(ctx.arena, ctx.space, addr, ONE_BYTE, zero_byte)?;
        }
    }
    let ptr_expr = ctx.arena.bv_const(ptr_bits, u128::from(ptr))?;
    Ok(SimProcOutcome {
        return_val: Some(ptr_expr),
        complete,
        summary: format!("calloc({total}) -> {ptr:#x}"),
        heap_fault: None,
    })
}

fn sim_free(ctx: &mut SimProcContext<'_>) -> Result<SimProcOutcome, QueryError> {
    let Some(&ptr_expr) = ctx.args.first() else {
        return missing_args(ctx, "free", 1);
    };
    let Some((_, ptr_u)) = ctx.arena.as_const(ptr_expr) else {
        return Ok(SimProcOutcome {
            return_val: None,
            complete: false,
            summary: "free: symbolic pointer".to_string(),
            heap_fault: None,
        });
    };
    let ptr = ptr_u as u64;
    let fault = ctx.heap.free(ptr);
    let summary = match fault {
        None => format!("free({ptr:#x})"),
        Some(HeapFault::DoubleFree { .. }) => format!("free({ptr:#x}): double free"),
        Some(HeapFault::InvalidFree { .. }) => format!("free({ptr:#x}): invalid free"),
    };
    Ok(SimProcOutcome {
        return_val: None,
        complete: fault.is_none(),
        summary,
        heap_fault: fault,
    })
}

fn missing_args(
    ctx: &mut SimProcContext<'_>,
    label: &str,
    expected: usize,
) -> Result<SimProcOutcome, QueryError> {
    let fresh = if ctx.ret_bits > 0 {
        Some(ctx.fresh_var(label, ctx.ret_bits)?)
    } else {
        None
    };
    Ok(SimProcOutcome {
        return_val: fresh,
        complete: false,
        summary: format!(
            "{label}: expected {expected} arg(s), got {}",
            ctx.args.len()
        ),
        heap_fault: None,
    })
}

/// Internal helper invoked by [`crate::symbex::ConcolicEngine`] when stepping an `EffectOp::Call`.
pub(crate) struct CallDispatchArgs<'a> {
    pub func: &'a MidFunc,
    pub eid: EffectId,
    pub target: &'a CallTarget,
    pub sym_args: Vec<SymExprId>,
    pub rets: &'a [ValueId],
    pub view: Option<&'a ProgramView>,
    pub fallback: Option<&'a dyn MemFallback>,
    pub registry: Option<&'a SimProcRegistry>,
    pub arena: &'a mut SymArena,
    pub mem: &'a mut SymMem,
    pub heap: &'a mut SimHeapState,
    pub pc: &'a mut Vec<SymExprId>,
    pub env: &'a mut gndli_core::FastMap<ValueId, SymExprId>,
    pub calls: &'a mut Vec<(Option<Address>, Vec<SymExprId>)>,
    pub complete: &'a mut bool,
    pub incomplete_reason: &'a mut Option<String>,
    pub fresh: &'a mut u32,
}

fn resolve_direct_simproc(
    view: Option<&ProgramView>,
    addr: Address,
    reg: &SimProcRegistry,
) -> Option<Arc<dyn SimProcedure>> {
    let v = view?;
    for sym in v.symbols_at(addr) {
        if let Some(proc) = reg.resolve(&sym.name) {
            return Some(proc);
        }
    }
    v.function_at(addr).and_then(|f| reg.resolve(&f.name))
}

pub(crate) fn dispatch_call_effect(d: CallDispatchArgs<'_>) -> Result<(), QueryError> {
    let direct = match d.target {
        CallTarget::Direct(a) => Some(*a),
        CallTarget::Indirect(_) => None,
    };
    if let (Some(addr), Some(reg)) = (direct, d.registry)
        && let Some(proc) = resolve_direct_simproc(d.view, addr, reg)
    {
        let ret_bits = d
            .rets
            .first()
            .and_then(|r| d.func.values.get(r.index()))
            .map_or(0, |v| v.bits);
        let space = d
            .view
            .and_then(ProgramView::default_space)
            .map_or(addr.space, |sp| sp.id);
        let mut ctx = SimProcContext {
            arena: d.arena,
            mem: d.mem,
            heap: d.heap,
            path_condition: d.pc,
            space,
            view: d.view,
            fallback: d.fallback,
            args: &d.sym_args,
            ret_bits,
            config: reg.config(),
            fresh: d.fresh,
        };
        let outcome = proc.apply(&mut ctx)?;
        d.calls.push((direct, d.sym_args));
        for (idx, &r) in d.rets.iter().enumerate() {
            let bits = d
                .func
                .values
                .get(r.index())
                .map_or(DEFAULT_PTR_BITS, |v| v.bits);
            let sym = if idx == 0 {
                if let Some(rv) = outcome.return_val {
                    if d.arena.bits(rv) < bits {
                        d.arena.zext(bits, rv)?
                    } else if d.arena.bits(rv) > bits {
                        d.arena.extract(0, bits, rv)?
                    } else {
                        rv
                    }
                } else {
                    let name = format!("callret_{}_{}_{}", d.eid.0, idx, *d.fresh);
                    *d.fresh = d.fresh.saturating_add(1);
                    d.arena.var(name, bits)?
                }
            } else {
                let name = format!("callret_{}_{}_{}", d.eid.0, idx, *d.fresh);
                *d.fresh = d.fresh.saturating_add(1);
                d.arena.var(name, bits)?
            };
            let _prev = d.env.insert(r, sym);
        }
        if !outcome.complete {
            *d.complete = false;
            *d.incomplete_reason = Some(outcome.summary);
        }
        return Ok(());
    }

    d.calls.push((direct, d.sym_args));
    for (idx, &r) in d.rets.iter().enumerate() {
        let bits = d
            .func
            .values
            .get(r.index())
            .map_or(DEFAULT_PTR_BITS, |v| v.bits);
        let name = format!("callret_{}_{}_{}", d.eid.0, idx, *d.fresh);
        *d.fresh = d.fresh.saturating_add(1);
        let sym = d.arena.var(name, bits)?;
        let _prev = d.env.insert(r, sym);
    }
    *d.complete = false;
    *d.incomplete_reason = Some("uninterpreted call".to_string());
    Ok(())
}
