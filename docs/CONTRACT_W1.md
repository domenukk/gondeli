# §7.1 Wave 1 Contract Freeze (`gndli-core`, `gndli-sleigh`, `gndli-lift`)

This document defines the canonical types, traits, and invariants that Wave 1 implements and Wave 2–5 crates build against. Breaking changes after Wave 1 freeze require a numbered ADR update.

## 1. Cross-Cutting Invariants

1. **Deterministic & side-effect-free core:** Given identical inputs (bytes, `IsaSpec` digest, `ContextState`), decoding, lifting, and `ProgramDB` revision hashing must produce byte-identical outputs across host OSes, CPUs, and `wasm32`.
2. **Explicit address spaces:** Raw `u64` offsets are never treated as globally unique without an `AddressSpaceId` (e.g., `ram`, `register`, `unique`, `const`, `stack`, Harvard `code`/`data`, or per-chip MMIO/trust-domain spaces).
3. **No silent error loss:** Every fallible boundary returns a typed `Result<T, E>` implementing `core::fmt::Display` and `core::error::Error`.
4. **`wasm32-unknown-unknown` portability:** `gndli-core`, `gndli-sleigh`, and `gndli-ir` must remain unconditionally compilable on `wasm32-unknown-unknown`. Because `gndli-ir` depends on `gndli-lift` (which depends on `gndli-loader`), any host-only I/O or persistence in `gndli-loader` / `gndli-lift` must be gated behind `#[cfg(not(target_arch = "wasm32"))]` or an optional Cargo feature.
5. **Single Source of Truth (SSOT):** All persistent analysis artifacts (segments, symbols, types, functions, provenance, annotations) reside in `gndli-core::ProgramDb` behind transactional revisions. Downstream caches (lifted P-Code, SSA, decompilation) are keyed by content/revision digests and may always be dropped and recomputed.

---

## 2. `gndli-core` (Layer 0)

### 2.1 Fundamental Identifiers & Addressing

```rust
/// Opaque index identifying an address space within a program or ISA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AddressSpaceId(pub u16);

/// Semantic classification of an address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressSpaceKind {
    Ram,
    Register,
    Unique,
    Constant,
    Stack,
    Overlay,
    Other,
}

/// Qualified address: `(space, byte_offset)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Address {
    pub space: AddressSpaceId,
    pub offset: u64,
}

/// Half-open address range `[start, end)` within a single `AddressSpaceId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AddrRange {
    pub space: AddressSpaceId,
    pub start: u64,
    pub end: u64, // Invariant: start <= end
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Endianness {
    Little,
    Big,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArchId {
    X86,
    X86_64,
    Arm,
    Thumb,
    Aarch64,
    Riscv32,
    Riscv64,
    Custom(u32),
}

/// A contiguous typed-size storage location in any address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Varnode {
    pub space: AddressSpaceId,
    pub offset: u64,
    pub size: u32, // Invariant: size > 0 (in bytes)
}
```

### 2.2 Entity IDs, Revisions & Provenance

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FuncId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u64);

/// Monotonic WAL revision plus 256-bit state digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RevisionId {
    pub seq: u64,
    pub digest: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProvenanceKind {
    Loader,
    Disassembler,
    StaticAnalysis,
    DynamicTrace,
    SignatureMatch,
    User,
    Agent,
}

/// Normalized confidence score in basis points (`0..=10_000`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Confidence(pub u16);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub kind: ProvenanceKind,
    pub confidence: Confidence,
    pub revision: u64,
    pub source_note: String,
}
```

### 2.3 Transactional `ProgramDb` Contract

- `ProgramDb` exposes read views at an immutable `RevisionId` and transactional mutations via a `ProgramTx` handle (`commit(self) -> Result<RevisionId, ProgramError>`, `rollback(self)` or `Drop` auto-rollback).
- Every committed transaction appends a framed, checksummed (CRC32C or BLAKE3) record to the WAL before returning the new `RevisionId`.
- `Segment` records carry `AddrRange`, permissions (`READ | WRITE | EXECUTE`), optional `file_offset`, `initialized_len`, and raw byte backing. Uninitialized (`.bss`) reads return zeros only when explicitly marked zero-filled; unmapped reads return `ProgramError::Unmapped(Address)`.
- `Type` definitions live in a content-indexed interner supporting `Void`, `Bool`, `Int { bits, signed }`, `Float { bits }`, `Pointer { pointee, size }`, `Array { elem, len }`, `Struct`, `Union`, `Enum`, `FuncProto`, and `Typedef`. Self-referential structs MUST resolve through `TypeId` indirection (never infinite recursion or synthetic `void *` collapse).
- **Invariant:** No entity deletion may leave a dangling `SymbolId` / `TypeId` / `FuncId` inside a committed revision.

---

## 3. `gndli-sleigh` (Layer 1)

### 3.1 P-Code Representation

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UserOpId(pub u32);

/// Canonical P-Code opcode set (clean-room enumeration matching standard P-Code semantics;
/// analysis-only SSA/type opcodes such as `MultiEqual`, `Indirect`, `Cast`, `PtrAdd`, `PtrSub`,
/// `CpoolRef`, and `New` live in `gndli-ir` rather than `gndli-sleigh`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PcodeOp {
    Copy, Load, Store,
    Branch, CBranch, BranchInd,
    Call, CallInd, CallOther, Return,
    IntEqual, IntNotEqual, IntSLess, IntSLessEqual, IntLess, IntLessEqual,
    IntZExt, IntSExt, IntAdd, IntSub, IntCarry, IntSCarry, IntSBorrow,
    Int2Comp, IntNegate, IntXor, IntAnd, IntOr,
    IntLeft, IntRight, IntSRight, IntMult, IntDiv, IntSDiv, IntRem, IntSRem,
    BoolNegate, BoolXor, BoolAnd, BoolOr,
    FloatEqual, FloatNotEqual, FloatLess, FloatLessEqual, FloatNaN,
    FloatAdd, FloatDiv, FloatMult, FloatSub, FloatNeg, FloatAbs, FloatSqrt,
    FloatInt2Float, FloatFloat2Float, FloatTrunc, FloatCeil, FloatFloor, FloatRound,
    Piece, SubPiece, Insert, ZPull, SPull,
    PopCount, LzCount,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PcodeInst {
    pub op: PcodeOp,
    pub output: Option<Varnode>,
    pub inputs: Vec<Varnode>, // Bounded; typically 1..=3 (or 1+N for CallOther)
    /// For `Load`/`Store`, explicit address space referenced by `inputs[0]`.
    pub target_space: Option<AddressSpaceId>,
    /// For `CallOther`, resolved user-defined operation identifier.
    pub user_op: Option<UserOpId>,
}
```

### 3.2 Decoding & Context State

```rust
/// Compact ISA decoder mode state (e.g., ARM `TMode`, x86 `longMode`/`addrsize`/`opsize`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ContextState {
    pub words: [u32; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedInst {
    pub addr: Address,
    pub len: u8, // Invariant: 1..=16 (or ISA max)
    pub mnemonic: String,
    pub operands_text: String,
    pub ops: Vec<PcodeInst>,
    pub delay_slot_bytes: u8,
    pub next_context: ContextState,
    /// Non-fall-through context commits emitted by `globalset(target, field)` as `(target, mask, value)`.
    pub context_commits: Vec<(Address, ContextState, ContextState)>,
}
```

- `Decoder::decode(&self, addr: Address, bytes: &[u8], ctx: ContextState) -> Result<DecodedInst, SleighError>` must be pure, thread-safe (`Send + Sync`), and deterministic.
- `Decoder::spec_digest(&self) -> [u8; 32]` uniquely identifies the compiled SLEIGH specification plus any attached `SystemOverlaySpec`.
- **Invariants:**
  - `unique` temporary offsets are strictly disjoint from architectural `register` offsets and scoped to a single `DecodedInst` (never live across guest instruction boundaries) for all Wave 1 ISAs; future VLIW targets with `unique_mask != 0` (e.g., `crossbuild`) may relax lifetime to a single instruction packet.
  - For relative intra-instruction P-Code `Branch`/`CBranch` targeting `AddressSpaceKind::Constant`, the raw `const` offset is a signed delta (e.g., negative back-edges for `REP` prefixes) and the **resolved target index** (`op_idx as isize + signed_offset`) must stay within `0..=ops.len()` (where `ops.len()` represents exiting to the next guest instruction).
  - Every `Load`/`Store` sets `target_space` explicitly (never relying on an implicit default space). In spaces with `wordsize > 1` (e.g., RISC-V `csreg`), `Load`/`Store` addresses are word-indexed and must be multiplied by `wordsize` when translating to flat byte offsets.

### 3.3 `SystemOverlaySpec` & Honest Fidelity Tags

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionFidelity {
    Architectural, // Exact hardware/ISA manual behavior
    Behavioral,    // Functional contract modeled; microarchitectural side effects omitted
    Stubbed,       // Deterministic placeholder (e.g., fixed value or no-op); logged
    Unmodeled,     // Traps / raises deterministic UnmodeledOp error
}
```

- Every `CALLOTHER` userop, privileged sysreg/CSR, trap, and cache/barrier instruction used by `gndli-emu` / `gndli-system` MUST be declared in a `SystemOverlaySpec` entry with an explicit `ExecutionFidelity` tag. Unregistered `CALLOTHER` ops default to `ExecutionFidelity::Unmodeled` (never silently ignored).

---

## 4. `gndli-lift` (Layer 1)

### 4.1 Lifted Instructions & Content-Addressed Cache

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LiftKey {
    pub spec_digest: [u8; 32],
    pub addr: Address,
    pub context: ContextState,
    pub bytes_len: u8,
    pub bytes_hash: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiftedInst {
    pub key: LiftKey,
    pub decoded: DecodedInst,
}
```

- `LiftCache` maps `LiftKey -> LiftedInst` (or whole `BasicBlock`). Because `LiftKey` embeds `spec_digest`, `addr`, `context`, and `bytes_hash`, self-modifying code (SMC) and spec upgrades invalidate automatically on lookup without stale hits (implementations may use a two-level lookup `(spec_digest, addr, context) -> (bytes_len, bytes_hash, DecodedInst)` so `bytes_len` is verified against live memory before accepting a hit).
- On `wasm32`, `LiftCache` uses an in-memory bounded LRU implementation; on host targets, a persistent store may back the same trait behind `#[cfg(not(target_arch = "wasm32"))]`.

### 4.2 Basic Blocks & CFG Recovery

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CfgEdgeKind {
    Fallthrough,
    Branch,
    CondTrue,
    CondFalse,
    Call,
    CallFallthrough,
    Return,
    Indirect,
    Exception,
    Trap,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CfgEdge {
    pub kind: CfgEdgeKind,
    pub target: Option<Address>, // None for unresolved indirect control flow
    pub target_context: Option<ContextState>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BasicBlock {
    pub id: BlockId,
    pub range: AddrRange,
    pub insts: Vec<LiftedInst>,
    pub edges: Vec<CfgEdge>,
}
```

- **Invariants:**
  - Instructions within a `BasicBlock` are strictly contiguous and non-overlapping, except when representing an explicit delay slot (documented in `DecodedInst::delay_slot_bytes`).
  - Only the final instruction of a `BasicBlock` may transfer control outside the block (excluding calls with an explicit `CallFallthrough` edge, which terminate the block at the call boundary).
  - Unresolved indirect jumps/calls emit `CfgEdge { kind: Indirect, target: None, .. }` and are never silently dropped; dynamic traces (P3) or jump-table recovery may later resolve them with explicit `Provenance`.
