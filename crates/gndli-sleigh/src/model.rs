//! Canonical P-Code, decoded-instruction, register-map, and metadata model types.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fmt;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, Endianness, Varnode};
use serde::{Deserialize, Serialize};

use crate::context::ContextState;
use crate::overlay::{CallFixup, CallOtherFixup};

/// Resolved identifier for a SLEIGH `define pcodeop` (`CALLOTHER`) user operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct UserOpId(pub u32);

impl fmt::Display for UserOpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "userop#{}", self.0)
    }
}

/// Canonical P-Code opcode set matching `CONTRACT_W1` §3.1.
///
/// Analysis-only SSA/type opcodes (`MultiEqual`, `Indirect`, `Cast`, `PtrAdd`,
/// `PtrSub`, `CpoolRef`, `New`) live in `gndli-ir` rather than `gndli-sleigh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PcodeOp {
    /// Copy bytes unchanged.
    Copy,
    /// Load from an explicit address space (`target_space`).
    Load,
    /// Store to an explicit address space (`target_space`).
    Store,
    /// Unconditional branch (relative if target is in `Constant` space).
    Branch,
    /// Conditional branch (relative if target is in `Constant` space).
    CBranch,
    /// Indirect branch.
    BranchInd,
    /// Direct subroutine call.
    Call,
    /// Indirect subroutine call.
    CallInd,
    /// User-defined opaque operation (resolved via `user_op`).
    CallOther,
    /// Return from subroutine.
    Return,
    /// Integer equality.
    IntEqual,
    /// Integer inequality.
    IntNotEqual,
    /// Signed integer less-than.
    IntSLess,
    /// Signed integer less-than-or-equal.
    IntSLessEqual,
    /// Unsigned integer less-than.
    IntLess,
    /// Unsigned integer less-than-or-equal.
    IntLessEqual,
    /// Zero-extend integer.
    IntZExt,
    /// Sign-extend integer.
    IntSExt,
    /// Integer addition.
    IntAdd,
    /// Integer subtraction.
    IntSub,
    /// Unsigned addition carry flag.
    IntCarry,
    /// Signed addition overflow (carry) flag.
    IntSCarry,
    /// Signed subtraction borrow flag.
    IntSBorrow,
    /// Two's-complement negation.
    Int2Comp,
    /// Bitwise NOT.
    IntNegate,
    /// Bitwise XOR.
    IntXor,
    /// Bitwise AND.
    IntAnd,
    /// Bitwise OR.
    IntOr,
    /// Logical shift left.
    IntLeft,
    /// Logical shift right.
    IntRight,
    /// Arithmetic shift right.
    IntSRight,
    /// Integer multiplication.
    IntMult,
    /// Unsigned integer division.
    IntDiv,
    /// Signed integer division.
    IntSDiv,
    /// Unsigned integer remainder.
    IntRem,
    /// Signed integer remainder.
    IntSRem,
    /// Boolean NOT.
    BoolNegate,
    /// Boolean XOR.
    BoolXor,
    /// Boolean AND.
    BoolAnd,
    /// Boolean OR.
    BoolOr,
    /// Floating-point equality.
    FloatEqual,
    /// Floating-point inequality.
    FloatNotEqual,
    /// Floating-point less-than.
    FloatLess,
    /// Floating-point less-than-or-equal.
    FloatLessEqual,
    /// Floating-point NaN predicate.
    FloatNaN,
    /// Floating-point addition.
    FloatAdd,
    /// Floating-point division.
    FloatDiv,
    /// Floating-point multiplication.
    FloatMult,
    /// Floating-point subtraction.
    FloatSub,
    /// Floating-point negation.
    FloatNeg,
    /// Floating-point absolute value.
    FloatAbs,
    /// Floating-point square root.
    FloatSqrt,
    /// Convert signed integer to floating-point.
    FloatInt2Float,
    /// Convert between floating-point widths.
    FloatFloat2Float,
    /// Truncate floating-point toward zero into signed integer.
    FloatTrunc,
    /// Floating-point ceiling.
    FloatCeil,
    /// Floating-point floor.
    FloatFloor,
    /// Floating-point round to nearest.
    FloatRound,
    /// Concatenate two values (`high || low`).
    Piece,
    /// Truncate / extract byte-aligned slice at low byte offset.
    SubPiece,
    /// Insert bit-range into a value.
    Insert,
    /// Extract bit-range with zero extension (maps Ghidra 11 `EXTRACT`).
    ZPull,
    /// Extract bit-range with sign extension (Ghidra 12 `SPULL`).
    SPull,
    /// Population count (count of 1 bits).
    PopCount,
    /// Count leading zero bits.
    LzCount,
}

/// One flat P-Code operation inside a [`DecodedInst`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PcodeInst {
    /// Operation code.
    pub op: PcodeOp,
    /// Optional destination varnode.
    pub output: Option<Varnode>,
    /// Ordered input varnodes (typically `1..=3`, or `1 + N` for `CallOther`).
    pub inputs: Vec<Varnode>,
    /// For `Load`/`Store`, explicit address space referenced by `inputs[0]`.
    pub target_space: Option<AddressSpaceId>,
    /// For `CallOther`, resolved user-defined operation identifier.
    pub user_op: Option<UserOpId>,
}

/// One decoded guest machine instruction and its lowered flat P-Code.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodedInst {
    /// Instruction address (with explicit address space).
    pub addr: Address,
    /// Encoded length in bytes, excluding any delay slot (`>= 1`).
    pub len: u8,
    /// Primary display mnemonic (trimmed).
    pub mnemonic: String,
    /// Formatted operand string (trimmed, empty if no operands).
    pub operands_text: String,
    /// Flat P-Code operations (with delay-slot semantics already spliced if applicable).
    pub ops: Vec<PcodeInst>,
    /// Encoded byte length of any spliced delay-slot instruction(s).
    pub delay_slot_bytes: u8,
    /// Context state for the sequential fall-through instruction (`noflow` bits
    /// reset to default, then any fall-through `globalset` override applied).
    pub next_context: ContextState,
    /// Non-fall-through context commits emitted by `globalset(target, field)`
    /// as `(target, mask, value)`.
    pub context_commits: Vec<(Address, ContextState, ContextState)>,
}

impl DecodedInst {
    /// Returns the combined full disassembly text (`mnemonic` or `mnemonic operands`).
    pub fn display_text(&self) -> String {
        if self.operands_text.is_empty() {
            self.mnemonic.clone()
        } else {
            format!("{} {}", self.mnemonic, self.operands_text)
        }
    }

    /// Returns the fall-through address after this instruction (and any delay slot).
    pub fn fallthrough_addr(&self) -> Address {
        Address {
            space: self.addr.space,
            offset: self
                .addr
                .offset
                .wrapping_add(u64::from(self.len))
                .wrapping_add(u64::from(self.delay_slot_bytes)),
        }
    }
}

/// Metadata describing an ISA address space.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpaceDef {
    /// Stable space identifier.
    pub id: AddressSpaceId,
    /// Declared space name (e.g. `const`, `ram`, `register`, `unique`, `csreg`).
    pub name: String,
    /// Semantic space category.
    pub kind: AddressSpaceKind,
    /// Address width in bytes.
    pub addr_bytes: u8,
    /// Bytes per addressable unit (`1` for byte-addressed spaces, `8` for RV64 `csreg`).
    pub wordsize: u32,
    /// Whether this is the specification's default code/data space.
    pub is_default: bool,
    /// Whether multi-byte accesses in this space default to big-endian order.
    pub big_endian: bool,
}

/// Metadata describing one named architectural or scratch register.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegisterDef {
    /// Register name as declared in SLEIGH (e.g. `RAX`, `EAX`, `AX`, `AH`, `AL`).
    pub name: String,
    /// Byte offset inside the register address space.
    pub offset: u64,
    /// Width in bytes (`> 0`).
    pub size: u32,
}

impl RegisterDef {
    /// Exclusive end byte offset (`offset + size`), saturating on overflow.
    pub const fn end_offset(&self) -> u64 {
        self.offset.saturating_add(self.size as u64)
    }

    /// Converts this register definition into a [`Varnode`] inside `space`.
    pub const fn varnode(&self, space: AddressSpaceId) -> Varnode {
        Varnode {
            space,
            offset: self.offset,
            size: self.size,
        }
    }
}

/// Deterministic register map sorted by `(offset, Reverse(size), name)`.
///
/// Supports fast lookup by name (including `.pspec` aliases), exact varnode,
/// widest enclosing parent, and overlapping parent/child registers (such as
/// `RAX`/`EAX`/`AX`/`AH`/`AL`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterMap {
    register_space: AddressSpaceId,
    defs: Vec<RegisterDef>,
    by_name: BTreeMap<String, usize>,
}

impl RegisterMap {
    /// Builds a canonically sorted register map for `register_space`.
    pub fn new(register_space: AddressSpaceId, mut defs: Vec<RegisterDef>) -> Self {
        defs.sort_by(|a, b| {
            (a.offset, Reverse(a.size), a.name.as_str()).cmp(&(
                b.offset,
                Reverse(b.size),
                b.name.as_str(),
            ))
        });
        let mut by_name = BTreeMap::new();
        for (idx, def) in defs.iter().enumerate() {
            by_name.entry(def.name.clone()).or_insert(idx);
        }
        Self {
            register_space,
            defs,
            by_name,
        }
    }

    /// Returns the register address space identifier.
    pub const fn register_space(&self) -> AddressSpaceId {
        self.register_space
    }

    /// Returns all register definitions in canonical `(offset, Reverse(size), name)` order.
    pub fn all(&self) -> &[RegisterDef] {
        &self.defs
    }

    /// Returns the number of registered definitions.
    pub fn len(&self) -> usize {
        self.defs.len()
    }

    /// Returns `true` if no registers are present.
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }

    /// Adds an alternate name (e.g. from `.pspec` `<register name="TB" alias="..."/>`)
    /// pointing to `canonical`. Returns `true` if `canonical` exists.
    pub fn add_alias(&mut self, alias: impl Into<String>, canonical: &str) -> bool {
        if let Some(&idx) = self.by_name.get(canonical) {
            self.by_name.entry(alias.into()).or_insert(idx);
            true
        } else {
            false
        }
    }

    /// Looks up a register by exact name or registered alias.
    pub fn by_name(&self, name: &str) -> Option<&RegisterDef> {
        self.by_name.get(name).map(|&idx| &self.defs[idx])
    }

    /// Looks up a register varnode by exact name or registered alias.
    pub fn varnode_by_name(&self, name: &str) -> Option<Varnode> {
        self.by_name(name).map(|r| r.varnode(self.register_space))
    }

    /// Looks up the first register matching `vn` (same space, offset, and size).
    pub fn exact(&self, vn: Varnode) -> Option<&RegisterDef> {
        if vn.space != self.register_space || vn.size == 0 {
            return None;
        }
        self.exact_at(vn.offset, vn.size)
    }

    /// Looks up the first register at `(offset, size)`.
    pub fn exact_at(&self, offset: u64, size: u32) -> Option<&RegisterDef> {
        if size == 0 {
            return None;
        }
        let start = self.defs.partition_point(|r| r.offset < offset);
        for def in &self.defs[start..] {
            if def.offset != offset {
                break;
            }
            if def.size == size {
                return Some(def);
            }
        }
        None
    }

    /// Returns every register sharing at least one byte with `vn`, in canonical order.
    pub fn overlapping(&self, vn: Varnode) -> Vec<&RegisterDef> {
        if vn.space != self.register_space || vn.size == 0 {
            return Vec::new();
        }
        let vn_end = vn.offset.saturating_add(u64::from(vn.size));
        let mut out = Vec::new();
        for def in &self.defs {
            if def.offset >= vn_end {
                break;
            }
            if def.size > 0 && def.end_offset() > vn.offset {
                out.push(def);
            }
        }
        out
    }

    /// Returns the widest register wholly containing `vn` (including `vn` itself).
    pub fn enclosing(&self, vn: Varnode) -> Option<&RegisterDef> {
        if vn.space != self.register_space || vn.size == 0 {
            return None;
        }
        let vn_end = vn.offset.saturating_add(u64::from(vn.size));
        let mut best: Option<&RegisterDef> = None;
        for def in &self.defs {
            if def.offset > vn.offset {
                break;
            }
            if def.end_offset() >= vn_end {
                let replace = match best {
                    None => true,
                    Some(prev) => def.size > prev.size,
                };
                if replace {
                    best = Some(def);
                }
            }
        }
        best
    }

    /// Returns `(parent, children)` for `vn`:
    /// - `parent`: widest register strictly larger than `vn` that wholly contains it.
    /// - `children`: all registers strictly smaller than `vn` wholly contained inside it.
    pub fn parent_and_children(&self, vn: Varnode) -> (Option<&RegisterDef>, Vec<&RegisterDef>) {
        if vn.space != self.register_space || vn.size == 0 {
            return (None, Vec::new());
        }
        let vn_end = vn.offset.saturating_add(u64::from(vn.size));
        let mut parent: Option<&RegisterDef> = None;
        let mut children = Vec::new();
        for def in &self.defs {
            if def.offset >= vn_end {
                break;
            }
            if def.size == 0 {
                continue;
            }
            let def_end = def.end_offset();
            if def.offset <= vn.offset && def_end >= vn_end && def.size > vn.size {
                let replace = match parent {
                    None => true,
                    Some(prev) => def.size > prev.size,
                };
                if replace {
                    parent = Some(def);
                }
            } else if def.offset >= vn.offset && def_end <= vn_end && def.size < vn.size {
                children.push(def);
            }
        }
        (parent, children)
    }
}

/// Abstract storage location referenced by `.cspec` calling conventions.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StorageLocation {
    /// Named register (e.g. `RDI`, `RAX`, `x0`).
    Register {
        /// Register name.
        name: String,
    },
    /// Address-space location (e.g. `stack:0x8`).
    Addr {
        /// Space name (often `stack` or `ram`).
        space: String,
        /// Offset within `space`.
        offset: u64,
        /// Optional size in bytes.
        size: Option<u32>,
    },
    /// Multi-piece joined storage (`(space, offset, size)` tuples).
    Join {
        /// Ordered storage pieces.
        pieces: Vec<(String, u64, u32)>,
    },
}

/// One `<pentry>` slot inside a calling convention's `<input>` or `<output>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParamEntry {
    /// Minimum parameter size in bytes.
    pub min_size: u32,
    /// Maximum parameter size in bytes.
    pub max_size: u32,
    /// Optional alignment requirement in bytes (common on stack entries).
    pub align: Option<u32>,
    /// Optional Ghidra `metatype` constraint (e.g. `float`, `ptr`).
    pub metatype: Option<String>,
    /// Assigned storage location.
    pub location: StorageLocation,
    /// Optional mutual-exclusion `<group>` index (e.g. Win64 shadow slots).
    pub group_id: Option<u32>,
}

/// Stack pointer metadata from `<stackpointer>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StackPointerSpec {
    /// Stack pointer register name (e.g. `RSP`, `sp`).
    pub register: String,
    /// Backing address space name (typically `ram`).
    pub space: String,
    /// Whether the stack grows toward higher addresses (`false` for downward stacks).
    pub growth_positive: bool,
}

/// Calling convention prototype parsed from `.cspec` `<default_proto>` or `<prototype>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CallingConvSpec {
    /// Prototype name (e.g. `__stdcall`, `MSABI`, `default`).
    pub name: String,
    /// Whether this prototype was declared inside `<default_proto>`.
    pub is_default: bool,
    /// Stack pointer register name.
    pub stack_pointer: Option<String>,
    /// Stack pointer shift at call entry (e.g. `8` on x86-64 for pushed return address).
    pub stack_shift: i64,
    /// Stack parameter alignment in bytes, if declared.
    pub stack_align: Option<u32>,
    /// Extra bytes popped by callee on return (`None` for `unknown`).
    pub extrapop: Option<i64>,
    /// Return address storage location(s).
    pub return_address: Vec<StorageLocation>,
    /// Input parameter slots.
    pub params: Vec<ParamEntry>,
    /// Return value slots.
    pub returns: Vec<ParamEntry>,
    /// Registers/locations clobbered by a call.
    pub killed_by_call: Vec<StorageLocation>,
    /// Registers/locations preserved across a call (callee-saved).
    pub unaffected: Vec<StorageLocation>,
}

/// Parsed `.cspec` compiler specification.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompilerSpec {
    /// Stack pointer definition.
    pub stack_pointer: Option<StackPointerSpec>,
    /// Default return address location(s).
    pub return_address: Vec<StorageLocation>,
    /// Default calling convention prototype.
    pub default_proto: Option<CallingConvSpec>,
    /// All calling convention prototypes keyed by name.
    pub prototypes: BTreeMap<String, CallingConvSpec>,
    /// Function call fixup descriptors.
    pub call_fixups: Vec<CallFixup>,
    /// `CALLOTHER` fixup descriptors.
    pub call_other_fixups: Vec<CallOtherFixup>,
}

/// One `<set>` entry from `.pspec` `<context_set>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextSetEntry {
    /// Optional target space name (typically `ram`).
    pub space: Option<String>,
    /// Context field name.
    pub name: String,
    /// Initial unsigned value.
    pub value: u64,
}

/// One `<set>` entry from `.pspec` `<tracked_set>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrackedSetEntry {
    /// Optional target space name.
    pub space: Option<String>,
    /// Register name (e.g. `DF`, `spsr`).
    pub name: String,
    /// Assumed initial value for downstream dataflow.
    pub value: u64,
}

/// Default symbol parsed from `.pspec` `<default_symbols>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DefaultSymbol {
    /// Symbol name.
    pub name: String,
    /// Optional space prefix (e.g. `ram`, `csreg`).
    pub space: Option<String>,
    /// Explicit offset, or `None` when `address="next"`.
    pub offset: Option<u64>,
    /// `true` when the `.pspec` wrote `address="next"`.
    pub is_next: bool,
    /// Raw `address` attribute text.
    pub raw_address: String,
    /// Optional size in bytes.
    pub size: Option<u32>,
    /// Whether marked `entry="true"`.
    pub entry: bool,
    /// Optional Ghidra symbol type (e.g. `code_ptr`).
    pub symbol_type: Option<String>,
}

/// Default memory block parsed from `.pspec` `<default_memory_blocks>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DefaultMemoryBlock {
    /// Block name (e.g. `csr`).
    pub name: String,
    /// Optional starting space name.
    pub start_space: Option<String>,
    /// Starting offset (in space words when `wordsize > 1`).
    pub start_offset: u64,
    /// Length in bytes (as declared in `.pspec`).
    pub length: u64,
    /// Whether initialized.
    pub initialized: bool,
    /// Whether volatile.
    pub volatile: bool,
    /// Optional Ghidra permission mode string (e.g. `rw`).
    pub mode: Option<String>,
}

/// Parsed `.pspec` processor specification.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessorSpec {
    /// Program counter register name (e.g. `RIP`, `pc`).
    pub program_counter: Option<String>,
    /// Decoder context initialization entries (`<context_set>`).
    pub context_set: Vec<ContextSetEntry>,
    /// Dataflow tracked-register assumptions (`<tracked_set>`).
    pub tracked_set: Vec<TrackedSetEntry>,
    /// Register alias mappings (`alias -> canonical_name`).
    pub register_aliases: BTreeMap<String, String>,
    /// Arbitrary `<property key="..." value="..."/>` entries.
    pub properties: BTreeMap<String, String>,
    /// Default processor symbols (e.g. reset vectors, CSRs).
    pub default_symbols: Vec<DefaultSymbol>,
    /// Default processor memory blocks (e.g. RV64 `csr`).
    pub default_memory_blocks: Vec<DefaultMemoryBlock>,
}

/// Compiler specification reference inside a `.ldefs` `<language>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CompilerRef {
    /// Compiler identifier (e.g. `gcc`, `default`).
    pub id: String,
    /// Display name (e.g. `Visual Studio`, `gcc`).
    pub name: String,
    /// Relative `.cspec` filename.
    pub spec: String,
}

/// Language definition parsed from a Ghidra `.ldefs` file.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LanguageDef {
    /// Canonical Ghidra language ID (e.g. `x86:LE:64:default`).
    pub id: String,
    /// Processor family name (e.g. `x86`, `AARCH64`, `ARM`, `RISCV`).
    pub processor: String,
    /// Byte order.
    pub endian: Endianness,
    /// Architectural address width in bits (e.g. `32`, `64`).
    pub size: u32,
    /// Language variant (e.g. `default`, `v8A`, `v8`, `RV64GC`).
    pub variant: String,
    /// Specification version string.
    pub version: String,
    /// Relative `.sla` filename declared in `.ldefs`.
    pub sla_file: String,
    /// Relative `.pspec` filename declared in `.ldefs`.
    pub processor_spec: String,
    /// Human-readable description.
    pub description: String,
    /// Available compiler specifications.
    pub compilers: Vec<CompilerRef>,
    /// External tool name mappings `(tool, name)`.
    pub external_names: Vec<(String, String)>,
    /// Whether marked deprecated.
    pub deprecated: bool,
}

impl LanguageDef {
    /// Returns the corresponding `.slaspec` filename derived from `sla_file`.
    pub fn slaspec_file(&self) -> String {
        if let Some(stem) = self.sla_file.strip_suffix(".sla") {
            format!("{stem}.slaspec")
        } else {
            self.sla_file.clone()
        }
    }
}
