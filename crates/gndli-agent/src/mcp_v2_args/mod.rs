// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed argument structs and action enums for all 16 compact MCP v2 composite tools.
//!
//! Replaces the hand-written JSON-literal schemas formerly in `mcp_v2_schemas.rs` with auto-derived
//! `schemars::JsonSchema` + `serde::Deserialize` types, enforcing anti-gaming invariants (such as
//! `#[serde(deny_unknown_fields)]` on `ExportArgs`, `WorldArgs`, and `PatchToolArgs`) at compile
//! and deserialization time.

use std::collections::BTreeMap;

use gndli_query::{DiffInput, LiveSeedState, PinnedSpan, SymbolicMemRange};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::codec::parse_address;
use crate::error::AgentError;
mod exec;

pub use exec::*;

use crate::mcp_types::{
    BinaryInputArgs, BudgetArgs, FuncSelector, HexAddr, InlineOpt, SchemaAny, SchemaArray,
    SchemaObject,
};
use crate::session_cpg::CpgSliceDir;
use crate::session_emu_obs::TaintMemRange;
use crate::session_verify_dyn::F4ParityPair;
use crate::types_parse::{ParamSpec, TypeSpec};

/// Strongly-typed parameter entry accepting either a C type string (`"int"`) or a [`ParamSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProtoParamInput {
    /// Shorthand C-like type string (auto-named `param_<idx>`).
    Text(String),
    /// Explicit named/typed parameter specification.
    Spec(ParamSpec),
}

impl ProtoParamInput {
    /// Resolve into a concrete [`ParamSpec`] using `idx` for unnamed shorthand entries.
    #[must_use]
    pub fn into_param_spec(self, idx: usize) -> ParamSpec {
        match self {
            Self::Text(s) => ParamSpec {
                name: Some(format!("param_{idx}")),
                ty: TypeSpec::Text(s),
            },
            Self::Spec(spec) => spec,
        }
    }
}

/// Strongly-typed taint memory range input (`"0x1000:8"` or `{"addr": ..., "len": 8}`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TaintMemRangeInput {
    /// Colon-delimited `"ADDR:LEN"` specification.
    Spec(String),
    /// Explicit `{ addr, len }` object.
    Obj {
        /// Starting guest address (hex string or integer).
        addr: HexAddr,
        /// Byte length of the memory range.
        len: usize,
    },
}

impl TaintMemRangeInput {
    /// Convert a slice of inputs into validated [`TaintMemRange`] entries.
    pub fn parse_list(items: &[Self], key: &str) -> Result<Vec<TaintMemRange>, AgentError> {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match item {
                Self::Spec(spec) => {
                    let (a_raw, l_raw) = spec.split_once(':').ok_or_else(|| {
                        AgentError::InvalidArgument(format!(
                            "`{key}` string entry `{spec}` must be `ADDR:LEN`"
                        ))
                    })?;
                    let addr = parse_address(a_raw.trim())?;
                    let len = l_raw.trim().parse::<usize>().map_err(|_err| {
                        AgentError::InvalidArgument(format!(
                            "invalid length in `{key}` entry `{spec}`"
                        ))
                    })?;
                    out.push(TaintMemRange { addr, len });
                }
                Self::Obj { addr, len } => {
                    out.push(TaintMemRange {
                        addr: addr.parse_u64()?,
                        len: *len,
                    });
                }
            }
        }
        Ok(out)
    }
}

/// Strongly-typed `rungs` selector accepting either an array of strings or comma-separated text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RungsInput {
    /// Array of rung identifiers (`["f0", "f1"]`).
    List(Vec<String>),
    /// Comma-separated rung identifiers (`"f0,f1"`).
    Csv(String),
}

impl RungsInput {
    /// Normalize into a flat list of rung identifiers.
    #[must_use]
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::List(v) => v,
            Self::Csv(s) => s
                .split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect(),
        }
    }
}

/// Strongly-typed custom TOML-compatible payload for `project.vcs_resolve(choice="custom")`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CustomTomlData {
    /// Boolean scalar.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer.
    Uint(u64),
    /// Finite floating-point scalar.
    Float(f64),
    /// String value.
    Str(String),
    /// Ordered array of nested values.
    Array(Vec<Self>),
    /// Deterministically ordered table.
    Table(BTreeMap<String, Self>),
}

#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
impl CustomTomlData {
    /// Convert this typed payload into a [`toml::Value`] without going through `serde_json::Value`.
    pub fn to_toml_value(&self) -> Result<toml::Value, AgentError> {
        match self {
            Self::Bool(b) => Ok(toml::Value::Boolean(*b)),
            Self::Int(i) => Ok(toml::Value::Integer(*i)),
            Self::Uint(u) => i64::try_from(*u).map(toml::Value::Integer).map_err(|_ov| {
                AgentError::InvalidArgument(format!("TOML integer out of i64 range: {u}"))
            }),
            Self::Float(f) => {
                if f.is_finite() {
                    Ok(toml::Value::Float(*f))
                } else {
                    Err(AgentError::InvalidArgument(
                        "TOML float must be finite".to_string(),
                    ))
                }
            }
            Self::Str(s) => Ok(toml::Value::String(s.clone())),
            Self::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.to_toml_value()?);
                }
                Ok(toml::Value::Array(out))
            }
            Self::Table(map) => {
                let mut tbl = toml::map::Map::with_capacity(map.len());
                for (k, v) in map {
                    let _prev = tbl.insert(k.clone(), v.to_toml_value()?);
                }
                Ok(toml::Value::Table(tbl))
            }
        }
    }
}

/// Action selector for the MCP v2 `project` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum ProjectAction {
    /// Return active project summary.
    #[default]
    Info,
    /// Build a budgeted first-turn dossier summary.
    Dossier,
    /// Load a binary into the active or named target session.
    #[serde(alias = "open")]
    Load,
    /// Import C header or `.gdt` type archives.
    ImportTypes,
    /// Persist packed lift cache shards to disk.
    SaveLiftCache,
    /// Query `jj` project repository status.
    VcsStatus,
    /// List unresolved `jj` semantic conflicts.
    VcsConflicts,
    /// Resolve an unresolved `jj` semantic conflict.
    #[serde(alias = "vcs.resolve")]
    VcsResolve,
    /// Show recent `jj` project commits.
    VcsLog,
    /// Commit active target view to `jj` project repository.
    VcsCommit,
    /// Diff two `jj` revisions across shard/semantic/IR/decomp layers.
    VcsDiff,
    /// Recover pending mutations from WAL.
    VcsRecover,
    /// Semantically 3-way merge two `jj` revisions.
    VcsMerge,
    /// Rebase a `jj` revision onto a destination.
    VcsRebase,
    /// List `jj` bookmarks.
    VcsBookmarks,
    /// Undo the latest `jj` operation in the project repository.
    VcsUndo,
    /// List all workspace target session IDs.
    ListTargets,
    /// Create a new named workspace target session.
    CreateTarget,
    /// Switch the active workspace target session.
    SwitchTarget,
    /// Remove a non-active workspace target session.
    RemoveTarget,
}

/// Valid endianness strings for binary loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum EndianArg {
    /// Little-endian byte order.
    Little,
    /// Big-endian byte order.
    Big,
    /// Short alias for little-endian.
    Le,
    /// Short alias for big-endian.
    Be,
}

/// Choice selector for `project.vcs_resolve`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum VcsResolveChoiceArg {
    /// Keep our local shard state.
    Ours,
    /// Accept incoming shard state.
    Theirs,
    /// Revert to common-ancestor base state.
    Base,
    /// Supply custom TOML/JSON shard contents.
    Custom,
}

/// Strongly-typed parameters for the MCP v2 `project` composite tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ProjectArgs {
    /// Lifecycle, dossier, type-archive, target, or VCS action (`info` by default).
    pub action: ProjectAction,
    /// Target session ID for multi-binary workspaces.
    pub target: Option<String>,
    /// Inline C header text for `import_types`.
    pub header: Option<String>,
    /// Binary input selector (`path`, `hex`, or `base64`).
    #[serde(flatten)]
    pub input: BinaryInputArgs,
    /// Optional base load address override.
    pub base: Option<HexAddr>,
    /// Optional architecture override.
    pub arch: Option<String>,
    /// Optional endianness override (`little|big|le|be`).
    #[schemars(with = "Option<EndianArg>")]
    pub endian: Option<String>,
    /// Optional SLEIGH processors directory (rejected under `--secure`).
    pub sleigh_dir: Option<String>,
    /// Optional `.gisa` cache directory (rejected under `--secure`).
    pub cache_dir: Option<String>,
    /// Optional packed lift-cache directory.
    pub lift_cache_dir: Option<String>,
    /// Optional type-archive search directory.
    pub type_archive_dir: Option<String>,
    /// Explicit list of `.h`/`.gdt` type archive paths.
    pub type_archives: Option<Vec<String>>,
    /// Optional PDB file path for PE binaries.
    pub pdb_path: Option<String>,
    /// Auto-load matching `.gdt` archives after `load`.
    pub auto_types: Option<bool>,
    /// Auto-discover matching `.gdt` archives in `import_types`.
    pub auto: Option<bool>,
    /// Apply imported function prototypes to matching functions.
    pub apply_to_functions: Option<bool>,
    /// Cap imported type count.
    #[schemars(range(min = 1))]
    pub max_types: Option<usize>,
    /// Enable DWARF debug info loading.
    pub load_dwarf: Option<bool>,
    /// Automatically resolve and attach a matching SLEIGH ISA on load.
    pub auto_isa: Option<bool>,
    /// Number of priority functions returned by `dossier` (`1..=50`).
    #[schemars(range(min = 1, max = 50))]
    pub top_n: Option<usize>,
    /// Maximum imports returned by `dossier` (`0..=200`).
    #[schemars(range(min = 0, max = 200))]
    pub max_imports: Option<usize>,
    /// Maximum suspicious strings returned by `dossier` (`0..=100`).
    #[schemars(range(min = 0, max = 100))]
    pub max_strings: Option<usize>,
    /// Project directory containing `.gndli/jj`.
    pub project_dir: Option<String>,
    /// Conflict identifier for `vcs_resolve`.
    pub conflict_id: Option<String>,
    /// Alias for `conflict_id`.
    pub id: Option<String>,
    /// Conflict resolution strategy (`ours|theirs|base|custom`).
    #[schemars(with = "Option<VcsResolveChoiceArg>")]
    pub choice: Option<String>,
    /// Custom structured resolution payload for `choice="custom"`.
    #[schemars(with = "Option<SchemaAny>")]
    pub custom: Option<CustomTomlData>,
    /// Raw TOML text for `choice="custom"`.
    pub custom_toml: Option<String>,
    /// Whether `vcs_resolve` should immediately commit the resolution.
    pub commit: Option<bool>,
    /// Commit or merge message.
    pub message: Option<String>,
    /// VCS commit author name.
    pub author: Option<String>,
    /// VCS commit author email.
    pub email: Option<String>,
    /// Single revision selector (`vcs_merge`/`vcs_rebase`).
    pub rev: Option<String>,
    /// Left/base revision selector (`vcs_diff`/`vcs_merge`).
    pub rev_a: Option<String>,
    /// Right/target revision selector (`vcs_diff`/`vcs_merge`).
    pub rev_b: Option<String>,
    /// Source revision for `vcs_rebase`.
    pub source: Option<String>,
    /// Destination revision for `vcs_rebase`.
    pub dest: Option<String>,
    /// Target identifier recorded in `vcs_commit`.
    pub target_id: Option<String>,
    /// Maximum commits returned by `vcs_log` (`1..=500`).
    #[schemars(range(min = 1, max = 500))]
    pub limit: Option<usize>,
    /// Include Layer-3 Mid-IR diff in `vcs_diff`.
    pub include_ir: Option<bool>,
    /// Include Layer-4 decompiled C11 diff in `vcs_diff`.
    pub include_decomp: Option<bool>,
    /// Include Layer-4 decompiled Rust diff in `vcs_diff`.
    pub include_rs: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `inspect` composite tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum InspectAction {
    /// List discovered functions.
    Functions,
    /// List symbols.
    Symbols,
    /// Scan printable ASCII strings.
    Strings,
    /// List memory segments.
    Segments,
    /// Read raw memory bytes.
    ReadBytes,
}

/// Strongly-typed parameters for the MCP v2 `inspect` composite tool.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct InspectArgs {
    /// Inspection action (`functions|symbols|strings|segments|read_bytes`).
    pub action: InspectAction,
    /// Optional substring filter.
    #[serde(default)]
    pub filter: Option<String>,
    /// Optional symbol kind filter.
    #[serde(default)]
    pub kind: Option<String>,
    /// Minimum function byte size.
    #[serde(default)]
    pub min_size: Option<u64>,
    /// Minimum string byte length (`2..=1024`).
    #[serde(default)]
    #[schemars(range(min = 2, max = 1024))]
    pub min_len: Option<usize>,
    /// Target address filter or start address for `read_bytes`.
    #[serde(default)]
    pub addr: Option<HexAddr>,
    /// Number of bytes to read (`1..=4096`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 4096))]
    pub len: Option<usize>,
    /// Opaque pagination cursor.
    #[serde(default)]
    pub cursor: Option<String>,
    /// Maximum items per page (`1..=500`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 500))]
    pub limit: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `disasm` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum DisasmAction {
    /// Disassemble instructions.
    #[default]
    Disasm,
    /// Assemble instructions via Tier-1/Tier-2 assembler.
    Asm,
    /// Emit Mid-IR for a function.
    Ir,
    /// Emit flat P-Code for a function or address.
    Pcode,
}

/// Policy-narrowed `disasm` action enum when both disassembly and IR output are disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum DisasmAsmOnlyAction {
    /// Assemble instructions only.
    #[default]
    Asm,
}

/// Policy-narrowed `disasm` action enum when IR output is disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum DisasmNoIrAction {
    /// Disassemble instructions.
    #[default]
    Disasm,
    /// Assemble instructions.
    Asm,
}

/// Policy-narrowed `disasm` action enum when disassembly is disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum DisasmNoDisasmAction {
    /// Assemble instructions.
    #[default]
    Asm,
    /// Emit Mid-IR.
    Ir,
    /// Emit flat P-Code.
    Pcode,
}

/// IR formatting mode selector for `disasm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum IrModeArg {
    /// Unoptimized Mid-IR.
    Raw,
    /// Optimized Mid-IR.
    Opt,
    /// Flat SLEIGH P-Code.
    Pcode,
}

/// Strongly-typed parameters for the MCP v2 `disasm` composite tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct DisasmArgs {
    /// Action (`disasm|asm|ir|pcode`; defaults to `asm` when `insn` is set, else `disasm`).
    pub action: InlineOpt<DisasmAction>,
    /// IR output mode (`raw|opt|pcode`).
    #[schemars(with = "Option<IrModeArg>")]
    pub mode: Option<String>,
    /// Target function name or address.
    pub func: Option<FuncSelector>,
    /// Target virtual address.
    pub addr: Option<HexAddr>,
    /// Maximum instruction count (`1..=2000`).
    #[schemars(range(min = 1, max = 2000))]
    pub count: Option<usize>,
    /// Architecture name for `action="asm"`.
    pub arch: Option<String>,
    /// Assembly source text for `action="asm"`.
    pub insn: Option<String>,
    /// Request decode-back verification for `action="asm"`.
    pub verify: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Policy-narrowed schema projection of [`DisasmArgs`] for `tools/list`.
#[derive(Clone, Debug, JsonSchema)]
pub struct DisasmPolicySchema<A: JsonSchema> {
    /// Allowed actions under the active [`gndli_core::AnalysisPolicy`].
    pub action: InlineOpt<A>,
    /// IR output mode (`raw|opt|pcode`).
    pub mode: Option<IrModeArg>,
    /// Target function selector.
    pub func: Option<FuncSelector>,
    /// Target virtual address.
    pub addr: Option<HexAddr>,
    /// Maximum instruction count.
    #[schemars(range(min = 1, max = 2000))]
    pub count: Option<usize>,
    /// Architecture name.
    pub arch: Option<String>,
    /// Assembly source text.
    pub insn: Option<String>,
    /// Decode-back verification toggle.
    pub verify: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Output language selector for `decomp` / `decompile`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum DecompFormat {
    /// ISO C11 output.
    #[default]
    C,
    /// Rust Edition 2024 output.
    Rs,
}

/// Strongly-typed parameters for `decomp` and `decompile`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct DecompArgs {
    /// Single function selector (`"all"` for wavefront program decompile).
    pub func: Option<FuncSelector>,
    /// Single function entry address.
    pub addr: Option<HexAddr>,
    /// Batch function selectors (`1..=64`).
    #[schemars(length(min = 1, max = 64))]
    pub funcs: Option<Vec<FuncSelector>>,
    /// Batch function entry addresses (`1..=64`).
    #[schemars(length(min = 1, max = 64))]
    pub addrs: Option<Vec<HexAddr>>,
    /// Output format (`c|rs`).
    #[schemars(with = "Option<DecompFormat>")]
    pub format: Option<String>,
    /// Include exempt CRT/thunk functions.
    pub include_crt: Option<bool>,
    /// Pre-populate via bottom-up wavefront pass.
    pub wavefront: Option<bool>,
    /// Emit compact `[line, addr]` source map spans.
    pub include_source_map: Option<bool>,
    /// Optional block-aligned slice index.
    pub slice_index: Option<usize>,
    /// Optional maximum P-Code/IR ops per slice.
    #[schemars(range(min = 1))]
    pub max_slice_ops: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `mutate` composite tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum MutateAction {
    /// Create or rename a symbol.
    SetSymbol,
    /// Attach or replace an annotation/comment.
    SetComment,
    /// Define or attach a type.
    SetType,
    /// Set a function prototype.
    SetPrototype,
    /// Atomically apply a batch of mutations.
    #[serde(alias = "batch_mutate")]
    Batch,
    /// Patch mapped segment bytes in place.
    PatchBytes,
    /// Overwrite bytes with an architectural NOP sled.
    NopRange,
    /// Record an indirect CFG edge (`from -> to`).
    PutIndirectEdge,
    /// Seed a function entry at a mapped address.
    AddFunction,
}

/// Single operation inside `batch_mutate` / `mutate(action="batch")`.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BatchOpInput {
    /// Create or update a symbol.
    SetSymbol {
        /// Target address.
        addr: HexAddr,
        /// Symbol name.
        name: String,
        /// Optional symbol kind.
        #[serde(default)]
        kind: Option<String>,
        /// Optional byte size.
        #[serde(default)]
        size: Option<u64>,
    },
    /// Attach or replace a comment/annotation.
    SetComment {
        /// Target address.
        addr: HexAddr,
        /// Comment body.
        text: String,
        /// Optional annotation key (default `"comment"`).
        #[serde(default)]
        key: Option<String>,
    },
    /// Define or attach a type.
    SetType {
        /// Type specification (string or structured JSON).
        #[serde(rename = "type")]
        #[schemars(with = "SchemaAny")]
        ty: TypeSpec,
        /// Target function selector.
        #[serde(default)]
        func: Option<FuncSelector>,
        /// Alternative target function selector.
        #[serde(default)]
        target: Option<FuncSelector>,
        /// Target address.
        #[serde(default)]
        addr: Option<HexAddr>,
        /// Target symbol name.
        #[serde(default)]
        symbol: Option<String>,
        /// 0-based parameter index.
        #[serde(default)]
        param_index: Option<usize>,
        /// 0-based stack-slot index.
        #[serde(default)]
        slot_index: Option<usize>,
    },
    /// Set a function prototype.
    SetPrototype {
        /// Target function selector.
        #[serde(default)]
        func: Option<FuncSelector>,
        /// Alternative target function selector.
        #[serde(default)]
        target: Option<FuncSelector>,
        /// Target entry address.
        #[serde(default)]
        addr: Option<HexAddr>,
        /// Return type specification.
        #[schemars(with = "SchemaAny")]
        ret: TypeSpec,
        /// Ordered parameter specifications.
        #[schemars(with = "SchemaArray")]
        params: Vec<ProtoParamInput>,
        /// Variadic flag.
        #[serde(default)]
        variadic: bool,
        /// Calling convention override.
        #[serde(default)]
        calling_conv: Option<String>,
    },
    /// Patch mapped segment bytes in place.
    PatchBytes {
        /// Target address.
        addr: HexAddr,
        /// Hex-encoded replacement bytes.
        bytes_hex: String,
    },
    /// Overwrite `len` bytes with a NOP sled.
    NopRange {
        /// Target address.
        addr: HexAddr,
        /// NOP sled byte length.
        len: usize,
    },
    /// Record an indirect CFG edge (`from -> to`).
    PutIndirectEdge {
        /// Source instruction address.
        from: HexAddr,
        /// Target address.
        to: HexAddr,
    },
    /// Seed a function entry at `addr`.
    AddFunction {
        /// Entry address.
        addr: HexAddr,
        /// Optional function name.
        #[serde(default)]
        name: Option<String>,
        /// Optional known byte size.
        #[serde(default)]
        size: Option<u64>,
    },
}

/// Strongly-typed parameters for the MCP v2 `mutate` composite tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct MutateArgs {
    /// Mutation action (optional when `ops` is present).
    pub action: InlineOpt<MutateAction>,
    /// Target address.
    pub addr: Option<HexAddr>,
    /// Source address for `put_indirect_edge`.
    pub from: Option<HexAddr>,
    /// Destination address for `put_indirect_edge`.
    pub to: Option<HexAddr>,
    /// Hex-encoded bytes for `patch_bytes`.
    pub bytes_hex: Option<String>,
    /// Byte length for `nop_range`.
    pub len: Option<usize>,
    /// Symbol or function name.
    pub name: Option<String>,
    /// Symbol kind (`function|data|import|export|label|unknown`).
    pub kind: Option<String>,
    /// Symbol or function byte size.
    pub size: Option<u64>,
    /// Comment text.
    pub text: Option<String>,
    /// Annotation key.
    pub key: Option<String>,
    /// Type specification for `set_type`.
    #[serde(rename = "type")]
    #[schemars(with = "Option<SchemaAny>")]
    pub ty: Option<TypeSpec>,
    /// Target function selector.
    pub func: Option<FuncSelector>,
    /// Alias for `func`.
    pub target: Option<FuncSelector>,
    /// Target symbol name.
    pub symbol: Option<String>,
    /// 0-based parameter index.
    pub param_index: Option<usize>,
    /// 0-based stack-slot index.
    pub slot_index: Option<usize>,
    /// Return type for `set_prototype`.
    #[schemars(with = "Option<SchemaAny>")]
    pub ret: Option<TypeSpec>,
    /// Parameter list for `set_prototype`.
    #[schemars(with = "Option<SchemaArray>")]
    pub params: Option<Vec<ProtoParamInput>>,
    /// Variadic flag for `set_prototype`.
    pub variadic: Option<bool>,
    /// Calling convention override for `set_prototype`.
    pub calling_conv: Option<String>,
    /// Atomic batch operations for `action="batch"`.
    #[schemars(with = "Option<SchemaArray>")]
    pub ops: Option<Vec<BatchOpInput>>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `query` composite tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum QueryAction {
    /// Run a stratified-Datalog GNDQL query.
    #[serde(alias = "run_gndql")]
    Gndql,
    /// Run the built-in CWE security scan suite.
    CweScan,
    /// Export CWE findings in OASIS SARIF 2.1.0 format.
    Sarif,
    /// Run bounded concolic reachability search.
    #[serde(alias = "symbex_reach")]
    Symbex,
    /// Run snapshot- or live-emulator-seeded concolic exploration.
    SymbexSnapshot,
    /// Run taint-guided concolic exploration.
    TaintConcolic,
    /// Query a fleet index directory.
    Fleet,
    /// Resolve 32-bit symbol-name hash (ror13, djb2, fnv1a32, murmur3_32) against standard library export tables.
    ApiHash,
    /// Extract a bounded backward/forward CPG program slice seeded at `addr`.
    CpgSlice,
    /// Scan executable segments for ROP/JOP/syscall tail sequences (x86_64, aarch64, riscv32, riscv64).
    Rop,
    /// Scan loaded segments for standard cryptographic constants (AES, SHA, ChaCha20, Salsa20, CRC32, Curve25519).
    CryptoScan,
}

/// Strongly-typed parameters for the MCP v2 `query` composite tool.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct QueryArgs {
    /// Query action.
    pub action: QueryAction,
    /// GNDQL query source string.
    #[serde(default)]
    pub query: Option<String>,
    /// Fleet index directory path.
    #[serde(default)]
    pub index_dir: Option<String>,
    /// Alias for `index_dir`.
    #[serde(default)]
    pub dir: Option<String>,
    /// Run CWE scan in `fleet` mode.
    #[serde(default)]
    pub cwe_scan: Option<bool>,
    /// Target CFG block ID.
    #[serde(default)]
    pub target_block: Option<u64>,
    /// Enable F1->F3 concrete promotion.
    #[serde(default)]
    pub promote_f3: Option<bool>,
    /// Enable Z3 SMT backend (forbidden under `--secure`).
    #[serde(default)]
    pub use_z3: Option<bool>,
    /// Alias for `use_z3`.
    #[serde(default)]
    pub z3: Option<bool>,
    /// Enable Bitwuzla SMT backend (forbidden under `--secure`).
    #[serde(default)]
    pub use_bitwuzla: Option<bool>,
    /// Alias for `use_bitwuzla`.
    #[serde(default)]
    pub bitwuzla: Option<bool>,
    /// Deduplicate findings by Jaccard token similarity.
    #[serde(default)]
    pub dedup: Option<bool>,
    /// Jaccard similarity threshold (`0.0..=1.0`).
    #[serde(default)]
    pub dedup_threshold: Option<f64>,
    /// Ground backticked finding identifiers against function symbols, disassembly/Mid-IR, or decompiled output (when allowed).
    #[serde(default)]
    pub ground_identifiers: Option<bool>,
    /// Target function selector.
    #[serde(default)]
    pub func: Option<FuncSelector>,
    /// Target address.
    #[serde(default)]
    pub addr: Option<HexAddr>,
    /// Live seed state for `symbex_snapshot`.
    #[serde(default)]
    #[schemars(with = "Option<SchemaObject>")]
    pub seed: Option<LiveSeedState>,
    /// Register names marked symbolic in `symbex_snapshot`.
    #[serde(default)]
    pub symbolic_regs: Option<Vec<String>>,
    /// Memory ranges marked symbolic in `symbex_snapshot`.
    #[serde(default)]
    #[schemars(with = "Option<SchemaArray>")]
    pub symbolic_mem_ranges: Option<Vec<SymbolicMemRange>>,
    /// Replay witness verification toggle.
    #[serde(default)]
    pub verify_replay: Option<bool>,
    /// Symbol-name hash algorithm (`ror13|djb2|fnv1a32|murmur3_32`).
    #[serde(default)]
    pub algo: Option<String>,
    /// 32-bit symbol-name hash target value.
    #[serde(default)]
    pub hash: Option<u64>,
    /// Maximum prefix byte window ahead of each tail instruction for `rop` (`1..=64`).
    #[serde(default, alias = "max_prefix")]
    #[schemars(range(min = 1, max = 64))]
    pub max_prefix_bytes: Option<usize>,
    /// Maximum gadgets returned by `rop` (`1..=100000`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 100_000))]
    pub max_gadgets: Option<usize>,
    /// Restrict `rop` (default `true`) or `crypto_scan` (default `false`) to executable segments.
    #[serde(default)]
    pub executable_only: Option<bool>,
    /// Artifact URI for SARIF export.
    #[serde(default)]
    pub binary_uri: Option<String>,
    /// CPG slice direction for `cpg_slice` (`backward|forward|both`, default `backward`).
    #[serde(default)]
    #[schemars(with = "Option<String>")]
    pub direction: Option<CpgSliceDir>,
    /// Maximum CPG slice hop distance (`0..=64`, default 3).
    #[serde(default)]
    pub max_hops: Option<usize>,
    /// Maximum CPG slice nodes (default 256).
    #[serde(default)]
    pub max_nodes: Option<usize>,
    /// Maximum CPG slice edges (default 1024).
    #[serde(default)]
    pub max_edges: Option<usize>,
    /// Maximum concolic paths (`1..=10000`).
    #[serde(default)]
    pub max_paths: Option<usize>,
    /// Maximum concolic depth (`1..=512`).
    #[serde(default)]
    pub max_depth: Option<usize>,
    /// Solver timeout in milliseconds (`1..=30000`).
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Maximum GNDQL fixpoint iterations (`1..=10000`).
    #[serde(default)]
    pub max_iterations: Option<usize>,
    /// Maximum derived GNDQL facts (`1..=1000000`).
    #[serde(default)]
    pub max_facts: Option<usize>,
    /// Pagination cursor.
    #[serde(default)]
    pub cursor: Option<String>,
    /// Maximum results (`1..=10000`).
    #[serde(default)]
    #[schemars(range(min = 1, max = 10000))]
    pub limit: Option<usize>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Action selector for the MCP v2 `verify` composite tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum VerifyAction {
    /// Run F0..F5 verification rungs.
    #[default]
    #[serde(alias = "verify_rungs")]
    Rungs,
    /// Run sandboxed L0/L1/L2 recompilation verification.
    Recomp,
}

/// Policy-narrowed `verify` action enum under `--no-decompile`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum VerifyRungsOnlyAction {
    /// Run F0..F5 verification rungs only.
    #[default]
    Rungs,
}

/// Build profile selector for `verify(action="recomp")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum BuildProfileArg {
    /// Faithful C11 + Rust profile.
    Faithful,
    /// C11 profile.
    C11,
    /// Rust Edition 2024 profile.
    Rust2024,
}

/// Strongly-typed parameters for the MCP v2 `verify` composite tool.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct VerifyArgs {
    /// Verification action (`rungs|recomp`).
    pub action: VerifyAction,
    /// Rung names (`["f0", "f1", ...]` or `"f0,f1"`).
    #[schemars(with = "Option<Vec<String>>")]
    pub rungs: Option<RungsInput>,
    /// Target function selector.
    pub func: Option<FuncSelector>,
    /// Candidate function selector for equivalence rungs.
    pub cand_func: Option<FuncSelector>,
    /// Optional pinned spans for candidate equivalence.
    #[schemars(with = "Option<SchemaArray>")]
    pub cand_spans: Option<Vec<PinnedSpan>>,
    /// Enable Z3 solver (forbidden under `--secure`).
    pub use_z3: Option<bool>,
    /// Alias for `use_z3`.
    pub z3: Option<bool>,
    /// `F3` differential input vectors (`{"args": {"arg0": 1}}`); defaults are used when empty.
    #[schemars(with = "Option<SchemaArray>")]
    pub f3_inputs: Option<Vec<DiffInput>>,
    /// Per-run instruction budget for `F3`/`F4` (`1..=50000000`).
    pub max_insns: Option<u64>,
    /// `F4` TTD checkpoint interval (instructions).
    pub f4_checkpoint_interval: Option<u64>,
    /// Pre-recorded `F4` TTD parity runs (`{"orig": {...}, "cand": {...}}`).
    #[schemars(with = "Option<SchemaObject>")]
    pub f4_parity: Option<F4ParityPair>,
    /// Build profile for `recomp`.
    #[schemars(with = "Option<BuildProfileArg>")]
    pub profile: Option<String>,
    /// Acknowledge unverified source inputs in `recomp`.
    pub unverified_source: Option<bool>,
    /// Optional C compiler path.
    pub cc_path: Option<String>,
    /// Optional rustc sysroot path.
    pub rustc_sysroot: Option<String>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Policy-narrowed schema projection of [`VerifyArgs`] under `--no-decompile`.
#[derive(Clone, Debug, JsonSchema)]
pub struct VerifyNoDecompSchema {
    /// Allowed verification actions (`["rungs"]`).
    pub action: VerifyRungsOnlyAction,
    /// Rung names.
    pub rungs: Option<Vec<String>>,
    /// Target function selector.
    pub func: Option<FuncSelector>,
    /// Candidate function selector.
    pub cand_func: Option<FuncSelector>,
    /// Enable Z3 solver.
    pub use_z3: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}
