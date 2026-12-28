// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed argument and response DTOs for `--profile=ghidra-compat`.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::mcp_types::{
    BinaryInputArgs, BudgetArgs, FuncSelector, HexAddr, SchemaAny, SchemaArray,
};
use crate::mcp_v2_args::{ProtoParamInput, RungsInput};
use crate::session::MutationOutcome;
use crate::types_parse::TypeSpec;

/// Strongly-typed parameter struct accepting Ghidra-compatibility route arguments.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct GhidraCompatArgs {
    /// Target address (`addr` or `address`).
    pub addr: Option<HexAddr>,
    /// Ghidra alias for `addr`.
    pub address: Option<HexAddr>,
    /// Function selector (`func`, `function_name`, `function_address`).
    pub func: Option<FuncSelector>,
    /// Ghidra alias for `func`.
    pub function_name: Option<FuncSelector>,
    /// Ghidra alias for `func`.
    pub function_address: Option<FuncSelector>,
    /// Symbol / function name.
    pub name: Option<String>,
    /// Ghidra alias for `name` (used in `rename_*`).
    pub new_name: Option<String>,
    /// Original name (used in `rename_function` / `rename_variable`).
    pub old_name: Option<String>,
    /// Local variable name (`rename_variable` / `set_local_variable_type`).
    pub var_name: Option<String>,
    /// Ghidra alias for `var_name`.
    pub variable_name: Option<String>,
    /// Comment text.
    pub text: Option<String>,
    /// Ghidra alias for `text`.
    pub comment: Option<String>,
    /// Annotation key.
    pub key: Option<String>,
    /// Symbol kind (`function|data|import|export|label|unknown`).
    pub kind: Option<String>,
    /// Byte length for `read_memory` / `get_bytes`.
    pub len: Option<usize>,
    /// Ghidra alias for `len`.
    pub length: Option<usize>,
    /// Byte size (or `len` alias for `read_memory`).
    pub size: Option<u64>,
    /// Target program/session ID (`target` or `program`).
    pub target: Option<String>,
    /// Ghidra alias for `target`.
    pub program: Option<String>,
    /// Substring filter (`filter`, `query_filter`, `pattern`).
    pub filter: Option<String>,
    /// Ghidra alias for `filter`.
    pub query_filter: Option<String>,
    /// Ghidra alias for `filter`.
    pub pattern: Option<String>,
    /// Pagination cursor.
    pub cursor: Option<String>,
    /// Page size limit.
    pub limit: Option<usize>,
    /// Minimum string length.
    pub min_len: Option<usize>,
    /// Minimum function size.
    pub min_size: Option<u64>,
    /// Instruction count for disassembly/P-Code.
    pub count: Option<usize>,
    /// Binary input source (`path`, `hex`, `base64`).
    #[serde(flatten)]
    pub input: BinaryInputArgs,
    /// Optional architecture override.
    pub arch: Option<String>,
    /// Optional endianness override.
    pub endian: Option<String>,
    /// Optional base load address.
    pub base: Option<HexAddr>,
    /// Auto-attach ISA on `load_program`.
    pub auto_isa: Option<bool>,
    /// Decompilation format (`c|rs`).
    pub format: Option<String>,
    /// Function prefix for `export_decompiled_*`.
    pub fn_prefix: Option<String>,
    /// Emit `main` wrapper for `export_decompiled_rs`.
    pub emit_main_wrapper: Option<bool>,
    /// Include header for `export_decompiled_c`.
    pub include_header: Option<bool>,
    /// Include source for `export_decompiled_*`.
    pub include_source: Option<bool>,
    /// Type spec (`type`, `new_type`, `data_type`).
    #[serde(rename = "type")]
    #[schemars(with = "Option<SchemaAny>")]
    pub ty: Option<TypeSpec>,
    /// Ghidra alias for `type` in `set_local_variable_type`.
    #[schemars(with = "Option<SchemaAny>")]
    pub new_type: Option<TypeSpec>,
    /// Alternative Ghidra alias for `type`.
    #[schemars(with = "Option<SchemaAny>")]
    pub data_type: Option<TypeSpec>,
    /// 0-based parameter index for `set_local_variable_type`.
    pub param_index: Option<usize>,
    /// 0-based stack-slot index for `set_local_variable_type`.
    pub slot_index: Option<usize>,
    /// Target symbol name for `set_local_variable_type`.
    pub symbol: Option<String>,
    /// Ghidra C-string prototype (`"int foo(int a, char *b)"`) for `set_function_prototype`.
    pub prototype: Option<String>,
    /// Return type for `set_function_prototype`.
    #[schemars(with = "Option<SchemaAny>")]
    pub ret: Option<TypeSpec>,
    /// Parameter specs for `set_function_prototype`.
    #[schemars(with = "Option<SchemaArray>")]
    pub params: Option<Vec<ProtoParamInput>>,
    /// Variadic flag for `set_function_prototype`.
    pub variadic: Option<bool>,
    /// Calling convention for `set_function_prototype`.
    pub calling_conv: Option<String>,
    /// GNDQL query string for `run_query`.
    pub query: Option<String>,
    /// Promote F1->F3 for `scan_vulnerabilities` / `export_sarif`.
    pub promote_f3: Option<bool>,
    /// Enable Z3 solver (forbidden under `--secure`).
    pub use_z3: Option<bool>,
    /// Alias for `use_z3`.
    pub z3: Option<bool>,
    /// Enable Bitwuzla solver (forbidden under `--secure`).
    pub use_bitwuzla: Option<bool>,
    /// Alias for `use_bitwuzla`.
    pub bitwuzla: Option<bool>,
    /// Artifact URI for `export_sarif`.
    pub binary_uri: Option<String>,
    /// Verification rungs for `verify_project`.
    #[schemars(with = "Option<Vec<String>>")]
    pub rungs: Option<RungsInput>,
    /// Candidate function for `verify_project`.
    pub cand_func: Option<FuncSelector>,
    /// Diff target A / B / mode.
    pub target_a: Option<String>,
    /// Diff target B.
    pub target_b: Option<String>,
    /// Diff mode (`fast|bsim`).
    pub mode: Option<String>,
    /// Emulation entry / max_insns / regs / use_jit.
    pub entry: Option<HexAddr>,
    /// Maximum instructions for `emulate_function`.
    pub max_insns: Option<u64>,
    /// Initial register map for `emulate_function`.
    pub regs: Option<BTreeMap<String, HexAddr>>,
    /// Enable JIT for `emulate_function` (forbidden under `--secure`).
    pub use_jit: Option<bool>,
    /// Alias for `use_jit`.
    pub jit: Option<bool>,
    /// Shared budget & compaction arguments.
    #[serde(flatten)]
    pub budget: BudgetArgs,
}

/// Typed response for `list_classes` / `list_namespaces`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct GhidraScopesResponse {
    pub kind: &'static str,
    pub items: Vec<String>,
    pub total: usize,
    pub next_cursor: Option<String>,
    pub truncated: bool,
}

/// Single cross-reference item inside [`GhidraXrefsResponse`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct GhidraXrefItem {
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reloc_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_func: Option<String>,
    pub from: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub to: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// Typed response for `get_xrefs_to` / `get_xrefs_from`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct GhidraXrefsResponse {
    pub direction: &'static str,
    pub addr: String,
    pub count: usize,
    pub xrefs: Vec<GhidraXrefItem>,
}

/// Typed response for `rename_variable`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct GhidraRenameVarResponse {
    pub func: String,
    pub entry: String,
    pub old_name: String,
    pub new_name: String,
    pub stored_as: String,
    pub outcome: MutationOutcome,
}
