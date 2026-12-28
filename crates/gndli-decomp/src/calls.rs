//! Call-graph SCC wavefront scheduling, trivial-function fast path, ABI/prototype recovery
//! from `.cspec` [`CallingConvSpec`] and [`ProgramView`], and variadic format-string parsing.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, ArchId, ProgramView, ProvenanceKind, SymbolKind, TypeDef, TypeId, Varnode,
};
use gndli_lift::LiftedFunction;
use gndli_sleigh::{CallingConvSpec, CompiledIsa, StorageLocation};
use serde::{Deserialize, Serialize};

use crate::ast::{AstType, AstVar, sanitize_c_ident};
use crate::calls_fmt::{builtin_libc_proto, is_float_reg_name};
pub use crate::calls_fmt::{
    classify_trivial_lifted, is_scanf_family, parse_format_string, recover_variadic_args,
    variadic_fmt_arg_index,
};
use crate::export::type_id_to_ast;

/// Fast-path classification of trivial routines (PLT stubs, thunks, nops, getters/setters).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrivialKind {
    /// Non-trivial function requiring full decompilation.
    Normal,
    /// Empty / no-op routine returning immediately without side effects.
    Nop,
    /// PLT / external import stub forwarding to `target` (when statically resolved).
    PltStub {
        /// Optional resolved target address.
        target: Option<Address>,
    },
    /// Single-jump tail-call forwarding thunk to `target`.
    JumpThunk {
        /// Direct or indirect target address (if known).
        target: Option<Address>,
    },
    /// Trivial field getter returning `*(param1 + offset)`.
    Getter {
        /// Constant byte offset loaded relative to the first argument.
        offset: u64,
        /// Load width in bytes.
        size: u32,
    },
    /// Trivial field setter storing `param2` into `*(param1 + offset)`.
    Setter {
        /// Constant byte offset stored relative to the first argument.
        offset: u64,
        /// Store width in bytes.
        size: u32,
    },
}

/// Resolved calling-convention register and stack sets derived from `.cspec` (with clean
/// built-in fallback tables for SysV AMD64, AAPCS64, AAPCS, and RV64 LP64D).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbiInfo {
    /// Calling convention name (e.g. `"SysV"`, `"AAPCS64"`, `"__stdcall"`).
    pub name: String,
    /// Ordered integer/pointer argument register names (canonical `.cspec` order).
    pub int_arg_regs: Vec<String>,
    /// Ordered floating-point argument register names.
    pub float_arg_regs: Vec<String>,
    /// Ordered integer/pointer return register names.
    pub int_ret_regs: Vec<String>,
    /// Ordered floating-point return register names.
    pub float_ret_regs: Vec<String>,
    /// Callee-saved (`unaffected`) register names (lowercase normalized for matching).
    pub unaffected: BTreeSet<String>,
    /// Caller-saved (`killedbycall`) register names (lowercase normalized).
    pub killed_by_call: BTreeSet<String>,
    /// Stack pointer register name (lowercase normalized).
    pub stack_pointer: Option<String>,
    /// Frame pointer register name (lowercase normalized).
    pub frame_pointer: Option<String>,
    /// Link/return-address register name (lowercase normalized, if register-based).
    pub return_addr_reg: Option<String>,
    /// Stack pointer shift at call entry (e.g. 8 on x86_64 for pushed return address).
    pub stack_shift: i64,
    /// Pointer/word width in bits.
    pub ptr_bits: u16,
    /// Byte intervals `(offset, end_offset)` in the register space that belong to `unaffected`
    /// registers (or stack/frame pointer) so sub-registers are also filtered deterministically.
    pub unaffected_ranges: Vec<(u64, u64)>,
}

impl AbiInfo {
    /// Build [`AbiInfo`] for `isa` using an optional named `.cspec` convention (falling back
    /// to `isa.default_calling_conv()`, then the first prototype, then the ISA's canonical
    /// built-in ABI convention).
    #[must_use]
    pub fn from_isa(isa: &CompiledIsa, conv_name: Option<&str>) -> Self {
        let info = isa.info();
        let ptr_bits = (info.addr_bits.clamp(8, 64)) as u16;
        let spec: Option<&CallingConvSpec> = conv_name
            .and_then(|n| isa.calling_convs().get(n))
            .or_else(|| isa.default_calling_conv())
            .or_else(|| isa.calling_convs().values().next());

        let eff_conv = conv_name.or_else(|| spec.map(|s| s.name.as_str()));
        let mut abi = if let Some(cs) = spec {
            Self::from_cspec(cs, ptr_bits, info.arch)
        } else {
            Self::builtin_for_arch_and_cc(info.arch, ptr_bits, eff_conv)
        };

        if abi.stack_pointer.is_none() {
            abi.stack_pointer = info.stack_pointer.as_ref().map(|s| s.to_ascii_lowercase());
        }
        let is_win64_spec = info.arch == ArchId::X86_64
            && (eff_conv.is_some_and(Self::is_win64_conv_name)
                || abi
                    .int_arg_regs
                    .first()
                    .is_some_and(|r| r.eq_ignore_ascii_case("rcx")));
        let builtin = if is_win64_spec {
            Self::builtin_win64()
        } else {
            Self::builtin_for_arch(info.arch, ptr_bits)
        };
        // Populate fallback arg/ret regs if a minimal synthetic `.cspec` left them empty.
        if abi.int_arg_regs.is_empty() && abi.float_arg_regs.is_empty() {
            abi.int_arg_regs = builtin.int_arg_regs.clone();
            abi.float_arg_regs = builtin.float_arg_regs.clone();
        }
        if abi.int_ret_regs.is_empty() && abi.float_ret_regs.is_empty() {
            abi.int_ret_regs = builtin.int_ret_regs.clone();
            abi.float_ret_regs = builtin.float_ret_regs.clone();
        }
        // Ensure canonical callee-saved registers & frame pointer are included for clean trimming.
        for reg in builtin.unaffected {
            abi.unaffected.insert(reg);
        }
        if abi.frame_pointer.is_none() {
            abi.frame_pointer = builtin.frame_pointer;
        }
        if abi.return_addr_reg.is_none() {
            abi.return_addr_reg = builtin.return_addr_reg;
        }

        // Resolve register byte ranges for sub-register-aware `unaffected` filtering.
        let mut ranges = Vec::new();
        for def in info.registers.all() {
            let lower = def.name.to_ascii_lowercase();
            let is_saved = abi.unaffected.contains(&lower)
                || abi.stack_pointer.as_deref() == Some(lower.as_str())
                || abi.frame_pointer.as_deref() == Some(lower.as_str())
                || abi.return_addr_reg.as_deref() == Some(lower.as_str());
            if is_saved {
                ranges.push((def.offset, def.end_offset()));
            }
        }
        ranges.sort();
        ranges.dedup();
        abi.unaffected_ranges = ranges;
        abi
    }

    fn from_cspec(cs: &CallingConvSpec, ptr_bits: u16, arch: ArchId) -> Self {
        let mut abi = Self {
            name: cs.name.clone(),
            stack_pointer: cs.stack_pointer.as_ref().map(|s| s.to_ascii_lowercase()),
            stack_shift: cs.stack_shift,
            ptr_bits,
            ..Self::default()
        };
        let mut seen_int = BTreeSet::new();
        let mut seen_flt = BTreeSet::new();
        for p in &cs.params {
            if let StorageLocation::Register { name } = &p.location {
                let lower = name.to_ascii_lowercase();
                if arch == ArchId::Aarch64 && lower == "x8" {
                    continue; // AAPCS64 indirect-result (`hiddenret`) register, not arg 0
                }
                let is_float = p
                    .metatype
                    .as_deref()
                    .is_some_and(|m| m.eq_ignore_ascii_case("float"))
                    || is_float_reg_name(&lower);
                if is_float {
                    if seen_flt.insert(lower) {
                        abi.float_arg_regs.push(name.clone());
                    }
                } else if seen_int.insert(lower) {
                    abi.int_arg_regs.push(name.clone());
                }
            }
        }
        let mut seen_ri = BTreeSet::new();
        let mut seen_rf = BTreeSet::new();
        for r in &cs.returns {
            if let StorageLocation::Register { name } = &r.location {
                let lower = name.to_ascii_lowercase();
                let is_float = r
                    .metatype
                    .as_deref()
                    .is_some_and(|m| m.eq_ignore_ascii_case("float"))
                    || is_float_reg_name(&lower);
                if is_float {
                    if seen_rf.insert(lower) {
                        abi.float_ret_regs.push(name.clone());
                    }
                } else if seen_ri.insert(lower) {
                    abi.int_ret_regs.push(name.clone());
                }
            }
        }
        for loc in &cs.unaffected {
            if let StorageLocation::Register { name } = loc {
                abi.unaffected.insert(name.to_ascii_lowercase());
            }
        }
        for loc in &cs.killed_by_call {
            if let StorageLocation::Register { name } = loc {
                abi.killed_by_call.insert(name.to_ascii_lowercase());
            }
        }
        for loc in &cs.return_address {
            if let StorageLocation::Register { name } = loc {
                abi.return_addr_reg = Some(name.to_ascii_lowercase());
            }
        }
        if abi.name.is_empty() {
            abi.name = format!("{arch:?}");
        }
        abi
    }

    /// Return `true` when `name` denotes the 64-bit Windows (`RCX, RDX, R8, R9`) ABI.
    #[must_use]
    pub fn is_win64_conv_name(name: &str) -> bool {
        crate::calls_fmt::is_win64_conv_name(name)
    }

    /// Canonical Microsoft x64 (Win64) calling convention (`RCX, RDX, R8, R9`, `XMM0..XMM3`).
    #[must_use]
    pub fn builtin_win64() -> Self {
        crate::calls_fmt::builtin_win64_abi()
    }

    /// Built-in ABI table honoring an optional calling-convention name (selecting Win64 on x86_64).
    #[must_use]
    pub fn builtin_for_arch_and_cc(arch: ArchId, ptr_bits: u16, conv_name: Option<&str>) -> Self {
        if arch == ArchId::X86_64 && conv_name.is_some_and(Self::is_win64_conv_name) {
            Self::builtin_win64()
        } else {
            Self::builtin_for_arch(arch, ptr_bits)
        }
    }

    /// Built-in ABI table inferred from `view`'s architecture and any recorded calling convention.
    #[must_use]
    pub fn builtin_for_view(view: &ProgramView) -> Self {
        crate::calls_fmt::builtin_for_view_abi(view)
    }

    /// Clean-room canonical ABI defaults for Wave 1–2 ISAs when `.cspec` is absent.
    #[must_use]
    pub fn builtin_for_arch(arch: ArchId, ptr_bits: u16) -> Self {
        let to_vec = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect();
        let to_set = |xs: &[&str]| xs.iter().map(|s| s.to_ascii_lowercase()).collect();
        match arch {
            ArchId::X86_64 => Self {
                name: "SysV_AMD64".to_string(),
                int_arg_regs: to_vec(&["RDI", "RSI", "RDX", "RCX", "R8", "R9"]),
                float_arg_regs: to_vec(&[
                    "XMM0", "XMM1", "XMM2", "XMM3", "XMM4", "XMM5", "XMM6", "XMM7",
                ]),
                int_ret_regs: to_vec(&["RAX", "RDX"]),
                float_ret_regs: to_vec(&["XMM0", "XMM1"]),
                unaffected: to_set(&[
                    "rbx", "ebx", "bx", "bl", "rbp", "ebp", "bp", "r12", "r12d", "r13", "r13d",
                    "r14", "r14d", "r15", "r15d", "rsp", "esp", "df",
                ]),
                killed_by_call: to_set(&[
                    "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11",
                ]),
                stack_pointer: Some("rsp".to_string()),
                frame_pointer: Some("rbp".to_string()),
                return_addr_reg: None,
                stack_shift: 8,
                ptr_bits: 64,
                unaffected_ranges: Vec::new(),
            },
            ArchId::X86 => Self {
                name: "cdecl".to_string(),
                int_arg_regs: Vec::new(),
                float_arg_regs: Vec::new(),
                int_ret_regs: to_vec(&["EAX", "EDX"]),
                float_ret_regs: to_vec(&["ST0"]),
                unaffected: to_set(&["ebx", "esi", "edi", "ebp", "esp", "df"]),
                killed_by_call: to_set(&["eax", "ecx", "edx"]),
                stack_pointer: Some("esp".to_string()),
                frame_pointer: Some("ebp".to_string()),
                return_addr_reg: None,
                stack_shift: 4,
                ptr_bits: 32,
                unaffected_ranges: Vec::new(),
            },
            ArchId::Aarch64 => Self {
                name: "AAPCS64".to_string(),
                int_arg_regs: to_vec(&["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]),
                float_arg_regs: to_vec(&["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"]),
                int_ret_regs: to_vec(&["x0", "x1"]),
                float_ret_regs: to_vec(&["d0", "d1"]),
                unaffected: to_set(&[
                    "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29",
                    "x30", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27", "w28",
                    "w29", "w30", "sp", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15",
                ]),
                killed_by_call: to_set(&[
                    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11",
                    "x12", "x13", "x14", "x15", "x16", "x17",
                ]),
                stack_pointer: Some("sp".to_string()),
                frame_pointer: Some("x29".to_string()),
                return_addr_reg: Some("x30".to_string()),
                stack_shift: 0,
                ptr_bits: 64,
                unaffected_ranges: Vec::new(),
            },
            ArchId::Arm | ArchId::Thumb => Self {
                name: "AAPCS".to_string(),
                int_arg_regs: to_vec(&["r0", "r1", "r2", "r3"]),
                float_arg_regs: to_vec(&["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"]),
                int_ret_regs: to_vec(&["r0", "r1"]),
                float_ret_regs: to_vec(&["d0"]),
                unaffected: to_set(&[
                    "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "sp", "r13", "lr", "r14",
                    "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15",
                ]),
                killed_by_call: to_set(&["r0", "r1", "r2", "r3", "r12", "ip"]),
                stack_pointer: Some("sp".to_string()),
                frame_pointer: Some("r11".to_string()),
                return_addr_reg: Some("lr".to_string()),
                stack_shift: 0,
                ptr_bits: 32,
                unaffected_ranges: Vec::new(),
            },
            ArchId::Riscv64 | ArchId::Riscv32 => Self {
                name: "LP64D".to_string(),
                int_arg_regs: to_vec(&["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"]),
                float_arg_regs: to_vec(&["fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7"]),
                int_ret_regs: to_vec(&["a0", "a1"]),
                float_ret_regs: to_vec(&["fa0", "fa1"]),
                unaffected: to_set(&[
                    "s0", "fp", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
                    "sp", "gp", "tp", "ra", "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7",
                    "fs8", "fs9", "fs10", "fs11",
                ]),
                killed_by_call: to_set(&[
                    "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "a3", "a4", "a5",
                    "a6", "a7",
                ]),
                stack_pointer: Some("sp".to_string()),
                frame_pointer: Some("s0".to_string()),
                return_addr_reg: Some("ra".to_string()),
                stack_shift: 0,
                ptr_bits: if arch == ArchId::Riscv32 { 32 } else { 64 },
                unaffected_ranges: Vec::new(),
            },
            _ => Self {
                name: "generic".to_string(),
                ptr_bits,
                ..Self::default()
            },
        }
    }

    /// Return `true` if `reg_name` is a callee-saved / frame / stack / link register.
    #[must_use]
    pub fn is_unaffected_name(&self, reg_name: &str) -> bool {
        let lower = reg_name.to_ascii_lowercase();
        self.unaffected.contains(&lower)
            || self.stack_pointer.as_deref() == Some(lower.as_str())
            || self.frame_pointer.as_deref() == Some(lower.as_str())
            || self.return_addr_reg.as_deref() == Some(lower.as_str())
    }

    /// Return `true` if register-space varnode `vn` overlaps any `unaffected` register range.
    #[must_use]
    pub fn is_unaffected_varnode(&self, isa: &CompiledIsa, vn: Varnode) -> bool {
        let info = isa.info();
        if vn.space != info.register_space {
            return false;
        }
        let vn_end = vn.offset.saturating_add(u64::from(vn.size));
        for &(start, end) in &self.unaffected_ranges {
            if start >= vn_end {
                break;
            }
            if end > vn.offset {
                return true;
            }
        }
        if let Some(def) = info.registers.enclosing(vn) {
            return self.is_unaffected_name(&def.name);
        }
        false
    }

    /// Map a register varnode to its 0-based integer argument index (if it matches or is a
    /// sub-register of one of `int_arg_regs`).
    #[must_use]
    pub fn int_arg_index(&self, isa: &CompiledIsa, vn: Varnode) -> Option<usize> {
        let info = isa.info();
        if vn.space != info.register_space {
            return None;
        }
        for (idx, reg_name) in self.int_arg_regs.iter().enumerate() {
            if let Some(arg_def) = info.registers.by_name(reg_name) {
                let vn_end = vn.offset.saturating_add(u64::from(vn.size));
                if vn.offset >= arg_def.offset && vn_end <= arg_def.end_offset() {
                    return Some(idx);
                }
            }
        }
        None
    }

    /// Map a register varnode to its 0-based integer return index.
    #[must_use]
    pub fn int_ret_index(&self, isa: &CompiledIsa, vn: Varnode) -> Option<usize> {
        let info = isa.info();
        if vn.space != info.register_space {
            return None;
        }
        for (idx, reg_name) in self.int_ret_regs.iter().enumerate() {
            if let Some(ret_def) = info.registers.by_name(reg_name) {
                let vn_end = vn.offset.saturating_add(u64::from(vn.size));
                if vn.offset >= ret_def.offset && vn_end <= ret_def.end_offset() {
                    return Some(idx);
                }
            }
        }
        None
    }
}

/// Recovered function prototype (from `ProgramDb` or `.cspec`-guided live-in/out inference).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveredProto {
    /// Sanitized function name.
    pub name: String,
    /// Return type.
    pub ret_ty: AstType,
    /// Optional `ProgramDb` return `TypeId`.
    pub ret_type_id: Option<TypeId>,
    /// Formal parameters in ABI order.
    pub params: Vec<AstVar>,
    /// Whether the function accepts variadic arguments.
    pub variadic: bool,
    /// Calling convention name.
    pub calling_conv: String,
    /// `true` when sourced directly from a `HARD` `ProgramDb` prototype (DWARF/user/agent).
    pub is_authoritative: bool,
}

/// Resolve a callee prototype from `ProgramView` (`Function.signature`, falling back to
/// `Symbol.ty` for import-only symbols) when present, else synthesize a known libc signature or
/// `None`.
#[must_use]
pub fn resolve_known_proto(
    view: &ProgramView,
    addr: Option<Address>,
    name: &str,
    abi: &AbiInfo,
) -> Option<RecoveredProto> {
    if let Some(func) = addr
        .and_then(|a| view.function_at(a))
        .or_else(|| view.function_by_name(name))
        && let Some(sig_id) = func.signature
    {
        let is_defined = !func.is_thunk
            && view
                .segment_at(func.entry)
                .is_some_and(|s| s.perms.contains(gndli_core::Perms::EXECUTE));
        if let Some(proto) = proto_from_type_id(
            view,
            sig_id,
            &func.name,
            func.entry,
            is_defined,
            func.provenance.kind,
            abi,
        ) {
            return Some(proto);
        }
    }

    // Check `Symbol.ty` for import-only / GOT / archive-typed symbols lacking a `Function` record.
    let at_syms = addr.map(|a| view.symbols_at(a)).unwrap_or_default();
    let by_name_syms = if name.is_empty() {
        Vec::new()
    } else {
        view.symbols_by_name(name)
    };
    for sym in at_syms.into_iter().chain(by_name_syms) {
        if !matches!(sym.kind, SymbolKind::Function | SymbolKind::Import) {
            continue;
        }
        let Some(ty_id) = sym.ty else {
            continue;
        };
        let is_defined = sym.kind != SymbolKind::Import
            && view.function_at(sym.addr).is_some_and(|f| !f.is_thunk)
            && view
                .segment_at(sym.addr)
                .is_some_and(|s| s.perms.contains(gndli_core::Perms::EXECUTE));
        let raw_name = if sym.name.is_empty() {
            name
        } else {
            sym.name.as_str()
        };
        if let Some(proto) = proto_from_type_id(
            view,
            ty_id,
            raw_name,
            sym.addr,
            is_defined,
            sym.provenance.kind,
            abi,
        ) {
            return Some(proto);
        }
    }

    builtin_libc_proto(name, abi)
}

fn proto_from_type_id(
    view: &ProgramView,
    ty_id: TypeId,
    raw_name: &str,
    entry: Address,
    is_defined: bool,
    prov: ProvenanceKind,
    abi: &AbiInfo,
) -> Option<RecoveredProto> {
    let store = view.types();
    let resolved = store.resolve_typedefs(ty_id).unwrap_or(ty_id);
    let func_tid = match store.get(resolved)? {
        TypeDef::Pointer { pointee, .. } => store.resolve_typedefs(*pointee).unwrap_or(*pointee),
        _ => resolved,
    };
    let TypeDef::FuncProto {
        ret,
        params,
        variadic,
        calling_conv,
    } = store.get(func_tid)?
    else {
        return None;
    };
    let has_agg = crate::calls_fmt::is_by_val_aggregate(store, *ret)
        || params
            .iter()
            .any(|p| crate::calls_fmt::is_by_val_aggregate(store, p.ty));
    if has_agg || (*variadic && is_defined) {
        return None;
    }
    let ast_params = params
        .iter()
        .enumerate()
        .map(|(i, p)| AstVar {
            name: p
                .name
                .as_deref()
                .map(|n| sanitize_c_ident(n, &format!("param_{}", i + 1)))
                .unwrap_or_else(|| format!("param_{}", i + 1)),
            ty: type_id_to_ast(store, p.ty),
            type_id: Some(p.ty),
            stack_offset: None,
        })
        .collect();
    let is_auth = matches!(
        prov,
        ProvenanceKind::User | ProvenanceKind::Agent | ProvenanceKind::Loader
    );
    Some(RecoveredProto {
        name: sanitize_c_ident(raw_name, &format!("sub_{:x}", entry.offset)),
        ret_ty: type_id_to_ast(store, *ret),
        ret_type_id: Some(*ret),
        params: ast_params,
        variadic: *variadic,
        calling_conv: calling_conv.clone().unwrap_or_else(|| abi.name.clone()),
        is_authoritative: is_auth,
    })
}

/// Iterative Tarjan's strongly connected components (SCC) condensation over a call graph.
///
/// Returns SCCs in **bottom-up (leaves-first / reverse topological)** order so callees are
/// always processed before their callers. Every SCC and traversal order is sorted
/// deterministically using `BTreeMap`/`BTreeSet`.
#[must_use]
pub fn tarjan_call_graph_wavefront(
    call_graph: &BTreeMap<Address, BTreeSet<Address>>,
) -> Vec<Vec<Address>> {
    struct Frame {
        node: Address,
        callees: Vec<Address>,
        idx: usize,
    }

    let mut next_index = 0u32;
    let mut indices: BTreeMap<Address, u32> = BTreeMap::new();
    let mut lowlink: BTreeMap<Address, u32> = BTreeMap::new();
    let mut on_stack: BTreeSet<Address> = BTreeSet::new();
    let mut tarjan_stack: Vec<Address> = Vec::new();
    let mut waves: Vec<Vec<Address>> = Vec::new();

    for &start in call_graph.keys() {
        if indices.contains_key(&start) {
            continue;
        }
        let mut stack = Vec::new();
        indices.insert(start, next_index);
        lowlink.insert(start, next_index);
        next_index += 1;
        tarjan_stack.push(start);
        on_stack.insert(start);
        let init_callees = call_graph
            .get(&start)
            .map_or_else(Vec::new, |s| s.iter().copied().collect());
        stack.push(Frame {
            node: start,
            callees: init_callees,
            idx: 0,
        });

        while let Some(frame) = stack.last_mut() {
            if frame.idx < frame.callees.len() {
                let w = frame.callees[frame.idx];
                frame.idx += 1;
                let v = frame.node;
                if !call_graph.contains_key(&w) {
                    continue;
                }
                if let std::collections::btree_map::Entry::Vacant(e) = indices.entry(w) {
                    e.insert(next_index);
                    lowlink.insert(w, next_index);
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack.insert(w);
                    let wc = call_graph
                        .get(&w)
                        .map_or_else(Vec::new, |s| s.iter().copied().collect());
                    stack.push(Frame {
                        node: w,
                        callees: wc,
                        idx: 0,
                    });
                } else if on_stack.contains(&w) {
                    let w_idx = indices[&w];
                    let v_low = lowlink[&v];
                    if w_idx < v_low {
                        lowlink.insert(v, w_idx);
                    }
                }
            } else {
                let v = frame.node;
                stack.pop();
                if let Some(parent) = stack.last() {
                    let v_low = lowlink[&v];
                    let p_low = lowlink[&parent.node];
                    if v_low < p_low {
                        lowlink.insert(parent.node, v_low);
                    }
                }
                if lowlink[&v] == indices[&v] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack.remove(&w);
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort();
                    waves.push(comp);
                }
            }
        }
    }

    waves
}

/// Infer a candidate [`RecoveredProto`] from a `LiftedFunction` when no authoritative
/// `ProgramDb` signature exists, inspecting registers read before first write (live-in)
/// and return registers written on exit paths (live-out).
#[must_use]
pub fn infer_proto_from_lifted(
    lifted: &LiftedFunction,
    name: &str,
    isa: &CompiledIsa,
    abi: &AbiInfo,
) -> RecoveredProto {
    let mut read_arg_indices: BTreeMap<usize, u16> = BTreeMap::new();
    let mut written_args: BTreeSet<usize> = BTreeSet::new();
    let mut writes_ret0: Option<u16> = None;

    for bb in lifted.blocks.values() {
        let mut bb_written = BTreeSet::new();
        for inst in &bb.insts {
            for op in &inst.decoded.ops {
                for &inp in &op.inputs {
                    if let Some(idx) = abi.int_arg_index(isa, inp)
                        && !bb_written.contains(&idx)
                        && !written_args.contains(&idx)
                    {
                        let bits = (inp.size.clamp(1, 16) * 8) as u16;
                        read_arg_indices
                            .entry(idx)
                            .and_modify(|b| *b = (*b).max(bits))
                            .or_insert(bits);
                    }
                }
                if let Some(out) = op.output {
                    if let Some(idx) = abi.int_arg_index(isa, out) {
                        bb_written.insert(idx);
                    }
                    if abi.int_ret_index(isa, out) == Some(0) {
                        let bits = (out.size.clamp(1, 16) * 8) as u16;
                        writes_ret0 = Some(writes_ret0.map_or(bits, |b| b.max(bits)));
                    }
                }
            }
        }
        written_args.extend(bb_written);
    }

    let arg_count = read_arg_indices
        .keys()
        .next_back()
        .map_or(0, |&last| (last + 1).min(abi.int_arg_regs.len()));
    let mut params = Vec::with_capacity(arg_count);
    for idx in 0..arg_count {
        let bits = read_arg_indices.get(&idx).copied().unwrap_or(abi.ptr_bits);
        params.push(AstVar {
            name: format!("arg{}", idx + 1),
            ty: AstType::uint(bits),
            type_id: None,
            stack_offset: None,
        });
    }
    let ret_ty = match writes_ret0 {
        Some(bits) => AstType::uint(bits),
        None => AstType::Void,
    };

    RecoveredProto {
        name: sanitize_c_ident(name, &format!("sub_{:x}", lifted.entry.offset)),
        ret_ty,
        ret_type_id: None,
        params,
        variadic: false,
        calling_conv: abi.name.clone(),
        is_authoritative: false,
    }
}

/// Infer a candidate [`RecoveredProto`] from an optimized [`gndli_ir::MidFunc`], preferring
/// authoritative `ProgramView` signatures when available and falling back to `.cspec`-guided
/// live-in argument / live-out return inference.
#[must_use]
pub fn infer_proto_from_mid(
    func: &gndli_ir::MidFunc,
    view: &ProgramView,
    isa: &CompiledIsa,
    abi: &AbiInfo,
) -> RecoveredProto {
    if let Some(known) = resolve_known_proto(view, Some(func.entry_addr), &func.name, abi) {
        return known;
    }
    if view.arch() == ArchId::Aarch64
        && let Some(sret) =
            crate::calls_fmt::resolve_sret_proto(view, Some(func.entry_addr), &func.name, abi)
    {
        return sret;
    }

    let mut assign_defs: BTreeMap<gndli_ir::ValueId, gndli_ir::ExprId> = BTreeMap::new();
    for block in func.blocks.values() {
        for &eid in &block.effects {
            if let Some(gndli_ir::EffectOp::Assign { dst, expr }) = func.effects.get(eid.index()) {
                assign_defs.insert(*dst, *expr);
            }
        }
    }

    // Collect exact use counts first so dead `Assign`s (except return-register writes) do not
    // pull stale `LiveIn` argument registers into `active_vals`.
    let mut use_counts: BTreeMap<gndli_ir::ValueId, usize> = BTreeMap::new();
    for block in func.blocks.values() {
        for phi in &block.phis {
            for &(_, v) in &phi.incoming {
                *use_counts.entry(v).or_insert(0) += 1;
            }
        }
        for &eid in &block.effects {
            if let Some(eff) = func.effects.get(eid.index()) {
                let mut tmp = BTreeSet::new();
                eff.for_each_expr(|expr_id| {
                    gndli_ir::collect_expr_vals(func, expr_id, &mut tmp);
                });
                for v in tmp {
                    *use_counts.entry(v).or_insert(0) += 1;
                }
            }
        }
        let mut tmp = BTreeSet::new();
        block.term.for_each_expr(|expr_id| {
            gndli_ir::collect_expr_vals(func, expr_id, &mut tmp);
        });
        for v in tmp {
            *use_counts.entry(v).or_insert(0) += 1;
        }
    }

    // Collect only actively referenced SSA values so dead post-DCE `LiveIn`s do not
    // pollute recovered parameter lists.
    let mut active_vals: BTreeSet<gndli_ir::ValueId> = BTreeSet::new();
    let mut visited_exprs: gndli_core::FastSet<gndli_ir::ExprId> = gndli_core::new_fast_set();
    let mut visited_vals: gndli_core::FastSet<gndli_ir::ValueId> = gndli_core::new_fast_set();
    let has_pair_ret = abi.ptr_bits == 32
        && (func.returns.len() >= 2
            || func
                .blocks
                .values()
                .any(|b| matches!(&b.term, gndli_ir::Terminator::Return(v) if v.len() >= 2)));
    for block in func.blocks.values() {
        for phi in &block.phis {
            for &(_, v) in &phi.incoming {
                if use_counts.get(&phi.dst).copied().unwrap_or(0) > 0 {
                    active_vals.insert(v);
                }
            }
        }
        for &eid in &block.effects {
            if let Some(eff) = func.effects.get(eid.index()) {
                // Skip dead or `Implied` `Assign`s (`Implied` expressions are traversed at their
                // use site where `Trunc`/`Extract` masking applies).
                if let gndli_ir::EffectOp::Assign { dst, .. } = eff {
                    let info = func.values.get(dst.index());
                    let is_implied = info.is_some_and(|i| i.is_implied());
                    let is_ret = info.is_some_and(|i| {
                        i.source.is_some_and(|vn| {
                            let ridx = abi.int_ret_index(isa, vn);
                            ridx == Some(0) || (has_pair_ret && ridx == Some(1))
                        })
                    });
                    if is_implied || (use_counts.get(dst).copied().unwrap_or(0) == 0 && !is_ret) {
                        continue;
                    }
                }
                eff.for_each_expr(|expr_id| {
                    collect_live_expr_vals(
                        func,
                        &assign_defs,
                        expr_id,
                        &mut visited_exprs,
                        &mut visited_vals,
                        &mut active_vals,
                    );
                });
            }
        }
        block.term.for_each_expr(|expr_id| {
            collect_live_expr_vals(
                func,
                &assign_defs,
                expr_id,
                &mut visited_exprs,
                &mut visited_vals,
                &mut active_vals,
            );
        });
    }

    let mut read_arg_bits: BTreeMap<usize, (u16, Option<bool>)> = BTreeMap::new();
    for (v_idx, info) in func.values.iter().enumerate() {
        let vid = gndli_ir::ValueId(v_idx as u32);
        if !active_vals.contains(&vid) {
            continue;
        }
        let arg_idx = match info.origin {
            gndli_ir::ValueOrigin::Param(i) => Some(i),
            gndli_ir::ValueOrigin::LiveIn(vn) => {
                if abi.is_unaffected_varnode(isa, vn)
                    || Some(vn) == func.sp_reg
                    || Some(vn) == func.fp_reg
                {
                    None
                } else {
                    abi.int_arg_index(isa, vn)
                }
            }
            _ => None,
        };
        if let Some(idx) = arg_idx {
            let signed = match &info.ty {
                gndli_ir::InferredType::Sint(_) => Some(true),
                gndli_ir::InferredType::Uint(_) => Some(false),
                gndli_ir::InferredType::Int { signed, .. } => *signed,
                _ => None,
            };
            let bits = info.bits.clamp(8, 128);
            read_arg_bits
                .entry(idx)
                .and_modify(|(b, s)| {
                    *b = (*b).max(bits);
                    if s.is_none() {
                        *s = signed;
                    }
                })
                .or_insert((bits, signed));
        }
    }

    let arg_count = read_arg_bits
        .keys()
        .next_back()
        .map_or(0, |&last| (last + 1).min(abi.int_arg_regs.len()));
    let mut params = Vec::with_capacity(arg_count);
    for idx in 0..arg_count {
        let (bits, signed) = read_arg_bits
            .get(&idx)
            .copied()
            .unwrap_or((abi.ptr_bits, None));
        let ty = if signed == Some(true) {
            AstType::sint(bits)
        } else {
            AstType::uint(bits)
        };
        params.push(AstVar {
            name: format!("param_{}", idx + 1),
            ty,
            type_id: None,
            stack_offset: None,
        });
    }

    // Check explicit `func.returns` or non-empty `Terminator::Return(vals)`.
    let is_ret_idx_val = |vid: gndli_ir::ValueId, want: usize| -> bool {
        func.values.get(vid.index()).is_some_and(|i| {
            i.bits <= 32
                && i.source
                    .is_some_and(|vn| abi.int_ret_index(isa, vn) == Some(want))
        })
    };
    let is_ret_idx_expr = |eid: gndli_ir::ExprId, want: usize| -> bool {
        matches!(func.exprs.get(eid.index()), Some(gndli_ir::PureExpr::Value(v)) if is_ret_idx_val(*v, want))
    };
    let mut ret_ty = AstType::Void;
    if let Some(&rv) = func.returns.first()
        && let Some(info) = func.values.get(rv.index())
    {
        if abi.ptr_bits == 32
            && func.returns.len() >= 2
            && ((is_ret_idx_val(rv, 0) && is_ret_idx_val(func.returns[1], 1))
                || (is_ret_idx_val(rv, 1) && is_ret_idx_val(func.returns[1], 0)))
        {
            ret_ty = AstType::uint(64);
        } else {
            ret_ty = crate::lower_ast::inferred_type_to_ast(view, &info.ty, abi.ptr_bits).0;
        }
    } else {
        for block in func.blocks.values() {
            if let gndli_ir::Terminator::Return(vals) = &block.term
                && let Some(&e) = vals.first()
                && let Some(bits) = func.expr_bits(e)
            {
                if abi.ptr_bits == 32
                    && vals.len() >= 2
                    && ((is_ret_idx_expr(e, 0) && is_ret_idx_expr(vals[1], 1))
                        || (is_ret_idx_expr(e, 1) && is_ret_idx_expr(vals[1], 0)))
                {
                    ret_ty = AstType::uint(64);
                } else {
                    ret_ty = AstType::uint(bits.clamp(8, 128));
                }
                break;
            }
        }
        if ret_ty == AstType::Void {
            // Check whether any active effect writes the primary return register.
            'ret_scan: for block in func.blocks.values() {
                for &eid in &block.effects {
                    let Some(eff) = func.effects.get(eid.index()) else {
                        continue;
                    };
                    let mut found = None;
                    eff.for_each_def(|vid| {
                        if let Some(info) = func.values.get(vid.index())
                            && info
                                .source
                                .is_some_and(|vn| abi.int_ret_index(isa, vn) == Some(0))
                        {
                            found = Some(info.bits.clamp(8, 128));
                        }
                    });
                    if let Some(bits) = found {
                        ret_ty = AstType::uint(bits);
                        break 'ret_scan;
                    }
                }
            }
        }
    }

    // Canonical `main` signature (0 or 2 args, `int32_t` return) when symbol is literally `main`.
    // Keep 64-bit `param_1` width when the incoming `RDI` HighVar is used as 64-bit (e.g. reused
    // for a pointer inside `main`) so we never truncate a 64-bit pointer to `int32_t`.
    let clean = sanitize_c_ident(&func.name, &format!("sub_{:x}", func.entry_addr.offset));
    if clean == "main" {
        ret_ty = AstType::sint(32);
        if !read_arg_bits.contains_key(&0) {
            params.clear();
        } else if params.len() > 2 {
            params.truncate(2);
        }
        let p0_bits = read_arg_bits.get(&0).map_or(abi.ptr_bits, |&(b, _)| b);
        if let Some(p0) = params.get_mut(0)
            && p0_bits <= 32
        {
            p0.name = "argc".to_string();
            p0.ty = AstType::sint(32);
        }
        if let Some(p1) = params.get_mut(1)
            && p0_bits <= 32
        {
            p1.name = "argv".to_string();
        }
    }

    // For defined variadic functions skipped by `resolve_known_proto` (so `va_list` register-save
    // spills keep their inferred ABI parameters for compilable export), still preserve the fixed
    // prefix parameter names/types and scalar return type from DWARF/archive signatures.
    let mut ret_type_id = None;
    let mut calling_conv = abi.name.clone();
    if let Some(frec) = view
        .function_at(func.entry_addr)
        .or_else(|| view.function_by_name(&func.name))
        && let Some(sig_id) = frec.signature
        && let Some(TypeDef::FuncProto {
            ret,
            params: sig_params,
            variadic: true,
            calling_conv: sig_cc,
        }) = view.get_type(sig_id)
    {
        let store = view.types();
        if !crate::calls_fmt::is_by_val_aggregate(store, *ret) {
            ret_ty = type_id_to_ast(store, *ret);
            ret_type_id = Some(*ret);
        }
        if let Some(cc) = sig_cc {
            calling_conv.clone_from(cc);
        }
        let mut used_names: BTreeSet<String> = params.iter().map(|p| p.name.clone()).collect();
        used_names.insert(clean.clone());
        for (i, sp) in sig_params.iter().enumerate() {
            let sp_ast = type_id_to_ast(store, sp.ty);
            if crate::calls_fmt::is_by_val_aggregate(store, sp.ty)
                || matches!(sp_ast, AstType::Float { .. })
            {
                break;
            }
            if let Some(p) = params.get_mut(i) {
                if let Some(pn) = sp.name.as_deref() {
                    let s = sanitize_c_ident(pn, "");
                    if !s.is_empty() && s != p.name && used_names.insert(s.clone()) {
                        used_names.remove(&p.name);
                        p.name = s;
                    }
                }
                p.ty = sp_ast;
                p.type_id = Some(sp.ty);
            }
        }
    }

    RecoveredProto {
        name: clean,
        ret_ty,
        ret_type_id,
        params,
        variadic: false,
        calling_conv,
        is_authoritative: false,
    }
}

fn peel_implied_expr(
    func: &gndli_ir::MidFunc,
    assign_defs: &BTreeMap<gndli_ir::ValueId, gndli_ir::ExprId>,
    mut id: gndli_ir::ExprId,
) -> gndli_ir::ExprId {
    for _ in 0..8 {
        if let Some(gndli_ir::PureExpr::Value(v)) = func.exprs.get(id.index())
            && func.values.get(v.index()).is_some_and(|i| i.is_implied())
            && let Some(&def) = assign_defs.get(v)
        {
            id = def;
        } else {
            break;
        }
    }
    id
}

fn collect_live_expr_vals(
    func: &gndli_ir::MidFunc,
    assign_defs: &BTreeMap<gndli_ir::ValueId, gndli_ir::ExprId>,
    root: gndli_ir::ExprId,
    visited: &mut gndli_core::FastSet<gndli_ir::ExprId>,
    visited_vals: &mut gndli_core::FastSet<gndli_ir::ValueId>,
    out: &mut BTreeSet<gndli_ir::ValueId>,
) {
    use gndli_ir::{CastKind, PureExpr};

    let mut stack = vec![root];
    let mut steps = 0usize;
    while let Some(id) = stack.pop() {
        steps += 1;
        if steps > 4_096 || !visited.insert(id) {
            continue;
        }
        let Some(expr) = func.exprs.get(id.index()) else {
            continue;
        };
        match expr {
            PureExpr::Value(v) => {
                if func.values.get(v.index()).is_some_and(|i| i.is_implied())
                    && let Some(&def) = assign_defs.get(v)
                {
                    if visited_vals.insert(*v) {
                        stack.push(def);
                    }
                } else {
                    out.insert(*v);
                }
            }
            PureExpr::Extract { low_bit, bits, src } => {
                let peeled = peel_implied_expr(func, assign_defs, *src);
                if let Some(PureExpr::Insert {
                    low_bit: ilb,
                    dst,
                    src: isrc,
                    ..
                }) = func.exprs.get(peeled.index())
                    && let Some(isrc_bits) = func.expr_bits(*isrc)
                {
                    let req_end = low_bit.saturating_add(*bits);
                    let ins_end = ilb.saturating_add(isrc_bits);
                    if *low_bit >= *ilb && req_end <= ins_end {
                        stack.push(*isrc);
                        continue;
                    }
                    if req_end <= *ilb || *low_bit >= ins_end {
                        stack.push(*dst);
                        continue;
                    }
                }
                stack.push(*src);
            }
            PureExpr::Cast {
                kind: CastKind::Trunc,
                bits,
                src,
            } => {
                let peeled = peel_implied_expr(func, assign_defs, *src);
                if let Some(PureExpr::Insert {
                    low_bit: 0,
                    src: isrc,
                    ..
                }) = func.exprs.get(peeled.index())
                    && let Some(isrc_bits) = func.expr_bits(*isrc)
                    && *bits <= isrc_bits
                {
                    stack.push(*isrc);
                    continue;
                }
                stack.push(*src);
            }
            other => other.for_each_child(|c| stack.push(c)),
        }
    }
}
