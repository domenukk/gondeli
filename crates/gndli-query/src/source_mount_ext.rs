//! `ConfigFlagInferrer`, JNI `Java_*` / `RegisterNatives` DEX↔`.so` linker, and
//! `miscompile` / `supply-chain` source-vs-binary audits for `G30` `SourceMount`.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, DEFAULT_RAM_SPACE, FastMap, FastSet, ProgramView, SourceRole, TypeDef, new_fast_map,
    new_fast_set,
};
use gndli_ir::{BinaryOp, EffectOp, MidFunc, PureExpr, Terminator};
use serde::{Deserialize, Serialize};

use crate::cwe::{Finding, FindingFidelity, Severity, make_finding_id};
use crate::source_mount::SourceMountRegistry;
use crate::source_mount_spans::{MacroCatalog, SourceSpan};

/// Hint tying a preprocessor configuration flag (e.g. `CONFIG_KASAN`) to observable binary artifacts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigFlagHint {
    /// Preprocessor flag name.
    pub flag: String,
    /// Optional value expected when defined.
    pub expected_value: Option<String>,
    /// Symbols present when the flag is enabled.
    pub required_symbols: Vec<String>,
    /// Symbols present only when the flag is disabled (absent when enabled).
    pub forbidden_symbols: Vec<String>,
    /// Optional `(struct_name, expected_byte_size)` indicating the flag is enabled.
    pub expected_struct_size: Option<(String, u64)>,
    /// Provenance role of this hint.
    pub role: SourceRole,
    /// `true` when derived heuristically from uncompiled source.
    pub unverified_source: bool,
}

/// Binary evidence consumed by [`ConfigFlagInferrer::infer`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryFlagEvidence {
    /// Observed function/symbol names in the target binary.
    pub present_symbols: BTreeSet<String>,
    /// Observed struct/union byte sizes keyed by name.
    pub struct_sizes: BTreeMap<String, u64>,
    /// Candidate configuration-flag evidence hints.
    pub hints: Vec<ConfigFlagHint>,
}

impl BinaryFlagEvidence {
    /// Populate `present_symbols` and `struct_sizes` directly from a [`ProgramView`].
    #[must_use]
    pub fn from_view(view: &ProgramView) -> Self {
        let mut present_symbols = BTreeSet::new();
        for f in view.functions() {
            if !f.name.is_empty() {
                let _ins = present_symbols.insert(f.name.clone());
            }
        }
        for s in view.symbols() {
            if !s.name.is_empty() {
                let _ins = present_symbols.insert(s.name.clone());
            }
        }
        let mut struct_sizes = BTreeMap::new();
        for (_tid, td) in view.types().iter() {
            match td {
                TypeDef::Struct { name, size, .. } | TypeDef::Union { name, size, .. }
                    if !name.is_empty() =>
                {
                    let _prev = struct_sizes.insert(name.clone(), *size);
                }
                _ => {}
            }
        }
        Self {
            present_symbols,
            struct_sizes,
            hints: Vec::new(),
        }
    }
}

/// Inferred state of a single compile-time configuration flag.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InferredFlagValue {
    /// Flag appears enabled (with optional macro value).
    Defined(Option<String>),
    /// Flag appears disabled.
    Undefined,
    /// Contradictory binary evidence observed.
    Conflicting,
    /// Insufficient evidence to infer flag state.
    Unknown,
}

/// Verdict returned per flag by [`ConfigFlagInferrer::infer`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferredFlagState {
    /// Inferred value.
    pub value: InferredFlagValue,
    /// Supporting machine-derived evidence lines.
    pub evidence: Vec<String>,
    /// Confidence in basis points (`0..=10_000`).
    pub confidence_bps: u16,
    /// `true` when any supporting hint was marked `unverified_source`.
    pub unverified_source: bool,
}

/// Deterministic inferrer reconstructing active `#ifdef` / `CONFIG_*` flags from binary evidence.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConfigFlagInferrer;

impl ConfigFlagInferrer {
    /// Infer compile-time configuration flags honoring `registry.scope()` and `excluded_roles()`.
    #[must_use]
    pub fn infer(
        catalog: &MacroCatalog,
        evidence: &BinaryFlagEvidence,
        registry: &SourceMountRegistry,
    ) -> BTreeMap<String, InferredFlagState> {
        let mut out = BTreeMap::new();
        if !registry.scope().includes_source() {
            return out;
        }
        let excluded = registry.excluded_roles();
        for flag in catalog.config_flags_filtered(excluded) {
            let defs = catalog.get_filtered(&flag, excluded);
            if let Some(first) = defs.first() {
                let all_same = defs.iter().all(|d| d.value == first.value);
                let val = if all_same {
                    InferredFlagValue::Defined(Some(first.value.clone()))
                } else {
                    InferredFlagValue::Conflicting
                };
                let _prev = out.insert(
                    flag.clone(),
                    InferredFlagState {
                        value: val,
                        evidence: vec![format!("macro:{}:{}", first.file, first.line)],
                        confidence_bps: if all_same { 6_000 } else { 0 },
                        unverified_source: true,
                    },
                );
            } else {
                let _prev = out.insert(
                    flag,
                    InferredFlagState {
                        value: InferredFlagValue::Unknown,
                        evidence: Vec::new(),
                        confidence_bps: 0,
                        unverified_source: true,
                    },
                );
            }
        }
        for hint in &evidence.hints {
            if registry.is_role_excluded(hint.role) {
                continue;
            }
            let mut pos = 0usize;
            let mut neg = 0usize;
            let mut notes = Vec::new();
            for sym in &hint.required_symbols {
                if evidence.present_symbols.contains(sym) {
                    pos += 1;
                    notes.push(format!("sym_present:{sym}"));
                } else {
                    neg += 1;
                    notes.push(format!("sym_absent:{sym}"));
                }
            }
            for sym in &hint.forbidden_symbols {
                if evidence.present_symbols.contains(sym) {
                    neg += 1;
                    notes.push(format!("forbidden_sym_present:{sym}"));
                } else {
                    pos += 1;
                    notes.push(format!("forbidden_sym_absent:{sym}"));
                }
            }
            if let Some((ref st, expected_sz)) = hint.expected_struct_size
                && let Some(&actual_sz) = evidence.struct_sizes.get(st)
            {
                if actual_sz == expected_sz {
                    pos += 1;
                    notes.push(format!("sizeof({st})=={actual_sz}"));
                } else {
                    neg += 1;
                    notes.push(format!("sizeof({st})=={actual_sz}!={expected_sz}"));
                }
            }
            if (pos, neg) == (0, 0) {
                out.entry(hint.flag.clone())
                    .or_insert_with(|| InferredFlagState {
                        value: InferredFlagValue::Unknown,
                        evidence: Vec::new(),
                        confidence_bps: 0,
                        unverified_source: hint.unverified_source,
                    });
                continue;
            }
            let (value, conf) = match (pos, neg) {
                (_, 0) => (
                    InferredFlagValue::Defined(hint.expected_value.clone()),
                    if hint.unverified_source { 7_500 } else { 9_000 },
                ),
                (0, _) => (
                    InferredFlagValue::Undefined,
                    if hint.unverified_source { 7_500 } else { 9_000 },
                ),
                _ => (InferredFlagValue::Conflicting, 0),
            };
            match out.get_mut(&hint.flag) {
                Some(existing) if existing.value != InferredFlagValue::Unknown => {
                    existing.evidence.extend(notes);
                    if existing.value == value {
                        existing.confidence_bps = existing.confidence_bps.max(conf);
                        existing.unverified_source &= hint.unverified_source;
                    } else {
                        existing.value = InferredFlagValue::Conflicting;
                        existing.confidence_bps = 0;
                        existing.unverified_source |= hint.unverified_source;
                    }
                }
                _ => {
                    let _prev = out.insert(
                        hint.flag.clone(),
                        InferredFlagState {
                            value,
                            evidence: notes,
                            confidence_bps: conf,
                            unverified_source: hint.unverified_source,
                        },
                    );
                }
            }
        }
        out
    }
}

/// Java/DEX `native` method descriptor for [`link_jni_natives`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DexNativeMethod {
    /// Fully qualified class name (dot- or slash-separated, e.g. `com.example.Crypto`).
    pub class_name: String,
    /// Java method name.
    pub method_name: String,
    /// JVM method descriptor (e.g. `([BI)Z`).
    pub descriptor: String,
    /// Optional source file label.
    pub file: Option<String>,
    /// 1-based line number (`0` when unavailable).
    pub line: u32,
    /// Provenance role.
    pub role: SourceRole,
}

/// Dynamic `RegisterNatives` binding discovered in a native library.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RegisteredNativeBinding {
    /// Fully qualified class name (dot- or slash-separated, or `L...;`).
    pub class_name: String,
    /// Java method name.
    pub method_name: String,
    /// JVM method descriptor.
    pub descriptor: String,
    /// Target native function entry address.
    pub fn_ptr: Address,
}

/// Resolution mechanism for a linked [`JniLink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum JniLinkKind {
    /// Exact `(class, method, descriptor)` match from `RegisterNatives`.
    RegisterNatives,
    /// Static `Java_<cls>_<method>__<encoded_args>` overloaded export match.
    StaticLongOverloaded,
    /// Static `Java_<cls>_<method>` short export match.
    StaticShort,
}

/// Verified or candidate link pairing a DEX `native` method with a native `.so` entry point.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JniLink {
    /// Source DEX method declaration.
    pub dex: DexNativeMethod,
    /// Resolved native entry address.
    pub native_addr: Address,
    /// Matching native symbol name, if resolved via `Java_*` export.
    pub native_symbol: Option<String>,
    /// Resolution mechanism.
    pub kind: JniLinkKind,
    /// `true` when matched via an ambiguous short `Java_*` name across overloaded methods.
    pub unverified_source: bool,
}

fn normalize_jni_class(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or_else(|| raw.trim());
    trimmed.replace('.', "/")
}

/// Encode `s` using JNI native method name mangling rules (`_` -> `_1`, `;` -> `_2`, `[` -> `_3`,
/// `/` or `.` -> `_`, non-ASCII -> `_0xxxx` lowercase UTF-16 code units).
#[must_use]
pub fn encode_jni_mangled(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            'A'..='Z' | 'a'..='z' | '0'..='9' => out.push(ch),
            '/' | '.' => out.push('_'),
            '_' => out.push_str("_1"),
            ';' => out.push_str("_2"),
            '[' => out.push_str("_3"),
            other => {
                let mut buf = [0u16; 2];
                for &mut unit in other.encode_utf16(&mut buf) {
                    let _w = write!(out, "_0{unit:04x}");
                }
            }
        }
    }
    out
}

/// Compute the short static JNI export symbol `Java_<class>_<method>`.
#[must_use]
pub fn jni_short_symbol(class_name: &str, method_name: &str) -> String {
    format!(
        "Java_{}_{}",
        encode_jni_mangled(&normalize_jni_class(class_name)),
        encode_jni_mangled(method_name)
    )
}

/// Compute the overloaded long static JNI export symbol `Java_<class>_<method>__<args>`.
#[must_use]
pub fn jni_long_symbol(class_name: &str, method_name: &str, descriptor: &str) -> Option<String> {
    let rest = descriptor.strip_prefix('(')?;
    let (params, _ret) = rest.split_once(')')?;
    Some(format!(
        "{}__{}",
        jni_short_symbol(class_name, method_name),
        encode_jni_mangled(params)
    ))
}

/// Link DEX `native` methods against native `.so` symbols in `view` and `registered`
/// `RegisterNatives` bindings, respecting `registry.scope()` and `excluded_roles()`.
#[must_use]
pub fn link_jni_natives(
    dex_methods: &[DexNativeMethod],
    view: &ProgramView,
    registered: &[RegisteredNativeBinding],
    registry: &SourceMountRegistry,
) -> Vec<JniLink> {
    if !registry.scope().includes_source() {
        return Vec::new();
    }
    let mut reg_map: FastMap<(String, &str, &str), Address> = new_fast_map();
    for r in registered {
        let key = (
            normalize_jni_class(&r.class_name),
            r.method_name.as_str(),
            r.descriptor.as_str(),
        );
        reg_map.entry(key).or_insert(r.fn_ptr);
    }
    let mut sym_map: FastMap<&str, Address> = new_fast_map();
    for f in view.functions() {
        if f.name.starts_with("Java_") {
            sym_map.entry(f.name.as_str()).or_insert(f.entry);
        }
    }
    for s in view.symbols() {
        if s.name.starts_with("Java_") {
            sym_map.entry(s.name.as_str()).or_insert(s.addr);
        }
    }
    let mut overload_counts: FastMap<(String, &str), usize> = new_fast_map();
    for d in dex_methods {
        if !registry.is_role_excluded(d.role) {
            *overload_counts
                .entry((normalize_jni_class(&d.class_name), d.method_name.as_str()))
                .or_insert(0) += 1;
        }
    }

    let mut links = Vec::new();
    for d in dex_methods {
        if registry.is_role_excluded(d.role) {
            continue;
        }
        let norm_cls = normalize_jni_class(&d.class_name);
        if let Some(&addr) = reg_map.get(&(
            norm_cls.clone(),
            d.method_name.as_str(),
            d.descriptor.as_str(),
        )) {
            links.push(JniLink {
                dex: d.clone(),
                native_addr: addr,
                native_symbol: None,
                kind: JniLinkKind::RegisterNatives,
                unverified_source: false,
            });
            continue;
        }
        if let Some(long_sym) = jni_long_symbol(&d.class_name, &d.method_name, &d.descriptor)
            && let Some(&addr) = sym_map.get(long_sym.as_str())
        {
            links.push(JniLink {
                dex: d.clone(),
                native_addr: addr,
                native_symbol: Some(long_sym),
                kind: JniLinkKind::StaticLongOverloaded,
                unverified_source: false,
            });
            continue;
        }
        let short_sym = jni_short_symbol(&d.class_name, &d.method_name);
        if let Some(&addr) = sym_map.get(short_sym.as_str()) {
            let ambiguous = overload_counts
                .get(&(norm_cls, d.method_name.as_str()))
                .copied()
                .unwrap_or(0)
                > 1;
            links.push(JniLink {
                dex: d.clone(),
                native_addr: addr,
                native_symbol: Some(short_sym),
                kind: JniLinkKind::StaticShort,
                unverified_source: ambiguous,
            });
        }
    }
    links.sort_by(|a, b| {
        a.dex
            .cmp(&b.dex)
            .then_with(|| a.native_addr.cmp(&b.native_addr))
            .then_with(|| a.kind.cmp(&b.kind))
    });
    links
}

/// Category of compiler miscompilation / aggressive-optimization divergence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MiscompileKind {
    /// Source signed-overflow check appears folded out assuming no UB.
    SignedOverflowAssumed,
    /// Source `volatile` access appears missing from `MidFunc`.
    VolatileElided,
    /// Source memory/compiler barrier appears missing (`CallOther` absent).
    BarrierElided,
    /// Source direct call appears absent (e.g. replaced by tail jump/indirect).
    TailCallStackElided,
}

/// Source-side expectation fed to [`audit_miscompile`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiscompileCheck {
    /// Binary instruction address aligned to the source construct.
    pub site: Address,
    /// Originating source span (carries `role` and `unverified_source`).
    pub span: SourceSpan,
    /// Expected category.
    pub kind: MiscompileKind,
    /// Short description of the expected source construct.
    pub source_note: String,
}

/// Audit `mid` for expected `volatile` / signed-overflow / barrier / call constructs that
/// appear absent in the compiled IR. Respects `registry.scope()` and `excluded_roles()`.
#[must_use]
pub fn audit_miscompile(
    mid: &MidFunc,
    checks: &[MiscompileCheck],
    registry: &SourceMountRegistry,
) -> Vec<Finding> {
    if !registry.scope().includes_source() {
        return Vec::new();
    }
    let mut has_volatile = false;
    let mut has_barrier = false;
    let mut has_call = false;
    let mut has_tail_jump = false;
    let mut has_signed_cmp = false;
    for block in mid.blocks.values() {
        if matches!(block.term, Terminator::Indirect(_)) {
            has_tail_jump = true;
        }
        for &eid in &block.effects {
            match mid.effects.get(eid.index()) {
                Some(
                    EffectOp::Load { volatile: true, .. } | EffectOp::Store { volatile: true, .. },
                ) => {
                    has_volatile = true;
                }
                Some(EffectOp::CallOther { .. }) => has_barrier = true,
                Some(EffectOp::Call { .. }) => has_call = true,
                _ => {}
            }
        }
    }
    for expr in &mid.exprs {
        if let PureExpr::Binary { op, .. } = expr
            && matches!(
                op,
                BinaryOp::SLt
                    | BinaryOp::SLe
                    | BinaryOp::SGt
                    | BinaryOp::SGe
                    | BinaryOp::SCarry
                    | BinaryOp::SBorrow
            )
        {
            has_signed_cmp = true;
            break;
        }
    }

    let mut findings = Vec::new();
    let mut seen: FastSet<(Address, MiscompileKind)> = new_fast_set();
    for chk in checks {
        if registry.is_role_excluded(chk.span.role) || !seen.insert((chk.site, chk.kind)) {
            continue;
        }
        let triggered = match chk.kind {
            MiscompileKind::VolatileElided => !has_volatile,
            MiscompileKind::BarrierElided => !has_barrier,
            MiscompileKind::SignedOverflowAssumed => !has_signed_cmp,
            MiscompileKind::TailCallStackElided => !has_call && has_tail_jump,
        };
        if !triggered {
            continue;
        }
        let fidelity = if chk.span.unverified_source {
            FindingFidelity::F0
        } else {
            FindingFidelity::F1
        };
        let rule_id = "G30/Miscompile";
        let id_tag = format!("{rule_id}/{:?}", chk.kind);
        findings.push(Finding {
            id: make_finding_id(&id_tag, mid.entry_addr, chk.site),
            rule_id: rule_id.to_string(),
            cwe: Some("CWE-733".to_string()),
            title: format!("Possible compiler optimization divergence ({:?})", chk.kind),
            severity: Severity::Medium,
            fidelity,
            func_addr: mid.entry_addr,
            site_addr: chk.site,
            message: format!(
                "{:?} at {} ({}:{}): {}",
                chk.kind, chk.site, chk.span.file, chk.span.line, chk.source_note
            ),
            evidence: vec![format!("g30:miscompile:{:?}", chk.kind)],
        });
    }
    findings.sort_by(|a, b| a.site_addr.cmp(&b.site_addr).then_with(|| a.id.cmp(&b.id)));
    findings
}

/// Input bundle fed to [`audit_supply_chain`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupplyChainInput {
    /// Expected `(artifact_label -> blake3_digest)` entries from source/build manifest.
    pub expected_artifacts: BTreeMap<String, [u8; 32]>,
    /// Observed `(artifact_label -> blake3_digest)` entries from the binary/release.
    pub observed_artifacts: BTreeMap<String, [u8; 32]>,
    /// Binary symbols not mapped to any mounted source unit.
    pub unmapped_binary_symbols: Vec<(String, Address)>,
    /// Symbol name prefixes allowed to remain unmapped (e.g. `"_start"`, `"__libc_"`).
    pub allowed_symbol_prefixes: Vec<String>,
    /// Provenance role of the reference manifest.
    pub role: SourceRole,
    /// `true` when the manifest was not cryptographically attested to the binary.
    pub unverified_source: bool,
}

/// Audit expected vs observed artifact digests and unexpected unmapped binary symbols.
#[must_use]
pub fn audit_supply_chain(
    input: &SupplyChainInput,
    registry: &SourceMountRegistry,
) -> Vec<Finding> {
    if !registry.scope().includes_source() || registry.is_role_excluded(input.role) {
        return Vec::new();
    }
    let fidelity = if input.unverified_source {
        FindingFidelity::F0
    } else {
        FindingFidelity::F1
    };
    let rule_id = "G30/SupplyChain";
    let mut findings = Vec::new();

    for (label, expected) in &input.expected_artifacts {
        let synthetic_addr = Address::new(
            DEFAULT_RAM_SPACE,
            u64::from_le_bytes(
                blake3::hash(label.as_bytes()).as_bytes()[..8]
                    .try_into()
                    .unwrap_or([0; 8]),
            ),
        );
        let id_tag = format!("{rule_id}/art/{label}");
        match input.observed_artifacts.get(label) {
            None => findings.push(Finding {
                id: make_finding_id(&id_tag, Address::default(), synthetic_addr),
                rule_id: rule_id.to_string(),
                cwe: Some("CWE-494".to_string()),
                title: "Missing expected build artifact".to_string(),
                severity: Severity::High,
                fidelity,
                func_addr: Address::default(),
                site_addr: synthetic_addr,
                message: format!("expected artifact `{label}` missing from observed build"),
                evidence: vec![format!("g30:supply_chain:missing:{label}")],
            }),
            Some(observed) if observed != expected => findings.push(Finding {
                id: make_finding_id(&id_tag, Address::default(), synthetic_addr),
                rule_id: rule_id.to_string(),
                cwe: Some("CWE-494".to_string()),
                title: "Artifact digest mismatch".to_string(),
                severity: Severity::Critical,
                fidelity,
                func_addr: Address::default(),
                site_addr: synthetic_addr,
                message: format!("artifact `{label}` BLAKE3 digest differs from expected manifest"),
                evidence: vec![format!("g30:supply_chain:mismatch:{label}")],
            }),
            Some(_) => {}
        }
    }

    for label in input.observed_artifacts.keys() {
        if !input.expected_artifacts.contains_key(label) {
            let synthetic_addr = Address::new(
                DEFAULT_RAM_SPACE,
                u64::from_le_bytes(
                    blake3::hash(label.as_bytes()).as_bytes()[..8]
                        .try_into()
                        .unwrap_or([0; 8]),
                ),
            );
            let id_tag = format!("{rule_id}/art/{label}");
            findings.push(Finding {
                id: make_finding_id(&id_tag, Address::default(), synthetic_addr),
                rule_id: rule_id.to_string(),
                cwe: Some("CWE-829".to_string()),
                title: "Unexpected build artifact".to_string(),
                severity: Severity::Medium,
                fidelity,
                func_addr: Address::default(),
                site_addr: synthetic_addr,
                message: format!("observed artifact `{label}` is absent from expected manifest"),
                evidence: vec![format!("g30:supply_chain:unexpected_artifact:{label}")],
            });
        }
    }

    for (sym, addr) in &input.unmapped_binary_symbols {
        let allowed = input
            .allowed_symbol_prefixes
            .iter()
            .any(|p| !p.is_empty() && sym.starts_with(p));
        if !allowed {
            let id_tag = format!("{rule_id}/sym/{sym}");
            findings.push(Finding {
                id: make_finding_id(&id_tag, *addr, *addr),
                rule_id: rule_id.to_string(),
                cwe: Some("CWE-829".to_string()),
                title: "Unmapped binary symbol outside mounted source".to_string(),
                severity: Severity::Medium,
                fidelity,
                func_addr: *addr,
                site_addr: *addr,
                message: format!("binary symbol `{sym}` at {addr} has no mounted source origin"),
                evidence: vec![format!("g30:supply_chain:unmapped_symbol:{sym}")],
            });
        }
    }
    findings.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.site_addr.cmp(&b.site_addr))
            .then_with(|| a.id.cmp(&b.id))
    });
    findings
}
