//! `G30` Tier-A source ingestion hooks (R8/ProGuard `mapping.txt`, Go `.gopclntab`, DWARF lines,
//! `.debug_macro`, Linux `BTF`), [`ConfigFlagInferrer`], JNI `Java_*` / `RegisterNatives`
//! DEX↔`.so` linker, and `miscompile` / `supply-chain` source-vs-binary audits.
//!
//! 100% pure Rust, deterministic, `#![forbid(unsafe_code)]`, and `wasm32-unknown-unknown`-clean.

use std::collections::BTreeMap;

use gndli_core::{Address, SourceRole};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;
use crate::source_mount::{MAX_SOURCE_BYTES, SourceMountRegistry, SourceScope};
use crate::source_mount_audit::{SourceFieldLayout, SourceStructLayout};
pub use crate::source_mount_ext::{
    BinaryFlagEvidence, ConfigFlagHint, ConfigFlagInferrer, DexNativeMethod, InferredFlagState,
    InferredFlagValue, JniLink, JniLinkKind, MiscompileCheck, MiscompileKind,
    RegisteredNativeBinding, SupplyChainInput, audit_miscompile, audit_supply_chain,
    encode_jni_mangled, jni_long_symbol, jni_short_symbol, link_jni_natives,
};
use crate::source_mount_spans::{
    MacroCatalog, MacroDef, SourceSpan, SourceSpanChain, SourceSpanIndex,
};

/// Hard upper bound on lines accepted by [`R8Mapping::parse`].
pub const MAX_MAPPING_LINES: usize = 500_000;

/// Hard upper bound on DWARF inline recursion depth accepted during Tier-A ingestion.
const MAX_INLINE_DEPTH: usize = 64;

#[derive(Deserialize)]
#[serde(tag = "id")]
enum R8CommentMeta {
    #[serde(rename = "com.android.tools.r8.synthesized", alias = "synthesized")]
    Synthesized,
    #[serde(rename = "sourceFile")]
    SourceFile {
        #[serde(default, rename = "fileName")]
        file_name: Option<String>,
    },
}

/// Visibility alias exposing `AnalysisScope::{Binary, Source, Both}` (default [`SourceScope::Binary`]).
pub type AnalysisScope = SourceScope;

/// Single deobfuscated field or method entry inside an [`R8ClassMapping`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct R8MemberMapping {
    /// Original (unobfuscated) member name (may be `com.other.Cls.method` for inlined frames).
    pub original_name: String,
    /// Obfuscated member name appearing in bytecode/stack traces.
    pub obfuscated_name: String,
    /// Field type or method return type.
    pub type_name: String,
    /// Method parameter list (without surrounding parentheses), or `None` for a field.
    pub params: Option<String>,
    /// Optional obfuscated line range `(start, end)` (inclusive, 1-based).
    pub obf_lines: Option<(u32, u32)>,
    /// Optional original line range `(start, end)` (inclusive, 1-based).
    pub orig_lines: Option<(u32, u32)>,
    /// `true` when preceded/tagged with R8 `# {"id":"synthesized"}` metadata.
    pub is_synthesized: bool,
}

/// Deobfuscation record for a single class parsed from an R8/ProGuard `mapping.txt`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct R8ClassMapping {
    /// Original fully qualified class name (dot-separated).
    pub original_name: String,
    /// Obfuscated fully qualified class name.
    pub obfuscated_name: String,
    /// Optional `# {"id":"sourceFile","fileName":"..."}` attribute if emitted by R8.
    pub source_file: Option<String>,
    /// Member mappings in deterministic file order.
    pub members: Vec<R8MemberMapping>,
}

/// Parsed R8/ProGuard `mapping.txt` indexed deterministically by obfuscated class name.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct R8Mapping {
    /// Optional R8 mapping header metadata (`id`, `version`, etc.).
    pub headers: Vec<String>,
    /// Classes keyed by obfuscated class name.
    pub classes: BTreeMap<String, R8ClassMapping>,
    /// Provenance role assigned to spans generated from this mapping.
    pub role: SourceRole,
    /// `true` when this mapping was not matched against a verified compiler build ID.
    pub unverified_source: bool,
}

impl R8Mapping {
    /// Parse an R8/ProGuard `mapping.txt` text buffer (bounded by [`MAX_SOURCE_BYTES`] and
    /// [`MAX_MAPPING_LINES`]). Rejects malformed non-comment lines and orphan members loudly.
    pub fn parse(
        text: &str,
        role: SourceRole,
        unverified_source: bool,
    ) -> Result<Self, QueryError> {
        if text.len() > MAX_SOURCE_BYTES {
            return Err(QueryError::CodecError(format!(
                "R8 mapping size {} exceeds limit {MAX_SOURCE_BYTES}",
                text.len()
            )));
        }
        let mut out = Self {
            headers: Vec::new(),
            classes: BTreeMap::new(),
            role,
            unverified_source,
        };
        let mut current_key: Option<String> = None;
        let mut line_count = 0usize;
        for (idx, raw_line) in text.lines().enumerate() {
            line_count += 1;
            if line_count > MAX_MAPPING_LINES {
                return Err(QueryError::BudgetExhausted {
                    kind: "r8_mapping_lines".to_string(),
                    limit: MAX_MAPPING_LINES,
                });
            }
            let lineno = idx + 1;
            let line = raw_line.trim_end_matches('\r');
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(comment) = trimmed.strip_prefix('#') {
                let c = comment.trim();
                if let Some(ref key) = current_key
                    && let Some(cls) = out.classes.get_mut(key)
                {
                    if let Ok(meta) = serde_json::from_str::<R8CommentMeta>(c) {
                        match meta {
                            R8CommentMeta::Synthesized => {
                                if let Some(last) = cls.members.last_mut() {
                                    last.is_synthesized = true;
                                }
                            }
                            R8CommentMeta::SourceFile {
                                file_name: Some(sf),
                            } => {
                                cls.source_file = Some(sf);
                            }
                            R8CommentMeta::SourceFile { file_name: None } => {}
                        }
                    }
                } else if !c.is_empty() {
                    out.headers.push(c.to_string());
                }
                continue;
            }
            let indented = line.starts_with(' ') || line.starts_with('\t');
            if !indented {
                let body = trimmed.strip_suffix(':').ok_or_else(|| {
                    QueryError::CodecError(format!(
                        "R8 mapping line {lineno}: class header missing trailing `:`"
                    ))
                })?;
                let (orig, obf) = body.split_once("->").ok_or_else(|| {
                    QueryError::CodecError(format!(
                        "R8 mapping line {lineno}: class header missing `->`"
                    ))
                })?;
                let (orig, obf) = (orig.trim(), obf.trim());
                if orig.is_empty() || obf.is_empty() {
                    return Err(QueryError::CodecError(format!(
                        "R8 mapping line {lineno}: empty class name"
                    )));
                }
                if out.classes.contains_key(obf) {
                    return Err(QueryError::CodecError(format!(
                        "R8 mapping line {lineno}: duplicate obfuscated class `{obf}`"
                    )));
                }
                let entry = R8ClassMapping {
                    original_name: orig.to_string(),
                    obfuscated_name: obf.to_string(),
                    source_file: None,
                    members: Vec::new(),
                };
                let _prev = out.classes.insert(obf.to_string(), entry);
                current_key = Some(obf.to_string());
            } else {
                let Some(ref key) = current_key else {
                    return Err(QueryError::CodecError(format!(
                        "R8 mapping line {lineno}: member entry before any class header"
                    )));
                };
                let member = parse_r8_member(trimmed, lineno)?;
                if let Some(cls) = out.classes.get_mut(key) {
                    cls.members.push(member);
                }
            }
        }
        Ok(out)
    }

    /// Look up the original class descriptor for `obfuscated_class`.
    #[must_use]
    pub fn deobfuscate_class(&self, obfuscated_class: &str) -> Option<&R8ClassMapping> {
        self.classes.get(obfuscated_class)
    }

    /// Return all method mappings matching `(obfuscated_class, obfuscated_method)` and optional
    /// 1-based obfuscated line number.
    #[must_use]
    pub fn deobfuscate_method(
        &self,
        obfuscated_class: &str,
        obfuscated_method: &str,
        line: Option<u32>,
    ) -> Vec<&R8MemberMapping> {
        let Some(cls) = self.classes.get(obfuscated_class) else {
            return Vec::new();
        };
        cls.members
            .iter()
            .filter(|m| {
                m.params.is_some()
                    && m.obfuscated_name == obfuscated_method
                    && match (line, m.obf_lines) {
                        (Some(ln), Some((s, e))) => ln >= s && ln <= e,
                        _ => true,
                    }
            })
            .collect()
    }

    /// Return the first field mapping matching `(obfuscated_class, obfuscated_field)`.
    #[must_use]
    pub fn deobfuscate_field(
        &self,
        obfuscated_class: &str,
        obfuscated_field: &str,
    ) -> Option<&R8MemberMapping> {
        self.classes
            .get(obfuscated_class)?
            .members
            .iter()
            .find(|m| m.params.is_none() && m.obfuscated_name == obfuscated_field)
    }
}

fn parse_r8_member(trimmed: &str, lineno: usize) -> Result<R8MemberMapping, QueryError> {
    let (lhs_raw, rhs_raw) = trimmed.split_once("->").ok_or_else(|| {
        QueryError::CodecError(format!("R8 mapping line {lineno}: member missing `->`"))
    })?;
    let obf = rhs_raw.trim();
    if obf.is_empty() {
        return Err(QueryError::CodecError(format!(
            "R8 mapping line {lineno}: empty obfuscated member name"
        )));
    }
    let mut lhs = lhs_raw.trim();
    let mut obf_lines = None;
    if let Some((first_tok, _)) = lhs.split_once(' ')
        && let Some((s_str, rest)) = first_tok.split_once(':')
        && let Some((e_str, _after)) = rest.split_once(':')
        && let (Ok(s), Ok(e)) = (s_str.parse::<u32>(), e_str.parse::<u32>())
    {
        obf_lines = Some((s, e));
        let prefix_len = s_str.len() + 1 + e_str.len() + 1;
        lhs = &lhs[prefix_len..];
    }
    let (type_name, rest) = lhs.split_once(' ').ok_or_else(|| {
        QueryError::CodecError(format!(
            "R8 mapping line {lineno}: member missing type/name separator"
        ))
    })?;
    let rest = rest.trim();
    let (orig_name, params, orig_lines) = if let Some(lp) = rest.find('(') {
        let rp = rest[lp..].find(')').map(|i| lp + i).ok_or_else(|| {
            QueryError::CodecError(format!("R8 mapping line {lineno}: unclosed `(`"))
        })?;
        let name = rest[..lp].trim();
        let p = rest[lp + 1..rp].trim();
        let tail = rest[rp + 1..].trim();
        let orig_l = if let Some(nums) = tail.strip_prefix(':') {
            if let Some((a, b)) = nums.split_once(':') {
                let s = a.parse::<u32>().map_err(|_e| {
                    QueryError::CodecError(format!("R8 mapping line {lineno}: bad orig start line"))
                })?;
                let e = b.parse::<u32>().map_err(|_e| {
                    QueryError::CodecError(format!("R8 mapping line {lineno}: bad orig end line"))
                })?;
                Some((s, e))
            } else {
                let s = nums.parse::<u32>().map_err(|_e| {
                    QueryError::CodecError(format!("R8 mapping line {lineno}: bad orig line"))
                })?;
                Some((s, s))
            }
        } else if tail.is_empty() {
            None
        } else {
            return Err(QueryError::CodecError(format!(
                "R8 mapping line {lineno}: unexpected trailing text `{tail}` after `)`"
            )));
        };
        (name, Some(p.to_string()), orig_l)
    } else {
        (rest, None, None)
    };
    if orig_name.is_empty() || type_name.is_empty() {
        return Err(QueryError::CodecError(format!(
            "R8 mapping line {lineno}: empty member type or name"
        )));
    }
    Ok(R8MemberMapping {
        original_name: orig_name.to_string(),
        obfuscated_name: obf.to_string(),
        type_name: type_name.trim().to_string(),
        params,
        obf_lines,
        orig_lines,
        is_synthesized: false,
    })
}

/// Loader-agnostic Tier-A `.gopclntab` function/line record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoPclnEntry {
    /// Guest instruction address.
    pub pc: Address,
    /// Go symbol name (e.g. `main.main`).
    pub name: String,
    /// Source file path from `.gopclntab`.
    pub file: String,
    /// 1-based line number.
    pub line: u32,
}

/// Loader-agnostic Tier-A DWARF line/inline frame record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DwarfLineRecord {
    /// Guest instruction address.
    pub pc: Address,
    /// Source file path.
    pub file: String,
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number (`0` when absent).
    pub col: u32,
    /// Enclosing inlined caller frame, if any.
    pub inline_caller: Option<Box<DwarfLineRecord>>,
}

/// Loader-agnostic Tier-A DWARF `.debug_macro` entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugMacroRecord {
    /// Macro identifier.
    pub name: String,
    /// Parameter list for function-like macros (`None` for object-like).
    pub params: Option<Vec<String>>,
    /// Replacement body.
    pub value: String,
    /// Defining source file path.
    pub file: String,
    /// 1-based line number.
    pub line: u32,
}

/// Loader-agnostic Tier-A Linux `BTF` struct/union field descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BtfFieldRecord {
    /// Field name.
    pub name: String,
    /// Bit offset within the enclosing aggregate (rounded down to byte offset).
    pub bit_offset: u64,
    /// Optional field byte size.
    pub size_bytes: Option<u64>,
}

/// Loader-agnostic Tier-A Linux `BTF` struct/union descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BtfTypeRecord {
    /// BTF type identifier.
    pub id: u32,
    /// Aggregate name.
    pub name: String,
    /// Total byte size.
    pub size_bytes: u64,
    /// Ordered field descriptors.
    pub fields: Vec<BtfFieldRecord>,
    /// `true` for `BTF_KIND_UNION`.
    pub is_union: bool,
}

/// Bundle of Tier-A compiled debug metadata ingested from `gndli-loader` or external parsers
/// without introducing a Layer 0 crate dependency in `gndli-query`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierABundle {
    /// Optional mount ID used to remap/confine file paths via [`SourceMountRegistry::resolve_path`].
    pub mount_id: Option<String>,
    /// Provenance role attached to ingested spans and macros.
    pub role: SourceRole,
    /// `true` when the bundle was not matched to a compiled binary build ID.
    pub unverified_source: bool,
    /// Go `.gopclntab` entries.
    pub go_pclntab: Vec<GoPclnEntry>,
    /// DWARF line/inline records.
    pub dwarf_lines: Vec<DwarfLineRecord>,
    /// DWARF `.debug_macro` definitions.
    pub debug_macros: Vec<DebugMacroRecord>,
    /// Linux `BTF` aggregate layouts.
    pub btf_types: Vec<BtfTypeRecord>,
}

/// Additive extension hook converting compiled Tier-A debug records into `G30` `SourceMount`
/// indices and layouts.
pub trait TierASourceIngestor {
    /// Convert Go `.gopclntab` entries into [`SourceSpanChain`]s.
    fn ingest_go_pclntab(
        &self,
        entries: &[GoPclnEntry],
        role: SourceRole,
        unverified_source: bool,
    ) -> Vec<SourceSpanChain>;

    /// Convert DWARF line/inline records into [`SourceSpanChain`]s.
    fn ingest_dwarf_lines(
        &self,
        records: &[DwarfLineRecord],
        role: SourceRole,
        unverified_source: bool,
    ) -> Vec<SourceSpanChain>;

    /// Convert `.debug_macro` records into [`MacroDef`]s.
    fn ingest_debug_macros(&self, macros: &[DebugMacroRecord], role: SourceRole) -> Vec<MacroDef>;

    /// Convert Linux `BTF` aggregate records into [`SourceStructLayout`]s.
    fn ingest_btf_types(
        &self,
        types: &[BtfTypeRecord],
        unverified_source: bool,
    ) -> Vec<SourceStructLayout>;
}

/// Default deterministic [`TierASourceIngestor`] implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultTierAIngestor;

impl TierASourceIngestor for DefaultTierAIngestor {
    fn ingest_go_pclntab(
        &self,
        entries: &[GoPclnEntry],
        role: SourceRole,
        unverified_source: bool,
    ) -> Vec<SourceSpanChain> {
        entries
            .iter()
            .filter(|e| !e.file.is_empty())
            .map(|e| SourceSpanChain {
                pc: e.pc,
                frames: vec![SourceSpan {
                    file: e.file.clone(),
                    line: e.line,
                    col: 0,
                    role,
                    unverified_source,
                }],
                spelling_span: None,
                expansion_span: None,
                icf_group: None,
            })
            .collect()
    }

    fn ingest_dwarf_lines(
        &self,
        records: &[DwarfLineRecord],
        role: SourceRole,
        unverified_source: bool,
    ) -> Vec<SourceSpanChain> {
        let mut out = Vec::with_capacity(records.len());
        for rec in records {
            let mut frames = Vec::new();
            let mut cur = Some(rec);
            let mut depth = 0usize;
            while let Some(r) = cur {
                if depth >= MAX_INLINE_DEPTH {
                    break;
                }
                depth += 1;
                if !r.file.is_empty() {
                    frames.push(SourceSpan {
                        file: r.file.clone(),
                        line: r.line,
                        col: r.col,
                        role,
                        unverified_source,
                    });
                }
                cur = r.inline_caller.as_deref();
            }
            if !frames.is_empty() {
                out.push(SourceSpanChain {
                    pc: rec.pc,
                    frames,
                    spelling_span: None,
                    expansion_span: None,
                    icf_group: None,
                });
            }
        }
        out
    }

    fn ingest_debug_macros(&self, macros: &[DebugMacroRecord], role: SourceRole) -> Vec<MacroDef> {
        macros
            .iter()
            .filter(|m| !m.name.is_empty())
            .map(|m| MacroDef {
                name: m.name.clone(),
                params: m.params.clone(),
                value: m.value.clone(),
                file: m.file.clone(),
                line: m.line,
                role,
            })
            .collect()
    }

    fn ingest_btf_types(
        &self,
        types: &[BtfTypeRecord],
        unverified_source: bool,
    ) -> Vec<SourceStructLayout> {
        types
            .iter()
            .filter(|t| !t.name.is_empty())
            .map(|t| SourceStructLayout {
                name: t.name.clone(),
                fields: t
                    .fields
                    .iter()
                    .map(|f| SourceFieldLayout {
                        name: f.name.clone(),
                        offset: f.bit_offset / 8,
                        size: f.size_bytes,
                    })
                    .collect(),
                size: Some(t.size_bytes),
                unverified_source,
            })
            .collect()
    }
}

/// Summary counts returned by [`ingest_tier_a_into`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierAIngestStats {
    /// Span chains inserted into `span_index`.
    pub spans_inserted: usize,
    /// Macro definitions inserted into `macro_catalog`.
    pub macros_inserted: usize,
    /// Aggregate layouts appended to `layouts`.
    pub layouts_inserted: usize,
    /// Records skipped due to path confinement/traversal rejection when `mount_id` is set.
    pub rejected_paths: usize,
}

/// Ingest a [`TierABundle`] into `span_index`, `macro_catalog`, and `layouts`, honoring
/// `registry.excluded_roles()` and (when `bundle.mount_id` is `Some`) confining file paths via
/// [`SourceMountRegistry::resolve_path`].
pub fn ingest_tier_a_into(
    ingestor: &dyn TierASourceIngestor,
    bundle: &TierABundle,
    registry: &SourceMountRegistry,
    span_index: &mut SourceSpanIndex,
    macro_catalog: &mut MacroCatalog,
    layouts: &mut Vec<SourceStructLayout>,
) -> Result<TierAIngestStats, QueryError> {
    if !registry.scope().includes_source() || registry.is_role_excluded(bundle.role) {
        return Ok(TierAIngestStats::default());
    }
    if let Some(ref mid) = bundle.mount_id
        && registry.get(mid).is_none()
    {
        return Err(QueryError::CodecError(format!(
            "source mount `{mid}` not found or excluded"
        )));
    }
    let mut stats = TierAIngestStats::default();
    let resolve = |file: &str| -> Option<String> {
        if let Some(ref mid) = bundle.mount_id {
            // HYGIENE: path traversal/confinement rejections are counted in stats.rejected_paths
            registry.resolve_path(mid, file).ok()
        } else {
            Some(file.to_string())
        }
    };

    let mut chains =
        ingestor.ingest_go_pclntab(&bundle.go_pclntab, bundle.role, bundle.unverified_source);
    chains.extend(ingestor.ingest_dwarf_lines(
        &bundle.dwarf_lines,
        bundle.role,
        bundle.unverified_source,
    ));
    for mut chain in chains {
        let mut kept = Vec::with_capacity(chain.frames.len());
        for mut frame in chain.frames {
            if let Some(p) = resolve(&frame.file) {
                frame.file = p;
                kept.push(frame);
            } else {
                stats.rejected_paths += 1;
            }
        }
        if !kept.is_empty() {
            chain.frames = kept;
            span_index.insert(chain);
            stats.spans_inserted += 1;
        }
    }

    for mut def in ingestor.ingest_debug_macros(&bundle.debug_macros, bundle.role) {
        if !def.file.is_empty() {
            let Some(p) = resolve(&def.file) else {
                stats.rejected_paths += 1;
                continue;
            };
            def.file = p;
        }
        macro_catalog
            .insert_macro_def(def)
            .map_err(|err| QueryError::CodecError(err.to_string()))?;
        stats.macros_inserted += 1;
    }

    let btf = ingestor.ingest_btf_types(&bundle.btf_types, bundle.unverified_source);
    stats.layouts_inserted = btf.len();
    layouts.extend(btf);
    Ok(stats)
}
