//! `N:M` [`SourceSpanChain`] bidirectional index, selector parsers, and Tier-C pure-Rust
//! `#ifdef`-tolerant [`MacroCatalog`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, SourceRole};
use serde::{Deserialize, Serialize};

use crate::source_mount::{MAX_MACRO_ENTRIES, MAX_SOURCE_BYTES, SourceMountError};

/// Single source location attached to a machine-code address.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceSpan {
    /// Source file path or normalized mount-relative label.
    pub file: String,
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number (`0` when unavailable).
    pub col: u32,
    /// Provenance role of the originating mount.
    pub role: SourceRole,
    /// `true` when matched heuristically without verified compiler debug info.
    pub unverified_source: bool,
}

/// `N:M` source-span chain capturing inline frames, macro spelling/expansion sites, and ICF.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceSpanChain {
    /// Guest instruction address.
    pub pc: Address,
    /// Inline frame stack (innermost first).
    pub frames: Vec<SourceSpan>,
    /// Original macro spelling site, when `pc` originated inside a macro expansion.
    pub spelling_span: Option<SourceSpan>,
    /// Macro invocation / expansion site.
    pub expansion_span: Option<SourceSpan>,
    /// Optional Identical Code Folding (ICF) equivalence group identifier.
    pub icf_group: Option<u32>,
}

/// Bidirectional deterministic index between machine-code [`Address`]es and [`SourceSpanChain`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceSpanIndex {
    by_pc: BTreeMap<Address, Vec<SourceSpanChain>>,
    by_file_line: BTreeMap<(String, u32), BTreeSet<Address>>,
    by_icf_group: BTreeMap<u32, BTreeSet<Address>>,
}

impl SourceSpanIndex {
    /// Create an empty bidirectional span index.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            by_pc: BTreeMap::new(),
            by_file_line: BTreeMap::new(),
            by_icf_group: BTreeMap::new(),
        }
    }

    /// Insert a [`SourceSpanChain`], indexing every frame, macro span, and optional ICF group.
    pub fn insert(&mut self, chain: SourceSpanChain) {
        let pc = chain.pc;
        for span in chain
            .frames
            .iter()
            .chain(chain.spelling_span.iter())
            .chain(chain.expansion_span.iter())
        {
            let _ins = self
                .by_file_line
                .entry((span.file.clone(), span.line))
                .or_default()
                .insert(pc);
        }
        if let Some(group) = chain.icf_group {
            let _ins = self.by_icf_group.entry(group).or_default().insert(pc);
        }
        let slot = self.by_pc.entry(pc).or_default();
        if !slot.contains(&chain) {
            slot.push(chain);
        }
    }

    /// Return all [`SourceSpanChain`]s associated with `addr`.
    #[must_use]
    pub fn spans_for_pc(&self, addr: Address) -> &[SourceSpanChain] {
        self.by_pc.get(&addr).map_or(&[], Vec::as_slice)
    }

    /// Return chains at `addr` with any span belonging to an excluded [`SourceRole`] stripped.
    #[must_use]
    pub fn spans_for_pc_filtered(
        &self,
        addr: Address,
        excluded_roles: &BTreeSet<SourceRole>,
    ) -> Vec<SourceSpanChain> {
        let mut out = Vec::new();
        for chain in self.spans_for_pc(addr) {
            let frames: Vec<SourceSpan> = chain
                .frames
                .iter()
                .filter(|s| !excluded_roles.contains(&s.role))
                .cloned()
                .collect();
            let spelling_span = chain
                .spelling_span
                .as_ref()
                .filter(|s| !excluded_roles.contains(&s.role))
                .cloned();
            let expansion_span = chain
                .expansion_span
                .as_ref()
                .filter(|s| !excluded_roles.contains(&s.role))
                .cloned();
            if !frames.is_empty() || spelling_span.is_some() || expansion_span.is_some() {
                out.push(SourceSpanChain {
                    pc: chain.pc,
                    frames,
                    spelling_span,
                    expansion_span,
                    icf_group: chain.icf_group,
                });
            }
        }
        out
    }

    /// Return all sorted, deduplicated machine-code addresses mapped to `(file, line)`.
    #[must_use]
    pub fn pcs_for_file_line(&self, file: &str, line: u32) -> Vec<Address> {
        self.by_file_line
            .get(&(file.to_string(), line))
            .map_or_else(Vec::new, |set| set.iter().copied().collect())
    }

    /// Variant of [`Self::pcs_for_file_line`] omitting PCs whose matching spans are excluded.
    #[must_use]
    pub fn pcs_for_file_line_filtered(
        &self,
        file: &str,
        line: u32,
        excluded_roles: &BTreeSet<SourceRole>,
    ) -> Vec<Address> {
        self.pcs_for_file_line(file, line)
            .into_iter()
            .filter(|&pc| {
                self.spans_for_pc_filtered(pc, excluded_roles)
                    .iter()
                    .any(|c| {
                        c.frames
                            .iter()
                            .chain(c.spelling_span.iter())
                            .chain(c.expansion_span.iter())
                            .any(|s| s.file == file && s.line == line)
                    })
            })
            .collect()
    }

    /// Return all sorted addresses sharing an ICF equivalence group identifier.
    #[must_use]
    pub fn pcs_in_icf_group(&self, group: u32) -> Vec<Address> {
        self.by_icf_group
            .get(&group)
            .map_or_else(Vec::new, |set| set.iter().copied().collect())
    }

    /// Variant of [`Self::pcs_in_icf_group`] omitting PCs whose chains in `group` are excluded.
    #[must_use]
    pub fn pcs_in_icf_group_filtered(
        &self,
        group: u32,
        excluded_roles: &BTreeSet<SourceRole>,
    ) -> Vec<Address> {
        self.pcs_in_icf_group(group)
            .into_iter()
            .filter(|&pc| {
                self.spans_for_pc_filtered(pc, excluded_roles)
                    .iter()
                    .any(|c| c.icf_group == Some(group))
            })
            .collect()
    }

    /// Resolve an `@file:line` (or `file:line`) selector to its mapped addresses.
    #[must_use]
    pub fn select_pcs(&self, selector: &str) -> Option<Vec<Address>> {
        let (file, line) = parse_file_line_selector(selector)?;
        Some(self.pcs_for_file_line(file, line))
    }

    /// Variant of [`Self::select_pcs`] omitting PCs whose matching spans are excluded.
    #[must_use]
    pub fn select_pcs_filtered(
        &self,
        selector: &str,
        excluded_roles: &BTreeSet<SourceRole>,
    ) -> Option<Vec<Address>> {
        let (file, line) = parse_file_line_selector(selector)?;
        Some(self.pcs_for_file_line_filtered(file, line, excluded_roles))
    }

    /// Return the total number of indexed [`SourceSpanChain`] entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_pc.values().map(Vec::len).sum()
    }

    /// Return `true` when the index contains zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_pc.is_empty()
    }
}

/// Parse an `@file:line` (or `file:line`) selector, rejecting traversal segments and NUL bytes.
#[must_use]
pub fn parse_file_line_selector(selector: &str) -> Option<(&str, u32)> {
    let trimmed = selector.trim();
    let body = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let (file, line_str) = body.rsplit_once(':')?;
    if file.is_empty() || file.contains('\0') || file.split(['/', '\\']).any(|s| s == "..") {
        return None;
    }
    // HYGIENE: invalid or non-numeric line suffix returns None cleanly
    let line: u32 = line_str.parse().ok()?;
    (line > 0).then_some((file, line))
}

/// Parse an `@Struct.field` (or `Struct.field`) selector into `(struct_name, field_name)`.
#[must_use]
pub fn parse_struct_field_selector(selector: &str) -> Option<(&str, &str)> {
    let trimmed = selector.trim();
    let body = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let (st, field) = body.split_once('.')?;
    (is_ident(st) && is_ident(field)).then_some((st, field))
}

/// Single preprocessor `#define` entry recorded by [`MacroCatalog`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MacroDef {
    /// Macro identifier.
    pub name: String,
    /// Parameter names for function-like macros (`None` for object-like macros).
    pub params: Option<Vec<String>>,
    /// Trimmed replacement body.
    pub value: String,
    /// Source file label.
    pub file: String,
    /// 1-based starting line number.
    pub line: u32,
    /// Provenance role of the scanned source.
    pub role: SourceRole,
}

/// Tier-C pure-Rust `#ifdef`-tolerant preprocessor macro and configuration-flag catalog.
///
/// Strictly line-based (zero C `tree-sitter`) and bounded by [`MAX_SOURCE_BYTES`] (`16 MiB`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroCatalog {
    defines: BTreeMap<String, Vec<MacroDef>>,
    config_flags: BTreeSet<String>,
    #[serde(default)]
    config_flag_roles: BTreeMap<String, BTreeSet<SourceRole>>,
    total_defs: usize,
}

impl MacroCatalog {
    /// Create an empty [`MacroCatalog`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            defines: BTreeMap::new(),
            config_flags: BTreeSet::new(),
            config_flag_roles: BTreeMap::new(),
            total_defs: 0,
        }
    }

    /// Scan `src` (bounded by [`MAX_SOURCE_BYTES`]) for `#define` and `#ifdef`/`#ifndef`/
    /// `#if defined(...)` directives. Returns the number of newly added macro definitions.
    pub fn scan_str(
        &mut self,
        file: &str,
        role: SourceRole,
        src: &str,
    ) -> Result<usize, SourceMountError> {
        if src.len() > MAX_SOURCE_BYTES {
            return Err(SourceMountError::SourceTooLarge {
                bytes: src.len(),
                limit: MAX_SOURCE_BYTES,
            });
        }
        let mut added = 0usize;
        let mut in_block_comment = false;
        let mut lines = src.lines().enumerate();
        while let Some((idx, first)) = lines.next() {
            let start_line = (idx + 1) as u32;
            let mut logical = first.trim_end_matches('\r').to_string();
            while logical.ends_with('\\') {
                logical.pop();
                if let Some((_, next_line)) = lines.next() {
                    logical.push_str(next_line.trim_end_matches('\r'));
                } else {
                    break;
                }
            }
            let cleaned = strip_comments(&logical, &mut in_block_comment);
            let Some(rest) = cleaned.trim_start().strip_prefix('#') else {
                continue;
            };
            let rest = rest.trim_start();
            let dir_end = rest
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            let directive = &rest[..dir_end];
            let body = rest[dir_end..].trim_start();
            match directive {
                "define" => {
                    if let Some((name, params, value)) = parse_define_body(body) {
                        if self.total_defs >= MAX_MACRO_ENTRIES {
                            return Err(SourceMountError::MacroLimitExceeded {
                                limit: MAX_MACRO_ENTRIES,
                            });
                        }
                        self.defines
                            .entry(name.clone())
                            .or_default()
                            .push(MacroDef {
                                name,
                                params,
                                value,
                                file: file.to_string(),
                                line: start_line,
                                role,
                            });
                        self.total_defs += 1;
                        added += 1;
                    }
                }
                "ifdef" | "ifndef" => {
                    let flag_end = body
                        .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .unwrap_or(body.len());
                    let flag = &body[..flag_end];
                    if is_ident(flag) {
                        self.record_config_flag(flag, role)?;
                    }
                }
                "if" | "elif" => {
                    let mut found = BTreeSet::new();
                    collect_defined_flags(body, &mut found);
                    for flag in found {
                        self.record_config_flag(&flag, role)?;
                    }
                }
                _ => {}
            }
        }
        Ok(added)
    }

    /// Insert a single pre-parsed [`MacroDef`] (e.g. from Tier-A `.debug_macro`), enforcing
    /// [`MAX_MACRO_ENTRIES`].
    pub fn insert_macro_def(&mut self, def: MacroDef) -> Result<(), SourceMountError> {
        if self.total_defs >= MAX_MACRO_ENTRIES {
            return Err(SourceMountError::MacroLimitExceeded {
                limit: MAX_MACRO_ENTRIES,
            });
        }
        self.defines.entry(def.name.clone()).or_default().push(def);
        self.total_defs += 1;
        Ok(())
    }

    /// Look up all definitions recorded for `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> &[MacroDef] {
        self.defines.get(name).map_or(&[], Vec::as_slice)
    }

    /// Look up definitions for `name` excluding any [`SourceRole`] in `excluded_roles`.
    #[must_use]
    pub fn get_filtered(
        &self,
        name: &str,
        excluded_roles: &BTreeSet<SourceRole>,
    ) -> Vec<&MacroDef> {
        self.get(name)
            .iter()
            .filter(|def| !excluded_roles.contains(&def.role))
            .collect()
    }

    fn record_config_flag(&mut self, flag: &str, role: SourceRole) -> Result<(), SourceMountError> {
        if !self.config_flags.contains(flag) && self.config_flags.len() >= MAX_MACRO_ENTRIES {
            return Err(SourceMountError::MacroLimitExceeded {
                limit: MAX_MACRO_ENTRIES,
            });
        }
        let _ins = self.config_flags.insert(flag.to_string());
        let _role_ins = self
            .config_flag_roles
            .entry(flag.to_string())
            .or_default()
            .insert(role);
        Ok(())
    }

    /// Borrow all recorded preprocessor definitions keyed by macro name.
    #[must_use]
    pub const fn defines(&self) -> &BTreeMap<String, Vec<MacroDef>> {
        &self.defines
    }

    /// Return recorded preprocessor definitions excluding any [`SourceRole`] in `excluded_roles`.
    #[must_use]
    pub fn defines_filtered(
        &self,
        excluded_roles: &BTreeSet<SourceRole>,
    ) -> BTreeMap<String, Vec<&MacroDef>> {
        let mut out = BTreeMap::new();
        for (name, defs) in &self.defines {
            let kept: Vec<&MacroDef> = defs
                .iter()
                .filter(|d| !excluded_roles.contains(&d.role))
                .collect();
            if !kept.is_empty() {
                let _prev = out.insert(name.clone(), kept);
            }
        }
        out
    }

    /// Borrow all configuration flag names observed in `#ifdef`/`#ifndef`/`#if defined(...)`.
    #[must_use]
    pub const fn config_flags(&self) -> &BTreeSet<String> {
        &self.config_flags
    }

    /// Return configuration flags observed in at least one source role not in `excluded_roles`.
    #[must_use]
    pub fn config_flags_filtered(&self, excluded_roles: &BTreeSet<SourceRole>) -> BTreeSet<String> {
        self.config_flag_roles
            .iter()
            .filter(|(_, roles)| roles.iter().any(|r| !excluded_roles.contains(r)))
            .map(|(flag, _)| flag.clone())
            .collect()
    }

    /// Return the total number of stored macro definitions.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.total_defs
    }

    /// Return `true` when zero macro definitions have been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_defs == 0
    }
}

fn strip_comments(line: &str, in_block_comment: &mut bool) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut copy_start = 0usize;
    let mut in_str: Option<u8> = None;
    let flush = |out: &mut String, start: &mut usize, end: usize| {
        if end > *start {
            out.push_str(&line[*start..end]);
        }
        *start = end;
    };
    while i < bytes.len() {
        if *in_block_comment {
            if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                *in_block_comment = false;
                i += 2;
                copy_start = i;
                out.push(' ');
            } else {
                i += 1;
            }
            continue;
        }
        let b = bytes[i];
        if let Some(q) = in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_str = Some(b);
            i += 1;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            flush(&mut out, &mut copy_start, i);
            return out;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            flush(&mut out, &mut copy_start, i);
            *in_block_comment = true;
            i += 2;
            copy_start = i;
        } else {
            i += 1;
        }
    }
    if !*in_block_comment {
        flush(&mut out, &mut copy_start, bytes.len());
    }
    out
}

fn parse_define_body(body: &str) -> Option<(String, Option<Vec<String>>, String)> {
    let name_end = body
        .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .unwrap_or(body.len());
    let name = &body[..name_end];
    if !is_ident(name) {
        return None;
    }
    let after_name = &body[name_end..];
    if let Some(param_rest) = after_name.strip_prefix('(') {
        let close = param_rest.find(')')?;
        let raw_params = param_rest[..close].trim();
        let params: Vec<String> = if raw_params.is_empty() {
            Vec::new()
        } else {
            raw_params
                .split(',')
                .map(|p| p.trim().to_string())
                .collect()
        };
        let value = param_rest[close + 1..].trim().to_string();
        Some((name.to_string(), Some(params), value))
    } else {
        Some((name.to_string(), None, after_name.trim().to_string()))
    }
}

fn collect_defined_flags(expr: &str, out: &mut BTreeSet<String>) {
    let bytes = expr.as_bytes();
    let kw = b"defined";
    let mut i = 0usize;
    while i + kw.len() <= bytes.len() {
        let before_ok = i == 0 || !is_ident_continue(bytes[i - 1]);
        let after_ok = i + kw.len() == bytes.len() || !is_ident_continue(bytes[i + kw.len()]);
        if before_ok && after_ok && &bytes[i..i + kw.len()] == kw {
            let mut j = i + kw.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
            }
            let start = j;
            while j < bytes.len() && is_ident_continue(bytes[j]) {
                j += 1;
            }
            let ident = &expr[start..j];
            if is_ident(ident) {
                let _ins = out.insert(ident.to_string());
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

fn is_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes.iter().all(|&b| is_ident_continue(b))
}

const fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}
