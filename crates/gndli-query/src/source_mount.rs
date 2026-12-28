//! `G30` reversible external-reference `SourceMount`, `N:M` [`SourceSpanChain`] index,
//! Tier-C pure-Rust `#ifdef`-tolerant [`MacroCatalog`], fail-closed [`LayoutDriftChecker`],
//! and scoped UB-elision / dead-zeroize / non-constant-time auditor.
//!
//! Strictly binary-focused: source files are **never** copied into `ProgramDb`, the default
//! [`SourceScope`] is [`SourceScope::Binary`], unverified source mappings fail closed as
//! [`AlignmentStatus::Inconclusive`], and every audit finding is tagged `F1` (or `F0` when
//! `unverified_source` is `true`).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{SourceCopyleftKind, SourceRole};
use serde::{Deserialize, Serialize};

pub use crate::source_mount_audit::{
    AlignmentOutcome, AlignmentStatus, FieldDriftReport, LayoutCheckReport, LayoutDrift,
    LayoutDriftChecker, SourceAuditInput, SourceAuditKind, SourceCheckHint, SourceFieldLayout,
    SourceStructLayout, SourceToBinaryAligner, audit_source_vs_binary, callee_names_from_view,
    classify_source_line,
};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::source_mount_bwrap::{
    BwrapExecOutput, DEFAULT_BWRAP_PATH, TierBBwrapPlan, TierBRunner, TierBRunnerConfig, find_bwrap,
};
pub use crate::source_mount_bwrap::{
    CompileCommandEntry, DEFAULT_BWRAP_TIMEOUT_MS, MAX_COMPILE_COMMANDS,
    parse_compile_commands_json, parse_rust_dwarf_field_projection,
};
pub use crate::source_mount_spans::{
    MacroCatalog, MacroDef, SourceSpan, SourceSpanChain, SourceSpanIndex, parse_file_line_selector,
    parse_struct_field_selector,
};
pub use crate::source_mount_tier::{
    AnalysisScope, BinaryFlagEvidence, BtfFieldRecord, BtfTypeRecord, ConfigFlagHint,
    ConfigFlagInferrer, DebugMacroRecord, DefaultTierAIngestor, DexNativeMethod, DwarfLineRecord,
    GoPclnEntry, InferredFlagState, InferredFlagValue, JniLink, JniLinkKind, MAX_MAPPING_LINES,
    MiscompileCheck, MiscompileKind, R8ClassMapping, R8Mapping, R8MemberMapping,
    RegisteredNativeBinding, SupplyChainInput, TierABundle, TierAIngestStats, TierASourceIngestor,
    audit_miscompile, audit_supply_chain, encode_jni_mangled, ingest_tier_a_into, jni_long_symbol,
    jni_short_symbol, link_jni_natives,
};

/// Hard upper bound (`16 MiB`) on a single source buffer scanned by [`MacroCatalog`].
pub const MAX_SOURCE_BYTES: usize = 16 * 1024 * 1024;

/// Hard upper bound on total macro definitions retained inside one [`MacroCatalog`].
pub const MAX_MACRO_ENTRIES: usize = 65_536;

/// Typed errors returned by [`SourceMountRegistry`] and [`MacroCatalog`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SourceMountError {
    /// Mount identifier was empty or contained whitespace/NUL.
    #[error("source mount id must be non-empty and free of NUL bytes")]
    EmptyMountId,
    /// A mount with the same identifier is already registered.
    #[error("duplicate source mount `{0}`")]
    DuplicateMount(String),
    /// Referenced mount identifier does not exist or is hidden by `--exclude-source-role`.
    #[error("source mount `{0}` not found")]
    MountNotFound(String),
    /// Mount `root_label` was empty, bare `/`, or contained `..` / NUL.
    #[error("invalid source mount root label `{0}`")]
    InvalidRoot(String),
    /// Path contained a NUL byte, `..` traversal segment, drive prefix, or escaped `root_label`.
    #[error("path traversal rejected for mount `{mount_id}` (`{path}`): {reason}")]
    PathTraversal {
        /// Mount identifier.
        mount_id: String,
        /// Rejected input path.
        path: String,
        /// Short rejection reason.
        reason: String,
    },
    /// A `path_remap` rule violated root confinement or syntax rules.
    #[error("invalid path remap `{from}` -> `{to}` for mount `{mount_id}`: {reason}")]
    InvalidRemap {
        /// Mount identifier.
        mount_id: String,
        /// Remap source prefix.
        from: String,
        /// Remap destination prefix.
        to: String,
        /// Short rejection reason.
        reason: String,
    },
    /// Source buffer exceeded [`MAX_SOURCE_BYTES`].
    #[error("source input size {bytes} bytes exceeds limit {limit} bytes")]
    SourceTooLarge {
        /// Supplied byte length.
        bytes: usize,
        /// Enforced inclusive limit.
        limit: usize,
    },
    /// Macro definition count exceeded [`MAX_MACRO_ENTRIES`].
    #[error("macro catalog exceeded limit of {limit} entries")]
    MacroLimitExceeded {
        /// Enforced inclusive limit.
        limit: usize,
    },
}

/// Active visibility scope for source-mounted overlays (`--scope binary|source|both`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SourceScope {
    /// Binary IR only; source overlays are hidden (default).
    #[default]
    Binary,
    /// Source-mounted entities only.
    Source,
    /// Both binary IR and source-mounted overlays.
    Both,
}

impl SourceScope {
    /// Return `true` when source overlays should be consulted (`Source` or `Both`).
    #[must_use]
    pub const fn includes_source(self) -> bool {
        matches!(self, Self::Source | Self::Both)
    }

    /// Return `true` when binary facts should be consulted (`Binary` or `Both`).
    #[must_use]
    pub const fn includes_binary(self) -> bool {
        matches!(self, Self::Binary | Self::Both)
    }
}

/// External-reference descriptor for one mounted source tree (never stores file contents).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceMountEntry {
    /// Unique stable mount identifier.
    pub id: String,
    /// Logical root label or base directory prefix confining resolved paths.
    pub root_label: String,
    /// Provenance role of this source tree (used by `--exclude-source-role`).
    pub role: SourceRole,
    /// License-family classification of this source tree.
    pub license: SourceCopyleftKind,
    /// Ordered `(from_prefix, to_prefix)` compile-path remap pairs.
    pub path_remap: Vec<(String, String)>,
}

#[derive(Deserialize)]
struct RawSourceMountRegistry {
    mounts: BTreeMap<String, SourceMountEntry>,
    #[serde(default)]
    excluded_roles: BTreeSet<SourceRole>,
    #[serde(default)]
    scope: SourceScope,
}

impl TryFrom<RawSourceMountRegistry> for SourceMountRegistry {
    type Error = SourceMountError;

    fn try_from(raw: RawSourceMountRegistry) -> Result<Self, Self::Error> {
        let mut reg = Self {
            mounts: BTreeMap::new(),
            excluded_roles: raw.excluded_roles,
            scope: raw.scope,
        };
        for (key, entry) in raw.mounts {
            if key != entry.id {
                return Err(SourceMountError::InvalidRoot(format!(
                    "mount key `{key}` does not match entry id `{}`",
                    entry.id
                )));
            }
            reg.mount(entry)?;
        }
        Ok(reg)
    }
}

/// Reversible registry of external [`SourceMountEntry`] descriptors with role filtering and
/// strict path-traversal containment.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawSourceMountRegistry")]
pub struct SourceMountRegistry {
    mounts: BTreeMap<String, SourceMountEntry>,
    excluded_roles: BTreeSet<SourceRole>,
    scope: SourceScope,
}

impl SourceMountRegistry {
    /// Create an empty registry defaulting to [`SourceScope::Binary`] and no excluded roles.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mounts: BTreeMap::new(),
            excluded_roles: BTreeSet::new(),
            scope: SourceScope::Binary,
        }
    }

    /// Set the active [`SourceScope`] using builder chaining.
    #[must_use]
    pub const fn with_scope(mut self, scope: SourceScope) -> Self {
        self.scope = scope;
        self
    }

    /// Return the active [`SourceScope`].
    #[must_use]
    pub const fn scope(&self) -> SourceScope {
        self.scope
    }

    /// Update the active [`SourceScope`].
    pub const fn set_scope(&mut self, scope: SourceScope) {
        self.scope = scope;
    }

    /// Hide mounts and spans tagged with `role` (e.g. `SourceRole::Leak`).
    pub fn exclude_role(&mut self, role: SourceRole) {
        let _ins = self.excluded_roles.insert(role);
    }

    /// Hide mounts and spans tagged with any role in `roles` (`--exclude-source-role`).
    pub fn exclude_source_roles(&mut self, roles: impl IntoIterator<Item = SourceRole>) {
        for role in roles {
            self.exclude_role(role);
        }
    }

    /// Builder helper hiding mounts and spans tagged with any role in `roles`.
    #[must_use]
    pub fn with_excluded_roles(mut self, roles: impl IntoIterator<Item = SourceRole>) -> Self {
        self.exclude_source_roles(roles);
        self
    }

    /// Re-enable visibility for `role`.
    pub fn include_role(&mut self, role: SourceRole) {
        let _rem = self.excluded_roles.remove(&role);
    }

    /// Borrow the set of excluded [`SourceRole`]s.
    #[must_use]
    pub const fn excluded_roles(&self) -> &BTreeSet<SourceRole> {
        &self.excluded_roles
    }

    /// Return `true` when `role` is excluded from outputs and resolution.
    #[must_use]
    pub fn is_role_excluded(&self, role: SourceRole) -> bool {
        self.excluded_roles.contains(&role)
    }

    /// Register a new external source mount after validating its root label and path remaps.
    pub fn mount(&mut self, mut entry: SourceMountEntry) -> Result<(), SourceMountError> {
        if entry.id.is_empty()
            || entry.id.chars().any(char::is_whitespace)
            || entry.id.contains('\0')
        {
            return Err(SourceMountError::EmptyMountId);
        }
        if self.mounts.contains_key(&entry.id) {
            return Err(SourceMountError::DuplicateMount(entry.id));
        }
        let norm_root = normalize_root_label(&entry.root_label)?;
        let mut norm_remaps = Vec::with_capacity(entry.path_remap.len());
        for (from, to) in &entry.path_remap {
            let nf = normalize_remap_from(&entry.id, from, to)?;
            let nt = normalize_remap_to(&entry.id, from, to, &norm_root)?;
            norm_remaps.push((nf, nt));
        }
        entry.root_label = norm_root;
        entry.path_remap = norm_remaps;
        let _prev = self.mounts.insert(entry.id.clone(), entry);
        Ok(())
    }

    /// Reversibly remove mount `id`, returning its descriptor (zero residual state).
    pub fn unmount(&mut self, id: &str) -> Result<SourceMountEntry, SourceMountError> {
        self.mounts
            .remove(id)
            .ok_or_else(|| SourceMountError::MountNotFound(id.to_string()))
    }

    /// Look up mount `id` if present and not excluded by [`Self::excluded_roles`].
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&SourceMountEntry> {
        self.mounts
            .get(id)
            .filter(|entry| !self.is_role_excluded(entry.role))
    }

    /// Return all visible mounts in deterministic identifier order (excluding hidden roles).
    #[must_use]
    pub fn entries(&self) -> Vec<&SourceMountEntry> {
        self.mounts
            .values()
            .filter(|entry| !self.is_role_excluded(entry.role))
            .collect()
    }

    /// Return the total number of registered mounts (including currently hidden roles).
    #[must_use]
    pub fn total_len(&self) -> usize {
        self.mounts.len()
    }

    /// Resolve and strictly confine `raw_path` beneath `mount_id`'s `root_label`.
    ///
    /// Rejects NUL bytes, `..` traversal components (before or after remap), UNC/drive prefixes,
    /// hidden mounts (e.g. `SourceRole::Leak`), and any absolute path escaping `root_label`.
    pub fn resolve_path(&self, mount_id: &str, raw_path: &str) -> Result<String, SourceMountError> {
        let entry = self
            .get(mount_id)
            .ok_or_else(|| SourceMountError::MountNotFound(mount_id.to_string()))?;
        let norm_root = normalize_root_label(&entry.root_label)?;
        validate_no_nul_or_traversal(mount_id, raw_path, raw_path)?;
        let (is_abs, segs) = split_clean_path(mount_id, raw_path, raw_path)?;
        let normalized_raw = format_clean_path(is_abs, &segs);

        let mut best_match: Option<(usize, &str, String)> = None;
        for (from, to) in &entry.path_remap {
            let nf = normalize_remap_from(mount_id, from, to)?;
            let nt = normalize_remap_to(mount_id, from, to, &norm_root)?;
            if let Some(rest) = strip_prefix_segment(&normalized_raw, &nf) {
                let score = nf.len();
                if best_match.as_ref().is_none_or(|(b, _, _)| score > *b) {
                    best_match = Some((score, rest, nt));
                }
            }
        }

        let candidate = if let Some((_, rest, to)) = best_match {
            if to.is_empty() || to == "." {
                rest.to_string()
            } else if rest.is_empty() {
                to
            } else {
                format!("{}/{}", to.trim_end_matches('/'), rest)
            }
        } else {
            normalized_raw
        };

        validate_no_nul_or_traversal(mount_id, raw_path, &candidate)?;
        let (cand_abs, cand_segs) = split_clean_path(mount_id, raw_path, &candidate)?;
        let resolved = if cand_abs {
            let joined = format_clean_path(true, &cand_segs);
            if strip_prefix_segment(&joined, &norm_root).is_none() {
                return Err(SourceMountError::PathTraversal {
                    mount_id: mount_id.to_string(),
                    path: raw_path.to_string(),
                    reason: format!("absolute path escapes root `{norm_root}`"),
                });
            }
            joined
        } else if cand_segs.is_empty() {
            norm_root.clone()
        } else {
            format!("{norm_root}/{}", cand_segs.join("/"))
        };

        if strip_prefix_segment(&resolved, &norm_root).is_none() {
            return Err(SourceMountError::PathTraversal {
                mount_id: mount_id.to_string(),
                path: raw_path.to_string(),
                reason: format!("resolved path escapes root `{norm_root}`"),
            });
        }
        Ok(resolved)
    }
}

fn normalize_root_label(root: &str) -> Result<String, SourceMountError> {
    if root.is_empty() || root.contains('\0') {
        return Err(SourceMountError::InvalidRoot(root.to_string()));
    }
    let replaced = root.replace('\\', "/");
    if replaced.starts_with("//") {
        return Err(SourceMountError::InvalidRoot(root.to_string()));
    }
    let is_abs = replaced.starts_with('/');
    let mut segs = Vec::new();
    for seg in replaced.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." || (segs.is_empty() && has_drive_prefix(seg)) {
            return Err(SourceMountError::InvalidRoot(root.to_string()));
        }
        segs.push(seg);
    }
    if segs.is_empty() {
        return Err(SourceMountError::InvalidRoot(root.to_string()));
    }
    Ok(format_clean_path(is_abs, &segs))
}

fn normalize_remap_from(mount_id: &str, from: &str, to: &str) -> Result<String, SourceMountError> {
    if from.is_empty() || from.contains('\0') {
        return Err(SourceMountError::InvalidRemap {
            mount_id: mount_id.to_string(),
            from: from.to_string(),
            to: to.to_string(),
            reason: "remap source prefix is empty or contains NUL".to_string(),
        });
    }
    let replaced = from.replace('\\', "/");
    let is_abs = replaced.starts_with('/');
    let mut segs = Vec::new();
    for seg in replaced.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(SourceMountError::InvalidRemap {
                mount_id: mount_id.to_string(),
                from: from.to_string(),
                to: to.to_string(),
                reason: "remap source prefix contains `..`".to_string(),
            });
        }
        segs.push(seg);
    }
    if segs.is_empty() {
        return Err(SourceMountError::InvalidRemap {
            mount_id: mount_id.to_string(),
            from: from.to_string(),
            to: to.to_string(),
            reason: "remap source prefix must have at least one path segment".to_string(),
        });
    }
    Ok(format_clean_path(is_abs, &segs))
}

fn normalize_remap_to(
    mount_id: &str,
    from: &str,
    to: &str,
    norm_root: &str,
) -> Result<String, SourceMountError> {
    if to.contains('\0') {
        return Err(SourceMountError::InvalidRemap {
            mount_id: mount_id.to_string(),
            from: from.to_string(),
            to: to.to_string(),
            reason: "remap destination contains NUL".to_string(),
        });
    }
    let replaced = to.replace('\\', "/");
    if replaced.starts_with("//") {
        return Err(SourceMountError::InvalidRemap {
            mount_id: mount_id.to_string(),
            from: from.to_string(),
            to: to.to_string(),
            reason: "remap destination may not be a UNC path".to_string(),
        });
    }
    let is_abs = replaced.starts_with('/');
    let mut segs = Vec::new();
    for seg in replaced.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." || (segs.is_empty() && has_drive_prefix(seg)) {
            return Err(SourceMountError::InvalidRemap {
                mount_id: mount_id.to_string(),
                from: from.to_string(),
                to: to.to_string(),
                reason: "remap destination contains `..` or drive prefix".to_string(),
            });
        }
        segs.push(seg);
    }
    let norm = format_clean_path(is_abs, &segs);
    if is_abs && strip_prefix_segment(&norm, norm_root).is_none() {
        return Err(SourceMountError::InvalidRemap {
            mount_id: mount_id.to_string(),
            from: from.to_string(),
            to: to.to_string(),
            reason: format!("remap destination escapes root `{norm_root}`"),
        });
    }
    Ok(norm)
}

fn validate_no_nul_or_traversal(
    mount_id: &str,
    raw_path: &str,
    candidate: &str,
) -> Result<(), SourceMountError> {
    if candidate.is_empty() {
        return Err(SourceMountError::PathTraversal {
            mount_id: mount_id.to_string(),
            path: raw_path.to_string(),
            reason: "empty path".to_string(),
        });
    }
    if candidate.contains('\0') {
        return Err(SourceMountError::PathTraversal {
            mount_id: mount_id.to_string(),
            path: raw_path.to_string(),
            reason: "contains NUL byte".to_string(),
        });
    }
    let replaced = candidate.replace('\\', "/");
    if replaced.starts_with("//") {
        return Err(SourceMountError::PathTraversal {
            mount_id: mount_id.to_string(),
            path: raw_path.to_string(),
            reason: "UNC path disallowed".to_string(),
        });
    }
    for seg in replaced.split('/') {
        if seg == ".." {
            return Err(SourceMountError::PathTraversal {
                mount_id: mount_id.to_string(),
                path: raw_path.to_string(),
                reason: "contains `..` traversal segment".to_string(),
            });
        }
    }
    Ok(())
}

fn split_clean_path(
    mount_id: &str,
    raw_path: &str,
    candidate: &str,
) -> Result<(bool, Vec<String>), SourceMountError> {
    let replaced = candidate.replace('\\', "/");
    let is_abs = replaced.starts_with('/');
    let mut segs = Vec::new();
    for seg in replaced.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if segs.is_empty() && has_drive_prefix(seg) {
            return Err(SourceMountError::PathTraversal {
                mount_id: mount_id.to_string(),
                path: raw_path.to_string(),
                reason: "drive-letter prefix disallowed".to_string(),
            });
        }
        segs.push(seg.to_string());
    }
    Ok((is_abs, segs))
}

fn has_drive_prefix(seg: &str) -> bool {
    let bytes = seg.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn format_clean_path<S: AsRef<str>>(is_abs: bool, segs: &[S]) -> String {
    let mut out = String::new();
    if is_abs {
        out.push('/');
    }
    for (idx, seg) in segs.iter().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        out.push_str(seg.as_ref());
    }
    out
}

fn strip_prefix_segment<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
    if path == prefix {
        return Some("");
    }
    let rest = path.strip_prefix(prefix)?;
    rest.strip_prefix('/')
}
