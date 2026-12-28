// SPDX-License-Identifier: MIT OR Apache-2.0
//! Flattened MCP `source` tool arguments for `audit_tiers` and `overlay_enrich`.

use std::path::{Path, PathBuf};

use gndli_core::SourceRole;
use gndli_query::SourceStructLayout;
use schemars::JsonSchema;
use serde::Deserialize;

use super::dto::{
    JniLinkInput, SourceAlignArg, SourceAuditScope, SourceTierRequest, TierAInput, TierBRequest,
};
use crate::mcp_types::SchemaObject;
use crate::session_overlay_ext::{OverlayEnrichRequest, TtdRegSnapshotArg, WatchBadgeArg};

/// Default compilation database filename resolved beneath `root` when only `allow_tier_b` is set.
pub const DEFAULT_COMPILE_COMMANDS_FILE: &str = "compile_commands.json";

/// Scoped-audit options consumed by `source(action="audit_tiers")`.
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct SourceTierArgs {
    /// Visibility scope (`binary|source|both`, default `both`).
    pub scope: Option<SourceAuditScope>,
    /// Supplied Tier-A bundle (`go_pclntab`, `dwarf_lines`, `debug_macros`, `btf_types`).
    pub tier_a: Option<TierAInput>,
    /// Source-side struct layouts (`name`, `fields[{name, offset, size}]`, `size`,
    /// `unverified_source`) checked against the binary `TypeStore`.
    #[schemars(with = "Option<Vec<SchemaObject>>")]
    pub layouts: Option<Vec<SourceStructLayout>>,
    /// Explicit `{file, line, func}` alignment requests.
    pub align: Option<Vec<SourceAlignArg>>,
    /// JNI linking inputs (`dex_methods`, `registered`).
    pub jni: Option<JniLinkInput>,
    /// Tier-B `compile_commands.json` path (requires `allow_tier_b`; denied under `--secure`).
    pub compile_commands: Option<String>,
    /// Explicit Tier-B hermetic build opt-in (denied under `--secure`).
    pub allow_tier_b: Option<bool>,
}

impl SourceTierArgs {
    /// Build a [`SourceTierRequest`] for `root` from these options and the shared audit fields.
    #[must_use]
    pub fn to_request(
        &self,
        root: &Path,
        role: SourceRole,
        func: Option<&str>,
        exclude_roles: Vec<SourceRole>,
        path_remap: Vec<(String, String)>,
    ) -> SourceTierRequest {
        let allow = self.allow_tier_b.unwrap_or(false);
        let tier_b = match (self.compile_commands.as_deref(), allow) {
            (Some(path), _) => Some(TierBRequest {
                compile_commands: PathBuf::from(path),
                allow_untrusted_build: allow,
            }),
            (None, true) => Some(TierBRequest {
                compile_commands: root.join(DEFAULT_COMPILE_COMMANDS_FILE),
                allow_untrusted_build: true,
            }),
            (None, false) => None,
        };
        SourceTierRequest {
            root: root.to_path_buf(),
            role,
            func: func.map(str::to_string),
            exclude_roles,
            path_remap,
            scope: self.scope.unwrap_or_default(),
            tier_a: self.tier_a.clone(),
            layouts: self.layouts.clone().unwrap_or_default(),
            align: self.align.clone().unwrap_or_default(),
            jni: self.jni.clone(),
            tier_b,
        }
    }
}

/// Enrichment options consumed by `source(action="overlay_enrich")` (decompile-gated).
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
#[serde(default)]
pub struct SourceEnrichArgs {
    /// Previous decompiled source used as the `v1` line-diff baseline.
    pub previous_code: Option<String>,
    /// Dynamic watch badges (`label`, `addr`, `value_hex`, `size`).
    pub watch_badges: Option<Vec<WatchBadgeArg>>,
    /// TTD register snapshots (`addr`, `regs{name: hex}`).
    pub ttd_regs: Option<Vec<TtdRegSnapshotArg>>,
}

impl SourceEnrichArgs {
    /// Convert into a typed [`OverlayEnrichRequest`].
    #[must_use]
    pub fn to_request(&self) -> OverlayEnrichRequest {
        OverlayEnrichRequest {
            previous_code: self.previous_code.clone(),
            watch_badges: self.watch_badges.clone().unwrap_or_default(),
            ttd_regs: self.ttd_regs.clone().unwrap_or_default(),
        }
    }
}
