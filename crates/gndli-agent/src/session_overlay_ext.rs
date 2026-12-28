// SPDX-License-Identifier: MIT OR Apache-2.0
//! Decompile-gated [`SourceOverlay`] enrichment (`A4.5`): `v1 -> v2` line diff markers
//! ([`SourceOverlay::apply_line_diff`]), dynamic watch badges
//! ([`SourceOverlay::attach_watch_badges`]), and TTD register snapshots
//! ([`SourceOverlay::attach_ttd_reg_snapshots`]).
//!
//! Every entry point fails closed unless the active policy is `DecompilePolicy::Allowed`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, DEFAULT_RAM_SPACE, FuncId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::codec::{format_hex_addr, parse_qualified_address};
use crate::error::AgentError;
use crate::overlay::{DiffMarker, OverlayLine, SourceOverlay, WatchBadge};
use crate::session::ProjectSession;

/// Maximum bytes accepted for the `previous_code` diff baseline (`4 MiB`).
pub const MAX_OVERLAY_BASELINE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum watch badges attached per enrichment request.
pub const MAX_OVERLAY_WATCH_BADGES: usize = 4_096;

/// Maximum TTD register snapshot addresses attached per enrichment request.
pub const MAX_OVERLAY_TTD_SNAPSHOTS: usize = 4_096;

/// Maximum registers recorded per TTD snapshot.
pub const MAX_OVERLAY_TTD_REGS_PER_SNAPSHOT: usize = 512;

/// Maximum byte width of a single watch badge value.
const MAX_WATCH_BADGE_SIZE: u8 = 64;

/// Policy label reported when enrichment is denied under `--no-decompile`.
const OVERLAY_ENRICH_POLICY_LABEL: &str = "source.overlay_enrich";

/// Supplied dynamic watch badge (hex `addr`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WatchBadgeArg {
    /// Watch expression or variable label.
    pub label: String,
    /// Hex (or space-qualified) guest address.
    pub addr: String,
    /// Formatted hexadecimal observed value.
    pub value_hex: String,
    /// Observed width in bytes.
    pub size: u8,
}

/// Supplied TTD register snapshot at one guest address (`reg -> hex value`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TtdRegSnapshotArg {
    /// Hex (or space-qualified) guest address.
    pub addr: String,
    /// Register name to hexadecimal (or decimal) value map.
    pub regs: BTreeMap<String, String>,
}

/// Typed enrichment request for [`ProjectSession::source_overlay_enriched`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverlayEnrichRequest {
    /// Optional previous decompiled source used as the `v1` diff baseline.
    pub previous_code: Option<String>,
    /// Dynamic watch badges.
    pub watch_badges: Vec<WatchBadgeArg>,
    /// TTD register snapshots.
    pub ttd_regs: Vec<TtdRegSnapshotArg>,
}

/// Enriched overlay line with hex addresses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnrichedOverlayLineDto {
    /// 1-based source line number.
    pub line: u32,
    /// Emitted source text.
    pub text: String,
    /// Hex guest addresses mapped to this line.
    pub addrs: Vec<String>,
    /// Summed TTD hit count.
    pub ttd_hits: u64,
    /// Line-level `v1 -> v2` diff marker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_marker: Option<DiffMarker>,
    /// Attached watch badges (hex `addr`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub watch_badges: Vec<WatchBadgeArg>,
    /// Attached TTD register snapshot values.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ttd_regs: BTreeMap<String, String>,
}

/// Typed response for `source(action="overlay_enrich")`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayEnrichDto {
    /// Function name.
    pub func: String,
    /// Hex function entry address.
    pub entry: String,
    /// Number of overlay lines.
    pub line_count: usize,
    /// `true` when a diff baseline was applied.
    pub diffed: bool,
    /// Lines carrying at least one watch badge.
    pub badged_lines: usize,
    /// Lines carrying at least one TTD register value.
    pub ttd_reg_lines: usize,
    /// Enriched lines.
    pub lines: Vec<EnrichedOverlayLineDto>,
}

fn parse_reg_value(raw: &str) -> Result<u128, AgentError> {
    let t = raw.trim();
    let parsed = match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(hex) => u128::from_str_radix(hex, 16),
        None => t.parse::<u128>(),
    };
    parsed.map_err(|err| {
        AgentError::InvalidArgument(format!("invalid register value `{raw}`: {err}"))
    })
}

fn validate_request(req: &OverlayEnrichRequest) -> Result<(), AgentError> {
    if req
        .previous_code
        .as_ref()
        .is_some_and(|c| c.len() > MAX_OVERLAY_BASELINE_BYTES)
    {
        return Err(AgentError::InvalidArgument(format!(
            "`previous_code` exceeds maximum of {MAX_OVERLAY_BASELINE_BYTES} bytes"
        )));
    }
    if req.watch_badges.len() > MAX_OVERLAY_WATCH_BADGES {
        return Err(AgentError::InvalidArgument(format!(
            "`watch_badges` exceeds maximum of {MAX_OVERLAY_WATCH_BADGES} entries"
        )));
    }
    if req.ttd_regs.len() > MAX_OVERLAY_TTD_SNAPSHOTS {
        return Err(AgentError::InvalidArgument(format!(
            "`ttd_regs` exceeds maximum of {MAX_OVERLAY_TTD_SNAPSHOTS} snapshots"
        )));
    }
    for snap in &req.ttd_regs {
        if snap.regs.len() > MAX_OVERLAY_TTD_REGS_PER_SNAPSHOT {
            return Err(AgentError::InvalidArgument(format!(
                "TTD snapshot at `{}` exceeds maximum of {MAX_OVERLAY_TTD_REGS_PER_SNAPSHOT} registers",
                snap.addr
            )));
        }
    }
    for badge in &req.watch_badges {
        if badge.size == 0 || badge.size > MAX_WATCH_BADGE_SIZE {
            return Err(AgentError::InvalidArgument(format!(
                "watch badge `{}` size must be in 1..={MAX_WATCH_BADGE_SIZE}",
                badge.label
            )));
        }
    }
    Ok(())
}

fn convert_badges(
    args: &[WatchBadgeArg],
    space: AddressSpaceId,
) -> Result<Vec<WatchBadge>, AgentError> {
    args.iter()
        .map(|b| {
            Ok(WatchBadge {
                label: b.label.clone(),
                addr: parse_qualified_address(&b.addr, space)?,
                value_hex: b.value_hex.clone(),
                size: b.size,
            })
        })
        .collect()
}

fn convert_snapshots(
    args: &[TtdRegSnapshotArg],
    space: AddressSpaceId,
) -> Result<BTreeMap<Address, BTreeMap<String, u128>>, AgentError> {
    let mut out: BTreeMap<Address, BTreeMap<String, u128>> = BTreeMap::new();
    for snap in args {
        let addr = parse_qualified_address(&snap.addr, space)?;
        let regs = out.entry(addr).or_default();
        for (name, raw) in &snap.regs {
            let _prev = regs.insert(name.clone(), parse_reg_value(raw)?);
        }
    }
    Ok(out)
}

fn line_to_dto(line: &OverlayLine) -> EnrichedOverlayLineDto {
    EnrichedOverlayLineDto {
        line: line.line,
        text: line.text.clone(),
        addrs: line
            .addrs
            .iter()
            .map(|a| format_hex_addr(a.offset))
            .collect(),
        ttd_hits: line.ttd_hits,
        diff_marker: line.diff_marker,
        watch_badges: line
            .watch_badges
            .iter()
            .map(|b| WatchBadgeArg {
                label: b.label.clone(),
                addr: format_hex_addr(b.addr.offset),
                value_hex: b.value_hex.clone(),
                size: b.size,
            })
            .collect(),
        ttd_regs: line.ttd_regs.clone(),
    }
}

impl ProjectSession {
    /// Build the [`SourceOverlay`] for `func_id` and apply `req` enrichments (line diff, watch
    /// badges, TTD register snapshots). Fails closed under `DecompilePolicy::Forbidden`.
    pub fn source_overlay_enriched(
        &self,
        func_id: FuncId,
        req: &OverlayEnrichRequest,
    ) -> Result<SourceOverlay, AgentError> {
        self.analysis_policy()?
            .check_decompile(OVERLAY_ENRICH_POLICY_LABEL)?;
        validate_request(req)?;
        let space = self
            .view()?
            .default_space()
            .map_or(DEFAULT_RAM_SPACE, |s| s.id);
        let badges = convert_badges(&req.watch_badges, space)?;
        let snapshots = convert_snapshots(&req.ttd_regs, space)?;
        let mut overlay = self.source_overlay(func_id)?;
        if let Some(ref prev) = req.previous_code {
            overlay.apply_line_diff(prev);
        }
        overlay.attach_watch_badges(&badges);
        overlay.attach_ttd_reg_snapshots(&snapshots);
        Ok(overlay)
    }

    /// Resolve `func_selector` and return the typed [`OverlayEnrichDto`] for
    /// `source(action="overlay_enrich")`. Fails closed under `DecompilePolicy::Forbidden`.
    pub fn source_overlay_enriched_dto(
        &self,
        func_selector: &str,
        req: &OverlayEnrichRequest,
    ) -> Result<OverlayEnrichDto, AgentError> {
        self.analysis_policy()?
            .check_decompile(OVERLAY_ENRICH_POLICY_LABEL)?;
        let func = self.resolve_function(func_selector)?;
        let overlay = self.source_overlay_enriched(func.id, req)?;
        let lines: Vec<EnrichedOverlayLineDto> = overlay.lines.iter().map(line_to_dto).collect();
        Ok(OverlayEnrichDto {
            func: overlay.func_name,
            entry: format_hex_addr(overlay.func_entry.offset),
            line_count: lines.len(),
            diffed: req.previous_code.is_some(),
            badged_lines: lines.iter().filter(|l| !l.watch_badges.is_empty()).count(),
            ttd_reg_lines: lines.iter().filter(|l| !l.ttd_regs.is_empty()).count(),
            lines,
        })
    }
}
