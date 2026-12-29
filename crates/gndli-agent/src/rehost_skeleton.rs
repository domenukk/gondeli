// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic unknown-firmware bring-up skeleton generator (`cit-lua` + `.slaspec`).
//!
//! Converts MMIO registers and decode/`CALLOTHER` gaps observed during [`crate::RehostAgent`]
//! runs into a ready-to-run Lua peripheral + `gndli.on_userop` handler script and starter
//! `.slaspec` / [`gndli_core::SpecFixupRequest`] snippets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use gndli_core::{
    Address, Confidence, DEFAULT_RAM_SPACE, FixupId, SpecFixupKind, SpecFixupRequest,
};
use gndli_system::UnmappedMmioEvent;
use serde::{Deserialize, Serialize};

use crate::codec::{encode_hex, format_hex_addr};
use crate::rehost::{MmioModel, RehostRegisterModel};

const PAGE_ALIGN_MASK: u64 = !0xfff;
const DEFAULT_APERTURE_SIZE: u64 = 0x1000;

/// Coalesced MMIO aperture summarized inside [`BringupSkeletonDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkeletonMmioRegion {
    /// Deterministic peripheral label (`mmio_<hex>`).
    pub name: String,
    /// Page-aligned aperture base address (hex).
    pub base: String,
    /// Aperture size in bytes (multiple of `0x1000`).
    pub size: u64,
    /// Minimum observed access width in bytes.
    pub min_width: u64,
    /// Maximum observed access width in bytes.
    pub max_width: u64,
    /// Total observed reads across registers in this aperture.
    pub reads: u64,
    /// Total observed writes across registers in this aperture.
    pub writes: u64,
    /// Sorted register offsets (relative to `base`) inside this aperture.
    #[serde(default)]
    pub register_offsets: Vec<u64>,
}

/// Deterministic `cit-lua` and `.slaspec` bring-up skeleton emitted by [`crate::RehostAgent`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BringupSkeletonDto {
    /// Target architecture label.
    pub arch: String,
    /// Target endianness label.
    pub endian: String,
    /// Optional board preset identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board: Option<String>,
    /// Coalesced unmapped/synthesized MMIO apertures discovered during rehosting.
    #[serde(default)]
    pub mmio_regions: Vec<SkeletonMmioRegion>,
    /// Sorted distinct unmodeled `CALLOTHER` userop names observed during rehosting.
    #[serde(default)]
    pub user_ops: Vec<String>,
    /// Sorted distinct decode-gap addresses (hex) observed during rehosting.
    #[serde(default)]
    pub decode_gap_addrs: Vec<String>,
    /// Ready-to-run `cit-lua` MMIO peripheral (`periph_name`/`periph_base`/`periph_size`/
    /// `on_read`/`on_write`) and `gndli.on_userop` handler skeleton.
    pub lua_script: String,
    /// Starter `.slaspec` snippet declaring observed userops and placeholder constructors.
    pub slaspec_snippet: String,
    /// Ready-to-submit starter [`SpecFixupRequest`] entries for observed decode/userop gaps.
    #[serde(default)]
    pub spec_fixups: Vec<SpecFixupRequest>,
}

/// One decode error observed during a [`crate::RehostAgent`] run.
#[derive(Clone, Debug)]
pub(crate) struct ObservedDecodeGap {
    pub(crate) addr: u64,
    pub(crate) raw_bytes: Vec<u8>,
    pub(crate) detail: String,
}

/// Borrowed inputs for [`build_bringup_skeleton`].
pub(crate) struct BringupSkeletonInput<'a> {
    pub(crate) arch: &'a str,
    pub(crate) endian: &'a str,
    pub(crate) board: Option<&'a str>,
    pub(crate) models: &'a BTreeMap<u64, RehostRegisterModel>,
    pub(crate) remaining_unmapped: &'a [UnmappedMmioEvent],
    pub(crate) user_ops: &'a BTreeSet<String>,
    pub(crate) decode_gaps: &'a BTreeMap<u64, ObservedDecodeGap>,
}

struct RegisterEntry {
    size: u64,
    reads: u64,
    writes: u64,
    model: Option<MmioModel>,
}

struct PageBucket {
    base: u64,
    end: u64,
    min_width: u64,
    max_width: u64,
    reads: u64,
    writes: u64,
    regs: BTreeMap<u64, RegisterEntry>,
}

fn push_fmt(buf: &mut String, args: std::fmt::Arguments<'_>) {
    let _res = buf.write_fmt(args);
}

fn escape_lua_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let mut out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert_str(0, fallback);
    }
    out
}

fn insert_bucket_reg(buckets: &mut BTreeMap<u64, PageBucket>, addr: u64, entry: RegisterEntry) {
    let page_base = addr & PAGE_ALIGN_MASK;
    let reg_end = addr.saturating_add(entry.size.max(1));
    let aligned_end = reg_end
        .checked_next_multiple_of(DEFAULT_APERTURE_SIZE)
        .unwrap_or(page_base.saturating_add(DEFAULT_APERTURE_SIZE))
        .max(page_base.saturating_add(DEFAULT_APERTURE_SIZE));
    let bucket = buckets.entry(page_base).or_insert_with(|| PageBucket {
        base: page_base,
        end: aligned_end,
        min_width: entry.size.max(1),
        max_width: entry.size.max(1),
        reads: 0,
        writes: 0,
        regs: BTreeMap::new(),
    });
    bucket.end = bucket.end.max(aligned_end);
    bucket.min_width = bucket.min_width.min(entry.size.max(1));
    bucket.max_width = bucket.max_width.max(entry.size.max(1));
    bucket.reads = bucket.reads.saturating_add(entry.reads);
    bucket.writes = bucket.writes.saturating_add(entry.writes);
    let rel = addr.saturating_sub(page_base);
    let _prev = bucket.regs.insert(rel, entry);
}

fn emit_read_branch(lua: &mut String, rel: u64, reg: &RegisterEntry, first: bool) {
    let kw = if first { "if" } else { "elseif" };
    push_fmt(lua, format_args!("  {kw} off == 0x{rel:x} then\n"));
    match &reg.model {
        Some(MmioModel::Constant(v)) => {
            push_fmt(
                lua,
                format_args!(
                    "    return 0x{v:x} -- width={}B reads={} writes={}\n",
                    reg.size, reg.reads, reg.writes
                ),
            );
        }
        Some(MmioModel::StatusReady { mask, delay_reads }) => {
            push_fmt(
                lua,
                format_args!(
                    "    local n = (read_counts[off] or 0) + 1; read_counts[off] = n\n    if n > {delay_reads} then return 0x{mask:x} end\n    return 0\n"
                ),
            );
        }
        Some(MmioModel::Toggle { initial, mask }) => {
            push_fmt(
                lua,
                format_args!(
                    "    local n = read_counts[off] or 0; read_counts[off] = n + 1\n    if (n % 2) == 0 then return 0x{initial:x} end\n    return 0x{:x}\n",
                    initial ^ mask
                ),
            );
        }
        Some(MmioModel::Counter { initial, step }) => {
            push_fmt(
                lua,
                format_args!(
                    "    local v = regs[off] or 0x{initial:x}; regs[off] = v + 0x{step:x}; return v\n"
                ),
            );
        }
        Some(MmioModel::Fifo { items, .. }) => {
            let first_val = items.first().copied().unwrap_or(0);
            push_fmt(
                lua,
                format_args!(
                    "    return regs[off] or 0x{first_val:x} -- FIFO ({} item(s))\n",
                    items.len()
                ),
            );
        }
        Some(MmioModel::Zero) | Some(MmioModel::FuzzFed { .. }) | None => {
            push_fmt(
                lua,
                format_args!(
                    "    return regs[off] or 0 -- width={}B reads={} writes={}\n",
                    reg.size, reg.reads, reg.writes
                ),
            );
        }
    }
}

/// Build a deterministic [`BringupSkeletonDto`] from observed rehosting artifacts.
#[must_use]
pub(crate) fn build_bringup_skeleton(input: &BringupSkeletonInput<'_>) -> BringupSkeletonDto {
    let mut buckets: BTreeMap<u64, PageBucket> = BTreeMap::new();
    for reg in input.models.values() {
        insert_bucket_reg(
            &mut buckets,
            reg.base,
            RegisterEntry {
                size: reg.size,
                reads: reg.reads,
                writes: reg.writes,
                model: Some(reg.model.clone()),
            },
        );
    }
    for ev in input.remaining_unmapped {
        if input
            .models
            .values()
            .any(|m| ev.addr >= m.base && ev.addr < m.base.saturating_add(m.size))
        {
            continue;
        }
        insert_bucket_reg(
            &mut buckets,
            ev.addr,
            RegisterEntry {
                size: u64::from(ev.size).max(1),
                reads: u64::from(!ev.is_write),
                writes: u64::from(ev.is_write),
                model: None,
            },
        );
    }

    let mut mmio_regions = Vec::with_capacity(buckets.len());
    for bucket in buckets.values() {
        let size = bucket
            .end
            .saturating_sub(bucket.base)
            .max(DEFAULT_APERTURE_SIZE);
        mmio_regions.push(SkeletonMmioRegion {
            name: format!("mmio_{:x}", bucket.base),
            base: format_hex_addr(bucket.base),
            size,
            min_width: bucket.min_width,
            max_width: bucket.max_width,
            reads: bucket.reads,
            writes: bucket.writes,
            register_offsets: bucket.regs.keys().copied().collect(),
        });
    }

    let board_label = input.board.unwrap_or("custom");
    let mut lua = String::new();
    push_fmt(
        &mut lua,
        format_args!(
            "-- Auto-generated Gondeli bring-up skeleton (deterministic)\n-- Board: {} | Arch: {} ({})\n\n",
            escape_lua_str(board_label),
            escape_lua_str(input.arch),
            escape_lua_str(input.endian),
        ),
    );

    if let Some(primary) = buckets.values().next() {
        let primary_size = primary
            .end
            .saturating_sub(primary.base)
            .max(DEFAULT_APERTURE_SIZE);
        push_fmt(
            &mut lua,
            format_args!(
                "periph_name = \"mmio_{:x}\"\nperiph_base = 0x{:x}\nperiph_size = 0x{:x}\n\nlocal regs = {{}}\nlocal read_counts = {{}}\n\nfunction on_read(off, sz)\n",
                primary.base, primary.base, primary_size
            ),
        );
        for (idx, (&rel, reg)) in primary.regs.iter().enumerate() {
            emit_read_branch(&mut lua, rel, reg, idx == 0);
        }
        if !primary.regs.is_empty() {
            lua.push_str("  end\n");
        }
        lua.push_str("  return regs[off] or 0\nend\n\n");
        lua.push_str("function on_write(off, sz, val)\n  regs[off] = val\nend\n");
        for extra in buckets.values().skip(1) {
            let esz = extra
                .end
                .saturating_sub(extra.base)
                .max(DEFAULT_APERTURE_SIZE);
            push_fmt(
                &mut lua,
                format_args!(
                    "\n-- Additional MMIO aperture: mmio_{:x} base=0x{:x} size=0x{:x} (offsets: {})\n",
                    extra.base,
                    extra.base,
                    esz,
                    extra
                        .regs
                        .keys()
                        .map(|o| format!("0x{o:x}"))
                        .collect::<Vec<String>>()
                        .join(", ")
                ),
            );
        }
    } else {
        lua.push_str("-- No unmapped MMIO regions were observed.\n");
    }

    if !input.user_ops.is_empty() {
        lua.push('\n');
        for op in input.user_ops {
            let escaped = escape_lua_str(op);
            push_fmt(
                &mut lua,
                format_args!(
                    "gndli.on_userop(\"{escaped}\", function(emu)\n  -- TODO: implement `{escaped}` userop semantics\n  return 0\nend)\n"
                ),
            );
        }
    }

    let lang_id = format!(
        "{}:{}:default",
        input.arch.to_ascii_uppercase(),
        if input.endian.eq_ignore_ascii_case("big") {
            "BE"
        } else {
            "LE"
        }
    );
    let mut slaspec = String::new();
    push_fmt(
        &mut slaspec,
        format_args!(
            "# Starter SLEIGH overlay skeleton for {} ({})\n",
            input.arch, input.endian
        ),
    );
    let mut spec_fixups = Vec::new();
    for op in input.user_ops {
        let ident = sanitize_ident(op, "op_");
        let decl = format!("define pcodeop {ident};\n");
        slaspec.push_str(&decl);
        spec_fixups.push(SpecFixupRequest {
            id: FixupId(0),
            target_id: None,
            language_id: Some(lang_id.clone()),
            kind: SpecFixupKind::PatchSleighOverlay {
                language_id: lang_id.clone(),
                slaspec_snippet: decl,
            },
            reason: format!("declare observed unmodeled userop `{op}`"),
            sample_addr: None,
            sample_bytes: Vec::new(),
            requested_by: "rehost_agent".to_string(),
            confidence: Confidence::new_clamped(5_000),
        });
    }

    let mut decode_gap_addrs = Vec::with_capacity(input.decode_gaps.len());
    for gap in input.decode_gaps.values() {
        decode_gap_addrs.push(format_hex_addr(gap.addr));
        let hex = encode_hex(&gap.raw_bytes);
        let safe_detail = gap.detail.replace(['\n', '\r'], " ");
        push_fmt(
            &mut slaspec,
            format_args!(
                "# Decode gap at 0x{:x}: bytes={} ({safe_detail})\n",
                gap.addr, hex
            ),
        );
        if let Some(&first_byte) = gap.raw_bytes.first() {
            let mnem = format!("unknown_{:x}", gap.addr);
            push_fmt(
                &mut slaspec,
                format_args!(":{mnem} is op=0x{first_byte:02x} {{ }}\n"),
            );
            spec_fixups.push(SpecFixupRequest {
                id: FixupId(0),
                target_id: None,
                language_id: Some(lang_id.clone()),
                kind: SpecFixupKind::AddInstruction {
                    mnemonic: mnem,
                    encoding_hex: hex,
                    semantics: String::new(),
                },
                reason: format!("decode gap at 0x{:x}: {safe_detail}", gap.addr),
                sample_addr: Some(Address::new(DEFAULT_RAM_SPACE, gap.addr)),
                sample_bytes: gap.raw_bytes.clone(),
                requested_by: "rehost_agent".to_string(),
                confidence: Confidence::new_clamped(4_000),
            });
        }
    }

    BringupSkeletonDto {
        arch: input.arch.to_string(),
        endian: input.endian.to_string(),
        board: input.board.map(str::to_owned),
        mmio_regions,
        user_ops: input.user_ops.iter().cloned().collect(),
        decode_gap_addrs,
        lua_script: lua,
        slaspec_snippet: slaspec,
        spec_fixups,
    }
}
