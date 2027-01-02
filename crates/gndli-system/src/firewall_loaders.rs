// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room, fail-closed binary firewall policy-table loaders (`W-FW5b`).
//!
//! Parses Flattened Device Tree (FDT v17) firewall/carveout registries and 64-bit little-endian
//! ELF access-control (`ac_config`) tables into deterministic [`FirewallRule`] entries and loads
//! them into [`SharedFabricFirewall`]. Strictly `#![forbid(unsafe_code)]` and `wasm32`-clean.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::boot_fdt::FDT_MAGIC;
use crate::trust::{
    AccessPerms, FirewallAction, FirewallRule, SecurityState, SharedFabricFirewall,
};

/// Maximum number of rules emitted by a single binary policy container.
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub const MAX_POLICY_LOADER_RULES: usize = 512;
/// Maximum accepted FDT blob byte length (`8 MiB`).
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub const MAX_POLICY_FDT_BYTES: usize = 8 * 1024 * 1024;
/// Maximum accepted ELF64 `ac_config` blob byte length (`16 MiB`).
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub const MAX_POLICY_ELF_BYTES: usize = 16 * 1024 * 1024;
/// Maximum FDT node nesting depth accepted while walking a policy blob.
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub const MAX_POLICY_FDT_DEPTH: usize = 32;
/// Maximum FDT tokens scanned per blob.
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub const MAX_POLICY_FDT_TOKENS: usize = 65_536;

const FDT_HEADER_BYTES: usize = 40;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;
const FDT_MIN_COMPAT_VERSION: u32 = 16;
const MAX_MEM_CO_HI_WORD: u32 = 0xffff;

const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
const ELF_HEADER_BYTES: usize = 64;
const ELF_CLASS_64: u8 = 2;
const ELF_DATA_LE: u8 = 1;
const ELF_PHDR_BYTES: u16 = 56;
const ELF_PT_LOAD: u32 = 1;

const AC_TABLE_HEADER_BYTES: usize = 24;
const AC_TABLE_ENTRY_BYTES: usize = 24;
const AC_TABLE_TAG_V1: u32 = 1;
const AC_TABLE_VERSION_1: u32 = 1;
const AC_FLAG_READ: u32 = 1 << 0;
const AC_FLAG_WRITE: u32 = 1 << 1;
const AC_FLAG_EXEC: u32 = 1 << 2;
const AC_FLAG_ALLOW_NS_EL1: u32 = 1 << 3;
const AC_FLAG_ALLOW_EL2: u32 = 1 << 4;
const AC_FLAG_LOCKED: u32 = 1 << 7;

/// Errors returned while parsing or installing binary firewall policy tables.
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FirewallLoaderError {
    /// Input container failed header, bounds, depth, or encoding validation.
    #[error("malformed firewall policy container: {0}")]
    MalformedContainer(String),
    /// Container declares more rules than [`MAX_POLICY_LOADER_RULES`].
    #[error("firewall policy rule capacity ({max}) exceeded")]
    RuleCapacityExceeded {
        /// Configured hard rule cap.
        max: usize,
    },
    /// Decoded physical range is empty, inverted, or overflows `u64`.
    #[error("invalid firewall region [{start:#x}, {end:#x}) in rule `{label}`")]
    InvalidRegionBounds {
        /// Rule label.
        label: String,
        /// Inclusive start address.
        start: u64,
        /// Exclusive end address (or computed bound).
        end: u64,
    },
    /// Applying a parsed rule to [`SharedFabricFirewall`] failed (e.g. sticky-locked target).
    #[error("failed to apply firewall rule: {0}")]
    ApplyFailed(String),
}

struct FdtNodeBuilder {
    name: String,
    path: String,
    is_policy_node: bool,
    allow_ns_el1: bool,
    allow_el2: bool,
    locked: bool,
    perms: AccessPerms,
    streams: BTreeSet<u32>,
    spans: Vec<PhysSpan>,
}

struct PhysSpan {
    start: u64,
    size: u64,
}

struct ElfLoadSegment {
    offset: usize,
    vaddr: u64,
    filesz: usize,
}

struct CstrSlice {
    text: String,
    next: usize,
}

struct RegionRuleSpec<'a> {
    label: &'a str,
    start: u64,
    size: u64,
    allow_ns_el1: bool,
    allow_el2: bool,
    locked: bool,
    perms: AccessPerms,
    streams: &'a BTreeSet<u32>,
}

#[derive(Clone, Copy)]
struct ExistingRuleMeta {
    rule_id: u32,
    locked: bool,
}

impl FdtNodeBuilder {
    fn new(name: String, path: String, in_reserved_memory: bool) -> Self {
        let lower = name.to_ascii_lowercase();
        let is_policy_node = in_reserved_memory
            || is_policy_keyword(&lower)
            || lower.contains("carveout")
            || lower.contains("mem_co");
        Self {
            name,
            path,
            is_policy_node,
            allow_ns_el1: false,
            allow_el2: false,
            locked: false,
            perms: AccessPerms::RW,
            streams: BTreeSet::new(),
            spans: Vec::new(),
        }
    }

    fn record_prop(&mut self, prop_name: &str, val: &[u8]) {
        match prop_name {
            "compatible" => {
                for token in val.split(|&b| b == 0) {
                    if let Ok(text) = core::str::from_utf8(token)
                        && is_policy_keyword(&text.to_ascii_lowercase())
                    {
                        self.is_policy_node = true;
                    }
                }
            }
            "no-map" | "reusable" => {
                if prop_name == "no-map" {
                    self.is_policy_node = true;
                }
            }
            "allow-ns-el1" => self.allow_ns_el1 = true,
            "no-ns-el1" => self.allow_ns_el1 = false,
            "allow-el2" => self.allow_el2 = true,
            "locked" | "lock" => self.locked = true,
            "perms" | "access-perms" if val.len() >= 4 => {
                self.perms = decode_perms_bits(read_be_u32(val, 0));
            }
            "stream-ids" | "allowed-streams" => {
                let mut off = 0usize;
                while off + 4 <= val.len() {
                    self.streams.insert(read_be_u32(val, off));
                    off += 4;
                }
            }
            "reg" => decode_reg_spans(val, &mut self.spans),
            prop if prop == "mem-co" || prop.contains("mem_co") => {
                self.is_policy_node = true;
                decode_mem_co_spans(val, &mut self.spans);
            }
            _ => {}
        }
    }

    fn flush_into(
        self,
        source_label: &str,
        seen_labels: &mut BTreeSet<String>,
        next_rule_id: &mut u32,
        out: &mut Vec<FirewallRule>,
    ) -> Result<(), FirewallLoaderError> {
        if !self.is_policy_node || self.spans.is_empty() {
            return Ok(());
        }
        for (idx, span) in self.spans.into_iter().enumerate() {
            let base_label = if idx == 0 {
                format!("{source_label}:{}", self.path)
            } else {
                format!("{source_label}:{}#{idx}", self.path)
            };
            let label = alloc_unique_label(seen_labels, base_label);
            emit_region_rules(
                &RegionRuleSpec {
                    label: &label,
                    start: span.start,
                    size: span.size,
                    allow_ns_el1: self.allow_ns_el1,
                    allow_el2: self.allow_el2,
                    locked: self.locked,
                    perms: self.perms,
                    streams: &self.streams,
                },
                next_rule_id,
                out,
            )?;
        }
        Ok(())
    }
}

/// Parse a Flattened Device Tree (FDT v17) firewall/carveout blob into fail-closed
/// [`FirewallRule`] entries.
///
/// Unknown or unannotated policy/carveout nodes default to `Root | Secure` only (denying
/// `NonSecure` unless `allow-ns-el1` or `allow-el2` is explicitly present).
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub fn parse_fdt_firewall_rules(
    dtb: &[u8],
    source_label: &str,
) -> Result<Vec<FirewallRule>, FirewallLoaderError> {
    if dtb.len() < FDT_HEADER_BYTES || dtb.len() > MAX_POLICY_FDT_BYTES {
        return Err(FirewallLoaderError::MalformedContainer(format!(
            "FDT length {} outside [40, {MAX_POLICY_FDT_BYTES}]",
            dtb.len()
        )));
    }
    if read_be_u32(dtb, 0) != FDT_MAGIC {
        return Err(FirewallLoaderError::MalformedContainer(
            "invalid FDT magic".to_string(),
        ));
    }
    let totalsize = read_be_u32(dtb, 4) as usize;
    let off_struct = read_be_u32(dtb, 8) as usize;
    let off_strings = read_be_u32(dtb, 12) as usize;
    let last_comp = read_be_u32(dtb, 24);
    let size_strings = read_be_u32(dtb, 32) as usize;
    let size_struct = read_be_u32(dtb, 36) as usize;
    if totalsize > dtb.len() || totalsize < FDT_HEADER_BYTES || last_comp < FDT_MIN_COMPAT_VERSION {
        return Err(FirewallLoaderError::MalformedContainer(
            "invalid FDT header size or version".to_string(),
        ));
    }
    let struct_end = off_struct
        .checked_add(size_struct)
        .filter(|&e| e <= totalsize)
        .ok_or_else(|| FirewallLoaderError::MalformedContainer("FDT struct slice OOB".into()))?;
    let strings_end = off_strings
        .checked_add(size_strings)
        .filter(|&e| e <= totalsize)
        .ok_or_else(|| FirewallLoaderError::MalformedContainer("FDT strings slice OOB".into()))?;
    let structs = &dtb[off_struct..struct_end];
    let strings = &dtb[off_strings..strings_end];
    walk_fdt_struct(structs, strings, source_label)
}

fn walk_fdt_struct(
    structs: &[u8],
    strings: &[u8],
    source_label: &str,
) -> Result<Vec<FirewallRule>, FirewallLoaderError> {
    let mut cursor = 0usize;
    let mut tokens = 0usize;
    let mut stack: Vec<FdtNodeBuilder> = Vec::new();
    let mut seen_paths: BTreeSet<String> = BTreeSet::new();
    let mut seen_labels: BTreeSet<String> = BTreeSet::new();
    let mut rules = Vec::new();
    let mut next_rule_id = 1u32;
    let mut saw_end = false;
    while cursor + 4 <= structs.len() {
        tokens += 1;
        if tokens > MAX_POLICY_FDT_TOKENS {
            return Err(FirewallLoaderError::MalformedContainer(
                "FDT token limit exceeded".into(),
            ));
        }
        let tok = read_be_u32(structs, cursor);
        cursor += 4;
        match tok {
            FDT_BEGIN_NODE => {
                if stack.len() >= MAX_POLICY_FDT_DEPTH {
                    return Err(FirewallLoaderError::MalformedContainer(
                        "FDT nesting depth exceeded".into(),
                    ));
                }
                let parsed = read_cstr_aligned4(structs, cursor)?;
                cursor = parsed.next;
                let in_resv = stack.last().is_some_and(|p| p.name == "reserved-memory");
                let raw_path = match stack.last() {
                    None => "/".to_owned(),
                    Some(parent) if parent.path == "/" => format!("/{}", parsed.text),
                    Some(parent) => format!("{}/{}", parent.path, parsed.text),
                };
                let unique_path = alloc_unique_label(&mut seen_paths, raw_path);
                stack.push(FdtNodeBuilder::new(parsed.text, unique_path, in_resv));
            }
            FDT_END_NODE => {
                let node = stack.pop().ok_or_else(|| {
                    FirewallLoaderError::MalformedContainer("unmatched FDT_END_NODE".into())
                })?;
                node.flush_into(
                    source_label,
                    &mut seen_labels,
                    &mut next_rule_id,
                    &mut rules,
                )?;
            }
            FDT_PROP => {
                if cursor + 8 > structs.len() {
                    return Err(FirewallLoaderError::MalformedContainer(
                        "truncated FDT_PROP header".into(),
                    ));
                }
                let len = read_be_u32(structs, cursor) as usize;
                let name_off = read_be_u32(structs, cursor + 4) as usize;
                cursor += 8;
                let val_end = cursor
                    .checked_add(len)
                    .filter(|&e| e <= structs.len())
                    .ok_or_else(|| {
                        FirewallLoaderError::MalformedContainer("truncated FDT_PROP value".into())
                    })?;
                let prop_name = read_cstr_at(strings, name_off)?;
                if let Some(cur) = stack.last_mut() {
                    cur.record_prop(prop_name, &structs[cursor..val_end]);
                }
                cursor = align_up4(val_end)?;
            }
            FDT_NOP => {}
            FDT_END => {
                saw_end = true;
                break;
            }
            other => {
                return Err(FirewallLoaderError::MalformedContainer(format!(
                    "unknown FDT token {other:#x}"
                )));
            }
        }
    }
    if !saw_end || !stack.is_empty() {
        return Err(FirewallLoaderError::MalformedContainer(
            "FDT missing FDT_END or unclosed node".into(),
        ));
    }
    Ok(rules)
}

/// Parse a 64-bit little-endian ELF access-control (`ac_config`) container holding one or more
/// version-1 24-byte-header / 24-byte-entry tables inside `PT_LOAD` segments.
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub fn parse_elf64_ac_config_rules(
    elf: &[u8],
    source_label: &str,
) -> Result<Vec<FirewallRule>, FirewallLoaderError> {
    if elf.len() < ELF_HEADER_BYTES || elf.len() > MAX_POLICY_ELF_BYTES {
        return Err(FirewallLoaderError::MalformedContainer(format!(
            "ELF length {} outside [64, {MAX_POLICY_ELF_BYTES}]",
            elf.len()
        )));
    }
    if elf[0..4] != ELF_MAGIC || elf[4] != ELF_CLASS_64 || elf[5] != ELF_DATA_LE {
        return Err(FirewallLoaderError::MalformedContainer(
            "expected ELF64 little-endian container".into(),
        ));
    }
    let segments = parse_elf64_load_segments(elf)?;
    let mut rules = Vec::new();
    let mut next_rule_id = 1u32;
    let mut seen_tables = BTreeSet::new();
    for seg in &segments {
        let mut rel = 0usize;
        while rel + AC_TABLE_HEADER_BYTES <= seg.filesz {
            let hdr_off = seg.offset + rel;
            let tag = read_le_u32(elf, hdr_off);
            let version = read_le_u32(elf, hdr_off + 4);
            let num_entries = read_le_u32(elf, hdr_off + 8) as usize;
            let pad = read_le_u32(elf, hdr_off + 12);
            let entries_va = read_le_u64(elf, hdr_off + 16);
            if tag == AC_TABLE_TAG_V1
                && version == AC_TABLE_VERSION_1
                && pad == 0
                && num_entries > 0
            {
                if num_entries > MAX_POLICY_LOADER_RULES {
                    return Err(FirewallLoaderError::RuleCapacityExceeded {
                        max: MAX_POLICY_LOADER_RULES,
                    });
                }
                let table_bytes =
                    num_entries
                        .checked_mul(AC_TABLE_ENTRY_BYTES)
                        .ok_or_else(|| {
                            FirewallLoaderError::MalformedContainer("AC table size overflow".into())
                        })?;
                if let Some(entries_off) = resolve_va_range(&segments, entries_va, table_bytes)
                    && seen_tables.insert(entries_off)
                {
                    let table_idx = seen_tables.len() - 1;
                    decode_ac_table_entries(
                        &elf[entries_off..entries_off + table_bytes],
                        source_label,
                        table_idx,
                        &mut next_rule_id,
                        &mut rules,
                    )?;
                }
            }
            rel += 4;
        }
    }
    Ok(rules)
}

fn parse_elf64_load_segments(elf: &[u8]) -> Result<Vec<ElfLoadSegment>, FirewallLoaderError> {
    let e_phoff = usize::try_from(read_le_u64(elf, 32))
        .map_err(|_| FirewallLoaderError::MalformedContainer("e_phoff overflow".into()))?;
    let e_phentsize = read_le_u16(elf, 54);
    let e_phnum = usize::from(read_le_u16(elf, 56));
    if e_phentsize != ELF_PHDR_BYTES || e_phnum == 0 {
        return Err(FirewallLoaderError::MalformedContainer(
            "invalid ELF64 program header table".into(),
        ));
    }
    let table_end = e_phoff
        .checked_add(e_phnum.saturating_mul(usize::from(ELF_PHDR_BYTES)))
        .filter(|&e| e <= elf.len())
        .ok_or_else(|| FirewallLoaderError::MalformedContainer("ELF64 phdr table OOB".into()))?;
    let mut segments = Vec::new();
    let mut off = e_phoff;
    while off < table_end {
        if read_le_u32(elf, off) == ELF_PT_LOAD {
            let p_offset = usize::try_from(read_le_u64(elf, off + 8))
                .map_err(|_| FirewallLoaderError::MalformedContainer("p_offset overflow".into()))?;
            let p_vaddr = read_le_u64(elf, off + 16);
            let p_filesz = usize::try_from(read_le_u64(elf, off + 32))
                .map_err(|_| FirewallLoaderError::MalformedContainer("p_filesz overflow".into()))?;
            let p_end = p_offset.checked_add(p_filesz).ok_or_else(|| {
                FirewallLoaderError::MalformedContainer("PT_LOAD offset overflow".into())
            })?;
            if p_end > elf.len() {
                return Err(FirewallLoaderError::MalformedContainer(
                    "PT_LOAD exceeds ELF file bounds".into(),
                ));
            }
            segments.push(ElfLoadSegment {
                offset: p_offset,
                vaddr: p_vaddr,
                filesz: p_filesz,
            });
        }
        off += usize::from(ELF_PHDR_BYTES);
    }
    Ok(segments)
}

fn resolve_va_range(segments: &[ElfLoadSegment], va: u64, len: usize) -> Option<usize> {
    let Ok(len_u64) = u64::try_from(len) else {
        return None;
    };
    let va_end = va.checked_add(len_u64)?;
    for seg in segments {
        let seg_end = seg.vaddr.checked_add(seg.filesz as u64)?;
        if va >= seg.vaddr && va_end <= seg_end {
            let Ok(delta) = usize::try_from(va - seg.vaddr) else {
                return None;
            };
            return seg.offset.checked_add(delta);
        }
    }
    None
}

fn decode_ac_table_entries(
    bytes: &[u8],
    source_label: &str,
    table_idx: usize,
    next_rule_id: &mut u32,
    out: &mut Vec<FirewallRule>,
) -> Result<(), FirewallLoaderError> {
    let mut off = 0usize;
    let mut idx = 0usize;
    while off + AC_TABLE_ENTRY_BYTES <= bytes.len() {
        let start = read_le_u64(bytes, off);
        let end = read_le_u64(bytes, off + 8);
        let flags = read_le_u32(bytes, off + 16);
        let stream_id = read_le_u32(bytes, off + 20);
        let label = format!("{source_label}:t{table_idx}:ac#{idx}");
        if end <= start {
            return Err(FirewallLoaderError::InvalidRegionBounds { label, start, end });
        }
        let allow_ns_el1 = (flags & AC_FLAG_ALLOW_NS_EL1) != 0;
        let allow_el2 = (flags & AC_FLAG_ALLOW_EL2) != 0;
        let mut streams = BTreeSet::new();
        streams.insert(stream_id);
        emit_region_rules(
            &RegionRuleSpec {
                label: &label,
                start,
                size: end - start,
                allow_ns_el1,
                allow_el2,
                locked: (flags & AC_FLAG_LOCKED) != 0,
                perms: decode_perms_bits(flags),
                streams: &streams,
            },
            next_rule_id,
            out,
        )?;
        off += AC_TABLE_ENTRY_BYTES;
        idx += 1;
    }
    Ok(())
}

/// Atomically install parsed [`FirewallRule`] entries into `firewall`.
///
/// Rules are matched against existing firewall entries by `name` so multiple policy tables
/// (e.g. `xbl`/`hyp`/`tz` `ac_config` or FDT + ELF blobs) can coexist without colliding on
/// parser-local `rule_id`s:
/// - Existing unlocked rules with the same `name` are updated in place using their assigned ID.
/// - Existing locked rules with the same `name` reject the entire batch before any mutation.
/// - Brand-new rule names whose `rule_id` is `0` or already in use receive fresh unique IDs.
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub fn load_rules_into_firewall(
    firewall: &SharedFabricFirewall,
    rules: Vec<FirewallRule>,
) -> Result<usize, FirewallLoaderError> {
    firewall.with_mut(|fw| {
        let mut used_ids = BTreeSet::new();
        let mut max_id = 0u32;
        let mut existing_by_name: BTreeMap<String, ExistingRuleMeta> = BTreeMap::new();
        for existing in fw.rules() {
            if existing.rule_id != 0 {
                used_ids.insert(existing.rule_id);
                max_id = max_id.max(existing.rule_id);
            }
            existing_by_name.insert(
                existing.name.clone(),
                ExistingRuleMeta {
                    rule_id: existing.rule_id,
                    locked: existing.locked,
                },
            );
        }

        let mut resolved = Vec::with_capacity(rules.len());
        for mut rule in rules {
            if let Some(&meta) = existing_by_name.get(&rule.name) {
                if meta.locked {
                    return Err(FirewallLoaderError::ApplyFailed(format!(
                        "firewall rule `{}` (id={:#x}) is locked",
                        rule.name, meta.rule_id
                    )));
                }
                rule.rule_id = meta.rule_id;
            } else {
                if rule.rule_id == 0 || used_ids.contains(&rule.rule_id) {
                    rule.rule_id = allocate_fresh_rule_id(&used_ids, &mut max_id)?;
                } else {
                    max_id = max_id.max(rule.rule_id);
                }
                used_ids.insert(rule.rule_id);
            }
            existing_by_name.insert(
                rule.name.clone(),
                ExistingRuleMeta {
                    rule_id: rule.rule_id,
                    locked: rule.locked,
                },
            );
            resolved.push(rule);
        }

        let loaded = resolved.len();
        for rule in resolved {
            fw.upsert_rule(rule)
                .map_err(FirewallLoaderError::ApplyFailed)?;
        }
        Ok(loaded)
    })
}

fn allocate_fresh_rule_id(
    used_ids: &BTreeSet<u32>,
    max_id: &mut u32,
) -> Result<u32, FirewallLoaderError> {
    let start = *max_id;
    let mut cand = start;
    loop {
        cand = cand.wrapping_add(1);
        if cand != 0 && !used_ids.contains(&cand) {
            *max_id = cand;
            return Ok(cand);
        }
        if cand == start {
            return Err(FirewallLoaderError::ApplyFailed(
                "exhausted unique 32-bit firewall rule IDs".into(),
            ));
        }
    }
}

fn emit_region_rules(
    spec: &RegionRuleSpec<'_>,
    next_rule_id: &mut u32,
    out: &mut Vec<FirewallRule>,
) -> Result<(), FirewallLoaderError> {
    let end = spec.start.checked_add(spec.size).ok_or_else(|| {
        FirewallLoaderError::InvalidRegionBounds {
            label: spec.label.to_owned(),
            start: spec.start,
            end: u64::MAX,
        }
    })?;
    if spec.size == 0 {
        return Err(FirewallLoaderError::InvalidRegionBounds {
            label: spec.label.to_owned(),
            start: spec.start,
            end,
        });
    }
    let emit_ns = spec.allow_ns_el1 || spec.allow_el2;
    let emit_dma = !spec.streams.is_empty();
    let needed = 1 + usize::from(emit_ns) + usize::from(emit_dma);
    if out.len().saturating_add(needed) > MAX_POLICY_LOADER_RULES {
        return Err(FirewallLoaderError::RuleCapacityExceeded {
            max: MAX_POLICY_LOADER_RULES,
        });
    }

    // 1. Secure/Root CPU rule (`S-EL1`, `S-EL2`, `EL3`/`Root`; never requires `stream_id`, and
    //    never accepts `priv_level = 0` so `S-EL0` and un-allowlisted DMA stay rejected).
    let sec_states = BTreeSet::from([SecurityState::Root, SecurityState::Secure]);
    push_checked_rule(
        out,
        next_rule_id,
        FirewallRule {
            name: format!("{}:sec", spec.label),
            start: spec.start,
            size: spec.size,
            allowed_states: sec_states,
            allowed_initiators: BTreeSet::new(),
            perms: spec.perms,
            action: FirewallAction::Allow,
            min_priv_level: 1,
            max_priv_level: u8::MAX,
            allowed_vmids: None,
            allowed_stream_ids: None,
            rule_id: 0,
            locked: spec.locked,
            dma_only: false,
            ..FirewallRule::default()
        },
    )?;

    // 2. Optional Non-Secure CPU rule (`allow-ns-el1` -> `EL1+`, `allow-el2` -> `EL2+`;
    //    strictly denies `NS-EL0` and `priv_level = 0` DMA, without raising `S-EL1`'s floor).
    if emit_ns {
        let ns_states = BTreeSet::from([SecurityState::NonSecure]);
        let min_priv_level = if spec.allow_ns_el1 { 1 } else { 2 };
        push_checked_rule(
            out,
            next_rule_id,
            FirewallRule {
                name: format!("{}:ns", spec.label),
                start: spec.start,
                size: spec.size,
                allowed_states: ns_states,
                allowed_initiators: BTreeSet::new(),
                perms: spec.perms,
                action: FirewallAction::Allow,
                min_priv_level,
                max_priv_level: u8::MAX,
                allowed_vmids: None,
                allowed_stream_ids: None,
                rule_id: 0,
                locked: spec.locked,
                dma_only: false,
                ..FirewallRule::default()
            },
        )?;
    }

    // 3. Optional DMA stream rule (`BusTxn::dma` carries `priv_level = 0` and a `stream_id`).
    if emit_dma {
        let dma_states = BTreeSet::from([
            SecurityState::Root,
            SecurityState::Secure,
            SecurityState::NonSecure,
        ]);
        push_checked_rule(
            out,
            next_rule_id,
            FirewallRule {
                name: format!("{}:dma", spec.label),
                start: spec.start,
                size: spec.size,
                allowed_states: dma_states,
                allowed_initiators: BTreeSet::new(),
                perms: spec.perms,
                action: FirewallAction::Allow,
                min_priv_level: 0,
                max_priv_level: 0,
                allowed_vmids: None,
                allowed_stream_ids: Some(spec.streams.clone()),
                rule_id: 0,
                locked: spec.locked,
                dma_only: true,
                ..FirewallRule::default()
            },
        )?;
    }
    Ok(())
}

fn decode_reg_spans(val: &[u8], spans: &mut Vec<PhysSpan>) {
    if val.is_empty() {
        return;
    }
    if val.len().is_multiple_of(16) {
        let mut off = 0usize;
        while off + 16 <= val.len() {
            spans.push(PhysSpan {
                start: read_be_u64(val, off),
                size: read_be_u64(val, off + 8),
            });
            off += 16;
        }
    } else if val.len().is_multiple_of(12) {
        decode_be12_spans(val, spans);
    } else if val.len().is_multiple_of(8) {
        let mut off = 0usize;
        while off + 8 <= val.len() {
            spans.push(PhysSpan {
                start: u64::from(read_be_u32(val, off)),
                size: u64::from(read_be_u32(val, off + 4)),
            });
            off += 8;
        }
    }
}

fn decode_mem_co_spans(val: &[u8], spans: &mut Vec<PhysSpan>) {
    if val.is_empty() {
        return;
    }
    let is_12b = val.len().is_multiple_of(12)
        && (!val.len().is_multiple_of(16)
            || val
                .as_chunks::<12>()
                .0
                .iter()
                .all(|chunk| read_be_u32(chunk, 0) <= MAX_MEM_CO_HI_WORD));
    if is_12b {
        decode_be12_spans(val, spans);
    } else if val.len().is_multiple_of(16) {
        let mut off = 0usize;
        while off + 16 <= val.len() {
            spans.push(PhysSpan {
                start: read_be_u64(val, off),
                size: read_be_u64(val, off + 8),
            });
            off += 16;
        }
    }
}

fn decode_be12_spans(val: &[u8], spans: &mut Vec<PhysSpan>) {
    let mut off = 0usize;
    while off + 12 <= val.len() {
        let hi = u64::from(read_be_u32(val, off));
        let lo = u64::from(read_be_u32(val, off + 4));
        let size = u64::from(read_be_u32(val, off + 8));
        spans.push(PhysSpan {
            start: (hi << 32) | lo,
            size,
        });
        off += 12;
    }
}

/// Parse an FDT firewall blob and install all decoded rules into `firewall`.
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub fn load_fdt_firewall_into(
    firewall: &SharedFabricFirewall,
    dtb: &[u8],
    source_label: &str,
) -> Result<usize, FirewallLoaderError> {
    let rules = parse_fdt_firewall_rules(dtb, source_label)?;
    load_rules_into_firewall(firewall, rules)
}

/// Parse an ELF64 `ac_config` blob and install all decoded rules into `firewall`.
// PUBLIC-SDK: re-exported by `gndli_system` for external policy-loader callers.
pub fn load_elf64_ac_config_into(
    firewall: &SharedFabricFirewall,
    elf: &[u8],
    source_label: &str,
) -> Result<usize, FirewallLoaderError> {
    let rules = parse_elf64_ac_config_rules(elf, source_label)?;
    load_rules_into_firewall(firewall, rules)
}

fn push_checked_rule(
    out: &mut Vec<FirewallRule>,
    next_rule_id: &mut u32,
    mut rule: FirewallRule,
) -> Result<(), FirewallLoaderError> {
    if out.len() >= MAX_POLICY_LOADER_RULES {
        return Err(FirewallLoaderError::RuleCapacityExceeded {
            max: MAX_POLICY_LOADER_RULES,
        });
    }
    let end = rule.start.checked_add(rule.size).ok_or_else(|| {
        FirewallLoaderError::InvalidRegionBounds {
            label: rule.name.clone(),
            start: rule.start,
            end: u64::MAX,
        }
    })?;
    if rule.size == 0 {
        return Err(FirewallLoaderError::InvalidRegionBounds {
            label: rule.name,
            start: rule.start,
            end,
        });
    }
    rule.rule_id = *next_rule_id;
    *next_rule_id = next_rule_id.saturating_add(1);
    out.push(rule);
    Ok(())
}

fn alloc_unique_label(seen: &mut BTreeSet<String>, base: String) -> String {
    if seen.insert(base.clone()) {
        return base;
    }
    let mut suffix = 1usize;
    loop {
        let cand = format!("{base}~{suffix}");
        if seen.insert(cand.clone()) {
            return cand;
        }
        suffix = suffix.saturating_add(1);
    }
}

fn is_policy_keyword(lower: &str) -> bool {
    lower.contains("mem-co")
        || lower.contains("firewall")
        || lower.contains("acfw")
        || lower.contains("tzasc")
        || lower.contains("rmp")
        || lower.contains("dtb-registry")
}

fn decode_perms_bits(bits: u32) -> AccessPerms {
    let mut perms = AccessPerms::empty();
    if (bits & AC_FLAG_READ) != 0 {
        perms |= AccessPerms::READ;
    }
    if (bits & AC_FLAG_WRITE) != 0 {
        perms |= AccessPerms::WRITE;
    }
    if (bits & AC_FLAG_EXEC) != 0 {
        perms |= AccessPerms::EXEC;
    }
    perms
}

fn read_cstr_at(buf: &[u8], off: usize) -> Result<&str, FirewallLoaderError> {
    let tail = buf
        .get(off..)
        .ok_or_else(|| FirewallLoaderError::MalformedContainer("FDT string offset OOB".into()))?;
    let nul = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| FirewallLoaderError::MalformedContainer("unterminated FDT string".into()))?;
    core::str::from_utf8(&tail[..nul])
        .map_err(|_| FirewallLoaderError::MalformedContainer("non-UTF-8 FDT string".into()))
}

fn read_cstr_aligned4(buf: &[u8], off: usize) -> Result<CstrSlice, FirewallLoaderError> {
    let text = read_cstr_at(buf, off)?.to_owned();
    let next = align_up4(off + text.len() + 1)?;
    if next > buf.len() {
        return Err(FirewallLoaderError::MalformedContainer(
            "FDT node name padding OOB".into(),
        ));
    }
    Ok(CstrSlice { text, next })
}

fn align_up4(v: usize) -> Result<usize, FirewallLoaderError> {
    v.checked_add(3)
        .map(|x| x & !3)
        .ok_or_else(|| FirewallLoaderError::MalformedContainer("FDT offset overflow".into()))
}

fn read_be_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_be_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_be_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn read_le_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_le_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_le_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
