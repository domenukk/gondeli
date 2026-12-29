//! Incremental [`SpecModel`] patching, surgical [`gndli_sleigh::CtorSemanticHash`] invalidation,
//! and automatic emulator/system decode-problem recording for [`crate::fixup::StewardBarrier`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_core::{
    Address, DecodeProblemKind, DecodeProblemReport, Endianness, FixupId, FuncId, ProgramView,
    RevisionId,
};
use gndli_lift::LruLiftCache;
use gndli_sleigh::{
    CompiledIsa, ContextState, CtorKey, SpecConstructor, SpecModel, SpecToken,
    diff_ctor_semantic_hashes,
};

use super::apply::preserved_compile_config;
use crate::agents::{SpecProbeVector, SpecSynthAgent, SpecSynthProbe};
use crate::codec::decode_hex;
use crate::error::AgentError;
use crate::session::{DEFAULT_LIFT_CACHE_CAP, SessionInner};

/// Outcome returned by applying a validated ISA and invalidating affected caches.
#[derive(Clone, Debug, Default)]
pub(super) struct InvalidationOutcome {
    /// Sorted list of invalidated [`FuncId`]s.
    pub(super) invalidated: Vec<FuncId>,
    /// Addresses of invalidated functions and affected blocked instructions.
    pub(super) affected_addrs: BTreeSet<Address>,
    /// `true` when constructor-level metadata was unavailable and all functions were invalidated.
    pub(super) full_invalidation: bool,
}

/// Surgical cache-eviction plan computed from `diff_ctor_semantic_hashes`.
pub(super) struct SurgicalPlan {
    /// Functions whose `mid_cache` / `decomp_cache` entries must be evicted.
    pub(super) dirty_funcs: BTreeSet<FuncId>,
    /// Function entry addresses whose `lifted_cache` entries must be evicted.
    pub(super) evict_entries: BTreeSet<Address>,
    /// Function entries and instruction addresses to unblock/reopen in the wavefront.
    pub(super) affected_addrs: BTreeSet<Address>,
}

/// Arguments for patching a single constructor inside an active [`SpecModel`].
pub(super) struct PatchConstructorArgs<'a> {
    pub(super) table: Option<&'a str>,
    pub(super) match_pattern: &'a str,
    pub(super) display: Option<&'a str>,
    pub(super) action: &'a str,
    pub(super) mnemonic: Option<&'a str>,
}

/// Normalize a SLEIGH table name (`None` and whitespace-only map to `""`).
fn normalize_table(table: Option<&str>) -> &str {
    table.map_or("", str::trim)
}

/// Normalize a SLEIGH bit/context pattern by removing whitespace around punctuation and
/// collapsing runs of whitespace to a single space.
fn normalize_pattern(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut pending_space = false;
    for ch in pattern.chars() {
        if ch.is_ascii_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        let is_punct = matches!(ch, '=' | '&' | '|' | ';' | ',' | '(' | ')' | '!' | '~');
        if pending_space && !is_punct && !out.ends_with(['=', '&', '|', ';', ',', '(', '!', '~']) {
            out.push(' ');
        }
        pending_space = false;
        out.push(ch);
    }
    out
}

fn display_mnemonic(display: &str) -> &str {
    display.split_whitespace().next().unwrap_or("")
}

/// Clone `model`, bump `version`, and patch the single matching constructor.
pub(super) fn patch_constructor_in_model(
    model: &SpecModel,
    args: &PatchConstructorArgs<'_>,
) -> Result<SpecModel, AgentError> {
    let target_table = normalize_table(args.table);
    let target_pat = normalize_pattern(args.match_pattern);
    if target_pat.is_empty() {
        return Err(AgentError::InvalidArgument(
            "PatchConstructor requires a non-empty match_pattern".to_string(),
        ));
    }
    let mnem_hint = args.mnemonic.map(str::trim).filter(|s| !s.is_empty());

    let mut pat_matches: Vec<usize> = model
        .constructors
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            normalize_table(c.table.as_deref()) == target_table
                && normalize_pattern(&c.pattern) == target_pat
        })
        .map(|(idx, _)| idx)
        .collect();

    if pat_matches.len() > 1
        && let Some(mnem) = mnem_hint
    {
        let narrowed: Vec<usize> = pat_matches
            .iter()
            .copied()
            .filter(|&idx| {
                display_mnemonic(&model.constructors[idx].display).eq_ignore_ascii_case(mnem)
            })
            .collect();
        if !narrowed.is_empty() {
            pat_matches = narrowed;
        }
    }

    let chosen = if pat_matches.len() == 1 {
        pat_matches[0]
    } else if pat_matches.len() > 1 {
        return Err(AgentError::InvalidArgument(format!(
            "PatchConstructor matched {} constructors for table `{target_table}` pattern `{}`; pass `mnemonic` to disambiguate",
            pat_matches.len(),
            args.match_pattern
        )));
    } else if let Some(mnem) = mnem_hint {
        let mnem_matches: Vec<usize> = model
            .constructors
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                normalize_table(c.table.as_deref()) == target_table
                    && display_mnemonic(&c.display).eq_ignore_ascii_case(mnem)
            })
            .map(|(idx, _)| idx)
            .collect();
        if mnem_matches.len() == 1 {
            mnem_matches[0]
        } else {
            return Err(AgentError::InvalidArgument(format!(
                "PatchConstructor did not match a unique constructor for table `{target_table}` pattern `{}` (mnemonic `{mnem}` matched {})",
                args.match_pattern,
                mnem_matches.len()
            )));
        }
    } else {
        return Err(AgentError::InvalidArgument(format!(
            "PatchConstructor did not match any constructor for table `{target_table}` pattern `{}`",
            args.match_pattern
        )));
    };

    let mut updated = model.clone();
    updated.version = updated.version.saturating_add(1);
    let ctor = &mut updated.constructors[chosen];
    ctor.pattern = args.match_pattern.trim().to_string();
    ctor.body = args.action.trim().to_string();
    if let Some(disp) = args.display.map(str::trim).filter(|s| !s.is_empty()) {
        ctor.display = disp.to_string();
    }
    Ok(updated)
}

fn bit_mask_u128(width: u16) -> u128 {
    if width >= 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    }
}

fn decode_token_word(bytes: &[u8], endian: Endianness) -> u128 {
    let mut acc = 0u128;
    match endian {
        Endianness::Little => {
            for (i, &b) in bytes.iter().enumerate() {
                acc |= u128::from(b) << (i * 8);
            }
        }
        Endianness::Big => {
            for &b in bytes {
                acc = (acc << 8) | u128::from(b);
            }
        }
    }
    acc
}

fn encode_token_chunk_pattern(
    tok: &SpecToken,
    chunk: &[u8],
    default_endian: Endianness,
) -> Option<String> {
    let word = decode_token_word(chunk, tok.endian.unwrap_or(default_endian));
    let mut indices: Vec<usize> = (0..tok.fields.len()).collect();
    indices.sort_by(|&a, &b| {
        let fa = &tok.fields[a];
        let fb = &tok.fields[b];
        let wa = fa.high_bit.saturating_sub(fa.low_bit);
        let wb = fb.high_bit.saturating_sub(fb.low_bit);
        wb.cmp(&wa).then_with(|| fa.low_bit.cmp(&fb.low_bit))
    });

    let mut covered = 0u128;
    let mut parts = Vec::new();
    for idx in indices {
        let field = &tok.fields[idx];
        if field.high_bit >= tok.bits || field.low_bit > field.high_bit {
            continue;
        }
        let width = field.high_bit - field.low_bit + 1;
        let fmask = bit_mask_u128(width) << field.low_bit;
        if (covered & fmask) != 0 {
            continue;
        }
        covered |= fmask;
        let raw = (word >> field.low_bit) & bit_mask_u128(width);
        let literal = if field.signed && width < 128 {
            let shift = 128 - width;
            let signed = ((raw << shift) as i128) >> shift;
            signed.to_string()
        } else {
            format!("0x{raw:x}")
        };
        parts.push(format!("{}={literal}", field.name));
    }
    if covered != bit_mask_u128(tok.bits) || parts.is_empty() {
        return None;
    }
    Some(parts.join(" & "))
}

/// Clone `model`, bump `version`, and upsert one instruction derived from `encoding_hex`.
pub(super) fn add_instruction_to_model(
    model: &SpecModel,
    mnemonic: &str,
    encoding_hex: &str,
    semantics: &str,
) -> Result<SpecModel, AgentError> {
    let decoded = decode_hex(encoding_hex)?;
    let total_bits = decoded.len().saturating_mul(8);
    if total_bits == 0 {
        return Err(AgentError::InvalidArgument(
            "AddInstruction encoding_hex decoded to 0 bytes".to_string(),
        ));
    }

    let mut candidate_tokens: Vec<&SpecToken> = model
        .tokens
        .iter()
        .filter(|t| {
            t.bits > 0 && t.bits <= 128 && t.bits % 8 == 0 && total_bits % usize::from(t.bits) == 0
        })
        .collect();
    candidate_tokens.sort_by_key(|t| usize::from(t.bits) != total_bits);

    let mut pattern_opt = None;
    for tok in candidate_tokens {
        let tok_bytes = usize::from(tok.bits) / 8;
        let mut chunk_pats = Vec::with_capacity(decoded.len() / tok_bytes);
        let mut ok = true;
        for chunk in decoded.chunks_exact(tok_bytes) {
            if let Some(p) = encode_token_chunk_pattern(tok, chunk, model.endian) {
                chunk_pats.push(p);
            } else {
                ok = false;
                break;
            }
        }
        if ok && !chunk_pats.is_empty() {
            pattern_opt = Some(chunk_pats.join("; "));
            break;
        }
    }

    let pattern = pattern_opt.ok_or_else(|| {
        AgentError::InvalidArgument(format!(
            "AddInstruction `{mnemonic}` ({}B) could not be mapped cleanly onto active SpecModel token fields; use PatchConstructor or PatchSleighOverlay",
            decoded.len()
        ))
    })?;

    let mut updated = model.clone();
    updated.version = updated.version.saturating_add(1);
    upsert_constructor(
        &mut updated.constructors,
        SpecConstructor {
            table: None,
            display: mnemonic.trim().to_string(),
            pattern,
            actions: None,
            body: semantics.trim().to_string(),
        },
    );
    Ok(updated)
}

fn upsert_constructor(constructors: &mut Vec<SpecConstructor>, ctor: SpecConstructor) {
    let target_table = normalize_table(ctor.table.as_deref());
    let target_pat = normalize_pattern(&ctor.pattern);
    if let Some(existing) = constructors.iter_mut().find(|c| {
        normalize_table(c.table.as_deref()) == target_table
            && normalize_pattern(&c.pattern) == target_pat
    }) {
        *existing = ctor;
    } else {
        constructors.push(ctor);
    }
}

fn strip_sleigh_comments_and_split(src: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(src.len());
    for line in src.lines() {
        let mut in_str = false;
        let mut escaped = false;
        for ch in line.chars() {
            if escaped {
                cleaned.push(ch);
                escaped = false;
                continue;
            }
            if ch == '\\' && in_str {
                cleaned.push(ch);
                escaped = true;
                continue;
            }
            if ch == '"' {
                in_str = !in_str;
                cleaned.push(ch);
                continue;
            }
            if ch == '#' && !in_str {
                break;
            }
            cleaned.push(ch);
        }
        cleaned.push('\n');
    }

    let mut stmts = Vec::new();
    let mut cur = String::new();
    let mut brace_depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for ch in cleaned.chars() {
        cur.push(ch);
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_str {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_str = !in_str;
            continue;
        }
        if in_str {
            continue;
        }
        match ch {
            '{' => brace_depth = brace_depth.saturating_add(1),
            '}' => {
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth == 0 {
                    let trimmed = cur.trim();
                    if !trimmed.is_empty() {
                        stmts.push(trimmed.to_string());
                    }
                    cur.clear();
                }
            }
            ';' if brace_depth == 0 => {
                let trimmed = cur.trim();
                if !trimmed.is_empty() && !trimmed.contains(':') {
                    stmts.push(trimmed.to_string());
                    cur.clear();
                }
            }
            _ => {}
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        stmts.push(tail.to_string());
    }
    stmts
}

fn find_is_keyword(header: &str) -> Option<usize> {
    let bytes = header.as_bytes();
    for (idx, win) in bytes.windows(2).enumerate() {
        if win == b"is" {
            let before_ok = idx == 0 || bytes[idx - 1].is_ascii_whitespace();
            let after_idx = idx + 2;
            let after_ok = after_idx == bytes.len() || bytes[after_idx].is_ascii_whitespace();
            if before_ok && after_ok {
                return Some(idx);
            }
        }
    }
    None
}

struct PatternActions {
    pattern: String,
    actions: Option<String>,
}

fn parse_constructor_stmt(stmt: &str) -> Option<SpecConstructor> {
    let open_brace = stmt.find('{')?;
    if !stmt.ends_with('}') || open_brace >= stmt.len() - 1 {
        return None;
    }
    let header = stmt[..open_brace].trim();
    let body = stmt[open_brace + 1..stmt.len() - 1].trim().to_string();
    let colon = header.find(':')?;
    let table_raw = header[..colon].trim();
    if table_raw
        .chars()
        .any(|c| !(c.is_ascii_alphanumeric() || c == '_'))
    {
        return None;
    }
    let after_colon = &header[colon + 1..];
    let is_pos = find_is_keyword(after_colon)?;
    let display = after_colon[..is_pos].trim().to_string();
    let rest = after_colon[is_pos + 2..].trim();
    let pa = if let Some(lb) = rest.find('[')
        && rest.ends_with(']')
    {
        PatternActions {
            pattern: rest[..lb].trim().to_string(),
            actions: Some(rest[lb + 1..rest.len() - 1].trim().to_string()),
        }
    } else {
        PatternActions {
            pattern: rest.to_string(),
            actions: None,
        }
    };
    if pa.pattern.is_empty() {
        return None;
    }
    let table = (!table_raw.is_empty()).then(|| table_raw.to_string());
    Some(SpecConstructor {
        table,
        display,
        pattern: pa.pattern,
        actions: pa.actions,
        body,
    })
}

/// Clone `model`, bump `version`, and apply a partial `.slaspec` overlay snippet.
pub(super) fn patch_sleigh_overlay_in_model(
    model: &SpecModel,
    slaspec_snippet: &str,
) -> Result<SpecModel, AgentError> {
    let stmts = strip_sleigh_comments_and_split(slaspec_snippet);
    if stmts.is_empty() {
        return Err(AgentError::InvalidArgument(
            "PatchSleighOverlay snippet contained no SLEIGH statements".to_string(),
        ));
    }
    let mut updated = model.clone();
    updated.version = updated.version.saturating_add(1);
    for stmt in stmts {
        let trimmed = stmt.trim();
        if let Some(rest) = trimmed.strip_prefix("define")
            && let Some(op_part) = rest.trim_start().strip_prefix("pcodeop")
            && let Some(name) = op_part.trim().strip_suffix(';')
        {
            let op_name = name.trim();
            if !op_name.is_empty() && !updated.user_ops.iter().any(|u| u == op_name) {
                updated.user_ops.push(op_name.to_string());
            }
            continue;
        }
        if let Some(ctor) = parse_constructor_stmt(trimmed) {
            upsert_constructor(&mut updated.constructors, ctor);
        } else if !updated.extra_lines.iter().any(|l| l.trim() == trimmed) {
            updated.extra_lines.push(trimmed.to_string());
        }
    }
    Ok(updated)
}

fn read_bounded_bytes(view: &ProgramView, addr: Address, max_len: usize) -> Option<Vec<u8>> {
    let seg = view.segment_at(addr)?;
    let avail = seg.range.end.saturating_sub(addr.offset);
    let len = usize::try_from(avail).unwrap_or(max_len).min(max_len);
    if len == 0 {
        return None;
    }
    let Ok(bytes) = view.read_bytes(addr, len) else {
        return None;
    };
    Some(bytes)
}

/// Strip leading blank lines and `#` SLEIGH comment lines before inspecting a `.slaspec` header.
pub(super) fn strip_leading_sleigh_comments(src: &str) -> &str {
    let mut rest = src;
    loop {
        let trimmed = rest.trim_start_matches([' ', '\t', '\r', '\n']);
        if trimmed.starts_with('#') {
            match trimmed.find('\n') {
                Some(nl) => rest = &trimmed[nl + 1..],
                None => return "",
            }
        } else {
            return trimmed;
        }
    }
}

/// Validate `model` via `SpecSynthAgent`'s 6-rung ladder (using `probe`, or a synthesized
/// decode-only vector from `sample_bytes` when `probe` is `None`) and compile it with preserved config.
pub(super) fn validate_and_compile_model(
    inner: &SessionInner,
    model: &SpecModel,
    lang_hint: Option<&str>,
    probe: Option<&SpecSynthProbe>,
    sample_addr: Option<Address>,
    sample_bytes: &[u8],
) -> Result<Arc<CompiledIsa>, AgentError> {
    let slaspec = model.render();
    if crate::spec_synth::contains_sleigh_include(&slaspec) {
        return Err(AgentError::InvalidArgument(
            "SpecModel may not contain `@include` directives".to_string(),
        ));
    }
    let auto_probe = if probe.is_none() && !sample_bytes.is_empty() {
        Some(SpecSynthProbe {
            vectors: vec![SpecProbeVector {
                name: "fixup_sample".to_string(),
                addr: sample_addr.map_or(0x1000, |a| a.offset),
                bytes: sample_bytes.to_vec(),
                expected_mnemonic: None,
                expected_len: None,
                initial_regs: BTreeMap::new(),
                expected_regs: BTreeMap::new(),
                max_insns: 1,
            }],
            ..SpecSynthProbe::default()
        })
    } else {
        None
    };
    if let Some(active_probe) = probe.or(auto_probe.as_ref()) {
        let report = SpecSynthAgent::validate_spec_model(model, active_probe);
        if !report.passed {
            let detail = report
                .rungs
                .iter()
                .find(|r| !r.passed)
                .map_or_else(|| "validation failed".to_string(), |r| r.detail.clone());
            return Err(AgentError::InvalidArgument(format!(
                "SpecSynthAgent rejected model at rung {:?}: {detail}",
                report.failed_rung
            )));
        }
    }
    let cfg = preserved_compile_config(inner, lang_hint, Some(model.endian), true);
    Ok(Arc::new(CompiledIsa::from_slaspec_str(
        &model.name,
        &slaspec,
        cfg,
    )?))
}

/// Install `validated_isa`, surgically invalidating only functions whose instructions matched a
/// changed/added/removed constructor (rekeying unaffected entries to `new_rev`), and always
/// resetting the lift cache, query caches, and execution runtimes.
pub(super) fn apply_validated_isa_and_invalidate(
    inner: &mut SessionInner,
    validated_isa: Option<Arc<CompiledIsa>>,
    base_rev: RevisionId,
    new_rev: RevisionId,
) -> Result<InvalidationOutcome, AgentError> {
    let Some(isa) = validated_isa else {
        inner.rekey_decomp_caches(base_rev, new_rev);
        return Ok(InvalidationOutcome::default());
    };
    let old_isa = inner.isa.clone();
    let view = inner.view()?;
    let surgical = old_isa
        .as_deref()
        .and_then(|old| compute_surgical_invalidation(inner, &view, old, &isa, base_rev, new_rev));

    let lid = isa.info().language_id.clone();
    let _prev1 = inner.isa_cache.insert(lid.clone(), Arc::clone(&isa));
    let _prev2 = inner
        .isa_cache
        .insert(format!("{lid}::default"), Arc::clone(&isa));
    inner.isa = Some(isa);

    let outcome = if let Some(plan) = surgical {
        inner.rekey_caches_except(base_rev, new_rev, &plan.dirty_funcs);
        inner
            .lifted_cache
            .retain(|&(r, entry), _| r != new_rev || !plan.evict_entries.contains(&entry));
        InvalidationOutcome {
            invalidated: plan.dirty_funcs.into_iter().collect(),
            affected_addrs: plan.affected_addrs,
            full_invalidation: false,
        }
    } else {
        let all: Vec<FuncId> = view.functions().map(|f| f.id).collect();
        let all_addrs: BTreeSet<Address> = view.functions().map(|f| f.entry).collect();
        inner.decomp_cache.clear();
        inner.decomp_cache_has_rust.clear();
        inner.mid_cache.clear();
        inner.lifted_cache.clear();
        InvalidationOutcome {
            invalidated: all,
            affected_addrs: all_addrs,
            full_invalidation: true,
        }
    };

    inner.lift_cache = Arc::new(LruLiftCache::new(DEFAULT_LIFT_CACHE_CAP));
    inner.facts_cache = None;
    inner.findings_cache = None;
    inner.clear_exec_runtime();
    inner.machine = None;
    inner.machine_board = None;
    Ok(outcome)
}

#[derive(Clone, Copy)]
struct FuncSpanHit {
    id: FuncId,
    entry: Address,
}

fn enclosing_func(view: &ProgramView, addr: Address) -> Option<FuncSpanHit> {
    if let Some(f) = view.function_at(addr) {
        return Some(FuncSpanHit {
            id: f.id,
            entry: f.entry,
        });
    }
    for f in view.functions() {
        if f.entry.space == addr.space
            && let Some(sz) = f.size
            && addr.offset >= f.entry.offset
            && addr.offset < f.entry.offset.saturating_add(sz)
        {
            return Some(FuncSpanHit {
                id: f.id,
                entry: f.entry,
            });
        }
    }
    None
}

/// Compute a surgical invalidation plan comparing `old_isa` and `new_isa` constructor hashes
/// and matching each cached [`gndli_lift::LiftedFunction`]'s instructions.
///
/// Returns `None` when constructor metadata is unavailable or incompatible (caller must fall
/// back to invalidating all functions).
pub(super) fn compute_surgical_invalidation(
    inner: &SessionInner,
    view: &ProgramView,
    old_isa: &CompiledIsa,
    new_isa: &CompiledIsa,
    base_rev: RevisionId,
    new_rev: RevisionId,
) -> Option<SurgicalPlan> {
    if old_isa.sla_tables().is_some() != new_isa.sla_tables().is_some()
        || old_isa.info().arch != new_isa.info().arch
        || old_isa.info().endian != new_isa.info().endian
        || old_isa.registers().all().len() != new_isa.registers().all().len()
    {
        return None;
    }

    let old_hashes = old_isa.ctor_semantic_hashes();
    let new_hashes = new_isa.ctor_semantic_hashes();
    if old_hashes.is_empty() || new_hashes.is_empty() {
        return None;
    }
    let diff = diff_ctor_semantic_hashes(&old_hashes, &new_hashes);

    let mut dirty_old = BTreeSet::new();
    let mut dirty_new = BTreeSet::new();
    for (tid, cid) in diff.changed {
        let key = CtorKey {
            table_id: tid,
            ctor_idx: cid,
        };
        let _i1 = dirty_old.insert(key);
        let _i2 = dirty_new.insert(key);
    }
    for (tid, cid) in diff.removed {
        let _i = dirty_old.insert(CtorKey {
            table_id: tid,
            ctor_idx: cid,
        });
    }
    for (tid, cid) in diff.added {
        let _i = dirty_new.insert(CtorKey {
            table_id: tid,
            ctor_idx: cid,
        });
    }

    let mut entry_to_fid = BTreeMap::new();
    let mut fid_to_entry = BTreeMap::new();
    for f in view.functions() {
        let _p1 = entry_to_fid.insert(f.entry, f.id);
        let _p2 = fid_to_entry.insert(f.id, f.entry);
    }

    let mut dirty_funcs = BTreeSet::new();
    let mut evict_entries = BTreeSet::new();
    let mut affected_addrs = BTreeSet::new();
    let mut checked_entries = BTreeSet::new();

    for (&(rev, entry), lifted) in &inner.lifted_cache {
        if rev != base_rev && rev != new_rev {
            continue;
        }
        let _chk = checked_entries.insert(entry);
        let mut func_dirty = !lifted.diagnostics.is_empty();
        for bb in lifted.blocks.values() {
            for inst in &bb.insts {
                let len = usize::from(inst.decoded.len)
                    .saturating_add(usize::from(inst.decoded.delay_slot_bytes))
                    .max(1);
                let Some(bytes) = read_bounded_bytes(view, inst.decoded.addr, len) else {
                    func_dirty = true;
                    continue;
                };
                let old_m =
                    old_isa.matched_constructors(inst.decoded.addr, &bytes, inst.key.context);
                let new_m =
                    new_isa.matched_constructors(inst.decoded.addr, &bytes, inst.key.context);
                let inst_dirty = match (old_m, new_m) {
                    (Some(om), Some(nm)) => {
                        om != nm
                            || om.iter().any(|k| dirty_old.contains(k))
                            || nm.iter().any(|k| dirty_new.contains(k))
                    }
                    _ => true,
                };
                if inst_dirty {
                    func_dirty = true;
                    let _ia = affected_addrs.insert(inst.decoded.addr);
                }
            }
        }
        if func_dirty {
            let _ie = evict_entries.insert(entry);
            let _ia = affected_addrs.insert(entry);
            if let Some(&fid) = entry_to_fid.get(&entry) {
                let _if = dirty_funcs.insert(fid);
            }
        }
    }

    // Conservatively evict cached Mid-IR / decompilation entries that have no cached LiftedFunction.
    for &(rev, fid) in inner.mid_cache.keys().chain(inner.decomp_cache.keys()) {
        if rev != base_rev && rev != new_rev {
            continue;
        }
        let is_checked = fid_to_entry
            .get(&fid)
            .is_some_and(|e| checked_entries.contains(e));
        if !is_checked {
            let _if = dirty_funcs.insert(fid);
            if let Some(&entry) = fid_to_entry.get(&fid) {
                let _ia = affected_addrs.insert(entry);
                let _ie = evict_entries.insert(entry);
            }
        }
    }

    // Also inspect currently blocked addresses so unlifted functions with newly-decoded or
    // patched instructions get unblocked in the wavefront.
    let probe_len = usize::from(
        new_isa
            .info()
            .max_inst_len
            .max(old_isa.info().max_inst_len)
            .max(1),
    );
    let default_ctx = ContextState::default();
    for baddr in inner.fixups.blocked_addrs() {
        if affected_addrs.contains(&baddr) {
            continue;
        }
        let Some(bytes) = read_bounded_bytes(view, baddr, probe_len) else {
            continue;
        };
        let old_m = old_isa.matched_constructors(baddr, &bytes, default_ctx);
        let new_m = new_isa.matched_constructors(baddr, &bytes, default_ctx);
        let changed = match (old_m, new_m) {
            (None, Some(_)) => true,
            (Some(om), Some(nm)) => {
                om != nm
                    || om.iter().any(|k| dirty_old.contains(k))
                    || nm.iter().any(|k| dirty_new.contains(k))
            }
            (Some(_), None) => true,
            (None, None) => false,
        };
        if changed {
            let _ia = affected_addrs.insert(baddr);
            if let Some(hit) = enclosing_func(view, baddr) {
                let _if = dirty_funcs.insert(hit.id);
                let _ie = evict_entries.insert(hit.entry);
                let _iae = affected_addrs.insert(hit.entry);
            }
        }
    }

    Some(SurgicalPlan {
        dirty_funcs,
        evict_entries,
        affected_addrs,
    })
}

/// Record a deduplicated [`DecodeProblemReport`] from the emulator or full-system runner,
/// marking the address `BlockedBySpec` on any active wavefront scheduler.
pub(crate) fn record_runtime_decode_problem(
    inner: &mut SessionInner,
    addr: Address,
    kind: DecodeProblemKind,
    detail: String,
    raw_bytes: Vec<u8>,
    reported_by: &str,
) -> u64 {
    let func_id = inner
        .db
        .as_ref()
        .and_then(|db| enclosing_func(&db.view(), addr).map(|hit| hit.id));
    let saved = inner
        .fixups
        .report_decode_problem_dedup(DecodeProblemReport {
            id: FixupId(0),
            target_id: None,
            addr,
            func_id,
            raw_bytes,
            kind,
            detail,
            suggested_loader_fixup: None,
            suggested_spec_fixup: None,
            reported_by: reported_by.to_string(),
        });
    if inner.fixups.is_addr_blocked(saved.addr)
        && let Some((_, ref sched)) = inner.wavefront
    {
        let _res = sched.mark_blocked_by_spec(saved.addr, saved.id);
    }
    saved.id.raw()
}

/// Read up to `max_len` bytes starting at `addr` from a [`gndli_emu::Emulator`] without failing
/// when the address is partially mapped.
pub(crate) fn sample_emu_bytes(
    emu: &mut gndli_emu::Emulator,
    addr: Address,
    max_len: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_len);
    for off in 0..max_len {
        let Some(cur_off) = addr.offset.checked_add(off as u64) else {
            break;
        };
        let mut byte = [0u8; 1];
        if emu
            .mmu_mut()
            .read_bytes(Address::new(addr.space, cur_off), &mut byte)
            .is_ok()
        {
            out.push(byte[0]);
        } else {
            break;
        }
    }
    out
}

/// Inspect an [`gndli_emu::EmuExit`] and record a deduplicated [`DecodeProblemReport`] when the
/// run terminated due to a decode error or an unmodeled `CALLOTHER` userop.
pub(crate) fn record_emu_exit_problem(
    inner: &mut SessionInner,
    exit: &gndli_emu::EmuExit,
    reported_by: &str,
) -> Option<u64> {
    match exit {
        gndli_emu::EmuExit::DecodeError { addr, msg } => {
            let raw = inner
                .emu
                .as_mut()
                .map_or_else(Vec::new, |emu| sample_emu_bytes(emu, *addr, 16));
            let kind = if msg.to_ascii_lowercase().contains("invalid encoding") {
                DecodeProblemKind::InvalidEncoding
            } else {
                DecodeProblemKind::UnknownOpcode
            };
            Some(record_runtime_decode_problem(
                inner,
                *addr,
                kind,
                format!("{reported_by} decode error: {msg}"),
                raw,
                reported_by,
            ))
        }
        gndli_emu::EmuExit::UnmodeledOp {
            user_op,
            name,
            addr,
        } => {
            let raw = inner
                .emu
                .as_mut()
                .map_or_else(Vec::new, |emu| sample_emu_bytes(emu, *addr, 16));
            Some(record_runtime_decode_problem(
                inner,
                *addr,
                DecodeProblemKind::UnmodeledUserOp,
                format!("{reported_by} unmodeled userop `{name}` ({user_op})"),
                raw,
                reported_by,
            ))
        }
        _ => None,
    }
}

/// Inspect a [`gndli_system::SysExit`] and record a deduplicated [`DecodeProblemReport`] when a
/// chip stopped due to a decode error or an unmodeled `CALLOTHER` userop.
pub(crate) fn record_sys_exit_problem(
    inner: &mut SessionInner,
    machine: &mut gndli_system::Machine,
    exit: &gndli_system::SysExit,
) -> Option<u64> {
    match exit {
        gndli_system::SysExit::EmuExit {
            chip,
            exit: inner_exit,
        } => match inner_exit {
            gndli_emu::EmuExit::DecodeError { addr, msg } => {
                let raw = machine
                    .chip_mut(*chip)
                    .map_or_else(Vec::new, |c| sample_emu_bytes(c.emu_mut(), *addr, 16));
                Some(record_runtime_decode_problem(
                    inner,
                    *addr,
                    DecodeProblemKind::UnknownOpcode,
                    format!("sys decode error on {chip}: {msg}"),
                    raw,
                    "sys",
                ))
            }
            gndli_emu::EmuExit::UnmodeledOp {
                user_op,
                name,
                addr,
            } => {
                let raw = machine
                    .chip_mut(*chip)
                    .map_or_else(Vec::new, |c| sample_emu_bytes(c.emu_mut(), *addr, 16));
                Some(record_runtime_decode_problem(
                    inner,
                    *addr,
                    DecodeProblemKind::UnmodeledUserOp,
                    format!("sys unmodeled userop `{name}` ({user_op}) on {chip}"),
                    raw,
                    "sys",
                ))
            }
            _ => None,
        },
        gndli_system::SysExit::UnmodeledAccess {
            chip,
            addr,
            size: 0,
            component,
        } => {
            let space = machine
                .chip(*chip)
                .map_or_else(|| inner.default_space(), gndli_system::Chip::default_space);
            let qaddr = Address::new(space, *addr);
            let raw = machine
                .chip_mut(*chip)
                .map_or_else(Vec::new, |c| sample_emu_bytes(c.emu_mut(), qaddr, 16));
            Some(record_runtime_decode_problem(
                inner,
                qaddr,
                DecodeProblemKind::UnmodeledUserOp,
                format!("sys unmodeled userop `{component}` on {chip}"),
                raw,
                "sys",
            ))
        }
        _ => None,
    }
}
