//! Tier-2 inverse SLEIGH assembler orchestrator ([`SleighAssembler`]) with mandatory
//! round-trip decode verification.

use std::sync::Arc;

use gndli_core::Address;

use crate::context::ContextState;
use crate::error::SleighError;
use crate::isa::CompiledIsa;

use super::asm_err;
use super::sleigh_index::{AsmTok, tokenize_operands};
use super::sleigh_parse::parse_statement;
use super::sleigh_solve::{ctx_state_to_ghidra_words, solve_trees};

/// Delay-slot NOP padding candidates appended during round-trip verification when
/// `SlaSpec::max_delay > 0` (MIPS `0x00000000`, SPARC BE `0x01000000`, SH-4 `0x0009`).
const DELAY_PAD_CANDIDATES: &[&[u8]] = &[
    &[0x00; 8],
    &[0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00],
    &[0x09, 0x00, 0x09, 0x00, 0x09, 0x00, 0x09, 0x00],
    &[0x00, 0x09, 0x00, 0x09, 0x00, 0x09, 0x00, 0x09],
];

/// Clean-room inverse assembler over a `.sla` v4 / `.gisa`-backed [`CompiledIsa`].
///
/// Every candidate encoding is verified by decoding it back through
/// [`CompiledIsa::decode`], guaranteeing zero silent mis-assembly.
#[derive(Clone, Debug)]
pub struct SleighAssembler {
    isa: Arc<CompiledIsa>,
}

impl SleighAssembler {
    /// Creates a [`SleighAssembler`] backed by `isa`.
    ///
    /// Fails loudly if `isa` is loaded in `exec_only` mode (display print pieces stripped)
    /// or is not backed by `.sla` v4 tables.
    pub fn new(isa: Arc<CompiledIsa>) -> Result<Self, SleighError> {
        if isa.is_exec_only() {
            return Err(SleighError::UnsupportedSpec(
                "SleighAssembler requires full display tables (exec_only ISA is unsupported)"
                    .to_string(),
            ));
        }
        let Some(tables) = isa.sla_tables() else {
            return Err(SleighError::UnsupportedSpec(
                "SleighAssembler requires a .sla v4 / .gisa-backed CompiledIsa".to_string(),
            ));
        };
        if tables.is_exec_only() {
            return Err(SleighError::UnsupportedSpec(
                "SleighAssembler requires full display tables (exec_only tables)".to_string(),
            ));
        }
        Ok(Self { isa })
    }

    /// Returns the underlying [`CompiledIsa`].
    #[must_use]
    pub fn isa(&self) -> &Arc<CompiledIsa> {
        &self.isa
    }

    /// Assembles a single instruction statement at `addr` under `ctx` with mandatory
    /// round-trip decode verification, returning the shortest verified encoding.
    pub fn assemble_one(
        &self,
        addr: u64,
        ctx: ContextState,
        insn: &str,
    ) -> Result<Vec<u8>, SleighError> {
        let trimmed = insn.trim();
        if trimmed.is_empty() {
            return Err(asm_err("empty instruction"));
        }
        let (raw_mnem, raw_ops) = match trimmed.find(char::is_whitespace) {
            Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
            None => (trimmed, ""),
        };
        let mnem_lower = raw_mnem.to_ascii_lowercase();
        let tables = self.isa.sla_tables().ok_or_else(|| {
            SleighError::UnsupportedSpec("missing .sla v4 tables on CompiledIsa".to_string())
        })?;
        if tables.is_exec_only() || self.isa.is_exec_only() {
            return Err(SleighError::UnsupportedSpec(
                "SleighAssembler cannot assemble with an exec_only ISA".to_string(),
            ));
        }
        let index = self.isa.sleigh_asm_index()?;
        let spec = tables.spec();
        let ctx_words = ctx_state_to_ghidra_words(ctx);

        let trees = parse_statement(spec, index, &ctx_words, &mnem_lower, raw_ops);
        if trees.is_empty() {
            return Err(asm_err(format!(
                "no SLEIGH constructor matched `{trimmed}` for `{}`",
                self.isa.info().language_id
            )));
        }
        let candidates = solve_trees(spec, index, addr, ctx_words, &trees);
        if candidates.is_empty() {
            return Err(asm_err(format!(
                "SLEIGH pattern/expression constraints unsatisfiable for `{trimmed}` at {addr:#x}"
            )));
        }

        let want_ops = normalize_compare_toks(&tokenize_operands(raw_ops));
        let mut closest_mismatch: Option<String> = None;
        for cand in &candidates {
            match verify_candidate(
                &self.isa,
                index.max_delay,
                addr,
                ctx,
                cand,
                &mnem_lower,
                &want_ops,
            ) {
                Ok(()) => return Ok(cand.clone()),
                Err(reason) => {
                    if closest_mismatch.is_none() {
                        closest_mismatch = Some(format!("{cand:02x?} -> {reason}"));
                    }
                }
            }
        }
        let detail = closest_mismatch.unwrap_or_else(|| "no candidate verified".to_string());
        Err(asm_err(format!(
            "SLEIGH round-trip verification failed for `{trimmed}` at {addr:#x} (closest: {detail})"
        )))
    }
}

fn verify_candidate(
    isa: &CompiledIsa,
    max_delay: u32,
    addr: u64,
    ctx: ContextState,
    cand: &[u8],
    want_mnem: &str,
    want_ops: &[NormTok],
) -> Result<(), String> {
    let full_addr = Address::new(isa.info().default_space, addr);
    let mut last_err = String::new();
    let dec = match isa.decode(full_addr, cand, ctx) {
        Ok(d) => d,
        Err(SleighError::IncompleteDelaySlot { detail, .. }) if max_delay > 0 => {
            last_err = detail;
            let mut decoded_padded = None;
            for pad in DELAY_PAD_CANDIDATES {
                let mut buf = Vec::with_capacity(cand.len() + pad.len());
                buf.extend_from_slice(cand);
                buf.extend_from_slice(pad);
                match isa.decode(full_addr, &buf, ctx) {
                    Ok(d) => {
                        decoded_padded = Some(d);
                        break;
                    }
                    Err(e) => last_err = e.to_string(),
                }
            }
            match decoded_padded {
                Some(d) => d,
                None => return Err(format!("incomplete delay slot: {last_err}")),
            }
        }
        // Some delay-slot ISAs report `NoMatch` rather than `IncompleteDelaySlot` when
        // the trailing slot bytes are absent; `dec.len == cand.len()` still enforces an
        // exact instruction boundary match.
        Err(SleighError::NoMatch { .. }) if max_delay > 0 => {
            let mut decoded_padded = None;
            for pad in DELAY_PAD_CANDIDATES {
                let mut buf = Vec::with_capacity(cand.len() + pad.len());
                buf.extend_from_slice(cand);
                buf.extend_from_slice(pad);
                if let Ok(d) = isa.decode(full_addr, &buf, ctx) {
                    decoded_padded = Some(d);
                    break;
                }
            }
            match decoded_padded {
                Some(d) => d,
                None => return Err("decode NoMatch".to_string()),
            }
        }
        Err(err) => return Err(err.to_string()),
    };
    let _unused = last_err;
    if usize::from(dec.len) != cand.len() {
        return Err(format!(
            "length mismatch: decoded {} vs candidate {}",
            dec.len,
            cand.len()
        ));
    }
    if max_delay == 0 && dec.delay_slot_bytes != 0 {
        return Err(format!("unexpected delay slot ({})", dec.delay_slot_bytes));
    }
    let got_mnem = dec.mnemonic.trim().to_ascii_lowercase();
    if got_mnem != want_mnem {
        return Err(format!("mnemonic `{got_mnem}` != `{want_mnem}`"));
    }
    let got_ops = normalize_compare_toks(&tokenize_operands(&dec.operands_text));
    if !norm_toks_equal(want_ops, &got_ops) {
        return Err(format!(
            "operands `{}` did not match expected tokens",
            dec.operands_text
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum NormTok {
    Ident(String),
    Int(i128),
    Punct(char),
}

fn normalize_compare_toks(toks: &[AsmTok]) -> Vec<NormTok> {
    let mut out = Vec::with_capacity(toks.len());
    let mut i = 0usize;
    while i < toks.len() {
        match &toks[i] {
            AsmTok::Punct('#') | AsmTok::Punct('$') => {
                i += 1;
            }
            AsmTok::Punct('-') => {
                if let Some(AsmTok::Int(v)) = toks.get(i + 1) {
                    out.push(NormTok::Int(-*v));
                    i += 2;
                } else {
                    out.push(NormTok::Punct('-'));
                    i += 1;
                }
            }
            AsmTok::Punct('+') => {
                if let Some(AsmTok::Int(v)) = toks.get(i + 1) {
                    out.push(NormTok::Int(*v));
                    i += 2;
                } else {
                    out.push(NormTok::Punct('+'));
                    i += 1;
                }
            }
            AsmTok::Ident(s) => {
                out.push(NormTok::Ident(s.clone()));
                i += 1;
            }
            AsmTok::Int(v) => {
                out.push(NormTok::Int(*v));
                i += 1;
            }
            AsmTok::Punct(c) => {
                out.push(NormTok::Punct(*c));
                i += 1;
            }
        }
    }
    out
}

fn norm_toks_equal(a: &[NormTok], b: &[NormTok]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (x, y) in a.iter().zip(b.iter()) {
        match (x, y) {
            (NormTok::Int(va), NormTok::Int(vb)) => {
                if !i128_imm_equal(*va, *vb) {
                    return false;
                }
            }
            _ if x != y => return false,
            _ => {}
        }
    }
    true
}

fn i128_imm_equal(a: i128, b: i128) -> bool {
    if a == b {
        return true;
    }
    // Allow signed-vs-unsigned 64-bit representation equivalence (e.g. `-1` vs `0xffff_ffff_ffff_ffff`)
    // strictly when both values fit within signed/unsigned 64-bit bounds without truncation.
    let fits_64 = |v: i128| (i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(&v);
    let to_u64 = |v: i128| {
        if v < 0 { (v as i64) as u64 } else { v as u64 }
    };
    fits_64(a) && fits_64(b) && to_u64(a) == to_u64(b)
}
