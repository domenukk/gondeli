// SPDX-License-Identifier: MIT OR Apache-2.0
//! Oracle-tier classification, report formatting, and SLEIGH guidance helpers for [`crate::spec_synth`].

use gndli_core::AddressSpaceKind;
use gndli_sleigh::SpecModel;

use crate::spec_synth::{
    OracleTierReport, OracleTierRequest, SpecOracleStatus, SpecRungResult, SpecValidationReport,
};

pub(crate) fn fail_pcode(
    vec_idx: usize,
    op_idx: usize,
    msg: &str,
    digest_hex: String,
    rendered_len: usize,
    mut rungs: Vec<SpecRungResult>,
    guidance: String,
) -> SpecValidationReport {
    rungs.push(SpecRungResult {
        oracle_status: None,
        rung: 5,
        name: "pcode_invariants".to_string(),
        passed: false,
        detail: format!("vector[{vec_idx}] op[{op_idx}]: {msg}"),
    });
    finish_spec_report(
        false,
        Some(5),
        Some(digest_hex),
        rendered_len,
        rungs,
        guidance,
    )
}

pub(crate) fn finish_spec_report(
    passed: bool,
    failed_rung: Option<u8>,
    spec_digest_hex: Option<String>,
    rendered_slaspec_len: usize,
    rungs: Vec<SpecRungResult>,
    bump_spec_digest_guidance: String,
) -> SpecValidationReport {
    let reason = match failed_rung {
        Some(6) => "Rung 6 self-check failed before verification could complete".to_string(),
        Some(r) => format!("validation halted at Rung {r} before Rung 6"),
        None => "no external objdump/reference oracle supplied".to_string(),
    };
    let tiers = OracleTierReport::all_unavailable(reason.clone());
    SpecValidationReport {
        passed,
        failed_rung,
        spec_digest_hex,
        rendered_slaspec_len,
        rungs,
        honesty_note: format!("Independent oracle check is Unavailable ({reason})."),
        independent_oracle: SpecOracleStatus::Unavailable { reason },
        independent_oracle_verified: false,
        bump_spec_digest_guidance,
        oracle_tiers: tiers,
    }
}

fn tier_status(tier: &str, oracle: Option<&str>, vectors_checked: usize) -> SpecOracleStatus {
    match oracle.map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) if vectors_checked > 0 => SpecOracleStatus::Independent {
            oracle: name.to_string(),
            vectors_checked,
        },
        Some(name) => SpecOracleStatus::Unavailable {
            reason: format!("independent {tier} oracle `{name}` supplied but 0 vectors checked"),
        },
        None => SpecOracleStatus::Unavailable {
            reason: format!("no independent {tier} oracle supplied"),
        },
    }
}

pub(crate) fn build_oracle_tiers(
    req: Option<&OracleTierRequest>,
    legacy_external: Option<&str>,
    decode_checked: usize,
    semantic_checked: usize,
) -> OracleTierReport {
    match req {
        Some(r) => OracleTierReport {
            t2_decode: tier_status("T2 decode", r.t2_decode.as_deref(), decode_checked),
            t3_semantics: tier_status(
                "T3 semantics",
                r.t3_semantics.as_deref().or(legacy_external),
                semantic_checked,
            ),
            t4_fullsys: tier_status_unexecuted("T4 full-system", r.t4_fullsys.as_deref()),
            t5_query_abi: tier_status_unexecuted("T5 query/ABI", r.t5_query_abi.as_deref()),
        },
        None => OracleTierReport {
            t3_semantics: tier_status("T3 semantics", legacy_external, semantic_checked),
            ..OracleTierReport::default()
        },
    }
}

fn tier_status_unexecuted(tier: &str, oracle: Option<&str>) -> SpecOracleStatus {
    match oracle.map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) => SpecOracleStatus::Unavailable {
            reason: format!(
                "unit-level SpecSynthProbe executes 0 {tier} checks (oracle `{name}` must be verified via dedicated harness)"
            ),
        },
        None => SpecOracleStatus::Unavailable {
            reason: format!("no independent {tier} oracle supplied"),
        },
    }
}

pub(crate) fn classify_rung6_oracle(
    ext_oracle: Option<&str>,
    semantic_checked: usize,
) -> (SpecOracleStatus, SpecOracleStatus, String, String) {
    match (ext_oracle, semantic_checked) {
        (Some(oracle), n @ 1..) => {
            let st = SpecOracleStatus::Independent {
                oracle: oracle.to_string(),
                vectors_checked: n,
            };
            let msg = format!(
                "checked {n} semantic vector(s) against caller-supplied independent oracle `{oracle}`"
            );
            let note = format!(
                "Rung 6 checked {n} vector(s) using external oracle `{oracle}`; Tier-0 executes the synthesized P-Code while expected outputs originate from `{oracle}`."
            );
            (st.clone(), st, msg, note)
        }
        (Some(oracle), 0) => {
            let reason = format!(
                "external oracle `{oracle}` declared, but zero semantic probe vectors with expected_regs were supplied"
            );
            let st = SpecOracleStatus::Unavailable {
                reason: reason.clone(),
            };
            let msg = format!("Unavailable: {reason}");
            let note = format!(
                "Rung 6 independent-oracle check is Unavailable ({reason}); not independently verified."
            );
            (st.clone(), st, msg, note)
        }
        (None, n @ 1..) => {
            let reason = "no external objdump/reference oracle supplied".to_string();
            let rung_st = SpecOracleStatus::SelfHostedBehavioral { vectors_checked: n };
            let indep_st = SpecOracleStatus::Unavailable {
                reason: reason.clone(),
            };
            let msg = format!(
                "self-hosted Tier-0 Behavioral self-check passed {n} vector(s); independent oracle Unavailable ({reason})"
            );
            let note = format!(
                "Rung 6 ran a self-hosted Tier-0 Behavioral self-check ({n} vector(s)) against the synthesized spec itself; independent verification is Unavailable ({reason})."
            );
            (rung_st, indep_st, msg, note)
        }
        (None, 0) => {
            let reason = "no semantic probe vectors or external objdump/reference oracle supplied"
                .to_string();
            let st = SpecOracleStatus::Unavailable {
                reason: reason.clone(),
            };
            let msg = format!("Unavailable: {reason}");
            let note = format!(
                "Rung 6 is Unavailable ({reason}); neither Behavioral self-check nor independent verification ran."
            );
            (st.clone(), st, msg, note)
        }
    }
}

/// Return `true` if `source` contains a SLEIGH `@include` preprocessor directive.
#[must_use]
pub fn contains_sleigh_include(source: &str) -> bool {
    source.split(['\n', '\r']).any(|line| {
        let trimmed = line.trim_start();
        if let Some(after_at) = trimmed.strip_prefix('@') {
            after_at
                .trim_start()
                .to_ascii_lowercase()
                .starts_with("include")
        } else {
            false
        }
    })
}

/// Produce explicit `spec_digest` bump guidance when updating a [`SpecModel`].
#[must_use]
pub fn bump_spec_digest_guidance(model: &SpecModel, digest_hex: Option<&str>) -> String {
    let next_ver = model.version.saturating_add(1);
    let has_ram = model
        .spaces
        .iter()
        .any(|s| matches!(s.kind, AddressSpaceKind::Ram | AddressSpaceKind::Other));
    let space_hint = if has_ram {
        ""
    } else {
        " Add a default `ram` space before decoding memory."
    };
    match digest_hex {
        Some(hex) => format!(
            "Increment `SpecModel::version` ({} -> {next_ver}) and/or `SystemOverlaySpec::version` \
             after any edit, then regenerate `.gisa` cache so `LiftKey::spec_digest` (currently \
             {}...) invalidates stale lifts and JIT blocks.{space_hint}",
            model.version,
            &hex[..hex.len().min(16)]
        ),
        None => format!(
            "Increment `SpecModel::version` ({} -> {next_ver}) once compilation succeeds so \
             `LiftKey::spec_digest` tracks the new revision.{space_hint}",
            model.version
        ),
    }
}
