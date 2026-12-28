//! Clean-room 6-rung validation ladder for declarative [`SpecModel`] ISA specifications.

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, ArchId};
use gndli_emu::{EmuExit, Emulator, PAGE_MASK, PAGE_SIZE, PagePerm};
use gndli_sleigh::{CompileConfig, CompiledIsa, PcodeOp, SpecConstructor, SpecModel};
use serde::{Deserialize, Deserializer, Serialize};

use crate::codec::{decode_hex, encode_hex};
use crate::spec_synth_report::{
    build_oracle_tiers, classify_rung6_oracle, fail_pcode, finish_spec_report,
};
pub use crate::spec_synth_report::{bump_spec_digest_guidance, contains_sleigh_include};

/// Maximum instructions executed per probe vector in Rung 6 (`100_000`).
pub const MAX_SPEC_PROBE_INSNS: u64 = 100_000;

/// Maximum probe vectors accepted by [`SpecSynthAgent::validate_spec_model`].
pub const MAX_SPEC_PROBE_VECTORS: usize = 1_024;

fn deserialize_bytes_or_hex<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<u8>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RawBytes {
        Hex(String),
        Bytes(Vec<u8>),
    }
    match RawBytes::deserialize(deserializer)? {
        RawBytes::Hex(s) => decode_hex(&s).map_err(serde::de::Error::custom),
        RawBytes::Bytes(v) => Ok(v),
    }
}

/// Single instruction test vector fed into [`SpecSynthAgent::validate_spec_model`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecProbeVector {
    /// Human-readable vector label.
    #[serde(default)]
    pub name: String,
    /// Guest load/decode address for `bytes`.
    #[serde(default = "default_probe_addr")]
    pub addr: u64,
    /// Raw encoded instruction bytes (JSON byte array or hex string).
    #[serde(deserialize_with = "deserialize_bytes_or_hex")]
    pub bytes: Vec<u8>,
    /// Optional expected decoded mnemonic (trimmed, case-insensitive).
    #[serde(default)]
    pub expected_mnemonic: Option<String>,
    /// Optional expected decoded byte length.
    #[serde(default)]
    pub expected_len: Option<u8>,
    /// Initial register values for Rung 6 Tier-0 semantic execution.
    #[serde(default)]
    pub initial_regs: BTreeMap<String, u128>,
    /// Expected post-execution register values for Rung 6 Tier-0 semantic execution.
    #[serde(default)]
    pub expected_regs: BTreeMap<String, u128>,
    /// Maximum instructions to execute on Rung 6 (defaults to `1`).
    #[serde(default = "default_probe_insns")]
    pub max_insns: u64,
}

const fn default_probe_addr() -> u64 {
    0x1000
}

const fn default_probe_insns() -> u64 {
    1
}

/// Independent-oracle verification status for Rung 6 of [`SpecValidationReport`].
///
/// A simulator executing the *same* synthesized specification it is validating can catch
/// self-consistency and regression errors (`SelfHostedBehavioral`), but cannot prove
/// semantic equivalence against real hardware or an independent assembler/disassembler.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpecOracleStatus {
    /// Expected outputs were supplied by a caller-declared independent external oracle
    /// (e.g. `objdump`, cross-compiler test probe, or hardware execution trace).
    Independent {
        /// Identifier or description of the independent external oracle.
        oracle: String,
        /// Number of semantic vectors checked against the supplied oracle expectations.
        vectors_checked: usize,
    },
    /// Self-hosted Tier-0 `gndli-emu` semantic check (`Behavioral` / self-check) only;
    /// executes the synthesized spec itself and is **not** independent verification.
    SelfHostedBehavioral {
        /// Number of semantic vectors executed under self-hosted Tier-0.
        vectors_checked: usize,
    },
    /// Independent oracle verification could not be performed.
    Unavailable {
        /// Explicit reason independent verification is unavailable.
        reason: String,
    },
}

/// Immutable base ISA constructor baseline for forward-only `frozen = true` version bumps.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenBaseSpec {
    /// When `true`, enforces strict forward-only `version > base_version` and forbids
    /// deleting, mutating, or duplicating any constructor in `base_constructors`.
    #[serde(default)]
    pub frozen: bool,
    /// Version of the frozen base specification.
    pub base_version: u32,
    /// Optional expected `spec_digest` hex of the frozen base.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_digest_hex: Option<String>,
    /// Verbatim constructors frozen in the base specification.
    #[serde(default)]
    pub base_constructors: Vec<SpecConstructor>,
}

/// Optional per-tier independent oracle declarations (`T2`–`T5`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleTierRequest {
    /// Independent `T2` decode oracle label (e.g. `"objdump"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t2_decode: Option<String>,
    /// Independent `T3` semantics oracle label (e.g. `"qemu-user"` or `"hardware"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t3_semantics: Option<String>,
    /// Independent `T4` full-system oracle label (e.g. `"qemu-system"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t4_fullsys: Option<String>,
    /// Independent `T5` query/ABI oracle label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t5_query_abi: Option<String>,
}

/// Explicit per-tier (`T2`–`T5`) independent-oracle verification report.
///
/// Any tier without a caller-supplied independent oracle (or with zero verified vectors)
/// is strictly reported as [`SpecOracleStatus::Unavailable`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleTierReport {
    /// `T2` decode differential oracle status.
    pub t2_decode: SpecOracleStatus,
    /// `T3` user-mode / instruction semantics oracle status.
    pub t3_semantics: SpecOracleStatus,
    /// `T4` full-system / privileged oracle status.
    pub t4_fullsys: SpecOracleStatus,
    /// `T5` query / ABI / overlay oracle status.
    pub t5_query_abi: SpecOracleStatus,
}

impl OracleTierReport {
    /// Return an all-`Unavailable` report citing `reason`.
    #[must_use]
    pub fn all_unavailable(reason: impl Into<String>) -> Self {
        let r = reason.into();
        Self {
            t2_decode: SpecOracleStatus::Unavailable { reason: r.clone() },
            t3_semantics: SpecOracleStatus::Unavailable { reason: r.clone() },
            t4_fullsys: SpecOracleStatus::Unavailable { reason: r.clone() },
            t5_query_abi: SpecOracleStatus::Unavailable { reason: r },
        }
    }
}

impl Default for OracleTierReport {
    fn default() -> Self {
        Self {
            t2_decode: SpecOracleStatus::Unavailable {
                reason: "no independent T2 decode oracle supplied".to_string(),
            },
            t3_semantics: SpecOracleStatus::Unavailable {
                reason: "no independent T3 semantics oracle supplied".to_string(),
            },
            t4_fullsys: SpecOracleStatus::Unavailable {
                reason: "no independent T4 full-system oracle supplied".to_string(),
            },
            t5_query_abi: SpecOracleStatus::Unavailable {
                reason: "no independent T5 query/ABI oracle supplied".to_string(),
            },
        }
    }
}

/// Verify forward-only compatibility of `candidate` against a [`FrozenBaseSpec`].
pub fn check_frozen_base_compatibility(
    base: &FrozenBaseSpec,
    candidate: &SpecModel,
) -> Result<(), String> {
    if !base.frozen {
        return Ok(());
    }
    if candidate.version <= base.base_version {
        return Err(format!(
            "frozen base requires strict forward version bump (candidate v{} <= frozen v{})",
            candidate.version, base.base_version
        ));
    }
    if let Some(ref expected) = base.base_digest_hex {
        let trimmed = expected.trim();
        if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "frozen base_digest_hex must be 64 hex chars (got `{trimmed}`)"
            ));
        }
        let reconstructed = SpecModel {
            name: candidate.name.clone(),
            version: base.base_version,
            endian: candidate.endian,
            alignment: candidate.alignment,
            spaces: candidate.spaces.clone(),
            register_groups: candidate.register_groups.clone(),
            context: candidate.context.clone(),
            tokens: candidate.tokens.clone(),
            attach_variables: candidate.attach_variables.clone(),
            attach_values: candidate.attach_values.clone(),
            attach_names: candidate.attach_names.clone(),
            user_ops: candidate.user_ops.clone(),
            constructors: base.base_constructors.clone(),
            extra_lines: candidate.extra_lines.clone(),
        };
        let rendered_base = reconstructed.render();
        let compiled_base = CompiledIsa::from_slaspec_str(
            "frozen_base.slaspec",
            &rendered_base,
            CompileConfig {
                arch: Some(ArchId::Custom(0)),
                endian_override: Some(reconstructed.endian),
                ..CompileConfig::default()
            },
        )
        .map_err(|e| format!("failed to compile frozen base spec to verify digest: {e}"))?;
        let actual = encode_hex(&compiled_base.spec_digest());
        if !actual.eq_ignore_ascii_case(trimmed) {
            return Err(format!(
                "frozen base_digest_hex mismatch (expected {trimmed}, computed {actual})"
            ));
        }
    }
    for (idx, frozen_ctor) in base.base_constructors.iter().enumerate() {
        let base_exact_count = base
            .base_constructors
            .iter()
            .filter(|c| *c == frozen_ctor)
            .count();
        let exact_count = candidate
            .constructors
            .iter()
            .filter(|c| *c == frozen_ctor)
            .count();
        if exact_count < base_exact_count {
            return Err(format!(
                "frozen base constructor[{idx}] (`{}`: `{}`) was removed or mutated",
                frozen_ctor.table.as_deref().unwrap_or("instruction"),
                frozen_ctor.display
            ));
        }
        if exact_count > base_exact_count {
            return Err(format!(
                "frozen base constructor[{idx}] (`{}`: `{}`) was duplicated ({exact_count} > {base_exact_count})",
                frozen_ctor.table.as_deref().unwrap_or("instruction"),
                frozen_ctor.display
            ));
        }
        let base_pattern_matches = base
            .base_constructors
            .iter()
            .filter(|c| c.table == frozen_ctor.table && c.pattern == frozen_ctor.pattern)
            .count();
        let pattern_matches = candidate
            .constructors
            .iter()
            .filter(|c| c.table == frozen_ctor.table && c.pattern == frozen_ctor.pattern)
            .count();
        if pattern_matches != base_pattern_matches {
            return Err(format!(
                "frozen base constructor[{idx}] pattern `{}` was duplicated/overridden",
                frozen_ctor.pattern
            ));
        }
    }
    Ok(())
}

/// Probe bundle supplied to [`SpecSynthAgent::validate_spec_model`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecSynthProbe {
    /// Optional logical language ID override.
    #[serde(default)]
    pub language_id: Option<String>,
    /// Ordered test vectors covering decode, P-Code invariants, and Tier-0 semantics.
    #[serde(default)]
    pub vectors: Vec<SpecProbeVector>,
    /// Optional identifier of the independent external oracle (e.g. `objdump` or hardware
    /// trace) that produced the probe's expected outputs. When `None`, Rung 6 is strictly
    /// labeled as a self-hosted Tier-0 `Behavioral` self-check and independent verification
    /// is reported as [`SpecOracleStatus::Unavailable`].
    #[serde(default)]
    pub external_oracle: Option<String>,
    /// Optional frozen base specification enforcing forward-only additive constructor bumps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_base: Option<FrozenBaseSpec>,
    /// Optional per-tier (`T2`–`T5`) independent oracle labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oracle_tiers: Option<OracleTierRequest>,
}

/// Outcome of a single rung (`1..=6`) in [`SpecValidationReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecRungResult {
    /// Rung number (`1..=6`).
    pub rung: u8,
    /// Short rung label.
    pub name: String,
    /// `true` if this rung succeeded without violations.
    pub passed: bool,
    /// Concise diagnostic message.
    pub detail: String,
    /// Explicit oracle classification (populated on Rung 6).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oracle_status: Option<SpecOracleStatus>,
}

/// Aggregate result of the clean-room 6-rung [`SpecModel`] validation ladder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecValidationReport {
    /// `true` iff all 6 rungs passed without errors.
    pub passed: bool,
    /// First failing rung number (`1..=6`), if any.
    pub failed_rung: Option<u8>,
    /// Lowercase hex 256-bit `spec_digest` of the compiled ISA (once Rung 2 succeeds).
    pub spec_digest_hex: Option<String>,
    /// Length in bytes of the rendered `.slaspec` text.
    pub rendered_slaspec_len: usize,
    /// Results for every executed rung in ascending order.
    pub rungs: Vec<SpecRungResult>,
    /// Explicit independent-oracle status (strictly [`SpecOracleStatus::Unavailable`]
    /// unless a non-empty `external_oracle` and at least one semantic vector passed Rung 6).
    pub independent_oracle: SpecOracleStatus,
    /// `true` iff Rung 6 completed against a caller-supplied independent external oracle
    /// with at least one passing semantic vector.
    pub independent_oracle_verified: bool,
    /// Honest note distinguishing self-hosted Tier-0 (`Behavioral` / self-check) from
    /// independent external-oracle verification.
    pub honesty_note: String,
    /// Guidance for bumping `spec_digest` on subsequent revisions.
    pub bump_spec_digest_guidance: String,
    /// Explicit per-tier (`T2`–`T5`) independent-oracle breakdown (`Unavailable` when absent).
    #[serde(default)]
    pub oracle_tiers: OracleTierReport,
}

/// Clean-room 6-rung validator for declarative [`SpecModel`] specifications.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecSynthAgent;

impl SpecSynthAgent {
    /// Validate `model` against `probe` across all 6 rungs:
    /// 1. Render `.slaspec`
    /// 2. Compile via `CompiledIsa::from_slaspec_str`
    /// 3. Decode & constructor-pattern overlap check
    /// 4. Expected mnemonic & length check
    /// 5. P-Code structural invariant check
    /// 6. Tier-0 `gndli-emu` semantic check
    #[must_use]
    pub fn validate_spec_model(model: &SpecModel, probe: &SpecSynthProbe) -> SpecValidationReport {
        let mut rungs = Vec::with_capacity(6);
        let guidance = bump_spec_digest_guidance(model, None);

        // Rung 1: render `.slaspec` (block `@include` before compiling any frozen base).
        let rendered = model.render();
        if contains_sleigh_include(&rendered) {
            rungs.push(SpecRungResult {
                oracle_status: None,
                rung: 1,
                name: "render".to_string(),
                passed: false,
                detail: "inline SpecModel may not contain `@include` directives".to_string(),
            });
            return finish_spec_report(false, Some(1), None, rendered.len(), rungs, guidance);
        }
        if let Some(ref frozen) = probe.frozen_base
            && let Err(reason) = check_frozen_base_compatibility(frozen, model)
        {
            rungs.push(SpecRungResult {
                oracle_status: None,
                rung: 1,
                name: "frozen_base".to_string(),
                passed: false,
                detail: reason,
            });
            return finish_spec_report(false, Some(1), None, rendered.len(), rungs, guidance);
        }
        if model.name.trim().is_empty() || model.alignment == 0 || model.constructors.is_empty() {
            rungs.push(SpecRungResult {
                oracle_status: None,
                rung: 1,
                name: "render".to_string(),
                passed: false,
                detail: format!(
                    "model requires non-empty name, alignment > 0 (got {}), and >= 1 constructor (got {})",
                    model.alignment,
                    model.constructors.len()
                ),
            });
            return finish_spec_report(false, Some(1), None, rendered.len(), rungs, guidance);
        }
        rungs.push(SpecRungResult {
            oracle_status: None,
            rung: 1,
            name: "render".to_string(),
            passed: true,
            detail: format!(
                "rendered {} bytes of .slaspec for `{}` v{}",
                rendered.len(),
                model.name,
                model.version
            ),
        });

        // Rung 2: compile `.slaspec`.
        let lang_id = probe
            .language_id
            .clone()
            .unwrap_or_else(|| format!("custom:{}:v{}", model.name, model.version));
        let file_name = format!("{}.slaspec", model.name.replace(['/', '\\', ' '], "_"));
        let compiled = match CompiledIsa::from_slaspec_str(
            &file_name,
            &rendered,
            CompileConfig {
                language_id: lang_id.clone(),
                arch: Some(ArchId::Custom(0)),
                endian_override: Some(model.endian),
                ..CompileConfig::default()
            },
        ) {
            Ok(isa) => Arc::new(isa),
            Err(err) => {
                rungs.push(SpecRungResult {
                    oracle_status: None,
                    rung: 2,
                    name: "compile".to_string(),
                    passed: false,
                    detail: format!("SLEIGH compilation failed: {err}"),
                });
                return finish_spec_report(false, Some(2), None, rendered.len(), rungs, guidance);
            }
        };
        let digest_hex = encode_hex(&compiled.spec_digest());
        let guidance = bump_spec_digest_guidance(model, Some(&digest_hex));
        rungs.push(SpecRungResult {
            oracle_status: None,
            rung: 2,
            name: "compile".to_string(),
            passed: true,
            detail: format!(
                "compiled `{lang_id}` (digest {}..., {} regs, {} spaces)",
                &digest_hex[..16],
                compiled.registers().len(),
                compiled.info().spaces.len()
            ),
        });

        // Rung 3: decode & duplicate-pattern overlap check.
        if probe.vectors.is_empty() {
            rungs.push(SpecRungResult {
                oracle_status: None,
                rung: 3,
                name: "decode_overlap".to_string(),
                passed: false,
                detail: "at least one probe vector is required for decode verification".to_string(),
            });
            return finish_spec_report(
                false,
                Some(3),
                Some(digest_hex),
                rendered.len(),
                rungs,
                guidance,
            );
        }
        if probe.vectors.len() > MAX_SPEC_PROBE_VECTORS {
            rungs.push(SpecRungResult {
                oracle_status: None,
                rung: 3,
                name: "decode_overlap".to_string(),
                passed: false,
                detail: format!(
                    "probe has {} vectors (maximum {MAX_SPEC_PROBE_VECTORS})",
                    probe.vectors.len()
                ),
            });
            return finish_spec_report(
                false,
                Some(3),
                Some(digest_hex),
                rendered.len(),
                rungs,
                guidance,
            );
        }
        let mut seen_patterns: gndli_core::FastSet<(String, String)> = gndli_core::new_fast_set();
        for ctor in &model.constructors {
            let tbl = ctor.table.clone().unwrap_or_default().trim().to_string();
            let pat = ctor
                .pattern
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if !seen_patterns.insert((tbl.clone(), pat.clone())) {
                rungs.push(SpecRungResult {
                    oracle_status: None,
                    rung: 3,
                    name: "decode_overlap".to_string(),
                    passed: false,
                    detail: format!(
                        "duplicate/overlapping constructor pattern `{pat}` in table `{}`",
                        if tbl.is_empty() { "instruction" } else { &tbl }
                    ),
                });
                return finish_spec_report(
                    false,
                    Some(3),
                    Some(digest_hex),
                    rendered.len(),
                    rungs,
                    guidance,
                );
            }
        }
        let default_space = compiled.info().default_space;
        let default_ctx = compiled.default_context();
        let mut decoded_vecs = Vec::with_capacity(probe.vectors.len());
        for (idx, vec) in probe.vectors.iter().enumerate() {
            if vec.bytes.is_empty() {
                rungs.push(SpecRungResult {
                    oracle_status: None,
                    rung: 3,
                    name: "decode_overlap".to_string(),
                    passed: false,
                    detail: format!("vector[{idx}] `{}` has empty bytes", vec.name),
                });
                return finish_spec_report(
                    false,
                    Some(3),
                    Some(digest_hex),
                    rendered.len(),
                    rungs,
                    guidance,
                );
            }
            let addr = Address::new(default_space, vec.addr);
            match compiled.decode(addr, &vec.bytes, default_ctx) {
                Ok(inst) => {
                    if inst.len == 0 || usize::from(inst.len) > vec.bytes.len() {
                        rungs.push(SpecRungResult {
                            oracle_status: None,
                            rung: 3,
                            name: "decode_overlap".to_string(),
                            passed: false,
                            detail: format!(
                                "vector[{idx}] `{}` decoded invalid length {} (input len {})",
                                vec.name,
                                inst.len,
                                vec.bytes.len()
                            ),
                        });
                        return finish_spec_report(
                            false,
                            Some(3),
                            Some(digest_hex),
                            rendered.len(),
                            rungs,
                            guidance,
                        );
                    }
                    decoded_vecs.push(inst);
                }
                Err(err) => {
                    rungs.push(SpecRungResult {
                        oracle_status: None,
                        rung: 3,
                        name: "decode_overlap".to_string(),
                        passed: false,
                        detail: format!("vector[{idx}] `{}` failed to decode: {err}", vec.name),
                    });
                    return finish_spec_report(
                        false,
                        Some(3),
                        Some(digest_hex),
                        rendered.len(),
                        rungs,
                        guidance,
                    );
                }
            }
        }
        rungs.push(SpecRungResult {
            oracle_status: None,
            rung: 3,
            name: "decode_overlap".to_string(),
            passed: true,
            detail: format!(
                "decoded {}/{} vectors with zero duplicate constructor patterns",
                decoded_vecs.len(),
                probe.vectors.len()
            ),
        });

        // Rung 4: expected mnemonic / length check.
        let mut checked_mnem = 0usize;
        let mut checked_len = 0usize;
        for (idx, (vec, inst)) in probe.vectors.iter().zip(&decoded_vecs).enumerate() {
            if let Some(ref exp_m) = vec.expected_mnemonic {
                checked_mnem += 1;
                if !inst.mnemonic.trim().eq_ignore_ascii_case(exp_m.trim()) {
                    rungs.push(SpecRungResult {
                        oracle_status: None,
                        rung: 4,
                        name: "mnemonic_len".to_string(),
                        passed: false,
                        detail: format!(
                            "vector[{idx}] `{}` mnemonic mismatch: expected `{exp_m}`, got `{}`",
                            vec.name, inst.mnemonic
                        ),
                    });
                    return finish_spec_report(
                        false,
                        Some(4),
                        Some(digest_hex),
                        rendered.len(),
                        rungs,
                        guidance,
                    );
                }
            }
            if let Some(exp_l) = vec.expected_len {
                checked_len += 1;
                if inst.len != exp_l {
                    rungs.push(SpecRungResult {
                        oracle_status: None,
                        rung: 4,
                        name: "mnemonic_len".to_string(),
                        passed: false,
                        detail: format!(
                            "vector[{idx}] `{}` length mismatch: expected {exp_l}, got {}",
                            vec.name, inst.len
                        ),
                    });
                    return finish_spec_report(
                        false,
                        Some(4),
                        Some(digest_hex),
                        rendered.len(),
                        rungs,
                        guidance,
                    );
                }
            }
        }
        rungs.push(SpecRungResult {
            oracle_status: None,
            rung: 4,
            name: "mnemonic_len".to_string(),
            passed: true,
            detail: format!("verified {checked_mnem} mnemonic and {checked_len} length assertions"),
        });

        // Rung 5: P-Code structural invariant check.
        let info = compiled.info();
        let mut total_ops = 0usize;
        for (idx, inst) in decoded_vecs.iter().enumerate() {
            for (op_idx, op) in inst.ops.iter().enumerate() {
                total_ops += 1;
                if let Some(out) = op.output
                    && out.size == 0
                {
                    return fail_pcode(
                        idx,
                        op_idx,
                        "zero-sized output varnode",
                        digest_hex,
                        rendered.len(),
                        rungs,
                        guidance,
                    );
                }
                for inp in &op.inputs {
                    if inp.size == 0 {
                        return fail_pcode(
                            idx,
                            op_idx,
                            "zero-sized input varnode",
                            digest_hex,
                            rendered.len(),
                            rungs,
                            guidance,
                        );
                    }
                }
                match op.op {
                    PcodeOp::Load | PcodeOp::Store => {
                        let Some(ts) = op.target_space else {
                            return fail_pcode(
                                idx,
                                op_idx,
                                "Load/Store missing explicit target_space",
                                digest_hex,
                                rendered.len(),
                                rungs,
                                guidance,
                            );
                        };
                        if info.space(ts).is_none() {
                            return fail_pcode(
                                idx,
                                op_idx,
                                "Load/Store references unknown target_space",
                                digest_hex,
                                rendered.len(),
                                rungs,
                                guidance,
                            );
                        }
                    }
                    PcodeOp::Branch | PcodeOp::CBranch => {
                        if let Some(tgt) = op.inputs.first()
                            && tgt.space == info.const_space
                        {
                            let delta = tgt.offset as i64;
                            let resolved = (op_idx as i128) + i128::from(delta);
                            if resolved < 0 || resolved > (inst.ops.len() as i128) {
                                return fail_pcode(
                                    idx,
                                    op_idx,
                                    "relative constant branch target out of bounds",
                                    digest_hex,
                                    rendered.len(),
                                    rungs,
                                    guidance,
                                );
                            }
                        }
                    }
                    PcodeOp::CallOther if op.user_op.is_none() => {
                        return fail_pcode(
                            idx,
                            op_idx,
                            "CallOther missing resolved user_op ID",
                            digest_hex,
                            rendered.len(),
                            rungs,
                            guidance,
                        );
                    }
                    _ => {}
                }
            }
        }
        rungs.push(SpecRungResult {
            oracle_status: None,
            rung: 5,
            name: "pcode_invariants".to_string(),
            passed: true,
            detail: format!(
                "checked {total_ops} P-Code ops across {} vectors",
                decoded_vecs.len()
            ),
        });

        // Rung 6: Tier-0 `gndli-emu` semantic check.
        let mut semantic_checked = 0usize;
        for (idx, vec) in probe.vectors.iter().enumerate() {
            if vec.expected_regs.is_empty() {
                continue;
            }
            semantic_checked += 1;
            let mut emu = Emulator::from_compiled_isa(Arc::clone(&compiled));
            let page_base = vec.addr & !(PAGE_MASK);
            let end_addr = vec.addr.saturating_add(vec.bytes.len() as u64);
            let page_len = ((end_addr.saturating_sub(page_base))
                .div_ceil(PAGE_SIZE as u64)
                .max(1))
            .saturating_mul(PAGE_SIZE as u64);
            if let Err(err) = emu.mmu_mut().map_range(
                Address::new(default_space, page_base),
                page_len,
                PagePerm::RWX | PagePerm::INIT,
            ) {
                rungs.push(SpecRungResult {
                    oracle_status: None,
                    rung: 6,
                    name: "emu_semantics".to_string(),
                    passed: false,
                    detail: format!("vector[{idx}] failed to map memory: {err}"),
                });
                return finish_spec_report(
                    false,
                    Some(6),
                    Some(digest_hex),
                    rendered.len(),
                    rungs,
                    guidance,
                );
            }
            if let Err(err) = emu.mmu_mut().write_bytes_raw(
                Address::new(default_space, vec.addr),
                &vec.bytes,
                true,
            ) {
                rungs.push(SpecRungResult {
                    oracle_status: None,
                    rung: 6,
                    name: "emu_semantics".to_string(),
                    passed: false,
                    detail: format!("vector[{idx}] failed to write bytes: {err}"),
                });
                return finish_spec_report(
                    false,
                    Some(6),
                    Some(digest_hex),
                    rendered.len(),
                    rungs,
                    guidance,
                );
            }
            emu.set_pc(Address::new(default_space, vec.addr));
            for (rname, &rval) in &vec.initial_regs {
                if let Err(err) = emu.set_reg(rname, rval) {
                    rungs.push(SpecRungResult {
                        oracle_status: None,
                        rung: 6,
                        name: "emu_semantics".to_string(),
                        passed: false,
                        detail: format!("vector[{idx}] set_reg({rname}) failed: {err}"),
                    });
                    return finish_spec_report(
                        false,
                        Some(6),
                        Some(digest_hex),
                        rendered.len(),
                        rungs,
                        guidance,
                    );
                }
            }
            let exit = emu.run(vec.max_insns.clamp(1, MAX_SPEC_PROBE_INSNS));
            match exit {
                EmuExit::StepLimit | EmuExit::Halted | EmuExit::Breakpoint(_) => {}
                other => {
                    rungs.push(SpecRungResult {
                        oracle_status: None,
                        rung: 6,
                        name: "emu_semantics".to_string(),
                        passed: false,
                        detail: format!("vector[{idx}] unexpected emulator exit: {other}"),
                    });
                    return finish_spec_report(
                        false,
                        Some(6),
                        Some(digest_hex),
                        rendered.len(),
                        rungs,
                        guidance,
                    );
                }
            }
            for (rname, &expected) in &vec.expected_regs {
                match emu.get_reg(rname) {
                    Ok(actual) if actual == expected => {}
                    Ok(actual) => {
                        rungs.push(SpecRungResult {
                oracle_status: None,
                            rung: 6,
                            name: "emu_semantics".to_string(),
                            passed: false,
                            detail: format!(
                                "vector[{idx}] register `{rname}` mismatch: expected 0x{expected:x}, got 0x{actual:x}"
                            ),
                        });
                        return finish_spec_report(
                            false,
                            Some(6),
                            Some(digest_hex),
                            rendered.len(),
                            rungs,
                            guidance,
                        );
                    }
                    Err(err) => {
                        rungs.push(SpecRungResult {
                            oracle_status: None,
                            rung: 6,
                            name: "emu_semantics".to_string(),
                            passed: false,
                            detail: format!("vector[{idx}] get_reg({rname}) failed: {err}"),
                        });
                        return finish_spec_report(
                            false,
                            Some(6),
                            Some(digest_hex),
                            rendered.len(),
                            rungs,
                            guidance,
                        );
                    }
                }
            }
        }
        let ext_oracle = probe
            .external_oracle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let (rung6_oracle, indep_oracle, detail, honesty_note) =
            classify_rung6_oracle(ext_oracle, semantic_checked);
        let independent_oracle_verified =
            matches!(indep_oracle, SpecOracleStatus::Independent { .. });
        let rung6 = SpecRungResult {
            rung: 6,
            name: "emu_semantics".to_string(),
            passed: true,
            detail,
            oracle_status: Some(rung6_oracle),
        };
        rungs.push(rung6);

        let decode_checked = probe
            .vectors
            .iter()
            .filter(|v| v.expected_mnemonic.is_some() || v.expected_len.is_some())
            .count();
        let oracle_tiers = build_oracle_tiers(
            probe.oracle_tiers.as_ref(),
            probe.external_oracle.as_deref(),
            decode_checked,
            semantic_checked,
        );
        SpecValidationReport {
            passed: true,
            failed_rung: None,
            spec_digest_hex: Some(digest_hex),
            rendered_slaspec_len: rendered.len(),
            rungs,
            independent_oracle: indep_oracle,
            independent_oracle_verified,
            honesty_note,
            bump_spec_digest_guidance: guidance,
            oracle_tiers,
        }
    }
}
