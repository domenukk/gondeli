//! Four deterministic, clean-room autonomous agent helpers:
//! - [`LoaderAgent`]: format/packer/entropy analysis and ranked [`LoadRecipe`] synthesis.
//! - [`SpecSynthAgent`]: 6-rung clean-room `SpecModel` validation ladder.
//! - [`DeobfAgent`]: fast telemetry gate + ISA-neutral CFF unflattening.
//! - [`WavefrontScheduler`]: bottom-up Tarjan SCC call-graph scheduler with affinity batching,
//!   trivial fast-path classification, and RAII [`ClaimGuard`] leases.

use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

use gndli_core::{Address, ArchId, Confidence, Endianness, Perms, ProgramView};
use gndli_ir::{
    CffConfig, MidFunc, OptConfig, build_mid_func, compute_indirect_bps, unflatten_cff,
};
use gndli_lift::LiftedFunction;
use gndli_loader::{
    BinaryFormat, HIGH_ENTROPY_THRESHOLD, LoadOptions, LoadRecipe, PackerInfo, detect_format,
    detect_packer, detect_raw_hints, infer_raw_base, shannon_entropy,
};
use gndli_sleigh::{CompiledIsa, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;

pub use crate::spec_synth::{
    FrozenBaseSpec, OracleTierReport, OracleTierRequest, SpecOracleStatus, SpecProbeVector,
    SpecRungResult, SpecSynthAgent, SpecSynthProbe, SpecValidationReport,
    bump_spec_digest_guidance, check_frozen_base_compatibility,
};
pub use crate::wavefront::{
    ClaimGuard, DEFAULT_LEASE_TIMEOUT_SECS, DEFAULT_MAX_BATCH_BYTES, DEFAULT_MAX_BATCH_FUNCS,
    WavefrontBatch, WavefrontConfig, WavefrontItem, WavefrontScheduler,
};

/// Single ranked loading hypothesis produced by [`LoaderAgent`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoadCandidate {
    /// Ready-to-apply declarative load recipe.
    pub recipe: LoadRecipe,
    /// Confidence score in basis points (`0..=10_000`).
    pub confidence_bps: u16,
    /// Detected container or raw format.
    pub format: BinaryFormat,
    /// Human-readable evidence rationale.
    pub rationale: String,
    /// Packer / entropy classification.
    pub packer: PackerInfo,
    /// Whole-image Shannon entropy in bits per byte (`0.0..=8.0`).
    pub entropy: f64,
}

/// Ranked base-address hypothesis returned by [`LoaderAgent::infer_base_candidates`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaseFindCandidate {
    /// Architecture probed by `gndli_loader::infer_raw_base`.
    pub arch: String,
    /// Endianness probed.
    pub endian: String,
    /// Candidate virtual load address (hex).
    pub base: String,
    /// Candidate virtual load address as `u64`.
    pub base_u64: u64,
    /// Composite hash-join score.
    pub score: u64,
    /// Number of distinct pointer references matched.
    pub matched_refs: usize,
    /// Calibrated confidence in basis points (`<= 9_000`).
    pub confidence_bps: u16,
}

/// Unified auto-wiring plan synthesized by [`LoaderAgent::recommend_load_plan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoLoadPlan {
    /// Detected container or raw format.
    pub format: BinaryFormat,
    /// Detected or inferred architecture (when recognized).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<ArchId>,
    /// Detected or inferred byte order (when recognized).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endian: Option<Endianness>,
    /// Matching Ghidra SLEIGH `.ldefs` language ID, if resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language_id: Option<String>,
    /// Matching Ghidra `.cspec` compiler spec ID, if resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiler_id: Option<String>,
    /// `true` when `language_id` is backed by a precompiled `.sla` file in `sleigh_dir`.
    pub has_sla: bool,
    /// Ordered preferred `.gdt` type-archive filenames (e.g. `generic_clib_64.gdt`).
    pub preferred_archives: Vec<String>,
    /// Concrete resolved `.gdt` paths found under `type_archive_dir` or sibling `../Features`.
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(default)]
    pub resolved_archive_paths: Vec<PathBuf>,
    /// Confidence score in basis points (`0..=10_000`).
    pub confidence_bps: u16,
    /// Ready-to-apply load recipe (populated with resolved archive paths on host targets).
    pub recipe: LoadRecipe,
    /// Concise human-readable summary of how the plan was selected.
    pub rationale: String,
}

/// Deterministic loader-recipe synthesizer wrapping `gndli-loader::detect`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoaderAgent;

impl LoaderAgent {
    /// Run `gndli_loader::infer_raw_base` ($O(N)$ page-remainder hash-join) over `bytes`.
    ///
    /// When `arch` is `Some`, probes that exact `(arch, endian)` (defaulting `endian` to
    /// the architecture's default). Otherwise, for raw/unknown blobs, probes architectures
    /// surfaced by `detect_raw_hints` (or `[Thumb, Arm, Aarch64, Riscv64]` if none were
    /// hinted). Recognized container formats return an empty list unless `arch` is given.
    #[must_use]
    pub fn infer_base_candidates(
        bytes: &[u8],
        arch: Option<ArchId>,
        endian: Option<Endianness>,
    ) -> Vec<BaseFindCandidate> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut pairs: Vec<(ArchId, Endianness)> = Vec::new();
        if let Some(a) = arch {
            let e = endian.unwrap_or_else(|| a.default_endianness().unwrap_or(Endianness::Little));
            pairs.push((a, e));
        } else {
            let fmt = detect_format(bytes);
            if !matches!(fmt, BinaryFormat::Raw | BinaryFormat::Unknown) {
                return Vec::new();
            }
            for hint in detect_raw_hints(bytes) {
                let pair = (hint.arch, endian.unwrap_or(hint.endian));
                if !pairs.contains(&pair) {
                    pairs.push(pair);
                }
            }
            if pairs.is_empty() {
                let def_e = endian.unwrap_or(Endianness::Little);
                pairs.extend([
                    (ArchId::Thumb, def_e),
                    (ArchId::Arm, def_e),
                    (ArchId::Aarch64, def_e),
                    (ArchId::Riscv64, def_e),
                ]);
            }
        }

        let mut out = Vec::new();
        for (a, e) in pairs {
            for cand in infer_raw_base(bytes, a, e).into_iter().take(5) {
                out.push(BaseFindCandidate {
                    arch: a.to_string(),
                    endian: e.to_string(),
                    base: format!("0x{:x}", cand.base),
                    base_u64: cand.base,
                    score: cand.score,
                    matched_refs: cand.matched_refs,
                    confidence_bps: cand.confidence.bps(),
                });
            }
        }
        out.sort_by(|x, y| {
            y.score
                .cmp(&x.score)
                .then_with(|| y.confidence_bps.cmp(&x.confidence_bps))
                .then_with(|| x.base_u64.cmp(&y.base_u64))
                .then_with(|| x.arch.cmp(&y.arch))
        });
        out.truncate(10);
        out
    }
    /// Inspect `bytes` and return deterministically ranked [`LoadCandidate`] recipes.
    ///
    /// Container formats (`ELF`, `PE`, `Mach-O`) receive full confidence (`10_000` bps);
    /// unrecognized raw blobs return heuristic candidates derived from `detect_raw_hints`
    /// with confidence strictly capped below `10_000` bps.
    #[must_use]
    pub fn analyze_load_candidates(bytes: &[u8]) -> Vec<LoadCandidate> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let format = detect_format(bytes);
        let entropy = shannon_entropy(bytes);
        let packer = detect_packer(bytes, &[]);

        let mut out = Vec::new();
        match format {
            BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO => {
                let opts = LoadOptions {
                    format_override: Some(format),
                    ..LoadOptions::default()
                };
                let mut recipe = LoadRecipe::from_options(opts);
                recipe.label = Some(format!("container:{format}"));
                let packer_note = match &packer {
                    PackerInfo::None => String::new(),
                    PackerInfo::Upx {
                        version_hint,
                        header_offset,
                        ..
                    } => format!(
                        "; UPX packer detected (offset=0x{header_offset:x}, version={version_hint:?})"
                    ),
                    PackerInfo::HighEntropy { ratio, max_section } => {
                        format!("; high entropy {ratio:.2} bits/byte (section={max_section:?})")
                    }
                };
                out.push(LoadCandidate {
                    recipe,
                    confidence_bps: Confidence::MAX_BPS,
                    format,
                    rationale: format!(
                        "recognized {format} container magic ({} bytes, entropy={entropy:.2}){packer_note}",
                        bytes.len()
                    ),
                    packer: packer.clone(),
                    entropy,
                });
            }
            BinaryFormat::Raw | BinaryFormat::Unknown => {
                let hints = detect_raw_hints(bytes);
                for (idx, hint) in hints.into_iter().enumerate() {
                    let base = hint.base_addr.unwrap_or(0);
                    let entries = hint.entry_point.into_iter().collect::<Vec<_>>();
                    let mut recipe =
                        LoadRecipe::raw_flat(base, hint.arch, hint.endian, Perms::RWX, entries);
                    recipe.label = Some(format!("raw:{}:{}:{idx}", hint.arch, hint.endian));
                    if matches!(hint.arch, ArchId::Thumb | ArchId::Arm)
                        && let Some(ep) = hint.entry_point
                    {
                        recipe.symbols.push(("reset_handler".to_string(), ep, true));
                    }
                    let capped_bps = hint.confidence.bps().min(Confidence::MAX_BPS - 1);
                    out.push(LoadCandidate {
                        recipe,
                        confidence_bps: capped_bps,
                        format: BinaryFormat::Raw,
                        rationale: format!(
                            "{} (arch={}, endian={}, base=0x{base:x}, entropy={entropy:.2})",
                            hint.reason, hint.arch, hint.endian
                        ),
                        packer: packer.clone(),
                        entropy,
                    });
                }
            }
        }

        out.sort_by(|a, b| {
            b.confidence_bps
                .cmp(&a.confidence_bps)
                .then_with(|| a.rationale.cmp(&b.rationale))
        });
        out
    }

    /// Synthesize a complete [`AutoLoadPlan`] selecting the matching Ghidra `.sla` language ID,
    /// `.cspec` compiler ID, and preferred `.gdt` type archives for ELF, PE, Mach-O, or raw bytes.
    #[must_use]
    pub fn recommend_load_plan(
        bytes: &[u8],
        sleigh_dir: Option<&Path>,
        type_archive_dir: Option<&Path>,
    ) -> AutoLoadPlan {
        let format = detect_format(bytes);
        let candidates = Self::analyze_load_candidates(bytes);
        let (mut recipe, mut arch, mut endian, confidence_bps, mut rationale) =
            if let Some(top) = candidates.into_iter().next() {
                (
                    top.recipe.clone(),
                    top.recipe.options.arch,
                    top.recipe.options.endian,
                    top.confidence_bps,
                    top.rationale,
                )
            } else {
                (
                    LoadRecipe::from_options(LoadOptions::default()),
                    None,
                    None,
                    0u16,
                    "no recognizable container or raw-firmware signature".to_string(),
                )
            };

        if matches!(
            format,
            BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO
        ) {
            let probe_opts = LoadOptions {
                load_dwarf: false,
                load_dwarf_lines: false,
                unpack_upx: false,
                format_override: Some(format),
                ..LoadOptions::default()
            };
            if let Ok((_db, rep)) = gndli_loader::load_bytes(bytes, &probe_opts) {
                arch = Some(rep.arch);
                endian = Some(rep.endian);
                recipe.options.arch = Some(rep.arch);
                recipe.options.endian = Some(rep.endian);
            }
        }

        let mut language_id = None;
        let mut compiler_id = None;
        let mut preferred_archives = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        let mut has_sla = false;
        #[cfg(target_arch = "wasm32")]
        let has_sla = false;

        if let (Some(a), Some(e)) = (arch, endian)
            && let Ok(sel) =
                crate::session_types::resolve_language_selection(format, a, e, sleigh_dir)
        {
            language_id = Some(sel.language_id);
            compiler_id = sel.compiler_id;
            preferred_archives = sel.preferred_archives;
        }
        if matches!(
            format,
            BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO
        ) {
            preferred_archives.extend(crate::session_types::runtime_extra_archives(bytes));
        }

        #[cfg(not(target_arch = "wasm32"))]
        let resolved_archive_paths = {
            if let (Some(sd), Some(lid)) = (sleigh_dir, language_id.as_deref())
                && sd.is_dir()
            {
                let mut reg = gndli_sleigh::LanguageRegistry::new();
                if reg.scan_processors_dir(sd).is_ok() {
                    has_sla = reg.has_sla_file(lid);
                    if let Some(def) = reg.get(lid)
                        && let Some(ref cc) = compiler_id
                        && !def.compilers.iter().any(|c| c.id == *cc)
                    {
                        compiler_id = def.compilers.first().map(|c| c.id.clone());
                    }
                }
            }
            let resolved = crate::session_types::resolve_archive_paths(
                &preferred_archives,
                type_archive_dir,
                sleigh_dir,
            );
            recipe.options.type_archive_paths = resolved.clone();
            resolved
        };
        #[cfg(target_arch = "wasm32")]
        let _unused = (sleigh_dir, type_archive_dir);

        if let Some(ref lid) = language_id {
            let cc_note = compiler_id.as_deref().unwrap_or("default");
            rationale.push_str(&format!("; spec={lid} (cspec={cc_note}, sla={has_sla})"));
        }

        AutoLoadPlan {
            format,
            arch,
            endian,
            language_id,
            compiler_id,
            has_sla,
            preferred_archives,
            #[cfg(not(target_arch = "wasm32"))]
            resolved_archive_paths,
            confidence_bps,
            recipe,
            rationale,
        }
    }
}

/// Report emitted by [`DeobfAgent::probe_and_deobfuscate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeobfReport {
    /// Entry address of the probed function.
    pub func_entry: Address,
    /// Function name.
    pub func_name: String,
    /// Indirect branch/call ratio in basis points (`0..=10_000`).
    pub indirect_bps: u32,
    /// Shannon entropy of the enclosing segment in bits/byte (`0.0..=8.0`).
    pub section_entropy: f64,
    /// `true` if the fast telemetry gate flagged potential obfuscation/packing.
    pub gate_triggered: bool,
    /// Basic-block count before CFF unflattening.
    pub blocks_before: usize,
    /// Basic-block count after CFF unflattening.
    pub blocks_after: usize,
    /// CFG edge count before CFF unflattening.
    pub edges_before: usize,
    /// CFG edge count after CFF unflattening.
    pub edges_after: usize,
    /// McCabe cyclomatic complexity (`E - V + 2`, clamped `>= 1`) before unflattening.
    pub cyclomatic_before: u32,
    /// McCabe cyclomatic complexity after unflattening.
    pub cyclomatic_after: u32,
    /// Number of CFF dispatcher loops unflattened.
    pub dispatchers_unflattened: usize,
    /// Number of CFG edges rewired around dispatchers.
    pub edges_rewired: usize,
    /// Number of dead dispatcher blocks pruned.
    pub blocks_pruned: usize,
}

/// Fast telemetry-gated ISA-neutral CFF deobfuscation agent.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeobfAgent;

impl DeobfAgent {
    /// Run dynamic/structural 7-stage deobfuscation telemetry returning a strongly-typed DTO.
    pub fn probe_dyn_dto(
        session: &crate::ProjectSession,
        func_selector: Option<&str>,
        run_init_array: bool,
        eh_frame_max_stub: u64,
    ) -> Result<crate::session_gate::DeobfDynProbeDto, AgentError> {
        session.deobf_dyn_probe_dto(func_selector, run_init_array, eh_frame_max_stub, false)
    }

    /// Run dynamic/structural 7-stage deobfuscation telemetry via `ProjectSession::deobf_dyn_probe`.
    pub fn probe_dyn(
        session: &crate::ProjectSession,
        func_selector: Option<&str>,
        run_init_array: bool,
        eh_frame_max_stub: u64,
        // HYGIENE: compat wrapper removed in w13-mcp-typed
    ) -> Result<serde_json::Value, AgentError> {
        session.deobf_dyn_probe(func_selector, run_init_array, eh_frame_max_stub)
    }

    /// Run the fast telemetry gate (`BranchInd`/`CallInd` ratio + enclosing section entropy)
    /// and ISA-neutral [`unflatten_cff`] on `lifted`, returning before/after complexity metrics
    /// alongside the unflattened [`MidFunc`] so callers can cache or re-decompile it.
    pub fn probe_and_deobfuscate_with_mid(
        view: &ProgramView,
        lifted: &LiftedFunction,
        isa: &CompiledIsa,
    ) -> Result<(DeobfReport, MidFunc), AgentError> {
        let func_name = view.function_at(lifted.entry).map_or_else(
            || format!("sub_{:x}", lifted.entry.offset),
            |f| f.name.clone(),
        );
        let section_entropy = view
            .segment_at(lifted.entry)
            .map_or(0.0, |seg| shannon_entropy(&seg.bytes));

        let lifted_indirect_bps = compute_lifted_indirect_bps(lifted);
        let cfg = OptConfig {
            enable_cff: false,
            enable_egraph: false,
            verify_after_build: false,
            ..OptConfig::default()
        };
        let mut mid = build_mid_func(lifted, isa, view, &cfg)?;
        let mid_indirect_bps = compute_indirect_bps(&mid);
        let indirect_bps = lifted_indirect_bps.max(mid_indirect_bps);

        let (blocks_before, edges_before, cyclomatic_before) = mid_complexity(&mid);
        let cff_cfg = CffConfig::default();
        let has_switch = mid
            .blocks
            .values()
            .any(|b| matches!(b.term, gndli_ir::Terminator::Switch { .. }));
        let gate_triggered = indirect_bps >= cff_cfg.min_indirect_bps
            || section_entropy >= HIGH_ENTROPY_THRESHOLD
            || has_switch;

        let cff_res = unflatten_cff(&mut mid, &cff_cfg)?;
        let (blocks_after, edges_after, cyclomatic_after) = mid_complexity(&mid);

        let report = DeobfReport {
            func_entry: lifted.entry,
            func_name,
            indirect_bps,
            section_entropy,
            gate_triggered: gate_triggered || cff_res.dispatchers_unflattened > 0,
            blocks_before,
            blocks_after,
            edges_before,
            edges_after,
            cyclomatic_before,
            cyclomatic_after,
            dispatchers_unflattened: cff_res.dispatchers_unflattened,
            edges_rewired: cff_res.edges_rewired,
            blocks_pruned: cff_res.blocks_pruned,
        };
        Ok((report, mid))
    }

    /// Run the fast telemetry gate (`BranchInd`/`CallInd` ratio + enclosing section entropy)
    /// and ISA-neutral [`unflatten_cff`] on `lifted`, returning before/after complexity metrics.
    pub fn probe_and_deobfuscate(
        view: &ProgramView,
        lifted: &LiftedFunction,
        isa: &CompiledIsa,
    ) -> Result<DeobfReport, AgentError> {
        let (report, _mid) = Self::probe_and_deobfuscate_with_mid(view, lifted, isa)?;
        Ok(report)
    }
}

fn compute_lifted_indirect_bps(lifted: &LiftedFunction) -> u32 {
    let mut total_cf = 0usize;
    let mut indirect = 0usize;
    for bb in lifted.blocks.values() {
        for inst in &bb.insts {
            for op in &inst.decoded.ops {
                match op.op {
                    PcodeOp::Branch | PcodeOp::CBranch | PcodeOp::Call | PcodeOp::Return => {
                        total_cf += 1
                    }
                    PcodeOp::BranchInd | PcodeOp::CallInd => {
                        total_cf += 1;
                        indirect += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    indirect
        .saturating_mul(10_000)
        .checked_div(total_cf)
        .unwrap_or(0)
        .min(10_000) as u32
}

fn mid_complexity(mid: &MidFunc) -> (usize, usize, u32) {
    let v = mid.blocks.len();
    let e: usize = mid.blocks.values().map(|b| b.term.successors().len()).sum();
    let cc = e.saturating_sub(v).saturating_add(2).max(1) as u32;
    (v, e, cc)
}
