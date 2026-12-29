//! Live [`Emulator`] / snapshot / TTD-seeded bounded concolic symbolic execution.
//!
//! Callers in Layer 5 (`gndli-agent`, `gndli-cli`, `gndli-web`) can capture ANY
//! `MachineSnapshot`, TTD seek point, or live [`Emulator`] into a [`LiveSeedState`] without
//! adding a `gndli-system` dependency to `gndli-query` (preserving the strict crate-layer DAG).
//!
//! Supports:
//! - Concrete register & memory seeding (including sub-register aliasing in guest endianness).
//! - Symbolic register inputs and symbolic RAM byte ranges backed by [`SymMem`] with concrete
//!   fallback to `mem_slices` (strict later-slice-wins precedence) and, for
//!   [`concolic_from_emu`], the live [`gndli_emu::SoftMmu`].
//! - Automatic lifting and lowering from `seed.pc` (or execution against a caller-supplied
//!   [`MidFunc`]) with stack-slot promotion disabled so concrete stack contents remain visible.
//! - Concrete witness replay verification against a fresh cloned [`Emulator`] confirming the
//!   witness actually reaches `target`. The caller's [`Emulator`] is never mutated.

use core::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_core::{Address, ArchId, FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};
use gndli_emu::{Emulator, PAGE_SIZE};
use gndli_ir::{MidFunc, ValueId, ValueOrigin};
use gndli_sleigh::{CompiledIsa, ContextState, IsaInfo, RegisterDef};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;
use crate::smt::{SymArena, SymExprId, SymSolver};
use crate::symbex::{
    ConcolicConfig, ConcolicEngine, ConcolicReport, SeededExploreCtx, SymTarget, Witness,
};
use crate::symbex_live_io::{
    EmuMemFallback, SliceMemFallback, build_emulator_from_seed, build_program_db, endian_is_big,
    gather_emu_code_slices, insert_covered, is_fully_covered, lift_and_lower, merge_mem_slices,
    read_reg_bytes, replay_on_emulator, resolve_target_addrs,
};
use crate::symbex_mem::{MemFallback, SymMem};

/// Maximum total symbolic input bytes permitted across all [`SymbolicMemRange`]s in one run.
pub const MAX_SYMBOLIC_MEM_BYTES: usize = 4_096;

/// Default maximum contiguous code window (in bytes) copied around `pc` when lifting from an
/// [`Emulator`].
pub const DEFAULT_MAX_CODE_WINDOW: usize = 65_536;

/// Default maximum guest instructions executed during concrete replay verification of one witness.
pub const DEFAULT_MAX_REPLAY_INSNS: u64 = 10_000;

/// Maximum merged disjoint slice size eagerly mirrored into `SymMem`'s concrete byte map
/// (larger merged slices remain readable via [`MemFallback`] with zero extra `BTreeMap` entries).
const EAGER_CONCRETE_SLICE_CAP: usize = 4_096;

/// Contiguous concrete guest memory slice inside a [`LiveSeedState`] or [`LiveWitness`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LiveMemSlice {
    /// Starting guest address (including address space).
    pub addr: Address,
    /// Raw bytes in guest memory order.
    pub bytes: Vec<u8>,
}

impl LiveMemSlice {
    /// Construct a new [`LiveMemSlice`].
    #[must_use]
    pub fn new(addr: Address, bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            addr,
            bytes: bytes.into(),
        }
    }
}

/// Contiguous guest memory byte range marked symbolic during live concolic execution.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SymbolicMemRange {
    /// Starting guest address.
    pub addr: Address,
    /// Number of consecutive symbolic bytes (`0` is a no-op).
    pub len: u32,
    /// Optional human-readable prefix for generated 8-bit SMT variable names (`<label>_<i>`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl SymbolicMemRange {
    /// Create an unlabeled symbolic memory range of `len` bytes starting at `addr`.
    #[must_use]
    pub const fn new(addr: Address, len: u32) -> Self {
        Self {
            addr,
            len,
            label: None,
        }
    }

    /// Create a labeled symbolic memory range (`<label>_0`, `<label>_1`, ...).
    #[must_use]
    pub fn with_label(addr: Address, len: u32, label: impl Into<String>) -> Self {
        Self {
            addr,
            len,
            label: Some(label.into()),
        }
    }

    /// Return the deterministic SMT variable name assigned to byte `index` (`0..self.len`).
    #[must_use]
    pub fn var_name(&self, index: u32) -> String {
        if let Some(ref prefix) = self.label
            && !prefix.is_empty()
        {
            format!("{prefix}_{index}")
        } else {
            let off = self.addr.offset.wrapping_add(u64::from(index));
            format!("sym_mem_s{}_{off:x}", self.addr.space.0)
        }
    }
}

/// Portable, crate-DAG-clean execution snapshot used to seed [`ConcolicEngine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSeedState {
    /// Target architecture identifier.
    pub arch: ArchId,
    /// Starting guest program counter where lifting and symbolic execution begin.
    pub pc: Address,
    /// Optional SLEIGH decoder context state (`None` uses `isa.default_context()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ContextState>,
    /// Concrete architectural register values keyed by canonical SLEIGH register name.
    pub regs: BTreeMap<String, u128>,
    /// Concrete memory slices (code, stack, heap, globals) backing the snapshot.
    pub mem_slices: Vec<LiveMemSlice>,
    /// SLEIGH register names treated as symbolic (overriding any concrete entry in `regs`;
    /// overlapping registers such as `RAX` + `AL` are rejected).
    pub symbolic_regs: BTreeSet<String>,
    /// Contiguous RAM byte ranges treated as symbolic (overriding concrete bytes; colliding
    /// generated SMT variable names are rejected).
    pub symbolic_mem_ranges: Vec<SymbolicMemRange>,
}

impl LiveSeedState {
    /// Construct a minimal empty [`LiveSeedState`] at `(arch, pc)`.
    #[must_use]
    pub fn new(arch: ArchId, pc: Address) -> Self {
        Self {
            arch,
            pc,
            context: None,
            regs: BTreeMap::new(),
            mem_slices: Vec::new(),
            symbolic_regs: BTreeSet::new(),
            symbolic_mem_ranges: Vec::new(),
        }
    }

    /// Capture a [`LiveSeedState`] from a live [`Emulator`] without mutating it.
    ///
    /// Reads every non-overlapping canonical register of width `1..=16` bytes (covering all
    /// architectural GPRs, flags, and 128-bit vector lanes) and every requested `(addr, len)`
    /// memory range from `emu.mmu()`.
    pub fn from_emu(
        emu: &Emulator,
        mem_ranges: &[(Address, u64)],
        symbolic_regs: impl IntoIterator<Item = String>,
        symbolic_mem_ranges: Vec<SymbolicMemRange>,
    ) -> Result<Self, QueryError> {
        let info = emu.isa_info();
        let mut regs = BTreeMap::new();
        let mut covered: Vec<(u64, u64)> = Vec::new();
        for def in info.registers.all() {
            if def.size == 0 || def.size > 16 {
                continue;
            }
            let start = def.offset;
            let end = def.end_offset();
            if is_fully_covered(&covered, start, end) {
                continue;
            }
            let val = emu.get_reg(&def.name)?;
            let _prev = regs.insert(def.name.clone(), val);
            insert_covered(&mut covered, start, end);
        }

        let mut mem_slices = Vec::with_capacity(mem_ranges.len());
        for &(addr, len) in mem_ranges {
            if len == 0 {
                continue;
            }
            let len_usize = usize::try_from(len).map_err(|_err| {
                QueryError::CodecError(format!("memory slice length {len} exceeds usize"))
            })?;
            let mut buf = vec![0u8; len_usize];
            emu.mmu().read_bytes_ro(addr, &mut buf).map_err(|fault| {
                QueryError::SolverError(format!("snapshot read fault: {fault}"))
            })?;
            mem_slices.push(LiveMemSlice::new(addr, buf));
        }

        Ok(Self {
            arch: info.arch,
            pc: emu.pc(),
            context: Some(emu.context()),
            regs,
            mem_slices,
            symbolic_regs: symbolic_regs.into_iter().collect(),
            symbolic_mem_ranges,
        })
    }
}

/// Configuration controlling live/snapshot-seeded concolic execution and replay verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSymbexConfig {
    /// Underlying [`ConcolicEngine`] exploration bounds.
    pub concolic: ConcolicConfig,
    /// When `true`, replay every solved witness on a fresh [`Emulator`] to confirm `target`.
    pub verify_replay: bool,
    /// Maximum guest instructions executed per replay verification run.
    pub max_replay_insns: u64,
    /// Maximum code bytes gathered around `pc` when lifting from a live [`Emulator`].
    pub max_code_window: usize,
}

impl Default for LiveSymbexConfig {
    fn default() -> Self {
        Self {
            concolic: ConcolicConfig::default(),
            verify_replay: true,
            max_replay_insns: DEFAULT_MAX_REPLAY_INSNS,
            max_code_window: DEFAULT_MAX_CODE_WINDOW,
        }
    }
}

/// Outcome of replaying one concrete witness on a fresh cloned [`Emulator`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayVerification {
    /// `true` iff concrete execution actually reached one of the target guest addresses.
    pub verified: bool,
    /// Target address reached when `verified == true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reached_addr: Option<Address>,
    /// Final guest PC when replay stopped.
    pub final_pc: Address,
    /// Number of guest instructions retired during replay.
    pub insns_executed: u64,
    /// Human-readable exit description.
    pub exit: String,
}

/// Solved witness enriched with decoded register/memory mutations and optional replay verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveWitness {
    /// Raw symbolic witness returned by [`ConcolicEngine`].
    pub witness: Witness,
    /// Concrete register assignments extracted for `symbolic_regs` (`reg_name -> value`).
    pub reg_assignments: BTreeMap<String, u128>,
    /// Concrete byte slices extracted for `symbolic_mem_ranges` (ready to patch into guest RAM).
    pub mem_writes: Vec<LiveMemSlice>,
    /// Concrete replay verification outcome, when `config.verify_replay` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay: Option<ReplayVerification>,
}

/// Report returned by [`concolic_from_emu`] and [`concolic_from_snapshot`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveConcolicReport {
    /// Underlying [`ConcolicReport`].
    pub report: ConcolicReport,
    /// Enriched witnesses in deterministic discovery order.
    pub witnesses: Vec<LiveWitness>,
    /// Starting program counter used for exploration.
    pub entry_pc: Address,
    /// Number of Mid-IR basic blocks lifted/explored from `entry_pc`.
    pub lifted_blocks: usize,
}

impl LiveConcolicReport {
    /// Iterate over witnesses whose concrete emulator replay succeeded (`verified == true`).
    pub fn verified_witnesses(&self) -> impl Iterator<Item = &LiveWitness> {
        self.witnesses
            .iter()
            .filter(|w| w.replay.as_ref().is_some_and(|r| r.verified))
    }
}

/// Seed and run bounded concolic execution directly from a live [`Emulator`] without mutating it.
pub fn concolic_from_emu(
    emu: &Emulator,
    isa: &Arc<CompiledIsa>,
    symbolic_regs: &[&str],
    symbolic_mem_ranges: &[SymbolicMemRange],
    target: SymTarget,
    solver: &dyn SymSolver,
    config: &LiveSymbexConfig,
) -> Result<LiveConcolicReport, QueryError> {
    if emu.isa_info().arch != isa.info().arch {
        return Err(QueryError::SolverError(format!(
            "architecture mismatch: emulator is {}, isa is {}",
            emu.isa_info().arch,
            isa.info().arch
        )));
    }
    let sym_reg_set: Vec<String> = symbolic_regs.iter().map(|s| (*s).to_string()).collect();
    let merged_code = gather_emu_code_slices(emu, target, config.max_code_window.max(PAGE_SIZE))?;
    let mut seed = LiveSeedState::from_emu(emu, &[], sym_reg_set, symbolic_mem_ranges.to_vec())?;
    seed.mem_slices = merged_code;

    let db = build_program_db(isa.info(), &seed.mem_slices)?;
    let view = db.view();
    let ctx = seed.context.unwrap_or_else(|| isa.default_context());
    let (lifted, mid) = lift_and_lower(isa, &view, seed.pc, ctx)?;
    let fallback = EmuMemFallback { mmu: emu.mmu() };
    let target_addrs = resolve_target_addrs(&mid, Some(&lifted), target);

    run_live_seeded(
        LiveRunEnv {
            seed: &seed,
            merged_slices: &seed.mem_slices,
            mid: &mid,
            info: isa.info(),
            view: Some(&view),
            fallback: &fallback,
            target,
            solver,
            config,
        },
        |lw| {
            let mut fresh = Emulator::from_compiled_isa(Arc::clone(isa));
            fresh.set_config(*emu.config());
            *fresh.cpu_mut() = emu.cpu().clone();
            *fresh.mmu_mut() = emu.mmu().clone();
            replay_on_emulator(&mut fresh, lw, &target_addrs, config.max_replay_insns)
        },
    )
}

/// Seed and run bounded concolic execution from a portable [`LiveSeedState`] snapshot.
pub fn concolic_from_snapshot(
    seed: &LiveSeedState,
    isa: &Arc<CompiledIsa>,
    target: SymTarget,
    solver: &dyn SymSolver,
    config: &LiveSymbexConfig,
) -> Result<LiveConcolicReport, QueryError> {
    if seed.arch != isa.info().arch {
        return Err(QueryError::SolverError(format!(
            "architecture mismatch: seed is {}, isa is {}",
            seed.arch,
            isa.info().arch
        )));
    }
    let merged = merge_mem_slices(&seed.mem_slices)?;
    let db = build_program_db(isa.info(), &merged)?;
    let view = db.view();
    let ctx = seed.context.unwrap_or_else(|| isa.default_context());
    let (lifted, mid) = lift_and_lower(isa, &view, seed.pc, ctx)?;
    let fallback = SliceMemFallback::from_merged(&merged);
    let target_addrs = resolve_target_addrs(&mid, Some(&lifted), target);

    run_live_seeded(
        LiveRunEnv {
            seed,
            merged_slices: &merged,
            mid: &mid,
            info: isa.info(),
            view: Some(&view),
            fallback: &fallback,
            target,
            solver,
            config,
        },
        |lw| {
            let mut fresh = build_emulator_from_seed(seed, isa)?;
            replay_on_emulator(&mut fresh, lw, &target_addrs, config.max_replay_insns)
        },
    )
}

/// Seed and run bounded concolic execution from `seed` over an already-lifted [`MidFunc`] without
/// performing emulator replay verification (useful when only a [`MidFunc`] is available).
pub fn concolic_from_snapshot_func(
    seed: &LiveSeedState,
    func: &MidFunc,
    info: &IsaInfo,
    view: Option<&ProgramView>,
    target: SymTarget,
    solver: &dyn SymSolver,
    config: &ConcolicConfig,
) -> Result<LiveConcolicReport, QueryError> {
    if seed.arch != info.arch {
        return Err(QueryError::SolverError(format!(
            "architecture mismatch: seed is {}, isa is {}",
            seed.arch, info.arch
        )));
    }
    let merged = merge_mem_slices(&seed.mem_slices)?;
    let fallback = SliceMemFallback::from_merged(&merged);
    let live_cfg = LiveSymbexConfig {
        concolic: config.clone(),
        verify_replay: false,
        ..LiveSymbexConfig::default()
    };
    run_live_seeded(
        LiveRunEnv {
            seed,
            merged_slices: &merged,
            mid: func,
            info,
            view,
            fallback: &fallback,
            target,
            solver,
            config: &live_cfg,
        },
        |_lw| {
            Ok(ReplayVerification {
                verified: false,
                reached_addr: None,
                final_pc: seed.pc,
                insns_executed: 0,
                exit: "replay disabled".to_string(),
            })
        },
    )
}

struct SeedBindings {
    env: BTreeMap<ValueId, SymExprId>,
    mem: SymMem,
    reg_bytes: FastMap<u64, u8>,
    big_endian: bool,
    sym_regs: Vec<(String, String, u64, u32)>,
    sym_ranges: Vec<SymbolicMemRange>,
}

struct LiveRunEnv<'a> {
    seed: &'a LiveSeedState,
    merged_slices: &'a [LiveMemSlice],
    mid: &'a MidFunc,
    info: &'a IsaInfo,
    view: Option<&'a ProgramView>,
    fallback: &'a dyn MemFallback,
    target: SymTarget,
    solver: &'a dyn SymSolver,
    config: &'a LiveSymbexConfig,
}

fn run_live_seeded<R>(
    env: LiveRunEnv<'_>,
    mut replay_fn: R,
) -> Result<LiveConcolicReport, QueryError>
where
    R: FnMut(&LiveWitness) -> Result<ReplayVerification, QueryError>,
{
    let LiveRunEnv {
        seed,
        merged_slices,
        mid,
        info,
        view,
        fallback,
        target,
        solver,
        config,
    } = env;
    let mut arena = SymArena::new(config.concolic.max_expr_nodes);
    let bindings = build_seed_bindings(seed, merged_slices, mid, info, &mut arena)?;
    let callees = BTreeMap::new();
    let ctx = SeededExploreCtx {
        view,
        mem_fallback: Some(fallback),
        callees: &callees,
        init_env: Some(bindings.env),
        init_mem: Some(bindings.mem),
    };
    let engine = ConcolicEngine::new(config.concolic.clone());
    let report = engine.explore_seeded(mid, ctx, &mut arena, target, solver)?;

    let mut witnesses = Vec::with_capacity(report.witnesses.len());
    for w in &report.witnesses {
        let mut reg_assignments = BTreeMap::new();
        for (reg_name, var_name, offset, size) in &bindings.sym_regs {
            let val = w.model.get(var_name).copied().unwrap_or_else(|| {
                read_reg_bytes(&bindings.reg_bytes, *offset, *size, bindings.big_endian)
            });
            let _prev = reg_assignments.insert(reg_name.clone(), val);
        }
        let mut mem_writes = Vec::with_capacity(bindings.sym_ranges.len());
        for range in &bindings.sym_ranges {
            if range.len == 0 {
                continue;
            }
            let mut bytes = Vec::with_capacity(range.len as usize);
            for i in 0..range.len {
                let vname = range.var_name(i);
                let byte = w
                    .model
                    .get(&vname)
                    .map(|&v| (v & 0xff) as u8)
                    .or_else(|| {
                        fallback.read_u8(Address::new(
                            range.addr.space,
                            range.addr.offset + u64::from(i),
                        ))
                    })
                    .unwrap_or(0);
                bytes.push(byte);
            }
            mem_writes.push(LiveMemSlice::new(range.addr, bytes));
        }
        let mut lw = LiveWitness {
            witness: w.clone(),
            reg_assignments,
            mem_writes,
            replay: None,
        };
        if config.verify_replay {
            lw.replay = Some(replay_fn(&lw)?);
        }
        witnesses.push(lw);
    }

    Ok(LiveConcolicReport {
        report,
        witnesses,
        entry_pc: seed.pc,
        lifted_blocks: mid.blocks.len(),
    })
}

fn build_seed_bindings(
    seed: &LiveSeedState,
    merged_slices: &[LiveMemSlice],
    mid: &MidFunc,
    info: &IsaInfo,
    arena: &mut SymArena,
) -> Result<SeedBindings, QueryError> {
    let big_endian = endian_is_big(info.endian);
    let mut concrete_entries: Vec<(&RegisterDef, &str, u128)> = Vec::with_capacity(seed.regs.len());
    for (name, &val) in &seed.regs {
        let def = info
            .registers
            .by_name(name)
            .ok_or_else(|| QueryError::SolverError(format!("unknown register `{name}` in seed")))?;
        if def.size == 0 || def.size > 16 {
            return Err(QueryError::SolverError(format!(
                "register `{name}` width {} bytes is outside supported 1..=16 range",
                def.size
            )));
        }
        concrete_entries.push((def, name.as_str(), val));
    }
    concrete_entries.sort_by_key(|&(def, name, _)| (Reverse(def.size), def.offset, name));

    let mut reg_bytes: FastMap<u64, u8> = new_fast_map();
    for (def, _name, val) in concrete_entries {
        let size = def.size as usize;
        for i in 0..size {
            let shift_byte = if big_endian { size - 1 - i } else { i };
            let byte = ((val >> (shift_byte * 8)) & 0xff) as u8;
            let _prev = reg_bytes.insert(def.offset.wrapping_add(i as u64), byte);
        }
    }

    let mut sym_defs: Vec<(&RegisterDef, &str)> = Vec::with_capacity(seed.symbolic_regs.len());
    for name in &seed.symbolic_regs {
        let def = info.registers.by_name(name).ok_or_else(|| {
            QueryError::SolverError(format!("unknown symbolic register `{name}`"))
        })?;
        if def.size == 0 || def.size > 16 {
            return Err(QueryError::SolverError(format!(
                "symbolic register `{name}` width {} bytes is outside supported 1..=16 range",
                def.size
            )));
        }
        sym_defs.push((def, name.as_str()));
    }
    sym_defs.sort_by_key(|&(def, name)| (Reverse(def.size), def.offset, name));

    let mut used_vars: FastSet<String> = new_fast_set();
    let mut exact_sym_regs: FastMap<(u64, u32), SymExprId> = new_fast_map();
    let mut sym_reg_bytes: FastMap<u64, SymExprId> = new_fast_map();
    let mut sym_reg_owner: FastMap<u64, &str> = new_fast_map();
    let mut sym_regs: Vec<(String, String, u64, u32)> = Vec::with_capacity(sym_defs.len());
    for (def, name) in sym_defs {
        for i in 0..def.size {
            let off = def.offset.wrapping_add(u64::from(i));
            if let Some(&prev) = sym_reg_owner.get(&off) {
                return Err(QueryError::SolverError(format!(
                    "overlapping symbolic registers `{prev}` and `{name}`"
                )));
            }
            let _prev = sym_reg_owner.insert(off, name);
        }
        let bits = (def.size * 8) as u16;
        let var_name = format!("reg_{name}");
        if !used_vars.insert(var_name.clone()) {
            return Err(QueryError::SolverError(format!(
                "duplicate symbolic variable name `{var_name}`"
            )));
        }
        let var = arena.var(var_name.clone(), bits)?;
        let _prev = exact_sym_regs.insert((def.offset, def.size), var);
        for i in 0..def.size {
            let lo_bit = if big_endian {
                (def.size - 1 - i) * 8
            } else {
                i * 8
            };
            let byte_expr = arena.extract(lo_bit as u16, 8, var)?;
            let _prev = sym_reg_bytes.insert(def.offset.wrapping_add(u64::from(i)), byte_expr);
        }
        sym_regs.push((name.to_string(), var_name, def.offset, def.size));
    }

    let mut env = BTreeMap::new();
    for (idx, vinfo) in mid.values.iter().enumerate() {
        let vn = match (vinfo.origin, vinfo.source) {
            (ValueOrigin::Param(_), Some(src)) if src.space == info.register_space => src,
            (ValueOrigin::LiveIn(src), _) if src.space == info.register_space => src,
            _ => continue,
        };
        if vn.size == 0 || vn.size > 16 {
            continue;
        }
        let vid = ValueId(idx as u32);
        if let Some(&exact) = exact_sym_regs.get(&(vn.offset, vn.size)) {
            let _prev = env.insert(vid, arena.zext(vinfo.bits, exact)?);
            continue;
        }
        let touches_sym =
            (0..vn.size).any(|i| sym_reg_bytes.contains_key(&(vn.offset + u64::from(i))));
        let all_concrete =
            (0..vn.size).all(|i| reg_bytes.contains_key(&(vn.offset + u64::from(i))));
        if touches_sym {
            let mut acc: Option<SymExprId> = None;
            for i in 0..vn.size {
                let byte_pos = if big_endian { i } else { vn.size - 1 - i };
                let off = vn.offset.wrapping_add(u64::from(byte_pos));
                let byte_expr = if let Some(&sb) = sym_reg_bytes.get(&off) {
                    sb
                } else if let Some(&cb) = reg_bytes.get(&off) {
                    arena.bv_const(8, u128::from(cb))?
                } else {
                    arena.var(format!("livein_reg_{off:x}"), 8)?
                };
                acc = Some(match acc {
                    None => byte_expr,
                    Some(hi) => arena.concat(hi, byte_expr)?,
                });
            }
            if let Some(expr) = acc {
                let _prev = env.insert(vid, arena.zext(vinfo.bits, expr)?);
            }
        } else if all_concrete {
            let val = read_reg_bytes(&reg_bytes, vn.offset, vn.size, big_endian);
            let _prev = env.insert(vid, arena.bv_const(vinfo.bits, val)?);
        }
    }

    let mut mem = SymMem::new(big_endian);
    // `merged_slices` are already strictly disjoint with later-slice-wins precedence, so mirroring
    // small merged slices into `SymMem::concrete` can never diverge from `view` or `fallback`.
    for slice in merged_slices {
        if slice.bytes.len() <= EAGER_CONCRETE_SLICE_CAP {
            mem.write_concrete(slice.addr, &slice.bytes);
        }
    }

    let mut sym_ranges = seed.symbolic_mem_ranges.clone();
    sym_ranges.sort();
    let mut total_sym_bytes = 0usize;
    for range in &sym_ranges {
        let len_usize = range.len as usize;
        total_sym_bytes = total_sym_bytes.saturating_add(len_usize);
        if total_sym_bytes > MAX_SYMBOLIC_MEM_BYTES {
            return Err(QueryError::BudgetExhausted {
                kind: "symbolic_mem_bytes".to_string(),
                limit: MAX_SYMBOLIC_MEM_BYTES,
            });
        }
        let _end = range
            .addr
            .offset
            .checked_add(u64::from(range.len))
            .ok_or_else(|| {
                QueryError::SolverError(format!(
                    "symbolic memory range {} + {} overflows u64",
                    range.addr, range.len
                ))
            })?;
        for i in 0..range.len {
            let vname = range.var_name(i);
            if !used_vars.insert(vname.clone()) {
                return Err(QueryError::SolverError(format!(
                    "duplicate symbolic variable name `{vname}`"
                )));
            }
            let var = arena.var(vname, 8)?;
            mem.store(
                arena,
                range.addr.space,
                range.addr.offset + u64::from(i),
                1,
                var,
            )?;
        }
    }

    Ok(SeedBindings {
        env,
        mem,
        reg_bytes,
        big_endian,
        sym_regs,
        sym_ranges,
    })
}
