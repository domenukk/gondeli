//! Emulator execution driver, CmpLog/`getenv` feedback loop, and ISA-neutral single-instruction
//! arithmetic overflow inspection supporting [`crate::promote`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, AddressSpaceId, Endianness, FastMap, FastSet, ProgramView, Varnode, new_fast_map,
    new_fast_set,
};
use gndli_emu::{AsanLite, EmuExit, Emulator, EmulatorConfig, PagePerm, SanitizerConfig};
use gndli_ir::{BinaryOp, CallTarget, EffectOp, ExprId, MidFunc, PureExpr, Terminator, mask_u128};
use gndli_sleigh::{CompiledIsa, PcodeOp};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::cwe::Finding;
use crate::error::QueryError;
use crate::facts::normalize_callee_name;
use crate::plt_stubs::{ASAN_HEAP_BASE, ASAN_HEAP_SIZE, OverflowEvent, PltStubHandler, StubAbi};
use crate::smt::{SolverResult, SymArena, SymBinaryOp, SymSolver};
use crate::symbex::Witness;

/// Guest memory layout constants (all `< 2 GiB` so 32-bit and 64-bit ISAs share one map).
const STACK_BASE: u64 = 0x4000_0000;
const STACK_SIZE: u64 = 0x0002_0000;
const STACK_TOP: u64 = STACK_BASE + 0x0001_f000;
const INPUT_BASE: u64 = 0x5000_0000;
const INPUT_SIZE: u64 = 0x0001_0000;
const TLS_BASE: u64 = 0x5900_0000;
pub(crate) const RET_SENTINEL: u64 = 0x7fff_0000;

/// Maximum breakpoint stops handled inside a single emulated probe run.
const MAX_BREAKPOINT_STOPS: usize = 4_096;
/// Maximum `CWE-190` arithmetic overflow breakpoints attached for one finding.
const MAX_ARITH_BPS: usize = 16;

/// Configuration controlling bounded `F1 -> F3` CWE promotion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotionConfig {
    /// Instruction cap per concrete emulated probe (default `100_000`).
    pub max_insns: u64,
    /// Maximum distinct candidate probes executed per finding (default `24`).
    pub max_probes_per_finding: usize,
    /// Maximum CmpLog/`getenv` feedback refinement rounds per probe (default `6`).
    pub max_feedback_rounds: usize,
    /// Per-query SMT solver timeout in milliseconds (default `500`).
    pub solver_timeout_ms: u64,
    /// Base deterministic virtual environment for `getenv` (never reads `std::env`).
    pub env: BTreeMap<String, String>,
    /// Run bounded `ConcolicEngine` before probing to collect `F2` witnesses (default `true`).
    pub enable_concolic: bool,
    /// Enable `AsanLite` redzones and quarantine heap allocator (default `true`).
    pub enable_asan: bool,
    /// Bounded inter-procedural call-inlining depth for `ConcolicEngine` (default `2`).
    pub max_call_depth: usize,
}

impl Default for PromotionConfig {
    fn default() -> Self {
        Self {
            max_insns: 100_000,
            max_probes_per_finding: 24,
            max_feedback_rounds: 6,
            solver_timeout_ms: 500,
            env: BTreeMap::new(),
            enable_concolic: true,
            enable_asan: true,
            max_call_depth: 2,
        }
    }
}

/// Result returned for one [`Finding`] processed by [`crate::promote::promote_cwe_findings`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotionResult {
    /// Updated finding (`F1`, `F2`, or `F3` with concrete evidence appended).
    pub finding: Finding,
    /// Concrete witness input (`Some` when promoted to `F2` or `F3`).
    pub witness: Option<Witness>,
    /// Exact [`crate::promote::SinkOracle`] trigger explanation (`Some` iff promoted to `F3`).
    pub oracle_reason: Option<String>,
    /// Total concrete emulator probe runs executed for this finding.
    pub probes_run: usize,
    /// PLT call events observed during the winning (or final) probe.
    pub trace_events: usize,
    /// Deterministic virtual environment active on the winning probe.
    pub env_used: BTreeMap<String, String>,
    /// `argv` vector active on the winning probe (empty for direct ABI calls).
    pub argv_used: Vec<String>,
}

/// Return `true` if `fmt` contains a real `printf` conversion specifier (ignoring `%%`).
#[must_use]
pub fn contains_format_specifier(fmt: &str) -> bool {
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            if bytes[i] == b'%' {
                i += 1;
                continue;
            }
            if bytes[i].is_ascii_alphanumeric()
                || matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'.' | b'*' | b'$')
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Return `true` if `cmd` contains shell metacharacters capable of command injection.
#[must_use]
pub fn contains_shell_metachar(cmd: &str) -> bool {
    cmd.contains("$(")
        || cmd
            .bytes()
            .any(|b| matches!(b, b';' | b'|' | b'&' | b'`' | b'\n' | b'\r'))
}

pub(crate) fn truncate_preview(s: &str, max: usize) -> String {
    let mut out: String = s.chars().take(max).collect();
    if s.chars().count() > max {
        out.push_str("...");
    }
    out
}

/// One synthetic argument value passed into a probed function call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeArg {
    /// Immediate integer value.
    Int(u64),
    /// Pointer to a RW buffer populated with `bytes` (and optionally marked tainted).
    Bytes {
        /// Raw bytes written to the guest synthetic input region.
        bytes: Vec<u8>,
        /// Whether the allocated range is tagged as attacker-controlled taint.
        tainted: bool,
    },
}

/// Complete concrete input specification for one probe execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeInput {
    /// Direct ABI call with explicit positional arguments.
    Direct {
        /// Positional ABI arguments.
        args: Vec<ProbeArg>,
        /// Deterministic virtual environment (`getenv`).
        env: BTreeMap<String, String>,
    },
    /// `main(argc, argv)`-style call with a synthetic NUL-terminated `argv` vector.
    Argv {
        /// `argv[0..]` strings (`argv[1..]` are marked tainted unless empty).
        argv: Vec<String>,
        /// Deterministic virtual environment (`getenv`).
        env: BTreeMap<String, String>,
    },
}

/// Outcome of executing one concrete [`ProbeInput`].
#[derive(Clone, Debug)]
pub struct ProbeOutcome {
    /// Final emulator exit reason.
    pub exit: EmuExit,
    /// Optional oracle trigger explanation (`Some` => concrete `F3` confirmation).
    pub oracle_reason: Option<String>,
    /// Number of PLT stub events recorded.
    pub trace_events: usize,
    /// Resolved concrete integer/string parameter map for `Witness`.
    pub model: BTreeMap<String, u128>,
    /// Virtual environment actually used on the final probe execution.
    pub env_used: BTreeMap<String, String>,
    /// `argv` strings used (empty for `Direct` probes).
    pub argv_used: Vec<String>,
}

/// Raw single-run result returned by [`ProbeHarness::run_once`].
pub(crate) type RunOnceOutput = (
    EmuExit,
    BTreeMap<String, u128>,
    Vec<String>,
    BTreeMap<String, String>,
);

/// Reusable base emulator + PLT stub handler state for probing one loaded binary.
pub(crate) struct ProbeHarness {
    pub(crate) emu: Emulator,
    pub(crate) stubs: PltStubHandler,
    base_snap: gndli_emu::EmuSnapshot,
    enable_asan: bool,
}

impl ProbeHarness {
    pub(crate) fn new(
        view: &ProgramView,
        isa: &CompiledIsa,
        enable_asan: bool,
    ) -> Result<Self, QueryError> {
        let mut emu = Emulator::from_compiled_isa(Arc::new(isa.clone()));
        let ecfg = EmulatorConfig {
            sanitizers: SanitizerConfig {
                asan_heap: enable_asan,
                ..SanitizerConfig::default()
            },
            ..EmulatorConfig::default()
        };
        emu.set_config(ecfg);
        emu.mmu_mut()
            .load_from_program_view(view)
            .map_err(|f| QueryError::VerifyError(format!("load segments: {f}")))?;

        let space = isa.info().default_space;
        // Map stack, synthetic input scratch, dummy TLS page (stack-canary reads), and sentinel.
        emu.mmu_mut()
            .map_range(
                Address::new(space, STACK_BASE),
                STACK_SIZE,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|f| QueryError::VerifyError(format!("map stack: {f}")))?;
        emu.mmu_mut()
            .map_range(
                Address::new(space, INPUT_BASE),
                INPUT_SIZE,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|f| QueryError::VerifyError(format!("map input: {f}")))?;
        emu.mmu_mut()
            .map_range(
                Address::new(space, TLS_BASE),
                0x1000,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|f| QueryError::VerifyError(format!("map tls: {f}")))?;
        emu.cpu_mut().seg_bases.fs_base = TLS_BASE;
        emu.cpu_mut().seg_bases.gs_base = TLS_BASE;
        emu.cpu_mut().seg_bases.tpidr_el0 = TLS_BASE;
        emu.cpu_mut().seg_bases.tpidruro = TLS_BASE;
        if let Some(fs_vn) = isa.info().registers.varnode_by_name("FS_OFFSET") {
            let _w = emu.cpu_mut().write_varnode(
                fs_vn,
                &gndli_emu::Value::from_u128(
                    u128::from(TLS_BASE),
                    gndli_emu::validate_width(fs_vn.size as usize)?,
                ),
            );
        }

        let sentinel = Address::new(space, RET_SENTINEL);
        emu.mmu_mut()
            .map_range(sentinel, 0x1000, PagePerm::RX | PagePerm::INIT)
            .map_err(|f| QueryError::VerifyError(format!("map sentinel: {f}")))?;
        emu.add_breakpoint(sentinel);

        let mut stubs = PltStubHandler::new(isa);
        stubs.install(&mut emu, view)?;
        let _wn = emu
            .mmu_mut()
            .write_bytes_raw(sentinel, stubs.abi().nop_bytes(), true);

        let base_snap = emu.snapshot();
        Ok(Self {
            emu,
            stubs,
            base_snap,
            enable_asan,
        })
    }

    pub(crate) fn run_once(
        &mut self,
        entry: Address,
        slot_spans: &BTreeMap<i64, u64>,
        arith_bps: &BTreeSet<Address>,
        input: &ProbeInput,
        max_insns: u64,
    ) -> Result<RunOnceOutput, QueryError> {
        self.emu.restore(&self.base_snap);
        let space = self.stubs.abi().default_space;
        if self.enable_asan {
            self.emu.set_asan(Some(AsanLite::new(
                space,
                ASAN_HEAP_BASE,
                ASAN_HEAP_SIZE,
                16,
                256,
            )));
        } else {
            self.emu.set_asan(None);
        }
        self.stubs.reset_run();

        let entry_sp = self
            .stubs
            .abi()
            .setup_call(&mut self.emu, entry, STACK_TOP, RET_SENTINEL)
            .map_err(|e| QueryError::VerifyError(format!("setup_call: {e}")))?;
        self.stubs.set_frame_bounds(entry_sp, slot_spans.clone());

        let mut model = BTreeMap::new();
        let mut cursor = INPUT_BASE;
        let (argv_used, env_used) = match input {
            ProbeInput::Direct { args, env } => {
                self.stubs.set_env(env.clone());
                let abi = self.stubs.abi().clone();
                for (idx, arg) in args.iter().enumerate() {
                    let val = match arg {
                        ProbeArg::Int(v) => *v,
                        ProbeArg::Bytes { bytes, tainted } => {
                            let ptr = cursor;
                            let step = (bytes.len().max(1) as u64).next_multiple_of(16);
                            if ptr.saturating_add(step) <= INPUT_BASE + INPUT_SIZE {
                                let _w = self.emu.mmu_mut().write_bytes_raw(
                                    Address::new(space, ptr),
                                    bytes,
                                    true,
                                );
                                if *tainted {
                                    self.stubs.trace_mut().mark_tainted(ptr, bytes.len() as u64);
                                }
                                cursor = ptr.saturating_add(step);
                                ptr
                            } else {
                                0
                            }
                        }
                    };
                    abi.write_arg(&mut self.emu, idx, val);
                    model.insert(format!("param_{idx}"), u128::from(val));
                }
                (Vec::new(), env.clone())
            }
            ProbeInput::Argv { argv, env } => {
                self.stubs.set_env(env.clone());
                let abi = self.stubs.abi().clone();
                let mut ptrs = Vec::with_capacity(argv.len() + 1);
                for (idx, s) in argv.iter().enumerate() {
                    let mut bytes = s.as_bytes().to_vec();
                    bytes.truncate(4_095);
                    bytes.push(0);
                    let ptr = cursor;
                    let step = (bytes.len() as u64).next_multiple_of(16);
                    if ptr.saturating_add(step) > INPUT_BASE + INPUT_SIZE {
                        ptrs.push(0);
                        continue;
                    }
                    let _w =
                        self.emu
                            .mmu_mut()
                            .write_bytes_raw(Address::new(space, ptr), &bytes, true);
                    if idx > 0 {
                        self.stubs.trace_mut().mark_tainted(ptr, bytes.len() as u64);
                    }
                    cursor = ptr.saturating_add(step);
                    ptrs.push(ptr);
                }
                ptrs.push(0);
                let argv_ptr = cursor;
                for (i, p) in ptrs.iter().enumerate() {
                    let slot_addr =
                        Address::new(space, argv_ptr + (i as u64) * u64::from(abi.ptr_bytes));
                    let _w = abi.write_ptr(&mut self.emu, slot_addr, *p);
                }
                abi.write_arg(&mut self.emu, 0, argv.len() as u64);
                abi.write_arg(&mut self.emu, 1, argv_ptr);
                model.insert("argc".to_string(), argv.len() as u128);
                model.insert("argv".to_string(), u128::from(argv_ptr));
                (argv.clone(), env.clone())
            }
        };

        let mut added_bps = Vec::new();
        for &bp in arith_bps {
            if !self.emu.has_breakpoint(bp) {
                self.emu.add_breakpoint(bp);
                added_bps.push(bp);
            }
        }

        let sentinel = Address::new(space, RET_SENTINEL);
        let mut remaining = max_insns;
        let mut stops = 0usize;
        let mut last_exit = EmuExit::StepLimit;
        while remaining > 0 && stops < MAX_BREAKPOINT_STOPS {
            stops += 1;
            let before = self.emu.icount();
            let exit = self.emu.run(remaining);
            let used = self.emu.icount().saturating_sub(before);
            remaining = remaining.saturating_sub(used);
            match exit {
                EmuExit::Breakpoint(bp) if bp == sentinel => {
                    last_exit = EmuExit::Halted;
                    break;
                }
                EmuExit::Breakpoint(bp) if arith_bps.contains(&bp) => {
                    if let Some(ev) = inspect_arith_overflow(&mut self.emu, self.stubs.abi(), bp)
                        && self.stubs.trace().overflows.len() < 64
                    {
                        self.stubs.trace_mut().overflows.push(ev);
                    }
                    // Step over the single instruction (Emulator set `ignore_bp_once = true`).
                }
                EmuExit::Breakpoint(bp) => match self.stubs.handle_breakpoint(&mut self.emu, bp) {
                    Ok(true) => {}
                    Ok(false) => {
                        last_exit = EmuExit::Breakpoint(bp);
                        break;
                    }
                    Err(EmuExit::SanitizerTrap { kind, addr, detail }) => {
                        self.stubs.trace_mut().sanitizer_trap =
                            Some((kind, addr.offset, detail.clone()));
                        last_exit = EmuExit::SanitizerTrap { kind, addr, detail };
                        break;
                    }
                    Err(other) => {
                        last_exit = other;
                        break;
                    }
                },
                EmuExit::SanitizerTrap { kind, addr, detail } => {
                    self.stubs.trace_mut().sanitizer_trap =
                        Some((kind, addr.offset, detail.clone()));
                    last_exit = EmuExit::SanitizerTrap { kind, addr, detail };
                    break;
                }
                other => {
                    last_exit = other;
                    break;
                }
            }
        }

        for bp in added_bps {
            let _rm = self.emu.remove_breakpoint(bp);
        }
        Ok((last_exit, model, argv_used, env_used))
    }
}

/// Infer conservative `(stack_offset -> span_bytes)` hints from `func.slots`.
#[must_use]
pub(crate) fn infer_slot_spans(func: &MidFunc) -> BTreeMap<i64, u64> {
    let mut out = BTreeMap::new();
    for slot in &func.slots {
        if slot.stack_offset >= 0 {
            continue;
        }
        if !slot.escaped && slot.size > 0 {
            out.insert(slot.stack_offset, u64::from(slot.size));
            continue;
        }
        // For escaped array buffers, `SlotInfo.size` may be the scalar element width (e.g. 1).
        // Estimate the contiguous frame span up to the next higher non-escaped slot or 0.
        let next = func
            .slots
            .iter()
            .filter(|s| !s.escaped && s.stack_offset > slot.stack_offset)
            .map(|s| s.stack_offset)
            .min()
            .unwrap_or(0);
        if let Some(diff) = next.checked_sub(slot.stack_offset)
            && (4..=65_536).contains(&diff)
        {
            out.insert(slot.stack_offset, diff as u64);
        }
    }
    out
}

/// Collect candidate arithmetic-overflow instruction addresses inside `func` for `CWE-190`.
#[must_use]
pub(crate) fn collect_arith_bps(func: &MidFunc, site_addr: Address) -> BTreeSet<Address> {
    let mut bps = BTreeSet::new();
    if site_addr.offset != 0 {
        bps.insert(site_addr);
    }
    for (idx, eff) in func.effects.iter().enumerate() {
        if bps.len() >= MAX_ARITH_BPS {
            break;
        }
        let Some(origin) = func.origin_addrs.get(idx).copied().flatten() else {
            continue;
        };
        if let EffectOp::Assign { expr, .. } = eff
            && expr_has_nonconst_mul(func, *expr)
        {
            bps.insert(origin);
        }
    }
    bps
}

fn expr_has_nonconst_mul(func: &MidFunc, root: ExprId) -> bool {
    let mut stack = vec![root];
    let mut steps = 0usize;
    while let Some(id) = stack.pop() {
        steps += 1;
        if steps > 32 {
            break;
        }
        let Some(expr) = func.exprs.get(id.index()) else {
            continue;
        };
        if let PureExpr::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
            ..
        } = expr
        {
            let l_const = matches!(func.exprs.get(lhs.index()), Some(PureExpr::Const { .. }));
            let r_const = matches!(func.exprs.get(rhs.index()), Some(PureExpr::Const { .. }));
            if !l_const && !r_const {
                return true;
            }
        }
        expr.for_each_child(|c| stack.push(c));
    }
    false
}

/// Evaluate the single guest instruction at `addr` (without mutating `emu`) and return an
/// [`OverflowEvent`] if an `IntMult`/`IntAdd`/`IntLeft` wraps past its result bit-width.
fn inspect_arith_overflow(
    emu: &mut Emulator,
    abi: &StubAbi,
    addr: Address,
) -> Option<OverflowEvent> {
    let decoded = match emu.decode_at(addr, emu.context()) {
        Ok(d) => d,
        Err(_err) => return None,
    };
    let mn = decoded.mnemonic.to_ascii_uppercase();
    let skip_add = matches!(
        mn.as_str(),
        "PUSH" | "POP" | "CALL" | "RET" | "LEA" | "ENTER" | "LEAVE" | "SUB" | "CMP" | "TEST"
    );
    // Collect varnodes consumed as Load/Store address pointers so address arithmetic is skipped.
    let mut ptr_vns: FastSet<(AddressSpaceId, u64)> = new_fast_set();
    for op in &decoded.ops {
        if matches!(op.op, PcodeOp::Load | PcodeOp::Store)
            && let Some(&p) = op.inputs.get(1)
        {
            ptr_vns.insert((p.space, p.offset));
        }
    }

    let info = emu.isa_info().clone();
    // Track original bit-width before `IntSExt`/`IntZExt` (e.g. x86 `imul r32, rm32` widens
    // 32-bit operands to 64-bit and `imul r64, rm64` widens 64-bit operands to 128-bit).
    let mut subpiece_low: FastMap<(AddressSpaceId, u64), u16> = new_fast_map();
    for op in &decoded.ops {
        if op.op == PcodeOp::SubPiece
            && let (Some(out), Some(&inp), Some(&sh)) =
                (op.output, op.inputs.first(), op.inputs.get(1))
            && sh.offset == 0
            && out.size < inp.size
        {
            subpiece_low.insert((inp.space, inp.offset), (out.size.clamp(1, 8) * 8) as u16);
        }
    }
    let mut temps: FastMap<(AddressSpaceId, u64), u128> = new_fast_map();
    let mut orig_bits: FastMap<(AddressSpaceId, u64), u16> = new_fast_map();
    let read_vn = |temps: &FastMap<(AddressSpaceId, u64), u128>, vn: Varnode| -> Option<u128> {
        let bits = (vn.size.clamp(1, 16) * 8) as u16;
        if vn.space == info.const_space {
            return Some(mask_u128(u128::from(vn.offset), bits));
        }
        if let Some(&v) = temps.get(&(vn.space, vn.offset)) {
            return Some(mask_u128(v, bits));
        }
        match emu.cpu().read_varnode(vn) {
            Ok(v) => Some(mask_u128(v.as_u128(), bits)),
            Err(_err) => None,
        }
    };

    for op in &decoded.ops {
        let Some(out) = op.output else {
            continue;
        };
        let ob = (out.size.clamp(1, 16) * 8) as u16;
        match op.op {
            PcodeOp::Copy => {
                if let Some(&inp) = op.inputs.first()
                    && let Some(v) = read_vn(&temps, inp)
                {
                    temps.insert((out.space, out.offset), mask_u128(v, ob));
                    if let Some(&wb) = orig_bits.get(&(inp.space, inp.offset)) {
                        orig_bits.insert((out.space, out.offset), wb);
                    }
                }
            }
            PcodeOp::IntZExt => {
                if let Some(&inp) = op.inputs.first()
                    && let Some(v) = read_vn(&temps, inp)
                {
                    let ib = (inp.size.clamp(1, 16) * 8) as u16;
                    temps.insert((out.space, out.offset), mask_u128(v, ob));
                    orig_bits.insert((out.space, out.offset), ib);
                }
            }
            PcodeOp::IntSExt => {
                if let Some(&inp) = op.inputs.first()
                    && let Some(v) = read_vn(&temps, inp)
                {
                    let ib = (inp.size.clamp(1, 16) * 8) as u16;
                    temps.insert(
                        (out.space, out.offset),
                        mask_u128(gndli_ir::sext_u128(v, ib) as u128, ob),
                    );
                    orig_bits.insert((out.space, out.offset), ib);
                }
            }
            PcodeOp::SubPiece => {
                if let (Some(&inp), Some(&sh)) = (op.inputs.first(), op.inputs.get(1))
                    && let Some(v) = read_vn(&temps, inp)
                {
                    let sb = sh.offset.saturating_mul(8);
                    let r = if sb >= 128 { 0 } else { v >> (sb as u32) };
                    temps.insert((out.space, out.offset), mask_u128(r, ob));
                }
            }
            PcodeOp::Load => {
                if let Some(&pvn) = op.inputs.get(1)
                    && let Some(p) = read_vn(&temps, pvn)
                {
                    let n = (out.size as usize).min(16);
                    let mut buf = [0u8; 16];
                    if emu
                        .mmu()
                        .read_bytes_ro(Address::new(abi.default_space, p as u64), &mut buf[..n])
                        .is_ok()
                    {
                        let mut val = 0u128;
                        for (i, &b) in buf[..n].iter().enumerate() {
                            match abi.endianness {
                                Endianness::Little => val |= u128::from(b) << (i * 8),
                                Endianness::Big => val = (val << 8) | u128::from(b),
                            }
                        }
                        temps.insert((out.space, out.offset), mask_u128(val, ob));
                    }
                }
            }
            PcodeOp::IntMult | PcodeOp::IntAdd | PcodeOp::IntLeft | PcodeOp::IntSub => {
                let (Some(&a), Some(&b)) = (op.inputs.first(), op.inputs.get(1)) else {
                    continue;
                };
                let (Some(lv), Some(rv)) = (read_vn(&temps, a), read_vn(&temps, b)) else {
                    continue;
                };
                let is_ptr = ptr_vns.contains(&(out.space, out.offset));
                let widened_w = if op.op == PcodeOp::IntMult {
                    match (
                        orig_bits.get(&(a.space, a.offset)).copied(),
                        orig_bits.get(&(b.space, b.offset)).copied(),
                    ) {
                        (Some(wa), Some(wb)) if wa.max(wb) < ob => {
                            let w = wa.max(wb);
                            (subpiece_low.get(&(out.space, out.offset)).copied() == Some(w)
                                && w <= 64)
                                .then_some(w)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let chk_bits = widened_w.unwrap_or(ob);
                let (cl, cr) = if widened_w.is_some() {
                    (mask_u128(lv, chk_bits), mask_u128(rv, chk_bits))
                } else {
                    (lv, rv)
                };
                let (raw_res, chk_full, tag) = match op.op {
                    PcodeOp::IntMult if chk_bits <= 64 => {
                        (lv.wrapping_mul(rv), cl.saturating_mul(cr), Some("mul"))
                    }
                    PcodeOp::IntAdd if out.size <= 8 && !skip_add && !is_ptr => {
                        let mask = mask_u128(u128::MAX, ob);
                        let small_neg = rv > mask.saturating_sub(0x1_0000);
                        let s = lv.saturating_add(rv);
                        (s, s, (!small_neg).then_some("add"))
                    }
                    PcodeOp::IntAdd => (lv.wrapping_add(rv), 0, None),
                    PcodeOp::IntSub => (lv.wrapping_sub(rv), 0, None),
                    PcodeOp::IntLeft if out.size <= 8 && !is_ptr && rv < u128::from(ob) => {
                        let full = if rv >= 128 {
                            0
                        } else {
                            lv.wrapping_shl(rv as u32)
                        };
                        let overflowed = rv > 0 && (lv >> (u128::from(ob) - rv)) != 0;
                        (full, full, overflowed.then_some("shl"))
                    }
                    PcodeOp::IntLeft => (0, 0, None),
                    _ => (0, 0, None),
                };
                temps.insert((out.space, out.offset), mask_u128(raw_res, ob));
                let chk_trunc = mask_u128(chk_full, chk_bits);
                if let Some(tag) = tag
                    && (chk_full != chk_trunc || tag == "shl")
                {
                    return Some(OverflowEvent {
                        addr,
                        op: tag.to_string(),
                        width_bits: chk_bits,
                        lhs: cl,
                        rhs: cr,
                        full: chk_full,
                        truncated: chk_trunc,
                    });
                }
            }
            _ => {}
        }
    }
    None
}

/// Apply generic CmpLog (`strcmp`/`strncmp`) and missing `getenv` feedback to refine `input`.
pub(crate) fn apply_feedback(
    input: &mut ProbeInput,
    stubs: &PltStubHandler,
    env_sentinels: &mut BTreeMap<String, String>,
) -> bool {
    let trace = stubs.trace();
    let mut changed = false;
    let env = match input {
        ProbeInput::Direct { env, .. } | ProbeInput::Argv { env, .. } => env,
    };
    for cmp in &trace.cmp_events {
        for (a, b) in [(&cmp.lhs, &cmp.rhs), (&cmp.rhs, &cmp.lhs)] {
            if b.starts_with("__gndli_") {
                continue;
            }
            if let Some(key) = env_sentinels.get(a).cloned()
                && env.get(&key).map(String::as_str) != Some(b.as_str())
            {
                env.insert(key, b.clone());
                changed = true;
            }
        }
    }
    if let ProbeInput::Argv { argv, .. } = input {
        for cmp in &trace.cmp_events {
            for (a, b) in [(&cmp.lhs, &cmp.rhs), (&cmp.rhs, &cmp.lhs)] {
                if b.starts_with("__gndli_") {
                    continue;
                }
                if let Some(rest) = a.strip_prefix("__gndli_arg_")
                    && let Some(num) = rest.strip_suffix("__")
                    && let Ok(idx) = num.parse::<usize>()
                    && let Some(slot) = argv.get_mut(idx)
                    && slot != b
                {
                    *slot = b.clone();
                    changed = true;
                }
            }
        }
    }
    let env = match input {
        ProbeInput::Direct { env, .. } | ProbeInput::Argv { env, .. } => env,
    };
    for key in &trace.missing_env_keys {
        if !env.contains_key(key) {
            let sentinel = format!("__gndli_env_{}__", env_sentinels.len());
            env_sentinels.insert(sentinel.clone(), key.clone());
            env.insert(key.clone(), sentinel);
            changed = true;
        }
    }
    changed
}

/// Generate general, target-agnostic CWE-class seed probes ordered for `func`.
pub(crate) fn build_candidate_probes(
    view: &ProgramView,
    func: &MidFunc,
    rule_id: &str,
    f2: Option<&Witness>,
    solver: &dyn SymSolver,
    solver_timeout_ms: u64,
    base_env: &BTreeMap<String, String>,
) -> Vec<ProbeInput> {
    let env = base_env.clone();
    let s1 = "__gndli_arg_1__".to_string();
    let s2 = "__gndli_arg_2__".to_string();
    let mut direct = Vec::new();
    let mut argv = Vec::new();
    let mk_bytes = |b: Vec<u8>| ProbeArg::Bytes {
        bytes: b,
        tainted: true,
    };
    let mk_cstr = |s: &str| {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        mk_bytes(v)
    };

    match rule_id {
        "CWE-121" => {
            for n in [256usize, 128, 64, 40] {
                let mut buf = vec![b'A'; n];
                buf.push(0);
                direct.push(ProbeInput::Direct {
                    args: vec![mk_bytes(buf), ProbeArg::Int(n as u64)],
                    env: env.clone(),
                });
            }
            let big = "A".repeat(256);
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), s1.clone(), big.clone()],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), big.clone()],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), s1, s2, big],
                env,
            });
        }
        "CWE-190" => {
            if let Some((a, b)) = solve_mul_overflow_pair(solver, solver_timeout_ms) {
                direct.push(ProbeInput::Direct {
                    args: vec![ProbeArg::Int(a), ProbeArg::Int(b)],
                    env: env.clone(),
                });
            }
            for (a, b) in [
                (0x1_0001u64, 0x1_0001u64),
                (0xffff_ffff, 2),
                (0x1_0000_0001, 0x1_0000_0001),
                (0xffff_ffff, 0xffff_ffff),
            ] {
                direct.push(ProbeInput::Direct {
                    args: vec![ProbeArg::Int(a), ProbeArg::Int(b)],
                    env: env.clone(),
                });
            }
            for (sa, sb) in [
                ("65537", "65537"),
                ("4294967295", "2"),
                ("4294967297", "4294967297"),
            ] {
                argv.push(ProbeInput::Argv {
                    argv: vec!["prog".into(), s1.clone(), sa.into(), sb.into()],
                    env: env.clone(),
                });
                argv.push(ProbeInput::Argv {
                    argv: vec!["prog".into(), sa.into(), sb.into()],
                    env: env.clone(),
                });
            }
        }
        "CWE-134" => {
            let fmt = "%x%x%x%n";
            direct.push(ProbeInput::Direct {
                args: vec![mk_cstr(fmt)],
                env: env.clone(),
            });
            direct.push(ProbeInput::Direct {
                args: vec![mk_bytes(vec![0u8; 64]), mk_cstr(fmt)],
                env: env.clone(),
            });
            direct.push(ProbeInput::Direct {
                args: vec![mk_bytes(vec![0u8; 64]), ProbeArg::Int(64), mk_cstr(fmt)],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), s1.clone(), fmt.into()],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), fmt.into()],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), s1, s2, fmt.into()],
                env,
            });
        }
        "CWE-416" => {
            if let Some(w) = f2
                && let Some(&p0) = w.model.get("param_0")
            {
                let p1 = w.model.get("param_1").copied().unwrap_or(1);
                direct.push(ProbeInput::Direct {
                    args: vec![ProbeArg::Int(p0 as u64), ProbeArg::Int(p1 as u64)],
                    env: env.clone(),
                });
            }
            for (a, b) in [(1u64, 1u64), (1, 0), (0, 1), (2, 1)] {
                direct.push(ProbeInput::Direct {
                    args: vec![ProbeArg::Int(a), ProbeArg::Int(b)],
                    env: env.clone(),
                });
            }
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), s1.clone()],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), s1, "1".into()],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), "1".into()],
                env,
            });
        }
        "CWE-078" => {
            let cmd = "127.0.0.1;id";
            direct.push(ProbeInput::Direct {
                args: vec![mk_cstr(cmd), ProbeArg::Int(1)],
                env: env.clone(),
            });
            direct.push(ProbeInput::Direct {
                args: vec![mk_cstr(cmd), ProbeArg::Int(0)],
                env: env.clone(),
            });
            direct.push(ProbeInput::Direct {
                args: vec![ProbeArg::Int(1), mk_cstr(cmd)],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), s1.clone(), cmd.into()],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), cmd.into()],
                env: env.clone(),
            });
            argv.push(ProbeInput::Argv {
                argv: vec!["prog".into(), s1, s2, cmd.into()],
                env,
            });
        }
        _ => {}
    }
    if is_main_like(view, func) {
        argv.extend(direct);
        argv
    } else {
        direct.extend(argv);
        direct
    }
}

fn solve_mul_overflow_pair(solver: &dyn SymSolver, timeout_ms: u64) -> Option<(u64, u64)> {
    let mut arena = SymArena::new(256);
    let a = match arena.var("a", 32) {
        Ok(v) => v,
        Err(_e) => return None,
    };
    let b = match arena.var("b", 32) {
        Ok(v) => v,
        Err(_e) => return None,
    };
    let a64 = match arena.zext(64, a) {
        Ok(v) => v,
        Err(_e) => return None,
    };
    let b64 = match arena.zext(64, b) {
        Ok(v) => v,
        Err(_e) => return None,
    };
    let prod = match arena.binary(SymBinaryOp::Mul, a64, b64) {
        Ok(v) => v,
        Err(_e) => return None,
    };
    let lim = match arena.bv_const(64, u128::from(u32::MAX)) {
        Ok(v) => v,
        Err(_e) => return None,
    };
    let gt = match arena.binary(SymBinaryOp::UGt, prod, lim) {
        Ok(v) => v,
        Err(_e) => return None,
    };
    match solver.check_sat(&arena, &[gt], timeout_ms.min(200)) {
        SolverResult::Sat(m) => Some((*m.get("a")? as u64, *m.get("b")? as u64)),
        _ => None,
    }
}

fn is_main_like(view: &ProgramView, func: &MidFunc) -> bool {
    if func.name == "main"
        || func.name == "_main"
        || view
            .functions()
            .any(|f| f.entry == func.entry_addr && (f.name == "main" || f.name == "_main"))
    {
        return true;
    }
    let mut has_argc_cmp = false;
    let mut has_cli_call = false;
    for block in func.blocks.values() {
        if let Terminator::Branch { cond, .. } = block.term
            && let Some(PureExpr::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::UGt
                    | BinaryOp::UGe
                    | BinaryOp::SGt
                    | BinaryOp::SGe,
                lhs,
                rhs,
                ..
            }) = func.exprs.get(cond.index())
        {
            for &side in &[lhs, rhs] {
                if let Some(PureExpr::Const { value, .. }) = func.exprs.get(side.index())
                    && (2..=6).contains(value)
                {
                    has_argc_cmp = true;
                }
            }
        }
        for &eid in &block.effects {
            if let Some(EffectOp::Call {
                target: CallTarget::Direct(a),
                ..
            }) = func.effects.get(eid.index())
            {
                for sym in view.symbols_at(*a) {
                    if matches!(
                        normalize_callee_name(&sym.name).as_str(),
                        "strcmp" | "strncmp" | "strtoul" | "atoi"
                    ) {
                        has_cli_call = true;
                    }
                }
            }
        }
    }
    has_argc_cmp && has_cli_call
}
