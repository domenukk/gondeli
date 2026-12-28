//! P-Code terminal analysis, edge classification, and ARM/Thumb interworking helpers.

use std::collections::VecDeque;

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, ArchId, FastSet, ProgramView, Varnode, new_fast_set,
};
use gndli_sleigh::{
    ContextState, DecodedInst, ExecutionFidelity, IsaInfo, PcodeOp, SystemOverlaySpec,
};

use crate::model::{CfgEdge, CfgEdgeKind, LiftDiagnostic, LiftDiagnosticKind};

/// Single analyzed outgoing edge paired with whether it represents a call target
/// (which should only be enqueued into CFG recovery when `LiftConfig::follow_calls` is enabled).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnalyzedEdge {
    /// Emitted CFG edge.
    pub edge: CfgEdge,
    /// `true` when the edge targets a callee (`Call` or resolved `CallInd`).
    pub is_call_target: bool,
}

/// Result of analyzing the control-flow semantics of a single decoded instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowAnalysis {
    /// `true` when this instruction terminates its enclosing basic block.
    pub terminates_block: bool,
    /// Outgoing edges (empty whenever `terminates_block == false`).
    pub edges: Vec<AnalyzedEdge>,
    /// Diagnostics produced while analyzing this instruction (e.g., `UnmodeledUserOp`,
    /// `IndirectFlow`, `ContextConflict`, `TruncatedDelaySlot`).
    pub diagnostics: Vec<LiftDiagnostic>,
    /// `true` if a non-returning trap or truncated delay slot makes fall-through unsafe.
    pub truncated_delay_slot: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstCond {
    False,
    True,
    Dynamic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RawExternal {
    UncondBranch(Varnode),
    CondBranch(Varnode),
    Call(Varnode),
    CallInd,
    BranchInd,
    Return,
    Trap,
}

/// Sign-extend a `Varnode` offset of `size` bytes (`1..=8`) into a signed `i64`.
#[must_use]
pub(crate) fn sign_extend_offset(val: u64, size: u32) -> i64 {
    let bits = size.clamp(1, 8) * 8;
    if bits == 64 {
        val as i64
    } else {
        let shift = 64 - bits;
        ((val << shift) as i64) >> shift
    }
}

/// Resolve an intra-instruction relative `Constant`-space branch target into `0..=op_count`.
#[must_use]
pub(crate) fn resolve_relative_op(
    op_idx: usize,
    target: Varnode,
    op_count: usize,
) -> Option<usize> {
    let delta = sign_extend_offset(target.offset, target.size);
    let resolved = i128::from(op_idx as u64) + i128::from(delta);
    if resolved < 0 || resolved > i128::from(op_count as u64) {
        None
    } else {
        Some(resolved as usize)
    }
}

/// Return `true` if `name` is a known non-returning trap/abort `CALLOTHER` userop.
#[must_use]
pub fn is_trap_userop(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "trap"
            | "unimp"
            | "ud2"
            | "halt"
            | "hlt"
            | "brk"
            | "bkpt"
            | "ebreak"
            | "int3"
            | "swibreak"
            | "debugtrap"
            | "invalidinstructionexception"
            | "illegalinstruction"
            | "panic"
            | "abort_trap"
    )
}

/// Return `true` if `decoded.context_commits` contains a non-zero commit at `target`.
fn has_context_commit_at(decoded: &DecodedInst, target: Address) -> bool {
    decoded
        .context_commits
        .iter()
        .any(|&(commit_addr, mask, _val)| commit_addr == target && !mask.is_zero())
}

/// Return `true` when `decoded` has a mid-instruction conditional branch targeting `inst_next`,
/// indicating an intra-instruction predicate/loop (e.g., x86 `REP`/`REPE`/`REPNE`).
fn has_mid_inst_next_cbranch(
    decoded: &DecodedInst,
    is_inst_next: impl Fn(Varnode) -> bool,
) -> bool {
    let op_count = decoded.ops.len();
    if decoded.delay_slot_bytes != 0 || op_count <= 1 {
        return false;
    }
    decoded.ops.iter().enumerate().any(|(idx, op)| {
        idx + 1 < op_count
            && op.op == PcodeOp::CBranch
            && op.inputs.first().copied().is_some_and(&is_inst_next)
    })
}

/// Resolve a code-space `Branch`/`CBranch` targeting `inst_next` (mid-instruction predicate skip,
/// e.g., x86 `CMOVcc` / ARM `ItCond`) or `inst_start` (x86 `REP` loop when paired with a
/// mid-instruction `CBranch` to `inst_next`) into an intra-instruction op index (`0..=op_count`).
///
/// Bare self-loops (`jmp $`, `je $`, `hlt`) and terminal `jmp $+len` return `None`.
fn resolve_intra_code_target(
    decoded: &DecodedInst,
    op_idx: usize,
    op_count: usize,
    target_addr: Address,
    allow_inst_start: bool,
) -> Option<usize> {
    if decoded.delay_slot_bytes != 0 || target_addr.space != decoded.addr.space {
        return None;
    }
    if has_context_commit_at(decoded, target_addr) {
        return None;
    }
    if let Some(inst_next) = decoded.addr.checked_add(u64::from(decoded.len))
        && op_idx + 1 < op_count
        && target_addr == inst_next
    {
        return Some(op_count);
    }
    if allow_inst_start && target_addr == decoded.addr {
        return Some(0);
    }
    None
}

/// Return `true` if `decoded` can transfer control outside the instruction or cannot reach its
/// fall-through exit (used by `LiftedFunction::validate`).
///
/// Uses an iterative worklist over `0..=decoded.ops.len()` so intra-instruction `Branch`/`CBranch`
/// loops (both `Constant`-space relative and SLEIGH `goto inst_next`/`goto inst_start` encodings
/// such as x86 `REP`/`CMOVcc` or ARM `IT` skips) never trigger false positives.
pub(crate) fn inst_has_external_transfer(
    decoded: &DecodedInst,
    is_const_target: impl Fn(AddressSpaceId) -> bool,
    is_const_cond: impl Fn(AddressSpaceId) -> bool,
) -> bool {
    let op_count = decoded.ops.len();
    if op_count == 0 {
        return false;
    }
    let inst_next = decoded.addr.checked_add(u64::from(decoded.len));
    let allow_inst_start = has_mid_inst_next_cbranch(decoded, |vn| {
        !is_const_target(vn.space)
            && inst_next
                .is_some_and(|next| vn.space == decoded.addr.space && vn.offset == next.offset)
    });
    let mut visited = vec![false; op_count + 1];
    let mut queue = VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);

    while let Some(idx) = queue.pop_front() {
        if idx == op_count {
            continue;
        }
        let op = &decoded.ops[idx];
        match op.op {
            PcodeOp::Branch => {
                if let Some(&target) = op.inputs.first() {
                    if is_const_target(target.space) {
                        if let Some(next) = resolve_relative_op(idx, target, op_count)
                            && !visited[next]
                        {
                            visited[next] = true;
                            queue.push_back(next);
                        }
                    } else if let Some(next) = resolve_intra_code_target(
                        decoded,
                        idx,
                        op_count,
                        Address::new(target.space, target.offset),
                        allow_inst_start,
                    ) {
                        if !visited[next] {
                            visited[next] = true;
                            queue.push_back(next);
                        }
                    } else {
                        return true;
                    }
                }
            }
            PcodeOp::CBranch => {
                if let Some(&target) = op.inputs.first() {
                    let intra_next = if is_const_target(target.space) {
                        resolve_relative_op(idx, target, op_count)
                    } else {
                        match resolve_intra_code_target(
                            decoded,
                            idx,
                            op_count,
                            Address::new(target.space, target.offset),
                            allow_inst_start,
                        ) {
                            Some(next) => Some(next),
                            None => return true,
                        }
                    };
                    let cond = classify_cond(op.inputs.get(1).copied(), &is_const_cond);
                    if cond != ConstCond::False
                        && let Some(next) = intra_next
                        && !visited[next]
                    {
                        visited[next] = true;
                        queue.push_back(next);
                    }
                    if cond != ConstCond::True && !visited[idx + 1] {
                        visited[idx + 1] = true;
                        queue.push_back(idx + 1);
                    }
                }
            }
            PcodeOp::BranchInd | PcodeOp::Call | PcodeOp::CallInd | PcodeOp::Return => {
                return true;
            }
            _ => {
                if !visited[idx + 1] {
                    visited[idx + 1] = true;
                    queue.push_back(idx + 1);
                }
            }
        }
    }

    !visited[op_count]
}

fn classify_cond(cond: Option<Varnode>, is_const: &impl Fn(AddressSpaceId) -> bool) -> ConstCond {
    match cond {
        Some(vn) if is_const(vn.space) => {
            if vn.offset == 0 {
                ConstCond::False
            } else {
                ConstCond::True
            }
        }
        _ => ConstCond::Dynamic,
    }
}

/// Apply all [`gndli_core::ContextPaint`]s in `view` covering `addr` (broadest to narrowest)
/// on top of `base`, returning `(updated_context, combined_mask, combined_value)`.
#[must_use]
pub fn apply_context_paints(
    view: &ProgramView,
    addr: Address,
    mut base: ContextState,
) -> (ContextState, ContextState, ContextState) {
    let mut mask = ContextState::ZERO;
    let mut value = ContextState::ZERO;
    for paint in view.context_paints_at(addr) {
        let pm = ContextState::from_words(paint.mask);
        let pv = ContextState::from_words(paint.value);
        base = base.apply_commit(pm, pv);
        mask = mask.bitor(pm);
        value = value.apply_commit(pm, pv);
    }
    (base, mask, value)
}

/// Return the [`ContextState`] bitmask and value for setting ARM/Thumb `TMode = 1` (or `0`).
#[must_use]
pub fn tmode_mask_and_value(isa: &IsaInfo, thumb: bool) -> (ContextState, ContextState) {
    if let Some(field) = isa.context_field("TMode")
        && let Ok(mask) = field.mask()
    {
        let mut val = ContextState::ZERO;
        if val.set(field, u64::from(thumb)).is_ok() {
            return (mask, val);
        }
    }
    let mask = ContextState::from_words([1, 0, 0, 0]);
    let val = if thumb { mask } else { ContextState::ZERO };
    (mask, val)
}

/// Normalize an ARM/Thumb code address by clearing bit 0 when set and enabling `TMode = 1`.
///
/// For non-ARM/Thumb architectures, returns `(addr, ctx, false)` unchanged.
#[must_use]
pub fn normalize_arm_interwork(
    isa: &IsaInfo,
    mut addr: Address,
    mut ctx: ContextState,
) -> (Address, ContextState, bool) {
    if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) && (addr.offset & 1) != 0 {
        addr.offset &= !1;
        let (mask, val) = tmode_mask_and_value(isa, true);
        ctx = ctx.apply_commit(mask, val);
        (addr, ctx, true)
    } else {
        (addr, ctx, false)
    }
}

/// Map a branch/call target `Varnode` in ISA space coordinates into a `ProgramView` [`Address`].
#[must_use]
pub fn map_target_address(
    isa: &IsaInfo,
    view: &ProgramView,
    code_space: AddressSpaceId,
    target: Varnode,
) -> Address {
    if target.space == isa.default_space {
        return Address::new(code_space, target.offset);
    }
    if let Some(sp_def) = isa.space(target.space)
        && let Some(prog_sp) = view.space_by_name(&sp_def.name)
    {
        return Address::new(prog_sp.id, target.offset);
    }
    Address::new(target.space, target.offset)
}

fn bit_conflict(
    mask_a: ContextState,
    val_a: ContextState,
    mask_b: ContextState,
    val_b: ContextState,
) -> bool {
    for i in 0..4 {
        let overlap = mask_a.words[i] & mask_b.words[i];
        if overlap != 0 && (val_a.words[i] & overlap) != (val_b.words[i] & overlap) {
            return true;
        }
    }
    false
}

fn resolve_branch_target(
    isa: &IsaInfo,
    view: &ProgramView,
    decoded: &DecodedInst,
    decode_ctx: ContextState,
    raw_target: Address,
    diagnostics: &mut Vec<LiftDiagnostic>,
) -> (Address, ContextState) {
    let base_flow = decode_ctx.apply_noflow_clear(isa.noflow_mask, isa.default_context);
    let (norm_addr, _, had_thumb_lsb) = normalize_arm_interwork(isa, raw_target, base_flow);
    let (mut ctx, mut seen_mask, mut seen_val) = apply_context_paints(view, norm_addr, base_flow);

    for &(commit_addr, commit_mask, commit_val) in &decoded.context_commits {
        if commit_addr == norm_addr || commit_addr == raw_target {
            if bit_conflict(seen_mask, seen_val, commit_mask, commit_val) {
                diagnostics.push(LiftDiagnostic::new(
                    LiftDiagnosticKind::ContextConflict,
                    norm_addr,
                    format!(
                        "globalset context commit from {} conflicts with existing context paint at {norm_addr}",
                        decoded.addr
                    ),
                ));
            }
            ctx = ctx.apply_commit(commit_mask, commit_val);
            seen_mask = seen_mask.bitor(commit_mask);
            seen_val = seen_val.apply_commit(commit_mask, commit_val);
        }
    }

    if had_thumb_lsb {
        let (tm_mask, tm_val) = tmode_mask_and_value(isa, true);
        if bit_conflict(seen_mask, seen_val, tm_mask, tm_val) {
            diagnostics.push(LiftDiagnostic::new(
                LiftDiagnosticKind::ContextConflict,
                norm_addr,
                format!(
                    "Thumb LSB=1 target from {} conflicts with TMode=0 context at {norm_addr}",
                    decoded.addr
                ),
            ));
        }
        ctx = ctx.apply_commit(tm_mask, tm_val);
    }

    (norm_addr, ctx)
}

fn is_callee_noreturn(view: &ProgramView, target: Address) -> bool {
    view.function_at(target)
        .is_some_and(|func| func.is_noreturn)
}

/// Analyze a single decoded instruction's P-Code to determine whether it terminates a basic block
/// and emit its typed outgoing [`AnalyzedEdge`]s and [`LiftDiagnostic`]s.
pub fn analyze_instruction_flow(
    decoded: &DecodedInst,
    decode_ctx: ContextState,
    isa: &IsaInfo,
    view: &ProgramView,
    overlay: Option<&SystemOverlaySpec>,
) -> FlowAnalysis {
    let mut diagnostics = Vec::new();
    let code_space = decoded.addr.space;
    let is_const = |space: AddressSpaceId| {
        space == isa.const_space
            || isa
                .space(space)
                .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant)
    };

    let mut truncated_delay_slot = false;
    let total_bytes = u64::from(decoded.len) + u64::from(decoded.delay_slot_bytes);
    let fallthrough_addr = match decoded.addr.checked_add(total_bytes) {
        Some(ft) => {
            if decoded.delay_slot_bytes > 0 {
                let ds_len = usize::from(decoded.delay_slot_bytes);
                let ds_start = decoded.addr.checked_add(u64::from(decoded.len));
                let mapped_ok = ds_start.is_some_and(|start| {
                    view.memory().read_available(start, ds_len).len() == ds_len
                });
                if !mapped_ok {
                    truncated_delay_slot = true;
                    diagnostics.push(LiftDiagnostic::new(
                        LiftDiagnosticKind::TruncatedDelaySlot,
                        decoded.addr,
                        format!(
                            "delay slot ({ds_len} byte(s)) after {} extends past mapped memory",
                            decoded.addr
                        ),
                    ));
                }
            }
            Some(ft)
        }
        None => {
            if decoded.delay_slot_bytes > 0 {
                truncated_delay_slot = true;
                diagnostics.push(LiftDiagnostic::new(
                    LiftDiagnosticKind::TruncatedDelaySlot,
                    decoded.addr,
                    format!(
                        "delay slot ({} byte(s)) after {} overflows u64 address space",
                        decoded.delay_slot_bytes, decoded.addr
                    ),
                ));
            }
            None
        }
    };

    let op_count = decoded.ops.len();
    let inst_next = decoded.addr.checked_add(u64::from(decoded.len));
    let allow_inst_start = has_mid_inst_next_cbranch(decoded, |vn| {
        !is_const(vn.space)
            && inst_next.is_some_and(|next| map_target_address(isa, view, code_space, vn) == next)
    });
    let mut externals: Vec<RawExternal> = Vec::new();
    let mut saw_dead_external_cbranch = false;
    let mut reported_userops: FastSet<u32> = new_fast_set();
    let mut exited_directly = false;
    let mut exited_via_call = false;

    if op_count == 0 {
        exited_directly = true;
    } else {
        // State is `(op_idx, after_call)` so we distinguish fall-through after a returning call
        // from direct/predicated fall-through skipping a branch or call.
        let mut visited = vec![[false; 2]; op_count + 1];
        let mut queue = VecDeque::new();
        visited[0][0] = true;
        queue.push_back((0usize, false));

        let mut push_state =
            |next_idx: usize, after_call: bool, q: &mut VecDeque<(usize, bool)>| {
                let slot = usize::from(after_call);
                if !visited[next_idx][slot] {
                    visited[next_idx][slot] = true;
                    q.push_back((next_idx, after_call));
                }
            };

        let mut seen_op_visit = vec![false; op_count];
        while let Some((idx, after_call)) = queue.pop_front() {
            if idx == op_count {
                if after_call {
                    exited_via_call = true;
                } else {
                    exited_directly = true;
                }
                continue;
            }
            let first_visit = !seen_op_visit[idx];
            seen_op_visit[idx] = true;
            let op = &decoded.ops[idx];

            match op.op {
                PcodeOp::Branch => {
                    if let Some(&target) = op.inputs.first() {
                        if is_const(target.space) {
                            if let Some(next) = resolve_relative_op(idx, target, op_count) {
                                push_state(next, after_call, &mut queue);
                            }
                        } else if let Some(next) = resolve_intra_code_target(
                            decoded,
                            idx,
                            op_count,
                            map_target_address(isa, view, code_space, target),
                            allow_inst_start,
                        ) {
                            push_state(next, after_call, &mut queue);
                        } else if first_visit {
                            externals.push(RawExternal::UncondBranch(target));
                        }
                    }
                }
                PcodeOp::CBranch => {
                    if let Some(&target) = op.inputs.first() {
                        let cond = classify_cond(op.inputs.get(1).copied(), &is_const);
                        let intra_code = if is_const(target.space) {
                            None
                        } else {
                            resolve_intra_code_target(
                                decoded,
                                idx,
                                op_count,
                                map_target_address(isa, view, code_space, target),
                                allow_inst_start,
                            )
                        };
                        if cond == ConstCond::False {
                            if !is_const(target.space) && intra_code.is_none() {
                                saw_dead_external_cbranch = true;
                            }
                        } else if is_const(target.space) {
                            if let Some(next) = resolve_relative_op(idx, target, op_count) {
                                push_state(next, after_call, &mut queue);
                            }
                        } else if let Some(next) = intra_code {
                            push_state(next, after_call, &mut queue);
                        } else if first_visit {
                            if cond == ConstCond::True {
                                externals.push(RawExternal::UncondBranch(target));
                            } else {
                                externals.push(RawExternal::CondBranch(target));
                            }
                        }
                        if cond != ConstCond::True {
                            push_state(idx + 1, after_call, &mut queue);
                        }
                    }
                }
                PcodeOp::Call => {
                    if let Some(&target) = op.inputs.first() {
                        if first_visit {
                            externals.push(RawExternal::Call(target));
                        }
                        let mapped = map_target_address(isa, view, code_space, target);
                        let (norm_target, _, _) = normalize_arm_interwork(isa, mapped, decode_ctx);
                        if !is_callee_noreturn(view, norm_target) {
                            push_state(idx + 1, true, &mut queue);
                        }
                    }
                }
                PcodeOp::CallInd => {
                    if first_visit {
                        externals.push(RawExternal::CallInd);
                    }
                    push_state(idx + 1, true, &mut queue);
                }
                PcodeOp::BranchInd => {
                    if first_visit {
                        externals.push(RawExternal::BranchInd);
                    }
                }
                PcodeOp::Return => {
                    if first_visit {
                        externals.push(RawExternal::Return);
                    }
                }
                PcodeOp::CallOther => {
                    let mut trapped = false;
                    if let Some(uid) = op.user_op {
                        let name = isa.user_op_name(uid).unwrap_or("<unknown>");
                        let fidelity = overlay
                            .map_or(ExecutionFidelity::Unmodeled, |ovl| ovl.fidelity_of(name));
                        if fidelity == ExecutionFidelity::Unmodeled
                            && reported_userops.insert(uid.0)
                        {
                            diagnostics.push(LiftDiagnostic::new(
                                LiftDiagnosticKind::UnmodeledUserOp,
                                decoded.addr,
                                format!("unmodeled CALLOTHER userop `{name}` ({uid})"),
                            ));
                        }
                        if is_trap_userop(name) {
                            trapped = true;
                            if first_visit {
                                externals.push(RawExternal::Trap);
                            }
                        }
                    }
                    if !trapped {
                        push_state(idx + 1, after_call, &mut queue);
                    }
                }
                _ => {
                    push_state(idx + 1, after_call, &mut queue);
                }
            }
        }
    }

    if externals.is_empty() {
        if truncated_delay_slot {
            return FlowAnalysis {
                terminates_block: true,
                edges: Vec::new(),
                diagnostics,
                truncated_delay_slot,
            };
        }
        if exited_directly && decoded.delay_slot_bytes == 0 && !saw_dead_external_cbranch {
            return FlowAnalysis {
                terminates_block: false,
                edges: Vec::new(),
                diagnostics,
                truncated_delay_slot,
            };
        }
        if exited_directly && (decoded.delay_slot_bytes > 0 || saw_dead_external_cbranch) {
            let mut edges = Vec::new();
            if let Some(ft) = fallthrough_addr {
                let (ft_ctx, _, _) = apply_context_paints(view, ft, decoded.next_context);
                edges.push(AnalyzedEdge {
                    edge: CfgEdge {
                        kind: CfgEdgeKind::Fallthrough,
                        target: Some(ft),
                        target_context: Some(ft_ctx),
                    },
                    is_call_target: false,
                });
            }
            return FlowAnalysis {
                terminates_block: true,
                edges,
                diagnostics,
                truncated_delay_slot,
            };
        }
        // Unreachable fall-through without an external branch (e.g., `Branch(const 0)`).
        return FlowAnalysis {
            terminates_block: true,
            edges: vec![AnalyzedEdge {
                edge: CfgEdge {
                    kind: CfgEdgeKind::Branch,
                    target: Some(decoded.addr),
                    target_context: Some(decode_ctx),
                },
                is_call_target: false,
            }],
            diagnostics,
            truncated_delay_slot,
        };
    }

    let mut edges: Vec<AnalyzedEdge> = Vec::new();
    let mut seen_edges: FastSet<(CfgEdgeKind, Option<Address>, Option<ContextState>, bool)> =
        new_fast_set();
    let mut push_edge = |edge: CfgEdge, is_call_target: bool| {
        let key = (edge.kind, edge.target, edge.target_context, is_call_target);
        if seen_edges.insert(key) {
            edges.push(AnalyzedEdge {
                edge,
                is_call_target,
            });
        }
    };

    let mut has_cond_true = false;
    let mut reported_indirect = false;
    for raw in externals {
        match raw {
            RawExternal::UncondBranch(vn) => {
                let mapped = map_target_address(isa, view, code_space, vn);
                let (target, ctx) =
                    resolve_branch_target(isa, view, decoded, decode_ctx, mapped, &mut diagnostics);
                let kind = if exited_directly {
                    has_cond_true = true;
                    CfgEdgeKind::CondTrue
                } else {
                    CfgEdgeKind::Branch
                };
                push_edge(
                    CfgEdge {
                        kind,
                        target: Some(target),
                        target_context: Some(ctx),
                    },
                    false,
                );
            }
            RawExternal::CondBranch(vn) => {
                let mapped = map_target_address(isa, view, code_space, vn);
                let (target, ctx) =
                    resolve_branch_target(isa, view, decoded, decode_ctx, mapped, &mut diagnostics);
                has_cond_true = true;
                push_edge(
                    CfgEdge {
                        kind: CfgEdgeKind::CondTrue,
                        target: Some(target),
                        target_context: Some(ctx),
                    },
                    false,
                );
            }
            RawExternal::Call(vn) => {
                let mapped = map_target_address(isa, view, code_space, vn);
                let (target, ctx) =
                    resolve_branch_target(isa, view, decoded, decode_ctx, mapped, &mut diagnostics);
                push_edge(
                    CfgEdge {
                        kind: CfgEdgeKind::Call,
                        target: Some(target),
                        target_context: Some(ctx),
                    },
                    true,
                );
            }
            RawExternal::CallInd | RawExternal::BranchInd => {
                let is_call = matches!(raw, RawExternal::CallInd);
                let resolved = view.indirect_edges_from(decoded.addr);
                if resolved.is_empty() {
                    if !reported_indirect {
                        reported_indirect = true;
                        let label = if is_call { "call" } else { "branch" };
                        diagnostics.push(LiftDiagnostic::new(
                            LiftDiagnosticKind::IndirectFlow,
                            decoded.addr,
                            format!("unresolved indirect {label} at {}", decoded.addr),
                        ));
                    }
                    push_edge(
                        CfgEdge {
                            kind: CfgEdgeKind::Indirect,
                            target: None,
                            target_context: None,
                        },
                        is_call,
                    );
                } else {
                    for edge in resolved {
                        let (target, ctx) = resolve_branch_target(
                            isa,
                            view,
                            decoded,
                            decode_ctx,
                            edge.to,
                            &mut diagnostics,
                        );
                        push_edge(
                            CfgEdge {
                                kind: CfgEdgeKind::Indirect,
                                target: Some(target),
                                target_context: Some(ctx),
                            },
                            is_call,
                        );
                    }
                }
            }
            RawExternal::Return => {
                push_edge(
                    CfgEdge {
                        kind: CfgEdgeKind::Return,
                        target: None,
                        target_context: None,
                    },
                    false,
                );
            }
            RawExternal::Trap => {
                push_edge(
                    CfgEdge {
                        kind: CfgEdgeKind::Trap,
                        target: None,
                        target_context: None,
                    },
                    false,
                );
            }
        }
    }

    if !truncated_delay_slot && let Some(ft) = fallthrough_addr {
        let (ft_ctx, _, _) = apply_context_paints(view, ft, decoded.next_context);
        if exited_via_call {
            push_edge(
                CfgEdge {
                    kind: CfgEdgeKind::CallFallthrough,
                    target: Some(ft),
                    target_context: Some(ft_ctx),
                },
                false,
            );
        } else if exited_directly {
            let kind = if has_cond_true {
                CfgEdgeKind::CondFalse
            } else {
                CfgEdgeKind::Fallthrough
            };
            push_edge(
                CfgEdge {
                    kind,
                    target: Some(ft),
                    target_context: Some(ft_ctx),
                },
                false,
            );
        }
    }

    FlowAnalysis {
        terminates_block: true,
        edges,
        diagnostics,
        truncated_delay_slot,
    }
}
