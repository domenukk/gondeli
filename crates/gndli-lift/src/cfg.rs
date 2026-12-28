//! Recursive-descent CFG recovery, mid-block splitting, and FID signature extraction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, BlockId, FastMap, FastSet, FuncId, ProgramView,
    new_fast_map, new_fast_set,
};
use gndli_loader::{FunctionSig, FunctionSigInput, MaskRule};
use gndli_sleigh::{ContextState, Decoder, SleighError};

use crate::cache::LiftCache;
use crate::error::LiftError;
use crate::flow::{analyze_instruction_flow, apply_context_paints, normalize_arm_interwork};
use crate::lifter::Lifter;
use crate::model::{
    BasicBlock, BlockKey, CfgEdge, CfgEdgeKind, LiftDiagnostic, LiftDiagnosticKind, LiftedFunction,
};

/// Resolve the default entry [`ContextState`] for `entry` in `view` by seeding from
/// `isa.default_context` (including `.pspec` `<context_set>`) and layering `ProgramView`
/// `ContextPaint` entries (e.g., ELF `$a`/`$t` mapping symbols), returning the normalized
/// `(entry_addr, entry_context)`.
#[must_use]
pub fn resolve_entry_context<D: Decoder + ?Sized, C: LiftCache + ?Sized>(
    lifter: &Lifter<D, C>,
    view: &ProgramView,
    entry: Address,
) -> (Address, ContextState) {
    let isa = lifter.decoder().isa_info();
    let (norm, _, _) = normalize_arm_interwork(isa, entry, isa.default_context);
    let (painted, _, _) = apply_context_paints(view, norm, isa.default_context);
    let (final_addr, final_ctx, _) = normalize_arm_interwork(isa, entry, painted);
    (final_addr, final_ctx)
}

/// Recover the control-flow graph for a single function starting at `entry`.
///
/// When `entry_context` is `None`, the initial decoder context is computed via
/// [`resolve_entry_context`]. When `entry_context` is `Some(ctx)`, that explicit context is
/// honored (with ARM/Thumb odd-address LSB normalization still applied if `entry.offset` is odd).
pub fn lift_function<D: Decoder + ?Sized, C: LiftCache + ?Sized>(
    lifter: &Lifter<D, C>,
    view: &ProgramView,
    entry: Address,
    entry_context: Option<ContextState>,
) -> Result<LiftedFunction, LiftError> {
    lift_function_inner(lifter, view, entry, entry_context, None)
}

/// Recover the CFG starting at `entry`, stopping exploration whenever traversal reaches any
/// `(addr, context)` block key already present in `stop_keys`.
///
/// Outgoing edges into `stop_keys` are still recorded on their predecessor blocks, so callers
/// splicing newly discovered switch/jump-table targets avoid re-lifting shared post-switch tails.
pub fn lift_function_with_stop<D: Decoder + ?Sized, C: LiftCache + ?Sized>(
    lifter: &Lifter<D, C>,
    view: &ProgramView,
    entry: Address,
    entry_context: Option<ContextState>,
    stop_keys: &BTreeSet<BlockKey>,
) -> Result<LiftedFunction, LiftError> {
    lift_function_inner(lifter, view, entry, entry_context, Some(stop_keys))
}

fn lift_function_inner<D: Decoder + ?Sized, C: LiftCache + ?Sized>(
    lifter: &Lifter<D, C>,
    view: &ProgramView,
    entry: Address,
    entry_context: Option<ContextState>,
    stop_keys: Option<&BTreeSet<BlockKey>>,
) -> Result<LiftedFunction, LiftError> {
    let isa = lifter.decoder().isa_info();
    let config = lifter.config();
    let (entry_addr, entry_ctx) = match entry_context {
        Some(ctx) => {
            let (norm, norm_ctx, _) = normalize_arm_interwork(isa, entry, ctx);
            (norm, norm_ctx)
        }
        None => resolve_entry_context(lifter, view, entry),
    };

    let mut state = CfgBuilder::new(isa.max_inst_len.max(1));
    state.enqueue((entry_addr, entry_ctx));

    while let Some(block_key) = state.pop_next() {
        if state.blocks.contains_key(&block_key)
            || stop_keys.is_some_and(|s| s.contains(&block_key))
        {
            continue;
        }
        if let Some(&owner_key) = state.inst_owner.get(&block_key) {
            if owner_key != block_key {
                if state.blocks.len() >= config.max_blocks {
                    state.record_max_blocks(block_key.0, config.max_blocks);
                } else {
                    state.split_block_at(owner_key, block_key)?;
                }
            }
            continue;
        }

        if state.blocks.len() >= config.max_blocks {
            state.record_max_blocks(block_key.0, config.max_blocks);
            continue;
        }
        if state.total_insns >= config.max_total_insns {
            state.record_max_insns(block_key.0, config.max_total_insns);
            continue;
        }

        let mut cur_addr = block_key.0;
        let mut cur_ctx = block_key.1;
        let mut insts = Vec::new();
        let mut outgoing: Vec<CfgEdge> = Vec::new();
        let mut pending_targets: Vec<BlockKey> = Vec::new();

        loop {
            if !insts.is_empty() {
                let cur_key = (cur_addr, cur_ctx);
                if stop_keys.is_some_and(|s| s.contains(&cur_key)) {
                    outgoing.push(CfgEdge {
                        kind: CfgEdgeKind::Fallthrough,
                        target: Some(cur_addr),
                        target_context: Some(cur_ctx),
                    });
                    break;
                }
                if state.blocks.contains_key(&cur_key) || state.inst_owner.contains_key(&cur_key) {
                    outgoing.push(CfgEdge {
                        kind: CfgEdgeKind::Fallthrough,
                        target: Some(cur_addr),
                        target_context: Some(cur_ctx),
                    });
                    pending_targets.push(cur_key);
                    break;
                }
                if config.max_insns_per_block > 0 && insts.len() >= config.max_insns_per_block {
                    outgoing.push(CfgEdge {
                        kind: CfgEdgeKind::Fallthrough,
                        target: Some(cur_addr),
                        target_context: Some(cur_ctx),
                    });
                    pending_targets.push(cur_key);
                    break;
                }
                if state.total_insns >= config.max_total_insns {
                    state.record_max_insns(cur_addr, config.max_total_insns);
                    outgoing.push(CfgEdge {
                        kind: CfgEdgeKind::Fallthrough,
                        target: Some(cur_addr),
                        target_context: Some(cur_ctx),
                    });
                    break;
                }
            }

            let lifted = match lifter.lift_insn_in_view(view, cur_addr, cur_ctx) {
                Ok(inst) => inst,
                Err(LiftError::Unmapped(addr)) => {
                    state.diagnostics.push(LiftDiagnostic::new(
                        LiftDiagnosticKind::UnmappedTarget,
                        addr,
                        format!("target {addr} is unmapped or non-zero-filled uninitialized"),
                    ));
                    if !insts.is_empty() {
                        outgoing.push(CfgEdge {
                            kind: CfgEdgeKind::Fallthrough,
                            target: Some(cur_addr),
                            target_context: Some(cur_ctx),
                        });
                    }
                    break;
                }
                Err(LiftError::Decode {
                    addr,
                    source: SleighError::IncompleteDelaySlot { detail, .. },
                }) => {
                    state.diagnostics.push(LiftDiagnostic::new(
                        LiftDiagnosticKind::TruncatedDelaySlot,
                        addr,
                        detail,
                    ));
                    break;
                }
                Err(LiftError::Decode { addr, source }) => {
                    state.diagnostics.push(LiftDiagnostic::new(
                        LiftDiagnosticKind::DecodeError,
                        addr,
                        source.to_string(),
                    ));
                    break;
                }
                Err(LiftError::AddressOverflow { addr, delta }) => {
                    state.diagnostics.push(LiftDiagnostic::new(
                        LiftDiagnosticKind::DecodeError,
                        addr,
                        format!("address overflow at {addr} (+ {delta:#x})"),
                    ));
                    break;
                }
                Err(other) => return Err(other),
            };

            let end_offset = match lifted.end_offset() {
                Ok(end) => end,
                Err(LiftError::AddressOverflow { addr, delta }) => {
                    let kind = if lifted.decoded.delay_slot_bytes > 0 {
                        LiftDiagnosticKind::TruncatedDelaySlot
                    } else {
                        LiftDiagnosticKind::DecodeError
                    };
                    state.diagnostics.push(LiftDiagnostic::new(
                        kind,
                        addr,
                        format!("instruction span overflows u64 at {addr} (+ {delta:#x})"),
                    ));
                    break;
                }
                Err(other) => return Err(other),
            };

            let flow =
                analyze_instruction_flow(&lifted.decoded, cur_ctx, isa, view, lifter.overlay());
            state.diagnostics.extend(flow.diagnostics);

            let next_ctx_raw = lifted.decoded.next_context;
            let len_u8 = lifted.decoded.len;
            insts.push(lifted);
            state.total_insns += 1;

            state.check_overlap(cur_addr, len_u8);
            state.record_span(cur_addr, len_u8);

            if flow.terminates_block {
                for analyzed in flow.edges {
                    let follow = !analyzed.is_call_target || config.follow_calls;
                    if follow
                        && let (Some(target), Some(tctx)) =
                            (analyzed.edge.target, analyzed.edge.target_context)
                        && !stop_keys.is_some_and(|s| s.contains(&(target, tctx)))
                    {
                        pending_targets.push((target, tctx));
                    }
                    outgoing.push(analyzed.edge);
                }
                break;
            }

            cur_addr = Address::new(block_key.0.space, end_offset);
            let (painted_next, _, _) = apply_context_paints(view, cur_addr, next_ctx_raw);
            cur_ctx = painted_next;
        }

        if let (Some(first), Some(last)) = (insts.first(), insts.last()) {
            let start = first.decoded.addr.offset;
            let end = last.end_offset()?;
            let range = AddrRange::new(block_key.0.space, start, end)?;
            let id = state.alloc_block_id()?;
            for inst in &insts {
                let _prev = state
                    .inst_owner
                    .insert((inst.decoded.addr, inst.key.context), block_key);
            }
            let block = BasicBlock {
                id,
                range,
                insts,
                edges: outgoing,
            };
            let _prev = state.blocks.insert(block_key, block);
        }

        for target_key in pending_targets {
            state.enqueue(target_key);
        }
    }

    Ok(LiftedFunction {
        entry: entry_addr,
        entry_context: entry_ctx,
        blocks: state.blocks,
        diagnostics: state.diagnostics,
    })
}

/// Lift every [`gndli_core::Function`] registered in `view` in ascending [`FuncId`] order.
pub fn lift_program_functions<D: Decoder + ?Sized, C: LiftCache + ?Sized>(
    lifter: &Lifter<D, C>,
    view: &ProgramView,
) -> Result<BTreeMap<FuncId, LiftedFunction>, LiftError> {
    let mut out = BTreeMap::new();
    for func in view.functions() {
        let lifted = lift_function(lifter, view, func.entry, None)?;
        let _prev = out.insert(func.id, lifted);
    }
    Ok(out)
}

/// Compute a deterministic [`FunctionSig`] (`gndli-loader::fid`) from a recovered
/// [`LiftedFunction`] and its backing [`ProgramView`].
#[must_use]
pub fn compute_function_sig(
    func: &LiftedFunction,
    view: &ProgramView,
    mask_rules: &[MaskRule],
) -> FunctionSig {
    let mut bytes: Vec<u8> = Vec::new();
    let mut mnemonics: Vec<&str> = Vec::new();
    let mut edge_hist: BTreeMap<u16, u32> = BTreeMap::new();
    let mut call_target_count = 0u32;

    for block in func.blocks.values() {
        for inst in &block.insts {
            let avail = view
                .memory()
                .read_available(inst.decoded.addr, usize::from(inst.decoded.len));
            bytes.extend_from_slice(&avail);
            mnemonics.push(inst.decoded.mnemonic.as_str());
        }
        let has_call_fallthrough = block
            .edges
            .iter()
            .any(|edge| edge.kind == CfgEdgeKind::CallFallthrough);
        for edge in &block.edges {
            let count = edge_hist.entry(edge.kind.tag()).or_insert(0);
            *count = count.saturating_add(1);
            if edge.kind == CfgEdgeKind::Call
                || (edge.kind == CfgEdgeKind::Indirect && has_call_fallthrough)
            {
                call_target_count = call_target_count.saturating_add(1);
            }
        }
    }

    let cfg_edge_counts: Vec<(u16, u32)> = edge_hist.into_iter().collect();
    FunctionSig::compute(&FunctionSigInput {
        bytes: &bytes,
        mask_rules,
        mnemonics: &mnemonics,
        cfg_edge_counts: &cfg_edge_counts,
        call_target_count,
        string_ref_count: 0,
    })
}

struct CfgBuilder {
    next_block_id: u64,
    max_inst_len: u8,
    total_insns: usize,
    reported_max_blocks: bool,
    reported_max_insns: bool,
    blocks: BTreeMap<BlockKey, BasicBlock>,
    inst_owner: FastMap<BlockKey, BlockKey>,
    spans: BTreeMap<(AddressSpaceId, u64), u8>,
    reported_overlaps: FastSet<Address>,
    queued: FastSet<BlockKey>,
    worklist: VecDeque<BlockKey>,
    diagnostics: Vec<LiftDiagnostic>,
}

impl CfgBuilder {
    fn new(max_inst_len: u8) -> Self {
        Self {
            next_block_id: 1,
            max_inst_len,
            total_insns: 0,
            reported_max_blocks: false,
            reported_max_insns: false,
            blocks: BTreeMap::new(),
            inst_owner: new_fast_map(),
            spans: BTreeMap::new(),
            reported_overlaps: new_fast_set(),
            queued: new_fast_set(),
            worklist: VecDeque::new(),
            diagnostics: Vec::new(),
        }
    }

    fn alloc_block_id(&mut self) -> Result<BlockId, LiftError> {
        let id = self.next_block_id;
        self.next_block_id = id.checked_add(1).ok_or(LiftError::BlockIdOverflow)?;
        Ok(BlockId(id))
    }

    fn enqueue(&mut self, key: BlockKey) {
        if self.queued.insert(key) {
            self.worklist.push_back(key);
        }
    }

    fn pop_next(&mut self) -> Option<BlockKey> {
        self.worklist.pop_front()
    }

    fn record_max_blocks(&mut self, addr: Address, limit: usize) {
        if !self.reported_max_blocks {
            self.reported_max_blocks = true;
            self.diagnostics.push(LiftDiagnostic::new(
                LiftDiagnosticKind::MaxBlocksReached,
                addr,
                format!("reached max_blocks limit ({limit})"),
            ));
        }
    }

    fn record_max_insns(&mut self, addr: Address, limit: usize) {
        if !self.reported_max_insns {
            self.reported_max_insns = true;
            self.diagnostics.push(LiftDiagnostic::new(
                LiftDiagnosticKind::MaxInsnsReached,
                addr,
                format!("reached max_total_insns limit ({limit})"),
            ));
        }
    }

    fn record_span(&mut self, addr: Address, len: u8) {
        let entry = self.spans.entry((addr.space, addr.offset)).or_insert(len);
        if len > *entry {
            *entry = len;
        }
        if len > self.max_inst_len {
            self.max_inst_len = len;
        }
    }

    fn check_overlap(&mut self, addr: Address, len: u8) {
        if self.spans.is_empty() || self.reported_overlaps.contains(&addr) {
            return;
        }
        let new_end = addr.offset.saturating_add(u64::from(len));
        // Case 1: an existing instruction starts strictly before `addr` and covers `addr`.
        let scan_start = addr.offset.saturating_sub(u64::from(self.max_inst_len));
        for (&(_space, start), &existing_len) in self
            .spans
            .range((addr.space, scan_start)..(addr.space, addr.offset))
        {
            let existing_end = start.saturating_add(u64::from(existing_len));
            if start < addr.offset && addr.offset < existing_end {
                let _inserted = self.reported_overlaps.insert(addr);
                self.diagnostics.push(LiftDiagnostic::new(
                    LiftDiagnosticKind::OverlappingInstruction,
                    addr,
                    format!(
                        "control flow targets offset {addr}, strictly inside instruction at {start:#x} (len {existing_len})"
                    ),
                ));
                return;
            }
        }
        // Case 2: this instruction starts before an existing instruction and overlaps into it.
        if let Some(after_addr) = addr.offset.checked_add(1)
            && after_addr < new_end
            && let Some((&(_space, start), &existing_len)) = self
                .spans
                .range((addr.space, after_addr)..(addr.space, new_end))
                .next()
        {
            let _inserted = self.reported_overlaps.insert(addr);
            self.diagnostics.push(LiftDiagnostic::new(
                LiftDiagnosticKind::OverlappingInstruction,
                addr,
                format!(
                    "instruction at {addr} (len {len}) overlaps instruction at {start:#x} (len {existing_len})"
                ),
            ));
        }
    }

    fn split_block_at(
        &mut self,
        owner_key: BlockKey,
        split_key: BlockKey,
    ) -> Result<(), LiftError> {
        let Some(mut head) = self.blocks.remove(&owner_key) else {
            return Ok(());
        };
        let Some(split_idx) = head
            .insts
            .iter()
            .position(|inst| inst.decoded.addr == split_key.0 && inst.key.context == split_key.1)
        else {
            let _restored = self.blocks.insert(owner_key, head);
            return Ok(());
        };
        if split_idx == 0 {
            let _restored = self.blocks.insert(owner_key, head);
            return Ok(());
        }

        let tail_insts = head.insts.split_off(split_idx);
        let tail_edges = std::mem::replace(
            &mut head.edges,
            vec![CfgEdge {
                kind: CfgEdgeKind::Fallthrough,
                target: Some(split_key.0),
                target_context: Some(split_key.1),
            }],
        );

        let head_end = match head.insts.last() {
            Some(last) => last.end_offset()?,
            None => head.range.start,
        };
        let tail_end = head.range.end;
        head.range = AddrRange::new(head.range.space, head.range.start, head_end)?;

        let tail_range = AddrRange::new(split_key.0.space, split_key.0.offset, tail_end)?;
        let tail_id = self.alloc_block_id()?;
        for inst in &tail_insts {
            let _updated = self
                .inst_owner
                .insert((inst.decoded.addr, inst.key.context), split_key);
        }
        let tail = BasicBlock {
            id: tail_id,
            range: tail_range,
            insts: tail_insts,
            edges: tail_edges,
        };

        let _prev_head = self.blocks.insert(owner_key, head);
        let _prev_tail = self.blocks.insert(split_key, tail);
        Ok(())
    }
}
