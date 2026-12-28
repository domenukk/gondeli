//! Cache-backed single-instruction and function [`Lifter`] plus fixup splicing.

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, FastMap, FuncId, MemoryImage, ProgramView,
    new_fast_map,
};
use gndli_sleigh::{
    CallFixup, CallOtherFixup, CompiledIsa, ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst,
    PcodeOp, SystemOverlaySpec,
};

use crate::cache::LiftCache;
use crate::cfg::{lift_function, lift_program_functions, resolve_entry_context};
use crate::error::LiftError;
use crate::flow::{map_target_address, normalize_arm_interwork, resolve_relative_op};
use crate::model::{LiftConfig, LiftStats, LiftedFunction, LiftedInst};

/// Cache-backed P-Code lifter parameterized over a [`Decoder`] and [`LiftCache`].
///
/// Both the decoder and cache are held behind [`Arc`], so `Lifter` is cheaply [`Clone`],
/// `Send`, and `Sync`, and supports unsized trait objects via [`Lifter::from_arcs`].
#[derive(Debug)]
pub struct Lifter<D: Decoder + ?Sized, C: LiftCache + ?Sized> {
    decoder: Arc<D>,
    cache: Arc<C>,
    config: LiftConfig,
    overlay: Option<SystemOverlaySpec>,
    call_fixups: Vec<CallFixup>,
    call_other_fixups: Vec<CallOtherFixup>,
}

impl<D: Decoder + ?Sized, C: LiftCache + ?Sized> Clone for Lifter<D, C> {
    fn clone(&self) -> Self {
        Self {
            decoder: Arc::clone(&self.decoder),
            cache: Arc::clone(&self.cache),
            config: self.config,
            overlay: self.overlay.clone(),
            call_fixups: self.call_fixups.clone(),
            call_other_fixups: self.call_other_fixups.clone(),
        }
    }
}

impl<D: Decoder, C: LiftCache> Lifter<D, C> {
    /// Construct a [`Lifter`] owning `decoder` and `cache` (wrapped in [`Arc`]).
    #[must_use]
    pub fn new(decoder: D, cache: C) -> Self {
        Self::from_arcs(Arc::new(decoder), Arc::new(cache))
    }
}

impl<C: LiftCache> Lifter<CompiledIsa, C> {
    /// Construct a [`Lifter`] from a shared [`CompiledIsa`] and owned `cache`, automatically
    /// attaching the ISA's [`SystemOverlaySpec`], `callfixup`s, and `callotherfixup`s.
    #[must_use]
    pub fn from_compiled_isa(isa: Arc<CompiledIsa>, cache: C) -> Self {
        Self::from_compiled_isa_arc(isa, Arc::new(cache))
    }
}

impl<C: LiftCache + ?Sized> Lifter<CompiledIsa, C> {
    /// Construct a [`Lifter`] from a shared [`CompiledIsa`] and shared `cache`, automatically
    /// attaching the ISA's [`SystemOverlaySpec`], `callfixup`s, and `callotherfixup`s.
    #[must_use]
    pub fn from_compiled_isa_arc(isa: Arc<CompiledIsa>, cache: Arc<C>) -> Self {
        let overlay = isa.overlay().clone();
        let call_fixups = isa.call_fixups().to_vec();
        let call_other_fixups = isa.call_other_fixups().to_vec();
        Self {
            decoder: isa,
            cache,
            config: LiftConfig::default(),
            overlay: Some(overlay),
            call_fixups,
            call_other_fixups,
        }
    }
}

impl<D: Decoder + ?Sized, C: LiftCache + ?Sized> Lifter<D, C> {
    /// Construct a [`Lifter`] from shared `Arc<D>` and `Arc<C>` handles.
    #[must_use]
    pub fn from_arcs(decoder: Arc<D>, cache: Arc<C>) -> Self {
        Self {
            decoder,
            cache,
            config: LiftConfig::default(),
            overlay: None,
            call_fixups: Vec::new(),
            call_other_fixups: Vec::new(),
        }
    }

    /// Override the [`LiftConfig`] bounds and feature toggles.
    #[must_use]
    pub const fn with_config(mut self, config: LiftConfig) -> Self {
        self.config = config;
        self
    }

    /// Attach a [`SystemOverlaySpec`] used for `CALLOTHER` fidelity tagging and overlay fixups.
    #[must_use]
    pub fn with_overlay(mut self, overlay: SystemOverlaySpec) -> Self {
        self.overlay = Some(overlay);
        self
    }

    /// Attach `.cspec` `<callfixup>` descriptors.
    #[must_use]
    pub fn with_call_fixups(mut self, fixups: Vec<CallFixup>) -> Self {
        self.call_fixups = fixups;
        self
    }

    /// Attach `.cspec` `<callotherfixup>` descriptors.
    #[must_use]
    pub fn with_call_other_fixups(mut self, fixups: Vec<CallOtherFixup>) -> Self {
        self.call_other_fixups = fixups;
        self
    }

    /// Borrow the underlying decoder.
    #[must_use]
    pub fn decoder(&self) -> &D {
        &self.decoder
    }

    /// Clone the underlying decoder [`Arc`].
    #[must_use]
    pub fn decoder_arc(&self) -> Arc<D> {
        Arc::clone(&self.decoder)
    }

    /// Borrow the underlying cache.
    #[must_use]
    pub fn cache(&self) -> &C {
        &self.cache
    }

    /// Clone the underlying cache [`Arc`].
    #[must_use]
    pub fn cache_arc(&self) -> Arc<C> {
        Arc::clone(&self.cache)
    }

    /// Return the active [`LiftConfig`].
    #[must_use]
    pub const fn config(&self) -> LiftConfig {
        self.config
    }

    /// Borrow the attached [`SystemOverlaySpec`], if any.
    #[must_use]
    pub fn overlay(&self) -> Option<&SystemOverlaySpec> {
        self.overlay.as_ref()
    }

    /// Borrow the attached [`CallFixup`] list.
    #[must_use]
    pub fn call_fixups(&self) -> &[CallFixup] {
        &self.call_fixups
    }

    /// Borrow the attached [`CallOtherFixup`] list.
    #[must_use]
    pub fn call_other_fixups(&self) -> &[CallOtherFixup] {
        &self.call_other_fixups
    }

    /// Return current statistics from the attached [`LiftCache`].
    #[must_use]
    pub fn cache_stats(&self) -> LiftStats {
        self.cache.stats()
    }

    /// Resolve the default entry context for `entry` in `view` (`.pspec` defaults + `ContextPaint`).
    #[must_use]
    pub fn resolve_entry_context(
        &self,
        view: &ProgramView,
        entry: Address,
    ) -> (Address, ContextState) {
        resolve_entry_context(self, view, entry)
    }

    /// Lift a single instruction at `(addr, ctx)` from `mem`, consulting and updating the cache.
    ///
    /// When [`LiftConfig::apply_fixups`] is enabled, matching `callotherfixup` and overlay P-Code
    /// replacements are spliced into the returned copy (the cache stores the raw decoded output).
    pub fn lift_insn(
        &self,
        mem: &MemoryImage,
        addr: Address,
        ctx: ContextState,
    ) -> Result<LiftedInst, LiftError> {
        let isa = self.decoder.isa_info();
        let max_len = usize::from(isa.max_inst_len.max(1));
        let window = mem.read_available(addr, max_len);
        if window.is_empty() {
            return Err(LiftError::Unmapped(addr));
        }
        let spec_digest = self.decoder.spec_digest();

        let mut lifted = if let Some(hit) =
            self.cache
                .get_verified(spec_digest, addr, ctx, &mut |peek_addr, peek_len| {
                    if peek_addr == addr && window.len() >= peek_len {
                        Some(window[..peek_len].to_vec())
                    } else {
                        let fetched = mem.read_available(peek_addr, peek_len);
                        (fetched.len() == peek_len).then_some(fetched)
                    }
                }) {
            hit
        } else {
            let decoded = self
                .decoder
                .decode(addr, &window, ctx)
                .map_err(|source| LiftError::Decode { addr, source })?;
            let total_span = usize::from(decoded.len) + usize::from(decoded.delay_slot_bytes);
            let extended;
            let raw_slice: &[u8] = if total_span > window.len() {
                extended = mem.read_available(addr, total_span);
                &extended
            } else {
                &window
            };
            let inst = LiftedInst::from_decoded(spec_digest, ctx, raw_slice, decoded)?;
            // Only cache entries whose entire span (including any delay slot) was mapped and
            // hashed; truncated delay slots remain uncached so subsequent mappings are observed.
            if usize::from(inst.key.bytes_len) == total_span {
                self.cache.put(inst.clone());
            }
            inst
        };

        if self.config.apply_fixups {
            let _applied = apply_callotherfixups(
                &mut lifted.decoded,
                isa,
                self.overlay.as_ref(),
                &self.call_other_fixups,
            );
        }
        Ok(lifted)
    }

    /// Lift a single instruction from `view`, applying both `callotherfixup` and
    /// `ProgramView`-aware `callfixup` replacements when [`LiftConfig::apply_fixups`] is enabled.
    pub fn lift_insn_in_view(
        &self,
        view: &ProgramView,
        addr: Address,
        ctx: ContextState,
    ) -> Result<LiftedInst, LiftError> {
        let mut lifted = self.lift_insn(view.memory(), addr, ctx)?;
        if self.config.apply_fixups && !self.call_fixups.is_empty() {
            let _applied = apply_callfixups(
                &mut lifted.decoded,
                view,
                self.decoder.isa_info(),
                &self.call_fixups,
            );
        }
        Ok(lifted)
    }

    /// Recover the CFG for a single function starting at `entry`.
    pub fn lift_function(
        &self,
        view: &ProgramView,
        entry: Address,
        entry_context: Option<ContextState>,
    ) -> Result<LiftedFunction, LiftError> {
        lift_function(self, view, entry, entry_context)
    }

    /// Recover the CFG for every [`gndli_core::Function`] registered in `view`.
    pub fn lift_program_functions(
        &self,
        view: &ProgramView,
    ) -> Result<BTreeMap<FuncId, LiftedFunction>, LiftError> {
        lift_program_functions(self, view)
    }
}

/// Splice matching `.cspec` [`CallFixup`] `compiled_ops` into direct `Call` ops of `inst`,
/// adjusting intra-instruction relative `Constant`-space branch deltas to preserve targets.
///
/// Returns the number of call sites replaced.
pub fn apply_callfixups(
    inst: &mut DecodedInst,
    view: &ProgramView,
    isa: &IsaInfo,
    fixups: &[CallFixup],
) -> usize {
    if fixups.is_empty() || inst.ops.is_empty() {
        return 0;
    }
    let mut replacements: FastMap<usize, Vec<PcodeInst>> = new_fast_map();
    for (idx, op) in inst.ops.iter().enumerate() {
        if op.op != PcodeOp::Call {
            continue;
        }
        let Some(&target_vn) = op.inputs.first() else {
            continue;
        };
        let mapped = map_target_address(isa, view, inst.addr.space, target_vn);
        let (target_addr, _, _) = normalize_arm_interwork(isa, mapped, isa.default_context);

        let matched = if let Some(fixup_ref) = view.call_fixup(target_addr) {
            fixups
                .iter()
                .find(|f| f.name == fixup_ref.fixup_name)
                .and_then(|f| f.compiled_ops.as_ref())
        } else {
            find_callfixup_by_name(view, target_addr, fixups)
        };

        if let Some(ops) = matched {
            let _prev = replacements.insert(idx, ops.clone());
        }
    }
    let count = replacements.len();
    if count > 0 {
        inst.ops = splice_ops(&inst.ops, isa, &replacements);
    }
    count
}

fn find_callfixup_by_name<'a>(
    view: &ProgramView,
    target: Address,
    fixups: &'a [CallFixup],
) -> Option<&'a Vec<PcodeInst>> {
    if let Some(func) = view.function_at(target)
        && let Some(ops) = fixups
            .iter()
            .find(|f| f.targets.iter().any(|t| t == &func.name))
            .and_then(|f| f.compiled_ops.as_ref())
    {
        return Some(ops);
    }
    for sym in view.symbols_at(target) {
        if let Some(ops) = fixups
            .iter()
            .find(|f| f.targets.iter().any(|t| t == &sym.name))
            .and_then(|f| f.compiled_ops.as_ref())
        {
            return Some(ops);
        }
    }
    None
}

/// Splice matching [`CallOtherFixup`] (or [`SystemOverlaySpec`] `fixup_pcode`) replacements into
/// `CallOther` ops of `inst`, preserving intra-instruction relative branch deltas.
///
/// Explicit `fixups` entries take precedence over overlay entries. Returns the number of replaced
/// `CallOther` operations.
pub fn apply_callotherfixups(
    inst: &mut DecodedInst,
    isa: &IsaInfo,
    overlay: Option<&SystemOverlaySpec>,
    fixups: &[CallOtherFixup],
) -> usize {
    if inst.ops.is_empty() || (fixups.is_empty() && overlay.is_none()) {
        return 0;
    }
    let mut replacements: FastMap<usize, Vec<PcodeInst>> = new_fast_map();
    for (idx, op) in inst.ops.iter().enumerate() {
        if op.op != PcodeOp::CallOther {
            continue;
        }
        let Some(uid) = op.user_op else {
            continue;
        };
        let Some(name) = isa.user_op_name(uid) else {
            continue;
        };
        let matched = fixups
            .iter()
            .find(|f| f.target_op == name)
            .and_then(|f| f.compiled_ops.as_ref())
            .or_else(|| {
                overlay
                    .and_then(|ovl| ovl.get(name))
                    .and_then(|entry| entry.fixup_pcode.as_ref())
            });
        if let Some(ops) = matched {
            let _prev = replacements.insert(idx, ops.clone());
        }
    }
    let count = replacements.len();
    if count > 0 {
        inst.ops = splice_ops(&inst.ops, isa, &replacements);
    }
    count
}

fn is_const_space(isa: &IsaInfo, space: AddressSpaceId) -> bool {
    space == isa.const_space
        || isa
            .space(space)
            .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant)
}

fn encode_signed_offset_widening(delta: isize, size: u32) -> (u64, u32) {
    let d = delta as i64;
    let mut target_size = size.clamp(1, 8);
    while target_size < 8 {
        let bits = target_size * 8;
        let min = -(1i64 << (bits - 1));
        let max = (1i64 << (bits - 1)) - 1;
        if d >= min && d <= max {
            break;
        }
        target_size = if target_size < 4 { 4 } else { 8 };
    }
    let raw = d as u64;
    let bits = target_size * 8;
    let masked = if bits == 64 {
        raw
    } else {
        raw & ((1u64 << bits) - 1)
    };
    (masked, target_size)
}

fn splice_ops(
    ops: &[PcodeInst],
    isa: &IsaInfo,
    replacements: &FastMap<usize, Vec<PcodeInst>>,
) -> Vec<PcodeInst> {
    let old_len = ops.len();
    let mut new_index = Vec::with_capacity(old_len + 1);
    let mut cursor = 0usize;
    for idx in 0..old_len {
        new_index.push(cursor);
        cursor += replacements.get(&idx).map_or(1, Vec::len);
    }
    new_index.push(cursor);

    let mut out = Vec::with_capacity(cursor);
    for (idx, op) in ops.iter().enumerate() {
        if let Some(rep) = replacements.get(&idx) {
            out.extend(rep.iter().cloned());
        } else {
            let mut cloned = op.clone();
            if matches!(cloned.op, PcodeOp::Branch | PcodeOp::CBranch)
                && let Some(first) = cloned.inputs.first_mut()
                && is_const_space(isa, first.space)
                && let Some(old_target) = resolve_relative_op(idx, *first, old_len)
            {
                let new_src = new_index[idx] as isize;
                let new_dst = new_index[old_target] as isize;
                let (encoded, widened_size) =
                    encode_signed_offset_widening(new_dst - new_src, first.size);
                first.offset = encoded;
                first.size = widened_size;
            }
            out.push(cloned);
        }
    }
    out
}
