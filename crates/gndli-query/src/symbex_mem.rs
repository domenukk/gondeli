//! Byte-accurate symbolic memory ([`SymMem`]) and `F1 -> F2 -> F3` emulator promotion.

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, FastMap, ProgramView, new_fast_map};
use gndli_emu::{EmuExit, Emulator};
use gndli_ir::{BinaryOp, MidFunc, SlotId, ValueId, ValueOrigin};

use crate::cwe::{Finding, FindingFidelity};
use crate::error::QueryError;
use crate::plt_stubs::PltTrace;
use crate::promote::SinkOracle;
use crate::simprocs::SimProcRegistry;
use crate::smt::{SymArena, SymBinaryOp, SymExprId};
use crate::symbex::Witness;

/// Maximum concrete/symbolic byte entries flushed when promoting a space to a `QF_ABV` array.
const MAX_ARRAY_FLUSH_BYTES: usize = 64;

/// Read-only concrete memory fallback consulted by [`SymMem::load_with_fallback`] when a
/// byte is absent from symbolic writes, seeded concrete bytes, and the optional [`ProgramView`].
pub(crate) trait MemFallback {
    fn read_u8(&self, addr: Address) -> Option<u8>;
}

pub(crate) struct ReadEnv<'a> {
    pub view: Option<&'a ProgramView>,
    pub fallback: Option<&'a dyn MemFallback>,
    pub simprocs: Option<&'a SimProcRegistry>,
}

pub(crate) struct SeededExploreCtx<'a> {
    pub view: Option<&'a ProgramView>,
    pub mem_fallback: Option<&'a dyn MemFallback>,
    pub callees: &'a BTreeMap<Address, &'a MidFunc>,
    pub init_env: Option<BTreeMap<ValueId, SymExprId>>,
    pub init_mem: Option<SymMem>,
}

impl<'a> SeededExploreCtx<'a> {
    pub(crate) fn plain(
        view: Option<&'a ProgramView>,
        callees: &'a BTreeMap<Address, &'a MidFunc>,
    ) -> Self {
        Self {
            view,
            mem_fallback: None,
            callees,
            init_env: None,
            init_mem: None,
        }
    }
}

/// Byte-accurate symbolic memory model with optional concrete byte fallback and lazy `QF_ABV`
/// symbolic array backing for non-constant address accesses.
#[derive(Clone, Debug, Default)]
pub struct SymMem {
    big_endian: bool,
    bytes: FastMap<(AddressSpaceId, u64), SymExprId>,
    slots: FastMap<(SlotId, u32), SymExprId>,
    concrete: FastMap<(AddressSpaceId, u64), u8>,
    arrays: FastMap<AddressSpaceId, SymExprId>,
}

impl SymMem {
    /// Construct an empty symbolic memory with the given endianness.
    #[must_use]
    pub fn new(big_endian: bool) -> Self {
        Self {
            big_endian,
            bytes: new_fast_map(),
            slots: new_fast_map(),
            concrete: new_fast_map(),
            arrays: new_fast_map(),
        }
    }

    /// Take the current frame's promoted stack-slot map (used when entering an inlined callee).
    pub(crate) fn take_slots(&mut self) -> FastMap<(SlotId, u32), SymExprId> {
        core::mem::take(&mut self.slots)
    }

    /// Restore a caller's promoted stack-slot map upon return from an inlined callee.
    pub(crate) fn restore_slots(&mut self, slots: FastMap<(SlotId, u32), SymExprId>) {
        self.slots = slots;
    }
}

#[derive(Clone)]
pub(crate) struct CallFrame {
    pub caller_addr: Option<Address>,
    pub resume_bb: gndli_core::BlockId,
    pub resume_eff_idx: usize,
    pub saved_env: FastMap<ValueId, SymExprId>,
    pub saved_rets: Vec<ValueId>,
    pub saved_slots: FastMap<(SlotId, u32), SymExprId>,
    pub saved_edges: FastMap<(gndli_core::BlockId, gndli_core::BlockId), usize>,
}

/// Restore a caller's saved register environment, binding return value `ret_val` if provided.
pub(crate) fn bind_caller_returns(
    caller: &MidFunc,
    saved_rets: Vec<ValueId>,
    ret_val: Option<SymExprId>,
    arena: &mut SymArena,
    env: &mut FastMap<ValueId, SymExprId>,
    fresh: &mut u32,
) -> Result<(), QueryError> {
    for (idx, r) in saved_rets.into_iter().enumerate() {
        let bits = caller.values.get(r.index()).map_or(64, |v| v.bits);
        let sym = if idx == 0
            && let Some(rv) = ret_val
        {
            arena.zext(bits, rv)?
        } else {
            let name = format!("iret_{idx}_{}", *fresh);
            *fresh = fresh.saturating_add(1);
            arena.var(name, bits)?
        };
        let _prev = env.insert(r, sym);
    }
    Ok(())
}

/// Build the initial symbolic variable environment for a root function.
pub(crate) fn build_root_env(
    func: &MidFunc,
    stack_base: u64,
    arena: &mut SymArena,
) -> Result<FastMap<ValueId, SymExprId>, QueryError> {
    let mut env = new_fast_map();
    for (idx, &vid) in func.params.iter().enumerate() {
        let bits = func.values.get(vid.index()).map_or(64, |v| v.bits);
        let _prev = env.insert(vid, arena.var(format!("param_{idx}"), bits)?);
    }
    for (idx, info) in func.values.iter().enumerate() {
        let vid = ValueId(idx as u32);
        if env.contains_key(&vid) {
            continue;
        }
        match info.origin {
            ValueOrigin::Param(p) => {
                let _prev = env.insert(vid, arena.var(format!("param_{p}"), info.bits)?);
            }
            ValueOrigin::LiveIn(vn) if func.sp_reg.is_some_and(|sp| sp == vn) => {
                let _prev = env.insert(vid, arena.bv_const(info.bits, u128::from(stack_base))?);
            }
            ValueOrigin::LiveIn(vn) => {
                let name = format!("livein_s{}_{:x}", vn.space.0, vn.offset);
                let _prev = env.insert(vid, arena.var(name, info.bits)?);
            }
            _ => {}
        }
    }
    Ok(env)
}

/// Build the initial symbolic variable environment for an inlined `callee` call frame.
pub(crate) fn build_callee_env(
    callee: &MidFunc,
    sym_args: &[SymExprId],
    call_stack_base: u64,
    arena: &mut SymArena,
    fresh: &mut u32,
) -> Result<FastMap<ValueId, SymExprId>, QueryError> {
    let mut env = new_fast_map();
    for (idx, &vid) in callee.params.iter().enumerate() {
        let bits = callee.values.get(vid.index()).map_or(64, |v| v.bits);
        let sym = if let Some(&a) = sym_args.get(idx) {
            arena.zext(bits, a)?
        } else {
            let name = format!("carg_{idx}_{}", *fresh);
            *fresh = fresh.saturating_add(1);
            arena.var(name, bits)?
        };
        env.insert(vid, sym);
    }
    for (idx, info) in callee.values.iter().enumerate() {
        let vid = ValueId(idx as u32);
        if env.contains_key(&vid) {
            continue;
        }
        match info.origin {
            ValueOrigin::Param(p) => {
                let sym = if let Some(&a) = sym_args.get(p) {
                    arena.zext(info.bits, a)?
                } else {
                    let name = format!("carg_{p}_{}", *fresh);
                    *fresh = fresh.saturating_add(1);
                    arena.var(name, info.bits)?
                };
                env.insert(vid, sym);
            }
            ValueOrigin::LiveIn(vn) if callee.sp_reg.is_some_and(|sp| sp == vn) => {
                env.insert(vid, arena.bv_const(info.bits, u128::from(call_stack_base))?);
            }
            ValueOrigin::LiveIn(_) => {}
            _ => {}
        }
    }
    Ok(env)
}

pub(crate) const fn map_binary_op(op: BinaryOp) -> Option<SymBinaryOp> {
    match op {
        BinaryOp::Add => Some(SymBinaryOp::Add),
        BinaryOp::Sub => Some(SymBinaryOp::Sub),
        BinaryOp::Mul => Some(SymBinaryOp::Mul),
        BinaryOp::UDiv => Some(SymBinaryOp::UDiv),
        BinaryOp::SDiv => Some(SymBinaryOp::SDiv),
        BinaryOp::URem => Some(SymBinaryOp::URem),
        BinaryOp::SRem => Some(SymBinaryOp::SRem),
        BinaryOp::BitAnd => Some(SymBinaryOp::BitAnd),
        BinaryOp::BitOr => Some(SymBinaryOp::BitOr),
        BinaryOp::BitXor => Some(SymBinaryOp::BitXor),
        BinaryOp::Shl => Some(SymBinaryOp::Shl),
        BinaryOp::LShr => Some(SymBinaryOp::LShr),
        BinaryOp::AShr => Some(SymBinaryOp::AShr),
        BinaryOp::Eq => Some(SymBinaryOp::Eq),
        BinaryOp::Ne => Some(SymBinaryOp::Ne),
        BinaryOp::ULt => Some(SymBinaryOp::ULt),
        BinaryOp::ULe => Some(SymBinaryOp::ULe),
        BinaryOp::UGt => Some(SymBinaryOp::UGt),
        BinaryOp::UGe => Some(SymBinaryOp::UGe),
        BinaryOp::SLt => Some(SymBinaryOp::SLt),
        BinaryOp::SLe => Some(SymBinaryOp::SLe),
        BinaryOp::SGt => Some(SymBinaryOp::SGt),
        BinaryOp::SGe => Some(SymBinaryOp::SGe),
        BinaryOp::BoolAnd => Some(SymBinaryOp::BoolAnd),
        BinaryOp::BoolOr => Some(SymBinaryOp::BoolOr),
        _ => None,
    }
}

impl SymMem {
    fn ensure_array(
        &mut self,
        arena: &mut SymArena,
        space: AddressSpaceId,
    ) -> Result<SymExprId, QueryError> {
        if let Some(&arr) = self.arrays.get(&space) {
            return Ok(arr);
        }
        let mut arr = arena.array_var(format!("mem_s{}", space.0))?;
        let mut flushed = 0usize;
        let mut conc_entries: Vec<(u64, u8)> = self
            .concrete
            .iter()
            .filter(|&(&(sp, off), _)| sp == space && !self.bytes.contains_key(&(sp, off)))
            .map(|(&(_, off), &b)| (off, b))
            .collect();
        conc_entries.sort_unstable_by_key(|&(off, _)| off);
        for (off, b) in conc_entries {
            if flushed >= MAX_ARRAY_FLUSH_BYTES {
                break;
            }
            let k = arena.bv_const(64, u128::from(off))?;
            let v = arena.bv_const(8, u128::from(b))?;
            arr = arena.store(arr, k, v)?;
            flushed += 1;
        }
        let mut sym_entries: Vec<(u64, SymExprId)> = self
            .bytes
            .iter()
            .filter(|&(&(sp, _), _)| sp == space)
            .map(|(&(_, off), &sym)| (off, sym))
            .collect();
        sym_entries.sort_unstable_by_key(|&(off, _)| off);
        for (off, sym) in sym_entries {
            if flushed >= MAX_ARRAY_FLUSH_BYTES {
                break;
            }
            let k = arena.bv_const(64, u128::from(off))?;
            arr = arena.store(arr, k, sym)?;
            flushed += 1;
        }
        self.arrays.insert(space, arr);
        Ok(arr)
    }

    /// Store a `size`-byte symbolic value `val` at a symbolic address `base_addr` using `QF_ABV`.
    pub fn store_sym(
        &mut self,
        arena: &mut SymArena,
        space: AddressSpaceId,
        base_addr: SymExprId,
        size: u32,
        val: SymExprId,
    ) -> Result<(), QueryError> {
        let mut arr = self.ensure_array(arena, space)?;
        let count = size.clamp(1, 16);
        let wide_bits = (count * 8) as u16;
        let v = arena.zext(wide_bits, val)?;
        let base64 = arena.zext(64, base_addr)?;
        for i in 0..count {
            let bit_idx = if self.big_endian {
                (count - 1 - i) * 8
            } else {
                i * 8
            };
            let byte = arena.extract(bit_idx as u16, 8, v)?;
            let off = arena.bv_const(64, u128::from(i))?;
            let idx = arena.binary(SymBinaryOp::Add, base64, off)?;
            arr = arena.store(arr, idx, byte)?;
        }
        self.arrays.insert(space, arr);
        Ok(())
    }

    /// Load a `size`-byte symbolic value from a symbolic address `base_addr` using `QF_ABV`.
    pub fn load_sym(
        &mut self,
        arena: &mut SymArena,
        space: AddressSpaceId,
        base_addr: SymExprId,
        size: u32,
    ) -> Result<SymExprId, QueryError> {
        let arr = self.ensure_array(arena, space)?;
        let count = size.clamp(1, 16);
        let base64 = arena.zext(64, base_addr)?;
        let mut acc: Option<SymExprId> = None;
        for i in 0..count {
            let byte_pos = if self.big_endian { i } else { count - 1 - i };
            let off = arena.bv_const(64, u128::from(byte_pos))?;
            let idx = arena.binary(SymBinaryOp::Add, base64, off)?;
            let byte_expr = arena.select(arr, idx)?;
            acc = Some(match acc {
                None => byte_expr,
                Some(hi) => arena.concat(hi, byte_expr)?,
            });
        }
        acc.ok_or_else(|| QueryError::SolverError("zero-byte symbolic load".to_string()))
    }

    /// Seed concrete fallback bytes from a `ProgramView` read-only slice (or synthetic buffer).
    pub fn write_concrete(&mut self, addr: Address, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            if let Some(off) = addr.offset.checked_add(i as u64) {
                self.concrete.insert((addr.space, off), b);
            }
        }
    }

    /// Store a `size`-byte symbolic value `val` at `(space, base_addr)`.
    pub fn store(
        &mut self,
        arena: &mut SymArena,
        space: AddressSpaceId,
        base_addr: u64,
        size: u32,
        val: SymExprId,
    ) -> Result<(), QueryError> {
        let count = size.clamp(1, 16);
        let wide_bits = (count * 8) as u16;
        let v = if arena.bits(val) < wide_bits {
            arena.zext(wide_bits, val)?
        } else {
            val
        };
        for i in 0..count {
            let bit_idx = if self.big_endian {
                (count - 1 - i) * 8
            } else {
                i * 8
            };
            let byte = arena.extract(bit_idx as u16, 8, v)?;
            if let Some(off) = base_addr.checked_add(u64::from(i)) {
                self.bytes.insert((space, off), byte);
                if let Some(&arr) = self.arrays.get(&space) {
                    let k = arena.bv_const(64, u128::from(off))?;
                    let updated = arena.store(arr, k, byte)?;
                    self.arrays.insert(space, updated);
                }
            }
        }
        Ok(())
    }

    /// Load a `size`-byte symbolic value from `(space, base_addr)`, returning `None` if any byte
    /// is unbacked by either symbolic writes or concrete memory.
    pub fn load(
        &self,
        arena: &mut SymArena,
        view: Option<&ProgramView>,
        space: AddressSpaceId,
        base_addr: u64,
        size: u32,
    ) -> Result<Option<SymExprId>, QueryError> {
        self.load_with_fallback(arena, view, None, space, base_addr, size)
    }

    /// Load a `size`-byte symbolic value from `(space, base_addr)` with an optional secondary
    /// read-only concrete memory fallback (e.g. a live [`gndli_emu::SoftMmu`] or snapshot slices).
    pub(crate) fn load_with_fallback(
        &self,
        arena: &mut SymArena,
        view: Option<&ProgramView>,
        fallback: Option<&dyn MemFallback>,
        space: AddressSpaceId,
        base_addr: u64,
        size: u32,
    ) -> Result<Option<SymExprId>, QueryError> {
        let count = size.clamp(1, 16);
        let arr_opt = self.arrays.get(&space).copied();
        let mut acc: Option<SymExprId> = None;
        for i in 0..count {
            let byte_pos = if self.big_endian { i } else { count - 1 - i };
            let Some(off) = base_addr.checked_add(u64::from(byte_pos)) else {
                return Ok(None);
            };
            let byte_expr = if let Some(arr) = arr_opt {
                let k = arena.bv_const(64, u128::from(off))?;
                arena.select(arr, k)?
            } else if let Some(&sym) = self.bytes.get(&(space, off)) {
                sym
            } else if let Some(&c) = self.concrete.get(&(space, off)) {
                arena.bv_const(8, u128::from(c))?
            } else if let Some(v) = view
                && let Ok(b) = v.read_u8(Address::new(space, off))
            {
                arena.bv_const(8, u128::from(b))?
            } else if let Some(fb) = fallback
                && let Some(b) = fb.read_u8(Address::new(space, off))
            {
                arena.bv_const(8, u128::from(b))?
            } else {
                return Ok(None);
            };
            acc = Some(match acc {
                None => byte_expr,
                Some(hi) => arena.concat(hi, byte_expr)?,
            });
        }
        Ok(acc)
    }

    /// Store `size` bytes into a promoted [`SlotId`] starting at byte `offset`.
    pub fn store_slot(
        &mut self,
        arena: &mut SymArena,
        slot: SlotId,
        offset: u32,
        size: u32,
        val: SymExprId,
    ) -> Result<(), QueryError> {
        let count = size.clamp(1, 16);
        let wide_bits = (count * 8) as u16;
        let v = if arena.bits(val) < wide_bits {
            arena.zext(wide_bits, val)?
        } else {
            val
        };
        for i in 0..count {
            let bit_idx = if self.big_endian {
                (count - 1 - i) * 8
            } else {
                i * 8
            };
            let byte = arena.extract(bit_idx as u16, 8, v)?;
            self.slots.insert((slot, offset.saturating_add(i)), byte);
        }
        Ok(())
    }

    /// Load `size` bytes from a promoted [`SlotId`] starting at byte `offset`.
    pub fn load_slot(
        &self,
        arena: &mut SymArena,
        slot: SlotId,
        offset: u32,
        size: u32,
    ) -> Result<Option<SymExprId>, QueryError> {
        let count = size.clamp(1, 16);
        let mut acc: Option<SymExprId> = None;
        for i in 0..count {
            let byte_pos = if self.big_endian { i } else { count - 1 - i };
            let Some(&byte_expr) = self.slots.get(&(slot, offset.saturating_add(byte_pos))) else {
                return Ok(None);
            };
            acc = Some(match acc {
                None => byte_expr,
                Some(hi) => arena.concat(hi, byte_expr)?,
            });
        }
        Ok(acc)
    }
}

/// Attempt to promote a static [`Finding`] (`F1 -> F2 -> F3`) using a symbolic [`Witness`]
/// and concrete execution in [`Emulator`].
///
/// - A valid `Sat` [`Witness`] promotes `F0`/`F1` to `FindingFidelity::F2`.
/// - When `oracle` is `Some`, promotion to `FindingFidelity::F3` occurs **only** if concrete
///   execution triggers an `EmuExit::SanitizerTrap` or `oracle.check` returns `Some(reason)` —
///   mere reachability stays `F2`!
/// - When `oracle` is `None`, reaching `target_addr` (or a sanitizer trap) promotes to `F3`.
/// - The emulator snapshot, ASan-lite state, and prior breakpoint state are always restored.
pub fn promote_finding_with_emu<F>(
    finding: &Finding,
    witness: &Witness,
    emu: &mut Emulator,
    target_addr: Address,
    max_insns: u64,
    oracle: Option<&dyn SinkOracle>,
    apply_witness: F,
) -> Result<Finding, QueryError>
where
    F: FnOnce(&mut Emulator, &Witness) -> Result<(), QueryError>,
{
    let mut updated = finding.clone();
    if updated.fidelity < FindingFidelity::F2 {
        updated.fidelity = FindingFidelity::F2;
    }
    updated.evidence.push(format!(
        "smt:witness({} constraints, model={:?})",
        witness.path_constraints, witness.model
    ));

    let snap = emu.snapshot();
    let saved_asan = emu.asan_mut().map(|a| a.clone());
    let had_bp = emu.has_breakpoint(target_addr);
    let setup_res = apply_witness(emu, witness);
    let run_res = match setup_res {
        Ok(()) => {
            if !had_bp {
                emu.add_breakpoint(target_addr);
            }
            let exit = if emu.pc() == target_addr {
                EmuExit::Breakpoint(target_addr)
            } else {
                emu.run(max_insns)
            };
            let is_trap = matches!(exit, EmuExit::SanitizerTrap { .. });
            let reached = emu.pc() == target_addr
                || matches!(exit, EmuExit::Breakpoint(a) if a == target_addr)
                || is_trap;
            let oracle_msg = if let Some(orc) = oracle {
                if is_trap {
                    Some(format!("{exit}"))
                } else {
                    orc.check(emu, &PltTrace::default(), finding)
                }
            } else if reached {
                Some(format!("{exit} at {target_addr}"))
            } else {
                None
            };
            Ok((reached, oracle_msg, exit, emu.icount()))
        }
        Err(err) => Err(err),
    };

    emu.restore(&snap);
    emu.set_asan(saved_asan);
    if !had_bp {
        let _removed = emu.remove_breakpoint(target_addr);
    }

    let (reached, oracle_msg, exit, icount) = run_res?;
    if let Some(reason) = oracle_msg {
        if updated.fidelity < FindingFidelity::F3 {
            updated.fidelity = FindingFidelity::F3;
        }
        updated.evidence.push(format!(
            "emu:confirmed({reason}, exit={exit}, icount={icount})"
        ));
    } else if reached && oracle.is_some() {
        updated.evidence.push(format!(
            "emu:reached_no_oracle({exit}, target={target_addr}, icount={icount})"
        ));
    } else {
        updated.evidence.push(format!(
            "emu:not_reached({exit}, target={target_addr}, icount={icount})"
        ));
    }
    Ok(updated)
}
