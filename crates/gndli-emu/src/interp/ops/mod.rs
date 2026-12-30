//! Single P-Code operation execution and direct branch resolution for [`Emulator`].

use core::cmp::Ordering;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_sleigh::{DecodedInst, ExecutionFidelity, PcodeInst, PcodeOp, UserOpId};

use super::{BranchTransfer, Emulator};
use crate::error::{EmuExit, MemFaultKind};
use crate::float_ops::eval_float_op;
use crate::overlay_avx::{AvxOpIo, masked_store_spec};
use crate::overlay_avx_fp::{may_need_x86_float_fixup, try_exec_x86_float_fixup};
use crate::overlay_avx_gather::{exec_avx_gather, gather_spec};
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::value::{MAX_VALUE_BYTES, Value, sign_extend_u64, validate_width};

#[cfg(test)]
mod tests;

/// Maximum operand width in bytes forwarded to `CodeInjector::on_arith` (scalar `u64` lanes).
const MAX_ARITH_HOOK_BYTES: usize = 8;

/// Returns `true` for the wrapping P-Code arithmetic ops forwarded to `CodeInjector::on_arith`
/// so opt-in sanitizers (e.g. `UbsanChecker::set_check_signed_overflow`) can observe them.
#[inline]
const fn is_signed_overflow_candidate(op: PcodeOp) -> bool {
    matches!(op, PcodeOp::IntAdd | PcodeOp::IntSub | PcodeOp::IntMult)
}

pub(super) enum OpFlow {
    Next,
    JumpOp(usize),
    Branch(BranchTransfer),
    Exit(EmuExit),
}

#[derive(Clone, Copy)]
struct SpaceAccessInfo {
    kind: AddressSpaceKind,
    wordsize: u32,
    endian: Endianness,
}

/// Captures `(op1_sign, count, res_sign)` during x86 `SHR`/`SHRD` execution to compensate
/// for the swapped-branch bug in upstream `ia.sinc:2218,2223` (`shrflags`/`shrdflags`).
#[derive(Clone, Copy, Debug)]
pub(super) struct X86ShiftOfFixup {
    pub is_shrd: bool,
    pub prev_of: bool,
    pub width: usize,
    pub op1_sign: Option<bool>,
    pub count: u64,
    pub res_sign: Option<bool>,
}

impl Emulator {
    // HYGIENE: internal P-Code step helper carries per-instruction loop state without boxing
    #[expect(clippy::too_many_arguments)]
    pub(super) fn exec_pcode_op(
        &mut self,
        inst: &PcodeInst,
        decoded: &DecodedInst,
        op_idx: usize,
        inst_next: Address,
        allow_inst_start_loop: bool,
        is_exclusive_load: bool,
        pending_tmode: &mut Option<bool>,
        flush_icache: &mut bool,
        shift_fixup: &mut Option<X86ShiftOfFixup>,
    ) -> Result<OpFlow, EmuExit> {
        let addr = decoded.addr;
        // Zero-cost without an injector: the op match fails or the `injector` check short-circuits.
        let arith_pre_notified = is_signed_overflow_candidate(inst.op)
            && self.injector.is_some()
            && self.notify_side_effect_free_arith(inst, addr);
        if !self.shadow.mode().is_enabled()
            && shift_fixup.is_none()
            && self.try_exec_scalar_le(inst, addr)
        {
            return Ok(OpFlow::Next);
        }
        let op_count = decoded.ops.len();
        let req_in = |idx: usize| -> Result<Varnode, EmuExit> {
            inst.inputs.get(idx).copied().ok_or_else(|| {
                EmuExit::HostTrap(format!("{addr}: {:?} missing input[{idx}]", inst.op))
            })
        };
        let req_out = || -> Result<(Varnode, u8), EmuExit> {
            let vn = inst.output.ok_or_else(|| {
                EmuExit::HostTrap(format!("{addr}: {:?} missing output", inst.op))
            })?;
            let len = validate_width(vn.size as usize)
                .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?;
            Ok((vn, len))
        };

        match inst.op {
            PcodeOp::Copy => {
                let (out, out_len) = req_out()?;
                let src = self.read_operand(req_in(0)?, addr)?;
                let val = if src.len() == usize::from(out_len) {
                    src
                } else {
                    src.zext(out_len)
                };
                self.write_output(out, &val, addr)?;
            }
            PcodeOp::Load => {
                let (out, out_len) = req_out()?;
                let space_id = inst.target_space.ok_or_else(|| {
                    EmuExit::HostTrap(format!("{addr}: Load missing target_space"))
                })?;
                let sp = self.space_access_info(space_id, addr, "Load")?;
                if sp.kind == AddressSpaceKind::Constant {
                    return Err(EmuExit::MemFault {
                        addr,
                        kind: MemFaultKind::InvalidSpace,
                    });
                }
                let word_addr = self.read_operand(req_in(1)?, addr)?.as_u64();
                let byte_addr =
                    word_addr
                        .checked_mul(u64::from(sp.wordsize))
                        .ok_or(EmuExit::MemFault {
                            addr: Address::new(space_id, word_addr),
                            kind: MemFaultKind::AddressOverflow,
                        })?;
                let n = usize::from(out_len);
                let mut raw = [0u8; MAX_VALUE_BYTES];
                let target = Address::new(space_id, byte_addr);
                if sp.kind == AddressSpaceKind::Register || sp.kind == AddressSpaceKind::Unique {
                    self.cpu
                        .reg_file
                        .read_raw(space_id, byte_addr, &mut raw[..n]);
                } else {
                    self.read_mmu_bytes(target, &mut raw[..n], out.size, is_exclusive_load)?;
                }
                let val = Value::from_guest_bytes(&raw[..n], sp.endian)
                    .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?;
                self.write_output(out, &val, addr)?;
                if let Some(inj) = self.injector.as_deref_mut() {
                    inj.on_pcode_op(addr, inst, Some(target));
                }
                if self.shadow.mode().is_enabled() {
                    self.shadow.propagate_op(&self.info, inst, Some(target));
                }
                return Ok(OpFlow::Next);
            }
            PcodeOp::Store => {
                let space_id = inst.target_space.ok_or_else(|| {
                    EmuExit::HostTrap(format!("{addr}: Store missing target_space"))
                })?;
                let sp = self.space_access_info(space_id, addr, "Store")?;
                if sp.kind == AddressSpaceKind::Constant {
                    return Err(EmuExit::MemFault {
                        addr,
                        kind: MemFaultKind::InvalidSpace,
                    });
                }
                let word_addr = self.read_operand(req_in(1)?, addr)?.as_u64();
                let val_vn = req_in(2)?;
                let val = self.read_operand(val_vn, addr)?;
                let byte_addr =
                    word_addr
                        .checked_mul(u64::from(sp.wordsize))
                        .ok_or(EmuExit::MemFault {
                            addr: Address::new(space_id, word_addr),
                            kind: MemFaultKind::AddressOverflow,
                        })?;
                let n = val.len();
                let mut raw = [0u8; MAX_VALUE_BYTES];
                val.write_guest_bytes(&mut raw[..n], sp.endian);
                let target = Address::new(space_id, byte_addr);
                if sp.kind == AddressSpaceKind::Register || sp.kind == AddressSpaceKind::Unique {
                    if sp.kind == AddressSpaceKind::Register {
                        self.undo
                            .record_reg(&self.cpu.reg_file, space_id, byte_addr, n);
                    }
                    self.cpu.reg_file.write_raw(space_id, byte_addr, &raw[..n]);
                } else {
                    self.write_mmu_bytes(target, &raw[..n], val_vn.size)?;
                }
                if let Some(inj) = self.injector.as_deref_mut() {
                    inj.on_pcode_op(addr, inst, Some(target));
                }
                if self.shadow.mode().is_enabled() {
                    self.shadow.propagate_op(&self.info, inst, Some(target));
                }
                return Ok(OpFlow::Next);
            }
            PcodeOp::Branch => {
                return self.resolve_direct_branch(
                    req_in(0)?,
                    decoded,
                    op_idx,
                    op_count,
                    inst_next,
                    allow_inst_start_loop,
                    false,
                );
            }
            PcodeOp::CBranch => {
                let cond = self.read_operand(req_in(1)?, addr)?;
                if !cond.is_zero() {
                    return self.resolve_direct_branch(
                        req_in(0)?,
                        decoded,
                        op_idx,
                        op_count,
                        inst_next,
                        allow_inst_start_loop,
                        false,
                    );
                }
            }
            PcodeOp::BranchInd => {
                if let Some(inj) = self.injector.as_deref_mut() {
                    inj.on_pcode_op(addr, inst, None);
                }
                let tgt = self.read_operand(req_in(0)?, addr)?.as_u64();
                return Ok(OpFlow::Branch(BranchTransfer {
                    target: Address::new(self.info.default_space, tgt),
                    is_indirect: true,
                    is_call: false,
                    is_return: false,
                }));
            }
            PcodeOp::Call => {
                return self.resolve_direct_branch(
                    req_in(0)?,
                    decoded,
                    op_idx,
                    op_count,
                    inst_next,
                    false,
                    true,
                );
            }
            PcodeOp::CallInd => {
                if let Some(inj) = self.injector.as_deref_mut() {
                    inj.on_pcode_op(addr, inst, None);
                }
                let tgt = self.read_operand(req_in(0)?, addr)?.as_u64();
                return Ok(OpFlow::Branch(BranchTransfer {
                    target: Address::new(self.info.default_space, tgt),
                    is_indirect: true,
                    is_call: true,
                    is_return: false,
                }));
            }
            PcodeOp::Return => {
                if let Some(inj) = self.injector.as_deref_mut() {
                    inj.on_pcode_op(addr, inst, None);
                }
                let tgt = self.read_operand(req_in(0)?, addr)?.as_u64();
                return Ok(OpFlow::Branch(BranchTransfer {
                    target: Address::new(self.info.default_space, tgt),
                    is_indirect: true,
                    is_call: false,
                    is_return: true,
                }));
            }
            PcodeOp::CallOther => {
                const INLINE_CALLOTHER_ARGS: usize = 4;
                let uid = inst.user_op.unwrap_or_else(|| {
                    UserOpId(inst.inputs.first().map_or(0, |v| v.offset as u32))
                });
                let nargs = inst.inputs.len().saturating_sub(1);
                let mut inline_args = [Value::zero(1); INLINE_CALLOTHER_ARGS];
                let mut heap_args = Vec::new();
                let args: &[Value] = if nargs <= INLINE_CALLOTHER_ARGS {
                    for (slot, &arg_vn) in inline_args[..nargs]
                        .iter_mut()
                        .zip(inst.inputs.iter().skip(1))
                    {
                        *slot = self.read_operand(arg_vn, addr)?;
                    }
                    &inline_args[..nargs]
                } else {
                    heap_args.reserve(nargs);
                    for &arg_vn in inst.inputs.iter().skip(1) {
                        heap_args.push(self.read_operand(arg_vn, addr)?);
                    }
                    &heap_args
                };
                let out_size = match inst.output {
                    Some(vn) => Some(
                        validate_width(vn.size as usize)
                            .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?,
                    ),
                    None => None,
                };
                let arg_varnodes = if inst.inputs.len() > 1 {
                    &inst.inputs[1..]
                } else {
                    &[]
                };
                let fallback_name: String;
                let name: &str = match self.info.user_op_name(uid) {
                    Some(s) => s,
                    None => {
                        fallback_name = format!("userop#{}", uid.0);
                        &fallback_name
                    }
                };
                let is_neon_zext = matches!(
                    name,
                    "NEON_uaddlv" | "NEON_saddlv" | "NEON_scvtf" | "NEON_ucvtf"
                ) || name.starts_with("NEON_f");
                if matches!(self.info.arch, ArchId::X86 | ArchId::X86_64)
                    && let Some(spec) = gather_spec(name)
                {
                    let mut io = EmuAvxIo { emu: self, addr };
                    exec_avx_gather(spec, inst, decoded, op_idx, &mut io)?;
                    return Ok(OpFlow::Next);
                }
                let masked_store = masked_store_spec(name);
                let vex_hi_vn = inst.output.and_then(|out_vn| {
                    crate::overlay_avx::vex_zero_extend_upper_varnode(&self.info, name, out_vn)
                });
                let pc_before = self.cpu.pc;
                let smc_before_op = self.mmu.smc_event_count();
                let epoch_before_op = self.mmu.tlb_epoch();
                let mut ctx = UserOpContext {
                    cpu: &mut self.cpu,
                    mmu: &mut self.mmu,
                    isa: &self.info,
                    addr,
                    next_addr: inst_next,
                    syscalls: self.syscall_handler.as_deref_mut(),
                    nondet: self.nondet.as_deref_mut(),
                    fidelity: &mut self.fidelity,
                    arg_varnodes,
                };
                let outcome = self
                    .user_op_handler
                    .handle(uid, name, args, out_size, &mut ctx)?;
                if self.mmu.tlb_epoch() != epoch_before_op
                    || self.mmu.smc_event_count() > smc_before_op
                {
                    *flush_icache = true;
                }
                match outcome {
                    UserOpOutcome::Continue(Some(val)) => {
                        if let Some(out_vn) = inst.output {
                            if let Some(spec) = masked_store
                                && let Some(next_op) = decoded.ops.get(op_idx + 1)
                                && next_op.op == PcodeOp::Store
                                && next_op.inputs.get(2) == Some(&out_vn)
                                && let Some(&ptr_vn) = next_op.inputs.get(1)
                                && let Some(space_id) = next_op.target_space
                            {
                                let elem = spec.elem_bytes;
                                let sp = self.space_access_info(space_id, addr, "Store")?;
                                if sp.kind == AddressSpaceKind::Ram {
                                    let word_addr = self.read_operand(ptr_vn, addr)?.as_u64();
                                    let base_addr = word_addr
                                        .checked_mul(u64::from(sp.wordsize))
                                        .ok_or(EmuExit::MemFault {
                                        addr: Address::new(space_id, word_addr),
                                        kind: MemFaultKind::AddressOverflow,
                                    })?;
                                    let mask_b = args
                                        .get(spec.mask_arg_idx)
                                        .map_or(&[][..], Value::as_le_bytes);
                                    let val_b = val.as_le_bytes();
                                    let total = (out_vn.size as usize)
                                        .min(val_b.len())
                                        .min(MAX_VALUE_BYTES);
                                    for lane in 0..(total / elem) {
                                        let off = lane * elem;
                                        if (mask_b.get(off + elem - 1).copied().unwrap_or(0) & 0x80)
                                            != 0
                                        {
                                            let lane_addr = base_addr
                                                .checked_add(off as u64)
                                                .ok_or(EmuExit::MemFault {
                                                    addr: Address::new(space_id, base_addr),
                                                    kind: MemFaultKind::AddressOverflow,
                                                })?;
                                            self.write_mmu_bytes(
                                                Address::new(space_id, lane_addr),
                                                &val_b[off..off + elem],
                                                elem as u32,
                                            )?;
                                        }
                                    }
                                    return Ok(OpFlow::JumpOp(op_idx + 2));
                                }
                            }
                            self.write_output(out_vn, &val, addr)?;
                            if let Some(hi_vn) = vex_hi_vn
                                && let Ok(rem) = validate_width(hi_vn.size as usize)
                            {
                                self.write_output(hi_vn, &Value::zero(rem), addr)?;
                                if self.shadow.mode().is_enabled() {
                                    self.shadow.set_reg_range(
                                        hi_vn.offset as usize,
                                        usize::from(rem),
                                        0,
                                    );
                                }
                            }
                            // Upstream Ghidra 12.2 `AARCH64neon.sinc` omits trailing `zext_z*(Zd)`
                            // on `saddlv`/`uaddlv` scalar across-vector reductions; zero upper
                            // bytes of the enclosing SIMD/SVE register per ARMv8-A semantics.
                            if self.info.arch == ArchId::Aarch64
                                && out_vn.space == self.info.register_space
                                && is_neon_zext
                                && let Some(q0) = self.info.registers.varnode_by_name("q0")
                            {
                                let stride = self
                                    .info
                                    .registers
                                    .varnode_by_name("q1")
                                    .map_or(16u64, |q1| {
                                        q1.offset.saturating_sub(q0.offset).max(16)
                                    });
                                let width = u64::from(
                                    self.info
                                        .registers
                                        .varnode_by_name("z0")
                                        .map_or(q0.size, |z0| z0.size),
                                )
                                .min(stride)
                                .min(MAX_VALUE_BYTES as u64);
                                if out_vn.offset >= q0.offset {
                                    let rel = out_vn.offset - q0.offset;
                                    if rel < stride.saturating_mul(32)
                                        && rel.is_multiple_of(stride)
                                        && u64::from(out_vn.size) < width
                                    {
                                        let rem = (width - u64::from(out_vn.size)) as u8;
                                        let hi_vn = gndli_core::Varnode {
                                            space: out_vn.space,
                                            offset: out_vn.offset + u64::from(out_vn.size),
                                            size: u32::from(rem),
                                        };
                                        self.write_output(hi_vn, &Value::zero(rem), addr)?;
                                        if self.shadow.mode().is_enabled() {
                                            self.shadow.set_reg_range(
                                                hi_vn.offset as usize,
                                                usize::from(rem),
                                                0,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if self.cpu.pc != pc_before {
                            return Ok(OpFlow::Branch(BranchTransfer {
                                target: self.cpu.pc,
                                is_indirect: false,
                                is_call: false,
                                is_return: false,
                            }));
                        }
                    }
                    UserOpOutcome::Continue(None) => {}
                    UserOpOutcome::FlushIcache => {
                        *flush_icache = true;
                    }
                    UserOpOutcome::SetIsaMode(thumb) => {
                        *pending_tmode = Some(thumb);
                    }
                    UserOpOutcome::BranchTo(target) => {
                        return Ok(OpFlow::Branch(BranchTransfer {
                            target,
                            is_indirect: false,
                            is_call: false,
                            is_return: false,
                        }));
                    }
                    UserOpOutcome::Exit(exit) => {
                        return Ok(OpFlow::Exit(exit));
                    }
                }
            }

            // Integer comparisons.
            PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::IntLess
            | PcodeOp::IntLessEqual
            | PcodeOp::IntSLess
            | PcodeOp::IntSLessEqual => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                if let Some(inj) = self.injector.as_deref_mut() {
                    inj.on_cmp(addr, inst.op, a.as_u64(), b.as_u64(), a.len() as u32);
                }
                let res = match inst.op {
                    PcodeOp::IntEqual => a.cmp_unsigned(&b) == Ordering::Equal,
                    PcodeOp::IntNotEqual => a.cmp_unsigned(&b) != Ordering::Equal,
                    PcodeOp::IntLess => a.cmp_unsigned(&b) == Ordering::Less,
                    PcodeOp::IntLessEqual => {
                        matches!(a.cmp_unsigned(&b), Ordering::Less | Ordering::Equal)
                    }
                    PcodeOp::IntSLess => a.cmp_signed(&b) == Ordering::Less,
                    PcodeOp::IntSLessEqual => {
                        matches!(a.cmp_signed(&b), Ordering::Less | Ordering::Equal)
                    }
                    _ => false,
                };
                self.write_output(out, &Value::from_bool(res, out_len), addr)?;
            }

            // Extensions.
            PcodeOp::IntZExt => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                self.write_output(out, &a.zext(out_len), addr)?;
            }
            PcodeOp::IntSExt => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                self.write_output(out, &a.sext(out_len), addr)?;
            }

            // Integer arithmetic & carry/overflow flags.
            PcodeOp::IntAdd => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                if !arith_pre_notified {
                    self.notify_arith_values(addr, inst.op, &a, &b);
                }
                self.write_output(out, &a.wrapping_add(&b), addr)?;
            }
            PcodeOp::IntSub => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                if !arith_pre_notified {
                    self.notify_arith_values(addr, inst.op, &a, &b);
                }
                self.write_output(out, &a.wrapping_sub(&b), addr)?;
            }
            PcodeOp::IntCarry => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                self.write_output(
                    out,
                    &Value::from_bool(a.add_with_carry(&b).1, out_len),
                    addr,
                )?;
            }
            PcodeOp::IntSCarry => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                self.write_output(out, &Value::from_bool(a.scarry(&b), out_len), addr)?;
            }
            PcodeOp::IntSBorrow => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                self.write_output(out, &Value::from_bool(a.sborrow(&b), out_len), addr)?;
            }
            PcodeOp::Int2Comp => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                self.write_output(out, &a.wrapping_neg(), addr)?;
            }
            PcodeOp::IntNegate => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                self.write_output(out, &a.bitnot(), addr)?;
            }
            PcodeOp::IntXor => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                self.write_output(out, &a.bitxor(&b), addr)?;
            }
            PcodeOp::IntAnd => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                self.write_output(out, &a.bitand(&b), addr)?;
            }
            PcodeOp::IntOr => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                let res = a.bitor(&b);
                if let Some(fix) = shift_fixup.as_mut()
                    && fix.is_shrd
                    && fix.op1_sign.is_some()
                    && fix.res_sign.is_none()
                    && usize::from(out_len) == fix.width
                {
                    fix.res_sign = Some(res.sign_bit());
                }
                self.write_output(out, &res, addr)?;
            }
            PcodeOp::IntLeft => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                if a.len() <= 8
                    && b.len() <= 8
                    && let Some(inj) = self.injector.as_deref_mut()
                    && inj.is_active()
                {
                    inj.on_arith(addr, inst.op, a.as_u64(), b.as_u64(), a.len() as u32);
                }
                self.write_output(out, &a.shl(&b), addr)?;
            }
            PcodeOp::IntRight => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                if a.len() <= 8
                    && b.len() <= 8
                    && let Some(inj) = self.injector.as_deref_mut()
                    && inj.is_active()
                {
                    inj.on_arith(addr, inst.op, a.as_u64(), b.as_u64(), a.len() as u32);
                }
                if let Some(fix) = shift_fixup.as_mut()
                    && fix.op1_sign.is_none()
                {
                    fix.op1_sign = Some(a.sign_bit());
                    fix.count = b.as_u64();
                    fix.width = a.len();
                }
                self.write_output(out, &a.lshr(&b), addr)?;
            }
            PcodeOp::IntSRight => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                if a.len() <= 8
                    && b.len() <= 8
                    && let Some(inj) = self.injector.as_deref_mut()
                    && inj.is_active()
                {
                    inj.on_arith(addr, inst.op, a.as_u64(), b.as_u64(), a.len() as u32);
                }
                self.write_output(out, &a.ashr(&b), addr)?;
            }
            PcodeOp::IntMult => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                if !arith_pre_notified {
                    self.notify_arith_values(addr, inst.op, &a, &b);
                }
                self.write_output(out, &a.wrapping_mul(&b), addr)?;
            }
            PcodeOp::IntDiv | PcodeOp::IntRem => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                if let Some(inj) = self.injector.as_deref_mut()
                    && inj.is_active()
                {
                    if a.len() <= 8 && b.len() <= 8 {
                        inj.on_arith(addr, inst.op, a.as_u64(), b.as_u64(), a.len() as u32);
                    } else if b.is_zero() {
                        inj.on_arith(addr, inst.op, 0, 0, 8);
                    }
                }
                let (q, r) = match a.udiv_rem(&b) {
                    Some((q, r)) => {
                        if inst.op == PcodeOp::IntDiv
                            && matches!(self.info.arch, ArchId::X86 | ArchId::X86_64)
                            && decoded.mnemonic.eq_ignore_ascii_case("DIV")
                            && x86_udiv_overflows(&q)
                        {
                            return Err(EmuExit::DivideByZero { addr });
                        }
                        (q, r)
                    }
                    None => match self.info.arch {
                        ArchId::Arm | ArchId::Thumb | ArchId::Aarch64 => {
                            (Value::zero(a.len() as u8), a)
                        }
                        ArchId::Riscv32 | ArchId::Riscv64 => {
                            (Value::zero(a.len() as u8).bitnot(), a)
                        }
                        _ => return Err(EmuExit::DivideByZero { addr }),
                    },
                };
                let res = if inst.op == PcodeOp::IntDiv { q } else { r };
                self.write_output(out, &res, addr)?;
            }
            PcodeOp::IntSDiv | PcodeOp::IntSRem => {
                let (out, _) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                let b = self.read_operand(req_in(1)?, addr)?;
                let d = b.sext(a.len() as u8);
                if let Some(inj) = self.injector.as_deref_mut()
                    && inj.is_active()
                {
                    if a.len() <= 8 {
                        inj.on_arith(addr, inst.op, a.as_u64(), d.as_u64(), a.len() as u32);
                    } else if d.is_zero() {
                        inj.on_arith(addr, inst.op, 0, 0, 8);
                    }
                }
                let (q, r) = if d.is_zero() {
                    match self.info.arch {
                        ArchId::Arm | ArchId::Thumb | ArchId::Aarch64 => {
                            (Value::zero(a.len() as u8), a)
                        }
                        ArchId::Riscv32 | ArchId::Riscv64 => {
                            (Value::zero(a.len() as u8).bitnot(), a)
                        }
                        _ => return Err(EmuExit::DivideByZero { addr }),
                    }
                } else if a.is_int_min() && d.is_all_ones() {
                    match self.info.arch {
                        ArchId::Aarch64
                        | ArchId::Arm
                        | ArchId::Thumb
                        | ArchId::Riscv32
                        | ArchId::Riscv64 => (a, Value::zero(a.len() as u8)),
                        _ => return Err(EmuExit::DivideByZero { addr }),
                    }
                } else {
                    let (q, r) = a.sdiv_rem(&b).ok_or(EmuExit::DivideByZero { addr })?;
                    if inst.op == PcodeOp::IntSDiv
                        && matches!(self.info.arch, ArchId::X86 | ArchId::X86_64)
                        && decoded.mnemonic.eq_ignore_ascii_case("IDIV")
                        && x86_sdiv_overflows(&q)
                    {
                        return Err(EmuExit::DivideByZero { addr });
                    }
                    (q, r)
                };
                let res = if inst.op == PcodeOp::IntSDiv { q } else { r };
                self.write_output(out, &res, addr)?;
            }

            // Boolean operations (normalized truthiness: != 0 -> 1, 0 -> 0).
            PcodeOp::BoolNegate => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                self.write_output(out, &Value::from_bool(a.is_zero(), out_len), addr)?;
            }
            PcodeOp::BoolXor => {
                let (out, out_len) = req_out()?;
                let a = !self.read_operand(req_in(0)?, addr)?.is_zero();
                let b = !self.read_operand(req_in(1)?, addr)?.is_zero();
                self.write_output(out, &Value::from_bool(a ^ b, out_len), addr)?;
            }
            PcodeOp::BoolAnd => {
                let (out, out_len) = req_out()?;
                let a = !self.read_operand(req_in(0)?, addr)?.is_zero();
                let b = !self.read_operand(req_in(1)?, addr)?.is_zero();
                self.write_output(out, &Value::from_bool(a && b, out_len), addr)?;
            }
            PcodeOp::BoolOr => {
                let (out, out_len) = req_out()?;
                let a = !self.read_operand(req_in(0)?, addr)?.is_zero();
                let b = !self.read_operand(req_in(1)?, addr)?.is_zero();
                self.write_output(out, &Value::from_bool(a || b, out_len), addr)?;
            }

            // Structural & bit-manipulation ops.
            PcodeOp::Piece => {
                let (out, out_len) = req_out()?;
                let hi = self.read_operand(req_in(0)?, addr)?;
                let lo = self.read_operand(req_in(1)?, addr)?;
                self.write_output(out, &Value::piece(&hi, &lo, out_len), addr)?;
            }
            PcodeOp::SubPiece => {
                let (out, out_len) = req_out()?;
                let src = self.read_operand(req_in(0)?, addr)?;
                let off = self.read_operand(req_in(1)?, addr)?.as_u64();
                self.write_output(out, &src.subpiece(off, out_len), addr)?;
            }
            PcodeOp::Insert => {
                let (out, _) = req_out()?;
                let dst = self.read_operand(req_in(0)?, addr)?;
                let src = self.read_operand(req_in(1)?, addr)?;
                let pos = self.read_operand(req_in(2)?, addr)?.as_u64() as u32;
                let width = inst
                    .inputs
                    .get(3)
                    .map(|&v| self.read_operand(v, addr).map(|x| x.as_u64() as u32))
                    .transpose()?
                    .unwrap_or_else(|| src.bits());
                self.write_output(out, &dst.insert_bits(&src, pos, width), addr)?;
            }
            PcodeOp::ZPull => {
                let (out, out_len) = req_out()?;
                let src = self.read_operand(req_in(0)?, addr)?;
                let pos = self.read_operand(req_in(1)?, addr)?.as_u64() as u32;
                let width = inst
                    .inputs
                    .get(2)
                    .map(|&v| self.read_operand(v, addr).map(|x| x.as_u64() as u32))
                    .transpose()?
                    .unwrap_or_else(|| u32::from(out_len) * 8);
                self.write_output(out, &src.zpull_bits(pos, width, out_len), addr)?;
            }
            PcodeOp::SPull => {
                let (out, out_len) = req_out()?;
                let src = self.read_operand(req_in(0)?, addr)?;
                let pos = self.read_operand(req_in(1)?, addr)?.as_u64() as u32;
                let width = inst
                    .inputs
                    .get(2)
                    .map(|&v| self.read_operand(v, addr).map(|x| x.as_u64() as u32))
                    .transpose()?
                    .unwrap_or_else(|| u32::from(out_len) * 8);
                self.write_output(out, &src.spull_bits(pos, width, out_len), addr)?;
            }
            PcodeOp::PopCount => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                self.write_output(out, &a.popcount(out_len), addr)?;
            }
            PcodeOp::LzCount => {
                let (out, out_len) = req_out()?;
                let a = self.read_operand(req_in(0)?, addr)?;
                self.write_output(out, &a.lzcount(out_len), addr)?;
            }

            // IEEE-754 floating-point ops.
            PcodeOp::FloatEqual
            | PcodeOp::FloatNotEqual
            | PcodeOp::FloatLess
            | PcodeOp::FloatLessEqual
            | PcodeOp::FloatNaN
            | PcodeOp::FloatAdd
            | PcodeOp::FloatSub
            | PcodeOp::FloatMult
            | PcodeOp::FloatDiv
            | PcodeOp::FloatNeg
            | PcodeOp::FloatAbs
            | PcodeOp::FloatSqrt
            | PcodeOp::FloatInt2Float
            | PcodeOp::FloatFloat2Float
            | PcodeOp::FloatTrunc
            | PcodeOp::FloatCeil
            | PcodeOp::FloatFloor
            | PcodeOp::FloatRound => {
                if matches!(self.info.arch, ArchId::X86 | ArchId::X86_64)
                    && may_need_x86_float_fixup(inst.op, &decoded.mnemonic)
                {
                    let mut io = EmuAvxIo { emu: self, addr };
                    if let Some(next_idx) =
                        try_exec_x86_float_fixup(decoded, op_idx, inst, &mut io)?
                    {
                        return Ok(OpFlow::JumpOp(next_idx));
                    }
                }
                let (out, out_len) = req_out()?;
                let mut args = Vec::with_capacity(inst.inputs.len());
                for &vn in &inst.inputs {
                    args.push(self.read_operand(vn, addr)?);
                }
                let prev_default_nan = self.cpu.fp.default_nan;
                if matches!(self.info.arch, ArchId::Riscv32 | ArchId::Riscv64) {
                    self.cpu.fp.default_nan = true;
                }
                let eval_res = eval_float_op(inst.op, &args, out_len, &mut self.cpu.fp);
                self.cpu.fp.default_nan = prev_default_nan;
                let res = eval_res.map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?;
                if res.fidelity != ExecutionFidelity::Architectural {
                    self.fidelity.record("float_fast", res.fidelity);
                }
                self.write_output(out, &res.value, addr)?;
            }
        }
        if let Some(inj) = self.injector.as_deref_mut() {
            inj.on_pcode_op(addr, inst, None);
        }
        if self.shadow.mode().is_enabled() {
            self.shadow.propagate_op(&self.info, inst, None);
        }
        Ok(OpFlow::Next)
    }

    /// Forwards resolved `IntAdd`/`IntSub`/`IntMult` operands to an active injector's
    /// `on_arith` when both inputs live in side-effect-free (non-RAM) spaces, *before* the
    /// scalar fast path runs (it has no arithmetic hook of its own). Returns `true` when the
    /// injector was notified so the generic path does not notify a second time; RAM-backed
    /// operands are left to the generic path so memory hooks fire exactly once.
    fn notify_side_effect_free_arith(&mut self, inst: &PcodeInst, addr: Address) -> bool {
        if !self.injector.as_deref().is_some_and(|inj| inj.is_active()) {
            return false;
        }
        let [in0, in1] = inst.inputs.as_slice() else {
            return false;
        };
        let (in0, in1) = (*in0, *in1);
        if in0.size as usize > MAX_ARITH_HOOK_BYTES
            || in1.size as usize > MAX_ARITH_HOOK_BYTES
            || self.is_ram_space(in0.space)
            || self.is_ram_space(in1.space)
        {
            return false;
        }
        // A failed read is re-attempted (and reported) by the generic path, which then notifies.
        let (Ok(a), Ok(b)) = (self.read_operand(in0, addr), self.read_operand(in1, addr)) else {
            return false;
        };
        self.notify_arith_values(addr, inst.op, &a, &b);
        true
    }

    /// Invokes `on_arith` on an active injector for scalar (`<= 8`-byte) operands.
    fn notify_arith_values(&mut self, addr: Address, op: PcodeOp, a: &Value, b: &Value) {
        if a.len() <= MAX_ARITH_HOOK_BYTES
            && b.len() <= MAX_ARITH_HOOK_BYTES
            && let Some(inj) = self.injector.as_deref_mut()
            && inj.is_active()
        {
            inj.on_arith(addr, op, a.as_u64(), b.as_u64(), a.len() as u32);
        }
    }

    // HYGIENE: branch target resolution passes decoded instruction context cleanly
    #[expect(clippy::too_many_arguments)]
    fn resolve_direct_branch(
        &self,
        target: Varnode,
        decoded: &DecodedInst,
        op_idx: usize,
        op_count: usize,
        inst_next: Address,
        allow_inst_start_loop: bool,
        is_call: bool,
    ) -> Result<OpFlow, EmuExit> {
        if target.space == self.info.const_space {
            let delta = sign_extend_u64(target.offset, target.size);
            let resolved = i128::from(op_idx as u64) + i128::from(delta);
            if resolved < 0 || resolved > i128::from(op_count as u64) {
                return Err(EmuExit::HostTrap(format!(
                    "{}: relative branch delta {delta} resolves to {resolved}, outside 0..={op_count}",
                    decoded.addr
                )));
            }
            return Ok(OpFlow::JumpOp(resolved as usize));
        }
        let tgt_addr = Address::new(target.space, target.offset);
        if !is_call && decoded.delay_slot_bytes == 0 && tgt_addr.space == decoded.addr.space {
            let has_commit = decoded
                .context_commits
                .iter()
                .any(|&(c_addr, mask, _)| c_addr == tgt_addr && !mask.is_zero());
            if !has_commit {
                if op_idx + 1 < op_count && tgt_addr == inst_next {
                    return Ok(OpFlow::JumpOp(op_count));
                }
                if allow_inst_start_loop && tgt_addr == decoded.addr {
                    return Ok(OpFlow::JumpOp(0));
                }
            }
        }
        Ok(OpFlow::Branch(BranchTransfer {
            target: tgt_addr,
            is_indirect: false,
            is_call,
            is_return: false,
        }))
    }

    fn space_access_info(
        &self,
        space_id: AddressSpaceId,
        addr: Address,
        op_name: &str,
    ) -> Result<SpaceAccessInfo, EmuExit> {
        let sp = self.info.space(space_id).ok_or_else(|| {
            EmuExit::HostTrap(format!("{addr}: {op_name} unknown space {space_id}"))
        })?;
        Ok(SpaceAccessInfo {
            kind: sp.kind,
            wordsize: sp.wordsize.max(1),
            endian: if sp.big_endian {
                Endianness::Big
            } else {
                Endianness::Little
            },
        })
    }

    fn read_mmu_bytes(
        &mut self,
        target: Address,
        buf: &mut [u8],
        size: u32,
        is_exclusive_load: bool,
    ) -> Result<(), EmuExit> {
        if let Err(fault) = self.mmu.read_bytes(target, buf) {
            if matches!(
                fault,
                crate::error::MemAccessFault::Fault {
                    kind: MemFaultKind::Unmapped,
                    ..
                }
            ) && target.space != self.info.default_space
                && matches!(self.info.arch, ArchId::Riscv32 | ArchId::Riscv64)
                && let Some(sp) = self.info.space(target.space)
                && sp.name == "csreg"
            {
                let csr = target.offset / u64::from(sp.wordsize.max(1));
                let val = match csr {
                    0x001..=0x003 => crate::overlay_riscv_fp::read_fp_csr(csr, &self.cpu.fp),
                    0xc00..=0xc02 => self.cpu.icount,
                    _ => 0,
                };
                let bytes = val.to_le_bytes();
                let n = buf.len().min(bytes.len());
                buf.fill(0);
                buf[..n].copy_from_slice(&bytes[..n]);
                return Ok(());
            }
            if let Some(inj) = self.injector.as_deref_mut()
                && (target.offset < crate::mem::PAGE_SIZE as u64
                    || matches!(
                        fault,
                        crate::error::MemAccessFault::Fault {
                            kind: MemFaultKind::Unmapped,
                            ..
                        }
                    ))
            {
                inj.on_mem_fault(self.cpu.pc, target, size, false);
                if let Some(trap) = inj.take_pending_trap() {
                    return Err(trap);
                }
            }
            return Err(self.upgrade_mem_fault(fault));
        }
        if is_exclusive_load && target.space == self.info.default_space {
            self.cpu
                .exclusive
                .reserve(target.space, target.offset, buf.len() as u64);
        }
        let is_atomic = self.current_insn_atomic || is_exclusive_load;
        if let Some(inj) = self.injector.as_deref_mut() {
            inj.on_mem_read_atomic(target, size, is_atomic);
        }
        Ok(())
    }

    fn write_mmu_bytes(&mut self, target: Address, data: &[u8], size: u32) -> Result<(), EmuExit> {
        let undo_chunks = self.mmu.capture_undo(target, data.len());
        if let Err(fault) = self.mmu.write_bytes(target, data) {
            if matches!(
                fault,
                crate::error::MemAccessFault::Fault {
                    kind: MemFaultKind::Unmapped,
                    ..
                }
            ) && target.space != self.info.default_space
                && matches!(self.info.arch, ArchId::Riscv32 | ArchId::Riscv64)
                && let Some(sp) = self.info.space(target.space)
                && sp.name == "csreg"
            {
                let csr = target.offset / u64::from(sp.wordsize.max(1));
                if matches!(csr, 0x001..=0x003) {
                    let mut raw8 = [0u8; 8];
                    let n = data.len().min(8);
                    raw8[..n].copy_from_slice(&data[..n]);
                    crate::overlay_riscv_fp::write_fp_csr(
                        csr,
                        u64::from_le_bytes(raw8),
                        &mut self.cpu.fp,
                    );
                    return Ok(());
                }
            }
            if let Some(inj) = self.injector.as_deref_mut()
                && (target.offset < crate::mem::PAGE_SIZE as u64
                    || matches!(
                        fault,
                        crate::error::MemAccessFault::Fault {
                            kind: MemFaultKind::Unmapped,
                            ..
                        }
                    ))
            {
                inj.on_mem_fault(self.cpu.pc, target, size, true);
                if let Some(trap) = inj.take_pending_trap() {
                    return Err(trap);
                }
            }
            return Err(self.upgrade_mem_fault(fault));
        }
        self.undo.record_mem(undo_chunks);
        self.cpu
            .exclusive
            .invalidate_if_overlaps(target.space, target.offset, data.len() as u64);
        let is_atomic = self.current_insn_atomic;
        if let Some(inj) = self.injector.as_deref_mut() {
            inj.on_mem_write_atomic(target, size, is_atomic);
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn read_ram_varnode(
        &mut self,
        vn: Varnode,
        addr: Address,
    ) -> Result<Value, EmuExit> {
        let len = validate_width(vn.size as usize)
            .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?;
        let sp = self.space_access_info(vn.space, addr, "read")?;
        let n = usize::from(len);
        let mut raw = [0u8; MAX_VALUE_BYTES];
        let target = Address::new(vn.space, vn.offset);
        self.read_mmu_bytes(target, &mut raw[..n], vn.size, false)?;
        Value::from_guest_bytes(&raw[..n], sp.endian)
            .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn write_ram_varnode(
        &mut self,
        vn: Varnode,
        val: &Value,
        addr: Address,
    ) -> Result<(), EmuExit> {
        let len = validate_width(vn.size as usize)
            .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?;
        let sp = self.space_access_info(vn.space, addr, "write")?;
        let n = usize::from(len);
        let adjusted = if val.len() == n { *val } else { val.zext(len) };
        let mut raw = [0u8; MAX_VALUE_BYTES];
        adjusted.write_guest_bytes(&mut raw[..n], sp.endian);
        let target = Address::new(vn.space, vn.offset);
        self.write_mmu_bytes(target, &raw[..n], vn.size)
    }
}

struct EmuAvxIo<'a> {
    emu: &'a mut Emulator,
    addr: Address,
}

impl AvxOpIo for EmuAvxIo<'_> {
    fn isa(&self) -> &gndli_sleigh::IsaInfo {
        &self.emu.info
    }
    fn addr(&self) -> Address {
        self.addr
    }
    fn read_vn(&mut self, vn: Varnode) -> Result<Value, EmuExit> {
        self.emu.read_operand(vn, self.addr)
    }
    fn write_vn(&mut self, vn: Varnode, val: &Value) -> Result<(), EmuExit> {
        self.emu.write_output(vn, val, self.addr)
    }
    fn read_mem(&mut self, addr: Address, buf: &mut [u8], size: u32) -> Result<(), EmuExit> {
        self.emu.read_mmu_bytes(addr, buf, size, false)
    }
    fn fp_mut(&mut self) -> &mut crate::state::FpConfig {
        &mut self.emu.cpu.fp
    }
    fn record_arch(&mut self, name: &str) {
        self.emu
            .fidelity
            .record(name, ExecutionFidelity::Architectural);
    }
}

/// Return `true` if the `2*W`-byte unsigned quotient of x86 `DIV` does not fit in `W` bytes.
fn x86_udiv_overflows(q: &Value) -> bool {
    let n = q.len();
    if n < 2 || !n.is_multiple_of(2) {
        return false;
    }
    let half = n / 2;
    q.as_le_bytes()[half..].iter().any(|&b| b != 0)
}

/// Return `true` if the `2*W`-byte signed quotient of x86 `IDIV` does not fit in signed `W` bytes.
fn x86_sdiv_overflows(q: &Value) -> bool {
    let n = q.len();
    if n < 2 || !n.is_multiple_of(2) {
        return false;
    }
    let half = (n / 2) as u8;
    q.sext(half).sext(n as u8) != *q
}
