//! Varnode access, sub-register normalization, ABI register helpers, and width coercion.

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, FastSet, Varnode, new_fast_set,
};
use gndli_lift::LiftedFunction;
use gndli_sleigh::{CallingConvSpec, DecodedInst, IsaInfo, PcodeOp, StorageLocation};

use crate::ir::{
    BinaryOp, CastKind, EffectOp, ExprId, MemVer, PureExpr, ValueId, ValueInfo, ValueOrigin,
};
use crate::lower::LowerCtx;

const MAX_ENCLOSING_REG_BYTES: u32 = 64;

impl LowerCtx<'_> {
    pub(crate) fn read_varnode(
        &mut self,
        seq: usize,
        vn: Varnode,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) -> ExprId {
        let bits = vn_bits(vn);
        if vn.space == self.info.const_space {
            return self.func.const_expr(bits, u128::from(vn.offset));
        }
        if vn.space == self.info.unique_space {
            let canon = self.canonical_unique(vn);
            let vid = self.get_or_create_unique_var(seq, canon);
            let base = self.func.value_expr(vid);
            if canon == vn {
                return base;
            }
            let low_bit = subreg_low_bit(canon, vn, self.func.big_endian);
            let canon_bits = vn_bits(canon);
            if u32::from(low_bit) + u32::from(bits) <= u32::from(canon_bits) {
                return self.func.alloc_expr(PureExpr::Extract {
                    low_bit,
                    bits,
                    src: base,
                });
            }
            return self.coerce_zext_or_trunc(base, bits);
        }
        if vn.space == self.info.register_space {
            if is_zero_register(self.info, vn) {
                return self.func.const_expr(bits, 0);
            }
            let canon = canonical_reg(self.info, vn);
            if is_zero_register(self.info, canon) {
                return self.func.const_expr(bits, 0);
            }
            let vid = self.get_or_create_reg_var(canon);
            let base = self.func.value_expr(vid);
            if canon == vn {
                return base;
            }
            let low_bit = subreg_low_bit(canon, vn, self.func.big_endian);
            let canon_bits = vn_bits(canon);
            if u32::from(low_bit) + u32::from(bits) <= u32::from(canon_bits) {
                return self.func.alloc_expr(PureExpr::Extract {
                    low_bit,
                    bits,
                    src: base,
                });
            }
            return self.coerce_zext_or_trunc(base, bits);
        }
        // Direct memory-space varnode read (e.g., global RAM operand).
        let ws = self.space_wordsize(vn.space);
        let byte_off = vn.offset.saturating_mul(u64::from(ws));
        let addr_expr = self
            .func
            .const_expr(self.func.addr_bits, u128::from(byte_off));
        let tmp = self.alloc_temp_var(bits);
        let volatile = self.is_volatile_space(vn.space);
        let eid = self.func.alloc_effect(
            EffectOp::Load {
                dst: tmp,
                space: vn.space,
                addr: addr_expr,
                size: vn.size,
                mem: MemVer(0),
                volatile,
            },
            origin,
        );
        effects.push(eid);
        self.func.value_expr(tmp)
    }

    pub(crate) fn write_varnode(
        &mut self,
        seq: usize,
        vn: Varnode,
        expr: ExprId,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) {
        let bits = vn_bits(vn);
        let coerced = self.coerce_zext_or_trunc(expr, bits);
        if vn.space == self.info.const_space {
            return;
        }
        if vn.space == self.info.unique_space {
            let canon = self.canonical_unique(vn);
            let existed = self
                .unique_vars
                .contains_key(&(seq, canon.offset, canon.size));
            let vid = self.get_or_create_unique_var(seq, canon);
            let rhs = if canon == vn {
                coerced
            } else {
                let canon_bits = vn_bits(canon);
                let low_bit = subreg_low_bit(canon, vn, self.func.big_endian);
                let prev = if existed {
                    self.func.value_expr(vid)
                } else {
                    self.func.const_expr(canon_bits, 0)
                };
                if u32::from(low_bit) + u32::from(bits) <= u32::from(canon_bits) {
                    self.func.alloc_expr(PureExpr::Insert {
                        low_bit,
                        bits: canon_bits,
                        dst: prev,
                        src: coerced,
                    })
                } else {
                    self.coerce_zext_or_trunc(coerced, canon_bits)
                }
            };
            let eid = self.func.alloc_effect(
                EffectOp::Assign {
                    dst: vid,
                    expr: rhs,
                },
                origin,
            );
            effects.push(eid);
            return;
        }
        if vn.space == self.info.register_space {
            if is_zero_register(self.info, vn) {
                return;
            }
            let canon = canonical_reg(self.info, vn);
            if is_zero_register(self.info, canon) {
                return;
            }
            let vid = self.get_or_create_reg_var(canon);
            let rhs = if canon == vn {
                coerced
            } else {
                let canon_bits = vn_bits(canon);
                let low_bit = subreg_low_bit(canon, vn, self.func.big_endian);
                let prev = self.func.value_expr(vid);
                if u32::from(low_bit) + u32::from(bits) <= u32::from(canon_bits) {
                    self.func.alloc_expr(PureExpr::Insert {
                        low_bit,
                        bits: canon_bits,
                        dst: prev,
                        src: coerced,
                    })
                } else {
                    self.coerce_zext_or_trunc(coerced, canon_bits)
                }
            };
            let eid = self.func.alloc_effect(
                EffectOp::Assign {
                    dst: vid,
                    expr: rhs,
                },
                origin,
            );
            effects.push(eid);
            return;
        }
        // Direct memory-space write.
        let ws = self.space_wordsize(vn.space);
        let byte_off = vn.offset.saturating_mul(u64::from(ws));
        let addr_expr = self
            .func
            .const_expr(self.func.addr_bits, u128::from(byte_off));
        let volatile = self.is_volatile_space(vn.space);
        let eid = self.func.alloc_effect(
            EffectOp::Store {
                out_mem: MemVer(0),
                in_mem: MemVer(0),
                space: vn.space,
                addr: addr_expr,
                val: coerced,
                size: vn.size,
                volatile,
            },
            origin,
        );
        effects.push(eid);
    }

    pub(crate) fn get_or_create_reg_var(&mut self, canon: Varnode) -> ValueId {
        if let Some(&id) = self.reg_vars.get(&canon) {
            return id;
        }
        let mut info = ValueInfo::new(vn_bits(canon), ValueOrigin::Synthetic);
        info.source = Some(canon);
        info.name_hint = self.info.registers.exact(canon).map(|r| r.name.clone());
        let id = self.func.alloc_value(info);
        self.reg_vars.insert(canon, id);
        id
    }

    pub(crate) fn prepare_unique_spans(&mut self, ops: &[gndli_sleigh::PcodeInst]) {
        const MAX_MERGED_UNIQUE_BYTES: u64 = (u16::MAX / 8) as u64;
        self.cur_unique_spans.clear();
        let uspace = self.info.unique_space;
        let mut raw: Vec<(u64, u64)> = Vec::new();
        for op in ops {
            if let Some(out) = op.output
                && out.space == uspace
                && out.size > 0
                && let Some(end) = out.end_offset()
            {
                raw.push((out.offset, end));
            }
            for &inp in &op.inputs {
                if inp.space == uspace
                    && inp.size > 0
                    && let Some(end) = inp.end_offset()
                {
                    raw.push((inp.offset, end));
                }
            }
        }
        if raw.len() <= 1 {
            if let Some(&(s, e)) = raw.first()
                && let Ok(sz) = u32::try_from(e - s)
            {
                self.cur_unique_spans.push((s, sz));
            }
            return;
        }
        raw.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(raw.len());
        for (s, e) in raw {
            if let Some(last) = merged.last_mut()
                && s < last.1
                && e.max(last.1).saturating_sub(last.0) <= MAX_MERGED_UNIQUE_BYTES
            {
                last.1 = last.1.max(e);
            } else {
                merged.push((s, e));
            }
        }
        for (s, e) in merged {
            if let Ok(sz) = u32::try_from(e - s) {
                self.cur_unique_spans.push((s, sz));
            }
        }
    }

    fn canonical_unique(&self, vn: Varnode) -> Varnode {
        let Some(vn_end) = vn.end_offset() else {
            return vn;
        };
        let idx = self
            .cur_unique_spans
            .partition_point(|&(start, _)| start <= vn.offset);
        if idx > 0 {
            let (start, size) = self.cur_unique_spans[idx - 1];
            if start.saturating_add(u64::from(size)) >= vn_end {
                return Varnode {
                    space: vn.space,
                    offset: start,
                    size,
                };
            }
        }
        vn
    }

    fn get_or_create_unique_var(&mut self, seq: usize, vn: Varnode) -> ValueId {
        let key = (seq, vn.offset, vn.size);
        if let Some(&id) = self.unique_vars.get(&key) {
            return id;
        }
        let mut info = ValueInfo::new(vn_bits(vn), ValueOrigin::Synthetic);
        info.source = Some(vn);
        let id = self.func.alloc_value(info);
        self.unique_vars.insert(key, id);
        id
    }

    pub(crate) fn alloc_temp_var(&mut self, bits: u16) -> ValueId {
        self.func
            .alloc_value(ValueInfo::new(bits, ValueOrigin::Synthetic))
    }

    pub(crate) fn coerce_zext_or_trunc(&mut self, expr: ExprId, target_bits: u16) -> ExprId {
        let src_bits = self.func.expr_bits(expr).unwrap_or(target_bits);
        if src_bits == target_bits {
            expr
        } else if src_bits < target_bits {
            self.func.alloc_expr(PureExpr::Cast {
                bits: target_bits,
                kind: CastKind::ZExt,
                src: expr,
            })
        } else {
            self.func.alloc_expr(PureExpr::Cast {
                bits: target_bits,
                kind: CastKind::Trunc,
                src: expr,
            })
        }
    }

    pub(crate) fn coerce_sext_or_trunc(&mut self, expr: ExprId, target_bits: u16) -> ExprId {
        let src_bits = self.func.expr_bits(expr).unwrap_or(target_bits);
        if src_bits == target_bits {
            expr
        } else if src_bits < target_bits {
            self.func.alloc_expr(PureExpr::Cast {
                bits: target_bits,
                kind: CastKind::SExt,
                src: expr,
            })
        } else {
            self.func.alloc_expr(PureExpr::Cast {
                bits: target_bits,
                kind: CastKind::Trunc,
                src: expr,
            })
        }
    }

    pub(crate) fn make_bool(&mut self, expr: ExprId) -> ExprId {
        let bits = self.func.expr_bits(expr).unwrap_or(1);
        if bits == 1 {
            expr
        } else {
            let zero = self.func.const_expr(bits, 0);
            self.func.alloc_expr(PureExpr::Binary {
                op: BinaryOp::Ne,
                bits: 1,
                lhs: expr,
                rhs: zero,
            })
        }
    }

    fn space_wordsize(&self, space: AddressSpaceId) -> u32 {
        self.info.space(space).map_or(1, |s| s.wordsize.max(1))
    }

    pub(crate) fn is_volatile_space(&self, space: AddressSpaceId) -> bool {
        self.info.space(space).is_some_and(|s| {
            matches!(s.kind, AddressSpaceKind::Other) || s.name.eq_ignore_ascii_case("csreg")
        })
    }

    pub(crate) fn scale_word_addr(&mut self, space: AddressSpaceId, ptr: ExprId) -> ExprId {
        let ws = self.space_wordsize(space);
        if ws <= 1 {
            return ptr;
        }
        let bits = self.func.expr_bits(ptr).unwrap_or(self.func.addr_bits);
        if let PureExpr::Const { value, .. } = self.func.exprs[ptr.index()] {
            return self
                .func
                .const_expr(bits, value.wrapping_mul(u128::from(ws)));
        }
        let scale = self.func.const_expr(bits, u128::from(ws));
        self.func.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Mul,
            bits,
            lhs: ptr,
            rhs: scale,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CcRole {
    Params,
    Returns,
}

/// Canonical, deduplicated calling-convention register banks split by integer vs. float class.
///
/// Separating `metatype="float"` entries prevents architectures where `.cspec` lists FP slots
/// before GPRs (e.g., `x86-64-gcc.cspec` `XMM0_Qa..XMM7_Qa` before `RDI..R9`, and `ARM.cspec`
/// `s0..s15` before `r0..r3`) from starving integer arguments and return registers.
#[derive(Clone, Debug, Default)]
pub(crate) struct CcRegBanks {
    pub(crate) int: Vec<Varnode>,
    pub(crate) float: Vec<Varnode>,
}

/// Return `true` if calling-convention name `name` identifies the 64-bit Windows ABI
/// (`RCX, RDX, R8, R9` integer args, `XMM0..XMM3` float args sharing positional slots).
#[must_use]
pub fn is_win64_cc_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "windows" | "win64" | "__fastcall" | "ms_abi" | "msabi" | "x86_64_win64" | "efiapi"
    ) || lower.contains("win64")
        || lower.contains("ms_abi")
}

pub(crate) fn collect_cc_registers(
    info: &IsaInfo,
    cc: Option<&CallingConvSpec>,
    role: CcRole,
) -> CcRegBanks {
    let mut banks = CcRegBanks::default();
    let mut seen_int: FastSet<Varnode> = new_fast_set();
    let mut seen_float: FastSet<Varnode> = new_fast_set();
    if let Some(proto) = cc {
        let entries = match role {
            CcRole::Params => &proto.params,
            CcRole::Returns => &proto.returns,
        };
        for entry in entries {
            let StorageLocation::Register { name } = &entry.location else {
                continue;
            };
            // In AAPCS64 (AArch64), `x8` is the indirect-result-location (`hiddenret`) register
            // rather than the first general-purpose integer parameter (`x0..x7`). Because
            // `ParamEntry` omits the `.cspec` `storage="hiddenret"` attribute, exclude `x8` so
            // `x0` stays aligned at integer parameter index 0.
            if matches!(role, CcRole::Params)
                && info.arch == ArchId::Aarch64
                && name.eq_ignore_ascii_case("x8")
            {
                continue;
            }
            let Some(vn) = info.registers.varnode_by_name(name) else {
                continue;
            };
            let canon = canonical_reg(info, vn);
            if is_zero_register(info, canon) {
                continue;
            }
            // Ghidra 12 `.cspec` files mark FP parameter slots with either `metatype="float"`
            // (x86-64-gcc, ARM) or `storage="float"` (riscv64-fp, AARCH64_win/apple); check both
            // `metatype` and canonical FP/SIMD register-name prefixes so `storage="float"` entries
            // never starve integer argument registers even when `ParamEntry::metatype` is `None`.
            let is_float = entry
                .metatype
                .as_deref()
                .is_some_and(|m| m.eq_ignore_ascii_case("float"))
                || is_float_reg_name(info.arch, name);
            if is_float {
                if seen_float.insert(canon) {
                    banks.float.push(canon);
                }
            } else if seen_int.insert(canon) {
                banks.int.push(canon);
            }
        }
    }
    if banks.int.is_empty() {
        // Generic ABI fallback when no `.cspec` was attached (or no integer entries were resolved).
        let win64 = info.arch == ArchId::X86_64 && cc.is_some_and(|p| is_win64_cc_name(&p.name));
        let names: &[&str] = match (info.arch, role) {
            (ArchId::X86_64, CcRole::Params) if win64 => &["RCX", "RDX", "R8", "R9"],
            (ArchId::X86_64, CcRole::Returns) if win64 => &["RAX"],
            (ArchId::X86_64, CcRole::Params) => &["RDI", "RSI", "RDX", "RCX", "R8", "R9"],
            (ArchId::X86_64, CcRole::Returns) => &["RAX", "RDX"],
            (ArchId::X86, CcRole::Params) => &["ECX", "EDX"],
            (ArchId::X86, CcRole::Returns) => &["EAX", "EDX"],
            (ArchId::Aarch64, CcRole::Params) => &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"],
            (ArchId::Aarch64, CcRole::Returns) => &["x0", "x1"],
            (ArchId::Arm | ArchId::Thumb, CcRole::Params) => &["r0", "r1", "r2", "r3"],
            (ArchId::Arm | ArchId::Thumb, CcRole::Returns) => &["r0", "r1"],
            (ArchId::Riscv64 | ArchId::Riscv32, CcRole::Params) => {
                &["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"]
            }
            (ArchId::Riscv64 | ArchId::Riscv32, CcRole::Returns) => &["a0", "a1"],
            (_, CcRole::Params) => &["r0", "r1", "r2", "r3"],
            (_, CcRole::Returns) => &["r0"],
        };
        for name in names {
            if let Some(vn) = info.registers.varnode_by_name(name) {
                let canon = canonical_reg(info, vn);
                if !is_zero_register(info, canon) && seen_int.insert(canon) {
                    banks.int.push(canon);
                }
            }
        }
    }
    banks
}

fn is_float_reg_name(arch: ArchId, name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let has_digit_after = |prefix: &str| {
        lower
            .strip_prefix(prefix)
            .and_then(|rest| rest.as_bytes().first())
            .is_some_and(u8::is_ascii_digit)
    };
    match arch {
        ArchId::X86 | ArchId::X86_64 => {
            has_digit_after("xmm")
                || has_digit_after("ymm")
                || has_digit_after("zmm")
                || has_digit_after("st")
                || has_digit_after("mm")
        }
        ArchId::Riscv32 | ArchId::Riscv64 => {
            has_digit_after("fa")
                || has_digit_after("ft")
                || has_digit_after("fs")
                || has_digit_after("f")
                || has_digit_after("v")
        }
        ArchId::Aarch64 | ArchId::Arm | ArchId::Thumb => {
            has_digit_after("q")
                || has_digit_after("d")
                || has_digit_after("s")
                || has_digit_after("h")
                || has_digit_after("b")
                || has_digit_after("v")
                || has_digit_after("z")
        }
        _ => false,
    }
}

pub(crate) fn infer_sp_fallback(info: &IsaInfo) -> Option<Varnode> {
    let candidates: &[&str] = match info.arch {
        ArchId::X86_64 => &["RSP"],
        ArchId::X86 => &["ESP"],
        ArchId::Aarch64 | ArchId::Riscv64 | ArchId::Riscv32 => &["sp"],
        ArchId::Arm | ArchId::Thumb => &["sp", "r13"],
        _ => &["sp", "SP", "RSP", "ESP"],
    };
    candidates
        .iter()
        .find_map(|n| info.registers.varnode_by_name(n))
}

pub(crate) fn infer_fp_reg(info: &IsaInfo) -> Option<Varnode> {
    let candidates: &[&str] = match info.arch {
        ArchId::X86_64 => &["RBP"],
        ArchId::X86 => &["EBP"],
        ArchId::Aarch64 => &["x29", "fp"],
        ArchId::Arm | ArchId::Thumb => &["r11", "r7", "fp"],
        ArchId::Riscv64 | ArchId::Riscv32 => &["s0", "fp"],
        _ => &["fp", "FP", "RBP", "EBP"],
    };
    candidates
        .iter()
        .find_map(|n| info.registers.varnode_by_name(n))
}

pub(crate) fn scan_register_usage(
    lifted: &LiftedFunction,
    info: &IsaInfo,
) -> (FastSet<Varnode>, FastSet<Varnode>) {
    let mut written = new_fast_set();
    let mut read = new_fast_set();
    for bb in lifted.blocks.values() {
        for inst in &bb.insts {
            for op in &inst.decoded.ops {
                if let Some(out) = op.output
                    && out.space == info.register_space
                {
                    let _ins = written.insert(canonical_reg(info, out));
                }
                for &inp in &op.inputs {
                    if inp.space == info.register_space {
                        let _ins = read.insert(canonical_reg(info, inp));
                    }
                }
            }
        }
    }
    (written, read)
}

/// Return the canonical enclosing parent register varnode for `vn` (up to 64 bytes).
pub(crate) fn canonical_reg(info: &IsaInfo, vn: Varnode) -> Varnode {
    if vn.space != info.register_space {
        return vn;
    }
    if let Some(parent) = info.registers.enclosing(vn)
        && parent.size <= MAX_ENCLOSING_REG_BYTES.max(vn.size)
    {
        return parent.varnode(info.register_space);
    }
    vn
}

pub(crate) fn is_zero_register(info: &IsaInfo, vn: Varnode) -> bool {
    if vn.space != info.register_space {
        return false;
    }
    let Some(def) = info.registers.exact(vn) else {
        return false;
    };
    match info.arch {
        ArchId::Riscv32 | ArchId::Riscv64 => {
            def.name.eq_ignore_ascii_case("zero") || def.name.eq_ignore_ascii_case("x0")
        }
        ArchId::Aarch64 => {
            def.name.eq_ignore_ascii_case("xzr") || def.name.eq_ignore_ascii_case("wzr")
        }
        _ => false,
    }
}

fn subreg_low_bit(parent: Varnode, child: Varnode, big_endian: bool) -> u16 {
    let byte_off = if big_endian {
        let p_end = parent.offset.saturating_add(u64::from(parent.size));
        let c_end = child.offset.saturating_add(u64::from(child.size));
        p_end.saturating_sub(c_end)
    } else {
        child.offset.saturating_sub(parent.offset)
    };
    (byte_off.saturating_mul(8)).min(u64::from(u16::MAX)) as u16
}

pub(crate) fn vn_bits(vn: Varnode) -> u16 {
    (vn.size.saturating_mul(8)).clamp(1, u32::from(u16::MAX)) as u16
}

pub(crate) fn sign_extend_offset(val: u64, size: u32) -> i64 {
    let bits = size.clamp(1, 8) * 8;
    if bits == 64 {
        val as i64
    } else {
        let shift = 64 - bits;
        ((val << shift) as i64) >> shift
    }
}

pub(crate) fn has_mid_inst_next_cbranch(
    decoded: &DecodedInst,
    const_space: AddressSpaceId,
) -> bool {
    let op_count = decoded.ops.len();
    if decoded.delay_slot_bytes != 0 || op_count <= 1 {
        return false;
    }
    let Some(next) = decoded.addr.checked_add(u64::from(decoded.len)) else {
        return false;
    };
    decoded.ops.iter().enumerate().any(|(idx, op)| {
        idx + 1 < op_count
            && op.op == PcodeOp::CBranch
            && op
                .inputs
                .first()
                .is_some_and(|t| t.space != const_space && t.offset == next.offset)
    })
}

pub(crate) fn inst_range(decoded: &DecodedInst) -> AddrRange {
    let end = decoded
        .addr
        .offset
        .saturating_add(u64::from(decoded.len))
        .saturating_add(u64::from(decoded.delay_slot_bytes));
    AddrRange {
        space: decoded.addr.space,
        start: decoded.addr.offset,
        end: end.max(decoded.addr.offset),
    }
}
