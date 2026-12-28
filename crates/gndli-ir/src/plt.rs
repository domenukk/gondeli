//! ISA-neutral mini P-Code evaluator for PLT stub symbol resolution (`x86_64`, `aarch64`,
//! `arm`/`thumb`, and `riscv64` `auipc + ld + jalr` stubs).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, AddressSpaceId, ArchId, Perms, ProgramView, Varnode};
use gndli_lift::{apply_context_paints, map_target_address, normalize_arm_interwork};
use gndli_sleigh::{CompiledIsa, IsaInfo, PcodeOp};

use crate::ir::{
    BinaryOp, CastKind, EffectOp, ExprId, MidFunc, PureExpr, UnaryOp, ValueId, mask_u128, sext_u128,
};

fn is_mapping_sym(name: &str) -> bool {
    let base = name.split('@').next().unwrap_or(name);
    matches!(base, "$a" | "$t" | "$d" | "$x")
        || base.starts_with("$a.")
        || base.starts_with("$t.")
        || base.starts_with("$d.")
        || base.starts_with("$x.")
}

/// Resolve a PLT stub at `addr` (decoding up to 6 instructions / 32 bytes) to its underlying
/// relocated GOT symbol name.
#[must_use]
pub fn resolve_plt_symbol_name(
    view: &ProgramView,
    isa: &CompiledIsa,
    addr: Address,
) -> Option<String> {
    resolve_plt_symbol_name_with(view, isa, addr, |target| lookup_reloc_name(view, target))
}

/// Resolve a PLT stub at `addr` (decoding up to 6 instructions / 32 bytes) using a caller-supplied
/// GOT/relocation lookup function.
#[must_use]
pub fn resolve_plt_symbol_name_with<F>(
    view: &ProgramView,
    isa: &CompiledIsa,
    addr: Address,
    mut resolve_reloc: F,
) -> Option<String>
where
    F: FnMut(Address) -> Option<String>,
{
    let seg = view.segment_at(addr)?;
    if !seg.name.contains("plt") && !seg.perms.contains(Perms::EXECUTE) {
        return None;
    }
    let info = isa.info();
    let (base_ctx, _, _) = apply_context_paints(view, addr, isa.default_context());
    let (start_addr, mut ctx, _) = normalize_arm_interwork(info, addr, base_ctx);
    let avail = seg.range.end.saturating_sub(start_addr.offset).min(32) as usize;
    if avail == 0 {
        return None;
    }
    let bytes = match view.read_bytes(start_addr, avail) {
        Ok(b) => b,
        Err(_err) => return None,
    };
    let mut off = 0usize;
    let mut regs: BTreeMap<(AddressSpaceId, u64), u128> = BTreeMap::new();
    let mut last_reloc: Option<String> = None;

    for _step in 0..6 {
        if off >= bytes.len() {
            break;
        }
        let cur = Address::new(start_addr.space, start_addr.offset.wrapping_add(off as u64));
        let Ok(inst) = isa.decode(cur, &bytes[off..], ctx) else {
            break;
        };
        set_pc(view, info, cur, inst.len, &mut regs);
        ctx = inst.next_context;
        off = off.saturating_add(usize::from(inst.len.max(1)));

        for op in &inst.ops {
            let read_vn = |regs: &BTreeMap<(AddressSpaceId, u64), u128>, vn: Varnode| {
                let bits = (vn.size.clamp(1, 16) * 8) as u16;
                if vn.space == info.const_space {
                    Some(mask_u128(u128::from(vn.offset), bits))
                } else {
                    regs.get(&(vn.space, vn.offset))
                        .map(|&v| mask_u128(v, bits))
                }
            };
            match op.op {
                PcodeOp::Copy | PcodeOp::IntZExt => {
                    if let (Some(out), Some(&inp)) = (op.output, op.inputs.first()) {
                        let bits = (out.size.clamp(1, 16) * 8) as u16;
                        if is_static_ram_varnode(info, start_addr.space, inp) {
                            let target = map_target_address(info, view, start_addr.space, inp);
                            match read_ram_slot(view, target, inp.size, &mut resolve_reloc) {
                                RamRead::Reloc(name) => last_reloc = Some(name),
                                RamRead::Word(word) => {
                                    regs.insert((out.space, out.offset), mask_u128(word, bits));
                                }
                                RamRead::Unknown => {}
                            }
                        } else if let Some(v) = read_vn(&regs, inp) {
                            regs.insert((out.space, out.offset), mask_u128(v, bits));
                        }
                    }
                }
                PcodeOp::IntSExt => {
                    if let (Some(out), Some(&inp)) = (op.output, op.inputs.first())
                        && let Some(v) = read_vn(&regs, inp)
                    {
                        let ib = (inp.size.clamp(1, 16) * 8) as u16;
                        let ob = (out.size.clamp(1, 16) * 8) as u16;
                        regs.insert(
                            (out.space, out.offset),
                            mask_u128(sext_u128(v, ib) as u128, ob),
                        );
                    }
                }
                PcodeOp::SubPiece => {
                    if let (Some(out), Some(&inp), Some(&sh)) =
                        (op.output, op.inputs.first(), op.inputs.get(1))
                        && let Some(v) = read_vn(&regs, inp)
                    {
                        let sb = sh.offset.saturating_mul(8);
                        let res = if sb >= 128 { 0 } else { v >> (sb as u32) };
                        let ob = (out.size.clamp(1, 16) * 8) as u16;
                        regs.insert((out.space, out.offset), mask_u128(res, ob));
                    }
                }
                PcodeOp::IntAdd
                | PcodeOp::IntSub
                | PcodeOp::IntLeft
                | PcodeOp::IntRight
                | PcodeOp::IntSRight
                | PcodeOp::IntAnd
                | PcodeOp::IntOr
                | PcodeOp::IntXor => {
                    if let (Some(out), Some(&a), Some(&b)) =
                        (op.output, op.inputs.first(), op.inputs.get(1))
                        && let (Some(x), Some(y)) = (read_vn(&regs, a), read_vn(&regs, b))
                    {
                        let bits = (out.size.clamp(1, 16) * 8) as u16;
                        regs.insert((out.space, out.offset), eval_alu(op.op, bits, x, y));
                    }
                }
                PcodeOp::Load => {
                    if let Some(&ptr_vn) = op.inputs.get(1)
                        && let Some(p) = read_vn(&regs, ptr_vn)
                        && let Ok(poff) = u64::try_from(p)
                    {
                        let target = Address::new(start_addr.space, poff);
                        let size = op.output.map_or(0, |out| out.size);
                        match read_ram_slot(view, target, size, &mut resolve_reloc) {
                            RamRead::Reloc(name) => last_reloc = Some(name),
                            RamRead::Word(word) => {
                                if let Some(out) = op.output {
                                    regs.insert((out.space, out.offset), word);
                                }
                            }
                            RamRead::Unknown => {}
                        }
                    }
                }
                PcodeOp::Branch => {
                    if let Some(&t) = op.inputs.first()
                        && t.space != info.const_space
                    {
                        let mapped = map_target_address(info, view, start_addr.space, t);
                        if let Some(name) = resolve_reloc(mapped) {
                            return Some(name);
                        }
                    }
                    if let Some(name) = last_reloc.take() {
                        return Some(name);
                    }
                }
                PcodeOp::BranchInd | PcodeOp::CallInd => {
                    if let Some(name) = last_reloc.take() {
                        return Some(name);
                    }
                    if let Some(&t) = op.inputs.first() {
                        if is_static_ram_varnode(info, start_addr.space, t) {
                            let target = map_target_address(info, view, start_addr.space, t);
                            match read_ram_slot(view, target, t.size, &mut resolve_reloc) {
                                RamRead::Reloc(name) => return Some(name),
                                RamRead::Word(word) => {
                                    if let Ok(poff) = u64::try_from(word)
                                        && let Some(name) =
                                            resolve_reloc(Address::new(start_addr.space, poff))
                                    {
                                        return Some(name);
                                    }
                                }
                                RamRead::Unknown => {}
                            }
                        } else if let Some(p) = read_vn(&regs, t)
                            && let Ok(poff) = u64::try_from(p)
                            && let Some(name) = resolve_reloc(Address::new(start_addr.space, poff))
                        {
                            return Some(name);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(ref name) = last_reloc
            && seg.name.contains("plt")
        {
            return Some(name.clone());
        }
    }
    None
}

enum RamRead {
    Reloc(String),
    Word(u128),
    Unknown,
}

fn is_static_ram_varnode(info: &IsaInfo, code_space: AddressSpaceId, vn: Varnode) -> bool {
    vn.space == info.default_space
        || (vn.space == code_space
            && vn.space != info.const_space
            && vn.space != info.register_space
            && vn.space != info.unique_space)
}

fn read_ram_slot<F>(
    view: &ProgramView,
    target: Address,
    size: u32,
    resolve_reloc: &mut F,
) -> RamRead
where
    F: FnMut(Address) -> Option<String>,
{
    if let Some(name) = resolve_reloc(target) {
        RamRead::Reloc(name)
    } else if let Some(word) = read_ro_word(view, target, size) {
        RamRead::Word(word)
    } else {
        RamRead::Unknown
    }
}

fn set_pc(
    view: &ProgramView,
    info: &IsaInfo,
    cur: Address,
    inst_len: u8,
    regs: &mut BTreeMap<(AddressSpaceId, u64), u128>,
) {
    let Some(pc_vn) = info.pc_varnode() else {
        return;
    };
    let val = match view.arch() {
        ArchId::Arm => cur.offset.wrapping_add(8),
        ArchId::Thumb => cur.offset.wrapping_add(4) & !3,
        ArchId::X86 | ArchId::X86_64 => cur.offset.wrapping_add(u64::from(inst_len)),
        _ => cur.offset,
    };
    regs.insert((pc_vn.space, pc_vn.offset), u128::from(val));
}

fn eval_alu(op: PcodeOp, bits: u16, x: u128, y: u128) -> u128 {
    let res = match op {
        PcodeOp::IntAdd => x.wrapping_add(y),
        PcodeOp::IntSub => x.wrapping_sub(y),
        PcodeOp::IntLeft => {
            if y >= u128::from(bits) {
                0
            } else {
                x.wrapping_shl(y as u32)
            }
        }
        PcodeOp::IntRight => {
            if y >= u128::from(bits) {
                0
            } else {
                x.wrapping_shr(y as u32)
            }
        }
        PcodeOp::IntSRight => {
            let sx = sext_u128(x, bits);
            if y >= u128::from(bits) {
                if sx < 0 { u128::MAX } else { 0 }
            } else {
                sx.wrapping_shr(y as u32) as u128
            }
        }
        PcodeOp::IntAnd => x & y,
        PcodeOp::IntOr => x | y,
        PcodeOp::IntXor => x ^ y,
        _ => 0,
    };
    mask_u128(res, bits)
}

fn read_ro_word(view: &ProgramView, addr: Address, size: u32) -> Option<u128> {
    let seg = view.segment_at(addr)?;
    if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::WRITE) {
        return None;
    }
    match size {
        // HYGIENE: bounded literal-pool probe returns None on OOB
        4 => view.read_u32(addr).ok().map(u128::from),
        // HYGIENE: bounded literal-pool probe returns None on OOB
        8 => view.read_u64(addr).ok().map(u128::from),
        _ => None,
    }
}

fn lookup_reloc_name(view: &ProgramView, got_addr: Address) -> Option<String> {
    for rel in view.relocations() {
        if rel.addr == got_addr
            && let Some(sid) = rel.target_symbol
            && let Some(sym) = view.symbol(sid)
            && !sym.name.is_empty()
            && !is_mapping_sym(&sym.name)
        {
            return Some(sym.name.clone());
        }
    }
    None
}

/// Fold constant-address 4- or 8-byte non-volatile loads from executable read-only segments
/// (e.g., ARM/Thumb `.text` literal pools) into `Assign { dst, expr: Const(val) }` when no
/// relocation targets the loaded address.
pub fn fold_ro_code_loads(func: &mut MidFunc, view: &ProgramView) -> usize {
    let mut folded = 0usize;
    let defs = crate::opt::build_def_expr_map(func);
    let bbs: Vec<_> = func.blocks.keys().copied().collect();
    for bb in bbs {
        let effs = func.blocks[&bb].effects.clone();
        for eid in effs {
            let (dst, space, addr, size) = match func.effects[eid.index()] {
                EffectOp::Load {
                    dst,
                    space,
                    addr,
                    size,
                    volatile: false,
                    ..
                } if space == func.default_space && matches!(size, 4 | 8) => {
                    (dst, space, addr, size)
                }
                _ => continue,
            };
            let mut cur = addr;
            let mut off_opt = None;
            for _ in 0..4 {
                match func.exprs.get(cur.index()) {
                    Some(PureExpr::Const { value, .. }) => {
                        if let Ok(o) = u64::try_from(*value) {
                            off_opt = Some(o);
                        }
                        break;
                    }
                    Some(PureExpr::Value(v)) => {
                        if let Some(&d) = defs.get(v) {
                            cur = d;
                        } else {
                            break;
                        }
                    }
                    Some(PureExpr::Cast { src, .. }) => cur = *src,
                    _ => break,
                }
            }
            let Some(off) = off_opt else {
                continue;
            };
            let target = Address::new(space, off);
            let Some(seg) = view.segment_at(target) else {
                continue;
            };
            if !seg.perms.contains(Perms::READ)
                || seg.perms.contains(Perms::WRITE)
                || !seg.perms.contains(Perms::EXECUTE)
            {
                continue;
            }
            if view.relocations().any(|r| {
                r.addr.space == space
                    && r.addr.offset >= off
                    && r.addr.offset < off + u64::from(size)
            }) {
                continue;
            }
            let Some(word) = read_ro_word(view, target, size) else {
                continue;
            };
            let bits = func.values[dst.index()].bits;
            let cexpr = func.const_expr(bits, word);
            func.effects[eid.index()] = EffectOp::Assign { dst, expr: cexpr };
            folded += 1;
        }
    }
    if folded > 0 {
        let _res = crate::ssa::rebuild_memory_ssa(func);
    }
    folded
}

pub(crate) fn count_ro_fmt_args(
    func: &MidFunc,
    view: &ProgramView,
    defs: &BTreeMap<ValueId, ExprId>,
    expr: ExprId,
    is_32bit: bool,
) -> Option<(usize, usize)> {
    let mut cur = expr;
    let mut off = None;
    for _ in 0..8 {
        match func.exprs.get(cur.index())? {
            PureExpr::Const { value, .. } => {
                // HYGIENE: u128 overflow yields None
                off = Some(u64::try_from(*value).ok()?);
                break;
            }
            PureExpr::GlobalAddr { addr, .. } => {
                off = Some(addr.offset);
                break;
            }
            PureExpr::Cast { src, .. } => cur = *src,
            PureExpr::Value(v) => cur = *defs.get(v)?,
            _ => return None,
        }
    }
    let off = off?;
    let addr = Address::new(func.default_space, off);
    let seg = view.segment_at(addr)?;
    if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::WRITE) {
        return None;
    }
    let max_len = seg.range.end.saturating_sub(off).min(512) as usize;
    let bytes = match view.read_bytes(addr, max_len) {
        Ok(b) => b,
        Err(_err) => return None,
    };
    let nul = bytes.iter().position(|&b| b == 0)?;
    let fmt = &bytes[..nul];
    let (mut int_n, mut flt_n, mut i) = (0usize, 0usize, 0usize);
    while i < fmt.len() {
        if fmt[i] != b'%' {
            i += 1;
            continue;
        }
        i += 1;
        if i >= fmt.len() {
            return None;
        }
        if fmt[i] == b'%' {
            i += 1;
            continue;
        }
        while i < fmt.len() && b"-+ #0".contains(&fmt[i]) {
            i += 1;
        }
        if i < fmt.len() && fmt[i] == b'*' {
            int_n += 1;
            i += 1;
        } else {
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < fmt.len() && fmt[i] == b'.' {
            i += 1;
            if i < fmt.len() && fmt[i] == b'*' {
                int_n += 1;
                i += 1;
            } else {
                while i < fmt.len() && fmt[i].is_ascii_digit() {
                    i += 1;
                }
            }
        }
        let mut is_64 = false;
        while i < fmt.len() && b"hljztL".contains(&fmt[i]) {
            if fmt[i] == b'j' || (fmt[i] == b'l' && fmt.get(i + 1) == Some(&b'l')) {
                is_64 = true;
            }
            if fmt[i] == b'L' {
                return None;
            }
            i += 1;
        }
        if i >= fmt.len() {
            return None;
        }
        match fmt[i] {
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => flt_n += 1,
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'c' | b's' | b'p' | b'n' => {
                int_n += if is_32bit && is_64 { 3 } else { 1 };
            }
            _ => return None,
        }
        i += 1;
    }
    Some((int_n, flt_n))
}

/// Return `true` if `rhs` scales an index by the exact element stride `sz` (`* sz` or `<< log2(sz)`).
pub(crate) fn is_const_stride_expr(func: &MidFunc, rhs: ExprId, sz: u64) -> bool {
    match func.exprs[rhs.index()] {
        PureExpr::Binary {
            op: BinaryOp::Mul,
            rhs: s,
            ..
        } => {
            matches!(func.exprs[s.index()], PureExpr::Const { value, .. } if value == u128::from(sz))
        }
        PureExpr::Binary {
            op: BinaryOp::Shl,
            rhs: s,
            ..
        } => matches!(
            func.exprs[s.index()],
            PureExpr::Const { value, .. } if value <= 16 && (1u128 << (value as u32)) == u128::from(sz)
        ),
        _ => false,
    }
}

pub(crate) fn collect_non_ptr_values(func: &MidFunc) -> BTreeSet<crate::ir::ValueId> {
    let mut out = BTreeSet::new();
    let ab = func.addr_bits;
    let ab_bytes = u32::from(ab / 8).max(1);
    for (idx, info) in func.values.iter().enumerate() {
        let vid = crate::ir::ValueId(idx as u32);
        if info.bits != ab {
            out.insert(vid);
        }
    }
    for eff in &func.effects {
        match *eff {
            EffectOp::Load { dst, size, .. } | EffectOp::LoadSlot { dst, size, .. }
                if size < ab_bytes =>
            {
                out.insert(dst);
            }
            EffectOp::Assign { dst, expr } => {
                let scalar = match func.exprs[expr.index()] {
                    PureExpr::Cast {
                        kind: CastKind::ZExt | CastKind::SExt | CastKind::Trunc,
                        src,
                        ..
                    } => func.expr_bits(src).is_some_and(|b| b < ab),
                    PureExpr::Unary {
                        op: UnaryOp::BoolNot | UnaryOp::PopCount | UnaryOp::LzCount,
                        ..
                    } => true,
                    PureExpr::Binary { op, .. } if op.is_predicate() => true,
                    PureExpr::Binary {
                        op:
                            BinaryOp::Mul
                            | BinaryOp::UDiv
                            | BinaryOp::SDiv
                            | BinaryOp::URem
                            | BinaryOp::SRem
                            | BinaryOp::Shl
                            | BinaryOp::LShr
                            | BinaryOp::AShr
                            | BinaryOp::BitXor,
                        ..
                    } => true,
                    PureExpr::Binary {
                        op: BinaryOp::BitAnd,
                        rhs,
                        ..
                    } => matches!(
                        func.exprs[rhs.index()],
                        PureExpr::Const { value, .. } if value <= 0xffff
                    ),
                    PureExpr::Const { value, .. } => (1..0x100).contains(&value),
                    _ => false,
                };
                if scalar {
                    out.insert(dst);
                }
            }
            _ => {}
        }
    }
    out
}
