//! ISA-neutral mini P-Code evaluators for PLT stub resolution and post-DCE tail-call
//! argument recovery (constants and register/stack-slot origin tracking).

use std::collections::BTreeMap;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, ArchId, FastMap, FastSet, Perms, ProgramView, Varnode,
    new_fast_map, new_fast_set,
};
use gndli_decomp::AbiInfo;
use gndli_ir::{mask_u128, resolve_plt_symbol_name_with, sext_u128};
use gndli_lift::{apply_context_paints, normalize_arm_interwork};
use gndli_sleigh::{CompiledIsa, PcodeOp};

/// Lightweight symbolic value tracked during bounded linear P-Code simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MiniVal {
    Const(u128),
    /// Value originating from an entry register offset (e.g. `rdi`, `rsi`, `rax`, `rbx`, `x0`).
    RegOrigin(u64),
    /// Fresh value returned by a distinct call instruction (monotonic per-trace call ID).
    CallRet(u64),
    /// Stack pointer plus signed byte offset relative to function entry SP.
    StackPtr(i64),
    /// Unknown/untracked value (e.g. arithmetic or clobbered caller-saved register).
    Unknown,
}

impl MiniVal {
    const fn as_const(self) -> Option<u128> {
        match self {
            Self::Const(v) => Some(v),
            _ => None,
        }
    }
}

/// Read an aligned 4- or 8-byte word from a `READ && !WRITE` segment (literal pools, `.rodata`).
pub(crate) fn read_ro_word(view: &ProgramView, addr: Address, size: u32) -> Option<u128> {
    let seg = view.segment_at(addr)?;
    if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::WRITE) {
        return None;
    }
    match size {
        // HYGIENE: unmapped/OOB read inside bounded literal-pool probe returns None
        4 => view.read_u32(addr).ok().map(u128::from),
        // HYGIENE: unmapped/OOB read inside bounded literal-pool probe returns None
        8 => view.read_u64(addr).ok().map(u128::from),
        _ => None,
    }
}

/// Decode up to 6 instructions starting at `addr` (up to 32 bytes) to resolve a PLT/thunk stub
/// (including `x86_64`, `aarch64`, `arm`/`thumb`, and `riscv64` `auipc + ld + jalr` stubs)
/// against `reloc_names`.
pub(crate) fn resolve_plt_name(
    view: &ProgramView,
    isa: &CompiledIsa,
    reloc_names: &FastMap<Address, String>,
    addr: Address,
) -> Option<String> {
    resolve_plt_symbol_name_with(view, isa, addr, |target| reloc_names.get(&target).cloned())
}

/// Recover constant integer/address values written to ABI integer argument registers inside
/// `ranges` (used when `gndli-ir` DCE removes `lea rdi, "/bin/true"` before a tail-call jump).
pub(crate) fn decode_tail_arg_consts(
    view: &ProgramView,
    isa: &CompiledIsa,
    ranges: &[AddrRange],
) -> BTreeMap<usize, u128> {
    let mut out = BTreeMap::new();
    let info = isa.info();
    let abi = AbiInfo::from_isa(isa, None);
    let mut regs: FastMap<(AddressSpaceId, u64), u128> = new_fast_map();

    for &range in ranges {
        let max_win: u64 = 256;
        let win_start = if range.len() > max_win {
            let raw = range.end.saturating_sub(max_win);
            if matches!(view.arch(), ArchId::Aarch64 | ArchId::Arm) {
                (raw + 3) & !3
            } else {
                raw
            }
        } else {
            range.start
        };
        let len = range.end.saturating_sub(win_start) as usize;
        if len == 0 {
            continue;
        }
        let win_addr = Address::new(range.space, win_start);
        let Ok(bytes) = view.read_bytes(win_addr, len) else {
            continue;
        };
        let (base_ctx, _, _) = apply_context_paints(view, win_addr, isa.default_context());
        let (start_addr, mut ctx, _) = normalize_arm_interwork(info, win_addr, base_ctx);
        let mut off = 0usize;
        for _ in 0..64 {
            if off >= bytes.len() {
                break;
            }
            let cur = Address::new(start_addr.space, start_addr.offset.wrapping_add(off as u64));
            let Ok(inst) = isa.decode(cur, &bytes[off..], ctx) else {
                break;
            };
            set_pc_u128(view, info, cur, inst.len, &mut regs);
            ctx = inst.next_context;
            off = off.saturating_add(usize::from(inst.len.max(1)));
            for op in &inst.ops {
                let read_vn = |regs: &FastMap<(AddressSpaceId, u64), u128>, vn: Varnode| {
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
                        if let (Some(out_vn), Some(&inp)) = (op.output, op.inputs.first()) {
                            let bits = (out_vn.size.clamp(1, 16) * 8) as u16;
                            if let Some(v) = read_vn(&regs, inp) {
                                regs.insert((out_vn.space, out_vn.offset), mask_u128(v, bits));
                            } else {
                                regs.remove(&(out_vn.space, out_vn.offset));
                            }
                        }
                    }
                    PcodeOp::IntSExt => {
                        if let (Some(out_vn), Some(&inp)) = (op.output, op.inputs.first()) {
                            let ib = (inp.size.clamp(1, 16) * 8) as u16;
                            let ob = (out_vn.size.clamp(1, 16) * 8) as u16;
                            if let Some(v) = read_vn(&regs, inp) {
                                regs.insert(
                                    (out_vn.space, out_vn.offset),
                                    mask_u128(sext_u128(v, ib) as u128, ob),
                                );
                            } else {
                                regs.remove(&(out_vn.space, out_vn.offset));
                            }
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
                        if let (Some(out_vn), Some(&a), Some(&b)) =
                            (op.output, op.inputs.first(), op.inputs.get(1))
                        {
                            let bits = (out_vn.size.clamp(1, 16) * 8) as u16;
                            if let (Some(x), Some(y)) = (read_vn(&regs, a), read_vn(&regs, b)) {
                                let res = eval_pcode_alu(op.op, bits, x, y);
                                regs.insert((out_vn.space, out_vn.offset), mask_u128(res, bits));
                            } else {
                                regs.remove(&(out_vn.space, out_vn.offset));
                            }
                        }
                    }
                    PcodeOp::Call | PcodeOp::CallInd => {
                        regs.clear();
                    }
                    _ => {
                        if let Some(out_vn) = op.output {
                            regs.remove(&(out_vn.space, out_vn.offset));
                        }
                    }
                }
            }
        }
    }

    for (idx, name) in clean_int_arg_regs(info.arch, &abi).iter().enumerate() {
        if let Some(vn) = info.registers.varnode_by_name(name)
            && let Some(&val) = regs.get(&(vn.space, vn.offset))
        {
            out.insert(idx, val);
        }
    }
    out
}

/// Filter out AArch64's `hiddenret` (`x8`) entry from `.cspec` `int_arg_regs` so `x0` is index 0.
pub(crate) fn clean_int_arg_regs(arch: ArchId, abi: &AbiInfo) -> Vec<String> {
    abi.int_arg_regs
        .iter()
        .filter(|name| !(arch == ArchId::Aarch64 && name.eq_ignore_ascii_case("x8")))
        .cloned()
        .collect()
}

/// Trace entry-register, callee-saved call-return, and stack-spill provenance linearly along
/// `ranges` (typically the CFG block path `[free_bb, ..., tail_bb]`) to check whether a
/// tail-call `free(arg0)` receives the exact same argument origin as a prior `free(arg0)` call.
pub(crate) fn tail_free_matches_prior_free(
    view: &ProgramView,
    isa: &CompiledIsa,
    ranges: &[AddrRange],
    free_call_site: Address,
) -> bool {
    let info = isa.info();
    let abi = AbiInfo::from_isa(isa, None);
    let arg_regs = clean_int_arg_regs(info.arch, &abi);
    let Some(arg0_name) = arg_regs.first() else {
        return false;
    };
    let Some(arg0_vn) = lookup_reg_ci(info, arg0_name) else {
        return false;
    };
    let sp_vn = info.sp_varnode();
    let fp_vn = abi
        .frame_pointer
        .as_deref()
        .and_then(|n| lookup_reg_ci(info, n));

    let mut preserved: FastSet<(AddressSpaceId, u64)> = new_fast_set();
    for name in &abi.unaffected {
        if let Some(vn) = lookup_reg_ci(info, name) {
            preserved.insert((vn.space, vn.offset));
        }
    }
    if let Some(sp) = sp_vn {
        preserved.insert((sp.space, sp.offset));
    }
    if let Some(fp) = fp_vn {
        preserved.insert((fp.space, fp.offset));
    }

    let mut killed_on_call: FastSet<(AddressSpaceId, u64)> = new_fast_set();
    for name in arg_regs
        .iter()
        .chain(abi.killed_by_call.iter())
        .chain(abi.int_ret_regs.iter())
    {
        if let Some(vn) = lookup_reg_ci(info, name) {
            let key = (vn.space, vn.offset);
            let in_unaff_range = vn.space == info.register_space
                && abi
                    .unaffected_ranges
                    .iter()
                    .any(|&(s, e)| vn.offset >= s && vn.offset < e);
            if !preserved.contains(&key) && !in_unaff_range {
                killed_on_call.insert(key);
            }
        }
    }

    let mut regs: FastMap<(AddressSpaceId, u64), MiniVal> = new_fast_map();
    let mut stack: FastMap<i64, MiniVal> = new_fast_map();
    // Seed entry argument, return, and callee-saved registers with distinct symbolic origins
    // so live-in pointers carried across blocks (e.g. `malloc` return in `rax` copied into
    // `rdi` and callee-saved `rbx` before `call free`) preserve provenance accurately.
    for name in arg_regs
        .iter()
        .chain(abi.int_ret_regs.iter())
        .chain(abi.unaffected.iter())
    {
        if let Some(vn) = lookup_reg_ci(info, name)
            && Some(vn) != sp_vn
        {
            regs.entry((vn.space, vn.offset))
                .or_insert(MiniVal::RegOrigin(vn.offset));
        }
    }
    if let Some(sp) = sp_vn {
        regs.insert((sp.space, sp.offset), MiniVal::StackPtr(0));
    }

    let mut next_call_id: u64 = 0;
    let mut freed_origin: Option<MiniVal> = None;
    let mut seen_addrs = new_fast_set();
    for &range in ranges {
        let len = range.len().min(256) as usize;
        if len == 0 {
            continue;
        }
        let Ok(bytes) = view.read_bytes(range.start_addr(), len) else {
            continue;
        };
        let (base_ctx, _, _) =
            apply_context_paints(view, range.start_addr(), isa.default_context());
        let (start_addr, mut ctx, _) = normalize_arm_interwork(info, range.start_addr(), base_ctx);
        let mut off = 0usize;
        for _ in 0..64 {
            if off >= bytes.len() {
                break;
            }
            let cur = Address::new(start_addr.space, start_addr.offset.wrapping_add(off as u64));
            if !seen_addrs.insert(cur) {
                break;
            }
            let Ok(inst) = isa.decode(cur, &bytes[off..], ctx) else {
                break;
            };
            ctx = inst.next_context;
            off = off.saturating_add(usize::from(inst.len.max(1)));
            if cur == free_call_site {
                freed_origin = regs.get(&(arg0_vn.space, arg0_vn.offset)).copied();
            }
            for op in &inst.ops {
                let read = |regs: &FastMap<(AddressSpaceId, u64), MiniVal>, vn: Varnode| {
                    if vn.space == info.const_space {
                        MiniVal::Const(u128::from(vn.offset))
                    } else {
                        regs.get(&(vn.space, vn.offset))
                            .copied()
                            .unwrap_or(MiniVal::Unknown)
                    }
                };
                match op.op {
                    PcodeOp::Copy | PcodeOp::IntZExt | PcodeOp::IntSExt => {
                        if let (Some(o), Some(&i)) = (op.output, op.inputs.first()) {
                            let v = read(&regs, i);
                            regs.insert((o.space, o.offset), v);
                        }
                    }
                    PcodeOp::IntAdd => {
                        if let (Some(o), Some(&a), Some(&b)) =
                            (op.output, op.inputs.first(), op.inputs.get(1))
                        {
                            let v = match (read(&regs, a), read(&regs, b)) {
                                (MiniVal::StackPtr(s), MiniVal::Const(c))
                                | (MiniVal::Const(c), MiniVal::StackPtr(s)) => s
                                    .checked_add(c as i64)
                                    .map_or(MiniVal::Unknown, MiniVal::StackPtr),
                                (MiniVal::Const(x), MiniVal::Const(y)) => {
                                    MiniVal::Const(x.wrapping_add(y))
                                }
                                _ => MiniVal::Unknown,
                            };
                            regs.insert((o.space, o.offset), v);
                        }
                    }
                    PcodeOp::IntSub => {
                        if let (Some(o), Some(&a), Some(&b)) =
                            (op.output, op.inputs.first(), op.inputs.get(1))
                        {
                            let v = match (read(&regs, a), read(&regs, b)) {
                                (MiniVal::StackPtr(s), MiniVal::Const(c)) => s
                                    .checked_sub(c as i64)
                                    .map_or(MiniVal::Unknown, MiniVal::StackPtr),
                                (MiniVal::Const(x), MiniVal::Const(y)) => {
                                    MiniVal::Const(x.wrapping_sub(y))
                                }
                                _ => MiniVal::Unknown,
                            };
                            regs.insert((o.space, o.offset), v);
                        }
                    }
                    PcodeOp::Store => {
                        if let (Some(&ptr), Some(&val)) = (op.inputs.get(1), op.inputs.get(2))
                            && let MiniVal::StackPtr(so) = read(&regs, ptr)
                        {
                            let v = read(&regs, val);
                            stack.insert(so, v);
                        }
                    }
                    PcodeOp::Load => {
                        if let (Some(o), Some(&ptr)) = (op.output, op.inputs.get(1)) {
                            let v = match read(&regs, ptr) {
                                MiniVal::StackPtr(so) => {
                                    stack.get(&so).copied().unwrap_or(MiniVal::Unknown)
                                }
                                _ => MiniVal::Unknown,
                            };
                            regs.insert((o.space, o.offset), v);
                        }
                    }
                    PcodeOp::Call | PcodeOp::CallInd => {
                        // Clobber caller-saved registers; preserve callee-saved regs and stack.
                        for &key in &killed_on_call {
                            regs.insert(key, MiniVal::Unknown);
                        }
                        // Tag each distinct call's return register with a fresh `CallRet` origin
                        // so `p = malloc(); free(p); ...; jmp free(p)` matches while distinct
                        // allocations `p = malloc(); q = malloc(); free(p); jmp free(q)` do not.
                        for rv_name in &abi.int_ret_regs {
                            if let Some(rv) = lookup_reg_ci(info, rv_name) {
                                regs.insert((rv.space, rv.offset), MiniVal::CallRet(next_call_id));
                                next_call_id = next_call_id.wrapping_add(1);
                            }
                        }
                        // Undo return-address push (`extrapop`) for x86/x86_64 CALL instructions.
                        let extrapop: i64 = match view.arch() {
                            ArchId::X86_64 => 8,
                            ArchId::X86 => 4,
                            _ => 0,
                        };
                        if extrapop != 0
                            && let Some(sp) = sp_vn
                            && let Some(MiniVal::StackPtr(s)) =
                                regs.get(&(sp.space, sp.offset)).copied()
                            && let Some(restored) = s.checked_add(extrapop)
                        {
                            regs.insert((sp.space, sp.offset), MiniVal::StackPtr(restored));
                        }
                    }
                    _ => {
                        if let Some(o) = op.output {
                            let _prev = regs.insert((o.space, o.offset), MiniVal::Unknown);
                        }
                    }
                }
            }
            // Drop any unused helper warning on `as_const`.
            let _is_const = regs
                .get(&(arg0_vn.space, arg0_vn.offset))
                .and_then(|v| v.as_const());
        }
    }

    match (
        freed_origin,
        regs.get(&(arg0_vn.space, arg0_vn.offset)).copied(),
    ) {
        (Some(MiniVal::RegOrigin(a)), Some(MiniVal::RegOrigin(b)))
        | (Some(MiniVal::CallRet(a)), Some(MiniVal::CallRet(b))) => a == b,
        _ => false,
    }
}

fn lookup_reg_ci(info: &gndli_sleigh::IsaInfo, name: &str) -> Option<Varnode> {
    if let Some(vn) = info.registers.varnode_by_name(name) {
        return Some(vn);
    }
    info.registers
        .all()
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case(name))
        .map(|r| r.varnode(info.register_space))
}

fn set_pc_u128(
    view: &ProgramView,
    info: &gndli_sleigh::IsaInfo,
    cur: Address,
    inst_len: u8,
    regs: &mut FastMap<(AddressSpaceId, u64), u128>,
) {
    if let Some(pc_vn) = info.pc_varnode() {
        let pc_val = match view.arch() {
            ArchId::Arm => cur.offset.wrapping_add(8),
            ArchId::Thumb => cur.offset.wrapping_add(4),
            _ => cur.offset.wrapping_add(u64::from(inst_len)),
        };
        regs.insert((pc_vn.space, pc_vn.offset), u128::from(pc_val));
    }
}

fn eval_pcode_alu(op: PcodeOp, bits: u16, x: u128, y: u128) -> u128 {
    match op {
        PcodeOp::IntAdd => x.wrapping_add(y),
        PcodeOp::IntSub => x.wrapping_sub(y),
        PcodeOp::IntLeft => {
            if y >= 128 {
                0
            } else {
                x.wrapping_shl(y as u32)
            }
        }
        PcodeOp::IntRight => {
            if y >= 128 {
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
                (sx >> (y as u32)) as u128
            }
        }
        PcodeOp::IntAnd => x & y,
        PcodeOp::IntOr => x | y,
        PcodeOp::IntXor => x ^ y,
        _ => 0,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::path::PathBuf;

    use gndli_core::{
        AddrRange, Address, ArchId, Endianness, Perms, ProgramDb, Provenance, ProvenanceKind,
        Segment, new_fast_map,
    };
    use gndli_sleigh::LanguageRegistry;

    use super::resolve_plt_name;

    #[test]
    fn sla_v4_x86_64_plt_pie_non_pie_and_copy() {
        let Ok(sla_dir) = std::env::var("GONDELI_GHIDRA_SLA_DIR") else {
            return;
        };
        let sla_path = PathBuf::from(sla_dir);
        if !sla_path.is_dir() {
            return;
        }
        let mut reg = LanguageRegistry::new();
        reg.scan_processors_dir(&sla_path).expect("scan sla dir");
        let isa = reg
            .load_language("x86:LE:64:default", Some("gcc"))
            .expect("load x86-64 .sla v4");
        let ram = isa.info().default_space;

        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let prov = Provenance::certain(ProvenanceKind::Loader, "test");
        {
            let mut tx = db.begin();
            let mut pie = vec![0x90u8; 0x60];
            pie[0x30..0x36].copy_from_slice(&[0xff, 0x25, 0xca, 0x2f, 0x00, 0x00]); // jmp [0x4000]
            pie[0x50..0x59]
                .copy_from_slice(&[0x48, 0x8b, 0x05, 0xb9, 0x2f, 0x00, 0x00, 0xff, 0xe0]); // mov rax, [0x4010]; jmp rax
            tx.add_segment(
                Segment::initialized(
                    AddrRange::new(ram, 0x1000, 0x1060).expect("range"),
                    Perms::RX,
                    ".plt.sec",
                    Some(0),
                    pie,
                    prov.clone(),
                )
                .expect("seg"),
            )
            .expect("add pie");
            let mut nopie = vec![0x90u8; 0x50];
            nopie[0x30..0x36].copy_from_slice(&[0xff, 0x25, 0xca, 0x2f, 0x00, 0x00]); // jmp [0x404000]
            nopie[0x40..0x47].copy_from_slice(&[0xff, 0x24, 0x25, 0x08, 0x40, 0x40, 0x00]); // jmp [0x404008]
            tx.add_segment(
                Segment::initialized(
                    AddrRange::new(ram, 0x40_1000, 0x40_1050).expect("range"),
                    Perms::RX,
                    ".plt",
                    Some(0),
                    nopie,
                    prov,
                )
                .expect("seg"),
            )
            .expect("add nopie");
            tx.commit().expect("commit");
        }
        let view = db.view();
        let mut relocs = new_fast_map();
        relocs.insert(Address::new(ram, 0x4000), "puts".to_string());
        relocs.insert(Address::new(ram, 0x4010), "memcpy".to_string());
        relocs.insert(Address::new(ram, 0x40_4000), "malloc".to_string());
        relocs.insert(Address::new(ram, 0x40_4008), "free".to_string());
        for (off, want) in [
            (0x1030u64, "puts"),
            (0x1050, "memcpy"),
            (0x40_1030, "malloc"),
            (0x40_1040, "free"),
        ] {
            let got = resolve_plt_name(&view, &isa, &relocs, Address::new(ram, off));
            assert_eq!(got.as_deref(), Some(want), "stub {off:#x}");
        }
    }
}
