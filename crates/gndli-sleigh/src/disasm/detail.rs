//! ISA-agnostic structured instruction detail extraction from P-Code and [`crate::RegisterMap`].
//!
//! Because every SLEIGH specification emits canonical flat P-Code alongside a
//! [`crate::RegisterMap`], this module computes instruction groups, branch targets,
//! explicit vs. implicit register reads/writes, and parsed operands uniformly
//! across all supported ISAs without per-architecture decoder tables.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{AddressSpaceId, ArchId, Varnode};
use serde::{Deserialize, Serialize};

use crate::isa::{CompiledIsa, IsaInfo};
use crate::model::{DecodedInst, PcodeOp, RegisterDef};

const SIZE_BYTE: u32 = 1;
const SIZE_WORD: u32 = 2;
const SIZE_DWORD: u32 = 4;
const SIZE_QWORD: u32 = 8;
const SIZE_OWORD: u32 = 16;
const SIZE_YMMWORD: u32 = 32;
const SIZE_ZMMWORD: u32 = 64;
const RADIX_HEX: u32 = 16;
const RADIX_BIN: u32 = 2;
const RADIX_DEC: u32 = 10;

/// Coarse semantic group tag assigned to a disassembled instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InsnGroup {
    /// Unconditional, conditional, or indirect jump/branch.
    Jump,
    /// Direct or indirect subroutine call.
    Call,
    /// Subroutine or interrupt return.
    Ret,
    /// Software interrupt, breakpoint, or trap.
    Int,
    /// System call / supervisor call.
    Syscall,
    /// Direct PC-relative or immediate-target branch/call.
    BranchRelative,
    /// Indirect (register or memory) branch/call.
    BranchIndirect,
    /// Conditional branch/jump.
    BranchConditional,
    /// Reads from a memory address space.
    MemRead,
    /// Writes to a memory address space.
    MemWrite,
    /// Floating-point operation.
    Float,
    /// Privileged, system-register, or supervisor operation.
    Privileged,
    /// Raw data pseudo-instruction emitted in `skip_data` mode.
    Data,
}

/// Read/write access classification for an operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OperandAccess {
    /// Operand is only read.
    Read,
    /// Operand is only written.
    Write,
    /// Operand is both read and written.
    ReadWrite,
}

/// Parsed display-level instruction operand.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisasmOperand {
    /// Named architectural register.
    Reg {
        /// Canonical register name from [`crate::RegisterMap`].
        name: String,
        /// Register width in bytes.
        size: u32,
        /// Read/write access mode inferred from P-Code.
        access: OperandAccess,
    },
    /// Signed integer immediate value.
    Imm {
        /// Decoded immediate value.
        value: i64,
    },
    /// Memory reference expression (e.g. `qword ptr [rbp - 8]` or `0x10(sp)`).
    Mem {
        /// Target address space name (e.g. `ram` or a segment prefix like `fs`).
        space: String,
        /// Normalized inner/full address expression.
        expr: String,
        /// Explicit access width in bytes when stated in the operand text.
        size: Option<u32>,
        /// Read/write access mode inferred from P-Code.
        access: OperandAccess,
    },
    /// Resolved direct branch or call target address.
    Addr {
        /// Target offset in the default address space.
        target: u64,
    },
    /// Unclassified operand text preserved verbatim.
    Raw(String),
}

/// Capstone-style structured metadata derived from a [`DecodedInst`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisasmDetail {
    /// Sorted unique semantic group tags.
    pub groups: Vec<InsnGroup>,
    /// Direct branch or call target offset in the default space, if any.
    pub branch_target: Option<u64>,
    /// `true` when the instruction performs a conditional control transfer.
    pub is_conditional: bool,
    /// Sorted unique registers explicitly referenced and read.
    pub regs_read: Vec<String>,
    /// Sorted unique registers explicitly referenced and written.
    pub regs_write: Vec<String>,
    /// Sorted unique registers read implicitly (not named in operands, e.g. flags/SP).
    pub implicit_regs_read: Vec<String>,
    /// Sorted unique registers written implicitly (not named in operands, e.g. flags/SP/LR).
    pub implicit_regs_write: Vec<String>,
    /// Ordered operands parsed from the SLEIGH operand text.
    pub operands: Vec<DisasmOperand>,
}

/// Build a [`DisasmDetail`] for a `skip_data` raw-byte pseudo-instruction.
pub(crate) fn data_detail() -> DisasmDetail {
    DisasmDetail {
        groups: vec![InsnGroup::Data],
        ..DisasmDetail::default()
    }
}

/// Split an operand list on top-level commas, respecting `[...]`, `(...)`, and `{...}`.
pub(crate) fn split_operands(text: &str) -> Vec<&str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut bracket = 0usize;
    let mut paren = 0usize;
    let mut brace = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        match ch {
            '[' => bracket += 1,
            ']' => bracket = bracket.saturating_sub(1),
            '(' => paren += 1,
            ')' => paren = paren.saturating_sub(1),
            '{' => brace += 1,
            '}' => brace = brace.saturating_sub(1),
            ',' if bracket == 0 && paren == 0 && brace == 0 => {
                let piece = trimmed[start..idx].trim();
                if !piece.is_empty() {
                    parts.push(piece);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = trimmed[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Extract structured detail for `inst` using `isa`'s P-Code, spaces, userops, and registers.
pub(crate) fn extract_detail(isa: &CompiledIsa, inst: &DecodedInst) -> DisasmDetail {
    let info = isa.info();
    let mut groups = BTreeSet::new();
    let mut branch_target = None;
    let mut is_conditional = false;
    let mut all_read: BTreeSet<String> = BTreeSet::new();
    let mut all_write: BTreeSet<String> = BTreeSet::new();
    let mut has_mem_read = false;
    let mut has_mem_write = false;
    let mut has_intra_cbranch = false;

    let mut written_before_read: BTreeSet<String> = BTreeSet::new();

    for op in &inst.ops {
        let mut st = OpClassifyState {
            groups: &mut groups,
            branch_target: &mut branch_target,
            is_conditional: &mut is_conditional,
            has_mem_read: &mut has_mem_read,
            has_mem_write: &mut has_mem_write,
            has_intra_cbranch: &mut has_intra_cbranch,
        };
        classify_op_inner(
            info,
            op.op,
            &op.inputs,
            op.user_op.and_then(|uid| info.user_op_name(uid)),
            &mut st,
        );
        for &inp in &op.inputs {
            if let Some(name) = resolve_reg_name(info, inp)
                && !written_before_read.contains(&name)
            {
                let _inserted = all_read.insert(name);
            }
        }
        if let Some(out) = op.output
            && let Some(name) = resolve_reg_name(info, out)
        {
            if !all_read.contains(&name) {
                let _w = written_before_read.insert(name.clone());
            }
            let _inserted = all_write.insert(name);
        }
    }

    // Predicated non-Branch transfers (e.g. ARM `BLEQ`, `BXEQ LR`) gate a `Call`/`Return`/`BranchInd`
    // behind an intra-instruction relative `CBranch` in `const` space.
    if has_intra_cbranch
        && (groups.contains(&InsnGroup::Jump)
            || groups.contains(&InsnGroup::Call)
            || groups.contains(&InsnGroup::Ret))
    {
        let _cond = groups.insert(InsnGroup::BranchConditional);
        is_conditional = true;
    }

    let raw_ops = split_operands(&inst.operands_text);
    let mut explicit_lower: BTreeSet<String> = BTreeSet::new();
    let mut reg_cache: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let default_space_name = info
        .space(info.default_space)
        .map_or("ram", |sp| sp.name.as_str());
    let mnem_lower = inst.mnemonic.trim().to_ascii_lowercase();

    let op_ctx = OperandCtx {
        info,
        mnem_lower: &mnem_lower,
        default_space_name,
        branch_target,
        all_read: &all_read,
        all_write: &all_write,
        has_mem_read,
        has_mem_write,
        total_ops: raw_ops.len(),
    };
    let mut operands = Vec::with_capacity(raw_ops.len());
    for (idx, raw) in raw_ops.iter().enumerate() {
        operands.push(parse_operand(
            raw,
            idx,
            &op_ctx,
            &mut reg_cache,
            &mut explicit_lower,
        ));
    }

    let mut regs_read = Vec::new();
    let mut implicit_regs_read = Vec::new();
    for reg in all_read {
        if explicit_lower.contains(&reg.to_ascii_lowercase()) {
            regs_read.push(reg);
        } else {
            implicit_regs_read.push(reg);
        }
    }

    let mut regs_write = Vec::new();
    let mut implicit_regs_write = Vec::new();
    for reg in all_write {
        if explicit_lower.contains(&reg.to_ascii_lowercase()) {
            regs_write.push(reg);
        } else {
            implicit_regs_write.push(reg);
        }
    }

    DisasmDetail {
        groups: groups.into_iter().collect(),
        branch_target,
        is_conditional,
        regs_read,
        regs_write,
        implicit_regs_read,
        implicit_regs_write,
        operands,
    }
}

struct OpClassifyState<'a> {
    groups: &'a mut BTreeSet<InsnGroup>,
    branch_target: &'a mut Option<u64>,
    is_conditional: &'a mut bool,
    has_mem_read: &'a mut bool,
    has_mem_write: &'a mut bool,
    has_intra_cbranch: &'a mut bool,
}

#[inline]
fn classify_op_inner(
    info: &IsaInfo,
    op: PcodeOp,
    inputs: &[Varnode],
    user_op_name: Option<&str>,
    st: &mut OpClassifyState<'_>,
) {
    match op {
        PcodeOp::Branch => {
            if let Some(target) = inputs.first() {
                if target.space == info.const_space {
                    // Intra-instruction relative P-Code branch; not an architectural jump.
                    return;
                }
                let _ins = st.groups.insert(InsnGroup::Jump);
                if target.space == info.default_space {
                    let _rel = st.groups.insert(InsnGroup::BranchRelative);
                    if st.branch_target.is_none() {
                        *st.branch_target = Some(target.offset);
                    }
                }
            }
        }
        PcodeOp::CBranch => {
            if let Some(target) = inputs.first() {
                if target.space == info.const_space {
                    *st.has_intra_cbranch = true;
                    return;
                }
                let _ins = st.groups.insert(InsnGroup::Jump);
                let _cond = st.groups.insert(InsnGroup::BranchConditional);
                *st.is_conditional = true;
                if target.space == info.default_space {
                    let _rel = st.groups.insert(InsnGroup::BranchRelative);
                    if st.branch_target.is_none() {
                        *st.branch_target = Some(target.offset);
                    }
                }
            }
        }
        PcodeOp::BranchInd => {
            let _j = st.groups.insert(InsnGroup::Jump);
            let _i = st.groups.insert(InsnGroup::BranchIndirect);
        }
        PcodeOp::Call => {
            let _c = st.groups.insert(InsnGroup::Call);
            if let Some(target) = inputs.first()
                && target.space == info.default_space
            {
                let _rel = st.groups.insert(InsnGroup::BranchRelative);
                if st.branch_target.is_none() {
                    *st.branch_target = Some(target.offset);
                }
            }
        }
        PcodeOp::CallInd => {
            let _c = st.groups.insert(InsnGroup::Call);
            let _i = st.groups.insert(InsnGroup::BranchIndirect);
        }
        PcodeOp::Return => {
            let _r = st.groups.insert(InsnGroup::Ret);
        }
        PcodeOp::Load => {
            let _m = st.groups.insert(InsnGroup::MemRead);
            *st.has_mem_read = true;
        }
        PcodeOp::Store => {
            let _m = st.groups.insert(InsnGroup::MemWrite);
            *st.has_mem_write = true;
        }
        PcodeOp::FloatEqual
        | PcodeOp::FloatNotEqual
        | PcodeOp::FloatLess
        | PcodeOp::FloatLessEqual
        | PcodeOp::FloatNaN
        | PcodeOp::FloatAdd
        | PcodeOp::FloatDiv
        | PcodeOp::FloatMult
        | PcodeOp::FloatSub
        | PcodeOp::FloatNeg
        | PcodeOp::FloatAbs
        | PcodeOp::FloatSqrt
        | PcodeOp::FloatInt2Float
        | PcodeOp::FloatFloat2Float
        | PcodeOp::FloatTrunc
        | PcodeOp::FloatCeil
        | PcodeOp::FloatFloor
        | PcodeOp::FloatRound => {
            let _f = st.groups.insert(InsnGroup::Float);
        }
        PcodeOp::CallOther => {
            if let Some(name) = user_op_name {
                classify_user_op(name, st.groups);
            }
        }
        _ => {}
    }
}

fn classify_user_op(name: &str, groups: &mut BTreeSet<InsnGroup>) {
    let lower = name.to_ascii_lowercase();
    let is_syscall = lower == "syscall"
        || lower == "sysenter"
        || lower == "svc"
        || lower == "swi"
        || lower == "ecall"
        || lower == "sc"
        || lower.contains("syscall")
        || lower.contains("supervisorcall")
        || lower.contains("systemcall");
    if is_syscall {
        let _ins = groups.insert(InsnGroup::Syscall);
    }
    let is_int = lower == "swi"
        || lower == "int"
        || lower == "trap"
        || lower == "brk"
        || lower == "bkpt"
        || lower == "ebreak"
        || lower == "break"
        || lower.contains("interrupt")
        || lower.contains("breakpoint")
        || lower.contains("softwaretrap")
        || lower.contains("invalidinstruction")
        || lower.contains("halt_");
    if is_int {
        let _ins = groups.insert(InsnGroup::Int);
    }
    let is_priv = matches!(
        lower.as_str(),
        "msr"
            | "mrs"
            | "wrmsr"
            | "rdmsr"
            | "eret"
            | "iret"
            | "sysret"
            | "sysexit"
            | "mret"
            | "sret"
            | "uret"
            | "rfi"
            | "rfid"
            | "cli"
            | "sti"
            | "hlt"
            | "wfi"
            | "wfe"
            | "in"
            | "out"
            | "lgdt"
            | "lidt"
            | "ltr"
            | "invlpg"
            | "mcr"
            | "mrc"
            | "cps"
            | "mfc0"
            | "mtc0"
            | "mfmsr"
            | "mtmsr"
    ) || lower.contains("systemregister")
        || lower.contains("specialregister")
        || lower.contains("privilege")
        || lower.contains("tlbi")
        || lower.contains("setcontrol")
        || lower.contains("getcontrol")
        || lower.starts_with("csrr")
        || lower.starts_with("csrw");
    if is_priv {
        let _ins = groups.insert(InsnGroup::Privileged);
    }
}

fn resolve_reg_name(info: &IsaInfo, vn: Varnode) -> Option<String> {
    if vn.space != info.register_space || vn.space == AddressSpaceId(u16::MAX) {
        return None;
    }
    info.registers
        .exact(vn)
        .or_else(|| info.registers.enclosing(vn))
        .map(|def| def.name.clone())
}

fn lookup_reg_ci<'a>(
    info: &'a IsaInfo,
    token: &str,
    cache: &mut BTreeMap<String, Option<usize>>,
) -> Option<&'a RegisterDef> {
    let clean = token.trim().trim_start_matches(['$', '%']);
    if clean.is_empty() {
        return None;
    }
    let key = clean.to_ascii_lowercase();
    if let Some(&cached) = cache.get(&key) {
        return cached.map(|idx| &info.registers.all()[idx]);
    }
    let all = info.registers.all();
    let found = info
        .registers
        .by_name(clean)
        .or_else(|| info.registers.by_name(&key))
        .or_else(|| info.registers.by_name(&clean.to_ascii_uppercase()))
        .and_then(|def| {
            all.iter()
                .position(|r| r.name == def.name && r.offset == def.offset && r.size == def.size)
        })
        .or_else(|| all.iter().position(|r| r.name.eq_ignore_ascii_case(clean)));
    let _prev = cache.insert(key, found);
    found.map(|idx| &all[idx])
}

fn insert_explicit_with_parent(
    info: &IsaInfo,
    def: &RegisterDef,
    explicit_lower: &mut BTreeSet<String>,
) {
    let _ins = explicit_lower.insert(def.name.to_ascii_lowercase());
    // When SLEIGH zero-extends a 32-bit write into the enclosing 64-bit parent (e.g.
    // `EAX` -> `RAX`, `w0` -> `x0`), count that parent as explicitly referenced too.
    let vn = def.varnode(info.register_space);
    if let Some(parent) = info.registers.enclosing(vn) {
        let _p = explicit_lower.insert(parent.name.to_ascii_lowercase());
    }
}

fn record_explicit_regs(
    info: &IsaInfo,
    text: &str,
    cache: &mut BTreeMap<String, Option<usize>>,
    explicit_lower: &mut BTreeSet<String>,
) {
    let mut tok_start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        let is_ident = ch.is_ascii_alphanumeric() || ch == '_' || ch == '$';
        match (tok_start, is_ident) {
            (None, true) => tok_start = Some(idx),
            (Some(s), false) => {
                if let Some(def) = lookup_reg_ci(info, &text[s..idx], cache) {
                    insert_explicit_with_parent(info, def, explicit_lower);
                }
                tok_start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = tok_start
        && let Some(def) = lookup_reg_ci(info, &text[s..], cache)
    {
        insert_explicit_with_parent(info, def, explicit_lower);
    }
}

const SIZE_FWORD: u32 = 6;
const SIZE_TBYTE: u32 = 10;

fn parse_size_prefix(raw: &str) -> SizePrefix<'_> {
    let lower = raw.to_ascii_lowercase();
    let table: &[(&str, u32)] = &[
        ("zmmword ptr ", SIZE_ZMMWORD),
        ("ymmword ptr ", SIZE_YMMWORD),
        ("xmmword ptr ", SIZE_OWORD),
        ("oword ptr ", SIZE_OWORD),
        ("qword ptr ", SIZE_QWORD),
        ("dword ptr ", SIZE_DWORD),
        ("word ptr ", SIZE_WORD),
        ("byte ptr ", SIZE_BYTE),
        ("tbyte ptr ", SIZE_TBYTE),
        ("fword ptr ", SIZE_FWORD),
        ("qword ", SIZE_QWORD),
        ("dword ", SIZE_DWORD),
        ("word ", SIZE_WORD),
        ("byte ", SIZE_BYTE),
    ];
    for &(prefix, sz) in table {
        if lower.starts_with(prefix) {
            return SizePrefix {
                size: Some(sz),
                rest: raw[prefix.len()..].trim(),
            };
        }
    }
    SizePrefix {
        size: None,
        rest: raw,
    }
}

struct SizePrefix<'a> {
    size: Option<u32>,
    rest: &'a str,
}

fn is_disp_paren_mem(text: &str) -> bool {
    let Some(open) = text.find('(') else {
        return false;
    };
    let Some(close) = text.rfind(')') else {
        return false;
    };
    if close <= open + 1 || close + 1 != text.len() {
        return false;
    }
    let disp = text[..open].trim();
    disp.is_empty() || parse_signed_int(disp).is_some()
}

/// Parse an optional `#`/`$`-prefixed signed decimal, `0x` hex, or `0b` binary integer.
pub(crate) fn parse_signed_int(raw: &str) -> Option<i64> {
    let s = raw.trim().trim_start_matches(['#', '$']).trim();
    if s.is_empty() {
        return None;
    }
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest.trim())
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest.trim())
    } else {
        (false, s)
    };
    let mag_res = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u128::from_str_radix(hex, RADIX_HEX)
    } else if let Some(bin) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        u128::from_str_radix(bin, RADIX_BIN)
    } else {
        u128::from_str_radix(body, RADIX_DEC)
    };
    let mag = match mag_res {
        Ok(v) => v,
        Err(_err) => return None,
    };
    if neg {
        let abs_min = (i64::MIN as i128).unsigned_abs();
        if mag > abs_min {
            None
        } else if mag == abs_min {
            Some(i64::MIN)
        } else {
            Some(-(mag as i64))
        }
    } else if mag <= u128::from(u64::MAX) {
        Some((mag as u64) as i64)
    } else {
        None
    }
}

struct OperandCtx<'a> {
    info: &'a IsaInfo,
    mnem_lower: &'a str,
    default_space_name: &'a str,
    branch_target: Option<u64>,
    all_read: &'a BTreeSet<String>,
    all_write: &'a BTreeSet<String>,
    has_mem_read: bool,
    has_mem_write: bool,
    total_ops: usize,
}

fn reg_or_enclosing_in(info: &IsaInfo, def: &RegisterDef, set: &BTreeSet<String>) -> bool {
    if set.contains(&def.name) {
        return true;
    }
    let vn = def.varnode(info.register_space);
    info.registers
        .enclosing(vn)
        .is_some_and(|parent| set.contains(&parent.name))
}

fn parse_operand(
    raw: &str,
    idx: usize,
    ctx: &OperandCtx<'_>,
    reg_cache: &mut BTreeMap<String, Option<usize>>,
    explicit_lower: &mut BTreeSet<String>,
) -> DisasmOperand {
    let trimmed = raw.trim();
    record_explicit_regs(ctx.info, trimmed, reg_cache, explicit_lower);

    let parsed_prefix = parse_size_prefix(trimmed);
    let size_hint = parsed_prefix.size;
    let body = parsed_prefix.rest;
    if body.contains('[') && body.contains(']') {
        let (space, expr) = match body.split_once(':') {
            Some((seg, rest)) if !seg.contains('[') && rest.trim_start().starts_with('[') => {
                (seg.trim().to_string(), rest.trim().to_string())
            }
            _ => (ctx.default_space_name.to_string(), body.to_string()),
        };
        let access = infer_mem_access(ctx.info.arch, idx, ctx.total_ops, ctx);
        return DisasmOperand::Mem {
            space,
            expr,
            size: size_hint,
            access,
        };
    }

    if is_disp_paren_mem(body) {
        let access = infer_mem_access(ctx.info.arch, idx, ctx.total_ops, ctx);
        return DisasmOperand::Mem {
            space: ctx.default_space_name.to_string(),
            expr: body.to_string(),
            size: size_hint,
            access,
        };
    }

    if let Some(def) = lookup_reg_ci(ctx.info, body, reg_cache) {
        let is_r = reg_or_enclosing_in(ctx.info, def, ctx.all_read);
        let is_w = reg_or_enclosing_in(ctx.info, def, ctx.all_write);
        let access = match (is_r, is_w) {
            (true, true) => OperandAccess::ReadWrite,
            (false, true) => OperandAccess::Write,
            _ => OperandAccess::Read,
        };
        return DisasmOperand::Reg {
            name: def.name.clone(),
            size: def.size,
            access,
        };
    }

    if let Some(value) = parse_signed_int(body) {
        if let Some(target) = ctx.branch_target
            && (value as u64) == target
        {
            return DisasmOperand::Addr { target };
        }
        return DisasmOperand::Imm { value };
    }

    DisasmOperand::Raw(trimmed.to_string())
}

fn infer_mem_access(
    arch: ArchId,
    idx: usize,
    total_ops: usize,
    ctx: &OperandCtx<'_>,
) -> OperandAccess {
    // Address-computation-only mnemonics (`lea`) do not dereference memory.
    if !ctx.has_mem_read && !ctx.has_mem_write {
        return OperandAccess::Read;
    }
    if matches!(arch, ArchId::X86 | ArchId::X86_64) {
        // Stack-touching unary mnemonics: `push [mem]` / `call [mem]` read their explicit mem
        // operand while writing the stack; `pop [mem]` writes its explicit mem operand.
        if total_ops == 1 {
            if matches!(ctx.mnem_lower, "push" | "call" | "jmp") {
                return OperandAccess::Read;
            }
            if ctx.mnem_lower == "pop" {
                return OperandAccess::Write;
            }
        }
    }
    match (ctx.has_mem_read, ctx.has_mem_write) {
        (true, true) => {
            if matches!(arch, ArchId::X86 | ArchId::X86_64) && total_ops == 2 && idx == 1 {
                OperandAccess::Read
            } else {
                OperandAccess::ReadWrite
            }
        }
        (false, true) => OperandAccess::Write,
        _ => OperandAccess::Read,
    }
}
