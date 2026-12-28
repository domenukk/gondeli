//! Clean-room, deterministic two-tier assembler and detour trampoline encoder.
//!
//! - **Tier 1 (`MiniAssembler`):** Instant, zero-`.sla` encoder for `x86`, `x86_64`,
//!   `aarch64`, `arm`, `thumb`, `riscv32`, and `riscv64`, paired with a two-pass
//!   frontend supporting labels (including local `1:`/`1b`/`1f`), directives,
//!   constant expressions, external symbol resolution, and branch relaxation.
//! - **Tier 2 (`SleighAssembler`):** Inverse assembler over `.sla` v4 / `.gisa`
//!   specifications covering all 137+ SLEIGH ISAs with mandatory round-trip decode
//!   verification.
//! - **Facade (`Assembler`):** Dispatches to Tier 1 and falls back to Tier 2 when
//!   backed by a [`crate::CompiledIsa`].

mod aarch64;
mod arm;
mod ext;
pub mod frontend;
mod frontend_expr;
mod riscv;
pub(crate) mod sleigh_index;
mod sleigh_mod;
mod sleigh_parse;
mod sleigh_solve;
mod x86;

use std::cell::RefCell;
use std::sync::Arc;

use gndli_core::{ArchId, Endianness};

use crate::backend::Decoder;
use crate::context::ContextState;
use crate::disasm::{DisasmMode, apply_mode_to_context};
use crate::error::SleighError;
use crate::isa::CompiledIsa;

pub use frontend::{AssembledCode, MAX_RELAX_PASSES, SymResolver};
pub use sleigh_mod::SleighAssembler;

/// Maximum permitted byte length for [`emit_nop_sled`] (16 MiB OOM guard).
pub const MAX_NOP_SLED_BYTES: usize = 16 * 1024 * 1024;

const RADIX_HEX: u32 = 16;
const RADIX_BIN: u32 = 2;
const RADIX_DEC: u32 = 10;

/// Clean-room deterministic Tier-1 assembler supporting core patching and ISA encodings.
#[derive(Clone, Copy, Debug, Default)]
pub struct MiniAssembler;

impl MiniAssembler {
    /// Assemble one or more `;`- or newline-separated instructions, labels, and directives
    /// for `arch` starting at `addr`.
    pub fn assemble(arch: ArchId, addr: u64, asm: &str) -> Result<Vec<u8>, SleighError> {
        let code = frontend::assemble_source(
            arch,
            Endianness::Little,
            addr,
            asm,
            None,
            Self::assemble_one,
            |_mode| Ok(()),
        )?;
        Ok(code.bytes)
    }

    /// Assemble one or more `;`- or newline-separated instructions for `arch` starting at `addr`,
    /// verifying every emitted statement by decoding it back through `decoder` under `ctx`
    /// (checking no decode error, exact consumed byte length, and canonical mnemonic match).
    ///
    /// Fails closed when `decoder` suppresses display mnemonics (e.g. `exec_only` mode).
    pub fn assemble_verified(
        decoder: &dyn Decoder,
        arch: ArchId,
        addr: u64,
        mut ctx: ContextState,
        asm: &str,
    ) -> Result<Vec<u8>, SleighError> {
        let dec_arch = decoder.isa_info().arch;
        let arch_ok = dec_arch == arch
            || (matches!(dec_arch, ArchId::Arm | ArchId::Thumb)
                && matches!(arch, ArchId::Arm | ArchId::Thumb));
        if !arch_ok {
            return Err(asm_err(format!(
                "assemble_verified arch mismatch: requested `{arch}`, decoder is `{dec_arch}`"
            )));
        }
        let mut out = Vec::new();
        let mut pc = addr;
        for line in asm.lines() {
            let no_comment = match line.find("//") {
                Some(idx) => &line[..idx],
                None => line,
            };
            for part in no_comment.split(';') {
                let trimmed = part.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let encoded = Self::assemble_one(arch, pc, trimmed)?;
                ext::verify_encoded_stmt(decoder, arch, pc, &mut ctx, trimmed, &encoded)?;
                pc = pc.wrapping_add(encoded.len() as u64);
                out.extend_from_slice(&encoded);
            }
        }
        if out.is_empty() {
            return Err(asm_err("empty assembly input"));
        }
        Ok(out)
    }

    /// Assemble a single instruction string for `arch` placed at virtual address `addr`.
    pub fn assemble_one(arch: ArchId, addr: u64, insn: &str) -> Result<Vec<u8>, SleighError> {
        let trimmed = insn.trim();
        if trimmed.is_empty() {
            return Err(asm_err("empty instruction"));
        }
        let (raw_mnem, raw_ops) = match trimmed.find(char::is_whitespace) {
            Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
            None => (trimmed, ""),
        };
        let mnem = raw_mnem.to_ascii_lowercase();
        let ops = split_operands(raw_ops);
        match arch {
            ArchId::X86 => x86::encode_x86(addr, &mnem, &ops, false),
            ArchId::X86_64 => x86::encode_x86(addr, &mnem, &ops, true),
            ArchId::Aarch64 => aarch64::encode_aarch64(addr, &mnem, &ops),
            ArchId::Arm => arm::encode_arm(addr, &mnem, &ops),
            ArchId::Thumb => arm::encode_thumb(addr, &mnem, &ops),
            ArchId::Riscv32 => riscv::encode_riscv(addr, &mnem, &ops, false),
            ArchId::Riscv64 => riscv::encode_riscv(addr, &mnem, &ops, true),
            other => Err(asm_err(format!("unsupported assembler arch `{other}`"))),
        }
    }

    /// Emit a control-flow detour trampoline from `from_va` to `to_va` for `arch`.
    pub fn emit_detour(arch: ArchId, from_va: u64, to_va: u64) -> Result<Vec<u8>, SleighError> {
        emit_detour(arch, from_va, to_va)
    }

    /// Emit an architectural NOP sled of exact byte length `len` for `arch`.
    pub fn emit_nop_sled(arch: ArchId, len: usize) -> Result<Vec<u8>, SleighError> {
        emit_nop_sled(arch, len)
    }
}

/// Unified two-tier assembler facade combining Tier-1 [`MiniAssembler`] with optional
/// Tier-2 [`SleighAssembler`] fallback and mandatory round-trip verification.
#[derive(Clone, Debug)]
pub struct Assembler {
    arch: ArchId,
    endian: Endianness,
    isa: Option<Arc<CompiledIsa>>,
    context: ContextState,
    mode: DisasmMode,
}

impl Assembler {
    /// Creates a Tier-1-only [`Assembler`] for `arch` (zero `.sla` files required).
    #[must_use]
    pub fn new(arch: ArchId) -> Self {
        let endian = arch.default_endianness().unwrap_or(Endianness::Little);
        Self {
            arch,
            endian,
            isa: None,
            context: ContextState::ZERO,
            mode: DisasmMode::DEFAULT,
        }
    }

    /// Creates an ISA-backed [`Assembler`] using Tier-1 + Tier-2 fallback and round-trip
    /// verification through `isa`.
    ///
    /// Fails loudly if `isa` is loaded in `exec_only` mode.
    pub fn with_isa(isa: Arc<CompiledIsa>) -> Result<Self, SleighError> {
        if isa.is_exec_only() {
            return Err(SleighError::UnsupportedSpec(
                "Assembler::with_isa requires full display tables (exec_only ISA is unsupported)"
                    .to_string(),
            ));
        }
        let info = isa.info();
        let context = isa.default_context();
        Ok(Self {
            arch: info.arch,
            endian: info.endian,
            isa: Some(isa),
            context,
            mode: DisasmMode::DEFAULT,
        })
    }

    /// Updates the active mode (`ARM`, `THUMB`, `MODE16`, `MODE32`, `MODE64`, endianness).
    pub fn set_mode(&mut self, mode: DisasmMode) -> Result<(), SleighError> {
        if let Some(ref isa) = self.isa {
            let mut next = isa.default_context();
            apply_mode_to_context(isa, mode, &mut next)?;
            self.context = next;
        }
        if mode.contains(DisasmMode::THUMB) && matches!(self.arch, ArchId::Arm | ArchId::Thumb) {
            self.arch = ArchId::Thumb;
        } else if mode.contains(DisasmMode::ARM) && matches!(self.arch, ArchId::Arm | ArchId::Thumb)
        {
            self.arch = ArchId::Arm;
        } else if mode.contains(DisasmMode::MODE32)
            && matches!(self.arch, ArchId::X86 | ArchId::X86_64)
        {
            self.arch = ArchId::X86;
        } else if mode.contains(DisasmMode::MODE64)
            && matches!(self.arch, ArchId::X86 | ArchId::X86_64)
        {
            self.arch = ArchId::X86_64;
        }
        if mode.contains(DisasmMode::BIG_ENDIAN) {
            self.endian = Endianness::Big;
        } else if mode.contains(DisasmMode::LITTLE_ENDIAN) {
            self.endian = Endianness::Little;
        }
        self.mode = mode;
        Ok(())
    }

    /// Returns the active [`DisasmMode`].
    #[must_use]
    pub const fn mode(&self) -> DisasmMode {
        self.mode
    }

    /// Returns the active [`ContextState`].
    #[must_use]
    pub const fn context(&self) -> ContextState {
        self.context
    }

    /// Replaces the active [`ContextState`].
    pub fn set_context(&mut self, ctx: ContextState) {
        self.context = ctx;
    }

    /// Assembles multi-statement source text (with labels, directives, and expressions)
    /// starting at `addr`.
    pub fn assemble(&self, addr: u64, src: &str) -> Result<AssembledCode, SleighError> {
        self.assemble_inner(addr, src, None)
    }

    /// Assembles multi-statement source text starting at `addr` with an external symbol
    /// resolver callback.
    pub fn assemble_with_resolver(
        &self,
        addr: u64,
        src: &str,
        resolver: &dyn Fn(&str) -> Option<u64>,
    ) -> Result<AssembledCode, SleighError> {
        self.assemble_inner(addr, src, Some(resolver))
    }

    /// Assembles a single instruction string at `addr`.
    pub fn assemble_one(&self, addr: u64, insn: &str) -> Result<Vec<u8>, SleighError> {
        let mut ctx = self.context;
        self.encode_single(self.arch, addr, insn, &mut ctx)
    }

    fn assemble_inner(
        &self,
        addr: u64,
        src: &str,
        resolver: Option<frontend::DynSymResolver<'_>>,
    ) -> Result<AssembledCode, SleighError> {
        let ctx_cell = RefCell::new(self.context);
        frontend::assemble_source(
            self.arch,
            self.endian,
            addr,
            src,
            resolver,
            |arch, pc, stmt| {
                let mut ctx = *ctx_cell.borrow();
                let bytes = self.encode_single(arch, pc, stmt, &mut ctx)?;
                *ctx_cell.borrow_mut() = ctx;
                Ok(bytes)
            },
            |sw| {
                if let Some(ref isa) = self.isa
                    && isa.info().context_field("TMode").is_some()
                {
                    let val = match sw {
                        frontend::ModeSwitch::Arm => 0u64,
                        frontend::ModeSwitch::Thumb => 1u64,
                    };
                    isa.info()
                        .set_context_field(&mut ctx_cell.borrow_mut(), "TMode", val)?;
                }
                Ok(())
            },
        )
    }

    fn encode_single(
        &self,
        arch: ArchId,
        pc: u64,
        stmt: &str,
        ctx: &mut ContextState,
    ) -> Result<Vec<u8>, SleighError> {
        let tier1_eligible = self.endian == Endianness::Little
            && matches!(
                arch,
                ArchId::X86
                    | ArchId::X86_64
                    | ArchId::Aarch64
                    | ArchId::Arm
                    | ArchId::Thumb
                    | ArchId::Riscv32
                    | ArchId::Riscv64
            );

        if tier1_eligible {
            match MiniAssembler::assemble_one(arch, pc, stmt) {
                Ok(bytes) => {
                    if let Some(ref isa) = self.isa
                        && let Err(ver_err) =
                            ext::verify_encoded_stmt(isa.as_ref(), arch, pc, ctx, stmt, &bytes)
                    {
                        if isa.sla_tables().is_some()
                            && let Ok(t2) = SleighAssembler::new(Arc::clone(isa))
                            && let Ok(t2_bytes) = t2.assemble_one(pc, *ctx, stmt)
                        {
                            return Ok(t2_bytes);
                        }
                        return Err(ver_err);
                    }
                    return Ok(bytes);
                }
                Err(t1_err) => {
                    if let Some(ref isa) = self.isa
                        && isa.sla_tables().is_some()
                        && let Ok(t2) = SleighAssembler::new(Arc::clone(isa))
                        && let Ok(bytes) = t2.assemble_one(pc, *ctx, stmt)
                    {
                        return Ok(bytes);
                    }
                    return Err(t1_err);
                }
            }
        }

        let Some(ref isa) = self.isa else {
            return Err(asm_err(format!(
                "arch `{arch}` (endian={}) requires Assembler::with_isa for SLEIGH-backed assembly",
                self.endian
            )));
        };
        let t2 = SleighAssembler::new(Arc::clone(isa))?;
        t2.assemble_one(pc, *ctx, stmt)
    }
}

/// Emit a deterministic control-flow detour trampoline jumping from `from_va` to `to_va`.
///
/// Uses the shortest direct PC-relative branch when in range, and falls back to a
/// position-independent indirect branch + inline literal target when out of range.
pub fn emit_detour(arch: ArchId, from_va: u64, to_va: u64) -> Result<Vec<u8>, SleighError> {
    match arch {
        ArchId::X86 => {
            let from32 = require_u32_addr(from_va, "x86 from_va")?;
            let to32 = require_u32_addr(to_va, "x86 to_va")?;
            let rel = to32.wrapping_sub(from32.wrapping_add(5)) as i32;
            let mut out = Vec::with_capacity(5);
            out.push(0xe9);
            out.extend_from_slice(&rel.to_le_bytes());
            Ok(out)
        }
        ArchId::X86_64 => {
            if let Some(rel) = x86_rel32(from_va, 5, to_va) {
                let mut out = Vec::with_capacity(5);
                out.push(0xe9);
                out.extend_from_slice(&rel.to_le_bytes());
                Ok(out)
            } else {
                let mut out = Vec::with_capacity(14);
                out.extend_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
                out.extend_from_slice(&to_va.to_le_bytes());
                Ok(out)
            }
        }
        ArchId::Aarch64 => {
            require_align(from_va, 4, "aarch64 from_va")?;
            require_align(to_va, 4, "aarch64 to_va")?;
            let diff = signed_diff(to_va, from_va);
            if (-(1i128 << 27)..(1i128 << 27)).contains(&diff) {
                let imm26 = ((diff >> 2) as u32) & 0x03ff_ffff;
                Ok((0x1400_0000u32 | imm26).to_le_bytes().to_vec())
            } else {
                let mut out = Vec::with_capacity(16);
                out.extend_from_slice(&0x5800_0050u32.to_le_bytes());
                out.extend_from_slice(&0xd61f_0200u32.to_le_bytes());
                out.extend_from_slice(&to_va.to_le_bytes());
                Ok(out)
            }
        }
        ArchId::Arm => {
            let _from = require_u32_addr(from_va, "arm from_va")?;
            let to_u32 = require_u32_addr(to_va, "arm detour target")?;
            require_align(from_va, 4, "arm from_va")?;
            require_align(to_va, 4, "arm to_va")?;
            let diff = signed_diff(to_va, from_va.wrapping_add(8));
            if (-(1i128 << 25)..(1i128 << 25)).contains(&diff) {
                let imm24 = ((diff >> 2) as u32) & 0x00ff_ffff;
                Ok((0xea00_0000u32 | imm24).to_le_bytes().to_vec())
            } else {
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&0xe51f_f004u32.to_le_bytes());
                out.extend_from_slice(&to_u32.to_le_bytes());
                Ok(out)
            }
        }
        ArchId::Thumb => {
            let _from = require_u32_addr(from_va, "thumb from_va")?;
            let to_u32 = require_u32_addr(to_va, "thumb detour target")?;
            require_align(from_va, 2, "thumb from_va")?;
            require_align(to_va & !1, 2, "thumb to_va")?;
            if (to_va & 1) == 0 {
                let diff = signed_diff(to_va, from_va.wrapping_add(4));
                if let Some(bytes) = arm::encode_thumb_branch(diff, false) {
                    return Ok(bytes);
                }
            }
            let mut out = Vec::with_capacity(10);
            if (from_va & 2) != 0 {
                out.extend_from_slice(&0xbf00u16.to_le_bytes());
            }
            out.extend_from_slice(&0xf8dfu16.to_le_bytes());
            out.extend_from_slice(&0xf000u16.to_le_bytes());
            out.extend_from_slice(&(to_u32 | 1).to_le_bytes());
            Ok(out)
        }
        ArchId::Riscv32 => {
            let _from = require_u32_addr(from_va, "riscv32 from_va")?;
            let _to = require_u32_addr(to_va, "riscv32 to_va")?;
            require_align(from_va, 2, "riscv32 from_va")?;
            require_align(to_va, 2, "riscv32 to_va")?;
            let diff = signed_diff(to_va, from_va);
            if (-(1i128 << 20)..(1i128 << 20)).contains(&diff) {
                Ok(riscv::encode_rv_j(diff as i32, 0).to_le_bytes().to_vec())
            } else {
                let d = (to_va as u32).wrapping_sub(from_va as u32) as i32;
                let lo = (d << 20) >> 20;
                let hi = d.wrapping_sub(lo) as u32;
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&riscv::encode_rv_u(hi, 6, 0x17).to_le_bytes());
                out.extend_from_slice(&riscv::encode_rv_i(lo, 6, 0, 0, 0x67).to_le_bytes());
                Ok(out)
            }
        }
        ArchId::Riscv64 => {
            require_align(from_va, 2, "riscv64 from_va")?;
            require_align(to_va, 2, "riscv64 to_va")?;
            let diff = signed_diff(to_va, from_va);
            if (-(1i128 << 20)..(1i128 << 20)).contains(&diff) {
                Ok(riscv::encode_rv_j(diff as i32, 0).to_le_bytes().to_vec())
            } else if (-0x8000_0800i128..=0x7fff_f7ffi128).contains(&diff) {
                let d = diff as i64;
                let lo = (d << 52) >> 52;
                let hi = (d - lo) as i32;
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&riscv::encode_rv_u(hi as u32, 6, 0x17).to_le_bytes());
                out.extend_from_slice(&riscv::encode_rv_i(lo as i32, 6, 0, 0, 0x67).to_le_bytes());
                Ok(out)
            } else {
                let mut out = Vec::with_capacity(20);
                out.extend_from_slice(&riscv::encode_rv_u(0, 6, 0x17).to_le_bytes());
                out.extend_from_slice(&riscv::encode_rv_i(12, 6, 3, 6, 0x03).to_le_bytes());
                out.extend_from_slice(&riscv::encode_rv_i(0, 6, 0, 0, 0x67).to_le_bytes());
                out.extend_from_slice(&to_va.to_le_bytes());
                Ok(out)
            }
        }
        other => Err(asm_err(format!("unsupported detour arch `{other}`"))),
    }
}

/// Emit an architectural NOP sled of exact byte length `len`.
///
/// Returns an error if `len` exceeds [`MAX_NOP_SLED_BYTES`] or is not a multiple of
/// the architecture's NOP encoding size.
pub fn emit_nop_sled(arch: ArchId, len: usize) -> Result<Vec<u8>, SleighError> {
    if len > MAX_NOP_SLED_BYTES {
        return Err(asm_err(format!(
            "nop sled length {len} exceeds maximum {MAX_NOP_SLED_BYTES}"
        )));
    }
    let unit: &[u8] = match arch {
        ArchId::X86 | ArchId::X86_64 => &[0x90],
        ArchId::Aarch64 => &[0x1f, 0x20, 0x03, 0xd5],
        ArchId::Arm => &[0x00, 0xf0, 0x20, 0xe3],
        ArchId::Thumb => &[0x00, 0xbf],
        ArchId::Riscv32 | ArchId::Riscv64 => &[0x13, 0x00, 0x00, 0x00],
        other => return Err(asm_err(format!("unsupported nop sled arch `{other}`"))),
    };
    if !len.is_multiple_of(unit.len()) {
        return Err(asm_err(format!(
            "nop sled length {len} is not a multiple of {} byte(s) for `{arch}`",
            unit.len()
        )));
    }
    let mut out = Vec::with_capacity(len);
    for _ in 0..(len / unit.len()) {
        out.extend_from_slice(unit);
    }
    Ok(out)
}

pub(super) fn asm_err(msg: impl Into<String>) -> SleighError {
    SleighError::Compile(format!("assemble error: {}", msg.into()))
}

pub(super) fn split_operands(text: &str) -> Vec<&str> {
    crate::disasm::detail::split_operands(text)
}

pub(super) fn signed_diff(target: u64, base: u64) -> i128 {
    i128::from(target) - i128::from(base)
}

pub(super) fn require_u32_addr(val: u64, label: &str) -> Result<u32, SleighError> {
    u32::try_from(val).map_err(|_err| asm_err(format!("{label} ({val:#x}) exceeds u32")))
}

pub(super) fn require_align(val: u64, align: u64, label: &str) -> Result<(), SleighError> {
    if !val.is_multiple_of(align) {
        return Err(asm_err(format!(
            "{label} ({val:#x}) must be {align}-byte aligned"
        )));
    }
    Ok(())
}

pub(super) fn require_arity(mnem: &str, ops: &[&str], expected: usize) -> Result<(), SleighError> {
    if ops.len() != expected {
        return Err(asm_err(format!(
            "`{mnem}` expects {expected} operand(s), got {}",
            ops.len()
        )));
    }
    Ok(())
}

pub(super) fn parse_imm_i128(raw: &str) -> Result<i128, SleighError> {
    let s = raw.trim().trim_start_matches('#').trim();
    if s.is_empty() {
        return Err(asm_err("empty immediate"));
    }
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest.trim())
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest.trim())
    } else {
        (false, s)
    };
    let mag = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u128::from_str_radix(hex, RADIX_HEX)
    } else if let Some(bin) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        u128::from_str_radix(bin, RADIX_BIN)
    } else {
        u128::from_str_radix(body, RADIX_DEC)
    }
    .map_err(|err| asm_err(format!("invalid immediate `{raw}`: {err}")))?;
    let val = i128::try_from(mag)
        .map_err(|_err| asm_err(format!("immediate `{raw}` exceeds i128 range")))?;
    Ok(if neg { -val } else { val })
}

pub(super) fn parse_target_u64(raw: &str) -> Result<u64, SleighError> {
    let v = parse_imm_i128(raw)?;
    u64::try_from(v).map_err(|_err| asm_err(format!("target address `{raw}` out of u64 range")))
}

pub(super) fn parse_imm_u64_bits(raw: &str) -> Result<u64, SleighError> {
    let v = parse_imm_i128(raw)?;
    if (0..=i128::from(u64::MAX)).contains(&v) {
        Ok(v as u64)
    } else if (i128::from(i64::MIN)..0).contains(&v) {
        Ok((v as i64) as u64)
    } else {
        Err(asm_err(format!("immediate `{raw}` exceeds 64-bit range")))
    }
}

pub(super) fn parse_u32_imm(raw: &str, label: &str) -> Result<u32, SleighError> {
    let v = parse_imm_i128(raw)?;
    if (0..=i128::from(u32::MAX)).contains(&v) {
        Ok(v as u32)
    } else if (i128::from(i32::MIN)..0).contains(&v) {
        Ok((v as i32) as u32)
    } else {
        Err(asm_err(format!(
            "{label} immediate `{raw}` exceeds 32 bits"
        )))
    }
}

pub(super) fn x86_rel8(from_va: u64, insn_len: u64, to_va: u64) -> Option<i8> {
    let diff = signed_diff(to_va, from_va.wrapping_add(insn_len));
    if (i128::from(i8::MIN)..=i128::from(i8::MAX)).contains(&diff) {
        Some(diff as i8)
    } else {
        None
    }
}

pub(super) fn x86_rel32(from_va: u64, insn_len: u64, to_va: u64) -> Option<i32> {
    let diff = signed_diff(to_va, from_va.wrapping_add(insn_len));
    if (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&diff) {
        Some(diff as i32)
    } else {
        None
    }
}
