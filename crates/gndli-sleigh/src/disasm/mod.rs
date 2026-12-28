//! Lightweight, standalone Capstone-style disassembler backed by [`CompiledIsa`].
//!
//! Provides one-shot and streaming disassembly (`disasm_one`, `disasm_bytes`,
//! `disasm_iter`), mode switching (`DisasmMode`), optional structured detail
//! derived directly from P-Code and [`crate::RegisterMap`], `skip_data` recovery
//! over undecodable byte spans, and `Sleigh`/`Intel`/`Att` display formatting.

pub mod detail;
mod syntax;

use core::fmt::Write as _;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, Not};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;

use gndli_core::{Address, ArchId, Endianness};
use serde::{Deserialize, Serialize};

use crate::context::ContextState;
use crate::error::SleighError;
use crate::isa::CompiledIsa;
use crate::model::{DecodedInst, PcodeInst};
#[cfg(not(target_arch = "wasm32"))]
use crate::registry::LanguageRegistry;

pub use detail::{DisasmDetail, DisasmOperand, InsnGroup, OperandAccess};

const ALIGN_ONE: usize = 1;
const ALIGN_TWO: usize = 2;
const ALIGN_FOUR: usize = 4;

const X86_ADDRSIZE_16: u64 = 0;
const X86_ADDRSIZE_32: u64 = 1;
const X86_ADDRSIZE_64: u64 = 2;
const X86_OPSIZE_16: u64 = 0;
const X86_OPSIZE_32: u64 = 1;

/// Display syntax flavor for disassembled instructions.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum DisasmSyntax {
    /// Native Ghidra SLEIGH display text without rewriting.
    #[default]
    Sleigh,
    /// Normalized Intel-order operand spacing (with optional lowercasing).
    Intel,
    /// AT&T syntax for `x86` and `x86_64` (falls back to `Intel` on other ISAs).
    Att,
}

/// Decoder mode bitflags controlling ISA execution mode and endianness checks.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct DisasmMode(u32);

impl DisasmMode {
    /// Default mode declared by the compiled ISA specification.
    pub const DEFAULT: Self = Self(0);
    /// ARM (A32) execution mode (`TMode = 0`).
    pub const ARM: Self = Self(1 << 0);
    /// ARM Thumb / Thumb-2 (T32) execution mode (`TMode = 1`).
    pub const THUMB: Self = Self(1 << 1);
    /// 16-bit execution mode (e.g. x86 real/16-bit mode).
    pub const MODE16: Self = Self(1 << 2);
    /// 32-bit execution mode (e.g. IA-32 / x86-64 compatibility mode).
    pub const MODE32: Self = Self(1 << 3);
    /// 64-bit execution mode (e.g. x86-64 long mode).
    pub const MODE64: Self = Self(1 << 4);
    /// Assert little-endian byte order.
    pub const LITTLE_ENDIAN: Self = Self(1 << 5);
    /// Assert big-endian byte order.
    pub const BIG_ENDIAN: Self = Self(1 << 6);

    const ALL_BITS: u32 = Self::ARM.0
        | Self::THUMB.0
        | Self::MODE16.0
        | Self::MODE32.0
        | Self::MODE64.0
        | Self::LITTLE_ENDIAN.0
        | Self::BIG_ENDIAN.0;

    /// Returns an empty mode equal to [`Self::DEFAULT`].
    #[must_use]
    pub const fn empty() -> Self {
        Self::DEFAULT
    }

    /// Returns the raw `u32` bitmask.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Constructs a [`DisasmMode`] dropping unknown flag bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL_BITS)
    }

    /// Returns `true` if no mode flags are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if every flag bit in `other` is set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if any flag bit in `other` is set in `self`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Sets all flag bits in `other`.
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0 & Self::ALL_BITS;
    }

    /// Clears all flag bits in `other`.
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

impl BitOr for DisasmMode {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self((self.0 | rhs.0) & Self::ALL_BITS)
    }
}

impl BitOrAssign for DisasmMode {
    fn bitor_assign(&mut self, rhs: Self) {
        self.insert(rhs);
    }
}

impl BitAnd for DisasmMode {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for DisasmMode {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for DisasmMode {
    type Output = Self;

    fn bitxor(self, rhs: Self) -> Self::Output {
        Self((self.0 ^ rhs.0) & Self::ALL_BITS)
    }
}

impl Not for DisasmMode {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self(!self.0 & Self::ALL_BITS)
    }
}

/// Per-call configuration options for [`Disassembler`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisasmOptions {
    /// Maximum number of instructions to decode (`None` decodes until buffer end).
    pub count: Option<usize>,
    /// Populate [`DisasmInsn::detail`] from P-Code and [`crate::RegisterMap`].
    pub detail: bool,
    /// Populate [`DisasmInsn::pcode`] with canonical flat P-Code operations.
    pub include_pcode: bool,
    /// Display syntax flavor (`Sleigh`, `Intel`, or `Att`).
    pub syntax: DisasmSyntax,
    /// Emit raw data pseudo-instructions (advancing by ISA alignment) on decode failure.
    pub skip_data: bool,
    /// Optional per-call mode override (ignored when [`DisasmMode::DEFAULT`]).
    pub mode: DisasmMode,
    /// Lowercase `mnemonic` and `op_str` for `Sleigh` and `Intel` syntax.
    pub lowercase: bool,
}

/// Single disassembled instruction returned by [`Disassembler`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisasmInsn {
    /// Virtual address of the instruction in the default space.
    pub address: u64,
    /// Encoded instruction length in bytes (excluding any delay slot).
    pub size: u8,
    /// Raw encoded instruction bytes (`bytes.len() == usize::from(size)`).
    pub bytes: Vec<u8>,
    /// Formatted primary mnemonic.
    pub mnemonic: String,
    /// Formatted operand string (empty when the instruction takes no operands).
    pub op_str: String,
    /// Byte length of any spliced delay-slot instruction(s).
    pub delay_slot_bytes: u8,
    /// Structured semantic detail when [`DisasmOptions::detail`] is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<DisasmDetail>,
    /// Canonical flat P-Code when [`DisasmOptions::include_pcode`] is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pcode: Option<Vec<PcodeInst>>,
}

/// Standalone, reusable disassembler wrapping an `Arc<CompiledIsa>` and [`ContextState`].
#[derive(Clone, Debug)]
pub struct Disassembler {
    isa: Arc<CompiledIsa>,
    context: ContextState,
    mode: DisasmMode,
}

impl Disassembler {
    /// Creates a new [`Disassembler`] from a compiled ISA using its default context.
    #[must_use]
    pub fn new(isa: Arc<CompiledIsa>) -> Self {
        let context = isa.default_context();
        Self {
            isa,
            context,
            mode: DisasmMode::DEFAULT,
        }
    }

    /// Loads a [`Disassembler`] directly from a serialized `.gisa` cache blob.
    pub fn from_gisa(bytes: &[u8]) -> Result<Self, SleighError> {
        let isa = CompiledIsa::from_bytes(bytes)?;
        Ok(Self::new(Arc::new(isa)))
    }

    /// Loads a [`Disassembler`] from a Ghidra `Processors/` directory using either a full
    /// SLEIGH language ID (e.g. `x86:LE:64:default`) or a short alias (e.g. `x86_64`, `thumb`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_sleigh_dir(
        arch_or_lang: &str,
        sleigh_dir: &Path,
        cache_dir: Option<&Path>,
    ) -> Result<Self, SleighError> {
        let resolved = resolve_language_alias(arch_or_lang);
        let isa = if let Some(cache) = cache_dir {
            match LanguageRegistry::load_or_refresh_cached(
                sleigh_dir,
                cache,
                resolved.lang_id,
                None,
            ) {
                Ok(isa) => isa,
                Err(SleighError::UnknownLanguage(_lang)) => {
                    load_from_registry_fallback(sleigh_dir, resolved.lang_id)?
                }
                Err(err) => return Err(err),
            }
        } else {
            load_from_registry_fallback(sleigh_dir, resolved.lang_id)?
        };
        let mut dis = Self::new(Arc::new(isa));
        if !resolved.initial_mode.is_empty() {
            dis.set_mode(resolved.initial_mode)?;
        }
        Ok(dis)
    }

    /// Returns a reference to the underlying [`CompiledIsa`].
    #[must_use]
    pub fn isa(&self) -> &Arc<CompiledIsa> {
        &self.isa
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
    pub fn set_context(&mut self, context: ContextState) {
        self.context = context;
    }

    /// Applies `mode` to the active [`ContextState`], validating endianness and mode flags.
    pub fn set_mode(&mut self, mode: DisasmMode) -> Result<(), SleighError> {
        let mut next = self.isa.default_context();
        apply_mode_to_context(&self.isa, mode, &mut next)?;
        self.context = next;
        self.mode = mode;
        Ok(())
    }

    /// Disassembles a single instruction at `addr` from the front of `bytes`.
    pub fn disasm_one(
        &self,
        addr: u64,
        bytes: &[u8],
        opts: &DisasmOptions,
    ) -> Result<DisasmInsn, SleighError> {
        let mut ctx = self.effective_context(opts.mode)?;
        self.decode_step(addr, bytes, &mut ctx, opts)
    }

    /// Disassembles a byte slice starting at `addr` according to `opts`.
    pub fn disasm_bytes(
        &self,
        addr: u64,
        bytes: &[u8],
        opts: &DisasmOptions,
    ) -> Result<Vec<DisasmInsn>, SleighError> {
        let limit = opts.count.unwrap_or(usize::MAX);
        if limit == 0 || bytes.is_empty() {
            return Ok(Vec::new());
        }
        let mut ctx = self.effective_context(opts.mode)?;
        let mut out = Vec::new();
        let mut offset = 0usize;
        while offset < bytes.len() && out.len() < limit {
            let cur_addr = addr.wrapping_add(offset as u64);
            let insn = self.decode_step(cur_addr, &bytes[offset..], &mut ctx, opts)?;
            let step = usize::from(insn.size);
            out.push(insn);
            if step == 0 {
                break;
            }
            offset = offset.saturating_add(step);
        }
        Ok(out)
    }

    /// Returns a lazy iterator yielding disassembled instructions over `bytes`.
    #[must_use]
    pub fn disasm_iter<'a>(
        &'a self,
        addr: u64,
        bytes: &'a [u8],
        opts: DisasmOptions,
    ) -> DisasmIter<'a> {
        let init_ctx = self.effective_context(opts.mode);
        let remaining_count = opts.count.unwrap_or(usize::MAX);
        DisasmIter {
            dis: self,
            base_addr: addr,
            bytes,
            offset: 0,
            remaining_count,
            ctx: init_ctx,
            opts,
            done: false,
        }
    }

    fn effective_context(&self, override_mode: DisasmMode) -> Result<ContextState, SleighError> {
        if override_mode.is_empty() {
            Ok(self.context)
        } else {
            let mut ctx = self.context;
            apply_mode_to_context(&self.isa, override_mode, &mut ctx)?;
            Ok(ctx)
        }
    }

    fn decode_step(
        &self,
        addr: u64,
        slice: &[u8],
        ctx: &mut ContextState,
        opts: &DisasmOptions,
    ) -> Result<DisasmInsn, SleighError> {
        let info = self.isa.info();
        let full_addr = Address::new(info.default_space, addr);
        if slice.is_empty() {
            return Err(SleighError::NoMatch {
                addr: full_addr,
                available: 0,
            });
        }
        match self.isa.decode(full_addr, slice, *ctx) {
            Ok(dec) => {
                *ctx = dec.next_context;
                Ok(build_disasm_insn(&self.isa, addr, slice, dec, opts))
            }
            Err(err) if opts.skip_data => {
                let _ignored = err;
                let align = isa_alignment(&self.isa, *ctx)
                    .min(slice.len())
                    .max(ALIGN_ONE);
                Ok(build_skip_data_insn(
                    addr,
                    &slice[..align],
                    self.isa.info().endian,
                    opts,
                ))
            }
            Err(err) => Err(err),
        }
    }
}

/// Lazy iterator produced by [`Disassembler::disasm_iter`].
pub struct DisasmIter<'a> {
    dis: &'a Disassembler,
    base_addr: u64,
    bytes: &'a [u8],
    offset: usize,
    remaining_count: usize,
    ctx: Result<ContextState, SleighError>,
    opts: DisasmOptions,
    done: bool,
}

impl Iterator for DisasmIter<'_> {
    type Item = Result<DisasmInsn, SleighError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.remaining_count == 0 || self.offset >= self.bytes.len() {
            self.done = true;
            return None;
        }
        let mut ctx = match &self.ctx {
            Ok(c) => *c,
            Err(_err) => {
                self.done = true;
                let err = match core::mem::replace(&mut self.ctx, Ok(ContextState::ZERO)) {
                    Err(e) => e,
                    Ok(_ok) => return None,
                };
                return Some(Err(err));
            }
        };
        let cur_addr = self.base_addr.wrapping_add(self.offset as u64);
        match self
            .dis
            .decode_step(cur_addr, &self.bytes[self.offset..], &mut ctx, &self.opts)
        {
            Ok(insn) => {
                let step = usize::from(insn.size);
                self.ctx = Ok(ctx);
                self.offset = self.offset.saturating_add(step);
                self.remaining_count -= 1;
                if step == 0 {
                    self.done = true;
                }
                Some(Ok(insn))
            }
            Err(err) => {
                self.done = true;
                Some(Err(err))
            }
        }
    }
}

/// Apply [`DisasmMode`] flags onto `ctx` for `isa`, validating flag conflicts and endianness.
pub(crate) fn apply_mode_to_context(
    isa: &CompiledIsa,
    mode: DisasmMode,
    ctx: &mut ContextState,
) -> Result<(), SleighError> {
    let info = isa.info();
    if mode.contains(DisasmMode::LITTLE_ENDIAN | DisasmMode::BIG_ENDIAN) {
        return Err(SleighError::InvalidContextField {
            name: "mode".to_string(),
            reason: "cannot combine LITTLE_ENDIAN and BIG_ENDIAN".to_string(),
        });
    }
    if mode.contains(DisasmMode::LITTLE_ENDIAN) && info.endian != Endianness::Little {
        return Err(SleighError::InvalidContextField {
            name: "endian".to_string(),
            reason: format!(
                "ISA `{}` is big-endian, not little-endian",
                info.language_id
            ),
        });
    }
    if mode.contains(DisasmMode::BIG_ENDIAN) && info.endian != Endianness::Big {
        return Err(SleighError::InvalidContextField {
            name: "endian".to_string(),
            reason: format!(
                "ISA `{}` is little-endian, not big-endian",
                info.language_id
            ),
        });
    }
    if mode.contains(DisasmMode::ARM | DisasmMode::THUMB) {
        return Err(SleighError::InvalidContextField {
            name: "mode".to_string(),
            reason: "cannot combine ARM and THUMB".to_string(),
        });
    }
    let width_bits = mode & (DisasmMode::MODE16 | DisasmMode::MODE32 | DisasmMode::MODE64);
    if width_bits.bits().count_ones() > 1 {
        return Err(SleighError::InvalidContextField {
            name: "mode".to_string(),
            reason: "cannot combine multiple of MODE16, MODE32, and MODE64".to_string(),
        });
    }
    if mode.contains(DisasmMode::ARM) {
        require_set_field(isa, ctx, "TMode", 0, "ARM")?;
    } else if mode.contains(DisasmMode::THUMB) {
        require_set_field(isa, ctx, "TMode", 1, "THUMB")?;
    }
    if mode.contains(DisasmMode::MODE16) {
        require_set_x86_width(isa, ctx, 0, X86_ADDRSIZE_16, X86_OPSIZE_16, "MODE16")?;
    } else if mode.contains(DisasmMode::MODE32) {
        require_set_x86_width(isa, ctx, 0, X86_ADDRSIZE_32, X86_OPSIZE_32, "MODE32")?;
    } else if mode.contains(DisasmMode::MODE64) {
        require_set_x86_width(isa, ctx, 1, X86_ADDRSIZE_64, X86_OPSIZE_32, "MODE64")?;
    }
    Ok(())
}

fn require_set_field(
    isa: &CompiledIsa,
    ctx: &mut ContextState,
    field: &str,
    value: u64,
    mode_name: &str,
) -> Result<(), SleighError> {
    if isa.info().context_field(field).is_none() {
        return Err(SleighError::InvalidContextField {
            name: field.to_string(),
            reason: format!(
                "mode `{mode_name}` is not supported by ISA `{}`",
                isa.info().language_id
            ),
        });
    }
    isa.info().set_context_field(ctx, field, value)
}

fn require_set_x86_width(
    isa: &CompiledIsa,
    ctx: &mut ContextState,
    long_mode: u64,
    addrsize: u64,
    opsize: u64,
    mode_name: &str,
) -> Result<(), SleighError> {
    let info = isa.info();
    let has_any = info.context_field("longMode").is_some()
        || info.context_field("addrsize").is_some()
        || info.context_field("opsize").is_some();
    if !has_any {
        return Err(SleighError::InvalidContextField {
            name: "mode".to_string(),
            reason: format!(
                "mode `{mode_name}` is not supported by ISA `{}`",
                info.language_id
            ),
        });
    }
    if long_mode == 1 && info.context_field("longMode").is_none() {
        return Err(SleighError::InvalidContextField {
            name: "longMode".to_string(),
            reason: format!(
                "mode `MODE64` is not supported by 32-bit ISA `{}`",
                info.language_id
            ),
        });
    }
    if info.context_field("longMode").is_some() {
        info.set_context_field(ctx, "longMode", long_mode)?;
    }
    if info.context_field("addrsize").is_some() {
        info.set_context_field(ctx, "addrsize", addrsize)?;
    }
    if info.context_field("opsize").is_some() {
        info.set_context_field(ctx, "opsize", opsize)?;
    }
    Ok(())
}

fn isa_alignment(isa: &CompiledIsa, ctx: ContextState) -> usize {
    let info = isa.info();
    match info.arch {
        ArchId::X86 | ArchId::X86_64 => ALIGN_ONE,
        ArchId::Thumb | ArchId::Riscv32 | ArchId::Riscv64 => ALIGN_TWO,
        ArchId::Arm => {
            let is_thumb = info
                .context_field("TMode")
                .is_some_and(|field| match ctx.get(field) {
                    Ok(v) => v == 1,
                    Err(_err) => false,
                });
            if is_thumb { ALIGN_TWO } else { ALIGN_FOUR }
        }
        ArchId::Aarch64 | ArchId::Mips32 | ArchId::Mips64 => ALIGN_FOUR,
        ArchId::Custom(_) => ALIGN_ONE,
    }
}

fn build_disasm_insn(
    isa: &CompiledIsa,
    addr: u64,
    slice: &[u8],
    dec: DecodedInst,
    opts: &DisasmOptions,
) -> DisasmInsn {
    let size = dec.len;
    let take = usize::from(size).min(slice.len());
    let raw_bytes = slice[..take].to_vec();
    let computed_detail = if opts.detail
        || (opts.syntax == DisasmSyntax::Att
            && matches!(isa.info().arch, ArchId::X86 | ArchId::X86_64))
    {
        Some(detail::extract_detail(isa, &dec))
    } else {
        None
    };

    let is_x86 = matches!(isa.info().arch, ArchId::X86 | ArchId::X86_64);
    let formatted = match opts.syntax {
        DisasmSyntax::Sleigh => {
            if opts.lowercase {
                syntax::FormattedInsn {
                    mnemonic: dec.mnemonic.to_ascii_lowercase(),
                    op_str: dec.operands_text.to_ascii_lowercase(),
                }
            } else {
                syntax::FormattedInsn {
                    mnemonic: dec.mnemonic,
                    op_str: dec.operands_text,
                }
            }
        }
        DisasmSyntax::Intel => {
            syntax::format_intel_clean(&dec.mnemonic, &dec.operands_text, opts.lowercase)
        }
        DisasmSyntax::Att if is_x86 => {
            syntax::format_x86_att(&dec.mnemonic, &dec.operands_text, computed_detail.as_ref())
        }
        DisasmSyntax::Att => syntax::format_intel_clean(&dec.mnemonic, &dec.operands_text, true),
    };

    DisasmInsn {
        address: addr,
        size,
        bytes: raw_bytes,
        mnemonic: formatted.mnemonic,
        op_str: formatted.op_str,
        delay_slot_bytes: dec.delay_slot_bytes,
        detail: if opts.detail { computed_detail } else { None },
        pcode: if opts.include_pcode {
            Some(dec.ops)
        } else {
            None
        },
    }
}

fn build_skip_data_insn(
    addr: u64,
    chunk: &[u8],
    endian: Endianness,
    opts: &DisasmOptions,
) -> DisasmInsn {
    let (mnemonic, op_str) = match chunk {
        [b] => (".byte".to_string(), format!("0x{b:02x}")),
        [b0, b1] => (
            ".hword".to_string(),
            format!("0x{:04x}", endian.read_u16([*b0, *b1])),
        ),
        [b0, b1, b2, b3] => (
            ".word".to_string(),
            format!("0x{:08x}", endian.read_u32([*b0, *b1, *b2, *b3])),
        ),
        other => {
            let mut s = String::new();
            for (idx, &byte) in other.iter().enumerate() {
                if idx > 0 {
                    s.push_str(", ");
                }
                let _written = write!(s, "0x{byte:02x}");
            }
            (".byte".to_string(), s)
        }
    };
    DisasmInsn {
        address: addr,
        size: chunk.len() as u8,
        bytes: chunk.to_vec(),
        mnemonic,
        op_str,
        delay_slot_bytes: 0,
        detail: if opts.detail {
            Some(detail::data_detail())
        } else {
            None
        },
        pcode: if opts.include_pcode {
            Some(Vec::new())
        } else {
            None
        },
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct ResolvedAlias<'a> {
    lang_id: &'a str,
    initial_mode: DisasmMode,
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_language_alias(arch_or_lang: &str) -> ResolvedAlias<'_> {
    let trimmed = arch_or_lang.trim();
    if trimmed.contains(':') {
        return ResolvedAlias {
            lang_id: trimmed,
            initial_mode: DisasmMode::DEFAULT,
        };
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "x86_64" | "x64" | "amd64" | "x86-64" => ResolvedAlias {
            lang_id: "x86:LE:64:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "x86" | "i386" | "i686" | "ia32" => ResolvedAlias {
            lang_id: "x86:LE:32:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "aarch64" | "arm64" => ResolvedAlias {
            lang_id: "AARCH64:LE:64:v8A",
            initial_mode: DisasmMode::DEFAULT,
        },
        "arm" | "arm32" | "armv7" | "armv8" => ResolvedAlias {
            lang_id: "ARM:LE:32:v8",
            initial_mode: DisasmMode::ARM,
        },
        "thumb" | "thumb2" => ResolvedAlias {
            lang_id: "ARM:LE:32:v8",
            initial_mode: DisasmMode::THUMB,
        },
        "riscv64" | "rv64" | "rv64gc" => ResolvedAlias {
            lang_id: "RISCV:LE:64:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "riscv32" | "rv32" | "rv32gc" => ResolvedAlias {
            lang_id: "RISCV:LE:32:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "mips" | "mips32" | "mipsbe" => ResolvedAlias {
            lang_id: "MIPS:BE:32:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "mipsel" | "mips32le" => ResolvedAlias {
            lang_id: "MIPS:LE:32:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "mips64" | "mips64be" => ResolvedAlias {
            lang_id: "MIPS:BE:64:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "mips64el" | "mips64le" => ResolvedAlias {
            lang_id: "MIPS:LE:64:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "ppc" | "ppc32" | "powerpc" => ResolvedAlias {
            lang_id: "PowerPC:BE:32:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "ppc64" | "powerpc64" => ResolvedAlias {
            lang_id: "PowerPC:BE:64:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "ppc64le" | "powerpc64le" => ResolvedAlias {
            lang_id: "PowerPC:LE:64:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "sparc" | "sparc32" => ResolvedAlias {
            lang_id: "sparc:BE:32:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "sparc64" => ResolvedAlias {
            lang_id: "sparc:BE:64:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "avr" | "avr8" => ResolvedAlias {
            lang_id: "avr8:LE:16:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "msp430" => ResolvedAlias {
            lang_id: "TI_MSP430:LE:16:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "z80" => ResolvedAlias {
            lang_id: "z80:LE:16:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        "6502" => ResolvedAlias {
            lang_id: "6502:LE:16:default",
            initial_mode: DisasmMode::DEFAULT,
        },
        _ => ResolvedAlias {
            lang_id: trimmed,
            initial_mode: DisasmMode::DEFAULT,
        },
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_from_registry_fallback(
    sleigh_dir: &Path,
    lang_id: &str,
) -> Result<CompiledIsa, SleighError> {
    let mut reg = LanguageRegistry::new();
    let _count = reg.scan_processors_dir(sleigh_dir)?;
    if reg.get(lang_id).is_some() {
        return reg.load_language(lang_id, None);
    }
    let matched_id = reg
        .list()
        .find(|def| !def.deprecated && def.id.eq_ignore_ascii_case(lang_id))
        .or_else(|| {
            reg.list()
                .find(|def| !def.deprecated && def.processor.eq_ignore_ascii_case(lang_id))
        })
        .map(|def| def.id.clone())
        .ok_or_else(|| SleighError::UnknownLanguage(lang_id.to_string()))?;
    reg.load_language(&matched_id, None)
}
