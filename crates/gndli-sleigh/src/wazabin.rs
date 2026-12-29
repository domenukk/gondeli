//! `wazabin-sleigh` 0.1.15 adapter implementing the private [`SleighBackend`] trait.

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, DEFAULT_RAM_SPACE, FastMap, Varnode, new_fast_map,
};
use sleigh::introspect::{Endian as WazEndian, FieldParent};
use sleigh::{
    BitRangeFieldId, BitRangeInfo, Builtin, CompileOptions, CompiledSpec, Compiler, ContextBytes,
    ContextScope, DecodeError, Decoder, FieldId, Instruction, InstructionPcode, Opcode, PcodeAst,
    PcodeExpr, PcodeExprKind, PcodeIdent, PcodeLoad, PcodeLoweringContext, PcodeSpaceRef,
    PcodeStatementKind, PcodeTarget, RangeParam, RegisterId, SPACE_CONST, SourceDb, SpaceId,
    SpaceType, lower_instruction,
};

use crate::backend::{RawContextEffect, RawDecoded, SleighBackend};
use crate::context::{ContextFieldDef, ContextState, MAX_CONTEXT_BYTES};
use crate::error::SleighError;
use crate::hash::{CtorKey, CtorSemanticHash, hash_len_str};
use crate::model::{PcodeInst, PcodeOp, RegisterDef, SpaceDef, UserOpId};

/// Wire-format tag for serialized `WazabinBackend` blobs (bumped when patched).
pub(crate) const WAZABIN_BACKEND_TAG: &str = "wazabin-sleigh-0.1.15-gndli1";

/// Primary Wave 1 SLEIGH backend wrapping `wazabin-sleigh::CompiledSpec`.
pub(crate) struct WazabinBackend {
    spec: CompiledSpec,
    context_len: usize,
    big_endian: bool,
    spaces: Vec<SpaceDef>,
    raw_space_addr_sizes: Vec<usize>,
    default_space_raw: SpaceId,
    default_space: AddressSpaceId,
    registers: Vec<RegisterDef>,
    context_fields: Vec<ContextFieldDef>,
    field_lookup: FastMap<usize, usize>,
    user_ops: Vec<String>,
    max_inst_len: u8,
}

impl WazabinBackend {
    /// Compiles a `.slaspec` file from disk (resolving `@include` directives relative to it).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn compile_from_path(
        path: &Path,
        defines: &BTreeMap<String, String>,
    ) -> Result<Self, SleighError> {
        let mut sources = SourceDb::new();
        let root = sources.add_file_from_path(path).map_err(|err| {
            SleighError::Compile(format!("failed to read `{}`: {err}", path.display()))
        })?;
        compile_from_db(&mut sources, root, defines)
    }

    /// Compiles a `.slaspec` from an in-memory map of virtual path -> source text.
    ///
    /// Works unconditionally on `wasm32-unknown-unknown`.
    pub(crate) fn compile_from_sources(
        root_path: &str,
        files: &BTreeMap<String, String>,
        defines: &BTreeMap<String, String>,
    ) -> Result<Self, SleighError> {
        if !files.contains_key(root_path) {
            return Err(SleighError::MissingSource(root_path.to_string()));
        }
        let mut sources = SourceDb::new();
        let mut root_id = None;
        for (path, text) in files {
            let id = sources.add_file(path.as_str(), text.as_str());
            if path == root_path {
                root_id = Some(id);
            }
        }
        let root = root_id.ok_or_else(|| SleighError::MissingSource(root_path.to_string()))?;
        compile_from_db(&mut sources, root, defines)
    }

    /// Restores a `WazabinBackend` from serialized `postcard` bytes.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, SleighError> {
        let (spec, trailing): (CompiledSpec, &[u8]) = postcard::take_from_bytes(bytes)
            .map_err(|err| SleighError::Cache(format!("failed to decode CompiledSpec: {err}")))?;
        if !trailing.is_empty() {
            return Err(SleighError::Cache(format!(
                "unexpected {} trailing byte(s) in CompiledSpec payload",
                trailing.len()
            )));
        }
        Self::from_compiled(spec)
    }

    fn from_compiled(spec: CompiledSpec) -> Result<Self, SleighError> {
        let context_len = spec.new_context().len();
        if context_len > MAX_CONTEXT_BYTES {
            return Err(SleighError::ContextTooWide {
                actual: context_len,
                max: MAX_CONTEXT_BYTES,
            });
        }

        let view = spec.introspect();
        let big_endian = detect_big_endian(&spec);
        let default_space_raw = spec.default_space();
        let default_space = DEFAULT_RAM_SPACE;
        let remap = |id: SpaceId| remap_space_id(id, default_space_raw);

        let mut spaces = Vec::new();
        let mut raw_space_addr_sizes = Vec::new();
        for sp in spec.spaces() {
            let raw_idx = usize::from(sp.id);
            if raw_space_addr_sizes.len() <= raw_idx {
                raw_space_addr_sizes.resize(raw_idx + 1, 0);
            }
            raw_space_addr_sizes[raw_idx] = sp.address_size();
            let id = remap(sp.id)?;
            let kind = if sp.id == SPACE_CONST {
                AddressSpaceKind::Constant
            } else {
                match sp.space().ty {
                    SpaceType::Ram => AddressSpaceKind::Ram,
                    SpaceType::Rom => AddressSpaceKind::Other,
                    SpaceType::Register => AddressSpaceKind::Register,
                    SpaceType::Unique => AddressSpaceKind::Unique,
                }
            };
            let name = sp
                .name()
                .map_or_else(|| format!("space_{}", id.0), str::to_string);
            let addr_bytes = u8::try_from(sp.address_size()).map_err(|err| {
                SleighError::UnsupportedSpec(format!(
                    "space `{name}` addr_size {} exceeds u8: {err}",
                    sp.address_size()
                ))
            })?;
            let wordsize = u32::try_from(sp.word_size()).map_err(|err| {
                SleighError::UnsupportedSpec(format!(
                    "space `{name}` wordsize {} exceeds u32: {err}",
                    sp.word_size()
                ))
            })?;
            spaces.push(SpaceDef {
                id,
                name,
                kind,
                addr_bytes,
                wordsize: wordsize.max(1),
                is_default: sp.id == default_space_raw,
                big_endian,
            });
        }
        spaces.sort_by_key(|s| s.id);

        let mut registers = Vec::new();
        for reg in spec.registers() {
            let offset = u64::try_from(reg.offset()).map_err(|err| {
                SleighError::UnsupportedSpec(format!(
                    "register `{}` offset overflow: {err}",
                    reg.name()
                ))
            })?;
            let size = u32::try_from(reg.size()).map_err(|err| {
                SleighError::UnsupportedSpec(format!(
                    "register `{}` size overflow: {err}",
                    reg.name()
                ))
            })?;
            if size == 0 {
                continue;
            }
            registers.push(RegisterDef {
                name: reg.name().to_string(),
                offset,
                size,
            });
        }

        let mut context_fields = Vec::new();
        let mut field_lookup = new_fast_map();
        for field in view.fields() {
            if !matches!(field.parent(), FieldParent::Context) {
                continue;
            }
            let bits = field.bits();
            let low_bit =
                u8::try_from(bits.start).map_err(|err| SleighError::InvalidContextField {
                    name: field.name().to_string(),
                    reason: format!("low_bit {} exceeds u8: {err}", bits.start),
                })?;
            let high_bit =
                u8::try_from(bits.end).map_err(|err| SleighError::InvalidContextField {
                    name: field.name().to_string(),
                    reason: format!("high_bit {} exceeds u8: {err}", bits.end),
                })?;
            let def = ContextFieldDef {
                name: field.name().to_string(),
                low_bit,
                high_bit,
                noflow: field.noflow(),
                default_value: 0,
            };
            def.validate()?;
            let idx = context_fields.len();
            context_fields.push(def);
            field_lookup.insert(usize::from(field.id()), idx);
        }

        let user_ops: Vec<String> = spec.pcode_ops().map(str::to_string).collect();
        if u32::try_from(user_ops.len()).is_err() {
            return Err(SleighError::UnsupportedSpec(
                "userop table exceeds u32::MAX".to_string(),
            ));
        }

        let table_max = spec.table("instruction").map_or(16, |t| t.max_len());
        let max_inst_len = u8::try_from(table_max.max(16)).unwrap_or(u8::MAX);

        Ok(Self {
            spec,
            context_len,
            big_endian,
            spaces,
            raw_space_addr_sizes,
            default_space_raw,
            default_space,
            registers,
            context_fields,
            field_lookup,
            user_ops,
            max_inst_len,
        })
    }

    fn lower_pcode(
        &self,
        addr: Address,
        insn: &Instruction<'_, '_>,
    ) -> Result<InstructionPcode, SleighError> {
        match insn.pcode_ops() {
            Ok(flat) => Ok(flat),
            Err(primary_err) => {
                // Workarounds for `wazabin-pcode 0.1.4` lowering gaps (zero cost on happy path):
                // 1. `lower_load`/`lower_store` lower `load.ptr` with `requested_output = None`,
                //    so disassembly-action constants (e.g. RISC-V `csr_reg` in
                //    `export *[csreg]:8 csr_reg`) retain 8-byte width instead of the target
                //    space's `addr_size` (2 bytes), triggering `AddressSizeMismatch`.
                // 2. `validate_range` rejects bit-range slices `> 64` bits (e.g. AVX2
                //    `vextracti128` `YmmReg1[0,128]` / `YmmReg1[128,128]`), even when
                //    byte-aligned and directly expressible as `SubPiece`.
                // 3. `lower_expr` for `SubPieceLsb` rejects `count > input.size` with
                //    `InvalidRange` (e.g. x86 SSE2 `PSHUFLW`/`PSHUFW` writing `imm8:8` on a
                //    1-byte unsigned immediate token field, which means zero-extending the
                //    constant to 8 bytes in Ghidra SLEIGH).
                let Ok(mut ast) = insn.pcode_ast() else {
                    return Err(SleighError::PcodeEmit {
                        addr,
                        detail: primary_err.to_string(),
                    });
                };
                if !normalize_ast_for_lowering(
                    &mut ast,
                    &self.spec,
                    self.default_space_raw,
                    &self.raw_space_addr_sizes,
                ) {
                    return Err(SleighError::PcodeEmit {
                        addr,
                        detail: primary_err.to_string(),
                    });
                }
                let ctx = SpecLoweringCtx {
                    spec: &self.spec,
                    addr_sizes: &self.raw_space_addr_sizes,
                };
                lower_instruction(&ast, &ctx).map_err(|err| SleighError::PcodeEmit {
                    addr,
                    detail: format!("{primary_err} (after AST lowering fixup: {err})"),
                })
            }
        }
    }

    fn context_effect_to_raw(
        &self,
        addr: Address,
        field_id: FieldId,
        target_offset: u64,
        raw_value: u64,
    ) -> Result<RawContextEffect, SleighError> {
        let Some(&idx) = self.field_lookup.get(&usize::from(field_id)) else {
            return Err(SleighError::InvariantViolation {
                addr,
                detail: format!("globalset referenced unknown context field {field_id:?}"),
            });
        };
        let field = &self.context_fields[idx];
        let mask = field.mask()?;
        let width = field.width();
        let masked_val = if width == 64 {
            raw_value
        } else {
            raw_value & ((1u64 << width) - 1)
        };
        let mut value = ContextState::ZERO;
        value.set(field, masked_val)?;
        Ok(RawContextEffect {
            target_offset,
            mask,
            value,
        })
    }
}

impl SleighBackend for WazabinBackend {
    fn backend_tag(&self) -> &'static str {
        WAZABIN_BACKEND_TAG
    }

    fn spec_fingerprint(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-wazabin-fp-v1\0");
        hasher.update(WAZABIN_BACKEND_TAG.as_bytes());
        hasher.update(&self.spec.fingerprint().as_u128().to_le_bytes());
        *hasher.finalize().as_bytes()
    }

    fn spaces(&self) -> &[SpaceDef] {
        &self.spaces
    }

    fn default_space(&self) -> AddressSpaceId {
        self.default_space
    }

    fn registers(&self) -> &[RegisterDef] {
        &self.registers
    }

    fn context_fields(&self) -> &[ContextFieldDef] {
        &self.context_fields
    }

    fn user_ops(&self) -> &[String] {
        &self.user_ops
    }

    fn context_len(&self) -> usize {
        self.context_len
    }

    fn max_inst_len(&self) -> u8 {
        self.max_inst_len
    }

    fn unique_base(&self) -> u64 {
        0
    }

    fn unique_mask(&self) -> u32 {
        0
    }

    fn is_big_endian(&self) -> bool {
        self.big_endian
    }

    fn decode_raw(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<RawDecoded, SleighError> {
        let full = ctx.to_bytes();
        let ctx_bytes = ContextBytes::from_raw(full[..self.context_len].to_vec());
        let decoder = Decoder::new(&self.spec);
        let insn = decoder
            .decode_one(addr.offset, bytes, &ctx_bytes)
            .map_err(|err| map_decode_error(addr, bytes.len(), err))?;

        let len = u8::try_from(insn.len()).map_err(|err| SleighError::InvariantViolation {
            addr,
            detail: format!(
                "decoded instruction length {} exceeds u8: {err}",
                insn.len()
            ),
        })?;
        let delay_slot_bytes =
            u8::try_from(insn.delay_slot_len()).map_err(|err| SleighError::InvariantViolation {
                addr,
                detail: format!(
                    "decoded delay-slot length {} exceeds u8: {err}",
                    insn.delay_slot_len()
                ),
            })?;

        let display = insn
            .display()
            .map_err(|err| map_decode_error(addr, bytes.len(), err))?;
        let (mnemonic, operands_text) = split_display(&display);

        let flat = self.lower_pcode(addr, &insn)?;

        let mut ops = Vec::with_capacity(flat.ops.len());
        for raw_op in &flat.ops {
            let op = map_opcode(addr, raw_op.opcode)?;
            let output = match raw_op.output {
                Some(vn) => Some(map_varnode(addr, vn, self.default_space_raw)?),
                None => None,
            };
            let mut inputs = Vec::with_capacity(raw_op.inputs.len());
            for &vn in &raw_op.inputs {
                inputs.push(map_varnode(addr, vn, self.default_space_raw)?);
            }
            let target_space = match op {
                PcodeOp::Load | PcodeOp::Store => {
                    let first =
                        inputs
                            .first_mut()
                            .ok_or_else(|| SleighError::InvariantViolation {
                                addr,
                                detail: format!("{op:?} missing space-id operand"),
                            })?;
                    let raw_usize = usize::try_from(first.offset).map_err(|err| {
                        SleighError::InvariantViolation {
                            addr,
                            detail: format!(
                                "{op:?} target space id {} overflow: {err}",
                                first.offset
                            ),
                        }
                    })?;
                    let mapped = remap_space_id(SpaceId::from(raw_usize), self.default_space_raw)?;
                    first.offset = u64::from(mapped.0);
                    Some(mapped)
                }
                _ => None,
            };
            let user_op = if op == PcodeOp::CallOther {
                let first = inputs
                    .first()
                    .ok_or_else(|| SleighError::InvariantViolation {
                        addr,
                        detail: "CallOther missing userop-id operand".to_string(),
                    })?;
                let raw_id =
                    u32::try_from(first.offset).map_err(|err| SleighError::InvariantViolation {
                        addr,
                        detail: format!("CallOther userop id {} overflow: {err}", first.offset),
                    })?;
                Some(UserOpId(raw_id))
            } else {
                None
            };
            ops.push(PcodeInst {
                op,
                output,
                inputs,
                target_space,
                user_op,
            });
        }

        let mut context_effects = Vec::with_capacity(insn.context_effects().len());
        for effect in insn.context_effects() {
            let ContextScope::At(target_offset) = effect.scope;
            context_effects.push(self.context_effect_to_raw(
                addr,
                effect.field,
                target_offset,
                effect.value,
            )?);
        }

        Ok(RawDecoded {
            len,
            delay_slot_bytes,
            mnemonic,
            operands_text,
            ops,
            context_effects,
        })
    }

    fn matched_constructors(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Option<Vec<CtorKey>> {
        let full = ctx.to_bytes();
        let ctx_bytes = ContextBytes::from_raw(full[..self.context_len].to_vec());
        let decoder = Decoder::new(&self.spec);
        let insn = match decoder.decode_one(addr.offset, bytes, &ctx_bytes) {
            Ok(inst) => inst,
            Err(_err) => return None,
        };
        let mut out = Vec::new();
        for m in insn.constructor_matches() {
            out.push(CtorKey {
                table_id: usize::from(m.table().id) as u32,
                ctor_idx: m.index() as u32,
            });
        }
        Some(out)
    }

    fn serialize_backend(&self) -> Result<Vec<u8>, SleighError> {
        postcard::to_allocvec(&self.spec)
            .map_err(|err| SleighError::Cache(format!("failed to encode CompiledSpec: {err}")))
    }

    fn ctor_semantic_hashes(&self) -> BTreeMap<(u32, u32), CtorSemanticHash> {
        use std::fmt::Write;
        let view = self.spec.introspect();
        let mut out = BTreeMap::new();
        let mut buf = String::new();
        for table in view.tables() {
            let tid = usize::from(table.id()) as u32;
            for ctor in table.constructors() {
                let mut h = blake3::Hasher::new();
                h.update(b"gndli-ctor-sem-waz-v1\0");
                h.update(&(ctor.min_size() as u64).to_le_bytes());
                h.update(&(ctor.local_var_count() as u64).to_le_bytes());
                buf.clear();
                let _fmt = write!(
                    &mut buf,
                    "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
                    ctor.operands(),
                    ctor.actions(),
                    ctor.delay_slot(),
                    ctor.uses_inst_next2(),
                    ctor.body(),
                    ctor.export(),
                );
                hash_len_str(&mut h, &buf);
                let _prev = out.insert(
                    (tid, ctor.index() as u32),
                    CtorSemanticHash(*h.finalize().as_bytes()),
                );
            }
        }
        out
    }
}

fn compile_from_db(
    sources: &mut SourceDb,
    root: sleigh::FileId,
    defines: &BTreeMap<String, String>,
) -> Result<WazabinBackend, SleighError> {
    let defines_arg: std::collections::HashMap<String, String> = defines
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let compiled = Compiler::new(sources)
        .with_options(CompileOptions {
            defines: defines_arg,
        })
        .compile(root)
        .map_err(|err| SleighError::Compile(format_compile_error(sources, &err)))?;
    WazabinBackend::from_compiled(compiled)
}

fn format_compile_error(sources: &SourceDb, err: &sleigh::CompileError) -> String {
    let mut parts = Vec::new();
    for diag in err.diagnostics() {
        parts.push(diag.render(sources));
    }
    if parts.is_empty() {
        err.to_string()
    } else {
        parts.join("\n")
    }
}

fn detect_big_endian(spec: &CompiledSpec) -> bool {
    let view = spec.introspect();
    for field in view.fields() {
        if let FieldParent::Token(tok_id) = field.parent() {
            return matches!(view.token_endian(tok_id), WazEndian::Big);
        }
    }
    false
}

/// Maps a `wazabin-sleigh` `SpaceId` into `gndli-core::AddressSpaceId`, swapping
/// `SPACE_CONST` (`0`) with `default_space_raw` so the default code/data space
/// aligns with `gndli_core::DEFAULT_RAM_SPACE` (`AddressSpaceId(0)`).
fn remap_space_id(id: SpaceId, default_space_raw: SpaceId) -> Result<AddressSpaceId, SleighError> {
    let raw = usize::from(id);
    let default_raw = usize::from(default_space_raw);
    let const_raw = usize::from(SPACE_CONST);
    let swapped = if raw == default_raw {
        usize::from(DEFAULT_RAM_SPACE.0)
    } else if raw == const_raw {
        default_raw
    } else {
        raw
    };
    let idx = u16::try_from(swapped).map_err(|err| {
        SleighError::UnsupportedSpec(format!("space id {swapped} exceeds u16::MAX: {err}"))
    })?;
    Ok(AddressSpaceId(idx))
}

fn map_varnode(
    addr: Address,
    vn: sleigh::Varnode,
    default_space_raw: SpaceId,
) -> Result<Varnode, SleighError> {
    let space = remap_space_id(vn.space, default_space_raw)?;
    let size = u32::try_from(vn.size).map_err(|err| SleighError::InvariantViolation {
        addr,
        detail: format!("varnode size {} exceeds u32::MAX: {err}", vn.size),
    })?;
    Ok(Varnode {
        space,
        offset: vn.offset,
        size,
    })
}

fn map_decode_error(addr: Address, available: usize, err: DecodeError) -> SleighError {
    match err {
        DecodeError::NoMatch => SleighError::NoMatch { addr, available },
        DecodeError::DelaySlot(ds) => SleighError::IncompleteDelaySlot {
            addr,
            detail: ds.to_string(),
        },
        other => SleighError::Decode {
            addr,
            detail: other.to_string(),
        },
    }
}

fn split_display(display: &str) -> (String, String) {
    let trimmed = display.trim();
    match trimmed.find(char::is_whitespace) {
        Some(idx) => {
            let mnemonic = trimmed[..idx].to_string();
            let operands = trimmed[idx..].trim().to_string();
            (mnemonic, operands)
        }
        None => (trimmed.to_string(), String::new()),
    }
}

fn map_opcode(addr: Address, op: Opcode) -> Result<PcodeOp, SleighError> {
    let mapped = match op {
        Opcode::Copy => PcodeOp::Copy,
        Opcode::Load => PcodeOp::Load,
        Opcode::Store => PcodeOp::Store,
        Opcode::Branch => PcodeOp::Branch,
        Opcode::CBranch => PcodeOp::CBranch,
        Opcode::BranchInd => PcodeOp::BranchInd,
        Opcode::Call => PcodeOp::Call,
        Opcode::CallInd => PcodeOp::CallInd,
        Opcode::CallOther => PcodeOp::CallOther,
        Opcode::Return => PcodeOp::Return,
        Opcode::IntEqual => PcodeOp::IntEqual,
        Opcode::IntNotEqual => PcodeOp::IntNotEqual,
        Opcode::IntSLess => PcodeOp::IntSLess,
        Opcode::IntSLessEqual => PcodeOp::IntSLessEqual,
        Opcode::IntLess => PcodeOp::IntLess,
        Opcode::IntLessEqual => PcodeOp::IntLessEqual,
        Opcode::IntZext => PcodeOp::IntZExt,
        Opcode::IntSext => PcodeOp::IntSExt,
        Opcode::IntAdd => PcodeOp::IntAdd,
        Opcode::IntSub => PcodeOp::IntSub,
        Opcode::IntCarry => PcodeOp::IntCarry,
        Opcode::IntSCarry => PcodeOp::IntSCarry,
        Opcode::IntSBorrow => PcodeOp::IntSBorrow,
        Opcode::Int2Comp => PcodeOp::Int2Comp,
        Opcode::IntNegate => PcodeOp::IntNegate,
        Opcode::IntXor => PcodeOp::IntXor,
        Opcode::IntAnd => PcodeOp::IntAnd,
        Opcode::IntOr => PcodeOp::IntOr,
        Opcode::IntLeft => PcodeOp::IntLeft,
        Opcode::IntRight => PcodeOp::IntRight,
        Opcode::IntSRight => PcodeOp::IntSRight,
        Opcode::IntMult => PcodeOp::IntMult,
        Opcode::IntDiv => PcodeOp::IntDiv,
        Opcode::IntSDiv => PcodeOp::IntSDiv,
        Opcode::IntRem => PcodeOp::IntRem,
        Opcode::IntSRem => PcodeOp::IntSRem,
        Opcode::BoolNegate => PcodeOp::BoolNegate,
        Opcode::BoolXor => PcodeOp::BoolXor,
        Opcode::BoolAnd => PcodeOp::BoolAnd,
        Opcode::BoolOr => PcodeOp::BoolOr,
        Opcode::FloatEqual => PcodeOp::FloatEqual,
        Opcode::FloatNotEqual => PcodeOp::FloatNotEqual,
        Opcode::FloatLess => PcodeOp::FloatLess,
        Opcode::FloatLessEqual => PcodeOp::FloatLessEqual,
        Opcode::FloatNan => PcodeOp::FloatNaN,
        Opcode::FloatAdd => PcodeOp::FloatAdd,
        Opcode::FloatDiv => PcodeOp::FloatDiv,
        Opcode::FloatMult => PcodeOp::FloatMult,
        Opcode::FloatSub => PcodeOp::FloatSub,
        Opcode::FloatNeg => PcodeOp::FloatNeg,
        Opcode::FloatAbs => PcodeOp::FloatAbs,
        Opcode::FloatSqrt => PcodeOp::FloatSqrt,
        Opcode::FloatInt2Float => PcodeOp::FloatInt2Float,
        Opcode::FloatFloat2Float => PcodeOp::FloatFloat2Float,
        Opcode::FloatTrunc => PcodeOp::FloatTrunc,
        Opcode::FloatCeil => PcodeOp::FloatCeil,
        Opcode::FloatFloor => PcodeOp::FloatFloor,
        Opcode::FloatRound => PcodeOp::FloatRound,
        Opcode::Piece => PcodeOp::Piece,
        Opcode::SubPiece => PcodeOp::SubPiece,
        Opcode::Insert => PcodeOp::Insert,
        Opcode::Extract => PcodeOp::ZPull,
        Opcode::PopCount => PcodeOp::PopCount,
        Opcode::LzCount => PcodeOp::LzCount,
        other => {
            return Err(SleighError::InvariantViolation {
                addr,
                detail: format!("analysis-only P-Code opcode `{other:?}` emitted by raw decoder"),
            });
        }
    };
    Ok(mapped)
}

struct SpecLoweringCtx<'a> {
    spec: &'a CompiledSpec,
    addr_sizes: &'a [usize],
}

impl PcodeLoweringContext for SpecLoweringCtx<'_> {
    fn default_space(&self) -> SpaceId {
        self.spec.default_space()
    }

    fn unique_space(&self) -> SpaceId {
        self.spec.introspect().unique_space()
    }

    fn register_varnode(&self, id: RegisterId) -> Option<sleigh::Varnode> {
        self.spec.register_varnode(id)
    }

    fn bitrange_info(&self, id: BitRangeFieldId) -> Option<BitRangeInfo> {
        let (reg_id, start, size) = self.spec.introspect().bitrange(id)?;
        let storage = self.spec.register_varnode(reg_id)?;
        Some(BitRangeInfo {
            storage,
            start,
            size,
        })
    }

    fn address_size(&self, space: SpaceId) -> Option<usize> {
        self.addr_sizes
            .get(usize::from(space))
            .copied()
            .filter(|&size| size > 0)
    }
}

fn normalize_ast_for_lowering(
    ast: &mut PcodeAst,
    spec: &CompiledSpec,
    default_space: SpaceId,
    addr_sizes: &[usize],
) -> bool {
    let mut changed = false;
    for stmt in &mut ast.statements {
        match &mut stmt.ty {
            PcodeStatementKind::Assignment { rhs, .. }
            | PcodeStatementKind::BranchIndirect { target: rhs }
            | PcodeStatementKind::CallIndirect { target: rhs }
            | PcodeStatementKind::Return { target: rhs }
            | PcodeStatementKind::Export(rhs)
            | PcodeStatementKind::Expression(rhs) => {
                changed |= normalize_expr(rhs, default_space, addr_sizes);
            }
            PcodeStatementKind::LoadAssignment { lhs, rhs, .. } => {
                changed |= normalize_load(lhs, default_space, addr_sizes);
                changed |= normalize_expr(rhs, default_space, addr_sizes);
            }
            PcodeStatementKind::RangeAssignment { lhs, rhs, .. } => {
                changed |= normalize_expr(&mut lhs.value, default_space, addr_sizes);
                changed |= normalize_expr(rhs, default_space, addr_sizes);
                if let (
                    RangeParam::Literal(start),
                    RangeParam::Literal(bits),
                    PcodeExprKind::Ident(PcodeIdent::Register(reg_id)),
                ) = (&lhs.start, &lhs.size, &lhs.value.ty)
                    && *bits > 64
                    && *start % 8 == 0
                    && *bits % 8 == 0
                    && let Some(parent_vn) = spec.register_varnode(*reg_id)
                {
                    let lane_vn = sleigh::Varnode::new(
                        parent_vn.space,
                        parent_vn.offset + (*start / 8) as u64,
                        *bits / 8,
                    );
                    if let Some(sub_reg) = spec.register_at(lane_vn) {
                        let rhs_owned = std::mem::replace(
                            rhs,
                            PcodeExpr::from(PcodeExprKind::SizedInt {
                                value: 0,
                                size: None,
                            }),
                        );
                        stmt.ty = PcodeStatementKind::Assignment {
                            lhs: PcodeIdent::Register(sub_reg),
                            size: Some(*bits / 8),
                            rhs: rhs_owned,
                        };
                        changed = true;
                    }
                }
            }
            PcodeStatementKind::Branch { target } | PcodeStatementKind::Call { target } => {
                if let PcodeTarget::Expr(expr) = target {
                    changed |= normalize_expr(expr, default_space, addr_sizes);
                }
            }
            PcodeStatementKind::ConditionalBranch { condition, target } => {
                changed |= normalize_expr(condition, default_space, addr_sizes);
                if let PcodeTarget::Expr(expr) = target {
                    changed |= normalize_expr(expr, default_space, addr_sizes);
                }
            }
            PcodeStatementKind::Build(_)
            | PcodeStatementKind::DelaySlot(_)
            | PcodeStatementKind::DeferredBuild(_)
            | PcodeStatementKind::Label(_) => {}
        }
    }
    changed
}

fn normalize_expr(expr: &mut PcodeExpr, default_space: SpaceId, addr_sizes: &[usize]) -> bool {
    match &mut expr.ty {
        PcodeExprKind::Load(load) => normalize_load(load, default_space, addr_sizes),
        PcodeExprKind::SubPieceMsb { src, .. } => normalize_expr(src, default_space, addr_sizes),
        PcodeExprKind::SubPieceLsb { src, count } => {
            let inner_changed = normalize_expr(src, default_space, addr_sizes);
            let target_bytes = *count;
            if target_bytes > 0
                && let PcodeExprKind::SizedInt { value, size } = &src.ty
                && size.is_some_and(|s| target_bytes > s)
            {
                let mut val = *value;
                if target_bytes <= 8 {
                    if target_bytes < 8 {
                        val &= (1u64 << (target_bytes * 8)) - 1;
                    }
                    expr.ty = PcodeExprKind::SizedInt {
                        value: val,
                        size: Some(target_bytes),
                    };
                } else {
                    expr.ty = PcodeExprKind::FunctionCall {
                        builtin: Builtin::Zext,
                        args: vec![PcodeExpr {
                            ty: PcodeExprKind::SizedInt {
                                value: val,
                                size: Some(8),
                            },
                            size: Some(8),
                            span: (),
                        }],
                    };
                }
                expr.size = Some(target_bytes);
                return true;
            }
            if target_bytes > 0 && src.size.is_some_and(|s| target_bytes > s) {
                let inner = std::mem::replace(
                    &mut **src,
                    PcodeExpr::from(PcodeExprKind::SizedInt {
                        value: 0,
                        size: Some(target_bytes.min(8)),
                    }),
                );
                expr.ty = PcodeExprKind::FunctionCall {
                    builtin: Builtin::Zext,
                    args: vec![inner],
                };
                expr.size = Some(target_bytes);
                return true;
            }
            inner_changed
        }
        PcodeExprKind::Range(range) => {
            let inner_changed = normalize_expr(&mut range.value, default_space, addr_sizes);
            if let (RangeParam::Literal(start), RangeParam::Literal(bits)) =
                (&range.start, &range.size)
                && *bits > 64
                && *start % 8 == 0
                && *bits % 8 == 0
            {
                let start_bytes = *start / 8;
                let size_bytes = *bits / 8;
                let src = std::mem::replace(
                    &mut *range.value,
                    PcodeExpr::from(PcodeExprKind::SizedInt {
                        value: 0,
                        size: None,
                    }),
                );
                expr.ty = if start_bytes == 0 {
                    PcodeExprKind::SubPieceLsb {
                        src: Box::new(src),
                        count: size_bytes,
                    }
                } else {
                    PcodeExprKind::SubPieceMsb {
                        src: Box::new(src),
                        count: start_bytes,
                    }
                };
                expr.size = Some(size_bytes);
                return true;
            }
            inner_changed
        }
        PcodeExprKind::Unop(unop) => normalize_expr(&mut unop.e, default_space, addr_sizes),
        PcodeExprKind::Binop(binop) => {
            let l = normalize_expr(&mut binop.lhs, default_space, addr_sizes);
            let r = normalize_expr(&mut binop.rhs, default_space, addr_sizes);
            l || r
        }
        PcodeExprKind::FunctionCall { args, .. }
        | PcodeExprKind::PcodeOp { args, .. }
        | PcodeExprKind::MacroCall { args, .. }
        | PcodeExprKind::DeferredCall { args, .. } => {
            let mut changed = false;
            for arg in args {
                changed |= normalize_expr(arg, default_space, addr_sizes);
            }
            changed
        }
        PcodeExprKind::SizedInt { .. } | PcodeExprKind::Ident(_) => false,
    }
}

fn normalize_load(load: &mut PcodeLoad, default_space: SpaceId, addr_sizes: &[usize]) -> bool {
    let mut changed = normalize_expr(&mut load.ptr, default_space, addr_sizes);
    let space = match &load.space {
        Some(PcodeSpaceRef::Resolved(id)) => *id,
        Some(PcodeSpaceRef::Deferred(_)) => return changed,
        None => default_space,
    };
    if space == SPACE_CONST {
        return changed;
    }
    let Some(&expected) = addr_sizes.get(usize::from(space)) else {
        return changed;
    };
    if expected == 0 {
        return changed;
    }
    if let PcodeExprKind::SizedInt { value, size } = &mut load.ptr.ty {
        if *size != Some(expected) || load.ptr.size != Some(expected) {
            if expected < 8 {
                let mask = (1u64 << (expected * 8)) - 1;
                *value &= mask;
            }
            *size = Some(expected);
            load.ptr.size = Some(expected);
            changed = true;
        }
        return changed;
    }
    if let Some(actual) = load.ptr.size
        && actual != expected
    {
        let inner = std::mem::replace(
            &mut *load.ptr,
            PcodeExpr::from(PcodeExprKind::SizedInt {
                value: 0,
                size: Some(expected),
            }),
        );
        let adjusted = if actual > expected {
            PcodeExpr {
                ty: PcodeExprKind::SubPieceLsb {
                    src: Box::new(inner),
                    count: expected,
                },
                size: Some(expected),
                span: (),
            }
        } else {
            PcodeExpr {
                ty: PcodeExprKind::FunctionCall {
                    builtin: Builtin::Zext,
                    args: vec![inner],
                },
                size: Some(expected),
                span: (),
            }
        };
        *load.ptr = adjusted;
        changed = true;
    }
    changed
}
