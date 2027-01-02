//! Tier-2 machine-code relocation patching and patchable tail-call exit stub emitters (`x86_64`
//! and `aarch64` Unix).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cit::{BranchPatchKind, reloc};
use cranelift_codegen::binemit::Reloc;

use crate::error::JitError;
use crate::tier2_cranelift::Tier2Artifact;

/// Whether the current host target emits direct patchable `CallConv::Tail` chaining exit stubs.
pub(crate) const HAS_TAIL_CHAIN: bool = cfg!(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(target_os = "windows")
));

/// Size in bytes of each appended patchable exit stub:
/// - `x86_64`: 8-byte jump reservation + `<= 40`-byte unchained fallback (`NEXT_PC`/`NEXT_CTX_W0`
///   + `PINNED_EXIT_TRAMP` jump or legacy exit).
/// - `aarch64`: 4-byte `B imm26` + `<= 44`-byte unchained fallback (`NEXT_PC`/`NEXT_CTX_W0`
///   + `PINNED_EXIT_TRAMP` branch or legacy exit).
pub(crate) const EXIT_STUB_BYTES: usize = 48;

/// Canonical AArch64 32-bit `NOP` instruction encoding (`0xd503_201f`).
#[cfg(any(all(target_arch = "aarch64", not(target_os = "windows")), test))]
pub(crate) const AARCH64_NOP: u32 = 0xd503_201f;

/// One captured `MachReloc` targeting an offset inside the compiled slot buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InternalReloc {
    pub(crate) offset: usize,
    pub(crate) kind: Reloc,
    pub(crate) target_offset: usize,
    pub(crate) addend: i64,
}

/// Target `(pc, ctx_w0_xor, target_ctx_w0)` for one Tier-2 appended direct-chain exit stub.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Tier2StubTarget {
    pub(crate) pc: u64,
    pub(crate) ctx_w0_xor: u32,
    pub(crate) target_ctx_w0: u32,
}

/// Resolved direct-chain exit descriptor emitted by Tier-2 tail-call stubs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tier2ChainExit {
    pub(crate) target_pc: u64,
    pub(crate) target_ctx_w0_xor: u32,
    pub(crate) patch_offset: usize,
    pub(crate) kind: BranchPatchKind,
    pub(crate) fallback_offset: usize,
}

/// Encodes the 12-byte AArch64 unchained tail-call fallback stub for `CallConv::Tail`:
///
/// ```text
/// str  wzr, [x2, #exit_reason_off]
/// movz w2, #0
/// ret
/// ```
///
/// Cranelift `0.138` `CallConv::Tail` on AArch64 skips `x0`/`x1`, passing arg 0 (`ctx`) in `x2`
/// and returning result 0 (`exit_reason = 0 = NextBlock`) in `w2`.
#[cfg(any(all(target_arch = "aarch64", not(target_os = "windows")), test))]
#[must_use]
pub(crate) const fn encode_aarch64_exit_fallback(exit_reason_off: usize) -> [u8; 12] {
    assert!(exit_reason_off.is_multiple_of(4));
    assert!(exit_reason_off < 16_384);
    let imm12 = (exit_reason_off as u32) >> 2;
    // STR Wt, [Xn|SP, #pimm] (32-bit unsigned offset): 0xb900_0000 | (imm12<<10) | (Rn<<5) | Rt
    let str_wzr = 0xb900_0000 | (imm12 << 10) | (2 << 5) | 31;
    // MOVZ W2, #0: 0x5280_0002
    let mov_w2_0: u32 = 0x5280_0002;
    // RET (x30): 0xd65f_03c0
    let ret: u32 = 0xd65f_03c0;
    let a = str_wzr.to_le_bytes();
    let b = mov_w2_0.to_le_bytes();
    let c = ret.to_le_bytes();
    [
        a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3],
    ]
}

/// Encodes the AArch64 unchained tail-call fallback stub for pinned-GPR `CallConv::Tail`
/// (`x2 = ctx`, `x3..x7 = g0..g4`), storing `target_pc`/`target_ctx_w0` and tail-jumping to
/// `ShadowJitFrame::pinned_exit_tramp` which flushes `x3..x7` and returns `NextBlock` (`0`) in `w2`.
#[cfg(all(target_arch = "aarch64", not(target_os = "windows")))]
pub(crate) fn encode_aarch64_pinned_exit_fallback(
    target_pc: u64,
    target_ctx_w0: u32,
) -> Result<Vec<u8>, JitError> {
    use crate::a64_asm::{A64Asm, MemWidth, Reg64};
    use crate::abi::{ctx_off, shadow_frame_off};

    let mut asm = A64Asm::with_capacity(44);
    asm.mov_imm64(Reg64::X9, target_pc);
    asm.str_u(Reg64::X9, Reg64::X2, ctx_off::NEXT_PC as u32, MemWidth::B8);
    if target_ctx_w0 == 0 {
        asm.str_u(
            Reg64::Xzr,
            Reg64::X2,
            ctx_off::NEXT_CTX_W0 as u32,
            MemWidth::B4,
        );
    } else {
        asm.mov_imm32(Reg64::X9.as_w(), target_ctx_w0);
        asm.str_u(
            Reg64::X9,
            Reg64::X2,
            ctx_off::NEXT_CTX_W0 as u32,
            MemWidth::B4,
        );
    }
    asm.ldr_u(
        Reg64::X16,
        Reg64::X2,
        shadow_frame_off::PINNED_EXIT_TRAMP as u32,
        MemWidth::B8,
    );
    asm.br(Reg64::X16);
    asm.finish()
        .map_err(|reason| JitError::Reloc(reason.to_string()))
}

/// Imports all Tier-2 runtime helper signatures into `b` (moved from `tier2_cranelift.rs` to keep
/// every source file strictly under `1,200` LOC).
pub(crate) fn import_helper_sigs(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    ptr_ty: cranelift_codegen::ir::Type,
    helper_cc: cranelift_codegen::isa::CallConv,
    std_cc: cranelift_codegen::isa::CallConv,
) -> crate::tier2_emit::HelperSigs {
    use cranelift_codegen::ir::{AbiParam, Signature, types};
    use cranelift_codegen::isa::CallConv;

    let void_ret = helper_cc == CallConv::PreserveAll;
    let mut s_ml = Signature::new(helper_cc);
    s_ml.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_ml.returns.push(AbiParam::new(types::I64));
    }

    let mut s_ms = Signature::new(helper_cc);
    s_ms.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_ms.returns.push(AbiParam::new(types::I32));
    }

    let mut s_sl = Signature::new(helper_cc);
    s_sl.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I32),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_sl.returns.push(AbiParam::new(types::I64));
    }

    let mut s_ss = Signature::new(helper_cc);
    s_ss.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I32),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_ss.returns.push(AbiParam::new(types::I32));
    }

    let mut s_sp = Signature::new(helper_cc);
    s_sp.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
    ]);
    if !void_ret {
        s_sp.returns.push(AbiParam::new(types::I32));
    }

    let mut s_zc = Signature::new(helper_cc);
    s_zc.params
        .extend([AbiParam::new(ptr_ty), AbiParam::new(types::I64)]);
    if !void_ret {
        s_zc.returns.push(AbiParam::new(types::I32));
    }

    let mut s_lp = Signature::new(helper_cc);
    s_lp.params
        .extend([AbiParam::new(ptr_ty), AbiParam::new(types::I64)]);
    if !void_ret {
        s_lp.returns.push(AbiParam::new(types::I64));
    }

    let mut s_sq = Signature::new(helper_cc);
    s_sq.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
    ]);
    if !void_ret {
        s_sq.returns.push(AbiParam::new(types::I32));
    }

    let mut s_sspan = Signature::new(helper_cc);
    s_sspan.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_sspan.returns.push(AbiParam::new(types::I32));
    }

    let mut s_ud128 = Signature::new(helper_cc);
    s_ud128.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
    ]);
    if !void_ret {
        s_ud128.returns.push(AbiParam::new(types::I64));
    }

    let mut s_co = Signature::new(std_cc);
    s_co.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
    ]);
    s_co.returns.push(AbiParam::new(types::I32));

    let mut s_cr = Signature::new(helper_cc);
    s_cr.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I32),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_cr.returns.push(AbiParam::new(types::I64));
    }

    let mut s_cw = Signature::new(helper_cc);
    s_cw.params.extend([
        AbiParam::new(ptr_ty),
        AbiParam::new(types::I32),
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(types::I32),
    ]);
    if !void_ret {
        s_cw.returns.push(AbiParam::new(types::I32));
    }

    crate::tier2_emit::HelperSigs {
        mem_load: b.import_signature(s_ml),
        mem_store: b.import_signature(s_ms),
        space_load: b.import_signature(s_sl),
        space_store: b.import_signature(s_ss),
        store_pair: b.import_signature(s_sp),
        zero_cache_line: b.import_signature(s_zc),
        load_pair: b.import_signature(s_lp),
        store_quad: b.import_signature(s_sq),
        store_span: b.import_signature(s_sspan),
        udiv128: b.import_signature(s_ud128),
        callother_inline: b.import_signature(s_co),
        csr_read: b.import_signature(s_cr),
        csr_write: b.import_signature(s_cw),
    }
}

/// Copies `artifact.code` into `dst`, resolves all internal and tail-call stub `MachReloc`s via
/// `cit::reloc`, and populates appended patchable exit stubs.
pub(crate) fn finalize_tier2_relocs(
    dst: &mut [u8],
    rx_ptr: *const u8,
    artifact: &Tier2Artifact,
) -> Result<Vec<Tier2ChainExit>, JitError> {
    let body_len = artifact.code.len();
    dst[..body_len].copy_from_slice(&artifact.code);
    if body_len < dst.len() {
        fill_nop_pad(&mut dst[body_len..]);
    }
    let rx_base = rx_ptr.addr();
    for r in &artifact.relocs {
        let target_rx = rx_base.wrapping_add(r.target_offset);
        match r.kind {
            Reloc::X86PCRel4 | Reloc::X86CallPCRel4 => {
                reloc::patch_x86_64_pcrel32(dst, r.offset, rx_base, target_rx, r.addend)
                    .map_err(|err| JitError::Reloc(err.to_string()))?;
            }
            Reloc::Abs8 => {
                reloc::patch_abs64(dst, r.offset, target_rx, r.addend)
                    .map_err(|err| JitError::Reloc(err.to_string()))?;
            }
            Reloc::Arm64Call => {
                if r.addend != 0 {
                    return Err(JitError::Reloc(format!(
                        "unsupported Arm64Call non-zero addend {}",
                        r.addend
                    )));
                }
                reloc::patch_aarch64_branch26(dst, r.offset, rx_base, target_rx)
                    .map_err(|err| JitError::Reloc(err.to_string()))?;
            }
            Reloc::RiscvCallPlt => {
                if r.addend != 0 {
                    return Err(JitError::Reloc(format!(
                        "unsupported RiscvCallPlt non-zero addend {}",
                        r.addend
                    )));
                }
                reloc::patch_riscv64_auipc_addi(dst, r.offset, rx_base, target_rx)
                    .map_err(|err| JitError::Reloc(err.to_string()))?;
            }
            other => {
                return Err(JitError::Reloc(format!(
                    "unsupported Tier-2 MachReloc kind {other:?}"
                )));
            }
        }
    }
    emit_exit_stubs(dst, rx_base, artifact)
}

fn fill_nop_pad(pad: &mut [u8]) {
    #[cfg(all(target_arch = "aarch64", not(target_os = "windows")))]
    {
        let nop = AARCH64_NOP.to_le_bytes();
        let (chunks, rem) = pad.as_chunks_mut::<4>();
        for chunk in chunks {
            *chunk = nop;
        }
        rem.fill(0);
    }
    #[cfg(not(all(target_arch = "aarch64", not(target_os = "windows"))))]
    {
        pad.fill(0x90);
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
fn emit_exit_stubs(
    dst: &mut [u8],
    rx_base: usize,
    artifact: &Tier2Artifact,
) -> Result<Vec<Tier2ChainExit>, JitError> {
    use crate::abi::{ctx_off, shadow_frame_off};
    use crate::x86_asm::{Reg, X64Asm};

    let mut resolved = Vec::with_capacity(artifact.stub_targets.len());
    let mut legacy_fb = X64Asm::with_capacity(8);
    legacy_fb.xor_r32(Reg::Rax, Reg::Rax);
    legacy_fb.store_u(Reg::Rdi, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    legacy_fb.ret();
    let legacy_bytes = legacy_fb
        .finish()
        .map_err(|reason| JitError::Reloc(reason.to_string()))?;

    let mut pinned_asm = X64Asm::with_capacity(40);
    for (i, &target) in artifact.stub_targets.iter().enumerate() {
        let stub_off = artifact.stubs_base + i * EXIT_STUB_BYTES;
        let fallback_off = stub_off + 8;
        let site = cit::emit_patchable_x86_jmp_rel32(
            &mut dst[stub_off..stub_off + 8],
            rx_base.wrapping_add(stub_off),
            rx_base.wrapping_add(fallback_off),
        )
        .map_err(|err| JitError::Chain(err.to_string()))?;
        if artifact.uses_pinned_abi {
            pinned_asm.reset();
            pinned_asm.mov_ri64(Reg::Rax, target.pc);
            pinned_asm.store_u(Reg::Rdi, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
            pinned_asm.store_m32_imm(Reg::Rdi, ctx_off::NEXT_CTX_W0 as i32, target.target_ctx_w0);
            pinned_asm.load_u(
                Reg::Rax,
                Reg::Rdi,
                shadow_frame_off::PINNED_EXIT_TRAMP as i32,
                8,
            );
            pinned_asm.jmp_r(Reg::Rax);
            let fb = pinned_asm
                .finish_in_place()
                .map_err(|reason| JitError::Reloc(reason.to_string()))?;
            if fb.len() > EXIT_STUB_BYTES - 8 {
                return Err(JitError::Reloc(
                    "x86_64 pinned exit stub exceeds EXIT_STUB_BYTES".to_string(),
                ));
            }
            dst[fallback_off..fallback_off + fb.len()].copy_from_slice(fb);
        } else {
            dst[fallback_off..fallback_off + legacy_bytes.len()].copy_from_slice(&legacy_bytes);
        }
        resolved.push(Tier2ChainExit {
            target_pc: target.pc,
            target_ctx_w0_xor: target.ctx_w0_xor,
            patch_offset: stub_off + site.patch_offset,
            kind: site.kind,
            fallback_offset: fallback_off,
        });
    }
    Ok(resolved)
}

#[cfg(all(target_arch = "aarch64", not(target_os = "windows")))]
fn emit_exit_stubs(
    dst: &mut [u8],
    rx_base: usize,
    artifact: &Tier2Artifact,
) -> Result<Vec<Tier2ChainExit>, JitError> {
    use crate::abi::ctx_off;

    let legacy_bytes = encode_aarch64_exit_fallback(ctx_off::EXIT_REASON);
    let mut resolved = Vec::with_capacity(artifact.stub_targets.len());
    for (i, &target) in artifact.stub_targets.iter().enumerate() {
        let stub_off = artifact.stubs_base + i * EXIT_STUB_BYTES;
        let fallback_off = stub_off + 4;
        let site = cit::emit_patchable_aarch64_b(
            &mut dst[stub_off..stub_off + 4],
            rx_base.wrapping_add(stub_off),
            rx_base.wrapping_add(fallback_off),
        )
        .map_err(|err| JitError::Chain(err.to_string()))?;
        if artifact.uses_pinned_abi {
            let fb = encode_aarch64_pinned_exit_fallback(target.pc, target.target_ctx_w0)?;
            if fb.len() > EXIT_STUB_BYTES - 4 {
                return Err(JitError::Reloc(
                    "aarch64 pinned exit stub exceeds EXIT_STUB_BYTES".to_string(),
                ));
            }
            dst[fallback_off..fallback_off + fb.len()].copy_from_slice(&fb);
        } else {
            dst[fallback_off..fallback_off + legacy_bytes.len()].copy_from_slice(&legacy_bytes);
        }
        resolved.push(Tier2ChainExit {
            target_pc: target.pc,
            target_ctx_w0_xor: target.ctx_w0_xor,
            patch_offset: stub_off + site.patch_offset,
            kind: site.kind,
            fallback_offset: fallback_off,
        });
    }
    Ok(resolved)
}

#[cfg(not(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(target_os = "windows")
)))]
fn emit_exit_stubs(
    _dst: &mut [u8],
    _rx_base: usize,
    _artifact: &Tier2Artifact,
) -> Result<Vec<Tier2ChainExit>, JitError> {
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::ctx_off;

    #[test]
    fn aarch64_exit_fallback_and_branch26_encoding() {
        let fb = encode_aarch64_exit_fallback(ctx_off::EXIT_REASON);
        let w0 = u32::from_le_bytes([fb[0], fb[1], fb[2], fb[3]]);
        let w1 = u32::from_le_bytes([fb[4], fb[5], fb[6], fb[7]]);
        let w2 = u32::from_le_bytes([fb[8], fb[9], fb[10], fb[11]]);
        assert_eq!(ctx_off::EXIT_REASON % 4, 0);
        let expected_str =
            0xb900_0000u32 | (((ctx_off::EXIT_REASON as u32) >> 2) << 10) | (2 << 5) | 31;
        assert_eq!(w0, expected_str, "str wzr, [x2, #EXIT_REASON]");
        assert_eq!(w1, 0x5280_0002u32, "movz w2, #0");
        assert_eq!(w2, 0xd65f_03c0u32, "ret");
        assert_eq!(AARCH64_NOP, 0xd503_201fu32);

        // Verify `cit::emit_patchable_aarch64_b` targets `fallback_off = stub_off + 4` (`B +4` = `0x1400_0001`).
        let mut stub = [0u8; 4];
        let site = cit::emit_patchable_aarch64_b(&mut stub, 0x1000, 0x1004).expect("emit b26");
        assert_eq!(site.patch_offset, 0);
        assert_eq!(site.kind, BranchPatchKind::Aarch64Branch26);
        assert_eq!(u32::from_ne_bytes(stub), 0x1400_0001u32);
    }
}
