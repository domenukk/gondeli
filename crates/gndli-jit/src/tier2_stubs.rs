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
/// - `x86_64`: 8-byte jump reservation + `<= 8`-byte fallback.
/// - `aarch64`: 4-byte `B imm26` + 12-byte (3-instruction) fallback.
pub(crate) const EXIT_STUB_BYTES: usize = 16;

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

/// Target `(pc, ctx_w0_xor)` for one Tier-2 appended direct-chain exit stub.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Tier2StubTarget {
    pub(crate) pc: u64,
    pub(crate) ctx_w0_xor: u32,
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
    use crate::abi::ctx_off;
    use crate::x86_asm::{Reg, X64Asm};

    let mut resolved = Vec::with_capacity(artifact.stub_targets.len());
    let mut fb_asm = X64Asm::with_capacity(8);
    fb_asm.xor_r32(Reg::Rax, Reg::Rax);
    fb_asm.store_u(Reg::Rdi, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    fb_asm.ret();
    let fb_bytes = fb_asm
        .finish()
        .map_err(|reason| JitError::Reloc(reason.to_string()))?;

    for (i, &target) in artifact.stub_targets.iter().enumerate() {
        let stub_off = artifact.stubs_base + i * EXIT_STUB_BYTES;
        let fallback_off = stub_off + 8;
        let site = cit::emit_patchable_x86_jmp_rel32(
            &mut dst[stub_off..stub_off + 8],
            rx_base.wrapping_add(stub_off),
            rx_base.wrapping_add(fallback_off),
        )
        .map_err(|err| JitError::Chain(err.to_string()))?;
        dst[fallback_off..fallback_off + fb_bytes.len()].copy_from_slice(&fb_bytes);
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

    let fb_bytes = encode_aarch64_exit_fallback(ctx_off::EXIT_REASON);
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
        dst[fallback_off..fallback_off + fb_bytes.len()].copy_from_slice(&fb_bytes);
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
