//! Fast pre-decoder (`hot_isa`) for the highest-frequency `x86_64` and `aarch64` instructions.
//!
//! Invoked ahead of the generic SLEIGH decision tree when [`crate::CompileConfig::enable_hot_isa`]
//! is `true` (default for [`crate::CompiledIsa::from_sla_bytes_exec_only`], opt-in for full
//! decoding). Only fires when the decode context matches the ISA's verified default context and
//! every emitted instruction is strictly equivalent to the SLEIGH backend on length,
//! `next_context`, and flat P-Code semantics.

pub mod aarch64;
mod aarch64_ext;
pub(crate) mod aarch64_fp;
mod aarch64_kern;
mod aarch64_kern_ext;
pub(crate) mod aarch64_mte;
pub(crate) mod aarch64_sve;
mod aarch64_sys;
pub mod arm;
mod arm_thumb;
mod arm_thumb2;
pub mod riscv32;
mod riscv32_rvc;
pub mod riscv64;
pub(crate) mod riscv64_fp;
mod riscv64_rva23;
pub(crate) mod riscv64_rvc;
pub(crate) mod riscv64_rvv;
pub mod x86_64;
pub(crate) mod x86_64_avx512;
mod x86_64_ext;
mod x86_64_modrm;
mod x86_64_more;
mod x86_64_ops;

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness, Varnode};

use crate::context::ContextState;
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp};

/// Pre-resolved architectural register table for the active `hot_isa` backend.
#[derive(Clone, Debug)]
pub(crate) enum HotIsaDecoder {
    /// 64-bit x86-64 (long mode, default `addrsize=2, opsize=1, rexprefix=0`) plus AVX-512.
    X86_64(
        Box<x86_64::X86HotTable>,
        Option<Box<x86_64_avx512::X86Avx512Table>>,
    ),
    /// 64-bit x86-64 AVX-512 EVEX & opmask supplement (active even when `hot_isa` is off).
    X86_64Avx512(Box<x86_64_avx512::X86Avx512Table>),
    /// 64-bit AArch64 (A64, little-endian) plus SVE/SVE2/SME and MTE2.
    Aarch64(
        Box<aarch64::Aarch64HotTable>,
        Option<Box<aarch64_sve::Aarch64SveTable>>,
        Option<Box<aarch64_mte::Aarch64MteTable>>,
    ),
    /// 64-bit AArch64 FP/NEON + SVE/SVE2/SME + MTE2 architectural supplement (active when `hot_isa` is off).
    Aarch64Fp(
        Box<aarch64::Aarch64HotTable>,
        Option<Box<aarch64_sve::Aarch64SveTable>>,
        Option<Box<aarch64_mte::Aarch64MteTable>>,
    ),
    /// 32-bit RISC-V (RV32IMC + Zicsr, little-endian).
    Riscv32(Box<riscv32::Riscv32HotTable>),
    /// 64-bit RISC-V (RV64IM + RVC + RVA23 + RVV 1.0, little-endian).
    Riscv64(Box<riscv64::Riscv64HotTable>),
    /// 64-bit RISC-V RVA23 / RVV 1.0 extension decoder (active even when `hot_isa` is off).
    Riscv64Rva23(Box<riscv64::Riscv64HotTable>),
    /// 32-bit ARM / Thumb-2 (ARMv6T2/v7/v8, little-endian).
    Arm(Box<arm::ArmHotTable>),
}

/// Registers synthetic `CALLOTHER` user-ops required by always-on ISA supplements.
pub(crate) fn register_user_ops(
    arch: ArchId,
    endian: Endianness,
    addr_bits: u32,
    user_ops: &mut Vec<String>,
) {
    riscv64_rvv::register_user_op(arch, endian, addr_bits, user_ops);
    aarch64_fp::register_user_op(arch, endian, addr_bits, user_ops);
    aarch64_sve::register_user_op(arch, endian, addr_bits, user_ops);
    aarch64_mte::register_user_op(arch, endian, addr_bits, user_ops);
    x86_64_avx512::register_user_op(arch, endian, addr_bits, user_ops);
}

impl HotIsaDecoder {
    /// Builds a [`HotIsaDecoder`] honoring `enable_hot_isa`. For little-endian `x86_64`,
    /// `riscv64`, and `aarch64`, returns the always-on architectural supplement even when
    /// `enable_hot_isa` is `false`.
    pub(crate) fn build_for_config(info: &IsaInfo, enable_hot_isa: bool) -> Option<Self> {
        if enable_hot_isa {
            return Self::build(info);
        }
        let ram = info.space(info.default_space)?;
        if info.endian != Endianness::Little
            || info.addr_bits != 64
            || ram.wordsize != 1
            || ram.addr_bytes != 8
        {
            return None;
        }
        match info.arch {
            ArchId::X86_64 => {
                x86_64_avx512::X86Avx512Table::build(info).map(|t| Self::X86_64Avx512(Box::new(t)))
            }
            ArchId::Riscv64 => {
                riscv64::Riscv64HotTable::build(info).map(|t| Self::Riscv64Rva23(Box::new(t)))
            }
            ArchId::Aarch64 => aarch64::Aarch64HotTable::build(info).map(|t| {
                let sve = aarch64_sve::Aarch64SveTable::build(info).map(Box::new);
                let mte = aarch64_mte::Aarch64MteTable::build(info).map(Box::new);
                Self::Aarch64Fp(Box::new(t), sve, mte)
            }),
            _ => None,
        }
    }

    /// Returns `true` when the full `hot_isa` fast pre-decoder is enabled (not extension-only).
    #[inline]
    pub(crate) const fn is_hot_enabled(&self) -> bool {
        !matches!(
            self,
            Self::X86_64Avx512(_) | Self::Riscv64Rva23(_) | Self::Aarch64Fp(_, _, _)
        )
    }

    /// Builds a [`HotIsaDecoder`] from `info`, returning `None` for unsupported ISAs or
    /// custom specs missing any required architectural register.
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        if info.endian != Endianness::Little {
            return None;
        }
        let ram = info.space(info.default_space)?;
        if ram.wordsize != 1 {
            return None;
        }
        match (info.arch, info.addr_bits, ram.addr_bytes) {
            (ArchId::X86_64, 64, 8) => x86_64::X86HotTable::build(info).map(|t| {
                let avx = x86_64_avx512::X86Avx512Table::build(info).map(Box::new);
                Self::X86_64(Box::new(t), avx)
            }),
            (ArchId::Aarch64, 64, 8) => aarch64::Aarch64HotTable::build(info).map(|t| {
                let sve = aarch64_sve::Aarch64SveTable::build(info).map(Box::new);
                let mte = aarch64_mte::Aarch64MteTable::build(info).map(Box::new);
                Self::Aarch64(Box::new(t), sve, mte)
            }),
            (ArchId::Riscv32, 32, 4) => {
                riscv32::Riscv32HotTable::build(info).map(|t| Self::Riscv32(Box::new(t)))
            }
            (ArchId::Riscv64, 64, 8) => {
                riscv64::Riscv64HotTable::build(info).map(|t| Self::Riscv64(Box::new(t)))
            }
            (ArchId::Arm | ArchId::Thumb, 32, 4) => {
                arm::ArmHotTable::build(info).map(|t| Self::Arm(Box::new(t)))
            }
            _ => None,
        }
    }

    /// Attempts to decode one instruction via the fast path, returning `None` to fall back
    /// to SLEIGH whenever the opcode, length, or context is outside the verified fast subset.
    #[inline]
    pub(crate) fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        match self {
            Self::X86_64(tbl, avx) => avx
                .as_deref()
                .and_then(|a| a.decode(addr, bytes, ctx, exec_only))
                .or_else(|| tbl.decode(addr, bytes, ctx, exec_only)),
            Self::X86_64Avx512(avx) => avx.decode(addr, bytes, ctx, exec_only),
            Self::Aarch64(tbl, sve, mte) => mte
                .as_deref()
                .and_then(|m| m.decode(addr, bytes, ctx, exec_only))
                .or_else(|| {
                    sve.as_deref()
                        .and_then(|s| s.decode(addr, bytes, ctx, exec_only))
                })
                .or_else(|| tbl.decode(addr, bytes, ctx, exec_only)),
            Self::Aarch64Fp(tbl, sve, mte) => mte
                .as_deref()
                .and_then(|m| m.decode(addr, bytes, ctx, exec_only))
                .or_else(|| {
                    sve.as_deref()
                        .and_then(|s| s.decode(addr, bytes, ctx, exec_only))
                })
                .or_else(|| tbl.decode_fp_only(addr, bytes, ctx, exec_only)),
            Self::Riscv32(tbl) => tbl.decode(addr, bytes, ctx, exec_only),
            Self::Riscv64(tbl) => tbl.decode(addr, bytes, ctx, exec_only),
            Self::Riscv64Rva23(tbl) => tbl.decode_rva23_only(addr, bytes, ctx, exec_only),
            Self::Arm(tbl) => tbl.decode(addr, bytes, ctx, exec_only),
        }
    }
}

#[inline]
pub(crate) const fn const_vn(space: AddressSpaceId, value: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset: value,
        size,
    }
}

#[inline]
pub(crate) const fn ram_vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

#[inline]
pub(crate) fn op_copy(dst: Varnode, src: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Copy,
        output: Some(dst),
        inputs: vec![src],
        target_space: None,
        user_op: None,
    }
}

#[inline]
pub(crate) fn op_bin(op: PcodeOp, dst: Varnode, a: Varnode, b: Varnode) -> PcodeInst {
    PcodeInst {
        op,
        output: Some(dst),
        inputs: vec![a, b],
        target_space: None,
        user_op: None,
    }
}

#[inline]
pub(crate) fn op_un(op: PcodeOp, dst: Varnode, a: Varnode) -> PcodeInst {
    PcodeInst {
        op,
        output: Some(dst),
        inputs: vec![a],
        target_space: None,
        user_op: None,
    }
}

#[inline]
pub(crate) fn op_load(
    const_sp: AddressSpaceId,
    target_sp: AddressSpaceId,
    dst: Varnode,
    ptr: Varnode,
) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Load,
        output: Some(dst),
        inputs: vec![const_vn(const_sp, u64::from(target_sp.0), 8), ptr],
        target_space: Some(target_sp),
        user_op: None,
    }
}

#[inline]
pub(crate) fn op_store(
    const_sp: AddressSpaceId,
    target_sp: AddressSpaceId,
    ptr: Varnode,
    val: Varnode,
) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Store,
        output: None,
        inputs: vec![const_vn(const_sp, u64::from(target_sp.0), 8), ptr, val],
        target_space: Some(target_sp),
        user_op: None,
    }
}

#[inline]
pub(crate) fn op_ctrl(op: PcodeOp, target: Varnode) -> PcodeInst {
    PcodeInst {
        op,
        output: None,
        inputs: vec![target],
        target_space: None,
        user_op: None,
    }
}

#[inline]
pub(crate) fn op_cbranch(target: Varnode, cond: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::CBranch,
        output: None,
        inputs: vec![target, cond],
        target_space: None,
        user_op: None,
    }
}

#[inline]
pub(crate) const fn uniq_vn(space: AddressSpaceId, base: u64, slot: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset: base.wrapping_add(slot.wrapping_mul(16)),
        size,
    }
}
