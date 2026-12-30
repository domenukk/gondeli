#![forbid(unsafe_code)]
//! Architectural x86/x86-64 AVX (128-bit), AVX2 (256-bit), SSE3/SSSE3/SSE4, F16C, `MXCSR`, and
//! `XGETBV` (`xinuse`) `CALLOTHER` user-op dispatch and system-state helpers.

use core::cell::Cell;

use gndli_core::{Address, ArchId, Varnode};
use gndli_sleigh::{DecodedInst, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp};

use crate::error::EmuExit;
use crate::overlay_avx_alu::{
    BitOp, HorizKind, IntBinOp, ShiftKind, eval_bitwise, eval_int_binop, eval_movmsk, eval_pabs,
    eval_pbyte_shift_inlane, eval_phadd_sub, eval_phminposuw, eval_pmaddubsw, eval_pmaddwd,
    eval_pmuldq, eval_psadbw, eval_pshift, eval_pvar_shift,
};
use crate::overlay_avx_fp::{
    FpWidth, cvt_fp_to_sint_bits, eval_scalar_pcode_bin, eval_sqrt_lane, try_handle_avx_fp_userop,
};
use crate::overlay_avx_gather::try_handle_avx_ext_userop;
use crate::overlay_avx_lane::{
    eval_blend_imm, eval_blend_var, eval_broadcast, eval_pack_inlane, eval_palignr_inlane,
    eval_passthrough, eval_pmovext, eval_pshuf_words_inlane, eval_pshufb_inlane,
    eval_pshufd_inlane, eval_unpck_inlane, eval_vcvtph2ps, eval_vcvtps2ph, eval_vextract128,
    eval_vinsert128, eval_vinsertps, eval_vmaskmov_load, eval_vmov_half, eval_vmovddup,
    eval_vmovhlps, eval_vmovlhps, eval_vmovsdup, eval_vperm2x128, eval_vpermd, eval_vpermilpd,
    eval_vpermilps, eval_vpermq, eval_vpextr, eval_vpinsr, eval_vshufpd, eval_vshufps,
};
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::state::{CpuState, FpConfig, RoundingMode};
use crate::value::{MAX_VALUE_BYTES, Value, validate_width};

/// Width of one 256-bit `YMM` vector register in bytes.
pub(crate) const YMM_LANE_BYTES: usize = 32;
/// Width of one 128-bit `XMM` vector lane in bytes.
pub(crate) const XMM_LANE_BYTES: usize = 16;
/// Width of one 64-bit quadword element in bytes.
pub(crate) const QWORD_BYTES: usize = 8;
/// Width of one 32-bit doubleword element in bytes.
pub(crate) const DWORD_BYTES: usize = 4;
/// Width of one 16-bit word element in bytes.
pub(crate) const WORD_BYTES: usize = 2;
/// Width of one byte element.
pub(crate) const BYTE_BYTES: usize = 1;
/// Number of bits per byte.
pub(crate) const BITS_PER_BYTE: usize = 8;
/// Byte sign-bit mask (`0x80`).
pub(crate) const MSB_U8: u8 = 0x80;
/// `MXCSR` Rounding-Control shift (`bits [14:13]`).
pub(crate) const MXCSR_RC_SHIFT: u32 = 13;
/// `MXCSR` Rounding-Control 2-bit mask.
pub(crate) const MXCSR_RC_MASK: u32 = 0x3;

/// Number of vector registers in 64-bit mode (`XMM0..=XMM15`).
pub(crate) const VEX_VEC_REGS_64: u64 = 16;
/// Number of vector registers in 32-bit mode (`XMM0..=XMM7`).
pub(crate) const VEX_VEC_REGS_32: u64 = 8;
const DEFAULT_MXCSR: u32 = 0x1f80;
/// Default `XCR0` enabling x87 (`bit 0`), SSE (`bit 1`), and AVX `YMM_Hi128` (`bit 2`).
pub(crate) const DEFAULT_XCR0: u64 = 0x0000_0007;
const MAX_XGETBV_INDEX: u32 = 1;
const MXCSR_DAZ_BIT: u32 = 1 << 6;
const MXCSR_FTZ_BIT: u32 = 1 << 15;
const X64_GPR_NAMES: [&str; 16] = [
    "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11", "R12", "R13",
    "R14", "R15",
];

/// Two evaluated vector/scalar operand arguments.
#[derive(Clone, Copy)]
pub(crate) struct BinaryArgs {
    pub(crate) lhs: Value,
    pub(crate) rhs: Value,
}

/// Two evaluated vector/scalar operands plus an 8-bit immediate selector.
#[derive(Clone, Copy)]
pub(crate) struct TernaryImmArgs {
    pub(crate) lhs: Value,
    pub(crate) rhs: Value,
    pub(crate) imm: u8,
}

/// Two source vectors plus a third mask vector operand.
#[derive(Clone, Copy)]
pub(crate) struct TernaryVecArgs {
    pub(crate) src1: Value,
    pub(crate) src2: Value,
    pub(crate) mask: Value,
}

/// Narrow I/O handle bridging `Emulator` P-Code execution into AVX FP/gather helpers without
/// widening `interp` visibility.
pub(crate) trait AvxOpIo {
    /// Static ISA metadata.
    fn isa(&self) -> &IsaInfo;
    /// Guest address of the instruction currently executing.
    fn addr(&self) -> Address;
    /// Read a P-Code input varnode (register, unique, constant, or RAM).
    fn read_vn(&mut self, vn: Varnode) -> Result<Value, EmuExit>;
    /// Write a P-Code output varnode, logging undo entries when active.
    fn write_vn(&mut self, vn: Varnode, val: &Value) -> Result<(), EmuExit>;
    /// Read `buf.len()` bytes from guest RAM via `SoftMmu` (running memory hooks/fault upgrade).
    fn read_mem(&mut self, addr: Address, buf: &mut [u8], size: u32) -> Result<(), EmuExit>;
    /// Mutable reference to the vCPU floating-point configuration and sticky flags.
    fn fp_mut(&mut self) -> &mut FpConfig;
    /// Record an architectural execution-fidelity event for `name`.
    fn record_arch(&mut self, name: &str);
}

/// Per-lane masked store descriptor for `vmaskmov*`, `vpmaskmov*`, and `maskmovdqu`.
#[derive(Clone, Copy)]
pub(crate) struct MaskedStoreSpec {
    pub(crate) elem_bytes: usize,
    pub(crate) mask_arg_idx: usize,
}

/// Returns the lane width and mask argument index for AVX/AVX2/SSE2 masked store userops so
/// `Emulator::exec_pcode_op` can apply per-lane store masking without touching unmasked lanes.
#[inline]
pub(crate) fn masked_store_spec(name: &str) -> Option<MaskedStoreSpec> {
    match name {
        "vmaskmovps_avx" | "vmaskmovps_avx2" | "vpmaskmovd_avx2" => Some(MaskedStoreSpec {
            elem_bytes: DWORD_BYTES,
            mask_arg_idx: 0,
        }),
        "vmaskmovpd_avx" | "vmaskmovpd_avx2" | "vpmaskmovq_avx2" => Some(MaskedStoreSpec {
            elem_bytes: QWORD_BYTES,
            mask_arg_idx: 0,
        }),
        "maskmovdqu" => Some(MaskedStoreSpec {
            elem_bytes: BYTE_BYTES,
            mask_arg_idx: 1,
        }),
        _ => None,
    }
}

/// Geometry of the architectural x86 vector register bank (`XMM0`/`YMM0`/`ZMM0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VecBankLayout {
    pub(crate) base_offset: u64,
    pub(crate) stride: u64,
    pub(crate) width: u64,
    pub(crate) reg_count: u64,
}

#[derive(Clone, Copy)]
struct VecBankCache {
    regs_ptr: usize,
    regs_len: usize,
    arch: ArchId,
    reg_space: u16,
    xmm0: (usize, u32),
    xmm1: (usize, u64),
    zmm0: (usize, u32),
    layout: VecBankLayout,
}

impl VecBankCache {
    const EMPTY: Self = Self {
        regs_ptr: 0,
        regs_len: 0,
        arch: ArchId::X86,
        reg_space: u16::MAX,
        xmm0: (0, 0),
        xmm1: (0, 0),
        zmm0: (0, 0),
        layout: VecBankLayout {
            base_offset: 0,
            stride: 0,
            width: 0,
            reg_count: 0,
        },
    };

    #[inline]
    fn matches(&self, isa: &IsaInfo) -> bool {
        let defs = isa.registers.all();
        self.regs_ptr != 0
            && self.regs_ptr == defs.as_ptr() as usize
            && self.regs_len == defs.len()
            && self.arch == isa.arch
            && self.reg_space == isa.register_space.0
            && defs.get(self.xmm0.0).is_some_and(|r| {
                r.name == "XMM0" && r.offset == self.layout.base_offset && r.size == self.xmm0.1
            })
            && defs
                .get(self.xmm1.0)
                .is_some_and(|r| r.name == "XMM1" && r.offset == self.xmm1.1)
            && defs
                .get(self.zmm0.0)
                .is_some_and(|r| r.name == "ZMM0" && r.size == self.zmm0.1)
    }
}

#[derive(Clone, Copy)]
struct Gpr64Cache {
    regs_ptr: usize,
    regs_len: usize,
    reg_space: u16,
    idxs: [usize; 16],
    offsets: [u64; 16],
}

impl Gpr64Cache {
    const EMPTY: Self = Self {
        regs_ptr: 0,
        regs_len: 0,
        reg_space: u16::MAX,
        idxs: [0; 16],
        offsets: [0; 16],
    };

    #[inline]
    fn matches(&self, isa: &IsaInfo) -> bool {
        let defs = isa.registers.all();
        self.regs_ptr != 0
            && self.regs_ptr == defs.as_ptr() as usize
            && self.regs_len == defs.len()
            && self.reg_space == isa.register_space.0
            && X64_GPR_NAMES.iter().enumerate().all(|(k, &name)| {
                defs.get(self.idxs[k]).is_some_and(|r| {
                    r.name == name && r.offset == self.offsets[k] && r.size == QWORD_BYTES as u32
                })
            })
    }

    fn try_build(isa: &IsaInfo) -> Option<Self> {
        let defs = isa.registers.all();
        let (mut idxs, mut offsets) = ([0usize; 16], [0u64; 16]);
        for (k, &name) in X64_GPR_NAMES.iter().enumerate() {
            let full = isa
                .registers
                .varnode_by_name(name)
                .filter(|v| v.size == QWORD_BYTES as u32)?;
            idxs[k] = defs
                .iter()
                .position(|r| r.name == name && r.offset == full.offset && r.size == full.size)?;
            offsets[k] = full.offset;
        }
        Some(Self {
            regs_ptr: defs.as_ptr() as usize,
            regs_len: defs.len(),
            reg_space: isa.register_space.0,
            idxs,
            offsets,
        })
    }
}

thread_local! {
    static VEC_BANK_CACHE: Cell<VecBankCache> = const { Cell::new(VecBankCache::EMPTY) };
    static GPR64_CACHE: Cell<Gpr64Cache> = const { Cell::new(Gpr64Cache::EMPTY) };
}

/// Compute the vector register bank layout for `isa`, if `XMM0` is declared.
///
/// Caches only complete `XMM0`/`XMM1`/`ZMM0` layouts and re-validates all three slots directly
/// against `isa.registers.all()` on every hit so ABA pointer reuse can never return stale data.
#[inline]
pub(crate) fn vec_bank_layout(isa: &IsaInfo) -> Option<VecBankLayout> {
    if let Some(hit) = VEC_BANK_CACHE.with(|c| {
        let cur = c.get();
        cur.matches(isa).then_some(cur.layout)
    }) {
        return Some(hit);
    }
    vec_bank_layout_slow(isa)
}

#[inline(never)]
fn vec_bank_layout_slow(isa: &IsaInfo) -> Option<VecBankLayout> {
    let xmm0 = isa.registers.varnode_by_name("XMM0")?;
    let (xmm1, zmm0) = (
        isa.registers.varnode_by_name("XMM1"),
        isa.registers.varnode_by_name("ZMM0"),
    );
    let stride = xmm1.map_or(XMM_LANE_BYTES as u64, |x1| {
        x1.offset
            .saturating_sub(xmm0.offset)
            .max(XMM_LANE_BYTES as u64)
    });
    let width = zmm0
        .or_else(|| isa.registers.varnode_by_name("YMM0"))
        .map_or(u64::from(xmm0.size), |v| u64::from(v.size))
        .min(stride)
        .min(MAX_VALUE_BYTES as u64);
    let reg_count = if isa.arch == ArchId::X86_64 {
        VEX_VEC_REGS_64
    } else {
        VEX_VEC_REGS_32
    };
    let layout = VecBankLayout {
        base_offset: xmm0.offset,
        stride,
        width,
        reg_count,
    };
    let defs = isa.registers.all();
    if let (Some(x1), Some(z0)) = (xmm1, zmm0)
        && let (Some(i0), Some(i1), Some(iz)) = (
            defs.iter()
                .position(|r| r.name == "XMM0" && r.offset == xmm0.offset && r.size == xmm0.size),
            defs.iter()
                .position(|r| r.name == "XMM1" && r.offset == x1.offset),
            defs.iter()
                .position(|r| r.name == "ZMM0" && r.size == z0.size),
        )
    {
        VEC_BANK_CACHE.with(|c| {
            c.set(VecBankCache {
                regs_ptr: defs.as_ptr() as usize,
                regs_len: defs.len(),
                arch: isa.arch,
                reg_space: isa.register_space.0,
                xmm0: (i0, xmm0.size),
                xmm1: (i1, x1.offset),
                zmm0: (iz, z0.size),
                layout,
            });
        });
    }
    Some(layout)
}

/// Return the architectural vector register index (`0..reg_count`) owning `vn` when `vn` starts at
/// the low end of a vector slot in register space.
#[inline]
pub(crate) fn vec_reg_index(isa: &IsaInfo, vn: Varnode) -> Option<u64> {
    if vn.space != isa.register_space {
        return None;
    }
    let layout = vec_bank_layout(isa)?;
    let rel = vn.offset.checked_sub(layout.base_offset)?;
    if rel < layout.stride.saturating_mul(layout.reg_count) && rel.is_multiple_of(layout.stride) {
        Some(rel / layout.stride)
    } else {
        None
    }
}

/// Return the full enclosing `ZMM`/`YMM` register varnode for a vector-slot register `vn`.
#[inline]
pub(crate) fn enclosing_vec_varnode(isa: &IsaInfo, vn: Varnode) -> Option<Varnode> {
    if vn.space != isa.register_space {
        return None;
    }
    let layout = vec_bank_layout(isa)?;
    let rel = vn.offset.checked_sub(layout.base_offset)?;
    if rel >= layout.stride.saturating_mul(layout.reg_count) || !rel.is_multiple_of(layout.stride) {
        return None;
    }
    let idx = rel / layout.stride;
    Some(Varnode {
        space: isa.register_space,
        offset: layout.base_offset + idx * layout.stride,
        size: layout.width as u32,
    })
}

/// Return the upper 32-bit slice `[63:32]` when `vn` is the low 32-bit alias of an x86-64 GPR.
#[inline]
pub(crate) fn gpr32_upper_varnode(isa: &IsaInfo, vn: Varnode) -> Option<Varnode> {
    if isa.arch != ArchId::X86_64 || vn.space != isa.register_space || vn.size != DWORD_BYTES as u32
    {
        return None;
    }
    let cached = GPR64_CACHE.with(|cell| {
        let cur = cell.get();
        if cur.matches(isa) {
            Some(cur.offsets)
        } else {
            let built = Gpr64Cache::try_build(isa)?;
            cell.set(built);
            Some(built.offsets)
        }
    });
    let hit = match cached {
        Some(offsets) => offsets.contains(&vn.offset),
        None => X64_GPR_NAMES.iter().any(|gpr| {
            isa.registers
                .varnode_by_name(gpr)
                .is_some_and(|f| f.offset == vn.offset && f.size == QWORD_BYTES as u32)
        }),
    };
    hit.then_some(Varnode {
        space: vn.space,
        offset: vn.offset + DWORD_BYTES as u64,
        size: DWORD_BYTES as u32,
    })
}

/// Returns the upper register slice to zero when a Ghidra 12.2 VEX `*_avx`/`*_avx2`/`*_f16c`
/// `CALLOTHER` writes directly to an `XMM`/`YMM` register (or 32-bit GPR for `vextractps_avx`)
/// without emitting a trailing `IntZExt` to the full architectural register.
pub(crate) fn vex_zero_extend_upper_varnode(
    isa: &IsaInfo,
    name: &str,
    out_vn: Varnode,
) -> Option<Varnode> {
    if !matches!(isa.arch, ArchId::X86 | ArchId::X86_64) || out_vn.space != isa.register_space {
        return None;
    }
    if !(name.ends_with("_avx") || name.ends_with("_avx2") || name.ends_with("_f16c")) {
        return None;
    }
    if out_vn.size == XMM_LANE_BYTES as u32 || out_vn.size == YMM_LANE_BYTES as u32 {
        let full = enclosing_vec_varnode(isa, out_vn)?;
        if out_vn.size < full.size {
            return Some(Varnode {
                space: out_vn.space,
                offset: out_vn.offset + u64::from(out_vn.size),
                size: full.size - out_vn.size,
            });
        }
        return None;
    }
    if name == "vextractps_avx" {
        return gpr32_upper_varnode(isa, out_vn);
    }
    None
}

/// Dispatch an x86/x86-64 AVX, AVX2, SSE3/SSSE3/SSE4, F16C, `MXCSR`, or `XGETBV` `CALLOTHER`.
pub(crate) fn try_handle_x86_avx_userop(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    if !matches!(ctx.isa.arch, ArchId::X86 | ArchId::X86_64) {
        return Ok(None);
    }
    match name {
        "xinuse" => return eval_xinuse(name, out_len, ctx).map(Some),
        "xgetbv" => return eval_xgetbv(name, args, out_len, ctx).map(Some),
        "vldmxcsr_avx" | "ldmxcsr" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            apply_ldmxcsr(unary_src(args, DWORD_BYTES as u8).as_u64() as u32, ctx);
            return Ok(Some(UserOpOutcome::Continue(None)));
        }
        "vstmxcsr_avx" | "stmxcsr" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let raw = read_reg_u32_or_zero(ctx, "MXCSR");
            let mxcsr = if raw == 0 { DEFAULT_MXCSR } else { raw };
            return Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                u64::from(mxcsr),
                out_len,
            )))));
        }
        "ptest" | "vptest_avx" | "vptest_avx2" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(Some(eval_ptest(args, None, ctx)));
        }
        "vtestps_avx" | "vtestps_avx2" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(Some(eval_ptest(args, Some(DWORD_BYTES), ctx)));
        }
        "vtestpd_avx" | "vtestpd_avx2" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(Some(eval_ptest(args, Some(QWORD_BYTES), ctx)));
        }
        "vcvtph2ps_f16c" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(Some(UserOpOutcome::Continue(Some(eval_vcvtph2ps(
                args, out_len,
            )))));
        }
        "vcvtps2ph_f16c" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(Some(UserOpOutcome::Continue(Some(eval_vcvtps2ph(
                args, out_len, ctx,
            )))));
        }
        _ => {}
    }

    if let Some(outcome) = try_handle_avx_fp_userop(name, args, out_len, ctx) {
        return Ok(Some(outcome));
    }
    if let Some(outcome) = try_handle_avx_ext_userop(name, args, out_len, ctx)? {
        return Ok(Some(outcome));
    }

    let result = if let Some(stem) = avx_stem(name) {
        dispatch_avx(stem, args, out_len)
    } else {
        dispatch_legacy_sse(name, args, out_len)
    };
    if let Some(val) = result {
        ctx.fidelity.record(name, ExecutionFidelity::Architectural);
        return Ok(Some(UserOpOutcome::Continue(Some(val))));
    }
    Ok(None)
}

fn avx_stem(name: &str) -> Option<&str> {
    if !name.starts_with('v') {
        return None;
    }
    name.strip_suffix("_avx2")
        .or_else(|| name.strip_suffix("_avx"))
}

fn dispatch_avx(stem: &str, args: &[Value], out_len: u8) -> Option<Value> {
    let v = match stem {
        "vpunpcklbw" => eval_unpck_inlane(args, BYTE_BYTES, false, out_len),
        "vpunpcklwd" => eval_unpck_inlane(args, WORD_BYTES, false, out_len),
        "vpunpckldq" | "vunpcklps" => eval_unpck_inlane(args, DWORD_BYTES, false, out_len),
        "vpunpcklqdq" | "vunpcklpd" => eval_unpck_inlane(args, QWORD_BYTES, false, out_len),
        "vpunpckhbw" => eval_unpck_inlane(args, BYTE_BYTES, true, out_len),
        "vpunpckhwd" => eval_unpck_inlane(args, WORD_BYTES, true, out_len),
        "vpunpckhdq" | "vunpckhps" => eval_unpck_inlane(args, DWORD_BYTES, true, out_len),
        "vpunpckhqdq" | "vunpckhpd" => eval_unpck_inlane(args, QWORD_BYTES, true, out_len),
        "vpaddb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::Add, out_len),
        "vpaddw" => eval_int_binop(args, WORD_BYTES, IntBinOp::Add, out_len),
        "vpaddd" => eval_int_binop(args, DWORD_BYTES, IntBinOp::Add, out_len),
        "vpaddq" => eval_int_binop(args, QWORD_BYTES, IntBinOp::Add, out_len),
        "vpsubb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::Sub, out_len),
        "vpsubw" => eval_int_binop(args, WORD_BYTES, IntBinOp::Sub, out_len),
        "vpsubd" => eval_int_binop(args, DWORD_BYTES, IntBinOp::Sub, out_len),
        "vpsubq" => eval_int_binop(args, QWORD_BYTES, IntBinOp::Sub, out_len),
        "vpand" | "vandps" | "vandpd" => eval_bitwise(args, BitOp::And, out_len),
        "vpandn" | "vandnps" | "vandnpd" => eval_bitwise(args, BitOp::AndNot, out_len),
        "vpor" | "vorps" | "vorpd" => eval_bitwise(args, BitOp::Or, out_len),
        "vpxor" | "vxorps" | "vxorpd" => eval_bitwise(args, BitOp::Xor, out_len),
        "vpmullw" => eval_int_binop(args, WORD_BYTES, IntBinOp::MulLo, out_len),
        "vpmulhw" => eval_int_binop(args, WORD_BYTES, IntBinOp::MulHiS, out_len),
        "vpmaddwd" => eval_pmaddwd(args, out_len),
        "vpcmpeqb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::CmpEq, out_len),
        "vpcmpeqw" => eval_int_binop(args, WORD_BYTES, IntBinOp::CmpEq, out_len),
        "vpcmpeqd" => eval_int_binop(args, DWORD_BYTES, IntBinOp::CmpEq, out_len),
        "vpmovmskb" => eval_movmsk(args, BYTE_BYTES, out_len),
        "vmovmskps" => eval_movmsk(args, DWORD_BYTES, out_len),
        "vmovmskpd" => eval_movmsk(args, QWORD_BYTES, out_len),
        "vpsllw" => eval_pshift(args, WORD_BYTES, ShiftKind::Shl, out_len),
        "vpslld" => eval_pshift(args, DWORD_BYTES, ShiftKind::Shl, out_len),
        "vpsllq" => eval_pshift(args, QWORD_BYTES, ShiftKind::Shl, out_len),
        "vpsrlw" => eval_pshift(args, WORD_BYTES, ShiftKind::Lshr, out_len),
        "vpsrld" => eval_pshift(args, DWORD_BYTES, ShiftKind::Lshr, out_len),
        "vpsrlq" => eval_pshift(args, QWORD_BYTES, ShiftKind::Lshr, out_len),
        "vpsraw" => eval_pshift(args, WORD_BYTES, ShiftKind::Ashr, out_len),
        "vpsrad" => eval_pshift(args, DWORD_BYTES, ShiftKind::Ashr, out_len),
        "vpslldq" => eval_pbyte_shift_inlane(args, true, out_len),
        "vpsrldq" => eval_pbyte_shift_inlane(args, false, out_len),
        "vpsllvd" => eval_pvar_shift(args, DWORD_BYTES, ShiftKind::Shl, out_len),
        "vpsllvq" => eval_pvar_shift(args, QWORD_BYTES, ShiftKind::Shl, out_len),
        "vpsrlvd" => eval_pvar_shift(args, DWORD_BYTES, ShiftKind::Lshr, out_len),
        "vpsrlvq" => eval_pvar_shift(args, QWORD_BYTES, ShiftKind::Lshr, out_len),
        "vpsravd" => eval_pvar_shift(args, DWORD_BYTES, ShiftKind::Ashr, out_len),
        "vpshufb" => eval_pshufb_inlane(args, out_len),
        "vpshufd" => eval_pshufd_inlane(args, out_len),
        "vpshuflw" => eval_pshuf_words_inlane(args, false, out_len),
        "vpshufhw" => eval_pshuf_words_inlane(args, true, out_len),
        "vshufps" => eval_vshufps(args, out_len),
        "vshufpd" => eval_vshufpd(args, out_len),
        "vpblendd" => eval_blend_imm(args, DWORD_BYTES, false, out_len),
        "vpacksswb" => eval_pack_inlane(args, WORD_BYTES, true, out_len),
        "vpackssdw" => eval_pack_inlane(args, DWORD_BYTES, true, out_len),
        "vperm2i128" | "vperm2f128" => eval_vperm2x128(args, out_len),
        "vpermd" | "vpermps" => eval_vpermd(args, out_len),
        "vpermq" | "vpermpd" => eval_vpermq(args, out_len),
        "vpermilps" => eval_vpermilps(args, out_len),
        "vpermilpd" => eval_vpermilpd(args, out_len),
        "vpbroadcastb" => eval_broadcast(args, BYTE_BYTES, out_len),
        "vpbroadcastw" => eval_broadcast(args, WORD_BYTES, out_len),
        "vpbroadcastd" | "vbroadcastss" => eval_broadcast(args, DWORD_BYTES, out_len),
        "vpbroadcastq" | "vbroadcastsd" => eval_broadcast(args, QWORD_BYTES, out_len),
        "vbroadcastf128" | "vbroadcasti128" => eval_broadcast(args, XMM_LANE_BYTES, out_len),
        "vpinsrb" => eval_vpinsr(args, BYTE_BYTES, out_len),
        "vpinsrw" => eval_vpinsr(args, WORD_BYTES, out_len),
        "vpinsrd" => eval_vpinsr(args, DWORD_BYTES, out_len),
        "vpinsrq" => eval_vpinsr(args, QWORD_BYTES, out_len),
        "vpextrb" => eval_vpextr(args, BYTE_BYTES, out_len),
        "vpextrw" => eval_vpextr(args, WORD_BYTES, out_len),
        "vpextrd" => eval_vpextr(args, DWORD_BYTES, out_len),
        "vpextrq" => eval_vpextr(args, QWORD_BYTES, out_len),
        "vinsertf128" | "vinserti128" => eval_vinsert128(args, out_len),
        "vextractf128" | "vextracti128" => eval_vextract128(args, out_len),
        "vmovhlps" => eval_vmovhlps(args, out_len),
        "vmovlhps" => eval_vmovlhps(args, out_len),
        "vmovhps" | "vmovhpd" => eval_vmov_half(args, true, out_len),
        "vmovlps" | "vmovlpd" => eval_vmov_half(args, false, out_len),
        "vmovshdup" => eval_vmovsdup(args, true, out_len),
        "vmovsldup" => eval_vmovsdup(args, false, out_len),
        "vmovddup" => eval_vmovddup(args, out_len),
        "vmovntdq" | "vmovntps" | "vmovntpd" => eval_passthrough(args, out_len),
        "vmaskmovps" | "vpmaskmovd" => eval_vmaskmov_load(args, DWORD_BYTES, out_len),
        "vmaskmovpd" | "vpmaskmovq" => eval_vmaskmov_load(args, QWORD_BYTES, out_len),
        _ => return dispatch_legacy_sse(stem.strip_prefix('v').unwrap_or(stem), args, out_len),
    };
    Some(v)
}

fn dispatch_legacy_sse(name: &str, args: &[Value], out_len: u8) -> Option<Value> {
    let v = match name {
        "paddsb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::AddSatS, out_len),
        "paddsw" => eval_int_binop(args, WORD_BYTES, IntBinOp::AddSatS, out_len),
        "paddusb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::AddSatU, out_len),
        "paddusw" => eval_int_binop(args, WORD_BYTES, IntBinOp::AddSatU, out_len),
        "psubsb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::SubSatS, out_len),
        "psubsw" => eval_int_binop(args, WORD_BYTES, IntBinOp::SubSatS, out_len),
        "psubusb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::SubSatU, out_len),
        "psubusw" => eval_int_binop(args, WORD_BYTES, IntBinOp::SubSatU, out_len),
        "pavgb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::AvgU, out_len),
        "pavgw" => eval_int_binop(args, WORD_BYTES, IntBinOp::AvgU, out_len),
        "pminsb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::MinS, out_len),
        "pminsw" => eval_int_binop(args, WORD_BYTES, IntBinOp::MinS, out_len),
        "pminsd" => eval_int_binop(args, DWORD_BYTES, IntBinOp::MinS, out_len),
        "pminub" => eval_int_binop(args, BYTE_BYTES, IntBinOp::MinU, out_len),
        "pminuw" => eval_int_binop(args, WORD_BYTES, IntBinOp::MinU, out_len),
        "pminud" => eval_int_binop(args, DWORD_BYTES, IntBinOp::MinU, out_len),
        "pmaxsb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::MaxS, out_len),
        "pmaxsw" => eval_int_binop(args, WORD_BYTES, IntBinOp::MaxS, out_len),
        "pmaxsd" => eval_int_binop(args, DWORD_BYTES, IntBinOp::MaxS, out_len),
        "pmaxub" => eval_int_binop(args, BYTE_BYTES, IntBinOp::MaxU, out_len),
        "pmaxuw" => eval_int_binop(args, WORD_BYTES, IntBinOp::MaxU, out_len),
        "pmaxud" => eval_int_binop(args, DWORD_BYTES, IntBinOp::MaxU, out_len),
        "pabsb" => eval_pabs(args, BYTE_BYTES, out_len),
        "pabsw" => eval_pabs(args, WORD_BYTES, out_len),
        "pabsd" => eval_pabs(args, DWORD_BYTES, out_len),
        "psignb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::Sign, out_len),
        "psignw" => eval_int_binop(args, WORD_BYTES, IntBinOp::Sign, out_len),
        "psignd" => eval_int_binop(args, DWORD_BYTES, IntBinOp::Sign, out_len),
        "pmulld" => eval_int_binop(args, DWORD_BYTES, IntBinOp::MulLo, out_len),
        "pmulhuw" => eval_int_binop(args, WORD_BYTES, IntBinOp::MulHiU, out_len),
        "pmulhrsw" => eval_int_binop(args, WORD_BYTES, IntBinOp::MulHrs, out_len),
        "pmuludq" => eval_pmuldq(args, false, out_len),
        "pmuldq" => eval_pmuldq(args, true, out_len),
        "pmaddubsw" => eval_pmaddubsw(args, out_len),
        "psadbw" => eval_psadbw(args, out_len),
        "phaddw" => eval_phadd_sub(
            binary_args(args, out_len),
            WORD_BYTES,
            HorizKind::Add,
            out_len,
        ),
        "phaddd" => eval_phadd_sub(
            binary_args(args, out_len),
            DWORD_BYTES,
            HorizKind::Add,
            out_len,
        ),
        "phaddsw" => eval_phadd_sub(
            binary_args(args, out_len),
            WORD_BYTES,
            HorizKind::AddSat,
            out_len,
        ),
        // Ghidra 12.2 `vphsub*_{avx,avx2}` emits 3 args `(dst, src1, src2)`; tolerate 2-arg too.
        "phsubw" => eval_phadd_sub(
            binary_or_dst_args(args, out_len),
            WORD_BYTES,
            HorizKind::Sub,
            out_len,
        ),
        "phsubd" => eval_phadd_sub(
            binary_or_dst_args(args, out_len),
            DWORD_BYTES,
            HorizKind::Sub,
            out_len,
        ),
        "phsubsw" => eval_phadd_sub(
            binary_or_dst_args(args, out_len),
            WORD_BYTES,
            HorizKind::SubSat,
            out_len,
        ),
        "phminposuw" => eval_phminposuw(args, out_len),
        "pcmpeqq" => eval_int_binop(args, QWORD_BYTES, IntBinOp::CmpEq, out_len),
        "pcmpgtb" => eval_int_binop(args, BYTE_BYTES, IntBinOp::CmpGtS, out_len),
        "pcmpgtw" => eval_int_binop(args, WORD_BYTES, IntBinOp::CmpGtS, out_len),
        "pcmpgtd" => eval_int_binop(args, DWORD_BYTES, IntBinOp::CmpGtS, out_len),
        "pcmpgtq" => eval_int_binop(args, QWORD_BYTES, IntBinOp::CmpGtS, out_len),
        "palignr" => eval_palignr_inlane(args, out_len),
        "pblendw" => eval_blend_imm(args, WORD_BYTES, true, out_len),
        "blendps" => eval_blend_imm(args, DWORD_BYTES, false, out_len),
        "blendpd" => eval_blend_imm(args, QWORD_BYTES, false, out_len),
        "pblendvb" => eval_blend_var(args, BYTE_BYTES, out_len),
        "blendvps" => eval_blend_var(args, DWORD_BYTES, out_len),
        "blendvpd" => eval_blend_var(args, QWORD_BYTES, out_len),
        "packuswb" => eval_pack_inlane(args, WORD_BYTES, false, out_len),
        "packusdw" => eval_pack_inlane(args, DWORD_BYTES, false, out_len),
        "pmovsxbw" => eval_pmovext(args, BYTE_BYTES, WORD_BYTES, true, out_len),
        "pmovsxbd" => eval_pmovext(args, BYTE_BYTES, DWORD_BYTES, true, out_len),
        "pmovsxbq" => eval_pmovext(args, BYTE_BYTES, QWORD_BYTES, true, out_len),
        "pmovsxwd" => eval_pmovext(args, WORD_BYTES, DWORD_BYTES, true, out_len),
        "pmovsxwq" => eval_pmovext(args, WORD_BYTES, QWORD_BYTES, true, out_len),
        "pmovsxdq" => eval_pmovext(args, DWORD_BYTES, QWORD_BYTES, true, out_len),
        "pmovzxbw" => eval_pmovext(args, BYTE_BYTES, WORD_BYTES, false, out_len),
        "pmovzxbd" => eval_pmovext(args, BYTE_BYTES, DWORD_BYTES, false, out_len),
        "pmovzxbq" => eval_pmovext(args, BYTE_BYTES, QWORD_BYTES, false, out_len),
        "pmovzxwd" => eval_pmovext(args, WORD_BYTES, DWORD_BYTES, false, out_len),
        "pmovzxwq" => eval_pmovext(args, WORD_BYTES, QWORD_BYTES, false, out_len),
        "pmovzxdq" => eval_pmovext(args, DWORD_BYTES, QWORD_BYTES, false, out_len),
        "insertps" => eval_vinsertps(args, out_len),
        "extractps" => eval_vpextr(args, DWORD_BYTES, out_len),
        "lddqu" | "movntdqa" => eval_passthrough(args, out_len),
        _ => return None,
    };
    Some(v)
}

#[inline]
pub(crate) fn arg_or_zero(args: &[Value], idx: usize, default_len: u8) -> Value {
    args.get(idx)
        .copied()
        .unwrap_or_else(|| Value::zero(default_len))
}

#[inline]
pub(crate) fn unary_src(args: &[Value], default_len: u8) -> Value {
    args.last()
        .copied()
        .unwrap_or_else(|| Value::zero(default_len))
}

#[inline]
pub(crate) fn binary_args(args: &[Value], default_len: u8) -> BinaryArgs {
    BinaryArgs {
        lhs: arg_or_zero(args, 0, default_len),
        rhs: arg_or_zero(args, 1, default_len),
    }
}

fn binary_or_dst_args(args: &[Value], default_len: u8) -> BinaryArgs {
    if args.len() >= 3 {
        BinaryArgs {
            lhs: args[1],
            rhs: args[2],
        }
    } else {
        binary_args(args, default_len)
    }
}

#[inline]
pub(crate) fn ternary_imm_args(args: &[Value], default_len: u8) -> TernaryImmArgs {
    TernaryImmArgs {
        lhs: arg_or_zero(args, 0, default_len),
        rhs: arg_or_zero(args, 1, default_len),
        imm: args.get(2).map_or(0, |v| v.as_u64() as u8),
    }
}

#[inline]
pub(crate) fn ternary_vec_args(args: &[Value], default_len: u8) -> TernaryVecArgs {
    TernaryVecArgs {
        src1: arg_or_zero(args, 0, default_len),
        src2: arg_or_zero(args, 1, default_len),
        mask: arg_or_zero(args, 2, default_len),
    }
}

#[inline]
pub(crate) fn lane_mask(elem: usize) -> u64 {
    let bits = (elem * 8) as u32;
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[inline]
pub(crate) fn read_lane_u64(buf: &[u8], off: usize, elem: usize) -> u64 {
    if elem == QWORD_BYTES && off + QWORD_BYTES <= buf.len() {
        let s = &buf[off..off + QWORD_BYTES];
        return u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
    }
    if elem == DWORD_BYTES && off + DWORD_BYTES <= buf.len() {
        let s = &buf[off..off + DWORD_BYTES];
        return u64::from(u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
    }
    let mut tmp = [0u8; QWORD_BYTES];
    let n = elem.min(QWORD_BYTES);
    if off < buf.len() {
        let avail = (buf.len() - off).min(n);
        tmp[..avail].copy_from_slice(&buf[off..off + avail]);
    }
    u64::from_le_bytes(tmp)
}

#[inline]
pub(crate) fn write_lane_u64(buf: &mut [u8], off: usize, elem: usize, val: u64) {
    let raw = val.to_le_bytes();
    if elem == QWORD_BYTES && off + QWORD_BYTES <= buf.len() {
        buf[off..off + QWORD_BYTES].copy_from_slice(&raw);
        return;
    }
    if elem == DWORD_BYTES && off + DWORD_BYTES <= buf.len() {
        buf[off..off + DWORD_BYTES].copy_from_slice(&raw[..DWORD_BYTES]);
        return;
    }
    let n = elem.min(QWORD_BYTES);
    if off + n <= buf.len() {
        buf[off..off + n].copy_from_slice(&raw[..n]);
    }
}

pub(crate) fn read_reg_u32_or_zero(ctx: &UserOpContext<'_>, name: &str) -> u32 {
    match ctx.cpu.get_reg(ctx.isa, name) {
        Ok(v) => v as u32,
        Err(_missing) => 0,
    }
}

pub(crate) fn set_opt_reg(ctx: &mut UserOpContext<'_>, name: &str, val: u64) {
    if ctx.isa.registers.by_name(name).is_some() {
        let _updated = ctx.cpu.set_reg(ctx.isa, name, u128::from(val));
    }
}

pub(crate) fn ensure_xcr0(ctx: &mut UserOpContext<'_>) -> u64 {
    let current = match ctx.cpu.get_reg(ctx.isa, "XCR0") {
        Ok(v) => v as u64,
        Err(_missing) => 0,
    };
    if current == 0 {
        set_opt_reg(ctx, "XCR0", DEFAULT_XCR0);
        DEFAULT_XCR0
    } else {
        current
    }
}

fn eval_xinuse(
    name: &str,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let ecx = read_reg_u32_or_zero(ctx, "ECX");
    if ecx > MAX_XGETBV_INDEX {
        return Err(EmuExit::HostTrap(format!(
            "XGETBV invalid XCR index {ecx} at {}",
            ctx.addr
        )));
    }
    let xcr0 = ensure_xcr0(ctx);
    // Clear upper 32 bits of RAX/RDX before SLEIGH writes `EAX`/`EDX` subpieces on x86-64.
    if ctx.isa.arch == ArchId::X86_64 {
        set_opt_reg(ctx, "RAX", 0);
        set_opt_reg(ctx, "RDX", 0);
    }
    ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    Ok(UserOpOutcome::Continue(Some(Value::from_u64(
        xcr0, out_len,
    ))))
}

fn eval_xgetbv(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let ecx = args
        .first()
        .map_or_else(|| read_reg_u32_or_zero(ctx, "ECX"), |v| v.as_u64() as u32);
    if ecx > MAX_XGETBV_INDEX {
        return Err(EmuExit::HostTrap(format!(
            "XGETBV invalid XCR index {ecx} at {}",
            ctx.addr
        )));
    }
    let xcr0 = ensure_xcr0(ctx);
    ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    Ok(UserOpOutcome::Continue(Some(Value::from_u64(
        xcr0, out_len,
    ))))
}

fn apply_ldmxcsr(val: u32, ctx: &mut UserOpContext<'_>) {
    set_opt_reg(ctx, "MXCSR", u64::from(val));
    sync_mxcsr_to_fp(val, ctx.cpu);
}

/// Synchronize `MXCSR` control fields (`DAZ`, `FTZ`, rounding control) into `cpu.fp`.
pub(crate) fn sync_mxcsr_to_fp(val: u32, cpu: &mut CpuState) {
    cpu.fp.daz = (val & MXCSR_DAZ_BIT) != 0;
    cpu.fp.ftz = (val & MXCSR_FTZ_BIT) != 0;
    cpu.fp.rounding_mode = match (val >> MXCSR_RC_SHIFT) & MXCSR_RC_MASK {
        1 => RoundingMode::TowardNegative,
        2 => RoundingMode::TowardPositive,
        3 => RoundingMode::TowardZero,
        _ => RoundingMode::NearestTiesToEven,
    };
}

fn eval_ptest(
    args: &[Value],
    sign_elem: Option<usize>,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    let pair = binary_args(args, XMM_LANE_BYTES as u8);
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let total = lb.len().min(rb.len()).min(MAX_VALUE_BYTES);
    let mut and_nz = false;
    let mut andn_nz = false;
    match sign_elem {
        None => {
            for i in 0..total {
                if (lb[i] & rb[i]) != 0 {
                    and_nz = true;
                }
                if (!lb[i] & rb[i]) != 0 {
                    andn_nz = true;
                }
            }
        }
        Some(elem) => {
            for i in 0..(total / elem) {
                let off = i * elem + elem - 1;
                let sa = (lb[off] & MSB_U8) != 0;
                let sb = (rb[off] & MSB_U8) != 0;
                and_nz |= sa && sb;
                andn_nz |= !sa && sb;
            }
        }
    }
    set_opt_reg(ctx, "ZF", u64::from(!and_nz));
    set_opt_reg(ctx, "CF", u64::from(!andn_nz));
    set_opt_reg(ctx, "AF", 0);
    set_opt_reg(ctx, "OF", 0);
    set_opt_reg(ctx, "PF", 0);
    set_opt_reg(ctx, "SF", 0);
    UserOpOutcome::Continue(None)
}

fn read_src1_xmm(io: &mut dyn AvxOpIo, s1: Varnode) -> Result<Value, EmuExit> {
    io.read_vn(Varnode {
        space: io.isa().register_space,
        offset: s1.offset,
        size: XMM_LANE_BYTES as u32,
    })
}

fn write_zmm_scalar(
    io: &mut dyn AvxOpIo,
    zmm_dst: Varnode,
    src1_xmm: Value,
    elem: usize,
    low: u64,
) -> Result<(), EmuExit> {
    let mut xmm = src1_xmm.zext(XMM_LANE_BYTES as u8);
    write_lane_u64(xmm.as_le_bytes_mut(), 0, elem, low);
    let full = enclosing_vec_varnode(io.isa(), zmm_dst).unwrap_or(zmm_dst);
    let len = validate_width(full.size as usize)
        .map_err(|e| EmuExit::HostTrap(format!("{}: {e}", io.addr())))?;
    io.write_vn(full, &xmm.zext(len))
}

/// Fix Ghidra 12.2 `VSQRT{SS,SD}` swapped source operands (`x86-64.sla` reads `SRC1` instead of `SRC2`).
pub(crate) fn try_exec_vsqrt_scalar(
    dec: &DecodedInst,
    i: usize,
    inst: &PcodeInst,
    io: &mut dyn AvxOpIo,
) -> Result<Option<usize>, EmuExit> {
    let isa = io.isa();
    let Some(&s1) = inst.inputs.first() else {
        return Ok(None);
    };
    let Some(prev) = i.checked_sub(1).and_then(|k| dec.ops.get(k)) else {
        return Ok(None);
    };
    let Some(copy_vn) = prev.output else {
        return Ok(None);
    };
    let Some(zext) = dec.ops.get(i + 2) else {
        return Ok(None);
    };
    let Some(zmm) = zext.output else {
        return Ok(None);
    };
    if vec_reg_index(isa, s1).is_none()
        || prev.op != PcodeOp::Copy
        || copy_vn.space != isa.unique_space
        || copy_vn.size != XMM_LANE_BYTES as u32
        || zext.op != PcodeOp::IntZExt
        || zmm.space != isa.register_space
    {
        return Ok(None);
    }
    let src1_xmm = read_src1_xmm(io, s1)?;
    let s2_vn = Varnode {
        space: copy_vn.space,
        offset: copy_vn.offset,
        size: s1.size,
    };
    let res = eval_sqrt_lane(io.read_vn(s2_vn)?.as_u64(), s1.size as u8, io.fp_mut());
    write_zmm_scalar(io, zmm, src1_xmm, s1.size as usize, res)?;
    Ok(Some(dec.ops.len()))
}

/// Fix Ghidra 12.2 scalar `V{ADD,SUB,MUL}{SS,SD}` zeroing `XMM_dst[127:32/64]` instead of copying `SRC1`.
pub(crate) fn try_exec_scalar_vex(
    dec: &DecodedInst,
    i: usize,
    inst: &PcodeInst,
    io: &mut dyn AvxOpIo,
) -> Result<Option<usize>, EmuExit> {
    let isa = io.isa();
    let Some(&s1) = inst.inputs.first() else {
        return Ok(None);
    };
    let Some(&s2) = inst.inputs.get(1) else {
        return Ok(None);
    };
    let Some(tmp) = inst.output else {
        return Ok(None);
    };
    let Some(zext) = dec.ops.get(i + 1) else {
        return Ok(None);
    };
    let Some(zmm) = zext.output else {
        return Ok(None);
    };
    if vec_reg_index(isa, s1).is_none()
        || tmp.space != isa.unique_space
        || zext.op != PcodeOp::IntZExt
        || zext.inputs.first() != Some(&tmp)
        || zmm.space != isa.register_space
    {
        return Ok(None);
    }
    let elem = s1.size as usize;
    let w = if elem == DWORD_BYTES {
        FpWidth::F32
    } else {
        FpWidth::F64
    };
    let src1_xmm = read_src1_xmm(io, s1)?;
    let a = read_lane_u64(src1_xmm.as_le_bytes(), 0, elem);
    let b = io.read_vn(s2)?.as_u64();
    let res = eval_scalar_pcode_bin(inst.op, a, b, w, io.fp_mut());
    write_zmm_scalar(io, zmm, src1_xmm, elem, res)?;
    Ok(Some(dec.ops.len()))
}

/// Fix Ghidra 12.2 `VCVTSD2SI r64` (missing `FloatTrunc`), `VCVT*2SI r32` upper-32 zeroing,
/// and Intel indefinite integer sentinel (`0x8000_0000` / `0x8000_0000_0000_0000`) on overflow.
pub(crate) fn try_exec_cvt_int(
    dec: &DecodedInst,
    i: usize,
    inst: &PcodeInst,
    truncate: bool,
    io: &mut dyn AvxOpIo,
) -> Result<Option<usize>, EmuExit> {
    let Some(out) = inst.output else {
        return Ok(None);
    };
    let Some(&src_vn) = inst.inputs.first() else {
        return Ok(None);
    };
    let sb = src_vn.size as usize;
    let db = out.size as usize;
    let is_last = i + 1 == dec.ops.len();
    if inst.op == PcodeOp::FloatRound
        && (!is_last || out.space != io.isa().register_space || sb != QWORD_BYTES)
    {
        return Ok(None);
    }
    if (sb != DWORD_BYTES && sb != QWORD_BYTES) || (db != DWORD_BYTES && db != QWORD_BYTES) {
        return Ok(None);
    }
    let src = io.read_vn(src_vn)?.as_u64();
    let sw = if sb == DWORD_BYTES {
        FpWidth::F32
    } else {
        FpWidth::F64
    };
    let res = cvt_fp_to_sint_bits(src, sw, db, truncate, io.fp_mut());
    io.write_vn(out, &Value::from_u64(res, db as u8))?;
    if is_last && let Some(hi) = gpr32_upper_varnode(io.isa(), out) {
        io.write_vn(hi, &Value::zero(DWORD_BYTES as u8))?;
    }
    Ok(Some(i + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gndli_core::{AddressSpaceId, Endianness};
    use gndli_sleigh::{ContextState, RegisterDef, RegisterMap};

    fn mk_isa(defs: Vec<RegisterDef>) -> IsaInfo {
        let reg_sp = AddressSpaceId(1);
        IsaInfo {
            language_id: "x86:LE:64:syn".to_string(),
            arch: ArchId::X86_64,
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: Vec::new(),
            default_space: AddressSpaceId(0),
            const_space: AddressSpaceId(2),
            register_space: reg_sp,
            unique_space: AddressSpaceId(3),
            registers: RegisterMap::new(reg_sp, defs),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: None,
            stack_pointer: None,
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 15,
            unique_base: 0,
            unique_mask: 0,
        }
    }

    fn rd(name: &str, offset: u64, size: u32) -> RegisterDef {
        RegisterDef {
            name: name.to_string(),
            offset,
            size,
        }
    }

    #[test]
    fn avx_isa_cache_aba_pointer_reuse_is_sound() {
        let sp = AddressSpaceId(1);
        let vn4 = |offset| Varnode {
            space: sp,
            offset,
            size: 4,
        };
        let chk = |defs: &[(&str, u64, u32)], exp: Option<(u64, u64, u64)>| {
            let isa = mk_isa(defs.iter().map(|&(n, o, s)| rd(n, o, s)).collect());
            assert_eq!(
                vec_bank_layout(&isa).map(|l| (l.base_offset, l.stride, l.width)),
                exp
            );
        };
        chk(&[("R0", 0, 8), ("R1", 8, 8), ("R2", 16, 8)], None);
        chk(
            &[
                ("XMM0", 0x1000, 16),
                ("ZMM0", 0x1000, 32),
                ("XMM1", 0x1020, 16),
            ],
            Some((0x1000, 32, 32)),
        );
        chk(
            &[
                ("XMM0", 0x1000, 16),
                ("ZMM0", 0x1000, 64),
                ("XMM1", 0x1040, 16),
            ],
            Some((0x1000, 64, 64)),
        );
        chk(
            &[
                ("XMM0", 0x1000, 16),
                ("YMM0", 0x1000, 32),
                ("XMM1", 0x1040, 16),
            ],
            Some((0x1000, 64, 32)),
        );
        let mk_g = |base: u64, n: usize| {
            let mut v: Vec<_> = X64_GPR_NAMES
                .iter()
                .take(n)
                .enumerate()
                .map(|(i, &s)| rd(s, base + (i as u64) * 8, 8))
                .collect();
            v.extend([
                rd("XMM0", 0x1000, 16),
                rd("ZMM0", 0x1000, 64),
                rd("XMM1", 0x1040, 16),
            ]);
            mk_isa(v)
        };
        let g1 = mk_g(0x00, 16);
        assert_eq!(
            (
                gpr32_upper_varnode(&g1, vn4(0x00)),
                gpr32_upper_varnode(&g1, vn4(0x200))
            ),
            (Some(vn4(4)), None)
        );
        drop(g1);
        let g2 = mk_g(0x200, 16);
        assert_eq!(
            (
                gpr32_upper_varnode(&g2, vn4(0x00)),
                gpr32_upper_varnode(&g2, vn4(0x200))
            ),
            (None, Some(vn4(0x204)))
        );
        drop(g2);
        let gp = mk_g(0x300, 4);
        assert_eq!(gpr32_upper_varnode(&gp, vn4(0x300)), Some(vn4(0x304)));
    }
}
