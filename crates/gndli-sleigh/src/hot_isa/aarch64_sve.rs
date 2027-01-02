// SPDX-License-Identifier: MIT OR Apache-2.0
//! Always-on AArch64 SVE, SVE2, and SME pre-decoder emitting a single
//! `CALLOTHER aarch64_sve_exec(raw_word)` P-Code op with zero collisions against base A64/NEON/FP.

#![forbid(unsafe_code)]

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};

use crate::context::ContextState;
use crate::hot_isa::const_vn;
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

/// Registered SLEIGH `CALLOTHER` user-op name for AArch64 SVE / SVE2 / SME execution.
pub(crate) const SVE_USER_OP_NAME: &str = "aarch64_sve_exec";

const A64_ADDR_BITS: u32 = 64;
const INSN_LEN: u8 = 4;
const USEROP_ID_SIZE: u32 = 4;
const WORD_SIZE: u32 = 4;

/// Ensures [`SVE_USER_OP_NAME`] is registered on little-endian 64-bit AArch64 ISAs.
pub(crate) fn register_user_op(
    arch: ArchId,
    endian: Endianness,
    addr_bits: u32,
    user_ops: &mut Vec<String>,
) {
    if arch == ArchId::Aarch64
        && endian == Endianness::Little
        && addr_bits == A64_ADDR_BITS
        && !user_ops.iter().any(|name| name == SVE_USER_OP_NAME)
    {
        user_ops.push(SVE_USER_OP_NAME.to_string());
    }
}

/// Looks up the [`UserOpId`] of [`SVE_USER_OP_NAME`] inside `user_ops`.
pub(crate) fn find_user_op(user_ops: &[String]) -> Option<UserOpId> {
    let idx = user_ops.iter().position(|name| name == SVE_USER_OP_NAME)?;
    match u32::try_from(idx) {
        Ok(id) => Some(UserOpId(id)),
        Err(_overflow) => None,
    }
}

/// Pre-resolved AArch64 SVE / SVE2 / SME pre-decoder table.
#[derive(Clone, Debug)]
pub(crate) struct Aarch64SveTable {
    expected_ctx: ContextState,
    const_sp: AddressSpaceId,
    sve_op: UserOpId,
}

impl Aarch64SveTable {
    /// Builds an [`Aarch64SveTable`] for a 64-bit little-endian AArch64 ISA.
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        let ctx = info.default_context;
        if ctx.apply_noflow_clear(info.noflow_mask, info.default_context) != ctx {
            return None;
        }
        let sve_op = find_user_op(&info.user_ops)?;
        Some(Self {
            expected_ctx: ctx,
            const_sp: info.const_space,
            sve_op,
        })
    }

    /// Attempts to decode one AArch64 SVE, SVE2, or SME 32-bit instruction.
    #[inline]
    pub(crate) fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        if ctx != self.expected_ctx || bytes.len() < 4 {
            return None;
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let mnem = classify_sve_sme(word)?;
        let op = PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs: vec![
                const_vn(self.const_sp, u64::from(self.sve_op.0), USEROP_ID_SIZE),
                const_vn(self.const_sp, u64::from(word), WORD_SIZE),
            ],
            target_space: None,
            user_op: Some(self.sve_op),
        };
        let (mnemonic, operands_text) = if exec_only {
            (String::new(), String::new())
        } else {
            (mnem.to_string(), format!("{word:#010x}"))
        };
        Some(DecodedInst {
            addr,
            len: INSN_LEN,
            mnemonic,
            operands_text,
            ops: vec![op],
            delay_slot_bytes: 0,
            next_context: self.expected_ctx,
            context_commits: Vec::new(),
        })
    }
}

/// Returns the canonical mnemonic family if `word` is a supported SVE, SVE2, or SME encoding.
///
/// Strictly disjoint from base AArch64, NEON, FP, and MTE2:
/// - SVE/SVE2 exclusively occupies A64 `op0 = 0b0010` (`(word & 0x1e00_0000) == 0x0400_0000`).
/// - SME `FMOPA`/`FMOPS`/`ZERO`/`MOVA`/`LD1`/`ST1` ZA occupy `op0 = 0b0000` with bit 31 = 1.
/// - `SMSTART`/`SMSTOP` occupy `0xd503_4{2..7}7f` (`CRn=4, op2=3`, `CRm in 2..=7`).
/// - `MRS`/`MSR SVCR` occupy `0xd5{3,1}b_424*` (`key = 0xda12`).
#[inline]
fn classify_sve_sme(word: u32) -> Option<&'static str> {
    // 1. SME PSTATE SMSTART / SMSTOP (`MSR SVCR{SM,ZA,SMZA}, #imm1`).
    if (word & 0xffff_f8ff) == 0xd503_407f {
        let crm = (word >> 8) & 7;
        if crm >= 2 {
            return Some(if (crm & 1) != 0 { "smstart" } else { "smstop" });
        }
        return None;
    }
    // 2. MRS / MSR SVCR (`op0=3, op1=3, CRn=4, CRm=2, op2=2`).
    if (word & 0xffdf_ffe0) == 0xd51b_4240 {
        return Some(if ((word >> 21) & 1) != 0 {
            "mrs"
        } else {
            "msr"
        });
    }
    // 3. SME outer products, ZERO {za}, MOVA tile<->Z, LD1/ST1 ZA slices.
    if (word & 0x9e00_0000) == 0x8000_0000 {
        return classify_sme(word);
    }
    // 4. SVE / SVE2 exclusive encoding space (`bits [28:25] == 0b0010`).
    if (word & 0x1e00_0000) != 0x0400_0000 {
        return None;
    }
    classify_sve(word)
}

#[inline]
fn classify_sme(word: u32) -> Option<&'static str> {
    // FMOPA / FMOPS (FP32 bit22=0, FP64 bit22=1; bit4=0 FMOPA, bit4=1 FMOPS).
    if (word & 0xffa0_0008) == 0x8080_0000 {
        let is_sub = ((word >> 4) & 1) != 0;
        return Some(if is_sub { "fmops" } else { "fmopa" });
    }
    // ZERO {za} (`0xc008_0000 | imm8`).
    if (word & 0xffff_ff00) == 0xc008_0000 {
        return Some("zero");
    }
    // MOVA tile <-> vector (`bits [31:24] == 0xc0`, bits [21:18] == 0, bit 16 == 0).
    if (word & 0xff3d_0000) == 0xc000_0000 {
        return Some("mova");
    }
    // LD1{B,H,W,D} / ST1{B,H,W,D} ZA tile slice (`bits [31:24] == 0xe0`, bit 4 == 0).
    if (word & 0xff00_0010) == 0xe000_0000 {
        let is_store = ((word >> 21) & 1) != 0;
        let msz = (word >> 22) & 3;
        return Some(match (is_store, msz) {
            (false, 0) => "ld1b",
            (false, 1) => "ld1h",
            (false, 2) => "ld1w",
            (false, _) => "ld1d",
            (true, 0) => "st1b",
            (true, 1) => "st1h",
            (true, 2) => "st1w",
            (true, _) => "st1d",
        });
    }
    None
}

#[inline]
fn classify_sve(word: u32) -> Option<&'static str> {
    let top8 = word >> 24;
    match top8 {
        0x04 => classify_sve_04(word),
        0x05 => classify_sve_05(word),
        0x24 => classify_sve_24(word),
        0x25 => classify_sve_25(word),
        0x44 => classify_sve_44(word),
        0x45 => classify_sve_45(word),
        0x65 => classify_sve_65(word),
        0x85 => classify_sve_85(word),
        0xa4 | 0xa5 => classify_sve_load(word),
        0xe4 | 0xe5 => classify_sve_store(word),
        _ => None,
    }
}

#[inline]
fn classify_sve_04(word: u32) -> Option<&'static str> {
    // Unpredicated integer ADD/SUB (`0x0420_0000`..`0x04ff_07ff`, bits [15:10] = 0000xx).
    if (word & 0xff20_fc00) == 0x0420_0000 {
        return Some("add");
    }
    if (word & 0xff20_fc00) == 0x0420_0400 {
        return Some("sub");
    }
    // Unpredicated integer MUL (`0x0420_6000`).
    if (word & 0xff20_fc00) == 0x0420_6000 {
        return Some("mul");
    }
    // Unpredicated bitwise AND/ORR/EOR/BIC (`bits [23:22]` = op, `bit 21` = 1, `bits [15:10] = 001100`).
    if (word & 0xff20_fc00) == 0x0420_3000 {
        return Some("logic");
    }
    // SVE2 EOR3 (`0x0420_3800`), BCAX (`0x0460_3800`), XAR (`0x0420_3400`).
    if (word & 0xffe0_fc00) == 0x0420_3800 {
        return Some("eor3");
    }
    if (word & 0xffe0_fc00) == 0x0460_3800 {
        return Some("bcax");
    }
    if (word & 0xff20_fc00) == 0x0420_3400 {
        return Some("xar");
    }
    // INDEX (`0x0420_4000`..`0x04ff_4fff`, bits [15:12] = 0100).
    if (word & 0xff20_f000) == 0x0420_4000 {
        return Some("index");
    }
    // ADDVL / ADDPL / RDVL / RDSVL (`bits [23:21] = 001/011/101`, bits [15:11] = 01010/01011).
    if (word & 0xffa0_f800) == 0x0420_5000 || (word & 0xffe0_f000) == 0x04a0_5000 {
        return Some("addvl");
    }
    // CNT{B,H,W,D} (bit 20=0, bit 10=0) / INC{B,H,W,D} / DEC{B,H,W,D} (bit 20=1), bit 11=0.
    if (word & 0xff20_f800) == 0x0420_e000 && (((word >> 20) & 1) != 0 || ((word >> 10) & 1) == 0) {
        return Some("cnt");
    }
    // MOVPRFX unpredicated (`0x0420_bc00`) & predicated (`0x0410_2000`/`0x0411_2000`).
    if (word & 0xffff_fc00) == 0x0420_bc00 || (word & 0xff3e_e000) == 0x0410_2000 {
        return Some("movprfx");
    }
    // Predicated integer ALU / MUL / logic / variable shifts (`0x0400_0000`..`0x041f_ffff`,
    // `0x0410_8000`..`0x04df_9fff`, MLA/MLS/MAD `0x0400_4000`/`0x0400_6000`/`0x0400_c000`).
    if (word & 0xff20_e000) == 0x0400_0000
        || (word & 0xff20_c000) == 0x0400_4000
        || (word & 0xff20_c000) == 0x0400_c000
        || (word & 0xff20_e000) == 0x0400_8000
    {
        return Some("sve_alu");
    }
    // Predicated & unpredicated immediate shifts (`0x0400_8000`..`0x04ff_9fff`,
    // `0x0420_9000`..`0x04ff_9fff`).
    if (word & 0xff00_e000) == 0x0400_8000 || (word & 0xff00_f000) == 0x0400_9000 {
        return Some("sve_shift");
    }
    // Integer reductions (`saddv`/`uaddv`/`smaxv`/`sminv`/`umaxv`/`uminv`: `0x0400_2000`).
    if (word & 0xff30_e000) == 0x0400_2000 {
        return Some("sve_red");
    }
    None
}

#[inline]
fn classify_sve_05(word: u32) -> Option<&'static str> {
    // DUP (general register: `0x0520_3800`, indexed element: `0x0520_2000`).
    if (word & 0xff3f_fc00) == 0x0520_3800 || (word & 0xff20_fc00) == 0x0520_2000 {
        return Some("dup");
    }
    // SEL (`0x0520_c000`).
    if (word & 0xff20_c000) == 0x0520_c000 {
        return Some("sel");
    }
    None
}

#[inline]
fn classify_sve_24(word: u32) -> Option<&'static str> {
    // Vector integer compares (`bit 21 = 0`, `bits [15:13] in {0, 4, 5}`, excluding wide-element)
    // and unsigned immediate compares (`bit 21 = 1`).
    if (word & 0xff20_0000) == 0x2420_0000 {
        return Some("cmp");
    }
    if (word & 0xff20_4000) == 0x2400_0000 && matches!((word >> 13) & 7, 0 | 4 | 5) {
        return Some("cmp");
    }
    None
}

#[inline]
fn classify_sve_25(word: u32) -> Option<&'static str> {
    // PTRUE / PTRUES (`0x2518_e000`, bit 16 = S).
    if (word & 0xff3e_fc10) == 0x2518_e000 {
        return Some("ptrue");
    }
    // PFALSE (`0x2518_e400`).
    if (word & 0xffff_fff0) == 0x2518_e400 {
        return Some("pfalse");
    }
    // WHILELT / WHILELE / WHILELO / WHILELS (`0x2520_0400`..`0x25ff_1fff`, bits [15:13]=0, bit 10=1).
    if (word & 0xff20_e400) == 0x2520_0400 {
        return Some("while");
    }
    // DUP immediate (`0x2538_c000`).
    if (word & 0xff3f_e000) == 0x2538_c000 {
        return Some("dup");
    }
    // ADD / SUB immediate (`0x2520_c000` / `0x2521_c000`).
    if (word & 0xff3e_c000) == 0x2520_c000 {
        return Some("add_imm");
    }
    // Predicate logical ops (`0x2500_4000`, bits [15:14]=01: and/bic/eor/sel/orr/orn/nor/nand).
    if (word & 0xff30_c000) == 0x2500_4000 {
        return Some("pred_op");
    }
    // CNTP (`0x2520_8000`).
    if (word & 0xff3f_fc00) == 0x2520_8000 {
        return Some("cntp");
    }
    // RDFFR unpred (`0x2519_f000`), RDFFR pred (`0x2518_f000`), RDFFRS pred (`0x2558_f000`),
    // SETFFR (`0x252c_9000`), WRFFR (`0x2528_9000`).
    if ((word & 0xffbe_fc10) == 0x2518_f000 && (((word >> 22) & 1) == 0 || ((word >> 16) & 1) == 0))
        || word == 0x252c_9000
        || (word & 0xffff_fe1f) == 0x2528_9000
    {
        return Some("ffr");
    }
    // Immediate compares (`cmpeq`/`cmpne`/`cmplt`/`cmple`/`cmpgt`/`cmpge`/`cmplo`/`cmpls`/`cmphi`/`cmphs`).
    if (word & 0xff20_0000) == 0x2500_0000 {
        return Some("cmp_imm");
    }
    None
}

#[inline]
fn classify_sve_44(word: u32) -> Option<&'static str> {
    // SDOT / UDOT (vector: `0x4480_0000` / `0x4480_0400`, size in {2, 3}).
    if (word & 0xffa0_f800) == 0x4480_0000 {
        let is_u = ((word >> 10) & 1) != 0;
        return Some(if is_u { "udot" } else { "sdot" });
    }
    None
}

#[inline]
fn classify_sve_45(word: u32) -> Option<&'static str> {
    // SVE2 HISTCNT (`0x45a0_c000` for .s, `0x45e0_c000` for .d).
    if (word & 0xffa0_e000) == 0x45a0_c000 {
        return Some("histcnt");
    }
    None
}

#[inline]
fn classify_sve_65(word: u32) -> Option<&'static str> {
    // Unpredicated FP arithmetic (`fadd`/`fsub`/`fmul`: `0x6500_0000`, bits [15:13] == 0).
    if (word & 0xff20_e000) == 0x6500_0000 {
        return Some("fop");
    }
    // Predicated FP arithmetic (`fadd`/`fsub`/`fsubr`/`fmul`/`fdiv`/`fdivr`/`fmin`/`fmax`/`fminnm`/`fmaxnm`: `0x6500_8000`).
    if (word & 0xff20_e000) == 0x6500_8000 {
        return Some("fop_p");
    }
    // FP multiply-add (`fmla`/`fmls`/`fnmla`/`fnmls`/`fmad`/`fmsb`/`fnmad`/`fnmsb`: `0x6520_0000`..`0x65ff_ffff`).
    if (word & 0xff20_0000) == 0x6520_0000 {
        return Some("fmla");
    }
    // FP reductions (`faddv`/`fmaxv`/`fminv`/`fmaxnmv`/`fminnmv`: `0x6500_2000`).
    if (word & 0xff30_e000) == 0x6500_2000 {
        return Some("fred");
    }
    None
}

#[inline]
fn classify_sve_85(word: u32) -> Option<&'static str> {
    // LDR Zt/Pt `[Xn, #imm]` (`0x8580_4000` / `0x8580_0000`).
    if (word & 0xffc0_a000) == 0x8580_0000 {
        return Some("ldr");
    }
    None
}

#[inline]
fn classify_sve_load(word: u32) -> Option<&'static str> {
    // Contiguous LD1{B,H,W,D} (scalar+imm `0xa400_a000`, scalar+reg `0xa400_4000`) & LDFF1 (`0xa400_6000`).
    let sub = (word >> 13) & 7;
    if matches!(sub, 2 | 3 | 5) {
        return Some(if sub == 3 { "ldff1" } else { "ld1" });
    }
    None
}

#[inline]
fn classify_sve_store(word: u32) -> Option<&'static str> {
    // Contiguous ST1{B,H,W,D} (scalar+imm `0xe400_e000`, scalar+reg `0xe400_4000`) & STR Zt/Pt (`0xe580_0000`).
    if (word & 0xffc0_a000) == 0xe580_0000 {
        return Some("str");
    }
    let sub = (word >> 13) & 7;
    if matches!(sub, 2 | 7) {
        return Some("st1");
    }
    None
}
