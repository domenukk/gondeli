//! Clean-room ARMv7-A / Thumb-2 [`Decoder`] wrapper augmenting system instructions
//! (`MRS`/`MSR`, `SUBS PC, LR, #imm`, `MOVS PC, LR`, `RFE`, `SRS`, `CPS #mode`) with a
//! synthetic `CALLOTHER` so [`crate::Chip`] enforces architectural mode/stack banking,
//! `CPSR`/`SPSR` semantics, `TMode` transitions, and PL0 privilege checks.
//!
//! Non-system instructions (over 99.9% of execution) pass through unmodified and remain
//! fully eligible for decode caching and JIT compilation.

#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness, Varnode};
use gndli_sleigh::{
    ContextFieldDef, ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, SleighError,
    UserOpId,
};

/// Synthetic SLEIGH userop name emitted by [`Armv7SysDecoder`] for intercepted system ops.
pub(crate) const ARM_SYS_USEROP_NAME: &str = "__gndli_arm_sys";

/// Opcode tag passed as the first constant argument to [`ARM_SYS_USEROP_NAME`].
pub(crate) const ARM_SYS_KIND_MRS: u64 = 1;
/// `MSR CPSR_<mask>/SPSR_<mask>, Rn/#imm`.
pub(crate) const ARM_SYS_KIND_MSR: u64 = 2;
/// `SUBS PC, LR, #imm` or `MOVS PC, LR` exception return.
pub(crate) const ARM_SYS_KIND_EXC_RET: u64 = 3;
/// `RFEIA` / `RFEDB` (and ARM32 `RFE*`).
pub(crate) const ARM_SYS_KIND_RFE: u64 = 4;
/// `SRSIA` / `SRSDB` (and ARM32 `SRS*`).
pub(crate) const ARM_SYS_KIND_SRS: u64 = 5;
/// `CPS #mode` / `CPSIE`/`CPSID iflags, #mode` (when mode-change `M` bit is set).
pub(crate) const ARM_SYS_KIND_CPS: u64 = 6;
/// `LDM`/`STM` user-mode registers / exception return (`^` bit 22 = 1).
pub(crate) const ARM_SYS_KIND_LDM_USER: u64 = 7;
/// ARMv7 Virtualization Extension `MRS Rd, <banked_reg>` (`SPSR_hyp`, `ELR_hyp`, `SP_*`, `LR_*`).
pub(crate) const ARM_SYS_KIND_MRS_BANKED: u64 = 8;
/// ARMv7 Virtualization Extension `MSR <banked_reg>, Rn`.
pub(crate) const ARM_SYS_KIND_MSR_BANKED: u64 = 9;

/// Thin [`Decoder`] adapter intercepting ARMv7-A/Thumb-2 system state instructions.
pub struct Armv7SysDecoder {
    inner: Arc<dyn Decoder>,
    isa: IsaInfo,
    digest: [u8; 32],
    sys_uid: UserOpId,
    tmode_field: Option<ContextFieldDef>,
    ram_space: AddressSpaceId,
    const_space: AddressSpaceId,
    cy_vn: Option<Varnode>,
    zr_vn: Option<Varnode>,
    shift_carry_vn: Option<Varnode>,
}

impl Armv7SysDecoder {
    /// Wrap `inner` when its architecture is little-endian ARM32 or Thumb (matching ARMv7 LE /
    /// BE-8 little-endian instruction fetch); otherwise return `inner` unchanged.
    #[must_use]
    pub fn wrap(inner: Arc<dyn Decoder>) -> Arc<dyn Decoder> {
        let base_isa = inner.isa_info();
        if !matches!(base_isa.arch, ArchId::Arm | ArchId::Thumb)
            || base_isa.endian != Endianness::Little
        {
            return inner;
        }
        let mut isa = base_isa.clone();
        let uid = isa
            .user_ops
            .iter()
            .position(|n| n == ARM_SYS_USEROP_NAME)
            .unwrap_or_else(|| {
                let idx = isa.user_ops.len();
                isa.user_ops.push(ARM_SYS_USEROP_NAME.to_string());
                idx
            }) as u32;
        let tmode_field = isa.context_field("TMode").cloned();
        let ram_space = isa.default_space;
        let const_space = isa.const_space;
        let cy_vn = isa.registers.varnode_by_name("CY");
        let zr_vn = isa.registers.varnode_by_name("ZR");
        let shift_carry_vn = isa.registers.varnode_by_name("shift_carry");
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-armv7-sys-dec-v3\0");
        h.update(&inner.spec_digest());
        let digest = *h.finalize().as_bytes();
        Arc::new(Self {
            inner,
            isa,
            digest,
            sys_uid: UserOpId(uid),
            tmode_field,
            ram_space,
            const_space,
            cy_vn,
            zr_vn,
            shift_carry_vn,
        })
    }

    fn is_thumb(&self, ctx: ContextState) -> bool {
        self.tmode_field
            .as_ref()
            .is_some_and(|f| matches!(ctx.get(f), Ok(v) if v != 0))
    }

    fn patch_missing_shift_carry(&self, d: &mut DecodedInst) {
        let (Some(cy), Some(zr), Some(sc)) = (self.cy_vn, self.zr_vn, self.shift_carry_vn) else {
            return;
        };
        let orig_len = d.ops.len() as i64;
        let mut wrote_sc = false;
        let mut wrote_zr = false;
        for (idx, op) in d.ops.iter().enumerate() {
            if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch)
                && let Some(target) = op.inputs.first()
                && target.space == self.const_space
            {
                let rel = target.offset as i64;
                if (idx as i64).wrapping_add(rel) == orig_len {
                    // Relative intra-instruction branch targets the original end of `d.ops`.
                    return;
                }
            }
            if let Some(out) = op.output {
                if out == cy {
                    return;
                }
                if out == sc {
                    wrote_sc = true;
                } else if out == zr {
                    wrote_zr = true;
                }
            }
        }
        if wrote_sc && wrote_zr {
            d.ops.push(PcodeInst {
                op: PcodeOp::Copy,
                output: Some(cy),
                inputs: vec![sc],
                target_space: None,
                user_op: None,
            });
        }
    }

    fn rewrite_with_callother(&self, d: &mut DecodedInst, kind: u64, word: u32, is_thumb: bool) {
        let next_off = d.addr.offset.wrapping_add(u64::from(d.len));
        // Keep any leading conditional skip (`CBranch` targeting `inst_next`) produced by
        // ARM condition codes or Thumb `IT` blocks, plus the flag/temp ops feeding it.
        let keep = d
            .ops
            .iter()
            .position(|op| {
                op.op == PcodeOp::CBranch
                    && op
                        .inputs
                        .first()
                        .is_some_and(|v| v.space == self.ram_space && v.offset == next_off)
            })
            .map_or(0, |idx| idx + 1);
        d.ops.truncate(keep);
        let c = |val: u64, size: u32| Varnode {
            space: self.const_space,
            offset: val,
            size,
        };
        d.ops.push(PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs: vec![
                c(u64::from(self.sys_uid.0), 4),
                c(kind, 4),
                c(u64::from(word), 4),
                c(u64::from(is_thumb), 4),
            ],
            target_space: None,
            user_op: Some(self.sys_uid),
        });
    }
}

impl Decoder for Armv7SysDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let thumb = self.is_thumb(ctx);
        let mut d = match self.inner.decode(addr, bytes, ctx) {
            Ok(inst) => inst,
            Err(err) => {
                if bytes.len() >= 4 {
                    if !thumb {
                        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                        if let Some(kind) = classify_arm32_banked_mrs_msr(word) {
                            let next_context = ctx
                                .apply_noflow_clear(self.isa.noflow_mask, self.isa.default_context);
                            let mut synth = DecodedInst {
                                addr,
                                len: 4,
                                mnemonic: if kind == ARM_SYS_KIND_MRS_BANKED {
                                    "mrs_banked".into()
                                } else {
                                    "msr_banked".into()
                                },
                                operands_text: String::new(),
                                ops: Vec::new(),
                                delay_slot_bytes: 0,
                                next_context,
                                context_commits: Vec::new(),
                            };
                            self.rewrite_with_callother(&mut synth, kind, word, false);
                            return Ok(synth);
                        }
                    }
                    if is_arm_nop_hint(bytes, thumb) {
                        let next_context =
                            ctx.apply_noflow_clear(self.isa.noflow_mask, self.isa.default_context);
                        return Ok(DecodedInst {
                            addr,
                            len: 4,
                            mnemonic: "nop".into(),
                            operands_text: String::new(),
                            ops: Vec::new(),
                            delay_slot_bytes: 0,
                            next_context,
                            context_commits: Vec::new(),
                        });
                    }
                }
                return Err(err);
            }
        };
        if d.len < 4 || bytes.len() < 4 {
            return Ok(d);
        }
        if thumb {
            let hw1 = u16::from_le_bytes([bytes[0], bytes[1]]);
            let hw2 = u16::from_le_bytes([bytes[2], bytes[3]]);
            if let Some(kind) = classify_thumb32(hw1, hw2) {
                let packed = (u32::from(hw1) << 16) | u32::from(hw2);
                self.rewrite_with_callother(&mut d, kind, packed, true);
                return Ok(d);
            }
            // Ghidra 12.2's `ARMTHUMBinstructions.sinc` omits `CY = shift_carry` on 6 wide
            // logical-S forms (`ands`, `ands.w`, `bics`, `movs.w`, `mvns`, `mvns.w`) using
            // `thSBIT_ZN` instead of `thSBIT_CZN`. Append `CY = shift_carry` inline (zero
            // `CallOther`, full JIT speed) when `shift_carry` and `ZR` were written without `CY`.
            if is_thumb32_logical_s(hw1, hw2) {
                self.patch_missing_shift_carry(&mut d);
            }
        } else {
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if let Some(kind) = classify_arm32(word) {
                self.rewrite_with_callother(&mut d, kind, word, false);
                return Ok(d);
            }
            if (word >> 28) != 0xf && (word & 0x0c10_0000) == 0x0010_0000 {
                self.patch_missing_shift_carry(&mut d);
            }
        }
        Ok(d)
    }
}

/// Return `true` for architectural ARMv7-A/v8-A NOP-space hint instructions absent from
/// Ghidra 12.2's `ARM:LE:32:v7` `.sla` (e.g. `CSDB` `0xf3af 0x8014` / `0xe320f014`, `SB`,
/// `ESB`, `TSB`, `SEVL`, `DGH`), excluding sleep hints `WFE`/`WFI` (`0x02`/`0x03`).
fn is_arm_nop_hint(bytes: &[u8], is_thumb: bool) -> bool {
    if is_thumb {
        let hw1 = u16::from_le_bytes([bytes[0], bytes[1]]);
        let hw2 = u16::from_le_bytes([bytes[2], bytes[3]]);
        (hw1 == 0xf3af && (hw2 & 0xff00) == 0x8000 && !matches!(hw2 & 0xff, 0x02 | 0x03))
            || (hw1 == 0xf3bf && hw2 == 0x8f70)
    } else {
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let cond = word >> 28;
        (cond != 0xf && (word & 0x0fff_ff00) == 0x0320_f000 && !matches!(word & 0xff, 0x02 | 0x03))
            || word == 0xf57f_f070
    }
}

/// Return `true` for 32-bit Thumb-2 data-processing logical instructions with `S = 1`
/// (modified immediate or shifted register) that must set `CY = shift_carry`.
const fn is_thumb32_logical_s(hw1: u16, hw2: u16) -> bool {
    if (hw2 & 0x8000) != 0 || (hw1 & 0x0010) == 0 {
        return false;
    }
    let op = (hw1 >> 5) & 0xf;
    let is_mod_imm = (hw1 & 0xfa00) == 0xf000;
    let is_shifted_reg = (hw1 & 0xfe00) == 0xea00;
    (is_mod_imm || is_shifted_reg) && matches!(op, 0..=4)
}

/// Classify a 32-bit Thumb-2 instruction (`hw1` first halfword, `hw2` second halfword).
pub(crate) const fn classify_thumb32(hw1: u16, hw2: u16) -> Option<u64> {
    // Fast rejection: all Thumb-2 system ops start with 0xe8/0xe9 or 0xf3.
    let top = hw1 >> 8;
    if top == 0xf3 {
        // MRS Rd, CPSR (0xf3ef 8d00) / MRS Rd, SPSR (0xf3ff 8d00), excluding M-profile SYSm != 0.
        if (hw1 == 0xf3ef || hw1 == 0xf3ff) && (hw2 & 0xf0ff) == 0x8000 {
            return Some(ARM_SYS_KIND_MRS);
        }
        // MSR CPSR_<mask>, Rn (0xf38n 8m00) / MSR SPSR_<mask>, Rn (0xf39n 8m00).
        if (hw1 & 0xffe0) == 0xf380 && (hw2 & 0xf0ff) == 0x8000 {
            return Some(ARM_SYS_KIND_MSR);
        }
        // SUBS PC, LR, #imm8 (0xf3de 8fii) / ERET (0xf3de 8f00).
        if hw1 == 0xf3de && (hw2 & 0xff00) == 0x8f00 {
            return Some(ARM_SYS_KIND_EXC_RET);
        }
        // CPS (T2) with M=1 (bit 8 of hw2) and opcode prefix 0xf3af 8xxx (imod in [10:9], A/I/F [7:5]).
        if hw1 == 0xf3af && (hw2 & 0xf900) == 0x8100 {
            return Some(ARM_SYS_KIND_CPS);
        }
    } else if top == 0xe8 || top == 0xe9 {
        // RFEDB (0xe81n/0xe83n c000) / RFEIA (0xe99n/0xe9bn c000).
        if (hw1 & 0xfe50) == 0xe810 && ((hw1 >> 7) & 1) == ((hw1 >> 8) & 1) && hw2 == 0xc000 {
            return Some(ARM_SYS_KIND_RFE);
        }
        // SRSDB (0xe80d/0xe82d c0mm) / SRSIA (0xe98d/0xe9ad c0mm).
        if (hw1 & 0xfe5f) == 0xe80d
            && ((hw1 >> 7) & 1) == ((hw1 >> 8) & 1)
            && (hw2 & 0xffe0) == 0xc000
        {
            return Some(ARM_SYS_KIND_SRS);
        }
    }
    None
}

/// Classify a 32-bit ARM instruction word.
pub(crate) const fn classify_arm32(word: u32) -> Option<u64> {
    let cond = word >> 28;
    if cond == 0xf {
        // CPS (A1) with M=1 (bit 17).
        if (word & 0xfff0_fe20) == 0xf100_0000 && (word & (1 << 17)) != 0 {
            return Some(ARM_SYS_KIND_CPS);
        }
        // RFE (A1): 1111_100P_U0W1_Rn 0000_1010_0000_0000.
        if (word & 0xfe50_ffff) == 0xf810_0a00 {
            return Some(ARM_SYS_KIND_RFE);
        }
        // SRS (A1): 1111_100P_U1W0_1101 0000_0101_000_mode.
        if (word & 0xfe5f_ffe0) == 0xf84d_0500 {
            return Some(ARM_SYS_KIND_SRS);
        }
        return None;
    }
    // MRS Rd, CPSR/SPSR (A1).
    if (word & 0x0fbf_0fff) == 0x010f_0000 {
        return Some(ARM_SYS_KIND_MRS);
    }
    // MSR CPSR/SPSR, Rm (A1 reg) or MSR CPSR/SPSR, #imm (A1 imm).
    if (word & 0x0fb0_fff0) == 0x0120_f000 || (word & 0x0fb0_f000) == 0x0320_f000 {
        return Some(ARM_SYS_KIND_MSR);
    }
    // SUBS PC, LR, #imm (A1) or MOVS PC, LR (A1).
    if (word & 0x0fff_f000) == 0x025e_f000 || (word & 0x0fff_ffff) == 0x01b0_f00e {
        return Some(ARM_SYS_KIND_EXC_RET);
    }
    // LDM/STM (user registers / exception return `^` bit 22 = 1).
    if (word & 0x0e40_0000) == 0x0840_0000 {
        return Some(ARM_SYS_KIND_LDM_USER);
    }
    classify_arm32_banked_mrs_msr(word)
}

/// Classify ARMv7-A Virtualization Extension banked-register `MRS`/`MSR` (A1 encodings).
pub(crate) const fn classify_arm32_banked_mrs_msr(word: u32) -> Option<u64> {
    if (word >> 28) == 0xf {
        return None;
    }
    // MRS (Banked register) A1: cond 00010 R 00 M1[3:0] Rd[3:0] 001 M 0000_0000.
    if (word & 0x0fb0_0eff) == 0x0100_0200 {
        return Some(ARM_SYS_KIND_MRS_BANKED);
    }
    // MSR (Banked register) A1: cond 00010 R 10 M1[3:0] 1111 001 M 0000 Rn[3:0].
    if (word & 0x0fb0_fef0) == 0x0120_f200 {
        return Some(ARM_SYS_KIND_MSR_BANKED);
    }
    None
}
