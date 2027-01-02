// SPDX-License-Identifier: MIT OR Apache-2.0
//! Always-on ARMv8.5 MTE2 (`FEAT_MTE` / `FEAT_MTE2`) pre-decoder emitting a single
//! `CALLOTHER aarch64_mte2_exec(raw_word)` P-Code op with zero collisions against base A64.

#![forbid(unsafe_code)]

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};

use crate::context::ContextState;
use crate::hot_isa::const_vn;
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

/// Registered SLEIGH `CALLOTHER` user-op name for ARMv8.5 MTE2 execution.
pub(crate) const MTE2_USER_OP_NAME: &str = "aarch64_mte2_exec";

const A64_ADDR_BITS: u32 = 64;
const INSN_LEN: u8 = 4;
const USEROP_ID_SIZE: u32 = 4;
const WORD_SIZE: u32 = 4;

/// System register key `(op0 << 14) | (op1 << 11) | (CRn << 7) | (CRm << 3) | op2` for `GCR_EL1`.
const SYSREG_GCR_EL1: u16 = 0xc086;
/// System register key for `RGSR_EL1`.
const SYSREG_RGSR_EL1: u16 = 0xc085;
/// System register key for `TFSR_EL1`.
const SYSREG_TFSR_EL1: u16 = 0xc2b0;
/// System register key for `TFSRE0_EL1`.
const SYSREG_TFSRE0_EL1: u16 = 0xc2b1;

/// Ensures [`MTE2_USER_OP_NAME`] is registered on little-endian 64-bit AArch64 ISAs.
pub(crate) fn register_user_op(
    arch: ArchId,
    endian: Endianness,
    addr_bits: u32,
    user_ops: &mut Vec<String>,
) {
    if arch == ArchId::Aarch64
        && endian == Endianness::Little
        && addr_bits == A64_ADDR_BITS
        && !user_ops.iter().any(|name| name == MTE2_USER_OP_NAME)
    {
        user_ops.push(MTE2_USER_OP_NAME.to_string());
    }
}

/// Looks up the [`UserOpId`] of [`MTE2_USER_OP_NAME`] inside `user_ops`.
pub(crate) fn find_user_op(user_ops: &[String]) -> Option<UserOpId> {
    let idx = user_ops.iter().position(|name| name == MTE2_USER_OP_NAME)?;
    match u32::try_from(idx) {
        Ok(id) => Some(UserOpId(id)),
        Err(_overflow) => None,
    }
}

/// Pre-resolved ARMv8.5 MTE2 pre-decoder table.
#[derive(Clone, Debug)]
pub(crate) struct Aarch64MteTable {
    expected_ctx: ContextState,
    const_sp: AddressSpaceId,
    mte2_op: UserOpId,
}

impl Aarch64MteTable {
    /// Builds an [`Aarch64MteTable`] for a 64-bit little-endian AArch64 ISA.
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        let ctx = info.default_context;
        if ctx.apply_noflow_clear(info.noflow_mask, info.default_context) != ctx {
            return None;
        }
        let mte2_op = find_user_op(&info.user_ops)?;
        Some(Self {
            expected_ctx: ctx,
            const_sp: info.const_space,
            mte2_op,
        })
    }

    /// Attempts to decode one ARMv8.5 MTE2 instruction.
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
        let mnem = classify_mte2(word)?;
        let op = PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs: vec![
                const_vn(self.const_sp, u64::from(self.mte2_op.0), USEROP_ID_SIZE),
                const_vn(self.const_sp, u64::from(word), WORD_SIZE),
            ],
            target_space: None,
            user_op: Some(self.mte2_op),
        };
        let (mnemonic, operands_text) = if exec_only {
            (String::new(), String::new())
        } else {
            (mnem.to_string(), format_mte2_operands(word, mnem))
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

/// Classifies an A64 instruction word into its ARMv8.5 MTE2 mnemonic, or `None` if not MTE2.
#[inline]
fn classify_mte2(word: u32) -> Option<&'static str> {
    // Tag arithmetic / generation: IRG, GMI, SUBP, SUBPS.
    if (word & 0xffe0_fc00) == 0x9ac0_1000 {
        return Some("irg");
    }
    if (word & 0xffe0_fc00) == 0x9ac0_1400 {
        return Some("gmi");
    }
    if (word & 0xffe0_fc00) == 0x9ac0_0000 {
        return Some("subp");
    }
    if (word & 0xffe0_fc00) == 0xbac0_0000 {
        return Some("subps");
    }
    // ADDG / SUBG (`bits [31:22] == 1001_0001_10` or `1101_0001_10`, `bits [15:14] == 00`).
    if (word & 0xffc0_c000) == 0x9180_0000 {
        return Some("addg");
    }
    if (word & 0xffc0_c000) == 0xd180_0000 {
        return Some("subg");
    }
    // Memory tag load/store family (`bits [31:24] == 0xd9`, `bit 21 == 1`).
    if (word & 0xff20_0000) == 0xd920_0000 {
        let opc = (word >> 22) & 3;
        let op2 = (word >> 10) & 3;
        if op2 == 0 {
            if opc == 1 {
                return Some("ldg");
            }
            if (word & 0x001f_f000) == 0 {
                return match opc {
                    0 => Some("stzgm"),
                    2 => Some("stgm"),
                    3 => Some("ldgm"),
                    _ => None,
                };
            }
            return None;
        }
        return match opc {
            0 => Some("stg"),
            1 => Some("stzg"),
            2 => Some("st2g"),
            _ => Some("stz2g"),
        };
    }
    // STGP (post-index `0x6880_0000`, signed offset `0x6900_0000`, pre-index `0x6980_0000`).
    let top10 = word & 0xffc0_0000;
    if matches!(top10, 0x6880_0000 | 0x6900_0000 | 0x6980_0000) {
        return Some("stgp");
    }
    // MTE2 system registers: MRS / MSR for GCR_EL1, RGSR_EL1, TFSR_EL1, TFSRE0_EL1.
    if (word & 0xffd0_0000) == 0xd510_0000 {
        let key = ((word >> 5) & 0xffff) as u16;
        if matches!(
            key,
            SYSREG_GCR_EL1 | SYSREG_RGSR_EL1 | SYSREG_TFSR_EL1 | SYSREG_TFSRE0_EL1
        ) {
            return Some(if ((word >> 21) & 1) != 0 {
                "mrs"
            } else {
                "msr"
            });
        }
    }
    None
}

fn reg_sp(idx: u32) -> String {
    if idx == 31 {
        "sp".to_string()
    } else {
        format!("x{idx}")
    }
}

fn reg_zr(idx: u32) -> String {
    if idx == 31 {
        "xzr".to_string()
    } else {
        format!("x{idx}")
    }
}

fn format_mte2_operands(word: u32, mnem: &str) -> String {
    let rd = word & 0x1f;
    let rn = (word >> 5) & 0x1f;
    let rm = (word >> 16) & 0x1f;
    match mnem {
        "irg" => {
            if rm == 31 {
                format!("{}, {}", reg_sp(rd), reg_sp(rn))
            } else {
                format!("{}, {}, {}", reg_sp(rd), reg_sp(rn), reg_zr(rm))
            }
        }
        "gmi" => format!("{}, {}, {}", reg_zr(rd), reg_sp(rn), reg_zr(rm)),
        "subp" | "subps" => format!("{}, {}, {}", reg_zr(rd), reg_sp(rn), reg_sp(rm)),
        "addg" | "subg" => {
            let uimm6 = ((word >> 16) & 0x3f) * 16;
            let uimm4 = (word >> 10) & 0xf;
            format!("{}, {}, #{uimm6:#x}, #{uimm4:#x}", reg_sp(rd), reg_sp(rn))
        }
        "stg" | "stzg" | "st2g" | "stz2g" | "ldg" => {
            let raw9 = (word >> 12) & 0x1ff;
            let simm = ((i32::from_ne_bytes((raw9 << 23).to_ne_bytes()) >> 23) as i64) * 16;
            let op2 = (word >> 10) & 3;
            match op2 {
                1 => format!("{}, [{}], #{simm}", reg_sp(rd), reg_sp(rn)),
                3 => format!("{}, [{}, #{simm}]!", reg_sp(rd), reg_sp(rn)),
                _ => format!("{}, [{}, #{simm}]", reg_sp(rd), reg_sp(rn)),
            }
        }
        "stgp" => {
            let rt2 = (word >> 10) & 0x1f;
            let raw7 = (word >> 15) & 0x7f;
            let simm = ((i32::from_ne_bytes((raw7 << 25).to_ne_bytes()) >> 25) as i64) * 16;
            let mode = (word >> 23) & 3;
            match mode {
                1 => format!("{}, {}, [{}], #{simm}", reg_zr(rd), reg_zr(rt2), reg_sp(rn)),
                3 => format!(
                    "{}, {}, [{}, #{simm}]!",
                    reg_zr(rd),
                    reg_zr(rt2),
                    reg_sp(rn)
                ),
                _ => format!("{}, {}, [{}, #{simm}]", reg_zr(rd), reg_zr(rt2), reg_sp(rn)),
            }
        }
        "ldgm" | "stgm" | "stzgm" => format!("{}, [{}]", reg_zr(rd), reg_sp(rn)),
        "mrs" | "msr" => {
            let key = ((word >> 5) & 0xffff) as u16;
            let sname = match key {
                SYSREG_GCR_EL1 => "gcr_el1",
                SYSREG_RGSR_EL1 => "rgsr_el1",
                SYSREG_TFSR_EL1 => "tfsr_el1",
                _ => "tfsre0_el1",
            };
            if mnem == "mrs" {
                format!("{}, {sname}", reg_zr(rd))
            } else {
                format!("{sname}, {}", reg_zr(rd))
            }
        }
        _ => format!("{word:#010x}"),
    }
}
