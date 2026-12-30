// SPDX-License-Identifier: MIT OR Apache-2.0
//! RISC-V Vector (`RVV 1.0`, `V` + `Zvl128b` + `Zvbb`) and vector-CSR pre-decoder emitting
//! a single `CALLOTHER riscv_rvv_exec(raw_word, rs1_val, rs2_val)` P-Code op.

#![forbid(unsafe_code)]

use gndli_core::{Address, ArchId, Endianness, Varnode};

use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::riscv64::{REG_NAMES, Riscv64HotTable};
use super::riscv64_rva23::FREG_NAMES;

/// Registered SLEIGH `CALLOTHER` user-op name for RVV 1.0 and vector-CSR execution.
pub(crate) const RVV_USER_OP_NAME: &str = "riscv_rvv_exec";

const RV64_ADDR_BITS: u32 = 64;
const INSN_LEN_32: u8 = 4;
const USEROP_ID_SIZE: u32 = 4;
const DWORD_SIZE: u32 = 8;

const OPC_LOAD_FP: u32 = 0x07;
const OPC_STORE_FP: u32 = 0x27;
const OPC_OP_V: u32 = 0x57;
const OPC_SYSTEM: u32 = 0x73;

const OPC_MASK: u32 = 0x7f;
const REG_MASK: u32 = 0x1f;
const F3_MASK: u32 = 0x07;
const MOP_MASK: u32 = 0x03;
const NF_MASK: u32 = 0x07;
const CSR_MASK: u32 = 0xfff;
const ZIMM11_MASK: u32 = 0x7ff;
const ZIMM10_MASK: u32 = 0x3ff;

const RD_SHIFT: u32 = 7;
const F3_SHIFT: u32 = 12;
const RS1_SHIFT: u32 = 15;
const RS2_SHIFT: u32 = 20;
const MOP_SHIFT: u32 = 26;
const F6_SHIFT: u32 = 26;
const NF_SHIFT: u32 = 29;
const TOP2_SHIFT: u32 = 30;
const TOP1_SHIFT: u32 = 31;
const F7_SHIFT: u32 = 25;

const F3_OPFVV: u32 = 1;
const F3_OPMVV: u32 = 2;
const F3_OPIVI: u32 = 3;
const F3_OPFVF: u32 = 5;
const F3_OPCFG: u32 = 7;

const F6_VWXUNARY0: u32 = 0x10;
const F6_VFMV_FS: u32 = 0x10;
const F6_VMV_NR: u32 = 0x27;
const F6_VMV_V: u32 = 0x17;
const RS1_VMV_XS: usize = 0x00;
const RS1_VCPOP_M: usize = 0x10;
const RS1_VFIRST_M: usize = 0x11;
const RS1_VFMV_FS: usize = 0x00;
const TOP2_VSETIVLI: u32 = 3;
const F7_VSETVL: u32 = 0x40;

const MOP_UNIT: u32 = 0;
const LUMOP_UNIT: usize = 0x00;
const LUMOP_WHOLE: usize = 0x08;
const LUMOP_MASK: usize = 0x0b;
const LUMOP_FF: usize = 0x10;

const CSR_VSTART: u32 = 0x008;
const CSR_VXSAT: u32 = 0x009;
const CSR_VXRM: u32 = 0x00a;
const CSR_VCSR: u32 = 0x00f;
const CSR_VL: u32 = 0xc20;
const CSR_VTYPE: u32 = 0xc21;
const CSR_VLENB: u32 = 0xc22;

const CSR_F3_RW: u32 = 1;
const CSR_F3_RS: u32 = 2;
const CSR_F3_RC: u32 = 3;
const CSR_F3_RWI: u32 = 5;
const CSR_F3_RSI: u32 = 6;
const CSR_F3_RCI: u32 = 7;

/// Ensures [`RVV_USER_OP_NAME`] and [`super::riscv64_fp::FP_USER_OP_NAME`] are registered on
/// little-endian 64-bit RISC-V ISAs.
pub(crate) fn register_user_op(
    arch: ArchId,
    endian: Endianness,
    addr_bits: u32,
    user_ops: &mut Vec<String>,
) {
    if arch == ArchId::Riscv64
        && endian == Endianness::Little
        && addr_bits == RV64_ADDR_BITS
        && !user_ops.iter().any(|name| name == RVV_USER_OP_NAME)
    {
        user_ops.push(RVV_USER_OP_NAME.to_string());
    }
    super::riscv64_fp::register_user_op(arch, endian, addr_bits, user_ops);
}

/// Formatted mnemonic and operand string for display-mode decoding.
struct DisasmText {
    mnem: &'static str,
    operands: String,
}

/// Decoded CSR `funct3` access mode.
struct CsrMode {
    is_imm: bool,
    mnem: &'static str,
}

/// Looks up the [`UserOpId`] of [`RVV_USER_OP_NAME`] inside `user_ops`.
pub(crate) fn find_user_op(user_ops: &[String]) -> Option<UserOpId> {
    let idx = user_ops.iter().position(|name| name == RVV_USER_OP_NAME)?;
    match u32::try_from(idx) {
        Ok(id) => Some(UserOpId(id)),
        Err(_overflow) => None,
    }
}

#[inline]
const fn is_vec_width(f3: u32) -> bool {
    matches!(f3, 0 | 5 | 6 | 7)
}

#[inline]
const fn rvv_csr_name(csr: u32) -> Option<&'static str> {
    match csr {
        CSR_VSTART => Some("vstart"),
        CSR_VXSAT => Some("vxsat"),
        CSR_VXRM => Some("vxrm"),
        CSR_VCSR => Some("vcsr"),
        CSR_VL => Some("vl"),
        CSR_VTYPE => Some("vtype"),
        CSR_VLENB => Some("vlenb"),
        _ => None,
    }
}

#[inline]
const fn width_bits(f3: u32) -> u32 {
    match f3 {
        0 => 8,
        5 => 16,
        6 => 32,
        _ => 64,
    }
}

fn format_vset_operands(word: u32, rd: usize, rs1: usize, rs2: usize) -> DisasmText {
    if (word >> TOP1_SHIFT) == 0 {
        let zimm = (word >> RS2_SHIFT) & ZIMM11_MASK;
        DisasmText {
            mnem: "vsetvli",
            operands: format!("{},{},{zimm:#x}", REG_NAMES[rd], REG_NAMES[rs1]),
        }
    } else if (word >> TOP2_SHIFT) == TOP2_VSETIVLI {
        let zimm = (word >> RS2_SHIFT) & ZIMM10_MASK;
        DisasmText {
            mnem: "vsetivli",
            operands: format!("{},{rs1},{zimm:#x}", REG_NAMES[rd]),
        }
    } else if (word >> F7_SHIFT) == F7_VSETVL {
        DisasmText {
            mnem: "vsetvl",
            operands: format!("{},{},{}", REG_NAMES[rd], REG_NAMES[rs1], REG_NAMES[rs2]),
        }
    } else {
        DisasmText {
            mnem: "vset.unk",
            operands: format!("{word:#010x}"),
        }
    }
}

fn format_mem_mnem(is_load: bool, word: u32, f3: u32, rs2: usize) -> &'static str {
    let mop = (word >> MOP_SHIFT) & MOP_MASK;
    let nf = (word >> NF_SHIFT) & NF_MASK;
    if mop == MOP_UNIT {
        if rs2 == LUMOP_MASK && nf == 0 && f3 == 0 {
            return if is_load { "vlm.v" } else { "vsm.v" };
        }
        if rs2 == LUMOP_WHOLE {
            return match (is_load, nf) {
                (true, 0) => "vl1r.v",
                (true, 1) => "vl2r.v",
                (true, 3) => "vl4r.v",
                (true, 7) => "vl8r.v",
                (false, 0) => "vs1r.v",
                (false, 1) => "vs2r.v",
                (false, 3) => "vs4r.v",
                (false, 7) => "vs8r.v",
                _ => {
                    if is_load {
                        "vlr.v"
                    } else {
                        "vsr.v"
                    }
                }
            };
        }
        if is_load && rs2 == LUMOP_FF && nf == 0 {
            return match f3 {
                0 => "vle8ff.v",
                5 => "vle16ff.v",
                6 => "vle32ff.v",
                _ => "vle64ff.v",
            };
        }
        if rs2 == LUMOP_UNIT && nf == 0 {
            return match (is_load, f3) {
                (true, 0) => "vle8.v",
                (true, 5) => "vle16.v",
                (true, 6) => "vle32.v",
                (true, _) => "vle64.v",
                (false, 0) => "vse8.v",
                (false, 5) => "vse16.v",
                (false, 6) => "vse32.v",
                (false, _) => "vse64.v",
            };
        }
    }
    if is_load { "vl.v" } else { "vs.v" }
}

fn format_opv_mnem(f3: u32, f6: u32, rs1: usize, rs2: usize, rd: usize) -> DisasmText {
    match (f3, f6, rs1) {
        (F3_OPMVV, F6_VWXUNARY0, RS1_VMV_XS) => DisasmText {
            mnem: "vmv.x.s",
            operands: format!("{},v{rs2}", REG_NAMES[rd]),
        },
        (F3_OPMVV, F6_VWXUNARY0, RS1_VCPOP_M) => DisasmText {
            mnem: "vcpop.m",
            operands: format!("{},v{rs2}", REG_NAMES[rd]),
        },
        (F3_OPMVV, F6_VWXUNARY0, RS1_VFIRST_M) => DisasmText {
            mnem: "vfirst.m",
            operands: format!("{},v{rs2}", REG_NAMES[rd]),
        },
        (F3_OPFVV, F6_VFMV_FS, RS1_VFMV_FS) => DisasmText {
            mnem: "vfmv.f.s",
            operands: format!("{},v{rs2}", FREG_NAMES[rd]),
        },
        (F3_OPIVI, F6_VMV_V, _) if rs2 == 0 => {
            let simm = ((rs1 as i8) << 3) >> 3;
            DisasmText {
                mnem: "vmv.v.i",
                operands: format!("v{rd},{simm}"),
            }
        }
        (F3_OPIVI, F6_VMV_NR, _) => {
            let mnem = match rs1 {
                0 => "vmv1r.v",
                1 => "vmv2r.v",
                3 => "vmv4r.v",
                7 => "vmv8r.v",
                _ => "vmvnr.v",
            };
            DisasmText {
                mnem,
                operands: format!("v{rd},v{rs2}"),
            }
        }
        _ => DisasmText {
            mnem: "vop",
            operands: format!("v{rd},v{rs2},r{rs1}"),
        },
    }
}

/// Decoded 32-bit RVV instruction fields.
#[derive(Clone, Copy)]
struct RvvFields {
    word: u32,
    rd: usize,
    f3: u32,
    rs1: usize,
    rs2: usize,
}

/// Extracted `CALLOTHER` invocation descriptor for one decoded RVV instruction.
struct RvvCall {
    output: Option<Varnode>,
    rs1_vn: Varnode,
    rs2_vn: Varnode,
    mnem: &'static str,
    operands: String,
}

impl Riscv64HotTable {
    /// Decodes one 32-bit RVV 1.0 instruction (`OP-V`, vector `LOAD-FP`/`STORE-FP`) or RVV
    /// CSR access (`vstart`, `vxsat`, `vxrm`, `vcsr`, `vl`, `vtype`, `vlenb`).
    pub(super) fn decode_rvv_32(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let uid = self.rvv_op?;
        let opc = word & OPC_MASK;
        let fields = RvvFields {
            word,
            rd: ((word >> RD_SHIFT) & REG_MASK) as usize,
            f3: (word >> F3_SHIFT) & F3_MASK,
            rs1: ((word >> RS1_SHIFT) & REG_MASK) as usize,
            rs2: ((word >> RS2_SHIFT) & REG_MASK) as usize,
        };

        let call = match opc {
            OPC_OP_V => self.build_opv_call(fields, exec_only),
            OPC_LOAD_FP if is_vec_width(fields.f3) => self.build_mem_call(true, fields, exec_only),
            OPC_STORE_FP if is_vec_width(fields.f3) => {
                self.build_mem_call(false, fields, exec_only)
            }
            OPC_SYSTEM => self.build_csr_call(fields, exec_only)?,
            _ => return None,
        };

        let op = PcodeInst {
            op: PcodeOp::CallOther,
            output: call.output,
            inputs: vec![
                self.c(u64::from(uid.0), USEROP_ID_SIZE),
                self.c(u64::from(word), DWORD_SIZE),
                call.rs1_vn,
                call.rs2_vn,
            ],
            target_space: None,
            user_op: Some(uid),
        };
        Some(self.finish(
            addr,
            INSN_LEN_32,
            exec_only,
            call.mnem,
            call.operands,
            vec![op],
        ))
    }

    fn build_opv_call(&self, f: RvvFields, exec_only: bool) -> RvvCall {
        let word = f.word;
        let rd = f.rd;
        let f3 = f.f3;
        let rs1 = f.rs1;
        let rs2 = f.rs2;
        let f6 = word >> F6_SHIFT;
        let is_vsetivli = f3 == F3_OPCFG && (word >> TOP2_SHIFT) == TOP2_VSETIVLI;
        let is_vsetvl = f3 == F3_OPCFG && (word >> F7_SHIFT) == F7_VSETVL;
        let rs1_vn = if f3 == F3_OPFVF {
            self.f
                .as_ref()
                .map_or(self.c(0, DWORD_SIZE), |fregs| fregs[rs1])
        } else if f3 == F3_OPIVI || is_vsetivli {
            self.c(rs1 as u64, DWORD_SIZE)
        } else {
            self.reg(rs1)
        };
        let rs2_vn = if is_vsetvl {
            self.reg(rs2)
        } else {
            self.c(0, DWORD_SIZE)
        };
        let writes_xrd = f3 == F3_OPCFG
            || (f3 == F3_OPMVV
                && f6 == F6_VWXUNARY0
                && matches!(rs1, RS1_VMV_XS | RS1_VCPOP_M | RS1_VFIRST_M));
        let writes_frd = f3 == F3_OPFVV && f6 == F6_VFMV_FS && rs1 == RS1_VFMV_FS;
        let output = if writes_xrd {
            (rd != 0).then_some(self.x[rd])
        } else if writes_frd {
            self.f.as_ref().map(|fregs| fregs[rd])
        } else {
            None
        };
        let text = if exec_only {
            DisasmText {
                mnem: "",
                operands: String::new(),
            }
        } else if f3 == F3_OPCFG {
            format_vset_operands(word, rd, rs1, rs2)
        } else {
            format_opv_mnem(f3, f6, rs1, rs2, rd)
        };
        RvvCall {
            output,
            rs1_vn,
            rs2_vn,
            mnem: text.mnem,
            operands: text.operands,
        }
    }

    fn build_mem_call(&self, is_load: bool, f: RvvFields, exec_only: bool) -> RvvCall {
        let word = f.word;
        let vd = f.rd;
        let f3 = f.f3;
        let rs1 = f.rs1;
        let rs2 = f.rs2;
        let text = if exec_only {
            DisasmText {
                mnem: "",
                operands: String::new(),
            }
        } else {
            let mnem = format_mem_mnem(is_load, word, f3, rs2);
            let bits = width_bits(f3);
            let operands = if mnem == "vl.v" || mnem == "vs.v" {
                format!("v{vd},({}) /*e{bits}*/", REG_NAMES[rs1])
            } else {
                format!("v{vd},({})", REG_NAMES[rs1])
            };
            DisasmText { mnem, operands }
        };
        RvvCall {
            output: None,
            rs1_vn: self.reg(rs1),
            rs2_vn: self.reg(rs2),
            mnem: text.mnem,
            operands: text.operands,
        }
    }

    fn build_csr_call(&self, f: RvvFields, exec_only: bool) -> Option<RvvCall> {
        let word = f.word;
        let rd = f.rd;
        let f3 = f.f3;
        let rs1 = f.rs1;
        let csr = (word >> RS2_SHIFT) & CSR_MASK;
        let csr_name = rvv_csr_name(csr)?;
        let mode = match f3 {
            CSR_F3_RW => CsrMode {
                is_imm: false,
                mnem: "csrrw",
            },
            CSR_F3_RS => CsrMode {
                is_imm: false,
                mnem: if rs1 == 0 { "csrr" } else { "csrrs" },
            },
            CSR_F3_RC => CsrMode {
                is_imm: false,
                mnem: "csrrc",
            },
            CSR_F3_RWI => CsrMode {
                is_imm: true,
                mnem: "csrrwi",
            },
            CSR_F3_RSI => CsrMode {
                is_imm: true,
                mnem: "csrrsi",
            },
            CSR_F3_RCI => CsrMode {
                is_imm: true,
                mnem: "csrrci",
            },
            _ => return None,
        };
        let rs1_vn = if mode.is_imm {
            self.c(rs1 as u64, DWORD_SIZE)
        } else {
            self.reg(rs1)
        };
        let operands = if exec_only {
            String::new()
        } else if mode.mnem == "csrr" {
            format!("{},{csr_name}", REG_NAMES[rd])
        } else if mode.is_imm {
            format!("{},{csr_name},{rs1:#x}", REG_NAMES[rd])
        } else {
            format!("{},{csr_name},{}", REG_NAMES[rd], REG_NAMES[rs1])
        };
        Some(RvvCall {
            output: (rd != 0).then_some(self.x[rd]),
            rs1_vn,
            rs2_vn: self.c(0, DWORD_SIZE),
            mnem: mode.mnem,
            operands,
        })
    }
}
