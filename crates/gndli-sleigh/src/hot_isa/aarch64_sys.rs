//! System, atomic, register-offset load/store, and `extr`/`ror` fast pre-decoders for `aarch64`.

use gndli_core::{Address, Varnode};

use crate::hot_isa::{
    const_vn, op_bin, op_cbranch, op_copy, op_ctrl, op_load, op_store, op_un, uniq_vn,
};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::aarch64::{Aarch64HotTable, reg_sp_name, reg_zr_name};

/// Resolved AArch64 system register entry keyed by architectural `(op0, op1, CRn, CRm, op2)`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SysRegEntry {
    pub(super) key: u16,
    pub(super) name: &'static str,
    pub(super) vn: Varnode,
}

/// Optional scratch register varnodes used by Ghidra's LSE atomic instruction semantics.
#[derive(Clone, Copy, Debug)]
pub(super) struct Aarch64LseRegs {
    pub(super) ld_w: Varnode,
    pub(super) ld_x: Varnode,
    pub(super) st_w: Varnode,
    pub(super) st_x: Varnode,
}

/// Optional system/atomic `CALLOTHER` userop IDs for `aarch64_sys`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Aarch64SysUserOps {
    pub(super) excl_pass: Option<UserOpId>,
    pub(super) excl_status: Option<UserOpId>,
    pub(super) lo_acquire: Option<UserOpId>,
    pub(super) lo_release: Option<UserOpId>,
    pub(super) isb: Option<UserOpId>,
    pub(super) svc: Option<UserOpId>,
    pub(super) eret: Option<UserOpId>,
    pub(super) wfi: Option<UserOpId>,
}

const fn sysreg_key(op0: u16, op1: u16, crn: u16, crm: u16, op2: u16) -> u16 {
    (op0 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2
}

struct SysRegSpec {
    key: u16,
    name: &'static str,
}

/// Standard ARMv8-A EL0/EL1/EL2 system registers (sorted dynamically during `build`).
const STANDARD_SYSREGS: &[SysRegSpec] = &[
    SysRegSpec {
        key: sysreg_key(2, 0, 0, 2, 2),
        name: "mdscr_el1",
    },
    SysRegSpec {
        key: sysreg_key(2, 0, 1, 0, 4),
        name: "oslar_el1",
    },
    SysRegSpec {
        key: sysreg_key(2, 0, 1, 1, 4),
        name: "oslsr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 0, 0, 0),
        name: "midr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 0, 0, 5),
        name: "mpidr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 0, 0, 6),
        name: "revidr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 0, 4, 0),
        name: "id_aa64pfr0_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 0, 5, 0),
        name: "id_aa64dfr0_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 0, 6, 0),
        name: "id_aa64isar0_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 0, 7, 0),
        name: "id_aa64mmfr0_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 1, 0, 0),
        name: "sctlr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 1, 0, 1),
        name: "actlr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 1, 0, 2),
        name: "cpacr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 2, 0, 0),
        name: "ttbr0_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 2, 0, 1),
        name: "ttbr1_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 2, 0, 2),
        name: "tcr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 4, 0, 0),
        name: "spsr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 4, 0, 1),
        name: "elr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 4, 1, 0),
        name: "sp_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 4, 2, 0),
        name: "spsel",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 4, 2, 2),
        name: "currentel",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 5, 1, 0),
        name: "afsr0_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 5, 1, 1),
        name: "afsr1_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 5, 2, 0),
        name: "esr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 6, 0, 0),
        name: "far_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 7, 4, 0),
        name: "par_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 10, 2, 0),
        name: "mair_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 10, 3, 0),
        name: "amair_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 12, 0, 0),
        name: "vbar_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 12, 0, 1),
        name: "rvbar_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 12, 1, 0),
        name: "isr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 13, 0, 1),
        name: "contextidr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 13, 0, 4),
        name: "tpidr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 0, 14, 1, 0),
        name: "cntkctl_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 2, 0, 0, 0),
        name: "csselr_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 0, 0, 1),
        name: "ctr_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 0, 0, 7),
        name: "dczid_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 4, 2, 0),
        name: "nzcv",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 4, 2, 1),
        name: "daif",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 4, 4, 0),
        name: "fpcr",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 4, 4, 1),
        name: "fpsr",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 9, 12, 0),
        name: "pmcr_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 9, 13, 0),
        name: "pmccntr_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 13, 0, 2),
        name: "tpidr_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 13, 0, 3),
        name: "tpidrro_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 0, 0),
        name: "cntfrq_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 0, 1),
        name: "cntpct_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 0, 2),
        name: "cntvct_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 2, 0),
        name: "cntp_tval_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 2, 1),
        name: "cntp_ctl_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 2, 2),
        name: "cntp_cval_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 3, 0),
        name: "cntv_tval_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 3, 1),
        name: "cntv_ctl_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 3, 14, 3, 2),
        name: "cntv_cval_el0",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 0, 0, 0),
        name: "vpidr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 0, 0, 5),
        name: "vmpidr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 1, 0, 0),
        name: "sctlr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 1, 0, 1),
        name: "actlr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 1, 1, 0),
        name: "hcr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 1, 1, 2),
        name: "cptr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 2, 0, 0),
        name: "ttbr0_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 2, 0, 2),
        name: "tcr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 2, 1, 0),
        name: "vttbr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 2, 1, 2),
        name: "vtcr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 4, 0, 0),
        name: "spsr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 4, 0, 1),
        name: "elr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 4, 1, 0),
        name: "sp_el1",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 5, 2, 0),
        name: "esr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 6, 0, 0),
        name: "far_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 6, 0, 4),
        name: "hpfar_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 10, 2, 0),
        name: "mair_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 12, 0, 0),
        name: "vbar_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 13, 0, 2),
        name: "tpidr_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 14, 0, 3),
        name: "cntvoff_el2",
    },
    SysRegSpec {
        key: sysreg_key(3, 4, 14, 1, 0),
        name: "cnthctl_el2",
    },
];

pub(super) fn resolve_sysregs(info: &IsaInfo) -> Vec<SysRegEntry> {
    let mut out = Vec::new();
    for spec in STANDARD_SYSREGS {
        if let Some(vn) = info.registers.varnode_by_name(spec.name)
            && vn.size == 8
        {
            out.push(SysRegEntry {
                key: spec.key,
                name: spec.name,
                vn,
            });
        }
    }
    out.sort_unstable_by_key(|e| e.key);
    out
}

pub(super) fn resolve_lse_regs(info: &IsaInfo) -> Option<Aarch64LseRegs> {
    let ld_w = info.registers.varnode_by_name("tmp_ldWn")?;
    let ld_x = info.registers.varnode_by_name("tmp_ldXn")?;
    let st_w = info.registers.varnode_by_name("tmp_stWn")?;
    let st_x = info.registers.varnode_by_name("tmp_stXn")?;
    (ld_w.size == 4 && ld_x.size == 8 && st_w.size == 4 && st_x.size == 8).then_some(
        Aarch64LseRegs {
            ld_w,
            ld_x,
            st_w,
            st_x,
        },
    )
}

impl Aarch64HotTable {
    pub(super) fn decode_sys(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        // `mrs xt, <sysreg>` / `msr <sysreg>, xt` (op0 in {2, 3})
        let top12 = word & 0xfff0_0000;
        if top12 == 0xd530_0000 || top12 == 0xd510_0000 {
            return self.decode_mrs_msr(addr, word, top12 == 0xd530_0000, exec_only);
        }

        // `msr DAIFSet/DAIFClr, #imm4` (`0xd503_4?df` / `0xd503_4?ff`)
        if (word & 0xffff_f0df) == 0xd503_40df {
            let is_clr = ((word >> 5) & 1) != 0;
            let crm = u64::from((word >> 8) & 0xf);
            let daif_idx = match self
                .sysregs
                .binary_search_by_key(&sysreg_key(3, 3, 4, 2, 1), |e| e.key)
            {
                Ok(i) => i,
                Err(_miss) => return None,
            };
            let daif = self.sysregs[daif_idx].vn;
            let shifted = crm << 6;
            let ops = if is_clr {
                vec![op_bin(
                    PcodeOp::IntAnd,
                    daif,
                    daif,
                    const_vn(self.const_sp, !shifted, 8),
                )]
            } else {
                vec![op_bin(
                    PcodeOp::IntOr,
                    daif,
                    daif,
                    const_vn(self.const_sp, shifted, 8),
                )]
            };
            let txt = if exec_only {
                String::new()
            } else {
                format!("{}, #{crm:#x}", if is_clr { "DAIFClr" } else { "DAIFSet" })
            };
            return Some(self.finish(addr, exec_only, "msr", txt, ops));
        }

        // `ldr`/`str`/`ldrb`/`strb`/`ldrh`/`strh`/`ldrsw` register-offset (v == 0)
        if (word & 0x3f20_0c00) == 0x3820_0800 {
            return self.decode_ldr_str_regoff(addr, word, exec_only);
        }

        // `ldxr`/`stxr`/`ldaxr`/`stlxr` (32/64; bit 22 is L: 0=store, 1=load)
        if (word & 0xbfa0_7c00) == 0x8800_7c00 {
            return self.decode_ldxr_stxr(addr, word, exec_only);
        }

        // `extr` / `ror` immediate (32/64)
        if (word & 0x7fa0_0000) == 0x1380_0000 {
            return self.decode_extr_ror(addr, word, exec_only);
        }

        // LSE atomics: `ldadd`/`ldclr`/`ldeor`/`ldset`/`swp` (32/64)
        if (word & 0xbf20_0c00) == 0xb820_0000 {
            return self.decode_lse_atomic(addr, word, exec_only);
        }

        // `isb [option]`
        if (word & 0xffff_f0ff) == 0xd503_30df {
            let uid = self.sys_uops.isb?;
            let crm = (word >> 8) & 0xf;
            let txt = if exec_only || crm == 0xf {
                String::new()
            } else {
                format!("#{crm:#x}")
            };
            return Some(self.finish(
                addr,
                exec_only,
                "isb",
                txt,
                vec![self.callother(uid, None, &[])],
            ));
        }

        // `svc imm16`
        if (word & 0xffe0_001f) == 0xd400_0001 {
            let uid = self.sys_uops.svc?;
            let imm16 = u64::from((word >> 5) & 0xffff);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{imm16:#x}")
            };
            let ops = vec![self.callother(uid, None, &[const_vn(self.const_sp, imm16, 2)])];
            return Some(self.finish(addr, exec_only, "svc", txt, ops));
        }

        // `eret`
        if word == 0xd69f_03e0 {
            let uid = self.sys_uops.eret?;
            let ops = vec![
                self.callother(uid, Some(self.pc), &[]),
                op_ctrl(PcodeOp::Return, self.pc),
            ];
            return Some(self.finish_static(addr, exec_only, "eret", "", ops));
        }

        // `wfi`
        if word == 0xd503_207f {
            let uid = self.sys_uops.wfi?;
            return Some(self.finish_static(
                addr,
                exec_only,
                "wfi",
                "",
                vec![self.callother(uid, None, &[])],
            ));
        }

        None
    }

    fn decode_mrs_msr(
        &self,
        addr: Address,
        word: u32,
        is_mrs: bool,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let key = ((word >> 5) & 0xffff) as u16;
        let idx = match self.sysregs.binary_search_by_key(&key, |e| e.key) {
            Ok(i) => i,
            Err(_miss) => return None,
        };
        let entry = self.sysregs[idx];
        let rt = (word & 0x1f) as usize;
        let ops = if is_mrs {
            if rt < 31 {
                vec![op_copy(self.x[rt], entry.vn)]
            } else {
                Vec::new()
            }
        } else {
            vec![op_copy(entry.vn, self.x_or_zero(rt))]
        };
        let (mnem, txt) = if is_mrs {
            let t = if exec_only {
                String::new()
            } else {
                format!("{}, {}", reg_zr_name(rt, true), entry.name)
            };
            ("mrs", t)
        } else {
            let t = if exec_only {
                String::new()
            } else {
                format!("{}, {}", entry.name, reg_zr_name(rt, true))
            };
            ("msr", t)
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_ldr_str_regoff(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let rm = ((word >> 16) & 0x1f) as usize;
        let option = (word >> 13) & 7;
        let s_bit = (word >> 12) & 1;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let (mnem, is_64_rt, is_load, is_signed) = match (size, opc) {
            (0, 0) => ("strb", false, false, false),
            (0, 1) => ("ldrb", false, true, false),
            (1, 0) => ("strh", false, false, false),
            (1, 1) => ("ldrh", false, true, false),
            (2, 0) => ("str", false, false, false),
            (2, 1) => ("ldr", false, true, false),
            (2, 2) => ("ldrsw", true, true, true),
            (3, 0) => ("str", true, false, false),
            (3, 1) => ("ldr", true, true, false),
            _ => return None,
        };
        let bytes = 1u32 << size;
        let shift = if s_bit == 1 { size } else { 0 };
        let mut ops = Vec::with_capacity(6);
        let t_ext = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let (ext_vn, ext_txt) = match option {
            2 => {
                // UXTW
                ops.push(op_un(PcodeOp::IntZExt, t_ext, self.reg_or_zero(rm, false)));
                (t_ext, "UXTW")
            }
            3 => (self.x_or_zero(rm), "LSL"),
            6 => {
                // SXTW
                ops.push(op_un(PcodeOp::IntSExt, t_ext, self.reg_or_zero(rm, false)));
                (t_ext, "SXTW")
            }
            7 => (self.x_or_zero(rm), "SXTX"),
            _ => return None,
        };
        let off_vn = if shift == 0 {
            ext_vn
        } else {
            let t_sh = uniq_vn(self.uniq_sp, self.uniq_base, 1, 8);
            ops.push(op_bin(
                PcodeOp::IntLeft,
                t_sh,
                ext_vn,
                const_vn(self.const_sp, u64::from(shift), 8),
            ));
            t_sh
        };
        let ea = uniq_vn(self.uniq_sp, self.uniq_base, 2, 8);
        ops.push(op_bin(PcodeOp::IntAdd, ea, self.x_or_sp(rn), off_vn));
        if is_load {
            let raw = uniq_vn(self.uniq_sp, self.uniq_base, 3, bytes);
            ops.push(op_load(self.const_sp, self.ram_sp, raw, ea));
            if rt < 31 {
                if bytes == 8 {
                    ops.push(op_copy(self.x[rt], raw));
                } else if is_signed {
                    ops.push(op_un(PcodeOp::IntSExt, self.x[rt], raw));
                } else {
                    ops.push(op_un(PcodeOp::IntZExt, self.x[rt], raw));
                }
            }
        } else {
            let src = self.reg_or_zero(rt, is_64_rt);
            if bytes >= 4 {
                ops.push(op_store(self.const_sp, self.ram_sp, ea, src));
            } else {
                let t = uniq_vn(self.uniq_sp, self.uniq_base, 3, bytes);
                ops.push(PcodeInst {
                    op: PcodeOp::SubPiece,
                    output: Some(t),
                    inputs: vec![src, const_vn(self.const_sp, 0, 4)],
                    target_space: None,
                    user_op: None,
                });
                ops.push(op_store(self.const_sp, self.ram_sp, ea, t));
            }
        }
        let txt = if exec_only {
            String::new()
        } else {
            let rt_s = reg_zr_name(rt, is_64_rt);
            let rn_s = reg_sp_name(rn);
            let rm_is_64 = matches!(option, 3 | 7);
            let rm_s = reg_zr_name(rm, rm_is_64);
            let idx_part = if option == 3 && s_bit == 0 {
                if size == 0 {
                    rm_s.to_string()
                } else {
                    format!("{rm_s}#0x0")
                }
            } else if size == 0 {
                if s_bit == 1 {
                    format!("{rm_s}, {ext_txt} #0x0")
                } else {
                    format!("{rm_s}, {ext_txt} ")
                }
            } else {
                format!("{rm_s}, {ext_txt} #{shift:#x}")
            };
            format!("{rt_s}, [{rn_s}, {idx_part}]")
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_ldxr_stxr(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = ((word >> 30) & 1) != 0;
        let is_load = ((word >> 22) & 1) != 0;
        let rs = ((word >> 16) & 0x1f) as usize;
        let is_ord = ((word >> 15) & 1) != 0;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let bytes = if is_64 { 8 } else { 4 };
        let ptr = self.x_or_sp(rn);
        if is_load {
            let mut ops = Vec::with_capacity(2);
            let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, bytes);
            ops.push(op_load(self.const_sp, self.ram_sp, tmp, ptr));
            if rt < 31 {
                if is_64 {
                    ops.push(op_copy(self.x[rt], tmp));
                } else {
                    ops.push(op_un(PcodeOp::IntZExt, self.x[rt], tmp));
                }
            }
            let mnem = if is_ord { "ldaxr" } else { "ldxr" };
            let txt = if exec_only {
                String::new()
            } else {
                format!("{}, [{}]", reg_zr_name(rt, is_64), reg_sp_name(rn))
            };
            return Some(self.finish(addr, exec_only, mnem, txt, ops));
        }
        let pass_uop = self.sys_uops.excl_pass?;
        let status_uop = self.sys_uops.excl_status?;
        let status = uniq_vn(self.uniq_sp, self.uniq_base, 0, 1);
        let check = uniq_vn(self.uniq_sp, self.uniq_base, 1, 1);
        let not_check = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
        let mut ops = Vec::with_capacity(7);
        ops.push(op_copy(status, const_vn(self.const_sp, 1, 1)));
        ops.push(self.callother(
            pass_uop,
            Some(check),
            &[ptr, const_vn(self.const_sp, 16, 1)],
        ));
        ops.push(op_un(PcodeOp::BoolNegate, not_check, check));
        ops.push(op_cbranch(const_vn(self.const_sp, 3, 4), not_check));
        ops.push(op_store(
            self.const_sp,
            self.ram_sp,
            ptr,
            self.reg_or_zero(rt, is_64),
        ));
        ops.push(self.callother(status_uop, Some(status), &[]));
        if rs < 31 {
            ops.push(op_un(PcodeOp::IntZExt, self.x[rs], status));
        }
        let mnem = if is_ord { "stlxr" } else { "stxr" };
        let txt = if exec_only {
            String::new()
        } else {
            format!(
                "{}, {}, [{}]",
                reg_zr_name(rs, false),
                reg_zr_name(rt, is_64),
                reg_sp_name(rn)
            )
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_extr_ror(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let n = (word >> 22) & 1;
        if n != u32::from(is_64) {
            return None;
        }
        let imms = (word >> 10) & 0x3f;
        let bits = if is_64 { 64u32 } else { 32u32 };
        if imms >= bits {
            return None;
        }
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = bits / 8;
        let mut ops = Vec::with_capacity(6);
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        let src_n = self.reg_or_zero(rn, is_64);
        let src_m = self.reg_or_zero(rm, is_64);
        let t_r = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
        let t_l = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
        if imms == 0 {
            ops.push(op_copy(res, src_m));
        } else {
            ops.push(op_bin(
                PcodeOp::IntRight,
                t_r,
                src_m,
                const_vn(self.const_sp, u64::from(imms), 4),
            ));
            ops.push(op_bin(
                PcodeOp::IntLeft,
                t_l,
                src_n,
                const_vn(self.const_sp, u64::from(bits - imms), 4),
            ));
            ops.push(op_bin(PcodeOp::IntOr, res, t_r, t_l));
        }
        if rd < 31 {
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        let (mnem, txt) = if rn == rm {
            let t = if exec_only {
                String::new()
            } else {
                format!(
                    "{}, {}, #{imms:#x}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rn, is_64)
                )
            };
            ("ror", t)
        } else {
            let t = if exec_only {
                String::new()
            } else {
                format!(
                    "{}, {}, {}, #{imms:#x}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rn, is_64),
                    reg_zr_name(rm, is_64)
                )
            };
            ("extr", t)
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_lse_atomic(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let lse = self.lse_regs?;
        let is_64 = ((word >> 30) & 1) != 0;
        let acq = ((word >> 23) & 1) != 0;
        let rel = ((word >> 22) & 1) != 0;
        let rs = ((word >> 16) & 0x1f) as usize;
        let opc = (word >> 12) & 0xf;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        if rt == 31 || !matches!(opc, 0 | 1 | 2 | 3 | 8) {
            return None; // leave `stadd` aliases and minmax/unknown ops to SLEIGH
        }
        let sz = if is_64 { 8 } else { 4 };
        let ld_tmp = if is_64 { lse.ld_x } else { lse.ld_w };
        let st_tmp = if is_64 { lse.st_x } else { lse.st_w };
        let ptr = self.x_or_sp(rn);
        let rs_vn = self.reg_or_zero(rs, is_64);
        let mut ops = Vec::with_capacity(6);
        if acq {
            ops.push(self.callother(self.sys_uops.lo_acquire?, None, &[]));
        }
        ops.push(op_load(self.const_sp, self.ram_sp, ld_tmp, ptr));
        match opc {
            0 => ops.push(op_bin(PcodeOp::IntAdd, st_tmp, ld_tmp, rs_vn)),
            1 => {
                let neg = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
                ops.push(op_un(PcodeOp::IntNegate, neg, rs_vn));
                ops.push(op_bin(PcodeOp::IntAnd, st_tmp, ld_tmp, neg));
            }
            2 => ops.push(op_bin(PcodeOp::IntXor, st_tmp, ld_tmp, rs_vn)),
            3 => ops.push(op_bin(PcodeOp::IntOr, st_tmp, ld_tmp, rs_vn)),
            _ => ops.push(op_copy(st_tmp, rs_vn)),
        }
        ops.push(op_store(self.const_sp, self.ram_sp, ptr, st_tmp));
        if is_64 {
            ops.push(op_copy(self.x[rt], ld_tmp));
        } else {
            ops.push(op_un(PcodeOp::IntZExt, self.x[rt], ld_tmp));
        }
        if rel {
            ops.push(self.callother(self.sys_uops.lo_release?, None, &[]));
        }
        let mnem = match (opc, acq, rel) {
            (0, false, false) => "ldadd",
            (0, true, false) => "ldadda",
            (0, false, true) => "ldaddl",
            (0, true, true) => "ldaddal",
            (1, false, false) => "ldclr",
            (1, true, false) => "ldclra",
            (1, false, true) => "ldclrl",
            (1, true, true) => "ldclral",
            (2, false, false) => "ldeor",
            (2, true, false) => "ldeora",
            (2, false, true) => "ldeorl",
            (2, true, true) => "ldeoral",
            (3, false, false) => "ldset",
            (3, true, false) => "ldseta",
            (3, false, true) => "ldsetl",
            (3, true, true) => "ldsetal",
            (_, false, false) => "swp",
            (_, true, false) => "swpa",
            (_, false, true) => "swpl",
            (_, true, true) => "swpal",
        };
        let txt = if exec_only {
            String::new()
        } else {
            format!(
                "{}, {}, [{}]",
                reg_zr_name(rs, is_64),
                reg_zr_name(rt, is_64),
                reg_sp_name(rn)
            )
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }
}
