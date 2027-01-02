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
    pub(super) smc: Option<UserOpId>,
    pub(super) hvc: Option<UserOpId>,
    pub(super) eret: Option<UserOpId>,
    pub(super) wfi: Option<UserOpId>,
    pub(super) wfe: Option<UserOpId>,
    pub(super) yield_op: Option<UserOpId>,
    pub(super) sev: Option<UserOpId>,
    pub(super) sevl: Option<UserOpId>,
    pub(super) udf: Option<UserOpId>,
    pub(super) unk_sysreg_read: Option<UserOpId>,
    pub(super) unk_sysreg_write: Option<UserOpId>,
}

const fn sysreg_key(op0: u16, op1: u16, crn: u16, crm: u16, op2: u16) -> u16 {
    (op0 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2
}

struct SysRegSpec {
    key: u16,
    name: &'static str,
}

const fn sr(key: u16, name: &'static str) -> SysRegSpec {
    SysRegSpec { key, name }
}

/// Complete sorted table of Ghidra 12.2 `AARCH64.sla` named system registers (excluding `fpcr`,
/// `fpsr`, which `aarch64_fp.rs` handles, and asymmetric `0x9828` `dbgdtr{rx,tx}_el0`).
const STANDARD_SYSREGS: &[SysRegSpec] = &[
    sr(0x8004, "dbgbvr0_el1"),
    sr(0x8005, "dbgbcr0_el1"),
    sr(0x8006, "dbgwvr0_el1"),
    sr(0x8007, "dbgwcr0_el1"),
    sr(0x800c, "dbgbvr1_el1"),
    sr(0x800d, "dbgbcr1_el1"),
    sr(0x800e, "dbgwvr1_el1"),
    sr(0x800f, "dbgwcr1_el1"),
    sr(0x8010, "mdccint_el1"),
    sr(0x8012, "mdscr_el1"),
    sr(0x8014, "dbgbvr2_el1"),
    sr(0x8015, "dbgbcr2_el1"),
    sr(0x8016, "dbgwvr2_el1"),
    sr(0x8017, "dbgwcr2_el1"),
    sr(0x801a, "osdtrtx_el1"),
    sr(0x801c, "dbgbvr3_el1"),
    sr(0x801d, "dbgbcr3_el1"),
    sr(0x801e, "dbgwvr3_el1"),
    sr(0x801f, "dbgwcr3_el1"),
    sr(0x8024, "dbgbvr4_el1"),
    sr(0x8025, "dbgbcr4_el1"),
    sr(0x8026, "dbgwvr4_el1"),
    sr(0x8027, "dbgwcr4_el1"),
    sr(0x802c, "dbgbvr5_el1"),
    sr(0x802d, "dbgbcr5_el1"),
    sr(0x802e, "dbgwvr5_el1"),
    sr(0x802f, "dbgwcr5_el1"),
    sr(0x8032, "oseccr_el1"),
    sr(0x8034, "dbgbvr6_el1"),
    sr(0x8035, "dbgbcr6_el1"),
    sr(0x8036, "dbgwvr6_el1"),
    sr(0x8037, "dbgwcr6_el1"),
    sr(0x803c, "dbgbvr7_el1"),
    sr(0x803d, "dbgbcr7_el1"),
    sr(0x803e, "dbgwvr7_el1"),
    sr(0x803f, "dbgwcr7_el1"),
    sr(0x8044, "dbgbvr8_el1"),
    sr(0x8045, "dbgbcr8_el1"),
    sr(0x8046, "dbgwvr8_el1"),
    sr(0x8047, "dbgwcr8_el1"),
    sr(0x804c, "dbgbvr9_el1"),
    sr(0x804d, "dbgbcr9_el1"),
    sr(0x804e, "dbgwvr9_el1"),
    sr(0x804f, "dbgwcr9_el1"),
    sr(0x8054, "dbgbvr10_el1"),
    sr(0x8055, "dbgbcr10_el1"),
    sr(0x8056, "dbgwvr10_el1"),
    sr(0x8057, "dbgwcr10_el1"),
    sr(0x805c, "dbgbvr11_el1"),
    sr(0x805d, "dbgbcr11_el1"),
    sr(0x805e, "dbgwvr11_el1"),
    sr(0x805f, "dbgwcr11_el1"),
    sr(0x8064, "dbgbvr12_el1"),
    sr(0x8065, "dbgbcr12_el1"),
    sr(0x8066, "dbgwvr12_el1"),
    sr(0x8067, "dbgwcr12_el1"),
    sr(0x806c, "dbgbvr13_el1"),
    sr(0x806d, "dbgbcr13_el1"),
    sr(0x806e, "dbgwvr13_el1"),
    sr(0x806f, "dbgwcr13_el1"),
    sr(0x8074, "dbgbvr14_el1"),
    sr(0x8075, "dbgbcr14_el1"),
    sr(0x8076, "dbgwvr14_el1"),
    sr(0x8077, "dbgwcr14_el1"),
    sr(0x807c, "dbgbvr15_el1"),
    sr(0x807d, "dbgbcr15_el1"),
    sr(0x807e, "dbgwvr15_el1"),
    sr(0x807f, "dbgwcr15_el1"),
    sr(0x8080, "mdrar_el1"),
    sr(0x8084, "oslar_el1"),
    sr(0x808c, "oslsr_el1"),
    sr(0x809c, "osdlr_el1"),
    sr(0x80a4, "dbgprcr_el1"),
    sr(0x83c6, "dbgclaimset_el1"),
    sr(0x83ce, "dbgclaimclr_el1"),
    sr(0x83f6, "dbgauthstatus_el1"),
    sr(0x9000, "teecr32_el1"),
    sr(0x9080, "teehbr32_el1"),
    sr(0x9808, "mdccsr_el0"),
    sr(0x9820, "dbgdtr_el0"),
    sr(0xa038, "dbgvcr32_el2"),
    sr(0xc000, "midr_el1"),
    sr(0xc002, "osdtrrx_el1"),
    sr(0xc005, "mpidr_el1"),
    sr(0xc006, "revidr_el1"),
    sr(0xc008, "id_pfr0_el1"),
    sr(0xc009, "id_pfr1_el1"),
    sr(0xc00a, "id_dfr0_el1"),
    sr(0xc00b, "id_afr0_el1"),
    sr(0xc00c, "id_mmfr0_el1"),
    sr(0xc00d, "id_mmfr1_el1"),
    sr(0xc00e, "id_mmfr2_el1"),
    sr(0xc00f, "id_mmfr3_el1"),
    sr(0xc010, "id_isar0_el1"),
    sr(0xc011, "id_isar1_el1"),
    sr(0xc012, "id_isar2_el1"),
    sr(0xc013, "id_isar3_el1"),
    sr(0xc014, "id_isar4_el1"),
    sr(0xc015, "id_isar5_el1"),
    sr(0xc018, "mvfr0_el1"),
    sr(0xc019, "mvfr1_el1"),
    sr(0xc01a, "mvfr2_el1"),
    sr(0xc020, "id_aa64pfr0_el1"),
    sr(0xc021, "id_aa64pfr1_el1"),
    sr(0xc028, "id_aa64dfr0_el1"),
    sr(0xc029, "id_aa64dfr1_el1"),
    sr(0xc02c, "id_aa64afr0_el1"),
    sr(0xc02d, "id_aa64afr1_el1"),
    sr(0xc030, "id_aa64isar0_el1"),
    sr(0xc031, "id_aa64isar1_el1"),
    sr(0xc038, "id_aa64mmfr0_el1"),
    sr(0xc039, "id_aa64mmfr1_el1"),
    sr(0xc080, "sctlr_el1"),
    sr(0xc081, "actlr_el1"),
    sr(0xc082, "cpacr_el1"),
    sr(0xc100, "ttbr0_el1"),
    sr(0xc101, "ttbr1_el1"),
    sr(0xc102, "tcr_el1"),
    sr(0xc200, "spsr_el1"),
    sr(0xc201, "elr_el1"),
    sr(0xc208, "sp_el0"),
    sr(0xc210, "spsel"),
    sr(0xc212, "currentel"),
    sr(0xc288, "afsr0_el1"),
    sr(0xc289, "afsr1_el1"),
    sr(0xc290, "esr_el1"),
    sr(0xc300, "far_el1"),
    sr(0xc3a0, "par_el1"),
    sr(0xc4f1, "pmintenset_el1"),
    sr(0xc4f2, "pmintenclr_el1"),
    sr(0xc510, "mair_el1"),
    sr(0xc518, "amair_el1"),
    sr(0xc600, "vbar_el1"),
    sr(0xc601, "rvbar_el1"),
    sr(0xc602, "rmr_el1"),
    sr(0xc608, "isr_el1"),
    sr(0xc681, "contextidr_el1"),
    sr(0xc684, "tpidr_el1"),
    sr(0xc708, "cntkctl_el1"),
    sr(0xc800, "ccsidr_el1"),
    sr(0xc801, "clidr_el1"),
    sr(0xc804, "gmid_el1"),
    sr(0xc807, "aidr_el1"),
    sr(0xd000, "csselr_el1"),
    sr(0xd801, "ctr_el0"),
    sr(0xd807, "dczid_el0"),
    sr(0xda10, "nzcv"),
    sr(0xda11, "daif"),
    sr(0xda16, "ssbs"),
    sr(0xda28, "dspsr_el0"),
    sr(0xda29, "dlr_el0"),
    sr(0xdce0, "pmcr_el0"),
    sr(0xdce1, "pmcntenset_el0"),
    sr(0xdce2, "pmcntenclr_el0"),
    sr(0xdce3, "pmovsclr_el0"),
    sr(0xdce4, "pmswinc_el0"),
    sr(0xdce5, "pmselr_el0"),
    sr(0xdce6, "pmceid0_el0"),
    sr(0xdce7, "pmceid1_el0"),
    sr(0xdce8, "pmccntr_el0"),
    sr(0xdce9, "pmxevtyper_el0"),
    sr(0xdcea, "pmxevcntr_el0"),
    sr(0xdcf0, "pmuserenr_el0"),
    sr(0xdcf3, "pmovsset_el0"),
    sr(0xde82, "tpidr_el0"),
    sr(0xde83, "tpidrro_el0"),
    sr(0xdf00, "cntfrq_el0"),
    sr(0xdf01, "cntpct_el0"),
    sr(0xdf02, "cntvct_el0"),
    sr(0xdf10, "cntp_tval_el0"),
    sr(0xdf11, "cntp_ctl_el0"),
    sr(0xdf12, "cntp_cval_el0"),
    sr(0xdf18, "cntv_tval_el0"),
    sr(0xdf19, "cntv_ctl_el0"),
    sr(0xdf1a, "cntv_cval_el0"),
    sr(0xdf40, "pmevcntr0_el0"),
    sr(0xdf41, "pmevcntr1_el0"),
    sr(0xdf42, "pmevcntr2_el0"),
    sr(0xdf43, "pmevcntr3_el0"),
    sr(0xdf44, "pmevcntr4_el0"),
    sr(0xdf45, "pmevcntr5_el0"),
    sr(0xdf46, "pmevcntr6_el0"),
    sr(0xdf47, "pmevcntr7_el0"),
    sr(0xdf48, "pmevcntr8_el0"),
    sr(0xdf49, "pmevcntr9_el0"),
    sr(0xdf4a, "pmevcntr10_el0"),
    sr(0xdf4b, "pmevcntr11_el0"),
    sr(0xdf4c, "pmevcntr12_el0"),
    sr(0xdf4d, "pmevcntr13_el0"),
    sr(0xdf4e, "pmevcntr14_el0"),
    sr(0xdf4f, "pmevcntr15_el0"),
    sr(0xdf50, "pmevcntr16_el0"),
    sr(0xdf51, "pmevcntr17_el0"),
    sr(0xdf52, "pmevcntr18_el0"),
    sr(0xdf53, "pmevcntr19_el0"),
    sr(0xdf54, "pmevcntr20_el0"),
    sr(0xdf55, "pmevcntr21_el0"),
    sr(0xdf56, "pmevcntr22_el0"),
    sr(0xdf57, "pmevcntr23_el0"),
    sr(0xdf58, "pmevcntr24_el0"),
    sr(0xdf59, "pmevcntr25_el0"),
    sr(0xdf5a, "pmevcntr26_el0"),
    sr(0xdf5b, "pmevcntr27_el0"),
    sr(0xdf5c, "pmevcntr28_el0"),
    sr(0xdf5d, "pmevcntr29_el0"),
    sr(0xdf5e, "pmevcntr30_el0"),
    sr(0xdf60, "pmevtyper0_el0"),
    sr(0xdf61, "pmevtyper1_el0"),
    sr(0xdf62, "pmevtyper2_el0"),
    sr(0xdf63, "pmevtyper3_el0"),
    sr(0xdf64, "pmevtyper4_el0"),
    sr(0xdf65, "pmevtyper5_el0"),
    sr(0xdf66, "pmevtyper6_el0"),
    sr(0xdf67, "pmevtyper7_el0"),
    sr(0xdf68, "pmevtyper8_el0"),
    sr(0xdf69, "pmevtyper9_el0"),
    sr(0xdf6a, "pmevtyper10_el0"),
    sr(0xdf6b, "pmevtyper11_el0"),
    sr(0xdf6c, "pmevtyper12_el0"),
    sr(0xdf6d, "pmevtyper13_el0"),
    sr(0xdf6e, "pmevtyper14_el0"),
    sr(0xdf6f, "pmevtyper15_el0"),
    sr(0xdf70, "pmevtyper16_el0"),
    sr(0xdf71, "pmevtyper17_el0"),
    sr(0xdf72, "pmevtyper18_el0"),
    sr(0xdf73, "pmevtyper19_el0"),
    sr(0xdf74, "pmevtyper20_el0"),
    sr(0xdf75, "pmevtyper21_el0"),
    sr(0xdf76, "pmevtyper22_el0"),
    sr(0xdf77, "pmevtyper23_el0"),
    sr(0xdf78, "pmevtyper24_el0"),
    sr(0xdf79, "pmevtyper25_el0"),
    sr(0xdf7a, "pmevtyper26_el0"),
    sr(0xdf7b, "pmevtyper27_el0"),
    sr(0xdf7c, "pmevtyper28_el0"),
    sr(0xdf7d, "pmevtyper29_el0"),
    sr(0xdf7e, "pmevtyper30_el0"),
    sr(0xdf7f, "pmccfiltr_el0"),
    sr(0xe000, "vpidr_el2"),
    sr(0xe005, "vmpidr_el2"),
    sr(0xe080, "sctlr_el2"),
    sr(0xe081, "actlr_el2"),
    sr(0xe088, "hcr_el2"),
    sr(0xe089, "mdcr_el2"),
    sr(0xe08a, "cptr_el2"),
    sr(0xe08b, "hstr_el2"),
    sr(0xe08f, "hacr_el2"),
    sr(0xe100, "ttbr0_el2"),
    sr(0xe102, "tcr_el2"),
    sr(0xe108, "vttbr_el2"),
    sr(0xe10a, "vtcr_el2"),
    sr(0xe180, "dacr32_el2"),
    sr(0xe200, "spsr_el2"),
    sr(0xe201, "elr_el2"),
    sr(0xe208, "sp_el1"),
    sr(0xe218, "spsr_irq"),
    sr(0xe219, "spsr_abt"),
    sr(0xe21a, "spsr_und"),
    sr(0xe21b, "spsr_fiq"),
    sr(0xe281, "ifsr32_el2"),
    sr(0xe288, "afsr0_el2"),
    sr(0xe289, "afsr1_el2"),
    sr(0xe290, "esr_el2"),
    sr(0xe298, "fpexc32_el2"),
    sr(0xe300, "far_el2"),
    sr(0xe304, "hpfar_el2"),
    sr(0xe510, "mair_el2"),
    sr(0xe518, "amair_el2"),
    sr(0xe600, "vbar_el2"),
    sr(0xe601, "rvbar_el2"),
    sr(0xe602, "rmr_el2"),
    sr(0xe682, "tpidr_el2"),
    sr(0xe703, "cntvoff_el2"),
    sr(0xe708, "cnthctl_el2"),
    sr(0xe710, "cnthp_tval_el2"),
    sr(0xe711, "cnthp_ctl_el2"),
    sr(0xe712, "cnthp_cval_el2"),
    sr(0xf080, "sctlr_el3"),
    sr(0xf081, "actlr_el3"),
    sr(0xf088, "scr_el3"),
    sr(0xf089, "sder32_el3"),
    sr(0xf08a, "cptr_el3"),
    sr(0xf099, "mdcr_el3"),
    sr(0xf100, "ttbr0_el3"),
    sr(0xf102, "tcr_el3"),
    sr(0xf200, "spsr_el3"),
    sr(0xf201, "elr_el3"),
    sr(0xf208, "sp_el2"),
    sr(0xf288, "afsr0_el3"),
    sr(0xf289, "afsr1_el3"),
    sr(0xf290, "esr_el3"),
    sr(0xf300, "far_el3"),
    sr(0xf510, "mair_el3"),
    sr(0xf518, "amair_el3"),
    sr(0xf600, "vbar_el3"),
    sr(0xf601, "rvbar_el3"),
    sr(0xf602, "rmr_el3"),
    sr(0xf682, "tpidr_el3"),
    sr(0xff10, "cntps_tval_el1"),
    sr(0xff11, "cntps_ctl_el1"),
    sr(0xff12, "cntps_cval_el1"),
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
        // `udf imm16` (`0x0000_0000..=0x0000_ffff`)
        if (word & 0xffff_0000) == 0 {
            let uid = self.sys_uops.udf?;
            let imm16 = u64::from(word & 0xffff);
            let target = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
            let ops = vec![
                self.callother(
                    uid,
                    Some(target),
                    &[
                        const_vn(self.const_sp, imm16, 2),
                        const_vn(self.const_sp, addr.offset, 8),
                    ],
                ),
                op_ctrl(PcodeOp::BranchInd, target),
            ];
            let txt = if exec_only {
                String::new()
            } else {
                format!("{imm16:#x}")
            };
            return Some(self.finish(addr, exec_only, "udf", txt, ops));
        }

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

        // `svc` / `hvc` / `smc` `imm16`
        if (word & 0xffe0_001c) == 0xd400_0000 {
            let (mnem, uid) = match word & 3 {
                1 => ("svc", self.sys_uops.svc?),
                2 => ("hvc", self.sys_uops.hvc?),
                3 => ("smc", self.sys_uops.smc?),
                _ => return None,
            };
            let imm16 = u64::from((word >> 5) & 0xffff);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{imm16:#x}")
            };
            let ops = vec![self.callother(uid, None, &[const_vn(self.const_sp, imm16, 2)])];
            return Some(self.finish(addr, exec_only, mnem, txt, ops));
        }

        // `eret`, `eretaa`, `eretab`
        if matches!(word, 0xd69f_03e0 | 0xd69f_0bff | 0xd69f_0fff) {
            let uid = self.sys_uops.eret?;
            let (mnem, ops) = match word {
                0xd69f_0bff => (
                    "eretaa",
                    vec![
                        self.callother(uid, Some(self.pc), &[const_vn(self.const_sp, 1, 1)]),
                        op_ctrl(PcodeOp::Return, self.pc),
                    ],
                ),
                0xd69f_0fff => (
                    "eretab",
                    vec![
                        self.callother(uid, Some(self.pc), &[const_vn(self.const_sp, 2, 1)]),
                        op_ctrl(PcodeOp::Return, self.pc),
                    ],
                ),
                _ => (
                    "eret",
                    vec![
                        self.callother(uid, Some(self.pc), &[]),
                        op_ctrl(PcodeOp::Return, self.pc),
                    ],
                ),
            };
            return Some(self.finish_static(addr, exec_only, mnem, "", ops));
        }

        // Complete HINT family (`0xd503_201f | (imm7 << 5)`): `yield`/`wfe`/`wfi`/`sev`/`sevl`,
        // PAC hints (`xpaclri`/`pacia*`/`autia*` when `!show_pac`), `bti`, and plain `hint`.
        if (word & 0xffff_f01f) == 0xd503_201f {
            return self.decode_hint(addr, word, exec_only);
        }

        None
    }

    fn decode_hint(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let imm7 = (word >> 5) & 0x7f;
        match imm7 {
            1 => {
                let uid = self.sys_uops.yield_op?;
                Some(self.finish_static(
                    addr,
                    exec_only,
                    "yield",
                    "",
                    vec![self.callother(uid, None, &[])],
                ))
            }
            2 => {
                let uid = self.sys_uops.wfe?;
                Some(self.finish_static(
                    addr,
                    exec_only,
                    "wfe",
                    "",
                    vec![self.callother(uid, None, &[])],
                ))
            }
            3 => {
                let uid = self.sys_uops.wfi?;
                Some(self.finish_static(
                    addr,
                    exec_only,
                    "wfi",
                    "",
                    vec![self.callother(uid, None, &[])],
                ))
            }
            4 => {
                let uid = self.sys_uops.sev?;
                Some(self.finish_static(
                    addr,
                    exec_only,
                    "sev",
                    "",
                    vec![self.callother(uid, None, &[])],
                ))
            }
            5 => {
                let uid = self.sys_uops.sevl?;
                Some(self.finish_static(
                    addr,
                    exec_only,
                    "sevl",
                    "",
                    vec![self.callother(uid, None, &[])],
                ))
            }
            7 | 8 | 10 | 12 | 14 | 24..=31 => {
                if self.show_pac {
                    return None;
                }
                let mnem = match imm7 {
                    7 => "xpaclri",
                    8 => "pacia1716",
                    10 => "pacib1716",
                    12 => "autia1716",
                    14 => "autib1716",
                    24 => "paciaz",
                    25 => "paciasp",
                    26 => "pacibz",
                    27 => "pacibsp",
                    28 => "autiaz",
                    29 => "autiasp",
                    30 => "autibz",
                    _ => "autibsp",
                };
                Some(self.finish_static(addr, exec_only, mnem, "", Vec::new()))
            }
            32..=39 => {
                let txt = match (imm7 >> 1) & 3 {
                    1 => "c",
                    2 => "j",
                    3 => "jc",
                    _ => "",
                };
                Some(self.finish_static(addr, exec_only, "bti", txt, Vec::new()))
            }
            _ => {
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{imm7:#x}")
                };
                Some(self.finish(addr, exec_only, "hint", txt, Vec::new()))
            }
        }
    }

    fn decode_mrs_msr(
        &self,
        addr: Address,
        word: u32,
        is_mrs: bool,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let key = ((word >> 5) & 0xffff) as u16;
        // Never shadow `fpcr`/`fpsr` (`aarch64_fp.rs`) or asymmetric `dbgdtr{rx,tx}_el0`.
        if matches!(key, 0xda20 | 0xda21 | 0x9828) {
            return None;
        }
        let rt = (word & 0x1f) as usize;
        if let Ok(idx) = self.sysregs.binary_search_by_key(&key, |e| e.key) {
            let entry = self.sysregs[idx];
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
            return Some(self.finish(addr, exec_only, mnem, txt, ops));
        }

        // If `key` is a known named sysreg that wasn't present in a custom spec, fall back.
        if STANDARD_SYSREGS
            .binary_search_by_key(&key, |s| s.key)
            .is_ok()
        {
            return None;
        }

        let op0 = u64::from((key >> 14) & 3);
        let op1 = u64::from((key >> 11) & 7);
        let crn = u64::from((key >> 7) & 0xf);
        let crm = u64::from((key >> 3) & 0xf);
        let op2 = u64::from(key & 7);
        let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let (mnem, ops) = if is_mrs {
            let uid = self.sys_uops.unk_sysreg_read?;
            let mut v = Vec::with_capacity(2);
            v.push(self.callother(
                uid,
                Some(tmp),
                &[
                    const_vn(self.const_sp, op0, 1),
                    const_vn(self.const_sp, op1, 1),
                    const_vn(self.const_sp, crn, 1),
                    const_vn(self.const_sp, crm, 1),
                    const_vn(self.const_sp, op2, 1),
                ],
            ));
            if rt < 31 {
                v.push(op_copy(self.x[rt], tmp));
            }
            ("mrs", v)
        } else {
            let uid = self.sys_uops.unk_sysreg_write?;
            let v = vec![self.callother(
                uid,
                Some(tmp),
                &[
                    const_vn(self.const_sp, op0, 1),
                    const_vn(self.const_sp, op1, 1),
                    const_vn(self.const_sp, crn, 1),
                    const_vn(self.const_sp, crm, 1),
                    const_vn(self.const_sp, op2, 1),
                    self.x_or_zero(rt),
                ],
            )];
            ("msr", v)
        };
        let txt = if exec_only {
            String::new()
        } else {
            let sreg = format!("sreg({op0:#x}, {op1:#x}, c{crn:#x}, c{crm:#x}, {op2:#x})");
            if is_mrs {
                format!("{}, {sreg}", reg_zr_name(rt, true))
            } else {
                format!("{sreg}, {}", reg_zr_name(rt, true))
            }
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
