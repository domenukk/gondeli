//! Architecture register and CSR privilege-classification tables and decode-time
//! [`PrivCheckDecoder`] instrumentation for [`crate::priv_guard`].

#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, ArchId, Varnode};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, SleighError, UserOpId,
};

use crate::a64_sys_dec::A64_PRIV_CHECK_USEROP_NAME;
use crate::priv_guard::{PRIV_CHECK_USEROP_NAME, PRIV_META_TRVM_BIT, PRIV_META_TVM_BIT, PrivGuard};

pub(crate) fn split_two_operands(operands: &str) -> (String, String) {
    let mut parts = operands.splitn(2, ',');
    let first = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let second = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    (first, second)
}

pub(crate) fn is_x86_ctrl_or_debug_reg(name: &str) -> bool {
    matches!(
        name,
        "cr0" | "cr2" | "cr3" | "cr4" | "cr8" | "dr0" | "dr1" | "dr2" | "dr3" | "dr6" | "dr7"
    )
}

pub(crate) fn is_explicit_a64_priv_reg(lower: &str) -> bool {
    lower.ends_with("_el1")
        || lower.ends_with("_el2")
        || lower.ends_with("_el3")
        || lower.ends_with("_el12")
        || lower.ends_with("_el02")
        || lower.starts_with("icc_")
        || lower.starts_with("ich_")
        || lower.starts_with("sctlr")
        || lower.starts_with("ttbr")
        || lower.starts_with("vbar")
        || matches!(lower, "currentel" | "spsel" | "scr_el3" | "hcr_el2")
}

pub(crate) fn is_explicit_rv_priv_csr(lower: &str) -> bool {
    matches!(
        lower,
        "satp" | "sstatus" | "mstatus" | "hstatus" | "hgatp" | "stvec" | "mtvec" | "sepc" | "mepc"
    ) || lower.starts_with("pmpcfg")
        || lower.starts_with("pmpaddr")
}

pub(crate) fn a64_tlbi_min_el(op: &str) -> u8 {
    if op.contains("e3") {
        3
    } else if op.contains("e2") || op.contains("s12e1") || op.contains("ipas2") {
        2
    } else {
        1
    }
}

pub(crate) fn is_a64_readonly_sysreg(reg: &str, priv_level: u8) -> bool {
    if reg == "tpidrro_el0" {
        return priv_level == 0;
    }
    if reg == "cntfrq_el0" {
        return priv_level < 3;
    }
    matches!(
        reg,
        "currentel"
            | "midr_el1"
            | "mpidr_el1"
            | "revidr_el1"
            | "ctr_el0"
            | "dczid_el0"
            | "clidr_el1"
            | "ccsidr_el1"
            | "ccsidr2_el1"
            | "aidr_el1"
            | "rvbar_el1"
            | "rvbar_el2"
            | "rvbar_el3"
            | "isr_el1"
            | "icc_iar0_el1"
            | "icc_iar1_el1"
            | "icc_hppir0_el1"
            | "icc_hppir1_el1"
            | "icc_rpr_el1"
            | "cntpct_el0"
            | "cntvct_el0"
            | "cntpctss_el0"
            | "cntvctss_el0"
            | "rndr"
            | "rndrrs"
    ) || reg.starts_with("id_aa64")
        || reg.starts_with("id_pfr")
        || reg.starts_with("id_dfr")
        || reg.starts_with("id_afr")
        || reg.starts_with("id_mmfr")
        || reg.starts_with("id_isar")
        || reg.starts_with("mvfr")
}

pub(crate) fn a64_sysreg_min_el(reg: &str, allow_el0_cnt: bool) -> u8 {
    if matches!(
        reg,
        "nzcv"
            | "fpcr"
            | "fpsr"
            | "tpidr_el0"
            | "tpidrro_el0"
            | "ctr_el0"
            | "dczid_el0"
            | "rndr"
            | "rndrrs"
            | "scxtnum_el0"
            | "dit"
            | "ssbs"
            | "tco"
    ) {
        return 0;
    }
    if matches!(
        reg,
        "cntfrq_el0" | "cntpct_el0" | "cntvct_el0" | "cntpctss_el0" | "cntvctss_el0"
    ) {
        return if allow_el0_cnt { 0 } else { 1 };
    }
    if reg.ends_with("_el3") || reg.ends_with("_el30") {
        return 3;
    }
    if reg.ends_with("_el2")
        || reg.ends_with("_el20")
        || reg.ends_with("_el12")
        || reg.ends_with("_el02")
        || reg.starts_with("ich_")
        || reg == "sp_el2"
    {
        return 2;
    }
    if reg.ends_with("_el1")
        || reg.ends_with("_el10")
        || reg.ends_with("_el01")
        || reg.starts_with("icc_")
        || reg.starts_with("sctlr")
        || reg.starts_with("ttbr")
        || reg.starts_with("tcr")
        || reg.starts_with("vbar")
        || reg.starts_with("mair")
        || reg.starts_with("esr")
        || reg.starts_with("far")
        || reg.starts_with("elr")
        || reg.starts_with("spsr")
        || reg.starts_with("cpacr")
        || reg.starts_with("contextidr")
        || matches!(
            reg,
            "currentel"
                | "spsel"
                | "daif"
                | "daifset"
                | "daifclr"
                | "pan"
                | "uao"
                | "allint"
                | "sp_el0"
                | "sp_el1"
        )
    {
        return 1;
    }
    if let Some(op1) = parse_a64_generic_sysreg_op1(reg) {
        return match op1 {
            0..=2 => 1,
            3 => {
                if reg == "s3_3_c4_c2_1" {
                    1
                } else {
                    0
                }
            }
            4..=5 => 2,
            _ => 3,
        };
    }
    // Fail closed for unrecognized system registers.
    1
}

pub(crate) fn parse_a64_generic_sysreg_op1(reg: &str) -> Option<u8> {
    let rest = reg.strip_prefix('s')?;
    let mut parts = rest.split('_');
    let _op0 = parse_single_digit_u8(parts.next()?)?;
    parse_single_digit_u8(parts.next()?)
}

fn parse_single_digit_u8(s: &str) -> Option<u8> {
    let [b] = s.as_bytes() else {
        return None;
    };
    b.is_ascii_digit().then_some(b - b'0')
}

pub(crate) fn is_a64_tvm_reg(reg: &str) -> bool {
    matches!(
        reg,
        "sctlr_el1"
            | "ttbr0_el1"
            | "ttbr1_el1"
            | "tcr_el1"
            | "esr_el1"
            | "far_el1"
            | "afsr0_el1"
            | "afsr1_el1"
            | "mair_el1"
            | "amair_el1"
            | "contextidr_el1"
    )
}

pub(crate) fn parse_rv_csr_num(csr: &str) -> Option<u16> {
    let raw = if let Some(hex) = csr.strip_prefix("0x") {
        u16::from_str_radix(hex, 16)
    } else {
        csr.parse::<u16>()
    };
    match raw {
        Ok(v) if v <= 0x0fff => Some(v),
        Ok(_v) => None,
        Err(_err) => None,
    }
}

pub(crate) fn rv_named_csr_policy(csr: &str) -> (u8, bool) {
    let read_only = matches!(
        csr,
        "mvendorid"
            | "marchid"
            | "mimpid"
            | "mhartid"
            | "mconfigptr"
            | "cycle"
            | "cycleh"
            | "time"
            | "timeh"
            | "instret"
            | "instreth"
            | "hgeip"
            | "vtype"
            | "vlenb"
    );
    let min_priv = if matches!(
        csr,
        "fflags"
            | "frm"
            | "fcsr"
            | "vstart"
            | "vxsat"
            | "vxrm"
            | "vcsr"
            | "vl"
            | "vtype"
            | "vlenb"
            | "cycle"
            | "cycleh"
            | "time"
            | "timeh"
            | "instret"
            | "instreth"
            | "seed"
    ) {
        0
    } else if matches!(
        csr,
        "satp"
            | "sstatus"
            | "sedeleg"
            | "sideleg"
            | "sie"
            | "stvec"
            | "scounteren"
            | "sscratch"
            | "sepc"
            | "scause"
            | "stval"
            | "sip"
            | "senvcfg"
            | "scontext"
            | "stimecmp"
            | "stimecmph"
            | "siselect"
            | "sireg"
            | "stopei"
            | "stopi"
    ) {
        1
    } else if matches!(
        csr,
        "hstatus"
            | "hedeleg"
            | "hideleg"
            | "hie"
            | "htimedelta"
            | "htimedeltah"
            | "hcounteren"
            | "hgeie"
            | "htval"
            | "hip"
            | "hvip"
            | "htinst"
            | "hgeip"
            | "henvcfg"
            | "henvcfgh"
            | "hgatp"
            | "hcontext"
    ) || csr.starts_with("vs")
    {
        2
    } else if matches!(
        csr,
        "mstatus"
            | "mstatush"
            | "misa"
            | "medeleg"
            | "mideleg"
            | "mie"
            | "mtvec"
            | "mcounteren"
            | "mscratch"
            | "mepc"
            | "mcause"
            | "mtval"
            | "mip"
            | "mtinst"
            | "mtval2"
            | "menvcfg"
            | "menvcfgh"
            | "mseccfg"
            | "mvendorid"
            | "marchid"
            | "mimpid"
            | "mhartid"
            | "mconfigptr"
            | "mcountinhibit"
            | "tselect"
            | "dcsr"
            | "dpc"
    ) || csr.starts_with("pmp")
        || csr.starts_with("mcycle")
        || csr.starts_with("minstret")
        || csr.starts_with("mhpm")
        || csr.starts_with("tdata")
        || csr.starts_with("dscratch")
    {
        3
    } else {
        // Fail closed for unrecognized CSRs.
        1
    };
    (min_priv, read_only)
}

/// Thin [`Decoder`] wrapper that prepends a lightweight [`PRIV_CHECK_USEROP_NAME`] `CALLOTHER`
/// only to instructions that can violate [`PrivGuard`] at some privilege level, keeping >99% of
/// instructions untouched so Tier-1/Tier-2 JIT runs at full speed across all privilege levels.
pub(crate) struct PrivCheckDecoder {
    inner: Arc<dyn Decoder>,
    isa: IsaInfo,
    digest: [u8; 32],
    priv_chk_uid: UserOpId,
    const_space: AddressSpaceId,
    reg_space: AddressSpaceId,
    priv_reg_offsets: Vec<u64>,
}

impl PrivCheckDecoder {
    /// Wrap `inner` when its architecture is guarded by [`PrivGuard`] and it does not already
    /// provide [`A64_PRIV_CHECK_USEROP_NAME`] or [`PRIV_CHECK_USEROP_NAME`].
    #[must_use]
    pub(crate) fn wrap(inner: Arc<dyn Decoder>) -> Arc<dyn Decoder> {
        let base_isa = inner.isa_info();
        if !matches!(
            base_isa.arch,
            ArchId::X86
                | ArchId::X86_64
                | ArchId::Aarch64
                | ArchId::Riscv32
                | ArchId::Riscv64
                | ArchId::Arm
                | ArchId::Thumb
        ) {
            return inner;
        }
        if base_isa
            .user_ops
            .iter()
            .any(|n| n == A64_PRIV_CHECK_USEROP_NAME || n == PRIV_CHECK_USEROP_NAME)
        {
            return inner;
        }
        let mut isa = base_isa.clone();
        let uid = isa
            .user_ops
            .iter()
            .position(|n| n == PRIV_CHECK_USEROP_NAME)
            .unwrap_or_else(|| {
                let idx = isa.user_ops.len();
                isa.user_ops.push(PRIV_CHECK_USEROP_NAME.to_string());
                idx
            }) as u32;
        let const_space = isa.const_space;
        let reg_space = isa.registers.register_space();
        let priv_reg_offsets = collect_priv_reg_offsets(&isa);
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-priv-check-dec-v1\0");
        h.update(&inner.spec_digest());
        let digest = *h.finalize().as_bytes();
        Arc::new(Self {
            inner,
            isa,
            digest,
            priv_chk_uid: UserOpId(uid),
            const_space,
            reg_space,
            priv_reg_offsets,
        })
    }

    #[inline]
    fn touches_priv_reg(&self, d: &DecodedInst) -> bool {
        if self.priv_reg_offsets.is_empty() {
            return false;
        }
        for inst in &d.ops {
            if let Some(out) = inst.output
                && out.space == self.reg_space
                && self.priv_reg_offsets.binary_search(&out.offset).is_ok()
            {
                return true;
            }
            for &inp in &inst.inputs {
                if inp.space == self.reg_space
                    && self.priv_reg_offsets.binary_search(&inp.offset).is_ok()
                {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn may_need_priv_check(&self, d: &DecodedInst) -> bool {
        if d.ops.iter().any(|op| op.op == PcodeOp::CallOther) {
            return true;
        }
        if may_be_priv_mnemonic(self.isa.arch, &d.mnemonic, &d.operands_text, d.len) {
            return true;
        }
        self.touches_priv_reg(d)
    }
}

impl Decoder for PrivCheckDecoder {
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
        let mut d = self.inner.decode(addr, bytes, ctx)?;
        if !self.may_need_priv_check(&d) {
            return Ok(d);
        }
        let meta = compute_priv_meta(&self.isa, &d);
        if meta != 0 {
            d.ops.insert(
                0,
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![
                        Varnode {
                            space: self.const_space,
                            offset: u64::from(self.priv_chk_uid.0),
                            size: 4,
                        },
                        Varnode {
                            space: self.const_space,
                            offset: meta,
                            size: 8,
                        },
                    ],
                    target_space: None,
                    user_op: Some(self.priv_chk_uid),
                },
            );
        }
        Ok(d)
    }
}

fn collect_priv_reg_offsets(isa: &IsaInfo) -> Vec<u64> {
    let mut offsets = Vec::new();
    for reg in isa.registers.all() {
        let lower = reg.name.to_ascii_lowercase();
        let is_priv = match isa.arch {
            ArchId::X86 | ArchId::X86_64 => is_x86_ctrl_or_debug_reg(&lower),
            ArchId::Aarch64 => is_explicit_a64_priv_reg(&lower),
            ArchId::Riscv32 | ArchId::Riscv64 => is_explicit_rv_priv_csr(&lower),
            _ => false,
        };
        if is_priv {
            offsets.push(reg.offset);
        }
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

#[inline]
fn starts_with_ci(s: &str, prefix: &[u8]) -> bool {
    s.len() >= prefix.len() && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix)
}

#[inline]
fn contains_x86_ctrl_or_debug_hint(operands: &str) -> bool {
    let bytes = operands.as_bytes();
    if bytes.len() < 3 {
        return false;
    }
    for w in bytes.windows(3) {
        if (w[0] == b'c' || w[0] == b'C' || w[0] == b'd' || w[0] == b'D')
            && (w[1] == b'r' || w[1] == b'R')
            && w[2].is_ascii_digit()
        {
            return true;
        }
    }
    false
}

#[inline]
fn may_be_priv_mnemonic(arch: ArchId, mnemonic: &str, operands: &str, len: u8) -> bool {
    let m = mnemonic.trim();
    match arch {
        ArchId::Riscv32 | ArchId::Riscv64 => {
            starts_with_ci(m, b"csr")
                || starts_with_ci(m, b"sfence")
                || starts_with_ci(m, b"sinval")
                || starts_with_ci(m, b"hfence")
                || starts_with_ci(m, b"hinval")
                || m.eq_ignore_ascii_case("mret")
                || m.eq_ignore_ascii_case("dret")
                || m.eq_ignore_ascii_case("sret")
                || m.eq_ignore_ascii_case("wfi")
        }
        ArchId::Arm | ArchId::Thumb => {
            starts_with_ci(m, b"rfe")
                || starts_with_ci(m, b"srs")
                || starts_with_ci(m, b"cps")
                || m.eq_ignore_ascii_case("smc")
                || m.eq_ignore_ascii_case("hvc")
                || m.eq_ignore_ascii_case("eret")
                || m.eq_ignore_ascii_case("wfi")
                || m.eq_ignore_ascii_case("wfe")
                || m.eq_ignore_ascii_case("mcr")
                || m.eq_ignore_ascii_case("mrc")
                || m.eq_ignore_ascii_case("mcrr")
                || m.eq_ignore_ascii_case("mrrc")
                || m.eq_ignore_ascii_case("msr")
                || m.eq_ignore_ascii_case("mrs")
        }
        ArchId::X86 | ArchId::X86_64 => {
            if m.is_empty() {
                return len == 1;
            }
            if m.eq_ignore_ascii_case("mov") || starts_with_ci(m, b"mov ") {
                return contains_x86_ctrl_or_debug_hint(operands);
            }
            let first = m.as_bytes()[0].to_ascii_lowercase();
            matches!(
                first,
                b'c' | b'e'
                    | b'g'
                    | b'h'
                    | b'i'
                    | b'l'
                    | b'm'
                    | b'o'
                    | b'r'
                    | b's'
                    | b'v'
                    | b'w'
                    | b'x'
            ) && (starts_with_ci(m, b"inv")
                || starts_with_ci(m, b"ins")
                || starts_with_ci(m, b"out")
                || starts_with_ci(m, b"iret")
                || starts_with_ci(m, b"rdmsr")
                || starts_with_ci(m, b"wrmsr")
                || starts_with_ci(m, b"vm")
                || starts_with_ci(m, b"monitor")
                || starts_with_ci(m, b"mwait")
                || starts_with_ci(m, b"eret")
                || m.eq_ignore_ascii_case("in")
                || m.eq_ignore_ascii_case("hlt")
                || m.eq_ignore_ascii_case("halt")
                || m.eq_ignore_ascii_case("sysret")
                || m.eq_ignore_ascii_case("sysexit")
                || m.eq_ignore_ascii_case("swapgs")
                || m.eq_ignore_ascii_case("lgdt")
                || m.eq_ignore_ascii_case("lidt")
                || m.eq_ignore_ascii_case("lldt")
                || m.eq_ignore_ascii_case("ltr")
                || m.eq_ignore_ascii_case("lmsw")
                || m.eq_ignore_ascii_case("clts")
                || m.eq_ignore_ascii_case("cli")
                || m.eq_ignore_ascii_case("sti")
                || m.eq_ignore_ascii_case("rsm")
                || m.eq_ignore_ascii_case("wbinvd")
                || m.eq_ignore_ascii_case("wbnoinvd")
                || m.eq_ignore_ascii_case("clgi")
                || m.eq_ignore_ascii_case("stgi")
                || m.eq_ignore_ascii_case("skinit")
                || m.eq_ignore_ascii_case("rdpmc")
                || m.eq_ignore_ascii_case("xsetbv"))
        }
        ArchId::Aarch64 => {
            m.eq_ignore_ascii_case("eret")
                || m.eq_ignore_ascii_case("eretaa")
                || m.eq_ignore_ascii_case("eretab")
                || m.eq_ignore_ascii_case("smc")
                || m.eq_ignore_ascii_case("hvc")
                || m.eq_ignore_ascii_case("wfi")
                || m.eq_ignore_ascii_case("wfe")
                || m.eq_ignore_ascii_case("sys")
                || m.eq_ignore_ascii_case("sysl")
                || m.eq_ignore_ascii_case("at")
                || m.eq_ignore_ascii_case("tlbi")
                || m.eq_ignore_ascii_case("ic")
                || m.eq_ignore_ascii_case("dc")
                || m.eq_ignore_ascii_case("msr")
                || m.eq_ignore_ascii_case("mrs")
        }
        _ => false,
    }
}

fn compute_priv_meta(isa: &IsaInfo, d: &DecodedInst) -> u64 {
    let base = PrivGuard::new();
    let mut deny_no_cnt = 0u64;
    for el in 0..=3u8 {
        if base.check_decoded(isa, el, d).is_err() {
            deny_no_cnt |= 1u64 << el;
        }
    }
    if isa.arch != ArchId::Aarch64 {
        return deny_no_cnt | (deny_no_cnt << 4);
    }
    let with_cnt = PrivGuard {
        allow_el0_cnt: true,
        ..base
    };
    let mut deny_with_cnt = 0u64;
    for el in 0..=3u8 {
        if with_cnt.check_decoded(isa, el, d).is_err() {
            deny_with_cnt |= 1u64 << el;
        }
    }
    let mut meta = deny_no_cnt | (deny_with_cnt << 4);
    let tvm_guard = PrivGuard {
        trap_tvm: true,
        ..base
    };
    if tvm_guard.check_decoded(isa, 1, d).is_err() {
        meta |= PRIV_META_TVM_BIT;
    }
    let trvm_guard = PrivGuard {
        trap_trvm: true,
        ..base
    };
    if trvm_guard.check_decoded(isa, 1, d).is_err() {
        meta |= PRIV_META_TRVM_BIT;
    }
    meta
}
