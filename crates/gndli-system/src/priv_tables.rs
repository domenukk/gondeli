//! Architecture register and CSR privilege-classification tables for [`crate::priv_guard`].

#![forbid(unsafe_code)]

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
