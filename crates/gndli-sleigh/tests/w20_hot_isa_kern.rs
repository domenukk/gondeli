// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 20 Track 5 differential `.sla` parity and zero-collision tests for kernel-hot
//! `aarch64` and `riscv64` `hot_isa` pre-decoders.

#![forbid(unsafe_code)]

#[path = "common/pcode_eval.rs"]
mod pcode_eval;

use std::env;
use std::path::Path;

use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE};
use gndli_sleigh::{CompileConfig, CompiledIsa, LanguageRegistry, PcodeOp};

use pcode_eval::{ParityCheckOpts, assert_hot_matches_ref};

fn load_registry() -> Option<LanguageRegistry> {
    let sla_dir = env::var_os("GONDELI_GHIDRA_SLA_DIR")?;
    let mut reg = LanguageRegistry::new();
    reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");
    Some(reg)
}

fn check_a64_word(
    label: &str,
    a64_ref: &CompiledIsa,
    a64_hot: &CompiledIsa,
    a64_exec: &CompiledIsa,
    addr: Address,
    word: u32,
) {
    let ctx = a64_ref.default_context();
    let raw = word.to_le_bytes();
    let h = a64_hot
        .decode_hot_only(addr, &raw, ctx)
        .unwrap_or_else(|| panic!("{label}: expected aarch64 hot_isa hit for {word:#010x}"));
    let r = a64_ref
        .decode(addr, &raw, ctx)
        .unwrap_or_else(|e| panic!("{label}: ref decode failed for {word:#010x}: {e}"));
    assert_hot_matches_ref(
        label,
        a64_ref.info(),
        addr,
        &raw,
        &h,
        &r,
        ParityCheckOpts {
            check_display: true,
            is_rv: false,
        },
    );
    let e = a64_exec
        .decode_hot_only(addr, &raw, ctx)
        .unwrap_or_else(|| panic!("{label}: expected exec_only hot_isa hit for {word:#010x}"));
    assert!(e.mnemonic.is_empty() && e.operands_text.is_empty());
    assert_hot_matches_ref(
        label,
        a64_ref.info(),
        addr,
        &raw,
        &e,
        &r,
        ParityCheckOpts {
            check_display: false,
            is_rv: false,
        },
    );
}

fn check_rv64_bytes(
    label: &str,
    rv_ref: &CompiledIsa,
    rv_hot: &CompiledIsa,
    rv_exec: &CompiledIsa,
    addr: Address,
    raw: &[u8],
) {
    let ctx = rv_ref.default_context();
    let h = rv_hot
        .decode_hot_only(addr, raw, ctx)
        .unwrap_or_else(|| panic!("{label}: expected riscv64 hot_isa hit for {raw:02x?}"));
    let r = rv_ref
        .decode(addr, raw, ctx)
        .unwrap_or_else(|e| panic!("{label}: ref decode failed for {raw:02x?}: {e}"));
    assert_hot_matches_ref(
        label,
        rv_ref.info(),
        addr,
        raw,
        &h,
        &r,
        ParityCheckOpts {
            check_display: true,
            is_rv: true,
        },
    );
    let e = rv_exec
        .decode_hot_only(addr, raw, ctx)
        .unwrap_or_else(|| panic!("{label}: expected exec_only hot_isa hit for {raw:02x?}"));
    assert!(e.mnemonic.is_empty() && e.operands_text.is_empty());
    assert_hot_matches_ref(
        label,
        rv_ref.info(),
        addr,
        raw,
        &e,
        &r,
        ParityCheckOpts {
            check_display: false,
            is_rv: true,
        },
    );
}

#[test]
fn aarch64_w20_kernel_encodings_sla_parity() {
    let Some(reg) = load_registry() else {
        return;
    };
    let sla_dir = env::var_os("GONDELI_GHIDRA_SLA_DIR").expect("sla_dir");
    let a64_ref = reg
        .load_language_with_config("AARCH64:LE:64:v8A", None, true)
        .expect("a64 ref");
    let a64_hot = a64_ref.with_hot_isa(true);
    let a64_sla = std::fs::read(Path::new(&sla_dir).join("AARCH64/data/languages/AARCH64.sla"))
        .expect("read AARCH64.sla");
    let a64_exec = CompiledIsa::from_sla_bytes_exec_only(
        &a64_sla,
        CompileConfig {
            arch: Some(ArchId::Aarch64),
            processor_spec: a64_ref.processor_spec().cloned(),
            ..CompileConfig::default()
        },
    )
    .expect("a64 exec_only");
    let addr = Address::new(DEFAULT_RAM_SPACE, 0xffff_8000_8001_0000);

    // 1. `ccmp` / `ccmn` (32/64, reg & imm, all 16 conditions, zero regs, nzcv masks).
    for sf in [0u32, 1] {
        for op in [0u32, 1] {
            for is_imm in [0u32, 1] {
                for cond in 0u32..16 {
                    let nzcv = (cond ^ 0x5) & 0xf;
                    let rm_or_imm = if is_imm != 0 { (cond + 7) & 0x1f } else { 3 };
                    let rn = if cond % 5 == 0 { 31 } else { 2 };
                    let w = (sf << 31)
                        | (op << 30)
                        | (1 << 29)
                        | (0x1a << 24)
                        | (2 << 21)
                        | (rm_or_imm << 16)
                        | (cond << 12)
                        | (is_imm << 11)
                        | (rn << 5)
                        | nzcv;
                    check_a64_word("a64_ccmp_ccmn", &a64_ref, &a64_hot, &a64_exec, addr, w);
                }
            }
        }
    }

    // 2. Extended-register `add`/`adds`/`cmn`/`sub`/`subs`/`cmp` (32/64, all 8 options, shifts 0..=4).
    for sf in [0u32, 1] {
        for op in [0u32, 1] {
            for s in [0u32, 1] {
                for opt in 0u32..8 {
                    for imm3 in [0u32, 1, 4] {
                        for (rd, rn) in [(0u32, 1u32), (31, 1), (0, 31), (31, 31)] {
                            let w = (sf << 31)
                                | (op << 30)
                                | (s << 29)
                                | (0x59 << 21)
                                | (2 << 16)
                                | (opt << 13)
                                | (imm3 << 10)
                                | (rn << 5)
                                | rd;
                            check_a64_word("a64_extreg", &a64_ref, &a64_hot, &a64_exec, addr, w);
                        }
                    }
                }
            }
        }
    }
    // `imm3 > 4` is unallocated and must NOT match hot_isa.
    let bad_ext = (1u32 << 31) | (0x59 << 21) | (2 << 16) | (2 << 13) | (5 << 10) | (1 << 5);
    assert!(
        a64_hot
            .decode_hot_only(addr, &bad_ext.to_le_bytes(), a64_ref.default_context())
            .is_none()
    );

    // 3. DP1: `rbit`, `rev16`, `rev`, `rev32`, `clz`, `cls` (32/64, incl. zr).
    for &(sf, opc) in &[
        (0u32, 0u32),
        (1, 0),
        (0, 1),
        (1, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (0, 4),
        (1, 4),
        (0, 5),
        (1, 5),
    ] {
        for (rd, rn) in [(0u32, 1u32), (5, 31), (31, 4)] {
            let w = (sf << 31) | 0x5ac0_0000 | (opc << 10) | (rn << 5) | rd;
            check_a64_word("a64_dp1", &a64_ref, &a64_hot, &a64_exec, addr, w);
        }
    }

    // 4. Add/sub with carry: `adc`/`adcs`/`sbc`/`sbcs`/`ngc`/`ngcs` (32/64, incl. `rd == 31`).
    for sf in [0u32, 1] {
        for op in [0u32, 1] {
            for s in [0u32, 1] {
                for (rd, rn, rm) in [
                    (0u32, 1u32, 2u32),
                    (3, 31, 4),
                    (5, 6, 31),
                    (31, 1, 2),
                    (31, 31, 4),
                ] {
                    let w = (sf << 31)
                        | (op << 30)
                        | (s << 29)
                        | 0x1a00_0000
                        | (rm << 16)
                        | (rn << 5)
                        | rd;
                    if s == 1 && rd == 31 {
                        let ctx = a64_ref.default_context();
                        let raw = w.to_le_bytes();
                        assert!(a64_hot.decode_hot_only(addr, &raw, ctx).is_none());
                        assert_eq!(
                            a64_hot.decode(addr, &raw, ctx).expect("hot"),
                            a64_ref.decode(addr, &raw, ctx).expect("ref")
                        );
                    } else {
                        check_a64_word("a64_adc_sbc", &a64_ref, &a64_hot, &a64_exec, addr, w);
                    }
                }
            }
        }
    }

    // 5. `udiv` / `sdiv` (32/64, incl. zero divisor `rm=31`).
    for sf in [0u32, 1] {
        for is_s in [0u32, 1] {
            for (rd, rn, rm) in [(2u32, 3u32, 4u32), (2, 3, 31), (31, 3, 4)] {
                let w = (sf << 31) | 0x1ac0_0800 | (rm << 16) | (is_s << 10) | (rn << 5) | rd;
                check_a64_word("a64_div", &a64_ref, &a64_hot, &a64_exec, addr, w);
            }
        }
    }

    // 6. DP3: `madd`/`msub`/`mneg`/`smaddl`/`smull`/`smsubl`/`smnegl`/`smulh`/`umaddl`/`umull`/`umsubl`/`umnegl`/`umulh`.
    let dp3_words: &[u32] = &[
        0x1b02_0c20, // madd w0, w1, w2, w3
        0x9b02_0c20, // madd x0, x1, x2, x3
        0x1b02_8c20, // msub w0, w1, w2, w3
        0x9b02_8c20, // msub x0, x1, x2, x3
        0x1b02_fc20, // mneg w0, w1, w2
        0x9b02_fc20, // mneg x0, x1, x2
        0x9b22_0c20, // smaddl x0, w1, w2, x3
        0x9b22_7c20, // smull x0, w1, w2
        0x9b22_8c20, // smsubl x0, w1, w2, x3
        0x9b22_fc20, // smnegl x0, w1, w2
        0x9b42_7c20, // smulh x0, x1, x2
        0x9b42_0020, // smulh x0, x1, x2 (ra=0)
        0x9ba2_0c20, // umaddl x0, w1, w2, x3
        0x9ba2_7c20, // umull x0, w1, w2
        0x9ba2_8c20, // umsubl x0, w1, w2, x3
        0x9ba2_fc20, // umnegl x0, w1, w2
        0x9bc2_7c20, // umulh x0, x1, x2
        0x9bc2_7c3f, // umulh xzr, x1, x2
    ];
    for &w in dp3_words {
        check_a64_word("a64_dp3", &a64_ref, &a64_hot, &a64_exec, addr, w);
    }

    // 7. `bfm` / `bfxil` (`opc == 1`, 32/64).
    for &(sf, immr, imms) in &[
        (0u32, 27u32, 15u32),
        (0, 1, 0),
        (0, 0, 7),
        (0, 4, 15),
        (0, 0, 31),
        (1, 4, 2),
        (1, 63, 0),
        (1, 0, 31),
        (1, 8, 23),
        (1, 0, 63),
    ] {
        for (rd, rn) in [(2u32, 1u32), (2, 31), (31, 1)] {
            let w = (sf << 31)
                | 0x3300_0000
                | (sf << 22)
                | (immr << 16)
                | (imms << 10)
                | (rn << 5)
                | rd;
            check_a64_word("a64_bfm_bfxil", &a64_ref, &a64_hot, &a64_exec, addr, w);
        }
    }

    // 8. `ldtr*`/`sttr*` & `ldursb`/`ldursh` + `udf`/`smc`/`hvc` + `mov` bitmask-imm alias.
    let misc_words: &[u32] = &[
        0xb800_0801, // sttr w1, [x0]
        0xb840_0821, // ldtr w1, [x1]
        0xf81f_8820, // sttr x0, [x1, #-0x8]
        0xf85f_8820, // ldtr x0, [x1, #-0x8]
        0x3800_4820, // sttrb w0, [x1, #0x4]
        0x3840_4820, // ldtrb w0, [x1, #0x4]
        0x3880_4820, // ldtrsb x0, [x1, #0x4]
        0x7800_4820, // sttrh w0, [x1, #0x4]
        0x7840_4820, // ldtrh w0, [x1, #0x4]
        0x7880_4820, // ldtrsh x0, [x1, #0x4]
        0xb880_4820, // ldtrsw x0, [x1, #0x4]
        0x3880_4020, // ldursb x0, [x1, #0x4]
        0x7880_4020, // ldursh x0, [x1, #0x4]
        0x0000_0000, // udf #0
        0x0000_dead, // udf #0xdead
        0xd400_0002, // hvc #0
        0xd400_0022, // hvc #1
        0xd400_0003, // smc #0
        0xd400_0043, // smc #2
        0xb200_03e1, // mov x1, #0x100000001 (N=0, imms=0, rn=31 bitmask-imm alias)
        0x3200_03e0, // mov w0, #0x1 (32-bit, immr=0 < 32)
        0x3200_03ff, // mov wsp, #0x1 (32-bit, immr=0 < 32)
        0x3220_03e0, // orr w0, wzr, #0x1 (32-bit, immr=32 >= 32 — NOT mov!)
        0x323f_03e0, // orr w0, wzr, #0x2 (32-bit, immr=63 >= 32 — NOT mov!)
        0x3220_03ff, // orr wsp, wzr, #0x1 (32-bit, immr=32 >= 32 — NOT mov!)
        0x2a02_07e0, // mov w0, w2, LSL #0x1 (shifted orr alias)
        0x2a42_03e0, // mov w0, w2, LSR #0x0 (zero-imm non-LSL shifted orr alias)
        0xaa10_53f8, // mov x24, x16, LSL #0x14 (64-bit shifted orr alias)
        0x2ac2_0be1, // mov w1, w2, ROR #0x2 (ROR shifted orr alias)
    ];
    for &w in misc_words {
        check_a64_word("a64_misc", &a64_ref, &a64_hot, &a64_exec, addr, w);
    }
    // Unallocated `S=1` conditional-select words must NOT match `csel` hot_isa.
    for bad_csel in [0xfa83_b2dau32, 0x7a80_0000u32] {
        assert!(
            a64_hot
                .decode_hot_only(addr, &bad_csel.to_le_bytes(), a64_ref.default_context())
                .is_none(),
            "S=1 unallocated csel {bad_csel:#010x} must not hit hot_isa"
        );
    }

    // 9. Exhaustive sweep of ALL 128 HINT encodings (`0xd503_201f | (imm7 << 5)`).
    for imm7 in 0u32..128 {
        let w = 0xd503_201f | (imm7 << 5);
        check_a64_word("a64_hint_all128", &a64_ref, &a64_hot, &a64_exec, addr, w);
    }

    // 10. Named & unknown `sreg(...)` `mrs`/`msr` encodings (excl. `fpcr`/`fpsr` & `0x9828`).
    let sysreg_words: &[u32] = &[
        0xd530_00a3, // mrs x3, dbgbcr0_el1
        0xd510_00a5, // msr dbgbcr0_el1, x5
        0xd538_0421, // mrs x1, id_aa64pfr1_el1
        0xd538_0720, // mrs x0, id_aa64mmfr1_el1
        0xd539_0022, // mrs x2, clidr_el1
        0xd51c_1120, // msr mdcr_el2, x0
        0xd51c_5300, // msr fpexc32_el2, x0
        0xd53c_3000, // mrs x0, dacr32_el2
        0xd518_1060, // msr sreg(0x3, 0x0, c0x1, c0x0, 0x3), x0
        0xd538_02c0, // mrs x0, sreg(0x3, 0x0, c0x0, c0x2, 0x6)
        0xd538_02df, // mrs xzr, sreg(0x3, 0x0, c0x0, c0x2, 0x6)
        0xd518_107f, // msr sreg(0x3, 0x0, c0x1, c0x0, 0x3), xzr
        0xd511_9001, // msr sreg(0x2, 0x1, c0x9, c0x0, 0x0), x1
        0xd531_9001, // mrs x1, sreg(0x2, 0x1, c0x9, c0x0, 0x0)
    ];
    for &w in sysreg_words {
        check_a64_word("a64_sysreg", &a64_ref, &a64_hot, &a64_exec, addr, w);
    }
    // Asymmetric `0x9828` (`dbgdtrtx_el0`/`dbgdtrrx_el0`) falls back cleanly to `.sla`.
    for w in [0xd533_0500u32, 0xd513_0500u32] {
        let ctx = a64_ref.default_context();
        assert!(
            a64_hot
                .decode_hot_only(addr, &w.to_le_bytes(), ctx)
                .is_none()
        );
        assert_eq!(
            a64_hot.decode(addr, &w.to_le_bytes(), ctx).expect("hot"),
            a64_ref.decode(addr, &w.to_le_bytes(), ctx).expect("ref")
        );
    }
}

#[test]
fn aarch64_zero_collision_with_aarch64_fp() {
    let Some(reg) = load_registry() else {
        return;
    };
    let a64_ref = reg
        .load_language_with_config("AARCH64:LE:64:v8A", None, true)
        .expect("a64 ref");
    let a64_hot = a64_ref.with_hot_isa(true);
    let ctx = a64_ref.default_context();
    let addr = Address::new(DEFAULT_RAM_SPACE, 0x401000);

    // Every `aarch64_fp.rs` instruction (incl. `mrs`/`msr fpcr`/`fpsr`) must decode identically
    // under `enable_hot_isa=false` and `enable_hot_isa=true` via `aarch64_fp_exec`.
    let fp_words: &[u32] = &[
        0xd53b_4400, // mrs x0, fpcr
        0xd51b_4400, // msr fpcr, x0
        0xd53b_4421, // mrs x1, fpsr
        0xd51b_4421, // msr fpsr, x1
        0x1f42_0c20, // fmadd d0, d1, d2, d3
        0x1e64_4020, // frintn d0, d1
        0x1e65_4020, // frintm d0, d1
        0x1e65_c020, // frintz d0, d1
        0x9e78_0020, // fcvtzs x0, d1
        0x1e62_7820, // fminnm d0, d1, d2
        0x4e62_cc20, // fmla v0.2d, v1.2d, v2.2d
    ];
    for &w in fp_words {
        let raw = w.to_le_bytes();
        let r = a64_ref.decode(addr, &raw, ctx).expect("fp ref");
        let h = a64_hot.decode(addr, &raw, ctx).expect("fp hot");
        assert_eq!(h, r, "aarch64_fp collision on {w:#010x}");
        assert!(
            h.ops.iter().any(|op| {
                op.op == PcodeOp::CallOther
                    && op.user_op.and_then(|u| a64_ref.info().user_op_name(u))
                        == Some("aarch64_fp_exec")
            }),
            "expected aarch64_fp_exec for {w:#010x}, got {:?}",
            h.ops
        );
    }

    // Regression (#1778/#1779): `rd/rt == 31` (`xzr`/`wzr`) GPR destinations in `aarch64_fp.rs`
    // must never panic on `self.x[31]` and must decode identically with/without `hot_isa`.
    let zr_fp_cases: &[(u32, &str, &str, bool)] = &[
        (0xd53b_441f, "mrs", "xzr, fpcr", true),
        (0xd53b_443f, "mrs", "xzr, fpsr", true),
        (0x9e78_001f, "fcvtzs", "xzr, d0", true),
        (0x1e38_001f, "fcvtzs", "wzr, s0", true),
        (0x9e58_fc1f, "fcvtzs", "xzr, d0, #0x1", true),
        (0x1e18_fc1f, "fcvtzs", "wzr, s0, #0x1", true),
        (0x1e7e_001f, "fjcvtzs", "wzr, d0", false),
        (0x1ee6_001f, "fmov", "wzr, h0", false),
        (0x9ee6_001f, "fmov", "xzr, h0", false),
    ];
    for &(w, exp_mnem, exp_ops_txt, check_no_call_out) in zr_fp_cases {
        let raw = w.to_le_bytes();
        let r = a64_ref.decode(addr, &raw, ctx).expect("fp zr ref");
        let h = a64_hot.decode(addr, &raw, ctx).expect("fp zr hot");
        assert_eq!(h, r, "aarch64_fp zr mismatch on {w:#010x}");
        assert_eq!(h.mnemonic, exp_mnem, "mnemonic on {w:#010x}");
        assert_eq!(h.operands_text, exp_ops_txt, "operands on {w:#010x}");
        if check_no_call_out {
            assert_eq!(h.ops.len(), 1);
            assert_eq!(h.ops[0].op, PcodeOp::CallOther);
            assert_eq!(h.ops[0].output, None, "zr dest must have None output");
        }
    }
}

#[test]
fn riscv64_w20_kernel_encodings_sla_parity() {
    let Some(reg) = load_registry() else {
        return;
    };
    let sla_dir = env::var_os("GONDELI_GHIDRA_SLA_DIR").expect("sla_dir");
    let rv_ref = reg
        .load_language_with_config("RISCV:LE:64:default", Some("gcc"), true)
        .expect("rv64 ref");
    let rv_hot = rv_ref.with_hot_isa(true);
    let rv_sla = std::fs::read(Path::new(&sla_dir).join("RISCV/data/languages/riscv.lp64d.sla"))
        .expect("read riscv.lp64d.sla");
    let rv_exec = CompiledIsa::from_sla_bytes_exec_only(
        &rv_sla,
        CompileConfig {
            arch: Some(ArchId::Riscv64),
            processor_spec: rv_ref.processor_spec().cloned(),
            ..CompileConfig::default()
        },
    )
    .expect("rv64 exec_only");
    let addr = Address::new(DEFAULT_RAM_SPACE, 0xffff_ffff_8000_2000);

    // 1. 16-bit `c.ebreak`.
    check_rv64_bytes(
        "rv64_cebreak",
        &rv_ref,
        &rv_hot,
        &rv_exec,
        addr,
        &[0x02, 0x90],
    );

    // 2. Non-FP / non-RVV CSRs across all 6 `funct3` modes, `rd`/`rs1` zero/non-zero/aliasing.
    for csr in [0x100u32, 0x140, 0x141, 0x180, 0x341, 0xc01] {
        for f3 in [1u32, 2, 3, 5, 6, 7] {
            for (rd, rs1) in [(0u32, 0u32), (0, 11), (10, 0), (10, 11), (10, 10)] {
                let w = (csr << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x73;
                check_rv64_bytes(
                    "rv64_csr",
                    &rv_ref,
                    &rv_hot,
                    &rv_exec,
                    addr,
                    &w.to_le_bytes(),
                );
            }
        }
    }

    // 3. All 9 AMO ops + `lr` + `sc` across `.w`/`.d` and all 4 `aq`/`rl` orderings.
    for f3 in [2u32, 3] {
        for aqrl in 0u32..4 {
            // `lr.{w,d}`
            for (rd, rs1) in [(0u32, 11u32), (10, 11), (10, 10)] {
                let w = (0x02 << 27) | (aqrl << 25) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x2f;
                check_rv64_bytes(
                    "rv64_lr",
                    &rv_ref,
                    &rv_hot,
                    &rv_exec,
                    addr,
                    &w.to_le_bytes(),
                );
            }
            // `sc.{w,d}`
            for (rd, rs1, rs2) in [
                (0u32, 11u32, 12u32),
                (10, 11, 12),
                (10, 10, 12),
                (10, 11, 0),
            ] {
                let w = (0x03 << 27)
                    | (aqrl << 25)
                    | (rs2 << 20)
                    | (rs1 << 15)
                    | (f3 << 12)
                    | (rd << 7)
                    | 0x2f;
                check_rv64_bytes(
                    "rv64_sc",
                    &rv_ref,
                    &rv_hot,
                    &rv_exec,
                    addr,
                    &w.to_le_bytes(),
                );
            }
            // All 9 `amo*` ops
            for f5 in [0x00u32, 0x01, 0x04, 0x08, 0x0c, 0x10, 0x14, 0x18, 0x1c] {
                for (rd, rs1, rs2) in [(0u32, 11u32, 12u32), (10, 11, 12), (10, 10, 10)] {
                    let w = (f5 << 27)
                        | (aqrl << 25)
                        | (rs2 << 20)
                        | (rs1 << 15)
                        | (f3 << 12)
                        | (rd << 7)
                        | 0x2f;
                    check_rv64_bytes(
                        "rv64_amo",
                        &rv_ref,
                        &rv_hot,
                        &rv_exec,
                        addr,
                        &w.to_le_bytes(),
                    );
                }
            }
        }
    }

    // 4. RV64M: `mul`, `mulh`, `mulhsu`, `mulhu`, `div`, `divu`, `rem`, `remu` (64-bit & `.w`).
    for f3 in 0u32..8 {
        for (rd, rs1, rs2) in [(10u32, 11u32, 12u32), (10, 10, 12), (10, 11, 0)] {
            let w64 = (1 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33;
            check_rv64_bytes(
                "rv64_m64",
                &rv_ref,
                &rv_hot,
                &rv_exec,
                addr,
                &w64.to_le_bytes(),
            );
            if matches!(f3, 0 | 4 | 5 | 6 | 7) {
                let w32 = (1 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x3b;
                check_rv64_bytes(
                    "rv64_m32",
                    &rv_ref,
                    &rv_hot,
                    &rv_exec,
                    addr,
                    &w32.to_le_bytes(),
                );
            }
        }
    }

    // 5. `fence`, `fence.i`, `ecall`, `ebreak`, `wfi`, `sret`, `mret`, `sfence.vma`.
    let sys_words: &[u32] = &[
        0x0ff0_000f, // fence 0xf,0xf
        0x0330_000f, // fence 0x3,0x3
        0x0110_000f, // fence 0x1,0x1
        0x0000_100f, // fence.i
        0x0000_0073, // ecall
        0x0010_0073, // ebreak
        0x1050_0073, // wfi
        0x1020_0073, // sret
        0x3020_0073, // mret
        0x1200_0073, // sfence.vma zero,zero
        0x12b5_0073, // sfence.vma a0,a1
    ];
    for &w in sys_words {
        check_rv64_bytes(
            "rv64_sys",
            &rv_ref,
            &rv_hot,
            &rv_exec,
            addr,
            &w.to_le_bytes(),
        );
    }
}

#[test]
fn riscv64_zero_collision_with_fp_rvv_rva23() {
    let Some(reg) = load_registry() else {
        return;
    };
    let rv_ref = reg
        .load_language_with_config("RISCV:LE:64:default", Some("gcc"), true)
        .expect("rv64 ref");
    let rv_hot = rv_ref.with_hot_isa(true);
    let ctx = rv_ref.default_context();
    let addr = Address::new(DEFAULT_RAM_SPACE, 0x10000);

    // 1. FP CSRs `0x001..=0x003` MUST route through `riscv_fp_exec` identically.
    for csr in 0x001u32..=0x003 {
        for f3 in [1u32, 2, 3, 5, 6, 7] {
            let w = (csr << 20) | (10 << 15) | (f3 << 12) | (10 << 7) | 0x73;
            let raw = w.to_le_bytes();
            let r = rv_ref.decode(addr, &raw, ctx).expect("fp csr ref");
            let h = rv_hot.decode(addr, &raw, ctx).expect("fp csr hot");
            assert_eq!(h, r, "FP CSR {csr:#x} f3={f3} shadowed");
            assert!(
                h.ops.iter().any(|op| {
                    op.op == PcodeOp::CallOther
                        && op.user_op.and_then(|u| rv_ref.info().user_op_name(u))
                            == Some("riscv_fp_exec")
                }),
                "FP CSR {csr:#x} f3={f3} did not route to riscv_fp_exec"
            );
        }
    }

    // 2. RVV CSRs `0x008..=0x00f` & `0xc20..=0xc22` MUST NOT be shadowed by `riscv64.rs`.
    for csr in (0x008u32..=0x00f).chain(0xc20u32..=0xc22) {
        for f3 in [1u32, 2, 3, 5, 6, 7] {
            let w = (csr << 20) | (11 << 15) | (f3 << 12) | (10 << 7) | 0x73;
            let raw = w.to_le_bytes();
            let r = rv_ref.decode(addr, &raw, ctx).expect("rvv csr ref");
            let h = rv_hot.decode(addr, &raw, ctx).expect("rvv csr hot");
            assert_eq!(h, r, "RVV CSR {csr:#x} f3={f3} shadowed");
            if matches!(csr, 0x008 | 0x009 | 0x00a | 0x00f | 0xc20 | 0xc21 | 0xc22) {
                assert!(
                    h.ops.iter().any(|op| {
                        op.op == PcodeOp::CallOther
                            && op.user_op.and_then(|u| rv_ref.info().user_op_name(u))
                                == Some("riscv_rvv_exec")
                    }),
                    "RVV CSR {csr:#x} f3={f3} did not route to riscv_rvv_exec"
                );
            }
        }
    }

    // 3. RVA23 instructions (incl. `pause` `0x0100_000f` vs `fence`) must remain identical.
    let rva23_words: &[u32] = &[
        0x0100_000f, // pause (Zihintpause — must NOT collide with fence!)
        0x20c5_a533, // sh1add a0, a1, a2
        0x20c5_e533, // sh3add a0, a1, a2
        0x08c5_853b, // add.uw a0, a1, a2
        0x6005_9513, // clz a0, a1
        0x6b85_d513, // rev8 a0, a1
        0x0ec5_d533, // czero.eqz a0, a1, a2
        0x0045_200f, // cbo.zero (a0)
        0x81c5_c573, // mop.r.0 a0, a1 (f3=4 SYSTEM — must NOT collide with CSR!)
        0xf210_0553, // fli.d fa0, -1.0
        0x4245_0553, // fround.d fa0, fa0, rne
    ];
    for &w in rva23_words {
        let raw = w.to_le_bytes();
        let r = rv_ref.decode(addr, &raw, ctx).expect("rva23 ref");
        let h = rv_hot.decode(addr, &raw, ctx).expect("rva23 hot");
        assert_eq!(h, r, "RVA23 collision on {w:#010x}");
    }
    // 16-bit Zcb `c.zext.b` / `c.lbu` must not collide with `c.ebreak` / `decode_rvc`.
    for raw in [[0x61u8, 0x9c], [0x08, 0x81]] {
        let r = rv_ref.decode(addr, &raw, ctx).expect("zcb ref");
        let h = rv_hot.decode(addr, &raw, ctx).expect("zcb hot");
        assert_eq!(h, r, "Zcb collision on {raw:02x?}");
    }

    // 4. `unimp` (`0xc000_1073` = `csrrw zero, cycle, zero`) MUST NOT be shadowed as `csrw`.
    {
        let raw = 0xc000_1073u32.to_le_bytes();
        assert!(
            rv_hot.decode_hot_only(addr, &raw, ctx).is_none(),
            "0xc000_1073 (unimp) must fall back to .sla"
        );
        let r = rv_ref.decode(addr, &raw, ctx).expect("unimp ref");
        let h = rv_hot.decode(addr, &raw, ctx).expect("unimp hot");
        assert_eq!(h, r, "0xc000_1073 (unimp) mismatch");
        assert_eq!(h.mnemonic, "unimp");
    }
}
