//! Differential parity tests for `riscv32` (`RV32IMC + Zicsr`) `hot_isa` vs generic SLEIGH.

#[path = "common/pcode_eval.rs"]
mod pcode_eval;

use std::path::Path;

use gndli_core::{Address, DEFAULT_RAM_SPACE};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

use pcode_eval::{ParityCheckOpts, assert_hot_matches_ref};

fn load_rv32() -> (CompiledIsa, CompiledIsa) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    let count = reg.scan_processors_dir(&dir).expect("scan gndli-specs");
    assert!(count > 0);
    let reference = reg
        .load_language_with_config("RISCV:LE:32:default", Some("gcc"), true)
        .expect("load riscv32 ref");
    let hot = reference.with_hot_isa(true);
    assert!(hot.hot_isa_enabled(), "Riscv32 hot_isa must be active");
    (reference, hot)
}

fn check_one(
    label: &str,
    reference: &CompiledIsa,
    hot: &CompiledIsa,
    addr: Address,
    raw: &[u8],
    expect_hot: bool,
) {
    let ctx = reference.default_context();
    let hot_only = hot.decode_hot_only(addr, raw, ctx);
    if expect_hot {
        let h = hot_only.unwrap_or_else(|| panic!("{label} {raw:02x?}: expected hot_isa hit"));
        let r = reference
            .decode(addr, raw, ctx)
            .unwrap_or_else(|e| panic!("{label} {raw:02x?}: ref decode failed: {e}"));
        assert_hot_matches_ref(
            label,
            reference.info(),
            addr,
            raw,
            &h,
            &r,
            ParityCheckOpts {
                check_display: false,
                is_rv: true,
            },
        );
    } else if let Some(h) = hot_only
        && let Ok(r) = reference.decode(addr, raw, ctx)
    {
        assert_hot_matches_ref(
            label,
            reference.info(),
            addr,
            raw,
            &h,
            &r,
            ParityCheckOpts {
                check_display: false,
                is_rv: true,
            },
        );
    }
}

#[test]
fn riscv32_context_guard_and_ro_csr_guard() {
    let (reference, hot) = load_rv32();
    let addr = Address::new(DEFAULT_RAM_SPACE, 0x1000);
    let mut bad_ctx = reference.default_context();
    reference
        .info()
        .set_context_field(&mut bad_ctx, "MXL", 2)
        .expect("set MXL=2");
    assert!(
        hot.decode_hot_only(addr, &0x0000_0013u32.to_le_bytes(), bad_ctx)
            .is_none(),
        "hot_isa must bypass non-default MXL context"
    );

    let ctx = reference.default_context();
    // Read-only CSR (>= 0xC00) writes must return None (fall back).
    let ro_writes = [
        0xc005_1573u32, // csrrw a0, cycle, a0
        0xc000_1573u32, // csrrw a0, cycle, zero
        0xc005_2573u32, // csrrs a0, cycle, a0
        0xc005_3573u32, // csrrc a0, cycle, a0
        0xc000_5573u32, // csrrwi a0, cycle, 0
        0xc000_e573u32, // csrrsi a0, cycle, 1
        0xc000_f573u32, // csrrci a0, cycle, 1
        0xf145_1073u32, // csrw mhartid, a0
    ];
    for w in ro_writes {
        assert!(
            hot.decode_hot_only(addr, &w.to_le_bytes(), ctx).is_none(),
            "RO-CSR write {w:#010x} must not be hot-decoded"
        );
    }
    // Read-only CSR reads (csrrs rd, csr, zero) must succeed in hot_isa.
    for w in [0xc000_2573u32, 0xf140_2573u32] {
        check_one(
            "ro_csr_read",
            &reference,
            &hot,
            addr,
            &w.to_le_bytes(),
            true,
        );
    }
    // Invalid RV32 6-bit immediate shifts must return None.
    for w in [0x0215_1513u32, 0x0215_5513u32, 0x4215_5513u32] {
        assert!(
            hot.decode_hot_only(addr, &w.to_le_bytes(), ctx).is_none(),
            "RV64-only shift {w:#010x} must not hot-decode on RV32"
        );
    }
    for h in [0x1506u16, 0x9105u16, 0x9505u16] {
        assert!(
            hot.decode_hot_only(addr, &h.to_le_bytes(), ctx).is_none(),
            "RV64-only compressed shift {h:#06x} must not hot-decode on RV32"
        );
    }
}

#[test]
fn riscv32_rv32im_zicsr_parity() {
    let (reference, hot) = load_rv32();
    let cases: &[(&str, u32)] = &[
        ("lui", 0x1234_5537),
        ("lui_neg", 0xffff_f537),
        ("auipc", 0x0000_1517),
        ("auipc_neg", 0xffff_f517),
        ("jal_ra", 0x0080_00ef),
        ("jal_neg", 0xffdf_f0ef),
        ("jal_x0", 0x0080_006f),
        ("jal_t0", 0x00c0_02ef),
        ("jal_a0", 0x00c0_056f),
        ("jalr", 0x0055_80e7),
        ("jalr_self", 0x0000_80e7),
        ("jr", 0x0005_0067),
        ("jr_off", 0x0045_0067),
        ("ret", 0x0000_8067),
        ("beq", 0x00b5_0463),
        ("bne", 0xfe05_1ee3),
        ("blt", 0x00b5_4463),
        ("bge", 0x00b5_5463),
        ("bltu", 0x00b5_6463),
        ("bgeu", 0x00b5_7463),
        ("lb", 0xfff5_8503),
        ("lh", 0x0025_9503),
        ("lw", 0x0045_a503),
        ("lbu", 0x0015_c503),
        ("lhu", 0x0025_d503),
        ("sb", 0x00c5_8023),
        ("sh", 0x00c5_9123),
        ("sw", 0xfec5_ae23),
        ("nop", 0x0000_0013),
        ("mv", 0x0005_8513),
        ("li", 0xfff0_0513),
        ("addi", 0x7ff5_8513),
        ("slti", 0xfff5_a513),
        ("sltiu", 0x0015_b513),
        ("not", 0xfff5_c513),
        ("xori", 0x0555_c513),
        ("ori", 0x0aa5_e513),
        ("andi", 0x0ff5_f513),
        ("slli", 0x01f5_9513),
        ("srli", 0x0005_d513),
        ("srli_17", 0x0115_d513),
        ("srai", 0x41f5_d513),
        ("add", 0x00c5_8533),
        ("sub", 0x40c5_8533),
        ("neg", 0x40c0_0533),
        ("sll", 0x00c5_9533),
        ("slt", 0x00c5_a533),
        ("sltu", 0x00c5_b533),
        ("xor", 0x00c5_c533),
        ("srl", 0x00c5_d533),
        ("sra", 0x40c5_d533),
        ("or", 0x00c5_e533),
        ("and", 0x00c5_f533),
        ("mul", 0x02c5_8533),
        ("mulh", 0x02c5_9533),
        ("mulhsu", 0x02c5_a533),
        ("mulhu", 0x02c5_b533),
        ("div", 0x02c5_c533),
        ("div_x0", 0x0205_c533),
        ("divu", 0x02c5_d533),
        ("divu_x0", 0x0205_d533),
        ("rem", 0x02c5_e533),
        ("rem_x0", 0x0205_e533),
        ("remu", 0x02c5_f533),
        ("remu_x0", 0x0205_f533),
        ("fence", 0x0330_000f),
        ("fence.i", 0x0000_100f),
        ("ecall", 0x0000_0073),
        ("ebreak", 0x0010_0073),
        ("mret", 0x3020_0073),
        ("sret", 0x1020_0073),
        ("wfi", 0x1050_0073),
        ("csrrw", 0x3405_9573),
        ("csrrw_self", 0x3405_1573),
        ("csrw", 0x3405_9073),
        ("csrr", 0x3400_2573),
        ("csrrs", 0x8025_a573),
        ("csrs", 0x8025_a073),
        ("csrrc", 0x8025_b573),
        ("csrc", 0x8025_b073),
        ("csrrwi", 0x802a_d573),
        ("csrwi", 0x802a_d073),
        ("csrrsi", 0x802a_e573),
        ("csrsi", 0x802a_e073),
        ("csrrci", 0x802a_f573),
        ("csrci", 0x802a_f073),
    ];
    for base in [0x1000u64, 0x8000_0004, 0xffff_fff8] {
        let addr = Address::new(DEFAULT_RAM_SPACE, base);
        for &(name, word) in cases {
            check_one(name, &reference, &hot, addr, &word.to_le_bytes(), true);
        }
    }
    // Exec-only mode (`as_exec_only`) clears mnemonic and operands while preserving ops.
    let exec_hot = hot.as_exec_only();
    assert!(exec_hot.hot_isa_enabled());
    let d = exec_hot
        .decode_hot_only(
            Address::new(DEFAULT_RAM_SPACE, 0x1000),
            &0x00c5_8533u32.to_le_bytes(),
            reference.default_context(),
        )
        .expect("exec_only hit");
    assert!(d.mnemonic.is_empty());
    assert!(d.operands_text.is_empty());
    assert!(!d.ops.is_empty());
}

#[test]
fn riscv32_rvc_exhaustive_parity() {
    let (reference, hot) = load_rv32();
    let addr = Address::new(DEFAULT_RAM_SPACE, 0x2000);
    let ctx = reference.default_context();
    let mut hits = 0usize;
    for h in 0u16..=u16::MAX {
        if (h & 3) == 3 {
            continue;
        }
        let raw = h.to_le_bytes();
        if let Some(decoded_hot) = hot.decode_hot_only(addr, &raw, ctx) {
            hits += 1;
            let decoded_ref = reference
                .decode(addr, &raw, ctx)
                .unwrap_or_else(|e| panic!("rvc {h:#06x}: hot matched but ref failed: {e}"));
            assert_hot_matches_ref(
                &format!("rvc_{h:#06x}"),
                reference.info(),
                addr,
                &raw,
                &decoded_hot,
                &decoded_ref,
                ParityCheckOpts {
                    check_display: false,
                    is_rv: true,
                },
            );
        }
    }
    // Sanity check: of the 49,152 compressed encodings (excluding FP c.fl*/c.fs* and reserved),
    // RV32C integer instructions account for 28,492 exact-parity hot hits.
    assert!(hits > 25_000, "expected >25,000 RV32C hot hits, got {hits}");

    // Spot-check every required RV32C mnemonic hits hot_isa explicitly.
    let must_hit: &[(&str, u16)] = &[
        ("c.addi4spn", 0x0048),
        ("c.lw", 0x410c),
        ("c.sw", 0xc10c),
        ("c.nop", 0x0001),
        ("c.addi", 0x0505),
        ("c.jal", 0x2009),
        ("c.li", 0x4515),
        ("c.addi16sp", 0x6141),
        ("c.addi16sp_neg", 0x717d),
        ("c.lui", 0x6505),
        ("c.lui_neg", 0x7505),
        ("c.srli", 0x8105),
        ("c.srai", 0x8505),
        ("c.andi", 0x8905),
        ("c.sub", 0x8d0d),
        ("c.xor", 0x8d2d),
        ("c.or", 0x8d4d),
        ("c.and", 0x8d6d),
        ("c.j", 0xa009),
        ("c.beqz", 0xc109),
        ("c.bnez", 0xe109),
        ("c.slli", 0x0506),
        ("c.lwsp", 0x4502),
        ("c.jr", 0x8502),
        ("c.jr_ra", 0x8082),
        ("c.mv", 0x852e),
        ("c.ebreak", 0x9002),
        ("c.jalr", 0x9502),
        ("c.jalr_ra", 0x9082),
        ("c.add", 0x952e),
        ("c.swsp", 0xc006),
    ];
    for &(name, h) in must_hit {
        assert!(
            hot.decode_hot_only(addr, &h.to_le_bytes(), ctx).is_some(),
            "{name} ({h:#06x}) did not hit RV32C hot_isa"
        );
    }
}
