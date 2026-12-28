//! Integration tests against real external Ghidra `.slaspec`/`.pspec`/`.cspec`/`.ldefs`.
//!
//! These tests are skipped cleanly unless `GONDELI_SLEIGH_DIR` is explicitly set
//! to a Ghidra `Ghidra/Processors` directory, keeping default `cargo test` fast,
//! deterministic, and strictly offline (and preserving the `MIT OR Apache-2.0`
//! license firewall — zero Ghidra specs are stored in this repository).
//!
//! All heavy compilations are serialized under a single static `Mutex` so peak
//! RSS stays far below the 1,024 MiB ceiling.

use std::env;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use gndli_core::{Address, ArchId, Endianness};
use gndli_sleigh::{CompiledIsa, ExecutionFidelity, LanguageRegistry, PcodeOp, SleighError};

static COMPILE_GUARD: Mutex<()> = Mutex::new(());
static REGISTRY: OnceLock<Option<LanguageRegistry>> = OnceLock::new();

fn registry() -> Option<&'static LanguageRegistry> {
    REGISTRY
        .get_or_init(|| {
            let dir = env::var_os("GONDELI_SLEIGH_DIR")?;
            let path = PathBuf::from(dir);
            if !path.is_dir() {
                panic!(
                    "GONDELI_SLEIGH_DIR={} is not an existing directory",
                    path.display()
                );
            }
            let mut reg = LanguageRegistry::new();
            let count = reg
                .scan_processors_dir(&path)
                .expect("scan Ghidra Processors dir");
            assert!(count > 0, "expected at least one .ldefs entry");
            Some(reg)
        })
        .as_ref()
}

fn load_isa(lang_id: &str, compiler_id: Option<&str>) -> Option<CompiledIsa> {
    let reg = registry()?;
    let _guard = COMPILE_GUARD.lock().expect("compile mutex");
    Some(
        reg.load_language(lang_id, compiler_id)
            .unwrap_or_else(|err| panic!("failed to load {lang_id}: {err}")),
    )
}

#[test]
fn real_x86_64_decode_and_cache_roundtrip() {
    let Some(isa) = load_isa("x86:LE:64:default", Some("gcc")) else {
        return;
    };
    let info = isa.info();
    assert_eq!(info.arch, ArchId::X86_64);
    assert_eq!(info.endian, Endianness::Little);
    assert_eq!(info.addr_bits, 64);
    assert_eq!(info.program_counter.as_deref(), Some("RIP"));
    assert_eq!(info.stack_pointer.as_deref(), Some("RSP"));
    assert!(info.registers.by_name("ZMM0").is_some_and(|r| r.size == 64));
    assert!(info.registers.by_name("YMM0").is_some_and(|r| r.size == 32));
    assert!(info.user_ops.len() > 1_000);

    // Verify `.pspec` context_set applied properly using SLEIGH big-endian bit numbering.
    let ctx = isa.default_context();
    assert_eq!(
        info.get_context_field(ctx, "longMode").expect("longMode"),
        1
    );
    assert_eq!(
        info.get_context_field(ctx, "addrsize").expect("addrsize"),
        2
    );
    assert_eq!(info.get_context_field(ctx, "opsize").expect("opsize"), 1);
    assert_eq!(
        info.get_context_field(ctx, "rexprefix").expect("rexprefix"),
        0
    );
    // Tracked DF=0 recorded in tracked_regs.
    let df_vn = info.registers.varnode_by_name("DF").expect("DF register");
    assert_eq!(isa.tracked_regs().get(&df_vn).copied(), Some(0));

    let ram = info.default_space;
    let addr = |off| Address {
        space: ram,
        offset: off,
    };

    // REX.W mov rax, rbx (48 89 d8)
    let mov = isa
        .decode(addr(0x1000), &[0x48, 0x89, 0xd8], ctx)
        .expect("mov");
    assert_eq!(mov.len, 3);
    assert!(mov.display_text().to_ascii_uppercase().contains("RAX"));
    assert!(mov.display_text().to_ascii_uppercase().contains("RBX"));
    // Verify REX prefix does NOT leak to `next_context`.
    assert_eq!(
        info.get_context_field(mov.next_context, "rexprefix")
            .expect("rex"),
        0
    );

    // Follow-up `add eax, ebx` (01 d8) decoded with `mov.next_context` must remain 2 bytes & 32-bit.
    let add = isa
        .decode(addr(0x1003), &[0x01, 0xd8], mov.next_context)
        .expect("add");
    assert_eq!(add.len, 2);
    assert!(add.display_text().to_ascii_uppercase().contains("EAX"));

    // `rep movsb` (f3 a4)
    let rep = isa
        .decode(addr(0x1005), &[0xf3, 0xa4], ctx)
        .expect("rep movsb");
    assert_eq!(rep.len, 2);
    assert!(
        rep.ops
            .iter()
            .any(|o| o.op == PcodeOp::Load && o.target_space == Some(ram))
    );
    assert!(
        rep.ops
            .iter()
            .any(|o| o.op == PcodeOp::Store && o.target_space == Some(ram))
    );
    // Subsequent `nop` (90) after `rep movsb` must not leak prefix_f3.
    let nop = isa
        .decode(addr(0x1007), &[0x90], rep.next_context)
        .expect("nop");
    assert_eq!(nop.len, 1);

    // `cmove rax, rcx` (48 0f 44 c1)
    let cmove = isa
        .decode(addr(0x1008), &[0x48, 0x0f, 0x44, 0xc1], ctx)
        .expect("cmove");
    assert_eq!(cmove.len, 4);
    assert!(cmove.ops.iter().any(|o| o.op == PcodeOp::CBranch));

    // VEX `vaddps xmm0, xmm1, xmm2` (c5 f0 58 c2)
    let vex = isa
        .decode(addr(0x100c), &[0xc5, 0xf0, 0x58, 0xc2], ctx)
        .expect("vaddps");
    assert_eq!(vex.len, 4);

    // AVX2 `vextracti128 xmm0, ymm1, 0x1` (c4 e3 7d 39 c8 01) — >64-bit byte-aligned range slice
    let vext = isa
        .decode(addr(0x1010), &[0xc4, 0xe3, 0x7d, 0x39, 0xc8, 0x01], ctx)
        .expect("vextracti128");
    assert_eq!(vext.len, 6);

    // `syscall` (0f 05) -> CallOther honestly tagged Unmodeled
    let sys = isa
        .decode(addr(0x1010), &[0x0f, 0x05], ctx)
        .expect("syscall");
    assert_eq!(sys.len, 2);
    let co = sys
        .ops
        .iter()
        .find(|o| o.op == PcodeOp::CallOther)
        .expect("CallOther");
    assert_eq!(
        isa.user_op_fidelity(co.user_op.expect("uid")),
        ExecutionFidelity::Unmodeled
    );

    // Regression: x86 SSE2/MMX `PSHUFLW`/`PSHUFW` write `imm8:8` on a 1-byte unsigned immediate
    // field (`SubPieceLsb` widening in `wazabin.rs::normalize_expr`).
    for (off, bytes, expected_op, expected_imm) in [
        (
            0x1030,
            [0xf2u8, 0x0f, 0x70, 0xc2, 0x00].as_slice(),
            "pshuflw",
            0x00u64,
        ),
        (
            0x1035,
            [0xf2u8, 0x0f, 0x70, 0xc8, 0x00].as_slice(),
            "pshuflw",
            0x00u64,
        ),
        (
            0x103a,
            [0xf2u8, 0x0f, 0x70, 0xc8, 0xe4].as_slice(),
            "pshuflw",
            0xe4u64,
        ),
        (
            0x1040,
            [0x0fu8, 0x70, 0xc1, 0x1b].as_slice(),
            "pshufw",
            0x1bu64,
        ),
    ] {
        let dec = isa.decode(addr(off), bytes, ctx).expect(expected_op);
        assert_eq!(usize::from(dec.len), bytes.len());
        let call = dec
            .ops
            .iter()
            .find(|o| {
                o.op == PcodeOp::CallOther
                    && o.user_op
                        .and_then(|u| info.user_op_name(u))
                        .is_some_and(|n| n == expected_op)
            })
            .expect("expected shuffle CallOther");
        let imm_vn = call.inputs.last().expect("shuffle imm operand");
        assert_eq!(imm_vn.space, info.const_space);
        assert_eq!(imm_vn.size, 8);
        assert_eq!(imm_vn.offset, expected_imm);
    }

    // >15-byte prefix-overrun instruction rejected cleanly (never panics).
    let sixteen = [
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x90,
    ];
    assert!(isa.decode(addr(0x1020), &sixteen, ctx).is_err());

    // Cache roundtrip preserves spec_digest and identical DecodedInst.
    let blob = isa.to_bytes().expect("x86 to_bytes");
    let restored = CompiledIsa::from_bytes(&blob).expect("x86 from_bytes");
    assert_eq!(isa.spec_digest(), restored.spec_digest());
    assert_eq!(
        restored
            .decode(
                addr(0x1000),
                &[0x48, 0x89, 0xd8],
                restored.default_context()
            )
            .expect("restored mov"),
        mov
    );

    // Verify default_calling_conv parsed from x86-64-gcc.cspec.
    let cc = isa.default_calling_conv().expect("default cc");
    assert!(!cc.params.is_empty());
    assert!(!cc.returns.is_empty());
}

#[test]
fn real_aarch64_decode_and_cache_roundtrip() {
    let Some(isa) = load_isa("AARCH64:LE:64:v8A", None) else {
        return;
    };
    let info = isa.info();
    assert_eq!(info.arch, ArchId::Aarch64);
    assert_eq!(info.endian, Endianness::Little);
    assert_eq!(info.addr_bits, 64);
    assert_eq!(info.program_counter.as_deref(), Some("pc"));

    let ctx = isa.default_context();
    let ram = info.default_space;
    let addr = |off| Address {
        space: ram,
        offset: off,
    };

    // stp x29, x30, [sp, #-16]! -> fd 7b bf a9
    let stp = isa
        .decode(addr(0x1000), &[0xfd, 0x7b, 0xbf, 0xa9], ctx)
        .expect("stp");
    assert_eq!(stp.len, 4);
    assert!(
        stp.ops
            .iter()
            .any(|o| o.op == PcodeOp::Store && o.target_space == Some(ram))
    );

    // csel x0, x1, x2, eq -> 20 00 82 9a
    let csel = isa
        .decode(addr(0x1004), &[0x20, 0x00, 0x82, 0x9a], ctx)
        .expect("csel");
    assert_eq!(csel.len, 4);

    // ldxr x0, [x1] -> 20 7c 5f c8
    let ldxr = isa
        .decode(addr(0x1008), &[0x20, 0x7c, 0x5f, 0xc8], ctx)
        .expect("ldxr");
    assert_eq!(ldxr.len, 4);
    assert!(
        ldxr.ops
            .iter()
            .any(|o| o.op == PcodeOp::Load && o.target_space == Some(ram))
    );

    // mrs x0, tpidr_el0 -> 40 d0 3b d5
    let mrs = isa
        .decode(addr(0x100c), &[0x40, 0xd0, 0x3b, 0xd5], ctx)
        .expect("mrs");
    assert_eq!(mrs.len, 4);

    // Regression: 64-bit logical/bitfield immediates with `immr == 0` (`DecodeWMask64` `<< 64`).
    let is_sla_v4 = isa.backend_tag() == gndli_sleigh::sla_v4::SLA_V4_BACKEND_TAG;
    let imm_cases: [ImmediateDisplayCase; 8] = [
        ImmediateDisplayCase {
            offset: 0x89c,
            bytes: [0x00, 0x3c, 0x40, 0x92],
            sla_v4: "#0xffff",
            wazabin: "65535",
        },
        ImmediateDisplayCase {
            offset: 0x7fc,
            bytes: [0x00, 0x08, 0x40, 0xd3],
            sla_v4: "ubfx",
            wazabin: "ubfx",
        },
        ImmediateDisplayCase {
            offset: 0x868,
            bytes: [0x7f, 0x04, 0x40, 0xf2],
            sla_v4: "tst",
            wazabin: "tst",
        },
        ImmediateDisplayCase {
            offset: 0x800,
            bytes: [0x01, 0x1c, 0x40, 0x92],
            sla_v4: "#0xff",
            wazabin: "255",
        },
        ImmediateDisplayCase {
            offset: 0x804,
            bytes: [0x00, 0x1c, 0x40, 0x92],
            sla_v4: "#0xff",
            wazabin: "255",
        },
        ImmediateDisplayCase {
            offset: 0x808,
            bytes: [0x40, 0x08, 0x40, 0x92],
            sla_v4: "#0x7",
            wazabin: "7",
        },
        ImmediateDisplayCase {
            offset: 0x80c,
            bytes: [0x93, 0x1c, 0x40, 0x92],
            sla_v4: "#0xff",
            wazabin: "255",
        },
        ImmediateDisplayCase {
            offset: 0x810,
            bytes: [0x5f, 0x00, 0x40, 0xf2],
            sla_v4: "#0x1",
            wazabin: "1",
        },
    ];
    for case in imm_cases {
        let expected_substr = if is_sla_v4 { case.sla_v4 } else { case.wazabin };
        let inst = isa
            .decode(addr(case.offset), &case.bytes, ctx)
            .expect("a64 immr==0");
        assert_eq!(inst.len, 4);
        assert!(
            inst.display_text()
                .to_ascii_lowercase()
                .contains(expected_substr),
            "unexpected display for {:02x?}: {}",
            case.bytes,
            inst.display_text()
        );
    }

    // Truncated 3 bytes fails cleanly.
    assert!(matches!(
        isa.decode(addr(0x1010), &[0xfd, 0x7b, 0xbf], ctx),
        Err(SleighError::NoMatch { .. })
    ));

    let blob = isa.to_bytes().expect("a64 to_bytes");
    let restored = CompiledIsa::from_bytes(&blob).expect("a64 from_bytes");
    assert_eq!(isa.spec_digest(), restored.spec_digest());
    assert_eq!(
        restored
            .decode(
                addr(0x1000),
                &[0xfd, 0x7b, 0xbf, 0xa9],
                restored.default_context()
            )
            .expect("restored stp"),
        stp
    );
}

#[test]
fn real_arm_and_thumb2_it_block_and_cache_roundtrip() {
    let Some(isa) = load_isa("ARM:LE:32:v8", Some("default")) else {
        return;
    };
    let info = isa.info();
    assert_eq!(info.arch, ArchId::Arm);
    assert_eq!(info.endian, Endianness::Little);
    assert_eq!(info.program_counter.as_deref(), Some("pc"));

    let ram = info.default_space;
    let addr = |off| Address {
        space: ram,
        offset: off,
    };

    // ARM mode (TMode=0): `bx lr` -> 1e ff 2f e1
    let mut arm_ctx = isa.default_context();
    info.set_context_field(&mut arm_ctx, "TMode", 0)
        .expect("TMode=0");
    let bx_arm = isa
        .decode(addr(0x1000), &[0x1e, 0xff, 0x2f, 0xe1], arm_ctx)
        .expect("arm bx lr");
    assert_eq!(bx_arm.len, 4);
    assert_eq!(
        info.get_context_field(bx_arm.next_context, "TMode")
            .expect("TMode"),
        0
    );

    // Thumb mode (TMode=1): `bx lr` -> 70 47
    let mut thumb_ctx = isa.default_context();
    info.set_context_field(&mut thumb_ctx, "TMode", 1)
        .expect("TMode=1");
    let bx_thumb = isa
        .decode(addr(0x2000), &[0x70, 0x47], thumb_ctx)
        .expect("thumb bx lr");
    assert_eq!(bx_thumb.len, 2);
    assert_eq!(
        info.get_context_field(bx_thumb.next_context, "TMode")
            .expect("TMode"),
        1
    );

    // Thumb-2 `ite eq` (0xbf0c -> 0c bf): sets `itmode=0`, `cond_mask=0xc`.
    let ite = isa
        .decode(addr(0x2002), &[0x0c, 0xbf], thumb_ctx)
        .expect("ite eq");
    assert_eq!(ite.len, 2);
    assert_eq!(
        info.get_context_field(ite.next_context, "itmode")
            .expect("itmode"),
        0
    );
    let cond_mask_1 = info
        .get_context_field(ite.next_context, "cond_mask")
        .expect("cond_mask");
    assert_eq!(
        cond_mask_1,
        0xc,
        "ite eq must set cond_mask=0xc on next_context (got condit={:#x}, display={})",
        info.get_context_field(ite.next_context, "condit")
            .expect("condit"),
        ite.display_text()
    );

    // Slot 1: `add r0, r0, #1` (01 30) -> predicated `.eq`, emits `itmode=1` for slot 2.
    let slot1 = isa
        .decode(addr(0x2004), &[0x01, 0x30], ite.next_context)
        .expect("it slot 1");
    assert_eq!(slot1.len, 2);
    assert!(slot1.ops.iter().any(|o| o.op == PcodeOp::CBranch));
    assert_eq!(
        info.get_context_field(slot1.next_context, "itmode")
            .expect("itmode"),
        1,
        "slot 1 must set itmode=1 so slot 2 shifts cond_shft"
    );

    // Slot 2: `sub r0, r0, #1` (01 38) -> predicated `.ne`, final slot exits IT block.
    let slot2 = isa
        .decode(addr(0x2006), &[0x01, 0x38], slot1.next_context)
        .expect("it slot 2");
    assert_eq!(slot2.len, 2);
    assert!(slot2.ops.iter().any(|o| o.op == PcodeOp::CBranch));
    assert_eq!(
        info.get_context_field(slot2.next_context, "itmode")
            .expect("itmode"),
        0,
        "IT block must exit after final slot"
    );
    assert_eq!(
        info.get_context_field(slot2.next_context, "cond_mask")
            .expect("cond_mask"),
        0,
        "cond_mask must return to 0 after final slot"
    );

    // Regression: Thumb-2 `bl`/`blx`/`tbb` calling 1-arg literal macro `SetThumbMode(0/1)`.
    let bl = isa
        .decode(addr(0x50e), &[0xff, 0xf7, 0xbf, 0xff], thumb_ctx)
        .expect("thumb bl");
    assert_eq!(bl.len, 4);
    assert!(bl.ops.iter().any(|o| o.op == PcodeOp::Call));
    assert!(bl.ops.iter().any(|o| {
        o.op == PcodeOp::CallOther
            && o.user_op
                .and_then(|u| info.user_op_name(u))
                .is_some_and(|n| n == "setISAMode")
    }));

    let blx = isa
        .decode(addr(0x45c), &[0xff, 0xf7, 0xcc, 0xef], thumb_ctx)
        .expect("thumb blx");
    assert_eq!(blx.len, 4);
    assert!(blx.ops.iter().any(|o| o.op == PcodeOp::Call));

    let tbb = isa
        .decode(addr(0x444), &[0xdf, 0xe8, 0x03, 0xf0], thumb_ctx)
        .expect("thumb tbb");
    assert_eq!(tbb.len, 4);
    assert!(tbb.ops.iter().any(|o| o.op == PcodeOp::BranchInd));

    // Regression: Thumb-2 `mrc p15, 0, r5, c13, c0, 3` (`ee1d 5f70` LE) reads `attach names`
    // token fields `thcpn`/`thCRn`/`thCRm` in its P-Code semantic body.
    let mrc = isa
        .decode(addr(0x448), &[0x1d, 0xee, 0x70, 0x5f], thumb_ctx)
        .expect("thumb mrc");
    assert_eq!(mrc.len, 4);
    assert!(
        mrc.mnemonic.eq_ignore_ascii_case("mrc"),
        "expected mrc, got {}",
        mrc.display_text()
    );
    assert!(mrc.ops.iter().any(|o| {
        o.op == PcodeOp::CallOther
            && o.user_op
                .and_then(|u| info.user_op_name(u))
                .is_some_and(|n| n.contains("coproc"))
    }));

    // Regression: Thumb-2 bitfield insns (`thLsbImm` action local `lsb` vs ARM32 token `lsb`).
    for (off, bytes, mnem) in [
        (0x514, [0xc3u8, 0xf3, 0x02, 0x03], "ubfx"),
        (0x5c0, [0x62, 0xf3, 0x02, 0x03], "bfi"),
        (0x5c4, [0x43, 0xf3, 0x02, 0x03], "sbfx"),
        (0x5c8, [0x6f, 0xf3, 0x02, 0x03], "bfc"),
    ] {
        let inst = isa.decode(addr(off), &bytes, thumb_ctx).expect(mnem);
        assert_eq!(inst.len, 4);
        assert_eq!(inst.mnemonic, mnem);
    }

    let blob = isa.to_bytes().expect("arm to_bytes");
    let restored = CompiledIsa::from_bytes(&blob).expect("arm from_bytes");
    assert_eq!(isa.spec_digest(), restored.spec_digest());
    assert_eq!(
        restored
            .decode(addr(0x2002), &[0x0c, 0xbf], thumb_ctx)
            .expect("restored ite"),
        ite
    );
}

#[test]
fn real_riscv64_decode_csreg_and_cache_roundtrip() {
    let Some(isa) = load_isa("RISCV:LE:64:default", Some("gcc")) else {
        return;
    };
    let info = isa.info();
    assert_eq!(info.arch, ArchId::Riscv64);
    assert_eq!(info.endian, Endianness::Little);
    assert_eq!(info.addr_bits, 64);

    // Verify `csreg` secondary RAM space with wordsize=8.
    let csreg = info.space_by_name("csreg").expect("csreg space");
    assert_eq!(csreg.wordsize, 8);

    let ctx = isa.default_context();
    assert_eq!(info.get_context_field(ctx, "MXL").expect("MXL"), 2);

    let ram = info.default_space;
    let addr = |off| Address {
        space: ram,
        offset: off,
    };

    // Compressed `c.addi a0, 1` -> 0x0505 -> 05 05
    let caddi = isa
        .decode(addr(0x1000), &[0x05, 0x05], ctx)
        .expect("c.addi");
    assert_eq!(caddi.len, 2);

    // `csrrs a0, mstatus (0x300), x0` -> 0x30002573
    let is_sla_v4 = isa.backend_tag() == gndli_sleigh::sla_v4::SLA_V4_BACKEND_TAG;
    let mstatus_byte_off = 0x300u64 * u64::from(csreg.wordsize);
    let csrrs = isa
        .decode(addr(0x1002), &0x3000_2573u32.to_le_bytes(), ctx)
        .expect("csrrs");
    assert_eq!(csrrs.len, 4);
    let reads_csreg = if is_sla_v4 {
        csrrs.ops.iter().any(|o| {
            o.op == PcodeOp::Copy
                && o.inputs
                    .iter()
                    .any(|vn| vn.space == csreg.id && vn.offset == mstatus_byte_off)
        })
    } else {
        csrrs
            .ops
            .iter()
            .any(|o| o.op == PcodeOp::Load && o.target_space == Some(csreg.id))
    };
    assert!(
        reads_csreg,
        "csrrs must read csreg space (wordsize=8); ops={:?}",
        csrrs.ops
    );

    // `csrrw a0, mstatus (0x300), a1` -> (0x300 << 20) | (11 << 15) | (1 << 12) | (10 << 7) | 0x73
    let csrrw_word: u32 = (0x300 << 20) | (11 << 15) | (1 << 12) | (10 << 7) | 0x73;
    let csrrw = isa
        .decode(addr(0x1006), &csrrw_word.to_le_bytes(), ctx)
        .expect("csrrw");
    assert_eq!(csrrw.len, 4);
    let writes_csreg = if is_sla_v4 {
        csrrw.ops.iter().any(|o| {
            o.output
                .is_some_and(|vn| vn.space == csreg.id && vn.offset == mstatus_byte_off)
        })
    } else {
        csrrw
            .ops
            .iter()
            .any(|o| o.op == PcodeOp::Store && o.target_space == Some(csreg.id))
    };
    assert!(
        writes_csreg,
        "csrrw must write csreg space; ops={:?}",
        csrrw.ops
    );

    // `ecall` -> 0x00000073 -> CallOther honestly tagged Unmodeled
    let ecall = isa
        .decode(addr(0x1006), &0x0000_0073u32.to_le_bytes(), ctx)
        .expect("ecall");
    assert_eq!(ecall.len, 4);
    let co = ecall
        .ops
        .iter()
        .find(|o| o.op == PcodeOp::CallOther)
        .expect("CallOther");
    assert_eq!(
        isa.user_op_fidelity(co.user_op.expect("uid")),
        ExecutionFidelity::Unmodeled
    );

    let blob = isa.to_bytes().expect("rv64 to_bytes");
    let restored = CompiledIsa::from_bytes(&blob).expect("rv64 from_bytes");
    assert_eq!(isa.spec_digest(), restored.spec_digest());
    assert_eq!(
        restored
            .decode(addr(0x1000), &[0x05, 0x05], restored.default_context())
            .expect("restored c.addi"),
        caddi
    );
}

struct ImmediateDisplayCase {
    offset: u64,
    bytes: [u8; 4],
    sla_v4: &'static str,
    wazabin: &'static str,
}
