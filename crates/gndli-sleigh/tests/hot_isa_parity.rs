//! Differential parity tests for `hot_isa` across corpus binaries and edge-case encodings.

#[path = "common/elf.rs"]
mod elf;
#[path = "common/pcode_eval.rs"]
mod pcode_eval;

use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE};
use gndli_sleigh::{CompileConfig, CompiledIsa, LanguageRegistry};

use elf::extract_elf_text;
use pcode_eval::{ParityCheckOpts, assert_hot_matches_ref};

#[test]
fn hot_isa_differential_parity_corpus_and_edges() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus_out");
    if !corpus.join("manifest.json").is_file() {
        return;
    }

    let mut reg = LanguageRegistry::new();
    reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");

    let addr = Address::new(DEFAULT_RAM_SPACE, 0x401000);

    // 1. x86_64 edge cases (incl. ROL/ROR, CMOVcc, SETcc, MOVZX16, 48 0f b6, D1 shifts)
    let x86_ref = reg
        .load_language_with_config("x86:LE:64:default", Some("gcc"), true)
        .expect("x86 ref");
    let x86_hot = x86_ref.with_hot_isa(true);
    assert!(x86_hot.hot_isa_enabled());
    let xctx = x86_ref.default_context();
    let mut non_default_ctx = xctx;
    x86_ref
        .info()
        .set_context_field(&mut non_default_ctx, "longMode", 0)
        .expect("set longMode=0");
    assert!(
        x86_hot
            .decode_hot_only(
                Address::new(DEFAULT_RAM_SPACE, 0x1000),
                &[0x90],
                non_default_ctx
            )
            .is_none(),
        "hot_isa must bypass non-default context"
    );

    let x86_edges: &[&[u8]] = &[
        &[0x90],
        &[0x66, 0x90],
        &[0x0f, 0x1f, 0x00],
        &[0x0f, 0x1f, 0x40, 0x00],
        &[0x0f, 0x1f, 0x44, 0x00, 0x00],
        &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
        &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0xc3],
        &[0xcc],
        &[0xf4],
        &[0xf3, 0x0f, 0x1e, 0xfa],
        &[0x54],
        &[0x5c],
        &[0x41, 0x57],
        &[0x41, 0x5f],
        &[0x48, 0x89, 0xd8],
        &[0x4d, 0x89, 0xff],
        &[0x48, 0x8b, 0xc3],
        &[0x89, 0xd8],
        &[0x45, 0x89, 0xc1],
        &[0x31, 0xc0],
        &[0x31, 0xd1],
        &[0x33, 0xc0],
        &[0x45, 0x31, 0xff],
        // New x86_64 kernel/crypto ops:
        &[0x0f, 0xb7, 0xc3],       // movzx eax, bx
        &[0x48, 0x0f, 0xb7, 0x07], // movzx rax, word ptr [rdi]
        &[0x48, 0x0f, 0xb6, 0xc6], // movzx rax, sil
        &[0x0f, 0x44, 0xc3],       // cmovz eax, ebx
        &[0x0f, 0x45, 0xc3],       // cmovnz eax, ebx
        &[0x48, 0x0f, 0x4f, 0x06], // cmovg rax, [rsi]
        &[0x0f, 0x94, 0xc0],       // setz al
        &[0x40, 0x0f, 0x95, 0xc7], // setnz dil
        &[0x0f, 0x9e, 0x07],       // setle byte ptr [rdi]
        &[0xc1, 0xc0, 0x07],       // rol eax, 7
        &[0xc1, 0xc8, 0x01],       // ror eax, 1
        &[0x48, 0xc1, 0xc0, 0x11], // rol rax, 17
        &[0x48, 0xc1, 0xc8, 0x1f], // ror rax, 31
        &[0xd1, 0xc0],             // rol eax, 1
        &[0xd1, 0xc8],             // ror eax, 1
        &[0x48, 0xd1, 0xe0],       // shl rax, 1
        &[0xd1, 0xe8],             // shr eax, 1
        &[0x48, 0xd1, 0xf8],       // sar rax, 1
        &[0xd3, 0xc0],             // rol eax, cl
        &[0x48, 0xd3, 0xc8],       // ror rax, cl
        // Wave-10 x86_64 8/16-bit, TEST/ALU-acc, GRP3, INC/DEC, PUSH imm, CLI/STI, UD2:
        &[0x84, 0xc0],                            // test al, al
        &[0xf6, 0x47, 0x08, 0x80],                // test byte ptr [rdi+8], 0x80
        &[0xf7, 0x47, 0x08, 0x01, 0, 0, 0x80],    // test dword ptr [rdi+8], 0x80000001
        &[0xa8, 0x01],                            // test al, 1
        &[0x48, 0xa9, 0, 0, 0, 0x80],             // test rax, -0x80000000
        &[0x80, 0x7f, 0x10, 0xff],                // cmp byte ptr [rdi+0x10], 0xff
        &[0x3c, 0xfe],                            // cmp al, 0xfe
        &[0x48, 0x3d, 0x01, 0xf0, 0xff, 0xff],    // cmp rax, -0xfff
        &[0x88, 0x47, 0x08],                      // mov byte ptr [rdi+8], al
        &[0x8a, 0x47, 0x08],                      // mov al, byte ptr [rdi+8]
        &[0xc6, 0x47, 0x08, 0xff],                // mov byte ptr [rdi+8], 0xff
        &[0x66, 0x89, 0x47, 0x08],                // mov word ptr [rdi+8], ax
        &[0x66, 0x83, 0x7f, 0x08, 0xff],          // cmp word ptr [rdi+8], -1
        &[0x66, 0x85, 0xc0],                      // test ax, ax
        &[0x83, 0xf8, 0xff],                      // cmp eax, -1 (signed display)
        &[0x48, 0x8d, 0x04, 0xc5, 0x10, 0, 0, 0], // lea rax, [0x10 + rax*0x8]
        &[0xf7, 0xd0],                            // not eax
        &[0x48, 0xf7, 0xda],                      // neg rdx
        &[0xff, 0xc3],                            // inc ebx
        &[0x48, 0xff, 0xc8],                      // dec rax
        &[0x6a, 0xff],                            // push -1
        &[0xfa],                                  // cli
        &[0xfb],                                  // sti
        &[0x0f, 0x0b],                            // ud2
    ];
    for &raw in x86_edges {
        let h = x86_hot
            .decode_hot_only(addr, raw, xctx)
            .unwrap_or_else(|| panic!("expected x86 hot hit for {raw:02x?}"));
        let r = x86_ref.decode(addr, raw, xctx).expect("x86 ref decode");
        assert_hot_matches_ref(
            "x86_edge",
            x86_ref.info(),
            addr,
            raw,
            &h,
            &r,
            ParityCheckOpts {
                check_display: true,
                is_rv: false,
            },
        );
    }

    let x86_sla_bytes = std::fs::read(Path::new(&sla_dir).join("x86/data/languages/x86-64.sla"))
        .expect("read x86-64.sla");
    let x86_exec = CompiledIsa::from_sla_bytes_exec_only(
        &x86_sla_bytes,
        CompileConfig {
            arch: Some(ArchId::X86_64),
            processor_spec: x86_ref.processor_spec().cloned(),
            ..CompileConfig::default()
        },
    )
    .expect("x86 exec_only");
    assert!(x86_exec.is_exec_only());
    assert!(x86_exec.hot_isa_enabled());

    // 2. aarch64 edge cases (incl. mrs/msr, ldr reg-off, ldrb idx, ror, ldxr/stxr, isb/svc/eret/wfi)
    let a64_ref = reg
        .load_language_with_config("AARCH64:LE:64:v8A", None, true)
        .expect("a64 ref");
    let a64_hot = a64_ref.with_hot_isa(true);
    assert!(a64_hot.hot_isa_enabled());
    let actx = a64_ref.default_context();
    let a64_edges: &[u32] = &[
        0xd503_201f, // nop
        0xd65f_03c0, // ret
        0x1400_0004, // b +0x10
        0x17ff_fffc, // b -0x10
        0x9400_0008, // bl +0x20
        0xd282_4680, // movz x0, #0x1234
        0xd2a2_4680, // movz x0, #0x1234, lsl #16
        0xd280_001f, // movz xzr, #0
        0x9280_0001, // movn x1, #0
        0x92a0_00a1, // movn x1, #0x5, lsl #16
        0x9280_001f, // movn xzr, #0
        0xf2b5_79a2, // movk x2, #0xabcd, lsl #16
        0xf280_0022, // movk x2, #0x1
        0xf280_003f, // movk xzr, #1
        0x5280_0240, // movz w0, #0x12
        0x1280_0000, // movn w0, #0
        0x9100_4020, // add x0, x1, #0x10
        0x9140_4020, // add x0, x1, #0x10, lsl #12
        0x9100_03fd, // mov x29, sp
        0x9100_83ff, // add sp, sp, #0x20
        0xd100_c3ff, // sub sp, sp, #0x30
        0xd140_4020, // sub x0, x1, #0x10, lsl #12
        0xaa01_03e0, // mov x0, x1
        0xaa02_0020, // orr x0, x1, x2
        0xaa1f_0020, // orr x0, x1, xzr
        0xaa02_003f, // orr xzr, x1, x2
        0x2a01_03e0, // mov w0, w1
        0x2a1f_03e0, // mov w0, wzr
        0xf940_0c20, // ldr x0, [x1, #0x18]
        0xf940_03e0, // ldr x0, [sp]
        0xf940_043f, // ldr xzr, [x1, #8]
        0xb940_0420, // ldr w0, [x1, #4]
        0xf900_0c20, // str x0, [x1, #0x18]
        0xf900_07ff, // str xzr, [sp, #8]
        0xb900_0420, // str w0, [x1, #4]
        0xa9be_7bfd, // stp x29, x30, [sp, #-0x20]!
        0xa901_0440, // stp x0, x1, [x2, #0x10]
        0xa900_0440, // stp x0, x1, [x2]
        0xa881_07e0, // stp x0, x1, [sp], #0x10
        0xa8c2_7bfd, // ldp x29, x30, [sp], #0x20
        0xa941_0440, // ldp x0, x1, [x2, #0x10]
        0xa940_03ff, // ldp xzr, x0, [sp]
        0xa9ff_7bfd, // ldp x29, x30, [sp, #-0x10]!
        // New AArch64 kernel ops:
        0xd538_4100, // mrs x0, sp_el0
        0xd518_4100, // msr sp_el0, x0
        0xd53b_4221, // mrs x1, daif
        0xd538_d082, // mrs x2, tpidr_el1
        0x3840_1420, // ldrb w0, [x1], #1
        0x3800_1420, // strb w0, [x1], #1
        0x7840_2c20, // ldrh w0, [x1, #2]!
        0x7800_2c20, // strh w0, [x1, #2]!
        0xf862_6820, // ldr x0, [x1, x2]
        0xf862_7820, // ldr x0, [x1, x2, lsl #3]
        0xb862_7820, // ldr w0, [x1, x2, lsl #2]
        0xf822_7820, // str x0, [x1, x2, lsl #3]
        0x3862_6820, // ldrb w0, [x1, x2]
        0xca02_1c20, // eor x0, x1, x2, lsl #7
        0xcac2_1c20, // eor x0, x1, x2, ror #7
        0x93c1_1c20, // ror x0, x1, #7
        0x1381_1c20, // ror w0, w1, #7
        0x93c2_1c20, // extr x0, x1, x2, #7
        0x9ac2_2c20, // ror x0, x1, x2
        0x1ac2_2c20, // ror w0, w1, w2
        0xc85f_7c20, // ldxr x0, [x1]
        0xc85f_fc20, // ldaxr x0, [x1]
        0xc803_7c20, // stxr w3, x0, [x1]
        0xc803_fc20, // stlxr w3, x0, [x1]
        0x8803_fc20, // stlxr w3, w0, [x1]
        0xf8e2_0020, // ldaddal x2, x0, [x1]
        0xf822_8020, // swp x2, x0, [x1]
        0xd503_3fdf, // isb
        0xd400_0001, // svc #0
        0xd69f_03e0, // eret
        0xd503_207f, // wfi
    ];
    for &word in a64_edges {
        let raw = word.to_le_bytes();
        let h = a64_hot
            .decode_hot_only(addr, &raw, actx)
            .unwrap_or_else(|| panic!("expected a64 hot hit for {word:#010x}"));
        let r = a64_ref.decode(addr, &raw, actx).expect("a64 ref decode");
        assert_hot_matches_ref(
            "a64_edge",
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
    }

    let hi_addr = Address::new(DEFAULT_RAM_SPACE, 0xffff_8000_0000_1000);
    for word in [0x1400_0004u32, 0x9400_0008u32] {
        let raw = word.to_le_bytes();
        let h = a64_hot
            .decode_hot_only(hi_addr, &raw, actx)
            .expect("hi hot");
        let r = a64_ref.decode(hi_addr, &raw, actx).expect("hi ref");
        assert_hot_matches_ref(
            "a64_hi",
            a64_ref.info(),
            hi_addr,
            &raw,
            &h,
            &r,
            ParityCheckOpts {
                check_display: true,
                is_rv: false,
            },
        );
    }

    // 2b. ARM32 + Thumb-16/Thumb-2 edge cases
    let arm_ref = reg
        .load_language_with_config("ARM:LE:32:v8", None, true)
        .expect("arm ref");
    let arm_hot = arm_ref.with_hot_isa(true);
    assert!(arm_hot.hot_isa_enabled());
    let arm_ctx = arm_ref.default_context();
    let mut thumb_ctx = arm_ctx;
    arm_ref
        .info()
        .set_context_field(&mut thumb_ctx, "TMode", 1)
        .expect("TMode=1");
    let arm_addr = Address::new(DEFAULT_RAM_SPACE, 0x10000);
    let arm32_edges: &[u32] = &[
        0xe320_f000, // nop
        0xe12f_ff1e, // bx lr
        0xea00_0010, // b +0x48
        0x0a00_0010, // beq +0x48
        0xeb00_0020, // bl +0x88
        0xe3a0_0042, // mov r0, #0x42
        0xe301_0234, // movw r0, #0x1234
        0xe345_0678, // movt r0, #0x5678
        0xe1a0_1002, // mov r1, r2
        0xe281_0010, // add r0, r1, #0x10
        0xe081_0002, // add r0, r1, r2
        0xe241_0004, // sub r0, r1, #0x4
        0xe350_0000, // cmp r0, #0
        0xe591_0008, // ldr r0, [r1, #8]
        0xe581_000c, // str r0, [r1, #0xc]
        0xe511_0004, // ldr r0, [r1, #-4]
    ];
    for &word in arm32_edges {
        let raw = word.to_le_bytes();
        let h = arm_hot
            .decode_hot_only(arm_addr, &raw, arm_ctx)
            .unwrap_or_else(|| panic!("expected arm32 hot hit for {word:#010x}"));
        let r = arm_ref.decode(arm_addr, &raw, arm_ctx).expect("arm32 ref");
        assert_hot_matches_ref(
            "arm32_edge",
            arm_ref.info(),
            arm_addr,
            &raw,
            &h,
            &r,
            ParityCheckOpts {
                check_display: true,
                is_rv: false,
            },
        );
    }

    let thumb_edges: &[&[u8]] = &[
        &[0x05, 0x4b],             // ldr r3, [pc, #0x14]
        &[0x98, 0x47],             // blx r3
        &[0xc0, 0x46],             // mov r8, r8
        &[0x70, 0xb5],             // push {r4,r5,r6,lr}
        &[0x70, 0xbd],             // pop {r4,r5,r6,pc}
        &[0x12, 0xc0],             // stmia r0!, {r1,r4}
        &[0x2d, 0xe9, 0x30, 0x40], // push {r4,r5,lr}
        &[0xbd, 0xe8, 0x30, 0x80], // pop.w {r4,r5,pc}
        &[0x4d, 0xf8, 0x04, 0x4d], // push.w r4
        &[0x5d, 0xf8, 0x04, 0xeb], // pop.w lr
        &[0xbf, 0xf3, 0x5b, 0x8f], // dmb
        &[0xbf, 0xf3, 0x47, 0x8f], // dsb
        &[0xbf, 0xf3, 0x6f, 0x8f], // isb
        &[0xb3, 0xf8, 0x00, 0xf0], // pldw
        &[0xdd, 0xe9, 0x0e, 0x01], // ldrd r0, r1, [sp, #0x38]
        &[0xcd, 0xe9, 0x00, 0x43], // strd r4, r3, [sp, #0]
        &[0x22, 0xf8, 0x24, 0x3c], // strh r3, [r2, #-0x24]
        &[0x51, 0xf8, 0x22, 0x30], // ldr.w r3, [r1, r2, lsl #2]
        &[0x00, 0xf1, 0x3c, 0x08], // add.w r8, r0, #0x3c
        &[0x4f, 0xf0, 0x80, 0x41], // mov.w r1, #0x40000000
        &[0x43, 0xf0, 0x02, 0x03], // orr r3, r3, #2
        &[0x22, 0xf0, 0x01, 0x02], // bic r2, r2, #1
        &[0x91, 0xf0, 0x00, 0x0f], // teq r1, #0
        &[0x09, 0xeb, 0xc9, 0x03], // add.w r3, r9, r9, lsl #3
        &[0x4f, 0xea, 0xc2, 0x03], // lsl.w r3, r2, #3
        &[0x03, 0xf2, 0x10, 0x12], // addw r2, r3, #0x110
    ];
    for &raw in thumb_edges {
        let h = arm_hot
            .decode_hot_only(arm_addr, raw, thumb_ctx)
            .unwrap_or_else(|| panic!("expected thumb hot hit for {raw:02x?}"));
        let r = arm_ref.decode(arm_addr, raw, thumb_ctx).expect("thumb ref");
        assert_hot_matches_ref(
            "thumb_edge",
            arm_ref.info(),
            arm_addr,
            raw,
            &h,
            &r,
            ParityCheckOpts {
                check_display: true,
                is_rv: false,
            },
        );
    }

    // ARMv8 `0xf3bf 0x8f44` is `pssbb` (not `dsb #0x4`); must fall back to SLEIGH.
    let pssbb = [0xbf, 0xf3, 0x44, 0x8f];
    assert!(
        arm_hot
            .decode_hot_only(arm_addr, &pssbb, thumb_ctx)
            .is_none(),
        "v8 0xf3bf 0x8f44 (pssbb) must bypass hot_isa dsb"
    );
    let pssbb_dec = arm_hot.decode(arm_addr, &pssbb, thumb_ctx).expect("pssbb");
    assert_eq!(pssbb_dec.mnemonic, "pssbb");
    assert_eq!(
        pssbb_dec,
        arm_ref
            .decode(arm_addr, &pssbb, thumb_ctx)
            .expect("pssbb ref")
    );

    // ARMv6 (`ARM6_le.sla`, `VERSION_6T2` without `VERSION_7`) has no Thumb-2 `dsb`/`dmb`/`isb`.
    let arm6_ref = reg
        .load_language_with_config("ARM:LE:32:v6", None, true)
        .expect("arm6 ref");
    let arm6_hot = arm6_ref.with_hot_isa(true);
    let mut arm6_tctx = arm6_ref.default_context();
    arm6_ref
        .info()
        .set_context_field(&mut arm6_tctx, "TMode", 1)
        .expect("arm6 TMode=1");
    for raw in [
        [0xbf, 0xf3, 0x4f, 0x8f],
        [0xbf, 0xf3, 0x5f, 0x8f],
        [0xbf, 0xf3, 0x6f, 0x8f],
    ] {
        assert!(
            arm6_hot
                .decode_hot_only(arm_addr, &raw, arm6_tctx)
                .is_none(),
            "v6 must not hot-decode ARMv7+ barrier {raw:02x?}"
        );
        assert!(arm6_ref.decode(arm_addr, &raw, arm6_tctx).is_err());
        assert!(arm6_hot.decode(arm_addr, &raw, arm6_tctx).is_err());
    }

    // ARMv7/Cortex/v8-m barrier parity across `0x8f40..=0x8f6f`.
    for lang in ["ARM:LE:32:v7", "ARM:LE:32:Cortex", "ARM:LE:32:v8-m"] {
        let vref = reg.load_language_with_config(lang, None, true).expect(lang);
        let vhot = vref.with_hot_isa(true);
        let mut vctx = vref.default_context();
        vref.info()
            .set_context_field(&mut vctx, "TMode", 1)
            .expect("TMode=1");
        assert!(
            vhot.decode_hot_only(arm_addr, &[0xbf, 0xf3, 0x5f, 0x8f], vctx)
                .is_some(),
            "{lang} should hot-decode dmb"
        );
        for lo in 0x40u8..=0x6f {
            let raw = [0xbf, 0xf3, lo, 0x8f];
            let r = vref.decode(arm_addr, &raw, vctx).expect(lang);
            let h = vhot.decode(arm_addr, &raw, vctx).expect(lang);
            assert_hot_matches_ref(
                lang,
                vref.info(),
                arm_addr,
                &raw,
                &h,
                &r,
                ParityCheckOpts {
                    check_display: true,
                    is_rv: false,
                },
            );
        }
    }

    // 3. Full corpus sweep (and speed/hit-rate measurement).
    struct CorpusTarget<'a> {
        label: &'a str,
        compiler: &'a str,
        ref_isa: &'a CompiledIsa,
        hot_isa: &'a CompiledIsa,
        ctx: gndli_sleigh::ContextState,
        stride: usize,
    }
    let targets = [
        CorpusTarget {
            label: "x86_64",
            compiler: "gcc",
            ref_isa: &x86_ref,
            hot_isa: &x86_hot,
            ctx: xctx,
            stride: 1,
        },
        CorpusTarget {
            label: "aarch64",
            compiler: "aarch64-linux-gnu-gcc",
            ref_isa: &a64_ref,
            hot_isa: &a64_hot,
            ctx: actx,
            stride: 4,
        },
    ];
    for t in &targets {
        let mut samples: Vec<(u64, Vec<u8>)> = Vec::new();
        for opt in ["O0", "O2", "O3"] {
            let dir = corpus.join(t.compiler).join(opt);
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut paths: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.ends_with(".elf") && !n.ends_with(".stripped.elf"))
                })
                .collect();
            paths.sort();
            for p in paths {
                let data = std::fs::read(&p).expect("read elf");
                for slice in extract_elf_text(&data, false) {
                    let mut pos = 0usize;
                    while pos < slice.bytes.len() {
                        let win = &slice.bytes[pos..slice.bytes.len().min(pos + 16)];
                        let cur_addr = Address::new(DEFAULT_RAM_SPACE, slice.va + pos as u64);
                        match t.ref_isa.decode(cur_addr, win, t.ctx) {
                            Ok(d) => {
                                samples.push((
                                    slice.va + pos as u64,
                                    win[..usize::from(d.len)].to_vec(),
                                ));
                                pos += usize::from(d.len.max(1));
                            }
                            Err(_err) => pos += t.stride,
                        }
                    }
                }
            }
        }
        assert!(!samples.is_empty(), "{}: no corpus samples", t.label);

        let mut hits = 0usize;
        for (va, raw) in &samples {
            let cur_addr = Address::new(DEFAULT_RAM_SPACE, *va);
            if let Some(h) = t.hot_isa.decode_hot_only(cur_addr, raw, t.ctx) {
                let r = t.ref_isa.decode(cur_addr, raw, t.ctx).expect("ref");
                assert_hot_matches_ref(
                    t.label,
                    t.ref_isa.info(),
                    cur_addr,
                    raw,
                    &h,
                    &r,
                    ParityCheckOpts {
                        check_display: true,
                        is_rv: false,
                    },
                );
                hits += 1;
            }
        }
        let hit_pct = 100.0 * (hits as f64) / (samples.len() as f64);

        let t0 = Instant::now();
        for (va, raw) in &samples {
            let _d = t
                .ref_isa
                .decode(Address::new(DEFAULT_RAM_SPACE, *va), raw, t.ctx);
        }
        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        for (va, raw) in &samples {
            let _d = t
                .hot_isa
                .decode(Address::new(DEFAULT_RAM_SPACE, *va), raw, t.ctx);
        }
        let hot_ms = t1.elapsed().as_secs_f64() * 1000.0;

        println!(
            "[hot_isa] {}: hits={hits}/{} ({hit_pct:.1}%), ref={ref_ms:.2}ms, hot={hot_ms:.2}ms, speedup={:.2}x",
            t.label,
            samples.len(),
            ref_ms / hot_ms.max(0.001)
        );
        assert!(hits > 0, "{}: expected >0 hot_isa hits", t.label);
    }

    // 4. Cross-check hot_isa edge cases against WazabinBackend when GONDELI_SLEIGH_DIR is set.
    if let Some(spec_dir) = env::var_os("GONDELI_SLEIGH_DIR") {
        let mut wreg = LanguageRegistry::new();
        wreg.scan_processors_dir(Path::new(&spec_dir))
            .expect("scan spec");
        let wx = wreg
            .load_language_with_config("x86:LE:64:default", Some("gcc"), false)
            .expect("waz x86");
        let wx_hot = wx.with_hot_isa(true);
        let wx_ctx = wx.default_context();
        for &raw in &x86_edges[..26] {
            let h = wx_hot.decode_hot_only(addr, raw, wx_ctx).expect("wx hot");
            let r = wx.decode(addr, raw, wx_ctx).expect("wx ref");
            assert_hot_matches_ref(
                "waz_x86",
                wx.info(),
                addr,
                raw,
                &h,
                &r,
                ParityCheckOpts {
                    check_display: false,
                    is_rv: false,
                },
            );
            assert_eq!(h.mnemonic, r.mnemonic);
        }
        let wa = wreg
            .load_language_with_config("AARCH64:LE:64:v8A", None, false)
            .expect("waz a64");
        let wa_hot = wa.with_hot_isa(true);
        let wa_ctx = wa.default_context();
        for &word in &a64_edges[..43] {
            let raw = word.to_le_bytes();
            let h = wa_hot.decode_hot_only(addr, &raw, wa_ctx).expect("wa hot");
            let r = wa.decode(addr, &raw, wa_ctx).expect("wa ref");
            assert_hot_matches_ref(
                "waz_a64",
                wa.info(),
                addr,
                &raw,
                &h,
                &r,
                ParityCheckOpts {
                    check_display: false,
                    is_rv: false,
                },
            );
            assert_eq!(h.mnemonic, r.mnemonic);
        }
    }
}
