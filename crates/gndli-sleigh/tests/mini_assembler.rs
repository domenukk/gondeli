//! Offline and external roundtrip tests for `MiniAssembler`, `emit_detour`, and `emit_nop_sled`.

use std::env;
use std::path::Path;

use gndli_core::{Address, AddressSpaceId, ArchId};
use gndli_sleigh::{
    DecodedInst, LanguageRegistry, MAX_NOP_SLED_BYTES, MiniAssembler, PcodeOp, emit_detour,
    emit_nop_sled,
};

#[test]
fn mini_assembler_offline_errors_and_nop_sleds() {
    assert_eq!(
        emit_nop_sled(ArchId::X86_64, 5).expect("x86 nop"),
        vec![0x90; 5]
    );
    assert_eq!(emit_nop_sled(ArchId::Aarch64, 8).expect("a64 nop").len(), 8);
    assert!(emit_nop_sled(ArchId::Aarch64, 6).is_err());
    assert!(emit_nop_sled(ArchId::Arm, 2).is_err());
    assert_eq!(emit_nop_sled(ArchId::Thumb, 6).expect("thumb nop").len(), 6);
    assert!(emit_nop_sled(ArchId::Thumb, 3).is_err());
    assert!(emit_nop_sled(ArchId::Riscv64, 2).is_err());
    assert!(emit_nop_sled(ArchId::X86_64, MAX_NOP_SLED_BYTES + 1).is_err());
    assert!(emit_nop_sled(ArchId::Custom(99), 4).is_err());

    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "jmp 0x200000000").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "b 0x1002").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "b 0x20000000").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Arm, 0x1000, "b 0x1002").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Arm, 0x1000, "b 0x10000000").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "b 0x1001").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "b 0x20000000").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Riscv64, 0x1000, "j 0x1001").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Riscv64, 0x1000, "j 0x1000000").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Custom(1), 0x1000, "nop").is_err());
    assert!(MiniAssembler::assemble(ArchId::X86_64, 0x1000, "   ").is_err());

    let a = MiniAssembler::assemble(ArchId::X86_64, 0x1000, "xor eax, eax; ret").expect("asm");
    let b = MiniAssembler::assemble(ArchId::X86_64, 0x1000, "XOR EAX, EAX\nRET").expect("asm2");
    assert_eq!(a, b);
    assert_eq!(a, vec![0x31, 0xc0, 0xc3]);

    assert!(MiniAssembler::assemble_one(ArchId::Arm, 0x1_0000_0000, "b 0x100000004").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Arm, 0xffff_fff0, "b 0x100000000").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1_0000_0000, "b 0x100000002").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0xffff_fff0, "b 0x100000000").is_err());
    assert!(emit_detour(ArchId::Arm, 0x1_0000_0000, 0x1000).is_err());
    assert!(emit_detour(ArchId::Thumb, 0x1_0000_0000, 0x1000).is_err());

    assert_eq!(
        MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "movz x0, #0")
            .expect("movz 0")
            .len(),
        4
    );
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "movz x0, #0x12340000")
            .expect("movz shifted")
            .len(),
        4
    );
    assert!(MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "movz x0, #0x10001").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "movz x0, #-1").is_err());
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "mov x0, #0x10001")
            .expect("mov 2 chunks")
            .len(),
        8
    );

    for val in [
        -0x8000_0800i64,
        -0x8000_0001,
        -0x8000_0000,
        0x7fff_f7ff,
        0x7fff_f800,
        i64::MIN,
        i64::MAX,
    ] {
        let src = if val < 0 {
            format!("li a0, -{:#x}", val.unsigned_abs())
        } else {
            format!("li a0, {val:#x}")
        };
        let bytes = MiniAssembler::assemble_one(ArchId::Riscv64, 0x1000, &src).expect(&src);
        let mut reg_a0 = 0i64;
        let (chunks, rem) = bytes.as_chunks::<4>();
        assert!(rem.is_empty(), "rv64 `{src}` non-multiple of 4");
        for &chunk in chunks {
            let w = u32::from_le_bytes(chunk);
            let opc = w & 0x7f;
            let imm_i = ((w as i32) >> 20) as i64;
            match opc {
                0x37 => reg_a0 = ((w & 0xffff_f000) as i32) as i64,
                0x13 => match (w >> 12) & 7 {
                    0 => {
                        let rs1 = (w >> 15) & 0x1f;
                        reg_a0 = (if rs1 == 0 { 0 } else { reg_a0 }).wrapping_add(imm_i);
                    }
                    1 => reg_a0 = reg_a0.wrapping_shl((imm_i & 0x3f) as u32),
                    f3 => panic!("unexpected funct3 {f3} in {src}"),
                },
                other => panic!("unexpected rv64 opcode {other:#x} in {src}"),
            }
        }
        assert_eq!(reg_a0, val, "rv64 `{src}` mismatch");
    }

    let x_far = emit_detour(ArchId::X86_64, 0x1000, 0x1_2345_6789_abcd).expect("x86 far");
    assert_eq!(x_far.len(), 14);
    assert_eq!(&x_far[6..14], &0x1_2345_6789_abcdu64.to_le_bytes());

    let a_far = emit_detour(ArchId::Aarch64, 0x1000, 0x1_2345_6789_abc0).expect("a64 far");
    assert_eq!(a_far.len(), 16);
    assert_eq!(&a_far[8..16], &0x1_2345_6789_abc0u64.to_le_bytes());

    let arm_far = emit_detour(ArchId::Arm, 0x1000, 0x8000_1234).expect("arm far");
    assert_eq!(arm_far.len(), 8);
    assert_eq!(&arm_far[4..8], &0x8000_1234u32.to_le_bytes());

    let rv_far = emit_detour(ArchId::Riscv64, 0x1000, 0x1_2345_6789_abc0).expect("rv far");
    assert_eq!(rv_far.len(), 20);
    assert_eq!(&rv_far[12..20], &0x1_2345_6789_abc0u64.to_le_bytes());
}

fn direct_target_of(inst: &DecodedInst, want_op: PcodeOp, ram_sp: AddressSpaceId) -> Option<u64> {
    inst.ops.iter().find_map(|o| {
        if o.op == want_op
            && let Some(first) = o.inputs.first()
            && first.space == ram_sp
        {
            Some(first.offset)
        } else {
            None
        }
    })
}

struct AsmCase<'a> {
    lang: &'a str,
    cc: Option<&'a str>,
    arch: ArchId,
    base: u64,
    thumb: bool,
    insns: &'a [AsmExpect<'a>],
}

struct AsmExpect<'a> {
    src: &'a str,
    target: Option<(PcodeOp, u64)>,
}

const fn exp(src: &str) -> AsmExpect<'_> {
    AsmExpect { src, target: None }
}

const fn exp_t(src: &str, op: PcodeOp, va: u64) -> AsmExpect<'_> {
    AsmExpect {
        src,
        target: Some((op, va)),
    }
}

#[test]
fn mini_assembler_roundtrips_through_compiled_isa_all_arches() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let mut reg = LanguageRegistry::new();
    reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");

    let cases: &[AsmCase<'_>] = &[
        AsmCase {
            lang: "x86:LE:64:default",
            cc: Some("gcc"),
            arch: ArchId::X86_64,
            base: 0x401000,
            thumb: false,
            insns: &[
                exp("nop"),
                exp("ret"),
                exp("int3"),
                exp("trap"),
                exp_t("jmp 0x402000", PcodeOp::Branch, 0x402000),
                exp_t("jmp 0x400f00", PcodeOp::Branch, 0x400f00),
                exp_t("call 0x403000", PcodeOp::Call, 0x403000),
                exp("xor eax, eax"),
                exp("xor rax, 1"),
                exp("mov rax, 0x1122334455667788"),
                exp("mov r12d, 42"),
                exp("syscall"),
                exp("push r12"),
                exp("pop rbx"),
                exp("mov rax, rbx"),
                exp("mov eax, r9d"),
                exp("add rax, 0x10"),
                exp("sub rsp, 0x200"),
                exp("and eax, ebx"),
                exp("or r8, r9"),
                exp("cmp eax, -1"),
                exp("test rax, rax"),
                exp("jmp rax"),
                exp("call r11"),
                exp_t("je 0x402000", PcodeOp::CBranch, 0x402000),
                exp_t("jne 0x400f00", PcodeOp::CBranch, 0x400f00),
            ],
        },
        AsmCase {
            lang: "AARCH64:LE:64:v8A",
            cc: None,
            arch: ArchId::Aarch64,
            base: 0x401000,
            thumb: false,
            insns: &[
                exp("nop"),
                exp("ret"),
                exp("brk #0x12"),
                exp("trap"),
                exp_t("b 0x402000", PcodeOp::Branch, 0x402000),
                exp_t("b 0x400f00", PcodeOp::Branch, 0x400f00),
                exp_t("bl 0x403000", PcodeOp::Call, 0x403000),
                exp("mov x0, #0x1234"),
                exp("mov x1, #-1"),
                exp("mov x2, #0x1122334455667788"),
                exp("mov w3, #0xdeadbeef"),
                exp("svc #0"),
                exp("br x16"),
                exp("blr x8"),
                exp("mov x0, x1"),
                exp("mov w2, w3"),
                exp("add x0, x1, x2"),
                exp("sub sp, sp, #0x20"),
                exp("sub x0, xzr, x1"),
                exp("and x0, x1, x2"),
                exp("orr x0, x1, x2"),
                exp("eor w0, w1, w2"),
                exp_t("b.eq 0x402000", PcodeOp::CBranch, 0x402000),
                exp_t("b.ne 0x400f00", PcodeOp::CBranch, 0x400f00),
            ],
        },
        AsmCase {
            lang: "ARM:LE:32:v8",
            cc: None,
            arch: ArchId::Arm,
            base: 0x10000,
            thumb: false,
            insns: &[
                exp("nop"),
                exp("ret"),
                exp("trap"),
                exp_t("b 0x12000", PcodeOp::Branch, 0x12000),
                exp_t("b 0x0f000", PcodeOp::Branch, 0x0f000),
                exp_t("bl 0x13000", PcodeOp::Call, 0x13000),
                exp("mov r0, #0x42"),
                exp("mov r1, #0x12345678"),
                exp("svc #0"),
                exp("bx lr"),
                exp("blx r3"),
                exp("mov r0, r1"),
                exp("add r0, pc, #4"),
                exp("sub r0, pc, #4"),
            ],
        },
        AsmCase {
            lang: "ARM:LE:32:v8",
            cc: None,
            arch: ArchId::Thumb,
            base: 0x10000,
            thumb: true,
            insns: &[
                exp("nop"),
                exp("ret"),
                exp("trap"),
                exp_t("b 0x10040", PcodeOp::Branch, 0x10040),
                exp_t("b 0x20000", PcodeOp::Branch, 0x20000),
                exp_t("b 0x08000", PcodeOp::Branch, 0x08000),
                exp_t("bl 0x14000", PcodeOp::Call, 0x14000),
                exp("mov r0, #0x42"),
                exp("mov r1, #0x12345678"),
                exp("svc #0"),
                exp("bx lr"),
                exp("blx r3"),
                exp("mov r0, r1"),
            ],
        },
        AsmCase {
            lang: "RISCV:LE:64:default",
            cc: Some("gcc"),
            arch: ArchId::Riscv64,
            base: 0x10000,
            thumb: false,
            insns: &[
                exp("nop"),
                exp("ret"),
                exp("ebreak"),
                exp("trap"),
                exp_t("j 0x12000", PcodeOp::Branch, 0x12000),
                exp_t("j 0x0f000", PcodeOp::Branch, 0x0f000),
                exp_t("jal 0x13000", PcodeOp::Call, 0x13000),
                exp("mov a0, 42"),
                exp("mov a1, 0x12345"),
                exp("mov a2, 0x1122334455667788"),
                exp("ecall"),
                exp("mv a0, a1"),
                exp("jr t0"),
                exp("jr ra"),
                exp("addi sp, sp, -16"),
                exp("add a0, a1, a2"),
                exp("sub a0, a1, a2"),
                exp("xor a0, a1, a2"),
                exp_t("beq a0, zero, 0x10020", PcodeOp::CBranch, 0x10020),
                exp_t("bne a0, a1, 0x0ffe0", PcodeOp::CBranch, 0x0ffe0),
            ],
        },
    ];

    for case in cases {
        let isa = reg
            .load_language_with_config(case.lang, case.cc, true)
            .expect(case.lang);
        let mut ctx = isa.default_context();
        if case.thumb {
            isa.info()
                .set_context_field(&mut ctx, "TMode", 1)
                .expect("TMode=1");
        }
        let ram = isa.info().default_space;

        for item in case.insns {
            let bytes = MiniAssembler::assemble_verified(&isa, case.arch, case.base, ctx, item.src)
                .unwrap_or_else(|e| panic!("{} `{}`: {e}", case.arch, item.src));
            let mut pos = 0usize;
            let mut first_dec = None;
            while pos < bytes.len() {
                let d = isa
                    .decode(
                        Address::new(ram, case.base + pos as u64),
                        &bytes[pos..],
                        ctx,
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "{} `{}` ({bytes:02x?}) decode@{pos}: {e}",
                            case.arch, item.src
                        )
                    });
                assert!(d.len > 0);
                if first_dec.is_none() {
                    first_dec = Some(d.clone());
                }
                pos += usize::from(d.len);
            }
            assert_eq!(
                pos,
                bytes.len(),
                "{} `{}`: trailing bytes",
                case.arch,
                item.src
            );
            if let Some((want_op, want_va)) = item.target {
                let d = first_dec.expect("decoded");
                assert_eq!(
                    direct_target_of(&d, want_op, ram),
                    Some(want_va),
                    "{} `{}`: decoded target mismatch in {:?}",
                    case.arch,
                    item.src,
                    d.ops
                );
            }
        }

        let near_target = case.base + 0x100;
        let near = emit_detour(case.arch, case.base, near_target).expect("near detour");
        let d_near = isa
            .decode(Address::new(ram, case.base), &near, ctx)
            .expect("decode near detour");
        assert_eq!(usize::from(d_near.len), near.len());
        assert_eq!(
            direct_target_of(&d_near, PcodeOp::Branch, ram),
            Some(near_target),
            "{}: near detour target mismatch",
            case.arch
        );

        // `assemble_verified` must fail closed on `exec_only` decoders (no display mnemonics).
        let exec_isa = isa.as_exec_only();
        assert!(
            MiniAssembler::assemble_verified(&exec_isa, case.arch, case.base, ctx, "nop").is_err(),
            "{}: assemble_verified must reject exec_only decoder",
            case.arch
        );
        let wrong_arch = if case.arch == ArchId::X86_64 {
            ArchId::Aarch64
        } else {
            ArchId::X86_64
        };
        assert!(
            MiniAssembler::assemble_verified(&isa, wrong_arch, case.base, ctx, "nop").is_err(),
            "{}: assemble_verified must reject mismatched arch",
            case.arch
        );
    }
}
