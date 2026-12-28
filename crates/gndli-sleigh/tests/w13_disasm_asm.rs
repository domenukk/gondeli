//! Comprehensive offline and real-ISA tests for `Disassembler`, two-pass `frontend`,
//! expanded `MiniAssembler` (Tier 1), inverse `SleighAssembler` (Tier 2), and `Assembler`.

use std::env;
use std::path::Path;
use std::sync::Arc;

use gndli_core::{Address, ArchId};
use gndli_sleigh::{
    Assembler, CompileConfig, CompiledIsa, DisasmInsn, DisasmMode, DisasmOperand, DisasmOptions,
    DisasmSyntax, Disassembler, InsnGroup, LanguageRegistry, MiniAssembler, OperandAccess,
    SleighAssembler, emit_detour,
};

#[test]
fn disasm_mode_bitflags_and_serde_roundtrip() {
    let mut mode = DisasmMode::DEFAULT;
    assert!(mode.is_empty());
    assert_eq!(mode.bits(), 0);

    mode.insert(DisasmMode::THUMB);
    mode |= DisasmMode::LITTLE_ENDIAN;
    assert!(mode.contains(DisasmMode::THUMB));
    assert!(mode.contains(DisasmMode::LITTLE_ENDIAN));
    assert!(!mode.contains(DisasmMode::ARM));
    assert!(mode.intersects(DisasmMode::ARM | DisasmMode::THUMB));

    mode.remove(DisasmMode::LITTLE_ENDIAN);
    assert_eq!(mode, DisasmMode::THUMB);

    let trunc = DisasmMode::from_bits_truncate(u32::MAX);
    assert!(trunc.contains(DisasmMode::BIG_ENDIAN));
    assert!((!DisasmMode::DEFAULT).contains(DisasmMode::MODE64));

    let encoded = serde_json::to_string(&mode).expect("serialize mode");
    let decoded: DisasmMode = serde_json::from_str(&encoded).expect("deserialize mode");
    assert_eq!(mode, decoded);
}

#[test]
fn offline_disassembler_detail_skip_data_and_gisa() {
    let spec = "\
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0 size=4 [ pc sp r0 r1 flags ];
define token op(8) opc=(0,7);
define pcodeop syscall;
:nop is opc=0x00 { }
:add r0, r1 is opc=0x01 { flags = r0 + r1; r0 = r0 + r1; }
:syscall is opc=0x02 { syscall(); }
:ret is opc=0x03 { return [pc]; }
";
    let isa = Arc::new(
        CompiledIsa::from_slaspec_str("tiny.slaspec", spec, CompileConfig::default())
            .expect("compile tiny"),
    );
    let dis = Disassembler::new(Arc::clone(&isa));
    let code = [0x00u8, 0x01, 0xff, 0x02, 0x03];

    // Without skip_data, invalid byte 0xff fails.
    assert!(
        dis.disasm_bytes(0x1000, &code, &DisasmOptions::default())
            .is_err()
    );

    let opts = DisasmOptions {
        count: None,
        detail: true,
        include_pcode: true,
        syntax: DisasmSyntax::Intel,
        skip_data: true,
        mode: DisasmMode::DEFAULT,
        lowercase: true,
    };
    let insns = dis
        .disasm_bytes(0x1000, &code, &opts)
        .expect("disasm with skip_data");
    assert_eq!(insns.len(), 5);
    assert_eq!(insns[0].mnemonic, "nop");
    assert_eq!(insns[1].mnemonic, "add");
    let d1 = insns[1].detail.as_ref().expect("detail");
    assert!(d1.regs_read.contains(&"r0".to_string()));
    assert!(d1.regs_read.contains(&"r1".to_string()));
    assert!(d1.regs_write.contains(&"r0".to_string()));
    assert!(d1.implicit_regs_write.contains(&"flags".to_string()));
    assert!(!d1.regs_write.contains(&"flags".to_string()));
    assert_eq!(
        d1.operands.first(),
        Some(&DisasmOperand::Reg {
            name: "r0".to_string(),
            size: 4,
            access: OperandAccess::ReadWrite,
        })
    );

    assert_eq!(insns[2].mnemonic, ".byte");
    assert_eq!(insns[2].op_str, "0xff");
    assert_eq!(insns[2].size, 1);
    assert!(
        insns[2]
            .detail
            .as_ref()
            .expect("data detail")
            .groups
            .contains(&InsnGroup::Data)
    );
    assert!(
        insns[3]
            .detail
            .as_ref()
            .expect("syscall detail")
            .groups
            .contains(&InsnGroup::Syscall)
    );
    assert!(
        insns[4]
            .detail
            .as_ref()
            .expect("ret detail")
            .groups
            .contains(&InsnGroup::Ret)
    );
    assert!(insns[1].pcode.as_ref().is_some_and(|p| !p.is_empty()));

    // `disasm_iter` with count limit.
    let iter_opts = DisasmOptions {
        count: Some(2),
        ..opts.clone()
    };
    let via_iter: Vec<DisasmInsn> = dis
        .disasm_iter(0x1000, &code, iter_opts)
        .collect::<Result<Vec<_>, _>>()
        .expect("iter");
    assert_eq!(via_iter, insns[..2]);

    // `from_gisa` round-trip.
    let gisa = isa.to_bytes().expect("to_bytes");
    let dis2 = Disassembler::from_gisa(&gisa).expect("from_gisa");
    let one = dis2.disasm_one(0x2000, &[0x03], &opts).expect("disasm_one");
    assert_eq!(one.address, 0x2000);
    assert_eq!(one.mnemonic, "ret");

    // Serde round-trip of DisasmInsn.
    let json = serde_json::to_string(&insns[1]).expect("ser insn");
    let back: DisasmInsn = serde_json::from_str(&json).expect("de insn");
    assert_eq!(back, insns[1]);

    // Mode conflict errors.
    let mut dis_mut = dis;
    assert!(
        dis_mut
            .set_mode(DisasmMode::ARM | DisasmMode::THUMB)
            .is_err()
    );
    assert!(
        dis_mut
            .set_mode(DisasmMode::MODE32 | DisasmMode::MODE64)
            .is_err()
    );
    assert!(dis_mut.set_mode(DisasmMode::BIG_ENDIAN).is_err());

    // SleighAssembler rejects wazabin-backed ISA cleanly.
    assert!(SleighAssembler::new(isa).is_err());
}

#[test]
fn frontend_labels_locals_directives_exprs_comments_and_resolver() {
    let src = r#"
        /* header block comment */
        # full-line hash comment
        .equ BASE_OFF, (0x10 + 4) * 2 // 0x28
        start:
            jmp 1f # trailing hash comment
        1:
            mov eax, BASE_OFF
            jmp 1b
            jmp ext_sym + 4
        data:
            .byte 1, 2, 0x03
            .hword 0x1234
            .word 0xdeadbeef
            .quad 0x0102030405060708
            .ascii "AB"
            .asciz "C\n"
            .zero 2, 0xcc
            .align 8, 0x90
            .org 0x1040, 0x00
    "#;
    let asm = Assembler::new(ArchId::X86_64);
    let resolved = asm
        .assemble_with_resolver(0x1000, src, &|name| {
            if name == "ext_sym" {
                Some(0x2000)
            } else {
                None
            }
        })
        .expect("assemble frontend program");
    assert_eq!(resolved.bytes.len(), 0x40);
    // `jmp 1f` jumps over 0 bytes: `eb 00`.
    assert_eq!(&resolved.bytes[0..2], &[0xeb, 0x00]);
    // `mov eax, 0x28`
    assert_eq!(&resolved.bytes[2..7], &[0xb8, 0x28, 0x00, 0x00, 0x00]);
    // `jmp 1b` -> from 0x1007, next=0x1009, target=0x1002 -> -7 = 0xf9.
    assert_eq!(&resolved.bytes[7..9], &[0xeb, 0xf9]);
    // `jmp 0x2004` -> from 0x1009, next=0x100e, rel = 0x0ff6.
    assert_eq!(&resolved.bytes[9..14], &[0xe9, 0xf6, 0x0f, 0x00, 0x00]);
    assert_eq!(&resolved.bytes[14..17], &[1, 2, 3]);
    assert_eq!(&resolved.bytes[17..19], &0x1234u16.to_le_bytes());
    assert_eq!(&resolved.bytes[19..23], &0xdead_beefu32.to_le_bytes());
    assert_eq!(
        &resolved.bytes[23..31],
        &0x0102_0304_0506_0708u64.to_le_bytes()
    );
    assert_eq!(&resolved.bytes[31..36], b"ABC\n\0");
    assert_eq!(&resolved.bytes[36..38], &[0xcc, 0xcc]);
    // Aligned to 8 from 38 -> 40 with 0x90.
    assert_eq!(&resolved.bytes[38..40], &[0x90, 0x90]);
    assert!(resolved.statement_count >= 12);

    // Bitwise/shift/pc expressions.
    let expr_bytes = MiniAssembler::assemble(
        ArchId::X86_64,
        0x1000,
        ".word ((1 << 8) | 0x0f) ^ 0x05; .word ~0; .word 17 % 5; .word (16 >> 2) + 1; .quad .",
    )
    .expect("exprs");
    assert_eq!(
        &expr_bytes[0..4],
        &(((1u32 << 8) | 0x0f) ^ 0x05).to_le_bytes()
    );
    assert_eq!(&expr_bytes[4..8], &(!0u32).to_le_bytes());
    assert_eq!(&expr_bytes[8..12], &2u32.to_le_bytes());
    assert_eq!(&expr_bytes[12..16], &5u32.to_le_bytes());
    assert_eq!(&expr_bytes[16..24], &0x1010u64.to_le_bytes());

    // Error paths: duplicate label, backwards .org, unterminated comment, unknown directive.
    assert!(MiniAssembler::assemble(ArchId::X86_64, 0x1000, "a: nop; a: ret").is_err());
    assert!(MiniAssembler::assemble(ArchId::X86_64, 0x1000, "nop; nop; .org 0x1001").is_err());
    assert!(MiniAssembler::assemble(ArchId::X86_64, 0x1000, "/* unterminated").is_err());
    assert!(MiniAssembler::assemble(ArchId::X86_64, 0x1000, ".bogus 1").is_err());
    assert!(MiniAssembler::assemble(ArchId::X86_64, 0x1000, ".word 1 / 0").is_err());
}

#[test]
fn frontend_branch_relaxation_and_arm_thumb_switch() {
    // Forward jump across > 127 bytes relaxes from 2B rel8 to 5B rel32, shifting `end`.
    let code = Assembler::new(ArchId::X86_64)
        .assemble(0x1000, "jmp far_end; .zero 140, 0x90; far_end: ret")
        .expect("relax x86_64");
    assert_eq!(code.bytes[0], 0xe9);
    assert_eq!(&code.bytes[1..5], &140i32.to_le_bytes());
    assert_eq!(code.bytes.len(), 5 + 140 + 1);
    assert_eq!(*code.bytes.last().expect("last"), 0xc3);

    // .arm / .thumb mode switching emits 4-byte ARM NOP then 2-byte Thumb NOP.
    let mixed = MiniAssembler::assemble(ArchId::Arm, 0x1000, ".arm; nop; .thumb; nop; .arm; ret")
        .expect("arm/thumb switch");
    assert_eq!(
        mixed,
        vec![0x00, 0xf0, 0x20, 0xe3, 0x00, 0xbf, 0x1e, 0xff, 0x2f, 0xe1]
    );
}

#[test]
fn tier1_x86_32_and_riscv32_detours_and_guards() {
    // IA-32 rejects 64-bit registers and r8..r15.
    assert!(MiniAssembler::assemble_one(ArchId::X86, 0x1000, "mov rax, rbx").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::X86, 0x1000, "push r8").is_err());
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::X86, 0x1000, "push ebp").expect("push ebp"),
        vec![0x55]
    );
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::X86, 0x1000, "mov ebp, esp").expect("mov ebp, esp"),
        vec![0x89, 0xe5]
    );
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::X86, 0x1000, "mov eax, [ebp + ecx*4 - 8]")
            .expect("sib"),
        vec![0x8b, 0x44, 0x8d, 0xf8]
    );
    assert_eq!(
        emit_detour(ArchId::X86, 0x1000, 0x2000).expect("x86 detour"),
        vec![0xe9, 0xfb, 0x0f, 0x00, 0x00]
    );

    // RV32 rejects 64-bit-only instructions and >32-bit `li`.
    assert!(MiniAssembler::assemble_one(ArchId::Riscv32, 0x1000, "ld a0, 0(sp)").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Riscv32, 0x1000, "sd a0, 0(sp)").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Riscv32, 0x1000, "li a0, 0x100000000").is_err());
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::Riscv32, 0x1000, "lw a0, 8(sp)")
            .expect("lw")
            .len(),
        4
    );
    assert_eq!(
        emit_detour(ArchId::Riscv32, 0x1000, 0x0100_0000)
            .expect("rv32 far detour")
            .len(),
        8
    );
}

#[test]
fn real_isa_disassembler_att_detail_and_modes() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let dis = Disassembler::from_sleigh_dir("x86_64", Path::new(&sla_dir), None)
        .expect("load x86_64 disasm");

    // push rbp; mov rbp, rsp; mov rax, qword ptr [rbp - 8]; add eax, 0x10; jmp 0x1020; ret
    let bytes = MiniAssembler::assemble(
        ArchId::X86_64,
        0x1000,
        "push rbp; mov rbp, rsp; mov rax, [rbp - 8]; add eax, 0x10; jmp 0x1020; ret",
    )
    .expect("assemble x64");
    let att_opts = DisasmOptions {
        detail: true,
        syntax: DisasmSyntax::Att,
        ..DisasmOptions::default()
    };
    let insns = dis
        .disasm_bytes(0x1000, &bytes, &att_opts)
        .expect("disasm att");
    assert_eq!(insns.len(), 6);
    assert_eq!(insns[0].mnemonic, "pushq");
    assert_eq!(insns[0].op_str, "%rbp");
    assert_eq!(insns[1].mnemonic, "movq");
    assert_eq!(insns[1].op_str, "%rsp, %rbp");
    assert_eq!(insns[2].mnemonic, "movq");
    assert_eq!(insns[2].op_str, "-0x8(%rbp), %rax");
    assert!(
        insns[2]
            .detail
            .as_ref()
            .expect("d2")
            .groups
            .contains(&InsnGroup::MemRead)
    );
    assert_eq!(
        insns[4].detail.as_ref().expect("d4").branch_target,
        Some(0x1020)
    );
    assert!(
        insns[5]
            .detail
            .as_ref()
            .expect("d5")
            .groups
            .contains(&InsnGroup::Ret)
    );

    // ARM <-> Thumb mode switching via Disassembler::set_mode.
    let mut arm_dis =
        Disassembler::from_sleigh_dir("arm", Path::new(&sla_dir), None).expect("load arm");
    let arm_nop = arm_dis
        .disasm_one(0x1000, &[0x00, 0xf0, 0x20, 0xe3], &DisasmOptions::default())
        .expect("arm nop");
    assert_eq!(arm_nop.size, 4);
    arm_dis.set_mode(DisasmMode::THUMB).expect("set thumb");
    let thumb_nop = arm_dis
        .disasm_one(0x1000, &[0x00, 0xbf], &DisasmOptions::default())
        .expect("thumb nop");
    assert_eq!(thumb_nop.size, 2);
}

#[test]
fn real_isa_expanded_tier1_roundtrips() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let mut reg = LanguageRegistry::new();
    let _n = reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");

    let x64 = Arc::new(
        reg.load_language("x86:LE:64:default", Some("gcc"))
            .expect("x64"),
    );
    let x64_asm = Assembler::with_isa(Arc::clone(&x64)).expect("x64 asm");
    let x64_stmts = [
        "lea rax, [rbp + rcx*8 - 0x10]",
        "lea rdi, [rip + 0x20]",
        "mov dword ptr [rsp + 4], 0x42",
        "movzx eax, byte ptr [rsi]",
        "movsx rdx, word ptr [rdi + 2]",
        "movsxd rax, ecx",
        "shl rax, 3",
        "shr ebx, cl",
        "sar r8, 1",
        "rol eax, 4",
        "ror edx, 2",
        "imul rax, rbx",
        "imul ecx, edx, 12",
        "inc rax",
        "dec ecx",
        "neg r9",
        "not r10d",
        "cmovne rax, rbx",
        "sete al",
        "xchg rax, rcx",
        "push 0x10",
        "leave",
        "cdq",
        "cqo",
        "rep movsb",
        "rep stosb",
    ];
    for stmt in x64_stmts {
        let bytes = x64_asm
            .assemble_one(0x401000, stmt)
            .unwrap_or_else(|e| panic!("x64 `{stmt}`: {e}"));
        assert!(!bytes.is_empty());
    }

    let x86 = Arc::new(
        reg.load_language("x86:LE:32:default", Some("gcc"))
            .expect("x86"),
    );
    let x86_asm = Assembler::with_isa(x86).expect("x86 asm");
    for stmt in [
        "push ebp",
        "mov ebp, esp",
        "sub esp, 0x10",
        "mov eax, [ebp + 8]",
        "leave",
        "ret",
    ] {
        let bytes = x86_asm
            .assemble_one(0x1000, stmt)
            .unwrap_or_else(|e| panic!("x86 `{stmt}`: {e}"));
        assert!(!bytes.is_empty());
    }

    let a64 = Arc::new(reg.load_language("AARCH64:LE:64:v8A", None).expect("a64"));
    let a64_asm = Assembler::with_isa(a64).expect("a64 asm");
    let a64_stmts = [
        "stp x29, x30, [sp, #-16]!",
        "ldp x29, x30, [sp], #16",
        "ldr x0, [sp, #8]",
        "str x1, [sp, #16]",
        "ldrb w2, [x0, #1]",
        "strh w3, [x0, #2]",
        "adr x0, 0x401020",
        "adrp x1, 0x405000",
        "cbz x0, 0x401040",
        "cbnz w1, 0x400fe0",
        "tbz x0, #3, 0x401010",
        "tbnz w1, #0, 0x401010",
        "cmp x0, #5",
        "cmn w1, w2",
        "tst x0, x1",
        "lsl x0, x1, #4",
        "lsr w0, w1, #2",
        "asr x0, x1, x2",
        "mul x0, x1, x2",
        "udiv w0, w1, w2",
        "sdiv x0, x1, x2",
        "movk x0, #0x1234, lsl #16",
        "movn x1, #0xff",
        "mvn x2, x3",
        "neg x4, x5",
        "mov x29, sp",
    ];
    for stmt in a64_stmts {
        let bytes = a64_asm
            .assemble_one(0x401000, stmt)
            .unwrap_or_else(|e| panic!("a64 `{stmt}`: {e}"));
        assert_eq!(bytes.len(), 4);
    }

    let arm = Arc::new(reg.load_language("ARM:LE:32:v8", None).expect("arm"));
    let arm_asm = Assembler::with_isa(Arc::clone(&arm)).expect("arm asm");
    for stmt in [
        "push {r0-r3, lr}",
        "pop {r0-r3, pc}",
        "ldr r0, [sp, #4]",
        "str r1, [r0, #-8]",
        "cmp r0, #1",
        "and r0, r1, r2",
        "orr r0, r1, #0xff",
        "eor r0, r1, r2",
        "lsl r0, r1, #3",
        "lsr r0, r1, #1",
        "asr r0, r1, #2",
        "beq 0x10100",
        "adr r0, 0x10020",
    ] {
        let bytes = arm_asm
            .assemble_one(0x10000, stmt)
            .unwrap_or_else(|e| panic!("arm `{stmt}`: {e}"));
        assert_eq!(bytes.len(), 4);
    }

    let mut thumb_asm = Assembler::with_isa(arm).expect("thumb asm");
    thumb_asm.set_mode(DisasmMode::THUMB).expect("set thumb");
    for stmt in [
        "push {r0-r3, lr}",
        "pop {r0-r3, pc}",
        "ldr r0, [sp, #4]",
        "str r1, [r0, #8]",
        "cmp r0, #1",
        "beq 0x10020",
        "bne 0x10800",
        "cbz r0, 0x10010",
        "adr r0, 0x10020",
    ] {
        let bytes = thumb_asm
            .assemble_one(0x10000, stmt)
            .unwrap_or_else(|e| panic!("thumb `{stmt}`: {e}"));
        assert!(bytes.len() == 2 || bytes.len() == 4);
    }

    let rv64 = Arc::new(
        reg.load_language("RISCV:LE:64:default", Some("gcc"))
            .expect("rv64"),
    );
    let rv64_asm = Assembler::with_isa(rv64).expect("rv64 asm");
    for stmt in [
        "lui a0, 0x12345",
        "auipc a1, 0x1",
        "lw a0, 0(sp)",
        "ld a1, 8(sp)",
        "lbu a2, 1(a0)",
        "sw a0, 0(sp)",
        "sd a1, 8(sp)",
        "jalr ra, a0, 0",
        "sll a0, a1, a2",
        "srl a0, a1, a2",
        "sra a0, a1, a2",
        "slli a0, a1, 5",
        "srli a0, a1, 3",
        "srai a0, a1, 2",
        "slt a0, a1, a2",
        "sltu a0, a1, a2",
        "slti a0, a1, 7",
        "sltiu a0, a1, 7",
        "mul a0, a1, a2",
        "div a0, a1, a2",
        "rem a0, a1, a2",
    ] {
        let bytes = rv64_asm
            .assemble_one(0x10000, stmt)
            .unwrap_or_else(|e| panic!("rv64 `{stmt}`: {e}"));
        assert_eq!(bytes.len(), 4);
    }

    // `Assembler::with_isa` and `SleighAssembler::new` fail loudly on `exec_only`.
    let exec_x64 = Arc::new(x64.as_exec_only());
    assert!(Assembler::with_isa(Arc::clone(&exec_x64)).is_err());
    assert!(SleighAssembler::new(exec_x64).is_err());
}

#[test]
fn real_isa_sleigh_assembler_multi_isa_roundtrips() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let mut reg = LanguageRegistry::new();
    let _n = reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");

    // Probe real decoded instructions across 7 distinct architectures (including big-endian
    // MIPS & PowerPC, 8-bit Harvard AVR, and ARM/AArch64/RISC-V/x86_64) by assembling
    // SLEIGH's canonical disassembly directly via Tier-2 `SleighAssembler` and verifying the
    // output decodes back identically!
    struct Probe<'a> {
        lang: &'a str,
        addr: u64,
        samples: &'a [&'a [u8]],
    }
    let probes: &[Probe<'_>] = &[
        Probe {
            lang: "x86:LE:64:default",
            addr: 0x401000,
            samples: &[
                &[0x90],             // NOP
                &[0xc3],             // RET
                &[0x0f, 0x05],       // SYSCALL
                &[0x55],             // PUSH RBP
                &[0x48, 0x89, 0xe5], // MOV RBP,RSP
                &[0x48, 0x01, 0xd8], // ADD RAX,RBX
                &[0x31, 0xc0],       // XOR EAX,EAX
                &[0x0f, 0xc8],       // BSWAP EAX
            ],
        },
        Probe {
            lang: "AARCH64:LE:64:v8A",
            addr: 0x401000,
            samples: &[
                &0xd503_201fu32.to_le_bytes(), // nop
                &0xd65f_03c0u32.to_le_bytes(), // ret
                &0x8b02_0020u32.to_le_bytes(), // add x0,x1,x2
                &0xca02_0020u32.to_le_bytes(), // eor x0,x1,x2
            ],
        },
        Probe {
            lang: "RISCV:LE:64:default",
            addr: 0x10000,
            samples: &[
                &0x0000_0073u32.to_le_bytes(), // ecall
                &0x0010_0073u32.to_le_bytes(), // ebreak
                &0x00c5_8533u32.to_le_bytes(), // add a0,a1,a2
                &0x00c5_f533u32.to_le_bytes(), // and a0,a1,a2
            ],
        },
        Probe {
            lang: "MIPS:BE:32:default",
            addr: 0x400000,
            samples: &[
                &0x0000_0000u32.to_be_bytes(), // nop
                &0x2442_0001u32.to_be_bytes(), // addiu v0,v0,0x1
                &0x0085_1021u32.to_be_bytes(), // addu v0,a0,a1
                &0x0085_1025u32.to_be_bytes(), // or v0,a0,a1
            ],
        },
        Probe {
            lang: "ARM:LE:32:v8",
            addr: 0x10000,
            samples: &[
                &0xe320_f000u32.to_le_bytes(), // nop
                &0xe081_0002u32.to_le_bytes(), // add r0,r1,r2
                &0xe1a0_0001u32.to_le_bytes(), // mov r0,r1
            ],
        },
        Probe {
            lang: "avr8:LE:16:default",
            addr: 0x100,
            samples: &[
                &0x0000u16.to_le_bytes(), // nop
                &0x9508u16.to_le_bytes(), // ret
                &0x0c01u16.to_le_bytes(), // add R0,R1
                &0x2422u16.to_le_bytes(), // eor R2,R2
            ],
        },
        Probe {
            lang: "PowerPC:BE:32:default",
            addr: 0x10000,
            samples: &[
                &0x6000_0000u32.to_be_bytes(), // nop
                &0x4e80_0020u32.to_be_bytes(), // blr
                &0x7c64_2a14u32.to_be_bytes(), // add r3,r4,r5
                &0x3860_002au32.to_be_bytes(), // li r3,0x2a
            ],
        },
    ];

    let mut all_failures = Vec::new();
    for probe in probes {
        let isa = Arc::new(
            reg.load_language_with_config(probe.lang, None, true)
                .unwrap_or_else(|e| panic!("load {}: {e}", probe.lang)),
        );
        let ks = SleighAssembler::new(Arc::clone(&isa))
            .unwrap_or_else(|e| panic!("SleighAssembler {}: {e}", probe.lang));
        let ctx = isa.default_context();
        let ram = isa.info().default_space;

        for &sample in probe.samples {
            let dec = isa
                .decode(Address::new(ram, probe.addr), sample, ctx)
                .unwrap_or_else(|e| panic!("decode {} {sample:02x?}: {e}", probe.lang));
            let text = dec.display_text();
            match ks.assemble_one(probe.addr, ctx, &text) {
                Ok(reencoded) => {
                    let redec = isa
                        .decode(Address::new(ram, probe.addr), &reencoded, ctx)
                        .unwrap_or_else(|e| {
                            panic!("redecode {} `{text}` ({reencoded:02x?}): {e}", probe.lang)
                        });
                    assert_eq!(
                        redec.mnemonic.to_ascii_lowercase(),
                        dec.mnemonic.to_ascii_lowercase(),
                        "{}: mnemonic mismatch on `{text}`",
                        probe.lang
                    );
                    assert_eq!(
                        usize::from(redec.len),
                        reencoded.len(),
                        "{}: len mismatch on `{text}`",
                        probe.lang
                    );
                }
                Err(e) => {
                    all_failures.push(format!("{} `{text}` (from {sample:02x?}): {e}", probe.lang));
                }
            }
        }
    }
    assert!(
        all_failures.is_empty(),
        "SleighAssembler failures ({}):\n{}",
        all_failures.len(),
        all_failures.join("\n")
    );

    // Also test Tier-2 MIPS label branch + delay-slot via unified `Assembler` facade.
    let mips = Arc::new(
        reg.load_language_with_config("MIPS:BE:32:default", None, true)
            .expect("mips"),
    );
    let mips_asm = Assembler::with_isa(mips).expect("mips asm");
    let prog = mips_asm
        .assemble(0x400000, "loop: addiu v0, v0, 1; bne v0, a0, loop; nop")
        .expect("mips loop");
    assert_eq!(prog.bytes.len(), 12);
    assert_eq!(prog.statement_count, 3);
}

#[test]
fn w13_audit_regressions_frontend_encoders_and_disasm() {
    // B1: UTF-8 preservation in `.ascii` / `.asciz` (must not Latin-1 expand).
    let utf8 = MiniAssembler::assemble(ArchId::X86_64, 0x1000, ".ascii \"é\"").expect("utf8");
    assert_eq!(utf8, "é".as_bytes());

    // B2: `#` comment vs AArch64 `lsl #shift` and `svc # 5` / `brk # 1`.
    let movz_lsl =
        MiniAssembler::assemble(ArchId::Aarch64, 0x1000, "movz x0, #1, lsl #16").expect("movz lsl");
    assert_eq!(
        movz_lsl,
        MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "movz x0, #1, lsl #16")
            .expect("movz one")
    );
    let svc5 = MiniAssembler::assemble(ArchId::Aarch64, 0x1000, "svc # 5").expect("svc # 5");
    let svc0 = MiniAssembler::assemble(ArchId::Aarch64, 0x1000, "svc #0").expect("svc #0");
    assert_ne!(svc5, svc0);
    let brk1 = MiniAssembler::assemble(ArchId::Aarch64, 0x1000, "brk # 1").expect("brk # 1");
    let brk0 = MiniAssembler::assemble(ArchId::Aarch64, 0x1000, "brk #0").expect("brk #0");
    assert_ne!(brk1, brk0);

    // B3: ARM & Thumb `lsr`/`asr` `#0` encodes MOV/MOVS (not shift-by-32) and `#32` encodes imm5=0.
    let arm_lsr0 =
        MiniAssembler::assemble_one(ArchId::Arm, 0x1000, "lsr r0, r1, #0").expect("arm lsr #0");
    assert_eq!(arm_lsr0, 0xe1a0_0001u32.to_le_bytes());
    let arm_lsr32 =
        MiniAssembler::assemble_one(ArchId::Arm, 0x1000, "lsr r0, r1, #32").expect("arm lsr #32");
    assert_eq!(arm_lsr32, 0xe1a0_0021u32.to_le_bytes());
    let th_asr0 =
        MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "asr r0, r1, #0").expect("thumb asr #0");
    assert_eq!(th_asr0, 0x0008u16.to_le_bytes());
    let th_asr32 = MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "asr r0, r1, #32")
        .expect("thumb asr #32");
    assert_eq!(th_asr32, 0x1008u16.to_le_bytes());

    // B4: Thumb `movs`/`adds`/`subs` flag discipline and `rsbs r0, r1, #0`.
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "movs r0, r1").expect("movs low"),
        0x0008u16.to_le_bytes()
    );
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "movs r0, #0x1234").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "adds r8, r8, r1").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "adds sp, sp, #16").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "rsbs r0, r0, r1").is_err());
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "rsbs r0, r1, #0").expect("rsbs #0"),
        0x4248u16.to_le_bytes()
    );

    // B5 & B6: x86 `cmov` width checks and `push`/`pop`/`jmp`/`call` mem size validation.
    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "cmove rax, ebx").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "cmove eax, ah").is_err());
    assert!(
        MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "cmove rax, byte ptr [rdi]").is_err()
    );
    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "push byte ptr [rax]").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "push dword ptr [rax]").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::X86, 0x1000, "push qword ptr [eax]").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "pop byte ptr [rax]").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "jmp byte ptr [rax]").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "call word ptr [rax]").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::X86_64, 0x1000, "push qword ptr [rax]").is_ok());

    // B7: AArch64 `ldr`/`str` must not truncate `>= 2^64` i128 offsets to u64.
    assert!(
        MiniAssembler::assemble_one(
            ArchId::Aarch64,
            0x1000,
            "ldrb w0, [x1, #0x10000000000000000]"
        )
        .is_err()
    );

    // B8: Deep unary/bracket recursion returns error instead of stack-overflowing.
    let deep_unary = format!(".byte {}1", "-".repeat(10_000));
    assert!(MiniAssembler::assemble(ArchId::X86_64, 0x1000, &deep_unary).is_err());
    let deep_brackets = format!("mov x0, {}{}", "[0,".repeat(2_000), "]".repeat(2_000));
    assert!(MiniAssembler::assemble(ArchId::Aarch64, 0x1000, &deep_brackets).is_err());

    // M1: SymResolver does not hijack architectural registers, and DOES resolve inside `[...]`.
    let asm = Assembler::new(ArchId::X86_64);
    let r_reg = asm
        .assemble_with_resolver(0x1000, "add al, bl", &|name| (name == "bl").then_some(0x99))
        .expect("reg not hijacked");
    assert_eq!(r_reg.bytes, vec![0x00, 0xd8]);
    let r_mem = asm
        .assemble_with_resolver(0x1000, "mov rax, [ext_addr]", &|name| {
            (name == "ext_addr").then_some(0x1234)
        })
        .expect("ext_sym inside brackets");
    assert_eq!(
        r_mem.bytes,
        vec![0x48, 0x8b, 0x04, 0x25, 0x34, 0x12, 0x00, 0x00]
    );

    // M2: Char literals with `;`, `"`, `#`, plus `~(1)` and `#(4)` expressions.
    let chars =
        MiniAssembler::assemble(ArchId::X86_64, 0x1000, ".byte ';', '\"', '#'").expect("chars");
    assert_eq!(chars, vec![b';', b'"', b'#']);
    assert_eq!(
        MiniAssembler::assemble(ArchId::X86_64, 0x1000, "mov eax, ~(1)").expect("tilde expr"),
        vec![0xb8, 0xfe, 0xff, 0xff, 0xff]
    );
    assert_eq!(
        MiniAssembler::assemble(ArchId::Aarch64, 0x1000, "add x0, x1, #(4)").expect("hash paren"),
        MiniAssembler::assemble_one(ArchId::Aarch64, 0x1000, "add x0, x1, #4").expect("add #4")
    );

    // M3: Cumulative OOM guard & strict backwards `.org` rejection.
    assert!(
        MiniAssembler::assemble(ArchId::X86_64, 0x1000, ".zero 10485760; .zero 10485760").is_err()
    );
    assert!(MiniAssembler::assemble(ArchId::X86_64, 0x1000, "nop; .org 0xff0").is_err());

    // M4: x86 overflow-safe disp parsing & unsigned u32 values in 32-bit mode.
    assert!(
        MiniAssembler::assemble_one(
            ArchId::X86_64,
            0x1000,
            "mov rax, [rax + 0x7fffffffffffffffffffffffffffffff + 1]"
        )
        .is_err()
    );
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::X86, 0x1000, "mov eax, [0x80001000]")
            .expect("ia32 high disp"),
        vec![0x8b, 0x05, 0x00, 0x10, 0x00, 0x80]
    );
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::X86, 0x1000, "push 0x80000000").expect("ia32 push u32"),
        vec![0x68, 0x00, 0x00, 0x00, 0x80]
    );

    // M5: Thumb-2 undefined `str [pc]` and single-high-reg `push {r8}` T3 encoding.
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "str r0, [pc, #4]").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "push {sp}").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "push {pc}").is_err());
    assert!(MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "pop {sp}").is_err());
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "push {r8}").expect("push r8 T3"),
        vec![0x4d, 0xf8, 0x04, 0x8d]
    );
    assert_eq!(
        MiniAssembler::assemble_one(ArchId::Thumb, 0x1000, "pop {r8}").expect("pop r8 T3"),
        vec![0x5d, 0xf8, 0x04, 0x8b]
    );

    // M6 & B9 & M7 & M8: real-ISA checks when Ghidra SLA dir is available.
    if let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") {
        let mut x64_dis =
            Disassembler::from_sleigh_dir("x86_64", Path::new(&sla_dir), None).expect("x64 dis");
        // M6: setting THUMB mode on x86_64 must error instead of succeeding silently.
        assert!(x64_dis.set_mode(DisasmMode::THUMB).is_err());
        assert_eq!(x64_dis.mode(), DisasmMode::DEFAULT);

        // M7: `mov eax, ebx` writes enclosing `RAX`, so `EAX` must be marked Write and `RAX` explicit.
        let det_opts = DisasmOptions {
            detail: true,
            ..DisasmOptions::default()
        };
        let mov32 = x64_dis
            .disasm_one(0x1000, &[0x89, 0xd8], &det_opts)
            .expect("mov eax, ebx");
        let d_mov = mov32.detail.as_ref().expect("detail");
        assert!(
            d_mov
                .regs_write
                .iter()
                .any(|r| r.eq_ignore_ascii_case("eax") || r.eq_ignore_ascii_case("rax")),
            "expected explicit write reg, got write={:?} implicit={:?}",
            d_mov.regs_write,
            d_mov.implicit_regs_write
        );
        assert_eq!(
            d_mov.operands.first(),
            Some(&DisasmOperand::Reg {
                name: "EAX".to_string(),
                size: 4,
                access: OperandAccess::Write,
            })
        );

        // B9: AT&T formatter preserves `xmmword ptr [...]` and doesn't emit `shlb` for `shl [rdi], cl`.
        let att_opts = DisasmOptions {
            detail: true,
            syntax: DisasmSyntax::Att,
            ..DisasmOptions::default()
        };
        // `movdqa xmm0, xmmword ptr [rax + 0x10]` = 66 0f 6f 40 10
        let xmm = x64_dis
            .disasm_one(0x1000, &[0x66, 0x0f, 0x6f, 0x40, 0x10], &att_opts)
            .expect("movdqa");
        assert!(
            xmm.op_str.contains("0x10(%rax)"),
            "expected valid AT&T mem for xmmword ptr, got `{}`",
            xmm.op_str
        );
        // `shl qword ptr [rdi], cl` = 48 d3 27
        let shl_cl = x64_dis
            .disasm_one(0x1000, &[0x48, 0xd3, 0x27], &att_opts)
            .expect("shl [rdi], cl");
        assert_eq!(shl_cl.mnemonic, "shlq");

        // M6: `skip_data` on 4-byte aligned AArch64 formats `.word 0x<u32>` (not 4 comma-separated bytes).
        let a64_dis =
            Disassembler::from_sleigh_dir("aarch64", Path::new(&sla_dir), None).expect("a64 dis");
        let skip_opts = DisasmOptions {
            skip_data: true,
            ..DisasmOptions::default()
        };
        let bad_word = a64_dis
            .disasm_one(0x1000, &[0xff, 0xff, 0xff, 0xff], &skip_opts)
            .expect("skip_data a64");
        assert_eq!(bad_word.mnemonic, ".word");
        assert_eq!(bad_word.op_str, "0xffffffff");
    }
}
