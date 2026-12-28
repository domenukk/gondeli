//! [`Decoder`]-verified round-trip checking for [`super::MiniAssembler`] and [`super::Assembler`].

use gndli_core::{Address, ArchId};

use crate::backend::Decoder;
use crate::context::ContextState;
use crate::error::SleighError;

use super::asm_err;

/// Decodes `encoded` sequentially with `decoder` and checks error-free decoding, exact
/// consumed length (zero trailing bytes, zero delay-slot spillover), and canonical
/// mnemonic agreement with the requested statement `stmt`.
pub(super) fn verify_encoded_stmt(
    decoder: &dyn Decoder,
    arch: ArchId,
    pc: u64,
    ctx: &mut ContextState,
    stmt: &str,
    encoded: &[u8],
) -> Result<(), SleighError> {
    let req_mnem = match stmt.find(char::is_whitespace) {
        Some(idx) => &stmt[..idx],
        None => stmt,
    }
    .to_ascii_lowercase();
    let space = decoder.isa_info().default_space;
    let allow_multi =
        matches!(req_mnem.as_str(), "mov" | "li") && !matches!(arch, ArchId::X86 | ArchId::X86_64);
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < encoded.len() {
        let cur_addr = Address::new(space, pc.wrapping_add(pos as u64));
        let dec = decoder
            .decode(cur_addr, &encoded[pos..], *ctx)
            .map_err(|err| {
                asm_err(format!(
                    "round-trip decode failed for `{stmt}` at {cur_addr}: {err}"
                ))
            })?;
        let step = usize::from(dec.len);
        if step == 0 || dec.delay_slot_bytes != 0 || pos + step > encoded.len() {
            return Err(asm_err(format!(
                "round-trip length mismatch for `{stmt}`: decoded {} (+{}) of {} remaining byte(s)",
                dec.len,
                dec.delay_slot_bytes,
                encoded.len() - pos
            )));
        }
        if dec.mnemonic.is_empty() {
            return Err(asm_err(
                "assemble_verified requires a decoder with display mnemonics (not exec_only)",
            ));
        }
        let got = dec.mnemonic.to_ascii_lowercase();
        if !mnemonic_matches(arch, &req_mnem, stmt, &got) {
            return Err(asm_err(format!(
                "round-trip mnemonic mismatch for `{stmt}`: expected `{req_mnem}`, decoded `{}`",
                dec.mnemonic
            )));
        }
        *ctx = dec.next_context;
        pos += step;
        count += 1;
    }
    if count == 0 || (!allow_multi && count != 1) {
        return Err(asm_err(format!(
            "round-trip instruction count mismatch for `{stmt}`: decoded {count} instruction(s)"
        )));
    }
    Ok(())
}

fn mnemonic_matches(arch: ArchId, req: &str, stmt: &str, got: &str) -> bool {
    if req == got {
        return true;
    }
    match (arch, req) {
        (ArchId::X86 | ArchId::X86_64, "retn") => got == "ret",
        (ArchId::X86 | ArchId::X86_64, "trap") => got == "int3",
        (ArchId::X86 | ArchId::X86_64, "int") => {
            got == "int3"
                && stmt
                    .split_whitespace()
                    .nth(1)
                    .is_some_and(|v| v == "3" || v == "0x3")
        }
        (ArchId::X86 | ArchId::X86_64, "je") => got == "jz",
        (ArchId::X86 | ArchId::X86_64, "jne") => got == "jnz",
        (ArchId::X86 | ArchId::X86_64, "jb" | "jnae") => got == "jc",
        (ArchId::X86 | ArchId::X86_64, "jae" | "jnb") => got == "jnc",
        (ArchId::X86 | ArchId::X86_64, "jna") => got == "jbe",
        (ArchId::X86 | ArchId::X86_64, "jnbe") => got == "ja",
        (ArchId::X86 | ArchId::X86_64, "jpe") => got == "jp",
        (ArchId::X86 | ArchId::X86_64, "jpo") => got == "jnp",
        (ArchId::X86 | ArchId::X86_64, "jnge") => got == "jl",
        (ArchId::X86 | ArchId::X86_64, "jnl") => got == "jge",
        (ArchId::X86 | ArchId::X86_64, "jng") => got == "jle",
        (ArchId::X86 | ArchId::X86_64, "jnle") => got == "jg",
        (ArchId::X86 | ArchId::X86_64, "sal") => got == "shl",
        (ArchId::X86 | ArchId::X86_64, "cmove") => got == "cmovz",
        (ArchId::X86 | ArchId::X86_64, "cmovne") => got == "cmovnz",
        (ArchId::X86 | ArchId::X86_64, "cmovb" | "cmovnae") => got == "cmovc",
        (ArchId::X86 | ArchId::X86_64, "cmovae" | "cmovnb") => got == "cmovnc",
        (ArchId::X86 | ArchId::X86_64, "cmovna") => got == "cmovbe",
        (ArchId::X86 | ArchId::X86_64, "cmovnbe") => got == "cmova",
        (ArchId::X86 | ArchId::X86_64, "cmovpe") => got == "cmovp",
        (ArchId::X86 | ArchId::X86_64, "cmovpo") => got == "cmovnp",
        (ArchId::X86 | ArchId::X86_64, "cmovnge") => got == "cmovl",
        (ArchId::X86 | ArchId::X86_64, "cmovnl") => got == "cmovge",
        (ArchId::X86 | ArchId::X86_64, "cmovng") => got == "cmovle",
        (ArchId::X86 | ArchId::X86_64, "cmovnle") => got == "cmovg",
        (ArchId::X86 | ArchId::X86_64, "sete") => got == "setz",
        (ArchId::X86 | ArchId::X86_64, "setne") => got == "setnz",
        (ArchId::X86 | ArchId::X86_64, "setb" | "setnae") => got == "setc",
        (ArchId::X86 | ArchId::X86_64, "setae" | "setnb") => got == "setnc",
        (ArchId::X86 | ArchId::X86_64, "rep") => {
            got.starts_with("movs") || got.starts_with("stos") || got.starts_with("rep")
        }
        (ArchId::Aarch64, "trap") => got == "brk",
        (ArchId::Aarch64, "jmp") => got == "b",
        (ArchId::Aarch64, "call") => got == "bl",
        (ArchId::Aarch64, "mov") => matches!(got, "movz" | "movn" | "movk" | "orr" | "add"),
        (ArchId::Aarch64, "movz") => got == "mov",
        (ArchId::Aarch64, "movn") => matches!(got, "mov" | "mvn"),
        (ArchId::Aarch64, "mvn") => matches!(got, "orn" | "mvn"),
        (ArchId::Aarch64, "add") => got == "mov",
        (ArchId::Aarch64, "sub") => got == "neg",
        (ArchId::Aarch64, "orr") => got == "mov",
        (ArchId::Aarch64, "lsl" | "lsr") => matches!(got, "ubfm" | "lslv" | "lsrv" | "lsl" | "lsr"),
        (ArchId::Aarch64, "asr") => matches!(got, "sbfm" | "asrv" | "asr"),
        (ArchId::Aarch64, "b.hs") => got == "b.cs",
        (ArchId::Aarch64, "b.lo") => got == "b.cc",
        (ArchId::Arm | ArchId::Thumb, "ret") => got == "bx",
        (ArchId::Arm | ArchId::Thumb, "trap") => got == "bkpt",
        (ArchId::Arm | ArchId::Thumb, "jmp" | "b") => matches!(got, "b" | "b.w"),
        (ArchId::Arm | ArchId::Thumb, "call") => got == "bl",
        (ArchId::Arm | ArchId::Thumb, "svc" | "swi") => matches!(got, "svc" | "swi"),
        (ArchId::Arm | ArchId::Thumb, "mov" | "movs") => {
            matches!(got, "mov" | "movw" | "movt" | "movs" | "cpy")
        }
        (ArchId::Arm | ArchId::Thumb, "add" | "adds") => matches!(got, "add" | "adds" | "adr"),
        (ArchId::Arm | ArchId::Thumb, "sub" | "subs") => matches!(got, "sub" | "subs" | "adr"),
        (ArchId::Arm | ArchId::Thumb, "neg" | "negs" | "rsbs") => {
            matches!(got, "neg" | "negs" | "rsbs" | "rsb")
        }
        (ArchId::Arm | ArchId::Thumb, "push") => matches!(got, "push" | "push.w" | "stmdb"),
        (ArchId::Arm | ArchId::Thumb, "pop") => matches!(got, "pop" | "pop.w" | "ldmia"),
        (ArchId::Arm | ArchId::Thumb, "ldr") => matches!(got, "ldr" | "ldr.w"),
        (ArchId::Arm | ArchId::Thumb, "str") => matches!(got, "str" | "str.w"),
        (ArchId::Arm | ArchId::Thumb, "lsl" | "lsr" | "asr") => {
            matches!(
                got,
                "mov" | "movs" | "lsl" | "lsr" | "asr" | "lsls" | "lsrs" | "asrs"
            )
        }
        (ArchId::Arm | ArchId::Thumb, "adr") => matches!(got, "adr" | "adr.w" | "add" | "sub"),
        (ArchId::Thumb, s) if s.starts_with('b') && s.len() == 3 => {
            got.starts_with(s) || (got == "b.w")
        }
        (ArchId::Riscv32 | ArchId::Riscv64, "trap") => got == "ebreak",
        (ArchId::Riscv32 | ArchId::Riscv64, "jmp") => got == "j",
        (ArchId::Riscv32 | ArchId::Riscv64, "call") => got == "jal",
        (ArchId::Riscv32 | ArchId::Riscv64, "jal") => got == "j",
        (ArchId::Riscv32 | ArchId::Riscv64, "jr" | "jalr") => matches!(got, "ret" | "jr" | "jalr"),
        (ArchId::Riscv32 | ArchId::Riscv64, "mov" | "li") => {
            matches!(got, "li" | "lui" | "addi" | "slli" | "mv" | "nop")
        }
        (ArchId::Riscv32 | ArchId::Riscv64, "mv") => matches!(got, "addi" | "nop"),
        (ArchId::Riscv32 | ArchId::Riscv64, "addi") => matches!(got, "li" | "mv" | "nop"),
        (ArchId::Riscv32 | ArchId::Riscv64, "xori" | "not") => matches!(got, "not" | "xori"),
        (ArchId::Riscv32 | ArchId::Riscv64, "sub" | "neg") => matches!(got, "neg" | "sub"),
        (ArchId::Riscv32 | ArchId::Riscv64, "beqz") => matches!(got, "beq" | "beqz"),
        (ArchId::Riscv32 | ArchId::Riscv64, "bnez") => matches!(got, "bne" | "bnez"),
        (ArchId::Riscv32 | ArchId::Riscv64, "bltz") => matches!(got, "blt" | "bltz"),
        (ArchId::Riscv32 | ArchId::Riscv64, "bgez") => matches!(got, "bge" | "bgez"),
        (ArchId::Riscv32 | ArchId::Riscv64, "blez") => matches!(got, "bge" | "blez"),
        (ArchId::Riscv32 | ArchId::Riscv64, "bgtz") => matches!(got, "blt" | "bgtz"),
        (ArchId::Riscv32 | ArchId::Riscv64, "bgt") => got == "blt",
        (ArchId::Riscv32 | ArchId::Riscv64, "ble") => got == "bge",
        (ArchId::Riscv32 | ArchId::Riscv64, "bgtu") => got == "bltu",
        (ArchId::Riscv32 | ArchId::Riscv64, "bleu") => got == "bgeu",
        _ => false,
    }
}
