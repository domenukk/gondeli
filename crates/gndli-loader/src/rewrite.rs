// SPDX-License-Identifier: MIT OR Apache-2.0
//! Trampoline binary rewriting engine for ELF64 `x86_64` and `AArch64` binaries.
//!
//! Allocates a fresh page-aligned `PT_LOAD` (`PF_R | PF_X`) trampoline cave via
//! [`append_elf_load_segment`] (preserving `W^X` isolation from the relocated read-only PHT),
//! emits an architectural detour at each hook site (`jmp rel32` + `NOP` padding on `x86_64`, or
//! `ldr x16, #8; br x16; .quad target` on `AArch64`), executes the optional instrumentation stub
//! followed by the displaced prologue bytes, and jumps back to `target_va + displaced_len`.
//!
//! On host targets (`#[cfg(not(target_arch = "wasm32"))]`), [`rewrite_elf_file`] commits the
//! rewritten ELF crash-safely through [`patch_export_verified`] with atomic sibling-temp rename,
//! span readback verification, SHA-256 + BLAKE3 verification, and `& 0o0777` permission masking.

use std::collections::BTreeSet;

use gndli_core::{Endianness, align_up_saturating};
use object::elf::{EM_AARCH64, EM_X86_64, PF_R, PF_X, PT_LOAD};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::patch::{PatchOp, apply_patches_bytes};
use crate::patch_ext::append_elf_load_segment;
use crate::patch_fmt::{parse_elf_phdr_table, read_u16_end, read_u32_end, read_u64_end};
use crate::recipe::BinaryFormat;

#[cfg(not(target_arch = "wasm32"))]
use crate::patch::{
    MAX_PATCH_FILE_BYTES, PatchExportOptions, PatchMode, PatchResult, ReadbackReport,
    patch_export_verified,
};

/// Minimum ELF64 header length in bytes.
const ELF64_HDR_LEN: usize = 64;
/// Offset of `e_machine` in an ELF header.
const ELF_E_MACHINE_OFF: usize = 18;
/// Offset of `p_flags` inside an ELF64 program header.
const ELF64_PHDR_FLAGS_OFF: usize = 4;
/// Offset of `p_offset` inside an ELF64 program header.
const ELF64_PHDR_OFFSET_OFF: usize = 8;
/// Offset of `p_vaddr` inside an ELF64 program header.
const ELF64_PHDR_VADDR_OFF: usize = 16;
/// Offset of `p_filesz` inside an ELF64 program header.
const ELF64_PHDR_FILESZ_OFF: usize = 32;

/// Default page alignment for appended `PT_LOAD` (`R-X`) trampoline caves (4 KiB).
pub const DEFAULT_REWRITE_PAGE_ALIGN: u64 = 0x1000;
/// Alignment between consecutive trampolines inside the trampoline cave (16 bytes).
const TRAMPOLINE_ENTRY_ALIGN: usize = 16;
/// Maximum number of hooks allowed in a single rewrite pass.
const MAX_REWRITE_HOOKS: usize = 4_096;
/// Maximum custom machine-code hook payload size in bytes (64 KiB).
const MAX_CUSTOM_STUB_BYTES: usize = 64 * 1024;
/// Minimum displaced byte count required for an `x86_64` `jmp rel32` detour.
pub const X86_64_MIN_DETOUR_LEN: usize = 5;
/// Minimum displaced byte count required for an `AArch64` `ldr x16, #8; br x16; .quad` detour.
pub const AARCH64_MIN_DETOUR_LEN: usize = 16;
/// `AArch64` fixed instruction width in bytes.
const AARCH64_INSN_BYTES: usize = 4;
/// `x86_64` `NOP` opcode (`0x90`).
const X86_NOP: u8 = 0x90;
/// `x86_64` `JMP rel32` opcode (`0xe9`).
const X86_JMP_REL32: u8 = 0xe9;
/// `AArch64` `NOP` instruction (`0xd503_201f`).
const AARCH64_NOP: u32 = 0xd503_201f;
/// `AArch64` `ldr x16, #8` instruction (literal 8 bytes after PC).
const AARCH64_LDR_X16_8: u32 = 0x5800_0050;
/// `AArch64` `br x16` instruction.
const AARCH64_BR_X16: u32 = 0xd61f_0200;
/// `AArch64` `brk #1` (stack-canary mismatch trap).
const AARCH64_BRK_CANARY: u32 = 0xd420_0020;
/// `AArch64` `brk #2` (return-address guard violation trap).
const AARCH64_BRK_RETGUARD: u32 = 0xd420_0040;
/// `AArch64` `stp x16, x17, [sp, #-16]!`.
const AARCH64_STP_X16_X17_PRE: u32 = 0xa9bf_47f0;
/// `AArch64` `ldp x16, x17, [sp], #16`.
const AARCH64_LDP_X16_X17_POST: u32 = 0xa8c1_47f0;
/// `AArch64` `cmp x16, x17` (`subs xzr, x16, x17`).
const AARCH64_CMP_X16_X17: u32 = 0xeb11_021f;
/// `AArch64` `cmp x30, x16` (`subs xzr, x30, x16`).
const AARCH64_CMP_X30_X16: u32 = 0xeb10_03df;
/// `AArch64` `b.eq +8` (skip 1 trap instruction).
const AARCH64_BEQ_PLUS_8: u32 = 0x5400_0040;
/// `AArch64` `b.hs +8` (skip 1 trap instruction if unsigned `>=`).
const AARCH64_BHS_PLUS_8: u32 = 0x5400_0042;
/// `AArch64` `b.lo +8` (skip 1 trap instruction if unsigned `<`).
const AARCH64_BLO_PLUS_8: u32 = 0x5400_0043;
/// `AArch64` `movz x16, #0, lsl #0` base opcode.
const AARCH64_MOVZ_X16: u32 = 0xd280_0010;
/// `AArch64` `movk x16, #0, lsl #0` base opcode.
const AARCH64_MOVK_X16: u32 = 0xf280_0010;
/// `AArch64` `str x16, [sp, #-16]!`.
const AARCH64_STR_X16_PRE: u32 = 0xf81f_0ff0;
/// `AArch64` `ldr x17, [sp], #16`.
const AARCH64_LDR_X17_POST: u32 = 0xf841_07f1;
/// `AArch64` shift-count field bit position in `MOVZ`/`MOVK` (`hw` at bits 22..21).
const AARCH64_MOV_HW_SHIFT: u32 = 21;
/// `AArch64` immediate field bit position in `MOVZ`/`MOVK` (`imm16` at bits 20..5).
const AARCH64_MOV_IMM_SHIFT: u32 = 5;
/// Bitmask for a 16-bit immediate slice.
const U16_MASK: u64 = 0xffff;
/// Bit-width of one `MOVZ`/`MOVK` chunk.
const MOV_CHUNK_BITS: u32 = 16;
/// Number of 16-bit chunks in a 64-bit register.
const U64_CHUNKS: u32 = 4;

/// Maximum sibling staging-temp collision attempts during [`rewrite_elf_file`].
#[cfg(not(target_arch = "wasm32"))]
const MAX_STAGE_ATTEMPTS: u32 = 256;

/// Target ELF64 architecture supported by the trampoline rewriter.
// PUBLIC-SDK: identifies rewritten ELF64 architecture for CLI/SDK callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewriteArch {
    /// Little-endian ELF64 `x86_64` (`EM_X86_64`).
    X86_64,
    /// Little-endian ELF64 `AArch64` (`EM_AARCH64`).
    Aarch64,
}

impl RewriteArch {
    /// Canonical lowercase architecture string (`"x86_64"` or `"aarch64"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
        }
    }

    /// Minimum number of displaced prologue bytes required for a detour patch.
    #[must_use]
    pub const fn min_detour_len(self) -> usize {
        match self {
            Self::X86_64 => X86_64_MIN_DETOUR_LEN,
            Self::Aarch64 => AARCH64_MIN_DETOUR_LEN,
        }
    }
}

/// Instrumentation stub emitted inside a trampoline ahead of the displaced prologue bytes.
// PUBLIC-SDK: selectable trampoline instrumentation payload for `gndli rewrite`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InstrumentationStub {
    /// Pure pass-through trampoline (displaced prologue + return jump only).
    #[default]
    None,
    /// Stack-canary integrity check: saves scratch registers, writes `canary_value` to a fresh
    /// stack slot, reads it back, traps (`ud2` / `brk #1`) on mismatch, and restores state.
    StackCanary {
        /// Expected 64-bit canary constant.
        canary_value: u64,
    },
    /// Return-address bounds guard: verifies the caller return address (`[rsp]` on `x86_64`,
    /// `x30` on `AArch64`) satisfies `allowed_low <= ret_addr < allowed_high`, trapping
    /// (`ud2` / `brk #2`) otherwise. Preserves GPRs and flags on `x86_64` and `x16`/`x17` on
    /// `AArch64`.
    ReturnAddressGuard {
        /// Inclusive lower bound of valid executable return addresses.
        allowed_low: u64,
        /// Exclusive upper bound of valid executable return addresses.
        allowed_high: u64,
    },
    /// Caller-supplied position-independent machine code bytes emitted verbatim before the
    /// displaced prologue (must be non-empty, `<= 64 KiB`, and 4-byte aligned on `AArch64`).
    CustomMachineCode {
        /// Raw machine-code bytes.
        bytes: Vec<u8>,
    },
}

/// One requested function-entry trampoline hook.
// PUBLIC-SDK: input specification for a single rewritten ELF64 site.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteHook {
    /// Virtual address of the instruction boundary to overwrite with a detour.
    pub target_va: u64,
    /// Exact byte length of complete, position-independent displaced prologue instructions
    /// (`>= 5` on `x86_64`; `>= 16` and multiple of 4 on `AArch64`).
    pub displaced_len: usize,
    /// Instrumentation stub executed before the displaced prologue.
    pub stub: InstrumentationStub,
}

/// Recorded placement of one installed trampoline hook.
// PUBLIC-SDK: per-hook entry in `RewriteReport`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledTrampoline {
    /// Hooked original virtual address.
    pub target_va: u64,
    /// File offset of the installed detour patch.
    pub target_file_offset: u64,
    /// Number of displaced original bytes overwritten at `target_va`.
    pub displaced_len: usize,
    /// Virtual address of the trampoline entry inside the new `PT_LOAD` cave.
    pub trampoline_va: u64,
    /// Virtual address where the trampoline jumps back (`target_va + displaced_len`).
    pub resume_va: u64,
    /// Byte length of the emitted trampoline stub + displaced prologue + jump back.
    pub trampoline_len: usize,
}

/// Deterministic summary returned by [`rewrite_elf_bytes`] and [`rewrite_elf_file`].
// PUBLIC-SDK: structured rewrite metadata for CLI JSON output and downstream tooling.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteReport {
    /// Detected ELF64 architecture.
    pub arch: RewriteArch,
    /// Virtual address of the appended `PT_LOAD` (`PF_R | PF_X`) trampoline cave.
    pub cave_vaddr: u64,
    /// File offset of the appended trampoline cave.
    pub cave_file_offset: u64,
    /// Byte length of the appended trampoline cave.
    pub cave_len: u64,
    /// Total byte length of the rewritten ELF64 image.
    pub output_len: u64,
    /// Installed trampolines in deterministic ascending `target_va` order.
    pub trampolines: Vec<InstalledTrampoline>,
}

/// Combined file-export report returned by [`rewrite_elf_file`].
// PUBLIC-SDK: pairs `RewriteReport` with `patch_export_verified` readback digests.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteFileReport {
    /// Trampoline layout summary.
    pub rewrite: RewriteReport,
    /// Atomic patch export metadata.
    pub patch: PatchResult,
    /// Post-rename readback verification report (SHA-256 + BLAKE3 + verified span count).
    pub readback: ReadbackReport,
}

struct ExecSegment {
    offset: u64,
    vaddr: u64,
    filesz: u64,
}

struct ResolvedHook<'a> {
    hook: &'a RewriteHook,
    file_offset: u64,
    displaced: Vec<u8>,
    cave_rel_offset: usize,
    trampoline_len: usize,
}

struct RewritePlan {
    grown_elf: Vec<u8>,
    patch_ops: Vec<PatchOp>,
    report: RewriteReport,
}

/// Rewrite an ELF64 `x86_64` or `AArch64` binary in memory, appending a `PT_LOAD` (`R-X`)
/// trampoline cave and patching every requested hook site.
// PUBLIC-SDK: `wasm32`-clean in-memory trampoline binary rewriter.
pub fn rewrite_elf_bytes(
    elf_bytes: &[u8],
    hooks: &[RewriteHook],
) -> Result<(Vec<u8>, RewriteReport), LoaderError> {
    let plan = plan_elf_rewrite(elf_bytes, hooks)?;
    let final_bytes = apply_patches_bytes(&plan.grown_elf, &plan.patch_ops)?;
    Ok((final_bytes, plan.report))
}

/// Rewrite an ELF64 `x86_64` or `AArch64` binary on disk, committing the final image atomically
/// through [`patch_export_verified`] with readback SHA-256 + BLAKE3 verification.
// PUBLIC-SDK: host-file trampoline binary rewriter consumed by `gndli rewrite`.
#[cfg(not(target_arch = "wasm32"))]
pub fn rewrite_elf_file(
    input_path: impl AsRef<std::path::Path>,
    out_path: impl AsRef<std::path::Path>,
    hooks: &[RewriteHook],
) -> Result<RewriteFileReport, LoaderError> {
    use std::io::{Read, Write};
    use std::sync::atomic::{AtomicU64, Ordering};

    static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

    let in_ref = input_path.as_ref();
    let out_ref = out_path.as_ref();
    let in_meta = std::fs::symlink_metadata(in_ref)?;
    if !in_meta.is_file() {
        return Err(LoaderError::Patch(format!(
            "rewrite input `{}` must be a regular file",
            in_ref.display()
        )));
    }
    if in_meta.len() > MAX_PATCH_FILE_BYTES {
        return Err(LoaderError::Patch(format!(
            "rewrite input size {:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}",
            in_meta.len()
        )));
    }
    let in_file = std::fs::File::open(in_ref)?;
    if !in_file.metadata()?.is_file() {
        return Err(LoaderError::Patch(format!(
            "rewrite input `{}` must be a regular file",
            in_ref.display()
        )));
    }
    let mut elf_bytes = Vec::with_capacity((in_meta.len() as usize).min(1024 * 1024));
    in_file
        .take(MAX_PATCH_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut elf_bytes)?;
    if (elf_bytes.len() as u64) > MAX_PATCH_FILE_BYTES {
        return Err(LoaderError::Patch(format!(
            "rewrite input exceeded limit {MAX_PATCH_FILE_BYTES:#x} during read"
        )));
    }
    let plan = plan_elf_rewrite(&elf_bytes, hooks)?;

    let parent = out_ref
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let pid = std::process::id();
    let mut stage_path = None;
    let mut stage_file = None;
    for _ in 0..MAX_STAGE_ATTEMPTS {
        let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".gndli-rewrite-stage-{pid}-{seq}.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(f) => {
                stage_path = Some(cand);
                stage_file = Some(f);
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(LoaderError::Io(err)),
        }
    }
    let (Some(stage_p), Some(mut file)) = (stage_path, stage_file) else {
        return Err(LoaderError::Patch(
            "exhausted staging temp-file names for ELF rewrite".to_string(),
        ));
    };
    struct StageGuard(std::path::PathBuf);
    impl Drop for StageGuard {
        fn drop(&mut self) {
            let _removed = std::fs::remove_file(&self.0);
        }
    }
    let _guard = StageGuard(stage_p.clone());

    file.write_all(&plan.grown_elf)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = in_meta.permissions().mode() & 0o0777;
        file.set_permissions(std::fs::Permissions::from_mode(mode))?;
    }
    file.sync_data()?;
    drop(file);

    let (patch, readback) = patch_export_verified(
        &stage_p,
        out_ref,
        &plan.patch_ops,
        PatchExportOptions {
            mode: PatchMode::InPlace,
            allow_symlink: false,
        },
    )?;
    Ok(RewriteFileReport {
        rewrite: plan.report,
        patch,
        readback,
    })
}

fn detect_elf64_arch(elf_bytes: &[u8]) -> Result<RewriteArch, LoaderError> {
    if elf_bytes.len() < ELF64_HDR_LEN {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: "input too small for ELF64 header".to_string(),
        });
    }
    let tbl = parse_elf_phdr_table(elf_bytes)?;
    if !tbl.is_64 {
        return Err(LoaderError::UnsupportedArch {
            reason: "trampoline rewriter supports ELF64 binaries only".to_string(),
        });
    }
    if tbl.endian != Endianness::Little {
        return Err(LoaderError::UnsupportedArch {
            reason: "trampoline rewriter supports little-endian ELF64 binaries only".to_string(),
        });
    }
    let machine = read_u16_end(elf_bytes, ELF_E_MACHINE_OFF, tbl.endian).ok_or_else(|| {
        LoaderError::Parse {
            format: BinaryFormat::Elf,
            reason: "truncated ELF64 e_machine".to_string(),
        }
    })?;
    match machine {
        EM_X86_64 => Ok(RewriteArch::X86_64),
        EM_AARCH64 => Ok(RewriteArch::Aarch64),
        other => Err(LoaderError::UnsupportedArch {
            reason: format!("unsupported ELF64 e_machine {other} (expected x86_64 or AArch64)"),
        }),
    }
}

fn collect_exec_segments(elf_bytes: &[u8]) -> Result<Vec<ExecSegment>, LoaderError> {
    let tbl = parse_elf_phdr_table(elf_bytes)?;
    let mut segs = Vec::new();
    for idx in 0..tbl.phnum {
        let base = tbl.phoff + idx * tbl.phentsize;
        let p_type = read_u32_end(elf_bytes, base, tbl.endian).unwrap_or(0);
        if p_type != PT_LOAD {
            continue;
        }
        let flags = read_u32_end(elf_bytes, base + ELF64_PHDR_FLAGS_OFF, tbl.endian).unwrap_or(0);
        if (flags & PF_X) == 0 {
            continue;
        }
        let offset = read_u64_end(elf_bytes, base + ELF64_PHDR_OFFSET_OFF, tbl.endian).unwrap_or(0);
        let vaddr = read_u64_end(elf_bytes, base + ELF64_PHDR_VADDR_OFF, tbl.endian).unwrap_or(0);
        let filesz = read_u64_end(elf_bytes, base + ELF64_PHDR_FILESZ_OFF, tbl.endian).unwrap_or(0);
        if filesz > 0 {
            segs.push(ExecSegment {
                offset,
                vaddr,
                filesz,
            });
        }
    }
    Ok(segs)
}

fn find_exec_file_offset(segs: &[ExecSegment], va: u64, len: u64) -> Option<u64> {
    let end_va = va.checked_add(len)?;
    for seg in segs {
        let seg_end = seg.vaddr.checked_add(seg.filesz)?;
        if va >= seg.vaddr && end_va <= seg_end {
            return seg.offset.checked_add(va - seg.vaddr);
        }
    }
    None
}

fn validate_hook(
    arch: RewriteArch,
    hook: &RewriteHook,
    displaced: &[u8],
) -> Result<(), LoaderError> {
    let min_len = arch.min_detour_len();
    if hook.displaced_len < min_len {
        return Err(LoaderError::Patch(format!(
            "hook at {:#x}: displaced_len {} is smaller than {} detour minimum ({min_len})",
            hook.target_va,
            hook.displaced_len,
            arch.as_str()
        )));
    }
    if arch == RewriteArch::Aarch64 {
        if !hook.target_va.is_multiple_of(AARCH64_INSN_BYTES as u64)
            || !hook.displaced_len.is_multiple_of(AARCH64_INSN_BYTES)
        {
            return Err(LoaderError::Patch(format!(
                "AArch64 hook at {:#x} (len {}) must be 4-byte aligned",
                hook.target_va, hook.displaced_len
            )));
        }
        for (idx, chunk) in displaced
            .as_chunks::<AARCH64_INSN_BYTES>()
            .0
            .iter()
            .enumerate()
        {
            let insn = u32::from_le_bytes(*chunk);
            if is_aarch64_pc_relative(insn) {
                return Err(LoaderError::Patch(format!(
                    "AArch64 hook at {:#x}: displaced instruction #{} ({insn:#010x}) is PC-relative and cannot be relocated verbatim",
                    hook.target_va, idx
                )));
            }
        }
    }
    match &hook.stub {
        InstrumentationStub::None | InstrumentationStub::StackCanary { .. } => Ok(()),
        InstrumentationStub::ReturnAddressGuard {
            allowed_low,
            allowed_high,
        } => {
            if allowed_low >= allowed_high {
                return Err(LoaderError::Patch(format!(
                    "hook at {:#x}: return-address guard requires allowed_low ({allowed_low:#x}) < allowed_high ({allowed_high:#x})",
                    hook.target_va
                )));
            }
            Ok(())
        }
        InstrumentationStub::CustomMachineCode { bytes } => {
            if bytes.is_empty() || bytes.len() > MAX_CUSTOM_STUB_BYTES {
                return Err(LoaderError::Patch(format!(
                    "hook at {:#x}: custom stub length {} outside 1..={MAX_CUSTOM_STUB_BYTES}",
                    hook.target_va,
                    bytes.len()
                )));
            }
            if arch == RewriteArch::Aarch64 && !bytes.len().is_multiple_of(AARCH64_INSN_BYTES) {
                return Err(LoaderError::Patch(format!(
                    "AArch64 custom stub at {:#x} must be a multiple of 4 bytes (got {})",
                    hook.target_va,
                    bytes.len()
                )));
            }
            Ok(())
        }
    }
}

fn is_aarch64_pc_relative(insn: u32) -> bool {
    let op_adr = (insn & 0x1f00_0000) == 0x1000_0000;
    let op_ldr_lit = (insn & 0x3b00_0000) == 0x1800_0000;
    let op_b_bl = (insn & 0x7c00_0000) == 0x1400_0000;
    let op_cb = (insn & 0x7e00_0000) == 0x3400_0000;
    let op_tb = (insn & 0x7e00_0000) == 0x3600_0000;
    let op_bcond = (insn & 0xff00_0010) == 0x5400_0000;
    op_adr || op_ldr_lit || op_b_bl || op_cb || op_tb || op_bcond
}

fn plan_elf_rewrite(elf_bytes: &[u8], hooks: &[RewriteHook]) -> Result<RewritePlan, LoaderError> {
    if hooks.is_empty() {
        return Err(LoaderError::Patch(
            "rewrite requires at least one hook".to_string(),
        ));
    }
    if hooks.len() > MAX_REWRITE_HOOKS {
        return Err(LoaderError::Patch(format!(
            "hook count {} exceeds maximum {MAX_REWRITE_HOOKS}",
            hooks.len()
        )));
    }
    let arch = detect_elf64_arch(elf_bytes)?;
    let exec_segs = collect_exec_segments(elf_bytes)?;

    let mut ordered: Vec<&RewriteHook> = hooks.iter().collect();
    ordered.sort_by_key(|h| h.target_va);

    let mut seen_vas = BTreeSet::new();
    let mut prev_end_va: Option<u64> = None;
    let mut resolved = Vec::with_capacity(ordered.len());
    let mut cave_cursor = 0usize;

    for hook in ordered {
        if !seen_vas.insert(hook.target_va) {
            return Err(LoaderError::Patch(format!(
                "duplicate rewrite hook at {:#x}",
                hook.target_va
            )));
        }
        if let Some(prev) = prev_end_va
            && hook.target_va < prev
        {
            return Err(LoaderError::Patch(format!(
                "overlapping rewrite hook at {:#x} (previous ended at {prev:#x})",
                hook.target_va
            )));
        }
        let disp_u64 = hook.displaced_len as u64;
        let end_va =
            hook.target_va
                .checked_add(disp_u64)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: "computing rewrite hook end address".to_string(),
                })?;
        prev_end_va = Some(end_va);
        let file_offset =
            find_exec_file_offset(&exec_segs, hook.target_va, disp_u64).ok_or_else(|| {
                LoaderError::Patch(format!(
                    "hook range [{:#x}, {end_va:#x}) is not inside a file-backed executable PT_LOAD segment",
                    hook.target_va
                ))
            })?;
        let fo_usize = usize::try_from(file_offset)
            .map_err(|_err| LoaderError::Patch("hook file offset exceeds usize".to_string()))?;
        let displaced = elf_bytes
            .get(fo_usize..fo_usize + hook.displaced_len)
            .ok_or_else(|| {
                LoaderError::Patch(format!(
                    "hook range at file offset {file_offset:#x} extends past EOF"
                ))
            })?
            .to_vec();
        validate_hook(arch, hook, &displaced)?;

        cave_cursor =
            align_up_saturating(cave_cursor as u64, TRAMPOLINE_ENTRY_ALIGN as u64) as usize;
        let probe = emit_trampoline(arch, &hook.stub, &displaced, 0, 0)?;
        let trampoline_len = probe.len();
        resolved.push(ResolvedHook {
            hook,
            file_offset,
            displaced,
            cave_rel_offset: cave_cursor,
            trampoline_len,
        });
        cave_cursor = cave_cursor.saturating_add(trampoline_len);
    }

    let cave_len = cave_cursor.max(TRAMPOLINE_ENTRY_ALIGN);
    let placeholder = match arch {
        RewriteArch::X86_64 => vec![X86_NOP; cave_len],
        RewriteArch::Aarch64 => {
            let mut buf = Vec::with_capacity(cave_len);
            while buf.len() + AARCH64_INSN_BYTES <= cave_len {
                buf.extend_from_slice(&AARCH64_NOP.to_le_bytes());
            }
            buf.resize(cave_len, 0);
            buf
        }
    };
    let (grown_elf, reloc) = append_elf_load_segment(
        elf_bytes,
        &placeholder,
        PF_R | PF_X,
        DEFAULT_REWRITE_PAGE_ALIGN,
    )?;
    let cave_vaddr = reloc.payload_vaddr.ok_or_else(|| {
        LoaderError::Patch(
            "append_elf_load_segment did not assign cave virtual address".to_string(),
        )
    })?;
    let cave_file_offset = reloc.payload_file_offset.ok_or_else(|| {
        LoaderError::Patch("append_elf_load_segment did not assign cave file offset".to_string())
    })?;

    let mut cave_bytes = placeholder;
    let mut patch_ops = Vec::with_capacity(resolved.len() + 1);
    let mut trampolines = Vec::with_capacity(resolved.len());

    for item in resolved {
        let trampoline_va = cave_vaddr
            .checked_add(item.cave_rel_offset as u64)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing trampoline virtual address".to_string(),
            })?;
        let resume_va = item.hook.target_va + item.hook.displaced_len as u64;
        let tramp = emit_trampoline(
            arch,
            &item.hook.stub,
            &item.displaced,
            trampoline_va,
            resume_va,
        )?;
        if tramp.len() != item.trampoline_len {
            return Err(LoaderError::Patch(
                "internal error: trampoline length changed between sizing and emission".to_string(),
            ));
        }
        cave_bytes[item.cave_rel_offset..item.cave_rel_offset + tramp.len()]
            .copy_from_slice(&tramp);

        let detour = emit_detour(
            arch,
            item.hook.target_va,
            trampoline_va,
            item.hook.displaced_len,
        )?;
        patch_ops.push(PatchOp {
            offset: item.file_offset,
            bytes: detour,
        });
        trampolines.push(InstalledTrampoline {
            target_va: item.hook.target_va,
            target_file_offset: item.file_offset,
            displaced_len: item.hook.displaced_len,
            trampoline_va,
            resume_va,
            trampoline_len: tramp.len(),
        });
    }
    patch_ops.push(PatchOp {
        offset: cave_file_offset,
        bytes: cave_bytes,
    });
    let output_len = grown_elf.len() as u64;
    Ok(RewritePlan {
        grown_elf,
        patch_ops,
        report: RewriteReport {
            arch,
            cave_vaddr,
            cave_file_offset,
            cave_len: cave_len as u64,
            output_len,
            trampolines,
        },
    })
}

fn emit_detour(
    arch: RewriteArch,
    from_va: u64,
    to_va: u64,
    slot_len: usize,
) -> Result<Vec<u8>, LoaderError> {
    match arch {
        RewriteArch::X86_64 => {
            let mut out = emit_x86_jmp_rel32(from_va, to_va)?;
            out.resize(slot_len, X86_NOP);
            Ok(out)
        }
        RewriteArch::Aarch64 => {
            let mut out = emit_a64_abs_branch(to_va);
            while out.len() + AARCH64_INSN_BYTES <= slot_len {
                out.extend_from_slice(&AARCH64_NOP.to_le_bytes());
            }
            Ok(out)
        }
    }
}

fn emit_x86_jmp_rel32(from_va: u64, to_va: u64) -> Result<Vec<u8>, LoaderError> {
    let next_va = from_va
        .checked_add(X86_64_MIN_DETOUR_LEN as u64)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing x86_64 jmp rel32 next IP".to_string(),
        })?;
    let delta = (to_va as i128) - (next_va as i128);
    let rel = i32::try_from(delta).map_err(|_err| {
        LoaderError::Patch(format!(
            "x86_64 trampoline jump from {from_va:#x} to {to_va:#x} exceeds rel32 range"
        ))
    })?;
    let mut out = Vec::with_capacity(X86_64_MIN_DETOUR_LEN);
    out.push(X86_JMP_REL32);
    out.extend_from_slice(&rel.to_le_bytes());
    Ok(out)
}

fn emit_a64_abs_branch(target_va: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(AARCH64_MIN_DETOUR_LEN);
    out.extend_from_slice(&AARCH64_LDR_X16_8.to_le_bytes());
    out.extend_from_slice(&AARCH64_BR_X16.to_le_bytes());
    out.extend_from_slice(&target_va.to_le_bytes());
    out
}

fn emit_a64_mov_imm64(out: &mut Vec<u8>, base_movz: u32, base_movk: u32, val: u64) {
    for hw in 0..U64_CHUNKS {
        let imm = ((val >> (hw * MOV_CHUNK_BITS)) & U16_MASK) as u32;
        let base = if hw == 0 { base_movz } else { base_movk };
        let insn = base | (hw << AARCH64_MOV_HW_SHIFT) | (imm << AARCH64_MOV_IMM_SHIFT);
        out.extend_from_slice(&insn.to_le_bytes());
    }
}

fn emit_stub(arch: RewriteArch, stub: &InstrumentationStub, out: &mut Vec<u8>) {
    match (arch, stub) {
        (_, InstrumentationStub::None) => {}
        (_, InstrumentationStub::CustomMachineCode { bytes }) => {
            out.extend_from_slice(bytes);
        }
        (RewriteArch::X86_64, InstrumentationStub::StackCanary { canary_value }) => {
            // pushfq; push rax; push rcx; movabs rax, canary; push rax; pop rcx;
            // cmp rax, rcx; je +2; ud2; pop rcx; pop rax; popfq
            out.extend_from_slice(&[0x9c, 0x50, 0x51, 0x48, 0xb8]);
            out.extend_from_slice(&canary_value.to_le_bytes());
            out.extend_from_slice(&[
                0x50, 0x59, 0x48, 0x39, 0xc8, 0x74, 0x02, 0x0f, 0x0b, 0x59, 0x58, 0x9d,
            ]);
        }
        (RewriteArch::Aarch64, InstrumentationStub::StackCanary { canary_value }) => {
            out.extend_from_slice(&AARCH64_STP_X16_X17_PRE.to_le_bytes());
            emit_a64_mov_imm64(out, AARCH64_MOVZ_X16, AARCH64_MOVK_X16, *canary_value);
            out.extend_from_slice(&AARCH64_STR_X16_PRE.to_le_bytes());
            out.extend_from_slice(&AARCH64_LDR_X17_POST.to_le_bytes());
            out.extend_from_slice(&AARCH64_CMP_X16_X17.to_le_bytes());
            out.extend_from_slice(&AARCH64_BEQ_PLUS_8.to_le_bytes());
            out.extend_from_slice(&AARCH64_BRK_CANARY.to_le_bytes());
            out.extend_from_slice(&AARCH64_LDP_X16_X17_POST.to_le_bytes());
        }
        (
            RewriteArch::X86_64,
            InstrumentationStub::ReturnAddressGuard {
                allowed_low,
                allowed_high,
            },
        ) => {
            // pushfq; push rax; push rcx; mov rax, [rsp+24];
            // movabs rcx, low; cmp rax, rcx; jae +2; ud2;
            // movabs rcx, high; cmp rax, rcx; jb +2; ud2;
            // pop rcx; pop rax; popfq
            out.extend_from_slice(&[0x9c, 0x50, 0x51, 0x48, 0x8b, 0x44, 0x24, 0x18, 0x48, 0xb9]);
            out.extend_from_slice(&allowed_low.to_le_bytes());
            out.extend_from_slice(&[0x48, 0x39, 0xc8, 0x73, 0x02, 0x0f, 0x0b, 0x48, 0xb9]);
            out.extend_from_slice(&allowed_high.to_le_bytes());
            out.extend_from_slice(&[0x48, 0x39, 0xc8, 0x72, 0x02, 0x0f, 0x0b, 0x59, 0x58, 0x9d]);
        }
        (
            RewriteArch::Aarch64,
            InstrumentationStub::ReturnAddressGuard {
                allowed_low,
                allowed_high,
            },
        ) => {
            out.extend_from_slice(&AARCH64_STP_X16_X17_PRE.to_le_bytes());
            emit_a64_mov_imm64(out, AARCH64_MOVZ_X16, AARCH64_MOVK_X16, *allowed_low);
            out.extend_from_slice(&AARCH64_CMP_X30_X16.to_le_bytes());
            out.extend_from_slice(&AARCH64_BHS_PLUS_8.to_le_bytes());
            out.extend_from_slice(&AARCH64_BRK_RETGUARD.to_le_bytes());
            emit_a64_mov_imm64(out, AARCH64_MOVZ_X16, AARCH64_MOVK_X16, *allowed_high);
            out.extend_from_slice(&AARCH64_CMP_X30_X16.to_le_bytes());
            out.extend_from_slice(&AARCH64_BLO_PLUS_8.to_le_bytes());
            out.extend_from_slice(&AARCH64_BRK_RETGUARD.to_le_bytes());
            out.extend_from_slice(&AARCH64_LDP_X16_X17_POST.to_le_bytes());
        }
    }
}

fn emit_trampoline(
    arch: RewriteArch,
    stub: &InstrumentationStub,
    displaced: &[u8],
    trampoline_va: u64,
    resume_va: u64,
) -> Result<Vec<u8>, LoaderError> {
    let mut out = Vec::with_capacity(displaced.len() + 64);
    emit_stub(arch, stub, &mut out);
    out.extend_from_slice(displaced);
    match arch {
        RewriteArch::X86_64 => {
            let jmp_va = trampoline_va.wrapping_add(out.len() as u64);
            if trampoline_va == 0 && resume_va == 0 {
                out.extend_from_slice(&[X86_JMP_REL32, 0, 0, 0, 0]);
            } else {
                out.extend_from_slice(&emit_x86_jmp_rel32(jmp_va, resume_va)?);
            }
        }
        RewriteArch::Aarch64 => {
            if !out.len().is_multiple_of(8) {
                out.extend_from_slice(&AARCH64_NOP.to_le_bytes());
            }
            out.extend_from_slice(&emit_a64_abs_branch(resume_va));
        }
    }
    Ok(out)
}
