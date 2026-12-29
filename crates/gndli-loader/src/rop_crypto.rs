// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic ROP/JOP/syscall tail gadget scanner (`x86_64`, `AArch64`, `RISC-V`) and
//! cryptographic constant scanner built directly over [`BytePattern`] and [`PatternSet`].

use std::collections::BTreeSet;

use gndli_core::pattern::{BytePattern, MaskedByte, PatternSet, ScanOptions};
use gndli_core::{Address, ArchId, Endianness, Perms, ProgramView};
use serde::{Deserialize, Serialize};

/// Default maximum gadget prefix length in bytes ahead of the terminating tail instruction.
pub const DEFAULT_GADGET_MAX_PREFIX_BYTES: usize = 12;
/// Default maximum gadgets returned by [`scan_gadgets_bytes`] / [`scan_gadgets_view`].
pub const DEFAULT_MAX_GADGETS: usize = 4_096;
/// Default maximum crypto constant hits returned by [`scan_crypto_bytes`] / [`scan_crypto_view`].
pub const DEFAULT_MAX_CRYPTO_HITS: usize = 4_096;
/// Upper safety cap on raw tail pattern matches processed before gadget expansion.
const MAX_TAIL_MATCHES: usize = 65_536;
/// `x86_64` minimum scan alignment (variable-length ISA).
const X86_ALIGN: usize = 1;
/// `AArch64` instruction width and alignment in bytes.
const AARCH64_ALIGN: usize = 4;
/// `RISC-V` compressed (RVC) instruction alignment in bytes.
const RISCV_ALIGN: usize = 2;
/// `RISC-V` uncompressed instruction width in bytes.
const RISCV_WIDE_BYTES: usize = 4;
/// `RISC-V` mask selecting the low 2 opcode bits (`0b11` indicates a 32-bit instruction).
const RISCV_WIDE_MASK: u8 = 0x03;

/// `x86_64` `INT3` byte excluded from gadget prefixes.
const X86_INT3: u8 = 0xcc;
/// `x86_64` `HLT` byte excluded from gadget prefixes.
const X86_HLT: u8 = 0xf4;
/// `x86_64` `RET` opcode excluded inside gadget prefixes.
const X86_RET: u8 = 0xc3;
/// `x86_64` `NOP` opcode.
const X86_NOP: u8 = 0x90;
/// `x86_64` `LEAVE` opcode.
const X86_LEAVE: u8 = 0xc9;
/// `x86_64` `REX.B` prefix byte.
const X86_REX_B: u8 = 0x41;
/// `x86_64` `REX.W` prefix byte.
const X86_REX_W: u8 = 0x48;
/// `x86_64` first `pop r64` opcode (`pop rax`).
const X86_POP_BASE: u8 = 0x58;
/// `x86_64` last `pop r64` opcode (`pop rdi`).
const X86_POP_END: u8 = 0x5f;
/// `AArch64` `NOP` instruction word.
const AARCH64_NOP: u32 = 0xd503_201f;
/// `RISC-V` `EBREAK` 32-bit instruction word.
const RISCV_EBREAK: u32 = 0x0010_0073;
/// `RISC-V` `C.EBREAK` 16-bit instruction word.
const RISCV_C_EBREAK: u16 = 0x9002;
/// `RISC-V` `C.JR x0` reserved/illegal encoding.
const RISCV_C_JR_ZERO: u16 = 0x8002;
/// `RISC-V` `C.RET` (`c.jr ra`) 16-bit encoding.
const RISCV_C_RET: u16 = 0x8082;
/// `RISC-V` `RET` (`jalr x0, 0(x1)`) 32-bit encoding.
const RISCV_RET: u32 = 0x0000_8067;

/// Architecture selected for ROP/JOP/syscall tail gadget scanning.
// PUBLIC-SDK: selects ISA rules for `scan_gadgets_bytes` / `gndli query --rop`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GadgetArch {
    /// `x86_64` little-endian variable-length instructions.
    X86_64,
    /// `AArch64` little-endian 32-bit fixed-width instructions.
    Aarch64,
    /// `RISC-V` 32-bit (with RVC 16-bit compressed instructions).
    Riscv32,
    /// `RISC-V` 64-bit (with RVC 16-bit compressed instructions).
    Riscv64,
}

impl GadgetArch {
    /// Map a [`gndli_core::ArchId`] to a supported [`GadgetArch`], if any.
    #[must_use]
    pub const fn from_arch_id(arch: ArchId) -> Option<Self> {
        match arch {
            ArchId::X86_64 => Some(Self::X86_64),
            ArchId::Aarch64 => Some(Self::Aarch64),
            ArchId::Riscv32 => Some(Self::Riscv32),
            ArchId::Riscv64 => Some(Self::Riscv64),
            _ => None,
        }
    }

    /// Canonical lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Riscv32 => "riscv32",
            Self::Riscv64 => "riscv64",
        }
    }
}

/// Control-flow terminator class of a discovered gadget.
// PUBLIC-SDK: distinguishes ROP, JOP, and syscall gadget tails.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GadgetKind {
    /// Return-oriented programming tail (`ret`, `retf`, `retaa`, `retab`, `c.ret`).
    Rop,
    /// Jump/call-oriented programming tail (`jmp reg`, `call reg`, `br`, `blr`, `jalr`, `c.jr`).
    Jop,
    /// System-call tail (`syscall`, `sysenter`, `int 0x80`, `svc`, `ecall`).
    Syscall,
}

/// Configuration controlling deterministic ROP/JOP/syscall gadget scanning.
// PUBLIC-SDK: configures `scan_gadgets_bytes` and `scan_gadgets_view`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GadgetScanConfig {
    /// Target architecture.
    pub arch: GadgetArch,
    /// Maximum prefix byte window scanned backwards from each tail instruction.
    pub max_prefix_bytes: usize,
    /// Maximum number of gadgets emitted.
    pub max_gadgets: usize,
    /// When `true` (default), `scan_gadgets_view` inspects only `EXECUTE` segments.
    pub executable_only: bool,
    /// When `true`, emit only the first occurrence of each distinct gadget byte sequence.
    pub deduplicate_bytes: bool,
}

impl GadgetScanConfig {
    /// Build a default configuration targeting `arch`.
    #[must_use]
    pub const fn for_arch(arch: GadgetArch) -> Self {
        let max_prefix_bytes = match arch {
            GadgetArch::X86_64 => DEFAULT_GADGET_MAX_PREFIX_BYTES,
            GadgetArch::Aarch64 | GadgetArch::Riscv32 | GadgetArch::Riscv64 => AARCH64_ALIGN * 4,
        };
        Self {
            arch,
            max_prefix_bytes,
            max_gadgets: DEFAULT_MAX_GADGETS,
            executable_only: true,
            deduplicate_bytes: false,
        }
    }
}

impl Default for GadgetScanConfig {
    fn default() -> Self {
        Self::for_arch(GadgetArch::X86_64)
    }
}

/// One discovered ROP/JOP/syscall gadget.
// PUBLIC-SDK: element returned by `scan_gadgets_bytes` and `scan_gadgets_view`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Gadget {
    /// Virtual address of the first byte of the gadget.
    pub addr: Address,
    /// Terminator classification (`rop`, `jop`, or `syscall`).
    pub kind: GadgetKind,
    /// Short mnemonic for the terminating instruction.
    pub tail_mnemonic: String,
    /// Raw gadget bytes including the prefix and terminating tail instruction.
    pub bytes: Vec<u8>,
    /// Byte offset inside `bytes` where the terminating tail instruction begins.
    pub tail_offset: usize,
    /// Lightweight human-readable summary of prefix + tail bytes (no SLEIGH backend required).
    pub disassembly_hint: String,
}

struct TailSpec {
    kind: GadgetKind,
    mnemonic: &'static str,
    pattern: BytePattern,
}

fn masked_pattern(bytes: &[u8], masks: &[u8]) -> BytePattern {
    match BytePattern::from_bytes_and_masks(bytes, masks) {
        Ok(p) => p,
        Err(_err) => BytePattern::from_masked(&[MaskedByte::exact(bytes[0])])
            .unwrap_or_else(|err| unreachable!("single exact masked byte is always valid: {err}")),
    }
}

fn u32_le_masked_pattern(val: u32, mask: u32) -> BytePattern {
    masked_pattern(&val.to_le_bytes(), &mask.to_le_bytes())
}

fn u16_le_masked_pattern(val: u16, mask: u16) -> BytePattern {
    masked_pattern(&val.to_le_bytes(), &mask.to_le_bytes())
}

fn tail_specs(arch: GadgetArch) -> Vec<TailSpec> {
    match arch {
        GadgetArch::X86_64 => vec![
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "ret",
                pattern: masked_pattern(&[0xc3], &[0xff]),
            },
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "ret imm16",
                pattern: masked_pattern(&[0xc2, 0x00, 0x00], &[0xff, 0x00, 0x00]),
            },
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "retf",
                pattern: masked_pattern(&[0xcb], &[0xff]),
            },
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "retf imm16",
                pattern: masked_pattern(&[0xca, 0x00, 0x00], &[0xff, 0x00, 0x00]),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "jmp reg",
                pattern: masked_pattern(&[0xff, 0xe0], &[0xff, 0xf8]),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "call reg",
                pattern: masked_pattern(&[0xff, 0xd0], &[0xff, 0xf8]),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "jmp [reg]",
                pattern: masked_pattern(&[0xff, 0x20], &[0xff, 0xf8]),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "call [reg]",
                pattern: masked_pattern(&[0xff, 0x10], &[0xff, 0xf8]),
            },
            TailSpec {
                kind: GadgetKind::Syscall,
                mnemonic: "syscall",
                pattern: masked_pattern(&[0x0f, 0x05], &[0xff, 0xff]),
            },
            TailSpec {
                kind: GadgetKind::Syscall,
                mnemonic: "sysenter",
                pattern: masked_pattern(&[0x0f, 0x34], &[0xff, 0xff]),
            },
            TailSpec {
                kind: GadgetKind::Syscall,
                mnemonic: "int 0x80",
                pattern: masked_pattern(&[0xcd, 0x80], &[0xff, 0xff]),
            },
        ],
        GadgetArch::Aarch64 => vec![
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "ret",
                pattern: u32_le_masked_pattern(0xd65f_0000, 0xffff_fc1f),
            },
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "retaa",
                pattern: u32_le_masked_pattern(0xd65f_0bff, 0xffff_ffff),
            },
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "retab",
                pattern: u32_le_masked_pattern(0xd65f_0fff, 0xffff_ffff),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "br xn",
                pattern: u32_le_masked_pattern(0xd61f_0000, 0xffff_fc1f),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "blr xn",
                pattern: u32_le_masked_pattern(0xd63f_0000, 0xffff_fc1f),
            },
            TailSpec {
                kind: GadgetKind::Syscall,
                mnemonic: "svc",
                pattern: u32_le_masked_pattern(0xd400_0001, 0xffe0_001f),
            },
        ],
        GadgetArch::Riscv32 | GadgetArch::Riscv64 => vec![
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "ret",
                pattern: u32_le_masked_pattern(RISCV_RET, 0xffff_ffff),
            },
            TailSpec {
                kind: GadgetKind::Rop,
                mnemonic: "c.ret",
                pattern: u16_le_masked_pattern(RISCV_C_RET, 0xffff),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "jalr",
                pattern: u32_le_masked_pattern(0x0000_0067, 0x0000_707f),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "c.jr",
                pattern: u16_le_masked_pattern(0x8002, 0xf07f),
            },
            TailSpec {
                kind: GadgetKind::Jop,
                mnemonic: "c.jalr",
                pattern: u16_le_masked_pattern(0x9002, 0xf07f),
            },
            TailSpec {
                kind: GadgetKind::Syscall,
                mnemonic: "ecall",
                pattern: u32_le_masked_pattern(0x0000_0073, 0xffff_ffff),
            },
        ],
    }
}

fn build_pattern_set(patterns: Vec<BytePattern>) -> PatternSet {
    match PatternSet::from_patterns(patterns) {
        Ok(set) => set,
        Err(_err) => PatternSet::new(),
    }
}

fn arch_align(arch: GadgetArch) -> usize {
    match arch {
        GadgetArch::X86_64 => X86_ALIGN,
        GadgetArch::Aarch64 => AARCH64_ALIGN,
        GadgetArch::Riscv32 | GadgetArch::Riscv64 => RISCV_ALIGN,
    }
}

fn is_valid_riscv_tail(tail: &[u8], mnemonic: &str) -> bool {
    match tail.len() {
        RISCV_ALIGN => {
            let half = u16::from_le_bytes([tail[0], tail[1]]);
            if mnemonic == "c.jr" && (half == RISCV_C_JR_ZERO || half == RISCV_C_RET) {
                return false;
            }
            if mnemonic == "c.jalr" && half == RISCV_C_EBREAK {
                return false;
            }
            true
        }
        RISCV_WIDE_BYTES => {
            let word = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
            !(mnemonic == "jalr" && word == RISCV_RET)
        }
        _ => false,
    }
}

fn x86_prefix_disallowed(prefix: &[u8]) -> bool {
    for (idx, &b) in prefix.iter().enumerate() {
        if matches!(b, X86_INT3 | X86_HLT | X86_RET) {
            return true;
        }
        if b == 0x0f && prefix.get(idx + 1).copied() == Some(0x0b) {
            return true;
        }
    }
    false
}

fn x86_hint(prefix: &[u8], tail: &str) -> String {
    const REGS: [&str; 8] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi"];
    const R_EXT: [&str; 8] = ["r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
    let mut parts = Vec::new();
    let mut i = 0usize;
    while i < prefix.len() {
        let b = prefix[i];
        if (X86_POP_BASE..=X86_POP_END).contains(&b) {
            parts.push(format!("pop {}", REGS[usize::from(b - X86_POP_BASE)]));
            i += 1;
        } else if b == X86_REX_B
            && let Some(&nxt) = prefix.get(i + 1)
            && (X86_POP_BASE..=X86_POP_END).contains(&nxt)
        {
            parts.push(format!("pop {}", R_EXT[usize::from(nxt - X86_POP_BASE)]));
            i += 2;
        } else if b == X86_NOP {
            parts.push("nop".to_string());
            i += 1;
        } else if b == X86_LEAVE {
            parts.push("leave".to_string());
            i += 1;
        } else if b == X86_REX_W
            && prefix.get(i + 1).copied() == Some(0x83)
            && prefix.get(i + 2).copied() == Some(0xc4)
            && let Some(&imm) = prefix.get(i + 3)
        {
            parts.push(format!("add rsp, {imm:#x}"));
            i += 4;
        } else {
            parts.push(format!("db {b:#04x}"));
            i += 1;
        }
    }
    parts.push(tail.to_string());
    parts.join("; ")
}

fn is_bad_a64_prefix_word(word: u32) -> bool {
    word == 0
        || word == u32::MAX
        || (word & 0xffe0_0000) == 0xd420_0000
        || (word & 0xffff_0000) == 0x0000_0000
}

fn a64_hint(prefix: &[u8], tail: &str) -> String {
    let mut parts = Vec::new();
    for chunk in prefix.as_chunks::<AARCH64_ALIGN>().0 {
        let w = u32::from_le_bytes(*chunk);
        if w == AARCH64_NOP {
            parts.push("nop".to_string());
        } else {
            parts.push(format!("dw {w:#010x}"));
        }
    }
    parts.push(tail.to_string());
    parts.join("; ")
}

fn riscv_hint(prefix: &[u8], tail: &str) -> String {
    let mut parts = Vec::new();
    let mut i = 0usize;
    while i < prefix.len() {
        if (prefix[i] & RISCV_WIDE_MASK) == RISCV_WIDE_MASK && i + RISCV_WIDE_BYTES <= prefix.len()
        {
            let w = u32::from_le_bytes([prefix[i], prefix[i + 1], prefix[i + 2], prefix[i + 3]]);
            parts.push(format!("dw {w:#010x}"));
            i += RISCV_WIDE_BYTES;
        } else if i + RISCV_ALIGN <= prefix.len() {
            let h = u16::from_le_bytes([prefix[i], prefix[i + 1]]);
            parts.push(format!("dh {h:#06x}"));
            i += RISCV_ALIGN;
        } else {
            parts.push(format!("db {:#04x}", prefix[i]));
            i += 1;
        }
    }
    parts.push(tail.to_string());
    parts.join("; ")
}

fn riscv_valid_prefix(prefix: &[u8]) -> bool {
    let mut i = 0usize;
    while i < prefix.len() {
        let wide = (prefix[i] & RISCV_WIDE_MASK) == RISCV_WIDE_MASK;
        if wide {
            if i + RISCV_WIDE_BYTES > prefix.len() {
                return false;
            }
            let w = u32::from_le_bytes([prefix[i], prefix[i + 1], prefix[i + 2], prefix[i + 3]]);
            if w == RISCV_EBREAK || w == 0 || w == u32::MAX {
                return false;
            }
            i += RISCV_WIDE_BYTES;
        } else {
            if i + RISCV_ALIGN > prefix.len() {
                return false;
            }
            let h = u16::from_le_bytes([prefix[i], prefix[i + 1]]);
            if h == 0 || h == RISCV_C_EBREAK {
                return false;
            }
            i += RISCV_ALIGN;
        }
    }
    true
}

/// Scan a raw code slice `bytes` (starting at `base`) for ROP/JOP/syscall tail gadgets.
// PUBLIC-SDK: primary slice-based ROP/JOP/syscall gadget scanner.
#[must_use]
pub fn scan_gadgets_bytes(bytes: &[u8], base: Address, config: &GadgetScanConfig) -> Vec<Gadget> {
    if config.max_gadgets == 0 || bytes.is_empty() {
        return Vec::new();
    }
    let specs = tail_specs(config.arch);
    let patterns: Vec<BytePattern> = specs.iter().map(|s| s.pattern.clone()).collect();
    let set = build_pattern_set(patterns);
    let align = arch_align(config.arch);
    let scan_opts = ScanOptions {
        executable_only: false,
        max_matches: MAX_TAIL_MATCHES,
        align,
    };
    let tail_hits = set.find_all(bytes, base, scan_opts);
    let mut out = Vec::new();
    let mut seen_bytes: BTreeSet<Vec<u8>> = BTreeSet::new();

    for hit in tail_hits {
        let Some(tail_off) = hit.addr.offset.checked_sub(base.offset) else {
            continue;
        };
        let tail_start = tail_off as usize;
        let tail_end = tail_start.saturating_add(hit.len);
        if tail_end > bytes.len() {
            continue;
        }
        let spec = &specs[hit.pattern_id];
        if matches!(config.arch, GadgetArch::Riscv32 | GadgetArch::Riscv64)
            && !is_valid_riscv_tail(&bytes[tail_start..tail_end], spec.mnemonic)
        {
            continue;
        }

        let max_back = config.max_prefix_bytes.min(tail_start);
        let mut back = 0usize;
        while back <= max_back {
            let start = tail_start - back;
            let prefix = &bytes[start..tail_start];
            let accept = match config.arch {
                GadgetArch::X86_64 => !x86_prefix_disallowed(prefix),
                GadgetArch::Aarch64 => prefix
                    .as_chunks::<AARCH64_ALIGN>()
                    .0
                    .iter()
                    .all(|c| !is_bad_a64_prefix_word(u32::from_le_bytes(*c))),
                GadgetArch::Riscv32 | GadgetArch::Riscv64 => riscv_valid_prefix(prefix),
            };
            if accept {
                let slice = bytes[start..tail_end].to_vec();
                let keep = !config.deduplicate_bytes || seen_bytes.insert(slice.clone());
                if keep {
                    let hint = match config.arch {
                        GadgetArch::X86_64 => x86_hint(prefix, spec.mnemonic),
                        GadgetArch::Aarch64 => a64_hint(prefix, spec.mnemonic),
                        GadgetArch::Riscv32 | GadgetArch::Riscv64 => {
                            riscv_hint(prefix, spec.mnemonic)
                        }
                    };
                    out.push(Gadget {
                        addr: Address::new(base.space, base.offset.wrapping_add(start as u64)),
                        kind: spec.kind,
                        tail_mnemonic: spec.mnemonic.to_string(),
                        bytes: slice,
                        tail_offset: back,
                        disassembly_hint: hint,
                    });
                    if out.len() >= config.max_gadgets {
                        out.sort();
                        return out;
                    }
                }
            } else if config.arch == GadgetArch::Aarch64 {
                break;
            }
            back += align;
        }
    }
    out.sort();
    out
}

/// Scan eligible initialized segments of `view` for ROP/JOP/syscall tail gadgets.
// PUBLIC-SDK: `ProgramView` wrapper for `scan_gadgets_bytes`.
#[must_use]
pub fn scan_gadgets_view(view: &ProgramView, config: &GadgetScanConfig) -> Vec<Gadget> {
    if config.max_gadgets == 0 {
        return Vec::new();
    }
    let mut all = Vec::new();
    let mut seen: BTreeSet<Vec<u8>> = BTreeSet::new();
    for seg in view.segments() {
        if config.executable_only && !seg.perms.contains(Perms::EXECUTE) {
            continue;
        }
        let mut seg_cfg = *config;
        seg_cfg.max_gadgets = config.max_gadgets.saturating_sub(all.len());
        if seg_cfg.max_gadgets == 0 {
            break;
        }
        for g in scan_gadgets_bytes(seg.bytes.as_ref(), seg.range.start_addr(), &seg_cfg) {
            if config.deduplicate_bytes && !seen.insert(g.bytes.clone()) {
                continue;
            }
            all.push(g);
            if all.len() >= config.max_gadgets {
                all.sort();
                return all;
            }
        }
    }
    all.sort();
    all
}

// ---------------------------------------------------------------------------
// Cryptographic constant scanner
// ---------------------------------------------------------------------------

/// Well-known cryptographic primitive / table identified by constant scanning.
// PUBLIC-SDK: algorithm tag returned by `scan_crypto_bytes` / `gndli query --crypto-scan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CryptoAlgo {
    /// FIPS-197 AES forward S-box.
    AesSbox,
    /// FIPS-197 AES inverse S-box.
    AesInvSbox,
    /// FIPS-197 AES round constants (`Rcon`).
    AesRcon,
    /// SHA-256 initial hash values (`H0..H7`).
    Sha256Iv,
    /// SHA-256 round constants prefix (`K0..K3`).
    Sha256K,
    /// SHA-512 initial hash values prefix (`H0..H3`).
    Sha512Iv,
    /// SHA-1 initial hash values (`H0..H4`).
    Sha1Iv,
    /// MD5 initial hash values (`A, B, C, D`).
    Md5Iv,
    /// ChaCha20 / Salsa20 256-bit key sigma (`"expand 32-byte k"`).
    ChaCha20Sigma,
    /// Salsa20 / ChaCha20 128-bit key tau (`"expand 16-byte k"`).
    Salsa20Tau,
    /// CRC-32 IEEE 802.3 lookup table prefix (`0xedb88320`).
    Crc32Ieee,
    /// CRC-32C Castagnoli lookup table prefix (`0x82f63b78`).
    Crc32Castagnoli,
    /// Curve25519 field prime `2^255 - 19`.
    Curve25519,
}

/// Configuration for [`scan_crypto_bytes`] and [`scan_crypto_view`].
// PUBLIC-SDK: configures `scan_crypto_bytes` and `scan_crypto_view`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CryptoScanConfig {
    /// Maximum hits returned.
    pub max_hits: usize,
    /// When `true`, restrict `scan_crypto_view` to executable segments (default `false`).
    pub executable_only: bool,
}

impl Default for CryptoScanConfig {
    fn default() -> Self {
        Self {
            max_hits: DEFAULT_MAX_CRYPTO_HITS,
            executable_only: false,
        }
    }
}

/// One matched cryptographic constant signature.
// PUBLIC-SDK: element returned by `scan_crypto_bytes` and `scan_crypto_view`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CryptoHit {
    /// Starting address of the matched constant.
    pub addr: Address,
    /// Matched cryptographic primitive.
    pub algo: CryptoAlgo,
    /// Human-readable constant label.
    pub name: String,
    /// Matched byte order (`Little` or `Big`; `Little` for byte-oriented constants).
    pub endian: Endianness,
    /// Matched signature length in bytes.
    pub len: usize,
}

struct CryptoSpec {
    algo: CryptoAlgo,
    name: &'static str,
    endian: Endianness,
    bytes: Vec<u8>,
}

const AES_SBOX_PREFIX: [u8; 16] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
];
const AES_INV_SBOX_PREFIX: [u8; 16] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
];
const AES_RCON_BYTES: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];
const SHA256_IV_WORDS: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];
const SHA256_K_WORDS: [u32; 4] = [0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5];
const SHA512_IV_WORDS: [u64; 4] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
];
const SHA1_IV_WORDS: [u32; 5] = [
    0x6745_2301,
    0xefcd_ab89,
    0x98ba_dcfe,
    0x1032_5476,
    0xc3d2_e1f0,
];
const MD5_IV_WORDS: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
const CHACHA20_SIGMA: &[u8; 16] = b"expand 32-byte k";
const SALSA20_TAU: &[u8; 16] = b"expand 16-byte k";
const CRC32_IEEE_WORDS: [u32; 4] = [0x0000_0000, 0x7707_3096, 0xee0e_612c, 0x9909_51ba];
const CRC32_CASTAGNOLI_WORDS: [u32; 4] = [0x0000_0000, 0xf26b_8303, 0xe13b_70f7, 0x1350_f3f4];
const CURVE25519_PRIME_LE: [u8; 32] = [
    0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
];

fn encode_u32s(words: &[u32], endian: Endianness) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        match endian {
            Endianness::Little => out.extend_from_slice(&w.to_le_bytes()),
            Endianness::Big => out.extend_from_slice(&w.to_be_bytes()),
        }
    }
    out
}

fn encode_u64s(words: &[u64], endian: Endianness) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for &w in words {
        match endian {
            Endianness::Little => out.extend_from_slice(&w.to_le_bytes()),
            Endianness::Big => out.extend_from_slice(&w.to_be_bytes()),
        }
    }
    out
}

fn push_u32_both(specs: &mut Vec<CryptoSpec>, algo: CryptoAlgo, name: &'static str, words: &[u32]) {
    for endian in [Endianness::Little, Endianness::Big] {
        specs.push(CryptoSpec {
            algo,
            name,
            endian,
            bytes: encode_u32s(words, endian),
        });
    }
}

fn crypto_specs() -> Vec<CryptoSpec> {
    let mut specs = vec![
        CryptoSpec {
            algo: CryptoAlgo::AesSbox,
            name: "AES S-box",
            endian: Endianness::Little,
            bytes: AES_SBOX_PREFIX.to_vec(),
        },
        CryptoSpec {
            algo: CryptoAlgo::AesInvSbox,
            name: "AES inverse S-box",
            endian: Endianness::Little,
            bytes: AES_INV_SBOX_PREFIX.to_vec(),
        },
        CryptoSpec {
            algo: CryptoAlgo::AesRcon,
            name: "AES Rcon",
            endian: Endianness::Little,
            bytes: AES_RCON_BYTES.to_vec(),
        },
        CryptoSpec {
            algo: CryptoAlgo::ChaCha20Sigma,
            name: "ChaCha20/Salsa20 sigma",
            endian: Endianness::Little,
            bytes: CHACHA20_SIGMA.to_vec(),
        },
        CryptoSpec {
            algo: CryptoAlgo::Salsa20Tau,
            name: "Salsa20/ChaCha20 tau",
            endian: Endianness::Little,
            bytes: SALSA20_TAU.to_vec(),
        },
        CryptoSpec {
            algo: CryptoAlgo::Curve25519,
            name: "Curve25519 prime (2^255-19)",
            endian: Endianness::Little,
            bytes: CURVE25519_PRIME_LE.to_vec(),
        },
    ];
    let mut p_be = CURVE25519_PRIME_LE;
    p_be.reverse();
    specs.push(CryptoSpec {
        algo: CryptoAlgo::Curve25519,
        name: "Curve25519 prime (2^255-19)",
        endian: Endianness::Big,
        bytes: p_be.to_vec(),
    });
    push_u32_both(
        &mut specs,
        CryptoAlgo::Sha256Iv,
        "SHA-256 IV",
        &SHA256_IV_WORDS,
    );
    push_u32_both(
        &mut specs,
        CryptoAlgo::Sha256K,
        "SHA-256 K",
        &SHA256_K_WORDS,
    );
    for endian in [Endianness::Little, Endianness::Big] {
        specs.push(CryptoSpec {
            algo: CryptoAlgo::Sha512Iv,
            name: "SHA-512 IV",
            endian,
            bytes: encode_u64s(&SHA512_IV_WORDS, endian),
        });
    }
    push_u32_both(&mut specs, CryptoAlgo::Sha1Iv, "SHA-1 IV", &SHA1_IV_WORDS);
    push_u32_both(&mut specs, CryptoAlgo::Md5Iv, "MD5 IV", &MD5_IV_WORDS);
    push_u32_both(
        &mut specs,
        CryptoAlgo::Crc32Ieee,
        "CRC32 IEEE",
        &CRC32_IEEE_WORDS,
    );
    push_u32_both(
        &mut specs,
        CryptoAlgo::Crc32Castagnoli,
        "CRC32C Castagnoli",
        &CRC32_CASTAGNOLI_WORDS,
    );
    specs
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct AddrEndian {
    addr: Address,
    endian: Endianness,
}

/// Scan a raw byte slice `bytes` (starting at `base`) for standard cryptographic constants.
// PUBLIC-SDK: primary slice-based cryptographic constant scanner.
#[must_use]
pub fn scan_crypto_bytes(bytes: &[u8], base: Address, config: &CryptoScanConfig) -> Vec<CryptoHit> {
    if config.max_hits == 0 || bytes.is_empty() {
        return Vec::new();
    }
    let specs = crypto_specs();
    let mut patterns = Vec::with_capacity(specs.len());
    for spec in &specs {
        if let Ok(pat) = BytePattern::from_exact(&spec.bytes) {
            patterns.push(pat);
        }
    }
    let set = build_pattern_set(patterns);
    let opts = ScanOptions {
        executable_only: false,
        max_matches: config.max_hits.saturating_mul(2).max(config.max_hits),
        align: 1,
    };
    let matches = set.find_all(bytes, base, opts);
    let mut sha1_sites: BTreeSet<AddrEndian> = BTreeSet::new();
    for m in &matches {
        let spec = &specs[m.pattern_id];
        if spec.algo == CryptoAlgo::Sha1Iv {
            let _ins = sha1_sites.insert(AddrEndian {
                addr: m.addr,
                endian: spec.endian,
            });
        }
    }
    let mut hits = Vec::new();
    for m in matches {
        let spec = &specs[m.pattern_id];
        if spec.algo == CryptoAlgo::Md5Iv
            && sha1_sites.contains(&AddrEndian {
                addr: m.addr,
                endian: spec.endian,
            })
        {
            continue;
        }
        hits.push(CryptoHit {
            addr: m.addr,
            algo: spec.algo,
            name: spec.name.to_string(),
            endian: spec.endian,
            len: m.len,
        });
        if hits.len() >= config.max_hits {
            break;
        }
    }
    hits.sort();
    hits
}

/// Scan eligible initialized segments of `view` for standard cryptographic constants.
// PUBLIC-SDK: `ProgramView` wrapper for `scan_crypto_bytes`.
#[must_use]
pub fn scan_crypto_view(view: &ProgramView, config: &CryptoScanConfig) -> Vec<CryptoHit> {
    if config.max_hits == 0 {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for seg in view.segments() {
        if config.executable_only && !seg.perms.contains(Perms::EXECUTE) {
            continue;
        }
        let remaining = config.max_hits.saturating_sub(hits.len());
        if remaining == 0 {
            break;
        }
        let seg_cfg = CryptoScanConfig {
            max_hits: remaining,
            executable_only: false,
        };
        hits.extend(scan_crypto_bytes(
            seg.bytes.as_ref(),
            seg.range.start_addr(),
            &seg_cfg,
        ));
    }
    hits.sort();
    hits.truncate(config.max_hits);
    hits
}
