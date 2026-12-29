// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compiled-in BLAKE3-pinned catalog of all 38 Ghidra `12.2` processor families.
//!
//! Every [`RemoteSpecFile`] entry records the exact forward-slash relative path beneath
//! `Ghidra/Processors/<Family>/`, its lowercase 64-character BLAKE3 digest, and its byte size
//! matching upstream tag `Ghidra_12.2_build` byte-for-byte. All entries are parsed from the
//! generated table in `spec_catalog_data` at compile time with zero runtime allocation and full
//! `wasm32-unknown-unknown` compatibility.

use serde::Serialize;

use crate::spec_catalog_data::{REMOTE_FAMILIES, REMOTE_FAMILY_COUNT, REMOTE_FILE_COUNT};

/// Upstream Ghidra git tag whose processor definitions are pinned in this catalog.
// PUBLIC-SDK: exposed for CLI metadata and diagnostic messages.
pub const GHIDRA_CATALOG_RELEASE: &str = "Ghidra_12.2_build";

/// Number of processor families included in [`list_remote_families`].
// PUBLIC-SDK: exposed for callers and verification tooling.
pub const CATALOG_FAMILY_COUNT: usize = REMOTE_FAMILY_COUNT;

/// Total number of pinned non-`.sla` specification files across all families.
// PUBLIC-SDK: exposed for callers and verification tooling.
pub const CATALOG_FILE_COUNT: usize = REMOTE_FILE_COUNT;

const FIELD_SEP: u8 = b'|';
const LINE_SEP: u8 = b'\n';
const BLAKE3_HEX_LEN: usize = 64;
const DECIMAL_RADIX: u32 = 10;

/// Single BLAKE3-pinned processor specification file within a [`RemoteProcessorFamily`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RemoteSpecFile {
    /// Forward-slash path relative to `<Family>/` (for example, `"data/languages/BPF.ldefs"`).
    pub rel_path: &'static str,
    /// Lowercase 64-character hexadecimal BLAKE3 digest of the file bytes.
    pub blake3_hex: &'static str,
    /// Exact byte length of the file.
    pub size: u32,
}

/// Pinned Ghidra `12.2` processor family entry containing its language prefixes and files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RemoteProcessorFamily {
    /// Canonical Ghidra `Processors/<family>` directory name (for example, `"PowerPC"`).
    pub family: &'static str,
    /// Distinct language-ID prefixes declared in this family's `.ldefs` files
    /// (for example, `&["avr32", "avr8"]` for `"Atmel"`).
    pub language_prefixes: &'static [&'static str],
    /// Sorted list of all pinned non-`.sla` files under `data/languages/**`.
    pub files: &'static [RemoteSpecFile],
}

impl RemoteProcessorFamily {
    /// Return the sum of all pinned file sizes in this family, in bytes.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.files
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(u64::from(f.size)))
    }
}

/// Return all 38 pinned Ghidra `12.2` processor families in deterministic sorted order.
// PUBLIC-SDK: consumed by `gndli spec fetch --remote` and library callers.
#[must_use]
pub fn list_remote_families() -> &'static [RemoteProcessorFamily] {
    &REMOTE_FAMILIES
}

struct FamilyAlias {
    alias: &'static str,
    family: &'static str,
}

const FAMILY_ALIASES: &[FamilyAlias] = &[
    FamilyAlias {
        alias: "msp430",
        family: "TI_MSP430",
    },
    FamilyAlias {
        alias: "msp430x",
        family: "TI_MSP430",
    },
    FamilyAlias {
        alias: "ppc",
        family: "PowerPC",
    },
    FamilyAlias {
        alias: "ppc32",
        family: "PowerPC",
    },
    FamilyAlias {
        alias: "ppc64",
        family: "PowerPC",
    },
    FamilyAlias {
        alias: "ppc64le",
        family: "PowerPC",
    },
    FamilyAlias {
        alias: "avr",
        family: "Atmel",
    },
    FamilyAlias {
        alias: "m68k",
        family: "68000",
    },
    FamilyAlias {
        alias: "68k",
        family: "68000",
    },
    FamilyAlias {
        alias: "parisc",
        family: "PA-RISC",
    },
    FamilyAlias {
        alias: "hppa",
        family: "PA-RISC",
    },
    FamilyAlias {
        alias: "sh",
        family: "SuperH",
    },
    FamilyAlias {
        alias: "sh4",
        family: "SuperH4",
    },
    FamilyAlias {
        alias: "pic-24",
        family: "PIC",
    },
    FamilyAlias {
        alias: "pic24",
        family: "PIC",
    },
    FamilyAlias {
        alias: "arm64",
        family: "AARCH64",
    },
    FamilyAlias {
        alias: "arm32",
        family: "ARM",
    },
    FamilyAlias {
        alias: "aarch32",
        family: "ARM",
    },
    FamilyAlias {
        alias: "armv7",
        family: "ARM",
    },
    FamilyAlias {
        alias: "armv8",
        family: "ARM",
    },
    FamilyAlias {
        alias: "thumb",
        family: "ARM",
    },
    FamilyAlias {
        alias: "x86_64",
        family: "x86",
    },
    FamilyAlias {
        alias: "x86-64",
        family: "x86",
    },
    FamilyAlias {
        alias: "amd64",
        family: "x86",
    },
    FamilyAlias {
        alias: "x64",
        family: "x86",
    },
    FamilyAlias {
        alias: "i386",
        family: "x86",
    },
    FamilyAlias {
        alias: "i686",
        family: "x86",
    },
    FamilyAlias {
        alias: "riscv32",
        family: "RISCV",
    },
    FamilyAlias {
        alias: "riscv64",
        family: "RISCV",
    },
    FamilyAlias {
        alias: "rv32",
        family: "RISCV",
    },
    FamilyAlias {
        alias: "rv64",
        family: "RISCV",
    },
    FamilyAlias {
        alias: "mips32",
        family: "MIPS",
    },
    FamilyAlias {
        alias: "mips64",
        family: "MIPS",
    },
    FamilyAlias {
        alias: "mipsel",
        family: "MIPS",
    },
    FamilyAlias {
        alias: "loongarch32",
        family: "Loongarch",
    },
    FamilyAlias {
        alias: "loongarch64",
        family: "Loongarch",
    },
    FamilyAlias {
        alias: "sparc32",
        family: "Sparc",
    },
    FamilyAlias {
        alias: "sparc64",
        family: "Sparc",
    },
];

fn find_family_exact_ci(name: &str) -> Option<&'static RemoteProcessorFamily> {
    REMOTE_FAMILIES
        .iter()
        .find(|fam| fam.family.eq_ignore_ascii_case(name))
}

/// Resolve a family name (e.g. `"PowerPC"`, `"tricore"`, `"Atmel"`, `"MSP430"`), common alias, or
/// Ghidra language ID (e.g. `"PowerPC:BE:32:default"`, `"avr8:LE:16:default"`) case-insensitively
/// to its pinned [`RemoteProcessorFamily`].
#[must_use]
pub fn resolve_family_for_lang_or_arch(query: &str) -> Option<&'static RemoteProcessorFamily> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(fam) = find_family_exact_ci(trimmed) {
        return Some(fam);
    }
    let head = trimmed.split(':').next().unwrap_or(trimmed).trim();
    if head.is_empty() {
        return None;
    }
    if head != trimmed
        && let Some(fam) = find_family_exact_ci(head)
    {
        return Some(fam);
    }
    if let Some(fam) = REMOTE_FAMILIES.iter().find(|fam| {
        fam.language_prefixes
            .iter()
            .any(|pfx| pfx.eq_ignore_ascii_case(head))
    }) {
        return Some(fam);
    }
    FAMILY_ALIASES
        .iter()
        .find(|entry| entry.alias.eq_ignore_ascii_case(head))
        .and_then(|entry| find_family_exact_ci(entry.family))
}

/// Construct a [`RemoteProcessorFamily`] referencing `all[start..start + len]` at compile time.
pub(crate) const fn family_entry(
    all: &'static [RemoteSpecFile],
    family: &'static str,
    language_prefixes: &'static [&'static str],
    start: usize,
    len: usize,
) -> RemoteProcessorFamily {
    let (_, tail) = all.split_at(start);
    let (files, _) = tail.split_at(len);
    RemoteProcessorFamily {
        family,
        language_prefixes,
        files,
    }
}

const fn split_byte(input: &'static str, sep: u8) -> (&'static str, &'static str) {
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == sep {
            let (head, rest) = input.split_at(i);
            let (_, tail) = rest.split_at(1);
            return (head, tail);
        }
        i += 1;
    }
    panic!("catalog entry missing expected separator")
}

const fn assert_lower_hex_digest(hex: &str) {
    let bytes = hex.as_bytes();
    assert!(bytes.len() == BLAKE3_HEX_LEN, "invalid BLAKE3 hex length");
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let ok = matches!(b, b'0'..=b'9' | b'a'..=b'f');
        assert!(ok, "invalid lowercase hex character in BLAKE3 digest");
        i += 1;
    }
}

const fn parse_u32_decimal(text: &str) -> u32 {
    let bytes = text.as_bytes();
    assert!(!bytes.is_empty(), "empty catalog file size");
    let mut val = 0u32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        assert!(b.is_ascii_digit(), "non-digit in catalog file size");
        let digit = (b - b'0') as u32;
        val = val
            .checked_mul(DECIMAL_RADIX)
            .expect("catalog size mul overflow")
            .checked_add(digit)
            .expect("catalog size add overflow");
        i += 1;
    }
    val
}

/// Parse newline-delimited `rel_path|blake3_hex|size` lines into a fixed-size array at compile
/// time, validating every digest length, hex character, and integer size.
pub(crate) const fn parse_catalog_files<const N: usize>(raw: &'static str) -> [RemoteSpecFile; N] {
    let empty = RemoteSpecFile {
        rel_path: "",
        blake3_hex: "",
        size: 0,
    };
    let mut out = [empty; N];
    let mut rest = raw;
    let mut idx = 0usize;
    while !rest.is_empty() {
        let (line, next) = split_byte(rest, LINE_SEP);
        rest = next;
        if line.is_empty() {
            continue;
        }
        assert!(idx < N, "catalog contains more entries than declared");
        let (rel_path, after_path) = split_byte(line, FIELD_SEP);
        let (blake3_hex, size_str) = split_byte(after_path, FIELD_SEP);
        assert!(!rel_path.is_empty(), "empty catalog rel_path");
        assert_lower_hex_digest(blake3_hex);
        let size = parse_u32_decimal(size_str);
        assert!(size > 0, "catalog file size must be non-zero");
        out[idx] = RemoteSpecFile {
            rel_path,
            blake3_hex,
            size,
        };
        idx += 1;
    }
    assert!(idx == N, "catalog entry count mismatch");
    out
}
