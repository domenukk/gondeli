//! Minimal, zero-`unsafe` raw ELF32/ELF64 header parser for Linux `auxv` population.
//!
//! Avoids modifying `gndli-loader` while giving user-mode runners (`emu_run`, tests)
//! exact `AT_PHDR`, `AT_PHENT`, `AT_PHNUM`, `AT_ENTRY`, and `ET_DYN` (static-PIE) status.

use crate::linux_user::{AT_BASE, AT_ENTRY, AT_PHDR, AT_PHENT, AT_PHNUM};

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const ET_DYN: u16 = 3;
const PT_LOAD: u32 = 1;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;

/// Parsed ELF program-header metadata needed to construct a complete Linux `auxv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfAuxvInfo {
    /// `true` if `e_type == ET_DYN` (PIE / shared object).
    pub is_pie: bool,
    /// `true` if the ELF contains a `PT_INTERP` segment.
    pub has_interp: bool,
    /// Unrelocated virtual address of the program header table (`e_phoff` mapped in `PT_LOAD`
    /// or explicit `PT_PHDR.p_vaddr`).
    pub phdr_vaddr: u64,
    /// Program header entry size (`e_phentsize`).
    pub phent: u64,
    /// Number of program header entries (`e_phnum`).
    pub phnum: u64,
    /// Unrelocated entry point virtual address (`e_entry`).
    pub entry: u64,
    /// Lowest `PT_LOAD.p_vaddr` (`0` if no `PT_LOAD` segment exists).
    pub min_load_vaddr: u64,
}

impl ElfAuxvInfo {
    /// Parse `ElfAuxvInfo` from raw ELF32 or ELF64 bytes, returning `None` if malformed.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 52 || bytes[0..4] != ELF_MAGIC {
            return None;
        }
        let class = bytes[4];
        let be = match bytes[5] {
            ELFDATA2LSB => false,
            ELFDATA2MSB => true,
            _ => return None,
        };
        let (is_64, e_type, e_entry, e_phoff, e_phentsize, e_phnum) = match class {
            ELFCLASS32 => (
                false,
                r16(bytes, 16, be)?,
                u64::from(r32(bytes, 24, be)?),
                u64::from(r32(bytes, 28, be)?),
                u64::from(r16(bytes, 42, be)?),
                u64::from(r16(bytes, 44, be)?),
            ),
            ELFCLASS64 => {
                if bytes.len() < 64 {
                    return None;
                }
                (
                    true,
                    r16(bytes, 16, be)?,
                    r64(bytes, 24, be)?,
                    r64(bytes, 32, be)?,
                    u64::from(r16(bytes, 54, be)?),
                    u64::from(r16(bytes, 56, be)?),
                )
            }
            _ => return None,
        };

        let mut pt_phdr_vaddr: Option<u64> = None;
        let mut load_phdr_vaddr: Option<u64> = None;
        let mut min_load: Option<u64> = None;
        let mut has_interp = false;
        let max_ph = e_phnum.min(4096);
        let min_entsz = if is_64 { 56u64 } else { 32u64 };

        if e_phentsize >= min_entsz {
            for i in 0..max_ph {
                let off_u64 = e_phoff.checked_add(i.checked_mul(e_phentsize)?)?;
                let off = usize::try_from(off_u64).ok()?; // HYGIENE: bounds-checked ELF offset
                let (p_type, p_offset, p_vaddr, p_filesz) = if is_64 {
                    (
                        r32(bytes, off, be)?,
                        r64(bytes, off + 8, be)?,
                        r64(bytes, off + 16, be)?,
                        r64(bytes, off + 32, be)?,
                    )
                } else {
                    (
                        r32(bytes, off, be)?,
                        u64::from(r32(bytes, off + 4, be)?),
                        u64::from(r32(bytes, off + 8, be)?),
                        u64::from(r32(bytes, off + 16, be)?),
                    )
                };
                match p_type {
                    PT_PHDR => pt_phdr_vaddr = Some(p_vaddr),
                    PT_INTERP => has_interp = true,
                    PT_LOAD => {
                        min_load = Some(min_load.map_or(p_vaddr, |m| m.min(p_vaddr)));
                        if load_phdr_vaddr.is_none()
                            && e_phoff >= p_offset
                            && e_phoff < p_offset.saturating_add(p_filesz)
                        {
                            load_phdr_vaddr = Some(p_vaddr.wrapping_add(e_phoff - p_offset));
                        }
                    }
                    _ => {}
                }
            }
        }

        let min_load_vaddr = min_load.unwrap_or(0);
        let phdr_vaddr = pt_phdr_vaddr
            .or(load_phdr_vaddr)
            .unwrap_or_else(|| min_load_vaddr.wrapping_add(e_phoff));

        Some(Self {
            is_pie: e_type == ET_DYN,
            has_interp,
            phdr_vaddr,
            phent: e_phentsize,
            phnum: e_phnum,
            entry: e_entry,
            min_load_vaddr,
        })
    }

    /// Build `(key, value)` pairs for `AT_PHDR`, `AT_PHENT`, `AT_PHNUM`, `AT_ENTRY` (and
    /// `AT_BASE` when `self.is_pie`) relocated by `load_bias`.
    #[must_use]
    pub fn to_auxv_pairs(self, load_bias: u64) -> Vec<(u64, u64)> {
        let mut out = vec![
            (AT_PHDR, self.phdr_vaddr.wrapping_add(load_bias)),
            (AT_PHENT, self.phent),
            (AT_PHNUM, self.phnum),
            (AT_ENTRY, self.entry.wrapping_add(load_bias)),
        ];
        if self.is_pie {
            // For static-PIE (no PT_INTERP), Linux passes AT_BASE = 0 (or load_bias).
            // musl's rcrt1 `_dlstart_c` computes base from `_DYNAMIC` relative to link address
            // and treats AT_BASE = 0 identically to the kernel.
            out.push((AT_BASE, if self.has_interp { load_bias } else { 0 }));
        }
        out
    }
}

fn r16(b: &[u8], off: usize, be: bool) -> Option<u16> {
    let s: [u8; 2] = b.get(off..off + 2)?.try_into().ok()?; // HYGIENE: exact 2-byte slice
    Some(if be {
        u16::from_be_bytes(s)
    } else {
        u16::from_le_bytes(s)
    })
}

fn r32(b: &[u8], off: usize, be: bool) -> Option<u32> {
    let s: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?; // HYGIENE: exact 4-byte slice
    Some(if be {
        u32::from_be_bytes(s)
    } else {
        u32::from_le_bytes(s)
    })
}

fn r64(b: &[u8], off: usize, be: bool) -> Option<u64> {
    let s: [u8; 8] = b.get(off..off + 8)?.try_into().ok()?; // HYGIENE: exact 8-byte slice
    Some(if be {
        u64::from_be_bytes(s)
    } else {
        u64::from_le_bytes(s)
    })
}
