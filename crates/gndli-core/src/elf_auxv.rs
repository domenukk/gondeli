// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonical zero-`unsafe`, `#![no_std]` ELF32/ELF64 program-header parser for Linux `auxv`.
//!
//! [`ElfAuxvInfo`] is the single source of truth shared by `gndli-emu` (user-mode `auxv`
//! population and `PT_INTERP` dynamic loading) and `gndli-loader` (rebased load reports).
//! Every read is bounds-checked, so malformed or truncated images yield `None` instead of
//! panicking.

use alloc::vec::Vec;

/// Linux auxiliary vector key: end of vector.
pub const AT_NULL: u64 = 0;
/// Linux auxiliary vector key: program headers address in memory.
pub const AT_PHDR: u64 = 3;
/// Linux auxiliary vector key: size of one program header entry.
pub const AT_PHENT: u64 = 4;
/// Linux auxiliary vector key: number of program headers.
pub const AT_PHNUM: u64 = 5;
/// Linux auxiliary vector key: system page size.
pub const AT_PAGESZ: u64 = 6;
/// Linux auxiliary vector key: base address of interpreter (or `0` for static-PIE).
pub const AT_BASE: u64 = 7;
/// Linux auxiliary vector key: interpreter flags (always `0` on Linux).
pub const AT_FLAGS: u64 = 8;
/// Linux auxiliary vector key: entry point of program.
pub const AT_ENTRY: u64 = 9;
/// Linux auxiliary vector key: real UID.
pub const AT_UID: u64 = 11;
/// Linux auxiliary vector key: effective UID.
pub const AT_EUID: u64 = 12;
/// Linux auxiliary vector key: real GID.
pub const AT_GID: u64 = 13;
/// Linux auxiliary vector key: effective GID.
pub const AT_EGID: u64 = 14;
/// Linux auxiliary vector key: architecture hardware capabilities bitmask.
pub const AT_HWCAP: u64 = 16;
/// Linux auxiliary vector key: `times()` clock frequency (`100` Hz).
pub const AT_CLKTCK: u64 = 17;
/// Linux auxiliary vector key: secure-mode boolean (`0`).
pub const AT_SECURE: u64 = 23;
/// Linux auxiliary vector key: 16 random bytes pointer.
pub const AT_RANDOM: u64 = 25;
/// Linux auxiliary vector key: filename string pointer (`argv[0]`).
pub const AT_EXECFN: u64 = 31;

/// ELF segment type: loadable segment.
pub const PT_LOAD: u32 = 1;
/// ELF segment type: program interpreter path (`ld.so`).
pub const PT_INTERP: u32 = 3;
/// ELF segment type: program header table itself.
pub const PT_PHDR: u32 = 6;
/// ELF segment permission flag: executable.
pub const PF_X: u32 = 1;
/// ELF segment permission flag: writable.
pub const PF_W: u32 = 2;
/// ELF segment permission flag: readable.
pub const PF_R: u32 = 4;

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const EI_CLASS: usize = 4;
const EI_DATA: usize = 5;
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const ET_DYN: u16 = 3;
const EHDR32_LEN: usize = 52;
const EHDR64_LEN: usize = 64;
const PHDR32_MIN_LEN: u64 = 32;
const PHDR64_MIN_LEN: u64 = 56;
const MAX_PHDRS: u64 = 4096;
const E_TYPE_OFF: usize = 16;
const E_MACHINE_OFF: usize = 18;

/// One Linux auxiliary-vector entry (`AT_*` key and value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxvPair {
    /// `AT_*` key.
    pub key: u64,
    /// Entry value.
    pub value: u64,
}

impl AuxvPair {
    /// Construct an entry.
    #[must_use]
    pub const fn new(key: u64, value: u64) -> Self {
        Self { key, value }
    }
}

/// File placement of the `PT_INTERP` path.
#[derive(Clone, Copy, Debug)]
struct InterpSegment {
    offset: u64,
    size: u64,
}

/// Header field offsets for one ELF class.
struct ClassLayout {
    entry: usize,
    phoff: usize,
    flags: usize,
    phentsize: usize,
    phnum: usize,
    min_phent: u64,
}

const LAYOUT32: ClassLayout = ClassLayout {
    entry: 24,
    phoff: 28,
    flags: 36,
    phentsize: 42,
    phnum: 44,
    min_phent: PHDR32_MIN_LEN,
};

const LAYOUT64: ClassLayout = ClassLayout {
    entry: 24,
    phoff: 32,
    flags: 48,
    phentsize: 54,
    phnum: 56,
    min_phent: PHDR64_MIN_LEN,
};

/// One decoded ELF program header (`Elf32_Phdr` / `Elf64_Phdr`, class-normalized to `u64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfProgramHeader {
    /// Segment type (`PT_*`).
    pub p_type: u32,
    /// Segment permission flags (`PF_*`).
    pub p_flags: u32,
    /// File offset of the segment contents.
    pub p_offset: u64,
    /// Unrelocated virtual address.
    pub p_vaddr: u64,
    /// Bytes present in the file image.
    pub p_filesz: u64,
    /// Bytes occupied in memory (`>= p_filesz`; the tail is zero-filled).
    pub p_memsz: u64,
    /// Required alignment.
    pub p_align: u64,
}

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
    /// Highest `PT_LOAD.p_vaddr + p_memsz` (`0` if no `PT_LOAD` segment exists).
    pub max_load_end: u64,
    /// File offset of the `PT_INTERP` path (`0` when absent).
    pub interp_offset: u64,
    /// Byte length of the `PT_INTERP` segment including its NUL (`0` when absent).
    pub interp_size: u64,
    /// `true` for `ELFCLASS64`.
    pub is_64: bool,
    /// `true` for `ELFDATA2MSB` (big-endian).
    pub big_endian: bool,
    /// Raw `e_machine` value (`EM_*`).
    pub machine: u16,
    /// Raw processor-specific `e_flags` (e.g. the PPC64 ELF ABI version).
    pub flags: u32,
}

impl ElfAuxvInfo {
    /// Parse `ElfAuxvInfo` from raw ELF32 or ELF64 bytes, returning `None` if malformed.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let hdr = ElfHeader::parse(bytes)?;
        let mut pt_phdr_vaddr: Option<u64> = None;
        let mut load_phdr_vaddr: Option<u64> = None;
        let mut min_load: Option<u64> = None;
        let mut max_end = 0u64;
        let mut interp: Option<InterpSegment> = None;
        if hdr.phentsize >= hdr.layout.min_phent {
            for i in 0..hdr.phnum.min(MAX_PHDRS) {
                let ph = hdr.phdr(bytes, i)?;
                match ph.p_type {
                    PT_PHDR => pt_phdr_vaddr = Some(ph.p_vaddr),
                    PT_INTERP => {
                        interp = Some(InterpSegment {
                            offset: ph.p_offset,
                            size: ph.p_filesz,
                        });
                    }
                    PT_LOAD => {
                        min_load = Some(min_load.map_or(ph.p_vaddr, |m| m.min(ph.p_vaddr)));
                        max_end = max_end.max(ph.p_vaddr.saturating_add(ph.p_memsz));
                        if load_phdr_vaddr.is_none()
                            && hdr.phoff >= ph.p_offset
                            && hdr.phoff < ph.p_offset.saturating_add(ph.p_filesz)
                        {
                            load_phdr_vaddr =
                                Some(ph.p_vaddr.wrapping_add(hdr.phoff - ph.p_offset));
                        }
                    }
                    _ => {}
                }
            }
        }
        let min_load_vaddr = min_load.unwrap_or(0);
        let phdr_vaddr = pt_phdr_vaddr
            .or(load_phdr_vaddr)
            .unwrap_or_else(|| min_load_vaddr.wrapping_add(hdr.phoff));
        Some(Self {
            is_pie: hdr.e_type == ET_DYN,
            has_interp: interp.is_some(),
            phdr_vaddr,
            phent: hdr.phentsize,
            phnum: hdr.phnum,
            entry: hdr.entry,
            min_load_vaddr,
            max_load_end: max_end,
            interp_offset: interp.map_or(0, |seg| seg.offset),
            interp_size: interp.map_or(0, |seg| seg.size),
            is_64: hdr.is_64,
            big_endian: hdr.be,
            machine: hdr.machine,
            flags: hdr.flags,
        })
    }

    /// Return the raw `PT_INTERP` path bytes (without the trailing NUL) from `bytes`.
    ///
    /// Returns `None` when the image has no `PT_INTERP`, the segment lies outside `bytes`, or
    /// the path is empty.
    #[must_use]
    pub fn interp_path<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u8]> {
        if !self.has_interp {
            return None;
        }
        let start = usize::try_from(self.interp_offset).ok()?; // HYGIENE: bounds-checked ELF offset
        let len = usize::try_from(self.interp_size).ok()?; // HYGIENE: bounds-checked ELF length
        let raw = bytes.get(start..start.checked_add(len)?)?;
        let path = raw.split(|&b| b == 0).next()?;
        (!path.is_empty()).then_some(path)
    }

    /// Build `(key, value)` pairs for `AT_PHDR`, `AT_PHENT`, `AT_PHNUM`, `AT_ENTRY` (and
    /// `AT_BASE` when `self.is_pie`) relocated by `load_bias`.
    #[must_use]
    pub fn to_auxv_pairs(self, load_bias: u64) -> Vec<(u64, u64)> {
        let mut out = alloc::vec![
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

    /// Build the kernel-style `auxv` pairs for a dynamically linked main image relocated by
    /// `load_bias` whose `PT_INTERP` interpreter was mapped at `interp_base`.
    ///
    /// Emits `AT_PHDR`, `AT_PHENT`, `AT_PHNUM`, `AT_BASE = interp_base`, `AT_FLAGS = 0`, and
    /// `AT_ENTRY = main entry` (the remaining keys are populated by the stack builder).
    #[must_use]
    pub fn to_dynamic_auxv_pairs(self, load_bias: u64, interp_base: u64) -> Vec<AuxvPair> {
        alloc::vec![
            AuxvPair::new(AT_PHDR, self.phdr_vaddr.wrapping_add(load_bias)),
            AuxvPair::new(AT_PHENT, self.phent),
            AuxvPair::new(AT_PHNUM, self.phnum),
            AuxvPair::new(AT_BASE, interp_base),
            AuxvPair::new(AT_FLAGS, 0),
            AuxvPair::new(AT_ENTRY, self.entry.wrapping_add(load_bias)),
        ]
    }

    /// Decode every program header of `bytes` (bounded to `4096` entries).
    ///
    /// Returns `None` when the header or any program-header entry is malformed or truncated.
    #[must_use]
    pub fn program_headers(bytes: &[u8]) -> Option<Vec<ElfProgramHeader>> {
        let hdr = ElfHeader::parse(bytes)?;
        if hdr.phentsize < hdr.layout.min_phent {
            return None;
        }
        let count = hdr.phnum.min(MAX_PHDRS);
        let mut out = Vec::with_capacity(usize::try_from(count).ok()?); // HYGIENE: bounded count
        for i in 0..count {
            out.push(hdr.phdr(bytes, i)?);
        }
        Some(out)
    }
}

/// Decoded ELF header fields shared by [`ElfAuxvInfo::parse`] and program-header iteration.
struct ElfHeader {
    is_64: bool,
    be: bool,
    e_type: u16,
    machine: u16,
    flags: u32,
    entry: u64,
    phoff: u64,
    phentsize: u64,
    phnum: u64,
    layout: ClassLayout,
}

impl ElfHeader {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < EHDR32_LEN || bytes.get(0..ELF_MAGIC.len())? != ELF_MAGIC {
            return None;
        }
        let be = match bytes[EI_DATA] {
            ELFDATA2LSB => false,
            ELFDATA2MSB => true,
            _ => return None,
        };
        let (is_64, layout) = match bytes[EI_CLASS] {
            ELFCLASS32 => (false, LAYOUT32),
            ELFCLASS64 if bytes.len() >= EHDR64_LEN => (true, LAYOUT64),
            _ => return None,
        };
        let word = |off: usize| -> Option<u64> {
            if is_64 {
                r64(bytes, off, be)
            } else {
                r32(bytes, off, be).map(u64::from)
            }
        };
        Some(Self {
            is_64,
            be,
            e_type: r16(bytes, E_TYPE_OFF, be)?,
            machine: r16(bytes, E_MACHINE_OFF, be)?,
            flags: r32(bytes, layout.flags, be)?,
            entry: word(layout.entry)?,
            phoff: word(layout.phoff)?,
            phentsize: u64::from(r16(bytes, layout.phentsize, be)?),
            phnum: u64::from(r16(bytes, layout.phnum, be)?),
            layout,
        })
    }

    fn phdr(&self, bytes: &[u8], index: u64) -> Option<ElfProgramHeader> {
        let off_u64 = self.phoff.checked_add(index.checked_mul(self.phentsize)?)?;
        let off = usize::try_from(off_u64).ok()?; // HYGIENE: bounds-checked ELF offset
        let be = self.be;
        if self.is_64 {
            Some(ElfProgramHeader {
                p_type: r32(bytes, off, be)?,
                p_flags: r32(bytes, off.checked_add(4)?, be)?,
                p_offset: r64(bytes, off.checked_add(8)?, be)?,
                p_vaddr: r64(bytes, off.checked_add(16)?, be)?,
                p_filesz: r64(bytes, off.checked_add(32)?, be)?,
                p_memsz: r64(bytes, off.checked_add(40)?, be)?,
                p_align: r64(bytes, off.checked_add(48)?, be)?,
            })
        } else {
            Some(ElfProgramHeader {
                p_type: r32(bytes, off, be)?,
                p_offset: u64::from(r32(bytes, off.checked_add(4)?, be)?),
                p_vaddr: u64::from(r32(bytes, off.checked_add(8)?, be)?),
                p_filesz: u64::from(r32(bytes, off.checked_add(16)?, be)?),
                p_memsz: u64::from(r32(bytes, off.checked_add(20)?, be)?),
                p_flags: r32(bytes, off.checked_add(24)?, be)?,
                p_align: u64::from(r32(bytes, off.checked_add(28)?, be)?),
            })
        }
    }
}

fn r16(b: &[u8], off: usize, be: bool) -> Option<u16> {
    if be {
        crate::bytes::read_u16_be(b, off)
    } else {
        crate::bytes::read_u16_le(b, off)
    }
}

fn r32(b: &[u8], off: usize, be: bool) -> Option<u32> {
    if be {
        crate::bytes::read_u32_be(b, off)
    } else {
        crate::bytes::read_u32_le(b, off)
    }
}

fn r64(b: &[u8], off: usize, be: bool) -> Option<u64> {
    if be {
        crate::bytes::read_u64_be(b, off)
    } else {
        crate::bytes::read_u64_le(b, off)
    }
}
