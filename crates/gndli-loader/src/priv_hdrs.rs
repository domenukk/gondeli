// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly-typed container private-header inspection (ELF `PT_*`/`DT_*`, PE optional header and
//! data directories, and Mach-O `LC_*` load commands) for `gndli objdump -p`.
//!
//! Built on the workspace `object` crate with strict bounds and entry-count caps,
//! `#![forbid(unsafe_code)]`, and `wasm32-unknown-unknown` compatibility.

use core::fmt::Write as _;

use object::elf::{
    DT_AUXILIARY, DT_BIND_NOW, DT_DEBUG, DT_FILTER, DT_FINI, DT_FINI_ARRAY, DT_FINI_ARRAYSZ,
    DT_FLAGS, DT_FLAGS_1, DT_GNU_HASH, DT_HASH, DT_INIT, DT_INIT_ARRAY, DT_INIT_ARRAYSZ, DT_JMPREL,
    DT_NEEDED, DT_NULL, DT_PLTGOT, DT_PLTREL, DT_PLTRELSZ, DT_PREINIT_ARRAY, DT_PREINIT_ARRAYSZ,
    DT_REL, DT_RELA, DT_RELAENT, DT_RELASZ, DT_RELENT, DT_RELSZ, DT_RPATH, DT_RUNPATH, DT_SONAME,
    DT_STRSZ, DT_STRTAB, DT_SYMBOLIC, DT_SYMENT, DT_SYMTAB, DT_TEXTREL, DT_VERDEF, DT_VERDEFNUM,
    DT_VERNEED, DT_VERNEEDNUM, DT_VERSYM, PF_R, PF_W, PF_X, PT_DYNAMIC, PT_GNU_EH_FRAME,
    PT_GNU_PROPERTY, PT_GNU_RELRO, PT_GNU_STACK, PT_INTERP, PT_LOAD, PT_NOTE, PT_NULL, PT_PHDR,
    PT_SHLIB, PT_TLS,
};
use object::macho::{
    LC_BUILD_VERSION, LC_CODE_SIGNATURE, LC_DATA_IN_CODE, LC_DYLD_CHAINED_FIXUPS,
    LC_DYLD_ENVIRONMENT, LC_DYLD_EXPORTS_TRIE, LC_DYLD_INFO, LC_DYLD_INFO_ONLY,
    LC_DYLIB_CODE_SIGN_DRS, LC_DYSYMTAB, LC_ENCRYPTION_INFO, LC_ENCRYPTION_INFO_64,
    LC_FILESET_ENTRY, LC_FUNCTION_STARTS, LC_ID_DYLIB, LC_ID_DYLINKER, LC_LAZY_LOAD_DYLIB,
    LC_LINKER_OPTIMIZATION_HINT, LC_LINKER_OPTION, LC_LOAD_DYLIB, LC_LOAD_DYLINKER,
    LC_LOAD_UPWARD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_MAIN, LC_NOTE, LC_REEXPORT_DYLIB, LC_ROUTINES,
    LC_ROUTINES_64, LC_RPATH, LC_SEGMENT, LC_SEGMENT_64, LC_SEGMENT_SPLIT_INFO, LC_SOURCE_VERSION,
    LC_SYMTAB, LC_THREAD, LC_UNIXTHREAD, LC_UUID, LC_VERSION_MIN_IPHONEOS, LC_VERSION_MIN_MACOSX,
    LC_VERSION_MIN_TVOS, LC_VERSION_MIN_WATCHOS,
};
use object::pe::{
    IMAGE_SUBSYSTEM_EFI_APPLICATION, IMAGE_SUBSYSTEM_EFI_BOOT_SERVICE_DRIVER,
    IMAGE_SUBSYSTEM_EFI_ROM, IMAGE_SUBSYSTEM_EFI_RUNTIME_DRIVER, IMAGE_SUBSYSTEM_NATIVE,
    IMAGE_SUBSYSTEM_POSIX_CUI, IMAGE_SUBSYSTEM_WINDOWS_BOOT_APPLICATION,
    IMAGE_SUBSYSTEM_WINDOWS_CUI, IMAGE_SUBSYSTEM_WINDOWS_GUI,
};
use object::read::elf::{
    Dyn as ElfDyn, ElfFile, FileHeader as ElfFileHeader, ProgramHeader as ElfProgramHeaderTrait,
};
use object::read::macho::{LoadCommandData, LoadCommandVariant, MachHeader, MachOFile};
use object::read::pe::{ImageNtHeaders, ImageOptionalHeader, PeFile};
use object::{Endian, Endianness as ObjEndian, File, LittleEndian as LE, Object, StringTable};
use serde::{Deserialize, Serialize};

use crate::detect::detect_format;
use crate::elf_extra::{validate_elf_program_headers, validate_macho_header};
use crate::error::LoaderError;
use crate::recipe::BinaryFormat;

/// Maximum ELF program headers or dynamic entries decoded per container.
const MAX_ELF_ENTRIES: usize = 65_536;

/// GNU SFrame unwind segment type (`PT_GNU_SFRAME`, omitted from `object::elf` 0.36).
const PT_GNU_SFRAME: u32 = 0x6474_e554;

/// Total byte size of packed relative relocations (`DT_RELRSZ`, omitted from `object::elf` 0.36).
const DT_RELRSZ: u32 = 35;

/// Address of packed relative relocations (`DT_RELR`, omitted from `object::elf` 0.36).
const DT_RELR: u32 = 36;

/// Entry size of packed relative relocations (`DT_RELRENT`, omitted from `object::elf` 0.36).
const DT_RELRENT: u32 = 37;

/// Maximum string length decoded for ELF `PT_INTERP` / `DT_*` or Mach-O `LC_*` strings.
const MAX_HEADER_STRING_BYTES: usize = 4_096;

/// Maximum PE optional-header data directories inspected.
const MAX_PE_DATA_DIRECTORIES: usize = 16;

/// Maximum Mach-O load commands inspected per container.
const MAX_MACHO_LOAD_COMMANDS: usize = 65_536;

/// Canonical PE optional-header data-directory names indexed `0..16`.
const PE_DATA_DIR_NAMES: [&str; MAX_PE_DATA_DIRECTORIES] = [
    "Export",
    "Import",
    "Resource",
    "Exception",
    "Security",
    "BaseReloc",
    "Debug",
    "Architecture",
    "GlobalPtr",
    "TLS",
    "LoadConfig",
    "BoundImport",
    "IAT",
    "DelayImport",
    "ComDescriptor",
    "Reserved",
];

/// Container-specific private headers returned by [`inspect_private_headers`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum PrivateHeaders {
    /// ELF32 or ELF64 program headers (`PT_*`) and dynamic entries (`DT_*`).
    Elf(ElfPrivateHeaders),
    /// PE32 or PE32+ optional header and data directory entries.
    Pe(PePrivateHeaders),
    /// Mach-O 32-bit or 64-bit load commands (`LC_*`).
    MachO(MachoPrivateHeaders),
}

/// ELF32/ELF64 private headers: program headers and dynamic section entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfPrivateHeaders {
    /// `true` for ELF64, `false` for ELF32.
    pub is_64: bool,
    /// `true` for little-endian (`ELFDATA2LSB`), `false` for big-endian (`ELFDATA2MSB`).
    pub is_little_endian: bool,
    /// Program headers (`PT_*`) in table order (capped at `65_536`).
    pub program_headers: Vec<ElfProgramHeader>,
    /// Dynamic entries (`DT_*`, stopping before `DT_NULL`, capped at `65_536`).
    pub dynamic: Vec<ElfDynamicEntry>,
}

/// Single ELF program header (`Elf32_Phdr` / `Elf64_Phdr`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfProgramHeader {
    /// Canonical `PT_*` name (without the `PT_` prefix) or hex tag for unknown types.
    pub kind: String,
    /// Raw `p_type` field.
    pub p_type: u32,
    /// Raw `p_flags` bitmask (`PF_R | PF_W | PF_X`).
    pub flags: u32,
    /// Three-character human-readable permission string (e.g. `"r-x"`).
    pub flags_str: String,
    /// File offset (`p_offset`).
    pub offset: u64,
    /// Virtual address (`p_vaddr`).
    pub vaddr: u64,
    /// Physical address (`p_paddr`).
    pub paddr: u64,
    /// Size in file image (`p_filesz`).
    pub filesz: u64,
    /// Size in memory image (`p_memsz`).
    pub memsz: u64,
    /// Segment alignment (`p_align`).
    pub align: u64,
    /// Decoded interpreter path for `PT_INTERP` when present and in bounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpreter: Option<String>,
}

/// Single ELF dynamic section entry (`Elf32_Dyn` / `Elf64_Dyn`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfDynamicEntry {
    /// Canonical `DT_*` name (without the `DT_` prefix) or hex tag for unknown entries.
    pub tag_name: String,
    /// Raw `d_tag` value.
    pub tag: u64,
    /// Raw `d_val` / `d_ptr` value.
    pub value: u64,
    /// Resolved string from `.dynstr` for string-valued tags (`NEEDED`, `SONAME`, `RPATH`,
    /// `RUNPATH`, `AUXILIARY`, `FILTER`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub string_value: Option<String>,
}

/// PE32/PE32+ private headers: optional header and data directories.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PePrivateHeaders {
    /// `true` for PE32+ (64-bit), `false` for PE32 (32-bit).
    pub is_64: bool,
    /// Parsed `IMAGE_OPTIONAL_HEADER32` / `IMAGE_OPTIONAL_HEADER64`.
    pub optional_header: PeOptionalHeader,
    /// Optional-header `IMAGE_DATA_DIRECTORY` table (up to 16 entries).
    pub data_directories: Vec<PeDataDirectory>,
}

/// Strongly-typed PE32/PE32+ optional header fields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeOptionalHeader {
    /// Optional-header magic (`0x010b` for PE32, `0x020b` for PE32+).
    pub magic: u16,
    /// Major linker version.
    pub major_linker_version: u8,
    /// Minor linker version.
    pub minor_linker_version: u8,
    /// Size of `.text` / code sections in bytes.
    pub size_of_code: u32,
    /// Size of initialized data in bytes.
    pub size_of_initialized_data: u32,
    /// Size of uninitialized data in bytes.
    pub size_of_uninitialized_data: u32,
    /// Entry-point RVA (`AddressOfEntryPoint`).
    pub address_of_entry_point: u32,
    /// Base-of-code RVA.
    pub base_of_code: u32,
    /// Base-of-data RVA (PE32 only; `None` for PE32+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_of_data: Option<u32>,
    /// Preferred image load address (`ImageBase`).
    pub image_base: u64,
    /// In-memory section alignment in bytes.
    pub section_alignment: u32,
    /// On-disk section alignment in bytes.
    pub file_alignment: u32,
    /// Major minimum OS version.
    pub major_os_version: u16,
    /// Minor minimum OS version.
    pub minor_os_version: u16,
    /// Major image version.
    pub major_image_version: u16,
    /// Minor image version.
    pub minor_image_version: u16,
    /// Major subsystem version.
    pub major_subsystem_version: u16,
    /// Minor subsystem version.
    pub minor_subsystem_version: u16,
    /// Total in-memory image size in bytes (`SizeOfImage`).
    pub size_of_image: u32,
    /// Combined size of headers rounded to `file_alignment`.
    pub size_of_headers: u32,
    /// Image checksum (`CheckSum`).
    pub check_sum: u32,
    /// Raw Windows subsystem code (`Subsystem`).
    pub subsystem: u16,
    /// Canonical subsystem name (e.g. `"WINDOWS_CUI"`).
    pub subsystem_name: String,
    /// Raw `DllCharacteristics` bitmask.
    pub dll_characteristics: u16,
    /// Reserved stack size in bytes.
    pub size_of_stack_reserve: u64,
    /// Initial committed stack size in bytes.
    pub size_of_stack_commit: u64,
    /// Reserved heap size in bytes.
    pub size_of_heap_reserve: u64,
    /// Initial committed heap size in bytes.
    pub size_of_heap_commit: u64,
    /// Reserved `LoaderFlags` field.
    pub loader_flags: u32,
    /// Declared `NumberOfRvaAndSizes`.
    pub number_of_rva_and_sizes: u32,
}

/// Single PE `IMAGE_DATA_DIRECTORY` entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeDataDirectory {
    /// Zero-based directory index (`0..16`).
    pub index: u16,
    /// Canonical directory label (e.g. `"Import"`, `"Export"`).
    pub name: String,
    /// Relative virtual address (`VirtualAddress`).
    pub virtual_address: u32,
    /// Directory byte size (`Size`).
    pub size: u32,
}

/// Mach-O 32-bit/64-bit private headers: header flags and `LC_*` load commands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachoPrivateHeaders {
    /// `true` for 64-bit Mach-O, `false` for 32-bit Mach-O.
    pub is_64: bool,
    /// `true` for little-endian Mach-O, `false` for big-endian Mach-O.
    pub is_little_endian: bool,
    /// Raw `filetype` field (e.g. `MH_EXECUTE`, `MH_DYLIB`).
    pub file_type: u32,
    /// Raw header `flags` bitmask.
    pub flags: u32,
    /// Load commands in header order (capped at `65_536`).
    pub load_commands: Vec<MachoLoadCommand>,
}

/// Single Mach-O load command (`LC_*`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachoLoadCommand {
    /// Zero-based load-command index.
    pub index: usize,
    /// Raw `cmd` value (including `LC_REQ_DYLD` when set).
    pub cmd: u32,
    /// Canonical `LC_*` name or hex identifier for unknown commands.
    pub name: String,
    /// Total command size in bytes (`cmdsize`).
    pub cmdsize: u32,
    /// Optional concise summary detail (e.g. segment name, dylib path, UUID, entry offset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Inspect container-specific private headers from raw ELF, PE, or Mach-O `bytes`.
///
/// Returns [`LoaderError::EmptyInput`] for empty slices, [`LoaderError::UnsupportedFormat`] for
/// raw or non-ELF/PE/Mach-O containers, and [`LoaderError::Parse`] on malformed headers.
pub fn inspect_private_headers(bytes: &[u8]) -> Result<PrivateHeaders, LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let sniffed = detect_format(bytes);
    if sniffed == BinaryFormat::Elf {
        validate_elf_program_headers(bytes)?;
    } else if sniffed == BinaryFormat::MachO {
        validate_macho_header(bytes)?;
    } else if matches!(sniffed, BinaryFormat::Raw | BinaryFormat::Unknown) {
        return Err(LoaderError::UnsupportedFormat {
            format: sniffed,
            reason: "private headers are only supported for ELF, PE, and Mach-O containers"
                .to_string(),
        });
    }

    let file = File::parse(bytes).map_err(|err| LoaderError::Parse {
        format: sniffed,
        reason: err.to_string(),
    })?;

    match file {
        File::Elf32(elf) => Ok(PrivateHeaders::Elf(inspect_elf(&elf, bytes, false)?)),
        File::Elf64(elf) => Ok(PrivateHeaders::Elf(inspect_elf(&elf, bytes, true)?)),
        File::Pe32(pe) => Ok(PrivateHeaders::Pe(inspect_pe(&pe, false))),
        File::Pe64(pe) => Ok(PrivateHeaders::Pe(inspect_pe(&pe, true))),
        File::MachO32(macho) => Ok(PrivateHeaders::MachO(inspect_macho(&macho, false)?)),
        File::MachO64(macho) => Ok(PrivateHeaders::MachO(inspect_macho(&macho, true)?)),
        _ => Err(LoaderError::UnsupportedFormat {
            format: sniffed,
            reason: "private headers are only supported for ELF, PE, and Mach-O containers"
                .to_string(),
        }),
    }
}

#[derive(Clone, Copy)]
struct ElfLoadSpan {
    vaddr: u64,
    filesz: u64,
    offset: u64,
}

fn inspect_elf<Elf: ElfFileHeader>(
    elf: &ElfFile<'_, Elf>,
    bytes: &[u8],
    is_64: bool,
) -> Result<ElfPrivateHeaders, LoaderError> {
    let endian = elf.endian();
    let phdrs = elf.elf_program_headers();
    let count = phdrs.len().min(MAX_ELF_ENTRIES);
    let mut program_headers = Vec::with_capacity(count);
    let mut load_spans = Vec::new();

    for ph in phdrs.iter().take(MAX_ELF_ENTRIES) {
        let p_type = ph.p_type(endian);
        let flags = ph.p_flags(endian);
        let offset = ph.p_offset(endian).into();
        let vaddr = ph.p_vaddr(endian).into();
        let paddr = ph.p_paddr(endian).into();
        let filesz = ph.p_filesz(endian).into();
        let memsz = ph.p_memsz(endian).into();
        let align = ph.p_align(endian).into();

        if p_type == PT_LOAD && filesz > 0 {
            load_spans.push(ElfLoadSpan {
                vaddr,
                filesz,
                offset,
            });
        }
        let interpreter = if p_type == PT_INTERP {
            read_bounded_cstr_at(bytes, offset, filesz)
        } else {
            None
        };

        program_headers.push(ElfProgramHeader {
            kind: elf_pt_name(p_type),
            p_type,
            flags,
            flags_str: elf_pf_string(flags),
            offset,
            vaddr,
            paddr,
            filesz,
            memsz,
            align,
            interpreter,
        });
    }

    let dynamic = collect_elf_dynamic(elf, bytes, &load_spans)?;
    Ok(ElfPrivateHeaders {
        is_64,
        is_little_endian: elf.endianness() == ObjEndian::Little,
        program_headers,
        dynamic,
    })
}

struct ElfDynamicTable<'a, D> {
    entries: &'a [D],
    strtab: Option<StringTable<'a>>,
}

fn collect_elf_dynamic<Elf: ElfFileHeader>(
    elf: &ElfFile<'_, Elf>,
    bytes: &[u8],
    load_spans: &[ElfLoadSpan],
) -> Result<Vec<ElfDynamicEntry>, LoaderError> {
    let endian = elf.endian();
    let sections = elf.elf_section_table();
    let table = match sections.dynamic(endian, bytes) {
        Ok(Some((entries, str_idx))) => {
            let strtab = match sections.strings(endian, bytes, str_idx) {
                Ok(tbl) => Some(tbl),
                Err(_err) => resolve_dynstr_from_phdrs(endian, entries, bytes, load_spans),
            };
            ElfDynamicTable { entries, strtab }
        }
        Ok(None) => match collect_elf_dynamic_from_phdrs(elf, bytes, load_spans)? {
            Some(found) => found,
            None => return Ok(Vec::new()),
        },
        Err(_err) => match collect_elf_dynamic_from_phdrs(elf, bytes, load_spans)? {
            Some(found) => found,
            None => return Ok(Vec::new()),
        },
    };

    let mut out = Vec::new();
    for entry in table.entries.iter().take(MAX_ELF_ENTRIES) {
        let tag = entry.d_tag(endian).into();
        if tag == u64::from(DT_NULL) {
            break;
        }
        let value = entry.d_val(endian).into();
        let string_value = if entry.is_string(endian) {
            table
                .strtab
                .and_then(|tbl| match entry.string(endian, tbl) {
                    Ok(raw) => {
                        let capped = &raw[..raw.len().min(MAX_HEADER_STRING_BYTES)];
                        Some(String::from_utf8_lossy(capped).into_owned())
                    }
                    Err(_err) => None,
                })
        } else {
            None
        };
        out.push(ElfDynamicEntry {
            tag_name: elf_dt_name(tag),
            tag,
            value,
            string_value,
        });
    }
    Ok(out)
}

fn collect_elf_dynamic_from_phdrs<'a, Elf: ElfFileHeader>(
    elf: &'a ElfFile<'a, Elf>,
    bytes: &'a [u8],
    load_spans: &[ElfLoadSpan],
) -> Result<Option<ElfDynamicTable<'a, Elf::Dyn>>, LoaderError> {
    let endian = elf.endian();
    for ph in elf.elf_program_headers().iter().take(MAX_ELF_ENTRIES) {
        if ph.p_type(endian) != PT_DYNAMIC {
            continue;
        }
        let parsed = ph
            .dynamic(endian, bytes)
            .map_err(|err| LoaderError::Parse {
                format: BinaryFormat::Elf,
                reason: format!("invalid PT_DYNAMIC table: {err}"),
            })?;
        let Some(entries) = parsed else {
            return Ok(None);
        };
        let strtab = resolve_dynstr_from_phdrs(endian, entries, bytes, load_spans);
        return Ok(Some(ElfDynamicTable { entries, strtab }));
    }
    Ok(None)
}

fn resolve_dynstr_from_phdrs<'a, E: Endian, D: ElfDyn<Endian = E>>(
    endian: E,
    entries: &[D],
    bytes: &'a [u8],
    load_spans: &[ElfLoadSpan],
) -> Option<StringTable<'a>> {
    let mut strtab_va: Option<u64> = None;
    let mut strsz: Option<u64> = None;
    for entry in entries.iter().take(MAX_ELF_ENTRIES) {
        let tag = entry.d_tag(endian).into();
        if tag == u64::from(DT_NULL) {
            break;
        }
        if tag == u64::from(DT_STRTAB) {
            strtab_va = Some(entry.d_val(endian).into());
        } else if tag == u64::from(DT_STRSZ) {
            strsz = Some(entry.d_val(endian).into());
        }
    }
    let va = strtab_va?;
    let size = strsz?;
    for span in load_spans {
        let Some(end_va) = span.vaddr.checked_add(span.filesz) else {
            continue;
        };
        if va >= span.vaddr && va < end_va {
            let rel = va - span.vaddr;
            let file_off = span.offset.checked_add(rel)?;
            let avail = span.filesz - rel;
            let take = size.min(avail);
            let Ok(start) = usize::try_from(file_off) else {
                return None;
            };
            let Ok(len) = usize::try_from(take) else {
                return None;
            };
            let end = start.checked_add(len)?;
            if end <= bytes.len() {
                return Some(StringTable::new(bytes, start as u64, end as u64));
            }
        }
    }
    None
}

fn read_bounded_cstr_at(bytes: &[u8], offset: u64, filesz: u64) -> Option<String> {
    let Ok(start) = usize::try_from(offset) else {
        return None;
    };
    let Ok(len) = usize::try_from(filesz) else {
        return None;
    };
    let capped = len.min(MAX_HEADER_STRING_BYTES);
    let end = start.checked_add(capped)?;
    let slice = bytes.get(start..end)?;
    let nul_pos = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    Some(String::from_utf8_lossy(&slice[..nul_pos]).into_owned())
}

fn elf_pf_string(flags: u32) -> String {
    let mut s = String::with_capacity(3);
    s.push(if (flags & PF_R) != 0 { 'r' } else { '-' });
    s.push(if (flags & PF_W) != 0 { 'w' } else { '-' });
    s.push(if (flags & PF_X) != 0 { 'x' } else { '-' });
    s
}

fn elf_pt_name(p_type: u32) -> String {
    let known = match p_type {
        PT_NULL => Some("NULL"),
        PT_LOAD => Some("LOAD"),
        PT_DYNAMIC => Some("DYNAMIC"),
        PT_INTERP => Some("INTERP"),
        PT_NOTE => Some("NOTE"),
        PT_SHLIB => Some("SHLIB"),
        PT_PHDR => Some("PHDR"),
        PT_TLS => Some("TLS"),
        PT_GNU_EH_FRAME => Some("GNU_EH_FRAME"),
        PT_GNU_STACK => Some("GNU_STACK"),
        PT_GNU_RELRO => Some("GNU_RELRO"),
        PT_GNU_PROPERTY => Some("GNU_PROPERTY"),
        PT_GNU_SFRAME => Some("GNU_SFRAME"),
        _ => None,
    };
    match known {
        Some(name) => name.to_string(),
        None => format!("0x{p_type:08x}"),
    }
}

fn elf_dt_name(tag: u64) -> String {
    let Ok(tag32) = u32::try_from(tag) else {
        return format!("0x{tag:x}");
    };
    let known = match tag32 {
        DT_NEEDED => Some("NEEDED"),
        DT_PLTRELSZ => Some("PLTRELSZ"),
        DT_PLTGOT => Some("PLTGOT"),
        DT_HASH => Some("HASH"),
        DT_STRTAB => Some("STRTAB"),
        DT_SYMTAB => Some("SYMTAB"),
        DT_RELA => Some("RELA"),
        DT_RELASZ => Some("RELASZ"),
        DT_RELAENT => Some("RELAENT"),
        DT_STRSZ => Some("STRSZ"),
        DT_SYMENT => Some("SYMENT"),
        DT_INIT => Some("INIT"),
        DT_FINI => Some("FINI"),
        DT_SONAME => Some("SONAME"),
        DT_RPATH => Some("RPATH"),
        DT_SYMBOLIC => Some("SYMBOLIC"),
        DT_REL => Some("REL"),
        DT_RELSZ => Some("RELSZ"),
        DT_RELENT => Some("RELENT"),
        DT_PLTREL => Some("PLTREL"),
        DT_DEBUG => Some("DEBUG"),
        DT_TEXTREL => Some("TEXTREL"),
        DT_JMPREL => Some("JMPREL"),
        DT_BIND_NOW => Some("BIND_NOW"),
        DT_INIT_ARRAY => Some("INIT_ARRAY"),
        DT_FINI_ARRAY => Some("FINI_ARRAY"),
        DT_INIT_ARRAYSZ => Some("INIT_ARRAYSZ"),
        DT_FINI_ARRAYSZ => Some("FINI_ARRAYSZ"),
        DT_RUNPATH => Some("RUNPATH"),
        DT_FLAGS => Some("FLAGS"),
        DT_PREINIT_ARRAY => Some("PREINIT_ARRAY"),
        DT_PREINIT_ARRAYSZ => Some("PREINIT_ARRAYSZ"),
        DT_RELRSZ => Some("RELRSZ"),
        DT_RELR => Some("RELR"),
        DT_RELRENT => Some("RELRENT"),
        DT_GNU_HASH => Some("GNU_HASH"),
        DT_VERSYM => Some("VERSYM"),
        DT_FLAGS_1 => Some("FLAGS_1"),
        DT_VERDEF => Some("VERDEF"),
        DT_VERDEFNUM => Some("VERDEFNUM"),
        DT_VERNEED => Some("VERNEED"),
        DT_VERNEEDNUM => Some("VERNEEDNUM"),
        DT_AUXILIARY => Some("AUXILIARY"),
        DT_FILTER => Some("FILTER"),
        _ => None,
    };
    match known {
        Some(name) => name.to_string(),
        None => format!("0x{tag:x}"),
    }
}

fn inspect_pe<Pe: ImageNtHeaders>(pe: &PeFile<'_, Pe>, is_64: bool) -> PePrivateHeaders {
    let opt = pe.nt_headers().optional_header();
    let subsystem = opt.subsystem();
    let optional_header = PeOptionalHeader {
        magic: opt.magic(),
        major_linker_version: opt.major_linker_version(),
        minor_linker_version: opt.minor_linker_version(),
        size_of_code: opt.size_of_code(),
        size_of_initialized_data: opt.size_of_initialized_data(),
        size_of_uninitialized_data: opt.size_of_uninitialized_data(),
        address_of_entry_point: opt.address_of_entry_point(),
        base_of_code: opt.base_of_code(),
        base_of_data: opt.base_of_data(),
        image_base: opt.image_base(),
        section_alignment: opt.section_alignment(),
        file_alignment: opt.file_alignment(),
        major_os_version: opt.major_operating_system_version(),
        minor_os_version: opt.minor_operating_system_version(),
        major_image_version: opt.major_image_version(),
        minor_image_version: opt.minor_image_version(),
        major_subsystem_version: opt.major_subsystem_version(),
        minor_subsystem_version: opt.minor_subsystem_version(),
        size_of_image: opt.size_of_image(),
        size_of_headers: opt.size_of_headers(),
        check_sum: opt.check_sum(),
        subsystem,
        subsystem_name: pe_subsystem_name(subsystem),
        dll_characteristics: opt.dll_characteristics(),
        size_of_stack_reserve: opt.size_of_stack_reserve(),
        size_of_stack_commit: opt.size_of_stack_commit(),
        size_of_heap_reserve: opt.size_of_heap_reserve(),
        size_of_heap_commit: opt.size_of_heap_commit(),
        loader_flags: opt.loader_flags(),
        number_of_rva_and_sizes: opt.number_of_rva_and_sizes(),
    };

    let dirs = pe.data_directories();
    let mut data_directories = Vec::with_capacity(MAX_PE_DATA_DIRECTORIES);
    for (idx, &name) in PE_DATA_DIR_NAMES.iter().enumerate() {
        let Some(dir) = dirs.get(idx) else {
            break;
        };
        data_directories.push(PeDataDirectory {
            index: idx as u16,
            name: name.to_string(),
            virtual_address: dir.virtual_address.get(LE),
            size: dir.size.get(LE),
        });
    }

    PePrivateHeaders {
        is_64,
        optional_header,
        data_directories,
    }
}

fn pe_subsystem_name(subsystem: u16) -> String {
    let known = match subsystem {
        IMAGE_SUBSYSTEM_NATIVE => Some("NATIVE"),
        IMAGE_SUBSYSTEM_WINDOWS_GUI => Some("WINDOWS_GUI"),
        IMAGE_SUBSYSTEM_WINDOWS_CUI => Some("WINDOWS_CUI"),
        IMAGE_SUBSYSTEM_POSIX_CUI => Some("POSIX_CUI"),
        IMAGE_SUBSYSTEM_EFI_APPLICATION => Some("EFI_APPLICATION"),
        IMAGE_SUBSYSTEM_EFI_BOOT_SERVICE_DRIVER => Some("EFI_BOOT_SERVICE_DRIVER"),
        IMAGE_SUBSYSTEM_EFI_RUNTIME_DRIVER => Some("EFI_RUNTIME_DRIVER"),
        IMAGE_SUBSYSTEM_EFI_ROM => Some("EFI_ROM"),
        IMAGE_SUBSYSTEM_WINDOWS_BOOT_APPLICATION => Some("WINDOWS_BOOT_APPLICATION"),
        _ => None,
    };
    match known {
        Some(name) => name.to_string(),
        None => format!("SUBSYSTEM_{subsystem}"),
    }
}

fn inspect_macho<Mach: MachHeader>(
    macho: &MachOFile<'_, Mach>,
    is_64: bool,
) -> Result<MachoPrivateHeaders, LoaderError> {
    let endian = macho.endian();
    let header = macho.macho_header();
    let mut iter = macho
        .macho_load_commands()
        .map_err(|err| LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: err.to_string(),
        })?;
    let mut load_commands = Vec::new();
    for index in 0..MAX_MACHO_LOAD_COMMANDS {
        let Some(lc) = iter.next().map_err(|err| LoaderError::Parse {
            format: BinaryFormat::MachO,
            reason: err.to_string(),
        })?
        else {
            break;
        };
        let cmd = lc.cmd();
        let cmdsize = lc.cmdsize();
        let detail = macho_lc_detail(endian, lc);
        load_commands.push(MachoLoadCommand {
            index,
            cmd,
            name: macho_lc_name(cmd),
            cmdsize,
            detail,
        });
    }
    Ok(MachoPrivateHeaders {
        is_64,
        is_little_endian: macho.endianness() == ObjEndian::Little,
        file_type: header.filetype(endian),
        flags: header.flags(endian),
        load_commands,
    })
}

fn macho_lc_detail<E: Endian>(endian: E, lc: LoadCommandData<'_, E>) -> Option<String> {
    let variant = match lc.variant() {
        Ok(v) => v,
        Err(_err) => return None,
    };
    match variant {
        LoadCommandVariant::Segment32(seg, _sections) => Some(format!(
            "segname={} vmaddr={:#x} vmsize={:#x}",
            cstr_bytes(&seg.segname),
            seg.vmaddr.get(endian),
            seg.vmsize.get(endian),
        )),
        LoadCommandVariant::Segment64(seg, _sections) => Some(format!(
            "segname={} vmaddr={:#x} vmsize={:#x}",
            cstr_bytes(&seg.segname),
            seg.vmaddr.get(endian),
            seg.vmsize.get(endian),
        )),
        LoadCommandVariant::Dylib(d) | LoadCommandVariant::IdDylib(d) => {
            lc_str_string(endian, lc, d.dylib.name)
        }
        LoadCommandVariant::LoadDylinker(d)
        | LoadCommandVariant::IdDylinker(d)
        | LoadCommandVariant::DyldEnvironment(d) => lc_str_string(endian, lc, d.name),
        LoadCommandVariant::Rpath(r) => lc_str_string(endian, lc, r.path),
        LoadCommandVariant::Uuid(u) => Some(format_uuid(&u.uuid)),
        LoadCommandVariant::EntryPoint(ep) => Some(format!(
            "entryoff={:#x} stacksize={:#x}",
            ep.entryoff.get(endian),
            ep.stacksize.get(endian),
        )),
        LoadCommandVariant::Symtab(st) => Some(format!(
            "symoff={:#x} nsyms={} stroff={:#x} strsize={:#x}",
            st.symoff.get(endian),
            st.nsyms.get(endian),
            st.stroff.get(endian),
            st.strsize.get(endian),
        )),
        LoadCommandVariant::LinkeditData(ld) => Some(format!(
            "dataoff={:#x} datasize={:#x}",
            ld.dataoff.get(endian),
            ld.datasize.get(endian),
        )),
        LoadCommandVariant::BuildVersion(bv) => Some(format!(
            "platform={} minos={:#x} sdk={:#x}",
            bv.platform.get(endian),
            bv.minos.get(endian),
            bv.sdk.get(endian),
        )),
        _ => None,
    }
}

fn lc_str_string<E: Endian>(
    endian: E,
    lc: LoadCommandData<'_, E>,
    s: object::macho::LcStr<E>,
) -> Option<String> {
    match lc.string(endian, s) {
        Ok(raw) => Some(cstr_bytes(raw)),
        Err(_err) => None,
    }
}

fn cstr_bytes(raw: &[u8]) -> String {
    let capped = &raw[..raw.len().min(MAX_HEADER_STRING_BYTES)];
    let nul = capped.iter().position(|&b| b == 0).unwrap_or(capped.len());
    String::from_utf8_lossy(&capped[..nul]).into_owned()
}

fn format_uuid(uuid: &[u8; 16]) -> String {
    let mut out = String::with_capacity(36);
    for (idx, &byte) in uuid.iter().enumerate() {
        if matches!(idx, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        let _w = write!(out, "{byte:02X}");
    }
    out
}

fn macho_lc_name(cmd: u32) -> String {
    let known = match cmd {
        LC_SEGMENT => Some("LC_SEGMENT"),
        LC_SYMTAB => Some("LC_SYMTAB"),
        LC_THREAD => Some("LC_THREAD"),
        LC_UNIXTHREAD => Some("LC_UNIXTHREAD"),
        LC_DYSYMTAB => Some("LC_DYSYMTAB"),
        LC_LOAD_DYLIB => Some("LC_LOAD_DYLIB"),
        LC_ID_DYLIB => Some("LC_ID_DYLIB"),
        LC_LOAD_DYLINKER => Some("LC_LOAD_DYLINKER"),
        LC_ID_DYLINKER => Some("LC_ID_DYLINKER"),
        LC_ROUTINES => Some("LC_ROUTINES"),
        LC_LOAD_WEAK_DYLIB => Some("LC_LOAD_WEAK_DYLIB"),
        LC_SEGMENT_64 => Some("LC_SEGMENT_64"),
        LC_ROUTINES_64 => Some("LC_ROUTINES_64"),
        LC_UUID => Some("LC_UUID"),
        LC_RPATH => Some("LC_RPATH"),
        LC_CODE_SIGNATURE => Some("LC_CODE_SIGNATURE"),
        LC_SEGMENT_SPLIT_INFO => Some("LC_SEGMENT_SPLIT_INFO"),
        LC_REEXPORT_DYLIB => Some("LC_REEXPORT_DYLIB"),
        LC_LAZY_LOAD_DYLIB => Some("LC_LAZY_LOAD_DYLIB"),
        LC_ENCRYPTION_INFO => Some("LC_ENCRYPTION_INFO"),
        LC_DYLD_INFO => Some("LC_DYLD_INFO"),
        LC_DYLD_INFO_ONLY => Some("LC_DYLD_INFO_ONLY"),
        LC_LOAD_UPWARD_DYLIB => Some("LC_LOAD_UPWARD_DYLIB"),
        LC_VERSION_MIN_MACOSX => Some("LC_VERSION_MIN_MACOSX"),
        LC_VERSION_MIN_IPHONEOS => Some("LC_VERSION_MIN_IPHONEOS"),
        LC_FUNCTION_STARTS => Some("LC_FUNCTION_STARTS"),
        LC_DYLD_ENVIRONMENT => Some("LC_DYLD_ENVIRONMENT"),
        LC_MAIN => Some("LC_MAIN"),
        LC_DATA_IN_CODE => Some("LC_DATA_IN_CODE"),
        LC_SOURCE_VERSION => Some("LC_SOURCE_VERSION"),
        LC_DYLIB_CODE_SIGN_DRS => Some("LC_DYLIB_CODE_SIGN_DRS"),
        LC_ENCRYPTION_INFO_64 => Some("LC_ENCRYPTION_INFO_64"),
        LC_LINKER_OPTION => Some("LC_LINKER_OPTION"),
        LC_LINKER_OPTIMIZATION_HINT => Some("LC_LINKER_OPTIMIZATION_HINT"),
        LC_VERSION_MIN_TVOS => Some("LC_VERSION_MIN_TVOS"),
        LC_VERSION_MIN_WATCHOS => Some("LC_VERSION_MIN_WATCHOS"),
        LC_NOTE => Some("LC_NOTE"),
        LC_BUILD_VERSION => Some("LC_BUILD_VERSION"),
        LC_DYLD_EXPORTS_TRIE => Some("LC_DYLD_EXPORTS_TRIE"),
        LC_DYLD_CHAINED_FIXUPS => Some("LC_DYLD_CHAINED_FIXUPS"),
        LC_FILESET_ENTRY => Some("LC_FILESET_ENTRY"),
        _ => None,
    };
    match known {
        Some(name) => name.to_string(),
        None => format!("LC_0x{cmd:08x}"),
    }
}
