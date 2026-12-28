//! Synthetic debug-only ELF emitter: `.symtab` function symbols plus a DWARF v4 `.debug_line`
//! program mapping recovered function addresses to lines of a (decompiled) source file.
//!
//! The output is a minimal, section-header-only ELF32/ELF64 (little or big endian) object
//! suitable for `gdb`'s `add-symbol-file` / `symbol-file`. `.text` is `SHT_NOBITS`, so the
//! object carries no code bytes. All inputs are validated up front and every size/offset
//! computation is overflow-checked; malformed input yields a typed [`SynthDwarfError`].

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use crate::print_c::SourceMap;

// ---------------------------------------------------------------------------------------------
// ELF constants
// ---------------------------------------------------------------------------------------------

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const EI_NIDENT: usize = 16;
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const EV_CURRENT: u8 = 1;
const ELFOSABI_NONE: u8 = 0;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;

const EM_386: u16 = 3;
const EM_MIPS: u16 = 8;
const EM_PPC: u16 = 20;
const EM_PPC64: u16 = 21;
const EM_ARM: u16 = 40;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const EM_RISCV: u16 = 243;

const ELF32_EHDR_SIZE: u16 = 52;
const ELF64_EHDR_SIZE: u16 = 64;
const ELF32_SHDR_SIZE: u16 = 40;
const ELF64_SHDR_SIZE: u16 = 64;
const ELF32_SYM_SIZE: u64 = 16;
const ELF64_SYM_SIZE: u64 = 24;
const ELF32_WORD_ALIGN: u64 = 4;
const ELF64_WORD_ALIGN: u64 = 8;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_NOBITS: u32 = 8;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHN_UNDEF: u16 = 0;
const SHN_ABS: u16 = 0xfff1;
const BYTE_ALIGN: u64 = 1;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STT_NOTYPE: u8 = 0;
const STT_FUNC: u8 = 2;
const STT_FILE: u8 = 4;
const ST_BIND_SHIFT: u32 = 4;
const STV_DEFAULT: u8 = 0;

/// Section indices in emission order: null, `.text`, `.debug_line`, `.symtab`, `.strtab`,
/// `.shstrtab`.
const SEC_TEXT: u16 = 1;
const SEC_STRTAB: u16 = 4;
const SEC_SHSTRTAB: u16 = 5;
const SECTION_COUNT: u16 = 6;
/// `.symtab` holds the null symbol and the `STT_FILE` symbol before the first global.
const FIRST_GLOBAL_SYM: u32 = 2;

// ---------------------------------------------------------------------------------------------
// DWARF constants
// ---------------------------------------------------------------------------------------------

const DWARF_LINE_VERSION: u16 = 4;
const DWARF_MIN_INST_LENGTH: u8 = 1;
const DWARF_MAX_OPS_PER_INST: u8 = 1;
const DWARF_DEFAULT_IS_STMT: u8 = 1;
const DWARF_LINE_BASE: i8 = -5;
const DWARF_LINE_RANGE: u8 = 14;
const DWARF_OPCODE_BASE: u8 = 13;
/// Operand counts of standard opcodes `1..DWARF_OPCODE_BASE` (DWARF v4 §6.2.5.2).
const DWARF_STD_OPCODE_LENGTHS: [u8; 12] = [0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1];
/// Initial value of the `line` state-machine register.
const DWARF_INITIAL_LINE: i64 = 1;
/// Size of `unit_length` (32-bit DWARF format).
const DWARF_UNIT_LENGTH_SIZE: usize = 4;
/// Fixed one-byte header fields after `header_length`: `minimum_instruction_length`,
/// `maximum_operations_per_instruction`, `default_is_stmt`, `line_base`, `line_range`,
/// `opcode_base`.
const DWARF_HEADER_FIXED_FIELDS: usize = 6;
const DWARF_VERSION_SIZE: usize = 2;
const DWARF_HEADER_LENGTH_SIZE: usize = 4;
const DWARF_FILE_DIR_INDEX: u64 = 0;
const DWARF_FILE_MTIME: u64 = 0;
const DWARF_FILE_LENGTH: u64 = 0;
const DWARF_TABLE_TERMINATOR: u8 = 0;

const DW_LNS_EXTENDED_OP: u8 = 0;
const DW_LNS_COPY: u8 = 1;
const DW_LNS_ADVANCE_PC: u8 = 2;
const DW_LNS_ADVANCE_LINE: u8 = 3;
const DW_LNE_END_SEQUENCE: u8 = 1;
const DW_LNE_SET_ADDRESS: u8 = 2;

const LEB_PAYLOAD_MASK: u8 = 0x7f;
const LEB_CONTINUE_BIT: u8 = 0x80;
const LEB_SIGN_BIT: u8 = 0x40;
const LEB_GROUP_BITS: u32 = 7;

const ADDR32_SIZE: u8 = 4;
const ADDR64_SIZE: u8 = 8;

// ---------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------

/// Target architecture recorded in `e_machine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthArch {
    /// `EM_386`.
    X86,
    /// `EM_X86_64`.
    X86_64,
    /// `EM_ARM` (AArch32 / Thumb).
    Arm,
    /// `EM_AARCH64`.
    Aarch64,
    /// `EM_RISCV` (RV32 and RV64).
    RiscV,
    /// `EM_MIPS`.
    Mips,
    /// `EM_PPC`.
    Ppc,
    /// `EM_PPC64`.
    Ppc64,
    /// Raw `e_machine` value for any other architecture.
    Other(u16),
}

impl SynthArch {
    /// Return the ELF `e_machine` value.
    #[must_use]
    pub const fn e_machine(self) -> u16 {
        match self {
            Self::X86 => EM_386,
            Self::X86_64 => EM_X86_64,
            Self::Arm => EM_ARM,
            Self::Aarch64 => EM_AARCH64,
            Self::RiscV => EM_RISCV,
            Self::Mips => EM_MIPS,
            Self::Ppc => EM_PPC,
            Self::Ppc64 => EM_PPC64,
            Self::Other(m) => m,
        }
    }
}

/// Byte order of the emitted ELF and DWARF data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthEndian {
    /// `ELFDATA2LSB`.
    Little,
    /// `ELFDATA2MSB`.
    Big,
}

/// ELF object type recorded in `e_type`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SynthElfType {
    /// `ET_EXEC` (absolute addresses; default).
    #[default]
    Exec,
    /// `ET_DYN` (position-independent image).
    Dyn,
}

/// One row of the line table: instruction at `va` maps to source `line`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineEntry {
    /// Virtual address of the first instruction for this row.
    pub va: u64,
    /// 1-based source line number (`0` = no source line).
    pub line: u32,
}

/// One recovered function: a `STT_FUNC` symbol plus one DWARF line sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SynthDwarfFunc<'a> {
    /// Symbol name (non-empty, NUL-free).
    pub name: &'a str,
    /// Function entry virtual address.
    pub start_va: u64,
    /// Function size in bytes (non-zero).
    pub size: u64,
    /// Rows sorted by non-decreasing `va`, each within `[start_va, start_va + size)`.
    pub lines: &'a [LineEntry],
}

/// Complete description of the synthetic debug object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SynthDwarfInput<'a> {
    /// Target architecture.
    pub arch: SynthArch,
    /// Byte order.
    pub endian: SynthEndian,
    /// `true` for ELF64 / 8-byte addresses, `false` for ELF32 / 4-byte addresses.
    pub is_64bit: bool,
    /// `ET_EXEC` or `ET_DYN`.
    pub elf_type: SynthElfType,
    /// Source file name written to the `.debug_line` file table (non-empty, NUL-free).
    pub source_filename: &'a str,
    /// Functions to emit (at least one).
    pub functions: &'a [SynthDwarfFunc<'a>],
}

/// Validation or size failure while synthesizing the debug object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SynthDwarfError {
    /// `functions` was empty.
    NoFunctions,
    /// `source_filename` was empty or contained a NUL byte.
    InvalidSourceFilename,
    /// Function name was empty or contained a NUL byte.
    InvalidName {
        /// Index into `functions`.
        func: usize,
    },
    /// Function size was zero.
    ZeroSize {
        /// Index into `functions`.
        func: usize,
    },
    /// `start_va + size` overflowed `u64`.
    RangeOverflow {
        /// Index into `functions`.
        func: usize,
    },
    /// Function range does not fit a 32-bit address space (ELF32 only).
    AddressTooLarge {
        /// Index into `functions`.
        func: usize,
    },
    /// A line entry lies outside `[start_va, start_va + size)`.
    LineOutOfRange {
        /// Index into `functions`.
        func: usize,
        /// Offending address.
        va: u64,
    },
    /// Line entries were not sorted by non-decreasing `va`.
    LinesUnsorted {
        /// Index into `functions`.
        func: usize,
    },
    /// The emitted object would exceed format or host size limits.
    TooLarge,
}

impl fmt::Display for SynthDwarfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoFunctions => write!(f, "no functions to emit"),
            Self::InvalidSourceFilename => write!(f, "source filename empty or contains NUL"),
            Self::InvalidName { func } => write!(f, "function #{func}: name empty or has NUL"),
            Self::ZeroSize { func } => write!(f, "function #{func}: zero size"),
            Self::RangeOverflow { func } => write!(f, "function #{func}: address range overflow"),
            Self::AddressTooLarge { func } => {
                write!(f, "function #{func}: range exceeds 32-bit address space")
            }
            Self::LineOutOfRange { func, va } => {
                write!(f, "function #{func}: line entry {va:#x} outside function")
            }
            Self::LinesUnsorted { func } => write!(f, "function #{func}: line entries unsorted"),
            Self::TooLarge => write!(f, "synthetic ELF exceeds size limits"),
        }
    }
}

impl std::error::Error for SynthDwarfError {}

/// Target-format parameters shared by every function of a synthetic debug object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SynthTarget {
    /// Target architecture.
    pub arch: SynthArch,
    /// Byte order.
    pub endian: SynthEndian,
    /// `true` for ELF64 / 8-byte addresses.
    pub is_64bit: bool,
    /// `ET_EXEC` or `ET_DYN`.
    pub elf_type: SynthElfType,
}

/// Identity and VA range of one decompiled function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SynthFuncRange<'a> {
    /// Symbol name.
    pub name: &'a str,
    /// Function entry virtual address.
    pub start_va: u64,
    /// Function size in bytes.
    pub size: u64,
}

/// Convert a decompiler [`SourceMap`] into sorted, deduplicated [`LineEntry`] rows clipped to
/// `[start_va, start_va + size)`.
///
/// Uses each span's `addr.offset` and `line`; spans with line `0` are dropped. Every distinct
/// line at an address is kept (ascending), so e.g. both the signature line and the first
/// statement resolve to the entry address; address-to-line lookups (`gdb`) use the last row
/// at an address. A row repeating the previous row's line is merged into it.
#[must_use]
pub fn line_entries_from_source_map(map: &SourceMap, start_va: u64, size: u64) -> Vec<LineEntry> {
    let end = start_va.saturating_add(size);
    let mut by_va: BTreeMap<u64, BTreeSet<u32>> = BTreeMap::new();
    for span in &map.spans {
        let va = span.addr.offset;
        if span.line == 0 || va < start_va || va >= end {
            continue;
        }
        let _fresh = by_va.entry(va).or_default().insert(span.line);
    }
    let mut out: Vec<LineEntry> = Vec::new();
    for (va, lines) in by_va {
        for line in lines {
            if out.last().is_some_and(|prev| prev.line == line) {
                continue;
            }
            out.push(LineEntry { va, line });
        }
    }
    out
}

/// Build a single-function debug object from a decompiler [`SourceMap`] (see
/// [`line_entries_from_source_map`] and [`synth_dwarf_elf`]).
pub fn synth_dwarf_from_source_map(
    map: &SourceMap,
    target: SynthTarget,
    source_filename: &str,
    func: SynthFuncRange<'_>,
) -> Result<Vec<u8>, SynthDwarfError> {
    let lines = line_entries_from_source_map(map, func.start_va, func.size);
    let functions = [SynthDwarfFunc {
        name: func.name,
        start_va: func.start_va,
        size: func.size,
        lines: &lines,
    }];
    synth_dwarf_elf(&SynthDwarfInput {
        arch: target.arch,
        endian: target.endian,
        is_64bit: target.is_64bit,
        elf_type: target.elf_type,
        source_filename,
        functions: &functions,
    })
}

/// Synthesize a debug-only ELF object (`.text` NOBITS, `.debug_line`, `.symtab`, `.strtab`,
/// `.shstrtab`) for `input`.
pub fn synth_dwarf_elf(input: &SynthDwarfInput<'_>) -> Result<Vec<u8>, SynthDwarfError> {
    let span = validate(input)?;
    let big = input.endian == SynthEndian::Big;
    let debug_line = build_debug_line(input, big)?;
    let strtab = build_strtab(input);
    let symtab = build_symtab(input, &strtab, big)?;
    let shstrtab = build_shstrtab()?;
    assemble(input, &span, &debug_line, &symtab, &strtab, &shstrtab)
}

// ---------------------------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------------------------

/// Covered `[lo, hi)` VA span of all functions.
struct TextSpan {
    lo: u64,
    hi: u64,
}

fn validate(input: &SynthDwarfInput<'_>) -> Result<TextSpan, SynthDwarfError> {
    if input.functions.is_empty() {
        return Err(SynthDwarfError::NoFunctions);
    }
    if input.source_filename.is_empty() || input.source_filename.contains('\0') {
        return Err(SynthDwarfError::InvalidSourceFilename);
    }
    let mut span = TextSpan {
        lo: u64::MAX,
        hi: 0,
    };
    for (idx, func) in input.functions.iter().enumerate() {
        if func.name.is_empty() || func.name.contains('\0') {
            return Err(SynthDwarfError::InvalidName { func: idx });
        }
        if func.size == 0 {
            return Err(SynthDwarfError::ZeroSize { func: idx });
        }
        let end = func
            .start_va
            .checked_add(func.size)
            .ok_or(SynthDwarfError::RangeOverflow { func: idx })?;
        if !input.is_64bit && end > u64::from(u32::MAX) {
            return Err(SynthDwarfError::AddressTooLarge { func: idx });
        }
        let mut prev = func.start_va;
        for entry in func.lines {
            if entry.va < func.start_va || entry.va >= end {
                return Err(SynthDwarfError::LineOutOfRange {
                    func: idx,
                    va: entry.va,
                });
            }
            if entry.va < prev {
                return Err(SynthDwarfError::LinesUnsorted { func: idx });
            }
            prev = entry.va;
        }
        span.lo = span.lo.min(func.start_va);
        span.hi = span.hi.max(end);
    }
    Ok(span)
}

// ---------------------------------------------------------------------------------------------
// Byte writer
// ---------------------------------------------------------------------------------------------

struct Writer {
    buf: Vec<u8>,
    big: bool,
}

impl Writer {
    const fn new(big: bool) -> Self {
        Self {
            buf: Vec::new(),
            big,
        }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u16(&mut self, v: u16) {
        let b = if self.big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        self.buf.extend_from_slice(&b);
    }

    fn u32(&mut self, v: u32) {
        let b = if self.big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        self.buf.extend_from_slice(&b);
    }

    fn u64(&mut self, v: u64) {
        let b = if self.big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        self.buf.extend_from_slice(&b);
    }

    /// Write a class-sized word (`Elf32_Addr`/`Elf32_Off` or 64-bit equivalents).
    fn word(&mut self, is_64bit: bool, v: u64) -> Result<(), SynthDwarfError> {
        if is_64bit {
            self.u64(v);
        } else {
            self.u32(u32::try_from(v).map_err(|_e| SynthDwarfError::TooLarge)?);
        }
        Ok(())
    }

    fn uleb(&mut self, mut v: u64) {
        loop {
            let byte = (v & u64::from(LEB_PAYLOAD_MASK)) as u8;
            v >>= LEB_GROUP_BITS;
            if v == 0 {
                self.buf.push(byte);
                return;
            }
            self.buf.push(byte | LEB_CONTINUE_BIT);
        }
    }

    fn sleb(&mut self, mut v: i64) {
        loop {
            let byte = (v & i64::from(LEB_PAYLOAD_MASK)) as u8;
            v >>= LEB_GROUP_BITS;
            let done =
                (v == 0 && byte & LEB_SIGN_BIT == 0) || (v == -1 && byte & LEB_SIGN_BIT != 0);
            if done {
                self.buf.push(byte);
                return;
            }
            self.buf.push(byte | LEB_CONTINUE_BIT);
        }
    }

    fn cstr(&mut self, s: &str) {
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
    }

    fn align_to(&mut self, align: u64) -> Result<(), SynthDwarfError> {
        let a = usize::try_from(align).map_err(|_e| SynthDwarfError::TooLarge)?;
        while !self.buf.len().is_multiple_of(a) {
            self.buf.push(0);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// .debug_line
// ---------------------------------------------------------------------------------------------

fn build_debug_line(input: &SynthDwarfInput<'_>, big: bool) -> Result<Vec<u8>, SynthDwarfError> {
    let addr_size = if input.is_64bit {
        ADDR64_SIZE
    } else {
        ADDR32_SIZE
    };

    // Header tables after the fixed fields.
    let mut tables = Writer::new(big);
    for &len in &DWARF_STD_OPCODE_LENGTHS {
        tables.u8(len);
    }
    tables.u8(DWARF_TABLE_TERMINATOR); // include_directories: empty
    tables.cstr(input.source_filename);
    tables.uleb(DWARF_FILE_DIR_INDEX);
    tables.uleb(DWARF_FILE_MTIME);
    tables.uleb(DWARF_FILE_LENGTH);
    tables.u8(DWARF_TABLE_TERMINATOR); // file_names terminator

    // Line-number program: one sequence per function.
    let mut prog = Writer::new(big);
    for func in input.functions {
        emit_ext_op_header(&mut prog, addr_size)?;
        prog.u8(DW_LNE_SET_ADDRESS);
        prog.word(input.is_64bit, func.start_va)?;
        let mut addr = func.start_va;
        let mut line = DWARF_INITIAL_LINE;
        for entry in func.lines {
            let delta = entry.va - addr;
            if delta != 0 {
                prog.u8(DW_LNS_ADVANCE_PC);
                prog.uleb(delta);
                addr = entry.va;
            }
            let target = i64::from(entry.line);
            if target != line {
                prog.u8(DW_LNS_ADVANCE_LINE);
                prog.sleb(target - line);
                line = target;
            }
            prog.u8(DW_LNS_COPY);
        }
        let end = func
            .start_va
            .checked_add(func.size)
            .ok_or(SynthDwarfError::TooLarge)?;
        prog.u8(DW_LNS_ADVANCE_PC);
        prog.uleb(end - addr);
        emit_ext_op_header(&mut prog, 0)?;
        prog.u8(DW_LNE_END_SEQUENCE);
    }

    let header_length = DWARF_HEADER_FIXED_FIELDS
        .checked_add(tables.buf.len())
        .ok_or(SynthDwarfError::TooLarge)?;
    let unit_length = [DWARF_VERSION_SIZE, DWARF_HEADER_LENGTH_SIZE, header_length]
        .iter()
        .try_fold(prog.buf.len(), |acc, &n| acc.checked_add(n))
        .ok_or(SynthDwarfError::TooLarge)?;
    let unit_length_u32 = u32::try_from(unit_length).map_err(|_e| SynthDwarfError::TooLarge)?;
    let header_length_u32 = u32::try_from(header_length).map_err(|_e| SynthDwarfError::TooLarge)?;

    let mut out = Writer::new(big);
    out.buf
        .reserve(unit_length.saturating_add(DWARF_UNIT_LENGTH_SIZE));
    out.u32(unit_length_u32);
    out.u16(DWARF_LINE_VERSION);
    out.u32(header_length_u32);
    out.u8(DWARF_MIN_INST_LENGTH);
    out.u8(DWARF_MAX_OPS_PER_INST);
    out.u8(DWARF_DEFAULT_IS_STMT);
    out.buf.extend_from_slice(&DWARF_LINE_BASE.to_ne_bytes());
    out.u8(DWARF_LINE_RANGE);
    out.u8(DWARF_OPCODE_BASE);
    out.buf.extend_from_slice(&tables.buf);
    out.buf.extend_from_slice(&prog.buf);
    Ok(out.buf)
}

/// Emit `DW_LNS_EXTENDED_OP` followed by the ULEB length (`1` opcode byte + `operand_len`).
fn emit_ext_op_header(w: &mut Writer, operand_len: u8) -> Result<(), SynthDwarfError> {
    let len = operand_len
        .checked_add(1)
        .ok_or(SynthDwarfError::TooLarge)?;
    w.u8(DW_LNS_EXTENDED_OP);
    w.uleb(u64::from(len));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// String tables and symbols
// ---------------------------------------------------------------------------------------------

/// `.strtab` bytes plus the offset of each name (`file_off` for the source file symbol).
struct StrTab {
    bytes: Vec<u8>,
    file_off: usize,
    func_offs: Vec<usize>,
}

fn build_strtab(input: &SynthDwarfInput<'_>) -> StrTab {
    let mut w = Writer::new(false);
    w.u8(0);
    let file_off = w.buf.len();
    w.cstr(input.source_filename);
    let mut func_offs = Vec::with_capacity(input.functions.len());
    for func in input.functions {
        func_offs.push(w.buf.len());
        w.cstr(func.name);
    }
    StrTab {
        bytes: w.buf,
        file_off,
        func_offs,
    }
}

/// One `Elf*_Sym` record before class-specific serialization.
struct SymRecord {
    name: u32,
    info: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

fn write_sym(w: &mut Writer, is_64bit: bool, sym: &SymRecord) -> Result<(), SynthDwarfError> {
    if is_64bit {
        w.u32(sym.name);
        w.u8(sym.info);
        w.u8(STV_DEFAULT);
        w.u16(sym.shndx);
        w.u64(sym.value);
        w.u64(sym.size);
    } else {
        w.u32(sym.name);
        w.word(false, sym.value)?;
        w.word(false, sym.size)?;
        w.u8(sym.info);
        w.u8(STV_DEFAULT);
        w.u16(sym.shndx);
    }
    Ok(())
}

const fn st_info(bind: u8, typ: u8) -> u8 {
    (bind << ST_BIND_SHIFT) | typ
}

fn str_off(off: usize) -> Result<u32, SynthDwarfError> {
    u32::try_from(off).map_err(|_e| SynthDwarfError::TooLarge)
}

fn build_symtab(
    input: &SynthDwarfInput<'_>,
    strtab: &StrTab,
    big: bool,
) -> Result<Vec<u8>, SynthDwarfError> {
    let mut w = Writer::new(big);
    let null = SymRecord {
        name: 0,
        info: st_info(STB_LOCAL, STT_NOTYPE),
        shndx: SHN_UNDEF,
        value: 0,
        size: 0,
    };
    write_sym(&mut w, input.is_64bit, &null)?;
    let file = SymRecord {
        name: str_off(strtab.file_off)?,
        info: st_info(STB_LOCAL, STT_FILE),
        shndx: SHN_ABS,
        value: 0,
        size: 0,
    };
    write_sym(&mut w, input.is_64bit, &file)?;
    for (func, &off) in input.functions.iter().zip(&strtab.func_offs) {
        let sym = SymRecord {
            name: str_off(off)?,
            info: st_info(STB_GLOBAL, STT_FUNC),
            shndx: SEC_TEXT,
            value: func.start_va,
            size: func.size,
        };
        write_sym(&mut w, input.is_64bit, &sym)?;
    }
    Ok(w.buf)
}

/// `.shstrtab` contents and per-section name offsets.
struct ShStrTab {
    bytes: Vec<u8>,
    text: u32,
    debug_line: u32,
    symtab: u32,
    strtab: u32,
    shstrtab: u32,
}

fn push_name(w: &mut Writer, name: &str) -> Result<u32, SynthDwarfError> {
    let off = str_off(w.buf.len())?;
    w.cstr(name);
    Ok(off)
}

fn build_shstrtab() -> Result<ShStrTab, SynthDwarfError> {
    let mut w = Writer::new(false);
    w.u8(0);
    let text = push_name(&mut w, ".text")?;
    let debug_line = push_name(&mut w, ".debug_line")?;
    let symtab = push_name(&mut w, ".symtab")?;
    let strtab = push_name(&mut w, ".strtab")?;
    let shstrtab = push_name(&mut w, ".shstrtab")?;
    Ok(ShStrTab {
        bytes: w.buf,
        text,
        debug_line,
        symtab,
        strtab,
        shstrtab,
    })
}

// ---------------------------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------------------------

/// Class-dependent ELF record sizes and alignment.
struct ClassLayout {
    ehsize: u16,
    shentsize: u16,
    symsize: u64,
    word_align: u64,
}

const ELF32_LAYOUT: ClassLayout = ClassLayout {
    ehsize: ELF32_EHDR_SIZE,
    shentsize: ELF32_SHDR_SIZE,
    symsize: ELF32_SYM_SIZE,
    word_align: ELF32_WORD_ALIGN,
};

const ELF64_LAYOUT: ClassLayout = ClassLayout {
    ehsize: ELF64_EHDR_SIZE,
    shentsize: ELF64_SHDR_SIZE,
    symsize: ELF64_SYM_SIZE,
    word_align: ELF64_WORD_ALIGN,
};

/// One `Elf*_Shdr` record before class-specific serialization.
struct ShdrRecord {
    name: u32,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
}

impl ShdrRecord {
    const NULL: Self = Self {
        name: 0,
        kind: SHT_NULL,
        flags: 0,
        addr: 0,
        offset: 0,
        size: 0,
        link: 0,
        info: 0,
        align: 0,
        entsize: 0,
    };
}

fn write_shdr(w: &mut Writer, is_64bit: bool, sh: &ShdrRecord) -> Result<(), SynthDwarfError> {
    w.u32(sh.name);
    w.u32(sh.kind);
    w.word(is_64bit, sh.flags)?;
    w.word(is_64bit, sh.addr)?;
    w.word(is_64bit, sh.offset)?;
    w.word(is_64bit, sh.size)?;
    w.u32(sh.link);
    w.u32(sh.info);
    w.word(is_64bit, sh.align)?;
    w.word(is_64bit, sh.entsize)
}

fn pos(w: &Writer) -> Result<u64, SynthDwarfError> {
    u64::try_from(w.buf.len()).map_err(|_e| SynthDwarfError::TooLarge)
}

fn len_u64(b: &[u8]) -> Result<u64, SynthDwarfError> {
    u64::try_from(b.len()).map_err(|_e| SynthDwarfError::TooLarge)
}

fn assemble(
    input: &SynthDwarfInput<'_>,
    span: &TextSpan,
    debug_line: &[u8],
    symtab: &[u8],
    strtab: &StrTab,
    shstr: &ShStrTab,
) -> Result<Vec<u8>, SynthDwarfError> {
    let is64 = input.is_64bit;
    let big = input.endian == SynthEndian::Big;
    let layout = if is64 { &ELF64_LAYOUT } else { &ELF32_LAYOUT };
    let ehsize = layout.ehsize;
    let word_align = layout.word_align;

    // Section bodies follow the ELF header; section headers come last.
    let mut body = Writer::new(big);
    body.buf.resize(usize::from(ehsize), 0);
    let debug_line_off = pos(&body)?;
    body.buf.extend_from_slice(debug_line);
    body.align_to(word_align)?;
    let symtab_off = pos(&body)?;
    body.buf.extend_from_slice(symtab);
    let strtab_off = pos(&body)?;
    body.buf.extend_from_slice(&strtab.bytes);
    let shstrtab_off = pos(&body)?;
    body.buf.extend_from_slice(&shstr.bytes);
    body.align_to(word_align)?;
    let shoff = pos(&body)?;

    let sections = [
        ShdrRecord::NULL,
        ShdrRecord {
            name: shstr.text,
            kind: SHT_NOBITS,
            flags: SHF_ALLOC | SHF_EXECINSTR,
            addr: span.lo,
            offset: debug_line_off,
            size: span.hi - span.lo,
            link: 0,
            info: 0,
            align: BYTE_ALIGN,
            entsize: 0,
        },
        ShdrRecord {
            name: shstr.debug_line,
            kind: SHT_PROGBITS,
            flags: 0,
            addr: 0,
            offset: debug_line_off,
            size: len_u64(debug_line)?,
            link: 0,
            info: 0,
            align: BYTE_ALIGN,
            entsize: 0,
        },
        ShdrRecord {
            name: shstr.symtab,
            kind: SHT_SYMTAB,
            flags: 0,
            addr: 0,
            offset: symtab_off,
            size: len_u64(symtab)?,
            link: u32::from(SEC_STRTAB),
            info: FIRST_GLOBAL_SYM,
            align: word_align,
            entsize: layout.symsize,
        },
        ShdrRecord {
            name: shstr.strtab,
            kind: SHT_STRTAB,
            flags: 0,
            addr: 0,
            offset: strtab_off,
            size: len_u64(&strtab.bytes)?,
            link: 0,
            info: 0,
            align: BYTE_ALIGN,
            entsize: 0,
        },
        ShdrRecord {
            name: shstr.shstrtab,
            kind: SHT_STRTAB,
            flags: 0,
            addr: 0,
            offset: shstrtab_off,
            size: len_u64(&shstr.bytes)?,
            link: 0,
            info: 0,
            align: BYTE_ALIGN,
            entsize: 0,
        },
    ];
    debug_assert_eq!(sections.len(), usize::from(SECTION_COUNT));
    for sh in &sections {
        write_shdr(&mut body, is64, sh)?;
    }

    // ELF header, written into the reserved prefix.
    let mut hdr = Writer::new(big);
    hdr.buf.extend_from_slice(&ELF_MAGIC);
    hdr.u8(if is64 { ELFCLASS64 } else { ELFCLASS32 });
    hdr.u8(if big { ELFDATA2MSB } else { ELFDATA2LSB });
    hdr.u8(EV_CURRENT);
    hdr.u8(ELFOSABI_NONE);
    hdr.buf.resize(EI_NIDENT, 0);
    hdr.u16(match input.elf_type {
        SynthElfType::Exec => ET_EXEC,
        SynthElfType::Dyn => ET_DYN,
    });
    hdr.u16(input.arch.e_machine());
    hdr.u32(u32::from(EV_CURRENT));
    hdr.word(is64, 0)?; // e_entry
    hdr.word(is64, 0)?; // e_phoff (no program headers)
    hdr.word(is64, shoff)?;
    hdr.u32(0); // e_flags
    hdr.u16(ehsize);
    hdr.u16(0); // e_phentsize
    hdr.u16(0); // e_phnum
    hdr.u16(layout.shentsize);
    hdr.u16(SECTION_COUNT);
    hdr.u16(SEC_SHSTRTAB);
    debug_assert_eq!(hdr.buf.len(), usize::from(ehsize));
    body.buf[..hdr.buf.len()].copy_from_slice(&hdr.buf);
    if !is64 && u32::try_from(body.buf.len()).is_err() {
        return Err(SynthDwarfError::TooLarge);
    }
    Ok(body.buf)
}
