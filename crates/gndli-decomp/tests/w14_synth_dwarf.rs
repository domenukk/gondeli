// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14 tests for `gndli_decomp::synth_dwarf`: structural ELF/DWARF parsing of the
//! emitted object in pure Rust, plus a `readelf` cross-check when the tool is installed.

#![forbid(unsafe_code)]

use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;

use gndli_core::{Address, DEFAULT_RAM_SPACE};
use gndli_decomp::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstVar,
};
use gndli_decomp::print_c::{PrintCConfig, SourceMap, SourceSpan, emit_c_func};
use gndli_decomp::synth_dwarf::{
    LineEntry, SynthArch, SynthDwarfError, SynthDwarfFunc, SynthDwarfInput, SynthElfType,
    SynthEndian, SynthFuncRange, SynthTarget, line_entries_from_source_map, synth_dwarf_elf,
    synth_dwarf_from_source_map,
};

const EI_CLASS: usize = 4;
const EI_DATA: usize = 5;
const ELFCLASS64: u8 = 2;
const ELFDATA2MSB: u8 = 2;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const EM_PPC: u16 = 20;
const EM_ARM: u16 = 40;
const EM_PPC64: u16 = 21;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_NOBITS: u32 = 8;
const STT_FUNC: u8 = 2;
const STT_FILE: u8 = 4;
const STB_GLOBAL: u8 = 1;
const ST_BIND_SHIFT: u32 = 4;
const ST_TYPE_MASK: u8 = 0xf;
const DW_LNS_COPY: u8 = 1;
const DW_LNS_ADVANCE_PC: u8 = 2;
const DW_LNS_ADVANCE_LINE: u8 = 3;
const DW_LNE_END_SEQUENCE: u8 = 1;
const DW_LNE_SET_ADDRESS: u8 = 2;
const DWARF_V4: u16 = 4;
const OPCODE_BASE: u8 = 13;
const LEB_PAYLOAD_MASK: u8 = 0x7f;
const LEB_CONTINUE_BIT: u8 = 0x80;
const LEB_SIGN_BIT: u8 = 0x40;
const LEB_GROUP_BITS: u32 = 7;
const I64_BITS: u32 = 64;
const ADDR32_SIZE: usize = 4;
const ADDR64_SIZE: usize = 8;
const INITIAL_LINE: i64 = 1;
const ELF32_SYM_SIZE: u64 = 16;
const ELF64_SYM_SIZE: u64 = 24;
const ELF_IDENT_SIZE: usize = 16;
const CUSTOM_MACHINE: u16 = 0x1234;

const SRC_NAME: &str = "recovered.c";

// ---------------------------------------------------------------------------------------------
// Minimal pure-Rust ELF + .debug_line reader
// ---------------------------------------------------------------------------------------------

struct Reader<'a> {
    data: &'a [u8],
    big: bool,
    pos: usize,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let out: [u8; N] = self.data[self.pos..self.pos + N]
            .try_into()
            .expect("in bounds");
        self.pos += N;
        out
    }
    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        let b = self.take::<2>();
        if self.big {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        }
    }
    fn u32(&mut self) -> u32 {
        let b = self.take::<4>();
        if self.big {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        }
    }
    fn u64(&mut self) -> u64 {
        let b = self.take::<8>();
        if self.big {
            u64::from_be_bytes(b)
        } else {
            u64::from_le_bytes(b)
        }
    }
    fn word(&mut self, is64: bool) -> u64 {
        if is64 {
            self.u64()
        } else {
            u64::from(self.u32())
        }
    }
    fn uleb(&mut self) -> u64 {
        let mut v = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.u8();
            v |= u64::from(b & LEB_PAYLOAD_MASK) << shift;
            shift += LEB_GROUP_BITS;
            if b & LEB_CONTINUE_BIT == 0 {
                return v;
            }
        }
    }
    fn sleb(&mut self) -> i64 {
        let mut v = 0i64;
        let mut shift = 0u32;
        loop {
            let b = self.u8();
            v |= i64::from(b & LEB_PAYLOAD_MASK) << shift;
            shift += LEB_GROUP_BITS;
            if b & LEB_CONTINUE_BIT == 0 {
                if shift < I64_BITS && b & LEB_SIGN_BIT != 0 {
                    v |= -1i64 << shift;
                }
                return v;
            }
        }
    }
    fn cstr(&mut self) -> String {
        let end = self.data[self.pos..]
            .iter()
            .position(|&b| b == 0)
            .expect("NUL");
        let s = String::from_utf8(self.data[self.pos..self.pos + end].to_vec()).expect("utf8");
        self.pos += end + 1;
        s
    }
}

#[derive(Debug)]
struct Section {
    name_off: u32,
    name: String,
    kind: u32,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct Sym {
    name: String,
    value: u64,
    size: u64,
    bind: u8,
    kind: u8,
    shndx: u16,
}

#[derive(Debug, PartialEq, Eq)]
struct Row {
    addr: u64,
    line: i64,
    end_sequence: bool,
}

struct Parsed {
    e_type: u16,
    e_machine: u16,
    sections: Vec<Section>,
    syms: Vec<Sym>,
    file_names: Vec<String>,
    rows: Vec<Row>,
}

fn parse(data: &[u8]) -> Parsed {
    assert_eq!(&data[..4], b"\x7fELF");
    let is64 = data[EI_CLASS] == ELFCLASS64;
    let big = data[EI_DATA] == ELFDATA2MSB;
    let mut r = Reader {
        data,
        big,
        pos: ELF_IDENT_SIZE,
    };
    let e_type = r.u16();
    let e_machine = r.u16();
    let _version = r.u32();
    let _entry = r.word(is64);
    let _phoff = r.word(is64);
    let shoff = r.word(is64);
    let _flags = r.u32();
    let _ehsize = r.u16();
    let _phentsize = r.u16();
    let _phnum = r.u16();
    let shentsize = r.u16();
    let shnum = r.u16();
    let shstrndx = r.u16();

    let mut raw = Vec::new();
    for i in 0..usize::from(shnum) {
        r.pos = usize::try_from(shoff).expect("shoff") + i * usize::from(shentsize);
        let name_off = r.u32();
        let kind = r.u32();
        let _flags = r.word(is64);
        let addr = r.word(is64);
        let offset = r.word(is64);
        let size = r.word(is64);
        let link = r.u32();
        let info = r.u32();
        raw.push(Section {
            name_off,
            name: String::new(),
            kind,
            addr,
            offset,
            size,
            link,
            info,
        });
    }
    let shstr_off = raw[usize::from(shstrndx)].offset;
    let sections: Vec<Section> = raw
        .into_iter()
        .map(|mut s| {
            r.pos = usize::try_from(shstr_off + u64::from(s.name_off)).expect("off");
            s.name = r.cstr();
            s
        })
        .collect();

    let symtab = sections
        .iter()
        .find(|s| s.kind == SHT_SYMTAB)
        .expect(".symtab");
    let strtab = &sections[symtab.link as usize];
    let entsize = if is64 { ELF64_SYM_SIZE } else { ELF32_SYM_SIZE };
    let mut syms = Vec::new();
    for i in 0..(symtab.size / entsize) {
        r.pos = usize::try_from(symtab.offset + i * entsize).expect("sym");
        let name_off = r.u32();
        let value;
        let size;
        let info;
        let shndx;
        if is64 {
            info = r.u8();
            let _other = r.u8();
            shndx = r.u16();
            value = r.u64();
            size = r.u64();
        } else {
            value = u64::from(r.u32());
            size = u64::from(r.u32());
            info = r.u8();
            let _other = r.u8();
            shndx = r.u16();
        }
        let save = r.pos;
        r.pos = usize::try_from(strtab.offset + u64::from(name_off)).expect("str");
        let name = r.cstr();
        r.pos = save;
        syms.push(Sym {
            name,
            value,
            size,
            bind: info >> ST_BIND_SHIFT,
            kind: info & ST_TYPE_MASK,
            shndx,
        });
    }

    let dl = sections
        .iter()
        .find(|s| s.name == ".debug_line")
        .expect(".debug_line");
    assert_eq!(dl.kind, SHT_PROGBITS);
    let prog = decode_line_program(data, big, is64, dl);
    Parsed {
        e_type,
        e_machine,
        sections,
        syms,
        file_names: prog.files,
        rows: prog.rows,
    }
}

struct LineProgram {
    files: Vec<String>,
    rows: Vec<Row>,
}

fn decode_line_program(data: &[u8], big: bool, is64: bool, dl: &Section) -> LineProgram {
    let start = usize::try_from(dl.offset).expect("off");
    let mut r = Reader {
        data,
        big,
        pos: start,
    };
    let unit_length = r.u32();
    let unit_end = r.pos + unit_length as usize;
    assert_eq!(unit_end, start + usize::try_from(dl.size).expect("size"));
    assert_eq!(r.u16(), DWARF_V4);
    let header_length = r.u32();
    let prog_start = r.pos + header_length as usize;
    let min_inst = r.u8();
    assert_eq!(min_inst, 1);
    assert_eq!(r.u8(), 1, "max_ops");
    assert_eq!(r.u8(), 1, "default_is_stmt");
    let line_base = i64::from(i8::from_ne_bytes([r.u8()]));
    let line_range = r.u8();
    let opcode_base = r.u8();
    assert_eq!(opcode_base, OPCODE_BASE);
    let std_lengths: Vec<u8> = (1..opcode_base).map(|_| r.u8()).collect();
    assert_eq!(std_lengths, [0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    assert_eq!(r.u8(), 0, "include_directories must be empty");
    let mut files = Vec::new();
    loop {
        if data[r.pos] == 0 {
            r.pos += 1;
            break;
        }
        files.push(r.cstr());
        let _dir = r.uleb();
        let _mtime = r.uleb();
        let _len = r.uleb();
    }
    assert_eq!(r.pos, prog_start);

    let addr_size = if is64 { ADDR64_SIZE } else { ADDR32_SIZE };
    let mut rows = Vec::new();
    let mut addr = 0u64;
    let mut line = INITIAL_LINE;
    while r.pos < unit_end {
        let op = r.u8();
        match op {
            0 => {
                let len = usize::try_from(r.uleb()).expect("len");
                let sub = r.u8();
                match sub {
                    DW_LNE_END_SEQUENCE => {
                        rows.push(Row {
                            addr,
                            line,
                            end_sequence: true,
                        });
                        addr = 0;
                        line = INITIAL_LINE;
                    }
                    DW_LNE_SET_ADDRESS => {
                        assert_eq!(len - 1, addr_size);
                        addr = r.word(is64);
                    }
                    other => panic!("unexpected extended opcode {other}"),
                }
            }
            DW_LNS_COPY => rows.push(Row {
                addr,
                line,
                end_sequence: false,
            }),
            DW_LNS_ADVANCE_PC => addr += r.uleb() * u64::from(min_inst),
            DW_LNS_ADVANCE_LINE => line += r.sleb(),
            o if o >= opcode_base => {
                let adj = o - opcode_base;
                addr += u64::from(adj / line_range);
                line += line_base + i64::from(adj % line_range);
                rows.push(Row {
                    addr,
                    line,
                    end_sequence: false,
                });
            }
            other => panic!("unexpected standard opcode {other}"),
        }
    }
    LineProgram { files, rows }
}

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

const MAIN_LINES: &[LineEntry] = &[
    LineEntry {
        va: 0x1000,
        line: 10,
    },
    LineEntry {
        va: 0x1004,
        line: 11,
    },
    LineEntry {
        va: 0x1010,
        line: 14,
    },
    LineEntry {
        va: 0x1010,
        line: 15,
    },
    LineEntry {
        va: 0x1020,
        line: 12,
    },
];
const HELPER_LINES: &[LineEntry] = &[
    LineEntry {
        va: 0x2000,
        line: 30,
    },
    LineEntry {
        va: 0x2100,
        line: 2,
    },
    LineEntry {
        va: 0x2104,
        line: 0,
    },
];
const FUNCS: &[SynthDwarfFunc<'static>] = &[
    SynthDwarfFunc {
        name: "main",
        start_va: 0x1000,
        size: 0x40,
        lines: MAIN_LINES,
    },
    SynthDwarfFunc {
        name: "helper_fn",
        start_va: 0x2000,
        size: 0x180,
        lines: HELPER_LINES,
    },
    SynthDwarfFunc {
        name: "no_lines",
        start_va: 0x3000,
        size: 0x8,
        lines: &[],
    },
];

fn input(
    arch: SynthArch,
    endian: SynthEndian,
    is_64bit: bool,
    elf_type: SynthElfType,
) -> SynthDwarfInput<'static> {
    SynthDwarfInput {
        arch,
        endian,
        is_64bit,
        elf_type,
        source_filename: SRC_NAME,
        functions: FUNCS,
    }
}

fn expected_rows() -> Vec<Row> {
    let mut out = Vec::new();
    for f in FUNCS {
        for e in f.lines {
            out.push(Row {
                addr: e.va,
                line: i64::from(e.line),
                end_sequence: false,
            });
        }
        let last_line = f.lines.last().map_or(INITIAL_LINE, |e| i64::from(e.line));
        out.push(Row {
            addr: f.start_va + f.size,
            line: last_line,
            end_sequence: true,
        });
    }
    out
}

fn check_structure(elf: &[u8], e_type: u16, e_machine: u16) {
    let p = parse(elf);
    assert_eq!(p.e_type, e_type);
    assert_eq!(p.e_machine, e_machine);
    let names: Vec<&str> = p.sections.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "",
            ".text",
            ".debug_line",
            ".symtab",
            ".strtab",
            ".shstrtab"
        ]
    );
    let text = &p.sections[1];
    assert_eq!(text.kind, SHT_NOBITS);
    assert_eq!(text.addr, 0x1000);
    assert_eq!(text.size, 0x3008 - 0x1000);
    assert_eq!(p.sections[3].info, 2, "first global symbol index");
    assert_eq!(p.sections[4].kind, SHT_STRTAB);
    assert_eq!(p.sections[5].kind, SHT_STRTAB);

    assert_eq!(p.syms.len(), 2 + FUNCS.len());
    assert_eq!(p.syms[1].name, SRC_NAME);
    assert_eq!(p.syms[1].kind, STT_FILE);
    for (sym, f) in p.syms[2..].iter().zip(FUNCS) {
        let want = Sym {
            name: f.name.to_string(),
            value: f.start_va,
            size: f.size,
            bind: STB_GLOBAL,
            kind: STT_FUNC,
            shndx: 1,
        };
        assert_eq!(*sym, want);
    }
    assert_eq!(p.file_names, [SRC_NAME]);
    assert_eq!(p.rows, expected_rows());
}

/// Run `readelf` on `elf`; returns `None` when `readelf` is not installed.
fn readelf(elf: &[u8], tag: &str) -> Option<String> {
    let path: PathBuf = std::env::temp_dir().join(format!(
        "gndli_w14_synth_dwarf_{}_{tag}.elf",
        std::process::id()
    ));
    std::fs::write(&path, elf).expect("write temp ELF");
    let res = Command::new("readelf")
        .args(["-sW", "--debug-dump=decodedline"])
        .arg(&path)
        .output();
    std::fs::remove_file(&path).expect("remove temp ELF");
    let out = match res {
        Ok(out) => out,
        Err(e) if e.kind() == ErrorKind::NotFound => return None,
        Err(e) => panic!("spawning readelf failed: {e}"),
    };
    assert!(
        out.status.success(),
        "readelf failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("Error") && !stderr.contains("Warning"),
        "readelf stderr: {stderr}"
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn check_readelf(elf: &[u8], tag: &str) {
    let Some(text) = readelf(elf, tag) else {
        return;
    };
    for f in FUNCS {
        let sym_line = text
            .lines()
            .find(|l| l.split_whitespace().last() == Some(f.name))
            .unwrap_or_else(|| panic!("symbol {} missing:\n{text}", f.name));
        assert!(
            sym_line.contains("FUNC") && sym_line.contains("GLOBAL"),
            "{sym_line}"
        );
        assert!(
            sym_line.contains(&format!("{:x}", f.start_va)),
            "{sym_line}"
        );
        assert!(
            sym_line.split_whitespace().any(|t| t == f.size.to_string()),
            "{sym_line}"
        );
        for e in f.lines.iter().filter(|e| e.line != 0) {
            let addr = format!("0x{:x}", e.va);
            let line = e.line.to_string();
            let found = text.lines().any(|l| {
                let toks: Vec<&str> = l.split_whitespace().collect();
                toks.first() == Some(&SRC_NAME)
                    && toks.contains(&line.as_str())
                    && toks.contains(&addr.as_str())
            });
            assert!(found, "row {addr} line {line} missing:\n{text}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[test]
fn elf64_le_exec_structure_and_readelf() {
    let elf = synth_dwarf_elf(&input(
        SynthArch::X86_64,
        SynthEndian::Little,
        true,
        SynthElfType::Exec,
    ))
    .expect("synth");
    check_structure(&elf, ET_EXEC, EM_X86_64);
    check_readelf(&elf, "le64");
}

#[test]
fn elf32_be_dyn_structure_and_readelf() {
    let elf = synth_dwarf_elf(&input(
        SynthArch::Ppc,
        SynthEndian::Big,
        false,
        SynthElfType::Dyn,
    ))
    .expect("synth");
    check_structure(&elf, ET_DYN, EM_PPC);
    check_readelf(&elf, "be32");
}

#[test]
fn elf32_le_and_elf64_be_variants() {
    let arm = synth_dwarf_elf(&input(
        SynthArch::Arm,
        SynthEndian::Little,
        false,
        SynthElfType::Exec,
    ))
    .expect("arm");
    check_structure(&arm, ET_EXEC, EM_ARM);
    check_readelf(&arm, "le32");
    let ppc64 = synth_dwarf_elf(&input(
        SynthArch::Ppc64,
        SynthEndian::Big,
        true,
        SynthElfType::Exec,
    ))
    .expect("ppc64");
    check_structure(&ppc64, ET_EXEC, EM_PPC64);
    check_readelf(&ppc64, "be64");
    let custom = input(
        SynthArch::Other(CUSTOM_MACHINE),
        SynthEndian::Little,
        true,
        SynthElfType::Exec,
    );
    assert_eq!(
        parse(&synth_dwarf_elf(&custom).expect("custom")).e_machine,
        CUSTOM_MACHINE
    );
}

#[test]
fn deterministic_output() {
    let inp = input(
        SynthArch::Aarch64,
        SynthEndian::Little,
        true,
        SynthElfType::Exec,
    );
    assert_eq!(
        synth_dwarf_elf(&inp).expect("a"),
        synth_dwarf_elf(&inp).expect("b")
    );
}

#[test]
fn high_addresses_and_large_deltas() {
    let lines = [
        LineEntry {
            va: 0xffff_ffff_0000_0000,
            line: 1,
        },
        LineEntry {
            va: 0xffff_ffff_7fff_0000,
            line: 4_000_000,
        },
    ];
    let funcs = [SynthDwarfFunc {
        name: "kernel_fn",
        start_va: 0xffff_ffff_0000_0000,
        size: 0x8000_0000,
        lines: &lines,
    }];
    let inp = SynthDwarfInput {
        arch: SynthArch::Aarch64,
        endian: SynthEndian::Little,
        is_64bit: true,
        elf_type: SynthElfType::Exec,
        source_filename: "k.c",
        functions: &funcs,
    };
    let p = parse(&synth_dwarf_elf(&inp).expect("synth"));
    assert_eq!(
        p.rows,
        [
            Row {
                addr: 0xffff_ffff_0000_0000,
                line: 1,
                end_sequence: false
            },
            Row {
                addr: 0xffff_ffff_7fff_0000,
                line: 4_000_000,
                end_sequence: false
            },
            Row {
                addr: 0xffff_ffff_8000_0000,
                line: 4_000_000,
                end_sequence: true
            },
        ]
    );
}

#[test]
fn validation_errors() {
    let base = input(
        SynthArch::Arm,
        SynthEndian::Little,
        false,
        SynthElfType::Exec,
    );
    let run = |funcs: &[SynthDwarfFunc<'_>], name: &str, is_64bit: bool| {
        let inp = SynthDwarfInput {
            functions: funcs,
            source_filename: name,
            is_64bit,
            ..base
        };
        synth_dwarf_elf(&inp).expect_err("must fail")
    };
    let f = |name: &'static str, start_va: u64, size: u64, lines: &'static [LineEntry]| {
        SynthDwarfFunc {
            name,
            start_va,
            size,
            lines,
        }
    };
    const OOR: &[LineEntry] = &[LineEntry { va: 0x10, line: 1 }];
    const UNSORTED: &[LineEntry] = &[
        LineEntry { va: 0x4, line: 1 },
        LineEntry { va: 0x2, line: 2 },
    ];
    const BELOW: &[LineEntry] = &[LineEntry { va: 0x0, line: 1 }];

    assert_eq!(run(&[], SRC_NAME, false), SynthDwarfError::NoFunctions);
    assert_eq!(
        run(&[f("a", 0, 4, &[])], "", false),
        SynthDwarfError::InvalidSourceFilename
    );
    assert_eq!(
        run(&[f("a", 0, 4, &[])], "a\0b", false),
        SynthDwarfError::InvalidSourceFilename
    );
    assert_eq!(
        run(&[f("ok", 0, 4, &[]), f("", 8, 4, &[])], SRC_NAME, false),
        SynthDwarfError::InvalidName { func: 1 }
    );
    assert_eq!(
        run(&[f("x\0y", 0, 4, &[])], SRC_NAME, false),
        SynthDwarfError::InvalidName { func: 0 }
    );
    assert_eq!(
        run(&[f("a", 0, 0, &[])], SRC_NAME, false),
        SynthDwarfError::ZeroSize { func: 0 }
    );
    assert_eq!(
        run(&[f("a", u64::MAX, 2, &[])], SRC_NAME, true),
        SynthDwarfError::RangeOverflow { func: 0 }
    );
    assert_eq!(
        run(&[f("a", 0xffff_fff0, 0x20, &[])], SRC_NAME, false),
        SynthDwarfError::AddressTooLarge { func: 0 }
    );
    assert_eq!(
        run(&[f("a", 0, 0x10, OOR)], SRC_NAME, false),
        SynthDwarfError::LineOutOfRange { func: 0, va: 0x10 }
    );
    assert_eq!(
        run(&[f("a", 1, 0x10, BELOW)], SRC_NAME, false),
        SynthDwarfError::LineOutOfRange { func: 0, va: 0 }
    );
    assert_eq!(
        run(&[f("a", 0, 0x10, UNSORTED)], SRC_NAME, false),
        SynthDwarfError::LinesUnsorted { func: 0 }
    );
    assert!(!SynthDwarfError::TooLarge.to_string().is_empty());

    // The same high range is fine for ELF64.
    let ok = SynthDwarfInput {
        functions: &[f("a", 0xffff_fff0, 0x20, &[])],
        is_64bit: true,
        ..base
    };
    assert!(synth_dwarf_elf(&ok).is_ok());
}

// ---------------------------------------------------------------------------------------------
// SourceMap -> LineEntry conversion
// ---------------------------------------------------------------------------------------------

fn span(line: u32, va: u64) -> SourceSpan {
    SourceSpan {
        line,
        col_start: 1,
        col_end: 2,
        byte_start: 0,
        byte_end: 0,
        addr: Address::new(DEFAULT_RAM_SPACE, va),
    }
}

#[test]
fn source_map_conversion_sorts_dedups_and_clips() {
    let map = SourceMap {
        spans: vec![
            span(7, 0x1010),
            span(3, 0x1000),
            span(5, 0x1008),
            span(4, 0x1008), // several lines at one address: all kept, ascending
            span(5, 0x100c), // same line as previous row: merged
            span(0, 0x1004), // line 0: dropped
            span(9, 0x0fff), // below range
            span(9, 0x1020), // at end (exclusive): dropped
        ],
    };
    let rows = line_entries_from_source_map(&map, 0x1000, 0x20);
    assert_eq!(
        rows,
        [
            LineEntry {
                va: 0x1000,
                line: 3
            },
            LineEntry {
                va: 0x1008,
                line: 4
            },
            LineEntry {
                va: 0x1008,
                line: 5
            },
            LineEntry {
                va: 0x1010,
                line: 7
            }
        ]
    );
    assert!(line_entries_from_source_map(&SourceMap::default(), 0x1000, 0x20).is_empty());
    assert!(line_entries_from_source_map(&map, u64::MAX - 1, 0x20).is_empty());
}

#[test]
fn real_emit_c_source_map_to_debug_object() {
    let i32_t = AstType::sint(32);
    let var = |name: &str| AstVar {
        name: name.to_string(),
        ty: i32_t.clone(),
        type_id: None,
        stack_offset: None,
    };
    let sum = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(AstExpr::var("x", i32_t.clone(), None)),
            rhs: Box::new(AstExpr::var("y", i32_t.clone(), None)),
        },
        i32_t.clone(),
        None,
    );
    let func = AstFunc {
        name: "add2".to_string(),
        original_name: "add2".to_string(),
        entry: Address::new(DEFAULT_RAM_SPACE, 0x4000),
        ret_ty: i32_t.clone(),
        ret_type_id: None,
        params: vec![var("x"), var("y")],
        variadic: false,
        locals: vec![var("t")],
        body: vec![
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var("t", i32_t.clone(), None),
                    rhs: sum,
                },
                Some(Address::new(DEFAULT_RAM_SPACE, 0x4000)),
            ),
            AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::var("t", i32_t.clone(), None))),
                Some(Address::new(DEFAULT_RAM_SPACE, 0x4008)),
            ),
        ],
        lifted_op_count: 4,
        calling_conv: None,
        arity_mismatch_count: 0,
    };
    let (c_code, map) = emit_c_func(&func, &PrintCConfig::default());
    let rows = line_entries_from_source_map(&map, 0x4000, 0x10);
    // Signature and first statement both map to the entry; `return` to 0x4008.
    assert_eq!(rows.len(), 3, "{c_code}\n{map:?}");
    assert_eq!(rows[0].va, 0x4000);
    assert_eq!(rows[1].va, 0x4000);
    assert_eq!(rows[2].va, 0x4008);
    let src_lines: Vec<&str> = c_code.lines().collect();
    let line_text = |l: u32| src_lines[usize::try_from(l).expect("line") - 1];
    assert!(line_text(rows[0].line).contains("add2("), "{c_code}");
    assert!(line_text(rows[1].line).contains("t = x + y"), "{c_code}");
    assert!(line_text(rows[2].line).contains("return t"), "{c_code}");

    let target = SynthTarget {
        arch: SynthArch::Aarch64,
        endian: SynthEndian::Little,
        is_64bit: true,
        elf_type: SynthElfType::Dyn,
    };
    let range = SynthFuncRange {
        name: "add2",
        start_va: 0x4000,
        size: 0x10,
    };
    let elf = synth_dwarf_from_source_map(&map, target, "add2.c", range).expect("synth");
    let p = parse(&elf);
    assert_eq!(p.e_type, ET_DYN);
    assert_eq!(p.file_names, ["add2.c"]);
    assert_eq!(p.syms.last().map(|s| s.name.as_str()), Some("add2"));
    let got: Vec<LineEntry> = p
        .rows
        .iter()
        .filter(|r| !r.end_sequence)
        .map(|r| LineEntry {
            va: r.addr,
            line: u32::try_from(r.line).expect("line"),
        })
        .collect();
    assert_eq!(got, rows);
    assert_eq!(
        p.rows.last(),
        Some(&Row {
            addr: 0x4010,
            line: i64::from(rows[2].line),
            end_sequence: true
        })
    );
}
