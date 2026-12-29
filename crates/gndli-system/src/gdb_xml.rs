//! GDB `target.xml` register description synthesis from `gndli-sleigh` [`IsaInfo`].

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt::Write as _;

use gndli_core::{Address, AddressSpaceId, ArchId, Varnode};
use gndli_emu::{Emulator, Value};
use gndli_sleigh::IsaInfo;

/// Controls whether GDB `target.xml` emits strictly SLEIGH-backed varnodes or adds
/// GDB-required architectural registers (packed flags, zero-extended segments, etc.).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GdbXmlMode {
    /// Emit strictly 1:1 SLEIGH [`Varnode`]-backed registers (default for `GdbServer::new`).
    #[default]
    StrictSleigh,
    /// Emit full `gdb-multiarch`-accepted core feature descriptions using [`GdbRegBacking`].
    GdbCompat,
}

/// Describes how a GDB register's wire bytes map onto `gndli-emu` architectural state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GdbRegBacking {
    /// Direct 1:1 SLEIGH register varnode.
    Varnode(Varnode),
    /// Bit-packed flags synthesized from individual 1-byte SLEIGH flag varnodes `(vn, bit_pos)`.
    PackedFlags {
        /// `(flag_varnode, bit_position)` pairs packed into a 32-bit little/target-endian word.
        bits: Vec<(Varnode, u8)>,
        /// Reserved bit positions always set to `1` on read (e.g. bit 1 of x86 `eflags`).
        fixed_ones: u32,
    },
    /// Narrower SLEIGH register varnode zero-extended to `GdbRegDesc::byte_size` on the wire.
    ZeroExt(Varnode),
    /// Register required by GDB's core XML schema with no live SLEIGH backing (reads `0`).
    UnmodeledZero,
}

/// Single register entry shared between `target.xml` and GDB RSP `g`/`G`/`p`/`P` packets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdbRegDesc {
    /// GDB register number (`0..N`).
    pub regnum: usize,
    /// Display name emitted in `target.xml`.
    pub gdb_name: String,
    /// Primary SLEIGH register varnode (zero-sized dummy for [`GdbRegBacking::PackedFlags`] /
    /// [`GdbRegBacking::UnmodeledZero`]).
    pub varnode: Varnode,
    /// Wire width in bytes (`bitsize / 8`).
    pub byte_size: u32,
    /// Backing storage mapping used for `g`/`G`/`p`/`P` packet encoding/decoding.
    pub backing: GdbRegBacking,
    /// Optional GDB register type attribute (`code_ptr`, `data_ptr`, `int`, etc.).
    pub reg_type: Option<&'static str>,
}

/// Build the canonical, deterministic GDB register list for `info` in [`GdbXmlMode::StrictSleigh`].
///
/// Uses standard GDB core ordering for `x86_64`, `x86`, `aarch64`, `arm`/`thumb`,
/// `riscv64`, and `riscv32`, then appends any remaining non-overlapping architectural
/// registers up to `64` entries for custom/minimal ISAs.
#[must_use]
pub fn gdb_register_list(info: &IsaInfo) -> Vec<GdbRegDesc> {
    gdb_register_list_with_mode(info, GdbXmlMode::StrictSleigh)
}

/// Build the canonical, deterministic GDB register list for `info` under `mode`.
#[must_use]
pub fn gdb_register_list_with_mode(info: &IsaInfo, mode: GdbXmlMode) -> Vec<GdbRegDesc> {
    let preferred: &[(&str, &str, Option<&str>)] = match info.arch {
        ArchId::X86_64 => &[
            ("rax", "RAX", None),
            ("rbx", "RBX", None),
            ("rcx", "RCX", None),
            ("rdx", "RDX", None),
            ("rsi", "RSI", None),
            ("rdi", "RDI", None),
            ("rbp", "RBP", Some("data_ptr")),
            ("rsp", "RSP", Some("data_ptr")),
            ("r8", "R8", None),
            ("r9", "R9", None),
            ("r10", "R10", None),
            ("r11", "R11", None),
            ("r12", "R12", None),
            ("r13", "R13", None),
            ("r14", "R14", None),
            ("r15", "R15", None),
            ("rip", "RIP", Some("code_ptr")),
            ("eflags", "rflags", None),
        ],
        ArchId::X86 => &[
            ("eax", "EAX", None),
            ("ecx", "ECX", None),
            ("edx", "EDX", None),
            ("ebx", "EBX", None),
            ("esp", "ESP", Some("data_ptr")),
            ("ebp", "EBP", Some("data_ptr")),
            ("esi", "ESI", None),
            ("edi", "EDI", None),
            ("eip", "EIP", Some("code_ptr")),
            ("eflags", "eflags", None),
        ],
        ArchId::Aarch64 => &[
            ("x0", "x0", None),
            ("x1", "x1", None),
            ("x2", "x2", None),
            ("x3", "x3", None),
            ("x4", "x4", None),
            ("x5", "x5", None),
            ("x6", "x6", None),
            ("x7", "x7", None),
            ("x8", "x8", None),
            ("x9", "x9", None),
            ("x10", "x10", None),
            ("x11", "x11", None),
            ("x12", "x12", None),
            ("x13", "x13", None),
            ("x14", "x14", None),
            ("x15", "x15", None),
            ("x16", "x16", None),
            ("x17", "x17", None),
            ("x18", "x18", None),
            ("x19", "x19", None),
            ("x20", "x20", None),
            ("x21", "x21", None),
            ("x22", "x22", None),
            ("x23", "x23", None),
            ("x24", "x24", None),
            ("x25", "x25", None),
            ("x26", "x26", None),
            ("x27", "x27", None),
            ("x28", "x28", None),
            ("x29", "x29", Some("data_ptr")),
            ("x30", "x30", Some("code_ptr")),
            ("sp", "sp", Some("data_ptr")),
            ("pc", "pc", Some("code_ptr")),
        ],
        ArchId::Arm | ArchId::Thumb => &[
            ("r0", "r0", None),
            ("r1", "r1", None),
            ("r2", "r2", None),
            ("r3", "r3", None),
            ("r4", "r4", None),
            ("r5", "r5", None),
            ("r6", "r6", None),
            ("r7", "r7", None),
            ("r8", "r8", None),
            ("r9", "r9", None),
            ("r10", "r10", None),
            ("r11", "r11", Some("data_ptr")),
            ("r12", "r12", None),
            ("sp", "sp", Some("data_ptr")),
            ("lr", "lr", Some("code_ptr")),
            ("pc", "pc", Some("code_ptr")),
            ("cpsr", "cpsr", None),
        ],
        ArchId::Riscv64 | ArchId::Riscv32 => &[
            ("zero", "zero", None),
            ("ra", "ra", Some("code_ptr")),
            ("sp", "sp", Some("data_ptr")),
            ("gp", "gp", Some("data_ptr")),
            ("tp", "tp", Some("data_ptr")),
            ("t0", "t0", None),
            ("t1", "t1", None),
            ("t2", "t2", None),
            ("fp", "s0", Some("data_ptr")),
            ("s1", "s1", None),
            ("a0", "a0", None),
            ("a1", "a1", None),
            ("a2", "a2", None),
            ("a3", "a3", None),
            ("a4", "a4", None),
            ("a5", "a5", None),
            ("a6", "a6", None),
            ("a7", "a7", None),
            ("s2", "s2", None),
            ("s3", "s3", None),
            ("s4", "s4", None),
            ("s5", "s5", None),
            ("s6", "s6", None),
            ("s7", "s7", None),
            ("s8", "s8", None),
            ("s9", "s9", None),
            ("s10", "s10", None),
            ("s11", "s11", None),
            ("t3", "t3", None),
            ("t4", "t4", None),
            ("t5", "t5", None),
            ("t6", "t6", None),
            ("pc", "pc", Some("code_ptr")),
        ],
        ArchId::Mips32 | ArchId::Mips64 | ArchId::Custom(_) => &[],
    };

    let mut out = Vec::new();
    let mut used_offsets = BTreeSet::new();
    let mut used_names = BTreeSet::new();

    for &(gdb_name, sleigh_name, reg_type) in preferred {
        if mode == GdbXmlMode::GdbCompat && info.arch == ArchId::X86_64 && gdb_name == "eflags" {
            let _ins = used_names.insert("eflags".to_string());
            let flag_specs: &[(&str, u8)] = &[
                ("CF", 0),
                ("PF", 2),
                ("AF", 4),
                ("ZF", 6),
                ("SF", 7),
                ("TF", 8),
                ("IF", 9),
                ("DF", 10),
                ("OF", 11),
            ];
            let mut bits = Vec::new();
            for &(fname, bit) in flag_specs {
                if let Some(fvn) = lookup_reg_ci(info, fname) {
                    bits.push((fvn, bit));
                }
            }
            let backing = if bits.is_empty() {
                lookup_reg_ci(info, "eflags")
                    .or_else(|| lookup_reg_ci(info, "rflags"))
                    .map_or(GdbRegBacking::UnmodeledZero, GdbRegBacking::Varnode)
            } else {
                GdbRegBacking::PackedFlags {
                    bits,
                    fixed_ones: 1 << 1,
                }
            };
            out.push(GdbRegDesc {
                regnum: out.len(),
                gdb_name: "eflags".to_string(),
                varnode: Varnode {
                    space: AddressSpaceId(0),
                    offset: 0,
                    size: 4,
                },
                byte_size: 4,
                backing,
                reg_type: Some("int"),
            });
            continue;
        }
        if let Some(vn) = lookup_reg_ci(info, sleigh_name)
            && vn.size > 0
            && vn.size <= 16
            && used_names.insert(gdb_name.to_string())
        {
            let _ins = used_offsets.insert(vn.offset);
            out.push(GdbRegDesc {
                regnum: out.len(),
                gdb_name: gdb_name.to_string(),
                varnode: vn,
                byte_size: vn.size,
                backing: GdbRegBacking::Varnode(vn),
                reg_type,
            });
        }
    }

    if mode == GdbXmlMode::GdbCompat && !out.is_empty() {
        append_compat_regs(info, &mut out, &mut used_names);
    }

    if out.is_empty() {
        // Fallback: enumerate widest non-overlapping registers from IsaInfo.
        let mut occupied_end = 0u64;
        for def in info.registers.all() {
            if out.len() >= 64 {
                break;
            }
            if def.size == 0 || def.size > 16 || def.offset < occupied_end {
                continue;
            }
            let sanitized = sanitize_reg_name(&def.name);
            if sanitized.is_empty() || !used_names.insert(sanitized.clone()) {
                continue;
            }
            let is_pc = info.program_counter.as_deref() == Some(def.name.as_str());
            let is_sp = info.stack_pointer.as_deref() == Some(def.name.as_str());
            let reg_type = if is_pc {
                Some("code_ptr")
            } else if is_sp {
                Some("data_ptr")
            } else {
                None
            };
            occupied_end = def.end_offset();
            let vn = def.varnode(info.register_space);
            out.push(GdbRegDesc {
                regnum: out.len(),
                gdb_name: sanitized,
                varnode: vn,
                byte_size: vn.size,
                backing: GdbRegBacking::Varnode(vn),
                reg_type,
            });
        }
    }
    out
}

/// Synthesize a strictly well-formed GDB `target.xml` document for `info` in
/// [`GdbXmlMode::StrictSleigh`].
///
/// Use [`synthesize_target_xml_with_mode`] with [`GdbXmlMode::GdbCompat`] for full
/// `gdb-multiarch` compatibility on `aarch64` (packed `cpsr` from `NG`/`ZR`/`CY`/`OV`) and
/// `x86_64` (32-bit packed `eflags`, zero-extended `cs`..`gs`, `st0`..`st7`, `fctrl`..`fop`).
#[must_use]
pub fn synthesize_target_xml(info: &IsaInfo) -> String {
    synthesize_target_xml_with_mode(info, GdbXmlMode::StrictSleigh)
}

/// Synthesize a strictly well-formed GDB `target.xml` document for `info` under `mode`.
#[must_use]
pub fn synthesize_target_xml_with_mode(info: &IsaInfo, mode: GdbXmlMode) -> String {
    let (arch_name, feature_name) = match info.arch {
        ArchId::X86_64 => ("i386:x86-64", "org.gnu.gdb.i386.core"),
        ArchId::X86 => ("i386", "org.gnu.gdb.i386.core"),
        ArchId::Aarch64 => ("aarch64", "org.gnu.gdb.aarch64.core"),
        ArchId::Arm | ArchId::Thumb => ("arm", "org.gnu.gdb.arm.core"),
        ArchId::Riscv64 => ("riscv:rv64", "org.gnu.gdb.riscv.cpu"),
        ArchId::Riscv32 => ("riscv:rv32", "org.gnu.gdb.riscv.cpu"),
        ArchId::Mips32 => ("mips", "org.gnu.gdb.mips.cpu"),
        ArchId::Mips64 => ("mips:isa64", "org.gnu.gdb.mips.cpu"),
        ArchId::Custom(_) => ("unknown", "org.gondeli.core"),
    };
    let regs = gdb_register_list_with_mode(info, mode);
    let mut xml = String::from("<?xml version=\"1.0\"?>\n");
    xml.push_str("<target version=\"1.0\">\n");
    let _w = writeln!(
        xml,
        "  <architecture>{}</architecture>",
        escape_xml(arch_name)
    );
    let _w = writeln!(xml, "  <feature name=\"{}\">", escape_xml(feature_name));
    for r in &regs {
        let bits = u64::from(r.byte_size) * 8;
        let name = escape_xml(&r.gdb_name);
        match r.reg_type {
            Some(ty) => {
                let _w = writeln!(
                    xml,
                    "    <reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{}\" type=\"{ty}\"/>",
                    r.regnum
                );
            }
            None => {
                let _w = writeln!(
                    xml,
                    "    <reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{}\"/>",
                    r.regnum
                );
            }
        }
    }
    xml.push_str("  </feature>\n");
    xml.push_str("</target>\n");
    xml
}

fn append_compat_regs(
    info: &IsaInfo,
    out: &mut Vec<GdbRegDesc>,
    used_names: &mut BTreeSet<String>,
) {
    match info.arch {
        ArchId::Aarch64 => {
            if used_names.insert("cpsr".to_string()) {
                let mut bits = Vec::new();
                for &(fname, bit) in &[("NG", 31u8), ("ZR", 30), ("CY", 29), ("OV", 28)] {
                    if let Some(vn) = lookup_reg_ci(info, fname) {
                        bits.push((vn, bit));
                    }
                }
                let backing = if bits.is_empty() {
                    GdbRegBacking::UnmodeledZero
                } else {
                    GdbRegBacking::PackedFlags {
                        bits,
                        fixed_ones: 0,
                    }
                };
                out.push(GdbRegDesc {
                    regnum: out.len(),
                    gdb_name: "cpsr".to_string(),
                    varnode: Varnode {
                        space: AddressSpaceId(0),
                        offset: 0,
                        size: 4,
                    },
                    byte_size: 4,
                    backing,
                    reg_type: Some("int"),
                });
            }
        }
        ArchId::X86_64 => {
            for &(gdb_name, sleigh_name) in &[
                ("cs", "CS"),
                ("ss", "SS"),
                ("ds", "DS"),
                ("es", "ES"),
                ("fs", "FS"),
                ("gs", "GS"),
            ] {
                if used_names.insert(gdb_name.to_string()) {
                    let (varnode, backing) = match lookup_reg_ci(info, sleigh_name) {
                        Some(vn) if vn.size == 4 => (vn, GdbRegBacking::Varnode(vn)),
                        Some(vn) if vn.size > 0 && vn.size < 4 => (vn, GdbRegBacking::ZeroExt(vn)),
                        _ => (
                            Varnode {
                                space: AddressSpaceId(0),
                                offset: 0,
                                size: 4,
                            },
                            GdbRegBacking::UnmodeledZero,
                        ),
                    };
                    out.push(GdbRegDesc {
                        regnum: out.len(),
                        gdb_name: gdb_name.to_string(),
                        varnode,
                        byte_size: 4,
                        backing,
                        reg_type: Some("int"),
                    });
                }
            }
            for i in 0..8usize {
                let gdb_name = format!("st{i}");
                let sleigh_name = format!("ST{i}");
                if used_names.insert(gdb_name.clone()) {
                    let (varnode, backing) = match lookup_reg_ci(info, &sleigh_name) {
                        Some(vn) if vn.size == 10 => (vn, GdbRegBacking::Varnode(vn)),
                        _ => (
                            Varnode {
                                space: AddressSpaceId(0),
                                offset: 0,
                                size: 10,
                            },
                            GdbRegBacking::UnmodeledZero,
                        ),
                    };
                    out.push(GdbRegDesc {
                        regnum: out.len(),
                        gdb_name,
                        varnode,
                        byte_size: 10,
                        backing,
                        reg_type: Some("i387_ext"),
                    });
                }
            }
            for &(gdb_name, sleigh_opt) in &[
                ("fctrl", Some("FPUControlWord")),
                ("fstat", Some("FPUStatusWord")),
                ("ftag", Some("FPUTagWord")),
                ("fiseg", None),
                ("fioff", None),
                ("foseg", None),
                ("fooff", None),
                ("fop", None),
            ] {
                if used_names.insert(gdb_name.to_string()) {
                    let (varnode, backing) = match sleigh_opt.and_then(|n| lookup_reg_ci(info, n)) {
                        Some(vn) if vn.size == 4 => (vn, GdbRegBacking::Varnode(vn)),
                        Some(vn) if vn.size > 0 && vn.size < 4 => (vn, GdbRegBacking::ZeroExt(vn)),
                        _ => (
                            Varnode {
                                space: AddressSpaceId(0),
                                offset: 0,
                                size: 4,
                            },
                            GdbRegBacking::UnmodeledZero,
                        ),
                    };
                    out.push(GdbRegDesc {
                        regnum: out.len(),
                        gdb_name: gdb_name.to_string(),
                        varnode,
                        byte_size: 4,
                        backing,
                        reg_type: Some("int"),
                    });
                }
            }
        }
        _ => {}
    }
}

pub(crate) fn encode_reg_hex(emu: &Emulator, desc: &GdbRegDesc, out: &mut String) {
    let sz = (desc.byte_size as usize).min(64);
    let mut raw = [0u8; 64];
    let endian = emu.isa_info().endian;
    match &desc.backing {
        GdbRegBacking::Varnode(vn) => {
            if let Ok(val) = emu.cpu().read_varnode(*vn) {
                let n = (vn.size as usize).min(sz);
                let mut tmp = [0u8; 64];
                val.write_guest_bytes(&mut tmp[..vn.size as usize], endian);
                raw[..n].copy_from_slice(&tmp[..n]);
            }
        }
        GdbRegBacking::ZeroExt(vn) => {
            if let Ok(val) = emu.cpu().read_varnode(*vn) {
                let wide = Value::from_u64(val.as_u64(), sz as u8);
                wide.write_guest_bytes(&mut raw[..sz], endian);
            }
        }
        GdbRegBacking::PackedFlags { bits, fixed_ones } => {
            let mut word = *fixed_ones;
            for &(vn, bit) in bits {
                if bit < 32 && emu.cpu().read_varnode(vn).is_ok_and(|v| !v.is_zero()) {
                    word |= 1u32 << bit;
                }
            }
            let wide = Value::from_u64(u64::from(word), sz as u8);
            wide.write_guest_bytes(&mut raw[..sz], endian);
        }
        GdbRegBacking::UnmodeledZero => {}
    }
    for &b in &raw[..sz] {
        out.push(hex_nibble(b >> 4) as char);
        out.push(hex_nibble(b & 0x0f) as char);
    }
}

pub(crate) fn write_reg_bytes(
    emu: &mut Emulator,
    desc: &GdbRegDesc,
    bytes: &[u8],
) -> Result<(), ()> {
    let endian = emu.isa_info().endian;
    match &desc.backing {
        GdbRegBacking::Varnode(vn) => {
            let val = Value::from_guest_bytes(bytes, endian).map_err(|_e| ())?;
            emu.cpu_mut().write_varnode(*vn, &val).map_err(|_e| ())?;
            if emu.isa_info().pc_varnode() == Some(*vn) {
                let sp = emu.isa_info().default_space;
                emu.set_pc(Address::new(sp, val.as_u64()));
            }
            Ok(())
        }
        GdbRegBacking::ZeroExt(vn) => {
            let val = Value::from_guest_bytes(bytes, endian).map_err(|_e| ())?;
            let narrow = Value::from_u64(val.as_u64(), vn.size as u8);
            emu.cpu_mut().write_varnode(*vn, &narrow).map_err(|_e| ())?;
            Ok(())
        }
        GdbRegBacking::PackedFlags { bits, .. } => {
            let val = Value::from_guest_bytes(bytes, endian).map_err(|_e| ())?;
            let word = val.as_u64();
            for &(vn, bit) in bits {
                if bit < 32 {
                    let set = ((word >> bit) & 1) != 0;
                    let fv = Value::from_bool(set, (vn.size as u8).max(1));
                    emu.cpu_mut().write_varnode(vn, &fv).map_err(|_e| ())?;
                }
            }
            Ok(())
        }
        GdbRegBacking::UnmodeledZero => Ok(()),
    }
}

const fn hex_nibble(n: u8) -> u8 {
    match n & 0x0f {
        d @ 0..=9 => b'0' + d,
        d => b'a' + (d - 10),
    }
}

fn lookup_reg_ci(info: &IsaInfo, name: &str) -> Option<Varnode> {
    if let Some(vn) = info.registers.varnode_by_name(name) {
        return Some(vn);
    }
    info.registers
        .all()
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case(name))
        .map(|r| r.varnode(info.register_space))
}

fn sanitize_reg_name(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
        .collect()
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}
