//! Lightweight pre-ISA binary format and architecture probing for `gndli-web`.
//!
//! Allows the browser Worker to inspect uploaded ELF, PE, Mach-O, WebAssembly, Linux kernel,
//! or raw firmware blobs and automatically select/fetch the matching `.gisa` specification
//! before any ISA has been loaded.

#![forbid(unsafe_code)]

use gndli_core::{
    ArchId, Endianness, read_u16_be, read_u16_le, read_u32_be, read_u32_le, read_u64_be,
    read_u64_le,
};
use gndli_loader::{BinaryFormat, detect_raw_hints};

use crate::engine::MAX_INPUT_BYTES;
use crate::error::WebError;
use crate::format::format_hex_u64;
use crate::rpc_types::{ProbeHintDto, ProbeResponse};

const WASM_MAGIC: [u8; 4] = *b"\0asm";
const ARM64_IMAGE_MAGIC: u32 = 0x644d_5241;
const RISCV_IMAGE_MAGIC2: u32 = 0x0543_5352;
const MAX_MACHO_LOAD_CMDS: u32 = 4_096;
const LC_MAIN: u32 = 0x8000_0028;

#[derive(Debug)]
struct ProbeResult {
    format: &'static str,
    arch: String,
    endian: &'static str,
    bits: u8,
    language_id: Option<String>,
    compiler_id: Option<&'static str>,
    entry: Option<u64>,
    recommended_board: Option<&'static str>,
    wasm_version: Option<u32>,
    size: usize,
    hints: Vec<ProbeHintDto>,
}

impl ProbeResult {
    fn into_response(self) -> ProbeResponse {
        ProbeResponse {
            format: self.format,
            arch: self.arch,
            endian: self.endian,
            bits: self.bits,
            language_id: self.language_id,
            compiler_id: self.compiler_id,
            entry: self.entry.map(format_hex_u64),
            entry_offset: self.entry,
            size: self.size,
            hints: self.hints,
            recommended_board: self.recommended_board,
            wasm_version: self.wasm_version,
        }
    }
}

/// Probe raw binary bytes without requiring an active SLEIGH ISA or mutating workbench state.
pub(crate) fn probe_binary_bytes(bytes: &[u8]) -> Result<ProbeResponse, WebError> {
    if bytes.is_empty() {
        return Err(WebError::invalid_param("bytes", "input buffer is empty"));
    }
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(WebError::InputTooLarge {
            len: bytes.len(),
            max: MAX_INPUT_BYTES,
        });
    }
    if bytes.starts_with(&WASM_MAGIC) {
        let wasm_version = read_u32_le(bytes, 4);
        return Ok(ProbeResult {
            format: "wasm",
            arch: "wasm32".to_string(),
            endian: "little",
            bits: 32,
            language_id: None,
            compiler_id: None,
            entry: None,
            recommended_board: None,
            wasm_version,
            size: bytes.len(),
            hints: Vec::new(),
        }
        .into_response());
    }
    if bytes.starts_with(b"\x7fELF")
        && let Some(res) = probe_elf(bytes)
    {
        return Ok(res.into_response());
    }
    if let Some(res) = probe_pe(bytes) {
        return Ok(res.into_response());
    }
    if let Some(res) = probe_macho(bytes, bytes.len()) {
        return Ok(res.into_response());
    }
    if let Some(res) = probe_linux_image(bytes) {
        return Ok(res.into_response());
    }
    Ok(probe_raw(bytes).into_response())
}

fn probe_elf(bytes: &[u8]) -> Option<ProbeResult> {
    let class = *bytes.get(4)?;
    let data = *bytes.get(5)?;
    let bits = match class {
        1 => 32u8,
        2 => 64u8,
        _ => return None,
    };
    let endian = match data {
        1 => Endianness::Little,
        2 => Endianness::Big,
        _ => return None,
    };
    let e_machine = read_u16(bytes, 18, endian)?;
    let entry = if bits == 64 {
        read_u64(bytes, 24, endian)
    } else {
        read_u32(bytes, 24, endian).map(u64::from)
    };
    let e = endian_tag(endian);
    let mapped = elf_machine_info(e_machine, bits, e);
    Some(ProbeResult {
        format: "elf",
        arch: mapped.arch.to_string(),
        endian: endian_name(endian),
        bits,
        language_id: mapped.language_id,
        compiler_id: mapped.compiler_id,
        entry,
        recommended_board: mapped.board,
        wasm_version: None,
        size: bytes.len(),
        hints: Vec::new(),
    })
}

struct MachineInfo {
    arch: &'static str,
    language_id: Option<String>,
    compiler_id: Option<&'static str>,
    board: Option<&'static str>,
}

fn elf_machine_info(e_machine: u16, bits: u8, e: &'static str) -> MachineInfo {
    match e_machine {
        3 => MachineInfo {
            arch: "x86",
            language_id: Some(format!("x86:{e}:32:default")),
            compiler_id: Some("gcc"),
            board: None,
        },
        62 => MachineInfo {
            arch: "x86_64",
            language_id: Some(format!("x86:{e}:64:default")),
            compiler_id: Some("gcc"),
            board: Some("x86_64_pc"),
        },
        40 => MachineInfo {
            arch: "arm",
            language_id: Some(format!("ARM:{e}:32:v8")),
            compiler_id: Some("default"),
            board: Some("arm_virt"),
        },
        183 => MachineInfo {
            arch: "aarch64",
            language_id: Some(format!("AARCH64:{e}:64:v8A")),
            compiler_id: Some("default"),
            board: Some("aarch64_virt"),
        },
        243 if bits == 64 => MachineInfo {
            arch: "riscv64",
            language_id: Some(format!("RISCV:{e}:64:default")),
            compiler_id: Some("gcc"),
            board: Some("riscv64_virt"),
        },
        243 => MachineInfo {
            arch: "riscv32",
            language_id: Some(format!("RISCV:{e}:32:default")),
            compiler_id: Some("gcc"),
            board: None,
        },
        8 if bits == 64 => MachineInfo {
            arch: "mips64",
            language_id: Some(format!("MIPS:{e}:64:default")),
            compiler_id: Some("default"),
            board: None,
        },
        8 => MachineInfo {
            arch: "mips32",
            language_id: Some(format!("MIPS:{e}:32:default")),
            compiler_id: Some("default"),
            board: None,
        },
        20 => MachineInfo {
            arch: "powerpc",
            language_id: Some(format!("PowerPC:{e}:32:default")),
            compiler_id: Some("default"),
            board: None,
        },
        21 => MachineInfo {
            arch: "powerpc64",
            language_id: Some(format!("PowerPC:{e}:64:default")),
            compiler_id: Some("default"),
            board: None,
        },
        2 => MachineInfo {
            arch: "sparc",
            language_id: Some("sparc:BE:32:default".to_string()),
            compiler_id: Some("default"),
            board: None,
        },
        43 => MachineInfo {
            arch: "sparc64",
            language_id: Some("sparc:BE:64:default".to_string()),
            compiler_id: Some("default"),
            board: None,
        },
        258 if bits == 64 => MachineInfo {
            arch: "loongarch64",
            language_id: Some("Loongarch:LE:64:lp64d".to_string()),
            compiler_id: Some("default"),
            board: None,
        },
        258 => MachineInfo {
            arch: "loongarch32",
            language_id: Some("Loongarch:LE:32:ilp32d".to_string()),
            compiler_id: Some("default"),
            board: None,
        },
        4 => MachineInfo {
            arch: "m68k",
            language_id: Some("68000:BE:32:default".to_string()),
            compiler_id: Some("default"),
            board: None,
        },
        42 => MachineInfo {
            arch: "superh4",
            language_id: Some(format!("SuperH4:{e}:32:default")),
            compiler_id: Some("default"),
            board: None,
        },
        83 => MachineInfo {
            arch: "avr8",
            language_id: Some("avr8:LE:16:default".to_string()),
            compiler_id: Some("gcc"),
            board: None,
        },
        105 => MachineInfo {
            arch: "msp430",
            language_id: Some("TI_MSP430:LE:16:default".to_string()),
            compiler_id: Some("default"),
            board: None,
        },
        247 => MachineInfo {
            arch: "ebpf",
            language_id: Some(format!("eBPF:{e}:64:default")),
            compiler_id: Some("default"),
            board: None,
        },
        _ => MachineInfo {
            arch: "unknown",
            language_id: None,
            compiler_id: None,
            board: None,
        },
    }
}

fn probe_pe(bytes: &[u8]) -> Option<ProbeResult> {
    if !bytes.starts_with(b"MZ") {
        return None;
    }
    let lfanew = usize::try_from(read_u32_le(bytes, 0x3c)?).unwrap_or(usize::MAX);
    if bytes.get(lfanew..lfanew.checked_add(4)?) != Some(b"PE\0\0".as_slice()) {
        return None;
    }
    let coff = lfanew.checked_add(4)?;
    let machine = read_u16_le(bytes, coff)?;
    let opt_size = usize::from(read_u16_le(bytes, coff.checked_add(16)?)?);
    let opt = coff.checked_add(20)?;
    let opt_magic = if opt_size >= 2 {
        read_u16_le(bytes, opt)
    } else {
        None
    };
    let entry_rva = if opt_size >= 20 {
        read_u32_le(bytes, opt.checked_add(16)?)
    } else {
        None
    };
    let image_base = match opt_magic {
        Some(0x20b) if opt_size >= 32 => read_u64_le(bytes, opt.checked_add(24)?),
        Some(0x10b) if opt_size >= 32 => read_u32_le(bytes, opt.checked_add(28)?).map(u64::from),
        _ => None,
    };
    let entry = match (image_base, entry_rva) {
        (Some(base), Some(rva)) => Some(base.wrapping_add(u64::from(rva))),
        (None, Some(rva)) => Some(u64::from(rva)),
        _ => None,
    };
    struct PeMachine {
        arch: &'static str,
        bits: u8,
        lang: Option<&'static str>,
        board: Option<&'static str>,
    }
    let pe_mach = match machine {
        0x014c => PeMachine {
            arch: "x86",
            bits: 32,
            lang: Some("x86:LE:32:default"),
            board: None,
        },
        0x8664 => PeMachine {
            arch: "x86_64",
            bits: 64,
            lang: Some("x86:LE:64:default"),
            board: Some("x86_64_pc"),
        },
        0x01c0 | 0x01c4 => PeMachine {
            arch: "arm",
            bits: 32,
            lang: Some("ARM:LE:32:v8"),
            board: Some("arm_virt"),
        },
        0xaa64 => PeMachine {
            arch: "aarch64",
            bits: 64,
            lang: Some("AARCH64:LE:64:v8A"),
            board: Some("aarch64_virt"),
        },
        0x5032 => PeMachine {
            arch: "riscv32",
            bits: 32,
            lang: Some("RISCV:LE:32:default"),
            board: None,
        },
        0x5064 => PeMachine {
            arch: "riscv64",
            bits: 64,
            lang: Some("RISCV:LE:64:default"),
            board: Some("riscv64_virt"),
        },
        _ => {
            let bits = if opt_magic == Some(0x20b) { 64 } else { 32 };
            PeMachine {
                arch: "unknown",
                bits,
                lang: None,
                board: None,
            }
        }
    };
    Some(ProbeResult {
        format: "pe",
        arch: pe_mach.arch.to_string(),
        endian: "little",
        bits: pe_mach.bits,
        language_id: pe_mach.lang.map(String::from),
        compiler_id: Some("windows"),
        entry,
        recommended_board: pe_mach.board,
        wasm_version: None,
        size: bytes.len(),
        hints: Vec::new(),
    })
}

fn probe_macho(bytes: &[u8], total_size: usize) -> Option<ProbeResult> {
    let magic_be = read_u32_be(bytes, 0)?;
    match magic_be {
        0xcafe_babe | 0xbeba_feca => {
            let endian = if magic_be == 0xcafe_babe {
                Endianness::Big
            } else {
                Endianness::Little
            };
            let nfat = read_u32(bytes, 4, endian)?;
            if nfat == 0 {
                return None;
            }
            let offset = usize::try_from(read_u32(bytes, 16, endian)?).unwrap_or(usize::MAX);
            let slice_size = usize::try_from(read_u32(bytes, 20, endian)?).unwrap_or(usize::MAX);
            let end = offset.checked_add(slice_size)?;
            let slice = bytes.get(offset..end)?;
            return probe_macho(slice, total_size);
        }
        0xfeed_face | 0xcefa_edfe | 0xfeed_facf | 0xcffa_edfe => {}
        _ => return None,
    }
    struct MachoHeader {
        bits: u8,
        endian: Endianness,
        hdr_size: usize,
    }
    let hdr = match magic_be {
        0xfeed_face => MachoHeader {
            bits: 32,
            endian: Endianness::Big,
            hdr_size: 28,
        },
        0xcefa_edfe => MachoHeader {
            bits: 32,
            endian: Endianness::Little,
            hdr_size: 28,
        },
        0xfeed_facf => MachoHeader {
            bits: 64,
            endian: Endianness::Big,
            hdr_size: 32,
        },
        0xcffa_edfe => MachoHeader {
            bits: 64,
            endian: Endianness::Little,
            hdr_size: 32,
        },
        _ => return None,
    };
    let cputype = read_u32(bytes, 4, hdr.endian)?;
    let ncmds = read_u32(bytes, 16, hdr.endian)?.min(MAX_MACHO_LOAD_CMDS);
    let mut entry = None;
    let mut cursor = hdr.hdr_size;
    for _ in 0..ncmds {
        let Some(cmd) = read_u32(bytes, cursor, hdr.endian) else {
            break;
        };
        let Some(cmdsize) = read_u32(bytes, cursor.saturating_add(4), hdr.endian) else {
            break;
        };
        if cmdsize < 8 {
            break;
        }
        if cmd == LC_MAIN && cmdsize >= 16 {
            entry = read_u64(bytes, cursor.saturating_add(8), hdr.endian);
            break;
        }
        let Some(next) = cursor.checked_add(cmdsize as usize) else {
            break;
        };
        cursor = next;
    }
    let e = endian_tag(hdr.endian);
    struct MachoCpu {
        arch: &'static str,
        lang: Option<String>,
        compiler: Option<&'static str>,
    }
    let cpu = match cputype {
        7 => MachoCpu {
            arch: "x86",
            lang: Some(format!("x86:{e}:32:default")),
            compiler: Some("gcc"),
        },
        0x0100_0007 => MachoCpu {
            arch: "x86_64",
            lang: Some(format!("x86:{e}:64:default")),
            compiler: Some("gcc"),
        },
        12 => MachoCpu {
            arch: "arm",
            lang: Some(format!("ARM:{e}:32:v8")),
            compiler: Some("default"),
        },
        0x0100_000c => MachoCpu {
            arch: "aarch64",
            lang: Some(format!("AARCH64:{e}:64:v8A")),
            compiler: Some("default"),
        },
        18 => MachoCpu {
            arch: "powerpc",
            lang: Some(format!("PowerPC:{e}:32:default")),
            compiler: Some("default"),
        },
        0x0100_0012 => MachoCpu {
            arch: "powerpc64",
            lang: Some(format!("PowerPC:{e}:64:default")),
            compiler: Some("default"),
        },
        _ => MachoCpu {
            arch: "unknown",
            lang: None,
            compiler: None,
        },
    };
    Some(ProbeResult {
        format: "macho",
        arch: cpu.arch.to_string(),
        endian: endian_name(hdr.endian),
        bits: hdr.bits,
        language_id: cpu.lang,
        compiler_id: cpu.compiler,
        entry,
        recommended_board: None,
        wasm_version: None,
        size: total_size,
        hints: Vec::new(),
    })
}

fn probe_linux_image(bytes: &[u8]) -> Option<ProbeResult> {
    if bytes.len() >= 0x40 {
        let magic = read_u32_le(bytes, 0x38)?;
        if magic == ARM64_IMAGE_MAGIC {
            let text_off = read_u64_le(bytes, 8).unwrap_or(0);
            let flags = read_u64_le(bytes, 24).unwrap_or(0);
            let eff = if text_off == 0 {
                if (flags & 0x8) != 0 {
                    0x0020_0000
                } else {
                    0x0008_0000
                }
            } else {
                text_off
            };
            return Some(ProbeResult {
                format: "linux_arm64",
                arch: "aarch64".to_string(),
                endian: "little",
                bits: 64,
                language_id: Some("AARCH64:LE:64:v8A".to_string()),
                compiler_id: Some("default"),
                entry: Some(0x4000_0000u64.wrapping_add(eff)),
                recommended_board: Some("aarch64_virt"),
                wasm_version: None,
                size: bytes.len(),
                hints: Vec::new(),
            });
        }
        if magic == RISCV_IMAGE_MAGIC2 {
            let text_off = read_u64_le(bytes, 8).unwrap_or(0);
            let eff = if text_off == 0 { 0x0020_0000 } else { text_off };
            return Some(ProbeResult {
                format: "linux_riscv64",
                arch: "riscv64".to_string(),
                endian: "little",
                bits: 64,
                language_id: Some("RISCV:LE:64:default".to_string()),
                compiler_id: Some("gcc"),
                entry: Some(0x8000_0000u64.wrapping_add(eff)),
                recommended_board: Some("riscv64_virt"),
                wasm_version: None,
                size: bytes.len(),
                hints: Vec::new(),
            });
        }
    }
    if bytes.len() >= 0x206 && bytes.get(0x202..0x206) == Some(b"HdrS".as_slice()) {
        return Some(ProbeResult {
            format: "linux_bzimage",
            arch: "x86_64".to_string(),
            endian: "little",
            bits: 64,
            language_id: Some("x86:LE:64:default".to_string()),
            compiler_id: Some("gcc"),
            entry: Some(0x0010_0000),
            recommended_board: Some("x86_64_pc"),
            wasm_version: None,
            size: bytes.len(),
            hints: Vec::new(),
        });
    }
    None
}

fn probe_raw(bytes: &[u8]) -> ProbeResult {
    let raw_hints = detect_raw_hints(bytes);
    let hints: Vec<ProbeHintDto> = raw_hints
        .iter()
        .take(5)
        .map(|h| {
            let lang = language_for_arch(BinaryFormat::Raw, h.arch, h.endian);
            ProbeHintDto {
                arch: h.arch.to_string(),
                endian: endian_name(h.endian),
                bits: h.arch.default_pointer_bytes().unwrap_or(4) * 8,
                language_id: lang.language_id,
                base_addr: h.base_addr.map(format_hex_u64),
                entry: h.entry_point.map(format_hex_u64),
                confidence_bps: h.confidence.0,
                reason: h.reason.clone(),
            }
        })
        .collect();
    if let Some(top) = raw_hints.first() {
        let lang = language_for_arch(BinaryFormat::Raw, top.arch, top.endian);
        let bits = top.arch.default_pointer_bytes().unwrap_or(4) * 8;
        let board = match top.arch {
            ArchId::Thumb => Some("cortex_m33_tz"),
            ArchId::Arm => Some("arm_virt"),
            ArchId::Aarch64 => Some("aarch64_virt"),
            ArchId::Riscv64 => Some("riscv64_virt"),
            ArchId::X86_64 => Some("x86_64_pc"),
            _ => None,
        };
        return ProbeResult {
            format: "raw",
            arch: top.arch.to_string(),
            endian: endian_name(top.endian),
            bits,
            language_id: lang.language_id,
            compiler_id: lang.compiler_id,
            entry: top.entry_point.or(top.base_addr),
            recommended_board: board,
            wasm_version: None,
            size: bytes.len(),
            hints,
        };
    }
    ProbeResult {
        format: "raw",
        arch: "unknown".to_string(),
        endian: "little",
        bits: 0,
        language_id: None,
        compiler_id: None,
        entry: None,
        recommended_board: None,
        wasm_version: None,
        size: bytes.len(),
        hints,
    }
}

struct LangSelection {
    language_id: Option<String>,
    compiler_id: Option<&'static str>,
}

fn language_for_arch(format: BinaryFormat, arch: ArchId, endian: Endianness) -> LangSelection {
    let e = endian_tag(endian);
    let (language_id, base_cc) = match arch {
        ArchId::X86_64 => (Some(format!("x86:{e}:64:default")), Some("gcc")),
        ArchId::X86 => (Some(format!("x86:{e}:32:default")), Some("gcc")),
        ArchId::Aarch64 => (Some(format!("AARCH64:{e}:64:v8A")), Some("default")),
        ArchId::Arm | ArchId::Thumb => (Some(format!("ARM:{e}:32:v8")), Some("default")),
        ArchId::Riscv64 => (Some(format!("RISCV:{e}:64:default")), Some("gcc")),
        ArchId::Riscv32 => (Some(format!("RISCV:{e}:32:default")), Some("gcc")),
        ArchId::Mips32 => (Some(format!("MIPS:{e}:32:default")), Some("default")),
        ArchId::Mips64 => (Some(format!("MIPS:{e}:64:default")), Some("default")),
        ArchId::Custom(_) => (None, None),
    };
    let compiler_id = match (format, arch) {
        (BinaryFormat::Pe, ArchId::X86 | ArchId::X86_64 | ArchId::Aarch64 | ArchId::Arm) => {
            Some("windows")
        }
        _ => base_cc,
    };
    LangSelection {
        language_id,
        compiler_id,
    }
}

const fn endian_tag(endian: Endianness) -> &'static str {
    match endian {
        Endianness::Little => "LE",
        Endianness::Big => "BE",
    }
}

const fn endian_name(endian: Endianness) -> &'static str {
    match endian {
        Endianness::Little => "little",
        Endianness::Big => "big",
    }
}

fn read_u16(bytes: &[u8], off: usize, endian: Endianness) -> Option<u16> {
    match endian {
        Endianness::Little => read_u16_le(bytes, off),
        Endianness::Big => read_u16_be(bytes, off),
    }
}

fn read_u32(bytes: &[u8], off: usize, endian: Endianness) -> Option<u32> {
    match endian {
        Endianness::Little => read_u32_le(bytes, off),
        Endianness::Big => read_u32_be(bytes, off),
    }
}

fn read_u64(bytes: &[u8], off: usize, endian: Endianness) -> Option<u64> {
    match endian {
        Endianness::Little => read_u64_le(bytes, off),
        Endianness::Big => read_u64_be(bytes, off),
    }
}
