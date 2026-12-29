// SPDX-License-Identifier: MIT OR Apache-2.0
//! Read-only strongly-typed MCP v2 `patch` composite tool handler and shared assembly / patching
//! helpers bridging `gndli-sleigh` and `gndli-loader` for `gndli-cli` and `gndli-ffi`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use crate::codec::{decode_hex, encode_hex, format_hex_addr, parse_arch};
use crate::error::AgentError;
use gndli_core::{ArchId, Endianness, Perms};
use gndli_loader::{
    BinaryFormat, DEFAULT_REWRITE_PAGE_ALIGN, InstrumentationStub, MAX_PATCH_FILE_BYTES, PatchMode,
    PatchOp, RewriteHook, append_container_section_in_slice, apply_bps, apply_ips,
    apply_patches_bytes_with_mode, detect_format, encode_bps, encode_ips, find_code_caves,
    is_macho_fat, parse_macho_fat, patch_macho_fat_slice, resolve_va_to_file_offset,
    rewrite_elf_bytes, verify_macho_adhoc, verify_macho_adhoc_slice,
};
use gndli_sleigh::{CompiledIsa, MiniAssembler, emit_detour, emit_nop_sled};
mod dto;

use crate::sandbox::{SandboxMode, strict_meet_sandbox};
use crate::session::{AgentWorkspace, ProjectSession, load_isa_into_cache_opts};
pub use dto::*;

/// Byte length of a BLAKE3 digest.
pub const BLAKE3_DIGEST_BYTES: usize = 32;

/// Maximum input or output binary size (`2 MiB`) permitted by a single in-memory MCP `patch` call
/// (prevents allocation/CRC32/hex-encoding amplification before response-budget truncation).
pub const MCP_MAX_PATCH_BYTES: usize = 2 * 1024 * 1024;

/// Maximum raw hex string length inspected before decoding an `MCP_MAX_PATCH_BYTES` buffer.
const MCP_MAX_HEX_CHARS: usize = MCP_MAX_PATCH_BYTES * 2 + 2;

/// Default minimum byte length for `patch.caves`.
const DEFAULT_CAVE_MIN_LEN: usize = 16;

/// Maximum `min_len` accepted by `patch.caves`.
const MAX_CAVE_MIN_LEN: usize = 65_536;

/// Maximum number of code-cave entries returned by a single MCP `patch.caves` call.
const MCP_MAX_CAVES: usize = 4_096;

/// Maximum NOP sled byte length returned by a single MCP `patch.nop` call.
const MCP_MAX_NOP_BYTES: usize = 65_536;

/// Default 64-bit stack-canary constant when `canary_value` is omitted in `patch.rewrite`.
const DEFAULT_REWRITE_CANARY: u64 = 0xd6ca_4a79_5afe_c0de;

/// Maximum custom machine-code stub length (`64 KiB`) accepted by `patch.rewrite`.
const MAX_REWRITE_STUB_BYTES: usize = 64 * 1024;

/// BPS1 patch container header magic and trailing 3×CRC32 footer length.
const BPS_MAGIC: &[u8] = b"BPS1";
const BPS_FOOTER_LEN: usize = 12;
const BPS_VARINT_TERM_BIT: u8 = 0x80;
const BPS_VARINT_DATA_MASK: u8 = 0x7f;
const BPS_VARINT_STEP_BITS: u32 = 7;

/// IPS patch container header magic, terminator, and record-header widths.
const IPS_MAGIC: &[u8] = b"PATCH";
const IPS_EOF: &[u8] = b"EOF";
const IPS_OFFSET_LEN: usize = 3;
const IPS_SIZE_LEN: usize = 2;
const IPS_RLE_HDR_LEN: usize = 3;

/// PE header layout constants used to detect whether a PE image actually carries a `CheckSum` field.
const PE_DOS_MIN_LEN: usize = 0x40;
const PE_LFANEW_OFF: usize = 0x3c;
const PE_COFF_HDR_LEN: usize = 24;
const PE_OPT_SIZE_OFF: usize = 20;
const PE_OPT_MIN_CKSUM_LEN: usize = 68;
const PE_CKSUM_OPT_OFF: usize = 64;
const PE_CKSUM_FIELD_LEN: usize = 4;
const PE32_MAGIC: u16 = 0x010b;
const PE32_PLUS_MAGIC: u16 = 0x020b;

/// Assemble one or more `;`- or newline-separated instructions via [`MiniAssembler`].
pub fn assemble_insn(arch: ArchId, addr: u64, insn: &str) -> Result<Vec<u8>, AgentError> {
    Ok(MiniAssembler::assemble(arch, addr, insn)?)
}

/// Assemble one or more `;`- or newline-separated instructions and verify every emitted statement
/// by decoding it back through `isa` via [`MiniAssembler::assemble_verified`].
pub fn assemble_insn_verified(
    isa: &CompiledIsa,
    arch: ArchId,
    addr: u64,
    insn: &str,
) -> Result<Vec<u8>, AgentError> {
    if isa.info().endian != Endianness::Little {
        return Err(AgentError::InvalidArgument(format!(
            "MiniAssembler emits little-endian `{arch}` encodings; loaded decoder is big-endian"
        )));
    }
    let mut ctx = isa.default_context();
    match arch {
        ArchId::Thumb => {
            isa.info().set_context_field(&mut ctx, "TMode", 1)?;
        }
        ArchId::Arm if isa.info().context_field("TMode").is_some() => {
            isa.info().set_context_field(&mut ctx, "TMode", 0)?;
        }
        _ => {}
    }
    Ok(MiniAssembler::assemble_verified(
        isa, arch, addr, ctx, insn,
    )?)
}

/// Emit a deterministic control-flow detour trampoline from `from_va` to `to_va`.
pub fn emit_detour_bytes(arch: ArchId, from_va: u64, to_va: u64) -> Result<Vec<u8>, AgentError> {
    Ok(emit_detour(arch, from_va, to_va)?)
}

/// Emit an architectural NOP sled of exact byte length `len`.
pub fn emit_nop_sled_bytes(arch: ArchId, len: usize) -> Result<Vec<u8>, AgentError> {
    Ok(emit_nop_sled(arch, len)?)
}

/// Parse a strict 64-character ASCII hexadecimal BLAKE3 digest (no `0x` prefix or embedded
/// whitespace) into raw 32 bytes.
pub fn parse_blake3_hex(raw: &str) -> Result<[u8; BLAKE3_DIGEST_BYTES], AgentError> {
    let trimmed = raw.trim();
    let expected_chars = BLAKE3_DIGEST_BYTES * 2;
    if trimmed.len() != expected_chars || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(AgentError::InvalidArgument(format!(
            "expected exact {expected_chars}-character ASCII hex BLAKE3 digest (no `0x` prefix or whitespace)"
        )));
    }
    let decoded = decode_hex(trimmed)?;
    decoded.try_into().map_err(|bad: Vec<u8>| {
        AgentError::InvalidArgument(format!(
            "expected {BLAKE3_DIGEST_BYTES}-byte BLAKE3 digest, got {} byte(s)",
            bad.len()
        ))
    })
}

/// Verify `bytes` matches a 64-character hexadecimal BLAKE3 digest (constant-time equality).
pub fn verify_expected_blake3(bytes: &[u8], expected_hex: &str) -> Result<(), AgentError> {
    let expected = parse_blake3_hex(expected_hex)?;
    let actual = blake3::hash(bytes);
    if actual != blake3::Hash::from_bytes(expected) {
        return Err(AgentError::InvalidArgument(format!(
            "BLAKE3 digest mismatch: expected {}, got {}",
            encode_hex(&expected),
            encode_hex(actual.as_bytes())
        )));
    }
    Ok(())
}

/// Parse section/segment permission flags (`r`, `rw`, `rx`, or `rwx`).
pub fn parse_section_perms(raw: &str) -> Result<Perms, AgentError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "r" => Ok(Perms::READ),
        "rw" => Ok(Perms::READ | Perms::WRITE),
        "rx" => Ok(Perms::READ | Perms::EXECUTE),
        "rwx" => Ok(Perms::READ | Perms::WRITE | Perms::EXECUTE),
        other => Err(AgentError::InvalidArgument(format!(
            "invalid section perms `{other}` (expected r, rw, rx, or rwx)"
        ))),
    }
}

/// Apply a BPS1 or IPS delta patch to `orig` (`format` is `"auto"`, `"bps"`, or `"ips"`).
pub fn apply_delta_patch(
    orig: &[u8],
    delta: &[u8],
    format: &str,
) -> Result<DeltaApplyOutcome, AgentError> {
    match resolve_delta_kind(delta, format)? {
        "bps" => Ok(DeltaApplyOutcome {
            bytes: apply_bps(orig, delta)?,
            format: "bps",
        }),
        _ => Ok(DeltaApplyOutcome {
            bytes: apply_ips(orig, delta)?,
            format: "ips",
        }),
    }
}

fn resolve_delta_kind(delta: &[u8], format: &str) -> Result<&'static str, AgentError> {
    match format.trim().to_ascii_lowercase().as_str() {
        "bps" => Ok("bps"),
        "ips" => Ok("ips"),
        "auto" => {
            if delta.starts_with(BPS_MAGIC) {
                Ok("bps")
            } else if delta.starts_with(IPS_MAGIC) {
                Ok("ips")
            } else {
                Err(AgentError::InvalidArgument(
                    "unrecognized delta patch magic (expected BPS1 or IPS `PATCH` header)"
                        .to_string(),
                ))
            }
        }
        other => Err(AgentError::InvalidArgument(format!(
            "unknown delta patch format `{other}` (expected auto, bps, or ips)"
        ))),
    }
}

fn decode_bps_varint(src: &[u8], pos: &mut usize) -> Result<u64, AgentError> {
    let mut data = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *src.get(*pos).ok_or_else(|| {
            AgentError::InvalidArgument("truncated BPS1 variable-length integer".to_string())
        })?;
        *pos += 1;
        let term = (byte & BPS_VARINT_TERM_BIT) != 0;
        let chunk = u64::from(byte & BPS_VARINT_DATA_MASK);
        if shift >= u64::BITS {
            return Err(AgentError::InvalidArgument(
                "BPS1 varint shift overflow".to_string(),
            ));
        }
        let shifted = chunk
            .checked_shl(shift)
            .ok_or_else(|| AgentError::InvalidArgument("BPS1 varint overflow".to_string()))?;
        if (shifted >> shift) != chunk {
            return Err(AgentError::InvalidArgument(
                "BPS1 varint value overflow".to_string(),
            ));
        }
        data = data.checked_add(shifted).ok_or_else(|| {
            AgentError::InvalidArgument("BPS1 varint addition overflow".to_string())
        })?;
        if term {
            return Ok(data);
        }
        shift += BPS_VARINT_STEP_BITS;
        if shift >= u64::BITS {
            return Err(AgentError::InvalidArgument(
                "BPS1 varint continuation overflow".to_string(),
            ));
        }
        data = data
            .checked_add(1u64 << shift)
            .ok_or_else(|| AgentError::InvalidArgument("BPS1 varint bias overflow".to_string()))?;
    }
}

fn precheck_delta_output_size(
    orig_len: usize,
    delta: &[u8],
    kind: &str,
    max_bytes: usize,
) -> Result<(), AgentError> {
    if orig_len > max_bytes {
        return Err(AgentError::InvalidArgument(format!(
            "MCP patch source size {orig_len} exceeds limit {max_bytes} bytes"
        )));
    }
    let cap = max_bytes as u64;
    if kind == "bps" {
        if delta.len() < BPS_MAGIC.len() + BPS_FOOTER_LEN || !delta.starts_with(BPS_MAGIC) {
            return Err(AgentError::InvalidArgument(
                "invalid BPS1 patch: missing `BPS1` header or footer".to_string(),
            ));
        }
        let body = &delta[..delta.len() - BPS_FOOTER_LEN];
        let mut pos = BPS_MAGIC.len();
        let _src_size = decode_bps_varint(body, &mut pos)?;
        let dst_size = decode_bps_varint(body, &mut pos)?;
        if dst_size > cap {
            return Err(AgentError::InvalidArgument(format!(
                "MCP patch.apply BPS1 target size {dst_size} exceeds limit {max_bytes} bytes (use `gndli patch --apply`)"
            )));
        }
        return Ok(());
    }
    if delta.len() < IPS_MAGIC.len() + IPS_EOF.len() || !delta.starts_with(IPS_MAGIC) {
        return Err(AgentError::InvalidArgument(
            "invalid IPS patch: missing `PATCH` header".to_string(),
        ));
    }
    let mut pos = IPS_MAGIC.len();
    loop {
        let hdr = delta
            .get(pos..pos.saturating_add(IPS_OFFSET_LEN))
            .ok_or_else(|| {
                AgentError::InvalidArgument(
                    "truncated IPS patch: missing record offset or `EOF`".to_string(),
                )
            })?;
        pos += IPS_OFFSET_LEN;
        if hdr == IPS_EOF {
            return Ok(());
        }
        let offset = (u64::from(hdr[0]) << 16) | (u64::from(hdr[1]) << 8) | u64::from(hdr[2]);
        let sz_b = delta
            .get(pos..pos.saturating_add(IPS_SIZE_LEN))
            .ok_or_else(|| {
                AgentError::InvalidArgument("truncated IPS patch: missing record size".to_string())
            })?;
        pos += IPS_SIZE_LEN;
        let size = usize::from(u16::from_be_bytes([sz_b[0], sz_b[1]]));
        let rec_len = if size == 0 {
            let rle = delta
                .get(pos..pos.saturating_add(IPS_RLE_HDR_LEN))
                .ok_or_else(|| {
                    AgentError::InvalidArgument(
                        "truncated IPS patch: missing RLE record payload".to_string(),
                    )
                })?;
            pos += IPS_RLE_HDR_LEN;
            u64::from(u16::from_be_bytes([rle[0], rle[1]]))
        } else {
            let next = pos.checked_add(size).ok_or_else(|| {
                AgentError::InvalidArgument("IPS record length overflow".to_string())
            })?;
            if next > delta.len() {
                return Err(AgentError::InvalidArgument(
                    "truncated IPS patch: record payload exceeds input".to_string(),
                ));
            }
            pos = next;
            size as u64
        };
        let end = offset.saturating_add(rec_len);
        if end > cap {
            return Err(AgentError::InvalidArgument(format!(
                "MCP patch.apply IPS output size {end} exceeds limit {max_bytes} bytes (use `gndli patch --apply`)"
            )));
        }
    }
}

/// Strictly resolve a patch target `at` to a container-level file offset without silently
/// treating unmapped structured-container virtual addresses `< bytes.len()` as raw file offsets.
pub fn resolve_patch_offset_strict(
    bytes: &[u8],
    at: u64,
    patch_len: usize,
    force_file_offset: bool,
    fat_slice: Option<usize>,
    mode: PatchMode,
) -> Result<u64, AgentError> {
    if force_file_offset {
        if let Some(idx) = fat_slice {
            if !is_macho_fat(bytes) {
                return Err(AgentError::InvalidArgument(
                    "`fat_slice` is only valid for Fat Mach-O images".to_string(),
                ));
            }
            let (_is_64, slices) = parse_macho_fat(bytes)?;
            let slice = slices.get(idx).ok_or_else(|| {
                AgentError::InvalidArgument(format!(
                    "fat slice index {idx} out of range (image has {} slice(s))",
                    slices.len()
                ))
            })?;
            let end = at.checked_add(patch_len as u64).ok_or_else(|| {
                AgentError::InvalidArgument("patch offset + len overflow".to_string())
            })?;
            match mode {
                PatchMode::InPlace if end > slice.size => {
                    return Err(AgentError::InvalidArgument(format!(
                        "slice-relative file offset [{at:#x}, {end:#x}) exceeds fat slice {idx} size {:#x}",
                        slice.size
                    )));
                }
                PatchMode::GrowSegment if end > MAX_PATCH_FILE_BYTES => {
                    return Err(AgentError::InvalidArgument(format!(
                        "slice-relative patch end {end:#x} exceeds limit {MAX_PATCH_FILE_BYTES:#x}"
                    )));
                }
                PatchMode::InPlace | PatchMode::GrowSegment => {}
            }
            return slice.offset.checked_add(at).ok_or_else(|| {
                AgentError::InvalidArgument("fat slice offset + at overflow".to_string())
            });
        }
        return Ok(at);
    }

    if fat_slice.is_none() && !is_macho_fat(bytes) && detect_format(bytes) == BinaryFormat::Raw {
        return Ok(at);
    }
    Ok(resolve_va_to_file_offset(bytes, at, patch_len, fat_slice)?)
}

/// Apply a single container-level [`PatchOp`] to `orig` in memory.
pub fn apply_patch_bytes_in_slice(
    orig: &[u8],
    op: &PatchOp,
    mode: PatchMode,
    fat_slice: Option<usize>,
) -> Result<(Vec<u8>, Vec<gndli_loader::LoadDiagnostic>), AgentError> {
    if let Some(idx) = fat_slice {
        if !is_macho_fat(orig) {
            return Err(AgentError::InvalidArgument(
                "`fat_slice` is only valid for Fat Mach-O images".to_string(),
            ));
        }
        let (_is_64, slices) = parse_macho_fat(orig)?;
        let slice = slices.get(idx).ok_or_else(|| {
            AgentError::InvalidArgument(format!(
                "fat slice index {idx} out of range (image has {} slice(s))",
                slices.len()
            ))
        })?;
        let rel_off = op.offset.checked_sub(slice.offset).ok_or_else(|| {
            AgentError::InvalidArgument(format!(
                "container offset {:#x} precedes fat slice {idx} start {:#x}",
                op.offset, slice.offset
            ))
        })?;
        let rel_op = PatchOp {
            offset: rel_off,
            bytes: op.bytes.clone(),
        };
        return Ok(patch_macho_fat_slice(orig, Some(idx), &[rel_op], mode)?);
    }
    Ok(apply_patches_bytes_with_mode(
        orig,
        std::slice::from_ref(op),
        mode,
    )?)
}

fn isa_matches_arch_le(isa: &CompiledIsa, arch: ArchId) -> bool {
    let info = isa.info();
    if info.endian != Endianness::Little {
        return false;
    }
    info.arch == arch
        || (matches!(info.arch, ArchId::Arm | ArchId::Thumb)
            && matches!(arch, ArchId::Arm | ArchId::Thumb))
}

impl ProjectSession {
    /// Assemble `insn` for `arch` at `addr` with configurable SLEIGH decode-back verification.
    pub fn assemble_insn_with_session(
        &self,
        arch: ArchId,
        addr: u64,
        insn: &str,
        verify: Option<bool>,
        allow_cache_write: bool,
        caller_sandbox: SandboxMode,
    ) -> Result<AssembledInsn, AgentError> {
        if verify == Some(false) {
            return Ok(AssembledInsn {
                bytes: assemble_insn(arch, addr, insn)?,
                verified: false,
            });
        }
        let isa_opt: Option<Arc<CompiledIsa>> = {
            let mut inner = self.lock()?;
            let loaded = inner
                .isa
                .as_ref()
                .filter(|isa| isa_matches_arch_le(isa, arch) && !isa.is_exec_only())
                .cloned()
                .or_else(|| {
                    inner
                        .isa_cache
                        .values()
                        .find(|isa| isa_matches_arch_le(isa, arch) && !isa.is_exec_only())
                        .cloned()
                });
            if loaded.is_some() {
                loaded
            } else if verify == Some(true) {
                let eff = strict_meet_sandbox(inner.sandbox_mode, caller_sandbox);
                let prev = inner.sandbox_mode;
                inner.sandbox_mode = eff;
                let res = load_isa_into_cache_opts(
                    &mut inner,
                    arch,
                    Endianness::Little,
                    allow_cache_write,
                );
                inner.sandbox_mode = prev;
                Some(res?)
            } else {
                None
            }
        };
        if let Some(isa) = isa_opt {
            let bytes = assemble_insn_verified(&isa, arch, addr, insn)?;
            Ok(AssembledInsn {
                bytes,
                verified: true,
            })
        } else {
            let bytes = assemble_insn(arch, addr, insn)?;
            Ok(AssembledInsn {
                bytes,
                verified: false,
            })
        }
    }
}

fn redact_mcp_asm_error(err: AgentError, arch: ArchId) -> AgentError {
    match err {
        AgentError::NoIsaLoaded(_) | AgentError::Io(_) => AgentError::NoIsaLoaded(format!(
            "cannot load SLEIGH ISA for `{arch}` to verify assembly (configure a valid SLEIGH directory or cached `.gisa`)"
        )),
        AgentError::InvalidArgument(ref msg) if msg.contains("symlink cache path") => {
            AgentError::InvalidArgument(
                "sandbox violation: symlink cache path is forbidden in --secure mode".to_string(),
            )
        }
        AgentError::InvalidArgument(ref msg) if msg.contains("symlink directory") => {
            AgentError::InvalidArgument(
                "sandbox violation: symlink SLEIGH directory is forbidden in --secure mode"
                    .to_string(),
            )
        }
        other => other,
    }
}

fn decode_hex_bounded(raw: &str, field: &str) -> Result<Vec<u8>, AgentError> {
    if raw.len() > MCP_MAX_HEX_CHARS {
        return Err(AgentError::InvalidArgument(format!(
            "MCP patch `{field}` exceeds maximum {MCP_MAX_PATCH_BYTES} decoded bytes"
        )));
    }
    let bytes = decode_hex(raw)?;
    if bytes.len() > MCP_MAX_PATCH_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "MCP patch `{field}` ({} bytes) exceeds maximum {MCP_MAX_PATCH_BYTES} bytes",
            bytes.len()
        )));
    }
    Ok(bytes)
}

fn ensure_mcp_output_cap(len: usize, ctx: &str) -> Result<(), AgentError> {
    if len > MCP_MAX_PATCH_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "MCP {ctx} output ({len} bytes) exceeds limit {MCP_MAX_PATCH_BYTES} bytes (use `gndli patch`)"
        )));
    }
    Ok(())
}

fn parse_patch_mode(raw: Option<&str>) -> Result<PatchMode, AgentError> {
    match raw
        .unwrap_or("in-place")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "in-place" => Ok(PatchMode::InPlace),
        "grow-segment" => Ok(PatchMode::GrowSegment),
        other => Err(AgentError::InvalidArgument(format!(
            "invalid patch_mode `{other}` (expected in-place or grow-segment)"
        ))),
    }
}

fn patch_mode_label(mode: PatchMode) -> &'static str {
    match mode {
        PatchMode::InPlace => "in-place",
        PatchMode::GrowSegment => "grow-segment",
    }
}

fn has_pe_checksum_field(bytes: &[u8]) -> bool {
    if bytes.len() < PE_DOS_MIN_LEN || &bytes[..2] != b"MZ" {
        return false;
    }
    let Some(lfanew_b) = bytes.get(PE_LFANEW_OFF..PE_LFANEW_OFF + 4) else {
        return false;
    };
    let Ok(lfanew) = usize::try_from(u32::from_le_bytes([
        lfanew_b[0],
        lfanew_b[1],
        lfanew_b[2],
        lfanew_b[3],
    ])) else {
        return false;
    };
    let Some(pe_hdr) = bytes.get(lfanew..) else {
        return false;
    };
    if pe_hdr.len() < PE_COFF_HDR_LEN || &pe_hdr[..4] != b"PE\0\0" {
        return false;
    }
    let opt_size = usize::from(u16::from_le_bytes([
        pe_hdr[PE_OPT_SIZE_OFF],
        pe_hdr[PE_OPT_SIZE_OFF + 1],
    ]));
    let Some(opt) = pe_hdr.get(PE_COFF_HDR_LEN..) else {
        return false;
    };
    if opt_size < PE_OPT_MIN_CKSUM_LEN || opt.len() < PE_OPT_MIN_CKSUM_LEN {
        return false;
    }
    let magic = u16::from_le_bytes([opt[0], opt[1]]);
    if !matches!(magic, PE32_MAGIC | PE32_PLUS_MAGIC) {
        return false;
    }
    lfanew
        .checked_add(PE_COFF_HDR_LEN)
        .and_then(|o| o.checked_add(PE_CKSUM_OPT_OFF))
        .and_then(|o| o.checked_add(PE_CKSUM_FIELD_LEN))
        .is_some_and(|end| end <= bytes.len())
}

fn summarize_macho_adhoc_status(
    patched: &[u8],
    fat_slice: Option<usize>,
    container_offset: u64,
) -> Option<String> {
    if is_macho_fat(patched) {
        let target_slice = if fat_slice.is_some() {
            fat_slice
        } else if let Ok((_is_64, slices)) = parse_macho_fat(patched) {
            if slices.len() == 1 {
                Some(0)
            } else {
                slices.iter().position(|s| {
                    container_offset >= s.offset
                        && container_offset < s.offset.saturating_add(s.size)
                })
            }
        } else {
            None
        };
        return Some(match verify_macho_adhoc_slice(patched, target_slice) {
            Ok(status) => format!("{status:?}"),
            Err(err) => format!("error: {err}"),
        });
    }
    if detect_format(patched) == BinaryFormat::MachO {
        return Some(match verify_macho_adhoc(patched) {
            Ok(status) => format!("{status:?}"),
            Err(err) => format!("error: {err}"),
        });
    }
    None
}

/// Handle strictly read-only strongly-typed MCP `patch` actions.
pub(crate) fn handle_patch_tool(
    workspace: &AgentWorkspace,
    args: &PatchToolArgs,
    sandbox: SandboxMode,
) -> Result<PatchToolResponse, AgentError> {
    match args.action {
        PatchAction::Asm => handle_patch_asm(workspace, args, sandbox).map(PatchToolResponse::Asm),
        PatchAction::Caves => handle_patch_caves(workspace, args).map(PatchToolResponse::Caves),
        PatchAction::Preview => handle_patch_preview(args).map(PatchToolResponse::Preview),
        PatchAction::Apply => handle_patch_apply(args).map(PatchToolResponse::Apply),
        PatchAction::Inject => handle_patch_inject(args).map(PatchToolResponse::Inject),
        PatchAction::Detour => handle_patch_detour(args).map(PatchToolResponse::Detour),
        PatchAction::Nop => handle_patch_nop(args).map(PatchToolResponse::Nop),
        PatchAction::Rewrite => {
            handle_patch_rewrite(workspace, args).map(PatchToolResponse::Rewrite)
        }
    }
}

pub(crate) fn handle_patch_asm(
    workspace: &AgentWorkspace,
    args: &PatchToolArgs,
    sandbox: SandboxMode,
) -> Result<PatchAsmResponse, AgentError> {
    let arch_raw = args
        .arch
        .as_deref()
        .ok_or_else(|| AgentError::InvalidArgument("patch.asm requires `arch`".to_string()))?;
    let insn = args
        .insn
        .as_deref()
        .ok_or_else(|| AgentError::InvalidArgument("patch.asm requires `insn`".to_string()))?;
    let arch = parse_arch(arch_raw)?;
    let addr = match args.addr.as_ref() {
        Some(a) => a.parse_u64()?,
        None => 0,
    };
    let sess = workspace.active_session();
    let assembled = sess
        .assemble_insn_with_session(arch, addr, insn, args.verify, false, sandbox)
        .map_err(|err| redact_mcp_asm_error(err, arch))?;
    Ok(PatchAsmResponse {
        read_only: true,
        arch: arch.to_string(),
        addr: format_hex_addr(addr),
        insn: insn.to_string(),
        len: assembled.bytes.len(),
        hex: encode_hex(&assembled.bytes),
        verified: assembled.verified,
    })
}

fn handle_patch_caves(
    workspace: &AgentWorkspace,
    args: &PatchToolArgs,
) -> Result<PatchCavesResponse, AgentError> {
    let sess = workspace.active_session();
    let view = sess.view()?;
    let min_len = match args.min_len {
        Some(v) if (1..=MAX_CAVE_MIN_LEN).contains(&v) => v,
        Some(_) => {
            return Err(AgentError::InvalidArgument(format!(
                "`min_len` must be in 1..={MAX_CAVE_MIN_LEN}"
            )));
        }
        None => DEFAULT_CAVE_MIN_LEN,
    };
    let all = find_code_caves(&view, min_len);
    let total_count = all.len();
    let truncated = total_count > MCP_MAX_CAVES;
    let caves: Vec<CodeCaveDto> = all
        .into_iter()
        .take(MCP_MAX_CAVES)
        .map(|c| CodeCaveDto {
            addr: format_hex_addr(c.addr.offset),
            file_offset: c.file_offset.map(format_hex_addr),
            len: c.len,
            fill_byte: format!("0x{:02x}", c.fill_byte),
        })
        .collect();
    Ok(PatchCavesResponse {
        read_only: true,
        min_len,
        count: caves.len(),
        total_count,
        truncated,
        caves,
    })
}

fn handle_patch_preview(args: &PatchToolArgs) -> Result<PatchPreviewResponse, AgentError> {
    let orig_hex = args.orig_hex.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument("patch.preview requires `orig_hex`".to_string())
    })?;
    let patch_hex = args.patch_hex.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument("patch.preview requires `patch_hex`".to_string())
    })?;
    let orig = decode_hex_bounded(orig_hex, "orig_hex")?;
    if let Some(expected) = args.expected_blake3.as_deref() {
        verify_expected_blake3(&orig, expected)?;
    }
    let patch_bytes = decode_hex_bounded(patch_hex, "patch_hex")?;
    let mode = parse_patch_mode(args.patch_mode.as_deref())?;
    let fat_slice = args.fat_slice;
    if args.va.is_some() && args.offset.is_some() {
        return Err(AgentError::InvalidArgument(
            "patch.preview accepts at most one of `offset` (file offset) or `va` (virtual address)"
                .to_string(),
        ));
    }
    let offset = if let Some(ref va_arg) = args.va {
        let va = va_arg.parse_u64()?;
        resolve_patch_offset_strict(&orig, va, patch_bytes.len(), false, fat_slice, mode)?
    } else {
        let raw_off = args.offset.unwrap_or(0);
        resolve_patch_offset_strict(&orig, raw_off, patch_bytes.len(), true, fat_slice, mode)?
    };
    if mode == PatchMode::GrowSegment {
        let cap = MCP_MAX_PATCH_BYTES as u64;
        let end = offset
            .checked_add(patch_bytes.len() as u64)
            .ok_or_else(|| {
                AgentError::InvalidArgument("patch offset + len overflow".to_string())
            })?;
        if end > cap {
            return Err(AgentError::InvalidArgument(format!(
                "MCP patch.preview grow-segment end {end} exceeds limit {MCP_MAX_PATCH_BYTES} bytes (use `gndli patch`)"
            )));
        }
        if let Some(idx) = fat_slice {
            let (_is_64, slices) = parse_macho_fat(&orig)?;
            if let Some(slice) = slices.get(idx) {
                let rel_end = end.saturating_sub(slice.offset);
                let growth = rel_end.saturating_sub(slice.size);
                if (orig.len() as u64).saturating_add(growth) > cap {
                    return Err(AgentError::InvalidArgument(format!(
                        "MCP patch.preview grown Fat Mach-O exceeds limit {MCP_MAX_PATCH_BYTES} bytes"
                    )));
                }
            }
        }
    }
    let op = PatchOp {
        offset,
        bytes: patch_bytes,
    };
    let (patched, diags) = apply_patch_bytes_in_slice(&orig, &op, mode, fat_slice)?;
    ensure_mcp_output_cap(patched.len(), "patch.preview")?;
    let warnings: Vec<String> = diags.into_iter().map(|d| d.message).collect();
    let fmt = detect_format(&patched);
    let macho_status = summarize_macho_adhoc_status(&patched, fat_slice, offset);
    let bps = encode_bps(&orig, &patched, b"gndli")?;
    let ips_hex = if args.include_ips.unwrap_or(false) {
        Some(encode_hex(&encode_ips(&orig, &patched)?))
    } else {
        None
    };
    Ok(PatchPreviewResponse {
        read_only: true,
        format: fmt.to_string().to_ascii_lowercase(),
        patch_mode: patch_mode_label(mode),
        offset,
        total_len: patched.len(),
        blake3: encode_hex(blake3::hash(&patched).as_bytes()),
        hex: encode_hex(&patched),
        bps_hex: encode_hex(&bps),
        ips_hex,
        pe_checksum_updated: fmt == BinaryFormat::Pe && has_pe_checksum_field(&patched),
        macho_adhoc_status: macho_status,
        warnings,
    })
}

fn handle_patch_apply(args: &PatchToolArgs) -> Result<PatchApplyResponse, AgentError> {
    if args.fat_slice.is_some() {
        return Err(AgentError::InvalidArgument(
            "patch.apply does not support `fat_slice` (apply deltas to the full container image)"
                .to_string(),
        ));
    }
    let orig_hex = args.orig_hex.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument("patch.apply requires `orig_hex`".to_string())
    })?;
    let delta_hex = args
        .delta_hex
        .as_deref()
        .or(args.patch_hex.as_deref())
        .ok_or_else(|| {
            AgentError::InvalidArgument("patch.apply requires `delta_hex`".to_string())
        })?;
    let orig = decode_hex_bounded(orig_hex, "orig_hex")?;
    if let Some(expected) = args.expected_blake3.as_deref() {
        verify_expected_blake3(&orig, expected)?;
    }
    let delta = decode_hex_bounded(delta_hex, "delta_hex")?;
    let fmt = args.delta_format.as_deref().unwrap_or("auto");
    let kind = resolve_delta_kind(&delta, fmt)?;
    precheck_delta_output_size(orig.len(), &delta, kind, MCP_MAX_PATCH_BYTES)?;
    let applied = apply_delta_patch(&orig, &delta, kind)?;
    ensure_mcp_output_cap(applied.bytes.len(), "patch.apply")?;
    Ok(PatchApplyResponse {
        read_only: true,
        delta_format: applied.format,
        total_len: applied.bytes.len(),
        blake3: encode_hex(blake3::hash(&applied.bytes).as_bytes()),
        hex: encode_hex(&applied.bytes),
    })
}

fn handle_patch_inject(args: &PatchToolArgs) -> Result<PatchInjectResponse, AgentError> {
    let orig_hex = args.orig_hex.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument("patch.inject requires `orig_hex`".to_string())
    })?;
    let section_name = args.section_name.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument("patch.inject requires `section_name`".to_string())
    })?;
    if section_name.trim().is_empty() {
        return Err(AgentError::InvalidArgument(
            "patch.inject `section_name` must not be empty".to_string(),
        ));
    }
    let payload_hex = args
        .payload_hex
        .as_deref()
        .or(args.patch_hex.as_deref())
        .ok_or_else(|| {
            AgentError::InvalidArgument("patch.inject requires `payload_hex`".to_string())
        })?;
    let orig = decode_hex_bounded(orig_hex, "orig_hex")?;
    if let Some(expected) = args.expected_blake3.as_deref() {
        verify_expected_blake3(&orig, expected)?;
    }
    let payload = decode_hex_bounded(payload_hex, "payload_hex")?;
    if orig.len().saturating_add(payload.len()) > MCP_MAX_PATCH_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "MCP patch.inject combined input ({} bytes) exceeds limit {MCP_MAX_PATCH_BYTES} bytes",
            orig.len().saturating_add(payload.len())
        )));
    }
    let perms = parse_section_perms(args.perms.as_deref().unwrap_or("rx"))?;
    let (patched, info) =
        append_container_section_in_slice(&orig, section_name, &payload, perms, args.fat_slice)?;
    ensure_mcp_output_cap(patched.len(), "patch.inject")?;
    let warnings: Vec<String> = info.warnings.into_iter().map(|w| w.message).collect();
    let bps = encode_bps(&orig, &patched, b"gndli")?;
    Ok(PatchInjectResponse {
        read_only: true,
        format: info.format.to_string().to_ascii_lowercase(),
        section_name: section_name.to_string(),
        file_offset: format_hex_addr(info.file_offset),
        vaddr: format_hex_addr(info.vaddr),
        payload_len: info.payload_len,
        total_len: patched.len(),
        blake3: encode_hex(blake3::hash(&patched).as_bytes()),
        hex: encode_hex(&patched),
        bps_hex: encode_hex(&bps),
        warnings,
    })
}

fn handle_patch_detour(args: &PatchToolArgs) -> Result<PatchDetourResponse, AgentError> {
    let arch_raw = args
        .arch
        .as_deref()
        .ok_or_else(|| AgentError::InvalidArgument("patch.detour requires `arch`".to_string()))?;
    let arch = parse_arch(arch_raw)?;
    let from_va = match args.from_va.as_ref().or(args.addr.as_ref()) {
        Some(a) => a.parse_u64()?,
        None => {
            return Err(AgentError::InvalidArgument(
                "patch.detour requires `from_va` (or `addr`)".to_string(),
            ));
        }
    };
    let to_va = match args.to_va.as_ref() {
        Some(a) => a.parse_u64()?,
        None => {
            return Err(AgentError::InvalidArgument(
                "patch.detour requires `to_va`".to_string(),
            ));
        }
    };
    let bytes = emit_detour_bytes(arch, from_va, to_va)?;
    Ok(PatchDetourResponse {
        read_only: true,
        arch: arch.to_string(),
        from_va: format_hex_addr(from_va),
        to_va: format_hex_addr(to_va),
        len: bytes.len(),
        hex: encode_hex(&bytes),
    })
}

fn handle_patch_nop(args: &PatchToolArgs) -> Result<PatchNopResponse, AgentError> {
    let arch_raw = args
        .arch
        .as_deref()
        .ok_or_else(|| AgentError::InvalidArgument("patch.nop requires `arch`".to_string()))?;
    let arch = parse_arch(arch_raw)?;
    let len = match args.nop_len {
        Some(v) if (1..=MCP_MAX_NOP_BYTES).contains(&v) => v,
        Some(_) => {
            return Err(AgentError::InvalidArgument(format!(
                "`nop_len` must be in 1..={MCP_MAX_NOP_BYTES}"
            )));
        }
        None => {
            return Err(AgentError::InvalidArgument(
                "patch.nop requires `nop_len`".to_string(),
            ));
        }
    };
    let bytes = emit_nop_sled_bytes(arch, len)?;
    Ok(PatchNopResponse {
        read_only: true,
        arch: arch.to_string(),
        len: bytes.len(),
        hex: encode_hex(&bytes),
    })
}

fn convert_rewrite_hook_arg(arg: &PatchRewriteHookArg) -> Result<RewriteHook, AgentError> {
    if arg.kind.is_some() && arg.stub.is_some() {
        return Err(AgentError::InvalidArgument(
            "patch.rewrite hook accepts at most one of flat `kind` or nested `stub`".to_string(),
        ));
    }
    let target_va = arg.target_va.parse_u64()?;
    let stub = if let Some(ref nested) = arg.stub {
        match nested {
            PatchRewriteStubArg::None => InstrumentationStub::None,
            PatchRewriteStubArg::StackCanary { canary_value } => {
                let canary = match canary_value.as_ref().or(arg.canary_value.as_ref()) {
                    Some(v) => v.parse_u64()?,
                    None => DEFAULT_REWRITE_CANARY,
                };
                InstrumentationStub::StackCanary {
                    canary_value: canary,
                }
            }
            PatchRewriteStubArg::ReturnAddressGuard {
                allowed_low,
                allowed_high,
            } => InstrumentationStub::ReturnAddressGuard {
                allowed_low: allowed_low.parse_u64()?,
                allowed_high: allowed_high.parse_u64()?,
            },
            PatchRewriteStubArg::CustomMachineCode { bytes_hex } => {
                let bytes = decode_hex_bounded(bytes_hex, "hooks[].stub.bytes_hex")?;
                if bytes.is_empty() || bytes.len() > MAX_REWRITE_STUB_BYTES {
                    return Err(AgentError::InvalidArgument(format!(
                        "patch.rewrite `custom_machine_code` must be 1..={MAX_REWRITE_STUB_BYTES} bytes"
                    )));
                }
                InstrumentationStub::CustomMachineCode { bytes }
            }
        }
    } else {
        match arg.kind.unwrap_or_default() {
            PatchRewriteStubKind::None => InstrumentationStub::None,
            PatchRewriteStubKind::StackCanary => {
                let canary = match arg.canary_value.as_ref() {
                    Some(v) => v.parse_u64()?,
                    None => DEFAULT_REWRITE_CANARY,
                };
                InstrumentationStub::StackCanary {
                    canary_value: canary,
                }
            }
            PatchRewriteStubKind::ReturnAddressGuard => {
                let low = arg.allowed_low.as_ref().ok_or_else(|| {
                    AgentError::InvalidArgument(
                        "patch.rewrite `return_address_guard` requires `allowed_low`".to_string(),
                    )
                })?;
                let high = arg.allowed_high.as_ref().ok_or_else(|| {
                    AgentError::InvalidArgument(
                        "patch.rewrite `return_address_guard` requires `allowed_high`".to_string(),
                    )
                })?;
                InstrumentationStub::ReturnAddressGuard {
                    allowed_low: low.parse_u64()?,
                    allowed_high: high.parse_u64()?,
                }
            }
            PatchRewriteStubKind::CustomMachineCode => {
                let raw = arg.bytes_hex.as_deref().ok_or_else(|| {
                    AgentError::InvalidArgument(
                        "patch.rewrite `custom_machine_code` requires `bytes_hex`".to_string(),
                    )
                })?;
                let bytes = decode_hex_bounded(raw, "hooks[].bytes_hex")?;
                if bytes.is_empty() || bytes.len() > MAX_REWRITE_STUB_BYTES {
                    return Err(AgentError::InvalidArgument(format!(
                        "patch.rewrite `custom_machine_code` must be 1..={MAX_REWRITE_STUB_BYTES} bytes"
                    )));
                }
                InstrumentationStub::CustomMachineCode { bytes }
            }
        }
    };
    Ok(RewriteHook {
        target_va,
        displaced_len: arg.displaced_len,
        stub,
    })
}

fn load_rewrite_orig_bytes(
    workspace: &AgentWorkspace,
    args: &PatchToolArgs,
) -> Result<Vec<u8>, AgentError> {
    if let Some(orig_hex) = args.orig_hex.as_deref() {
        return decode_hex_bounded(orig_hex, "orig_hex");
    }
    let sess = workspace.active_session();
    let inner = sess.lock()?;
    let raw = inner.raw_image_bytes.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument(
            "patch.rewrite requires `orig_hex` or a binary loaded in the active session"
                .to_string(),
        )
    })?;
    if raw.len() > MCP_MAX_PATCH_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "MCP patch.rewrite active binary ({} bytes) exceeds limit {MCP_MAX_PATCH_BYTES} bytes",
            raw.len()
        )));
    }
    Ok(raw.to_vec())
}

fn handle_patch_rewrite(
    workspace: &AgentWorkspace,
    args: &PatchToolArgs,
) -> Result<PatchRewriteResponse, AgentError> {
    if let Some(PageAlignArg(align_raw)) = args.page_align {
        let align = if align_raw == 0 {
            DEFAULT_REWRITE_PAGE_ALIGN
        } else {
            align_raw
        };
        if !(0x1000..=0x0100_0000).contains(&align) || !align.is_power_of_two() {
            return Err(AgentError::InvalidArgument(format!(
                "`page_align` {align:#x} must be a power of two in 0x1000..=0x1000000"
            )));
        }
        if align != DEFAULT_REWRITE_PAGE_ALIGN {
            return Err(AgentError::InvalidArgument(format!(
                "MCP patch.rewrite supports 4 KiB `page_align` ({DEFAULT_REWRITE_PAGE_ALIGN:#x}); got {align:#x}"
            )));
        }
    }
    let hook_args = args.hooks.as_deref().ok_or_else(|| {
        AgentError::InvalidArgument("patch.rewrite requires non-empty `hooks` array".to_string())
    })?;
    if hook_args.is_empty() {
        return Err(AgentError::InvalidArgument(
            "patch.rewrite requires at least one entry in `hooks`".to_string(),
        ));
    }
    let mut hooks = Vec::with_capacity(hook_args.len());
    for item in hook_args {
        hooks.push(convert_rewrite_hook_arg(item)?);
    }
    let orig = load_rewrite_orig_bytes(workspace, args)?;
    if let Some(expected) = args.expected_blake3.as_deref() {
        verify_expected_blake3(&orig, expected)?;
    }
    let (rewritten, report) = rewrite_elf_bytes(&orig, &hooks)?;
    ensure_mcp_output_cap(rewritten.len(), "patch.rewrite")?;
    let bps = encode_bps(&orig, &rewritten, b"gndli")?;
    let trampolines: Vec<PatchRewriteTrampolineDto> = report
        .trampolines
        .iter()
        .map(|t| PatchRewriteTrampolineDto {
            target_va: format_hex_addr(t.target_va),
            target_file_offset: format_hex_addr(t.target_file_offset),
            displaced_len: t.displaced_len,
            trampoline_va: format_hex_addr(t.trampoline_va),
            resume_va: format_hex_addr(t.resume_va),
            trampoline_len: t.trampoline_len,
        })
        .collect();
    Ok(PatchRewriteResponse {
        read_only: true,
        arch: report.arch.as_str().to_string(),
        cave_vaddr: format_hex_addr(report.cave_vaddr),
        cave_file_offset: format_hex_addr(report.cave_file_offset),
        cave_len: report.cave_len,
        hooks_applied: trampolines.len(),
        trampolines,
        orig_blake3: encode_hex(blake3::hash(&orig).as_bytes()),
        patched_blake3: encode_hex(blake3::hash(&rewritten).as_bytes()),
        bps_hex: encode_hex(&bps),
        rewritten_hex: encode_hex(&rewritten),
    })
}
