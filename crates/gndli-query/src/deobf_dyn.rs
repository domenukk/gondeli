//! Remaining 5 stages of the 7-stage ISA-neutral deobfuscation pipeline (complementing
//! API-hash resolution, structuring score, and stub clustering in [`crate::deobf`]):
//! 1. `.init_array` bounded emulation overlay ([`run_init_array_overlay`], [`parse_init_array_pointers`]).
//! 2. `W^X` OEP unpack detector ([`detect_wx_oep`]).
//! 3. `.eh_frame` FDE parser & stub clustering ([`parse_eh_frame_fdes`], [`cluster_eh_frame_fdes`]).
//! 4. `|S| <= 3` combinatorial register-subset probe ([`probe_reg_subsets`]).
//! 5. Backward `BRANCHIND` SSA slice ([`slice_backward_branchind`], [`slice_all_branchind`]).
//!
//! Strictly bounded, deterministic, `#![forbid(unsafe_code)]`, and `wasm32-unknown-unknown`-clean.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, BlockId, Endianness, FastMap, FastSet, ProgramView,
    new_fast_map, new_fast_set,
};
use gndli_emu::{EmuExit, Emulator, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, TraceCollector, VaAccess};
use gndli_ir::{EffectId, EffectOp, ExprId, MidFunc, PureExpr, Terminator, ValueId};
use serde::{Deserialize, Serialize};

pub use crate::deobf::{
    ElfDeobfSections, ElfSectionSlice, extract_elf_deobf_sections, parse_init_array_slice,
};
use crate::deobf::{
    StubBlock, SuperCfgCluster, cluster_contiguous_stubs, decode_init_array_ptr, read_u32_end,
    read_u64_end,
};
use crate::error::QueryError;
use crate::smt::{SymArena, SymSolver};
use crate::symbex::{ConcolicConfig, ConcolicEngine, SeededExploreCtx, SymTarget};

/// Maximum FDE records accepted by [`parse_eh_frame_fdes`].
pub const MAX_EH_FRAME_FDES: usize = 131_072;

/// Maximum candidate registers accepted by [`probe_reg_subsets`] (`C(32, 3) = 4,960`).
pub const MAX_PROBE_REGS: usize = 32;

/// Hard upper bound on combinatorial subset cardinality in [`probe_reg_subsets`].
pub const MAX_PROBE_SUBSET_SIZE: usize = 3;

/// Configuration for [`run_init_array_overlay`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitArrayConfig {
    /// Maximum constructor pointers executed (default `64`).
    pub max_entries: usize,
    /// Maximum guest instructions per constructor (default `50_000`).
    pub max_insns_per_entry: u64,
    /// Synthetic return-address breakpoint signaling constructor completion.
    pub sentinel_ret: Address,
    /// Optional stack-pointer value restored before each constructor call.
    pub stack_top: Option<u64>,
    /// When `true`, restore the pre-entry snapshot if a constructor faults/stops before `sentinel_ret`.
    pub restore_on_fault: bool,
}

impl InitArrayConfig {
    /// Construct a default configuration targeting `sentinel_ret`.
    #[must_use]
    pub const fn new(sentinel_ret: Address) -> Self {
        Self {
            max_entries: 64,
            max_insns_per_entry: 50_000,
            sentinel_ret,
            stack_top: None,
            restore_on_fault: true,
        }
    }
}

/// Execution outcome for one `.init_array` constructor entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitArrayEntryOutcome {
    /// Constructor entry address.
    pub entry: Address,
    /// Guest instructions retired.
    pub insns: u64,
    /// `true` if execution cleanly reached `sentinel_ret`.
    pub reached_sentinel: bool,
    /// `true` if the entry's memory mutations were retained in `emu`.
    pub kept_state: bool,
    /// Human-readable `EmuExit`.
    pub exit: String,
    /// SMC-modified ranges drained after running this entry.
    pub smc_ranges: Vec<AddrRange>,
}

/// Aggregate result of [`run_init_array_overlay`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitArrayRunResult {
    /// Ordered per-entry outcomes.
    pub outcomes: Vec<InitArrayEntryOutcome>,
    /// `true` if `entries.len() > config.max_entries`.
    pub truncated: bool,
}

/// Parse non-sentinel constructor pointers from an ELF `.init_array` section range (skipping `0`
/// and `u32::MAX`/`u64::MAX` sentinels per the ELF ABI).
#[must_use]
pub fn parse_init_array_pointers(
    view: &ProgramView,
    section_range: AddrRange,
    ptr_bytes: u8,
    big_endian: bool,
    max_entries: usize,
) -> Vec<Address> {
    if ptr_bytes != 4 && ptr_bytes != 8 {
        return Vec::new();
    }
    let step = u64::from(ptr_bytes);
    let mut out = Vec::new();
    let mut cursor = section_range.start;
    while out.len() < max_entries {
        let Some(end) = cursor.checked_add(step) else {
            break;
        };
        if end > section_range.end {
            break;
        }
        let mut buf = [0u8; 8];
        let slice = &mut buf[..usize::from(ptr_bytes)];
        for (i, slot) in slice.iter_mut().enumerate() {
            match view.read_u8(Address::new(section_range.space, cursor + i as u64)) {
                Ok(b) => *slot = b,
                Err(_err) => return out,
            }
        }
        if let Some(raw) = decode_init_array_ptr(slice, big_endian) {
            out.push(Address::new(section_range.space, raw));
        }
        cursor = end;
    }
    out
}

/// Execute bounded `.init_array` constructors against `emu` to reveal self-decrypted tables or
/// runtime-patched GOT/data overlays before static lifting.
pub fn run_init_array_overlay(
    emu: &mut Emulator,
    entries: &[Address],
    config: &InitArrayConfig,
) -> Result<InitArrayRunResult, QueryError> {
    let mut res = InitArrayRunResult {
        outcomes: Vec::with_capacity(entries.len().min(config.max_entries)),
        truncated: entries.len() > config.max_entries,
    };
    let had_bp = emu.has_breakpoint(config.sentinel_ret);
    if !had_bp {
        emu.add_breakpoint(config.sentinel_ret);
    }
    let big_endian = emu.isa_info().endian == Endianness::Big;
    let ptr_bytes = (emu.isa_info().addr_bits / 8).clamp(4, 8) as usize;

    let run_res: Result<(), QueryError> = (|| {
        for &entry in entries.iter().take(config.max_entries) {
            let snap = emu.snapshot();
            let setup_res = if let Some(sp_val) = config.stack_top {
                set_return_address_and_sp(
                    emu,
                    sp_val,
                    config.sentinel_ret.offset,
                    ptr_bytes,
                    big_endian,
                    false,
                )
            } else if set_link_reg_if_present(emu, config.sentinel_ret.offset) {
                Ok(())
            } else if let Some(sp_name) = find_sp_reg_name(emu) {
                let raw_sp = emu.get_reg(&sp_name)?;
                let cur_sp = u64::try_from(raw_sp).map_err(|_e| {
                    QueryError::SolverError("init_array current SP exceeds 64 bits".to_string())
                })?;
                if cur_sp == 0 {
                    Err(QueryError::SolverError(
                        "init_array current SP is null".to_string(),
                    ))
                } else {
                    set_return_address_and_sp(
                        emu,
                        cur_sp,
                        config.sentinel_ret.offset,
                        ptr_bytes,
                        big_endian,
                        true,
                    )
                }
            } else {
                Err(QueryError::SolverError(
                    "init_array: no link register or stack pointer available".to_string(),
                ))
            };
            if let Err(err) = setup_res {
                emu.restore(&snap);
                return Err(err);
            }
            emu.set_pc(entry);
            let _old_smc = emu.drain_smc_events();
            let start_ic = emu.icount();
            let mut trace = TraceCollector::new();
            let exit = emu.run_with_trace(config.max_insns_per_entry, &mut trace);
            let insns = emu.icount().saturating_sub(start_ic);
            let smc_ranges = emu.drain_smc_events();
            let reached = matches!(exit, EmuExit::Breakpoint(a) if a == config.sentinel_ret)
                || emu.pc() == config.sentinel_ret;
            let kept_state = reached || !config.restore_on_fault;
            if !kept_state {
                emu.restore(&snap);
            }
            res.outcomes.push(InitArrayEntryOutcome {
                entry,
                insns,
                reached_sentinel: reached,
                kept_state,
                exit: format!("{exit}"),
                smc_ranges,
            });
        }
        Ok(())
    })();
    if !had_bp {
        let _rm = emu.remove_breakpoint(config.sentinel_ret);
    }
    run_res?;
    Ok(res)
}

fn set_link_reg_if_present(emu: &mut Emulator, ret_addr: u64) -> bool {
    for candidate in ["x30", "lr", "LR", "ra", "RA"] {
        if emu.isa_info().registers.by_name(candidate).is_some()
            && emu.set_reg(candidate, u128::from(ret_addr)).is_ok()
        {
            return true;
        }
    }
    false
}

fn find_sp_reg_name(emu: &Emulator) -> Option<String> {
    emu.isa_info().stack_pointer.clone().or_else(|| {
        ["RSP", "ESP", "sp", "SP"]
            .into_iter()
            .find(|n| emu.isa_info().registers.by_name(n).is_some())
            .map(str::to_string)
    })
}

fn set_return_address_and_sp(
    emu: &mut Emulator,
    sp_top: u64,
    ret_addr: u64,
    ptr_bytes: usize,
    big_endian: bool,
    require_mapped: bool,
) -> Result<(), QueryError> {
    let sp_name = find_sp_reg_name(emu);
    if set_link_reg_if_present(emu, ret_addr) {
        if let Some(sp) = sp_name {
            emu.set_reg(&sp, u128::from(sp_top))?;
        }
        return Ok(());
    }
    if let Some(sp) = sp_name {
        let new_sp = sp_top
            .checked_sub(ptr_bytes as u64)
            .ok_or_else(|| QueryError::SolverError("init_array stack_top underflow".to_string()))?;
        let space = emu.isa_info().default_space;
        let mut bytes = [0u8; 8];
        if ptr_bytes == 4 {
            let b = if big_endian {
                (ret_addr as u32).to_be_bytes()
            } else {
                (ret_addr as u32).to_le_bytes()
            };
            bytes[..4].copy_from_slice(&b);
        } else {
            bytes = if big_endian {
                ret_addr.to_be_bytes()
            } else {
                ret_addr.to_le_bytes()
            };
        }
        let target = Address::new(space, new_sp);
        let write_res = if require_mapped {
            emu.mmu_mut().write_bytes(target, &bytes[..ptr_bytes])
        } else {
            emu.mmu_mut()
                .write_bytes_raw(target, &bytes[..ptr_bytes], true)
        };
        write_res.map_err(|f| QueryError::SolverError(format!("push sentinel ret fault: {f}")))?;
        emu.set_reg(&sp, u128::from(new_sp))?;
    }
    Ok(())
}

/// Configuration for [`detect_wx_oep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WxOepConfig {
    /// Maximum guest instructions executed while searching for write-then-execute transitions.
    pub max_insns: u64,
    /// Maximum OEP candidates returned.
    pub max_candidates: usize,
    /// Minimum modified/newly-written executed bytes required to report a candidate range.
    pub min_written_bytes: usize,
}

impl Default for WxOepConfig {
    fn default() -> Self {
        Self {
            max_insns: 200_000,
            max_candidates: 16,
            min_written_bytes: 1,
        }
    }
}

/// Classification of a detected `W^X` OEP transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WxOepReason {
    /// Execution hit bytes whose page was modified via self-modifying code (`IN_CODE_CACHE`).
    SmcWriteThenExec,
    /// Execution hit bytes modified in-place during the run (e.g. `RWX` unpack or `RW -> RX`).
    WrittenThenExec,
    /// Execution hit a page that was not mapped prior to running.
    NewlyMappedExec,
}

/// Candidate unpacked original entry point (OEP) discovered by [`detect_wx_oep`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WxOepCandidate {
    /// Entry address of the newly written executed code region.
    pub entry: Address,
    /// Contiguous modified executed range.
    pub range: AddrRange,
    /// Number of newly written/modified bytes inside `range`.
    pub written_bytes: usize,
    /// Detection reason.
    pub reason: WxOepReason,
}

/// Run `emu` for up to `config.max_insns` and detect executed code regions whose bytes were
/// modified or newly mapped during the run (`W^X` OEP unpack detector).
pub fn detect_wx_oep(
    emu: &mut Emulator,
    config: &WxOepConfig,
) -> (Vec<WxOepCandidate>, String, u64) {
    let pre_mmu = emu.mmu().clone();
    let _old_smc = emu.drain_smc_events();
    let start_ic = emu.icount();
    let mut trace = TraceCollector::new();
    let exit = emu.run_with_trace(config.max_insns, &mut trace);
    let insns = emu.icount().saturating_sub(start_ic);
    let mut smc_ranges: Vec<AddrRange> = emu
        .drain_smc_events()
        .into_iter()
        .filter(|r| !r.is_empty())
        .collect();
    smc_ranges.sort_by_key(|r| (r.space, r.start, r.end));
    let mut merged_smc: Vec<AddrRange> = Vec::with_capacity(smc_ranges.len());
    for r in smc_ranges {
        if let Some(last) = merged_smc.last_mut()
            && last.space == r.space
            && r.start <= last.end
        {
            last.end = last.end.max(r.end);
        } else {
            merged_smc.push(r);
        }
    }

    let min_bytes = config.min_written_bytes.max(1);
    let mut candidates = Vec::new();
    for range in trace.executed_block_ranges() {
        if candidates.len() >= config.max_candidates {
            break;
        }
        if range.is_empty() {
            continue;
        }
        let mut modified = 0usize;
        let mut first_mod: Option<u64> = None;
        let mut last_mod = 0u64;
        let mut saw_smc = false;
        let mut saw_new_page = false;
        let mut cursor = range.start;
        while cursor < range.end {
            let phys_cursor = if emu.mmu().paging_enabled() {
                match emu
                    .mmu_mut()
                    .translate_va(Address::new(range.space, cursor), VaAccess::Exec)
                {
                    Ok(tr) => tr.paddr,
                    Err(_fault) => {
                        cursor = cursor.saturating_add(1);
                        continue;
                    }
                }
            } else {
                cursor
            };
            let pfn = phys_cursor >> PAGE_SHIFT;
            let page_off = (phys_cursor & PAGE_MASK) as usize;
            let take = ((range.end - cursor) as usize).min(PAGE_SIZE - page_off);
            let cur_page = emu.mmu().page_data_slice(range.space, pfn);
            let pre_page = pre_mmu.page_data_slice(range.space, pfn);
            if let Some(cp) = cur_page {
                match pre_page {
                    None => {
                        saw_new_page = true;
                        modified += take;
                        first_mod.get_or_insert(cursor);
                        last_mod = cursor + take as u64;
                    }
                    Some(pp) => {
                        for i in 0..take {
                            let phys_byte = phys_cursor.saturating_add(i as u64);
                            let is_smc_byte =
                                is_byte_in_ranges(&merged_smc, range.space, phys_byte);
                            if cp[page_off + i] != pp[page_off + i] || is_smc_byte {
                                if is_smc_byte {
                                    saw_smc = true;
                                }
                                modified += 1;
                                let off = cursor + i as u64;
                                first_mod.get_or_insert(off);
                                last_mod = off + 1;
                            }
                        }
                    }
                }
            }
            cursor = cursor.saturating_add(take as u64);
        }
        if modified >= min_bytes
            && let Some(start) = first_mod
        {
            let reason = if saw_smc {
                WxOepReason::SmcWriteThenExec
            } else if saw_new_page {
                WxOepReason::NewlyMappedExec
            } else {
                WxOepReason::WrittenThenExec
            };
            candidates.push(WxOepCandidate {
                entry: Address::new(range.space, start),
                range: AddrRange {
                    space: range.space,
                    start,
                    end: last_mod,
                },
                written_bytes: modified,
                reason,
            });
        }
    }
    candidates.sort();
    (candidates, format!("{exit}"), insns)
}

/// Single Frame Description Entry (FDE) parsed from an ELF `.eh_frame` section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EhFrameFde {
    /// Covered guest code range `[initial_location, initial_location + address_range)`.
    pub range: AddrRange,
    /// Byte offset of this FDE's CIE record inside `.eh_frame`.
    pub cie_offset: u64,
}

/// Clean-room DWARF `.eh_frame` CIE/FDE parser (zero `gimli` dependency, bounded by
/// [`MAX_EH_FRAME_FDES`]). Supports `absptr`, `udata4`, `udata8`, `sdata4`, `sdata8` with
/// absolute, `pcrel` (`0x10`), and `datarel` (`0x30`) base encodings.
pub fn parse_eh_frame_fdes(
    data: &[u8],
    section_addr: Address,
    ptr_bytes: u8,
    big_endian: bool,
) -> Result<Vec<EhFrameFde>, QueryError> {
    if ptr_bytes != 4 && ptr_bytes != 8 {
        return Err(QueryError::CodecError(format!(
            "unsupported pointer size {ptr_bytes} for .eh_frame"
        )));
    }
    let mut cie_encodings: FastMap<usize, u8> = new_fast_map();
    let mut fdes = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= data.len() {
        let len_u32 = read_u32_end(data, pos, big_endian);
        pos += 4;
        if len_u32 == 0 {
            break;
        }
        if len_u32 == u32::MAX {
            return Err(QueryError::CodecError(
                "64-bit DWARF .eh_frame extended record length is unsupported".to_string(),
            ));
        }
        let rec_len = len_u32 as usize;
        let rec_end = pos
            .checked_add(rec_len)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| QueryError::CodecError("truncated .eh_frame record".to_string()))?;
        if rec_len < 4 {
            return Err(QueryError::CodecError("short .eh_frame record".to_string()));
        }
        let id_pos = pos;
        let cie_id = read_u32_end(data, id_pos, big_endian);
        if cie_id == 0 {
            // CIE record.
            let cie_start = id_pos - 4;
            let enc = parse_cie_fde_encoding(&data[id_pos + 4..rec_end], ptr_bytes)?;
            let _prev = cie_encodings.insert(cie_start, enc);
        } else {
            if fdes.len() >= MAX_EH_FRAME_FDES {
                return Err(QueryError::BudgetExhausted {
                    kind: "eh_frame_fdes".to_string(),
                    limit: MAX_EH_FRAME_FDES,
                });
            }
            let cie_start = id_pos.checked_sub(cie_id as usize).ok_or_else(|| {
                QueryError::CodecError("FDE CIE pointer underflows .eh_frame".to_string())
            })?;
            let enc = *cie_encodings.get(&cie_start).ok_or_else(|| {
                QueryError::CodecError(format!("FDE references unknown CIE at {cie_start:#x}"))
            })?;
            let body = &data[id_pos + 4..rec_end];
            let loc_field_addr = section_addr.offset.wrapping_add((id_pos + 4) as u64);
            let (init_loc, used) = decode_eh_ptr(
                body,
                enc,
                ptr_bytes,
                big_endian,
                loc_field_addr,
                section_addr.offset,
            )?;
            // `address_range` is always unsigned of the same byte width without base relocation.
            let range_fmt = match enc & 0x0f {
                0x0b => 0x03, // sdata4 -> udata4
                0x0c => 0x04, // sdata8 -> udata8
                other => other,
            };
            let (addr_range, _) = decode_eh_ptr(
                body.get(used..).unwrap_or(&[]),
                range_fmt,
                ptr_bytes,
                big_endian,
                0,
                0,
            )?;
            let end_addr = init_loc.saturating_add(addr_range);
            fdes.push(EhFrameFde {
                range: AddrRange {
                    space: section_addr.space,
                    start: init_loc,
                    end: end_addr,
                },
                cie_offset: cie_start as u64,
            });
        }
        pos = rec_end;
    }
    fdes.sort();
    Ok(fdes)
}

fn parse_cie_fde_encoding(body: &[u8], ptr_bytes: u8) -> Result<u8, QueryError> {
    if body.is_empty() {
        return Err(QueryError::CodecError("empty CIE body".to_string()));
    }
    let version = body[0];
    let mut i = 1usize;
    let nul = body[i..]
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| QueryError::CodecError("unterminated CIE augmentation".to_string()))?;
    let aug = &body[i..i + nul];
    i += nul + 1;
    if version >= 4 {
        if i + 2 > body.len() {
            return Err(QueryError::CodecError(
                "truncated CIE v4 header".to_string(),
            ));
        }
        i += 2; // address_size, segment_selector_size
    }
    // Skip code_alignment_factor (ULEB), data_alignment_factor (SLEB), return_address_register.
    i = skip_leb128(body, i)?;
    i = skip_leb128(body, i)?;
    if version == 1 {
        if i >= body.len() {
            return Err(QueryError::CodecError(
                "truncated CIE v1 ret reg".to_string(),
            ));
        }
        i += 1;
    } else {
        i = skip_leb128(body, i)?;
    }
    if aug.first() != Some(&b'z') {
        return Ok(0x00); // DW_EH_PE_absptr
    }
    let (_aug_len, next) = read_uleb128(body, i)?;
    i = next;
    for &ch in &aug[1..] {
        match ch {
            b'R' => {
                let enc = *body.get(i).ok_or_else(|| {
                    QueryError::CodecError("truncated CIE 'R' encoding".to_string())
                })?;
                return Ok(enc);
            }
            b'L' => {
                i = i
                    .checked_add(1)
                    .filter(|&p| p <= body.len())
                    .ok_or_else(|| {
                        QueryError::CodecError("truncated CIE 'L' encoding".to_string())
                    })?;
            }
            b'P' => {
                let penc = *body.get(i).ok_or_else(|| {
                    QueryError::CodecError("truncated CIE 'P' encoding".to_string())
                })?;
                i += 1;
                let psz = match penc & 0x0f {
                    0x00 => usize::from(ptr_bytes),
                    0x02 | 0x0a => 2,
                    0x03 | 0x0b => 4,
                    0x04 | 0x0c => 8,
                    _ => {
                        return Err(QueryError::CodecError(format!(
                            "unsupported CIE personality encoding {penc:#04x}"
                        )));
                    }
                };
                i = i
                    .checked_add(psz)
                    .filter(|&p| p <= body.len())
                    .ok_or_else(|| {
                        QueryError::CodecError("truncated CIE 'P' payload".to_string())
                    })?;
            }
            b'S' | b'B' => {}
            other => {
                return Err(QueryError::CodecError(format!(
                    "unsupported CIE augmentation character 0x{other:02x}"
                )));
            }
        }
    }
    Ok(0x00)
}

fn decode_eh_ptr(
    buf: &[u8],
    enc: u8,
    ptr_bytes: u8,
    big_endian: bool,
    field_addr: u64,
    section_addr: u64,
) -> Result<(u64, usize), QueryError> {
    if enc == 0xff {
        return Ok((0, 0));
    }
    if enc & 0x80 != 0 {
        return Err(QueryError::CodecError(format!(
            "unsupported DW_EH_PE_indirect encoding {enc:#04x}"
        )));
    }
    let fmt = enc & 0x0f;
    let app = enc & 0x70;
    let (raw, used): (i128, usize) = match fmt {
        0x00 if ptr_bytes == 4 => (i128::from(read_u32_checked(buf, big_endian)?), 4),
        0x00 => (i128::from(read_u64_checked(buf, big_endian)?), 8),
        0x03 => (i128::from(read_u32_checked(buf, big_endian)?), 4),
        0x04 => (i128::from(read_u64_checked(buf, big_endian)?), 8),
        0x0b => (i128::from(read_u32_checked(buf, big_endian)? as i32), 4),
        0x0c => (i128::from(read_u64_checked(buf, big_endian)? as i64), 8),
        _ => {
            return Err(QueryError::CodecError(format!(
                "unsupported DW_EH_PE format {enc:#04x}"
            )));
        }
    };
    let base: u64 = match app {
        0x00 => 0,
        0x10 => field_addr,
        0x30 => section_addr,
        _ => {
            return Err(QueryError::CodecError(format!(
                "unsupported DW_EH_PE application {enc:#04x}"
            )));
        }
    };
    let resolved = (i128::from(base)).wrapping_add(raw) as u64;
    Ok((resolved, used))
}

/// Group small/contiguous `.eh_frame` FDE stubs (`len <= max_stub_bytes`) into
/// [`SuperCfgCluster`]s via [`cluster_contiguous_stubs`].
#[must_use]
pub fn cluster_eh_frame_fdes(
    fdes: &[EhFrameFde],
    max_stub_bytes: u64,
    max_gap_bytes: u64,
    min_cluster_size: usize,
) -> Vec<SuperCfgCluster> {
    let stubs: Vec<StubBlock> = fdes
        .iter()
        .filter(|f| !f.range.is_empty() && f.range.len() <= max_stub_bytes)
        .map(|f| StubBlock {
            range: f.range,
            is_non_returning: false,
            is_indirect_tail: true,
        })
        .collect();
    cluster_contiguous_stubs(&stubs, max_gap_bytes, min_cluster_size)
}

/// Configuration for [`probe_reg_subsets`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegSubsetProbeConfig {
    /// Maximum subset cardinality (clamped to `1..=3`).
    pub max_subset_size: usize,
    /// Maximum total subsets evaluated (default `512`).
    pub max_subsets: usize,
    /// Skip supersets of already-successful subsets (default `true`).
    pub minimal_only: bool,
    /// Underlying concolic configuration per probe.
    pub concolic: ConcolicConfig,
}

impl Default for RegSubsetProbeConfig {
    fn default() -> Self {
        Self {
            max_subset_size: MAX_PROBE_SUBSET_SIZE,
            max_subsets: 512,
            minimal_only: true,
            concolic: ConcolicConfig {
                max_paths: 64,
                max_depth: 32,
                ..ConcolicConfig::default()
            },
        }
    }
}

/// Witnessing subset `S` (`|S| <= 3`) discovered by [`probe_reg_subsets`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegSubsetHit {
    /// Sorted SSA values marked symbolic in this probe.
    pub subset: Vec<ValueId>,
    /// Concrete witness model achieving `target`.
    pub model: BTreeMap<String, u128>,
}

/// Report returned by [`probe_reg_subsets`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegSubsetProbeReport {
    /// Number of subsets actually executed.
    pub subsets_probed: usize,
    /// `true` if the search stopped early due to `max_subsets`.
    pub truncated: bool,
    /// Winning subsets sorted by `(len, subset)`.
    pub hits: Vec<RegSubsetHit>,
}

/// Deterministically probe subsets `S` (`1 <= |S| <= max_subset_size.min(3)`) of `candidates`
/// by symbolizing only `S` while pinning all other entries in `seed_values` concretely.
pub fn probe_reg_subsets(
    func: &MidFunc,
    candidates: &[ValueId],
    seed_values: &BTreeMap<ValueId, u128>,
    target: SymTarget,
    solver: &dyn SymSolver,
    config: &RegSubsetProbeConfig,
) -> Result<RegSubsetProbeReport, QueryError> {
    let mut unique_cands: Vec<ValueId> = candidates
        .iter()
        .copied()
        .filter(|v| v.index() < func.values.len())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique_cands.len() > MAX_PROBE_REGS {
        return Err(QueryError::BudgetExhausted {
            kind: "probe_candidate_regs".to_string(),
            limit: MAX_PROBE_REGS,
        });
    }
    unique_cands.sort();
    let max_k = config.max_subset_size.clamp(1, MAX_PROBE_SUBSET_SIZE);
    let mut report = RegSubsetProbeReport::default();
    let mut winning_sets: Vec<Vec<ValueId>> = Vec::new();
    let engine = ConcolicEngine::new(config.concolic.clone());
    let empty_callees = BTreeMap::new();

    for k in 1..=max_k.min(unique_cands.len()) {
        let mut indices: Vec<usize> = (0..k).collect();
        loop {
            let subset: Vec<ValueId> = indices.iter().map(|&i| unique_cands[i]).collect();
            let covered = config.minimal_only
                && winning_sets
                    .iter()
                    .any(|w| w.iter().all(|v| subset.contains(v)));
            if !covered {
                if report.subsets_probed >= config.max_subsets {
                    report.truncated = true;
                    return Ok(report);
                }
                report.subsets_probed += 1;
                let mut arena = SymArena::new(config.concolic.max_expr_nodes);
                let mut env = BTreeMap::new();
                for (&vid, &val) in seed_values {
                    if let Some(vi) = func.values.get(vid.index()) {
                        let _p = env.insert(vid, arena.bv_const(vi.bits, val)?);
                    }
                }
                for &vid in &subset {
                    let bits = func.values[vid.index()].bits;
                    let _p = env.insert(vid, arena.var(format!("probe_v{}", vid.0), bits)?);
                }
                let ctx = SeededExploreCtx {
                    view: None,
                    mem_fallback: None,
                    callees: &empty_callees,
                    init_env: Some(env),
                    init_mem: None,
                };
                let rep = engine.explore_seeded(func, ctx, &mut arena, target, solver)?;
                if let Some(w) = rep.witnesses.into_iter().next() {
                    winning_sets.push(subset.clone());
                    report.hits.push(RegSubsetHit {
                        subset,
                        model: w.model,
                    });
                }
            }
            if !next_combination(&mut indices, unique_cands.len()) {
                break;
            }
        }
    }
    Ok(report)
}

fn next_combination(indices: &mut [usize], n: usize) -> bool {
    let k = indices.len();
    for i in (0..k).rev() {
        if indices[i] != i + n - k {
            indices[i] += 1;
            for j in i + 1..k {
                indices[j] = indices[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// Backward SSA dependency slice rooted at a [`Terminator::Indirect`] (`BRANCHIND`) expression.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchIndSlice {
    /// Block containing the indirect branch terminator.
    pub block: BlockId,
    /// Root indirect target expression.
    pub target_expr: ExprId,
    /// All SSA values visited along backward def-use edges.
    pub values: BTreeSet<ValueId>,
    /// All pure expressions visited.
    pub exprs: BTreeSet<ExprId>,
    /// All defining effects visited.
    pub effects: BTreeSet<EffectId>,
    /// All blocks contributing effects or phis to the slice.
    pub blocks: BTreeSet<BlockId>,
    /// Memory `Load` effects encountered inside the slice (e.g. jump-table reads).
    pub mem_loads: Vec<EffectId>,
    /// Deduplicated sorted constant literals encountered inside the slice.
    pub constants: Vec<u128>,
    /// Frontier SSA values without an in-function defining effect/phi (params/live-ins).
    pub input_values: BTreeSet<ValueId>,
    /// `true` if traversal hit `max_nodes` or `max_depth`.
    pub truncated: bool,
}

enum DefSite {
    Effect(BlockId, EffectId),
    Phi(BlockId, usize),
}

/// Compute a bounded backward SSA slice from `block`'s [`Terminator::Indirect`] target expression.
/// Returns `None` if `block` is absent or does not terminate with `Terminator::Indirect`.
#[must_use]
pub fn slice_backward_branchind(
    func: &MidFunc,
    block_id: BlockId,
    max_nodes: usize,
    max_depth: usize,
) -> Option<BranchIndSlice> {
    let block = func.blocks.get(&block_id)?;
    let Terminator::Indirect(target_expr) = block.term else {
        return None;
    };
    let mut def_map: FastMap<ValueId, DefSite> = new_fast_map();
    for (&bb, blk) in &func.blocks {
        for (p_idx, phi) in blk.phis.iter().enumerate() {
            let _p = def_map.insert(phi.dst, DefSite::Phi(bb, p_idx));
        }
        for &eid in &blk.effects {
            if let Some(eff) = func.effects.get(eid.index()) {
                eff.for_each_def(|d| {
                    let _p = def_map.insert(d, DefSite::Effect(bb, eid));
                });
            }
        }
    }

    let mut seen_exprs: FastSet<ExprId> = new_fast_set();
    let mut seen_vals: FastSet<ValueId> = new_fast_set();
    let mut seen_effs: FastSet<EffectId> = new_fast_set();
    let mut seen_blocks: FastSet<BlockId> = new_fast_set();
    let mut mem_loads: FastSet<EffectId> = new_fast_set();
    let mut consts: BTreeSet<u128> = BTreeSet::new();
    let mut inputs: BTreeSet<ValueId> = BTreeSet::new();
    let mut truncated = false;
    let mut budget = max_nodes.max(1);
    let _ib = seen_blocks.insert(block_id);

    enum Work {
        Expr(ExprId, usize),
        Val(ValueId, usize),
    }
    let mut stack = vec![Work::Expr(target_expr, 0)];
    while let Some(item) = stack.pop() {
        match item {
            Work::Expr(eid, depth) => {
                if !seen_exprs.insert(eid) {
                    continue;
                }
                if budget == 0 || depth > max_depth {
                    truncated = true;
                    continue;
                }
                budget -= 1;
                let Some(expr) = func.exprs.get(eid.index()) else {
                    continue;
                };
                match expr {
                    PureExpr::Const { value, .. } => {
                        let _ic = consts.insert(*value);
                    }
                    PureExpr::Value(v) => stack.push(Work::Val(*v, depth + 1)),
                    PureExpr::GlobalAddr { addr, .. } => {
                        let _ic = consts.insert(u128::from(addr.offset));
                    }
                    _ => expr.for_each_child(|c| stack.push(Work::Expr(c, depth + 1))),
                }
            }
            Work::Val(vid, depth) => {
                if !seen_vals.insert(vid) {
                    continue;
                }
                if budget == 0 || depth > max_depth {
                    truncated = true;
                    continue;
                }
                budget -= 1;
                match def_map.get(&vid) {
                    None => {
                        let _ii = inputs.insert(vid);
                    }
                    Some(&DefSite::Phi(bb, p_idx)) => {
                        let _ib = seen_blocks.insert(bb);
                        if let Some(phi) = func.blocks.get(&bb).and_then(|b| b.phis.get(p_idx)) {
                            for &(_, inc) in &phi.incoming {
                                stack.push(Work::Val(inc, depth + 1));
                            }
                        }
                    }
                    Some(&DefSite::Effect(bb, eid)) => {
                        let _ib = seen_blocks.insert(bb);
                        if seen_effs.insert(eid)
                            && let Some(eff) = func.effects.get(eid.index())
                        {
                            if matches!(eff, EffectOp::Load { .. }) {
                                let _il = mem_loads.insert(eid);
                            }
                            eff.for_each_expr(|e| stack.push(Work::Expr(e, depth + 1)));
                        }
                    }
                }
            }
        }
    }

    let mut loads_sorted: Vec<EffectId> = mem_loads.into_iter().collect();
    loads_sorted.sort();
    Some(BranchIndSlice {
        block: block_id,
        target_expr,
        values: seen_vals.into_iter().collect(),
        exprs: seen_exprs.into_iter().collect(),
        effects: seen_effs.into_iter().collect(),
        blocks: seen_blocks.into_iter().collect(),
        mem_loads: loads_sorted,
        constants: consts.into_iter().collect(),
        input_values: inputs,
        truncated,
    })
}

/// Compute backward slices for every [`Terminator::Indirect`] block in `func`, ordered by `BlockId`.
#[must_use]
pub fn slice_all_branchind(
    func: &MidFunc,
    max_nodes: usize,
    max_depth: usize,
) -> Vec<BranchIndSlice> {
    func.blocks
        .keys()
        .filter_map(|&bb| slice_backward_branchind(func, bb, max_nodes, max_depth))
        .collect()
}

fn read_u32_checked(buf: &[u8], big_endian: bool) -> Result<u32, QueryError> {
    if buf.len() < 4 {
        return Err(QueryError::CodecError(
            "truncated 4-byte .eh_frame value".to_string(),
        ));
    }
    Ok(read_u32_end(buf, 0, big_endian))
}

fn read_u64_checked(buf: &[u8], big_endian: bool) -> Result<u64, QueryError> {
    if buf.len() < 8 {
        return Err(QueryError::CodecError(
            "truncated 8-byte .eh_frame value".to_string(),
        ));
    }
    Ok(read_u64_end(buf, 0, big_endian))
}

fn skip_leb128(buf: &[u8], mut i: usize) -> Result<usize, QueryError> {
    for _ in 0..10 {
        let b = *buf
            .get(i)
            .ok_or_else(|| QueryError::CodecError("truncated LEB128 in .eh_frame".to_string()))?;
        i += 1;
        if b & 0x80 == 0 {
            return Ok(i);
        }
    }
    Err(QueryError::CodecError(
        "overlong LEB128 in .eh_frame".to_string(),
    ))
}

fn is_byte_in_ranges(ranges: &[AddrRange], space: AddressSpaceId, offset: u64) -> bool {
    let idx = ranges.partition_point(|r| (r.space, r.start) <= (space, offset));
    if idx == 0 {
        return false;
    }
    let r = ranges[idx - 1];
    r.space == space && offset >= r.start && offset < r.end
}

fn read_uleb128(buf: &[u8], mut i: usize) -> Result<(u64, usize), QueryError> {
    let mut val = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *buf
            .get(i)
            .ok_or_else(|| QueryError::CodecError("truncated ULEB128 in .eh_frame".to_string()))?;
        i += 1;
        if shift == 63 && b > 1 {
            return Err(QueryError::CodecError(
                "ULEB128 overflow in .eh_frame".to_string(),
            ));
        }
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok((val, i));
        }
    }
    Err(QueryError::CodecError(
        "overlong ULEB128 in .eh_frame".to_string(),
    ))
}
