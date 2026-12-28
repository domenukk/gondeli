//! Dynamic/structural 7-stage deobfuscation probe (`deobf_dyn_probe`) with ELF section
//! extraction, isolated emulator auto-spawn/snapshot, `commit_overlay`, `probe_reg_subsets`, and
//! `structuring_score`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, Confidence, Perms, ProgramView, Provenance, ProvenanceKind, Segment,
};
use gndli_emu::{Emulator, EmulatorConfig};
use gndli_ir::{BlockId, MidFunc, Terminator};
use gndli_query::{
    InitArrayConfig, PureRustBvSolver, RegSubsetProbeConfig, SymTarget, WxOepConfig,
    cluster_eh_frame_fdes, detect_wx_oep, extract_elf_deobf_sections, parse_eh_frame_fdes,
    parse_init_array_pointers, parse_init_array_slice, probe_reg_subsets, run_init_array_overlay,
    slice_all_branchind, structuring_score,
};

use super::dto::{DeobfDynProbeDto, WxOepDto};
use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::session::SessionInner;
use crate::session_emu::{EmuRunRequest, populate_emu_from_request};
use crate::session_mut::resolve_func_in_view;

/// Maximum `.init_array` entries parsed per probe.
const MAX_INIT_ARRAY_ENTRIES: usize = 64;

/// Maximum single overlay byte slice committed back into `ProgramDb` (`16 MiB`).
const MAX_COMMIT_OVERLAY_BYTES: usize = 16 * 1024 * 1024;

/// Maximum candidate SSA values fed to [`probe_reg_subsets`] during `deobf_dyn_probe`.
const MAX_PROBE_CANDIDATE_VALUES: usize = 4;

/// Bounded subset budget for [`probe_reg_subsets`] inside `deobf_dyn_probe`.
const MAX_PROBE_SUBSETS: usize = 16;

/// Compute a normalized CFG/AST structuring score directly from a [`MidFunc`].
fn compute_mid_structuring_score(mid: &MidFunc) -> f64 {
    let mut switches = 0usize;
    let mut ifs = 0usize;
    let mut unresolved_indirect = 0usize;
    let mut back_edges = 0usize;
    let mut visited: BTreeSet<BlockId> = BTreeSet::new();
    let mut on_stack: BTreeSet<BlockId> = BTreeSet::new();
    let mut dfs_stack: Vec<(BlockId, usize)> = vec![(mid.entry, 0)];
    let _ins_v = visited.insert(mid.entry);
    let _ins_s = on_stack.insert(mid.entry);

    while let Some((bid, next_idx)) = dfs_stack.pop() {
        let succs: Vec<BlockId> = mid
            .blocks
            .get(&bid)
            .map(|b| b.term.successors())
            .unwrap_or_default();
        if next_idx < succs.len() {
            dfs_stack.push((bid, next_idx + 1));
            let succ = succs[next_idx];
            if on_stack.contains(&succ) {
                back_edges += 1;
            } else if visited.insert(succ) {
                let _ins = on_stack.insert(succ);
                dfs_stack.push((succ, 0));
            }
        } else {
            let _rem = on_stack.remove(&bid);
        }
    }

    for blk in mid.blocks.values() {
        match blk.term {
            Terminator::Switch { .. } => switches += 1,
            Terminator::Branch { .. } => ifs += 1,
            Terminator::Indirect { .. } => unresolved_indirect += 1,
            Terminator::Jump(_) | Terminator::Return(_) | Terminator::Trap(_) => {}
        }
    }
    structuring_score(back_edges, switches, ifs, 0, unresolved_indirect)
}

/// Extract `.init_array` pointers and `.eh_frame` FDEs from ELF raw image bytes, falling back
/// to `view.segments()` for non-ELF or raw images.
fn extract_init_and_eh_frame(
    inner: &SessionInner,
    view: &ProgramView,
    default_space: gndli_core::AddressSpaceId,
    ptr_bytes: u8,
    big_endian: bool,
) -> (Vec<Address>, Vec<gndli_query::EhFrameFde>) {
    let mut init_ptrs: Vec<Address> = Vec::new();
    let mut eh_fdes = Vec::new();

    if let Some(raw) = inner.raw_image_bytes.as_deref()
        && let Ok(elf_secs) = extract_elf_deobf_sections(raw)
    {
        if let Some(ia) = elf_secs.init_array {
            init_ptrs.extend(parse_init_array_slice(
                ia.bytes,
                default_space,
                elf_secs.ptr_bytes,
                elf_secs.big_endian,
                MAX_INIT_ARRAY_ENTRIES,
            ));
        }
        if let Some(ef) = elf_secs.eh_frame
            && !ef.bytes.is_empty()
            && let Ok(parsed) = parse_eh_frame_fdes(
                ef.bytes,
                Address::new(default_space, ef.vaddr),
                elf_secs.ptr_bytes,
                elf_secs.big_endian,
            )
        {
            eh_fdes.extend(parsed);
        }
    }

    if init_ptrs.is_empty() || eh_fdes.is_empty() {
        for seg in view.segments() {
            if init_ptrs.is_empty() && seg.name.contains("init_array") {
                init_ptrs.extend(parse_init_array_pointers(
                    view,
                    seg.range,
                    ptr_bytes,
                    big_endian,
                    MAX_INIT_ARRAY_ENTRIES,
                ));
            }
            if eh_fdes.is_empty()
                && seg.name == ".eh_frame"
                && !seg.bytes.is_empty()
                && let Ok(parsed) =
                    parse_eh_frame_fdes(&seg.bytes, seg.range.start_addr(), ptr_bytes, big_endian)
            {
                eh_fdes.extend(parsed);
            }
        }
    }

    (init_ptrs, eh_fdes)
}

struct OverlayPatchSlice {
    range: AddrRange,
    bytes: Vec<u8>,
}

fn read_emu_range_bytes(emu: &Emulator, range: AddrRange) -> Option<OverlayPatchSlice> {
    let Ok(len) = usize::try_from(range.len()) else {
        return None;
    };
    if len == 0 || len > MAX_COMMIT_OVERLAY_BYTES {
        return None;
    }
    let mut buf = vec![0u8; len];
    if emu
        .mmu()
        .read_bytes_ro(range.start_addr(), &mut buf)
        .is_err()
    {
        return None;
    }
    Some(OverlayPatchSlice { range, bytes: buf })
}

fn commit_overlay_slices(
    inner: &mut SessionInner,
    slices: &[OverlayPatchSlice],
) -> Result<Vec<String>, AgentError> {
    if slices.is_empty() {
        return Ok(Vec::new());
    }
    let view = inner.view()?;
    let base_rev = view.revision();
    let prov = Provenance::new(
        ProvenanceKind::DynamicTrace,
        Confidence::new_clamped(8_500),
        base_rev.seq.saturating_add(1),
        "deobf_dyn_overlay",
    )?;
    let mut committed_ranges: Vec<AddrRange> = Vec::new();
    let new_rev = {
        let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
        let mut tx = db.begin();
        for slice in slices {
            let start = slice.range.start_addr();
            let fits_existing = view.segment_at(start).is_some_and(|seg| {
                start.offset >= seg.range.start && slice.range.end <= seg.range.end
            });
            if fits_existing {
                tx.patch_bytes(start, &slice.bytes)?;
                committed_ranges.push(slice.range);
            } else if view.segments().all(|seg| !seg.range.overlaps(slice.range)) {
                let seg = Segment::new(
                    slice.range,
                    Perms::RWX,
                    format!(".unpacked_{:x}", slice.range.start),
                    None,
                    false,
                    Arc::<[u8]>::from(slice.bytes.as_slice()),
                    prov.clone(),
                )?;
                tx.add_segment(seg)?;
                committed_ranges.push(slice.range);
            }
        }
        if committed_ranges.is_empty() {
            tx.rollback();
            return Ok(Vec::new());
        }
        tx.commit()?
    };
    for &range in &committed_ranges {
        let _inv = crate::fixup::invalidate_range_caches(inner, base_rev, new_rev, range)?;
    }
    Ok(committed_ranges
        .into_iter()
        .map(|r| format!("{}..{}", format_hex_addr(r.start), format_hex_addr(r.end)))
        .collect())
}

fn spawn_temp_probe_emu(inner: &mut SessionInner) -> Option<Emulator> {
    let isa = match inner.ensure_isa() {
        Ok(i) => i,
        Err(_err) => return None,
    };
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    emu.set_config(EmulatorConfig {
        mark_executed_code: true,
        ..*emu.config()
    });
    let req = EmuRunRequest {
        reset: true,
        linux_user: Some(false),
        ..EmuRunRequest::default()
    };
    if populate_emu_from_request(inner, &mut emu, &isa, &req).is_err() {
        return None;
    }
    let init_sp = u128::from(gndli_emu::DEFAULT_STACK_TOP.saturating_sub(0x100));
    if let Some(sp_name) = isa.info().stack_pointer.as_deref() {
        let _set = emu.set_reg(sp_name, init_sp);
    } else {
        for cand in ["RSP", "ESP", "sp", "SP"] {
            if emu.set_reg(cand, init_sp).is_ok() {
                break;
            }
        }
    }
    Some(emu)
}

/// Run the 7-stage dynamic/structural deobfuscation probe without mutating live `inner.emu`,
/// optionally committing dirty `.init_array` / `W^X` OEP pages into `ProgramDb`.
pub(super) fn run_deobf_dyn_probe(
    inner: &mut SessionInner,
    func_selector: Option<&str>,
    run_init_array: bool,
    eh_frame_max_stub: u64,
    commit_overlay: bool,
) -> Result<DeobfDynProbeDto, AgentError> {
    let view = inner.view()?;
    let default_space = inner.default_space();
    let big_endian = view.endian() == gndli_core::Endianness::Big;
    let ptr_bytes: u8 = match view.arch() {
        gndli_core::ArchId::X86
        | gndli_core::ArchId::Arm
        | gndli_core::ArchId::Thumb
        | gndli_core::ArchId::Riscv32
        | gndli_core::ArchId::Mips32 => 4,
        _ => 8,
    };

    let (init_ptrs, eh_fdes) =
        extract_init_and_eh_frame(inner, &view, default_space, ptr_bytes, big_endian);
    let eh_clusters = cluster_eh_frame_fdes(&eh_fdes, eh_frame_max_stub.max(16), 16, 2);

    // Either snapshot live `inner.emu` (restoring it unconditionally afterward) or spawn an
    // isolated temporary `Emulator` so probes never return null when an ISA is available and
    // never mutate live emulator state.
    let mut temp_emu = if inner.emu.is_none() {
        spawn_temp_probe_emu(inner)
    } else {
        None
    };

    let mut pending_overlays: Vec<OverlayPatchSlice> = Vec::new();
    let mut init_overlay = None;
    let mut wx_oep = None;

    let spawned_temp = temp_emu.is_some();
    let active_emu = inner.emu.as_mut().or(temp_emu.as_mut());
    if let Some(emu) = active_emu {
        let live_snap = emu.snapshot();
        if run_init_array && !init_ptrs.is_empty() {
            let sentinel = Address::new(
                default_space,
                if ptr_bytes == 4 {
                    0xffff_fff0
                } else {
                    0xdead_beef_cafe_0000
                },
            );
            let mut cfg = InitArrayConfig::new(sentinel);
            if spawned_temp {
                cfg.stack_top = Some(gndli_emu::DEFAULT_STACK_TOP.saturating_sub(0x100));
            }
            let run_res = run_init_array_overlay(emu, &init_ptrs, &cfg);
            match run_res {
                Ok(res) => {
                    if commit_overlay {
                        for outcome in &res.outcomes {
                            if outcome.kept_state {
                                for &rng in &outcome.smc_ranges {
                                    if let Some(slice) = read_emu_range_bytes(emu, rng) {
                                        pending_overlays.push(slice);
                                    }
                                }
                            }
                        }
                    }
                    init_overlay = Some(res);
                }
                Err(err) => {
                    emu.restore(&live_snap);
                    return Err(err.into());
                }
            }
        }

        let oep_snap = emu.snapshot();
        let (candidates, exit, insns) = detect_wx_oep(emu, &WxOepConfig::default());
        if commit_overlay {
            let smc_ranges = emu.drain_smc_events();
            for rng in smc_ranges {
                if let Some(slice) = read_emu_range_bytes(emu, rng) {
                    pending_overlays.push(slice);
                }
            }
            for cand in &candidates {
                if let Some(slice) = read_emu_range_bytes(emu, cand.range) {
                    pending_overlays.push(slice);
                }
            }
        }
        emu.restore(&oep_snap);
        emu.restore(&live_snap);
        wx_oep = Some(WxOepDto {
            candidates,
            exit,
            insns,
        });
    }

    let overlay_committed_ranges = if commit_overlay && !pending_overlays.is_empty() {
        commit_overlay_slices(inner, &pending_overlays)?
    } else {
        Vec::new()
    };

    let mut branchind_slices = None;
    let mut score_opt = None;
    let mut reg_subset_probe = None;

    if let Some(sel) = func_selector {
        let latest_view = inner.view()?;
        let frec = resolve_func_in_view(&latest_view, sel, default_space)?;
        let mid = inner.mid_for_func(frec.id)?;
        let slices = slice_all_branchind(&mid, 64, 16);
        score_opt = Some(compute_mid_structuring_score(&mid));
        let mut cand_set = BTreeSet::new();
        for s in &slices {
            for &vid in &s.input_values {
                if cand_set.len() < MAX_PROBE_CANDIDATE_VALUES {
                    let _ins = cand_set.insert(vid);
                }
            }
        }
        if cand_set.is_empty() {
            for &vid in &mid.params {
                if cand_set.len() < MAX_PROBE_CANDIDATE_VALUES {
                    let _ins = cand_set.insert(vid);
                }
            }
        }
        if !cand_set.is_empty() {
            let cands: Vec<_> = cand_set.into_iter().collect();
            let solver = PureRustBvSolver::default();
            let probe_cfg = RegSubsetProbeConfig {
                max_subsets: MAX_PROBE_SUBSETS,
                ..RegSubsetProbeConfig::default()
            };
            if let Ok(rep) = probe_reg_subsets(
                &mid,
                &cands,
                &BTreeMap::new(),
                SymTarget::Return,
                &solver,
                &probe_cfg,
            ) {
                reg_subset_probe = Some(rep);
            }
        }
        branchind_slices = Some(slices);
    }

    Ok(DeobfDynProbeDto {
        init_array_pointers: init_ptrs
            .iter()
            .map(|a| format_hex_addr(a.offset))
            .collect(),
        init_array_overlay: init_overlay,
        eh_frame_fde_count: eh_fdes.len(),
        eh_frame_clusters: eh_clusters,
        wx_oep,
        branchind_slices,
        structuring_score: score_opt,
        reg_subset_probe,
        overlay_committed_ranges,
    })
}
