//! Memory-slice merging, emulator code gathering, lifting, and concrete replay helpers for
//! [`crate::symbex_live`].

use core::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, Endianness, FastMap, Perms, ProgramDb, ProgramView,
    Provenance, ProvenanceKind, Segment, SpaceInfo,
};
use gndli_emu::{EmuExit, Emulator, PAGE_SHIFT, PAGE_SIZE, PagePerm, SoftMmu, VaAccess};
use gndli_ir::{MidFunc, OptConfig, Terminator, lower_function_with_info, optimize_func};
use gndli_lift::{LiftedFunction, Lifter, LruLiftCache, lift_function};
use gndli_sleigh::{CompiledIsa, ContextState, IsaInfo, RegisterDef};

use crate::error::QueryError;
use crate::symbex::SymTarget;
use crate::symbex_live::{LiveMemSlice, LiveSeedState, LiveWitness, ReplayVerification};
use crate::symbex_mem::MemFallback;

pub(crate) struct EmuMemFallback<'a> {
    pub(crate) mmu: &'a SoftMmu,
}

impl MemFallback for EmuMemFallback<'_> {
    fn read_u8(&self, addr: Address) -> Option<u8> {
        let mut b = [0u8; 1];
        // HYGIENE: unmapped or faulted guest byte simply reports absent to SymMem
        self.mmu.read_bytes_ro(addr, &mut b).ok().map(|()| b[0])
    }
}

pub(crate) struct SliceMemFallback<'a> {
    merged: &'a [LiveMemSlice],
}

impl<'a> SliceMemFallback<'a> {
    pub(crate) const fn from_merged(merged: &'a [LiveMemSlice]) -> Self {
        Self { merged }
    }
}

impl MemFallback for SliceMemFallback<'_> {
    fn read_u8(&self, addr: Address) -> Option<u8> {
        let idx = self
            .merged
            .partition_point(|s| (s.addr.space, s.addr.offset) <= (addr.space, addr.offset));
        if idx == 0 {
            return None;
        }
        let slice = &self.merged[idx - 1];
        if slice.addr.space != addr.space {
            return None;
        }
        let rel = addr.offset.checked_sub(slice.addr.offset)? as usize;
        slice.bytes.get(rel).copied()
    }
}

pub(crate) fn gather_emu_code_slices(
    emu: &Emulator,
    target: SymTarget,
    max_window: usize,
) -> Result<Vec<LiveMemSlice>, QueryError> {
    let pc = emu.pc();
    let mmu = emu.mmu();
    let max_pages = (max_window.div_ceil(PAGE_SIZE)).max(1) as u64;
    let check_exec = emu.config().check_exec_perm;
    let mut raw = Vec::new();

    if mmu.paging_enabled() {
        let page_mask = !((PAGE_SIZE as u64) - 1);
        let pc_page = pc.offset & page_mask;
        let back_pages = (max_pages / 4).max(1);
        let mut back_slices = Vec::new();
        for delta in 1..=back_pages {
            let Some(page_start) = pc_page.checked_sub(delta.saturating_mul(PAGE_SIZE as u64))
            else {
                break;
            };
            let mut buf = vec![0u8; PAGE_SIZE];
            match mmu.fetch_bytes(Address::new(pc.space, page_start), &mut buf, check_exec) {
                Ok(n) if n > 0 => {
                    buf.truncate(n);
                    back_slices.push(LiveMemSlice::new(Address::new(pc.space, page_start), buf));
                }
                Ok(_) => break,
                Err(_fault) => break,
            }
        }
        back_slices.reverse();
        raw.extend(back_slices);

        let start_off = if pc_page < pc.offset {
            let mut head = vec![0u8; (pc.offset - pc_page) as usize];
            match mmu.fetch_bytes(Address::new(pc.space, pc_page), &mut head, check_exec) {
                Ok(n) if n > 0 => {
                    head.truncate(n);
                    raw.push(LiveMemSlice::new(Address::new(pc.space, pc_page), head));
                }
                Ok(_) => {}
                Err(_fault) => {}
            }
            pc.offset
        } else {
            pc.offset
        };

        let mut cursor = start_off;
        let mut remaining = max_window;
        while remaining > 0 {
            let chunk_len = remaining.min(PAGE_SIZE);
            let mut buf = vec![0u8; chunk_len];
            match mmu.fetch_bytes(Address::new(pc.space, cursor), &mut buf, check_exec) {
                Ok(0) => break,
                Err(_fault) => break,
                Ok(n) => {
                    buf.truncate(n);
                    raw.push(LiveMemSlice::new(Address::new(pc.space, cursor), buf));
                    cursor = match cursor.checked_add(n as u64) {
                        Some(next) => next,
                        None => break,
                    };
                    remaining = remaining.saturating_sub(n);
                }
            }
        }
        if let SymTarget::Site(taddr) = target {
            let tpage = taddr.offset & page_mask;
            let mut buf = vec![0u8; PAGE_SIZE];
            let fetched_page =
                match mmu.fetch_bytes(Address::new(taddr.space, tpage), &mut buf, check_exec) {
                    Ok(n) if n > 0 => {
                        buf.truncate(n);
                        raw.push(LiveMemSlice::new(Address::new(taddr.space, tpage), buf));
                        true
                    }
                    Ok(_) => false,
                    Err(_fault) => false,
                };
            if !fetched_page && tpage != taddr.offset {
                let mut tail = vec![0u8; PAGE_SIZE];
                if let Ok(n) = mmu.fetch_bytes(taddr, &mut tail, check_exec)
                    && n > 0
                {
                    tail.truncate(n);
                    raw.push(LiveMemSlice::new(taddr, tail));
                }
            }
        }
        return merge_mem_slices(&raw);
    }

    let is_code_page = |space: AddressSpaceId, pfn: u64| -> Option<&[u8; PAGE_SIZE]> {
        let perms = mmu.page_perm_slice(space, pfn)?;
        let req = if check_exec {
            PagePerm::MAP.bits() | PagePerm::EXEC.bits()
        } else {
            PagePerm::MAP.bits() | PagePerm::READ.bits()
        };
        if !perms.iter().any(|&p| (p & req) == req) {
            return None;
        }
        mmu.page_data_slice(space, pfn)
    };

    let mut chosen: BTreeSet<(AddressSpaceId, u64)> = BTreeSet::new();
    let start_pfn = pc.offset >> PAGE_SHIFT;
    for delta in 0..max_pages {
        let Some(pfn) = start_pfn.checked_add(delta) else {
            break;
        };
        if is_code_page(pc.space, pfn).is_some() {
            let _ins = chosen.insert((pc.space, pfn));
        } else {
            break;
        }
    }
    let back_limit = (max_pages / 4).max(1);
    for delta in 1..=back_limit {
        let Some(pfn) = start_pfn.checked_sub(delta) else {
            break;
        };
        if is_code_page(pc.space, pfn).is_some() {
            let _ins = chosen.insert((pc.space, pfn));
        } else {
            break;
        }
    }
    if let SymTarget::Site(taddr) = target {
        let tpfn = taddr.offset >> PAGE_SHIFT;
        if is_code_page(taddr.space, tpfn).is_some() {
            let _ins = chosen.insert((taddr.space, tpfn));
        }
    }
    for (space, pfn) in chosen {
        if let Some(data) = mmu.page_data_slice(space, pfn) {
            raw.push(LiveMemSlice::new(
                Address::new(space, pfn << PAGE_SHIFT),
                data.to_vec(),
            ));
        }
    }
    merge_mem_slices(&raw)
}

pub(crate) fn build_program_db(
    info: &IsaInfo,
    merged: &[LiveMemSlice],
) -> Result<ProgramDb, QueryError> {
    let mut db = ProgramDb::new_empty(info.arch, info.endian);
    let mut tx = db.begin();
    let mut added_spaces: BTreeSet<AddressSpaceId> = BTreeSet::new();
    for sp in &info.spaces {
        if sp.id == info.default_space || merged.iter().any(|s| s.addr.space == sp.id) {
            let sinfo = SpaceInfo::new(
                sp.id,
                sp.name.clone(),
                sp.kind,
                sp.addr_bytes.clamp(1, 8),
                sp.wordsize.max(1),
                sp.big_endian,
                sp.id == info.default_space,
            )?;
            tx.add_space(sinfo)?;
            let _ins = added_spaces.insert(sp.id);
        }
    }
    for (idx, slice) in merged.iter().enumerate() {
        if slice.bytes.is_empty() || !added_spaces.contains(&slice.addr.space) {
            continue;
        }
        let range = AddrRange::from_len(
            slice.addr.space,
            slice.addr.offset,
            slice.bytes.len() as u64,
        )?;
        let seg = Segment::new(
            range,
            Perms::RWX,
            format!("live_{idx}"),
            None,
            false,
            slice.bytes.clone(),
            Provenance::certain(ProvenanceKind::DynamicTrace, "live symbex seed"),
        )?;
        tx.add_segment(seg)?;
    }
    let _rev = tx.commit()?;
    Ok(db)
}

pub(crate) fn lift_and_lower(
    isa: &Arc<CompiledIsa>,
    view: &ProgramView,
    pc: Address,
    ctx: ContextState,
) -> Result<(LiftedFunction, MidFunc), QueryError> {
    let lifter = Lifter::from_compiled_isa(Arc::clone(isa), LruLiftCache::new(4_096));
    let lifted = lift_function(&lifter, view, pc, Some(ctx))
        .map_err(|err| QueryError::SolverError(format!("lift at {pc} failed: {err}")))?;
    let mut mid = lower_function_with_info(&lifted, isa.info(), isa.compiler_spec(), view)
        .map_err(|err| QueryError::SolverError(format!("lower at {pc} failed: {err}")))?;
    // Disable stack-slot promotion so loads from the live seeded stack hit `SymMem` directly.
    let opt_cfg = OptConfig {
        max_iters: 4,
        enable_egraph: false,
        enable_stack_promo: false,
        enable_cff: false,
        enable_types: false,
        enable_merge: false,
        verify_after_build: false,
        ..OptConfig::default()
    };
    let _stats = optimize_func(&mut mid, &opt_cfg)
        .map_err(|err| QueryError::SolverError(format!("optimize at {pc} failed: {err}")))?;
    Ok((lifted, mid))
}

pub(crate) fn build_emulator_from_seed(
    seed: &LiveSeedState,
    isa: &Arc<CompiledIsa>,
) -> Result<Emulator, QueryError> {
    let mut emu = Emulator::from_compiled_isa(Arc::clone(isa));
    // Union page permissions across `mem_slices` and `symbolic_mem_ranges` so a symbolic buffer
    // sharing a 4 KiB page with executable code never strips `PagePerm::EXEC`.
    let mut page_perms: BTreeMap<(AddressSpaceId, u64), PagePerm> = BTreeMap::new();
    for slice in &seed.mem_slices {
        if !slice.bytes.is_empty() {
            record_page_perms(
                &mut page_perms,
                slice.addr,
                slice.bytes.len() as u64,
                PagePerm::RWX | PagePerm::INIT,
            )?;
        }
    }
    for range in &seed.symbolic_mem_ranges {
        if range.len > 0 {
            record_page_perms(
                &mut page_perms,
                range.addr,
                u64::from(range.len),
                PagePerm::RW | PagePerm::INIT,
            )?;
        }
    }
    let mut cur: Option<(AddressSpaceId, u64, u64, PagePerm)> = None;
    for ((space, pfn), perm) in page_perms {
        match cur {
            Some((cs, cstart, cend, cperm))
                if cs == space && cperm == perm && cend.checked_add(1) == Some(pfn) =>
            {
                cur = Some((cs, cstart, pfn, cperm));
            }
            Some((cs, cstart, cend, cperm)) => {
                map_pfn_run(&mut emu, cs, cstart, cend, cperm)?;
                cur = Some((space, pfn, pfn, perm));
            }
            None => cur = Some((space, pfn, pfn, perm)),
        }
    }
    if let Some((cs, cstart, cend, cperm)) = cur {
        map_pfn_run(&mut emu, cs, cstart, cend, cperm)?;
    }

    for slice in &seed.mem_slices {
        if !slice.bytes.is_empty() {
            emu.mmu_mut()
                .write_bytes_raw(slice.addr, &slice.bytes, true)
                .map_err(|fault| QueryError::SolverError(format!("replay write fault: {fault}")))?;
        }
    }
    let info = isa.info();
    let sorted_regs = sort_regs_widest_first(info, &seed.regs);
    for (name, val) in sorted_regs {
        emu.set_reg(name, val)?;
    }
    if let Some(ctx) = seed.context {
        emu.set_context(ctx);
    }
    emu.set_pc(seed.pc);
    Ok(emu)
}

fn record_page_perms(
    page_perms: &mut BTreeMap<(AddressSpaceId, u64), PagePerm>,
    addr: Address,
    len: u64,
    perm: PagePerm,
) -> Result<(), QueryError> {
    let end = addr
        .offset
        .checked_add(len)
        .ok_or_else(|| QueryError::SolverError("seed memory slice overflow".to_string()))?;
    let first_pfn = addr.offset >> PAGE_SHIFT;
    let last_pfn = end.saturating_sub(1) >> PAGE_SHIFT;
    for pfn in first_pfn..=last_pfn {
        let entry = page_perms
            .entry((addr.space, pfn))
            .or_insert(PagePerm::empty());
        *entry |= perm;
    }
    Ok(())
}

fn map_pfn_run(
    emu: &mut Emulator,
    space: AddressSpaceId,
    first_pfn: u64,
    last_pfn: u64,
    perm: PagePerm,
) -> Result<(), QueryError> {
    let count = last_pfn
        .checked_sub(first_pfn)
        .and_then(|d| d.checked_add(1))
        .ok_or_else(|| QueryError::SolverError("seed page count overflow".to_string()))?;
    let byte_len = count
        .checked_mul(PAGE_SIZE as u64)
        .ok_or_else(|| QueryError::SolverError("seed page alignment overflow".to_string()))?;
    let base = first_pfn << PAGE_SHIFT;
    let _end = base
        .checked_add(byte_len)
        .ok_or_else(|| QueryError::SolverError("seed page alignment overflow".to_string()))?;
    emu.mmu_mut()
        .map_range(Address::new(space, base), byte_len, perm)
        .map_err(|fault| QueryError::SolverError(format!("replay map fault: {fault}")))
}

fn sort_regs_widest_first<'a>(
    info: &IsaInfo,
    regs: &'a BTreeMap<String, u128>,
) -> Vec<(&'a str, u128)> {
    let mut entries: Vec<(&RegisterDef, &'a str, u128)> = Vec::with_capacity(regs.len());
    for (name, &val) in regs {
        if let Some(def) = info.registers.by_name(name) {
            entries.push((def, name.as_str(), val));
        }
    }
    entries.sort_by_key(|&(def, name, _)| (Reverse(def.size), def.offset, name));
    entries
        .into_iter()
        .map(|(_, name, val)| (name, val))
        .collect()
}

pub(crate) fn replay_on_emulator(
    emu: &mut Emulator,
    witness: &LiveWitness,
    target_addrs: &BTreeSet<Address>,
    max_insns: u64,
) -> Result<ReplayVerification, QueryError> {
    let ordered_regs: Vec<(String, u128)> =
        sort_regs_widest_first(emu.isa_info(), &witness.reg_assignments)
            .into_iter()
            .map(|(n, v)| (n.to_string(), v))
            .collect();
    for (name, val) in ordered_regs {
        emu.set_reg(&name, val)?;
    }
    for slice in &witness.mem_writes {
        if !slice.bytes.is_empty() {
            write_witness_slice(emu, slice)?;
        }
    }
    if target_addrs.is_empty() {
        return Ok(ReplayVerification {
            verified: false,
            reached_addr: None,
            final_pc: emu.pc(),
            insns_executed: 0,
            exit: "no concrete target address resolved for replay".to_string(),
        });
    }
    let start_icount = emu.icount();
    if target_addrs.contains(&emu.pc()) {
        return Ok(ReplayVerification {
            verified: true,
            reached_addr: Some(emu.pc()),
            final_pc: emu.pc(),
            insns_executed: 0,
            exit: format!("already at target {}", emu.pc()),
        });
    }
    for &addr in target_addrs {
        emu.add_breakpoint(addr);
    }
    let exit = emu.run(max_insns);
    let reached = match exit {
        EmuExit::Breakpoint(a) if target_addrs.contains(&a) => Some(a),
        _ if target_addrs.contains(&emu.pc()) => Some(emu.pc()),
        _ => None,
    };
    Ok(ReplayVerification {
        verified: reached.is_some(),
        reached_addr: reached,
        final_pc: emu.pc(),
        insns_executed: emu.icount().saturating_sub(start_icount),
        exit: format!("{exit}"),
    })
}

fn write_witness_slice(emu: &mut Emulator, slice: &LiveMemSlice) -> Result<(), QueryError> {
    if !emu.mmu().paging_enabled() {
        return emu
            .mmu_mut()
            .write_bytes_raw(slice.addr, &slice.bytes, true)
            .map_err(|fault| QueryError::SolverError(format!("witness write fault: {fault}")));
    }
    let page_mask = (PAGE_SIZE as u64) - 1;
    let mut cursor = slice.addr.offset;
    let mut off = 0usize;
    while off < slice.bytes.len() {
        let page_off = (cursor & page_mask) as usize;
        let count = (slice.bytes.len() - off).min(PAGE_SIZE - page_off);
        let tr = emu
            .mmu_mut()
            .translate_va(Address::new(slice.addr.space, cursor), VaAccess::Read)
            .map_err(|fault| {
                QueryError::SolverError(format!("witness translate fault: {fault}"))
            })?;
        emu.mmu_mut()
            .write_bytes_raw(
                Address::new(slice.addr.space, tr.paddr),
                &slice.bytes[off..off + count],
                true,
            )
            .map_err(|fault| QueryError::SolverError(format!("witness write fault: {fault}")))?;
        cursor = cursor
            .checked_add(count as u64)
            .ok_or_else(|| QueryError::SolverError("witness slice address overflow".to_string()))?;
        off += count;
    }
    Ok(())
}

pub(crate) fn resolve_target_addrs(
    mid: &MidFunc,
    lifted: Option<&LiftedFunction>,
    target: SymTarget,
) -> BTreeSet<Address> {
    let mut out = BTreeSet::new();
    match target {
        SymTarget::Site(addr) => {
            let _ins = out.insert(addr);
        }
        SymTarget::Block(bb) => {
            if let Some(block) = mid.blocks.get(&bb) {
                let _ins = out.insert(block.origin_range.start_addr());
            }
        }
        SymTarget::Effect(eid) => {
            if let Some(addr) = mid.origin_addrs.get(eid.index()).copied().flatten() {
                let _ins = out.insert(addr);
            } else {
                for block in mid.blocks.values() {
                    if block.effects.contains(&eid) {
                        let _ins = out.insert(block.origin_range.start_addr());
                    }
                }
            }
        }
        SymTarget::Return => {
            for block in mid.blocks.values() {
                if !matches!(block.term, Terminator::Return(_)) {
                    continue;
                }
                let lifted_last = lifted.and_then(|lf| {
                    lf.blocks
                        .values()
                        .find(|lb| lb.id == block.id)
                        .and_then(|lb| lb.insts.last())
                        .map(|li| li.decoded.addr)
                });
                let eff_last = block
                    .effects
                    .iter()
                    .rev()
                    .find_map(|eid| mid.origin_addrs.get(eid.index()).copied().flatten());
                let addr = lifted_last
                    .or(eff_last)
                    .unwrap_or_else(|| block.origin_range.start_addr());
                let _ins = out.insert(addr);
            }
        }
    }
    out
}

/// Coalesce overlapping/adjacent [`LiveMemSlice`]s into sorted disjoint slices with strict
/// **later-slice-wins** precedence regardless of start offsets. Rejects `u64` address overflow.
pub(crate) fn merge_mem_slices(slices: &[LiveMemSlice]) -> Result<Vec<LiveMemSlice>, QueryError> {
    let mut spans_by_space: BTreeMap<AddressSpaceId, Vec<(u64, u64)>> = BTreeMap::new();
    for s in slices {
        if s.bytes.is_empty() {
            continue;
        }
        let end = s
            .addr
            .offset
            .checked_add(s.bytes.len() as u64)
            .ok_or_else(|| {
                QueryError::SolverError(format!(
                    "memory slice {} + {} overflows u64",
                    s.addr,
                    s.bytes.len()
                ))
            })?;
        spans_by_space
            .entry(s.addr.space)
            .or_default()
            .push((s.addr.offset, end));
    }
    let mut merged: Vec<LiveMemSlice> = Vec::new();
    for (space, mut list) in spans_by_space {
        list.sort_unstable();
        let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(list.len());
        for (start, end) in list {
            if let Some(last) = intervals.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                intervals.push((start, end));
            }
        }
        for (start, end) in intervals {
            let len = usize::try_from(end - start).map_err(|_err| {
                QueryError::SolverError("merged memory slice exceeds usize".to_string())
            })?;
            merged.push(LiveMemSlice::new(
                Address::new(space, start),
                vec![0u8; len],
            ));
        }
    }
    // Apply bytes in original slice order so later slices always win on overlap.
    for s in slices {
        if s.bytes.is_empty() {
            continue;
        }
        let idx = merged
            .partition_point(|m| (m.addr.space, m.addr.offset) <= (s.addr.space, s.addr.offset));
        if let Some(dst) = idx.checked_sub(1).and_then(|i| merged.get_mut(i)) {
            let off = (s.addr.offset - dst.addr.offset) as usize;
            dst.bytes[off..off + s.bytes.len()].copy_from_slice(&s.bytes);
        }
    }
    Ok(merged)
}

pub(crate) fn read_reg_bytes(
    reg_bytes: &FastMap<u64, u8>,
    offset: u64,
    size: u32,
    big_endian: bool,
) -> u128 {
    let mut val = 0u128;
    for i in 0..size {
        let shift_byte = if big_endian { size - 1 - i } else { i };
        let b = reg_bytes
            .get(&offset.wrapping_add(u64::from(i)))
            .copied()
            .unwrap_or(0);
        val |= u128::from(b) << (shift_byte * 8);
    }
    val
}

pub(crate) fn endian_is_big(endian: Endianness) -> bool {
    endian == Endianness::Big
}

pub(crate) fn is_fully_covered(ranges: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end {
        return true;
    }
    let mut cur = start;
    for &(rs, re) in ranges {
        if rs > cur {
            return false;
        }
        if re > cur {
            cur = re;
            if cur >= end {
                return true;
            }
        }
    }
    cur >= end
}

pub(crate) fn insert_covered(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    ranges.push((start, end));
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges.drain(..) {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    *ranges = merged;
}
