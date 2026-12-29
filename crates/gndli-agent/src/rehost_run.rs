// SPDX-License-Identifier: MIT OR Apache-2.0
//! Session integration and trial-execution helpers for [`crate::rehost`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{ArchId, Endianness};
use gndli_system::{
    ChipId, Machine, MachineSnapshot, MmioStubPolicy, SynthesizedPeripheral, SysExit,
    aarch64_virt_map, arm_virt_map, cortex_m33_map, read_pl011_tx, read_uart16550_tx,
    read_x86_com1_tx, riscv64_virt_map, x86_64_pc_map,
};

use crate::error::AgentError;
use crate::rehost::{
    PollingLoopDetector, REHOST_PROFILE_VERSION, RehostAgent, RehostBoardRequest, RehostConfig,
    RehostProfile, RehostRegisterModel, TrialResult,
};
use crate::session::ProjectSession;
use crate::session_emu::SysBootRequest;
use crate::session_sys::{build_board_machine, collect_board_uart, load_board_images};

impl ProjectSession {
    /// Build a full-system board machine and execute autonomous [`RehostAgent`] discovery.
    pub fn rehost_board(
        &self,
        req: &RehostBoardRequest,
    ) -> Result<crate::rehost::RehostReport, AgentError> {
        let mut inner = self.lock()?;
        let (mut machine, default_load, is_dual) =
            build_board_machine(&mut inner, &req.board, false)?;
        let image = if !req.image.is_empty() {
            req.image.clone()
        } else if let Some(ref raw) = inner.raw_image_bytes {
            raw.clone()
        } else {
            Vec::new()
        };
        let boot_req = SysBootRequest {
            board: req.board.clone(),
            image,
            coproc_image: None,
            load_addr: req.load_addr,
            entry: req.entry,
            quanta: 1,
            use_jit: false,
            plugins: Vec::new(),
            attack: None,
            ..SysBootRequest::default()
        };
        load_board_images(&mut machine, &boot_req, default_load, is_dual)?;
        let mut cfg = req.config.clone();
        cfg.board = Some(req.board.clone());
        if cfg.uart_base.is_none() {
            cfg.uart_base = default_uart_for_board(&req.board);
        }
        let load_addr = req.load_addr.unwrap_or(default_load);
        let board_name = req.board.clone();
        let report = RehostAgent::run_with_uart(&mut machine, load_addr, &cfg, |m| {
            collect_board_uart(m, &board_name).0
        })?;
        inner.machine = Some(machine);
        inner.machine_board = Some(req.board.clone());
        Ok(report)
    }
}

pub(crate) fn default_uart_for_board(board: &str) -> Option<u64> {
    match board {
        "aarch64_virt" | "dual_chip_soc" => Some(aarch64_virt_map::UART_BASE),
        "arm_virt" => Some(arm_virt_map::UART_BASE),
        "riscv64_virt" => Some(riscv64_virt_map::UART_BASE),
        "cortex_m33_tz" => Some(cortex_m33_map::UART_BASE),
        "x86_64_pc" => Some(x86_64_pc_map::UART_BASE),
        _ => None,
    }
}

pub(crate) fn extract_default_uart(
    machine: &Machine,
    chip_id: ChipId,
    board: Option<&str>,
    uart_base: Option<u64>,
) -> String {
    if let Some(base) = uart_base {
        if let Some(tx) = read_pl011_tx(machine, chip_id, base) {
            return tx;
        }
        if let Some(tx) = read_uart16550_tx(machine, chip_id, base) {
            return tx;
        }
    }
    if let Some(b) = board {
        let (tx, _) = collect_board_uart(machine, b);
        if !tx.is_empty() {
            return tx;
        }
    }
    if let Some(tx) = read_x86_com1_tx(machine, chip_id) {
        return tx;
    }
    String::new()
}

pub(crate) fn align_down(addr: u64, align: u64) -> u64 {
    if align <= 1 || !align.is_power_of_two() {
        addr
    } else {
        addr & !(align - 1)
    }
}

pub(crate) fn overlaps_non_synth_peripheral(
    machine: &Machine,
    chip_id: ChipId,
    base: u64,
    size: u64,
    mounted_bases: &BTreeSet<u64>,
) -> bool {
    let Some(chip) = machine.chip(chip_id) else {
        return false;
    };
    let end = base.saturating_add(size);
    chip.bus().mappings_info().iter().any(|m| {
        !mounted_bases.contains(&m.base) && m.base < end && m.base.saturating_add(m.size) > base
    })
}

pub(crate) struct TrialSpec<'a> {
    pub(crate) chip_id: ChipId,
    pub(crate) steps_per_round: u64,
    pub(crate) step_burst: u64,
    pub(crate) config: &'a RehostConfig,
}

pub(crate) fn execute_trial<F>(
    machine: &mut Machine,
    base_snap: &MachineSnapshot,
    models: &BTreeMap<u64, RehostRegisterModel>,
    mounted_bases: &mut BTreeSet<u64>,
    spec: &TrialSpec<'_>,
    read_uart: &mut F,
) -> Result<TrialResult, AgentError>
where
    F: FnMut(&Machine) -> String,
{
    let TrialSpec {
        chip_id,
        steps_per_round,
        step_burst,
        config,
    } = *spec;
    // Unmap previously mounted synthesized peripherals so `Machine::restore` sees the exact
    // baseline bus layout that `base_snap` captured.
    if let Some(chip) = machine.chip_mut(chip_id) {
        for &base in mounted_bases.iter() {
            let _removed = chip.unmap_peripheral(base)?;
        }
    }
    mounted_bases.clear();
    machine.restore(base_snap)?;

    {
        let chip = machine
            .chip_mut(chip_id)
            .ok_or_else(|| AgentError::NotFound {
                kind: "chip",
                id: chip_id.to_string(),
            })?;
        chip.set_mmio_stub_policy(MmioStubPolicy::Trap);
        chip.clear_unmapped_mmio_events();
        for reg in models.values() {
            chip.attach_synthesized_mmio(reg.name.clone(), reg.base, reg.size, reg.model.clone())?;
            let _ins = mounted_bases.insert(reg.base);
        }
    }

    let mut seen_pcs: BTreeSet<u64> = BTreeSet::new();
    let mut detector = PollingLoopDetector::new(config.poll_threshold, config.max_loop_pcs);
    let mut prev_reads = snapshot_reg_reads(machine, chip_id, models);
    let mut stall_deltas: BTreeMap<u64, u64> = BTreeMap::new();
    let mut read_order: Vec<u64> = Vec::new();
    let mut seen_read_order: BTreeSet<u64> = BTreeSet::new();
    let mut executed = 0u64;
    let mut last_exit = SysExit::QuantumLimit;
    let mut polled_loop = false;

    while executed < steps_per_round {
        if let Some(chip) = machine.chip(chip_id) {
            let _ins = seen_pcs.insert(chip.emu().pc().offset);
        }
        let chunk = step_burst.min(steps_per_round - executed);
        let exit = machine.step_chip(chip_id, chunk)?;
        executed = executed.saturating_add(chunk);
        last_exit = exit.clone();

        let pc_after = machine.chip(chip_id).map_or(0, |c| c.emu().pc().offset);
        let _ins = seen_pcs.insert(pc_after);

        let cur_reads = snapshot_reg_reads(machine, chip_id, models);
        for (&base, &cnt) in &cur_reads {
            let prev = prev_reads.get(&base).copied().unwrap_or(0);
            if cnt > prev {
                if seen_read_order.insert(base) {
                    read_order.push(base);
                }
                if detector.stagnant_steps() > 0 {
                    let delta = cnt - prev;
                    *stall_deltas.entry(base).or_insert(0) += delta;
                }
            }
        }
        prev_reads = cur_reads;

        let uart_len = read_uart(machine).len();
        if detector.observe(pc_after, seen_pcs.len(), uart_len) {
            // Re-scan one burst's deltas into stall_deltas if it fired on the first stagnant edge.
            if stall_deltas.is_empty() {
                for (&base, &cnt) in &prev_reads {
                    if cnt >= 2 {
                        let _p = stall_deltas.insert(base, cnt);
                    }
                }
            }
            polled_loop = true;
            break;
        }
        if detector.stagnant_steps() == 0 {
            stall_deltas.clear();
        }

        if let Some(ref needle) = config.target_output
            && !needle.is_empty()
            && read_uart(machine).contains(needle.as_str())
        {
            break;
        }

        match exit {
            SysExit::QuantumLimit => {}
            SysExit::Halted
            | SysExit::Paused
            | SysExit::Breakpoint { .. }
            | SysExit::BusFault { .. }
            | SysExit::UnmodeledAccess { .. }
            | SysExit::TrustViolation { .. }
            | SysExit::IommuFault { .. }
            | SysExit::EmuExit { .. }
            | SysExit::HostTrap { .. } => break,
        }
    }

    let uart = read_uart(machine);
    let reached_target = config
        .target_output
        .as_deref()
        .filter(|s| !s.is_empty())
        .is_some_and(|needle| uart.contains(needle));

    let unmapped = if matches!(
        last_exit,
        SysExit::BusFault { .. } | SysExit::UnmodeledAccess { .. }
    ) {
        machine.last_unmapped_mmio(chip_id).copied()
    } else {
        None
    };
    let reg_reads = snapshot_reg_reads(machine, chip_id, models);
    let reg_writes = snapshot_reg_writes(machine, chip_id, models);

    Ok(TrialResult {
        exit: last_exit,
        unique_pcs: seen_pcs.len(),
        uart,
        reached_target,
        polled_loop,
        unmapped,
        reg_reads,
        reg_writes,
        stall_read_deltas: stall_deltas,
        read_order,
    })
}

fn snapshot_reg_reads(
    machine: &Machine,
    chip_id: ChipId,
    models: &BTreeMap<u64, RehostRegisterModel>,
) -> BTreeMap<u64, u64> {
    let mut out = BTreeMap::new();
    let Some(chip) = machine.chip(chip_id) else {
        return out;
    };
    for &base in models.keys() {
        let reads = chip
            .bus()
            .device_as::<SynthesizedPeripheral>(base)
            .map_or(0, SynthesizedPeripheral::total_reads);
        let _prev = out.insert(base, reads);
    }
    out
}

fn snapshot_reg_writes(
    machine: &Machine,
    chip_id: ChipId,
    models: &BTreeMap<u64, RehostRegisterModel>,
) -> BTreeMap<u64, u64> {
    let mut out = BTreeMap::new();
    let Some(chip) = machine.chip(chip_id) else {
        return out;
    };
    for &base in models.keys() {
        let writes = chip
            .bus()
            .device_as::<SynthesizedPeripheral>(base)
            .map_or(0, SynthesizedPeripheral::total_writes);
        let _prev = out.insert(base, writes);
    }
    out
}

pub(crate) fn sync_register_counts(
    models: &mut BTreeMap<u64, RehostRegisterModel>,
    trial: &TrialResult,
) {
    for (base, entry) in models.iter_mut() {
        entry.reads = trial.reg_reads.get(base).copied().unwrap_or(entry.reads);
        entry.writes = trial.reg_writes.get(base).copied().unwrap_or(entry.writes);
    }
}

pub(crate) fn rank_refinement_targets(
    models: &BTreeMap<u64, RehostRegisterModel>,
    trial: &TrialResult,
    refined: &BTreeSet<u64>,
) -> Vec<(u64, bool)> {
    let mut out: Vec<(u64, bool)> = Vec::new();
    let mut seen: BTreeSet<u64> = BTreeSet::new();

    if trial.polled_loop || !trial.stall_read_deltas.is_empty() {
        let mut polled: Vec<(u64, u64)> = trial
            .stall_read_deltas
            .iter()
            .filter(|(addr, delta)| **delta > 0 && !refined.contains(*addr))
            .map(|(&a, &d)| (a, d))
            .collect();
        polled.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        for (addr, _) in polled {
            if seen.insert(addr) {
                out.push((addr, true));
            }
        }
    }

    // Next consider the most recently read un-refined registers (e.g. a data register read
    // just before an early exit or halt).
    for &addr in trial.read_order.iter().rev() {
        if !refined.contains(&addr)
            && trial.reg_reads.get(&addr).copied().unwrap_or(0) > 0
            && seen.insert(addr)
        {
            let is_poll = trial.reg_reads.get(&addr).copied().unwrap_or(0) >= 4;
            out.push((addr, is_poll));
        }
    }

    // Finally any remaining read-capable register not yet refined.
    for &addr in models.keys() {
        if !refined.contains(&addr)
            && trial.reg_reads.get(&addr).copied().unwrap_or(0) > 0
            && seen.insert(addr)
        {
            out.push((addr, false));
        }
    }
    out
}

/// Construct an empty [`RehostProfile`] for `(arch, endian, load_addr, entry)`.
#[must_use]
pub fn empty_profile(
    arch: ArchId,
    endian: Endianness,
    load_addr: u64,
    entry: u64,
) -> RehostProfile {
    RehostProfile {
        version: REHOST_PROFILE_VERSION,
        board: None,
        arch: arch.to_string(),
        endian: endian.to_string(),
        entry,
        load_addr,
        uart_base: None,
        registers: BTreeMap::new(),
    }
}
