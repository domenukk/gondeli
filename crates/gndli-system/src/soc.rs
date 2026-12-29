//! Full-chip / custom SoC per-core reset, introspection, page-table walk, and sub-100us
//! single-core snapshot fuzzing inside a multi-chip [`Machine`].
//!
//! Strictly `#![forbid(unsafe_code)]`, deterministic (`BTreeMap`), and `wasm32`-clean.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
#[cfg(not(target_family = "wasm"))]
use std::time::Instant;

use gndli_core::{Address, ArchId, MmuMode};
use gndli_emu::{CodeInjector, CpuState, EmuExit};
use gndli_sleigh::{DecodedInst, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::chip::{Chip, ChipSnapshot, FastCoreSnapshot};
use crate::error::{SysError, SysExit};
use crate::fuzz::{
    CmpLogEntry, CmpLogTable, DEFAULT_CMPLOG_CAPACITY, DEFAULT_COVERAGE_MAP_SIZE, EdgeCoverageMap,
    FuzzOutcome, FuzzStats, InputTarget,
};
use crate::machine::Machine;
use crate::mmu::{
    AddressTranslator, ChipTranslator, SoftMmuPhys, TranslateRequest, TranslationPerms,
    TranslationResult,
};
use crate::periph::{IrqRouter, SharedSram};
use crate::time::ChipId;
use crate::trust::{AccessKind, SecurityState};

/// Named register initializer applied during [`Chip::reset_core`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegInit {
    /// Architectural register name (e.g. `"sp"`, `"r0"`, `"x0"`, `"cpsr"`).
    pub name: String,
    /// Value written in little-endian bit representation.
    pub value: u128,
}

/// Configuration controlling single-core reset via [`Chip::reset_core`] / [`Machine::reset_chip`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreResetOptions {
    /// Optional entry PC applied after reset. When `None`, leaves PC at `0` if `clear_registers`
    /// is `true`, or keeps the current PC otherwise.
    pub entry_pc: Option<u64>,
    /// Zero all architectural registers, segment bases, and instruction count (`icount = 0`).
    pub clear_registers: bool,
    /// Reset all peripherals mapped on the target chip's bus. Set `false` when peer chips share
    /// stateful peripherals (`SharedSram`, `IpcMailbox`) that must remain intact.
    pub reset_peripherals: bool,
    /// Flush TLBs and discard compiled JIT blocks on the target chip.
    pub flush_jit: bool,
    /// Optional replacement [`SecurityState`].
    pub reset_security: Option<SecurityState>,
    /// Optional replacement privilege-level override (`Some(Some(1))`, `Some(None)`, or `None`).
    pub reset_priv_level: Option<Option<u8>>,
    /// Explicit register values written after clearing registers and setting `entry_pc`.
    pub init_regs: Vec<RegInit>,
}

impl Default for CoreResetOptions {
    fn default() -> Self {
        Self {
            entry_pc: None,
            clear_registers: true,
            reset_peripherals: true,
            flush_jit: true,
            reset_security: None,
            reset_priv_level: None,
            init_regs: Vec::new(),
        }
    }
}

/// Structured, read-only introspection snapshot of a single [`Chip`] core.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreIntrospection {
    /// Unique chip identifier.
    pub id: ChipId,
    /// Human-readable chip name.
    pub name: String,
    /// Guest architecture.
    pub arch: ArchId,
    /// Current program counter offset.
    pub pc: u64,
    /// Current stack pointer offset, when declared by the ISA.
    pub sp: Option<u64>,
    /// Retired guest instruction count.
    pub icount: u64,
    /// Recorded chip cycle count.
    pub cycles: u64,
    /// Active architectural privilege level (`0` = user, `1` = supervisor, `2` = EL2/HS, `3` = EL3/M).
    pub priv_level: u8,
    /// Active [`SecurityState`].
    pub security: SecurityState,
    /// Active 4-bit [`MmuMode`].
    pub mmu_mode: MmuMode,
    /// Whether virtual-memory translation is currently enabled.
    pub paging_enabled: bool,
    /// Whether the chip is halted.
    pub halted: bool,
    /// Whether the chip is sleeping in `WFI`/`WFE`.
    pub waiting_for_irq: bool,
    /// Total interrupts delivered to this chip.
    pub irq_count: u64,
    /// Most recently delivered IRQ number, if any.
    pub last_delivered_irq: Option<u32>,
    /// Whether honest execution fidelity allows a memory-corruption PoC claim.
    pub fidelity_valid_for_poc: bool,
    /// Whether every mapped peripheral on this chip supports deterministic TTD.
    pub ttd_supported: bool,
    /// Requested architectural registers (ordered deterministically by name).
    pub registers: BTreeMap<String, u128>,
}

/// How [`CoreFuzzDriver`] treats peer chips inside a multi-chip [`Machine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeerStepPolicy {
    /// Freeze all peer chips and step only `config.chip_id`.
    #[default]
    FreezePeers,
    /// Interleave `quantum_insns` steps on peer chips using [`Machine::run_quanta`]-style slices.
    StepPeers {
        /// Maximum instructions executed per peer chip per target slice.
        quantum_insns: u64,
    },
}

/// Configuration for [`CoreFuzzDriver`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreFuzzConfig {
    /// Target chip inside the [`Machine`] to fuzz.
    pub chip_id: ChipId,
    /// Where mutated input bytes are injected before each execution.
    pub target: InputTarget,
    /// Maximum instructions executed on the target chip per input.
    pub max_insns: u64,
    /// Whether peer chips remain frozen or step alongside the target.
    pub peer_policy: PeerStepPolicy,
    /// When `true`, restore the target chip's mapped peripherals after each iteration.
    pub restore_peripherals: bool,
    /// When `true`, restore non-target peer chips via fast dirty-page CoW snapshots after each run.
    pub restore_peer_chips: bool,
    /// Edge-coverage bitmap size (rounded up to a power of two).
    pub map_size: usize,
    /// Bounded CmpLog entry capacity (`0` disables CmpLog recording).
    pub cmplog_capacity: usize,
    /// Attach the coverage/CmpLog [`CodeInjector`]. Set `false` for pure JIT throughput sweeps.
    pub collect_coverage: bool,
}

impl CoreFuzzConfig {
    /// Construct a default frozen-peer configuration with `64 KiB` edge coverage and CmpLog.
    #[must_use]
    pub fn new(chip_id: ChipId, target: InputTarget, max_insns: u64) -> Self {
        Self {
            chip_id,
            target,
            max_insns: max_insns.max(1),
            peer_policy: PeerStepPolicy::FreezePeers,
            restore_peripherals: false,
            restore_peer_chips: false,
            map_size: DEFAULT_COVERAGE_MAP_SIZE,
            cmplog_capacity: DEFAULT_CMPLOG_CAPACITY,
            collect_coverage: true,
        }
    }
}

/// Per-iteration outcome returned by [`CoreFuzzDriver::run_one`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreFuzzRunResult {
    /// Classified execution outcome.
    pub outcome: FuzzOutcome,
    /// Retired instructions on the target chip during this run.
    pub insns_executed: u64,
    /// Non-zero edge slots hit during this run (`0` when coverage collection is disabled).
    pub edges_hit: usize,
    /// Newly discovered edge slots merged into the corpus virgin map.
    pub new_edges: usize,
    /// Number of CmpLog entries recorded during this run.
    pub cmplog_count: usize,
    /// Number of dirty 4 KiB pages rolled back across the target (and restored peers).
    pub dirty_pages_restored: usize,
    /// Total snapshot restoration time in nanoseconds (`0` on `wasm32`).
    pub restore_ns: u64,
}

#[derive(Clone, Debug)]
struct SharedFeedback {
    coverage: EdgeCoverageMap,
    cmplog: CmpLogTable,
    enable_cmplog: bool,
}

struct SharedFuzzInjector(Arc<Mutex<SharedFeedback>>);

impl CodeInjector for SharedFuzzInjector {
    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        if let Ok(mut st) = self.0.lock() {
            st.coverage.on_insn_start(addr, decoded, cpu);
        }
    }

    fn on_edge(&mut self, from: Address, to: Address, is_indirect: bool) {
        if let Ok(mut st) = self.0.lock() {
            st.coverage.on_edge(from, to, is_indirect);
        }
    }

    fn on_cmp(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        if let Ok(mut st) = self.0.lock()
            && st.enable_cmplog
        {
            st.cmplog.record(CmpLogEntry {
                addr: addr.offset,
                op,
                width,
                lhs,
                rhs,
            });
        }
    }
}

/// Snapshot-backed single-core fuzzing driver operating inside a multi-chip [`Machine`].
///
/// Uses `SoftMmu` dirty-page CoW rollback ([`FastCoreSnapshot`]) so restoring the target core
/// (and optional tracked [`SharedSram`] windows or stepped peer chips) stays `O(dirty_pages)`
/// without re-serializing unrelated peer cores or flushing JIT code caches.
pub struct CoreFuzzDriver {
    config: CoreFuzzConfig,
    target_base: FastCoreSnapshot,
    peer_bases: BTreeMap<ChipId, FastCoreSnapshot>,
    tracked_sram: Vec<TrackedSram>,
    feedback: Option<Arc<Mutex<SharedFeedback>>>,
    virgin_map: Vec<u8>,
    stats: FuzzStats,
    last_cmplog: Vec<CmpLogEntry>,
}

struct TrackedSram {
    handle: SharedSram,
    baseline: Vec<u8>,
}

impl core::fmt::Debug for CoreFuzzDriver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CoreFuzzDriver")
            .field("chip_id", &self.config.chip_id)
            .field("peer_policy", &self.config.peer_policy)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl CoreFuzzDriver {
    /// Capture the current state of `config.chip_id` (and optional peers) in `machine` as a
    /// dirty-page CoW baseline and optionally attach coverage/CmpLog instrumentation.
    pub fn from_machine(machine: &mut Machine, config: CoreFuzzConfig) -> Result<Self, SysError> {
        let mut config = config;
        config.max_insns = config.max_insns.max(1);
        let coverage = EdgeCoverageMap::new(config.map_size);
        let virgin_len = coverage.len();
        let feedback = if config.collect_coverage {
            let fb = Arc::new(Mutex::new(SharedFeedback {
                coverage,
                cmplog: CmpLogTable::new(config.cmplog_capacity),
                enable_cmplog: config.cmplog_capacity > 0,
            }));
            let chip = machine
                .chip_mut(config.chip_id)
                .ok_or(SysError::UnknownChip(config.chip_id))?;
            chip.set_code_injector(Some(Box::new(SharedFuzzInjector(Arc::clone(&fb)))));
            Some(fb)
        } else {
            None
        };

        let target_base = {
            let chip = machine
                .chip_mut(config.chip_id)
                .ok_or(SysError::UnknownChip(config.chip_id))?;
            chip.capture_fast_core_snapshot(config.restore_peripherals)?
        };

        let mut peer_bases = BTreeMap::new();
        if config.restore_peer_chips
            || matches!(config.peer_policy, PeerStepPolicy::StepPeers { .. })
        {
            for id in machine.chip_ids() {
                if id == config.chip_id {
                    continue;
                }
                if let Some(peer) = machine.chip_mut(id) {
                    let snap = peer.capture_fast_core_snapshot(config.restore_peripherals)?;
                    let _prev = peer_bases.insert(id, snap);
                }
            }
        }

        Ok(Self {
            config,
            target_base,
            peer_bases,
            tracked_sram: Vec::new(),
            feedback,
            virgin_map: vec![0xffu8; virgin_len],
            stats: FuzzStats::default(),
            last_cmplog: Vec::new(),
        })
    }

    /// Snapshot and track a [`SharedSram`] window for automatic restoration after each run, even
    /// when `restore_peripherals` is `false`.
    pub fn track_shared_sram(&mut self, sram: SharedSram) -> Result<(), SysError> {
        let baseline = sram.read_all()?;
        self.tracked_sram.push(TrackedSram {
            handle: sram,
            baseline,
        });
        Ok(())
    }

    /// Execute one mutated `input` on the target core, collect coverage, and restore dirty state.
    pub fn run_one(
        &mut self,
        machine: &mut Machine,
        input: &[u8],
    ) -> Result<CoreFuzzRunResult, SysError> {
        if let Some(ref fb) = self.feedback
            && let Ok(mut st) = fb.lock()
        {
            st.coverage.reset();
            st.cmplog.clear();
        }
        let chip_id = self.config.chip_id;
        {
            let chip = machine
                .chip_mut(chip_id)
                .ok_or(SysError::UnknownChip(chip_id))?;
            inject_input(chip, &self.config.target, input)?;
        }

        let before = machine
            .chip(chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?
            .emu()
            .icount();

        let exit = match self.config.peer_policy {
            PeerStepPolicy::FreezePeers => {
                let chip = machine
                    .chip_mut(chip_id)
                    .ok_or(SysError::UnknownChip(chip_id))?;
                chip.run_instructions(self.config.max_insns)?
            }
            PeerStepPolicy::StepPeers { quantum_insns } => {
                let slice = quantum_insns.max(1).min(self.config.max_insns);
                let peer_ids: Vec<ChipId> = self.peer_bases.keys().copied().collect();
                let mut spent = 0u64;
                let mut last_exit = SysExit::QuantumLimit;
                while spent < self.config.max_insns {
                    let budget = slice.min(self.config.max_insns - spent);
                    let slice_before = machine.chip(chip_id).map_or(0, |c| c.emu().icount());
                    let ex = machine.step_chip(chip_id, budget)?;
                    let (delta, waiting) = machine.chip(chip_id).map_or((budget, true), |c| {
                        (
                            c.emu().icount().saturating_sub(slice_before),
                            c.is_waiting_for_irq(),
                        )
                    });
                    spent = spent.saturating_add(if waiting {
                        delta.max(budget)
                    } else {
                        delta.max(1)
                    });
                    if !matches!(ex, SysExit::QuantumLimit) {
                        last_exit = ex;
                        break;
                    }
                    for &pid in &peer_ids {
                        let _peer_ex = machine.step_chip(pid, slice)?;
                    }
                }
                last_exit
            }
        };

        let insns = machine
            .chip(chip_id)
            .map_or(0, |c| c.emu().icount().saturating_sub(before));

        let (edges_hit, new_edges, cmplog_count) = match &self.feedback {
            Some(fb) => match fb.lock() {
                Ok(st) => {
                    let hit = st.coverage.non_zero_count();
                    let added = st.coverage.merge_into_virgin(&mut self.virgin_map);
                    self.last_cmplog = st.cmplog.entries().to_vec();
                    (hit, added, self.last_cmplog.len())
                }
                Err(_poisoned) => {
                    return Err(SysError::Fuzz(
                        "core fuzz feedback mutex poisoned".to_string(),
                    ));
                }
            },
            None => {
                self.last_cmplog.clear();
                (0, 0, 0)
            }
        };

        #[cfg(not(target_family = "wasm"))]
        let t0 = Instant::now();
        let mut dirty_pages = {
            let chip = machine
                .chip_mut(chip_id)
                .ok_or(SysError::UnknownChip(chip_id))?;
            chip.restore_fast_core_snapshot(&self.target_base)?
        };
        for (&pid, pbase) in &self.peer_bases {
            if let Some(peer) = machine.chip_mut(pid) {
                dirty_pages = dirty_pages.saturating_add(peer.restore_fast_core_snapshot(pbase)?);
            }
        }
        for sram in &self.tracked_sram {
            let _changed = sram.handle.restore_if_changed(&sram.baseline)?;
        }
        #[cfg(not(target_family = "wasm"))]
        let restore_ns = t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        #[cfg(target_family = "wasm")]
        let restore_ns = 0u64;

        let outcome = classify_sys_exit(exit);
        self.stats.executions = self.stats.executions.saturating_add(1);
        self.stats.total_insns = self.stats.total_insns.saturating_add(insns);
        self.stats.unique_edges = self.stats.unique_edges.saturating_add(new_edges);
        match outcome {
            FuzzOutcome::Crash { .. } => self.stats.crashes += 1,
            FuzzOutcome::Timeout => self.stats.timeouts += 1,
            FuzzOutcome::Sanitizer { .. } => self.stats.sanitizers += 1,
            FuzzOutcome::Unmodeled { .. } => self.stats.unmodeled += 1,
            FuzzOutcome::Ok | FuzzOutcome::Halted => {}
        }
        Ok(CoreFuzzRunResult {
            outcome,
            insns_executed: insns,
            edges_hit,
            new_edges,
            cmplog_count,
            dirty_pages_restored: dirty_pages,
            restore_ns,
        })
    }

    /// Borrow cumulative [`FuzzStats`].
    #[must_use]
    pub const fn stats(&self) -> &FuzzStats {
        &self.stats
    }

    /// Borrow the persistent corpus virgin map (`0xff` = unseen edge).
    #[must_use]
    pub fn virgin_map(&self) -> &[u8] {
        &self.virgin_map
    }

    /// Borrow the most recently captured CmpLog entries.
    #[must_use]
    pub fn last_cmplog(&self) -> &[CmpLogEntry] {
        &self.last_cmplog
    }

    /// Reset the persistent corpus virgin map and `unique_edges` counter.
    pub fn reset_corpus_coverage(&mut self) {
        self.virgin_map.fill(0xff);
        self.stats.unique_edges = 0;
    }
}

impl Chip {
    /// Reset this core's CPU state, TLBs, optional JIT cache, and optional peripherals according
    /// to `opts`, preserving mapped RAM contents and peer chips.
    pub fn reset_core(&mut self, opts: &CoreResetOptions) -> Result<(), SysError> {
        let prev_pc = self.emu.pc().offset;
        let space = self.default_space();
        if opts.reset_peripherals {
            self.bus.reset_all()?;
            if let Some(ref r) = self.io_ports
                && let Ok(mut g) = r.lock()
            {
                g.reset();
            }
        }
        if let Ok(mut pending) = self.sysop_pending.lock() {
            *pending = None;
        }
        self.mmio_capture.capturing.store(false, Ordering::Release);
        self.in_irq = false;
        self.waiting_for_irq = false;
        self.halted = false;
        self.pending_irqs.clear();
        self.last_delivered_irq = None;
        self.irq_count = 0;
        self.irq_return_stack.clear();
        self.cycles = 0;
        self.ignore_watch_once = false;
        self.clear_x86_iret_breakpoints();
        self.x86_iret_watches.clear();
        if let Ok(mut g) = self.extra_sysregs.lock() {
            g.clear();
        }
        self.riscv_timer_cmp.store(u64::MAX, Ordering::Relaxed);
        if opts.clear_registers {
            let fresh = CpuState::new(self.emu.isa_info());
            *self.emu.cpu_mut() = fresh;
            if let Some(ref tr) = self.translator {
                tr.disable_paging();
            }
        } else {
            self.emu.cpu_mut().halted = false;
        }
        if let Some(sec) = opts.reset_security {
            self.security = sec;
        }
        if let Some(lvl) = opts.reset_priv_level {
            self.priv_level_override = lvl.map(|l| l.min(3));
        }
        let target_pc = match opts.entry_pc {
            Some(pc) => pc,
            None if opts.clear_registers => 0,
            None => prev_pc,
        };
        self.emu.set_pc(Address::new(space, target_pc));
        for reg in &opts.init_regs {
            self.emu.set_reg(&reg.name, reg.value)?;
        }
        self.fast_snap_active_epoch = 0;
        let _changed = self.sync_guest_paging_regs()?;
        self.sync_translator()?;
        self.flush_all_tlbs()?;
        if opts.flush_jit {
            self.flush_jit_full()?;
        }
        self.sync_mmu_mode();
        Ok(())
    }

    /// Collect a read-only [`CoreIntrospection`] report for this chip, sampling `reg_names`.
    #[must_use]
    pub fn introspect(&self, reg_names: &[&str]) -> CoreIntrospection {
        let isa = self.emu.isa_info();
        let sp = isa
            .stack_pointer
            .as_deref()
            .and_then(|name| match self.emu.get_reg(name) {
                Ok(v) => Some(v as u64),
                Err(_missing) => None,
            });
        let mut registers = BTreeMap::new();
        for &name in reg_names {
            if let Ok(val) = self.emu.get_reg(name) {
                let _prev = registers.insert(name.to_string(), val);
            }
        }
        let mut rec = self.bus.fidelity().clone();
        rec.merge_emu_tracker(self.emu.fidelity());
        CoreIntrospection {
            id: self.id,
            name: self.name().to_string(),
            arch: isa.arch,
            pc: self.emu.pc().offset,
            sp,
            icount: self.emu.icount(),
            cycles: self.cycles,
            priv_level: self.priv_level(),
            security: self.security,
            mmu_mode: self.mmu_mode(),
            paging_enabled: self.emu.mmu().paging_enabled(),
            halted: self.halted,
            waiting_for_irq: self.waiting_for_irq,
            irq_count: self.irq_count,
            last_delivered_irq: self.last_delivered_irq,
            fidelity_valid_for_poc: rec.report().valid_for_memory_corruption_poc(),
            ttd_supported: self.bus.ttd_supported(),
            registers,
        }
    }

    /// Perform an architectural page-table walk for `(vaddr, kind)` using the attached translator.
    ///
    /// Returns an identity 4 KiB translation when paging is disabled or no translator is attached.
    pub fn walk_page_table(
        &mut self,
        vaddr: u64,
        kind: AccessKind,
    ) -> Result<TranslationResult, SysError> {
        if !self.emu.mmu().paging_enabled() {
            return Ok(TranslationResult {
                paddr: vaddr,
                perms: TranslationPerms::READ
                    | TranslationPerms::WRITE
                    | TranslationPerms::EXEC
                    | TranslationPerms::USER
                    | TranslationPerms::GLOBAL,
                security: self.security,
                page_size: 4096,
                global: true,
            });
        }
        let Some(tr) = self.translator.clone() else {
            return Err(SysError::InvalidConfig(
                "paging enabled without attached translator".to_string(),
            ));
        };
        let req = TranslateRequest {
            vaddr,
            kind,
            priv_level: self.priv_level(),
            security: self.security,
        };
        let space = self.default_space();
        let mut phys = SoftMmuPhys {
            mmu: self.emu.mmu_mut(),
            space,
        };
        let res = match tr {
            ChipTranslator::X86(t) => t
                .inner
                .lock()
                .map_err(|_| SysError::InvalidConfig("x86 translator poisoned".to_string()))?
                .translate(req, &mut phys),
            ChipTranslator::Aarch64(t) => t
                .inner
                .lock()
                .map_err(|_| SysError::InvalidConfig("aarch64 translator poisoned".to_string()))?
                .translate(req, &mut phys),
            ChipTranslator::Riscv(t) => t
                .inner
                .lock()
                .map_err(|_| SysError::InvalidConfig("riscv translator poisoned".to_string()))?
                .translate(req, &mut phys),
            ChipTranslator::Armv7(t) => t
                .inner
                .lock()
                .map_err(|_| SysError::InvalidConfig("armv7 translator poisoned".to_string()))?
                .translate(req, &mut phys),
            ChipTranslator::Armv7Lpae(t) => t
                .inner
                .lock()
                .map_err(|_| SysError::InvalidConfig("armv7-lpae translator poisoned".to_string()))?
                .translate(req, &mut phys),
        };
        res.map_err(|fault| SysError::InvalidConfig(format!("page walk fault: {}", fault.detail)))
    }
}

impl Machine {
    /// Reset a single chip `chip_id` according to `opts` while leaving peer chips, RAM, and
    /// virtual time intact.
    pub fn reset_chip(&mut self, chip_id: ChipId, opts: &CoreResetOptions) -> Result<(), SysError> {
        let chip = self
            .chip_mut(chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        chip.reset_core(opts)
    }

    /// Restore a single chip `chip_id` from `snap` while leaving peer chips and virtual time
    /// untouched.
    pub fn reset_chip_from_snapshot(
        &mut self,
        chip_id: ChipId,
        snap: &ChipSnapshot,
    ) -> Result<(), SysError> {
        let chip = self
            .chip_mut(chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        chip.restore(snap)
    }

    /// Collect a [`CoreIntrospection`] report for `chip_id`.
    pub fn introspect_chip(
        &self,
        chip_id: ChipId,
        reg_names: &[&str],
    ) -> Result<CoreIntrospection, SysError> {
        let chip = self.chip(chip_id).ok_or(SysError::UnknownChip(chip_id))?;
        Ok(chip.introspect(reg_names))
    }

    /// Drain pending, unmasked routes from an [`IrqRouter`] mapped at `router_base` on `chip_id`
    /// and deliver each routed interrupt to its target chip. Returns the number of deliveries.
    pub fn drain_irq_router(
        &mut self,
        chip_id: ChipId,
        router_base: u64,
    ) -> Result<usize, SysError> {
        let targets = {
            let chip = self
                .chip_mut(chip_id)
                .ok_or(SysError::UnknownChip(chip_id))?;
            let Some(router) = chip.bus_mut().device_as_mut::<IrqRouter>(router_base) else {
                return Err(SysError::InvalidConfig(format!(
                    "no IrqRouter mapped at {router_base:#x} on {chip_id}"
                )));
            };
            router.drain_targets()
        };
        let count = targets.len();
        for target in targets {
            self.deliver_irq(target.chip, target.irq)?;
        }
        Ok(count)
    }
}

fn inject_input(chip: &mut Chip, target: &InputTarget, input: &[u8]) -> Result<(), SysError> {
    let space = chip.default_space();
    match target {
        InputTarget::Memory {
            addr,
            max_len,
            len_reg,
            zero_terminate,
        } => {
            let n = input.len().min(*max_len);
            if n > 0 {
                chip.emu_mut()
                    .mmu_mut()
                    .write_bytes(Address::new(space, *addr), &input[..n])
                    .map_err(|f| SysError::Fuzz(f.to_string()))?;
            }
            if *zero_terminate && n < *max_len {
                chip.emu_mut()
                    .mmu_mut()
                    .write_bytes(Address::new(space, addr.saturating_add(n as u64)), &[0])
                    .map_err(|f| SysError::Fuzz(f.to_string()))?;
            }
            if let Some(reg) = len_reg {
                chip.emu_mut().set_reg(reg, n as u128)?;
            }
        }
        InputTarget::Register(name) => {
            let mut raw = [0u8; 16];
            let n = input.len().min(16);
            raw[..n].copy_from_slice(&input[..n]);
            chip.emu_mut().set_reg(name, u128::from_le_bytes(raw))?;
        }
    }
    Ok(())
}

fn classify_sys_exit(exit: SysExit) -> FuzzOutcome {
    match exit {
        SysExit::QuantumLimit | SysExit::Paused => FuzzOutcome::Timeout,
        SysExit::Halted | SysExit::Breakpoint { .. } => FuzzOutcome::Halted,
        SysExit::BusFault { addr, reason, .. } => FuzzOutcome::Crash {
            addr,
            detail: reason,
        },
        SysExit::TrustViolation { addr, reason, .. } => FuzzOutcome::Crash {
            addr,
            detail: format!("trust violation: {reason}"),
        },
        SysExit::IommuFault { iova, reason, .. } => FuzzOutcome::Crash {
            addr: iova,
            detail: reason,
        },
        SysExit::UnmodeledAccess {
            component, addr, ..
        } => FuzzOutcome::Unmodeled {
            detail: format!("unmodeled access `{component}` at {addr:#x}"),
        },
        SysExit::HostTrap { reason, .. } => FuzzOutcome::Crash {
            addr: 0,
            detail: reason,
        },
        SysExit::EmuExit { exit, .. } => match exit {
            EmuExit::SyscallExit(_) => FuzzOutcome::Ok,
            EmuExit::Halted | EmuExit::Breakpoint(_) => FuzzOutcome::Halted,
            EmuExit::StepLimit => FuzzOutcome::Timeout,
            EmuExit::SanitizerTrap { kind, addr, detail } => FuzzOutcome::Sanitizer {
                kind,
                addr: addr.offset,
                detail,
            },
            EmuExit::UnmodeledOp { name, addr, .. } => FuzzOutcome::Unmodeled {
                detail: format!("unmodeled `{name}` at {addr}"),
            },
            EmuExit::MemFault { addr, kind } => FuzzOutcome::Crash {
                addr: addr.offset,
                detail: format!("memory fault ({kind})"),
            },
            EmuExit::DivideByZero { addr } => FuzzOutcome::Crash {
                addr: addr.offset,
                detail: "divide by zero".to_string(),
            },
            EmuExit::DecodeError { addr, msg } => FuzzOutcome::Crash {
                addr: addr.offset,
                detail: format!("decode error: {msg}"),
            },
            EmuExit::HostTrap(msg) => FuzzOutcome::Crash {
                addr: 0,
                detail: msg,
            },
            EmuExit::Watchpoint { addr, is_write } => FuzzOutcome::Crash {
                addr: addr.offset,
                detail: format!("{} watchpoint", if is_write { "write" } else { "read" }),
            },
            EmuExit::SelfModifyingCode { .. } => FuzzOutcome::Ok,
        },
    }
}
