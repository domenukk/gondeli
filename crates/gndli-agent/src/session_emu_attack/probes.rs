//! Live `CodeInjector` probes backing hardware fault-tolerance and timing/speculation modes (`RowhammerModel`, `WeakMemEngine`,
//! `DmaToctouDetector`, `StaleIotlbProbe`, `SpeculationSim`, and `CtTrace`).

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use gndli_core::Address;
use gndli_emu::{CodeInjector, CpuState};
use gndli_sleigh::{DecodedInst, PcodeInst, PcodeOp};
use gndli_system::{
    ChipId, CtTrace, DmaToctouDetector, RowhammerModel, RowhammerPattern, SpecTraceOp,
    SpeculationSim, StaleIotlbProbe, WeakMemEngine,
};

use super::dto::{AttackReportDto, RowhammerFlipDto, StaleIotlbHitDto};
use super::{
    DEFAULT_ROWHAMMER_THRESHOLD, DEFAULT_SPEC_WINDOW, DRAM_ROW_SHIFT, EmuAttackMode,
    MAX_ATTACK_TRACE_OPS, MAX_REPORTED_FLIPS, SysAttackMode,
};

/// Maximum tracked tainted varnodes inside one speculative execution window.
const MAX_SPEC_TAINTED_VNS: usize = 256;

fn is_barrier_mnemonic(mnem: &str) -> bool {
    let lower = mnem.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "mfence"
            | "sfence"
            | "lfence"
            | "dmb"
            | "dsb"
            | "isb"
            | "fence"
            | "fence.i"
            | "csdb"
            | "ssbb"
            | "verw"
    )
}

fn is_tlbi_mnemonic(mnem: &str) -> bool {
    let lower = mnem.trim().to_ascii_lowercase();
    lower.starts_with("tlbi")
        || lower.starts_with("hfence")
        || matches!(lower.as_str(), "invlpg" | "invpcid" | "sfence.vma")
}

#[derive(Debug)]
pub(crate) struct RowhammerState {
    model: RowhammerModel,
    last_row: Option<u64>,
    activations: u64,
    unique_rows: BTreeSet<u64>,
}

impl Default for RowhammerState {
    fn default() -> Self {
        Self {
            model: RowhammerModel::new(RowhammerPattern::DoubleSided, DEFAULT_ROWHAMMER_THRESHOLD),
            last_row: None,
            activations: 0,
            unique_rows: BTreeSet::new(),
        }
    }
}

impl RowhammerState {
    fn record_access(&mut self, addr: u64) {
        let row = addr >> DRAM_ROW_SHIFT;
        if self.last_row == Some(row) {
            return;
        }
        self.last_row = Some(row);
        self.activations = self.activations.saturating_add(1);
        if self.unique_rows.len() < gndli_system::MAX_ROWHAMMER_ROWS {
            let _ins = self.unique_rows.insert(row);
        }
        let _flips = self.model.activate(row, 1);
    }

    fn report(&self) -> AttackReportDto {
        let flips = self.model.flips();
        let shown: Vec<RowhammerFlipDto> = flips
            .iter()
            .take(MAX_REPORTED_FLIPS)
            .map(|f| RowhammerFlipDto {
                victim_row: f.victim_row,
                bit: f.bit,
                ecc: format!("{:?}", f.ecc),
            })
            .collect();
        AttackReportDto::Rowhammer {
            pattern: "double-sided".to_string(),
            threshold: DEFAULT_ROWHAMMER_THRESHOLD,
            row_shift: DRAM_ROW_SHIFT,
            activations: self.activations,
            unique_rows: self.unique_rows.len(),
            flip_count: flips.len(),
            flips: shown,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct WeakMemState {
    engine: WeakMemEngine,
    stores_buffered: u64,
    pending_addrs: BTreeSet<u64>,
    forwarded_loads: u64,
    fences: u64,
    pending_depth: usize,
    max_depth: usize,
}

impl WeakMemState {
    fn record_store(&mut self, addr: u64) {
        if self.pending_depth >= gndli_system::MAX_ATTACK_TRACKED_ENTRIES {
            return;
        }
        let chip = ChipId(0);
        self.stores_buffered = self.stores_buffered.saturating_add(1);
        self.engine.push_store(chip, addr, self.stores_buffered);
        let _ins = self.pending_addrs.insert(addr);
        self.pending_depth = self.pending_depth.saturating_add(1);
        self.max_depth = self.max_depth.max(self.pending_depth);
    }

    fn record_load(&mut self, addr: u64) {
        if self.pending_addrs.contains(&addr) {
            let val = self.engine.load_forwarded(ChipId(0), addr);
            if val != 0 {
                self.forwarded_loads = self.forwarded_loads.saturating_add(1);
            }
        }
    }

    fn record_fence(&mut self) {
        self.engine.fence(ChipId(0));
        self.pending_addrs.clear();
        self.pending_depth = 0;
        self.fences = self.fences.saturating_add(1);
    }

    fn report(&self) -> AttackReportDto {
        AttackReportDto::WeakMem {
            stores_buffered: self.stores_buffered,
            forwarded_loads: self.forwarded_loads,
            fences: self.fences,
            max_buffer_depth: self.max_depth,
            unflushed_stores: self.pending_depth,
        }
    }
}

/// Live DMA double-fetch (TOCTOU) detector state.
///
/// Ordinary single-CPU stores on the primary CPU (`ChipId(0)`) are **never** fed into
/// `record_dma_write`; only genuine external/secondary-chip DMA writes call `record_dma_write`.
#[derive(Debug, Default)]
pub(crate) struct DmaToctouState {
    detector: DmaToctouDetector,
    last_pc: u64,
    cpu_reads: u64,
    dma_writes: u64,
    dma_epoch: std::collections::BTreeMap<u64, u64>,
}

impl DmaToctouState {
    fn set_pc(&mut self, pc: u64) {
        self.last_pc = pc;
    }

    fn record_cpu_read(&mut self, addr: u64) {
        self.cpu_reads = self.cpu_reads.saturating_add(1);
        let observed = self.dma_epoch.get(&addr).copied().unwrap_or(0);
        let _finding = self.detector.record_cpu_read(self.last_pc, addr, observed);
    }

    pub(crate) fn record_external_dma_write(&mut self, addr: u64) {
        self.dma_writes = self.dma_writes.saturating_add(1);
        if self.dma_epoch.len() < gndli_system::MAX_ATTACK_TRACKED_ENTRIES
            || self.dma_epoch.contains_key(&addr)
        {
            let entry = self.dma_epoch.entry(addr).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        self.detector.record_dma_write(addr);
    }

    fn report(&self) -> AttackReportDto {
        let findings: Vec<_> = self
            .detector
            .findings()
            .iter()
            .take(MAX_REPORTED_FLIPS)
            .copied()
            .collect();
        AttackReportDto::DmaToctou {
            cpu_reads: self.cpu_reads,
            dma_writes: self.dma_writes,
            finding_count: self.detector.findings().len(),
            findings,
        }
    }
}

/// Live stale-IOTLB probe state.
///
/// Tracks genuine architectural `TLBI`/`INVLPG`/`SFENCE.VMA` invalidations and real IOMMU/SMMU
/// fill/unmap/DMA events (never treating ordinary CPU stack pushes/pops as IOTLB events).
#[derive(Debug, Default)]
pub(crate) struct StaleIotlbState {
    probe: StaleIotlbProbe,
    fills: u64,
    unmaps: u64,
    tlbis: u64,
    dma_checks: u64,
}

impl StaleIotlbState {
    fn record_tlbi(&mut self) {
        self.tlbis = self.tlbis.saturating_add(1);
        self.probe.record_tlbi(None);
    }

    fn report(&self) -> AttackReportDto {
        let hits: Vec<StaleIotlbHitDto> = self
            .probe
            .hits()
            .iter()
            .take(MAX_REPORTED_FLIPS)
            .map(|&(stream_id, iova_page, stale_pa)| StaleIotlbHitDto {
                stream_id,
                iova_page,
                stale_pa,
            })
            .collect();
        AttackReportDto::StaleIotlb {
            fills: self.fills,
            unmaps: self.unmaps,
            tlbis: self.tlbis,
            dma_checks: self.dma_checks,
            hit_count: self.probe.hits().len(),
            hits,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct VarnodeKey {
    space: u16,
    offset: u64,
}

/// Bounded speculative-execution trace collector with explicit window expiry and register/unique
/// load-to-load address dataflow tracking (preventing false positives on independent loads).
#[derive(Debug, Default)]
pub(crate) struct SpeculationState {
    trace: Vec<SpecTraceOp>,
    window_remaining: usize,
    tainted_vns: BTreeSet<VarnodeKey>,
}

impl SpeculationState {
    fn push(&mut self, op: SpecTraceOp) {
        if self.trace.len() < MAX_ATTACK_TRACE_OPS {
            self.trace.push(op);
        }
    }

    fn clear_window(&mut self) {
        self.window_remaining = 0;
        self.tainted_vns.clear();
    }

    fn enter_window(&mut self) {
        self.window_remaining = DEFAULT_SPEC_WINDOW;
        self.tainted_vns.clear();
    }

    fn tick_window(&mut self) {
        if self.window_remaining > 0 {
            self.window_remaining -= 1;
            if self.window_remaining == 0 {
                self.tainted_vns.clear();
            }
        }
    }

    fn report(&self) -> AttackReportDto {
        let sim = SpeculationSim::new(DEFAULT_SPEC_WINDOW);
        let all = sim.scan(&self.trace);
        let count = all.len();
        let shown = all.into_iter().take(MAX_REPORTED_FLIPS).collect();
        AttackReportDto::Speculation {
            window: DEFAULT_SPEC_WINDOW,
            trace_ops: self.trace.len(),
            finding_count: count,
            findings: shown,
        }
    }
}

/// Shared [`CodeInjector`] collecting live hardware fault and timing observations during `emu_run` or `sys_boot`.
pub(crate) enum EmuAttackProbe {
    Rowhammer(Arc<Mutex<RowhammerState>>),
    WeakMem(Arc<Mutex<WeakMemState>>),
    ConstantTime(Arc<Mutex<CtTrace>>),
    DmaToctou(Arc<Mutex<DmaToctouState>>),
    StaleIotlb(Arc<Mutex<StaleIotlbState>>),
    Speculation(Arc<Mutex<SpeculationState>>),
}

impl EmuAttackProbe {
    pub(crate) fn for_mode(mode: EmuAttackMode) -> Option<Self> {
        match mode {
            EmuAttackMode::Rowhammer => Some(Self::Rowhammer(Arc::new(Mutex::new(
                RowhammerState::default(),
            )))),
            EmuAttackMode::WeakMem => {
                Some(Self::WeakMem(Arc::new(Mutex::new(WeakMemState::default()))))
            }
            EmuAttackMode::ConstantTime | EmuAttackMode::Revizor => {
                Some(Self::ConstantTime(Arc::new(Mutex::new(CtTrace::default()))))
            }
            EmuAttackMode::DmaToctou => Some(Self::DmaToctou(Arc::new(Mutex::new(
                DmaToctouState::default(),
            )))),
            EmuAttackMode::StaleIotlb => Some(Self::StaleIotlb(Arc::new(Mutex::new(
                StaleIotlbState::default(),
            )))),
            EmuAttackMode::Speculation => Some(Self::Speculation(Arc::new(Mutex::new(
                SpeculationState::default(),
            )))),
            EmuAttackMode::Glitch => None,
        }
    }

    pub(crate) fn for_sys_mode(mode: SysAttackMode) -> Option<Self> {
        match mode {
            SysAttackMode::Rowhammer => Self::for_mode(EmuAttackMode::Rowhammer),
            SysAttackMode::WeakMem => Self::for_mode(EmuAttackMode::WeakMem),
            SysAttackMode::DmaToctou => Self::for_mode(EmuAttackMode::DmaToctou),
            SysAttackMode::StaleIotlb => Self::for_mode(EmuAttackMode::StaleIotlb),
            SysAttackMode::Speculation => Self::for_mode(EmuAttackMode::Speculation),
            SysAttackMode::Revizor => Self::for_mode(EmuAttackMode::Revizor),
            SysAttackMode::Glitch => None,
        }
    }

    pub(crate) fn to_injector(&self) -> Box<dyn CodeInjector> {
        match self {
            Self::Rowhammer(st) => Box::new(RowhammerInjector(Arc::clone(st))),
            Self::WeakMem(st) => Box::new(WeakMemInjector(Arc::clone(st))),
            Self::ConstantTime(st) => Box::new(CtTraceInjector(Arc::clone(st))),
            Self::DmaToctou(st) => Box::new(DmaToctouCpuInjector(Arc::clone(st))),
            Self::StaleIotlb(st) => Box::new(StaleIotlbInjector(Arc::clone(st))),
            Self::Speculation(st) => Box::new(SpeculationInjector(Arc::clone(st))),
        }
    }

    /// Secondary-chip DMA writer injector attached onto peer chips (`cid != ChipId(0)`) in
    /// multi-chip `sys_boot` configurations (e.g., `dual_chip_soc`).
    pub(crate) fn to_peer_dma_injector(&self) -> Option<Box<dyn CodeInjector>> {
        match self {
            Self::DmaToctou(st) => Some(Box::new(DmaToctouPeerWriterInjector(Arc::clone(st)))),
            _ => None,
        }
    }

    pub(crate) fn finish_single_run(&self) -> AttackReportDto {
        match self {
            Self::Rowhammer(st) => match st.lock() {
                Ok(g) => g.report(),
                Err(_p) => AttackReportDto::Error {
                    attack: "rowhammer".to_string(),
                    error: "probe lock poisoned".to_string(),
                },
            },
            Self::WeakMem(st) => match st.lock() {
                Ok(g) => g.report(),
                Err(_p) => AttackReportDto::Error {
                    attack: "weakmem".to_string(),
                    error: "probe lock poisoned".to_string(),
                },
            },
            Self::DmaToctou(st) => match st.lock() {
                Ok(g) => g.report(),
                Err(_p) => AttackReportDto::Error {
                    attack: "dma_toctou".to_string(),
                    error: "probe lock poisoned".to_string(),
                },
            },
            Self::StaleIotlb(st) => match st.lock() {
                Ok(g) => g.report(),
                Err(_p) => AttackReportDto::Error {
                    attack: "stale_iotlb".to_string(),
                    error: "probe lock poisoned".to_string(),
                },
            },
            Self::Speculation(st) => match st.lock() {
                Ok(g) => g.report(),
                Err(_p) => AttackReportDto::Error {
                    attack: "speculation".to_string(),
                    error: "probe lock poisoned".to_string(),
                },
            },
            Self::ConstantTime(_) => AttackReportDto::Error {
                attack: "ct".to_string(),
                error: "ct requires paired replay comparison".to_string(),
            },
        }
    }

    pub(crate) fn take_ct_trace(&self) -> Option<CtTrace> {
        match self {
            Self::ConstantTime(st) => match st.lock() {
                Ok(g) => Some(g.clone()),
                Err(_p) => None,
            },
            _ => None,
        }
    }
}

struct RowhammerInjector(Arc<Mutex<RowhammerState>>);
impl CodeInjector for RowhammerInjector {
    fn on_mem_read(&mut self, addr: Address, _size: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.record_access(addr.offset);
        }
    }

    fn on_mem_write(&mut self, addr: Address, _size: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.record_access(addr.offset);
        }
    }
}

struct WeakMemInjector(Arc<Mutex<WeakMemState>>);
impl CodeInjector for WeakMemInjector {
    fn on_insn_start(&mut self, _addr: Address, decoded: &DecodedInst, _cpu: &CpuState) {
        if is_barrier_mnemonic(&decoded.mnemonic)
            && let Ok(mut g) = self.0.lock()
        {
            g.record_fence();
        }
    }

    fn on_mem_read(&mut self, addr: Address, _size: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.record_load(addr.offset);
        }
    }

    fn on_mem_write(&mut self, addr: Address, _size: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.record_store(addr.offset);
        }
    }
}

struct DmaToctouCpuInjector(Arc<Mutex<DmaToctouState>>);
impl CodeInjector for DmaToctouCpuInjector {
    fn on_insn_start(&mut self, addr: Address, _decoded: &DecodedInst, _cpu: &CpuState) {
        if let Ok(mut g) = self.0.lock() {
            g.set_pc(addr.offset);
        }
    }

    fn on_mem_read(&mut self, addr: Address, _size: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.record_cpu_read(addr.offset);
        }
    }
}

struct DmaToctouPeerWriterInjector(Arc<Mutex<DmaToctouState>>);
impl CodeInjector for DmaToctouPeerWriterInjector {
    fn on_mem_write(&mut self, addr: Address, _size: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.record_external_dma_write(addr.offset);
        }
    }
}

struct StaleIotlbInjector(Arc<Mutex<StaleIotlbState>>);
impl CodeInjector for StaleIotlbInjector {
    fn on_insn_start(&mut self, _addr: Address, decoded: &DecodedInst, _cpu: &CpuState) {
        if is_tlbi_mnemonic(&decoded.mnemonic)
            && let Ok(mut g) = self.0.lock()
        {
            g.record_tlbi();
        }
    }
}

struct SpeculationInjector(Arc<Mutex<SpeculationState>>);
impl CodeInjector for SpeculationInjector {
    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, _cpu: &CpuState) {
        if let Ok(mut g) = self.0.lock() {
            if is_barrier_mnemonic(&decoded.mnemonic) {
                g.clear_window();
                g.push(SpecTraceOp::Barrier);
            } else if decoded.ops.iter().any(|op| op.op == PcodeOp::CBranch) {
                // `gndli_emu`'s interpreter returns early on taken `PcodeOp::CBranch` before
                // calling `on_pcode_op`, so record conditional branches once at instruction start.
                g.enter_window();
                g.push(SpecTraceOp::CondBranch { pc: addr.offset });
            }
        }
    }

    fn on_pcode_op(&mut self, addr: Address, inst: &PcodeInst, effective_addr: Option<Address>) {
        if let Ok(mut g) = self.0.lock() {
            match inst.op {
                PcodeOp::CBranch => {}
                PcodeOp::BranchInd | PcodeOp::CallInd | PcodeOp::Return => {
                    g.enter_window();
                    g.push(SpecTraceOp::IndirectOrRet { pc: addr.offset });
                }
                PcodeOp::Store => {
                    if let Some(target) = effective_addr {
                        g.push(SpecTraceOp::Store {
                            pc: addr.offset,
                            addr: target.offset,
                        });
                    }
                    g.tick_window();
                }
                PcodeOp::Load => {
                    let addr_vn = inst.inputs.get(1).map(|vn| VarnodeKey {
                        space: vn.space.0,
                        offset: vn.offset,
                    });
                    let secret_dep = g.window_remaining > 0
                        && addr_vn.is_some_and(|k| g.tainted_vns.contains(&k));
                    g.push(SpecTraceOp::Load {
                        pc: addr.offset,
                        secret_dependent_addr: secret_dep,
                    });
                    if g.window_remaining > 0
                        && let Some(out) = inst.output
                        && g.tainted_vns.len() < MAX_SPEC_TAINTED_VNS
                    {
                        let _ins = g.tainted_vns.insert(VarnodeKey {
                            space: out.space.0,
                            offset: out.offset,
                        });
                    }
                    g.tick_window();
                }
                _ => {
                    if g.window_remaining > 0
                        && let Some(out) = inst.output
                    {
                        let out_key = VarnodeKey {
                            space: out.space.0,
                            offset: out.offset,
                        };
                        let any_input_tainted = inst.inputs.iter().any(|vn| {
                            g.tainted_vns.contains(&VarnodeKey {
                                space: vn.space.0,
                                offset: vn.offset,
                            })
                        });
                        if any_input_tainted {
                            if g.tainted_vns.len() < MAX_SPEC_TAINTED_VNS {
                                let _ins = g.tainted_vns.insert(out_key);
                            }
                        } else {
                            let _rem = g.tainted_vns.remove(&out_key);
                        }
                    }
                    g.tick_window();
                }
            }
        }
    }
}

pub(super) struct CtTraceInjector(pub(super) Arc<Mutex<CtTrace>>);
impl CodeInjector for CtTraceInjector {
    fn on_insn_start(&mut self, addr: Address, _decoded: &DecodedInst, _cpu: &CpuState) {
        if let Ok(mut g) = self.0.lock()
            && g.pcs.len() < MAX_ATTACK_TRACE_OPS
        {
            g.pcs.push(addr.offset);
        }
    }

    fn on_pcode_op(&mut self, _addr: Address, inst: &PcodeInst, effective_addr: Option<Address>) {
        if matches!(inst.op, PcodeOp::Load | PcodeOp::Store)
            && let Some(target) = effective_addr
            && let Ok(mut g) = self.0.lock()
            && g.mem_addrs.len() < MAX_ATTACK_TRACE_OPS
        {
            g.mem_addrs.push(target.offset);
        }
    }
}
