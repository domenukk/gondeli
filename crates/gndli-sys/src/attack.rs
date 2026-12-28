//! Clean-room deterministic microarchitectural & hardware attack simulator (`G19`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic, and bounded:
//! - [`RowhammerModel`] (`SingleSided`, `DoubleSided`, `HalfDouble`, `Blacksmith`, `Drama`)
//! - [`HsiaoEcc72`] `(72, 64)` SEC-DED ECC encoder/decoder
//! - [`SnapshotGlitchSweep`] using [`Machine::snapshot`]/[`Machine::restore`]
//! - [`SpeculationSim`] (`SpectreV1`, `SpectreV2`, `SpectreV4`, `Bhi`, `GhostRace`, `Lvi`,
//!   `Mds`, `Sls`, `Dmp`, `TikTag`)
//! - [`DmaToctouDetector`], [`WeakMemEngine`], [`StaleIotlbProbe`]
//! - [`CtVerify`] constant-time trace checker & [`RevizorMrt`] contract-trace relational diff

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use gndli_core::{FastMap, FastSet};
use serde::{Deserialize, Serialize};

use crate::error::SysError;
use crate::machine::Machine;
use crate::time::ChipId;

/// Deterministic 64-column Hsiao `(72, 64)` SEC-DED parity-check matrix generator.
///
/// Every column is an 8-bit vector with odd Hamming weight (`3` for the first 56 columns,
/// `5` for the remaining 8), ensuring all 64 columns are pairwise distinct and have weight `>= 3`
/// (single-error correcting, double-error detecting).
const fn build_hsiao_columns() -> [u8; 64] {
    let mut cols = [0u8; 64];
    let mut idx = 0usize;
    let mut w = 3u32;
    while idx < 64 && w <= 7 {
        let mut v = 1u16;
        while v < 256 && idx < 64 {
            if v.count_ones() == w {
                cols[idx] = v as u8;
                idx += 1;
            }
            v += 1;
        }
        w += 2;
    }
    cols
}

const HSIAO_COLS: [u8; 64] = build_hsiao_columns();

/// Result of decoding a 72-bit `(data, check_byte)` Hsiao SEC-DED codeword.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EccResult {
    /// Zero syndrome: codeword is error-free.
    Clean(u64),
    /// Single-bit error detected and corrected (`bit_index` `0..64` = data, `64..72` = check).
    CorrectedSingle {
        /// Corrected 64-bit data word.
        data: u64,
        /// Flipped bit position (`0..72`).
        bit_index: u8,
        /// Non-zero 8-bit syndrome.
        syndrome: u8,
    },
    /// Double-bit (or even-weight multi-bit) uncorrectable error detected.
    Uncorrectable {
        /// Non-zero even-weight syndrome.
        syndrome: u8,
    },
    /// Unmapped odd-weight multi-bit syndrome (3+ bit error outside single-bit code).
    Miscorrectable {
        /// Non-zero odd-weight syndrome not matching any single column.
        syndrome: u8,
    },
}

/// Clean-room Hsiao `(72, 64)` SEC-DED ECC codec.
pub struct HsiaoEcc72;

impl HsiaoEcc72 {
    /// Compute the 8-bit check byte for 64-bit `data`.
    #[must_use]
    pub const fn encode(data: u64) -> u8 {
        let mut check = 0u8;
        let mut i = 0usize;
        while i < 64 {
            if ((data >> i) & 1) != 0 {
                check ^= HSIAO_COLS[i];
            }
            i += 1;
        }
        check
    }

    /// Decode `(data, check)` and classify/correct single-bit errors.
    #[must_use]
    pub const fn decode(data: u64, check: u8) -> EccResult {
        let syn = Self::encode(data) ^ check;
        if syn == 0 {
            return EccResult::Clean(data);
        }
        if syn.count_ones() == 1 {
            let bit = 64 + syn.trailing_zeros() as u8;
            return EccResult::CorrectedSingle {
                data,
                bit_index: bit,
                syndrome: syn,
            };
        }
        if syn.count_ones().is_multiple_of(2) {
            return EccResult::Uncorrectable { syndrome: syn };
        }
        let mut i = 0usize;
        while i < 64 {
            if HSIAO_COLS[i] == syn {
                return EccResult::CorrectedSingle {
                    data: data ^ (1u64 << i),
                    bit_index: i as u8,
                    syndrome: syn,
                };
            }
            i += 1;
        }
        EccResult::Miscorrectable { syndrome: syn }
    }
}

/// Rowhammer hammering pattern family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RowhammerPattern {
    /// Single aggressor row adjacent to victim (`+-1`).
    SingleSided,
    /// Two aggressor rows bracketing victim (`-1` and `+1`).
    DoubleSided,
    /// Distance-2 aggressor coupling (`+-2`).
    HalfDouble,
    /// Non-uniform frequency-modulated many-sided pattern.
    Blacksmith,
    /// Bank-conflict row-buffer timing probe.
    Drama,
}

/// Simulated Rowhammer bit-flip event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowhammerFlip {
    /// Victim DRAM row index.
    pub victim_row: u64,
    /// Flipped bit position (`0..64`).
    pub bit: u8,
    /// ECC outcome after applying the flip to a protected word.
    pub ecc: EccResult,
}

/// Maximum tracked victim rows in [`RowhammerModel`] disturbance counters.
pub const MAX_ROWHAMMER_ROWS: usize = 65_536;

/// Maximum tracked internal map/set/buffer entries in [`DmaToctouDetector`], [`WeakMemEngine`],
/// and [`StaleIotlbProbe`].
pub const MAX_ATTACK_TRACKED_ENTRIES: usize = 65_536;

/// Deterministic DRAM Rowhammer disturbance & ECCploit timing probe model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowhammerModel {
    /// Pattern family being simulated.
    pub pattern: RowhammerPattern,
    /// Threshold of effective disturbance counts triggering a victim flip.
    pub threshold: u64,
    counts: BTreeMap<u64, u64>,
    flips: Vec<RowhammerFlip>,
}

impl RowhammerModel {
    /// Create a Rowhammer model with `pattern` and `threshold` (clamped to `>= 1`).
    #[must_use]
    pub fn new(pattern: RowhammerPattern, threshold: u64) -> Self {
        Self {
            pattern,
            threshold: threshold.max(1),
            counts: BTreeMap::new(),
            flips: Vec::new(),
        }
    }

    /// Record `activations` of `aggressor_row` and return any newly flipped victim row.
    pub fn activate(&mut self, aggressor_row: u64, activations: u64) -> Vec<RowhammerFlip> {
        let mut out = Vec::new();
        let deltas: &[(i64, u64)] = match self.pattern {
            RowhammerPattern::SingleSided => &[(-1, 1), (1, 1)],
            RowhammerPattern::DoubleSided => &[(-1, 2), (1, 2)],
            RowhammerPattern::HalfDouble => &[(-2, 1), (-1, 1), (1, 1), (2, 1)],
            RowhammerPattern::Blacksmith => &[(-1, 2), (1, 2), (-3, 1), (3, 1)],
            RowhammerPattern::Drama => &[(-1, 1), (1, 1)],
        };
        for &(delta, weight) in deltas {
            let Ok(victim) = u64::try_from((aggressor_row as i128) + i128::from(delta)) else {
                continue;
            };
            if self.counts.len() >= MAX_ROWHAMMER_ROWS && !self.counts.contains_key(&victim) {
                continue;
            }
            let entry = self.counts.entry(victim).or_insert(0);
            *entry = entry.saturating_add(activations.saturating_mul(weight));
            if *entry >= self.threshold {
                *entry -= self.threshold;
                let bit = ((victim.wrapping_mul(17)) & 63) as u8;
                let base_word = 0u64;
                let check = HsiaoEcc72::encode(base_word);
                let ecc = HsiaoEcc72::decode(base_word ^ (1u64 << bit), check);
                let flip = RowhammerFlip {
                    victim_row: victim,
                    bit,
                    ecc,
                };
                if self.flips.len() < 4096 {
                    self.flips.push(flip);
                }
                out.push(flip);
            }
        }
        out
    }

    /// Borrow all recorded bit flips.
    #[must_use]
    pub fn flips(&self) -> &[RowhammerFlip] {
        &self.flips
    }
}

/// Fault-injection primitive used by [`SnapshotGlitchSweep`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlitchKind {
    /// Advance PC forward by `insn_len` bytes, skipping one instruction.
    InstructionSkip {
        /// Byte width of the skipped instruction.
        insn_len: u64,
    },
    /// XOR `mask` into a named guest register.
    BitFlipReg {
        /// Register name.
        reg: String,
        /// Bitmask to XOR.
        mask: u64,
    },
}

/// Recorded successful fault-injection point.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlitchHit {
    /// Target chip.
    pub chip: ChipId,
    /// Instruction offset from the initial snapshot where the glitch was injected.
    pub step_offset: u64,
    /// Injected fault primitive.
    pub kind: GlitchKind,
    /// Program counter at injection.
    pub pc: u64,
}

/// Deterministic snapshot-backed glitch / DVFS fault-injection sweep.
pub struct SnapshotGlitchSweep;

impl SnapshotGlitchSweep {
    /// Sweep `steps` starting from `machine`'s current state, injecting each fault in `faults`,
    /// running `tail_insns` instructions, evaluating `is_success`, and restoring the baseline
    /// [`crate::MachineSnapshot`] after every trial.
    pub fn run<F>(
        machine: &mut Machine,
        chip_id: ChipId,
        max_steps: u64,
        tail_insns: u64,
        faults: &[GlitchKind],
        mut is_success: F,
    ) -> Result<Vec<GlitchHit>, SysError>
    where
        F: FnMut(&Machine) -> bool,
    {
        let base_snap = machine.snapshot()?;
        let res = (|| -> Result<Vec<GlitchHit>, SysError> {
            let mut hits = Vec::new();
            for step in 0..max_steps {
                for kind in faults {
                    machine.restore(&base_snap)?;
                    if step > 0 {
                        let _pre = machine.step_chip(chip_id, step)?;
                    }
                    let Some(chip) = machine.chip_mut(chip_id) else {
                        return Err(SysError::UnknownChip(chip_id));
                    };
                    let pc = chip.emu().pc();
                    match kind {
                        GlitchKind::InstructionSkip { insn_len } => {
                            chip.emu_mut().set_pc(gndli_core::Address::new(
                                pc.space,
                                pc.offset.wrapping_add(*insn_len),
                            ));
                        }
                        GlitchKind::BitFlipReg { reg, mask } => {
                            if let Ok(cur) = chip.emu().get_reg(reg) {
                                let _w = chip.emu_mut().set_reg(reg, cur ^ u128::from(*mask));
                            }
                        }
                    }
                    let _post = machine.step_chip(chip_id, tail_insns)?;
                    if is_success(machine) {
                        hits.push(GlitchHit {
                            chip: chip_id,
                            step_offset: step,
                            kind: kind.clone(),
                            pc: pc.offset,
                        });
                    }
                }
            }
            Ok(hits)
        })();
        let restore_res = machine.restore(&base_snap);
        let hits = res?;
        restore_res?;
        Ok(hits)
    }
}

/// Transient-execution gadget class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransientKind {
    /// Bounds-check bypass (Spectre v1).
    SpectreV1,
    /// Branch target injection (Spectre v2).
    SpectreV2,
    /// Speculative store bypass (Spectre v4 / SSB).
    SpectreV4,
    /// Branch history injection.
    Bhi,
    /// Speculative concurrent race window bypassing a lock check (GhostRace).
    GhostRace,
    /// Load value injection.
    Lvi,
    /// Microarchitectural data sampling (MDS).
    Mds,
    /// Straight-line speculation past unconditional branch/ret.
    Sls,
    /// Data memory-dependent prefetcher (DMP).
    Dmp,
    /// Speculative memory-tag (MTE) oracle leakage (TikTag).
    TikTag,
}

impl TransientKind {
    /// Return all modeled transient-execution channel variants in canonical order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        &[
            Self::SpectreV1,
            Self::SpectreV2,
            Self::SpectreV4,
            Self::Bhi,
            Self::GhostRace,
            Self::Lvi,
            Self::Mds,
            Self::Sls,
            Self::Dmp,
            Self::TikTag,
        ]
    }

    /// Return a stable lowercase identifier for this transient-execution channel.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SpectreV1 => "spectre_v1",
            Self::SpectreV2 => "spectre_v2",
            Self::SpectreV4 => "spectre_v4",
            Self::Bhi => "bhi",
            Self::GhostRace => "ghostrace",
            Self::Lvi => "lvi",
            Self::Mds => "mds",
            Self::Sls => "sls",
            Self::Dmp => "dmp",
            Self::TikTag => "tiktag",
        }
    }
}

/// Abstract trace event fed into [`SpeculationSim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpecTraceOp {
    /// Conditional branch (starts speculative window of `window` ops).
    CondBranch {
        /// Branch PC.
        pc: u64,
    },
    /// Speculation barrier (`LFENCE` / `CSDB` / `ISB` / `SSBB` / `FENCE` / `VERW`).
    Barrier,
    /// Memory load tagged with whether its address depends on secret/speculative data.
    Load {
        /// Load PC.
        pc: u64,
        /// `true` if the load address depends on an untrusted/secret operand.
        secret_dependent_addr: bool,
    },
    /// Indirect jump or return (starts a `SpectreV2` speculative window).
    IndirectOrRet {
        /// Jump/return PC.
        pc: u64,
    },
    /// Store tracked for unbarriered speculative store bypass (`SpectreV4`).
    Store {
        /// Store PC.
        pc: u64,
        /// Target address.
        addr: u64,
    },
    /// Load overlapping a prior unbarriered store that may read a stale secret (`SpectreV4`).
    BypassableLoad {
        /// Load PC.
        pc: u64,
        /// Target address compared against pending unbarriered stores.
        addr: u64,
        /// `true` if the bypassed older value is secret-bearing.
        stale_secret: bool,
    },
    /// Indirect branch whose predictor may be steered by attacker-controlled branch history (`Bhi`).
    IndirectBranchBhi {
        /// Branch PC.
        pc: u64,
        /// `true` when branch history is attacker-controlled.
        attacker_history: bool,
    },
    /// Speculative lock acquisition/check susceptible to transient concurrent races (`GhostRace`).
    SpecLockAcquire {
        /// Lock-check PC.
        pc: u64,
        /// Logical lock identifier.
        lock_id: u64,
    },
    /// Unconditional return or branch susceptible to straight-line speculation (`Sls`).
    UncondRetSls {
        /// Return/branch PC.
        pc: u64,
    },
    /// Faulting or microcode-assisted load susceptible to `Mds` and/or `Lvi`.
    FaultingLoad {
        /// Faulting load PC.
        pc: u64,
        /// `true` if stale microarchitectural buffer data may be sampled (`Mds`).
        mds_secret: bool,
        /// `true` if attacker-controlled value injection may populate the result (`Lvi`).
        lvi_injected: bool,
    },
    /// Load fetching a pointer-like secret dereferenced by a data memory-dependent prefetcher (`Dmp`).
    PointerLikeLoad {
        /// Load PC.
        pc: u64,
        /// `true` when the loaded secret value looks like a valid pointer.
        secret_ptr: bool,
    },
    /// Speculative tagged (MTE) load whose transient execution leaks tag match status (`TikTag`).
    TaggedLoad {
        /// Load PC.
        pc: u64,
        /// `true` if the allocation tag matches the pointer tag.
        tag_match: bool,
        /// `true` if the load participates in a tag-probing speculative gadget.
        probe_secret_tag: bool,
    },
}

/// Reported transient-execution leakage finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransientFinding {
    /// Gadget family.
    pub kind: TransientKind,
    /// Triggering branch/jump/store/fault PC.
    pub trigger_pc: u64,
    /// Secret-dependent transmitting load PC.
    pub leak_pc: u64,
}

#[derive(Clone, Copy)]
struct SpecWindow {
    kind: TransientKind,
    trigger_pc: u64,
    remaining: usize,
}

#[derive(Clone, Copy)]
struct PendingStore {
    pc: u64,
    addr: u64,
    age: usize,
}

/// Bounded speculative-window trace scanner covering Spectre v1/v2/v4, BHI, GhostRace,
/// LVI, MDS, SLS, DMP, and TikTag channels.
pub struct SpeculationSim {
    window: usize,
}

impl SpeculationSim {
    /// Create a scanner with speculation depth `window` operations (`0` disables all findings).
    #[must_use]
    pub const fn new(window: usize) -> Self {
        Self { window }
    }

    /// Return the configured speculation window depth.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }

    /// Scan `trace` for unbarriered transient-execution leakage channels.
    #[must_use]
    pub fn scan(&self, trace: &[SpecTraceOp]) -> Vec<TransientFinding> {
        let mut findings = Vec::new();
        if self.window == 0 {
            return findings;
        }
        let mut active: Option<SpecWindow> = None;
        let mut pending_stores: Vec<PendingStore> = Vec::new();
        for &op in trace {
            let mut opened_window = false;
            match op {
                SpecTraceOp::CondBranch { pc } => {
                    active = Some(SpecWindow {
                        kind: TransientKind::SpectreV1,
                        trigger_pc: pc,
                        remaining: self.window,
                    });
                    opened_window = true;
                }
                SpecTraceOp::IndirectOrRet { pc } => {
                    active = Some(SpecWindow {
                        kind: TransientKind::SpectreV2,
                        trigger_pc: pc,
                        remaining: self.window,
                    });
                    opened_window = true;
                }
                SpecTraceOp::IndirectBranchBhi {
                    pc,
                    attacker_history,
                } => {
                    if attacker_history {
                        active = Some(SpecWindow {
                            kind: TransientKind::Bhi,
                            trigger_pc: pc,
                            remaining: self.window,
                        });
                        opened_window = true;
                    }
                }
                SpecTraceOp::SpecLockAcquire { pc, lock_id: _ } => {
                    active = Some(SpecWindow {
                        kind: TransientKind::GhostRace,
                        trigger_pc: pc,
                        remaining: self.window,
                    });
                    opened_window = true;
                }
                SpecTraceOp::UncondRetSls { pc } => {
                    active = Some(SpecWindow {
                        kind: TransientKind::Sls,
                        trigger_pc: pc,
                        remaining: self.window,
                    });
                    opened_window = true;
                }
                SpecTraceOp::FaultingLoad {
                    pc,
                    mds_secret,
                    lvi_injected,
                } => {
                    let kind = if lvi_injected {
                        Some(TransientKind::Lvi)
                    } else if mds_secret {
                        Some(TransientKind::Mds)
                    } else {
                        None
                    };
                    if let Some(k) = kind {
                        active = Some(SpecWindow {
                            kind: k,
                            trigger_pc: pc,
                            remaining: self.window,
                        });
                        opened_window = true;
                    }
                }
                SpecTraceOp::Barrier => {
                    active = None;
                    pending_stores.clear();
                    continue;
                }
                SpecTraceOp::Store { pc, addr } => {
                    if pending_stores.len() >= 64 {
                        let _oldest = pending_stores.remove(0);
                    }
                    pending_stores.push(PendingStore { pc, addr, age: 0 });
                }
                SpecTraceOp::BypassableLoad {
                    pc,
                    addr,
                    stale_secret,
                } => {
                    if stale_secret
                        && let Some(st) = pending_stores
                            .iter()
                            .rev()
                            .find(|s| s.addr == addr && s.age <= self.window)
                    {
                        findings.push(TransientFinding {
                            kind: TransientKind::SpectreV4,
                            trigger_pc: st.pc,
                            leak_pc: pc,
                        });
                    }
                }
                SpecTraceOp::PointerLikeLoad { pc, secret_ptr } => {
                    if secret_ptr {
                        findings.push(TransientFinding {
                            kind: TransientKind::Dmp,
                            trigger_pc: pc,
                            leak_pc: pc,
                        });
                    }
                }
                SpecTraceOp::TaggedLoad {
                    pc,
                    tag_match,
                    probe_secret_tag,
                } => {
                    if probe_secret_tag
                        && let Some(win) = active
                        && win.remaining > 0
                        && tag_match
                    {
                        findings.push(TransientFinding {
                            kind: TransientKind::TikTag,
                            trigger_pc: win.trigger_pc,
                            leak_pc: pc,
                        });
                    }
                }
                SpecTraceOp::Load {
                    pc,
                    secret_dependent_addr,
                } => {
                    if let Some(win) = active
                        && win.remaining > 0
                        && secret_dependent_addr
                    {
                        findings.push(TransientFinding {
                            kind: win.kind,
                            trigger_pc: win.trigger_pc,
                            leak_pc: pc,
                        });
                    }
                }
            }
            for st in &mut pending_stores {
                st.age = st.age.saturating_add(1);
            }
            pending_stores.retain(|s| s.age <= self.window);
            if !opened_window && let Some(win) = active {
                active = if win.remaining > 1 {
                    Some(SpecWindow {
                        remaining: win.remaining - 1,
                        ..win
                    })
                } else {
                    None
                };
            }
        }
        findings
    }
}

/// Recorded DMA-TOCTOU double-fetch finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaToctouFinding {
    /// Physical address fetched twice.
    pub paddr: u64,
    /// PC of first CPU fetch.
    pub first_pc: u64,
    /// PC of second CPU fetch after DMA mutation.
    pub second_pc: u64,
    /// Value observed on first fetch.
    pub first_val: u64,
    /// Mutated value observed on second fetch.
    pub second_val: u64,
}

/// Deterministic DMA double-fetch (TOCTOU) detector.
#[derive(Clone, Debug, Default)]
pub struct DmaToctouDetector {
    last_read: FastMap<u64, (u64, u64)>,
    mutated: FastSet<u64>,
    findings: Vec<DmaToctouFinding>,
}

impl DmaToctouDetector {
    /// Create an empty detector.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a CPU fetch of `val` from `paddr` at `pc`.
    pub fn record_cpu_read(&mut self, pc: u64, paddr: u64, val: u64) -> Option<DmaToctouFinding> {
        if let Some(&(first_pc, first_val)) = self.last_read.get(&paddr)
            && self.mutated.remove(&paddr)
            && first_val != val
        {
            let f = DmaToctouFinding {
                paddr,
                first_pc,
                second_pc: pc,
                first_val,
                second_val: val,
            };
            if self.findings.len() < 4096 {
                self.findings.push(f);
            }
            let _prev = self.last_read.insert(paddr, (pc, val));
            return Some(f);
        }
        if self.last_read.len() < MAX_ATTACK_TRACKED_ENTRIES || self.last_read.contains_key(&paddr)
        {
            let _prev = self.last_read.insert(paddr, (pc, val));
        }
        None
    }

    /// Record an external DMA write mutating `paddr`.
    pub fn record_dma_write(&mut self, paddr: u64) {
        if self.last_read.contains_key(&paddr)
            && (self.mutated.len() < MAX_ATTACK_TRACKED_ENTRIES || self.mutated.contains(&paddr))
        {
            let _ins = self.mutated.insert(paddr);
        }
    }

    /// Borrow all recorded TOCTOU findings.
    #[must_use]
    pub fn findings(&self) -> &[DmaToctouFinding] {
        &self.findings
    }
}

/// Buffered store entry inside [`WeakMemEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreBufferEntry {
    /// Originating chip.
    pub chip: ChipId,
    /// Target address.
    pub addr: u64,
    /// Stored value.
    pub value: u64,
}

/// Deterministic TSO/ARM store-buffer reordering engine for weak-memory litmus tests.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeakMemEngine {
    buffers: BTreeMap<ChipId, VecDeque<StoreBufferEntry>>,
    shared: BTreeMap<u64, u64>,
}

impl WeakMemEngine {
    /// Create an empty weak-memory engine.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueue a store from `chip` into its private FIFO store buffer (bounded by
    /// [`MAX_ATTACK_TRACKED_ENTRIES`] per chip and `4096` distinct chips).
    pub fn push_store(&mut self, chip: ChipId, addr: u64, value: u64) {
        if self.buffers.len() >= 4096 && !self.buffers.contains_key(&chip) {
            return;
        }
        let q = self.buffers.entry(chip).or_default();
        if q.len() < MAX_ATTACK_TRACKED_ENTRIES {
            q.push_back(StoreBufferEntry { chip, addr, value });
        }
    }

    /// Perform a load from `chip` with store-buffer forwarding (seeing own newest write first).
    #[must_use]
    pub fn load_forwarded(&self, chip: ChipId, addr: u64) -> u64 {
        if let Some(q) = self.buffers.get(&chip)
            && let Some(entry) = q.iter().rev().find(|e| e.addr == addr)
        {
            return entry.value;
        }
        self.shared.get(&addr).copied().unwrap_or(0)
    }

    /// Drain the oldest buffered store for `chip` into coherent shared memory.
    pub fn drain_oldest(&mut self, chip: ChipId) -> Option<StoreBufferEntry> {
        let entry = self.buffers.get_mut(&chip)?.pop_front()?;
        if self.shared.len() < MAX_ATTACK_TRACKED_ENTRIES || self.shared.contains_key(&entry.addr) {
            let _prev = self.shared.insert(entry.addr, entry.value);
        }
        Some(entry)
    }

    /// Drain all buffered stores for `chip` (`MFENCE`/`DMB`/`FENCE`).
    pub fn fence(&mut self, chip: ChipId) {
        while self.drain_oldest(chip).is_some() {}
    }
}

/// Detector for DMA accesses reusing a stale IOTLB entry after page unmap without `TLBI`.
#[derive(Clone, Debug, Default)]
pub struct StaleIotlbProbe {
    cached: FastMap<(u32, u64), u64>,
    unmapped_stale: FastSet<(u32, u64)>,
    hits: Vec<(u32, u64, u64)>,
}

impl StaleIotlbProbe {
    /// Record an IOTLB fill `(stream_id, iova_page) -> pa_page`.
    pub fn record_fill(&mut self, stream_id: u32, iova_page: u64, pa_page: u64) {
        let key = (stream_id, iova_page);
        if self.cached.len() < MAX_ATTACK_TRACKED_ENTRIES || self.cached.contains_key(&key) {
            let _p1 = self.cached.insert(key, pa_page);
        }
        let _p2 = self.unmapped_stale.remove(&key);
    }

    /// Record a page-table unmap without an accompanying IOTLB invalidation.
    pub fn record_unmap(&mut self, stream_id: u32, iova_page: u64) {
        let key = (stream_id, iova_page);
        if self.cached.contains_key(&key)
            && (self.unmapped_stale.len() < MAX_ATTACK_TRACKED_ENTRIES
                || self.unmapped_stale.contains(&key))
        {
            let _ins = self.unmapped_stale.insert(key);
        }
    }

    /// Record an IOTLB invalidation (`None` = flush all).
    pub fn record_tlbi(&mut self, target: Option<(u32, u64)>) {
        match target {
            Some(k) => {
                let _r1 = self.cached.remove(&k);
                let _r2 = self.unmapped_stale.remove(&k);
            }
            None => {
                self.cached.clear();
                self.unmapped_stale.clear();
            }
        }
    }

    /// Check a DMA access; returns `Some(stale_pa)` if it hit an un-invalidated unmapped entry.
    pub fn check_dma(&mut self, stream_id: u32, iova_page: u64) -> Option<u64> {
        let k = (stream_id, iova_page);
        if self.unmapped_stale.contains(&k)
            && let Some(&pa) = self.cached.get(&k)
        {
            if self.hits.len() < 4096 {
                self.hits.push((stream_id, iova_page, pa));
            }
            return Some(pa);
        }
        None
    }

    /// Borrow all recorded stale-IOTLB hits `(stream_id, iova_page, stale_pa)`.
    #[must_use]
    pub fn hits(&self) -> &[(u32, u64, u64)] {
        &self.hits
    }
}

/// Observation trace for [`CtVerify`] and [`RevizorMrt`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtTrace {
    /// Executed PCs in order.
    pub pcs: Vec<u64>,
    /// Accessed memory addresses in order.
    pub mem_addrs: Vec<u64>,
}

/// First divergence detected by [`CtVerify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtLeak {
    /// Index in the trace where divergence occurred.
    pub step: usize,
    /// `true` for control-flow (PC) divergence, `false` for memory-address divergence.
    pub is_control_flow: bool,
    /// Left trace value (`0` if shorter).
    pub left: u64,
    /// Right trace value (`0` if shorter).
    pub right: u64,
}

/// Deterministic constant-time trace verifier.
pub struct CtVerify;

impl CtVerify {
    /// Compare two execution traces produced under distinct secrets; returns `None` iff identical.
    #[must_use]
    pub fn verify(a: &CtTrace, b: &CtTrace) -> Option<CtLeak> {
        let max_pc = a.pcs.len().max(b.pcs.len());
        for i in 0..max_pc {
            let l = a.pcs.get(i).copied().unwrap_or(0);
            let r = b.pcs.get(i).copied().unwrap_or(0);
            if l != r || (i >= a.pcs.len()) != (i >= b.pcs.len()) {
                return Some(CtLeak {
                    step: i,
                    is_control_flow: true,
                    left: l,
                    right: r,
                });
            }
        }
        let max_m = a.mem_addrs.len().max(b.mem_addrs.len());
        for i in 0..max_m {
            let l = a.mem_addrs.get(i).copied().unwrap_or(0);
            let r = b.mem_addrs.get(i).copied().unwrap_or(0);
            if l != r || (i >= a.mem_addrs.len()) != (i >= b.mem_addrs.len()) {
                return Some(CtLeak {
                    step: i,
                    is_control_flow: false,
                    left: l,
                    right: r,
                });
            }
        }
        None
    }
}

/// Model-based relational testing (`Revizor`) contract-vs-hardware trace counterexample.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevizorViolation {
    /// Index of the first input in the pair.
    pub input_a: usize,
    /// Index of the second input in the pair.
    pub input_b: usize,
    /// Hardware trace divergence despite equal contract traces.
    pub leak: CtLeak,
}

/// Deterministic Revizor-style relational checker (`C(i) == C(j) => H(i) == H(j)`).
pub struct RevizorMrt;

impl RevizorMrt {
    /// Check whether any two inputs with equal contract digest `contract_hashes` produce distinct
    /// hardware leakage traces `hw_traces`.
    #[must_use]
    pub fn check(contract_hashes: &[[u8; 32]], hw_traces: &[CtTrace]) -> Option<RevizorViolation> {
        let n = contract_hashes.len().min(hw_traces.len());
        let mut seen: FastMap<[u8; 32], usize> = FastMap::default();
        for i in 0..n {
            if let Some(&prev) = seen.get(&contract_hashes[i]) {
                if let Some(leak) = CtVerify::verify(&hw_traces[prev], &hw_traces[i]) {
                    return Some(RevizorViolation {
                        input_a: prev,
                        input_b: i,
                        leak,
                    });
                }
            } else {
                let _p = seen.insert(contract_hashes[i], i);
            }
        }
        None
    }
}
