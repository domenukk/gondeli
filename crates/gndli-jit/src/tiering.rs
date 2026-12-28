//! Tiering policy, execution-tier identifiers, and runtime configuration for `gndli-jit`.

#[cfg(feature = "cit-runtime")]
use cit::{CostDuels, DuelArm, DuelDecision, StickyLog2Band};

/// Execution tier assigned to a guest basic block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecTier {
    /// Tier-0 P-Code oracle interpreter (`gndli-emu`).
    Tier0,
    /// Tier-1 fast baseline native emitter (`SlabPoolClass::Cold`).
    Tier1,
    /// Tier-2 Cranelift optimizing native compiler (`SlabPoolClass::Hot`).
    Tier2,
    /// Dynamic WebAssembly 2.0 + SIMD128 JIT tier (`cit::wasm`).
    Wasm,
}

/// Strategy deciding when a block is compiled or promoted between tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TierPolicy {
    /// Strictly deterministic execution-count thresholds (zero host-clock reads).
    Deterministic {
        /// Minimum block executions before compiling Tier-1.
        t1_threshold: u64,
        /// Minimum block executions before compiling/promoting to Tier-2.
        t2_threshold: u64,
    },
    /// Adaptive online arbitration between Tier-1 and Tier-2 backed by `cit::CostDuels<16>`
    /// indexed by a `StickyLog2Band` of block P-Code op count.
    Adaptive {
        /// Warm-up execution count before Tier-1 compilation begins.
        t1_warmup: u64,
        /// Minimum execution count before consulting the `Tier-1 vs Tier-2` duel.
        t2_min_hits: u64,
    },
}

impl Default for TierPolicy {
    fn default() -> Self {
        Self::Deterministic {
            t1_threshold: 8,
            t2_threshold: 128,
        }
    }
}

/// Configuration controlling code-cache sizing, W^X sealing, tiering, and chaining.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitConfig {
    /// Tier promotion policy.
    pub policy: TierPolicy,
    /// When `true`, keeps `DualVa` non-executable RW views sealed `PROT_NONE` at rest
    /// (`WxPatchMode::StrictSeal`, `--strict-wx`).
    pub wx_strict: bool,
    /// Contiguous virtual-address window reserved for the JIT code cache (bytes; zero physical RAM
    /// is committed until slabs are allocated).
    pub arena_bytes: usize,
    /// Executable body capacity per slab inside the contiguous VA window (bytes; must be a
    /// non-zero multiple of the host OS page size).
    pub slab_bytes: usize,
    /// Maximum number of guest instructions lifted into a single compiled basic block.
    pub max_block_insns: usize,
    /// Enable the Tier-1 baseline native emitter.
    pub enable_t1: bool,
    /// Enable the Tier-2 Cranelift optimizing backend.
    pub enable_t2: bool,
    /// Enable live atomic direct branch chaining between compiled blocks.
    pub enable_chaining: bool,
    /// Enable single-executor `membarrier(SYNC_CORE)` elision on the isolated arena.
    pub enable_single_executor_opt: bool,
    /// Force strictly deterministic execution (disables host-clock reads in adaptive mode).
    pub deterministic: bool,
    /// Register compiled native blocks in `/tmp/perf-<pid>.map` via `cit::perf_map` (`false` by
    /// default).
    pub enable_perf_map: bool,
    /// Assume single-vCPU execution (`true` by default). Enables `LOCK`/`UNLOCK`/barrier elision
    /// and straight-line paired AArch64 `ldxr`/`stxr` rewriting; set `false` under multi-vCPU
    /// (`ParallelMttcg`) execution so synchronization ops dispatch to Tier-0.
    pub single_vcpu: bool,
    /// Populate `cit::HostPcMap` trap-site tables for [`crate::JitCodeCache::lookup_host_pc`]
    /// (`false` by default to avoid CoW slab snapshot and QSBR closure overhead when unused).
    pub enable_host_pc_map: bool,
}

impl Default for JitConfig {
    fn default() -> Self {
        Self {
            policy: TierPolicy::default(),
            wx_strict: false,
            arena_bytes: 32 * 1024 * 1024,
            slab_bytes: 256 * 1024,
            max_block_insns: 128,
            enable_t1: true,
            enable_t2: true,
            enable_chaining: true,
            enable_single_executor_opt: true,
            deterministic: true,
            enable_perf_map: false,
            single_vcpu: true,
            enable_host_pc_map: false,
        }
    }
}

impl JitConfig {
    /// Validates basic invariants on `self`.
    ///
    /// # Errors
    /// Returns [`crate::JitError::Config`] if `arena_bytes`, `slab_bytes`, or `max_block_insns` is
    /// zero, or if `slab_bytes` exceeds `arena_bytes`.
    pub fn validate(&self) -> Result<(), crate::JitError> {
        if self.arena_bytes == 0 {
            return Err(crate::JitError::Config(
                "arena_bytes must be non-zero".to_string(),
            ));
        }
        if self.slab_bytes == 0 {
            return Err(crate::JitError::Config(
                "slab_bytes must be non-zero".to_string(),
            ));
        }
        if self.slab_bytes > self.arena_bytes {
            return Err(crate::JitError::Config(
                "slab_bytes must not exceed arena_bytes".to_string(),
            ));
        }
        if self.max_block_insns == 0 {
            return Err(crate::JitError::Config(
                "max_block_insns must be non-zero".to_string(),
            ));
        }
        Ok(())
    }

    /// Returns a copy of `self` with both Tier-1 and Tier-2 disabled (Tier-0 interpreter only).
    #[must_use]
    pub const fn interpreter_only() -> Self {
        Self {
            policy: TierPolicy::Deterministic {
                t1_threshold: u64::MAX,
                t2_threshold: u64::MAX,
            },
            wx_strict: false,
            arena_bytes: 4 * 1024 * 1024,
            slab_bytes: 64 * 1024,
            max_block_insns: 64,
            enable_t1: false,
            enable_t2: false,
            enable_chaining: false,
            enable_single_executor_opt: false,
            deterministic: true,
            enable_perf_map: false,
            single_vcpu: true,
            enable_host_pc_map: false,
        }
    }
}

/// Active adaptive timing token returned when [`TierController`] wants a block execution measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierSample {
    /// Band index inside `CostDuels<16>`.
    pub band: usize,
    /// Arm selected (`0` = Tier-1, `1` = Tier-2).
    pub arm_index: u8,
    /// Guest instruction/op work units for this sample.
    pub units: u64,
}

/// Stateful tier-selection controller combining deterministic hit thresholds with `cit::CostDuels`.
#[derive(Debug)]
pub struct TierController {
    #[cfg(feature = "cit-runtime")]
    duels: CostDuels<16>,
    #[cfg(feature = "cit-runtime")]
    band_classifier: StickyLog2Band<16>,
}

impl Default for TierController {
    fn default() -> Self {
        Self::new()
    }
}

impl TierController {
    /// Creates a new idle [`TierController`] with zero eager heap allocations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "cit-runtime")]
            duels: CostDuels::new(),
            #[cfg(feature = "cit-runtime")]
            band_classifier: StickyLog2Band::new(1),
        }
    }

    /// Selects the target [`ExecTier`] for a block given its observed hit count, current compiled
    /// tier (if any), and P-Code operation count.
    #[must_use]
    pub fn target_tier(
        &mut self,
        config: &JitConfig,
        hits: u64,
        current: ExecTier,
        pcode_ops: usize,
        t1_available: bool,
        t2_available: bool,
    ) -> (ExecTier, Option<TierSample>) {
        let allow_t1 = config.enable_t1 && t1_available;
        let allow_t2 = config.enable_t2 && t2_available;
        if !allow_t1 && !allow_t2 {
            return (ExecTier::Tier0, None);
        }

        let effective_policy = if config.deterministic {
            match config.policy {
                TierPolicy::Deterministic { .. } => config.policy,
                TierPolicy::Adaptive {
                    t1_warmup,
                    t2_min_hits,
                } => TierPolicy::Deterministic {
                    t1_threshold: t1_warmup,
                    t2_threshold: t2_min_hits,
                },
            }
        } else {
            config.policy
        };

        match effective_policy {
            TierPolicy::Deterministic {
                t1_threshold,
                t2_threshold,
            } => {
                if allow_t2 && hits >= t2_threshold {
                    (ExecTier::Tier2, None)
                } else if allow_t1 && hits >= t1_threshold {
                    (current.max(ExecTier::Tier1), None)
                } else {
                    (current, None)
                }
            }
            TierPolicy::Adaptive {
                t1_warmup,
                t2_min_hits,
            } => {
                if hits < t1_warmup {
                    return (current, None);
                }
                if !allow_t2 {
                    return (
                        if allow_t1 {
                            ExecTier::Tier1
                        } else {
                            ExecTier::Tier0
                        },
                        None,
                    );
                }
                if !allow_t1 {
                    return (
                        if hits >= t2_min_hits {
                            ExecTier::Tier2
                        } else {
                            current
                        },
                        None,
                    );
                }
                if hits < t2_min_hits {
                    return (current.max(ExecTier::Tier1), None);
                }
                self.arbitrate_adaptive(current, pcode_ops)
            }
        }
    }

    #[cfg(feature = "cit-runtime")]
    fn arbitrate_adaptive(
        &mut self,
        current: ExecTier,
        pcode_ops: usize,
    ) -> (ExecTier, Option<TierSample>) {
        let band = self.band_classifier.classify(pcode_ops.max(1));
        let units = (pcode_ops.max(1)) as u64;
        let units_f = units as f64;
        let prior = if current == ExecTier::Tier2 {
            DuelArm::Second
        } else {
            DuelArm::First
        };
        let decision: DuelDecision = self
            .duels
            .get_or_insert(band)
            .decide(prior, [units_f, units_f]);
        let tier = match decision.arm {
            DuelArm::First => ExecTier::Tier1,
            DuelArm::Second => ExecTier::Tier2,
        };
        let sample = decision.timed.then_some(TierSample {
            band,
            arm_index: decision.arm.index() as u8,
            units,
        });
        (tier, sample)
    }

    #[cfg(not(feature = "cit-runtime"))]
    fn arbitrate_adaptive(
        &mut self,
        _current: ExecTier,
        _pcode_ops: usize,
    ) -> (ExecTier, Option<TierSample>) {
        (ExecTier::Tier0, None)
    }

    /// Records a measured execution duration (in nanoseconds) for a prior [`TierSample`].
    pub fn record_sample(&mut self, sample: TierSample, elapsed_nanos: i64) {
        #[cfg(feature = "cit-runtime")]
        {
            if let Some(duel) = self.duels.try_get_or_insert(sample.band) {
                let arm = DuelArm::from_u8(sample.arm_index);
                duel.record(arm, sample.units.max(1) as f64, elapsed_nanos);
            }
        }
        #[cfg(not(feature = "cit-runtime"))]
        {
            let _ignored = (sample, elapsed_nanos);
        }
    }

    /// Resets all adaptive arbitration state (e.g. after a full code-cache flush).
    pub fn reset(&mut self) {
        #[cfg(feature = "cit-runtime")]
        {
            self.duels = CostDuels::new();
            self.band_classifier.reset();
        }
    }
}
