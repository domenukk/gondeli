//! System overlay specifications, honest fidelity tags, and `.cspec` fixup descriptors.
//!
//! Per `CONTRACT_W1` §3.3, every `CALLOTHER` userop, privileged sysreg/CSR, trap,
//! and cache/barrier instruction used by downstream emulation must carry an explicit
//! [`ExecutionFidelity`] tag. Unregistered `CALLOTHER` operations always default to
//! [`ExecutionFidelity::Unmodeled`] and are never silently ignored.

use std::collections::BTreeMap;
use std::fmt;

use gndli_core::ArchId;
use serde::{Deserialize, Serialize};

use crate::model::PcodeInst;

/// Honest modeling fidelity for a `CALLOTHER` userop or system overlay entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExecutionFidelity {
    /// Exact hardware / ISA manual behavior.
    Architectural,
    /// Functional contract modeled; microarchitectural side effects omitted.
    Behavioral,
    /// Deterministic placeholder (e.g. fixed value or no-op); logged.
    Stubbed,
    /// Traps / raises a deterministic `UnmodeledOp` error.
    Unmodeled,
}

impl fmt::Display for ExecutionFidelity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Architectural => f.write_str("architectural"),
            Self::Behavioral => f.write_str("behavioral"),
            Self::Stubbed => f.write_str("stubbed"),
            Self::Unmodeled => f.write_str("unmodeled"),
        }
    }
}

/// One declared `CALLOTHER` or system-overlay entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OverlayEntry {
    /// Canonical overlay identifier (e.g. `ovl.x86.syscall`).
    pub id: String,
    /// Exact SLEIGH `define pcodeop` userop name (e.g. `syscall`).
    pub name: String,
    /// Honest modeling fidelity level.
    pub fidelity: ExecutionFidelity,
    /// Concise architectural description or rationale.
    pub description: String,
    /// Optional declarative replacement P-Code emitted when lowering this op.
    pub fixup_pcode: Option<Vec<PcodeInst>>,
}

/// Named function-call replacement snippet parsed from a `.cspec` `<callfixup>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CallFixup {
    /// Fixup identifier from `<callfixup name="...">`.
    pub name: String,
    /// Target function symbol names (`<target name="..."/>`).
    pub targets: Vec<String>,
    /// Raw SLEIGH P-Code snippet body from `<pcode><body>...</body></pcode>`.
    pub pcode_body: String,
    /// Optional pre-lowered replacement P-Code.
    pub compiled_ops: Option<Vec<PcodeInst>>,
}

/// Named `CALLOTHER` replacement snippet parsed from a `.cspec` `<callotherfixup>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CallOtherFixup {
    /// Target userop name from `<callotherfixup targetop="...">`.
    pub target_op: String,
    /// Declared input parameter names (`<input name="..."/>`).
    pub inputs: Vec<String>,
    /// Optional output parameter name (`<output name="..."/>`).
    pub output: Option<String>,
    /// Raw SLEIGH P-Code snippet body.
    pub pcode_body: String,
    /// Optional pre-lowered replacement P-Code.
    pub compiled_ops: Option<Vec<PcodeInst>>,
}

/// Versioned, content-hashed manifest of `CALLOTHER` and system-level overlays.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemOverlaySpec {
    /// Human-readable manifest name.
    pub name: String,
    /// Monotonic manifest version (bumps invalidate cached lifts via `spec_digest`).
    pub version: u32,
    /// Overlay entries keyed deterministically by SLEIGH userop `name`.
    pub entries: BTreeMap<String, OverlayEntry>,
}

impl SystemOverlaySpec {
    /// Creates an empty overlay specification.
    pub fn new(name: impl Into<String>, version: u32) -> Self {
        Self {
            name: name.into(),
            version,
            entries: BTreeMap::new(),
        }
    }

    /// Inserts or replaces an entry keyed by `entry.name`.
    pub fn insert(&mut self, entry: OverlayEntry) -> Option<OverlayEntry> {
        self.entries.insert(entry.name.clone(), entry)
    }

    /// Looks up an overlay entry by userop name.
    pub fn get(&self, name: &str) -> Option<&OverlayEntry> {
        self.entries.get(name)
    }

    /// Returns the declared [`ExecutionFidelity`] for `name`, defaulting to
    /// [`ExecutionFidelity::Unmodeled`] (fail-closed) when unregistered.
    pub fn fidelity_of(&self, name: &str) -> ExecutionFidelity {
        self.entries
            .get(name)
            .map_or(ExecutionFidelity::Unmodeled, |entry| entry.fidelity)
    }

    /// Computes a canonical, deterministic BLAKE3 digest of this overlay manifest.
    ///
    /// Because `entries` is a `BTreeMap`, iteration order is deterministic across
    /// all runs, platforms, and `wasm32`.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-sleigh-overlay-v1\0");
        hash_str(&mut hasher, &self.name);
        hasher.update(&self.version.to_le_bytes());
        hasher.update(&(self.entries.len() as u64).to_le_bytes());
        for entry in self.entries.values() {
            hash_str(&mut hasher, &entry.id);
            hash_str(&mut hasher, &entry.name);
            let tag: u8 = match entry.fidelity {
                ExecutionFidelity::Architectural => 0,
                ExecutionFidelity::Behavioral => 1,
                ExecutionFidelity::Stubbed => 2,
                ExecutionFidelity::Unmodeled => 3,
            };
            hasher.update(&[tag]);
            hash_str(&mut hasher, &entry.description);
            match &entry.fixup_pcode {
                None => {
                    hasher.update(&[0]);
                }
                Some(ops) => {
                    hasher.update(&[1]);
                    hasher.update(&(ops.len() as u64).to_le_bytes());
                    for op in ops {
                        match postcard::to_allocvec(op) {
                            Ok(bytes) => {
                                hasher.update(&(bytes.len() as u64).to_le_bytes());
                                hasher.update(&bytes);
                            }
                            Err(err) => {
                                unreachable!("PcodeInst postcard serialization failed: {err}")
                            }
                        }
                    }
                }
            }
        }
        *hasher.finalize().as_bytes()
    }

    /// Builds the baseline overlay catalog for `arch`.
    ///
    /// Foundational privileged, trap, atomic, cache, and barrier userops are
    /// listed explicitly and honestly tagged as [`ExecutionFidelity::Unmodeled`]
    /// (or [`ExecutionFidelity::Stubbed`] where explicitly designated) until an
    /// execution backend implements their semantics.
    pub fn default_overlay_for(arch: ArchId) -> Self {
        match arch {
            ArchId::X86 | ArchId::X86_64 => build_catalog(
                "default-x86",
                1,
                &[
                    (
                        "ovl.x86.syscall",
                        "syscall",
                        ExecutionFidelity::Unmodeled,
                        "x86-64 fast system call",
                    ),
                    (
                        "ovl.x86.sysret",
                        "sysret",
                        ExecutionFidelity::Unmodeled,
                        "x86-64 return from system call",
                    ),
                    (
                        "ovl.x86.sysenter",
                        "sysenter",
                        ExecutionFidelity::Unmodeled,
                        "x86 fast system call",
                    ),
                    (
                        "ovl.x86.sysexit",
                        "sysexit",
                        ExecutionFidelity::Unmodeled,
                        "x86 fast return from system call",
                    ),
                    (
                        "ovl.x86.swi",
                        "swi",
                        ExecutionFidelity::Unmodeled,
                        "Software interrupt / INT n",
                    ),
                    (
                        "ovl.x86.rdmsr",
                        "rdmsr",
                        ExecutionFidelity::Unmodeled,
                        "Read model-specific register",
                    ),
                    (
                        "ovl.x86.wrmsr",
                        "wrmsr",
                        ExecutionFidelity::Unmodeled,
                        "Write model-specific register",
                    ),
                    (
                        "ovl.x86.invlpg",
                        "invlpg",
                        ExecutionFidelity::Unmodeled,
                        "Invalidate TLB entry",
                    ),
                    (
                        "ovl.x86.invpcid",
                        "invpcid",
                        ExecutionFidelity::Unmodeled,
                        "Invalidate PCID TLB entries",
                    ),
                    (
                        "ovl.x86.lock",
                        "LOCK",
                        ExecutionFidelity::Unmodeled,
                        "Acquire atomic RMW bus lock",
                    ),
                    (
                        "ovl.x86.unlock",
                        "UNLOCK",
                        ExecutionFidelity::Unmodeled,
                        "Release atomic RMW bus lock",
                    ),
                    (
                        "ovl.x86.cpuid",
                        "cpuid",
                        ExecutionFidelity::Unmodeled,
                        "CPU identification query",
                    ),
                    (
                        "ovl.x86.rdtsc",
                        "rdtsc",
                        ExecutionFidelity::Unmodeled,
                        "Read time-stamp counter",
                    ),
                    (
                        "ovl.x86.rdtscp",
                        "rdtscp",
                        ExecutionFidelity::Unmodeled,
                        "Read time-stamp counter and processor ID",
                    ),
                    (
                        "ovl.x86.cpuid_basic",
                        "cpuid_basic_info",
                        ExecutionFidelity::Unmodeled,
                        "CPUID basic leaf query",
                    ),
                    (
                        "ovl.x86.in",
                        "in",
                        ExecutionFidelity::Unmodeled,
                        "Read from I/O port",
                    ),
                    (
                        "ovl.x86.out",
                        "out",
                        ExecutionFidelity::Unmodeled,
                        "Write to I/O port",
                    ),
                    (
                        "ovl.x86.clflush",
                        "clflush",
                        ExecutionFidelity::Stubbed,
                        "Flush cache line (no-op without cache model)",
                    ),
                    (
                        "ovl.x86.smm_rsm",
                        "smm_restore_state",
                        ExecutionFidelity::Unmodeled,
                        "Resume from SMM save state",
                    ),
                ],
            ),
            ArchId::Aarch64 => build_catalog(
                "default-aarch64",
                1,
                &[
                    (
                        "ovl.aarch64.svc",
                        "CallSupervisor",
                        ExecutionFidelity::Unmodeled,
                        "Supervisor call (SVC)",
                    ),
                    (
                        "ovl.aarch64.hvc",
                        "CallHyperVisor",
                        ExecutionFidelity::Unmodeled,
                        "Hypervisor call (HVC)",
                    ),
                    (
                        "ovl.aarch64.smc",
                        "CallSecureMonitor",
                        ExecutionFidelity::Unmodeled,
                        "Secure monitor call (SMC)",
                    ),
                    (
                        "ovl.aarch64.eret",
                        "ExceptionReturn",
                        ExecutionFidelity::Unmodeled,
                        "Exception return (ERET)",
                    ),
                    (
                        "ovl.aarch64.wfi",
                        "WaitForInterrupt",
                        ExecutionFidelity::Unmodeled,
                        "Wait for interrupt (WFI)",
                    ),
                    (
                        "ovl.aarch64.wfe",
                        "WaitForEvent",
                        ExecutionFidelity::Unmodeled,
                        "Wait for event (WFE)",
                    ),
                    (
                        "ovl.aarch64.sev",
                        "SendEvent",
                        ExecutionFidelity::Stubbed,
                        "Send event hint (SEV)",
                    ),
                    (
                        "ovl.aarch64.sevl",
                        "SendEventLocally",
                        ExecutionFidelity::Stubbed,
                        "Send event locally hint (SEVL)",
                    ),
                    (
                        "ovl.aarch64.dmb",
                        "DataMemoryBarrier",
                        ExecutionFidelity::Unmodeled,
                        "Data memory barrier (DMB)",
                    ),
                    (
                        "ovl.aarch64.dsb",
                        "DataSynchronizationBarrier",
                        ExecutionFidelity::Unmodeled,
                        "Data synchronization barrier (DSB)",
                    ),
                    (
                        "ovl.aarch64.isb",
                        "InstructionSynchronizationBarrier",
                        ExecutionFidelity::Unmodeled,
                        "Instruction synchronization barrier (ISB)",
                    ),
                    (
                        "ovl.aarch64.excl_pass",
                        "ExclusiveMonitorPass",
                        ExecutionFidelity::Unmodeled,
                        "Exclusive monitor check (STXR)",
                    ),
                    (
                        "ovl.aarch64.excl_status",
                        "ExclusiveMonitorsStatus",
                        ExecutionFidelity::Unmodeled,
                        "Exclusive monitor status read",
                    ),
                    (
                        "ovl.aarch64.clrex",
                        "ClearExclusiveLocal",
                        ExecutionFidelity::Unmodeled,
                        "Clear local exclusive monitor (CLREX)",
                    ),
                    (
                        "ovl.aarch64.dc_zva",
                        "DC_ZVA",
                        ExecutionFidelity::Unmodeled,
                        "Data cache zero by VA",
                    ),
                    (
                        "ovl.aarch64.ic_iallu",
                        "IC_IALLU",
                        ExecutionFidelity::Unmodeled,
                        "Instruction cache invalidate all",
                    ),
                    (
                        "ovl.aarch64.tlbi_vmalle1",
                        "TLBI_VMALLE1",
                        ExecutionFidelity::Unmodeled,
                        "TLB invalidate all EL1 entries",
                    ),
                    (
                        "ovl.aarch64.tlbi_vmalle1is",
                        "TLBI_VMALLE1IS",
                        ExecutionFidelity::Unmodeled,
                        "TLB invalidate all EL1 IS entries",
                    ),
                ],
            ),
            ArchId::Arm | ArchId::Thumb => build_catalog(
                "default-arm",
                1,
                &[
                    (
                        "ovl.arm.svc",
                        "software_interrupt",
                        ExecutionFidelity::Unmodeled,
                        "Software interrupt / SVC",
                    ),
                    (
                        "ovl.arm.set_isa_mode",
                        "setISAMode",
                        ExecutionFidelity::Unmodeled,
                        "Switch ARM/Thumb ISA mode bit",
                    ),
                    (
                        "ovl.arm.excl_access",
                        "ExclusiveAccess",
                        ExecutionFidelity::Unmodeled,
                        "Register exclusive access monitor (LDREX)",
                    ),
                    (
                        "ovl.arm.has_excl",
                        "hasExclusiveAccess",
                        ExecutionFidelity::Unmodeled,
                        "Check exclusive access monitor (STREX)",
                    ),
                    (
                        "ovl.arm.clrex",
                        "ClearExclusiveLocal",
                        ExecutionFidelity::Unmodeled,
                        "Clear local exclusive monitor (CLREX)",
                    ),
                    (
                        "ovl.arm.wfi",
                        "WaitForInterrupt",
                        ExecutionFidelity::Unmodeled,
                        "Wait for interrupt (WFI)",
                    ),
                    (
                        "ovl.arm.wfe",
                        "WaitForEvent",
                        ExecutionFidelity::Unmodeled,
                        "Wait for event (WFE)",
                    ),
                    (
                        "ovl.arm.sev",
                        "SendEvent",
                        ExecutionFidelity::Stubbed,
                        "Send event hint (SEV)",
                    ),
                    (
                        "ovl.arm.dmb",
                        "DataMemoryBarrier",
                        ExecutionFidelity::Unmodeled,
                        "Data memory barrier (DMB)",
                    ),
                    (
                        "ovl.arm.dsb",
                        "DataSynchronizationBarrier",
                        ExecutionFidelity::Unmodeled,
                        "Data synchronization barrier (DSB)",
                    ),
                    (
                        "ovl.arm.isb",
                        "InstructionSynchronizationBarrier",
                        ExecutionFidelity::Unmodeled,
                        "Instruction synchronization barrier (ISB)",
                    ),
                    (
                        "ovl.arm.tzm_sg",
                        "SG",
                        ExecutionFidelity::Unmodeled,
                        "TrustZone-M secure gateway",
                    ),
                ],
            ),
            ArchId::Riscv32 | ArchId::Riscv64 => build_catalog(
                "default-riscv",
                1,
                &[
                    (
                        "ovl.riscv.ecall",
                        "ecall",
                        ExecutionFidelity::Unmodeled,
                        "Environment call trap",
                    ),
                    (
                        "ovl.riscv.ebreak",
                        "ebreak",
                        ExecutionFidelity::Unmodeled,
                        "Breakpoint trap",
                    ),
                    (
                        "ovl.riscv.trap",
                        "trap",
                        ExecutionFidelity::Unmodeled,
                        "Explicit trap",
                    ),
                    (
                        "ovl.riscv.unimp",
                        "unimp",
                        ExecutionFidelity::Unmodeled,
                        "Unimplemented instruction trap",
                    ),
                    (
                        "ovl.riscv.wfi",
                        "wfi",
                        ExecutionFidelity::Unmodeled,
                        "Wait for interrupt (WFI)",
                    ),
                    (
                        "ovl.riscv.fence",
                        "fence",
                        ExecutionFidelity::Unmodeled,
                        "Memory ordering fence",
                    ),
                    (
                        "ovl.riscv.fence_i",
                        "fence.i",
                        ExecutionFidelity::Unmodeled,
                        "Instruction-stream synchronization fence",
                    ),
                    (
                        "ovl.riscv.sfence_vma",
                        "sfence.vma",
                        ExecutionFidelity::Unmodeled,
                        "Supervisor virtual-memory TLB fence",
                    ),
                    (
                        "ovl.riscv.sfence_vm",
                        "sfence.vm",
                        ExecutionFidelity::Unmodeled,
                        "Legacy virtual-memory TLB fence",
                    ),
                ],
            ),
            _ => Self::new("default-generic", 1),
        }
    }
}

fn build_catalog(
    name: &str,
    version: u32,
    rows: &[(&str, &str, ExecutionFidelity, &str)],
) -> SystemOverlaySpec {
    let mut spec = SystemOverlaySpec::new(name, version);
    for &(id, op_name, fidelity, description) in rows {
        spec.insert(OverlayEntry {
            id: id.to_string(),
            name: op_name.to_string(),
            fidelity,
            description: description.to_string(),
            fixup_pcode: None,
        });
    }
    spec
}

fn hash_str(hasher: &mut blake3::Hasher, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}
