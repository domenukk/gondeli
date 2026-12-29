// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe `#![forbid(unsafe_code)]` multi-chip `Machine` / `Chip` / TTD wrapper for `gndli-ffi`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_agent::gndli_sleigh::{CompiledIsa, Decoder};
use gndli_agent::gndli_system::boot::{MAX_AARCH64_SMP_CPUS, load_aarch64_linux_smp};
use gndli_agent::gndli_system::{
    Chip, ChipConfig, ChipId, CoreResetOptions, DEFAULT_QUANTUM_PS, DEFAULT_RAM_SIZE,
    KmemleakTracker, MAX_KMEMLEAK_ALLOCS, Machine, MachineSnapshot, MachineTtdSession, Peripheral,
    PhysRange, RegInit, RunReport, SecurityState, SimTime, SysError, SysExit, aarch64_virt,
    aarch64_virt_map, arm_virt, arm_virt_map, cortex_m33_tz, dual_chip_soc, load_aarch64_linux,
    load_arm_linux, load_riscv64_linux, load_x86_64_linux, read_pl011_tx, read_uart16550_tx,
    read_x86_com1_tx, riscv64_virt, riscv64_virt_map, x86_64_pc,
};
use gndli_agent::{SandboxMode, encode_hex};
use gndli_core::{Address, ArchId};

use crate::dto::{
    FfiAddChipOptions, FfiBootLinuxOptions, FfiBootLinuxReport, FfiBusMappingInfo,
    FfiChipIdsReport, FfiChipInfoReport, FfiChipIntrospectOptions, FfiChipResetOptions,
    FfiInitRegs, FfiKmemleakScanOptions, FfiRunReport, FfiStepExit, FfiTtdInfoReport, encode_dto,
    parse_opt_dto,
};
use crate::emu::{
    check_total_mapped_pages, decode_page_perms, load_isa_cached, validate_mem_range,
};
use crate::error::FfiError;
use crate::sandbox::{check_jit_allowed, effective_sandbox_mode, global_sandbox_mode};

/// Maximum valid architectural privilege level (`0..=3`).
const MAX_PRIV_LEVEL: u8 = 3;

/// Pointer width in bytes for 32-bit architectures.
const PTR_BYTES_32: u8 = 4;

/// Pointer width in bytes for 64-bit architectures.
const PTR_BYTES_64: u8 = 8;

/// Threshold separating 32-bit and 64-bit guest address widths.
const ADDR_BITS_32_MAX: u32 = 32;

/// Fidelity warning attached to `chip_info_json` when custom stateless FFI MMIO callbacks exist.
const STATELESS_MMIO_WARNING: &str = "custom FFI MMIO callback implements no-op snapshot/restore; callers must snapshot external peripheral state alongside machine snapshots or TTD seeks";

/// Parse a security-state name (`nonsecure`, `secure`, `root`, `realm`).
fn parse_security(raw: &str) -> Result<SecurityState, FfiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "nonsecure" | "non_secure" | "ns" => Ok(SecurityState::NonSecure),
        "secure" | "s" => Ok(SecurityState::Secure),
        "root" => Ok(SecurityState::Root),
        "realm" => Ok(SecurityState::Realm),
        other => Err(FfiError::invalid_arg(format!(
            "unknown security state `{other}` (expected nonsecure, secure, root, realm)"
        ))),
    }
}

/// Format a [`RunReport`] as a compact JSON string.
pub(crate) fn format_run_report(rep: &RunReport) -> Result<String, FfiError> {
    let mut chip_insns: BTreeMap<String, u64> = BTreeMap::new();
    for (id, count) in &rep.chip_insns {
        let _prev = chip_insns.insert(id.0.to_string(), *count);
    }
    encode_dto(&FfiRunReport {
        exit: format!("{}", rep.exit),
        sim_time_ps: rep.sim_time.as_ps().to_string(),
        sim_time_ps_u64: rep.sim_time.as_ps().min(u128::from(u64::MAX)) as u64,
        quanta_executed: rep.quanta_executed,
        chip_insns,
        ttd_supported: rep.ttd_supported,
        state_digest: encode_hex(&rep.state_digest),
    })
}

/// Format a [`SysExit`] paired with chip metrics.
pub(crate) fn format_step_exit(
    exit: &SysExit,
    pc: u64,
    icount: u64,
    cycles: u64,
) -> Result<String, FfiError> {
    encode_dto(&FfiStepExit {
        exit: format!("{exit}"),
        pc,
        icount,
        cycles,
    })
}

pub(crate) fn to_chip_id(raw: u32) -> Result<ChipId, FfiError> {
    let narrow = u16::try_from(raw).map_err(|_ov| {
        FfiError::invalid_arg(format!("chip_id {raw} exceeds maximum {}", u16::MAX))
    })?;
    Ok(ChipId(narrow))
}

fn chip_id_u32(id: ChipId) -> u32 {
    u32::from(id.0)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ChipIdentity {
    chip_id: u32,
    name: String,
    clock_hz: u64,
    spec_digest: [u8; 32],
    language_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MachineIdentity {
    board: Option<String>,
    quantum_ps: u128,
    chips: Vec<ChipIdentity>,
}

impl MachineIdentity {
    fn describe(&self) -> String {
        let board = self.board.as_deref().unwrap_or("custom");
        let mut entries = Vec::with_capacity(self.chips.len());
        for c in &self.chips {
            entries.push(format!("{}:{}({})", c.chip_id, c.name, c.language_id));
        }
        format!(
            "board={board}, quantum_ps={}, chips=[{}]",
            self.quantum_ps,
            entries.join(",")
        )
    }
}

/// ISA- and topology-tagged machine snapshot rejecting cross-machine restores.
pub(crate) struct TaggedMachineSnapshot {
    identity: MachineIdentity,
    snap: MachineSnapshot,
}

/// ISA- and topology-tagged machine TTD session rejecting cross-machine record/seek calls.
pub(crate) struct TaggedMachineTtd {
    identity: MachineIdentity,
    session: MachineTtdSession,
}

/// Supported Linux boot architectures for [`FfiMachine::boot_linux`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinuxBootArch {
    Aarch64,
    Riscv64,
    Arm,
    X86_64,
}

impl LinuxBootArch {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Aarch64 => "aarch64",
            Self::Riscv64 => "riscv64",
            Self::Arm => "arm",
            Self::X86_64 => "x86_64",
        }
    }

    const fn default_ram_base(self) -> u64 {
        match self {
            Self::Aarch64 => aarch64_virt_map::RAM_BASE,
            Self::Riscv64 => riscv64_virt_map::RAM_BASE,
            Self::Arm => arm_virt_map::RAM_BASE,
            Self::X86_64 => 0,
        }
    }

    fn parse(raw: &str) -> Result<Self, FfiError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "aarch64" | "arm64" => Ok(Self::Aarch64),
            "riscv64" | "rv64" => Ok(Self::Riscv64),
            "arm" | "arm32" | "armv7" => Ok(Self::Arm),
            "x86_64" | "x64" | "amd64" => Ok(Self::X86_64),
            other => Err(FfiError::invalid_arg(format!(
                "unsupported Linux boot arch `{other}` (expected aarch64, riscv64, arm, x86_64)"
            ))),
        }
    }
}

/// Opaque full-system machine stored behind a [`crate::HandleKind::Machine`] handle.
pub(crate) struct FfiMachine {
    machine: Machine,
    board: Option<String>,
    sandbox: SandboxMode,
    custom_mmio_chips: BTreeSet<u32>,
}

impl FfiMachine {
    /// Construct an empty machine (`quantum_ps == 0` uses [`DEFAULT_QUANTUM_PS`]).
    pub(crate) fn new(quantum_ps: u64) -> Self {
        let q = if quantum_ps == 0 {
            DEFAULT_QUANTUM_PS
        } else {
            u128::from(quantum_ps)
        };
        Self {
            machine: Machine::with_quantum_ps(q),
            board: None,
            sandbox: global_sandbox_mode(),
            custom_mmio_chips: BTreeSet::new(),
        }
    }

    /// Construct a built-in full-system reference board.
    pub(crate) fn new_board(
        board: &str,
        sleigh_dir: &str,
        cache_dir: Option<&str>,
        use_jit: bool,
    ) -> Result<Self, FfiError> {
        let sandbox = global_sandbox_mode();
        if use_jit {
            check_jit_allowed(sandbox)?;
        }
        let norm = board.trim();
        let mut machine = match norm {
            "aarch64_virt" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_cached(sleigh_dir, cache_dir, "AARCH64:LE:64:v8A", Some("default"))?;
                aarch64_virt(dec)
            }
            "riscv64_virt" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_cached(sleigh_dir, cache_dir, "RISCV:LE:64:default", Some("gcc"))?;
                riscv64_virt(dec)
            }
            "arm_virt" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_cached(sleigh_dir, cache_dir, "ARM:LE:32:v7", Some("default"))?;
                arm_virt(dec)
            }
            "cortex_m33_tz" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_cached(sleigh_dir, cache_dir, "ARM:LE:32:Cortex", Some("default"))?;
                cortex_m33_tz(dec)
            }
            "x86_64_pc" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_cached(sleigh_dir, cache_dir, "x86:LE:64:default", Some("gcc"))?;
                x86_64_pc(dec)
            }
            "dual_chip_soc" => {
                let ap: Arc<dyn Decoder> =
                    load_isa_cached(sleigh_dir, cache_dir, "AARCH64:LE:64:v8A", Some("default"))?;
                let cp: Arc<dyn Decoder> =
                    load_isa_cached(sleigh_dir, cache_dir, "RISCV:LE:64:default", Some("gcc"))?;
                dual_chip_soc(ap, cp)
            }
            other => {
                return Err(FfiError::invalid_arg(format!(
                    "unsupported board `{other}` (expected aarch64_virt, riscv64_virt, arm_virt, cortex_m33_tz, x86_64_pc, dual_chip_soc)"
                )));
            }
        }
        .map_err(|err| FfiError::runtime_error(format!("build board `{norm}`: {err}")))?;
        if use_jit {
            check_jit_allowed(sandbox)?;
            for id in machine.chip_ids() {
                if let Some(chip) = machine.chip_mut(id) {
                    chip.set_use_jit(true)
                        .map_err(|err| FfiError::runtime_error(format!("enable JIT: {err}")))?;
                }
            }
        }
        Ok(Self {
            machine,
            board: Some(norm.to_owned()),
            sandbox,
            custom_mmio_chips: BTreeSet::new(),
        })
    }

    fn chip_ref(&self, chip_id: u32) -> Result<&Chip, FfiError> {
        let cid = to_chip_id(chip_id)?;
        self.machine
            .chip(cid)
            .ok_or_else(|| FfiError::not_found(format!("unknown chip_id {chip_id}")))
    }

    fn chip_mut(&mut self, chip_id: u32) -> Result<&mut Chip, FfiError> {
        let cid = to_chip_id(chip_id)?;
        self.machine
            .chip_mut(cid)
            .ok_or_else(|| FfiError::not_found(format!("unknown chip_id {chip_id}")))
    }

    /// Add a new chip backed by a cached SLEIGH ISA.
    pub(crate) fn add_chip(
        &mut self,
        chip_id: u32,
        name: &str,
        sleigh_dir: &str,
        lang_id: &str,
        opts_json: Option<&str>,
    ) -> Result<(), FfiError> {
        if name.trim().is_empty() {
            return Err(FfiError::invalid_arg("`name` must not be empty"));
        }
        let parsed: FfiAddChipOptions = parse_opt_dto(opts_json, "opts_json")?;
        let cid = to_chip_id(chip_id)?;
        let mut cfg = ChipConfig::new(cid, name.trim());
        let cache_dir = parsed.cache_dir.filter(|s| !s.is_empty());
        let cspec = parsed.cspec.filter(|s| !s.is_empty());
        if let Some(hz) = parsed.clock_hz {
            cfg.clock_hz = hz.max(1);
        }
        if let Some(jit) = parsed.use_jit {
            if jit {
                check_jit_allowed(self.sandbox)?;
            }
            cfg.use_jit = jit;
        }
        if let Some(sec) = parsed.security {
            cfg.initial_security = parse_security(&sec)?;
        }
        if let Some(vec_addr) = parsed.irq_vector {
            cfg.irq_vector = Some(vec_addr);
        }
        let isa: Arc<CompiledIsa> =
            load_isa_cached(sleigh_dir, cache_dir.as_deref(), lang_id, cspec.as_deref())?;
        let dec: Arc<dyn Decoder> = isa;
        let chip = Chip::new(cfg, dec)
            .map_err(|err| FfiError::runtime_error(format!("create chip `{name}`: {err}")))?;
        self.machine
            .add_chip(chip)
            .map_err(|err| FfiError::runtime_error(format!("add chip `{name}`: {err}")))
    }

    pub(crate) fn chip_ids_json(&self) -> Result<String, FfiError> {
        let ids: Vec<u32> = self
            .machine
            .chip_ids()
            .into_iter()
            .map(chip_id_u32)
            .collect();
        encode_dto(&FfiChipIdsReport {
            chip_ids: ids,
            board: &self.board,
        })
    }

    pub(crate) fn chip_map_ram(
        &mut self,
        chip_id: u32,
        base: u64,
        size: u64,
        perms: u32,
    ) -> Result<(), FfiError> {
        validate_mem_range(base, size)?;
        let pp = decode_page_perms(perms)?;
        let chip = self.chip_mut(chip_id)?;
        check_total_mapped_pages(chip.emu().mmu().mapped_page_count(), base, size)?;
        chip.map_ram(base, size, pp)
            .map_err(|err| FfiError::runtime_error(format!("chip map_ram: {err}")))
    }

    pub(crate) fn chip_read_ram(
        &mut self,
        chip_id: u32,
        addr: u64,
        len: usize,
    ) -> Result<Vec<u8>, FfiError> {
        let mut buf = vec![0u8; len];
        if len > 0 {
            let chip = self.chip_mut(chip_id)?;
            chip.read_ram(addr, &mut buf)
                .map_err(|err| FfiError::runtime_error(format!("chip read_ram: {err}")))?;
        }
        Ok(buf)
    }

    pub(crate) fn chip_write_ram(
        &mut self,
        chip_id: u32,
        addr: u64,
        data: &[u8],
    ) -> Result<(), FfiError> {
        if !data.is_empty() {
            let chip = self.chip_mut(chip_id)?;
            chip.load_bytes(addr, data)
                .map_err(|err| FfiError::runtime_error(format!("chip write_ram: {err}")))?;
        }
        Ok(())
    }

    pub(crate) fn chip_reg_read(&self, chip_id: u32, name: &str) -> Result<u128, FfiError> {
        let chip = self.chip_ref(chip_id)?;
        chip.emu()
            .get_reg(name)
            .map_err(|err| FfiError::not_found(format!("chip reg_read `{name}`: {err}")))
    }

    pub(crate) fn chip_reg_write(
        &mut self,
        chip_id: u32,
        name: &str,
        val: u128,
    ) -> Result<(), FfiError> {
        let chip = self.chip_mut(chip_id)?;
        chip.emu_mut()
            .set_reg(name, val)
            .map_err(|err| FfiError::not_found(format!("chip reg_write `{name}`: {err}")))
    }

    pub(crate) fn chip_get_pc(&self, chip_id: u32) -> Result<u64, FfiError> {
        Ok(self.chip_ref(chip_id)?.emu().pc().offset)
    }

    pub(crate) fn chip_set_pc(&mut self, chip_id: u32, pc: u64) -> Result<(), FfiError> {
        let chip = self.chip_mut(chip_id)?;
        let sp = chip.default_space();
        chip.emu_mut().set_pc(Address::new(sp, pc));
        Ok(())
    }

    pub(crate) fn chip_set_jit(&mut self, chip_id: u32, enable: bool) -> Result<(), FfiError> {
        if enable {
            check_jit_allowed(self.sandbox)?;
        }
        let chip = self.chip_mut(chip_id)?;
        chip.set_use_jit(enable)
            .map_err(|err| FfiError::runtime_error(format!("chip set_jit: {err}")))
    }

    pub(crate) fn chip_set_halted(&mut self, chip_id: u32, halted: bool) -> Result<(), FfiError> {
        let chip = self.chip_mut(chip_id)?;
        chip.set_halted(halted);
        Ok(())
    }

    pub(crate) fn chip_raise_irq(&mut self, chip_id: u32, irq: u32) -> Result<(), FfiError> {
        let cid = to_chip_id(chip_id)?;
        self.machine
            .deliver_irq(cid, irq)
            .map_err(|err| FfiError::runtime_error(format!("deliver_irq: {err}")))
    }

    pub(crate) fn chip_map_peripheral(
        &mut self,
        chip_id: u32,
        base: u64,
        dev: Box<dyn Peripheral>,
    ) -> Result<(), FfiError> {
        let chip = self.chip_mut(chip_id)?;
        chip.map_peripheral(base, dev)
            .map_err(|err| FfiError::runtime_error(format!("map_peripheral: {err}")))?;
        let _inserted = self.custom_mmio_chips.insert(chip_id);
        Ok(())
    }

    pub(crate) fn chip_reset(&mut self, chip_id: u32) -> Result<(), FfiError> {
        let chip = self.chip_mut(chip_id)?;
        chip.reset()
            .map_err(|err| FfiError::runtime_error(format!("chip reset: {err}")))
    }

    pub(crate) fn chip_reset_with_options(
        &mut self,
        chip_id: u32,
        opts_json: Option<&str>,
    ) -> Result<(), FfiError> {
        let _exists = self.chip_ref(chip_id)?;
        let cid = to_chip_id(chip_id)?;
        let opts = parse_core_reset_options(opts_json)?;
        self.machine
            .reset_chip(cid, &opts)
            .map_err(|err| FfiError::runtime_error(format!("chip reset_ex: {err}")))
    }

    fn read_board_uart(&self, chip_id: u32) -> Option<String> {
        let cid = match to_chip_id(chip_id) {
            Ok(id) => id,
            Err(_ov) => return None,
        };
        match self.board.as_deref() {
            Some("aarch64_virt" | "dual_chip_soc") => {
                read_pl011_tx(&self.machine, cid, aarch64_virt_map::UART_BASE)
            }
            Some("arm_virt") => read_pl011_tx(&self.machine, cid, arm_virt_map::UART_BASE),
            Some("riscv64_virt") => {
                read_uart16550_tx(&self.machine, cid, riscv64_virt_map::UART_BASE)
            }
            Some("x86_64_pc") => read_x86_com1_tx(&self.machine, cid),
            _ => None,
        }
    }

    pub(crate) fn chip_info_json(&self, chip_id: u32) -> Result<String, FfiError> {
        let chip = self.chip_ref(chip_id)?;
        let mappings: Vec<FfiBusMappingInfo> = chip
            .bus()
            .mappings_info()
            .into_iter()
            .map(|m| FfiBusMappingInfo {
                base: m.base,
                size: m.size,
                name: m.name,
                fidelity: format!("{}", m.fidelity),
            })
            .collect();
        let uart = self.read_board_uart(chip_id);
        let priv_level = chip.priv_level();
        let stateless_mmio_warning = if self.custom_mmio_chips.contains(&chip_id) {
            Some(STATELESS_MMIO_WARNING)
        } else {
            None
        };
        encode_dto(&FfiChipInfoReport {
            id: chip.id().0,
            name: chip.name(),
            arch: format!("{}", chip.emu().isa_info().arch),
            clock_hz: chip.clock_hz(),
            pc: chip.emu().pc().offset,
            icount: chip.emu().icount(),
            cycles: chip.cycles(),
            halted: chip.is_halted(),
            security: format!("{}", chip.security()),
            priv_level,
            state_digest: encode_hex(&chip.state_digest()),
            mappings,
            uart_tx: uart,
            stateless_mmio_warning,
        })
    }

    /// Collect structured [`gndli_agent::gndli_system::CoreIntrospection`] for `chip_id`.
    pub(crate) fn chip_introspect_json(
        &self,
        chip_id: u32,
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        let cid = to_chip_id(chip_id)?;
        let parsed: FfiChipIntrospectOptions = parse_opt_dto(opts_json, "opts_json")?;
        let reg_names = parsed.regs.unwrap_or_default();
        let reg_refs: Vec<&str> = reg_names.iter().map(String::as_str).collect();
        let report = self
            .machine
            .introspect_chip(cid, &reg_refs)
            .map_err(|err| FfiError::not_found(format!("chip introspect: {err}")))?;
        encode_dto(&report)
    }

    /// Run a conservative `kmemleak` pointer scan over `chip_id`'s memory and return JSON.
    pub(crate) fn chip_scan_kmemleak_json(
        &self,
        chip_id: u32,
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        let chip = self.chip_ref(chip_id)?;
        let parsed: FfiKmemleakScanOptions = parse_opt_dto(opts_json, "opts_json")?;
        let default_ptr_bytes = if chip.emu().isa_info().addr_bits <= ADDR_BITS_32_MAX {
            PTR_BYTES_32
        } else {
            PTR_BYTES_64
        };
        let ptr_bytes = match parsed.ptr_bytes {
            None => default_ptr_bytes,
            Some(PTR_BYTES_32) => PTR_BYTES_32,
            Some(PTR_BYTES_64) => PTR_BYTES_64,
            Some(other) => {
                return Err(FfiError::invalid_arg(format!(
                    "invalid `ptr_bytes` {other} (expected 4 or 8)"
                )));
            }
        };
        if parsed.allocs.len() > MAX_KMEMLEAK_ALLOCS {
            return Err(FfiError::too_large(format!(
                "`allocs` count {} exceeds maximum {MAX_KMEMLEAK_ALLOCS}",
                parsed.allocs.len()
            )));
        }
        if parsed.roots.len() > MAX_KMEMLEAK_ALLOCS {
            return Err(FfiError::too_large(format!(
                "`roots` count {} exceeds maximum {MAX_KMEMLEAK_ALLOCS}",
                parsed.roots.len()
            )));
        }
        let mut tracker = KmemleakTracker::with_endian(ptr_bytes, chip.emu().isa_info().endian);
        for spec in parsed.allocs {
            let addr = spec.addr.into_u64_basic("allocs[].addr")?;
            let alloc_pc = match spec.alloc_pc {
                Some(pc) => pc.into_u64_basic("allocs[].alloc_pc")?,
                None => 0,
            };
            if !tracker.alloc(addr, spec.size, alloc_pc, spec.min_count) {
                return Err(FfiError::invalid_arg(format!(
                    "invalid kmemleak allocation at {addr:#x} (size={})",
                    spec.size
                )));
            }
        }
        for root in parsed.roots {
            let start = root.start.into_u64_basic("roots[].start")?;
            if root.len == 0 || start.checked_add(root.len).is_none() {
                return Err(FfiError::invalid_arg(format!(
                    "invalid kmemleak root span [{start:#x}, +{:#x})",
                    root.len
                )));
            }
            tracker.add_root(start, root.len);
        }
        let mut reg_roots = Vec::with_capacity(parsed.reg_roots.len());
        for raw in parsed.reg_roots {
            reg_roots.push(raw.into_u64_basic("reg_roots[]")?);
        }
        let report = if parsed.virtual_mode.unwrap_or(false) {
            chip.scan_kmemleak_virtual(&tracker, &reg_roots)
        } else {
            chip.scan_kmemleak(&tracker, &reg_roots)
        };
        encode_dto(&report)
    }

    fn resolve_boot_arch(&self, explicit: Option<&str>) -> Result<LinuxBootArch, FfiError> {
        if let Some(raw) = explicit {
            return LinuxBootArch::parse(raw);
        }
        if let Some(board) = self.board.as_deref() {
            return match board {
                "aarch64_virt" | "dual_chip_soc" => Ok(LinuxBootArch::Aarch64),
                "riscv64_virt" => Ok(LinuxBootArch::Riscv64),
                "arm_virt" => Ok(LinuxBootArch::Arm),
                "x86_64_pc" => Ok(LinuxBootArch::X86_64),
                other => Err(FfiError::invalid_arg(format!(
                    "board `{other}` does not support Linux kernel boot"
                ))),
            };
        }
        let chip0 = self.chip_ref(0)?;
        match chip0.emu().isa_info().arch {
            ArchId::Aarch64 => Ok(LinuxBootArch::Aarch64),
            ArchId::Riscv64 => Ok(LinuxBootArch::Riscv64),
            ArchId::Arm => Ok(LinuxBootArch::Arm),
            ArchId::X86_64 => Ok(LinuxBootArch::X86_64),
            other => Err(FfiError::invalid_arg(format!(
                "chip 0 arch `{other}` does not support Linux kernel boot"
            ))),
        }
    }

    fn infer_ram_size(&self, ram_base: u64) -> u64 {
        let Ok(chip0) = self.chip_ref(0) else {
            return DEFAULT_RAM_SIZE;
        };
        let mut best = 0u64;
        for &(base, size, _perms) in chip0.ram_ranges() {
            if base == ram_base && size > best {
                best = size;
            }
        }
        if best > 0 {
            best
        } else {
            chip0
                .ram_ranges()
                .iter()
                .map(|&(_b, s, _p)| s)
                .max()
                .unwrap_or(DEFAULT_RAM_SIZE)
        }
    }

    /// Load a Linux kernel image (plus optional initrd and boot options) onto chip 0.
    pub(crate) fn boot_linux(
        &mut self,
        image: &[u8],
        initrd: Option<&[u8]>,
        opts_json: Option<&str>,
    ) -> Result<String, FfiError> {
        let parsed: FfiBootLinuxOptions = parse_opt_dto(opts_json, "opts_json")?;
        let boot_arch = self.resolve_boot_arch(parsed.arch.as_deref())?;
        let cmdline = parsed.cmdline.unwrap_or_default();
        let ram_base = match parsed.ram_base {
            Some(addr) => addr.into_u64_basic("ram_base")?,
            None => boot_arch.default_ram_base(),
        };
        if boot_arch == LinuxBootArch::X86_64 && ram_base != 0 {
            return Err(FfiError::invalid_arg(
                "non-zero `ram_base` override is not supported for `x86_64` Linux boot",
            ));
        }
        let ram_size = match parsed.ram_size {
            Some(sz) => sz.into_u64_basic("ram_size")?,
            None => self.infer_ram_size(ram_base),
        };
        if ram_size == 0 || ram_base.checked_add(ram_size).is_none() {
            return Err(FfiError::invalid_arg(format!(
                "invalid Linux RAM range [{ram_base:#x}, +{ram_size:#x})"
            )));
        }
        let boot_el2 = parsed.boot_el2.unwrap_or(false);
        if boot_el2 && boot_arch != LinuxBootArch::Aarch64 {
            return Err(FfiError::invalid_arg(
                "`boot_el2` is only supported for `aarch64` Linux boot",
            ));
        }
        let num_cpus = parsed.num_cpus.unwrap_or(1);
        if num_cpus == 0 || num_cpus > MAX_AARCH64_SMP_CPUS {
            return Err(FfiError::invalid_arg(format!(
                "`num_cpus` must be in 1..={MAX_AARCH64_SMP_CPUS}"
            )));
        }
        if num_cpus > 1 && boot_arch != LinuxBootArch::Aarch64 {
            return Err(FfiError::invalid_arg(
                "`num_cpus > 1` is only supported for `aarch64` Linux boot",
            ));
        }

        let info = match boot_arch {
            LinuxBootArch::Aarch64 => {
                if num_cpus > 1 {
                    load_aarch64_linux_smp(
                        &mut self.machine,
                        image,
                        &cmdline,
                        initrd,
                        PhysRange {
                            base: ram_base,
                            size: ram_size,
                        },
                        boot_el2,
                        num_cpus,
                    )
                } else {
                    load_aarch64_linux(
                        &mut self.machine,
                        image,
                        &cmdline,
                        initrd,
                        ram_base,
                        ram_size,
                        boot_el2,
                    )
                }
            }
            LinuxBootArch::Riscv64 => load_riscv64_linux(
                &mut self.machine,
                image,
                &cmdline,
                initrd,
                ram_base,
                ram_size,
            )
            .map(|(boot_info, _sbi_log)| boot_info),
            LinuxBootArch::Arm => load_arm_linux(
                &mut self.machine,
                image,
                &cmdline,
                initrd,
                ram_base,
                ram_size,
            ),
            LinuxBootArch::X86_64 => {
                load_x86_64_linux(&mut self.machine, image, &cmdline, initrd, ram_size)
            }
        }
        .map_err(|err| match err {
            SysError::InvalidConfig(msg) => FfiError::invalid_arg(format!("boot_linux: {msg}")),
            SysError::UnknownChip(cid) => {
                FfiError::not_found(format!("boot_linux: unknown chip {cid}"))
            }
            other => FfiError::runtime_error(format!("boot_linux: {other}")),
        })?;

        encode_dto(&FfiBootLinuxReport {
            arch: boot_arch.as_str(),
            num_cpus,
            entry_pc: info.entry_pc,
            kernel_addr: info.kernel_addr,
            kernel_size: info.kernel_size,
            boot_param_addr: info.boot_param_addr,
            initrd_range: info.initrd_range.map(|(start, end)| [start, end]),
        })
    }

    pub(crate) fn check_no_jit_if_secure(&mut self) -> Result<(), FfiError> {
        if effective_sandbox_mode(self.sandbox).is_secure() {
            for id in self.machine.chip_ids() {
                if let Some(chip) = self.machine.chip_mut(id)
                    && chip.jit_mut().is_some()
                {
                    return Err(FfiError::policy_denied(
                        "JIT execution is forbidden in Secure sandbox mode",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn chip_step(&mut self, chip_id: u32, insns: u64) -> Result<String, FfiError> {
        let cid = to_chip_id(chip_id)?;
        if effective_sandbox_mode(self.sandbox).is_secure()
            && self
                .machine
                .chip_mut(cid)
                .is_some_and(|c| c.jit_mut().is_some())
        {
            return Err(FfiError::policy_denied(
                "JIT execution is forbidden in Secure sandbox mode",
            ));
        }
        let exit = self
            .machine
            .step_chip(cid, insns)
            .map_err(|err| FfiError::runtime_error(format!("chip step: {err}")))?;
        let chip = self.chip_ref(chip_id)?;
        format_step_exit(
            &exit,
            chip.emu().pc().offset,
            chip.emu().icount(),
            chip.cycles(),
        )
    }

    pub(crate) fn run_quanta(&mut self, max_quanta: u64) -> Result<String, FfiError> {
        self.check_no_jit_if_secure()?;
        let rep = self
            .machine
            .run_quanta(max_quanta)
            .map_err(|err| FfiError::runtime_error(format!("run_quanta: {err}")))?;
        format_run_report(&rep)
    }

    pub(crate) fn reset(&mut self) -> Result<(), FfiError> {
        self.machine
            .reset()
            .map_err(|err| FfiError::runtime_error(format!("machine reset: {err}")))
    }

    pub(crate) fn state_digest(&self) -> [u8; 32] {
        self.machine.state_digest()
    }

    fn identity(&self) -> MachineIdentity {
        let mut ids = self.machine.chip_ids();
        ids.sort_by_key(|id| id.0);
        let mut chips = Vec::with_capacity(ids.len());
        for cid in ids {
            if let Some(chip) = self.machine.chip(cid) {
                chips.push(ChipIdentity {
                    chip_id: chip_id_u32(cid),
                    name: chip.name().to_owned(),
                    clock_hz: chip.clock_hz(),
                    spec_digest: chip.emu().spec_digest(),
                    language_id: chip.emu().isa_info().language_id.clone(),
                });
            }
        }
        MachineIdentity {
            board: self.board.clone(),
            quantum_ps: self.machine.time().quantum_ps(),
            chips,
        }
    }

    fn verify_identity(&self, expected: &MachineIdentity, label: &str) -> Result<(), FfiError> {
        let actual = self.identity();
        if *expected != actual {
            return Err(FfiError::invalid_arg(format!(
                "{label} identity ({}) does not match machine ({})",
                expected.describe(),
                actual.describe()
            )));
        }
        Ok(())
    }

    pub(crate) fn snapshot(&mut self) -> Result<TaggedMachineSnapshot, FfiError> {
        let identity = self.identity();
        let snap = self
            .machine
            .snapshot()
            .map_err(|err| FfiError::runtime_error(format!("machine snapshot: {err}")))?;
        Ok(TaggedMachineSnapshot { identity, snap })
    }

    pub(crate) fn restore(&mut self, tagged: &TaggedMachineSnapshot) -> Result<(), FfiError> {
        self.verify_identity(&tagged.identity, "snapshot")?;
        self.machine
            .restore(&tagged.snap)
            .map_err(|err| FfiError::runtime_error(format!("machine restore: {err}")))
    }

    pub(crate) fn start_ttd(
        &mut self,
        checkpoint_interval: u64,
    ) -> Result<TaggedMachineTtd, FfiError> {
        let identity = self.identity();
        let session = self
            .machine
            .start_ttd(checkpoint_interval)
            .map_err(|err| FfiError::runtime_error(format!("start_ttd: {err}")))?;
        Ok(TaggedMachineTtd { identity, session })
    }

    pub(crate) fn machine_mut(&mut self) -> &mut Machine {
        &mut self.machine
    }
}

/// Parse an optional JSON object into [`CoreResetOptions`], rejecting unknown keys.
fn parse_core_reset_options(opts_json: Option<&str>) -> Result<CoreResetOptions, FfiError> {
    let parsed: FfiChipResetOptions = parse_opt_dto(opts_json, "opts_json")?;
    let mut opts = CoreResetOptions::default();
    if let Some(epc) = parsed.entry_pc {
        let raw = epc.into_u128("entry_pc")?;
        let pc = u64::try_from(raw)
            .map_err(|_ov| FfiError::invalid_arg("`entry_pc` exceeds 64-bit address range"))?;
        opts.entry_pc = Some(pc);
    }
    if let Some(cr) = parsed.clear_registers {
        opts.clear_registers = cr;
    }
    if let Some(rp) = parsed.reset_peripherals {
        opts.reset_peripherals = rp;
    }
    if let Some(fj) = parsed.flush_jit {
        opts.flush_jit = fj;
    }
    if let Some(sec) = parsed.reset_security {
        opts.reset_security = Some(parse_security(&sec)?);
    }
    if let Some(priv_opt) = parsed.reset_priv_level {
        if let Some(raw) = priv_opt
            && raw > MAX_PRIV_LEVEL
        {
            return Err(FfiError::invalid_arg(
                "`reset_priv_level` must be 0..=3 or null",
            ));
        }
        opts.reset_priv_level = Some(priv_opt);
    }
    if let Some(init_regs) = parsed.init_regs {
        let mut regs = Vec::new();
        match init_regs {
            FfiInitRegs::List(list) => {
                for entry in list {
                    if entry.name.trim().is_empty() {
                        return Err(FfiError::invalid_arg(
                            "`init_regs` entry requires a non-empty string `name`",
                        ));
                    }
                    regs.push(RegInit {
                        name: entry.name,
                        value: entry.value.into_u128("init_regs[].value")?,
                    });
                }
            }
            FfiInitRegs::Map(map) => {
                for (name, raw) in map {
                    if name.trim().is_empty() {
                        return Err(FfiError::invalid_arg(
                            "`init_regs` register name must not be empty",
                        ));
                    }
                    regs.push(RegInit {
                        name,
                        value: raw.into_u128("init_regs")?,
                    });
                }
            }
        }
        opts.init_regs = regs;
    }
    Ok(opts)
}

/// Format [`TaggedMachineTtd`] cursor/range metadata as JSON.
pub(crate) fn ttd_info_json(ttd: &TaggedMachineTtd) -> Result<String, FfiError> {
    let sess = &ttd.session;
    encode_dto(&FfiTtdInfoReport {
        min_time_ps: sess.min_time().as_ps().min(u128::from(u64::MAX)) as u64,
        max_time_ps: sess.max_time().as_ps().min(u128::from(u64::MAX)) as u64,
        current_time_ps: sess.current_time().as_ps().min(u128::from(u64::MAX)) as u64,
        current_quantum: sess.current_quantum(),
        max_quantum: sess.max_quantum(),
        checkpoint_count: sess.checkpoint_count(),
    })
}

/// Record `max_quanta` on `ttd` against `machine` and return JSON run report.
pub(crate) fn ttd_record(
    ttd: &mut TaggedMachineTtd,
    machine: &mut FfiMachine,
    max_quanta: u64,
) -> Result<String, FfiError> {
    machine.verify_identity(&ttd.identity, "TTD session")?;
    machine.check_no_jit_if_secure()?;
    let rep = ttd
        .session
        .record_quanta(machine.machine_mut(), max_quanta)
        .map_err(|err| FfiError::runtime_error(format!("ttd record: {err}")))?;
    format_run_report(&rep)
}

/// Seek `ttd` and `machine` to `target_ps` and return JSON run report.
pub(crate) fn ttd_seek(
    ttd: &mut TaggedMachineTtd,
    machine: &mut FfiMachine,
    target_ps: u64,
) -> Result<String, FfiError> {
    machine.verify_identity(&ttd.identity, "TTD session")?;
    machine.check_no_jit_if_secure()?;
    let rep = ttd
        .session
        .seek_time(machine.machine_mut(), SimTime(u128::from(target_ps)))
        .map_err(|err| FfiError::runtime_error(format!("ttd seek: {err}")))?;
    format_run_report(&rep)
}
