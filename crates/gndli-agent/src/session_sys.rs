//! Full-system board builders (with optional `use_jit`) and GDB RSP TCP server helpers.

#[cfg(not(target_arch = "wasm32"))]
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;

use gndli_core::{Address, ArchId, Endianness};
#[cfg(not(target_arch = "wasm32"))]
use gndli_emu::LinuxUserEnv;
use gndli_emu::PagePerm;
use gndli_sleigh::Decoder;
#[cfg(not(all(feature = "dynamic-plugins", not(target_family = "wasm"))))]
use gndli_system::GNDLI_PLUGIN_ABI_V1;
#[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
use gndli_system::Peripheral;
use gndli_system::boot::load_aarch64_linux_smp;
#[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
use gndli_system::load_trusted_dynamic_plugin;
use gndli_system::sys_sanitizers::{SysSanitizerConfig, SysSanitizerReport};
use gndli_system::{
    Aarch64El3, ArmGenericTimer, Chip, ChipConfig, ChipId, DEFAULT_MAX_STREAM_ID, DEFAULT_RAM_SIZE,
    DEFAULT_SHARED_SRAM_SIZE, ExceptionLevel, GicV3, Machine, Nvic, PhysRange, Pl011Uart,
    RiscvClint, Sau, SecurityState, SharedSmmu, SharedSram, SmmuV3, Uart16550, WorldRuntime,
    aarch64_virt, aarch64_virt_el2_with_ram, aarch64_virt_map, arm_virt, arm_virt_map,
    cortex_m33_map, cortex_m33_tz, dual_chip_map, dual_chip_soc, ipc_mailbox_pair, load_arm_linux,
    load_riscv64_linux, load_x86_64_linux, read_pl011_tx, read_uart16550_tx, read_x86_com1_tx,
    riscv64_virt, riscv64_virt_map, x86_64_pc, x86_64_pc_map,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_system::{GdbServer, GdbXmlMode, TcpGdbServer, gdb::MonitorHandler};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
#[cfg(not(target_arch = "wasm32"))]
use crate::error::SANDBOX_VIOLATION_PREFIX;
use crate::session::{SessionInner, load_isa_into_cache};
#[cfg(not(target_arch = "wasm32"))]
use crate::session_emu::EmuRunRequest;
use crate::session_emu::SysBootRequest;
#[cfg(not(target_arch = "wasm32"))]
use crate::session_emu::{populate_emu_from_request, resolve_emu_isa};
pub use crate::session_sys_interactive::{
    SysInputBatch, SysInteractiveConfig, SysInteractiveHooks, SysKeyEvent, SysPointerEvent,
    SysPointerKind, SysSliceStatus,
};
pub(crate) use crate::session_sys_interactive::{board_virtio_slots, run_sys_boot_interactive};

/// Construct one of the supported full-system boards, enabling Tier-1/2 JIT on each
/// chip when `use_jit` is `true`.
pub(crate) fn build_board_machine(
    inner: &mut SessionInner,
    board: &str,
    use_jit: bool,
) -> Result<(Machine, u64, bool), AgentError> {
    if !use_jit {
        return match board {
            "aarch64_virt" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
                Ok((aarch64_virt(dec)?, aarch64_virt_map::RAM_BASE, false))
            }
            "aarch64_virt_el2" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
                Ok((
                    aarch64_virt_el2_with_ram(dec, DEFAULT_RAM_SIZE)?,
                    aarch64_virt_map::RAM_BASE,
                    false,
                ))
            }
            "arm_virt" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_into_cache(inner, ArchId::Arm, Endianness::Little)?;
                Ok((arm_virt(dec)?, arm_virt_map::RAM_BASE, false))
            }
            "riscv64_virt" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_into_cache(inner, ArchId::Riscv64, Endianness::Little)?;
                Ok((riscv64_virt(dec)?, riscv64_virt_map::RAM_BASE, false))
            }
            "cortex_m33_tz" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_into_cache(inner, ArchId::Thumb, Endianness::Little)?;
                Ok((cortex_m33_tz(dec)?, cortex_m33_map::FLASH_BASE, false))
            }
            "dual_chip_soc" => {
                let ap_dec: Arc<dyn Decoder> =
                    load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
                let cp_dec: Arc<dyn Decoder> =
                    load_isa_into_cache(inner, ArchId::Riscv64, Endianness::Little)?;
                Ok((
                    dual_chip_soc(ap_dec, cp_dec)?,
                    aarch64_virt_map::RAM_BASE,
                    true,
                ))
            }
            "x86_64_pc" => {
                let dec: Arc<dyn Decoder> =
                    load_isa_into_cache(inner, ArchId::X86_64, Endianness::Little)?;
                Ok((x86_64_pc(dec)?, x86_64_pc_map::RAM_BASE, false))
            }
            other => Err(AgentError::UnsupportedBoard(other.to_string())),
        };
    }

    match board {
        "aarch64_virt" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
            let mut machine = Machine::new();
            let mut cfg = ChipConfig::new(ChipId(0), "ap0");
            cfg.use_jit = true;
            let mut chip = Chip::new(cfg, dec)?;
            chip.map_ram(
                aarch64_virt_map::RAM_BASE,
                DEFAULT_RAM_SIZE,
                PagePerm::RWX | PagePerm::INIT,
            )?;
            let gic = GicV3::new("gicv3");
            let gicr = gic.redistributor();
            chip.map_peripheral(aarch64_virt_map::GICD_BASE, Box::new(gic))?;
            chip.map_peripheral(aarch64_virt_map::GICR_BASE, Box::new(gicr))?;
            chip.set_gic_base(Some(aarch64_virt_map::GICD_BASE));
            chip.map_peripheral(
                aarch64_virt_map::UART_BASE,
                Box::new(Pl011Uart::new("pl011", Some(aarch64_virt_map::UART_IRQ))),
            )?;
            chip.map_peripheral(
                aarch64_virt_map::TIMER_BASE,
                Box::new(ArmGenericTimer::new(
                    "arm-generic-timer",
                    100_000_000,
                    aarch64_virt_map::TIMER_IRQ,
                )),
            )?;
            let smmu = SharedSmmu::new("smmu0", DEFAULT_MAX_STREAM_ID);
            chip.map_peripheral(
                aarch64_virt_map::SMMU_BASE,
                Box::new(smmu.share_named("smmu0-mmio")),
            )?;
            chip.set_el3(Some(Aarch64El3::new(
                ExceptionLevel::El1,
                SecurityState::NonSecure,
            )));
            let space = chip.default_space();
            chip.emu_mut()
                .set_pc(Address::new(space, aarch64_virt_map::RAM_BASE));
            machine.add_chip(chip)?;
            machine.add_shared_smmu("smmu0", smmu);
            Ok((machine, aarch64_virt_map::RAM_BASE, false))
        }
        "aarch64_virt_el2" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
            let mut machine = aarch64_virt_el2_with_ram(dec, DEFAULT_RAM_SIZE)?;
            if let Some(chip) = machine.chip_mut(ChipId(0)) {
                chip.set_use_jit(true)?;
            }
            Ok((machine, aarch64_virt_map::RAM_BASE, false))
        }
        "riscv64_virt" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Riscv64, Endianness::Little)?;
            let mut machine = Machine::new();
            let mut cfg = ChipConfig::new(ChipId(0), "hart0");
            cfg.use_jit = true;
            let mut chip = Chip::new(cfg, dec)?;
            chip.map_ram(
                riscv64_virt_map::RAM_BASE,
                DEFAULT_RAM_SIZE,
                PagePerm::RWX | PagePerm::INIT,
            )?;
            chip.map_peripheral(
                riscv64_virt_map::CLINT_BASE,
                Box::new(RiscvClint::new("clint", 10_000_000, 1)),
            )?;
            chip.map_peripheral(
                riscv64_virt_map::UART_BASE,
                Box::new(Uart16550::new("uart0", Some(riscv64_virt_map::UART_IRQ))),
            )?;
            let space = chip.default_space();
            chip.emu_mut()
                .set_pc(Address::new(space, riscv64_virt_map::RAM_BASE));
            machine.add_chip(chip)?;
            Ok((machine, riscv64_virt_map::RAM_BASE, false))
        }
        "cortex_m33_tz" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Thumb, Endianness::Little)?;
            let mut machine = Machine::new();
            let mut cfg = ChipConfig::new(ChipId(0), "cm33");
            cfg.clock_hz = 48_000_000;
            cfg.initial_security = SecurityState::Secure;
            cfg.use_jit = true;
            let mut chip = Chip::new(cfg, dec)?;
            chip.map_ram(
                cortex_m33_map::FLASH_BASE,
                cortex_m33_map::FLASH_SIZE,
                PagePerm::RWX | PagePerm::INIT,
            )?;
            chip.map_ram(
                cortex_m33_map::SRAM_BASE,
                cortex_m33_map::SRAM_SIZE,
                PagePerm::RWX | PagePerm::INIT,
            )?;
            chip.map_peripheral(
                cortex_m33_map::UART_BASE,
                Box::new(Pl011Uart::new("pl011", Some(cortex_m33_map::UART_IRQ))),
            )?;
            chip.map_peripheral(cortex_m33_map::NVIC_BASE, Box::new(Nvic::new("nvic")))?;
            chip.set_sau(Some(Sau::new(8)));
            let space = chip.default_space();
            chip.emu_mut()
                .set_pc(Address::new(space, cortex_m33_map::FLASH_BASE));
            machine.add_chip(chip)?;
            Ok((machine, cortex_m33_map::FLASH_BASE, false))
        }
        "dual_chip_soc" => {
            let ap_dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Aarch64, Endianness::Little)?;
            let cp_dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Riscv64, Endianness::Little)?;
            let mut machine = Machine::new();
            let shared_a = SharedSram::new("shared-sram", DEFAULT_SHARED_SRAM_SIZE);
            let shared_b = shared_a.share();
            let (mbox_a, mbox_b) = ipc_mailbox_pair(
                "ipc-mbox",
                32,
                Some(dual_chip_map::AP_MAILBOX_IRQ),
                Some(dual_chip_map::COPROC_MAILBOX_IRQ),
            );
            let mut ap_cfg = ChipConfig::new(dual_chip_map::AP_CHIP, "ap0");
            ap_cfg.use_jit = true;
            let mut ap = Chip::new(ap_cfg, ap_dec)?;
            ap.map_ram(
                aarch64_virt_map::RAM_BASE,
                DEFAULT_RAM_SIZE,
                PagePerm::RWX | PagePerm::INIT,
            )?;
            let gic = GicV3::new("gicv3");
            let gicr = gic.redistributor();
            ap.map_peripheral(aarch64_virt_map::GICD_BASE, Box::new(gic))?;
            ap.map_peripheral(aarch64_virt_map::GICR_BASE, Box::new(gicr))?;
            ap.set_gic_base(Some(aarch64_virt_map::GICD_BASE));
            ap.map_peripheral(
                aarch64_virt_map::UART_BASE,
                Box::new(Pl011Uart::new("pl011", Some(aarch64_virt_map::UART_IRQ))),
            )?;
            ap.map_peripheral(
                aarch64_virt_map::TIMER_BASE,
                Box::new(ArmGenericTimer::new(
                    "arm-generic-timer",
                    100_000_000,
                    aarch64_virt_map::TIMER_IRQ,
                )),
            )?;
            ap.map_peripheral(dual_chip_map::SHARED_SRAM_BASE, Box::new(shared_a))?;
            ap.map_peripheral(dual_chip_map::AP_MAILBOX_BASE, Box::new(mbox_a))?;
            ap.set_el3(Some(Aarch64El3::new(
                ExceptionLevel::El1,
                SecurityState::NonSecure,
            )));
            let ap_space = ap.default_space();
            ap.emu_mut()
                .set_pc(Address::new(ap_space, aarch64_virt_map::RAM_BASE));
            machine.add_chip(ap)?;

            let mut cp_cfg = ChipConfig::new(dual_chip_map::COPROC_CHIP, "coproc1");
            cp_cfg.use_jit = true;
            let mut cp = Chip::new(cp_cfg, cp_dec)?;
            cp.map_ram(
                riscv64_virt_map::RAM_BASE,
                DEFAULT_RAM_SIZE,
                PagePerm::RWX | PagePerm::INIT,
            )?;
            cp.map_peripheral(
                riscv64_virt_map::CLINT_BASE,
                Box::new(RiscvClint::new("clint", 10_000_000, 1)),
            )?;
            cp.map_peripheral(
                riscv64_virt_map::UART_BASE,
                Box::new(Uart16550::new("uart0", Some(riscv64_virt_map::UART_IRQ))),
            )?;
            cp.map_peripheral(dual_chip_map::SHARED_SRAM_BASE, Box::new(shared_b))?;
            cp.map_peripheral(dual_chip_map::COPROC_MAILBOX_BASE, Box::new(mbox_b))?;
            let cp_space = cp.default_space();
            cp.emu_mut()
                .set_pc(Address::new(cp_space, riscv64_virt_map::RAM_BASE));
            machine.add_chip(cp)?;

            machine.add_smmu("smmu0", SmmuV3::new("smmu0", DEFAULT_MAX_STREAM_ID));
            Ok((machine, aarch64_virt_map::RAM_BASE, true))
        }
        "arm_virt" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::Arm, Endianness::Little)?;
            let mut machine = arm_virt(dec)?;
            if let Some(chip) = machine.chip_mut(ChipId(0)) {
                chip.set_use_jit(true)?;
            }
            Ok((machine, arm_virt_map::RAM_BASE, false))
        }
        "x86_64_pc" => {
            let dec: Arc<dyn Decoder> =
                load_isa_into_cache(inner, ArchId::X86_64, Endianness::Little)?;
            let mut machine = x86_64_pc(dec)?;
            if let Some(chip) = machine.chip_mut(ChipId(0)) {
                chip.set_use_jit(true)?;
            }
            Ok((machine, x86_64_pc_map::RAM_BASE, false))
        }
        other => Err(AgentError::UnsupportedBoard(other.to_string())),
    }
}

/// Maximum number of dynamic `GndliPluginV1` peripherals attached per `sys_boot` call.
const MAX_BOARD_PLUGINS: usize = 16;

#[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
fn default_plugin_mmio_base(board: &str) -> u64 {
    match board {
        "cortex_m33_tz" => 0x3000_0000,
        _ => 0x6000_0000,
    }
}

fn parse_plugin_spec(spec: &str) -> Result<(&str, Option<u64>), AgentError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(AgentError::InvalidArgument(
            "plugin specification must not be empty".to_string(),
        ));
    }
    if let Some((path_part, addr_part)) = trimmed.rsplit_once('@')
        && (addr_part.starts_with("0x") || addr_part.starts_with("0X"))
    {
        if path_part.is_empty() {
            return Err(AgentError::InvalidArgument(format!(
                "plugin specification `{spec}` is missing a file path before `@`"
            )));
        }
        let cleaned = addr_part[2..].replace('_', "");
        let addr = u64::from_str_radix(&cleaned, 16).map_err(|err| {
            AgentError::InvalidArgument(format!(
                "invalid plugin MMIO address `{addr_part}` in `{spec}`: {err}"
            ))
        })?;
        return Ok((path_part, Some(addr)));
    }
    Ok((trimmed, None))
}

/// Validate and attach requested `GndliPluginV1` dynamic peripheral plugins onto `ChipId(0)`.
///
/// Callers **must** have already enforced `SandboxMode::check_dynamic_plugins()` so this helper
/// is never reachable under `--secure`.
pub(crate) fn attach_board_plugins(
    machine: &mut Machine,
    board: &str,
    specs: &[String],
) -> Result<Vec<String>, AgentError> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    if specs.len() > MAX_BOARD_PLUGINS {
        return Err(AgentError::InvalidArgument(format!(
            "at most {MAX_BOARD_PLUGINS} dynamic plugins may be attached per machine (got {})",
            specs.len()
        )));
    }
    let mut parsed = Vec::with_capacity(specs.len());
    for spec in specs {
        let (path_str, explicit_addr) = parse_plugin_spec(spec)?;
        let path = std::path::Path::new(path_str);
        // Always reject symlinks and non-regular files (even in Standard mode).
        crate::sandbox::SandboxMode::Secure.check_regular_input(path)?;
        parsed.push((path, explicit_addr));
    }
    #[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
    {
        let mut loaded = Vec::with_capacity(parsed.len());
        let mut next_addr = default_plugin_mmio_base(board);
        for (path, explicit_addr) in parsed {
            let periph = load_trusted_dynamic_plugin(path, &[])?;
            let size = periph
                .size()
                .max(0x1000)
                .checked_next_multiple_of(0x1_0000)
                .ok_or_else(|| {
                    AgentError::InvalidArgument("plugin MMIO size overflow".to_string())
                })?;
            let name = periph.name().to_string();
            let base = explicit_addr.unwrap_or(next_addr);
            let chip0 = machine.chip_mut(ChipId(0)).ok_or_else(|| {
                AgentError::InvalidArgument(format!("board `{board}` missing ChipId(0)"))
            })?;
            chip0.map_peripheral(base, Box::new(periph))?;
            if explicit_addr.is_none() {
                next_addr = base.checked_add(size).ok_or_else(|| {
                    AgentError::InvalidArgument("plugin MMIO address space overflow".to_string())
                })?;
            }
            loaded.push(format!("{name}@{base:#x}"));
        }
        Ok(loaded)
    }
    #[cfg(not(all(feature = "dynamic-plugins", not(target_family = "wasm"))))]
    {
        let first_path = parsed[0].0;
        let _unused = (machine, board);
        Err(AgentError::Unsupported(format!(
            "dynamic plugin `{}` (GndliPluginV1 ABI v{GNDLI_PLUGIN_ABI_V1}) requires a native build with `--features dynamic-plugins`",
            first_path.display()
        )))
    }
}

/// Parsed execution mode options for a [`SysBootRequest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ParsedExecMode {
    /// Whether an AArch64 board should boot at EL2 instead of EL1.
    pub(crate) boot_el2: bool,
    /// Whether to run multiple vCPUs across OS threads via `ParallelMttcg`.
    pub(crate) use_mttcg: bool,
}

fn parse_exec_mode(board: &str, exec_mode: Option<&str>) -> Result<ParsedExecMode, AgentError> {
    let is_a64_board = matches!(board, "aarch64_virt" | "aarch64_virt_el2" | "dual_chip_soc");
    let default_el2 = board == "aarch64_virt_el2";
    let Some(raw) = exec_mode else {
        return Ok(ParsedExecMode {
            boot_el2: default_el2,
            use_mttcg: false,
        });
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(ParsedExecMode {
            boot_el2: default_el2,
            use_mttcg: false,
        });
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "mttcg" {
        return Ok(ParsedExecMode {
            boot_el2: default_el2,
            use_mttcg: true,
        });
    }
    if !is_a64_board {
        return Err(AgentError::InvalidArgument(format!(
            "exec_mode `{trimmed}` is only supported on AArch64 boards (got `{board}`)"
        )));
    }
    match lower.as_str() {
        "el2" | "hyp" | "pkvm" => Ok(ParsedExecMode {
            boot_el2: true,
            use_mttcg: false,
        }),
        "el1" | "supervisor" | "s" => Ok(ParsedExecMode {
            boot_el2: false,
            use_mttcg: false,
        }),
        other => Err(AgentError::InvalidArgument(format!(
            "unsupported exec_mode `{other}` (expected el1|el2|hyp|pkvm|mttcg)"
        ))),
    }
}

/// Validate board/kernel/SMP/DTB/exec_mode options on a [`SysBootRequest`] before loading ISAs.
pub(crate) fn validate_sys_boot_request(
    req: &SysBootRequest,
) -> Result<ParsedExecMode, AgentError> {
    let parsed = parse_exec_mode(&req.board, req.exec_mode.as_deref())?;
    let has_kernel = req.kernel.as_deref().is_some_and(|b| !b.is_empty());
    let has_dtb = req.dtb.as_deref().is_some_and(|b| !b.is_empty());
    if parsed.use_mttcg {
        #[cfg(target_arch = "wasm32")]
        {
            return Err(AgentError::Unsupported(
                "exec_mode `mttcg` requires a native host build with OS threads".to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !matches!(
            req.board.as_str(),
            "aarch64_virt" | "aarch64_virt_el2" | "arm_virt" | "riscv64_virt" | "x86_64_pc"
        ) {
            return Err(AgentError::InvalidArgument(format!(
                "exec_mode `mttcg` is unsupported on board `{}`",
                req.board
            )));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if req.num_cpus.unwrap_or(1) <= 1 {
            return Err(AgentError::InvalidArgument(
                "exec_mode `mttcg` requires `num_cpus > 1`".to_string(),
            ));
        }
    }
    if let Some(n) = req.num_cpus {
        if n == 0 || n > gndli_system::boot::MAX_AARCH64_SMP_CPUS {
            return Err(AgentError::InvalidArgument(format!(
                "num_cpus {n} out of range 1..={}",
                gndli_system::boot::MAX_AARCH64_SMP_CPUS
            )));
        }
        let is_a64 = matches!(
            req.board.as_str(),
            "aarch64_virt" | "aarch64_virt_el2" | "dual_chip_soc"
        );
        if n > 1 && !parsed.use_mttcg && (!is_a64 || !has_kernel) {
            return Err(AgentError::InvalidArgument(format!(
                "num_cpus={n} (> 1) requires `exec_mode=\"mttcg\"` or an AArch64 Linux kernel boot (got board `{}`)",
                req.board
            )));
        }
    }
    if has_dtb {
        if !has_kernel {
            return Err(AgentError::InvalidArgument(
                "custom `dtb` requires `kernel` to be specified".to_string(),
            ));
        }
        if req.board == "x86_64_pc" {
            return Err(AgentError::InvalidArgument(
                "custom `dtb` is unsupported on `x86_64_pc`".to_string(),
            ));
        }
    }
    Ok(parsed)
}

/// Load primary/coprocessor images (or Linux kernel/initrd/cmdline/dtb/SMP setup) and entry point
/// onto a constructed board machine.
pub(crate) fn load_board_images(
    machine: &mut Machine,
    req: &SysBootRequest,
    default_load: u64,
    is_dual: bool,
) -> Result<(), AgentError> {
    let boot_el2 = validate_sys_boot_request(req)?.boot_el2;
    let has_dtb = req.dtb.as_deref().is_some_and(|b| !b.is_empty());
    if let Some(ref kernel_bytes) = req.kernel
        && !kernel_bytes.is_empty()
    {
        let cmdline = req.cmdline.as_deref().unwrap_or("");
        let initrd = req.initrd.as_deref().filter(|b| !b.is_empty());
        let num_cpus = req.num_cpus.unwrap_or(1);
        let ram_size = req
            .max_ram_mb
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or(DEFAULT_RAM_SIZE);
        let (ram_base, dtb_addr) = match req.board.as_str() {
            "aarch64_virt" | "aarch64_virt_el2" | "dual_chip_soc" => {
                let info = load_aarch64_linux_smp(
                    machine,
                    kernel_bytes,
                    cmdline,
                    initrd,
                    PhysRange {
                        base: aarch64_virt_map::RAM_BASE,
                        size: ram_size,
                    },
                    boot_el2,
                    num_cpus,
                )?;
                (aarch64_virt_map::RAM_BASE, info.boot_param_addr)
            }
            "riscv64_virt" => {
                let (info, _sbi_log) = load_riscv64_linux(
                    machine,
                    kernel_bytes,
                    cmdline,
                    initrd,
                    riscv64_virt_map::RAM_BASE,
                    ram_size,
                )?;
                (riscv64_virt_map::RAM_BASE, info.boot_param_addr)
            }
            "x86_64_pc" => {
                if has_dtb {
                    return Err(AgentError::InvalidArgument(
                        "custom `dtb` is unsupported on `x86_64_pc`".to_string(),
                    ));
                }
                let _info = load_x86_64_linux(machine, kernel_bytes, cmdline, initrd, ram_size)?;
                (x86_64_pc_map::RAM_BASE, None)
            }
            "arm_virt" => {
                let info = load_arm_linux(
                    machine,
                    kernel_bytes,
                    cmdline,
                    initrd,
                    arm_virt_map::RAM_BASE,
                    ram_size,
                )?;
                (arm_virt_map::RAM_BASE, info.boot_param_addr)
            }
            other => {
                return Err(AgentError::InvalidArgument(format!(
                    "Linux kernel boot is unsupported on board `{other}`"
                )));
            }
        };
        if let Some(ref dtb_bytes) = req.dtb
            && !dtb_bytes.is_empty()
        {
            let addr = dtb_addr.ok_or_else(|| {
                AgentError::InvalidArgument(format!(
                    "board `{}` did not allocate a DTB load address for custom `dtb`",
                    req.board
                ))
            })?;
            let ram_end = ram_base.saturating_add(ram_size);
            let dtb_end = addr.checked_add(dtb_bytes.len() as u64).ok_or_else(|| {
                AgentError::InvalidArgument("custom `dtb` address overflow".to_string())
            })?;
            if dtb_end > ram_end {
                return Err(AgentError::InvalidArgument(format!(
                    "custom `dtb` ({}B at {addr:#x}) exceeds board RAM end ({ram_end:#x})",
                    dtb_bytes.len()
                )));
            }
            if let Some(chip0) = machine.chip_mut(ChipId(0)) {
                chip0.load_bytes(addr, dtb_bytes)?;
            }
        }
        if let Some(entry_override) = req.entry
            && let Some(chip0) = machine.chip_mut(ChipId(0))
        {
            let space = chip0.default_space();
            chip0.emu_mut().set_pc(Address::new(space, entry_override));
        }
        if is_dual
            && let Some(ref cp_img) = req.coproc_image
            && !cp_img.is_empty()
            && let Some(chip1) = machine.chip_mut(dual_chip_map::COPROC_CHIP)
        {
            chip1.load_bytes(riscv64_virt_map::RAM_BASE, cp_img)?;
        }
        return Ok(());
    }

    if has_dtb {
        return Err(AgentError::InvalidArgument(
            "custom `dtb` requires `kernel` to be specified".to_string(),
        ));
    }

    let load_addr = req.load_addr.unwrap_or(default_load);
    if let Some(chip0) = machine.chip_mut(ChipId(0)) {
        if matches!(
            req.board.as_str(),
            "aarch64_virt" | "aarch64_virt_el2" | "dual_chip_soc"
        ) && req
            .exec_mode
            .as_deref()
            .is_some_and(|m| !m.trim().is_empty())
        {
            let el = if boot_el2 {
                ExceptionLevel::El2
            } else {
                ExceptionLevel::El1
            };
            chip0.set_el3(Some(Aarch64El3::new(el, SecurityState::NonSecure)));
        }
        if !req.image.is_empty() {
            chip0.load_bytes(load_addr, &req.image)?;
        }
        let space = chip0.default_space();
        let entry = req.entry.unwrap_or(load_addr);
        if req.board == "cortex_m33_tz" {
            let mut ctx = chip0.emu_mut().context();
            let info = chip0.emu_mut().isa_info().clone();
            if info.set_context_field(&mut ctx, "TMode", 1).is_ok() {
                chip0.emu_mut().set_context(ctx);
            }
            chip0.emu_mut().set_pc(Address::new(space, entry & !1));
        } else {
            chip0.emu_mut().set_pc(Address::new(space, entry));
        }
    }
    if is_dual
        && let Some(ref cp_img) = req.coproc_image
        && !cp_img.is_empty()
        && let Some(chip1) = machine.chip_mut(dual_chip_map::COPROC_CHIP)
    {
        chip1.load_bytes(riscv64_virt_map::RAM_BASE, cp_img)?;
    }
    Ok(())
}

/// Collect captured UART TX buffers from a booted board machine.
pub(crate) fn collect_board_uart(machine: &Machine, board: &str) -> (String, Option<String>) {
    match board {
        "aarch64_virt" | "aarch64_virt_el2" => (
            read_pl011_tx(machine, ChipId(0), aarch64_virt_map::UART_BASE).unwrap_or_default(),
            None,
        ),
        "arm_virt" => (
            read_pl011_tx(machine, ChipId(0), arm_virt_map::UART_BASE).unwrap_or_default(),
            None,
        ),
        "riscv64_virt" => (
            read_uart16550_tx(machine, ChipId(0), riscv64_virt_map::UART_BASE).unwrap_or_default(),
            None,
        ),
        "cortex_m33_tz" => (
            read_pl011_tx(machine, ChipId(0), cortex_m33_map::UART_BASE).unwrap_or_default(),
            None,
        ),
        "dual_chip_soc" => (
            read_pl011_tx(machine, dual_chip_map::AP_CHIP, aarch64_virt_map::UART_BASE)
                .unwrap_or_default(),
            Some(
                read_uart16550_tx(
                    machine,
                    dual_chip_map::COPROC_CHIP,
                    riscv64_virt_map::UART_BASE,
                )
                .unwrap_or_default(),
            ),
        ),
        "x86_64_pc" => {
            let mmio_tx =
                read_uart16550_tx(machine, ChipId(0), x86_64_pc_map::UART_BASE).unwrap_or_default();
            let com1_tx = read_x86_com1_tx(machine, ChipId(0)).unwrap_or_default();
            let combined = match (mmio_tx.is_empty(), com1_tx.is_empty()) {
                (false, true) => mmio_tx,
                (true, false) => com1_tx,
                (true, true) => String::new(),
                (false, false) => format!("{mmio_tx}{com1_tx}"),
            };
            (combined, None)
        }
        _ => (String::new(), None),
    }
}

/// Parse a `<host:port>` or `:<port>` GDB bind specification (defaulting empty/bare `:port`
/// host to `127.0.0.1`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn parse_gdb_bind_addr(raw: &str) -> Result<(SocketAddr, bool), AgentError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 1234);
        return Ok((addr, true));
    }
    let normalized = if let Some(port) = trimmed.strip_prefix(':') {
        format!("127.0.0.1:{port}")
    } else if let Some(port) = trimmed.strip_prefix("localhost:") {
        format!("127.0.0.1:{port}")
    } else {
        trimmed.to_string()
    };
    let addr: SocketAddr = normalized.parse().map_err(|err| {
        AgentError::InvalidArgument(format!("invalid GDB bind address `{raw}`: {err}"))
    })?;
    Ok((addr, addr.ip().is_loopback()))
}

/// Bound GDB RSP server waiting to accept a single client once the `SessionInner` lock drops.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct PreparedGdb {
    machine: Machine,
    _linux_env: Option<Arc<Mutex<LinuxUserEnv>>>,
    tcp: TcpGdbServer,
    is_loopback: bool,
    enable_ttd: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl PreparedGdb {
    /// Notify `on_bound` with the listening socket, install any optional `monitor` handler, and
    /// serve one GDB RSP client in [`GdbXmlMode::GdbCompat`] mode.
    pub(crate) fn serve<F>(
        mut self,
        monitor: Option<MonitorHandler>,
        on_bound: F,
    ) -> Result<SocketAddr, AgentError>
    where
        F: FnOnce(SocketAddr, bool) -> Result<(), AgentError>,
    {
        let bound = self.tcp.bound_addr();
        on_bound(bound, self.is_loopback)?;
        let mut gdb = GdbServer::new(&mut self.machine);
        gdb.set_xml_mode(GdbXmlMode::GdbCompat);
        if self.enable_ttd {
            gdb.enable_ttd(ChipId(0), 1024)?;
        }
        if let Some(handler) = monitor {
            gdb.set_monitor_handler(handler);
        }
        let _served = self.tcp.serve_one(&mut gdb)?;
        Ok(bound)
    }
}

/// Build a single-chip user-mode `Machine` from `req` and bind a TCP GDB RSP listener.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn prepare_emu_gdb(
    inner: &mut SessionInner,
    req: &EmuRunRequest,
    bind_addr: &str,
    enable_ttd: bool,
) -> Result<PreparedGdb, AgentError> {
    if inner.sandbox_mode.is_secure() {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}GDB TCP server (emu_serve_gdb) is forbidden in --secure mode"
        )));
    }
    let (addr, is_loopback) = parse_gdb_bind_addr(bind_addr)?;
    let isa = resolve_emu_isa(inner, req.arch)?;
    let dec: Arc<dyn Decoder> = isa.clone();
    let mut cfg = ChipConfig::new(ChipId(0), "emu0");
    cfg.use_jit = req.use_jit && !enable_ttd;
    let mut chip = Chip::new(cfg, dec)?;
    let linux_env = populate_emu_from_request(inner, chip.emu_mut(), &isa, req)?;
    let mut machine = Machine::new();
    machine.add_chip(chip)?;
    let tcp = TcpGdbServer::bind(addr)?.with_xml_mode(GdbXmlMode::GdbCompat);
    Ok(PreparedGdb {
        machine,
        _linux_env: linux_env,
        tcp,
        is_loopback,
        enable_ttd,
    })
}

/// Result of booting a full-system board with one or more kernel sanitizers enabled.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SysSanitizedBootOutcome {
    /// Standard full-system boot summary.
    pub summary: crate::session_emu::SysBootSummary,
    /// Structured `KASAN`/`KMSAN`/`KTSAN`/`kmemleak` findings snapshot.
    pub sanitizers: SysSanitizerReport,
}

/// Boot a full-system board preset with `san_cfg` enabled, execute `req.quanta` quanta, run a
/// final `kmemleak` sweep when configured, and return both summary and sanitizer report.
pub(crate) fn run_sys_boot_with_sanitizers(
    inner: &mut SessionInner,
    req: SysBootRequest,
    san_cfg: SysSanitizerConfig,
) -> Result<SysSanitizedBootOutcome, AgentError> {
    crate::session_sys_safe::check_sys_request_sandbox(&req, inner.sandbox_mode)?;
    let parsed_mode = validate_sys_boot_request(&req)?;
    let ram_bytes = crate::session_sys_safe::resolve_sys_ram_bytes(&req, inner.sandbox_mode)?;
    if parsed_mode.use_mttcg {
        #[cfg(not(target_arch = "wasm32"))]
        {
            return crate::session_sys_mttcg::run_sys_boot_mttcg(
                inner,
                req,
                parsed_mode.boot_el2,
                Some(san_cfg),
            );
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(AgentError::Unsupported(
                "exec_mode `mttcg` requires a native host build with OS threads".to_string(),
            ));
        }
    }
    let quanta = req.quanta.clamp(1, 10_000);
    let (mut machine, default_load, is_dual) =
        crate::session_sys_safe::build_board_machine_with_ram(
            inner,
            &req.board,
            req.use_jit,
            ram_bytes,
        )?;
    let plugins_loaded = attach_board_plugins(&mut machine, &req.board, &req.plugins)?;
    crate::session_sys_safe::attach_sys_host_devices(&mut machine, &req, inner.sandbox_mode)?;
    load_board_images(&mut machine, &req, default_load, is_dual)?;
    let has_access_hooks =
        san_cfg.kasan.is_some() || san_cfg.kmsan_max_reports.is_some() || san_cfg.ktsan.is_some();
    let wants_kmemleak = san_cfg.kmemleak_ptr_bytes.is_some();
    let _suite = machine.enable_sanitizers(san_cfg);
    let bounded = crate::session_sys_safe::run_machine_bounded(
        &mut machine,
        quanta,
        req.max_steps,
        req.timeout_ms,
        req.record_ttd,
    )?;
    if wants_kmemleak {
        let _scans = machine.scan_kmemleak_all()?;
    }
    let sanitizers = machine.sanitizer_report()?.unwrap_or_default();
    let jit_used = req.use_jit && !has_access_hooks;
    let mut summary = crate::session_emu::finalize_sys_boot(
        inner,
        req.board,
        jit_used,
        machine,
        plugins_loaded,
        &bounded.report,
    );
    if let Some(ov) = bounded.exit_override {
        summary.exit = ov;
    }
    summary.ttd_checkpoints = bounded.ttd_checkpoints;
    Ok(SysSanitizedBootOutcome {
        summary,
        sanitizers,
    })
}

/// Boot a full-system board preset and bind a TCP GDB RSP listener (`GdbCompat` + TTD).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn prepare_sys_gdb(
    inner: &mut SessionInner,
    req: &SysBootRequest,
    bind_addr: &str,
    san_cfg: Option<SysSanitizerConfig>,
) -> Result<PreparedGdb, AgentError> {
    if inner.sandbox_mode.is_secure() {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}GDB TCP server (sys_serve_gdb) is forbidden in --secure mode"
        )));
    }
    crate::session_sys_safe::check_sys_request_sandbox(req, inner.sandbox_mode)?;
    let _boot_el2 = validate_sys_boot_request(req)?;
    let ram_bytes = crate::session_sys_safe::resolve_sys_ram_bytes(req, inner.sandbox_mode)?;
    let (addr, is_loopback) = parse_gdb_bind_addr(bind_addr)?;
    let (mut machine, default_load, is_dual) =
        crate::session_sys_safe::build_board_machine_with_ram(
            inner,
            &req.board,
            req.use_jit,
            ram_bytes,
        )?;
    let _plugins = attach_board_plugins(&mut machine, &req.board, &req.plugins)?;
    crate::session_sys_safe::attach_sys_host_devices(&mut machine, req, inner.sandbox_mode)?;
    load_board_images(&mut machine, req, default_load, is_dual)?;
    if let Some(cfg) = san_cfg
        && cfg.any_enabled()
    {
        let _suite = machine.enable_sanitizers(cfg);
    }
    let tcp = TcpGdbServer::bind(addr)?.with_xml_mode(GdbXmlMode::GdbCompat);
    Ok(PreparedGdb {
        machine,
        _linux_env: None,
        tcp,
        is_loopback,
        enable_ttd: true,
    })
}

/// Single machine specification for `run_world_machines`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldNodeRequest {
    /// Unique machine node label inside [`WorldRuntime`].
    pub name: String,
    /// Board preset name (`aarch64_virt`, `aarch64_virt_el2`, `arm_virt`, `riscv64_virt`, `cortex_m33_tz`, `dual_chip_soc`, `x86_64_pc`).
    pub board: String,
    /// Optional primary image bytes.
    pub image: Vec<u8>,
    /// Optional coprocessor image bytes (for `dual_chip_soc`).
    pub coproc_image: Option<Vec<u8>>,
    /// Optional load address override.
    pub load_addr: Option<u64>,
    /// Optional entry-point override.
    pub entry: Option<u64>,
    /// Enable JIT on this node's chips (forbidden in `--secure` mode).
    pub use_jit: bool,
}

/// Run multiple named board machines together inside a shared [`WorldRuntime`].
pub(crate) fn run_world_machines_dto(
    inner: &mut SessionInner,
    nodes: &[WorldNodeRequest],
    quanta: u64,
) -> Result<crate::session_world::WorldRunDto, AgentError> {
    if nodes.is_empty() {
        return Err(AgentError::InvalidArgument(
            "world_run requires at least one node".to_string(),
        ));
    }
    if nodes.len() > 16 {
        return Err(AgentError::InvalidArgument(
            "world_run supports at most 16 nodes per invocation".to_string(),
        ));
    }
    let mut world = WorldRuntime::new();
    let mut node_boards: Vec<(String, String)> = Vec::with_capacity(nodes.len());
    for node in nodes {
        if node.name.trim().is_empty() {
            return Err(AgentError::InvalidArgument(
                "world_run node requires non-empty `name`".to_string(),
            ));
        }
        if node.use_jit {
            inner.sandbox_mode.check_jit()?;
        }
        let (mut machine, default_load, is_dual) =
            build_board_machine(inner, &node.board, node.use_jit)?;
        let boot_req = SysBootRequest {
            board: node.board.clone(),
            image: node.image.clone(),
            coproc_image: node.coproc_image.clone(),
            load_addr: node.load_addr,
            entry: node.entry,
            quanta: 1,
            use_jit: node.use_jit,
            plugins: Vec::new(),
            attack: None,
            ..SysBootRequest::default()
        };
        load_board_images(&mut machine, &boot_req, default_load, is_dual)?;
        world.add_machine(node.name.clone(), machine)?;
        node_boards.push((node.name.clone(), node.board.clone()));
    }
    let clamped = quanta.clamp(1, 10_000);
    let report = world.run_quanta(clamped)?;
    let mut per_node = Vec::with_capacity(node_boards.len());
    let mut all_valid_poc = true;
    for (name, board) in &node_boards {
        let Some(m) = world.machine(name) else {
            continue;
        };
        let (uart, coproc_uart) = collect_board_uart(m, board);
        let valid_poc = m.fidelity_report().valid_for_memory_corruption_poc();
        all_valid_poc &= valid_poc;
        let insns: std::collections::BTreeMap<u16, u64> = report
            .machine_insns
            .get(name)
            .map(|cm| cm.iter().map(|(cid, &n)| (cid.0, n)).collect())
            .unwrap_or_default();
        per_node.push(crate::session_world::WorldRunNodeDto {
            name: name.clone(),
            board: board.clone(),
            chip_insns: insns,
            uart,
            coproc_uart,
            valid_for_memory_corruption_poc: valid_poc,
        });
    }
    Ok(crate::session_world::WorldRunDto {
        exit: format!("{:?}", report.exit),
        quanta_executed: report.quanta_executed,
        sim_time_ps: report.sim_time.as_ps(),
        state_digest: crate::codec::encode_hex(&report.state_digest),
        ttd_supported: world.ttd_supported(),
        valid_for_memory_corruption_poc: all_valid_poc,
        nodes: per_node,
    })
}
