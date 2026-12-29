// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-only `ParallelMttcg` full-system execution path (`exec_mode="mttcg"`).

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, ArchId, Endianness};
use gndli_emu::{EmuExit, SharedRamRegion};
use gndli_sleigh::Decoder;
use gndli_system::sys_sanitizers::{SysSanitizerConfig, SysSanitizerReport};
use gndli_system::{
    Aarch64El3, ArmGenericTimer, Chip, ChipConfig, ChipId, DEFAULT_RAM_SIZE, ExceptionLevel,
    FidelityRecorder, GicV3, Machine, ParallelMttcg, Pl011Uart, RiscvClint, SecurityState, SysExit,
    Uart16550, VcpuState, aarch64_virt_map, arm_virt_map, riscv64_virt_map, x86_64_pc_map,
};

use crate::codec::encode_hex;
use crate::error::AgentError;
use crate::session::{SessionInner, load_isa_into_cache};
use crate::session_emu::{SysBootRequest, SysBootSummary, SysSummaryParts, build_sys_boot_summary};
use crate::session_sys::{SysSanitizedBootOutcome, load_board_images};

/// Instructions executed per vCPU in each synchronized `ParallelMttcg` barrier round.
const MTTCG_INSNS_PER_ROUND: u64 = 4_096;

struct MttcgBoardLayout {
    arch: ArchId,
    ram_base: u64,
}

fn board_layout(board: &str) -> Result<MttcgBoardLayout, AgentError> {
    match board {
        "aarch64_virt" | "aarch64_virt_el2" => Ok(MttcgBoardLayout {
            arch: ArchId::Aarch64,
            ram_base: aarch64_virt_map::RAM_BASE,
        }),
        "arm_virt" => Ok(MttcgBoardLayout {
            arch: ArchId::Arm,
            ram_base: arm_virt_map::RAM_BASE,
        }),
        "riscv64_virt" => Ok(MttcgBoardLayout {
            arch: ArchId::Riscv64,
            ram_base: riscv64_virt_map::RAM_BASE,
        }),
        "x86_64_pc" => Ok(MttcgBoardLayout {
            arch: ArchId::X86_64,
            ram_base: x86_64_pc_map::RAM_BASE,
        }),
        other => Err(AgentError::InvalidArgument(format!(
            "exec_mode `mttcg` is unsupported on board `{other}` (expected aarch64_virt|aarch64_virt_el2|arm_virt|riscv64_virt|x86_64_pc)"
        ))),
    }
}

fn build_vcpu_chip(
    board: &str,
    vcpu_id: u32,
    decoder: Arc<dyn Decoder>,
    use_jit: bool,
    boot_el2: bool,
) -> Result<Chip, AgentError> {
    let mut cfg = ChipConfig::new(ChipId(vcpu_id as u16), format!("vcpu{vcpu_id}"));
    cfg.use_jit = use_jit;
    let mut chip = Chip::new(cfg, decoder)?;
    match board {
        "aarch64_virt" | "aarch64_virt_el2" => {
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
            let el = if boot_el2 {
                ExceptionLevel::El2
            } else {
                ExceptionLevel::El1
            };
            chip.set_el3(Some(Aarch64El3::new(el, SecurityState::NonSecure)));
        }
        "arm_virt" => {
            let gic = GicV3::new("gicv3");
            let gicr = gic.redistributor();
            chip.map_peripheral(arm_virt_map::GICD_BASE, Box::new(gic))?;
            chip.map_peripheral(arm_virt_map::GICR_BASE, Box::new(gicr))?;
            chip.set_gic_base(Some(arm_virt_map::GICD_BASE));
            chip.map_peripheral(
                arm_virt_map::UART_BASE,
                Box::new(Pl011Uart::new("pl011", Some(arm_virt_map::UART_IRQ))),
            )?;
            chip.map_peripheral(
                arm_virt_map::TIMER_BASE,
                Box::new(ArmGenericTimer::new(
                    "arm-generic-timer",
                    100_000_000,
                    arm_virt_map::TIMER_IRQ,
                )),
            )?;
        }
        "riscv64_virt" => {
            chip.map_peripheral(
                riscv64_virt_map::CLINT_BASE,
                Box::new(RiscvClint::new("clint", 10_000_000, 1)),
            )?;
            chip.map_peripheral(
                riscv64_virt_map::UART_BASE,
                Box::new(Uart16550::new("uart0", Some(riscv64_virt_map::UART_IRQ))),
            )?;
        }
        "x86_64_pc" => {
            chip.map_peripheral(
                x86_64_pc_map::UART_BASE,
                Box::new(Uart16550::new("uart0", Some(x86_64_pc_map::UART_IRQ))),
            )?;
        }
        _ => {}
    }
    Ok(chip)
}

fn copy_boot_registers(src: &Chip, dst: &mut Chip) {
    let regs = src.emu().isa_info().registers.all().to_vec();
    for rdef in regs {
        if rdef.size == 0 || rdef.size > 16 {
            continue;
        }
        if let Ok(val) = src.emu().get_reg(&rdef.name) {
            let _res = dst.emu_mut().set_reg(&rdef.name, val);
        }
    }
    dst.emu_mut().set_pc(src.emu().pc());
    dst.emu_mut().set_context(src.emu().context());
}

fn read_vcpu_uart(chip: &Chip, board: &str) -> String {
    match board {
        "aarch64_virt" | "aarch64_virt_el2" => chip
            .bus()
            .device_as::<Pl011Uart>(aarch64_virt_map::UART_BASE)
            .map(Pl011Uart::tx_string)
            .unwrap_or_default(),
        "arm_virt" => chip
            .bus()
            .device_as::<Pl011Uart>(arm_virt_map::UART_BASE)
            .map(Pl011Uart::tx_string)
            .unwrap_or_default(),
        "riscv64_virt" => chip
            .bus()
            .device_as::<Uart16550>(riscv64_virt_map::UART_BASE)
            .map(Uart16550::tx_string)
            .unwrap_or_default(),
        "x86_64_pc" => {
            let mmio = chip
                .bus()
                .device_as::<Uart16550>(x86_64_pc_map::UART_BASE)
                .map(Uart16550::tx_string)
                .unwrap_or_default();
            let com1 = chip.com1_tx_string().unwrap_or_default();
            format!("{mmio}{com1}")
        }
        _ => String::new(),
    }
}

fn record_mttcg_exit_problem(
    inner: &mut SessionInner,
    runner: &mut ParallelMttcg,
    per_vcpu_exit: &BTreeMap<u32, SysExit>,
) -> Option<u64> {
    for (&vcpu_id, exit) in per_vcpu_exit {
        match exit {
            SysExit::EmuExit {
                exit: EmuExit::DecodeError { addr, msg },
                ..
            } => {
                let raw = runner.vcpu_mut(vcpu_id).map_or_else(Vec::new, |c| {
                    crate::fixup::sample_emu_bytes(c.emu_mut(), *addr, 16)
                });
                return Some(crate::fixup::record_runtime_decode_problem(
                    inner,
                    *addr,
                    gndli_core::DecodeProblemKind::UnknownOpcode,
                    format!("sys mttcg decode error on vcpu{vcpu_id}: {msg}"),
                    raw,
                    "sys",
                ));
            }
            SysExit::EmuExit {
                exit:
                    EmuExit::UnmodeledOp {
                        user_op,
                        name,
                        addr,
                    },
                ..
            } => {
                let raw = runner.vcpu_mut(vcpu_id).map_or_else(Vec::new, |c| {
                    crate::fixup::sample_emu_bytes(c.emu_mut(), *addr, 16)
                });
                return Some(crate::fixup::record_runtime_decode_problem(
                    inner,
                    *addr,
                    gndli_core::DecodeProblemKind::UnmodeledUserOp,
                    format!("sys mttcg unmodeled userop `{name}` ({user_op}) on vcpu{vcpu_id}"),
                    raw,
                    "sys",
                ));
            }
            SysExit::UnmodeledAccess {
                addr,
                size: 0,
                component,
                ..
            } => {
                let space = runner
                    .vcpu(vcpu_id)
                    .map_or_else(|| inner.default_space(), Chip::default_space);
                let qaddr = Address::new(space, *addr);
                let raw = runner.vcpu_mut(vcpu_id).map_or_else(Vec::new, |c| {
                    crate::fixup::sample_emu_bytes(c.emu_mut(), qaddr, 16)
                });
                return Some(crate::fixup::record_runtime_decode_problem(
                    inner,
                    qaddr,
                    gndli_core::DecodeProblemKind::UnmodeledUserOp,
                    format!("sys mttcg unmodeled userop `{component}` on vcpu{vcpu_id}"),
                    raw,
                    "sys",
                ));
            }
            _ => {}
        }
    }
    None
}

/// Boot and execute a multi-vCPU board inside [`ParallelMttcg`] with optional kernel sanitizers.
pub(crate) fn run_sys_boot_mttcg(
    inner: &mut SessionInner,
    req: SysBootRequest,
    boot_el2: bool,
    san_cfg: Option<SysSanitizerConfig>,
) -> Result<SysSanitizedBootOutcome, AgentError> {
    if !req.plugins.is_empty() {
        return Err(AgentError::InvalidArgument(
            "dynamic `plugins` are unsupported with `exec_mode=\"mttcg\"`".to_string(),
        ));
    }
    let num_cpus = req.num_cpus.unwrap_or(1);
    if num_cpus <= 1 {
        return Err(AgentError::InvalidArgument(
            "exec_mode `mttcg` requires `num_cpus > 1`".to_string(),
        ));
    }
    let layout = board_layout(&req.board)?;
    let isa = load_isa_into_cache(inner, layout.arch, Endianness::Little)?;
    let decoder: Arc<dyn Decoder> = isa;

    let shared = SharedRamRegion::new(DEFAULT_RAM_SIZE);
    let mut runner = ParallelMttcg::new();
    runner.attach_shared_ram("ram", layout.ram_base, shared.clone())?;

    let wants_kmemleak = san_cfg
        .as_ref()
        .is_some_and(|c| c.kmemleak_ptr_bytes.is_some());
    if let Some(cfg) = san_cfg
        && cfg.any_enabled()
    {
        let _suite = runner.enable_sanitizers(cfg);
    }

    let has_kernel = req.kernel.as_deref().is_some_and(|b| !b.is_empty());
    let mut boot_template: Option<Machine> = None;
    let load_addr = req.load_addr.unwrap_or(layout.ram_base);
    let entry_addr = req.entry.unwrap_or(load_addr);

    if has_kernel {
        let mut stage_chip = build_vcpu_chip(&req.board, 0, Arc::clone(&decoder), false, boot_el2)?;
        stage_chip.attach_shared_ram(layout.ram_base, shared)?;
        let mut stage_machine = Machine::new();
        stage_machine.add_chip(stage_chip)?;
        load_board_images(&mut stage_machine, &req, layout.ram_base, false)?;
        boot_template = Some(stage_machine);
    } else if !req.image.is_empty() {
        let rel = load_addr.checked_sub(layout.ram_base).ok_or_else(|| {
            AgentError::InvalidArgument(format!(
                "load_addr 0x{load_addr:x} is below board RAM base 0x{:x}",
                layout.ram_base
            ))
        })?;
        shared.write_bytes(rel, &req.image).map_err(|err| {
            AgentError::InvalidArgument(format!("failed to load MTTCG image: {err}"))
        })?;
    }

    for vcpu_id in 0..num_cpus {
        let mut chip = build_vcpu_chip(
            &req.board,
            vcpu_id,
            Arc::clone(&decoder),
            req.use_jit,
            boot_el2,
        )?;
        if vcpu_id == 0
            && let Some(ref tpl) = boot_template
            && let Some(src) = tpl.chip(ChipId(0))
        {
            copy_boot_registers(src, &mut chip);
        } else {
            let space = chip.default_space();
            chip.emu_mut().set_pc(Address::new(space, entry_addr));
        }
        let state = if has_kernel && vcpu_id > 0 {
            VcpuState::Off
        } else {
            VcpuState::Running
        };
        runner.add_vcpu(vcpu_id, chip, state)?;
    }

    let quanta = req.quanta.clamp(1, 10_000);
    let mttcg_rep = runner.run_rounds(quanta, MTTCG_INSNS_PER_ROUND)?;
    if wants_kmemleak {
        let _scans = runner.scan_kmemleak_all()?;
    }
    let sanitizers: SysSanitizerReport = runner.sanitizer_report()?.unwrap_or_default();

    let mut tracker = FidelityRecorder::new();
    for vcpu_id in 0..num_cpus {
        if let Some(chip) = runner.vcpu(vcpu_id) {
            tracker.merge(chip.bus().fidelity());
            tracker.merge_emu_tracker(chip.emu().fidelity());
        }
    }
    let fidelity_report = tracker.report();
    let uart = runner
        .vcpu(0)
        .map_or_else(String::new, |c| read_vcpu_uart(c, &req.board));
    let chip_insns: BTreeMap<u16, u64> = mttcg_rep
        .per_vcpu_insns
        .iter()
        .map(|(&id, &n)| (id as u16, n))
        .collect();
    let all_halted = !mttcg_rep.per_vcpu_exit.is_empty()
        && mttcg_rep
            .per_vcpu_exit
            .values()
            .all(|e| matches!(e, SysExit::Halted));
    let aggregate_exit = mttcg_rep
        .per_vcpu_exit
        .values()
        .find(|e| !matches!(e, SysExit::QuantumLimit | SysExit::Halted))
        .cloned()
        .unwrap_or(if all_halted {
            SysExit::Halted
        } else {
            SysExit::QuantumLimit
        });
    let decode_problem_id = record_mttcg_exit_problem(inner, &mut runner, &mttcg_rep.per_vcpu_exit);

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"gndli-sys-mttcg-v1\0");
    hasher.update(req.board.as_bytes());
    hasher.update(&mttcg_rep.rounds_executed.to_le_bytes());
    for (&id, &insns) in &mttcg_rep.per_vcpu_insns {
        hasher.update(&id.to_le_bytes());
        hasher.update(&insns.to_le_bytes());
    }
    let digest_hex = encode_hex(hasher.finalize().as_bytes());

    let summary: SysBootSummary = build_sys_boot_summary(SysSummaryParts {
        board: req.board.clone(),
        exit: format!("{aggregate_exit:?}"),
        quanta_executed: mttcg_rep.rounds_executed,
        sim_time_ps: u128::from(mttcg_rep.total_insns).saturating_mul(10_000),
        chip_insns,
        uart,
        coproc_uart: None,
        fidelity: &fidelity_report,
        ttd_supported: false,
        jit_used: req.use_jit,
        state_digest: digest_hex,
        plugins_loaded: Vec::new(),
        decode_problem_id,
    });
    inner.machine = None;
    inner.machine_board = Some(req.board);
    Ok(SysSanitizedBootOutcome {
        summary,
        sanitizers,
    })
}
