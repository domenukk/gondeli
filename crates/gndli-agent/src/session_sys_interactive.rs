// SPDX-License-Identifier: MIT OR Apache-2.0
//! Interactive slice-by-slice full-system boot helpers (display, input, and serial streaming).

#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use gndli_system::{
    ChipId, DEFAULT_RAM_SIZE, Machine, SimpleFbConfig, SysExit, VirtioInput, aarch64_virt_map,
    arm_virt_map, attach_virtio_gpu, attach_virtio_input, cortex_m33_map, read_simplefb_rgba,
    riscv64_virt_map, x86_64_pc_map,
};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::session::SessionInner;
use crate::session_emu::{
    GpuFrame, SysBootRequest, SysBootSummary, SysGpuSpec, finalize_sys_boot,
    read_machine_virtio_gpu, read_machine_virtio_gpu_flush_count,
};
use crate::session_sys::{attach_board_plugins, load_board_images, validate_sys_boot_request};

const EV_SYN: u16 = 0x00;
const EV_REL: u16 = 0x02;
const SYN_REPORT: u16 = 0x00;
const REL_HWHEEL: u16 = 0x06;
const BTN_LEFT: u16 = 0x110;
const BTN_RIGHT: u16 = 0x111;
const BTN_MIDDLE: u16 = 0x112;
const BTN_SIDE: u16 = 0x113;
const BTN_EXTRA: u16 = 0x114;
const TABLET_DIM: u32 = 32_768;
const SIMPLEFB_ALIGN: u64 = 0x1_0000;
const SIMPLEFB_HEADROOM: u64 = 2 * 1024 * 1024;
const MAX_ACCUMULATED_UART_BYTES: usize = 4 * 1024 * 1024;

/// Standard `virtio-mmio` base/IRQ slots for GPU and input devices on a board preset.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoardVirtioSlots {
    pub(crate) gpu_base: u64,
    pub(crate) gpu_irq: Option<u32>,
    pub(crate) kbd_base: u64,
    pub(crate) kbd_irq: Option<u32>,
    pub(crate) ptr_base: u64,
    pub(crate) ptr_irq: Option<u32>,
}

pub(crate) fn board_virtio_slots(board: &str) -> BoardVirtioSlots {
    match board {
        "aarch64_virt" | "aarch64_virt_el2" | "dual_chip_soc" => BoardVirtioSlots {
            gpu_base: aarch64_virt_map::VIRTIO_GPU_BASE,
            gpu_irq: Some(aarch64_virt_map::VIRTIO_GPU_IRQ),
            kbd_base: aarch64_virt_map::VIRTIO_KBD_BASE,
            kbd_irq: Some(aarch64_virt_map::VIRTIO_KBD_IRQ),
            ptr_base: aarch64_virt_map::VIRTIO_PTR_BASE,
            ptr_irq: Some(aarch64_virt_map::VIRTIO_PTR_IRQ),
        },
        "arm_virt" => BoardVirtioSlots {
            gpu_base: arm_virt_map::VIRTIO_GPU_BASE,
            gpu_irq: Some(arm_virt_map::VIRTIO_GPU_IRQ),
            kbd_base: arm_virt_map::VIRTIO_KBD_BASE,
            kbd_irq: Some(arm_virt_map::VIRTIO_KBD_IRQ),
            ptr_base: arm_virt_map::VIRTIO_PTR_BASE,
            ptr_irq: Some(arm_virt_map::VIRTIO_PTR_IRQ),
        },
        "riscv64_virt" => BoardVirtioSlots {
            gpu_base: riscv64_virt_map::VIRTIO_GPU_BASE,
            gpu_irq: Some(riscv64_virt_map::VIRTIO_GPU_IRQ),
            kbd_base: riscv64_virt_map::VIRTIO_KBD_BASE,
            kbd_irq: Some(riscv64_virt_map::VIRTIO_KBD_IRQ),
            ptr_base: riscv64_virt_map::VIRTIO_PTR_BASE,
            ptr_irq: Some(riscv64_virt_map::VIRTIO_PTR_IRQ),
        },
        "x86_64_pc" => BoardVirtioSlots {
            gpu_base: x86_64_pc_map::VIRTIO_GPU_BASE,
            gpu_irq: Some(x86_64_pc_map::VIRTIO_GPU_IRQ),
            kbd_base: x86_64_pc_map::VIRTIO_KBD_BASE,
            kbd_irq: Some(x86_64_pc_map::VIRTIO_KBD_IRQ),
            ptr_base: x86_64_pc_map::VIRTIO_PTR_BASE,
            ptr_irq: Some(x86_64_pc_map::VIRTIO_PTR_IRQ),
        },
        _ => BoardVirtioSlots {
            gpu_base: 0x6200_0000,
            gpu_irq: None,
            kbd_base: 0x6200_1000,
            kbd_irq: None,
            ptr_base: 0x6200_2000,
            ptr_irq: None,
        },
    }
}

/// Configuration for interactive full-system execution with display, input, and serial streaming.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SysInteractiveConfig {
    /// Optional `VirtioGpu` display geometry (and optional MMIO base override).
    pub gpu: Option<SysGpuSpec>,
    /// Attach `VirtioInput` keyboard and tablet devices at the board's standard virtio-mmio slots.
    pub attach_input: bool,
    /// Optional RAM-backed `SimpleFb` geometry; `base = 0` places it near the top of board RAM.
    pub simplefb: Option<SimpleFbConfig>,
    /// Run unbounded until guest halt/shutdown or `hooks.should_stop` (ignoring `req.quanta`).
    pub unbounded: bool,
}

/// Inbound Linux evdev keyboard event forwarded to `VirtioInput` keyboard (`GDKB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SysKeyEvent {
    /// Linux evdev `KEY_*` code.
    pub code: u16,
    /// `0` = release, `1` = press, `2` = repeat.
    pub value: u8,
}

/// Pointer/tablet event kind for [`SysPointerEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysPointerKind {
    /// Relative pointer delta `(dx, dy)`.
    Rel,
    /// Normalized absolute tablet coordinate `(x, y)` in `0..=32767`.
    Abs,
    /// Pointer button press/release.
    Button,
    /// Scroll wheel delta `(dx, dy)`.
    Wheel,
}

/// Inbound pointer/tablet event forwarded to `VirtioInput` tablet (`GDPT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SysPointerEvent {
    /// Event kind.
    pub kind: SysPointerKind,
    /// Button index (`0=left, 1=middle, 2=right, 3=side, 4=extra`).
    pub button: u8,
    /// Pressed state for [`SysPointerKind::Button`].
    pub pressed: bool,
    /// Horizontal delta or normalized absolute X (`0..=32767`).
    pub x: i32,
    /// Vertical delta or normalized absolute Y (`0..=32767`).
    pub y: i32,
}

/// Batch of inbound keyboard, pointer, and serial RX data drained before a slice.
#[derive(Clone, Debug, Default)]
pub struct SysInputBatch {
    /// Pending keyboard events.
    pub keys: Vec<SysKeyEvent>,
    /// Pending pointer/tablet events.
    pub pointers: Vec<SysPointerEvent>,
    /// Pending raw serial RX bytes.
    pub serial_rx: Vec<u8>,
}

/// Status reported to [`SysInteractiveHooks::should_stop`] after each execution slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SysSliceStatus {
    /// Total scheduling quanta executed so far.
    pub quanta_executed: u64,
    /// `true` when every chip is halted or sleeping in `WFI`/`WFE`.
    pub waiting_for_irq: bool,
    /// `true` when every chip is permanently halted.
    pub halted: bool,
}

/// Host callback interface driving interactive full-system emulation (`gndli sys --interactive`).
pub trait SysInteractiveHooks {
    /// Drain pending inbound keyboard, pointer, and serial RX events before the next slice.
    fn poll_input(&mut self) -> SysInputBatch;
    /// Receive an updated `VirtioGpu` or `SimpleFb` RGBA8888 framebuffer.
    fn on_frame(&mut self, frame: &GpuFrame);
    /// Receive newly transmitted incremental UART TX bytes.
    fn on_serial_tx(&mut self, bytes: &[u8]);
    /// Return `true` to stop execution (may sleep briefly on host when `waiting_for_irq`).
    fn should_stop(&mut self, status: SysSliceStatus) -> bool;
}

fn default_simplefb_base(board: &str, byte_len: usize) -> Result<u64, AgentError> {
    let len_u64 = u64::try_from(byte_len)
        .map_err(|_ov| AgentError::InvalidArgument("SimpleFb byte length overflow".to_string()))?;
    let aligned = len_u64
        .checked_next_multiple_of(SIMPLEFB_ALIGN)
        .ok_or_else(|| {
            AgentError::InvalidArgument("SimpleFb size alignment overflow".to_string())
        })?;
    struct RamWindow {
        base: u64,
        size: u64,
        headroom: u64,
    }
    let ram = match board {
        "aarch64_virt" | "aarch64_virt_el2" | "dual_chip_soc" => RamWindow {
            base: aarch64_virt_map::RAM_BASE,
            size: DEFAULT_RAM_SIZE,
            headroom: SIMPLEFB_HEADROOM,
        },
        "arm_virt" => RamWindow {
            base: arm_virt_map::RAM_BASE,
            size: DEFAULT_RAM_SIZE,
            headroom: SIMPLEFB_HEADROOM,
        },
        "riscv64_virt" => RamWindow {
            base: riscv64_virt_map::RAM_BASE,
            size: DEFAULT_RAM_SIZE,
            headroom: SIMPLEFB_HEADROOM,
        },
        "x86_64_pc" => RamWindow {
            base: x86_64_pc_map::RAM_BASE,
            size: DEFAULT_RAM_SIZE,
            headroom: SIMPLEFB_HEADROOM,
        },
        "cortex_m33_tz" => RamWindow {
            base: cortex_m33_map::SRAM_BASE,
            size: cortex_m33_map::SRAM_SIZE,
            headroom: 0x1_0000,
        },
        other => return Err(AgentError::UnsupportedBoard(other.to_string())),
    };
    if aligned.saturating_add(ram.headroom) > ram.size {
        return Err(AgentError::InvalidArgument(format!(
            "SimpleFb ({byte_len} bytes) exceeds available RAM ({} bytes) on `{board}`",
            ram.size
        )));
    }
    ram.base
        .checked_add(ram.size - aligned)
        .ok_or_else(|| AgentError::InvalidArgument("SimpleFb base address overflow".to_string()))
}

const fn dom_button_to_evdev(button: u8) -> Option<u16> {
    match button {
        0 => Some(BTN_LEFT),
        1 => Some(BTN_MIDDLE),
        2 => Some(BTN_RIGHT),
        3 => Some(BTN_SIDE),
        4 => Some(BTN_EXTRA),
        _ => None,
    }
}

fn inject_input_batch(
    machine: &mut Machine,
    slots: BoardVirtioSlots,
    attach_input: bool,
    batch: &SysInputBatch,
) {
    if attach_input {
        if !batch.keys.is_empty()
            && let Err(err) = machine.send_virtio_input(ChipId(0), slots.kbd_base, |kbd| {
                for ev in &batch.keys {
                    kbd.push_key(ev.code, i32::from(ev.value));
                }
            })
        {
            tracing::warn!("gndli sys send keyboard input: {err}");
        }
        if !batch.pointers.is_empty()
            && let Err(err) = machine.send_virtio_input(ChipId(0), slots.ptr_base, |ptr| {
                for ev in &batch.pointers {
                    match ev.kind {
                        SysPointerKind::Rel => ptr.push_rel(ev.x, ev.y, 0),
                        SysPointerKind::Abs => ptr.push_abs(ev.x, ev.y),
                        SysPointerKind::Button => {
                            if let Some(code) = dom_button_to_evdev(ev.button) {
                                ptr.push_button(code, ev.pressed);
                            }
                        }
                        SysPointerKind::Wheel => {
                            if ev.y != 0 {
                                ptr.push_rel(0, 0, ev.y);
                            }
                            if ev.x != 0 {
                                let _ok1 = ptr.push_event(EV_REL, REL_HWHEEL, ev.x);
                                let _ok2 = ptr.push_event(EV_SYN, SYN_REPORT, 0);
                            }
                        }
                    }
                }
            })
        {
            tracing::warn!("gndli sys send pointer input: {err}");
        }
    }
    if !batch.serial_rx.is_empty()
        && let Err(err) = machine.push_uart_rx(ChipId(0), &batch.serial_rx)
    {
        tracing::warn!("gndli sys push_uart_rx: {err}");
    }
}

/// Boot a full-system board preset in slice-by-slice interactive mode with optional `VirtioGpu`
/// (wired with its board IRQ), `VirtioInput` (keyboard + tablet), `SimpleFb`, and incremental
/// UART TX/RX streaming.
pub(crate) fn run_sys_boot_interactive<H: SysInteractiveHooks>(
    inner: &mut SessionInner,
    req: SysBootRequest,
    cfg: SysInteractiveConfig,
    hooks: &mut H,
) -> Result<SysBootSummary, AgentError> {
    crate::session_sys_safe::check_sys_request_sandbox(&req, inner.sandbox_mode)?;
    if crate::session_emu_attack::SysAttackMode::parse_optional(req.attack.as_deref())?.is_some() {
        return Err(AgentError::InvalidArgument(
            "--attack cannot be combined with interactive `sys_boot`".to_string(),
        ));
    }
    let _boot_el2 = validate_sys_boot_request(&req)?;
    let ram_bytes = crate::session_sys_safe::resolve_sys_ram_bytes(&req, inner.sandbox_mode)?;
    let (mut machine, default_load, is_dual) =
        crate::session_sys_safe::build_board_machine_with_ram(
            inner,
            &req.board,
            req.use_jit,
            ram_bytes,
        )?;
    let plugins_loaded = attach_board_plugins(&mut machine, &req.board, &req.plugins)?;
    crate::session_sys_safe::attach_sys_host_devices(&mut machine, &req, inner.sandbox_mode)?;
    let slots = board_virtio_slots(&req.board);

    if let Some(spec) = cfg.gpu {
        let base = spec.mmio_base.unwrap_or(slots.gpu_base);
        attach_virtio_gpu(
            &mut machine,
            ChipId(0),
            base,
            slots.gpu_irq,
            spec.width.max(1),
            spec.height.max(1),
        )?;
    }
    if cfg.attach_input {
        attach_virtio_input(
            &mut machine,
            ChipId(0),
            slots.kbd_base,
            slots.kbd_irq,
            VirtioInput::keyboard(),
        )?;
        attach_virtio_input(
            &mut machine,
            ChipId(0),
            slots.ptr_base,
            slots.ptr_irq,
            VirtioInput::tablet(TABLET_DIM, TABLET_DIM),
        )?;
    }

    let simplefb = match cfg.simplefb {
        Some(mut fb) => {
            let len = fb.byte_len().ok_or_else(|| {
                AgentError::InvalidArgument(format!(
                    "invalid SimpleFb dimensions {}x{}",
                    fb.width, fb.height
                ))
            })?;
            if fb.base == 0 {
                fb.base = default_simplefb_base(&req.board, len)?;
            }
            let _validated = fb.validate()?;
            Some(fb)
        }
        None => None,
    };

    if req.max_steps == Some(0) {
        return Err(AgentError::InvalidArgument(
            "max_steps must be >= 1".to_string(),
        ));
    }
    if req.timeout_ms == Some(0) {
        return Err(AgentError::InvalidArgument(
            "timeout_ms must be >= 1".to_string(),
        ));
    }
    load_board_images(&mut machine, &req, default_load, is_dual)?;

    let is_unbounded = cfg.unbounded || req.quanta == 0;
    let max_quanta = if is_unbounded {
        None
    } else {
        Some(req.quanta.clamp(1, 10_000))
    };
    #[cfg(not(target_arch = "wasm32"))]
    let deadline = req
        .timeout_ms
        .map(|ms| Instant::now() + Duration::from_millis(ms));
    let mut last_flush = read_machine_virtio_gpu_flush_count(&machine).unwrap_or(0);
    let mut simplefb_buf: Vec<u8> = Vec::new();
    let mut simplefb_hash: Option<[u8; 32]> = None;
    let mut accumulated_uart: Vec<u8> = Vec::new();
    let mut executed = 0u64;
    let mut exit_override: Option<String> = None;

    let initial_batch = hooks.poll_input();
    inject_input_batch(&mut machine, slots, cfg.attach_input, &initial_batch);
    let mut last_rep = machine.run_quanta(1)?;
    executed = executed.saturating_add(last_rep.quanta_executed.max(1));
    let mut total_insns: u64 = last_rep
        .chip_insns
        .values()
        .copied()
        .fold(0u64, u64::saturating_add);

    loop {
        if let Ok(tx) = machine.drain_uart_tx(ChipId(0))
            && !tx.is_empty()
        {
            hooks.on_serial_tx(&tx);
            if accumulated_uart.len() < MAX_ACCUMULATED_UART_BYTES {
                let take = tx
                    .len()
                    .min(MAX_ACCUMULATED_UART_BYTES - accumulated_uart.len());
                accumulated_uart.extend_from_slice(&tx[..take]);
            }
        }

        let mut emitted_gpu = false;
        if let Some(fc) = read_machine_virtio_gpu_flush_count(&machine)
            && fc > last_flush
            && let Some(frame) = read_machine_virtio_gpu(&machine)
        {
            last_flush = fc;
            hooks.on_frame(&frame);
            emitted_gpu = true;
        }
        if !emitted_gpu
            && let Some(fb) = simplefb
            && read_simplefb_rgba(&machine, ChipId(0), &fb, &mut simplefb_buf).is_ok()
        {
            let digest = *blake3::hash(&simplefb_buf).as_bytes();
            let changed = simplefb_hash != Some(digest);
            if changed {
                let is_first_all_zero =
                    simplefb_hash.is_none() && simplefb_buf.iter().all(|&b| b == 0);
                simplefb_hash = Some(digest);
                if !is_first_all_zero {
                    let frame = GpuFrame {
                        width: fb.width,
                        height: fb.height,
                        rgba: simplefb_buf.clone(),
                    };
                    hooks.on_frame(&frame);
                }
            }
        }

        let sleeping_wfi = last_rep.waiting_for_irq && !last_rep.halted;
        let can_continue = matches!(last_rep.exit, SysExit::QuantumLimit)
            || (is_unbounded && sleeping_wfi && matches!(last_rep.exit, SysExit::Halted));
        if !can_continue || last_rep.halted {
            break;
        }
        if let Some(limit) = max_quanta
            && executed >= limit
        {
            break;
        }
        if let Some(limit) = req.max_steps
            && total_insns >= limit
        {
            exit_override = Some(format!("StepLimit({limit})"));
            break;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            exit_override = Some(format!("Timeout({}ms)", req.timeout_ms.unwrap_or(0)));
            break;
        }
        if hooks.should_stop(SysSliceStatus {
            quanta_executed: executed,
            waiting_for_irq: last_rep.waiting_for_irq,
            halted: last_rep.halted,
        }) {
            break;
        }

        let batch = hooks.poll_input();
        inject_input_batch(&mut machine, slots, cfg.attach_input, &batch);
        let step = machine.run_quanta(1)?;
        executed = executed.saturating_add(step.quanta_executed.max(1));
        for (cid, &n) in &step.chip_insns {
            *last_rep.chip_insns.entry(*cid).or_insert(0) += n;
            total_insns = total_insns.saturating_add(n);
        }
        last_rep.quanta_executed = executed;
        last_rep.sim_time = step.sim_time;
        last_rep.exit = step.exit;
        last_rep.state_digest = step.state_digest;
        last_rep.fidelity = step.fidelity;
        last_rep.waiting_for_irq = step.waiting_for_irq;
        last_rep.halted = step.halted;
    }

    let mut summary = finalize_sys_boot(
        inner,
        req.board,
        req.use_jit,
        machine,
        plugins_loaded,
        &last_rep,
    );
    if let Some(exit_label) = exit_override {
        summary.exit = exit_label;
    }
    if !accumulated_uart.is_empty() && summary.uart.is_empty() {
        summary.uart = String::from_utf8_lossy(&accumulated_uart).into_owned();
    }
    Ok(summary)
}
