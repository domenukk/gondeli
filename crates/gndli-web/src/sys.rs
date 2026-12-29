//! In-browser full-system emulation RPC handlers (`sys_*`) for [`crate::Workbench`].
//!
//! Strictly `#![forbid(unsafe_code)]`, deterministic (`BTreeMap` only), and zero external
//! WebAssembly imports on `wasm32-unknown-unknown`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use gndli_core::Address;
use gndli_emu::PAGE_MASK;
use gndli_sleigh::Decoder;
use gndli_system::{
    BoardFdtExtras, ChipId, EventKind, Machine, PhysRange, PrivGuard, SbiConsoleLog,
    SimpleFbConfig, SimpleFbFormat, SysExit, VirtioGpu, VirtioInput, VirtioMmio, VirtualTimeDomain,
    aarch64_virt_with_ram, arm_virt_with_ram, attach_virtio_gpu, attach_virtio_input,
    cortex_m33_map, cortex_m33_tz, load_aarch64_linux_with_extras, load_arm_linux_with_extras,
    load_machine_bytes, load_riscv64_linux_with_extras, load_x86_64_linux,
    read_simplefb_rgba_with_format, riscv64_virt_with_ram, save_machine_bytes,
    virtio_mmio_cmdline_args, x86_64_pc_with_ram,
};

use crate::emu::canonical_regs;
use crate::engine::{MAX_INPUT_BYTES, Workbench};
use crate::error::WebError;
use crate::format::{decode_hex, encode_hex, format_hex_u64};
use crate::rpc_types::opt_addr_u64;
use crate::sys_board::{
    CORTEX_M33_SIMPLEFB_HEADROOM_BYTES, DEFAULT_FB_HEIGHT, DEFAULT_FB_WIDTH,
    DEFAULT_WEB_SYS_RAM_MB, MAX_FB_HEIGHT, MAX_FB_WIDTH, MAX_GDFB_RGBA_BYTES,
    MAX_SERIAL_WRITE_BYTES, MAX_WEB_SYS_INSNS, MAX_WEB_SYS_QUANTA, MAX_WEB_SYS_RAM_MB,
    SIMPLEFB_HEADROOM_BYTES, SysBoard, TABLET_ABS_DIM, clamp_opt_i32, encode_gdfb_bytes, fnv1a_64,
    map_pointer_button, parse_dim, resolve_binary_payload,
};
use crate::sys_types::{
    PointerKindInput, SysBinaryPayloadParams, SysBootParams, SysBootResponse,
    SysInputDeliveredResponse, SysInputKeyParams, SysInputPointerParams, SysRegsResponse,
    SysResetResponse, SysRestoreResponse, SysRunParams, SysRunResponse, SysSerialWriteParams,
    SysSerialWriteResponse, SysSnapshotParams, SysSnapshotResponse, SysStopParams, SysStopResponse,
    SysUploadResponse,
};

/// Default quanta executed when `quanta` is omitted from `sys_run`.
const DEFAULT_SYS_RUN_QUANTA: u64 = 10;

/// Default instruction budget when `max_insns` is omitted from `sys_run`.
const DEFAULT_SYS_RUN_INSNS: u64 = 250_000;

/// Fallback CPU clock frequency (100 MHz) used when converting quantum picoseconds to cycles.
const FALLBACK_CPU_CLOCK_HZ: u64 = 100_000_000;

/// DTB page alignment granule (`4 KiB`).
const DTB_PAGE_ALIGN: u64 = 4_096;

/// Bytes per RGBA8888 pixel.
const RGBA_BYTES_PER_PIXEL: u64 = 4;

/// Bytes per MiB (`1024 * 1024`).
const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Fallback count of ISA registers inspected when `canonical_regs` returns empty.
const FALLBACK_REG_PREVIEW_COUNT: usize = 16;

/// Mutable full-system emulation session state owned by [`Workbench`].
pub(crate) struct WebSysState {
    pub(crate) staged_kernel: Option<Vec<u8>>,
    pub(crate) staged_initrd: Option<Vec<u8>>,
    pub(crate) staged_dtb: Option<Vec<u8>>,
    pub(crate) machine: Option<Machine>,
    pub(crate) board: Option<SysBoard>,
    pub(crate) gpu_base: Option<u64>,
    pub(crate) kbd_base: Option<u64>,
    pub(crate) ptr_base: Option<u64>,
    pub(crate) simplefb: Option<SimpleFbConfig>,
    pub(crate) simplefb_format: SimpleFbFormat,
    pub(crate) sbi_log: Option<SbiConsoleLog>,
    pub(crate) sbi_cursor: usize,
    pub(crate) last_gpu_flush: u64,
    pub(crate) last_simplefb_hash: u64,
    pub(crate) simplefb_seen: bool,
    pub(crate) simplefb_buf: Vec<u8>,
    pub(crate) frame_seq: u64,
    pub(crate) frame_dirty: bool,
    pub(crate) frame_width: u32,
    pub(crate) frame_height: u32,
    pub(crate) total_insns: u64,
    pub(crate) last_exit: Option<String>,
    pub(crate) fast_priv: bool,
}

impl Default for WebSysState {
    fn default() -> Self {
        Self {
            staged_kernel: None,
            staged_initrd: None,
            staged_dtb: None,
            machine: None,
            board: None,
            gpu_base: None,
            kbd_base: None,
            ptr_base: None,
            simplefb: None,
            simplefb_format: SimpleFbFormat::Xrgb8888,
            sbi_log: None,
            sbi_cursor: 0,
            last_gpu_flush: 0,
            last_simplefb_hash: 0,
            simplefb_seen: false,
            simplefb_buf: Vec::new(),
            frame_seq: 0,
            frame_dirty: false,
            frame_width: 0,
            frame_height: 0,
            total_insns: 0,
            last_exit: None,
            fast_priv: true,
        }
    }
}

impl fmt::Debug for WebSysState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebSysState")
            .field("active", &self.machine.is_some())
            .field("board", &self.board)
            .field("total_insns", &self.total_insns)
            .field("frame_seq", &self.frame_seq)
            .finish()
    }
}

impl WebSysState {
    pub(crate) fn stop(&mut self, clear_staged: bool) {
        self.machine = None;
        self.board = None;
        self.gpu_base = None;
        self.kbd_base = None;
        self.ptr_base = None;
        self.simplefb = None;
        self.sbi_log = None;
        self.sbi_cursor = 0;
        self.last_gpu_flush = 0;
        self.last_simplefb_hash = 0;
        self.simplefb_seen = false;
        self.simplefb_buf.clear();
        self.frame_seq = 0;
        self.frame_dirty = false;
        self.frame_width = 0;
        self.frame_height = 0;
        self.total_insns = 0;
        self.last_exit = None;
        if clear_staged {
            self.staged_kernel = None;
            self.staged_initrd = None;
            self.staged_dtb = None;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.stop(true);
    }

    fn reset_frame_tracking(&mut self) {
        self.last_gpu_flush = 0;
        self.last_simplefb_hash = 0;
        self.simplefb_seen = false;
        self.frame_dirty = false;
    }

    fn refresh_frame_state(&mut self) {
        let Some(ref machine) = self.machine else {
            return;
        };
        if let Some(gpu_base) = self.gpu_base
            && let Some(gpu) = machine
                .chip(ChipId(0))
                .and_then(|c| c.bus().device_as::<VirtioMmio>(gpu_base))
                .and_then(VirtioMmio::device_as::<VirtioGpu>)
        {
            let flushes = gpu.flush_count();
            if flushes > 0 {
                self.frame_width = gpu.width();
                self.frame_height = gpu.height();
                if flushes != self.last_gpu_flush {
                    self.last_gpu_flush = flushes;
                    self.frame_seq = self.frame_seq.saturating_add(1);
                    self.frame_dirty = true;
                }
                return;
            }
        }
        if let Some(cfg) = self.simplefb {
            let expected = (cfg.width as usize)
                .saturating_mul(cfg.height as usize)
                .saturating_mul(RGBA_BYTES_PER_PIXEL as usize);
            if expected > 0 && expected <= MAX_GDFB_RGBA_BYTES {
                let mut buf = core::mem::take(&mut self.simplefb_buf);
                let ok = read_simplefb_rgba_with_format(
                    machine,
                    ChipId(0),
                    &cfg,
                    self.simplefb_format,
                    &mut buf,
                )
                .is_ok();
                if ok && buf.len() == expected {
                    let hash = fnv1a_64(&buf);
                    if !self.simplefb_seen || hash != self.last_simplefb_hash {
                        self.simplefb_seen = true;
                        self.last_simplefb_hash = hash;
                        self.frame_width = cfg.width;
                        self.frame_height = cfg.height;
                        self.frame_seq = self.frame_seq.saturating_add(1);
                        self.frame_dirty = true;
                    }
                }
                self.simplefb_buf = buf;
            }
        }
    }

    /// Encode the latest `VirtioGpu` or `SimpleFb` frame as a raw `GDFB` packet
    /// (`[b"GDFB", width_le: u32, height_le: u32, rgba8888...]`), or `None` when no frame exists.
    pub(crate) fn encode_latest_gdfb(&mut self) -> Option<Vec<u8>> {
        self.refresh_frame_state();
        let machine = self.machine.as_ref()?;
        if let Some(gpu_base) = self.gpu_base
            && let Some(gpu) = machine
                .chip(ChipId(0))
                .and_then(|c| c.bus().device_as::<VirtioMmio>(gpu_base))
                .and_then(VirtioMmio::device_as::<VirtioGpu>)
            && gpu.flush_count() > 0
        {
            let encoded = encode_gdfb_bytes(gpu.width(), gpu.height(), gpu.framebuffer())?;
            self.frame_dirty = false;
            return Some(encoded);
        }
        if let Some(cfg) = self.simplefb
            && self.simplefb_seen
        {
            let encoded = encode_gdfb_bytes(cfg.width, cfg.height, &self.simplefb_buf)?;
            self.frame_dirty = false;
            return Some(encoded);
        }
        None
    }

    fn drain_serial_tx(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(ref mut machine) = self.machine
            && let Ok(uart_bytes) = machine.drain_uart_tx(ChipId(0))
        {
            out.extend_from_slice(&uart_bytes);
        }
        if let Some(ref sbi) = self.sbi_log
            && let Ok(log) = sbi.lock()
            && self.sbi_cursor < log.len()
        {
            out.extend_from_slice(&log[self.sbi_cursor..]);
            self.sbi_cursor = log.len();
        }
        out
    }
}

#[derive(Clone, Copy)]
pub(crate) enum StagedSlot {
    Kernel,
    Initrd,
    Dtb,
}

impl StagedSlot {
    const fn label(self) -> &'static str {
        match self {
            Self::Kernel => "kernel",
            Self::Initrd => "initrd",
            Self::Dtb => "dtb",
        }
    }
}

struct SysStepOutcome {
    exit: String,
    insns: u64,
    halted: bool,
    waiting_for_irq: bool,
}

impl Workbench {
    pub(crate) fn op_sys_upload(
        &mut self,
        slot: StagedSlot,
        params: &SysBinaryPayloadParams,
        bin: Option<&[u8]>,
    ) -> Result<SysUploadResponse, WebError> {
        let bytes = resolve_binary_payload(
            params.bytes_hex.as_deref(),
            params.hex.as_deref(),
            bin,
            "bytes_hex",
        )?;
        if bytes.len() > MAX_INPUT_BYTES {
            return Err(WebError::InputTooLarge {
                len: bytes.len(),
                max: MAX_INPUT_BYTES,
            });
        }
        let len = bytes.len();
        let target = match slot {
            StagedSlot::Kernel => &mut self.sys_state.staged_kernel,
            StagedSlot::Initrd => &mut self.sys_state.staged_initrd,
            StagedSlot::Dtb => &mut self.sys_state.staged_dtb,
        };
        if len == 0 {
            *target = None;
        } else {
            *target = Some(bytes);
        }
        Ok(SysUploadResponse {
            staged: slot.label(),
            bytes: len,
        })
    }

    pub(crate) fn op_sys_boot(
        &mut self,
        params: &SysBootParams,
    ) -> Result<SysBootResponse, WebError> {
        let isa = self.require_isa()?;
        let board_raw = params
            .board
            .as_deref()
            .ok_or_else(|| WebError::invalid_param("board", "expected board name string"))?;
        let board = SysBoard::parse(board_raw)?;

        let ram_mb = match params.ram_mb {
            Some(v) => {
                if v == 0 || v > MAX_WEB_SYS_RAM_MB {
                    return Err(WebError::invalid_param(
                        "ram_mb",
                        format!("must be between 1 and {MAX_WEB_SYS_RAM_MB} MiB"),
                    ));
                }
                v
            }
            None => DEFAULT_WEB_SYS_RAM_MB,
        };
        let ram_size = ram_mb * BYTES_PER_MIB;

        let width = parse_dim(params.width, "width", DEFAULT_FB_WIDTH, MAX_FB_WIDTH)?;
        let height = parse_dim(params.height, "height", DEFAULT_FB_HEIGHT, MAX_FB_HEIGHT)?;
        let fb_bytes = usize::try_from(u64::from(width) * u64::from(height) * RGBA_BYTES_PER_PIXEL)
            .map_err(|_err| WebError::invalid_param("width", "framebuffer size overflow"))?;
        if fb_bytes > MAX_GDFB_RGBA_BYTES {
            return Err(WebError::invalid_param(
                "width",
                format!("framebuffer RGBA size {fb_bytes} exceeds {MAX_GDFB_RGBA_BYTES} bytes"),
            ));
        }

        let has_virtio = board.virtio_slots().is_some();
        let enable_gpu = params.enable_gpu.unwrap_or(has_virtio);
        let enable_input = params.enable_input.unwrap_or(has_virtio);
        let enable_simplefb = params.enable_simplefb.unwrap_or(false);
        let simplefb_format = match params.simplefb_format.as_deref() {
            None | Some("xrgb8888") | Some("XRGB8888") => SimpleFbFormat::Xrgb8888,
            Some("rgba8888") | Some("RGBA8888") => SimpleFbFormat::Rgba8888,
            Some(other) => {
                return Err(WebError::invalid_param(
                    "simplefb_format",
                    format!("expected `xrgb8888` or `rgba8888`, got `{other}`"),
                ));
            }
        };
        let simplefb_base_opt = opt_addr_u64(params.simplefb_base.as_ref(), "simplefb_base")?;
        let is_raw_bin = params.is_raw_bin.unwrap_or(false);
        let load_addr_opt = opt_addr_u64(params.load_addr.as_ref(), "load_addr")?;
        let entry_opt = opt_addr_u64(params.entry.as_ref(), "entry")?;
        let boot_el2 = params.boot_el2.unwrap_or(false);
        let fast_priv = params.fast_priv.unwrap_or(true);
        let cmdline_override = params
            .cmdline
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let kernel = match params
            .kernel_hex
            .as_deref()
            .or(params.bytes_hex.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(hex) => decode_hex(hex, MAX_INPUT_BYTES)?,
            None => self.sys_state.staged_kernel.clone().unwrap_or_default(),
        };
        let initrd = match params
            .initrd_hex
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(hex) => Some(decode_hex(hex, MAX_INPUT_BYTES)?),
            None => self.sys_state.staged_initrd.clone(),
        };
        let custom_dtb = self.sys_state.staged_dtb.clone();

        let decoder: Arc<dyn Decoder> = isa;
        let mut machine = match board {
            SysBoard::Aarch64Virt => aarch64_virt_with_ram(decoder, ram_size)?,
            SysBoard::Riscv64Virt => riscv64_virt_with_ram(decoder, ram_size)?,
            SysBoard::ArmVirt => arm_virt_with_ram(decoder, ram_size)?,
            SysBoard::X86_64Pc => x86_64_pc_with_ram(decoder, ram_size)?,
            SysBoard::CortexM33Tz => cortex_m33_tz(decoder)?,
        };

        if fast_priv && let Some(chip) = machine.chip_mut(ChipId(0)) {
            chip.set_priv_guard(PrivGuard::disabled());
        }

        let mut gpu_base = None;
        let mut kbd_base = None;
        let mut ptr_base = None;
        if let Some(slots) = board.virtio_slots() {
            if enable_gpu {
                attach_virtio_gpu(
                    &mut machine,
                    ChipId(0),
                    slots.gpu_base,
                    Some(slots.gpu_irq),
                    width,
                    height,
                )?;
                gpu_base = Some(slots.gpu_base);
            }
            if enable_input {
                attach_virtio_input(
                    &mut machine,
                    ChipId(0),
                    slots.kbd_base,
                    Some(slots.kbd_irq),
                    VirtioInput::keyboard(),
                )?;
                attach_virtio_input(
                    &mut machine,
                    ChipId(0),
                    slots.ptr_base,
                    Some(slots.ptr_irq),
                    VirtioInput::tablet(TABLET_ABS_DIM, TABLET_ABS_DIM),
                )?;
                kbd_base = Some(slots.kbd_base);
                ptr_base = Some(slots.ptr_base);
            }
        }

        let ram_base = board.default_load_addr();
        let eff_ram_size = if board == SysBoard::CortexM33Tz {
            cortex_m33_map::SRAM_SIZE
        } else {
            ram_size
        };
        let simplefb = if enable_simplefb {
            let fb_len_u64 = fb_bytes as u64;
            let base = match simplefb_base_opt {
                Some(b) => b,
                None => {
                    let (sfb_ram_base, headroom) = if board == SysBoard::CortexM33Tz {
                        (
                            cortex_m33_map::SRAM_BASE,
                            CORTEX_M33_SIMPLEFB_HEADROOM_BYTES,
                        )
                    } else {
                        (ram_base, SIMPLEFB_HEADROOM_BYTES)
                    };
                    if eff_ram_size <= fb_len_u64.saturating_add(headroom) {
                        let detail = if board == SysBoard::CortexM33Tz {
                            "cortex_m33_tz SRAM too small for auto-placed SimpleFb; pass simplefb_base, lower resolution, or disable SimpleFb"
                        } else {
                            "RAM too small for auto-placed SimpleFb; increase ram_mb or lower resolution"
                        };
                        return Err(WebError::invalid_param("ram_mb", detail));
                    }
                    sfb_ram_base
                        .saturating_add(eff_ram_size)
                        .saturating_sub(fb_len_u64)
                        & !PAGE_MASK
                }
            };
            Some(SimpleFbConfig {
                base,
                width,
                height,
            })
        } else {
            None
        };

        let mut sbi_log = None;
        let entry_pc = if is_raw_bin || board == SysBoard::CortexM33Tz || kernel.is_empty() {
            let load_addr = load_addr_opt.unwrap_or(ram_base);
            let chip = machine
                .chip_mut(ChipId(0))
                .ok_or(WebError::NotFound("chip 0".to_string()))?;
            if !kernel.is_empty() {
                chip.load_phys(load_addr, &kernel)?;
            }
            if let Some(ref dtb) = custom_dtb {
                let dtb_ram_base = if board == SysBoard::CortexM33Tz {
                    cortex_m33_map::SRAM_BASE
                } else {
                    ram_base
                };
                let ram_end = dtb_ram_base.saturating_add(eff_ram_size);
                let dtb_top = simplefb
                    .filter(|c| c.base >= dtb_ram_base && c.base <= ram_end)
                    .map_or(ram_end, |c| c.base);
                let dtb_len = (dtb.len() as u64)
                    .div_ceil(DTB_PAGE_ALIGN)
                    .saturating_mul(DTB_PAGE_ALIGN);
                let dtb_addr = dtb_top.saturating_sub(dtb_len);
                let kernel_end = load_addr.saturating_add(kernel.len() as u64);
                let dtb_end = dtb_addr.saturating_add(dtb_len);
                let overlaps_kernel =
                    !kernel.is_empty() && load_addr < dtb_end && kernel_end > dtb_addr;
                if dtb_len <= dtb_top.saturating_sub(dtb_ram_base)
                    && dtb_addr >= dtb_ram_base
                    && !overlaps_kernel
                {
                    chip.load_phys(dtb_addr, dtb)?;
                }
            }
            let ep = entry_opt.unwrap_or(load_addr);
            let space = chip.default_space();
            chip.emu_mut().set_pc(Address::new(space, ep));
            ep
        } else {
            let mut cmdline = cmdline_override
                .unwrap_or_else(|| board.default_cmdline())
                .to_string();
            if board == SysBoard::X86_64Pc {
                let mmio_args = virtio_mmio_cmdline_args(&machine);
                if !mmio_args.is_empty() {
                    if !cmdline.is_empty() {
                        cmdline.push(' ');
                    }
                    cmdline.push_str(&mmio_args);
                }
            }
            // Attached optional `virtio,mmio` slots are auto-discovered by the Linux loaders.
            let extras = BoardFdtExtras {
                virtio_slots: Vec::new(),
                simplefb,
            };
            let boot_info = match board {
                SysBoard::Aarch64Virt => load_aarch64_linux_with_extras(
                    &mut machine,
                    &kernel,
                    &cmdline,
                    initrd.as_deref(),
                    PhysRange {
                        base: ram_base,
                        size: ram_size,
                    },
                    boot_el2,
                    &extras,
                )?,
                SysBoard::Riscv64Virt => {
                    let (info, log) = load_riscv64_linux_with_extras(
                        &mut machine,
                        &kernel,
                        &cmdline,
                        initrd.as_deref(),
                        ram_base,
                        ram_size,
                        &extras,
                    )?;
                    sbi_log = Some(log);
                    info
                }
                SysBoard::ArmVirt => load_arm_linux_with_extras(
                    &mut machine,
                    &kernel,
                    &cmdline,
                    initrd.as_deref(),
                    ram_base,
                    ram_size,
                    &extras,
                )?,
                SysBoard::X86_64Pc => {
                    load_x86_64_linux(&mut machine, &kernel, &cmdline, initrd.as_deref(), ram_size)?
                }
                SysBoard::CortexM33Tz => {
                    return Err(WebError::invalid_param(
                        "board",
                        "cortex_m33_tz supports raw images only",
                    ));
                }
            };
            if let Some(ref dtb) = custom_dtb
                && let Some(dtb_addr) = boot_info.boot_param_addr
                && let Some(chip) = machine.chip_mut(ChipId(0))
            {
                chip.load_phys(dtb_addr, dtb)?;
            }
            if let Some(ep) = entry_opt
                && let Some(chip) = machine.chip_mut(ChipId(0))
            {
                let space = chip.default_space();
                chip.emu_mut().set_pc(Address::new(space, ep));
                ep
            } else {
                boot_info.entry_pc
            }
        };

        self.jit_state.invalidate_on_reset();
        self.sys_state.stop(false);
        self.sys_state.machine = Some(machine);
        self.sys_state.board = Some(board);
        self.sys_state.gpu_base = gpu_base;
        self.sys_state.kbd_base = kbd_base;
        self.sys_state.ptr_base = ptr_base;
        self.sys_state.simplefb = simplefb;
        self.sys_state.simplefb_format = simplefb_format;
        self.sys_state.sbi_log = sbi_log;
        if gpu_base.is_some() || simplefb.is_some() {
            self.sys_state.frame_width = width;
            self.sys_state.frame_height = height;
        }
        self.sys_state.last_exit = Some("ready".to_string());
        self.sys_state.fast_priv = fast_priv;

        Ok(SysBootResponse {
            board: board.as_str(),
            ram_mb: if board == SysBoard::CortexM33Tz {
                0
            } else {
                ram_mb
            },
            entry: format_hex_u64(entry_pc),
            entry_offset: entry_pc,
            kernel_bytes: kernel.len(),
            initrd_bytes: initrd.as_ref().map_or(0, Vec::len),
            width: self.sys_state.frame_width,
            height: self.sys_state.frame_height,
            gpu_base: gpu_base.map(format_hex_u64),
            kbd_base: kbd_base.map(format_hex_u64),
            ptr_base: ptr_base.map(format_hex_u64),
            simplefb_base: simplefb.map(|c| format_hex_u64(c.base)),
            is_raw_bin,
            fast_priv,
        })
    }

    pub(crate) fn op_sys_run(&mut self, params: &SysRunParams) -> Result<SysRunResponse, WebError> {
        let has_quanta = params.quanta.is_some();
        let has_max_insns = params.max_insns.is_some();
        let quanta = params
            .quanta
            .unwrap_or(DEFAULT_SYS_RUN_QUANTA)
            .clamp(1, MAX_WEB_SYS_QUANTA);
        let max_insns = params
            .max_insns
            .unwrap_or(DEFAULT_SYS_RUN_INSNS)
            .clamp(1, MAX_WEB_SYS_INSNS);

        let has_io_ports = self.sys_state.board == Some(SysBoard::X86_64Pc);
        let step = {
            let machine = self
                .sys_state
                .machine
                .as_mut()
                .ok_or(WebError::NoSysMachine)?;
            let before = machine.chip(ChipId(0)).map_or(0, |c| c.emu().icount());
            if has_max_insns && !has_quanta {
                let exit = machine.step_chip(ChipId(0), max_insns)?;
                let after = machine.chip(ChipId(0)).map_or(before, |c| c.emu().icount());
                SysStepOutcome {
                    exit: exit.to_string(),
                    insns: after.saturating_sub(before),
                    halted: machine.is_halted(),
                    waiting_for_irq: machine.is_waiting_for_irq(),
                }
            } else if has_io_ports {
                // `x86_64_pc` needs internal `tick_io_ports`; invoke `run_quanta` once per slice
                // so `build_report` computes `state_digest` at most once instead of per quantum.
                let q_ps = machine.time().quantum_ps();
                let clock_hz = machine
                    .chip(ChipId(0))
                    .map_or(FALLBACK_CPU_CLOCK_HZ, |c| c.clock_hz());
                let per_q = VirtualTimeDomain::ps_to_cycles(q_ps, clock_hz).max(1);
                let eff_q = quanta.min(max_insns.div_ceil(per_q).max(1));
                let report = machine.run_quanta(eff_q)?;
                let after = machine.chip(ChipId(0)).map_or(before, |c| c.emu().icount());
                SysStepOutcome {
                    exit: report.exit.to_string(),
                    insns: after.saturating_sub(before),
                    halted: report.halted,
                    waiting_for_irq: report.waiting_for_irq,
                }
            } else {
                // Drive the single-chip quantum loop directly via public helpers to avoid
                // `Machine::run_quanta`'s full-RAM BLAKE3 `state_digest` on every interactive slice.
                if let Some(reason) = machine.poison_reason() {
                    return Err(WebError::Sys(gndli_system::SysError::Poisoned(
                        reason.to_string(),
                    )));
                }
                let q_ps = machine.time().quantum_ps();
                let clock_hz = machine
                    .chip(ChipId(0))
                    .map_or(FALLBACK_CPU_CLOCK_HZ, |c| c.clock_hz());
                let per_q = VirtualTimeDomain::ps_to_cycles(q_ps, clock_hz).max(1);
                let mut total_delta = 0u64;
                let mut last_exit = "quantum_limit".to_string();
                for _ in 0..quanta {
                    if total_delta >= max_insns {
                        break;
                    }
                    let now = machine.time().now();
                    let due = machine.time_mut().pop_due();
                    for ev in due {
                        if let EventKind::IrqRaise(irq) = ev.kind {
                            machine.deliver_irq(ev.chip, irq)?;
                        }
                    }
                    if let Some(chip) = machine.chip_mut(ChipId(0)) {
                        chip.bus_mut()
                            .tick_all(now)
                            .map_err(gndli_system::SysError::Bus)?;
                    }
                    if machine.is_halted() {
                        last_exit = "halted".to_string();
                        break;
                    }
                    let budget = per_q.min(max_insns.saturating_sub(total_delta)).max(1);
                    let rep_before = machine.chip(ChipId(0)).map_or(0, |c| c.emu().icount());
                    let exit = machine.step_chip(ChipId(0), budget)?;
                    let rep_after = machine
                        .chip(ChipId(0))
                        .map_or(rep_before, |c| c.emu().icount());
                    total_delta = total_delta.saturating_add(rep_after.saturating_sub(rep_before));
                    let _next = machine.time_mut().advance_quantum();
                    let halted_now = machine.is_halted();
                    let waiting_now = machine.is_waiting_for_irq();
                    last_exit = if halted_now {
                        "halted".to_string()
                    } else {
                        exit.to_string()
                    };
                    if halted_now || waiting_now || !matches!(exit, SysExit::QuantumLimit) {
                        break;
                    }
                }
                SysStepOutcome {
                    exit: last_exit,
                    insns: total_delta,
                    halted: machine.is_halted(),
                    waiting_for_irq: machine.is_waiting_for_irq(),
                }
            }
        };

        self.sys_state.total_insns = self.sys_state.total_insns.saturating_add(step.insns);
        self.sys_state.last_exit = Some(step.exit.clone());
        let serial_tx = self.sys_state.drain_serial_tx();
        self.sys_state.refresh_frame_state();

        Ok(SysRunResponse {
            exit: step.exit,
            insns: step.insns,
            total_insns: self.sys_state.total_insns,
            halted: step.halted,
            waiting_for_irq: step.waiting_for_irq,
            serial_tx_hex: encode_hex(&serial_tx),
            frame_seq: self.sys_state.frame_seq,
            frame_ready: self.sys_state.frame_dirty,
            width: self.sys_state.frame_width,
            height: self.sys_state.frame_height,
        })
    }

    pub(crate) fn op_sys_serial_write(
        &mut self,
        params: &SysSerialWriteParams,
        bin: Option<&[u8]>,
    ) -> Result<SysSerialWriteResponse, WebError> {
        let machine = self
            .sys_state
            .machine
            .as_mut()
            .ok_or(WebError::NoSysMachine)?;
        let bytes = if let Some(raw) = bin {
            if raw.len() > MAX_SERIAL_WRITE_BYTES {
                return Err(WebError::InputTooLarge {
                    len: raw.len(),
                    max: MAX_SERIAL_WRITE_BYTES,
                });
            }
            raw.to_vec()
        } else if let Some(hex) = params.hex.as_deref() {
            decode_hex(hex, MAX_SERIAL_WRITE_BYTES)?
        } else if let Some(text) = params.text.as_deref() {
            let raw = text.as_bytes();
            if raw.len() > MAX_SERIAL_WRITE_BYTES {
                return Err(WebError::InputTooLarge {
                    len: raw.len(),
                    max: MAX_SERIAL_WRITE_BYTES,
                });
            }
            raw.to_vec()
        } else {
            return Err(WebError::invalid_param(
                "text",
                "expected `text`, `hex`, or binary payload",
            ));
        };
        let written = machine.push_uart_rx(ChipId(0), &bytes)?;
        Ok(SysSerialWriteResponse { written })
    }

    pub(crate) fn op_sys_input_key(
        &mut self,
        params: &SysInputKeyParams,
    ) -> Result<SysInputDeliveredResponse, WebError> {
        let machine = self
            .sys_state
            .machine
            .as_mut()
            .ok_or(WebError::NoSysMachine)?;
        let kbd_base = self
            .sys_state
            .kbd_base
            .ok_or_else(|| WebError::NotFound("no VirtioInput keyboard attached".to_string()))?;
        let code_u64 = params
            .code
            .ok_or_else(|| WebError::invalid_param("code", "expected Linux evdev u16 keycode"))?;
        let code = u16::try_from(code_u64)
            .map_err(|_err| WebError::invalid_param("code", "keycode out of u16 range"))?;
        let value = if let Some(v) = params.value {
            i32::try_from(v).unwrap_or(1).clamp(0, 2)
        } else {
            i32::from(params.pressed.unwrap_or(true))
        };
        let delivered = machine.send_virtio_input(ChipId(0), kbd_base, |dev| {
            dev.push_key(code, value);
        })?;
        Ok(SysInputDeliveredResponse { delivered })
    }

    pub(crate) fn op_sys_input_pointer(
        &mut self,
        params: &SysInputPointerParams,
    ) -> Result<SysInputDeliveredResponse, WebError> {
        let machine = self
            .sys_state
            .machine
            .as_mut()
            .ok_or(WebError::NoSysMachine)?;
        let ptr_base = self
            .sys_state
            .ptr_base
            .ok_or_else(|| WebError::NotFound("no VirtioInput pointer attached".to_string()))?;
        let kind = match params.kind.as_ref() {
            Some(PointerKindInput::Name(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "rel" | "relative" => 0u8,
                "abs" | "absolute" | "move" => 1u8,
                "button" | "btn" => 2u8,
                "wheel" | "scroll" => 3u8,
                other => {
                    return Err(WebError::invalid_param(
                        "kind",
                        format!("expected `rel`, `abs`, `button`, or `wheel`, got `{other}`"),
                    ));
                }
            },
            Some(PointerKindInput::Code(0)) => 0,
            Some(PointerKindInput::Code(1)) => 1,
            Some(PointerKindInput::Code(2)) => 2,
            Some(PointerKindInput::Code(3)) => 3,
            Some(PointerKindInput::Code(_)) => {
                return Err(WebError::invalid_param("kind", "expected 0..=3"));
            }
            None => return Err(WebError::invalid_param("kind", "missing pointer kind")),
        };

        let x = clamp_opt_i32(params.x);
        let y = clamp_opt_i32(params.y);
        let dx = clamp_opt_i32(params.dx);
        let dy = clamp_opt_i32(params.dy);
        let wheel = clamp_opt_i32(params.wheel);
        let button_raw = params.button.unwrap_or(0);
        let pressed = params.pressed.unwrap_or(false);

        let delivered = match kind {
            0 => machine.send_virtio_input(ChipId(0), ptr_base, |dev| {
                dev.push_rel(dx, dy, wheel);
            })?,
            1 => machine.send_virtio_input(ChipId(0), ptr_base, |dev| {
                dev.push_abs(x, y);
            })?,
            2 => {
                let evdev_btn = map_pointer_button(button_raw)?;
                machine.send_virtio_input(ChipId(0), ptr_base, |dev| {
                    dev.push_button(evdev_btn, pressed);
                })?
            }
            _ => machine.send_virtio_input(ChipId(0), ptr_base, |dev| {
                dev.push_rel(0, 0, if wheel != 0 { wheel } else { y });
            })?,
        };
        Ok(SysInputDeliveredResponse { delivered })
    }

    pub(crate) fn op_sys_regs(&self) -> Result<SysRegsResponse, WebError> {
        let machine = self
            .sys_state
            .machine
            .as_ref()
            .ok_or(WebError::NoSysMachine)?;
        let chip = machine
            .chip(ChipId(0))
            .ok_or_else(|| WebError::NotFound("chip 0".to_string()))?;
        let emu = chip.emu();
        let isa = emu.isa_info();
        let mut regs = BTreeMap::new();
        for name in canonical_regs(isa.arch) {
            if let Ok(v) = emu.get_reg(name) {
                let _prev = regs.insert((*name).to_string(), format!("0x{v:x}"));
            }
        }
        if regs.is_empty() {
            for rdef in isa.registers.all().iter().take(FALLBACK_REG_PREVIEW_COUNT) {
                if let Ok(v) = emu.get_reg(&rdef.name) {
                    let _prev = regs.insert(rdef.name.clone(), format!("0x{v:x}"));
                }
            }
        }
        Ok(SysRegsResponse {
            board: self.sys_state.board.map(SysBoard::as_str),
            exit: self
                .sys_state
                .last_exit
                .as_deref()
                .unwrap_or("ready")
                .to_string(),
            pc: format_hex_u64(emu.pc().offset),
            pc_offset: emu.pc().offset,
            icount: emu.icount(),
            total_insns: self.sys_state.total_insns,
            halted: machine.is_halted(),
            waiting_for_irq: machine.is_waiting_for_irq(),
            priv_level: chip.priv_level(),
            regs,
        })
    }

    pub(crate) fn op_sys_snapshot(
        &mut self,
        params: &SysSnapshotParams,
    ) -> Result<SysSnapshotResponse, WebError> {
        let machine = self
            .sys_state
            .machine
            .as_mut()
            .ok_or(WebError::NoSysMachine)?;
        let bytes = save_machine_bytes(machine)?;
        let len = bytes.len();
        let bytes_hex = if params.hex.unwrap_or(false) {
            Some(encode_hex(&bytes))
        } else {
            None
        };
        self.pending_blob = Some(bytes);
        self.jit_state.invalidate_on_reset();
        Ok(SysSnapshotResponse {
            bytes: len,
            blob_ready: true,
            bytes_hex,
        })
    }

    pub(crate) fn op_sys_restore(
        &mut self,
        params: &SysBinaryPayloadParams,
        bin: Option<&[u8]>,
    ) -> Result<SysRestoreResponse, WebError> {
        let bytes = resolve_binary_payload(
            params.bytes_hex.as_deref(),
            params.hex.as_deref(),
            bin,
            "bytes_hex",
        )?;
        if bytes.is_empty() {
            return Err(WebError::invalid_param(
                "bytes",
                "snapshot payload is empty",
            ));
        }
        let machine = self
            .sys_state
            .machine
            .as_mut()
            .ok_or(WebError::NoSysMachine)?;
        load_machine_bytes(machine, &bytes)?;
        self.sys_state.reset_frame_tracking();
        self.sys_state.last_exit = Some("restored".to_string());
        self.jit_state.invalidate_on_reset();
        Ok(SysRestoreResponse {
            restored: true,
            bytes: bytes.len(),
        })
    }

    pub(crate) fn op_sys_reset(&mut self) -> Result<SysResetResponse, WebError> {
        let machine = self
            .sys_state
            .machine
            .as_mut()
            .ok_or(WebError::NoSysMachine)?;
        machine.reset()?;
        if self.sys_state.fast_priv
            && let Some(chip) = machine.chip_mut(ChipId(0))
        {
            chip.set_priv_guard(PrivGuard::disabled());
        }
        self.sys_state.reset_frame_tracking();
        if let Some(ref sbi) = self.sys_state.sbi_log
            && let Ok(log) = sbi.lock()
        {
            self.sys_state.sbi_cursor = log.len();
        }
        self.sys_state.total_insns = 0;
        self.sys_state.last_exit = Some("reset".to_string());
        self.jit_state.invalidate_on_reset();
        Ok(SysResetResponse { reset: true })
    }

    pub(crate) fn op_sys_stop(&mut self, params: &SysStopParams) -> SysStopResponse {
        let clear_staged = params.clear_staged.unwrap_or(false);
        self.sys_state.stop(clear_staged);
        self.jit_state.invalidate_on_reset();
        SysStopResponse {
            stopped: true,
            cleared_staged: clear_staged,
        }
    }
}
