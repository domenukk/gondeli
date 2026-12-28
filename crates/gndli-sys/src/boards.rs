//! Four clean-room OSS board presets (`aarch64_virt`, `riscv64_virt`, `cortex_m33_tz`, `dual_chip_soc`).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::Address;
use gndli_emu::PagePerm;
use gndli_sleigh::Decoder;

use crate::error::SysError;
use crate::iommu::{DEFAULT_MAX_STREAM_ID, SharedSmmu, SmmuV3};
use crate::machine::{Chip, ChipConfig, Machine};
use crate::mmu::{Aarch64El3, ChipTranslator, ExceptionLevel, Sau, X86Paging, X86Smm};
use crate::periph::{
    ArmGenericTimer, DEFAULT_VIRTIO_BLK_SECTORS, DEFAULT_VIRTIO_RNG_SEED, GicV3, IoApic,
    IoPortRouter, Lapic, Pl011Uart, Pl031Rtc, RiscvClint, SharedSram, Uart16550, VirtioBlk,
    VirtioConsole, VirtioMmio, VirtioRng, ipc_mailbox_pair,
};
use crate::time::ChipId;
use crate::trust::SecurityState;

/// Default RAM size for single/dual `virt` presets (`16 MiB`).
pub const DEFAULT_RAM_SIZE: u64 = 16 * 1024 * 1024;

/// Default shared SRAM size for [`dual_chip_soc`] (`64 KiB`).
pub const DEFAULT_SHARED_SRAM_SIZE: usize = 64 * 1024;

/// Canonical memory map for [`aarch64_virt`].
pub mod aarch64_virt_map {
    /// GICv3 distributor base address.
    pub const GICD_BASE: u64 = 0x0800_0000;
    /// GICv3 redistributor base address.
    pub const GICR_BASE: u64 = 0x080a_0000;
    /// PL011 UART base address.
    pub const UART_BASE: u64 = 0x0900_0000;
    /// PL011 UART SPI IRQ number.
    pub const UART_IRQ: u32 = 33;
    /// PL031 RTC base address.
    pub const RTC_BASE: u64 = 0x0901_0000;
    /// PL031 RTC SPI IRQ number (SPI 2 = INTID 34).
    pub const RTC_IRQ: u32 = 34;
    /// SMMUv3 MMIO base address.
    pub const SMMU_BASE: u64 = 0x0905_0000;
    /// ARM Generic Timer virtual frame base address.
    pub const TIMER_BASE: u64 = 0x0a00_0000;
    /// ARM Generic Timer PPI IRQ number.
    pub const TIMER_IRQ: u32 = 27;
    /// VirtIO block MMIO v2 base address.
    pub const VIRTIO_BLK_BASE: u64 = 0x0a01_0000;
    /// VirtIO block SPI IRQ number.
    pub const VIRTIO_BLK_IRQ: u32 = 48;
    /// VirtIO RNG MMIO v2 base address.
    pub const VIRTIO_RNG_BASE: u64 = 0x0a01_1000;
    /// VirtIO RNG SPI IRQ number.
    pub const VIRTIO_RNG_IRQ: u32 = 49;
    /// VirtIO console MMIO v2 base address.
    pub const VIRTIO_CONSOLE_BASE: u64 = 0x0a01_2000;
    /// VirtIO console SPI IRQ number.
    pub const VIRTIO_CONSOLE_IRQ: u32 = 50;
    /// VirtIO network MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_NET_BASE: u64 = 0x0a01_3000;
    /// VirtIO network SPI IRQ number.
    pub const VIRTIO_NET_IRQ: u32 = 51;
    /// VirtIO GPU MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_GPU_BASE: u64 = 0x0a01_4000;
    /// VirtIO GPU SPI IRQ number.
    pub const VIRTIO_GPU_IRQ: u32 = 52;
    /// VirtIO keyboard MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_KBD_BASE: u64 = 0x0a01_5000;
    /// VirtIO keyboard SPI IRQ number.
    pub const VIRTIO_KBD_IRQ: u32 = 53;
    /// VirtIO pointer/tablet MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_PTR_BASE: u64 = 0x0a01_6000;
    /// VirtIO pointer/tablet SPI IRQ number.
    pub const VIRTIO_PTR_IRQ: u32 = 54;
    /// Primary RAM base address.
    pub const RAM_BASE: u64 = 0x4000_0000;
}

/// Canonical memory map for [`riscv64_virt`].
pub mod riscv64_virt_map {
    /// CLINT (`msip`/`mtimecmp`/`mtime`) base address.
    pub const CLINT_BASE: u64 = 0x0200_0000;
    /// NS16550A UART base address.
    pub const UART_BASE: u64 = 0x1000_0000;
    /// NS16550A UART IRQ number.
    pub const UART_IRQ: u32 = 10;
    /// VirtIO block MMIO v2 base address.
    pub const VIRTIO_BLK_BASE: u64 = 0x1000_1000;
    /// VirtIO block IRQ number.
    pub const VIRTIO_BLK_IRQ: u32 = 16;
    /// VirtIO RNG MMIO v2 base address.
    pub const VIRTIO_RNG_BASE: u64 = 0x1000_2000;
    /// VirtIO RNG IRQ number.
    pub const VIRTIO_RNG_IRQ: u32 = 17;
    /// VirtIO console MMIO v2 base address.
    pub const VIRTIO_CONSOLE_BASE: u64 = 0x1000_3000;
    /// VirtIO console IRQ number.
    pub const VIRTIO_CONSOLE_IRQ: u32 = 18;
    /// VirtIO network MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_NET_BASE: u64 = 0x1000_4000;
    /// VirtIO network IRQ number.
    pub const VIRTIO_NET_IRQ: u32 = 19;
    /// VirtIO GPU MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_GPU_BASE: u64 = 0x1000_5000;
    /// VirtIO GPU IRQ number.
    pub const VIRTIO_GPU_IRQ: u32 = 20;
    /// VirtIO keyboard MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_KBD_BASE: u64 = 0x1000_6000;
    /// VirtIO keyboard IRQ number.
    pub const VIRTIO_KBD_IRQ: u32 = 21;
    /// VirtIO pointer/tablet MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_PTR_BASE: u64 = 0x1000_7000;
    /// VirtIO pointer/tablet IRQ number.
    pub const VIRTIO_PTR_IRQ: u32 = 22;
    /// Primary RAM base address.
    pub const RAM_BASE: u64 = 0x8000_0000;
}

/// Canonical memory map for [`cortex_m33_tz`].
pub mod cortex_m33_map {
    /// On-chip flash base address (`1 MiB`).
    pub const FLASH_BASE: u64 = 0x0000_0000;
    /// On-chip flash length (`1 MiB`).
    pub const FLASH_SIZE: u64 = 1024 * 1024;
    /// On-chip SRAM base address (`256 KiB`).
    pub const SRAM_BASE: u64 = 0x2000_0000;
    /// On-chip SRAM length (`256 KiB`).
    pub const SRAM_SIZE: u64 = 256 * 1024;
    /// PL011 UART base address.
    pub const UART_BASE: u64 = 0x4000_4000;
    /// PL011 UART IRQ number.
    pub const UART_IRQ: u32 = 5;
    /// ARMv8-M NVIC base address.
    pub const NVIC_BASE: u64 = 0xe000_e100;
}

/// Extra IPC memory map constants for [`dual_chip_soc`] (in addition to `aarch64_virt_map`
/// and `riscv64_virt_map`).
pub mod dual_chip_map {
    /// Chip 0 (AArch64 AP) identifier.
    pub const AP_CHIP: super::ChipId = super::ChipId(0);
    /// Chip 1 (RISC-V coprocessor) identifier.
    pub const COPROC_CHIP: super::ChipId = super::ChipId(1);
    /// Shared SRAM base address (mapped on both chips).
    pub const SHARED_SRAM_BASE: u64 = 0x5000_0000;
    /// Chip 0 IPC mailbox endpoint base address.
    pub const AP_MAILBOX_BASE: u64 = 0x0910_0000;
    /// Chip 0 IPC mailbox IRQ number.
    pub const AP_MAILBOX_IRQ: u32 = 40;
    /// Chip 1 IPC mailbox endpoint base address.
    pub const COPROC_MAILBOX_BASE: u64 = 0x1010_0000;
    /// Chip 1 IPC mailbox IRQ number.
    pub const COPROC_MAILBOX_IRQ: u32 = 12;
}

/// Construct an `aarch64_virt` machine with [`DEFAULT_RAM_SIZE`] (`16 MiB`).
pub fn aarch64_virt(decoder: Arc<dyn Decoder>) -> Result<Machine, SysError> {
    aarch64_virt_with_ram(decoder, DEFAULT_RAM_SIZE)
}

/// Construct an `aarch64_virt` machine with a custom RAM size in bytes.
pub fn aarch64_virt_with_ram(
    decoder: Arc<dyn Decoder>,
    ram_size: u64,
) -> Result<Machine, SysError> {
    let mut machine = Machine::new();
    let cfg = ChipConfig::new(ChipId(0), "ap0");
    let mut chip = Chip::new(cfg, crate::a64_sys_dec::Aarch64SysDecoder::wrap(decoder))?;
    chip.map_ram(
        aarch64_virt_map::RAM_BASE,
        ram_size,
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
        aarch64_virt_map::RTC_BASE,
        Box::new(Pl031Rtc::new("pl031", Some(aarch64_virt_map::RTC_IRQ))),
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
    chip.map_peripheral(
        aarch64_virt_map::VIRTIO_BLK_BASE,
        Box::new(VirtioMmio::new(
            "virtio-blk",
            Some(aarch64_virt_map::VIRTIO_BLK_IRQ),
            Box::new(VirtioBlk::new(DEFAULT_VIRTIO_BLK_SECTORS)),
        )),
    )?;
    chip.map_peripheral(
        aarch64_virt_map::VIRTIO_RNG_BASE,
        Box::new(VirtioMmio::new(
            "virtio-rng",
            Some(aarch64_virt_map::VIRTIO_RNG_IRQ),
            Box::new(VirtioRng::new(DEFAULT_VIRTIO_RNG_SEED)),
        )),
    )?;
    chip.map_peripheral(
        aarch64_virt_map::VIRTIO_CONSOLE_BASE,
        Box::new(VirtioMmio::new(
            "virtio-console",
            Some(aarch64_virt_map::VIRTIO_CONSOLE_IRQ),
            Box::new(VirtioConsole::new()),
        )),
    )?;
    chip.set_el3(Some(Aarch64El3::new(
        ExceptionLevel::El1,
        SecurityState::NonSecure,
    )));
    seed_aarch64_el1h(&mut chip);
    let space = chip.default_space();
    chip.emu_mut()
        .set_pc(Address::new(space, aarch64_virt_map::RAM_BASE));
    machine.add_chip(chip)?;
    machine.add_shared_smmu("smmu0", smmu);
    Ok(machine)
}

/// Construct a `riscv64_virt` machine with [`DEFAULT_RAM_SIZE`] (`16 MiB`).
pub fn riscv64_virt(decoder: Arc<dyn Decoder>) -> Result<Machine, SysError> {
    riscv64_virt_with_ram(decoder, DEFAULT_RAM_SIZE)
}

/// Construct a `riscv64_virt` machine with a custom RAM size in bytes.
pub fn riscv64_virt_with_ram(
    decoder: Arc<dyn Decoder>,
    ram_size: u64,
) -> Result<Machine, SysError> {
    let mut machine = Machine::new();
    let cfg = ChipConfig::new(ChipId(0), "hart0");
    let mut chip = Chip::new(cfg, decoder)?;
    chip.map_ram(
        riscv64_virt_map::RAM_BASE,
        ram_size,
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
    chip.map_peripheral(
        riscv64_virt_map::VIRTIO_BLK_BASE,
        Box::new(VirtioMmio::new(
            "virtio-blk",
            Some(riscv64_virt_map::VIRTIO_BLK_IRQ),
            Box::new(VirtioBlk::new(DEFAULT_VIRTIO_BLK_SECTORS)),
        )),
    )?;
    chip.map_peripheral(
        riscv64_virt_map::VIRTIO_RNG_BASE,
        Box::new(VirtioMmio::new(
            "virtio-rng",
            Some(riscv64_virt_map::VIRTIO_RNG_IRQ),
            Box::new(VirtioRng::new(DEFAULT_VIRTIO_RNG_SEED)),
        )),
    )?;
    chip.map_peripheral(
        riscv64_virt_map::VIRTIO_CONSOLE_BASE,
        Box::new(VirtioMmio::new(
            "virtio-console",
            Some(riscv64_virt_map::VIRTIO_CONSOLE_IRQ),
            Box::new(VirtioConsole::new()),
        )),
    )?;
    let space = chip.default_space();
    chip.emu_mut()
        .set_pc(Address::new(space, riscv64_virt_map::RAM_BASE));
    machine.add_chip(chip)?;
    Ok(machine)
}

/// Construct a `cortex_m33_tz` machine (Flash `0x0`, SRAM `0x2000_0000`, `Sau`, `Nvic`, `Pl011Uart`).
pub fn cortex_m33_tz(decoder: Arc<dyn Decoder>) -> Result<Machine, SysError> {
    let mut machine = Machine::new();
    let mut cfg = ChipConfig::new(ChipId(0), "cm33");
    cfg.clock_hz = 48_000_000;
    cfg.initial_security = SecurityState::Secure;
    let mut chip = Chip::new(cfg, decoder)?;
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
    chip.map_peripheral(
        cortex_m33_map::NVIC_BASE,
        Box::new(crate::periph::Nvic::new("nvic")),
    )?;
    chip.set_sau(Some(Sau::new(8)));
    let space = chip.default_space();
    chip.emu_mut()
        .set_pc(Address::new(space, cortex_m33_map::FLASH_BASE));
    machine.add_chip(chip)?;
    Ok(machine)
}

/// Canonical memory map for [`x86_64_pc`].
pub mod x86_64_pc_map {
    /// Primary RAM base address (`1 MiB`).
    pub const RAM_BASE: u64 = 0x0010_0000;
    /// Memory-mapped NS16550A UART base address.
    pub const UART_BASE: u64 = 0xf000_0000;
    /// NS16550A UART IRQ number.
    pub const UART_IRQ: u32 = 4;
    /// Default SMRAM `TSEG` base address.
    pub const TSEG_BASE: u64 = 0x7f00_0000;
    /// Default SMRAM `TSEG` size (`1 MiB`).
    pub const TSEG_SIZE: u64 = 0x0010_0000;
    /// Local APIC (xAPIC) MMIO base address.
    pub const LAPIC_BASE: u64 = crate::periph::LAPIC_BASE;
    /// I/O APIC MMIO base address.
    pub const IOAPIC_BASE: u64 = crate::periph::IOAPIC_BASE;
    /// Legacy COM1 I/O port base address (`0x3f8`).
    pub const COM1_PORT_BASE: u16 = crate::periph::COM1_PORT_BASE;
    /// VirtIO block MMIO v2 base address.
    pub const VIRTIO_BLK_BASE: u64 = 0xf001_0000;
    /// VirtIO block IRQ number.
    pub const VIRTIO_BLK_IRQ: u32 = 5;
    /// VirtIO RNG MMIO v2 base address.
    pub const VIRTIO_RNG_BASE: u64 = 0xf001_1000;
    /// VirtIO RNG IRQ number.
    pub const VIRTIO_RNG_IRQ: u32 = 6;
    /// VirtIO console MMIO v2 base address.
    pub const VIRTIO_CONSOLE_BASE: u64 = 0xf001_2000;
    /// VirtIO console IRQ number.
    pub const VIRTIO_CONSOLE_IRQ: u32 = 7;
    /// VirtIO network MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_NET_BASE: u64 = 0xf001_3000;
    /// VirtIO network IRQ number.
    pub const VIRTIO_NET_IRQ: u32 = 8;
    /// VirtIO GPU MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_GPU_BASE: u64 = 0xf001_4000;
    /// VirtIO GPU IRQ number.
    pub const VIRTIO_GPU_IRQ: u32 = 9;
    /// VirtIO keyboard MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_KBD_BASE: u64 = 0xf001_5000;
    /// VirtIO keyboard IRQ number.
    pub const VIRTIO_KBD_IRQ: u32 = 10;
    /// VirtIO pointer/tablet MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_PTR_BASE: u64 = 0xf001_6000;
    /// VirtIO pointer/tablet IRQ number.
    pub const VIRTIO_PTR_IRQ: u32 = 11;
}

/// Construct an `x86_64_pc` machine with [`DEFAULT_RAM_SIZE`] (`16 MiB`).
pub fn x86_64_pc(decoder: Arc<dyn Decoder>) -> Result<Machine, SysError> {
    x86_64_pc_with_ram(decoder, DEFAULT_RAM_SIZE)
}

/// Construct an `x86_64_pc` machine with RAM, `Uart16550`, `X86Paging` (initially disabled),
/// and `X86Smm`.
pub fn x86_64_pc_with_ram(decoder: Arc<dyn Decoder>, ram_size: u64) -> Result<Machine, SysError> {
    let mut machine = Machine::new();
    let cfg = ChipConfig::new(ChipId(0), "cpu0");
    let mut chip = Chip::new(cfg, decoder)?;
    chip.map_ram(
        x86_64_pc_map::RAM_BASE,
        ram_size,
        PagePerm::RWX | PagePerm::INIT,
    )?;
    chip.map_peripheral(
        x86_64_pc_map::UART_BASE,
        Box::new(Uart16550::new("uart0", Some(x86_64_pc_map::UART_IRQ))),
    )?;
    chip.map_peripheral(x86_64_pc_map::LAPIC_BASE, Box::new(Lapic::new("lapic", 0)))?;
    chip.map_peripheral(
        x86_64_pc_map::IOAPIC_BASE,
        Box::new(IoApic::new("ioapic", 0)),
    )?;
    chip.map_peripheral(
        x86_64_pc_map::VIRTIO_BLK_BASE,
        Box::new(VirtioMmio::new(
            "virtio-blk",
            Some(x86_64_pc_map::VIRTIO_BLK_IRQ),
            Box::new(VirtioBlk::new(DEFAULT_VIRTIO_BLK_SECTORS)),
        )),
    )?;
    chip.map_peripheral(
        x86_64_pc_map::VIRTIO_RNG_BASE,
        Box::new(VirtioMmio::new(
            "virtio-rng",
            Some(x86_64_pc_map::VIRTIO_RNG_IRQ),
            Box::new(VirtioRng::new(DEFAULT_VIRTIO_RNG_SEED)),
        )),
    )?;
    chip.map_peripheral(
        x86_64_pc_map::VIRTIO_CONSOLE_BASE,
        Box::new(VirtioMmio::new(
            "virtio-console",
            Some(x86_64_pc_map::VIRTIO_CONSOLE_IRQ),
            Box::new(VirtioConsole::new()),
        )),
    )?;
    chip.set_io_ports(Some(Arc::new(Mutex::new(IoPortRouter::new()))));
    let mut paging = X86Paging::new(0);
    paging.cr0 = 0; // Paging disabled until guest/caller loads CR3 and enables CR0.PG.
    chip.set_translator(Some(ChipTranslator::from_x86(Arc::new(
        std::sync::Mutex::new(paging),
    ))));
    chip.set_smm(Some(X86Smm::new(
        x86_64_pc_map::TSEG_BASE,
        x86_64_pc_map::TSEG_SIZE,
    )));
    let space = chip.default_space();
    chip.emu_mut()
        .set_pc(Address::new(space, x86_64_pc_map::RAM_BASE));
    machine.add_chip(chip)?;
    Ok(machine)
}

/// Construct a `dual_chip_soc` machine (Chip 0 AArch64 AP + Chip 1 RISC-V coprocessor +
/// `SharedSram` + bidirectional `IpcMailbox` + `SmmuV3`) with [`DEFAULT_RAM_SIZE`] per chip.
pub fn dual_chip_soc(
    ap_decoder: Arc<dyn Decoder>,
    coproc_decoder: Arc<dyn Decoder>,
) -> Result<Machine, SysError> {
    dual_chip_soc_with_ram(ap_decoder, coproc_decoder, DEFAULT_RAM_SIZE)
}

/// Construct a `dual_chip_soc` machine with a custom RAM size per chip.
pub fn dual_chip_soc_with_ram(
    ap_decoder: Arc<dyn Decoder>,
    coproc_decoder: Arc<dyn Decoder>,
    ram_size: u64,
) -> Result<Machine, SysError> {
    let mut machine = Machine::new();
    let shared_a = SharedSram::new("shared-sram", DEFAULT_SHARED_SRAM_SIZE);
    let shared_b = shared_a.share();
    let (mbox_a, mbox_b) = ipc_mailbox_pair(
        "ipc-mbox",
        32,
        Some(dual_chip_map::AP_MAILBOX_IRQ),
        Some(dual_chip_map::COPROC_MAILBOX_IRQ),
    );

    // Chip 0: AArch64 AP.
    let mut ap = Chip::new(
        ChipConfig::new(dual_chip_map::AP_CHIP, "ap0"),
        crate::a64_sys_dec::Aarch64SysDecoder::wrap(ap_decoder),
    )?;
    ap.map_ram(
        aarch64_virt_map::RAM_BASE,
        ram_size,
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
    seed_aarch64_el1h(&mut ap);
    let ap_space = ap.default_space();
    ap.emu_mut()
        .set_pc(Address::new(ap_space, aarch64_virt_map::RAM_BASE));
    machine.add_chip(ap)?;

    // Chip 1: RISC-V coprocessor.
    let mut cp = Chip::new(
        ChipConfig::new(dual_chip_map::COPROC_CHIP, "coproc1"),
        coproc_decoder,
    )?;
    cp.map_ram(
        riscv64_virt_map::RAM_BASE,
        ram_size,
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
    Ok(machine)
}

/// Seed canonical AArch64 bare-metal `EL1h` reset state (`currentel = 0x4`, `spsel = 1`,
/// `daif = 0x3C0`) whenever those registers exist in the chip's ISA definition.
fn seed_aarch64_el1h(chip: &mut Chip) {
    for (name, val) in [
        ("currentel", 0x4u128),
        ("spsel", 1u128),
        ("daif", 0x3c0u128),
    ] {
        if chip.emu().isa_info().registers.by_name(name).is_some() {
            let _res = chip.emu_mut().set_reg(name, val);
        }
    }
    chip.sync_mmu_mode();
}

/// Convenience helper returning captured TX string from a [`Pl011Uart`] mapped at `uart_base`.
#[must_use]
pub fn read_pl011_tx(machine: &Machine, chip_id: ChipId, uart_base: u64) -> Option<String> {
    machine
        .chip(chip_id)?
        .bus()
        .device_as::<Pl011Uart>(uart_base)
        .map(Pl011Uart::tx_string)
}

/// Construct an `aarch64_virt` machine booted at Non-Secure `EL2h` (hypervisor / pKVM mode).
pub fn aarch64_virt_el2_with_ram(
    decoder: Arc<dyn Decoder>,
    ram_size: u64,
) -> Result<Machine, SysError> {
    let mut machine = aarch64_virt_with_ram(decoder, ram_size)?;
    if let Some(chip) = machine.chip_mut(ChipId(0)) {
        if let Some(el3) = chip.el3_mut() {
            el3.current_el = ExceptionLevel::El2;
        }
        if chip
            .emu()
            .isa_info()
            .registers
            .by_name("currentel")
            .is_some()
        {
            let _res = chip.emu_mut().set_reg("currentel", 0x8u128);
        }
        chip.sync_mmu_mode();
    }
    Ok(machine)
}

/// Convenience helper returning captured legacy COM1 (`0x3f8`) TX output on `chip_id`.
#[must_use]
pub fn read_x86_com1_tx(machine: &Machine, chip_id: ChipId) -> Option<String> {
    machine.chip(chip_id)?.com1_tx_string()
}

/// Attach a [`crate::VirtioGpu`] device at `mmio_base` on `chip_id` (wrapped in [`VirtioMmio`]).
pub fn attach_virtio_gpu(
    machine: &mut Machine,
    chip_id: ChipId,
    mmio_base: u64,
    irq: Option<u32>,
    width: u32,
    height: u32,
) -> Result<(), SysError> {
    let chip = machine
        .chip_mut(chip_id)
        .ok_or(SysError::UnknownChip(chip_id))?;
    chip.map_peripheral(
        mmio_base,
        Box::new(VirtioMmio::new(
            "virtio-gpu",
            irq,
            Box::new(crate::periph::VirtioGpu::new(width, height)),
        )),
    )
}

/// Attach a [`crate::VirtioInput`] device at `mmio_base` on `chip_id` (wrapped in [`VirtioMmio`]).
pub fn attach_virtio_input(
    machine: &mut Machine,
    chip_id: ChipId,
    mmio_base: u64,
    irq: Option<u32>,
    device: crate::periph::VirtioInput,
) -> Result<(), SysError> {
    let chip = machine
        .chip_mut(chip_id)
        .ok_or(SysError::UnknownChip(chip_id))?;
    let name = device.default_name();
    chip.map_peripheral(
        mmio_base,
        Box::new(VirtioMmio::new(name, irq, Box::new(device))),
    )
}

/// Format Linux `CONFIG_VIRTIO_MMIO_CMDLINE_DEVICES` arguments (`virtio_mmio.device=...`) for all
/// IRQ-wired [`VirtioMmio`] peripherals mapped on `ChipId(0)` of `machine`.
#[must_use]
pub fn virtio_mmio_cmdline_args(machine: &Machine) -> String {
    let Some(chip) = machine.chip(ChipId(0)) else {
        return String::new();
    };
    let mut parts = Vec::new();
    for mapping in chip.bus().mappings_info() {
        if let Some(mmio) = chip.bus().device_as::<VirtioMmio>(mapping.base)
            && let Some(irq) = mmio.irq_id()
        {
            parts.push(format!(
                "virtio_mmio.device={:#x}@{:#x}:{irq}",
                mapping.size, mapping.base
            ));
        }
    }
    parts.join(" ")
}

/// Attach a [`crate::DartIommu`] peripheral at `mmio_base` on `chip_id`.
pub fn attach_dart_iommu(
    machine: &mut Machine,
    chip_id: ChipId,
    name: impl Into<String>,
    mmio_base: u64,
    page_shift: u8,
) -> Result<(), SysError> {
    let chip = machine
        .chip_mut(chip_id)
        .ok_or(SysError::UnknownChip(chip_id))?;
    chip.map_peripheral(
        mmio_base,
        Box::new(crate::iommu_ext::DartIommu::new(name, page_shift)),
    )
}

/// Attach a [`crate::RiscvIommu`] peripheral (1/2/3-level DDT, `Sv39`/`Sv48` + `Sv39x4`/`Sv48x4`)
/// at `mmio_base` on `chip_id`.
pub fn attach_riscv_iommu(
    machine: &mut Machine,
    chip_id: ChipId,
    name: impl Into<String>,
    mmio_base: u64,
) -> Result<(), SysError> {
    let chip = machine
        .chip_mut(chip_id)
        .ok_or(SysError::UnknownChip(chip_id))?;
    chip.map_peripheral(
        mmio_base,
        Box::new(crate::iommu_riscv::RiscvIommu::new(name)),
    )
}

/// Attach a [`crate::VtdIommu`] peripheral at `mmio_base` on `chip_id`.
pub fn attach_vtd_iommu(
    machine: &mut Machine,
    chip_id: ChipId,
    name: impl Into<String>,
    mmio_base: u64,
) -> Result<(), SysError> {
    let chip = machine
        .chip_mut(chip_id)
        .ok_or(SysError::UnknownChip(chip_id))?;
    chip.map_peripheral(mmio_base, Box::new(crate::iommu_ext::VtdIommu::new(name)))
}

/// Convenience helper returning captured TX string from a [`Uart16550`] mapped at `uart_base`.
#[must_use]
pub fn read_uart16550_tx(machine: &Machine, chip_id: ChipId, uart_base: u64) -> Option<String> {
    machine
        .chip(chip_id)?
        .bus()
        .device_as::<Uart16550>(uart_base)
        .map(Uart16550::tx_string)
}

/// Canonical memory map for [`arm_virt`] (ARMv7-A `virt` board matching QEMU `-M virt`).
pub mod arm_virt_map {
    /// GICv3 distributor base address.
    pub const GICD_BASE: u64 = super::aarch64_virt_map::GICD_BASE;
    /// GICv3 redistributor base address.
    pub const GICR_BASE: u64 = super::aarch64_virt_map::GICR_BASE;
    /// PL011 UART base address.
    pub const UART_BASE: u64 = super::aarch64_virt_map::UART_BASE;
    /// PL011 UART SPI IRQ number.
    pub const UART_IRQ: u32 = super::aarch64_virt_map::UART_IRQ;
    /// PL031 RTC base address.
    pub const RTC_BASE: u64 = super::aarch64_virt_map::RTC_BASE;
    /// PL031 RTC SPI IRQ number.
    pub const RTC_IRQ: u32 = super::aarch64_virt_map::RTC_IRQ;
    /// ARM Generic Timer virtual frame base address.
    pub const TIMER_BASE: u64 = super::aarch64_virt_map::TIMER_BASE;
    /// ARM Generic Timer PPI IRQ number.
    pub const TIMER_IRQ: u32 = super::aarch64_virt_map::TIMER_IRQ;
    /// VirtIO block MMIO v2 base address.
    pub const VIRTIO_BLK_BASE: u64 = super::aarch64_virt_map::VIRTIO_BLK_BASE;
    /// VirtIO block SPI IRQ number.
    pub const VIRTIO_BLK_IRQ: u32 = super::aarch64_virt_map::VIRTIO_BLK_IRQ;
    /// VirtIO RNG MMIO v2 base address.
    pub const VIRTIO_RNG_BASE: u64 = super::aarch64_virt_map::VIRTIO_RNG_BASE;
    /// VirtIO RNG SPI IRQ number.
    pub const VIRTIO_RNG_IRQ: u32 = super::aarch64_virt_map::VIRTIO_RNG_IRQ;
    /// VirtIO console MMIO v2 base address.
    pub const VIRTIO_CONSOLE_BASE: u64 = super::aarch64_virt_map::VIRTIO_CONSOLE_BASE;
    /// VirtIO console SPI IRQ number.
    pub const VIRTIO_CONSOLE_IRQ: u32 = super::aarch64_virt_map::VIRTIO_CONSOLE_IRQ;
    /// VirtIO network MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_NET_BASE: u64 = super::aarch64_virt_map::VIRTIO_NET_BASE;
    /// VirtIO network SPI IRQ number.
    pub const VIRTIO_NET_IRQ: u32 = super::aarch64_virt_map::VIRTIO_NET_IRQ;
    /// VirtIO GPU MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_GPU_BASE: u64 = super::aarch64_virt_map::VIRTIO_GPU_BASE;
    /// VirtIO GPU SPI IRQ number.
    pub const VIRTIO_GPU_IRQ: u32 = super::aarch64_virt_map::VIRTIO_GPU_IRQ;
    /// VirtIO keyboard MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_KBD_BASE: u64 = super::aarch64_virt_map::VIRTIO_KBD_BASE;
    /// VirtIO keyboard SPI IRQ number.
    pub const VIRTIO_KBD_IRQ: u32 = super::aarch64_virt_map::VIRTIO_KBD_IRQ;
    /// VirtIO pointer/tablet MMIO v2 base address (optional dynamic attachment slot).
    pub const VIRTIO_PTR_BASE: u64 = super::aarch64_virt_map::VIRTIO_PTR_BASE;
    /// VirtIO pointer/tablet SPI IRQ number.
    pub const VIRTIO_PTR_IRQ: u32 = super::aarch64_virt_map::VIRTIO_PTR_IRQ;
    /// Primary RAM base address (`1 GiB`).
    pub const RAM_BASE: u64 = super::aarch64_virt_map::RAM_BASE;
}

/// Construct an `arm_virt` (ARM32/ARMv7-A) machine with [`DEFAULT_RAM_SIZE`] (`16 MiB`).
pub fn arm_virt(decoder: Arc<dyn Decoder>) -> Result<Machine, SysError> {
    arm_virt_with_ram(decoder, DEFAULT_RAM_SIZE)
}

/// Construct an `arm_virt` (ARM32/ARMv7-A) machine with `GicV3`, `Pl011Uart`,
/// `ArmGenericTimer`, and three `VirtioMmio` devices (`blk`, `rng`, `console`).
pub fn arm_virt_with_ram(decoder: Arc<dyn Decoder>, ram_size: u64) -> Result<Machine, SysError> {
    let mut machine = Machine::new();
    let cfg = ChipConfig::new(ChipId(0), "arm0");
    let mut chip = Chip::new(cfg, crate::arm_sys_dec::Armv7SysDecoder::wrap(decoder))?;
    chip.map_ram(
        arm_virt_map::RAM_BASE,
        ram_size,
        PagePerm::RWX | PagePerm::INIT,
    )?;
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
        arm_virt_map::RTC_BASE,
        Box::new(Pl031Rtc::new("pl031", Some(arm_virt_map::RTC_IRQ))),
    )?;
    chip.map_peripheral(
        arm_virt_map::TIMER_BASE,
        Box::new(ArmGenericTimer::new(
            "arm-generic-timer",
            100_000_000,
            arm_virt_map::TIMER_IRQ,
        )),
    )?;
    chip.map_peripheral(
        arm_virt_map::VIRTIO_BLK_BASE,
        Box::new(VirtioMmio::new(
            "virtio-blk",
            Some(arm_virt_map::VIRTIO_BLK_IRQ),
            Box::new(VirtioBlk::new(DEFAULT_VIRTIO_BLK_SECTORS)),
        )),
    )?;
    chip.map_peripheral(
        arm_virt_map::VIRTIO_RNG_BASE,
        Box::new(VirtioMmio::new(
            "virtio-rng",
            Some(arm_virt_map::VIRTIO_RNG_IRQ),
            Box::new(VirtioRng::new(DEFAULT_VIRTIO_RNG_SEED)),
        )),
    )?;
    chip.map_peripheral(
        arm_virt_map::VIRTIO_CONSOLE_BASE,
        Box::new(VirtioMmio::new(
            "virtio-console",
            Some(arm_virt_map::VIRTIO_CONSOLE_IRQ),
            Box::new(VirtioConsole::new()),
        )),
    )?;
    chip.set_priv_level(Some(1));
    let space = chip.default_space();
    chip.emu_mut()
        .set_pc(Address::new(space, arm_virt_map::RAM_BASE));
    machine.add_chip(chip)?;
    Ok(machine)
}
