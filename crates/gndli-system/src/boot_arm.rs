//! Clean-room ARM32 (`arm_virt`) FDT v17 builder and Linux `Image`/`zImage` boot loader.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, and deterministic.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::Address;

use crate::boards::arm_virt_map;
use crate::boot::{BoardFdtExtras, BootInfo, FdtBuilder, VirtioMmioFdtSlot};
use crate::boot_fdt::{
    emit_gic_virtio_node, emit_simplefb_chosen, emit_simplefb_reserved,
    merge_attached_virtio_extras,
};
use crate::error::SysError;
use crate::machine::Machine;
use crate::mmu::{Armv7Mmu, ChipTranslator};
use crate::time::ChipId;

/// Standard ARM32 Linux uncompressed `Image` `TEXT_OFFSET` (`32 KiB`).
pub const ARM_IMAGE_TEXT_OFFSET: u64 = 0x8000;

/// Build a Linux-compatible DTB for [`crate::arm_virt`].
pub fn build_arm_virt_dtb(
    ram_base: u64,
    ram_size: u64,
    num_cpus: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
) -> Result<Vec<u8>, SysError> {
    build_arm_virt_dtb_with_extras(
        ram_base,
        ram_size,
        num_cpus,
        cmdline,
        initrd,
        &BoardFdtExtras::default(),
    )
}

/// Build a Linux-compatible DTB for [`crate::arm_virt`] with optional attached VirtIO slots and
/// `simple-framebuffer`.
pub fn build_arm_virt_dtb_with_extras(
    ram_base: u64,
    ram_size: u64,
    num_cpus: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
    extras: &BoardFdtExtras,
) -> Result<Vec<u8>, SysError> {
    const PH_GIC: u32 = 1;
    const PH_CLK: u32 = 2;
    let mut fdt = FdtBuilder::new();
    fdt.begin_node("");
    fdt.property_str("compatible", "linux,dummy-virt");
    fdt.property_u32("#address-cells", 2);
    fdt.property_u32("#size-cells", 2);
    fdt.property_u32("interrupt-parent", PH_GIC);

    fdt.begin_node("chosen");
    fdt.property_str("bootargs", cmdline);
    fdt.property_str(
        "stdout-path",
        &format!("/pl011@{:x}", arm_virt_map::UART_BASE),
    );
    if let Some((start, end)) = initrd {
        fdt.property_u64("linux,initrd-start", start);
        fdt.property_u64("linux,initrd-end", end);
    }
    if let Some(ref fb) = extras.simplefb {
        emit_simplefb_chosen(&mut fdt, fb)?;
    }
    fdt.end_node();

    fdt.begin_node(&format!("memory@{ram_base:x}"));
    fdt.property_str("device_type", "memory");
    fdt.property_u64_list("reg", &[ram_base, ram_size]);
    fdt.end_node();

    if let Some(ref fb) = extras.simplefb {
        emit_simplefb_reserved(&mut fdt, ram_base, ram_size, fb)?;
    }

    fdt.begin_node("cpus");
    fdt.property_u32("#address-cells", 1);
    fdt.property_u32("#size-cells", 0);
    for i in 0..num_cpus.clamp(1, 64) {
        fdt.begin_node(&format!("cpu@{i}"));
        fdt.property_str("device_type", "cpu");
        fdt.property_str("compatible", "arm,cortex-a15");
        fdt.property_str("enable-method", "psci");
        fdt.property_u32("reg", i);
        fdt.end_node();
    }
    fdt.end_node();

    fdt.begin_node("psci");
    fdt.property_str_list("compatible", &["arm,psci-1.0", "arm,psci-0.2"]);
    fdt.property_str("method", "hvc");
    fdt.end_node();

    fdt.begin_node("apb-pclk");
    fdt.property_str("compatible", "fixed-clock");
    fdt.property_u32("#clock-cells", 0);
    fdt.property_u32("clock-frequency", 24_000_000);
    fdt.property_str("clock-output-names", "clk24mhz");
    fdt.property_u32("phandle", PH_CLK);
    fdt.end_node();

    fdt.begin_node(&format!("intc@{:x}", arm_virt_map::GICD_BASE));
    fdt.property_str("compatible", "arm,gic-v3");
    fdt.property_u32("#interrupt-cells", 3);
    fdt.property_empty("interrupt-controller");
    fdt.property_u64_list(
        "reg",
        &[
            arm_virt_map::GICD_BASE,
            0x1_0000,
            arm_virt_map::GICR_BASE,
            0x00f6_0000,
        ],
    );
    fdt.property_u32("phandle", PH_GIC);
    fdt.end_node();

    fdt.begin_node("timer");
    fdt.property_str("compatible", "arm,armv7-timer");
    fdt.property_empty("always-on");
    fdt.property_u32_list(
        "interrupts",
        &[1, 13, 0x04, 1, 14, 0x04, 1, 11, 0x04, 1, 10, 0x04],
    );
    fdt.end_node();

    fdt.begin_node(&format!("pl011@{:x}", arm_virt_map::UART_BASE));
    fdt.property_str_list("compatible", &["arm,pl011", "arm,primecell"]);
    fdt.property_u64_list("reg", &[arm_virt_map::UART_BASE, 0x1000]);
    fdt.property_u32_list("interrupts", &[0, arm_virt_map::UART_IRQ - 32, 0x04]);
    fdt.property_u32_list("clocks", &[PH_CLK, PH_CLK]);
    fdt.property_str_list("clock-names", &["uartclk", "apb_pclk"]);
    fdt.end_node();

    fdt.begin_node(&format!("pl031@{:x}", arm_virt_map::RTC_BASE));
    fdt.property_str_list("compatible", &["arm,pl031", "arm,primecell"]);
    fdt.property_u64_list("reg", &[arm_virt_map::RTC_BASE, 0x1000]);
    fdt.property_u32_list("interrupts", &[0, arm_virt_map::RTC_IRQ - 32, 0x04]);
    fdt.property_u32_list("clocks", &[PH_CLK]);
    fdt.property_str_list("clock-names", &["apb_pclk"]);
    fdt.end_node();

    for (base, irq) in [
        (arm_virt_map::VIRTIO_BLK_BASE, arm_virt_map::VIRTIO_BLK_IRQ),
        (arm_virt_map::VIRTIO_RNG_BASE, arm_virt_map::VIRTIO_RNG_IRQ),
        (
            arm_virt_map::VIRTIO_CONSOLE_BASE,
            arm_virt_map::VIRTIO_CONSOLE_IRQ,
        ),
    ] {
        emit_gic_virtio_node(&mut fdt, base, irq)?;
    }
    for slot in &extras.virtio_slots {
        emit_gic_virtio_node(&mut fdt, slot.base, slot.irq)?;
    }

    fdt.end_node();
    fdt.finish()
}

/// Load an ARM32 Linux uncompressed `Image` (or `zImage`) into `machine` at `ram_base + 0x8000`
/// following `Documentation/arch/arm/booting.rst` (`r0 = 0`, `r1 = 0xffff_ffff`, `r2 = dtb`,
/// `cpsr = 0x1d3` SVC mode, MMU disabled) and attach [`Armv7Mmu`].
pub fn load_arm_linux(
    machine: &mut Machine,
    image: &[u8],
    cmdline: &str,
    initrd: Option<&[u8]>,
    ram_base: u64,
    ram_size: u64,
) -> Result<BootInfo, SysError> {
    load_arm_linux_with_extras(
        machine,
        image,
        cmdline,
        initrd,
        ram_base,
        ram_size,
        &BoardFdtExtras::default(),
    )
}

/// Load an ARM32 Linux uncompressed `Image` (or `zImage`) plus DTB with merged attached VirtIO
/// slots and caller-supplied [`BoardFdtExtras`].
pub fn load_arm_linux_with_extras(
    machine: &mut Machine,
    image: &[u8],
    cmdline: &str,
    initrd: Option<&[u8]>,
    ram_base: u64,
    ram_size: u64,
    extras: &BoardFdtExtras,
) -> Result<BootInfo, SysError> {
    if image.is_empty() {
        return Err(SysError::InvalidConfig(
            "empty ARM kernel image".to_string(),
        ));
    }
    let ram_end = ram_base
        .checked_add(ram_size)
        .ok_or_else(|| SysError::InvalidConfig("ARM RAM range overflow".to_string()))?;
    let chip = machine
        .chip_mut(ChipId(0))
        .ok_or(SysError::UnknownChip(ChipId(0)))?;

    let kernel_addr = ram_base
        .checked_add(ARM_IMAGE_TEXT_OFFSET)
        .ok_or_else(|| SysError::InvalidConfig("ARM kernel offset overflow".to_string()))?;
    let kernel_end = kernel_addr
        .checked_add(image.len() as u64)
        .ok_or_else(|| SysError::InvalidConfig("ARM kernel size overflow".to_string()))?;
    if kernel_end > ram_end {
        return Err(SysError::InvalidConfig(
            "ARM kernel image does not fit in RAM".to_string(),
        ));
    }
    chip.load_phys(kernel_addr, image)?;

    // Place initrd & DTB well above kernel `.bss` (2 MiB-aligned after kernel_end + 4 MiB).
    let mut cursor = align_up(kernel_end.saturating_add(0x0040_0000), 0x0020_0000)?;
    let initrd_range = if let Some(rd) = initrd {
        let rd_end = cursor
            .checked_add(rd.len() as u64)
            .ok_or_else(|| SysError::InvalidConfig("initrd range overflow".to_string()))?;
        if rd_end > ram_end {
            return Err(SysError::InvalidConfig(
                "initrd does not fit in RAM".to_string(),
            ));
        }
        chip.load_phys(cursor, rd)?;
        let range = (cursor, rd_end);
        cursor = align_up(rd_end, 0x1000)?;
        Some(range)
    } else {
        None
    };

    let merged_extras = merge_attached_virtio_extras(
        chip,
        &[
            arm_virt_map::VIRTIO_BLK_BASE,
            arm_virt_map::VIRTIO_RNG_BASE,
            arm_virt_map::VIRTIO_CONSOLE_BASE,
        ],
        &[
            VirtioMmioFdtSlot {
                base: arm_virt_map::VIRTIO_NET_BASE,
                irq: arm_virt_map::VIRTIO_NET_IRQ,
            },
            VirtioMmioFdtSlot {
                base: arm_virt_map::VIRTIO_GPU_BASE,
                irq: arm_virt_map::VIRTIO_GPU_IRQ,
            },
            VirtioMmioFdtSlot {
                base: arm_virt_map::VIRTIO_KBD_BASE,
                irq: arm_virt_map::VIRTIO_KBD_IRQ,
            },
            VirtioMmioFdtSlot {
                base: arm_virt_map::VIRTIO_PTR_BASE,
                irq: arm_virt_map::VIRTIO_PTR_IRQ,
            },
        ],
        extras,
    );
    let dtb = build_arm_virt_dtb_with_extras(
        ram_base,
        ram_size,
        1,
        cmdline,
        initrd_range,
        &merged_extras,
    )?;
    let dtb_addr = align_up(cursor, 0x1000)?;
    if dtb_addr
        .checked_add(dtb.len() as u64)
        .is_none_or(|e| e > ram_end)
    {
        return Err(SysError::InvalidConfig(
            "DTB does not fit in RAM".to_string(),
        ));
    }
    chip.load_phys(dtb_addr, &dtb)?;

    for (reg, val) in [
        ("r0", 0u128),
        ("r1", 0xffff_ffffu128),
        ("r2", u128::from(dtb_addr)),
        ("cpsr", 0x1d3u128),
    ] {
        if chip.emu().isa_info().registers.by_name(reg).is_some() {
            let _res = chip.emu_mut().set_reg(reg, val);
        }
    }
    chip.set_translator(Some(ChipTranslator::from_armv7(Arc::new(Mutex::new(
        Armv7Mmu::new(),
    )))));
    chip.set_auto_sync_paging(true);
    let space = chip.default_space();
    chip.emu_mut().set_pc(Address::new(space, kernel_addr));
    Ok(BootInfo {
        entry_pc: kernel_addr,
        kernel_addr,
        kernel_size: image.len() as u64,
        boot_param_addr: Some(dtb_addr),
        initrd_range,
    })
}

fn align_up(val: u64, align: u64) -> Result<u64, SysError> {
    if align <= 1 {
        return Ok(val);
    }
    val.checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or_else(|| SysError::InvalidConfig(format!("align_up overflow for {val:#x}")))
}
