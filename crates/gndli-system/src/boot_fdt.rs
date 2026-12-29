//! Clean-room Flattened Device Tree (FDT v17) builder and `virt` board DTB emitters.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, and deterministic. When no optional
//! VirtIO slots or `simple-framebuffer` are present in [`BoardFdtExtras`], emitted DTBs match
//! the base `virt` board blobs byte-for-byte.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::boards::{aarch64_virt_map, riscv64_virt_map};
use crate::chip::Chip;
use crate::error::SysError;
use crate::periph::{
    PLIC_BASE, PLIC_NUM_SOURCES, PLIC_SIZE, SimpleFbConfig, SimpleFbFormat, VirtioMmio,
};

/// FDT header magic (`0xd00dfeed`, big-endian on wire).
pub const FDT_MAGIC: u32 = 0xd00d_feed;
/// FDT format version (`17`).
pub const FDT_VERSION: u32 = 17;
/// FDT last compatible version (`16`).
pub const FDT_LAST_COMP_VERSION: u32 = 16;

const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_END: u32 = 9;

/// Inclusive-base physical address range `(base, size)` in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysRange {
    /// Guest physical base address.
    pub base: u64,
    /// Span length in bytes.
    pub size: u64,
}

/// One optional `virtio,mmio` slot appended to a generated board DTB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioMmioFdtSlot {
    /// Guest physical MMIO base address.
    pub base: u64,
    /// Interrupt number (GICv3 INTID `>= 32` for SPIs on ARM/AArch64; PLIC source on RISC-V).
    pub irq: u32,
}

/// Optional extra FDT entries appended to a board DTB when attached or configured.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BoardFdtExtras {
    /// Additional `virtio,mmio` slots (e.g. `virtio-net`, `virtio-gpu`, `virtio-kbd`, `virtio-ptr`).
    pub virtio_slots: Vec<VirtioMmioFdtSlot>,
    /// Optional `simple-framebuffer` node emitted under `/chosen` (and `/reserved-memory` when in RAM).
    pub simplefb: Option<SimpleFbConfig>,
}

/// Clean-room big-endian Flattened Device Tree (DTB v17) builder.
#[derive(Clone, Debug, Default)]
pub struct FdtBuilder {
    struct_buf: Vec<u8>,
    strings_buf: Vec<u8>,
    string_offsets: BTreeMap<String, u32>,
    depth: usize,
    underflow: bool,
    boot_cpuid_phys: u32,
}

impl FdtBuilder {
    /// Create an empty FDT builder with `boot_cpuid_phys = 0`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `boot_cpuid_phys` header field.
    pub fn set_boot_cpuid_phys(&mut self, id: u32) {
        self.boot_cpuid_phys = id;
    }

    /// Open a child node named `name` (use `""` for the root node).
    pub fn begin_node(&mut self, name: &str) {
        self.struct_buf
            .extend_from_slice(&FDT_BEGIN_NODE.to_be_bytes());
        self.struct_buf.extend_from_slice(name.as_bytes());
        self.struct_buf.push(0);
        align4(&mut self.struct_buf);
        self.depth += 1;
    }

    /// Close the most recently opened node.
    pub fn end_node(&mut self) {
        if self.depth == 0 {
            self.underflow = true;
            return;
        }
        self.depth -= 1;
        self.struct_buf
            .extend_from_slice(&FDT_END_NODE.to_be_bytes());
    }

    fn intern_string(&mut self, name: &str) -> u32 {
        if let Some(&off) = self.string_offsets.get(name) {
            return off;
        }
        let off = self.strings_buf.len() as u32;
        self.strings_buf.extend_from_slice(name.as_bytes());
        self.strings_buf.push(0);
        let _prev = self.string_offsets.insert(name.to_string(), off);
        off
    }

    /// Emit a property `name` with raw big-endian `value` bytes.
    pub fn property(&mut self, name: &str, value: &[u8]) {
        let nameoff = self.intern_string(name);
        self.struct_buf.extend_from_slice(&FDT_PROP.to_be_bytes());
        self.struct_buf
            .extend_from_slice(&(value.len() as u32).to_be_bytes());
        self.struct_buf.extend_from_slice(&nameoff.to_be_bytes());
        self.struct_buf.extend_from_slice(value);
        align4(&mut self.struct_buf);
    }

    /// Emit an empty (boolean) property.
    pub fn property_empty(&mut self, name: &str) {
        self.property(name, &[]);
    }

    /// Emit a single big-endian `u32` cell property.
    pub fn property_u32(&mut self, name: &str, val: u32) {
        self.property(name, &val.to_be_bytes());
    }

    /// Emit a single big-endian `u64` property.
    pub fn property_u64(&mut self, name: &str, val: u64) {
        self.property(name, &val.to_be_bytes());
    }

    /// Emit a slice of big-endian `u32` cells.
    pub fn property_u32_list(&mut self, name: &str, vals: &[u32]) {
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        self.property(name, &buf);
    }

    /// Emit a slice of big-endian `u64` pairs/values.
    pub fn property_u64_list(&mut self, name: &str, vals: &[u64]) {
        let mut buf = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        self.property(name, &buf);
    }

    /// Emit a NUL-terminated string property.
    pub fn property_str(&mut self, name: &str, val: &str) {
        let mut buf = Vec::with_capacity(val.len() + 1);
        buf.extend_from_slice(val.as_bytes());
        buf.push(0);
        self.property(name, &buf);
    }

    /// Emit a list of concatenated NUL-terminated strings (`compatible`, etc.).
    pub fn property_str_list(&mut self, name: &str, vals: &[&str]) {
        let mut buf = Vec::new();
        for s in vals {
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
        }
        self.property(name, &buf);
    }

    /// Finalize and return the complete DTB v17 binary blob.
    pub fn finish(mut self) -> Result<Vec<u8>, SysError> {
        if self.underflow {
            return Err(SysError::InvalidConfig(
                "FDT has unmatched end_node()".to_string(),
            ));
        }
        if self.depth != 0 {
            return Err(SysError::InvalidConfig(format!(
                "FDT has {} unclosed node(s)",
                self.depth
            )));
        }
        self.struct_buf.extend_from_slice(&FDT_END.to_be_bytes());
        let header_size: u32 = 40;
        let off_mem_rsvmap: u32 = 48; // 8-byte aligned
        let mem_rsvmap_size: u32 = 16; // empty terminator (0, 0)
        let off_dt_struct = off_mem_rsvmap + mem_rsvmap_size;
        let size_dt_struct = u32::try_from(self.struct_buf.len())
            .map_err(|_| SysError::InvalidConfig("FDT struct block exceeds 4 GiB".to_string()))?;
        let off_dt_strings = off_dt_struct
            .checked_add(size_dt_struct)
            .ok_or_else(|| SysError::InvalidConfig("FDT offset overflow".to_string()))?;
        let size_dt_strings = u32::try_from(self.strings_buf.len())
            .map_err(|_| SysError::InvalidConfig("FDT strings block exceeds 4 GiB".to_string()))?;
        let raw_total = off_dt_strings
            .checked_add(size_dt_strings)
            .ok_or_else(|| SysError::InvalidConfig("FDT total size overflow".to_string()))?;
        let totalsize = raw_total
            .checked_add(7)
            .map(|v| v & !7)
            .ok_or_else(|| SysError::InvalidConfig("FDT total size overflow".to_string()))?;

        let mut out = Vec::with_capacity(totalsize as usize);
        for word in [
            FDT_MAGIC,
            totalsize,
            off_dt_struct,
            off_dt_strings,
            off_mem_rsvmap,
            FDT_VERSION,
            FDT_LAST_COMP_VERSION,
            self.boot_cpuid_phys,
            size_dt_strings,
            size_dt_struct,
        ] {
            out.extend_from_slice(&word.to_be_bytes());
        }
        debug_assert_eq!(out.len(), header_size as usize);
        out.resize(off_mem_rsvmap as usize, 0);
        out.extend_from_slice(&[0u8; 16]); // terminator
        out.extend_from_slice(&self.struct_buf);
        out.extend_from_slice(&self.strings_buf);
        out.resize(totalsize as usize, 0);
        Ok(out)
    }
}

fn align4(buf: &mut Vec<u8>) {
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
}

/// Merge attached optional [`VirtioMmio`] devices on `chip` with caller-supplied `extras`.
pub(crate) fn merge_attached_virtio_extras(
    chip: &Chip,
    default_bases: &[u64],
    known_optional: &[VirtioMmioFdtSlot],
    extras: &BoardFdtExtras,
) -> BoardFdtExtras {
    let mut seen: BTreeSet<u64> = default_bases.iter().copied().collect();
    let mut slots = Vec::new();
    for &slot in known_optional {
        if !seen.contains(&slot.base)
            && let Some(mmio) = chip.bus().device_as::<VirtioMmio>(slot.base)
        {
            let irq = mmio.irq_id().unwrap_or(slot.irq);
            slots.push(VirtioMmioFdtSlot {
                base: slot.base,
                irq,
            });
            let _ins = seen.insert(slot.base);
        }
    }
    for mapping in chip.bus().mappings_info() {
        if !seen.contains(&mapping.base)
            && let Some(mmio) = chip.bus().device_as::<VirtioMmio>(mapping.base)
            && let Some(irq) = mmio.irq_id()
        {
            slots.push(VirtioMmioFdtSlot {
                base: mapping.base,
                irq,
            });
            let _ins = seen.insert(mapping.base);
        }
    }
    for &slot in &extras.virtio_slots {
        if seen.insert(slot.base) {
            slots.push(slot);
        }
    }
    BoardFdtExtras {
        virtio_slots: slots,
        simplefb: extras.simplefb,
    }
}

/// Emit a `/chosen/framebuffer@...` `simple-framebuffer` child node (inside an open `chosen` node).
pub(crate) fn emit_simplefb_chosen(
    fdt: &mut FdtBuilder,
    fb: &SimpleFbConfig,
) -> Result<(), SysError> {
    let len = fb.validate()? as u64;
    let stride = fb.stride_bytes().ok_or_else(|| {
        SysError::InvalidConfig(format!(
            "simple-framebuffer stride overflow for {}",
            fb.width
        ))
    })?;
    fdt.property_u32("#address-cells", 2);
    fdt.property_u32("#size-cells", 2);
    fdt.property_empty("ranges");
    fdt.begin_node(&format!("framebuffer@{:x}", fb.base));
    fdt.property_str("compatible", "simple-framebuffer");
    fdt.property_u64_list("reg", &[fb.base, len]);
    fdt.property_u32("width", fb.width);
    fdt.property_u32("height", fb.height);
    fdt.property_u32("stride", stride);
    fdt.property_str("format", SimpleFbFormat::Xrgb8888.fdt_name());
    fdt.end_node();
    Ok(())
}

/// Emit a `/reserved-memory` node when `fb` overlaps `[ram_base, ram_base + ram_size)`.
pub(crate) fn emit_simplefb_reserved(
    fdt: &mut FdtBuilder,
    ram_base: u64,
    ram_size: u64,
    fb: &SimpleFbConfig,
) -> Result<(), SysError> {
    let len = fb.validate()? as u64;
    let fb_end = fb.base.saturating_add(len);
    let ram_end = ram_base.saturating_add(ram_size);
    if fb.base >= ram_end || fb_end <= ram_base {
        return Ok(());
    }
    fdt.begin_node("reserved-memory");
    fdt.property_u32("#address-cells", 2);
    fdt.property_u32("#size-cells", 2);
    fdt.property_empty("ranges");
    fdt.begin_node(&format!("framebuffer@{:x}", fb.base));
    fdt.property_u64_list("reg", &[fb.base, len]);
    fdt.property_empty("no-map");
    fdt.end_node();
    fdt.end_node();
    Ok(())
}

/// Emit a GICv3-wired `virtio,mmio` node, validating that `irq` is an SPI (`>= 32`).
pub(crate) fn emit_gic_virtio_node(
    fdt: &mut FdtBuilder,
    base: u64,
    irq: u32,
) -> Result<(), SysError> {
    let spi = irq.checked_sub(32).ok_or_else(|| {
        SysError::InvalidConfig(format!(
            "virtio,mmio@{base:x} IRQ {irq} must be a GIC SPI (>= 32)"
        ))
    })?;
    fdt.begin_node(&format!("virtio_mmio@{base:x}"));
    fdt.property_str("compatible", "virtio,mmio");
    fdt.property_u64_list("reg", &[base, 0x200]);
    fdt.property_u32_list("interrupts", &[0, spi, 0x01]);
    fdt.end_node();
    Ok(())
}

/// Build a Linux-compatible DTB for [`crate::aarch64_virt`].
pub fn build_aarch64_virt_dtb(
    ram_base: u64,
    ram_size: u64,
    num_cpus: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
    psci_use_hvc: bool,
) -> Result<Vec<u8>, SysError> {
    build_aarch64_virt_dtb_with_extras(
        ram_base,
        ram_size,
        num_cpus,
        cmdline,
        initrd,
        psci_use_hvc,
        &BoardFdtExtras::default(),
    )
}

/// Build a Linux-compatible DTB for [`crate::aarch64_virt`] with optional attached VirtIO slots
/// and `simple-framebuffer`.
pub fn build_aarch64_virt_dtb_with_extras(
    ram_base: u64,
    ram_size: u64,
    num_cpus: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
    psci_use_hvc: bool,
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
        &format!("/pl011@{:x}", aarch64_virt_map::UART_BASE),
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
        fdt.property_str("compatible", "arm,cortex-a57");
        fdt.property_str("enable-method", "psci");
        fdt.property_u32("reg", i);
        fdt.end_node();
    }
    fdt.end_node();

    fdt.begin_node("psci");
    fdt.property_str_list("compatible", &["arm,psci-1.0", "arm,psci-0.2"]);
    fdt.property_str("method", if psci_use_hvc { "hvc" } else { "smc" });
    fdt.end_node();

    fdt.begin_node("apb-pclk");
    fdt.property_str("compatible", "fixed-clock");
    fdt.property_u32("#clock-cells", 0);
    fdt.property_u32("clock-frequency", 24_000_000);
    fdt.property_str("clock-output-names", "clk24mhz");
    fdt.property_u32("phandle", PH_CLK);
    fdt.end_node();

    fdt.begin_node(&format!("intc@{:x}", aarch64_virt_map::GICD_BASE));
    fdt.property_str("compatible", "arm,gic-v3");
    fdt.property_u32("#interrupt-cells", 3);
    fdt.property_empty("interrupt-controller");
    fdt.property_u64_list(
        "reg",
        &[
            aarch64_virt_map::GICD_BASE,
            0x1_0000,
            aarch64_virt_map::GICR_BASE,
            0x00f6_0000,
        ],
    );
    if !psci_use_hvc {
        // GICv3 maintenance interrupt (PPI 9, level-high) for EL2 KVM/pKVM vgic_hyp_init.
        fdt.property_u32_list("interrupts", &[1, 9, 0x04]);
    }
    fdt.property_u32("phandle", PH_GIC);
    fdt.end_node();

    fdt.begin_node("timer");
    fdt.property_str_list("compatible", &["arm,armv8-timer", "arm,armv7-timer"]);
    fdt.property_empty("always-on");
    // PPIs: 13 (sec phys), 14 (non-sec phys), 11 (virt), 10 (hyp)
    fdt.property_u32_list(
        "interrupts",
        &[1, 13, 0x04, 1, 14, 0x04, 1, 11, 0x04, 1, 10, 0x04],
    );
    fdt.end_node();

    fdt.begin_node(&format!("pl011@{:x}", aarch64_virt_map::UART_BASE));
    fdt.property_str_list("compatible", &["arm,pl011", "arm,primecell"]);
    fdt.property_u64_list("reg", &[aarch64_virt_map::UART_BASE, 0x1000]);
    fdt.property_u32_list("interrupts", &[0, aarch64_virt_map::UART_IRQ - 32, 0x04]);
    fdt.property_u32_list("clocks", &[PH_CLK, PH_CLK]);
    fdt.property_str_list("clock-names", &["uartclk", "apb_pclk"]);
    fdt.end_node();

    fdt.begin_node(&format!("pl031@{:x}", aarch64_virt_map::RTC_BASE));
    fdt.property_str_list("compatible", &["arm,pl031", "arm,primecell"]);
    fdt.property_u64_list("reg", &[aarch64_virt_map::RTC_BASE, 0x1000]);
    fdt.property_u32_list("interrupts", &[0, aarch64_virt_map::RTC_IRQ - 32, 0x04]);
    fdt.property_u32_list("clocks", &[PH_CLK]);
    fdt.property_str_list("clock-names", &["apb_pclk"]);
    fdt.end_node();

    for (base, irq) in [
        (
            aarch64_virt_map::VIRTIO_BLK_BASE,
            aarch64_virt_map::VIRTIO_BLK_IRQ,
        ),
        (
            aarch64_virt_map::VIRTIO_RNG_BASE,
            aarch64_virt_map::VIRTIO_RNG_IRQ,
        ),
        (
            aarch64_virt_map::VIRTIO_CONSOLE_BASE,
            aarch64_virt_map::VIRTIO_CONSOLE_IRQ,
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

/// Build a Linux-compatible DTB for [`crate::riscv64_virt`].
pub fn build_riscv64_virt_dtb(
    ram_base: u64,
    ram_size: u64,
    num_cpus: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
) -> Result<Vec<u8>, SysError> {
    build_riscv64_virt_dtb_with_extras(
        ram_base,
        ram_size,
        num_cpus,
        cmdline,
        initrd,
        &BoardFdtExtras::default(),
    )
}

/// Build a Linux-compatible DTB for [`crate::riscv64_virt`] with optional attached VirtIO slots
/// and `simple-framebuffer`.
pub fn build_riscv64_virt_dtb_with_extras(
    ram_base: u64,
    ram_size: u64,
    num_cpus: u32,
    cmdline: &str,
    initrd: Option<(u64, u64)>,
    extras: &BoardFdtExtras,
) -> Result<Vec<u8>, SysError> {
    let mut fdt = FdtBuilder::new();
    fdt.begin_node("");
    fdt.property_str("compatible", "riscv-virtio");
    fdt.property_u32("#address-cells", 2);
    fdt.property_u32("#size-cells", 2);

    fdt.begin_node("chosen");
    fdt.property_str("bootargs", cmdline);
    fdt.property_str(
        "stdout-path",
        &format!("/soc/serial@{:x}", riscv64_virt_map::UART_BASE),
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

    let n = num_cpus.clamp(1, 64);
    fdt.begin_node("cpus");
    fdt.property_u32("#address-cells", 1);
    fdt.property_u32("#size-cells", 0);
    fdt.property_u32("timebase-frequency", 10_000_000);
    for i in 0..n {
        fdt.begin_node(&format!("cpu@{i}"));
        fdt.property_str("device_type", "cpu");
        fdt.property_str("compatible", "riscv");
        fdt.property_str("riscv,isa", "rv64imafdc");
        fdt.property_str("mmu-type", "riscv,sv39");
        fdt.property_str("status", "okay");
        fdt.property_u32("reg", i);
        fdt.begin_node("interrupt-controller");
        fdt.property_u32("#interrupt-cells", 1);
        fdt.property_empty("interrupt-controller");
        fdt.property_str("compatible", "riscv,cpu-intc");
        fdt.property_u32("phandle", 10 + i);
        fdt.end_node();
        fdt.end_node();
    }
    fdt.end_node();

    fdt.begin_node("soc");
    fdt.property_u32("#address-cells", 2);
    fdt.property_u32("#size-cells", 2);
    fdt.property_str("compatible", "simple-bus");
    fdt.property_empty("ranges");

    fdt.begin_node(&format!("clint@{:x}", riscv64_virt_map::CLINT_BASE));
    fdt.property_str("compatible", "riscv,clint0");
    fdt.property_u64_list("reg", &[riscv64_virt_map::CLINT_BASE, 0x1_0000]);
    let mut clint_irqs = Vec::new();
    for i in 0..n {
        clint_irqs.extend_from_slice(&[10 + i, 3, 10 + i, 7]);
    }
    fdt.property_u32_list("interrupts-extended", &clint_irqs);
    fdt.end_node();

    fdt.begin_node(&format!("interrupt-controller@{PLIC_BASE:x}"));
    fdt.property_u32("phandle", 2);
    fdt.property_u32("#interrupt-cells", 1);
    fdt.property_empty("interrupt-controller");
    fdt.property_str_list("compatible", &["sifive,plic-1.0.0", "riscv,plic0"]);
    fdt.property_u64_list("reg", &[PLIC_BASE, PLIC_SIZE]);
    fdt.property_u32("riscv,ndev", (PLIC_NUM_SOURCES - 1) as u32);
    let mut plic_irqs = Vec::new();
    for i in 0..n {
        plic_irqs.extend_from_slice(&[10 + i, 11, 10 + i, 9]);
    }
    fdt.property_u32_list("interrupts-extended", &plic_irqs);
    fdt.end_node();

    fdt.begin_node(&format!("serial@{:x}", riscv64_virt_map::UART_BASE));
    fdt.property_str("compatible", "ns16550a");
    fdt.property_u64_list("reg", &[riscv64_virt_map::UART_BASE, 0x100]);
    fdt.property_u32("clock-frequency", 3_686_400);
    fdt.property_u32("reg-shift", 0);
    fdt.property_u32("reg-io-width", 1);
    fdt.property_u32("interrupt-parent", 2);
    fdt.property_u32("interrupts", riscv64_virt_map::UART_IRQ);
    fdt.end_node();

    for (base, irq) in [
        (
            riscv64_virt_map::VIRTIO_BLK_BASE,
            riscv64_virt_map::VIRTIO_BLK_IRQ,
        ),
        (
            riscv64_virt_map::VIRTIO_RNG_BASE,
            riscv64_virt_map::VIRTIO_RNG_IRQ,
        ),
        (
            riscv64_virt_map::VIRTIO_CONSOLE_BASE,
            riscv64_virt_map::VIRTIO_CONSOLE_IRQ,
        ),
    ] {
        emit_plic_virtio_node(&mut fdt, base, irq);
    }
    for slot in &extras.virtio_slots {
        emit_plic_virtio_node(&mut fdt, slot.base, slot.irq);
    }

    fdt.end_node();
    fdt.end_node();
    fdt.finish()
}

fn emit_plic_virtio_node(fdt: &mut FdtBuilder, base: u64, irq: u32) {
    fdt.begin_node(&format!("virtio_mmio@{base:x}"));
    fdt.property_str("compatible", "virtio,mmio");
    fdt.property_u64_list("reg", &[base, 0x1000]);
    fdt.property_u32("interrupt-parent", 2);
    fdt.property_u32("interrupts", irq);
    fdt.end_node();
}
