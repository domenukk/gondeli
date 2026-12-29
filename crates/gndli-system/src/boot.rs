//! Clean-room kernel boot loaders, Flattened Device Tree (FDT v17) builder, and minimal
//! RISC-V SBI runtime handler for real full-system Linux boot.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, bounds-checked against truncated or
//! malformed headers, and deterministic (zero host RNG or host clock).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use gndli_core::Address;
use serde::{Deserialize, Serialize};

use crate::boards::{aarch64_virt_map, riscv64_virt_map};
use crate::boot_fdt::merge_attached_virtio_extras;
pub use crate::boot_fdt::{
    BoardFdtExtras, FDT_LAST_COMP_VERSION, FDT_MAGIC, FDT_VERSION, FdtBuilder, PhysRange,
    VirtioMmioFdtSlot, build_aarch64_virt_dtb, build_aarch64_virt_dtb_with_extras,
    build_riscv64_virt_dtb, build_riscv64_virt_dtb_with_extras,
};
pub use crate::boot_sbi::{RiscvSbiHandler, SbiConsoleLog};
use crate::chip::Chip;
use crate::error::SysError;
use crate::machine::Machine;
use crate::mmu::{Aarch64Vmsa, ChipTranslator, ExceptionLevel, RiscvSv};
use crate::periph::{PLIC_BASE, RiscvPlic};
use crate::time::ChipId;

/// AArch64 Linux `Image` header magic `"ARM\x64"` at offset `0x38` (little-endian).
pub const ARM64_IMAGE_MAGIC: u32 = 0x644d_5241;

/// RISC-V Linux `Image` header magic `"RISCV\x00\x00\x00"` / `"RSC\x05"` at offset `0x38`.
pub const RISCV_IMAGE_MAGIC2: u32 = 0x0543_5352;

/// x86 Linux `bzImage` setup header magic `"HdrS"` at offset `0x202`.
pub const X86_BZIMAGE_MAGIC: u32 = 0x5372_6448;

/// Standard x86 `boot_params` ("zero page") physical load address.
pub const X86_BOOT_PARAMS_ADDR: u64 = 0x0000_7000;
/// Standard x86 kernel command-line physical address.
pub const X86_CMDLINE_ADDR: u64 = 0x0002_0000;
/// Standard x86 64-bit GDT physical address.
pub const X86_GDT_ADDR: u64 = 0x0000_5000;
/// Standard x86 initial identity page-table PML4 physical address (`6` pages: `0x9000..0xf000`).
pub const X86_PML4_ADDR: u64 = 0x0000_9000;
/// Standard x86 protected-mode / 64-bit kernel load address (`1 MiB`).
pub const X86_KERNEL_LOAD_ADDR: u64 = 0x0010_0000;

/// Metadata returned after loading a Linux or ELF64 kernel image into a [`Machine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootInfo {
    /// Entry-point address written into the boot CPU's PC.
    pub entry_pc: u64,
    /// Guest physical address where the kernel payload begins.
    pub kernel_addr: u64,
    /// Kernel payload size in bytes.
    pub kernel_size: u64,
    /// Guest physical address of the loaded DTB / `boot_params` (if applicable).
    pub boot_param_addr: Option<u64>,
    /// Guest physical `(start, end)` of the loaded initramfs (if provided).
    pub initrd_range: Option<(u64, u64)>,
}

/// Load a little-endian ELF64 `PT_LOAD` image into `chip`'s guest physical RAM, returning
/// `(entry_pc, lowest_paddr, span_bytes)`.
pub fn load_elf64_segments(chip: &mut Chip, elf: &[u8]) -> Result<(u64, u64, u64), SysError> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return Err(SysError::InvalidConfig(
            "expected little-endian ELF64 image".to_string(),
        ));
    }
    let entry = le_u64(elf, 24);
    let phoff = usize::try_from(le_u64(elf, 32))
        .map_err(|_| SysError::InvalidConfig("ELF64 phoff overflow".to_string()))?;
    let phentsize = le_u16(elf, 54) as usize;
    let phnum = le_u16(elf, 56) as usize;
    if phentsize < 56 || phnum == 0 || phnum > 1024 {
        return Err(SysError::InvalidConfig(
            "invalid ELF64 program header table".to_string(),
        ));
    }
    let mut min_addr = u64::MAX;
    let mut max_end = 0u64;
    let mut loaded = 0usize;
    for i in 0..phnum {
        let off = i
            .checked_mul(phentsize)
            .and_then(|d| phoff.checked_add(d))
            .filter(|&o| o.checked_add(56).is_some_and(|e| e <= elf.len()))
            .ok_or_else(|| SysError::InvalidConfig("truncated ELF64 program header".to_string()))?;
        let p_type = le_u32(elf, off);
        if p_type != 1 {
            continue;
        }
        let p_offset = usize::try_from(le_u64(elf, off + 8))
            .map_err(|_| SysError::InvalidConfig(format!("ELF64 PT_LOAD {i} offset overflow")))?;
        let p_paddr = le_u64(elf, off + 24);
        let p_filesz_u64 = le_u64(elf, off + 32);
        let p_filesz = usize::try_from(p_filesz_u64)
            .map_err(|_| SysError::InvalidConfig(format!("ELF64 PT_LOAD {i} filesz overflow")))?;
        let p_memsz = le_u64(elf, off + 40);
        let seg_end = p_paddr
            .checked_add(p_memsz)
            .ok_or_else(|| SysError::InvalidConfig(format!("ELF64 PT_LOAD {i} paddr overflow")))?;
        if p_filesz_u64 > p_memsz || p_offset.checked_add(p_filesz).is_none_or(|e| e > elf.len()) {
            return Err(SysError::InvalidConfig(format!(
                "invalid ELF64 PT_LOAD segment {i}"
            )));
        }
        if p_filesz > 0 {
            chip.load_phys(p_paddr, &elf[p_offset..p_offset + p_filesz])?;
        }
        let bss = p_memsz.saturating_sub(p_filesz as u64);
        if bss > 0 {
            let chunk = vec![0u8; (bss as usize).min(65_536)];
            let mut rem = bss;
            let mut cur = p_paddr.saturating_add(p_filesz as u64);
            while rem > 0 {
                let take = (rem as usize).min(chunk.len());
                chip.load_phys(cur, &chunk[..take])?;
                cur = cur.saturating_add(take as u64);
                rem -= take as u64;
            }
        }
        min_addr = min_addr.min(p_paddr);
        max_end = max_end.max(seg_end);
        loaded += 1;
    }
    if loaded == 0 {
        return Err(SysError::InvalidConfig(
            "ELF64 contains no PT_LOAD segments".to_string(),
        ));
    }
    Ok((entry, min_addr, max_end.saturating_sub(min_addr)))
}

/// Load an AArch64 Linux `Image` (or ELF64) plus DTB and optional initramfs into `machine`.
///
/// Follows the Linux AArch64 boot protocol: `x0 = dtb_addr`, `x1..=x3 = 0`, `DAIF = 0x3c0`.
/// When `boot_el2` is `true`, seeds `EL2h` (`currentel = 0x8`); otherwise `EL1h` (`0x4`).
pub fn load_aarch64_linux(
    machine: &mut Machine,
    image: &[u8],
    cmdline: &str,
    initrd: Option<&[u8]>,
    ram_base: u64,
    ram_size: u64,
    boot_el2: bool,
) -> Result<BootInfo, SysError> {
    load_aarch64_linux_with_extras(
        machine,
        image,
        cmdline,
        initrd,
        PhysRange {
            base: ram_base,
            size: ram_size,
        },
        boot_el2,
        &BoardFdtExtras::default(),
    )
}

/// Maximum AArch64 SMP CPU count emitted into the generated DTB (matches `boot_fdt`).
pub const MAX_AARCH64_SMP_CPUS: u32 = 64;

struct Aarch64LinuxParams<'a> {
    image: &'a [u8],
    cmdline: &'a str,
    initrd: Option<&'a [u8]>,
    ram: PhysRange,
    boot_el2: bool,
    num_cpus: u32,
    extras: &'a BoardFdtExtras,
}

/// Load an AArch64 Linux `Image` (or ELF64) plus DTB with merged attached VirtIO slots and
/// caller-supplied [`BoardFdtExtras`] (such as `simple-framebuffer`).
pub fn load_aarch64_linux_with_extras(
    machine: &mut Machine,
    image: &[u8],
    cmdline: &str,
    initrd: Option<&[u8]>,
    ram: PhysRange,
    boot_el2: bool,
    extras: &BoardFdtExtras,
) -> Result<BootInfo, SysError> {
    load_aarch64_linux_inner(
        machine,
        Aarch64LinuxParams {
            image,
            cmdline,
            initrd,
            ram,
            boot_el2,
            num_cpus: 1,
            extras,
        },
    )
}

/// Load an AArch64 Linux `Image` (or ELF64) plus an SMP DTB advertising `num_cpus` CPUs
/// (clamped to `1..=64`), merged attached VirtIO slots, and default [`BoardFdtExtras`].
pub fn load_aarch64_linux_smp(
    machine: &mut Machine,
    image: &[u8],
    cmdline: &str,
    initrd: Option<&[u8]>,
    ram: PhysRange,
    boot_el2: bool,
    num_cpus: u32,
) -> Result<BootInfo, SysError> {
    load_aarch64_linux_inner(
        machine,
        Aarch64LinuxParams {
            image,
            cmdline,
            initrd,
            ram,
            boot_el2,
            num_cpus: num_cpus.clamp(1, MAX_AARCH64_SMP_CPUS),
            extras: &BoardFdtExtras::default(),
        },
    )
}

fn load_aarch64_linux_inner(
    machine: &mut Machine,
    params: Aarch64LinuxParams<'_>,
) -> Result<BootInfo, SysError> {
    let image = params.image;
    let cmdline = params.cmdline;
    let initrd = params.initrd;
    let ram = params.ram;
    let boot_el2 = params.boot_el2;
    let num_cpus = params.num_cpus.clamp(1, MAX_AARCH64_SMP_CPUS);
    let extras = params.extras;
    let ram_base = ram.base;
    let ram_size = ram.size;
    let chip = machine
        .chip_mut(ChipId(0))
        .ok_or(SysError::UnknownChip(ChipId(0)))?;
    let (entry_pc, kernel_addr, kernel_end) = if image.starts_with(b"\x7fELF") {
        let (e, base, span) = load_elf64_segments(chip, image)?;
        (e, base, base.saturating_add(span))
    } else {
        if image.is_empty() {
            return Err(SysError::InvalidConfig(
                "empty AArch64 kernel image".to_string(),
            ));
        }
        let (text_offset, image_size) =
            if image.len() >= 0x40 && le_u32(image, 0x38) == ARM64_IMAGE_MAGIC {
                let off = le_u64(image, 8);
                let sz = le_u64(image, 16);
                let flags = le_u64(image, 24);
                let eff_off = if off == 0 {
                    if (flags & 0x8) != 0 {
                        0x0020_0000
                    } else {
                        0x0008_0000
                    }
                } else {
                    off
                };
                (eff_off, sz.max(image.len() as u64))
            } else {
                (0x0008_0000, image.len() as u64)
            };
        let ram_end = ram_base
            .checked_add(ram_size)
            .ok_or_else(|| SysError::InvalidConfig("RAM range overflow".to_string()))?;
        let kaddr = ram_base
            .checked_add(text_offset)
            .ok_or_else(|| SysError::InvalidConfig("AArch64 kernel offset overflow".to_string()))?;
        let kend = kaddr
            .checked_add(image_size)
            .ok_or_else(|| SysError::InvalidConfig("AArch64 kernel size overflow".to_string()))?;
        if kend > ram_end {
            return Err(SysError::InvalidConfig(
                "AArch64 kernel image does not fit in RAM".to_string(),
            ));
        }
        chip.load_phys(kaddr, image)?;
        (kaddr, kaddr, kend)
    };

    let ram_end = ram_base
        .checked_add(ram_size)
        .ok_or_else(|| SysError::InvalidConfig("RAM range overflow".to_string()))?;
    let floor = ram_base
        .checked_add(0x0010_0000)
        .ok_or_else(|| SysError::InvalidConfig("RAM range overflow".to_string()))?;
    let mut cursor = align_up(kernel_end.max(floor), 0x0020_0000)?;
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
        cursor = align_up(range.1, 0x1000)?;
        Some(range)
    } else {
        None
    };

    let merged_extras = merge_attached_virtio_extras(
        chip,
        &[
            aarch64_virt_map::VIRTIO_BLK_BASE,
            aarch64_virt_map::VIRTIO_RNG_BASE,
            aarch64_virt_map::VIRTIO_CONSOLE_BASE,
        ],
        &[
            VirtioMmioFdtSlot {
                base: aarch64_virt_map::VIRTIO_NET_BASE,
                irq: aarch64_virt_map::VIRTIO_NET_IRQ,
            },
            VirtioMmioFdtSlot {
                base: aarch64_virt_map::VIRTIO_GPU_BASE,
                irq: aarch64_virt_map::VIRTIO_GPU_IRQ,
            },
            VirtioMmioFdtSlot {
                base: aarch64_virt_map::VIRTIO_KBD_BASE,
                irq: aarch64_virt_map::VIRTIO_KBD_IRQ,
            },
            VirtioMmioFdtSlot {
                base: aarch64_virt_map::VIRTIO_PTR_BASE,
                irq: aarch64_virt_map::VIRTIO_PTR_IRQ,
            },
        ],
        extras,
    );
    let dtb = build_aarch64_virt_dtb_with_extras(
        ram_base,
        ram_size,
        num_cpus,
        cmdline,
        initrd_range,
        !boot_el2,
        &merged_extras,
    )?;
    let dtb_addr = match align_up(cursor, 0x20_0000) {
        Ok(a)
            if a.checked_add(dtb.len() as u64)
                .is_some_and(|e| e <= ram_end) =>
        {
            a
        }
        _ => align_up(cursor, 0x1000)?,
    };
    if dtb_addr
        .checked_add(dtb.len() as u64)
        .is_none_or(|e| e > ram_end)
    {
        return Err(SysError::InvalidConfig(
            "DTB does not fit in RAM".to_string(),
        ));
    }
    chip.load_phys(dtb_addr, &dtb)?;

    let el_val = if boot_el2 { 0x8u128 } else { 0x4u128 };
    if let Some(el3) = chip.el3_mut() {
        el3.current_el = if boot_el2 {
            ExceptionLevel::El2
        } else {
            ExceptionLevel::El1
        };
    }
    // Advertise GICv3 system-register CPU interface (ID_AA64PFR0_EL1.GIC[27:24] = 1).
    let pfr0 = if boot_el2 {
        0x0100_0111u128
    } else {
        0x0100_0011u128
    };
    for (reg, val) in [
        ("x0", u128::from(dtb_addr)),
        ("x1", 0),
        ("x2", 0),
        ("x3", 0),
        ("currentel", el_val),
        ("spsel", 1),
        ("daif", 0x3c0),
        ("cntfrq_el0", 100_000_000),
        ("ctr_el0", 0x8444_c004),
        ("dczid_el0", 0x4),
        ("midr_el1", 0x410f_d034),
        ("id_aa64pfr0_el1", pfr0),
        ("id_aa64mmfr0_el1", 0x0000_0002),
        ("icc_sre_el1", 0x7),
        ("icc_sre_el2", 0xf),
        ("icc_sre_el3", 0xf),
    ] {
        if chip.emu().isa_info().registers.by_name(reg).is_some() {
            let _res = chip.emu_mut().set_reg(reg, val);
        }
    }
    chip.set_translator(Some(ChipTranslator::from_aarch64(Arc::new(Mutex::new(
        Aarch64Vmsa::new(),
    )))));
    chip.set_auto_sync_paging(true);
    chip.sync_mmu_mode();
    let space = chip.default_space();
    chip.emu_mut().set_pc(Address::new(space, entry_pc));
    Ok(BootInfo {
        entry_pc,
        kernel_addr,
        kernel_size: kernel_end.saturating_sub(kernel_addr),
        boot_param_addr: Some(dtb_addr),
        initrd_range,
    })
}

/// Load a RISC-V 64 Linux `Image` (or ELF64) plus DTB, optional initramfs, and minimal SBI
/// `ecall` handler into `machine`. Returns `(BootInfo, SbiConsoleLog)`.
pub fn load_riscv64_linux(
    machine: &mut Machine,
    image: &[u8],
    cmdline: &str,
    initrd: Option<&[u8]>,
    ram_base: u64,
    ram_size: u64,
) -> Result<(BootInfo, SbiConsoleLog), SysError> {
    load_riscv64_linux_with_extras(
        machine,
        image,
        cmdline,
        initrd,
        ram_base,
        ram_size,
        &BoardFdtExtras::default(),
    )
}

/// Load a RISC-V 64 Linux `Image` (or ELF64) plus DTB with merged attached VirtIO slots and
/// caller-supplied [`BoardFdtExtras`].
pub fn load_riscv64_linux_with_extras(
    machine: &mut Machine,
    image: &[u8],
    cmdline: &str,
    initrd: Option<&[u8]>,
    ram_base: u64,
    ram_size: u64,
    extras: &BoardFdtExtras,
) -> Result<(BootInfo, SbiConsoleLog), SysError> {
    let chip = machine
        .chip_mut(ChipId(0))
        .ok_or(SysError::UnknownChip(ChipId(0)))?;
    let ram_end = ram_base
        .checked_add(ram_size)
        .ok_or_else(|| SysError::InvalidConfig("RAM range overflow".to_string()))?;
    let (entry_pc, kernel_addr, kernel_end) = if image.starts_with(b"\x7fELF") {
        let (e, base, span) = load_elf64_segments(chip, image)?;
        let end = base
            .checked_add(span)
            .ok_or_else(|| SysError::InvalidConfig("RISC-V ELF span overflow".to_string()))?;
        (e, base, end)
    } else {
        if image.is_empty() {
            return Err(SysError::InvalidConfig(
                "empty RISC-V kernel image".to_string(),
            ));
        }
        let (text_offset, image_size) =
            if image.len() >= 0x40 && le_u32(image, 0x38) == RISCV_IMAGE_MAGIC2 {
                let off = le_u64(image, 8);
                let sz = le_u64(image, 16);
                (
                    if off == 0 { 0x0020_0000 } else { off },
                    sz.max(image.len() as u64),
                )
            } else {
                (0x0020_0000, image.len() as u64)
            };
        let kaddr = ram_base
            .checked_add(text_offset)
            .ok_or_else(|| SysError::InvalidConfig("RISC-V kernel offset overflow".to_string()))?;
        let kend = kaddr
            .checked_add(image_size)
            .ok_or_else(|| SysError::InvalidConfig("RISC-V kernel size overflow".to_string()))?;
        if kend > ram_end {
            return Err(SysError::InvalidConfig(
                "RISC-V kernel image does not fit in RAM".to_string(),
            ));
        }
        chip.load_phys(kaddr, image)?;
        (kaddr, kaddr, kend)
    };

    let mut cursor = align_up(kernel_end, 0x0020_0000)?;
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
        cursor = align_up(range.1, 0x1000)?;
        Some(range)
    } else {
        None
    };

    let merged_extras = merge_attached_virtio_extras(
        chip,
        &[
            riscv64_virt_map::VIRTIO_BLK_BASE,
            riscv64_virt_map::VIRTIO_RNG_BASE,
            riscv64_virt_map::VIRTIO_CONSOLE_BASE,
        ],
        &[
            VirtioMmioFdtSlot {
                base: riscv64_virt_map::VIRTIO_NET_BASE,
                irq: riscv64_virt_map::VIRTIO_NET_IRQ,
            },
            VirtioMmioFdtSlot {
                base: riscv64_virt_map::VIRTIO_GPU_BASE,
                irq: riscv64_virt_map::VIRTIO_GPU_IRQ,
            },
            VirtioMmioFdtSlot {
                base: riscv64_virt_map::VIRTIO_KBD_BASE,
                irq: riscv64_virt_map::VIRTIO_KBD_IRQ,
            },
            VirtioMmioFdtSlot {
                base: riscv64_virt_map::VIRTIO_PTR_BASE,
                irq: riscv64_virt_map::VIRTIO_PTR_IRQ,
            },
        ],
        extras,
    );
    let dtb = build_riscv64_virt_dtb_with_extras(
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

    // Map dedicated RISC-V `csreg`/`csr` address space (4096 64-bit CSRs = 32 KiB) if present.
    if let Some(csr_space) = chip
        .emu()
        .isa_info()
        .spaces
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case("csreg") || s.name.eq_ignore_ascii_case("csr"))
        .map(|s| s.id)
    {
        chip.emu_mut()
            .mmu_mut()
            .map_range(
                Address::new(csr_space, 0),
                0x8000,
                gndli_emu::PagePerm::RW | gndli_emu::PagePerm::INIT,
            )
            .map_err(|f| SysError::InvalidConfig(format!("map csr space: {f}")))?;
        let misa: u64 = (2u64 << 62) | 0x0014_112d; // RV64IMAFDC
        let sstatus: u64 = 2u64 << 32; // UXL=64
        let _w1 = chip
            .emu_mut()
            .mmu_mut()
            .write_phys_raw(Address::new(csr_space, 0x301 * 8), &misa.to_le_bytes());
        let _w2 = chip
            .emu_mut()
            .mmu_mut()
            .write_phys_raw(Address::new(csr_space, 0x100 * 8), &sstatus.to_le_bytes());
        // Watch `satp` (0x180) and `sstatus` (0x100) writes so paging switches take effect immediately.
        let _wp1 = chip.emu_mut().mmu_mut().set_watchpoint(
            Address::new(csr_space, 0x180 * 8),
            8,
            false,
            true,
            true,
        );
        let _wp2 = chip.emu_mut().mmu_mut().set_watchpoint(
            Address::new(csr_space, 0x100 * 8),
            8,
            false,
            true,
            true,
        );
        // Watch `sepc` (0x141) reads so Ghidra's `:sret { return [sepc]; }` updates `sstatus` & priv.
        let _wp3 = chip.emu_mut().mmu_mut().set_watchpoint(
            Address::new(csr_space, 0x141 * 8),
            1,
            true,
            false,
            true,
        );
    }

    for (reg, val) in [("a0", 0u128), ("a1", u128::from(dtb_addr))] {
        if chip.emu().isa_info().registers.by_name(reg).is_some() {
            let _res = chip.emu_mut().set_reg(reg, val);
        }
    }
    let console: SbiConsoleLog = Arc::new(Mutex::new(Vec::new()));
    let timer_cmp = chip.riscv_timer_cmp();
    chip.emu_mut().set_syscall_handler(Some(Box::new(
        RiscvSbiHandler::new(Arc::clone(&console), Some(riscv64_virt_map::UART_BASE))
            .with_timer_cmp(timer_cmp),
    )));
    if !chip.bus().contains(PLIC_BASE) {
        chip.map_peripheral(PLIC_BASE, Box::new(RiscvPlic::new("plic")))?;
    }
    chip.set_translator(Some(ChipTranslator::from_riscv(Arc::new(Mutex::new(
        RiscvSv::new(0),
    )))));
    chip.set_auto_sync_paging(true);
    let space = chip.default_space();
    chip.emu_mut().set_pc(Address::new(space, entry_pc));
    Ok((
        BootInfo {
            entry_pc,
            kernel_addr,
            kernel_size: kernel_end.saturating_sub(kernel_addr),
            boot_param_addr: Some(dtb_addr),
            initrd_range,
        },
        console,
    ))
}

/// Load an `x86_64` Linux `bzImage` (64-bit boot protocol v2.06+) or `vmlinux` ELF64 into
/// `machine` with `boot_params`, E820 map, command line, optional initrd, flat GDT, and
/// 4-level identity page tables (`0..4 GiB`).
pub fn load_x86_64_linux(
    machine: &mut Machine,
    image: &[u8],
    cmdline: &str,
    initrd: Option<&[u8]>,
    ram_size: u64,
) -> Result<BootInfo, SysError> {
    let chip = machine
        .chip_mut(ChipId(0))
        .ok_or(SysError::UnknownChip(ChipId(0)))?;

    // Map low real-mode/boot-protocol RAM (`0x0..0xA_0000`) and zeroed legacy PC BIOS/ROM/VGA
    // region (`0xA_0000..0x10_0000`, reserved outside e820 so DMI/SMBIOS/RSDP/MP scans read 0).
    if chip.ram_ranges().iter().all(|&(b, _, _)| b >= 0x000a_0000) {
        chip.map_ram(
            0,
            0x000a_0000,
            gndli_emu::PagePerm::RWX | gndli_emu::PagePerm::INIT,
        )?;
    }
    if chip
        .ram_ranges()
        .iter()
        .all(|&(b, s, _)| b.saturating_add(s) <= 0x000a_0000 || b >= 0x0010_0000)
        && chip
            .bus()
            .mappings_info()
            .iter()
            .all(|m| m.base.saturating_add(m.size) <= 0x000a_0000 || m.base >= 0x0010_0000)
    {
        chip.map_ram(
            0x000a_0000,
            0x0006_0000,
            gndli_emu::PagePerm::RW | gndli_emu::PagePerm::INIT,
        )?;
    }

    let mut boot_params = vec![0u8; 4096];
    let (entry_pc, kernel_addr, kernel_size) = if image.starts_with(b"\x7fELF") {
        load_elf64_segments(chip, image)?
    } else if image.len() >= 0x260 && le_u32(image, 0x202) == X86_BZIMAGE_MAGIC {
        let setup_sects = if image[0x1f1] == 0 {
            4usize
        } else {
            usize::from(image[0x1f1])
        };
        let setup_bytes = (setup_sects + 1) * 512;
        if setup_bytes >= image.len() {
            return Err(SysError::InvalidConfig(
                "truncated bzImage setup header".to_string(),
            ));
        }
        let hdr_copy_end = (0x202 + usize::from(image[0x201]))
            .min(image.len())
            .min(0x290);
        if hdr_copy_end > 0x1f1 {
            boot_params[0x1f1..hdr_copy_end].copy_from_slice(&image[0x1f1..hdr_copy_end]);
        }
        let payload = &image[setup_bytes..];
        let load_addr = X86_KERNEL_LOAD_ADDR;
        if load_addr.saturating_add(payload.len() as u64)
            > X86_KERNEL_LOAD_ADDR.saturating_add(ram_size)
        {
            return Err(SysError::InvalidConfig(
                "bzImage does not fit in RAM".to_string(),
            ));
        }
        chip.load_phys(load_addr, payload)?;
        // 64-bit entry point per Documentation/arch/x86/boot.rst is `code32_start + 0x200`.
        boot_params[0x214..0x218].copy_from_slice(&(load_addr as u32).to_le_bytes());
        (load_addr + 0x200, load_addr, payload.len() as u64)
    } else {
        return Err(SysError::InvalidConfig(
            "expected x86_64 ELF64 or Linux bzImage (HdrS)".to_string(),
        ));
    };

    // Write NUL-terminated kernel command line.
    let mut cmd_bytes = cmdline.as_bytes().to_vec();
    cmd_bytes.push(0);
    if cmd_bytes.len() > 4096 {
        return Err(SysError::InvalidConfig(
            "cmdline exceeds 4096 bytes".to_string(),
        ));
    }
    chip.load_phys(X86_CMDLINE_ADDR, &cmd_bytes)?;

    // Place optional initramfs near top of RAM (below 4 GiB).
    let ram_top = X86_KERNEL_LOAD_ADDR
        .saturating_add(ram_size)
        .min(0xffff_f000);
    let initrd_range = if let Some(rd) = initrd {
        let rd_len = rd.len() as u64;
        let rd_start = ram_top.saturating_sub(rd_len) & !0xfff;
        if rd_start <= kernel_addr.saturating_add(kernel_size) {
            return Err(SysError::InvalidConfig(
                "initrd overlaps x86_64 kernel".to_string(),
            ));
        }
        chip.load_phys(rd_start, rd)?;
        boot_params[0x218..0x21c].copy_from_slice(&(rd_start as u32).to_le_bytes());
        boot_params[0x21c..0x220].copy_from_slice(&(rd_len as u32).to_le_bytes());
        Some((rd_start, rd_start + rd_len))
    } else {
        None
    };

    // Populate `hdr.type_of_loader` (0xff = undefined), `loadflags` (LOADED_HIGH | CAN_USE_HEAP),
    // `heap_end_ptr`, `cmd_line_ptr`, and 2 E820 RAM entries (low + high).
    boot_params[0x210] = 0xff;
    boot_params[0x211] |= 0x81;
    boot_params[0x224..0x226].copy_from_slice(&0xfe00u16.to_le_bytes());
    boot_params[0x228..0x22c].copy_from_slice(&(X86_CMDLINE_ADDR as u32).to_le_bytes());
    boot_params[0x1e8] = 2; // e820_entries
    write_e820(&mut boot_params, 0, 0, 0x0009_fc00, 1);
    write_e820(&mut boot_params, 1, X86_KERNEL_LOAD_ADDR, ram_size, 1);
    chip.load_phys(X86_BOOT_PARAMS_ADDR, &boot_params)?;

    // Install minimal 64-bit GDT (null, 0x08 unused, 0x10 code64, 0x18 data64).
    let gdt: [u64; 4] = [0, 0, 0x00af_9b00_0000_ffff, 0x00cf_9300_0000_ffff];
    let mut gdt_bytes = Vec::with_capacity(32);
    for desc in gdt {
        gdt_bytes.extend_from_slice(&desc.to_le_bytes());
    }
    chip.load_phys(X86_GDT_ADDR, &gdt_bytes)?;

    // Install 4-level identity page tables mapping 0..4 GiB using 1 GiB huge pages.
    let mut pml4 = vec![0u8; 4096];
    let pdpt_addr = X86_PML4_ADDR + 0x1000;
    pml4[0..8].copy_from_slice(&(pdpt_addr | 0x03).to_le_bytes());
    chip.load_phys(X86_PML4_ADDR, &pml4)?;
    let mut pdpt = vec![0u8; 4096];
    for i in 0u64..4 {
        let entry = (i << 30) | 0x83; // P | W | PS (1 GiB)
        let off = (i as usize) * 8;
        pdpt[off..off + 8].copy_from_slice(&entry.to_le_bytes());
    }
    chip.load_phys(pdpt_addr, &pdpt)?;

    for (reg, val) in [
        ("RSI", u128::from(X86_BOOT_PARAMS_ADDR)),
        ("RBP", 0),
        ("RDI", 0),
        ("RBX", 0),
        ("RSP", 0x0009_0000),
        ("CS", 0x10),
        ("DS", 0x18),
        ("ES", 0x18),
        ("SS", 0x18),
        ("CR0", 0x8005_0033),
        ("CR3", u128::from(X86_PML4_ADDR)),
        ("CR4", 0x0000_0620),
    ] {
        if chip.emu().isa_info().registers.by_name(reg).is_some() {
            let _res = chip.emu_mut().set_reg(reg, val);
        }
    }
    chip.set_auto_sync_paging(true);
    let _synced = chip.sync_guest_paging_regs()?;
    let space = chip.default_space();
    chip.emu_mut().set_pc(Address::new(space, entry_pc));
    Ok(BootInfo {
        entry_pc,
        kernel_addr,
        kernel_size,
        boot_param_addr: Some(X86_BOOT_PARAMS_ADDR),
        initrd_range,
    })
}

fn write_e820(boot_params: &mut [u8], idx: usize, addr: u64, size: u64, kind: u32) {
    let base = 0x2d0 + idx * 20;
    boot_params[base..base + 8].copy_from_slice(&addr.to_le_bytes());
    boot_params[base + 8..base + 16].copy_from_slice(&size.to_le_bytes());
    boot_params[base + 16..base + 20].copy_from_slice(&kind.to_le_bytes());
}

fn align_up(val: u64, align: u64) -> Result<u64, SysError> {
    if align <= 1 {
        return Ok(val);
    }
    val.checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or_else(|| SysError::InvalidConfig(format!("align_up overflow for {val:#x}")))
}

fn le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn le_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}
