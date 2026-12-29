//! Comprehensive offline + optional-SLEIGH integration tests for Gondeli v2-Apex `gndli-system`:
//! - `P0-5` 4-arch `PrivGuard`, `MRS`/`MSR` guards, `EL1h` reset state, `AlignedVpn`, `MmuMode`
//! - `P1-2` VirtIO MMIO v2 (`blk`/`console`/`rng`, cyclic-descriptor rejection), LAPIC,
//!   `VcpuCluster` SMP (`PSCI_CPU_ON`, SBI HSM, `INIT`/`SIPI`), `MttcgCoordinator`,
//!   `AtomicExclusiveMonitor` 1/2/4/8B CAS + contention, `DomainSlotTable`
//! - `P1-14` `Machine` poison latch, `PRPH`/`SRAM` overlap & `base_domain` guards, `MEMUSNP1` v4

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use gndli_core::{Address, AlignedVpn, ArchId, MmuMode};
use gndli_emu::PagePerm;
use gndli_sleigh::LanguageRegistry;
use gndli_system::boards::{
    aarch64_virt_map, aarch64_virt_with_ram, dual_chip_map, dual_chip_soc_with_ram,
    riscv64_virt_map, riscv64_virt_with_ram, x86_64_pc_map, x86_64_pc_with_ram,
};
use gndli_system::bus::{BusError, Peripheral};
use gndli_system::error::{SysError, SysExit};
use gndli_system::machine::{Chip, ChipConfig, Machine};
use gndli_system::mmu::{
    Aarch64El3, AddressTranslator, ExceptionLevel, PhysMem, SparsePhysMem, X86Paging,
};
use gndli_system::periph::lapic::{
    LAPIC_REG_CURRENT_COUNT, LAPIC_REG_DIVIDE_CONFIG, LAPIC_REG_EOI, LAPIC_REG_ICR_HI,
    LAPIC_REG_ICR_LO, LAPIC_REG_ID, LAPIC_REG_INITIAL_COUNT, LAPIC_REG_LVT_TIMER, LAPIC_REG_SVR,
    LAPIC_REG_TPR, LAPIC_REG_VERSION,
};
use gndli_system::periph::virtio::{
    VIRTIO_MMIO_REG_DEVICE_FEATURES, VIRTIO_MMIO_REG_DEVICE_FEATURES_SEL,
    VIRTIO_MMIO_REG_DEVICE_ID, VIRTIO_MMIO_REG_DRIVER_FEATURES,
    VIRTIO_MMIO_REG_DRIVER_FEATURES_SEL, VIRTIO_MMIO_REG_INTERRUPT_ACK,
    VIRTIO_MMIO_REG_INTERRUPT_STATUS, VIRTIO_MMIO_REG_MAGIC, VIRTIO_MMIO_REG_QUEUE_DESC_HIGH,
    VIRTIO_MMIO_REG_QUEUE_DESC_LOW, VIRTIO_MMIO_REG_QUEUE_DEVICE_HIGH,
    VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW, VIRTIO_MMIO_REG_QUEUE_DRIVER_HIGH,
    VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, VIRTIO_MMIO_REG_QUEUE_NOTIFY, VIRTIO_MMIO_REG_QUEUE_NUM,
    VIRTIO_MMIO_REG_QUEUE_NUM_MAX, VIRTIO_MMIO_REG_QUEUE_READY, VIRTIO_MMIO_REG_QUEUE_SEL,
    VIRTIO_MMIO_REG_STATUS, VIRTIO_MMIO_REG_VERSION, VIRTIO_STATUS_ACKNOWLEDGE,
    VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FEATURES_OK,
};
use gndli_system::periph::{
    IpiDeliveryMode, IpiShorthand, Lapic, Pl011Uart, VIRTIO_BLK_S_IOERR, VIRTIO_BLK_S_OK,
    VIRTIO_BLK_SECTOR_SIZE, VIRTIO_BLK_T_FLUSH, VIRTIO_BLK_T_IN, VIRTIO_BLK_T_OUT, VIRTIO_DEV_BLK,
    VIRTIO_DEV_CONSOLE, VIRTIO_DEV_RNG, VIRTIO_F_VERSION_1, VIRTIO_IRQ_USED_RING,
    VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION, VRING_DESC_F_INDIRECT, VRING_DESC_F_NEXT,
    VRING_DESC_F_WRITE, VirtioBlk, VirtioConsole, VirtioMmio, VirtioRng,
};
use gndli_system::priv_guard::{PrivGuard, PrivOpKind, mmu_mode_for};
use gndli_system::smp::{
    AtomicExclusiveMonitor, DomainSlotKey, DomainSlotTable, DomainSwitchOutcome, MttcgCoordinator,
    PSCI_ALREADY_ON, PSCI_CPU_OFF, PSCI_CPU_ON, PSCI_SUCCESS, PSCI_VERSION, PSCI_VERSION_1_1,
    SBI_ERR_ALREADY_AVAILABLE, SBI_HSM_HART_GET_STATUS, SBI_HSM_HART_START, SBI_HSM_HART_STOP,
    SBI_SUCCESS, VcpuCluster, VcpuState,
};
use gndli_system::snapshot_v4::{
    MAX_SNAPSHOT_BYTES, MEMUSNP_FLAG_QUIESCED, MEMUSNP_MAGIC, MEMUSNP_VERSION, SnapshotV4,
    load_machine_bytes, prepare_quiesce, save_machine_bytes, verify_quiesced,
};
use gndli_system::time::{ChipId, SimTime};
use gndli_system::trust::{AccessKind, BusTxn, SecurityState};

mod common_apex;
use common_apex::{RAM, ToyDecoder};

fn cpu_txn(addr: u64, size: u32, kind: AccessKind) -> BusTxn {
    BusTxn::cpu(ChipId(0), addr, size, kind, SecurityState::NonSecure, 1)
}

fn write_mmio_u32(dev: &mut dyn Peripheral, off: u64, val: u32) {
    dev.write(off, &cpu_txn(off, 4, AccessKind::Write), &val.to_le_bytes())
        .unwrap();
}

fn read_mmio_u32(dev: &mut dyn Peripheral, off: u64) -> u32 {
    let mut buf = [0u8; 4];
    dev.read(off, &cpu_txn(off, 4, AccessKind::Read), &mut buf)
        .unwrap();
    u32::from_le_bytes(buf)
}

fn write_desc(
    mem: &mut SparsePhysMem,
    desc_base: u64,
    idx: u16,
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
) {
    let off = desc_base + u64::from(idx) * 16;
    mem.write_slice(off, &addr.to_le_bytes());
    mem.write_slice(off + 8, &len.to_le_bytes());
    mem.write_slice(off + 12, &flags.to_le_bytes());
    mem.write_slice(off + 14, &next.to_le_bytes());
}

fn push_avail(mem: &mut SparsePhysMem, avail_base: u64, qsize: u16, avail_idx: u16, head: u16) {
    let slot = u64::from(avail_idx % qsize);
    mem.write_slice(avail_base + 4 + slot * 2, &head.to_le_bytes());
    mem.write_slice(avail_base + 2, &avail_idx.wrapping_add(1).to_le_bytes());
}

fn read_used(mem: &mut SparsePhysMem, used_base: u64, slot: u64) -> (u16, u32, u32) {
    let mut ib = [0u8; 2];
    mem.read_phys(used_base + 2, &mut ib).unwrap();
    let mut eb = [0u8; 8];
    mem.read_phys(used_base + 4 + slot * 8, &mut eb).unwrap();
    (
        u16::from_le_bytes(ib),
        u32::from_le_bytes([eb[0], eb[1], eb[2], eb[3]]),
        u32::from_le_bytes([eb[4], eb[5], eb[6], eb[7]]),
    )
}

fn setup_virtio_queue(
    dev: &mut VirtioMmio,
    qsel: u32,
    qnum: u32,
    desc: u64,
    avail: u64,
    used: u64,
) {
    assert_eq!(read_mmio_u32(dev, VIRTIO_MMIO_REG_MAGIC), VIRTIO_MMIO_MAGIC);
    assert_eq!(
        read_mmio_u32(dev, VIRTIO_MMIO_REG_VERSION),
        VIRTIO_MMIO_VERSION
    );
    write_mmio_u32(dev, VIRTIO_MMIO_REG_STATUS, VIRTIO_STATUS_ACKNOWLEDGE);
    write_mmio_u32(
        dev,
        VIRTIO_MMIO_REG_STATUS,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
    );
    write_mmio_u32(dev, VIRTIO_MMIO_REG_DEVICE_FEATURES_SEL, 1);
    let hi = read_mmio_u32(dev, VIRTIO_MMIO_REG_DEVICE_FEATURES);
    assert_ne!(hi & 1, 0, "VIRTIO_F_VERSION_1 must be advertised");
    write_mmio_u32(dev, VIRTIO_MMIO_REG_DRIVER_FEATURES_SEL, 1);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_DRIVER_FEATURES, 1);
    assert_eq!(dev.driver_features(), VIRTIO_F_VERSION_1);
    write_mmio_u32(
        dev,
        VIRTIO_MMIO_REG_STATUS,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
    );
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_SEL, qsel);
    assert!(read_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_NUM_MAX) >= qnum);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_NUM, qnum);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_DESC_LOW, desc as u32);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_DESC_HIGH, (desc >> 32) as u32);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW, avail as u32);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_DRIVER_HIGH, (avail >> 32) as u32);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW, used as u32);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_DEVICE_HIGH, (used >> 32) as u32);
    write_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_READY, 1);
    assert_eq!(read_mmio_u32(dev, VIRTIO_MMIO_REG_QUEUE_READY), 1);
    write_mmio_u32(
        dev,
        VIRTIO_MMIO_REG_STATUS,
        VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK,
    );
}

#[test]
fn priv_guard_four_arch_matrix_and_live_chip_traps() {
    let mut g = PrivGuard::new();
    // x86_64 ring 3 (priv 0) rejected; ring 0 (priv 1) allowed.
    for (mnem, ops) in [
        ("IRETQ", ""),
        ("RDMSR", ""),
        ("WRMSR", ""),
        ("HLT", ""),
        ("LGDT", "[rax]"),
        ("LIDT", "[rax]"),
        ("MOV", "CR0, RAX"),
        ("MOV", "CR3, RAX"),
    ] {
        assert!(
            g.check_insn(ArchId::X86_64, 0, mnem, ops).is_err(),
            "{mnem} {ops}"
        );
        assert!(
            g.check_insn(ArchId::X86_64, 1, mnem, ops).is_ok(),
            "{mnem} {ops}"
        );
    }
    assert!(g.check_insn(ArchId::X86_64, 0, "MOV", "RAX, RBX").is_ok());

    // AArch64 EL0/EL1/EL2/EL3/RO/TVM/TRVM.
    for (mnem, ops) in [
        ("ERET", ""),
        ("SMC", "#0"),
        ("HVC", "#0"),
        ("MSR", "SCTLR_EL1, X0"),
        ("MRS", "X0, TTBR0_EL1"),
        ("MSR", "VBAR_EL1, X0"),
        ("MRS", "X0, ICC_IAR1_EL1"),
        ("MSR", "ICC_EOIR1_EL1, X0"),
    ] {
        assert!(
            g.check_insn(ArchId::Aarch64, 0, mnem, ops).is_err(),
            "{mnem} {ops}"
        );
    }
    assert!(
        g.check_insn(ArchId::Aarch64, 1, "MSR", "VBAR_EL2, X0")
            .is_err()
    );
    assert!(
        g.check_insn(ArchId::Aarch64, 2, "MSR", "VBAR_EL2, X0")
            .is_ok()
    );
    assert!(
        g.check_insn(ArchId::Aarch64, 2, "MSR", "SCR_EL3, X0")
            .is_err()
    );
    assert!(
        g.check_insn(ArchId::Aarch64, 3, "MSR", "SCR_EL3, X0")
            .is_ok()
    );
    let ro = g
        .check_insn(ArchId::Aarch64, 3, "MSR", "MIDR_EL1, X0")
        .unwrap_err();
    assert_eq!(ro.kind, PrivOpKind::SysRegReadOnly);
    assert!(
        g.check_insn(ArchId::Aarch64, 0, "MRS", "X0, TPIDR_EL0")
            .is_ok()
    );
    g.trap_tvm = true;
    g.trap_trvm = true;
    assert!(
        g.check_insn(ArchId::Aarch64, 1, "MSR", "SCTLR_EL1, X0")
            .is_err()
    );
    assert!(
        g.check_insn(ArchId::Aarch64, 1, "MRS", "X0, TTBR1_EL1")
            .is_err()
    );

    // RISC-V U/S/M mode.
    for (mnem, ops, priv_lvl) in [
        ("SRET", "", 0),
        ("MRET", "", 0),
        ("MRET", "", 1),
        ("SFENCE.VMA", "", 0),
        ("CSRW", "satp, t0", 0),
        ("CSRW", "sstatus, t0", 0),
        ("CSRW", "mstatus, t0", 1),
        ("CSRW", "pmpaddr0, t0", 1),
        ("CSRW", "mvendorid, t0", 3),
    ] {
        assert!(
            g.check_insn(ArchId::Riscv64, priv_lvl, mnem, ops).is_err(),
            "{mnem} {ops} @{priv_lvl}"
        );
    }
    assert!(g.check_insn(ArchId::Riscv64, 1, "CSRW", "satp, t0").is_ok());
    assert!(
        g.check_insn(ArchId::Riscv64, 3, "CSRW", "mstatus, t0")
            .is_ok()
    );

    // ARM USR mode.
    for (mnem, ops) in [("RFE", "sp!"), ("CPS", "#0x13"), ("CPSID", "i")] {
        assert!(g.check_insn(ArchId::Arm, 0, mnem, ops).is_err(), "{mnem}");
        assert!(g.check_insn(ArchId::Arm, 1, mnem, ops).is_ok(), "{mnem}");
    }

    // Live Chip execution traps at EL0/Ring3/U-mode/ARM-USR before mutating target reg.
    for (arch, code, with_sys) in [
        (ArchId::Aarch64, 0x05u8, true),  // ERET
        (ArchId::Aarch64, 0x08u8, true),  // MSR sctlr_el1, x0
        (ArchId::Aarch64, 0x09u8, true),  // exec_only empty-mnemonic Copy -> sctlr_el1
        (ArchId::X86_64, 0x0au8, false),  // HLT (no CALLOTHER)
        (ArchId::X86_64, 0x0bu8, false),  // IRETQ
        (ArchId::Riscv64, 0x06u8, false), // MRET
        (ArchId::Riscv64, 0x0cu8, false), // CSRW satp, a0
        (ArchId::Arm, 0x0eu8, false),     // RFEIA
    ] {
        let mut chip = Chip::new(
            ChipConfig::new(ChipId(0), "c"),
            ToyDecoder::new(arch, with_sys),
        )
        .unwrap();
        chip.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
            .unwrap();
        chip.load_bytes(0x1000, &[0x01, code]).unwrap(); // x0 += 1; priv_op
        chip.emu_mut().set_pc(Address::new(RAM, 0x1000));
        chip.set_priv_level(Some(0));
        let exit = chip.run_instructions(10).unwrap();
        assert!(
            matches!(exit, SysExit::TrustViolation { addr: 0x1001, .. }),
            "arch={arch:?} op={code:#x} expected TrustViolation at 0x1001, got {exit:?}"
        );
        assert_eq!(chip.emu().icount(), 1, "arch={arch:?} op={code:#x}");
        if !matches!(arch, ArchId::Riscv32 | ArchId::Riscv64) {
            assert_eq!(
                chip.emu().get_reg("x0").unwrap(),
                1,
                "arch={arch:?} op={code:#x}"
            );
        }
        if with_sys {
            assert_eq!(chip.emu().get_reg("sctlr_el1").unwrap(), 0);
        }
    }
}

#[test]
fn aarch64_el1h_reset_mmu_mode_transitions_and_aligned_vpn() {
    let m = aarch64_virt_with_ram(ToyDecoder::new(ArchId::Aarch64, true), 0x10_0000).unwrap();
    let chip = m.chip(ChipId(0)).unwrap();
    assert_eq!(chip.emu().get_reg("currentel").unwrap(), 0x4);
    assert_eq!(chip.emu().get_reg("spsel").unwrap(), 1);
    assert_eq!(chip.emu().get_reg("daif").unwrap(), 0x3c0);
    assert_eq!(chip.mmu_mode(), MmuMode::KERNEL);
    assert_eq!(chip.emu().mmu_mode(), MmuMode::KERNEL);
    // VirtIO slots mounted cleanly without overlapping UART/GIC/SMMU/TIMER.
    assert!(
        chip.bus()
            .device_as::<VirtioMmio>(aarch64_virt_map::VIRTIO_BLK_BASE)
            .is_some()
    );
    assert!(
        chip.bus()
            .device_as::<VirtioMmio>(aarch64_virt_map::VIRTIO_RNG_BASE)
            .is_some()
    );
    assert!(
        chip.bus()
            .device_as::<VirtioMmio>(aarch64_virt_map::VIRTIO_CONSOLE_BASE)
            .is_some()
    );

    let rm = riscv64_virt_with_ram(ToyDecoder::new(ArchId::Riscv64, false), 0x10_0000).unwrap();
    let rchip = rm.chip(ChipId(0)).unwrap();
    assert!(
        rchip
            .bus()
            .device_as::<VirtioMmio>(riscv64_virt_map::VIRTIO_BLK_BASE)
            .is_some()
    );
    assert!(
        rchip
            .bus()
            .device_as::<VirtioMmio>(riscv64_virt_map::VIRTIO_RNG_BASE)
            .is_some()
    );
    assert!(
        rchip
            .bus()
            .device_as::<VirtioMmio>(riscv64_virt_map::VIRTIO_CONSOLE_BASE)
            .is_some()
    );

    let xm = x86_64_pc_with_ram(ToyDecoder::new(ArchId::X86_64, false), 0x10_0000).unwrap();
    assert!(
        xm.chip(ChipId(0))
            .unwrap()
            .bus()
            .device_as::<Lapic>(x86_64_pc_map::LAPIC_BASE)
            .is_some()
    );

    // Missing sysregs do not fail board creation.
    let dm = dual_chip_soc_with_ram(
        ToyDecoder::new(ArchId::Aarch64, false),
        ToyDecoder::new(ArchId::Riscv64, false),
        0x10_0000,
    )
    .unwrap();
    assert_eq!(
        dm.chip(dual_chip_map::AP_CHIP).unwrap().mmu_mode(),
        MmuMode::KERNEL
    );

    // MmuMode transitions on HVC -> EL2, SMC -> EL3/ROOT, ERET -> EL2 -> EL1.
    let mut c = Chip::new(
        ChipConfig::new(ChipId(0), "ap"),
        ToyDecoder::new(ArchId::Aarch64, true),
    )
    .unwrap();
    let mut el3 = Aarch64El3::new(ExceptionLevel::El1, SecurityState::NonSecure);
    el3.vbar_el2 = 0x2000;
    el3.vbar_el3 = 0x3000;
    c.set_el3(Some(el3));
    c.set_trap_on_unhandled_smc(false);
    c.map_ram(0x1000, 0x3000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    c.load_bytes(0x1000, &[0x04, 0x01]).unwrap(); // hvc; x0+=1
    c.load_bytes(0x2400, &[0x03, 0x05]).unwrap(); // smc; eret (back to EL1)
    c.load_bytes(0x3400, &[0x05]).unwrap(); // eret (back to EL2)
    c.emu_mut().set_pc(Address::new(RAM, 0x1000));
    let _e1 = c.run_instructions(1).unwrap();
    assert_eq!(c.mmu_mode(), MmuMode::HYP);
    let _e2 = c.run_instructions(1).unwrap();
    assert_eq!(c.mmu_mode(), MmuMode::ROOT);
    let _e3 = c.run_instructions(1).unwrap();
    assert_eq!(c.mmu_mode(), mmu_mode_for(2, SecurityState::NonSecure));
    let _e4 = c.run_instructions(1).unwrap();
    assert_eq!(c.mmu_mode(), MmuMode::KERNEL);

    // RISC-V MRET (3 -> 1) and SRET (1 -> 0).
    let mut rv = Chip::new(
        ChipConfig::new(ChipId(0), "rv"),
        ToyDecoder::new(ArchId::Riscv64, false),
    )
    .unwrap();
    rv.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    rv.load_bytes(0x1000, &[0x06, 0x07]).unwrap(); // mret; sret
    rv.emu_mut().set_pc(Address::new(RAM, 0x1000));
    rv.set_priv_level(Some(3));
    let _e5 = rv.run_instructions(1).unwrap();
    assert_eq!(rv.mmu_mode(), MmuMode::KERNEL);
    let _e6 = rv.run_instructions(1).unwrap();
    assert_eq!(rv.mmu_mode(), MmuMode::USER);

    // Typed AlignedVpn (va & !0xFFF, never va >> 12).
    let vpn = AlignedVpn::from_va(0x12345);
    assert_eq!(vpn.as_va(), 0x12000);
    assert_ne!(vpn.as_va(), 0x12345 >> 12);
    let mut pg = X86Paging::new(0);
    pg.invalidate_va(vpn);
    rv.invalidate_vpn(vpn);
    rv.invalidate_vpn_in_mode(MmuMode::USER, vpn);
}

#[test]
fn virtio_blk_console_rng_and_cyclic_descriptor_rejection() {
    // VirtioBlk write + flush + read + snapshot rollback.
    let mut blk = VirtioMmio::new("blk", Some(48), Box::new(VirtioBlk::new(16)));
    assert_eq!(
        read_mmio_u32(&mut blk, VIRTIO_MMIO_REG_DEVICE_ID),
        VIRTIO_DEV_BLK
    );
    let (desc, avail, used) = (0x1000, 0x2000, 0x3000);
    setup_virtio_queue(&mut blk, 0, 8, desc, avail, used);
    let mut mem = SparsePhysMem::new();
    let mut hdr_out = [0u8; 16];
    hdr_out[0..4].copy_from_slice(&VIRTIO_BLK_T_OUT.to_le_bytes());
    hdr_out[8..16].copy_from_slice(&3u64.to_le_bytes());
    let mut sector_data = [0u8; VIRTIO_BLK_SECTOR_SIZE];
    sector_data[..12].copy_from_slice(b"GONDELI-V2!!");
    mem.write_slice(0x4000, &hdr_out);
    mem.write_slice(0x5000, &sector_data);
    mem.write_slice(0x6000, &[0xff]);
    write_desc(&mut mem, desc, 0, 0x4000, 16, VRING_DESC_F_NEXT, 1);
    write_desc(&mut mem, desc, 1, 0x5000, 512, VRING_DESC_F_NEXT, 2);
    write_desc(&mut mem, desc, 2, 0x6000, 1, VRING_DESC_F_WRITE, 0);
    push_avail(&mut mem, avail, 8, 0, 0);
    write_mmio_u32(&mut blk, VIRTIO_MMIO_REG_QUEUE_NOTIFY, 0);
    assert_eq!(blk.process_pending(&mut mem).unwrap(), 1);
    assert_eq!(mem.get_u8(0x6000), VIRTIO_BLK_S_OK);
    assert_eq!(
        read_mmio_u32(&mut blk, VIRTIO_MMIO_REG_INTERRUPT_STATUS),
        VIRTIO_IRQ_USED_RING
    );
    assert_eq!(blk.pending_irq(), Some(48));
    write_mmio_u32(
        &mut blk,
        VIRTIO_MMIO_REG_INTERRUPT_ACK,
        VIRTIO_IRQ_USED_RING,
    );
    assert_eq!(blk.pending_irq(), None);

    let snap_after_write = blk.snapshot().unwrap();
    // Flush request.
    let mut hdr_flush = [0u8; 16];
    hdr_flush[0..4].copy_from_slice(&VIRTIO_BLK_T_FLUSH.to_le_bytes());
    mem.write_slice(0x4100, &hdr_flush);
    mem.write_slice(0x6100, &[0xff]);
    write_desc(&mut mem, desc, 3, 0x4100, 16, VRING_DESC_F_NEXT, 4);
    write_desc(&mut mem, desc, 4, 0x6100, 1, VRING_DESC_F_WRITE, 0);
    push_avail(&mut mem, avail, 8, 1, 3);
    blk.process_queue(0, &mut mem).unwrap();
    assert_eq!(mem.get_u8(0x6100), VIRTIO_BLK_S_OK);
    assert_eq!(blk.device_as::<VirtioBlk>().unwrap().flush_count(), 1);

    // Read sector 3 back.
    let mut hdr_in = [0u8; 16];
    hdr_in[0..4].copy_from_slice(&VIRTIO_BLK_T_IN.to_le_bytes());
    hdr_in[8..16].copy_from_slice(&3u64.to_le_bytes());
    mem.write_slice(0x4200, &hdr_in);
    write_desc(&mut mem, desc, 5, 0x4200, 16, VRING_DESC_F_NEXT, 6);
    write_desc(
        &mut mem,
        desc,
        6,
        0x7000,
        512,
        VRING_DESC_F_WRITE | VRING_DESC_F_NEXT,
        7,
    );
    write_desc(&mut mem, desc, 7, 0x7200, 1, VRING_DESC_F_WRITE, 0);
    push_avail(&mut mem, avail, 8, 2, 5);
    blk.process_queue(0, &mut mem).unwrap();
    assert_eq!(mem.get_u8(0x7200), VIRTIO_BLK_S_OK);
    let mut read_back = [0u8; 12];
    mem.read_phys(0x7000, &mut read_back).unwrap();
    assert_eq!(&read_back, b"GONDELI-V2!!");
    let (uidx, head, written) = read_used(&mut mem, used, 2);
    assert_eq!((uidx, head, written), (3, 5, 513));

    // Out-of-range sector read returns IOERR.
    hdr_in[8..16].copy_from_slice(&999u64.to_le_bytes());
    mem.write_slice(0x4200, &hdr_in);
    push_avail(&mut mem, avail, 8, 3, 5);
    blk.process_queue(0, &mut mem).unwrap();
    assert_eq!(mem.get_u8(0x7200), VIRTIO_BLK_S_IOERR);

    // Snapshot restore reverts flush_count & queue indices.
    blk.restore(&snap_after_write).unwrap();
    assert_eq!(blk.device_as::<VirtioBlk>().unwrap().flush_count(), 0);
    assert_eq!(blk.queues()[0].last_avail_idx, 1);

    // Cyclic descriptor chain (0 -> 1 -> 0) and self-loop (2 -> 2) and indirect descriptor rejected.
    write_desc(&mut mem, desc, 0, 0x4000, 16, VRING_DESC_F_NEXT, 1);
    write_desc(&mut mem, desc, 1, 0x4010, 16, VRING_DESC_F_NEXT, 0);
    push_avail(&mut mem, avail, 8, 1, 0);
    let err = blk.process_queue(0, &mut mem).unwrap_err();
    assert!(err.to_string().contains("cyclic"), "got {err}");

    write_desc(&mut mem, desc, 2, 0x4000, 16, VRING_DESC_F_NEXT, 2);
    push_avail(&mut mem, avail, 8, 1, 2);
    assert!(
        blk.process_queue(0, &mut mem)
            .unwrap_err()
            .to_string()
            .contains("cyclic")
    );

    write_desc(&mut mem, desc, 3, 0x4000, 16, VRING_DESC_F_INDIRECT, 0);
    push_avail(&mut mem, avail, 8, 1, 3);
    assert!(
        blk.process_queue(0, &mut mem)
            .unwrap_err()
            .to_string()
            .contains("indirect")
    );

    // VirtioRng determinism + snapshot/restore.
    let mut rng_a = VirtioMmio::new("rng-a", None, Box::new(VirtioRng::new(0xdead_beef)));
    let mut rng_b = VirtioMmio::new("rng-b", None, Box::new(VirtioRng::new(0xdead_beef)));
    assert_eq!(
        read_mmio_u32(&mut rng_a, VIRTIO_MMIO_REG_DEVICE_ID),
        VIRTIO_DEV_RNG
    );
    setup_virtio_queue(&mut rng_a, 0, 4, desc, avail, used);
    setup_virtio_queue(&mut rng_b, 0, 4, desc, avail, used);
    let (mut ma, mut mb) = (SparsePhysMem::new(), SparsePhysMem::new());
    write_desc(&mut ma, desc, 0, 0x8000, 32, VRING_DESC_F_WRITE, 0);
    write_desc(&mut mb, desc, 0, 0x8000, 32, VRING_DESC_F_WRITE, 0);
    push_avail(&mut ma, avail, 4, 0, 0);
    push_avail(&mut mb, avail, 4, 0, 0);
    rng_a.process_queue(0, &mut ma).unwrap();
    rng_b.process_queue(0, &mut mb).unwrap();
    let (mut ba, mut bb) = ([0u8; 32], [0u8; 32]);
    ma.read_phys(0x8000, &mut ba).unwrap();
    mb.read_phys(0x8000, &mut bb).unwrap();
    assert_eq!(ba, bb);
    assert_ne!(ba, [0u8; 32]);
    let rng_snap = rng_a.snapshot().unwrap();
    push_avail(&mut ma, avail, 4, 1, 0);
    rng_a.process_queue(0, &mut ma).unwrap();
    let mut next1 = [0u8; 32];
    ma.read_phys(0x8000, &mut next1).unwrap();
    assert_ne!(next1, ba);
    rng_a.restore(&rng_snap).unwrap();
    rng_a.process_queue(0, &mut ma).unwrap();
    let mut next2 = [0u8; 32];
    ma.read_phys(0x8000, &mut next2).unwrap();
    assert_eq!(next1, next2);

    // VirtioConsole TX capture + RX FIFO.
    let mut con = VirtioMmio::new("con", None, Box::new(VirtioConsole::new()));
    assert_eq!(
        read_mmio_u32(&mut con, VIRTIO_MMIO_REG_DEVICE_ID),
        VIRTIO_DEV_CONSOLE
    );
    setup_virtio_queue(&mut con, 0, 4, 0x1000, 0x2000, 0x3000);
    setup_virtio_queue(&mut con, 1, 4, 0x4000, 0x5000, 0x6000);
    con.device_as_mut::<VirtioConsole>()
        .unwrap()
        .push_rx(b"ping");
    let mut cm = SparsePhysMem::new();
    write_desc(&mut cm, 0x1000, 0, 0x9000, 8, VRING_DESC_F_WRITE, 0);
    push_avail(&mut cm, 0x2000, 4, 0, 0);
    con.process_queue(0, &mut cm).unwrap();
    let mut rx_out = [0u8; 4];
    cm.read_phys(0x9000, &mut rx_out).unwrap();
    assert_eq!(&rx_out, b"ping");
    cm.write_slice(0x9100, b"pong");
    write_desc(&mut cm, 0x4000, 0, 0x9100, 4, 0, 0);
    push_avail(&mut cm, 0x5000, 4, 0, 0);
    con.process_queue(1, &mut cm).unwrap();
    assert_eq!(
        con.device_as::<VirtioConsole>().unwrap().tx_string(),
        "pong"
    );

    // VirtioBlk non-power-of-two QueueNum ignored; read-only rejected; VirtioRng::new(0) non-zero.
    blk.restore(&snap_after_write).unwrap();
    write_mmio_u32(&mut blk, VIRTIO_MMIO_REG_QUEUE_SEL, 0);
    write_mmio_u32(&mut blk, VIRTIO_MMIO_REG_QUEUE_READY, 0);
    write_mmio_u32(&mut blk, VIRTIO_MMIO_REG_QUEUE_NUM, 6);
    assert_eq!(blk.queues()[0].num, 8);
    write_mmio_u32(&mut blk, VIRTIO_MMIO_REG_QUEUE_READY, 1);
    blk.device_as_mut::<VirtioBlk>()
        .unwrap()
        .set_read_only(true);
    write_desc(&mut mem, desc, 0, 0x4000, 16, VRING_DESC_F_NEXT, 1);
    write_desc(&mut mem, desc, 1, 0x5000, 512, VRING_DESC_F_NEXT, 2);
    write_desc(&mut mem, desc, 2, 0x6000, 1, VRING_DESC_F_WRITE, 0);
    mem.write_slice(0x6000, &[0xff]);
    push_avail(&mut mem, avail, 8, 1, 0);
    blk.process_queue(0, &mut mem).unwrap();
    assert_eq!(mem.get_u8(0x6000), VIRTIO_BLK_S_IOERR);
    let mut rng_zero = VirtioRng::new(0);
    assert_ne!(rng_zero.next_u64(), 0);

    // Live guest MMIO QueueNotify store executes VirtioRng DMA through Chip::service_virtio_at.
    let mut vm = aarch64_virt_with_ram(ToyDecoder::new(ArchId::Aarch64, true), 0x10_0000).unwrap();
    let ram = aarch64_virt_map::RAM_BASE;
    let rng_base = aarch64_virt_map::VIRTIO_RNG_BASE;
    let mut stage = SparsePhysMem::new();
    write_desc(
        &mut stage,
        ram + 0x2000,
        0,
        ram + 0x5000,
        16,
        VRING_DESC_F_WRITE,
        0,
    );
    push_avail(&mut stage, ram + 0x3000, 4, 0, 0);
    let mut desc_buf = [0u8; 16];
    stage.read_phys(ram + 0x2000, &mut desc_buf).unwrap();
    let mut avail_buf = [0u8; 16];
    stage.read_phys(ram + 0x3000, &mut avail_buf).unwrap();
    let chip = vm.chip_mut(ChipId(0)).unwrap();
    setup_virtio_queue(
        chip.bus_mut()
            .device_as_mut::<VirtioMmio>(rng_base)
            .unwrap(),
        0,
        4,
        ram + 0x2000,
        ram + 0x3000,
        ram + 0x4000,
    );
    chip.load_bytes(ram + 0x2000, &desc_buf).unwrap();
    chip.load_bytes(ram + 0x3000, &avail_buf).unwrap();
    chip.load_bytes(ram, &[0x0f, 0x02]).unwrap(); // str w1, [x0]; hlt
    chip.emu_mut()
        .set_reg("x0", u128::from(rng_base + VIRTIO_MMIO_REG_QUEUE_NOTIFY))
        .unwrap();
    chip.emu_mut().set_reg("x1", 0).unwrap();
    let _ex = chip.run_instructions(4).unwrap();
    let mut out = [0u8; 16];
    chip.read_ram(ram + 0x5000, &mut out).unwrap();
    assert_ne!(out, [0u8; 16]);
}

#[test]
fn lapic_init_sipi_timer_and_snapshot() {
    let mut lapic = Lapic::new("lapic0", 3);
    assert_eq!(read_mmio_u32(&mut lapic, LAPIC_REG_ID), 3 << 24);
    assert_eq!(read_mmio_u32(&mut lapic, LAPIC_REG_VERSION), 0x0005_0014);
    write_mmio_u32(&mut lapic, LAPIC_REG_TPR, 0x20);
    assert_eq!(read_mmio_u32(&mut lapic, LAPIC_REG_TPR), 0x20);
    write_mmio_u32(&mut lapic, LAPIC_REG_SVR, 0x1ff);
    assert!(lapic.is_software_enabled());

    // INIT to APIC ID 1, then SIPI vector 0x08 (entry 0x8000).
    write_mmio_u32(&mut lapic, LAPIC_REG_ICR_HI, 1 << 24);
    write_mmio_u32(&mut lapic, LAPIC_REG_ICR_LO, (5 << 8) | (1 << 14));
    write_mmio_u32(&mut lapic, LAPIC_REG_ICR_LO, (6 << 8) | (1 << 14) | 0x08);
    let ipis = lapic.drain_ipis();
    assert_eq!(ipis.len(), 2);
    assert_eq!(ipis[0].delivery_mode, IpiDeliveryMode::Init);
    assert_eq!(ipis[0].dest_apic_id, 1);
    assert_eq!(ipis[0].shorthand, IpiShorthand::NoShorthand);
    assert_eq!(ipis[1].delivery_mode, IpiDeliveryMode::StartUp);
    assert_eq!(ipis[1].sipi_start_addr(), Some(0x8000));

    // Periodic timer with divider 1 (code 0xb), vector 0x40.
    write_mmio_u32(&mut lapic, LAPIC_REG_DIVIDE_CONFIG, 0x0b);
    assert_eq!(lapic.timer_divider(), 1);
    write_mmio_u32(&mut lapic, LAPIC_REG_LVT_TIMER, (1 << 17) | 0x40);
    write_mmio_u32(&mut lapic, LAPIC_REG_INITIAL_COUNT, 100);
    assert_eq!(read_mmio_u32(&mut lapic, LAPIC_REG_CURRENT_COUNT), 100);
    let snap = lapic.snapshot().unwrap();
    lapic.tick(SimTime::from_us(2)).unwrap(); // 200 ticks at 100 MHz
    assert_eq!(lapic.pending_irq(), Some(0x40));
    write_mmio_u32(&mut lapic, LAPIC_REG_EOI, 0);
    assert_eq!(lapic.pending_irq(), None);
    assert_eq!(lapic.eoi_count(), 1);
    lapic.restore(&snap).unwrap();
    assert_eq!(lapic.eoi_count(), 0);
    assert_eq!(read_mmio_u32(&mut lapic, LAPIC_REG_CURRENT_COUNT), 100);
}

#[test]
fn vcpu_cluster_psci_sbi_lapic_domain_slots_and_atomic_monitor() {
    // MttcgCoordinator enforces preregister_sync_core before mark_online.
    let coord = MttcgCoordinator::new();
    assert!(coord.mark_online(1).is_err());
    coord.preregister_sync_core(1).unwrap();
    coord.mark_online(1).unwrap();
    assert!(coord.is_online(1));

    // 2-vCPU cluster with PSCI_CPU_ON + deterministic round-robin execution.
    let mut cluster = VcpuCluster::new(2);
    let mut c0 = Chip::new(
        ChipConfig::new(ChipId(0), "cpu0"),
        ToyDecoder::new(ArchId::Aarch64, true),
    )
    .unwrap();
    let mut c1 = Chip::new(
        ChipConfig::new(ChipId(1), "cpu1"),
        ToyDecoder::new(ArchId::Aarch64, true),
    )
    .unwrap();
    c0.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    c1.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    c0.load_bytes(0x1000, &[0x01, 0x01, 0x02]).unwrap(); // x0 += 2; hlt
    c1.load_bytes(0x1200, &[0x01, 0x02]).unwrap(); // x0 += 1; hlt
    c0.emu_mut().set_pc(Address::new(RAM, 0x1000));
    cluster.add_vcpu(0, 0, c0, VcpuState::Running).unwrap();
    cluster.add_vcpu(1, 1, c1, VcpuState::Off).unwrap();
    assert_eq!(
        cluster.psci_call(0, PSCI_VERSION, 0, 0, 0),
        i64::from(PSCI_VERSION_1_1)
    );
    assert_eq!(
        cluster.psci_call(0, PSCI_CPU_ON, 1, 0x1200, 40),
        PSCI_SUCCESS
    );
    assert!(cluster.coordinator().is_sync_core_registered(1));
    assert_eq!(
        cluster.psci_call(0, PSCI_CPU_ON, 1, 0x1200, 40),
        PSCI_ALREADY_ON
    );

    let snap = cluster.snapshot().unwrap();
    let rounds = cluster.run_rounds(10).unwrap();
    assert_eq!(rounds, 2);
    assert_eq!(cluster.vcpu(0).unwrap().emu().get_reg("x0").unwrap(), 2);
    assert_eq!(cluster.vcpu(1).unwrap().emu().get_reg("x0").unwrap(), 41);

    // Restore and check PSCI_CPU_OFF + SBI HSM.
    cluster.restore(&snap).unwrap();
    assert_eq!(cluster.psci_call(1, PSCI_CPU_OFF, 0, 0, 0), PSCI_SUCCESS);
    assert_eq!(cluster.vcpu_state(1), Some(VcpuState::Off));
    assert_eq!(
        cluster
            .sbi_hsm_call(0, SBI_HSM_HART_GET_STATUS, 1, 0, 0)
            .value,
        1
    );
    assert_eq!(
        cluster
            .sbi_hsm_call(0, SBI_HSM_HART_START, 1, 0x1200, 99)
            .error,
        SBI_SUCCESS
    );
    assert_eq!(
        cluster
            .sbi_hsm_call(0, SBI_HSM_HART_START, 1, 0x1200, 99)
            .error,
        SBI_ERR_ALREADY_AVAILABLE
    );
    assert_eq!(cluster.vcpu(1).unwrap().emu().get_reg("a0").unwrap(), 1);
    assert_eq!(cluster.vcpu(1).unwrap().emu().get_reg("a1").unwrap(), 99);
    assert_eq!(
        cluster.sbi_hsm_call(1, SBI_HSM_HART_STOP, 0, 0, 0).error,
        SBI_SUCCESS
    );

    let epoch = cluster.broadcast_invalidate_vpn(AlignedVpn::from_va(0x1000), Some(MmuMode::USER));
    assert_eq!(epoch, 1);

    // LAPIC INIT + SIPI brings secondary vCPU online at vector << 12 (0x8000).
    cluster
        .vcpu_mut(1)
        .unwrap()
        .map_ram(0x8000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let init_ipi = gndli_system::periph::LapicIpi {
        vector: 0,
        delivery_mode: IpiDeliveryMode::Init,
        level_assert: true,
        trigger_level: false,
        shorthand: IpiShorthand::NoShorthand,
        dest_apic_id: 1,
    };
    let sipi_ipi = gndli_system::periph::LapicIpi {
        vector: 0x08,
        delivery_mode: IpiDeliveryMode::StartUp,
        level_assert: true,
        trigger_level: false,
        shorthand: IpiShorthand::NoShorthand,
        dest_apic_id: 1,
    };
    assert_eq!(cluster.deliver_lapic_ipi(0, init_ipi), 1);
    assert_eq!(cluster.deliver_lapic_ipi(0, sipi_ipi), 1);
    assert_eq!(cluster.vcpu_state(1), Some(VcpuState::Running));
    assert_eq!(cluster.vcpu(1).unwrap().emu().pc().offset, 0x8000);

    // DomainSlotTable zero-flush hits & LRU eviction.
    let mut slots = DomainSlotTable::new(2);
    let k_el1 = DomainSlotKey {
        vmid: 1,
        asid: 1,
        mode: MmuMode::KERNEL,
        ttbr_or_root: 0x1000,
    };
    let k_el2 = DomainSlotKey {
        vmid: 0,
        asid: 0,
        mode: MmuMode::HYP,
        ttbr_or_root: 0x2000,
    };
    let k_vm2 = DomainSlotKey {
        vmid: 2,
        asid: 1,
        mode: MmuMode::KERNEL,
        ttbr_or_root: 0x3000,
    };
    assert_eq!(
        slots.switch_to(k_el1),
        DomainSwitchOutcome::Installed {
            slot: 0,
            evicted: None
        }
    );
    assert_eq!(
        slots.switch_to(k_el2),
        DomainSwitchOutcome::Installed {
            slot: 1,
            evicted: None
        }
    );
    assert_eq!(slots.switch_to(k_el1), DomainSwitchOutcome::Hit { slot: 0 });
    assert_eq!(
        slots.switch_to(k_vm2),
        DomainSwitchOutcome::Installed {
            slot: 1,
            evicted: Some(k_el2)
        }
    );
    assert_eq!((slots.hits(), slots.misses(), slots.evictions()), (1, 3, 1));
    assert_eq!(slots.invalidate_vmid(1), 1);
    assert_eq!(slots.resident_count(), 1);

    // AtomicExclusiveMonitor: 1/2/4/8B subword CAS + ABA generation rejection + 4-thread contention.
    let mon = Arc::new(AtomicExclusiveMonitor::default());
    let word = Arc::new(AtomicU64::new(0x1122_3344_5566_7788));
    assert_eq!(
        AtomicExclusiveMonitor::cas_subword(&word, 0, 1, 0x88, 0x99).unwrap(),
        (true, 0x88)
    );
    assert_eq!(
        AtomicExclusiveMonitor::cas_subword(&word, 2, 2, 0x5566, 0xabcd).unwrap(),
        (true, 0x5566)
    );
    assert_eq!(
        AtomicExclusiveMonitor::cas_subword(&word, 4, 4, 0x1122_3344, 0xdead_beef).unwrap(),
        (true, 0x1122_3344)
    );
    assert_eq!(word.load(Ordering::Acquire), 0xdead_beef_abcd_7799);
    assert!(AtomicExclusiveMonitor::cas_subword(&word, 0, 3, 0, 1).is_err());

    let t0 = mon.reserve(0, 0x1000, 8).unwrap();
    let t1 = mon.reserve(1, 0x1000, 8).unwrap();
    assert!(!mon.store_exclusive(t0).unwrap());
    assert!(mon.store_exclusive(t1).unwrap());
    // Re-reserving by vcpu 0 has a strictly newer generation (prevents ABA with stale t0).
    let t0_new = mon.reserve(0, 0x1000, 8).unwrap();
    assert_ne!(t0.generation, t0_new.generation);
    assert!(!mon.store_exclusive(t0).unwrap());
    assert!(mon.store_exclusive(t0_new).unwrap());

    let counter = Arc::new(AtomicU64::new(0));
    let wins = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for tid in 0..4u16 {
        let m = Arc::clone(&mon);
        let c = Arc::clone(&counter);
        let w = Arc::clone(&wins);
        handles.push(std::thread::spawn(move || {
            for _ in 0..250 {
                loop {
                    let cur = c.load(Ordering::Acquire);
                    let tok = m.reserve(tid, 0x4000, 8).unwrap();
                    if m.store_exclusive_cas(tok, &c, 0, cur, cur + 1).unwrap().0 {
                        w.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::Acquire), 1000);
    assert_eq!(wins.load(Ordering::Acquire), 1000);
}

#[test]
fn machine_poison_latch_overlap_guards_and_snapshot_v4() {
    // PRPH/SRAM overlap and base_domain guards.
    let mut guard_chip = Chip::new(
        ChipConfig::new(ChipId(0), "g"),
        ToyDecoder::new(ArchId::Aarch64, false),
    )
    .unwrap();
    guard_chip
        .map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    assert!(matches!(
        guard_chip.map_peripheral(0x2000, Box::new(Pl011Uart::new("u", None))),
        Err(SysError::Bus(BusError::Overlap { .. }))
    ));
    let mut m_dom = Machine::new();
    m_dom.set_base_domain(Some(SecurityState::Secure));
    assert!(matches!(
        m_dom.add_chip(guard_chip),
        Err(SysError::InvalidConfig(_))
    ));
    m_dom
        .register_sram_region("sram0", 0x5000_0000, 0x1000)
        .unwrap();
    assert!(matches!(
        m_dom.register_sram_region("sram1", 0x5000_0800, 0x1000),
        Err(SysError::Bus(BusError::Overlap { .. }))
    ));

    // Two-chip machine: corrupt peripheral snapshot on chip 0 (restored after chip 1 in reverse
    // rollback order) poisons Machine until reset() or clean restore().
    let mut m = Machine::new();
    for id in [0u16, 1u16] {
        let mut c = Chip::new(
            ChipConfig::new(ChipId(id), format!("c{id}")),
            ToyDecoder::new(ArchId::Aarch64, false),
        )
        .unwrap();
        c.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
            .unwrap();
        c.map_peripheral(0x9000, Box::new(Pl011Uart::new(format!("u{id}"), None)))
            .unwrap();
        c.load_bytes(0x1000, &[0x01, 0x01, 0x01, 0x02]).unwrap();
        c.emu_mut().set_pc(Address::new(RAM, 0x1000));
        m.add_chip(c).unwrap();
    }
    let clean_snap = m.snapshot().unwrap();
    let mut bad_snap = clean_snap.clone();
    bad_snap
        .chip_snapshot_mut(ChipId(0))
        .unwrap()
        .bus_snapshots_mut()
        .insert(0x9000, vec![0xff, 0xff, 0x00]);
    assert!(m.restore(&bad_snap).is_err());
    assert!(m.is_poisoned());
    assert!(matches!(m.run_quanta(1), Err(SysError::Poisoned(_))));
    assert!(matches!(
        m.step_chip(ChipId(0), 1),
        Err(SysError::Poisoned(_))
    ));
    assert!(matches!(m.snapshot(), Err(SysError::Poisoned(_))));

    // Clean restore clears poison.
    m.restore(&clean_snap).unwrap();
    assert!(!m.is_poisoned());
    assert!(m.restore(&bad_snap).is_err());
    // Reset also clears poison.
    m.reset().unwrap();
    assert!(!m.is_poisoned());

    // Step chip 0 once, capture MEMUSNP1 v4, mutate RAM & regs, restore & verify exact state.
    m.chip_mut(ChipId(0))
        .unwrap()
        .load_bytes(0x2000, b"SNAP-V4-DATA")
        .unwrap();
    let _s1 = m.step_chip(ChipId(0), 1).unwrap();
    assert_eq!(m.chip(ChipId(0)).unwrap().emu().get_reg("x0").unwrap(), 1);

    // 2-phase quiesce drift detection.
    let ticket = prepare_quiesce(&m).unwrap();
    assert!(verify_quiesced(&m, &ticket).all_quiesced);
    let _s2 = m.step_chip(ChipId(0), 1).unwrap();
    assert!(!verify_quiesced(&m, &ticket).all_quiesced);

    let bytes = save_machine_bytes(&mut m).unwrap();
    assert_eq!(&bytes[0..8], MEMUSNP_MAGIC);
    assert_eq!(
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        MEMUSNP_VERSION
    );
    let parsed = SnapshotV4::from_bytes(&bytes).unwrap();
    assert_eq!(parsed.flags, MEMUSNP_FLAG_QUIESCED);

    // Tamper & trailing byte & oversized length rejection.
    let mut tampered = bytes.clone();
    tampered[29] ^= 0x01;
    assert!(SnapshotV4::from_bytes(&tampered).is_err());
    let mut trailing = bytes.clone();
    trailing.push(0x00);
    assert!(SnapshotV4::from_bytes(&trailing).is_err());
    let mut fake_huge = bytes.clone();
    let huge = (MAX_SNAPSHOT_BYTES as u64) + 1;
    fake_huge[20..28].copy_from_slice(&huge.to_le_bytes());
    assert!(SnapshotV4::from_bytes(&fake_huge).is_err());

    // File roundtrip + state restore.
    let tmp_path = std::env::temp_dir().join(format!("gndli_snap_v4_{}.bin", std::process::id()));
    parsed.save_file(&tmp_path).unwrap();
    let loaded = SnapshotV4::load_file(&tmp_path).unwrap();
    let _rm = std::fs::remove_file(&tmp_path);
    assert_eq!(loaded, parsed);

    m.chip_mut(ChipId(0))
        .unwrap()
        .load_bytes(0x2000, b"CORRUPTED!!!")
        .unwrap();
    m.chip_mut(ChipId(0))
        .unwrap()
        .emu_mut()
        .set_reg("x0", 777)
        .unwrap();
    load_machine_bytes(&mut m, &bytes).unwrap();
    assert_eq!(m.chip(ChipId(0)).unwrap().emu().get_reg("x0").unwrap(), 2);
    let mut buf = [0u8; 12];
    m.chip_mut(ChipId(0))
        .unwrap()
        .read_ram(0x2000, &mut buf)
        .unwrap();
    assert_eq!(&buf, b"SNAP-V4-DATA");

    // MEMUSNP1 v4 corrupt chip 1 frame latches Machine poisoned mid-way.
    let mut bad_v4 = loaded;
    bad_v4
        .chips
        .get_mut(&ChipId(1))
        .unwrap()
        .bus
        .insert(0x9000, vec![0xfe, 0xff]);
    let bad_v4_bytes = bad_v4.to_bytes().unwrap();
    assert!(load_machine_bytes(&mut m, &bad_v4_bytes).is_err());
    assert!(m.is_poisoned());
    load_machine_bytes(&mut m, &bytes).unwrap();
    assert!(!m.is_poisoned());

    // Hostile v4 frames (bad MmuMode, overflowing ram_range, truncating PFN) rejected on decode.
    let mut bad_mode = parsed.clone();
    bad_mode.chips.get_mut(&ChipId(0)).unwrap().mmu_mode = 99;
    assert!(SnapshotV4::from_bytes(&bad_mode.to_bytes().unwrap()).is_err());
    let mut bad_ram = parsed.clone();
    bad_ram
        .chips
        .get_mut(&ChipId(0))
        .unwrap()
        .ram_ranges
        .push((0x1000, u64::MAX, 0xff));
    assert!(SnapshotV4::from_bytes(&bad_ram.to_bytes().unwrap()).is_err());
    let mut bad_pfn = parsed;
    bad_pfn.pages.push(gndli_system::MemPageFrameV4 {
        chip_id: ChipId(0),
        space: gndli_core::AddressSpaceId(0),
        pfn: 1u64 << 52,
        data: vec![0u8; 4096],
    });
    assert!(SnapshotV4::from_bytes(&bad_pfn.to_bytes().unwrap()).is_err());
}

#[test]
fn real_sleigh_aarch64_el1h_seed() {
    let Ok(dir) = std::env::var("GONDELI_SLEIGH_DIR") else {
        return;
    };
    let path = std::path::PathBuf::from(dir);
    if !path.is_dir() {
        return;
    }
    let mut reg = LanguageRegistry::new();
    let count = reg.scan_processors_dir(&path).unwrap();
    if count == 0 {
        return;
    }
    let isa = Arc::new(reg.load_language("AARCH64:LE:64:v8A", None).unwrap());
    let m = aarch64_virt_with_ram(isa, 0x10_0000).unwrap();
    let c = m.chip(ChipId(0)).unwrap();
    assert_eq!(c.emu().get_reg("currentel").unwrap(), 0x4);
    assert_eq!(c.emu().get_reg("spsel").unwrap(), 1);
    assert_eq!(c.emu().get_reg("daif").unwrap(), 0x3c0);
}
