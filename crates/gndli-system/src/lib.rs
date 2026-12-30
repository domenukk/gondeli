//! Layer 3 multi-chip fabric, MMU/IOMMU, trust domains, peripherals, and platform SDK.
//!
//! All modules except [`plugin`] enforce `#![forbid(unsafe_code)]`, use strictly
//! deterministic ordered collections (`BTreeMap`/`BTreeSet`), and remain `wasm32`-clean
//! (`libloading` and host-only `Instant` timing are gated behind `not(target_family = "wasm")`).

mod a64_abort_iss;
mod a64_sys_dec;
mod arm_sys_dec;
pub mod attack;
pub mod boards;
pub mod boot;
mod boot_arm;
mod boot_fdt;
mod boot_sbi;
pub mod bus;
pub mod chip;
mod chip_ext;
mod chip_fw;
mod chip_io;
mod chip_mmio;
mod chip_ops;
mod chip_snap;
mod chip_traps;
mod chip_traps_a64;
mod chip_traps_arm;
pub mod chip_ttd;
pub mod error;
pub mod fidelity;
pub mod firewall_ip;
pub mod firewall_loaders;
pub mod fuzz;
pub mod gdb;
#[cfg(not(target_arch = "wasm32"))]
pub mod gdb_tcp;
pub mod gdb_xml;
pub mod iommu;
pub mod iommu_ext;
pub mod iommu_extra;
pub mod iommu_riscv;
mod iommu_riscv_mmio;
mod iommu_riscv_walk;
pub mod iommu_walk;
pub mod kmemleak;
pub mod machine;
pub mod machine_cluster;
pub mod machine_ttd;
pub mod mmio_intercept;
pub mod mmu;
#[cfg(not(target_arch = "wasm32"))]
pub mod mttcg_runner;
pub mod periph;
pub mod plugin;
pub mod priv_guard;
mod priv_tables;
pub mod smp;
mod smp_sync;
#[cfg(not(target_arch = "wasm32"))]
mod snapshot_io;
pub mod snapshot_v4;
pub mod soc;
pub mod sys_sanitizers;
mod sys_userops;
mod sys_userops_arm;
pub mod time;
pub mod trust;
pub mod world;
pub mod world_taint;

pub use a64_sys_dec::Aarch64SysDecoder;
pub use arm_sys_dec::Armv7SysDecoder;
pub use attack::{
    CtLeak, CtTrace, CtVerify, DmaToctouDetector, DmaToctouFinding, EccResult, GlitchHit,
    GlitchKind, HsiaoEcc72, MAX_ATTACK_TRACKED_ENTRIES, MAX_ROWHAMMER_ROWS, RevizorMrt,
    RevizorViolation, RowhammerFlip, RowhammerModel, RowhammerPattern, SnapshotGlitchSweep,
    SpecTraceOp, SpeculationSim, StaleIotlbProbe, StoreBufferEntry, TransientFinding,
    TransientKind, WeakMemEngine,
};
pub use boards::{
    DEFAULT_RAM_SIZE, DEFAULT_SHARED_SRAM_SIZE, aarch64_virt, aarch64_virt_el2_with_ram,
    aarch64_virt_map, aarch64_virt_with_ram, arm_virt, arm_virt_map, arm_virt_with_ram,
    attach_dart_iommu, attach_riscv_iommu, attach_virtio_gpu, attach_virtio_input,
    attach_vtd_iommu, cortex_m33_map, cortex_m33_tz, dual_chip_map, dual_chip_soc,
    dual_chip_soc_with_ram, read_pl011_tx, read_uart16550_tx, read_x86_com1_tx, riscv64_virt,
    riscv64_virt_map, riscv64_virt_with_ram, virtio_mmio_cmdline_args, x86_64_pc, x86_64_pc_map,
    x86_64_pc_with_ram,
};
pub use boot::{
    ARM64_IMAGE_MAGIC, BoardFdtExtras, BootInfo, FDT_LAST_COMP_VERSION, FDT_MAGIC, FDT_VERSION,
    FdtBuilder, PhysRange, RISCV_IMAGE_MAGIC2, RiscvSbiHandler, SbiConsoleLog, VirtioMmioFdtSlot,
    X86_BOOT_PARAMS_ADDR, X86_BZIMAGE_MAGIC, X86_CMDLINE_ADDR, X86_GDT_ADDR, X86_KERNEL_LOAD_ADDR,
    X86_PML4_ADDR, build_aarch64_virt_dtb, build_aarch64_virt_dtb_with_extras,
    build_riscv64_virt_dtb, build_riscv64_virt_dtb_with_extras, load_aarch64_linux,
    load_aarch64_linux_with_extras, load_elf64_segments, load_riscv64_linux,
    load_riscv64_linux_with_extras, load_x86_64_linux,
};
pub use boot_arm::{
    ARM_IMAGE_TEXT_OFFSET, build_arm_virt_dtb, build_arm_virt_dtb_with_extras, load_arm_linux,
    load_arm_linux_with_extras,
};
pub use bus::{
    BusError, BusMappingInfo, BusRouter, Peripheral, StubPeripheral, UnmodeledPeripheral,
    checked_end,
};
pub use chip_fw::LAZY_MMIO_OVERLAY_THRESHOLD;
pub use chip_snap::FastCoreSnapshot;
pub use chip_traps_a64::{A64_INSN_GENTER, A64_INSN_GEXIT};
pub use chip_ttd::ChipReplayBridge;
pub use error::{SysError, SysExit};
pub use fidelity::{FidelityHit, FidelityRecorder, FidelityReport, StubOverride};
pub use firewall_ip::{
    FirewalledPhysMem, GptGpi, IommuPhysMem, RegionFirewallPeriph, RegisterFirewallPeriph, RmeGpt,
    VirtioDmaConfig,
};
pub use firewall_loaders::{
    FirewallLoaderError, MAX_POLICY_ELF_BYTES, MAX_POLICY_FDT_BYTES, MAX_POLICY_FDT_DEPTH,
    MAX_POLICY_FDT_TOKENS, MAX_POLICY_LOADER_RULES, load_elf64_ac_config_into,
    load_fdt_firewall_into, load_rules_into_firewall, parse_elf64_ac_config_rules,
    parse_fdt_firewall_rules,
};
pub use fuzz::{
    CmpLogEntry, CmpLogTable, DEFAULT_CMPLOG_CAPACITY, DEFAULT_COVERAGE_MAP_SIZE, EdgeCoverageMap,
    FuzzDriver, FuzzInjector, FuzzOutcome, FuzzRunResult, FuzzStats, InputTarget,
    MAX_COVERAGE_MAP_SIZE,
};
#[cfg(feature = "gdb")]
pub use gdb::GdbStubMemoryConn;
pub use gdb::{
    DEFAULT_CONTINUE_BUDGET, DecodePacketError, GdbConnection, GdbServer, InMemoryConnection,
    MAX_RSP_MEM_BYTES, MAX_RSP_PACKET_BYTES, decode_packet_body, frame_packet, rsp_checksum,
};
#[cfg(not(target_arch = "wasm32"))]
pub use gdb_tcp::{DEFAULT_TCP_READ_TIMEOUT_MS, TcpGdbConnection, TcpGdbServer};
pub use gdb_xml::{
    GdbRegBacking, GdbRegDesc, GdbXmlMode, gdb_register_list, gdb_register_list_with_mode,
    synthesize_target_xml, synthesize_target_xml_with_mode,
};
pub use iommu::{
    ContextDescriptor, DEFAULT_EVENT_QUEUE_CAP, DEFAULT_MAX_STREAM_ID, SMMUV3_MMIO_SIZE,
    SharedSmmu, SmmuCommand, SmmuEvent, SmmuEventKind, SmmuV3, StreamConfig, StreamTableEntry,
};
pub use iommu_ext::{DartIommu, EXT_IOMMU_MMIO_SIZE, VtdIommu};
pub use iommu_extra::{
    IommuDmaError, S2Mpu, S2MpuRegion, SartFilter, SartRegion, SharedIommu, UatIommu,
};
pub use iommu_riscv::{
    DC_TC_GADE, DC_TC_PDTV, DC_TC_SADE, DC_TC_SBE, DC_TC_SXL, DC_TC_V, DEFAULT_RISCV_DDTC_CAP,
    DEFAULT_RISCV_FAULT_CAP, DEFAULT_RISCV_IOTLB_CAP, MAX_RISCV_IOMMU_CAP, RISCV_DC_SIZE,
    RISCV_IOMMU_MMIO_SIZE, RiscvDdtMode, RiscvDeviceContext, RiscvGStageMode, RiscvIommu,
    RiscvIommuCommand, RiscvIommuFault, RiscvIommuFaultKind, RiscvS1Mode,
};
pub use iommu_walk::IommuMmioGate;
pub use kmemleak::{
    KernelSymbol, KernelSymsFormat, KmemleakAlloc, KmemleakReport, KmemleakTracker,
    MAX_KMEMLEAK_ALLOCS, MAX_KMEMLEAK_SCAN_BYTES, detect_kernel_syms_format, lookup_kernel_symbol,
    parse_system_map,
};
pub use machine::{
    Chip, ChipConfig, ChipSnapshot, Machine, MachineSnapshot, RunReport, UserWatchpoint,
};
pub use machine_cluster::{
    ChipCluster, ClockDomain, ClusterKind, ClusterSnapshot, CoreRunState, MachineRamBinding,
    PeerBusBridge, SharedRamBinding,
};
pub use machine_ttd::MachineTtdSession;
pub use mmio_intercept::{
    DEFAULT_MAX_UNMAPPED_EVENTS, MAX_SYNTH_STREAM_LEN, MmioStubKind, MmioStubPolicy, MmioTelemetry,
    SynthesizedPeripheral, UnmappedMmioEvent,
};
pub use mmu::{
    ARM_SCTLR_M, ARM_TTBCR_EAE, Aarch64El3, Aarch64GuardedExt, Aarch64VaTranslator, Aarch64Vmsa,
    AddressTranslator, Armv7LpaeMmu, Armv7LpaeVaTranslator, Armv7Mmu, Armv7VaTranslator, Armv8mMpu,
    ChipTranslator, ExceptionFrame, ExceptionLevel, Granule, GuardedLevel, GuardedPerm,
    GuardedReturnFrame, Idau, IdauRegion, IdauResult, MmuExecCtx, MpuRegion, NoIdau, PMP_ENTRIES,
    PhysMem, Pmp, PmpMatch, RiscvPriv, RiscvSv, RiscvVaTranslator, RoPhysRange, SMRAMC_D_CLS,
    SMRAMC_D_LCK, SMRAMC_D_OPEN, SMRAMC_G_SMRAME, Sau, SauAttr, SauRegion, SauSecurity, ScrEl3,
    SmcOutcome, SmmSaveState, SoftMmuPhys, SparsePhysMem, SvMode, TableIdau, TranslateRequest,
    TranslationFault, TranslationFaultKind, TranslationPerms, TranslationResult, X86Paging, X86Smm,
    X86VaTranslator,
};
#[cfg(not(target_arch = "wasm32"))]
pub use mttcg_runner::{MttcgReport, ParallelMttcg};
pub use periph::{
    ABS_X, ABS_Y, BTN_EXTRA, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_SIDE, CLK_REG_DIV_BASE,
    CLK_REG_ENABLE_HI, CLK_REG_ENABLE_LO, ClockGate, EV_ABS, EV_KEY, EV_LED, EV_REL, EV_REP,
    EV_SYN, GpuCursorState, GpuRect, IrqRoute, IrqRouter, IrqSource, IrqTarget, MAX_IRQ_ROUTES,
    MAX_NVRAM_BYTES, MAX_SIMPLEFB_BYTES, MAX_SIMPLEFB_DIM, MAX_SOC_DOMAINS,
    MAX_VIRTIO_INPUT_EVENTS, Nvram, REL_HWHEEL, REL_WHEEL, REL_X, REL_Y, RST_REG_ASSERT_HI,
    RST_REG_ASSERT_LO, RST_REG_CAUSE, RST_REG_COUNT, RST_REG_PULSE_HI, RST_REG_PULSE_LO,
    ResetController, SOC_CTRL_SIZE, SYN_REPORT, SimpleFbConfig, SimpleFbFormat, SimpleFbLimits,
    VIRTIO_DEV_INPUT, VIRTIO_GPU_CMD_GET_CAPSET, VIRTIO_GPU_CMD_GET_CAPSET_INFO,
    VIRTIO_GPU_CMD_GET_EDID, VIRTIO_GPU_CMD_MOVE_CURSOR, VIRTIO_GPU_CMD_UPDATE_CURSOR,
    VIRTIO_GPU_FLAG_FENCE, VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM, VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM,
    VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM, VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM,
    VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM,
    VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM, VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM,
    VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
    VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY, VIRTIO_GPU_RESP_ERR_UNSUPP, VIRTIO_INPUT_CFG_ABS_INFO,
    VIRTIO_INPUT_CFG_EV_BITS, VIRTIO_INPUT_CFG_ID_DEVIDS, VIRTIO_INPUT_CFG_ID_NAME,
    VIRTIO_INPUT_CFG_ID_SERIAL, VIRTIO_INPUT_CFG_PROP_BITS, VIRTIO_INPUT_CFG_UNSET, VirtioInput,
    VirtioInputDevIds, VirtioInputEvent, VirtioInputKind, convert_pixel_to_rgba,
    is_supported_gpu_format, read_simplefb_rgba, read_simplefb_rgba_with_format,
    read_simplefb_rgba_with_limits,
};
pub use periph::{
    ArmGenericTimer, CLINT_SIZE, COM1_PORT_BASE, DEFAULT_NET_MTU, DEFAULT_NET_QUEUE_DEPTH,
    DEFAULT_SWITCH_INFLIGHT_CAP, DEFAULT_SWITCH_TRACE_CAP, DEFAULT_VIRTIO_BLK_SECTORS,
    DEFAULT_VIRTIO_RNG_SEED, ETH_BROADCAST_MAC, GICV3_MAX_IRQS, GICV3_SPURIOUS_IRQ, GicV3,
    GicV3Redist, IOAPIC_BASE, IOAPIC_NUM_REDIR, IOAPIC_REG_SEL, IOAPIC_REG_WIN, IOAPIC_SIZE,
    InFlightFrame, IoApic, IoPortRouter, IpcMailbox, IpiDeliveryMode, IpiShorthand, IrqGroup,
    LAPIC_BASE, LAPIC_SIZE, Lapic, LapicIpi, MAX_ETH_FRAME_BYTES, MailboxTraceEntry, NVIC_MAX_IRQS,
    NVIC_SIZE, NetPortId, Nvic, PL011_SIZE, PL031_SIZE, PLIC_BASE, PLIC_NUM_CONTEXTS,
    PLIC_NUM_SOURCES, PLIC_SIZE, Pl011Uart, Pl031Rtc, RiscvClint, RiscvPlic, SharedSram,
    SwitchPort, SwitchTraceEntry, TIMER_SIZE, UART16550_SIZE, Uart16550, VIRTIO_BLK_S_IOERR,
    VIRTIO_BLK_S_OK, VIRTIO_BLK_S_UNSUPP, VIRTIO_BLK_SECTOR_SIZE, VIRTIO_BLK_T_FLUSH,
    VIRTIO_BLK_T_IN, VIRTIO_BLK_T_OUT, VIRTIO_DEV_BLK, VIRTIO_DEV_CONSOLE, VIRTIO_DEV_GPU,
    VIRTIO_DEV_NET, VIRTIO_DEV_RNG, VIRTIO_F_VERSION_1, VIRTIO_GPU_CMD_GET_DISPLAY_INFO,
    VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING, VIRTIO_GPU_CMD_RESOURCE_CREATE_2D,
    VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING, VIRTIO_GPU_CMD_RESOURCE_FLUSH,
    VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SET_SCANOUT, VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D,
    VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID,
    VIRTIO_GPU_RESP_ERR_UNSPEC, VIRTIO_GPU_RESP_OK_DISPLAY_INFO, VIRTIO_GPU_RESP_OK_NODATA,
    VIRTIO_IRQ_CONFIG_CHANGE, VIRTIO_IRQ_USED_RING, VIRTIO_MAX_CHAIN_BYTES, VIRTIO_MAX_DESC_CHAIN,
    VIRTIO_MAX_QUEUE_SIZE, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_SIZE, VIRTIO_MMIO_VENDOR_ID,
    VIRTIO_MMIO_VERSION, VIRTIO_NET_F_MAC, VIRTIO_NET_F_STATUS, VIRTIO_NET_HDR_LEN,
    VIRTIO_NET_S_LINK_UP, VRING_DESC_F_INDIRECT, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtQueue,
    VirtioBlk, VirtioConsole, VirtioDevice, VirtioGpu, VirtioMmio, VirtioNet, VirtioRng,
    VirtqChain, VirtqDesc, VirtualNetSwitch, ipc_mailbox_pair,
};
pub use periph::{
    GPIO_MMIO_SIZE, GpioController, GpioPinDir, GpioPinEvent, GpioTrigger, I2cBus, I2cDevice,
    I2cRegDevice, PCI_ECAM_DEFAULT_SIZE, PciBar, PciBarKind, PciBarMapping, PciBdf, PciBus,
    PciDevice, PciDmaConfig, PciIrqEvent, PciMsiEvent, SpiBus, SpiDevice, SpiMemDevice, SpmiBus,
    SpmiDevice, SpmiRegDevice,
};
pub use plugin::{
    GNDLI_PLUGIN_ABI_V1, GNDLI_PLUGIN_ERR_BAD_OFFSET, GNDLI_PLUGIN_ERR_BAD_SIZE,
    GNDLI_PLUGIN_ERR_BUFFER_TOO_SMALL, GNDLI_PLUGIN_ERR_CORRUPT, GNDLI_PLUGIN_ERR_GENERIC,
    GNDLI_PLUGIN_ERR_PANIC, GNDLI_PLUGIN_ERR_UNSUPPORTED, GNDLI_PLUGIN_MAGIC, GNDLI_PLUGIN_OK,
    GNDLI_PLUGIN_SYMBOL, GndliPluginV1, MAX_PLUGIN_NAME_BYTES, MAX_PLUGIN_SNAPSHOT_BYTES,
    PluginPeripheral, ffi_guard,
};
#[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
pub use plugin::{load_dynamic_plugin, load_trusted_dynamic_plugin};
pub use priv_guard::{PrivGuard, PrivOpKind, PrivViolation, mmu_mode_for};
pub use smp::{
    AtomicExclusiveMonitor, DEFAULT_DOMAIN_SLOTS, DEFAULT_MONITOR_STRIPES, DomainSlotEntry,
    DomainSlotKey, DomainSlotTable, DomainSwitchOutcome, EXCLUSIVE_GRANULE_BYTES, ExclusiveToken,
    MttcgCoordinator, PSCI_AFFINITY_INFO_64, PSCI_ALREADY_ON, PSCI_CPU_OFF, PSCI_CPU_ON,
    PSCI_CPU_ON_32, PSCI_CPU_SUSPEND_32, PSCI_CPU_SUSPEND_64, PSCI_DENIED, PSCI_INVALID_PARAMETERS,
    PSCI_NOT_SUPPORTED, PSCI_SUCCESS, PSCI_SYSTEM_OFF, PSCI_SYSTEM_RESET, PSCI_VERSION,
    PSCI_VERSION_1_1, SBI_ERR_ALREADY_AVAILABLE, SBI_ERR_DENIED, SBI_ERR_FAILED,
    SBI_ERR_INVALID_ADDRESS, SBI_ERR_INVALID_PARAM, SBI_ERR_NOT_SUPPORTED, SBI_EXT_HSM,
    SBI_HSM_HART_GET_STATUS, SBI_HSM_HART_START, SBI_HSM_HART_STOP, SBI_HSM_HART_SUSPEND,
    SBI_SUCCESS, SbiRet, VcpuCluster, VcpuClusterSnapshot, VcpuState,
};
pub use snapshot_v4::{
    ChipFrameV4, MAX_SNAPSHOT_BYTES, MAX_TOTAL_RAM_BYTES, MEMUSNP_FLAG_QUIESCED, MEMUSNP_MAGIC,
    MEMUSNP_VERSION, MemPageFrameV4, QuiesceCheck, QuiesceTicket, SmmuFrameV4, SnapshotV4,
    load_machine_bytes, prepare_quiesce, save_machine_bytes, verify_quiesced,
};
pub use soc::{
    CoreFuzzConfig, CoreFuzzDriver, CoreFuzzRunResult, CoreIntrospection, CoreResetOptions,
    PeerStepPolicy, RegInit,
};
pub use sys_sanitizers::{
    CrossChipTsan, DEFAULT_MAX_SANITIZER_REPORTS, DEFAULT_USER_IPC_DEPTH, DataRaceReport,
    KasanBugKind, KasanConfig, KasanShadowCheck, KasanViolation, KmsanHook, KmsanViolation,
    MAX_USER_IPC_BYTES, SharedCrossChipTsan, SharedKmsan, TsanAccess, UserProcessChipNode,
    UserProcessSnapshot,
};
pub use sys_userops::{A64_KEY_CNTFRQ_EL0, encode_a64_sysreg_key};
pub use time::{
    ChipId, DEFAULT_QUANTUM_PS, DeterminismMode, DeviceId, EventId, EventKind, EventQueue,
    PICOSECONDS_PER_MS, PICOSECONDS_PER_NS, PICOSECONDS_PER_SECOND, PICOSECONDS_PER_US,
    ScheduledEvent, SimTime, TimeDomainSnapshot, VirtualTimeDomain,
};
pub use trust::{
    AccessKind, AccessPerms, BusFirewall, BusTxn, DEFAULT_MAX_AUDIT_ENTRIES, FirewallAction,
    FirewallAuditRecord, FirewallDeny, FirewallPolicy, FirewallRange, FirewallRule, InitiatorId,
    SecurityState, SharedFabricFirewall, security_dominates,
};
pub use world::{
    ChipSpec, ChipStatus, ClusterSpec, ClusterStatus, DmaLinkSpec, DmaLinkStatus, FirewallRuleSpec,
    GpioLinkSpec, GpioLinkStatus, IommuSpec, IpcChannelSpec, IpcChannelStatus, IrqLinkSpec,
    IrqLinkStatus, MAX_WORLD_SNAP_BYTES, MachineSpec, MachineStatus, NetEndpoint, NetLink,
    NetLinkProfile, NetLinkSpec, NetLinkStatus, NullModemEndpoint, NullModemLink, NullModemSpec,
    NullModemStatus, RouterPort, RouterSpec, RouterStatus, SharedRamSpec, SharedRamStatus,
    StaticRoute, SwitchSpec, SwitchStatus, UserNodeSpec, UserNodeStatus, VirtualRouter,
    WORLD_SNAP_MAGIC, WORLD_SNAP_VERSION, WorldDmaLink, WorldExit, WorldGpioLink, WorldIpcChannel,
    WorldIrqLink, WorldPrng, WorldRunReport, WorldRuntime, WorldSharedRamAttachment,
    WorldSharedRamLink, WorldSharedRamSpec, WorldSnapshot, WorldSpec, WorldStatus, WorldTtdSession,
};
#[cfg(not(target_arch = "wasm32"))]
pub use world::{MAX_PEER_FRAME_BYTES, PeerFrame, WorldPeerBridge};
pub use world_taint::{
    DEFAULT_MAX_TAINT_EVENTS, DmaTransferSpec, MAX_TAINT_PLANE_BYTES, SparseTaintPlane,
    TaintBoundaryKind, TaintTransferEvent, WorldGateTaintPolicy, WorldTaintTracker,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 3;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-system";

/// Direct internal workspace dependencies of `gndli-system`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_emu::CRATE_NAME,
    gndli_jit::CRATE_NAME,
];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_metadata_gndli_system() {
        assert_eq!(CRATE_NAME, "gndli-system");
        assert_eq!(LAYER, 3);
        assert!(!crate_version().is_empty());
        assert_eq!(DIRECT_DEPS.len(), 4);
        assert!(!gndli_core::CRATE_NAME.is_empty());
        assert!(!gndli_sleigh::CRATE_NAME.is_empty());
        assert!(!gndli_emu::CRATE_NAME.is_empty());
        assert!(!gndli_jit::CRATE_NAME.is_empty());
    }
}
