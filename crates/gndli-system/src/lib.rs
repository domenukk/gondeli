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
mod chip_overlay;
mod chip_snap;
mod chip_traps;
mod chip_traps_a64;
mod chip_traps_arm;
pub mod chip_ttd;
pub mod error;
pub mod fidelity;
pub mod firewall_ip;
pub mod firewall_loaders;
pub mod fpga;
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
pub mod net_bridge;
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
pub use chip::RiscvCsrHandler;
pub use chip_fw::LAZY_MMIO_OVERLAY_THRESHOLD;
pub use chip_overlay::UserOpOverlayScope;
pub use chip_snap::FastCoreSnapshot;
pub use chip_traps_a64::{A64_INSN_GENTER, A64_INSN_GEXIT, A64GenericTimerPending};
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
pub use mmu::aarch64_vmsa::{A64PermIndexLayout, A64Stage1PermIndirection, Stage1PermEntry};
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
pub use mmu::{
    DEFAULT_VMCS_REVISION_ID, EPT_ACCESSED, EPT_DIRTY, EPT_EXEC, EPT_IPAT, EPT_LARGE_PAGE,
    EPT_MEM_TYPE_MASK, EPT_MEM_TYPE_SHIFT, EPT_QUAL_EFF_EXEC, EPT_QUAL_EFF_READ,
    EPT_QUAL_EFF_WRITE, EPT_QUAL_EXEC, EPT_QUAL_FINAL_TRANSLATION, EPT_QUAL_GLA_VALID,
    EPT_QUAL_READ, EPT_QUAL_WRITE, EPT_READ, EPT_WRITE, EPTP_AD_ENABLE, EPTP_MEM_TYPE_MASK,
    EPTP_MEM_TYPE_UC, EPTP_MEM_TYPE_WB, EPTP_WALK_LEN_4, EPTP_WALK_LEN_SHIFT, EptTranslator,
    InveptType, InvvpidType, PIN_CTL_EXT_INTR_EXIT, PIN_CTL_NMI_EXIT, PROC_CTL_HLT_EXIT,
    PROC_CTL_INVLPG_EXIT, PROC_CTL_SECONDARY_CTLS, PROC2_CTL_ENABLE_EPT, PROC2_CTL_ENABLE_VPID,
    PROC2_CTL_UNRESTRICTED_GUEST, VMCS_EPTP, VMCS_EXCEPTION_BITMAP, VMCS_EXIT_INSN_LEN,
    VMCS_EXIT_QUALIFICATION, VMCS_EXIT_REASON, VMCS_GUEST_CR0, VMCS_GUEST_CR3, VMCS_GUEST_CR4,
    VMCS_GUEST_IA32_EFER, VMCS_GUEST_LINEAR_ADDRESS, VMCS_GUEST_PHYSICAL_ADDRESS,
    VMCS_GUEST_RFLAGS, VMCS_GUEST_RIP, VMCS_GUEST_RSP, VMCS_HOST_CR0, VMCS_HOST_CR3, VMCS_HOST_CR4,
    VMCS_HOST_IA32_EFER, VMCS_HOST_RIP, VMCS_HOST_RSP, VMCS_PIN_BASED_CTLS, VMCS_PRIMARY_PROC_CTLS,
    VMCS_REGION_SIZE, VMCS_SECONDARY_PROC_CTLS, VMCS_VM_ENTRY_CTLS, VMCS_VM_EXIT_CTLS,
    VMCS_VM_INSTRUCTION_ERROR, VMCS_VMCS_LINK_POINTER, VMCS_VPID,
    VMX_ERR_INVALID_INVEPT_INVVPID_OPERAND, VMX_ERR_NONE, VMX_ERR_UNSUPPORTED_VMCS_FIELD,
    VMX_ERR_VM_ENTRY_INVALID_CTRL, VMX_ERR_VMCLEAR_INVALID_ADDR, VMX_ERR_VMCLEAR_VMXON_PTR,
    VMX_ERR_VMLAUNCH_NON_CLEAR, VMX_ERR_VMPTRLD_BAD_REV, VMX_ERR_VMPTRLD_INVALID_ADDR,
    VMX_ERR_VMPTRLD_VMXON_PTR, VMX_ERR_VMRESUME_NON_LAUNCHED, VMX_ERR_VMWRITE_RO_FIELD,
    VMX_ERR_VMXON_IN_ROOT, VMX_EXIT_CPUID, VMX_EXIT_EPT_MISCONFIG, VMX_EXIT_EPT_VIOLATION,
    VMX_EXIT_EXCEPTION_NMI, VMX_EXIT_EXT_INTR, VMX_EXIT_HLT, VMX_EXIT_INVLPG, VMX_EXIT_VMCALL,
    Vmcs, VmcsLaunchState, VmxError, VmxExitInfo, VmxState,
};
#[cfg(not(target_arch = "wasm32"))]
pub use mttcg_runner::{
    MachineParallelReport, MttcgHostHooks, MttcgReport, MttcgTlbShootdownMask,
    MttcgTrapDisposition, MttcgTrapOutcome, ParallelMttcg, run_machine_chips_parallel,
};
#[cfg(not(target_arch = "wasm32"))]
pub use net_bridge::FileTapIo;
pub use net_bridge::{
    ETH_TYPE_ARP, ETH_TYPE_IPV4, HostNetBackend, IP_PROTO_ICMP, IP_PROTO_TCP, IP_PROTO_UDP,
    InMemoryTapIo, NatKey, SLIRP_DEFAULT_DNS_IP, SLIRP_DEFAULT_GATEWAY_IP,
    SLIRP_DEFAULT_GATEWAY_MAC, SLIRP_DEFAULT_GUEST_IP, SLIRP_DEFAULT_SUBNET_MASK, SlirpConfig,
    SlirpNatBridge, TCP_ACK, TCP_FIN, TCP_PSH, TCP_RST, TCP_SYN, TapFrameIo, TapNetBackend,
    TcpNatState, ipv4_checksum, pump_virtio_net, transport_checksum,
};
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
    DEFAULT_VSOCK_BUF_ALLOC, DEFAULT_VSOCK_GUEST_CID, LoopbackVsockBackend, LoopbackVsockService,
    MAX_VSOCK_PAYLOAD, Mem9pFs, NinePBackend, P9_AT_REMOVEDIR, P9_DEFAULT_MSIZE, P9_EACCES,
    P9_EBADF, P9_EEXIST, P9_EINVAL, P9_EIO, P9_EISDIR, P9_ELOOP, P9_ENOENT, P9_ENOSPC, P9_ENOTDIR,
    P9_ENOTEMPTY, P9_EOPNOTSUPP, P9_EROFS, P9_MAX_MSIZE, P9_O_CREAT, P9_O_RDONLY, P9_O_RDWR,
    P9_O_TRUNC, P9_O_WRONLY, P9_QTDIR, P9_QTFILE, P9_RLERROR, P9_TATTACH, P9_TCLUNK, P9_TCREATE,
    P9_TGETATTR, P9_TLCREATE, P9_TLOPEN, P9_TMKDIR, P9_TREAD, P9_TREADDIR, P9_TSTATFS,
    P9_TUNLINKAT, P9_TVERSION, P9_TWALK, P9_TWRITE, P9_VERSION_2000L, P9Attr, P9DirEntry, P9Qid,
    P9StatFs, TRB_TYPE_ADDRESS_DEVICE, TRB_TYPE_CMD_COMPLETION, TRB_TYPE_CONFIGURE_EP,
    TRB_TYPE_DATA_STAGE, TRB_TYPE_DISABLE_SLOT, TRB_TYPE_ENABLE_SLOT, TRB_TYPE_LINK,
    TRB_TYPE_NOOP_CMD, TRB_TYPE_NORMAL, TRB_TYPE_PORT_STATUS_CHANGE, TRB_TYPE_RESET_EP,
    TRB_TYPE_SET_TR_DEQ, TRB_TYPE_SETUP_STAGE, TRB_TYPE_STATUS_STAGE, TRB_TYPE_STOP_EP,
    TRB_TYPE_TRANSFER_EVENT, USB_DESC_CONFIG, USB_DESC_DEVICE, USB_DESC_STRING,
    USB_HID_REQ_GET_REPORT, USB_REQ_GET_CONFIGURATION, USB_REQ_GET_DESCRIPTOR, USB_REQ_GET_STATUS,
    USB_REQ_SET_ADDRESS, USB_REQ_SET_CONFIGURATION, UsbBulkPipeDevice, UsbDevice, UsbHidDevice,
    UsbHidKind, UsbSetupPacket, UsbSpeed, UsbStall, UsbXhci, VIRTIO_9P_F_MOUNT_TAG, VIRTIO_DEV_9P,
    VIRTIO_DEV_VSOCK, VIRTIO_ID_9P, VIRTIO_ID_VSOCK, VIRTIO_VSOCK_EVENT_LEN,
    VIRTIO_VSOCK_EVENT_TRANSPORT_RESET, VIRTIO_VSOCK_HDR_LEN, VIRTIO_VSOCK_OP_CREDIT_REQUEST,
    VIRTIO_VSOCK_OP_CREDIT_UPDATE, VIRTIO_VSOCK_OP_INVALID, VIRTIO_VSOCK_OP_REQUEST,
    VIRTIO_VSOCK_OP_RESPONSE, VIRTIO_VSOCK_OP_RST, VIRTIO_VSOCK_OP_RW, VIRTIO_VSOCK_OP_SHUTDOWN,
    VIRTIO_VSOCK_SHUTDOWN_RCV, VIRTIO_VSOCK_SHUTDOWN_SEND, VIRTIO_VSOCK_TYPE_STREAM,
    VSOCK_CID_HOST, VSOCK_CID_HYPERVISOR, VSOCK_CID_LOCAL, VSOCK_QUEUE_EVENT, VSOCK_QUEUE_RX,
    VSOCK_QUEUE_TX, Virtio9p, VirtioVsock, VirtioVsockHdr, VirtioVsockPacket, VsockConnKey,
    VsockConnState, VsockHostBackend, XHCI_CC_NO_SLOTS, XHCI_CC_SHORT_PACKET,
    XHCI_CC_SLOT_NOT_ENABLED, XHCI_CC_STALL_ERROR, XHCI_CC_SUCCESS, XHCI_CC_TRB_ERROR,
    XHCI_CMD_HCRST, XHCI_CMD_INTE, XHCI_CMD_RUN, XHCI_DB_BASE, XHCI_MMIO_SIZE, XHCI_OP_BASE,
    XHCI_PORTS_BASE, XHCI_PORTSC_CCS, XHCI_PORTSC_CSC, XHCI_PORTSC_PEC, XHCI_PORTSC_PED,
    XHCI_PORTSC_PP, XHCI_PORTSC_PR, XHCI_PORTSC_PRC, XHCI_PORTSC_SPEED_SHIFT, XHCI_RT_BASE,
    XHCI_STS_EINT, XHCI_STS_HCH, XhciTrb, p9_resp_type,
};
pub use periph::{
    GICR_CTLR_ENABLE_LPIS, GICV3_LPI_MIN_INTID, GITS_BASER_BASE, GITS_BASER_COUNT,
    GITS_BASER_TYPE_COLLECTION, GITS_BASER_TYPE_DEVICE, GITS_BASER_TYPE_SHIFT, GITS_BASER_VALID,
    GITS_CBASER, GITS_CREADR, GITS_CTLR, GITS_CTLR_ENABLED, GITS_CTLR_QUIESCENT, GITS_CWRITER,
    GITS_IIDR, GITS_PIDR2, GITS_SIZE, GITS_TRANSLATER, GITS_TYPER, GicV3Its, ITS_CMD_CLEAR,
    ITS_CMD_DISCARD, ITS_CMD_INT, ITS_CMD_INV, ITS_CMD_INVALL, ITS_CMD_MAPC, ITS_CMD_MAPD,
    ITS_CMD_MAPI, ITS_CMD_MAPTI, ITS_CMD_SIZE, ITS_CMD_SYNC, ItsCommand, ItsDeviceEntry,
    ItsIttEntry,
};
pub use periph::{
    GPIO_MMIO_SIZE, GpioController, GpioPinDir, GpioPinEvent, GpioTrigger, I2cBus, I2cDevice,
    I2cRegDevice, PCI_CAP_ID_MSI, PCI_ECAM_DEFAULT_SIZE, PCI_MSI_CTRL_64BIT, PCI_MSI_CTRL_ENABLE,
    PCI_STATUS_CAP_LIST, PciBar, PciBarKind, PciBarMapping, PciBdf, PciBus, PciDevice,
    PciDmaConfig, PciIrqEvent, PciMsiEvent, SpiBus, SpiDevice, SpiMemDevice, SpmiBus, SpmiDevice,
    SpmiRegDevice,
};
#[cfg(not(target_arch = "wasm32"))]
pub use periph::{HostDir9pFs, HostSocketVsockBackend, VsockForwardTarget};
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
    ChipFrameV4, MAX_SNAPSHOT_BYTES, MAX_TOTAL_RAM_BYTES, MEMUSNP_FLAG_DEFLATE,
    MEMUSNP_FLAG_QUIESCED, MEMUSNP_FLAG_STREAMING, MEMUSNP_MAGIC, MEMUSNP_VERSION, MemPageFrameV4,
    QuiesceCheck, QuiesceTicket, SmmuFrameV4, SnapshotCompression, SnapshotLimits,
    SnapshotStreamStats, SnapshotV4, load_machine_bytes, prepare_quiesce, save_machine_bytes,
    verify_quiesced,
};
#[cfg(not(target_arch = "wasm32"))]
pub use snapshot_v4::{load_machine_stream_file, save_machine_stream_file};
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
