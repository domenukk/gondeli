//! Standard clean-room MMIO peripherals (UARTs, timers, GICv3, NVIC, LAPIC, VirtIO MMIO v2,
//! shared SRAM, IPC mailbox).

#![forbid(unsafe_code)]

pub mod cortex_m;
pub mod gicv3;
pub mod gpio;
pub mod lapic;
pub mod mailbox;
pub mod nvic;
pub mod pc_legacy;
pub mod pci;
pub mod pl031;
pub mod plic;
pub mod serial_buses;
pub mod simplefb;
pub mod soc;
pub mod timer;
pub mod uart;
pub mod virtio;
mod virtio_devs;
pub mod virtio_gpu;
pub mod virtio_input;
pub mod virtio_net;

pub use cortex_m::SharedPeripheral;
pub use gicv3::{GICV3_MAX_IRQS, GICV3_SPURIOUS_IRQ, GicV3, GicV3Redist, IrqGroup};
pub use gpio::{GPIO_MMIO_SIZE, GpioController, GpioPinDir, GpioPinEvent, GpioTrigger};
pub use lapic::{
    IpiDeliveryMode, IpiShorthand, LAPIC_BASE, LAPIC_REG_CURRENT_COUNT, LAPIC_REG_DIVIDE_CONFIG,
    LAPIC_REG_EOI, LAPIC_REG_ICR_HI, LAPIC_REG_ICR_LO, LAPIC_REG_ID, LAPIC_REG_INITIAL_COUNT,
    LAPIC_REG_LVT_TIMER, LAPIC_REG_SVR, LAPIC_REG_TPR, LAPIC_REG_VERSION, LAPIC_SIZE, Lapic,
    LapicIpi,
};
pub use mailbox::{IpcMailbox, MailboxTraceEntry, SharedSram, ipc_mailbox_pair};
pub use nvic::{NVIC_MAX_IRQS, NVIC_SIZE, Nvic};
pub use pc_legacy::{
    COM1_PORT_BASE, IOAPIC_BASE, IOAPIC_NUM_REDIR, IOAPIC_REG_SEL, IOAPIC_REG_WIN, IOAPIC_SIZE,
    IoApic, IoPortRouter,
};
pub use pci::{
    PCI_ECAM_DEFAULT_SIZE, PciBar, PciBarKind, PciBarMapping, PciBdf, PciBus, PciDevice,
    PciDmaConfig, PciIrqEvent, PciMsiEvent,
};
pub use pl031::{PL031_SIZE, Pl031Rtc};
pub use plic::{PLIC_BASE, PLIC_NUM_CONTEXTS, PLIC_NUM_SOURCES, PLIC_SIZE, RiscvPlic};
pub use serial_buses::{
    I2cBus, I2cDevice, I2cRegDevice, SpiBus, SpiDevice, SpiMemDevice, SpmiBus, SpmiDevice,
    SpmiRegDevice,
};
pub use simplefb::{
    MAX_SIMPLEFB_BYTES, MAX_SIMPLEFB_DIM, SimpleFbConfig, SimpleFbFormat, SimpleFbLimits,
    read_simplefb_rgba, read_simplefb_rgba_with_format, read_simplefb_rgba_with_limits,
};
pub use soc::{
    CLK_REG_DIV_BASE, CLK_REG_ENABLE_HI, CLK_REG_ENABLE_LO, ClockGate, IrqRoute, IrqRouter,
    IrqSource, IrqTarget, MAX_IRQ_ROUTES, MAX_NVRAM_BYTES, MAX_SOC_DOMAINS, Nvram,
    RST_REG_ASSERT_HI, RST_REG_ASSERT_LO, RST_REG_CAUSE, RST_REG_COUNT, RST_REG_PULSE_HI,
    RST_REG_PULSE_LO, ResetController, SOC_CTRL_SIZE,
};
pub use timer::{ArmGenericTimer, CLINT_SIZE, RiscvClint, TIMER_SIZE};
pub use uart::{PL011_SIZE, Pl011Uart, UART16550_SIZE, Uart16550};
pub use virtio::{
    DEFAULT_VIRTIO_BLK_SECTORS, DEFAULT_VIRTIO_RNG_SEED, VIRTIO_BLK_S_IOERR, VIRTIO_BLK_S_OK,
    VIRTIO_BLK_S_UNSUPP, VIRTIO_BLK_SECTOR_SIZE, VIRTIO_BLK_T_FLUSH, VIRTIO_BLK_T_IN,
    VIRTIO_BLK_T_OUT, VIRTIO_DEV_BLK, VIRTIO_DEV_CONSOLE, VIRTIO_DEV_RNG, VIRTIO_F_VERSION_1,
    VIRTIO_IRQ_CONFIG_CHANGE, VIRTIO_IRQ_USED_RING, VIRTIO_MAX_CHAIN_BYTES, VIRTIO_MAX_DESC_CHAIN,
    VIRTIO_MAX_QUEUE_SIZE, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_SIZE, VIRTIO_MMIO_VENDOR_ID,
    VIRTIO_MMIO_VERSION, VRING_DESC_F_INDIRECT, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtQueue,
    VirtioBlk, VirtioConsole, VirtioDevice, VirtioMmio, VirtioRng, VirtqChain, VirtqDesc,
};
pub use virtio_gpu::{
    GpuCursorState, GpuRect, VIRTIO_DEV_GPU, VIRTIO_GPU_CMD_GET_CAPSET,
    VIRTIO_GPU_CMD_GET_CAPSET_INFO, VIRTIO_GPU_CMD_GET_DISPLAY_INFO, VIRTIO_GPU_CMD_GET_EDID,
    VIRTIO_GPU_CMD_MOVE_CURSOR, VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_2D, VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING,
    VIRTIO_GPU_CMD_RESOURCE_FLUSH, VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SET_SCANOUT,
    VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D, VIRTIO_GPU_CMD_UPDATE_CURSOR, VIRTIO_GPU_FLAG_FENCE,
    VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM, VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM,
    VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM, VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM,
    VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM,
    VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM, VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM,
    VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
    VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID,
    VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY, VIRTIO_GPU_RESP_ERR_UNSPEC, VIRTIO_GPU_RESP_ERR_UNSUPP,
    VIRTIO_GPU_RESP_OK_DISPLAY_INFO, VIRTIO_GPU_RESP_OK_NODATA, VirtioGpu, convert_pixel_to_rgba,
    is_supported_gpu_format,
};
pub use virtio_input::{
    ABS_X, ABS_Y, BTN_EXTRA, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_SIDE, EV_ABS, EV_KEY, EV_LED,
    EV_REL, EV_REP, EV_SYN, MAX_VIRTIO_INPUT_EVENTS, REL_HWHEEL, REL_WHEEL, REL_X, REL_Y,
    SYN_REPORT, VIRTIO_DEV_INPUT, VIRTIO_INPUT_CFG_ABS_INFO, VIRTIO_INPUT_CFG_EV_BITS,
    VIRTIO_INPUT_CFG_ID_DEVIDS, VIRTIO_INPUT_CFG_ID_NAME, VIRTIO_INPUT_CFG_ID_SERIAL,
    VIRTIO_INPUT_CFG_PROP_BITS, VIRTIO_INPUT_CFG_UNSET, VirtioInput, VirtioInputDevIds,
    VirtioInputEvent, VirtioInputKind,
};
pub use virtio_net::{
    DEFAULT_NET_MTU, DEFAULT_NET_QUEUE_DEPTH, DEFAULT_SWITCH_INFLIGHT_CAP,
    DEFAULT_SWITCH_TRACE_CAP, ETH_BROADCAST_MAC, InFlightFrame, MAX_ETH_FRAME_BYTES, NetPortId,
    SwitchPort, SwitchTraceEntry, VIRTIO_DEV_NET, VIRTIO_NET_F_MAC, VIRTIO_NET_F_STATUS,
    VIRTIO_NET_HDR_LEN, VIRTIO_NET_S_LINK_UP, VirtioNet, VirtualNetSwitch,
};
