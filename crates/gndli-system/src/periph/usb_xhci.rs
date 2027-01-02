// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room USB 3.x xHCI Host Controller (`UsbXhci`) and pluggable virtual [`UsbDevice`]s.
//!
//! Models xHCI capability, operational, runtime, interrupter, port (`PORTSC`), and doorbell
//! MMIO registers, Command/Transfer/Event TRB ring processing, and two `wasm32`-clean devices:
//! [`UsbHidDevice`] (keyboard/mouse) and [`UsbBulkPipeDevice`] (bulk IN/OUT passthrough).

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, VecDeque};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::mmu::PhysMem;
use crate::trust::BusTxn;

/// Standard xHCI MMIO aperture size (`64 KiB`).
pub const XHCI_MMIO_SIZE: u64 = 0x1_0000;
/// Operational register base offset (`CAPLENGTH = 0x20`).
pub const XHCI_OP_BASE: u64 = 0x0020;
/// Runtime register base offset (`RTSOFF = 0x1000`).
pub const XHCI_RT_BASE: u64 = 0x1000;
/// Doorbell array base offset (`DBOFF = 0x2000`).
pub const XHCI_DB_BASE: u64 = 0x2000;
/// Port register set base offset (`OP_BASE + 0x400 = 0x0420`).
pub const XHCI_PORTS_BASE: u64 = XHCI_OP_BASE + 0x0400;

/// Operational `USBCMD` bit 0: Run/Stop (`R/S`).
pub const XHCI_CMD_RUN: u32 = 1 << 0;
/// Operational `USBCMD` bit 1: Host Controller Reset (`HCRST`).
pub const XHCI_CMD_HCRST: u32 = 1 << 1;
/// Operational `USBCMD` bit 2: Interrupter Enable (`INTE`).
pub const XHCI_CMD_INTE: u32 = 1 << 2;
/// Operational `USBSTS` bit 0: Host Controller Halted (`HCH`).
pub const XHCI_STS_HCH: u32 = 1 << 0;
/// Operational `USBSTS` bit 3: Event Interrupt (`EINT`, RW1C).
pub const XHCI_STS_EINT: u32 = 1 << 3;

/// `PORTSC` bit 0: Current Connect Status (`CCS`).
pub const XHCI_PORTSC_CCS: u32 = 1 << 0;
/// `PORTSC` bit 1: Port Enabled/Disabled (`PED`).
pub const XHCI_PORTSC_PED: u32 = 1 << 1;
/// `PORTSC` bit 4: Port Reset (`PR`).
pub const XHCI_PORTSC_PR: u32 = 1 << 4;
/// `PORTSC` bit 9: Port Power (`PP`).
pub const XHCI_PORTSC_PP: u32 = 1 << 9;
/// `PORTSC` speed field shift (`bits 13:10`).
pub const XHCI_PORTSC_SPEED_SHIFT: u32 = 10;
/// `PORTSC` bit 17: Connect Status Change (`CSC`, RW1C).
pub const XHCI_PORTSC_CSC: u32 = 1 << 17;
/// `PORTSC` bit 18: Port Enabled/Disabled Change (`PEC`, RW1C).
pub const XHCI_PORTSC_PEC: u32 = 1 << 18;
/// `PORTSC` bit 21: Port Reset Change (`PRC`, RW1C).
pub const XHCI_PORTSC_PRC: u32 = 1 << 21;

/// TRB type: Normal transfer (`1`).
pub const TRB_TYPE_NORMAL: u8 = 1;
/// TRB type: Control Setup Stage (`2`).
pub const TRB_TYPE_SETUP_STAGE: u8 = 2;
/// TRB type: Control Data Stage (`3`).
pub const TRB_TYPE_DATA_STAGE: u8 = 3;
/// TRB type: Control Status Stage (`4`).
pub const TRB_TYPE_STATUS_STAGE: u8 = 4;
/// TRB type: Link (`6`).
pub const TRB_TYPE_LINK: u8 = 6;
/// TRB type: Enable Slot Command (`9`).
pub const TRB_TYPE_ENABLE_SLOT: u8 = 9;
/// TRB type: Disable Slot Command (`10`).
pub const TRB_TYPE_DISABLE_SLOT: u8 = 10;
/// TRB type: Address Device Command (`11`).
pub const TRB_TYPE_ADDRESS_DEVICE: u8 = 11;
/// TRB type: Configure Endpoint Command (`12`).
pub const TRB_TYPE_CONFIGURE_EP: u8 = 12;
/// TRB type: Reset Endpoint Command (`14`).
pub const TRB_TYPE_RESET_EP: u8 = 14;
/// TRB type: Stop Endpoint Command (`15`).
pub const TRB_TYPE_STOP_EP: u8 = 15;
/// TRB type: Set TR Dequeue Pointer Command (`16`).
pub const TRB_TYPE_SET_TR_DEQ: u8 = 16;
/// TRB type: No-Op Command (`23`).
pub const TRB_TYPE_NOOP_CMD: u8 = 23;
/// TRB type: Transfer Event (`32`).
pub const TRB_TYPE_TRANSFER_EVENT: u8 = 32;
/// TRB type: Command Completion Event (`33`).
pub const TRB_TYPE_CMD_COMPLETION: u8 = 33;
/// TRB type: Port Status Change Event (`34`).
pub const TRB_TYPE_PORT_STATUS_CHANGE: u8 = 34;

/// xHCI Completion Code: Success (`1`).
pub const XHCI_CC_SUCCESS: u8 = 1;
/// xHCI Completion Code: TRB Error (`5`).
pub const XHCI_CC_TRB_ERROR: u8 = 5;
/// xHCI Completion Code: Stall Error (`6`).
pub const XHCI_CC_STALL_ERROR: u8 = 6;
/// xHCI Completion Code: No Slots Available (`9`).
pub const XHCI_CC_NO_SLOTS: u8 = 9;
/// xHCI Completion Code: Slot Not Enabled (`11`).
pub const XHCI_CC_SLOT_NOT_ENABLED: u8 = 11;
/// xHCI Completion Code: Short Packet (`13`).
pub const XHCI_CC_SHORT_PACKET: u8 = 13;

/// USB standard request: `GET_STATUS` (`0x00`).
pub const USB_REQ_GET_STATUS: u8 = 0x00;
/// USB standard request: `SET_ADDRESS` (`0x05`).
pub const USB_REQ_SET_ADDRESS: u8 = 0x05;
/// USB standard request: `GET_DESCRIPTOR` (`0x06`).
pub const USB_REQ_GET_DESCRIPTOR: u8 = 0x06;
/// USB standard request: `GET_CONFIGURATION` (`0x08`).
pub const USB_REQ_GET_CONFIGURATION: u8 = 0x08;
/// USB standard request: `SET_CONFIGURATION` (`0x09`).
pub const USB_REQ_SET_CONFIGURATION: u8 = 0x09;
/// USB descriptor type: Device (`1`).
pub const USB_DESC_DEVICE: u8 = 1;
/// USB descriptor type: Configuration (`2`).
pub const USB_DESC_CONFIG: u8 = 2;
/// USB descriptor type: String (`3`).
pub const USB_DESC_STRING: u8 = 3;
/// USB HID class request: `GET_REPORT` (`0x01`).
pub const USB_HID_REQ_GET_REPORT: u8 = 0x01;

const DEFAULT_MAX_SLOTS: u8 = 16;
const DEFAULT_MAX_PORTS: u8 = 4;
const MAX_RING_STEPS: usize = 256;
const MAX_PENDING_DBS: usize = 256;
const MAX_BULK_QUEUE_BYTES: usize = 256 * 1024;
const MAX_HID_REPORTS: usize = 256;
const TRB_IOC: u32 = 1 << 5;
const TRB_TC: u32 = 1 << 1;
const TRB_DATA_DIR_IN: u32 = 1 << 16;

/// USB port speed encoding reported in `PORTSC[13:10]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UsbSpeed {
    /// Full-Speed (`12 Mbps`, ID `1`).
    Full = 1,
    /// Low-Speed (`1.5 Mbps`, ID `2`).
    Low = 2,
    /// High-Speed (`480 Mbps`, ID `3`).
    #[default]
    High = 3,
    /// SuperSpeed (`5 Gbps`, ID `4`).
    Super = 4,
}

/// Standard 8-byte USB Control Setup Packet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbSetupPacket {
    /// Request type bitmap (bit 7 = direction `1` IN / `0` OUT).
    pub bm_request_type: u8,
    /// Request opcode (`USB_REQ_*` or class request).
    pub b_request: u8,
    /// Request-specific value parameter.
    pub w_value: u16,
    /// Request-specific index parameter.
    pub w_index: u16,
    /// Data stage byte count.
    pub w_length: u16,
}

impl UsbSetupPacket {
    /// Encode into an 8-byte little-endian `u64` (as stored in a Setup Stage TRB `param`).
    #[must_use]
    pub const fn to_u64(self) -> u64 {
        (self.bm_request_type as u64)
            | ((self.b_request as u64) << 8)
            | ((self.w_value as u64) << 16)
            | ((self.w_index as u64) << 32)
            | ((self.w_length as u64) << 48)
    }
    /// Decode from an 8-byte little-endian `u64`.
    #[must_use]
    pub const fn from_u64(raw: u64) -> Self {
        Self {
            bm_request_type: raw as u8,
            b_request: (raw >> 8) as u8,
            w_value: (raw >> 16) as u16,
            w_index: (raw >> 32) as u16,
            w_length: (raw >> 48) as u16,
        }
    }
}

/// 16-byte xHCI Transfer Request Block (`TRB`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XhciTrb {
    /// Parameter qword (pointer or immediate setup packet).
    pub param: u64,
    /// Status dword (transfer length, interrupter target, or completion code).
    pub status: u32,
    /// Control dword (cycle bit, flags, TRB type, slot/endpoint IDs).
    pub control: u32,
}

impl XhciTrb {
    /// Encode this TRB into 16 little-endian bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.param.to_le_bytes());
        out[8..12].copy_from_slice(&self.status.to_le_bytes());
        out[12..16].copy_from_slice(&self.control.to_le_bytes());
        out
    }
    /// Decode 16 little-endian bytes into an [`XhciTrb`].
    #[must_use]
    pub fn from_bytes(raw: &[u8; 16]) -> Self {
        Self {
            param: u64::from_le_bytes(raw[0..8].try_into().unwrap_or([0; 8])),
            status: u32::from_le_bytes(raw[8..12].try_into().unwrap_or([0; 4])),
            control: u32::from_le_bytes(raw[12..16].try_into().unwrap_or([0; 4])),
        }
    }
    /// Return the 6-bit TRB type (`control[15:10]`).
    #[must_use]
    pub const fn trb_type(self) -> u8 {
        ((self.control >> 10) & 0x3f) as u8
    }
    /// Return the Cycle bit (`control[0]`).
    #[must_use]
    pub const fn cycle(self) -> bool {
        (self.control & 1) != 0
    }
}

/// Error returned when a [`UsbDevice`] stalls a control or data endpoint transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbStall;

/// Pluggable virtual USB device attachable to a root-hub port on [`UsbXhci`].
pub trait UsbDevice: core::fmt::Debug + Send + Sync + Any {
    /// Human-readable device name.
    fn name(&self) -> &str;
    /// Negotiated USB speed.
    fn speed(&self) -> UsbSpeed;
    /// Handle an EP0 control transfer, returning IN data bytes (if any) or [`UsbStall`].
    fn control_transfer(
        &mut self,
        setup: UsbSetupPacket,
        data_out: &[u8],
    ) -> Result<Vec<u8>, UsbStall>;
    /// Handle a non-control IN transfer on endpoint number `ep` (`1..=15`).
    fn data_in(&mut self, ep: u8, max_len: usize) -> Result<Vec<u8>, UsbStall>;
    /// Handle a non-control OUT transfer on endpoint number `ep` (`1..=15`).
    fn data_out(&mut self, ep: u8, data: &[u8]) -> Result<usize, UsbStall>;
    /// Reset device state upon port/controller reset.
    fn reset(&mut self);
    /// Upcast to `&dyn Any`.
    fn as_any(&self) -> &dyn Any;
    /// Upcast to `&mut dyn Any`.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Virtual USB HID device preset (`Keyboard` or `Mouse`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UsbHidKind {
    /// Boot-protocol USB HID keyboard (8-byte reports on EP1 IN).
    Keyboard,
    /// Boot-protocol USB HID mouse (4-byte reports on EP1 IN).
    Mouse,
}

/// Clean-room `wasm32`-clean virtual USB HID Keyboard / Mouse device.
// PUBLIC-SDK: Virtual USB HID keyboard/mouse device for UsbXhci.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbHidDevice {
    kind: UsbHidKind,
    address: u8,
    configuration: u8,
    reports: VecDeque<Vec<u8>>,
    last_report: Vec<u8>,
}

impl UsbHidDevice {
    /// Construct a virtual USB HID keyboard or mouse.
    #[must_use]
    pub fn new(kind: UsbHidKind) -> Self {
        let len = if kind == UsbHidKind::Keyboard { 8 } else { 4 };
        Self {
            kind,
            address: 0,
            configuration: 0,
            reports: VecDeque::new(),
            last_report: vec![0; len],
        }
    }
    /// Queue an 8-byte HID boot-keyboard report (`[mods, 0, k0..k5]`).
    pub fn push_key_report(&mut self, report: [u8; 8]) {
        if self.reports.len() < MAX_HID_REPORTS {
            self.reports.push_back(report.to_vec());
            self.last_report = report.to_vec();
        }
    }
    /// Queue a 4-byte HID boot-mouse report (`[buttons, dx, dy, wheel]`).
    pub fn push_mouse_report(&mut self, buttons: u8, dx: i8, dy: i8, wheel: i8) {
        let rep = vec![buttons, dx as u8, dy as u8, wheel as u8];
        if self.reports.len() < MAX_HID_REPORTS {
            self.reports.push_back(rep.clone());
            self.last_report = rep;
        }
    }
    /// Return the standard 18-byte USB Device Descriptor.
    #[must_use]
    pub const fn device_descriptor(&self) -> [u8; 18] {
        match self.kind {
            UsbHidKind::Keyboard => [18, 1, 0, 2, 0, 0, 0, 64, 0x4e, 0x47, 1, 0, 0, 1, 1, 2, 0, 1],
            UsbHidKind::Mouse => [18, 1, 0, 2, 0, 0, 0, 64, 0x4e, 0x47, 2, 0, 0, 1, 1, 2, 0, 1],
        }
    }
    /// Return the combined Configuration + Interface + HID + EP1-IN descriptor bundle.
    #[must_use]
    pub fn config_descriptor(&self) -> Vec<u8> {
        const KB: [u8; 34] = [
            9, 2, 34, 0, 1, 1, 0, 0xa0, 50, 9, 4, 0, 0, 1, 3, 1, 1, 0, 9, 0x21, 0x11, 1, 0, 1,
            0x22, 63, 0, 7, 5, 0x81, 3, 8, 0, 10,
        ];
        const MS: [u8; 34] = [
            9, 2, 34, 0, 1, 1, 0, 0xa0, 50, 9, 4, 0, 0, 1, 3, 1, 2, 0, 9, 0x21, 0x11, 1, 0, 1,
            0x22, 63, 0, 7, 5, 0x81, 3, 4, 0, 10,
        ];
        if self.kind == UsbHidKind::Keyboard {
            KB.to_vec()
        } else {
            MS.to_vec()
        }
    }
}

impl UsbDevice for UsbHidDevice {
    fn name(&self) -> &str {
        if self.kind == UsbHidKind::Keyboard {
            "usb-hid-keyboard"
        } else {
            "usb-hid-mouse"
        }
    }
    fn speed(&self) -> UsbSpeed {
        UsbSpeed::Full
    }
    fn control_transfer(&mut self, setup: UsbSetupPacket, _: &[u8]) -> Result<Vec<u8>, UsbStall> {
        if (setup.bm_request_type & 0x60) == 0x20 && setup.b_request == USB_HID_REQ_GET_REPORT {
            let mut out = self.last_report.clone();
            out.truncate(usize::from(setup.w_length));
            return Ok(out);
        }
        let (desc, cfg) = (self.device_descriptor(), self.config_descriptor());
        let name = if self.kind == UsbHidKind::Keyboard {
            "usb-hid-keyboard"
        } else {
            "usb-hid-mouse"
        };
        standard_control(
            setup,
            &desc,
            &cfg,
            name,
            &mut self.address,
            &mut self.configuration,
        )
    }
    fn data_in(&mut self, ep: u8, max_len: usize) -> Result<Vec<u8>, UsbStall> {
        if ep != 1 {
            return Err(UsbStall);
        }
        let mut rep = self
            .reports
            .pop_front()
            .unwrap_or_else(|| self.last_report.clone());
        rep.truncate(max_len);
        Ok(rep)
    }
    fn data_out(&mut self, _: u8, _: &[u8]) -> Result<usize, UsbStall> {
        Err(UsbStall)
    }
    fn reset(&mut self) {
        self.address = 0;
        self.configuration = 0;
        self.reports.clear();
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Clean-room `wasm32`-clean USB Bulk Passthrough Pipe device (EP1 IN + EP1 OUT).
// PUBLIC-SDK: Virtual USB bulk passthrough pipe device for UsbXhci.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbBulkPipeDevice {
    address: u8,
    configuration: u8,
    loopback: bool,
    host_to_guest: VecDeque<u8>,
    guest_to_host: Vec<u8>,
}

impl UsbBulkPipeDevice {
    /// Construct a new bulk passthrough pipe device (optional `loopback` echoes OUT -> IN).
    #[must_use]
    pub fn new(loopback: bool) -> Self {
        Self {
            loopback,
            ..Self::default()
        }
    }
    /// Toggle internal OUT -> IN loopback mode.
    pub const fn set_loopback(&mut self, loopback: bool) {
        self.loopback = loopback;
    }
    /// Push host bytes to be read by the guest on bulk EP1 IN.
    pub fn push_host_in(&mut self, data: &[u8]) {
        for &b in data {
            if self.host_to_guest.len() >= MAX_BULK_QUEUE_BYTES {
                break;
            }
            self.host_to_guest.push_back(b);
        }
    }
    /// Drain bytes transmitted by the guest on bulk EP1 OUT.
    pub fn drain_host_out(&mut self) -> Vec<u8> {
        core::mem::take(&mut self.guest_to_host)
    }
    /// Return the 18-byte USB Device Descriptor for this bulk passthrough device.
    #[must_use]
    pub const fn device_descriptor(&self) -> [u8; 18] {
        [
            18, 1, 0, 2, 0xff, 0, 0, 64, 0x4e, 0x47, 0x10, 0, 0, 1, 1, 2, 0, 1,
        ]
    }
    /// Return the Configuration + Interface + EP1-IN + EP1-OUT descriptor bundle.
    #[must_use]
    pub fn config_descriptor(&self) -> Vec<u8> {
        const CFG: [u8; 32] = [
            9, 2, 32, 0, 1, 1, 0, 0x80, 50, 9, 4, 0, 0, 2, 0xff, 0, 0, 0, 7, 5, 0x81, 2, 0, 2, 0,
            7, 5, 1, 2, 0, 2, 0,
        ];
        CFG.to_vec()
    }
}

impl UsbDevice for UsbBulkPipeDevice {
    fn name(&self) -> &str {
        "usb-bulk-pipe"
    }
    fn speed(&self) -> UsbSpeed {
        UsbSpeed::High
    }
    fn control_transfer(&mut self, setup: UsbSetupPacket, _: &[u8]) -> Result<Vec<u8>, UsbStall> {
        let (desc, cfg) = (self.device_descriptor(), self.config_descriptor());
        standard_control(
            setup,
            &desc,
            &cfg,
            "usb-bulk-pipe",
            &mut self.address,
            &mut self.configuration,
        )
    }
    fn data_in(&mut self, ep: u8, max_len: usize) -> Result<Vec<u8>, UsbStall> {
        if ep != 1 {
            return Err(UsbStall);
        }
        let n = max_len.min(self.host_to_guest.len());
        Ok(self.host_to_guest.drain(..n).collect())
    }
    fn data_out(&mut self, ep: u8, data: &[u8]) -> Result<usize, UsbStall> {
        if ep != 1 {
            return Err(UsbStall);
        }
        if self.guest_to_host.len().saturating_add(data.len()) <= MAX_BULK_QUEUE_BYTES {
            self.guest_to_host.extend_from_slice(data);
        }
        if self.loopback {
            self.push_host_in(data);
        }
        Ok(data.len())
    }
    fn reset(&mut self) {
        self.address = 0;
        self.configuration = 0;
        self.host_to_guest.clear();
        self.guest_to_host.clear();
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn standard_control(
    setup: UsbSetupPacket,
    dev_desc: &[u8; 18],
    cfg_desc: &[u8],
    name: &str,
    address: &mut u8,
    configuration: &mut u8,
) -> Result<Vec<u8>, UsbStall> {
    let max_len = usize::from(setup.w_length);
    match setup.b_request {
        USB_REQ_GET_STATUS => Ok(vec![0, 0][..max_len.min(2)].to_vec()),
        USB_REQ_SET_ADDRESS => {
            *address = (setup.w_value & 0x7f) as u8;
            Ok(Vec::new())
        }
        USB_REQ_GET_DESCRIPTOR => {
            let mut data = match (setup.w_value >> 8) as u8 {
                USB_DESC_DEVICE => dev_desc.to_vec(),
                USB_DESC_CONFIG => cfg_desc.to_vec(),
                USB_DESC_STRING => encode_usb_string(match (setup.w_value & 0xff) as u8 {
                    0 => "\u{0409}",
                    1 => "Gondeli",
                    _ => name,
                }),
                _ => return Err(UsbStall),
            };
            data.truncate(max_len);
            Ok(data)
        }
        USB_REQ_GET_CONFIGURATION => Ok(vec![*configuration][..max_len.min(1)].to_vec()),
        USB_REQ_SET_CONFIGURATION => {
            *configuration = (setup.w_value & 0xff) as u8;
            Ok(Vec::new())
        }
        _ => Err(UsbStall),
    }
}

fn encode_usb_string(s: &str) -> Vec<u8> {
    let units: Vec<u16> = s.encode_utf16().collect();
    let len = (2 + units.len() * 2).min(254);
    let mut out = Vec::with_capacity(len);
    out.push(len as u8);
    out.push(USB_DESC_STRING);
    for u in units.into_iter().take((len - 2) / 2) {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct EpRing {
    dequeue: u64,
    ccs: bool,
}

impl EpRing {
    const fn from_raw(raw: u64, mask: u64) -> Self {
        Self {
            dequeue: raw & !mask,
            ccs: (raw & 1) != 0,
        }
    }
}

const fn port_connected(speed: UsbSpeed) -> u32 {
    XHCI_PORTSC_PP | XHCI_PORTSC_CCS | XHCI_PORTSC_CSC | ((speed as u32) << XHCI_PORTSC_SPEED_SHIFT)
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct SlotState {
    port_id: u8,
    endpoints: BTreeMap<u8, EpRing>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct XhciRegs {
    usbcmd: u32,
    usbsts: u32,
    dnctrl: u32,
    crcr: u64,
    cmd_ring: EpRing,
    dcbaap: u64,
    config: u32,
    mfindex: u32,
    iman: u32,
    imod: u32,
    erstsz: u32,
    erstba: u64,
    erdp: u64,
    ev_index: u32,
    ev_pcs: bool,
    portsc: Vec<u32>,
    slots: BTreeMap<u8, SlotState>,
    pending_doorbells: VecDeque<(u8, u8)>,
    pending_port_events: VecDeque<u8>,
}

impl XhciRegs {
    fn new(max_ports: u8) -> Self {
        Self {
            usbcmd: 0,
            usbsts: XHCI_STS_HCH,
            dnctrl: 0,
            crcr: 0,
            cmd_ring: EpRing {
                dequeue: 0,
                ccs: true,
            },
            dcbaap: 0,
            config: 0,
            mfindex: 0,
            iman: 0,
            imod: 0,
            erstsz: 0,
            erstba: 0,
            erdp: 0,
            ev_index: 0,
            ev_pcs: true,
            portsc: vec![XHCI_PORTSC_PP; usize::from(max_ports)],
            slots: BTreeMap::new(),
            pending_doorbells: VecDeque::new(),
            pending_port_events: VecDeque::new(),
        }
    }
}

/// Clean-room USB 3.x xHCI Host Controller peripheral (`wasm32`-clean, `#![forbid(unsafe_code)]`).
// PUBLIC-SDK: Clean-room USB 3.x xHCI Host Controller peripheral for full-system guests.
#[derive(Debug)]
pub struct UsbXhci {
    name: String,
    irq_id: Option<u32>,
    max_slots: u8,
    max_ports: u8,
    r: XhciRegs,
    devices: BTreeMap<u8, Box<dyn UsbDevice>>,
}

impl UsbXhci {
    /// Create a new [`UsbXhci`] controller with 16 slots and 4 root-hub ports.
    #[must_use]
    pub fn new(name: impl Into<String>, irq_id: Option<u32>) -> Self {
        Self {
            name: name.into(),
            irq_id,
            max_slots: DEFAULT_MAX_SLOTS,
            max_ports: DEFAULT_MAX_PORTS,
            r: XhciRegs::new(DEFAULT_MAX_PORTS),
            devices: BTreeMap::new(),
        }
    }

    /// Attach `device` to 1-indexed root-hub port `port_id` (`1..=4`), raising `CCS`/`CSC`.
    pub fn attach_device(
        &mut self,
        port_id: u8,
        device: Box<dyn UsbDevice>,
    ) -> Result<(), BusError> {
        if port_id == 0 || port_id > self.max_ports {
            return Err(BusError::InvalidSize {
                size: u64::from(port_id),
            });
        }
        self.r.portsc[usize::from(port_id - 1)] = port_connected(device.speed());
        self.devices.insert(port_id, device);
        self.push_port_event(port_id);
        Ok(())
    }
    fn push_port_event(&mut self, port_id: u8) {
        if self.r.pending_port_events.len() < MAX_PENDING_DBS {
            self.r.pending_port_events.push_back(port_id);
        }
    }
    /// Downcast and mutably borrow the attached [`UsbDevice`] on 1-indexed `port_id`.
    pub fn device_mut<D: UsbDevice + 'static>(&mut self, port_id: u8) -> Option<&mut D> {
        self.devices.get_mut(&port_id)?.as_any_mut().downcast_mut()
    }
    /// Return `true` when doorbells or port-status events await [`Self::process_pending`].
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        !self.r.pending_doorbells.is_empty() || !self.r.pending_port_events.is_empty()
    }
    /// Process all queued port events, command-ring TRBs, and endpoint transfer-ring TRBs.
    pub fn process_pending(&mut self, mem: &mut dyn PhysMem) -> Result<usize, BusError> {
        let mut processed = 0usize;
        while let Some(port_id) = self.r.pending_port_events.pop_front() {
            let st = u32::from(XHCI_CC_SUCCESS) << 24;
            let ct = u32::from(TRB_TYPE_PORT_STATUS_CHANGE) << 10;
            self.emit_event(mem, u64::from(port_id) << 24, st, ct)?;
            processed += 1;
        }
        if (self.r.usbcmd & XHCI_CMD_RUN) == 0 {
            return Ok(processed);
        }
        while let Some((slot_id, target)) = self.r.pending_doorbells.pop_front() {
            processed += if slot_id == 0 {
                self.process_command_ring(mem)?
            } else {
                self.process_transfer_ring(slot_id, target, mem)?
            };
        }
        Ok(processed)
    }
    fn process_command_ring(&mut self, mem: &mut dyn PhysMem) -> Result<usize, BusError> {
        let mut count = 0usize;
        while count < MAX_RING_STEPS {
            let Some((trb_pa, trb)) = next_ring_trb(&mut self.r.cmd_ring, mem, &self.name)? else {
                break;
            };
            let (cc, slot_id) = self.exec_command(trb, mem)?;
            let ct = (u32::from(TRB_TYPE_CMD_COMPLETION) << 10) | (u32::from(slot_id) << 24);
            self.emit_event(mem, trb_pa, u32::from(cc) << 24, ct)?;
            count += 1;
        }
        Ok(count)
    }

    fn exec_command(&mut self, trb: XhciTrb, mem: &mut dyn PhysMem) -> Result<(u8, u8), BusError> {
        let slot_id = (trb.control >> 24) as u8;
        match trb.trb_type() {
            TRB_TYPE_ENABLE_SLOT => {
                let limit = ((self.r.config & 0xff) as u8).min(self.max_slots);
                for id in 1..=limit {
                    if let std::collections::btree_map::Entry::Vacant(e) = self.r.slots.entry(id) {
                        e.insert(SlotState::default());
                        return Ok((XHCI_CC_SUCCESS, id));
                    }
                }
                Ok((XHCI_CC_NO_SLOTS, 0))
            }
            TRB_TYPE_DISABLE_SLOT => {
                self.r.slots.remove(&slot_id);
                Ok((XHCI_CC_SUCCESS, slot_id))
            }
            TRB_TYPE_ADDRESS_DEVICE => {
                let Some(slot) = self.r.slots.get_mut(&slot_id) else {
                    return Ok((XHCI_CC_SLOT_NOT_ENABLED, slot_id));
                };
                let dw1 = u32::from_le_bytes(read_at(mem, trb.param, 0x24, &self.name)?);
                let deq = u64::from_le_bytes(read_at(mem, trb.param, 0x48, &self.name)?);
                let port_id = ((dw1 >> 16) & 0xff) as u8;
                slot.port_id = port_id;
                slot.endpoints.insert(1, EpRing::from_raw(deq, 0xf));
                if let Some(dev) = self.devices.get_mut(&port_id) {
                    let s = UsbSetupPacket {
                        b_request: USB_REQ_SET_ADDRESS,
                        w_value: u16::from(slot_id),
                        ..Default::default()
                    };
                    if dev.control_transfer(s, &[]).is_err() {
                        return Ok((XHCI_CC_STALL_ERROR, slot_id));
                    }
                }
                Ok((XHCI_CC_SUCCESS, slot_id))
            }
            TRB_TYPE_CONFIGURE_EP => {
                let Some(slot) = self.r.slots.get_mut(&slot_id) else {
                    return Ok((XHCI_CC_SLOT_NOT_ENABLED, slot_id));
                };
                let drop_f = u32::from_le_bytes(read_at(mem, trb.param, 0, &self.name)?);
                let add = u32::from_le_bytes(read_at(mem, trb.param, 4, &self.name)?);
                for dci in 2u8..32u8 {
                    if (drop_f & (1u32 << dci)) != 0 {
                        slot.endpoints.remove(&dci);
                    }
                    if (add & (1u32 << dci)) != 0 {
                        let off = 0x28 + u64::from(dci) * 0x20;
                        let deq = u64::from_le_bytes(read_at(mem, trb.param, off, &self.name)?);
                        slot.endpoints.insert(dci, EpRing::from_raw(deq, 0xf));
                    }
                }
                Ok((XHCI_CC_SUCCESS, slot_id))
            }
            TRB_TYPE_SET_TR_DEQ => {
                let dci = ((trb.control >> 16) & 0x1f) as u8;
                if let Some(slot) = self.r.slots.get_mut(&slot_id) {
                    slot.endpoints.insert(dci, EpRing::from_raw(trb.param, 0xf));
                    Ok((XHCI_CC_SUCCESS, slot_id))
                } else {
                    Ok((XHCI_CC_SLOT_NOT_ENABLED, slot_id))
                }
            }
            TRB_TYPE_RESET_EP | TRB_TYPE_STOP_EP | TRB_TYPE_NOOP_CMD => {
                Ok((XHCI_CC_SUCCESS, slot_id))
            }
            _ => Ok((XHCI_CC_TRB_ERROR, slot_id)),
        }
    }

    fn process_transfer_ring(
        &mut self,
        slot_id: u8,
        dci: u8,
        mem: &mut dyn PhysMem,
    ) -> Result<usize, BusError> {
        let Some((port_id, mut ring)) = self
            .r
            .slots
            .get(&slot_id)
            .and_then(|s| s.endpoints.get(&dci).cloned().map(|r| (s.port_id, r)))
        else {
            return Ok(0);
        };
        let (mut steps, mut count, mut setup, mut data_stage) = (0usize, 0usize, None, None);
        while steps < MAX_RING_STEPS {
            let Some((trb_pa, trb)) = next_ring_trb(&mut ring, mem, &self.name)? else {
                break;
            };
            steps += 1;
            match trb.trb_type() {
                TRB_TYPE_SETUP_STAGE => {
                    setup = Some(UsbSetupPacket::from_u64(trb.param));
                    data_stage = None;
                }
                TRB_TYPE_DATA_STAGE => {
                    let len = (trb.status & 0x1_ffff) as usize;
                    data_stage = Some((trb.param, len, (trb.control & TRB_DATA_DIR_IN) != 0));
                }
                TRB_TYPE_STATUS_STAGE => {
                    let (cc, rem) = match setup.take() {
                        Some(s) => self.exec_control(port_id, s, data_stage.take(), mem)?,
                        None => (XHCI_CC_TRB_ERROR, 0),
                    };
                    if (trb.control & TRB_IOC) != 0 || cc != XHCI_CC_SUCCESS {
                        self.emit_xfer_event(mem, trb_pa, slot_id, dci, cc, rem)?;
                    }
                    count += 1;
                }
                TRB_TYPE_NORMAL => {
                    let len = (trb.status & 0x1_ffff) as usize;
                    let (cc, rem) =
                        self.exec_normal(port_id, dci / 2, (dci & 1) == 1, trb.param, len, mem)?;
                    if (trb.control & TRB_IOC) != 0 || cc != XHCI_CC_SUCCESS {
                        self.emit_xfer_event(mem, trb_pa, slot_id, dci, cc, rem)?;
                    }
                    count += 1;
                }
                _ => {
                    self.emit_xfer_event(mem, trb_pa, slot_id, dci, XHCI_CC_TRB_ERROR, 0)?;
                    count += 1;
                }
            }
        }
        if let Some(slot) = self.r.slots.get_mut(&slot_id) {
            slot.endpoints.insert(dci, ring);
        }
        Ok(count)
    }

    fn exec_control(
        &mut self,
        port_id: u8,
        setup: UsbSetupPacket,
        data_stage: Option<(u64, usize, bool)>,
        mem: &mut dyn PhysMem,
    ) -> Result<(u8, u32), BusError> {
        let Some(dev) = self.devices.get_mut(&port_id) else {
            return Ok((XHCI_CC_STALL_ERROR, 0));
        };
        let out_bytes = if let Some((addr, len, false)) = data_stage {
            let mut buf = vec![0u8; len];
            mem.read_phys(addr, &mut buf)
                .map_err(|m| dev_err(&self.name, m))?;
            buf
        } else {
            Vec::new()
        };
        let Ok(in_bytes) = dev.control_transfer(setup, &out_bytes) else {
            return Ok((XHCI_CC_STALL_ERROR, 0));
        };
        if let Some((addr, len, true)) = data_stage {
            return write_in_data(mem, addr, len, &in_bytes, &self.name);
        }
        Ok((XHCI_CC_SUCCESS, 0))
    }
    fn exec_normal(
        &mut self,
        port_id: u8,
        ep: u8,
        is_in: bool,
        buf_pa: u64,
        len: usize,
        mem: &mut dyn PhysMem,
    ) -> Result<(u8, u32), BusError> {
        let Some(dev) = self.devices.get_mut(&port_id) else {
            return Ok((XHCI_CC_STALL_ERROR, len as u32));
        };
        if is_in {
            match dev.data_in(ep, len) {
                Ok(data) => write_in_data(mem, buf_pa, len, &data, &self.name),
                Err(UsbStall) => Ok((XHCI_CC_STALL_ERROR, len as u32)),
            }
        } else {
            let mut buf = vec![0u8; len];
            if len > 0 {
                mem.read_phys(buf_pa, &mut buf)
                    .map_err(|m| dev_err(&self.name, m))?;
            }
            match dev.data_out(ep, &buf) {
                Ok(n) => Ok((XHCI_CC_SUCCESS, len.saturating_sub(n) as u32)),
                Err(UsbStall) => Ok((XHCI_CC_STALL_ERROR, len as u32)),
            }
        }
    }

    fn emit_xfer_event(
        &mut self,
        mem: &mut dyn PhysMem,
        trb_pa: u64,
        slot_id: u8,
        dci: u8,
        cc: u8,
        rem: u32,
    ) -> Result<(), BusError> {
        let status = (u32::from(cc) << 24) | (rem & 0x00ff_ffff);
        let ctrl = (u32::from(TRB_TYPE_TRANSFER_EVENT) << 10)
            | (u32::from(dci & 0x1f) << 16)
            | (u32::from(slot_id) << 24);
        self.emit_event(mem, trb_pa, status, ctrl)
    }

    fn emit_event(
        &mut self,
        mem: &mut dyn PhysMem,
        param: u64,
        status: u32,
        control: u32,
    ) -> Result<(), BusError> {
        let erst = self.r.erstba & !0x3f;
        if self.r.erstsz == 0 || erst == 0 {
            return Ok(());
        }
        let seg_base = u64::from_le_bytes(read_at(mem, erst, 0, &self.name)?) & !0x3f;
        let seg_size = u32::from_le_bytes(read_at(mem, erst, 8, &self.name)?) & 0xffff;
        if seg_base == 0 || seg_size == 0 {
            return Ok(());
        }
        let trb = XhciTrb {
            param,
            status,
            control: (control & !1) | u32::from(self.r.ev_pcs),
        };
        let off = u64::from(self.r.ev_index % seg_size) * 16;
        let dst = seg_base.checked_add(off).ok_or(BusError::Overflow {
            addr: seg_base,
            size: off,
        })?;
        mem.write_phys(dst, &trb.to_bytes())
            .map_err(|m| dev_err(&self.name, m))?;
        self.r.ev_index += 1;
        if self.r.ev_index >= seg_size {
            self.r.ev_index = 0;
            self.r.ev_pcs = !self.r.ev_pcs;
        }
        self.r.usbsts |= XHCI_STS_EINT;
        self.r.iman |= 1;
        Ok(())
    }

    fn controller_reset(&mut self) {
        self.r = XhciRegs::new(self.max_ports);
        for (&port_id, dev) in &mut self.devices {
            dev.reset();
            self.r.portsc[usize::from(port_id - 1)] = port_connected(dev.speed());
        }
    }
}

impl Peripheral for UsbXhci {
    fn name(&self) -> &str {
        &self.name
    }
    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }
    fn size(&self) -> u64 {
        XHCI_MMIO_SIZE
    }
    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let pe = XHCI_PORTS_BASE + u64::from(self.max_ports) * 0x10;
        let v: u64 = match offset {
            0x0000 => (0x0100u64 << 16) | XHCI_OP_BASE,
            0x0004 => u64::from(self.max_slots) | (1u64 << 8) | (u64::from(self.max_ports) << 24),
            0x0008 => 1u64 << 4,
            0x0010 | 0x0028 => 1,
            0x0014 => XHCI_DB_BASE,
            0x0018 => XHCI_RT_BASE,
            0x0020 => u64::from(self.r.usbcmd),
            0x0024 => u64::from(self.r.usbsts),
            0x0034 => u64::from(self.r.dnctrl),
            0x0038 => {
                u64::from((self.r.usbcmd & XHCI_CMD_RUN) != 0 && self.r.cmd_ring.dequeue != 0) << 3
            }
            0x0050 | 0x0054 => self.r.dcbaap >> ((offset - 0x0050) * 8),
            0x0058 => u64::from(self.r.config),
            o if (XHCI_PORTS_BASE..pe).contains(&o) && ((o - XHCI_PORTS_BASE) & 0xf) == 0 => {
                u64::from(self.r.portsc[((o - XHCI_PORTS_BASE) / 0x10) as usize])
            }
            0x1000 => u64::from(self.r.mfindex),
            0x1020 => u64::from(self.r.iman),
            0x1024 => u64::from(self.r.imod),
            0x1028 => u64::from(self.r.erstsz),
            0x1030 | 0x1034 => self.r.erstba >> ((offset - 0x1030) * 8),
            0x1038 | 0x103c => self.r.erdp >> ((offset - 0x1038) * 8),
            _ => 0,
        };
        let raw = v.to_le_bytes();
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = raw.get(i).copied().unwrap_or(0);
        }
        Ok(())
    }
    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let val = read_le_u32(data);
        let ports_end = XHCI_PORTS_BASE + u64::from(self.max_ports) * 0x10;
        let db_end = XHCI_DB_BASE + (u64::from(self.max_slots) + 1) * 4;
        match offset {
            0x0020 => {
                if (val & XHCI_CMD_HCRST) != 0 {
                    self.controller_reset();
                    return Ok(());
                }
                self.r.usbcmd = val & !XHCI_CMD_HCRST;
                if (self.r.usbcmd & XHCI_CMD_RUN) != 0 {
                    self.r.usbsts &= !XHCI_STS_HCH;
                } else {
                    self.r.usbsts |= XHCI_STS_HCH;
                }
            }
            0x0024 => self.r.usbsts &= !(val & XHCI_STS_EINT),
            0x0034 => self.r.dnctrl = val,
            0x0038 | 0x003c => {
                merge_le_u64(&mut self.r.crcr, offset - 0x0038, data);
                self.r.cmd_ring = EpRing::from_raw(self.r.crcr, 0x3f);
            }
            0x0050 | 0x0054 => merge_le_u64(&mut self.r.dcbaap, offset - 0x0050, data),
            0x0058 => self.r.config = val & 0xff,
            o if (XHCI_PORTS_BASE..ports_end).contains(&o)
                && ((o - XHCI_PORTS_BASE) & 0xf) == 0 =>
            {
                let idx = ((o - XHCI_PORTS_BASE) / 0x10) as usize;
                self.r.portsc[idx] &=
                    !(val & (XHCI_PORTSC_CSC | XHCI_PORTSC_PEC | XHCI_PORTSC_PRC));
                if (val & XHCI_PORTSC_PR) != 0 && (self.r.portsc[idx] & XHCI_PORTSC_CCS) != 0 {
                    let port_id = (idx + 1) as u8;
                    if let Some(dev) = self.devices.get_mut(&port_id) {
                        dev.reset();
                    }
                    self.r.portsc[idx] =
                        (self.r.portsc[idx] & !XHCI_PORTSC_PR) | XHCI_PORTSC_PED | XHCI_PORTSC_PRC;
                    self.push_port_event(port_id);
                }
            }
            0x1020 => self.r.iman = (self.r.iman & !(val & 1) & 1) | (val & 2),
            0x1024 => self.r.imod = val,
            0x1028 => self.r.erstsz = val & 0xffff,
            0x1030 | 0x1034 => merge_le_u64(&mut self.r.erstba, offset - 0x1030, data),
            0x1038 | 0x103c => {
                merge_le_u64(&mut self.r.erdp, offset - 0x1038, data);
                if offset == 0x1038 && (val & (1 << 3)) != 0 {
                    self.r.erdp &= !(1 << 3);
                }
            }
            o if (XHCI_DB_BASE..db_end).contains(&o)
                && self.r.pending_doorbells.len() < MAX_PENDING_DBS =>
            {
                let pair = (((o - XHCI_DB_BASE) / 4) as u8, (val & 0xff) as u8);
                self.r.pending_doorbells.push_back(pair);
            }
            _ => {}
        }
        Ok(())
    }
    fn pending_irq(&self) -> Option<u32> {
        let on = (self.r.usbcmd & XHCI_CMD_INTE) != 0
            && (self.r.iman & 0b11) == 0b11
            && (self.r.usbsts & XHCI_STS_EINT) != 0;
        if on { self.irq_id } else { None }
    }
    fn reset(&mut self) -> Result<(), BusError> {
        self.controller_reset();
        Ok(())
    }
    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(&self.r).map_err(|e| snap_err(&self.name, e.to_string()))
    }
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (regs, trailing): (XhciRegs, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| snap_err(&self.name, e.to_string()))?;
        if !trailing.is_empty()
            || regs.portsc.len() != usize::from(self.max_ports)
            || regs.slots.len() > usize::from(self.max_slots)
            || regs.pending_doorbells.len() > MAX_PENDING_DBS
            || regs.pending_port_events.len() > MAX_PENDING_DBS
        {
            return Err(snap_err(&self.name, "invalid UsbXhci snapshot"));
        }
        self.r = regs;
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn next_ring_trb(
    ring: &mut EpRing,
    mem: &mut dyn PhysMem,
    name: &str,
) -> Result<Option<(u64, XhciTrb)>, BusError> {
    for _ in 0..4 {
        if ring.dequeue == 0 {
            return Ok(None);
        }
        let pa = ring.dequeue;
        let mut raw = [0u8; 16];
        mem.read_phys(pa, &mut raw).map_err(|m| dev_err(name, m))?;
        let trb = XhciTrb::from_bytes(&raw);
        if trb.cycle() != ring.ccs {
            return Ok(None);
        }
        if trb.trb_type() == TRB_TYPE_LINK {
            ring.dequeue = trb.param & !0xf;
            if (trb.control & TRB_TC) != 0 {
                ring.ccs = !ring.ccs;
            }
            continue;
        }
        ring.dequeue = ring.dequeue.wrapping_add(16);
        return Ok(Some((pa, trb)));
    }
    Ok(None)
}
fn write_in_data(
    mem: &mut dyn PhysMem,
    addr: u64,
    len: usize,
    data: &[u8],
    name: &str,
) -> Result<(u8, u32), BusError> {
    let n = data.len().min(len);
    if n > 0 {
        mem.write_phys(addr, &data[..n])
            .map_err(|m| dev_err(name, m))?;
    }
    let rem = (len - n) as u32;
    Ok((
        if rem > 0 {
            XHCI_CC_SHORT_PACKET
        } else {
            XHCI_CC_SUCCESS
        },
        rem,
    ))
}
fn snap_err(name: &str, msg: impl Into<String>) -> BusError {
    BusError::SnapshotCorrupt {
        component: name.to_string(),
        msg: msg.into(),
    }
}
fn dev_err(name: &str, msg: String) -> BusError {
    BusError::DeviceFault {
        component: name.to_string(),
        msg,
    }
}
fn read_at<const N: usize>(
    mem: &mut dyn PhysMem,
    base: u64,
    off: u64,
    name: &str,
) -> Result<[u8; N], BusError> {
    let pa = base.checked_add(off).ok_or(BusError::Overflow {
        addr: base,
        size: off,
    })?;
    let mut raw = [0u8; N];
    mem.read_phys(pa, &mut raw).map_err(|m| dev_err(name, m))?;
    Ok(raw)
}
fn read_le_u32(data: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    let n = data.len().min(4);
    raw[..n].copy_from_slice(&data[..n]);
    u32::from_le_bytes(raw)
}
fn merge_le_u64(target: &mut u64, byte_off: u64, data: &[u8]) {
    let mut raw = target.to_le_bytes();
    for (i, &b) in data.iter().enumerate() {
        if let Some(slot) = raw.get_mut((byte_off as usize).saturating_add(i)) {
            *slot = b;
        }
    }
    *target = u64::from_le_bytes(raw);
}
