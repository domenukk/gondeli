//! Clean-room VirtIO 1.x input device ([`VirtioInput`]) with keyboard, pointer, and tablet presets.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic, and bounded on both
//! host-to-guest `eventq` (queue 0) and guest-to-host `statusq` (queue 1).

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::mmu::PhysMem;
use crate::periph::virtio::{VIRTIO_F_VERSION_1, VirtioDevice, VirtioMmio, VirtqChain};

/// VirtIO device ID for input devices (`virtio-input`).
pub const VIRTIO_DEV_INPUT: u32 = 18;

/// Maximum buffered host-to-guest input events retained in [`VirtioInput`].
pub const MAX_VIRTIO_INPUT_EVENTS: usize = 1024;

/// Maximum buffered guest-to-host status events retained in [`VirtioInput`].
const MAX_STATUS_EVENTS: usize = 256;

/// Maximum tablet axis span (inclusive coordinate `0..=MAX_TABLET_DIM - 1`).
const MAX_TABLET_DIM: u32 = 65_536;

/// Maximum length of a `virtio_input_config` payload union in bytes.
const CONFIG_DATA_LEN: usize = 128;

/// `virtio_input_config.select`: unset / empty.
pub const VIRTIO_INPUT_CFG_UNSET: u8 = 0x00;
/// `virtio_input_config.select`: UTF-8 device name string.
pub const VIRTIO_INPUT_CFG_ID_NAME: u8 = 0x01;
/// `virtio_input_config.select`: UTF-8 device serial string.
pub const VIRTIO_INPUT_CFG_ID_SERIAL: u8 = 0x02;
/// `virtio_input_config.select`: bus/vendor/product/version identifiers (`8` bytes LE).
pub const VIRTIO_INPUT_CFG_ID_DEVIDS: u8 = 0x03;
/// `virtio_input_config.select`: `INPUT_PROP_*` capability bitmap.
pub const VIRTIO_INPUT_CFG_PROP_BITS: u8 = 0x10;
/// `virtio_input_config.select`: supported event codes bitmap for event type `subsel`.
pub const VIRTIO_INPUT_CFG_EV_BITS: u8 = 0x11;
/// `virtio_input_config.select`: absolute axis range metadata for `ABS_*` `subsel`.
pub const VIRTIO_INPUT_CFG_ABS_INFO: u8 = 0x12;

/// Linux input event type: synchronization marker.
pub const EV_SYN: u16 = 0x00;
/// Linux input event type: key or button state change.
pub const EV_KEY: u16 = 0x01;
/// Linux input event type: relative axis delta.
pub const EV_REL: u16 = 0x02;
/// Linux input event type: absolute axis coordinate.
pub const EV_ABS: u16 = 0x03;
/// Linux input event type: LED state.
pub const EV_LED: u16 = 0x11;
/// Linux input event type: autorepeat parameter.
pub const EV_REP: u16 = 0x14;

/// Synchronization code separating input event packets.
pub const SYN_REPORT: u16 = 0x00;
/// Relative X axis code.
pub const REL_X: u16 = 0x00;
/// Relative Y axis code.
pub const REL_Y: u16 = 0x01;
/// Relative horizontal scroll wheel code.
pub const REL_HWHEEL: u16 = 0x06;
/// Relative vertical scroll wheel code.
pub const REL_WHEEL: u16 = 0x08;
/// Absolute X axis code.
pub const ABS_X: u16 = 0x00;
/// Absolute Y axis code.
pub const ABS_Y: u16 = 0x01;

/// Primary (left) mouse button code.
pub const BTN_LEFT: u16 = 0x110;
/// Secondary (right) mouse button code.
pub const BTN_RIGHT: u16 = 0x111;
/// Middle mouse button code.
pub const BTN_MIDDLE: u16 = 0x112;
/// Side mouse button code.
pub const BTN_SIDE: u16 = 0x113;
/// Extra mouse button code.
pub const BTN_EXTRA: u16 = 0x114;

const INPUT_PROP_POINTER_BIT: u8 = 1 << 0;
const INPUT_PROP_DIRECT_BIT: u8 = 1 << 1;
const BUS_VIRTUAL: u16 = 0x0006;
const VENDOR_GNDL: u16 = 0x474e;

/// Single 8-byte wire-format `virtio_input_event` (`type_`, `code`, `value`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioInputEvent {
    /// Event type (`EV_*`).
    pub type_: u16,
    /// Event code (`KEY_*`, `BTN_*`, `REL_*`, `ABS_*`, `SYN_*`).
    pub code: u16,
    /// Signed event value (`0` release, `1` press, `2` repeat, or axis delta/position).
    pub value: i32,
}

impl VirtioInputEvent {
    /// Construct a new input event.
    #[must_use]
    pub const fn new(type_: u16, code: u16, value: i32) -> Self {
        Self { type_, code, value }
    }

    /// Encode this event into its 8-byte little-endian VirtIO wire representation.
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        let t = self.type_.to_le_bytes();
        let c = self.code.to_le_bytes();
        let v = self.value.to_le_bytes();
        [t[0], t[1], c[0], c[1], v[0], v[1], v[2], v[3]]
    }

    /// Decode an 8-byte little-endian VirtIO wire event.
    #[must_use]
    pub const fn from_le_bytes(raw: [u8; 8]) -> Self {
        Self {
            type_: u16::from_le_bytes([raw[0], raw[1]]),
            code: u16::from_le_bytes([raw[2], raw[3]]),
            value: i32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        }
    }
}

/// Hardware identification tuple returned for [`VIRTIO_INPUT_CFG_ID_DEVIDS`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioInputDevIds {
    /// Input bus type (`0x0006` = `BUS_VIRTUAL`).
    pub bustype: u16,
    /// Vendor identifier.
    pub vendor: u16,
    /// Product identifier.
    pub product: u16,
    /// Firmware/device version.
    pub version: u16,
}

/// Preset personality exposed by a [`VirtioInput`] device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VirtioInputKind {
    /// Standard keyboard (`EV_KEY`, `EV_LED`, `EV_REP`).
    Keyboard,
    /// Relative pointing device (`EV_KEY` buttons, `EV_REL` X/Y/wheel).
    Pointer,
    /// Absolute pointing tablet (`EV_KEY` buttons, `EV_ABS` X/Y, `EV_REL` wheel).
    Tablet,
}

/// Clean-room VirtIO 1.x input device backend (`VIRTIO_DEV_INPUT = 18`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioInput {
    kind: VirtioInputKind,
    device_name: String,
    serial: String,
    devids: VirtioInputDevIds,
    abs_x_max: u32,
    abs_y_max: u32,
    select: u8,
    subsel: u8,
    event_queue: VecDeque<VirtioInputEvent>,
    dropped_events: u64,
    status_events: VecDeque<VirtioInputEvent>,
}

impl VirtioInput {
    /// Construct a VirtIO keyboard preset supporting standard `KEY_*` codes (`1..=248`).
    #[must_use]
    pub fn keyboard() -> Self {
        Self {
            kind: VirtioInputKind::Keyboard,
            device_name: "Gondeli VirtIO Keyboard".to_string(),
            serial: "gndli-kbd-0".to_string(),
            devids: VirtioInputDevIds {
                bustype: BUS_VIRTUAL,
                vendor: VENDOR_GNDL,
                product: 0x0001,
                version: 1,
            },
            abs_x_max: 0,
            abs_y_max: 0,
            select: 0,
            subsel: 0,
            event_queue: VecDeque::new(),
            dropped_events: 0,
            status_events: VecDeque::new(),
        }
    }

    /// Construct a relative VirtIO pointer (mouse) preset.
    #[must_use]
    pub fn pointer() -> Self {
        Self {
            kind: VirtioInputKind::Pointer,
            device_name: "Gondeli VirtIO Pointer".to_string(),
            serial: "gndli-ptr-0".to_string(),
            devids: VirtioInputDevIds {
                bustype: BUS_VIRTUAL,
                vendor: VENDOR_GNDL,
                product: 0x0002,
                version: 1,
            },
            abs_x_max: 0,
            abs_y_max: 0,
            select: 0,
            subsel: 0,
            event_queue: VecDeque::new(),
            dropped_events: 0,
            status_events: VecDeque::new(),
        }
    }

    /// Construct an absolute VirtIO tablet preset with inclusive ranges `0..width` and `0..height`
    /// (each dimension clamped to `1..=65536`).
    #[must_use]
    pub fn tablet(width: u32, height: u32) -> Self {
        let w = width.clamp(1, MAX_TABLET_DIM);
        let h = height.clamp(1, MAX_TABLET_DIM);
        Self {
            kind: VirtioInputKind::Tablet,
            device_name: "Gondeli VirtIO Tablet".to_string(),
            serial: "gndli-tablet-0".to_string(),
            devids: VirtioInputDevIds {
                bustype: BUS_VIRTUAL,
                vendor: VENDOR_GNDL,
                product: 0x0003,
                version: 1,
            },
            abs_x_max: w - 1,
            abs_y_max: h - 1,
            select: 0,
            subsel: 0,
            event_queue: VecDeque::new(),
            dropped_events: 0,
            status_events: VecDeque::new(),
        }
    }

    /// Return the device preset kind.
    #[must_use]
    pub const fn kind(&self) -> VirtioInputKind {
        self.kind
    }

    /// Return the default MMIO peripheral name for this preset.
    #[must_use]
    pub const fn default_name(&self) -> &'static str {
        match self.kind {
            VirtioInputKind::Keyboard => "virtio-kbd",
            VirtioInputKind::Pointer => "virtio-ptr",
            VirtioInputKind::Tablet => "virtio-tablet",
        }
    }

    /// Return configured tablet width in coordinate units (`0` for non-tablet presets).
    #[must_use]
    pub const fn abs_width(&self) -> u32 {
        match self.kind {
            VirtioInputKind::Tablet => self.abs_x_max.saturating_add(1),
            VirtioInputKind::Keyboard | VirtioInputKind::Pointer => 0,
        }
    }

    /// Return configured tablet height in coordinate units (`0` for non-tablet presets).
    #[must_use]
    pub const fn abs_height(&self) -> u32 {
        match self.kind {
            VirtioInputKind::Tablet => self.abs_y_max.saturating_add(1),
            VirtioInputKind::Keyboard | VirtioInputKind::Pointer => 0,
        }
    }

    /// Enqueue a single raw event without appending `SYN_REPORT`.
    ///
    /// Returns `false` and increments [`Self::dropped_events`] if the queue is at capacity.
    pub fn push_event(&mut self, kind: u16, code: u16, value: i32) -> bool {
        if self.event_queue.len() >= MAX_VIRTIO_INPUT_EVENTS {
            self.dropped_events = self.dropped_events.saturating_add(1);
            return false;
        }
        self.event_queue
            .push_back(VirtioInputEvent::new(kind, code, value));
        true
    }

    fn push_packet(&mut self, events: &[VirtioInputEvent]) {
        if events.is_empty() {
            return;
        }
        if self.event_queue.len().saturating_add(events.len()) > MAX_VIRTIO_INPUT_EVENTS {
            self.dropped_events = self.dropped_events.saturating_add(events.len() as u64);
            return;
        }
        for &ev in events {
            self.event_queue.push_back(ev);
        }
    }

    /// Enqueue a key event (`EV_KEY`) followed atomically by `SYN_REPORT`.
    pub fn push_key(&mut self, code: u16, value: i32) {
        self.push_packet(&[
            VirtioInputEvent::new(EV_KEY, code, value),
            VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0),
        ]);
    }

    /// Enqueue non-zero relative motion/wheel deltas (`EV_REL`) followed atomically by `SYN_REPORT`.
    pub fn push_rel(&mut self, dx: i32, dy: i32, wheel: i32) {
        let mut buf = [VirtioInputEvent::default(); 4];
        let mut len = 0usize;
        if dx != 0 {
            buf[len] = VirtioInputEvent::new(EV_REL, REL_X, dx);
            len += 1;
        }
        if dy != 0 {
            buf[len] = VirtioInputEvent::new(EV_REL, REL_Y, dy);
            len += 1;
        }
        if wheel != 0 {
            buf[len] = VirtioInputEvent::new(EV_REL, REL_WHEEL, wheel);
            len += 1;
        }
        if len == 0 {
            return;
        }
        buf[len] = VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0);
        len += 1;
        self.push_packet(&buf[..len]);
    }

    /// Enqueue an absolute coordinate update (`ABS_X`, `ABS_Y`) clamped to configured tablet bounds,
    /// followed atomically by `SYN_REPORT`.
    pub fn push_abs(&mut self, x: i32, y: i32) {
        let (cx, cy) = match self.kind {
            VirtioInputKind::Tablet => (
                x.clamp(0, self.abs_x_max as i32),
                y.clamp(0, self.abs_y_max as i32),
            ),
            VirtioInputKind::Keyboard | VirtioInputKind::Pointer => (x.max(0), y.max(0)),
        };
        self.push_packet(&[
            VirtioInputEvent::new(EV_ABS, ABS_X, cx),
            VirtioInputEvent::new(EV_ABS, ABS_Y, cy),
            VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0),
        ]);
    }

    /// Enqueue a button press or release (`EV_KEY`) followed atomically by `SYN_REPORT`.
    pub fn push_button(&mut self, code: u16, pressed: bool) {
        self.push_key(code, i32::from(pressed));
    }

    /// Return the number of queued host-to-guest events awaiting delivery.
    #[must_use]
    pub fn pending_events(&self) -> usize {
        self.event_queue.len()
    }

    /// Return `true` when at least one host-to-guest event is queued.
    #[must_use]
    pub fn has_pending_events(&self) -> bool {
        !self.event_queue.is_empty()
    }

    /// Return the total number of host-to-guest events dropped due to a full queue.
    #[must_use]
    pub const fn dropped_events(&self) -> u64 {
        self.dropped_events
    }

    /// Drain and return any status events written by the guest on `statusq` (queue 1).
    pub fn drain_status_events(&mut self) -> Vec<VirtioInputEvent> {
        self.status_events.drain(..).collect()
    }

    /// Deliver queued events from `mmio`'s `eventq` (queue 0) into posted guest descriptors,
    /// raising the transport's used-ring IRQ bit whenever at least one event is delivered.
    pub fn flush_into_virtq(
        mmio: &mut VirtioMmio,
        mem: &mut dyn PhysMem,
    ) -> Result<usize, BusError> {
        mmio.process_queue(0, mem)
    }

    fn compute_config_payload(&self) -> ConfigPayload {
        let mut data = [0u8; CONFIG_DATA_LEN];
        let size = match self.select {
            VIRTIO_INPUT_CFG_ID_NAME if self.subsel == 0 => {
                copy_clamped(&mut data, self.device_name.as_bytes())
            }
            VIRTIO_INPUT_CFG_ID_SERIAL if self.subsel == 0 => {
                copy_clamped(&mut data, self.serial.as_bytes())
            }
            VIRTIO_INPUT_CFG_ID_DEVIDS if self.subsel == 0 => {
                data[0..2].copy_from_slice(&self.devids.bustype.to_le_bytes());
                data[2..4].copy_from_slice(&self.devids.vendor.to_le_bytes());
                data[4..6].copy_from_slice(&self.devids.product.to_le_bytes());
                data[6..8].copy_from_slice(&self.devids.version.to_le_bytes());
                8
            }
            VIRTIO_INPUT_CFG_PROP_BITS if self.subsel == 0 => match self.kind {
                VirtioInputKind::Keyboard => 0,
                VirtioInputKind::Pointer => {
                    data[0] = INPUT_PROP_POINTER_BIT;
                    1
                }
                VirtioInputKind::Tablet => {
                    data[0] = INPUT_PROP_DIRECT_BIT;
                    1
                }
            },
            VIRTIO_INPUT_CFG_EV_BITS => self.fill_ev_bits(&mut data),
            VIRTIO_INPUT_CFG_ABS_INFO if self.kind == VirtioInputKind::Tablet => {
                match u16::from(self.subsel) {
                    ABS_X => write_abs_info(&mut data, self.abs_x_max),
                    ABS_Y => write_abs_info(&mut data, self.abs_y_max),
                    _ => 0,
                }
            }
            _ => 0,
        };
        ConfigPayload { size, data }
    }

    fn fill_ev_bits(&self, data: &mut [u8; CONFIG_DATA_LEN]) -> u8 {
        match (self.kind, u16::from(self.subsel)) {
            (VirtioInputKind::Keyboard, EV_KEY) => {
                for code in 1usize..=248 {
                    set_bit(data, code);
                }
                trimmed_bitmap_len(data)
            }
            (VirtioInputKind::Keyboard, EV_LED) => {
                data[0] = 0x07; // NumLock, CapsLock, ScrollLock.
                1
            }
            (VirtioInputKind::Keyboard, EV_REP) => {
                data[0] = 0x03; // Delay, period.
                1
            }
            (VirtioInputKind::Pointer, EV_KEY) => {
                for code in 0x110usize..=0x117 {
                    set_bit(data, code);
                }
                trimmed_bitmap_len(data)
            }
            (VirtioInputKind::Pointer, EV_REL) => {
                set_bit(data, usize::from(REL_X));
                set_bit(data, usize::from(REL_Y));
                set_bit(data, usize::from(REL_HWHEEL));
                set_bit(data, usize::from(REL_WHEEL));
                trimmed_bitmap_len(data)
            }
            (VirtioInputKind::Tablet, EV_KEY) => {
                for code in usize::from(BTN_LEFT)..=usize::from(BTN_EXTRA) {
                    set_bit(data, code);
                }
                trimmed_bitmap_len(data)
            }
            (VirtioInputKind::Tablet, EV_ABS) => {
                set_bit(data, usize::from(ABS_X));
                set_bit(data, usize::from(ABS_Y));
                trimmed_bitmap_len(data)
            }
            (VirtioInputKind::Tablet, EV_REL) => {
                set_bit(data, usize::from(REL_WHEEL));
                trimmed_bitmap_len(data)
            }
            _ => 0,
        }
    }
}

struct ConfigPayload {
    size: u8,
    data: [u8; CONFIG_DATA_LEN],
}

fn copy_clamped(dst: &mut [u8; CONFIG_DATA_LEN], src: &[u8]) -> u8 {
    let n = src.len().min(CONFIG_DATA_LEN);
    dst[..n].copy_from_slice(&src[..n]);
    n as u8
}

fn write_abs_info(dst: &mut [u8; CONFIG_DATA_LEN], max_val: u32) -> u8 {
    // min=0, max=max_val, fuzz=0, flat=0, res=0 (5 * u32 LE = 20 bytes).
    dst[4..8].copy_from_slice(&max_val.to_le_bytes());
    20
}

fn set_bit(buf: &mut [u8; CONFIG_DATA_LEN], bit: usize) {
    let byte = bit / 8;
    if byte < buf.len() {
        buf[byte] |= 1u8 << (bit % 8);
    }
}

fn trimmed_bitmap_len(buf: &[u8; CONFIG_DATA_LEN]) -> u8 {
    match buf.iter().rposition(|&b| b != 0) {
        Some(idx) => (idx + 1) as u8,
        None => 0,
    }
}

impl VirtioDevice for VirtioInput {
    fn device_id(&self) -> u32 {
        VIRTIO_DEV_INPUT
    }

    fn device_features(&self) -> u64 {
        VIRTIO_F_VERSION_1
    }

    fn num_queues(&self) -> usize {
        2
    }

    fn can_process_queue(&self, queue_idx: usize) -> bool {
        match queue_idx {
            0 => !self.event_queue.is_empty(),
            _ => true,
        }
    }

    fn pending_host_queue(&self) -> Option<u16> {
        (!self.event_queue.is_empty()).then_some(0)
    }

    fn read_config(&self, offset: u64, buf: &mut [u8]) -> Result<(), BusError> {
        let payload = self.compute_config_payload();
        for (i, slot) in buf.iter_mut().enumerate() {
            let off = offset.saturating_add(i as u64);
            *slot = match off {
                0 => self.select,
                1 => self.subsel,
                2 => payload.size,
                8..=135 => payload.data[(off - 8) as usize],
                _ => 0,
            };
        }
        Ok(())
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) -> Result<(), BusError> {
        for (i, &byte) in data.iter().enumerate() {
            match offset.saturating_add(i as u64) {
                0 => self.select = byte,
                1 => self.subsel = byte,
                _ => {}
            }
        }
        Ok(())
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: &VirtqChain,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, BusError> {
        match queue_idx {
            0 => {
                if chain.writable_len() < 8 {
                    return Ok(0);
                }
                let Some(ev) = self.event_queue.pop_front() else {
                    return Ok(0);
                };
                let raw = ev.to_le_bytes();
                let written = chain.write_bytes(mem, &raw, "virtio-input")?;
                Ok(written as u32)
            }
            1 => {
                let raw = chain.read_all(mem, "virtio-input")?;
                for &chunk in raw.as_chunks::<8>().0 {
                    let ev = VirtioInputEvent::from_le_bytes(chunk);
                    if self.status_events.len() >= MAX_STATUS_EVENTS {
                        let _evicted = self.status_events.pop_front();
                    }
                    self.status_events.push_back(ev);
                }
                Ok(0)
            }
            _ => Err(BusError::DeviceFault {
                component: "virtio-input".to_string(),
                msg: format!("unexpected queue {queue_idx}"),
            }),
        }
    }

    fn reset(&mut self) {
        self.select = 0;
        self.subsel = 0;
        self.event_queue.clear();
        self.dropped_events = 0;
        self.status_events.clear();
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::SnapshotCorrupt {
            component: "virtio-input".to_string(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: "virtio-input".to_string(),
                msg: e.to_string(),
            })?;
        let bounds_ok = decoded.abs_x_max < MAX_TABLET_DIM && decoded.abs_y_max < MAX_TABLET_DIM;
        if !trailing.is_empty()
            || decoded.device_name.len() > CONFIG_DATA_LEN
            || decoded.serial.len() > CONFIG_DATA_LEN
            || decoded.event_queue.len() > MAX_VIRTIO_INPUT_EVENTS
            || decoded.status_events.len() > MAX_STATUS_EVENTS
            || !bounds_ok
        {
            return Err(BusError::SnapshotCorrupt {
                component: "virtio-input".to_string(),
                msg: "invalid virtio-input snapshot".to_string(),
            });
        }
        *self = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
