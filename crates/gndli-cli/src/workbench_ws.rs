//! Loopback-only `/workbench/ws` WebSocket endpoint streaming `GDFB` RGBA framebuffer
//! frames, `GDAU` 48 kHz `i16` PCM audio frames, and bidirectional `GDTX` serial console
//! bytes, and receiving `GDIN` (gamepad), `GDKB` (keyboard), and `GDPT` (pointer) packets.
//!
//! Wire format (all integers little-endian):
//! - `GDFB`: `"GDFB"` (4) + `width: u32` (4) + `height: u32` (4) + `rgba: u8[w * h * 4]`.
//!   Bounds: `1 <= width, height <= 4096`, `width * height * 4 <= 16 MiB`.
//! - `GDAU`: `"GDAU"` (4) + `sample_rate: u32` (4) + `channels: u16` (2) + `reserved: u16 = 0` (2)
//!   + `pcm: i16[]`. Bounds: `1 <= channels <= 8`, `1 <= sample_rate <= 192_000`,
//!     `pcm.len() % channels == 0`, `pcm.len() <= 262_144`.
//! - `GDIN`: `"GDIN"` (4) + `buttons: u32` (4) + `reserved: u32 = 0` (4) (12 bytes total).
//! - `GDKB`: `"GDKB"` (4) + `code: u16` (2) + `value: u8` (`0=rel, 1=press, 2=repeat`) (1)
//!   + `pad: u8 = 0` (1) + `reserved: u32 = 0` (4) (12 bytes total).
//! - `GDPT`: `"GDPT"` (4) + `kind: u8` (`0=rel, 1=abs, 2=btn, 3=wheel`) (1) + `button: u8` (1)
//!   + `pressed: u8` (`0|1`) (1) + `pad: u8 = 0` (1) + `x: i32` (4) + `y: i32` (4) (16 bytes total).
//!     Absolute coordinates (`kind == 1`) are normalized to `0..=32767`.
//! - `GDTX`: `"GDTX"` (4) + `len: u32` (4) + `flags: u32 = 0` (4) + `data: u8[len]`.
//!   Bounds: `len <= 65_536` (`64 KiB`), bidirectional (TX server->client, RX client->server).

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::io::BufReader;
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use serde::Deserialize;

use crate::error::CliError;
use crate::ws_frame::{
    FrameError, HandshakePolicy, OP_BIN, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT, close_and_flush,
    log_unexpected_io, perform_handshake_from_head, read_frame, send_frame,
};
use crate::ws_relay_tx::{RateDecision, RateLimiter};

/// Binary header magic for RGBA framebuffer frames (`GDFB`).
pub const GDFB_MAGIC: [u8; 4] = *b"GDFB";
/// Binary header magic for interleaved signed 16-bit PCM audio frames (`GDAU`).
pub const GDAU_MAGIC: [u8; 4] = *b"GDAU";
/// Binary header magic for client-to-server button input packets (`GDIN`).
pub const GDIN_MAGIC: [u8; 4] = *b"GDIN";
/// Binary header magic for client-to-server Linux evdev keyboard packets (`GDKB`).
pub const GDKB_MAGIC: [u8; 4] = *b"GDKB";
/// Binary header magic for client-to-server pointer/tablet packets (`GDPT`).
pub const GDPT_MAGIC: [u8; 4] = *b"GDPT";
/// Binary header magic for bidirectional serial console frames (`GDTX`).
pub const GDTX_MAGIC: [u8; 4] = *b"GDTX";

/// Fixed binary header length in bytes for `GDFB`, `GDAU`, `GDIN`, `GDKB`, and `GDTX`.
pub const WORKBENCH_HEADER_BYTES: usize = 12;
/// Fixed packet length in bytes for `GDPT`.
pub const GDPT_PACKET_BYTES: usize = 16;
/// Maximum payload length in bytes for a single `GDTX` serial frame (`64 KiB`).
pub const MAX_SERIAL_FRAME_BYTES: usize = 64 * 1024;
/// Normalized maximum coordinate for `GDPT` absolute (`kind = 1`) pointer events.
pub const TABLET_ABS_MAX: i32 = 32_767;
/// `GDKB` key event value for release.
pub const KEY_VALUE_RELEASE: u8 = 0;
/// `GDKB` key event value for press.
pub const KEY_VALUE_PRESS: u8 = 1;
/// `GDKB` key event value for auto-repeat.
pub const KEY_VALUE_REPEAT: u8 = 2;

/// Maximum framebuffer dimension along either axis (`4096` px).
pub const MAX_GDFB_DIM: u32 = 4_096;
/// Maximum raw RGBA payload length (`16 MiB`).
pub const MAX_GDFB_RGBA_BYTES: usize = 16 * 1024 * 1024;
/// Maximum accepted `GDAU` channel count (`8`).
pub const MAX_GDAU_CHANNELS: u16 = 8;
/// Maximum accepted `GDAU` sample rate in Hz (`192_000`).
pub const MAX_GDAU_SAMPLE_RATE: u32 = 192_000;
/// Maximum accepted interleaved `i16` sample count per `GDAU` frame (`262_144`).
pub const MAX_GDAU_SAMPLES: usize = 262_144;

/// Default maximum outbound `GDFB`/`GDAU`/`GDTX` WebSocket frame size (`12 B + 16 MiB`).
pub const MAX_WORKBENCH_FRAME_BYTES: usize = WORKBENCH_HEADER_BYTES + MAX_GDFB_RGBA_BYTES;
/// Maximum accepted inbound client-to-server WebSocket frame size (`12 B + 64 KiB` for `GDTX`).
pub const MAX_WORKBENCH_RX_BYTES: usize = WORKBENCH_HEADER_BYTES + MAX_SERIAL_FRAME_BYTES;
/// Maximum buffered inbound `GDKB` or `GDPT` events before dropping oldest.
const MAX_INPUT_QUEUE_EVENTS: usize = 1_024;
/// Maximum buffered inbound `GDTX` serial RX bytes before dropping oldest (`256 KiB`).
const MAX_SERIAL_RX_BYTES: usize = 256 * 1024;
/// Maximum buffered outbound frames per connected subscriber before dropping oldest.
const MAX_SUBSCRIBER_QUEUE: usize = 64;
/// Maximum buffered outbound bytes per connected subscriber (`32 MiB`, bounded so slow
/// subscribers cannot pin hundreds of distinct 16 MiB frames).
const MAX_SUBSCRIBER_QUEUE_BYTES: usize = 32 * 1024 * 1024;
/// Default inbound message rate limit per `/workbench/ws` client (messages/sec).
const WORKBENCH_RATE_LIMIT_PER_SEC: u32 = 240;
/// Burst allowance for inbound `/workbench/ws` frames.
const WORKBENCH_RATE_LIMIT_BURST: u32 = 480;
/// Consecutive throttled frames before closing `/workbench/ws` with `1008`.
const WORKBENCH_RATE_DISCONNECT_AFTER: u32 = 32;
const CLIENT_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const PUMP_WAKE_POLL: Duration = Duration::from_millis(50);

/// Classified binary workbench frame returned by [`validate_workbench_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkbenchFrameKind {
    /// RGBA framebuffer frame (`width`, `height`).
    Gdfb {
        /// Frame width in pixels (`1..=4096`).
        width: u32,
        /// Frame height in pixels (`1..=4096`).
        height: u32,
    },
    /// Interleaved signed 16-bit PCM audio frame.
    Gdau {
        /// Sample rate in Hz (`1..=192_000`).
        sample_rate: u32,
        /// Channel count (`1..=8`).
        channels: u16,
        /// Total interleaved `i16` sample count (`<= 262_144`).
        samples: usize,
    },
    /// Serial console byte frame (`GDTX`).
    Gdtx {
        /// Raw payload length in bytes (`<= 65_536`).
        len: usize,
    },
}

/// Decoded `GDKB` Linux evdev keyboard event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkbenchKeyEvent {
    /// Linux evdev `KEY_*` code.
    pub code: u16,
    /// `0` = release, `1` = press, `2` = repeat.
    pub value: u8,
}

/// Kind discriminant for `GDPT` pointer/tablet events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkbenchPointerKind {
    /// Relative pointer delta `(dx, dy)` (`0`).
    Rel,
    /// Normalized absolute tablet coordinate `(x, y)` in `0..=32767` (`1`).
    Abs,
    /// Pointer button press/release (`2`).
    Button,
    /// Scroll wheel delta `(dx, dy)` (`3`).
    Wheel,
}

impl WorkbenchPointerKind {
    /// Decode a raw `GDPT` `kind` byte.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Rel),
            1 => Some(Self::Abs),
            2 => Some(Self::Button),
            3 => Some(Self::Wheel),
            _ => None,
        }
    }

    /// Encode this pointer kind as its wire byte.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Rel => 0,
            Self::Abs => 1,
            Self::Button => 2,
            Self::Wheel => 3,
        }
    }
}

/// Decoded `GDPT` pointer/tablet event (`button`: `0=left, 1=middle, 2=right, 3=side, 4=extra`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkbenchPointerEvent {
    /// Event kind.
    pub kind: WorkbenchPointerKind,
    /// Button index (DOM `MouseEvent.button` convention for [`WorkbenchPointerKind::Button`]).
    pub button: u8,
    /// Whether the button is pressed (`false` for non-button events).
    pub pressed: bool,
    /// Horizontal delta or normalized absolute X (`0..=32767`).
    pub x: i32,
    /// Vertical delta or normalized absolute Y (`0..=32767`).
    pub y: i32,
}

/// Encode a `GDFB` RGBA framebuffer frame after checking all wire bounds.
pub fn encode_gdfb(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, CliError> {
    let expected = checked_gdfb_rgba_len(width, height)?;
    if rgba.len() != expected {
        return Err(CliError::runtime(format!(
            "GDFB payload length mismatch: expected {expected} bytes for {width}x{height}, got {}",
            rgba.len()
        )));
    }
    let mut out = Vec::with_capacity(WORKBENCH_HEADER_BYTES + expected);
    out.extend_from_slice(&GDFB_MAGIC);
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(rgba);
    Ok(out)
}

/// Encode a `GDAU` interleaved `i16` PCM audio frame after checking all wire bounds.
pub fn encode_gdau(sample_rate: u32, channels: u16, pcm: &[i16]) -> Result<Vec<u8>, CliError> {
    validate_gdau_meta(sample_rate, channels, pcm.len())?;
    let mut out = Vec::with_capacity(WORKBENCH_HEADER_BYTES + pcm.len() * 2);
    out.extend_from_slice(&GDAU_MAGIC);
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    for &sample in pcm {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(out)
}

/// Encode a 12-byte `GDIN` client input packet carrying `buttons`.
#[must_use]
pub fn encode_gdin(buttons: u32) -> [u8; WORKBENCH_HEADER_BYTES] {
    let mut out = [0u8; WORKBENCH_HEADER_BYTES];
    out[0..4].copy_from_slice(&GDIN_MAGIC);
    out[4..8].copy_from_slice(&buttons.to_le_bytes());
    out
}

/// Decode and strictly validate a 12-byte `GDIN` client input packet, returning `buttons`.
pub fn decode_gdin(bytes: &[u8]) -> Result<u32, CliError> {
    if bytes.len() != WORKBENCH_HEADER_BYTES {
        return Err(CliError::runtime(format!(
            "GDIN packet must be {WORKBENCH_HEADER_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0..4] != GDIN_MAGIC {
        return Err(CliError::runtime("invalid GDIN magic"));
    }
    let reserved = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if reserved != 0 {
        return Err(CliError::runtime("GDIN reserved field must be zero"));
    }
    Ok(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
}

/// Encode a 12-byte `GDKB` keyboard packet (`value`: `0=release, 1=press, 2=repeat`).
pub fn encode_gdkb(code: u16, value: u8) -> Result<[u8; WORKBENCH_HEADER_BYTES], CliError> {
    if value > KEY_VALUE_REPEAT {
        return Err(CliError::runtime(format!(
            "GDKB value {value} out of range 0..={KEY_VALUE_REPEAT}"
        )));
    }
    let mut out = [0u8; WORKBENCH_HEADER_BYTES];
    out[0..4].copy_from_slice(&GDKB_MAGIC);
    out[4..6].copy_from_slice(&code.to_le_bytes());
    out[6] = value;
    Ok(out)
}

/// Decode and strictly validate a 12-byte `GDKB` keyboard packet.
pub fn decode_gdkb(bytes: &[u8]) -> Result<WorkbenchKeyEvent, CliError> {
    if bytes.len() != WORKBENCH_HEADER_BYTES {
        return Err(CliError::runtime(format!(
            "GDKB packet must be {WORKBENCH_HEADER_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0..4] != GDKB_MAGIC {
        return Err(CliError::runtime("invalid GDKB magic"));
    }
    let value = bytes[6];
    if value > KEY_VALUE_REPEAT {
        return Err(CliError::runtime(format!(
            "GDKB value {value} out of range 0..={KEY_VALUE_REPEAT}"
        )));
    }
    if bytes[7] != 0 {
        return Err(CliError::runtime("GDKB pad byte must be zero"));
    }
    let reserved = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if reserved != 0 {
        return Err(CliError::runtime("GDKB reserved field must be zero"));
    }
    let code = u16::from_le_bytes([bytes[4], bytes[5]]);
    Ok(WorkbenchKeyEvent { code, value })
}

/// Encode a 16-byte `GDPT` pointer/tablet packet after checking coordinate bounds.
pub fn encode_gdpt(event: WorkbenchPointerEvent) -> Result<[u8; GDPT_PACKET_BYTES], CliError> {
    if event.kind == WorkbenchPointerKind::Abs
        && (!(0..=TABLET_ABS_MAX).contains(&event.x) || !(0..=TABLET_ABS_MAX).contains(&event.y))
    {
        return Err(CliError::runtime(format!(
            "GDPT abs coordinates ({}, {}) out of range 0..={TABLET_ABS_MAX}",
            event.x, event.y
        )));
    }
    let mut out = [0u8; GDPT_PACKET_BYTES];
    out[0..4].copy_from_slice(&GDPT_MAGIC);
    out[4] = event.kind.as_u8();
    out[5] = event.button;
    out[6] = u8::from(event.pressed);
    out[7] = 0;
    out[8..12].copy_from_slice(&event.x.to_le_bytes());
    out[12..16].copy_from_slice(&event.y.to_le_bytes());
    Ok(out)
}

/// Decode and strictly validate a 16-byte `GDPT` pointer/tablet packet.
pub fn decode_gdpt(bytes: &[u8]) -> Result<WorkbenchPointerEvent, CliError> {
    if bytes.len() != GDPT_PACKET_BYTES {
        return Err(CliError::runtime(format!(
            "GDPT packet must be {GDPT_PACKET_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0..4] != GDPT_MAGIC {
        return Err(CliError::runtime("invalid GDPT magic"));
    }
    let Some(kind) = WorkbenchPointerKind::from_u8(bytes[4]) else {
        return Err(CliError::runtime(format!(
            "GDPT kind {} out of range 0..=3",
            bytes[4]
        )));
    };
    let button = bytes[5];
    if bytes[6] > 1 {
        return Err(CliError::runtime(format!(
            "GDPT pressed {} must be 0 or 1",
            bytes[6]
        )));
    }
    if bytes[7] != 0 {
        return Err(CliError::runtime("GDPT pad byte must be zero"));
    }
    let x = i32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let y = i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if kind == WorkbenchPointerKind::Abs
        && (!(0..=TABLET_ABS_MAX).contains(&x) || !(0..=TABLET_ABS_MAX).contains(&y))
    {
        return Err(CliError::runtime(format!(
            "GDPT abs coordinates ({x}, {y}) out of range 0..={TABLET_ABS_MAX}"
        )));
    }
    Ok(WorkbenchPointerEvent {
        kind,
        button,
        pressed: bytes[6] == 1,
        x,
        y,
    })
}

/// Encode a `GDTX` serial console frame (`12 + data.len()` bytes, `data.len() <= 64 KiB`).
pub fn encode_gdtx(data: &[u8]) -> Result<Vec<u8>, CliError> {
    if data.len() > MAX_SERIAL_FRAME_BYTES {
        return Err(CliError::runtime(format!(
            "GDTX payload length {} exceeds cap {MAX_SERIAL_FRAME_BYTES}",
            data.len()
        )));
    }
    let len_u32 = u32::try_from(data.len())
        .map_err(|_ov| CliError::runtime("GDTX payload length overflow"))?;
    let mut out = Vec::with_capacity(WORKBENCH_HEADER_BYTES + data.len());
    out.extend_from_slice(&GDTX_MAGIC);
    out.extend_from_slice(&len_u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(data);
    Ok(out)
}

/// Decode and strictly validate a `GDTX` serial console frame, returning its raw payload slice.
pub fn decode_gdtx(bytes: &[u8]) -> Result<&[u8], CliError> {
    if bytes.len() < WORKBENCH_HEADER_BYTES {
        return Err(CliError::runtime(format!(
            "GDTX frame truncated: need at least {WORKBENCH_HEADER_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0..4] != GDTX_MAGIC {
        return Err(CliError::runtime("invalid GDTX magic"));
    }
    let declared = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let flags = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if flags != 0 {
        return Err(CliError::runtime("GDTX flags field must be zero"));
    }
    let len = usize::try_from(declared)
        .map_err(|_ov| CliError::runtime("GDTX payload length overflow"))?;
    if len > MAX_SERIAL_FRAME_BYTES {
        return Err(CliError::runtime(format!(
            "GDTX payload length {len} exceeds cap {MAX_SERIAL_FRAME_BYTES}"
        )));
    }
    let payload = &bytes[WORKBENCH_HEADER_BYTES..];
    if payload.len() != len {
        return Err(CliError::runtime(format!(
            "GDTX payload length mismatch: expected {len}, got {}",
            payload.len()
        )));
    }
    Ok(payload)
}

/// Strictly validate a serialized `GDFB` or `GDAU` frame against wire bounds and `max_bytes`.
pub fn validate_workbench_frame(
    frame: &[u8],
    max_bytes: usize,
) -> Result<WorkbenchFrameKind, CliError> {
    if frame.len() > max_bytes {
        return Err(CliError::runtime(format!(
            "workbench frame length {} exceeds cap {max_bytes}",
            frame.len()
        )));
    }
    if frame.len() < WORKBENCH_HEADER_BYTES {
        return Err(CliError::runtime(format!(
            "workbench frame truncated: need at least {WORKBENCH_HEADER_BYTES} bytes, got {}",
            frame.len()
        )));
    }
    let magic = &frame[0..4];
    let payload_len = frame.len() - WORKBENCH_HEADER_BYTES;
    if magic == GDFB_MAGIC {
        let width = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
        let height = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]);
        let expected = checked_gdfb_rgba_len(width, height)?;
        if payload_len != expected {
            return Err(CliError::runtime(format!(
                "GDFB payload length mismatch: expected {expected}, got {payload_len}"
            )));
        }
        Ok(WorkbenchFrameKind::Gdfb { width, height })
    } else if magic == GDAU_MAGIC {
        let sample_rate = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
        let channels = u16::from_le_bytes([frame[8], frame[9]]);
        let reserved = u16::from_le_bytes([frame[10], frame[11]]);
        if reserved != 0 {
            return Err(CliError::runtime("GDAU reserved field must be zero"));
        }
        if !payload_len.is_multiple_of(2) {
            return Err(CliError::runtime(
                "GDAU PCM payload byte length must be even",
            ));
        }
        let samples = payload_len / 2;
        validate_gdau_meta(sample_rate, channels, samples)?;
        Ok(WorkbenchFrameKind::Gdau {
            sample_rate,
            channels,
            samples,
        })
    } else if magic == GDTX_MAGIC {
        let payload = decode_gdtx(frame)?;
        Ok(WorkbenchFrameKind::Gdtx { len: payload.len() })
    } else {
        Err(CliError::runtime(
            "unknown workbench frame magic (expected GDFB, GDAU, or GDTX)",
        ))
    }
}

fn checked_gdfb_rgba_len(width: u32, height: u32) -> Result<usize, CliError> {
    if width == 0 || height == 0 || width > MAX_GDFB_DIM || height > MAX_GDFB_DIM {
        return Err(CliError::runtime(format!(
            "GDFB dimensions {width}x{height} out of range 1..={MAX_GDFB_DIM}"
        )));
    }
    let (Ok(w), Ok(h)) = (usize::try_from(width), usize::try_from(height)) else {
        return Err(CliError::runtime("GDFB frame size overflow"));
    };
    let pixels = w
        .checked_mul(h)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| CliError::runtime("GDFB frame size overflow"))?;
    if pixels > MAX_GDFB_RGBA_BYTES {
        return Err(CliError::runtime(format!(
            "GDFB RGBA size {pixels} exceeds {MAX_GDFB_RGBA_BYTES}-byte cap"
        )));
    }
    Ok(pixels)
}

fn validate_gdau_meta(sample_rate: u32, channels: u16, samples: usize) -> Result<(), CliError> {
    if channels == 0 || channels > MAX_GDAU_CHANNELS {
        return Err(CliError::runtime(format!(
            "GDAU channels {channels} out of range 1..={MAX_GDAU_CHANNELS}"
        )));
    }
    if sample_rate == 0 || sample_rate > MAX_GDAU_SAMPLE_RATE {
        return Err(CliError::runtime(format!(
            "GDAU sample_rate {sample_rate} out of range 1..={MAX_GDAU_SAMPLE_RATE}"
        )));
    }
    if samples > MAX_GDAU_SAMPLES {
        return Err(CliError::runtime(format!(
            "GDAU sample count {samples} exceeds cap {MAX_GDAU_SAMPLES}"
        )));
    }
    if !samples.is_multiple_of(usize::from(channels)) {
        return Err(CliError::runtime(format!(
            "GDAU sample count {samples} is not divisible by channels {channels}"
        )));
    }
    Ok(())
}

struct SubQueue {
    frames: VecDeque<Arc<[u8]>>,
    queued_bytes: usize,
    closed: bool,
}

struct Subscriber {
    id: u64,
    queue: Mutex<SubQueue>,
    wake: Condvar,
}

impl Subscriber {
    fn new(id: u64) -> Self {
        Self {
            id,
            queue: Mutex::new(SubQueue {
                frames: VecDeque::with_capacity(MAX_SUBSCRIBER_QUEUE),
                queued_bytes: 0,
                closed: false,
            }),
            wake: Condvar::new(),
        }
    }

    fn push(&self, frame: Arc<[u8]>) -> bool {
        let Ok(mut guard) = self.queue.lock() else {
            return false;
        };
        if guard.closed {
            return false;
        }
        let frame_len = frame.len();
        while !guard.frames.is_empty()
            && (guard.frames.len() >= MAX_SUBSCRIBER_QUEUE
                || guard.queued_bytes.saturating_add(frame_len) > MAX_SUBSCRIBER_QUEUE_BYTES)
        {
            if let Some(dropped) = guard.frames.pop_front() {
                guard.queued_bytes = guard.queued_bytes.saturating_sub(dropped.len());
            }
        }
        guard.queued_bytes = guard.queued_bytes.saturating_add(frame_len);
        guard.frames.push_back(frame);
        self.wake.notify_one();
        true
    }

    fn close(&self) {
        if let Ok(mut guard) = self.queue.lock() {
            guard.closed = true;
            guard.frames.clear();
            guard.queued_bytes = 0;
            self.wake.notify_one();
        }
    }
}

#[derive(Debug, Default)]
struct InboundQueues {
    keys: VecDeque<WorkbenchKeyEvent>,
    pointers: VecDeque<WorkbenchPointerEvent>,
    serial_rx: VecDeque<u8>,
}

/// Bounded broadcast hub connecting frame producers to loopback `/workbench/ws` clients.
#[derive(Debug)]
pub struct WorkbenchHub {
    subscribers: Mutex<Vec<Arc<Subscriber>>>,
    next_id: AtomicU64,
    last_buttons: AtomicU32,
    inbound: Mutex<InboundQueues>,
    max_frame_bytes: usize,
}

impl core::fmt::Debug for Subscriber {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Subscriber").field("id", &self.id).finish()
    }
}

impl Default for WorkbenchHub {
    fn default() -> Self {
        Self::new(MAX_WORKBENCH_FRAME_BYTES)
    }
}

impl WorkbenchHub {
    /// Create a new hub enforcing `max_frame_bytes` (clamped to [`MAX_WORKBENCH_FRAME_BYTES`]).
    #[must_use]
    pub fn new(max_frame_bytes: usize) -> Self {
        Self {
            subscribers: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
            last_buttons: AtomicU32::new(0),
            inbound: Mutex::new(InboundQueues::default()),
            max_frame_bytes: max_frame_bytes
                .clamp(WORKBENCH_HEADER_BYTES, MAX_WORKBENCH_FRAME_BYTES),
        }
    }

    /// Return the configured maximum outbound frame byte length.
    #[must_use]
    pub const fn max_frame_bytes(&self) -> usize {
        self.max_frame_bytes
    }

    /// Return the number of currently subscribed `/workbench/ws` clients.
    #[must_use]
    pub fn client_count(&self) -> usize {
        self.subscribers.lock().map_or(0, |list| list.len())
    }

    /// Return the most recent `buttons` bitmask received via a valid `GDIN` packet.
    #[must_use]
    pub fn last_buttons(&self) -> u32 {
        self.last_buttons.load(Ordering::Acquire)
    }

    /// Return `true` if any inbound `GDKB`, `GDPT`, or `GDTX` RX data is currently queued.
    #[must_use]
    pub fn has_pending_input(&self) -> bool {
        self.inbound
            .lock()
            .is_ok_and(|q| !q.keys.is_empty() || !q.pointers.is_empty() || !q.serial_rx.is_empty())
    }

    /// Drain all queued inbound `GDKB` keyboard events in FIFO order.
    #[must_use]
    pub fn drain_keys(&self) -> Vec<WorkbenchKeyEvent> {
        self.inbound
            .lock()
            .map_or_else(|_| Vec::new(), |mut q| q.keys.drain(..).collect())
    }

    /// Drain all queued inbound `GDPT` pointer/tablet events in FIFO order.
    #[must_use]
    pub fn drain_pointers(&self) -> Vec<WorkbenchPointerEvent> {
        self.inbound
            .lock()
            .map_or_else(|_| Vec::new(), |mut q| q.pointers.drain(..).collect())
    }

    /// Drain all queued inbound `GDTX` serial RX bytes in FIFO order.
    #[must_use]
    pub fn drain_serial_rx(&self) -> Vec<u8> {
        self.inbound
            .lock()
            .map_or_else(|_| Vec::new(), |mut q| q.serial_rx.drain(..).collect())
    }

    fn push_key(&self, event: WorkbenchKeyEvent) {
        if let Ok(mut q) = self.inbound.lock() {
            while q.keys.len() >= MAX_INPUT_QUEUE_EVENTS {
                let _dropped = q.keys.pop_front();
            }
            q.keys.push_back(event);
        }
    }

    fn push_pointer(&self, event: WorkbenchPointerEvent) {
        if let Ok(mut q) = self.inbound.lock() {
            while q.pointers.len() >= MAX_INPUT_QUEUE_EVENTS {
                let _dropped = q.pointers.pop_front();
            }
            q.pointers.push_back(event);
        }
    }

    fn push_serial_rx(&self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if let Ok(mut q) = self.inbound.lock() {
            let slice = if data.len() > MAX_SERIAL_RX_BYTES {
                &data[data.len() - MAX_SERIAL_RX_BYTES..]
            } else {
                data
            };
            while q.serial_rx.len().saturating_add(slice.len()) > MAX_SERIAL_RX_BYTES {
                let _dropped = q.serial_rx.pop_front();
            }
            q.serial_rx.extend(slice.iter().copied());
        }
    }

    /// Validate and broadcast a pre-encoded `GDFB` or `GDAU` frame to all connected clients.
    ///
    /// Returns the number of live clients the frame was queued for.
    pub fn publish_frame(&self, frame: &[u8]) -> Result<usize, CliError> {
        let _kind = validate_workbench_frame(frame, self.max_frame_bytes)?;
        let Ok(mut list) = self.subscribers.lock() else {
            return Err(CliError::runtime("workbench hub lock poisoned"));
        };
        if list.is_empty() {
            return Ok(0);
        }
        let shared: Arc<[u8]> = Arc::from(frame);
        let mut delivered = 0usize;
        list.retain(|sub| {
            if sub.push(Arc::clone(&shared)) {
                delivered += 1;
                true
            } else {
                false
            }
        });
        Ok(delivered)
    }

    /// Encode and broadcast a `GDFB` RGBA framebuffer frame.
    pub fn publish_gdfb(&self, width: u32, height: u32, rgba: &[u8]) -> Result<usize, CliError> {
        let expected = checked_gdfb_rgba_len(width, height)?;
        if rgba.len() != expected {
            return Err(CliError::runtime(format!(
                "GDFB payload length mismatch: expected {expected} bytes for {width}x{height}, got {}",
                rgba.len()
            )));
        }
        if WORKBENCH_HEADER_BYTES.saturating_add(expected) > self.max_frame_bytes {
            return Err(CliError::runtime(format!(
                "workbench frame length {} exceeds cap {}",
                WORKBENCH_HEADER_BYTES.saturating_add(expected),
                self.max_frame_bytes
            )));
        }
        if self.client_count() == 0 {
            return Ok(0);
        }
        let encoded = encode_gdfb(width, height, rgba)?;
        self.publish_frame(&encoded)
    }

    /// Encode and broadcast a `GDAU` interleaved `i16` PCM audio frame.
    pub fn publish_gdau(
        &self,
        sample_rate: u32,
        channels: u16,
        pcm: &[i16],
    ) -> Result<usize, CliError> {
        let encoded = encode_gdau(sample_rate, channels, pcm)?;
        self.publish_frame(&encoded)
    }

    /// Encode and broadcast a `GDTX` outbound serial console frame (`data.len() <= 64 KiB`).
    pub fn publish_gdtx(&self, data: &[u8]) -> Result<usize, CliError> {
        if data.len() > MAX_SERIAL_FRAME_BYTES {
            return Err(CliError::runtime(format!(
                "GDTX payload length {} exceeds cap {MAX_SERIAL_FRAME_BYTES}",
                data.len()
            )));
        }
        let total = WORKBENCH_HEADER_BYTES.saturating_add(data.len());
        if total > self.max_frame_bytes {
            return Err(CliError::runtime(format!(
                "workbench frame length {total} exceeds cap {}",
                self.max_frame_bytes
            )));
        }
        if self.client_count() == 0 {
            return Ok(0);
        }
        let encoded = encode_gdtx(data)?;
        self.publish_frame(&encoded)
    }

    fn subscribe(&self) -> Option<Arc<Subscriber>> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let sub = Arc::new(Subscriber::new(id));
        let Ok(mut list) = self.subscribers.lock() else {
            return None;
        };
        list.push(Arc::clone(&sub));
        Some(sub)
    }

    fn unsubscribe(&self, id: u64) {
        if let Ok(mut list) = self.subscribers.lock() {
            list.retain(|sub| sub.id != id);
        }
    }
}

/// Upgrade an already-read HTTP/1.1 request head on `/workbench/ws` and stream frames until
/// client disconnect, protocol error, or server shutdown.
///
/// Accepts the [`BufReader<TcpStream>`] directly so any client bytes already buffered past
/// `\r\n\r\n` are preserved and decoded as the first WebSocket frame(s).
pub(crate) fn handle_workbench_ws(
    mut reader: BufReader<TcpStream>,
    head_str: &str,
    hub: &Arc<WorkbenchHub>,
    shutdown: &Arc<AtomicBool>,
) {
    let Ok(write_clone) = reader.get_ref().try_clone() else {
        return;
    };
    let writer = Arc::new(Mutex::new(write_clone));
    let policy = HandshakePolicy::loopback_only();
    if !perform_handshake_from_head(head_str, &writer, &policy) {
        return;
    }

    let Some(sub) = hub.subscribe() else {
        close_and_flush(&writer, 1011, "hub unavailable");
        return;
    };

    let welcome = format!(
        "{{\"type\":\"welcome\",\"protocol\":\"gndli-workbench-v1\",\"max_frame_bytes\":{},\"max_rx_bytes\":{},\"formats\":[\"GDFB\",\"GDAU\",\"GDIN\",\"GDKB\",\"GDPT\",\"GDTX\"]}}",
        hub.max_frame_bytes(),
        MAX_WORKBENCH_RX_BYTES
    );
    if !send_frame(&writer, OP_TEXT, welcome.as_bytes()) {
        hub.unsubscribe(sub.id);
        sub.close();
        return;
    }

    let pump_sub = Arc::clone(&sub);
    let pump_writer = Arc::clone(&writer);
    let pump_shutdown = Arc::clone(shutdown);
    let pump_handle = thread::Builder::new()
        .name(format!("gndli-wb-tx-{}", sub.id))
        .spawn(move || pump_outbound(&pump_sub, &pump_writer, &pump_shutdown));

    let Ok(pump) = pump_handle else {
        hub.unsubscribe(sub.id);
        sub.close();
        close_and_flush(&writer, 1011, "pump spawn failed");
        return;
    };

    let mut limiter = RateLimiter::new(WORKBENCH_RATE_LIMIT_PER_SEC, WORKBENCH_RATE_LIMIT_BURST);
    loop {
        match read_frame(
            &mut reader,
            MAX_WORKBENCH_RX_BYTES,
            CLIENT_IDLE_TIMEOUT,
            shutdown,
        ) {
            Ok(frame) => {
                if !frame.fin {
                    close_and_flush(&writer, 1003, "fragmented workbench frames unsupported");
                    break;
                }
                if frame.opcode == OP_CLOSE {
                    close_and_flush(&writer, 1000, "bye");
                    break;
                }
                let throttled = match limiter.check(WORKBENCH_RATE_DISCONNECT_AFTER) {
                    RateDecision::Allow => false,
                    RateDecision::Throttle => true,
                    RateDecision::Disconnect => {
                        close_and_flush(&writer, 1008, "rate limit exceeded");
                        break;
                    }
                };
                if throttled {
                    continue;
                }
                match frame.opcode {
                    OP_BIN => {
                        let res = match frame.payload.get(0..4) {
                            Some(m) if m == GDIN_MAGIC => decode_gdin(&frame.payload).map(|b| {
                                hub.last_buttons.store(b, Ordering::Release);
                            }),
                            Some(m) if m == GDKB_MAGIC => {
                                decode_gdkb(&frame.payload).map(|ev| hub.push_key(ev))
                            }
                            Some(m) if m == GDPT_MAGIC => {
                                decode_gdpt(&frame.payload).map(|ev| hub.push_pointer(ev))
                            }
                            Some(m) if m == GDTX_MAGIC => {
                                decode_gdtx(&frame.payload).map(|data| hub.push_serial_rx(data))
                            }
                            _ => Err(CliError::runtime(
                                "unknown inbound workbench frame magic (expected GDIN, GDKB, GDPT, or GDTX)",
                            )),
                        };
                        if let Err(err) = res {
                            let msg = format!(
                                "{{\"type\":\"error\",\"error\":{}}}",
                                serde_json::to_string(&err.to_string())
                                    .unwrap_or_else(|_| "\"invalid input frame\"".to_string())
                            );
                            if !send_frame(&writer, OP_TEXT, msg.as_bytes()) {
                                break;
                            }
                        }
                    }
                    OP_TEXT => match std::str::from_utf8(&frame.payload) {
                        Ok(text) => {
                            if let Ok(env) = serde_json::from_str::<PingEnvelope<'_>>(text)
                                && env.kind == Some("ping")
                                && !send_frame(&writer, OP_TEXT, br#"{"type":"pong"}"#)
                            {
                                break;
                            }
                        }
                        Err(_utf8) => {
                            close_and_flush(&writer, 1007, "invalid UTF-8");
                            break;
                        }
                    },
                    OP_PING => {
                        if !send_frame(&writer, OP_PONG, &frame.payload) {
                            break;
                        }
                    }
                    OP_PONG => {}
                    _ => {
                        close_and_flush(&writer, 1002, "unsupported opcode");
                        break;
                    }
                }
            }
            Err(FrameError::TooBig) => {
                close_and_flush(&writer, 1009, "workbench frame exceeds cap");
                break;
            }
            Err(FrameError::Unmasked | FrameError::Protocol(_)) => {
                close_and_flush(&writer, 1002, "protocol error");
                break;
            }
            Err(FrameError::Shutdown) => {
                close_and_flush(&writer, 1001, "server shutting down");
                break;
            }
            Err(FrameError::Closed | FrameError::Timeout) => break,
        }
    }

    hub.unsubscribe(sub.id);
    sub.close();
    if let Err(payload) = pump.join() {
        tracing::error!("gndli workbench pump panicked: {payload:?}");
    }
}

#[derive(Deserialize)]
struct PingEnvelope<'a> {
    #[serde(rename = "type", default)]
    kind: Option<&'a str>,
}

fn pump_outbound(sub: &Subscriber, writer: &Arc<Mutex<TcpStream>>, shutdown: &AtomicBool) {
    loop {
        if shutdown.load(Ordering::Acquire) {
            return;
        }
        let next_frame = {
            let Ok(mut guard) = sub.queue.lock() else {
                return;
            };
            while guard.frames.is_empty() && !guard.closed && !shutdown.load(Ordering::Acquire) {
                match sub.wake.wait_timeout(guard, PUMP_WAKE_POLL) {
                    Ok((g, _)) => guard = g,
                    Err(err) => {
                        log_unexpected_io(
                            "workbench pump wait",
                            &std::io::Error::other(err.to_string()),
                        );
                        return;
                    }
                }
            }
            if guard.closed || shutdown.load(Ordering::Acquire) {
                return;
            }
            if let Some(frame) = guard.frames.pop_front() {
                guard.queued_bytes = guard.queued_bytes.saturating_sub(frame.len());
                Some(frame)
            } else {
                None
            }
        };
        if let Some(frame) = next_frame
            && !send_frame(writer, OP_BIN, &frame)
        {
            sub.close();
            if let Ok(stream) = writer.lock() {
                let _shut = stream.shutdown(Shutdown::Both);
            }
            return;
        }
    }
}
