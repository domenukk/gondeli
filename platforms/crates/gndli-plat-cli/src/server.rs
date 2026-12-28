// SPDX-License-Identifier: MIT OR Apache-2.0
//! Loopback-only `/workbench/ws` streaming server for [`PlatformMachine`] instances.

use std::collections::VecDeque;
use std::io::{self, BufReader};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gndli_plat_sdk::{
    ButtonMask, GDFB_HEADER_LEN, GdauFrame, GdfbFrame, GdinFrame, MAX_GDAU_CHANNELS,
    MAX_GDFB_RGBA_BYTES, PlatformMachine,
};

use crate::CliError;
use crate::args::MAX_FPS;
use crate::ws::{
    FrameError, OP_BIN, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT, close_and_flush, is_ping_json,
    perform_handshake, read_frame, send_frame,
};

/// WebSocket request path served by `gndli-plat-cli`.
pub const WORKBENCH_WS_PATH: &str = "/workbench/ws";
/// Workbench wire protocol version announced in the welcome JSON message.
pub const WORKBENCH_PROTOCOL: &str = "gndli-workbench-v1";
/// Maximum outbound `GDFB`/`GDAU` frame length (`12 B + 16 MiB`).
pub const MAX_WORKBENCH_FRAME_BYTES: usize = GDFB_HEADER_LEN + MAX_GDFB_RGBA_BYTES;
/// Maximum inbound client-to-server WebSocket frame length (`4 KiB`).
pub const MAX_WORKBENCH_RX_BYTES: usize = 4_096;

/// Maximum concurrent TCP connections allowed before completing the WebSocket handshake.
pub const MAX_PRE_HANDSHAKE_CONNS: usize = 32;

const MAX_SUBSCRIBERS: usize = 16;
const MAX_SUBSCRIBER_QUEUE: usize = 16;
const ACCEPT_POLL: Duration = Duration::from_millis(10);
const SOCKET_RW_TIMEOUT: Duration = Duration::from_millis(50);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const CLIENT_IDLE_TIMEOUT: Duration = Duration::from_secs(3_600);
const PUMP_WAKE_POLL: Duration = Duration::from_millis(25);
const SLEEP_SLICE: Duration = Duration::from_millis(5);

/// Configuration for [`start_server`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    /// Loopback socket address to bind (`127.0.0.0/8` or `::1`).
    pub bind_addr: SocketAddr,
    /// Target simulation/streaming frame rate (`1..=240`).
    pub fps: u32,
    /// Optional `GDAU` channel count override (defaults to `machine.audio_channels()`).
    pub audio_channels: Option<u16>,
    /// Optional frame limit; when reached the server shuts down cleanly.
    pub max_frames: Option<u64>,
}

struct SubQueue {
    frames: VecDeque<Arc<[u8]>>,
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
        if guard.frames.len() >= MAX_SUBSCRIBER_QUEUE {
            let _dropped = guard.frames.pop_front();
        }
        guard.frames.push_back(frame);
        self.wake.notify_one();
        true
    }

    fn close(&self) {
        if let Ok(mut guard) = self.queue.lock() {
            guard.closed = true;
            guard.frames.clear();
            self.wake.notify_one();
        }
    }
}

struct Hub {
    subscribers: Mutex<Vec<Arc<Subscriber>>>,
    next_id: AtomicU64,
    pre_handshake: AtomicUsize,
    latest_gdfb: Mutex<Option<Arc<[u8]>>>,
    buttons: AtomicU32,
    frames_stepped: AtomicU64,
    last_error: Mutex<Option<String>>,
    shutdown: AtomicBool,
}

struct PreHandshakeGuard {
    hub: Arc<Hub>,
}

impl Drop for PreHandshakeGuard {
    fn drop(&mut self) {
        self.hub.pre_handshake.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Hub {
    fn new() -> Self {
        Self {
            subscribers: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
            pre_handshake: AtomicUsize::new(0),
            latest_gdfb: Mutex::new(None),
            buttons: AtomicU32::new(0),
            frames_stepped: AtomicU64::new(0),
            last_error: Mutex::new(None),
            shutdown: AtomicBool::new(false),
        }
    }

    fn try_acquire_pre_handshake(self: &Arc<Self>) -> Option<PreHandshakeGuard> {
        let mut cur = self.pre_handshake.load(Ordering::Acquire);
        loop {
            if cur >= MAX_PRE_HANDSHAKE_CONNS {
                return None;
            }
            match self.pre_handshake.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_prev) => {
                    return Some(PreHandshakeGuard {
                        hub: Arc::clone(self),
                    });
                }
                Err(next) => cur = next,
            }
        }
    }

    fn subscribe(&self) -> Option<Arc<Subscriber>> {
        let Ok(mut list) = self.subscribers.lock() else {
            return None;
        };
        if list.len() >= MAX_SUBSCRIBERS {
            return None;
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let sub = Arc::new(Subscriber::new(id));
        if let Ok(latest) = self.latest_gdfb.lock()
            && let Some(frame) = latest.as_ref()
        {
            let _queued = sub.push(Arc::clone(frame));
        }
        list.push(Arc::clone(&sub));
        Some(sub)
    }

    fn unsubscribe(&self, id: u64) {
        if let Ok(mut list) = self.subscribers.lock() {
            list.retain(|sub| sub.id != id);
        }
    }

    fn broadcast(&self, frame: Arc<[u8]>, is_gdfb: bool) {
        if is_gdfb && let Ok(mut latest) = self.latest_gdfb.lock() {
            *latest = Some(Arc::clone(&frame));
        }
        if let Ok(mut list) = self.subscribers.lock() {
            list.retain(|sub| sub.push(Arc::clone(&frame)));
        }
    }

    fn close_all(&self) {
        if let Ok(mut list) = self.subscribers.lock() {
            for sub in list.drain(..) {
                sub.close();
            }
        }
    }

    fn record_error(&self, msg: String) {
        if let Ok(mut slot) = self.last_error.lock()
            && slot.is_none()
        {
            *slot = Some(msg);
        }
    }
}

/// Handle to a running loopback `/workbench/ws` server.
pub struct ServerHandle {
    addr: SocketAddr,
    hub: Arc<Hub>,
    accept_thread: Option<JoinHandle<()>>,
    emu_thread: Option<JoinHandle<()>>,
}

impl ServerHandle {
    /// Returns the actual bound loopback socket address (useful when binding port `0`).
    #[must_use]
    pub const fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns the most recent `ButtonMask` bitfield received via a valid `GDIN` frame.
    #[must_use]
    pub fn last_buttons(&self) -> u32 {
        self.hub.buttons.load(Ordering::Acquire)
    }

    /// Returns the number of emulation frames completed so far.
    #[must_use]
    pub fn frames_stepped(&self) -> u64 {
        self.hub.frames_stepped.load(Ordering::Acquire)
    }

    /// Signals the server and all active client streams to shut down cleanly.
    pub fn stop(&self) {
        self.hub.shutdown.store(true, Ordering::Release);
        self.hub.close_all();
    }

    /// Waits for the emulation and accept threads to terminate, returning any fatal error.
    pub fn join(mut self) -> Result<(), CliError> {
        if let Some(handle) = self.emu_thread.take() {
            let _joined = handle.join();
        }
        self.stop();
        if let Some(handle) = self.accept_thread.take() {
            let _joined = handle.join();
        }
        if let Ok(mut slot) = self.hub.last_error.lock()
            && let Some(msg) = slot.take()
        {
            return Err(CliError::new(msg));
        }
        Ok(())
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop();
        if let Some(handle) = self.emu_thread.take() {
            let _joined = handle.join();
        }
        if let Some(handle) = self.accept_thread.take() {
            let _joined = handle.join();
        }
    }
}

/// Starts a loopback-only `/workbench/ws` server streaming frames from `machine`.
pub fn start_server(
    machine: Box<dyn PlatformMachine>,
    config: ServerConfig,
) -> Result<ServerHandle, CliError> {
    if !config.bind_addr.ip().is_loopback() {
        return Err(CliError::new(format!(
            "refusing non-loopback bind address `{}`",
            config.bind_addr
        )));
    }
    if config.fps == 0 || config.fps > MAX_FPS {
        return Err(CliError::new(format!(
            "fps must be in 1..={MAX_FPS}, got {}",
            config.fps
        )));
    }
    let channels = config
        .audio_channels
        .unwrap_or_else(|| machine.audio_channels());
    if channels == 0 || channels > MAX_GDAU_CHANNELS {
        return Err(CliError::new(format!(
            "audio channels {channels} out of range 1..={MAX_GDAU_CHANNELS}"
        )));
    }

    let listener = TcpListener::bind(config.bind_addr)
        .map_err(|err| CliError::new(format!("failed to bind `{}`: {err}", config.bind_addr)))?;
    let addr = listener
        .local_addr()
        .map_err(|err| CliError::new(format!("failed to read bound address: {err}")))?;
    if !addr.ip().is_loopback() {
        return Err(CliError::new(format!(
            "bound address `{addr}` is not loopback"
        )));
    }
    listener
        .set_nonblocking(true)
        .map_err(|err| CliError::new(format!("failed to configure listener: {err}")))?;

    let hub = Arc::new(Hub::new());
    let accept_hub = Arc::clone(&hub);
    let accept_thread = thread::Builder::new()
        .name(String::from("gndli-plat-accept"))
        .spawn(move || accept_loop(listener, addr, accept_hub))
        .map_err(|err| CliError::new(format!("failed to spawn accept thread: {err}")))?;

    let emu_hub = Arc::clone(&hub);
    let fps = config.fps;
    let max_frames = config.max_frames;
    let emu_thread = match thread::Builder::new()
        .name(String::from("gndli-plat-emu"))
        .spawn(move || emu_loop(machine, emu_hub, fps, channels, max_frames))
    {
        Ok(handle) => handle,
        Err(err) => {
            hub.shutdown.store(true, Ordering::Release);
            let _joined = accept_thread.join();
            return Err(CliError::new(format!(
                "failed to spawn emulation thread: {err}"
            )));
        }
    };

    Ok(ServerHandle {
        addr,
        hub,
        accept_thread: Some(accept_thread),
        emu_thread: Some(emu_thread),
    })
}

fn emu_loop(
    mut machine: Box<dyn PlatformMachine>,
    hub: Arc<Hub>,
    fps: u32,
    channels: u16,
    max_frames: Option<u64>,
) {
    let spec = *machine.spec();
    let frame_period = Duration::from_nanos(1_000_000_000 / u64::from(fps));
    let mut next_tick = Instant::now();
    let mut stepped = 0u64;

    while !hub.shutdown.load(Ordering::Acquire) {
        if let Some(limit) = max_frames
            && stepped >= limit
        {
            hub.shutdown.store(true, Ordering::Release);
            break;
        }

        let mask = ButtonMask::from_bits(hub.buttons.load(Ordering::Acquire));
        machine.set_buttons(mask);

        if let Err(err) = machine.step_frame() {
            hub.record_error(format!("emulation error: {err}"));
            hub.shutdown.store(true, Ordering::Release);
            break;
        }

        match GdfbFrame::encode_slice(spec.width, spec.height, machine.framebuffer_rgba()) {
            Ok(encoded) => hub.broadcast(Arc::from(encoded), true),
            Err(err) => {
                hub.record_error(format!("GDFB encode error: {err}"));
                hub.shutdown.store(true, Ordering::Release);
                break;
            }
        }

        let pcm = machine.drain_audio_i16();
        let aligned = pcm.len() - (pcm.len() % usize::from(channels));
        if aligned > 0 {
            match GdauFrame::encode_slice(spec.audio_hz, channels, &pcm[..aligned]) {
                Ok(encoded) => hub.broadcast(Arc::from(encoded), false),
                Err(err) => {
                    hub.record_error(format!("GDAU encode error: {err}"));
                    hub.shutdown.store(true, Ordering::Release);
                    break;
                }
            }
        }

        stepped += 1;
        hub.frames_stepped.store(stepped, Ordering::Release);

        next_tick += frame_period;
        let now = Instant::now();
        if next_tick + frame_period * 4 < now {
            next_tick = now;
        } else {
            while Instant::now() < next_tick && !hub.shutdown.load(Ordering::Acquire) {
                let rem = next_tick.saturating_duration_since(Instant::now());
                thread::sleep(rem.min(SLEEP_SLICE));
            }
        }
    }
    hub.close_all();
}

fn accept_loop(listener: TcpListener, bind_addr: SocketAddr, hub: Arc<Hub>) {
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    while !hub.shutdown.load(Ordering::Acquire) {
        workers.retain(|h| !h.is_finished());
        match listener.accept() {
            Ok((stream, _peer)) => {
                let Some(pre_guard) = hub.try_acquire_pre_handshake() else {
                    drop(stream);
                    continue;
                };
                let client_hub = Arc::clone(&hub);
                if let Ok(handle) = thread::Builder::new()
                    .name(String::from("gndli-plat-ws"))
                    .spawn(move || handle_client(stream, bind_addr, client_hub, pre_guard))
                {
                    workers.push(handle);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(ACCEPT_POLL);
            }
            Err(_err) => {
                if hub.shutdown.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(ACCEPT_POLL);
            }
        }
    }
    hub.close_all();
    for handle in workers {
        let _joined = handle.join();
    }
}

fn handle_client(
    stream: TcpStream,
    bind_addr: SocketAddr,
    hub: Arc<Hub>,
    pre_guard: PreHandshakeGuard,
) {
    if stream.set_nonblocking(false).is_err()
        || stream.set_read_timeout(Some(SOCKET_RW_TIMEOUT)).is_err()
        || stream
            .set_write_timeout(Some(SOCKET_RW_TIMEOUT * 10))
            .is_err()
        || stream.set_nodelay(true).is_err()
    {
        return;
    }
    let Ok(write_clone) = stream.try_clone() else {
        return;
    };
    let writer = Arc::new(Mutex::new(write_clone));
    let mut reader = BufReader::new(stream);

    if !perform_handshake(
        &mut reader,
        &writer,
        bind_addr,
        HANDSHAKE_TIMEOUT,
        &hub.shutdown,
    ) {
        return;
    }

    let welcome = format!(
        "{{\"type\":\"welcome\",\"protocol\":\"{WORKBENCH_PROTOCOL}\",\"max_frame_bytes\":{MAX_WORKBENCH_FRAME_BYTES},\"max_rx_bytes\":{MAX_WORKBENCH_RX_BYTES},\"formats\":[\"GDFB\",\"GDAU\",\"GDIN\"]}}"
    );
    if !send_frame(&writer, OP_TEXT, welcome.as_bytes()) {
        return;
    }

    let Some(sub) = hub.subscribe() else {
        close_and_flush(&writer, 1013, "too many subscribers");
        return;
    };
    drop(pre_guard);

    let pump_sub = Arc::clone(&sub);
    let pump_writer = Arc::clone(&writer);
    let pump_hub = Arc::clone(&hub);
    let Ok(pump) = thread::Builder::new()
        .name(format!("gndli-plat-tx-{}", sub.id))
        .spawn(move || pump_outbound(&pump_sub, &pump_writer, &pump_hub.shutdown))
    else {
        hub.unsubscribe(sub.id);
        sub.close();
        close_and_flush(&writer, 1011, "pump spawn failed");
        return;
    };

    loop {
        match read_frame(
            &mut reader,
            MAX_WORKBENCH_RX_BYTES,
            CLIENT_IDLE_TIMEOUT,
            &hub.shutdown,
        ) {
            Ok(frame) => {
                if !frame.fin {
                    close_and_flush(&writer, 1003, "fragmented frames unsupported");
                    break;
                }
                match frame.opcode {
                    OP_BIN => match GdinFrame::decode(&frame.payload) {
                        Ok(gdin) => {
                            hub.buttons.store(gdin.buttons.bits(), Ordering::Release);
                        }
                        Err(err) => {
                            let msg = format!("{{\"type\":\"error\",\"error\":\"{err}\"}}");
                            if !send_frame(&writer, OP_TEXT, msg.as_bytes()) {
                                break;
                            }
                        }
                    },
                    OP_TEXT => match std::str::from_utf8(&frame.payload) {
                        Ok(text) => {
                            if is_ping_json(text)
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
                    OP_CLOSE => {
                        close_and_flush(&writer, 1000, "bye");
                        break;
                    }
                    _ => {
                        close_and_flush(&writer, 1002, "unsupported opcode");
                        break;
                    }
                }
            }
            Err(FrameError::TooBig) => {
                close_and_flush(&writer, 1009, "frame exceeds cap");
                break;
            }
            Err(FrameError::Unmasked | FrameError::Protocol) => {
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
    let _joined = pump.join();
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
                    Ok((g, _timed_out)) => guard = g,
                    Err(_poisoned) => return,
                }
            }
            if guard.closed || shutdown.load(Ordering::Acquire) {
                return;
            }
            guard.frames.pop_front()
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
