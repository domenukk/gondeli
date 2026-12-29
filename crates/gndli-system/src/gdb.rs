//! GDB Remote Serial Protocol (RSP) server with `target.xml`, `multiprocess+`, `vCont`,
//! `Z0`–`Z4` breakpoints/watchpoints, and `bc`/`bs` reverse execution via `TtdSession`.
//!
//! Includes a deterministic zero-socket [`InMemoryConnection`] and an optional `gdbstub`
//! `Connection` adapter behind `feature = "gdb"`. All packet framing, RLE expansion, and
//! memory/register lengths are strictly bounded to prevent panics or OOM on malformed input.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use gndli_core::Address;
use gndli_emu::{TtdCursor, TtdSession};

use crate::chip_ttd::ChipReplayBridge;
use crate::error::{SysError, SysExit};
use crate::gdb_xml::{
    GdbRegDesc, GdbXmlMode, encode_reg_hex, gdb_register_list_with_mode,
    synthesize_target_xml_with_mode, write_reg_bytes,
};
use crate::machine::Machine;
use crate::time::ChipId;

/// Maximum accepted decoded RSP packet payload size (`1 MiB`).
pub const MAX_RSP_PACKET_BYTES: usize = 1024 * 1024;

/// Maximum single `m`/`M` memory transfer size (`64 KiB`, preventing OOM on `m0,ffffffffffffffff`).
pub const MAX_RSP_MEM_BYTES: usize = 64 * 1024;

/// Maximum instructions executed by a single `c` / `vCont;c` continue command.
pub const DEFAULT_CONTINUE_BUDGET: u64 = 100_000;

/// Maximum decoded `qRcmd` (`monitor <cmd>`) command length in bytes.
pub const MAX_MONITOR_CMD_BYTES: usize = 4096;

/// Maximum `qRcmd` output bytes returned (hex-encoding doubles it to fit one packet).
pub const MAX_MONITOR_REPLY_BYTES: usize = MAX_RSP_PACKET_BYTES / 2;

/// Text returned by the built-in `monitor help` command.
const MONITOR_HELP_TEXT: &str = "gndli monitor commands:\n  help  - list monitor commands\n  info  - show server/inferior status\n  ttd   - show time-travel debugging status\n";

/// Callback servicing GDB `monitor <cmd>` (`qRcmd`) requests; returns plain-text output.
///
/// `gdb.rs` itself never produces decompiled code. Callers installing a handler that can
/// emit decompiler output MUST gate it on `gndli_core::DecompilePolicy::Allowed`.
pub type MonitorHandler = Box<dyn FnMut(&str) -> String + Send>;

/// Byte-oriented transport trait for [`GdbServer`].
pub trait GdbConnection {
    /// Read the next byte, returning `Ok(None)` when the input stream currently has no bytes.
    fn read_byte(&mut self) -> Result<Option<u8>, SysError>;

    /// Write all bytes to the remote peer.
    fn write_all(&mut self, data: &[u8]) -> Result<(), SysError>;
}

/// Deterministic in-memory GDB RSP transport (no TCP sockets required for tests).
#[derive(Clone, Debug, Default)]
pub struct InMemoryConnection {
    rx: VecDeque<u8>,
    tx: Vec<u8>,
}

impl InMemoryConnection {
    /// Create an empty in-memory connection.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Push raw wire bytes into the server's receive queue.
    pub fn push_raw(&mut self, bytes: &[u8]) {
        self.rx.extend(bytes.iter().copied());
    }

    /// Frame `payload` as `$<payload>#<cc>` and enqueue it into the receive queue.
    pub fn push_packet(&mut self, payload: &[u8]) {
        let framed = frame_packet(payload);
        self.push_raw(&framed);
    }

    /// Borrow all raw bytes written by the server so far.
    #[must_use]
    pub fn output(&self) -> &[u8] {
        &self.tx
    }

    /// Drain and return all raw bytes written by the server.
    pub fn take_output(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.tx)
    }

    /// Parse all valid `$...#cc` response payloads emitted by the server and drain `tx`.
    pub fn take_response_packets(&mut self) -> Vec<String> {
        let raw = self.take_output();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < raw.len() {
            if raw[i] == b'$' {
                i += 1;
                let start = i;
                while i < raw.len() && raw[i] != b'#' {
                    i += 1;
                }
                if i + 2 < raw.len() && raw[i] == b'#' {
                    out.push(String::from_utf8_lossy(&raw[start..i]).into_owned());
                    i += 3;
                } else {
                    break;
                }
            } else {
                i += 1;
            }
        }
        out
    }
}

impl GdbConnection for InMemoryConnection {
    fn read_byte(&mut self) -> Result<Option<u8>, SysError> {
        Ok(self.rx.pop_front())
    }

    fn write_all(&mut self, data: &[u8]) -> Result<(), SysError> {
        self.tx.extend_from_slice(data);
        Ok(())
    }
}

/// Optional adapter implementing `gdbstub::conn::Connection` over [`InMemoryConnection`].
#[cfg(feature = "gdb")]
#[derive(Debug, Default)]
pub struct GdbStubMemoryConn {
    inner: InMemoryConnection,
}

#[cfg(feature = "gdb")]
impl GdbStubMemoryConn {
    /// Create a new `gdbstub`-compatible in-memory connection.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow the underlying [`InMemoryConnection`].
    #[must_use]
    pub const fn inner(&self) -> &InMemoryConnection {
        &self.inner
    }

    /// Mutably borrow the underlying [`InMemoryConnection`].
    pub fn inner_mut(&mut self) -> &mut InMemoryConnection {
        &mut self.inner
    }
}

#[cfg(feature = "gdb")]
impl gdbstub::conn::Connection for GdbStubMemoryConn {
    type Error = SysError;

    fn write(&mut self, byte: u8) -> Result<(), Self::Error> {
        self.inner.write_all(&[byte])
    }

    fn flush(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[cfg(feature = "gdb")]
impl gdbstub::conn::ConnectionExt for GdbStubMemoryConn {
    fn read(&mut self) -> Result<u8, Self::Error> {
        self.inner
            .read_byte()?
            .ok_or_else(|| SysError::Gdb("EOF on in-memory gdbstub connection".to_string()))
    }

    fn peek(&mut self) -> Result<Option<u8>, Self::Error> {
        Ok(self.inner.rx.front().copied())
    }
}

/// Compute the 2-digit RSP modulo-256 checksum for `payload`.
#[must_use]
pub fn rsp_checksum(payload: &[u8]) -> u8 {
    payload.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}

/// Frame `payload` into `$<payload>#<cc>` (with GDB binary escaping for `#`, `$`, `}`, `*`).
#[must_use]
pub fn frame_packet(payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(payload.len());
    for &b in payload {
        if matches!(b, b'#' | b'$' | b'}' | b'*') {
            body.push(b'}');
            body.push(b ^ 0x20);
        } else {
            body.push(b);
        }
    }
    let sum = rsp_checksum(&body);
    let mut out = Vec::with_capacity(body.len() + 4);
    out.push(b'$');
    out.extend_from_slice(&body);
    out.push(b'#');
    out.push(hex_nibble(sum >> 4));
    out.push(hex_nibble(sum & 0x0f));
    out
}

/// Result of decoding one RSP packet body (handling unescaping, RLE, and checksum).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodePacketError {
    /// Checksum did not match the two hex trailer digits.
    BadChecksum,
    /// Packet exceeded [`MAX_RSP_PACKET_BYTES`] (either raw or after RLE expansion).
    TooLarge,
    /// Malformed escape sequence or invalid RLE repeat byte.
    Malformed,
}

/// Decode raw escaped packet body (between `$` and `#`) with checksum `[hi, lo]`.
pub fn decode_packet_body(
    raw: &[u8],
    csum_hi: u8,
    csum_lo: u8,
) -> Result<Vec<u8>, DecodePacketError> {
    let Some(hi) = from_hex_digit(csum_hi) else {
        return Err(DecodePacketError::BadChecksum);
    };
    let Some(lo) = from_hex_digit(csum_lo) else {
        return Err(DecodePacketError::BadChecksum);
    };
    let expected = (hi << 4) | lo;
    if rsp_checksum(raw) != expected {
        return Err(DecodePacketError::BadChecksum);
    }
    let mut out = Vec::with_capacity(raw.len().min(MAX_RSP_PACKET_BYTES));
    let mut i = 0usize;
    while i < raw.len() {
        let b = raw[i];
        if b == b'}' {
            i += 1;
            if i >= raw.len() {
                return Err(DecodePacketError::Malformed);
            }
            if out.len() >= MAX_RSP_PACKET_BYTES {
                return Err(DecodePacketError::TooLarge);
            }
            out.push(raw[i] ^ 0x20);
            i += 1;
        } else if b == b'*' {
            i += 1;
            if i >= raw.len() {
                return Err(DecodePacketError::Malformed);
            }
            let count_byte = raw[i];
            if !(0x20..=0x7e).contains(&count_byte)
                || matches!(count_byte, b'$' | b'#' | b'+' | b'-')
            {
                return Err(DecodePacketError::Malformed);
            }
            let Some(&prev) = out.last() else {
                return Err(DecodePacketError::Malformed);
            };
            let repeat = usize::from(count_byte - 29);
            if out.len().saturating_add(repeat) > MAX_RSP_PACKET_BYTES {
                return Err(DecodePacketError::TooLarge);
            }
            out.resize(out.len() + repeat, prev);
            i += 1;
        } else {
            if out.len() >= MAX_RSP_PACKET_BYTES {
                return Err(DecodePacketError::TooLarge);
            }
            out.push(b);
            i += 1;
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
enum RxState {
    Idle,
    Body {
        buf: Vec<u8>,
        overflow: bool,
    },
    CsumHi {
        buf: Vec<u8>,
        overflow: bool,
    },
    CsumLo {
        buf: Vec<u8>,
        overflow: bool,
        hi: u8,
    },
}

/// GDB Remote Serial Protocol server bound to a [`Machine`].
pub struct GdbServer<'a> {
    machine: &'a mut Machine,
    selected_chip: ChipId,
    continue_budget: u64,
    no_ack: bool,
    detached: bool,
    multiprocess: bool,
    xml_mode: GdbXmlMode,
    ttd: BTreeMap<ChipId, TtdSession>,
    rx_state: RxState,
    monitor: Option<MonitorHandler>,
}

impl core::fmt::Debug for GdbServer<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GdbServer")
            .field("selected_chip", &self.selected_chip)
            .field("no_ack", &self.no_ack)
            .field("detached", &self.detached)
            .field("multiprocess", &self.multiprocess)
            .field("monitor_handler", &self.monitor.is_some())
            .finish_non_exhaustive()
    }
}

impl<'a> GdbServer<'a> {
    /// Construct a [`GdbServer`] attached to `machine`, selecting the lowest [`ChipId`].
    #[must_use]
    pub fn new(machine: &'a mut Machine) -> Self {
        let selected_chip = machine.chip_ids().first().copied().unwrap_or(ChipId(0));
        Self {
            machine,
            selected_chip,
            continue_budget: DEFAULT_CONTINUE_BUDGET,
            no_ack: false,
            detached: false,
            multiprocess: false,
            xml_mode: GdbXmlMode::StrictSleigh,
            ttd: BTreeMap::new(),
            rx_state: RxState::Idle,
            monitor: None,
        }
    }

    /// Install a [`MonitorHandler`] for `qRcmd` (`monitor <cmd>`), replacing the built-ins.
    ///
    /// The handler receives the decoded UTF-8 command (at most [`MAX_MONITOR_CMD_BYTES`]).
    /// Handlers that can emit decompiled code must be gated on
    /// `gndli_core::DecompilePolicy::Allowed` by the caller; this server never decompiles.
    pub fn set_monitor_handler(&mut self, handler: MonitorHandler) {
        self.monitor = Some(handler);
    }

    /// Remove any installed [`MonitorHandler`], restoring the built-in `help`/`info`/`ttd`.
    pub fn clear_monitor_handler(&mut self) {
        self.monitor = None;
    }

    /// Return the currently selected chip (inferior).
    #[must_use]
    pub const fn selected_chip(&self) -> ChipId {
        self.selected_chip
    }

    /// Return `true` if the client requested detach (`D`) or kill (`k`).
    #[must_use]
    pub const fn is_detached(&self) -> bool {
        self.detached
    }

    /// Override the maximum instruction budget per `c` / `vCont;c` continue packet.
    pub fn set_continue_budget(&mut self, budget: u64) {
        self.continue_budget = budget.max(1);
    }

    /// Return the active [`GdbXmlMode`] (`StrictSleigh` by default).
    #[must_use]
    pub const fn xml_mode(&self) -> GdbXmlMode {
        self.xml_mode
    }

    /// Configure the [`GdbXmlMode`] used for `target.xml` and `g`/`G`/`p`/`P` packets.
    pub fn set_xml_mode(&mut self, mode: GdbXmlMode) {
        self.xml_mode = mode;
    }

    /// Attach a [`TtdSession`] for `chip_id` to enable `bc`/`bs` reverse execution.
    pub fn attach_ttd(&mut self, chip_id: ChipId, session: TtdSession) {
        let _prev = self.ttd.insert(chip_id, session);
    }

    /// Enable TTD recording for `chip_id` starting from its current emulator snapshot.
    pub fn enable_ttd(
        &mut self,
        chip_id: ChipId,
        checkpoint_interval: u64,
    ) -> Result<(), SysError> {
        let chip = self
            .machine
            .chip_mut(chip_id)
            .ok_or(SysError::UnknownChip(chip_id))?;
        let snap = chip.emu_mut().snapshot();
        let _prev = self
            .ttd
            .insert(chip_id, TtdSession::new(snap, checkpoint_interval.max(1)));
        Ok(())
    }

    /// Drain all currently available bytes from `conn`, emitting ACKs/NACKs and replies.
    ///
    /// Returns the number of complete valid packets handled. Never panics on malformed bytes.
    pub fn process_available<C: GdbConnection>(&mut self, conn: &mut C) -> Result<usize, SysError> {
        let mut handled = 0usize;
        while let Some(b) = conn.read_byte()? {
            if b == 0x03 {
                // Ctrl-C interrupt: reply with SIGINT stop packet.
                let reply = self.stop_reply(2);
                conn.write_all(&frame_packet(reply.as_bytes()))?;
                handled += 1;
                continue;
            }
            if b == b'$' {
                self.rx_state = RxState::Body {
                    buf: Vec::new(),
                    overflow: false,
                };
                continue;
            }
            let state = std::mem::replace(&mut self.rx_state, RxState::Idle);
            match state {
                RxState::Idle => {
                    // Ignore '+' / '-' ACKs and stray noise bytes.
                }
                RxState::Body {
                    mut buf,
                    mut overflow,
                } => {
                    if b == b'#' {
                        self.rx_state = RxState::CsumHi { buf, overflow };
                    } else {
                        if buf.len() >= MAX_RSP_PACKET_BYTES * 2 {
                            overflow = true;
                        } else {
                            buf.push(b);
                        }
                        self.rx_state = RxState::Body { buf, overflow };
                    }
                }
                RxState::CsumHi { buf, overflow } => {
                    self.rx_state = RxState::CsumLo {
                        buf,
                        overflow,
                        hi: b,
                    };
                }
                RxState::CsumLo { buf, overflow, hi } => {
                    if overflow {
                        if !self.no_ack {
                            conn.write_all(b"-")?;
                        }
                        continue;
                    }
                    match decode_packet_body(&buf, hi, b) {
                        Ok(payload) => {
                            if !self.no_ack {
                                conn.write_all(b"+")?;
                            }
                            let reply = self.handle_packet(&payload);
                            conn.write_all(&frame_packet(&reply))?;
                            handled += 1;
                        }
                        Err(_err) => {
                            if !self.no_ack {
                                conn.write_all(b"-")?;
                            }
                        }
                    }
                }
            }
        }
        Ok(handled)
    }

    /// Handle one decoded (unframed, checksum-verified) RSP command payload.
    pub fn handle_packet(&mut self, payload: &[u8]) -> Vec<u8> {
        let Ok(text) = core::str::from_utf8(payload) else {
            return b"E22".to_vec();
        };
        if text.is_empty() {
            return Vec::new();
        }
        let resp = match text.as_bytes()[0] {
            b'?' => self.stop_reply(5),
            b'g' => self.cmd_read_all_regs(),
            b'G' => self.cmd_write_all_regs(&text[1..]),
            b'p' => self.cmd_read_reg(&text[1..]),
            b'P' => self.cmd_write_reg(&text[1..]),
            b'm' => self.cmd_read_mem(&text[1..]),
            b'M' => self.cmd_write_mem(&text[1..]),
            b's' => self.cmd_step(&text[1..]),
            b'c' => self.cmd_continue(&text[1..]),
            b'b' if text == "bs" => self.cmd_reverse_step(),
            b'b' if text == "bc" => self.cmd_reverse_continue(),
            b'Z' => self.cmd_watch_or_bp(&text[1..], true),
            b'z' => self.cmd_watch_or_bp(&text[1..], false),
            b'H' => self.cmd_set_thread(&text[1..]),
            b'T' => self.cmd_thread_alive(&text[1..]),
            b'q' => self.cmd_query(&text[1..]),
            b'Q' => self.cmd_set_query(&text[1..]),
            b'v' => self.cmd_v(&text[1..]),
            b'D' | b'k' => {
                self.detached = true;
                "OK".to_string()
            }
            _ => String::new(),
        };
        resp.into_bytes()
    }

    fn stop_reply(&self, sig: u8) -> String {
        let pid = u32::from(self.selected_chip.0) + 1;
        if self.multiprocess {
            format!("T{sig:02x}thread:p{pid:x}.1;")
        } else {
            format!("S{sig:02x}")
        }
    }

    fn reg_list(&self) -> Option<Vec<GdbRegDesc>> {
        let chip = self.machine.chip(self.selected_chip)?;
        Some(gdb_register_list_with_mode(
            chip.emu().isa_info(),
            self.xml_mode,
        ))
    }

    fn cmd_read_all_regs(&self) -> String {
        let Some(regs) = self.reg_list() else {
            return "E01".to_string();
        };
        let Some(chip) = self.machine.chip(self.selected_chip) else {
            return "E01".to_string();
        };
        let mut out = String::new();
        for r in &regs {
            encode_reg_hex(chip.emu(), r, &mut out);
        }
        out
    }

    fn cmd_write_all_regs(&mut self, hex: &str) -> String {
        let Some(regs) = self.reg_list() else {
            return "E01".to_string();
        };
        let Some(bytes) = decode_hex(hex, MAX_RSP_PACKET_BYTES) else {
            return "E22".to_string();
        };
        let total: usize = regs.iter().map(|r| r.byte_size as usize).sum();
        if bytes.len() != total {
            return "E22".to_string();
        }
        let Some(chip) = self.machine.chip_mut(self.selected_chip) else {
            return "E01".to_string();
        };
        let mut off = 0usize;
        for r in &regs {
            let sz = r.byte_size as usize;
            if write_reg_bytes(chip.emu_mut(), r, &bytes[off..off + sz]).is_err() {
                return "E22".to_string();
            }
            off += sz;
        }
        "OK".to_string()
    }

    fn cmd_read_reg(&self, arg: &str) -> String {
        let Ok(num) = usize::from_str_radix(arg, 16) else {
            return "E22".to_string();
        };
        let Some(regs) = self.reg_list() else {
            return "E01".to_string();
        };
        let Some(desc) = regs.get(num) else {
            return String::new();
        };
        let Some(chip) = self.machine.chip(self.selected_chip) else {
            return "E01".to_string();
        };
        let mut out = String::new();
        encode_reg_hex(chip.emu(), desc, &mut out);
        out
    }

    fn cmd_write_reg(&mut self, arg: &str) -> String {
        let Some((num_s, hex)) = arg.split_once('=') else {
            return "E22".to_string();
        };
        let Ok(num) = usize::from_str_radix(num_s, 16) else {
            return "E22".to_string();
        };
        let Some(regs) = self.reg_list() else {
            return "E01".to_string();
        };
        let Some(desc) = regs.get(num) else {
            return "E22".to_string();
        };
        let Some(bytes) = decode_hex(hex, 64) else {
            return "E22".to_string();
        };
        if bytes.len() != desc.byte_size as usize {
            return "E22".to_string();
        }
        let Some(chip) = self.machine.chip_mut(self.selected_chip) else {
            return "E01".to_string();
        };
        match write_reg_bytes(chip.emu_mut(), desc, &bytes) {
            Ok(()) => "OK".to_string(),
            Err(()) => "E22".to_string(),
        }
    }

    fn cmd_read_mem(&mut self, arg: &str) -> String {
        let Some((addr_s, len_s)) = arg.split_once(',') else {
            return "E22".to_string();
        };
        let Ok(addr) = u64::from_str_radix(addr_s, 16) else {
            return "E22".to_string();
        };
        let Ok(len_u64) = u64::from_str_radix(len_s, 16) else {
            return "E22".to_string();
        };
        if len_u64 > MAX_RSP_MEM_BYTES as u64 {
            return "E22".to_string();
        }
        let len = len_u64 as usize;
        if len == 0 {
            return String::new();
        }
        if addr.checked_add(len_u64).is_none() {
            return "E14".to_string();
        }
        let Some(chip) = self.machine.chip_mut(self.selected_chip) else {
            return "E01".to_string();
        };
        let mut buf = vec![0u8; len];
        if chip.read_ram(addr, &mut buf).is_err() {
            return "E14".to_string();
        }
        encode_hex(&buf)
    }

    fn cmd_write_mem(&mut self, arg: &str) -> String {
        let Some((head, hex)) = arg.split_once(':') else {
            return "E22".to_string();
        };
        let Some((addr_s, len_s)) = head.split_once(',') else {
            return "E22".to_string();
        };
        let Ok(addr) = u64::from_str_radix(addr_s, 16) else {
            return "E22".to_string();
        };
        let Ok(len_u64) = u64::from_str_radix(len_s, 16) else {
            return "E22".to_string();
        };
        if len_u64 > MAX_RSP_MEM_BYTES as u64 {
            return "E22".to_string();
        }
        let len = len_u64 as usize;
        if addr.checked_add(len_u64).is_none() {
            return "E14".to_string();
        }
        let Some(bytes) = decode_hex(hex, MAX_RSP_MEM_BYTES) else {
            return "E22".to_string();
        };
        if bytes.len() != len {
            return "E22".to_string();
        }
        let Some(chip) = self.machine.chip_mut(self.selected_chip) else {
            return "E01".to_string();
        };
        match chip.load_bytes(addr, &bytes) {
            Ok(()) => "OK".to_string(),
            Err(_e) => "E14".to_string(),
        }
    }

    fn cmd_step(&mut self, arg: &str) -> String {
        if !arg.is_empty() {
            let Ok(pc) = u64::from_str_radix(arg, 16) else {
                return "E22".to_string();
            };
            if let Some(chip) = self.machine.chip_mut(self.selected_chip) {
                let sp = chip.default_space();
                chip.emu_mut().set_pc(Address::new(sp, pc));
            }
        }
        self.exec_selected(1)
    }

    fn cmd_continue(&mut self, arg: &str) -> String {
        if !arg.is_empty() {
            let Ok(pc) = u64::from_str_radix(arg, 16) else {
                return "E22".to_string();
            };
            if let Some(chip) = self.machine.chip_mut(self.selected_chip) {
                let sp = chip.default_space();
                chip.emu_mut().set_pc(Address::new(sp, pc));
            }
        }
        self.exec_selected(self.continue_budget)
    }

    fn exec_selected(&mut self, insns: u64) -> String {
        let id = self.selected_chip;
        let res = if let Some(ttd) = self.ttd.get_mut(&id) {
            let Some(chip) = self.machine.chip_mut(id) else {
                return "E01".to_string();
            };
            chip.run_instructions_traced(insns, Some(ttd))
        } else {
            self.machine.step_chip(id, insns)
        };
        match res {
            Ok(SysExit::Halted) => "W00".to_string(),
            Ok(SysExit::Breakpoint { .. } | SysExit::QuantumLimit) => self.stop_reply(5),
            Ok(SysExit::BusFault { .. } | SysExit::TrustViolation { .. }) => self.stop_reply(11),
            Ok(SysExit::EmuExit {
                exit: gndli_emu::EmuExit::MemFault { .. } | gndli_emu::EmuExit::SanitizerTrap { .. },
                ..
            }) => self.stop_reply(11),
            Ok(_) => self.stop_reply(5),
            Err(_e) => "E01".to_string(),
        }
    }

    fn cmd_reverse_step(&mut self) -> String {
        let id = self.selected_chip;
        let Some(ttd) = self.ttd.get_mut(&id) else {
            return String::new();
        };
        let Some(chip) = self.machine.chip_mut(id) else {
            return "E01".to_string();
        };
        if ttd.cursor() <= ttd.min_cursor() {
            return "T05replaylog:begin;".to_string();
        }
        match ChipReplayBridge::reverse_step(chip, ttd, 1) {
            Ok(_) => self.stop_reply(5),
            Err(_e) => "E01".to_string(),
        }
    }

    fn cmd_reverse_continue(&mut self) -> String {
        let id = self.selected_chip;
        let Some(ttd) = self.ttd.get_mut(&id) else {
            return String::new();
        };
        let Some(chip) = self.machine.chip_mut(id) else {
            return "E01".to_string();
        };
        let bps = chip.emu().breakpoints().clone();
        if bps.is_empty() {
            let min = ttd.min_cursor();
            return match ChipReplayBridge::seek(chip, ttd, min) {
                Ok(_) => "T05replaylog:begin;".to_string(),
                Err(_e) => "E01".to_string(),
            };
        }
        match ChipReplayBridge::reverse_continue(chip, ttd, &bps) {
            Ok(Some(_cursor)) => self.stop_reply(5),
            Ok(None) => "T05replaylog:begin;".to_string(),
            Err(_e) => "E01".to_string(),
        }
    }

    fn cmd_watch_or_bp(&mut self, arg: &str, insert: bool) -> String {
        let mut parts = arg.splitn(3, ',');
        let (Some(kind_s), Some(addr_s), Some(rest)) = (parts.next(), parts.next(), parts.next())
        else {
            return "E22".to_string();
        };
        let len_s = rest.split(';').next().unwrap_or(rest);
        let Ok(addr) = u64::from_str_radix(addr_s, 16) else {
            return "E22".to_string();
        };
        let Ok(len) = u64::from_str_radix(len_s, 16) else {
            return "E22".to_string();
        };
        let Some(chip) = self.machine.chip_mut(self.selected_chip) else {
            return "E01".to_string();
        };
        let sp = chip.default_space();
        match kind_s {
            "0" | "1" => {
                let a = Address::new(sp, addr);
                if insert {
                    chip.emu_mut().add_breakpoint(a);
                } else {
                    let _rem = chip.emu_mut().remove_breakpoint(a);
                }
                "OK".to_string()
            }
            "2" | "3" | "4" => {
                if len == 0 || len > MAX_RSP_MEM_BYTES as u64 {
                    return "E22".to_string();
                }
                let (r, w) = match kind_s {
                    "2" => (false, true),
                    "3" => (true, false),
                    _ => (true, true),
                };
                let res = if insert {
                    chip.add_watchpoint(addr, len, r, w).map(|()| true)
                } else {
                    chip.remove_watchpoint(addr)
                };
                match res {
                    Ok(_) => "OK".to_string(),
                    Err(_e) => "E22".to_string(),
                }
            }
            // Unsupported breakpoint/watchpoint kind (e.g. Z9): return empty per RSP spec.
            _ => String::new(),
        }
    }

    fn cmd_set_thread(&mut self, arg: &str) -> String {
        let Some(op) = arg.as_bytes().first().copied() else {
            return "E22".to_string();
        };
        if !matches!(op, b'g' | b'c') {
            return "E22".to_string();
        }
        let tid = &arg[1..];
        if tid == "-1" || tid == "0" {
            return "OK".to_string();
        }
        if let Some(chip_id) = self.parse_thread_id(tid) {
            if self.machine.chip(chip_id).is_some() {
                self.selected_chip = chip_id;
                "OK".to_string()
            } else {
                "E01".to_string()
            }
        } else {
            "E22".to_string()
        }
    }

    fn cmd_thread_alive(&self, arg: &str) -> String {
        if let Some(chip_id) = self.parse_thread_id(arg)
            && self.machine.chip(chip_id).is_some()
        {
            "OK".to_string()
        } else {
            "E01".to_string()
        }
    }

    fn parse_thread_id(&self, s: &str) -> Option<ChipId> {
        if let Some(rest) = s.strip_prefix('p') {
            let pid_s = rest.split('.').next()?;
            if pid_s == "-1" || pid_s == "0" {
                return self.machine.chip_ids().first().copied();
            }
            let pid = u32::from_str_radix(pid_s, 16).ok()?; // HYGIENE: parsed hex thread ID
            if pid == 0 {
                return None;
            }
            u16::try_from(pid - 1).ok().map(ChipId) // HYGIENE: bounded chip ID
        } else {
            let tid = u32::from_str_radix(s, 16).ok()?; // HYGIENE: parsed hex thread ID
            if tid == 0 {
                return None;
            }
            u16::try_from(tid - 1).ok().map(ChipId) // HYGIENE: bounded chip ID
        }
    }

    fn cmd_monitor(&mut self, hex: &str) -> String {
        let Some(bytes) = decode_hex(hex, MAX_MONITOR_CMD_BYTES) else {
            return "E22".to_string();
        };
        let Ok(cmd) = String::from_utf8(bytes) else {
            return "E22".to_string();
        };
        let trimmed = cmd.trim();
        let mut output = match trimmed {
            "info" | "ttd" => self.builtin_monitor(trimmed),
            _ => match self.monitor.as_mut() {
                Some(handler) => handler(&cmd),
                None => self.builtin_monitor(trimmed),
            },
        };
        if output.is_empty() {
            return "OK".to_string();
        }
        if output.len() > MAX_MONITOR_REPLY_BYTES {
            let mut cut = MAX_MONITOR_REPLY_BYTES;
            while !output.is_char_boundary(cut) {
                cut -= 1;
            }
            output.truncate(cut);
        }
        encode_hex(output.as_bytes())
    }

    fn builtin_monitor(&self, cmd: &str) -> String {
        match cmd {
            "" | "help" => MONITOR_HELP_TEXT.to_string(),
            "info" => format!(
                "chips: {}\nselected_chip: {}\nxml_mode: {:?}\ncontinue_budget: {}\nno_ack: {}\nmultiprocess: {}\nttd_sessions: {}\n",
                self.machine.chip_ids().len(),
                self.selected_chip.0,
                self.xml_mode,
                self.continue_budget,
                self.no_ack,
                self.multiprocess,
                self.ttd.len(),
            ),
            "ttd" => match self.ttd.get(&self.selected_chip) {
                Some(s) => {
                    let cur = s.cursor();
                    let min = s.min_cursor();
                    format!(
                        "ttd: attached (chip {})\ncursor: q{}/v{}/i{}\nmin_cursor: q{}/v{}/i{}\n",
                        self.selected_chip.0,
                        cur.quantum,
                        cur.vcpu_id,
                        cur.icount,
                        min.quantum,
                        min.vcpu_id,
                        min.icount,
                    )
                }
                None => format!("ttd: not attached (chip {})\n", self.selected_chip.0),
            },
            other => format!("unknown monitor command '{other}'; try 'monitor help'\n"),
        }
    }

    fn cmd_query(&mut self, arg: &str) -> String {
        if let Some(hex) = arg.strip_prefix("Rcmd,") {
            return self.cmd_monitor(hex);
        }
        if let Some(rest) = arg.strip_prefix("Supported") {
            if rest.contains("multiprocess+") {
                self.multiprocess = true;
            }
            let rev = if self.ttd.contains_key(&self.selected_chip) {
                ";ReverseContinue+;ReverseStep+"
            } else {
                ""
            };
            return format!(
                "PacketSize={MAX_RSP_PACKET_BYTES:x};QStartNoAckMode+;multiprocess+;qXfer:features:read+;swbreak+;hwbreak+;vContSupported+{rev}"
            );
        }
        if let Some(rest) = arg.strip_prefix("Xfer:features:read:target.xml:") {
            let Some((off_s, len_s)) = rest.split_once(',') else {
                return "E22".to_string();
            };
            let Ok(off) = usize::from_str_radix(off_s, 16) else {
                return "E22".to_string();
            };
            let Ok(len) = usize::from_str_radix(len_s, 16) else {
                return "E22".to_string();
            };
            let Some(chip) = self.machine.chip(self.selected_chip) else {
                return "E01".to_string();
            };
            let xml = synthesize_target_xml_with_mode(chip.emu().isa_info(), self.xml_mode);
            let bytes = xml.as_bytes();
            if off >= bytes.len() {
                return "l".to_string();
            }
            let end = off
                .saturating_add(len.min(MAX_RSP_MEM_BYTES))
                .min(bytes.len());
            let prefix = if end >= bytes.len() { 'l' } else { 'm' };
            let chunk = String::from_utf8_lossy(&bytes[off..end]);
            return format!("{prefix}{chunk}");
        }
        match arg {
            "fThreadInfo" => {
                let ids: Vec<String> = self
                    .machine
                    .chip_ids()
                    .into_iter()
                    .map(|c| {
                        let pid = u32::from(c.0) + 1;
                        if self.multiprocess {
                            format!("p{pid:x}.1")
                        } else {
                            format!("{pid:x}")
                        }
                    })
                    .collect();
                if ids.is_empty() {
                    "l".to_string()
                } else {
                    format!("m{}", ids.join(","))
                }
            }
            "sThreadInfo" => "l".to_string(),
            "C" => {
                let pid = u32::from(self.selected_chip.0) + 1;
                if self.multiprocess {
                    format!("QCp{pid:x}.1")
                } else {
                    format!("QC{pid:x}")
                }
            }
            "Attached" => "1".to_string(),
            _ => String::new(),
        }
    }

    fn cmd_set_query(&mut self, arg: &str) -> String {
        if arg == "StartNoAckMode" {
            self.no_ack = true;
            "OK".to_string()
        } else {
            String::new()
        }
    }

    fn cmd_v(&mut self, arg: &str) -> String {
        if arg == "Cont?" {
            return "vCont;c;C;s;S".to_string();
        }
        if arg == "MustReplyEmpty" {
            return String::new();
        }
        if let Some(rest) = arg.strip_prefix("Cont;") {
            let first = rest.split(';').next().unwrap_or("");
            let (action, tid_opt) = match first.split_once(':') {
                Some((a, t)) => (a, Some(t)),
                None => (first, None),
            };
            if let Some(tid) = tid_opt
                && tid != "-1"
                && tid != "0"
            {
                let Some(cid) = self.parse_thread_id(tid) else {
                    return "E01".to_string();
                };
                if self.machine.chip(cid).is_none() {
                    return "E01".to_string();
                }
                self.selected_chip = cid;
            }
            return match action.as_bytes().first().copied() {
                Some(b's' | b'S') => self.exec_selected(1),
                Some(b'c' | b'C') => self.exec_selected(self.continue_budget),
                _ => "E22".to_string(),
            };
        }
        if let Some(pid_s) = arg.strip_prefix("Attach;") {
            if let Some(cid) = self.parse_thread_id(pid_s)
                && self.machine.chip(cid).is_some()
            {
                self.selected_chip = cid;
                return self.stop_reply(5);
            }
            return "E01".to_string();
        }
        String::new()
    }

    /// Expose the active TTD cursor for `chip_id`, if attached.
    #[must_use]
    pub fn ttd_cursor(&self, chip_id: ChipId) -> Option<TtdCursor> {
        self.ttd.get(&chip_id).map(TtdSession::cursor)
    }
}

fn hex_nibble(n: u8) -> u8 {
    match n & 0x0f {
        d @ 0..=9 => b'0' + d,
        d => b'a' + (d - 10),
    }
}

fn from_hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(hex_nibble(b >> 4) as char);
        out.push(hex_nibble(b & 0x0f) as char);
    }
    out
}

fn decode_hex(s: &str, max_bytes: usize) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if !b.len().is_multiple_of(2) || b.len() / 2 > max_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0usize;
    while i < b.len() {
        let hi = from_hex_digit(b[i])?;
        let lo = from_hex_digit(b[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Some(out)
}
