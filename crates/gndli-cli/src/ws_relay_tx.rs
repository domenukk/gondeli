// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded per-client outbound WebSocket queue and token-bucket rate limiter for `ws_relay`.

use std::collections::VecDeque;
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::ws_frame::{OP_CLOSE, log_unexpected_io, send_close_frame, send_frame};

const PUMP_POLL: Duration = Duration::from_millis(50);

pub(crate) enum OutboundItem {
    Frame { opcode: u8, payload: Arc<[u8]> },
    Close { code: u16, reason: String },
}

struct QueueInner {
    items: VecDeque<OutboundItem>,
    queued_bytes: usize,
    closed: bool,
}

/// Bounded, non-blocking outbound send queue for one WebSocket client.
///
/// Enqueuing never performs socket I/O. If a slow consumer lets the queue exceed `max_frames` or
/// `max_bytes`, the queue closes itself and triggers a graceful `1008` policy-violation close
/// without blocking other connected peers.
pub(crate) struct ClientTx {
    max_frames: usize,
    max_bytes: usize,
    inner: Mutex<QueueInner>,
    wake: Condvar,
    socket: Arc<Mutex<TcpStream>>,
    ctrl: Option<TcpStream>,
}

impl ClientTx {
    pub(crate) fn new(
        socket: Arc<Mutex<TcpStream>>,
        ctrl: Option<TcpStream>,
        max_frames: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            max_frames: max_frames.max(1),
            max_bytes: max_bytes.max(1024),
            inner: Mutex::new(QueueInner {
                items: VecDeque::with_capacity(max_frames.clamp(1, 64)),
                queued_bytes: 0,
                closed: false,
            }),
            wake: Condvar::new(),
            socket,
            ctrl,
        }
    }

    /// Enqueue a frame without blocking. Returns `false` if the client is closed or overflows.
    pub(crate) fn enqueue(&self, opcode: u8, payload: Arc<[u8]>) -> bool {
        let len = payload.len();
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.closed {
            return false;
        }
        if guard.items.len() >= self.max_frames
            || guard.queued_bytes.saturating_add(len) > self.max_bytes
        {
            guard.items.clear();
            guard.queued_bytes = 0;
            guard.items.push_back(OutboundItem::Close {
                code: crate::ws_relay_proto::CLOSE_POLICY_VIOLATION,
                reason: "slow consumer send queue overflow".to_string(),
            });
            guard.closed = true;
            self.wake.notify_one();
            drop(guard);
            // Shut down only the read half here so `pump()` can flush the queued `1008` Close
            // frame before tearing down the write half.
            if let Some(ref sock) = self.ctrl {
                let _shut = sock.shutdown(Shutdown::Read);
            } else if let Ok(sock) = self.socket.try_lock() {
                let _shut = sock.shutdown(Shutdown::Read);
            }
            return false;
        }
        guard.queued_bytes = guard.queued_bytes.saturating_add(len);
        guard
            .items
            .push_back(OutboundItem::Frame { opcode, payload });
        self.wake.notify_one();
        true
    }

    /// Enqueue a close frame and stop accepting further outbound frames.
    pub(crate) fn close_with(&self, code: u16, reason: &str) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !guard.closed {
            guard.closed = true;
            guard.items.push_back(OutboundItem::Close {
                code,
                reason: reason.to_string(),
            });
            self.wake.notify_one();
        }
    }

    /// Mark the queue closed so no new frames are accepted while `pump` drains any already-queued
    /// items (such as a `Close` frame).
    pub(crate) fn mark_closed(&self) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.closed = true;
        self.wake.notify_one();
    }

    /// Force-shutdown the underlying socket in both directions to interrupt a blocked read/write.
    pub(crate) fn shutdown_socket_both(&self) {
        if let Some(ref sock) = self.ctrl {
            if let Err(err) = sock.shutdown(Shutdown::Both) {
                log_unexpected_io("ws shutdown peer", &err);
            }
        } else if let Ok(sock) = self.socket.try_lock()
            && let Err(err) = sock.shutdown(Shutdown::Both)
        {
            log_unexpected_io("ws shutdown peer", &err);
        }
    }

    /// Drain queued frames onto the socket until closed or `shutdown` is set.
    pub(crate) fn pump(&self, shutdown: &AtomicBool) {
        loop {
            let next = {
                let mut guard = match self.inner.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                while guard.items.is_empty() && !guard.closed && !shutdown.load(Ordering::Acquire) {
                    guard = match self.wake.wait_timeout(guard, PUMP_POLL) {
                        Ok((g, _)) => g,
                        Err(poisoned) => poisoned.into_inner().0,
                    };
                }
                match guard.items.pop_front() {
                    Some(item) => {
                        if let OutboundItem::Frame { ref payload, .. } = item {
                            guard.queued_bytes = guard.queued_bytes.saturating_sub(payload.len());
                        }
                        Some(item)
                    }
                    None => None,
                }
            };
            let Some(item) = next else {
                break;
            };
            match item {
                OutboundItem::Frame { opcode, payload } => {
                    if !send_frame(&self.socket, opcode, &payload) {
                        self.mark_closed();
                        break;
                    }
                    if opcode == OP_CLOSE {
                        self.mark_closed();
                        break;
                    }
                }
                OutboundItem::Close { code, reason } => {
                    if let Ok(mut sock) = self.socket.lock() {
                        let _t = sock.set_write_timeout(Some(Duration::from_millis(250)));
                        send_close_frame(&mut sock, code, &reason);
                        let _shut = sock.shutdown(Shutdown::Both);
                    }
                    break;
                }
            }
        }
    }
}

/// Deterministic integer-scaled token-bucket rate limiter (nanosecond refill resolution).
pub(crate) struct RateLimiter {
    rate_per_sec: u64,
    capacity_ns: u128,
    tokens_ns: u128,
    last_refill: Instant,
    consecutive_rejects: u32,
}

const NS_PER_SEC: u128 = 1_000_000_000;

impl RateLimiter {
    pub(crate) fn new(rate_per_sec: u32, burst: u32) -> Self {
        let rate = u64::from(rate_per_sec.clamp(1, 100_000));
        let cap_msgs = u128::from(burst.max(1));
        let capacity_ns = cap_msgs.saturating_mul(NS_PER_SEC);
        Self {
            rate_per_sec: rate,
            capacity_ns,
            tokens_ns: capacity_ns,
            last_refill: Instant::now(),
            consecutive_rejects: 0,
        }
    }

    /// Consume one message token. Returns `RateDecision::Allow`, `RateDecision::Throttle`, or
    /// `RateDecision::Disconnect` on sustained abuse.
    pub(crate) fn check(&mut self, disconnect_after: u32) -> RateDecision {
        let now = Instant::now();
        let elapsed_ns = now.saturating_duration_since(self.last_refill).as_nanos();
        if elapsed_ns > 0 {
            let added = elapsed_ns.saturating_mul(u128::from(self.rate_per_sec));
            self.tokens_ns = self.tokens_ns.saturating_add(added).min(self.capacity_ns);
            self.last_refill = now;
        }
        if self.tokens_ns >= NS_PER_SEC {
            self.tokens_ns -= NS_PER_SEC;
            self.consecutive_rejects = 0;
            RateDecision::Allow
        } else {
            self.consecutive_rejects = self.consecutive_rejects.saturating_add(1);
            if self.consecutive_rejects > disconnect_after {
                RateDecision::Disconnect
            } else {
                RateDecision::Throttle
            }
        }
    }
}

pub(crate) enum RateDecision {
    Allow,
    Throttle,
    Disconnect,
}
