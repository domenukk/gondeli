//! Cross-chip [`SharedSram`] and bidirectional FIFO/doorbell [`IpcMailbox`] peripherals.
//!
//! Both use `Arc<Mutex<...>>` (zero `RefCell`, `Send + Sync`) so multiple chips in a
//! [`crate::Machine`] observe each other's writes immediately while preserving exact,
//! idempotent deterministic snapshot/restore.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::trust::BusTxn;

/// MMIO aperture size of one [`IpcMailbox`] endpoint (`4 KiB`).
pub const MAILBOX_SIZE: u64 = 0x1000;

/// Register offsets for [`IpcMailbox`].
pub const MBOX_REG_TX_DATA: u64 = 0x00;
/// Read outbound word from peer FIFO.
pub const MBOX_REG_RX_DATA: u64 = 0x04;
/// Status register (`bit0=RX_NOT_EMPTY`, `bit1=TX_FULL`, `bit2=DOORBELL_PENDING`, `15:8=rx`, `23:16=tx`).
pub const MBOX_REG_STATUS: u64 = 0x08;
/// Ring peer doorbell (ORs bits into peer's pending doorbell mask).
pub const MBOX_REG_DOORBELL: u64 = 0x0c;
/// Read local doorbell mask / write-1-to-clear local doorbell bits.
pub const MBOX_REG_IRQ_ACK: u64 = 0x10;
/// Local doorbell IRQ enable (bit 0, defaults to `1`).
pub const MBOX_REG_IRQ_EN: u64 = 0x14;

/// Shared RAM window mountable onto multiple chips' [`crate::BusRouter`]s simultaneously.
#[derive(Clone, Debug)]
pub struct SharedSram {
    name: String,
    data: Arc<Mutex<Vec<u8>>>,
}

impl SharedSram {
    /// Allocate a zero-initialized shared SRAM of `size` bytes (clamped to `>= 1`).
    #[must_use]
    pub fn new(name: impl Into<String>, size: usize) -> Self {
        Self {
            name: name.into(),
            data: Arc::new(Mutex::new(vec![0u8; size.max(1)])),
        }
    }

    /// Return a cloned handle pointing to the exact same underlying backing memory.
    #[must_use]
    pub fn share(&self) -> Self {
        Self {
            name: self.name.clone(),
            data: Arc::clone(&self.data),
        }
    }

    /// Copy the full backing byte slice (for inspection or tests).
    pub fn read_all(&self) -> Result<Vec<u8>, BusError> {
        let guard = self.data.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        Ok(guard.clone())
    }

    /// Overwrite backing bytes starting at `offset`.
    pub fn write_at(&self, offset: usize, src: &[u8]) -> Result<(), BusError> {
        let mut guard = self.data.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        let end = offset
            .checked_add(src.len())
            .filter(|&e| e <= guard.len())
            .ok_or(BusError::Overflow {
                addr: offset as u64,
                size: src.len() as u64,
            })?;
        guard[offset..end].copy_from_slice(src);
        Ok(())
    }

    /// Restore the entire backing slice from `baseline` only when bytes differ (zero allocation).
    pub fn restore_if_changed(&self, baseline: &[u8]) -> Result<bool, BusError> {
        let mut guard = self.data.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        if baseline.len() != guard.len() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!("expected {} bytes, got {}", guard.len(), baseline.len()),
            });
        }
        if guard.as_slice() == baseline {
            return Ok(false);
        }
        guard.copy_from_slice(baseline);
        Ok(true)
    }
}

impl Peripheral for SharedSram {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        match self.data.lock() {
            Ok(g) => g.len() as u64,
            Err(_poisoned) => 0,
        }
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let guard = self.data.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        let start = offset as usize;
        let end = start
            .checked_add(buf.len())
            .filter(|&e| e <= guard.len())
            .ok_or(BusError::Unmapped { addr: offset })?;
        buf.copy_from_slice(&guard[start..end]);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let mut guard = self.data.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        let start = offset as usize;
        let end = start
            .checked_add(data.len())
            .filter(|&e| e <= guard.len())
            .ok_or(BusError::Unmapped { addr: offset })?;
        guard[start..end].copy_from_slice(data);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let mut guard = self.data.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        guard.fill(0);
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        self.read_all()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let mut guard = self.data.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })?;
        if data.len() != guard.len() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!("expected {} bytes, got {}", guard.len(), data.len()),
            });
        }
        guard.copy_from_slice(data);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Deterministic trace event recorded whenever either side sends a word or rings a doorbell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MailboxTraceEntry {
    /// Monotonic sequence number within the mailbox pair.
    pub seq: u64,
    /// `0` = endpoint A -> B, `1` = endpoint B -> A.
    pub from_side: u8,
    /// `true` = doorbell write, `false` = FIFO data word.
    pub is_doorbell: bool,
    /// Word value or doorbell bitmask.
    pub value: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct MailboxPairState {
    depth: usize,
    a_to_b: VecDeque<u32>,
    b_to_a: VecDeque<u32>,
    doorbell_a: u32,
    doorbell_b: u32,
    irq_en_a: bool,
    irq_en_b: bool,
    next_seq: u64,
    trace: Vec<MailboxTraceEntry>,
}

impl MailboxPairState {
    fn new(depth: usize) -> Self {
        Self {
            depth: depth.max(1),
            a_to_b: VecDeque::new(),
            b_to_a: VecDeque::new(),
            doorbell_a: 0,
            doorbell_b: 0,
            irq_en_a: true,
            irq_en_b: true,
            next_seq: 0,
            trace: Vec::new(),
        }
    }

    fn record(&mut self, from_side: u8, is_doorbell: bool, value: u32) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        if self.trace.len() < 16_384 {
            self.trace.push(MailboxTraceEntry {
                seq,
                from_side,
                is_doorbell,
                value,
            });
        }
    }
}

/// Construct a paired bidirectional `(endpoint_a, endpoint_b)` [`IpcMailbox`].
#[must_use]
pub fn ipc_mailbox_pair(
    name: &str,
    fifo_depth: usize,
    irq_a: Option<u32>,
    irq_b: Option<u32>,
) -> (IpcMailbox, IpcMailbox) {
    let state = Arc::new(Mutex::new(MailboxPairState::new(fifo_depth)));
    let a = IpcMailbox {
        name: format!("{name}-a"),
        is_side_b: false,
        irq_id: irq_a,
        state: Arc::clone(&state),
    };
    let b = IpcMailbox {
        name: format!("{name}-b"),
        is_side_b: true,
        irq_id: irq_b,
        state,
    };
    (a, b)
}

/// One endpoint of a bidirectional cross-chip IPC mailbox (FIFO + doorbell IRQ).
#[derive(Clone, Debug)]
pub struct IpcMailbox {
    name: String,
    is_side_b: bool,
    irq_id: Option<u32>,
    state: Arc<Mutex<MailboxPairState>>,
}

impl IpcMailbox {
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, MailboxPairState>, BusError> {
        self.state.lock().map_err(|err| BusError::DeviceFault {
            component: self.name.clone(),
            msg: format!("mutex poisoned: {err}"),
        })
    }

    /// Return a cloned snapshot of the deterministic mailbox trace across both endpoints.
    pub fn trace(&self) -> Result<Vec<MailboxTraceEntry>, BusError> {
        Ok(self.lock()?.trace.clone())
    }

    /// Return the current local pending doorbell bitmask.
    pub fn local_doorbell(&self) -> Result<u32, BusError> {
        let st = self.lock()?;
        Ok(if self.is_side_b {
            st.doorbell_b
        } else {
            st.doorbell_a
        })
    }

    /// Return the current peer pending doorbell bitmask.
    pub fn peer_doorbell(&self) -> Result<u32, BusError> {
        let st = self.lock()?;
        Ok(if self.is_side_b {
            st.doorbell_a
        } else {
            st.doorbell_b
        })
    }
}

impl Peripheral for IpcMailbox {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        MAILBOX_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let mut st = self.lock()?;
        let val: u32 = match offset {
            MBOX_REG_RX_DATA => {
                let rx = if self.is_side_b {
                    &mut st.a_to_b
                } else {
                    &mut st.b_to_a
                };
                rx.pop_front().unwrap_or(0)
            }
            MBOX_REG_STATUS => {
                let (rx_len, tx_len, db) = if self.is_side_b {
                    (st.a_to_b.len(), st.b_to_a.len(), st.doorbell_b)
                } else {
                    (st.b_to_a.len(), st.a_to_b.len(), st.doorbell_a)
                };
                let mut s = 0u32;
                if rx_len > 0 {
                    s |= 1 << 0;
                }
                if tx_len >= st.depth {
                    s |= 1 << 1;
                }
                if db != 0 {
                    s |= 1 << 2;
                }
                s |= ((rx_len.min(0xff)) as u32) << 8;
                s |= ((tx_len.min(0xff)) as u32) << 16;
                s
            }
            MBOX_REG_IRQ_ACK => {
                if self.is_side_b {
                    st.doorbell_b
                } else {
                    st.doorbell_a
                }
            }
            MBOX_REG_IRQ_EN => {
                if self.is_side_b {
                    u32::from(st.irq_en_b)
                } else {
                    u32::from(st.irq_en_a)
                }
            }
            _ => 0,
        };
        let raw = val.to_le_bytes();
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = raw.get(i).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let mut raw = [0u8; 4];
        for (i, &b) in data.iter().take(4).enumerate() {
            raw[i] = b;
        }
        let val = u32::from_le_bytes(raw);
        let mut st = self.lock()?;
        let side = u8::from(self.is_side_b);
        match offset {
            MBOX_REG_TX_DATA => {
                let depth = st.depth;
                let tx = if self.is_side_b {
                    &mut st.b_to_a
                } else {
                    &mut st.a_to_b
                };
                if tx.len() >= depth {
                    return Err(BusError::DeviceFault {
                        component: self.name.clone(),
                        msg: "mailbox TX FIFO full".to_string(),
                    });
                }
                tx.push_back(val);
                st.record(side, false, val);
            }
            MBOX_REG_DOORBELL => {
                if self.is_side_b {
                    st.doorbell_a |= val;
                } else {
                    st.doorbell_b |= val;
                }
                if val != 0 {
                    st.record(side, true, val);
                }
            }
            MBOX_REG_IRQ_ACK => {
                if self.is_side_b {
                    st.doorbell_b &= !val;
                } else {
                    st.doorbell_a &= !val;
                }
            }
            MBOX_REG_IRQ_EN => {
                let en = (val & 1) != 0;
                if self.is_side_b {
                    st.irq_en_b = en;
                } else {
                    st.irq_en_a = en;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        let Ok(st) = self.state.lock() else {
            return None;
        };
        let asserted = if self.is_side_b {
            st.irq_en_b && st.doorbell_b != 0
        } else {
            st.irq_en_a && st.doorbell_a != 0
        };
        if asserted { self.irq_id } else { None }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let mut st = self.lock()?;
        let depth = st.depth;
        *st = MailboxPairState::new(depth);
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let st = self.lock()?;
        postcard::to_allocvec(&*st).map_err(|e| BusError::DeviceFault {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let decoded: MailboxPairState =
            postcard::from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: e.to_string(),
            })?;
        if decoded.depth == 0 {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "mailbox depth must be >= 1".to_string(),
            });
        }
        *self.lock()? = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
