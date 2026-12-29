//! Clean-room ARM PL011 and NS16550 UART peripherals with TX capture and RX FIFO injection.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::VecDeque;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::trust::BusTxn;

/// Default MMIO aperture size of [`Pl011Uart`] (`4 KiB`).
pub const PL011_SIZE: u64 = 0x1000;

/// Default MMIO aperture size of [`Uart16550`] (`4 KiB`).
pub const UART16550_SIZE: u64 = 0x1000;

const DEFAULT_FIFO_DEPTH: usize = 64;

const PL011_FR_RXFE: u32 = 1 << 4;
const PL011_FR_TXFE: u32 = 1 << 7;
const PL011_INT_RX: u32 = 1 << 4;
const PL011_INT_TX: u32 = 1 << 5;

/// Drain up to `max_bytes` leading bytes from `buf`, leaving any unread tail buffered.
pub(crate) fn drain_vec_up_to(buf: &mut Vec<u8>, max_bytes: usize) -> Vec<u8> {
    if max_bytes == 0 || buf.is_empty() {
        return Vec::new();
    }
    if max_bytes >= buf.len() {
        return std::mem::take(buf);
    }
    buf.drain(..max_bytes).collect()
}

/// ARM PrimeCell PL011 UART peripheral.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pl011Uart {
    name: String,
    irq_id: Option<u32>,
    cr: u32,
    lcr_h: u32,
    ibrd: u32,
    fbrd: u32,
    ifls: u32,
    imsc: u32,
    ris: u32,
    rsr: u32,
    fifo_depth: usize,
    rx_fifo: VecDeque<u8>,
    tx_log: Vec<u8>,
}

impl Default for Pl011Uart {
    fn default() -> Self {
        Self::new("pl011", Some(33))
    }
}

impl Pl011Uart {
    /// Create a new enabled PL011 UART (TXE/RXE/UARTEN set for zero-boilerplate bare-metal output).
    #[must_use]
    pub fn new(name: impl Into<String>, irq_id: Option<u32>) -> Self {
        Self {
            name: name.into(),
            irq_id,
            cr: 0x0301, // TXE | RXE | UARTEN
            lcr_h: 0,
            ibrd: 0,
            fbrd: 0,
            ifls: 0x12,
            imsc: 0,
            ris: PL011_INT_TX,
            rsr: 0,
            fifo_depth: DEFAULT_FIFO_DEPTH,
            rx_fifo: VecDeque::new(),
            tx_log: Vec::new(),
        }
    }

    /// Push bytes into the RX FIFO for the guest to read via `UARTDR`.
    pub fn push_rx(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.rx_fifo.len() < self.fifo_depth {
                self.rx_fifo.push_back(b);
            }
        }
        if !self.rx_fifo.is_empty() {
            self.ris |= PL011_INT_RX;
        }
    }

    /// Return the number of unread bytes currently buffered in the RX FIFO.
    #[must_use]
    pub fn rx_len(&self) -> usize {
        self.rx_fifo.len()
    }

    /// Return the configured RX FIFO byte capacity.
    #[must_use]
    pub const fn rx_capacity(&self) -> usize {
        self.fifo_depth
    }

    /// Borrow all captured TX bytes transmitted by the guest.
    #[must_use]
    pub fn tx_bytes(&self) -> &[u8] {
        &self.tx_log
    }

    /// Return captured TX bytes as a lossy UTF-8 string.
    #[must_use]
    pub fn tx_string(&self) -> String {
        String::from_utf8_lossy(&self.tx_log).into_owned()
    }

    /// Drain and return all captured TX bytes.
    pub fn take_tx(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.tx_log)
    }

    /// Drain and return up to `max_bytes` leading captured TX bytes, leaving any remaining bytes
    /// buffered for subsequent reads.
    pub fn take_tx_up_to(&mut self, max_bytes: usize) -> Vec<u8> {
        drain_vec_up_to(&mut self.tx_log, max_bytes)
    }

    /// Return the current masked interrupt status (`UARTRIS & UARTIMSC`).
    #[must_use]
    pub const fn mis(&self) -> u32 {
        self.ris & self.imsc
    }
}

impl Peripheral for Pl011Uart {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        PL011_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u32 = match offset {
            0x000 => {
                let byte = self.rx_fifo.pop_front().unwrap_or(0);
                if self.rx_fifo.is_empty() {
                    self.ris &= !PL011_INT_RX;
                }
                u32::from(byte)
            }
            0x004 => self.rsr,
            0x018 => {
                let mut fr = PL011_FR_TXFE;
                if self.rx_fifo.is_empty() {
                    fr |= PL011_FR_RXFE;
                }
                fr
            }
            0x024 => self.ibrd,
            0x028 => self.fbrd,
            0x02c => self.lcr_h,
            0x030 => self.cr,
            0x034 => self.ifls,
            0x038 => self.imsc,
            0x03c => self.ris,
            0x040 => self.mis(),
            // Standard PrimeCell PL011 peripheral/PCell identification registers.
            0xfe0 => 0x11,
            0xfe4 => 0x10,
            0xfe8 => 0x14,
            0xfec => 0x00,
            0xff0 => 0x0d,
            0xff4 => 0xf0,
            0xff8 => 0x05,
            0xffc => 0xb1,
            _ => 0,
        };
        write_le_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let val = read_le_u32(data);
        match offset {
            0x000 => {
                self.tx_log.push((val & 0xff) as u8);
                self.ris |= PL011_INT_TX;
            }
            0x004 => self.rsr = 0,
            0x024 => self.ibrd = val & 0xffff,
            0x028 => self.fbrd = val & 0x3f,
            0x02c => self.lcr_h = val & 0xff,
            0x030 => self.cr = val & 0xffff,
            0x034 => self.ifls = val & 0x3f,
            0x038 => self.imsc = val & 0x07ff,
            0x044 => self.ris &= !val,
            _ => {}
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        if self.mis() != 0 { self.irq_id } else { None }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.cr = 0x0301;
        self.lcr_h = 0;
        self.ibrd = 0;
        self.fbrd = 0;
        self.ifls = 0x12;
        self.imsc = 0;
        self.ris = PL011_INT_TX;
        self.rsr = 0;
        self.rx_fifo.clear();
        self.tx_log.clear();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::DeviceFault {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let decoded: Self = postcard::from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: e.to_string(),
        })?;
        if decoded.fifo_depth == 0 || decoded.fifo_depth > 65_536 {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!("invalid PL011 fifo_depth {}", decoded.fifo_depth),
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

const LSR_DR: u8 = 1 << 0;
const LSR_THRE: u8 = 1 << 5;
const LSR_TEMT: u8 = 1 << 6;
const LCR_DLAB: u8 = 1 << 7;
const IER_ERBFI: u8 = 1 << 0;
const IER_ETBEI: u8 = 1 << 1;

/// NS16550A-compatible UART peripheral (used on `x86` and `riscv64` `virt` boards).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Uart16550 {
    name: String,
    irq_id: Option<u32>,
    reg_shift: u8,
    ier: u8,
    fcr: u8,
    lcr: u8,
    mcr: u8,
    msr: u8,
    scr: u8,
    dll: u8,
    dlm: u8,
    fifo_depth: usize,
    rx_fifo: VecDeque<u8>,
    tx_log: Vec<u8>,
}

impl Default for Uart16550 {
    fn default() -> Self {
        Self::new("uart16550", Some(10))
    }
}

impl Uart16550 {
    /// Create a new 16550 UART with byte-stride registers (`reg_shift = 0`).
    #[must_use]
    pub fn new(name: impl Into<String>, irq_id: Option<u32>) -> Self {
        Self {
            name: name.into(),
            irq_id,
            reg_shift: 0,
            ier: 0,
            fcr: 0,
            lcr: 0x03, // 8N1
            mcr: 0,
            msr: 0xb0,
            scr: 0,
            dll: 0,
            dlm: 0,
            fifo_depth: DEFAULT_FIFO_DEPTH,
            rx_fifo: VecDeque::new(),
            tx_log: Vec::new(),
        }
    }

    /// Set the register address shift (`0` = 1-byte stride, `2` = 4-byte stride).
    pub fn set_reg_shift(&mut self, shift: u8) {
        self.reg_shift = shift.min(3);
    }

    /// Push bytes into the RX FIFO for guest reading via `RBR`.
    pub fn push_rx(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.rx_fifo.len() < self.fifo_depth {
                self.rx_fifo.push_back(b);
            }
        }
    }

    /// Return the number of unread bytes currently buffered in the RX FIFO.
    #[must_use]
    pub fn rx_len(&self) -> usize {
        self.rx_fifo.len()
    }

    /// Return the configured RX FIFO byte capacity.
    #[must_use]
    pub const fn rx_capacity(&self) -> usize {
        self.fifo_depth
    }

    /// Borrow all captured TX bytes.
    #[must_use]
    pub fn tx_bytes(&self) -> &[u8] {
        &self.tx_log
    }

    /// Return captured TX bytes as a lossy UTF-8 string.
    #[must_use]
    pub fn tx_string(&self) -> String {
        String::from_utf8_lossy(&self.tx_log).into_owned()
    }

    /// Drain and return all captured TX bytes.
    pub fn take_tx(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.tx_log)
    }

    /// Drain and return up to `max_bytes` leading captured TX bytes, leaving any remaining bytes
    /// buffered for subsequent reads.
    pub fn take_tx_up_to(&mut self, max_bytes: usize) -> Vec<u8> {
        drain_vec_up_to(&mut self.tx_log, max_bytes)
    }

    fn compute_iir(&self) -> u8 {
        let fifo_bits = if (self.fcr & 1) != 0 { 0xc0 } else { 0 };
        if (self.ier & IER_ERBFI) != 0 && !self.rx_fifo.is_empty() {
            fifo_bits | 0x04 // Received Data Available
        } else if (self.ier & IER_ETBEI) != 0 {
            fifo_bits | 0x02 // Transmitter Holding Register Empty
        } else {
            fifo_bits | 0x01 // No interrupt pending
        }
    }
}

impl Peripheral for Uart16550 {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        UART16550_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let reg = offset >> self.reg_shift;
        let dlab = (self.lcr & LCR_DLAB) != 0;
        let val: u8 = match reg {
            0 if dlab => self.dll,
            0 => self.rx_fifo.pop_front().unwrap_or(0),
            1 if dlab => self.dlm,
            1 => self.ier,
            2 => self.compute_iir(),
            3 => self.lcr,
            4 => self.mcr,
            5 => {
                let mut lsr = LSR_THRE | LSR_TEMT;
                if !self.rx_fifo.is_empty() {
                    lsr |= LSR_DR;
                }
                lsr
            }
            6 => self.msr,
            7 => self.scr,
            _ => 0,
        };
        write_le_u32(u32::from(val), buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let Some(&byte) = data.first() else {
            return Ok(());
        };
        let reg = offset >> self.reg_shift;
        let dlab = (self.lcr & LCR_DLAB) != 0;
        match reg {
            0 if dlab => self.dll = byte,
            0 => self.tx_log.push(byte),
            1 if dlab => self.dlm = byte,
            1 => self.ier = byte & 0x0f,
            2 => {
                self.fcr = byte;
                if (byte & 0x02) != 0 {
                    self.rx_fifo.clear();
                }
            }
            3 => self.lcr = byte,
            4 => self.mcr = byte & 0x1f,
            7 => self.scr = byte,
            _ => {}
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        if (self.compute_iir() & 1) == 0 {
            self.irq_id
        } else {
            None
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.ier = 0;
        self.fcr = 0;
        self.lcr = 0x03;
        self.mcr = 0;
        self.msr = 0xb0;
        self.scr = 0;
        self.dll = 0;
        self.dlm = 0;
        self.rx_fifo.clear();
        self.tx_log.clear();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::DeviceFault {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let decoded: Self = postcard::from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: e.to_string(),
        })?;
        if decoded.fifo_depth == 0 || decoded.fifo_depth > 65_536 {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!("invalid UART16550 fifo_depth {}", decoded.fifo_depth),
            });
        }
        if decoded.reg_shift > 3 {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "invalid UART16550 reg_shift {} (must be <= 3)",
                    decoded.reg_shift
                ),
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

fn read_le_u32(data: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    for (i, &b) in data.iter().take(4).enumerate() {
        raw[i] = b;
    }
    u32::from_le_bytes(raw)
}

fn write_le_u32(val: u32, buf: &mut [u8]) {
    let raw = val.to_le_bytes();
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = raw.get(i).copied().unwrap_or(0);
    }
}
