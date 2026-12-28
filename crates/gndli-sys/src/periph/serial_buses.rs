//! Clean-room deterministic serial control buses: I2C, SPI, and SPMI.
//!
//! Each bus provides a host-callable device trait and registry, a concrete in-memory device,
//! deterministic `postcard` snapshot/restore (rejecting trailing bytes), and a `4 KiB`
//! [`Peripheral`] MMIO controller aperture for guest-driven transfers.

#![forbid(unsafe_code)]

use core::any::Any;
use core::fmt;
use std::collections::{BTreeMap, VecDeque};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral, checked_end};
use crate::trust::BusTxn;

/// Default MMIO aperture size for [`I2cBus`], [`SpiBus`], and [`SpmiBus`] (`4 KiB`).
pub const SERIAL_BUS_MMIO_SIZE: u64 = 0x1000;
/// Maximum FIFO / single-transfer payload size in bytes (`4 KiB`).
pub const MAX_SERIAL_XFER_BYTES: usize = 4096;
/// Control register offset (bit 0 start, bit 1 read, bit 2 write-read, bit 3 clear FIFOs).
pub const SERIAL_REG_CTRL: u64 = 0x00;
/// Status register offset (bit 0 done, bit 1 error, bits 8..19 TX count, bits 20..31 RX count).
pub const SERIAL_REG_STATUS: u64 = 0x04;
/// Target address / chip-select / secondary-ID register offset.
pub const SERIAL_REG_TARGET: u64 = 0x08;
/// TX FIFO push register offset (low 8 bits).
pub const SERIAL_REG_TX: u64 = 0x0c;
/// RX FIFO pop register offset (low 8 bits).
pub const SERIAL_REG_RX: u64 = 0x10;
/// Expected RX transfer length register offset.
pub const SERIAL_REG_LEN: u64 = 0x14;
/// Auxiliary register offset (SPI mode `0..=3`, or SPMI 16-bit register address).
pub const SERIAL_REG_AUX: u64 = 0x18;

const CTRL_START: u32 = 1 << 0;
const CTRL_READ: u32 = 1 << 1;
const CTRL_WRITE_READ: u32 = 1 << 2;
const CTRL_CLEAR_FIFO: u32 = 1 << 3;
const STATUS_DONE: u32 = 1 << 0;
const STATUS_ERROR: u32 = 1 << 1;

/// Trait implemented by 7-bit addressable I2C peripheral devices attached to [`I2cBus`].
pub trait I2cDevice: Send + Sync + Any {
    /// Return the device's 7-bit I2C target address (`0..=0x7f`).
    fn address(&self) -> u8;
    /// Read bytes from the device into `buf`.
    fn read(&mut self, buf: &mut [u8]) -> Result<(), BusError>;
    /// Write bytes from `data` to the device.
    fn write(&mut self, data: &[u8]) -> Result<(), BusError>;
    /// Perform a combined repeated-start write of `tx` followed by a read into `rx`.
    fn write_read(&mut self, tx: &[u8], rx: &mut [u8]) -> Result<(), BusError>;
    /// Reset internal device state to power-on defaults.
    fn reset(&mut self);
    /// Serialize complete device state deterministically.
    fn snapshot(&self) -> Result<Vec<u8>, BusError>;
    /// Restore device state from bytes produced by [`Self::snapshot`].
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError>;
}

/// Concrete byte-addressed register-map I2C device (`256`-register sparse [`BTreeMap`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct I2cRegDevice {
    address: u8,
    reg_ptr: u8,
    initial_regs: BTreeMap<u8, u8>,
    regs: BTreeMap<u8, u8>,
}

impl I2cRegDevice {
    /// Create a new I2C register device at 7-bit `address` (masked to `0..=0x7f`).
    #[must_use]
    pub fn new(address: u8) -> Self {
        Self {
            address: address & 0x7f,
            reg_ptr: 0,
            initial_regs: BTreeMap::new(),
            regs: BTreeMap::new(),
        }
    }

    /// Seed an initial register value (applied immediately and restored on [`I2cDevice::reset`]).
    #[must_use]
    pub fn with_reg(mut self, reg: u8, value: u8) -> Self {
        let _prev_init = self.initial_regs.insert(reg, value);
        let _prev = self.regs.insert(reg, value);
        self
    }

    /// Set the current value of `reg`.
    pub fn set_reg(&mut self, reg: u8, value: u8) {
        let _prev = self.regs.insert(reg, value);
    }

    /// Read the current value of `reg` (defaults to `0`).
    #[must_use]
    pub fn reg(&self, reg: u8) -> u8 {
        self.regs.get(&reg).copied().unwrap_or(0)
    }
}

impl I2cDevice for I2cRegDevice {
    fn address(&self) -> u8 {
        self.address
    }

    fn read(&mut self, buf: &mut [u8]) -> Result<(), BusError> {
        for slot in buf.iter_mut() {
            *slot = self.reg(self.reg_ptr);
            self.reg_ptr = self.reg_ptr.wrapping_add(1);
        }
        Ok(())
    }

    fn write(&mut self, data: &[u8]) -> Result<(), BusError> {
        if let Some((&first, rest)) = data.split_first() {
            self.reg_ptr = first;
            for &byte in rest {
                let _prev = self.regs.insert(self.reg_ptr, byte);
                self.reg_ptr = self.reg_ptr.wrapping_add(1);
            }
        }
        Ok(())
    }

    fn write_read(&mut self, tx: &[u8], rx: &mut [u8]) -> Result<(), BusError> {
        self.write(tx)?;
        self.read(rx)
    }

    fn reset(&mut self) {
        self.reg_ptr = 0;
        self.regs = self.initial_regs.clone();
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save("i2c_reg_device", self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let decoded: Self = postcard_load("i2c_reg_device", data)?;
        if decoded.address != self.address {
            return Err(snap_err(
                "i2c_reg_device",
                format!(
                    "expected I2C address {:#x}, got {:#x}",
                    self.address, decoded.address
                ),
            ));
        }
        *self = decoded;
        Ok(())
    }
}

/// Trait implemented by chip-selected SPI target devices attached to [`SpiBus`].
pub trait SpiDevice: Send + Sync {
    /// Execute a full-duplex SPI transfer transmitting `tx` and receiving into `rx`.
    fn transfer(&mut self, tx: &[u8], rx: &mut [u8]) -> Result<(), BusError>;
    /// Reset internal device state to power-on defaults.
    fn reset(&mut self);
    /// Serialize complete device state deterministically.
    fn snapshot(&self) -> Result<Vec<u8>, BusError>;
    /// Restore device state from bytes produced by [`Self::snapshot`].
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError>;
}

/// Concrete SPI loopback or byte-buffer device for deterministic bus testing.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpiMemDevice {
    loopback: bool,
    buffer: Vec<u8>,
    cursor: usize,
    last_tx: Vec<u8>,
}

impl SpiMemDevice {
    /// Create an SPI device that echoes transmitted bytes back on MISO.
    #[must_use]
    pub fn loopback() -> Self {
        Self {
            loopback: true,
            ..Self::default()
        }
    }

    /// Create an SPI device backed by a fixed byte buffer returned sequentially on MISO.
    #[must_use]
    pub fn with_buffer(buffer: Vec<u8>) -> Self {
        Self {
            buffer,
            ..Self::default()
        }
    }

    /// Borrow the bytes transmitted in the most recent [`SpiDevice::transfer`].
    #[must_use]
    pub fn last_tx(&self) -> &[u8] {
        &self.last_tx
    }
}

impl SpiDevice for SpiMemDevice {
    fn transfer(&mut self, tx: &[u8], rx: &mut [u8]) -> Result<(), BusError> {
        self.last_tx.clear();
        self.last_tx.extend_from_slice(tx);
        for (i, slot) in rx.iter_mut().enumerate() {
            *slot = if self.loopback {
                tx.get(i).copied().unwrap_or(0)
            } else if let Some(&b) = self.buffer.get(self.cursor) {
                self.cursor = self.cursor.saturating_add(1);
                b
            } else {
                0
            };
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.cursor = 0;
        self.last_tx.clear();
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save("spi_mem_device", self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let decoded: Self = postcard_load("spi_mem_device", data)?;
        if decoded.cursor > decoded.buffer.len() {
            return Err(snap_err("spi_mem_device", "SPI buffer cursor out of range"));
        }
        *self = decoded;
        Ok(())
    }
}

/// Trait implemented by SPMI secondary devices (such as PMICs) attached to [`SpmiBus`].
pub trait SpmiDevice: Send + Sync {
    /// Read `buf.len()` consecutive extended registers starting at 16-bit `addr`.
    fn read_reg(&mut self, addr: u16, buf: &mut [u8]) -> Result<(), BusError>;
    /// Write `data` to consecutive extended registers starting at 16-bit `addr`.
    fn write_reg(&mut self, addr: u16, data: &[u8]) -> Result<(), BusError>;
    /// Reset internal device state to power-on defaults.
    fn reset(&mut self);
    /// Serialize complete device state deterministically.
    fn snapshot(&self) -> Result<Vec<u8>, BusError>;
    /// Restore device state from bytes produced by [`Self::snapshot`].
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError>;
}

/// Concrete PMIC-style sparse 16-bit register-space SPMI device.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpmiRegDevice {
    initial_regs: BTreeMap<u16, u8>,
    regs: BTreeMap<u16, u8>,
}

impl SpmiRegDevice {
    /// Create an empty SPMI register device.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Seed an initial register value (applied immediately and restored on [`SpmiDevice::reset`]).
    #[must_use]
    pub fn with_reg(mut self, addr: u16, value: u8) -> Self {
        let _prev_init = self.initial_regs.insert(addr, value);
        let _prev = self.regs.insert(addr, value);
        self
    }

    /// Set the current value of `addr`.
    pub fn set_reg(&mut self, addr: u16, value: u8) {
        let _prev = self.regs.insert(addr, value);
    }

    /// Read the current value of `addr` (defaults to `0`).
    #[must_use]
    pub fn reg(&self, addr: u16) -> u8 {
        self.regs.get(&addr).copied().unwrap_or(0)
    }
}

impl SpmiDevice for SpmiRegDevice {
    fn read_reg(&mut self, addr: u16, buf: &mut [u8]) -> Result<(), BusError> {
        check_spmi_range(addr, buf.len())?;
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = self.reg(addr + i as u16);
        }
        Ok(())
    }

    fn write_reg(&mut self, addr: u16, data: &[u8]) -> Result<(), BusError> {
        check_spmi_range(addr, data.len())?;
        for (i, &byte) in data.iter().enumerate() {
            let _prev = self.regs.insert(addr + i as u16, byte);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.regs = self.initial_regs.clone();
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard_save("spmi_reg_device", self)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        *self = postcard_load("spmi_reg_device", data)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct BusFifoState {
    status: u32,
    target: u32,
    len: u32,
    aux: u32,
    tx: VecDeque<u8>,
    rx: VecDeque<u8>,
}

impl BusFifoState {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn clear_fifos(&mut self) {
        self.tx.clear();
        self.rx.clear();
        self.status = 0;
    }

    fn finish(&mut self, res: Result<(), BusError>, rx: Option<Vec<u8>>) {
        self.status = match res {
            Ok(()) => {
                if let Some(bytes) = rx {
                    self.rx.extend(bytes);
                }
                STATUS_DONE
            }
            Err(_err) => STATUS_DONE | STATUS_ERROR,
        };
    }

    fn read_reg(&mut self, offset: u64, aux_val: u32) -> u32 {
        match offset {
            SERIAL_REG_STATUS => {
                let tx = self.tx.len().min(0xfff) as u32;
                let rx = self.rx.len().min(0xfff) as u32;
                (self.status & (STATUS_DONE | STATUS_ERROR)) | (tx << 8) | (rx << 20)
            }
            SERIAL_REG_TARGET => self.target,
            SERIAL_REG_RX => u32::from(self.rx.pop_front().unwrap_or(0)),
            SERIAL_REG_LEN => self.len,
            SERIAL_REG_AUX => aux_val,
            _ => 0,
        }
    }

    fn write_reg(&mut self, offset: u64, val: u32) {
        match offset {
            SERIAL_REG_TARGET => self.target = val,
            SERIAL_REG_TX if self.tx.len() < MAX_SERIAL_XFER_BYTES => {
                self.tx.push_back((val & 0xff) as u8)
            }
            SERIAL_REG_LEN => self.len = val.min(MAX_SERIAL_XFER_BYTES as u32),
            SERIAL_REG_AUX => self.aux = val,
            _ => {}
        }
    }

    fn validate(&self, component: &str) -> Result<(), BusError> {
        if self.tx.len() > MAX_SERIAL_XFER_BYTES || self.rx.len() > MAX_SERIAL_XFER_BYTES {
            return Err(snap_err(
                component,
                "serial bus FIFO exceeds maximum length",
            ));
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct SerialBusSnapshot {
    mode: u8,
    fifo: BusFifoState,
    devices: BTreeMap<u8, Vec<u8>>,
}

macro_rules! impl_serial_peripheral {
    ($ty:ty, $aux:expr, $on_aux:expr) => {
        impl fmt::Debug for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($ty))
                    .field("name", &self.name)
                    .field("devices", &self.devices.len())
                    .finish()
            }
        }

        impl Peripheral for $ty {
            fn name(&self) -> &str {
                &self.name
            }

            fn fidelity(&self) -> ExecutionFidelity {
                ExecutionFidelity::Behavioral
            }

            fn size(&self) -> u64 {
                SERIAL_BUS_MMIO_SIZE
            }

            fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
                check_mmio_bounds(offset, buf.len())?;
                let aux = ($aux)(self);
                write_le_u32(self.fifo.read_reg(offset, aux), buf);
                Ok(())
            }

            fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
                check_mmio_bounds(offset, data.len())?;
                let val = read_le_u32(data);
                match offset {
                    SERIAL_REG_CTRL => {
                        if (val & CTRL_CLEAR_FIFO) != 0 {
                            self.fifo.clear_fifos();
                        }
                        if (val & CTRL_START) != 0 {
                            self.execute_mmio_xfer(val);
                        }
                    }
                    SERIAL_REG_AUX => ($on_aux)(self, val),
                    _ => self.fifo.write_reg(offset, val),
                }
                Ok(())
            }

            fn reset(&mut self) -> Result<(), BusError> {
                <$ty>::reset(self);
                Ok(())
            }

            fn snapshot(&self) -> Result<Vec<u8>, BusError> {
                self.snapshot_bytes()
            }

            fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
                self.restore_bytes(data)
            }

            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
    };
}

/// Deterministic 7-bit I2C controller bus with [`Peripheral`] MMIO interface.
pub struct I2cBus {
    name: String,
    devices: BTreeMap<u8, Box<dyn I2cDevice>>,
    fifo: BusFifoState,
}

impl I2cBus {
    /// Create an empty I2C bus named `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            devices: BTreeMap::new(),
            fifo: BusFifoState::default(),
        }
    }

    /// Attach `device` at its 7-bit [`I2cDevice::address`], rejecting addresses `> 0x7f` or duplicates.
    pub fn attach(&mut self, device: Box<dyn I2cDevice>) -> Result<(), BusError> {
        let addr = device.address();
        if addr > 0x7f {
            return Err(BusError::InvalidSize {
                size: u64::from(addr),
            });
        }
        insert_unique(&mut self.devices, addr, device, "i2c")
    }

    /// Detach and return the I2C device at `addr`, if attached.
    pub fn detach(&mut self, addr: u8) -> Option<Box<dyn I2cDevice>> {
        self.devices.remove(&addr)
    }

    /// Read bytes from the I2C target at `addr`.
    pub fn read(&mut self, addr: u8, buf: &mut [u8]) -> Result<(), BusError> {
        get_device_mut(&mut self.devices, addr)?.read(buf)
    }

    /// Write bytes to the I2C target at `addr`.
    pub fn write(&mut self, addr: u8, data: &[u8]) -> Result<(), BusError> {
        get_device_mut(&mut self.devices, addr)?.write(data)
    }

    /// Perform a combined write-then-read transaction against the I2C target at `addr`.
    pub fn write_read(&mut self, addr: u8, tx: &[u8], rx: &mut [u8]) -> Result<(), BusError> {
        get_device_mut(&mut self.devices, addr)?.write_read(tx, rx)
    }

    /// Return `true` if a device is attached at 7-bit `addr`.
    #[must_use]
    pub fn has_device(&self, addr: u8) -> bool {
        self.devices.contains_key(&addr)
    }

    /// Return all attached 7-bit device addresses in ascending order.
    #[must_use]
    pub fn addresses(&self) -> Vec<u8> {
        self.devices.keys().copied().collect()
    }

    /// Reset the bus FIFO state and every attached I2C device.
    pub fn reset(&mut self) {
        self.fifo.clear();
        for dev in self.devices.values_mut() {
            dev.reset();
        }
    }

    /// Capture a deterministic snapshot of the bus state and all attached devices.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, BusError> {
        snapshot_bus(&self.name, 0, &self.fifo, &self.devices, |d| d.snapshot())
    }

    /// Restore bus and attached device state, rejecting trailing bytes or mismatched device slots.
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), BusError> {
        let snap = restore_bus(&self.name, "I2C", 0, data, &mut self.devices, |d, b| {
            d.restore(b)
        })?;
        self.fifo = snap.fifo;
        Ok(())
    }

    fn execute_mmio_xfer(&mut self, ctrl: u32) {
        let addr = (self.fifo.target & 0x7f) as u8;
        let rx_len = (self.fifo.len as usize).min(MAX_SERIAL_XFER_BYTES);
        let tx: Vec<u8> = self.fifo.tx.drain(..).collect();
        self.fifo.rx.clear();
        if (ctrl & (CTRL_WRITE_READ | CTRL_READ)) != 0 {
            let mut rx = vec![0u8; rx_len];
            let res = if (ctrl & CTRL_WRITE_READ) != 0 {
                self.write_read(addr, &tx, &mut rx)
            } else {
                self.read(addr, &mut rx)
            };
            self.fifo.finish(res, Some(rx));
        } else {
            let res = self.write(addr, &tx);
            self.fifo.finish(res, None);
        }
    }
}

impl_serial_peripheral!(I2cBus, |_s: &Self| 0u32, |_s: &mut Self, _v: u32| {});

/// Deterministic SPI controller bus keyed by chip-select (`cs`) with [`Peripheral`] MMIO.
pub struct SpiBus {
    name: String,
    devices: BTreeMap<u8, Box<dyn SpiDevice>>,
    mode: u8,
    fifo: BusFifoState,
}

impl SpiBus {
    /// Create an empty SPI bus in mode `0` (`CPOL=0, CPHA=0`).
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            devices: BTreeMap::new(),
            mode: 0,
            fifo: BusFifoState::default(),
        }
    }

    /// Attach `device` on chip-select line `cs`, rejecting duplicates.
    pub fn attach(&mut self, cs: u8, device: Box<dyn SpiDevice>) -> Result<(), BusError> {
        insert_unique(&mut self.devices, cs, device, "spi")
    }

    /// Detach and return the SPI device on chip-select `cs`, if attached.
    pub fn detach(&mut self, cs: u8) -> Option<Box<dyn SpiDevice>> {
        self.devices.remove(&cs)
    }

    /// Return the active SPI clock mode (`0..=3`).
    #[must_use]
    pub const fn mode(&self) -> u8 {
        self.mode
    }

    /// Configure the SPI clock mode (`0..=3`), rejecting values `> 3`.
    pub fn set_mode(&mut self, mode: u8) -> Result<(), BusError> {
        if mode > 3 {
            return Err(BusError::InvalidSize {
                size: u64::from(mode),
            });
        }
        self.mode = mode;
        Ok(())
    }

    /// Perform a full-duplex SPI transfer with the device on chip-select `cs`.
    pub fn transfer(&mut self, cs: u8, tx: &[u8], rx: &mut [u8]) -> Result<(), BusError> {
        get_device_mut(&mut self.devices, cs)?.transfer(tx, rx)
    }

    /// Reset SPI mode, FIFOs, and all attached devices.
    pub fn reset(&mut self) {
        self.mode = 0;
        self.fifo.clear();
        for dev in self.devices.values_mut() {
            dev.reset();
        }
    }

    /// Capture a deterministic snapshot of the SPI bus and all attached devices.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, BusError> {
        snapshot_bus(&self.name, self.mode, &self.fifo, &self.devices, |d| {
            d.snapshot()
        })
    }

    /// Restore SPI bus and device state, rejecting trailing bytes, invalid mode, or slot mismatch.
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), BusError> {
        let snap = restore_bus(&self.name, "SPI", 3, data, &mut self.devices, |d, b| {
            d.restore(b)
        })?;
        self.mode = snap.mode;
        self.fifo = snap.fifo;
        Ok(())
    }

    fn execute_mmio_xfer(&mut self, _ctrl: u32) {
        let cs = (self.fifo.target & 0xff) as u8;
        let tx: Vec<u8> = self.fifo.tx.drain(..).collect();
        let rx_len = if self.fifo.len == 0 {
            tx.len()
        } else {
            (self.fifo.len as usize).min(MAX_SERIAL_XFER_BYTES)
        };
        let mut rx = vec![0u8; rx_len];
        self.fifo.rx.clear();
        let res = self.transfer(cs, &tx, &mut rx);
        self.fifo.finish(res, Some(rx));
    }
}

impl_serial_peripheral!(
    SpiBus,
    |s: &Self| u32::from(s.mode),
    |s: &mut Self, val: u32| {
        if val <= 3 {
            s.mode = val as u8;
        } else {
            s.fifo.status |= STATUS_ERROR;
        }
    }
);

/// Deterministic SPMI controller bus keyed by 4-bit secondary ID (`sid` `0..=15`).
pub struct SpmiBus {
    name: String,
    devices: BTreeMap<u8, Box<dyn SpmiDevice>>,
    fifo: BusFifoState,
}

impl SpmiBus {
    /// Create an empty SPMI bus named `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            devices: BTreeMap::new(),
            fifo: BusFifoState::default(),
        }
    }

    /// Attach `device` at 4-bit `sid` (`0..=15`), rejecting out-of-range IDs or duplicates.
    pub fn attach(&mut self, sid: u8, device: Box<dyn SpmiDevice>) -> Result<(), BusError> {
        if sid > 15 {
            return Err(BusError::InvalidSize {
                size: u64::from(sid),
            });
        }
        insert_unique(&mut self.devices, sid, device, "spmi")
    }

    /// Detach and return the SPMI device at `sid`, if attached.
    pub fn detach(&mut self, sid: u8) -> Option<Box<dyn SpmiDevice>> {
        self.devices.remove(&sid)
    }

    /// Perform an extended register read from `(sid, addr)` into `buf`.
    pub fn ext_reg_read(&mut self, sid: u8, addr: u16, buf: &mut [u8]) -> Result<(), BusError> {
        get_device_mut(&mut self.devices, sid)?.read_reg(addr, buf)
    }

    /// Perform an extended register write of `data` to `(sid, addr)`.
    pub fn ext_reg_write(&mut self, sid: u8, addr: u16, data: &[u8]) -> Result<(), BusError> {
        get_device_mut(&mut self.devices, sid)?.write_reg(addr, data)
    }

    /// Reset bus FIFOs and all attached SPMI devices.
    pub fn reset(&mut self) {
        self.fifo.clear();
        for dev in self.devices.values_mut() {
            dev.reset();
        }
    }

    /// Capture a deterministic snapshot of the SPMI bus and all attached devices.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, BusError> {
        snapshot_bus(&self.name, 0, &self.fifo, &self.devices, |d| d.snapshot())
    }

    /// Restore SPMI bus and device state, rejecting trailing bytes or mismatched device slots.
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), BusError> {
        let snap = restore_bus(&self.name, "SPMI", 0, data, &mut self.devices, |d, b| {
            d.restore(b)
        })?;
        self.fifo = snap.fifo;
        Ok(())
    }

    fn execute_mmio_xfer(&mut self, ctrl: u32) {
        let sid = (self.fifo.target & 0x0f) as u8;
        let reg = (self.fifo.aux & 0xffff) as u16;
        self.fifo.rx.clear();
        if (ctrl & CTRL_READ) != 0 {
            let mut rx = vec![0u8; (self.fifo.len as usize).min(MAX_SERIAL_XFER_BYTES)];
            let res = self.ext_reg_read(sid, reg, &mut rx);
            self.fifo.finish(res, Some(rx));
        } else {
            let tx: Vec<u8> = self.fifo.tx.drain(..).collect();
            let res = self.ext_reg_write(sid, reg, &tx);
            self.fifo.finish(res, None);
        }
    }
}

impl_serial_peripheral!(SpmiBus, |s: &Self| s.fifo.aux, |s: &mut Self, val: u32| s
    .fifo
    .aux =
    val);

fn insert_unique<T>(
    map: &mut BTreeMap<u8, T>,
    key: u8,
    val: T,
    prefix: &str,
) -> Result<(), BusError> {
    if map.contains_key(&key) {
        return Err(BusError::Overlap {
            start: u64::from(key),
            size: 1,
            existing: format!("{prefix}@{key:#x}"),
        });
    }
    let _prev = map.insert(key, val);
    Ok(())
}

fn get_device_mut<T>(map: &mut BTreeMap<u8, T>, key: u8) -> Result<&mut T, BusError> {
    map.get_mut(&key).ok_or(BusError::Unmapped {
        addr: u64::from(key),
    })
}

fn check_spmi_range(addr: u16, len: usize) -> Result<(), BusError> {
    if len > 0x1_0000
        || u32::from(addr)
            .checked_add(len as u32)
            .is_none_or(|e| e > 0x1_0000)
    {
        return Err(BusError::Overflow {
            addr: u64::from(addr),
            size: len as u64,
        });
    }
    Ok(())
}

fn check_mmio_bounds(offset: u64, len: usize) -> Result<(), BusError> {
    if checked_end(offset, len as u64)? > SERIAL_BUS_MMIO_SIZE {
        return Err(BusError::Unmapped { addr: offset });
    }
    Ok(())
}

fn snapshot_bus<T>(
    name: &str,
    mode: u8,
    fifo: &BusFifoState,
    devices: &BTreeMap<u8, T>,
    save: impl Fn(&T) -> Result<Vec<u8>, BusError>,
) -> Result<Vec<u8>, BusError> {
    let mut blobs = BTreeMap::new();
    for (&slot, dev) in devices {
        let _prev = blobs.insert(slot, save(dev)?);
    }
    postcard_save(
        name,
        &SerialBusSnapshot {
            mode,
            fifo: fifo.clone(),
            devices: blobs,
        },
    )
}

fn restore_bus<T>(
    name: &str,
    kind: &str,
    max_mode: u8,
    data: &[u8],
    devices: &mut BTreeMap<u8, T>,
    load: impl Fn(&mut T, &[u8]) -> Result<(), BusError>,
) -> Result<SerialBusSnapshot, BusError> {
    let snap: SerialBusSnapshot = postcard_load(name, data)?;
    if snap.mode > max_mode {
        return Err(snap_err(name, format!("invalid {kind} mode {}", snap.mode)));
    }
    snap.fifo.validate(name)?;
    if !devices.keys().eq(snap.devices.keys()) {
        return Err(snap_err(
            name,
            format!("{kind} snapshot device slots mismatch"),
        ));
    }
    for (&slot, dev) in devices.iter_mut() {
        if let Some(blob) = snap.devices.get(&slot) {
            load(dev, blob)?;
        }
    }
    Ok(snap)
}

fn snap_err(component: &str, msg: impl Into<String>) -> BusError {
    BusError::SnapshotCorrupt {
        component: component.to_string(),
        msg: msg.into(),
    }
}

fn postcard_save<T: Serialize>(name: &str, val: &T) -> Result<Vec<u8>, BusError> {
    postcard::to_allocvec(val).map_err(|err| snap_err(name, err.to_string()))
}

fn postcard_load<T: for<'de> Deserialize<'de>>(name: &str, data: &[u8]) -> Result<T, BusError> {
    let (decoded, trailing): (T, &[u8]) =
        postcard::take_from_bytes(data).map_err(|err| snap_err(name, err.to_string()))?;
    if !trailing.is_empty() {
        return Err(snap_err(name, "trailing bytes in serial bus snapshot"));
    }
    Ok(decoded)
}

fn read_le_u32(data: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    let n = data.len().min(4);
    raw[..n].copy_from_slice(&data[..n]);
    u32::from_le_bytes(raw)
}

fn write_le_u32(val: u32, buf: &mut [u8]) {
    let raw = val.to_le_bytes();
    let n = buf.len().min(4);
    buf[..n].copy_from_slice(&raw[..n]);
    if n < buf.len() {
        buf[n..].fill(0);
    }
}
