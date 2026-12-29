//! Clean-room banked GPIO controller peripheral (up to 256 pins in 32-pin banks).
//!
//! Supports per-pin direction, edge/level interrupt triggers, W1C interrupt status, bounded
//! event logging, live host callbacks, and deterministic snapshot/restore preserving callbacks.

#![forbid(unsafe_code)]

use core::any::Any;
use core::fmt;
use std::collections::VecDeque;
use std::sync::Arc;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral, checked_end};
use crate::trust::BusTxn;

/// MMIO aperture size of [`GpioController`] (`4 KiB`).
pub const GPIO_MMIO_SIZE: u64 = 0x1000;

/// Maximum number of pins supported by one [`GpioController`] (`256`).
pub const GPIO_MAX_PINS: u32 = 256;

/// Number of pins grouped into each 32-bit MMIO bank register (`32`).
pub const GPIO_PINS_PER_BANK: u32 = 32;

/// Number of 32-pin MMIO banks (`8`).
pub const GPIO_MAX_BANKS: usize = 8;

/// Base offset of per-bank direction registers (`1` = output, `0` = input).
pub const GPIO_REG_DIR_BASE: u64 = 0x000;
/// Base offset of per-bank input level registers (read-only).
pub const GPIO_REG_IN_BASE: u64 = 0x020;
/// Base offset of per-bank output level registers.
pub const GPIO_REG_OUT_BASE: u64 = 0x040;
/// Base offset of per-bank output write-1-to-set registers.
pub const GPIO_REG_OUT_SET_BASE: u64 = 0x060;
/// Base offset of per-bank output write-1-to-clear registers.
pub const GPIO_REG_OUT_CLR_BASE: u64 = 0x080;
/// Base offset of per-bank interrupt enable mask registers.
pub const GPIO_REG_IRQ_EN_BASE: u64 = 0x0a0;
/// Base offset of per-bank write-1-to-clear interrupt status registers.
pub const GPIO_REG_IRQ_STATUS_BASE: u64 = 0x0c0;

const MAX_GPIO_EVENTS: usize = 4096;

/// Callback invoked when a GPIO pin changes state or asserts an interrupt.
pub type GpioCallback = Arc<dyn Fn(GpioPinEvent) + Send + Sync>;

/// Configured direction of a single GPIO pin.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum GpioPinDir {
    /// Pin is driven externally as an input.
    #[default]
    Input,
    /// Pin is driven by software as an output.
    Output,
}

/// Interrupt trigger mode for a single GPIO input pin.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum GpioTrigger {
    /// Interrupt generation disabled for this pin.
    #[default]
    None,
    /// Trigger on a low-to-high (`0 -> 1`) transition.
    Rising,
    /// Trigger on a high-to-low (`1 -> 0`) transition.
    Falling,
    /// Trigger on either rising or falling edge.
    Both,
    /// Trigger while the pin input level is high (`1`).
    High,
    /// Trigger while the pin input level is low (`0`).
    Low,
}

/// Recorded GPIO pin state transition or interrupt assertion event.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct GpioPinEvent {
    /// Zero-based GPIO pin index.
    pub pin: u32,
    /// Current logical pin level (`true` = high, `false` = low).
    pub high: bool,
    /// `true` if this transition latched/asserted the pin's interrupt status bit.
    pub irq_asserted: bool,
}

/// Banked GPIO controller supporting `1..=256` pins across up to 8 32-bit MMIO banks.
#[derive(Clone, Serialize, Deserialize)]
pub struct GpioController {
    name: String,
    num_pins: u32,
    directions: Vec<GpioPinDir>,
    input_levels: Vec<bool>,
    output_levels: Vec<bool>,
    triggers: Vec<GpioTrigger>,
    irq_mask: [u32; GPIO_MAX_BANKS],
    irq_status: [u32; GPIO_MAX_BANKS],
    irq_id: Option<u32>,
    events: VecDeque<GpioPinEvent>,
    #[serde(skip)]
    callback: Option<GpioCallback>,
}

impl fmt::Debug for GpioController {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpioController")
            .field("name", &self.name)
            .field("num_pins", &self.num_pins)
            .field("irq_id", &self.irq_id)
            .field("events", &self.events.len())
            .finish()
    }
}

impl GpioController {
    /// Create a reset GPIO controller with `num_pins` pins (clamped to `1..=256`).
    #[must_use]
    pub fn new(name: impl Into<String>, num_pins: u32, irq_id: Option<u32>) -> Self {
        let count = num_pins.clamp(1, GPIO_MAX_PINS);
        let n = count as usize;
        Self {
            name: name.into(),
            num_pins: count,
            directions: vec![GpioPinDir::Input; n],
            input_levels: vec![false; n],
            output_levels: vec![false; n],
            triggers: vec![GpioTrigger::None; n],
            irq_mask: [0; GPIO_MAX_BANKS],
            irq_status: [0; GPIO_MAX_BANKS],
            irq_id,
            events: VecDeque::new(),
            callback: None,
        }
    }

    /// Return the number of implemented GPIO pins (`1..=256`).
    #[must_use]
    pub const fn num_pins(&self) -> u32 {
        self.num_pins
    }

    /// Configure the direction of `pin` (out-of-range pins are ignored).
    pub fn set_direction(&mut self, pin: u32, dir: GpioPinDir) {
        if let Some(slot) = self.directions.get_mut(pin as usize) {
            *slot = dir;
        }
    }

    /// Return the configured direction of `pin` (defaults to [`GpioPinDir::Input`] if out of range).
    #[must_use]
    pub fn direction(&self, pin: u32) -> GpioPinDir {
        self.directions
            .get(pin as usize)
            .copied()
            .unwrap_or(GpioPinDir::Input)
    }

    /// Configure the interrupt trigger mode of `pin` (out-of-range pins are ignored).
    pub fn set_trigger(&mut self, pin: u32, trigger: GpioTrigger) {
        if let Some(slot) = self.triggers.get_mut(pin as usize) {
            *slot = trigger;
        }
    }

    /// Enable or disable interrupt delivery for `pin` (out-of-range pins are ignored).
    pub fn set_irq_enabled(&mut self, pin: u32, enabled: bool) {
        if pin >= self.num_pins {
            return;
        }
        let bank = (pin / GPIO_PINS_PER_BANK) as usize;
        let bit = 1u32 << (pin % GPIO_PINS_PER_BANK);
        if enabled {
            self.irq_mask[bank] |= bit;
        } else {
            self.irq_mask[bank] &= !bit;
        }
    }

    /// Return `true` if interrupt delivery is enabled for `pin`.
    #[must_use]
    pub fn is_irq_enabled(&self, pin: u32) -> bool {
        if pin >= self.num_pins {
            return false;
        }
        let bank = (pin / GPIO_PINS_PER_BANK) as usize;
        let bit = 1u32 << (pin % GPIO_PINS_PER_BANK);
        (self.irq_mask[bank] & bit) != 0
    }

    /// Drive the output latch of `pin` to `high`.
    ///
    /// Returns `true` if `pin` is in range and its output level changed.
    pub fn set_output(&mut self, pin: u32, high: bool) -> bool {
        let Some(slot) = self.output_levels.get_mut(pin as usize) else {
            return false;
        };
        let changed = *slot != high;
        *slot = high;
        if changed && self.directions[pin as usize] == GpioPinDir::Output {
            self.emit_event(GpioPinEvent {
                pin,
                high,
                irq_asserted: false,
            });
        }
        changed
    }

    /// Drive the external input level of `pin` to `high`, latching an IRQ and emitting an event
    /// whenever the configured [`GpioTrigger`] matches.
    ///
    /// Returns `true` if an interrupt was asserted for `pin`.
    pub fn set_input(&mut self, pin: u32, high: bool) -> bool {
        let idx = pin as usize;
        if idx >= self.input_levels.len() {
            return false;
        }
        let prev = self.input_levels[idx];
        self.input_levels[idx] = high;
        let trigger = self.triggers[idx];
        let matched = match trigger {
            GpioTrigger::None => false,
            GpioTrigger::Rising => !prev && high,
            GpioTrigger::Falling => prev && !high,
            GpioTrigger::Both => prev != high,
            GpioTrigger::High => high,
            GpioTrigger::Low => !high,
        };
        let mut irq_asserted = false;
        if matched && self.directions[idx] == GpioPinDir::Input {
            let bank = (pin / GPIO_PINS_PER_BANK) as usize;
            let bit = 1u32 << (pin % GPIO_PINS_PER_BANK);
            self.irq_status[bank] |= bit;
            irq_asserted = (self.irq_mask[bank] & bit) != 0;
        }
        if prev != high || irq_asserted {
            self.emit_event(GpioPinEvent {
                pin,
                high,
                irq_asserted,
            });
        }
        irq_asserted
    }

    /// Return the current logical level of `pin` (output latch for outputs, input level for inputs).
    #[must_use]
    pub fn pin_level(&self, pin: u32) -> bool {
        let idx = pin as usize;
        match self.directions.get(idx).copied() {
            Some(GpioPinDir::Output) => self.output_levels[idx],
            Some(GpioPinDir::Input) => self.input_levels[idx],
            None => false,
        }
    }

    /// Return the combined latched interrupt status bits for pins `0..64` (banks 0 and 1).
    #[must_use]
    pub const fn irq_status(&self) -> u64 {
        (self.irq_status[0] as u64) | ((self.irq_status[1] as u64) << 32)
    }

    /// Return the 32-bit latched interrupt status word for `bank` (`0..8`).
    #[must_use]
    pub fn irq_status_bank(&self, bank: usize) -> u32 {
        self.irq_status.get(bank).copied().unwrap_or(0)
    }

    /// Clear the latched interrupt status bit for `pin`.
    pub fn clear_irq(&mut self, pin: u32) {
        if pin >= self.num_pins {
            return;
        }
        let bank = (pin / GPIO_PINS_PER_BANK) as usize;
        let bit = 1u32 << (pin % GPIO_PINS_PER_BANK);
        self.irq_status[bank] &= !bit;
    }

    /// Drain all queued [`GpioPinEvent`]s in FIFO order.
    pub fn drain_events(&mut self) -> Vec<GpioPinEvent> {
        self.events.drain(..).collect()
    }

    /// Install or clear the live callback invoked on pin events (preserved across `restore`).
    pub fn set_callback(&mut self, callback: Option<GpioCallback>) {
        self.callback = callback;
    }

    fn emit_event(&mut self, event: GpioPinEvent) {
        if self.events.len() >= MAX_GPIO_EVENTS {
            let _evicted = self.events.pop_front();
        }
        self.events.push_back(event);
        if let Some(cb) = &self.callback {
            cb(event);
        }
    }

    fn bank_valid_mask(&self, bank: usize) -> u32 {
        let start = (bank as u32) * GPIO_PINS_PER_BANK;
        if start >= self.num_pins {
            return 0;
        }
        let rem = self.num_pins - start;
        if rem >= GPIO_PINS_PER_BANK {
            u32::MAX
        } else {
            (1u32 << rem) - 1
        }
    }

    fn read_bank_dir(&self, bank: usize) -> u32 {
        let start = (bank as u32) * GPIO_PINS_PER_BANK;
        let mut word = 0u32;
        for bit in 0..GPIO_PINS_PER_BANK {
            let pin = start + bit;
            if pin >= self.num_pins {
                break;
            }
            if self.directions[pin as usize] == GpioPinDir::Output {
                word |= 1u32 << bit;
            }
        }
        word
    }

    fn write_bank_dir(&mut self, bank: usize, val: u32) {
        let start = (bank as u32) * GPIO_PINS_PER_BANK;
        for bit in 0..GPIO_PINS_PER_BANK {
            let pin = start + bit;
            if pin >= self.num_pins {
                break;
            }
            self.directions[pin as usize] = if ((val >> bit) & 1) != 0 {
                GpioPinDir::Output
            } else {
                GpioPinDir::Input
            };
        }
    }

    fn read_bank_levels(&self, bank: usize, output: bool) -> u32 {
        let start = (bank as u32) * GPIO_PINS_PER_BANK;
        let mut word = 0u32;
        for bit in 0..GPIO_PINS_PER_BANK {
            let pin = start + bit;
            if pin >= self.num_pins {
                break;
            }
            let high = if output {
                self.output_levels[pin as usize]
            } else {
                self.pin_level(pin)
            };
            if high {
                word |= 1u32 << bit;
            }
        }
        word
    }

    fn write_bank_out(&mut self, bank: usize, val: u32) {
        let start = (bank as u32) * GPIO_PINS_PER_BANK;
        for bit in 0..GPIO_PINS_PER_BANK {
            let pin = start + bit;
            if pin >= self.num_pins {
                break;
            }
            let _changed = self.set_output(pin, ((val >> bit) & 1) != 0);
        }
    }
}

impl Peripheral for GpioController {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        GPIO_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let end = checked_end(offset, buf.len() as u64)?;
        if end > GPIO_MMIO_SIZE {
            return Err(BusError::Unmapped { addr: offset });
        }
        let val = if let Some(bank) = bank_index(offset, GPIO_REG_DIR_BASE) {
            self.read_bank_dir(bank)
        } else if let Some(bank) = bank_index(offset, GPIO_REG_IN_BASE) {
            self.read_bank_levels(bank, false)
        } else if let Some(bank) = bank_index(offset, GPIO_REG_OUT_BASE) {
            self.read_bank_levels(bank, true)
        } else if let Some(bank) = bank_index(offset, GPIO_REG_IRQ_EN_BASE) {
            self.irq_mask[bank]
        } else if let Some(bank) = bank_index(offset, GPIO_REG_IRQ_STATUS_BASE) {
            self.irq_status[bank]
        } else {
            0
        };
        write_le_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let end = checked_end(offset, data.len() as u64)?;
        if end > GPIO_MMIO_SIZE {
            return Err(BusError::Unmapped { addr: offset });
        }
        let val = read_le_u32(data);
        if let Some(bank) = bank_index(offset, GPIO_REG_DIR_BASE) {
            self.write_bank_dir(bank, val);
        } else if let Some(bank) = bank_index(offset, GPIO_REG_OUT_BASE) {
            self.write_bank_out(bank, val);
        } else if let Some(bank) = bank_index(offset, GPIO_REG_OUT_SET_BASE) {
            let cur = self.read_bank_levels(bank, true);
            self.write_bank_out(bank, cur | val);
        } else if let Some(bank) = bank_index(offset, GPIO_REG_OUT_CLR_BASE) {
            let cur = self.read_bank_levels(bank, true);
            self.write_bank_out(bank, cur & !val);
        } else if let Some(bank) = bank_index(offset, GPIO_REG_IRQ_EN_BASE) {
            self.irq_mask[bank] = val & self.bank_valid_mask(bank);
        } else if let Some(bank) = bank_index(offset, GPIO_REG_IRQ_STATUS_BASE) {
            self.irq_status[bank] &= !val;
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        let irq = self.irq_id?;
        let active = (0..GPIO_MAX_BANKS).any(|b| (self.irq_status[b] & self.irq_mask[b]) != 0);
        if active { Some(irq) } else { None }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.directions.fill(GpioPinDir::Input);
        self.input_levels.fill(false);
        self.output_levels.fill(false);
        self.triggers.fill(GpioTrigger::None);
        self.irq_mask = [0; GPIO_MAX_BANKS];
        self.irq_status = [0; GPIO_MAX_BANKS];
        self.events.clear();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|err| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (mut decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: err.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "trailing bytes in GpioController snapshot".to_string(),
            });
        }
        let n = self.num_pins as usize;
        if decoded.num_pins != self.num_pins
            || decoded.directions.len() != n
            || decoded.input_levels.len() != n
            || decoded.output_levels.len() != n
            || decoded.triggers.len() != n
            || decoded.events.len() > MAX_GPIO_EVENTS
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "GpioController snapshot pin count or queue length mismatch".to_string(),
            });
        }
        for bank in 0..GPIO_MAX_BANKS {
            let mask = self.bank_valid_mask(bank);
            decoded.irq_mask[bank] &= mask;
            decoded.irq_status[bank] &= mask;
        }
        decoded.name = self.name.clone();
        decoded.callback = self.callback.clone();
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

fn bank_index(offset: u64, base: u64) -> Option<usize> {
    let rel = offset.checked_sub(base)?;
    if rel < (GPIO_MAX_BANKS as u64) * 4 && (rel & 3) == 0 {
        Some((rel / 4) as usize)
    } else {
        None
    }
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
