//! Clean-room `x86_64` Local APIC (xAPIC) MMIO peripheral (`P1-2`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic timer progression via
//! [`SimTime`], and full `ICR_LO`/`ICR_HI` `INIT`/`SIPI` decoding for SMP startup.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::VecDeque;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::time::{PICOSECONDS_PER_SECOND, SimTime};
use crate::trust::BusTxn;

/// Standard `x86_64` xAPIC MMIO base address.
pub const LAPIC_BASE: u64 = 0xfee0_0000;

/// Standard xAPIC MMIO aperture size (`4 KiB`).
pub const LAPIC_SIZE: u64 = 0x1000;

/// Register offset: Local APIC ID (`bits [31:24]`).
pub const LAPIC_REG_ID: u64 = 0x020;
/// Register offset: Local APIC Version (`RO`, `0x0005_0014`).
pub const LAPIC_REG_VERSION: u64 = 0x030;
/// Register offset: Task Priority Register (`TPR`).
pub const LAPIC_REG_TPR: u64 = 0x080;
/// Register offset: End-Of-Interrupt (`WO`).
pub const LAPIC_REG_EOI: u64 = 0x0b0;
/// Register offset: Logical Destination Register (`LDR`).
pub const LAPIC_REG_LDR: u64 = 0x0d0;
/// Register offset: Destination Format Register (`DFR`).
pub const LAPIC_REG_DFR: u64 = 0x0e0;
/// Register offset: Spurious-Interrupt Vector Register (`SVR`).
pub const LAPIC_REG_SVR: u64 = 0x0f0;
/// Register offset: Error Status Register (`ESR`).
pub const LAPIC_REG_ESR: u64 = 0x280;
/// Register offset: Interrupt Command Register low 32 bits (`ICR_LO`, writing dispatches IPI).
pub const LAPIC_REG_ICR_LO: u64 = 0x300;
/// Register offset: Interrupt Command Register high 32 bits (`ICR_HI`, destination APIC ID).
pub const LAPIC_REG_ICR_HI: u64 = 0x310;
/// Register offset: LVT Timer Register.
pub const LAPIC_REG_LVT_TIMER: u64 = 0x320;
/// Register offset: LVT LINT0 Register.
pub const LAPIC_REG_LVT_LINT0: u64 = 0x350;
/// Register offset: LVT LINT1 Register.
pub const LAPIC_REG_LVT_LINT1: u64 = 0x360;
/// Register offset: LVT Error Register.
pub const LAPIC_REG_LVT_ERROR: u64 = 0x370;
/// Register offset: Timer Initial Count Register.
pub const LAPIC_REG_INITIAL_COUNT: u64 = 0x380;
/// Register offset: Timer Current Count Register (`RO`).
pub const LAPIC_REG_CURRENT_COUNT: u64 = 0x390;
/// Register offset: Timer Divide Configuration Register.
pub const LAPIC_REG_DIVIDE_CONFIG: u64 = 0x3e0;

const LAPIC_VERSION_VALUE: u32 = 0x0005_0014;
const LAPIC_SVR_ENABLE: u32 = 1 << 8;
const LAPIC_LVT_MASKED: u32 = 1 << 16;
const DEFAULT_LAPIC_BUS_HZ: u64 = 100_000_000;
const MAX_PENDING_IPIS: usize = 256;

/// Decoded LAPIC ICR delivery mode (`ICR_LO[10:8]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IpiDeliveryMode {
    /// Fixed interrupt vector (`0b000`).
    Fixed,
    /// Lowest-priority delivery (`0b001`).
    LowestPriority,
    /// System Management Interrupt (`0b010`).
    Smi,
    /// Non-Maskable Interrupt (`0b100`).
    Nmi,
    /// INIT signal (`0b101`).
    Init,
    /// Start-Up IPI (`SIPI`, `0b110`); start address is `vector << 12`.
    StartUp,
    /// Reserved delivery-mode encoding.
    Reserved(u8),
}

impl IpiDeliveryMode {
    const fn from_bits(bits: u8) -> Self {
        match bits & 0b111 {
            0 => Self::Fixed,
            1 => Self::LowestPriority,
            2 => Self::Smi,
            4 => Self::Nmi,
            5 => Self::Init,
            6 => Self::StartUp,
            other => Self::Reserved(other),
        }
    }
}

/// Decoded LAPIC ICR destination shorthand (`ICR_LO[19:18]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IpiShorthand {
    /// Route to `dest_apic_id` (`0b00`).
    NoShorthand,
    /// Route only to the sending LAPIC (`0b01`).
    SelfOnly,
    /// Broadcast to all LAPICs including self (`0b10`).
    AllIncludingSelf,
    /// Broadcast to all LAPICs excluding self (`0b11`).
    AllExcludingSelf,
}

impl IpiShorthand {
    const fn from_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0 => Self::NoShorthand,
            1 => Self::SelfOnly,
            2 => Self::AllIncludingSelf,
            _ => Self::AllExcludingSelf,
        }
    }
}

/// Decoded inter-processor interrupt recorded when writing `ICR_LO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LapicIpi {
    /// Interrupt or SIPI page vector (`ICR_LO[7:0]`).
    pub vector: u8,
    /// Delivery mode (`ICR_LO[10:8]`).
    pub delivery_mode: IpiDeliveryMode,
    /// `true` for Assert (`ICR_LO[14] == 1`), `false` for De-assert.
    pub level_assert: bool,
    /// `true` for Level-triggered (`ICR_LO[15] == 1`), `false` for Edge.
    pub trigger_level: bool,
    /// Destination shorthand (`ICR_LO[19:18]`).
    pub shorthand: IpiShorthand,
    /// Physical destination APIC ID (`ICR_HI[31:24]`).
    pub dest_apic_id: u8,
}

impl LapicIpi {
    /// For [`IpiDeliveryMode::StartUp`] (`SIPI`), return the real-mode entry physical address
    /// `vector << 12`.
    #[must_use]
    pub const fn sipi_start_addr(&self) -> Option<u64> {
        match self.delivery_mode {
            IpiDeliveryMode::StartUp => Some((self.vector as u64) << 12),
            _ => None,
        }
    }
}

/// Clean-room `x86_64` Local APIC (xAPIC) MMIO peripheral.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lapic {
    name: String,
    initial_apic_id: u8,
    apic_id: u8,
    bus_hz: u64,
    tpr: u32,
    ldr: u32,
    dfr: u32,
    svr: u32,
    esr: u32,
    icr_lo: u32,
    icr_hi: u32,
    lvt_timer: u32,
    lvt_lint0: u32,
    lvt_lint1: u32,
    lvt_error: u32,
    initial_count: u32,
    current_count: u32,
    divide_config: u32,
    last_tick_ps: u128,
    pending_vector: Option<u8>,
    eoi_count: u64,
    pending_ipis: VecDeque<LapicIpi>,
}

impl Lapic {
    /// Construct a reset Local APIC with 8-bit `apic_id` and default `100 MHz` bus clock.
    #[must_use]
    pub fn new(name: impl Into<String>, apic_id: u8) -> Self {
        Self::with_bus_hz(name, apic_id, DEFAULT_LAPIC_BUS_HZ)
    }

    /// Construct a reset Local APIC with an explicit timer bus clock `bus_hz`.
    #[must_use]
    pub fn with_bus_hz(name: impl Into<String>, apic_id: u8, bus_hz: u64) -> Self {
        Self {
            name: name.into(),
            initial_apic_id: apic_id,
            apic_id,
            bus_hz: bus_hz.max(1),
            tpr: 0,
            ldr: 0,
            dfr: 0xffff_ffff,
            svr: 0x0000_00ff,
            esr: 0,
            icr_lo: 0,
            icr_hi: 0,
            lvt_timer: LAPIC_LVT_MASKED,
            lvt_lint0: LAPIC_LVT_MASKED,
            lvt_lint1: LAPIC_LVT_MASKED,
            lvt_error: LAPIC_LVT_MASKED,
            initial_count: 0,
            current_count: 0,
            divide_config: 0,
            last_tick_ps: 0,
            pending_vector: None,
            eoi_count: 0,
            pending_ipis: VecDeque::new(),
        }
    }

    /// Return the current 8-bit APIC ID.
    #[must_use]
    pub const fn apic_id(&self) -> u8 {
        self.apic_id
    }

    /// Return `true` when `SVR` software-enable bit 8 is set.
    #[must_use]
    pub const fn is_software_enabled(&self) -> bool {
        (self.svr & LAPIC_SVR_ENABLE) != 0
    }

    /// Return total End-Of-Interrupt (`EOI`) acknowledgements received.
    #[must_use]
    pub const fn eoi_count(&self) -> u64 {
        self.eoi_count
    }

    /// Return the decoded timer clock divider derived from `DIVIDE_CONFIG` bits `{3, 1, 0}`.
    #[must_use]
    pub const fn timer_divider(&self) -> u32 {
        let code = ((self.divide_config & 0b1000) >> 1) | (self.divide_config & 0b11);
        match code {
            0b000 => 2,
            0b001 => 4,
            0b010 => 8,
            0b011 => 16,
            0b100 => 32,
            0b101 => 64,
            0b110 => 128,
            _ => 1,
        }
    }

    /// Borrow all queued outgoing IPIs decoded from `ICR_LO` writes.
    #[must_use]
    pub const fn pending_ipis(&self) -> &VecDeque<LapicIpi> {
        &self.pending_ipis
    }

    /// Drain all queued outgoing IPIs in FIFO order.
    pub fn drain_ipis(&mut self) -> Vec<LapicIpi> {
        self.pending_ipis.drain(..).collect()
    }

    /// Take and clear the pending LAPIC timer interrupt vector, if one has fired.
    pub fn take_pending_vector(&mut self) -> Option<u8> {
        self.pending_vector.take()
    }
}

impl Peripheral for Lapic {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        LAPIC_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u32 = match offset {
            LAPIC_REG_ID => u32::from(self.apic_id) << 24,
            LAPIC_REG_VERSION => LAPIC_VERSION_VALUE,
            LAPIC_REG_TPR => self.tpr,
            LAPIC_REG_LDR => self.ldr,
            LAPIC_REG_DFR => self.dfr,
            LAPIC_REG_SVR => self.svr,
            LAPIC_REG_ESR => self.esr,
            LAPIC_REG_ICR_LO => self.icr_lo & !(1 << 12), // Delivery status idle.
            LAPIC_REG_ICR_HI => self.icr_hi,
            LAPIC_REG_LVT_TIMER => self.lvt_timer,
            LAPIC_REG_LVT_LINT0 => self.lvt_lint0,
            LAPIC_REG_LVT_LINT1 => self.lvt_lint1,
            LAPIC_REG_LVT_ERROR => self.lvt_error,
            LAPIC_REG_INITIAL_COUNT => self.initial_count,
            LAPIC_REG_CURRENT_COUNT => self.current_count,
            LAPIC_REG_DIVIDE_CONFIG => self.divide_config,
            _ => 0,
        };
        let raw = val.to_le_bytes();
        let n = buf.len().min(4);
        buf[..n].copy_from_slice(&raw[..n]);
        if n < buf.len() {
            buf[n..].fill(0);
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let mut raw = [0u8; 4];
        let n = data.len().min(4);
        raw[..n].copy_from_slice(&data[..n]);
        let val = u32::from_le_bytes(raw);
        match offset {
            LAPIC_REG_ID => self.apic_id = (val >> 24) as u8,
            LAPIC_REG_TPR => self.tpr = val & 0xff,
            LAPIC_REG_EOI => {
                self.pending_vector = None;
                self.eoi_count = self.eoi_count.saturating_add(1);
            }
            LAPIC_REG_LDR => self.ldr = val,
            LAPIC_REG_DFR => self.dfr = val,
            LAPIC_REG_SVR => self.svr = val & 0x13ff,
            LAPIC_REG_ESR => self.esr = 0,
            LAPIC_REG_ICR_HI => self.icr_hi = val,
            LAPIC_REG_ICR_LO => {
                self.icr_lo = val & !(1 << 12);
                let ipi = LapicIpi {
                    vector: (val & 0xff) as u8,
                    delivery_mode: IpiDeliveryMode::from_bits(((val >> 8) & 0b111) as u8),
                    level_assert: (val & (1 << 14)) != 0,
                    trigger_level: (val & (1 << 15)) != 0,
                    shorthand: IpiShorthand::from_bits(((val >> 18) & 0b11) as u8),
                    dest_apic_id: (self.icr_hi >> 24) as u8,
                };
                if self.pending_ipis.len() < MAX_PENDING_IPIS {
                    self.pending_ipis.push_back(ipi);
                }
            }
            LAPIC_REG_LVT_TIMER => self.lvt_timer = val,
            LAPIC_REG_LVT_LINT0 => self.lvt_lint0 = val,
            LAPIC_REG_LVT_LINT1 => self.lvt_lint1 = val,
            LAPIC_REG_LVT_ERROR => self.lvt_error = val,
            LAPIC_REG_INITIAL_COUNT => {
                self.initial_count = val;
                self.current_count = val;
            }
            LAPIC_REG_DIVIDE_CONFIG => self.divide_config = val & 0x0b,
            _ => {}
        }
        Ok(())
    }

    fn tick(&mut self, now: SimTime) -> Result<(), BusError> {
        let now_ps = now.as_ps();
        if now_ps <= self.last_tick_ps {
            self.last_tick_ps = now_ps;
            return Ok(());
        }
        let delta_ps = now_ps - self.last_tick_ps;
        self.last_tick_ps = now_ps;
        if self.initial_count == 0 || self.current_count == 0 {
            return Ok(());
        }
        let div = u128::from(self.timer_divider());
        let ticks =
            delta_ps.saturating_mul(u128::from(self.bus_hz)) / (PICOSECONDS_PER_SECOND * div);
        if ticks == 0 {
            return Ok(());
        }
        let cur = u128::from(self.current_count);
        if ticks >= cur {
            let masked = (self.lvt_timer & LAPIC_LVT_MASKED) != 0;
            let vec = (self.lvt_timer & 0xff) as u8;
            if !masked && self.is_software_enabled() && (vec >> 4) >= (self.tpr >> 4) as u8 {
                self.pending_vector = Some(vec);
            }
            let mode = (self.lvt_timer >> 17) & 0b11;
            if mode == 1 {
                let rem = (ticks - cur) % u128::from(self.initial_count);
                self.current_count = (u128::from(self.initial_count) - rem) as u32;
            } else {
                self.current_count = 0;
            }
        } else {
            self.current_count = (cur - ticks) as u32;
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        self.pending_vector.map(u32::from)
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let name = self.name.clone();
        let id = self.initial_apic_id;
        let hz = self.bus_hz;
        *self = Self::with_bus_hz(name, id, hz);
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "trailing bytes in LAPIC snapshot".to_string(),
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
