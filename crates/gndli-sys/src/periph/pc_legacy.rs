//! Clean-room `x86_64` PC platform peripherals: [`IoApic`] and minimal I/O port router
//! ([`IoPortRouter`]) covering COM1 (`0x3f8`), 8259 PIC, 8254 PIT, CMOS/RTC, and PCI stub.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, VecDeque};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::periph::uart::Uart16550;
use crate::time::{ChipId, SimTime};
use crate::trust::{AccessKind, BusTxn, SecurityState};

/// Standard `x86_64` I/O APIC MMIO base address.
pub const IOAPIC_BASE: u64 = 0xfec0_0000;

/// Standard I/O APIC MMIO aperture size (`4 KiB`).
pub const IOAPIC_SIZE: u64 = 0x1000;

/// Number of redirection entries exposed by [`IoApic`] (`24`).
pub const IOAPIC_NUM_REDIR: usize = 24;

/// Legacy COM1 I/O port base address.
pub const COM1_PORT_BASE: u16 = 0x03f8;

/// I/O APIC `IOREGSEL` offset.
pub const IOAPIC_REG_SEL: u64 = 0x00;

/// I/O APIC `IOWIN` offset.
pub const IOAPIC_REG_WIN: u64 = 0x10;

const IOAPIC_IDX_ID: u32 = 0x00;
const IOAPIC_IDX_VER: u32 = 0x01;
const IOAPIC_IDX_ARB: u32 = 0x02;
const IOAPIC_IDX_REDTBL_BASE: u32 = 0x10;

/// Clean-room 24-entry `x86_64` I/O APIC MMIO peripheral.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IoApic {
    name: String,
    id: u8,
    ioregsel: u32,
    redtbl: Vec<u64>,
    pending_vectors: VecDeque<u8>,
}

impl IoApic {
    /// Create a reset 24-pin [`IoApic`] (all redirection entries masked).
    #[must_use]
    pub fn new(name: impl Into<String>, id: u8) -> Self {
        Self {
            name: name.into(),
            id: id & 0x0f,
            ioregsel: 0,
            redtbl: vec![1u64 << 16; IOAPIC_NUM_REDIR],
            pending_vectors: VecDeque::new(),
        }
    }

    /// Read redirection table entry `gsi` (`0..24`).
    #[must_use]
    pub fn redir_entry(&self, gsi: usize) -> Option<u64> {
        self.redtbl.get(gsi).copied()
    }

    /// Assert or deassert Global System Interrupt `gsi`, queuing its vector if unmasked.
    pub fn set_irq(&mut self, gsi: usize, asserted: bool) {
        if !asserted {
            return;
        }
        let Some(&entry) = self.redtbl.get(gsi) else {
            return;
        };
        let masked = (entry & (1u64 << 16)) != 0;
        if !masked && self.pending_vectors.len() < 256 {
            self.pending_vectors.push_back((entry & 0xff) as u8);
        }
    }

    /// Drain all pending APIC vectors in FIFO order.
    pub fn drain_vectors(&mut self) -> Vec<u8> {
        self.pending_vectors.drain(..).collect()
    }

    fn read_indirect(&self, idx: u32) -> u32 {
        match idx {
            IOAPIC_IDX_ID | IOAPIC_IDX_ARB => u32::from(self.id) << 24,
            IOAPIC_IDX_VER => (((IOAPIC_NUM_REDIR - 1) as u32) << 16) | 0x11,
            i if i >= IOAPIC_IDX_REDTBL_BASE => {
                let rel = (i - IOAPIC_IDX_REDTBL_BASE) as usize;
                let gsi = rel / 2;
                let Some(&entry) = self.redtbl.get(gsi) else {
                    return 0;
                };
                if rel.is_multiple_of(2) {
                    entry as u32
                } else {
                    (entry >> 32) as u32
                }
            }
            _ => 0,
        }
    }

    fn write_indirect(&mut self, idx: u32, val: u32) {
        match idx {
            IOAPIC_IDX_ID => self.id = ((val >> 24) & 0x0f) as u8,
            i if i >= IOAPIC_IDX_REDTBL_BASE => {
                let rel = (i - IOAPIC_IDX_REDTBL_BASE) as usize;
                let gsi = rel / 2;
                if let Some(entry) = self.redtbl.get_mut(gsi) {
                    if rel.is_multiple_of(2) {
                        *entry = (*entry & !0xffff_ffff) | u64::from(val);
                    } else {
                        *entry = (*entry & 0xffff_ffff) | (u64::from(val) << 32);
                    }
                }
            }
            _ => {}
        }
    }
}

impl Peripheral for IoApic {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        IOAPIC_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val = match offset {
            IOAPIC_REG_SEL => self.ioregsel,
            IOAPIC_REG_WIN => self.read_indirect(self.ioregsel),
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
            IOAPIC_REG_SEL => self.ioregsel = val & 0xff,
            IOAPIC_REG_WIN => self.write_indirect(self.ioregsel, val),
            _ => {}
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        self.pending_vectors.front().copied().map(u32::from)
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let name = self.name.clone();
        let id = self.id;
        *self = Self::new(name, id);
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
        if !trailing.is_empty()
            || decoded.redtbl.len() != IOAPIC_NUM_REDIR
            || decoded.id > 0x0f
            || decoded.pending_vectors.len() > 256
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "invalid IOAPIC snapshot".to_string(),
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

fn default_pic_vector_base() -> [u8; 2] {
    [0x08, 0x70]
}

/// Minimal deterministic `x86_64` legacy I/O port router + MSR register bank for PC boot.
///
/// Covers:
/// - COM1 `0x3f8..=0x3ff` backed by [`Uart16550`] (TX capture & RX FIFO).
/// - Master/slave 8259 PIC (`0x20..=0x21`, `0xa0..=0xa1`) command/IMR registers.
/// - 8254 PIT (`0x40..=0x43`) minimal reload/status/countdown latches.
/// - CMOS/RTC (`0x70..=0x71`) minimal 128-byte deterministic RAM (fixed epoch).
/// - Port `0x60`/`0x61`/`0x64` (speaker/PIT gate bit & keyboard reset trigger `0xfe`).
/// - Port `0x80` POST delay register, PCI config `0xcf8`/`0xcfc` (returns `0xffff_ffff`).
/// - Port `0x501` / `0xf4` isa-debug-exit halt hook (sets `reset_requested = true`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IoPortRouter {
    /// Legacy COM1 serial port at `0x3f8..=0x3ff`.
    pub com1: Uart16550,
    pic_imr: [u8; 2],
    pic_cmd: [u8; 2],
    #[serde(default = "default_pic_vector_base")]
    pic_vector_base: [u8; 2],
    #[serde(default)]
    pic_icw_step: [u8; 2],
    #[serde(default)]
    pic_icw1_flags: [u8; 2],
    #[serde(default)]
    pit_irq_pending: bool,
    pit_reload: [u16; 3],
    pit_count: [u16; 3],
    pit_mode: [u8; 3],
    pit_hi_byte: [bool; 3],
    cmos_index: u8,
    cmos_ram: Vec<u8>,
    port_61: u8,
    port_80: u8,
    pci_addr: u32,
    /// Set to `true` when guest writes reset command (`0xfe` to `0x64` or `0x06` to `0xcf9`).
    pub reset_requested: bool,
    /// Minimal deterministic MSR state bank (`IA32_EFER`, `IA32_STAR`, `IA32_APIC_BASE`, ...).
    pub msrs: BTreeMap<u32, u64>,
    /// Loaded `IDTR` base address (from `LIDT`).
    #[serde(default)]
    pub idtr_base: u64,
    /// Loaded `IDTR` limit in bytes (from `LIDT`).
    #[serde(default)]
    pub idtr_limit: u16,
    /// Loaded `GDTR` base address (from `LGDT`).
    #[serde(default)]
    pub gdtr_base: u64,
    /// Loaded `TR` (TSS) segment selector (from `LTR`).
    #[serde(default)]
    pub tr_selector: u16,
    /// Discovered `IRETQ` instruction virtual addresses intercepted for 5-qword pop.
    #[serde(default)]
    pub x86_iret_pcs: Vec<u64>,
    last_tick_ps: u128,
}

impl Default for IoPortRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl IoPortRouter {
    /// Construct a reset PC I/O port router with canonical default MSRs and COM1 UART.
    #[must_use]
    pub fn new() -> Self {
        let mut msrs = BTreeMap::new();
        // IA32_APIC_BASE (0x1b): BSP=1, ENABLE=1, base=0xfee0_0000.
        let _p1 = msrs.insert(0x0000_001b, crate::periph::LAPIC_BASE | 0x0900);
        // IA32_MTRRCAP (0xfe): 0 variable ranges, WC supported.
        let _p2 = msrs.insert(0x0000_00fe, 0x0400);
        // IA32_MISC_ENABLE (0x1a0): fast strings enabled.
        let _p3 = msrs.insert(0x0000_01a0, 0x0001);
        // IA32_PAT (0x277): architectural reset value.
        let _p4 = msrs.insert(0x0000_0277, 0x0007_0406_0007_0406);
        // IA32_EFER (0xc000_0080): SCE | LME | LMA | NXE for 64-bit long mode boot.
        let _p5 = msrs.insert(0xc000_0080, 0x0d01);
        let mut cmos_ram = vec![0u8; 128];
        // Fixed deterministic RTC date: 2026-01-01 00:00:00 UTC (BCD), status B = 24h mode.
        cmos_ram[0x07] = 0x01;
        cmos_ram[0x08] = 0x01;
        cmos_ram[0x09] = 0x26;
        cmos_ram[0x0b] = 0x02;
        cmos_ram[0x0d] = 0x80; // VRT (valid RAM and time).
        cmos_ram[0x32] = 0x20;
        Self {
            com1: Uart16550::new("com1", Some(4)),
            pic_imr: [0xff, 0xff],
            pic_cmd: [0, 0],
            pic_vector_base: default_pic_vector_base(),
            pic_icw_step: [0, 0],
            pic_icw1_flags: [0, 0],
            pit_irq_pending: false,
            pit_reload: [0; 3],
            pit_count: [0; 3],
            pit_mode: [0; 3],
            pit_hi_byte: [false; 3],
            cmos_index: 0,
            cmos_ram,
            port_61: 0,
            port_80: 0,
            pci_addr: 0,
            reset_requested: false,
            msrs,
            idtr_base: 0,
            idtr_limit: 0,
            gdtr_base: 0,
            tr_selector: 0,
            x86_iret_pcs: Vec::new(),
            last_tick_ps: 0,
        }
    }

    /// Return captured COM1 TX text.
    #[must_use]
    pub fn com1_tx_string(&self) -> String {
        self.com1.tx_string()
    }

    /// Return the byte length of captured COM1 TX output without allocating.
    #[must_use]
    pub fn com1_tx_len(&self) -> usize {
        self.com1.tx_bytes().len()
    }

    /// Advance PIT channel counters deterministically using `now` (`1.193182 MHz`).
    pub fn tick(&mut self, now: SimTime) {
        let now_ps = now.as_ps();
        if now_ps <= self.last_tick_ps {
            self.last_tick_ps = now_ps;
            return;
        }
        let delta = now_ps - self.last_tick_ps;
        self.last_tick_ps = now_ps;
        let ticks = (delta.saturating_mul(1_193_182) / 1_000_000_000_000) as u32;
        if ticks == 0 {
            return;
        }
        for ch in 0..3 {
            let reload = if self.pit_reload[ch] == 0 {
                65_536u32
            } else {
                u32::from(self.pit_reload[ch])
            };
            let cur = u32::from(self.pit_count[ch]);
            if ch == 0 && (cur == 0 || ticks >= cur) {
                self.pit_irq_pending = true;
            }
            let rem = (cur + reload - (ticks % reload)) % reload;
            self.pit_count[ch] = rem as u16;
        }
        // Toggle port 0x61 bit 4 (refresh detect) & bit 5 (PIT ch2 out) deterministically.
        if !ticks.is_multiple_of(2) {
            self.port_61 ^= 0x30;
        }
    }

    /// Read `size` bytes (`1`, `2`, or `4`) from x86 I/O port `port`.
    pub fn port_in(&mut self, port: u16, size: u8) -> u32 {
        match port {
            0x03f8..=0x03ff => {
                let mut buf = [0u8; 4];
                let n = usize::from(size.clamp(1, 4));
                let txn = BusTxn::cpu(
                    ChipId(0),
                    u64::from(port),
                    n as u32,
                    AccessKind::Read,
                    SecurityState::NonSecure,
                    1,
                );
                let _res = self
                    .com1
                    .read(u64::from(port - COM1_PORT_BASE), &txn, &mut buf[..n]);
                u32::from_le_bytes(buf)
            }
            0x0020 => u32::from(self.pic_cmd[0]),
            0x0021 => u32::from(self.pic_imr[0]),
            0x00a0 => u32::from(self.pic_cmd[1]),
            0x00a1 => u32::from(self.pic_imr[1]),
            0x0040..=0x0042 => {
                let ch = usize::from(port - 0x0040);
                let val = self.pit_count[ch];
                if self.pit_hi_byte[ch] {
                    self.pit_hi_byte[ch] = false;
                    u32::from(val >> 8)
                } else {
                    self.pit_hi_byte[ch] = true;
                    u32::from(val & 0xff)
                }
            }
            0x0060 => 0,
            0x0061 => {
                self.port_61 ^= 0x30;
                u32::from(self.port_61)
            }
            0x0064 => 0,
            0x0071 => u32::from(
                self.cmos_ram
                    .get(usize::from(self.cmos_index & 0x7f))
                    .copied()
                    .unwrap_or(0),
            ),
            0x0080 => u32::from(self.port_80),
            0x0cf8 => self.pci_addr,
            0x0cfc..=0x0cff => 0xffff_ffff,
            // Serial COM2/COM3/COM4 LSR returns THRE|TEMT so probes don't spin forever.
            0x02fd | 0x03ed | 0x02ed => 0x60,
            _ => 0,
        }
    }

    /// Write `size` bytes (`1`, `2`, or `4`) to x86 I/O port `port`.
    pub fn port_out(&mut self, port: u16, size: u8, val: u32) {
        let byte = (val & 0xff) as u8;
        match port {
            0x03f8..=0x03ff => {
                let raw = val.to_le_bytes();
                let n = usize::from(size.clamp(1, 4));
                let txn = BusTxn::cpu(
                    ChipId(0),
                    u64::from(port),
                    n as u32,
                    AccessKind::Write,
                    SecurityState::NonSecure,
                    1,
                );
                let _res = self
                    .com1
                    .write(u64::from(port - COM1_PORT_BASE), &txn, &raw[..n]);
            }
            0x0020 | 0x00a0 => {
                let idx = usize::from(port == 0x00a0);
                if (byte & 0x10) != 0 {
                    // 8259A ICW1: begin initialization sequence (ICW2 follows on data port).
                    self.pic_icw1_flags[idx] = byte;
                    self.pic_icw_step[idx] = 1;
                    self.pic_imr[idx] = 0;
                } else {
                    self.pic_cmd[idx] = byte;
                }
            }
            0x0021 | 0x00a1 => {
                let idx = usize::from(port == 0x00a1);
                match self.pic_icw_step[idx] {
                    1 => {
                        self.pic_vector_base[idx] = byte & 0xf8;
                        self.pic_icw_step[idx] = if (self.pic_icw1_flags[idx] & 0x02) == 0 {
                            2
                        } else if (self.pic_icw1_flags[idx] & 0x01) != 0 {
                            3
                        } else {
                            0
                        };
                    }
                    2 => {
                        self.pic_icw_step[idx] = if (self.pic_icw1_flags[idx] & 0x01) != 0 {
                            3
                        } else {
                            0
                        };
                    }
                    3 => {
                        self.pic_icw_step[idx] = 0;
                    }
                    _ => self.pic_imr[idx] = byte,
                }
            }
            0x0040..=0x0042 => {
                let ch = usize::from(port - 0x0040);
                if self.pit_hi_byte[ch] {
                    self.pit_reload[ch] = (self.pit_reload[ch] & 0x00ff) | (u16::from(byte) << 8);
                    self.pit_count[ch] = self.pit_reload[ch];
                    self.pit_hi_byte[ch] = false;
                } else {
                    self.pit_reload[ch] = (self.pit_reload[ch] & 0xff00) | u16::from(byte);
                    self.pit_hi_byte[ch] = true;
                }
            }
            0x0043 => {
                let ch = usize::from((byte >> 6) & 0x3);
                if ch < 3 {
                    self.pit_mode[ch] = byte;
                    self.pit_hi_byte[ch] = false;
                }
            }
            0x0061 => self.port_61 = (self.port_61 & 0x30) | (byte & 0x03),
            0x0064 if byte == 0xfe => self.reset_requested = true,
            0x0070 => self.cmos_index = byte & 0x7f,
            0x0071 => {
                if let Some(slot) = self.cmos_ram.get_mut(usize::from(self.cmos_index & 0x7f)) {
                    *slot = byte;
                }
            }
            0x0080 => self.port_80 = byte,
            0x00f4 | 0x0501 => self.reset_requested = true,
            0x0cf8 => self.pci_addr = val,
            0x0cf9 if (byte & 0x06) == 0x06 => self.reset_requested = true,
            _ => {}
        }
    }

    /// Peek the highest-priority unmasked legacy 8259A PIC interrupt vector without clearing it.
    #[must_use]
    pub fn peek_pending_pic_vector(&self) -> Option<u8> {
        if self.pit_irq_pending && (self.pic_imr[0] & 1) == 0 {
            Some(self.pic_vector_base[0])
        } else if self.com1.pending_irq().is_some() && (self.pic_imr[0] & (1 << 4)) == 0 {
            Some(self.pic_vector_base[0].wrapping_add(4))
        } else {
            None
        }
    }

    /// Take the highest-priority unmasked legacy 8259A PIC interrupt vector (PIT IRQ 0, COM1 IRQ 4).
    pub fn take_pending_pic_vector(&mut self) -> Option<u8> {
        if self.pit_irq_pending && (self.pic_imr[0] & 1) == 0 {
            self.pit_irq_pending = false;
            return Some(self.pic_vector_base[0]);
        }
        if self.com1.pending_irq().is_some() && (self.pic_imr[0] & (1 << 4)) == 0 {
            return Some(self.pic_vector_base[0].wrapping_add(4));
        }
        None
    }

    /// Return `true` if a legacy 8259A PIC interrupt is pending and unmasked.
    #[must_use]
    pub fn has_pending_pic_irq(&self) -> bool {
        (self.pit_irq_pending && (self.pic_imr[0] & 1) == 0)
            || (self.com1.pending_irq().is_some() && (self.pic_imr[0] & (1 << 4)) == 0)
    }

    /// Read MSR `msr` (returning `0` for unknown MSRs in minimal boot mode).
    #[must_use]
    pub fn rdmsr(&self, msr: u32) -> u64 {
        self.msrs.get(&msr).copied().unwrap_or(0)
    }

    /// Write MSR `msr`.
    pub fn wrmsr(&mut self, msr: u32, val: u64) {
        let _prev = self.msrs.insert(msr, val);
    }

    /// Reset all legacy port devices and MSR defaults.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Return `true` if deserialized CMOS backing length is invalid.
    #[must_use]
    pub fn cmos_ram_len_invalid(&self) -> bool {
        self.cmos_ram.len() != 128
    }
}
