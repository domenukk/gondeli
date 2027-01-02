//! MMIO [`Peripheral`] wrapper exposing an [`RtlSim`] over [`crate::bus::BusRouter`].

#![forbid(unsafe_code)]

use core::any::Any;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::time::SimTime;
use crate::trust::BusTxn;

use super::sim::RtlSim;
use super::{FpgaError, postcard_decode, postcard_encode};

/// Upper bound on clock pulses triggered by a single MMIO [`FpgaRegAccess::ClockStep`] write.
pub const MAX_MMIO_CLOCK_STEPS: u64 = 1_024;

const MMIO_SNAP_MAGIC: [u8; 4] = *b"FMIO";
const MMIO_SNAP_VERSION: u16 = 1;

/// Access semantics for a single [`FpgaMmioReg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FpgaRegAccess {
    /// Reads sample the mapped port; writes return [`BusError::ReadOnly`].
    ReadOnly,
    /// Writes drive the mapped port; reads return [`BusError::WriteOnly`].
    WriteOnly,
    /// Reads sample the mapped port; writes drive it.
    ReadWrite,
    /// Writing any non-zero value emits one rising edge on the named clock port; reads return `0`.
    ClockPulse,
    /// Writing `n` emits `n.min(MAX_MMIO_CLOCK_STEPS)` rising edges on the named clock port; reads return `0`.
    ClockStep,
}

/// Mapping between an MMIO register offset and an [`RtlSim`] port.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FpgaMmioReg {
    /// Byte offset relative to the peripheral's base address.
    pub offset: u64,
    /// Target top-level port name in the wrapped [`RtlSim`].
    pub port: String,
    /// Register access width in bytes (`1`, `2`, `4`, or `8`).
    pub width_bytes: u8,
    /// Read/write/clock-pulse semantics.
    pub access: FpgaRegAccess,
}

/// Configuration for constructing an [`FpgaMmioPeripheral`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FpgaMmioConfig {
    /// Human-readable peripheral name.
    pub name: String,
    /// Total MMIO aperture size in bytes (must be `> 0`).
    pub size: u64,
    /// Register descriptors (must be non-overlapping and lie within `size`).
    pub regs: Vec<FpgaMmioReg>,
    /// Optional clock port automatically pulsed inside [`Peripheral::tick`].
    pub tick_clock_port: Option<String>,
    /// Simulated-time period in picoseconds between automatic tick pulses (`0` disables auto-tick).
    pub tick_period_ps: u128,
}

#[derive(Serialize, Deserialize)]
struct FpgaMmioSnapshot {
    magic: [u8; 4],
    version: u16,
    last_tick_ps: u128,
    sim_bytes: Vec<u8>,
}

/// Bus-attached MMIO peripheral backed by a live deterministic [`RtlSim`].
// PUBLIC-SDK: exported by `gndli_system::fpga` for co-simulating RTL peripherals on `BusRouter`.
#[derive(Debug)]
pub struct FpgaMmioPeripheral {
    sim: RtlSim,
    config: FpgaMmioConfig,
    last_tick_ps: u128,
}

impl FpgaMmioPeripheral {
    /// Validate `config` against `sim` and construct a new [`FpgaMmioPeripheral`].
    pub fn new(sim: RtlSim, config: FpgaMmioConfig) -> Result<Self, FpgaError> {
        if config.size == 0 {
            return Err(FpgaError::MmioConfig(
                "peripheral aperture size must be > 0".to_string(),
            ));
        }
        let mut sorted = config.regs.clone();
        sorted.sort_by_key(|r| r.offset);
        let mut prev_end = 0u64;
        for (idx, reg) in sorted.iter().enumerate() {
            if !matches!(reg.width_bytes, 1 | 2 | 4 | 8) {
                return Err(FpgaError::MmioConfig(format!(
                    "register `{}` width {} must be 1, 2, 4, or 8 bytes",
                    reg.port, reg.width_bytes
                )));
            }
            if !sim.has_port(&reg.port) {
                return Err(FpgaError::UnknownPort(reg.port.clone()));
            }
            let end = reg
                .offset
                .checked_add(u64::from(reg.width_bytes))
                .ok_or_else(|| FpgaError::MmioConfig("register offset overflow".to_string()))?;
            if end > config.size {
                return Err(FpgaError::MmioConfig(format!(
                    "register `{}` ({:#x}..{end:#x}) exceeds aperture size {:#x}",
                    reg.port, reg.offset, config.size
                )));
            }
            if idx > 0 && reg.offset < prev_end {
                return Err(FpgaError::MmioConfig(format!(
                    "register `{}` at {:#x} overlaps previous register ending at {prev_end:#x}",
                    reg.port, reg.offset
                )));
            }
            prev_end = end;
        }
        if let Some(clk_port) = &config.tick_clock_port
            && !sim.has_port(clk_port)
        {
            return Err(FpgaError::UnknownClock(clk_port.clone()));
        }
        Ok(Self {
            sim,
            config: FpgaMmioConfig {
                regs: sorted,
                ..config
            },
            last_tick_ps: 0,
        })
    }

    /// Borrow the underlying [`RtlSim`].
    #[must_use]
    pub const fn sim(&self) -> &RtlSim {
        &self.sim
    }

    /// Mutably borrow the underlying [`RtlSim`].
    pub fn sim_mut(&mut self) -> &mut RtlSim {
        &mut self.sim
    }

    fn find_reg(&self, offset: u64) -> Option<&FpgaMmioReg> {
        let idx = self.config.regs.partition_point(|r| r.offset < offset);
        self.config.regs.get(idx).filter(|reg| reg.offset == offset)
    }

    fn fault(&self, err: FpgaError) -> BusError {
        BusError::DeviceFault {
            component: self.config.name.clone(),
            msg: err.to_string(),
        }
    }
}

impl Peripheral for FpgaMmioPeripheral {
    fn name(&self) -> &str {
        &self.config.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        self.config.size
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let reg = self
            .find_reg(offset)
            .ok_or(BusError::Unmapped { addr: offset })?;
        if buf.len() != usize::from(reg.width_bytes) {
            return Err(BusError::InvalidSize {
                size: buf.len() as u64,
            });
        }
        let val = match reg.access {
            FpgaRegAccess::ReadOnly | FpgaRegAccess::ReadWrite => {
                let port = reg.port.as_str();
                self.sim.get_output(port).map_err(|err| self.fault(err))?
            }
            FpgaRegAccess::WriteOnly => return Err(BusError::WriteOnly { addr: offset }),
            FpgaRegAccess::ClockPulse | FpgaRegAccess::ClockStep => 0,
        };
        let raw = val.to_le_bytes();
        buf.copy_from_slice(&raw[..buf.len()]);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let reg = self
            .find_reg(offset)
            .ok_or(BusError::Unmapped { addr: offset })?
            .clone();
        if data.len() != usize::from(reg.width_bytes) {
            return Err(BusError::InvalidSize {
                size: data.len() as u64,
            });
        }
        let mut raw = [0u8; 8];
        raw[..data.len()].copy_from_slice(data);
        let val = u64::from_le_bytes(raw);
        match reg.access {
            FpgaRegAccess::ReadOnly => Err(BusError::ReadOnly { addr: offset }),
            FpgaRegAccess::WriteOnly | FpgaRegAccess::ReadWrite => self
                .sim
                .set_input(&reg.port, val)
                .map_err(|err| self.fault(err)),
            FpgaRegAccess::ClockPulse => {
                if val != 0 {
                    self.sim
                        .step_clock_posedge(&reg.port)
                        .map_err(|err| self.fault(err))?;
                }
                Ok(())
            }
            FpgaRegAccess::ClockStep => {
                let steps = val.min(MAX_MMIO_CLOCK_STEPS);
                for _ in 0..steps {
                    self.sim
                        .step_clock_posedge(&reg.port)
                        .map_err(|err| self.fault(err))?;
                }
                Ok(())
            }
        }
    }

    fn tick(&mut self, now: SimTime) -> Result<(), BusError> {
        let period = self.config.tick_period_ps;
        if period == 0 {
            return Ok(());
        }
        let Some(clk_port) = self.config.tick_clock_port.clone() else {
            return Ok(());
        };
        let elapsed = now.as_ps().saturating_sub(self.last_tick_ps);
        let pulses = (elapsed / period).min(u128::from(MAX_MMIO_CLOCK_STEPS));
        if pulses > 0 {
            for _ in 0..pulses {
                self.sim
                    .step_clock_posedge(&clk_port)
                    .map_err(|err| self.fault(err))?;
            }
            self.last_tick_ps = self.last_tick_ps.saturating_add(pulses * period);
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.sim.reset();
        self.last_tick_ps = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let sim_bytes = self.sim.snapshot().map_err(|err| self.fault(err))?;
        let snap = FpgaMmioSnapshot {
            magic: MMIO_SNAP_MAGIC,
            version: MMIO_SNAP_VERSION,
            last_tick_ps: self.last_tick_ps,
            sim_bytes,
        };
        postcard_encode(&snap).map_err(|err| self.fault(err))
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let snap: FpgaMmioSnapshot =
            postcard_decode(data).map_err(|err| BusError::SnapshotCorrupt {
                component: self.config.name.clone(),
                msg: err.to_string(),
            })?;
        if snap.magic != MMIO_SNAP_MAGIC || snap.version != MMIO_SNAP_VERSION {
            return Err(BusError::SnapshotCorrupt {
                component: self.config.name.clone(),
                msg: "invalid FPGA MMIO snapshot header".to_string(),
            });
        }
        self.sim
            .restore(&snap.sim_bytes)
            .map_err(|err| BusError::SnapshotCorrupt {
                component: self.config.name.clone(),
                msg: err.to_string(),
            })?;
        self.last_tick_ps = snap.last_tick_ps;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
