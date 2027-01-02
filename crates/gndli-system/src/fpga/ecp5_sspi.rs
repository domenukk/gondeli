//! Clean-room Lattice ECP5 Slave-SPI (SSPI) configuration state machine.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::periph::SpiDevice;

use super::ecp5_bit::{Ecp5Bitstream, Ecp5DeviceId};
use super::{FpgaError, postcard_decode, postcard_encode};

/// SSPI command: erase SRAM configuration memory.
pub const SSPI_CMD_ISC_ERASE: u8 = 0x0E;
/// SSPI command: exit ISC programming mode.
pub const SSPI_CMD_ISC_DISABLE: u8 = 0x26;
/// SSPI command: read 32-bit configuration status register.
pub const SSPI_CMD_LSC_READ_STATUS: u8 = 0x3C;
/// SSPI command: reset configuration address counter.
pub const SSPI_CMD_LSC_INIT_ADDRESS: u8 = 0x46;
/// SSPI command: trigger refresh / reload.
pub const SSPI_CMD_LSC_REFRESH: u8 = 0x79;
/// SSPI command: enter raw bitstream burst download mode.
pub const SSPI_CMD_LSC_BITSTREAM_BURST: u8 = 0x7A;
/// SSPI command: enter offline ISC programming mode.
pub const SSPI_CMD_ISC_ENABLE: u8 = 0xC6;
/// SSPI command: read 32-bit device IDCODE.
pub const SSPI_CMD_READ_ID: u8 = 0xE0;
/// SSPI command: poll the single-byte configuration busy flag (bit 7 set while busy).
pub const SSPI_CMD_LSC_CHECK_BUSY: u8 = 0xF0;

/// Status register bit: device configuration succeeded and `DONE` is asserted.
pub const SSPI_STATUS_DONE: u32 = 1 << 8;
/// Status register bit: configuration / ISC mode is enabled.
pub const SSPI_STATUS_CFG_ENABLE: u32 = 1 << 9;
/// Status register bit: configuration engine is busy.
// PUBLIC-SDK: public ECP5 status register bit constant.
pub const SSPI_STATUS_BUSY: u32 = 1 << 12;
/// Status register bit: last configuration operation failed.
pub const SSPI_STATUS_FAIL: u32 = 1 << 13;

const SSPI_SNAP_MAGIC: [u8; 4] = *b"ESPI";
const SSPI_SNAP_VERSION: u16 = 1;
const SSPI_CMD_HEADER_LEN: usize = 4;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum SspiPhase {
    #[default]
    Idle,
    CommandHeader {
        buf: [u8; SSPI_CMD_HEADER_LEN],
        len: u8,
    },
    ReadResponse {
        data: [u8; 4],
        cursor: u8,
    },
    BitstreamBurst,
    ConsumeRemainder,
}

#[derive(Serialize, Deserialize)]
struct SspiSnapshot {
    magic: [u8; 4],
    version: u16,
    device_id: u32,
    cs_active: bool,
    programn: bool,
    initn: bool,
    done: bool,
    isc_enabled: bool,
    fail: bool,
    phase: SspiPhase,
    burst_buf: Vec<u8>,
    loaded: Option<Vec<u8>>,
}

/// Clean-room Lattice ECP5 Slave-SPI (SSPI) configuration state machine.
// PUBLIC-SDK: exported by `gndli_system::fpga` for SPI-attached FPGA configuration emulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ecp5SspiDevice {
    device: Ecp5DeviceId,
    cs_active: bool,
    programn: bool,
    initn: bool,
    done: bool,
    isc_enabled: bool,
    fail: bool,
    phase: SspiPhase,
    burst_buf: Vec<u8>,
    loaded: Option<Vec<u8>>,
    parsed: Option<Ecp5Bitstream>,
}

impl Ecp5SspiDevice {
    /// Create a fresh unconfigured SSPI target for `device` (`PROGRAMN = 1`, `INITN = 1`, `DONE = 0`).
    #[must_use]
    pub fn new(device: Ecp5DeviceId) -> Self {
        Self {
            device,
            cs_active: false,
            programn: true,
            initn: true,
            done: false,
            isc_enabled: false,
            fail: false,
            phase: SspiPhase::Idle,
            burst_buf: Vec::new(),
            loaded: None,
            parsed: None,
        }
    }

    /// Return the configured [`Ecp5DeviceId`].
    #[must_use]
    pub const fn device(&self) -> Ecp5DeviceId {
        self.device
    }

    /// Assert chip-select (`CSSPIN` low), starting a new SSPI command transaction.
    pub fn cs_assert(&mut self) {
        self.cs_active = true;
        self.phase = SspiPhase::CommandHeader {
            buf: [0; SSPI_CMD_HEADER_LEN],
            len: 0,
        };
    }

    /// Deassert chip-select (`CSSPIN` high), finalizing any active bitstream burst download.
    pub fn cs_deassert(&mut self) {
        if matches!(self.phase, SspiPhase::BitstreamBurst) {
            self.finalize_burst();
        }
        self.cs_active = false;
        self.phase = SspiPhase::Idle;
    }

    /// Drive active-low `PROGRAMN`. Pulling low (`false`) clears configuration and lowers `INITN`.
    pub fn set_programn(&mut self, high: bool) {
        self.programn = high;
        if !high {
            self.initn = false;
            self.done = false;
            self.isc_enabled = false;
            self.fail = false;
            self.burst_buf.clear();
            self.loaded = None;
            self.parsed = None;
            self.phase = SspiPhase::Idle;
        } else {
            self.initn = true;
        }
    }

    /// Shift one byte across MOSI/MISO while chip-select is asserted.
    pub fn transfer_byte(&mut self, tx: u8) -> u8 {
        if !self.cs_active || !self.programn {
            return 0xFF;
        }
        match self.phase {
            SspiPhase::Idle | SspiPhase::ConsumeRemainder => 0x00,
            SspiPhase::CommandHeader { mut buf, mut len } => {
                buf[usize::from(len)] = tx;
                len += 1;
                if usize::from(len) < SSPI_CMD_HEADER_LEN {
                    self.phase = SspiPhase::CommandHeader { buf, len };
                } else {
                    self.dispatch_command(buf);
                }
                0x00
            }
            SspiPhase::ReadResponse { data, cursor } => {
                let idx = usize::from(cursor);
                if let Some(&byte) = data.get(idx) {
                    self.phase = SspiPhase::ReadResponse {
                        data,
                        cursor: cursor.saturating_add(1),
                    };
                    byte
                } else {
                    0x00
                }
            }
            SspiPhase::BitstreamBurst => {
                self.burst_buf.push(tx);
                0x00
            }
        }
    }

    /// Execute a complete CS-framed full-duplex transaction (`cs_assert` -> bytes -> `cs_deassert`).
    pub fn transfer(&mut self, tx: &[u8]) -> Vec<u8> {
        self.cs_assert();
        let mut rx = Vec::with_capacity(tx.len());
        for &byte in tx {
            rx.push(self.transfer_byte(byte));
        }
        self.cs_deassert();
        rx
    }

    /// Return `true` if `DONE` is asserted (valid bitstream loaded).
    #[must_use]
    pub const fn done(&self) -> bool {
        self.done
    }

    /// Return `true` if `INITN` is high (ready for configuration).
    #[must_use]
    pub const fn initn(&self) -> bool {
        self.initn
    }

    /// Return `true` if the last configuration command failed.
    #[must_use]
    pub const fn fail(&self) -> bool {
        self.fail
    }

    /// Return `true` if ISC programming mode is currently enabled.
    #[must_use]
    pub const fn isc_enabled(&self) -> bool {
        self.isc_enabled
    }

    /// Compute the 32-bit status register returned by `LSC_READ_STATUS`.
    #[must_use]
    pub const fn status_reg(&self) -> u32 {
        let mut status = 0u32;
        if self.done {
            status |= SSPI_STATUS_DONE;
        }
        if self.isc_enabled {
            status |= SSPI_STATUS_CFG_ENABLE;
        }
        if self.fail {
            status |= SSPI_STATUS_FAIL;
        }
        status
    }

    /// Borrow the raw bytes of the last successfully verified bitstream, if any.
    #[must_use]
    pub fn loaded_bitstream(&self) -> Option<&[u8]> {
        self.loaded.as_deref()
    }

    /// Borrow the parsed [`Ecp5Bitstream`] of the last successfully verified bitstream, if any.
    #[must_use]
    pub const fn parsed_bitstream(&self) -> Option<&Ecp5Bitstream> {
        self.parsed.as_ref()
    }

    /// Serialize complete SSPI device state via `postcard`.
    pub fn snapshot(&self) -> Result<Vec<u8>, FpgaError> {
        let snap = SspiSnapshot {
            magic: SSPI_SNAP_MAGIC,
            version: SSPI_SNAP_VERSION,
            device_id: self.device.idcode(),
            cs_active: self.cs_active,
            programn: self.programn,
            initn: self.initn,
            done: self.done,
            isc_enabled: self.isc_enabled,
            fail: self.fail,
            phase: self.phase.clone(),
            burst_buf: self.burst_buf.clone(),
            loaded: self.loaded.clone(),
        };
        postcard_encode(&snap)
    }

    /// Restore complete SSPI device state from bytes produced by [`Self::snapshot`].
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), FpgaError> {
        let snap: SspiSnapshot = postcard_decode(bytes)?;
        if snap.magic != SSPI_SNAP_MAGIC || snap.version != SSPI_SNAP_VERSION {
            return Err(FpgaError::SnapshotMismatch(
                "invalid SSPI snapshot header".to_string(),
            ));
        }
        if snap.device_id != self.device.idcode() {
            return Err(FpgaError::SnapshotMismatch(format!(
                "expected device ID {:#010x}, got {:#010x}",
                self.device.idcode(),
                snap.device_id
            )));
        }
        let parsed = match &snap.loaded {
            Some(raw) => Some(Ecp5Bitstream::parse(raw)?),
            None => None,
        };
        self.cs_active = snap.cs_active;
        self.programn = snap.programn;
        self.initn = snap.initn;
        self.done = snap.done;
        self.isc_enabled = snap.isc_enabled;
        self.fail = snap.fail;
        self.phase = snap.phase;
        self.burst_buf = snap.burst_buf;
        self.loaded = snap.loaded;
        self.parsed = parsed;
        Ok(())
    }

    fn dispatch_command(&mut self, cmd: [u8; SSPI_CMD_HEADER_LEN]) {
        match cmd[0] {
            SSPI_CMD_READ_ID => {
                self.phase = SspiPhase::ReadResponse {
                    data: self.device.idcode().to_be_bytes(),
                    cursor: 0,
                };
            }
            SSPI_CMD_LSC_READ_STATUS => {
                self.phase = SspiPhase::ReadResponse {
                    data: self.status_reg().to_be_bytes(),
                    cursor: 0,
                };
            }
            SSPI_CMD_LSC_CHECK_BUSY => {
                self.phase = SspiPhase::ReadResponse {
                    data: [0; 4],
                    cursor: 0,
                };
            }
            SSPI_CMD_ISC_ENABLE => {
                self.isc_enabled = true;
                self.fail = false;
                self.phase = SspiPhase::ConsumeRemainder;
            }
            SSPI_CMD_ISC_DISABLE => {
                self.isc_enabled = false;
                self.phase = SspiPhase::ConsumeRemainder;
            }
            SSPI_CMD_ISC_ERASE => {
                if self.isc_enabled {
                    self.done = false;
                    self.fail = false;
                    self.burst_buf.clear();
                    self.loaded = None;
                    self.parsed = None;
                } else {
                    self.fail = true;
                }
                self.phase = SspiPhase::ConsumeRemainder;
            }
            SSPI_CMD_LSC_INIT_ADDRESS => {
                if self.isc_enabled {
                    self.burst_buf.clear();
                    self.fail = false;
                } else {
                    self.fail = true;
                }
                self.phase = SspiPhase::ConsumeRemainder;
            }
            SSPI_CMD_LSC_BITSTREAM_BURST => {
                if self.isc_enabled {
                    self.burst_buf.clear();
                    self.done = false;
                    self.fail = false;
                    self.phase = SspiPhase::BitstreamBurst;
                } else {
                    self.fail = true;
                    self.phase = SspiPhase::ConsumeRemainder;
                }
            }
            SSPI_CMD_LSC_REFRESH => {
                self.isc_enabled = false;
                self.initn = true;
                self.done = false;
                self.fail = false;
                self.burst_buf.clear();
                self.phase = SspiPhase::ConsumeRemainder;
            }
            _ => {
                self.fail = true;
                self.phase = SspiPhase::ConsumeRemainder;
            }
        }
    }

    fn finalize_burst(&mut self) {
        match Ecp5Bitstream::parse(&self.burst_buf) {
            Ok(parsed) => {
                let id_ok = parsed.device.is_none_or(|dev| dev == self.device);
                if id_ok && parsed.done_seen {
                    self.loaded = Some(self.burst_buf.clone());
                    self.parsed = Some(parsed);
                    self.done = true;
                    self.fail = false;
                } else {
                    self.done = false;
                    self.fail = true;
                }
            }
            Err(_err) => {
                self.done = false;
                self.fail = true;
            }
        }
    }
}

impl SpiDevice for Ecp5SspiDevice {
    fn transfer(&mut self, tx: &[u8], rx: &mut [u8]) -> Result<(), BusError> {
        self.cs_assert();
        let total = tx.len().max(rx.len());
        for i in 0..total {
            let out_byte = tx.get(i).copied().unwrap_or(0x00);
            let in_byte = self.transfer_byte(out_byte);
            if let Some(slot) = rx.get_mut(i) {
                *slot = in_byte;
            }
        }
        self.cs_deassert();
        Ok(())
    }

    fn reset(&mut self) {
        *self = Self::new(self.device);
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        Self::snapshot(self).map_err(|err| BusError::DeviceFault {
            component: "ecp5_sspi".to_string(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        Self::restore(self, data).map_err(|err| BusError::SnapshotCorrupt {
            component: "ecp5_sspi".to_string(),
            msg: err.to_string(),
        })
    }
}
