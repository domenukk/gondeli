// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room ARM PrimeCell PL031 Real Time Clock (RTC) peripheral.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic (defaults to epoch `0`
//! with progression derived solely from [`SimTime`]), and canonical `postcard` snapshot/restore
//! rejecting trailing bytes.

#![forbid(unsafe_code)]

use core::any::Any;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::time::{PICOSECONDS_PER_SECOND, SimTime};
use crate::trust::BusTxn;

/// Default MMIO aperture size of [`Pl031Rtc`] (`4 KiB`).
pub const PL031_SIZE: u64 = 0x1000;

const REG_RTCDR: u64 = 0x000;
const REG_RTCMR: u64 = 0x004;
const REG_RTCLR: u64 = 0x008;
const REG_RTCCR: u64 = 0x00c;
const REG_RTCIMSC: u64 = 0x010;
const REG_RTCRIS: u64 = 0x014;
const REG_RTCMIS: u64 = 0x018;
const REG_RTCICR: u64 = 0x01c;

const BIT0: u32 = 1 << 0;

/// ARM PrimeCell PL031 Real Time Clock (RTC) peripheral.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pl031Rtc {
    name: String,
    irq: Option<u32>,
    initial_epoch: u32,
    counter: u32,
    mr: u32,
    lr: u32,
    cr: u32,
    imsc: u32,
    ris: u32,
    last_tick_secs: u128,
}

impl Default for Pl031Rtc {
    fn default() -> Self {
        Self::new("pl031", Some(34))
    }
}

impl Pl031Rtc {
    /// Create a new enabled PL031 RTC starting at epoch `0` for strict determinism.
    #[must_use]
    pub fn new(name: impl Into<String>, irq: Option<u32>) -> Self {
        Self {
            name: name.into(),
            irq,
            initial_epoch: 0,
            counter: 0,
            mr: 0,
            lr: 0,
            cr: BIT0,
            imsc: 0,
            ris: 0,
            last_tick_secs: 0,
        }
    }

    /// Override the initial deterministic epoch (in seconds) used at creation and [`Peripheral::reset`].
    #[must_use]
    pub const fn with_initial_epoch(mut self, epoch_secs: u32) -> Self {
        self.initial_epoch = epoch_secs;
        self.counter = epoch_secs;
        self.lr = epoch_secs;
        self
    }

    /// Return the current 32-bit RTC data register value (`RTCDR`).
    #[must_use]
    pub const fn data(&self) -> u32 {
        self.counter
    }
}

impl Peripheral for Pl031Rtc {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        PL031_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val: u32 = match offset {
            REG_RTCDR => self.counter,
            REG_RTCMR => self.mr,
            REG_RTCLR => self.lr,
            REG_RTCCR => self.cr & BIT0,
            REG_RTCIMSC => self.imsc & BIT0,
            REG_RTCRIS => self.ris & BIT0,
            REG_RTCMIS => self.ris & self.imsc & BIT0,
            REG_RTCICR => 0,
            // ARM PrimeCell PL031 r1p0 peripheral and PrimeCell identification registers.
            0xfe0 => 0x31,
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
            REG_RTCMR => self.mr = val,
            REG_RTCLR => {
                self.lr = val;
                self.counter = val;
            }
            REG_RTCCR => self.cr = val & BIT0,
            REG_RTCIMSC => self.imsc = val & BIT0,
            REG_RTCICR if (val & BIT0) != 0 => {
                self.ris = 0;
            }
            _ => {}
        }
        Ok(())
    }

    fn tick(&mut self, now: SimTime) -> Result<(), BusError> {
        let now_secs = now.as_ps() / PICOSECONDS_PER_SECOND;
        if now_secs <= self.last_tick_secs {
            return Ok(());
        }
        let delta = now_secs - self.last_tick_secs;
        self.last_tick_secs = now_secs;
        if (self.cr & BIT0) == 0 {
            return Ok(());
        }
        let prev = self.counter;
        let dist = u128::from(self.mr.wrapping_sub(prev));
        let crossed = if dist == 0 {
            delta >= (1u128 << 32)
        } else {
            delta >= dist
        };
        self.counter = prev.wrapping_add(delta as u32);
        if crossed {
            self.ris = BIT0;
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        if (self.ris & self.imsc & BIT0) != 0 {
            self.irq
        } else {
            None
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.counter = self.initial_epoch;
        self.mr = 0;
        self.lr = self.initial_epoch;
        self.cr = BIT0;
        self.imsc = 0;
        self.ris = 0;
        self.last_tick_secs = 0;
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|err| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: err.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "trailing bytes in PL031 snapshot".to_string(),
            });
        }
        if (decoded.cr & !BIT0) != 0 || (decoded.imsc & !BIT0) != 0 || (decoded.ris & !BIT0) != 0 {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "reserved PL031 control/interrupt bits set in snapshot".to_string(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::ChipId;
    use crate::trust::{AccessKind, SecurityState};

    fn dummy_txn(offset: u64) -> BusTxn {
        BusTxn::cpu(
            ChipId(0),
            offset,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1,
        )
    }

    fn rd32(rtc: &mut Pl031Rtc, offset: u64) -> u32 {
        let mut buf = [0u8; 4];
        rtc.read(offset, &dummy_txn(offset), &mut buf).unwrap();
        u32::from_le_bytes(buf)
    }

    fn wr32(rtc: &mut Pl031Rtc, offset: u64, val: u32) {
        rtc.write(offset, &dummy_txn(offset), &val.to_le_bytes())
            .unwrap();
    }

    #[test]
    fn primecell_ids_and_initial_epoch() {
        let mut rtc = Pl031Rtc::new("rtc0", Some(34));
        assert_eq!(rtc.size(), PL031_SIZE);
        assert_eq!(rd32(&mut rtc, REG_RTCDR), 0);
        assert_eq!(rd32(&mut rtc, REG_RTCCR), 1);
        let ids: [u32; 8] =
            [0xfe0, 0xfe4, 0xfe8, 0xfec, 0xff0, 0xff4, 0xff8, 0xffc].map(|off| rd32(&mut rtc, off));
        assert_eq!(ids, [0x31, 0x10, 0x14, 0x00, 0x0d, 0xf0, 0x05, 0xb1]);

        // Booting with counter == mr == 0 must not spuriously assert an interrupt.
        wr32(&mut rtc, REG_RTCIMSC, 1);
        rtc.tick(SimTime(PICOSECONDS_PER_SECOND)).unwrap();
        assert_eq!(rd32(&mut rtc, REG_RTCDR), 1);
        assert_eq!(rd32(&mut rtc, REG_RTCRIS), 0);
        assert_eq!(rtc.pending_irq(), None);

        let mut seeded = Pl031Rtc::new("rtc1", None).with_initial_epoch(1_700_000_000);
        assert_eq!(seeded.data(), 1_700_000_000);
        assert_eq!(rd32(&mut seeded, REG_RTCLR), 1_700_000_000);
    }

    #[test]
    fn load_enable_pause_and_match_irq_including_wrap() {
        let mut rtc = Pl031Rtc::new("rtc0", Some(34));
        rtc.tick(SimTime(3 * PICOSECONDS_PER_SECOND)).unwrap();
        assert_eq!(rd32(&mut rtc, REG_RTCDR), 3);

        // Load register immediately updates RTCDR; RO write to RTCDR is ignored.
        wr32(&mut rtc, REG_RTCLR, 100);
        wr32(&mut rtc, REG_RTCDR, 999);
        assert_eq!(rd32(&mut rtc, REG_RTCDR), 100);
        assert_eq!(rd32(&mut rtc, REG_RTCLR), 100);

        // Disabling pauses counting without jumping on re-enable.
        wr32(&mut rtc, REG_RTCCR, 0);
        rtc.tick(SimTime(10 * PICOSECONDS_PER_SECOND)).unwrap();
        assert_eq!(rd32(&mut rtc, REG_RTCDR), 100);
        wr32(&mut rtc, REG_RTCCR, 1);

        // Program match at 105; coarse tick to +8 crosses 105 and sets RIS (masked until IMSC=1).
        wr32(&mut rtc, REG_RTCMR, 105);
        rtc.tick(SimTime(18 * PICOSECONDS_PER_SECOND)).unwrap();
        assert_eq!(rd32(&mut rtc, REG_RTCDR), 108);
        assert_eq!(rd32(&mut rtc, REG_RTCRIS), 1);
        assert_eq!(rd32(&mut rtc, REG_RTCMIS), 0);
        assert_eq!(rtc.pending_irq(), None);

        wr32(&mut rtc, REG_RTCIMSC, 1);
        assert_eq!(rd32(&mut rtc, REG_RTCMIS), 1);
        assert_eq!(rtc.pending_irq(), Some(34));

        wr32(&mut rtc, REG_RTCICR, 1);
        assert_eq!(rd32(&mut rtc, REG_RTCRIS), 0);
        assert_eq!(rtc.pending_irq(), None);

        // 32-bit wraparound match crossing.
        wr32(&mut rtc, REG_RTCLR, u32::MAX - 1);
        wr32(&mut rtc, REG_RTCMR, 1);
        rtc.tick(SimTime(22 * PICOSECONDS_PER_SECOND)).unwrap();
        assert_eq!(rd32(&mut rtc, REG_RTCDR), 2);
        assert_eq!(rtc.pending_irq(), Some(34));
    }

    #[test]
    fn snapshot_restore_validation_and_reset() {
        let mut rtc = Pl031Rtc::new("rtc0", Some(34)).with_initial_epoch(50);
        wr32(&mut rtc, REG_RTCMR, 55);
        wr32(&mut rtc, REG_RTCIMSC, 1);
        rtc.tick(SimTime(5 * PICOSECONDS_PER_SECOND)).unwrap();
        assert_eq!(rtc.pending_irq(), Some(34));

        let snap = rtc.snapshot().unwrap();
        let mut trailing = snap.clone();
        trailing.push(0xaa);
        assert!(matches!(
            rtc.restore(&trailing),
            Err(BusError::SnapshotCorrupt { .. })
        ));

        let mut restored = Pl031Rtc::new("rtc0", Some(34));
        restored.restore(&snap).unwrap();
        assert_eq!(restored, rtc);

        restored.reset().unwrap();
        assert_eq!(restored.data(), 50);
        assert_eq!(rd32(&mut restored, REG_RTCMR), 0);
        assert_eq!(rd32(&mut restored, REG_RTCCR), 1);
        assert_eq!(restored.pending_irq(), None);
    }
}
