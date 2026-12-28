//! Clean-room VirtIO device backends: [`VirtioBlk`], [`VirtioConsole`], and [`VirtioRng`].

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::mmu::PhysMem;
use crate::periph::virtio::{
    DEFAULT_VIRTIO_RNG_SEED, VIRTIO_BLK_S_IOERR, VIRTIO_BLK_S_OK, VIRTIO_BLK_S_UNSUPP,
    VIRTIO_BLK_SECTOR_SIZE, VIRTIO_BLK_T_FLUSH, VIRTIO_BLK_T_IN, VIRTIO_BLK_T_OUT, VIRTIO_DEV_BLK,
    VIRTIO_DEV_CONSOLE, VIRTIO_DEV_RNG, VIRTIO_F_VERSION_1, VirtioDevice, VirtqChain,
};

/// Copy-on-write in-memory VirtIO block device (`virtio-blk`, `IN`/`OUT`/`FLUSH`).
#[derive(Clone, Debug)]
pub struct VirtioBlk {
    base: Arc<Vec<u8>>,
    num_sectors: u64,
    dirty_sectors: BTreeMap<u64, Vec<u8>>,
    read_only: bool,
    flush_count: u64,
}

#[derive(Serialize, Deserialize)]
struct VirtioBlkSnapshot {
    num_sectors: u64,
    dirty_sectors: BTreeMap<u64, Vec<u8>>,
    read_only: bool,
    flush_count: u64,
}

impl VirtioBlk {
    /// Create a zero-initialized CoW block device with `num_sectors` 512-byte sectors.
    #[must_use]
    pub fn new(num_sectors: u64) -> Self {
        Self {
            base: Arc::new(Vec::new()),
            num_sectors,
            dirty_sectors: BTreeMap::new(),
            read_only: false,
            flush_count: 0,
        }
    }

    /// Create a CoW block device backed by an existing image (length must be a multiple of 512).
    pub fn from_image(image: Vec<u8>, read_only: bool) -> Result<Self, BusError> {
        if !image.len().is_multiple_of(VIRTIO_BLK_SECTOR_SIZE) {
            return Err(BusError::InvalidSize {
                size: image.len() as u64,
            });
        }
        let num_sectors = (image.len() / VIRTIO_BLK_SECTOR_SIZE) as u64;
        Ok(Self {
            base: Arc::new(image),
            num_sectors,
            dirty_sectors: BTreeMap::new(),
            read_only,
            flush_count: 0,
        })
    }

    /// Mark the block device read-only or writable.
    pub fn set_read_only(&mut self, read_only: bool) {
        self.read_only = read_only;
    }

    /// Return the total capacity in 512-byte sectors.
    #[must_use]
    pub const fn num_sectors(&self) -> u64 {
        self.num_sectors
    }

    /// Return the number of dirty CoW sectors written since creation or last restore.
    #[must_use]
    pub fn dirty_sector_count(&self) -> usize {
        self.dirty_sectors.len()
    }

    /// Return the number of `VIRTIO_BLK_T_FLUSH` requests completed.
    #[must_use]
    pub const fn flush_count(&self) -> u64 {
        self.flush_count
    }

    /// Read a single 512-byte sector into `out`.
    pub fn read_sector(&self, sector: u64, out: &mut [u8; VIRTIO_BLK_SECTOR_SIZE]) -> bool {
        if sector >= self.num_sectors {
            return false;
        }
        if let Some(dirty) = self.dirty_sectors.get(&sector) {
            out.copy_from_slice(dirty);
            return true;
        }
        let off = (sector as usize).saturating_mul(VIRTIO_BLK_SECTOR_SIZE);
        if off.saturating_add(VIRTIO_BLK_SECTOR_SIZE) <= self.base.len() {
            out.copy_from_slice(&self.base[off..off + VIRTIO_BLK_SECTOR_SIZE]);
        } else {
            out.fill(0);
        }
        true
    }

    /// Write a single 512-byte sector into the CoW dirty overlay.
    pub fn write_sector(&mut self, sector: u64, data: &[u8; VIRTIO_BLK_SECTOR_SIZE]) -> bool {
        if sector >= self.num_sectors || self.read_only {
            return false;
        }
        let _prev = self.dirty_sectors.insert(sector, data.to_vec());
        true
    }
}

impl VirtioDevice for VirtioBlk {
    fn device_id(&self) -> u32 {
        VIRTIO_DEV_BLK
    }

    fn device_features(&self) -> u64 {
        // Bit 5 = VIRTIO_BLK_F_RO, Bit 6 = VIRTIO_BLK_F_BLK_SIZE, Bit 9 = VIRTIO_BLK_F_FLUSH.
        VIRTIO_F_VERSION_1 | (1 << 6) | (1 << 9) | if self.read_only { 1 << 5 } else { 0 }
    }

    fn num_queues(&self) -> usize {
        1
    }

    fn read_config(&self, offset: u64, buf: &mut [u8]) -> Result<(), BusError> {
        let mut cfg = [0u8; 32];
        cfg[0..8].copy_from_slice(&self.num_sectors.to_le_bytes());
        cfg[20..24].copy_from_slice(&(VIRTIO_BLK_SECTOR_SIZE as u32).to_le_bytes());
        for (i, slot) in buf.iter_mut().enumerate() {
            let idx = offset.saturating_add(i as u64) as usize;
            *slot = cfg.get(idx).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: &VirtqChain,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, BusError> {
        if queue_idx != 0 {
            return Err(BusError::DeviceFault {
                component: "virtio-blk".to_string(),
                msg: format!("unexpected queue {queue_idx}"),
            });
        }
        let req = chain.read_all(mem, "virtio-blk")?;
        if req.len() < 16 {
            chain.write_status_byte(mem, VIRTIO_BLK_S_IOERR, "virtio-blk")?;
            return Ok(1);
        }
        let req_type = u32::from_le_bytes([req[0], req[1], req[2], req[3]]);
        let sector = u64::from_le_bytes([
            req[8], req[9], req[10], req[11], req[12], req[13], req[14], req[15],
        ]);
        let writable_total = chain.writable_len();
        if writable_total == 0 {
            return Err(BusError::DeviceFault {
                component: "virtio-blk".to_string(),
                msg: "virtio-blk request missing writable status byte".to_string(),
            });
        }
        match req_type {
            VIRTIO_BLK_T_IN => {
                let data_len = writable_total - 1;
                if !data_len.is_multiple_of(VIRTIO_BLK_SECTOR_SIZE) {
                    chain.write_status_byte(mem, VIRTIO_BLK_S_IOERR, "virtio-blk")?;
                    return Ok(1);
                }
                let n_sec = (data_len / VIRTIO_BLK_SECTOR_SIZE) as u64;
                let Some(end_sec) = sector.checked_add(n_sec) else {
                    chain.write_status_byte(mem, VIRTIO_BLK_S_IOERR, "virtio-blk")?;
                    return Ok(1);
                };
                if end_sec > self.num_sectors {
                    chain.write_status_byte(mem, VIRTIO_BLK_S_IOERR, "virtio-blk")?;
                    return Ok(1);
                }
                let mut payload = vec![0u8; data_len + 1];
                for i in 0..n_sec {
                    let mut tmp = [0u8; VIRTIO_BLK_SECTOR_SIZE];
                    let _ok = self.read_sector(sector + i, &mut tmp);
                    let off = (i as usize) * VIRTIO_BLK_SECTOR_SIZE;
                    payload[off..off + VIRTIO_BLK_SECTOR_SIZE].copy_from_slice(&tmp);
                }
                payload[data_len] = VIRTIO_BLK_S_OK;
                let written = chain.write_bytes(mem, &payload, "virtio-blk")?;
                Ok(written as u32)
            }
            VIRTIO_BLK_T_OUT => {
                let payload = &req[16..];
                if self.read_only || !payload.len().is_multiple_of(VIRTIO_BLK_SECTOR_SIZE) {
                    chain.write_status_byte(mem, VIRTIO_BLK_S_IOERR, "virtio-blk")?;
                    return Ok(1);
                }
                let n_sec = (payload.len() / VIRTIO_BLK_SECTOR_SIZE) as u64;
                let Some(end_sec) = sector.checked_add(n_sec) else {
                    chain.write_status_byte(mem, VIRTIO_BLK_S_IOERR, "virtio-blk")?;
                    return Ok(1);
                };
                if end_sec > self.num_sectors {
                    chain.write_status_byte(mem, VIRTIO_BLK_S_IOERR, "virtio-blk")?;
                    return Ok(1);
                }
                for i in 0..n_sec {
                    let off = (i as usize) * VIRTIO_BLK_SECTOR_SIZE;
                    let mut tmp = [0u8; VIRTIO_BLK_SECTOR_SIZE];
                    tmp.copy_from_slice(&payload[off..off + VIRTIO_BLK_SECTOR_SIZE]);
                    let _ok = self.write_sector(sector + i, &tmp);
                }
                chain.write_status_byte(mem, VIRTIO_BLK_S_OK, "virtio-blk")?;
                Ok(1)
            }
            VIRTIO_BLK_T_FLUSH => {
                self.flush_count = self.flush_count.saturating_add(1);
                chain.write_status_byte(mem, VIRTIO_BLK_S_OK, "virtio-blk")?;
                Ok(1)
            }
            _ => {
                chain.write_status_byte(mem, VIRTIO_BLK_S_UNSUPP, "virtio-blk")?;
                Ok(1)
            }
        }
    }

    fn reset(&mut self) {
        self.flush_count = 0;
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let wire = VirtioBlkSnapshot {
            num_sectors: self.num_sectors,
            dirty_sectors: self.dirty_sectors.clone(),
            read_only: self.read_only,
            flush_count: self.flush_count,
        };
        postcard::to_allocvec(&wire).map_err(|e| BusError::SnapshotCorrupt {
            component: "virtio-blk".to_string(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (wire, trailing): (VirtioBlkSnapshot, &[u8]) = postcard::take_from_bytes(data)
            .map_err(|e| BusError::SnapshotCorrupt {
                component: "virtio-blk".to_string(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: "virtio-blk".to_string(),
                msg: "trailing bytes in virtio-blk snapshot".to_string(),
            });
        }
        if wire.num_sectors != self.num_sectors {
            return Err(BusError::SnapshotCorrupt {
                component: "virtio-blk".to_string(),
                msg: format!(
                    "sector count mismatch: expected {}, got {}",
                    self.num_sectors, wire.num_sectors
                ),
            });
        }
        for (&sec, bytes) in &wire.dirty_sectors {
            if sec >= self.num_sectors || bytes.len() != VIRTIO_BLK_SECTOR_SIZE {
                return Err(BusError::SnapshotCorrupt {
                    component: "virtio-blk".to_string(),
                    msg: format!("invalid dirty sector {sec}"),
                });
            }
        }
        self.dirty_sectors = wire.dirty_sectors;
        self.read_only = wire.read_only;
        self.flush_count = wire.flush_count;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Maximum buffered TX or RX bytes retained by [`VirtioConsole`] (`4 MiB`).
const MAX_CONSOLE_BUFFER: usize = 4 * 1024 * 1024;

/// VirtIO console device (`virtio-console`) with RX FIFO (queue 0) and TX capture (queue 1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioConsole {
    cols: u16,
    rows: u16,
    rx_fifo: VecDeque<u8>,
    tx_log: Vec<u8>,
}

impl Default for VirtioConsole {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtioConsole {
    /// Create a default `80x24` VirtIO console.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cols: 80,
            rows: 24,
            rx_fifo: VecDeque::new(),
            tx_log: Vec::new(),
        }
    }

    /// Enqueue host-to-guest bytes into the RX FIFO (drained by queue 0, capped at `4 MiB`).
    pub fn push_rx(&mut self, bytes: &[u8]) {
        let avail = MAX_CONSOLE_BUFFER.saturating_sub(self.rx_fifo.len());
        self.rx_fifo.extend(bytes.iter().take(avail).copied());
    }

    /// Return the number of unread bytes waiting in the RX FIFO.
    #[must_use]
    pub fn rx_len(&self) -> usize {
        self.rx_fifo.len()
    }

    /// Borrow captured guest-to-host TX bytes.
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
        crate::periph::uart::drain_vec_up_to(&mut self.tx_log, max_bytes)
    }
}

impl VirtioDevice for VirtioConsole {
    fn device_id(&self) -> u32 {
        VIRTIO_DEV_CONSOLE
    }

    fn device_features(&self) -> u64 {
        // Bit 0 = VIRTIO_CONSOLE_F_SIZE.
        VIRTIO_F_VERSION_1 | (1 << 0)
    }

    fn num_queues(&self) -> usize {
        2
    }

    fn can_process_queue(&self, queue_idx: usize) -> bool {
        match queue_idx {
            0 => !self.rx_fifo.is_empty(),
            _ => true,
        }
    }

    fn pending_host_queue(&self) -> Option<u16> {
        (!self.rx_fifo.is_empty()).then_some(0)
    }

    fn read_config(&self, offset: u64, buf: &mut [u8]) -> Result<(), BusError> {
        let mut cfg = [0u8; 4];
        cfg[0..2].copy_from_slice(&self.cols.to_le_bytes());
        cfg[2..4].copy_from_slice(&self.rows.to_le_bytes());
        for (i, slot) in buf.iter_mut().enumerate() {
            let idx = offset.saturating_add(i as u64) as usize;
            *slot = cfg.get(idx).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: &VirtqChain,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, BusError> {
        match queue_idx {
            0 => {
                let cap = chain.writable_len().min(self.rx_fifo.len());
                let mut tmp = Vec::with_capacity(cap);
                for _ in 0..cap {
                    if let Some(b) = self.rx_fifo.pop_front() {
                        tmp.push(b);
                    }
                }
                let written = chain.write_bytes(mem, &tmp, "virtio-console")?;
                Ok(written as u32)
            }
            1 => {
                let data = chain.read_all(mem, "virtio-console")?;
                if self.tx_log.len().saturating_add(data.len()) > MAX_CONSOLE_BUFFER {
                    return Err(BusError::DeviceFault {
                        component: "virtio-console".to_string(),
                        msg: format!("TX buffer exceeded {MAX_CONSOLE_BUFFER} bytes"),
                    });
                }
                self.tx_log.extend_from_slice(&data);
                Ok(0)
            }
            _ => Err(BusError::DeviceFault {
                component: "virtio-console".to_string(),
                msg: format!("unexpected queue {queue_idx}"),
            }),
        }
    }

    fn reset(&mut self) {
        self.rx_fifo.clear();
        self.tx_log.clear();
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::SnapshotCorrupt {
            component: "virtio-console".to_string(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: "virtio-console".to_string(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty()
            || decoded.tx_log.len() > MAX_CONSOLE_BUFFER
            || decoded.rx_fifo.len() > MAX_CONSOLE_BUFFER
        {
            return Err(BusError::SnapshotCorrupt {
                component: "virtio-console".to_string(),
                msg: "invalid virtio-console snapshot".to_string(),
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

/// Deterministic seeded `xorshift64*` VirtIO entropy device (`virtio-rng`, zero host RNG).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioRng {
    seed: u64,
    state: u64,
}

impl Default for VirtioRng {
    fn default() -> Self {
        Self::new(DEFAULT_VIRTIO_RNG_SEED)
    }
}

impl VirtioRng {
    /// Construct a deterministic `VirtioRng` initialized from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        let init = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        Self { seed, state: init }
    }

    /// Generate the next deterministic `u64` via `xorshift64*`.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Fill `buf` with deterministic `xorshift64*` bytes (little-endian).
    pub fn fill_bytes(&mut self, buf: &mut [u8]) {
        let mut off = 0usize;
        while off < buf.len() {
            let word = self.next_u64().to_le_bytes();
            let take = (buf.len() - off).min(8);
            buf[off..off + take].copy_from_slice(&word[..take]);
            off += take;
        }
    }
}

impl VirtioDevice for VirtioRng {
    fn device_id(&self) -> u32 {
        VIRTIO_DEV_RNG
    }

    fn device_features(&self) -> u64 {
        VIRTIO_F_VERSION_1
    }

    fn num_queues(&self) -> usize {
        1
    }

    fn read_config(&self, _offset: u64, buf: &mut [u8]) -> Result<(), BusError> {
        buf.fill(0);
        Ok(())
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: &VirtqChain,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, BusError> {
        if queue_idx != 0 {
            return Err(BusError::DeviceFault {
                component: "virtio-rng".to_string(),
                msg: format!("unexpected queue {queue_idx}"),
            });
        }
        let len = chain.writable_len();
        let mut out = vec![0u8; len];
        self.fill_bytes(&mut out);
        let written = chain.write_bytes(mem, &out, "virtio-rng")?;
        Ok(written as u32)
    }

    fn reset(&mut self) {
        let seed = self.seed;
        *self = Self::new(seed);
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::SnapshotCorrupt {
            component: "virtio-rng".to_string(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: "virtio-rng".to_string(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty() || decoded.state == 0 {
            return Err(BusError::SnapshotCorrupt {
                component: "virtio-rng".to_string(),
                msg: "invalid virtio-rng snapshot".to_string(),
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
