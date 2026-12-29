//! Clean-room VirtIO MMIO v2 transport and `blk`/`console`/`rng` devices (`P1-2`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic (zero host RNG), and
//! bounds-checked on every split-virtqueue descriptor chain (chain-length cap `<= 1024` and
//! visited-index cycle rejection).

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::VecDeque;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::firewall_ip::VirtioDmaConfig;
use crate::mmu::PhysMem;
use crate::trust::BusTxn;

pub use super::virtio_devs::{VirtioBlk, VirtioConsole, VirtioRng};

/// Standard MMIO aperture size for one [`VirtioMmio`] slot (`4 KiB`, page-aligned).
pub const VIRTIO_MMIO_SIZE: u64 = 0x1000;

/// VirtIO MMIO magic value (`"virt"` in little-endian).
pub const VIRTIO_MMIO_MAGIC: u32 = 0x7472_6976;

/// VirtIO MMIO modern transport version (`2`).
pub const VIRTIO_MMIO_VERSION: u32 = 2;

/// Clean-room Gondeli VirtIO vendor identifier (`"GNDL"`).
pub const VIRTIO_MMIO_VENDOR_ID: u32 = 0x474e_444c;

/// VirtIO 1.x version feature bit (`VIRTIO_F_VERSION_1`).
pub const VIRTIO_F_VERSION_1: u64 = 1u64 << 32;

/// Maximum entries per split virtqueue.
pub const VIRTIO_MAX_QUEUE_SIZE: u32 = 256;

/// Hard cap on descriptor chain length to bound guest-driven walks.
pub const VIRTIO_MAX_DESC_CHAIN: usize = 1024;

/// Maximum total readable/writable byte span per virtqueue chain (`16 MiB`).
pub const VIRTIO_MAX_CHAIN_BYTES: usize = 16 * 1024 * 1024;

/// Maximum pending queue notifications buffered before draining.
const MAX_PENDING_NOTIFIES: usize = 256;

/// VirtIO device ID for block storage (`virtio-blk`).
pub const VIRTIO_DEV_BLK: u32 = 2;
/// VirtIO device ID for console (`virtio-console`).
pub const VIRTIO_DEV_CONSOLE: u32 = 3;
/// VirtIO device ID for entropy source (`virtio-rng`).
pub const VIRTIO_DEV_RNG: u32 = 4;

/// MMIO register: magic value (`RO`).
pub const VIRTIO_MMIO_REG_MAGIC: u64 = 0x000;
/// MMIO register: version (`RO`, `2`).
pub const VIRTIO_MMIO_REG_VERSION: u64 = 0x004;
/// MMIO register: device ID (`RO`).
pub const VIRTIO_MMIO_REG_DEVICE_ID: u64 = 0x008;
/// MMIO register: vendor ID (`RO`).
pub const VIRTIO_MMIO_REG_VENDOR_ID: u64 = 0x00c;
/// MMIO register: device feature word (`RO`).
pub const VIRTIO_MMIO_REG_DEVICE_FEATURES: u64 = 0x010;
/// MMIO register: device feature word selector (`WO`).
pub const VIRTIO_MMIO_REG_DEVICE_FEATURES_SEL: u64 = 0x014;
/// MMIO register: driver feature word (`WO`).
pub const VIRTIO_MMIO_REG_DRIVER_FEATURES: u64 = 0x020;
/// MMIO register: driver feature word selector (`WO`).
pub const VIRTIO_MMIO_REG_DRIVER_FEATURES_SEL: u64 = 0x024;
/// MMIO register: queue selector (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_SEL: u64 = 0x030;
/// MMIO register: maximum queue size (`RO`).
pub const VIRTIO_MMIO_REG_QUEUE_NUM_MAX: u64 = 0x034;
/// MMIO register: configured queue size (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_NUM: u64 = 0x038;
/// MMIO register: queue ready flag (`RW`).
pub const VIRTIO_MMIO_REG_QUEUE_READY: u64 = 0x044;
/// MMIO register: queue doorbell (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_NOTIFY: u64 = 0x050;
/// MMIO register: interrupt status (`RO`).
pub const VIRTIO_MMIO_REG_INTERRUPT_STATUS: u64 = 0x060;
/// MMIO register: interrupt acknowledge (`WO`).
pub const VIRTIO_MMIO_REG_INTERRUPT_ACK: u64 = 0x064;
/// MMIO register: device status (`RW`; writing `0` triggers reset).
pub const VIRTIO_MMIO_REG_STATUS: u64 = 0x070;
/// MMIO register: descriptor area low 32 bits (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_DESC_LOW: u64 = 0x080;
/// MMIO register: descriptor area high 32 bits (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_DESC_HIGH: u64 = 0x084;
/// MMIO register: driver (available) ring low 32 bits (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW: u64 = 0x090;
/// MMIO register: driver (available) ring high 32 bits (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_DRIVER_HIGH: u64 = 0x094;
/// MMIO register: device (used) ring low 32 bits (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW: u64 = 0x0a0;
/// MMIO register: device (used) ring high 32 bits (`WO`).
pub const VIRTIO_MMIO_REG_QUEUE_DEVICE_HIGH: u64 = 0x0a4;
/// MMIO register: configuration generation counter (`RO`).
pub const VIRTIO_MMIO_REG_CONFIG_GEN: u64 = 0x0fc;
/// MMIO register: device-specific configuration space base.
pub const VIRTIO_MMIO_REG_CONFIG_BASE: u64 = 0x100;

/// Status bit: guest OS found the device.
pub const VIRTIO_STATUS_ACKNOWLEDGE: u32 = 1 << 0;
/// Status bit: guest driver loaded.
pub const VIRTIO_STATUS_DRIVER: u32 = 1 << 1;
/// Status bit: driver ready to drive device.
pub const VIRTIO_STATUS_DRIVER_OK: u32 = 1 << 2;
/// Status bit: feature negotiation complete.
pub const VIRTIO_STATUS_FEATURES_OK: u32 = 1 << 3;
/// Status bit: fatal error encountered; reset required.
pub const VIRTIO_STATUS_NEEDS_RESET: u32 = 1 << 6;
/// Status bit: driver failed initialization.
pub const VIRTIO_STATUS_FAILED: u32 = 1 << 7;

/// Interrupt status bit: used buffer notification.
pub const VIRTIO_IRQ_USED_RING: u32 = 1 << 0;
/// Interrupt status bit: configuration change notification.
pub const VIRTIO_IRQ_CONFIG_CHANGE: u32 = 1 << 1;

/// Descriptor flag: descriptor continues via `next`.
pub const VRING_DESC_F_NEXT: u16 = 1 << 0;
/// Descriptor flag: buffer is device-writable (otherwise device-readable).
pub const VRING_DESC_F_WRITE: u16 = 1 << 1;
/// Descriptor flag: buffer contains indirect descriptor table (not advertised; rejected).
pub const VRING_DESC_F_INDIRECT: u16 = 1 << 2;

/// VirtIO block sector size in bytes.
pub const VIRTIO_BLK_SECTOR_SIZE: usize = 512;
/// VirtIO block request type: read sectors.
pub const VIRTIO_BLK_T_IN: u32 = 0;
/// VirtIO block request type: write sectors.
pub const VIRTIO_BLK_T_OUT: u32 = 1;
/// VirtIO block request type: flush volatile writes.
pub const VIRTIO_BLK_T_FLUSH: u32 = 4;
/// VirtIO block status: success.
pub const VIRTIO_BLK_S_OK: u8 = 0;
/// VirtIO block status: device or request error.
pub const VIRTIO_BLK_S_IOERR: u8 = 1;
/// VirtIO block status: unsupported request.
pub const VIRTIO_BLK_S_UNSUPP: u8 = 2;

/// Default block device capacity for board presets (`64 KiB` = `128` sectors).
pub const DEFAULT_VIRTIO_BLK_SECTORS: u64 = 128;

/// Default deterministic seed for [`VirtioRng`].
pub const DEFAULT_VIRTIO_RNG_SEED: u64 = 0x676e_646c_695f_726e;

/// Single parsed split-virtqueue descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtqDesc {
    /// Guest physical address of the buffer.
    pub addr: u64,
    /// Buffer length in bytes.
    pub len: u32,
    /// Descriptor flags (`VRING_DESC_F_*`).
    pub flags: u16,
    /// Next descriptor index when [`VRING_DESC_F_NEXT`] is set.
    pub next: u16,
}

/// Validated, cycle-free descriptor chain popped from a split virtqueue available ring.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VirtqChain {
    /// Head descriptor table index (written back to the used ring).
    pub head: u16,
    /// Device-readable buffers `(guest_phys_addr, len)`.
    pub readable: Vec<(u64, u32)>,
    /// Device-writable buffers `(guest_phys_addr, len)`.
    pub writable: Vec<(u64, u32)>,
}

impl VirtqChain {
    /// Read and concatenate all device-readable descriptors from `mem`.
    pub fn read_all(&self, mem: &mut dyn PhysMem, dev_name: &str) -> Result<Vec<u8>, BusError> {
        let total: usize = self
            .readable
            .iter()
            .try_fold(0usize, |acc, &(_, len)| acc.checked_add(len as usize))
            .ok_or_else(|| BusError::DeviceFault {
                component: dev_name.to_string(),
                msg: "readable descriptor length overflow".to_string(),
            })?;
        let mut out = vec![0u8; total];
        let mut off = 0usize;
        for &(addr, len) in &self.readable {
            let n = len as usize;
            if n > 0 {
                mem.read_phys(addr, &mut out[off..off + n]).map_err(|msg| {
                    BusError::DeviceFault {
                        component: dev_name.to_string(),
                        msg,
                    }
                })?;
                off += n;
            }
        }
        Ok(out)
    }

    /// Total capacity in bytes across all device-writable descriptors.
    #[must_use]
    pub fn writable_len(&self) -> usize {
        self.writable
            .iter()
            .fold(0usize, |acc, &(_, len)| acc.saturating_add(len as usize))
    }

    /// Write `data` sequentially across device-writable descriptors, returning bytes written.
    pub fn write_bytes(
        &self,
        mem: &mut dyn PhysMem,
        data: &[u8],
        dev_name: &str,
    ) -> Result<usize, BusError> {
        let mut written = 0usize;
        for &(addr, len) in &self.writable {
            if written >= data.len() {
                break;
            }
            let take = (len as usize).min(data.len() - written);
            if take > 0 {
                mem.write_phys(addr, &data[written..written + take])
                    .map_err(|msg| BusError::DeviceFault {
                        component: dev_name.to_string(),
                        msg,
                    })?;
                written += take;
            }
        }
        Ok(written)
    }

    /// Write `status` into the final byte of the last non-empty device-writable descriptor.
    pub fn write_status_byte(
        &self,
        mem: &mut dyn PhysMem,
        status: u8,
        dev_name: &str,
    ) -> Result<(), BusError> {
        let Some(&(addr, len)) = self.writable.iter().rev().find(|&&(_, l)| l > 0) else {
            return Err(BusError::DeviceFault {
                component: dev_name.to_string(),
                msg: "missing writable status descriptor".to_string(),
            });
        };
        let last_addr = addr
            .checked_add(u64::from(len - 1))
            .ok_or(BusError::Overflow {
                addr,
                size: u64::from(len),
            })?;
        mem.write_phys(last_addr, &[status])
            .map_err(|msg| BusError::DeviceFault {
                component: dev_name.to_string(),
                msg,
            })
    }
}

/// Per-queue split-virtqueue state inside [`VirtioMmio`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtQueue {
    /// Maximum supported entries for this queue.
    pub max_size: u16,
    /// Driver-configured queue size (power of two `<= max_size`).
    pub num: u16,
    /// Whether the driver marked this queue ready.
    pub ready: bool,
    /// Descriptor table guest physical address.
    pub desc_area: u64,
    /// Available (driver) ring guest physical address.
    pub driver_area: u64,
    /// Used (device) ring guest physical address.
    pub device_area: u64,
    /// Next available-ring index to consume.
    pub last_avail_idx: u16,
    /// Next used-ring index to publish.
    pub used_idx: u16,
}

impl VirtQueue {
    fn new(max_size: u16) -> Self {
        Self {
            max_size,
            ..Self::default()
        }
    }

    fn reset(&mut self) {
        let max_size = self.max_size;
        *self = Self::new(max_size);
    }

    /// Pop and strictly validate the next available descriptor chain from guest `mem`.
    ///
    /// Rejects unready queues, out-of-bounds descriptor indices, indirect descriptors,
    /// address overflow, chain byte totals above [`VIRTIO_MAX_CHAIN_BYTES`], chain lengths
    /// above [`VIRTIO_MAX_DESC_CHAIN`], and any cyclic descriptor graph.
    pub fn pop_avail(
        &mut self,
        mem: &mut dyn PhysMem,
        dev_name: &str,
    ) -> Result<Option<VirtqChain>, BusError> {
        if !self.ready || self.num == 0 || self.num > self.max_size || !self.num.is_power_of_two() {
            return Ok(None);
        }
        let avail_idx = read_phys_u16(mem, self.driver_area, 2, dev_name)?;
        if avail_idx == self.last_avail_idx {
            return Ok(None);
        }
        let ring_slot = u64::from(self.last_avail_idx % self.num);
        let head = read_phys_u16(mem, self.driver_area, 4 + ring_slot * 2, dev_name)?;

        let mut visited = vec![false; usize::from(self.num)];
        let mut chain = VirtqChain {
            head,
            readable: Vec::new(),
            writable: Vec::new(),
        };
        let mut idx = head;
        let mut total_bytes = 0usize;
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > VIRTIO_MAX_DESC_CHAIN {
                return Err(BusError::DeviceFault {
                    component: dev_name.to_string(),
                    msg: format!("virtqueue descriptor chain exceeded {VIRTIO_MAX_DESC_CHAIN}"),
                });
            }
            if idx >= self.num {
                return Err(BusError::DeviceFault {
                    component: dev_name.to_string(),
                    msg: format!(
                        "virtqueue descriptor index {idx} out of bounds ({})",
                        self.num
                    ),
                });
            }
            let slot = usize::from(idx);
            if visited[slot] {
                return Err(BusError::DeviceFault {
                    component: dev_name.to_string(),
                    msg: format!("cyclic virtqueue descriptor chain detected at index {idx}"),
                });
            }
            visited[slot] = true;

            let desc = read_desc(mem, self.desc_area, idx, dev_name)?;
            if (desc.flags & VRING_DESC_F_INDIRECT) != 0 {
                return Err(BusError::DeviceFault {
                    component: dev_name.to_string(),
                    msg: "unsupported indirect virtqueue descriptor".to_string(),
                });
            }
            if desc.addr.checked_add(u64::from(desc.len)).is_none() {
                return Err(BusError::Overflow {
                    addr: desc.addr,
                    size: u64::from(desc.len),
                });
            }
            total_bytes = total_bytes
                .checked_add(desc.len as usize)
                .filter(|&b| b <= VIRTIO_MAX_CHAIN_BYTES)
                .ok_or_else(|| BusError::DeviceFault {
                    component: dev_name.to_string(),
                    msg: format!("virtqueue chain byte count exceeded {VIRTIO_MAX_CHAIN_BYTES}"),
                })?;

            if (desc.flags & VRING_DESC_F_WRITE) != 0 {
                chain.writable.push((desc.addr, desc.len));
            } else {
                chain.readable.push((desc.addr, desc.len));
            }

            if (desc.flags & VRING_DESC_F_NEXT) == 0 {
                break;
            }
            idx = desc.next;
        }
        self.last_avail_idx = self.last_avail_idx.wrapping_add(1);
        Ok(Some(chain))
    }

    /// Publish `(head, written)` into the device (used) ring and advance `used.idx`.
    pub fn push_used(
        &mut self,
        mem: &mut dyn PhysMem,
        head: u16,
        written: u32,
        dev_name: &str,
    ) -> Result<(), BusError> {
        if self.num == 0 {
            return Err(BusError::DeviceFault {
                component: dev_name.to_string(),
                msg: "cannot push used entry on zero-sized queue".to_string(),
            });
        }
        let slot = u64::from(self.used_idx % self.num);
        let elem_off = 4 + slot * 8;
        let mut elem = [0u8; 8];
        elem[0..4].copy_from_slice(&u32::from(head).to_le_bytes());
        elem[4..8].copy_from_slice(&written.to_le_bytes());
        write_phys_at(mem, self.device_area, elem_off, &elem, dev_name)?;
        self.used_idx = self.used_idx.wrapping_add(1);
        write_phys_at(
            mem,
            self.device_area,
            2,
            &self.used_idx.to_le_bytes(),
            dev_name,
        )
    }
}

/// Device-specific backend attached to a [`VirtioMmio`] transport.
pub trait VirtioDevice: Send + Sync + Any {
    /// VirtIO device ID (`VIRTIO_DEV_*`).
    fn device_id(&self) -> u32;

    /// 64-bit advertised device feature bitmap (should include [`VIRTIO_F_VERSION_1`]).
    fn device_features(&self) -> u64;

    /// Number of virtqueues exposed by this device.
    fn num_queues(&self) -> usize;

    /// Maximum queue depth for `queue_idx`.
    fn queue_max_size(&self, _queue_idx: usize) -> u16 {
        VIRTIO_MAX_QUEUE_SIZE as u16
    }

    /// Return `true` when the device is ready to consume another descriptor chain on `queue_idx`.
    ///
    /// RX-driven devices such as `VirtioNet` return `false` when their inbound queue is empty so
    /// posted guest RX buffers stay in the available ring until a frame actually arrives.
    fn can_process_queue(&self, _queue_idx: usize) -> bool {
        true
    }

    /// Return a virtqueue index with host-injected data ready to deliver into guest descriptors
    /// even without a fresh guest `QueueNotify` doorbell (e.g. `VirtioInput` `eventq`).
    fn pending_host_queue(&self) -> Option<u16> {
        None
    }

    /// Read device-specific configuration bytes starting at `offset` (relative to `0x100`).
    fn read_config(&self, offset: u64, buf: &mut [u8]) -> Result<(), BusError>;

    /// Write device-specific configuration bytes starting at `offset` (relative to `0x100`).
    fn write_config(&mut self, offset: u64, _data: &[u8]) -> Result<(), BusError> {
        Err(BusError::ReadOnly {
            addr: VIRTIO_MMIO_REG_CONFIG_BASE.saturating_add(offset),
        })
    }

    /// Process one validated descriptor chain on `queue_idx`, returning total bytes written to
    /// device-writable descriptors.
    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: &VirtqChain,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, BusError>;

    /// Reset device-specific state to power-on defaults.
    fn reset(&mut self);

    /// Serialize device-specific state for deterministic snapshots.
    fn snapshot(&self) -> Result<Vec<u8>, BusError>;

    /// Restore device-specific state from bytes previously returned by [`Self::snapshot`].
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError>;

    /// Upcast to `&dyn Any`.
    fn as_any(&self) -> &dyn Any;

    /// Upcast to `&mut dyn Any`.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

#[derive(Serialize, Deserialize)]
struct VirtioMmioSnapshot {
    device_id: u32,
    device_features_sel: u32,
    driver_features: u64,
    driver_features_sel: u32,
    queue_sel: u32,
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
    queues: Vec<VirtQueue>,
    pending_notifies: Vec<u16>,
    device_state: Vec<u8>,
}

/// Clean-room VirtIO MMIO v2 transport wrapping any [`VirtioDevice`].
pub struct VirtioMmio {
    name: String,
    irq_id: Option<u32>,
    device: Box<dyn VirtioDevice>,
    device_features_sel: u32,
    driver_features: u64,
    driver_features_sel: u32,
    queue_sel: u32,
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
    queues: Vec<VirtQueue>,
    pending_notifies: VecDeque<u16>,
    dma_config: Option<VirtioDmaConfig>,
}

impl core::fmt::Debug for VirtioMmio {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VirtioMmio")
            .field("name", &self.name)
            .field("device_id", &self.device.device_id())
            .field("status", &self.status)
            .field("interrupt_status", &self.interrupt_status)
            .field("queues", &self.queues.len())
            .finish()
    }
}

impl VirtioMmio {
    /// Wrap `device` in a VirtIO MMIO v2 transport named `name` with optional IRQ `irq_id`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        irq_id: Option<u32>,
        device: Box<dyn VirtioDevice>,
    ) -> Self {
        let queues = (0..device.num_queues())
            .map(|i| VirtQueue::new(device.queue_max_size(i)))
            .collect();
        Self {
            name: name.into(),
            irq_id,
            device,
            device_features_sel: 0,
            driver_features: 0,
            driver_features_sel: 0,
            queue_sel: 0,
            interrupt_status: 0,
            status: 0,
            config_generation: 0,
            queues,
            pending_notifies: VecDeque::new(),
            dma_config: None,
        }
    }

    /// Attach or clear optional DMA translation/firewall routing metadata for this transport.
    pub fn set_dma_config(&mut self, config: Option<VirtioDmaConfig>) {
        self.dma_config = config;
    }

    /// Borrow the optional DMA translation/firewall routing metadata, if attached.
    #[must_use]
    pub const fn dma_config(&self) -> Option<&VirtioDmaConfig> {
        self.dma_config.as_ref()
    }

    /// Borrow the underlying device downcast to `D`.
    #[must_use]
    pub fn device_as<D: VirtioDevice + 'static>(&self) -> Option<&D> {
        self.device.as_any().downcast_ref::<D>()
    }

    /// Return the configured IRQ identifier wired to this transport, if any.
    #[must_use]
    pub const fn irq_id(&self) -> Option<u32> {
        self.irq_id
    }

    /// Return a ready queue index carrying host-injected data awaiting guest descriptors, if any.
    #[must_use]
    pub fn pending_host_queue(&self) -> Option<u16> {
        let q_idx = self.device.pending_host_queue()?;
        if self
            .queues
            .get(usize::from(q_idx))
            .is_some_and(|q| q.ready && q.num > 0)
        {
            Some(q_idx)
        } else {
            None
        }
    }

    /// Mutably borrow the underlying device downcast to `D`.
    pub fn device_as_mut<D: VirtioDevice + 'static>(&mut self) -> Option<&mut D> {
        self.device.as_any_mut().downcast_mut::<D>()
    }

    /// Return the current device status register.
    #[must_use]
    pub const fn status(&self) -> u32 {
        self.status
    }

    /// Return the negotiated 64-bit driver feature bitmap.
    #[must_use]
    pub const fn driver_features(&self) -> u64 {
        self.driver_features
    }

    /// Return `true` if at least one `QueueNotify` doorbell is awaiting DMA processing.
    #[must_use]
    pub fn has_pending_notify(&self) -> bool {
        !self.pending_notifies.is_empty()
    }

    /// Borrow the configured virtqueues.
    #[must_use]
    pub fn queues(&self) -> &[VirtQueue] {
        &self.queues
    }

    /// Drain and process all pending `QueueNotify` doorbells against guest physical `mem`.
    ///
    /// Returns the total number of descriptor chains completed.
    pub fn process_pending(&mut self, mem: &mut dyn PhysMem) -> Result<usize, BusError> {
        let mut total = 0usize;
        while let Some(q_idx) = self.pending_notifies.pop_front() {
            total += self.process_queue(usize::from(q_idx), mem)?;
        }
        Ok(total)
    }

    /// Drain all currently available descriptor chains on `queue_idx` against `mem`.
    pub fn process_queue(
        &mut self,
        queue_idx: usize,
        mem: &mut dyn PhysMem,
    ) -> Result<usize, BusError> {
        if queue_idx >= self.queues.len() {
            return Err(BusError::DeviceFault {
                component: self.name.clone(),
                msg: format!("invalid virtqueue index {queue_idx}"),
            });
        }
        let max_chains = usize::from(self.queues[queue_idx].num).max(1);
        let mut completed = 0usize;
        for _ in 0..max_chains {
            if !self.device.can_process_queue(queue_idx) {
                break;
            }
            let chain = match self.queues[queue_idx].pop_avail(mem, &self.name) {
                Ok(Some(c)) => c,
                Ok(None) => break,
                Err(err) => {
                    self.status |= VIRTIO_STATUS_NEEDS_RESET;
                    return Err(err);
                }
            };
            let written = self.device.process_chain(queue_idx, &chain, mem)?;
            self.queues[queue_idx].push_used(mem, chain.head, written, &self.name)?;
            completed += 1;
        }
        if completed > 0 {
            self.interrupt_status |= VIRTIO_IRQ_USED_RING;
        }
        Ok(completed)
    }

    fn current_queue(&self) -> Option<&VirtQueue> {
        self.queues.get(self.queue_sel as usize)
    }

    fn current_queue_mut(&mut self) -> Option<&mut VirtQueue> {
        self.queues.get_mut(self.queue_sel as usize)
    }

    fn reset_transport(&mut self) {
        self.device_features_sel = 0;
        self.driver_features = 0;
        self.driver_features_sel = 0;
        self.queue_sel = 0;
        self.interrupt_status = 0;
        self.status = 0;
        self.pending_notifies.clear();
        for q in &mut self.queues {
            q.reset();
        }
        self.device.reset();
    }
}

impl Peripheral for VirtioMmio {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        VIRTIO_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        if offset >= VIRTIO_MMIO_REG_CONFIG_BASE {
            return self
                .device
                .read_config(offset - VIRTIO_MMIO_REG_CONFIG_BASE, buf);
        }
        let val: u32 = match offset {
            VIRTIO_MMIO_REG_MAGIC => VIRTIO_MMIO_MAGIC,
            VIRTIO_MMIO_REG_VERSION => VIRTIO_MMIO_VERSION,
            VIRTIO_MMIO_REG_DEVICE_ID => self.device.device_id(),
            VIRTIO_MMIO_REG_VENDOR_ID => VIRTIO_MMIO_VENDOR_ID,
            VIRTIO_MMIO_REG_DEVICE_FEATURES => {
                let feats = self.device.device_features() | VIRTIO_F_VERSION_1;
                match self.device_features_sel {
                    0 => feats as u32,
                    1 => (feats >> 32) as u32,
                    _ => 0,
                }
            }
            VIRTIO_MMIO_REG_QUEUE_NUM_MAX => {
                self.current_queue().map_or(0, |q| u32::from(q.max_size))
            }
            VIRTIO_MMIO_REG_QUEUE_READY => u32::from(self.current_queue().is_some_and(|q| q.ready)),
            VIRTIO_MMIO_REG_INTERRUPT_STATUS => self.interrupt_status,
            VIRTIO_MMIO_REG_STATUS => self.status,
            VIRTIO_MMIO_REG_CONFIG_GEN => self.config_generation,
            _ => 0,
        };
        write_le_u32(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        if offset >= VIRTIO_MMIO_REG_CONFIG_BASE {
            return self
                .device
                .write_config(offset - VIRTIO_MMIO_REG_CONFIG_BASE, data);
        }
        let val = read_le_u32(data);
        match offset {
            VIRTIO_MMIO_REG_DEVICE_FEATURES_SEL => self.device_features_sel = val,
            VIRTIO_MMIO_REG_DRIVER_FEATURES => {
                let allowed = self.device.device_features() | VIRTIO_F_VERSION_1;
                match self.driver_features_sel {
                    0 => {
                        self.driver_features =
                            (self.driver_features & !0xffff_ffff) | (u64::from(val) & allowed);
                    }
                    1 => {
                        self.driver_features = (self.driver_features & 0xffff_ffff)
                            | ((u64::from(val) << 32) & allowed);
                    }
                    _ => {}
                }
            }
            VIRTIO_MMIO_REG_DRIVER_FEATURES_SEL => self.driver_features_sel = val,
            VIRTIO_MMIO_REG_QUEUE_SEL => self.queue_sel = val,
            VIRTIO_MMIO_REG_QUEUE_NUM => {
                if let Some(q) = self.current_queue_mut()
                    && !q.ready
                    && val > 0
                    && val.is_power_of_two()
                    && val <= u32::from(q.max_size)
                {
                    q.num = val as u16;
                }
            }
            VIRTIO_MMIO_REG_QUEUE_READY => {
                if let Some(q) = self.current_queue_mut() {
                    q.ready = (val & 1) != 0;
                }
            }
            VIRTIO_MMIO_REG_QUEUE_NOTIFY => {
                let q_idx = val as u16;
                if usize::from(q_idx) < self.queues.len()
                    && self.pending_notifies.len() < MAX_PENDING_NOTIFIES
                    && !self.pending_notifies.contains(&q_idx)
                {
                    self.pending_notifies.push_back(q_idx);
                }
            }
            VIRTIO_MMIO_REG_INTERRUPT_ACK => {
                self.interrupt_status &= !val;
            }
            VIRTIO_MMIO_REG_STATUS => {
                if val == 0 {
                    self.reset_transport();
                } else {
                    self.status = val & 0xff;
                }
            }
            VIRTIO_MMIO_REG_QUEUE_DESC_LOW => {
                if let Some(q) = self.current_queue_mut()
                    && !q.ready
                {
                    q.desc_area = (q.desc_area & !0xffff_ffff) | u64::from(val);
                }
            }
            VIRTIO_MMIO_REG_QUEUE_DESC_HIGH => {
                if let Some(q) = self.current_queue_mut()
                    && !q.ready
                {
                    q.desc_area = (q.desc_area & 0xffff_ffff) | (u64::from(val) << 32);
                }
            }
            VIRTIO_MMIO_REG_QUEUE_DRIVER_LOW => {
                if let Some(q) = self.current_queue_mut()
                    && !q.ready
                {
                    q.driver_area = (q.driver_area & !0xffff_ffff) | u64::from(val);
                }
            }
            VIRTIO_MMIO_REG_QUEUE_DRIVER_HIGH => {
                if let Some(q) = self.current_queue_mut()
                    && !q.ready
                {
                    q.driver_area = (q.driver_area & 0xffff_ffff) | (u64::from(val) << 32);
                }
            }
            VIRTIO_MMIO_REG_QUEUE_DEVICE_LOW => {
                if let Some(q) = self.current_queue_mut()
                    && !q.ready
                {
                    q.device_area = (q.device_area & !0xffff_ffff) | u64::from(val);
                }
            }
            VIRTIO_MMIO_REG_QUEUE_DEVICE_HIGH => {
                if let Some(q) = self.current_queue_mut()
                    && !q.ready
                {
                    q.device_area = (q.device_area & 0xffff_ffff) | (u64::from(val) << 32);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        if self.interrupt_status != 0 {
            self.irq_id
        } else {
            None
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.reset_transport();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let device_state = self.device.snapshot()?;
        let wire = VirtioMmioSnapshot {
            device_id: self.device.device_id(),
            device_features_sel: self.device_features_sel,
            driver_features: self.driver_features,
            driver_features_sel: self.driver_features_sel,
            queue_sel: self.queue_sel,
            interrupt_status: self.interrupt_status,
            status: self.status,
            config_generation: self.config_generation,
            queues: self.queues.clone(),
            pending_notifies: self.pending_notifies.iter().copied().collect(),
            device_state,
        };
        postcard::to_allocvec(&wire).map_err(|e| BusError::SnapshotCorrupt {
            component: self.name.clone(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (wire, trailing): (VirtioMmioSnapshot, &[u8]) = postcard::take_from_bytes(data)
            .map_err(|e| BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: e.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!("unexpected {} trailing byte(s)", trailing.len()),
            });
        }
        if wire.device_id != self.device.device_id() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "device ID mismatch: expected {}, got {}",
                    self.device.device_id(),
                    wire.device_id
                ),
            });
        }
        if wire.queues.len() != self.device.num_queues() {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!(
                    "queue count mismatch: expected {}, got {}",
                    self.device.num_queues(),
                    wire.queues.len()
                ),
            });
        }
        for (i, q) in wire.queues.iter().enumerate() {
            let cap = self.device.queue_max_size(i);
            if q.max_size > cap || q.num > cap || (q.num != 0 && !q.num.is_power_of_two()) {
                return Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: format!("queue {i} size invalid (max {cap})"),
                });
            }
        }
        if wire.pending_notifies.len() > MAX_PENDING_NOTIFIES
            || wire
                .pending_notifies
                .iter()
                .any(|&q| usize::from(q) >= self.queues.len())
        {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: "invalid pending_notifies in VirtIO snapshot".to_string(),
            });
        }
        self.device.restore(&wire.device_state)?;
        self.device_features_sel = wire.device_features_sel;
        self.driver_features = wire.driver_features;
        self.driver_features_sel = wire.driver_features_sel;
        self.queue_sel = wire.queue_sel;
        self.interrupt_status = wire.interrupt_status;
        self.status = wire.status;
        self.config_generation = wire.config_generation;
        self.queues = wire.queues;
        self.pending_notifies = wire.pending_notifies.into_iter().collect();
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn read_phys_u16(
    mem: &mut dyn PhysMem,
    base: u64,
    off: u64,
    dev_name: &str,
) -> Result<u16, BusError> {
    let addr = base.checked_add(off).ok_or(BusError::Overflow {
        addr: base,
        size: off.saturating_add(2),
    })?;
    let mut buf = [0u8; 2];
    mem.read_phys(addr, &mut buf)
        .map_err(|msg| BusError::DeviceFault {
            component: dev_name.to_string(),
            msg,
        })?;
    Ok(u16::from_le_bytes(buf))
}

fn read_desc(
    mem: &mut dyn PhysMem,
    desc_base: u64,
    idx: u16,
    dev_name: &str,
) -> Result<VirtqDesc, BusError> {
    let off = u64::from(idx) * 16;
    let addr = desc_base.checked_add(off).ok_or(BusError::Overflow {
        addr: desc_base,
        size: off.saturating_add(16),
    })?;
    let mut raw = [0u8; 16];
    mem.read_phys(addr, &mut raw)
        .map_err(|msg| BusError::DeviceFault {
            component: dev_name.to_string(),
            msg,
        })?;
    Ok(VirtqDesc {
        addr: u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]),
        len: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        flags: u16::from_le_bytes([raw[12], raw[13]]),
        next: u16::from_le_bytes([raw[14], raw[15]]),
    })
}

fn write_phys_at(
    mem: &mut dyn PhysMem,
    base: u64,
    off: u64,
    data: &[u8],
    dev_name: &str,
) -> Result<(), BusError> {
    let addr = base.checked_add(off).ok_or(BusError::Overflow {
        addr: base,
        size: off.saturating_add(data.len() as u64),
    })?;
    mem.write_phys(addr, data)
        .map_err(|msg| BusError::DeviceFault {
            component: dev_name.to_string(),
            msg,
        })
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
