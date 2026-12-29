//! User-mode process node wrapper ([`UserProcessChipNode`]) and system-mode sanitizers
//! ([`KasanShadowCheck`], [`KmsanHook`], [`CrossChipTsan`]).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic (`BTreeMap`/`VecDeque`),
//! and snapshot/TTD-safe.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{
    CodeInjector, CpuState, EmuExit, EmuSnapshot, Emulator, FidelityTracker, ShadowCallStack,
    SoftMmu,
};
use gndli_sleigh::{DecodedInst, PcodeInst, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::error::SysError;
use crate::periph::virtio_net::{DEFAULT_NET_QUEUE_DEPTH, MAX_ETH_FRAME_BYTES};
use crate::time::ChipId;
use crate::world::snapshot::{UserNodePageWire, encode_user_pages, restore_user_pages};

/// Default maximum messages buffered per IPC queue on [`UserProcessChipNode`].
pub const DEFAULT_USER_IPC_DEPTH: usize = 256;

/// Maximum single IPC message payload size (`1 MiB`).
pub const MAX_USER_IPC_BYTES: usize = 1024 * 1024;

/// Default cap on recorded sanitizer violation reports or race events.
pub const DEFAULT_MAX_SANITIZER_REPORTS: usize = 1_024;

#[derive(Serialize, Deserialize)]
struct UserNodeWire {
    cpu: CpuState,
    shadow_stack: ShadowCallStack,
    fidelity: FidelityTracker,
    halted: bool,
    exit_code: Option<i32>,
    cycles: u64,
    rx_frames: VecDeque<Vec<u8>>,
    tx_frames: VecDeque<Vec<u8>>,
    ipc_rx: VecDeque<Vec<u8>>,
    ipc_tx: VecDeque<Vec<u8>>,
    dropped_frames: u64,
    dropped_ipc: u64,
    pages: Vec<UserNodePageWire>,
}

/// Snapshot of a [`UserProcessChipNode`].
#[derive(Clone, Debug)]
pub struct UserProcessSnapshot {
    emu: EmuSnapshot,
    halted: bool,
    exit_code: Option<i32>,
    cycles: u64,
    rx_frames: VecDeque<Vec<u8>>,
    tx_frames: VecDeque<Vec<u8>>,
    ipc_rx: VecDeque<Vec<u8>>,
    ipc_tx: VecDeque<Vec<u8>>,
    dropped_frames: u64,
    dropped_ipc: u64,
}

/// Wraps a user-mode [`Emulator`] so a user-space process participates directly in
/// [`crate::WorldRuntime`] virtual Ethernet switching, IPC channels, snapshots, and TTD.
pub struct UserProcessChipNode {
    id: ChipId,
    name: String,
    clock_hz: u64,
    mac: [u8; 6],
    emu: Emulator,
    halted: bool,
    exit_code: Option<i32>,
    cycles: u64,
    max_queue_depth: usize,
    rx_frames: VecDeque<Vec<u8>>,
    tx_frames: VecDeque<Vec<u8>>,
    ipc_rx: VecDeque<Vec<u8>>,
    ipc_tx: VecDeque<Vec<u8>>,
    dropped_frames: u64,
    dropped_ipc: u64,
}

impl core::fmt::Debug for UserProcessChipNode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UserProcessChipNode")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("halted", &self.halted)
            .field("exit_code", &self.exit_code)
            .field("cycles", &self.cycles)
            .finish_non_exhaustive()
    }
}

impl UserProcessChipNode {
    /// Wrap a pre-configured user-mode [`Emulator`] as a world-fabric node.
    #[must_use]
    pub fn new(id: ChipId, name: impl Into<String>, emu: Emulator) -> Self {
        let lo = id.0.to_be_bytes();
        Self {
            id,
            name: name.into(),
            clock_hz: 100_000_000,
            mac: [0x02, 0x55, 0x00, 0x00, lo[0], lo[1]],
            emu,
            halted: false,
            exit_code: None,
            cycles: 0,
            max_queue_depth: DEFAULT_NET_QUEUE_DEPTH.max(DEFAULT_USER_IPC_DEPTH),
            rx_frames: VecDeque::new(),
            tx_frames: VecDeque::new(),
            ipc_rx: VecDeque::new(),
            ipc_tx: VecDeque::new(),
            dropped_frames: 0,
            dropped_ipc: 0,
        }
    }

    /// Return the node's [`ChipId`].
    #[must_use]
    pub const fn id(&self) -> ChipId {
        self.id
    }

    /// Return the node's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return nominal clock frequency in Hz.
    #[must_use]
    pub const fn clock_hz(&self) -> u64 {
        self.clock_hz
    }

    /// Update nominal clock frequency in Hz (clamped to `>= 1`).
    pub fn set_clock_hz(&mut self, clock_hz: u64) {
        self.clock_hz = clock_hz.max(1);
    }

    /// Return the node's 6-byte Ethernet MAC address.
    #[must_use]
    pub const fn mac(&self) -> [u8; 6] {
        self.mac
    }

    /// Set the node's 6-byte Ethernet MAC address.
    pub fn set_mac(&mut self, mac: [u8; 6]) {
        self.mac = mac;
    }

    /// Borrow the wrapped [`Emulator`].
    #[must_use]
    pub const fn emu(&self) -> &Emulator {
        &self.emu
    }

    /// Mutably borrow the wrapped [`Emulator`].
    pub fn emu_mut(&mut self) -> &mut Emulator {
        &mut self.emu
    }

    /// Return `true` if the process has exited or halted.
    #[must_use]
    pub const fn is_halted(&self) -> bool {
        self.halted
    }

    /// Return the exit code recorded on [`EmuExit::SyscallExit`], if any.
    #[must_use]
    pub const fn exit_code(&self) -> Option<i32> {
        self.exit_code
    }

    /// Return total executed instructions on this node.
    #[must_use]
    pub const fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Enqueue an inbound Ethernet frame for the process.
    pub fn push_rx_frame(&mut self, frame: Vec<u8>) -> bool {
        if frame.len() > MAX_ETH_FRAME_BYTES || self.rx_frames.len() >= self.max_queue_depth {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return false;
        }
        self.rx_frames.push_back(frame);
        true
    }

    /// Pop the oldest inbound Ethernet frame.
    pub fn pop_rx_frame(&mut self) -> Option<Vec<u8>> {
        self.rx_frames.pop_front()
    }

    /// Return inbound Ethernet queue length.
    #[must_use]
    pub fn rx_frame_len(&self) -> usize {
        self.rx_frames.len()
    }

    /// Enqueue an outbound Ethernet frame to be pumped into a [`crate::VirtualNetSwitch`].
    pub fn push_tx_frame(&mut self, frame: Vec<u8>) -> bool {
        if frame.len() > MAX_ETH_FRAME_BYTES || self.tx_frames.len() >= self.max_queue_depth {
            self.dropped_frames = self.dropped_frames.saturating_add(1);
            return false;
        }
        self.tx_frames.push_back(frame);
        true
    }

    /// Drain all outbound Ethernet frames in FIFO order.
    pub fn drain_tx_frames(&mut self) -> Vec<Vec<u8>> {
        self.tx_frames.drain(..).collect()
    }

    /// Enqueue an inbound IPC message payload.
    pub fn push_ipc(&mut self, msg: Vec<u8>) -> bool {
        if msg.len() > MAX_USER_IPC_BYTES || self.ipc_rx.len() >= self.max_queue_depth {
            self.dropped_ipc = self.dropped_ipc.saturating_add(1);
            return false;
        }
        self.ipc_rx.push_back(msg);
        true
    }

    /// Pop the oldest inbound IPC message payload.
    pub fn pop_ipc(&mut self) -> Option<Vec<u8>> {
        self.ipc_rx.pop_front()
    }

    /// Queue an outbound IPC message payload for delivery to a peer node.
    pub fn send_ipc(&mut self, msg: Vec<u8>) -> bool {
        if msg.len() > MAX_USER_IPC_BYTES || self.ipc_tx.len() >= self.max_queue_depth {
            self.dropped_ipc = self.dropped_ipc.saturating_add(1);
            return false;
        }
        self.ipc_tx.push_back(msg);
        true
    }

    /// Drain all outbound IPC messages in FIFO order.
    pub fn drain_ipc(&mut self) -> Vec<Vec<u8>> {
        self.ipc_tx.drain(..).collect()
    }

    /// Execute up to `max_insns` instructions on the wrapped user-mode [`Emulator`].
    pub fn run_instructions(&mut self, max_insns: u64) -> EmuExit {
        if self.halted {
            return EmuExit::Halted;
        }
        let before = self.emu.icount();
        let exit = self.emu.run(max_insns);
        let used = self.emu.icount().saturating_sub(before);
        self.cycles = self.cycles.saturating_add(used);
        match exit {
            EmuExit::Halted => self.halted = true,
            EmuExit::SyscallExit(code) => {
                self.halted = true;
                self.exit_code = Some(code);
            }
            _ => {}
        }
        exit
    }

    /// Capture a complete CoW-backed snapshot of this node.
    pub fn snapshot(&mut self) -> UserProcessSnapshot {
        UserProcessSnapshot {
            emu: self.emu.snapshot(),
            halted: self.halted,
            exit_code: self.exit_code,
            cycles: self.cycles,
            rx_frames: self.rx_frames.clone(),
            tx_frames: self.tx_frames.clone(),
            ipc_rx: self.ipc_rx.clone(),
            ipc_tx: self.ipc_tx.clone(),
            dropped_frames: self.dropped_frames,
            dropped_ipc: self.dropped_ipc,
        }
    }

    /// Restore this node from `snap`.
    pub fn restore(&mut self, snap: &UserProcessSnapshot) {
        self.emu.restore(&snap.emu);
        self.halted = snap.halted;
        self.exit_code = snap.exit_code;
        self.cycles = snap.cycles;
        self.rx_frames = snap.rx_frames.clone();
        self.tx_frames = snap.tx_frames.clone();
        self.ipc_rx = snap.ipc_rx.clone();
        self.ipc_tx = snap.ipc_tx.clone();
        self.dropped_frames = snap.dropped_frames;
        self.dropped_ipc = snap.dropped_ipc;
    }

    /// Reset halted/exit state, cycle count, and queued network/IPC frames.
    pub fn reset(&mut self) {
        self.halted = false;
        self.exit_code = None;
        self.cycles = 0;
        self.rx_frames.clear();
        self.tx_frames.clear();
        self.ipc_rx.clear();
        self.ipc_tx.clear();
        self.dropped_frames = 0;
        self.dropped_ipc = 0;
        self.emu.cpu_mut().halted = false;
    }

    /// Serialize this user node (CPU, shadow stack, fidelity, mapped pages with perms, queues)
    /// into deterministic `postcard` bytes for [`crate::WorldSnapshot::to_bytes`].
    pub(crate) fn snapshot_wire_bytes(&self) -> Result<Vec<u8>, SysError> {
        let space = self.emu.isa_info().default_space;
        let pages = encode_user_pages(self.emu.mmu(), space);
        let wire = UserNodeWire {
            cpu: self.emu.cpu().clone(),
            shadow_stack: self.emu.shadow_stack().clone(),
            fidelity: self.emu.fidelity().clone(),
            halted: self.halted,
            exit_code: self.exit_code,
            cycles: self.cycles,
            rx_frames: self.rx_frames.clone(),
            tx_frames: self.tx_frames.clone(),
            ipc_rx: self.ipc_rx.clone(),
            ipc_tx: self.ipc_tx.clone(),
            dropped_frames: self.dropped_frames,
            dropped_ipc: self.dropped_ipc,
            pages,
        };
        postcard::to_allocvec(&wire).map_err(|e| SysError::Snapshot(e.to_string()))
    }

    /// Restore this user node from wire bytes produced by [`Self::snapshot_wire_bytes`].
    pub(crate) fn restore_wire_bytes(&mut self, bytes: &[u8]) -> Result<(), SysError> {
        let (wire, trailing): (UserNodeWire, &[u8]) = postcard::take_from_bytes(bytes)
            .map_err(|e| SysError::Snapshot(format!("invalid user node snapshot: {e}")))?;
        if !trailing.is_empty() {
            return Err(SysError::Snapshot(
                "trailing bytes in user node snapshot".to_string(),
            ));
        }
        let space = self.emu.isa_info().default_space;
        restore_user_pages(self.emu.mmu_mut(), space, &wire.pages)?;
        *self.emu.cpu_mut() = wire.cpu;
        let mut es = self.emu.snapshot();
        es.shadow_stack = wire.shadow_stack;
        es.fidelity = wire.fidelity;
        self.emu.restore(&es);
        self.halted = wire.halted;
        self.exit_code = wire.exit_code;
        self.cycles = wire.cycles;
        self.rx_frames = wire.rx_frames;
        self.tx_frames = wire.tx_frames;
        self.ipc_rx = wire.ipc_rx;
        self.ipc_tx = wire.ipc_tx;
        self.dropped_frames = wire.dropped_frames;
        self.dropped_ipc = wire.dropped_ipc;
        self.emu.mmu_mut().flush_all_tlbs();
        self.emu.clear_decode_cache();
        Ok(())
    }

    /// Compute a canonical 256-bit BLAKE3 digest of full node state.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-system-user-node-v1\0");
        h.update(&self.id.0.to_le_bytes());
        h.update(self.name.as_bytes());
        h.update(&[0, u8::from(self.halted)]);
        if let Some(code) = self.exit_code {
            h.update(&[1]);
            h.update(&code.to_le_bytes());
        } else {
            h.update(&[0]);
        }
        h.update(&self.cycles.to_le_bytes());
        h.update(&self.emu.state_digest());
        for q in [&self.rx_frames, &self.tx_frames, &self.ipc_rx, &self.ipc_tx] {
            h.update(&(q.len() as u64).to_le_bytes());
            for item in q {
                h.update(&(item.len() as u64).to_le_bytes());
                h.update(item);
            }
        }
        *h.finalize().as_bytes()
    }
}

/// Classification of a KASAN shadow-byte violation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KasanBugKind {
    /// Partial-granule out-of-bounds access (shadow value `1..=7`).
    PartialOutOfBounds,
    /// Slab/heap redzone (`0xfa`).
    SlabOutOfBounds,
    /// Freed slab object / use-after-free (`0xfb` / `0xfd`).
    UseAfterFree,
    /// Stack redzone (`0xf1`..=`0xf3`).
    StackOutOfBounds,
    /// Stack use-after-return (`0xf5`) or use-after-scope (`0xf8`).
    StackUseAfterLifetime,
    /// Global variable redzone (`0xf9` / `0xfc`).
    GlobalOutOfBounds,
    /// Generic poisoned shadow byte (e.g. `0xfe` vmalloc/alloc, `0xff`).
    GenericPoison,
}

impl KasanBugKind {
    /// Classify a non-zero KASAN shadow byte according to standard granule encoding
    /// (`1..=127` are partial-granule valid byte counts across `shadow_scale` `1..=6`).
    #[must_use]
    pub const fn from_shadow(val: u8) -> Self {
        match val {
            1..=0x7f => Self::PartialOutOfBounds,
            0xf1..=0xf3 => Self::StackOutOfBounds,
            0xf5 | 0xf8 => Self::StackUseAfterLifetime,
            0xf9 | 0xfc => Self::GlobalOutOfBounds,
            0xfa => Self::SlabOutOfBounds,
            0xfb | 0xfd => Self::UseAfterFree,
            _ => Self::GenericPoison,
        }
    }
}

/// Configuration for [`KasanShadowCheck`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KasanConfig {
    /// Base offset added to `addr >> shadow_scale` when mapping guest shadow memory.
    pub shadow_offset: u64,
    /// Log2 shadow granule size (standard KASAN uses `3`, i.e. 1 shadow byte per 8 bytes).
    pub shadow_scale: u8,
    /// Inclusive lower bound of the monitored kernel address range.
    pub region_start: u64,
    /// Exclusive upper bound of the monitored kernel address range.
    pub region_end: u64,
    /// Maximum violation reports retained.
    pub max_reports: usize,
}

impl Default for KasanConfig {
    fn default() -> Self {
        Self {
            shadow_offset: 0,
            shadow_scale: 3,
            region_start: 0,
            region_end: u64::MAX,
            max_reports: DEFAULT_MAX_SANITIZER_REPORTS,
        }
    }
}

/// Recorded KASAN violation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KasanViolation {
    /// Program counter at the faulting access.
    pub pc: u64,
    /// Accessed address.
    pub addr: u64,
    /// Computed shadow byte address.
    pub shadow_addr: u64,
    /// Observed non-zero KASAN shadow byte.
    pub shadow_val: u8,
    /// Access width in bytes.
    pub size: u32,
    /// `true` for write, `false` for read.
    pub is_write: bool,
    /// Decoded bug classification.
    pub kind: KasanBugKind,
}

/// Clean-room kernel ASan (1:8 granule) shadow-byte checker supporting both guest-mapped shadow
/// memory and a host-side deterministic `BTreeMap` shadow table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KasanShadowCheck {
    config: KasanConfig,
    local_shadow: BTreeMap<u64, u8>,
    reports: Vec<KasanViolation>,
}

impl KasanShadowCheck {
    /// Create a checker with `config`.
    #[must_use]
    pub fn new(mut config: KasanConfig) -> Self {
        config.shadow_scale = config.shadow_scale.clamp(1, 6);
        Self {
            config,
            local_shadow: BTreeMap::new(),
            reports: Vec::new(),
        }
    }

    /// Compute the shadow byte address for `addr`.
    #[must_use]
    pub const fn shadow_addr(&self, addr: u64) -> u64 {
        (addr >> self.config.shadow_scale).wrapping_add(self.config.shadow_offset)
    }

    /// Return `true` if `addr` lies within the configured monitored region.
    #[must_use]
    pub const fn covers(&self, addr: u64) -> bool {
        addr >= self.config.region_start && addr < self.config.region_end
    }

    /// Poison the host-side shadow granules covering `[addr, addr + len)` with `poison_byte`.
    pub fn poison_local(&mut self, addr: u64, len: u64, poison_byte: u8) {
        if len == 0 {
            return;
        }
        let step = 1u64 << self.config.shadow_scale;
        let start = addr & !(step - 1);
        let end_incl = addr.saturating_add(len - 1) & !(step - 1);
        let mut cur = start;
        while cur <= end_incl {
            let saddr = self.shadow_addr(cur);
            if poison_byte == 0 {
                let _rem = self.local_shadow.remove(&saddr);
            } else {
                let _prev = self.local_shadow.insert(saddr, poison_byte);
            }
            let Some(next) = cur.checked_add(step) else {
                break;
            };
            cur = next;
        }
    }

    /// Mark an exact-size allocation `[addr, addr + size)` accessible in the host-side shadow map
    /// (writing a partial-granule tail count `1..granule` when `size` is unaligned).
    pub fn unpoison_local(&mut self, addr: u64, size: u64) {
        if size == 0 {
            return;
        }
        let step = 1u64 << self.config.shadow_scale;
        let mask = step - 1;
        let end = addr.saturating_add(size);
        let mut cur = addr & !mask;
        while cur < end {
            let saddr = self.shadow_addr(cur);
            let avail = end.saturating_sub(cur);
            if avail >= step {
                let _rem = self.local_shadow.remove(&saddr);
            } else {
                let _prev = self.local_shadow.insert(saddr, avail as u8);
            }
            let Some(next) = cur.checked_add(step) else {
                break;
            };
            cur = next;
        }
    }

    /// Check `[addr, addr + size)` against the host-side shadow table.
    pub fn check_local(
        &mut self,
        pc: u64,
        addr: u64,
        size: u32,
        is_write: bool,
    ) -> Result<(), KasanViolation> {
        let cfg = self.config;
        let local = &self.local_shadow;
        check_kasan_span(&cfg, &mut self.reports, pc, addr, size, is_write, |saddr| {
            local.get(&saddr).copied().unwrap_or(0)
        })
    }

    /// Check `[addr, addr + size)` against guest physical/virtual shadow memory in `mmu`.
    pub fn check_guest_mmu(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        pc: u64,
        addr: u64,
        size: u32,
        is_write: bool,
    ) -> Result<(), KasanViolation> {
        let cfg = self.config;
        check_kasan_span(&cfg, &mut self.reports, pc, addr, size, is_write, |saddr| {
            let mut b = [0u8; 1];
            match mmu.read_bytes(Address::new(space, saddr), &mut b) {
                Ok(()) => b[0],
                Err(_unmapped) => 0,
            }
        })
    }

    /// Borrow all recorded [`KasanViolation`] reports.
    #[must_use]
    pub fn reports(&self) -> &[KasanViolation] {
        &self.reports
    }

    /// Clear recorded violation reports (leaving shadow bytes intact).
    pub fn clear_reports(&mut self) {
        self.reports.clear();
    }
}

fn check_kasan_span<F>(
    cfg: &KasanConfig,
    reports: &mut Vec<KasanViolation>,
    pc: u64,
    addr: u64,
    size: u32,
    is_write: bool,
    mut read_shadow: F,
) -> Result<(), KasanViolation>
where
    F: FnMut(u64) -> u8,
{
    if size == 0 || cfg.region_start >= cfg.region_end {
        return Ok(());
    }
    let span_end_incl = addr.saturating_add(u64::from(size) - 1);
    let reg_end_incl = cfg.region_end - 1;
    if span_end_incl < cfg.region_start || addr > reg_end_incl {
        return Ok(());
    }
    let step = 1u64 << cfg.shadow_scale;
    let mask = step - 1;
    let mut cur = addr.max(cfg.region_start);
    let clamped_end_incl = span_end_incl.min(reg_end_incl);
    let mut remaining = clamped_end_incl - cur;
    let mut has_more = true;
    while has_more {
        let off = cur & mask;
        let max_in_granule = step - off;
        let chunk = if remaining >= max_in_granule - 1 {
            max_in_granule
        } else {
            remaining + 1
        };
        let saddr = (cur >> cfg.shadow_scale).wrapping_add(cfg.shadow_offset);
        let sval = read_shadow(saddr);
        if sval != 0 {
            let last_off = (off + chunk - 1) as u8;
            if (sval as i8) < 0 || last_off >= sval {
                let violation = KasanViolation {
                    pc,
                    addr: cur,
                    shadow_addr: saddr,
                    shadow_val: sval,
                    size,
                    is_write,
                    kind: KasanBugKind::from_shadow(sval),
                };
                if reports.len() < cfg.max_reports {
                    reports.push(violation);
                }
                return Err(violation);
            }
        }
        if chunk > remaining {
            has_more = false;
        } else {
            remaining -= chunk;
            let Some(next) = cur.checked_add(chunk) else {
                break;
            };
            cur = next;
        }
    }
    Ok(())
}

/// Recorded KMSAN uninitialized-memory read violation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KmsanViolation {
    /// Program counter of the faulting read.
    pub pc: u64,
    /// First uninitialized byte address touched by the read.
    pub addr: u64,
    /// Total read length in bytes.
    pub size: u32,
    /// 32-bit origin identifier associated with the uninitialized byte.
    pub origin: u32,
}

/// Clean-room kernel MSan byte-level shadow + origin tracker (sparse deterministic `BTreeMap`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KmsanHook {
    /// Maps uninitialized byte addresses to `(poison_mask, origin_id)`.
    uninit: BTreeMap<u64, (u8, u32)>,
    max_reports: usize,
    reports: Vec<KmsanViolation>,
}

impl Default for KmsanHook {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_SANITIZER_REPORTS)
    }
}

impl KmsanHook {
    /// Create an empty KMSAN shadow tracker retaining at most `max_reports` violations.
    #[must_use]
    pub fn new(max_reports: usize) -> Self {
        Self {
            uninit: BTreeMap::new(),
            max_reports,
            reports: Vec::new(),
        }
    }

    /// Mark `[addr, addr + len)` as uninitialized (`0xff`) with `origin` (capped at 16 MiB).
    pub fn mark_uninit(&mut self, addr: u64, len: u64, origin: u32) {
        const MAX_KMSAN_BYTES: usize = 16 * 1024 * 1024;
        for i in 0..len {
            let Some(a) = addr.checked_add(i) else {
                break;
            };
            if self.uninit.len() >= MAX_KMSAN_BYTES && !self.uninit.contains_key(&a) {
                break;
            }
            let _prev = self.uninit.insert(a, (0xff, origin));
        }
    }

    /// Mark `[addr, addr + len)` as initialized.
    pub fn mark_init(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end_incl = addr.saturating_add(len - 1);
        self.uninit.retain(|&a, _| a < addr || a > end_incl);
    }

    /// Copy shadow/origin state from `[src, src + len)` to `[dst, dst + len)` in `O(tracked)`
    /// time (handling overlaps safely and enforcing the 16 MiB tracked-byte cap).
    pub fn copy_shadow(&mut self, dst: u64, src: u64, len: u64) {
        const MAX_KMSAN_BYTES: usize = 16 * 1024 * 1024;
        if len == 0 || dst == src {
            return;
        }
        let src_end_incl = src.saturating_add(len - 1);
        let staged: Vec<(u64, (u8, u32))> = self
            .uninit
            .range(src..=src_end_incl)
            .map(|(&a, &v)| (a - src, v))
            .collect();
        self.mark_init(dst, len);
        for (off, v) in staged {
            let Some(da) = dst.checked_add(off) else {
                break;
            };
            if self.uninit.len() >= MAX_KMSAN_BYTES && !self.uninit.contains_key(&da) {
                break;
            }
            let _prev = self.uninit.insert(da, v);
        }
    }

    /// Check `[addr, addr + size)` for any uninitialized byte on a read at `pc`.
    pub fn check_read(&mut self, pc: u64, addr: u64, size: u32) -> Result<(), KmsanViolation> {
        let end = addr.saturating_add(u64::from(size));
        if let Some((&bad_addr, &(mask, origin))) = self.uninit.range(addr..end).next()
            && mask != 0
        {
            let v = KmsanViolation {
                pc,
                addr: bad_addr,
                size,
                origin,
            };
            if self.reports.len() < self.max_reports {
                self.reports.push(v);
            }
            return Err(v);
        }
        Ok(())
    }

    /// Borrow all recorded [`KmsanViolation`] reports.
    #[must_use]
    pub fn reports(&self) -> &[KmsanViolation] {
        &self.reports
    }

    /// Return the number of currently tracked uninitialized bytes.
    #[must_use]
    pub fn uninit_bytes(&self) -> usize {
        self.uninit.len()
    }

    /// Clear recorded violation reports (leaving tracked uninitialized shadow bytes intact).
    pub fn clear_reports(&mut self) {
        self.reports.clear();
    }
}

/// Thread-safe [`CodeInjector`] adapter for attaching [`KmsanHook`] to a [`crate::Chip`].
#[derive(Clone, Debug)]
pub struct SharedKmsan {
    inner: Arc<Mutex<KmsanHook>>,
    last_pc: u64,
}

impl SharedKmsan {
    /// Wrap a shared [`KmsanHook`].
    #[must_use]
    pub fn new(inner: Arc<Mutex<KmsanHook>>) -> Self {
        Self { inner, last_pc: 0 }
    }
}

impl CodeInjector for SharedKmsan {
    fn on_insn_start(&mut self, addr: Address, _decoded: &DecodedInst, _cpu: &CpuState) {
        self.last_pc = addr.offset;
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        if let Ok(mut guard) = self.inner.lock() {
            let _res = guard.check_read(self.last_pc, addr.offset, size);
        }
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.mark_init(addr.offset, u64::from(size));
        }
    }

    fn on_pcode_op(&mut self, _addr: Address, _inst: &PcodeInst, _effective_addr: Option<Address>) {
    }

    fn on_cmp(&mut self, _addr: Address, _op: PcodeOp, _lhs: u64, _rhs: u64, _width: u32) {}
}

/// Single memory access recorded by [`CrossChipTsan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TsanAccess {
    /// Monotonic event sequence number.
    pub seq: u64,
    /// Originating chip.
    pub chip: ChipId,
    /// Program counter.
    pub pc: u64,
    /// Accessed address.
    pub addr: u64,
    /// Access width in bytes.
    pub size: u32,
    /// `true` for write, `false` for read.
    pub is_write: bool,
    /// `true` for atomic/exclusive synchronization access.
    pub is_atomic: bool,
    /// Chip's local vector-clock epoch at the time of access.
    pub epoch: u64,
}

/// Detected unsynchronized cross-chip data race between `first` and `second`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataRaceReport {
    /// Earlier conflicting access.
    pub first: TsanAccess,
    /// Later conflicting access.
    pub second: TsanAccess,
}

/// Deterministic vector-clock cross-chip data-race recorder.
///
/// Tracks per-chip vector clocks (`BTreeMap<ChipId, u64>`), supports explicit
/// release/acquire synchronization edges (e.g., mailbox doorbells or spinlocks), and reports
/// concurrent cross-chip accesses where at least one is a non-atomic write.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossChipTsan {
    max_events: usize,
    max_races: usize,
    next_seq: u64,
    clocks: BTreeMap<ChipId, BTreeMap<ChipId, u64>>,
    sync_clocks: BTreeMap<u64, BTreeMap<ChipId, u64>>,
    last_write: BTreeMap<u64, TsanAccess>,
    last_reads: BTreeMap<u64, BTreeMap<ChipId, TsanAccess>>,
    events: Vec<TsanAccess>,
    races: Vec<DataRaceReport>,
}

impl Default for CrossChipTsan {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_SANITIZER_REPORTS * 8,
            DEFAULT_MAX_SANITIZER_REPORTS,
        )
    }
}

impl CrossChipTsan {
    /// Create a new cross-chip TSan recorder with bounded event and race logs.
    #[must_use]
    pub fn new(max_events: usize, max_races: usize) -> Self {
        Self {
            max_events,
            max_races,
            next_seq: 0,
            clocks: BTreeMap::new(),
            sync_clocks: BTreeMap::new(),
            last_write: BTreeMap::new(),
            last_reads: BTreeMap::new(),
            events: Vec::new(),
            races: Vec::new(),
        }
    }

    fn tick_chip(&mut self, chip: ChipId) -> u64 {
        let vc = self.clocks.entry(chip).or_default();
        let entry = vc.entry(chip).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    fn happens_before(&self, earlier: &TsanAccess, later_chip: ChipId) -> bool {
        if earlier.chip == later_chip {
            return true;
        }
        let seen = self
            .clocks
            .get(&later_chip)
            .and_then(|vc| vc.get(&earlier.chip))
            .copied()
            .unwrap_or(0);
        earlier.epoch <= seen
    }

    /// Record a release synchronization event by `chip` on `sync_addr` (e.g. doorbell write).
    pub fn record_release(&mut self, chip: ChipId, sync_addr: u64) {
        let _epoch = self.tick_chip(chip);
        let chip_vc = self.clocks.get(&chip).cloned().unwrap_or_default();
        let target = self.sync_clocks.entry(sync_addr).or_default();
        for (c, v) in chip_vc {
            let slot = target.entry(c).or_insert(0);
            if v > *slot {
                *slot = v;
            }
        }
        let _next = self.tick_chip(chip);
    }

    /// Record an acquire synchronization event by `chip` on `sync_addr` (e.g. doorbell ack).
    pub fn record_acquire(&mut self, chip: ChipId, sync_addr: u64) {
        let _epoch = self.tick_chip(chip);
        if let Some(src) = self.sync_clocks.get(&sync_addr).cloned() {
            let dst = self.clocks.entry(chip).or_default();
            for (c, v) in src {
                let slot = dst.entry(c).or_insert(0);
                if v > *slot {
                    *slot = v;
                }
            }
        }
    }

    /// Record one memory access and return the first newly detected [`DataRaceReport`], if any.
    pub fn record_access(
        &mut self,
        chip: ChipId,
        pc: u64,
        addr: u64,
        size: u32,
        is_write: bool,
        is_atomic: bool,
    ) -> Option<DataRaceReport> {
        let epoch = self.tick_chip(chip);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let access = TsanAccess {
            seq,
            chip,
            pc,
            addr,
            size: size.max(1),
            is_write,
            is_atomic,
            epoch,
        };
        if self.events.len() < self.max_events {
            self.events.push(access.clone());
        }
        let mut found: Option<DataRaceReport> = None;
        let span = u64::from(access.size.min(64));
        for i in 0..span {
            let Some(byte_addr) = addr.checked_add(i) else {
                break;
            };
            if let Some(prev_w) = self.last_write.get(&byte_addr)
                && prev_w.chip != chip
                && !(prev_w.is_atomic && is_atomic)
                && !self.happens_before(prev_w, chip)
                && found.is_none()
            {
                found = Some(DataRaceReport {
                    first: prev_w.clone(),
                    second: access.clone(),
                });
            }
            if is_write {
                if let Some(readers) = self.last_reads.get(&byte_addr) {
                    for (&rchip, prev_r) in readers {
                        if rchip != chip
                            && !(prev_r.is_atomic && is_atomic)
                            && !self.happens_before(prev_r, chip)
                            && found.is_none()
                        {
                            found = Some(DataRaceReport {
                                first: prev_r.clone(),
                                second: access.clone(),
                            });
                        }
                    }
                }
                let _prev = self.last_write.insert(byte_addr, access.clone());
            } else {
                let _prev = self
                    .last_reads
                    .entry(byte_addr)
                    .or_default()
                    .insert(chip, access.clone());
            }
        }
        if let Some(ref race) = found
            && self.races.len() < self.max_races
        {
            self.races.push(race.clone());
        }
        found
    }

    /// Borrow recorded access events.
    #[must_use]
    pub fn events(&self) -> &[TsanAccess] {
        &self.events
    }

    /// Borrow recorded data races.
    #[must_use]
    pub fn races(&self) -> &[DataRaceReport] {
        &self.races
    }

    /// Clear recorded data races (leaving vector clocks and synchronization history intact).
    pub fn clear_races(&mut self) {
        self.races.clear();
    }
}

/// Thread-safe [`CodeInjector`] adapter recording reads/writes for one `chip` in [`CrossChipTsan`].
#[derive(Clone, Debug)]
pub struct SharedCrossChipTsan {
    chip: ChipId,
    watch_start: u64,
    watch_end: u64,
    inner: Arc<Mutex<CrossChipTsan>>,
    last_pc: u64,
}

impl SharedCrossChipTsan {
    /// Construct an injector monitoring `[watch_start, watch_end)` for `chip`.
    #[must_use]
    pub fn new(
        chip: ChipId,
        watch_start: u64,
        watch_end: u64,
        inner: Arc<Mutex<CrossChipTsan>>,
    ) -> Self {
        Self {
            chip,
            watch_start,
            watch_end,
            inner,
            last_pc: 0,
        }
    }

    fn in_range(&self, addr: u64) -> bool {
        addr >= self.watch_start && addr < self.watch_end
    }
}

impl CodeInjector for SharedCrossChipTsan {
    fn on_insn_start(&mut self, addr: Address, _decoded: &DecodedInst, _cpu: &CpuState) {
        self.last_pc = addr.offset;
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        if self.in_range(addr.offset)
            && let Ok(mut guard) = self.inner.lock()
        {
            let _race =
                guard.record_access(self.chip, self.last_pc, addr.offset, size, false, false);
        }
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        if self.in_range(addr.offset)
            && let Ok(mut guard) = self.inner.lock()
        {
            let _race =
                guard.record_access(self.chip, self.last_pc, addr.offset, size, true, false);
        }
    }
}

/// Canonical runtime KASAN state attached inside [`SysSanitizerSuite`].
// PUBLIC-SDK: kernel sanitizer state alias consumed by SysSanitizerSuite and CLI callers.
pub type KasanState = KasanShadowCheck;

/// Canonical runtime KMSAN state attached inside [`SysSanitizerSuite`].
// PUBLIC-SDK: kernel sanitizer state alias consumed by SysSanitizerSuite and CLI callers.
pub type KmsanState = KmsanHook;

/// Canonical runtime KTSAN state attached inside [`SysSanitizerSuite`].
// PUBLIC-SDK: kernel sanitizer state alias consumed by SysSanitizerSuite and CLI callers.
pub type KtsanState = CrossChipTsan;

pub use crate::kmemleak::{
    DomainSwitchReport, KmemleakScanner, KtsanConfig, SysSanitizerConfig, SysSanitizerInjector,
    SysSanitizerReport, SysSanitizerSuite,
};
