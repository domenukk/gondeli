// SPDX-License-Identifier: MIT OR Apache-2.0
//! Five-granularity deterministic snapshots, canonical digests, and BLAKE3-authenticated wire
//! serialization for [`WorldRuntime`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{PAGE_SIZE, PagePerm, SharedRamSnapshot, SoftMmu};
use serde::{Deserialize, Serialize};

use crate::chip_snap::FastCoreSnapshot;
use crate::error::SysError;
use crate::machine::{ChipSnapshot, MachineSnapshot};
use crate::machine_cluster::ClusterSnapshot;
use crate::snapshot_v4::SnapshotV4;
use crate::sys_sanitizers::UserProcessSnapshot;
use crate::time::{ChipId, TimeDomainSnapshot};

use super::links::{
    LinkKey, NetLinkProfile, NullModemLink, VirtualRouter, WorldDmaLink, WorldGpioLink,
    WorldIrqLink, WorldPrng,
};
use super::{WorldIpcChannel, WorldRuntime};

/// Canonical 8-byte magic prefix for serialized [`WorldSnapshot`] blobs.
pub const WORLD_SNAP_MAGIC: &[u8; 8] = b"GNDWLD01";

/// Canonical binary format version for serialized [`WorldSnapshot`] blobs.
pub const WORLD_SNAP_VERSION: u32 = 1;

/// Maximum accepted serialized [`WorldSnapshot`] size in bytes (`512 MiB`).
pub const MAX_WORLD_SNAP_BYTES: usize = 512 * 1024 * 1024;

const HEADER_LEN: usize = 20;
const TRAILER_LEN: usize = 32;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorldMeta {
    time: TimeDomainSnapshot,
    ipc_channels: BTreeMap<String, WorldIpcChannel>,
    link_profiles: BTreeMap<LinkKey, NetLinkProfile>,
    prng: WorldPrng,
    routers: BTreeMap<String, VirtualRouter>,
    null_modems: BTreeMap<String, NullModemLink>,
    dma_links: BTreeMap<String, WorldDmaLink>,
    irq_links: BTreeMap<String, WorldIrqLink>,
    gpio_links: BTreeMap<String, WorldGpioLink>,
    stopped: bool,
    paused_machines: BTreeSet<String>,
    paused_user_nodes: BTreeSet<String>,
}

/// Atomic snapshot of an entire [`WorldRuntime`].
#[derive(Clone, Debug)]
pub struct WorldSnapshot {
    meta: WorldMeta,
    machines: BTreeMap<String, MachineSnapshot>,
    user_nodes: BTreeMap<String, UserProcessSnapshot>,
    machine_v4: BTreeMap<String, Vec<u8>>,
    user_node_wire: BTreeMap<String, Vec<u8>>,
    switches: BTreeMap<String, Vec<u8>>,
    world_shared_ram: BTreeMap<String, SharedRamSnapshot>,
}

#[derive(Deserialize)]
struct WorldSnapshotWire {
    meta: WorldMeta,
    machine_v4: BTreeMap<String, Vec<u8>>,
    user_node_wire: BTreeMap<String, Vec<u8>>,
    switches: BTreeMap<String, Vec<u8>>,
    world_shared_ram: BTreeMap<String, Vec<u8>>,
}

#[derive(Serialize)]
struct WorldSnapshotWireRef<'a> {
    meta: &'a WorldMeta,
    machine_v4: &'a BTreeMap<String, Vec<u8>>,
    user_node_wire: &'a BTreeMap<String, Vec<u8>>,
    switches: &'a BTreeMap<String, Vec<u8>>,
    world_shared_ram: &'a BTreeMap<String, Vec<u8>>,
}

struct RollbackState {
    meta: WorldMeta,
    machines: BTreeMap<String, MachineSnapshot>,
    user_nodes: BTreeMap<String, UserProcessSnapshot>,
    switches: BTreeMap<String, Vec<u8>>,
    world_shared_ram: BTreeMap<String, SharedRamSnapshot>,
}

impl WorldSnapshot {
    /// Borrow the serialized snapshot of switch `name`, if present.
    #[must_use]
    pub fn switch_snapshot(&self, name: &str) -> Option<&[u8]> {
        self.switches.get(name).map(Vec::as_slice)
    }

    /// Mutably borrow the serialized snapshot of switch `name`, if present.
    pub fn switch_snapshot_mut(&mut self, name: &str) -> Option<&mut Vec<u8>> {
        self.switches.get_mut(name)
    }

    /// Borrow the in-memory machine snapshot for `name`, if present.
    #[must_use]
    pub fn machine_snapshot(&self, name: &str) -> Option<&MachineSnapshot> {
        self.machines.get(name)
    }

    /// Mutably borrow the in-memory machine snapshot for `name`, if present.
    pub fn machine_snapshot_mut(&mut self, name: &str) -> Option<&mut MachineSnapshot> {
        self.machines.get_mut(name)
    }

    /// Return `true` if the world was stopped when this snapshot was captured.
    #[must_use]
    pub const fn is_stopped(&self) -> bool {
        self.meta.stopped
    }

    /// Return sorted machine names recorded in this snapshot.
    #[must_use]
    pub fn machine_names(&self) -> Vec<String> {
        if !self.machine_v4.is_empty() {
            self.machine_v4.keys().cloned().collect()
        } else {
            self.machines.keys().cloned().collect()
        }
    }

    /// Return sorted user-node names recorded in this snapshot.
    #[must_use]
    pub fn user_node_names(&self) -> Vec<String> {
        if !self.user_node_wire.is_empty() {
            self.user_node_wire.keys().cloned().collect()
        } else {
            self.user_nodes.keys().cloned().collect()
        }
    }

    /// Return sorted switch names recorded in this snapshot.
    #[must_use]
    pub fn switch_names(&self) -> Vec<String> {
        self.switches.keys().cloned().collect()
    }

    /// Return sorted cross-machine shared-RAM names recorded in this snapshot.
    #[must_use]
    pub fn world_shared_ram_names(&self) -> Vec<String> {
        self.world_shared_ram.keys().cloned().collect()
    }

    /// Encode this snapshot as a framed, BLAKE3-authenticated, zero-page-skipping byte vector.
    pub fn to_bytes(&self) -> Result<Vec<u8>, SysError> {
        if !self.machines.is_empty() && self.machine_v4.len() != self.machines.len() {
            return Err(SysError::Snapshot(
                "missing wire machine frames".to_string(),
            ));
        }
        if !self.user_nodes.is_empty() && self.user_node_wire.len() != self.user_nodes.len() {
            return Err(SysError::Snapshot(
                "missing wire user-node frames".to_string(),
            ));
        }
        let mut ram_wire = BTreeMap::new();
        for (name, rsnap) in &self.world_shared_ram {
            let _prev = ram_wire.insert(name.clone(), rsnap.to_bytes()?);
        }
        let wire = WorldSnapshotWireRef {
            meta: &self.meta,
            machine_v4: &self.machine_v4,
            user_node_wire: &self.user_node_wire,
            switches: &self.switches,
            world_shared_ram: &ram_wire,
        };
        let body = postcard::to_allocvec(&wire)
            .map_err(|err| SysError::Snapshot(format!("encode world snapshot failed: {err}")))?;
        let total = HEADER_LEN
            .checked_add(body.len())
            .and_then(|n| n.checked_add(TRAILER_LEN))
            .ok_or_else(|| SysError::Snapshot("world snapshot size overflow".to_string()))?;
        if total > MAX_WORLD_SNAP_BYTES {
            return Err(SysError::Snapshot(format!(
                "world snapshot size {total} exceeds limit {MAX_WORLD_SNAP_BYTES}"
            )));
        }
        let body_len = u64::try_from(body.len()).map_err(|_err| {
            SysError::Snapshot("world snapshot body length overflow".to_string())
        })?;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(WORLD_SNAP_MAGIC);
        out.extend_from_slice(&WORLD_SNAP_VERSION.to_le_bytes());
        out.extend_from_slice(&body_len.to_le_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(blake3::hash(&out).as_bytes());
        Ok(out)
    }

    /// Decode and authenticate a [`WorldSnapshot`] produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SysError> {
        if bytes.len() > MAX_WORLD_SNAP_BYTES || bytes.len() < HEADER_LEN + TRAILER_LEN {
            return Err(SysError::Snapshot(
                "invalid world snapshot length".to_string(),
            ));
        }
        if &bytes[0..8] != WORLD_SNAP_MAGIC {
            return Err(SysError::Snapshot(
                "invalid world snapshot magic".to_string(),
            ));
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != WORLD_SNAP_VERSION {
            return Err(SysError::Snapshot(format!(
                "unsupported world snapshot version {version}"
            )));
        }
        let raw_len = u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]);
        let body_len = usize::try_from(raw_len).map_err(|_err| {
            SysError::Snapshot("world snapshot length exceeds usize".to_string())
        })?;
        let payload_end = HEADER_LEN
            .checked_add(body_len)
            .ok_or_else(|| SysError::Snapshot("world snapshot length overflow".to_string()))?;
        if payload_end.checked_add(TRAILER_LEN) != Some(bytes.len()) {
            return Err(SysError::Snapshot(
                "world snapshot length mismatch or trailing bytes".to_string(),
            ));
        }
        if blake3::hash(&bytes[..payload_end]).as_bytes() != &bytes[payload_end..] {
            return Err(SysError::Snapshot(
                "world snapshot BLAKE3 checksum mismatch".to_string(),
            ));
        }
        let (wire, trailing): (WorldSnapshotWire, &[u8]) =
            postcard::take_from_bytes(&bytes[HEADER_LEN..payload_end])
                .map_err(|err| SysError::Snapshot(format!("corrupt world snapshot body: {err}")))?;
        if !trailing.is_empty() {
            return Err(SysError::Snapshot(
                "trailing bytes in world snapshot body".to_string(),
            ));
        }
        let mut world_shared_ram = BTreeMap::new();
        for (name, raw) in wire.world_shared_ram {
            let _prev = world_shared_ram.insert(name, SharedRamSnapshot::from_bytes(&raw)?);
        }
        Ok(Self {
            meta: wire.meta,
            machines: BTreeMap::new(),
            user_nodes: BTreeMap::new(),
            machine_v4: wire.machine_v4,
            user_node_wire: wire.user_node_wire,
            switches: wire.switches,
            world_shared_ram,
        })
    }
}

fn same_keys<A, B>(
    kind: &str,
    live: &BTreeMap<String, A>,
    snap: &BTreeMap<String, B>,
) -> Result<(), SysError> {
    if live.len() != snap.len() || !live.keys().all(|k| snap.contains_key(k)) {
        return Err(SysError::Snapshot(format!(
            "world snapshot {kind} set mismatch"
        )));
    }
    Ok(())
}

fn missing(kind: &str, name: &str) -> SysError {
    SysError::Snapshot(format!("missing {kind} `{name}`"))
}

fn hash_postcard<T: Serialize>(hasher: &mut blake3::Hasher, value: &T) {
    if let Ok(bytes) = postcard::to_allocvec(value) {
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
}

impl WorldRuntime {
    fn capture_meta(&self) -> WorldMeta {
        WorldMeta {
            time: self.time.snapshot(),
            ipc_channels: self.ipc_channels.clone(),
            link_profiles: self.link_profiles.clone(),
            prng: self.prng,
            routers: self.routers.clone(),
            null_modems: self.null_modems.clone(),
            dma_links: self.dma_links.clone(),
            irq_links: self.irq_links.clone(),
            gpio_links: self.gpio_links.clone(),
            stopped: self.stopped,
            paused_machines: self.paused_machines.clone(),
            paused_user_nodes: self.paused_user_nodes.clone(),
        }
    }

    fn apply_meta(&mut self, meta: WorldMeta) {
        self.time.restore(&meta.time);
        self.ipc_channels = meta.ipc_channels;
        self.link_profiles = meta.link_profiles;
        self.prng = meta.prng;
        self.routers = meta.routers;
        self.null_modems = meta.null_modems;
        self.dma_links = meta.dma_links;
        self.irq_links = meta.irq_links;
        self.gpio_links = meta.gpio_links;
        self.stopped = meta.stopped;
        self.paused_machines = meta.paused_machines;
        self.paused_user_nodes = meta.paused_user_nodes;
    }

    /// Capture a CoW snapshot of a single chip on `machine`.
    pub fn snapshot_chip(&mut self, machine: &str, chip: ChipId) -> Result<ChipSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?.snapshot_chip(chip)
    }

    /// Restore a single chip on `machine` from `snap`.
    pub fn restore_chip(
        &mut self,
        machine: &str,
        chip: ChipId,
        snap: &ChipSnapshot,
    ) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?.restore_chip(chip, snap)
    }

    /// Capture a lightweight dirty-page [`FastCoreSnapshot`] for one chip.
    pub fn capture_fast_chip(
        &mut self,
        machine: &str,
        chip: ChipId,
        include_peripherals: bool,
    ) -> Result<FastCoreSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?
            .chip_mut(chip)
            .ok_or(SysError::UnknownChip(chip))?
            .capture_fast_core_snapshot(include_peripherals)
    }

    /// Restore a chip from `snap`, returning the count of dirty pages reset.
    pub fn restore_fast_chip(
        &mut self,
        machine: &str,
        chip: ChipId,
        snap: &FastCoreSnapshot,
    ) -> Result<usize, SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?
            .chip_mut(chip)
            .ok_or(SysError::UnknownChip(chip))?
            .restore_fast_core_snapshot(snap)
    }

    /// Capture an atomic snapshot of a chip cluster on `machine`.
    pub fn snapshot_cluster(
        &mut self,
        machine: &str,
        cluster: &str,
    ) -> Result<ClusterSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?.snapshot_cluster(cluster)
    }

    /// Atomically restore a chip cluster on `machine` from `snap`.
    pub fn restore_cluster(
        &mut self,
        machine: &str,
        snap: &ClusterSnapshot,
    ) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?.restore_cluster(snap)
    }

    /// Capture a snapshot of a single named [`crate::Machine`].
    pub fn snapshot_machine(&mut self, machine: &str) -> Result<MachineSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        self.machine_mut_or_err(machine)?.snapshot()
    }

    /// Restore a single named [`crate::Machine`] from `snap`.
    pub fn restore_machine(
        &mut self,
        machine: &str,
        snap: &MachineSnapshot,
    ) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        let m = self.machine_mut_or_err(machine)?;
        m.restore(snap)?;
        if m.is_paused() {
            let _ins = self.paused_machines.insert(machine.to_string());
        } else {
            let _rem = self.paused_machines.remove(machine);
        }
        Ok(())
    }

    /// Serialize a single [`crate::VirtualNetSwitch`].
    pub fn snapshot_switch(&self, switch: &str) -> Result<Vec<u8>, SysError> {
        self.ensure_not_poisoned()?;
        self.switches
            .get(switch)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown switch `{switch}`")))?
            .snapshot_bytes()
            .map_err(SysError::Snapshot)
    }

    /// Restore a single [`crate::VirtualNetSwitch`] from bytes.
    pub fn restore_switch(&mut self, switch: &str, bytes: &[u8]) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        self.switches
            .get_mut(switch)
            .ok_or_else(|| SysError::InvalidConfig(format!("unknown switch `{switch}`")))?
            .restore_bytes(bytes)
            .map_err(SysError::Snapshot)
    }

    /// Capture a CoW snapshot of a single [`crate::UserProcessChipNode`].
    pub fn snapshot_user_node(&mut self, node: &str) -> Result<UserProcessSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        Ok(self.user_node_mut_or_err(node)?.snapshot())
    }

    /// Restore a single [`crate::UserProcessChipNode`] from `snap`.
    pub fn restore_user_node(
        &mut self,
        node: &str,
        snap: &UserProcessSnapshot,
    ) -> Result<(), SysError> {
        self.ensure_not_poisoned()?;
        self.user_node_mut_or_err(node)?.restore(snap);
        Ok(())
    }

    /// Capture an atomic full-world snapshot (both in-memory CoW and portable wire payloads).
    pub fn snapshot(&mut self) -> Result<WorldSnapshot, SysError> {
        self.ensure_not_poisoned()?;
        let mut machines = BTreeMap::new();
        let mut machine_v4 = BTreeMap::new();
        for (name, m) in &mut self.machines {
            let _prev = machines.insert(name.clone(), m.snapshot()?);
            let _prev = machine_v4.insert(name.clone(), SnapshotV4::capture(m)?.to_bytes()?);
        }
        let mut user_nodes = BTreeMap::new();
        let mut user_node_wire = BTreeMap::new();
        for (name, u) in &mut self.user_nodes {
            let _prev = user_nodes.insert(name.clone(), u.snapshot());
            let _prev = user_node_wire.insert(name.clone(), u.snapshot_wire_bytes()?);
        }
        let mut switches = BTreeMap::new();
        for (name, sw) in &self.switches {
            let bytes = sw.snapshot_bytes().map_err(SysError::Snapshot)?;
            let _prev = switches.insert(name.clone(), bytes);
        }
        let world_shared_ram = self
            .world_shared_ram
            .iter()
            .map(|(n, e)| (n.clone(), e.region.snapshot()))
            .collect();
        Ok(WorldSnapshot {
            meta: self.capture_meta(),
            machines,
            user_nodes,
            machine_v4,
            user_node_wire,
            switches,
            world_shared_ram,
        })
    }

    #[inline(never)]
    fn capture_rollback(&mut self) -> Option<RollbackState> {
        if self.poisoned {
            return None;
        }
        let mut machines = BTreeMap::new();
        for (name, m) in &mut self.machines {
            let Ok(ms) = m.snapshot() else {
                return None;
            };
            let _prev = machines.insert(name.clone(), ms);
        }
        let mut switches = BTreeMap::new();
        for (name, sw) in &self.switches {
            let Ok(bytes) = sw.snapshot_bytes() else {
                return None;
            };
            let _prev = switches.insert(name.clone(), bytes);
        }
        Some(RollbackState {
            meta: self.capture_meta(),
            machines,
            user_nodes: self
                .user_nodes
                .iter_mut()
                .map(|(n, u)| (n.clone(), u.snapshot()))
                .collect(),
            switches,
            world_shared_ram: self
                .world_shared_ram
                .iter()
                .map(|(n, e)| (n.clone(), e.region.snapshot()))
                .collect(),
        })
    }

    #[inline(never)]
    fn apply_rollback(&mut self, rb: RollbackState) {
        self.apply_meta(rb.meta);
        for (name, bytes) in rb.switches {
            if let Some(sw) = self.switches.get_mut(&name) {
                let _res = sw.restore_bytes(&bytes);
            }
        }
        for (name, rsnap) in rb.world_shared_ram {
            if let Some(entry) = self.world_shared_ram.get(&name) {
                let _res = entry.region.restore(&rsnap);
            }
        }
        for (name, usnap) in rb.user_nodes {
            if let Some(u) = self.user_nodes.get_mut(&name) {
                u.restore(&usnap);
            }
        }
        for (name, msnap) in rb.machines {
            if let Some(m) = self.machines.get_mut(&name) {
                let _res = m.restore(&msnap);
            }
        }
    }

    #[inline(never)]
    fn validate_snapshot(
        &self,
        snap: &WorldSnapshot,
    ) -> Result<Option<BTreeMap<String, SnapshotV4>>, SysError> {
        let inmem_m = !snap.machines.is_empty();
        if inmem_m {
            same_keys("machine", &self.machines, &snap.machines)?;
        } else {
            same_keys("machine", &self.machines, &snap.machine_v4)?;
        }
        if !snap.user_nodes.is_empty() {
            same_keys("user node", &self.user_nodes, &snap.user_nodes)?;
        } else {
            same_keys("user node", &self.user_nodes, &snap.user_node_wire)?;
        }
        same_keys("switch", &self.switches, &snap.switches)?;
        same_keys("IPC channel", &self.ipc_channels, &snap.meta.ipc_channels)?;
        same_keys("router", &self.routers, &snap.meta.routers)?;
        same_keys("null-modem", &self.null_modems, &snap.meta.null_modems)?;
        same_keys("DMA link", &self.dma_links, &snap.meta.dma_links)?;
        same_keys("IRQ link", &self.irq_links, &snap.meta.irq_links)?;
        same_keys("GPIO link", &self.gpio_links, &snap.meta.gpio_links)?;
        same_keys(
            "world shared RAM",
            &self.world_shared_ram,
            &snap.world_shared_ram,
        )?;
        if snap
            .meta
            .ipc_channels
            .values()
            .any(|c| c.max_depth == 0 || c.queue.len() > c.max_depth)
        {
            return Err(SysError::Snapshot(
                "invalid IPC channel snapshot bounds".to_string(),
            ));
        }
        if inmem_m || self.machines.is_empty() {
            return Ok(None);
        }
        let mut decoded = BTreeMap::new();
        for (name, bytes) in &snap.machine_v4 {
            let _prev = decoded.insert(name.clone(), SnapshotV4::from_bytes(bytes)?);
        }
        Ok(Some(decoded))
    }

    /// Restore the entire world from `snap` with rollback attempt and poison latch on failure.
    pub fn restore(&mut self, snap: &WorldSnapshot) -> Result<(), SysError> {
        let decoded_v4 = match self.validate_snapshot(snap) {
            Ok(v4) => v4,
            Err(err) => return Err(self.latch_poison(err)),
        };
        let rollback = self.capture_rollback();
        let res = self.apply_restore_inner(snap, decoded_v4.as_ref());
        match res {
            Ok(()) => {
                self.poisoned = false;
                self.poison_reason = None;
                Ok(())
            }
            Err(err) => {
                if let Some(rb) = rollback {
                    self.apply_rollback(rb);
                }
                Err(self.latch_poison(err))
            }
        }
    }

    fn latch_poison(&mut self, err: SysError) -> SysError {
        self.poisoned = true;
        self.poison_reason = Some(err.to_string());
        err
    }

    #[inline(never)]
    fn apply_restore_inner(
        &mut self,
        snap: &WorldSnapshot,
        decoded_v4: Option<&BTreeMap<String, SnapshotV4>>,
    ) -> Result<(), SysError> {
        self.time.restore(&snap.meta.time);
        for (name, sw) in self.switches.iter_mut().rev() {
            let bytes = snap
                .switches
                .get(name)
                .ok_or_else(|| missing("switch", name))?;
            sw.restore_bytes(bytes).map_err(SysError::Snapshot)?;
        }
        for (name, entry) in &self.world_shared_ram {
            let rsnap = snap
                .world_shared_ram
                .get(name)
                .ok_or_else(|| missing("RAM", name))?;
            entry.region.restore(rsnap)?;
        }
        let inmem_u = !snap.user_nodes.is_empty();
        for (name, u) in self.user_nodes.iter_mut().rev() {
            if inmem_u {
                u.restore(
                    snap.user_nodes
                        .get(name)
                        .ok_or_else(|| missing("user node", name))?,
                );
            } else {
                let b = snap
                    .user_node_wire
                    .get(name)
                    .ok_or_else(|| missing("user node", name))?;
                u.restore_wire_bytes(b)?;
            }
        }
        for (name, m) in self.machines.iter_mut().rev() {
            if let Some(v4_map) = decoded_v4 {
                v4_map
                    .get(name)
                    .ok_or_else(|| missing("machine", name))?
                    .apply_to(m)?;
            } else {
                m.restore(
                    snap.machines
                        .get(name)
                        .ok_or_else(|| missing("machine", name))?,
                )?;
            }
            for cid in m.chip_ids() {
                if let Some(c) = m.chip_mut(cid) {
                    let _smc = c.sync_shared_ram_smc()?;
                }
            }
        }
        self.apply_meta(snap.meta.clone());
        Ok(())
    }

    /// Compute a canonical 256-bit BLAKE3 digest of full world state.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-system-world-v2\0");
        h.update(&self.time.digest());
        h.update(&[u8::from(self.stopped)]);
        h.update(&self.prng.state().to_le_bytes());
        for (name, m) in &self.machines {
            h.update(name.as_bytes());
            h.update(&[0, u8::from(self.paused_machines.contains(name))]);
            h.update(&m.state_digest());
        }
        for (name, u) in &self.user_nodes {
            h.update(name.as_bytes());
            h.update(&[0, u8::from(self.paused_user_nodes.contains(name))]);
            h.update(&u.state_digest());
        }
        for (name, sw) in &self.switches {
            h.update(name.as_bytes());
            h.update(&[0]);
            h.update(&sw.state_digest());
        }
        for (name, entry) in &self.world_shared_ram {
            h.update(name.as_bytes());
            h.update(&[0]);
            h.update(&entry.region.content_digest());
        }
        hash_postcard(&mut h, &self.ipc_channels);
        hash_postcard(&mut h, &self.link_profiles);
        hash_postcard(&mut h, &self.routers);
        hash_postcard(&mut h, &self.null_modems);
        hash_postcard(&mut h, &self.dma_links);
        hash_postcard(&mut h, &self.irq_links);
        hash_postcard(&mut h, &self.gpio_links);
        *h.finalize().as_bytes()
    }
}

const USER_PAGE_PERM_MASK: u8 = PagePerm::MAP.bits()
    | PagePerm::READ.bits()
    | PagePerm::WRITE.bits()
    | PagePerm::EXEC.bits()
    | PagePerm::INIT.bits();

#[derive(Serialize, Deserialize)]
pub(crate) struct UserNodePageWire {
    pfn: u64,
    perm: u8,
    perm_bytes: Vec<u8>,
    data: Vec<u8>,
}

const MAX_ZERO_PAGE_CACHE: usize = 16;

/// Canonical 4 KiB read-only zero page shared across snapshot restore paths.
pub(crate) static ZERO_PAGE: [u8; PAGE_SIZE] = [0u8; PAGE_SIZE];

/// Half-open 4 KiB PFN interval `[start, end)`.
#[derive(Clone, Copy)]
pub(crate) struct PfnSpan {
    pub(crate) start: u64,
    pub(crate) end: u64,
}

/// Merge a list of half-open PFN intervals into sorted, non-overlapping spans.
pub(crate) fn merge_pfn_spans(mut spans: Vec<PfnSpan>) -> Vec<PfnSpan> {
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_unstable_by_key(|s| (s.start, s.end));
    let mut merged: Vec<PfnSpan> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(last) = merged.last_mut()
            && span.start <= last.end
        {
            if span.end > last.end {
                last.end = span.end;
            }
        } else {
            merged.push(span);
        }
    }
    merged
}

/// Return `true` iff every byte in `page` is zero, scanning in 8-byte words.
pub(crate) fn is_all_zero_page(page: &[u8; PAGE_SIZE]) -> bool {
    page.as_chunks::<{ core::mem::size_of::<u64>() }>()
        .0
        .iter()
        .all(|&word| u64::from_ne_bytes(word) == 0)
}

/// Small pointer-identity cache of pages already verified all-zero during a single immutable
/// borrow of [`SoftMmu`], skipping repeated scans of shared zero-page `Arc<PageData>` allocations.
pub(crate) struct ZeroPageCache<'a> {
    known_zero: Vec<&'a [u8; PAGE_SIZE]>,
}

impl<'a> ZeroPageCache<'a> {
    pub(crate) const fn new() -> Self {
        Self {
            known_zero: Vec::new(),
        }
    }

    pub(crate) fn is_zero(&mut self, page: &'a [u8; PAGE_SIZE]) -> bool {
        if self.known_zero.iter().any(|&z| core::ptr::eq(z, page)) {
            return true;
        }
        if is_all_zero_page(page) {
            if self.known_zero.len() < MAX_ZERO_PAGE_CACHE {
                self.known_zero.push(page);
            }
            true
        } else {
            false
        }
    }
}

pub(crate) fn encode_user_pages(mmu: &SoftMmu, space: AddressSpaceId) -> Vec<UserNodePageWire> {
    let map_bit = PagePerm::MAP.bits();
    let mut pages = Vec::new();
    let mut zero_cache = ZeroPageCache::new();
    let mut known_uniform_perm: Vec<&[u8; PAGE_SIZE]> = Vec::new();
    for pfn in mmu.mapped_pfns_in_space(space) {
        let (Some(data_slice), Some(perm_slice)) = (
            mmu.page_data_slice(space, pfn),
            mmu.page_perm_slice(space, pfn),
        ) else {
            continue;
        };
        let perm = perm_slice[0] & USER_PAGE_PERM_MASK;
        let uniform = known_uniform_perm
            .iter()
            .any(|&u| core::ptr::eq(u, perm_slice))
            || {
                let is_uni = perm_slice
                    .iter()
                    .all(|&p| (p & USER_PAGE_PERM_MASK) == perm);
                if is_uni && known_uniform_perm.len() < MAX_ZERO_PAGE_CACHE {
                    known_uniform_perm.push(perm_slice);
                }
                is_uni
            };
        let mapped = if uniform {
            (perm & map_bit) != 0
        } else {
            perm_slice.iter().any(|&p| (p & map_bit) != 0)
        };
        if !mapped {
            continue;
        }
        let perm_bytes = if uniform {
            Vec::new()
        } else {
            perm_slice
                .iter()
                .map(|&p| p & USER_PAGE_PERM_MASK)
                .collect()
        };
        let data = if zero_cache.is_zero(data_slice) {
            Vec::new()
        } else {
            data_slice.to_vec()
        };
        pages.push(UserNodePageWire {
            pfn,
            perm,
            perm_bytes,
            data,
        });
    }
    pages
}

pub(crate) fn restore_user_pages(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    pages: &[UserNodePageWire],
) -> Result<(), SysError> {
    let mut seen = BTreeSet::new();
    for pg in pages {
        let bad_len = (!pg.data.is_empty() && pg.data.len() != PAGE_SIZE)
            || (!pg.perm_bytes.is_empty() && pg.perm_bytes.len() != PAGE_SIZE);
        let bad_perm = (pg.perm & !USER_PAGE_PERM_MASK) != 0
            || pg
                .perm_bytes
                .iter()
                .any(|&p| (p & !USER_PAGE_PERM_MASK) != 0);
        if pg.pfn >= (1u64 << 52) || bad_len || bad_perm || !seen.insert(pg.pfn) {
            return Err(SysError::Snapshot(
                "invalid page in user node snapshot".to_string(),
            ));
        }
    }
    mmu.clear_space(space);
    for pg in pages {
        let base = pg.pfn << 12;
        if pg.perm_bytes.is_empty() {
            if (pg.perm & PagePerm::MAP.bits()) != 0 {
                restore_user_span(mmu, space, base, PAGE_SIZE, pg.perm, &pg.data)?;
            }
            continue;
        }
        let mut i = 0usize;
        while i < PAGE_SIZE {
            let p = pg.perm_bytes[i];
            let mut j = i + 1;
            while j < PAGE_SIZE && pg.perm_bytes[j] == p {
                j += 1;
            }
            if (p & PagePerm::MAP.bits()) != 0 {
                let slice = if pg.data.is_empty() {
                    &[]
                } else {
                    &pg.data[i..j]
                };
                restore_user_span(mmu, space, base + i as u64, j - i, p, slice)?;
            }
            i = j;
        }
    }
    Ok(())
}

fn restore_user_span(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    base: u64,
    len: usize,
    perm_bits: u8,
    data: &[u8],
) -> Result<(), SysError> {
    let addr = Address::new(space, base);
    let perm = PagePerm::from_bits_truncate(perm_bits);
    mmu.map_range(addr, len as u64, perm)
        .map_err(|e| SysError::Snapshot(e.to_string()))?;
    if !data.is_empty() && data.iter().any(|&b| b != 0) {
        mmu.write_phys_raw(addr, data)
            .map_err(|e| SysError::Snapshot(e.to_string()))?;
        if !perm.contains(PagePerm::INIT) {
            mmu.set_init_range(addr, len as u64, false)
                .map_err(|e| SysError::Snapshot(e.to_string()))?;
        }
    }
    Ok(())
}
