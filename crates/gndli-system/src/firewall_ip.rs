// SPDX-License-Identifier: MIT OR Apache-2.0
//! ARMv9 RME Granule Protection Table, DMA memory adapters, and dynamic firewall peripherals.

#![forbid(unsafe_code)]

use core::any::Any;
use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::iommu_extra::SharedIommu;
use crate::iommu_walk::{IommuMmioGate, read_le_u32, write_le_u64};
use crate::mmu::{Aarch64El3, GuardedLevel, PhysMem, ScrEl3};
use crate::trust::{
    AccessKind, AccessPerms, BusTxn, FirewallAction, FirewallRule, InitiatorId, SecurityState,
    SharedFabricFirewall,
};
use crate::world_taint::{TaintBoundaryKind, WorldTaintTracker};

/// Default MMIO aperture size for [`RegionFirewallPeriph`] and [`RegisterFirewallPeriph`].
pub const FIREWALL_PERIPH_MMIO_SIZE: u64 = 0x1000;

const MAX_GPT_OVERRIDE_GRANULES: usize = 1_048_576;
const MAX_FIREWALL_SLOTS: usize = 120;
const FIREWALL_RULE_ID_STRIDE: u32 = 0x0100;
const MAX_RULE_ID_BASE: u32 = u32::MAX - (MAX_FIREWALL_SLOTS as u32);
const REGION_RULE_ID_BASE: u32 = 0x1000_0000;
const REGION_RULE_ID_LIMIT: u32 = 0x2000_0000;
const REGISTER_RULE_ID_BASE: u32 = 0x2000_0000;
const REGISTER_RULE_ID_LIMIT: u32 = 0x3000_0000;
const ATTR_ENABLE: u32 = 1 << 0;
const ATTR_DENY: u32 = 1 << 12;
const ATTR_LOCK: u32 = 1 << 31;

static NEXT_REGION_RULE_ID_BASE: AtomicU32 = AtomicU32::new(REGION_RULE_ID_BASE);
static NEXT_REGISTER_RULE_ID_BASE: AtomicU32 = AtomicU32::new(REGISTER_RULE_ID_BASE);

fn alloc_rule_id_base(counter: &AtomicU32, start: u32, limit: u32) -> u32 {
    loop {
        let cur = counter.load(Ordering::Relaxed);
        let next = cur
            .checked_add(FIREWALL_RULE_ID_STRIDE)
            .filter(|&n| n < limit)
            .unwrap_or(start);
        if counter
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return cur;
        }
    }
}

/// Granule Protection Identifier (`GPI`) encoding for ARMv9 RME physical address spaces.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum GptGpi {
    /// Reject access from every security state.
    #[default]
    NoAccess = 0,
    /// Secure physical address space.
    Secure = 8,
    /// Non-Secure physical address space.
    NonSecure = 9,
    /// Root physical address space.
    Root = 10,
    /// Realm physical address space.
    Realm = 11,
    /// Accessible from every architectural security state.
    AllAccess = 15,
}

impl GptGpi {
    /// Decode a 4-bit GPI nibble (unknown encodings fail closed to [`Self::NoAccess`]).
    #[must_use]
    pub const fn from_nibble(nibble: u8) -> Self {
        match nibble & 0xf {
            8 => Self::Secure,
            9 => Self::NonSecure,
            10 => Self::Root,
            11 => Self::Realm,
            15 => Self::AllAccess,
            _ => Self::NoAccess,
        }
    }
}

/// ARMv9 RME Granule Protection Table (`GPT`) checker with override map and L0/L1 RAM walk.
///
/// L0 uses a 1 GiB (`L0GPTSZ = 30`) block/table entry layout: `desc[3:0] == 0b0001` encodes a
/// contiguous 1 GiB block whose GPI is in `desc[7:4]`; `desc[3:0] == 0b0011` points (`[51:12]`)
/// to an L1 table packing 16 four-bit GPI nibbles per 64-bit little-endian word.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RmeGpt {
    granule_shift: u8,
    enabled: bool,
    l0_base: u64,
    overrides: BTreeMap<u64, GptGpi>,
}

impl Default for RmeGpt {
    fn default() -> Self {
        Self::new(12)
    }
}

impl RmeGpt {
    /// Construct a disabled GPT using `granule_shift` (`12`, `14`, or `16`; others default to `12`).
    #[must_use]
    pub fn new(granule_shift: u8) -> Self {
        let shift = match granule_shift {
            14 => 14,
            16 => 16,
            _ => 12,
        };
        Self {
            granule_shift: shift,
            enabled: false,
            l0_base: 0,
            overrides: BTreeMap::new(),
        }
    }

    /// Enable or disable GPT enforcement (disabled returns [`GptGpi::AllAccess`]).
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Return whether GPT enforcement is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Return the configured granule shift (`12`, `14`, or `16`).
    #[must_use]
    pub const fn granule_shift(&self) -> u8 {
        self.granule_shift
    }

    /// Set the guest-RAM L0 GPT base physical address (`0` disables table walking).
    pub fn set_l0_base(&mut self, l0_base: u64) {
        self.l0_base = l0_base & 0x000f_ffff_ffff_f000;
    }

    /// Return the configured L0 GPT base address.
    #[must_use]
    pub const fn l0_base(&self) -> u64 {
        self.l0_base
    }

    /// Assign an explicit [`GptGpi`] override for the granule containing `pa`.
    pub fn set_granule(&mut self, pa: u64, gpi: GptGpi) {
        let mask = !((1u64 << self.granule_shift) - 1);
        let _prev = self.overrides.insert(pa & mask, gpi);
    }

    /// Assign `gpi` to every granule overlapping `[start, start + size)` (bounded to 1 Mi entries).
    pub fn set_range(&mut self, start: u64, size: u64, gpi: GptGpi) {
        if size == 0 {
            return;
        }
        let granule = 1u64 << self.granule_shift;
        let mask = !(granule - 1);
        let mut cur = start & mask;
        let end = start.saturating_add(size);
        let mut inserted = 0usize;
        while cur < end && inserted < MAX_GPT_OVERRIDE_GRANULES {
            let _prev = self.overrides.insert(cur, gpi);
            inserted += 1;
            match cur.checked_add(granule) {
                Some(next) => cur = next,
                None => break,
            }
        }
    }

    /// Resolve the [`GptGpi`] covering physical address `pa`.
    ///
    /// Returns [`GptGpi::AllAccess`] when disabled, checks explicit overrides, then walks L0/L1
    /// if `l0_base != 0` and `mem` is provided; otherwise fails closed to [`GptGpi::NoAccess`].
    pub fn lookup_gpi(&self, pa: u64, mem: Option<&mut dyn PhysMem>) -> Result<GptGpi, String> {
        if !self.enabled {
            return Ok(GptGpi::AllAccess);
        }
        let mask = !((1u64 << self.granule_shift) - 1);
        if let Some(&gpi) = self.overrides.get(&(pa & mask)) {
            return Ok(gpi);
        }
        if self.l0_base != 0
            && let Some(phys) = mem
        {
            if (pa >> 40) != 0 {
                return Ok(GptGpi::NoAccess);
            }
            let l0_idx = (pa >> 30) & 0x3ff;
            let l0_pa = self
                .l0_base
                .checked_add(l0_idx * 8)
                .ok_or_else(|| "RME GPT L0 address overflow".to_string())?;
            let l0_desc = phys.read_u64_le(l0_pa)?;
            return match l0_desc & 0xf {
                0b0001 => Ok(GptGpi::from_nibble(((l0_desc >> 4) & 0xf) as u8)),
                0b0011 => {
                    let l1_base = l0_desc & 0x000f_ffff_ffff_f000;
                    let granule_idx = (pa & ((1u64 << 30) - 1)) >> self.granule_shift;
                    let word_idx = granule_idx / 16;
                    let nibble_shift = ((granule_idx % 16) * 4) as u32;
                    let l1_pa = l1_base
                        .checked_add(word_idx * 8)
                        .ok_or_else(|| "RME GPT L1 address overflow".to_string())?;
                    let word = phys.read_u64_le(l1_pa)?;
                    Ok(GptGpi::from_nibble(((word >> nibble_shift) & 0xf) as u8))
                }
                _ => Ok(GptGpi::NoAccess),
            };
        }
        Ok(GptGpi::NoAccess)
    }

    /// Check whether `caller` may access `pa` (with optional instruction-fetch `SCR_EL3.SIF` check).
    pub fn check_pa(
        &self,
        pa: u64,
        caller: SecurityState,
        is_exec: bool,
        scr_sif: bool,
        mem: Option<&mut dyn PhysMem>,
    ) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        let gpi = self.lookup_gpi(pa, mem)?;
        let allowed = match gpi {
            GptGpi::NoAccess => false,
            GptGpi::AllAccess => true,
            GptGpi::NonSecure => match caller {
                SecurityState::NonSecure | SecurityState::Root | SecurityState::Realm => true,
                SecurityState::Secure => !(is_exec && scr_sif),
                SecurityState::TrustDomain(_) => false,
            },
            GptGpi::Secure => matches!(caller, SecurityState::Secure | SecurityState::Root),
            GptGpi::Realm => matches!(caller, SecurityState::Realm | SecurityState::Root),
            GptGpi::Root => matches!(caller, SecurityState::Root),
        };
        if allowed {
            Ok(())
        } else {
            Err(format!(
                "RME GPT denied {caller} {} at {pa:#x} (GPI={gpi:?})",
                if is_exec { "exec" } else { "access" }
            ))
        }
    }

    /// Convenience wrapper checking `pa` against the active security state and `SCR_EL3.SIF` of `el3`.
    pub fn check_with_el3(
        &self,
        pa: u64,
        is_exec: bool,
        el3: &Aarch64El3,
        mem: Option<&mut dyn PhysMem>,
    ) -> Result<(), String> {
        self.check_pa(
            pa,
            el3.security,
            is_exec,
            el3.scr_el3.contains(ScrEl3::SIF),
            mem,
        )
    }

    /// Serialize complete GPT state.
    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|err| err.to_string())
    }

    /// Restore complete GPT state, validating granule shift and rejecting trailing bytes.
    pub fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| err.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in RmeGpt snapshot".to_string());
        }
        if !matches!(decoded.granule_shift, 12 | 14 | 16) {
            return Err(format!(
                "invalid RmeGpt granule_shift {}",
                decoded.granule_shift
            ));
        }
        if decoded.overrides.len() > MAX_GPT_OVERRIDE_GRANULES {
            return Err("RmeGpt override map exceeds maximum bound".to_string());
        }
        *self = decoded;
        Ok(())
    }
}

struct StagedPhysWrite {
    paddr: u64,
    data: Vec<u8>,
}

/// [`PhysMem`] adapter enforcing an optional [`RmeGpt`], [`SharedFabricFirewall`], and
/// cross-world [`WorldTaintTracker`] recording before forwarding reads/writes to `inner`.
pub struct FirewalledPhysMem<'a> {
    inner: &'a mut dyn PhysMem,
    firewall: Option<&'a SharedFabricFirewall>,
    secondary_firewall: Option<&'a SharedFabricFirewall>,
    gpt: Option<&'a RmeGpt>,
    initiator: InitiatorId,
    security: SecurityState,
    priv_level: u8,
    stream_id: Option<u32>,
    vmid: Option<u16>,
    target_security: SecurityState,
    taint: Option<Arc<Mutex<WorldTaintTracker>>>,
    staged: Option<Vec<StagedPhysWrite>>,
}

impl fmt::Debug for FirewalledPhysMem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FirewalledPhysMem")
            .field("has_firewall", &self.firewall.is_some())
            .field("has_gpt", &self.gpt.is_some())
            .field("initiator", &self.initiator)
            .field("security", &self.security)
            .field("priv_level", &self.priv_level)
            .field("stream_id", &self.stream_id)
            .field("vmid", &self.vmid)
            .field("target_security", &self.target_security)
            .field("has_taint", &self.taint.is_some())
            .finish()
    }
}

impl<'a> FirewalledPhysMem<'a> {
    /// Wrap `inner` for transactions originating from `(initiator, security, priv_level)`.
    #[must_use]
    pub fn new(
        inner: &'a mut dyn PhysMem,
        initiator: InitiatorId,
        security: SecurityState,
        priv_level: u8,
    ) -> Self {
        let stream_id = match initiator {
            InitiatorId::Dma { stream_id, .. } => Some(stream_id),
            _ => None,
        };
        Self {
            inner,
            firewall: None,
            secondary_firewall: None,
            gpt: None,
            initiator,
            security,
            priv_level,
            stream_id,
            vmid: None,
            target_security: security,
            taint: None,
            staged: None,
        }
    }

    /// Buffer subsequent validated writes until [`Self::commit`] so multi-page DMA writes
    /// remain atomic if a later span is rejected by GPT, firewall, or taint policy.
    pub fn enable_staging(&mut self) {
        if self.staged.is_none() {
            self.staged = Some(Vec::new());
        }
    }

    /// Flush all buffered staged writes to `inner` in FIFO order.
    pub fn commit(&mut self) -> Result<(), String> {
        if let Some(ref mut staged) = self.staged {
            for w in staged.drain(..) {
                self.inner.write_phys(w.paddr, &w.data)?;
            }
        }
        Ok(())
    }

    /// Attach (or clear) a [`SharedFabricFirewall`] evaluated atomically prior to every access.
    #[must_use]
    pub fn with_firewall(mut self, firewall: impl Into<Option<&'a SharedFabricFirewall>>) -> Self {
        self.firewall = firewall.into();
        self
    }

    /// Attach (or clear) an additional [`SharedFabricFirewall`] (e.g. machine-wide fabric policy)
    /// enforced alongside the primary firewall.
    #[must_use]
    pub fn with_secondary_firewall(
        mut self,
        firewall: impl Into<Option<&'a SharedFabricFirewall>>,
    ) -> Self {
        self.secondary_firewall = firewall.into();
        self
    }

    /// Attach (or clear) an [`RmeGpt`] checked across every granule touched by an access.
    #[must_use]
    pub fn with_gpt(mut self, gpt: impl Into<Option<&'a RmeGpt>>) -> Self {
        self.gpt = gpt.into();
        self
    }

    /// Override the IOMMU `stream_id` carried in generated [`BusTxn`] checks.
    #[must_use]
    pub fn with_stream_id(mut self, stream_id: impl Into<Option<u32>>) -> Self {
        self.stream_id = stream_id.into();
        self
    }

    /// Attach (or clear) a Stage-2 `vmid` carried in generated [`BusTxn`] checks.
    #[must_use]
    pub fn with_vmid(mut self, vmid: impl Into<Option<u16>>) -> Self {
        self.vmid = vmid.into();
        self
    }

    /// Set the security state of the target memory (for cross-world taint crossing events).
    #[must_use]
    pub const fn with_target_security(mut self, security: SecurityState) -> Self {
        self.target_security = security;
        self
    }

    /// Attach (or clear) a [`WorldTaintTracker`] that records cross-world `DmaStream` crossings.
    #[must_use]
    pub fn with_taint(mut self, taint: impl Into<Option<Arc<Mutex<WorldTaintTracker>>>>) -> Self {
        self.taint = taint.into();
        self
    }

    fn check_access(&mut self, paddr: u64, len: u64, is_write: bool) -> Result<(), String> {
        let end = paddr
            .checked_add(len)
            .ok_or_else(|| format!("physical access overflow at {paddr:#x}+{len:#x}"))?;
        if let Some(gpt) = self.gpt
            && gpt.is_enabled()
        {
            let granule = 1u64 << gpt.granule_shift();
            let mut cur = paddr & !(granule - 1);
            while cur < end {
                gpt.check_pa(cur, self.security, false, false, Some(self.inner))?;
                match cur.checked_add(granule) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        }
        if self.firewall.is_some() || self.secondary_firewall.is_some() {
            let is_dma = matches!(self.initiator, InitiatorId::Dma { .. });
            let kind = match (is_dma, is_write) {
                (true, true) => AccessKind::DmaWrite,
                (true, false) => AccessKind::DmaRead,
                (false, true) => AccessKind::Write,
                (false, false) => AccessKind::Read,
            };
            let mut cur = paddr;
            let mut rem = len;
            while rem > 0 {
                let chunk = rem.min(u64::from(u32::MAX)) as u32;
                let txn = BusTxn {
                    addr: cur,
                    size: chunk,
                    kind,
                    initiator: self.initiator,
                    security: self.security,
                    priv_level: self.priv_level,
                    stream_id: self.stream_id,
                    vmid: self.vmid,
                    guarded_level: GuardedLevel::None,
                    initiator_pc: None,
                };
                if let Some(fw) = self.firewall {
                    fw.check(&txn)?;
                }
                if let Some(fw2) = self.secondary_firewall {
                    fw2.check(&txn)?;
                }
                cur = cur.saturating_add(u64::from(chunk));
                rem -= u64::from(chunk);
            }
        }
        if let Some(taint) = &self.taint
            && self.security != self.target_security
        {
            let (from_sec, to_sec) = if is_write {
                (self.security, self.target_security)
            } else {
                (self.target_security, self.security)
            };
            let kind = TaintBoundaryKind::DmaStream {
                stream_id: self.stream_id.unwrap_or(0),
                is_write,
            };
            let mut guard = match taint.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Err(ev) =
                guard.record_boundary_event(kind, from_sec, to_sec, paddr, paddr, len, 1)
            {
                return Err(format!(
                    "DMA taint policy denied {} -> {} at {paddr:#x}",
                    ev.from_security, ev.to_security
                ));
            }
        }
        Ok(())
    }
}

impl PhysMem for FirewalledPhysMem<'_> {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        self.check_access(paddr, buf.len() as u64, false)?;
        self.inner.read_phys(paddr, buf)
    }

    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        self.check_access(paddr, data.len() as u64, true)?;
        if let Some(ref mut staged) = self.staged {
            staged.push(StagedPhysWrite {
                paddr,
                data: data.to_vec(),
            });
            return Ok(());
        }
        self.inner.write_phys(paddr, data)
    }
}

/// [`PhysMem`] adapter routing DMA reads/writes through an optional [`SharedIommu`].
///
/// Fails closed when `iommu_required` is `true` and `iommu` is `None`.
pub struct IommuPhysMem<'a> {
    iommu: Option<&'a SharedIommu>,
    iommu_required: bool,
    stream_id: u32,
    security: SecurityState,
    inner: &'a mut dyn PhysMem,
}

impl fmt::Debug for IommuPhysMem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IommuPhysMem")
            .field("has_iommu", &self.iommu.is_some())
            .field("iommu_required", &self.iommu_required)
            .field("stream_id", &self.stream_id)
            .field("security", &self.security)
            .finish()
    }
}

impl<'a> IommuPhysMem<'a> {
    /// Wrap `inner` with optional `iommu` translation for `(stream_id, security)`.
    #[must_use]
    pub fn new(
        iommu: Option<&'a SharedIommu>,
        iommu_required: bool,
        stream_id: u32,
        security: SecurityState,
        inner: &'a mut dyn PhysMem,
    ) -> Self {
        Self {
            iommu,
            iommu_required,
            stream_id,
            security,
            inner,
        }
    }
}

impl PhysMem for IommuPhysMem<'_> {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        match self.iommu {
            Some(io) => io
                .dma_read(self.stream_id, paddr, self.security, self.inner, buf)
                .map_err(|err| err.to_string()),
            None if self.iommu_required => Err(format!(
                "DMA read rejected at {paddr:#x}: IOMMU required for stream {}",
                self.stream_id
            )),
            None => self.inner.read_phys(paddr, buf),
        }
    }

    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String> {
        match self.iommu {
            Some(io) => io
                .dma_write(self.stream_id, paddr, self.security, self.inner, data)
                .map_err(|err| err.to_string()),
            None if self.iommu_required => Err(format!(
                "DMA write rejected at {paddr:#x}: IOMMU required for stream {}",
                self.stream_id
            )),
            None => self.inner.write_phys(paddr, data),
        }
    }
}

/// Optional IOMMU + fabric-firewall configuration attached to a virtio DMA endpoint.
#[derive(Clone, Debug, Default)]
pub struct VirtioDmaConfig {
    /// Optional IOMMU translating guest-provided descriptor addresses.
    pub iommu: Option<SharedIommu>,
    /// Optional post-IOMMU fabric firewall checking translated physical addresses.
    pub firewall: Option<SharedFabricFirewall>,
    /// Stream identifier attributed to DMA transactions from this device.
    pub stream_id: u32,
    /// Security state attributed to DMA transactions from this device.
    pub security: SecurityState,
    /// When `true`, reject all DMA if `iommu` is `None`.
    pub iommu_required: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct FirewallSlot {
    base: u64,
    size: u64,
    attr: u32,
}

impl FirewallSlot {
    const fn is_locked(self) -> bool {
        (self.attr & ATTR_LOCK) != 0
    }

    const fn is_enabled(self) -> bool {
        (self.attr & ATTR_ENABLE) != 0
    }

    fn to_rule(self, name: String, rule_id: u32) -> FirewallRule {
        let perms = AccessPerms::from_bits_truncate(((self.attr >> 1) & 0x7) as u8);
        let mut allowed_states = BTreeSet::new();
        let sec_mask = (self.attr >> 4) & 0xf;
        if (sec_mask & (1 << 0)) != 0 {
            let _ins = allowed_states.insert(SecurityState::NonSecure);
        }
        if (sec_mask & (1 << 1)) != 0 {
            let _ins = allowed_states.insert(SecurityState::Secure);
        }
        if (sec_mask & (1 << 2)) != 0 {
            let _ins = allowed_states.insert(SecurityState::Root);
        }
        if (sec_mask & (1 << 3)) != 0 {
            let _ins = allowed_states.insert(SecurityState::Realm);
        }
        let min_priv_level = ((self.attr >> 8) & 0x3) as u8;
        let max_priv_level = match ((self.attr >> 10) & 0x3) as u8 {
            3 => u8::MAX,
            other => other,
        };
        let action = if (self.attr & ATTR_DENY) != 0 {
            FirewallAction::Deny
        } else {
            FirewallAction::Allow
        };
        FirewallRule {
            name,
            start: self.base,
            size: self.size,
            allowed_states,
            allowed_initiators: BTreeSet::new(),
            perms,
            action,
            min_priv_level,
            max_priv_level,
            allowed_vmids: None,
            allowed_stream_ids: None,
            rule_id,
            locked: self.is_locked(),
            dma_only: false,
            ..FirewallRule::default()
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FirewallBankState {
    name: String,
    slots: Vec<FirewallSlot>,
    #[serde(default)]
    mmio_gate: IommuMmioGate,
}

#[derive(Clone, Debug)]
struct FirewallBank {
    state: FirewallBankState,
    rule_id_base: u32,
    firewall: SharedFabricFirewall,
}

impl FirewallBank {
    fn new(
        name: impl Into<String>,
        count: usize,
        rule_id_base: u32,
        firewall: SharedFabricFirewall,
    ) -> Self {
        Self {
            state: FirewallBankState {
                name: name.into(),
                slots: vec![FirewallSlot::default(); count.min(MAX_FIREWALL_SLOTS)],
                mmio_gate: IommuMmioGate::default(),
            },
            rule_id_base,
            firewall,
        }
    }

    fn rule_id(&self, idx: usize) -> u32 {
        self.rule_id_base.wrapping_add(idx as u32)
    }

    fn read(&self, offset: u64, buf: &mut [u8]) {
        let val: u64 = match offset {
            0x0000 => self.state.slots.len() as u64,
            0x0100..=0x0fff => {
                let rel = offset - 0x0100;
                let idx = (rel / 0x20) as usize;
                let field = rel % 0x20;
                match self.state.slots.get(idx) {
                    Some(slot) => match field {
                        0x00 => slot.base & 0xffff_ffff,
                        0x04 => slot.base >> 32,
                        0x08 => slot.size & 0xffff_ffff,
                        0x0c => slot.size >> 32,
                        0x10 => u64::from(slot.attr),
                        _ => 0,
                    },
                    None => 0,
                }
            }
            _ => 0,
        };
        write_le_u64(val, buf);
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.state
            .mmio_gate
            .check_write(txn, txn.addr, false, &self.state.name)?;
        if !(0x0100..=0x0fff).contains(&offset) {
            return Ok(());
        }
        let rel = offset - 0x0100;
        let idx = (rel / 0x20) as usize;
        let field = rel % 0x20;
        let Some(&cur) = self.state.slots.get(idx) else {
            return Ok(());
        };
        if cur.is_locked() {
            return Err(BusError::TrustViolation {
                addr: txn.addr,
                reason: format!("{} slot {idx} is sticky-locked", self.state.name),
            });
        }
        let val = read_le_u32(data);
        let mut next = cur;
        match field {
            0x00 => next.base = (next.base & 0xffff_ffff_0000_0000) | u64::from(val),
            0x04 => next.base = (next.base & 0xffff_ffff) | (u64::from(val) << 32),
            0x08 => next.size = (next.size & 0xffff_ffff_0000_0000) | u64::from(val),
            0x0c => next.size = (next.size & 0xffff_ffff) | (u64::from(val) << 32),
            0x10 => next.attr = val,
            _ => return Ok(()),
        }
        let rid = self.rule_id(idx);
        let rule_name = format!("{}:slot{idx}", self.state.name);
        if next.is_enabled() {
            let rule = next.to_rule(rule_name, rid);
            self.firewall
                .upsert_rule(rule)
                .map_err(|reason| BusError::TrustViolation {
                    addr: txn.addr,
                    reason,
                })?;
        } else if cur.is_enabled() {
            let _removed =
                self.firewall
                    .remove_rule(rid)
                    .map_err(|reason| BusError::TrustViolation {
                        addr: txn.addr,
                        reason,
                    })?;
        }
        self.state.slots[idx] = next;
        Ok(())
    }

    fn reset(&mut self) {
        for idx in 0..self.state.slots.len() {
            self.firewall.force_remove_rule(self.rule_id(idx));
        }
        self.state.slots.fill(FirewallSlot::default());
        self.state.mmio_gate = IommuMmioGate::default();
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(&self.state).map_err(|err| BusError::DeviceFault {
            component: self.state.name.clone(),
            msg: err.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (FirewallBankState, &[u8]) = postcard::take_from_bytes(data)
            .map_err(|err| BusError::SnapshotCorrupt {
                component: self.state.name.clone(),
                msg: err.to_string(),
            })?;
        if !trailing.is_empty() {
            return Err(BusError::SnapshotCorrupt {
                component: self.state.name.clone(),
                msg: "trailing bytes in firewall peripheral snapshot".to_string(),
            });
        }
        if decoded.slots.len() > MAX_FIREWALL_SLOTS {
            return Err(BusError::SnapshotCorrupt {
                component: self.state.name.clone(),
                msg: format!(
                    "firewall slot count {} exceeds {MAX_FIREWALL_SLOTS}",
                    decoded.slots.len()
                ),
            });
        }
        let prev_slots = self.state.slots.len();
        self.state = decoded;
        // Preserve the shared `Arc<Mutex<BusFirewall>>` handle and atomically reconcile all slots
        // (including locked slots) using `force_upsert_rule` / `force_remove_rule`.
        for idx in 0..self.state.slots.len() {
            let slot = self.state.slots[idx];
            let rid = self.rule_id(idx);
            if slot.is_enabled() {
                let rule = slot.to_rule(format!("{}:slot{idx}", self.state.name), rid);
                self.firewall.force_upsert_rule(rule);
            } else {
                self.firewall.force_remove_rule(rid);
            }
        }
        for idx in self.state.slots.len()..prev_slots {
            self.firewall.force_remove_rule(self.rule_id(idx));
        }
        Ok(())
    }
}

/// Memory-mapped region-firewall peripheral (`0x1000` aperture) backed by [`SharedFabricFirewall`].
///
/// Each slot `idx` maps at `0x100 + idx * 0x20`: `+0x00 base_lo`, `+0x04 base_hi`,
/// `+0x08 size_lo`, `+0x0c size_hi`, `+0x10 attr` (`bit 0 = enable`, `bits 1..=3 = RWX`,
/// `bits 4..=7 = NS/S/Root/Realm`, `bits 8..=9 = min_priv`, `bits 10..=11 = max_priv` where `3`
/// maps to `u8::MAX`, `bit 12 = deny`, `bit 31 = sticky lock`).
#[derive(Clone, Debug)]
pub struct RegionFirewallPeriph {
    bank: FirewallBank,
}

impl RegionFirewallPeriph {
    /// Construct a region-firewall peripheral with `num_regions` slots (capped at 120) and a
    /// unique monotonic `rule_id_base` so instances sharing one [`SharedFabricFirewall`] do not
    /// collide.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        num_regions: usize,
        firewall: SharedFabricFirewall,
    ) -> Self {
        let base = alloc_rule_id_base(
            &NEXT_REGION_RULE_ID_BASE,
            REGION_RULE_ID_BASE,
            REGION_RULE_ID_LIMIT,
        );
        Self::with_rule_id_base(name, num_regions, firewall, base)
    }

    /// Construct a region-firewall peripheral with an explicit `rule_id_base` (clamped to
    /// `1..=u32::MAX - 120`) for deterministic serialization and restore.
    #[must_use]
    pub fn with_rule_id_base(
        name: impl Into<String>,
        num_regions: usize,
        firewall: SharedFabricFirewall,
        rule_id_base: u32,
    ) -> Self {
        Self {
            bank: FirewallBank::new(
                name,
                num_regions,
                rule_id_base.clamp(1, MAX_RULE_ID_BASE),
                firewall,
            ),
        }
    }

    /// Return the base `rule_id` assigned to slot `0` of this peripheral.
    #[must_use]
    pub const fn rule_id_base(&self) -> u32 {
        self.bank.rule_id_base
    }

    /// Configure the MMIO write-privilege gate.
    pub fn set_mmio_gate(&mut self, gate: IommuMmioGate) {
        self.bank.state.mmio_gate = gate;
    }

    /// Return the active MMIO write-privilege gate.
    #[must_use]
    pub const fn mmio_gate(&self) -> IommuMmioGate {
        self.bank.state.mmio_gate
    }

    /// Borrow the backing [`SharedFabricFirewall`].
    #[must_use]
    pub const fn firewall(&self) -> &SharedFabricFirewall {
        &self.bank.firewall
    }
}

impl Peripheral for RegionFirewallPeriph {
    fn name(&self) -> &str {
        &self.bank.state.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        FIREWALL_PERIPH_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        self.bank.read(offset, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.bank.write(offset, txn, data)
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.bank.reset();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        self.bank.snapshot()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        self.bank.restore(data)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Memory-mapped register-aperture firewall peripheral (`0x1000` aperture) backed by
/// [`SharedFabricFirewall`], assigning a unique monotonic `rule_id_base` per instance (starting at
/// `0x2000_0000`, stride `0x100`) and sticky-lock semantics.
#[derive(Clone, Debug)]
pub struct RegisterFirewallPeriph {
    bank: FirewallBank,
}

impl RegisterFirewallPeriph {
    /// Construct a register-firewall peripheral with `num_slots` slots (capped at 120) and a
    /// unique monotonic `rule_id_base` so instances sharing one [`SharedFabricFirewall`] do not
    /// collide.
    #[must_use]
    pub fn new(name: impl Into<String>, num_slots: usize, firewall: SharedFabricFirewall) -> Self {
        let base = alloc_rule_id_base(
            &NEXT_REGISTER_RULE_ID_BASE,
            REGISTER_RULE_ID_BASE,
            REGISTER_RULE_ID_LIMIT,
        );
        Self::with_rule_id_base(name, num_slots, firewall, base)
    }

    /// Construct a register-firewall peripheral with an explicit `rule_id_base` (clamped to
    /// `1..=u32::MAX - 120`) for deterministic serialization and restore.
    #[must_use]
    pub fn with_rule_id_base(
        name: impl Into<String>,
        num_slots: usize,
        firewall: SharedFabricFirewall,
        rule_id_base: u32,
    ) -> Self {
        Self {
            bank: FirewallBank::new(
                name,
                num_slots,
                rule_id_base.clamp(1, MAX_RULE_ID_BASE),
                firewall,
            ),
        }
    }

    /// Return the base `rule_id` assigned to slot `0` of this peripheral.
    #[must_use]
    pub const fn rule_id_base(&self) -> u32 {
        self.bank.rule_id_base
    }

    /// Configure the MMIO write-privilege gate.
    pub fn set_mmio_gate(&mut self, gate: IommuMmioGate) {
        self.bank.state.mmio_gate = gate;
    }

    /// Return the active MMIO write-privilege gate.
    #[must_use]
    pub const fn mmio_gate(&self) -> IommuMmioGate {
        self.bank.state.mmio_gate
    }

    /// Borrow the backing [`SharedFabricFirewall`].
    #[must_use]
    pub const fn firewall(&self) -> &SharedFabricFirewall {
        &self.bank.firewall
    }
}

impl Peripheral for RegisterFirewallPeriph {
    fn name(&self) -> &str {
        &self.bank.state.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn size(&self) -> u64 {
        FIREWALL_PERIPH_MMIO_SIZE
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        self.bank.read(offset, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.bank.write(offset, txn, data)
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.bank.reset();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        self.bank.snapshot()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        self.bank.restore(data)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
