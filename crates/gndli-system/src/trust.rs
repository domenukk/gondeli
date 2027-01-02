//! Security states, bus transaction metadata, and deterministic SoC bus firewall.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};

use bitflags::bitflags;
use serde::{Deserialize, Serialize};

use crate::mmu::GuardedLevel;
use crate::time::ChipId;

/// Default maximum number of firewall audit records retained before FIFO eviction.
pub const DEFAULT_MAX_AUDIT_ENTRIES: usize = 4_096;

/// Architectural security domain attached to every memory, MMIO, and DMA transaction.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SecurityState {
    /// Normal / unprivileged Non-Secure world.
    #[default]
    NonSecure,
    /// Trusted Execution Environment / Secure world (TrustZone, SMM).
    Secure,
    /// Highest-privilege Root world (ARMv9 RME EL3).
    Root,
    /// Confidential-compute Realm world (ARMv9 RME).
    Realm,
    /// Custom SoC-defined trust domain identifier.
    TrustDomain(u16),
}

impl fmt::Display for SecurityState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonSecure => f.write_str("NS"),
            Self::Secure => f.write_str("S"),
            Self::Root => f.write_str("Root"),
            Self::Realm => f.write_str("Realm"),
            Self::TrustDomain(id) => write!(f, "TD({id})"),
        }
    }
}

/// Identity of the bus master originating a [`BusTxn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InitiatorId {
    /// CPU core belonging to `ChipId`.
    Cpu(ChipId),
    /// DMA engine attached to `chip` with IOMMU `stream_id`.
    Dma {
        /// Owning chip identifier.
        chip: ChipId,
        /// Stream identifier used for IOMMU/firewall matching.
        stream_id: u32,
    },
    /// External debugger or host probe.
    Debug,
    /// Custom initiator identifier.
    Custom(u32),
}

impl fmt::Display for InitiatorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu(chip) => write!(f, "cpu({chip})"),
            Self::Dma { chip, stream_id } => write!(f, "dma({chip},sid={stream_id})"),
            Self::Debug => f.write_str("debug"),
            Self::Custom(id) => write!(f, "custom({id})"),
        }
    }
}

/// Direction and initiator category of a bus transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AccessKind {
    /// CPU data read.
    Read,
    /// CPU data write.
    Write,
    /// CPU instruction fetch.
    Exec,
    /// DMA read from memory/peripheral.
    DmaRead,
    /// DMA write to memory/peripheral.
    DmaWrite,
}

impl AccessKind {
    /// Return `true` for write transactions (CPU or DMA).
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(self, Self::Write | Self::DmaWrite)
    }

    /// Return `true` for read transactions (CPU or DMA).
    #[must_use]
    pub const fn is_read(self) -> bool {
        matches!(self, Self::Read | Self::DmaRead)
    }

    /// Return `true` for instruction fetches.
    #[must_use]
    pub const fn is_exec(self) -> bool {
        matches!(self, Self::Exec)
    }

    /// Return `true` for DMA transactions.
    #[must_use]
    pub const fn is_dma(self) -> bool {
        matches!(self, Self::DmaRead | Self::DmaWrite)
    }
}

bitflags! {
    /// Permission mask allowed or matched by a [`FirewallRule`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct AccessPerms: u8 {
        /// Allow CPU and DMA reads.
        const READ = 1 << 0;
        /// Allow CPU and DMA writes.
        const WRITE = 1 << 1;
        /// Allow instruction fetches.
        const EXEC = 1 << 2;
        /// Allow read and write.
        const RW = Self::READ.bits() | Self::WRITE.bits();
        /// Allow read and execute.
        const RX = Self::READ.bits() | Self::EXEC.bits();
        /// Allow read, write, and execute.
        const RWX = Self::READ.bits() | Self::WRITE.bits() | Self::EXEC.bits();
    }
}

impl AccessPerms {
    /// Return `true` if `self` permits `kind`.
    #[must_use]
    pub const fn allows(self, kind: AccessKind) -> bool {
        match kind {
            AccessKind::Read | AccessKind::DmaRead => self.contains(Self::READ),
            AccessKind::Write | AccessKind::DmaWrite => self.contains(Self::WRITE),
            AccessKind::Exec => self.contains(Self::EXEC),
        }
    }
}

/// Complete metadata carried by every routed bus, MMIO, or DMA transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BusTxn {
    /// Physical start address.
    pub addr: u64,
    /// Transaction width in bytes.
    pub size: u32,
    /// Read/write/exec/DMA access category.
    pub kind: AccessKind,
    /// Originating bus master identity.
    pub initiator: InitiatorId,
    /// Active security state of the initiator.
    pub security: SecurityState,
    /// Architectural privilege level (`0` = user/EL0/CPL3, `1` = supervisor/EL1, `2` = EL2, `3` = EL3/M).
    pub priv_level: u8,
    /// Optional IOMMU stream identifier for DMA transactions.
    pub stream_id: Option<u32>,
    /// Optional Stage-2 virtual machine identifier (`VMID`).
    #[serde(default)]
    pub vmid: Option<u16>,
    /// Active guarded execution level (kept distinct from architectural `priv_level` so guarded
    /// modes never alias `EL2`/`EL3`).
    #[serde(default)]
    pub guarded_level: GuardedLevel,
    /// Optional initiating CPU program counter (`PC`) for PC-scoped firewall (PC-MPU) checks.
    #[serde(default)]
    pub initiator_pc: Option<u64>,
}

impl BusTxn {
    /// Construct a CPU transaction for `chip`.
    #[must_use]
    pub const fn cpu(
        chip: ChipId,
        addr: u64,
        size: u32,
        kind: AccessKind,
        security: SecurityState,
        priv_level: u8,
    ) -> Self {
        Self {
            addr,
            size,
            kind,
            initiator: InitiatorId::Cpu(chip),
            security,
            priv_level,
            stream_id: None,
            vmid: None,
            guarded_level: GuardedLevel::None,
            initiator_pc: None,
        }
    }

    /// Construct a DMA transaction for `(chip, stream_id)`.
    #[must_use]
    pub const fn dma(
        chip: ChipId,
        stream_id: u32,
        addr: u64,
        size: u32,
        is_write: bool,
        security: SecurityState,
    ) -> Self {
        Self {
            addr,
            size,
            kind: if is_write {
                AccessKind::DmaWrite
            } else {
                AccessKind::DmaRead
            },
            initiator: InitiatorId::Dma { chip, stream_id },
            security,
            priv_level: 0,
            stream_id: Some(stream_id),
            vmid: None,
            guarded_level: GuardedLevel::None,
            initiator_pc: None,
        }
    }

    /// Attach a Stage-2 `vmid` to this transaction.
    #[must_use]
    pub const fn with_vmid(mut self, vmid: u16) -> Self {
        self.vmid = Some(vmid);
        self
    }

    /// Attach an IOMMU `stream_id` to this transaction.
    #[must_use]
    pub const fn with_stream_id(mut self, stream_id: u32) -> Self {
        self.stream_id = Some(stream_id);
        self
    }

    /// Attach an explicit [`GuardedLevel`] attribute to this transaction.
    #[must_use]
    pub const fn with_guarded_level(mut self, guarded_level: GuardedLevel) -> Self {
        self.guarded_level = guarded_level;
        self
    }

    /// Attach the initiating CPU program counter (`pc`) to this transaction.
    #[must_use]
    pub const fn with_initiator_pc(mut self, pc: u64) -> Self {
        self.initiator_pc = Some(pc);
        self
    }
}

/// Default action taken by [`BusFirewall`] when no rule matches a transaction's address range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FirewallPolicy {
    /// Deny any transaction not explicitly permitted by a matching rule.
    #[default]
    DefaultDeny,
    /// Allow any transaction not explicitly rejected by a matching rule.
    DefaultAllow,
}

/// Action taken when a [`FirewallRule`] matches a transaction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FirewallAction {
    /// Permit the transaction.
    #[default]
    Allow,
    /// Reject the transaction with a trust violation.
    Deny,
}

const fn default_max_priv_level() -> u8 {
    u8::MAX
}

/// Return `true` if `caller` security state dominates `required`.
///
/// `Root` dominates all states; equal states dominate; `Secure` and `Realm` dominate
/// `NonSecure`; all other pairs (including distinct `TrustDomain` values) fail closed.
#[must_use]
pub const fn security_dominates(caller: SecurityState, required: SecurityState) -> bool {
    match (caller, required) {
        (SecurityState::Root, _)
        | (SecurityState::NonSecure, SecurityState::NonSecure)
        | (SecurityState::Secure, SecurityState::Secure | SecurityState::NonSecure)
        | (SecurityState::Realm, SecurityState::Realm | SecurityState::NonSecure) => true,
        (SecurityState::TrustDomain(a), SecurityState::TrustDomain(b)) => a == b,
        _ => false,
    }
}

/// Single address-range policy rule evaluated by [`BusFirewall`].
///
/// An empty `allowed_states` set matches **any** [`SecurityState`]; an empty
/// `allowed_initiators` set matches **any** [`InitiatorId`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirewallRule {
    /// Human-readable rule identifier recorded in audit entries.
    pub name: String,
    /// Inclusive physical start address.
    pub start: u64,
    /// Region length in bytes (must not overflow `start + size`).
    pub size: u64,
    /// Security states permitted (or targeted, for `Deny`) by this rule. Empty = wildcard.
    pub allowed_states: BTreeSet<SecurityState>,
    /// Initiators permitted (or targeted, for `Deny`) by this rule. Empty = wildcard.
    pub allowed_initiators: BTreeSet<InitiatorId>,
    /// Operations matched by this rule.
    pub perms: AccessPerms,
    /// Whether matching transactions are allowed or denied.
    pub action: FirewallAction,
    /// Inclusive minimum privilege level matched by this rule.
    #[serde(default)]
    pub min_priv_level: u8,
    /// Inclusive maximum privilege level matched by this rule.
    #[serde(default = "default_max_priv_level")]
    pub max_priv_level: u8,
    /// Optional set of matched Stage-2 VMIDs (`None` or empty = wildcard).
    #[serde(default)]
    pub allowed_vmids: Option<BTreeSet<u16>>,
    /// Optional set of matched IOMMU stream identifiers (`None` or empty = wildcard).
    #[serde(default)]
    pub allowed_stream_ids: Option<BTreeSet<u32>>,
    /// Non-zero numeric rule identifier used for dynamic upsert/remove/lock (`0` = key by name).
    #[serde(default)]
    pub rule_id: u32,
    /// When `true`, the rule cannot be modified or removed via `upsert_rule`/`remove_rule`.
    #[serde(default)]
    pub locked: bool,
    /// When `true`, match only [`InitiatorId::Dma`] transactions (rejecting CPU transactions
    /// even if a synthetic `BusTxn::cpu` carries an explicit `stream_id`).
    #[serde(default)]
    pub dma_only: bool,
    /// Optional half-open `[start, end)` initiator PC range matched by this rule (`None` = wildcard).
    #[serde(default)]
    pub allowed_pc_range: Option<(u64, u64)>,
    /// Required byte alignment for `txn.addr` (`0` or `1` = wildcard; else `addr % min_align == 0`).
    #[serde(default)]
    pub min_align: u32,
    /// Bitmask of permitted transaction widths (`0` = wildcard; bit `n` matches `size == n + 1`,
    /// e.g. `1 << 3` permits 4-byte word accesses only).
    #[serde(default)]
    pub allowed_sizes_mask: u8,
}

impl Default for FirewallRule {
    fn default() -> Self {
        Self {
            name: String::new(),
            start: 0,
            size: 0,
            allowed_states: BTreeSet::new(),
            allowed_initiators: BTreeSet::new(),
            perms: AccessPerms::empty(),
            action: FirewallAction::Allow,
            min_priv_level: 0,
            max_priv_level: default_max_priv_level(),
            allowed_vmids: None,
            allowed_stream_ids: None,
            rule_id: 0,
            locked: false,
            dma_only: false,
            allowed_pc_range: None,
            min_align: 0,
            allowed_sizes_mask: 0,
        }
    }
}

impl FirewallRule {
    /// Construct a wildcard-principal rule over `[start, start + size)`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        start: u64,
        size: u64,
        perms: AccessPerms,
        action: FirewallAction,
    ) -> Self {
        Self {
            name: name.into(),
            start,
            size,
            perms,
            action,
            ..Self::default()
        }
    }

    /// Restrict this rule to transactions whose initiator PC falls in half-open `[start, end)`.
    #[must_use]
    pub const fn with_pc_range(mut self, start: u64, end: u64) -> Self {
        self.allowed_pc_range = Some((start, end));
        self
    }

    /// Restrict this rule to addresses aligned to `align` bytes (`0` or `1` = wildcard).
    #[must_use]
    pub const fn with_min_align(mut self, align: u32) -> Self {
        self.min_align = align;
        self
    }

    /// Restrict this rule to transaction byte sizes selected by `mask` (`0` = wildcard;
    /// bit `n` corresponds to `size == n + 1`).
    #[must_use]
    pub const fn with_allowed_sizes_mask(mut self, mask: u8) -> Self {
        self.allowed_sizes_mask = mask;
        self
    }

    /// Return `true` if `[addr, addr + size)` overlaps `[self.start, self.start + self.size)`.
    #[must_use]
    pub fn overlaps(&self, addr: u64, size: u32) -> bool {
        if self.size == 0 || size == 0 {
            return false;
        }
        let Some(rule_end) = self.start.checked_add(self.size) else {
            return false;
        };
        let Some(txn_end) = addr.checked_add(u64::from(size)) else {
            return true;
        };
        addr < rule_end && self.start < txn_end
    }

    /// Return `true` if `[addr, addr + size)` is completely contained within this rule.
    #[must_use]
    pub fn covers(&self, addr: u64, size: u32) -> bool {
        if self.size == 0 || size == 0 {
            return false;
        }
        let Some(rule_end) = self.start.checked_add(self.size) else {
            return false;
        };
        let Some(txn_end) = addr.checked_add(u64::from(size)) else {
            return false;
        };
        addr >= self.start && txn_end <= rule_end
    }
}

/// Structured denial detail returned by [`BusFirewall::check_ro`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirewallDeny {
    /// Index of the deciding rule in [`BusFirewall::rules`], if any.
    pub rule_index: Option<usize>,
    /// Name of the deciding rule, if any.
    pub rule_name: Option<String>,
    /// Human-readable denial explanation.
    pub reason: String,
}

/// Physical address span protected by at least one non-empty [`FirewallRule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FirewallRange {
    /// Inclusive physical start address.
    pub start: u64,
    /// Region length in bytes.
    pub size: u64,
}

/// Deterministic audit entry recorded by [`BusFirewall`] on evaluated transactions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirewallAuditRecord {
    /// Monotonic audit sequence number.
    pub seq: u64,
    /// Evaluated transaction metadata.
    pub txn: BusTxn,
    /// `true` if allowed, `false` if denied.
    pub allowed: bool,
    /// Name of the deciding rule, if any.
    pub rule_name: Option<String>,
    /// Human-readable decision explanation.
    pub reason: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexedRule {
    start: u64,
    end: u64,
    max_end: u64,
    idx: usize,
}

/// Deterministic SoC bus firewall supporting default-deny, default-allow, explicit-deny,
/// `O(log R + k)` augmented-interval overlap lookup, and bounded audit logging.
///
/// Evaluation rule:
/// 1. Any overlapping `Deny` rule whose state/initiator/perms match rejects immediately.
/// 2. Any covering `Allow` rule whose state/initiator/perms match permits.
/// 3. If an address overlaps one or more `Allow` rules for restricted domains (e.g., a
///    Secure-only peripheral under `DefaultAllow`), a non-matching caller is denied so
///    partial-overlap straddling cannot bypass a rule.
/// 4. Otherwise, fall back to [`FirewallPolicy`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BusFirewall {
    policy: FirewallPolicy,
    rules: Vec<FirewallRule>,
    audit_log: VecDeque<FirewallAuditRecord>,
    max_audit_entries: usize,
    log_allows: bool,
    next_seq: u64,
    #[serde(skip)]
    interval_index: Vec<IndexedRule>,
    #[serde(skip)]
    index_valid: bool,
}

impl PartialEq for BusFirewall {
    fn eq(&self, other: &Self) -> bool {
        self.policy == other.policy
            && self.rules == other.rules
            && self.audit_log == other.audit_log
            && self.max_audit_entries == other.max_audit_entries
            && self.log_allows == other.log_allows
            && self.next_seq == other.next_seq
    }
}

impl Eq for BusFirewall {}

impl Default for BusFirewall {
    fn default() -> Self {
        Self::new(FirewallPolicy::DefaultDeny)
    }
}

impl BusFirewall {
    /// Create a new firewall with `policy` (recording denied transactions by default).
    #[must_use]
    pub fn new(policy: FirewallPolicy) -> Self {
        Self {
            policy,
            rules: Vec::new(),
            audit_log: VecDeque::new(),
            max_audit_entries: DEFAULT_MAX_AUDIT_ENTRIES,
            log_allows: false,
            next_seq: 0,
            interval_index: Vec::new(),
            index_valid: true,
        }
    }

    fn rebuild_interval_index(&mut self) {
        self.interval_index.clear();
        self.interval_index.reserve(self.rules.len());
        for (idx, rule) in self.rules.iter().enumerate() {
            if rule.size == 0 {
                continue;
            }
            if let Some(end) = rule.start.checked_add(rule.size) {
                self.interval_index.push(IndexedRule {
                    start: rule.start,
                    end,
                    max_end: end,
                    idx,
                });
            }
        }
        self.interval_index
            .sort_unstable_by_key(|entry| (entry.start, entry.idx));
        let mut running_max = 0u64;
        for entry in &mut self.interval_index {
            running_max = running_max.max(entry.end);
            entry.max_end = running_max;
        }
        self.index_valid = true;
    }

    /// Return the default policy.
    #[must_use]
    pub const fn policy(&self) -> FirewallPolicy {
        self.policy
    }

    /// Configure whether permitted transactions are also appended to the audit log.
    pub fn set_log_allows(&mut self, enabled: bool) {
        self.log_allows = enabled;
    }

    /// Configure the maximum number of retained audit records (clamped to `>= 1`).
    pub fn set_max_audit_entries(&mut self, max: usize) {
        self.max_audit_entries = max.max(1);
        while self.audit_log.len() > self.max_audit_entries {
            let _evicted = self.audit_log.pop_front();
        }
    }

    /// Append a [`FirewallRule`].
    pub fn add_rule(&mut self, rule: FirewallRule) {
        self.rules.push(rule);
        self.rebuild_interval_index();
    }

    /// Insert or update a [`FirewallRule`].
    ///
    /// When `rule.rule_id != 0`, matching is performed by `rule_id`; otherwise by `name`.
    /// Returns `Err` without modifying state if the matched rule has `locked == true`.
    pub fn upsert_rule(&mut self, rule: FirewallRule) -> Result<(), String> {
        let pos = if rule.rule_id != 0 {
            self.rules.iter().position(|r| r.rule_id == rule.rule_id)
        } else {
            self.rules.iter().position(|r| r.name == rule.name)
        };
        if let Some(idx) = pos {
            if self.rules[idx].locked {
                return Err(format!(
                    "firewall rule `{}` (id={:#x}) is locked",
                    self.rules[idx].name, self.rules[idx].rule_id
                ));
            }
            self.rules[idx] = rule;
        } else {
            self.rules.push(rule);
        }
        self.rebuild_interval_index();
        Ok(())
    }

    /// Remove the first rule with matching non-zero `rule_id`.
    ///
    /// Returns `Err` if found and locked, `Ok(true)` if removed, or `Ok(false)` if absent.
    pub fn remove_rule(&mut self, rule_id: u32) -> Result<bool, String> {
        if rule_id == 0 {
            return Ok(false);
        }
        let Some(idx) = self.rules.iter().position(|r| r.rule_id == rule_id) else {
            return Ok(false);
        };
        if self.rules[idx].locked {
            return Err(format!(
                "firewall rule `{}` (id={rule_id:#x}) is locked",
                self.rules[idx].name
            ));
        }
        let _removed = self.rules.remove(idx);
        self.rebuild_interval_index();
        Ok(true)
    }

    /// Insert or update a [`FirewallRule`] during snapshot restore (ignores `locked`).
    pub(crate) fn force_upsert_rule(&mut self, rule: FirewallRule) {
        let pos = if rule.rule_id != 0 {
            self.rules.iter().position(|r| r.rule_id == rule.rule_id)
        } else {
            self.rules.iter().position(|r| r.name == rule.name)
        };
        if let Some(idx) = pos {
            self.rules[idx] = rule;
        } else {
            self.rules.push(rule);
        }
        self.rebuild_interval_index();
    }

    /// Remove a rule by non-zero `rule_id` during hardware peripheral reset (ignores `locked`).
    pub(crate) fn force_remove_rule(&mut self, rule_id: u32) {
        if rule_id != 0 {
            self.rules.retain(|r| r.rule_id != rule_id);
            self.rebuild_interval_index();
        }
    }

    /// Mark the first rule with matching non-zero `rule_id` as sticky-locked.
    pub fn lock_rule(&mut self, rule_id: u32) -> bool {
        if rule_id == 0 {
            return false;
        }
        if let Some(rule) = self.rules.iter_mut().find(|r| r.rule_id == rule_id) {
            rule.locked = true;
            true
        } else {
            false
        }
    }

    /// Return sorted [`FirewallRange`] entries for all rules with `size > 0`.
    #[must_use]
    pub fn protected_ranges(&self) -> Vec<FirewallRange> {
        let mut ranges: Vec<FirewallRange> = self
            .rules
            .iter()
            .filter(|r| r.size > 0)
            .map(|r| FirewallRange {
                start: r.start,
                size: r.size,
            })
            .collect();
        ranges.sort_unstable();
        ranges
    }

    /// Return sorted [`FirewallRange`] entries for non-DMA-only rules with `size > 0`.
    ///
    /// Used when arming CPU SoftMMU RAM watchpoints so `dma_only` rules (which never restrict
    /// CPU transactions) do not eagerly materialize sparse `SharedRamRegion` pages.
    #[must_use]
    pub fn cpu_protected_ranges(&self) -> Vec<FirewallRange> {
        let mut ranges: Vec<FirewallRange> = self
            .rules
            .iter()
            .filter(|r| r.size > 0 && !r.dma_only)
            .map(|r| FirewallRange {
                start: r.start,
                size: r.size,
            })
            .collect();
        ranges.sort_unstable();
        ranges
    }

    /// Borrow all configured rules in insertion order.
    #[must_use]
    pub fn rules(&self) -> &[FirewallRule] {
        &self.rules
    }

    /// Return `true` if any rule enforces an initiator-PC range, alignment, or size mask.
    #[must_use]
    pub fn has_pc_or_width_rules(&self) -> bool {
        self.rules
            .iter()
            .any(|r| r.allowed_pc_range.is_some() || r.min_align > 1 || r.allowed_sizes_mask != 0)
    }

    /// Borrow the recorded audit log in FIFO order.
    #[must_use]
    pub const fn audit_log(&self) -> &VecDeque<FirewallAuditRecord> {
        &self.audit_log
    }

    /// Clear recorded audit entries while keeping sequence numbers monotonic.
    pub fn clear_audit(&mut self) {
        self.audit_log.clear();
    }

    /// Remove all rules (including locked ones) and reset the audit log while preserving `policy`.
    pub fn reset(&mut self) {
        self.rules.clear();
        self.audit_log.clear();
        self.next_seq = 0;
        self.interval_index.clear();
        self.index_valid = true;
    }

    /// Serialize complete firewall state using canonical `postcard` encoding.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|err| err.to_string())
    }

    /// Restore complete firewall state, rejecting trailing bytes or zero audit capacity.
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        let (mut decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| err.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in BusFirewall snapshot".to_string());
        }
        if decoded.max_audit_entries == 0 {
            return Err("corrupt BusFirewall snapshot: max_audit_entries must be >= 1".to_string());
        }
        while decoded.audit_log.len() > decoded.max_audit_entries {
            let _evicted = decoded.audit_log.pop_front();
        }
        decoded.rebuild_interval_index();
        *self = decoded;
        Ok(())
    }

    /// Evaluate `txn` without recording an audit entry (zero allocations on `Ok`).
    ///
    /// Returns `Ok(Some(idx))` when matched by `self.rules()[idx]`, `Ok(None)` on
    /// default-allow fallback, or `Err(FirewallDeny)` on rejection.
    pub fn check_ro(&self, txn: &BusTxn) -> Result<Option<usize>, FirewallDeny> {
        let Some(txn_end) = txn.addr.checked_add(u64::from(txn.size)) else {
            return Err(FirewallDeny {
                rule_index: None,
                rule_name: None,
                reason: format!("invalid or overflowing range {:#x}+{}", txn.addr, txn.size),
            });
        };
        if txn.size == 0 {
            return Err(FirewallDeny {
                rule_index: None,
                rule_name: None,
                reason: format!("invalid or overflowing range {:#x}+{}", txn.addr, txn.size),
            });
        }
        if self.index_valid {
            return self.check_ro_indexed(txn, txn_end);
        }
        // Explicit deny takes strict precedence on any overlap.
        for (idx, rule) in self.rules.iter().enumerate() {
            if rule.action == FirewallAction::Deny
                && rule.overlaps(txn.addr, txn.size)
                && matches_principal(rule, txn)
                && rule.perms.allows(txn.kind)
            {
                return Err(FirewallDeny {
                    rule_index: Some(idx),
                    rule_name: Some(rule.name.clone()),
                    reason: format!("denied by rule `{}`", rule.name),
                });
            }
        }
        let mut overlapped_allow: Option<(usize, &FirewallRule)> = None;
        for (idx, rule) in self.rules.iter().enumerate() {
            if rule.action == FirewallAction::Allow && rule.overlaps(txn.addr, txn.size) {
                if rule.covers(txn.addr, txn.size)
                    && matches_principal(rule, txn)
                    && rule.perms.allows(txn.kind)
                {
                    return Ok(Some(idx));
                }
                if overlapped_allow.is_none() {
                    overlapped_allow = Some((idx, rule));
                }
            }
        }
        if let Some((idx, rule)) = overlapped_allow {
            return Err(FirewallDeny {
                rule_index: Some(idx),
                rule_name: Some(rule.name.clone()),
                reason: format!(
                    "access to protected region `{}` rejected for {} ({})",
                    rule.name, txn.initiator, txn.security
                ),
            });
        }
        match self.policy {
            FirewallPolicy::DefaultAllow => Ok(None),
            FirewallPolicy::DefaultDeny => Err(FirewallDeny {
                rule_index: None,
                rule_name: None,
                reason: format!(
                    "default-deny at {:#x}+{} for {} ({})",
                    txn.addr, txn.size, txn.initiator, txn.security
                ),
            }),
        }
    }

    fn check_ro_indexed(&self, txn: &BusTxn, txn_end: u64) -> Result<Option<usize>, FirewallDeny> {
        let upper = self
            .interval_index
            .partition_point(|entry| entry.start < txn_end);
        let mut best_deny: Option<usize> = None;
        let mut best_allow: Option<usize> = None;
        let mut best_overlap: Option<usize> = None;
        let mut pos = upper;
        while pos > 0 && self.interval_index[pos - 1].max_end > txn.addr {
            pos -= 1;
            let entry = self.interval_index[pos];
            if entry.end <= txn.addr {
                continue;
            }
            let idx = entry.idx;
            let rule = &self.rules[idx];
            if !rule.overlaps(txn.addr, txn.size) {
                continue;
            }
            match rule.action {
                FirewallAction::Deny => {
                    if best_deny.is_none_or(|cur| idx < cur)
                        && matches_principal(rule, txn)
                        && rule.perms.allows(txn.kind)
                    {
                        best_deny = Some(idx);
                    }
                }
                FirewallAction::Allow => {
                    if best_allow.is_none_or(|cur| idx < cur)
                        && rule.covers(txn.addr, txn.size)
                        && matches_principal(rule, txn)
                        && rule.perms.allows(txn.kind)
                    {
                        best_allow = Some(idx);
                    } else if best_overlap.is_none_or(|cur| idx < cur) {
                        best_overlap = Some(idx);
                    }
                }
            }
        }
        if let Some(idx) = best_deny {
            let rule = &self.rules[idx];
            return Err(FirewallDeny {
                rule_index: Some(idx),
                rule_name: Some(rule.name.clone()),
                reason: format!("denied by rule `{}`", rule.name),
            });
        }
        if let Some(idx) = best_allow {
            return Ok(Some(idx));
        }
        if let Some(idx) = best_overlap {
            let rule = &self.rules[idx];
            return Err(FirewallDeny {
                rule_index: Some(idx),
                rule_name: Some(rule.name.clone()),
                reason: format!(
                    "access to protected region `{}` rejected for {} ({})",
                    rule.name, txn.initiator, txn.security
                ),
            });
        }
        match self.policy {
            FirewallPolicy::DefaultAllow => Ok(None),
            FirewallPolicy::DefaultDeny => Err(FirewallDeny {
                rule_index: None,
                rule_name: None,
                reason: format!(
                    "default-deny at {:#x}+{} for {} ({})",
                    txn.addr, txn.size, txn.initiator, txn.security
                ),
            }),
        }
    }

    /// Return whether allowed transactions are appended to the audit log.
    #[must_use]
    pub const fn logs_allows(&self) -> bool {
        self.log_allows
    }

    /// Evaluate `txn`, appending a deterministic audit record on denial (or on all checks
    /// when `log_allows` is enabled).
    pub fn check(&mut self, txn: &BusTxn) -> Result<(), String> {
        match self.check_ro(txn) {
            Ok(rule_idx) => {
                if self.log_allows {
                    let rule_name =
                        rule_idx.and_then(|i| self.rules.get(i).map(|r| r.name.clone()));
                    self.record_audit(*txn, true, rule_name, "allowed".to_string());
                }
                Ok(())
            }
            Err(deny) => {
                let reason = deny.reason.clone();
                self.record_audit(*txn, false, deny.rule_name, deny.reason);
                Err(reason)
            }
        }
    }

    fn record_audit(
        &mut self,
        txn: BusTxn,
        allowed: bool,
        rule_name: Option<String>,
        reason: String,
    ) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        while self.audit_log.len() >= self.max_audit_entries {
            let _evicted = self.audit_log.pop_front();
        }
        self.audit_log.push_back(FirewallAuditRecord {
            seq,
            txn,
            allowed,
            rule_name,
            reason,
        });
    }
}

/// Shared handle to a live [`BusFirewall`] backed by `Arc<Mutex<BusFirewall>>`.
#[derive(Clone, Debug, Default)]
pub struct SharedFabricFirewall(Arc<Mutex<BusFirewall>>);

impl SharedFabricFirewall {
    /// Construct a new shared fabric firewall with `policy`.
    #[must_use]
    pub fn new(policy: FirewallPolicy) -> Self {
        Self::from_firewall(BusFirewall::new(policy))
    }

    /// Wrap an existing [`BusFirewall`] in a shared handle.
    #[must_use]
    pub fn from_firewall(firewall: BusFirewall) -> Self {
        Self(Arc::new(Mutex::new(firewall)))
    }

    /// Acquire the inner mutex, recovering cleanly if previously poisoned.
    pub fn lock(&self) -> MutexGuard<'_, BusFirewall> {
        match self.0.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Inspect the underlying [`BusFirewall`] under its mutex.
    pub fn with<R>(&self, f: impl FnOnce(&BusFirewall) -> R) -> R {
        f(&self.lock())
    }

    /// Mutate the underlying [`BusFirewall`] under its mutex.
    pub fn with_mut<R>(&self, f: impl FnOnce(&mut BusFirewall) -> R) -> R {
        f(&mut self.lock())
    }

    /// Evaluate `txn` and record audit entries according to firewall configuration.
    pub fn check(&self, txn: &BusTxn) -> Result<(), String> {
        self.lock().check(txn)
    }

    /// Evaluate `txn` without recording an audit entry.
    pub fn check_ro(&self, txn: &BusTxn) -> Result<Option<usize>, FirewallDeny> {
        self.lock().check_ro(txn)
    }

    /// Return whether allowed transactions are appended to the audit log.
    #[must_use]
    pub fn logs_allows(&self) -> bool {
        self.lock().logs_allows()
    }

    /// Append a [`FirewallRule`].
    pub fn add_rule(&self, rule: FirewallRule) {
        self.lock().add_rule(rule);
    }

    /// Insert or update a [`FirewallRule`], rejecting locked targets.
    pub fn upsert_rule(&self, rule: FirewallRule) -> Result<(), String> {
        self.lock().upsert_rule(rule)
    }

    /// Remove a rule by non-zero `rule_id`, rejecting locked targets.
    pub fn remove_rule(&self, rule_id: u32) -> Result<bool, String> {
        self.lock().remove_rule(rule_id)
    }

    /// Insert or update a [`FirewallRule`] during snapshot restore (ignores `locked`).
    pub(crate) fn force_upsert_rule(&self, rule: FirewallRule) {
        self.lock().force_upsert_rule(rule);
    }

    /// Remove a rule by non-zero `rule_id` during hardware peripheral reset.
    pub(crate) fn force_remove_rule(&self, rule_id: u32) {
        self.lock().force_remove_rule(rule_id);
    }

    /// Mark a rule sticky-locked by non-zero `rule_id`.
    pub fn lock_rule(&self, rule_id: u32) -> bool {
        self.lock().lock_rule(rule_id)
    }

    /// Return sorted non-empty protected ranges.
    #[must_use]
    pub fn protected_ranges(&self) -> Vec<FirewallRange> {
        self.lock().protected_ranges()
    }

    /// Return sorted non-empty protected ranges that apply to CPU transactions (`!dma_only`).
    #[must_use]
    pub fn cpu_protected_ranges(&self) -> Vec<FirewallRange> {
        self.lock().cpu_protected_ranges()
    }

    /// Return `true` if any rule enforces an initiator-PC range, alignment, or size mask.
    #[must_use]
    pub fn has_pc_or_width_rules(&self) -> bool {
        self.lock().has_pc_or_width_rules()
    }

    /// Serialize complete firewall state.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        self.lock().snapshot_bytes()
    }

    /// Restore complete firewall state in place (preserving shared handle identity).
    pub fn restore_bytes(&self, data: &[u8]) -> Result<(), String> {
        self.lock().restore_bytes(data)
    }

    /// Remove all rules (including locked ones) and reset the audit log while preserving `policy`.
    pub fn reset(&self) {
        self.lock().reset();
    }
}

fn matches_principal(rule: &FirewallRule, txn: &BusTxn) -> bool {
    let state_ok = rule.allowed_states.is_empty() || rule.allowed_states.contains(&txn.security);
    let init_ok =
        rule.allowed_initiators.is_empty() || rule.allowed_initiators.contains(&txn.initiator);
    let priv_ok = txn.priv_level >= rule.min_priv_level && txn.priv_level <= rule.max_priv_level;
    let vmid_ok = match &rule.allowed_vmids {
        Some(set) if !set.is_empty() => txn.vmid.is_some_and(|v| set.contains(&v)),
        _ => true,
    };
    let stream_ok = match &rule.allowed_stream_ids {
        Some(set) if !set.is_empty() => {
            let sid = txn.stream_id.or(match txn.initiator {
                InitiatorId::Dma { stream_id, .. } => Some(stream_id),
                _ => None,
            });
            sid.is_some_and(|s| set.contains(&s))
        }
        _ => true,
    };
    let dma_ok = !rule.dma_only || matches!(txn.initiator, InitiatorId::Dma { .. });
    let pc_ok = match rule.allowed_pc_range {
        Some((lo, hi)) => txn.initiator_pc.is_some_and(|pc| pc >= lo && pc < hi),
        None => true,
    };
    let align_ok = rule.min_align <= 1 || txn.addr.is_multiple_of(u64::from(rule.min_align));
    let size_ok = rule.allowed_sizes_mask == 0
        || ((1..=8).contains(&txn.size)
            && (rule.allowed_sizes_mask & (1u8 << (txn.size - 1))) != 0);
    state_ok && init_ok && priv_ok && vmid_ok && stream_ok && dma_ok && pc_ok && align_ok && size_ok
}
