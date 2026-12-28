//! Multi-binary System-on-Chip (SoC) topology and globally qualified target addresses.
//!
//! Strictly `#![no_std]` + `alloc` and deterministic (`BTreeMap` only). [`TargetId`] is validated
//! on both construction and deserialization, while [`SocTopology::validate`] enforces
//! cross-entity invariants on deserialized topologies.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::ProgramError;
use crate::id::{AddrRange, Address, AddressSpaceId, ArchId, DEFAULT_RAM_SPACE, Endianness};
use crate::memory::Perms;

/// Validated, path-safe identifier naming a target binary or processor image inside a
/// [`SocTopology`] (e.g., `"ap-bl31"`, `"modem"`, `"tee"`).
///
/// Rejects empty strings, `"."`, `".."`, ASCII control characters, whitespace, and separator
/// characters (`/`, `\`, `:`) so identifiers remain safe in shard paths and
/// [`GlobalTargetAddr`] formatting.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
#[serde(try_from = "String")]
pub struct TargetId(String);

impl TargetId {
    /// Construct and validate a [`TargetId`].
    pub fn new(raw: impl Into<String>) -> Result<Self, ProgramError> {
        let s = raw.into();
        if s.is_empty()
            || s == "."
            || s == ".."
            || s.len() > 128
            || s.bytes()
                .any(|b| !b.is_ascii_graphic() || matches!(b, b'/' | b'\\' | b':'))
        {
            return Err(ProgramError::InvalidTargetId(s));
        }
        Ok(Self(s))
    }

    /// Return the underlying target identifier string slice.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consume `self` and return the inner `String`.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl AsRef<str> for TargetId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for TargetId {
    type Error = ProgramError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<&str> for TargetId {
    type Error = ProgramError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl core::str::FromStr for TargetId {
    type Err = ProgramError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::new(value)
    }
}

impl fmt::Display for TargetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Address globally qualified across every binary image in a [`SocTopology`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GlobalTargetAddr {
    /// Owning target image or processor identifier.
    pub target: TargetId,
    /// Space-qualified address inside `target`.
    pub addr: Address,
}

impl GlobalTargetAddr {
    /// Construct a [`GlobalTargetAddr`] from a [`TargetId`] and qualified [`Address`].
    #[must_use]
    pub const fn new(target: TargetId, addr: Address) -> Self {
        Self { target, addr }
    }

    /// Construct a [`GlobalTargetAddr`] in [`DEFAULT_RAM_SPACE`] at `offset`.
    #[must_use]
    pub const fn from_offset(target: TargetId, offset: u64) -> Self {
        Self {
            target,
            addr: Address::new(DEFAULT_RAM_SPACE, offset),
        }
    }
}

impl fmt::Display for GlobalTargetAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.target, self.addr)
    }
}

/// Architectural role played by a [`SocTargetNode`] within an SoC topology.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SocTargetRole {
    /// Immutable primary boot ROM.
    BootRom,
    /// Secondary or application bootloader (e.g., BL2, U-Boot, UEFI).
    Bootloader,
    /// Operating-system kernel image.
    Kernel,
    /// Hypervisor (e.g., EL2).
    Hypervisor,
    /// Secure-world monitor (e.g., EL3 / ATF BL31).
    SecureMonitor,
    /// Trusted execution environment OS or trusted application.
    Tee,
    /// Baseband / cellular modem processor firmware.
    Modem,
    /// Digital signal processor firmware.
    Dsp,
    /// Auxiliary coprocessor or security enclave firmware.
    Coprocessor,
    /// Embedded microcontroller firmware.
    Microcontroller,
    /// Shared library / dynamically linked module.
    SharedLibrary,
    /// Userspace executable or daemon.
    Userspace,
    /// Peripheral controller firmware (e.g., Wi-Fi, Bluetooth, GPU, PMIC).
    PeripheralFirmware,
    /// Unclassified target role.
    #[default]
    Other,
}

/// Descriptor for a single binary or processor node in a [`SocTopology`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SocTargetNode {
    /// Unique target identifier.
    pub id: TargetId,
    /// Human-readable display label.
    pub label: String,
    /// Architectural role.
    #[serde(default)]
    pub role: SocTargetRole,
    /// Target instruction-set architecture.
    pub arch: ArchId,
    /// Default byte ordering.
    pub endian: Endianness,
    /// Effective base load offset.
    #[serde(default)]
    pub base_addr: u64,
    /// Optional entry-point offset.
    #[serde(default)]
    pub entry_point: Option<u64>,
    /// Optional BLAKE3 digest of the raw binary image.
    #[serde(default)]
    pub image_digest: Option<[u8; 32]>,
    /// Optional relative path hint for locating the target image inside a project.
    #[serde(default)]
    pub image_path: Option<String>,
    /// Default address space identifier (defaults to [`DEFAULT_RAM_SPACE`]).
    #[serde(default = "default_ram_space")]
    pub default_space: AddressSpaceId,
    /// Arbitrary deterministic key-value metadata.
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

const fn default_ram_space() -> AddressSpaceId {
    DEFAULT_RAM_SPACE
}

impl SocTargetNode {
    /// Construct a minimal [`SocTargetNode`] with default base `0` and [`DEFAULT_RAM_SPACE`].
    #[must_use]
    pub fn new(
        id: TargetId,
        label: impl Into<String>,
        role: SocTargetRole,
        arch: ArchId,
        endian: Endianness,
    ) -> Self {
        Self {
            id,
            label: label.into(),
            role,
            arch,
            endian,
            base_addr: 0,
            entry_point: None,
            image_digest: None,
            image_path: None,
            default_space: DEFAULT_RAM_SPACE,
            metadata: BTreeMap::new(),
        }
    }
}

/// Classification of an inter-target channel or trust boundary inside a [`SocTopology`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SocLinkKind {
    /// Shared RAM/SRAM carveout.
    SharedMemory,
    /// Hardware mailbox / doorbell channel.
    Mailbox,
    /// Software IPC / RPC transport.
    Ipc,
    /// Secure Monitor Call boundary (e.g., SMC).
    Smc,
    /// Hypervisor Call boundary (e.g., HVC).
    Hvc,
    /// Cross-target MMIO window or register aperture.
    MmioWindow,
    /// DMA-accessible memory channel.
    Dma,
    /// Interrupt signal routing (IRQ/FIQ/SPI/IPI).
    Interrupt,
    /// Sequential boot handoff (e.g., BL2 -> BL31 -> kernel).
    BootHandoff,
    /// Dynamic symbol import/export dependency.
    DynamicImport,
    /// Any other interconnect.
    #[default]
    Other,
}

/// Directed (or bidirectional) interconnect edge between two [`SocTargetNode`]s.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SocBusLink {
    /// Descriptive channel name.
    pub name: String,
    /// Source target identifier.
    pub from: TargetId,
    /// Destination target identifier.
    pub to: TargetId,
    /// Interconnect classification.
    pub kind: SocLinkKind,
    /// Optional address range on the source target.
    #[serde(default)]
    pub from_range: Option<AddrRange>,
    /// Optional address range on the destination target.
    #[serde(default)]
    pub to_range: Option<AddrRange>,
    /// `true` if communication/access flows in both directions.
    #[serde(default)]
    pub bidirectional: bool,
    /// Optional free-form note describing protocol/trust semantics.
    #[serde(default)]
    pub note: String,
}

/// Single target's view of a shared memory region in a [`SocTopology`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SocRegionMapping {
    /// Target that maps this region.
    pub target: TargetId,
    /// Local address range mapped by `target`.
    pub range: AddrRange,
    /// Access permissions granted to `target`.
    pub perms: Perms,
}

/// Named physical/shared memory region mapped by one or more targets.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SocSharedRegion {
    /// Unique region name.
    pub name: String,
    /// Total region size in bytes.
    pub size: u64,
    /// Per-target mappings into this region.
    pub mappings: Vec<SocRegionMapping>,
}

/// Deterministic description of a multi-binary SoC workspace (`soc_topology`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocTopology {
    /// Human-readable SoC or platform name.
    pub name: String,
    /// Registered target nodes keyed by [`TargetId`].
    #[serde(default)]
    pub targets: BTreeMap<TargetId, SocTargetNode>,
    /// Interconnect edges between registered targets.
    #[serde(default)]
    pub links: Vec<SocBusLink>,
    /// Named shared memory regions keyed by region name.
    #[serde(default)]
    pub shared_regions: BTreeMap<String, SocSharedRegion>,
}

impl SocTopology {
    /// Create an empty [`SocTopology`] with the given platform `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            targets: BTreeMap::new(),
            links: Vec::new(),
            shared_regions: BTreeMap::new(),
        }
    }

    /// Insert a target node, rejecting duplicate [`TargetId`]s.
    pub fn add_target(&mut self, node: SocTargetNode) -> Result<(), ProgramError> {
        if self.targets.contains_key(&node.id) {
            return Err(ProgramError::InvalidTopology(format!(
                "duplicate target id `{}`",
                node.id
            )));
        }
        let _prev = self.targets.insert(node.id.clone(), node);
        Ok(())
    }

    /// Look up a target node by [`TargetId`].
    #[must_use]
    pub fn get_target(&self, id: &TargetId) -> Option<&SocTargetNode> {
        self.targets.get(id)
    }

    /// Look up a target node by string slice.
    #[must_use]
    pub fn get_target_by_str(&self, id: &str) -> Option<&SocTargetNode> {
        self.targets.values().find(|n| n.id.as_str() == id)
    }

    /// Append a validated interconnect link whose endpoints must already exist.
    pub fn add_link(&mut self, link: SocBusLink) -> Result<(), ProgramError> {
        self.validate_link(&link)?;
        self.links.push(link);
        Ok(())
    }

    /// Insert a validated shared memory region, rejecting duplicate region names.
    pub fn add_shared_region(&mut self, region: SocSharedRegion) -> Result<(), ProgramError> {
        if self.shared_regions.contains_key(&region.name) {
            return Err(ProgramError::InvalidTopology(format!(
                "duplicate shared region `{}`",
                region.name
            )));
        }
        self.validate_shared_region(&region)?;
        let _prev = self.shared_regions.insert(region.name.clone(), region);
        Ok(())
    }

    /// Resolve the owning [`SocTargetNode`] for a [`GlobalTargetAddr`].
    #[must_use]
    pub fn resolve_global(&self, addr: &GlobalTargetAddr) -> Option<&SocTargetNode> {
        self.targets.get(&addr.target)
    }

    /// Return all links touching `id` (as `from`, or as `to` when `bidirectional` is `true`, or
    /// any incoming link).
    #[must_use]
    pub fn links_for(&self, id: &TargetId) -> Vec<&SocBusLink> {
        self.links
            .iter()
            .filter(|l| &l.from == id || &l.to == id)
            .collect()
    }

    /// Validate all map-key, range, and referential invariants of this topology.
    pub fn validate(&self) -> Result<(), ProgramError> {
        for (key, node) in &self.targets {
            if key != &node.id {
                return Err(ProgramError::InvalidTopology(format!(
                    "target map key `{key}` does not match node id `{}`",
                    node.id
                )));
            }
        }
        for link in &self.links {
            self.validate_link(link)?;
        }
        for (key, region) in &self.shared_regions {
            if key != &region.name {
                return Err(ProgramError::InvalidTopology(format!(
                    "shared region key `{key}` does not match region name `{}`",
                    region.name
                )));
            }
            self.validate_shared_region(region)?;
        }
        Ok(())
    }

    fn validate_link(&self, link: &SocBusLink) -> Result<(), ProgramError> {
        if !self.targets.contains_key(&link.from) {
            return Err(ProgramError::InvalidTopology(format!(
                "link `{}` references unknown source target `{}`",
                link.name, link.from
            )));
        }
        if !self.targets.contains_key(&link.to) {
            return Err(ProgramError::InvalidTopology(format!(
                "link `{}` references unknown destination target `{}`",
                link.name, link.to
            )));
        }
        if let Some(r) = link.from_range {
            r.validate()?;
        }
        if let Some(r) = link.to_range {
            r.validate()?;
        }
        Ok(())
    }

    fn validate_shared_region(&self, region: &SocSharedRegion) -> Result<(), ProgramError> {
        if region.name.trim().is_empty() {
            return Err(ProgramError::InvalidTopology(
                "shared region must have a non-empty name".to_string(),
            ));
        }
        if region.size == 0 {
            return Err(ProgramError::InvalidTopology(format!(
                "shared region `{}` must have size > 0",
                region.name
            )));
        }
        for mapping in &region.mappings {
            if !self.targets.contains_key(&mapping.target) {
                return Err(ProgramError::InvalidTopology(format!(
                    "shared region `{}` references unknown target `{}`",
                    region.name, mapping.target
                )));
            }
            mapping.range.validate()?;
            if mapping.range.len() > region.size {
                return Err(ProgramError::InvalidTopology(format!(
                    "shared region `{}` mapping for `{}` exceeds region size {}",
                    region.name, mapping.target, region.size
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn target_id_and_soc_topology_validation() {
        for bad in ["", ".", "..", "a/b", "a\\b", "a:b", "a b", "a\0b"] {
            assert!(
                TargetId::new(bad).is_err(),
                "expected rejection for {bad:?}"
            );
        }
        let ap = TargetId::new("ap-bl31").expect("ap");
        let modem = TargetId::new("modem_0").expect("modem");
        let gaddr = GlobalTargetAddr::from_offset(ap.clone(), 0x4000_0000);
        assert_eq!(gaddr.to_string(), "ap-bl31:s0:0x40000000");

        let mut topo = SocTopology::new("demo-soc");
        topo.add_target(SocTargetNode::new(
            ap.clone(),
            "Application Processor BL31",
            SocTargetRole::SecureMonitor,
            ArchId::Aarch64,
            Endianness::Little,
        ))
        .expect("add ap");
        assert!(
            topo.add_target(SocTargetNode::new(
                ap.clone(),
                "dup",
                SocTargetRole::Other,
                ArchId::Aarch64,
                Endianness::Little,
            ))
            .is_err()
        );
        topo.add_target(SocTargetNode::new(
            modem.clone(),
            "Baseband Modem",
            SocTargetRole::Modem,
            ArchId::Arm,
            Endianness::Little,
        ))
        .expect("add modem");

        let unknown = TargetId::new("ghost").expect("ghost");
        assert!(
            topo.add_link(SocBusLink {
                name: "bad".to_string(),
                from: ap.clone(),
                to: unknown,
                kind: SocLinkKind::Mailbox,
                from_range: None,
                to_range: None,
                bidirectional: true,
                note: String::new(),
            })
            .is_err()
        );

        topo.add_link(SocBusLink {
            name: "mbox0".to_string(),
            from: ap.clone(),
            to: modem.clone(),
            kind: SocLinkKind::Mailbox,
            from_range: Some(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000_0000, 0x1000).expect("r"),
            ),
            to_range: Some(AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000_0000, 0x1000).expect("r")),
            bidirectional: true,
            note: "IPC doorbell".to_string(),
        })
        .expect("add link");

        topo.add_shared_region(SocSharedRegion {
            name: "ipc_ring".to_string(),
            size: 0x1_0000,
            mappings: vec![
                SocRegionMapping {
                    target: ap.clone(),
                    range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x9000_0000, 0x1_0000)
                        .expect("r"),
                    perms: Perms::RW,
                },
                SocRegionMapping {
                    target: modem,
                    range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x6000_0000, 0x1_0000)
                        .expect("r"),
                    perms: Perms::RW,
                },
            ],
        })
        .expect("add shm");

        assert!(topo.validate().is_ok());
        assert_eq!(topo.resolve_global(&gaddr).expect("resolve").id, ap);
        assert_eq!(topo.links_for(&ap).len(), 1);

        let bytes = postcard::to_allocvec(&topo).expect("encode");
        let dec: SocTopology = postcard::from_bytes(&bytes).expect("decode");
        assert_eq!(dec, topo);

        // Deserializing an invalid TargetId must fail via `try_from`.
        let bad_bytes = postcard::to_allocvec("../escape").expect("encode bad");
        assert!(postcard::from_bytes::<TargetId>(&bad_bytes).is_err());

        #[cfg(feature = "std")]
        {
            let json = serde_json::to_string(&topo).expect("json encode");
            let from_json: SocTopology = serde_json::from_str(&json).expect("json decode");
            assert_eq!(from_json, topo);
            assert!(serde_json::from_str::<TargetId>("\"../bad\"").is_err());
        }
    }
}
