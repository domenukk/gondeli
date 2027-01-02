// SPDX-License-Identifier: MIT OR Apache-2.0
//! Declarative JSON/TOML [`WorldSpec`] loader and serializer for [`WorldRuntime`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use gndli_core::Address;
use gndli_emu::{Emulator, EmulatorConfig, PagePerm, SharedRamRegion};
use gndli_sleigh::Decoder;
use serde::{Deserialize, Serialize};

use crate::boards::{
    DEFAULT_RAM_SIZE, aarch64_virt_el2_with_ram, aarch64_virt_map, aarch64_virt_with_ram,
    arm_virt_map, arm_virt_with_ram, cortex_m33_tz, dual_chip_soc_with_ram, riscv64_virt_map,
    riscv64_virt_with_ram, x86_64_pc_map, x86_64_pc_with_ram,
};
use crate::error::SysError;
use crate::iommu::{DEFAULT_MAX_STREAM_ID, SharedSmmu};
use crate::iommu_ext::{DartIommu, VtdIommu};
use crate::iommu_extra::{S2Mpu, SartFilter, SharedIommu, UatIommu};
use crate::iommu_riscv::RiscvIommu;
use crate::machine::{Chip, ChipConfig, Machine};
use crate::machine_cluster::{ChipCluster, ClockDomain, ClusterKind, SharedRamBinding};
use crate::periph::VirtioMmio;
use crate::periph::gpio::GpioController;
use crate::periph::pci::PciBus;
use crate::periph::serial_buses::{I2cBus, SpiBus, SpmiBus};
use crate::periph::virtio_net::{NetPortId, VirtioNet, VirtualNetSwitch};
use crate::sys_sanitizers::UserProcessChipNode;
use crate::time::{ChipId, DEFAULT_QUANTUM_PS};
use crate::trust::{
    AccessPerms, BusFirewall, FirewallAction, FirewallPolicy, FirewallRule, InitiatorId,
    SecurityState, SharedFabricFirewall,
};

use super::links::{
    NetLinkProfile, NullModemLink, VirtualRouter, WorldDmaLink, WorldGpioLink, WorldIrqLink,
    WorldSharedRamLink,
};
use super::{NetEndpoint, WorldRuntime};

const fn default_quantum_ps() -> u64 {
    DEFAULT_QUANTUM_PS as u64
}
const fn default_clock_hz() -> u64 {
    100_000_000
}
const fn default_max_priv() -> u8 {
    u8::MAX
}
const fn default_rwx() -> AccessPerms {
    AccessPerms::RWX
}

mod profile_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use crate::world::links::NetLinkProfile;

    #[derive(Default, Serialize, Deserialize)]
    #[serde(default)]
    struct Wire {
        latency_ps: u64,
        jitter_ps: u64,
        drop_bps: u16,
        corrupt_bps: u16,
        duplicate_bps: u16,
        partitioned: bool,
        vlan_id: Option<u16>,
    }

    pub(super) fn serialize<S: Serializer>(p: &NetLinkProfile, s: S) -> Result<S::Ok, S::Error> {
        let lat = u64::try_from(p.latency_ps)
            .map_err(|_err| serde::ser::Error::custom("latency_ps exceeds u64"))?;
        let jit = u64::try_from(p.jitter_ps)
            .map_err(|_err| serde::ser::Error::custom("jitter_ps exceeds u64"))?;
        Wire {
            latency_ps: lat,
            jitter_ps: jit,
            drop_bps: p.drop_bps,
            corrupt_bps: p.corrupt_bps,
            duplicate_bps: p.duplicate_bps,
            partitioned: p.partitioned,
            vlan_id: p.vlan_id,
        }
        .serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<NetLinkProfile, D::Error> {
        let w = Wire::deserialize(d)?;
        Ok(NetLinkProfile {
            latency_ps: u128::from(w.latency_ps),
            jitter_ps: u128::from(w.jitter_ps),
            drop_bps: w.drop_bps,
            corrupt_bps: w.corrupt_bps,
            duplicate_bps: w.duplicate_bps,
            partitioned: w.partitioned,
            vlan_id: w.vlan_id,
        })
    }
}

/// Top-level declarative topology specification for constructing a [`WorldRuntime`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldSpec {
    /// Scheduling quantum duration in picoseconds (defaults to [`DEFAULT_QUANTUM_PS`]).
    #[serde(default = "default_quantum_ps")]
    pub quantum_ps: u64,
    /// Deterministic SplitMix64 seed for link impairment PRNG.
    pub prng_seed: u64,
    /// Whether the world starts in the stopped state.
    pub stopped: bool,
    /// Full-system machine definitions.
    pub machines: Vec<MachineSpec>,
    /// User-mode process node definitions.
    pub user_nodes: Vec<UserNodeSpec>,
    /// Virtual Ethernet switches.
    pub switches: Vec<SwitchSpec>,
    /// Network endpoint links connecting machines or user nodes to switches.
    pub net_links: Vec<NetLinkSpec>,
    /// Static L2/L3 routers bridging switches.
    pub routers: Vec<VirtualRouter>,
    /// Bidirectional serial null-modem links.
    pub null_modems: Vec<NullModemLink>,
    /// Directed cross-machine IOMMU-gated DMA links.
    pub dma_links: Vec<WorldDmaLink>,
    /// Directed cross-machine IRQ forwarding links.
    pub irq_links: Vec<WorldIrqLink>,
    /// Directed cross-machine GPIO wires.
    pub gpio_links: Vec<WorldGpioLink>,
    /// Directed FIFO IPC channels.
    pub ipc_channels: Vec<IpcChannelSpec>,
    /// Cross-machine coherent shared-RAM regions and their attachments.
    pub world_shared_ram: Vec<WorldSharedRamLink>,
}

impl Default for WorldSpec {
    fn default() -> Self {
        Self {
            quantum_ps: default_quantum_ps(),
            prng_seed: 0,
            stopped: false,
            machines: Vec::new(),
            user_nodes: Vec::new(),
            switches: Vec::new(),
            net_links: Vec::new(),
            routers: Vec::new(),
            null_modems: Vec::new(),
            dma_links: Vec::new(),
            irq_links: Vec::new(),
            gpio_links: Vec::new(),
            ipc_channels: Vec::new(),
            world_shared_ram: Vec::new(),
        }
    }
}

/// Declarative specification for one [`Machine`] in a [`WorldSpec`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MachineSpec {
    /// Unique machine name.
    pub name: String,
    /// Optional board preset (`aarch64_virt`, `aarch64_virt_el2`, `riscv64_virt`, `arm_virt`,
    /// `x86_64_pc`, `cortex_m33_tz`, `dual_chip_soc`).
    pub board: Option<String>,
    /// Optional RAM size override in bytes for board presets.
    pub ram_size: Option<u64>,
    /// When `true` with a supported board preset, attach a `VirtioNet` at its net slot.
    pub virtio_net: bool,
    /// Optional MAC override for the board preset's attached `VirtioNet`.
    pub virtio_net_mac: Option<[u8; 6]>,
    /// Whether the machine starts paused.
    pub paused: bool,
    /// Custom or additional heterogeneous chips.
    pub chips: Vec<ChipSpec>,
    /// Chip cluster groupings.
    pub clusters: Vec<ClusterSpec>,
    /// Machine-local coherent shared-RAM regions.
    pub shared_ram: Vec<SharedRamSpec>,
    /// IOMMU / SMMU instances registered on this machine.
    pub iommus: Vec<IommuSpec>,
    /// Optional default fabric-firewall policy (`DefaultAllow` when omitted with rules).
    pub firewall_policy: Option<FirewallPolicy>,
    /// Fabric-firewall address-range rules.
    pub firewall_rules: Vec<FirewallRuleSpec>,
}

/// Flat RAM window specification for a custom chip or user node.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RamRangeSpec {
    /// Inclusive physical/virtual base address.
    pub base: u64,
    /// Size in bytes.
    pub size: u64,
    /// Optional raw [`PagePerm`] bitmask (defaults to `RWX | INIT`).
    pub perms: Option<u8>,
}

/// Declarative specification for a custom [`Chip`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChipSpec {
    /// Numeric chip identifier.
    pub id: u16,
    /// Human-readable chip name.
    pub name: String,
    /// ISA language identifier passed to `isa_resolver`.
    pub isa: String,
    /// Nominal clock frequency in Hz.
    #[serde(default = "default_clock_hz")]
    pub clock_hz: u64,
    /// Initial [`SecurityState`].
    pub security: SecurityState,
    /// Flat guest RAM windows.
    pub ram: Vec<RamRangeSpec>,
    /// Optional initial program counter offset.
    pub pc: Option<u64>,
    /// Enable optional JIT acceleration.
    pub use_jit: bool,
    /// Whether this chip starts paused.
    pub paused: bool,
    /// Optional MMIO base address at which to attach a [`VirtioNet`].
    pub virtio_net_base: Option<u64>,
    /// Optional IRQ line for the attached [`VirtioNet`].
    pub virtio_net_irq: Option<u32>,
    /// Optional 6-byte MAC address for the attached [`VirtioNet`].
    pub virtio_net_mac: Option<[u8; 6]>,
    /// Optional MMIO base address at which to attach a [`GpioController`].
    pub gpio_base: Option<u64>,
    /// Optional pin count for the attached [`GpioController`] (defaults to `32`).
    pub gpio_pins: Option<u32>,
    /// Optional IRQ line for the attached [`GpioController`].
    pub gpio_irq: Option<u32>,
    /// Optional ECAM base address at which to attach a [`PciBus`].
    pub pci_base: Option<u64>,
    /// Optional bus count for the attached [`PciBus`] (defaults to `1`).
    pub pci_buses: Option<u16>,
    /// Optional MMIO base address at which to attach an [`I2cBus`].
    pub i2c_base: Option<u64>,
    /// Optional MMIO base address at which to attach an [`SpiBus`].
    pub spi_base: Option<u64>,
    /// Optional MMIO base address at which to attach an [`SpmiBus`].
    pub spmi_base: Option<u64>,
    /// Optional kernel image path for declarative boot loading.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    /// Optional initial ramdisk (`initrd`/`initramfs`) path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initrd: Option<String>,
    /// Optional kernel command line.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cmdline: Option<String>,
    /// Optional Flattened Device Tree (`.dtb`) path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dtb: Option<String>,
    /// Optional raw firmware or ELF image path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
}

/// Declarative specification for a [`ChipCluster`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterSpec {
    /// Cluster name.
    pub name: String,
    /// Homogeneous SMP or heterogeneous cluster kind.
    pub kind: ClusterKind,
    /// Member numeric chip identifiers.
    pub chips: Vec<u16>,
    /// Optional nominal clock domain.
    pub clock_domain: Option<ClockDomain>,
    /// Shared-RAM bindings attached to every chip in this cluster.
    pub shared_ram: Vec<SharedRamBinding>,
}

/// Single chip attachment inside a [`SharedRamSpec`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChipRamAttachSpec {
    /// Target numeric chip identifier.
    pub chip: u16,
    /// Guest physical base address.
    pub base: u64,
}

/// Declarative specification for a machine-local coherent [`SharedRamRegion`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedRamSpec {
    /// Region name within the owning machine.
    pub name: String,
    /// Size in bytes.
    pub size: u64,
    /// Per-chip attachments.
    #[serde(default)]
    pub attachments: Vec<ChipRamAttachSpec>,
}

/// Declarative specification for an IOMMU/SMMU registered on a machine.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct IommuSpec {
    /// Unique IOMMU name within the owning machine.
    pub name: String,
    /// Architectural kind (`smmuv3`, `dart`, `riscv_iommu`, `vtd`, `sart`, `uat`, `s2mpu`).
    pub kind: String,
    /// Optional page shift for `dart` (`12` or `14`, defaults to `12`).
    pub page_shift: Option<u8>,
    /// Optional region slot count for `sart` (defaults to `16`).
    pub num_regions: Option<usize>,
    /// Optional max stream identifier for `smmuv3`.
    pub max_stream_id: Option<u32>,
    /// Optional numeric chip ID onto whose bus this IOMMU is mapped.
    pub mmio_chip: Option<u16>,
    /// Optional MMIO base address when `mmio_chip` is specified.
    pub mmio_base: Option<u64>,
}

/// Declarative fabric-firewall rule converted into [`FirewallRule`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FirewallRuleSpec {
    /// Rule name recorded in audit logs.
    pub name: String,
    /// Inclusive physical start address.
    pub start: u64,
    /// Region length in bytes.
    pub size: u64,
    /// Permitted or targeted security states (empty = wildcard).
    pub allowed_states: BTreeSet<SecurityState>,
    /// Permitted or targeted bus initiators (empty = wildcard).
    pub allowed_initiators: BTreeSet<InitiatorId>,
    /// Operations matched by this rule (defaults to `RWX`).
    #[serde(default = "default_rwx")]
    pub perms: AccessPerms,
    /// Allow or deny action.
    pub action: FirewallAction,
    /// Inclusive minimum privilege level.
    pub min_priv_level: u8,
    /// Inclusive maximum privilege level.
    #[serde(default = "default_max_priv")]
    pub max_priv_level: u8,
    /// Optional matched VMID set.
    pub allowed_vmids: Option<BTreeSet<u16>>,
    /// Optional matched stream-ID set.
    pub allowed_stream_ids: Option<BTreeSet<u32>>,
    /// Optional numeric rule identifier.
    pub rule_id: u32,
    /// Sticky-lock flag.
    pub locked: bool,
}

impl From<FirewallRuleSpec> for FirewallRule {
    fn from(s: FirewallRuleSpec) -> Self {
        Self {
            name: s.name,
            start: s.start,
            size: s.size,
            allowed_states: s.allowed_states,
            allowed_initiators: s.allowed_initiators,
            perms: s.perms,
            action: s.action,
            min_priv_level: s.min_priv_level,
            max_priv_level: s.max_priv_level,
            allowed_vmids: s.allowed_vmids,
            allowed_stream_ids: s.allowed_stream_ids,
            rule_id: s.rule_id,
            locked: s.locked,
            dma_only: false,
            ..Self::default()
        }
    }
}

/// Declarative specification for a [`UserProcessChipNode`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserNodeSpec {
    /// Unique node name.
    pub name: String,
    /// Numeric chip identifier.
    pub id: u16,
    /// ISA language identifier passed to `isa_resolver`.
    pub isa: String,
    /// Nominal clock frequency in Hz.
    #[serde(default = "default_clock_hz")]
    pub clock_hz: u64,
    /// Optional 6-byte Ethernet MAC address.
    pub mac: Option<[u8; 6]>,
    /// Flat memory windows mapped into the emulator's default space.
    pub ram: Vec<RamRangeSpec>,
    /// Optional initial program counter offset.
    pub pc: Option<u64>,
    /// Whether this node starts paused.
    pub paused: bool,
}

/// Declarative specification for a [`VirtualNetSwitch`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchSpec {
    /// Switch name.
    pub name: String,
    /// Default link propagation delay in picoseconds.
    #[serde(default)]
    pub link_delay_ps: u64,
}

/// Declarative specification attaching one [`NetEndpoint`] to a switch port.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetLinkSpec {
    /// Switch name.
    pub switch: String,
    /// Numeric port identifier on `switch`.
    #[serde(default)]
    pub port: u32,
    /// Target endpoint.
    pub endpoint: NetEndpoint,
    /// Enable promiscuous receive mode on the port.
    #[serde(default)]
    pub promiscuous: bool,
    /// Deterministic link impairment and VLAN profile.
    #[serde(default, with = "profile_serde")]
    pub profile: NetLinkProfile,
}

/// Declarative alias for a [`VirtualRouter`] entry in [`WorldSpec`].
pub type RouterSpec = VirtualRouter;
/// Declarative alias for a [`NullModemLink`] entry in [`WorldSpec`].
pub type NullModemSpec = NullModemLink;
/// Declarative alias for a [`WorldDmaLink`] entry in [`WorldSpec`].
pub type DmaLinkSpec = WorldDmaLink;
/// Declarative alias for a [`WorldIrqLink`] entry in [`WorldSpec`].
pub type IrqLinkSpec = WorldIrqLink;
/// Declarative alias for a [`WorldGpioLink`] entry in [`WorldSpec`].
pub type GpioLinkSpec = WorldGpioLink;
/// Declarative alias for a [`WorldSharedRamLink`] entry in [`WorldSpec`].
pub type WorldSharedRamSpec = WorldSharedRamLink;

/// Declarative specification for a directed FIFO IPC channel.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IpcChannelSpec {
    /// Channel name.
    pub name: String,
    /// Source user-node name (empty when host-injected).
    #[serde(default)]
    pub src: String,
    /// Destination user-node name.
    #[serde(default)]
    pub dst: String,
}

const TOML_PRIVATE_DATETIME_KEY: &str = "$__toml_private_datetime";
const MAX_TOML_VALUE_DEPTH: usize = 256;
const MAX_SEQ_PREALLOC: usize = 1024;

/// Strongly-typed configuration value used when bridging TOML [`WorldSpec`] documents into the
/// canonical JSON schema decoder without dynamic untyped JSON values.
#[derive(Clone, Debug, PartialEq)]
pub enum DeviceConfigValue {
    /// Boolean flag.
    Bool(bool),
    /// Signed 64-bit integer (preserves full integer precision above `2^53`).
    Int(i64),
    /// Unsigned 64-bit integer.
    Uint(u64),
    /// Finite IEEE-754 floating-point number (`NaN` and `±inf` are rejected).
    Float(f64),
    /// UTF-8 string value.
    Str(String),
    /// Ordered sequence of configuration values.
    Array(Vec<Self>),
    /// Deterministic key-value table.
    Table(BTreeMap<String, Self>),
}

impl Serialize for DeviceConfigValue {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Bool(v) => s.serialize_bool(*v),
            Self::Int(v) => s.serialize_i64(*v),
            Self::Uint(v) => s.serialize_u64(*v),
            Self::Float(v) => {
                if !v.is_finite() {
                    return Err(serde::ser::Error::custom(
                        "non-finite float (NaN/inf) is not permitted",
                    ));
                }
                s.serialize_f64(*v)
            }
            Self::Str(v) => s.serialize_str(v),
            Self::Array(items) => items.serialize(s),
            Self::Table(map) => map.serialize(s),
        }
    }
}

struct DeviceConfigValueSeed {
    depth: usize,
}

impl<'de> serde::de::DeserializeSeed<'de> for DeviceConfigValueSeed {
    type Value = DeviceConfigValue;

    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        if self.depth > MAX_TOML_VALUE_DEPTH {
            return Err(serde::de::Error::custom("nesting depth limit exceeded"));
        }
        d.deserialize_any(DeviceConfigValueVisitor { depth: self.depth })
    }
}

struct DeviceConfigValueVisitor {
    depth: usize,
}

impl<'de> serde::de::Visitor<'de> for DeviceConfigValueVisitor {
    type Value = DeviceConfigValue;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(
            "a typed TOML configuration value (bool, int, finite float, string, array, or table)",
        )
    }

    fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(DeviceConfigValue::Bool(v))
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(DeviceConfigValue::Int(v))
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(DeviceConfigValue::Uint(v))
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        if !v.is_finite() {
            return Err(E::custom("non-finite float (NaN/inf) is not permitted"));
        }
        Ok(DeviceConfigValue::Float(v))
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(DeviceConfigValue::Str(v.to_string()))
    }

    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(DeviceConfigValue::Str(v))
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let next_depth = self.depth + 1;
        if next_depth > MAX_TOML_VALUE_DEPTH {
            return Err(serde::de::Error::custom("nesting depth limit exceeded"));
        }
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(MAX_SEQ_PREALLOC));
        while let Some(item) = seq.next_element_seed(DeviceConfigValueSeed { depth: next_depth })? {
            items.push(item);
        }
        Ok(DeviceConfigValue::Array(items))
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let next_depth = self.depth + 1;
        if next_depth > MAX_TOML_VALUE_DEPTH {
            return Err(serde::de::Error::custom("nesting depth limit exceeded"));
        }
        let mut table = BTreeMap::new();
        while let Some((k, v)) = map.next_entry_seed(
            std::marker::PhantomData::<String>,
            DeviceConfigValueSeed { depth: next_depth },
        )? {
            let _prev = table.insert(k, v);
        }
        if table.len() == 1
            && matches!(
                table.get(TOML_PRIVATE_DATETIME_KEY),
                Some(DeviceConfigValue::Str(_))
            )
        {
            return Err(serde::de::Error::custom(
                "datetime values are not supported",
            ));
        }
        Ok(DeviceConfigValue::Table(table))
    }
}

impl<'de> Deserialize<'de> for DeviceConfigValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        serde::de::DeserializeSeed::deserialize(DeviceConfigValueSeed { depth: 0 }, d)
    }
}

fn validate_config_value(val: &DeviceConfigValue, depth: usize) -> Result<(), SysError> {
    if depth > MAX_TOML_VALUE_DEPTH {
        return Err(SysError::InvalidConfig(
            "world TOML: nesting depth limit exceeded".to_string(),
        ));
    }
    match val {
        DeviceConfigValue::Float(v) if !v.is_finite() => Err(SysError::InvalidConfig(
            "world TOML: non-finite float (NaN/inf) is not permitted".to_string(),
        )),
        DeviceConfigValue::Array(items) => {
            for item in items {
                validate_config_value(item, depth + 1)?;
            }
            Ok(())
        }
        DeviceConfigValue::Table(map) => {
            if map.len() == 1
                && matches!(
                    map.get(TOML_PRIVATE_DATETIME_KEY),
                    Some(DeviceConfigValue::Str(_))
                )
            {
                return Err(SysError::InvalidConfig(
                    "world TOML: datetime values are not supported".to_string(),
                ));
            }
            for child in map.values() {
                validate_config_value(child, depth + 1)?;
            }
            Ok(())
        }
        DeviceConfigValue::Bool(_)
        | DeviceConfigValue::Int(_)
        | DeviceConfigValue::Uint(_)
        | DeviceConfigValue::Float(_)
        | DeviceConfigValue::Str(_) => Ok(()),
    }
}

impl WorldSpec {
    /// Parse a [`WorldSpec`] from JSON text.
    pub fn from_json(text: &str) -> Result<Self, SysError> {
        serde_json::from_str(text).map_err(|e| SysError::InvalidConfig(format!("world JSON: {e}")))
    }

    /// Serialize this [`WorldSpec`] as pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, SysError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| SysError::InvalidConfig(format!("encode world JSON: {e}")))
    }

    /// Parse a [`WorldSpec`] from TOML text.
    ///
    /// Routes through [`DeviceConfigValue`] and the canonical JSON string deserializer so
    /// [`WorldSpec`] and its nested schema types share a single `Deserialize` monomorphization.
    /// Explicitly rejects non-finite TOML `nan`/`±inf` floats, nesting beyond
    /// `MAX_TOML_VALUE_DEPTH`, and `toml_datetime` sentinel tables so optional or defaulted fields
    /// fail closed.
    pub fn from_toml(text: &str) -> Result<Self, SysError> {
        let value: DeviceConfigValue = toml::from_str(text)
            .map_err(|e| SysError::InvalidConfig(format!("world TOML: {e}")))?;
        validate_config_value(&value, 0)?;
        let json = serde_json::to_string(&value)
            .map_err(|e| SysError::InvalidConfig(format!("world TOML: {e}")))?;
        serde_json::from_str(&json).map_err(|e| SysError::InvalidConfig(format!("world TOML: {e}")))
    }

    /// Serialize this [`WorldSpec`] as TOML.
    pub fn to_toml(&self) -> Result<String, SysError> {
        toml::to_string(self)
            .map_err(|e| SysError::InvalidConfig(format!("encode world TOML: {e}")))
    }

    /// Auto-detect JSON (leading `{`) vs TOML and parse into a [`WorldSpec`].
    pub fn from_str_auto(text: &str) -> Result<Self, SysError> {
        if text.trim_start().starts_with('{') {
            Self::from_json(text)
        } else {
            Self::from_toml(text)
        }
    }
}

fn parse_perm(raw: Option<u8>) -> Result<PagePerm, SysError> {
    match raw {
        None => Ok(PagePerm::RWX | PagePerm::INIT),
        Some(bits) => PagePerm::from_bits(bits)
            .ok_or_else(|| SysError::InvalidConfig(format!("invalid PagePerm bits {bits:#x}"))),
    }
}

fn board_net_slot(board: &str) -> Result<(u64, u32), SysError> {
    match board {
        "aarch64_virt" | "aarch64_virt_el2" | "dual_chip_soc" => Ok((
            aarch64_virt_map::VIRTIO_NET_BASE,
            aarch64_virt_map::VIRTIO_NET_IRQ,
        )),
        "arm_virt" => Ok((arm_virt_map::VIRTIO_NET_BASE, arm_virt_map::VIRTIO_NET_IRQ)),
        "riscv64_virt" => Ok((
            riscv64_virt_map::VIRTIO_NET_BASE,
            riscv64_virt_map::VIRTIO_NET_IRQ,
        )),
        "x86_64_pc" => Ok((
            x86_64_pc_map::VIRTIO_NET_BASE,
            x86_64_pc_map::VIRTIO_NET_IRQ,
        )),
        _ => Err(SysError::InvalidConfig(format!(
            "board `{board}` has no VirtioNet slot"
        ))),
    }
}

fn attach_vnet(chip: &mut Chip, base: u64, irq: Option<u32>, mac: [u8; 6]) -> Result<(), SysError> {
    let dev = VirtioMmio::new("virtio-net", irq, Box::new(VirtioNet::new(mac)));
    chip.map_peripheral(base, Box::new(dev))
}

type IsaResolver<'a> = dyn FnMut(&str) -> Result<Arc<dyn Decoder>, SysError> + 'a;

#[inline(never)]
fn build_board(
    ms: &MachineSpec,
    board: &str,
    resolve: &mut IsaResolver<'_>,
) -> Result<Machine, SysError> {
    let ram = ms.ram_size.unwrap_or(DEFAULT_RAM_SIZE);
    let mut m = match board {
        "aarch64_virt" => aarch64_virt_with_ram(resolve("AARCH64:LE:64:v8A")?, ram)?,
        "aarch64_virt_el2" => aarch64_virt_el2_with_ram(resolve("AARCH64:LE:64:v8A")?, ram)?,
        "riscv64_virt" => riscv64_virt_with_ram(resolve("RISCV:LE:64:default")?, ram)?,
        "arm_virt" => arm_virt_with_ram(resolve("ARM:LE:32:v7")?, ram)?,
        "x86_64_pc" => x86_64_pc_with_ram(resolve("x86:LE:64:default")?, ram)?,
        "cortex_m33_tz" => cortex_m33_tz(resolve("ARM:LE:32:Cortex")?)?,
        "dual_chip_soc" => {
            let ap = resolve("AARCH64:LE:64:v8A")?;
            dual_chip_soc_with_ram(ap, resolve("RISCV:LE:64:default")?, ram)?
        }
        other => return Err(SysError::InvalidConfig(format!("unknown board `{other}`"))),
    };
    if ms.virtio_net {
        let (base, irq) = board_net_slot(board)?;
        let mac = ms.virtio_net_mac.unwrap_or([0x02, 0, 0, 0, 0, 1]);
        let chip = m
            .chip_mut(ChipId(0))
            .ok_or(SysError::UnknownChip(ChipId(0)))?;
        attach_vnet(chip, base, Some(irq), mac)?;
    }
    Ok(m)
}

#[inline(never)]
fn build_iommu(spec: &IommuSpec) -> Result<SharedIommu, SysError> {
    match spec.kind.to_ascii_lowercase().as_str() {
        "smmuv3" => Ok(SharedIommu::from_smmu(SharedSmmu::new(
            &spec.name,
            spec.max_stream_id.unwrap_or(DEFAULT_MAX_STREAM_ID),
        ))),
        "dart" => Ok(SharedIommu::from_dart(DartIommu::new(
            &spec.name,
            spec.page_shift.unwrap_or(12),
        ))),
        "riscv_iommu" | "riscv-iommu" => Ok(SharedIommu::from_riscv(RiscvIommu::new(&spec.name))),
        "vtd" => Ok(SharedIommu::from_vtd(VtdIommu::new(&spec.name))),
        "sart" => Ok(SharedIommu::from_sart(SartFilter::new(
            &spec.name,
            spec.num_regions.unwrap_or(16),
        ))),
        "uat" => Ok(SharedIommu::from_uat(UatIommu::new(&spec.name))),
        "s2mpu" => Ok(SharedIommu::from_s2mpu(S2Mpu::new(&spec.name))),
        other => Err(SysError::InvalidConfig(format!(
            "unknown IOMMU kind `{other}`"
        ))),
    }
}

#[inline(never)]
fn build_machine(ms: &MachineSpec, resolve: &mut IsaResolver<'_>) -> Result<Machine, SysError> {
    let mut m = match &ms.board {
        Some(board) => build_board(ms, board, resolve)?,
        None => Machine::new(),
    };
    let mut paused_chips = Vec::new();
    for cs in &ms.chips {
        let mut cfg = ChipConfig::new(ChipId(cs.id), &cs.name);
        cfg.clock_hz = cs.clock_hz.max(1);
        cfg.initial_security = cs.security;
        cfg.use_jit = cs.use_jit;
        let mut chip = Chip::new(cfg, resolve(&cs.isa)?)?;
        for r in &cs.ram {
            chip.map_ram(r.base, r.size, parse_perm(r.perms)?)?;
        }
        if let Some(base) = cs.virtio_net_base {
            let [hi, lo] = cs.id.to_be_bytes();
            let mac = cs.virtio_net_mac.unwrap_or([0x02, 0, 0, 0, hi, lo]);
            attach_vnet(&mut chip, base, cs.virtio_net_irq, mac)?;
        }
        if let Some(base) = cs.gpio_base {
            let dev = GpioController::new("gpio", cs.gpio_pins.unwrap_or(32), cs.gpio_irq);
            chip.map_peripheral(base, Box::new(dev))?;
        }
        if let Some(base) = cs.pci_base {
            let dev = PciBus::new("pci", cs.pci_buses.unwrap_or(1));
            chip.map_peripheral(base, Box::new(dev))?;
        }
        if let Some(base) = cs.i2c_base {
            chip.map_peripheral(base, Box::new(I2cBus::new("i2c")))?;
        }
        if let Some(base) = cs.spi_base {
            chip.map_peripheral(base, Box::new(SpiBus::new("spi")))?;
        }
        if let Some(base) = cs.spmi_base {
            chip.map_peripheral(base, Box::new(SpmiBus::new("spmi")))?;
        }
        if let Some(pc) = cs.pc {
            let space = chip.default_space();
            chip.emu_mut().set_pc(Address::new(space, pc));
        }
        m.add_chip(chip)?;
        if cs.paused {
            paused_chips.push(ChipId(cs.id));
        }
    }
    for sr in &ms.shared_ram {
        m.add_shared_ram(&sr.name, SharedRamRegion::new(sr.size))?;
        for att in &sr.attachments {
            m.attach_shared_ram_to_chip(&sr.name, ChipId(att.chip), att.base)?;
        }
    }
    for cl in &ms.clusters {
        let mut c = ChipCluster::new(
            &cl.name,
            cl.kind,
            cl.chips.iter().copied().map(ChipId).collect(),
        );
        c.clock_domain = cl.clock_domain.clone();
        m.add_cluster(c)?;
        for b in &cl.shared_ram {
            m.attach_shared_ram_to_cluster(&b.name, &cl.name, b.base)?;
        }
    }
    for io in &ms.iommus {
        let shared = build_iommu(io)?;
        if let (Some(cid), Some(base)) = (io.mmio_chip, io.mmio_base) {
            m.chip_mut(ChipId(cid))
                .ok_or(SysError::UnknownChip(ChipId(cid)))?
                .map_peripheral(base, Box::new(shared.clone()))?;
        }
        m.add_iommu(&io.name, shared);
    }
    if ms.firewall_policy.is_some() || !ms.firewall_rules.is_empty() {
        let mut fw = BusFirewall::new(ms.firewall_policy.unwrap_or(FirewallPolicy::DefaultAllow));
        for rule in &ms.firewall_rules {
            fw.add_rule(rule.clone().into());
        }
        m.set_fabric_firewall(Some(SharedFabricFirewall::from_firewall(fw)));
        let _armed = m.sync_firewall_ram_carveouts()?;
    }
    for cid in paused_chips {
        m.pause_chip(cid)?;
    }
    Ok(m)
}

impl WorldRuntime {
    /// Instantiate a [`WorldRuntime`] from `spec`, resolving ISA language IDs via `isa_resolver`.
    pub fn from_spec<F>(spec: &WorldSpec, mut isa_resolver: F) -> Result<Self, SysError>
    where
        F: FnMut(&str) -> Result<Arc<dyn Decoder>, SysError>,
    {
        Self::from_spec_dyn(spec, &mut isa_resolver)
    }

    #[inline(never)]
    fn from_spec_dyn(
        spec: &WorldSpec,
        isa_resolver: &mut IsaResolver<'_>,
    ) -> Result<Self, SysError> {
        let mut world = Self::with_quantum_ps(u128::from(spec.quantum_ps).max(1));
        world.set_prng_seed(spec.prng_seed);
        for ms in &spec.machines {
            let machine = build_machine(ms, isa_resolver)?;
            world.add_machine(&ms.name, machine)?;
            if ms.paused {
                world.pause_machine(&ms.name)?;
            }
        }
        for us in &spec.user_nodes {
            let mut emu = Emulator::new(isa_resolver(&us.isa)?, EmulatorConfig::default());
            let space = emu.isa_info().default_space;
            for r in &us.ram {
                emu.mmu_mut()
                    .map_range(Address::new(space, r.base), r.size, parse_perm(r.perms)?)
                    .map_err(|e| SysError::InvalidConfig(e.to_string()))?;
            }
            if let Some(pc) = us.pc {
                emu.set_pc(Address::new(space, pc));
            }
            let mut node = UserProcessChipNode::new(ChipId(us.id), &us.name, emu);
            node.set_clock_hz(us.clock_hz);
            if let Some(mac) = us.mac {
                node.set_mac(mac);
            }
            world.add_user_node(&us.name, node)?;
            if us.paused {
                world.pause_user_node(&us.name)?;
            }
        }
        for sw in &spec.switches {
            world.add_switch(VirtualNetSwitch::with_delay(
                &sw.name,
                u128::from(sw.link_delay_ps),
            ))?;
        }
        for nl in &spec.net_links {
            let port = NetPortId(nl.port);
            match &nl.endpoint {
                NetEndpoint::MachineVirtioNet {
                    machine,
                    chip,
                    mmio_base,
                } => {
                    world.connect_virtio_net(
                        &nl.switch,
                        port,
                        machine,
                        *chip,
                        *mmio_base,
                        nl.promiscuous,
                    )?;
                }
                NetEndpoint::UserNode { node } => {
                    world.connect_user_node(&nl.switch, port, node, nl.promiscuous)?;
                }
            }
            if nl.profile != NetLinkProfile::default() {
                world.set_link_profile(&nl.switch, port, nl.profile)?;
            }
        }
        for r in &spec.routers {
            world.add_router(r.clone())?;
        }
        for nm in &spec.null_modems {
            world.add_null_modem(nm.clone())?;
        }
        for d in &spec.dma_links {
            world.add_dma_link(d.clone())?;
        }
        for i in &spec.irq_links {
            world.add_irq_link(i.clone())?;
        }
        for g in &spec.gpio_links {
            world.add_gpio_link(g.clone())?;
        }
        for ch in &spec.ipc_channels {
            world.add_ipc_channel(&ch.name, &ch.src, &ch.dst)?;
        }
        for wsr in &spec.world_shared_ram {
            world.add_world_shared_ram(wsr.clone(), SharedRamRegion::new(wsr.size))?;
        }
        if spec.stopped {
            world.stop_world();
        }
        Ok(world)
    }
}
