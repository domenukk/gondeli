//! Strongly-typed OASIS SARIF 2.1.0 exporter for [`Finding`] collections.
//!
//! Emits deterministic SARIF 2.1.0 output (`$schema`, `version`, `runs[0].tool.driver.rules`,
//! and `runs[0].results`) with every `result.ruleId` guaranteed to have a matching descriptor in
//! `runs[0].tool.driver.rules`, preserving honest [`crate::cwe::FindingFidelity`] tags and
//! optional source regions / concrete witnesses.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use crate::cwe::{CweRule, Finding, Severity, builtin_cwe_rules};
use crate::error::QueryError;

// HYGIENE: compat wrapper for gndli-agent/gndli-web; remove in Layer-5 Wave-13 slice
use serde_json::Value as SarifLegacyValue;

/// Canonical OASIS SARIF 2.1.0 JSON schema URI.
pub const SARIF_SCHEMA_URL: &str = "https://json.schemastore.org/sarif-2.1.0.json";

/// Canonical SARIF format version string.
pub const SARIF_VERSION: &str = "2.1.0";

const SARIF_DRIVER_NAME: &str = "gondeli";
const SARIF_ADDRESS_KIND: &str = "instruction";
const SARIF_SECURITY_TAG: &str = "security";
const MAX_WITNESS_DEPTH: usize = 64;
const MAX_WITNESS_PREALLOC: usize = 1_024;

/// Optional source-code region attached to a SARIF `physicalLocation`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifRegion {
    /// 1-based starting line number.
    pub start_line: u32,
    /// Optional 1-based starting column number.
    pub start_column: Option<u32>,
    /// Optional 1-based ending line number.
    pub end_line: Option<u32>,
    /// Optional 1-based ending column number.
    pub end_column: Option<u32>,
    /// Optional source snippet text.
    pub snippet: Option<String>,
}

/// Source artifact URI paired with its [`SarifRegion`] overlay.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifSourceRegion {
    /// Source-code artifact URI (recorded as `sourceArtifactUri` when distinct from `binary_uri`).
    pub source_uri: String,
    /// Source-code line/column region.
    pub region: SarifRegion,
}

/// Strongly-typed witness payload attached to a SARIF result (`properties.witness`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(untagged)]
pub enum SarifWitness {
    /// Explicit JSON `null`.
    #[default]
    Null,
    /// Boolean witness scalar.
    Bool(bool),
    /// Signed 64-bit integer witness scalar.
    Int(i64),
    /// Unsigned 64-bit integer witness scalar.
    Uint(u64),
    /// Finite floating-point witness scalar.
    Float(f64),
    /// String witness payload (e.g. concrete input string or hex encoding).
    Str(String),
    /// Ordered list of nested witness payloads.
    List(Vec<Self>),
    /// Deterministically ordered key-value map of witness bindings.
    Map(BTreeMap<String, Self>),
}

impl<'de> Deserialize<'de> for SarifWitness {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        SarifWitnessSeed { depth: 0 }.deserialize(deserializer)
    }
}

struct SarifWitnessSeed {
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for SarifWitnessSeed {
    type Value = SarifWitness;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        if self.depth > MAX_WITNESS_DEPTH {
            return Err(de::Error::custom(format!(
                "SARIF witness nesting depth exceeds maximum of {MAX_WITNESS_DEPTH}"
            )));
        }
        deserializer.deserialize_any(SarifWitnessVisitor { depth: self.depth })
    }
}

struct SarifWitnessVisitor {
    depth: usize,
}

impl<'de> Visitor<'de> for SarifWitnessVisitor {
    type Value = SarifWitness;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a valid SARIF witness JSON value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(SarifWitness::Null)
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(SarifWitness::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        SarifWitnessSeed { depth: self.depth }.deserialize(deserializer)
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(SarifWitness::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(SarifWitness::Int(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        if let Ok(signed) = i64::try_from(v) {
            Ok(SarifWitness::Int(signed))
        } else {
            Ok(SarifWitness::Uint(v))
        }
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        if v.is_finite() {
            Ok(SarifWitness::Float(v))
        } else {
            Err(de::Error::custom("SARIF witness float must be finite"))
        }
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(SarifWitness::Str(v.to_string()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(SarifWitness::Str(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(MAX_WITNESS_PREALLOC));
        while let Some(item) = seq.next_element_seed(SarifWitnessSeed {
            depth: self.depth + 1,
        })? {
            items.push(item);
        }
        Ok(SarifWitness::List(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = BTreeMap::new();
        while let Some((k, v)) = map.next_entry_seed(
            std::marker::PhantomData::<String>,
            SarifWitnessSeed {
                depth: self.depth + 1,
            },
        )? {
            let _prev = out.insert(k, v);
        }
        Ok(SarifWitness::Map(out))
    }
}

/// Strongly-typed per-finding enrichment passed to [`findings_to_sarif_log_with_options`].
#[derive(Clone, Debug, Default)]
pub struct SarifLogOptions<'a> {
    /// Optional structured witness payloads keyed by [`Finding::id`].
    pub witnesses: Option<&'a BTreeMap<String, SarifWitness>>,
    /// Optional source-region overlays keyed by [`Finding::id`].
    pub regions: Option<&'a BTreeMap<String, SarifSourceRegion>>,
}

/// Top-level OASIS SARIF 2.1.0 log object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SarifLog {
    /// Canonical OASIS SARIF 2.1.0 schema URI (`$schema`).
    #[serde(rename = "$schema")]
    pub schema: String,
    /// SARIF format version string (`"2.1.0"`).
    pub version: String,
    /// Ordered list of analysis runs.
    pub runs: Vec<SarifRun>,
}

impl SarifLog {
    /// Serialize this SARIF log into a deterministic compact JSON string.
    pub fn to_json_string(&self) -> Result<String, QueryError> {
        serde_json::to_string(self).map_err(|err| QueryError::CodecError(err.to_string()))
    }
}

/// Single SARIF 2.1.0 analysis run containing tool metadata and results.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SarifRun {
    /// Tool descriptor and rule catalog.
    pub tool: SarifTool,
    /// Ordered findings emitted by this run.
    pub results: Vec<SarifResult>,
}

/// SARIF 2.1.0 `tool` object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifTool {
    /// Primary analysis driver component.
    pub driver: SarifDriver,
}

/// SARIF 2.1.0 `tool.driver` component descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifDriver {
    /// Tool name (`"gondeli"`).
    pub name: String,
    /// Tool version string.
    pub version: String,
    /// Deterministically sorted reporting descriptors referenced by `results`.
    pub rules: Vec<SarifRule>,
}

/// SARIF 2.1.0 `message` / `multiformatMessageString` / `artifactContent` text wrapper.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifMessage {
    /// Plain-text content.
    pub text: String,
}

impl SarifMessage {
    fn new(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }
}

/// SARIF 2.1.0 `reportingConfiguration` object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifRuleConfiguration {
    /// Default reporting level (`"error"`, `"warning"`, or `"note"`).
    pub level: String,
}

/// Gondeli property bag attached to a [`SarifRule`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifRuleProperties {
    /// Gondeli severity string.
    pub severity: String,
    /// Optional CWE identifier (omitted when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwe: Option<String>,
    /// Security classification tags (`["security"]` or `["security", "<cwe>"]`).
    pub tags: Vec<String>,
}

/// SARIF 2.1.0 `reportingDescriptor` entry inside `tool.driver.rules`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifRule {
    /// Stable rule identifier (e.g. `"CWE-121"`).
    pub id: String,
    /// Concise rule title.
    pub short_description: SarifMessage,
    /// Optional detailed rule description (omitted when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_description: Option<SarifMessage>,
    /// Default reporting configuration.
    pub default_configuration: SarifRuleConfiguration,
    /// Rule metadata properties.
    pub properties: SarifRuleProperties,
}

/// SARIF 2.1.0 `partialFingerprints` bag carrying the stable Gondeli finding ID.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifPartialFingerprints {
    /// Stable Gondeli finding identifier (`gondeliFindingId/v1`).
    #[serde(rename = "gondeliFindingId/v1")]
    pub gondeli_finding_id_v1: String,
}

/// SARIF 2.1.0 `artifactLocation` object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SarifArtifactLocation {
    /// Artifact URI.
    pub uri: String,
}

/// Gondeli hex address metadata attached to a [`SarifAddress`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifAddressProperties {
    /// Exact hexadecimal site address (`0x...`).
    pub address_hex: String,
    /// Numeric address-space identifier.
    pub space: u16,
    /// Exact hexadecimal enclosing function entry address (`0x...`).
    pub function_hex: String,
}

/// SARIF 2.1.0 `address` object attached to a [`SarifPhysicalLocation`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifAddress {
    /// Signed address offset (`-1` when above `i64::MAX`, e.g. high-half kernel addresses).
    pub absolute_address: i64,
    /// Qualified address string (`space:0x...`).
    pub fully_qualified_name: String,
    /// Address kind (`"instruction"`).
    pub kind: String,
    /// Exact hexadecimal address and space metadata.
    pub properties: SarifAddressProperties,
}

/// SARIF 2.1.0 `region` object with clamped 1-based line/column bounds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifPhysicalRegion {
    /// Clamped 1-based starting line number (`>= 1`).
    pub start_line: u32,
    /// Optional clamped 1-based starting column number (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_column: Option<u32>,
    /// Optional clamped 1-based ending line number (`>= start_line`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u32>,
    /// Optional clamped 1-based ending column number (`>= start_column` on same line).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_column: Option<u32>,
    /// Optional source snippet content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet: Option<SarifMessage>,
}

/// Optional property bag attached to a [`SarifPhysicalLocation`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifPhysicalLocationProperties {
    /// Source-code artifact URI when distinct from the binary artifact URI.
    pub source_artifact_uri: String,
}

/// SARIF 2.1.0 `physicalLocation` object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifPhysicalLocation {
    /// Binary artifact location URI.
    pub artifact_location: SarifArtifactLocation,
    /// Binary instruction address metadata.
    pub address: SarifAddress,
    /// Optional clamped source-code region overlay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<SarifPhysicalRegion>,
    /// Optional physical-location properties (e.g. `sourceArtifactUri`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub properties: Option<SarifPhysicalLocationProperties>,
}

/// SARIF 2.1.0 `location` wrapper.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifLocation {
    /// Physical location of the finding.
    pub physical_location: SarifPhysicalLocation,
}

/// Gondeli property bag attached to a [`SarifResult`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifResultProperties {
    /// Stable Gondeli finding ID.
    pub id: String,
    /// Honest [`crate::cwe::FindingFidelity`] tag (`"F0"`..`"F5"`).
    pub fidelity: String,
    /// Gondeli severity string.
    pub severity: String,
    /// Optional CWE identifier (serialized as `null` when absent).
    pub cwe: Option<String>,
    /// Optional structured witness payload (serialized as `null` when absent).
    pub witness: Option<SarifWitness>,
    /// Hexadecimal enclosing function entry address.
    pub func_addr: String,
    /// Hexadecimal finding site address.
    pub site_addr: String,
    /// Ordered evidence strings.
    pub evidence: Vec<String>,
}

/// SARIF 2.1.0 `result` entry inside `runs[0].results`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SarifResult {
    /// Rule identifier guaranteed to appear in `runs[0].tool.driver.rules`.
    pub rule_id: String,
    /// Zero-based index of the matching rule in `runs[0].tool.driver.rules`.
    pub rule_index: usize,
    /// SARIF reporting level (`"error"`, `"warning"`, or `"note"`).
    pub level: String,
    /// Human-readable finding message.
    pub message: SarifMessage,
    /// Partial fingerprints carrying `gondeliFindingId/v1`.
    pub partial_fingerprints: SarifPartialFingerprints,
    /// Ordered finding locations.
    pub locations: Vec<SarifLocation>,
    /// Gondeli-specific finding properties.
    pub properties: SarifResultProperties,
}

/// Convert `findings` into a deterministic, strongly-typed OASIS SARIF 2.1.0 [`SarifLog`].
///
/// Every `result.rule_id` is guaranteed to appear in `runs[0].tool.driver.rules` (sorted by
/// rule identifier), and each result carries `properties.{fidelity,cwe,witness}`.
#[must_use]
pub fn findings_to_sarif_log(
    tool_version: &str,
    binary_uri: &str,
    findings: &[Finding],
) -> SarifLog {
    findings_to_sarif_log_with_options(
        tool_version,
        binary_uri,
        findings,
        &SarifLogOptions::default(),
    )
}

/// Variant of [`findings_to_sarif_log`] accepting strongly-typed per-finding regions and witnesses.
#[must_use]
pub fn findings_to_sarif_log_with_options(
    tool_version: &str,
    binary_uri: &str,
    findings: &[Finding],
    options: &SarifLogOptions<'_>,
) -> SarifLog {
    let builtin_map: BTreeMap<String, CweRule> = builtin_cwe_rules()
        .into_iter()
        .map(|r| (r.id.clone(), r))
        .collect();

    let mut rule_map: BTreeMap<String, SarifRule> = BTreeMap::new();
    for finding in findings {
        let _entry = rule_map.entry(finding.rule_id.clone()).or_insert_with(|| {
            if let Some(builtin) = builtin_map.get(&finding.rule_id) {
                build_rule_descriptor(
                    &builtin.id,
                    &builtin.title,
                    Some(&builtin.description),
                    builtin.severity,
                    builtin.cwe.as_deref(),
                )
            } else {
                build_rule_descriptor(
                    &finding.rule_id,
                    &finding.title,
                    None,
                    finding.severity,
                    finding.cwe.as_deref(),
                )
            }
        });
    }

    let mut rule_indices: BTreeMap<String, usize> = BTreeMap::new();
    let mut rules: Vec<SarifRule> = Vec::with_capacity(rule_map.len());
    for (idx, (id, desc)) in rule_map.into_iter().enumerate() {
        let _prev = rule_indices.insert(id, idx);
        rules.push(desc);
    }

    let mut results: Vec<SarifResult> = Vec::with_capacity(findings.len());
    for finding in findings {
        let rule_index = rule_indices.get(&finding.rule_id).copied().unwrap_or(0);
        let witness = options
            .witnesses
            .and_then(|map| map.get(&finding.id))
            .filter(|w| !matches!(w, SarifWitness::Null))
            .cloned();
        let region_entry = options.regions.and_then(|map| map.get(&finding.id));
        results.push(build_result(
            binary_uri,
            finding,
            rule_index,
            witness,
            region_entry,
        ));
    }

    SarifLog {
        schema: SARIF_SCHEMA_URL.to_string(),
        version: SARIF_VERSION.to_string(),
        runs: vec![SarifRun {
            tool: SarifTool {
                driver: SarifDriver {
                    name: SARIF_DRIVER_NAME.to_string(),
                    version: tool_version.to_string(),
                    rules,
                },
            },
            results,
        }],
    }
}

/// Convert `findings` directly into a deterministic OASIS SARIF 2.1.0 JSON string.
pub fn findings_to_sarif_json(
    tool_version: &str,
    binary_uri: &str,
    findings: &[Finding],
) -> Result<String, QueryError> {
    findings_to_sarif_log(tool_version, binary_uri, findings).to_json_string()
}

/// Variant of [`findings_to_sarif_json`] accepting strongly-typed [`SarifLogOptions`].
pub fn findings_to_sarif_json_with_options(
    tool_version: &str,
    binary_uri: &str,
    findings: &[Finding],
    options: &SarifLogOptions<'_>,
) -> Result<String, QueryError> {
    findings_to_sarif_log_with_options(tool_version, binary_uri, findings, options).to_json_string()
}

const fn severity_to_sarif_level(severity: Severity) -> &'static str {
    match severity {
        Severity::Critical | Severity::High => "error",
        Severity::Medium => "warning",
        Severity::Low | Severity::Info => "note",
    }
}

fn build_rule_descriptor(
    id: &str,
    title: &str,
    description: Option<&str>,
    severity: Severity,
    cwe: Option<&str>,
) -> SarifRule {
    let mut tags = vec![SARIF_SECURITY_TAG.to_string()];
    if let Some(cwe_id) = cwe {
        tags.push(cwe_id.to_string());
    }
    SarifRule {
        id: id.to_string(),
        short_description: SarifMessage::new(title),
        full_description: description.map(SarifMessage::new),
        default_configuration: SarifRuleConfiguration {
            level: severity_to_sarif_level(severity).to_string(),
        },
        properties: SarifRuleProperties {
            severity: severity.to_string(),
            cwe: cwe.map(str::to_string),
            tags,
        },
    }
}

fn build_result(
    binary_uri: &str,
    finding: &Finding,
    rule_index: usize,
    witness: Option<SarifWitness>,
    region_entry: Option<&SarifSourceRegion>,
) -> SarifResult {
    // SARIF 2.1.0 `address.absoluteAddress` is a signed integer >= -1 (`-1` when unknown or
    // above `i64::MAX`, e.g. high-half kernel virtual addresses). The exact hex value is always
    // recorded inside `address.properties.addressHex`.
    let absolute_address = i64::try_from(finding.site_addr.offset).unwrap_or(-1);
    let address = SarifAddress {
        absolute_address,
        fully_qualified_name: finding.site_addr.to_string(),
        kind: SARIF_ADDRESS_KIND.to_string(),
        properties: SarifAddressProperties {
            address_hex: format!("{:#x}", finding.site_addr.offset),
            space: finding.site_addr.space.0,
            function_hex: format!("{:#x}", finding.func_addr.offset),
        },
    };

    let (region, physical_props) = match region_entry {
        Some(entry) => {
            let props =
                (entry.source_uri != binary_uri && !entry.source_uri.is_empty()).then(|| {
                    SarifPhysicalLocationProperties {
                        source_artifact_uri: entry.source_uri.clone(),
                    }
                });
            (Some(build_region(&entry.region)), props)
        }
        None => (None, None),
    };

    let physical_location = SarifPhysicalLocation {
        artifact_location: SarifArtifactLocation {
            uri: binary_uri.to_string(),
        },
        address,
        region,
        properties: physical_props,
    };

    SarifResult {
        rule_id: finding.rule_id.clone(),
        rule_index,
        level: severity_to_sarif_level(finding.severity).to_string(),
        message: SarifMessage::new(&finding.message),
        partial_fingerprints: SarifPartialFingerprints {
            gondeli_finding_id_v1: finding.id.clone(),
        },
        locations: vec![SarifLocation { physical_location }],
        properties: SarifResultProperties {
            id: finding.id.clone(),
            fidelity: finding.fidelity.to_string(),
            severity: finding.severity.to_string(),
            cwe: finding.cwe.clone(),
            witness,
            func_addr: format!("{:#x}", finding.func_addr.offset),
            site_addr: format!("{:#x}", finding.site_addr.offset),
            evidence: finding.evidence.clone(),
        },
    }
}

fn build_region(region: &SarifRegion) -> SarifPhysicalRegion {
    let start_line = region.start_line.max(1);
    let start_column = region.start_column.map(|c| c.max(1));
    let end_line = region.end_line.map(|e| e.max(start_line));
    let end_column = region.end_column.map(|end_col| {
        let mut ec = end_col.max(1);
        if end_line.unwrap_or(start_line) == start_line
            && let Some(sc) = start_column
        {
            ec = ec.max(sc);
        }
        ec
    });
    SarifPhysicalRegion {
        start_line,
        start_column,
        end_line,
        end_column,
        snippet: region.snippet.as_deref().map(SarifMessage::new),
    }
}

/// Legacy compatibility options for [`findings_to_sarif_with_options`]; prefer [`SarifLogOptions`].
#[derive(Clone, Debug, Default)]
pub struct SarifOptions<'a> {
    /// Optional serialized witness payloads keyed by [`Finding::id`].
    pub witnesses: Option<&'a BTreeMap<String, SarifLegacyValue>>,
    /// Optional `(source_uri, region)` overlays keyed by [`Finding::id`].
    pub regions: Option<&'a BTreeMap<String, (String, SarifRegion)>>,
}

/// Legacy compatibility shim returning untyped JSON; prefer [`findings_to_sarif_log`].
#[must_use]
pub fn findings_to_sarif(
    tool_version: &str,
    binary_uri: &str,
    findings: &[Finding],
) -> SarifLegacyValue {
    let log = findings_to_sarif_log(tool_version, binary_uri, findings);
    match serde_json::to_value(&log) {
        Ok(val) => val,
        Err(_err) => SarifLegacyValue::Null,
    }
}

/// Legacy compatibility shim returning untyped JSON; prefer [`findings_to_sarif_log_with_options`].
#[must_use]
pub fn findings_to_sarif_with_options(
    tool_version: &str,
    binary_uri: &str,
    findings: &[Finding],
    options: &SarifOptions<'_>,
) -> SarifLegacyValue {
    let typed_witnesses: Option<BTreeMap<String, SarifWitness>> = options.witnesses.map(|map| {
        map.iter()
            .map(|(k, v)| (k.clone(), witness_from_json_value(v, 0)))
            .collect()
    });
    let typed_regions: Option<BTreeMap<String, SarifSourceRegion>> = options.regions.map(|map| {
        map.iter()
            .map(|(k, (uri, region))| {
                (
                    k.clone(),
                    SarifSourceRegion {
                        source_uri: uri.clone(),
                        region: region.clone(),
                    },
                )
            })
            .collect()
    });
    let typed_opts = SarifLogOptions {
        witnesses: typed_witnesses.as_ref(),
        regions: typed_regions.as_ref(),
    };
    let log = findings_to_sarif_log_with_options(tool_version, binary_uri, findings, &typed_opts);
    match serde_json::to_value(&log) {
        Ok(val) => val,
        Err(_err) => SarifLegacyValue::Null,
    }
}

fn witness_from_json_value(value: &SarifLegacyValue, depth: usize) -> SarifWitness {
    if depth >= MAX_WITNESS_DEPTH {
        return SarifWitness::Null;
    }
    match value {
        SarifLegacyValue::Null => SarifWitness::Null,
        SarifLegacyValue::Bool(b) => SarifWitness::Bool(*b),
        SarifLegacyValue::Number(n) => {
            if let Some(i) = n.as_i64() {
                SarifWitness::Int(i)
            } else if let Some(u) = n.as_u64() {
                SarifWitness::Uint(u)
            } else if let Some(f) = n.as_f64().filter(|v| v.is_finite()) {
                SarifWitness::Float(f)
            } else {
                SarifWitness::Null
            }
        }
        SarifLegacyValue::String(s) => SarifWitness::Str(s.clone()),
        SarifLegacyValue::Array(items) => SarifWitness::List(
            items
                .iter()
                .map(|item| witness_from_json_value(item, depth + 1))
                .collect(),
        ),
        SarifLegacyValue::Object(map) => SarifWitness::Map(
            map.iter()
                .map(|(k, v)| (k.clone(), witness_from_json_value(v, depth + 1)))
                .collect(),
        ),
    }
}
