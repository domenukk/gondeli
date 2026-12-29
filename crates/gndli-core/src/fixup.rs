//! Structured loader/specification fixup requests, decode-problem reports, and resolutions.
//!
//! Shared across Layer 0–5 crates so inner analysis agents can report decode or loading defects
//! and coordinate atomic reload barriers without depending on higher layers.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::ProgramError;
use crate::id::{
    AddrRange, Address, AddressSpaceId, ArchId, Confidence, Endianness, FuncId, Provenance,
    RevisionId,
};
use crate::memory::Perms;

/// Unique monotonic identifier for a loader fixup, spec fixup, or decode-problem report.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct FixupId(pub u64);

impl FixupId {
    /// Return the underlying raw `u64` identifier.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl fmt::Display for FixupId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fixup#{}", self.0)
    }
}

/// Requested mutation to how a binary target is loaded or transformed into [`crate::ProgramDb`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoaderFixupKind {
    /// Rebase the loaded image (or a specific address space) to `new_base`.
    Rebase {
        /// Target address space (typically [`crate::DEFAULT_RAM_SPACE`]).
        space: AddressSpaceId,
        /// New base offset in `space`.
        new_base: u64,
    },
    /// Map an additional non-overlapping memory segment.
    AddSegment {
        /// Human-readable segment name.
        name: String,
        /// Half-open virtual address range `[start, end)`.
        range: AddrRange,
        /// Memory protection permissions.
        perms: Perms,
        /// Optional starting byte offset inside the raw input image.
        file_offset: Option<u64>,
        /// Optional inline initialized bytes (takes precedence over `file_offset` when non-empty).
        #[serde(default)]
        bytes: Vec<u8>,
        /// Whether bytes past initialized data read as zero.
        #[serde(default = "default_true")]
        zero_fill: bool,
    },
    /// Apply a named payload transformation stage before reloading.
    ApplyTransform {
        /// Transform identifier (e.g., `"xor"`, `"zlib"`, `"upx"`, `"uf2"`, `"uimage"`,
        /// `"esp_idf"`, `"fit"`, `"ihex"`, `"srec"`, `"slice"`).
        transform: String,
        /// Optional raw byte argument (e.g., repeating XOR key).
        #[serde(default)]
        key: Vec<u8>,
        /// Optional deterministic key-value parameters (e.g., `max_bytes`, `offset`, `len`).
        #[serde(default)]
        params: BTreeMap<String, String>,
    },
    /// Override the detected target architecture and optional byte order.
    OverrideArch {
        /// Replacement architecture identifier.
        arch: ArchId,
        /// Optional replacement byte order.
        endian: Option<Endianness>,
    },
    /// Unpack or decompress a packed region into memory.
    UnpackRegion {
        /// Source packed range.
        source: AddrRange,
        /// Optional destination start address (defaults to `source.start_addr()`).
        dest: Option<Address>,
        /// Transform identifier (e.g., `"upx"`, `"zlib"`, `"fit"`, `"xor"`, `"lua"`).
        transform: String,
        /// Hard upper bound on unpacked output length in bytes.
        max_bytes: u64,
        /// Optional raw byte argument (e.g., repeating XOR key).
        #[serde(default)]
        key: Vec<u8>,
        /// Optional deterministic key-value parameters (e.g., `offset`, `len`, `source`).
        #[serde(default)]
        params: BTreeMap<String, String>,
    },
    /// Seed an additional executable entry point (and optional function/symbol name).
    AddEntryPoint {
        /// Entry-point address.
        addr: Address,
        /// Optional symbol/function name.
        name: Option<String>,
    },
}

const fn default_true() -> bool {
    true
}

impl LoaderFixupKind {
    /// Validate basic structural invariants of this loader fixup action.
    pub fn validate(&self) -> Result<(), ProgramError> {
        match self {
            Self::Rebase { .. } | Self::OverrideArch { .. } | Self::AddEntryPoint { .. } => Ok(()),
            Self::AddSegment {
                name, range, bytes, ..
            } => {
                if name.is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "AddSegment requires a non-empty segment name".to_string(),
                    ));
                }
                range.validate()?;
                if range.is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "AddSegment requires a non-empty address range".to_string(),
                    ));
                }
                if (bytes.len() as u64) > range.len() {
                    return Err(ProgramError::InvalidFixup(
                        "AddSegment inline bytes exceed target range length".to_string(),
                    ));
                }
                Ok(())
            }
            Self::ApplyTransform { transform, .. } => {
                if transform.trim().is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "ApplyTransform requires a non-empty transform identifier".to_string(),
                    ));
                }
                Ok(())
            }
            Self::UnpackRegion {
                source,
                transform,
                max_bytes,
                ..
            } => {
                source.validate()?;
                if source.is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "UnpackRegion requires a non-empty source range".to_string(),
                    ));
                }
                if transform.trim().is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "UnpackRegion requires a non-empty transform identifier".to_string(),
                    ));
                }
                if *max_bytes == 0 {
                    return Err(ProgramError::InvalidFixup(
                        "UnpackRegion requires max_bytes > 0".to_string(),
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Request submitted to a loader/steward barrier to amend image loading parameters and reload.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LoaderFixupRequest {
    /// Request identifier (may be `FixupId(0)` prior to queue assignment).
    pub id: FixupId,
    /// Optional target identifier in multi-binary SoC workspaces.
    #[serde(default)]
    pub target_id: Option<String>,
    /// Requested loader mutation.
    pub kind: LoaderFixupKind,
    /// Human-readable justification for the fixup.
    pub reason: String,
    /// Addresses providing supporting evidence (e.g., failing jump/call targets).
    #[serde(default)]
    pub evidence_addrs: Vec<Address>,
    /// Identifier of the agent, user, or subsystem requesting the fixup.
    pub requested_by: String,
    /// Confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
    /// Optional full provenance metadata.
    #[serde(default)]
    pub provenance: Option<Provenance>,
}

impl LoaderFixupRequest {
    /// Validate invariants of this request and its underlying [`LoaderFixupKind`].
    pub fn validate(&self) -> Result<(), ProgramError> {
        if let Some(tid) = &self.target_id {
            let _tid = crate::soc::TargetId::new(tid.as_str())?;
        }
        self.confidence.validate()?;
        if let Some(prov) = &self.provenance {
            prov.confidence.validate()?;
        }
        self.kind.validate()
    }
}

/// Requested amendment to an ISA specification, overlay, or decoder context.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecFixupKind {
    /// Propose a missing or custom instruction constructor and semantics snippet.
    AddInstruction {
        /// Target instruction mnemonic.
        mnemonic: String,
        /// Hex-encoded sample instruction encoding (or bitpattern).
        encoding_hex: String,
        /// Clean-room SLEIGH/P-code semantics snippet.
        semantics: String,
    },
    /// Attach or patch a SLEIGH specification overlay snippet for a language ID.
    PatchSleighOverlay {
        /// Language identifier (e.g., `"ARM:LE:32:Cortex"`).
        language_id: String,
        /// Clean-room `.slaspec` overlay text.
        slaspec_snippet: String,
    },
    /// Register a `<callfixup>` snippet for a target stub/function address.
    AddCallFixup {
        /// Target stub or function address.
        target: Address,
        /// Unique fixup name.
        fixup_name: String,
        /// Clean-room P-code replacement snippet.
        pcode_snippet: String,
    },
    /// Paint decoder context bits across a half-open range (e.g., ARM/Thumb `TMode`).
    OverrideContext {
        /// Half-open range over which the override applies.
        range: AddrRange,
        /// Bitmask selecting overridden context bits.
        mask: [u32; 4],
        /// Override values applied where `mask` bits are set.
        value: [u32; 4],
    },
    /// Declare a register alias mapping (e.g., coprocessor/vendor CSR name).
    RegisterAlias {
        /// Alias register name.
        alias: String,
        /// Canonical architectural register name.
        canonical: String,
        /// Width in bytes (`> 0`).
        size_bytes: u32,
    },
    /// Patch a single constructor's semantics (and optional display) inside the active `SpecModel`.
    PatchConstructor {
        /// Optional sub-table name (`None` or empty targets the root `instruction` table).
        #[serde(default)]
        table: Option<String>,
        /// Bit/context pattern expression (after `is`) identifying the constructor.
        match_pattern: String,
        /// Optional replacement display template (preserves existing display when `None`).
        #[serde(default)]
        display: Option<String>,
        /// Replacement P-Code semantic body (inside `{ ... }`).
        action: String,
        /// Optional mnemonic hint used for disambiguation or lookup when patching a constructor.
        #[serde(default)]
        mnemonic: Option<String>,
    },
}

impl SpecFixupKind {
    /// Validate basic structural invariants of this specification fixup action.
    pub fn validate(&self) -> Result<(), ProgramError> {
        match self {
            Self::AddInstruction {
                mnemonic,
                encoding_hex,
                ..
            } => {
                if mnemonic.trim().is_empty() || encoding_hex.trim().is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "AddInstruction requires non-empty mnemonic and encoding_hex".to_string(),
                    ));
                }
                Ok(())
            }
            Self::PatchSleighOverlay {
                language_id,
                slaspec_snippet,
            } => {
                if language_id.trim().is_empty() || slaspec_snippet.trim().is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "PatchSleighOverlay requires non-empty language_id and slaspec_snippet"
                            .to_string(),
                    ));
                }
                Ok(())
            }
            Self::AddCallFixup { fixup_name, .. } => {
                if fixup_name.trim().is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "AddCallFixup requires a non-empty fixup_name".to_string(),
                    ));
                }
                Ok(())
            }
            Self::OverrideContext { range, .. } => {
                range.validate()?;
                if range.is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "OverrideContext requires a non-empty range".to_string(),
                    ));
                }
                Ok(())
            }
            Self::RegisterAlias {
                alias,
                canonical,
                size_bytes,
            } => {
                if alias.trim().is_empty() || canonical.trim().is_empty() || *size_bytes == 0 {
                    return Err(ProgramError::InvalidFixup(
                        "RegisterAlias requires non-empty names and size_bytes > 0".to_string(),
                    ));
                }
                Ok(())
            }
            Self::PatchConstructor { match_pattern, .. } => {
                if match_pattern.trim().is_empty() {
                    return Err(ProgramError::InvalidFixup(
                        "PatchConstructor requires a non-empty match_pattern".to_string(),
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Request submitted to a specification-synthesis / steward barrier to patch ISA decoding.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpecFixupRequest {
    /// Request identifier (may be `FixupId(0)` prior to queue assignment).
    pub id: FixupId,
    /// Optional target identifier in multi-binary SoC workspaces.
    #[serde(default)]
    pub target_id: Option<String>,
    /// Optional target SLEIGH language identifier.
    #[serde(default)]
    pub language_id: Option<String>,
    /// Requested specification amendment.
    pub kind: SpecFixupKind,
    /// Human-readable justification for the fixup.
    pub reason: String,
    /// Optional sample instruction address where the issue was observed.
    #[serde(default)]
    pub sample_addr: Option<Address>,
    /// Optional raw sample instruction bytes.
    #[serde(default)]
    pub sample_bytes: Vec<u8>,
    /// Identifier of the agent, user, or subsystem requesting the fixup.
    pub requested_by: String,
    /// Confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

impl SpecFixupRequest {
    /// Validate invariants of this request and its underlying [`SpecFixupKind`].
    pub fn validate(&self) -> Result<(), ProgramError> {
        if let Some(tid) = &self.target_id {
            let _tid = crate::soc::TargetId::new(tid.as_str())?;
        }
        self.confidence.validate()?;
        self.kind.validate()
    }
}

/// Category of instruction-decoding or image-loading anomaly reported during analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeProblemKind {
    /// Decoder encountered an unrecognized or vendor-specific opcode.
    UnknownOpcode,
    /// Instruction encoding violated ISA bitfield invariants.
    InvalidEncoding,
    /// Control-flow transfer points into unmapped memory.
    UnmappedTarget,
    /// Instruction address is not aligned to the ISA's minimum quantum.
    MisalignedInstruction,
    /// Pointer tables or branch targets indicate an incorrect base load address.
    BadBaseAddress,
    /// Byte patterns indicate mismatched architecture or endianness.
    WrongEndianOrArch,
    /// Region exhibits high entropy or container magic suggesting packing/encryption.
    PackedOrEncrypted,
    /// Decoder context register mismatch (e.g., ARM vs Thumb mode).
    ContextMismatch,
    /// Instruction encoding ran past the end of a mapped segment.
    TruncatedInstruction,
    /// Unclassified decode or loading problem.
    Other,
    /// Execution encountered an unmodeled `CALLOTHER` user-defined P-Code operation.
    UnmodeledUserOp,
}

/// Diagnostic report emitted by an inner worker when decoding or lifting encounters an anomaly.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DecodeProblemReport {
    /// Report identifier (may be `FixupId(0)` prior to queue assignment).
    pub id: FixupId,
    /// Optional target identifier in multi-binary SoC workspaces.
    #[serde(default)]
    pub target_id: Option<String>,
    /// Address where the decode problem occurred.
    pub addr: Address,
    /// Optional enclosing function identifier.
    #[serde(default)]
    pub func_id: Option<FuncId>,
    /// Raw bytes sampled at `addr`.
    #[serde(default)]
    pub raw_bytes: Vec<u8>,
    /// Problem classification.
    pub kind: DecodeProblemKind,
    /// Human-readable description of the observed failure.
    pub detail: String,
    /// Optional suggested loader fixup.
    #[serde(default)]
    pub suggested_loader_fixup: Option<LoaderFixupKind>,
    /// Optional suggested specification fixup.
    #[serde(default)]
    pub suggested_spec_fixup: Option<SpecFixupKind>,
    /// Identifier of the reporting worker or subsystem.
    pub reported_by: String,
}

/// Lifecycle state of a submitted loader or specification fixup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FixupStatus {
    /// Queued and awaiting steward-barrier review.
    Pending,
    /// Currently undergoing validation/probe checks.
    Validating,
    /// Validated and atomically committed to [`crate::ProgramDb`].
    Applied,
    /// Rejected during validation or policy review.
    Rejected,
    /// Superseded by another applied fixup.
    Superseded,
}

/// Outcome emitted after evaluating or applying a fixup request at a steward barrier.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FixupResolution {
    /// Identifier of the resolved fixup request.
    pub id: FixupId,
    /// Resulting lifecycle status.
    pub status: FixupStatus,
    /// Concise deterministic explanation of the decision or validation result.
    pub summary: String,
    /// Database revision prior to applying the fixup (if inspected).
    #[serde(default)]
    pub base_revision: Option<RevisionId>,
    /// Database revision committed after applying the fixup (when [`FixupStatus::Applied`]).
    #[serde(default)]
    pub new_revision: Option<RevisionId>,
    /// Functions whose cached IR/decompilation were invalidated by this fixup.
    #[serde(default)]
    pub invalidated_funcs: Vec<FuncId>,
    /// Previously blocked functions now eligible for scheduling.
    #[serde(default)]
    pub unblocked_funcs: Vec<FuncId>,
    /// Identifier of the steward/agent that recorded this resolution.
    pub resolved_by: String,
}

impl FixupResolution {
    /// Construct a [`FixupStatus::Pending`] resolution record.
    #[must_use]
    pub fn pending(id: FixupId, summary: impl Into<String>) -> Self {
        Self {
            id,
            status: FixupStatus::Pending,
            summary: summary.into(),
            base_revision: None,
            new_revision: None,
            invalidated_funcs: Vec::new(),
            unblocked_funcs: Vec::new(),
            resolved_by: String::new(),
        }
    }

    /// Construct a [`FixupStatus::Applied`] resolution record.
    #[must_use]
    pub fn applied(
        id: FixupId,
        summary: impl Into<String>,
        base_revision: RevisionId,
        new_revision: RevisionId,
        resolved_by: impl Into<String>,
    ) -> Self {
        Self {
            id,
            status: FixupStatus::Applied,
            summary: summary.into(),
            base_revision: Some(base_revision),
            new_revision: Some(new_revision),
            invalidated_funcs: Vec::new(),
            unblocked_funcs: Vec::new(),
            resolved_by: resolved_by.into(),
        }
    }

    /// Construct a [`FixupStatus::Rejected`] resolution record.
    #[must_use]
    pub fn rejected(
        id: FixupId,
        summary: impl Into<String>,
        resolved_by: impl Into<String>,
    ) -> Self {
        Self {
            id,
            status: FixupStatus::Rejected,
            summary: summary.into(),
            base_revision: None,
            new_revision: None,
            invalidated_funcs: Vec::new(),
            unblocked_funcs: Vec::new(),
            resolved_by: resolved_by.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id::DEFAULT_RAM_SPACE;
    use alloc::vec;

    #[test]
    fn loader_and_spec_fixup_validation_and_roundtrip() {
        let req = LoaderFixupRequest {
            id: FixupId(1),
            target_id: Some("ap-bl31".to_string()),
            kind: LoaderFixupKind::Rebase {
                space: DEFAULT_RAM_SPACE,
                new_base: 0x0800_0000,
            },
            reason: "vector table points into 0x0800_0000".to_string(),
            evidence_addrs: vec![Address::new(DEFAULT_RAM_SPACE, 0x4)],
            requested_by: "worker-1".to_string(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        };
        assert!(req.validate().is_ok());

        let bytes = postcard::to_allocvec(&req).expect("encode");
        let dec: LoaderFixupRequest = postcard::from_bytes(&bytes).expect("decode");
        assert_eq!(dec, req);

        let bad_seg = LoaderFixupKind::AddSegment {
            name: String::new(),
            range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x100).expect("r"),
            perms: Perms::RW,
            file_offset: None,
            bytes: Vec::new(),
            zero_fill: true,
        };
        assert!(bad_seg.validate().is_err());

        let bad_unpack = LoaderFixupKind::UnpackRegion {
            source: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x10).expect("r"),
            dest: None,
            transform: "zlib".to_string(),
            max_bytes: 0,
            key: Vec::new(),
            params: BTreeMap::new(),
        };
        assert!(bad_unpack.validate().is_err());

        let spec = SpecFixupRequest {
            id: FixupId(2),
            target_id: None,
            language_id: Some("ARM:LE:32:Cortex".to_string()),
            kind: SpecFixupKind::OverrideContext {
                range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x40).expect("r"),
                mask: [1, 0, 0, 0],
                value: [1, 0, 0, 0],
            },
            reason: "Thumb entry".to_string(),
            sample_addr: Some(Address::new(DEFAULT_RAM_SPACE, 0x1000)),
            sample_bytes: vec![0x70, 0x47],
            requested_by: "worker-1".to_string(),
            confidence: Confidence::new_clamped(8_500),
        };
        assert!(spec.validate().is_ok());

        let res = FixupResolution::applied(
            FixupId(1),
            "rebased",
            RevisionId::default(),
            RevisionId {
                seq: 1,
                digest: [0xaa; 32],
            },
            "steward",
        );
        assert_eq!(res.status, FixupStatus::Applied);

        let patch = SpecFixupKind::PatchConstructor {
            table: None,
            match_pattern: "op=0x10".to_string(),
            display: Some("ADDI r0, imm".to_string()),
            action: "r0 = r0 + imm;".to_string(),
            mnemonic: Some("ADDI".to_string()),
        };
        assert!(patch.validate().is_ok());
        let pbytes = postcard::to_allocvec(&patch).expect("encode patch");
        let pdec: SpecFixupKind = postcard::from_bytes(&pbytes).expect("decode patch");
        assert_eq!(pdec, patch);
        let bad_patch = SpecFixupKind::PatchConstructor {
            table: None,
            match_pattern: "   ".to_string(),
            display: None,
            action: "r0 = 0;".to_string(),
            mnemonic: None,
        };
        assert!(bad_patch.validate().is_err());
    }
}
