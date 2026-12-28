//! Non-circular L0/L1/L2 recompilation verifier ([`VerifyRecompEngine`]), `.note.gondeli` ELF
//! note encoder/decoder, `provenance.json` metadata, external QEMU oracle hook, and symbolic
//! MMIO peripheral recorder.
//!
//! All host compilation and candidate execution runs strictly inside Linux `bubblewrap`
//! (`bwrap`) masking `/usr/local`, denied when `secure == true` or
//! `DecompilePolicy::Forbidden`, and fail-closed whenever `bwrap` or the compiler is absent.

#[cfg(not(target_arch = "wasm32"))]
use core::fmt::Write as _;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Component, Path, PathBuf};

use gndli_core::Address;
#[cfg(not(target_arch = "wasm32"))]
use gndli_core::{DecompilePolicy, RevisionId};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;
#[cfg(not(target_arch = "wasm32"))]
use crate::source_mount::MAX_SOURCE_BYTES;
#[cfg(not(target_arch = "wasm32"))]
use crate::source_mount_bwrap::{
    DEFAULT_BWRAP_TIMEOUT_MS, TempDirGuard, assemble_bwrap_args, exec_bwrap_plan,
    read_bounded_regular_file, resolve_bwrap_path, validate_extra_ro_bind, validate_real_dir,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::store_io::DEFAULT_MAX_STORE_BYTES;
#[cfg(not(target_arch = "wasm32"))]
use crate::verify::Rung;
use crate::verify::{RungOutcome, RungStatus};

/// ELF note owner string embedded in `.note.gondeli` (NUL-terminated 8-byte header field).
pub const GONDELI_ELF_NOTE_NAME: &str = "GONDELI";

/// ELF note type tag (`"GNDL"` = `0x474e_444c`) for `.note.gondeli`.
pub const GONDELI_ELF_NOTE_TYPE: u32 = 0x474e_444c;

/// Maximum accepted decoded `.note.gondeli` payload size (`1 MiB`).
pub const MAX_ELF_NOTE_BYTES: usize = 1024 * 1024;

/// Maximum MMIO events retained inside a single [`MmioRecorder`].
pub const MAX_MMIO_EVENTS: usize = 65_536;

/// Compilation profile controlling compiler flags during L1 recompilation.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum BuildProfile {
    /// Faithful C11 recompilation preserving wrapping signed arithmetic and raw-pointer aliasing.
    #[default]
    Faithful,
    /// Strict ISO C11 (`-std=c11 -Wall -Wextra -Werror -pedantic`).
    StrictIsoC11,
    /// Rust Edition 2024 (`rustc --edition=2024 -O`).
    Rust2024,
}

impl BuildProfile {
    /// Return the default compiler flags for this profile.
    #[must_use]
    pub const fn compiler_flags(self) -> &'static [&'static str] {
        match self {
            Self::Faithful => &[
                "-std=gnu11",
                "-O2",
                "-fwrapv",
                "-fno-strict-aliasing",
                "-fno-delete-null-pointer-checks",
                "-Wno-unused-function",
                "-Wno-unused-variable",
            ],
            Self::StrictIsoC11 => &[
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-fwrapv",
                "-fno-strict-aliasing",
            ],
            Self::Rust2024 => &["--edition=2024", "-O"],
        }
    }

    /// Canonical source file extension for this profile.
    #[must_use]
    pub const fn source_filename(self) -> &'static str {
        match self {
            Self::Faithful | Self::StrictIsoC11 => "unit.c",
            Self::Rust2024 => "unit.rs",
        }
    }
}

/// Deterministic `provenance.json` metadata emitted by [`VerifyRecompEngine`] and stored inside
/// `.note.gondeli`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecompProvenance {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Emitting crate identifier (`"gndli-query"`).
    pub tool: String,
    /// Crate version string.
    pub tool_version: String,
    /// Compilation profile used.
    pub profile: BuildProfile,
    /// Lowercase hex BLAKE3 digest of the recompiled source text.
    pub source_blake3: String,
    /// Optional lowercase hex BLAKE3 digest of the compiled candidate ELF.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binary_blake3: Option<String>,
    /// `ProgramDb` revision sequence number.
    pub revision_seq: u64,
    /// Lowercase hex `ProgramDb` revision digest.
    pub revision_digest: String,
    /// `true` iff a verified F0 outcome was supplied and passed.
    pub f0_passed: bool,
    /// `true` iff L1 whole-TU compilation succeeded inside `bwrap`.
    pub l1_compiled: bool,
    /// `true` iff L2 differential execution ran `>= 1` case and all matched.
    pub l2_matched: bool,
    /// `true` when source carried `unverified_source` (forces `Inconclusive`).
    pub unverified_source: bool,
    /// Compiler label recorded in provenance (basename/profile, never a host home path).
    pub compiler: String,
    /// Sandbox isolation mode identifier (`"bwrap-unshare-all"`).
    pub sandboxing: String,
}

/// Encode `provenance` as a canonical 4-byte-aligned ELF `Elf_Nhdr` `.note.gondeli` blob.
pub fn encode_gondeli_elf_note(
    provenance: &RecompProvenance,
    big_endian: bool,
) -> Result<Vec<u8>, QueryError> {
    let desc = serde_json::to_vec(provenance)
        .map_err(|err| QueryError::CodecError(format!("serialize provenance: {err}")))?;
    if desc.len() > MAX_ELF_NOTE_BYTES {
        return Err(QueryError::CodecError(format!(
            "provenance JSON size {} exceeds limit {MAX_ELF_NOTE_BYTES}",
            desc.len()
        )));
    }
    let name_bytes = b"GONDELI\0";
    let namesz = name_bytes.len() as u32;
    let descsz = desc.len() as u32;
    let name_pad = align4_pad(name_bytes.len());
    let desc_pad = align4_pad(desc.len());
    let mut out = Vec::with_capacity(12 + name_bytes.len() + name_pad + desc.len() + desc_pad);
    let write_u32 = |dst: &mut Vec<u8>, v: u32| {
        if big_endian {
            dst.extend_from_slice(&v.to_be_bytes());
        } else {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    };
    write_u32(&mut out, namesz);
    write_u32(&mut out, descsz);
    write_u32(&mut out, GONDELI_ELF_NOTE_TYPE);
    out.extend_from_slice(name_bytes);
    out.resize(out.len() + name_pad, 0);
    out.extend_from_slice(&desc);
    out.resize(out.len() + desc_pad, 0);
    Ok(out)
}

/// Decode and strictly validate a `.note.gondeli` ELF note blob produced by
/// [`encode_gondeli_elf_note`].
pub fn decode_gondeli_elf_note(
    bytes: &[u8],
    big_endian: bool,
) -> Result<RecompProvenance, QueryError> {
    if bytes.len() < 12 {
        return Err(QueryError::CodecError(format!(
            "truncated .note.gondeli: {} bytes (need >= 12)",
            bytes.len()
        )));
    }
    let read_u32 = |off: usize| -> u32 {
        let arr = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        if big_endian {
            u32::from_be_bytes(arr)
        } else {
            u32::from_le_bytes(arr)
        }
    };
    let namesz = read_u32(0) as usize;
    let descsz = read_u32(4) as usize;
    let note_type = read_u32(8);
    if note_type != GONDELI_ELF_NOTE_TYPE {
        return Err(QueryError::CodecError(format!(
            "unexpected ELF note type {note_type:#010x} (expected {GONDELI_ELF_NOTE_TYPE:#010x})"
        )));
    }
    if descsz > MAX_ELF_NOTE_BYTES {
        return Err(QueryError::CodecError(format!(
            ".note.gondeli desc size {descsz} exceeds limit {MAX_ELF_NOTE_BYTES}"
        )));
    }
    let expected_name = b"GONDELI\0";
    if namesz != expected_name.len() {
        return Err(QueryError::CodecError(format!(
            "unexpected .note.gondeli namesz {namesz}"
        )));
    }
    let name_padded = namesz + align4_pad(namesz);
    let desc_padded = descsz + align4_pad(descsz);
    let total = 12usize
        .checked_add(name_padded)
        .and_then(|v| v.checked_add(desc_padded))
        .ok_or_else(|| QueryError::CodecError(".note.gondeli length overflow".to_string()))?;
    if bytes.len() != total {
        return Err(QueryError::CodecError(format!(
            ".note.gondeli size mismatch: expected {total}, got {}",
            bytes.len()
        )));
    }
    if &bytes[12..12 + namesz] != expected_name {
        return Err(QueryError::CodecError(
            "invalid .note.gondeli owner name".to_string(),
        ));
    }
    let desc_start = 12 + name_padded;
    if !bytes[desc_start + descsz..total].iter().all(|&b| b == 0) {
        return Err(QueryError::CodecError(
            "non-zero trailing alignment padding in .note.gondeli".to_string(),
        ));
    }
    let desc = &bytes[desc_start..desc_start + descsz];
    let prov: RecompProvenance = serde_json::from_slice(desc)
        .map_err(|err| QueryError::CodecError(format!("decode .note.gondeli JSON: {err}")))?;
    if prov.schema_version != 1 {
        return Err(QueryError::CodecError(format!(
            "unsupported .note.gondeli schema_version {} (expected 1)",
            prov.schema_version
        )));
    }
    Ok(prov)
}

const fn align4_pad(len: usize) -> usize {
    (4 - (len & 3)) & 3
}

/// Single recorded concrete or symbolic MMIO access during verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MmioRecordEvent {
    /// Monotonic sequence number (`0, 1, ...`).
    pub seq: u64,
    /// Guest MMIO register address.
    pub addr: Address,
    /// Access width in bytes.
    pub size: u32,
    /// `true` for a write, `false` for a read.
    pub is_write: bool,
    /// Concrete value (or `0` when symbolic without concrete witness).
    pub value: u64,
    /// `true` when the accessed value was symbolic/unconstrained.
    pub is_symbolic: bool,
}

/// Bounded deterministic recorder for concrete/symbolic MMIO peripheral accesses.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MmioRecorder {
    events: Vec<MmioRecordEvent>,
    truncated: bool,
}

impl MmioRecorder {
    /// Create an empty [`MmioRecorder`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            events: Vec::new(),
            truncated: false,
        }
    }

    /// Record an MMIO read.
    pub fn record_read(&mut self, addr: Address, size: u32, value: u64, is_symbolic: bool) {
        self.push(addr, size, false, value, is_symbolic);
    }

    /// Record an MMIO write.
    pub fn record_write(&mut self, addr: Address, size: u32, value: u64, is_symbolic: bool) {
        self.push(addr, size, true, value, is_symbolic);
    }

    fn push(&mut self, addr: Address, size: u32, is_write: bool, value: u64, is_symbolic: bool) {
        if self.events.len() >= MAX_MMIO_EVENTS {
            self.truncated = true;
            return;
        }
        let seq = self.events.len() as u64;
        self.events.push(MmioRecordEvent {
            seq,
            addr,
            size,
            is_write,
            value,
            is_symbolic,
        });
    }

    /// Borrow all recorded events in sequence order.
    #[must_use]
    pub fn events(&self) -> &[MmioRecordEvent] {
        &self.events
    }

    /// Return `true` if recording hit [`MAX_MMIO_EVENTS`].
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.truncated
    }

    /// Compute a canonical 256-bit BLAKE3 digest over the recorded MMIO trace.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-query::MmioRecorder::v1\0");
        h.update(&[u8::from(self.truncated)]);
        h.update(&(self.events.len() as u64).to_le_bytes());
        for ev in &self.events {
            h.update(&ev.seq.to_le_bytes());
            h.update(&ev.addr.space.0.to_le_bytes());
            h.update(&ev.addr.offset.to_le_bytes());
            h.update(&ev.size.to_le_bytes());
            h.update(&[u8::from(ev.is_write), u8::from(ev.is_symbolic)]);
            h.update(&ev.value.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

/// Single CLI invocation test case executed against the candidate binary (and optional oracle).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QemuOracleCase {
    /// Human-readable test case name.
    pub name: String,
    /// Command-line arguments (excluding `argv[0]`).
    pub args: Vec<String>,
    /// Raw stdin bytes piped to the process.
    pub stdin: Vec<u8>,
}

/// Observed process output for one [`QemuOracleCase`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QemuOracleResult {
    /// Process exit code.
    pub exit_code: i32,
    /// Captured stdout bytes.
    pub stdout: Vec<u8>,
    /// Captured stderr bytes.
    pub stderr: Vec<u8>,
}

/// Pre-recorded reference differential test case for L2 verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffOracleCase {
    /// Invocation parameters.
    pub case: QemuOracleCase,
    /// Expected output from the original reference binary.
    pub expected: QemuOracleResult,
}

/// Pluggable non-circular oracle (e.g. external `qemu-user` or native reference binary).
pub trait ExternalOracle {
    /// Execute `case` against the reference oracle.
    fn run_case(&self, case: &QemuOracleCase) -> Result<QemuOracleResult, QueryError>;
}

/// Per-case comparison verdict recorded in [`VerifyRecompReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffCaseVerdict {
    /// Case name.
    pub name: String,
    /// `true` iff `(exit_code, stdout, stderr)` matched identically.
    pub matched: bool,
    /// Expected reference exit code.
    pub expected_exit: i32,
    /// Candidate exit code.
    pub actual_exit: i32,
    /// Short summary on mismatch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Aggregate L0/L1/L2 non-circular recompilation verification report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyRecompReport {
    /// L0 (F0) symbol-accounting status.
    pub l0_status: RungStatus,
    /// L1 whole-TU compilation status inside `bwrap`.
    pub l1_status: RungStatus,
    /// L2 differential execution status inside `bwrap`.
    pub l2_status: RungStatus,
    /// Captured compiler diagnostics (stderr, truncated).
    pub compiler_stderr: String,
    /// Per-case L2 differential outcomes.
    pub cases: Vec<DiffCaseVerdict>,
    /// Structured provenance record.
    pub provenance: RecompProvenance,
    /// Canonical `provenance.json` string.
    pub provenance_json: String,
    /// Encoded `.note.gondeli` ELF note bytes.
    pub elf_note: Vec<u8>,
    /// Optional MMIO trace digest when an [`MmioRecorder`] was supplied.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmio_digest: Option<[u8; 32]>,
}

/// Enforce `unverified_source` fail-closed semantics on any [`RungOutcome`]: if `unverified` is
/// `true`, a [`RungStatus::Pass`] is downgraded to [`RungStatus::Inconclusive`].
#[must_use]
pub fn fail_closed_if_unverified(unverified: bool, mut outcome: RungOutcome) -> RungOutcome {
    if unverified && matches!(outcome.status, RungStatus::Pass { .. }) {
        outcome.status = RungStatus::Inconclusive {
            reason: "source mapping is marked unverified_source (fail-closed)".to_string(),
        };
        outcome.score_bps = None;
    }
    outcome
}

/// Host-only [`ExternalOracle`] executing a reference binary via `qemu-user` inside `bwrap`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub struct QemuCliOracle {
    qemu_path: Option<PathBuf>,
    binary_path: PathBuf,
    bwrap_path: Option<PathBuf>,
    extra_ro_binds: Vec<(PathBuf, String)>,
    secure: bool,
    timeout_ms: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl QemuCliOracle {
    /// Construct an oracle invoking caller-trusted host path `binary_path` (optionally through
    /// caller-trusted `qemu_path`) bound read-only inside `bwrap`.
    ///
    /// Note: symlinks are allowed for `binary_path`/`qemu_path` (e.g. distro wrapper binaries)
    /// because both are caller-supplied host paths, not untrusted sandbox outputs; any additional
    /// mounts passed to [`Self::with_extra_ro_binds`] reject symlinks and reserved destinations.
    #[must_use]
    pub fn new(
        binary_path: impl Into<PathBuf>,
        qemu_path: Option<PathBuf>,
        bwrap_path: Option<PathBuf>,
        secure: bool,
        timeout_ms: u64,
    ) -> Self {
        Self {
            qemu_path,
            binary_path: binary_path.into(),
            bwrap_path,
            extra_ro_binds: Vec::new(),
            secure,
            timeout_ms,
        }
    }

    /// Attach additional explicit `(host_path, guest_path)` read-only bind mounts (e.g. a
    /// relocated `qemu-user` library tree) outside `/usr/local`.
    #[must_use]
    pub fn with_extra_ro_binds(mut self, binds: Vec<(PathBuf, String)>) -> Self {
        self.extra_ro_binds = binds;
        self
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ExternalOracle for QemuCliOracle {
    fn run_case(&self, case: &QemuOracleCase) -> Result<QemuOracleResult, QueryError> {
        if self.secure {
            return Err(QueryError::VerifyError(
                "external oracle denied under --secure".to_string(),
            ));
        }
        let bwrap = resolve_bwrap_path(self.bwrap_path.as_deref())?;
        let work = TempDirGuard::create("gndli_oracle")?;
        let mut ro_binds = vec![(self.binary_path.clone(), "/sandbox/ref_bin".to_string())];
        for (hp, gp) in &self.extra_ro_binds {
            validate_extra_ro_bind(hp, gp)?;
            ro_binds.push((hp.clone(), gp.clone()));
        }
        let mut argv = Vec::new();
        if let Some(ref qp) = self.qemu_path {
            if !qp.is_file() {
                return Err(QueryError::VerifyError(format!(
                    "qemu binary `{}` does not exist",
                    qp.display()
                )));
            }
            ro_binds.push((qp.clone(), "/sandbox/qemu".to_string()));
            argv.push("/sandbox/qemu".to_string());
        }
        argv.push("/sandbox/ref_bin".to_string());
        argv.extend(case.args.iter().cloned());
        let env_vars = BTreeMap::from([
            ("PATH".to_string(), "/usr/bin:/bin".to_string()),
            ("HOME".to_string(), "/tmp".to_string()),
        ]);
        let args = assemble_bwrap_args(&ro_binds, work.path(), "/sandbox/work", &env_vars, &argv)?;
        let out = exec_bwrap_plan(&bwrap, &args, &case.stdin, self.timeout_ms)?;
        if out.timed_out {
            return Err(QueryError::VerifyError(format!(
                "oracle case `{}` timed out after {} ms",
                case.name, self.timeout_ms
            )));
        }
        if out.stdout_truncated || out.stderr_truncated {
            return Err(QueryError::VerifyError(format!(
                "oracle case `{}` output exceeded 4 MiB capture cap",
                case.name
            )));
        }
        Ok(QemuOracleResult {
            exit_code: out.exit_code,
            stdout: out.stdout,
            stderr: out.stderr,
        })
    }
}

/// Configuration for [`VerifyRecompEngine`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyRecompConfig {
    /// Target compilation profile.
    pub profile: BuildProfile,
    /// When `true` (`--secure`), compilation and execution are denied.
    pub secure: bool,
    /// Active decompile policy (`DecompilePolicy::Forbidden` denies recompilation verification).
    pub policy: DecompilePolicy,
    /// Optional explicit `bwrap` path (defaults to [`crate::source_mount_bwrap::find_bwrap`]).
    pub bwrap_path: Option<PathBuf>,
    /// C compiler path inside the sandbox (default `/usr/bin/gcc`).
    pub cc_path: PathBuf,
    /// Optional host Rust toolchain sysroot directory bound read-only at `/sandbox/rust`.
    pub rustc_sysroot: Option<PathBuf>,
    /// Optional guest-endianness flag for encoded `.note.gondeli` bytes (`false` = little-endian).
    pub big_endian: bool,
    /// Wall-clock timeout in milliseconds per compile/run step.
    pub timeout_ms: u64,
    /// `true` when source is unverified (forces L2 `Inconclusive`, no compile/pass claim).
    pub unverified_source: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for VerifyRecompConfig {
    fn default() -> Self {
        Self {
            profile: BuildProfile::Faithful,
            secure: false,
            policy: DecompilePolicy::Allowed,
            bwrap_path: None,
            cc_path: PathBuf::from("/usr/bin/gcc"),
            rustc_sysroot: None,
            big_endian: false,
            timeout_ms: DEFAULT_BWRAP_TIMEOUT_MS,
            unverified_source: false,
        }
    }
}

/// Optional inputs bundled for [`VerifyRecompEngine::verify_source`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct VerifyRecompInputs<'a> {
    /// Optional pre-computed L0 (`Rung::F0`) accounting outcome.
    pub f0_outcome: Option<&'a RungOutcome>,
    /// `ProgramDb` revision recorded in provenance.
    pub revision: RevisionId,
    /// Pre-recorded reference differential test cases.
    pub recorded_cases: &'a [DiffOracleCase],
    /// Optional live external oracle (e.g. [`QemuCliOracle`]).
    pub oracle: Option<&'a dyn ExternalOracle>,
    /// Live cases executed against `oracle` and compared with the compiled candidate.
    pub oracle_cases: &'a [QemuOracleCase],
    /// Optional MMIO peripheral recorder whose digest is embedded in the report.
    pub mmio: Option<&'a MmioRecorder>,
}

/// Host-only non-circular L0/L1/L2 recompilation verifier running inside `bwrap`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub struct VerifyRecompEngine {
    config: VerifyRecompConfig,
}

#[cfg(not(target_arch = "wasm32"))]
impl VerifyRecompEngine {
    /// Construct a new [`VerifyRecompEngine`].
    #[must_use]
    pub const fn new(config: VerifyRecompConfig) -> Self {
        Self { config }
    }

    /// Borrow the active configuration.
    #[must_use]
    pub const fn config(&self) -> &VerifyRecompConfig {
        &self.config
    }

    /// Verify a whole-TU exported C or Rust `source` string through L0/L1/L2 inside `bwrap`.
    pub fn verify_source(
        &self,
        source: &str,
        inputs: &VerifyRecompInputs<'_>,
    ) -> Result<VerifyRecompReport, QueryError> {
        let VerifyRecompInputs {
            f0_outcome,
            revision,
            recorded_cases,
            oracle,
            oracle_cases,
            mmio,
        } = *inputs;
        if self.config.secure {
            return Err(QueryError::VerifyError(
                "VerifyRecompEngine is denied under --secure".to_string(),
            ));
        }
        if self.config.policy.is_forbidden() {
            return Err(QueryError::VerifyError(
                "VerifyRecompEngine is denied by DecompilePolicy::Forbidden".to_string(),
            ));
        }
        if source.len() > MAX_SOURCE_BYTES {
            return Err(QueryError::CodecError(format!(
                "source size {} exceeds limit {MAX_SOURCE_BYTES}",
                source.len()
            )));
        }

        let source_hash = blake3::hash(source.as_bytes()).to_hex().to_string();
        let rev_digest = hex32(&revision.digest);
        let compiler_label = match self.config.profile {
            BuildProfile::Rust2024 => "rustc".to_string(),
            BuildProfile::Faithful | BuildProfile::StrictIsoC11 => self
                .config
                .cc_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("cc")
                .to_string(),
        };
        let (f0_passed, l0_status) = match f0_outcome {
            Some(o) if o.rung == Rung::F0 => (o.status.is_verified(), o.status.clone()),
            Some(o) => (
                false,
                RungStatus::Inconclusive {
                    reason: format!("expected F0 outcome, got {}", o.rung),
                },
            ),
            None => (
                false,
                RungStatus::Inconclusive {
                    reason: "F0 accounting outcome not supplied".to_string(),
                },
            ),
        };
        let mmio_digest = mmio.map(MmioRecorder::digest);

        let build_report = |l1_compiled: bool,
                            l1_status: RungStatus,
                            l2_matched: bool,
                            l2_status: RungStatus,
                            binary_blake3: Option<String>,
                            compiler_stderr: String,
                            cases: Vec<DiffCaseVerdict>|
         -> Result<VerifyRecompReport, QueryError> {
            let provenance = RecompProvenance {
                schema_version: 1,
                tool: crate::CRATE_NAME.to_string(),
                tool_version: crate::crate_version().to_string(),
                profile: self.config.profile,
                source_blake3: source_hash.clone(),
                binary_blake3,
                revision_seq: revision.seq,
                revision_digest: rev_digest.clone(),
                f0_passed,
                l1_compiled,
                l2_matched,
                unverified_source: self.config.unverified_source,
                compiler: compiler_label.clone(),
                sandboxing: "bwrap-unshare-all".to_string(),
            };
            let provenance_json = serde_json::to_string_pretty(&provenance)
                .map_err(|err| QueryError::CodecError(format!("serialize provenance: {err}")))?;
            let elf_note = encode_gondeli_elf_note(&provenance, self.config.big_endian)?;
            Ok(VerifyRecompReport {
                l0_status: l0_status.clone(),
                l1_status,
                l2_status,
                compiler_stderr,
                cases,
                provenance,
                provenance_json,
                elf_note,
                mmio_digest,
            })
        };

        if self.config.unverified_source {
            let inc = RungStatus::Inconclusive {
                reason: "unverified_source is true; verification fails closed".to_string(),
            };
            return build_report(
                false,
                inc.clone(),
                false,
                inc,
                None,
                String::new(),
                Vec::new(),
            );
        }

        let bwrap = resolve_bwrap_path(self.config.bwrap_path.as_deref())?;
        let work = TempDirGuard::create("gndli_recomp")?;
        let src_name = self.config.profile.source_filename();
        fs::write(work.path().join(src_name), source.as_bytes()).map_err(|err| {
            QueryError::VerifyError(format!("write {src_name} to temp dir: {err}"))
        })?;

        let mut ro_binds = Vec::new();
        let mut env_vars = BTreeMap::from([("HOME".to_string(), "/tmp".to_string())]);
        let mut compile_argv: Vec<String> = Vec::new();
        match self.config.profile {
            BuildProfile::Rust2024 => {
                let sysroot = self.config.rustc_sysroot.as_deref().ok_or_else(|| {
                    QueryError::VerifyError(
                        "Rust2024 profile requires explicit `rustc_sysroot` inside bwrap"
                            .to_string(),
                    )
                })?;
                validate_real_dir(sysroot, "rustc_sysroot")?;
                ro_binds.push((sysroot.to_path_buf(), "/sandbox/rust".to_string()));
                let _p = env_vars.insert(
                    "PATH".to_string(),
                    "/sandbox/rust/bin:/usr/bin:/bin".to_string(),
                );
                let _ld = env_vars.insert(
                    "LD_LIBRARY_PATH".to_string(),
                    "/sandbox/rust/lib".to_string(),
                );
                let cc_str = resolve_sandbox_cc(&self.config.cc_path, &mut ro_binds)?;
                compile_argv.push("/sandbox/rust/bin/rustc".to_string());
                for &flag in self.config.profile.compiler_flags() {
                    compile_argv.push(flag.to_string());
                }
                compile_argv.push("--sysroot=/sandbox/rust".to_string());
                compile_argv.push(format!("-Clinker={cc_str}"));
                compile_argv.push(format!("/sandbox/work/{src_name}"));
                compile_argv.push("-o".to_string());
                compile_argv.push("/sandbox/work/candidate".to_string());
            }
            BuildProfile::Faithful | BuildProfile::StrictIsoC11 => {
                let cc_str = resolve_sandbox_cc(&self.config.cc_path, &mut ro_binds)?;
                let _p = env_vars.insert("PATH".to_string(), "/usr/bin:/bin".to_string());
                compile_argv.push(cc_str);
                for &flag in self.config.profile.compiler_flags() {
                    compile_argv.push(flag.to_string());
                }
                compile_argv.push(format!("/sandbox/work/{src_name}"));
                compile_argv.push("-o".to_string());
                compile_argv.push("/sandbox/work/candidate".to_string());
            }
        }

        let comp_args = assemble_bwrap_args(
            &ro_binds,
            work.path(),
            "/sandbox/work",
            &env_vars,
            &compile_argv,
        )?;
        let comp_out = exec_bwrap_plan(&bwrap, &comp_args, &[], self.config.timeout_ms)?;
        let stderr_str = String::from_utf8_lossy(&comp_out.stderr).into_owned();
        if comp_out.timed_out || comp_out.exit_code != 0 {
            let reason = if comp_out.timed_out {
                format!("L1 compile timed out after {} ms", self.config.timeout_ms)
            } else {
                format!(
                    "L1 compile failed (exit {}): {}",
                    comp_out.exit_code,
                    stderr_str.chars().take(500).collect::<String>()
                )
            };
            return build_report(
                false,
                RungStatus::Fail {
                    reason,
                    counterexample: None,
                },
                false,
                RungStatus::Inconclusive {
                    reason: "L1 compilation did not succeed".to_string(),
                },
                None,
                stderr_str,
                Vec::new(),
            );
        }

        let cand_path = work.path().join("candidate");
        let cand_bytes = read_bounded_regular_file(&cand_path, DEFAULT_MAX_STORE_BYTES)?;
        let bin_hash = Some(blake3::hash(&cand_bytes).to_hex().to_string());
        let l1_status = RungStatus::Pass {
            detail: format!(
                "compiled {} bytes under {:?}",
                cand_bytes.len(),
                self.config.profile
            ),
        };

        let mut all_cases: Vec<DiffOracleCase> = recorded_cases.to_vec();
        if let Some(orc) = oracle {
            for oc in oracle_cases {
                let expected = orc.run_case(oc)?;
                all_cases.push(DiffOracleCase {
                    case: oc.clone(),
                    expected,
                });
            }
        } else if !oracle_cases.is_empty() {
            return build_report(
                true,
                l1_status,
                false,
                RungStatus::Inconclusive {
                    reason: "oracle_cases supplied without an ExternalOracle".to_string(),
                },
                bin_hash,
                stderr_str,
                Vec::new(),
            );
        }

        if all_cases.is_empty() {
            return build_report(
                true,
                l1_status,
                false,
                RungStatus::Inconclusive {
                    reason: "no L2 differential test cases supplied".to_string(),
                },
                bin_hash,
                stderr_str,
                Vec::new(),
            );
        }

        let mut verdicts = Vec::with_capacity(all_cases.len());
        let mut all_ok = true;
        let mut any_truncated = false;
        let mut any_diverged = false;
        let run_env = BTreeMap::from([
            ("PATH".to_string(), "/usr/bin:/bin".to_string()),
            ("HOME".to_string(), "/tmp".to_string()),
        ]);
        let cand_ro = vec![(cand_path, "/sandbox/candidate".to_string())];
        for dc in &all_cases {
            let case_work = TempDirGuard::create("gndli_recomp_case")?;
            let mut argv = vec!["/sandbox/candidate".to_string()];
            argv.extend(dc.case.args.iter().cloned());
            let run_args =
                assemble_bwrap_args(&cand_ro, case_work.path(), "/sandbox/work", &run_env, &argv)?;
            let res = exec_bwrap_plan(&bwrap, &run_args, &dc.case.stdin, self.config.timeout_ms)?;
            let truncated = res.stdout_truncated || res.stderr_truncated;
            let matched = !res.timed_out
                && !truncated
                && res.exit_code == dc.expected.exit_code
                && res.stdout == dc.expected.stdout
                && res.stderr == dc.expected.stderr;
            let detail = if res.timed_out {
                any_diverged = true;
                Some(format!("timed out after {} ms", self.config.timeout_ms))
            } else if truncated {
                any_truncated = true;
                Some("output exceeded 4 MiB capture cap (inconclusive)".to_string())
            } else if !matched {
                any_diverged = true;
                Some(format!(
                    "exit {} vs {}, stdout {} vs {} B, stderr {} vs {} B",
                    res.exit_code,
                    dc.expected.exit_code,
                    res.stdout.len(),
                    dc.expected.stdout.len(),
                    res.stderr.len(),
                    dc.expected.stderr.len()
                ))
            } else {
                None
            };
            if !matched {
                all_ok = false;
            }
            verdicts.push(DiffCaseVerdict {
                name: dc.case.name.clone(),
                matched,
                expected_exit: dc.expected.exit_code,
                actual_exit: res.exit_code,
                detail,
            });
        }
        let l2_status = if all_ok {
            RungStatus::Pass {
                detail: format!(
                    "{}/{} L2 differential case(s) matched",
                    verdicts.len(),
                    verdicts.len()
                ),
            }
        } else if any_diverged {
            let failed = verdicts.iter().filter(|v| !v.matched).count();
            RungStatus::Fail {
                reason: format!(
                    "{failed}/{} L2 differential case(s) diverged",
                    verdicts.len()
                ),
                counterexample: None,
            }
        } else if any_truncated {
            RungStatus::Inconclusive {
                reason: "L2 candidate output exceeded 4 MiB capture cap".to_string(),
            }
        } else {
            RungStatus::Inconclusive {
                reason: "L2 differential verification incomplete".to_string(),
            }
        };
        build_report(
            true, l1_status, all_ok, l2_status, bin_hash, stderr_str, verdicts,
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_sandbox_cc(
    cc_path: &Path,
    ro_binds: &mut Vec<(PathBuf, String)>,
) -> Result<String, QueryError> {
    if cc_path
        .components()
        .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err(QueryError::VerifyError(format!(
            "compiler path `{}` must not contain `.` or `..` components",
            cc_path.display()
        )));
    }
    if !cc_path.is_file() {
        return Err(QueryError::VerifyError(format!(
            "compiler `{}` does not exist",
            cc_path.display()
        )));
    }
    if cc_path.starts_with("/usr/") && !cc_path.starts_with("/usr/local/") {
        return cc_path
            .to_str()
            .map(str::to_string)
            .ok_or_else(|| QueryError::VerifyError("non-UTF-8 compiler path".to_string()));
    }
    ro_binds.push((cc_path.to_path_buf(), "/sandbox/cc".to_string()));
    Ok("/sandbox/cc".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn hex32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        let _w = write!(out, "{b:02x}");
    }
    out
}
