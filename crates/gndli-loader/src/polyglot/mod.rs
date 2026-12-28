//! Optional polyglot runtime inspection & `ProgramDb` seeding engines (`feature = "polyglot"`).
//!
//! Covers Android (`APK`, `DEX`, `AXML`, `resources.arsc`), WebAssembly (`wasmparser`), and
//! managed/bundled runtimes (Hermes `.hbc`, Flutter Dart AOT snapshots, Unity `IL2CPP`
//! `global-metadata.dat`, Electron `asar`, and Python `.pyc`).
//!
//! All parsers are clean-room, `#![forbid(unsafe_code)]`, strictly bounds-checked and
//! bomb-capped, deterministic (`BTreeMap`/`BTreeSet` outputs), and honest about cryptographic
//! signature verification (only `ed25519-dalek` strict verification sets `VerifiedEd25519`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::{
    Address, Confidence, DEFAULT_RAM_SPACE, FastMap, FastSet, ProgramDb, Provenance,
    ProvenanceKind, SymbolKind, new_fast_map, new_fast_set,
};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::recipe::BinaryFormat;

pub mod android;
pub mod runtimes;
pub mod wasm;

pub use android::{
    APK_SIG_ALGO_ED25519, APK_SIG_BLOCK_MAGIC, APK_SIG_ID_V2, APK_SIG_ID_V3, APK_SIG_ID_V3_1,
    AndroidApkEngine, AndroidArscEngine, AndroidAxmlEngine, AndroidDexEngine, ApkInfo,
    ApkSigScheme, ApkSigStatus, ApkSignatureInfo, ApkV4IdSig, ArscInfo, ArscPackage, AxmlInfo,
    DalvikOpcodeMeta, DexClass, DexHeader, DexInfo, DexMethod, dalvik_opcode_meta, parse_apk,
    parse_apk_v4_idsig, parse_arsc, parse_axml, parse_dex, verify_apk_ed25519_signature,
};
pub use runtimes::{
    AsarEntry, AsarInfo, DartAotInfo, DartSnapshotKind, ElectronAsarEngine, FlutterDartAotEngine,
    HermesHbcEngine, HermesHbcInfo, Il2CppInfo, MAX_ASAR_HEADER_BYTES, PythonPycEngine,
    PythonPycInfo, UnityIl2CppEngine, parse_asar, parse_dart_aot, parse_hermes_hbc, parse_il2cpp,
    parse_python_pyc,
};
pub use wasm::{
    WasmEngine, WasmExportInfo, WasmFuncInfo, WasmImportInfo, WasmInfo, WasmMemoryInfo,
    WasmSectionSummary, parse_wasm,
};

/// Hard cap (`128 MiB`) on input container bytes inspected by any [`RuntimeEngine`].
pub const MAX_POLYGLOT_BYTES: usize = 128 * 1024 * 1024;

/// Hard cap on parsed entries/strings/methods/symbols per container.
pub const MAX_POLYGLOT_ENTRIES: usize = 131_072;

/// Hard cap on recursion depth inside nested archives (`asar`) or bytecode (`marshal`).
pub const MAX_POLYGLOT_DEPTH: usize = 64;

/// Hard cap (`32 MiB`) on cumulative decoded/cloned string & path bytes per container.
pub const MAX_POLYGLOT_STRING_BYTES: usize = 32 * 1024 * 1024;

/// Default confidence (in basis points) assigned to runtime-seeded symbols/functions.
pub const POLYGLOT_SEED_CONFIDENCE_BPS: u16 = 7_000;

/// Supported polyglot runtime / archive format identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RuntimeKind {
    /// Android APK archive (`zip` + optional signing block).
    AndroidApk,
    /// Dalvik Executable (`dex\n035..041`).
    AndroidDex,
    /// Android binary XML (`AXML`, `RES_XML_TYPE`).
    AndroidAxml,
    /// Android compiled resource table (`resources.arsc`, `RES_TABLE_TYPE`).
    AndroidArsc,
    /// WebAssembly binary module (`\0asm`).
    Wasm,
    /// React Native Hermes bytecode (`.hbc`).
    HermesHbc,
    /// Flutter / Dart AOT snapshot.
    FlutterDartAot,
    /// Unity IL2CPP `global-metadata.dat`.
    UnityIl2Cpp,
    /// Electron `asar` archive.
    ElectronAsar,
    /// Python `.pyc` compiled bytecode.
    PythonPyc,
}

impl core::fmt::Display for RuntimeKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::AndroidApk => "android-apk",
            Self::AndroidDex => "android-dex",
            Self::AndroidAxml => "android-axml",
            Self::AndroidArsc => "android-arsc",
            Self::Wasm => "wasm",
            Self::HermesHbc => "hermes-hbc",
            Self::FlutterDartAot => "flutter-dart-aot",
            Self::UnityIl2Cpp => "unity-il2cpp",
            Self::ElectronAsar => "electron-asar",
            Self::PythonPyc => "python-pyc",
        };
        f.write_str(s)
    }
}

/// Extracted symbol / method entry from a polyglot runtime container.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RuntimeSymbol {
    /// Human-readable symbol or method name.
    pub name: String,
    /// Optional numeric address/offset/index inside the container.
    pub address: Option<u64>,
    /// Optional byte size.
    pub size: u64,
    /// `true` if imported from an external module.
    pub is_import: bool,
    /// `true` if exported.
    pub is_export: bool,
}

/// Deterministic inspection summary returned by [`RuntimeEngine::inspect`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeInspection {
    /// Detected runtime format.
    pub kind: RuntimeKind,
    /// Format/specification version string, if present.
    pub format_version: Option<String>,
    /// One-line human-readable summary.
    pub summary: String,
    /// Ordered notable entry labels (archive files, classes, XML tags, sections).
    pub entries: Vec<String>,
    /// Ordered discovered symbols/functions/methods.
    pub symbols: Vec<RuntimeSymbol>,
    /// Canonical sorted key-value metadata.
    pub metadata: BTreeMap<String, String>,
    /// Non-fatal diagnostics (e.g. skipped malformed entry or unverified signature scheme).
    pub diagnostics: Vec<String>,
}

/// Counts returned by [`RuntimeEngine::seed_into`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeSeedReport {
    /// Symbols added to `ProgramDb`.
    pub symbols_added: usize,
    /// Existing symbols skipped (duplicate, `User`-authored, or equal/higher confidence).
    pub skipped_existing: usize,
    /// Annotations added to `ProgramDb` (currently reserved at `0`).
    pub annotations_added: usize,
}

/// Common interface implemented by every polyglot runtime parser.
pub trait RuntimeEngine: Send + Sync {
    /// Return the [`RuntimeKind`] handled by this engine.
    fn kind(&self) -> RuntimeKind;

    /// Fast non-allocating magic/header probe.
    fn detect(&self, bytes: &[u8]) -> bool;

    /// Parse `bytes` into a bounded, deterministic [`RuntimeInspection`].
    fn inspect(&self, bytes: &[u8]) -> Result<RuntimeInspection, LoaderError>;

    /// Atomically and idempotently seed discovered metadata/symbols into `db` without overwriting
    /// `User`-authored or equal/higher-confidence entries.
    fn seed_into(
        &self,
        db: &mut ProgramDb,
        bytes: &[u8],
    ) -> Result<RuntimeSeedReport, LoaderError> {
        let inspection = self.inspect(bytes)?;
        seed_inspection_into(db, &inspection)
    }
}

/// Idempotently seed a [`RuntimeInspection`] into `db` (addressed symbols plus unaddressed imports
/// at offset `0`; `annotations_added` is currently reserved at `0`).
pub fn seed_inspection_into(
    db: &mut ProgramDb,
    inspection: &RuntimeInspection,
) -> Result<RuntimeSeedReport, LoaderError> {
    let conf = Confidence::new(POLYGLOT_SEED_CONFIDENCE_BPS).unwrap_or(Confidence::MAX);
    let prov = Provenance::new(
        ProvenanceKind::SignatureMatch,
        conf,
        0,
        format!("polyglot:{}", inspection.kind),
    )?;
    let mut report = RuntimeSeedReport::default();
    let mut tx = db.begin();
    let mut existing_imports: FastSet<String> = new_fast_set();
    let mut existing_at: FastMap<Address, (bool, FastSet<String>)> = new_fast_map();
    for ex in tx.snapshot().symbols.values() {
        if ex.kind == SymbolKind::Import && ex.addr == Address::new(DEFAULT_RAM_SPACE, 0) {
            let _ins = existing_imports.insert(ex.name.clone());
        }
        let protected =
            ex.provenance.kind == ProvenanceKind::User || ex.provenance.confidence >= conf;
        let entry = existing_at
            .entry(ex.addr)
            .or_insert_with(|| (false, new_fast_set()));
        entry.0 |= protected;
        let _ins = entry.1.insert(ex.name.clone());
    }
    let mut seen_imports: FastSet<String> = new_fast_set();
    let mut seen_syms: FastSet<(u64, String)> = new_fast_set();
    for sym in &inspection.symbols {
        if sym.name.is_empty() {
            continue;
        }
        let Some(off) = sym.address else {
            if !sym.is_import || !seen_imports.insert(sym.name.clone()) {
                continue;
            }
            if existing_imports.contains(&sym.name) {
                report.skipped_existing += 1;
                continue;
            }
            let addr = Address::new(DEFAULT_RAM_SPACE, 0);
            let _id = tx.add_symbol(
                sym.name.clone(),
                addr,
                0,
                SymbolKind::Import,
                None,
                prov.clone(),
            )?;
            report.symbols_added += 1;
            continue;
        };
        if !seen_syms.insert((off, sym.name.clone())) {
            continue;
        }
        let addr = Address::new(DEFAULT_RAM_SPACE, off);
        let blocked = existing_at
            .get(&addr)
            .is_some_and(|(protected, names)| *protected || names.contains(&sym.name));
        if blocked {
            report.skipped_existing += 1;
            continue;
        }
        let kind = if sym.is_import {
            SymbolKind::Import
        } else if sym.is_export {
            SymbolKind::Export
        } else {
            SymbolKind::Function
        };
        let _id = tx.add_symbol(sym.name.clone(), addr, sym.size, kind, None, prov.clone())?;
        report.symbols_added += 1;
    }
    let _rev = tx.commit()?;
    Ok(report)
}

/// Detect the [`RuntimeKind`] of `bytes` in deterministic priority order.
#[must_use]
pub fn detect_runtime(bytes: &[u8]) -> Option<RuntimeKind> {
    let engines: [&dyn RuntimeEngine; 10] = [
        &WasmEngine,
        &AndroidDexEngine,
        &HermesHbcEngine,
        &FlutterDartAotEngine,
        &UnityIl2CppEngine,
        &PythonPycEngine,
        &AndroidAxmlEngine,
        &AndroidArscEngine,
        &AndroidApkEngine,
        &ElectronAsarEngine,
    ];
    engines
        .into_iter()
        .find(|e| e.detect(bytes))
        .map(RuntimeEngine::kind)
}

/// Detect and inspect `bytes` using the matching [`RuntimeEngine`].
pub fn inspect_runtime(bytes: &[u8]) -> Result<RuntimeInspection, LoaderError> {
    check_size_cap(bytes.len(), "polyglot")?;
    let engines: [&dyn RuntimeEngine; 10] = [
        &WasmEngine,
        &AndroidDexEngine,
        &HermesHbcEngine,
        &FlutterDartAotEngine,
        &UnityIl2CppEngine,
        &PythonPycEngine,
        &AndroidAxmlEngine,
        &AndroidArscEngine,
        &AndroidApkEngine,
        &ElectronAsarEngine,
    ];
    for engine in engines {
        if engine.detect(bytes) {
            return engine.inspect(bytes);
        }
    }
    Err(LoaderError::UnsupportedFormat {
        format: BinaryFormat::Raw,
        reason: "unrecognized polyglot runtime header".to_string(),
    })
}

pub(crate) fn check_size_cap(len: usize, label: &str) -> Result<(), LoaderError> {
    if len == 0 {
        return Err(LoaderError::EmptyInput);
    }
    if len > MAX_POLYGLOT_BYTES {
        return Err(LoaderError::Parse {
            format: BinaryFormat::Raw,
            reason: format!("{label} size {len} exceeds limit {MAX_POLYGLOT_BYTES}"),
        });
    }
    Ok(())
}

pub(crate) fn parse_err(reason: impl Into<String>) -> LoaderError {
    LoaderError::Parse {
        format: BinaryFormat::Raw,
        reason: reason.into(),
    }
}

pub(crate) fn rd_u16_le(b: &[u8], off: usize) -> Result<u16, LoaderError> {
    let s = b
        .get(
            off..off
                .checked_add(2)
                .ok_or_else(|| parse_err("u16 offset overflow"))?,
        )
        .ok_or_else(|| parse_err(format!("truncated u16 at {off:#x}")))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

pub(crate) fn rd_u32_le(b: &[u8], off: usize) -> Result<u32, LoaderError> {
    let s = b
        .get(
            off..off
                .checked_add(4)
                .ok_or_else(|| parse_err("u32 offset overflow"))?,
        )
        .ok_or_else(|| parse_err(format!("truncated u32 at {off:#x}")))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn rd_u64_le(b: &[u8], off: usize) -> Result<u64, LoaderError> {
    let s = b
        .get(
            off..off
                .checked_add(8)
                .ok_or_else(|| parse_err("u64 offset overflow"))?,
        )
        .ok_or_else(|| parse_err(format!("truncated u64 at {off:#x}")))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

pub(crate) fn charge_bytes(used: &mut usize, add: usize, label: &str) -> Result<(), LoaderError> {
    let next = used
        .checked_add(add)
        .filter(|&v| v <= MAX_POLYGLOT_STRING_BYTES)
        .ok_or_else(|| {
            parse_err(format!(
                "{label} cumulative string budget exceeds {MAX_POLYGLOT_STRING_BYTES} bytes"
            ))
        })?;
    *used = next;
    Ok(())
}

pub(crate) fn rd_u32_be(b: &[u8], off: usize) -> Result<u32, LoaderError> {
    let s = b
        .get(
            off..off
                .checked_add(4)
                .ok_or_else(|| parse_err("u32 offset overflow"))?,
        )
        .ok_or_else(|| parse_err(format!("truncated u32 at {off:#x}")))?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn rd_u64_be(b: &[u8], off: usize) -> Result<u64, LoaderError> {
    let s = b
        .get(
            off..off
                .checked_add(8)
                .ok_or_else(|| parse_err("u64 offset overflow"))?,
        )
        .ok_or_else(|| parse_err(format!("truncated u64 at {off:#x}")))?;
    Ok(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}
