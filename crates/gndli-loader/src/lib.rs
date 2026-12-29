//! Layer 0 binary container loaders (ELF/PE/Mach-O/Raw), unpacker hooks, FID, and diffing.
//!
//! `gndli-loader` is strictly deterministic (`BTreeMap`/`BTreeSet` on public/serde/untrusted-input
//! boundaries and deterministic `FastMap`/`FastSet` on internal hot paths), forbids `unsafe` code,
//! and compiles unconditionally on `wasm32-unknown-unknown` (with host filesystem helpers gated
//! behind `#[cfg(not(target_arch = "wasm32"))]`).

#![forbid(unsafe_code)]

pub mod base_find;
pub mod bps;
pub mod bsim;
mod bsim_auto;
mod bsim_bb_stages;
mod bsim_drift;
mod bsim_lifted;
mod bsim_spp;
mod bsim_stages;
pub mod debug_ext;
pub mod detect;
pub mod diff;
mod dwarf;
pub mod eh_frame;
mod elf_extra;
pub mod error;
pub mod fid;
pub mod fit;
pub mod fw_containers;
pub mod isa_profile;
pub mod migrate;
mod object_load;
mod object_meta;
mod object_relocs;
mod object_syms;
pub mod patch;
mod patch_ext;
mod patch_fmt;
mod patch_grow;
mod patch_va;
#[cfg(feature = "pdb")]
pub mod pdb_load;
#[cfg(feature = "polyglot")]
pub mod polyglot;
pub mod priv_hdrs;
pub mod raw;
pub mod recipe;
pub mod rewrite;
pub mod rop_crypto;
pub mod seeders;
mod seeders_ext;
mod seeders_msvc;
pub mod text_diff;
pub mod transform;
pub mod type_archive;
mod unwind_hints;
pub mod upx;
mod upx_fmt;
mod upx_lzma;

use gndli_core::{ArchId, Endianness, ProgramDb};

pub use base_find::{
    BaseCandidate, FileBytesAnchor, ParsedHexImage, infer_raw_base, parse_ihex,
    parse_ihex_with_data, parse_srec, parse_srec_with_data, rebase_anchor,
};
pub use bps::{MAX_BPS_OUTPUT, apply_bps, apply_ips, crc32, crc32_update, encode_bps, encode_ips};
pub use bsim::{
    BSIM_DIMS, BasicBlockFeatures, BlockDiffReport, BlockMatch, BlockMatchStage, BsimDiffOptions,
    BsimDiffReport, BsimVector, CascadeInput, CascadeMatch, CascadeStage, DiffMode, DiffOutcome,
    DiffReport, FunctionFeatures, LiftedFunctionFeatures, SppHash, StructDrift,
    StructDriftAnalyzer, StructDriftEntry, analyze_struct_drift, bindiff_cascade,
    compute_call_seq_hash, compute_cfg_edge_hash, compute_topological_md_index, diff_basic_blocks,
    diff_programs_bsim, diff_programs_bsim_with_features, diff_programs_with_mode,
    diff_programs_with_mode_and_options, enrich_basic_block_features, extract_program_features,
    is_placeholder_name, spp_hash, types_optionally_equal, types_structurally_equal,
};
pub use debug_ext::{
    BTF_MAGIC, BtfHeader, BtfImage, BtfKind, BtfMember, BtfType, DebugMacroEntry, DebugMacroHeader,
    DebugMacroUnit, ExtendedDebugMetadata, extract_btf_from_bytes, extract_debug_macro_from_bytes,
    extract_debug_metadata, parse_btf, parse_debug_macro,
};
pub use detect::{
    HIGH_ENTROPY_THRESHOLD, MIN_ENTROPY_SAMPLE_LEN, custom_arch_id_from_language, detect_format,
    detect_packer, detect_raw_hints, detect_upx, shannon_entropy,
};
pub use diff::{
    BinaryDiff, DiffMatchKind, FunctionMatch, compute_byte_signatures, compute_fast_signatures,
    diff_programs,
};
pub use eh_frame::{EH_FRAME_CONFIDENCE_BPS, MAX_EH_FDES};
pub use error::LoaderError;
pub use fid::{
    FidEntry, FidIndex, FidMatch, FidMatchKind, FunctionSig, FunctionSigInput, MaskRule,
    StructuralKey, apply_mask_rules,
};
pub use fit::{FDT_MAGIC, FitHash, FitImage, FitSubimage, extract_fit_image, parse_fit};
pub use fw_containers::{
    ANDROID_BOOT_MAGIC, ANDROID_BOOT_V3_PAGE_SIZE, AndroidBootHeader, AndroidBootImage,
    AndroidBootSlice, COMPLZSS_HEADER_LEN, COMPLZSS_MAGIC, ChainedFixupsHeader, ChainedFixupsInfo,
    ChainedImport, ChainedSegmentStarts, ComplzssHeader, DYLD_CHAINED_IMPORT,
    DYLD_CHAINED_IMPORT_ADDEND, DYLD_CHAINED_IMPORT_ADDEND64, DYLD_CHAINED_PTR_START_MULTI,
    DYLD_CHAINED_PTR_START_NONE, FTAB_ENTRY_SIZE, FTAB_HEADER_LEN, FTAB_MAGIC, FTAB_MAGIC_OFFSET,
    FWSG_ENTRY_SIZE, FWSG_MAGIC, FWSG_PERM_EXEC, FWSG_PERM_READ, FWSG_PERM_WRITE,
    FWSG_TRAILER_SIZE, FWSG_VERSION_1, FilesetEntry, FilesetImage, FilesetSeedCtx,
    FilesetSeedStats, FirmwareContainerKind, FirmwareContainerSummary, FtabEntry, FtabImage,
    FwsgImage, FwsgSegment, FwsgSegmentSpec, Im4pImage, Im4pMetadata, IntelHexImage,
    LC_DYLD_CHAINED_FIXUPS, LC_FILESET_ENTRY, MAX_FTAB_ENTRIES, MAX_FW_CONTAINER_BYTES,
    MAX_FWSG_SEGMENTS, MAX_LZSS_OUT, MAX_UF2_BLOCKS, MBN_V3_V5_HEADER_SIZE, MBN_V6_HEADER_SIZE,
    MH_FILESET, MbnHeader, MbnVersion, SrecImage, UF2_BLOCK_SIZE, UF2_FLAG_EXTENSION_TAGS,
    UF2_FLAG_FAMILY_ID_PRESENT, UF2_FLAG_FILE_CONTAINER, UF2_FLAG_MD5_PRESENT,
    UF2_FLAG_NOT_MAIN_FLASH, UF2_MAGIC_END, UF2_MAGIC_START0, UF2_MAGIC_START1, UF2_MAX_PAYLOAD,
    Uf2BlockInfo, Uf2FamilyInfo, Uf2Image, VENDOR_BOOT_MAGIC, VendorBootHeader, VendorBootImage,
    decompress_complzss, decompress_complzss_bounded, detect_firmware_container, encode_fwsg_v1,
    inspect_firmware_container, looks_like_android_boot, looks_like_complzss, looks_like_ftab,
    looks_like_fwsg, looks_like_ihex, looks_like_im4p, looks_like_macho_fileset, looks_like_mbn,
    looks_like_srec, looks_like_uf2, looks_like_vendor_boot, parse_android_boot,
    parse_complzss_header, parse_ftab, parse_fwsg, parse_im4p, parse_im4p_metadata,
    parse_intel_hex, parse_macho_chained_fixups, parse_macho_fileset, parse_mbn,
    parse_motorola_srec, parse_uf2, parse_vendor_boot, seed_macho_fileset_into,
    uf2_family_arch_hint,
};
pub use gndli_core::{IsaFeatureProfile, NamedIsaFeature};
pub use isa_profile::detect_from_elf_notes_or_flags;
pub use migrate::{
    BlockSpanMapping, MIGRATION_SOURCE_KEY, MIGRATION_STATUS_KEY, MigrationApplyReport,
    MigrationEntry, MigrationOptions, MigrationPlan, MigrationStatus, apply_migration,
    apply_migration_with_block_mappings, block_span_mappings_from_diff, plan_migration,
    plan_migration_with_callgraph, provenance_kind_rank,
};
pub use object_meta::{
    ELF_BUILD_ID_KEY, ELF_DEBUGLINK_KEY, ELF_SYMVER_KEY_PREFIX, extract_elf_build_id,
    extract_elf_gnu_debuglink, extract_elf_symbol_versions,
};
pub use patch::{
    CodeCave, ContainerAppendResult, ElfPhdrRelocation, MACH_GNDLI_SEGMENT, MAX_PATCH_FILE_BYTES,
    MachoAdhocStatus, MachoFatSlice, MachoSectionInjection, PatchExportOptions, PatchMode, PatchOp,
    PatchResult, PeChecksumStream, PeSectionAppend, PtNoteConversion, append_container_section,
    append_container_section_in_slice, append_elf_load_segment, append_pe_section,
    apply_patches_bytes, apply_patches_bytes_with_mode, convert_pt_note_to_pt_load,
    find_code_caves, inject_macho_gndli_section, inject_macho_segment, is_macho_fat,
    parse_macho_fat, patch_macho_fat_slice, pe_checksum, relocate_elf_phdr_table, repack_macho_fat,
    resign_macho_adhoc, resign_macho_adhoc_slice, resolve_va_to_file_offset, strip_pe_authenticode,
    va_to_file_offset, verify_macho_adhoc, verify_macho_adhoc_slice,
};
#[cfg(not(target_arch = "wasm32"))]
pub use patch::{
    CopyStats, ReadbackReport, StreamingCopyOnWrite, patch_export, patch_export_verified,
    patch_export_with_options, verify_patch_readback,
};
#[cfg(feature = "pdb")]
pub use pdb_load::{PdbLoadStats, load_pdb_bytes};
#[cfg(feature = "polyglot")]
pub use polyglot::{
    APK_SIG_ALGO_ED25519, APK_SIG_BLOCK_MAGIC, APK_SIG_ID_V2, APK_SIG_ID_V3, APK_SIG_ID_V3_1,
    AndroidApkEngine, AndroidArscEngine, AndroidAxmlEngine, AndroidDexEngine, ApkInfo,
    ApkSigScheme, ApkSigStatus, ApkSignatureInfo, ApkV4IdSig, ArscInfo, ArscPackage, AsarEntry,
    AsarInfo, AxmlInfo, DalvikOpcodeMeta, DartAotInfo, DartSnapshotKind, DexClass, DexHeader,
    DexInfo, DexMethod, ElectronAsarEngine, FlutterDartAotEngine, HermesHbcEngine, HermesHbcInfo,
    Il2CppInfo, MAX_ASAR_HEADER_BYTES, MAX_POLYGLOT_BYTES, MAX_POLYGLOT_DEPTH,
    MAX_POLYGLOT_ENTRIES, MAX_POLYGLOT_STRING_BYTES, POLYGLOT_SEED_CONFIDENCE_BPS, PythonPycEngine,
    PythonPycInfo, RuntimeEngine, RuntimeInspection, RuntimeKind, RuntimeSeedReport, RuntimeSymbol,
    UnityIl2CppEngine, WasmEngine, WasmExportInfo, WasmFuncInfo, WasmImportInfo, WasmInfo,
    WasmMemoryInfo, WasmSectionSummary, dalvik_opcode_meta, detect_runtime, inspect_runtime,
    parse_apk, parse_apk_v4_idsig, parse_arsc, parse_asar, parse_axml, parse_dart_aot, parse_dex,
    parse_hermes_hbc, parse_il2cpp, parse_python_pyc, parse_wasm, seed_inspection_into,
    verify_apk_ed25519_signature,
};
pub use priv_hdrs::{
    ElfDynamicEntry, ElfPrivateHeaders, ElfProgramHeader, MachoLoadCommand, MachoPrivateHeaders,
    PeDataDirectory, PeOptionalHeader, PePrivateHeaders, PrivateHeaders,
};
#[cfg(all(feature = "pdb", not(target_arch = "wasm32")))]
pub use raw::apply_optional_pdb;
#[cfg(not(target_arch = "wasm32"))]
pub use raw::{
    apply_optional_pdb_and_type_archives, apply_optional_type_archives, load_file,
    load_file_with_recipe, optional_pdb_path, set_optional_pdb_path,
};
pub use raw::{
    load_firmware_container, load_firmware_container_into, load_from_recipe, load_raw,
    load_raw_into,
};
pub use recipe::{
    ARM_TMODE_ARM, ARM_TMODE_MASK, ARM_TMODE_THUMB, BinaryFormat, DiagnosticKind,
    DiagnosticSeverity, ElfAuxvInfo, ElfSymbolVersion, GnuDebugLink, HookAction, HookRule,
    HookSelector, LoadDiagnostic, LoadOptions, LoadRecipe, LoadRegion, LoadReport, PackerInfo,
    RawHint,
};
pub use rewrite::{
    AARCH64_MIN_DETOUR_LEN, DEFAULT_REWRITE_PAGE_ALIGN, InstalledTrampoline, InstrumentationStub,
    RewriteArch, RewriteHook, RewriteReport, X86_64_MIN_DETOUR_LEN, rewrite_elf_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use rewrite::{RewriteFileReport, rewrite_elf_file};
pub use rop_crypto::{
    CryptoAlgo, CryptoHit, CryptoScanConfig, DEFAULT_GADGET_MAX_PREFIX_BYTES,
    DEFAULT_MAX_CRYPTO_HITS, DEFAULT_MAX_GADGETS, Gadget, GadgetArch, GadgetKind, GadgetScanConfig,
    scan_crypto_bytes, scan_crypto_view, scan_gadgets_bytes, scan_gadgets_view,
};
pub use seeders::{
    CppRttiInfo, DemangledSymbol, GOPCLNTAB_MAGIC_118, GOPCLNTAB_MAGIC_120, GoFuncEntry,
    GopclntabReport, JNI_SIGNATURE_KEY, JniNativeMethodEntry, LIB_BOUNDARY_KEY, LanguageSeedReport,
    LibraryDemarcation, LibraryMatch, LibraryRegion, MSVC_RTTI_KEY, MsvcRttiInfo, MsvcTypeKind,
    PyMethodDefEntry, RUST_PANIC_LOC_KEY, RustPanicLocation, SYMBOL_MANGLED_KEY, SymbolLang,
    VtableCandidate, demangle_msvc_rtti_name, demangle_program_symbols, demangle_symbol,
    demarcate_library_functions, extract_gopclntab_from_bytes, is_valid_jni_signature,
    parse_gopclntab, resolve_itanium_rtti, resolve_msvc_rtti, scan_cpp_rtti,
    scan_jni_native_methods, scan_msvc_rtti, scan_py_method_defs, scan_rust_panic_locations,
    scan_vtables, scan_vtables_with_options, seed_gopclntab_into, seed_jni_native_methods_into,
    seed_language_metadata, seed_library_demarcations, seed_msvc_rtti_into,
    seed_py_method_defs_into, seed_rust_panic_locations,
};
pub use text_diff::{
    DEFAULT_DIFF_CONTEXT_LINES, DiffMatcher, FunctionStatus, FunctionTextDiff, MAX_LCS_CELLS,
    ProgramDiffSummary, unified_hunk_diff, unified_line_diff,
};
pub use transform::{
    EspIdfInfo, MAX_TRANSFORM_BYTES, PayloadTransform, UimageHeader, apply_transform,
    apply_transform_chain, decode_uf2, parse_esp_idf, parse_uimage,
};
#[cfg(not(target_arch = "wasm32"))]
pub use type_archive::import_type_archive_file;
pub use type_archive::{
    ArchiveImportStats, DEFAULT_MAX_ARCHIVE_DIAGNOSTICS, DEFAULT_MAX_ARCHIVE_TYPES,
    DEFAULT_MAX_GDT_UNCOMPRESSED, DataModel, ImportedPrototype, MAX_ARCHIVE_FILE_BYTES,
    TypeArchiveFormat, TypeArchiveIndex, TypeArchiveOptions, detect_type_archive_format,
    import_c_header_into_tx, import_c_header_str, import_gdt_bytes, import_gdt_into_tx,
    import_type_archive_bytes,
};
pub use unwind_hints::{
    ArmExidxEntry, EXIDX_CANTUNWIND, MAX_ARM_EXIDX_ENTRIES, MAX_FUNCTION_STARTS,
    MAX_PE_PDATA_ENTRIES, PePdataEntry, parse_arm_exidx, parse_macho_function_starts,
    parse_pe_pdata_arm64, parse_pe_pdata_x64,
};
pub use upx::{
    LzmaProps, M_LZMA, M_NRV2B_LE32, M_NRV2D_LE32, M_NRV2E_LE32, MAX_UNPACK_BYTES, UpxUnpackResult,
    adler32_update, decompress_lzma_raw, decompress_nrv2b, decompress_nrv2d, decompress_nrv2e,
    decompress_upx_lzma, unfilter_block, unpack_upx,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 0;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-loader";

/// Direct internal workspace dependencies of `gndli-loader`.
pub const DIRECT_DEPS: &[&str] = &[gndli_core::CRATE_NAME];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Inspect container-specific private headers (ELF `PT_*`/`DT_*`, PE optional header and data
/// directories, and Mach-O `LC_*` load commands) from raw container `bytes`.
pub fn inspect_private_headers(bytes: &[u8]) -> Result<PrivateHeaders, LoaderError> {
    priv_hdrs::inspect_private_headers(bytes)
}

/// Detect the container format of `bytes`, parse it, and atomically commit it into a new
/// [`ProgramDb`].
///
/// Recognizes ELF, PE, Mach-O, and firmware containers (Intel HEX, Motorola S-Record, UF2, `IM4P`,
/// `complzss`, Android `boot.img` / `vendor_boot`, `FTAB`, `FWSG`, and `MBN`) automatically unless
/// `options.format_override` forces another format. Unrecognized payloads are loaded as flat raw
/// binaries when `options.arch` is specified; otherwise returns [`LoaderError::UnsupportedFormat`].
pub fn load_bytes(
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<(ProgramDb, LoadReport), LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let initial_arch = options.arch.unwrap_or(ArchId::X86_64);
    let initial_endian = options
        .endian
        .or_else(|| initial_arch.default_endianness())
        .unwrap_or(Endianness::Little);
    let mut db = ProgramDb::new(initial_arch, initial_endian);
    let report = load_into(&mut db, bytes, options)?;
    Ok((db, report))
}

/// Detect the container format of `bytes`, parse it, and atomically commit it into an existing
/// [`ProgramDb`] in a single [`gndli_core::ProgramTx`].
///
/// When `options.format_override` is `None` and `bytes` is not ELF, PE, or Mach-O, recognized
/// firmware containers are automatically unpacked via [`load_firmware_container_into`].
pub fn load_into(
    db: &mut ProgramDb,
    bytes: &[u8],
    options: &LoadOptions,
) -> Result<LoadReport, LoaderError> {
    if bytes.is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let format = options
        .format_override
        .unwrap_or_else(|| detect_format(bytes));
    match format {
        BinaryFormat::Unknown => Err(LoaderError::EmptyInput),
        BinaryFormat::Raw => {
            if options.format_override.is_none()
                && let Some(kind) = detect_firmware_container(bytes)
            {
                return raw::load_firmware_container_kind_into(db, bytes, kind, options);
            }
            if options.arch.is_none() {
                return Err(LoaderError::UnsupportedFormat {
                    format: BinaryFormat::Raw,
                    reason:
                        "unrecognized binary magic; specify `LoadOptions::arch` or call `load_raw`"
                            .to_string(),
                });
            }
            load_raw_into(db, bytes, options)
        }
        BinaryFormat::Elf | BinaryFormat::Pe | BinaryFormat::MachO => {
            object_load::load_object_into(db, bytes, format, options)
        }
    }
}
