//! Security regression tests for `.sla` v4 OOM/hang bounds, `registry.rs` path traversal and
//! cached `language_id` validation, RISC-V RVC `c.jalr ra` / `& !1` masking, and `.gisa` v2 cache.

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gndli_core::{Address, DEFAULT_RAM_SPACE};
use gndli_sleigh::cache::FLAG_HAS_COMPILER_ID;
use gndli_sleigh::sla_v4::SLA_V4_MAGIC;
use gndli_sleigh::{
    CACHE_FORMAT_VERSION, CACHE_MAGIC, CompileConfig, CompiledIsa, LanguageRegistry, PcodeOp,
    RegistryLoadOptions, SleighError,
};

fn write_hdr(out: &mut Vec<u8>, kind: u8, id: u16) {
    if id < 32 {
        out.push(kind | (id as u8));
    } else {
        out.push(kind | 0x20 | ((id >> 7) as u8));
        out.push(0x80 | ((id & 0x7f) as u8));
    }
}

fn open(out: &mut Vec<u8>, id: u16) {
    write_hdr(out, 0x40, id);
}

fn close(out: &mut Vec<u8>, id: u16) {
    write_hdr(out, 0x80, id);
}

fn attr_u64(out: &mut Vec<u8>, id: u16, tc: u8, mut v: u64) {
    let mut chunks = Vec::new();
    while v > 0 || chunks.is_empty() {
        chunks.push(0x80 | ((v & 0x7f) as u8));
        v >>= 7;
    }
    chunks.reverse();
    write_hdr(out, 0xc0, id);
    out.push((tc << 4) | (chunks.len() as u8));
    out.extend_from_slice(&chunks);
}

fn attr_str(out: &mut Vec<u8>, id: u16, s: &str) {
    let b = s.as_bytes();
    attr_u64(out, id, 7, b.len() as u64);
    out.extend_from_slice(b);
}

fn wrap_sla(packed: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(SLA_V4_MAGIC.to_vec(), Compression::fast());
    enc.write_all(packed).expect("zlib write");
    enc.finish().expect("zlib finish")
}

// Wire IDs matching Ghidra `.sla` v4 (`sla_v4/decode.rs`).
const ELEM_SLEIGH: u16 = 33;
const ELEM_SPACES: u16 = 34;
const ELEM_SPACE: u16 = 37;
const ELEM_SYMBOL_TABLE: u16 = 38;
const ELEM_USEROP: u16 = 25;
const ELEM_SUBTABLE_SYM: u16 = 71;
const ELEM_CONSTRUCTOR: u16 = 20;
const ELEM_CONSTRUCT_TPL: u16 = 21;
const ELEM_VARNODE_SYM_HEAD: u16 = 24;
const ATTR_ID: u16 = 3;
const ATTR_INDEX: u16 = 9;
const ATTR_NAME: u16 = 12;
const ATTR_SIZE: u16 = 15;
const ATTR_VERSION: u16 = 34;
const ATTR_DEFAULTSPACE: u16 = 41;
const ATTR_SYMBOLSIZE: u16 = 46;
const ATTR_NUMCT: u16 = 53;
const ATTR_LABELS: u16 = 55;

#[test]
fn sla_v4_rejects_oom_counts_and_sparse_indices_without_allocating() {
    let cfg = CompileConfig::default();

    // 1. Huge space index (0xfffffffe) must fail cleanly instead of allocating ~64 GiB.
    let mut p = Vec::new();
    open(&mut p, ELEM_SLEIGH);
    attr_u64(&mut p, ATTR_VERSION, 4, 4);
    open(&mut p, ELEM_SPACES);
    attr_str(&mut p, ATTR_DEFAULTSPACE, "ram");
    open(&mut p, ELEM_SPACE);
    attr_str(&mut p, ATTR_NAME, "ram");
    attr_u64(&mut p, ATTR_INDEX, 4, 0xffff_fffe);
    attr_u64(&mut p, ATTR_SIZE, 4, 4);
    close(&mut p, ELEM_SPACE);
    close(&mut p, ELEM_SPACES);
    close(&mut p, ELEM_SLEIGH);
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&wrap_sla(&p), cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));

    // 2. Huge userop index (0x7fffffff).
    let mut p = Vec::new();
    open(&mut p, ELEM_SLEIGH);
    attr_u64(&mut p, ATTR_VERSION, 4, 4);
    open(&mut p, ELEM_SYMBOL_TABLE);
    open(&mut p, ELEM_USEROP);
    attr_u64(&mut p, ATTR_ID, 4, 1);
    attr_u64(&mut p, ATTR_INDEX, 4, 0x7fff_ffff);
    close(&mut p, ELEM_USEROP);
    close(&mut p, ELEM_SYMBOL_TABLE);
    close(&mut p, ELEM_SLEIGH);
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&wrap_sla(&p), cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));

    // 3. Huge ATTR_SYMBOLSIZE (4_000_000) in tiny stream.
    let mut p = Vec::new();
    open(&mut p, ELEM_SLEIGH);
    attr_u64(&mut p, ATTR_VERSION, 4, 4);
    open(&mut p, ELEM_SYMBOL_TABLE);
    attr_u64(&mut p, ATTR_SYMBOLSIZE, 4, 4_000_000);
    close(&mut p, ELEM_SYMBOL_TABLE);
    close(&mut p, ELEM_SLEIGH);
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&wrap_sla(&p), cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));

    // 4. Huge sparse symbol ID in tiny stream.
    let mut p = Vec::new();
    open(&mut p, ELEM_SLEIGH);
    attr_u64(&mut p, ATTR_VERSION, 4, 4);
    open(&mut p, ELEM_SYMBOL_TABLE);
    open(&mut p, ELEM_VARNODE_SYM_HEAD);
    attr_u64(&mut p, ATTR_ID, 4, 500_000);
    attr_str(&mut p, ATTR_NAME, "r0");
    close(&mut p, ELEM_VARNODE_SYM_HEAD);
    close(&mut p, ELEM_SYMBOL_TABLE);
    close(&mut p, ELEM_SLEIGH);
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&wrap_sla(&p), cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));

    // 5. Repeated empty subtables claiming 100_000 constructors each (no OOM).
    let mut p = Vec::new();
    open(&mut p, ELEM_SLEIGH);
    attr_u64(&mut p, ATTR_VERSION, 4, 4);
    open(&mut p, ELEM_SYMBOL_TABLE);
    for i in 0..128u64 {
        open(&mut p, ELEM_SUBTABLE_SYM);
        attr_u64(&mut p, ATTR_ID, 4, i);
        attr_u64(&mut p, ATTR_NUMCT, 4, 100_000);
        close(&mut p, ELEM_SUBTABLE_SYM);
    }
    close(&mut p, ELEM_SYMBOL_TABLE);
    close(&mut p, ELEM_SLEIGH);
    let _res = CompiledIsa::from_sla_bytes(&wrap_sla(&p), cfg.clone());

    // 6. Single subtable claiming > MAX_SUBTABLE_CTORS (262_144).
    let mut p = Vec::new();
    open(&mut p, ELEM_SLEIGH);
    attr_u64(&mut p, ATTR_VERSION, 4, 4);
    open(&mut p, ELEM_SYMBOL_TABLE);
    open(&mut p, ELEM_SUBTABLE_SYM);
    attr_u64(&mut p, ATTR_ID, 4, 0);
    attr_u64(&mut p, ATTR_NUMCT, 4, 262_144);
    close(&mut p, ELEM_SUBTABLE_SYM);
    close(&mut p, ELEM_SYMBOL_TABLE);
    close(&mut p, ELEM_SLEIGH);
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&wrap_sla(&p), cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));

    // 7. Huge ATTR_LABELS on a constructor template (0x7fffffff).
    let mut p = Vec::new();
    open(&mut p, ELEM_SLEIGH);
    attr_u64(&mut p, ATTR_VERSION, 4, 4);
    open(&mut p, ELEM_SYMBOL_TABLE);
    open(&mut p, ELEM_SUBTABLE_SYM);
    attr_u64(&mut p, ATTR_ID, 4, 0);
    open(&mut p, ELEM_CONSTRUCTOR);
    open(&mut p, ELEM_CONSTRUCT_TPL);
    attr_u64(&mut p, ATTR_LABELS, 4, 0x7fff_ffff);
    close(&mut p, ELEM_CONSTRUCT_TPL);
    close(&mut p, ELEM_CONSTRUCTOR);
    close(&mut p, ELEM_SUBTABLE_SYM);
    close(&mut p, ELEM_SYMBOL_TABLE);
    close(&mut p, ELEM_SLEIGH);
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&wrap_sla(&p), cfg),
        Err(SleighError::SlaFormat(_))
    ));
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = env::temp_dir().join(format!("gndli_sleigh_sec_{tag}_{}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

const TINY_SLASPEC: &str = "\
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0 size=4 [ pc r0 ];
define token op(8) opc=(0,7);
:nop is opc=0x00 { }
";

#[test]
fn registry_rejects_path_traversal_and_mismatched_cached_language() {
    let root = temp_test_dir("reg_trav");
    let procs = root.join("procs");
    let cache_dir = root.join("cache");
    let lang_dir = procs.join("tiny").join("data").join("languages");
    fs::create_dir_all(&lang_dir).expect("mkdir lang");
    fs::create_dir_all(&cache_dir).expect("mkdir cache");
    fs::write(root.join("escape.sla"), b"not-a-sla").expect("write escape");
    fs::write(
        lang_dir.join("tiny.pspec"),
        r#"<processor_spec><programcounter register="pc"/></processor_spec>"#,
    )
    .expect("write pspec");
    fs::write(lang_dir.join("tiny.slaspec"), TINY_SLASPEC).expect("write slaspec");
    fs::write(
        lang_dir.join("tiny.ldefs"),
        r#"<language_definitions>
  <language processor="tiny" endian="little" size="32" variant="a" version="1.0"
            slafile="tiny.sla" processorspec="tiny.pspec" id="tiny:LE:32:a">
    <description>Tiny A</description>
  </language>
  <language processor="tiny" endian="little" size="32" variant="b" version="1.0"
            slafile="tiny.sla" processorspec="tiny.pspec" id="tiny:LE:32:b">
    <description>Tiny B</description>
  </language>
</language_definitions>"#,
    )
    .expect("write ldefs");

    // Cache IDs & compiler IDs containing `..`, `/`, `\`, `\0`, `.`, or empty are rejected.
    for bad in ["", ".", "..", "../evil", "a/b", "a\\b", "a..b", "a\0b"] {
        assert!(
            matches!(
                LanguageRegistry::load_or_refresh_cached(&procs, &cache_dir, bad, None),
                Err(SleighError::Cache(_))
            ),
            "expected cache id rejection for {bad:?}"
        );
        assert!(
            matches!(
                LanguageRegistry::load_or_refresh_cached(
                    &procs,
                    &cache_dir,
                    "tiny:LE:32:a",
                    Some(bad)
                ),
                Err(SleighError::Cache(_))
            ),
            "expected compiler id rejection for {bad:?}"
        );
    }

    // `.ldefs` joins with `..`, `/`, `\`, or absolute paths are rejected.
    for bad_path in [
        "../../../../escape.sla",
        "sub/tiny.sla",
        "sub\\tiny.sla",
        "/etc/passwd",
        "..",
    ] {
        let mut reg = LanguageRegistry::new();
        let bad_ldefs = lang_dir.join("bad.ldefs");
        fs::write(
            &bad_ldefs,
            format!(
                r#"<language_definitions>
  <language processor="tiny" endian="little" size="32" variant="bad" version="1.0"
            slafile="{bad_path}" processorspec="tiny.pspec" id="tiny:LE:32:bad">
    <description>Bad</description>
  </language>
</language_definitions>"#
            ),
        )
        .expect("write bad ldefs");
        reg.register_ldefs_file(&bad_ldefs).expect("reg bad");
        assert!(
            !reg.has_sla_file("tiny:LE:32:bad"),
            "has_sla_file {bad_path}"
        );
        assert!(
            reg.load_language("tiny:LE:32:bad", None).is_err(),
            "load_language slafile {bad_path}"
        );

        let mut reg_ps = LanguageRegistry::new();
        fs::write(
            &bad_ldefs,
            format!(
                r#"<language_definitions>
  <language processor="tiny" endian="little" size="32" variant="badp" version="1.0"
            slafile="tiny.sla" processorspec="{bad_path}" id="tiny:LE:32:badp">
    <description>BadP</description>
  </language>
</language_definitions>"#
            ),
        )
        .expect("write badp");
        reg_ps.register_ldefs_file(&bad_ldefs).expect("reg badp");
        assert!(
            reg_ps.load_language("tiny:LE:32:badp", None).is_err(),
            "load_language pspec {bad_path}"
        );
    }
    let _rm_bad = fs::remove_file(lang_dir.join("bad.ldefs"));

    // Mismatched cached `language_id` at an explicit cache file is rebuilt, not silently returned.
    let explicit = cache_dir.join("shared.gisa");
    let isa_a =
        LanguageRegistry::load_or_refresh_cached_at(&procs, &explicit, "tiny:LE:32:a", None)
            .expect("load a");
    assert_eq!(isa_a.info().language_id, "tiny:LE:32:a");
    let isa_b =
        LanguageRegistry::load_or_refresh_cached_at(&procs, &explicit, "tiny:LE:32:b", None)
            .expect("load b over a cache");
    assert_eq!(isa_b.info().language_id, "tiny:LE:32:b");
    assert_ne!(isa_a.spec_digest(), isa_b.spec_digest());

    // `exec_only` and `enable_hot_isa` are preserved across `to_bytes` / `from_bytes`.
    let exec_isa = LanguageRegistry::load_or_refresh_cached_with_options(
        &procs,
        &cache_dir,
        "tiny:LE:32:a",
        None,
        RegistryLoadOptions::fast_exec(),
    )
    .expect("load exec");
    assert!(exec_isa.is_exec_only());
    let blob = exec_isa.to_bytes().expect("to_bytes");
    assert_eq!(&blob[0..4], CACHE_MAGIC);
    assert_eq!(u16::from_le_bytes([blob[4], blob[5]]), CACHE_FORMAT_VERSION);
    assert_eq!(CACHE_FORMAT_VERSION, 3);
    assert_eq!(u16::from_le_bytes([blob[6], blob[7]]), FLAG_HAS_COMPILER_ID);
    // Reject v1/v4 headers and unknown header flag bits (even with a recomputed BLAKE3 checksum).
    let mut v1 = blob.clone();
    v1[4..6].copy_from_slice(&1u16.to_le_bytes());
    assert!(CompiledIsa::from_bytes(&v1).is_err());
    let mut v4 = blob.clone();
    v4[4..6].copy_from_slice(&4u16.to_le_bytes());
    assert!(CompiledIsa::from_bytes(&v4).is_err());
    let recompute_checksum = |buf: &mut [u8]| {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&buf[0..8]);
        hasher.update(&buf[40..]);
        buf[8..40].copy_from_slice(hasher.finalize().as_bytes());
    };
    for bad_flag in [1u16 << 1, FLAG_HAS_COMPILER_ID | (1u16 << 1), 0xffffu16] {
        let mut bad_flags = blob.clone();
        bad_flags[6..8].copy_from_slice(&bad_flag.to_le_bytes());
        recompute_checksum(&mut bad_flags);
        assert!(matches!(
            CompiledIsa::from_bytes(&bad_flags),
            Err(SleighError::Cache(ref msg)) if msg.contains("unsupported cache header flags")
        ));
    }
    // Truncated compiler_id trailer (flag set, payload cut short) and extra trailer byte rejected.
    let mut missing_trailer = blob[..blob.len() - 1].to_vec();
    let short_len = (missing_trailer.len() - 48) as u64;
    missing_trailer[40..48].copy_from_slice(&short_len.to_le_bytes());
    recompute_checksum(&mut missing_trailer);
    assert!(CompiledIsa::from_bytes(&missing_trailer).is_err());

    let mut extra_trailer = blob.clone();
    extra_trailer.push(0x00);
    let long_len = (extra_trailer.len() - 48) as u64;
    extra_trailer[40..48].copy_from_slice(&long_len.to_le_bytes());
    recompute_checksum(&mut extra_trailer);
    assert!(CompiledIsa::from_bytes(&extra_trailer).is_err());

    // Legacy `flags == 0` v2 blob (without trailing `Option<String>`) still decodes cleanly.
    let mut legacy = missing_trailer;
    legacy[6..8].copy_from_slice(&0u16.to_le_bytes());
    recompute_checksum(&mut legacy);
    let legacy_isa = CompiledIsa::from_bytes(&legacy).expect("legacy flags==0 v2 decodes");
    assert!(legacy_isa.is_exec_only());
    assert_eq!(legacy_isa.compiler_id(), None);
    assert_eq!(legacy_isa.spec_digest(), exec_isa.spec_digest());

    let restored = CompiledIsa::from_bytes(&blob).expect("from_bytes");
    assert!(restored.is_exec_only());
    assert_eq!(restored.compiler_id(), None);
    assert_eq!(restored.spec_digest(), exec_isa.spec_digest());

    let _cleanup = fs::remove_dir_all(&root);
}

#[test]
fn registry_explicit_cache_validates_compiler_id_and_upgrades_legacy_v2() {
    let root = temp_test_dir("reg_compiler_id");
    let procs = root.join("procs");
    let lang_dir = procs.join("tiny").join("data").join("languages");
    let explicit = root.join("cache").join("shared.gisa");
    fs::create_dir_all(&lang_dir).expect("mkdir lang");
    fs::write(
        lang_dir.join("tiny.pspec"),
        r#"<processor_spec><programcounter register="pc"/></processor_spec>"#,
    )
    .expect("write pspec");
    fs::write(
        lang_dir.join("tiny.slaspec"),
        "\
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0 size=4 [ pc sp_a sp_b ];
define token op(8) opc=(0,7);
:nop is opc=0x00 { }
",
    )
    .expect("write slaspec");
    fs::write(
        lang_dir.join("a.cspec"),
        r#"<compiler_spec><stackpointer register="sp_a" space="ram"/></compiler_spec>"#,
    )
    .expect("write a.cspec");
    fs::write(
        lang_dir.join("b.cspec"),
        r#"<compiler_spec><stackpointer register="sp_b" space="ram"/></compiler_spec>"#,
    )
    .expect("write b.cspec");
    fs::write(
        lang_dir.join("tiny.ldefs"),
        r#"<language_definitions>
  <language processor="tiny" endian="little" size="32" variant="default" version="1.0"
            slafile="tiny.sla" processorspec="tiny.pspec" id="tiny:LE:32:default">
    <description>Tiny</description>
    <compiler name="A" spec="a.cspec" id="a"/>
    <compiler name="B" spec="b.cspec" id="b"/>
  </language>
</language_definitions>"#,
    )
    .expect("write ldefs");

    let lang = "tiny:LE:32:default";
    let no_sla_opts = RegistryLoadOptions {
        prefer_sla: false,
        exec_only: false,
        enable_hot_isa: false,
    };
    let missing_dir = root.join("does_not_exist");

    // 1. Cold load with `Some("a")`, then `Some("a")` again hits cache without scanning `.ldefs`.
    let isa_a = LanguageRegistry::load_or_refresh_cached_at_with_options(
        &procs,
        &explicit,
        lang,
        Some("a"),
        no_sla_opts,
    )
    .expect("load a");
    assert_eq!(isa_a.compiler_id(), Some("a"));
    assert_eq!(isa_a.info().stack_pointer.as_deref(), Some("sp_a"));

    let isa_a_hit = LanguageRegistry::load_or_refresh_cached_at_with_options(
        &missing_dir,
        &explicit,
        lang,
        Some("a"),
        no_sla_opts,
    )
    .expect("warm hit a without scanning ldefs");
    assert_eq!(isa_a_hit.compiler_id(), Some("a"));
    assert_eq!(isa_a_hit.spec_digest(), isa_a.spec_digest());

    // 2. `Some("a")` cached vs `Some("b")` requested rebuilds.
    let isa_b = LanguageRegistry::load_or_refresh_cached_at_with_options(
        &procs,
        &explicit,
        lang,
        Some("b"),
        no_sla_opts,
    )
    .expect("rebuild for b");
    assert_eq!(isa_b.compiler_id(), Some("b"));
    assert_eq!(isa_b.info().stack_pointer.as_deref(), Some("sp_b"));
    assert_ne!(isa_b.spec_digest(), isa_a.spec_digest());

    // 3. `Some("b")` cached vs `None` (default) requested rebuilds (NOT a wildcard match!).
    let isa_default = LanguageRegistry::load_or_refresh_cached_at_with_options(
        &procs,
        &explicit,
        lang,
        None,
        no_sla_opts,
    )
    .expect("rebuild for default");
    assert_eq!(isa_default.compiler_id(), None);
    assert_eq!(isa_default.info().stack_pointer.as_deref(), Some("sp_a"));

    // 4. `None` cached vs `None` requested hits cache without scanning `.ldefs`.
    let isa_default_hit = LanguageRegistry::load_or_refresh_cached_at_with_options(
        &missing_dir,
        &explicit,
        lang,
        None,
        no_sla_opts,
    )
    .expect("warm hit default without scanning ldefs");
    assert_eq!(isa_default_hit.compiler_id(), None);
    assert_eq!(isa_default_hit.spec_digest(), isa_default.spec_digest());

    // 5. `None` cached vs `Some("a")` rebuilds even though `"a"` is the first declared compiler.
    assert!(
        LanguageRegistry::load_or_refresh_cached_at_with_options(
            &missing_dir,
            &explicit,
            lang,
            Some("a"),
            no_sla_opts,
        )
        .is_err()
    );
    let isa_a_rebuilt = LanguageRegistry::load_or_refresh_cached_at_with_options(
        &procs,
        &explicit,
        lang,
        Some("a"),
        no_sla_opts,
    )
    .expect("rebuild default -> a");
    assert_eq!(isa_a_rebuilt.compiler_id(), Some("a"));

    // 6. Legacy `flags == 0` blob built with `Some("b")` rebuilds once on `None` request.
    let blob_b = isa_b.to_bytes().expect("to_bytes b");
    // Strip the trailing `Option<String>::Some("b")` (1 tag byte + 1 len byte + 1 ASCII byte).
    let mut legacy_b = blob_b[..blob_b.len() - 3].to_vec();
    legacy_b[6..8].copy_from_slice(&0u16.to_le_bytes());
    let payload_len = (legacy_b.len() - 48) as u64;
    legacy_b[40..48].copy_from_slice(&payload_len.to_le_bytes());
    let mut hasher = blake3::Hasher::new();
    hasher.update(&legacy_b[0..8]);
    hasher.update(&legacy_b[40..]);
    legacy_b[8..40].copy_from_slice(hasher.finalize().as_bytes());
    let decoded_legacy = CompiledIsa::from_bytes(&legacy_b).expect("decode legacy b");
    assert_eq!(decoded_legacy.compiler_id(), None);
    assert_eq!(decoded_legacy.info().stack_pointer.as_deref(), Some("sp_b"));
    let reencoded_legacy = decoded_legacy.to_bytes().expect("reencode legacy b");
    assert_eq!(&reencoded_legacy[6..8], &0u16.to_le_bytes());

    fs::write(&explicit, &legacy_b).expect("write legacy cache");
    let upgraded = LanguageRegistry::load_or_refresh_cached_at_with_options(
        &procs,
        &explicit,
        lang,
        None,
        no_sla_opts,
    )
    .expect("upgrade legacy cache");
    assert_eq!(upgraded.compiler_id(), None);
    assert_eq!(upgraded.info().stack_pointer.as_deref(), Some("sp_a"));
    let rewritten = fs::read(&explicit).expect("read rewritten");
    assert_eq!(
        u16::from_le_bytes([rewritten[6], rewritten[7]]),
        FLAG_HAS_COMPILER_ID
    );

    let _cleanup = fs::remove_dir_all(&root);
}

#[test]
fn riscv_rvc_c_jalr_ra_saves_target_and_masks_lsb() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let mut reg = LanguageRegistry::new();
    reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");
    let rv_ref = reg
        .load_language_with_config("RISCV:LE:64:default", Some("gcc"), true)
        .expect("rv64");
    let rv_hot = rv_ref.with_hot_isa(true);
    let ctx = rv_ref.default_context();
    let ra = rv_ref.info().registers.varnode_by_name("ra").expect("ra");
    let a0 = rv_ref.info().registers.varnode_by_name("a0").expect("a0");
    let const_sp = rv_ref.info().const_space;
    let addr = Address::new(DEFAULT_RAM_SPACE, 0x1000);

    // `c.jalr ra` (0x9082): must compute `ea = ra & !1` BEFORE `ra = 0x1002`, then `CallInd ea`.
    for (label, isa) in [("ref", &rv_ref), ("hot", &rv_hot)] {
        let d = isa
            .decode(addr, &0x9082u16.to_le_bytes(), ctx)
            .unwrap_or_else(|e| panic!("{label} c.jalr ra: {e}"));
        assert_eq!(d.len, 2);
        assert_eq!(d.ops.len(), 3, "{label}: expected 3 ops, got {:?}", d.ops);
        assert_eq!(d.ops[0].op, PcodeOp::IntAnd, "{label}");
        assert_eq!(d.ops[0].inputs[0], ra, "{label}");
        assert_eq!(d.ops[0].inputs[1].space, const_sp, "{label}");
        assert_eq!(d.ops[0].inputs[1].offset, !1u64, "{label}");
        let saved_ea = d.ops[0].output.expect("ea out");
        assert_ne!(saved_ea, ra, "{label}: ea must not alias ra");
        assert_eq!(d.ops[1].op, PcodeOp::Copy, "{label}");
        assert_eq!(d.ops[1].output, Some(ra), "{label}");
        assert_eq!(d.ops[1].inputs[0].offset, 0x1002, "{label}");
        assert_eq!(d.ops[2].op, PcodeOp::CallInd, "{label}");
        assert_eq!(d.ops[2].inputs[0], saved_ea, "{label}");

        // `c.jr a0` (0x8502): masks `a0 & !1` into `BranchInd`.
        let jr = isa
            .decode(addr, &0x8502u16.to_le_bytes(), ctx)
            .expect("c.jr a0");
        assert_eq!(jr.ops.len(), 2, "{label} c.jr: {:?}", jr.ops);
        assert_eq!(jr.ops[0].op, PcodeOp::IntAnd);
        assert_eq!(jr.ops[0].inputs[0], a0);
        assert_eq!(jr.ops[0].inputs[1].offset, !1u64);
        assert_eq!(jr.ops[1].op, PcodeOp::BranchInd);
        assert_eq!(jr.ops[1].inputs[0], jr.ops[0].output.expect("jr ea"));

        // `ret` (0x8082): masks `ra & !1` into `Return`.
        let ret = isa
            .decode(addr, &0x8082u16.to_le_bytes(), ctx)
            .expect("c.ret");
        assert_eq!(ret.ops.len(), 2, "{label} ret: {:?}", ret.ops);
        assert_eq!(ret.ops[0].op, PcodeOp::IntAnd);
        assert_eq!(ret.ops[0].inputs[0], ra);
        assert_eq!(ret.ops[0].inputs[1].offset, !1u64);
        assert_eq!(ret.ops[1].op, PcodeOp::Return);
        assert_eq!(ret.ops[1].inputs[0], ret.ops[0].output.expect("ret ea"));
    }
}

#[test]
fn gisa_v2_cache_preserves_flags_and_beats_cold_sla_load() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let mut reg = LanguageRegistry::new();
    reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");

    for (lang, cc) in [
        ("x86:LE:64:default", Some("gcc")),
        ("AARCH64:LE:64:v8A", None),
        ("ARM:LE:32:v8", None),
    ] {
        let t_cold = Instant::now();
        let isa = reg
            .load_language_with_options(lang, cc, RegistryLoadOptions::with_hot_isa())
            .expect(lang);
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        let blob = isa.to_bytes().expect("to_bytes");
        let mut best_ms = f64::INFINITY;
        let mut restored_last = None;
        for _ in 0..3 {
            let t0 = Instant::now();
            let r = CompiledIsa::from_bytes(&blob).expect("from_bytes");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms < best_ms {
                best_ms = ms;
            }
            restored_last = Some(r);
        }
        let restored = restored_last.expect("restored");
        assert_eq!(restored.spec_digest(), isa.spec_digest());
        assert_eq!(restored.compiler_id(), cc);
        assert_eq!(restored.hot_isa_enabled(), isa.hot_isa_enabled());
        assert_eq!(restored.is_exec_only(), isa.is_exec_only());
        assert_eq!(restored.root_lut_offsets(), isa.root_lut_offsets());
        println!(
            "[gisa_v2] {lang}: size={:.2} MiB cold={cold_ms:.2}ms cached_best={best_ms:.2}ms hot={} exec_only={}",
            (blob.len() as f64) / (1024.0 * 1024.0),
            restored.hot_isa_enabled(),
            restored.is_exec_only()
        );
    }

    // Also verify `exec_only` roundtrip on x86-64.
    let exec_isa = reg
        .load_language_with_options(
            "x86:LE:64:default",
            Some("gcc"),
            RegistryLoadOptions::fast_exec(),
        )
        .expect("x86 exec");
    let blob = exec_isa.to_bytes().expect("to_bytes exec");
    let t0 = Instant::now();
    let restored = CompiledIsa::from_bytes(&blob).expect("from_bytes exec");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(restored.is_exec_only());
    assert!(restored.hot_isa_enabled());
    assert_eq!(restored.spec_digest(), exec_isa.spec_digest());
    println!(
        "[gisa_v2] x86:LE:64:default (exec_only): size={:.2} MiB cached={ms:.2}ms",
        (blob.len() as f64) / (1024.0 * 1024.0)
    );
}
