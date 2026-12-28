//! Wave-13 integration tests for `gndli-query` deobfuscation upgrades (`ApiHashConfig`, pure-Rust
//! ELF32/ELF64 `.init_array`/`.eh_frame` section extraction, `run_init_array_overlay` x86 stack
//! sentinel push when `stack_top` is `None`), typed R8 metadata parsing, and strongly-typed
//! OASIS SARIF 2.1.0 serialization.

use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{AddrRange, Address, DEFAULT_RAM_SPACE, SourceRole};
use gndli_emu::{Emulator, PagePerm};
use gndli_ir::{BlockId, EffectOp, MemVer, MidBlock, MidFunc, Terminator, ValueInfo, ValueOrigin};
use gndli_query::{
    ApiHashAlgo, ApiHashConfig, ApiHashEncoding, Finding, FindingFidelity, InitArrayConfig,
    R8Mapping, SARIF_SCHEMA_URL, SARIF_VERSION, SarifLog, SarifLogOptions, SarifOptions,
    SarifRegion, SarifSourceRegion, SarifWitness, Severity, extract_elf_deobf_sections,
    findings_to_sarif, findings_to_sarif_json, findings_to_sarif_json_with_options,
    findings_to_sarif_log, findings_to_sarif_log_with_options, findings_to_sarif_with_options,
    hash_api_bytes_with_seed, hash_api_name_with, parse_init_array_slice, resolve_api_hash_with,
    run_init_array_overlay, scan_func_api_hashes_with,
};
use gndli_sleigh::{CompileConfig, CompiledIsa};

fn addr(off: u64) -> Address {
    Address::new(DEFAULT_RAM_SPACE, off)
}

#[test]
fn api_hash_config_custom_wordlist_seed_utf16le_and_scan() {
    // 1. Custom wordlist + custom seed across all 4 algorithms.
    let words = ["CustomVaultOpen", "NtSecretSyscall"];
    for algo in ApiHashAlgo::ALL {
        let cfg = ApiHashConfig {
            wordlist: Some(&words),
            include_builtin: false,
            seed: Some(0x1337_4242),
            encoding: ApiHashEncoding::Utf8,
            uppercase: false,
            include_nul: false,
        };
        let digest = hash_api_name_with(algo, "CustomVaultOpen", &cfg);
        assert_eq!(
            digest,
            hash_api_bytes_with_seed(algo, b"CustomVaultOpen", Some(0x1337_4242))
        );
        let hits = resolve_api_hash_with(algo, digest, &cfg);
        assert_eq!(hits, vec!["CustomVaultOpen".to_string()]);
    }

    // 2. Windows module-name style UTF-16LE + uppercase + trailing NUL (ROR13).
    let mods = ["kernel32.dll", "ntdll.dll"];
    let win_cfg = ApiHashConfig {
        wordlist: Some(&mods),
        include_builtin: false,
        seed: None,
        encoding: ApiHashEncoding::Utf16Le,
        uppercase: true,
        include_nul: true,
    };
    let mut manual_utf16: Vec<u8> = "KERNEL32.DLL"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    manual_utf16.extend_from_slice(&[0, 0]);
    let expected = hash_api_bytes_with_seed(ApiHashAlgo::Ror13, &manual_utf16, None);
    assert_eq!(
        hash_api_name_with(ApiHashAlgo::Ror13, "kernel32.dll", &win_cfg),
        expected
    );
    assert_eq!(
        resolve_api_hash_with(ApiHashAlgo::Ror13, expected, &win_cfg),
        vec!["kernel32.dll".to_string()]
    );

    // 3. `scan_func_api_hashes_with` recovers the custom UTF-16LE constant from a MidFunc.
    let mut mid = MidFunc {
        name: "hash_scan".into(),
        entry_addr: addr(0x4000),
        addr_bits: 64,
        big_endian: false,
        entry: BlockId(0),
        entry_mem: MemVer(0),
        mem_versions: 1,
        values: Vec::new(),
        exprs: Vec::new(),
        effects: Vec::new(),
        origin_addrs: Vec::new(),
        slots: Vec::new(),
        load_guards: Vec::new(),
        high_vars: Vec::new(),
        blocks: BTreeMap::new(),
        params: Vec::new(),
        returns: Vec::new(),
        diagnostics: Vec::new(),
        sp_reg: None,
        fp_reg: None,
        extrapop: 0,
        stack_growth_positive: false,
        default_space: DEFAULT_RAM_SPACE,
        register_space: gndli_core::AddressSpaceId(1),
        unique_space: gndli_core::AddressSpaceId(2),
        const_space: gndli_core::AddressSpaceId(3),
    };
    let e_hash = mid.const_expr(32, u128::from(expected));
    let dst = mid.alloc_value(ValueInfo::new(32, ValueOrigin::Synthetic));
    let eid = mid.alloc_effect(EffectOp::Assign { dst, expr: e_hash }, Some(addr(0x4004)));
    let ret_expr = mid.value_expr(dst);
    let _prev = mid.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: Vec::new(),
            mem_phi: None,
            effects: vec![eid],
            term: Terminator::Return(vec![ret_expr]),
            origin_range: AddrRange::new(DEFAULT_RAM_SPACE, 0x4000, 0x4010).expect("range"),
            is_internal: false,
        },
    );
    let scanned = scan_func_api_hashes_with(&mid, &win_cfg);
    assert!(
        scanned.iter().any(|h| {
            h.algo == ApiHashAlgo::Ror13
                && h.hash == expected
                && h.site == Some(addr(0x4004))
                && h.candidates == vec!["kernel32.dll".to_string()]
        }),
        "expected custom UTF-16LE API hash hit, got {scanned:?}"
    );
}

fn build_synthetic_elf(
    is_64: bool,
    big_endian: bool,
    init_bytes: &[u8],
    eh_bytes: &[u8],
) -> Vec<u8> {
    let shstrtab: &[u8] = b"\0.shstrtab\0.init_array\0.eh_frame\0.bss\0";
    let ehdr_size = if is_64 { 64usize } else { 52usize };
    let shdr_size = if is_64 { 64usize } else { 40usize };

    let mut img = vec![0u8; ehdr_size];
    let shstr_off = img.len();
    img.extend_from_slice(shstrtab);
    let init_off = img.len();
    img.extend_from_slice(init_bytes);
    let eh_off = img.len();
    img.extend_from_slice(eh_bytes);
    let shoff = img.len();

    let put_u16 = |buf: &mut [u8], off: usize, v: u16| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 2].copy_from_slice(&b);
    };
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 4].copy_from_slice(&b);
    };
    let put_u64 = |buf: &mut [u8], off: usize, v: u64| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 8].copy_from_slice(&b);
    };

    img[..4].copy_from_slice(b"\x7fELF");
    img[4] = if is_64 { 2 } else { 1 };
    img[5] = if big_endian { 2 } else { 1 };
    if is_64 {
        put_u64(&mut img, 40, shoff as u64);
        put_u16(&mut img, 58, shdr_size as u16);
        put_u16(&mut img, 60, 5);
        put_u16(&mut img, 62, 1);
    } else {
        put_u32(&mut img, 32, shoff as u32);
        put_u16(&mut img, 46, shdr_size as u16);
        put_u16(&mut img, 48, 5);
        put_u16(&mut img, 50, 1);
    }

    // 5 section headers: NULL, .shstrtab, .init_array, .eh_frame, .bss (SHT_NOBITS).
    let specs: [(u32, u32, u64, usize, usize); 5] = [
        (0, 0, 0, 0, 0),
        (1, 3, 0, shstr_off, shstrtab.len()),
        (11, 14, 0x60_1000, init_off, init_bytes.len()),
        (23, 1, 0x40_2000, eh_off, eh_bytes.len()),
        (33, 8, 0x60_8000, 0xffff_0000, 0x2000),
    ];
    for (name_off, sh_type, vaddr, off, size) in specs {
        let base = img.len();
        img.resize(base + shdr_size, 0);
        put_u32(&mut img, base, name_off);
        put_u32(&mut img, base + 4, sh_type);
        if is_64 {
            put_u64(&mut img, base + 16, vaddr);
            put_u64(&mut img, base + 24, off as u64);
            put_u64(&mut img, base + 32, size as u64);
        } else {
            put_u32(&mut img, base + 12, vaddr as u32);
            put_u32(&mut img, base + 16, off as u32);
            put_u32(&mut img, base + 20, size as u32);
        }
    }
    img
}

#[test]
fn elf32_and_elf64_deobf_section_extractor_and_bounds_checks() {
    // ELF64 little-endian with real ptrs + 0 and u64::MAX sentinels.
    let mut init64 = Vec::new();
    for v in [0u64, 0x40_1100, u64::MAX, 0x40_1200] {
        init64.extend_from_slice(&v.to_le_bytes());
    }
    let eh_payload = b"\x14\x00\x00\x00test_eh_frame";
    let elf64 = build_synthetic_elf(true, false, &init64, eh_payload);
    let secs64 = extract_elf_deobf_sections(&elf64).expect("ELF64 extract");
    assert_eq!(secs64.ptr_bytes, 8);
    assert!(!secs64.big_endian);
    let ia64 = secs64.init_array.expect(".init_array");
    assert_eq!(ia64.vaddr, 0x60_1000);
    assert_eq!(
        parse_init_array_slice(ia64.bytes, DEFAULT_RAM_SPACE, 8, false, 16),
        vec![addr(0x40_1100), addr(0x40_1200)]
    );
    let ef64 = secs64.eh_frame.expect(".eh_frame");
    assert_eq!(ef64.vaddr, 0x40_2000);
    assert_eq!(ef64.bytes, eh_payload);

    // ELF32 big-endian.
    let mut init32_be = Vec::new();
    for v in [u32::MAX, 0x0804_9000, 0, 0x0804_9100] {
        init32_be.extend_from_slice(&v.to_be_bytes());
    }
    let elf32_be = build_synthetic_elf(false, true, &init32_be, b"EH32");
    let secs32 = extract_elf_deobf_sections(&elf32_be).expect("ELF32 BE extract");
    assert_eq!(secs32.ptr_bytes, 4);
    assert!(secs32.big_endian);
    let ia32 = secs32.init_array.expect(".init_array");
    assert_eq!(
        parse_init_array_slice(ia32.bytes, DEFAULT_RAM_SPACE, 4, true, 16),
        vec![addr(0x0804_9000), addr(0x0804_9100)]
    );
    assert_eq!(secs32.eh_frame.expect(".eh_frame").bytes, b"EH32");

    // Adversarial/truncated slices fail cleanly without panicking.
    assert!(extract_elf_deobf_sections(b"not an elf").is_err());
    assert!(extract_elf_deobf_sections(&elf64[..48]).is_err());
    assert!(extract_elf_deobf_sections(&elf64[..elf64.len() - 8]).is_err());
    let mut bad_class = elf64.clone();
    bad_class[4] = 9;
    assert!(extract_elf_deobf_sections(&bad_class).is_err());
    let mut bad_shstr = elf64;
    bad_shstr[62..64].copy_from_slice(&99u16.to_le_bytes());
    assert!(extract_elf_deobf_sections(&bad_shstr).is_err());
}

const MINI_X86_LIKE_SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x00 size=8 [ RIP RSP RAX ];
define token opbyte (8)
    op = (0,7);
:MARK is op=0x01 {
    *[ram]:8 0x2000:8 = 0xdeadbeefcafebabe:8;
}
:RET is op=0xc3 {
    local tgt:8 = *[ram]:8 RSP;
    RSP = RSP + 8;
    return [tgt];
}
"#;

#[test]
fn run_init_array_overlay_pushes_sentinel_on_current_sp_when_stack_top_none() {
    let isa = Arc::new(
        CompiledIsa::from_slaspec_str(
            "mini_x86.slaspec",
            MINI_X86_LIKE_SLASPEC,
            CompileConfig::default(),
        )
        .expect("compile mini x86 slaspec"),
    );
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x70000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map stack");

    // Constructor at 0x1000: MARK; RET
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x1000), &[0x01, 0xc3], true)
        .expect("write ctor");

    let cfg = InitArrayConfig::new(Address::new(ram, 0x9000_0000));
    assert!(cfg.stack_top.is_none());

    // 1. Null SP fails cleanly and restores emulator state.
    emu.set_reg("RSP", 0).expect("set null RSP");
    assert!(run_init_array_overlay(&mut emu, &[Address::new(ram, 0x1000)], &cfg).is_err());

    // 2. Unmapped SP fails cleanly without raw-mapping fault bypass.
    emu.set_reg("RSP", 0x5555_0000).expect("set unmapped RSP");
    assert!(run_init_array_overlay(&mut emu, &[Address::new(ram, 0x1000)], &cfg).is_err());

    // 3. Mapped writable SP succeeds: sentinel is pushed onto current SP, RET lands on sentinel.
    emu.set_reg("RSP", 0x70800).expect("set valid RSP");
    let run = run_init_array_overlay(&mut emu, &[Address::new(ram, 0x1000)], &cfg)
        .expect("init_array with mapped SP");
    assert_eq!(run.outcomes.len(), 1);
    assert!(run.outcomes[0].reached_sentinel);
    assert!(run.outcomes[0].kept_state);
    assert_eq!(emu.get_reg("RSP").expect("read RSP"), 0x70800);
    let mut got = [0u8; 8];
    emu.mmu()
        .read_bytes_ro(Address::new(ram, 0x2000), &mut got)
        .expect("read marker");
    assert_eq!(got, 0xdead_beef_cafe_babe_u64.to_le_bytes());
}

#[test]
fn source_mount_tier_typed_r8_comment_metadata() {
    let mapping = "\
com.example.Alpha -> a.b:
# {\"id\":\"sourceFile\",\"fileName\":\"Alpha.java\"}
    1:5:void helper() -> h
# {\"id\":\"com.android.tools.r8.synthesized\"}
    6:9:void keep() -> k
# {\"id\":\"unknownFutureMeta\",\"extra\":123}
# not-json-comment
";
    let parsed =
        R8Mapping::parse(mapping, SourceRole::FirstParty, false).expect("parse R8 mapping");
    let cls = parsed.classes.get("a.b").expect("class a.b");
    assert_eq!(cls.source_file.as_deref(), Some("Alpha.java"));
    assert_eq!(cls.members.len(), 2);
    assert!(cls.members[0].is_synthesized);
    assert!(!cls.members[1].is_synthesized);
}

#[test]
fn sarif_typed_log_roundtrip_and_compat_parity() {
    let findings = vec![
        Finding {
            id: "CWE-121-111111111111".to_string(),
            rule_id: "CWE-121".to_string(),
            cwe: Some("CWE-121".to_string()),
            title: "Stack-based Buffer Overflow".to_string(),
            severity: Severity::High,
            fidelity: FindingFidelity::F3,
            func_addr: addr(0x40_1000),
            site_addr: addr(0x40_1020),
            message: "strcpy overflow".to_string(),
            evidence: vec!["gndql:CWE-121:strcpy".to_string()],
        },
        Finding {
            id: "CUSTOM-001-222222222222".to_string(),
            rule_id: "CUSTOM-001".to_string(),
            cwe: None,
            title: "High-half kernel write".to_string(),
            severity: Severity::Medium,
            fidelity: FindingFidelity::F1,
            func_addr: addr(0xffff_8000_0000_1000),
            site_addr: addr(0xffff_8000_0000_1040),
            message: "kernel store".to_string(),
            evidence: Vec::new(),
        },
    ];

    let typed_witnesses = BTreeMap::from([(
        "CWE-121-111111111111".to_string(),
        SarifWitness::Map(BTreeMap::from([
            ("argv1".to_string(), SarifWitness::Str("AAAA".to_string())),
            ("len".to_string(), SarifWitness::Int(256)),
            ("verified".to_string(), SarifWitness::Bool(true)),
        ])),
    )]);
    let typed_regions = BTreeMap::from([(
        "CUSTOM-001-222222222222".to_string(),
        SarifSourceRegion {
            source_uri: "src/kernel.c".to_string(),
            region: SarifRegion {
                start_line: 10,
                start_column: Some(8),
                end_line: Some(4),
                end_column: Some(2),
                snippet: Some("*dst = val;".to_string()),
            },
        },
    )]);
    let log_opts = SarifLogOptions {
        witnesses: Some(&typed_witnesses),
        regions: Some(&typed_regions),
    };

    let log = findings_to_sarif_log_with_options("0.3.0", "file:///app.elf", &findings, &log_opts);
    assert_eq!(log.schema, SARIF_SCHEMA_URL);
    assert_eq!(log.version, SARIF_VERSION);
    assert_eq!(log.runs.len(), 1);
    let run = &log.runs[0];
    assert_eq!(run.tool.driver.rules.len(), 2);
    assert_eq!(run.tool.driver.rules[0].id, "CUSTOM-001");
    assert_eq!(run.tool.driver.rules[1].id, "CWE-121");
    assert_eq!(run.results[0].rule_index, 1);
    assert_eq!(run.results[1].rule_index, 0);
    assert_eq!(
        run.results[1].locations[0]
            .physical_location
            .address
            .absolute_address,
        -1
    );
    let reg = run.results[1].locations[0]
        .physical_location
        .region
        .as_ref()
        .expect("clamped region");
    assert_eq!(
        (reg.start_line, reg.end_line, reg.end_column),
        (10, Some(10), Some(8))
    );
    assert_eq!(
        run.results[1].locations[0]
            .physical_location
            .properties
            .as_ref()
            .expect("sourceArtifactUri")
            .source_artifact_uri,
        "src/kernel.c"
    );

    // JSON round-trip equality and exact parity with legacy `findings_to_sarif*` shims.
    let json_str =
        findings_to_sarif_json_with_options("0.3.0", "file:///app.elf", &findings, &log_opts)
            .expect("serialize SARIF JSON");
    let roundtripped: SarifLog = serde_json::from_str(&json_str).expect("deserialize SarifLog");
    assert_eq!(roundtripped, log);

    let legacy_witnesses = BTreeMap::from([(
        "CWE-121-111111111111".to_string(),
        serde_json::to_value(&typed_witnesses["CWE-121-111111111111"]).expect("witness value"),
    )]);
    let legacy_regions = BTreeMap::from([(
        "CUSTOM-001-222222222222".to_string(),
        (
            "src/kernel.c".to_string(),
            typed_regions["CUSTOM-001-222222222222"].region.clone(),
        ),
    )]);
    let legacy_val = findings_to_sarif_with_options(
        "0.3.0",
        "file:///app.elf",
        &findings,
        &SarifOptions {
            witnesses: Some(&legacy_witnesses),
            regions: Some(&legacy_regions),
        },
    );
    let typed_val: serde_json::Value = serde_json::from_str(&json_str).expect("parse JSON");
    assert_eq!(typed_val, legacy_val);

    let simple_log = findings_to_sarif_log("0.3.0", "file:///app.elf", &findings);
    let simple_json = findings_to_sarif_json("0.3.0", "file:///app.elf", &findings).expect("json");
    let simple_legacy = findings_to_sarif("0.3.0", "file:///app.elf", &findings);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&simple_json).expect("parse simple"),
        simple_legacy
    );
    assert_eq!(
        serde_json::from_str::<SarifLog>(&simple_json).expect("roundtrip simple"),
        simple_log
    );

    // Deeply nested untrusted witness payloads are rejected cleanly during Deserialize.
    let deep_json = format!("{}0{}", "[".repeat(80), "]".repeat(80));
    assert!(serde_json::from_str::<SarifWitness>(&deep_json).is_err());
}
