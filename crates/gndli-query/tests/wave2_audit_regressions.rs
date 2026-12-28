//! Regression tests for `#416` adversarial audit findings on Wave-2 `gndli-query` (`0e43265`).

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{Address, DEFAULT_RAM_SPACE, SourceRole};
use gndli_emu::{Emulator, PagePerm};
use gndli_query::{
    AnalysisScope, BinaryFlagEvidence, BuildProfile, ConfigFlagHint, ConfigFlagInferrer,
    DiffOracleCase, InferredFlagValue, InitArrayConfig, MacroCatalog, QemuOracleCase,
    QemuOracleResult, R8Mapping, SourceMountRegistry, TierBRunner, TierBRunnerConfig,
    VerifyRecompConfig, VerifyRecompEngine, VerifyRecompInputs, WxOepConfig, detect_wx_oep,
    find_bwrap, parse_eh_frame_fdes, run_init_array_overlay,
};
use gndli_sleigh::LanguageRegistry;

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    let d = env::temp_dir().join(format!("gndli_w2reg_{tag}_{}_{seq}", std::process::id()));
    let _rm = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).expect("mkdir");
    d
}

#[test]
fn major3_non_canonical_mounts_and_cc_parentdir_rejected() {
    let src = temp_dir("m3_src");
    let work = temp_dir("m3_work");
    let argv = vec!["/bin/true".to_string()];
    for bad_guest in [
        "/",
        "/usr/./local",
        "/usr//local",
        "/usr/local/",
        "/usr/.",
        "/sandbox/work/",
        "/sandbox/ref_bin",
        "/sandbox/qemu",
        "/sandbox/cc",
        "/sandbox/candidate",
    ] {
        let runner = TierBRunner::new(TierBRunnerConfig {
            allow_untrusted_build: true,
            extra_ro_binds: vec![(src.clone(), bad_guest.to_string())],
            ..TierBRunnerConfig::default()
        });
        assert!(
            runner.build_plan(&src, &work, &argv).is_err(),
            "expected `{bad_guest}` to be rejected"
        );
    }

    if find_bwrap().is_some() {
        let eng = VerifyRecompEngine::new(VerifyRecompConfig {
            cc_path: PathBuf::from("/usr/bin/../../usr/bin/gcc"),
            ..VerifyRecompConfig::default()
        });
        assert!(
            eng.verify_source("int main(void){return 0;}", &VerifyRecompInputs::default())
                .is_err()
        );
    }

    let _r1 = fs::remove_dir_all(&src);
    let _r2 = fs::remove_dir_all(&work);
}

#[test]
fn major1_and_2_and_truncation_in_verify_recomp() {
    if find_bwrap().is_none() || !Path::new("/usr/bin/gcc").is_file() {
        return;
    }

    // MAJOR 1: symlink `candidate` created by untrusted compiler is rejected.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = temp_dir("m1_fakecc");
        let fake_cc = dir.join("fake_cc.sh");
        fs::write(
            &fake_cc,
            "#!/bin/sh\nln -sf /usr/bin/true /sandbox/work/candidate\n",
        )
        .unwrap();
        let mut perms = fs::metadata(&fake_cc).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_cc, perms).unwrap();
        let eng = VerifyRecompEngine::new(VerifyRecompConfig {
            cc_path: fake_cc,
            ..VerifyRecompConfig::default()
        });
        let err = eng
            .verify_source("int main(void){return 0;}", &VerifyRecompInputs::default())
            .expect_err("symlink candidate must be rejected");
        assert!(err.to_string().contains("not a regular file"), "{err}");
        let _rm = fs::remove_dir_all(&dir);
    }

    // MAJOR 2: L2 cases have isolated RW `/sandbox/work` and RO `/sandbox/candidate`.
    let eng = VerifyRecompEngine::new(VerifyRecompConfig {
        profile: BuildProfile::StrictIsoC11,
        ..VerifyRecompConfig::default()
    });
    let c_iso = r#"
#include <stdio.h>
int main(void) {
    if (fopen("/sandbox/candidate", "r+b") != NULL) return 99;
    FILE *r = fopen("marker.txt", "rb");
    if (r != NULL) { fclose(r); return 55; }
    FILE *w = fopen("marker.txt", "wb");
    if (w == NULL) return 44;
    fputs("x", w);
    fclose(w);
    return 0;
}
"#;
    let ok_res = QemuOracleResult {
        exit_code: 0,
        stdout: vec![],
        stderr: vec![],
    };
    let inputs = VerifyRecompInputs {
        recorded_cases: &[
            DiffOracleCase {
                case: QemuOracleCase {
                    name: "c1".into(),
                    args: vec![],
                    stdin: vec![],
                },
                expected: ok_res.clone(),
            },
            DiffOracleCase {
                case: QemuOracleCase {
                    name: "c2".into(),
                    args: vec![],
                    stdin: vec![],
                },
                expected: ok_res,
            },
        ],
        ..VerifyRecompInputs::default()
    };
    let rep = eng.verify_source(c_iso, &inputs).expect("iso run");
    assert!(
        rep.l1_status.is_verified(),
        "stderr: {}",
        rep.compiler_stderr
    );
    assert!(rep.l2_status.is_verified(), "verdicts: {:?}", rep.cases);

    // MINOR: stdout > 4 MiB reports Inconclusive rather than Pass on matching 4 MiB prefix.
    let c_big = r#"
#include <stdio.h>
int main(void) {
    static char buf[4096];
    for (int i = 0; i < 4096; i++) buf[i] = 'A';
    for (int i = 0; i < 1025; i++) fwrite(buf, 1, 4096, stdout);
    return 0;
}
"#;
    let trunc_inputs = VerifyRecompInputs {
        recorded_cases: &[DiffOracleCase {
            case: QemuOracleCase {
                name: "big".into(),
                args: vec![],
                stdin: vec![],
            },
            expected: QemuOracleResult {
                exit_code: 0,
                stdout: vec![b'A'; 4 * 1024 * 1024],
                stderr: vec![],
            },
        }],
        ..VerifyRecompInputs::default()
    };
    let r_big = eng.verify_source(c_big, &trunc_inputs).expect("big run");
    assert!(r_big.l2_status.is_inconclusive(), "{:?}", r_big.l2_status);
}

#[test]
fn major5_eh_frame_unsigned_range_unknown_aug_and_uleb_overflow() {
    // sdata4 (0x1b) with address_range = 0x8000_0001 must decode unsigned (not sign-extended).
    let mut eh = Vec::new();
    eh.extend_from_slice(&13u32.to_le_bytes());
    eh.extend_from_slice(&0u32.to_le_bytes());
    eh.push(1);
    eh.extend_from_slice(b"zR\0");
    eh.extend_from_slice(&[1, 0x78, 16, 1, 0x1b]);
    let id_off = eh.len() + 4;
    eh.extend_from_slice(&12u32.to_le_bytes());
    eh.extend_from_slice(&(id_off as u32).to_le_bytes());
    eh.extend_from_slice(&0i32.to_le_bytes());
    eh.extend_from_slice(&0x8000_0001u32.to_le_bytes());
    eh.extend_from_slice(&0u32.to_le_bytes());
    let fdes =
        parse_eh_frame_fdes(&eh, Address::new(DEFAULT_RAM_SPACE, 0x4000), 8, false).expect("parse");
    assert_eq!(fdes[0].range.len(), 0x8000_0001);

    // Unknown augmentation char `X` fails closed.
    let mut bad_aug = eh.clone();
    bad_aug[10] = b'X';
    assert!(
        parse_eh_frame_fdes(&bad_aug, Address::new(DEFAULT_RAM_SPACE, 0x4000), 8, false).is_err()
    );

    // ULEB128 overflow (`shift == 63`, `b == 2`) in `aug_len` fails closed.
    let mut bad_uleb = Vec::new();
    // cie_id(4) + ver(1) + "z\0"(2) + caf(1) + daf(1) + rar(1) + 10-byte overflowing uleb = 20
    bad_uleb.extend_from_slice(&20u32.to_le_bytes());
    bad_uleb.extend_from_slice(&0u32.to_le_bytes());
    bad_uleb.push(1);
    bad_uleb.extend_from_slice(b"z\0");
    bad_uleb.extend_from_slice(&[1, 0x78, 16]);
    bad_uleb.extend_from_slice(&[0xff; 9]);
    bad_uleb.push(0x02);
    assert!(
        parse_eh_frame_fdes(&bad_uleb, Address::new(DEFAULT_RAM_SPACE, 0x4000), 8, false).is_err()
    );
}

#[test]
fn major6_config_flag_merge_and_r8_strict_checks() {
    let mut catalog = MacroCatalog::new();
    catalog
        .scan_str(
            "c.h",
            SourceRole::FirstParty,
            "#define FOO 1\n#ifdef FOO\n#endif\n",
        )
        .unwrap();
    let ev = BinaryFlagEvidence {
        present_symbols: BTreeSet::from(["sym_a".to_string()]),
        struct_sizes: BTreeMap::new(),
        hints: vec![
            // Inconclusive hint (0, 0) must NOT clobber catalog's `Defined("1")`.
            ConfigFlagHint {
                flag: "FOO".into(),
                expected_value: None,
                required_symbols: vec![],
                forbidden_symbols: vec![],
                expected_struct_size: None,
                role: SourceRole::FirstParty,
                unverified_source: true,
            },
            // Two disagreeing hints for BAR must merge to `Conflicting`.
            ConfigFlagHint {
                flag: "BAR".into(),
                expected_value: None,
                required_symbols: vec!["sym_a".into()],
                forbidden_symbols: vec![],
                expected_struct_size: None,
                role: SourceRole::FirstParty,
                unverified_source: false,
            },
            ConfigFlagHint {
                flag: "BAR".into(),
                expected_value: None,
                required_symbols: vec!["sym_missing".into()],
                forbidden_symbols: vec![],
                expected_struct_size: None,
                role: SourceRole::FirstParty,
                unverified_source: false,
            },
        ],
    };
    let reg = SourceMountRegistry::new().with_scope(AnalysisScope::Both);
    let out = ConfigFlagInferrer::infer(&catalog, &ev, &reg);
    assert_eq!(
        out["FOO"].value,
        InferredFlagValue::Defined(Some("1".into()))
    );
    assert_eq!(out["BAR"].value, InferredFlagValue::Conflicting);

    // R8 duplicate obfuscated class & trailing junk after `)`.
    assert!(R8Mapping::parse("com.A -> x:\ncom.B -> x:\n", SourceRole::Unknown, true).is_err());
    assert!(
        R8Mapping::parse(
            "com.A -> x:\n    void f() junk -> a\n",
            SourceRole::Unknown,
            true
        )
        .is_err()
    );
}

#[test]
fn major4_smc_byte_precision_and_init_array_bp_cleanup() {
    let Some(sla_dir) = env::var_os("GONDELI_SLEIGH_DIR")
        .or_else(|| env::var_os("GONDELI_GHIDRA_SLA_DIR"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
    else {
        return;
    };
    let cache_dir = env::temp_dir().join("gndli_query_test_isa_cache");
    let isa = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sla_dir,
            &cache_dir,
            "x86:LE:64:default",
            Some("gcc"),
        )
        .expect("load x86_64"),
    );
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    // 0x1000: mov byte ptr [rdi], 0x90 (patch 0x1000 itself!); jmp 0x1800
    // 0x1800: nop; nop (untouched bytes on SAME 4 KiB page)
    let stub: Vec<u8> = vec![
        0x48, 0xc7, 0xc7, 0x00, 0x10, 0x00, 0x00, // mov rdi, 0x1000
        0xc6, 0x07, 0x90, // mov byte ptr [rdi], 0x90 (SMC on 0x1000!)
        0xe9, 0xf1, 0x07, 0x00, 0x00, // jmp 0x1800 (0x100f + 0x7f1 = 0x1800)
    ];
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x1000), &stub, true)
        .unwrap();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x1800), &[0x90, 0x90], true)
        .unwrap();
    emu.set_pc(Address::new(ram, 0x1000));
    emu.add_breakpoint(Address::new(ram, 0x1802));
    let (cands, _exit, _insns) = detect_wx_oep(&mut emu, &WxOepConfig::default());
    assert!(
        !cands
            .iter()
            .any(|c| c.range.start >= 0x1800 || c.range.end > 0x1001),
        "untouched 0x1800 on same page must not be flagged: {cands:?}"
    );

    // MINOR: breakpoint cleaned up when `set_return_address_and_sp` errors (`stack_top = 0`).
    let sentinel = Address::new(ram, 0x9000_1234);
    let mut icfg = InitArrayConfig::new(sentinel);
    icfg.stack_top = Some(0);
    assert!(run_init_array_overlay(&mut emu, &[Address::new(ram, 0x1000)], &icfg).is_err());
    assert!(!emu.has_breakpoint(sentinel), "temporary breakpoint leaked");
}
