// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14C integration tests for the compiled-in BLAKE3 Ghidra `12.2` catalog and hermetic
//! `file://` processor auto-downloader.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_sleigh::{
    CATALOG_FAMILY_COUNT, CATALOG_FILE_COUNT, DEFAULT_SPEC_BASE_URL, ENV_NO_AUTO_FETCH,
    ENV_OFFLINE, ENV_SPEC_BASE_URL, GHIDRA_CATALOG_RELEASE, LanguageRegistry, RemoteFetchError,
    RemoteFetchOptions, fetch_remote_family, fetch_remote_family_with_options,
    is_spec_auto_fetch_disabled, is_spec_fetch_offline, list_remote_families,
    resolve_family_for_lang_or_arch,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
const EXPECTED_FAMILIES: usize = 38;
const EXPECTED_FILES: usize = 676;
const BLAKE3_HEX_LEN: usize = 64;
const CHILD_MODE_ENV: &str = "GNDLI_W14C_SLEIGH_CHILD";

fn make_tmp_dir(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_w14c_sleigh_{tag}_{}_{seq}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clear stale tmp");
    }
    fs::create_dir_all(&dir).expect("create tmp");
    dir
}

fn copy_family_without_sla(src_processors: &Path, dst_mirror: &Path, family: &str) {
    let src_fam = src_processors.join(family).join("data").join("languages");
    let dst_fam = dst_mirror.join(family).join("data").join("languages");
    copy_dir_filtered(&src_fam, &dst_fam);
}

fn copy_dir_filtered(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir dst");
    let mut entries: Vec<_> = fs::read_dir(src)
        .expect("read src")
        .collect::<Result<Vec<_>, _>>()
        .expect("dir entry");
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let sp = entry.path();
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_dir_filtered(&sp, &dp);
        } else if !name_str.ends_with(".sla") && !name_str.ends_with(".sla.lock") {
            let _n = fs::copy(&sp, &dp).expect("copy spec file");
        }
    }
}

fn host_processors_dir() -> Option<PathBuf> {
    ["GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"]
        .into_iter()
        .find_map(|key| std::env::var_os(key).filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

#[test]
fn catalog_invariants_and_disjoint_prefixes() {
    assert_eq!(GHIDRA_CATALOG_RELEASE, "Ghidra_12.2_build");
    assert!(DEFAULT_SPEC_BASE_URL.starts_with("https://"));
    assert_eq!(CATALOG_FAMILY_COUNT, EXPECTED_FAMILIES);
    assert_eq!(CATALOG_FILE_COUNT, EXPECTED_FILES);

    let families = list_remote_families();
    assert_eq!(families.len(), EXPECTED_FAMILIES);

    let mut seen_names = BTreeSet::new();
    let mut seen_prefixes = BTreeSet::new();
    let mut total_files = 0usize;
    for fam in families {
        assert!(!fam.family.is_empty());
        assert_ne!(fam.family, "Toy", "Toy must not be in remote catalog");
        assert!(
            seen_names.insert(fam.family.to_ascii_lowercase()),
            "duplicate family {}",
            fam.family
        );
        assert!(
            !fam.language_prefixes.is_empty(),
            "{} missing language prefixes",
            fam.family
        );
        for pfx in fam.language_prefixes {
            assert!(
                seen_prefixes.insert(pfx.to_ascii_lowercase()),
                "overlapping prefix {pfx} in {}",
                fam.family
            );
        }
        assert!(!fam.files.is_empty(), "{} has no files", fam.family);
        assert!(fam.total_bytes() > 0);
        assert!(
            fam.files.windows(2).all(|w| w[0].rel_path < w[1].rel_path),
            "{} files not sorted",
            fam.family
        );
        for file in fam.files {
            assert!(file.rel_path.starts_with("data/languages/"));
            assert!(!file.rel_path.ends_with(".sla"));
            assert!(!file.rel_path.ends_with(".sla.lock"));
            assert!(!file.rel_path.contains(".."));
            assert_eq!(file.blake3_hex.len(), BLAKE3_HEX_LEN);
            assert!(
                file.blake3_hex
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            );
            assert!(file.size > 0);
            total_files += 1;
        }
    }
    assert_eq!(total_files, EXPECTED_FILES);
}

#[test]
fn resolve_family_matches_names_prefixes_and_aliases() {
    let cases = [
        ("PowerPC", "PowerPC"),
        ("powerpc", "PowerPC"),
        ("PowerPC:BE:32:default", "PowerPC"),
        ("ppc64le", "PowerPC"),
        ("tricore", "tricore"),
        ("tricore:LE:32:default", "tricore"),
        ("Xtensa", "Xtensa"),
        ("Atmel", "Atmel"),
        ("avr8", "Atmel"),
        ("avr8:LE:16:default", "Atmel"),
        ("avr32:BE:32:default", "Atmel"),
        ("68000", "68000"),
        ("m68k", "68000"),
        ("SuperH", "SuperH"),
        ("SuperH:BE:32:default", "SuperH"),
        ("SuperH4", "SuperH4"),
        ("SuperH4:LE:32:default", "SuperH4"),
        ("Sparc", "Sparc"),
        ("sparc:BE:64:default", "Sparc"),
        ("Loongarch", "Loongarch"),
        ("BPF", "BPF"),
        ("BPF:LE:32:default", "BPF"),
        ("eBPF", "eBPF"),
        ("eBPF:LE:64:default", "eBPF"),
        ("8051", "8051"),
        ("Dalvik", "Dalvik"),
        ("JVM", "JVM"),
        ("PIC", "PIC"),
        ("dsPIC33F:LE:24:default", "PIC"),
        ("V850", "V850"),
        ("MSP430", "TI_MSP430"),
        ("msp430:LE:16:default", "TI_MSP430"),
        ("TI_MSP430X:LE:32:default", "TI_MSP430"),
        ("6502", "6502"),
        ("65C02:LE:16:default", "6502"),
        ("CR16C:LE:16:default", "CR16"),
    ];
    for (query, expected) in cases {
        let got = resolve_family_for_lang_or_arch(query)
            .unwrap_or_else(|| panic!("expected match for `{query}`"));
        assert_eq!(got.family, expected, "query=`{query}`");
    }
    for unknown in ["", "   ", "Toy", "nonexistent-cpu", ":LE:32:default"] {
        assert!(
            resolve_family_for_lang_or_arch(unknown).is_none(),
            "unexpected match for `{unknown}`"
        );
    }
}

#[test]
fn hermetic_policy_gates_and_tamper_rejection() {
    let root = make_tmp_dir("policy");
    let dest = root.join("specs");

    // 1. sandbox_secure blocks before any I/O.
    let err_sec = fetch_remote_family_with_options(
        "BPF",
        &dest,
        &RemoteFetchOptions {
            base_url: Some(format!("file://{}", root.display())),
            sandbox_secure: true,
            is_auto_fetch: false,
            offline: false,
        },
    )
    .expect_err("secure must fail");
    assert!(matches!(err_sec, RemoteFetchError::Disabled(_)));
    assert!(!dest.exists());

    // 2. offline blocks before any I/O.
    let err_off = fetch_remote_family_with_options(
        "BPF",
        &dest,
        &RemoteFetchOptions {
            base_url: Some(format!("file://{}", root.display())),
            sandbox_secure: false,
            is_auto_fetch: false,
            offline: true,
        },
    )
    .expect_err("offline must fail");
    assert!(matches!(err_off, RemoteFetchError::Disabled(_)));
    assert!(!dest.exists());

    // 3. Non-HTTPS/non-file schemes are rejected.
    for bad_url in [
        "http://127.0.0.1:9/specs",
        "ftp://127.0.0.1/specs",
        "gopher://127.0.0.1/specs",
        "file:///tmp/../etc",
    ] {
        let err = fetch_remote_family_with_options(
            "BPF",
            &dest,
            &RemoteFetchOptions {
                base_url: Some(bad_url.to_string()),
                ..RemoteFetchOptions::default()
            },
        )
        .expect_err("bad scheme must fail");
        assert!(
            matches!(err, RemoteFetchError::InvalidBaseUrl { .. }),
            "url={bad_url} err={err}"
        );
    }

    // 4. Unknown family fails cleanly.
    let err_unk = fetch_remote_family_with_options(
        "no-such-arch",
        &dest,
        &RemoteFetchOptions {
            base_url: Some(format!("file://{}", root.display())),
            ..RemoteFetchOptions::default()
        },
    )
    .expect_err("unknown must fail");
    assert!(matches!(err_unk, RemoteFetchError::UnknownFamily(_)));

    // 5. Same-length tampered payload in file:// mirror is rejected by BLAKE3 with 0 disk writes.
    let bpf = resolve_family_for_lang_or_arch("BPF").expect("BPF");
    let first = &bpf.files[0];
    let mirror = root.join("mirror");
    let fake_path = mirror.join("BPF").join(first.rel_path);
    fs::create_dir_all(fake_path.parent().expect("parent")).expect("mkdir mirror");
    fs::write(&fake_path, vec![0x5Au8; first.size as usize]).expect("write bogus");

    let err_tamper = fetch_remote_family_with_options(
        "BPF",
        &dest,
        &RemoteFetchOptions {
            base_url: Some(format!("file://{}", mirror.display())),
            ..RemoteFetchOptions::default()
        },
    )
    .expect_err("tamper must fail");
    assert!(
        matches!(err_tamper, RemoteFetchError::DigestMismatch { .. }),
        "err={err_tamper}"
    );
    assert!(!dest.exists(), "no directory created on digest mismatch");

    // 6. Wrong-size payload fails with SizeMismatch and 0 disk writes.
    fs::write(&fake_path, b"tiny").expect("write short");
    let err_sz = fetch_remote_family_with_options(
        "BPF",
        &dest,
        &RemoteFetchOptions {
            base_url: Some(format!("file://{}", mirror.display())),
            ..RemoteFetchOptions::default()
        },
    )
    .expect_err("short file must fail");
    assert!(
        matches!(err_sz, RemoteFetchError::SizeMismatch { .. }),
        "err={err_sz}"
    );
    assert!(!dest.exists());

    // 7. Symlink dest_dir and `..` traversal in dest_dir are rejected.
    let bad_dest = root.join("a/../b");
    let err_dotdot = fetch_remote_family_with_options(
        "BPF",
        &bad_dest,
        &RemoteFetchOptions {
            base_url: Some(format!("file://{}", mirror.display())),
            ..RemoteFetchOptions::default()
        },
    )
    .expect_err(".. must fail");
    assert!(matches!(err_dotdot, RemoteFetchError::UnsafePath { .. }));

    #[cfg(unix)]
    {
        let real = root.join("real_dest");
        fs::create_dir_all(&real).expect("mkdir real");
        let link = root.join("link_dest");
        std::os::unix::fs::symlink(&real, &link).expect("symlink dest");
        let err_sym = fetch_remote_family_with_options(
            "BPF",
            &link,
            &RemoteFetchOptions {
                base_url: Some(format!("file://{}", mirror.display())),
                ..RemoteFetchOptions::default()
            },
        )
        .expect_err("symlink dest must fail");
        assert!(matches!(err_sym, RemoteFetchError::UnsafePath { .. }));
    }

    fs::remove_dir_all(&root).expect("cleanup");
}

#[test]
fn env_offline_and_no_auto_fetch_subprocess_check() {
    if let Ok(mode) = std::env::var(CHILD_MODE_ENV) {
        let dest = make_tmp_dir(&format!("child_{mode}"));
        let sub_dest = dest.join("specs");
        match mode.as_str() {
            "offline" => {
                assert!(is_spec_fetch_offline());
                assert!(is_spec_auto_fetch_disabled());
                let err = fetch_remote_family("BPF", &sub_dest).expect_err("offline blocks fetch");
                assert!(matches!(err, RemoteFetchError::Disabled(_)));
            }
            "no_auto" => {
                assert!(!is_spec_fetch_offline());
                assert!(is_spec_auto_fetch_disabled());
                let err = fetch_remote_family_with_options(
                    "BPF",
                    &sub_dest,
                    &RemoteFetchOptions {
                        is_auto_fetch: true,
                        ..RemoteFetchOptions::default()
                    },
                )
                .expect_err("no_auto blocks auto fetch");
                assert!(matches!(err, RemoteFetchError::Disabled(_)));
                // Explicit fetch (`is_auto_fetch: false`) proceeds past the opt-out gate and hits
                // the intentionally invalid `http://` base URL rather than `Disabled`.
                let err_explicit = fetch_remote_family("BPF", &sub_dest).expect_err("bad url");
                assert!(
                    matches!(err_explicit, RemoteFetchError::InvalidBaseUrl { .. }),
                    "expected InvalidBaseUrl, got {err_explicit}"
                );
            }
            other => panic!("unexpected child mode {other}"),
        }
        assert!(!sub_dest.exists());
        fs::remove_dir_all(&dest).expect("cleanup");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    for (mode, envs) in [
        (
            "offline",
            vec![
                (ENV_OFFLINE, "1"),
                (ENV_SPEC_BASE_URL, "file:///nonexistent"),
            ],
        ),
        (
            "no_auto",
            vec![
                (ENV_NO_AUTO_FETCH, "1"),
                (ENV_SPEC_BASE_URL, "http://127.0.0.1:9/unused"),
            ],
        ),
    ] {
        let mut cmd = Command::new(&exe);
        let _a = cmd
            .arg("--exact")
            .arg("env_offline_and_no_auto_fetch_subprocess_check")
            .arg("--nocapture")
            .env_remove(ENV_OFFLINE)
            .env_remove(ENV_NO_AUTO_FETCH)
            .env_remove(ENV_SPEC_BASE_URL)
            .env(CHILD_MODE_ENV, mode);
        for (k, v) in envs {
            let _e = cmd.env(k, v);
        }
        let status = cmd.status().expect("spawn child");
        assert!(status.success(), "child mode={mode} failed: {status}");
    }
}

#[test]
fn real_ghidra_file_mirror_fetch_and_slaspec_compile() {
    let Some(src_procs) = host_processors_dir() else {
        return;
    };
    let root = make_tmp_dir("real_mirror");
    let mirror = root.join("mirror");
    copy_family_without_sla(&src_procs, &mirror, "BPF");
    copy_family_without_sla(&src_procs, &mirror, "6502");

    // Flip 1 byte in a separate tampered BPF mirror and verify zero files are written.
    let bad_mirror = root.join("bad_mirror");
    copy_family_without_sla(&src_procs, &bad_mirror, "BPF");
    let sinc = bad_mirror.join("BPF/data/languages/BPF.sinc");
    let mut sinc_bytes = fs::read(&sinc).expect("read BPF.sinc");
    sinc_bytes[0] ^= 0xFF;
    fs::write(&sinc, &sinc_bytes).expect("write tampered BPF.sinc");

    let dest = root.join("specs");
    let err = fetch_remote_family_with_options(
        "BPF:LE:32:default",
        &dest,
        &RemoteFetchOptions {
            base_url: Some(format!("file://{}", bad_mirror.display())),
            ..RemoteFetchOptions::default()
        },
    )
    .expect_err("tampered mirror must fail");
    assert!(matches!(err, RemoteFetchError::DigestMismatch { .. }));
    assert!(!dest.exists(), "no partial BPF files may be written");

    // Fetch real BPF and 6502 without any `.sla` files and compile `.slaspec` on the fly.
    let opts = RemoteFetchOptions {
        base_url: Some(format!("file://{}", mirror.display())),
        ..RemoteFetchOptions::default()
    };
    let bpf_rep =
        fetch_remote_family_with_options("BPF:LE:32:default", &dest, &opts).expect("fetch BPF");
    assert_eq!(bpf_rep.family, "BPF");
    assert_eq!(bpf_rep.files_downloaded, 5);
    assert_eq!(bpf_rep.files_skipped, 0);
    assert!(bpf_rep.bytes_downloaded > 0);
    assert!(!dest.join("BPF/data/languages/BPF_le.sla").exists());

    // Idempotent second fetch skips all verified files.
    let bpf_rep2 = fetch_remote_family_with_options("bpf", &dest, &opts).expect("refetch BPF");
    assert_eq!(bpf_rep2.files_downloaded, 0);
    assert_eq!(bpf_rep2.files_skipped, 5);

    let m6502_rep = fetch_remote_family_with_options("6502", &dest, &opts).expect("fetch 6502");
    assert_eq!(m6502_rep.family, "6502");
    assert_eq!(m6502_rep.files_downloaded, 5);

    let mut reg = LanguageRegistry::new();
    let count = reg.scan_processors_dir(&dest).expect("scan dest");
    assert!(count >= 3, "expected BPF + 6502 + 65C02, got {count}");

    let bpf_isa = reg
        .load_language("BPF:LE:32:default", None)
        .expect("compile BPF .slaspec");
    assert_eq!(bpf_isa.info().language_id, "BPF:LE:32:default");
    assert!(!bpf_isa.info().registers.is_empty());

    let m6502_isa = reg
        .load_language("6502:LE:16:default", None)
        .expect("compile 6502 .slaspec");
    assert_eq!(m6502_isa.info().language_id, "6502:LE:16:default");
    assert!(!m6502_isa.info().registers.is_empty());

    fs::remove_dir_all(&root).expect("cleanup");
}
