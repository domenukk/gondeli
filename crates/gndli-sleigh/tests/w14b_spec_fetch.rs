// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14B integration tests for BLAKE3-pinned `gndli_sleigh::spec_fetch`.

use std::collections::BTreeMap;
use std::io::Write;

use flate2::write::{DeflateEncoder, GzEncoder};
use flate2::{Compression, Crc};
use gndli_sleigh::{
    SPEC_MANIFEST_VERSION, SpecBundleFormat, SpecFetchError, SpecFetchLimits, blake3_hex,
    build_spec_manifest, detect_bundle_format, extract_and_verify_bundle_bytes,
    format_spec_manifest, install_spec_bundle, install_spec_bundle_bytes, install_spec_dir,
    parse_spec_manifest, verify_single_file_bytes, verify_spec_dir,
};

fn build_tar(entries: &[(&str, u8, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(name, typeflag, data) in entries {
        let mut hdr = [0u8; 512];
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        hdr[100..107].copy_from_slice(b"0000644");
        let sz = format!("{:011o}", data.len());
        hdr[124..135].copy_from_slice(sz.as_bytes());
        hdr[148..156].copy_from_slice(b"        ");
        hdr[156] = typeflag;
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let sum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        let ck = format!("{sum:06o}\0 ");
        hdr[148..156].copy_from_slice(ck.as_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        let rem = data.len() % 512;
        if rem != 0 {
            out.resize(out.len() + (512 - rem), 0);
        }
    }
    out.resize(out.len() + 1024, 0);
    out
}

fn build_zip(entries: &[(&str, &[u8], bool, u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, data, deflate, ext_attr) in entries {
        let local_off = out.len() as u32;
        let mut crc = Crc::new();
        crc.update(data);
        let crc_val = crc.sum();
        let (method, comp) = if deflate {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
            enc.write_all(data).expect("deflate write");
            (8u16, enc.finish().expect("deflate finish"))
        } else {
            (0u16, data.to_vec())
        };
        let nb = name.as_bytes();
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&crc_val.to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&comp);

        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&((3u16 << 8) | 20u16).to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&crc_val.to_le_bytes());
        cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&ext_attr.to_le_bytes());
        cd.extend_from_slice(&local_off.to_le_bytes());
        cd.extend_from_slice(nb);
    }
    let cd_off = out.len() as u32;
    out.extend_from_slice(&cd);
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(cd.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[test]
fn manifest_roundtrip_and_single_file_pin() {
    let mut files = BTreeMap::new();
    let _p1 = files.insert(
        "x86/data/languages/x86.ldefs".to_string(),
        b"<ldefs/>".to_vec(),
    );
    let _p2 = files.insert(
        "arm/data/languages/arm.sla".to_string(),
        b"sleigh!".to_vec(),
    );

    let manifest = build_spec_manifest("ghidra-12.2", &files).expect("build manifest");
    assert_eq!(manifest.version, SPEC_MANIFEST_VERSION);
    let text = format_spec_manifest(&manifest);
    let parsed = parse_spec_manifest(&text).expect("parse manifest");
    assert_eq!(parsed, manifest);

    // Tampered manifest entry fails tree_blake3 self-check.
    let tampered = text.replacen("7 arm/", "8 arm/", 1);
    assert!(matches!(
        parse_spec_manifest(&tampered),
        Err(SpecFetchError::DigestMismatch { .. })
    ));

    let pin = blake3_hex(b"hello spec");
    assert_eq!(
        verify_single_file_bytes(b"hello spec", &pin, "test.sla").expect("pin ok"),
        pin
    );
    assert!(matches!(
        verify_single_file_bytes(b"tampered", &pin, "test.sla"),
        Err(SpecFetchError::DigestMismatch { .. })
    ));
}

#[test]
fn tar_targz_zip_verification_and_security_guards() {
    let mut files = BTreeMap::new();
    let _p1 = files.insert("x86/a.sla".to_string(), b"alpha-payload".to_vec());
    let _p2 = files.insert("x86/b.pspec".to_string(), b"<processor_spec/>".to_vec());
    let manifest = build_spec_manifest("12.2", &files).expect("manifest");
    let limits = SpecFetchLimits::default();

    let tar = build_tar(&[
        ("x86/a.sla", b'0', b"alpha-payload"),
        ("x86/b.pspec", b'0', b"<processor_spec/>"),
    ]);
    assert_eq!(detect_bundle_format(&tar), SpecBundleFormat::Tar);
    let tar_pin = blake3_hex(&tar);

    // Unpinned refused fail-closed.
    assert!(matches!(
        extract_and_verify_bundle_bytes(&tar, None, None, &limits),
        Err(SpecFetchError::UnpinnedBundle)
    ));

    let v_tar = extract_and_verify_bundle_bytes(&tar, Some(&tar_pin), Some(&manifest), &limits)
        .expect("verify tar");
    assert_eq!(v_tar.files, files);

    // tar.gz round-trip + bomb guard.
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(&tar).expect("gz write");
    let targz = gz.finish().expect("gz finish");
    assert_eq!(detect_bundle_format(&targz), SpecBundleFormat::TarGz);
    let v_gz = extract_and_verify_bundle_bytes(&targz, None, Some(&manifest), &limits)
        .expect("verify targz");
    assert_eq!(v_gz.files, files);

    let tiny = SpecFetchLimits {
        max_files: 10,
        max_file_bytes: 8,
        max_total_bytes: 16,
        max_depth: 4,
    };
    assert!(matches!(
        extract_and_verify_bundle_bytes(&targz, None, Some(&manifest), &tiny),
        Err(SpecFetchError::LimitExceeded(_))
    ));

    // zip (stored + deflate) round-trip + tamper + symlink rejection.
    let zip = build_zip(&[
        ("x86/a.sla", b"alpha-payload", false, 0o100_644 << 16),
        ("x86/b.pspec", b"<processor_spec/>", true, 0o100_644 << 16),
    ]);
    assert_eq!(detect_bundle_format(&zip), SpecBundleFormat::Zip);
    let v_zip =
        extract_and_verify_bundle_bytes(&zip, None, Some(&manifest), &limits).expect("verify zip");
    assert_eq!(v_zip.files, files);

    let mut bad_zip = zip.clone();
    bad_zip[14] ^= 0xff; // flip local CRC / header byte; flip CD byte instead
    let cd_pos = bad_zip
        .windows(4)
        .position(|w| w == b"PK\x01\x02")
        .expect("cd");
    bad_zip[cd_pos + 16] ^= 0xff;
    assert!(matches!(
        extract_and_verify_bundle_bytes(&bad_zip, Some(&blake3_hex(&bad_zip)), None, &limits),
        Err(SpecFetchError::InvalidArchive(_))
    ));

    let sym_zip = build_zip(&[("link.sla", b"target", false, 0o120_777 << 16)]);
    assert!(matches!(
        extract_and_verify_bundle_bytes(&sym_zip, Some(&blake3_hex(&sym_zip)), None, &limits),
        Err(SpecFetchError::InvalidArchive(_))
    ));

    // Tar traversal and symlink rejected.
    let trav_tar = build_tar(&[("../escape", b'0', b"x")]);
    assert!(matches!(
        extract_and_verify_bundle_bytes(&trav_tar, Some(&blake3_hex(&trav_tar)), None, &limits),
        Err(SpecFetchError::UnsafePath { .. })
    ));
    let sym_tar = build_tar(&[("evil", b'2', b"")]);
    assert!(matches!(
        extract_and_verify_bundle_bytes(&sym_tar, Some(&blake3_hex(&sym_tar)), None, &limits),
        Err(SpecFetchError::InvalidArchive(_))
    ));

    // Host install + idempotency + directory verify + tamper check.
    let root = std::env::temp_dir().join(format!("gndli-w14b-sf-{}", std::process::id()));
    let _rm = std::fs::remove_dir_all(&root);
    let dest = root.join("installed");
    let r1 =
        install_spec_bundle_bytes(&zip, &dest, None, Some(&manifest), &limits).expect("install 1");
    assert_eq!(r1.files_installed, 2);
    assert_eq!(r1.files_skipped, 0);

    let r2 =
        install_spec_bundle_bytes(&zip, &dest, None, Some(&manifest), &limits).expect("install 2");
    assert_eq!(r2.files_installed, 0);
    assert_eq!(r2.files_skipped, 2);

    let vr = verify_spec_dir(&dest, &manifest, &limits).expect("verify dir");
    assert_eq!(vr.files_verified, 2);
    assert_eq!(vr.tree_blake3, manifest.tree_blake3);

    // install_spec_dir & install_spec_bundle from file path.
    let dest2 = root.join("copied");
    let r3 = install_spec_dir(&dest, &dest2, &manifest, &limits).expect("install dir");
    assert_eq!(r3.files_installed, 2);

    let tar_path = root.join("bundle.tar");
    std::fs::write(&tar_path, &tar).expect("write tar");
    let dest3 = root.join("from_file");
    let r4 = install_spec_bundle(&tar_path, &dest3, Some(&tar_pin), Some(&manifest), &limits)
        .expect("install bundle file");
    assert_eq!(r4.files_installed, 2);

    // Extra unpinned file rejected.
    std::fs::write(dest.join("x86/extra.bin"), b"nope").expect("write extra");
    assert!(matches!(
        verify_spec_dir(&dest, &manifest, &limits),
        Err(SpecFetchError::VerificationFailed(_))
    ));
    let _rm2 = std::fs::remove_dir_all(&root);
}

#[test]
fn audit_regressions_tar_base256_control_chars_and_osx_zip() {
    let limits = SpecFetchLimits::default();

    // Control characters (newline injection) rejected in paths and manifests.
    let mut bad_files = BTreeMap::new();
    let _p = bad_files.insert("x86/a\nb.sla".to_string(), b"hi".to_vec());
    assert!(matches!(
        build_spec_manifest("12.2", &bad_files),
        Err(SpecFetchError::UnsafePath { .. })
    ));

    // GNU tar base-256 overflow (> u64::MAX) rejected cleanly.
    let mut hdr = [0u8; 512];
    hdr[..5].copy_from_slice(b"a.sla");
    hdr[124] = 0x80; // base-256 marker
    hdr[125] = 0x01; // 2^80 -> overflows u64
    hdr[148..156].copy_from_slice(b"        ");
    hdr[156] = b'0';
    hdr[257..263].copy_from_slice(b"ustar\0");
    let sum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
    hdr[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    let mut tar = hdr.to_vec();
    tar.resize(1536, 0);
    assert!(matches!(
        extract_and_verify_bundle_bytes(&tar, Some(&blake3_hex(&tar)), None, &limits),
        Err(SpecFetchError::LimitExceeded(_))
    ));

    // macOS (version_made_by host = 19) ZIP symlink rejected.
    let mut osx_sym = build_zip(&[("link.sla", b"target", false, 0o120_777 << 16)]);
    let cd_pos = osx_sym
        .windows(4)
        .position(|w| w == b"PK\x01\x02")
        .expect("cd");
    osx_sym[cd_pos + 5] = 19; // ZIP_HOST_OSX
    assert!(matches!(
        extract_and_verify_bundle_bytes(&osx_sym, Some(&blake3_hex(&osx_sym)), None, &limits),
        Err(SpecFetchError::InvalidArchive(_))
    ));
}
