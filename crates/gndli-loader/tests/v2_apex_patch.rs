//! Integration and adversarial tests for `P1-4` patching (`patch_export`, ELF/PE/Mach-O,
//! code caves) and `IPS`/`BPS1` delta formats.

use std::path::PathBuf;
use std::process::Command;

use gndli_core::{
    AddrRange, ArchId, DEFAULT_RAM_SPACE, Endianness, Perms, ProgramDb, Provenance, ProvenanceKind,
    Segment,
};
use gndli_loader::{
    LoaderError, MAX_BPS_OUTPUT, MachoAdhocStatus, PatchExportOptions, PatchMode, PatchOp,
    PeChecksumStream, apply_bps, apply_ips, apply_patches_bytes, convert_pt_note_to_pt_load, crc32,
    encode_bps, encode_ips, find_code_caves, patch_export, patch_export_with_options, pe_checksum,
    resign_macho_adhoc, strip_pe_authenticode, va_to_file_offset, verify_macho_adhoc,
};
use sha2::{Digest, Sha256};

fn fresh_tmp_dir(label: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("gndli-apex-{label}-{}-{n}", std::process::id()));
    let _removed = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct DirCleanup(PathBuf);
impl Drop for DirCleanup {
    fn drop(&mut self) {
        let _removed = std::fs::remove_dir_all(&self.0);
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

// ---------------------------------------------------------------------------
// 1. P1-4: atomic patch_export, SUID strip, symlink refusal, ELF/PE/Mach-O, caves
// ---------------------------------------------------------------------------

#[test]
fn patch_export_atomic_suid_strip_symlink_and_collision() {
    let dir = fresh_tmp_dir("patch");
    let _guard = DirCleanup(dir.clone());

    let src = dir.join("sample.bin");
    let mut orig = vec![0x11u8; 100_000]; // larger than 64 KiB chunk to exercise streaming
    orig[0..4].copy_from_slice(b"ABCD");
    orig[70_000..70_004].copy_from_slice(b"WXYZ");
    std::fs::write(&src, &orig).expect("write src");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&src, std::fs::Permissions::from_mode(0o4755))
            .expect("set suid bit");
    }

    let out = dir.join("patched.bin");
    // Pre-create a sibling decoy file matching the first possible name prefix; must not be touched.
    let decoy = dir.join(".patched.bin.gndli-tmp-decoy");
    std::fs::write(&decoy, b"keep-me").expect("write decoy");

    let patches = [
        PatchOp {
            offset: 0,
            bytes: b"1234".to_vec(),
        },
        PatchOp {
            offset: 70_000,
            bytes: b"9876".to_vec(),
        },
    ];
    let res = patch_export(&src, &out, &patches, PatchMode::InPlace).expect("patch_export");
    assert_eq!(res.bytes_written, orig.len() as u64);
    assert_eq!(res.mode, PatchMode::InPlace);

    let got = std::fs::read(&out).expect("read out");
    let expected = apply_patches_bytes(&orig, &patches).expect("apply_patches_bytes");
    assert_eq!(got, expected);
    let expected_sha: [u8; 32] = Sha256::digest(&expected).into();
    assert_eq!(res.sha256, expected_sha);
    assert_eq!(std::fs::read(&decoy).expect("decoy"), b"keep-me");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&out).expect("meta").permissions().mode() & 0o7777;
        assert_eq!(mode, 0o0755, "SUID bit must be stripped (got {mode:#o})");

        // Also test SGID + sticky stripping (`0o7750 -> 0o0750`).
        let src2 = dir.join("sgid.bin");
        std::fs::write(&src2, b"hello world").expect("write src2");
        std::fs::set_permissions(&src2, std::fs::Permissions::from_mode(0o3750))
            .expect("set sgid+sticky");
        let out2 = dir.join("sgid_out.bin");
        patch_export(&src2, &out2, &[], PatchMode::InPlace).expect("patch sgid");
        let mode2 = std::fs::metadata(&out2).expect("m2").permissions().mode() & 0o7777;
        assert_eq!(mode2, 0o0750);

        // Symlink destination refused by default.
        let link = dir.join("link.bin");
        std::os::unix::fs::symlink(&decoy, &link).expect("symlink");
        let err = patch_export(&src, &link, &[], PatchMode::InPlace).expect_err("refuse symlink");
        assert!(matches!(err, LoaderError::Patch(_)));

        // Explicit opt-in atomically replaces the symlink without mutating `decoy`.
        patch_export_with_options(
            &src2,
            &link,
            &[PatchOp {
                offset: 0,
                bytes: b"HELLO".to_vec(),
            }],
            PatchExportOptions {
                mode: PatchMode::InPlace,
                allow_symlink: true,
            },
        )
        .expect("allow symlink replace");
        assert_eq!(std::fs::read(&link).expect("link"), b"HELLO world");
        assert!(
            !std::fs::symlink_metadata(&link)
                .expect("lmeta")
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read(&decoy).expect("decoy untouched"), b"keep-me");
    }

    // Past-EOF rejected in `InPlace`, accepted in `GrowSegment`.
    let oob = [PatchOp {
        offset: (orig.len() as u64) + 10,
        bytes: vec![0xaa, 0xbb],
    }];
    assert!(patch_export(&src, &out, &oob, PatchMode::InPlace).is_err());
    assert!(apply_patches_bytes(&orig, &oob).is_err());

    let grown = dir.join("grown.bin");
    let gres = patch_export(&src, &grown, &oob, PatchMode::GrowSegment).expect("grow");
    assert_eq!(gres.bytes_written, (orig.len() as u64) + 12);
    let gbytes = std::fs::read(&grown).expect("read grown");
    assert_eq!(&gbytes[orig.len() + 10..], &[0xaa, 0xbb]);

    // In-place overwrite where `input_path == out_path`.
    let self_path = dir.join("self.bin");
    std::fs::write(&self_path, b"abcdef").expect("self");
    patch_export(
        &self_path,
        &self_path,
        &[PatchOp {
            offset: 2,
            bytes: b"ZZ".to_vec(),
        }],
        PatchMode::InPlace,
    )
    .expect("self patch");
    assert_eq!(std::fs::read(&self_path).expect("self read"), b"abZZef");
}

#[test]
fn patch_live_execute_x86_64_elf_inplace_and_pt_note() {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return;
    }
    let gcc_ok = match Command::new("gcc").arg("--version").output() {
        Ok(o) => o.status.success(),
        Err(_err) => false,
    };
    if !gcc_ok {
        return;
    }

    let dir = fresh_tmp_dir("live-elf");
    let _guard = DirCleanup(dir.clone());

    // Part A: in-place patch of a printed marker + `va_to_file_offset`.
    let c_path = dir.join("hello.c");
    std::fs::write(
        &c_path,
        "#include <stdio.h>\nint main(void) { puts(\"GONDELI_ORIG_111\"); return 0; }\n",
    )
    .expect("write c");
    let bin_path = dir.join("hello");
    let st = Command::new("gcc")
        .args(["-O2", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .status()
        .expect("gcc");
    assert!(st.success());

    let elf_bytes = std::fs::read(&bin_path).expect("read elf");
    let needle = b"GONDELI_ORIG_111";
    let off = elf_bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("marker present") as u64;

    let patched_path = dir.join("hello_patched");
    patch_export(
        &bin_path,
        &patched_path,
        &[PatchOp {
            offset: off,
            bytes: b"GONDELI_DONE_999".to_vec(),
        }],
        PatchMode::InPlace,
    )
    .expect("patch hello");
    let run = Command::new(&patched_path).output().expect("exec patched");
    assert!(run.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        "GONDELI_DONE_999"
    );

    // Verify `va_to_file_offset` roundtrips `e_entry`.
    let entry_va = u64::from_le_bytes(elf_bytes[24..32].try_into().expect("8 bytes"));
    let entry_fo = va_to_file_offset(&elf_bytes, entry_va)
        .expect("va_to_file_offset")
        .expect("entry mapped");
    assert!(entry_fo < elf_bytes.len() as u64);

    // Part B: `PT_NOTE -> PT_LOAD` live execution redirecting `e_entry` to appended code.
    let asm_path = dir.join("stub.c");
    std::fs::write(
        &asm_path,
        "__attribute__((naked)) void _start(void) { __asm__(\"mov $60, %eax; mov $11, %edi; syscall\"); }\n",
    )
    .expect("write stub");
    let stub_bin = dir.join("stub");
    let st2 = Command::new("gcc")
        .args([
            "-nostdlib",
            "-static",
            "-no-pie",
            "-Wl,--build-id=sha1",
            "-o",
        ])
        .arg(&stub_bin)
        .arg(&asm_path)
        .status()
        .expect("gcc stub");
    assert!(st2.success());

    let orig_run = Command::new(&stub_bin).status().expect("exec orig stub");
    assert_eq!(orig_run.code(), Some(11));

    let stub_bytes = std::fs::read(&stub_bin).expect("read stub");
    // x86_64 machine code: `mov eax, 60; mov edi, 77; syscall`
    let payload: &[u8] = &[
        0xb8, 0x3c, 0x00, 0x00, 0x00, 0xbf, 0x4d, 0x00, 0x00, 0x00, 0x0f, 0x05,
    ];
    let (mut extended, conv) =
        convert_pt_note_to_pt_load(&stub_bytes, payload, 0x1000).expect("convert pt_note");
    assert_eq!(conv.file_offset % 0x1000, 0);
    assert_eq!(conv.segment_vaddr % 0x1000, 0);
    assert_eq!(conv.payload_len, payload.len() as u64);
    assert_eq!(
        va_to_file_offset(&extended, conv.segment_vaddr).expect("va"),
        Some(conv.file_offset)
    );
    // Point `e_entry` (offset 24 in ELF64) to the newly loaded `PT_LOAD` segment.
    extended[24..32].copy_from_slice(&conv.segment_vaddr.to_le_bytes());

    let ext_path = dir.join("stub_ptload");
    std::fs::write(&ext_path, &extended).expect("write extended");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ext_path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    }
    let ext_run = Command::new(&ext_path).status().expect("exec pt_load stub");
    assert_eq!(ext_run.code(), Some(77));
}

#[test]
fn pe_checksum_and_authenticode_strip() {
    // Build a minimal synthetic PE32+ image with a non-zero SECURITY data directory (index 4).
    let mut pe = vec![0u8; 513]; // odd length tests trailing-byte fold
    pe[0..2].copy_from_slice(b"MZ");
    let lfanew = 0x80usize;
    pe[0x3c..0x40].copy_from_slice(&(lfanew as u32).to_le_bytes());
    pe[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
    let opt_size = 240u16;
    pe[lfanew + 20..lfanew + 22].copy_from_slice(&opt_size.to_le_bytes());
    let opt_off = lfanew + 24;
    pe[opt_off..opt_off + 2].copy_from_slice(&0x020bu16.to_le_bytes()); // PE32+
    let cksum_off = opt_off + 64;
    pe[cksum_off..cksum_off + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    // NumberOfRvaAndSizes at opt_off + 108 = 16.
    pe[opt_off + 108..opt_off + 112].copy_from_slice(&16u32.to_le_bytes());
    // Data directory entry 4 (SECURITY) at opt_off + 112 + 32.
    let sec_off = opt_off + 144;
    pe[sec_off..sec_off + 4].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec_off + 4..sec_off + 8].copy_from_slice(&0x80u32.to_le_bytes());
    pe[400..405].copy_from_slice(b"HELLO");
    pe[512] = 0x7f;

    let c1 = pe_checksum(&pe, cksum_off);
    // Changing the checksum field itself must NOT alter the computed checksum.
    let mut pe_alt = pe.clone();
    pe_alt[cksum_off..cksum_off + 4].fill(0);
    assert_eq!(c1, pe_checksum(&pe_alt, cksum_off));

    // Streaming checksum split at arbitrary odd chunk sizes matches single-shot `pe_checksum`.
    let mut stream = PeChecksumStream::new(cksum_off as u64);
    for chunk in pe.chunks(13) {
        stream.update(chunk);
    }
    assert_eq!(stream.finish(), c1);

    let warn = strip_pe_authenticode(&mut pe_alt)
        .expect("strip")
        .expect("expected warning");
    assert!(warn.message.contains("Authenticode"));
    assert_eq!(&pe_alt[sec_off..sec_off + 8], &[0u8; 8]);
    // Second call is a no-op with no warning.
    assert!(
        strip_pe_authenticode(&mut pe_alt)
            .expect("strip2")
            .is_none()
    );

    // `patch_export` on the PE clears Authenticode and writes the updated checksum on disk.
    let dir = fresh_tmp_dir("pe");
    let _guard = DirCleanup(dir.clone());
    let src = dir.join("test.exe");
    let dst = dir.join("test_patched.exe");
    std::fs::write(&src, &pe).expect("write pe");
    let res = patch_export(
        &src,
        &dst,
        &[PatchOp {
            offset: 400,
            bytes: b"WORLD".to_vec(),
        }],
        PatchMode::InPlace,
    )
    .expect("patch pe");
    assert_eq!(res.warnings.len(), 1);
    let out = std::fs::read(&dst).expect("read pe out");
    assert_eq!(&out[sec_off..sec_off + 8], &[0u8; 8]);
    let stored = u32::from_le_bytes(out[cksum_off..cksum_off + 4].try_into().expect("u32"));
    assert_eq!(stored, pe_checksum(&out, cksum_off));
}

fn build_synthetic_macho(flags: u32, hash_type: u8, with_sig: bool) -> Vec<u8> {
    let code_limit = 0x1800u32; // 2 pages of 4096 bytes (page 0: 4096, page 1: 2048)
    let page_log2 = 12u8;
    let n_slots = 2u32;
    let hash_off = 44u32;
    let cd_len = hash_off + n_slots * 32;
    let sb_hdr_len = 12u32 + 8u32; // magic, length, count, 1 blob index
    let sb_len = sb_hdr_len + cd_len;

    let total = if with_sig {
        (code_limit + sb_len) as usize
    } else {
        code_limit as usize
    };
    let mut buf = vec![0x90u8; total];
    // MH_MAGIC_64 (LE bytes `cf fa ed fe`)
    buf[0..4].copy_from_slice(&[0xcf, 0xfa, 0xed, 0xfe]);
    buf[4..16].fill(0);
    if with_sig {
        buf[16..20].copy_from_slice(&1u32.to_le_bytes()); // ncmds = 1
        buf[20..24].copy_from_slice(&16u32.to_le_bytes()); // sizeofcmds = 16
        buf[24..32].fill(0);
        // LC_CODE_SIGNATURE (0x1d) at offset 32
        buf[32..36].copy_from_slice(&0x1du32.to_le_bytes());
        buf[36..40].copy_from_slice(&16u32.to_le_bytes());
        buf[40..44].copy_from_slice(&code_limit.to_le_bytes());
        buf[44..48].copy_from_slice(&sb_len.to_le_bytes());

        let sb = code_limit as usize;
        buf[sb..sb + 4].copy_from_slice(&0xfade_0cc0u32.to_be_bytes());
        buf[sb + 4..sb + 8].copy_from_slice(&sb_len.to_be_bytes());
        buf[sb + 8..sb + 12].copy_from_slice(&1u32.to_be_bytes());
        buf[sb + 12..sb + 16].copy_from_slice(&0u32.to_be_bytes()); // CSSLOT_CODEDIRECTORY
        buf[sb + 16..sb + 20].copy_from_slice(&sb_hdr_len.to_be_bytes());

        let cd = sb + sb_hdr_len as usize;
        buf[cd..cd + 4].copy_from_slice(&0xfade_0c02u32.to_be_bytes());
        buf[cd + 4..cd + 8].copy_from_slice(&cd_len.to_be_bytes());
        buf[cd + 8..cd + 12].copy_from_slice(&0x20100u32.to_be_bytes());
        buf[cd + 12..cd + 16].copy_from_slice(&flags.to_be_bytes());
        buf[cd + 16..cd + 20].copy_from_slice(&hash_off.to_be_bytes());
        buf[cd + 20..cd + 24].copy_from_slice(&44u32.to_be_bytes());
        buf[cd + 24..cd + 28].copy_from_slice(&0u32.to_be_bytes());
        buf[cd + 28..cd + 32].copy_from_slice(&n_slots.to_be_bytes());
        buf[cd + 32..cd + 36].copy_from_slice(&code_limit.to_be_bytes());
        buf[cd + 36] = 32; // hashSize
        buf[cd + 37] = hash_type;
        buf[cd + 38] = 0;
        buf[cd + 39] = page_log2;
        buf[cd + 40..cd + 44].fill(0);
    } else {
        buf[16..32].fill(0);
    }
    buf
}

#[test]
fn macho_adhoc_resign_verify_and_warnings() {
    let mut adhoc = build_synthetic_macho(0x2, 2, true);
    assert!(matches!(
        verify_macho_adhoc(&adhoc).expect("verify"),
        MachoAdhocStatus::Invalid { slot: 0 }
    ));
    let w = resign_macho_adhoc(&mut adhoc).expect("resign");
    assert!(w.is_empty());
    assert_eq!(
        verify_macho_adhoc(&adhoc).expect("verify2"),
        MachoAdhocStatus::Valid { slots_verified: 2 }
    );

    // Tamper page 1 -> invalid slot 1.
    adhoc[0x1200] ^= 0xff;
    assert_eq!(
        verify_macho_adhoc(&adhoc).expect("verify tamper"),
        MachoAdhocStatus::Invalid { slot: 1 }
    );

    // `patch_export` automatically re-signs via streaming helper.
    let dir = fresh_tmp_dir("macho");
    let _guard = DirCleanup(dir.clone());
    let src = dir.join("app.macho");
    let dst = dir.join("app_patched.macho");
    std::fs::write(&src, &adhoc).expect("write macho");
    let res = patch_export(
        &src,
        &dst,
        &[PatchOp {
            offset: 0x100,
            bytes: vec![0xc3],
        }],
        PatchMode::InPlace,
    )
    .expect("patch macho");
    assert!(res.warnings.is_empty());
    let out = std::fs::read(&dst).expect("read macho out");
    assert!(verify_macho_adhoc(&out).expect("verify out").is_valid());

    // Non-ad-hoc and unsigned emit honest warnings.
    let mut non_adhoc = build_synthetic_macho(0x0, 2, true);
    assert_eq!(
        verify_macho_adhoc(&non_adhoc).expect("v"),
        MachoAdhocStatus::NonAdhoc
    );
    assert_eq!(resign_macho_adhoc(&mut non_adhoc).expect("r").len(), 1);

    let mut unsigned = build_synthetic_macho(0x2, 2, false);
    assert_eq!(
        verify_macho_adhoc(&unsigned).expect("v"),
        MachoAdhocStatus::NotSigned
    );
    assert_eq!(resign_macho_adhoc(&mut unsigned).expect("r").len(), 1);
}

#[test]
fn code_cave_discovery_rx_only() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut rx = vec![0x55u8; 64];
    rx[8..20].fill(0x90); // 12 NOPs
    rx[24..28].fill(0x00); // 4 zeros (below min_len=8)
    rx[32..48].fill(0xcc); // 16 INT3s
    let rw = vec![0x00u8; 64]; // must be ignored (not executable)

    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 64).expect("r"),
                Perms::RX,
                ".text",
                Some(0x200),
                false,
                rx,
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 64).expect("r"),
                Perms::RW,
                ".data",
                Some(0x300),
                false,
                rw,
                prov,
            )
            .expect("seg"),
        )
        .expect("add");
        let _rev = tx.commit().expect("commit");
    }

    let caves = find_code_caves(&db.view(), 8);
    assert_eq!(caves.len(), 2);
    assert_eq!(caves[0].addr.offset, 0x1008);
    assert_eq!(caves[0].file_offset, Some(0x208));
    assert_eq!(caves[0].len, 12);
    assert_eq!(caves[0].fill_byte, 0x90);
    assert_eq!(caves[1].addr.offset, 0x1020);
    assert_eq!(caves[1].len, 16);
    assert_eq!(caves[1].fill_byte, 0xcc);
}

// ---------------------------------------------------------------------------
// 2. P1-4: BPS1 & IPS roundtrip, bomb rejection, tamper rejection, fuzz
// ---------------------------------------------------------------------------

#[test]
fn bps1_and_ips_roundtrip_tamper_bomb_and_fuzz() {
    let source: Vec<u8> = (0..2048u32).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
    let mut target = source.clone();
    target[100..200].fill(0xaa); // RLE-friendly run
    target[500..512].copy_from_slice(&source[1200..1212]); // relocated block
    target.extend_from_slice(b"TRAILING_PAYLOAD_1234567890");

    // IPS roundtrip + RLE compression check.
    let ips = encode_ips(&source, &target).expect("encode_ips");
    assert_eq!(apply_ips(&source, &ips).expect("apply_ips"), target);
    // Single-byte truncation rejected by `apply_ips`.
    assert!(apply_ips(&source, &ips[..ips.len() - 1]).is_err());
    // IPS shrinks rejected on encode.
    assert!(encode_ips(&target, &source).is_err());

    // BPS1 roundtrip (growing and shrinking) with metadata.
    let bps = encode_bps(&source, &target, b"meta=v1").expect("encode_bps");
    assert_eq!(apply_bps(&source, &bps).expect("apply_bps"), target);
    let bps_shrink = encode_bps(&target, &source, b"").expect("encode_bps shrink");
    assert_eq!(
        apply_bps(&target, &bps_shrink).expect("apply_bps shrink"),
        source
    );

    // BPS1 tamper rejection (patch CRC, source CRC, target CRC).
    let mut tampered = bps.clone();
    tampered[6] ^= 0x01;
    assert!(apply_bps(&source, &tampered).is_err());

    let mut wrong_src = source.clone();
    wrong_src[0] ^= 0xff;
    assert!(apply_bps(&wrong_src, &bps).is_err());

    // BPS1 TargetCopy overlapping run test (manually assembled): src="", target="ABABABAB".
    let mut tc = Vec::from(*b"BPS1");
    tc.push(0x80); // src_size = 0
    tc.push(0x88); // dst_size = 8
    tc.push(0x80); // meta_size = 0
    // TargetRead len=2 -> cmd = ((2-1)<<2)|1 = 5
    tc.push(0x85);
    tc.extend_from_slice(b"AB");
    // TargetCopy len=6 -> cmd = ((6-1)<<2)|3 = 23, delta=0
    tc.push(0x80 | 23);
    tc.push(0x80);
    tc.extend_from_slice(&crc32(b"").to_le_bytes());
    tc.extend_from_slice(&crc32(b"ABABABAB").to_le_bytes());
    let pcrc = crc32(&tc);
    tc.extend_from_slice(&pcrc.to_le_bytes());
    assert_eq!(apply_bps(b"", &tc).expect("TargetCopy"), b"ABABABAB");

    // BPS1 300 MiB bomb rejected before allocation (even with valid patch CRC!).
    let bomb_size = (MAX_BPS_OUTPUT as u64) + 44 * 1024 * 1024;
    let mut bomb = Vec::from(*b"BPS1");
    bomb.push(0x80); // src = 0
    let mut v = bomb_size;
    loop {
        let x = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            bomb.push(0x80 | x);
            break;
        }
        bomb.push(x);
        v -= 1;
    }
    bomb.push(0x80); // meta = 0
    bomb.extend_from_slice(&crc32(b"").to_le_bytes());
    bomb.extend_from_slice(&0u32.to_le_bytes());
    let bcrc = crc32(&bomb);
    bomb.extend_from_slice(&bcrc.to_le_bytes());
    let err = apply_bps(b"", &bomb).expect_err("reject 300 MiB bomb");
    assert!(matches!(err, LoaderError::Delta(_)));

    // Deterministic fuzz of IPS and BPS1 (0 panics).
    let mut seed = 0x1234_5678_9abc_def0u64;
    for _ in 0..300 {
        let len = (xorshift64(&mut seed) as usize) % 64;
        let mut fuzz = Vec::with_capacity(len + 8);
        if (xorshift64(&mut seed) & 1) == 0 {
            fuzz.extend_from_slice(b"PATCH");
        } else {
            fuzz.extend_from_slice(b"BPS1");
        }
        for _ in 0..len {
            fuzz.push((xorshift64(&mut seed) & 0xff) as u8);
        }
        let _r1 = apply_ips(b"seed", &fuzz);
        let _r2 = apply_bps(b"seed", &fuzz);
    }
}

#[test]
fn audit_regressions_pe_high_lfanew_and_macho_edge_cases() {
    let dir = fresh_tmp_dir("audit-reg");
    let _guard = DirCleanup(dir.clone());

    // MAJOR #1: PE header at `e_lfanew = 0xf80` (straddling 4 KiB) and `0x1000` (past 4 KiB).
    for lfanew in [0xf80usize, 0x1000usize] {
        let mut pe = vec![0u8; lfanew + 512];
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&(lfanew as u32).to_le_bytes());
        pe[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
        pe[lfanew + 20..lfanew + 22].copy_from_slice(&240u16.to_le_bytes());
        let opt = lfanew + 24;
        pe[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes());
        let cksum_off = opt + 64;
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        let sec_off = opt + 144;
        pe[sec_off..sec_off + 4].copy_from_slice(&0x1400u32.to_le_bytes());
        pe[sec_off + 4..sec_off + 8].copy_from_slice(&0x80u32.to_le_bytes());

        let src = dir.join(format!("pe_{lfanew:x}.exe"));
        let dst = dir.join(format!("pe_{lfanew:x}_out.exe"));
        std::fs::write(&src, &pe).expect("write pe");
        let res = patch_export(
            &src,
            &dst,
            &[PatchOp {
                offset: (lfanew + 400) as u64,
                bytes: vec![0x42],
            }],
            PatchMode::InPlace,
        )
        .expect("patch high-lfanew pe");
        assert_eq!(res.warnings.len(), 1, "lfanew={lfanew:#x} must warn");
        let out = std::fs::read(&dst).expect("read pe");
        assert_eq!(
            &out[sec_off..sec_off + 8],
            &[0u8; 8],
            "lfanew={lfanew:#x} must clear SECURITY dir"
        );
        let stored = u32::from_le_bytes(out[cksum_off..cksum_off + 4].try_into().expect("u32"));
        assert_eq!(stored, pe_checksum(&out, cksum_off));
    }

    // MAJOR #2: Mach-O with `n_code_slots < ceil(code_limit / page_size)` must be rejected.
    for bad_slots in [0u32, 1u32] {
        let mut m = build_synthetic_macho(0x2, 2, true);
        let cd = 0x1800usize + 20; // `code_limit = 0x1800`, 2 pages of 4096 required
        m[cd + 28..cd + 32].copy_from_slice(&bad_slots.to_be_bytes());
        assert!(verify_macho_adhoc(&m).is_err(), "bad_slots={bad_slots}");
        assert!(
            resign_macho_adhoc(&mut m).is_err(),
            "resign bad_slots={bad_slots}"
        );
    }

    // MINOR #4: Mach-O streaming re-sign with `sizeofcmds > 64 KiB`.
    let pad_cmd_size = 70_000u32;
    let sizeofcmds = pad_cmd_size + 16;
    let code_limit = 0x14000u32; // > 32 + 70_016
    let n_slots = code_limit.div_ceil(4096);
    let cd_len = 44 + n_slots * 32;
    let sb_len = 20 + cd_len;
    let mut big_m = vec![0x90u8; (code_limit + sb_len) as usize];
    big_m[0..4].copy_from_slice(&[0xcf, 0xfa, 0xed, 0xfe]);
    big_m[16..20].copy_from_slice(&2u32.to_le_bytes());
    big_m[20..24].copy_from_slice(&sizeofcmds.to_le_bytes());
    // Dummy load command (type 0) of size `pad_cmd_size` at 32.
    big_m[32..36].copy_from_slice(&0u32.to_le_bytes());
    big_m[36..40].copy_from_slice(&pad_cmd_size.to_le_bytes());
    let lc = 32 + pad_cmd_size as usize;
    big_m[lc..lc + 4].copy_from_slice(&0x1du32.to_le_bytes());
    big_m[lc + 4..lc + 8].copy_from_slice(&16u32.to_le_bytes());
    big_m[lc + 8..lc + 12].copy_from_slice(&code_limit.to_le_bytes());
    big_m[lc + 12..lc + 16].copy_from_slice(&sb_len.to_le_bytes());
    let sb = code_limit as usize;
    big_m[sb..sb + 4].copy_from_slice(&0xfade_0cc0u32.to_be_bytes());
    big_m[sb + 4..sb + 8].copy_from_slice(&sb_len.to_be_bytes());
    big_m[sb + 8..sb + 12].copy_from_slice(&1u32.to_be_bytes());
    big_m[sb + 12..sb + 16].copy_from_slice(&0u32.to_be_bytes());
    big_m[sb + 16..sb + 20].copy_from_slice(&20u32.to_be_bytes());
    let cd = sb + 20;
    big_m[cd..cd + 4].copy_from_slice(&0xfade_0c02u32.to_be_bytes());
    big_m[cd + 4..cd + 8].copy_from_slice(&cd_len.to_be_bytes());
    big_m[cd + 12..cd + 16].copy_from_slice(&2u32.to_be_bytes());
    big_m[cd + 16..cd + 20].copy_from_slice(&44u32.to_be_bytes());
    big_m[cd + 28..cd + 32].copy_from_slice(&n_slots.to_be_bytes());
    big_m[cd + 32..cd + 36].copy_from_slice(&code_limit.to_be_bytes());
    big_m[cd + 36] = 32;
    big_m[cd + 37] = 2;
    big_m[cd + 39] = 12;
    let msrc = dir.join("big.macho");
    let mdst = dir.join("big_out.macho");
    std::fs::write(&msrc, &big_m).expect("write big macho");
    let mres = patch_export(&msrc, &mdst, &[], PatchMode::InPlace).expect("patch big macho");
    assert!(mres.warnings.is_empty());
    let mout = std::fs::read(&mdst).expect("read big macho");
    assert_eq!(
        verify_macho_adhoc(&mout).expect("verify big macho"),
        MachoAdhocStatus::Valid {
            slots_verified: n_slots
        }
    );

    // Malformed Fat/universal Mach-O (nfat_arch == 0) fails loudly on both resign and verify
    // instead of silently skipping signature updates.
    let mut fat = vec![0u8; 64];
    fat[0..4].copy_from_slice(&0xcafe_babeu32.to_be_bytes());
    assert!(resign_macho_adhoc(&mut fat).is_err());
    assert!(verify_macho_adhoc(&fat).is_err());
}
