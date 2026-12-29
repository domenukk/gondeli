//! Integration & unit tests for `.eh_frame`, `ElfAuxvInfo`, UPX NRV2B/2D/2E, base-address
//! hash-join, Intel HEX / S-Record, `FileBytesAnchor`, and optional PDB loading.

use std::path::{Path, PathBuf};
use std::process::Command;

use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE, Endianness, Perms, ProvenanceKind};
use gndli_loader::{
    DiagnosticKind, EH_FRAME_CONFIDENCE_BPS, FileBytesAnchor, LoadOptions, LoadRegion, LoaderError,
    M_LZMA, M_NRV2B_LE32, M_NRV2D_LE32, M_NRV2E_LE32, MAX_UNPACK_BYTES, decompress_nrv2b,
    decompress_nrv2d, decompress_nrv2e, infer_raw_base, load_bytes, load_file, parse_ihex,
    parse_ihex_with_data, parse_srec, parse_srec_with_data, rebase_anchor, unfilter_block,
    unpack_upx,
};

fn corpus_root() -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus_out");
    if path.join("manifest.json").is_file() {
        Some(path)
    } else {
        None
    }
}

fn upx_available() -> bool {
    match Command::new("upx").arg("--version").output() {
        Ok(out) => out.status.success(),
        Err(_err) => false,
    }
}

#[test]
fn eh_frame_discovers_stripped_functions_and_auxv() {
    let Some(root) = corpus_root() else {
        return;
    };

    for compiler in [
        "gcc",
        "aarch64-linux-gnu-gcc",
        "arm-linux-gnueabihf-gcc",
        "riscv64-linux-gnu-gcc",
    ] {
        let stripped = root
            .join(compiler)
            .join("O2/17_cwe134_format_string.stripped.elf");
        let unstripped = root.join(compiler).join("O2/17_cwe134_format_string.elf");
        if !stripped.is_file() || !unstripped.is_file() {
            continue;
        }
        let (sdb, srep) = load_file(&stripped, &LoadOptions::new()).expect("load stripped ELF");
        let (udb, _urep) =
            load_file(&unstripped, &LoadOptions::new()).expect("load unstripped ELF");

        let auxv = srep.auxv.expect("ELF must populate ElfAuxvInfo");
        assert!(auxv.phent >= 32);
        assert!(auxv.phnum >= 2);
        assert_ne!(auxv.entry, 0);

        let uview = udb.view();
        let sview = sdb.view();
        let orig_main = uview.function_by_name("main").expect("unstripped main");

        // `arm-linux-gnueabihf` emits `.ARM.exidx` instead of `.eh_frame`, while the other
        // 3 ISAs carry `.eh_frame` FDEs discovering `main` and helpers.
        if compiler != "arm-linux-gnueabihf-gcc" {
            let eh_funcs: Vec<_> = sview
                .functions()
                .filter(|f| {
                    f.provenance.kind == ProvenanceKind::Loader
                        && f.provenance.source_note == "eh_frame"
                })
                .collect();
            assert!(
                !eh_funcs.is_empty(),
                "expected .eh_frame functions on stripped {compiler} ELF"
            );
            for f in &eh_funcs {
                assert_eq!(f.provenance.confidence.bps(), EH_FRAME_CONFIDENCE_BPS);
                let perms = sview.permissions_at(f.entry).expect("mapped");
                assert!(perms.contains(Perms::EXECUTE));
            }
            assert!(
                sview.function_at(orig_main.entry).is_some(),
                "expected stripped {compiler} ELF to discover `main` at {}",
                orig_main.entry
            );
            assert!(
                sview.functions().count() >= 3,
                "expected >2 functions on stripped {compiler} ELF (got {})",
                sview.functions().count()
            );
        }

        // PIE rebase shifts both `.eh_frame` functions and `auxv`.
        let rebase = 0x4000_0000u64;
        let (_rdb, rrep) = load_file(&stripped, &LoadOptions::new().with_base_addr(rebase))
            .expect("rebased stripped ELF");
        let rauxv = rrep.auxv.expect("rebased auxv");
        let delta = rebase.wrapping_sub(srep.base_addr);
        assert_eq!(rauxv.entry, auxv.entry.wrapping_add(delta));
        assert_eq!(rauxv.phdr_vaddr, auxv.phdr_vaddr.wrapping_add(delta));
    }
}

#[test]
fn upx_live_roundtrip_nrv2b_2d_2e() {
    let Some(root) = corpus_root() else {
        return;
    };
    if !upx_available() {
        return;
    }

    let orig_path = root.join("gcc/O2/17_cwe134_format_string.elf");
    let orig_bytes = std::fs::read(&orig_path).expect("read original ELF");
    let tmp_dir = std::env::temp_dir().join(format!("gndli-upx-test-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    for (flag, expected_method) in [
        ("--nrv2b", M_NRV2B_LE32),
        ("--nrv2d", M_NRV2D_LE32),
        ("--nrv2e", M_NRV2E_LE32),
    ] {
        let packed_path = tmp_dir.join(format!("sample_{expected_method}.elf"));
        std::fs::copy(&orig_path, &packed_path).expect("copy executable");
        let status = Command::new("upx")
            .args(["-q", "-f", flag])
            .arg(&packed_path)
            .status()
            .expect("invoke upx");
        assert!(status.success(), "upx {flag} failed");
        let packed_bytes = std::fs::read(&packed_path).expect("read packed");

        let unpacked = unpack_upx(&packed_bytes)
            .unwrap_or_else(|err| panic!("unpack_upx {flag} failed: {err}"));
        assert_eq!(unpacked.method, expected_method);
        assert!(unpacked.checksum_verified);
        assert!(unpacked.block_count >= 2);
        assert_eq!(
            unpacked.bytes, orig_bytes,
            "UPX {flag} unpacked bytes must match original ELF byte-for-byte"
        );

        // `load_bytes` with default `unpack_upx = true` recovers the unpacked ELF seamlessly.
        let (db, rep) = load_bytes(&packed_bytes, &LoadOptions::new()).expect("load packed ELF");
        assert!(
            db.view().function_by_name("main").is_some(),
            "auto-unpacked {flag} ELF must expose `main`"
        );
        assert!(
            rep.diagnostics
                .iter()
                .any(|d| d.kind == DiagnosticKind::PackerDetected && d.message.contains("unpacked"))
        );
    }

    let _removed = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn upx_rejects_lzma_bombs_and_corrupt_streams() {
    // Empty and short inputs.
    assert!(matches!(unpack_upx(&[]), Err(LoaderError::UpxUnpack(_))));
    assert!(matches!(
        unpack_upx(b"UPX!"),
        Err(LoaderError::UpxUnpack(_))
    ));

    // Craft a minimal PackHeader with M_LZMA (14) and invalid/missing l_info (rejected as corrupt,
    // no longer unsupported since pure-Rust LZMA1 is implemented).
    let mut lzma = vec![0u8; 64];
    lzma[0..4].copy_from_slice(b"\x7fELF");
    let hdr = 64 - 36;
    lzma[hdr..hdr + 4].copy_from_slice(b"UPX!");
    lzma[hdr + 4] = 14;
    lzma[hdr + 5] = 22;
    lzma[hdr + 6] = M_LZMA;
    lzma[hdr + 16..hdr + 20].copy_from_slice(&4096u32.to_le_bytes());
    lzma[hdr + 24..hdr + 28].copy_from_slice(&4096u32.to_le_bytes());
    lzma[60..64].copy_from_slice(&16u32.to_le_bytes());
    assert!(matches!(unpack_upx(&lzma), Err(LoaderError::UpxUnpack(_))));

    // Unknown compression method 99 is still rejected explicitly.
    let mut unknown = lzma.clone();
    unknown[hdr + 6] = 99;
    assert!(matches!(
        unpack_upx(&unknown),
        Err(LoaderError::UnsupportedUpxMethod(99))
    ));

    // 129 MiB bomb rejected before allocating.
    let mut bomb = lzma.clone();
    bomb[hdr + 6] = M_NRV2B_LE32;
    let huge = (MAX_UNPACK_BYTES as u32) + 1024 * 1024;
    bomb[hdr + 16..hdr + 20].copy_from_slice(&huge.to_le_bytes());
    bomb[hdr + 24..hdr + 28].copy_from_slice(&huge.to_le_bytes());
    assert!(matches!(unpack_upx(&bomb), Err(LoaderError::UpxUnpack(_))));

    // Fuzz NRV decompressors and unpack_upx with deterministic pseudo-random bytes (0 panics).
    let mut seed = 0xdead_beef_cafe_babeu64;
    for _ in 0..250 {
        let mut buf = Vec::new();
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let len = (seed as usize) % 64;
        for _ in 0..len {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            buf.push((seed & 0xff) as u8);
        }
        let _r1 = decompress_nrv2b(&buf, 256);
        let _r2 = decompress_nrv2d(&buf, 256);
        let _r3 = decompress_nrv2e(&buf, 256);
        let _r4 = unpack_upx(&buf);
    }

    // ARM BL (0x50) and x86 E8/E9/Jcc (0x26, 0x49) unfilter smoke checks.
    let mut x86_buf = [0xe8, 0x10, 0x00, 0x00, 0x00, 0x90];
    unfilter_block(&mut x86_buf, 0x26, 0, 0).expect("unfilter 0x26");
    assert_eq!(x86_buf[1..5], 0x0fu32.to_le_bytes());

    let mut cto_buf = [0xe8, 0xab, 0x00, 0x01, 0x20, 0x90];
    unfilter_block(&mut cto_buf, 0x49, 0xab, 0).expect("unfilter 0x49");
    assert_eq!(cto_buf[1..5], 0x011fu32.to_le_bytes());

    let mut arm_buf = [0x04, 0x00, 0x00, 0xeb, 0x05, 0x00, 0x00, 0xeb];
    unfilter_block(&mut arm_buf, 0x50, 0, 0).expect("unfilter 0x50");
    assert_eq!(
        u32::from_le_bytes([arm_buf[4], arm_buf[5], arm_buf[6], arm_buf[7]]),
        0xeb00_0004
    );
}

#[test]
fn base_find_ihex_srec_and_file_bytes_anchor() {
    // 1. Page-remainder hash-join on synthetic x86_64 image loaded at 0x8000_0000.
    let true_base = 0x0000_0000_8000_0000u64;
    let mut img = vec![0u8; 0x3000];
    let str_offs = [0x1123usize, 0x1456, 0x1789, 0x2042, 0x23ab];
    for (i, &off) in str_offs.iter().enumerate() {
        let s = format!("firmware_string_label_{i}\0");
        img[off..off + s.len()].copy_from_slice(s.as_bytes());
        let ptr = true_base + (off as u64);
        let slot = 0x100 + i * 8;
        img[slot..slot + 8].copy_from_slice(&ptr.to_le_bytes());
    }
    // Add an x86_64 prologue and a pointer to it.
    let fn_off = 0x0840usize;
    img[fn_off..fn_off + 4].copy_from_slice(&[0x55, 0x48, 0x89, 0xe5]);
    img[0x180..0x188].copy_from_slice(&(true_base + fn_off as u64).to_le_bytes());

    let cands = infer_raw_base(&img, ArchId::X86_64, Endianness::Little);
    assert!(!cands.is_empty());
    assert_eq!(cands[0].base, true_base);
    assert!(cands[0].matched_refs >= 6);

    // 2. Dual-mode ARM Cortex-M vector table.
    let mut cm = vec![0u8; 0x200];
    cm[0..4].copy_from_slice(&0x2002_0000u32.to_le_bytes());
    cm[4..8].copy_from_slice(&0x0800_0101u32.to_le_bytes());
    cm[8..12].copy_from_slice(&0x0800_0121u32.to_le_bytes());
    cm[12..16].copy_from_slice(&0x0800_0141u32.to_le_bytes());
    let cm_cands = infer_raw_base(&cm, ArchId::Thumb, Endianness::Little);
    assert_eq!(cm_cands[0].base, 0x0800_0000);

    // 3. Intel HEX (04 extended linear + 00 data + 01 EOF) and bad checksum rejection.
    let ihex = "\
:020000040800F2\n\
:0400000001020304F2\n\
:0400040005060708DE\n\
:020000021000EC\n\
:02001000AABB89\n\
:00000001FF\n";
    let regs = parse_ihex(ihex).expect("parse valid ihex");
    assert_eq!(regs.len(), 2);
    assert_eq!(regs[0].vaddr, 0x0001_0010);
    assert_eq!(regs[0].mem_len, 2);
    assert_eq!(regs[1].vaddr, 0x0800_0000);
    assert_eq!(regs[1].mem_len, 8);
    let parsed = parse_ihex_with_data(ihex).expect("parse ihex data");
    assert_eq!(parsed.data, vec![0xaa, 0xbb, 1, 2, 3, 4, 5, 6, 7, 8]);

    let bad_ihex = ":0400000001020304F3\n:00000001FF\n";
    assert!(matches!(
        parse_ihex(bad_ihex),
        Err(LoaderError::HexRecord { .. })
    ));

    // 4. Motorola S-Record (S0, S1, S3, S7) and bad checksum rejection.
    let srec = "\
S00600004844521B\n\
S1071000DEADBEEFB0\n\
S309080000001122334444\n\
S70508000000F2\n";
    let sregs = parse_srec(srec).expect("parse valid srec");
    assert_eq!(sregs.len(), 2);
    assert_eq!(sregs[0].vaddr, 0x1000);
    assert_eq!(sregs[1].vaddr, 0x0800_0000);
    let sparsed = parse_srec_with_data(srec).expect("parse srec data");
    assert_eq!(sparsed.start_addr, Some(0x0800_0000));
    assert_eq!(
        sparsed.data,
        vec![0xde, 0xad, 0xbe, 0xef, 0x11, 0x22, 0x33, 0x44]
    );

    let bad_srec = "S1071000DEADBEEFB1\nS9030000FC\n";
    assert!(matches!(
        parse_srec(bad_srec),
        Err(LoaderError::HexRecord { .. })
    ));

    // 5. FileBytesAnchor & rebase_anchor.
    let raw = b"0123456789ABCDEFhello_world\0";
    let anchor = FileBytesAnchor::from_file(raw, 16, 11).expect("anchor");
    let regions_a = vec![LoadRegion {
        name: "FLASH".to_string(),
        file_offset: 0,
        file_len: raw.len() as u64,
        vaddr: 0x1000,
        mem_len: 0x100,
        perms: Perms::RX,
        zero_fill: false,
        space: DEFAULT_RAM_SPACE,
    }];
    let regions_b = vec![LoadRegion {
        vaddr: 0x0800_0000,
        ..regions_a[0].clone()
    }];
    assert_eq!(
        rebase_anchor(&anchor, raw, &regions_a),
        Some(Address::new(DEFAULT_RAM_SPACE, 0x1010))
    );
    assert_eq!(
        rebase_anchor(&anchor, raw, &regions_b),
        Some(Address::new(DEFAULT_RAM_SPACE, 0x0800_0010))
    );
    let mut mutated = raw.to_vec();
    mutated[16] ^= 1;
    assert_eq!(rebase_anchor(&anchor, &mutated, &regions_b), None);
}

#[cfg(feature = "pdb")]
#[test]
fn pdb_rejects_empty_and_garbage() {
    let mut db = gndli_core::ProgramDb::new(ArchId::X86_64, Endianness::Little);
    assert!(matches!(
        gndli_loader::load_pdb_bytes(&mut db, &[], 0x0001_4000_0000),
        Err(LoaderError::EmptyInput)
    ));
    assert!(matches!(
        gndli_loader::load_pdb_bytes(&mut db, b"not a pdb file", 0x0001_4000_0000),
        Err(LoaderError::Pdb(_))
    ));
}
