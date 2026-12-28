// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 integration tests for `gndli-loader` (`N-03`, `N-04`, `N-10`).

#![forbid(unsafe_code)]

mod w11_audit_patch;
mod w11_audit_syms;
mod w11_builders;
mod w11_syms;
mod w11_unwind;

use gndli_core::Perms;
use gndli_loader::{
    LoadOptions, MachoAdhocStatus, MachoFatSlice, PatchMode, PatchOp,
    append_container_section_in_slice, apply_ips, apply_patches_bytes_with_mode, encode_ips,
    is_macho_fat, load_bytes, parse_macho_fat, patch_macho_fat_slice, pe_checksum,
    repack_macho_fat, resign_macho_adhoc_slice, resolve_va_to_file_offset, verify_macho_adhoc,
    verify_macho_adhoc_slice,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_loader::{PatchExportOptions, patch_export, patch_export_verified};

use crate::w11_builders::{
    ElfPhdrSpec, ElfSecSpec, PeBuildSpec, PeSecSpec, build_elf32, build_elf64, build_macho64,
    build_pe, byte_swap_fat_header, put_u32,
};

// ---------------------------------------------------------------------------
// 5. N-04: GrowSegment, Fat Mach-O, resolve_va_to_file_offset, encode_ips EOF
// ---------------------------------------------------------------------------

#[test]
fn grow_segment_updates_structured_headers_and_rejects_invalid() {
    let payload = vec![0x90, 0x90, 0x31, 0xc0, 0xc3];

    // Raw flat still zero-extends.
    let (raw_out, _) = apply_patches_bytes_with_mode(
        &[0x11, 0x22],
        &[PatchOp {
            offset: 4,
            bytes: vec![0xaa, 0xbb],
        }],
        PatchMode::GrowSegment,
    )
    .expect("raw grow");
    assert_eq!(raw_out, vec![0x11, 0x22, 0, 0, 0xaa, 0xbb]);

    // ELF64: appends real PT_LOAD (e_phnum grows) and reloads with payload mapped.
    let elf = build_elf64(
        2,
        62,
        0x400000,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0,
            p_vaddr: 0x400000,
            p_filesz: 0x100,
            p_memsz: 0x100,
        }],
        &[ElfSecSpec {
            name: ".text",
            sh_type: 1,
            sh_flags: 6,
            sh_addr: 0x400080,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 0x80,
            sh_entsize: 0,
            data: vec![0xc3; 0x80],
        }],
    );
    let (elf_grown, ew) = apply_patches_bytes_with_mode(
        &elf,
        &[PatchOp {
            offset: elf.len() as u64,
            bytes: payload.clone(),
        }],
        PatchMode::GrowSegment,
    )
    .expect("elf grow");
    assert!(u16::from_le_bytes([elf_grown[56], elf_grown[57]]) > 1);
    assert!(
        ew.iter()
            .any(|d| d.message.contains("GrowSegment appended ELF"))
    );
    let (edb, _) = load_bytes(&elf_grown, &LoadOptions::new()).expect("reload grown elf");
    assert!(
        edb.view()
            .segments()
            .any(|s| s.perms.contains(Perms::RX) && s.bytes.as_ref() == payload.as_slice())
    );

    // In-bounds GrowSegment must NOT append a spurious segment.
    let (elf_same, _) = apply_patches_bytes_with_mode(
        &elf,
        &[PatchOp {
            offset: 0x80,
            bytes: vec![0x90],
        }],
        PatchMode::GrowSegment,
    )
    .expect("elf no-grow");
    assert_eq!(elf_same.len(), elf.len());

    // Straddling EOF rejected; malformed ELF rejected.
    assert!(
        apply_patches_bytes_with_mode(
            &elf,
            &[PatchOp {
                offset: elf.len() as u64 - 1,
                bytes: vec![0x90, 0x90]
            }],
            PatchMode::GrowSegment,
        )
        .is_err()
    );
    assert!(
        apply_patches_bytes_with_mode(
            b"\x7fELF\x02\x01\x01\x00",
            &[PatchOp {
                offset: 8,
                bytes: vec![0x90]
            }],
            PatchMode::GrowSegment,
        )
        .is_err()
    );

    // PE32+: appends .gndli, updates NumberOfSections & checksum, preserves Authenticode warning.
    let pe = build_pe(&PeBuildSpec {
        is_64: true,
        machine: 0x8664,
        image_base: 0x1_4000_0000,
        entry_rva: 0x1000,
        import_dir: (0, 0),
        exc_dir: (0, 0),
        sec_dir: (0x400, 0x20),
        sections: vec![PeSecSpec {
            name: ".text",
            rva: 0x1000,
            vsize: 0x100,
            chars: 0x6000_0020,
            data: vec![0xc3; 0x100],
        }],
    });
    let (pe_grown, pw) = apply_patches_bytes_with_mode(
        &pe,
        &[PatchOp {
            offset: pe.len() as u64,
            bytes: payload.clone(),
        }],
        PatchMode::GrowSegment,
    )
    .expect("pe grow");
    assert_eq!(u16::from_le_bytes([pe_grown[0x46], pe_grown[0x47]]), 2);
    assert!(pw.iter().any(|d| d.message.contains("Authenticode")));
    let cksum_off = 0x40 + 24 + 64;
    let stored = u32::from_le_bytes(pe_grown[cksum_off..cksum_off + 4].try_into().unwrap());
    assert_eq!(stored, pe_checksum(&pe_grown, cksum_off));
    let (pdb, _) = load_bytes(&pe_grown, &LoadOptions::new()).expect("reload pe");
    assert!(
        pdb.view()
            .segments()
            .any(|s| s.name == ".gndli" && s.bytes.as_ref() == payload.as_slice())
    );

    // Mach-O 64 ARM64 (signed): injects __GNDLI with 16 KiB alignment and warns on trailing bytes.
    let m_arm = build_macho64(0x0100_000c, 0, true, None, false);
    let (m_grown, mw) = apply_patches_bytes_with_mode(
        &m_arm,
        &[PatchOp {
            offset: m_arm.len() as u64,
            bytes: vec![0x1f, 0x20, 0x03, 0xd5],
        }],
        PatchMode::GrowSegment,
    )
    .expect("macho grow");
    assert!(mw.iter().any(|d| d.message.contains("trailing byte")));
    let (mdb, _) = load_bytes(&m_grown, &LoadOptions::new()).expect("reload macho");
    let mv = mdb.view();
    let gseg = mv
        .segments()
        .find(|s| s.name == "__GNDLI")
        .expect("__GNDLI");
    assert_eq!(gseg.range.start % 0x4000, 0);

    // On-disk `patch_export_verified` routes structured GrowSegment through header update too.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let dir = std::env::temp_dir().join(format!("gndli-w11-grow-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("in.elf");
        let dst = dir.join("out.elf");
        std::fs::write(&src, &elf).unwrap();
        let (res, rb) = patch_export_verified(
            &src,
            &dst,
            &[PatchOp {
                offset: elf.len() as u64,
                bytes: payload,
            }],
            PatchExportOptions {
                mode: PatchMode::GrowSegment,
                allow_symlink: false,
            },
        )
        .expect("export grow elf");
        assert_eq!(res.bytes_written, elf_grown.len() as u64);
        assert_eq!(rb.spans_verified, 1);
        assert_eq!(std::fs::read(&dst).unwrap(), elf_grown);

        // Malformed PE (MZ + PE\0\0, truncated opt hdr) must fail loudly on disk GrowSegment.
        let mut bad_pe = vec![0u8; 0x80];
        bad_pe[0..2].copy_from_slice(b"MZ");
        put_u32(&mut bad_pe, 0x3c, 0x50);
        bad_pe[0x50..0x54].copy_from_slice(b"PE\0\0");
        let bsrc = dir.join("bad.pe");
        std::fs::write(&bsrc, &bad_pe).unwrap();
        assert!(
            patch_export(
                &bsrc,
                dir.join("bad_out.pe"),
                &[PatchOp {
                    offset: 0x80,
                    bytes: vec![1]
                }],
                PatchMode::GrowSegment
            )
            .is_err()
        );
        let _rm = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn fat_macho_all_four_magics_patch_resign_verify_and_streaming() {
    let x64 = build_macho64(0x0100_0007, 3, true, None, false);
    let arm = build_macho64(0x0100_000c, 0, true, None, false);
    let s0 = MachoFatSlice::from_thin(&x64, 12).unwrap();
    let s1 = MachoFatSlice::from_thin(&arm, 14).unwrap();

    for use_64 in [false, true] {
        let fat_be = repack_macho_fat(&[(s0, &x64), (s1, &arm)], use_64).expect("repack");
        let fat_le = byte_swap_fat_header(&fat_be, use_64);
        for variant in [&fat_be, &fat_le] {
            assert!(is_macho_fat(variant));
            let (is_64, slices) = parse_macho_fat(variant).expect("parse fat");
            assert_eq!(is_64, use_64);
            assert_eq!(slices.len(), 2);
            // Ambiguous & out-of-range must fail loudly.
            assert!(verify_macho_adhoc(variant).is_err());
            assert!(verify_macho_adhoc_slice(variant, None).is_err());
            assert!(verify_macho_adhoc_slice(variant, Some(2)).is_err());
            assert!(resign_macho_adhoc_slice(variant, None).is_err());
            assert!(resign_macho_adhoc_slice(variant, Some(2)).is_err());
            assert!(
                verify_macho_adhoc_slice(variant, Some(0))
                    .unwrap()
                    .is_valid()
            );
            assert!(
                verify_macho_adhoc_slice(variant, Some(1))
                    .unwrap()
                    .is_valid()
            );
        }
    }
    assert!(verify_macho_adhoc_slice(&x64, Some(0)).is_err());

    // Single-slice fat is unambiguous for `None`.
    let fat1 = repack_macho_fat(&[(s0, &x64)], false).unwrap();
    assert!(verify_macho_adhoc(&fat1).unwrap().is_valid());
    let (fat1_grown, _) = apply_patches_bytes_with_mode(
        &fat1,
        &[PatchOp {
            offset: fat1.len() as u64,
            bytes: vec![0x90, 0xc3],
        }],
        PatchMode::GrowSegment,
    )
    .expect("1-slice fat grow");
    let (_, f1_slices) = parse_macho_fat(&fat1_grown).unwrap();
    assert!(f1_slices[0].size > x64.len() as u64);

    // Multi-slice patch_macho_fat_slice (InPlace + GrowSegment) & append_container_section_in_slice.
    let fat2 = repack_macho_fat(&[(s0, &x64), (s1, &arm)], false).unwrap();
    assert!(patch_macho_fat_slice(&fat2, None, &[], PatchMode::InPlace).is_err());
    assert!(patch_macho_fat_slice(&fat2, Some(5), &[], PatchMode::InPlace).is_err());
    assert!(
        apply_patches_bytes_with_mode(
            &fat2,
            &[PatchOp {
                offset: fat2.len() as u64,
                bytes: vec![0x90]
            }],
            PatchMode::GrowSegment,
        )
        .is_err()
    );

    let (patched, w) = patch_macho_fat_slice(
        &fat2,
        Some(1),
        &[PatchOp {
            offset: 0x800,
            bytes: vec![0x1f, 0x20, 0x03, 0xd5],
        }],
        PatchMode::InPlace,
    )
    .expect("patch slice 1");
    assert!(w.is_empty(), "{w:?}");
    assert!(
        verify_macho_adhoc_slice(&patched, Some(0))
            .unwrap()
            .is_valid()
    );
    assert!(
        verify_macho_adhoc_slice(&patched, Some(1))
            .unwrap()
            .is_valid()
    );

    // Tamper slice 0 in a FAT_CIGAM container, confirm Invalid, then resign_macho_adhoc_slice.
    let mut cigam = byte_swap_fat_header(&fat2, false);
    let (_, cs) = parse_macho_fat(&cigam).unwrap();
    cigam[cs[0].offset as usize + 0x800] ^= 0xff;
    assert!(matches!(
        verify_macho_adhoc_slice(&cigam, Some(0)).unwrap(),
        MachoAdhocStatus::Invalid { .. }
    ));
    let (resigned, rw) = resign_macho_adhoc_slice(&cigam, Some(0)).expect("resign slice 0");
    assert!(rw.is_empty());
    assert_eq!(&resigned[0..4], &[0xbe, 0xba, 0xfe, 0xca]);
    assert!(
        verify_macho_adhoc_slice(&resigned, Some(0))
            .unwrap()
            .is_valid()
    );

    // Grow slice 0 via append_container_section_in_slice; slice 1 stays aligned and valid.
    let (inj, meta) =
        append_container_section_in_slice(&fat2, "__gndli", &[0xcc; 8], Perms::RX, Some(0))
            .expect("inj");
    assert_eq!(
        &inj[meta.file_offset as usize..meta.file_offset as usize + 8],
        &[0xcc; 8]
    );
    assert!(verify_macho_adhoc_slice(&inj, Some(1)).unwrap().is_valid());

    // Container-level offset via resolve_va_to_file_offset + streaming patch_export_verified.
    let off1 = resolve_va_to_file_offset(&fat2, 0x1_0000_0800, 4, Some(1)).expect("va fat1");
    assert_eq!(off1, cs[1].offset + 0x800);
    // Patch hitting fat header must fail loudly.
    assert!(
        apply_patches_bytes_with_mode(
            &fat2,
            &[PatchOp {
                offset: 0x100,
                bytes: vec![1]
            }],
            PatchMode::InPlace
        )
        .is_err()
    );

    #[cfg(not(target_arch = "wasm32"))]
    {
        let dir = std::env::temp_dir().join(format!("gndli-w11-fat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("u.macho");
        let dst = dir.join("u_out.macho");
        std::fs::write(&src, &fat2).unwrap();
        let (res, _rb) = patch_export_verified(
            &src,
            &dst,
            &[PatchOp {
                offset: off1,
                bytes: vec![0x1f, 0x20, 0x03, 0xd5],
            }],
            PatchExportOptions::default(),
        )
        .expect("stream fat");
        assert!(res.warnings.is_empty(), "{:?}", res.warnings);
        let out = std::fs::read(&dst).unwrap();
        assert!(verify_macho_adhoc_slice(&out, Some(0)).unwrap().is_valid());
        assert!(verify_macho_adhoc_slice(&out, Some(1)).unwrap().is_valid());
        assert_eq!(
            &out[off1 as usize..off1 as usize + 4],
            &[0x1f, 0x20, 0x03, 0xd5]
        );
        let _rm = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn resolve_va_to_file_offset_strict_all_formats() {
    assert!(resolve_va_to_file_offset(&[], 0, 1, None).is_err());
    assert!(resolve_va_to_file_offset(&[0x90; 64], 0x10, 1, None).is_err());

    // ELF64 & ELF32 with file-backed [0x400000, 0x400100) and BSS [0x400100, 0x400400).
    let ph = [ElfPhdrSpec {
        p_type: 1,
        p_flags: 6,
        p_offset: 0x80,
        p_vaddr: 0x400000,
        p_filesz: 0x100,
        p_memsz: 0x400,
    }];
    let sec = [ElfSecSpec {
        name: ".data",
        sh_type: 1,
        sh_flags: 3,
        sh_addr: 0x400000,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 0x80,
        sh_entsize: 0,
        data: vec![0; 0x100],
    }];
    for elf in [
        build_elf64(2, 62, 0, &ph, &sec),
        build_elf32(2, 3, 0, &ph, &sec),
    ] {
        assert_eq!(
            resolve_va_to_file_offset(&elf, 0x400010, 4, None).unwrap(),
            0x90
        );
        assert_eq!(
            resolve_va_to_file_offset(&elf, 0x4000fc, 4, None).unwrap(),
            0x17c
        );
        assert!(
            resolve_va_to_file_offset(&elf, 0x10, 1, None).is_err(),
            "no < len fallback!"
        );
        assert!(
            resolve_va_to_file_offset(&elf, 0x400100, 0, None).is_err(),
            "BSS start"
        );
        assert!(
            resolve_va_to_file_offset(&elf, 0x400200, 1, None).is_err(),
            "BSS mid"
        );
        assert!(
            resolve_va_to_file_offset(&elf, 0x4000fc, 5, None).is_err(),
            "crosses into BSS"
        );
        assert!(
            resolve_va_to_file_offset(&elf, u64::MAX, 1, None).is_err(),
            "overflow"
        );
        assert!(
            resolve_va_to_file_offset(&elf, 0x400000, 1, Some(0)).is_err(),
            "fat_slice on ELF"
        );
    }

    // PE32 & PE32+ with .data raw 0x200, vsize 0x600 (BSS 0x200..0x600).
    for (is_64, base, mach) in [
        (false, 0x0040_0000u64, 0x014cu16),
        (true, 0x1_4000_0000, 0x8664),
    ] {
        let pe = build_pe(&PeBuildSpec {
            is_64,
            machine: mach,
            image_base: base,
            entry_rva: 0x1000,
            import_dir: (0, 0),
            exc_dir: (0, 0),
            sec_dir: (0, 0),
            sections: vec![PeSecSpec {
                name: ".data",
                rva: 0x1000,
                vsize: 0x600,
                chars: 0xc000_0040,
                data: vec![0; 0x200],
            }],
        });
        assert_eq!(
            resolve_va_to_file_offset(&pe, base + 0x1020, 4, None).unwrap(),
            0x420
        );
        assert_eq!(
            resolve_va_to_file_offset(&pe, base + 0x10, 4, None).unwrap(),
            0x10
        );
        assert!(
            resolve_va_to_file_offset(&pe, 0x10, 1, None).is_err(),
            "no < len fallback"
        );
        assert!(
            resolve_va_to_file_offset(&pe, base + 0x800, 1, None).is_err(),
            "header-sec gap"
        );
        assert!(
            resolve_va_to_file_offset(&pe, base + 0x1200, 1, None).is_err(),
            "PE BSS"
        );
        assert!(
            resolve_va_to_file_offset(&pe, base + 0x11fe, 4, None).is_err(),
            "PE cross BSS"
        );
        assert!(resolve_va_to_file_offset(&pe, base + 0x1000, 1, Some(0)).is_err());
    }

    // Mach-O 64 thin (with __PAGEZERO and __DATA BSS tail) & Mach-O 32 thin.
    let m64 = build_macho64(0x0100_0007, 3, false, None, true);
    assert_eq!(
        resolve_va_to_file_offset(&m64, 0x1_0000_0800, 4, None).unwrap(),
        0x800
    );
    assert_eq!(
        resolve_va_to_file_offset(&m64, 0x1_0000_1010, 4, None).unwrap(),
        0x1010
    );
    assert!(
        resolve_va_to_file_offset(&m64, 0x10, 1, None).is_err(),
        "__PAGEZERO"
    );
    assert!(
        resolve_va_to_file_offset(&m64, 0x1_0000_1200, 1, None).is_err(),
        "Mach-O BSS"
    );
    assert!(
        resolve_va_to_file_offset(&m64, 0x1_0000_11fe, 4, None).is_err(),
        "cross BSS"
    );
    assert!(resolve_va_to_file_offset(&m64, 0x1_0000_0800, 1, Some(0)).is_err());

    let mut m32 = vec![0u8; 0x200];
    put_u32(&mut m32, 0, 0xfeed_face);
    put_u32(&mut m32, 4, 7);
    put_u32(&mut m32, 16, 1);
    put_u32(&mut m32, 20, 56);
    put_u32(&mut m32, 28, 1); // LC_SEGMENT
    put_u32(&mut m32, 32, 56);
    m32[36..42].copy_from_slice(b"__TEXT");
    put_u32(&mut m32, 52, 0x1000);
    put_u32(&mut m32, 56, 0x200);
    put_u32(&mut m32, 60, 0);
    put_u32(&mut m32, 64, 0x200);
    assert_eq!(
        resolve_va_to_file_offset(&m32, 0x1080, 4, None).unwrap(),
        0x80
    );
    assert!(resolve_va_to_file_offset(&m32, 0x80, 4, None).is_err());
}

#[test]
fn encode_ips_rle_at_eof_offset_terminates_and_roundtrips() {
    let eof_off = 0x45_4f46usize;
    let src = vec![0u8; eof_off + 24];
    let mut dst = src.clone();
    dst[eof_off..eof_off + 16].fill(0xaa);
    let patch = encode_ips(&src, &dst).expect("encode_ips");
    let applied = apply_ips(&src, &patch).expect("apply_ips");
    assert_eq!(applied, dst);
}
