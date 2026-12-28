// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 audit regression tests (`#1320`, `#1315`) for `N-04` (`M5`–`M9`, `m7`–`m13`).

use gndli_core::Perms;
use gndli_loader::{
    BinaryFormat, LoadOptions, LoaderError, MAX_PATCH_FILE_BYTES, MachoAdhocStatus, MachoFatSlice,
    PatchMode, PatchOp, append_container_section, append_container_section_in_slice, apply_ips,
    apply_patches_bytes_with_mode, detect_format, encode_ips, is_macho_fat, load_bytes,
    parse_macho_fat, patch_macho_fat_slice, repack_macho_fat, resign_macho_adhoc,
    resign_macho_adhoc_slice, resolve_va_to_file_offset, verify_macho_adhoc,
    verify_macho_adhoc_slice,
};
#[cfg(not(target_arch = "wasm32"))]
use gndli_loader::{
    PatchExportOptions, patch_export, patch_export_verified, verify_patch_readback,
};

use crate::w11_builders::{
    ElfPhdrSpec, ElfSecSpec, PeBuildSpec, PeSecSpec, build_elf32, build_elf64, build_macho64,
    build_pe, byte_swap_fat_header, put_u16, put_u32, put_u64,
};

fn simple_elf64() -> Vec<u8> {
    build_elf64(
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
    )
}

fn simple_pe64(sec_dir: (u32, u32)) -> Vec<u8> {
    build_pe(&PeBuildSpec {
        is_64: true,
        machine: 0x8664,
        image_base: 0x1_4000_0000,
        entry_rva: 0x1000,
        import_dir: (0, 0),
        exc_dir: (0, 0),
        sec_dir,
        sections: vec![PeSecSpec {
            name: ".text",
            rva: 0x1000,
            vsize: 0x100,
            chars: 0x6000_0020,
            data: vec![0xc3; 0x100],
        }],
    })
}

#[test]
fn m5_m8_m9_grow_segment_readback_empty_ops_and_prealloc_validation() {
    // m9: zero-length past-EOF op never grows raw OR ELF.
    let (raw_same, _) = apply_patches_bytes_with_mode(
        &[0x11, 0x22],
        &[PatchOp {
            offset: 100,
            bytes: Vec::new(),
        }],
        PatchMode::GrowSegment,
    )
    .expect("raw empty");
    assert_eq!(raw_same, vec![0x11, 0x22]);

    // m8: malformed ELF and 2-slice Fat fail immediately on near-MAX_PATCH_FILE_BYTES offset
    // without allocating a 512 MiB tail.
    let huge = [PatchOp {
        offset: MAX_PATCH_FILE_BYTES - 1,
        bytes: vec![0x90],
    }];
    assert!(
        apply_patches_bytes_with_mode(b"\x7fELF\x02\x01\x01\x00", &huge, PatchMode::GrowSegment)
            .is_err()
    );
    let x64 = build_macho64(0x0100_0007, 3, true, None, false);
    let arm = build_macho64(0x0100_000c, 0, true, None, false);
    let s0 = MachoFatSlice::from_thin(&x64, 12).unwrap();
    let s1 = MachoFatSlice::from_thin(&arm, 14).unwrap();
    let fat2 = repack_macho_fat(&[(s0, &x64), (s1, &arm)], false).unwrap();
    assert!(apply_patches_bytes_with_mode(&fat2, &huge, PatchMode::GrowSegment).is_err());

    // m8: PE FileAlignment > 0x10000 rejected.
    let mut bad_align_pe = simple_pe64((0, 0));
    put_u32(&mut bad_align_pe, 0x40 + 24 + 32, 0x1000_0000);
    put_u32(&mut bad_align_pe, 0x40 + 24 + 36, 0x1000_0000);
    assert!(append_container_section(&bad_align_pe, ".gndli", &[0x90], Perms::RX).is_err());

    #[cfg(not(target_arch = "wasm32"))]
    {
        let dir = std::env::temp_dir().join(format!("gndli-w11-m5-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let grow_opts = PatchExportOptions {
            mode: PatchMode::GrowSegment,
            allow_symlink: false,
        };

        // 1-slice FAT_CIGAM: tail-only (spans=1) and combined in-place + tail (spans=2).
        let fat1_le = byte_swap_fat_header(&repack_macho_fat(&[(s0, &x64)], false).unwrap(), false);
        let (_, f1s) = parse_macho_fat(&fat1_le).unwrap();
        let fsrc = dir.join("f1.macho");
        std::fs::write(&fsrc, &fat1_le).unwrap();
        let fdst1 = dir.join("f1_out1.macho");
        let (_, rb1) = patch_export_verified(
            &fsrc,
            &fdst1,
            &[PatchOp {
                offset: fat1_le.len() as u64,
                bytes: vec![0x90, 0xc3],
            }],
            grow_opts,
        )
        .expect("fat1 grow");
        assert_eq!(rb1.spans_verified, 1);
        assert_eq!(
            &std::fs::read(&fdst1).unwrap()[0..4],
            &[0xbe, 0xba, 0xfe, 0xca]
        );

        let fdst2 = dir.join("f1_out2.macho");
        let (_, rb2) = patch_export_verified(
            &fsrc,
            &fdst2,
            &[
                PatchOp {
                    offset: f1s[0].offset + 0x800,
                    bytes: vec![0xcc],
                },
                PatchOp {
                    offset: fat1_le.len() as u64,
                    bytes: vec![0x90, 0xc3],
                },
            ],
            grow_opts,
        )
        .expect("fat1 combined");
        assert_eq!(rb2.spans_verified, 2);

        // ELF64: combined in-place + gapped/overlapping tail (spans=2), plus in-place + empty tail.
        let elf = simple_elf64();
        let esrc = dir.join("in.elf");
        std::fs::write(&esrc, &elf).unwrap();
        let edst = dir.join("out.elf");
        let elen = elf.len() as u64;
        let (_, erb) = patch_export_verified(
            &esrc,
            &edst,
            &[
                PatchOp {
                    offset: 0x80,
                    bytes: vec![0x90],
                },
                PatchOp {
                    offset: elen + 2,
                    bytes: vec![0xaa, 0xbb, 0xcc],
                },
                PatchOp {
                    offset: elen + 3,
                    bytes: vec![0xdd],
                },
            ],
            grow_opts,
        )
        .expect("elf combined");
        assert_eq!(erb.spans_verified, 2);
        let ebytes = std::fs::read(&edst).unwrap();
        assert_eq!(ebytes[0x80], 0x90);
        let (edb, _) = load_bytes(&ebytes, &LoadOptions::new()).unwrap();
        assert!(
            edb.view()
                .segments()
                .any(|s| s.bytes.as_ref() == [0, 0, 0xaa, 0xdd, 0xcc])
        );

        let edst_empty = dir.join("out_empty.elf");
        let (eres, erb_e) = patch_export_verified(
            &esrc,
            &edst_empty,
            &[
                PatchOp {
                    offset: 0x80,
                    bytes: vec![0x90],
                },
                PatchOp {
                    offset: elen + 1,
                    bytes: Vec::new(),
                },
            ],
            grow_opts,
        )
        .expect("elf empty tail");
        assert_eq!(eres.bytes_written, elen);
        assert_eq!(erb_e.spans_verified, 1);

        // PE32+ and thin Mach-O 64 GrowSegment via patch_export_verified.
        let pe = simple_pe64((0x400, 0x10));
        let psrc = dir.join("in.pe");
        std::fs::write(&psrc, &pe).unwrap();
        let (pres, prb) = patch_export_verified(
            &psrc,
            dir.join("out.pe"),
            &[PatchOp {
                offset: pe.len() as u64,
                bytes: vec![0x90, 0xc3],
            }],
            grow_opts,
        )
        .expect("pe grow");
        assert_eq!(prb.spans_verified, 1);
        assert!(
            pres.warnings
                .iter()
                .any(|w| w.message.contains("Authenticode"))
        );

        let msrc = dir.join("in.macho");
        std::fs::write(&msrc, &x64).unwrap();
        let (mres, mrb) = patch_export_verified(
            &msrc,
            dir.join("out.macho"),
            &[PatchOp {
                offset: x64.len() as u64,
                bytes: vec![0x90, 0xc3],
            }],
            grow_opts,
        )
        .expect("macho grow");
        assert_eq!(mrb.spans_verified, 1);
        // No duplicate trailing-byte warning from a redundant second re-sign pass.
        let trail_warns = mres
            .warnings
            .iter()
            .filter(|w| w.message.contains("trailing byte"))
            .count();
        assert_eq!(trail_warns, 1);

        let _rm = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn m6_m7_append_warnings_thin_fat_parity_and_uncovered_bytes() {
    let x64 = build_macho64(0x0100_0007, 3, true, None, false);
    let arm = build_macho64(0x0100_000c, 0, true, None, false);
    let s0 = MachoFatSlice::from_thin(&x64, 12).unwrap();
    let s1 = MachoFatSlice::from_thin(&arm, 14).unwrap();
    let fat2 = repack_macho_fat(&[(s0, &x64), (s1, &arm)], false).unwrap();

    let (thin_out, thin_meta) =
        append_container_section_in_slice(&x64, "__gndli", &[0xcc; 8], Perms::RX, None)
            .expect("thin inject");
    let (fat_out, fat_meta) =
        append_container_section_in_slice(&fat2, "__gndli", &[0xcc; 8], Perms::RX, Some(0))
            .expect("fat inject");
    assert!(
        thin_meta
            .warnings
            .iter()
            .any(|w| w.message.contains("trailing byte"))
    );
    assert!(
        fat_meta
            .warnings
            .iter()
            .any(|w| w.message.contains("fat slice 0:") && w.message.contains("trailing byte"))
    );
    let thin_st = verify_macho_adhoc(&thin_out).unwrap();
    let fat_st = verify_macho_adhoc_slice(&fat_out, Some(0)).unwrap();
    assert_eq!(thin_st, fat_st);
    assert!(!thin_st.is_valid());
    assert!(matches!(
        thin_st,
        MachoAdhocStatus::UncoveredBytes {
            slots_verified: 1,
            gap_bytes: 0,
            trailing_bytes,
        } if trailing_bytes > 0
    ));

    // Gap between codeLimit and LC_CODE_SIGNATURE dataoff -> UncoveredBytes.
    let mut gapped = x64.clone();
    let cd = 0x1000usize + 20;
    gapped[cd + 32..cd + 36].copy_from_slice(&0x0ff0u32.to_be_bytes());
    let gw = resign_macho_adhoc(&mut gapped).expect("resign gap");
    assert!(gw.iter().any(|w| w.message.contains("gap=16")));
    assert_eq!(
        verify_macho_adhoc(&gapped).unwrap(),
        MachoAdhocStatus::UncoveredBytes {
            slots_verified: 1,
            gap_bytes: 16,
            trailing_bytes: 0,
        }
    );

    // PE append_container_section surfaces Authenticode warning.
    let (_, pe_meta) =
        append_container_section(&simple_pe64((0x400, 0x20)), ".gndli", &[0x90], Perms::RX)
            .expect("pe append");
    assert!(
        pe_meta
            .warnings
            .iter()
            .any(|w| w.message.contains("Authenticode"))
    );
}

#[test]
fn m8_m9_java_class_disambiguation_cigam_preservation_and_fat_guards() {
    // Java 17, Java 21, and Java 17 preview (minor=0xffff).
    for hdr in [
        [0xca, 0xfe, 0xba, 0xbe, 0x00, 0x00, 0x00, 0x3d],
        [0xca, 0xfe, 0xba, 0xbe, 0x00, 0x00, 0x00, 0x41],
        [0xca, 0xfe, 0xba, 0xbe, 0xff, 0xff, 0x00, 0x3d],
    ] {
        let mut cls = vec![0u8; 64];
        cls[0..8].copy_from_slice(&hdr);
        assert!(!is_macho_fat(&cls));
        assert_eq!(detect_format(&cls), BinaryFormat::Raw);
        assert!(parse_macho_fat(&cls).is_err());
        let (patched, w) = apply_patches_bytes_with_mode(
            &cls,
            &[PatchOp {
                offset: 16,
                bytes: vec![0x42],
            }],
            PatchMode::InPlace,
        )
        .expect("java inplace");
        assert!(w.is_empty());
        assert_eq!(patched[16], 0x42);
        assert!(
            apply_patches_bytes_with_mode(
                &cls,
                &[PatchOp {
                    offset: 64,
                    bytes: vec![0x01],
                }],
                PatchMode::GrowSegment,
            )
            .is_err()
        );
    }
    // Wasm v1 and ZIP rejected in GrowSegment.
    for blob in [
        b"\0asm\x01\0\0\0".as_slice(),
        b"PK\x03\x04\x14\0\0\0".as_slice(),
    ] {
        assert!(
            apply_patches_bytes_with_mode(
                blob,
                &[PatchOp {
                    offset: blob.len() as u64,
                    bytes: vec![1],
                }],
                PatchMode::GrowSegment,
            )
            .is_err()
        );
    }

    // M9: FAT_CIGAM and FAT_CIGAM_64 preserve endianness on all repack paths + multi-slice grow.
    let x64 = build_macho64(0x0100_0007, 3, true, None, false);
    let arm = build_macho64(0x0100_000c, 0, true, None, false);
    let s0 = MachoFatSlice::from_thin(&x64, 12).unwrap();
    let s1 = MachoFatSlice::from_thin(&arm, 14).unwrap();
    for (use_64, expected_magic) in [
        (false, [0xbe, 0xba, 0xfe, 0xca]),
        (true, [0xbf, 0xba, 0xfe, 0xca]),
    ] {
        let cigam = byte_swap_fat_header(
            &repack_macho_fat(&[(s0, &x64), (s1, &arm)], use_64).unwrap(),
            use_64,
        );
        let (r, _) = resign_macho_adhoc_slice(&cigam, Some(0)).unwrap();
        assert_eq!(&r[0..4], &expected_magic);
        let (p, _) = patch_macho_fat_slice(
            &cigam,
            Some(0),
            &[PatchOp {
                offset: x64.len() as u64,
                bytes: vec![0x90, 0xc3],
            }],
            PatchMode::GrowSegment,
        )
        .expect("multi-slice grow");
        assert_eq!(&p[0..4], &expected_magic);
        assert!(verify_macho_adhoc_slice(&p, Some(1)).unwrap().is_valid());
        let (a, _) =
            append_container_section_in_slice(&cigam, "__gndli", &[0x90], Perms::RX, Some(1))
                .unwrap();
        assert_eq!(&a[0..4], &expected_magic);
        // m10: overwriting Fat magic 0..4 cannot bypass slice-boundary check.
        assert!(
            apply_patches_bytes_with_mode(
                &cigam,
                &[PatchOp {
                    offset: 0,
                    bytes: vec![0; 4],
                }],
                PatchMode::InPlace,
            )
            .is_err()
        );
    }

    // m12: 28-byte MH_MAGIC_64 slice, align_log2 > 20, nested fat, truncated header, hash_off < 44,
    // and atomic multi-slice resign_macho_adhoc.
    let mut short64 = vec![0u8; 28];
    put_u32(&mut short64, 0, 0xfeed_facf);
    let sd = MachoFatSlice::from_thin(&short64, 0).unwrap();
    assert!(repack_macho_fat(&[(sd, &short64)], false).is_err());
    assert!(MachoFatSlice::from_thin(&x64, 21).is_err());
    let fat2 = repack_macho_fat(&[(s0, &x64), (s1, &arm)], false).unwrap();
    assert!(repack_macho_fat(&[(s0, &fat2)], false).is_err());
    assert!(verify_macho_adhoc(b"\xcf\xfa\xed\xfe").is_err());

    let mut bad_hoff = x64.clone();
    bad_hoff[0x1000 + 20 + 16..0x1000 + 20 + 20].copy_from_slice(&16u32.to_be_bytes());
    assert!(resign_macho_adhoc(&mut bad_hoff).is_err());
    assert!(verify_macho_adhoc(&bad_hoff).is_err());

    let mut bad_fat = fat2.clone();
    let (_, bs) = parse_macho_fat(&bad_fat).unwrap();
    bad_fat[bs[0].offset as usize + 0x800] ^= 0xff; // slice 0 needs resign
    let s1_cd = bs[1].offset as usize + 0x1000 + 20;
    bad_fat[s1_cd + 16..s1_cd + 20].copy_from_slice(&4u32.to_be_bytes()); // slice 1 invalid
    let snapshot = bad_fat.clone();
    assert!(resign_macho_adhoc(&mut bad_fat).is_err());
    assert_eq!(bad_fat, snapshot, "slice 0 must not be partially mutated");

    // Streaming on Java .class, FAT_CIGAM_64, magic overwrite, and straddling patch.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let dir = std::env::temp_dir().join(format!("gndli-w11-m8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cls = vec![0u8; 64];
        cls[0..8].copy_from_slice(&[0xca, 0xfe, 0xba, 0xbe, 0x00, 0x00, 0x00, 0x3d]);
        let jsrc = dir.join("A.class");
        std::fs::write(&jsrc, &cls).unwrap();
        patch_export_verified(
            &jsrc,
            dir.join("B.class"),
            &[PatchOp {
                offset: 12,
                bytes: vec![0x99],
            }],
            PatchExportOptions::default(),
        )
        .expect("java stream inplace");
        assert!(
            patch_export(
                &jsrc,
                dir.join("C.class"),
                &[PatchOp {
                    offset: 64,
                    bytes: vec![1],
                }],
                PatchMode::GrowSegment,
            )
            .is_err()
        );

        let c64 = byte_swap_fat_header(
            &repack_macho_fat(&[(s0, &x64), (s1, &arm)], true).unwrap(),
            true,
        );
        let (_, c64s) = parse_macho_fat(&c64).unwrap();
        let csrc = dir.join("c64.macho");
        let cdst = dir.join("c64_out.macho");
        std::fs::write(&csrc, &c64).unwrap();
        patch_export_verified(
            &csrc,
            &cdst,
            &[PatchOp {
                offset: c64s[0].offset + 0x800,
                bytes: vec![0xcc],
            }],
            PatchExportOptions::default(),
        )
        .expect("stream cigam64");
        let cout = std::fs::read(&cdst).unwrap();
        assert_eq!(&cout[0..4], &[0xbf, 0xba, 0xfe, 0xca]);
        assert!(verify_macho_adhoc_slice(&cout, Some(0)).unwrap().is_valid());
        assert!(
            patch_export(
                &csrc,
                dir.join("bad1"),
                &[PatchOp {
                    offset: 0,
                    bytes: vec![0; 4],
                }],
                PatchMode::InPlace,
            )
            .is_err()
        );
        assert!(
            patch_export(
                &csrc,
                dir.join("bad2"),
                &[PatchOp {
                    offset: c64s[0].offset + c64s[0].size - 1,
                    bytes: vec![0, 0],
                }],
                PatchMode::InPlace,
            )
            .is_err()
        );
        let _rm = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn minor7_11_pn_xnum_and_resolve_va_strictness() {
    // m7: PN_XNUM with e_shoff == 0 rejected on ELF64 & ELF32; valid PN_XNUM works.
    let mut e64 = simple_elf64();
    let shoff = u64::from_le_bytes(e64[40..48].try_into().unwrap()) as usize;
    put_u16(&mut e64, 56, 0xffff);
    put_u32(&mut e64, shoff + 44, 1); // sh0.sh_info = 1
    assert_eq!(
        resolve_va_to_file_offset(&e64, 0x400010, 4, None).unwrap(),
        0x10
    );
    put_u64(&mut e64, 40, 0);
    assert!(resolve_va_to_file_offset(&e64, 0x400010, 4, None).is_err());

    // m11: p_memsz == 0 with p_filesz > 0 -> MalformedSegment even when another PT_LOAD matches.
    let bad_elf = build_elf64(
        2,
        62,
        0,
        &[
            ElfPhdrSpec {
                p_type: 1,
                p_flags: 4,
                p_offset: 0,
                p_vaddr: 0x500000,
                p_filesz: 0x10,
                p_memsz: 0,
            },
            ElfPhdrSpec {
                p_type: 1,
                p_flags: 5,
                p_offset: 0,
                p_vaddr: 0x400000,
                p_filesz: 0x40,
                p_memsz: 0x40,
            },
        ],
        &[],
    );
    assert!(matches!(
        resolve_va_to_file_offset(&bad_elf, 0x400010, 1, None),
        Err(LoaderError::MalformedSegment { .. })
    ));

    // Overlapping PT_LOADs rejected; non-PT_LOAD (PT_NOTE=4) ignored.
    let ov = build_elf64(
        2,
        62,
        0,
        &[
            ElfPhdrSpec {
                p_type: 1,
                p_flags: 5,
                p_offset: 0,
                p_vaddr: 0x400000,
                p_filesz: 0x40,
                p_memsz: 0x40,
            },
            ElfPhdrSpec {
                p_type: 1,
                p_flags: 5,
                p_offset: 0x10,
                p_vaddr: 0x400000,
                p_filesz: 0x40,
                p_memsz: 0x40,
            },
        ],
        &[],
    );
    assert!(resolve_va_to_file_offset(&ov, 0x400010, 1, None).is_err());

    // ELF32 wrapping past 2^32 rejected.
    let mut wrap32 = build_elf32(
        2,
        3,
        0,
        &[ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0,
            p_vaddr: 0xffff_f000,
            p_filesz: 0x2000,
            p_memsz: 0x2000,
        }],
        &[],
    );
    wrap32.resize(0x3000, 0);
    assert!(matches!(
        resolve_va_to_file_offset(&wrap32, 0x1_0000_0000, 1, None),
        Err(LoaderError::AddressOverflow { .. })
    ));

    // Big-endian Mach-O 32 & crafted __PAGEZERO with filesize > 0 & sizeofcmds mismatch.
    let mut mbe = vec![0u8; 0x200];
    mbe[0..4].copy_from_slice(&0xfeed_faceu32.to_be_bytes());
    mbe[16..20].copy_from_slice(&1u32.to_be_bytes());
    mbe[20..24].copy_from_slice(&56u32.to_be_bytes());
    mbe[28..32].copy_from_slice(&1u32.to_be_bytes());
    mbe[32..36].copy_from_slice(&56u32.to_be_bytes());
    mbe[52..56].copy_from_slice(&0x2000u32.to_be_bytes());
    mbe[56..60].copy_from_slice(&0x100u32.to_be_bytes());
    mbe[60..64].copy_from_slice(&0x80u32.to_be_bytes());
    mbe[64..68].copy_from_slice(&0x100u32.to_be_bytes());
    assert_eq!(
        resolve_va_to_file_offset(&mbe, 0x2010, 4, None).unwrap(),
        0x90
    );
    assert!(resolve_va_to_file_offset(&mbe, 0x2100, 0, None).is_err());
    mbe[20..24].copy_from_slice(&64u32.to_be_bytes()); // sizeofcmds != sum(cmdsize)
    assert!(resolve_va_to_file_offset(&mbe, 0x2010, 4, None).is_err());

    let mut pz = build_macho64(0x0100_0007, 3, false, None, false);
    put_u64(&mut pz, 32 + 48, 0x1000); // __PAGEZERO filesize = 0x1000, prot = 0
    assert!(resolve_va_to_file_offset(&pz, 0, 0, None).is_err());

    // PE VirtualSize == 0 (uses SizeOfRawData), VirtualSize < SizeOfRawData, and rva == 0 BSS.
    let pe_vs = build_pe(&PeBuildSpec {
        is_64: true,
        machine: 0x8664,
        image_base: 0x1_4000_0000,
        entry_rva: 0x1000,
        import_dir: (0, 0),
        exc_dir: (0, 0),
        sec_dir: (0, 0),
        sections: vec![
            PeSecSpec {
                name: ".z",
                rva: 0x1000,
                vsize: 0,
                chars: 0x4000_0040,
                data: vec![0; 0x100],
            },
            PeSecSpec {
                name: ".s",
                rva: 0x2000,
                vsize: 0x40,
                chars: 0x4000_0040,
                data: vec![0; 0x40],
            },
        ],
    });
    assert_eq!(
        resolve_va_to_file_offset(&pe_vs, 0x1_4000_1100, 4, None).unwrap(),
        0x500
    );
    assert!(resolve_va_to_file_offset(&pe_vs, 0x1_4000_2040, 1, None).is_err());

    let pe_rva0 = build_pe(&PeBuildSpec {
        is_64: true,
        machine: 0x8664,
        image_base: 0x1_4000_0000,
        entry_rva: 0,
        import_dir: (0, 0),
        exc_dir: (0, 0),
        sec_dir: (0, 0),
        sections: vec![PeSecSpec {
            name: ".bss0",
            rva: 0,
            vsize: 0x100,
            chars: 0xc000_0080,
            data: Vec::new(),
        }],
    });
    assert!(resolve_va_to_file_offset(&pe_rva0, 0x1_4000_0010, 1, None).is_err());
}

#[test]
fn encode_ips_eof_boundary_variants() {
    let eof = 0x45_4f46usize;
    let src = vec![0u8; eof + 32];
    for (start, len, rle) in [
        (eof, 14usize, true),
        (eof, 5, false),
        (eof - 1, 14, true),
        (eof + 1, 14, true),
        (eof - 0xffff, 0xffff + 14, false),
    ] {
        let mut dst = src.clone();
        for (k, b) in dst[start..start + len].iter_mut().enumerate() {
            *b = if rle { 0x77 } else { ((k % 251) + 1) as u8 };
        }
        let p = encode_ips(&src, &dst).expect("encode");
        assert_eq!(apply_ips(&src, &p).expect("apply"), dst);
    }
    // src.len() == 0x45_4f46, growing past EOF offset with 14-byte RLE.
    let short_src = vec![0u8; eof];
    let mut grown_dst = short_src.clone();
    grown_dst.extend(std::iter::repeat_n(0x55u8, 14));
    let p = encode_ips(&short_src, &grown_dst).expect("encode grow");
    assert_eq!(apply_ips(&short_src, &p).expect("apply grow"), grown_dst);
}

#[cfg(unix)]
#[test]
fn patch_export_and_readback_refuse_symlink_input_via_nofollow() {
    let dir = std::env::temp_dir().join(format!("gndli-w11-nofollow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let real = dir.join("real.bin");
    let link = dir.join("link.bin");
    let out = dir.join("out.bin");
    std::fs::write(&real, b"abcdef").unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();

    // Symlink input rejected when allow_symlink = false; allowed when allow_symlink = true.
    assert!(patch_export_verified(&link, &out, &[], PatchExportOptions::default()).is_err());
    let (res, _rb) = patch_export_verified(
        &link,
        &out,
        &[PatchOp {
            offset: 0,
            bytes: b"X".to_vec(),
        }],
        PatchExportOptions {
            mode: PatchMode::InPlace,
            allow_symlink: true,
        },
    )
    .expect("allow_symlink input");
    // verify_patch_readback refuses a symlink target via O_NOFOLLOW.
    let out_link = dir.join("out_link.bin");
    std::os::unix::fs::symlink(&out, &out_link).unwrap();
    assert!(verify_patch_readback(&out_link, res.bytes_written, &res.sha256, &[]).is_err());
    let _rm = std::fs::remove_dir_all(&dir);
}
