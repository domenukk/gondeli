//! Deterministic integration tests for the Wave-2 parity slice:
//!
//! - `StreamingCopyOnWrite` (sparse-hole preservation) & `patch_export_verified` readback
//! - ELF `PHT`/`PT_PHDR` relocation & `append_elf_load_segment` (ELF64 LE + ELF32 BE)
//! - Universal `MachOFat` 32/64 aligned repacking & Java `.class` rejection
//! - Mach-O 64/32 `__GNDLI` section injection & PE32+ section append
//! - MSVC RTTI (32-bit VA & 64-bit RVA) + `LIB:*` FID demarcation
//! - Cross-arch P-code `SPP` hashing, 11-stage `bindiff_cascade`, and `diff_basic_blocks`

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{
    AddrRange, Address, Annotation, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, Perms,
    ProgramDb, Provenance, ProvenanceKind, Relocation, Segment,
};
use gndli_loader::{
    BasicBlockFeatures, BlockMatchStage, CascadeInput, CascadeStage, FidEntry, FidIndex,
    FunctionFeatures, FunctionSig, LIB_BOUNDARY_KEY, LoadOptions, MACH_GNDLI_SEGMENT,
    MSVC_RTTI_KEY, MachoFatSlice, MsvcTypeKind, PatchExportOptions, PatchMode, PatchOp, SppHash,
    StreamingCopyOnWrite, append_elf_load_segment, append_pe_section, bindiff_cascade,
    demangle_msvc_rtti_name, demarcate_library_functions, diff_basic_blocks,
    inject_macho_gndli_section, load_bytes, parse_macho_fat, patch_export_verified, pe_checksum,
    relocate_elf_phdr_table, repack_macho_fat, scan_msvc_rtti, seed_library_demarcations,
    seed_msvc_rtti_into, spp_hash, va_to_file_offset, verify_patch_readback,
};
use object::{Object, ObjectSection};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("gndli-w2-{tag}-{}-{n}", std::process::id()));
        fs::create_dir_all(&p).expect("mkdir");
        Self(p)
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _r = fs::remove_dir_all(&self.0);
    }
}

fn prov(kind: ProvenanceKind, bps: u16, note: &str) -> Provenance {
    Provenance::new(kind, Confidence::new_clamped(bps), 0, note).expect("prov")
}

// ---------------------------------------------------------------------------
// 1. StreamingCopyOnWrite + post-write readback verification
// ---------------------------------------------------------------------------

#[test]
fn streaming_cow_sparse_and_verified_patch_export() {
    let dir = TmpDir::new("cow");
    let src_path = dir.0.join("in.bin");
    let out_path = dir.0.join("out.bin");

    // 256 KiB buffer with non-zero head/tail and 128 KiB all-zero middle hole.
    let mut orig = vec![0u8; 256 * 1024];
    orig[..16].copy_from_slice(b"HEAD_MARKER_0001");
    let tail_off = orig.len() - 16;
    orig[tail_off..].copy_from_slice(b"TAIL_MARKER_9999");
    fs::write(&src_path, &orig).expect("write in");

    // Verify sparse-hole accounting directly via `StreamingCopyOnWrite`.
    let raw_dst = dir.0.join("raw_copy.bin");
    {
        let mut r = Cursor::new(&orig);
        let mut w = File::create(&raw_dst).expect("create");
        let stats = StreamingCopyOnWrite::new()
            .copy(&mut r, &mut w)
            .expect("copy");
        assert_eq!(stats.bytes_copied, orig.len() as u64);
        assert!(stats.sparse_hole_bytes >= 128 * 1024);
        w.set_len(stats.bytes_copied).expect("set_len");
    }
    let mut copied = Vec::new();
    File::open(&raw_dst)
        .expect("open")
        .read_to_end(&mut copied)
        .expect("read");
    assert_eq!(copied, orig);

    // Trailing-zero file copy preserves exact length in `patch_export_verified`.
    let patches = vec![
        PatchOp {
            offset: 4,
            bytes: b"_PATCHED".to_vec(),
        },
        PatchOp {
            // Overlaps offset 8..12 of previous patch (last-writer-wins).
            offset: 8,
            bytes: b"OVER".to_vec(),
        },
        PatchOp {
            offset: 100 * 1024,
            bytes: b"IN_HOLE".to_vec(),
        },
    ];
    let (res, rb) = patch_export_verified(
        &src_path,
        &out_path,
        &patches,
        PatchExportOptions {
            mode: PatchMode::InPlace,
            allow_symlink: false,
        },
    )
    .expect("verified export");
    assert_eq!(rb.file_len, orig.len() as u64);
    assert_eq!(rb.sha256, res.sha256);
    assert_eq!(rb.spans_verified, 3);
    let out_bytes = fs::read(&out_path).expect("read out");
    assert_eq!(rb.blake3, *blake3::hash(&out_bytes).as_bytes());
    assert_eq!(&out_bytes[4..12], b"_PATOVER");
    assert_eq!(&out_bytes[100 * 1024..100 * 1024 + 7], b"IN_HOLE");

    // Direct `verify_patch_readback` passes on untouched output, fails on tamper.
    assert!(verify_patch_readback(&out_path, res.bytes_written, &res.sha256, &patches).is_ok());
    let mut tampered = out_bytes.clone();
    tampered[0] ^= 0xff;
    let bad_path = dir.0.join("bad.bin");
    fs::write(&bad_path, &tampered).expect("write bad");
    assert!(verify_patch_readback(&bad_path, res.bytes_written, &res.sha256, &patches).is_err());
    assert!(verify_patch_readback(&out_path, res.bytes_written - 1, &res.sha256, &[]).is_err());

    // Symlink destination rejected.
    #[cfg(unix)]
    {
        let link = dir.0.join("link.bin");
        std::os::unix::fs::symlink(&out_path, &link).expect("symlink");
        assert!(
            patch_export_verified(
                &src_path,
                &link,
                &patches,
                PatchExportOptions {
                    mode: PatchMode::InPlace,
                    allow_symlink: false,
                },
            )
            .is_err()
        );
    }
}

// ---------------------------------------------------------------------------
// 2. ELF PHT / PT_PHDR relocation, MachOFat, Mach-O __GNDLI, PE append
// ---------------------------------------------------------------------------

fn build_min_elf64_le(with_pt_phdr: bool) -> Vec<u8> {
    let phnum: u16 = if with_pt_phdr { 2 } else { 1 };
    let mut buf = vec![0u8; 0x1000];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&0x40_0200u64.to_le_bytes()); // e_entry
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&phnum.to_le_bytes());

    let mut cur = 64usize;
    if with_pt_phdr {
        buf[cur..cur + 4].copy_from_slice(&6u32.to_le_bytes()); // PT_PHDR
        buf[cur + 4..cur + 8].copy_from_slice(&4u32.to_le_bytes()); // PF_R
        buf[cur + 8..cur + 16].copy_from_slice(&64u64.to_le_bytes());
        buf[cur + 16..cur + 24].copy_from_slice(&0x40_0040u64.to_le_bytes());
        buf[cur + 24..cur + 32].copy_from_slice(&0x40_0040u64.to_le_bytes());
        let sz = u64::from(phnum) * 56;
        buf[cur + 32..cur + 40].copy_from_slice(&sz.to_le_bytes());
        buf[cur + 40..cur + 48].copy_from_slice(&sz.to_le_bytes());
        buf[cur + 48..cur + 56].copy_from_slice(&8u64.to_le_bytes());
        cur += 56;
    }
    // PT_LOAD covering [0, 0x1000) -> 0x40_0000
    buf[cur..cur + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    buf[cur + 4..cur + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[cur + 8..cur + 16].copy_from_slice(&0u64.to_le_bytes());
    buf[cur + 16..cur + 24].copy_from_slice(&0x40_0000u64.to_le_bytes());
    buf[cur + 24..cur + 32].copy_from_slice(&0x40_0000u64.to_le_bytes());
    buf[cur + 32..cur + 40].copy_from_slice(&0x1000u64.to_le_bytes());
    buf[cur + 40..cur + 48].copy_from_slice(&0x1000u64.to_le_bytes());
    buf[cur + 48..cur + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    buf[0x200] = 0xc3;
    buf
}

fn build_min_macho64_le(cputype: u32, extra_pad: usize) -> Vec<u8> {
    // 1 LC_SEGMENT_64 (__TEXT) with 1 section (__text) placed after header + extra_pad.
    let seg_cmd_size = 72 + 80;
    let first_sect_off = 32 + seg_cmd_size + extra_pad;
    let total = first_sect_off.max(0x400) + 0x400;
    let mut buf = vec![0u8; total];
    buf[0..4].copy_from_slice(&0xfeed_facfu32.to_le_bytes()); // MH_MAGIC_64 LE
    buf[4..8].copy_from_slice(&cputype.to_le_bytes());
    buf[8..12].copy_from_slice(&3u32.to_le_bytes()); // cpusubtype
    buf[12..16].copy_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    buf[16..20].copy_from_slice(&1u32.to_le_bytes()); // ncmds
    buf[20..24].copy_from_slice(&(seg_cmd_size as u32).to_le_bytes()); // sizeofcmds
    // LC_SEGMENT_64 at 32
    let b = 32;
    buf[b..b + 4].copy_from_slice(&0x19u32.to_le_bytes());
    buf[b + 4..b + 8].copy_from_slice(&(seg_cmd_size as u32).to_le_bytes());
    buf[b + 8..b + 14].copy_from_slice(b"__TEXT");
    buf[b + 24..b + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    buf[b + 32..b + 40].copy_from_slice(&0x4000u64.to_le_bytes());
    buf[b + 40..b + 48].copy_from_slice(&0u64.to_le_bytes());
    buf[b + 48..b + 56].copy_from_slice(&(total as u64).to_le_bytes());
    buf[b + 56..b + 60].copy_from_slice(&5u32.to_le_bytes());
    buf[b + 60..b + 64].copy_from_slice(&5u32.to_le_bytes());
    buf[b + 64..b + 68].copy_from_slice(&1u32.to_le_bytes()); // nsects
    // section_64 at b + 72
    let sb = b + 72;
    buf[sb..sb + 6].copy_from_slice(b"__text");
    buf[sb + 16..sb + 22].copy_from_slice(b"__TEXT");
    buf[sb + 32..sb + 40]
        .copy_from_slice(&(0x1_0000_0000u64 + first_sect_off as u64).to_le_bytes());
    buf[sb + 40..sb + 48].copy_from_slice(&4u64.to_le_bytes());
    buf[sb + 48..sb + 52].copy_from_slice(&(first_sect_off as u32).to_le_bytes());
    buf[first_sect_off..first_sect_off + 4].copy_from_slice(&[0xc0, 0x03, 0x5f, 0xd6]);
    buf
}

fn build_min_pe64(with_security_dir: bool, tight_header: bool) -> Vec<u8> {
    let lfanew = 0x80usize;
    let opt_size = 240usize;
    let sec_table = lfanew + 24 + opt_size; // 0x188
    let raw_start = if tight_header { sec_table + 40 } else { 0x400 };
    let size_of_headers = if tight_header { raw_start } else { 0x400 };
    let mut buf = vec![0u8; 0x600];
    buf[0..2].copy_from_slice(b"MZ");
    buf[0x3c..0x40].copy_from_slice(&(lfanew as u32).to_le_bytes());
    buf[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
    buf[lfanew + 4..lfanew + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
    buf[lfanew + 6..lfanew + 8].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
    buf[lfanew + 20..lfanew + 22].copy_from_slice(&(opt_size as u16).to_le_bytes());
    buf[lfanew + 22..lfanew + 24].copy_from_slice(&0x0022u16.to_le_bytes()); // executable
    let opt = lfanew + 24;
    buf[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes()); // PE32+
    buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    buf[opt + 24..opt + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes()); // ImageBase
    buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
    buf[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    buf[opt + 60..opt + 64].copy_from_slice(&(size_of_headers as u32).to_le_bytes());
    buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
    if with_security_dir {
        let dd4 = opt + 112 + 32;
        buf[dd4..dd4 + 4].copy_from_slice(&0x500u32.to_le_bytes());
        buf[dd4 + 4..dd4 + 8].copy_from_slice(&0x100u32.to_le_bytes());
    }
    // .text section header
    buf[sec_table..sec_table + 5].copy_from_slice(b".text");
    buf[sec_table + 8..sec_table + 12].copy_from_slice(&0x100u32.to_le_bytes());
    buf[sec_table + 12..sec_table + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[sec_table + 16..sec_table + 20].copy_from_slice(&0x200u32.to_le_bytes());
    buf[sec_table + 20..sec_table + 24].copy_from_slice(&(raw_start as u32).to_le_bytes());
    buf[sec_table + 36..sec_table + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
    buf
}

#[test]
fn container_patch_ext_elf_macho_fat_gndli_and_pe() {
    // ELF64 PHT relocation + append_elf_load_segment.
    let elf = build_min_elf64_le(true);
    let (relocated, rinfo) = relocate_elf_phdr_table(&elf, 2, 0x1000).expect("reloc");
    assert_eq!(rinfo.old_phnum, 2);
    assert_eq!(rinfo.new_phnum, 5);
    assert!(rinfo.updated_pt_phdr);
    assert_eq!(rinfo.extra_slot_file_offsets.len(), 2);
    assert_eq!(rinfo.new_phoff, 0x1000);
    assert!(object::File::parse(&*relocated).is_ok());

    let shell = [0xb8, 0x3c, 0x00, 0x00, 0x00, 0x0f, 0x05];
    let (with_seg, sinfo) = append_elf_load_segment(&elf, &shell, 5, 0x1000).expect("append");
    let pva = sinfo.payload_vaddr.expect("pva");
    let pfo = sinfo.payload_file_offset.expect("pfo");
    assert_eq!(va_to_file_offset(&with_seg, pva).expect("va"), Some(pfo));
    assert_eq!(&with_seg[pfo as usize..pfo as usize + shell.len()], &shell);
    let (db, _rep) = load_bytes(&with_seg, &LoadOptions::new()).expect("load patched elf");
    assert_eq!(
        db.view()
            .read_bytes(Address::new(DEFAULT_RAM_SPACE, pva), shell.len())
            .expect("read"),
        shell
    );
    assert!(relocate_elf_phdr_table(&elf, 0, 0x1000).is_err());

    // Mach-O __GNDLI section injection.
    let arm64 = build_min_macho64_le(0x0100_000c, 0x200);
    let (inj, minfo) =
        inject_macho_gndli_section(&arm64, "__gndli", b"HELLO_MACH", 5, 0).expect("inject");
    assert_eq!(minfo.segment_name, MACH_GNDLI_SEGMENT);
    assert_eq!(minfo.section_name, "__gndli");
    assert_eq!(minfo.vmaddr % 0x4000, 0);
    let parsed_m = object::File::parse(&*inj).expect("parse macho");
    let sect = parsed_m.section_by_name("__gndli").expect("has __gndli");
    assert_eq!(sect.data().expect("data"), b"HELLO_MACH");
    // Duplicate segment rejected.
    assert!(inject_macho_gndli_section(&inj, "__other", b"X", 1, 0).is_err());
    // Insufficient header pad rejected.
    let tight_m = build_min_macho64_le(0x0100_0007, 16);
    assert!(inject_macho_gndli_section(&tight_m, "__gndli", b"X", 1, 0x1000).is_err());

    // Universal MachOFat 32 & 64 repacking.
    let x64 = build_min_macho64_le(0x0100_0007, 0x200);
    let s_arm = MachoFatSlice::from_thin(&arm64, 14).expect("arm slice"); // 16 KiB
    let s_x64 = MachoFatSlice::from_thin(&x64, 12).expect("x64 slice"); // 4 KiB
    for use_fat64 in [false, true] {
        let fat = repack_macho_fat(&[(s_x64, &x64), (s_arm, &arm64)], use_fat64).expect("repack");
        let (is_64, parsed_slices) = parse_macho_fat(&fat).expect("parse fat");
        assert_eq!(is_64, use_fat64);
        assert_eq!(parsed_slices.len(), 2);
        assert_eq!(parsed_slices[0].offset % 4096, 0);
        assert_eq!(parsed_slices[1].offset % 16384, 0);
    }
    // Duplicate CPU rejected; Java .class rejected.
    assert!(repack_macho_fat(&[(s_arm, &arm64), (s_arm, &arm64)], false).is_err());
    let mut java = vec![0u8; 64];
    java[0..8].copy_from_slice(&[0xca, 0xfe, 0xba, 0xbe, 0x00, 0x00, 0x00, 0x3d]);
    assert!(parse_macho_fat(&java).is_err());

    // PE32+ section append + Authenticode strip + checksum update.
    let pe = build_min_pe64(true, false);
    let (pe_out, pinfo) =
        append_pe_section(&pe, ".gndli", b"PE_PAYLOAD_DATA", 0x4000_0040).expect("append pe");
    assert_eq!(pinfo.section_index, 1);
    assert_eq!(pinfo.warnings.len(), 1);
    let cksum_off = 0x80 + 24 + 64;
    let stored = u32::from_le_bytes(pe_out[cksum_off..cksum_off + 4].try_into().expect("4"));
    assert_eq!(stored, pe_checksum(&pe_out, cksum_off));
    let parsed_pe = object::File::parse(&*pe_out).expect("parse pe");
    let pe_sec = parsed_pe.section_by_name(".gndli").expect("has .gndli");
    assert!(pe_sec.data().expect("d").starts_with(b"PE_PAYLOAD_DATA"));
    assert!(parsed_pe.segments().count() >= 1);
    // Tight header rejected.
    let tight_pe = build_min_pe64(false, true);
    assert!(append_pe_section(&tight_pe, ".gndli", b"X", 0x4000_0040).is_err());

    // PE SizeOfImage exceeding last section end must not shrink.
    let mut big_img_pe = build_min_pe64(false, false);
    big_img_pe[0x80 + 24 + 56..0x80 + 24 + 60].copy_from_slice(&0x1_0000u32.to_le_bytes());
    let (_big_out, big_info) =
        append_pe_section(&big_img_pe, ".gndli", b"DATA", 0x4000_0040).expect("big pe");
    assert!(big_info.virtual_address >= 0x1_0000);
    assert!(big_info.new_size_of_image > 0x1_0000);

    // ELF with e_phnum == 0 && e_phentsize == 0 normalizes e_phentsize to 56 and stays valid;
    // ELF with 0 < e_phentsize < 56 is rejected.
    let mut zero_ph = build_min_elf64_le(false);
    zero_ph[32..40].copy_from_slice(&0u64.to_le_bytes()); // e_phoff = 0
    zero_ph[54..56].copy_from_slice(&0u16.to_le_bytes()); // e_phentsize = 0
    zero_ph[56..58].copy_from_slice(&0u16.to_le_bytes()); // e_phnum = 0
    let (norm_elf, norm_info) = relocate_elf_phdr_table(&zero_ph, 1, 0x1000).expect("norm");
    assert_eq!(norm_info.new_phnum, 2);
    assert_eq!(u16::from_le_bytes([norm_elf[54], norm_elf[55]]), 56);
    assert!(object::File::parse(&*norm_elf).is_ok());

    let mut bad_ent = zero_ph.clone();
    bad_ent[54..56].copy_from_slice(&16u16.to_le_bytes());
    assert!(relocate_elf_phdr_table(&bad_ent, 1, 0x1000).is_err());

    // parse_macho_fat rejects duplicate (cputype, cpusubtype) slices.
    let mut dup_fat = repack_macho_fat(&[(s_x64, &x64), (s_arm, &arm64)], false).expect("fat");
    let cpu0 = dup_fat[8..16].to_vec();
    dup_fat[28..36].copy_from_slice(&cpu0);
    assert!(parse_macho_fat(&dup_fat).is_err());

    // Truncated LC_SEGMENT_64 command is rejected by inject_macho_gndli_section.
    let mut bad_m = build_min_macho64_le(0x0100_0007, 0x200);
    bad_m[20..24].copy_from_slice(&32u32.to_le_bytes());
    bad_m[36..40].copy_from_slice(&32u32.to_le_bytes());
    assert!(inject_macho_gndli_section(&bad_m, "__gndli", b"X", 1, 0x1000).is_err());
}

// ---------------------------------------------------------------------------
// 3. MSVC RTTI (64-bit RVA & 32-bit VA) + LIB:* FID demarcation
// ---------------------------------------------------------------------------

#[test]
fn msvc_rtti_and_lib_demarcation_seeders() {
    assert_eq!(
        demangle_msvc_rtti_name(".?AVWidget@ui@@"),
        Some(("ui::Widget".to_string(), MsvcTypeKind::Class))
    );
    assert_eq!(
        demangle_msvc_rtti_name(".?AUPacket@@"),
        Some(("Packet".to_string(), MsvcTypeKind::Struct))
    );
    assert_eq!(
        demangle_msvc_rtti_name(".?AW4Mode@cfg@@"),
        Some(("cfg::Mode".to_string(), MsvcTypeKind::Enum))
    );
    assert!(demangle_msvc_rtti_name("not_msvc").is_none());

    let p_loader = prov(ProvenanceKind::Loader, 8_000, "test");
    let p_user = prov(ProvenanceKind::User, 6_000, "analyst");
    let base: u64 = 0x1_4000_0000;
    let mut rdata = vec![0u8; 0x1000];
    let wr64 = |b: &mut [u8], off: usize, v: u64| b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    let wr32 = |b: &mut [u8], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());

    // TypeDescriptors (RVA 0x2000 + offset): pVFTable=0x140002800, spare=0, name
    wr64(&mut rdata, 0x000, base + 0x2800);
    rdata[0x010..0x010 + 18].copy_from_slice(b".?AVDerived@app@@\0");
    wr64(&mut rdata, 0x040, base + 0x2800);
    rdata[0x050..0x050 + 15].copy_from_slice(b".?AVBase@app@@\0");
    // BaseClassDescriptors (first u32 = pTypeDescriptor RVA)
    wr32(&mut rdata, 0x100, 0x2000); // self
    wr32(&mut rdata, 0x120, 0x2040); // Base
    // BaseClassArray at RVA 0x2140
    wr32(&mut rdata, 0x140, 0x2100);
    wr32(&mut rdata, 0x144, 0x2120);
    // ClassHierarchyDescriptor at RVA 0x2180 (sig=0, attr=0, numBases=2, pArray=0x2140)
    wr32(&mut rdata, 0x180, 0);
    wr32(&mut rdata, 0x184, 0);
    wr32(&mut rdata, 0x188, 2);
    wr32(&mut rdata, 0x18c, 0x2140);
    // 64-bit COL at RVA 0x2200 (sig=1, offset=0, cdOffset=0, pTD=0x2000, pCHD=0x2180, pSelf=0x2200)
    wr32(&mut rdata, 0x200, 1);
    wr32(&mut rdata, 0x20c, 0x2000);
    wr32(&mut rdata, 0x210, 0x2180);
    wr32(&mut rdata, 0x214, 0x2200);
    // vftable at RVA 0x2308 (rtti_ptr at 0x2300, 2 slots pointing to .text)
    wr64(&mut rdata, 0x300, base + 0x2200);
    wr64(&mut rdata, 0x308, base + 0x1000);
    wr64(&mut rdata, 0x310, base + 0x1020);

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut text = vec![0x90u8; 0x200];
    let lib_fn1 = [
        0x48, 0x89, 0xf8, 0xe8, 0x11, 0x22, 0x33, 0x44, 0x48, 0x83, 0xc0, 0x01, 0xc3, 0x90, 0x90,
        0x90,
    ];
    let lib_fn2 = [
        0x31, 0xc0, 0x48, 0x01, 0xf8, 0x48, 0x01, 0xf0, 0x48, 0x01, 0xd0, 0x48, 0x01, 0xc8, 0xc3,
        0x90,
    ];
    let user_fn = [0xb8, 0x99, 0x00, 0x00, 0x00, 0xc3, 0x90, 0x90];
    text[0x00..0x10].copy_from_slice(&lib_fn1); // 0x1000
    text[0x20..0x30].copy_from_slice(&lib_fn2); // 0x1020
    text[0x40..0x48].copy_from_slice(&user_fn); // 0x1040 (breaks region!)
    text[0x50..0x60].copy_from_slice(&lib_fn2); // 0x1050 (separate region)

    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, base + 0x1000, text.len() as u64)
                    .expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                text,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, base + 0x2000, rdata.len() as u64)
                    .expect("r"),
                Perms::READ,
                ".rdata",
                Some(0x200),
                false,
                rdata,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let _f1 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, base + 0x1000),
                "sub_1000",
                Some(16),
                None,
                p_loader.clone(),
            )
            .expect("f1");
        let _f2 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, base + 0x1020),
                "sub_1020",
                Some(16),
                None,
                p_loader.clone(),
            )
            .expect("f2");
        let _f3 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, base + 0x1040),
                "sub_1040",
                Some(8),
                None,
                p_loader.clone(),
            )
            .expect("f3");
        let _f4 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, base + 0x1050),
                "sub_1050",
                Some(16),
                None,
                p_user.clone(),
            )
            .expect("f4");
        // Reloc at +4 masks the rel32 call inside lib_fn1.
        tx.put_relocation(Relocation {
            addr: Address::new(DEFAULT_RAM_SPACE, base + 0x1004),
            size: 4,
            kind: "R_X86_64_PC32".to_string(),
            target_symbol: None,
            target_addr: None,
            addend: 0,
            provenance: p_loader.clone(),
        })
        .expect("rel");
        // User-authored RTTI annotation at col_addr must be preserved.
        tx.put_annotation(Annotation {
            addr: Address::new(DEFAULT_RAM_SPACE, base + 0x2200),
            key: MSVC_RTTI_KEY.to_string(),
            text: "user::Override".to_string(),
            provenance: p_user.clone(),
        })
        .expect("ann");
        let _rev = tx.commit().expect("c");
    }

    let rtti = scan_msvc_rtti(&db.view(), 2, None);
    assert_eq!(rtti.len(), 1);
    assert_eq!(rtti[0].demangled_name, "app::Derived");
    assert_eq!(rtti[0].base_classes, vec!["app::Base".to_string()]);
    assert!(rtti[0].is_64bit);
    assert!(scan_msvc_rtti(&db.view(), 2, Some(base + 0x1000)).is_empty());

    let seeded = seed_msvc_rtti_into(&mut db, 2, Some(base)).expect("seed rtti");
    assert_eq!(seeded, 2); // vtable annotation + vtable symbol (col_addr User annotation kept!)
    assert_eq!(
        seed_msvc_rtti_into(&mut db, 2, Some(base)).expect("idem"),
        0
    );
    assert_eq!(
        db.view()
            .annotation(
                Address::new(DEFAULT_RAM_SPACE, base + 0x2200),
                MSVC_RTTI_KEY
            )
            .expect("kept")
            .text,
        "user::Override"
    );

    // 32-bit absolute VA MSVC RTTI (`signature == 0`).
    let mut db32 = ProgramDb::new(ArchId::X86, Endianness::Little);
    let mut rd32 = vec![0u8; 0x400];
    rd32[0x008..0x008 + 13].copy_from_slice(b".?AVBox32@@\0\0"); // TD at 0x2000 (vfptr=0, spare=0)
    wr32(&mut rd32, 0x040, 0x2000); // BCD
    wr32(&mut rd32, 0x060, 0x2040); // BCA
    wr32(&mut rd32, 0x080, 0);
    wr32(&mut rd32, 0x088, 1);
    wr32(&mut rd32, 0x08c, 0x2060); // CHD at 0x2080
    wr32(&mut rd32, 0x100, 0); // sig=0 (32-bit VA)
    wr32(&mut rd32, 0x10c, 0x2000); // pTD
    wr32(&mut rd32, 0x110, 0x2080); // pCHD
    wr32(&mut rd32, 0x180, 0x2100); // rtti_ptr
    wr32(&mut rd32, 0x184, 0x1000);
    wr32(&mut rd32, 0x188, 0x1010);
    {
        let mut tx = db32.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x40).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                vec![0xc3; 0x40],
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, rd32.len() as u64).expect("r"),
                Perms::READ,
                ".rdata",
                Some(0x40),
                false,
                rd32,
                p_loader.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        for off in [0x1000u64, 0x1010] {
            let _f = tx
                .add_function(
                    Address::new(DEFAULT_RAM_SPACE, off),
                    format!("sub_{off:x}"),
                    Some(8),
                    None,
                    p_loader.clone(),
                )
                .expect("f");
        }
        let _rev = tx.commit().expect("c");
    }
    let r32 = scan_msvc_rtti(&db32.view(), 2, None);
    assert_eq!(r32.len(), 1);
    assert_eq!(r32[0].demangled_name, "Box32");
    assert!(!r32[0].is_64bit);

    // LIB:* demarcation via FID.
    let mut masked_fn1 = lib_fn1;
    masked_fn1[4..8].fill(0);
    let mut fid = FidIndex::new();
    fid.insert(FidEntry {
        name: "my_memcpy".to_string(),
        library: Some("musl-1.2".to_string()),
        arch: Some("x86_64".to_string()),
        sig: FunctionSig::from_bytes(&masked_fn1, &[]),
    });
    fid.insert(FidEntry {
        name: "my_memset".to_string(),
        library: Some("musl-1.2".to_string()),
        arch: Some("x86_64".to_string()),
        sig: FunctionSig::from_bytes(&lib_fn2, &[]),
    });
    let dem = demarcate_library_functions(&db.view(), &fid, &BTreeMap::new(), 8_000);
    assert_eq!(dem.matches.len(), 3);
    assert_eq!(dem.matches[0].label, "LIB:musl-1.2");
    assert_eq!(dem.regions.len(), 2, "unmatched sub_1040 must split region");
    assert_eq!(dem.regions[0].func_ids.len(), 2);
    assert_eq!(dem.regions[1].func_ids.len(), 1);

    let n = seed_library_demarcations(&mut db, &dem, true).expect("seed lib");
    assert!(n >= 5);
    assert_eq!(
        seed_library_demarcations(&mut db, &dem, true).expect("idem"),
        0
    );
    assert_eq!(
        db.view()
            .function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x1000))
            .expect("f1")
            .name,
        "my_memcpy"
    );
    // User-authored placeholder `sub_1050` is NOT overwritten AND gets no duplicate symbol.
    assert_eq!(
        db.view()
            .function_at(Address::new(DEFAULT_RAM_SPACE, base + 0x1050))
            .expect("f4")
            .name,
        "sub_1050"
    );
    assert!(
        db.view()
            .symbols_at(Address::new(DEFAULT_RAM_SPACE, base + 0x1050))
            .is_empty(),
        "User-authored function must not receive an auto-seeded library symbol"
    );
    assert_eq!(
        db.view()
            .annotation(
                Address::new(DEFAULT_RAM_SPACE, base + 0x1000),
                LIB_BOUNDARY_KEY
            )
            .expect("tag")
            .text,
        "LIB:musl-1.2:my_memcpy"
    );
}

// ---------------------------------------------------------------------------
// 4. SPP hashing, 11-stage bindiff_cascade, and diff_basic_blocks
// ---------------------------------------------------------------------------

#[test]
fn spp_hash_expanded_cascade_and_basic_block_diff() {
    let s1 = SppHash::from_tokens(&["INT_ADD", "LOAD", "COPY", "STORE", "INT_XOR"]);
    let s2 = SppHash::from_tokens(&["store", "int_xor", "copy", "int_add", "load"]);
    let s3 = SppHash::from_tokens(&["INT_ADD", "LOAD", "COPY", "STORE", "INT_SUB"]);
    assert_eq!(s1, s2, "SPP must be commutative and case-insensitive");
    assert_ne!(s1, s3);
    assert_ne!(s1.product, 0);
    assert_eq!(spp_hash(&["A", "B"]), spp_hash(&["b", "a"]));
    assert_eq!(
        SppHash::from_tokens(&["INT_ADD", "LOAD"])
            .combine(SppHash::from_tokens(&["COPY", "STORE", "INT_XOR"])),
        s1
    );

    // 11-stage cascade hitting Spp, CalleeNames, and GreedyFallback.
    let p = prov(ProvenanceKind::Loader, 8_000, "test");
    let make = |side_b: bool| {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let mut feats = BTreeMap::new();
        let (f_spp, f_callee, f_greedy);
        {
            let mut tx = db.begin();
            let base = if side_b { 0x2000u64 } else { 0x1000u64 };
            f_spp = tx
                .add_function(
                    Address::new(DEFAULT_RAM_SPACE, base),
                    "sub_spp",
                    Some(24),
                    None,
                    p.clone(),
                )
                .expect("fs");
            f_callee = tx
                .add_function(
                    Address::new(DEFAULT_RAM_SPACE, base + 0x40),
                    "sub_cal",
                    Some(32),
                    None,
                    p.clone(),
                )
                .expect("fc");
            f_greedy = tx
                .add_function(
                    Address::new(DEFAULT_RAM_SPACE, base + 0x80),
                    "sub_grd",
                    Some(48),
                    None,
                    p.clone(),
                )
                .expect("fg");
            let _rev = tx.commit().expect("c");
        }
        feats.insert(
            f_spp,
            FunctionFeatures {
                spp: Some(if side_b { s2 } else { s1 }),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f_callee,
            FunctionFeatures {
                callee_names: BTreeSet::from([
                    "sha256_init".to_string(),
                    "sha256_update".to_string(),
                ]),
                ..FunctionFeatures::default()
            },
        );
        feats.insert(f_greedy, FunctionFeatures::default());
        (db, feats)
    };
    let (da, fa) = make(false);
    let (db, fb) = make(true);
    let rep = bindiff_cascade(
        &CascadeInput {
            view: &da.view(),
            features: &fa,
        },
        &CascadeInput {
            view: &db.view(),
            features: &fb,
        },
        None,
    );
    assert_eq!(rep.matched.len(), 3);
    assert!(rep.stage_counts.contains_key(&CascadeStage::Spp));
    assert!(rep.stage_counts.contains_key(&CascadeStage::CalleeNames));
    assert!(rep.stage_counts.contains_key(&CascadeStage::GreedyFallback));

    // Basic-block diff covering all 6 BlockMatchStages.
    let ram = |o| Address::new(DEFAULT_RAM_SPACE, o);
    let mk_blocks = |side_b: bool| {
        let off = if side_b { 0x100u64 } else { 0u64 };
        vec![
            BasicBlockFeatures {
                id: 1,
                addr: ram(off),
                is_entry: true,
                succs: vec![2],
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 2,
                addr: ram(off + 0x10),
                byte_len: 8,
                bytes_hash: Some([0x11; 32]),
                preds: vec![1],
                succs: vec![3, 5],
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 3,
                addr: ram(off + 0x20),
                mnemonics: if side_b {
                    vec!["add".into(), "xor".into(), "mov".into()]
                } else {
                    vec!["mov".into(), "add".into(), "xor".into()]
                },
                preds: vec![2],
                succs: vec![4],
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 4,
                addr: ram(off + 0x30),
                preds: vec![3],
                succs: vec![6],
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 5,
                addr: ram(off + 0x40),
                string_refs: BTreeSet::from(["err_magic".to_string()]),
                preds: vec![2],
                succs: vec![6],
                ..BasicBlockFeatures::default()
            },
            BasicBlockFeatures {
                id: 6,
                addr: ram(off + 0x50),
                is_exit: true,
                preds: vec![4, 5],
                ..BasicBlockFeatures::default()
            },
            // Separate pair sharing only byte_len & callee (no entry/exit/spp/string/cfg) -> GreedySimilarity.
            BasicBlockFeatures {
                id: 7,
                addr: ram(off + 0x60),
                byte_len: 20,
                callees: BTreeSet::from(["abort".to_string()]),
                ..BasicBlockFeatures::default()
            },
        ]
    };
    let ba = mk_blocks(false);
    let bb = mk_blocks(true);
    let brep1 = diff_basic_blocks(&ba, &bb);
    let brep2 = diff_basic_blocks(&ba, &bb);
    assert_eq!(brep1, brep2);
    assert_eq!(brep1.matched.len(), 7);
    assert!(
        brep1
            .stage_counts
            .contains_key(&BlockMatchStage::ExactBytes)
    );
    assert!(brep1.stage_counts.contains_key(&BlockMatchStage::SppUnique));
    assert!(brep1.stage_counts.contains_key(&BlockMatchStage::EntryExit));
    assert!(
        brep1
            .stage_counts
            .contains_key(&BlockMatchStage::StringConstant)
    );
    assert!(
        brep1
            .stage_counts
            .contains_key(&BlockMatchStage::CfgPropagation)
    );
    assert!(
        brep1
            .stage_counts
            .contains_key(&BlockMatchStage::GreedySimilarity)
    );
}
