//! Unit & integration tests for synthetic PE/Mach-O/ELF, malformed fuzzing, UPX, raw, FID, and diff.

use std::collections::BTreeMap;

use gndli_core::{
    Address, Annotation, ArchId, DEFAULT_RAM_SPACE, Endianness, FuncId, Perms, ProgramDb,
    ProgramError, Provenance, ProvenanceKind, Segment,
};
use gndli_loader::{
    ARM_TMODE_MASK, ARM_TMODE_THUMB, BinaryFormat, CRATE_NAME, DIRECT_DEPS, DiagnosticKind,
    DiffMatchKind, FidEntry, FidIndex, FidMatchKind, FunctionSig, FunctionSigInput, LAYER,
    LoadOptions, LoadRecipe, LoadRegion, LoaderError, MaskRule, PackerInfo, apply_mask_rules,
    crate_version, detect_format, detect_packer, detect_raw_hints, detect_upx, diff_programs,
    load_bytes, load_from_recipe, load_into, load_raw, shannon_entropy,
};

#[test]
fn smoke_metadata_gndli_loader() {
    assert_eq!(CRATE_NAME, "gndli-loader");
    assert_eq!(LAYER, 0);
    assert!(!crate_version().is_empty());
    assert_eq!(DIRECT_DEPS, &["gndli-core"]);
}

/// Build a minimal valid ELF64 little-endian x86_64 image with a single `PT_LOAD` segment.
fn build_minimal_elf64(
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    payload: &[u8],
) -> Vec<u8> {
    let mut buf = vec![0u8; 64 + 56];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    buf[24..32].copy_from_slice(&p_vaddr.to_le_bytes()); // e_entry
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // PT_LOAD at offset 64
    let ph = &mut buf[64..120];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    ph[4..8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    ph[8..16].copy_from_slice(&p_offset.to_le_bytes());
    ph[16..24].copy_from_slice(&p_vaddr.to_le_bytes());
    ph[24..32].copy_from_slice(&p_vaddr.to_le_bytes());
    ph[32..40].copy_from_slice(&p_filesz.to_le_bytes());
    ph[40..48].copy_from_slice(&p_memsz.to_le_bytes());
    ph[48..56].copy_from_slice(&0x1000u64.to_le_bytes());

    if (p_offset as usize) == buf.len() {
        buf.extend_from_slice(payload);
    }
    buf
}

/// Build a minimal valid PE32+ (x86_64) image with one `.text` section (including a `.bss` tail).
fn build_minimal_pe64() -> Vec<u8> {
    let mut buf = vec![0u8; 0x400];
    // DOS header
    buf[0..2].copy_from_slice(b"MZ");
    buf[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes()); // e_lfanew

    let pe = 0x80;
    buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
    // COFF FileHeader (20 bytes)
    let coff = pe + 4;
    buf[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes()); // IMAGE_FILE_MACHINE_AMD64
    buf[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
    buf[coff + 16..coff + 18].copy_from_slice(&112u16.to_le_bytes()); // SizeOfOptionalHeader (PE32+ with 0 data dirs)
    buf[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // OptionalHeader64 (112 bytes, 0 data directories)
    let opt = coff + 20;
    buf[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes()); // PE32+ magic
    buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    buf[opt + 24..opt + 32].copy_from_slice(&0x0001_4000_0000u64.to_le_bytes()); // ImageBase
    buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    buf[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
    buf[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    buf[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
    buf[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Windows CUI
    buf[opt + 108..opt + 112].copy_from_slice(&0u32.to_le_bytes()); // NumberOfRvaAndSizes = 0

    // SectionHeader `.text` (40 bytes)
    let sec = opt + 112;
    buf[sec..sec + 5].copy_from_slice(b".text");
    buf[sec + 8..sec + 12].copy_from_slice(&0x0400u32.to_le_bytes()); // VirtualSize (0x400 > 0x200 -> bss tail)
    buf[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
    buf[sec + 16..sec + 20].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfRawData
    buf[sec + 20..sec + 24].copy_from_slice(&0x0200u32.to_le_bytes()); // PointerToRawData
    buf[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // MEM_READ | MEM_EXECUTE | CNT_CODE

    // Code bytes at file offset 0x200: `xor eax, eax; ret`
    buf[0x200..0x203].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    buf
}

/// Build a minimal valid Mach-O 64 (AArch64 LE) binary with `__PAGEZERO`, `__TEXT`, and `LC_MAIN`.
fn build_minimal_macho64() -> Vec<u8> {
    let hdr_len = 32usize;
    let seg_cmd_len = 72usize;
    let main_cmd_len = 24usize;
    let sizeofcmds = seg_cmd_len * 2 + main_cmd_len;
    let mut buf = vec![0u8; 0x200];

    // mach_header_64
    buf[0..4].copy_from_slice(&0xfeed_facfu32.to_le_bytes()); // MH_MAGIC_64
    buf[4..8].copy_from_slice(&0x0100_000cu32.to_le_bytes()); // CPU_TYPE_ARM64
    buf[8..12].copy_from_slice(&0u32.to_le_bytes()); // CPU_SUBTYPE_ARM64_ALL
    buf[12..16].copy_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    buf[16..20].copy_from_slice(&3u32.to_le_bytes()); // ncmds = 3
    buf[20..24].copy_from_slice(&(sizeofcmds as u32).to_le_bytes()); // sizeofcmds
    buf[24..28].copy_from_slice(&0x0020_0000u32.to_le_bytes()); // MH_PIE

    // LC_SEGMENT_64 __PAGEZERO (72 bytes)
    let pz = hdr_len;
    buf[pz..pz + 4].copy_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    buf[pz + 4..pz + 8].copy_from_slice(&(seg_cmd_len as u32).to_le_bytes());
    buf[pz + 8..pz + 18].copy_from_slice(b"__PAGEZERO");
    buf[pz + 24..pz + 32].copy_from_slice(&0u64.to_le_bytes()); // vmaddr
    buf[pz + 32..pz + 40].copy_from_slice(&0x1_0000_0000u64.to_le_bytes()); // vmsize
    // fileoff=0, filesize=0, maxprot=0, initprot=0

    // LC_SEGMENT_64 __TEXT (72 bytes)
    let tx = pz + seg_cmd_len;
    buf[tx..tx + 4].copy_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    buf[tx + 4..tx + 8].copy_from_slice(&(seg_cmd_len as u32).to_le_bytes());
    buf[tx + 8..tx + 14].copy_from_slice(b"__TEXT");
    buf[tx + 24..tx + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes()); // vmaddr
    buf[tx + 32..tx + 40].copy_from_slice(&0x1000u64.to_le_bytes()); // vmsize
    buf[tx + 40..tx + 48].copy_from_slice(&0u64.to_le_bytes()); // fileoff
    buf[tx + 48..tx + 56].copy_from_slice(&0x200u64.to_le_bytes()); // filesize
    buf[tx + 56..tx + 60].copy_from_slice(&5u32.to_le_bytes()); // maxprot = R | X
    buf[tx + 60..tx + 64].copy_from_slice(&5u32.to_le_bytes()); // initprot = R | X

    // LC_MAIN (24 bytes)
    let mc = tx + seg_cmd_len;
    buf[mc..mc + 4].copy_from_slice(&0x8000_0028u32.to_le_bytes()); // LC_MAIN
    buf[mc + 4..mc + 8].copy_from_slice(&(main_cmd_len as u32).to_le_bytes());
    buf[mc + 8..mc + 16].copy_from_slice(&0x180u64.to_le_bytes()); // entryoff

    // AArch64 `ret` at offset 0x180
    buf[0x180..0x184].copy_from_slice(&0xd65f_03c0u32.to_le_bytes());
    buf
}

#[test]
fn synthetic_pe64_and_rebase() {
    let pe = build_minimal_pe64();
    assert_eq!(detect_format(&pe), BinaryFormat::Pe);

    let (db, report) = load_bytes(&pe, &LoadOptions::new()).expect("PE64 must load");
    assert_eq!(report.format, BinaryFormat::Pe);
    assert_eq!(report.arch, ArchId::X86_64);
    assert_eq!(report.endian, Endianness::Little);
    assert_eq!(report.segment_count, 1);
    let entry = report.entry_points[0];
    assert_eq!(entry.offset, 0x0001_4000_1000);

    let view = db.view();
    assert_eq!(view.permissions_at(entry), Some(Perms::RX));
    assert_eq!(
        view.read_bytes(entry, 3).expect("read code"),
        &[0x31, 0xc0, 0xc3]
    );
    // Zero-filled tail past `SizeOfRawData` (0x200).
    let tail = Address::new(DEFAULT_RAM_SPACE, 0x0001_4000_1300);
    assert_eq!(view.read_bytes(tail, 16).expect("bss tail"), vec![0u8; 16]);

    // Rebase PE image.
    let (rdb, rrep) =
        load_bytes(&pe, &LoadOptions::new().with_base_addr(0x4000_0000)).expect("rebased PE64");
    assert_eq!(rrep.entry_points[0].offset, 0x4000_1000);
    assert_eq!(
        rdb.view()
            .read_bytes(rrep.entry_points[0], 3)
            .expect("rebased code"),
        &[0x31, 0xc0, 0xc3]
    );
}

#[test]
fn synthetic_macho64_and_rebase() {
    let macho = build_minimal_macho64();
    assert_eq!(detect_format(&macho), BinaryFormat::MachO);

    let (db, report) = load_bytes(&macho, &LoadOptions::new()).expect("Mach-O 64 must load");
    assert_eq!(report.format, BinaryFormat::MachO);
    assert_eq!(report.arch, ArchId::Aarch64);
    assert_eq!(report.segment_count, 1, "__PAGEZERO should be skipped");
    assert!(
        report
            .diagnostics
            .iter()
            .any(|d| d.kind == DiagnosticKind::SegmentNote && d.message.contains("__PAGEZERO"))
    );
    let entry = report.entry_points[0];
    assert_eq!(entry.offset, 0x1_0000_0180);
    assert_eq!(db.view().permissions_at(entry), Some(Perms::RX));
    assert_eq!(db.view().read_u32(entry).expect("read ret"), 0xd65f_03c0);
    // `__PAGEZERO` is not mapped.
    assert!(matches!(
        db.view().read_u8(Address::new(DEFAULT_RAM_SPACE, 0)),
        Err(ProgramError::Unmapped(_))
    ));

    // Rebase Mach-O.
    let (_rdb, rrep) = load_bytes(&macho, &LoadOptions::new().with_base_addr(0x2000_0000))
        .expect("rebased Mach-O");
    assert_eq!(rrep.entry_points[0].offset, 0x2000_0180);
}

#[test]
fn malformed_and_truncated_inputs_never_panic() {
    let opts = LoadOptions::new();
    assert!(matches!(
        load_bytes(&[], &opts),
        Err(LoaderError::EmptyInput)
    ));
    assert_eq!(detect_format(&[]), BinaryFormat::Unknown);
    assert!(matches!(
        load_bytes(&[0u8; 64], &opts),
        Err(LoaderError::UnsupportedFormat { .. })
    ));
    assert!(matches!(
        load_bytes(&[0xffu8; 64], &opts),
        Err(LoaderError::UnsupportedFormat { .. })
    ));

    // Truncated ELF, PE, and Mach-O at every offset 0..=128.
    let elf = build_minimal_elf64(120, 0x40_0000, 4, 4, &[0x90, 0x90, 0x90, 0xc3]);
    let pe = build_minimal_pe64();
    let macho = build_minimal_macho64();
    for sample in [&elf, &pe, &macho] {
        let cap = sample.len().min(128);
        for len in 0..=cap {
            let slice = &sample[..len];
            let _fmt = detect_format(slice);
            let _upx = detect_upx(slice, &[]);
            if len < sample.len() {
                assert!(
                    load_bytes(slice, &opts).is_err(),
                    "truncated slice len {len} should fail"
                );
            }
        }
    }

    // p_filesz > p_memsz
    let bad_sz = build_minimal_elf64(120, 0x40_0000, 16, 8, &[]);
    assert!(matches!(
        load_bytes(&bad_sz, &opts),
        Err(LoaderError::MalformedSegment { .. })
    ));

    // p_vaddr + p_memsz overflow
    let bad_ovf = build_minimal_elf64(120, u64::MAX - 4, 0, 16, &[]);
    assert!(matches!(
        load_bytes(&bad_ovf, &opts),
        Err(LoaderError::AddressOverflow { .. })
    ));

    // p_offset past EOF
    let bad_eof = build_minimal_elf64(0x9000, 0x40_0000, 16, 16, &[]);
    assert!(matches!(
        load_bytes(&bad_eof, &opts),
        Err(LoaderError::TruncatedSegment { .. })
    ));

    // Huge sparse p_memsz (1 PiB) with p_filesz = 0 must NOT OOM!
    let huge_bss = build_minimal_elf64(0, 0x1000, 0, 1u64 << 50, &[]);
    let (hdb, hrep) = load_bytes(&huge_bss, &opts).expect("sparse huge .bss loads without OOM");
    assert_eq!(hrep.segment_count, 1);
    assert_eq!(
        hdb.view()
            .read_u8(Address::new(DEFAULT_RAM_SPACE, 0x1000 + (1u64 << 40)))
            .expect("sparse zero"),
        0
    );

    // Overlapping PT_LOAD segments
    let mut ov = vec![0u8; 64 + 56 * 2];
    ov[0..64].copy_from_slice(&elf[0..64]);
    ov[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum = 2
    ov[64..64 + 56].copy_from_slice(&elf[64..120]);
    ov[64 + 56..64 + 112].copy_from_slice(&elf[64..120]);
    // Set filesz=0, memsz=0x100 for both so neither is truncated, second overlaps at +0x80.
    for ph_off in [64, 120] {
        ov[ph_off + 8..ph_off + 16].copy_from_slice(&0u64.to_le_bytes());
        ov[ph_off + 32..ph_off + 40].copy_from_slice(&0u64.to_le_bytes());
        ov[ph_off + 40..ph_off + 48].copy_from_slice(&0x100u64.to_le_bytes());
    }
    ov[120 + 16..120 + 24].copy_from_slice(&0x40_0080u64.to_le_bytes());
    assert!(matches!(
        load_bytes(&ov, &opts),
        Err(LoaderError::OverlappingSegment { .. })
    ));

    // Bogus e_machine
    let mut bad_mach = elf.clone();
    bad_mach[18..20].copy_from_slice(&0xdeadu16.to_le_bytes());
    assert!(matches!(
        load_bytes(&bad_mach, &opts),
        Err(LoaderError::UnsupportedArch { .. })
    ));

    // e_phnum = 0xFFFF with no sections (PN_XNUM without section 0)
    let mut bad_phnum = elf.clone();
    bad_phnum[56..58].copy_from_slice(&0xffffu16.to_le_bytes());
    let _res = load_bytes(&bad_phnum, &opts);

    // Crafted UPX! magic with truncated p_info at every tail length 0..=32
    for tail_len in 0..=32 {
        let mut upx = b"UPX!".to_vec();
        upx.resize(4 + tail_len, 0x0d);
        let _info = detect_upx(&upx, &[]);
    }

    // Deterministic xorshift64 fuzz sweep across container magic prefixes.
    let prefixes: [&[u8]; 5] = [b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"UPX!", b""];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..500usize {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let len = (seed as usize) % 256;
        let prefix = prefixes[i % prefixes.len()];
        let mut data = prefix.to_vec();
        for _ in 0..len {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            data.push((seed & 0xff) as u8);
        }
        let _r = load_bytes(&data, &opts);
        let _h = detect_raw_hints(&data);
    }
}

#[test]
fn upx_and_entropy_detection() {
    assert_eq!(shannon_entropy(&[]), 0.0);
    assert_eq!(shannon_entropy(&[0x42u8; 512]), 0.0);
    assert_eq!(detect_packer(&[0x42u8; 512], &[]), PackerInfo::None);

    // Synthetic UPX PackHeader (24+ bytes)
    let mut pack = vec![0u8; 64];
    let off = 16;
    pack[off..off + 4].copy_from_slice(b"UPX!");
    pack[off + 4] = 13; // version
    pack[off + 5] = 12; // format
    pack[off + 6] = 8; // method (NRV2E)
    pack[off + 7] = 9; // level
    pack[off + 16..off + 20].copy_from_slice(&4096u32.to_le_bytes()); // u_len
    pack[off + 20..off + 24].copy_from_slice(&2048u32.to_le_bytes()); // c_len
    assert_eq!(
        detect_upx(&pack, &[]),
        Some(PackerInfo::Upx {
            version_hint: Some(13),
            method_hint: Some(8),
            header_offset: off as u64,
        })
    );

    // Section-only UPX detection
    assert_eq!(
        detect_upx(&[0u8; 64], &["UPX0", "UPX1"]),
        Some(PackerInfo::Upx {
            version_hint: None,
            method_hint: None,
            header_offset: 0,
        })
    );

    // High-entropy pseudo-random payload
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut noisy = Vec::with_capacity(4096);
    for _ in 0..4096 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        noisy.push((rng & 0xff) as u8);
    }
    let ent = shannon_entropy(&noisy);
    assert!(ent > 7.5, "expected high entropy, got {ent}");
    assert!(matches!(
        detect_packer(&noisy, &[]),
        PackerInfo::HighEntropy { .. }
    ));

    let (_db, rep) = load_raw(
        &noisy,
        0x1000,
        ArchId::X86_64,
        Endianness::Little,
        Perms::RX,
        &[0x1000],
    )
    .expect("load_raw noisy");
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.kind == DiagnosticKind::PackerDetected)
    );
}

#[test]
fn raw_cortex_m_hints_and_recipe() {
    let mut fw = vec![0u8; 256];
    let vectors: [u32; 16] = [
        0x2002_0000, // Initial MSP in SRAM
        0x0800_0101, // Reset_Handler (Thumb)
        0x0800_0121, // NMI
        0x0800_0131, // HardFault
        0x0800_0141, // MemManage
        0x0800_0151, // BusFault
        0x0800_0161, // UsageFault
        0,
        0,
        0,
        0,
        0x0800_0171, // SVCall
        0x0800_0181, // DebugMon
        0,
        0x0800_0191, // PendSV
        0x0800_01a1, // SysTick
    ];
    for (i, w) in vectors.iter().enumerate() {
        fw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }

    let hints = detect_raw_hints(&fw);
    assert!(!hints.is_empty(), "expected Cortex-M hint");
    let top = &hints[0];
    assert_eq!(top.arch, ArchId::Thumb);
    assert_eq!(top.endian, Endianness::Little);
    assert_eq!(top.base_addr, Some(0x0800_0000));
    assert_eq!(top.entry_point, Some(0x0800_0100));
    assert!(top.confidence.bps() <= 8_000 && top.confidence.bps() >= 5_000);

    // Load with multi-region recipe (Flash RX + SRAM RW zero-filled) + serde roundtrip.
    let recipe = LoadRecipe {
        label: Some("cortex-m".to_string()),
        format: Some(BinaryFormat::Raw),
        options: LoadOptions::new()
            .with_arch(ArchId::Thumb)
            .with_endian(Endianness::Little)
            .with_entry_point(0x0800_0101),
        regions: vec![
            LoadRegion {
                name: "FLASH".to_string(),
                file_offset: 0,
                file_len: fw.len() as u64,
                vaddr: 0x0800_0000,
                mem_len: 0x1000,
                perms: Perms::RX,
                zero_fill: true,
                space: DEFAULT_RAM_SPACE,
            },
            LoadRegion {
                name: "SRAM".to_string(),
                file_offset: 0,
                file_len: 0,
                vaddr: 0x2000_0000,
                mem_len: 0x2_0000,
                perms: Perms::RW,
                zero_fill: true,
                space: DEFAULT_RAM_SPACE,
            },
        ],
        symbols: vec![("Reset_Handler".to_string(), 0x0800_0101, true)],
        hooks: Vec::new(),
    };
    let json = serde_json::to_string(&recipe).expect("serialize recipe");
    let decoded: LoadRecipe = serde_json::from_str(&json).expect("deserialize recipe");
    assert_eq!(recipe, decoded);

    let (db, rep) = load_from_recipe(&fw, &decoded).expect("load recipe");
    assert_eq!(rep.segment_count, 2);
    assert_eq!(rep.entry_points[0].offset, 0x0800_0100);
    let view = db.view();
    assert_eq!(
        view.read_u32(Address::new(DEFAULT_RAM_SPACE, 0x0800_0000))
            .expect("read MSP"),
        0x2002_0000
    );
    assert_eq!(
        view.read_u32(Address::new(DEFAULT_RAM_SPACE, 0x2001_0000))
            .expect("read SRAM"),
        0
    );
    assert!(
        view.context_paints_at(Address::new(DEFAULT_RAM_SPACE, 0x0800_0100))
            .iter()
            .any(|p| p.mask == ARM_TMODE_MASK && p.value == ARM_TMODE_THUMB)
    );
}

#[test]
fn fid_index_masking_matching_and_serde() {
    let rules = vec![
        MaskRule::zero_bytes("call_disp32", 1, 4),
        MaskRule::keep_bits("imm_hi", 6, 1, 0xf0),
    ];
    let bytes_a = [
        0xe8, 0x11, 0x22, 0x33, 0x44, 0x83, 0xc1, 0x01, 0x48, 0x89, 0xe5, 0x5d, 0xc3, 0x90, 0x90,
        0x90,
    ];
    let bytes_b = [
        0xe8, 0xaa, 0xbb, 0xcc, 0xdd, 0x83, 0xc7, 0x01, 0x48, 0x89, 0xe5, 0x5d, 0xc3, 0x90, 0x90,
        0x90,
    ];
    assert_eq!(
        apply_mask_rules(&bytes_a, &rules),
        apply_mask_rules(&bytes_b, &rules)
    );

    let mnems = ["call", "add", "mov", "pop", "ret"];
    let edges = [(1u16, 2u32), (2u16, 1u32)];
    let sig_a = FunctionSig::compute(&FunctionSigInput {
        bytes: &bytes_a,
        mask_rules: &rules,
        mnemonics: &mnems,
        cfg_edge_counts: &edges,
        call_target_count: 1,
        string_ref_count: 0,
    });
    let sig_b = FunctionSig::compute(&FunctionSigInput {
        bytes: &bytes_b,
        mask_rules: &rules,
        mnemonics: &mnems,
        cfg_edge_counts: &edges,
        call_target_count: 1,
        string_ref_count: 0,
    });
    assert_eq!(sig_a.exact_bytes_hash, sig_b.exact_bytes_hash);

    // Different bytes, identical structural signature.
    let sig_struct = FunctionSig::compute(&FunctionSigInput {
        bytes: &[0x90; 16],
        mask_rules: &[],
        mnemonics: &mnems,
        cfg_edge_counts: &edges,
        call_target_count: 1,
        string_ref_count: 0,
    });

    let mut idx = FidIndex::new();
    let entry = FidEntry {
        name: "my_helper".to_string(),
        library: Some("libdemo".to_string()),
        arch: Some("x86_64".to_string()),
        sig: sig_a,
    };
    idx.insert(entry.clone());
    idx.insert(entry); // duplicate ignored
    assert_eq!(idx.len(), 1);

    let json = serde_json::to_string(&idx).expect("serialize FidIndex");
    let roundtrip: FidIndex = serde_json::from_str(&json).expect("deserialize FidIndex");
    assert_eq!(idx, roundtrip);

    let exact_hits = roundtrip.lookup(&sig_b);
    assert_eq!(exact_hits.len(), 1);
    assert_eq!(exact_hits[0].kind, FidMatchKind::Exact);
    assert_eq!(exact_hits[0].entry.name, "my_helper");

    let struct_hits = roundtrip.lookup(&sig_struct);
    assert_eq!(struct_hits.len(), 1);
    assert_eq!(struct_hits[0].kind, FidMatchKind::Structural);
    assert!(struct_hits[0].confidence.bps() < exact_hits[0].confidence.bps());
}

#[test]
fn diff_programs_covers_all_four_passes() {
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let make_db = |funcs: &[(&str, u64, u64)]| -> (ProgramDb, Vec<FuncId>) {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let mut tx = db.begin();
        let seg = Segment::zero_filled(
            gndli_core::AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x1000).expect("range"),
            Perms::RX,
            ".text",
            prov.clone(),
        )
        .expect("seg");
        tx.add_segment(seg).expect("add seg");
        let mut ids = Vec::new();
        for &(name, off, sz) in funcs {
            let id = tx
                .add_function(
                    Address::new(DEFAULT_RAM_SPACE, off),
                    name,
                    Some(sz),
                    None,
                    prov.clone(),
                )
                .expect("add func");
            ids.push(id);
        }
        let _rev = tx.commit().expect("commit");
        (db, ids)
    };

    let (db_a, ids_a) = make_db(&[
        ("sub_1000", 0x1000, 16), // ExactBytes
        ("named_fn", 0x1100, 32), // ExactName
        ("sub_1200", 0x1200, 24), // FidStructural
        ("sub_1300", 0x1300, 48), // CfgSimilarity
        ("only_a", 0x1400, 200),  // unmatched
    ]);
    let (db_b, ids_b) = make_db(&[
        ("sub_2000", 0x1000, 16),
        ("named_fn", 0x1100, 40),
        ("sub_2200", 0x1200, 24),
        ("sub_2300", 0x1300, 50),
        ("only_b", 0x1500, 12),
    ]);

    let mut sigs_a = BTreeMap::new();
    let mut sigs_b = BTreeMap::new();

    let exact = FunctionSig::from_bytes(&[0x55, 0x48, 0x89, 0xe5, 0xc3, 0x90, 0x90, 0x90], &[]);
    sigs_a.insert(ids_a[0], exact.clone());
    sigs_b.insert(ids_b[0], exact);

    let st_a = FunctionSig::compute(&FunctionSigInput {
        bytes: &[0x01; 24],
        mask_rules: &[],
        mnemonics: &["push", "mov", "add", "ret"],
        cfg_edge_counts: &[(1, 3)],
        call_target_count: 2,
        string_ref_count: 1,
    });
    let st_b = FunctionSig::compute(&FunctionSigInput {
        bytes: &[0x02; 24],
        mask_rules: &[],
        mnemonics: &["push", "mov", "add", "ret"],
        cfg_edge_counts: &[(1, 3)],
        call_target_count: 2,
        string_ref_count: 1,
    });
    sigs_a.insert(ids_a[2], st_a);
    sigs_b.insert(ids_b[2], st_b);

    let cfg_a = FunctionSig::compute(&FunctionSigInput {
        bytes: &[0x03; 48],
        mask_rules: &[],
        mnemonics: &["push", "mov", "sub", "call", "ret"],
        cfg_edge_counts: &[(1, 4), (3, 1)],
        call_target_count: 4,
        string_ref_count: 2,
    });
    let cfg_b = FunctionSig::compute(&FunctionSigInput {
        bytes: &[0x04; 50],
        mask_rules: &[],
        mnemonics: &["push", "lea", "sub", "call", "ret"],
        cfg_edge_counts: &[(1, 4), (3, 1)],
        call_target_count: 4,
        string_ref_count: 2,
    });
    sigs_a.insert(ids_a[3], cfg_a);
    sigs_b.insert(ids_b[3], cfg_b);

    let diff = diff_programs(&db_a.view(), &db_b.view(), &sigs_a, &sigs_b);
    let kind_of = |fa: FuncId, fb: FuncId| {
        diff.matched
            .iter()
            .find(|m| m.func_a == fa && m.func_b == fb)
            .map(|m| m.kind)
    };
    assert_eq!(kind_of(ids_a[0], ids_b[0]), Some(DiffMatchKind::ExactBytes));
    assert_eq!(kind_of(ids_a[1], ids_b[1]), Some(DiffMatchKind::ExactName));
    assert_eq!(
        kind_of(ids_a[2], ids_b[2]),
        Some(DiffMatchKind::FidStructural)
    );
    assert_eq!(
        kind_of(ids_a[3], ids_b[3]),
        Some(DiffMatchKind::CfgSimilarity)
    );
    assert_eq!(diff.unmatched_a, vec![ids_a[4]]);
    assert_eq!(diff.unmatched_b, vec![ids_b[4]]);
    assert!(diff.similarity_bps > 5_000 && diff.similarity_bps < 10_000);
}

/// Build an ELF64 with no `PT_LOAD` and a single named section plus `.shstrtab`.
fn build_elf64_with_section(
    e_type: u16,
    sec_name: &[u8],
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_size: u64,
) -> Vec<u8> {
    let mut shstrtab = vec![0u8];
    let name_off = shstrtab.len() as u32;
    shstrtab.extend_from_slice(sec_name);
    shstrtab.push(0);
    let shstr_off = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    let shstr_file_off = 64u64;
    let shoff = (shstr_file_off + shstrtab.len() as u64 + 7) & !7;
    let mut buf = vec![0u8; shoff as usize + 64 * 3];

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1;
    buf[16..18].copy_from_slice(&e_type.to_le_bytes());
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[40..48].copy_from_slice(&shoff.to_le_bytes());
    buf[52..54].copy_from_slice(&64u16.to_le_bytes());
    buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    buf[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum
    buf[62..64].copy_from_slice(&2u16.to_le_bytes()); // e_shstrndx

    buf[shstr_file_off as usize..shstr_file_off as usize + shstrtab.len()]
        .copy_from_slice(&shstrtab);

    // Section 1: caller section
    let s1 = shoff as usize + 64;
    buf[s1..s1 + 4].copy_from_slice(&name_off.to_le_bytes());
    buf[s1 + 4..s1 + 8].copy_from_slice(&sh_type.to_le_bytes());
    buf[s1 + 8..s1 + 16].copy_from_slice(&sh_flags.to_le_bytes());
    buf[s1 + 16..s1 + 24].copy_from_slice(&sh_addr.to_le_bytes());
    buf[s1 + 24..s1 + 32].copy_from_slice(&shstr_file_off.to_le_bytes());
    buf[s1 + 32..s1 + 40].copy_from_slice(&sh_size.to_le_bytes());

    // Section 2: .shstrtab
    let s2 = shoff as usize + 128;
    buf[s2..s2 + 4].copy_from_slice(&shstr_off.to_le_bytes());
    buf[s2 + 4..s2 + 8].copy_from_slice(&3u32.to_le_bytes()); // SHT_STRTAB
    buf[s2 + 24..s2 + 32].copy_from_slice(&shstr_file_off.to_le_bytes());
    buf[s2 + 32..s2 + 40].copy_from_slice(&(shstrtab.len() as u64).to_le_bytes());
    buf
}

fn build_minimal_elf32(e_machine: u16, p_vaddr: u32, p_memsz: u32) -> Vec<u8> {
    let mut buf = vec![0u8; 52 + 32];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 1; // ELFCLASS32
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1;
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[28..32].copy_from_slice(&52u32.to_le_bytes()); // e_phoff
    buf[40..42].copy_from_slice(&52u16.to_le_bytes());
    buf[42..44].copy_from_slice(&32u16.to_le_bytes()); // e_phentsize
    buf[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    let ph = &mut buf[52..84];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    ph[8..12].copy_from_slice(&p_vaddr.to_le_bytes());
    ph[12..16].copy_from_slice(&p_vaddr.to_le_bytes());
    ph[20..24].copy_from_slice(&p_memsz.to_le_bytes());
    ph[24..28].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf
}

#[test]
fn adversarial_regressions_overflows_diag_flood_upx_space_elf32() {
    let opts = LoadOptions::new();

    // 1. ET_REL zero-base fallback alignment overflow (`u64::MAX - 0x1500` + 0x1000 + 0xfff).
    let et_rel_ovf = build_elf64_with_section(1, b".bss", 8, 3, 0, u64::MAX - 0x1500);
    assert!(matches!(
        load_bytes(&et_rel_ovf, &opts),
        Err(LoaderError::AddressOverflow { .. })
    ));

    // 2. Non-alloc `.init_array` starting near `u64::MAX` must not panic on slot iteration.
    let init_ovf = build_elf64_with_section(2, b".init_array", 14, 0, u64::MAX - 4, 16);
    let (_db, rep_ovf) = load_bytes(&init_ovf, &opts).expect("init_array overflow degrades safely");
    assert!(rep_ovf.diagnostics.len() <= 16);

    // 3. Huge unmapped `.init_array` (4 MiB) must not flood diagnostics.
    let init_flood = build_elf64_with_section(2, b".init_array", 14, 0, 0x1_0000, 4 * 1024 * 1024);
    let (_db, rep_flood) =
        load_bytes(&init_flood, &opts).expect("huge unmapped init_array degrades safely");
    let ctor_notes = rep_flood
        .diagnostics
        .iter()
        .filter(|d| d.kind == DiagnosticKind::ConstructorNote)
        .count();
    assert!(
        ctor_notes <= 2,
        "expected <= 2 ConstructorNotes, got {ctor_notes}"
    );

    // 4. Literal `UPX!` embedded in the middle of arbitrary bytes must not trigger false positive.
    let mut mid_upx = vec![0x41u8; 4096];
    mid_upx[2048..2052].copy_from_slice(b"UPX!");
    assert_eq!(detect_upx(&mid_upx, &[]), None);
    // `UPX!` at offset 0 or within trailing 64 bytes still matches.
    let mut tail_upx = vec![0x41u8; 256];
    tail_upx[240..244].copy_from_slice(b"UPX!");
    assert!(matches!(
        detect_upx(&tail_upx, &[]),
        Some(PackerInfo::Upx { .. })
    ));

    // 5. `prepare_db_space` must not fail with `InUse` when `DEFAULT_RAM_SPACE` holds an annotation.
    let mut db64 = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let mut tx = db64.begin();
    tx.put_annotation(Annotation {
        addr: Address::new(DEFAULT_RAM_SPACE, 0),
        key: "k".to_string(),
        text: "v".to_string(),
        provenance: Provenance::certain(ProvenanceKind::User, "note"),
    })
    .expect("put annotation");
    let _rev = tx.commit().expect("commit annotation");
    let elf32_ok = build_minimal_elf32(40, 0x8000, 0x100); // EM_ARM
    load_into(&mut db64, &elf32_ok, &opts).expect("32-bit ELF loads into annotated 64-bit db");

    // 6. ELF32 pure-BSS (`p_filesz == 0`) `p_vaddr + p_memsz` wrapping past `2^32` clamps cleanly
    //    to `1u64 << 32` with a warning, while file-backed (`p_filesz > 0`) wrapping is rejected.
    let elf32_bss_wrap = build_minimal_elf32(40, 0xffff_f000, 0x2000);
    let (wdb, wrep) =
        load_bytes(&elf32_bss_wrap, &opts).expect("ELF32 pure-BSS wrap clamps to 2^32");
    let wview = wdb.view();
    let wseg = wview
        .segment_at(Address::new(DEFAULT_RAM_SPACE, 0xffff_f000))
        .expect("clamped ELF32 BSS segment");
    assert_eq!(wseg.range.end, 1u64 << 32);
    assert!(wrep.diagnostics.iter().any(|d| {
        d.kind == DiagnosticKind::SegmentNote && d.message.contains("wraps past 2^32")
    }));

    let mut elf32_file_wrap = build_minimal_elf32(40, 0xffff_f000, 0x2000);
    elf32_file_wrap[52 + 16..52 + 20].copy_from_slice(&4u32.to_le_bytes()); // p_filesz = 4
    assert!(matches!(
        load_bytes(&elf32_file_wrap, &opts),
        Err(LoaderError::AddressOverflow { .. })
    ));
}
