//! Integration and adversarial tests for `P1-10` (Go `.gopclntab`, Rust/C++ demangling,
//! C++ vtables, `BsimVector`, `bindiff_cascade`, `StructDriftAnalyzer`) and `P1-12`
//! (`PayloadTransform` chains and UF2/uImage/ESP-IDF/zlib headers).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gndli_core::{
    AddrRange, Address, ArchId, DEFAULT_RAM_SPACE, Endianness, FieldDef, Perms, ProgramDb,
    Provenance, ProvenanceKind, Segment, TypeDef, TypeId,
};
use gndli_loader::{
    BsimVector, CascadeInput, CascadeStage, FidEntry, FidIndex, FunctionFeatures, FunctionSig,
    FunctionSigInput, GOPCLNTAB_MAGIC_118, GOPCLNTAB_MAGIC_120, LoadOptions, MaskRule,
    PayloadTransform, StructDrift, StructDriftAnalyzer, SymbolLang, apply_transform_chain,
    bindiff_cascade, crc32, decode_uf2, demangle_program_symbols, demangle_symbol,
    extract_gopclntab_from_bytes, load_file, parse_esp_idf, parse_gopclntab, parse_uimage,
    scan_vtables, scan_vtables_with_options, seed_gopclntab_into,
};
use sha2::{Digest, Sha256};

fn varied_corpus_root() -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus_varied_out");
    if path.is_dir() { Some(path) } else { None }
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
// 3. P1-10: Go .gopclntab, Rust/C++ demangling, C++ vtables
// ---------------------------------------------------------------------------

#[test]
fn gopclntab_real_corpus_and_fuzz() {
    if let Some(root) = varied_corpus_root() {
        for name in ["v15_go_slices", "v16_go_iface"] {
            let unstripped = root.join(format!("go/default/{name}.elf"));
            let stripped = root.join(format!("go/default/{name}.stripped.elf"));
            if !unstripped.is_file() || !stripped.is_file() {
                continue;
            }
            let (udb, _urep) = load_file(&unstripped, &LoadOptions::new()).expect("load go");
            let expected_main = udb
                .view()
                .function_by_name("main.main")
                .expect("unstripped main.main")
                .entry
                .offset;

            let sbytes = std::fs::read(&stripped).expect("read stripped go");
            let report = extract_gopclntab_from_bytes(&sbytes)
                .expect("parse gopclntab")
                .expect("has gopclntab");
            assert!(report.magic == GOPCLNTAB_MAGIC_118 || report.magic == GOPCLNTAB_MAGIC_120);
            assert!(
                report.functions.len() >= 500,
                "{name} expected >= 500 funcs"
            );
            let main_entry = report
                .functions
                .iter()
                .find(|f| f.name == "main.main")
                .expect("stripped main.main recovered");
            assert_eq!(main_entry.entry_va, expected_main);

            let (mut sdb, _srep) = load_file(&stripped, &LoadOptions::new()).expect("load s");
            let added = seed_gopclntab_into(&mut sdb, &sbytes, DEFAULT_RAM_SPACE, 0).expect("seed");
            assert!(added > 0);
            assert!(sdb.view().function_by_name("main.main").is_some());
        }
    }

    // Synthetic Go 1.18 (0xfffffff0) 32-bit big-endian `.gopclntab`.
    let mut tab = vec![0u8; 128];
    tab[0..4].copy_from_slice(&GOPCLNTAB_MAGIC_118.to_be_bytes());
    tab[6] = 4; // minLC
    tab[7] = 4; // ptrSize
    tab[8..12].copy_from_slice(&1u32.to_be_bytes()); // nfunc
    tab[16..20].copy_from_slice(&0x0040_1000u32.to_be_bytes()); // textStart
    tab[20..24].copy_from_slice(&40u32.to_be_bytes()); // funcnameOff
    tab[36..40].copy_from_slice(&64u32.to_be_bytes()); // pclnOff
    tab[40..50].copy_from_slice(b"main.init\0");
    // ftab[0]: entryOff=0x20, funcOff=16 (relative to pclnOff=64 -> 80)
    tab[64..68].copy_from_slice(&0x20u32.to_be_bytes());
    tab[68..72].copy_from_slice(&16u32.to_be_bytes());
    // sentinel ftab[1]: entryOff=0x60
    tab[72..76].copy_from_slice(&0x60u32.to_be_bytes());
    // _func at 80: entryOff=0x20, nameOff=0
    tab[80..84].copy_from_slice(&0x20u32.to_be_bytes());
    tab[84..88].copy_from_slice(&0u32.to_be_bytes());
    let rep = parse_gopclntab(&tab, None).expect("parse 1.18 BE32");
    assert_eq!(rep.functions.len(), 1);
    assert_eq!(rep.functions[0].name, "main.init");
    assert_eq!(rep.functions[0].entry_va, 0x0040_1020);
    assert_eq!(rep.functions[0].size, Some(0x40));

    // Huge `nfunc` and corrupt inputs rejected with 0 panics / 0 OOM.
    assert!(parse_gopclntab(&[], None).is_err());
    let mut bad = vec![0u8; 72];
    bad[0..4].copy_from_slice(&GOPCLNTAB_MAGIC_120.to_le_bytes());
    bad[6] = 1;
    bad[7] = 8;
    bad[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(parse_gopclntab(&bad, None).is_err());

    let mut seed = 0xface_b00c_1122_3344u64;
    for _ in 0..250 {
        let len = (xorshift64(&mut seed) as usize) % 96;
        let mut buf = vec![0u8; len.max(4)];
        buf[0..4].copy_from_slice(&GOPCLNTAB_MAGIC_120.to_le_bytes());
        for b in &mut buf[4..] {
            *b = (xorshift64(&mut seed) & 0xff) as u8;
        }
        let _r = parse_gopclntab(&buf, Some(0x40_1000));
    }
}

#[test]
fn demangle_and_cpp_vtable_scanner() {
    let rs = demangle_symbol("_ZN4core3fmt5write17h1234567890abcdefE").expect("rust legacy");
    assert_eq!(rs.lang, SymbolLang::Rust);
    assert_eq!(rs.demangled, "core::fmt::write");

    let cpp = demangle_symbol("_ZNK7BinNode4evalEl").expect("cpp itanium");
    assert_eq!(cpp.lang, SymbolLang::Cpp);
    assert!(cpp.demangled.contains("BinNode::eval"));

    assert!(demangle_symbol("main").is_none());
    assert!(demangle_symbol("printf").is_none());

    // Synthetic strictly-RO vtable (64-bit LE).
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let mut ro = vec![0u8; 64];
    ro[8..16].copy_from_slice(&0x2030u64.to_le_bytes()); // RTTI ptr into .rodata
    ro[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
    ro[24..32].copy_from_slice(&0x1040u64.to_le_bytes());
    ro[32..40].copy_from_slice(&0x1080u64.to_le_bytes());
    {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x200).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                vec![0xc3; 0x200],
                prov.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 64).expect("r"),
                Perms::READ,
                ".rodata",
                Some(0x200),
                false,
                ro,
                prov.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        for off in [0x1000u64, 0x1040, 0x1080] {
            let _f = tx
                .add_function(
                    Address::new(DEFAULT_RAM_SPACE, off),
                    format!("fn_{off:x}"),
                    Some(16),
                    None,
                    prov.clone(),
                )
                .expect("fn");
        }
        let _rev = tx.commit().expect("commit");
    }
    let ro_vtables = scan_vtables_with_options(&db.view(), 2, false);
    assert_eq!(ro_vtables.len(), 1);
    assert_eq!(ro_vtables[0].addr.offset, 0x2010);
    assert_eq!(ro_vtables[0].entries.len(), 3);
    assert_eq!(ro_vtables[0].rtti_ptr.expect("rtti").offset, 0x2030);
    assert!(ro_vtables[0].is_readonly);

    // Real corpus C++ vtable binary (`v11_cpp_vtable.elf`), including demangling and PIE rebase.
    if let Some(root) = varied_corpus_root() {
        let cpp_elf = root.join("g++/O0/v11_cpp_vtable.elf");
        if cpp_elf.is_file() {
            let (mut cdb, _rep) = load_file(&cpp_elf, &LoadOptions::new()).expect("load cpp");
            let vtables = scan_vtables(&cdb.view(), 3);
            assert!(
                vtables.len() >= 4,
                "expected >= 4 vtables of len >= 3 in v11_cpp_vtable.elf, got {}",
                vtables.len()
            );
            assert!(vtables.iter().any(|v| v.rtti_ptr.is_some()));

            let n_dem = demangle_program_symbols(&mut cdb).expect("demangle");
            assert!(
                n_dem >= 10,
                "expected >= 10 demangled C++ symbols, got {n_dem}"
            );
            assert!(
                cdb.view()
                    .symbols()
                    .any(|s| s.name.contains("BinNode::eval"))
            );
            // Idempotent on second invocation.
            assert_eq!(demangle_program_symbols(&mut cdb).expect("demangle2"), 0);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. P1-10: BsimVector, bindiff_cascade, StructDriftAnalyzer
// ---------------------------------------------------------------------------

#[test]
fn bsim_vector_bindiff_cascade_and_struct_drift() {
    let v1 = BsimVector::from_features(
        &["push", "mov", "add", "cmp", "jne", "ret"],
        &["malloc", "memcpy"],
        &[0x1337, 0xdead],
        &["invalid header"],
    );
    let v2 = BsimVector::from_features(
        &["push", "mov", "add", "cmp", "jne", "ret"],
        &["malloc", "memcpy"],
        &[0x1337, 0xdead],
        &["invalid header"],
    );
    let v3 = BsimVector::from_features(
        &["xor", "shr", "rol", "or"],
        &["free"],
        &[0x9999],
        &["other"],
    );
    assert_eq!(v1.cosine_bps(&v2), 10_000);
    assert_eq!(v1.cosine_bps(&BsimVector::zero()), 0);
    assert!(v1.cosine_bps(&v3) < 5_000);

    // Build two tiny programs exercising every cascade stage.
    let make_prog = |side_b: bool| -> (ProgramDb, BTreeMap<gndli_core::FuncId, FunctionFeatures>) {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let prov = Provenance::certain(ProvenanceKind::Loader, "test");
        let mut code = vec![0u8; 0x400];
        // f1: exact bytes
        code[0x00..0x08].copy_from_slice(&[0x55, 0x48, 0x89, 0xe5, 0xb8, 0x01, 0x5d, 0xc3]);
        // f2: masked bytes (disp32 differs on side_b)
        code[0x20..0x26].copy_from_slice(if side_b {
            &[0xe8, 0x99, 0x88, 0x77, 0x66, 0xc3]
        } else {
            &[0xe8, 0x11, 0x22, 0x33, 0x44, 0xc3]
        });
        // f3..f8: distinct byte blobs
        for k in 3..=8u8 {
            let off = (k as usize) * 0x20;
            code[off] = if side_b { 0x40 + k } else { 0x10 + k };
            code[off + 1..off + 4].fill(k);
        }
        let mut tx = db.begin();
        tx.add_segment(
            Segment::new(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1000, 0x400).expect("r"),
                Perms::RX,
                ".text",
                Some(0),
                false,
                code,
                prov.clone(),
            )
            .expect("s"),
        )
        .expect("a");
        let add_fn = |tx: &mut gndli_core::ProgramTx<'_>, off: u64, name: &str, sz: u64| {
            tx.add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x1000 + off),
                name,
                Some(sz),
                None,
                prov.clone(),
            )
            .expect("fn")
        };
        let f1 = add_fn(&mut tx, 0x00, "sub_1", 8);
        let f2 = add_fn(&mut tx, 0x20, "sub_2", 6);
        let f3 = add_fn(
            &mut tx,
            0x60,
            if side_b {
                "_ZN3app5parse17h0000000000000002E"
            } else {
                "_ZN3app5parse17h0000000000000001E"
            },
            4,
        );
        let f4 = add_fn(&mut tx, 0x80, "sub_4", 4);
        let f5 = add_fn(&mut tx, 0xa0, "sub_5", 4);
        let f6 = add_fn(&mut tx, 0xc0, "sub_6", 4);
        let f7 = add_fn(&mut tx, 0xe0, "sub_7", 4);
        let f8 = add_fn(&mut tx, 0x100, "sub_8", 4);
        let _rev = tx.commit().expect("commit");

        let mut feats = BTreeMap::new();
        feats.insert(
            f1,
            FunctionFeatures {
                callees: vec![f5],
                ..FunctionFeatures::default()
            },
        );
        feats.insert(
            f2,
            FunctionFeatures {
                mask_rules: vec![MaskRule::zero_bytes("disp32", 1, 4)],
                ..FunctionFeatures::default()
            },
        );
        // f3 matches by demangled name (`app::parse`), ignoring Rust hash suffix.
        let _unused = f3;
        // f4 matches by shared FID entry via identical structural mnemonic/CFG key (distinct bytes).
        feats.insert(
            f4,
            FunctionFeatures {
                sig: Some(FunctionSig::compute(&FunctionSigInput {
                    bytes: if side_b {
                        b"SIDE_B_UNIQUE_123"
                    } else {
                        b"SIDE_A_UNIQUE_123"
                    },
                    mask_rules: &[],
                    mnemonics: &[
                        "push", "mov", "sub", "cmp", "je", "call", "add", "pop", "ret",
                    ],
                    cfg_edge_counts: &[(1, 3), (2, 1)],
                    call_target_count: 1,
                    string_ref_count: 0,
                })),
                ..FunctionFeatures::default()
            },
        );
        // f5 matches via unique callee propagation from f1.
        feats.insert(
            f5,
            FunctionFeatures {
                callers: vec![f1],
                ..FunctionFeatures::default()
            },
        );
        // f6 matches via string Jaccard.
        feats.insert(
            f6,
            FunctionFeatures {
                string_refs: BTreeSet::from(["alpha".to_string(), "beta".to_string()]),
                ..FunctionFeatures::default()
            },
        );
        // f7 matches via constant Jaccard.
        feats.insert(
            f7,
            FunctionFeatures {
                constants: BTreeSet::from([0xdead_beef, 0xcafe_babe]),
                ..FunctionFeatures::default()
            },
        );
        // f8 matches via BSim composite cosine.
        feats.insert(
            f8,
            FunctionFeatures {
                bsim: Some(v1.clone()),
                block_count: 5,
                ..FunctionFeatures::default()
            },
        );
        (db, feats)
    };

    let (da, fa) = make_prog(false);
    let (db, fb) = make_prog(true);
    let mut fid = FidIndex::new();
    fid.insert(FidEntry {
        name: "my_libc_helper".to_string(),
        library: Some("libc".to_string()),
        arch: Some("x86_64".to_string()),
        sig: FunctionSig::compute(&FunctionSigInput {
            bytes: b"REF_LIB_BYTES_000",
            mask_rules: &[],
            mnemonics: &[
                "push", "mov", "sub", "cmp", "je", "call", "add", "pop", "ret",
            ],
            cfg_edge_counts: &[(1, 3), (2, 1)],
            call_target_count: 1,
            string_ref_count: 0,
        }),
    });

    let report = bindiff_cascade(
        &CascadeInput {
            view: &da.view(),
            features: &fa,
        },
        &CascadeInput {
            view: &db.view(),
            features: &fb,
        },
        Some(&fid),
    );
    assert_eq!(report.matched.len(), 8);
    assert!(report.unmatched_a.is_empty());
    assert!(report.unmatched_b.is_empty());
    assert!(report.similarity_bps >= 8_500);
    assert!(report.stage_counts.contains_key(&CascadeStage::ExactHash));
    assert!(report.stage_counts.contains_key(&CascadeStage::MaskedHash));
    assert!(report.stage_counts.contains_key(&CascadeStage::Name));
    assert!(report.stage_counts.contains_key(&CascadeStage::FidMatch));
    assert!(
        report
            .stage_counts
            .contains_key(&CascadeStage::CallGraphPropagation)
    );
    assert!(
        report
            .stage_counts
            .contains_key(&CascadeStage::StringJaccard)
    );
    assert!(
        report
            .stage_counts
            .contains_key(&CascadeStage::ConstantJaccard)
    );
    assert!(
        report
            .stage_counts
            .contains_key(&CascadeStage::BsimComposite)
    );

    // StructDriftAnalyzer cases.
    let u32_ty = TypeId(1);
    let mk_struct = |fields: Vec<(&str, u64)>, size: u64| TypeDef::Struct {
        name: "Packet".to_string(),
        fields: fields
            .into_iter()
            .map(|(n, o)| FieldDef {
                name: n.to_string(),
                offset: o,
                ty: u32_ty,
            })
            .collect(),
        size,
        align: 4,
        is_packed: false,
    };
    let s1 = mk_struct(vec![("a", 0), ("b", 4), ("c", 8)], 12);
    assert_eq!(
        StructDriftAnalyzer::compare(&s1, &s1),
        StructDrift::Invariant
    );
    let s_ext = mk_struct(vec![("a", 0), ("b", 4), ("c", 8), ("d", 12)], 16);
    assert_eq!(
        StructDriftAnalyzer::compare(&s1, &s_ext),
        StructDrift::Extended {
            added_fields: vec!["d".to_string()]
        }
    );
    let s_shift = mk_struct(vec![("a", 0), ("inserted", 4), ("b", 8), ("c", 12)], 16);
    assert_eq!(
        StructDriftAnalyzer::compare(&s1, &s_shift),
        StructDrift::LayoutShifted {
            pivot_offset: 4,
            delta_bytes: 4,
            shifted_fields: vec!["b".to_string(), "c".to_string()]
        }
    );
    let s_bad = mk_struct(vec![("a", 0), ("b", 8), ("c", 20)], 24);
    assert!(matches!(
        StructDriftAnalyzer::compare(&s1, &s_bad),
        StructDrift::Changed { .. }
    ));
}

// ---------------------------------------------------------------------------
// 5. P1-12: PayloadTransform chains & firmware headers
// ---------------------------------------------------------------------------

#[test]
fn payload_transforms_uimage_uf2_espidf_zlib_and_fuzz() {
    let secret = b"FIRMWARE_PAYLOAD_OK_1234";
    // Build zlib -> XOR -> uImage chain.
    let mut padded = b"HDR!".to_vec();
    padded.extend_from_slice(secret);
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&padded).expect("zlib write");
    let deflated = enc.finish().expect("zlib finish");
    let xored: Vec<u8> = deflated
        .iter()
        .enumerate()
        .map(|(i, &b)| b ^ [0x5a, 0xa5][i % 2])
        .collect();

    let mut uimg = vec![0u8; 64];
    uimg[0..4].copy_from_slice(&0x2705_1956u32.to_be_bytes());
    uimg[12..16].copy_from_slice(&(xored.len() as u32).to_be_bytes());
    uimg[16..20].copy_from_slice(&0x8000_0000u32.to_be_bytes());
    uimg[20..24].copy_from_slice(&0x8000_0040u32.to_be_bytes());
    uimg[24..28].copy_from_slice(&crc32(&xored).to_be_bytes());
    uimg[32..36].copy_from_slice(b"test");
    let hcrc = crc32(&uimg);
    uimg[4..8].copy_from_slice(&hcrc.to_be_bytes());
    uimg.extend_from_slice(&xored);

    let (uhdr, _) = parse_uimage(&uimg).expect("parse uimage");
    assert_eq!(uhdr.name, "test");
    assert_eq!(uhdr.entry_point, 0x8000_0040);

    let recovered = apply_transform_chain(
        &uimg,
        &[
            PayloadTransform::UimageStrip,
            PayloadTransform::XorDecode(vec![0x5a, 0xa5]),
            PayloadTransform::ZlibInflate { max_bytes: 4096 },
            PayloadTransform::Slice {
                offset: 4,
                len: secret.len(),
            },
        ],
    )
    .expect("chain");
    assert_eq!(recovered, secret);

    // Zlib bomb rejected cleanly.
    let mut bomb_enc = ZlibEncoder::new(Vec::new(), Compression::best());
    bomb_enc.write_all(&vec![0u8; 512 * 1024]).expect("w");
    let bomb = bomb_enc.finish().expect("f");
    assert!(
        apply_transform_chain(&bomb, &[PayloadTransform::ZlibInflate { max_bytes: 8192 }]).is_err()
    );

    // UF2 decode (2 out-of-order blocks + 1 skipped NOT_MAIN_FLASH block).
    let make_uf2_blk = |flags: u32, addr: u32, data: &[u8]| {
        let mut blk = vec![0u8; 512];
        blk[0..4].copy_from_slice(&0x0a32_4655u32.to_le_bytes());
        blk[4..8].copy_from_slice(&0x9e5d_5157u32.to_le_bytes());
        blk[8..12].copy_from_slice(&flags.to_le_bytes());
        blk[12..16].copy_from_slice(&addr.to_le_bytes());
        blk[16..20].copy_from_slice(&(data.len() as u32).to_le_bytes());
        blk[32..32 + data.len()].copy_from_slice(data);
        blk[508..512].copy_from_slice(&0x0ab1_6f30u32.to_le_bytes());
        blk
    };
    let mut uf2 = Vec::new();
    uf2.extend_from_slice(&make_uf2_blk(0, 0x1000_0004, b"BBBB"));
    uf2.extend_from_slice(&make_uf2_blk(1, 0x9999_0000, b"SKIP"));
    uf2.extend_from_slice(&make_uf2_blk(0, 0x1000_0000, b"AAAA"));
    let (base, uf2_data) = decode_uf2(&uf2).expect("uf2");
    assert_eq!(base, 0x1000_0000);
    assert_eq!(uf2_data, b"AAAABBBB");
    assert_eq!(
        apply_transform_chain(&uf2, &[PayloadTransform::Uf2Decode]).expect("chain uf2"),
        b"AAAABBBB"
    );

    // ESP-IDF image with SHA-256 appended.
    let seg_data = b"ESP32_CODE!";
    let mut esp = vec![0u8; 24];
    esp[0] = 0xe9;
    esp[1] = 1; // 1 segment
    esp[4..8].copy_from_slice(&0x4008_0000u32.to_le_bytes());
    esp[12..14].copy_from_slice(&5u16.to_le_bytes()); // chip_id
    esp[23] = 1; // hash_appended
    esp.extend_from_slice(&0x4008_0000u32.to_le_bytes());
    esp.extend_from_slice(&(seg_data.len() as u32).to_le_bytes());
    esp.extend_from_slice(seg_data);
    while esp.len() % 16 != 15 {
        esp.push(0);
    }
    let xor_ck = seg_data.iter().fold(0xefu8, |acc, &b| acc ^ b);
    esp.push(xor_ck);
    let sha = Sha256::digest(&esp);
    esp.extend_from_slice(&sha);
    let (info, extracted) = parse_esp_idf(&esp).expect("esp-idf");
    assert_eq!(info.chip_id, 5);
    assert!(info.hash_appended);
    assert_eq!(extracted, seg_data);
    // Flip SHA byte -> rejected.
    let mut bad_esp = esp.clone();
    let last = bad_esp.len() - 1;
    bad_esp[last] ^= 0x01;
    assert!(parse_esp_idf(&bad_esp).is_err());

    // Fuzz all container transforms (0 panics).
    let mut seed = 0x55aa_55aa_1122_3344u64;
    for _ in 0..150 {
        let len = (xorshift64(&mut seed) as usize) % 128;
        let buf: Vec<u8> = (0..len)
            .map(|_| (xorshift64(&mut seed) & 0xff) as u8)
            .collect();
        for t in [
            PayloadTransform::Uf2Decode,
            PayloadTransform::UimageStrip,
            PayloadTransform::EspIdfExtract,
            PayloadTransform::IhexDecode,
            PayloadTransform::SrecDecode,
            PayloadTransform::ZlibInflate { max_bytes: 1024 },
        ] {
            let _r = apply_transform_chain(&buf, &[t]);
        }
    }
}

#[test]
fn gopclntab_seed_deduplicates_duplicate_entry_va() {
    let Some(root) = varied_corpus_root() else {
        return;
    };
    let stripped = root.join("go/default/v15_go_slices.stripped.elf");
    if !stripped.is_file() {
        return;
    }
    let mut bytes = std::fs::read(&stripped).expect("read stripped go");
    // Locate `.gopclntab` magic (`f1 ff ff ff`) and copy `ftab[0].entryoff` onto `ftab[1].entryoff`.
    let tab_off = bytes
        .windows(8)
        .position(|w| w == [0xf1, 0xff, 0xff, 0xff, 0x00, 0x00, 0x01, 0x08])
        .expect("gopclntab header");
    let pcln_off =
        u64::from_le_bytes(bytes[tab_off + 64..tab_off + 72].try_into().expect("u64")) as usize;
    let first_entry: [u8; 4] = bytes[tab_off + pcln_off..tab_off + pcln_off + 4]
        .try_into()
        .expect("u32");
    bytes[tab_off + pcln_off + 8..tab_off + pcln_off + 12].copy_from_slice(&first_entry);

    let (mut db, _rep) = load_file(&stripped, &LoadOptions::new()).expect("load");
    let added = seed_gopclntab_into(&mut db, &bytes, DEFAULT_RAM_SPACE, 0).expect("seed");
    assert_eq!(
        added, 1_848,
        "duplicate entry_va must be deduplicated in one pass"
    );
}
