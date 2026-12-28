//! Tests for optional `polyglot` runtime inspection & seeding engines (`--features polyglot`).

#![cfg(feature = "polyglot")]

use std::io::{Cursor, Write as _};

use ed25519_dalek::{Signer as _, SigningKey};
use gndli_core::{ArchId, Endianness, ProgramDb};
use gndli_loader::{
    APK_SIG_ALGO_ED25519, APK_SIG_BLOCK_MAGIC, APK_SIG_ID_V2, APK_SIG_ID_V3, AndroidApkEngine,
    AndroidArscEngine, AndroidAxmlEngine, AndroidDexEngine, ApkSigScheme, ApkSigStatus,
    DartSnapshotKind, ElectronAsarEngine, FlutterDartAotEngine, HermesHbcEngine, PythonPycEngine,
    RuntimeEngine, RuntimeKind, UnityIl2CppEngine, WasmEngine, dalvik_opcode_meta, detect_runtime,
    inspect_runtime, parse_apk, parse_apk_v4_idsig, parse_arsc, parse_asar, parse_axml,
    parse_dart_aot, parse_dex, parse_hermes_hbc, parse_il2cpp, parse_python_pyc, parse_wasm,
    verify_apk_ed25519_signature,
};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

fn build_res_string_pool_utf8(strings: &[&str]) -> Vec<u8> {
    let mut data = Vec::new();
    let mut offs = Vec::new();
    for s in strings {
        offs.push(data.len() as u32);
        let b = s.as_bytes();
        data.push(s.chars().count() as u8);
        data.push(b.len() as u8);
        data.extend_from_slice(b);
        data.push(0);
    }
    while data.len() & 3 != 0 {
        data.push(0);
    }
    let hdr_sz = 28usize;
    let strings_start = hdr_sz + strings.len() * 4;
    let total = strings_start + data.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x0001u16.to_le_bytes()); // RES_STRING_POOL_TYPE
    out.extend_from_slice(&(hdr_sz as u16).to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(strings.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // styleCount
    out.extend_from_slice(&(1u32 << 8).to_le_bytes()); // UTF8_FLAG
    out.extend_from_slice(&(strings_start as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // stylesStart
    for o in offs {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&data);
    out
}

fn push_lp(dst: &mut Vec<u8>, data: &[u8]) {
    dst.extend_from_slice(&(data.len() as u32).to_le_bytes());
    dst.extend_from_slice(data);
}

fn build_zip_with_sig_block(entries: &[(&str, &[u8])], sig_pairs: &[(u32, &[u8])]) -> Vec<u8> {
    let mut raw = Vec::new();
    {
        let mut zw = ZipWriter::new(Cursor::new(&mut raw));
        let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        for (name, data) in entries {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(data).unwrap();
        }
        zw.finish().unwrap();
    }
    if sig_pairs.is_empty() {
        return raw;
    }
    let eocd = raw
        .windows(4)
        .rposition(|w| w == b"PK\x05\x06")
        .expect("eocd");
    let cd_off = u32::from_le_bytes(raw[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
    let mut pairs_buf = Vec::new();
    for (id, val) in sig_pairs {
        pairs_buf.extend_from_slice(&((4 + val.len()) as u64).to_le_bytes());
        pairs_buf.extend_from_slice(&id.to_le_bytes());
        pairs_buf.extend_from_slice(val);
    }
    let size_of_block = (pairs_buf.len() + 24) as u64;
    let mut block = Vec::new();
    block.extend_from_slice(&size_of_block.to_le_bytes());
    block.extend_from_slice(&pairs_buf);
    block.extend_from_slice(&size_of_block.to_le_bytes());
    block.extend_from_slice(APK_SIG_BLOCK_MAGIC);

    let mut out = Vec::with_capacity(raw.len() + block.len());
    out.extend_from_slice(&raw[..cd_off]);
    out.extend_from_slice(&block);
    out.extend_from_slice(&raw[cd_off..]);
    let new_eocd = eocd + block.len();
    let new_cd_off = (cd_off + block.len()) as u32;
    out[new_eocd + 16..new_eocd + 20].copy_from_slice(&new_cd_off.to_le_bytes());
    out
}

#[test]
fn android_axml_arsc_dex_and_apk_with_ed25519_and_honest_unverified() {
    // AXML
    let pool = build_res_string_pool_utf8(&["manifest", "application"]);
    let mut elem = Vec::new();
    elem.extend_from_slice(&0x0102u16.to_le_bytes());
    elem.extend_from_slice(&16u16.to_le_bytes());
    elem.extend_from_slice(&24u32.to_le_bytes());
    elem.extend_from_slice(&1u32.to_le_bytes()); // line
    elem.extend_from_slice(&u32::MAX.to_le_bytes()); // comment
    elem.extend_from_slice(&u32::MAX.to_le_bytes()); // ns
    elem.extend_from_slice(&0u32.to_le_bytes()); // name = "manifest"
    let mut axml = Vec::new();
    let axml_sz = (8 + pool.len() + elem.len()) as u32;
    axml.extend_from_slice(&0x0003u16.to_le_bytes());
    axml.extend_from_slice(&8u16.to_le_bytes());
    axml.extend_from_slice(&axml_sz.to_le_bytes());
    axml.extend_from_slice(&pool);
    axml.extend_from_slice(&elem);
    assert!(AndroidAxmlEngine.detect(&axml));
    let ai = parse_axml(&axml).expect("axml");
    assert_eq!(ai.elements, vec!["manifest"]);
    assert!(parse_axml(&axml[..10]).is_err());

    // ARSC
    let mut pkg = vec![0u8; 268];
    pkg[0..2].copy_from_slice(&0x0200u16.to_le_bytes());
    pkg[2..4].copy_from_slice(&268u16.to_le_bytes());
    pkg[4..8].copy_from_slice(&268u32.to_le_bytes());
    pkg[8..12].copy_from_slice(&0x7fu32.to_le_bytes());
    for (i, u) in "com.demo".encode_utf16().enumerate() {
        pkg[12 + i * 2..14 + i * 2].copy_from_slice(&u.to_le_bytes());
    }
    let mut arsc = Vec::new();
    let arsc_sz = (12 + pool.len() + pkg.len()) as u32;
    arsc.extend_from_slice(&0x0002u16.to_le_bytes());
    arsc.extend_from_slice(&12u16.to_le_bytes());
    arsc.extend_from_slice(&arsc_sz.to_le_bytes());
    arsc.extend_from_slice(&1u32.to_le_bytes());
    arsc.extend_from_slice(&pool);
    arsc.extend_from_slice(&pkg);
    assert!(AndroidArscEngine.detect(&arsc));
    let ri = parse_arsc(&arsc).expect("arsc");
    assert_eq!(ri.packages[0].name, "com.demo");
    assert_eq!(ri.packages[0].id, 0x7f);

    // DEX 035
    let mut dex = vec![0u8; 0x70];
    dex[0..8].copy_from_slice(b"dex\n035\0");
    dex[36..40].copy_from_slice(&0x70u32.to_le_bytes());
    dex[40..44].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    let str_ids_off = dex.len();
    dex.resize(str_ids_off + 12, 0);
    let type_ids_off = dex.len();
    dex.extend_from_slice(&0u32.to_le_bytes()); // type 0 -> string 0
    let proto_ids_off = dex.len();
    dex.extend_from_slice(&1u32.to_le_bytes()); // shorty -> string 1
    dex.extend_from_slice(&0u32.to_le_bytes()); // ret type
    dex.extend_from_slice(&0u32.to_le_bytes()); // params_off
    let meth_ids_off = dex.len();
    dex.extend_from_slice(&0u16.to_le_bytes()); // class 0
    dex.extend_from_slice(&0u16.to_le_bytes()); // proto 0
    dex.extend_from_slice(&2u32.to_le_bytes()); // name -> string 2
    let cls_defs_off = dex.len();
    dex.resize(cls_defs_off + 32, 0);
    dex[cls_defs_off..cls_defs_off + 4].copy_from_slice(&0u32.to_le_bytes());
    dex[cls_defs_off + 8..cls_defs_off + 12].copy_from_slice(&u32::MAX.to_le_bytes());
    dex[cls_defs_off + 16..cls_defs_off + 20].copy_from_slice(&u32::MAX.to_le_bytes());
    for (i, s) in ["Lcom/demo/Main;", "V", "run"].iter().enumerate() {
        let doff = dex.len() as u32;
        dex[str_ids_off + i * 4..str_ids_off + i * 4 + 4].copy_from_slice(&doff.to_le_bytes());
        dex.push(s.len() as u8);
        dex.extend_from_slice(s.as_bytes());
        dex.push(0);
    }
    let fsz = dex.len() as u32;
    dex[32..36].copy_from_slice(&fsz.to_le_bytes());
    dex[56..60].copy_from_slice(&3u32.to_le_bytes());
    dex[60..64].copy_from_slice(&(str_ids_off as u32).to_le_bytes());
    dex[64..68].copy_from_slice(&1u32.to_le_bytes());
    dex[68..72].copy_from_slice(&(type_ids_off as u32).to_le_bytes());
    dex[72..76].copy_from_slice(&1u32.to_le_bytes());
    dex[76..80].copy_from_slice(&(proto_ids_off as u32).to_le_bytes());
    dex[88..92].copy_from_slice(&1u32.to_le_bytes());
    dex[92..96].copy_from_slice(&(meth_ids_off as u32).to_le_bytes());
    dex[96..100].copy_from_slice(&1u32.to_le_bytes());
    dex[100..104].copy_from_slice(&(cls_defs_off as u32).to_le_bytes());
    assert_eq!(detect_runtime(&dex), Some(RuntimeKind::AndroidDex));
    let di = parse_dex(&dex).expect("dex");
    assert_eq!(di.classes[0].descriptor, "Lcom/demo/Main;");
    assert_eq!(di.methods[0].name, "run");
    assert_eq!(dalvik_opcode_meta(0x71).mnemonic, "invoke-static");
    assert!(dalvik_opcode_meta(0x71).is_control_flow);
    assert!(AndroidDexEngine.inspect(&dex[..40]).is_err());

    // DEX 041 (header_size == 0x78)
    let mut dex41 = vec![0u8; 0x78];
    dex41[0..8].copy_from_slice(b"dex\n041\0");
    dex41[32..36].copy_from_slice(&0x78u32.to_le_bytes());
    dex41[36..40].copy_from_slice(&0x78u32.to_le_bytes());
    dex41[40..44].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    let d41 = parse_dex(&dex41).expect("dex 041");
    assert_eq!(d41.header.header_size, 0x78);

    // ResStringPool aliasing OOM bomb rejected (> MAX_POLYGLOT_STRING_BYTES)
    let big_str = "A".repeat(1024);
    let mut bomb_pool = Vec::new();
    let bomb_n = 40_000u32; // 40k * 1024 = 40 MiB > 32 MiB
    let b_start = 28 + bomb_n * 4;
    let mut b_data = vec![0x84u8, 0x00, 0x84, 0x00]; // utf16=1024, byte_len=1024
    b_data.extend_from_slice(big_str.as_bytes());
    b_data.push(0);
    while b_data.len() & 3 != 0 {
        b_data.push(0);
    }
    let b_total = b_start + b_data.len() as u32;
    bomb_pool.extend_from_slice(&0x0001u16.to_le_bytes());
    bomb_pool.extend_from_slice(&28u16.to_le_bytes());
    bomb_pool.extend_from_slice(&b_total.to_le_bytes());
    bomb_pool.extend_from_slice(&bomb_n.to_le_bytes());
    bomb_pool.extend_from_slice(&0u32.to_le_bytes());
    bomb_pool.extend_from_slice(&(1u32 << 8).to_le_bytes());
    bomb_pool.extend_from_slice(&b_start.to_le_bytes());
    bomb_pool.extend_from_slice(&0u32.to_le_bytes());
    bomb_pool.resize(b_start as usize, 0);
    bomb_pool.extend_from_slice(&b_data);
    let mut bomb_axml = Vec::new();
    let ba_sz = (8 + bomb_pool.len()) as u32;
    bomb_axml.extend_from_slice(&0x0003u16.to_le_bytes());
    bomb_axml.extend_from_slice(&8u16.to_le_bytes());
    bomb_axml.extend_from_slice(&ba_sz.to_le_bytes());
    bomb_axml.extend_from_slice(&bomb_pool);
    assert!(parse_axml(&bomb_axml).is_err());

    // APK with v1 JAR + valid Ed25519 v2 + RSA v2 (unverified!) + traversal entry.
    let sk = SigningKey::from_bytes(&[7u8; 32]);
    let vk = sk.verifying_key();
    let signed_data = b"gondeli-apk-signed-data";
    let sig = sk.sign(signed_data);
    assert_eq!(
        verify_apk_ed25519_signature(signed_data, vk.as_bytes(), &sig.to_bytes()),
        ApkSigStatus::VerifiedEd25519
    );
    let mut bad_sig = sig.to_bytes();
    bad_sig[0] ^= 1;
    assert!(matches!(
        verify_apk_ed25519_signature(signed_data, vk.as_bytes(), &bad_sig),
        ApkSigStatus::InvalidEd25519(_)
    ));

    let make_signer = |sig_list: &[(u32, &[u8])],
                       pk_b: &[u8],
                       v3_sdk: Option<(u32, u32)>,
                       extra_sig: &[u8]|
     -> Vec<u8> {
        let mut sigs = Vec::new();
        for &(algo, sig_b) in sig_list {
            let mut sig_rec = Vec::new();
            sig_rec.extend_from_slice(&algo.to_le_bytes());
            push_lp(&mut sig_rec, sig_b);
            push_lp(&mut sigs, &sig_rec);
        }
        sigs.extend_from_slice(extra_sig);
        let mut signer = Vec::new();
        push_lp(&mut signer, signed_data);
        if let Some((min_s, max_s)) = v3_sdk {
            signer.extend_from_slice(&min_s.to_le_bytes());
            signer.extend_from_slice(&max_s.to_le_bytes());
        }
        push_lp(&mut signer, &sigs);
        push_lp(&mut signer, pk_b);
        signer
    };
    let wrap_signers = |list: &[&[u8]]| -> Vec<u8> {
        let mut signers = Vec::new();
        for s in list {
            push_lp(&mut signers, s);
        }
        let mut val = Vec::new();
        push_lp(&mut val, &signers);
        val
    };
    let v2_ed = wrap_signers(&[&make_signer(
        &[(APK_SIG_ALGO_ED25519, &sig.to_bytes())],
        vk.as_bytes(),
        None,
        &[],
    )]);
    let v2_dsa = wrap_signers(&[&make_signer(
        &[(0x0301, &[0xaa; 32])],
        &[0xbb; 32],
        None,
        &[],
    )]);
    let v3_ed = wrap_signers(&[&make_signer(
        &[(APK_SIG_ALGO_ED25519, &sig.to_bytes())],
        vk.as_bytes(),
        Some((28, 34)),
        &[],
    )]);
    let v2_mixed = wrap_signers(&[&make_signer(
        &[
            (APK_SIG_ALGO_ED25519, &sig.to_bytes()),
            (0x0101, &[0xcc; 8]),
        ],
        vk.as_bytes(),
        None,
        &[],
    )]);
    let v2_trunc = wrap_signers(&[&make_signer(
        &[(APK_SIG_ALGO_ED25519, &sig.to_bytes())],
        vk.as_bytes(),
        None,
        &[0x09],
    )]);
    let v2_two_bad = wrap_signers(&[
        &make_signer(
            &[(APK_SIG_ALGO_ED25519, &sig.to_bytes())],
            vk.as_bytes(),
            None,
            &[],
        ),
        &make_signer(
            &[(APK_SIG_ALGO_ED25519, &bad_sig)],
            vk.as_bytes(),
            None,
            &[],
        ),
    ]);
    let apk = build_zip_with_sig_block(
        &[
            ("AndroidManifest.xml", &axml),
            ("classes.dex", &dex),
            ("lib/arm64-v8a/libfoo.so", b"elf"),
            ("META-INF/CERT.RSA", b"rsa"),
        ],
        &[
            (APK_SIG_ID_V2, &v2_ed),
            (APK_SIG_ID_V2, &v2_dsa),
            (APK_SIG_ID_V3, &v3_ed),
            (APK_SIG_ID_V2, &v2_mixed),
            (APK_SIG_ID_V2, &v2_trunc),
            (APK_SIG_ID_V2, &v2_two_bad),
        ],
    );
    assert!(AndroidApkEngine.detect(&apk));
    let apki = parse_apk(&apk).expect("apk");
    assert!(apki.has_manifest);
    assert_eq!(apki.dex_files, vec!["classes.dex"]);
    assert_eq!(apki.native_libs, vec!["lib/arm64-v8a/libfoo.so"]);
    assert_eq!(apki.signatures.len(), 7);
    assert_eq!(apki.signatures[0].scheme, ApkSigScheme::V1Jar);
    assert_eq!(
        apki.signatures[0].status,
        ApkSigStatus::StructuralOnlyUnverifiedCrypto
    );
    assert_eq!(apki.signatures[1].status, ApkSigStatus::VerifiedEd25519);
    assert_eq!(
        apki.signatures[2].status,
        ApkSigStatus::StructuralOnlyUnverifiedCrypto
    ); // 0x0301 DSA
    assert_eq!(apki.signatures[3].scheme, ApkSigScheme::V3);
    assert_eq!(apki.signatures[3].status, ApkSigStatus::VerifiedEd25519);
    assert_eq!(
        apki.signatures[4].status,
        ApkSigStatus::StructuralOnlyUnverifiedCrypto
    ); // mixed
    assert_eq!(
        apki.signatures[5].status,
        ApkSigStatus::StructuralOnlyUnverifiedCrypto
    ); // truncated
    assert!(matches!(
        apki.signatures[6].status,
        ApkSigStatus::InvalidEd25519(_)
    )); // 2nd bad signer

    // v4 idsig
    let mut idsig = Vec::new();
    idsig.extend_from_slice(&2u32.to_le_bytes());
    idsig.extend_from_slice(&2u32.to_le_bytes());
    idsig.extend_from_slice(&[1, 2]);
    idsig.extend_from_slice(&1u32.to_le_bytes());
    idsig.push(9);
    let v4 = parse_apk_v4_idsig(&idsig).expect("v4");
    assert_eq!(v4.status, ApkSigStatus::StructuralOnlyUnverifiedCrypto);
    assert!(parse_apk_v4_idsig(&[1, 0, 0, 0]).is_err());
}

#[test]
fn wasm_module_parse_and_seed() {
    // Minimal valid Wasm module: 1 type () -> (), 1 import env.log, 1 defined func exporting "main".
    let wasm: Vec<u8> = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + v1
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type: () -> ()
        0x02, 0x0b, 0x01, 0x03, b'e', b'n', b'v', 0x03, b'l', b'o', b'g', 0x00,
        0x00, // import
        0x03, 0x02, 0x01, 0x00, // func 1: type 0
        0x05, 0x03, 0x01, 0x00, 0x01, // memory: min 1
        0x07, 0x08, 0x01, 0x04, b'm', b'a', b'i', b'n', 0x00, 0x01, // export "main" func 1
        0x0a, 0x04, 0x01, 0x02, 0x00, 0x0b, // code: nop/end
    ];
    assert_eq!(detect_runtime(&wasm), Some(RuntimeKind::Wasm));
    let wi = parse_wasm(&wasm).expect("wasm");
    assert_eq!(wi.version, 1);
    assert_eq!(wi.imports.len(), 1);
    assert_eq!(wi.functions.len(), 1);
    assert_eq!(wi.functions[0].name.as_deref(), Some("main"));
    assert_eq!(wi.memories[0].initial, 1);

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let r1 = WasmEngine.seed_into(&mut db, &wasm).expect("seed");
    assert_eq!(r1.symbols_added, 2); // env::log import + main export
    let r2 = WasmEngine
        .seed_into(&mut db, &wasm)
        .expect("idempotent seed");
    assert_eq!(r2.symbols_added, 0);
    assert_eq!(r2.skipped_existing, 2);
    assert!(parse_wasm(&wasm[..6]).is_err());
    // WebAssembly component header rejected (not a core module).
    assert!(parse_wasm(&[0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00]).is_err());
}

#[test]
fn polyglot_runtimes_hermes_dart_il2cpp_asar_and_pyc() {
    // Hermes .hbc
    let mut hbc = vec![0u8; 160];
    hbc[0..8].copy_from_slice(&0xc61f_bc03_c103_191fu64.to_le_bytes());
    hbc[8..12].copy_from_slice(&94u32.to_le_bytes());
    hbc[32..36].copy_from_slice(&160u32.to_le_bytes());
    hbc[40..44].copy_from_slice(&12u32.to_le_bytes());
    assert!(HermesHbcEngine.detect(&hbc));
    assert_eq!(parse_hermes_hbc(&hbc).expect("hbc").function_count, 12);
    assert!(parse_hermes_hbc(&hbc[..64]).is_err());

    // Dart AOT snapshot (LE wire bytes [0xf5, 0xf5, 0xdc, 0xdc])
    let mut dart = Vec::new();
    dart.extend_from_slice(&0xdcdc_f5f5u32.to_le_bytes());
    dart.extend_from_slice(&100u64.to_le_bytes());
    dart.extend_from_slice(&3u64.to_le_bytes()); // FullAot
    dart.extend_from_slice(&[b'a'; 32]);
    dart.extend_from_slice(b"product no-dwarf_stack_traces_mode\0");
    assert_eq!(&dart[..4], &[0xf5, 0xf5, 0xdc, 0xdc]);
    assert!(FlutterDartAotEngine.detect(&dart));
    let di = parse_dart_aot(&dart).expect("dart");
    assert_eq!(di.kind, DartSnapshotKind::FullAot);
    assert_eq!(di.version_hash.len(), 32);
    // Big-endian Dart snapshot header reads BE size/kind.
    let mut dart_be = Vec::new();
    dart_be.extend_from_slice(&0xdcdc_f5f5u32.to_be_bytes());
    dart_be.extend_from_slice(&200u64.to_be_bytes());
    dart_be.extend_from_slice(&3u64.to_be_bytes());
    dart_be.extend_from_slice(&[b'b'; 32]);
    dart_be.extend_from_slice(b"product\0");
    let di_be = parse_dart_aot(&dart_be).expect("dart be");
    assert_eq!(di_be.size, 200);
    assert_eq!(di_be.kind, DartSnapshotKind::FullAot);

    // Unity IL2CPP global-metadata.dat
    let mut il = vec![0u8; 200];
    il[0..4].copy_from_slice(&0xfab1_1bafu32.to_le_bytes());
    il[4..8].copy_from_slice(&29u32.to_le_bytes());
    let str_bytes = b"Player\0Update\0";
    il[24..28].copy_from_slice(&168u32.to_le_bytes());
    il[28..32].copy_from_slice(&(str_bytes.len() as u32).to_le_bytes());
    il[168..168 + str_bytes.len()].copy_from_slice(str_bytes);
    assert!(UnityIl2CppEngine.detect(&il));
    assert_eq!(
        parse_il2cpp(&il).expect("il2cpp").strings,
        vec!["Player", "Update"]
    );

    // Electron asar (valid + traversal rejection)
    let make_asar = |json: &str, payload: &[u8]| -> Vec<u8> {
        let jb = json.as_bytes();
        let pad = (4 - (jb.len() & 3)) & 3;
        let inner = (4 + jb.len() + pad) as u32;
        let outer = inner + 4;
        let mut out = Vec::new();
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&outer.to_le_bytes());
        out.extend_from_slice(&inner.to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(jb);
        out.resize(out.len() + pad, 0);
        out.extend_from_slice(payload);
        out
    };
    let asar = make_asar(
        r#"{"files":{"app":{"files":{"index.js":{"offset":"0","size":4}}}}}"#,
        b"test",
    );
    assert!(ElectronAsarEngine.detect(&asar));
    assert_eq!(
        parse_asar(&asar).expect("asar").entries[0].path,
        "app/index.js"
    );
    let bad_asar = make_asar(
        r#"{"files":{"..":{"files":{"evil":{"offset":"0","size":1}}}}}"#,
        b"x",
    );
    assert!(parse_asar(&bad_asar).is_err());

    // Python 3.11 .pyc (magic 3495)
    let mut pyc = Vec::new();
    pyc.extend_from_slice(&3495u16.to_le_bytes());
    pyc.extend_from_slice(b"\r\n");
    pyc.extend_from_slice(&0u32.to_le_bytes()); // bit_field
    pyc.extend_from_slice(&0u64.to_le_bytes()); // mtime + size
    pyc.push(b'c'); // TYPE_CODE
    for v in [1u32, 0, 0, 2, 0] {
        pyc.extend_from_slice(&v.to_le_bytes());
    }
    pyc.push(b's');
    pyc.extend_from_slice(&2u32.to_le_bytes());
    pyc.extend_from_slice(&[0x53, 0x00]); // code
    pyc.extend_from_slice(&[b')', 0]); // consts
    pyc.extend_from_slice(&[b')', 1, b'z', 3, b'f', b'o', b'o']); // names = ("foo",)
    pyc.extend_from_slice(&[b')', 0]); // localsplusnames
    pyc.extend_from_slice(&[b's', 0, 0, 0, 0]); // localspluskinds
    pyc.extend_from_slice(&[b'z', 4, b'a', b'.', b'p', b'y']); // filename
    pyc.extend_from_slice(&[b'z', 8]);
    pyc.extend_from_slice(b"<module>"); // name
    pyc.extend_from_slice(&[b'z', 8]);
    pyc.extend_from_slice(b"<module>"); // qualname
    pyc.extend_from_slice(&1u32.to_le_bytes()); // firstlineno
    pyc.extend_from_slice(&[b's', 0, 0, 0, 0]); // linetable
    pyc.extend_from_slice(&[b's', 0, 0, 0, 0]); // exceptiontable
    assert!(PythonPycEngine.detect(&pyc));
    let pi = parse_python_pyc(&pyc).expect("pyc");
    assert_eq!(pi.filename, "a.py");
    assert_eq!(pi.names, vec!["foo"]);
    assert_eq!(pi.code_len, 2);

    // Python 3.7 magic (3394 < 3400) rejected; marshal v4 FLAG_REF + b'r' + b'l' + b'{' + b'I' works.
    let mut pyc37 = pyc.clone();
    pyc37[0..2].copy_from_slice(&3394u16.to_le_bytes());
    assert!(!PythonPycEngine.detect(&pyc37));
    assert!(parse_python_pyc(&pyc37).is_err());

    let mut pyc_v4 = vec![0u8; 16];
    pyc_v4[0..4].copy_from_slice(&[0xa7, 0x0d, b'\r', b'\n']); // 3495 (3.11)
    pyc_v4.push(b'c' | 0x80); // ref 0 (code)
    for v in [0u32; 5] {
        pyc_v4.extend_from_slice(&v.to_le_bytes());
    }
    pyc_v4.extend_from_slice(&[b's', 0, 0, 0, 0]); // code
    // consts: (long(1 digit), dict{int64: "hi"}, ref-target "bar")
    pyc_v4.extend_from_slice(&[b')', 3]);
    pyc_v4.push(b'l');
    pyc_v4.extend_from_slice(&1i32.to_le_bytes());
    pyc_v4.extend_from_slice(&42u16.to_le_bytes());
    pyc_v4.push(b'{');
    pyc_v4.push(b'I');
    pyc_v4.extend_from_slice(&99i64.to_le_bytes());
    pyc_v4.extend_from_slice(&[b'z', 2, b'h', b'i']);
    pyc_v4.push(b'0'); // dict end
    pyc_v4.extend_from_slice(&[b'z' | 0x80, 3, b'b', b'a', b'r']); // ref 1 = "bar"
    // names: (ref 1,)
    pyc_v4.extend_from_slice(&[b')', 1, b'r', 1, 0, 0, 0]);
    pyc_v4.extend_from_slice(&[b')', 0, b's', 0, 0, 0, 0]);
    pyc_v4.extend_from_slice(&[b'z' | 0x80, 4, b'x', b'.', b'p', b'y']); // ref 2 = "x.py"
    pyc_v4.extend_from_slice(&[b'z', 1, b'm', b'r', 2, 0, 0, 0]);
    pyc_v4.extend_from_slice(&1u32.to_le_bytes());
    pyc_v4.extend_from_slice(&[b's', 0, 0, 0, 0, b's', 0, 0, 0, 0]);
    let pv4 = parse_python_pyc(&pyc_v4).expect("pyc v4 refs");
    assert_eq!(pv4.names, vec!["bar"]);
    assert_eq!(pv4.filename, "x.py");

    // Dispatcher rejects unknown & empty.
    assert!(inspect_runtime(&[]).is_err());
    assert!(inspect_runtime(b"UNKNOWN_MAGIC_1234").is_err());
    // Marshal recursion bomb rejected.
    let mut bomb = vec![0u8; 16];
    bomb[0..4].copy_from_slice(&[0xa7, 0x0d, b'\r', b'\n']);
    for _ in 0..80 {
        bomb.extend_from_slice(&[b')', 1]);
    }
    bomb.push(b'N');
    assert!(parse_python_pyc(&bomb).is_err());
}
