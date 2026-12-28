//! Deterministic tests for FIT/FDT parsing, extended language seeders (Rust panic `Location`,
//! C++ Itanium RTTI, Python `PyMethodDef`, JNI `RegisterNatives`), and expanded `detect_raw_hints`.

use std::io::Write;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::GzEncoder;
use gndli_core::{
    AddrRange, Address, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, Perms, ProgramDb,
    Provenance, ProvenanceKind, Segment,
};
use gndli_loader::{
    FDT_MAGIC, JNI_SIGNATURE_KEY, LoadOptions, PayloadTransform, RUST_PANIC_LOC_KEY,
    apply_transform_chain, crc32, detect_raw_hints, extract_fit_image, is_valid_jni_signature,
    load_file, parse_fit, resolve_itanium_rtti, scan_cpp_rtti, scan_jni_native_methods,
    scan_py_method_defs, scan_rust_panic_locations, seed_jni_native_methods_into,
    seed_py_method_defs_into, seed_rust_panic_locations,
};
use sha2::{Digest, Sha256};

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn varied_corpus_root() -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus_varied_out");
    if path.is_dir() { Some(path) } else { None }
}

// ---------------------------------------------------------------------------
// Minimal FDT v17 builder for FIT unit tests
// ---------------------------------------------------------------------------

struct FdtBuilder {
    struct_buf: Vec<u8>,
    strings: Vec<u8>,
}

impl FdtBuilder {
    fn new() -> Self {
        Self {
            struct_buf: Vec::new(),
            strings: Vec::new(),
        }
    }

    fn pad4(buf: &mut Vec<u8>) {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
    }

    fn intern_str(&mut self, name: &str) -> u32 {
        let needle = format!("{name}\0");
        if let Some(pos) = self
            .strings
            .windows(needle.len())
            .position(|w| w == needle.as_bytes())
        {
            return pos as u32;
        }
        let off = self.strings.len() as u32;
        self.strings.extend_from_slice(needle.as_bytes());
        off
    }

    fn begin_node(&mut self, name: &str) {
        self.struct_buf.extend_from_slice(&1u32.to_be_bytes());
        self.struct_buf.extend_from_slice(name.as_bytes());
        self.struct_buf.push(0);
        Self::pad4(&mut self.struct_buf);
    }

    fn end_node(&mut self) {
        self.struct_buf.extend_from_slice(&2u32.to_be_bytes());
    }

    fn prop(&mut self, name: &str, value: &[u8]) {
        let name_off = self.intern_str(name);
        self.struct_buf.extend_from_slice(&3u32.to_be_bytes());
        self.struct_buf
            .extend_from_slice(&(value.len() as u32).to_be_bytes());
        self.struct_buf.extend_from_slice(&name_off.to_be_bytes());
        self.struct_buf.extend_from_slice(value);
        Self::pad4(&mut self.struct_buf);
    }

    fn prop_str(&mut self, name: &str, value: &str) {
        let mut v = value.as_bytes().to_vec();
        v.push(0);
        self.prop(name, &v);
    }

    fn build(mut self) -> Vec<u8> {
        self.struct_buf.extend_from_slice(&9u32.to_be_bytes()); // FDT_END
        let off_mem_rsvmap = 40u32;
        let rsvmap = [0u8; 16]; // empty terminator
        let off_dt_struct = off_mem_rsvmap + rsvmap.len() as u32;
        let size_dt_struct = self.struct_buf.len() as u32;
        let off_dt_strings = off_dt_struct + size_dt_struct;
        let size_dt_strings = self.strings.len() as u32;
        let mut out = Vec::new();
        let total_size = off_dt_strings + size_dt_strings;
        out.extend_from_slice(&FDT_MAGIC.to_be_bytes());
        out.extend_from_slice(&total_size.to_be_bytes());
        out.extend_from_slice(&off_dt_struct.to_be_bytes());
        out.extend_from_slice(&off_dt_strings.to_be_bytes());
        out.extend_from_slice(&off_mem_rsvmap.to_be_bytes());
        out.extend_from_slice(&17u32.to_be_bytes()); // version
        out.extend_from_slice(&16u32.to_be_bytes()); // last_comp_version
        out.extend_from_slice(&0u32.to_be_bytes()); // boot_cpuid_phys
        out.extend_from_slice(&size_dt_strings.to_be_bytes());
        out.extend_from_slice(&size_dt_struct.to_be_bytes());
        out.extend_from_slice(&rsvmap);
        out.extend_from_slice(&self.struct_buf);
        out.extend_from_slice(&self.strings);
        out
    }
}

#[test]
fn fit_inline_external_hashes_gzip_and_bomb_checks() {
    let kernel_plain = b"LINUX_KERNEL_IMAGE_TEST_PAYLOAD";
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(kernel_plain).expect("gz write");
    let kernel_gz = gz.finish().expect("gz finish");
    let kernel_sha: [u8; 32] = Sha256::digest(&kernel_gz).into();
    let kernel_crc = crc32(&kernel_gz);

    let ext_fw = b"EXTERNAL_TEE_FIRMWARE_BLOB";
    let ext_sha: [u8; 32] = Sha256::digest(ext_fw).into();

    let mut b = FdtBuilder::new();
    b.begin_node("");
    b.prop_str("description", "Demo FIT");
    b.begin_node("images");

    b.begin_node("kernel-1");
    b.prop_str("type", "kernel");
    b.prop_str("arch", "arm64");
    b.prop_str("compression", "gzip");
    b.prop("load", &0x4008_0000u64.to_be_bytes());
    b.prop("entry", &0x4008_0000u64.to_be_bytes());
    b.prop("data", &kernel_gz);
    b.begin_node("hash-sha256");
    b.prop_str("algo", "sha256");
    b.prop("value", &kernel_sha);
    b.end_node();
    b.begin_node("hash-crc32");
    b.prop_str("algo", "crc32");
    b.prop("value", &kernel_crc.to_be_bytes());
    b.end_node();
    b.begin_node("hash-unknown");
    b.prop_str("algo", "sha1");
    b.prop("value", &[0u8; 20]);
    b.end_node();
    b.end_node();

    b.begin_node("tee-1");
    b.prop_str("type", "tee");
    b.prop("data-offset", &0x10u32.to_be_bytes());
    b.prop("data-size", &(ext_fw.len() as u32).to_be_bytes());
    b.begin_node("hash@1");
    b.prop_str("algo", "sha256");
    b.prop("value", &ext_sha);
    b.end_node();
    b.end_node();

    b.end_node(); // images
    b.begin_node("configurations");
    b.prop_str("default", "conf-1");
    b.end_node();
    b.end_node(); // root

    let mut fit_bytes = b.build();
    let fdt_len = fit_bytes.len();
    let aligned_end = (fdt_len + 3) & !3;
    fit_bytes.resize(aligned_end + 0x10, 0);
    fit_bytes.extend_from_slice(ext_fw);

    let parsed = parse_fit(&fit_bytes).expect("parse fit");
    assert_eq!(parsed.description.as_deref(), Some("Demo FIT"));
    assert_eq!(parsed.default_config.as_deref(), Some("conf-1"));
    assert_eq!(parsed.images.len(), 2);
    let ksub = &parsed.images["kernel-1"];
    assert_eq!(ksub.load_addr, Some(0x4008_0000));
    assert!(!ksub.is_external);
    assert!(ksub.hashes[0].verified);
    assert!(ksub.hashes[1].verified);
    assert!(
        !ksub.hashes[2].verified,
        "unsupported algo must stay unverified"
    );

    // Default extraction selects kernel; chain with GzipInflate recovers plaintext.
    let recovered = apply_transform_chain(
        &fit_bytes,
        &[
            PayloadTransform::FitExtract { image_name: None },
            PayloadTransform::GzipInflate { max_bytes: 4096 },
        ],
    )
    .expect("fit + gzip chain");
    assert_eq!(recovered, kernel_plain);

    // Explicit external subimage extraction.
    let (tsub, tdata) = extract_fit_image(&fit_bytes, Some("tee-1")).expect("tee");
    assert!(tsub.is_external);
    assert_eq!(tdata, ext_fw);

    // Corrupting one byte of external payload triggers SHA-256 rejection.
    let mut bad_fit = fit_bytes.clone();
    let last = bad_fit.len() - 1;
    bad_fit[last] ^= 0xff;
    assert!(parse_fit(&bad_fit).is_err());

    // Gzip bomb rejected cleanly.
    let mut gz_bomb = GzEncoder::new(Vec::new(), Compression::best());
    gz_bomb.write_all(&vec![0u8; 512 * 1024]).expect("w");
    let bomb = gz_bomb.finish().expect("f");
    assert!(
        apply_transform_chain(&bomb, &[PayloadTransform::GzipInflate { max_bytes: 4096 }]).is_err()
    );

    // Deep nesting bomb (> 32) rejected cleanly.
    let mut deep = FdtBuilder::new();
    for i in 0..40 {
        deep.begin_node(if i == 0 { "" } else { "n" });
    }
    for _ in 0..40 {
        deep.end_node();
    }
    assert!(parse_fit(&deep.build()).is_err());

    // Random truncated/corrupt FIT buffers never panic.
    let mut seed = 0x1234_5678_9abc_def0u64;
    for _ in 0..200 {
        let len = (xorshift64(&mut seed) as usize) % 160;
        let mut buf = vec![0u8; len.max(4)];
        buf[0..4].copy_from_slice(&FDT_MAGIC.to_be_bytes());
        for byte in &mut buf[4..] {
            *byte = (xorshift64(&mut seed) & 0xff) as u8;
        }
        let _r = parse_fit(&buf);
    }
}

#[test]
fn extended_seeders_rust_rtti_python_and_jni() {
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let prov_low = Provenance::new(
        ProvenanceKind::StaticAnalysis,
        Confidence::new_clamped(5_000),
        0,
        "low",
    )
    .expect("p");
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);

    let mut ro = vec![0u8; 0x1000];
    let put_bytes = |buf: &mut [u8], off: usize, data: &[u8]| {
        buf[off..off + data.len()].copy_from_slice(data);
    };
    let put_u64 = |buf: &mut [u8], off: usize, val: u64| {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    };
    let put_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };

    // Strings at 0x2000 + offset.
    put_bytes(&mut ro, 0x000, b"src/engine/parser.rs"); // len 20 (no NUL needed for &str)
    put_bytes(&mut ro, 0x040, b"lib/util.rs"); // len 11
    put_bytes(&mut ro, 0x060, b"4Base\0");
    put_bytes(&mut ro, 0x080, b"*N3app7DerivedE\0");
    put_bytes(&mut ro, 0x0b0, b"hash_bytes\0");
    put_bytes(&mut ro, 0x0d0, b"Compute digest.\0");
    put_bytes(&mut ro, 0x100, b"nativeVerify\0");
    put_bytes(&mut ro, 0x120, b"([BLjava/lang/String;I)Z\0");
    put_bytes(&mut ro, 0x150, b"nativeProtected\0");
    put_bytes(&mut ro, 0x170, b"()V\0");

    // Rust panic Location (ptr, len, line, col) at 0x2200.
    put_u64(&mut ro, 0x200, 0x2000);
    put_u64(&mut ro, 0x208, 20);
    put_u32(&mut ro, 0x210, 142);
    put_u32(&mut ro, 0x214, 9);

    // Rust panic Location (reordered line, col, ptr, len) at 0x2240.
    put_u32(&mut ro, 0x240, 77);
    put_u32(&mut ro, 0x244, 3);
    put_u64(&mut ro, 0x248, 0x2040);
    put_u64(&mut ro, 0x250, 11);

    // Base type_info at 0x2300.
    put_u64(&mut ro, 0x300, 0x2380); // vptr
    put_u64(&mut ro, 0x308, 0x2060); // "4Base"
    // Derived type_info at 0x2320 (single inheritance -> Base at 0x2300).
    put_u64(&mut ro, 0x320, 0x2380); // vptr
    put_u64(&mut ro, 0x328, 0x2080); // "*N3app7DerivedE"
    put_u64(&mut ro, 0x330, 0x2300); // base_rtti
    // Derived vtable at 0x2400: rtti ptr at 0x2408, slots at 0x2410, 0x2418.
    put_u64(&mut ro, 0x408, 0x2320);
    put_u64(&mut ro, 0x410, 0x1000);
    put_u64(&mut ro, 0x418, 0x1020);

    // Python PyMethodDef table at 0x2500 (1 entry + NULL sentinel).
    put_u64(&mut ro, 0x500, 0x20b0); // ml_name
    put_u64(&mut ro, 0x508, 0x1040); // ml_meth
    put_u64(&mut ro, 0x510, 0x0001 | 0x0002); // METH_VARARGS | METH_KEYWORDS
    put_u64(&mut ro, 0x518, 0x20d0); // ml_doc
    // 0x2520..0x2540 is all-zero sentinel.

    // JNI JNINativeMethod table at 0x2600 (2 entries).
    put_u64(&mut ro, 0x600, 0x2100); // nativeVerify
    put_u64(&mut ro, 0x608, 0x2120); // ([BLjava/lang/String;I)Z
    put_u64(&mut ro, 0x610, 0x1060);
    put_u64(&mut ro, 0x618, 0x2150); // nativeProtected
    put_u64(&mut ro, 0x620, 0x2170); // ()V
    put_u64(&mut ro, 0x628, 0x1080);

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
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, ro.len() as u64).expect("r"),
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
        for off in [0x1000u64, 0x1020] {
            let _f = tx
                .add_function(
                    Address::new(DEFAULT_RAM_SPACE, off),
                    format!("sub_{off:x}"),
                    Some(16),
                    None,
                    prov_low.clone(),
                )
                .expect("f");
        }
        let _f_py = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x1040),
                "sub_1040",
                Some(16),
                None,
                prov_low.clone(),
            )
            .expect("fpy");
        let _f_prot = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x1080),
                "already_named_authoritative",
                Some(16),
                None,
                prov.clone(),
            )
            .expect("fprot");
        let _rev = tx.commit().expect("c");
    }

    let view = db.view();
    let locs = scan_rust_panic_locations(&view);
    assert_eq!(locs.len(), 2);
    assert_eq!(locs[0].file, "src/engine/parser.rs");
    assert_eq!((locs[0].line, locs[0].col), (142, 9));
    assert_eq!(locs[1].file, "lib/util.rs");
    assert_eq!((locs[1].line, locs[1].col), (77, 3));

    let rtti = scan_cpp_rtti(&view, 2);
    assert_eq!(rtti.len(), 1);
    assert_eq!(rtti[0].demangled_name, "app::Derived");
    assert_eq!(
        rtti[0].base_rtti,
        Some(Address::new(DEFAULT_RAM_SPACE, 0x2300))
    );
    let base = resolve_itanium_rtti(&view, Address::new(DEFAULT_RAM_SPACE, 0x2300), None)
        .expect("base rtti");
    assert_eq!(base.demangled_name, "Base");

    let py = scan_py_method_defs(&view);
    assert_eq!(py.len(), 1);
    assert_eq!(py[0].name, "hash_bytes");
    assert!(py[0].sentinel_terminated);
    assert_eq!(py[0].doc.as_deref(), Some("Compute digest."));

    let jni = scan_jni_native_methods(&view);
    assert_eq!(jni.len(), 2);
    assert_eq!(jni[0].name, "nativeVerify");
    assert_eq!(jni[0].signature, "([BLjava/lang/String;I)Z");

    assert!(is_valid_jni_signature("()V"));
    assert!(is_valid_jni_signature("([[ILjava/lang/Object;Z)J"));
    for bad in [
        "",
        "()",
        "()VV",
        "(V)V",
        "(Lbad/;)V",
        "(L;)V",
        "(X)V",
        "I)V",
    ] {
        assert!(!is_valid_jni_signature(bad), "should reject {bad:?}");
    }

    drop(view);
    assert_eq!(seed_rust_panic_locations(&mut db).expect("srust"), 2);
    assert_eq!(seed_rust_panic_locations(&mut db).expect("srust2"), 0);
    assert_eq!(
        db.view()
            .annotation(Address::new(DEFAULT_RAM_SPACE, 0x2200), RUST_PANIC_LOC_KEY)
            .expect("ann")
            .text,
        "src/engine/parser.rs:142:9"
    );

    assert_eq!(seed_py_method_defs_into(&mut db).expect("spy"), 1);
    assert_eq!(seed_py_method_defs_into(&mut db).expect("spy2"), 0);
    assert_eq!(
        db.view()
            .function_at(Address::new(DEFAULT_RAM_SPACE, 0x1040))
            .expect("fn")
            .name,
        "py_hash_bytes"
    );

    assert_eq!(seed_jni_native_methods_into(&mut db).expect("sjni"), 1);
    assert_eq!(seed_jni_native_methods_into(&mut db).expect("sjni2"), 0);
    assert_eq!(
        db.view()
            .function_at(Address::new(DEFAULT_RAM_SPACE, 0x1080))
            .expect("prot")
            .name,
        "already_named_authoritative"
    );
    assert_eq!(
        db.view()
            .annotation(Address::new(DEFAULT_RAM_SPACE, 0x1060), JNI_SIGNATURE_KEY)
            .expect("sig")
            .text,
        "([BLjava/lang/String;I)Z"
    );

    // Real corpus C++ RTTI check on `v11_cpp_vtable.elf` when present.
    if let Some(root) = varied_corpus_root() {
        let cpp_elf = root.join("g++/O0/v11_cpp_vtable.elf");
        if cpp_elf.is_file() {
            let (cdb, _rep) = load_file(&cpp_elf, &LoadOptions::new()).expect("load cpp");
            let found = scan_cpp_rtti(&cdb.view(), 3);
            assert!(
                found.iter().any(|r| r.demangled_name.contains("BinNode")),
                "expected BinNode RTTI in v11_cpp_vtable.elf, got {found:?}"
            );
        }
    }
}

#[test]
fn detect_raw_hints_ranks_multiple_architectures_and_endians() {
    let words_le = |ws: &[u32]| -> Vec<u8> { ws.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let words_be = |ws: &[u32]| -> Vec<u8> { ws.iter().flat_map(|w| w.to_be_bytes()).collect() };

    // x86_64
    let x64 = [
        0xf3, 0x0f, 0x1e, 0xfa, 0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x10, 0x5d, 0xc3, 0x55,
        0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x20, 0x5d, 0xc3,
    ];
    assert_eq!(detect_raw_hints(&x64)[0].arch, ArchId::X86_64);

    // x86 (32-bit)
    let x86 = [
        0x55, 0x89, 0xe5, 0x83, 0xec, 0x10, 0x5d, 0xc3, 0x55, 0x89, 0xe5, 0x83, 0xec, 0x18, 0x5d,
        0xc3, 0xf3, 0x0f, 0x1e, 0xfb, 0xc3,
    ];
    assert_eq!(detect_raw_hints(&x86)[0].arch, ArchId::X86);

    // MIPS32 BE
    let mips_be = words_be(&[
        0x27bd_ffe0, // addiu $sp, $sp, -32
        0xafbf_001c, // sw $ra, 28($sp)
        0x03e0_0008, // jr $ra
        0x27bd_fff0,
        0xafbf_000c,
        0x03e0_0008,
    ]);
    let hm_be = &detect_raw_hints(&mips_be)[0];
    assert_eq!(
        (hm_be.arch, hm_be.endian),
        (ArchId::Mips32, Endianness::Big)
    );

    // MIPS32 LE
    let mips_le = words_le(&[
        0x27bd_ffe0,
        0xafbf_001c,
        0x03e0_0008,
        0x27bd_fff0,
        0xafbf_000c,
        0x03e0_0008,
    ]);
    let hm_le = &detect_raw_hints(&mips_le)[0];
    assert_eq!(
        (hm_le.arch, hm_le.endian),
        (ArchId::Mips32, Endianness::Little)
    );

    // ARM32 prologues LE (no vector table)
    let arm_le = words_le(&[
        0xe92d_4800, // push {fp, lr}
        0xe8bd_8800, // pop {fp, pc}
        0xe92d_4070, // push {r4-r6, lr}
        0xe12f_ff1e, // bx lr
    ]);
    let ha = &detect_raw_hints(&arm_le)[0];
    assert_eq!((ha.arch, ha.endian), (ArchId::Arm, Endianness::Little));

    // PowerPC32 BE
    let ppc_be = words_be(&[
        0x7c08_02a6, // mflr r0
        0x9421_ffe0, // stwu r1, -32(r1)
        0x4e80_0020, // blr
        0x7c08_02a6,
        0x9421_fff0,
        0x4e80_0020,
    ]);
    let hp = &detect_raw_hints(&ppc_be)[0];
    assert_eq!(hp.endian, Endianness::Big);
    assert!(hp.reason.contains("PowerPC:BE:32:default"));

    // Xtensa LE
    let xtensa = [
        0x36, 0x41, 0x00, 0x1d, 0xf0, 0x36, 0x61, 0x00, 0x1d, 0xf0, 0x36, 0x21, 0x00, 0x1d, 0xf0,
    ];
    let hx = &detect_raw_hints(&xtensa)[0];
    assert_eq!(hx.endian, Endianness::Little);
    assert!(hx.reason.contains("Xtensa"));

    // RISC-V 32 vs 64
    let rv32 = words_le(&[
        0xff01_0113,
        0x0011_2623,
        0x0000_8067,
        0xfe01_0113,
        0x0011_2e23,
    ]);
    assert_eq!(detect_raw_hints(&rv32)[0].arch, ArchId::Riscv32);
    let rv64 = words_le(&[
        0xff01_0113,
        0x0011_3423,
        0x0000_8067,
        0xfe01_0113,
        0x0011_3c23,
    ]);
    assert_eq!(detect_raw_hints(&rv64)[0].arch, ArchId::Riscv64);

    // Confidence cap & determinism on all samples.
    for sample in [
        x64.as_slice(),
        &x86,
        &mips_be,
        &mips_le,
        &arm_le,
        &ppc_be,
        &xtensa,
        &rv32,
        &rv64,
    ] {
        let h1 = detect_raw_hints(sample);
        let h2 = detect_raw_hints(sample);
        assert_eq!(h1, h2);
        assert!(h1.iter().all(|h| h.confidence.bps() <= 8_000));
    }
}
