// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14B integration tests for trampoline binary rewriting, ROP/JOP/syscall gadget scanning,
//! cryptographic constant scanning, and multi-format UPX + pure-Rust LZMA1 unpacking.

use gndli_core::{Address, AddressSpaceId, Endianness, decode_hex};
use gndli_loader::{
    CryptoAlgo, CryptoScanConfig, GadgetArch, GadgetKind, GadgetScanConfig, InstrumentationStub,
    LoadOptions, LoaderError, LzmaProps, M_LZMA, MAX_UNPACK_BYTES, RewriteArch, RewriteHook,
    adler32_update, decompress_lzma_raw, decompress_upx_lzma, load_bytes, rewrite_elf_bytes,
    rewrite_elf_file, scan_crypto_bytes, scan_gadgets_bytes, unfilter_block, unpack_upx,
};

fn build_min_elf64(machine: u16, entry: u64, code_off: usize, code: &[u8]) -> Vec<u8> {
    let total = 0x200usize;
    let mut buf = vec![0u8; total];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&entry.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    let ph = 64usize;
    buf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    buf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[ph + 8..ph + 16].copy_from_slice(&0u64.to_le_bytes());
    buf[ph + 16..ph + 24].copy_from_slice(&0x40_0000u64.to_le_bytes());
    buf[ph + 24..ph + 32].copy_from_slice(&0x40_0000u64.to_le_bytes());
    buf[ph + 32..ph + 40].copy_from_slice(&(total as u64).to_le_bytes());
    buf[ph + 40..ph + 48].copy_from_slice(&(total as u64).to_le_bytes());
    buf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());

    buf[code_off..code_off + code.len()].copy_from_slice(code);
    buf
}

fn build_runnable_x86_64_elf() -> Vec<u8> {
    // _start @ 0x400100: xor eax,eax; call 0x400120; mov edi,eax; mov eax,60; syscall
    let start: [u8; 16] = [
        0x31, 0xc0, 0xe8, 0x19, 0x00, 0x00, 0x00, 0x89, 0xc7, 0xb8, 0x3c, 0x00, 0x00, 0x00, 0x0f,
        0x05,
    ];
    // target @ 0x400120: push rbp; mov rbp,rsp; nop*4; add eax, 10; pop rbp; ret
    let target: [u8; 13] = [
        0x55, 0x48, 0x89, 0xe5, 0x90, 0x90, 0x90, 0x90, 0x83, 0xc0, 0x0a, 0x5d, 0xc3,
    ];
    let mut elf = build_min_elf64(62, 0x40_0100, 0x100, &start);
    elf[0x120..0x120 + target.len()].copy_from_slice(&target);
    elf
}

#[test]
fn rewrite_x86_64_and_aarch64_structural_and_runnable() {
    let elf = build_runnable_x86_64_elf();
    let hooks = [RewriteHook {
        target_va: 0x40_0120,
        displaced_len: 8,
        stub: InstrumentationStub::StackCanary {
            canary_value: 0x1122_3344_5566_7788,
        },
    }];
    let (patched, rep) = rewrite_elf_bytes(&elf, &hooks).expect("rewrite x86_64");
    assert_eq!(rep.arch, RewriteArch::X86_64);
    assert_eq!(rep.trampolines.len(), 1);
    assert_eq!(patched[0x120], 0xe9);
    assert_eq!(&patched[0x125..0x128], &[0x90, 0x90, 0x90]);
    let (_db, _load_rep) = load_bytes(&patched, &LoadOptions::default()).expect("reload elf");

    // Host file rewrite + live execution on Linux x86_64.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::process::ExitStatusExt;
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!("gndli-w14b-rw-{}", std::process::id()));
        let _rm = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let orig_path = dir.join("orig.elf");
        std::fs::write(&orig_path, &elf).expect("write orig");
        std::fs::set_permissions(&orig_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod orig");

        let cases: [(&str, InstrumentationStub, Option<i32>); 4] = [
            (
                "canary",
                InstrumentationStub::StackCanary {
                    canary_value: 0xdead_beef_cafe_babe,
                },
                Some(10),
            ),
            (
                "guard_ok",
                InstrumentationStub::ReturnAddressGuard {
                    allowed_low: 0x40_0100,
                    allowed_high: 0x40_0110,
                },
                Some(10),
            ),
            (
                "guard_trap",
                InstrumentationStub::ReturnAddressGuard {
                    allowed_low: 0x40_0200,
                    allowed_high: 0x40_0300,
                },
                None,
            ),
            (
                "custom",
                InstrumentationStub::CustomMachineCode {
                    // mov eax, 32 -> target adds 10 => exit 42
                    bytes: vec![0xb8, 0x20, 0x00, 0x00, 0x00],
                },
                Some(42),
            ),
        ];
        for (name, stub, expected_code) in cases {
            let out_path = dir.join(format!("{name}.elf"));
            let file_rep = rewrite_elf_file(
                &orig_path,
                &out_path,
                &[RewriteHook {
                    target_va: 0x40_0120,
                    displaced_len: 8,
                    stub,
                }],
            )
            .expect("rewrite_elf_file");
            assert_eq!(file_rep.readback.file_len, file_rep.rewrite.output_len);
            assert!(file_rep.readback.spans_verified >= 2);
            let status = Command::new(&out_path).status().expect("exec patched elf");
            match expected_code {
                Some(code) => assert_eq!(status.code(), Some(code), "case {name}"),
                None => assert_eq!(status.signal(), Some(4), "expected SIGILL for {name}"),
            }
        }
        let _rm2 = std::fs::remove_dir_all(&dir);
    }

    // AArch64 ELF64 rewrite (4x NOP = 16 bytes displaced).
    let mut a64_code = Vec::new();
    for _ in 0..4 {
        a64_code.extend_from_slice(&0xd503_201fu32.to_le_bytes()); // nop
    }
    a64_code.extend_from_slice(&0xd65f_03c0u32.to_le_bytes()); // ret
    let a64_elf = build_min_elf64(183, 0x40_0100, 0x100, &a64_code);
    let (a64_patched, a64_rep) = rewrite_elf_bytes(
        &a64_elf,
        &[RewriteHook {
            target_va: 0x40_0100,
            displaced_len: 16,
            stub: InstrumentationStub::ReturnAddressGuard {
                allowed_low: 0x40_0000,
                allowed_high: 0x40_1000,
            },
        }],
    )
    .expect("rewrite aarch64");
    assert_eq!(a64_rep.arch, RewriteArch::Aarch64);
    assert_eq!(
        u32::from_le_bytes([
            a64_patched[0x100],
            a64_patched[0x101],
            a64_patched[0x102],
            a64_patched[0x103]
        ]),
        0x5800_0050
    );
    assert_eq!(
        u32::from_le_bytes([
            a64_patched[0x104],
            a64_patched[0x105],
            a64_patched[0x106],
            a64_patched[0x107]
        ]),
        0xd61f_0200
    );
    let target_lit = u64::from_le_bytes(a64_patched[0x108..0x110].try_into().expect("8 bytes"));
    assert_eq!(target_lit, a64_rep.trampolines[0].trampoline_va);
    let (_db2, _r2) = load_bytes(&a64_patched, &LoadOptions::default()).expect("reload a64");

    // Reject PC-relative BL inside AArch64 displaced prologue.
    let mut bad_a64 = a64_elf;
    bad_a64[0x100..0x104].copy_from_slice(&0x9400_0010u32.to_le_bytes());
    let err = rewrite_elf_bytes(
        &bad_a64,
        &[RewriteHook {
            target_va: 0x40_0100,
            displaced_len: 16,
            stub: InstrumentationStub::None,
        }],
    );
    assert!(matches!(err, Err(LoaderError::Patch(_))));
}

#[test]
fn rop_jop_syscall_and_crypto_scanners() {
    let base = Address::new(AddressSpaceId(0), 0x1000);

    // x86_64: pop rdi; ret | pop rax; jmp rbx | syscall
    let x86 = [0x5f, 0xc3, 0x58, 0xff, 0xe3, 0x0f, 0x05];
    let xg = scan_gadgets_bytes(&x86, base, &GadgetScanConfig::for_arch(GadgetArch::X86_64));
    assert!(
        xg.iter()
            .any(|g| g.kind == GadgetKind::Rop && g.disassembly_hint == "pop rdi; ret")
    );
    assert!(
        xg.iter()
            .any(|g| g.kind == GadgetKind::Jop && g.tail_mnemonic == "jmp reg")
    );
    assert!(
        xg.iter()
            .any(|g| g.kind == GadgetKind::Syscall && g.tail_mnemonic == "syscall")
    );

    // AArch64: nop; ret | br x8 | svc #0
    let mut a64 = Vec::new();
    for w in [0xd503_201fu32, 0xd65f_03c0, 0xd61f_0100, 0xd400_0001] {
        a64.extend_from_slice(&w.to_le_bytes());
    }
    let ag = scan_gadgets_bytes(&a64, base, &GadgetScanConfig::for_arch(GadgetArch::Aarch64));
    assert!(
        ag.iter()
            .any(|g| g.kind == GadgetKind::Rop && g.tail_offset == 4)
    );
    assert!(ag.iter().any(|g| g.kind == GadgetKind::Jop));
    assert!(ag.iter().any(|g| g.kind == GadgetKind::Syscall));

    // RISC-V: c.ret (0x8082), ret (0x00008067), ecall (0x00000073)
    let mut rv = Vec::new();
    rv.extend_from_slice(&0x8082u16.to_le_bytes());
    rv.extend_from_slice(&0x0000_8067u32.to_le_bytes());
    rv.extend_from_slice(&0x0000_0073u32.to_le_bytes());
    let rg = scan_gadgets_bytes(&rv, base, &GadgetScanConfig::for_arch(GadgetArch::Riscv64));
    assert!(rg.iter().any(|g| g.tail_mnemonic == "c.ret"));
    assert!(rg.iter().any(|g| g.tail_mnemonic == "ret"));
    assert!(
        rg.iter()
            .any(|g| g.kind == GadgetKind::Syscall && g.tail_mnemonic == "ecall")
    );

    // Crypto constants blob containing AES S-box, Rcon, SHA-1 IV (dedups MD5), ChaCha20 sigma,
    // CRC32C Castagnoli, and Curve25519 prime.
    let mut blob = Vec::new();
    blob.extend_from_slice(&[
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab,
        0x76,
    ]);
    blob.extend_from_slice(&[0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36]);
    for w in [
        0x6745_2301u32,
        0xefcd_ab89,
        0x98ba_dcfe,
        0x1032_5476,
        0xc3d2_e1f0,
    ] {
        blob.extend_from_slice(&w.to_be_bytes());
    }
    blob.extend_from_slice(b"expand 32-byte k");
    for w in [0x0000_0000u32, 0xf26b_8303, 0xe13b_70f7, 0x1350_f3f4] {
        blob.extend_from_slice(&w.to_le_bytes());
    }
    let mut p25519 = [0xffu8; 32];
    p25519[0] = 0xed;
    p25519[31] = 0x7f;
    blob.extend_from_slice(&p25519);

    let hits = scan_crypto_bytes(&blob, base, &CryptoScanConfig::default());
    assert!(hits.iter().any(|h| h.algo == CryptoAlgo::AesSbox));
    assert!(hits.iter().any(|h| h.algo == CryptoAlgo::AesRcon));
    assert!(
        hits.iter()
            .any(|h| h.algo == CryptoAlgo::Sha1Iv && h.endian == Endianness::Big)
    );
    assert!(!hits.iter().any(|h| h.algo == CryptoAlgo::Md5Iv));
    assert!(hits.iter().any(|h| h.algo == CryptoAlgo::ChaCha20Sigma));
    assert!(hits.iter().any(|h| h.algo == CryptoAlgo::Crc32Castagnoli));
    assert!(hits.iter().any(|h| h.algo == CryptoAlgo::Curve25519));
}

#[test]
fn upx_lzma_and_multiformat_unpack() {
    // 1. Raw + UPX-framed LZMA1 vectors produced by Python's reference lzma.FORMAT_RAW.
    let hello_expected = b"Gondeli pure-Rust LZMA1 verification payload! ".repeat(8);
    let hello_raw = decode_hex("00239bc9c65846f091a12512b5e993d5e18b5301f3e00987a3c04d239cb205f7cc7136a3da4a013b1997c02cc9545a95363f02505b3a837fffd3e28000").expect("hex");
    let props = LzmaProps::new(3, 0, 2).expect("props");
    assert_eq!(props.to_byte(), 0x5d);
    assert_eq!(LzmaProps::from_byte(0x5d).expect("from_byte"), props);
    assert_eq!(
        decompress_lzma_raw(&hello_raw, props, hello_expected.len()).expect("raw lzma"),
        hello_expected
    );

    let mut upx_lzma_hello = vec![2u8 << 3, 3u8];
    upx_lzma_hello.extend_from_slice(&hello_raw[1..]);
    assert_eq!(
        decompress_upx_lzma(&upx_lzma_hello, hello_expected.len()).expect("upx lzma"),
        hello_expected
    );

    let alt_expected: Vec<u8> = (0..512)
        .map(|i| ((i * 37 + (i / 7)) & 0xff) as u8)
        .collect();
    let alt_raw = decode_hex("00000949f1f4cf332de2922a1c4f11b857a8eb3752f7576da859219cb42e1c7529236c7148af8728bcdc78691c47cd61b0ef3de2f0a68d0db498c435813ab803c2f6ac449a340eb8013844879d53792c47c94a6ba0c0e5634725991b39e8e848f444f000a0dfda3632ec1b0436326605b3d5aa0f405835b0e893f48503081d459a08e481b0cdb004651a4daed2ec25d20fcb2996ba7446cb7ccf698388f78684fa1a4efb18fd00bb0edb336c66aa422dfc148bcbc30065984926b92217bd29d0341aed40b6a8a3055b0cb9c2448c632c499f7f64a63386bc7032db65baa8155aeee481d9056e268001237e7f31c1232239206b5513838f9706b7ce4c75a8a96bcbca83c89ddb498985ed2fe5b617b1affe45d861fc9b41f08f6955f1e9ab45d14e4324a009e27457c216b298e56980ccefd3d656b0dfbbffff78a0e000").expect("hex");
    assert_eq!(
        decompress_lzma_raw(
            &alt_raw,
            LzmaProps::new(2, 1, 1).expect("p"),
            alt_expected.len()
        )
        .expect("alt lzma"),
        alt_expected
    );

    let mut zeros_expected = vec![0u8; 1024];
    zeros_expected.extend_from_slice(b"END");
    zeros_expected.extend(core::iter::repeat_n(0xaa, 256));
    let zeros_raw = decode_hex("00006ffdffffa3b77f7a24dd16d13584bde6ffffdbba0000").expect("hex");
    assert_eq!(
        decompress_lzma_raw(&zeros_raw, props, zeros_expected.len()).expect("zeros lzma"),
        zeros_expected
    );

    // Bomb guard on LZMA.
    assert!(matches!(
        decompress_upx_lzma(&upx_lzma_hello, MAX_UNPACK_BYTES + 1),
        Err(LoaderError::UpxUnpack(_))
    ));

    // 2. AArch64 LE BL unfilter (ftid = 0x52).
    let mut a64_buf = [0u8; 8];
    let filtered_bl = 0x9400_0000u32 | 0x20; // filtered absolute word index 0x20 at insn index 1
    a64_buf[4..8].copy_from_slice(&filtered_bl.to_le_bytes());
    unfilter_block(&mut a64_buf, 0x52, 0, 0).expect("unfilter a64");
    assert_eq!(
        u32::from_le_bytes(a64_buf[4..8].try_into().expect("4")),
        0x9400_001f
    );

    // 3. PE32+ UPX container unpack using M_LZMA.
    let mut pe = vec![0u8; 0x300];
    pe[0..2].copy_from_slice(b"MZ");
    pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    pe[0x80..0x84].copy_from_slice(b"PE\0\0");
    pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // 1 section
    pe[0x94..0x96].copy_from_slice(&0x70u16.to_le_bytes()); // opt hdr size
    pe[0x98..0x9a].copy_from_slice(&0x020bu16.to_le_bytes()); // PE32+
    let sh = 0x108usize;
    pe[sh..sh + 4].copy_from_slice(b"UPX1");
    pe[sh + 16..sh + 20].copy_from_slice(&(upx_lzma_hello.len() as u32).to_le_bytes());
    pe[sh + 20..sh + 24].copy_from_slice(&0x200u32.to_le_bytes());
    // PackHeader right after section header.
    let ph = sh + 40;
    pe[ph..ph + 4].copy_from_slice(b"UPX!");
    pe[ph + 4] = 14;
    pe[ph + 5] = 135; // WIN64/PE+
    pe[ph + 6] = M_LZMA;
    pe[ph + 8..ph + 12].copy_from_slice(&adler32_update(1, &hello_expected).to_le_bytes());
    pe[ph + 12..ph + 16].copy_from_slice(&adler32_update(1, &upx_lzma_hello).to_le_bytes());
    pe[ph + 16..ph + 20].copy_from_slice(&(hello_expected.len() as u32).to_le_bytes());
    pe[ph + 20..ph + 24].copy_from_slice(&(upx_lzma_hello.len() as u32).to_le_bytes());
    pe[ph + 24..ph + 28].copy_from_slice(&(hello_expected.len() as u32).to_le_bytes());
    pe[0x200..0x200 + upx_lzma_hello.len()].copy_from_slice(&upx_lzma_hello);
    let pe_res = unpack_upx(&pe).expect("unpack PE32+ LZMA");
    assert_eq!(pe_res.bytes, hello_expected);
    assert!(pe_res.checksum_verified);

    // 4. Thin Mach-O 64 arm64 UPX container unpack (M_STORED block 0 + M_LZMA block 1).
    let mut orig_macho = vec![0u8; 104 + hello_expected.len()];
    orig_macho[0..4].copy_from_slice(&0xcffa_edfeu32.to_be_bytes()); // MH_CIGAM_64
    orig_macho[4..8].copy_from_slice(&0x0100_000cu32.to_le_bytes()); // CPU_TYPE_ARM64
    orig_macho[16..20].copy_from_slice(&1u32.to_le_bytes()); // ncmds
    orig_macho[20..24].copy_from_slice(&72u32.to_le_bytes()); // sizeofcmds
    let lc = 32usize;
    orig_macho[lc..lc + 4].copy_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    orig_macho[lc + 4..lc + 8].copy_from_slice(&72u32.to_le_bytes());
    orig_macho[lc + 40..lc + 48].copy_from_slice(&0u64.to_le_bytes()); // fileoff
    let orig_len = orig_macho.len() as u64;
    orig_macho[lc + 48..lc + 56].copy_from_slice(&orig_len.to_le_bytes());
    orig_macho[104..].copy_from_slice(&hello_expected);

    let mut packed_m = orig_macho[..32].to_vec();
    let l_off = packed_m.len();
    packed_m.extend_from_slice(&[0u8; 4]);
    packed_m.extend_from_slice(b"UPX!");
    packed_m.extend_from_slice(&16u16.to_le_bytes()); // l_lsize
    packed_m.extend_from_slice(&[14, 136]);
    let overlay_off = l_off + 12;
    // p_info
    packed_m.extend_from_slice(&0u32.to_le_bytes());
    packed_m.extend_from_slice(&(orig_macho.len() as u32).to_le_bytes());
    packed_m.extend_from_slice(&(orig_macho.len() as u32).to_le_bytes());
    // block 0: stored 104-byte header
    packed_m.extend_from_slice(&104u32.to_le_bytes());
    packed_m.extend_from_slice(&104u32.to_le_bytes());
    packed_m.extend_from_slice(&[0, 0, 0, 0]);
    packed_m.extend_from_slice(&orig_macho[..104]);
    // block 1: LZMA payload
    packed_m.extend_from_slice(&(hello_expected.len() as u32).to_le_bytes());
    packed_m.extend_from_slice(&(upx_lzma_hello.len() as u32).to_le_bytes());
    packed_m.extend_from_slice(&[M_LZMA, 0, 0, 0]);
    packed_m.extend_from_slice(&upx_lzma_hello);
    // trailing PackHeader (32B) + overlay_offset (4B)
    let mut tail = [0u8; 32];
    tail[0..4].copy_from_slice(b"UPX!");
    tail[4] = 14;
    tail[5] = 136;
    tail[6] = M_LZMA;
    tail[8..12].copy_from_slice(&adler32_update(1, &orig_macho).to_le_bytes());
    tail[16..20].copy_from_slice(&(orig_macho.len() as u32).to_le_bytes());
    tail[24..28].copy_from_slice(&(orig_macho.len() as u32).to_le_bytes());
    packed_m.extend_from_slice(&tail);
    packed_m.extend_from_slice(&(overlay_off as u32).to_le_bytes());

    let m_res = unpack_upx(&packed_m).expect("unpack Mach-O 64 arm64 LZMA");
    assert_eq!(m_res.bytes, orig_macho);
    assert_eq!(m_res.block_count, 2);
}
