// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end architectural tests for:
//! 1. x86-64 AVX-512 (EVEX `ZMM0..31`, `k0..k7` opmasks, masking/zeroing, `disp8*N`, broadcast,
//!    FMA, directed rounding `{er}`, compares, permutes, compress/expand, CD/VPOPCNTDQ, converts,
//!    and CPUID safety gate).
//! 2. AArch64 SVE / SVE2 / SME (`whilelt` SAXPY loop across VL=128/256/512, predicated loads/stores,
//!    signed `ld1sw`/`ld1sh`, first-fault `ldff1w` & predicated `rdffr`/`rdffrs`, NEON `q` sync,
//!    reductions, `mad`/`msb`, `udot`/`sdot`, SVE2 `eor3`/`bcax`/`xar`/`histcnt`, and SME).
//! 3. ARMv8.5 MTE2 (`IRG`, `GMI`, `ADDG`, `SUBG`, `SUBP`, `SUBPS` flags, `STG`/`STZG`/`ST2G`/
//!    `STZ2G`/`STGP`/`LDG`/`LDGM`/`STGM`/`STZGM`, alignment faults, `SoftMmu` traps, and sysregs).

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::overlay_handlers::{avx512, mte2, sve};
use gndli_emu::{
    EmuExit, Emulator, MemFaultKind, PagePerm, SanitizerKind, Value, mte_ptr_tag, mte_strip_tag,
    mte_tag_ptr,
};
use gndli_sleigh::{CompiledIsa, LanguageRegistry, PcodeOp};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;
const DATA2_ADDR: u64 = 0x22_000;
const OUT_ADDR: u64 = 0x24_000;
const PAGE_BYTES: u64 = 0x1_000;

fn load_lang(lang: &str, cspec: Option<&str>, hot: bool) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan") > 0);
    Arc::new(
        reg.load_language(lang, cspec)
            .expect(lang)
            .with_hot_isa(hot),
    )
}

fn load_x64(hot: bool) -> Arc<CompiledIsa> {
    static REF: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    static HOT: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    let slot = if hot { &HOT } else { &REF };
    Arc::clone(slot.get_or_init(|| load_lang("x86:LE:64:default", Some("gcc"), hot)))
}

fn load_a64(hot: bool) -> Arc<CompiledIsa> {
    static REF: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    static HOT: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    let slot = if hot { &HOT } else { &REF };
    Arc::clone(slot.get_or_init(|| load_lang("AARCH64:LE:64:v8A", None, hot)))
}

fn pack(insns: &[&[u8]]) -> Vec<u8> {
    insns.iter().flat_map(|s| s.iter().copied()).collect()
}

fn init_emu(isa: Arc<CompiledIsa>, code: &[u8]) -> Emulator {
    let sp = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    for base in [CODE_ADDR, DATA_ADDR, DATA2_ADDR, OUT_ADDR] {
        emu.mmu_mut()
            .map_range(Address::new(sp, base), PAGE_BYTES, PagePerm::RWX)
            .expect("map");
    }
    emu.mmu_mut()
        .write_bytes(Address::new(sp, CODE_ADDR), code)
        .expect("write code");
    emu.set_pc(Address::new(sp, CODE_ADDR));
    emu
}

fn new_x64_emu(hot: bool, code: &[u8]) -> Emulator {
    let mut full = code.to_vec();
    full.push(0xcc); // INT3 sentinel
    init_emu(load_x64(hot), &full)
}

fn new_a64_emu(hot: bool, words: &[u32]) -> Emulator {
    let mut raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    raw.extend_from_slice(&0xd503_201fu32.to_le_bytes()); // NOP sentinel with breakpoint
    let mut emu = init_emu(load_a64(hot), &raw);
    let sp = emu.isa_info().default_space;
    emu.add_breakpoint(Address::new(sp, CODE_ADDR + (words.len() * 4) as u64));
    emu
}

fn set_r(emu: &mut Emulator, name: &str, val: u64) {
    let isa = emu.isa_info().clone();
    emu.cpu_mut()
        .set_reg(&isa, name, u128::from(val))
        .expect(name);
}

fn get_r(emu: &Emulator, name: &str) -> u64 {
    let isa = emu.isa_info();
    emu.cpu().get_reg(isa, name).expect(name) as u64
}

fn wr_mem(emu: &mut Emulator, addr: u64, bytes: &[u8]) {
    let sp = emu.isa_info().default_space;
    emu.mmu_mut()
        .write_bytes(Address::new(sp, addr), bytes)
        .expect("write mem");
}

fn rd_mem<const N: usize>(emu: &mut Emulator, addr: u64) -> [u8; N] {
    let sp = emu.isa_info().default_space;
    let mut out = [0u8; N];
    emu.mmu_mut()
        .read_bytes(Address::new(sp, addr), &mut out)
        .expect("read mem");
    out
}

fn lanes_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn lanes_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn lanes_f32(bytes: &[u8]) -> Vec<f32> {
    lanes_u32(bytes).into_iter().map(f32::from_bits).collect()
}

fn lanes_u64(bytes: &[u8]) -> Vec<u64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect()
}

fn lanes_i64(bytes: &[u8]) -> Vec<i64> {
    lanes_u64(bytes).into_iter().map(|v| v as i64).collect()
}

fn lanes_f64(bytes: &[u8]) -> Vec<f64> {
    lanes_u64(bytes).into_iter().map(f64::from_bits).collect()
}

fn zmm_u32(emu: &Emulator, idx: usize) -> Vec<u32> {
    lanes_u32(&avx512::read_zmm(emu.cpu(), emu.isa_info(), idx))
}

fn zmm_f32(emu: &Emulator, idx: usize) -> Vec<f32> {
    lanes_f32(&avx512::read_zmm(emu.cpu(), emu.isa_info(), idx))
}

fn zmm_f64(emu: &Emulator, idx: usize) -> Vec<f64> {
    lanes_f64(&avx512::read_zmm(emu.cpu(), emu.isa_info(), idx))
}

fn z_u32(emu: &Emulator, idx: usize) -> Vec<u32> {
    lanes_u32(&sve::read_z(emu.cpu(), emu.isa_info(), idx)[..32])
}

fn z_u64(emu: &Emulator, idx: usize) -> Vec<u64> {
    lanes_u64(&sve::read_z(emu.cpu(), emu.isa_info(), idx)[..32])
}

fn z_f32(emu: &Emulator, idx: usize) -> Vec<f32> {
    lanes_f32(&sve::read_z(emu.cpu(), emu.isa_info(), idx)[..32])
}

fn zmm_from_u32(vals: &[u32; 16]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, &v) in vals.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn wr_zmm(emu: &mut Emulator, idx: usize, bytes: &[u8; 64]) {
    let isa = emu.isa_info().clone();
    avx512::write_zmm(emu.cpu_mut(), &isa, idx, bytes);
}

fn wr_k(emu: &mut Emulator, idx: usize, val: u64) {
    let isa = emu.isa_info().clone();
    avx512::write_k(emu.cpu_mut(), &isa, idx, val);
}

fn rd_k(emu: &Emulator, idx: usize) -> u64 {
    avx512::read_k(emu.cpu(), emu.isa_info(), idx)
}

fn wr_z(emu: &mut Emulator, idx: usize, bytes: &[u8]) {
    let isa = emu.isa_info().clone();
    sve::write_z(emu.cpu_mut(), &isa, idx, bytes);
}

fn nzc(emu: &Emulator) -> (u64, u64, u64) {
    (get_r(emu, "NG"), get_r(emu, "ZR"), get_r(emu, "CY"))
}

fn tag_at(emu: &Emulator, addr: u64) -> u8 {
    emu.mmu()
        .get_granule_tag(Address::new(emu.isa_info().default_space, addr))
}

fn zmm_from_f32(vals: &[f32; 16]) -> [u8; 64] {
    zmm_from_u32(&vals.map(f32::to_bits))
}

fn zmm_from_f64(vals: &[f64; 8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, &v) in vals.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn z256_from_u32(vals: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, &v) in vals.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn avx512_moves_masking_zeroing_disp8n_broadcast_and_ymm_sync() {
    let code = pack(&[
        &[0x62, 0xf1, 0x7d, 0x48, 0x6f, 0x47, 0x01], // vmovdqa32 64(%rdi), %zmm0
        &[0x62, 0xe1, 0x7d, 0x48, 0x6f, 0xc0],       // vmovdqa32 %zmm0, %zmm16
        &[0x62, 0xa1, 0x7d, 0x48, 0x6f, 0xc8],       // vmovdqa32 %zmm16, %zmm17
        &[0x62, 0xf1, 0x7d, 0x28, 0x6f, 0x4f, 0x01], // vmovdqa32 32(%rdi), %ymm1
        &[0x62, 0xf1, 0x7d, 0x08, 0x6f, 0x57, 0x01], // vmovdqa32 16(%rdi), %xmm2
        &[0x62, 0xf1, 0x7d, 0xd1, 0xfe, 0x5e, 0x01], // vpaddd 4(%rsi){1to16}, %zmm16, %zmm3 {%k1}{z}
        &[0x62, 0xf1, 0x7d, 0x51, 0xfe, 0x26],       // vpaddd (%rsi){1to16}, %zmm16, %zmm4 {%k1}
        &[0x62, 0xf2, 0x7d, 0x48, 0x18, 0x2e],       // vbroadcastss (%rsi), %zmm5
        &[0x62, 0xf2, 0x7d, 0x48, 0x5a, 0x37],       // vbroadcasti32x4 (%rdi), %zmm6
        &[0x62, 0xf2, 0x7d, 0x48, 0x7c, 0xf8],       // vpbroadcastd %eax, %zmm7
        &[0x62, 0xf1, 0x7e, 0x48, 0x7f, 0x5a, 0x01], // vmovdqu32 %zmm3, 64(%rdx)
    ]);

    for hot in [false, true] {
        let mut emu = new_x64_emu(hot, &code);
        let isa = emu.isa_info().clone();

        let mut mem = [0u8; 128];
        for i in 0..4u32 {
            mem[(i * 4) as usize..(i * 4 + 4) as usize].copy_from_slice(&(i + 1).to_le_bytes());
            mem[(16 + i * 4) as usize..(20 + i * 4) as usize]
                .copy_from_slice(&(10 + i).to_le_bytes());
        }
        for i in 0..8u32 {
            mem[(32 + i * 4) as usize..(36 + i * 4) as usize]
                .copy_from_slice(&(20 + i).to_le_bytes());
        }
        for i in 0..16u32 {
            mem[(64 + i * 4) as usize..(68 + i * 4) as usize]
                .copy_from_slice(&(100 + i).to_le_bytes());
        }
        wr_mem(&mut emu, DATA_ADDR, &mem);

        let mut bcast_mem = [0u8; 8];
        bcast_mem[0..4].copy_from_slice(&7u32.to_le_bytes());
        bcast_mem[4..8].copy_from_slice(&1000u32.to_le_bytes());
        wr_mem(&mut emu, DATA2_ADDR, &bcast_mem);

        wr_zmm(&mut emu, 1, &[0xffu8; 64]);
        wr_zmm(&mut emu, 2, &[0xeeu8; 64]);
        wr_zmm(&mut emu, 4, &zmm_from_u32(&[0x5555_5555; 16]));
        wr_k(&mut emu, 1, 0b1010_0101_0000_1111);

        set_r(&mut emu, "RDI", DATA_ADDR);
        set_r(&mut emu, "RSI", DATA2_ADDR);
        set_r(&mut emu, "RDX", OUT_ADDR);
        set_r(&mut emu, "RAX", 0xdead_beef);

        let exit = emu.run(64);
        assert!(
            matches!(exit, EmuExit::Breakpoint(_)),
            "hot={hot} exit={exit:?}"
        );

        let expected_z0: Vec<u32> = (100..116).collect();
        assert_eq!(zmm_u32(&emu, 0), expected_z0);
        assert_eq!(zmm_u32(&emu, 16), expected_z0);
        assert_eq!(zmm_u32(&emu, 17), expected_z0);

        let ymm0 = emu.cpu().get_reg_value(&isa, "YMM0").expect("YMM0");
        assert_eq!(
            lanes_u32(ymm0.as_le_bytes()),
            (100..108).collect::<Vec<_>>()
        );
        let xmm0 = emu.cpu().get_reg_value(&isa, "XMM0").expect("XMM0");
        assert_eq!(
            lanes_u32(xmm0.as_le_bytes()),
            (100..104).collect::<Vec<_>>()
        );

        let z1 = zmm_u32(&emu, 1);
        assert_eq!(&z1[0..8], &[20, 21, 22, 23, 24, 25, 26, 27]);
        assert_eq!(&z1[8..16], &[0; 8]);
        let z2 = zmm_u32(&emu, 2);
        assert_eq!(&z2[0..4], &[10, 11, 12, 13]);
        assert_eq!(&z2[4..16], &[0; 12]);

        let k1 = 0b1010_0101_0000_1111u64;
        let z3 = zmm_u32(&emu, 3);
        let z4 = zmm_u32(&emu, 4);
        for i in 0..16 {
            let active = ((k1 >> i) & 1) != 0;
            assert_eq!(z3[i], if active { 100 + i as u32 + 1000 } else { 0 });
            assert_eq!(
                z4[i],
                if active {
                    100 + i as u32 + 7
                } else {
                    0x5555_5555
                }
            );
        }

        assert_eq!(zmm_u32(&emu, 5), vec![7; 16]);
        assert_eq!(
            zmm_u32(&emu, 6),
            vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]
        );
        assert_eq!(zmm_u32(&emu, 7), vec![0xdead_beef; 16]);
        assert_eq!(lanes_u32(&rd_mem::<64>(&mut emu, OUT_ADDR + 64)), z3);
    }
}

#[test]
fn avx512_alu_fma_cmp_permute_compress_expand_cd_and_cvt() {
    let code = pack(&[
        &[0x62, 0xf2, 0x7d, 0x48, 0x40, 0xd1], // vpmulld %zmm1, %zmm0, %zmm2
        &[0x62, 0xf1, 0x7d, 0x48, 0xef, 0xd9], // vpxord %zmm1, %zmm0, %zmm3
        &[0x62, 0xf1, 0x5d, 0x48, 0x72, 0xf0, 0x02], // vpslld $2, %zmm0, %zmm4
        &[0x62, 0xf2, 0x7d, 0x48, 0x47, 0xe9], // vpsllvd %zmm1, %zmm0, %zmm5
        &[0x62, 0xf3, 0x7d, 0x48, 0x1f, 0xc9, 0x01], // vpcmpd $1 (LT), %zmm1, %zmm0, %k1
        &[0x62, 0xf2, 0x7d, 0x48, 0x27, 0xe1], // vptestmd %zmm1, %zmm0, %k4
        &[0x62, 0xf2, 0x75, 0x48, 0x36, 0xd0], // vpermd %zmm0, %zmm1, %zmm2
        &[0x62, 0xf2, 0x7d, 0xc9, 0x8b, 0xc4], // vpcompressd %zmm0, %zmm4 {%k1} {z}
        &[0x62, 0xf2, 0x7d, 0xc9, 0x89, 0xec], // vpexpandd %zmm4, %zmm5 {%k1} {z}
        &[0x62, 0xf2, 0x7d, 0x48, 0x44, 0xf0], // vplzcntd %zmm0, %zmm6
        &[0x62, 0xf2, 0x7d, 0x48, 0x55, 0xf8], // vpopcntd %zmm0, %zmm7
        &[0x62, 0x71, 0x7c, 0x48, 0x5b, 0xc0], // vcvtdq2ps %zmm0, %zmm8
        &[0x62, 0x51, 0x7e, 0x48, 0x5b, 0xc8], // vcvttps2dq %zmm8, %zmm9
    ]);

    let mut emu = new_x64_emu(true, &code);
    let a: [u32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let b: [u32; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
    wr_zmm(&mut emu, 0, &zmm_from_u32(&a));
    wr_zmm(&mut emu, 1, &zmm_from_u32(&b));
    assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));

    assert_eq!(rd_k(&emu, 1), 0x007f);
    let exp_k4 = (0..16).fold(0u64, |m, i| m | if (a[i] & b[i]) != 0 { 1 << i } else { 0 });
    assert_eq!(rd_k(&emu, 4), exp_k4);
    assert_eq!(zmm_u32(&emu, 2), (1..=16).rev().collect::<Vec<_>>());
    assert_eq!(
        zmm_u32(&emu, 3),
        (0..16).map(|i| a[i] ^ b[i]).collect::<Vec<_>>()
    );
    assert_eq!(
        zmm_u32(&emu, 4),
        vec![1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        zmm_u32(&emu, 5),
        vec![1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        zmm_u32(&emu, 6),
        a.iter().map(|v| v.leading_zeros()).collect::<Vec<_>>()
    );
    assert_eq!(
        zmm_u32(&emu, 7),
        a.iter().map(|v| v.count_ones()).collect::<Vec<_>>()
    );
    assert_eq!(zmm_u32(&emu, 9), a.to_vec());

    // Exact IEEE-754 FMA (catastrophic cancellation test) + VBLENDMPD.
    let fp_code = pack(&[
        &[0x62, 0xf2, 0xf5, 0x48, 0xa8, 0xc2], // vfmadd213pd %zmm2, %zmm1, %zmm0
        &[0x62, 0xf2, 0xfd, 0x49, 0x65, 0xd9], // vblendmpd %zmm1, %zmm0, %zmm3 {%k1}
    ]);
    let mut fpu = new_x64_emu(false, &fp_code);
    let eps = f64::from_bits(0x3cb0_0000_0000_0000); // 2^-52
    let (p_plus, p_minus) = (1.0 + eps, 1.0 - eps);
    wr_zmm(&mut fpu, 0, &zmm_from_f64(&[p_plus; 8]));
    wr_zmm(&mut fpu, 1, &zmm_from_f64(&[p_minus; 8]));
    wr_zmm(&mut fpu, 2, &zmm_from_f64(&[-1.0; 8]));
    wr_k(&mut fpu, 1, 0b1010_1010);
    assert!(matches!(fpu.run(32), EmuExit::Breakpoint(_)));

    let expected_exact = -f64::from_bits(0x3970_0000_0000_0000); // -2^-104
    for lane in &zmm_f64(&fpu, 0) {
        assert_eq!(lane.to_bits(), expected_exact.to_bits());
    }
    for (i, &got_lane) in zmm_f64(&fpu, 3).iter().enumerate().take(8) {
        let want = if (i & 1) == 1 {
            p_minus
        } else {
            expected_exact
        };
        assert_eq!(got_lane.to_bits(), want.to_bits());
    }

    // FP32 vector ops: add/sub/mul/div/sqrt/min/max/cmp.
    let fp32_code = pack(&[
        &[0x62, 0xf1, 0x7c, 0x48, 0x58, 0xf1], // vaddps zmm1, zmm0 -> zmm6
        &[0x62, 0xf1, 0x7c, 0x48, 0x5c, 0xf9], // vsubps zmm1, zmm0 -> zmm7
        &[0x62, 0x71, 0x7c, 0x48, 0x59, 0xc1], // vmulps zmm1, zmm0 -> zmm8
        &[0x62, 0x71, 0x7c, 0x48, 0x5e, 0xc9], // vdivps zmm1, zmm0 -> zmm9
        &[0x62, 0x71, 0x7c, 0x48, 0x51, 0xd0], // vsqrtps zmm0 -> zmm10
        &[0x62, 0x71, 0x7c, 0x48, 0x5d, 0xd9], // vminps zmm1, zmm0 -> zmm11
        &[0x62, 0x71, 0x7c, 0x48, 0x5f, 0xe1], // vmaxps zmm1, zmm0 -> zmm12
        &[0x62, 0xf1, 0x7c, 0x48, 0xc2, 0xd9, 0x01], // vcmpltps zmm1, zmm0 -> k3
    ]);
    let mut e32 = new_x64_emu(true, &fp32_code);
    wr_zmm(&mut e32, 0, &zmm_from_f32(&[4.0; 16]));
    wr_zmm(&mut e32, 1, &zmm_from_f32(&[16.0; 16]));
    assert!(matches!(e32.run(32), EmuExit::Breakpoint(_)));
    assert_eq!(zmm_f32(&e32, 6), vec![20.0; 16]);
    assert_eq!(zmm_f32(&e32, 7), vec![-12.0; 16]);
    assert_eq!(zmm_f32(&e32, 8), vec![64.0; 16]);
    assert_eq!(zmm_f32(&e32, 9), vec![0.25; 16]);
    assert_eq!(zmm_f32(&e32, 10), vec![2.0; 16]);
    assert_eq!(zmm_f32(&e32, 11), vec![4.0; 16]);
    assert_eq!(zmm_f32(&e32, 12), vec![16.0; 16]);
    assert_eq!(rd_k(&e32, 3), 0xffff);
}

#[test]
fn avx512_opmasks_cpuid_safety_and_snapshot_roundtrip() {
    let code = pack(&[
        &[0xc5, 0xf8, 0x92, 0xc8],             // kmovw %eax, %k1
        &[0xc5, 0xf8, 0x92, 0xd3],             // kmovw %ebx, %k2
        &[0xc5, 0xf4, 0x41, 0xda],             // kandw %k2, %k1, %k3
        &[0xc5, 0xf4, 0x45, 0xe2],             // korw %k2, %k1, %k4
        &[0xc5, 0xf4, 0x47, 0xea],             // kxorw %k2, %k1, %k5
        &[0xc5, 0xf8, 0x44, 0xf1],             // knotw %k1, %k6
        &[0xc5, 0xf4, 0x4a, 0xfa],             // kaddw %k2, %k1, %k7
        &[0xc5, 0xf8, 0x93, 0xcf],             // kmovw %k7, %ecx
        &[0xc4, 0xe3, 0xf9, 0x32, 0xd9, 0x04], // kshiftlw $4, %k1, %k3
        &[0xc4, 0xe3, 0xf9, 0x30, 0xe3, 0x02], // kshiftrw $2, %k3, %k4
        &[0xc5, 0xf8, 0x98, 0xd1],             // kortestw %k1, %k2
        &[0xc4, 0xe1, 0xfb, 0x92, 0xca],       // kmovq %rdx, %k1
        &[0xc4, 0xe1, 0xfb, 0x93, 0xf1],       // kmovq %k1, %rsi
    ]);

    let mut emu = new_x64_emu(false, &code);
    set_r(&mut emu, "RAX", 0x0f0f);
    set_r(&mut emu, "RBX", 0xf0f0);
    set_r(&mut emu, "RDX", 0x0123_4567_89ab_cdef);
    assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));

    assert_eq!(rd_k(&emu, 5), 0xffff);
    assert_eq!(rd_k(&emu, 6), 0xf0f0);
    assert_eq!(get_r(&emu, "RCX"), 0xffff);
    assert_eq!(rd_k(&emu, 3), 0xf0f0);
    assert_eq!(rd_k(&emu, 4), 0x3c3c);
    assert_eq!(get_r(&emu, "ZF"), 0);
    assert_eq!(get_r(&emu, "CF"), 1);
    assert_eq!(get_r(&emu, "RSI"), 0x0123_4567_89ab_cdef);

    // Critical CPUID safety check: leaf 7/0 EBX[16] (AVX512F) MUST stay OFF by default!
    let mut ce = new_x64_emu(false, &[0x0f, 0xa2]);
    let sp = ce.isa_info().default_space;
    set_r(&mut ce, "RAX", 7);
    set_r(&mut ce, "RCX", 0);
    assert!(matches!(ce.run(8), EmuExit::Breakpoint(_)));
    let ebx_default = get_r(&ce, "RBX") as u32;
    assert_eq!(ebx_default & (1 << 5), 1 << 5, "AVX2 bit must remain ON");
    assert_eq!(
        ebx_default & (1 << 16),
        0,
        "AVX-512F CPUID bit MUST stay OFF by default"
    );

    let snap = ce.snapshot();
    avx512::set_cpuid_avx512_enabled(ce.cpu_mut(), true);
    ce.set_pc(Address::new(sp, CODE_ADDR));
    set_r(&mut ce, "RAX", 7);
    set_r(&mut ce, "RCX", 0);
    assert!(matches!(ce.run(8), EmuExit::Breakpoint(_)));
    assert_ne!((get_r(&ce, "RBX") as u32) & (1 << 16), 0);
    ce.restore(&snap);
    assert!(!avx512::cpuid_avx512_enabled(ce.cpu()));
}

#[test]
fn sve_whilelt_saxpy_loop_across_128_256_512_vl_and_neon_sync() {
    let words: [u32; 9] = [
        0x05a0_38a0, // dup z0.s, w5
        0x25a4_1460, // whilelt p0.s, x3, x4
        0x5400_00e0, // b.none +28
        0xa543_4001, // ld1w {z1.s}, p0/z, [x0, x3, lsl #2]
        0xa543_4022, // ld1w {z2.s}, p0/z, [x1, x3, lsl #2]
        0x65a0_0022, // fmla z2.s, p0/m, z1.s, z0.s
        0xe543_4042, // st1w {z2.s}, p0, [x2, x3, lsl #2]
        0x04b0_e3e3, // incw x3
        0x17ff_fff9, // b -28
    ];

    let n = 13usize;
    let a = 2.5f32;
    let x_vals: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
    let y_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let sentinel = 0xdead_beefu32;

    for hot in [false, true] {
        for vl_bits in [128usize, 256, 512] {
            let mut emu = new_a64_emu(hot, &words);
            let isa = emu.isa_info().clone();
            sve::set_vl_bits(emu.cpu_mut(), vl_bits).expect("set VL");

            let xb: Vec<u8> = x_vals
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            let yb: Vec<u8> = y_vals
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            wr_mem(&mut emu, DATA_ADDR, &xb);
            wr_mem(&mut emu, DATA2_ADDR, &yb);
            wr_mem(&mut emu, OUT_ADDR + (n * 4) as u64, &sentinel.to_le_bytes());

            set_r(&mut emu, "x0", DATA_ADDR);
            set_r(&mut emu, "x1", DATA2_ADDR);
            set_r(&mut emu, "x2", OUT_ADDR);
            set_r(&mut emu, "x3", 0);
            set_r(&mut emu, "x4", n as u64);
            set_r(&mut emu, "x5", u64::from(a.to_bits()));

            let exit = emu.run(512);
            assert!(
                matches!(exit, EmuExit::Breakpoint(_)),
                "hot={hot} vl={vl_bits} exit={exit:?}"
            );

            let out_raw = rd_mem::<56>(&mut emu, OUT_ADDR);
            let got = lanes_f32(&out_raw[..n * 4]);
            for i in 0..n {
                let want = a.mul_add(x_vals[i], y_vals[i]);
                assert_eq!(got[i].to_bits(), want.to_bits(), "vl={vl_bits} lane={i}");
            }
            let guard = u32::from_le_bytes(out_raw[n * 4..n * 4 + 4].try_into().expect("guard"));
            assert_eq!(guard, sentinel, "predicated st1w overran N=13");

            let q0 = emu.cpu().get_reg_value(&isa, "q0").expect("q0");
            assert_eq!(lanes_f32(q0.as_le_bytes()), vec![a; 4]);
        }
    }
}

#[test]
fn sve_alu_reductions_dot_ldff1_and_sve2() {
    let words: [u32; 26] = [
        0x2598_e3e0, // ptrue p0.s, all
        0x2598_e081, // ptrue p1.s, vl4
        0x2518_e402, // pfalse p2.b
        0x04a2_4020, // index z0.s, #1, #2
        0x04a0_0001, // add z1.s, z0.s, z0.s
        0x0481_0001, // sub z1.s, p0/m, z1.s, z0.s
        0x04a1_6002, // mul z2.s, z0.s, z1.s
        0x2480_8053, // cmplt p3.s, p0/z, z0.s, z2.s
        0x05a0_c444, // sel z4.s, p1, z2.s, z0.s
        0x0481_2005, // uaddv d5, p0, z0.s
        0x0488_2006, // smaxv s6, p0, z0.s
        0x6580_2107, // faddv s7, p0, z8.s
        0x448b_0549, // udot z9.s, z10.b, z11.b
        0x448b_014c, // sdot z12.s, z10.b, z11.b
        0x042e_39ed, // eor3 z13.d, z13.d, z14.d, z15.d
        0x046e_39f0, // bcax z16.d, z16.d, z14.d, z15.d
        0x04f9_35d1, // xar z17.d, z17.d, z14.d, #7
        0x45b3_c272, // histcnt z18.s, p0/z, z19.s, z19.s
        0x252c_9000, // setffr
        0xa55f_6014, // ldff1w {z20.s}, p0/z, [x0]
        0x2519_f004, // rdffr p4.b
        0x0420_e3ea, // cntb x10
        0x04a0_e3eb, // cntw x11
        0x042a_504c, // addvl x12, x10, #2
        0x046a_502d, // addpl x13, x10, #1
        0x04bf_502e, // rdvl x14, #1
    ];

    let mut emu = new_a64_emu(true, &words);
    wr_z(&mut emu, 8, &z256_from_u32(&[1.5f32.to_bits(); 8]));
    let mut z10 = [0u8; 32];
    for i in 0..8 {
        z10[i * 4..i * 4 + 4].copy_from_slice(&[0xff, 2, 3, 4]);
    }
    wr_z(&mut emu, 10, &z10);
    wr_z(&mut emu, 11, &[1u8; 32]);

    let (mut z13, mut z14, mut z15) = ([0u8; 32], [0u8; 32], [0u8; 32]);
    for i in 0..4 {
        z13[i * 8..(i + 1) * 8].copy_from_slice(&0xaaaa_aaaa_0000_0001u64.to_le_bytes());
        z14[i * 8..(i + 1) * 8].copy_from_slice(&0x5555_5555_0000_0003u64.to_le_bytes());
        z15[i * 8..(i + 1) * 8].copy_from_slice(&0x0f0f_0f0f_0000_0002u64.to_le_bytes());
    }
    for (r, buf) in [(13, &z13), (14, &z14), (15, &z15), (16, &z13), (17, &z13)] {
        wr_z(&mut emu, r, buf);
    }
    wr_z(&mut emu, 19, &z256_from_u32(&[7, 9, 7, 7, 9, 4, 7, 9]));

    let boundary_ptr = DATA_ADDR + PAGE_BYTES - 12;
    let tail: Vec<u8> = [111u32, 222, 333]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    wr_mem(&mut emu, boundary_ptr, &tail);
    set_r(&mut emu, "x0", boundary_ptr);

    assert!(matches!(emu.run(128), EmuExit::Breakpoint(_)));

    assert_eq!(z_u32(&emu, 4), vec![1, 9, 25, 49, 9, 11, 13, 15]);
    assert_eq!(z_u64(&emu, 5)[0], 64);
    assert_eq!(z_u32(&emu, 6)[0], 15);
    assert_eq!(z_f32(&emu, 7)[0], 12.0);
    assert_eq!(z_u32(&emu, 9), vec![264; 8]);
    assert_eq!(z_u32(&emu, 12), vec![8; 8]);

    let eor3_want = 0xaaaa_aaaa_0000_0001u64 ^ 0x5555_5555_0000_0003 ^ 0x0f0f_0f0f_0000_0002;
    let bcax_want = 0xaaaa_aaaa_0000_0001u64 ^ (0x5555_5555_0000_0003 & !0x0f0f_0f0f_0000_0002);
    let xar_want = (0xaaaa_aaaa_0000_0001u64 ^ 0x5555_5555_0000_0003).rotate_right(7);
    assert_eq!(z_u64(&emu, 13), vec![eor3_want; 4]);
    assert_eq!(z_u64(&emu, 16), vec![bcax_want; 4]);
    assert_eq!(z_u64(&emu, 17), vec![xar_want; 4]);
    assert_eq!(z_u32(&emu, 18), vec![1, 1, 2, 3, 2, 1, 4, 3]);
    assert_eq!(z_u32(&emu, 20), vec![111, 222, 333, 0, 0, 0, 0, 0]);
    // Audit #4: all 4 byte-bits per faulted 32-bit lane MUST be cleared in FFR!
    let p4 = sve::read_p(emu.cpu(), 4);
    assert_eq!(&p4[..4], &[0xff, 0x0f, 0x00, 0x00]);
    assert_eq!(get_r(&emu, "x10"), 32);
    assert_eq!(get_r(&emu, "x11"), 8);
    assert_eq!(get_r(&emu, "x12"), 96);
    assert_eq!(get_r(&emu, "x13"), 36);
    assert_eq!(get_r(&emu, "x14"), 32);
}

#[test]
fn sve_pred_ops_imm_compares_movprfx_shifts_and_uminv() {
    let words: [u32; 12] = [
        0x2598_e3e0, // ptrue p0.s, all
        0x2598_e081, // ptrue p1.s, vl4
        0x04a2_4020, // index z0.s, #1, #2
        0x2587_2002, // cmplt p2.s, p0/z, z0.s, #7
        0x24a2_a003, // cmplo p3.s, p0/z, z0.s, #10
        0x2502_4074, // bic p4.b, p0/z, p3.b, p2.b
        0x25a0_8080, // cntp x0, p0, p4.s
        0x0490_2405, // movprfx z5.s, p1/z, z0.s
        0x0480_0405, // add z5.s, p1/m, z5.s, z0.s
        0x0462_9c06, // lsl z6.s, z0.s, #2
        0x047f_94c7, // lsr z7.s, z6.s, #1
        0x048b_2008, // uminv s8, p0, z0.s
    ];
    let mut emu = new_a64_emu(false, &words);
    wr_z(&mut emu, 5, &[0xffu8; 32]);
    assert!(matches!(emu.run(64), EmuExit::Breakpoint(_)));
    assert_eq!(get_r(&emu, "x0"), 2);
    assert_eq!(z_u32(&emu, 5), vec![2, 6, 10, 14, 0, 0, 0, 0]);
    assert_eq!(z_u32(&emu, 6), vec![4, 12, 20, 28, 36, 44, 52, 60]);
    assert_eq!(z_u32(&emu, 7), vec![2, 6, 10, 14, 18, 22, 26, 30]);
    assert_eq!(z_u32(&emu, 8)[0], 1);
}

#[test]
fn sme_smstart_fmopa_mova_ld1_st1_and_snapshot() {
    let setup_words: [u32; 4] = [
        0xd503_477f, // smstart (SM=1, ZA=1)
        0xd53b_4240, // mrs x0, svcr
        0x04bf_5821, // rdsvl x1, #1
        0xc008_00ff, // zero {za}
    ];
    let mut emu = new_a64_emu(false, &setup_words);
    let isa = emu.isa_info().clone();
    let sp = isa.default_space;
    assert!(matches!(emu.run(16), EmuExit::Breakpoint(_)));
    assert_eq!(get_r(&emu, "x0"), 3);
    assert_eq!(get_r(&emu, "x1"), 32);

    let mut z0 = [0u32; 8];
    let mut z1 = [0u32; 8];
    for i in 0..8 {
        z0[i] = ((i + 1) as f32).to_bits();
        z1[i] = (((i + 1) * 10) as f32).to_bits();
    }
    sve::write_z(emu.cpu_mut(), &isa, 0, &z256_from_u32(&z0));
    sve::write_z(emu.cpu_mut(), &isa, 1, &z256_from_u32(&z1));
    set_r(&mut emu, "x2", OUT_ADDR);

    let run_words: [u32; 11] = [
        0x2598_e3e0, // ptrue p0.s, all
        0x2598_e3e1, // ptrue p1.s, all
        0x8081_2000, // fmopa za0.s, p0/m, p1/m, z0.s, z1.s
        0x8081_2000, // fmopa za0.s, p0/m, p1/m, z0.s, z1.s
        0x5280_000c, // mov w12, #0
        0xc082_0002, // mova z2.s, p0/m, za0h.s[w12, 0]
        0xc082_8023, // mova z3.s, p0/m, za0v.s[w12, 1]
        0xe0bf_0040, // st1w {za0h.s[w12, 0]}, p0, [x2]
        0xe09f_0044, // ld1w {za1h.s[w12, 0]}, p0/z, [x2]
        0xc082_0084, // mova z4.s, p0/m, za1h.s[w12, 0]
        0xd503_201f, // nop sentinel
    ];
    let raw: Vec<u8> = run_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    wr_mem(&mut emu, CODE_ADDR, &raw);
    emu.remove_breakpoint(Address::new(sp, CODE_ADDR + (setup_words.len() * 4) as u64));
    emu.add_breakpoint(Address::new(
        sp,
        CODE_ADDR + ((run_words.len() - 1) * 4) as u64,
    ));
    emu.set_pc(Address::new(sp, CODE_ADDR));
    assert!(matches!(emu.run(32), EmuExit::Breakpoint(_)));

    let row0: Vec<f32> = (1..=8).map(|j| 2.0 * (j * 10) as f32).collect();
    let col1: Vec<f32> = (1..=8).map(|i| 2.0 * (i as f32) * 20.0).collect();
    assert_eq!(z_f32(&emu, 2), row0);
    assert_eq!(z_f32(&emu, 3), col1);
    assert_eq!(z_f32(&emu, 4), row0);

    let snap = emu.snapshot();
    let stop_words: [u32; 3] = [0xd503_467f, 0xd53b_4243, 0xd503_201f];
    let sraw: Vec<u8> = stop_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    wr_mem(&mut emu, CODE_ADDR, &sraw);
    emu.remove_breakpoint(Address::new(
        sp,
        CODE_ADDR + ((run_words.len() - 1) * 4) as u64,
    ));
    emu.add_breakpoint(Address::new(
        sp,
        CODE_ADDR + ((stop_words.len() - 1) * 4) as u64,
    ));
    emu.set_pc(Address::new(sp, CODE_ADDR));
    assert!(matches!(emu.run(16), EmuExit::Breakpoint(_)));
    assert_eq!(get_r(&emu, "x3"), 0);
    assert_eq!(z_f32(&emu, 2), vec![0.0; 8]);

    emu.restore(&snap);
    assert_eq!(sve::read_svcr(emu.cpu()), 3);
    assert_eq!(z_f32(&emu, 2), row0);
}

#[test]
fn mte2_irg_stzg_ldg_addg_subg_and_softmmu_tag_mismatch_trap() {
    let words: [u32; 13] = [
        0xd518_10c0, // msr gcr_el1, x0
        0xd538_10c1, // mrs x1, gcr_el1
        0xd518_10a2, // msr rgsr_el1, x2
        0xd538_10a3, // mrs x3, rgsr_el1
        0x9ac6_10a4, // irg x4, x5, x6
        0x9ac6_1487, // gmi x7, x4, x6
        0xd960_0884, // stzg x4, [x4]
        0xd960_00a8, // ldg x8, [x5]
        0xf900_0089, // str x9, [x4]
        0xf940_008a, // ldr x10, [x4]
        0x9180_048b, // addg x11, x4, #0, #1
        0xd180_056c, // subg x12, x11, #0, #1
        0xf940_016d, // ldr x13, [x11] -> TagMismatch!
    ];

    for hot in [false, true] {
        let mut emu = new_a64_emu(hot, &words);
        let sp = emu.isa_info().default_space;

        wr_mem(&mut emu, DATA_ADDR, &[0xaa; 16]);
        emu.mmu_mut().set_mte_enabled(true);

        set_r(&mut emu, "x0", 0x000f);
        set_r(&mut emu, "x2", 0x1234 << 8);
        set_r(&mut emu, "x5", DATA_ADDR);
        set_r(&mut emu, "x6", 0x0010);
        set_r(&mut emu, "x8", DATA_ADDR);
        set_r(&mut emu, "x9", 0xcafe_babe_1234_5678);

        let exit = emu.run(64);
        let expected_bad = get_r(&emu, "x11");
        assert!(
            matches!(
                exit,
                EmuExit::SanitizerTrap {
                    kind: SanitizerKind::TagMismatch,
                    addr,
                    ..
                } if addr == Address::new(sp, expected_bad)
            ),
            "hot={hot} expected TagMismatch, got {exit:?}"
        );

        assert_eq!(get_r(&emu, "x1"), 0x000f);
        assert_eq!(get_r(&emu, "x3"), 0x1234 << 8);
        assert_eq!(mte2::gcr_el1(emu.cpu()), 0x000f);

        let x4 = get_r(&emu, "x4");
        let tag = mte_ptr_tag(x4);
        assert!(tag >= 5, "IRG tag {tag} violated exclude mask 0x001f");
        assert_eq!(mte_strip_tag(x4), DATA_ADDR);
        assert_eq!(get_r(&emu, "x7"), 0x0010 | (1u64 << tag));
        assert_eq!(get_r(&emu, "x8"), mte_tag_ptr(DATA_ADDR, tag));
        assert_eq!(emu.mmu().get_granule_tag(Address::new(sp, DATA_ADDR)), tag);
        assert_eq!(get_r(&emu, "x10"), 0xcafe_babe_1234_5678);
        assert_eq!(
            rd_mem::<8>(&mut emu, mte_tag_ptr(DATA_ADDR + 8, tag)),
            [0; 8]
        );
        assert_eq!(get_r(&emu, "x12"), x4);
    }
}

#[test]
fn mte2_subps_flags_stg_modes_st2g_stgp_and_bulk_ops() {
    let words: [u32; 11] = [
        0x9acb_008e, // subp x14, x4, x11
        0xbacb_008f, // subps x15, x4, x11
        0xd920_1ca4, // stg x4, [x5, #16]!
        0xd920_14a4, // stg x4, [x5], #16
        0xd9a0_08a4, // st2g x4, [x5]
        0xd9e0_28a4, // stz2g x4, [x5, #32]
        0x6980_a889, // stgp x9, x10, [x4, #16]!
        0xa940_388d, // ldp x13, x14, [x4]
        0xd9a0_00a9, // stgm x9, [x5]
        0xd9e0_00aa, // ldgm x10, [x5]
        0xd920_00a4, // stzgm x4, [x5]
    ];

    let mut emu = new_a64_emu(true, &words);
    wr_mem(&mut emu, DATA_ADDR + 64, &[0x55; 32]);
    wr_mem(&mut emu, DATA2_ADDR, &[0x55; 256]);
    emu.mmu_mut().set_mte_enabled(true);

    let bulk_pattern: u64 = 0xfedc_ba98_7654_3210;
    set_r(&mut emu, "x4", mte_tag_ptr(DATA_ADDR, 0x9));
    set_r(&mut emu, "x11", mte_tag_ptr(DATA_ADDR, 0x3));
    set_r(&mut emu, "x5", DATA_ADDR);
    set_r(&mut emu, "x9", bulk_pattern);
    set_r(&mut emu, "x10", 0x1122_3344_5566_7788);

    assert_eq!(emu.run(8), EmuExit::StepLimit);
    assert_eq!(get_r(&emu, "x15"), 0);
    assert_eq!(get_r(&emu, "ZR"), 1);
    assert_eq!(get_r(&emu, "CY"), 1);
    assert_eq!(get_r(&emu, "NG"), 0);
    assert_eq!(get_r(&emu, "OV"), 0);
    assert_eq!(get_r(&emu, "x5"), DATA_ADDR + 32);
    assert_eq!(get_r(&emu, "x4"), mte_tag_ptr(DATA_ADDR + 16, 0x9));
    for off in [16u64, 32, 48, 64, 80] {
        assert_eq!(tag_at(&emu, DATA_ADDR + off), 0x9);
    }
    assert_eq!(
        rd_mem::<32>(&mut emu, mte_tag_ptr(DATA_ADDR + 64, 0x9)),
        [0u8; 32]
    );
    assert_eq!(get_r(&emu, "x13"), bulk_pattern);
    assert_eq!(get_r(&emu, "x14"), 0x1122_3344_5566_7788);

    set_r(&mut emu, "x5", DATA2_ADDR);
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(get_r(&emu, "x10"), bulk_pattern);
    for i in 0..16u64 {
        assert_eq!(tag_at(&emu, DATA2_ADDR + i * 16), i as u8);
    }
    assert!(matches!(emu.run(4), EmuExit::Breakpoint(_)));
    for i in 0..16u64 {
        assert_eq!(tag_at(&emu, DATA2_ADDR + i * 16), 0x9);
    }
    assert_eq!(
        rd_mem::<256>(&mut emu, mte_tag_ptr(DATA2_ADDR, 0x9)),
        [0u8; 256]
    );
}

#[test]
fn audit_sve_xar_mad_ld1s_ldff1_rdffr_sync_and_masks() {
    // 1. SVE2 XAR across .b (#3), .h (#5), .s (#11), and .d (#40, rot >= 33).
    let xar_cases: [(u32, usize, u32); 4] = [
        (0x042d_3420, 1, 3),  // xar z0.b, z0.b, z1.b, #3
        (0x043b_3420, 2, 5),  // xar z0.h, z0.h, z1.h, #5
        (0x0475_3420, 4, 11), // xar z0.s, z0.s, z1.s, #11
        (0x04b8_3420, 8, 40), // xar z0.d, z0.d, z1.d, #40
    ];
    let z0_seed: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(3));
    let z1_seed: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(0xa5));
    for (word, elem, rot) in xar_cases {
        let mut emu = new_a64_emu(true, &[word]);
        wr_z(&mut emu, 0, &z0_seed);
        wr_z(&mut emu, 1, &z1_seed);
        assert!(matches!(emu.run(8), EmuExit::Breakpoint(_)));
        let got = sve::read_z(emu.cpu(), emu.isa_info(), 0);
        match elem {
            1 => assert_eq!(
                &got[..32],
                (0..32)
                    .map(|i| (z0_seed[i] ^ z1_seed[i]).rotate_right(rot))
                    .collect::<Vec<_>>()
                    .as_slice()
            ),
            2 => assert_eq!(
                lanes_u16(&got[..32]),
                lanes_u16(&z0_seed)
                    .into_iter()
                    .zip(lanes_u16(&z1_seed))
                    .map(|(a, b)| (a ^ b).rotate_right(rot))
                    .collect::<Vec<_>>()
            ),
            4 => assert_eq!(
                lanes_u32(&got[..32]),
                lanes_u32(&z0_seed)
                    .into_iter()
                    .zip(lanes_u32(&z1_seed))
                    .map(|(a, b)| (a ^ b).rotate_right(rot))
                    .collect::<Vec<_>>()
            ),
            _ => assert_eq!(
                lanes_u64(&got[..32]),
                lanes_u64(&z0_seed)
                    .into_iter()
                    .zip(lanes_u64(&z1_seed))
                    .map(|(a, b)| (a ^ b).rotate_right(rot))
                    .collect::<Vec<_>>()
            ),
        }
    }

    // 2. SVE MAD / MSB operand order: z0=3, z1=5, z2=100 -> mad=100+3*5=115, msb=100-3*5=85.
    for (op, expected) in [(0x0481_c040u32, 115u32), (0x0481_e040u32, 85u32)] {
        let mut emu = new_a64_emu(true, &[0x2598_e3e0, op]);
        wr_z(&mut emu, 0, &z256_from_u32(&[3; 8]));
        wr_z(&mut emu, 1, &z256_from_u32(&[5; 8]));
        wr_z(&mut emu, 2, &z256_from_u32(&[100; 8]));
        assert!(matches!(emu.run(8), EmuExit::Breakpoint(_)));
        assert_eq!(z_u32(&emu, 0), vec![expected; 8]);
    }

    // 3. SVE signed loads ld1sw {z0.d} (dtype=4) and ld1sh {z0.d} (dtype=8).
    let mut ld_emu = new_a64_emu(true, &[0x25d8_e3e0, 0xa480_a020, 0xa500_a041]);
    let i32s: [i32; 4] = [-1, -100_000, 42, i32::MIN];
    let i16s: [i16; 4] = [-1, -1234, 77, i16::MIN];
    wr_mem(
        &mut ld_emu,
        DATA_ADDR,
        &i32s
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    wr_mem(
        &mut ld_emu,
        DATA2_ADDR,
        &i16s
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    set_r(&mut ld_emu, "x1", DATA_ADDR);
    set_r(&mut ld_emu, "x2", DATA2_ADDR);
    assert!(matches!(ld_emu.run(16), EmuExit::Breakpoint(_)));
    assert_eq!(
        lanes_i64(&sve::read_z(ld_emu.cpu(), ld_emu.isa_info(), 0)[..32]),
        i32s.iter().map(|&v| i64::from(v)).collect::<Vec<_>>()
    );
    assert_eq!(
        lanes_i64(&sve::read_z(ld_emu.cpu(), ld_emu.isa_info(), 1)[..32]),
        i16s.iter().map(|&v| i64::from(v)).collect::<Vec<_>>()
    );

    // 4. LDFF1W: faulting on the FIRST ACTIVE lane (lane 1 when lane 0 is inactive) MUST trap!
    let ff_words: [u32; 6] = [
        0x2598_e3e0, // ptrue p0.s, all
        0x2598_e041, // ptrue p1.s, vl2
        0x2598_e022, // ptrue p2.s, vl1
        0x2502_4033, // bic p3.b, p0/z, p1.b, p2.b -> only lane 1 active!
        0x252c_9000, // setffr
        0xa55f_6c00, // ldff1w {z0.s}, p3/z, [x0]
    ];
    let mut ff_emu = new_a64_emu(true, &ff_words);
    set_r(&mut ff_emu, "x0", DATA_ADDR + PAGE_BYTES - 4); // lane 0 mapped, lane 1 unmapped!
    assert!(matches!(
        ff_emu.run(16),
        EmuExit::MemFault {
            kind: MemFaultKind::Unmapped,
            ..
        }
    ));

    // 5. Predicated RDFFR / RDFFRS masking & PredTest NZCV flags.
    let rdffr_words: [u32; 7] = [
        0x252c_9000, // setffr
        0x2598_e041, // ptrue p1.s, vl2 -> p1[0]=0x11, rest 0
        0x2518_f020, // rdffr p0.b, p1/z
        0x2558_f022, // rdffrs p2.b, p1/z -> all active in p1 true => N=1, Z=0, C=0
        0x2558_f025, // rdffrs p5.b, p1/z (after partial ffr=[0x01]) => N=1, Z=0, C=1
        0x2518_e403, // pfalse p3.b
        0x2558_f064, // rdffrs p4.b, p3/z => N=0, Z=1, C=1
    ];
    let mut rf_emu = new_a64_emu(true, &rdffr_words);
    assert_eq!(rf_emu.run(4), EmuExit::StepLimit);
    assert_eq!(&sve::read_p(rf_emu.cpu(), 0)[..4], &[0x11, 0, 0, 0]);
    assert_eq!(&sve::read_p(rf_emu.cpu(), 2)[..4], &[0x11, 0, 0, 0]);
    assert_eq!(nzc(&rf_emu), (1, 0, 0));
    let rf_isa = rf_emu.isa_info().clone();
    sve::write_ffr(rf_emu.cpu_mut(), &rf_isa, &[0x01, 0, 0, 0]);
    assert_eq!(rf_emu.run(1), EmuExit::StepLimit);
    assert_eq!(&sve::read_p(rf_emu.cpu(), 5)[..4], &[0x01, 0, 0, 0]);
    assert_eq!(nzc(&rf_emu), (1, 0, 1));
    assert!(matches!(rf_emu.run(8), EmuExit::Breakpoint(_)));
    assert_eq!(&sve::read_p(rf_emu.cpu(), 4)[..4], &[0, 0, 0, 0]);
    assert_eq!(nzc(&rf_emu), (0, 1, 1));

    // 6. NEON write to Q0 must zero upper Z0[255:128] on subsequent SVE read.
    let mut sync_emu = new_a64_emu(false, &[0x4f00_04e0, 0x04a0_0001]); // movi v0.4s,#7; add z1.s,z0.s,z0.s
    wr_z(&mut sync_emu, 0, &z256_from_u32(&[1, 2, 3, 4, 5, 6, 7, 8]));
    assert!(matches!(sync_emu.run(8), EmuExit::Breakpoint(_)));
    assert_eq!(z_u32(&sync_emu, 1), vec![14, 14, 14, 14, 0, 0, 0, 0]);
    assert_eq!(z_u32(&sync_emu, 0), vec![7, 7, 7, 7, 0, 0, 0, 0]);

    let mut sync2 = new_a64_emu(true, &[0x04a0_0001]);
    let s2_isa = sync2.isa_info().clone();
    wr_z(&mut sync2, 0, &z256_from_u32(&[1, 2, 3, 4, 9, 9, 9, 9]));
    let q_bytes: Vec<u8> = [10u32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    sync2
        .cpu_mut()
        .set_reg_value(&s2_isa, "q0", &Value::from_le_bytes(&q_bytes).expect("q0"))
        .expect("set q0");
    assert!(matches!(sync2.run(8), EmuExit::Breakpoint(_)));
    assert_eq!(z_u32(&sync2, 1), vec![20, 40, 60, 80, 0, 0, 0, 0]);
    assert_eq!(z_u32(&sync2, 0), vec![10, 20, 30, 40, 0, 0, 0, 0]);

    // 9. Over-broad SVE masks: SQINCW, UQINCW, and wide-element CMPEQ z.s, z.d MUST NOT match SVE pre-decoder.
    for hot in [false, true] {
        let isa = load_a64(hot);
        let sp = isa.info().default_space;
        let ctx = isa.info().default_context;
        let sve_id = isa
            .info()
            .user_ops
            .iter()
            .position(|n| n == "aarch64_sve_exec")
            .expect("sve userop") as u64;
        for bad_word in [0x04b0_f3e0u32, 0x04b0_f7e0, 0x2481_2400] {
            if hot {
                assert!(
                    isa.decode_hot_only(Address::new(sp, CODE_ADDR), &bad_word.to_le_bytes(), ctx)
                        .is_none(),
                    "word {bad_word:#010x} must not match hot SVE pre-decoder"
                );
            }
            if let Ok(inst) = isa.decode(Address::new(sp, CODE_ADDR), &bad_word.to_le_bytes(), ctx)
            {
                assert!(
                    !inst.ops.iter().any(|op| {
                        op.op == PcodeOp::CallOther
                            && (op.user_op.is_some_and(|u| u64::from(u.0) == sve_id)
                                || op.inputs.first().is_some_and(|v| v.offset == sve_id))
                    }),
                    "hot={hot} word {bad_word:#010x} unexpectedly dispatched to aarch64_sve_exec"
                );
            }
        }
    }
}

#[test]
fn audit_avx512_scalar_narrow_bcast_vl_and_sae_rounding() {
    // 7a. EVEX scalar VMOVSS (pp=2) must fail closed (UnmodeledOp), not run as packed VMOVUPS.
    let mut sc = new_x64_emu(true, &[0x62, 0xf1, 0x7e, 0x09, 0x10, 0xd1]);
    assert!(matches!(sc.run(4), EmuExit::UnmodeledOp { .. }));

    // 7b. 128-bit narrowing converts with merging mask zero DEST[511:64] while merging DEST[63:0].
    for (insn, want_lane0) in [
        ([0x62u8, 0xf1, 0xfd, 0x09, 0x5a, 0xc8], 1.5f32.to_bits()),
        ([0x62u8, 0xf1, 0xff, 0x09, 0xe6, 0xc8], 2u32),
    ] {
        let mut emu = new_x64_emu(true, &insn);
        wr_zmm(
            &mut emu,
            0,
            &zmm_from_f64(&[1.5, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        );
        wr_zmm(&mut emu, 1, &zmm_from_u32(&[0xaaaa_aaaa; 16]));
        wr_k(&mut emu, 1, 0b01);
        assert!(matches!(emu.run(8), EmuExit::Breakpoint(_)));
        let got = zmm_u32(&emu, 1);
        assert_eq!(got[0], want_lane0);
        assert_eq!(got[1], 0xaaaa_aaaa);
        assert_eq!(&got[2..16], &[0u32; 14]);
    }

    // 7c. VBROADCASTF32X2 (0x19) & VBROADCASTI32X2 (0x59) honor 32-bit mask granularity!
    for op in [0x19u8, 0x59u8] {
        let mut emu = new_x64_emu(true, &[0x62, 0xf2, 0x7d, 0xc9, op, 0xc8]);
        let mut src = [0u32; 16];
        src[0] = 111;
        src[1] = 222;
        wr_zmm(&mut emu, 0, &zmm_from_u32(&src));
        wr_k(&mut emu, 1, 0b0000_0000_0000_0101);
        assert!(matches!(emu.run(8), EmuExit::Breakpoint(_)));
        let got = zmm_u32(&emu, 1);
        assert_eq!(&got[..4], &[111, 0, 111, 0]);
        assert_eq!(&got[4..16], &[0; 12]);
    }

    // 7d. 128-bit VPERMQ (vl=16) must fail closed (UnmodeledOp).
    let mut vp = new_x64_emu(true, &[0x62, 0xf3, 0xfd, 0x08, 0x00, 0xc1, 0xe4]);
    assert!(matches!(vp.run(4), EmuExit::UnmodeledOp { .. }));

    // 7e. Embedded rounding {er} on VADDPS, VADDPD, and VSQRTPS (both rem < 0 and rem > 0!).
    let er_f32 = pack(&[
        &[0x62, 0xf1, 0x7c, 0x38, 0x58, 0xd1], // vaddps {rd-sae}, %zmm1, %zmm0, %zmm2
        &[0x62, 0xf1, 0x7c, 0x58, 0x58, 0xd9], // vaddps {ru-sae}, %zmm1, %zmm0, %zmm3
        &[0x62, 0xf1, 0x7c, 0x78, 0x51, 0xe8], // vsqrtps {rz-sae}, %zmm0, %zmm5
        &[0x62, 0xf1, 0x7c, 0x58, 0x51, 0xf0], // vsqrtps {ru-sae}, %zmm0, %zmm6
    ]);
    let mut er = new_x64_emu(true, &er_f32);
    wr_zmm(&mut er, 0, &zmm_from_f32(&[1.0; 16]));
    wr_zmm(
        &mut er,
        1,
        &zmm_from_f32(&[f32::from_bits(0x3380_0000); 16]),
    );
    assert_eq!(er.run(2), EmuExit::StepLimit);
    assert_eq!(zmm_u32(&er, 2)[0], 0x3f80_0000); // RD: 1.0 + 2^-24 -> 1.0
    assert_eq!(zmm_u32(&er, 3)[0], 0x3f80_0001); // RU: 1.0 + 2^-24 -> 1.0 + 2^-23

    let mut sq_in = [2.0f32; 16];
    sq_in[1] = 5.0; // sqrt(2): r^2 < 2 (RU rounds up); sqrt(5): r^2 > 5 (RZ rounds down)!
    wr_zmm(&mut er, 0, &zmm_from_f32(&sq_in));
    assert!(matches!(er.run(4), EmuExit::Breakpoint(_)));
    assert_eq!(zmm_u32(&er, 5)[0], 0x3fb5_04f3);
    assert_eq!(zmm_u32(&er, 6)[0], 0x3fb5_04f4);
    assert_eq!(zmm_u32(&er, 5)[1], 0x400f_1bbc);
    assert_eq!(zmm_u32(&er, 6)[1], 0x400f_1bbd);

    let mut er64 = new_x64_emu(true, &[0x62, 0xf1, 0xfd, 0x38, 0x58, 0xe1]);
    wr_zmm(&mut er64, 0, &zmm_from_f64(&[1.0; 8]));
    wr_zmm(
        &mut er64,
        1,
        &zmm_from_f64(&[f64::from_bits(0x3ca0_0000_0000_0000); 8]),
    );
    assert!(matches!(er64.run(4), EmuExit::Breakpoint(_)));
    assert_eq!(zmm_f64(&er64, 4)[0].to_bits(), 0x3ff0_0000_0000_0000);
}

#[test]
fn audit_mte2_misaligned_stg_and_stgp() {
    // 8. MTE2 STG & STGP must reject non-16-byte-aligned addresses with MemFaultKind::Misaligned.
    for (word, off) in [(0xd920_08a4u32, 4u64), (0x6900_28a9u32, 8u64)] {
        let mut emu = new_a64_emu(true, &[word]);
        let sp = emu.isa_info().default_space;
        emu.mmu_mut()
            .set_granule_tag(Address::new(sp, DATA_ADDR), 16, 0x5);
        set_r(&mut emu, "x4", mte_tag_ptr(DATA_ADDR, 0xa));
        set_r(&mut emu, "x5", mte_tag_ptr(DATA_ADDR + off, 0xa));
        set_r(&mut emu, "x9", 0x1111);
        set_r(&mut emu, "x10", 0x2222);
        assert!(matches!(
            emu.run(4),
            EmuExit::MemFault {
                kind: MemFaultKind::Misaligned,
                ..
            }
        ));
        assert_eq!(tag_at(&emu, DATA_ADDR), 0x5);
    }
}
