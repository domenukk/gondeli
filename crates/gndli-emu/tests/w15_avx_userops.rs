//! Unit and real-ISA (`x86-64.sla`) tests for AVX (128-bit), AVX2 (256-bit), SSSE3/SSE4,
//! F16C, `MXCSR`, `CPUID` v3 consistency, `XGETBV` (`xinuse`), VEX upper-zeroing, and masked stores.

#![cfg(not(target_arch = "wasm32"))]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use gndli_core::Address;
use gndli_emu::{
    CpuState, DefaultUserOpHandler, EmuExit, Emulator, FidelityTracker, PagePerm, RoundingMode,
    SoftMmu, UserOpContext, UserOpHandler, UserOpOutcome, Value,
};
use gndli_sleigh::{CompiledIsa, ExecutionFidelity, IsaInfo, LanguageRegistry, UserOpId};

const CODE_ADDR: u64 = 0x10_000;
const DATA_ADDR: u64 = 0x20_000;

fn load_x64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let isa = reg
            .load_language("x86:LE:64:default", Some("gcc"))
            .expect("load");
        Arc::new(isa)
    }))
}

fn v16(lo: u64, hi: u64) -> Value {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&lo.to_le_bytes());
    b[8..].copy_from_slice(&hi.to_le_bytes());
    Value::from_le_bytes(&b).expect("v16")
}

fn v32(q0: u64, q1: u64, q2: u64, q3: u64) -> Value {
    let mut b = [0u8; 32];
    b[0..8].copy_from_slice(&q0.to_le_bytes());
    b[8..16].copy_from_slice(&q1.to_le_bytes());
    b[16..24].copy_from_slice(&q2.to_le_bytes());
    b[24..32].copy_from_slice(&q3.to_le_bytes());
    Value::from_le_bytes(&b).expect("v32")
}

fn imm(v: u8) -> Value {
    Value::from_u64(u64::from(v), 1)
}

struct Harness<'a> {
    isa: &'a IsaInfo,
    cpu: CpuState,
}

impl<'a> Harness<'a> {
    fn new(isa: &'a IsaInfo) -> Self {
        Self {
            isa,
            cpu: CpuState::new(isa),
        }
    }

    fn raw(
        &mut self,
        name: &str,
        args: &[Value],
        out: Option<u8>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let mut mmu = SoftMmu::new();
        let mut fid = FidelityTracker::default();
        let mut h = DefaultUserOpHandler;
        let mut ctx = UserOpContext {
            cpu: &mut self.cpu,
            mmu: &mut mmu,
            isa: self.isa,
            addr: Address::new(self.isa.default_space, CODE_ADDR),
            next_addr: Address::new(self.isa.default_space, CODE_ADDR + 4),
            syscalls: None,
            nondet: None,
            fidelity: &mut fid,
            arg_varnodes: &[],
        };
        let res = h.handle(UserOpId(1), name, args, out, &mut ctx);
        if res.is_ok() && name != "xgetbv" && name != "xinuse" {
            assert_eq!(fid.worst_fidelity(), Some(ExecutionFidelity::Architectural));
        }
        res
    }

    fn op(&mut self, name: &str, args: &[Value], out: u8) -> Value {
        match self.raw(name, args, Some(out)).expect(name) {
            UserOpOutcome::Continue(Some(val)) => val,
            other => panic!("{name}: unexpected {other:?}"),
        }
    }
}

fn write_zmm(emu: &mut Emulator, name: &str, bytes: &[u8]) {
    let vn = emu.isa_info().registers.varnode_by_name(name).expect(name);
    let mut buf = [0u8; 64];
    let n = bytes.len().min(vn.size as usize);
    buf[..n].copy_from_slice(&bytes[..n]);
    let val = Value::from_le_bytes(&buf[..vn.size as usize]).expect("val");
    emu.cpu_mut().write_varnode(vn, &val).expect("write zmm");
}

fn read_reg(emu: &Emulator, name: &str) -> Vec<u8> {
    let vn = emu.isa_info().registers.varnode_by_name(name).expect(name);
    emu.cpu()
        .read_varnode(vn)
        .expect(name)
        .as_le_bytes()
        .to_vec()
}

fn run_code(isa: Arc<CompiledIsa>, code: &[u8], setup: impl FnOnce(&mut Emulator)) -> Emulator {
    let sp = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    let rwx = PagePerm::RWX | PagePerm::INIT;
    let rw = PagePerm::RW | PagePerm::INIT;
    emu.mmu_mut()
        .map_range(Address::new(sp, CODE_ADDR), 0x1000, rwx)
        .expect("map code");
    emu.mmu_mut()
        .map_range(Address::new(sp, DATA_ADDR), 0x1000, rw)
        .expect("map data");
    emu.mmu_mut()
        .write_bytes(Address::new(sp, CODE_ADDR), code)
        .expect("write code");
    emu.set_pc(Address::new(sp, CODE_ADDR));
    setup(&mut emu);
    let exit = emu.run(64);
    assert_eq!(
        exit,
        EmuExit::Halted,
        "exit={exit} pc={:#x}",
        emu.pc().offset
    );
    emu
}

#[test]
fn avx2_inlane_unpack_pack_align_shuffle_and_blend() {
    let compiled = load_x64();
    let mut r = Harness::new(compiled.info());
    let (a0, a1, a2, a3) = (
        0x0706_0504_0302_0100,
        0x0f0e_0d0c_0b0a_0908,
        0x1716_1514_1312_1110,
        0x1f1e_1d1c_1b1a_1918,
    );
    let (b0, b1, b2, b3) = (
        0x8786_8584_8382_8180,
        0x8f8e_8d8c_8b8a_8988,
        0x9796_9594_9392_9190,
        0x9f9e_9d9c_9b9a_9998,
    );
    let (a, b) = (v32(a0, a1, a2, a3), v32(b0, b1, b2, b3));

    assert_eq!(r.op("vpunpcklqdq_avx2", &[a, b], 32), v32(a0, b0, a2, b2));
    assert_eq!(r.op("vpunpckhqdq_avx2", &[a, b], 32), v32(a1, b1, a3, b3));
    assert_eq!(
        r.op("vpunpcklqdq_avx", &[v16(0x11, 0x22), v16(0x33, 0x44)], 16),
        v16(0x11, 0x33)
    );

    let mut ctl = [0u8; 32];
    for (i, slot) in ctl.iter_mut().enumerate() {
        *slot = if i % 2 == 0 {
            (15 - (i % 16)) as u8
        } else {
            0x80
        };
    }
    let shuf = r.op(
        "vpshufb_avx2",
        &[a, Value::from_le_bytes(&ctl).expect("c")],
        32,
    );
    assert_eq!([shuf.as_le_bytes()[0], shuf.as_le_bytes()[1]], [0x0f, 0x00]);
    assert_eq!(
        [shuf.as_le_bytes()[16], shuf.as_le_bytes()[17]],
        [0x1f, 0x00]
    );

    assert_eq!(r.op("vpsrldq_avx2", &[a, imm(8)], 32), v32(a1, 0, a3, 0));
    assert_eq!(r.op("vpslldq_avx2", &[a, imm(8)], 32), v32(0, a0, 0, a2));
    assert_eq!(
        r.op("vpalignr_avx2", &[a, b, imm(8)], 32),
        v32(b1, a0, b3, a2)
    );

    let pa = v32(
        0x0001_0000_ffff_ffff,
        0x0000_1234_0000_0005,
        0x8000_0000_7fff_ffff,
        0x0000_0002_0000_0001,
    );
    let pb = v32(
        0x0000_000a_0000_0009,
        0x0000_000c_0000_000b,
        0x0000_000e_0000_000d,
        0x0000_0010_0000_000f,
    );
    assert_eq!(
        r.op("vpackusdw_avx2", &[pa, pb], 32),
        v32(
            0x1234_0005_ffff_0000,
            0x000c_000b_000a_0009,
            0x0002_0001_0000_ffff,
            0x0010_000f_000e_000d
        )
    );

    let z = Value::zero(32);
    let ones = Value::from_le_bytes(&[0xff; 32]).expect("ones");
    assert_eq!(
        r.op("vpblendw_avx2", &[z, ones, imm(0x05)], 32),
        v32(0x0000_ffff_0000_ffff, 0, 0x0000_ffff_0000_ffff, 0)
    );
    assert_eq!(
        r.op("vpblendd_avx2", &[z, ones, imm(0x81)], 32),
        v32(0xffff_ffff, 0, 0, 0xffff_ffff_0000_0000)
    );
    assert_eq!(
        r.op("pblendvb", &[v16(0x11, 0), v16(0x22, 0), v16(0x80, 0)], 16),
        v16(0x22, 0)
    );
    assert_eq!(
        r.op(
            "vshufpd_avx",
            &[v32(1, 2, 3, 4), v32(5, 6, 7, 8), imm(0b10_01)],
            32
        ),
        v32(2, 5, 3, 8)
    );
    let s1 = v16(0x0000_0002_0000_0001, 0x0000_0004_0000_0003);
    let s2 = v16(0x0000_0006_0000_0005, 0x0000_0008_0000_0007);
    assert_eq!(
        r.op("vshufps_avx", &[s1, s2, imm(0)], 16),
        v16(0x0000_0001_0000_0001, 0x0000_0005_0000_0005)
    );
}

#[test]
fn avx2_permutes_extends_alu_moves_and_f16c() {
    let compiled = load_x64();
    let mut r = Harness::new(compiled.info());
    let (a, b) = (v32(1, 2, 3, 4), v32(10, 20, 30, 40));

    assert_eq!(
        r.op("vperm2i128_avx2", &[a, b, imm(0x12)], 32),
        v32(10, 20, 3, 4)
    );
    assert_eq!(
        r.op("vperm2f128_avx", &[a, b, imm(0x38)], 32),
        v32(0, 0, 30, 40)
    );
    assert_eq!(
        r.op("vpermq_avx2", &[a, imm(0b00_01_10_11)], 32),
        v32(4, 3, 2, 1)
    );
    assert_eq!(
        r.op("vpermilpd_avx", &[a, v32(2, 0, 0, 2)], 32),
        v32(2, 1, 3, 4)
    );
    assert_eq!(
        r.op("vpermilpd_avx", &[a, imm(0b01_01)], 32),
        v32(2, 1, 4, 3)
    );

    let (mut data_b, mut idx_b) = ([0u8; 32], [0u8; 32]);
    for i in 0..8usize {
        data_b[i * 4..i * 4 + 4].copy_from_slice(&(100 + i as u32).to_le_bytes());
        idx_b[i * 4..i * 4 + 4].copy_from_slice(&(7 - i as u32).to_le_bytes());
    }
    let iv = Value::from_le_bytes(&idx_b).expect("i");
    let dv = Value::from_le_bytes(&data_b).expect("d");
    let perm = r.op("vpermd_avx2", &[iv, dv], 32);
    assert_eq!(
        u32::from_le_bytes(perm.as_le_bytes()[0..4].try_into().expect("4")),
        107
    );
    assert_eq!(
        u32::from_le_bytes(perm.as_le_bytes()[28..32].try_into().expect("4")),
        100
    );

    let sd = v16(0x0000_0002_ffff_ffff, 0x0000_0004_ffff_fffe);
    assert_eq!(
        r.op("vpmovsxdq_avx2", &[sd], 32),
        v32(u64::MAX, 2, u64::MAX - 1, 4)
    );
    assert_eq!(
        r.op("pabsb", &[v16(0x5555, 0), v16(0x80ff, 0)], 16)
            .as_u64()
            & 0xffff,
        0x8001
    );
    assert_eq!(r.op("pavgb", &[imm(250), imm(251)], 1).as_u64(), 251);
    assert_eq!(
        r.op(
            "vpandn_avx",
            &[v16(0x00ff_00ff, 0), v16(0x0f0f_0f0f, 0x55)],
            16
        ),
        v16(0x0f00_0f00, 0x55)
    );
    let hrs = r.op(
        "vpmulhrsw_avx",
        &[v16(0x4000_8000, 0), v16(0x4000_8000, 0)],
        16,
    );
    assert_eq!(hrs.as_u64() & 0xffff_ffff, 0x2000_8000);
    assert_eq!(
        r.op("vpmaddubsw_avx", &[v16(0xffff, 0), v16(0x7f7f, 0)], 16)
            .as_u64()
            & 0xffff,
        0x7fff
    );
    assert_eq!(
        r.op(
            "vpsadbw_avx",
            &[v16(0x0504_0302, 0), v16(0x0203_0405, 0)],
            16
        ),
        v16(8, 0)
    );
    let mp = v16(0x0005_0003_0003_0009, 0x000a_000b_000c_000d);
    assert_eq!(r.op("vphminposuw_avx", &[mp], 16).as_u128(), 0x0001_0003);

    let sv = v16(0xffff_fff0_0000_0003, 0x8000_0000_0000_0001);
    let sc = v16(0x0000_0002_0000_0004, 0x0000_0020_0000_0001);
    assert_eq!(
        r.op("vpsravd_avx2", &[sv, sc], 16),
        v16(0xffff_fffc_0000_0000, 0xffff_ffff_0000_0000)
    );
    assert_eq!(
        r.op("vpsllvd_avx2", &[sv, sc], 16),
        v16(0xffff_ffc0_0000_0030, 0x0000_0000_0000_0002)
    );
    assert_eq!(
        r.op("vpmovmskb_avx", &[v16(0x8000_0080, 1 << 63)], 4)
            .as_u64(),
        0x8009
    );
    assert_eq!(
        r.op("vmovmskps_avx", &[v32(0x8000_0000, 0, 0, 1 << 63)], 4)
            .as_u64(),
        0x81
    );
    assert_eq!(r.op("vmovhlps_avx", &[v16(1, 2), v16(3, 4)], 16), v16(4, 2));
    assert_eq!(r.op("vmovlhps_avx", &[v16(1, 2), v16(3, 4)], 16), v16(1, 3));
    assert_eq!(
        r.op("vmovhps_avx", &[v16(1, 2), Value::from_u64(9, 8)], 16),
        v16(1, 9)
    );
    assert_eq!(r.op("vmovhps_avx", &[v16(1, 9)], 8).as_u64(), 9);
    assert_eq!(
        r.op("vmovlps_avx", &[v16(1, 2), Value::from_u64(7, 8)], 16),
        v16(7, 2)
    );
    assert_eq!(r.op("vmovlps_avx", &[v16(7, 2)], 8).as_u64(), 7);
    assert_eq!(
        r.op("vmovddup_avx", &[v32(1, 2, 3, 4)], 32),
        v32(1, 1, 3, 3)
    );
    let ins_src = v16(0, 0x2222_2222_1111_1111);
    assert_eq!(
        r.op("vinsertps_avx", &[v16(0, 0), ins_src, imm(0x91)], 16),
        v16(0x1111_1111 << 32, 0)
    );
    assert_eq!(
        r.op("vpmaskmovq_avx2", &[v32(u64::MAX, 0, u64::MAX, 0), a], 32),
        v32(1, 0, 3, 0)
    );

    r.cpu.set_reg(r.isa, "OF", 1).expect("of");
    r.cpu.set_reg(r.isa, "SF", 1).expect("sf");
    assert_eq!(
        r.raw("vptest_avx", &[v16(0x0f, 0), v16(0x05, 0)], None)
            .expect("vp"),
        UserOpOutcome::Continue(None)
    );
    assert_eq!(r.cpu.get_reg(r.isa, "ZF").expect("zf"), 0);
    assert_eq!(r.cpu.get_reg(r.isa, "CF").expect("cf"), 1);
    assert_eq!(r.cpu.get_reg(r.isa, "OF").expect("of"), 0);
    assert_eq!(r.cpu.get_reg(r.isa, "SF").expect("sf"), 0);
    assert!(matches!(
        r.raw("xgetbv", &[Value::from_u64(2, 4)], Some(8)),
        Err(EmuExit::HostTrap(_))
    ));

    let h_in = v16(0x0000_3800_c000_3c00, 0);
    let f_out = r.op("vcvtph2ps_f16c", &[h_in], 16);
    let f_lo = u64::from(1.0f32.to_bits()) | (u64::from((-2.0f32).to_bits()) << 32);
    assert_eq!(f_out, v16(f_lo, u64::from(0.5f32.to_bits())));
    assert_eq!(r.op("vcvtps2ph_f16c", &[f_out, imm(0)], 16), h_in);
    let tiny = v16(u64::from(1.000_1f32.to_bits()), 0);
    assert_eq!(r.op("vcvtps2ph_f16c", &[tiny, imm(2)], 8).as_u64(), 0x3c01);
    assert_eq!(r.op("vcvtps2ph_f16c", &[tiny, imm(3)], 8).as_u64(), 0x3c00);
    assert_eq!(
        r.raw("vldmxcsr_avx", &[Value::from_u64(0x5f80, 4)], None)
            .expect("ld"),
        UserOpOutcome::Continue(None)
    );
    assert_eq!(r.cpu.fp.rounding_mode, RoundingMode::TowardPositive);
    assert_eq!(r.op("vcvtps2ph_f16c", &[tiny, imm(4)], 8).as_u64(), 0x3c01);
    assert_eq!(r.op("vstmxcsr_avx", &[], 4).as_u64(), 0x5f80);
}

#[test]
fn real_x86_64_vex_zero_ext_vphsub_vptest_vpmaskmov_xgetbv_and_cpuid_v3() {
    let isa = load_x64();
    let sp = isa.info().default_space;
    let code: &[u8] = &[
        0xc5, 0xf9, 0x72, 0xf1, 0x02, // vpslld xmm0, xmm1, 2
        0xc4, 0xe2, 0x61, 0x05, 0xd4, // vphsubw xmm2, xmm3, xmm4
        0xc5, 0xfd, 0xd7, 0xc5, // vpmovmskb eax, ymm5
        0xc4, 0xe3, 0x79, 0x17, 0xcb, 0x00, // vextractps ebx, xmm1, 0
        0xc4, 0x62, 0xc5, 0x8e, 0x07, // vpmaskmovq [rdi], ymm7, ymm8
        0xc4, 0xe2, 0x7d, 0x17, 0xee, // vptest ymm5, ymm6
        0xf4, // hlt
    ];
    let mut emu = run_code(Arc::clone(&isa), code, |e| {
        write_zmm(e, "ZMM0", &[0xaa; 64]);
        write_zmm(e, "ZMM1", &0x1234_0001u32.to_le_bytes());
        write_zmm(e, "ZMM2", &[0x55; 64]);
        let x3: [u8; 8] = [10, 0, 3, 0, 20, 0, 5, 0];
        let x4: [u8; 4] = [7, 0, 2, 0];
        write_zmm(e, "ZMM3", &x3);
        write_zmm(e, "ZMM4", &x4);
        let (mut y5, mut y6) = ([0u8; 32], [0u8; 32]);
        y5[0] = 0x80;
        y5[16] = 0x80;
        y5[31] = 0x80;
        y6[16] = 0x80;
        write_zmm(e, "ZMM5", &y5);
        write_zmm(e, "ZMM6", &y6);
        e.set_reg("RBX", 0xffff_ffff_0000_0000).expect("rbx");
        let mut y7 = [0xffu8; 32];
        y7[16..24].fill(0);
        write_zmm(e, "ZMM7", &y7);
        write_zmm(e, "ZMM8", &[0x77; 32]);
        let mut mem = [0u8; 32];
        mem[16..24].copy_from_slice(&0xdead_beef_cafe_babeu64.to_le_bytes());
        e.mmu_mut()
            .write_bytes(Address::new(sp, DATA_ADDR), &mem)
            .expect("seed");
        e.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
    });

    let z0 = read_reg(&emu, "ZMM0");
    assert_eq!(
        u32::from_le_bytes(z0[0..4].try_into().expect("4")),
        0x1234_0001u32 << 2
    );
    assert!(z0[16..64].iter().all(|&b| b == 0));

    let z2 = read_reg(&emu, "ZMM2");
    assert_eq!(i16::from_le_bytes(z2[0..2].try_into().expect("2")), 7);
    assert_eq!(i16::from_le_bytes(z2[2..4].try_into().expect("2")), 15);
    assert_eq!(i16::from_le_bytes(z2[8..10].try_into().expect("2")), 5);
    assert!(z2[16..64].iter().all(|&b| b == 0));

    assert_eq!(emu.get_reg("RAX").expect("rax"), 0x8001_0001);
    assert_eq!(emu.get_reg("RBX").expect("rbx"), 0x1234_0001);
    assert_eq!(emu.get_reg("ZF").expect("zf"), 0);
    assert_eq!(emu.get_reg("CF").expect("cf"), 1);

    let mut after = [0u8; 32];
    emu.mmu_mut()
        .read_bytes(Address::new(sp, DATA_ADDR), &mut after)
        .expect("read");
    assert!(after[0..16].iter().all(|&b| b == 0x77));
    assert_eq!(
        u64::from_le_bytes(after[16..24].try_into().expect("8")),
        0xdead_beef_cafe_babe
    );
    assert!(after[24..32].iter().all(|&b| b == 0x77));

    let sys_code: &[u8] = &[
        0x31, 0xc9, 0x0f, 0x01, 0xd0, 0x48, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0xb8, 0x01, 0x00, 0x00,
        0x00, 0x0f, 0xa2, 0x41, 0x89, 0xc8, 0xb8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xc9, 0x0f, 0xa2,
        0x41, 0x89, 0xd9, 0xb8, 0x01, 0x00, 0x00, 0x80, 0x0f, 0xa2, 0x41, 0x89, 0xca, 0xf4,
    ];
    let sys = run_code(isa, sys_code, |e| {
        e.set_reg("RAX", 0xffff_ffff_0000_0000).expect("rax");
        e.set_reg("RDX", 0xffff_ffff_0000_0000).expect("rdx");
    });
    assert_eq!(sys.get_reg("RSI").expect("xcr0 lo"), 0x7);
    assert_eq!(sys.get_reg("RDI").expect("xcr0 hi"), 0x0);
    let want_ecx: u32 = 0x3cd8_3201;
    assert_eq!((sys.get_reg("R8").expect("r8") as u32) & want_ecx, want_ecx);
    let leaf7_ebx = sys.get_reg("R9").expect("r9") as u32;
    assert_eq!(leaf7_ebx & 0x128, 0x128);
    assert_eq!(leaf7_ebx & (1 << 16), 0);
    assert_eq!((sys.get_reg("R10").expect("r10") as u32) & 0x21, 0x21);
}
