//! Unit and real-ISA (`x86-64.sla`) tests for SSE4.1/AVX rounding, FP ALU/min/max/sqrt/rcp/
//! rsqrt/horiz/addsub/dp, all 32 `vcmp*` predicates, `vcvt*` conversions & overflow sentinels,
//! Ghidra 12.2 scalar VEX & FMA3 quirk fixups, AVX2 gathers, SSE4.2 (`crc32`/`pcmp*str*`),
//! `mpsadbw`, and `xsave`/`xrstor`.

#![forbid(unsafe_code)]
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
const PAGE_BYTES: u64 = 0x1000;
const STEP_BUDGET: u64 = 128;
const XMM_LEN: usize = 16;
const YMM_LEN: usize = 32;
const ZMM_LEN: usize = 64;
const SENT: u64 = 0xdead_beef_cafe_babe;
const IND32: u32 = 0x8000_0000;
const IND64: u64 = 0x8000_0000_0000_0000;
const QNAN_F32_A: u32 = 0x7fc0_0001;
const QNAN_F32_B: u32 = 0x7fc0_0002;
const SNAN_F64: u64 = 0x7ff0_0000_0000_0007;
const QNAN_F64_A: u64 = 0x7ff8_0000_0000_0007;
const QNAN_F64_B: u64 = 0x7ff8_0000_0000_0009;
const NZ32: u32 = 0x8000_0000;
const NZ64: u64 = 0x8000_0000_0000_0000;
const CRC32C_CHECK: u32 = 0xe306_9283;
const MXCSR_FLOOR: u32 = 0x3f80;
const MXCSR_CEIL: u32 = 0x5f80;
const XSAVE_BYTES: usize = 0x400;
const XSAVE_ALL: u128 = 0x7;

fn load_x64() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan") > 0);
        Arc::new(
            reg.load_language("x86:LE:64:default", Some("gcc"))
                .expect("load"),
        )
    }))
}

fn vb(b: &[u8]) -> Value {
    Value::from_le_bytes(b).expect("val")
}

fn u32v(vals: &[u32]) -> Value {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    vb(&b)
}

fn f32v(vals: &[f32]) -> Value {
    let bits: Vec<u32> = vals.iter().map(|v| v.to_bits()).collect();
    u32v(&bits)
}

fn u64v(vals: &[u64]) -> Value {
    let mut b = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    vb(&b)
}

fn f64v(vals: &[f64]) -> Value {
    let bits: Vec<u64> = vals.iter().map(|v| v.to_bits()).collect();
    u64v(&bits)
}

fn as_u32(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn as_u64(b: &[u8]) -> Vec<u64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect()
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
    fn op(&mut self, name: &str, args: &[Value], out: u8) -> Value {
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
        let res = h
            .handle(UserOpId(1), name, args, Some(out), &mut ctx)
            .expect(name);
        assert_eq!(fid.worst_fidelity(), Some(ExecutionFidelity::Architectural));
        match res {
            UserOpOutcome::Continue(Some(v)) => v,
            other => panic!("{name}: {other:?}"),
        }
    }
    fn chk_u32(&mut self, name: &str, args: &[Value], want: &[u32]) {
        assert_eq!(
            self.op(name, args, (want.len() * 4) as u8),
            u32v(want),
            "{name}"
        );
    }
    fn chk_f32(&mut self, name: &str, args: &[Value], want: &[f32]) {
        assert_eq!(
            self.op(name, args, (want.len() * 4) as u8),
            f32v(want),
            "{name}"
        );
    }
    fn chk_u64(&mut self, name: &str, args: &[Value], want: &[u64]) {
        assert_eq!(
            self.op(name, args, (want.len() * 8) as u8),
            u64v(want),
            "{name}"
        );
    }
    fn chk_f64(&mut self, name: &str, args: &[Value], want: &[f64]) {
        assert_eq!(
            self.op(name, args, (want.len() * 8) as u8),
            f64v(want),
            "{name}"
        );
    }
}

fn wz(e: &mut Emulator, name: &str, bytes: &[u8]) {
    let vn = e.isa_info().registers.varnode_by_name(name).expect(name);
    let mut buf = [0u8; ZMM_LEN];
    let n = bytes.len().min(vn.size as usize);
    buf[..n].copy_from_slice(&bytes[..n]);
    e.cpu_mut()
        .write_varnode(vn, &vb(&buf[..vn.size as usize]))
        .expect("wz");
}

fn rr(e: &Emulator, name: &str) -> Vec<u8> {
    let vn = e.isa_info().registers.varnode_by_name(name).expect(name);
    e.cpu().read_varnode(vn).expect(name).as_le_bytes().to_vec()
}

fn run(isa: Arc<CompiledIsa>, code: &[u8], setup: impl FnOnce(&mut Emulator)) -> Emulator {
    let sp = isa.info().default_space;
    let mut e = Emulator::from_compiled_isa(isa);
    e.mmu_mut()
        .map_range(
            Address::new(sp, CODE_ADDR),
            PAGE_BYTES,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("c");
    e.mmu_mut()
        .map_range(
            Address::new(sp, DATA_ADDR),
            PAGE_BYTES * 2,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("d");
    e.mmu_mut()
        .write_bytes(Address::new(sp, CODE_ADDR), code)
        .expect("wc");
    e.set_pc(Address::new(sp, CODE_ADDR));
    setup(&mut e);
    assert_eq!(
        e.run(STEP_BUDGET),
        EmuExit::Halted,
        "pc={:#x}",
        e.pc().offset
    );
    e
}

#[test]
fn rounding_alu_minmax_horiz_dp_and_vcvt() {
    let isa = load_x64();
    let mut h = Harness::new(isa.info());
    let dst = u64v(&[0, SENT]);
    let src = f64v(&[-2.5, 9.0]);
    for (mode, want) in [(0u8, -2.0f64), (1, -3.0), (2, -2.0), (3, -2.0)] {
        h.chk_u64("roundsd", &[dst, src, imm(mode)], &[want.to_bits(), SENT]);
    }
    let nh = f64v(&[-0.5, 0.0]);
    for mode in [0u8, 2, 3] {
        h.chk_u64("vroundsd_avx", &[dst, nh, imm(mode)], &[NZ64, SENT]);
    }
    let sn = u64v(&[SNAN_F64, 0]);
    h.chk_u64("vroundsd_avx", &[dst, sn, imm(0)], &[QNAN_F64_A, SENT]);
    h.cpu.fp.rounding_mode = RoundingMode::TowardNegative;
    let pin = f32v(&[1.25, -1.25, -0.0, 2.5]);
    let w_fl = [
        1.0f32.to_bits(),
        (-2.0f32).to_bits(),
        NZ32,
        2.0f32.to_bits(),
    ];
    let w_ce = [
        2.0f32.to_bits(),
        (-1.0f32).to_bits(),
        NZ32,
        3.0f32.to_bits(),
    ];
    h.chk_u32("vroundps_avx", &[pin, imm(4)], &w_fl);
    h.chk_u32("roundps", &[u32v(&[9; 4]), pin, imm(2)], &w_ce);
    let m32 = Value::from_u64(u64::from((-1.75f32).to_bits()), 4);
    h.chk_u32(
        "roundss",
        &[u32v(&[0, 1, 2, 3]), m32, imm(3)],
        &[(-1.0f32).to_bits(), 1, 2, 3],
    );
    h.chk_f64(
        "vroundpd_avx",
        &[f64v(&[1.5, 2.5, -1.5, -2.5]), imm(0)],
        &[2.0, 2.0, -2.0, -2.0],
    );
    h.cpu.fp.rounding_mode = RoundingMode::NearestTiesToEven;

    let a = f32v(&[1.0, 2.0, 3.0, 4.0]);
    let b = f32v(&[5.0, 6.0, 7.0, 8.0]);
    h.chk_f32("vsubps_avx", &[b, a], &[4.0; 4]);
    let d1 = f32v(&[10.0, 9.0, 8.0, 4.0]);
    let d2 = f32v(&[2.0, 3.0, 4.0, 2.0]);
    h.chk_f32("vdivps_avx", &[d1, d2], &[5.0, 3.0, 2.0, 2.0]);
    h.chk_f64("vsqrtpd_avx", &[f64v(&[4.0, 9.0])], &[2.0, 3.0]);
    let z4 = u32v(&[0; 4]);
    let sq4 = f32v(&[1.0, 4.0, 9.0, 16.0]);
    h.chk_f32("sqrtps", &[z4, sq4], &[1.0, 2.0, 3.0, 4.0]);
    let r_a = u32v(&[0, 7, 8, 9]);
    let r_b = f32v(&[4.0, 0.0, 0.0, 0.0]);
    let rcp = h.op("vrcpss_avx", &[r_a, r_b], 16);
    assert!((f32::from_bits(as_u32(rcp.as_le_bytes())[0]) - 0.25).abs() < 1e-6);
    let rsq = &[u32v(&[0, 5, 6, 7]), u32v(&[NZ32, 0, 0, 0])];
    h.chk_u32("rsqrtss", rsq, &[f32::NEG_INFINITY.to_bits(), 5, 6, 7]);

    let lhs = u32v(&[0, NZ32, QNAN_F32_A, 1.0f32.to_bits()]);
    let rhs = u32v(&[NZ32, 0, 2.0f32.to_bits(), QNAN_F32_B]);
    assert_eq!(h.op("vminps_avx", &[lhs, rhs], 16), rhs);
    assert_eq!(h.op("vmaxps_avx", &[lhs, rhs], 16), rhs);
    assert_eq!(h.op("minps", &[lhs, rhs], 16), rhs);
    let nq = &[u64v(&[QNAN_F64_A, SENT]), u64v(&[QNAN_F64_B, 0])];
    h.chk_u64("vmaxsd_avx", nq, &[QNAN_F64_B, SENT]);
    h.chk_f32("vhaddps_avx", &[a, b], &[3.0, 7.0, 11.0, 15.0]);
    h.chk_f32("vhsubps_avx", &[a, b], &[-1.0; 4]);
    let hs = &[f64v(&[10.0, 3.0]), f64v(&[2.0, 9.0])];
    h.chk_f64("vhsubpd_avx", hs, &[7.0, -7.0]);
    h.chk_f32("vaddsubps_avx", &[a, b], &[-4.0, 8.0, -4.0, 12.0]);
    h.chk_f32("dpps", &[a, b, imm(0xf5)], &[70.0, 0.0, 70.0, 0.0]);
    let dp = &[f64v(&[3.0, 4.0]), f64v(&[5.0, 6.0]), imm(0x31)];
    h.chk_f64("vdppd_avx", dp, &[39.0, 0.0]);

    let c1 = f64v(&[1.5, -3.25]);
    h.chk_f32("vcvtpd2ps_avx", &[c1], &[1.5, -3.25, 0.0, 0.0]);
    let c2 = f64v(&[1.0, 2.0, 3.0, 4.0]);
    h.chk_f32("vcvtpd2ps_avx", &[c2], &[1.0, 2.0, 3.0, 4.0]);
    let c3 = f32v(&[1.5, -2.5, 3.5, 4.5]);
    h.chk_f64("vcvtps2pd_avx", &[c3], &[1.5, -2.5, 3.5, 4.5]);
    let c4 = u32v(&[(-5i32) as u32, 42, 0, 100]);
    h.chk_f32("vcvtdq2ps_avx", &[c4], &[-5.0, 42.0, 0.0, 100.0]);
    let c5 = u32v(&[(-7i32) as u32, 123, 0, 0]);
    h.chk_f64("vcvtdq2pd_avx", &[c5], &[-7.0, 123.0]);
    let c6 = f32v(&[2.5, 3.5, 1e20, f32::NAN]);
    h.chk_u32("vcvtps2dq_avx", &[c6], &[2, 4, IND32, IND32]);
    let c7 = f64v(&[f64::INFINITY, -2147483648.0]);
    h.chk_u32("vcvtpd2dq_avx", &[c7], &[IND32, IND32, 0, 0]);
}

#[test]
fn vcmp_all_32_predicates_and_legacy_cmp() {
    let isa = load_x64();
    let mut h = Harness::new(isa.info());
    let lt_t = [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1];
    let eq_t = [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1];
    let gt_t = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
    let un_t = [0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1];
    for pred in 0u8..32 {
        let i = usize::from(pred & 0xf);
        let mut chk = |x: u64, y: u64, want: u8| {
            let out = as_u64(
                h.op(
                    "vcmpsd_avx",
                    &[u64v(&[x, SENT]), u64v(&[y, 0]), imm(pred)],
                    16,
                )
                .as_le_bytes(),
            );
            assert_eq!(out[1], SENT, "pred={pred}");
            assert_eq!(u8::from(out[0] == u64::MAX), want, "pred={pred}");
        };
        chk(1.0f64.to_bits(), 2.0f64.to_bits(), lt_t[i]);
        chk(2.0f64.to_bits(), 2.0f64.to_bits(), eq_t[i]);
        chk(3.0f64.to_bits(), 2.0f64.to_bits(), gt_t[i]);
        chk(QNAN_F64_A, 2.0f64.to_bits(), un_t[i]);
    }
    let a = Value::from_u64(u64::from(QNAN_F32_A), 4);
    let b = Value::from_u64(u64::from(1.0f32.to_bits()), 4);
    assert_eq!(h.op("cmpss", &[a, b, imm(8)], 4).as_u64(), 0);
}

#[test]
fn real_x64_rounding_quirks_vcvt_and_fma3() {
    let isa = load_x64();
    let sp = isa.info().default_space;
    let rcode: &[u8] = &[
        0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x01, 0x66, 0x0f, 0x3a, 0x0b, 0xd1, 0x02, 0x66, 0x0f, 0x3a,
        0x0b, 0x1f, 0x03, 0xc4, 0xe3, 0x41, 0x0b, 0xf1, 0x01, 0xc4, 0x43, 0x7d, 0x09, 0xd3, 0x04,
        0xf4,
    ];
    let re = run(Arc::clone(&isa), rcode, |e| {
        wz(e, "ZMM0", u64v(&[0, SENT]).as_le_bytes());
        wz(e, "ZMM1", f64v(&[-2.75, 0.0]).as_le_bytes());
        wz(e, "ZMM6", &[0xaa; ZMM_LEN]);
        wz(e, "ZMM7", u64v(&[0, SENT]).as_le_bytes());
        wz(e, "ZMM10", &[0x55; ZMM_LEN]);
        wz(e, "ZMM11", f64v(&[1.2, -1.2, 3.8, -3.8]).as_le_bytes());
        e.cpu_mut().fp.rounding_mode = RoundingMode::TowardPositive;
        e.mmu_mut()
            .write_bytes(
                Address::new(sp, DATA_ADDR),
                &(-4.9f64).to_bits().to_le_bytes(),
            )
            .expect("w");
        e.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
    });
    assert_eq!(as_u64(&rr(&re, "XMM0")), [(-3.0f64).to_bits(), SENT]);
    assert_eq!(as_u64(&rr(&re, "XMM2"))[0], (-2.0f64).to_bits());
    assert_eq!(as_u64(&rr(&re, "XMM3"))[0], (-4.0f64).to_bits());
    let z6 = rr(&re, "ZMM6");
    assert_eq!(as_u64(&z6[..XMM_LEN]), [(-3.0f64).to_bits(), SENT]);
    assert!(z6[XMM_LEN..].iter().all(|&b| b == 0));
    let z10 = rr(&re, "ZMM10");
    assert_eq!(
        as_u64(&z10[..YMM_LEN]),
        as_u64(f64v(&[2.0, -1.0, 4.0, -3.0]).as_le_bytes())
    );
    assert!(z10[YMM_LEN..].iter().all(|&b| b == 0));

    let qcode: &[u8] = &[
        0xc5, 0xf3, 0x51, 0xc2, 0xc5, 0xdb, 0x51, 0x1f, 0xc5, 0xca, 0x51, 0xef, 0xc4, 0x41, 0x33,
        0x58, 0xc2, 0xf4,
    ];
    let qe = run(Arc::clone(&isa), qcode, |e| {
        wz(e, "ZMM0", &[0xff; ZMM_LEN]);
        wz(e, "ZMM1", u64v(&[999.0f64.to_bits(), SENT]).as_le_bytes());
        wz(e, "ZMM2", f64v(&[25.0, 123.0]).as_le_bytes());
        wz(e, "ZMM4", u64v(&[888.0f64.to_bits(), SENT]).as_le_bytes());
        wz(e, "ZMM6", u32v(&[0, 1, 2, 3]).as_le_bytes());
        wz(e, "ZMM7", f32v(&[49.0, 0.0, 0.0, 0.0]).as_le_bytes());
        wz(e, "ZMM8", &[0xee; ZMM_LEN]);
        wz(e, "ZMM9", u64v(&[1.5f64.to_bits(), SENT]).as_le_bytes());
        wz(e, "ZMM10", f64v(&[2.5, 0.0]).as_le_bytes());
        e.mmu_mut()
            .write_bytes(
                Address::new(sp, DATA_ADDR),
                &81.0f64.to_bits().to_le_bytes(),
            )
            .expect("w");
        e.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
    });
    assert_eq!(as_u64(&rr(&qe, "XMM0")), [5.0f64.to_bits(), SENT]);
    assert!(rr(&qe, "ZMM0")[XMM_LEN..].iter().all(|&b| b == 0));
    assert_eq!(as_u64(&rr(&qe, "XMM3")), [9.0f64.to_bits(), SENT]);
    assert_eq!(as_u32(&rr(&qe, "XMM5")), [7.0f32.to_bits(), 1, 2, 3]);
    assert_eq!(as_u64(&rr(&qe, "XMM8")), [4.0f64.to_bits(), SENT]);

    let fcode: &[u8] = &[
        0xc4, 0xe1, 0xfb, 0x2d, 0xc3, 0xc5, 0xfa, 0x2d, 0xdc, 0xc5, 0xfb, 0x2c, 0xcd, 0xc4, 0xc2,
        0xc1, 0xb9, 0xf0, 0xc4, 0x42, 0xa9, 0x9b, 0xcb, 0xc4, 0x42, 0x91, 0xad, 0xe6, 0xc4, 0xe2,
        0xf1, 0xbf, 0xc2, 0xf4,
    ];
    let ep = 1.0f64 + f64::EPSILON;
    let em = 1.0f64 - f64::EPSILON;
    let want_fma = ep.mul_add(em, -1.0f64);
    assert_ne!(want_fma, 0.0);
    let fe = run(Arc::clone(&isa), fcode, |e| {
        wz(e, "ZMM3", f64v(&[42.6, 0.0]).as_le_bytes());
        wz(e, "ZMM4", f32v(&[7.5, 0.0, 0.0, 0.0]).as_le_bytes());
        wz(e, "ZMM5", f64v(&[1e30, 0.0]).as_le_bytes());
        e.set_reg("RBX", 0xffff_ffff_0000_0000).expect("rbx");
        e.set_reg("RCX", 0xffff_ffff_0000_0000).expect("rcx");
        wz(e, "ZMM6", u64v(&[(-1.0f64).to_bits(), SENT]).as_le_bytes());
        wz(e, "ZMM7", f64v(&[ep, 0.0]).as_le_bytes());
        wz(e, "ZMM8", f64v(&[em, 0.0]).as_le_bytes());
        wz(e, "ZMM9", f64v(&[ep, 0.0]).as_le_bytes());
        wz(e, "ZMM10", f64v(&[1.0, 0.0]).as_le_bytes());
        wz(e, "ZMM11", f64v(&[em, 0.0]).as_le_bytes());
        wz(e, "ZMM12", f64v(&[ep, 0.0]).as_le_bytes());
        wz(e, "ZMM13", f64v(&[em, 0.0]).as_le_bytes());
        wz(e, "ZMM14", f64v(&[1.0, 0.0]).as_le_bytes());
        wz(e, "ZMM0", f64v(&[1.0, 0.0]).as_le_bytes());
        wz(e, "ZMM1", f64v(&[2.0, 0.0]).as_le_bytes());
        wz(e, "ZMM2", f64v(&[3.0, 0.0]).as_le_bytes());
    });
    assert_eq!(fe.get_reg("RAX").expect("rax"), 43);
    assert_eq!(fe.get_reg("RBX").expect("rbx"), 8);
    assert_eq!(fe.get_reg("RCX").expect("rcx"), u128::from(IND32));
    assert_eq!(as_u64(&rr(&fe, "XMM6")), [want_fma.to_bits(), SENT]);
    assert_eq!(as_u64(&rr(&fe, "XMM9"))[0], want_fma.to_bits());
    assert_eq!(
        as_u64(&rr(&fe, "XMM12"))[0],
        (-ep).mul_add(em, 1.0).to_bits()
    );
    assert_eq!(as_u64(&rr(&fe, "XMM0"))[0], (-7.0f64).to_bits());
    let ov = run(
        Arc::clone(&isa),
        &[0xc4, 0xe1, 0xfb, 0x2d, 0xc3, 0xf4],
        |e| {
            wz(e, "ZMM3", f64v(&[1e30, 0.0]).as_le_bytes());
        },
    );
    assert_eq!(ov.get_reg("RAX").expect("rax"), u128::from(IND64));
    let cv = run(
        isa,
        &[0xf2, 0x0f, 0xe6, 0xc1, 0x66, 0x0f, 0x5b, 0xd3, 0xf4],
        |e| {
            wz(e, "ZMM1", f64v(&[2.6, -2.6]).as_le_bytes());
            wz(e, "ZMM3", f32v(&[2.6, -2.6, 2.5, 3.5]).as_le_bytes());
        },
    );
    assert_eq!(as_u32(&rr(&cv, "XMM0")), [3, (-3i32) as u32, 0, 0]);
    assert_eq!(as_u32(&rr(&cv, "XMM2")), [3, (-3i32) as u32, 2, 4]);
}

#[test]
fn real_x64_gathers_sse42_mpsadbw_and_xsave() {
    let isa = load_x64();
    let sp = isa.info().default_space;
    let gcode: &[u8] = &[
        0xc4, 0xe2, 0x69, 0x90, 0x44, 0x8f, 0x08, // vpgatherdd xmm0, [rdi+xmm1*4+8], xmm2
        0xc4, 0xe2, 0xbd, 0x90, 0x34, 0xff, // vpgatherdq ymm6, [rdi+xmm7*8], ymm8
        0xc4, 0x22, 0x21, 0x91, 0x0c, 0x97, // vpgatherqd xmm9, [rdi+xmm10*4], xmm11
        0xf4,
    ];
    let ge = run(Arc::clone(&isa), gcode, |e| {
        for i in 0u32..16 {
            e.mmu_mut()
                .write_bytes(
                    Address::new(sp, DATA_ADDR + u64::from(i) * 4),
                    &(0x100 + i).to_le_bytes(),
                )
                .expect("s");
        }
        e.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
        wz(e, "ZMM0", u32v(&[0xaa, 0xbb, 0xcc, 0xdd]).as_le_bytes());
        wz(e, "ZMM1", u32v(&[(-2i32) as u32, 999, 1, 0]).as_le_bytes());
        wz(e, "ZMM2", &[0xff; ZMM_LEN]);
        wz(e, "XMM2", u32v(&[IND32, 0, IND32, 0]).as_le_bytes());
        wz(e, "ZMM6", u64v(&[1, 2, 3, 4]).as_le_bytes());
        wz(e, "ZMM7", u32v(&[0, 2, 4, 1]).as_le_bytes());
        wz(
            e,
            "ZMM8",
            u64v(&[u64::MAX, 0, u64::MAX, u64::MAX]).as_le_bytes(),
        );
        wz(e, "ZMM9", u32v(&[9, 9, 0xee, 0xff]).as_le_bytes());
        wz(e, "ZMM10", u64v(&[5, 3]).as_le_bytes());
        wz(e, "ZMM11", u32v(&[IND32, IND32, 0, 0]).as_le_bytes());
    });
    assert_eq!(as_u32(&rr(&ge, "XMM0")), [0x100, 0xbb, 0x103, 0xdd]);
    assert!(rr(&ge, "ZMM2").iter().all(|&b| b == 0));
    assert_eq!(
        as_u64(&rr(&ge, "YMM6")),
        [0x101_0000_0100, 2, 0x109_0000_0108, 0x103_0000_0102]
    );
    assert!(rr(&ge, "ZMM8").iter().all(|&b| b == 0));
    assert_eq!(as_u32(&rr(&ge, "XMM9")), [0x105, 0x103, 0, 0]);
    assert!(rr(&ge, "ZMM11").iter().all(|&b| b == 0));

    let de = run(
        Arc::clone(&isa),
        &[
            0xc4, 0xe2, 0x69, 0x90, 0x04, 0x0d, 0x00, 0x00, 0x02, 0x00, 0xf4,
        ],
        |e| {
            e.mmu_mut()
                .write_bytes(
                    Address::new(sp, DATA_ADDR + 4),
                    &0x4242_4242u32.to_le_bytes(),
                )
                .expect("w");
            wz(e, "ZMM1", u32v(&[4, 0, 0, 0]).as_le_bytes());
            wz(e, "ZMM2", u32v(&[IND32, 0, 0, 0]).as_le_bytes());
        },
    );
    assert_eq!(as_u32(&rr(&de, "XMM0"))[0], 0x4242_4242);

    let mut h = Harness::new(isa.info());
    let mut crc = u32::MAX;
    for &b in b"123456789" {
        crc = h
            .op("crc32", &[Value::from_u64(u64::from(crc), 4), imm(b)], 4)
            .as_u64() as u32;
    }
    assert_eq!(!crc, CRC32C_CHECK);
    assert_eq!(
        h.op(
            "crc32",
            &[Value::from_u64(0xffff_ffff_0000_0000, 8), imm(0x12)],
            8
        )
        .as_u64()
            >> 32,
        0
    );

    let scode: &[u8] = &[
        0xc4, 0xe3, 0x79, 0x62, 0xca, 0x40, 0x66, 0x0f, 0x3a, 0x61, 0xdc, 0x0c, 0xf4,
    ];
    let se = run(Arc::clone(&isa), scode, |e| {
        wz(e, "ZMM0", &[0x99; ZMM_LEN]);
        wz(e, "ZMM1", b"aei\0\0\0\0\0\0\0\0\0\0\0\0\0");
        wz(e, "ZMM2", b"hello\0\0\0\0\0\0\0\0\0\0\0");
        wz(e, "ZMM3", b"bar             ");
        wz(e, "ZMM4", b"xxfoobar        ");
        e.set_reg("RAX", 3).expect("eax");
        e.set_reg("RDX", 8).expect("edx");
    });
    let z0 = rr(&se, "ZMM0");
    assert_eq!(&z0[..6], &[0x00, 0xff, 0x00, 0x00, 0x00, 0x00]);
    assert!(z0[XMM_LEN..].iter().all(|&b| b == 0));
    assert_eq!(se.get_reg("RCX").expect("rcx"), 5);

    let m0 = vb(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    let m1 = vb(&[1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    let mr = h.op("vmpsadbw_avx", &[m0, m1, imm(0)], 16);
    assert_eq!(&mr.as_le_bytes()[..4], &[0, 0, 4, 0]);

    let want_y0 = u64v(&[0x11, 0x22, 0x33, 0x44]);
    let mut xs = run(Arc::clone(&isa), &[0x0f, 0xae, 0x27, 0xf4], |e| {
        e.set_reg("RAX", XSAVE_ALL).expect("eax");
        e.set_reg("RDX", 0).expect("edx");
        e.set_reg("RDI", u128::from(DATA_ADDR)).expect("rdi");
        e.set_reg("MXCSR", u128::from(MXCSR_FLOOR)).expect("mxcsr");
        wz(e, "ZMM0", want_y0.as_le_bytes());
    });
    let mut area = vec![0u8; XSAVE_BYTES];
    xs.mmu_mut()
        .read_bytes(Address::new(sp, DATA_ADDR), &mut area)
        .expect("rx");
    let xr = run(isa, &[0x0f, 0xae, 0x2e, 0xf4], |e| {
        e.mmu_mut()
            .write_bytes(Address::new(sp, DATA_ADDR), &area)
            .expect("wx");
        e.set_reg("RAX", XSAVE_ALL).expect("eax");
        e.set_reg("RDX", 0).expect("edx");
        e.set_reg("RSI", u128::from(DATA_ADDR)).expect("rsi");
        e.set_reg("MXCSR", u128::from(MXCSR_CEIL)).expect("mxcsr");
        wz(e, "ZMM0", &[0; ZMM_LEN]);
    });
    assert_eq!(&rr(&xr, "YMM0")[..YMM_LEN], want_y0.as_le_bytes());
    assert_eq!(xr.get_reg("MXCSR").expect("mxcsr") as u32, MXCSR_FLOOR);
    assert_eq!(xr.cpu().fp.rounding_mode, RoundingMode::TowardNegative);
}
