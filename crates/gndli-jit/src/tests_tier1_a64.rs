// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cross-host verification of `a64_asm` and `tier1_a64`: decodes every emitted 32-bit
//! instruction with `gndli-sleigh`'s bundled `AARCH64:LE:64:v8A` spec and executes compiled
//! `OptBlock`s inside `gndli-emu`'s AArch64 Tier-0 emulator.

#![forbid(unsafe_code)]

use core::mem::{offset_of, size_of};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use cit::{
    BranchPatchKind, HookSiteKind, encode_atomic_branch_word, encode_hook_site_disable,
    encode_hook_site_enable,
};
use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{EmuExit, Emulator, PagePerm};
use gndli_sleigh::{CompiledIsa, ContextState, LanguageRegistry, PcodeOp};

use crate::a64_asm::{A64_INSN_BYTES, A64Asm, Cond, MemWidth, OP_NOP, Reg64, encode_logical_imm64};
use crate::abi::{
    JitExitReason, STORE_STATUS_ABORT, STORE_STATUS_OK, STORE_STATUS_SMC, ShadowJitFrame,
    TLB_INVALID_TAG, ctx_off, helper_off, shadow_frame_off, tlb_off,
};
use crate::pinned_abi::{PinnedAbiId, PinnedGprAbi, encode_a64_pinned_exit_trampoline};
use crate::tier1_a64::{
    ResolvedChainExit, Tier1Artifact, compile_tier1_a64, compile_tier1_a64_tail,
    encode_bp_trampoline, finalize_tier1_relocs,
};
use crate::tier2_ibtc::{IBTC_ENTRIES, IBTC_HASH_SHIFT, IBTC_MASK, IBTC_WAYS, IbtcEntry};
use crate::{BranchTarget, OptBlock, OptDest, OptInst, OptInstKind, OptOp, OptOperand, UndoSlot};

const A64_LANG_ID: &str = "AARCH64:LE:64:v8A";
const PAGE: u64 = 0x1000;
const CODE_BASE: u64 = 0x0010_0000;
const BLOCK2_BASE: u64 = 0x0010_4000;
const BP_TRAMP_BASE: u64 = 0x0010_8000;
const STUB_BASE: u64 = 0x0020_0000;
const RETURN_PC: u64 = STUB_BASE + 0x0F00;
const CTX_BASE: u64 = 0x0030_0000;
const HELPERS_BASE: u64 = 0x0030_1000;
const REGS_BASE: u64 = 0x0030_2000;
const UNIQUE_BASE: u64 = 0x0030_3000;
const TLB_R_BASE: u64 = 0x0030_4000;
const TLB_W_BASE: u64 = 0x0030_5000;
const GUEST_RAM_HOST: u64 = 0x0040_0000;
const GUEST_RAM_VA: u64 = 0x0080_0000;
const FAULT_ADDR: u64 = 0x0080_1F00;
const SMC_ADDR: u64 = 0x0080_1800;
const LOG_BASE: u64 = 0x0050_0000;
const STACK_BASE: u64 = 0x0060_0000;
const STACK_INIT: u64 = STACK_BASE + 0x3000;
const TLB_MASK: u64 = 3;
const MAX_EMU_STEPS: u64 = 20_000;
const R0: u32 = 0;
const R1: u32 = 8;
const R2: u32 = 16;
const R3: u32 = 24;
const R4: u32 = 32;
const R5: u32 = 40;
const R6: u32 = 48;
const B_PREFIX: u32 = 0xFC00_0000;
const B_TAG: u32 = 0x1400_0000;
const UA_REG: u32 = 0x43;

struct Sent {
    name: &'static str,
    val: u64,
}
const fn sent(name: &'static str, val: u64) -> Sent {
    Sent { name, val }
}
const SENTINELS: &[Sent] = &[
    sent("x19", 0x1919_0000_AAAA_1111),
    sent("x20", 0x2020_0000_BBBB_2222),
    sent("x21", 0x2121_0000_CCCC_3333),
    sent("x22", 0x2222_0000_DDDD_4444),
    sent("x23", 0x2323_0000_EEEE_5555),
    sent("x28", 0x2828_0000_FFFF_6666),
    sent("x29", 0x2929_0000_7777_8888),
];

fn load_a64_isa() -> Arc<CompiledIsa> {
    static CACHE: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(CACHE.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let isa = reg.load_language(A64_LANG_ID, Some("default"));
        Arc::new(isa.expect("load a64"))
    }))
}

fn assert_all_valid_a64(isa: &CompiledIsa, base: u64, bytes: &[u8]) {
    let (chunks, rem) = bytes.as_chunks::<A64_INSN_BYTES>();
    assert!(rem.is_empty());
    let sp = isa.info().default_space;
    let ctx = isa.info().default_context;
    for (idx, chunk) in chunks.iter().enumerate() {
        let pc = base + (idx * A64_INSN_BYTES) as u64;
        let word = u32::from_le_bytes(*chunk);
        let dec = isa
            .decode(Address::new(sp, pc), chunk, ctx)
            .unwrap_or_else(|e| panic!("invalid A64 at {pc:#x} ({word:#010x}): {e}"));
        assert_eq!(dec.len as usize, A64_INSN_BYTES);
    }
}

fn build_mem_stub(is_store: bool) -> Vec<u8> {
    let mut a = A64Asm::with_capacity(192);
    let fault = a.new_label();
    a.mov_imm64(Reg64::X9, LOG_BASE);
    a.ldr_u(Reg64::X10, Reg64::X0, ctx_off::NEXT_PC as u32, MemWidth::B8);
    a.str_u(Reg64::X10, Reg64::X9, 0, MemWidth::B8);
    a.ldr_u(Reg64::X10, Reg64::X9, 8, MemWidth::B8);
    a.add_imm(Reg64::X10, Reg64::X10, 1, false);
    a.str_u(Reg64::X10, Reg64::X9, 8, MemWidth::B8);
    a.mov_imm64(Reg64::X9, FAULT_ADDR);
    a.cmp(Reg64::X1, Reg64::X9);
    a.b_cond(Cond::Eq, fault);
    a.mov_imm64(Reg64::X9, GUEST_RAM_HOST.wrapping_sub(GUEST_RAM_VA));
    a.add(Reg64::X9, Reg64::X1, Reg64::X9);
    if is_store {
        let is_smc = a.new_label();
        a.str_u(Reg64::X2, Reg64::X9, 0, MemWidth::B8);
        a.mov_imm64(Reg64::X9, SMC_ADDR);
        a.cmp(Reg64::X1, Reg64::X9);
        a.b_cond(Cond::Eq, is_smc);
        a.movz_w(Reg64::X0.as_w(), STORE_STATUS_OK as u16, 0);
        a.ret();
        a.bind(is_smc);
        a.movz_w(Reg64::X0.as_w(), STORE_STATUS_SMC as u16, 0);
        a.ret();
    } else {
        a.ldr_u(Reg64::X0, Reg64::X9, 0, MemWidth::B8);
        a.ret();
    }
    a.bind(fault);
    a.movz_w(Reg64::X10.as_w(), JitExitReason::Fault as u16, 0);
    let er_off = ctx_off::EXIT_REASON as u32;
    a.str_u(Reg64::X10, Reg64::X0, er_off, MemWidth::B4);
    let rc = if is_store { STORE_STATUS_ABORT } else { 0 } as u16;
    a.movz_w(Reg64::X0.as_w(), rc, 0);
    a.ret();
    a.finish().expect("mem stub")
}

struct A64Harness {
    isa: Arc<CompiledIsa>,
    emu: Emulator,
    sp: AddressSpaceId,
}

impl A64Harness {
    fn new(budget: u64, enable_tlb: bool) -> Self {
        let isa = load_a64_isa();
        let sp = isa.info().default_space;
        let emu = Emulator::from_compiled_isa(Arc::clone(&isa));
        let mut h = Self { isa, emu, sp };
        let rw = PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
        let rwx = rw | PagePerm::EXEC;
        h.map(CODE_BASE, 0xC000, rwx);
        h.map(STUB_BASE, PAGE, rwx);
        h.map(CTX_BASE, PAGE * 6, rw);
        h.map(GUEST_RAM_HOST, PAGE * 2, rw);
        h.map(LOG_BASE, PAGE, rw);
        h.map(STACK_BASE, PAGE * 4, rw);
        let mut bp = A64Asm::with_capacity(16);
        bp.movz_w(Reg64::X0.as_w(), JitExitReason::Breakpoint as u16, 0);
        bp.ret();
        h.put_code(STUB_BASE, &build_mem_stub(false));
        h.put_code(STUB_BASE + 0x200, &build_mem_stub(true));
        h.put_code(STUB_BASE + 0x400, &bp.finish().expect("bp"));
        let tramp = encode_bp_trampoline(STUB_BASE + 0x400).expect("tramp");
        h.put_code(BP_TRAMP_BASE, &tramp);
        h.put_code(RETURN_PC, &OP_NOP.to_le_bytes());
        let st_off = helper_off::MEM_STORE as u64;
        h.w64(HELPERS_BASE + helper_off::MEM_LOAD as u64, STUB_BASE);
        h.w64(HELPERS_BASE + st_off, STUB_BASE + 0x200);
        h.set_ctx64(ctx_off::REGS_PTR, REGS_BASE);
        h.set_ctx64(ctx_off::REGS_LEN, 0x200);
        h.set_ctx64(ctx_off::UNIQUE_PTR, UNIQUE_BASE);
        h.set_ctx64(ctx_off::UNIQUE_LEN, 0x100);
        h.set_ctx64(ctx_off::ICOUNT_BUDGET, budget);
        h.set_ctx64(ctx_off::HELPER_TABLE, HELPERS_BASE);
        h.set_ctx64(ctx_off::TLB_READ, TLB_R_BASE);
        h.set_ctx64(ctx_off::TLB_WRITE, TLB_W_BASE);
        h.set_ctx64(ctx_off::TLB_MASK, TLB_MASK);
        h.w32(CTX_BASE + ctx_off::EXIT_REASON as u64, 0xDEAD);
        for slot in 0..=TLB_MASK {
            let off = slot * (tlb_off::SIZE as u64);
            h.w64(TLB_R_BASE + off + tlb_off::TAG as u64, TLB_INVALID_TAG);
            h.w64(TLB_W_BASE + off + tlb_off::TAG as u64, TLB_INVALID_TAG);
        }
        if enable_tlb {
            let off = ((GUEST_RAM_VA >> 12) & TLB_MASK) * (tlb_off::SIZE as u64);
            let addend = GUEST_RAM_HOST.wrapping_sub(GUEST_RAM_VA);
            for tbl in [TLB_R_BASE, TLB_W_BASE] {
                h.w64(tbl + off + tlb_off::TAG as u64, GUEST_RAM_VA);
                h.w64(tbl + off + tlb_off::ADDEND as u64, addend);
            }
        }
        h
    }
    fn addr(&self, a: u64) -> Address {
        Address::new(self.sp, a)
    }
    fn map(&mut self, base: u64, len: u64, perm: PagePerm) {
        let a = self.addr(base);
        self.emu.mmu_mut().map_range(a, len, perm).expect("map");
    }
    fn wr(&mut self, base: u64, bytes: &[u8]) {
        let a = self.addr(base);
        self.emu.mmu_mut().write_bytes(a, bytes).expect("wr");
    }
    fn rd<const N: usize>(&mut self, base: u64) -> [u8; N] {
        let mut b = [0u8; N];
        let a = self.addr(base);
        self.emu.mmu_mut().read_bytes(a, &mut b).expect("rd");
        b
    }
    fn put_code(&mut self, base: u64, bytes: &[u8]) {
        assert_all_valid_a64(&self.isa, base, bytes);
        self.wr(base, bytes);
    }
    fn w64(&mut self, base: u64, v: u64) {
        self.wr(base, &v.to_le_bytes());
    }
    fn w32(&mut self, base: u64, v: u32) {
        self.wr(base, &v.to_le_bytes());
    }
    fn r64(&mut self, base: u64) -> u64 {
        u64::from_le_bytes(self.rd::<8>(base))
    }
    fn r32(&mut self, base: u64) -> u32 {
        u32::from_le_bytes(self.rd::<4>(base))
    }
    fn set_ctx64(&mut self, off: usize, v: u64) {
        self.w64(CTX_BASE + off as u64, v);
    }
    fn ctx64(&mut self, off: usize) -> u64 {
        self.r64(CTX_BASE + off as u64)
    }
    fn reg(&mut self, off: u32) -> u64 {
        self.r64(REGS_BASE + u64::from(off))
    }
    fn set_r(&mut self, off: u32, val: u64) {
        self.w64(REGS_BASE + u64::from(off), val);
    }
    fn install(&mut self, base: u64, art: &Tier1Artifact) -> Vec<ResolvedChainExit> {
        let mut staged = vec![0u8; art.code.len()];
        let rx = std::ptr::without_provenance::<u8>(base as usize);
        let exits = finalize_tier1_relocs(&mut staged, rx, art).expect("finalize");
        self.put_code(base, &staged);
        exits
    }
    fn run_at(&mut self, entry: u64) -> JitExitReason {
        self.emu.set_reg("x0", u128::from(CTX_BASE)).expect("x0");
        self.emu.set_reg("x30", u128::from(RETURN_PC)).expect("x30");
        self.emu.set_reg("sp", u128::from(STACK_INIT)).expect("sp");
        for s in SENTINELS {
            self.emu.set_reg(s.name, u128::from(s.val)).expect(s.name);
        }
        let ret_addr = self.addr(RETURN_PC);
        self.emu.add_breakpoint(ret_addr);
        self.emu.set_pc(self.addr(entry));
        assert_eq!(self.emu.run(MAX_EMU_STEPS), EmuExit::Breakpoint(ret_addr));
        assert_eq!(self.emu.get_reg("sp").expect("sp") as u64, STACK_INIT);
        for s in SENTINELS {
            assert_eq!(self.emu.get_reg(s.name).expect(s.name) as u64, s.val);
        }
        let ret = (self.emu.get_reg("x0").expect("x0") as u64) as u32;
        assert_eq!(ret, self.r32(CTX_BASE + ctx_off::EXIT_REASON as u64));
        JitExitReason::from_u32(ret)
    }
}

const fn ro(o: u32, s: u8) -> OptOperand {
    OptOperand::Reg { offset: o, size: s }
}
const fn dr(o: u32, s: u8) -> OptDest {
    OptDest::Reg { offset: o, size: s }
}
const fn im(v: u64, s: u8) -> OptOperand {
    OptOperand::Const { value: v, size: s }
}
const fn op2(op: PcodeOp, dst: OptDest, lhs: OptOperand, rhs: OptOperand) -> OptOp {
    OptOp::Alu {
        op,
        dst,
        lhs,
        rhs: Some(rhs),
    }
}
const fn op1(op: PcodeOp, dst: OptDest, lhs: OptOperand) -> OptOp {
    OptOp::Alu {
        op,
        dst,
        lhs,
        rhs: None,
    }
}
const fn st(a: u64, v: u64) -> OptOp {
    OptOp::StoreRam {
        addr: im(a, 8),
        val: im(v, 8),
    }
}
const fn ld(d: u32, a: u64) -> OptOp {
    OptOp::LoadRam {
        dst: dr(d, 8),
        addr: im(a, 8),
    }
}
const fn cp(d: u32, v: u64) -> OptOp {
    op1(PcodeOp::Copy, dr(d, 8), im(v, 8))
}

fn blk(entry_pc: u64, fallthrough_pc: u64, insts: Vec<OptInst>) -> OptBlock {
    let mut n = 0usize;
    for i in &insts {
        if let OptInstKind::Ops { ops, .. } = &i.kind {
            n += ops.len();
        }
    }
    OptBlock {
        entry_pc,
        fallthrough_pc,
        entry_ctx: ContextState::ZERO,
        fallthrough_ctx_w0: 0,
        byte_len: fallthrough_pc - entry_pc,
        min_regs_bytes: 0x100,
        min_unique_bytes: 0x40,
        addr_mask: u64::MAX,
        raw_op_count: n,
        opt_op_count: n,
        insts,
        direct_targets: Vec::new(),
        has_compilable_prefix: true,
    }
}

fn ins(pc: u64, idx: u16, ops: Vec<OptOp>, undo_off: Option<u32>) -> OptInst {
    let has_store = ops.iter().any(|o| matches!(o, OptOp::StoreRam { .. }));
    let may_fault = has_store || ops.iter().any(|o| matches!(o, OptOp::LoadRam { .. }));
    let mut undo_slots = Vec::new();
    if let Some(o) = undo_off {
        undo_slots.push(UndoSlot {
            reg_offset: o,
            size: 8,
        });
    }
    let kind = OptInstKind::Ops {
        ops,
        undo_slots,
        has_store,
        may_fault,
    };
    OptInst {
        pc,
        fallthrough_pc: pc + 4,
        insn_index: idx,
        next_ctx_w0: 0,
        kind,
    }
}

fn run(h: &mut A64Harness, b: OptBlock) -> JitExitReason {
    let art = compile_tier1_a64(b).expect("compile");
    let _exits = h.install(CODE_BASE, &art);
    h.run_at(CODE_BASE)
}

#[test]
fn a64_asm_encodings_decode_cleanly() {
    let isa = load_a64_isa();
    let mut a = A64Asm::with_capacity(256);
    let fwd = a.new_label();
    let back = a.new_label();
    a.nop();
    a.b(fwd);
    a.bind(back);
    let conds = [
        Cond::Eq,
        Cond::Ne,
        Cond::Cs,
        Cond::Cc,
        Cond::Mi,
        Cond::Pl,
        Cond::Vs,
        Cond::Vc,
        Cond::Hi,
        Cond::Ls,
        Cond::Ge,
        Cond::Lt,
        Cond::Gt,
        Cond::Le,
        Cond::Al,
    ];
    for c in conds {
        a.b_cond(c, fwd);
    }
    a.cbz(Reg64::X1, fwd);
    a.cbnz(Reg64::X2, fwd);
    let vals = [
        0,
        u64::MAX,
        0xFFFF_FFFF_FFFF_F000,
        0x0123_4567_89AB_CDEF,
        0xFFFF_1234_FFFF_5678,
    ];
    for v in vals {
        a.mov_imm64(Reg64::X3, v);
    }
    a.adds_imm(Reg64::X9, Reg64::X10, 42, true);
    a.smulh(Reg64::X11, Reg64::X12, Reg64::X13);
    a.tst(Reg64::X9, Reg64::X10);
    a.cset(Reg64::X9, Cond::Al);
    for w in [MemWidth::B1, MemWidth::B2, MemWidth::B4, MemWidth::B8] {
        a.ldr_u(Reg64::X9, Reg64::X10, 8, w);
        a.ldr_s(Reg64::X9, Reg64::X10, 8, w);
        a.str_u(Reg64::X9, Reg64::X10, 8, w);
        a.ldur_u(Reg64::X9, Reg64::X10, -7, w);
        a.ldur_s(Reg64::X9, Reg64::X10, -7, w);
        a.stur_u(Reg64::X9, Reg64::X10, -7, w);
        a.ldr_u_reg(Reg64::X9, Reg64::X10, Reg64::X11, w);
        a.ldr_s_reg(Reg64::X9, Reg64::X10, Reg64::X11, w);
        a.str_u_reg(Reg64::X9, Reg64::X10, Reg64::X11, w);
    }
    a.stp_pre(Reg64::X29, Reg64::X30, Reg64::Sp, -16);
    a.ldp_post(Reg64::X29, Reg64::X30, Reg64::Sp, 16);
    a.blr(Reg64::X16);
    a.br(Reg64::X16);
    a.b(back);
    a.bind(fwd);
    a.ret();
    assert_all_valid_a64(&isa, CODE_BASE, &a.finish().expect("asm"));
}

#[test]
fn tier1_a64_alu_shifts_bits_carry_div_and_unaligned_reg() {
    use PcodeOp as P;
    let du0 = OptDest::Unique { offset: 0, size: 8 };
    let uo0 = OptOperand::Unique { offset: 0, size: 8 };
    let srem = OptOp::DivRem {
        op: P::IntSRem,
        dst: dr(R0, 8),
        lhs: im((-29i64) as u64, 8),
        rhs: im(6, 8),
    };
    let subp = OptOp::SubPiece {
        dst: dr(UA_REG, 2),
        src: im(0x1122_3344_5566_7788, 8),
        byte_offset: 3,
    };
    let umh = OptOp::UMulHi {
        dst: dr(R1, 8),
        lhs: im(u64::MAX, 8),
        rhs: im(u64::MAX, 8),
    };
    let ops = vec![
        op2(P::IntAdd, du0, ro(R0, 8), ro(R1, 8)),
        op2(P::IntMult, dr(R2, 8), uo0, im(3, 8)),
        op2(
            P::IntSRight,
            dr(R3, 8),
            im(0xFFFF_FFFF_FFFF_FF00, 8),
            ro(R4, 8),
        ),
        op1(P::PopCount, dr(R4, 8), im(0xF0F0_0F0F_1234_5678, 8)),
        op1(P::LzCount, dr(R5, 8), im(0x0010_0000, 4)),
        subp,
        srem,
        umh,
        op2(P::IntCarry, dr(R6, 1), im(0xFF, 1), im(2, 1)),
        op2(P::IntSCarry, dr(R6 + 1, 1), im(0x7F, 1), im(1, 1)),
        op2(P::IntSBorrow, dr(R6 + 2, 1), im(0x80, 1), im(1, 1)),
        op2(P::IntLeft, dr(R6 + 3, 1), im(0xAA, 1), ro(R5, 8)),
        op2(P::Piece, dr(R6 + 4, 2), im(0xAB, 1), im(0xCD, 1)),
        op1(P::IntSExt, dr(R6 + 6, 2), im(0x81, 1)),
    ];
    let mut h = A64Harness::new(10, false);
    h.set_r(R0, 100);
    h.set_r(R1, 23);
    h.set_r(R4, 4);
    let rc = run(&mut h, blk(0x1000, 0x1004, vec![ins(0x1000, 0, ops, None)]));
    assert_eq!(rc, JitExitReason::NextBlock);
    assert_eq!([h.reg(R2), h.reg(R3)], [369, (-16i64) as u64]);
    assert_eq!(h.reg(R4), 0xF0F0_0F0F_1234_5678u64.count_ones() as u64);
    assert_eq!(h.reg(R5), 0x0010_0000u32.leading_zeros() as u64);
    assert_eq!([h.reg(R0), h.reg(R1)], [(-5i64) as u64, u64::MAX - 1]);
    assert_eq!(h.reg(R6), 0xFF81_ABCD_0001_0101);
    let ua = u16::from_le_bytes(h.rd::<2>(REGS_BASE + u64::from(UA_REG)));
    assert_eq!(ua, 0x4455);
    assert_eq!(h.ctx64(ctx_off::NEXT_PC), 0x1004);
    assert_eq!(h.ctx64(ctx_off::INSNS_EXECUTED), 1);
    assert_eq!(h.ctx64(ctx_off::ICOUNT_BUDGET), 9);
}

#[test]
fn tier1_a64_memory_tlb_slowpath_pc_rollback_and_smc() {
    let va = GUEST_RAM_VA + 0x10;
    let i0 = ins(0x2000, 0, vec![st(va, 0xCAFE_BABE_1234_5678)], None);
    let i1 = ins(0x2004, 1, vec![ld(R0, va)], None);
    let mem_blk = blk(0x2000, 0x2008, vec![i0, i1]);
    let mut h = A64Harness::new(10, true);
    assert_eq!(run(&mut h, mem_blk.clone()), JitExitReason::NextBlock);
    assert_eq!([h.reg(R0), h.r64(LOG_BASE + 8)], [0xCAFE_BABE_1234_5678, 0]);

    let mut hm = A64Harness::new(10, false);
    assert_eq!(run(&mut hm, mem_blk), JitExitReason::NextBlock);
    assert_eq!([hm.r64(LOG_BASE + 8), hm.r64(LOG_BASE)], [2, 0x2004]);

    let f0 = ins(0x3000, 0, vec![cp(R0, 0x1111)], None);
    let f1_ops = vec![cp(R0, 0x9999), ld(R1, FAULT_ADDR)];
    let f1 = ins(0x3004, 1, f1_ops, Some(R0));
    let mut hf = A64Harness::new(10, false);
    let frc = run(&mut hf, blk(0x3000, 0x3008, vec![f0, f1]));
    assert_eq!(frc, JitExitReason::Fault);
    assert_eq!([hf.reg(R0), hf.ctx64(ctx_off::NEXT_PC)], [0x1111, 0x3004]);
    assert_eq!(hf.ctx64(ctx_off::INSNS_EXECUTED), 1);

    let s0 = ins(0x4000, 0, vec![st(SMC_ADDR, 0x42), cp(R2, 0x777)], None);
    let mut hs = A64Harness::new(10, false);
    let src = run(&mut hs, blk(0x4000, 0x4004, vec![s0]));
    assert_eq!(src, JitExitReason::Smc);
    assert_eq!([hs.reg(R2), hs.ctx64(ctx_off::NEXT_PC)], [0x777, 0x4004]);
}

#[test]
fn tier1_a64_chaining_bailout_budget_and_breakpoint_hook() {
    let cb = OptOp::CBranch {
        target: BranchTarget::ExternalPc(0x5004),
        cond: ro(R0, 8),
    };
    let bi = OptOp::BranchInd {
        target: im(0x6000, 8),
    };
    let b1 = blk(0x5000, 0x5008, vec![ins(0x5000, 0, vec![cb, bi], None)]);
    let add = op2(PcodeOp::IntAdd, dr(R1, 8), ro(R1, 8), im(10, 8));
    let bail = OptOp::BailIfNonZero { cond: ro(R2, 8) };
    let s2 = ins(0x5004, 0, vec![add, bail], Some(R1));
    let b2 = blk(0x5004, 0x500C, vec![s2]);
    let art1 = compile_tier1_a64(b1).expect("b1");
    let art2 = compile_tier1_a64(b2).expect("b2");
    assert_eq!(art1.hook_site.kind, HookSiteKind::Aarch64BlImm26);

    let mut h = A64Harness::new(10, false);
    let exits1 = h.install(CODE_BASE, &art1);
    let _e2 = h.install(BLOCK2_BASE, &art2);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::NextBlock);
    assert_eq!(h.ctx64(ctx_off::NEXT_PC), 0x6000);

    let e_b2 = exits1.iter().find(|e| e.target_pc == 0x5004).expect("exit");
    assert_eq!(e_b2.kind, BranchPatchKind::Aarch64Branch26);
    let pa = CODE_BASE + e_b2.patch_offset as u64;
    let orig = h.r32(pa);
    assert_eq!(orig & B_PREFIX, B_TAG);
    let kind = BranchPatchKind::Aarch64Branch26;
    let linked = encode_atomic_branch_word(kind, pa as usize, BLOCK2_BASE as usize, orig);
    h.w32(pa, linked.expect("link"));

    h.set_ctx64(ctx_off::INSNS_EXECUTED, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    h.set_r(R0, 1);
    h.set_r(R1, 5);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::NextBlock);
    assert_eq!([h.reg(R1), h.ctx64(ctx_off::INSNS_EXECUTED)], [15, 2]);

    h.set_ctx64(ctx_off::INSNS_EXECUTED, 0);
    h.set_r(R1, 50);
    h.set_r(R2, 7);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::BailoutToInterp);
    assert_eq!([h.reg(R1), h.ctx64(ctx_off::NEXT_PC)], [50, 0x5004]);

    let ha = CODE_BASE + art1.hook_site.patch_offset as u64;
    let hk = HookSiteKind::Aarch64BlImm26;
    let en = encode_hook_site_enable(hk, ha as usize, BP_TRAMP_BASE as usize).expect("en") as u32;
    h.w32(ha, en);
    h.set_r(R2, 0);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::Breakpoint);
    let dis = encode_hook_site_disable(hk) as u32;
    assert_eq!(dis, OP_NOP);
    h.w32(ha, dis);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 0);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::BudgetExhausted);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::NextBlock);
    assert_eq!(h.reg(R1), 60);
}

#[test]
fn a64_logical_imm_encoding_and_alu_const_rhs() {
    use PcodeOp as P;
    assert_eq!(encode_logical_imm64(0), None);
    assert_eq!(encode_logical_imm64(u64::MAX), None);
    assert_eq!(encode_logical_imm64(0x1234), None);
    assert_eq!(encode_logical_imm64(0x5555_5555_5555_5554), None);

    let masks: &[u64] = &[
        0x5555_5555_5555_5555,
        0x3333_3333_3333_3333,
        0x0F0F_0F0F_0F0F_0F0F,
        !0xFFFu64,
        !63u64,
        !1u64,
        0xFFFF_FFFF,
        0x8000_0000_0000_0001,
        0xF000_0000_0000_000F,
        1u64 << 7,
        1u64 << 15,
        1u64 << 63,
        0x3FF,
    ];
    for &m in masks {
        assert!(
            encode_logical_imm64(m).is_some(),
            "expected encodable {m:#x}"
        );
    }

    let ops = vec![
        op2(
            P::IntAnd,
            dr(R1, 8),
            ro(R0, 8),
            im(0x0F0F_0F0F_0F0F_0F0F, 8),
        ),
        op2(P::IntOr, dr(R2, 8), ro(R0, 8), im(0xF000_0000_0000_000F, 8)),
        op2(
            P::IntXor,
            dr(R3, 8),
            ro(R0, 8),
            im(0x5555_5555_5555_5555, 8),
        ),
        op2(P::IntAnd, dr(R4, 8), ro(R0, 8), im(0, 8)),
        op2(P::IntAnd, dr(R5, 8), ro(R0, 8), im(u64::MAX, 8)),
        op2(P::IntXor, dr(R6, 8), ro(R0, 8), im(0x1234, 8)),
    ];
    let mut h = A64Harness::new(10, false);
    let seed = 0x1234_5678_9ABC_DEF0u64;
    h.set_r(R0, seed);
    let rc = run(&mut h, blk(0x1800, 0x1804, vec![ins(0x1800, 0, ops, None)]));
    assert_eq!(rc, JitExitReason::NextBlock);
    assert_eq!(h.reg(R1), seed & 0x0F0F_0F0F_0F0F_0F0F);
    assert_eq!(h.reg(R2), seed | 0xF000_0000_0000_000F);
    assert_eq!(h.reg(R3), seed ^ 0x5555_5555_5555_5555);
    assert_eq!(h.reg(R4), 0);
    assert_eq!(h.reg(R5), seed);
    assert_eq!(h.reg(R6), seed ^ 0x1234);
}

#[test]
fn tier1_a64_wide_mem_ops_tlb_fast_and_slowpath() {
    let va_pair = GUEST_RAM_VA + 0x40;
    let va_quad = GUEST_RAM_VA + 0x80;
    let va_span = GUEST_RAM_VA + 0x103;
    let va_zva = GUEST_RAM_VA + 0x227;
    let ops = vec![
        OptOp::StoreRamPair {
            addr: im(va_pair, 8),
            lo: im(0x1111_2222_3333_4444, 8),
            hi: im(0x5555_6666_7777_8888, 8),
        },
        OptOp::LoadRamPair {
            addr: im(va_pair, 8),
            dst_lo: dr(R0, 8),
            dst_hi: dr(R1, 8),
        },
        OptOp::StoreRamQuad {
            addr: im(va_quad, 8),
            words: [
                im(0xAAAA_0000_0000_0001, 8),
                im(0xBBBB_0000_0000_0002, 8),
                im(0xCCCC_0000_0000_0003, 8),
                im(0xDDDD_0000_0000_0004, 8),
            ],
        },
        OptOp::StoreRamSpan {
            addr: im(va_span, 8),
            src_unique: 0,
            byte_len: 19,
        },
        OptOp::ZeroCacheLine {
            addr: im(va_zva, 8),
        },
    ];
    let mut wide_inst = ins(0x2800, 0, ops, None);
    if let OptInstKind::Ops {
        has_store,
        may_fault,
        ..
    } = &mut wide_inst.kind
    {
        *has_store = true;
        *may_fault = true;
    }

    // Fast path: inline TLB hits with zero slow helper calls.
    let mut h = A64Harness::new(10, true);
    let span_src: [u8; 19] = core::array::from_fn(|i| 0xA0 + (i as u8));
    h.wr(UNIQUE_BASE, &span_src);
    h.wr(GUEST_RAM_HOST + 0x200, &[0xCC; 64]);
    let rc = run(&mut h, blk(0x2800, 0x2804, vec![wide_inst]));
    assert_eq!(rc, JitExitReason::NextBlock);
    assert_eq!(h.reg(R0), 0x1111_2222_3333_4444);
    assert_eq!(h.reg(R1), 0x5555_6666_7777_8888);
    assert_eq!(h.r64(GUEST_RAM_HOST + 0x80), 0xAAAA_0000_0000_0001);
    assert_eq!(h.r64(GUEST_RAM_HOST + 0x88), 0xBBBB_0000_0000_0002);
    assert_eq!(h.r64(GUEST_RAM_HOST + 0x90), 0xCCCC_0000_0000_0003);
    assert_eq!(h.r64(GUEST_RAM_HOST + 0x98), 0xDDDD_0000_0000_0004);
    assert_eq!(h.rd::<19>(GUEST_RAM_HOST + 0x103), span_src);
    assert_eq!(h.rd::<64>(GUEST_RAM_HOST + 0x200), [0u8; 64]);
    assert_eq!(h.r64(LOG_BASE + 8), 0);

    // Slow path: TLB disabled -> calls `ShadowJitFrame::{load_pair, store_quad}` stubs.
    let mut lp_stub = A64Asm::with_capacity(64);
    lp_stub.mov_imm64(Reg64::X9, GUEST_RAM_HOST.wrapping_sub(GUEST_RAM_VA));
    lp_stub.add(Reg64::X9, Reg64::X1, Reg64::X9);
    lp_stub.ldp(Reg64::X10, Reg64::X11, Reg64::X9, 0);
    lp_stub.str_u(
        Reg64::X11,
        Reg64::X0,
        offset_of!(ShadowJitFrame, pair_hi) as u32,
        MemWidth::B8,
    );
    lp_stub.mov(Reg64::X0, Reg64::X10);
    lp_stub.ret();
    let mut sq_stub = A64Asm::with_capacity(64);
    sq_stub.mov_imm64(Reg64::X9, GUEST_RAM_HOST.wrapping_sub(GUEST_RAM_VA));
    sq_stub.add(Reg64::X9, Reg64::X1, Reg64::X9);
    sq_stub.stp(Reg64::X2, Reg64::X3, Reg64::X9, 0);
    sq_stub.stp(Reg64::X4, Reg64::X5, Reg64::X9, 16);
    sq_stub.movz_w(Reg64::X0.as_w(), STORE_STATUS_OK as u16, 0);
    sq_stub.ret();

    let slow_ops = vec![
        OptOp::StoreRamQuad {
            addr: im(va_quad, 8),
            words: [im(11, 8), im(22, 8), im(33, 8), im(44, 8)],
        },
        OptOp::LoadRamPair {
            addr: im(va_quad + 16, 8),
            dst_lo: dr(R2, 8),
            dst_hi: dr(R3, 8),
        },
    ];
    let mut hs = A64Harness::new(10, false);
    hs.put_code(STUB_BASE + 0x500, &lp_stub.finish().expect("lp stub"));
    hs.put_code(STUB_BASE + 0x600, &sq_stub.finish().expect("sq stub"));
    hs.w64(
        CTX_BASE + offset_of!(ShadowJitFrame, load_pair) as u64,
        STUB_BASE + 0x500,
    );
    hs.w64(
        CTX_BASE + offset_of!(ShadowJitFrame, store_quad) as u64,
        STUB_BASE + 0x600,
    );
    let rc_s = run(
        &mut hs,
        blk(0x2900, 0x2904, vec![ins(0x2900, 0, slow_ops, None)]),
    );
    assert_eq!(rc_s, JitExitReason::NextBlock);
    assert_eq!(hs.reg(R2), 33);
    assert_eq!(hs.reg(R3), 44);
}

#[test]
fn tier1_a64_inline_ibtc_two_way_hit_miss_and_budget() {
    const IBTC_BASE: u64 = 0x0070_0000;
    const BLOCK3_BASE: u64 = BLOCK2_BASE + 0x2000;
    let ibtc_bytes = (IBTC_ENTRIES * size_of::<IbtcEntry>()) as u64;

    // Two distinct guest PCs hashing to the exact same IBTC set (`(pc ^ (pc >> 11)) & IBTC_MASK`).
    let pc_a = 0x8000u64;
    let pc_b = pc_a ^ ((1u64 << 11) | 1u64);
    let set_a = ((pc_a ^ (pc_a >> IBTC_HASH_SHIFT)) & IBTC_MASK) as usize;
    let set_b = ((pc_b ^ (pc_b >> IBTC_HASH_SHIFT)) & IBTC_MASK) as usize;
    assert_eq!(set_a, set_b);

    let b_ind = blk(
        0x7000,
        0x7004,
        vec![ins(
            0x7000,
            0,
            vec![OptOp::BranchInd { target: ro(R0, 8) }],
            None,
        )],
    );
    let b_a = blk(
        pc_a,
        pc_a + 4,
        vec![ins(pc_a, 0, vec![cp(R1, 0xAAA1)], None)],
    );
    let b_b = blk(
        pc_b,
        pc_b + 4,
        vec![ins(pc_b, 0, vec![cp(R1, 0xBBB2)], None)],
    );
    let art_ind = compile_tier1_a64(b_ind).expect("ind");
    let art_a = compile_tier1_a64(b_a).expect("a");
    let art_b = compile_tier1_a64(b_b).expect("b");

    let mut h = A64Harness::new(10, false);
    let rw = PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
    h.map(IBTC_BASE, ibtc_bytes.div_ceil(PAGE) * PAGE, rw);
    let _e0 = h.install(CODE_BASE, &art_ind);
    let _e1 = h.install(BLOCK2_BASE, &art_a);
    let _e2 = h.install(BLOCK3_BASE, &art_b);

    // Initialize every IBTC slot to EMPTY (`pc = u64::MAX, entry = 0`).
    for i in 0..IBTC_ENTRIES {
        let off = IBTC_BASE + (i * size_of::<IbtcEntry>()) as u64;
        h.w64(off, u64::MAX);
        h.w64(off + 8, 0);
    }
    let set_off = IBTC_BASE + (set_a * IBTC_WAYS * size_of::<IbtcEntry>()) as u64;
    h.w64(set_off, pc_a);
    h.w64(set_off + 8, BLOCK2_BASE);
    h.w64(set_off + 16, pc_b);
    h.w64(set_off + 24, BLOCK3_BASE);

    let t1_ptr_off = offset_of!(ShadowJitFrame, t1_ibtc_ptr) as u64;
    let ctx_w0_off = offset_of!(ShadowJitFrame, ibtc_ctx_w0) as u64;
    h.w64(CTX_BASE + t1_ptr_off, IBTC_BASE);
    h.w32(CTX_BASE + ctx_w0_off, 0);

    // Way 0 hit -> tail-jumps directly into `BLOCK2_BASE`.
    h.set_r(R0, pc_a);
    h.set_r(R1, 0);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::NextBlock);
    assert_eq!([h.reg(R1), h.ctx64(ctx_off::INSNS_EXECUTED)], [0xAAA1, 2]);
    assert_eq!(h.ctx64(ctx_off::NEXT_PC), pc_a + 4);

    // Way 1 hit -> tail-jumps directly into `BLOCK3_BASE`.
    h.set_ctx64(ctx_off::INSNS_EXECUTED, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    h.set_r(R0, pc_b);
    h.set_r(R1, 0);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::NextBlock);
    assert_eq!([h.reg(R1), h.ctx64(ctx_off::INSNS_EXECUTED)], [0xBBB2, 2]);
    assert_eq!(h.ctx64(ctx_off::NEXT_PC), pc_b + 4);

    // Miss on unmapped PC -> returns `NextBlock` cleanly after 1 instruction.
    h.set_ctx64(ctx_off::INSNS_EXECUTED, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    h.set_r(R0, 0x9990);
    h.set_r(R1, 0);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::NextBlock);
    assert_eq!([h.reg(R1), h.ctx64(ctx_off::INSNS_EXECUTED)], [0, 1]);
    assert_eq!(h.ctx64(ctx_off::NEXT_PC), 0x9990);

    // Empty sentinel (`target = u64::MAX`, `entry = 0`) -> must reject and return `NextBlock`.
    h.set_ctx64(ctx_off::INSNS_EXECUTED, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    h.set_r(R0, u64::MAX);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::NextBlock);
    assert_eq!(h.ctx64(ctx_off::INSNS_EXECUTED), 1);

    // Wrong `ibtc_ctx_w0` -> must miss IBTC and return `NextBlock`.
    h.w32(CTX_BASE + ctx_w0_off, 1);
    h.set_ctx64(ctx_off::INSNS_EXECUTED, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    h.set_r(R0, pc_a);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::NextBlock);
    assert_eq!([h.reg(R1), h.ctx64(ctx_off::INSNS_EXECUTED)], [0, 1]);

    // Budget hits 0 right before IBTC -> must return `BudgetExhausted`.
    h.w32(CTX_BASE + ctx_w0_off, 0);
    h.set_ctx64(ctx_off::INSNS_EXECUTED, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 1);
    h.set_r(R0, pc_a);
    assert_eq!(h.run_at(CODE_BASE), JitExitReason::BudgetExhausted);
    assert_eq!([h.reg(R1), h.ctx64(ctx_off::INSNS_EXECUTED)], [0, 1]);
}

#[test]
fn tier1_a64_tail_pinned_abi_chain_ibtc_rollback_and_budget() {
    const BLOCK3_BASE: u64 = 0x0010_6000;
    const EXIT_TRAMP_BASE: u64 = 0x0010_9000;
    const IBTC_BASE: u64 = 0x0070_0000;
    const TAIL_SAVED: &[Sent] = &[
        sent("x19", 0x1919_0000_AAAA_1111),
        sent("x20", 0x2020_0000_BBBB_2222),
        sent("x21", 0x2121_0000_CCCC_3333),
        sent("x22", 0x2222_0000_DDDD_4444),
        sent("x23", 0x2323_0000_EEEE_5555),
        sent("x24", 0x2424_0000_1111_AAAA),
        sent("x25", 0x2525_0000_2222_BBBB),
        sent("x26", 0x2626_0000_3333_CCCC),
        sent("x27", 0x2727_0000_4444_DDDD),
        sent("x28", 0x2828_0000_FFFF_6666),
        sent("x29", 0x2929_0000_7777_8888),
    ];
    let run_tail = |h: &mut A64Harness, entry: u64, pins: [u64; 5]| -> JitExitReason {
        h.emu.set_reg("x2", u128::from(CTX_BASE)).expect("x2");
        for (reg, val) in ["x3", "x4", "x5", "x6", "x7"].into_iter().zip(pins) {
            h.emu.set_reg(reg, u128::from(val)).expect(reg);
        }
        h.emu.set_reg("x30", u128::from(RETURN_PC)).expect("x30");
        h.emu.set_reg("sp", u128::from(STACK_INIT)).expect("sp");
        for s in TAIL_SAVED {
            h.emu.set_reg(s.name, u128::from(s.val)).expect(s.name);
        }
        let ret_addr = h.addr(RETURN_PC);
        h.emu.add_breakpoint(ret_addr);
        h.emu.set_pc(h.addr(entry));
        assert_eq!(h.emu.run(MAX_EMU_STEPS), EmuExit::Breakpoint(ret_addr));
        assert_eq!(h.emu.get_reg("sp").expect("sp") as u64, STACK_INIT);
        for s in TAIL_SAVED {
            assert_eq!(
                h.emu.get_reg(s.name).expect(s.name) as u64,
                s.val,
                "clobbered callee-saved {}",
                s.name
            );
        }
        let ret = (h.emu.get_reg("x2").expect("x2") as u64) as u32;
        assert_eq!(ret, h.r32(CTX_BASE + ctx_off::EXIT_REASON as u64));
        JitExitReason::from_u32(ret)
    };

    let abi = PinnedGprAbi {
        id: PinnedAbiId::Aarch64,
        reg_width: 8,
        pin_shift: 3,
        offsets: [R0, R1, R2, R3, R4],
        min_regs_bytes: 0x200,
    };
    let mut h = A64Harness::new(10, false);
    let tramp = encode_a64_pinned_exit_trampoline(abi).expect("exit tramp");
    h.put_code(EXIT_TRAMP_BASE, &tramp);
    h.set_ctx64(shadow_frame_off::PINNED_EXIT_TRAMP, EXIT_TRAMP_BASE);

    // b1: g0 += 7; b2 (at 0x5004): g1 = g1 + g0; g5 (unpinned) = g2; fallthrough to 0x5008.
    let b1 = blk(
        0x5000,
        0x5004,
        vec![ins(
            0x5000,
            0,
            vec![op2(PcodeOp::IntAdd, dr(R0, 8), ro(R0, 8), im(7, 8))],
            None,
        )],
    );
    let b2 = blk(
        0x5004,
        0x5008,
        vec![ins(
            0x5004,
            0,
            vec![
                op2(PcodeOp::IntAdd, dr(R1, 8), ro(R1, 8), ro(R0, 8)),
                op1(PcodeOp::Copy, dr(R5, 8), ro(R2, 8)),
            ],
            None,
        )],
    );
    let art1 = compile_tier1_a64_tail(b1, abi, 0).expect("t1 tail b1");
    let art2 = compile_tier1_a64_tail(b2, abi, 0).expect("t1 tail b2");
    let exits1 = h.install(CODE_BASE, &art1);
    let _exits2 = h.install(BLOCK2_BASE, &art2);

    // 1. Unchained direct exit flushes pinned regs via `PINNED_EXIT_TRAMP` (not pre-filled memory).
    for off in [R0, R1, R2, R3, R4, R5] {
        h.set_r(off, 0xDEAD_BEEF);
    }
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    assert_eq!(
        run_tail(&mut h, CODE_BASE, [10, 20, 30, 40, 50]),
        JitExitReason::NextBlock
    );
    assert_eq!(
        [h.reg(R0), h.reg(R1), h.reg(R2), h.reg(R3), h.reg(R4)],
        [17, 20, 30, 40, 50]
    );
    assert_eq!(h.ctx64(ctx_off::NEXT_PC), 0x5004);
    assert_eq!(h.ctx64(ctx_off::ICOUNT_BUDGET), 9);

    // 2. Direct `B imm26` chain carries updated g0 in x3 straight into b2 before flushing at exit.
    let e_ft = exits1.iter().find(|e| e.target_pc == 0x5004).expect("ft");
    assert_eq!(e_ft.kind, BranchPatchKind::Aarch64Branch26);
    let pa = CODE_BASE + e_ft.patch_offset as u64;
    let linked = encode_atomic_branch_word(
        BranchPatchKind::Aarch64Branch26,
        pa as usize,
        BLOCK2_BASE as usize,
        h.r32(pa),
    )
    .expect("link tail");
    h.w32(pa, linked);
    for off in [R0, R1, R2, R3, R4, R5] {
        h.set_r(off, 0xBAD0_0000);
    }
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    assert_eq!(
        run_tail(&mut h, CODE_BASE, [100, 5, 0x99, 0xAA, 0xBB]),
        JitExitReason::NextBlock
    );
    assert_eq!(
        [
            h.reg(R0),
            h.reg(R1),
            h.reg(R2),
            h.reg(R3),
            h.reg(R4),
            h.reg(R5)
        ],
        [107, 112, 0x99, 0xAA, 0xBB, 0x99]
    );
    assert_eq!(h.ctx64(ctx_off::NEXT_PC), 0x5008);
    assert_eq!(h.ctx64(ctx_off::ICOUNT_BUDGET), 8);

    // 3. Entry budget-exhausted exit flushes live pinned regs and leaves NEXT_PC at entry.
    h.set_r(R0, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 0);
    assert_eq!(
        run_tail(&mut h, CODE_BASE, [0x42, 1, 2, 3, 4]),
        JitExitReason::BudgetExhausted
    );
    assert_eq!(h.reg(R0), 0x42);
    assert_eq!(h.ctx64(ctx_off::NEXT_PC), 0x5000);

    // 4. Inline IBTC hit tail-jumps directly into b2 preserving x3..x7 without flushing first.
    let ibtc_bytes = (IBTC_ENTRIES * size_of::<IbtcEntry>()) as u64;
    let rw = PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
    h.map(IBTC_BASE, ibtc_bytes.div_ceil(PAGE) * PAGE, rw);
    for i in 0..IBTC_ENTRIES {
        let off = IBTC_BASE + (i * size_of::<IbtcEntry>()) as u64;
        h.w64(off, u64::MAX);
        h.w64(off + 8, 0);
    }
    let set = ((0x5004u64 ^ (0x5004u64 >> IBTC_HASH_SHIFT)) & IBTC_MASK) as usize;
    let set_off = IBTC_BASE + (set * IBTC_WAYS * size_of::<IbtcEntry>()) as u64;
    h.w64(set_off, 0x5004);
    h.w64(set_off + 8, BLOCK2_BASE);
    h.w64(
        CTX_BASE + offset_of!(ShadowJitFrame, t1_ibtc_ptr) as u64,
        IBTC_BASE,
    );
    h.w32(CTX_BASE + offset_of!(ShadowJitFrame, ibtc_ctx_w0) as u64, 0);
    let b_ind = blk(
        0x7000,
        0x7004,
        vec![ins(
            0x7000,
            0,
            vec![
                op2(PcodeOp::IntAdd, dr(R0, 8), ro(R0, 8), im(3, 8)),
                OptOp::BranchInd { target: ro(R4, 8) },
            ],
            None,
        )],
    );
    let art_ind = compile_tier1_a64_tail(b_ind, abi, 0).expect("t1 tail ind");
    let _exits_ind = h.install(BLOCK3_BASE, &art_ind);
    h.set_r(R0, 0);
    h.set_r(R1, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    assert_eq!(
        run_tail(&mut h, BLOCK3_BASE, [10, 1, 0x55, 0, 0x5004]),
        JitExitReason::NextBlock
    );
    assert_eq!([h.reg(R0), h.reg(R1), h.reg(R5)], [13, 14, 0x55]);
    assert_eq!(h.ctx64(ctx_off::ICOUNT_BUDGET), 8);

    // 5. Fault rollback restores mutated pinned g0 and commits only retired prefix instructions.
    let bf = blk(
        0x6000,
        0x6008,
        vec![
            ins(0x6000, 0, vec![cp(R0, 0x1111)], None),
            ins(
                0x6004,
                1,
                vec![cp(R0, 0x9999), ld(R6, FAULT_ADDR)],
                Some(R0),
            ),
        ],
    );
    let art_f = compile_tier1_a64_tail(bf, abi, 0).expect("t1 tail fault");
    let _ef = h.install(CODE_BASE, &art_f);
    h.set_r(R0, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    assert_eq!(
        run_tail(&mut h, CODE_BASE, [1, 2, 3, 4, 5]),
        JitExitReason::Fault
    );
    assert_eq!([h.reg(R0), h.ctx64(ctx_off::NEXT_PC)], [0x1111, 0x6004]);
    assert_eq!(h.ctx64(ctx_off::ICOUNT_BUDGET), 9);

    // 6. Bailout rollback restores mutated pinned g0 and returns BailoutToInterp in w2.
    let bb = blk(
        0x6100,
        0x6104,
        vec![ins(
            0x6100,
            0,
            vec![
                op2(PcodeOp::IntAdd, dr(R0, 8), ro(R0, 8), im(50, 8)),
                OptOp::BailIfNonZero { cond: ro(R1, 8) },
            ],
            Some(R0),
        )],
    );
    let art_b = compile_tier1_a64_tail(bb, abi, 0).expect("t1 tail bail");
    let _eb = h.install(CODE_BASE, &art_b);
    h.set_r(R0, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    assert_eq!(
        run_tail(&mut h, CODE_BASE, [77, 1, 0, 0, 0]),
        JitExitReason::BailoutToInterp
    );
    assert_eq!([h.reg(R0), h.ctx64(ctx_off::NEXT_PC)], [77, 0x6100]);
    assert_eq!(h.ctx64(ctx_off::ICOUNT_BUDGET), 10);

    // 7. Unpinned `CallConv::Tail` (`PinnedGprAbi::NONE`) returns in w2 without exit trampoline.
    h.set_ctx64(shadow_frame_off::PINNED_EXIT_TRAMP, 0);
    let b_np = blk(
        0x6200,
        0x6204,
        vec![ins(0x6200, 0, vec![cp(R0, 0xCAFE)], None)],
    );
    let art_np = compile_tier1_a64_tail(b_np, PinnedGprAbi::NONE, 0).expect("t1 tail unpinned");
    let _enp = h.install(CODE_BASE, &art_np);
    h.set_ctx64(ctx_off::INSNS_EXECUTED, 0);
    h.set_ctx64(ctx_off::ICOUNT_BUDGET, 10);
    assert_eq!(
        run_tail(&mut h, CODE_BASE, [0; 5]),
        JitExitReason::NextBlock
    );
    assert_eq!([h.reg(R0), h.ctx64(ctx_off::INSNS_EXECUTED)], [0xCAFE, 1]);
    assert_eq!(h.ctx64(ctx_off::ICOUNT_BUDGET), 9);
}
