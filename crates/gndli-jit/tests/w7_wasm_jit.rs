// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-7 Wasm-in-Wasm JIT integration tests: inline software TLB, self-loops, superblocks,
//! `WasmCompiledUnit` metadata, and live V8 (Node.js) execution including 5-ISA parity.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use core::mem::{align_of, offset_of, size_of};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs};

use gndli_core::{AddrRange, Address, BlockId};
use gndli_emu::{Emulator, PagePerm};
use gndli_jit::{
    BranchTarget, JitError, JitExitReason, OptBlock, OptDest, OptInst, OptInstKind, OptOp,
    OptOperand, UndoSlot, WASM_ENTRY_EXPORT, WASM_TLB_BYTES, WASM_TLB_ENTRIES, WASM_TLB_ENTRY_SIZE,
    WASM_TLB_MASK, WASM_TLB_PERM_READ, WASM_TLB_PERM_WRITE, WasmCodeRange, WasmCompileOptions,
    WasmCompiledUnit, WasmHelperIndices, WasmJitBackend, WasmTlbEntry, compile_block_for_host,
    compile_opt_block_to_wasm, compile_opt_block_with_options, compile_opt_superblock_to_wasm,
    compile_opt_unit_for_host, compile_superblock_to_wasm, wasm_ctx_off,
};
use gndli_lift::{BasicBlock, LiftKey, LiftedInst};
use gndli_sleigh::{CompiledIsa, ContextState, LanguageRegistry, PcodeOp};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
const R0: u32 = 0;
const R1: u32 = 8;
const R2: u32 = 16;
const R3: u32 = 24;
const RW: u32 = WASM_TLB_PERM_READ | WASM_TLB_PERM_WRITE;
const F_LOOP: u8 = 1;
const F_TLB: u8 = 2;
const F_THUMB: u8 = 4;

const fn reg(offset: u32, size: u8) -> OptOperand {
    OptOperand::Reg { offset, size }
}
const fn dreg(offset: u32, size: u8) -> OptDest {
    OptDest::Reg { offset, size }
}
const fn imm(value: u64, size: u8) -> OptOperand {
    OptOperand::Const { value, size }
}
const fn alu(op: PcodeOp, dst: u32, lhs: OptOperand, rhs: OptOperand) -> OptOp {
    OptOp::Alu {
        op,
        dst: dreg(dst, 8),
        lhs,
        rhs: Some(rhs),
    }
}
const fn mov_i(dst: u32, val: u64) -> OptOp {
    OptOp::Alu {
        op: PcodeOp::Copy,
        dst: dreg(dst, 8),
        lhs: imm(val, 8),
        rhs: None,
    }
}
const fn br(pc: u64) -> OptOp {
    OptOp::Branch {
        target: BranchTarget::ExternalPc(pc),
    }
}
const fn cbr(pc: u64, r: u32) -> OptOp {
    OptOp::CBranch {
        target: BranchTarget::ExternalPc(pc),
        cond: reg(r, 8),
    }
}
const fn addi(dst: u32, v: u64) -> OptOp {
    alu(PcodeOp::IntAdd, dst, reg(dst, 8), imm(v, 8))
}
const fn subi(dst: u32, v: u64) -> OptOp {
    alu(PcodeOp::IntSub, dst, reg(dst, 8), imm(v, 8))
}
fn i1(pc: u64, len: u64, idx: u16, op: OptOp) -> OptInst {
    iops(pc, len, idx, vec![op])
}
fn iops(pc: u64, len: u64, insn_index: u16, ops: Vec<OptOp>) -> OptInst {
    let has_store = ops.iter().any(|o| matches!(o, OptOp::StoreRam { .. }));
    let may_fault = has_store
        || ops
            .iter()
            .any(|o| matches!(o, OptOp::LoadRam { .. } | OptOp::DivRem { .. }));
    let kind = OptInstKind::Ops {
        ops,
        undo_slots: Vec::new(),
        has_store,
        may_fault,
    };
    OptInst {
        pc,
        fallthrough_pc: pc.wrapping_add(len),
        insn_index,
        next_ctx_w0: 0,
        kind,
    }
}
fn mk_blk(entry_pc: u64, insts: Vec<OptInst>) -> OptBlock {
    let fallthrough_pc = insts.last().map_or(entry_pc, |i| i.fallthrough_pc);
    let fallthrough_ctx_w0 = insts.last().map_or(0, |i| i.next_ctx_w0);
    let ok = insts
        .first()
        .is_some_and(|i| matches!(i.kind, OptInstKind::Ops { .. }));
    OptBlock {
        entry_pc,
        fallthrough_pc,
        entry_ctx: ContextState::default(),
        fallthrough_ctx_w0,
        byte_len: fallthrough_pc.wrapping_sub(entry_pc),
        min_regs_bytes: 64,
        min_unique_bytes: 64,
        addr_mask: u64::MAX,
        raw_op_count: insts.len(),
        opt_op_count: insts.len(),
        insts,
        direct_targets: Vec::new(),
        has_compilable_prefix: ok,
    }
}
fn add_blk(pc: u64, len: u64) -> OptBlock {
    mk_blk(
        pc,
        vec![iops(
            pc,
            len,
            0,
            vec![alu(PcodeOp::IntAdd, R0, reg(R0, 8), imm(1, 8))],
        )],
    )
}
fn rw_blk(size: u8) -> OptBlock {
    let ld = OptOp::LoadRam {
        dst: dreg(R1, size),
        addr: reg(R0, 8),
    };
    let st = OptOp::StoreRam {
        addr: reg(R0, 8),
        val: reg(R2, size),
    };
    mk_blk(
        0x4000,
        vec![iops(0x4000, 4, 0, vec![ld]), iops(0x4004, 4, 1, vec![st])],
    )
}

#[test]
fn tlb_entry_layout_and_edge_cases() {
    use WasmTlbEntry as E;
    use wasm_ctx_off as c;
    assert_eq!(WASM_ENTRY_EXPORT, "run");
    let offs = [
        c::NEXT_PC,
        c::INSNS_EXECUTED,
        c::ICOUNT_BUDGET,
        c::UNIQUE_BASE,
        c::EXIT_REASON,
        c::NEXT_CTX_W0,
        c::SMC_PENDING,
        c::SIZE,
        c::TLB_BASE,
        c::SIZE_WITH_TLB,
    ];
    assert_eq!(offs, [0, 8, 16, 24, 28, 32, 36, 40, 40, 48]);
    assert_eq!(
        [WASM_TLB_ENTRIES, WASM_TLB_ENTRY_SIZE, WASM_TLB_BYTES],
        [256, 16, 4096]
    );
    assert_eq!(WASM_TLB_MASK, 255);
    assert_eq!([WASM_TLB_PERM_READ, WASM_TLB_PERM_WRITE], [1, 2]);
    assert_eq!(
        [size_of::<E>(), align_of::<E>(), offset_of!(E, tag_vpn)],
        [16, 8, 0]
    );
    assert_eq!(
        [offset_of!(E, host_delta), offset_of!(E, perm_flags)],
        [8, 12]
    );
    assert_eq!(E::INVALID, E::default());

    let max_vpn = u64::MAX >> 12;
    assert_eq!(
        [E::make_tag(0), E::make_tag(max_vpn)],
        [1, (max_vpn << 1) | 1]
    );
    assert_eq!([E::make_tag(max_vpn + 1), E::make_tag(u64::MAX)], [0, 0]);
    assert_eq!(
        [
            E::slot_index(0),
            E::slot_index(0x105),
            E::slot_index(u64::MAX)
        ],
        [0, 5, 255]
    );
    let perms = [
        E::perm_flags_from_rw(false, false),
        E::perm_flags_from_rw(true, false),
        E::perm_flags_from_rw(false, true),
        E::perm_flags_from_rw(true, true),
    ];
    assert_eq!(perms, [0, 1, 2, 3]);
    let r = WASM_TLB_PERM_READ;
    let w = WASM_TLB_PERM_WRITE;
    for bad in [
        E::from_page(max_vpn + 1, 0x1_0000, r),
        E::from_page(0x10, 0xffff_f000, r),
        E::from_page(0x10, u32::MAX, w),
        E::from_page(0x10, 0x1_0000, 0),
        E::from_page(0x10, 0x1_0000, 0x100),
    ] {
        assert_eq!(bad, E::INVALID);
    }
    assert_eq!(
        E::from_page(0x10, 0xffff_e000, r)
            .host_delta
            .wrapping_add(0x1_0fff),
        0xffff_efff
    );
    let hi = E::from_page(max_vpn, 0x3_0000, RW);
    assert_eq!(hi.tag_vpn, (max_vpn << 1) | 1);
    assert_eq!(
        [hi.host_delta.wrapping_add(u64::MAX as u32), hi.perm_flags],
        [0x3_0fff, RW]
    );
    assert_eq!(
        E::from_page(0x80, 0x1_0000, r)
            .host_delta
            .wrapping_add(0x8_0123),
        0x1_0123
    );
}

#[test]
fn options_determinism_and_error_cases() {
    let def = WasmCompileOptions::default();
    assert!(!def.enable_tlb && !def.enable_self_loop);
    assert_eq!(
        [def.max_superblock_blocks, def.max_superblock_insns],
        [1, 64]
    );
    let fast = WasmCompileOptions::fast();
    assert!(fast.enable_tlb && fast.enable_self_loop && fast.enable_extensions);
    assert_eq!(
        [fast.max_superblock_blocks, fast.max_superblock_insns],
        [32, 256]
    );

    let blk = add_blk(0x4000, 4);
    let mc = compile_opt_block_to_wasm(&blk, WasmHelperIndices::default()).expect("compat");
    let md = compile_opt_block_with_options(&blk, def).expect("default");
    assert!(mc.wasm_bytes.starts_with(b"\0asm\x01\x00\x00\x00"));
    assert_eq!(mc.wasm_bytes, md.wasm_bytes);
    let f1 = compile_opt_block_with_options(&blk, fast).expect("f1");
    let f2 = compile_opt_block_with_options(&blk, fast).expect("f2");
    assert_eq!(f1.wasm_bytes, f2.wasm_bytes);

    let empty = mk_blk(0x5000, Vec::new());
    let e1 = compile_opt_block_to_wasm(&empty, WasmHelperIndices::default());
    assert!(matches!(
        e1,
        Err(JitError::UnsupportedBlock { pc: 0x5000, .. })
    ));
    assert!(matches!(
        compile_opt_superblock_to_wasm(&[], fast),
        Err(JitError::UnsupportedBlock { .. })
    ));
    assert!(matches!(
        compile_opt_unit_for_host(&[], fast),
        Err(JitError::UnsupportedBlock { .. })
    ));
    let mut bad = add_blk(0x6000, 4);
    bad.insts[0].insn_index = 5;
    let e2 = compile_opt_block_with_options(&bad, fast);
    assert!(matches!(e2, Err(JitError::InvalidBlock { pc: 0x6000, .. })));
}

#[test]
fn superblock_metadata_ranges_exits_and_ctx_filtering() {
    let mut cbr_mis = iops(0x1000, 4, 0, vec![cbr(0x1008, R1)]);
    cbr_mis.next_ctx_w0 = 1;
    let b0 = mk_blk(
        0x1000,
        vec![cbr_mis, iops(0x1004, 4, 1, vec![cbr(0x2000, R0)])],
    );
    let b1 = mk_blk(0x1008, vec![iops(0x1008, 4, 0, vec![cbr(0x1000, R2)])]);
    let mut b0_dup = add_blk(0x1000, 12);
    b0_dup.min_regs_bytes = 9999;
    let mut b_ctx_bad = add_blk(0x3000, 4);
    b_ctx_bad.entry_ctx.words[0] = 1;
    let mut b_mask_bad = add_blk(0x3004, 4);
    b_mask_bad.addr_mask = 0xffff_ffff;
    let b_empty = mk_blk(0x3008, Vec::new());
    let b2 = mk_blk(0x4000, vec![iops(0x4000, 4, 0, vec![br(0x2000)])]);
    let b3 = mk_blk(0x1006, vec![iops(0x1006, 8, 0, vec![br(0x2000)])]);
    let input = vec![b0, b1, b0_dup, b_ctx_bad, b_mask_bad, b_empty, b2, b3];
    let fast = WasmCompileOptions::fast();

    let ul = compile_opt_unit_for_host(&input, fast).expect("unit");
    assert_eq!(ul.entry_pc, 0x1000);
    assert_eq!(
        [
            ul.block_count,
            ul.insn_count,
            ul.min_regs_bytes,
            ul.min_unique_bytes
        ],
        [4, 5, 64, 64]
    );
    assert!(ul.has_self_loop && ul.uses_tlb);
    let r0 = WasmCodeRange {
        start: 0x1000,
        len: 0x0e,
    };
    let r1 = WasmCodeRange {
        start: 0x4000,
        len: 0x04,
    };
    assert_eq!(ul.covered_ranges, vec![r0, r1]);
    assert_eq!(ul.exit_targets, vec![0x1008, 0x100c, 0x2000]);

    let nl = WasmCompileOptions {
        enable_self_loop: false,
        enable_tlb: false,
        ..fast
    };
    let unl = compile_opt_unit_for_host(&input, nl).expect("no loop");
    assert!(!unl.has_self_loop && !unl.uses_tlb);
    assert_eq!(unl.exit_targets, vec![0x1000, 0x1008, 0x100c, 0x2000]);

    let c0 = WasmCompileOptions {
        max_superblock_blocks: 0,
        ..fast
    };
    assert_eq!(
        compile_opt_unit_for_host(&input, c0)
            .expect("c0")
            .block_count,
        1
    );
    let many: Vec<OptBlock> = (0u64..40).map(|i| add_blk(0x8000 + i * 4, 4)).collect();
    let c64 = WasmCompileOptions {
        max_superblock_blocks: 64,
        ..fast
    };
    assert_eq!(
        compile_opt_unit_for_host(&many, c64)
            .expect("c64")
            .block_count,
        32
    );
}

const NODE_HARNESS: &str = r#"const fs=require('fs'),cfg=JSON.parse(fs.readFileSync(process.argv[2],'utf8')),wb=fs.readFileSync(cfg.wasmPath);
if(!WebAssembly.validate(wb))throw new Error('invalid wasm');
const memory=new WebAssembly.Memory({initial:16}),u8=new Uint8Array(memory.buffer),dv=new DataView(memory.buffer),REGS=0,UNIQ=0x10000,CTX=0x20000,TLB=cfg.useTlb?0x21000:0;
if(cfg.initRegsHex)u8.set(Buffer.from(cfg.initRegsHex,'hex'),REGS);
for(const r of cfg.regs)dv.setBigUint64(REGS+r.off,BigInt(r.val),true);
for(const p of cfg.hostPages)u8.set(Buffer.from(p.hex,'hex'),p.base);
for(const e of cfg.tlbEntries){const s=0x21000+e.slot*16;dv.setBigUint64(s,BigInt(e.tag),true);dv.setUint32(s+8,e.delta>>>0,true);dv.setUint32(s+12,e.perm>>>0,true);}
const mb=BigInt(cfg.memBase),gm=Buffer.from(cfg.memHex,'hex'),ex=new Map(cfg.extraBytes.map(b=>[BigInt(b.addr),b.val&255]));
const rd=a=>{const o=a-mb;return o>=0n&&o<BigInt(gm.length)?gm[Number(o)]:(ex.has(a)?ex.get(a):null);};
const wr=(a,v)=>{const o=a-mb;if(o>=0n&&o<BigInt(gm.length)){gm[Number(o)]=v&255;return true;}if(ex.has(a)){ex.set(a,v&255);return true;}return false;};
dv.setBigUint64(CTX,BigInt(cfg.entryPc),true);dv.setBigUint64(CTX+8,BigInt(cfg.initExec),true);dv.setBigUint64(CTX+16,BigInt(cfg.budget),true);
dv.setUint32(CTX+24,UNIQ,true);dv.setUint32(CTX+28,0,true);dv.setUint32(CTX+32,cfg.ctxW0>>>0,true);dv.setUint32(CTX+36,0,true);dv.setUint32(CTX+40,TLB>>>0,true);
let lc=0,sc=0,bc=0;
const env={memory,
  mem_load(c,a,sz){lc++;a=BigInt.asUintN(64,a);let o=0n;for(let i=0;i<sz;i++){const b=rd(BigInt.asUintN(64,a+BigInt(i)));if(b===null){dv.setUint32(c+28,3,true);return 0n;}o|=BigInt(b)<<BigInt(i*8);}return o;},
  mem_store(c,a,v,sz){sc++;a=BigInt.asUintN(64,a);v=BigInt.asUintN(64,v);for(let i=0;i<sz;i++){if(!wr(BigInt.asUintN(64,a+BigInt(i)),Number((v>>BigInt(i*8))&255n))){dv.setUint32(c+28,3,true);return 2;}}return cfg.smcOnStore>0&&sc===cfg.smcOnStore?1:0;},
  bailout(c,p){bc++;dv.setUint32(c+28,2,true);dv.setBigUint64(c,BigInt.asUintN(64,p),true);return 2;}};
const rc=new WebAssembly.Instance(new WebAssembly.Module(wb),{env}).exports.run(REGS,CTX),hx=(a,n)=>Buffer.from(u8.subarray(a,a+n)).toString('hex');
process.stdout.write([`rc=${rc}`,`next_pc=${dv.getBigUint64(CTX,true)}`,`exec=${dv.getBigUint64(CTX+8,true)}`,`budget=${dv.getBigUint64(CTX+16,true)}`,`exit_reason=${dv.getUint32(CTX+28,true)}`,`next_ctx_w0=${dv.getUint32(CTX+32,true)}`,`load_calls=${lc}`,`store_calls=${sc}`,`bailout_calls=${bc}`,`regs_hex=${hx(REGS,cfg.dumpRegsLen)}`,`mem_hex=${gm.toString('hex')}`,...cfg.hostPages.map((p,i)=>`host_${i}=${hx(p.base,p.dumpLen)}`)].join('\n')+'\n');"#;

struct RegInit {
    off: u32,
    val: u64,
}
struct HostPage {
    base: u32,
    bytes: Vec<u8>,
    dump_len: usize,
}
struct TlbInit {
    slot: usize,
    entry: WasmTlbEntry,
}
struct ExtraByte {
    addr: u64,
    val: u8,
}
#[derive(Default)]
struct NodeCase {
    entry_pc: u64,
    ctx_w0: u32,
    init_exec: u64,
    budget: u64,
    use_tlb: bool,
    smc_on_store: u32,
    init_regs: Vec<u8>,
    dump_regs_len: usize,
    regs: Vec<RegInit>,
    mem_base: u64,
    mem_bytes: Vec<u8>,
    extra: Vec<ExtraByte>,
    host_pages: Vec<HostPage>,
    tlb: Vec<TlbInit>,
}
impl NodeCase {
    fn new() -> Self {
        Self {
            entry_pc: 0x4000,
            budget: 100,
            dump_regs_len: 64,
            mem_base: 0x1_0000,
            mem_bytes: vec![0; 16],
            ..Self::default()
        }
    }
    fn reg(&mut self, off: u32, val: u64) -> &mut Self {
        self.regs.push(RegInit { off, val });
        self
    }
    fn cfg(&mut self, pc: u64, budget: u64) -> &mut Self {
        self.entry_pc = pc;
        self.budget = budget;
        self
    }
    fn map_tlb(&mut self, vpn: u64, base: u32, perm: u32, bytes: Vec<u8>, dump_len: usize) {
        self.use_tlb = true;
        let entry = WasmTlbEntry::from_page(vpn, base, perm);
        let slot = WasmTlbEntry::slot_index(vpn);
        self.tlb.push(TlbInit { slot, entry });
        self.host_pages.push(HostPage {
            base,
            bytes,
            dump_len,
        });
    }
}

struct NodeResult {
    rc: i32,
    next_pc: u64,
    exec: u64,
    budget: u64,
    exit_reason: u32,
    next_ctx_w0: u32,
    load_calls: u32,
    store_calls: u32,
    bailout_calls: u32,
    regs: Vec<u8>,
    mem: Vec<u8>,
    host: Vec<Vec<u8>>,
}
fn le64(buf: &[u8]) -> u64 {
    u64::from_le_bytes(buf[..8].try_into().expect("le64"))
}
impl NodeResult {
    fn r64(&self, off: u32) -> u64 {
        le64(&self.regs[off as usize..])
    }
}

fn has_node() -> bool {
    matches!(Command::new("node").arg("--version").output(), Ok(o) if o.status.success())
}
fn hex_enc(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 0xf) as usize] as char);
    }
    s
}
fn hex_dec(s: &str) -> Vec<u8> {
    s.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| {
            let hi = (c[0] as char).to_digit(16).expect("hi") as u8;
            let lo = (c[1] as char).to_digit(16).expect("lo") as u8;
            (hi << 4) | lo
        })
        .collect()
}
fn join_map<T>(items: &[T], f: impl Fn(&T) -> String) -> String {
    items.iter().map(f).collect::<Vec<_>>().join(",")
}
fn run_r0(wasm: &[u8], pc: u64, budget: u64, r0: u64) -> NodeResult {
    run_node(wasm, |c| {
        c.cfg(pc, budget).reg(R0, r0);
    })
}
fn run_node(wasm: &[u8], setup: impl FnOnce(&mut NodeCase)) -> NodeResult {
    let mut c = NodeCase::new();
    setup(&mut c);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("gndli-w7wasm-{}-{seq}", std::process::id()));
    fs::create_dir_all(&dir).expect("mkdir");
    let wp = dir.join("u.wasm");
    let jp = dir.join("r.js");
    let cp = dir.join("c.json");
    fs::write(&wp, wasm).expect("wasm");
    fs::write(&jp, NODE_HARNESS).expect("js");
    let rj = join_map(&c.regs, |r| {
        format!(r#"{{"off":{},"val":"{}"}}"#, r.off, r.val)
    });
    let hj = join_map(&c.host_pages, |p| {
        format!(
            r#"{{"base":{},"hex":"{}","dumpLen":{}}}"#,
            p.base,
            hex_enc(&p.bytes),
            p.dump_len
        )
    });
    let tj = join_map(&c.tlb, |e| {
        let en = e.entry;
        format!(
            r#"{{"slot":{},"tag":"{}","delta":{},"perm":{}}}"#,
            e.slot, en.tag_vpn, en.host_delta, en.perm_flags
        )
    });
    let ej = join_map(&c.extra, |b| {
        format!(r#"{{"addr":"{}","val":{}}}"#, b.addr, b.val)
    });
    let esc = wp
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let ir = hex_enc(&c.init_regs);
    let mh = hex_enc(&c.mem_bytes);
    let cfg = format!(
        r#"{{"wasmPath":"{esc}","entryPc":"{pc}","ctxW0":{w0},"initExec":"{ie}","budget":"{b}","useTlb":{ut},"smcOnStore":{sm},"initRegsHex":"{ir}","dumpRegsLen":{dr},"regs":[{rj}],"memBase":"{mb}","memHex":"{mh}","extraBytes":[{ej}],"hostPages":[{hj}],"tlbEntries":[{tj}]}}"#,
        pc = c.entry_pc,
        w0 = c.ctx_w0,
        ie = c.init_exec,
        b = c.budget,
        ut = c.use_tlb,
        sm = c.smc_on_store,
        dr = c.dump_regs_len,
        mb = c.mem_base,
    );
    fs::write(&cp, cfg).expect("cfg");
    let out = Command::new("node")
        .args([&jp, &cp])
        .output()
        .expect("node");
    fs::remove_dir_all(&dir).expect("rm tmp");
    assert!(
        out.status.success(),
        "node: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = String::from_utf8(out.stdout).expect("utf8");
    let kv: BTreeMap<&str, &str> = txt.lines().filter_map(|l| l.split_once('=')).collect();
    let p64 = |k: &str| kv[k].parse::<u64>().expect(k);
    let p32 = |k: &str| kv[k].parse::<u32>().expect(k);
    let host = (0..c.host_pages.len())
        .map(|i| hex_dec(kv[format!("host_{i}").as_str()]))
        .collect();
    NodeResult {
        rc: kv["rc"].parse().expect("rc"),
        next_pc: p64("next_pc"),
        exec: p64("exec"),
        budget: p64("budget"),
        exit_reason: p32("exit_reason"),
        next_ctx_w0: p32("next_ctx_w0"),
        load_calls: p32("load_calls"),
        store_calls: p32("store_calls"),
        bailout_calls: p32("bailout_calls"),
        regs: hex_dec(kv["regs_hex"]),
        mem: hex_dec(kv["mem_hex"]),
        host,
    }
}

#[test]
fn node_tlb_bypass_hit_miss_and_cross_page() {
    if !has_node() {
        return;
    }
    let opts = WasmCompileOptions::fast();
    let m8 = compile_opt_block_with_options(&rw_blk(8), opts).expect("rw8");
    let mut mem = vec![0u8; 64];
    mem[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let bypass = run_node(&m8.wasm_bytes, |c| {
        c.reg(R0, 0x1_0000).reg(R2, 0xdead_beef_cafe_babe);
        c.mem_bytes = mem;
    });
    assert_eq!([bypass.load_calls, bypass.store_calls], [1, 1]);
    assert_eq!(bypass.r64(R1), 0x1122_3344_5566_7788);
    assert_eq!(le64(&bypass.mem), 0xdead_beef_cafe_babe);

    for size in [1u8, 2, 4, 8] {
        let m = compile_opt_block_with_options(&rw_blk(size), opts).expect("rw");
        let mut page = vec![0u8; 4096];
        page[0x20..0x28].copy_from_slice(&0x0123_4567_89ab_cdefu64.to_le_bytes());
        let res = run_node(&m.wasm_bytes, |c| {
            c.mem_base = 0x9_0000;
            c.reg(R0, 0x1_0020).reg(R2, 0xfedc_ba98_7654_3210);
            c.map_tlb(0x10, 0x3_0000, RW, page, 0x30);
        });
        let mask = u64::MAX >> (64 - u32::from(size) * 8);
        assert_eq!([res.load_calls, res.store_calls], [0, 0], "size {size}");
        assert_eq!(res.r64(R1), 0x0123_4567_89ab_cdef & mask);
        assert_eq!(
            le64(&res.host[0][0x20..]) & mask,
            0xfedc_ba98_7654_3210 & mask
        );
    }

    let hi_vpn = u64::MAX >> 12;
    let mut hi_page = vec![0u8; 4096];
    hi_page[0xfff] = 0x9b;
    let cases = [
        [0x1_0ffc, 8, 0],
        [0x1_0fff, 2, 0],
        [u64::MAX, 2, 0],
        [0x1_0ff8, 8, 1],
        [0x1_0ffe, 2, 1],
        [u64::MAX, 1, 1],
    ];
    for [addr, sz, hit] in cases {
        let m = compile_opt_block_with_options(&rw_blk(sz as u8), opts).expect("rw");
        let res = run_node(&m.wasm_bytes, |c| {
            c.mem_base = 0x9_0000;
            c.reg(R0, addr).reg(R2, 0x1234_5678);
            for i in 0u64..8 {
                let val = (0x50 + i) as u8;
                c.extra.push(ExtraByte {
                    addr: 0x1_0ffc + i,
                    val,
                });
            }
            c.extra.push(ExtraByte {
                addr: u64::MAX,
                val: 0x34,
            });
            c.extra.push(ExtraByte { addr: 0, val: 0x12 });
            c.map_tlb(0x10, 0x3_0000, RW, vec![0xaa; 4096], 0);
            c.map_tlb(hi_vpn, 0x4_0000, RW, hi_page.clone(), 0);
        });
        let want = u32::from(hit == 0);
        assert_eq!([res.load_calls, res.store_calls], [want, want], "{addr:#x}");
        if addr == u64::MAX {
            assert_eq!(res.r64(R1), if sz == 2 { 0x1234 } else { 0x9b });
        }
    }

    let ro = run_node(&m8.wasm_bytes, |c| {
        c.reg(R0, 0x1_0000).reg(R2, 0x7777);
        c.map_tlb(0x10, 0x3_0000, WASM_TLB_PERM_READ, vec![0x22; 4096], 0);
    });
    assert_eq!([ro.load_calls, ro.store_calls], [0, 1]);
    assert_eq!(ro.r64(R1), 0x2222_2222_2222_2222);
}

#[test]
fn node_self_loop_budget_bailout_and_smc() {
    if !has_node() {
        return;
    }
    let opts = WasmCompileOptions::fast();
    let cd = mk_blk(
        0x4000,
        vec![
            i1(0x4000, 4, 0, subi(R0, 1)),
            i1(0x4004, 4, 1, cbr(0x4000, R0)),
        ],
    );
    let u = compile_opt_unit_for_host(&[cd], opts).expect("cd");
    assert!(u.has_self_loop && u.exit_targets == vec![0x4008]);
    let r = run_r0(&u.wasm_bytes, 0x4000, 1000, 25);
    assert_eq!(r.rc, 0);
    assert_eq!(
        [r.r64(R0), r.exec, r.budget, r.next_pc],
        [0, 50, 950, 0x4008]
    );

    let inf = mk_blk(
        0x4000,
        vec![
            i1(0x4000, 4, 0, addi(R0, 1)),
            i1(0x4004, 4, 1, addi(R1, 2)),
            i1(0x4008, 4, 2, br(0x4000)),
        ],
    );
    let ui = compile_opt_unit_for_host(&[inf], opts).expect("inf");
    assert!(ui.has_self_loop && ui.exit_targets.is_empty());
    let exh = run_node(&ui.wasm_bytes, |c| {
        c.init_exec = 100;
        c.budget = 31;
    });
    assert_eq!(exh.rc, JitExitReason::BudgetExhausted as i32);
    assert_eq!(exh.exit_reason, JitExitReason::BudgetExhausted as u32);
    assert_eq!(
        [exh.r64(R0), exh.r64(R1), exh.exec, exh.budget],
        [10, 20, 130, 1]
    );
    assert_eq!(exh.next_pc, 0x4000);
    let tiny = run_node(&ui.wasm_bytes, |c| {
        c.init_exec = 7;
        c.budget = 2;
    });
    assert_eq!(tiny.rc, JitExitReason::BudgetExhausted as i32);
    assert_eq!([tiny.exec, tiny.budget], [7, 2]);

    // Div-by-zero bailout at insn_index 0 on iter 4 preserves 3 iterations & rolls back R2.
    let div_op = OptOp::DivRem {
        op: PcodeOp::IntDiv,
        dst: dreg(R1, 8),
        lhs: imm(100, 8),
        rhs: reg(R0, 8),
    };
    let mut div_inst = iops(0x4000, 4, 0, vec![addi(R2, 99), div_op]);
    if let OptInstKind::Ops { undo_slots, .. } = &mut div_inst.kind {
        undo_slots.push(UndoSlot {
            reg_offset: R2,
            size: 8,
        });
    }
    let latch = iops(0x4004, 4, 1, vec![subi(R0, 1), br(0x4000)]);
    let md =
        compile_opt_block_with_options(&mk_blk(0x4000, vec![div_inst, latch]), opts).expect("div");
    let bail = run_r0(&md.wasm_bytes, 0x4000, 100, 3);
    assert_eq!(bail.rc, JitExitReason::BailoutToInterp as i32);
    assert_eq!(bail.bailout_calls, 1);
    assert_eq!([bail.exec, bail.budget, bail.r64(R2)], [6, 94, 297]);

    // Single-insn StoreRam + Branch on RO (code-cache) page triggers SMC on 3rd iteration.
    let st = OptOp::StoreRam {
        addr: imm(0x1_0000, 8),
        val: reg(R0, 8),
    };
    let smc_blk = mk_blk(
        0x4000,
        vec![iops(0x4000, 4, 0, vec![st, addi(R0, 1), br(0x4000)])],
    );
    let ms = compile_opt_block_with_options(&smc_blk, opts).expect("smc");
    let smc = run_node(&ms.wasm_bytes, |c| {
        c.smc_on_store = 3;
        c.reg(R0, 10);
        c.map_tlb(0x10, 0x3_0000, WASM_TLB_PERM_READ, vec![0; 4096], 0);
    });
    assert_eq!(smc.rc, JitExitReason::Smc as i32);
    assert_eq!(smc.store_calls, 3);
    assert_eq!(
        [smc.exec, smc.budget, smc.r64(R0), smc.next_pc],
        [3, 97, 13, 0x4000]
    );
}

#[test]
fn node_superblock_diamond_loop_and_ctx_switch() {
    if !has_node() {
        return;
    }
    let opts = WasmCompileOptions::fast();
    let b0 = mk_blk(0x1000, vec![i1(0x1000, 4, 0, cbr(0x100c, R0))]);
    let b1 = mk_blk(
        0x1004,
        vec![
            i1(0x1004, 4, 0, mov_i(R1, 10)),
            i1(0x1008, 4, 1, br(0x1014)),
        ],
    );
    let b2 = mk_blk(0x100c, vec![i1(0x100c, 8, 0, mov_i(R1, 20))]);
    let b3 = mk_blk(0x1014, vec![i1(0x1014, 4, 0, addi(R1, 5))]);
    let d = compile_opt_unit_for_host(&[b0, b1, b2, b3], opts).expect("diamond");
    assert!(d.block_count == 4 && !d.has_self_loop && d.exit_targets == vec![0x1018]);

    let left = run_r0(&d.wasm_bytes, 0x1000, 100, 0);
    assert_eq!([left.r64(R1), left.exec, left.next_pc], [15, 4, 0x1018]);
    let right = run_r0(&d.wasm_bytes, 0x1000, 100, 1);
    assert_eq!([right.r64(R1), right.exec, right.next_pc], [25, 3, 0x1018]);
    let mid = run_r0(&d.wasm_bytes, 0x1000, 2, 0);
    assert_eq!(mid.rc, JitExitReason::BudgetExhausted as i32);
    assert_eq!([mid.exec, mid.budget, mid.next_pc], [1, 1, 0x1004]);

    let h = mk_blk(
        0x2000,
        vec![i1(
            0x2000,
            4,
            0,
            alu(PcodeOp::IntAdd, R1, reg(R1, 8), reg(R0, 8)),
        )],
    );
    let l = mk_blk(
        0x2004,
        vec![
            i1(0x2004, 4, 0, subi(R0, 1)),
            i1(0x2008, 4, 1, cbr(0x2000, R0)),
        ],
    );
    let lsb = compile_opt_unit_for_host(&[h, l], opts).expect("lsb");
    assert!(lsb.block_count == 2 && lsb.has_self_loop);
    let sum = run_r0(&lsb.wasm_bytes, 0x2000, 1000, 10);
    assert_eq!([sum.r64(R1), sum.exec, sum.next_pc], [55, 30, 0x200c]);

    let mut sw_i = i1(0x3000, 4, 0, br(0x3004));
    sw_i.next_ctx_w0 = 1;
    let sw_blks = [mk_blk(0x3000, vec![sw_i]), add_blk(0x3004, 4)];
    let swm = compile_opt_superblock_to_wasm(&sw_blks, opts).expect("sw");
    let swr = run_node(&swm.wasm_bytes, |c| c.entry_pc = 0x3000);
    assert_eq!([swr.next_pc, swr.exec, swr.r64(R0)], [0x3004, 1, 0]);
    assert_eq!(swr.next_ctx_w0, 1);
}

const ISA_SPECS: &str = "\
x86_l|x86:LE:64:default|4883e80175fa|RAX=a|RAX,ZF|20|1
x86_m|x86:LE:64:default|49894208498b5a08|RAX=cafebabe12345678,R10=10000|RAX,RBX,R10|2|2
a64_l|AARCH64:LE:64:v8A|000400f1e1ffff54|x0=8|x0,ZR|16|1
a64_m|AARCH64:LE:64:v8A|400500f9440540f9|x0=1122334455667788,x10=10000|x0,x4,x10|2|2
arm_l|ARM:LE:32:v8|010050e2fdffff1a|r0=6|r0,ZR|12|1
arm_m|ARM:LE:32:v8|04108ae504009ae5|r1=12345678,r10=10000|r0,r1,r10|2|2
t2_l|ARM:LE:32:v8|0138fdd1|r0=7|r0,ZR|14|5
t2_m|ARM:LE:32:v8|48604a68|r0=abcdef01,r1=10000|r0,r1,r2|2|6
rv_l|RISCV:LE:64:default|1305f5ffe31e05fe|a0=9|a0|18|1
rv_m|RISCV:LE:64:default|2334b90003358900|a1=9988776655443322,s2=10000|a0,a1,s2|2|2";

fn load_isa(sleigh: &Path, cache: &Path, lang: &str) -> Arc<CompiledIsa> {
    let is_gcc = lang.starts_with("x86:") || lang.starts_with("RISCV:");
    let comp = if is_gcc { Some("gcc") } else { Some("default") };
    Arc::new(LanguageRegistry::load_or_refresh_cached(sleigh, cache, lang, comp).expect("load isa"))
}
fn single_bb(isa: &CompiledIsa, pc: u64, context: ContextState, code: &[u8]) -> BasicBlock {
    let sp = isa.info().default_space;
    let addr = Address::new(sp, pc);
    let decoded = isa.decode(addr, code, context).expect("dec");
    let bytes_len = decoded.len;
    let key = LiftKey {
        spec_digest: isa.spec_digest(),
        addr,
        context,
        bytes_len,
        bytes_hash: [0; 32],
    };
    BasicBlock {
        id: BlockId(1),
        range: AddrRange::from_len(sp, pc, u64::from(bytes_len)).expect("rng"),
        insts: vec![LiftedInst { key, decoded }],
        edges: Vec::new(),
    }
}

fn verify_isa(isa: &Arc<CompiledIsa>, row: &[&str], backend: &mut WasmJitBackend) {
    let name = row[0];
    let code = hex_dec(row[2]);
    let steps: u64 = row[5].parse().expect("steps");
    let flags: u8 = row[6].parse().expect("flags");
    let pc = 0x4000u64;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(isa));
    let sp = emu.isa_info().default_space;
    let mmu = emu.mmu_mut();
    let rwx = PagePerm::RWX | PagePerm::INIT;
    let rw = PagePerm::RW | PagePerm::INIT;
    mmu.map_range(Address::new(sp, pc), 0x1000, rwx)
        .expect("mc");
    mmu.write_bytes_raw(Address::new(sp, pc), &code, true)
        .expect("wc");
    mmu.map_range(Address::new(sp, 0x1_0000), 0x1000, rw)
        .expect("md");
    emu.add_breakpoint(Address::new(sp, pc + code.len() as u64));
    let mut ctx = emu.isa_info().default_context;
    if (flags & F_THUMB) != 0 {
        emu.isa_info()
            .set_context_field(&mut ctx, "TMode", 1)
            .expect("TMode");
        emu.set_reg("TB", 1).expect("TB");
    }
    emu.set_context(ctx);
    for item in row[3].split(',') {
        let (rn, hx) = item.split_once('=').expect("init kv");
        emu.set_reg(rn, u128::from_str_radix(hx, 16).expect("hex"))
            .expect("set reg");
    }
    emu.set_pc(Address::new(sp, pc));

    let opts = WasmCompileOptions::fast();
    let before = backend.compiled_count();
    let unit: WasmCompiledUnit = backend
        .compile_unit(&mut emu, pc, ctx.words[0], opts)
        .expect("u");
    assert_eq!(backend.compiled_count(), before + 1);
    assert!(
        unit.uses_tlb && unit.has_self_loop == ((flags & F_LOOP) != 0),
        "{name}"
    );
    assert_eq!(
        unit.wasm_bytes,
        compile_block_for_host(&mut emu, pc, ctx.words[0], opts)
            .expect("u2")
            .wasm_bytes
    );

    let min_regs = 0x6000usize;
    let init_regs = emu.cpu_mut().reg_file.split_mut(min_regs, 0x2000).0[..min_regs].to_vec();
    let _exit = emu.run(steps);
    let exp_regs = emu.cpu_mut().reg_file.split_mut(min_regs, 0x2000).0[..min_regs].to_vec();
    let mut exp_mem = vec![0u8; 64];
    emu.mmu()
        .read_bytes_ro(Address::new(sp, 0x1_0000), &mut exp_mem)
        .expect("rm");

    let res = run_node(&unit.wasm_bytes, |c| {
        c.ctx_w0 = ctx.words[0];
        c.cfg(pc, steps);
        c.init_regs = init_regs;
        c.dump_regs_len = min_regs;
        c.mem_bytes = vec![0; 64];
        c.map_tlb(0x10, 0x4_0000, RW, vec![0; 4096], 64);
    });
    assert_eq!(res.rc, 0, "{name}");
    assert_eq!(
        [res.next_pc, res.exec],
        [emu.pc().offset, emu.icount()],
        "{name}"
    );
    if (flags & F_TLB) != 0 {
        assert_eq!([res.load_calls, res.store_calls], [0, 0], "{name}");
        assert_eq!(res.host[0], exp_mem, "{name} mem");
    }
    for rn in row[4].split(',') {
        let vn = isa.info().registers.varnode_by_name(rn).expect("reg");
        let range = vn.offset as usize..(vn.offset + u64::from(vn.size)) as usize;
        assert_eq!(res.regs[range.clone()], exp_regs[range], "{name} {rn}");
    }
}

#[test]
fn real_five_isa_host_compile_and_parity() {
    let sleigh_dir = ["GONDELI_GHIDRA_SLA_DIR", "GONDELI_SLEIGH_DIR"]
        .into_iter()
        .find_map(|v| {
            let p = PathBuf::from(env::var_os(v)?);
            p.is_dir().then_some(p)
        });
    let Some(sleigh_dir) = sleigh_dir else { return };
    if !has_node() {
        return;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let cache = env::temp_dir().join(format!("gndli-w7wasm-isa-{}-{seq}", std::process::id()));
    let mut backend = WasmJitBackend::new();
    let mut cur_lang = "";
    let mut cur_isa: Option<Arc<CompiledIsa>> = None;
    for line in ISA_SPECS.lines() {
        let row: Vec<&str> = line.split('|').collect();
        if cur_lang != row[1] {
            drop(cur_isa.take());
            cur_isa = Some(load_isa(&sleigh_dir, &cache, row[1]));
            cur_lang = row[1];
        }
        verify_isa(cur_isa.as_ref().expect("isa"), &row, &mut backend);
    }

    let rv = cur_isa.as_ref().expect("rv");
    let mut emu = Emulator::from_compiled_isa(Arc::clone(rv));
    let sp = emu.isa_info().default_space;
    let code = hex_dec("1305150013051500");
    let rwx = PagePerm::RWX | PagePerm::INIT;
    emu.mmu_mut()
        .map_range(Address::new(sp, 0x4000), 0x1000, rwx)
        .expect("mc");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(sp, 0x4000), &code, true)
        .expect("wc");
    let w0 = emu.context().words[0];
    let opts = WasmCompileOptions::fast();
    emu.add_breakpoint(Address::new(sp, 0x4004));
    let tr = compile_block_for_host(&mut emu, 0x4000, w0, opts).expect("bp trunc");
    assert_eq!(tr.insn_count, 1);
    assert_eq!(
        tr.covered_ranges,
        vec![WasmCodeRange {
            start: 0x4000,
            len: 4
        }]
    );
    emu.add_breakpoint(Address::new(sp, 0x4000));
    let ep = compile_block_for_host(&mut emu, 0x4000, w0, opts);
    assert!(matches!(
        ep,
        Err(JitError::UnsupportedBlock { pc: 0x4000, .. })
    ));

    let bb0 = single_bb(rv, 0x4000, emu.context(), &code[..4]);
    let bb1 = single_bb(rv, 0x4004, emu.context(), &code[4..]);
    let sb = compile_superblock_to_wasm(&[bb0, bb1], rv.info(), opts).expect("sb");
    assert!(sb.wasm_bytes.starts_with(b"\0asm\x01\x00\x00\x00"));

    // Verify direct-call tracing + in-Wasm return dispatch (`jal ra, +12; addi a0, a0, -1; bne a0, x0, -8; ret`).
    // 0x4000: jal ra, 0x4010 (0x010000ef) | 0x4004: addi a0, a0, -1 (0xfff50513)
    // 0x4008: bne a0, x0, 0x4000 (0xfe051ce3) | 0x400c: ebreak/nop | 0x4010: addi a1, a1, 3 (0x00358593) | 0x4014: jalr x0, 0(ra) (0x00008067)
    let call_code = hex_dec("ef0000011305f5ffe31c05fe130000009385350067800000");
    let mut ce = Emulator::from_compiled_isa(Arc::clone(rv));
    ce.mmu_mut()
        .map_range(Address::new(sp, 0x4000), 0x1000, rwx)
        .expect("mc2");
    ce.mmu_mut()
        .write_bytes_raw(Address::new(sp, 0x4000), &call_code, true)
        .expect("wc2");
    ce.add_breakpoint(Address::new(sp, 0x400c));
    ce.set_reg("a0", 5).expect("a0");
    ce.set_reg("a1", 0).expect("a1");
    ce.set_pc(Address::new(sp, 0x4000));
    let cw = ce.context().words[0];
    let call_unit = compile_block_for_host(&mut ce, 0x4000, cw, opts).expect("call_u");
    assert!(call_unit.block_count >= 3 && call_unit.has_self_loop);
    let min_r = 0x6000usize;
    let init_r = ce.cpu_mut().reg_file.split_mut(min_r, 0x2000).0[..min_r].to_vec();
    let _ex = ce.run(100);
    let cr = run_node(&call_unit.wasm_bytes, |c| {
        c.ctx_w0 = cw;
        c.cfg(0x4000, 100);
        c.init_regs = init_r;
        c.dump_regs_len = min_r;
    });
    assert_eq!(
        [cr.rc as u64, cr.next_pc, cr.exec],
        [0, 0x400c, ce.icount()]
    );
    let a1_vn = rv.info().registers.varnode_by_name("a1").expect("a1");
    assert_eq!(cr.r64(a1_vn.offset as u32), 15);
    fs::remove_dir_all(&cache).expect("rm cache");
}

#[test]
fn node_extensions_float_intra_arm_bail_span_and_pair() {
    if !has_node() {
        return;
    }
    let opts = WasmCompileOptions {
        strict_fp: false,
        ..WasmCompileOptions::fast()
    };

    // 1) Scalar IEEE-754 f32 arithmetic + conversions + comparison.
    let fp_ops = vec![
        OptOp::Float {
            op: PcodeOp::FloatInt2Float,
            dst: dreg(R1, 4),
            lhs: reg(R0, 4),
            rhs: None,
        },
        OptOp::Float {
            op: PcodeOp::FloatMult,
            dst: dreg(R1, 4),
            lhs: reg(R1, 4),
            rhs: Some(imm(u64::from(1.5f32.to_bits()), 4)),
        },
        OptOp::Float {
            op: PcodeOp::FloatAdd,
            dst: dreg(R1, 4),
            lhs: reg(R1, 4),
            rhs: Some(imm(u64::from(2.25f32.to_bits()), 4)),
        },
        OptOp::Float {
            op: PcodeOp::FloatTrunc,
            dst: dreg(R2, 4),
            lhs: reg(R1, 4),
            rhs: None,
        },
        OptOp::Float {
            op: PcodeOp::FloatLess,
            dst: dreg(R3, 1),
            lhs: reg(R1, 4),
            rhs: Some(imm(u64::from(20.0f32.to_bits()), 4)),
        },
    ];
    let fp_m =
        compile_opt_block_with_options(&mk_blk(0x4000, vec![iops(0x4000, 4, 0, fp_ops)]), opts)
            .expect("fp");
    let fp_res = run_node(&fp_m.wasm_bytes, |c| {
        c.reg(R0, 10);
    });
    assert_eq!(fp_res.rc, 0);
    assert_eq!(fp_res.r64(R1) as u32, 17.25f32.to_bits());
    assert_eq!(fp_res.r64(R2) as u32, 17);
    assert_eq!(fp_res.r64(R3) & 0xff, 1);

    // 2) IntraOp forward conditional skip + BailIfNonZero (pass & trap with undo).
    let intra_ops = vec![
        OptOp::CBranch {
            target: BranchTarget::IntraOp(2),
            cond: reg(R0, 8),
        },
        mov_i(R1, 0x55),
        OptOp::BailIfNonZero { cond: reg(R2, 8) },
        mov_i(R3, 0xaa),
    ];
    let mut intra_inst = iops(0x4000, 4, 0, intra_ops);
    if let OptInstKind::Ops { undo_slots, .. } = &mut intra_inst.kind {
        undo_slots.push(UndoSlot {
            reg_offset: R1,
            size: 8,
        });
    }
    let intra_m =
        compile_opt_block_with_options(&mk_blk(0x4000, vec![intra_inst]), opts).expect("intra");
    let pass_skip = run_node(&intra_m.wasm_bytes, |c| {
        c.reg(R0, 1);
        c.reg(R1, 7);
        c.reg(R2, 0);
    });
    assert_eq!(pass_skip.rc, 0);
    assert_eq!([pass_skip.r64(R1), pass_skip.r64(R3)], [7, 0xaa]);
    let bail_undo = run_node(&intra_m.wasm_bytes, |c| {
        c.reg(R0, 0);
        c.reg(R1, 7);
        c.reg(R2, 1);
    });
    assert_eq!(bail_undo.rc, JitExitReason::BailoutToInterp as i32);
    assert_eq!([bail_undo.r64(R1), bail_undo.r64(R3)], [7, 0]);

    // 3) ArmBranchInd interworking clears bit 0 and updates `tmode_bit` mask in `next_ctx_w0`.
    let tmode_mask = 1u32 << 26;
    let arm_br = OptOp::ArmBranchInd {
        target: reg(R0, 4),
        tmode: reg(R1, 1),
        tmode_bit: tmode_mask,
    };
    let mut arm_blk = mk_blk(0x4000, vec![i1(0x4000, 2, 0, arm_br)]);
    arm_blk.addr_mask = 0xffff_ffff;
    let arm_m = compile_opt_block_with_options(&arm_blk, opts).expect("arm_br");
    let thumb_ret = run_node(&arm_m.wasm_bytes, |c| {
        c.reg(R0, 0x8005);
        c.reg(R1, 1);
    });
    assert_eq!(thumb_ret.rc, 0);
    assert_eq!(thumb_ret.next_pc, 0x8004);
    assert_eq!(thumb_ret.next_ctx_w0, tmode_mask);
    let arm_ret = run_node(&arm_m.wasm_bytes, |c| {
        c.ctx_w0 = tmode_mask;
        c.reg(R0, 0x8008);
        c.reg(R1, 0);
    });
    assert_eq!(arm_ret.rc, 0);
    assert_eq!(arm_ret.next_pc, 0x8008);
    assert_eq!(arm_ret.next_ctx_w0, 0);

    // 4) StoreRamSpan (12-byte unrolled TLB write) + StoreRamPair / LoadRamPair roundtrip.
    let span_ops = vec![
        OptOp::Alu {
            op: PcodeOp::Copy,
            dst: OptDest::Unique { offset: 0, size: 4 },
            lhs: imm(0x1122_3344, 4),
            rhs: None,
        },
        OptOp::Alu {
            op: PcodeOp::Copy,
            dst: OptDest::Unique { offset: 4, size: 4 },
            lhs: imm(0x5566_7788, 4),
            rhs: None,
        },
        OptOp::Alu {
            op: PcodeOp::Copy,
            dst: OptDest::Unique { offset: 8, size: 4 },
            lhs: imm(0x99aa_bbcc, 4),
            rhs: None,
        },
        OptOp::StoreRamSpan {
            addr: imm(0x1_0000, 8),
            src_unique: 0,
            byte_len: 12,
        },
        OptOp::StoreRamPair {
            addr: imm(0x1_0010, 8),
            lo: imm(0x0102_0304_0506_0708, 8),
            hi: imm(0x1112_1314_1516_1718, 8),
        },
        OptOp::LoadRamPair {
            dst_lo: dreg(R0, 8),
            dst_hi: dreg(R1, 8),
            addr: imm(0x1_0010, 8),
        },
    ];
    let span_m =
        compile_opt_block_with_options(&mk_blk(0x4000, vec![iops(0x4000, 4, 0, span_ops)]), opts)
            .expect("span");
    let span_res = run_node(&span_m.wasm_bytes, |c| {
        c.map_tlb(0x10, 0x3_0000, RW, vec![0; 4096], 32);
    });
    assert_eq!(span_res.rc, 0);
    assert_eq!([span_res.load_calls, span_res.store_calls], [0, 0]);
    assert_eq!(&span_res.host[0][0..4], &0x1122_3344u32.to_le_bytes());
    assert_eq!(&span_res.host[0][4..8], &0x5566_7788u32.to_le_bytes());
    assert_eq!(&span_res.host[0][8..12], &0x99aa_bbccu32.to_le_bytes());
    assert_eq!(span_res.r64(R0), 0x0102_0304_0506_0708);
    assert_eq!(span_res.r64(R1), 0x1112_1314_1516_1718);
}
