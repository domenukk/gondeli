// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-22 follow-up regression tests:
//! 1. `MAX_STORE_SPAN_BYTES = 128` (`88`-byte Cortex-M33 `vpush {d5-d15}`-sized and `128`-byte
//!    `StoreRamSpan`) across Tier-0 == Tier-1 == Wasm-JIT (in-page TLB hit, cross-page success,
//!    cross-page fault rollback, watchpoint past byte 64, 32-bit wraparound past `0xffff_ffc0`,
//!    and `> 128`-byte defense-in-depth bailout).
//! 2. `wasm_jit` `OptOp::FloatExt` (`FloatExtKind::MinMax`) lowering across `IeeeNum`, `IeeeProp`,
//!    and `X86` (`f32`/`f64`, normal, `-0.0/+0.0`, qNaN, sNaN, dual-NaN, RISC-V NaN-boxing,
//!    `strict_fp` vs `!strict_fp`, unsupported `FloatExt` sub-kinds, and real SLEIGH AArch64
//!    `fminnm`/`fmaxnm` + NEON `fadd.2d` non-regression + Thumb-2 `vmaxnm`/`vminnm`).

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{EmuExit, Emulator, EmulatorConfig, PagePerm};
use gndli_jit::pcode_opt::{FloatExtKind, FpArchFlavor, FpMinMaxStyle, FpPrecision, FpRoundMode};
use gndli_jit::{
    JitConfig, JitEngine, JitExitReason, OptBlock, OptDest, OptInst, OptInstKind, OptOp,
    OptOperand, TierPolicy, UndoSlot, WASM_TLB_PERM_READ, WASM_TLB_PERM_WRITE, WasmCompileOptions,
    WasmTlbEntry, check_no_rwx, compile_block_for_host, compile_opt_block_with_options,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, LanguageRegistry, PcodeInst, PcodeOp, RegisterDef,
    RegisterMap, SleighError, SpaceDef,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
const R0: u32 = 0;
const R1: u32 = 8;
const R2: u32 = 16;
const R3: u32 = 24;
const RW: u32 = WASM_TLB_PERM_READ | WASM_TLB_PERM_WRITE;

const NODE_HARNESS: &str = r#"const fs=require('fs'),cfg=JSON.parse(fs.readFileSync(process.argv[2],'utf8')),wb=fs.readFileSync(cfg.wasmPath);
if(!WebAssembly.validate(wb))throw new Error('invalid wasm');
const memory=new WebAssembly.Memory({initial:16}),u8=new Uint8Array(memory.buffer),dv=new DataView(memory.buffer),REGS=0,UNIQ=0x10000,CTX=0x20000,TLB=cfg.useTlb?0x21000:0;
if(cfg.initRegsHex)u8.set(Buffer.from(cfg.initRegsHex,'hex'),REGS);
for(const r of cfg.regs)dv.setBigUint64(REGS+r.off,BigInt(r.val),true);
for(const p of cfg.hostPages)u8.set(Buffer.from(p.hex,'hex'),p.base);
for(const e of cfg.tlbEntries){const s=0x21000+e.slot*16;dv.setBigUint64(s,BigInt(e.tag),true);dv.setUint32(s+8,e.delta>>>0,true);dv.setUint32(s+12,e.perm>>>0,true);}
dv.setBigUint64(CTX,BigInt(cfg.entryPc),true);dv.setBigUint64(CTX+8,0n,true);dv.setBigUint64(CTX+16,BigInt(cfg.budget),true);
dv.setUint32(CTX+24,UNIQ,true);dv.setUint32(CTX+28,0,true);dv.setUint32(CTX+32,cfg.ctxW0>>>0,true);dv.setUint32(CTX+36,0,true);dv.setUint32(CTX+40,TLB>>>0,true);
let lc=0,sc=0,bc=0;
const env={memory,
  mem_load(c,_a,_sz){lc++;dv.setUint32(c+28,3,true);return 0n;},
  mem_store(c,_a,_v,_sz){sc++;dv.setUint32(c+28,3,true);return 2;},
  bailout(c,p){bc++;dv.setUint32(c+28,2,true);dv.setBigUint64(c,BigInt.asUintN(64,p),true);return 2;}};
const rc=new WebAssembly.Instance(new WebAssembly.Module(wb),{env}).exports.run(REGS,CTX),hx=(a,n)=>Buffer.from(u8.subarray(a,a+n)).toString('hex');
process.stdout.write([`rc=${rc}`,`next_pc=${dv.getBigUint64(CTX,true)}`,`exec=${dv.getBigUint64(CTX+8,true)}`,`store_calls=${sc}`,`bailout_calls=${bc}`,`regs_hex=${hx(REGS,cfg.dumpRegsLen)}`,...cfg.hostPages.map((p,i)=>`host_${i}=${hx(p.base,p.dumpLen)}`)].join('\n')+'\n');"#;

struct HostPage {
    base: u32,
    bytes: Vec<u8>,
    dump_len: usize,
}
struct NodeCase {
    entry_pc: u64,
    ctx_w0: u32,
    budget: u64,
    use_tlb: bool,
    init_regs: Vec<u8>,
    dump_regs_len: usize,
    regs: Vec<(u32, u64)>,
    host_pages: Vec<HostPage>,
    tlb: Vec<(usize, WasmTlbEntry)>,
}
impl NodeCase {
    fn new() -> Self {
        Self {
            entry_pc: 0x4000,
            ctx_w0: 0,
            budget: 64,
            use_tlb: false,
            init_regs: Vec::new(),
            dump_regs_len: 256,
            regs: Vec::new(),
            host_pages: Vec::new(),
            tlb: Vec::new(),
        }
    }
    fn reg(&mut self, off: u32, val: u64) -> &mut Self {
        self.regs.push((off, val));
        self
    }
    fn map_tlb(&mut self, vpn: u64, base: u32, perm: u32, bytes: Vec<u8>, dump_len: usize) {
        self.use_tlb = true;
        self.tlb.push((
            WasmTlbEntry::slot_index(vpn),
            WasmTlbEntry::from_page(vpn, base, perm),
        ));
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
    store_calls: u32,
    bailout_calls: u32,
    regs: Vec<u8>,
    host: Vec<Vec<u8>>,
}
impl NodeResult {
    fn r64(&self, off: u32) -> u64 {
        let i = off as usize;
        u64::from_le_bytes(self.regs[i..i + 8].try_into().expect("r64"))
    }
    fn r32(&self, off: u32) -> u32 {
        let i = off as usize;
        u32::from_le_bytes(self.regs[i..i + 4].try_into().expect("r32"))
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

fn run_node(wasm: &[u8], setup: impl FnOnce(&mut NodeCase)) -> NodeResult {
    let mut c = NodeCase::new();
    setup(&mut c);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("gndli-w22span-{}-{seq}", std::process::id()));
    fs::create_dir_all(&dir).expect("mkdir");
    let (wp, jp, cp) = (dir.join("u.wasm"), dir.join("r.js"), dir.join("c.json"));
    fs::write(&wp, wasm).expect("wasm");
    fs::write(&jp, NODE_HARNESS).expect("js");
    let rj = c
        .regs
        .iter()
        .map(|(o, v)| format!(r#"{{"off":{o},"val":"{v}"}}"#))
        .collect::<Vec<_>>()
        .join(",");
    let hj = c
        .host_pages
        .iter()
        .map(|p| {
            format!(
                r#"{{"base":{},"hex":"{}","dumpLen":{}}}"#,
                p.base,
                hex_enc(&p.bytes),
                p.dump_len
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let tj = c
        .tlb
        .iter()
        .map(|(s, e)| {
            format!(
                r#"{{"slot":{s},"tag":"{}","delta":{},"perm":{}}}"#,
                e.tag_vpn, e.host_delta, e.perm_flags
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let esc = wp
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let cfg = format!(
        r#"{{"wasmPath":"{esc}","entryPc":"{}","ctxW0":{},"budget":"{}","useTlb":{},"initRegsHex":"{}","dumpRegsLen":{},"regs":[{rj}],"hostPages":[{hj}],"tlbEntries":[{tj}]}}"#,
        c.entry_pc,
        c.ctx_w0,
        c.budget,
        c.use_tlb,
        hex_enc(&c.init_regs),
        c.dump_regs_len,
    );
    fs::write(&cp, cfg).expect("cfg");
    let out = Command::new("node")
        .args([&jp, &cp])
        .output()
        .expect("node");
    fs::remove_dir_all(&dir).expect("rm tmp");
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = String::from_utf8(out.stdout).expect("utf8");
    let kv: BTreeMap<&str, &str> = txt.lines().filter_map(|l| l.split_once('=')).collect();
    let p64 = |k: &str| kv[k].parse::<u64>().expect(k);
    let p32 = |k: &str| kv[k].parse::<u32>().expect(k);
    NodeResult {
        rc: kv["rc"].parse().expect("rc"),
        next_pc: p64("next_pc"),
        exec: p64("exec"),
        store_calls: p32("store_calls"),
        bailout_calls: p32("bailout_calls"),
        regs: hex_dec(kv["regs_hex"]),
        host: (0..c.host_pages.len())
            .map(|i| hex_dec(kv[format!("host_{i}").as_str()]))
            .collect(),
    }
}

// Synthetic 32-bit LE ISA for 88-byte (`vpush {d5-d15}`) & 128-byte spans.
const SP_CONST: AddressSpaceId = AddressSpaceId(0);
const SP_RAM: AddressSpaceId = AddressSpaceId(1);
const SP_REG: AddressSpaceId = AddressSpaceId(2);
const SP_UNIQ: AddressSpaceId = AddressSpaceId(3);
const SP_OFF: u64 = 0;
const PC_OFF: u64 = 4;

const fn vn(space: AddressSpaceId, offset: u64) -> Varnode {
    Varnode {
        space,
        offset,
        size: 4,
    }
}
fn pi(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}
fn st_ram(ptr: Varnode, val: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Store,
        output: None,
        inputs: vec![vn(SP_CONST, u64::from(SP_RAM.0)), ptr, val],
        target_space: Some(SP_RAM),
        user_op: None,
    }
}

fn span_isa() -> IsaInfo {
    let mut defs = vec![
        RegisterDef {
            name: "sp".into(),
            offset: SP_OFF,
            size: 4,
        },
        RegisterDef {
            name: "pc".into(),
            offset: PC_OFF,
            size: 4,
        },
    ];
    for i in 0..32u64 {
        defs.push(RegisterDef {
            name: format!("s{i}"),
            offset: 8 + i * 4,
            size: 4,
        });
    }
    let mk_sp = |id, name: &str, kind, is_default| SpaceDef {
        id,
        name: name.into(),
        kind,
        addr_bytes: 4,
        wordsize: 1,
        is_default,
        big_endian: false,
    };
    IsaInfo {
        language_id: "w22-span128:LE:32:v8".into(),
        arch: ArchId::Arm,
        endian: Endianness::Little,
        addr_bits: 32,
        spaces: vec![
            mk_sp(SP_CONST, "const", AddressSpaceKind::Constant, false),
            mk_sp(SP_RAM, "ram", AddressSpaceKind::Ram, true),
            mk_sp(SP_REG, "register", AddressSpaceKind::Register, false),
            mk_sp(SP_UNIQ, "unique", AddressSpaceKind::Unique, false),
        ],
        default_space: SP_RAM,
        const_space: SP_CONST,
        register_space: SP_REG,
        unique_space: SP_UNIQ,
        registers: RegisterMap::new(SP_REG, defs),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("pc".into()),
        stack_pointer: Some("sp".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0x1000,
        unique_mask: 0,
    }
}

struct SpanDecoder {
    isa: IsaInfo,
}
impl Decoder for SpanDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }
    fn spec_digest(&self) -> [u8; 32] {
        [0x88; 32]
    }
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        if bytes.len() < 4 {
            return Err(SleighError::NoMatch {
                addr,
                available: bytes.len(),
            });
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let (mnemonic, ops) = match word {
            1 | 2 => {
                let words = if word == 1 { 22u64 } else { 32u64 };
                let mut ops = Vec::with_capacity((words as usize) * 2 + 1);
                ops.push(pi(
                    PcodeOp::IntSub,
                    Some(vn(SP_REG, SP_OFF)),
                    vec![vn(SP_REG, SP_OFF), vn(SP_CONST, words * 4)],
                ));
                for i in 0..words {
                    let a_u = vn(SP_UNIQ, i * 4);
                    ops.push(pi(
                        PcodeOp::IntAdd,
                        Some(a_u),
                        vec![vn(SP_REG, SP_OFF), vn(SP_CONST, i * 4)],
                    ));
                    ops.push(st_ram(a_u, vn(SP_REG, 8 + i * 4)));
                }
                (if word == 1 { "vpush88" } else { "vpush128" }, ops)
            }
            _ => ("nop", Vec::new()),
        };
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: mnemonic.into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            context_commits: Vec::new(),
            next_context: ctx,
        })
    }
}

fn make_span_emu(
    code_word: u32,
    sp_init: u32,
    map_page0: bool,
    page1_perm: Option<PagePerm>,
) -> Emulator {
    let mut emu = Emulator::new(
        Arc::new(SpanDecoder { isa: span_isa() }),
        EmulatorConfig::default(),
    );
    let rwx = PagePerm::RWX | PagePerm::INIT;
    let rw = PagePerm::RW | PagePerm::INIT;
    emu.mmu_mut()
        .map_range(Address::new(SP_RAM, 0x1000), 0x1000, rwx)
        .expect("map code");
    let mut code = [0u8; 8];
    code[0..4].copy_from_slice(&code_word.to_le_bytes());
    emu.mmu_mut()
        .write_bytes_raw(Address::new(SP_RAM, 0x1000), &code, true)
        .expect("write code");
    if map_page0 {
        emu.mmu_mut()
            .map_range(Address::new(SP_RAM, 0x2000), 0x1000, rw)
            .expect("map p0");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(SP_RAM, 0x2000), &[0xcc; 0x1000], true)
            .expect("init p0");
    }
    if let Some(p1) = page1_perm {
        emu.mmu_mut()
            .map_range(Address::new(SP_RAM, 0x3000), 0x1000, p1)
            .expect("map p1");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(SP_RAM, 0x3000), &[0xdd; 0x1000], true)
            .expect("init p1");
    }
    emu.set_pc(Address::new(SP_RAM, 0x1000));
    emu.add_breakpoint(Address::new(SP_RAM, 0x1004));
    emu.set_reg("sp", u128::from(sp_init)).expect("sp");
    for i in 0..32u32 {
        let val = 0xA000_0000u32 | (i << 16) | (i * 0x111);
        emu.set_reg(&format!("s{i}"), u128::from(val)).expect("sN");
    }
    emu
}

fn read_sp(emu: &Emulator) -> u32 {
    emu.get_reg("sp").expect("sp") as u32
}

fn read_mem(emu: &mut Emulator, addr: u64, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    emu.mmu_mut()
        .read_bytes(Address::new(SP_RAM, addr), &mut buf)
        .expect("read_mem");
    buf
}

fn expected_pattern(words: usize) -> Vec<u8> {
    (0..words as u32)
        .flat_map(|i| (0xA000_0000u32 | (i << 16) | (i * 0x111)).to_le_bytes())
        .collect()
}

#[test]
fn store_ram_span_88b_and_128b_tier0_tier1_wasm_parity_cross_page_and_fault_rollback() {
    let rw = PagePerm::RW | PagePerm::INIT;
    let ro = PagePerm::MAP | PagePerm::READ | PagePerm::INIT;
    let t1_cfg = JitConfig {
        enable_t1: true,
        enable_t2: false,
        policy: TierPolicy::Deterministic {
            t1_threshold: 0,
            t2_threshold: u64::MAX,
        },
        ..JitConfig::default()
    };

    // 1) In-page 88-byte (`vpush {d5-d15}`) & 128-byte spans: Tier-0 == Tier-1 == Wasm-JIT.
    for (word, words, sp_init) in [(1u32, 22usize, 0x2080u32), (2u32, 32usize, 0x2100u32)] {
        let span_bytes = words * 4;
        let dst_addr = u64::from(sp_init) - (span_bytes as u64);
        let expect = expected_pattern(words);

        let mut t0 = make_span_emu(word, sp_init, true, None);
        assert_eq!(t0.run(1), EmuExit::StepLimit);
        let mut t1 = make_span_emu(word, sp_init, true, None);
        let mut eng = JitEngine::new(t1_cfg).expect("eng");
        assert_eq!(eng.run(&mut t1, 1).expect("t1"), EmuExit::StepLimit);
        assert_eq!(eng.stats().bailouts, 0);
        assert!(eng.stats().tier1_entries > 0);
        assert_eq!(read_sp(&t0), sp_init - (span_bytes as u32));
        assert_eq!(read_sp(&t1), read_sp(&t0));
        assert_eq!(read_mem(&mut t0, dst_addr, span_bytes), expect);
        assert_eq!(read_mem(&mut t1, dst_addr, span_bytes), expect);

        if has_node() {
            let mut we = make_span_emu(word, sp_init, true, None);
            let w0 = we.context().words[0];
            let unit = compile_block_for_host(&mut we, 0x1000, w0, WasmCompileOptions::fast())
                .expect("wasm span");
            assert!(unit.insn_count >= 1 && unit.min_unique_bytes >= span_bytes as u32);
            let init_r = we.cpu_mut().reg_file.split_mut(160, 256).0[..160].to_vec();
            let nr = run_node(&unit.wasm_bytes, |c| {
                c.entry_pc = 0x1000;
                c.budget = 1;
                c.init_regs = init_r;
                c.dump_regs_len = 160;
                c.map_tlb(0x2, 0x3_0000, RW, vec![0xcc; 0x1000], 0x200);
            });
            assert_eq!(
                [nr.rc, nr.store_calls as i32, nr.bailout_calls as i32],
                [0, 0, 0]
            );
            assert_eq!(nr.r32(0), sp_init - (span_bytes as u32));
            let off = (dst_addr & 0xfff) as usize;
            assert_eq!(&nr.host[0][off..off + span_bytes], expect.as_slice());
        }
    }

    // 2) Cross-page 88-byte span (both pages writable): `0x2fd8..0x3030`.
    {
        let sp_init = 0x3030u32;
        let expect = expected_pattern(22);
        let mut t0 = make_span_emu(1, sp_init, true, Some(rw));
        assert_eq!(t0.run(1), EmuExit::StepLimit);
        let mut t1 = make_span_emu(1, sp_init, true, Some(rw));
        let mut eng = JitEngine::new(t1_cfg).expect("eng");
        assert_eq!(eng.run(&mut t1, 1).expect("t1 xpage"), EmuExit::StepLimit);
        assert_eq!(eng.stats().bailouts, 0);
        assert_eq!(read_sp(&t1), read_sp(&t0));
        assert_eq!(read_mem(&mut t0, 0x2fd8, 88), expect);
        assert_eq!(read_mem(&mut t1, 0x2fd8, 88), expect);

        if has_node() {
            let mut we = make_span_emu(1, sp_init, true, Some(rw));
            let w0 = we.context().words[0];
            let unit = compile_block_for_host(&mut we, 0x1000, w0, WasmCompileOptions::fast())
                .expect("wasm xpage");
            let init_r = we.cpu_mut().reg_file.split_mut(160, 256).0[..160].to_vec();
            let nr = run_node(&unit.wasm_bytes, |c| {
                c.entry_pc = 0x1000;
                c.budget = 1;
                c.init_regs = init_r;
                c.dump_regs_len = 160;
                c.map_tlb(0x2, 0x3_0000, RW, vec![0xcc; 0x1000], 0x1000);
                c.map_tlb(0x3, 0x3_1000, RW, vec![0xdd; 0x1000], 0x100);
            });
            assert_eq!(nr.rc, JitExitReason::BailoutToInterp as i32);
            assert_eq!(
                [nr.next_pc, nr.exec, u64::from(nr.bailout_calls)],
                [0x1000, 0, 1]
            );
            assert_eq!(nr.r32(0), sp_init);
            assert!(nr.host[0][0xfd8..0x1000].iter().all(|&b| b == 0xcc));
            assert!(nr.host[1][0..0x30].iter().all(|&b| b == 0xdd));
        }
    }

    // 3) Cross-page 88-byte fault rollback: page 0x2000 RW, page 0x3000 RO.
    {
        let mut t0 = make_span_emu(1, 0x3030, true, Some(ro));
        let ex0 = t0.run(1);
        let mut t1 = make_span_emu(1, 0x3030, true, Some(ro));
        let mut eng = JitEngine::new(t1_cfg).expect("eng");
        let ex1 = eng.run(&mut t1, 1).expect("t1 xfault");
        assert!(matches!(ex0, EmuExit::MemFault { .. }));
        assert_eq!(ex1, ex0);
        assert_eq!(read_sp(&t1), read_sp(&t0));
        assert_eq!(read_mem(&mut t1, 0x2fd8, 40), read_mem(&mut t0, 0x2fd8, 40));
    }

    // 4) In-page watchpoint past byte 64 (`0x2028 + 72 = 0x2070`) -> atomic Watchpoint.
    {
        let mut t0 = make_span_emu(1, 0x2080, true, None);
        t0.mmu_mut()
            .set_watchpoint(Address::new(SP_RAM, 0x2070), 4, false, true, true)
            .expect("wp0");
        let ex0 = t0.run(1);
        let mut t1 = make_span_emu(1, 0x2080, true, None);
        t1.mmu_mut()
            .set_watchpoint(Address::new(SP_RAM, 0x2070), 4, false, true, true)
            .expect("wp1");
        let mut eng = JitEngine::new(t1_cfg).expect("eng");
        let ex1 = eng.run(&mut t1, 1).expect("t1 wp");
        assert_eq!(
            ex0,
            EmuExit::Watchpoint {
                addr: Address::new(SP_RAM, 0x2070),
                is_write: true
            }
        );
        assert_eq!(ex1, ex0);
        assert!(read_mem(&mut t1, 0x2028, 88).iter().all(|&b| b == 0xcc));
    }

    // 5) 32-bit wraparound at `0xffff_ffb0` (`len = 88`, below old `0xffff_ffc0` guard).
    {
        let mut t0 = make_span_emu(1, 0x0000_0008, false, None);
        let mut t1 = make_span_emu(1, 0x0000_0008, false, None);
        for emu in [&mut t0, &mut t1] {
            emu.mmu_mut()
                .map_range(Address::new(SP_RAM, 0xffff_f000), 0x1000, rw)
                .expect("top");
            emu.mmu_mut()
                .map_range(Address::new(SP_RAM, 0x0000_0000), 0x1000, rw)
                .expect("lo");
        }
        let ex0 = t0.run(1);
        let mut eng = JitEngine::new(t1_cfg).expect("eng");
        let ex1 = eng.run(&mut t1, 1).expect("t1 wrap");
        assert_eq!(ex1, ex0);
        assert_eq!(read_sp(&t1), read_sp(&t0));
    }

    // 6) Defense-in-depth `byte_len = 132 > 128` synthetic span bails cleanly in Wasm-JIT.
    if has_node() {
        let mut blk = mk_opt_blk(
            0x4000,
            vec![OptInst {
                pc: 0x4000,
                fallthrough_pc: 0x4004,
                insn_index: 0,
                next_ctx_w0: 0,
                kind: OptInstKind::Ops {
                    ops: vec![
                        OptOp::Alu {
                            op: PcodeOp::Copy,
                            dst: dreg(R0, 8),
                            lhs: imm(0x99, 8),
                            rhs: None,
                        },
                        OptOp::StoreRamSpan {
                            addr: imm(0x2000, 8),
                            src_unique: 0,
                            byte_len: 132,
                        },
                    ],
                    undo_slots: vec![UndoSlot {
                        reg_offset: R0,
                        size: 8,
                    }],
                    has_store: true,
                    may_fault: true,
                },
            }],
        );
        blk.min_unique_bytes = 160;
        let m = compile_opt_block_with_options(&blk, WasmCompileOptions::fast()).expect("132b");
        let nr = run_node(&m.wasm_bytes, |c| {
            c.reg(R0, 0x1234);
            c.map_tlb(0x2, 0x3_0000, RW, vec![0xcc; 0x1000], 0x100);
        });
        assert_eq!(nr.rc, JitExitReason::BailoutToInterp as i32);
        assert_eq!(nr.r64(R0), 0x1234);
        assert_eq!(nr.bailout_calls, 1);
    }

    assert!(check_no_rwx().is_empty());
}

const fn dreg(offset: u32, size: u8) -> OptDest {
    OptDest::Reg { offset, size }
}
const fn oreg(offset: u32, size: u8) -> OptOperand {
    OptOperand::Reg { offset, size }
}
const fn imm(value: u64, size: u8) -> OptOperand {
    OptOperand::Const { value, size }
}
const fn mm_kind(
    prec: FpPrecision,
    is_max: bool,
    style: FpMinMaxStyle,
    flavor: FpArchFlavor,
) -> FloatExtKind {
    FloatExtKind::MinMax {
        prec,
        is_max,
        style,
        flavor,
    }
}

fn mk_opt_blk(entry_pc: u64, insts: Vec<OptInst>) -> OptBlock {
    let fallthrough_pc = insts.last().map_or(entry_pc, |i| i.fallthrough_pc);
    OptBlock {
        entry_pc,
        fallthrough_pc,
        entry_ctx: ContextState::default(),
        fallthrough_ctx_w0: 0,
        byte_len: fallthrough_pc.wrapping_sub(entry_pc),
        min_regs_bytes: 64,
        min_unique_bytes: 64,
        addr_mask: u64::MAX,
        raw_op_count: insts.len(),
        opt_op_count: insts.len(),
        insts,
        direct_targets: Vec::new(),
        has_compilable_prefix: true,
    }
}

fn compile_minmax_wasm(kind: FloatExtKind, op_sz: u8, strict_fp: bool) -> Vec<u8> {
    let inst = OptInst {
        pc: 0x4000,
        fallthrough_pc: 0x4004,
        insn_index: 0,
        next_ctx_w0: 0,
        kind: OptInstKind::Ops {
            ops: vec![
                OptOp::Alu {
                    op: PcodeOp::Copy,
                    dst: dreg(R3, 8),
                    lhs: imm(0xDEAD, 8),
                    rhs: None,
                },
                OptOp::FloatExt {
                    kind,
                    dst: dreg(R2, op_sz),
                    a: oreg(R0, op_sz),
                    b: Some(oreg(R1, op_sz)),
                    c: None,
                },
            ],
            undo_slots: vec![UndoSlot {
                reg_offset: R3,
                size: 8,
            }],
            has_store: false,
            may_fault: true,
        },
    };
    let opts = WasmCompileOptions {
        strict_fp,
        ..WasmCompileOptions::fast()
    };
    compile_opt_block_with_options(&mk_opt_blk(0x4000, vec![inst]), opts)
        .expect("compile minmax")
        .wasm_bytes
}

#[test]
fn wasm_jit_float_ext_minmax_f32_f64_signed_zero_nan_and_unsupported_subkinds() {
    if !has_node() {
        return;
    }
    let (f32_qnan, f32_neg_qnan, f32_snan) = (0x7FC0_0001u64, 0xFFC0_0007u64, 0x7F80_0001u64);
    let (f32_p0, f32_n0, f32_sub) = (0.0f32.to_bits() as u64, (-0.0f32).to_bits() as u64, 1u64);
    let (f64_qnan, f64_snan) = (0x7FF8_0000_0000_0001u64, 0x7FF0_0000_0000_0001u64);
    let (f64_p0, f64_n0) = (0.0f64.to_bits(), (-0.0f64).to_bits());

    // 1) `IeeeNum` (`fminnm`/`fmaxnm`/`vminnm`/`vmaxnm`) f32 & f64 (`!strict_fp`).
    for is_max in [false, true] {
        let w32 = compile_minmax_wasm(
            mm_kind(
                FpPrecision::F32,
                is_max,
                FpMinMaxStyle::IeeeNum,
                FpArchFlavor::Aarch64,
            ),
            4,
            false,
        );
        let one32 = 1.0f32.to_bits() as u64;
        for (a, b, exp) in [
            (
                3.5f32.to_bits() as u64,
                (-2.25f32).to_bits() as u64,
                if is_max { 3.5f32 } else { -2.25f32 }.to_bits() as u64,
            ),
            (f32_n0, f32_p0, if is_max { f32_p0 } else { f32_n0 }),
            (f32_p0, f32_n0, if is_max { f32_p0 } else { f32_n0 }),
            (f32_qnan, one32, one32),
            (one32, f32_qnan, one32),
            (f32_neg_qnan, f32_n0, f32_n0),
            (
                f32::INFINITY.to_bits() as u64,
                f32_qnan,
                f32::INFINITY.to_bits() as u64,
            ),
        ] {
            let r = run_node(&w32, |c| {
                c.reg(R0, a).reg(R1, b).reg(R3, 0x42);
            });
            assert_eq!([r.rc, r.bailout_calls as i32], [0, 0]);
            assert_eq!([r.r32(R2) as u64, r.r64(R3)], [exp, 0xDEAD]);
        }
        for (a, b) in [
            (f32_snan, one32),
            (one32, f32_snan),
            (f32_qnan, f32_neg_qnan),
        ] {
            let r = run_node(&w32, |c| {
                c.reg(R0, a).reg(R1, b).reg(R3, 0x42);
            });
            assert_eq!(r.rc, JitExitReason::BailoutToInterp as i32);
            assert_eq!([u64::from(r.bailout_calls), r.r64(R3)], [1, 0x42]);
        }

        let w64 = compile_minmax_wasm(
            mm_kind(
                FpPrecision::F64,
                is_max,
                FpMinMaxStyle::IeeeNum,
                FpArchFlavor::Aarch64,
            ),
            8,
            false,
        );
        for (a, b, exp) in [
            (
                (-7.5f64).to_bits(),
                2.25f64.to_bits(),
                if is_max { 2.25f64 } else { -7.5f64 }.to_bits(),
            ),
            (f64_n0, f64_p0, if is_max { f64_p0 } else { f64_n0 }),
            (f64_p0, f64_n0, if is_max { f64_p0 } else { f64_n0 }),
            (f64_qnan, (-3.0f64).to_bits(), (-3.0f64).to_bits()),
            ((-3.0f64).to_bits(), f64_qnan, (-3.0f64).to_bits()),
        ] {
            let r = run_node(&w64, |c| {
                c.reg(R0, a).reg(R1, b).reg(R3, 0x42);
            });
            assert_eq!([r.rc, r.bailout_calls as i32], [0, 0]);
            assert_eq!(r.r64(R2), exp);
        }
        let rs = run_node(&w64, |c| {
            c.reg(R0, f64_snan).reg(R1, 1.0f64.to_bits()).reg(R3, 0x42);
        });
        assert_eq!(rs.rc, JitExitReason::BailoutToInterp as i32);
        assert_eq!(rs.r64(R3), 0x42);
    }

    // 2) `strict_fp` on `IeeeNum` and `IeeeProp`: non-NaN native, qNaN bails cleanly.
    for (style, strict_fp) in [
        (FpMinMaxStyle::IeeeNum, true),
        (FpMinMaxStyle::IeeeProp, false),
    ] {
        let w = compile_minmax_wasm(
            mm_kind(FpPrecision::F32, false, style, FpArchFlavor::Aarch64),
            4,
            strict_fp,
        );
        let ok = run_node(&w, |c| {
            c.reg(R0, f32_p0).reg(R1, f32_n0);
        });
        assert_eq!([ok.rc as u64, ok.r32(R2) as u64], [0, f32_n0]);
        let b = run_node(&w, |c| {
            c.reg(R0, f32_qnan)
                .reg(R1, 1.0f32.to_bits() as u64)
                .reg(R3, 0x77);
        });
        assert_eq!(b.rc, JitExitReason::BailoutToInterp as i32);
        assert_eq!(b.r64(R3), 0x77);
    }

    // 3) `X86` style (`minss`/`maxss`) & `Riscv64` `F32` NaN-unboxing/boxing.
    let x86_kind = mm_kind(
        FpPrecision::F32,
        false,
        FpMinMaxStyle::X86,
        FpArchFlavor::X86,
    );
    let w_x86 = compile_minmax_wasm(x86_kind, 4, false);
    assert_eq!(
        run_node(&w_x86, |c| {
            c.reg(R0, f32_n0).reg(R1, f32_p0);
        })
        .r32(R2) as u64,
        f32_p0
    );
    assert_eq!(
        run_node(&w_x86, |c| {
            c.reg(R0, 1.0f32.to_bits() as u64).reg(R1, f32_snan);
        })
        .r32(R2) as u64,
        f32_snan
    );
    let w_x86_s = compile_minmax_wasm(x86_kind, 4, true);
    let sb = run_node(&w_x86_s, |c| {
        c.reg(R0, f32_sub)
            .reg(R1, 1.0f32.to_bits() as u64)
            .reg(R3, 0x91);
    });
    assert_eq!(sb.rc, JitExitReason::BailoutToInterp as i32);
    assert_eq!(sb.r64(R3), 0x91);

    let w_rv = compile_minmax_wasm(
        mm_kind(
            FpPrecision::F32,
            true,
            FpMinMaxStyle::IeeeNum,
            FpArchFlavor::Riscv64,
        ),
        8,
        false,
    );
    let hi = 0xFFFF_FFFF_0000_0000u64;
    let rv_ok = run_node(&w_rv, |c| {
        c.reg(R0, hi | f32_qnan)
            .reg(R1, hi | (2.5f32.to_bits() as u64));
    });
    assert_eq!(
        [rv_ok.rc as u64, rv_ok.r64(R2)],
        [0, hi | (2.5f32.to_bits() as u64)]
    );
    let rv_unb = run_node(&w_rv, |c| {
        c.reg(R0, 2.5f32.to_bits() as u64)
            .reg(R1, hi | 1)
            .reg(R3, 0x55);
    });
    assert_eq!(rv_unb.rc, JitExitReason::BailoutToInterp as i32);
    assert_eq!(rv_unb.r64(R3), 0x55);

    // 4) Unsupported `FloatExt` sub-kinds (`Fma`, `Round`) bail cleanly without breaking earlier ops.
    for bad_kind in [
        FloatExtKind::Fma {
            prec: FpPrecision::F32,
            neg_prod: false,
            neg_addend: false,
            flavor: FpArchFlavor::Aarch64,
        },
        FloatExtKind::Round {
            prec: FpPrecision::F32,
            mode: FpRoundMode::NearestEven,
            signal_inexact: false,
            flavor: FpArchFlavor::Aarch64,
        },
    ] {
        let blk = mk_opt_blk(
            0x4000,
            vec![
                OptInst {
                    pc: 0x4000,
                    fallthrough_pc: 0x4004,
                    insn_index: 0,
                    next_ctx_w0: 0,
                    kind: OptInstKind::Ops {
                        ops: vec![OptOp::Alu {
                            op: PcodeOp::Copy,
                            dst: dreg(R0, 8),
                            lhs: imm(0xBEEF, 8),
                            rhs: None,
                        }],
                        undo_slots: Vec::new(),
                        has_store: false,
                        may_fault: false,
                    },
                },
                OptInst {
                    pc: 0x4004,
                    fallthrough_pc: 0x4008,
                    insn_index: 1,
                    next_ctx_w0: 0,
                    kind: OptInstKind::Ops {
                        ops: vec![OptOp::FloatExt {
                            kind: bad_kind,
                            dst: dreg(R2, 4),
                            a: oreg(R0, 4),
                            b: Some(oreg(R1, 4)),
                            c: Some(oreg(R1, 4)),
                        }],
                        undo_slots: Vec::new(),
                        has_store: false,
                        may_fault: true,
                    },
                },
            ],
        );
        let opts = WasmCompileOptions {
            strict_fp: false,
            ..WasmCompileOptions::fast()
        };
        let m = compile_opt_block_with_options(&blk, opts).expect("unsupported ext");
        let r = run_node(&m.wasm_bytes, |_| {});
        assert_eq!(r.rc, JitExitReason::BailoutToInterp as i32);
        assert_eq!([r.next_pc, r.exec, r.r64(R0)], [0x4004, 1, 0xBEEF]);
    }
}

fn sleigh_dir() -> Option<PathBuf> {
    ["GONDELI_GHIDRA_SLA_DIR", "GONDELI_SLEIGH_DIR"]
        .into_iter()
        .find_map(|v| {
            PathBuf::from(env::var_os(v)?)
                .is_dir()
                .then(|| PathBuf::from(env::var_os(v).unwrap_or_default()))
        })
}

#[test]
fn wasm_jit_real_sleigh_a64_fminnm_fmaxnm_neon_fadd_and_thumb2_vmaxnm() {
    let (true, Some(dir)) = (has_node(), sleigh_dir()) else {
        return;
    };
    let cache = env::temp_dir().join(format!(
        "gndli-w22-sleigh-{}-{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let rwx = PagePerm::RWX | PagePerm::INIT;
    let opts = WasmCompileOptions {
        strict_fp: false,
        ..WasmCompileOptions::fast()
    };

    if let Ok(a64_raw) =
        LanguageRegistry::load_or_refresh_cached(&dir, &cache, "AARCH64:LE:64:v8A", Some("default"))
    {
        let a64 = Arc::new(a64_raw);
        let sp = a64.info().default_space;
        let q_off = |n: &str| a64.info().registers.varnode_by_name(n).expect(n).offset as u32;
        let (q2, q3, q4, q5, q7) = (
            q_off("q2"),
            q_off("q3"),
            q_off("q4"),
            q_off("q5"),
            q_off("q7"),
        );
        let min_r = (q7 as usize) + 64;
        let code: Vec<u8> = [0x1e27_78c2u32, 0x1e27_68c3, 0x1e61_7804, 0x1e61_6805]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();

        for (a32, b32, a64v, b64v) in [
            (
                3.25f32.to_bits(),
                (-1.5f32).to_bits(),
                3.25f64.to_bits(),
                (-1.5f64).to_bits(),
            ),
            (
                (-0.0f32).to_bits(),
                0.0f32.to_bits(),
                (-0.0f64).to_bits(),
                0.0f64.to_bits(),
            ),
            (
                0x7FC0_0001u32,
                1.0f32.to_bits(),
                0x7FF8_0000_0000_0001u64,
                1.0f64.to_bits(),
            ),
        ] {
            let mut emu = Emulator::from_compiled_isa(Arc::clone(&a64));
            emu.cpu_mut().fp.strict_softfloat = false;
            emu.mmu_mut()
                .map_range(Address::new(sp, 0x4000), 0x1000, rwx)
                .expect("map");
            emu.mmu_mut()
                .write_bytes_raw(Address::new(sp, 0x4000), &code, true)
                .expect("wr");
            emu.set_pc(Address::new(sp, 0x4000));
            emu.add_breakpoint(Address::new(sp, 0x4010));
            emu.set_reg("d0", u128::from(a64v)).expect("d0");
            emu.set_reg("d1", u128::from(b64v)).expect("d1");
            emu.set_reg("s6", u128::from(a32)).expect("s6");
            emu.set_reg("s7", u128::from(b32)).expect("s7");
            let w0 = emu.context().words[0];
            let unit = compile_block_for_host(&mut emu, 0x4000, w0, opts).expect("a64 minmax");
            assert!(unit.insn_count >= 4);
            let init_r = emu.cpu_mut().reg_file.split_mut(min_r, 0x2000).0[..min_r].to_vec();
            let _exit = emu.run(4);
            let nr = run_node(&unit.wasm_bytes, |c| {
                c.entry_pc = 0x4000;
                c.ctx_w0 = w0;
                c.budget = 4;
                c.init_regs = init_r;
                c.dump_regs_len = min_r;
            });
            assert_eq!(
                [nr.rc as u64, nr.exec, u64::from(nr.bailout_calls)],
                [0, 4, 0]
            );
            for (off, name) in [(q2, "d2"), (q3, "d3"), (q4, "d4"), (q5, "d5")] {
                assert_eq!(nr.r64(off), emu.get_reg(name).expect(name) as u64, "{name}");
            }
        }

        // Verify NEON `fadd v2.2d, v0.2d, v1.2d` (`0x4e61_d402`) does not regress.
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&a64));
        emu.cpu_mut().fp.strict_softfloat = false;
        emu.mmu_mut()
            .map_range(Address::new(sp, 0x4000), 0x1000, rwx)
            .expect("map");
        emu.mmu_mut()
            .write_bytes_raw(
                Address::new(sp, 0x4000),
                &0x4e61_d402u32.to_le_bytes(),
                true,
            )
            .expect("wr");
        emu.set_pc(Address::new(sp, 0x4000));
        emu.add_breakpoint(Address::new(sp, 0x4004));
        let q0_v = u128::from(1.5f64.to_bits()) | (u128::from(2.5f64.to_bits()) << 64);
        let q1_v = u128::from(3.25f64.to_bits()) | (u128::from((-0.5f64).to_bits()) << 64);
        emu.set_reg("q0", q0_v).expect("q0");
        emu.set_reg("q1", q1_v).expect("q1");
        let w0 = emu.context().words[0];
        let unit = compile_block_for_host(&mut emu, 0x4000, w0, opts).expect("neon fadd.2d");
        assert!(unit.insn_count >= 1);
        let init_r = emu.cpu_mut().reg_file.split_mut(min_r, 0x2000).0[..min_r].to_vec();
        let _exit = emu.run(1);
        let nr = run_node(&unit.wasm_bytes, |c| {
            c.entry_pc = 0x4000;
            c.ctx_w0 = w0;
            c.budget = 1;
            c.init_regs = init_r;
            c.dump_regs_len = min_r;
        });
        assert_eq!([nr.rc, nr.bailout_calls as i32], [0, 0]);
        let got = u128::from(nr.r64(q2)) | (u128::from(nr.r64(q2 + 8)) << 64);
        assert_eq!(got, emu.get_reg("q2").expect("q2"));
    }

    // Real Thumb-2 `vmaxnm.f32 s4, s0, s1` + `vminnm.f32 s5, s0, s1` via `compile_block_for_host`.
    if let Ok(arm_raw) =
        LanguageRegistry::load_or_refresh_cached(&dir, &cache, "ARM:LE:32:v8", Some("default"))
    {
        let arm = Arc::new(arm_raw);
        let sp = arm.info().default_space;
        let s4_off = arm
            .info()
            .registers
            .varnode_by_name("s4")
            .expect("s4")
            .offset as u32;
        let s5_off = arm
            .info()
            .registers
            .varnode_by_name("s5")
            .expect("s5")
            .offset as u32;
        let min_r = (s5_off as usize) + 64;
        let code: Vec<u8> = [0xfe80u16, 0x2a20, 0xfec0, 0x2a60]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        for (a, b, exp_max, exp_min) in [
            (
                3.25f32.to_bits(),
                (-1.5f32).to_bits(),
                3.25f32.to_bits(),
                (-1.5f32).to_bits(),
            ),
            (
                (-0.0f32).to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                (-0.0f32).to_bits(),
            ),
        ] {
            let mut emu = Emulator::from_compiled_isa(Arc::clone(&arm));
            emu.cpu_mut().fp.strict_softfloat = false;
            let mut ctx = emu.context();
            arm.info()
                .set_context_field(&mut ctx, "TMode", 1)
                .expect("tmode");
            emu.set_context(ctx);
            emu.mmu_mut()
                .map_range(Address::new(sp, 0x4000), 0x1000, rwx)
                .expect("map");
            emu.mmu_mut()
                .write_bytes_raw(Address::new(sp, 0x4000), &code, true)
                .expect("wr");
            emu.set_pc(Address::new(sp, 0x4000));
            emu.add_breakpoint(Address::new(sp, 0x4008));
            emu.set_reg("s0", u128::from(a)).expect("s0");
            emu.set_reg("s1", u128::from(b)).expect("s1");
            let w0 = emu.context().words[0];
            let unit = compile_block_for_host(&mut emu, 0x4000, w0, opts).expect("t2 vmaxnm");
            assert!(unit.insn_count >= 2);
            let init_r = emu.cpu_mut().reg_file.split_mut(min_r, 0x2000).0[..min_r].to_vec();
            let nr = run_node(&unit.wasm_bytes, |c| {
                c.entry_pc = 0x4000;
                c.ctx_w0 = w0;
                c.budget = 2;
                c.init_regs = init_r;
                c.dump_regs_len = min_r;
            });
            assert_eq!(
                [nr.rc as u64, nr.exec, u64::from(nr.bailout_calls)],
                [0, 2, 0]
            );
            assert_eq!([nr.r32(s4_off), nr.r32(s5_off)], [exp_max, exp_min]);
        }
    }

    if cache.exists() {
        fs::remove_dir_all(&cache).expect("rm cache");
    }
}
