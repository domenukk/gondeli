#!/usr/bin/env python3
"""End-to-end live Wasm-in-Wasm JIT parity harness (Node.js V8 + Wasmtime).

Compiles real guest basic blocks across `x86_64`, `aarch64`, `arm32`, `thumb2`, and
`riscv64` via `gndli_jit::compile_block_to_wasm`, verifies deterministic `.wasm` bytes,
executes each emitted module inside both Node.js (V8) and Wasmtime, and asserts
bit-exact register, flag, memory, `next_pc`, and `insns_executed` parity against the
`gndli-emu` Tier-0 interpreter (plus clean bailout & fault handling).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

RUST_EXPORTER = r"""
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gndli_core::{AddrRange, Address, BlockId};
use gndli_emu::{Emulator, PagePerm};
use gndli_jit::{WasmCompileOptions, compile_block_for_host, compile_block_to_wasm};
use gndli_lift::{BasicBlock, LiftKey, LiftedInst};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};
use serde::Serialize;

#[derive(Serialize)]
struct WasmCase {
    name: String,
    isa: String,
    wasm_file: String,
    wasm_len: usize,
    deterministic: bool,
    min_regs: usize,
    entry_pc: u64,
    ctx_w0: u32,
    mem_base: u64,
    init_regs_hex: String,
    init_mem_hex: String,
    exp_regs_hex: String,
    exp_mem_hex: String,
    exp_next_pc: u64,
    exp_insns: u64,
    expect_rc: i32,
    check_regs: Vec<(String, u64, u32)>,
    budget: u64,
    use_tlb: bool,
    tlb_pages: usize,
    code_ro_tlb: bool,
    smc_page: u64,
    expect_loads: Option<u32>,
    expect_stores: Option<u32>,
    expect_smc: bool,
    expect_self_loop: Option<bool>,
    expect_min_blocks: u32,
    has_self_loop: bool,
    block_count: u32,
    exact_insns: bool,
}

fn decode_hex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16).expect("hex") as u8;
        let lo = (b[i + 1] as char).to_digit(16).expect("hex") as u8;
        out.push((hi << 4) | lo);
    }
    out
}

fn encode_hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        s.push(H[(x >> 4) as usize] as char);
        s.push(H[(x & 0xf) as usize] as char);
    }
    s
}

fn load_isa(sleigh_dir: &Path, cache_dir: &Path, lang_id: &str) -> Arc<CompiledIsa> {
    let comp = if lang_id.starts_with("x86:") || lang_id.starts_with("RISCV:") {
        Some("gcc")
    } else {
        Some("default")
    };
    Arc::new(
        LanguageRegistry::load_or_refresh_cached(sleigh_dir, cache_dir, lang_id, comp)
            .expect("load lang"),
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let sleigh_dir = PathBuf::from(&args[1]);
    let cache_dir = PathBuf::from(&args[2]);
    let out_dir = PathBuf::from(&args[3]);
    fs::create_dir_all(&out_dir).expect("mkdir out");

    // (name, lang_id, thumb, hex, init_regs, entry_pc, init_mem, expect_rc)
    // expect_rc: 0 = NextBlock, 2 = BailoutToInterp, 3 = Fault (with atomic rollback)
    let specs: Vec<(&str, &str, bool, &str, Vec<(&str, u64)>, u64, Vec<u8>, i32)> = vec![
        ("x86_alu_flags", "x86:LE:64:default", false, "4801d84829c84883f055",
            vec![("RAX", 0x7fff_ffff_ffff_ffff), ("RBX", 1), ("RCX", 10)], 0x4000, vec![0; 64], 0),
        ("x86_sub_borrow", "x86:LE:64:default", false, "4829d8",
            vec![("RAX", 5), ("RBX", 10)], 0x4000, vec![0; 64], 0),
        ("x86_shifts", "x86:LE:64:default", false, "48d3e048c1e80748d3f8",
            vec![("RAX", 0x8234_5678_9abc_def1), ("RCX", 7)], 0x4000, vec![0; 64], 0),
        ("x86_shr_imm1_of", "x86:LE:64:default", false, "48c1e801",
            vec![("RAX", 0x8000_0000_0000_0001)], 0x4000, vec![0; 64], 0),
        // Dynamic `shr rax, cl` is lowered inline with exact OF fixup since 8cfd377 (no bailout).
        ("x86_shr_cl_of", "x86:LE:64:default", false, "48d3e8",
            vec![("RAX", 0x8000_0000_0000_0001), ("RCX", 1)], 0x4000, vec![0; 64], 0),
        ("x86_shift_ge64", "x86:LE:64:default", false, "48d3e0",
            vec![("RAX", 0xdead_beef), ("RCX", 64)], 0x4000, vec![0; 64], 0),
        ("x86_mem_rw", "x86:LE:64:default", false, "49894208498b5a084883c301",
            vec![("RAX", 0xcafe_babe_1234_5678), ("R10", 0x10000)], 0x4000, vec![0; 64], 0),
        ("x86_branch_taken", "x86:LE:64:default", false, "4839d87410",
            vec![("RAX", 42), ("RBX", 42)], 0x4000, vec![0; 64], 0),
        ("x86_branch_not_taken", "x86:LE:64:default", false, "4839d87410",
            vec![("RAX", 42), ("RBX", 43)], 0x4000, vec![0; 64], 0),
        ("x86_popcnt", "x86:LE:64:default", false, "f3480fb8c3",
            vec![("RBX", 0xdead_beef_cafe_babe)], 0x4000, vec![0; 64], 0),
        ("x86_lzcnt", "x86:LE:64:default", false, "f3480fbdc3",
            vec![("RBX", 0x0010_0000_0000_0000)], 0x4000, vec![0; 64], 0),
        ("x86_bswap", "x86:LE:64:default", false, "480fc8",
            vec![("RAX", 0x0123_4567_89ab_cdef)], 0x4000, vec![0; 64], 0),
        ("x86_fault_rollback", "x86:LE:64:default", false, "4883c005498b1a",
            vec![("RAX", 10), ("RBX", 0x77), ("R10", 0x9_0000)], 0x4000, vec![0; 64], 3),
        ("x86_wide_imul_bailout", "x86:LE:64:default", false, "480fafc3",
            vec![("RAX", 3), ("RBX", 7)], 0x4000, vec![0; 64], 2),
        ("a64_adds_subs", "AARCH64:LE:64:v8A", false, "200002ab430001eb",
            vec![("x1", 0xffff_ffff_ffff_ffff), ("x2", 1)], 0x4000, vec![0; 64], 0),
        ("a64_madd_mem", "AARCH64:LE:64:v8A", false, "200c029b400500f9440540f9",
            vec![("x1", 100), ("x2", 200), ("x3", 55), ("x10", 0x10000)], 0x4000, vec![0; 64], 0),
        ("a64_cmp_and_ubfx", "AARCH64:LE:64:v8A", false, "3f0002eb2008028a231c45d3",
            vec![("x1", 0xdead_beef_cafe_babe), ("x2", 0x0123_4567_89ab_cdef)], 0x4000, vec![0; 64], 0),
        ("arm32_alu", "ARM:LE:32:v8", false, "020091e0023020e0",
            vec![("r1", 0x7fff_ffff), ("r2", 1)], 0x4000, vec![0; 64], 0),
        ("arm32_mem", "ARM:LE:32:v8", false, "04108ae504009ae5",
            vec![("r1", 0x1234_5678), ("r10", 0x10000)], 0x4000, vec![0; 64], 0),
        ("thumb2_alu", "ARM:LE:32:v8", true, "8818c340",
            vec![("r0", 0x1234), ("r1", 0x5678), ("r2", 0x9abc), ("r3", 0xffff)], 0x4000, vec![0; 64], 0),
        ("rv64_alu_zero", "RISCV:LE:64:default", false, "3305c5001300a5023b85b540",
            vec![("a0", 10), ("a1", 3), ("a2", 7)], 0x4000, vec![0; 64], 0),
        ("rv64_mem", "RISCV:LE:64:default", false, "2334b90003358900",
            vec![("a1", 0x1122_3344_5566_7788), ("s2", 0x10000)], 0x4000, vec![0; 64], 0),
        ("rv64_branch", "RISCV:LE:64:default", false, "6388b500",
            vec![("a0", 9), ("a1", 9)], 0x4000, vec![0; 64], 0),
        ("rv64_mul_sub", "RISCV:LE:64:default", false, "3385c5023306b540",
            vec![("a1", 0x0123_4567_89ab_cdef), ("a2", 0x9e37_79b9_7f4a_7c15)], 0x4000, vec![0; 64], 0),
    ];

    let mut cases = Vec::new();
    for (name, lang_id, thumb, hex, inits, entry_pc, init_mem, expect_rc) in specs {
        let isa = load_isa(&sleigh_dir, &cache_dir, lang_id);
        let code = decode_hex(hex);
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
        let sp = emu.isa_info().default_space;
        emu.mmu_mut()
            .map_range(Address::new(sp, entry_pc & !0xfff), 0x1000, PagePerm::RWX | PagePerm::INIT)
            .expect("map code");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(sp, entry_pc), &code, true)
            .expect("write code");
        emu.mmu_mut()
            .map_range(Address::new(sp, 0x10000), 0x1000, PagePerm::RW | PagePerm::INIT)
            .expect("map data");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(sp, 0x10000), &init_mem, true)
            .expect("write data");
        let mut ctx = emu.isa_info().default_context;
        if thumb {
            let _ = emu.isa_info().set_context_field(&mut ctx, "TMode", 1);
            let _ = emu.set_reg("TB", 1);
        }
        let mut insts = Vec::new();
        let mut off = 0usize;
        let mut dctx = ctx;
        while off < code.len() {
            let addr = Address::new(sp, entry_pc + off as u64);
            let dec = isa.decode(addr, &code[off..], dctx).expect("decode");
            let len = dec.len as usize;
            let key = LiftKey {
                spec_digest: isa.spec_digest(),
                addr,
                context: dctx,
                bytes_len: len as u8,
                bytes_hash: [0u8; 32],
            };
            dctx = dec.next_context;
            insts.push(LiftedInst { key, decoded: dec });
            off += len;
        }
        let n_insns = insts.len() as u64;
        let block = BasicBlock {
            id: BlockId(1),
            range: AddrRange::from_len(sp, entry_pc, code.len() as u64).expect("range"),
            insts,
            edges: Vec::new(),
        };
        let m1 = compile_block_to_wasm(&block, isa.info()).expect("compile wasm");
        let m2 = compile_block_to_wasm(&block, isa.info()).expect("compile wasm 2");
        let fname = format!("{name}.wasm");
        fs::write(out_dir.join(&fname), &m1.wasm_bytes).expect("write wasm");

        emu.set_context(ctx);
        for (rn, rv) in &inits {
            emu.set_reg(rn, u128::from(*rv)).expect("set reg");
        }
        emu.set_pc(Address::new(sp, entry_pc));
        let min_regs = 0x6000usize;
        let init_regs = emu.cpu_mut().reg_file.split_mut(min_regs, 0x2000).0[..min_regs].to_vec();
        if expect_rc != 2 {
            let _ = emu.run(n_insns);
        }
        let exp_regs = emu.cpu_mut().reg_file.split_mut(min_regs, 0x2000).0[..min_regs].to_vec();
        let mut exp_mem = vec![0u8; 64];
        emu.mmu()
            .read_bytes_ro(Address::new(sp, 0x10000), &mut exp_mem)
            .expect("read mem");

        let names: &[&str] = match lang_id {
            "x86:LE:64:default" => &["RAX", "RBX", "RCX", "RDX", "R10", "CF", "PF", "ZF", "SF", "OF"],
            "AARCH64:LE:64:v8A" => &["x0", "x1", "x2", "x3", "x4", "x10", "NG", "ZR", "CY", "OV"],
            "ARM:LE:32:v8" => &["r0", "r1", "r2", "r3", "r10", "NG", "ZR", "CY", "OV"],
            "RISCV:LE:64:default" => &["zero", "a0", "a1", "a2", "s2"],
            _ => &[],
        };
        let mut check_regs = Vec::new();
        for rn in names {
            if let Some(vn) = isa.info().registers.varnode_by_name(rn) {
                check_regs.push(((*rn).to_string(), vn.offset, vn.size));
            }
        }
        cases.push(WasmCase {
            name: name.to_string(),
            isa: lang_id.to_string(),
            wasm_file: fname,
            wasm_len: m1.wasm_bytes.len(),
            deterministic: m1.wasm_bytes == m2.wasm_bytes,
            min_regs,
            entry_pc,
            ctx_w0: ctx.words[0],
            mem_base: 0x10000,
            init_regs_hex: encode_hex(&init_regs),
            init_mem_hex: encode_hex(&init_mem),
            exp_regs_hex: encode_hex(&exp_regs),
            exp_mem_hex: encode_hex(&exp_mem),
            exp_next_pc: if expect_rc == 2 { entry_pc } else { emu.pc().offset },
            exp_insns: if expect_rc == 2 { 0 } else { emu.icount() },
            expect_rc,
            check_regs,
            budget: 1000,
            use_tlb: false,
            tlb_pages: 1,
            code_ro_tlb: false,
            smc_page: 0,
            expect_loads: None,
            expect_stores: None,
            expect_smc: false,
            expect_self_loop: None,
            expect_min_blocks: 1,
            has_self_loop: false,
            block_count: 1,
            exact_insns: true,
        });
    }

    // Superblock / self-loop / direct-TLB / SMC fast-path cases (`WasmCompileOptions::fast()`).
    struct FastSpec {
        name: &'static str,
        lang: &'static str,
        hex: &'static str,
        inits: Vec<(&'static str, u64)>,
        budget: u64,
        emu_limit: u64,
        tlb_pages: usize,
        code_ro_tlb: bool,
        smc_page: u64,
        expect_rc: i32,
        expect_loads: Option<u32>,
        expect_stores: Option<u32>,
        expect_smc: bool,
        expect_self_loop: Option<bool>,
        expect_min_blocks: u32,
        exact_insns: bool,
    }
    let fast_specs = vec![
        FastSpec {
            name: "fast_x86_self_loop",
            lang: "x86:LE:64:default",
            hex: "4801c848ffc975f8",
            inits: vec![("RAX", 0), ("RCX", 50)],
            budget: 200,
            emu_limit: 150,
            tlb_pages: 1,
            code_ro_tlb: false,
            smc_page: 0,
            expect_rc: 0,
            expect_loads: Some(0),
            expect_stores: Some(0),
            expect_smc: false,
            expect_self_loop: Some(true),
            expect_min_blocks: 1,
            exact_insns: true,
        },
        FastSpec {
            name: "fast_x86_loop_budget",
            lang: "x86:LE:64:default",
            hex: "48ffc0ebfb",
            inits: vec![("RAX", 0)],
            budget: 20,
            emu_limit: 20,
            tlb_pages: 1,
            code_ro_tlb: false,
            smc_page: 0,
            expect_rc: 1,
            expect_loads: Some(0),
            expect_stores: Some(0),
            expect_smc: false,
            expect_self_loop: Some(true),
            expect_min_blocks: 1,
            exact_insns: true,
        },
        FastSpec {
            name: "fast_a64_self_loop",
            lang: "AARCH64:LE:64:v8A",
            hex: "0000018b210400f1c1ffff54",
            inits: vec![("x0", 0), ("x1", 40)],
            budget: 200,
            emu_limit: 120,
            tlb_pages: 1,
            code_ro_tlb: false,
            smc_page: 0,
            expect_rc: 0,
            expect_loads: Some(0),
            expect_stores: Some(0),
            expect_smc: false,
            expect_self_loop: Some(true),
            expect_min_blocks: 1,
            exact_insns: true,
        },
        FastSpec {
            name: "fast_rv64_self_loop",
            lang: "RISCV:LE:64:default",
            hex: "3305b5009385f5ffe39c05fe",
            inits: vec![("a0", 0), ("a1", 40)],
            budget: 200,
            emu_limit: 120,
            tlb_pages: 1,
            code_ro_tlb: false,
            smc_page: 0,
            expect_rc: 0,
            expect_loads: Some(0),
            expect_stores: Some(0),
            expect_smc: false,
            expect_self_loop: Some(true),
            expect_min_blocks: 1,
            exact_insns: true,
        },
        FastSpec {
            name: "fast_x86_superblock_diamond",
            lang: "x86:LE:64:default",
            hex: "4885db74064883c00aeb044883c0144801c8",
            inits: vec![("RAX", 5), ("RBX", 1), ("RCX", 3)],
            budget: 100,
            emu_limit: 5,
            tlb_pages: 1,
            code_ro_tlb: false,
            smc_page: 0,
            expect_rc: 0,
            expect_loads: Some(0),
            expect_stores: Some(0),
            expect_smc: false,
            expect_self_loop: None,
            expect_min_blocks: 2,
            exact_insns: true,
        },
        FastSpec {
            name: "fast_x86_tlb_hit",
            lang: "x86:LE:64:default",
            hex: "49894208498b5a084883c301",
            inits: vec![("RAX", 0xcafe_babe_1234_5678), ("R10", 0x10000)],
            budget: 100,
            emu_limit: 3,
            tlb_pages: 1,
            code_ro_tlb: false,
            smc_page: 0,
            expect_rc: 0,
            expect_loads: Some(0),
            expect_stores: Some(0),
            expect_smc: false,
            expect_self_loop: None,
            expect_min_blocks: 1,
            exact_insns: true,
        },
        FastSpec {
            name: "fast_x86_tlb_cross_page",
            lang: "x86:LE:64:default",
            hex: "498902498b1a",
            inits: vec![("RAX", 0x0102_0304_0506_0708), ("R10", 0x10ffc)],
            budget: 100,
            emu_limit: 2,
            tlb_pages: 2,
            code_ro_tlb: false,
            smc_page: 0,
            expect_rc: 0,
            expect_loads: Some(1),
            expect_stores: Some(1),
            expect_smc: false,
            expect_self_loop: None,
            expect_min_blocks: 1,
            exact_insns: true,
        },
        FastSpec {
            name: "fast_x86_tlb_smc",
            lang: "x86:LE:64:default",
            hex: "49890248ffc0",
            inits: vec![("RAX", 0x9090_9090_9090_9090), ("R10", 0x4000)],
            budget: 100,
            emu_limit: 1,
            tlb_pages: 1,
            code_ro_tlb: true,
            smc_page: 0x4000,
            expect_rc: 7,
            expect_loads: Some(0),
            expect_stores: Some(1),
            expect_smc: true,
            expect_self_loop: None,
            expect_min_blocks: 1,
            exact_insns: false,
        },
    ];
    for fs_spec in fast_specs {
        let isa = load_isa(&sleigh_dir, &cache_dir, fs_spec.lang);
        let code = decode_hex(fs_spec.hex);
        let entry_pc = 0x4000u64;
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
        let sp = emu.isa_info().default_space;
        emu.mmu_mut()
            .map_range(Address::new(sp, 0x4000), 0x1000, PagePerm::RWX | PagePerm::INIT)
            .expect("map code");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(sp, entry_pc), &code, true)
            .expect("write code");
        let data_len = (fs_spec.tlb_pages as u64) * 0x1000;
        emu.mmu_mut()
            .map_range(Address::new(sp, 0x10000), data_len, PagePerm::RW | PagePerm::INIT)
            .expect("map data");
        let ctx = emu.isa_info().default_context;
        let end_pc = entry_pc + code.len() as u64;
        emu.add_breakpoint(Address::new(sp, end_pc));
        let u1 = compile_block_for_host(&mut emu, entry_pc, ctx.words[0], WasmCompileOptions::fast())
            .expect("compile fast 1");
        let u2 = compile_block_for_host(&mut emu, entry_pc, ctx.words[0], WasmCompileOptions::fast())
            .expect("compile fast 2");
        let fname = format!("{}.wasm", fs_spec.name);
        fs::write(out_dir.join(&fname), &u1.wasm_bytes).expect("write wasm");

        emu.set_context(ctx);
        for (rn, rv) in &fs_spec.inits {
            emu.set_reg(rn, u128::from(*rv)).expect("set reg");
        }
        emu.set_pc(Address::new(sp, entry_pc));
        let min_regs = 0x6000usize;
        let init_regs = emu.cpu_mut().reg_file.split_mut(min_regs, 0x2000).0[..min_regs].to_vec();
        let _ = emu.run(fs_spec.emu_limit);
        let exp_regs = emu.cpu_mut().reg_file.split_mut(min_regs, 0x2000).0[..min_regs].to_vec();
        let init_mem = vec![0u8; data_len as usize];
        let mut exp_mem = vec![0u8; data_len as usize];
        emu.mmu()
            .read_bytes_ro(Address::new(sp, 0x10000), &mut exp_mem)
            .expect("read mem");
        let names: &[&str] = match fs_spec.lang {
            "x86:LE:64:default" => &["RAX", "RBX", "RCX", "R10", "CF", "ZF", "SF", "OF"],
            "AARCH64:LE:64:v8A" => &["x0", "x1", "NG", "ZR", "CY", "OV"],
            "RISCV:LE:64:default" => &["zero", "a0", "a1"],
            _ => &[],
        };
        let mut check_regs = Vec::new();
        for rn in names {
            if let Some(vn) = isa.info().registers.varnode_by_name(rn) {
                check_regs.push(((*rn).to_string(), vn.offset, vn.size));
            }
        }
        cases.push(WasmCase {
            name: fs_spec.name.to_string(),
            isa: fs_spec.lang.to_string(),
            wasm_file: fname,
            wasm_len: u1.wasm_bytes.len(),
            deterministic: u1.wasm_bytes == u2.wasm_bytes,
            min_regs,
            entry_pc,
            ctx_w0: ctx.words[0],
            mem_base: 0x10000,
            init_regs_hex: encode_hex(&init_regs),
            init_mem_hex: encode_hex(&init_mem),
            exp_regs_hex: encode_hex(&exp_regs),
            exp_mem_hex: encode_hex(&exp_mem),
            exp_next_pc: emu.pc().offset,
            exp_insns: emu.icount(),
            expect_rc: fs_spec.expect_rc,
            check_regs,
            budget: fs_spec.budget,
            use_tlb: true,
            tlb_pages: fs_spec.tlb_pages,
            code_ro_tlb: fs_spec.code_ro_tlb,
            smc_page: fs_spec.smc_page,
            expect_loads: fs_spec.expect_loads,
            expect_stores: fs_spec.expect_stores,
            expect_smc: fs_spec.expect_smc,
            expect_self_loop: fs_spec.expect_self_loop,
            expect_min_blocks: fs_spec.expect_min_blocks,
            has_self_loop: u1.has_self_loop,
            block_count: u1.block_count,
            exact_insns: fs_spec.exact_insns,
        });
    }
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&cases).expect("json"),
    )
    .expect("write manifest");
}
"""

NODE_RUNNER = r"""
const fs = require('fs');
const path = require('path');

const manifestPath = process.argv[2];
const dir = path.dirname(manifestPath);
const cases = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));

function hexToBytes(h) { return Uint8Array.from(Buffer.from(h, 'hex')); }
function readLE(buf, off, sz) {
  let v = 0n;
  for (let i = 0; i < sz; i++) v |= BigInt(buf[off + i]) << BigInt(i * 8);
  return v;
}
function writeLE(buf, off, val, sz) {
  let v = BigInt(val);
  for (let i = 0; i < sz; i++) buf[off + i] = Number((v >> BigInt(i * 8)) & 0xffn);
}

let pass = 0, fail = 0;
const failures = [];
for (const c of cases) {
  const wasmBytes = fs.readFileSync(path.join(dir, c.wasm_file));
  if (!c.deterministic || !WebAssembly.validate(wasmBytes)) {
    fail++;
    failures.push({ name: c.name, err: !c.deterministic ? 'non-deterministic bytes' : 'WebAssembly.validate failed' });
    continue;
  }
  const memory = new WebAssembly.Memory({ initial: 8 });
  const u8 = new Uint8Array(memory.buffer);
  const dv = new DataView(memory.buffer);
  const REGS_BASE = 0, UNIQ_BASE = 0x10000, CTX_BASE = 0x20000, TLB_BASE = 0x21000, GUEST_HOST_BASE = 0x30000, CODE_HOST_BASE = 0x38000;
  const guestMemBase = BigInt(c.mem_base);
  const initMemBytes = hexToBytes(c.init_mem_hex);
  const guestMem = c.use_tlb ? u8.subarray(GUEST_HOST_BASE, GUEST_HOST_BASE + initMemBytes.length) : initMemBytes;
  guestMem.set(initMemBytes);
  u8.set(hexToBytes(c.init_regs_hex), REGS_BASE);
  dv.setBigUint64(CTX_BASE + 0, BigInt(c.entry_pc), true);
  dv.setBigUint64(CTX_BASE + 8, 0n, true);
  dv.setBigUint64(CTX_BASE + 16, BigInt(c.budget), true);
  dv.setUint32(CTX_BASE + 24, UNIQ_BASE, true);
  dv.setUint32(CTX_BASE + 28, 0, true);
  dv.setUint32(CTX_BASE + 32, c.ctx_w0 >>> 0, true);
  dv.setUint32(CTX_BASE + 36, 0, true);
  dv.setUint32(CTX_BASE + 40, c.use_tlb ? TLB_BASE : 0, true);
  if (c.use_tlb) {
    u8.fill(0, TLB_BASE, TLB_BASE + 4096);
    const setTlb = (vpn, hostBase, perms) => {
      const slot = Number(BigInt(vpn) & 255n);
      const off = TLB_BASE + slot * 16;
      dv.setBigUint64(off + 0, (BigInt(vpn) << 1n) | 1n, true);
      dv.setUint32(off + 8, (hostBase - Number((BigInt(vpn) << 12n) & 0xffffffffn)) >>> 0, true);
      dv.setUint32(off + 12, perms >>> 0, true);
    };
    const baseVpn = guestMemBase >> 12n;
    for (let p = 0; p < (c.tlb_pages || 1); p++) {
      setTlb(baseVpn + BigInt(p), GUEST_HOST_BASE + p * 4096, 3);
    }
    if (c.code_ro_tlb) {
      setTlb(BigInt(c.entry_pc) >> 12n, CODE_HOST_BASE, 1);
    }
  }

  let loadCalls = 0, storeCalls = 0;
  const smcPage = BigInt(c.smc_page || 0);
  const imports = {
    env: {
      memory,
      mem_load(ctx, addr, size) {
        loadCalls++;
        const off = Number(BigInt.asUintN(64, addr) - guestMemBase);
        if (off < 0 || off + size > guestMem.length) {
          dv.setUint32(ctx + 28, 3, true);
          return 0n;
        }
        return readLE(guestMem, off, size);
      },
      mem_store(ctx, addr, val, size) {
        storeCalls++;
        const ua = BigInt.asUintN(64, addr);
        if (smcPage !== 0n && ua >= smcPage && ua < smcPage + 4096n) {
          dv.setUint32(ctx + 36, 1, true);
          return 1;
        }
        const off = Number(ua - guestMemBase);
        if (off < 0 || off + size > guestMem.length) {
          dv.setUint32(ctx + 28, 3, true);
          return 2;
        }
        writeLE(guestMem, off, BigInt.asUintN(64, val), size);
        return 0;
      },
      bailout(ctx, instPc) {
        dv.setUint32(ctx + 28, 2, true);
        dv.setBigUint64(ctx + 0, BigInt.asUintN(64, instPc), true);
        return 2;
      },
    },
  };

  let rc;
  try {
    rc = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), imports).exports.run(REGS_BASE, CTX_BASE);
  } catch (e) {
    fail++;
    failures.push({ name: c.name, err: String(e) });
    continue;
  }

  const diffs = [];
  if (rc !== c.expect_rc) diffs.push(`rc want=${c.expect_rc} got=${rc}`);
  const nextPc = dv.getBigUint64(CTX_BASE + 0, true);
  const insns = dv.getBigUint64(CTX_BASE + 8, true);
  if (nextPc !== BigInt(c.exp_next_pc)) diffs.push(`next_pc want=0x${BigInt(c.exp_next_pc).toString(16)} got=0x${nextPc.toString(16)}`);
  if (c.exact_insns && insns !== BigInt(c.exp_insns)) diffs.push(`insns want=${c.exp_insns} got=${insns}`);
  if (c.expect_loads !== null && loadCalls !== c.expect_loads) diffs.push(`loads want=${c.expect_loads} got=${loadCalls}`);
  if (c.expect_stores !== null && storeCalls !== c.expect_stores) diffs.push(`stores want=${c.expect_stores} got=${storeCalls}`);
  if (c.expect_smc && dv.getUint32(CTX_BASE + 36, true) === 0) diffs.push('smc_pending=0');
  if (c.expect_self_loop !== null && c.has_self_loop !== c.expect_self_loop) diffs.push(`has_self_loop=${c.has_self_loop}`);
  if (c.block_count < c.expect_min_blocks) diffs.push(`blocks want>=${c.expect_min_blocks} got=${c.block_count}`);
  const expRegs = hexToBytes(c.exp_regs_hex);
  const expMem = hexToBytes(c.exp_mem_hex);
  for (const [rname, roff, rsz] of c.check_regs) {
    if (rsz > 8 || roff + rsz > expRegs.length) continue;
    const want = readLE(expRegs, roff, rsz);
    const got = readLE(u8, REGS_BASE + roff, rsz);
    if (want !== got) diffs.push(`${rname}: want=0x${want.toString(16)} got=0x${got.toString(16)}`);
  }
  if (Buffer.compare(Buffer.from(guestMem), Buffer.from(expMem)) !== 0) diffs.push('mem mismatch');
  if (diffs.length === 0) pass++;
  else { fail++; failures.push({ name: c.name, err: diffs.join('; ') }); }
}
console.log(JSON.stringify({ runtime: 'node-v8', version: process.version, pass, fail, failures }));
"""


def wat_bytes(data: bytes) -> str:
    return "".join(f"\\{x:02x}" for x in data)


def wat_data_if_nonzero(offset: int, data: bytes | bytearray) -> str:
    if not data or not any(data):
        return ""
    return f'  (data (i32.const {offset:#x}) "{wat_bytes(bytes(data))}")\n'


def build_wasmtime_wat(case: dict[str, object]) -> tuple[str, str]:
    regs_base = 0x00000
    uniq_base = 0x10000
    ctx_base = 0x20000
    loads_cnt = 0x20100
    stores_cnt = 0x20104
    tlb_base = 0x21000
    guest_host_base = 0x30000
    guest_host_max = 0x8000
    code_host_base = 0x38000
    exp_regs_base = 0x40000
    exp_regs_max = 0x8000
    exp_mem_base = 0x48000
    page_size = 0x1000
    tlb_slots = 256
    tlb_entry_bytes = 16

    init_regs = bytes.fromhex(str(case["init_regs_hex"]))
    init_mem = bytes.fromhex(str(case["init_mem_hex"]))
    exp_regs = bytes.fromhex(str(case["exp_regs_hex"]))
    exp_mem = bytes.fromhex(str(case["exp_mem_hex"]))
    if len(init_regs) > exp_regs_max or len(exp_regs) > exp_regs_max:
        raise ValueError(f"case {case['name']} regs exceeds {exp_regs_max} bytes")
    if len(init_mem) > guest_host_max or len(exp_mem) > guest_host_max:
        raise ValueError(f"case {case['name']} guest_mem exceeds {guest_host_max} bytes")
    if len(init_regs) != len(exp_regs) or len(init_mem) != len(exp_mem):
        raise ValueError(f"case {case['name']} init/exp buffer size mismatch")

    mem_base = int(case["mem_base"])  # type: ignore[arg-type]
    entry_pc = int(case["entry_pc"])  # type: ignore[arg-type]
    ctx_w0 = int(case["ctx_w0"])  # type: ignore[arg-type]
    budget = int(case["budget"])  # type: ignore[arg-type]
    exp_npc = int(case["exp_next_pc"])  # type: ignore[arg-type]
    exp_insns = int(case["exp_insns"])  # type: ignore[arg-type]
    expect_rc = int(case["expect_rc"])  # type: ignore[arg-type]
    use_tlb = bool(case.get("use_tlb", False))
    tlb_pages = int(case.get("tlb_pages") or 1)  # type: ignore[arg-type]
    code_ro_tlb = bool(case.get("code_ro_tlb", False))
    smc_page = int(case.get("smc_page") or 0)  # type: ignore[arg-type]
    expect_loads = case.get("expect_loads")
    expect_stores = case.get("expect_stores")
    expect_smc = bool(case.get("expect_smc", False))
    exact_insns = bool(case.get("exact_insns", True))

    tlb_buf = bytearray(tlb_slots * tlb_entry_bytes)
    if use_tlb:
        if tlb_pages * page_size > guest_host_max:
            raise ValueError(f"case {case['name']} tlb_pages={tlb_pages} exceeds capacity")

        def set_tlb(vpn: int, host_base: int, perms: int) -> None:
            slot = vpn & (tlb_slots - 1)
            off = slot * tlb_entry_bytes
            tag = (vpn << 1) | 1
            addend = (host_base - ((vpn << 12) & 0xFFFFFFFF)) & 0xFFFFFFFF
            struct.pack_into("<QII", tlb_buf, off, tag, addend, perms & 0xFFFFFFFF)

        base_vpn = mem_base >> 12
        for p in range(tlb_pages):
            set_tlb(base_vpn + p, guest_host_base + p * page_size, 3)
        if code_ro_tlb:
            set_tlb(entry_pc >> 12, code_host_base, 1)

    smc_guard = ""
    if smc_page != 0:
        smc_guard = (
            f"    (if (i32.and (i64.ge_u (local.get $addr) (i64.const {smc_page}))\n"
            f"                 (i64.lt_u (local.get $addr) (i64.const {smc_page + page_size})))\n"
            f"      (then (i32.store (i32.add (local.get $ctx) (i32.const 36)) (i32.const 1)) (return (i32.const 1))))\n"
        )

    data_segs = (
        wat_data_if_nonzero(regs_base, init_regs)
        + (wat_data_if_nonzero(tlb_base, tlb_buf) if use_tlb else "")
        + wat_data_if_nonzero(guest_host_base, init_mem)
        + wat_data_if_nonzero(exp_regs_base, exp_regs)
        + wat_data_if_nonzero(exp_mem_base, exp_mem)
    )
    env_wat = f"""(module
  (memory (export "memory") 8)
{data_segs}  (func (export "mem_load") (param $ctx i32) (param $addr i64) (param $size i32) (result i64)
    (local $off i64) (local $ptr i32)
    (i32.store (i32.const {loads_cnt:#x}) (i32.add (i32.load (i32.const {loads_cnt:#x})) (i32.const 1)))
    (local.set $off (i64.sub (local.get $addr) (i64.const {mem_base})))
    (if (i32.or (i64.lt_s (local.get $off) (i64.const 0))
                (i64.gt_u (i64.add (local.get $off) (i64.extend_i32_u (local.get $size))) (i64.const {len(init_mem)})))
      (then (i32.store (i32.add (local.get $ctx) (i32.const 28)) (i32.const 3)) (return (i64.const 0))))
    (local.set $ptr (i32.add (i32.const {guest_host_base:#x}) (i32.wrap_i64 (local.get $off))))
    (if (i32.eq (local.get $size) (i32.const 1)) (then (return (i64.load8_u (local.get $ptr)))))
    (if (i32.eq (local.get $size) (i32.const 2)) (then (return (i64.load16_u align=1 (local.get $ptr)))))
    (if (i32.eq (local.get $size) (i32.const 4)) (then (return (i64.load32_u align=1 (local.get $ptr)))))
    (i64.load align=1 (local.get $ptr)))
  (func (export "mem_store") (param $ctx i32) (param $addr i64) (param $val i64) (param $size i32) (result i32)
    (local $off i64) (local $ptr i32)
    (i32.store (i32.const {stores_cnt:#x}) (i32.add (i32.load (i32.const {stores_cnt:#x})) (i32.const 1)))
{smc_guard}    (local.set $off (i64.sub (local.get $addr) (i64.const {mem_base})))
    (if (i32.or (i64.lt_s (local.get $off) (i64.const 0))
                (i64.gt_u (i64.add (local.get $off) (i64.extend_i32_u (local.get $size))) (i64.const {len(init_mem)})))
      (then (i32.store (i32.add (local.get $ctx) (i32.const 28)) (i32.const 3)) (return (i32.const 2))))
    (local.set $ptr (i32.add (i32.const {guest_host_base:#x}) (i32.wrap_i64 (local.get $off))))
    (if (i32.eq (local.get $size) (i32.const 1)) (then (i64.store8 (local.get $ptr) (local.get $val)) (return (i32.const 0))))
    (if (i32.eq (local.get $size) (i32.const 2)) (then (i64.store16 align=1 (local.get $ptr) (local.get $val)) (return (i32.const 0))))
    (if (i32.eq (local.get $size) (i32.const 4)) (then (i64.store32 align=1 (local.get $ptr) (local.get $val)) (return (i32.const 0))))
    (i64.store align=1 (local.get $ptr) (local.get $val)) (i32.const 0))
  (func (export "bailout") (param $ctx i32) (param $pc i64) (result i32)
    (i32.store (i32.add (local.get $ctx) (i32.const 28)) (i32.const 2))
    (i64.store (local.get $ctx) (local.get $pc)) (i32.const 2)))
"""
    checks = []
    if exact_insns:
        checks.append(
            f"(if (i64.ne (i64.load (i32.const {ctx_base + 8:#x})) (i64.const {exp_insns})) (then (return (i32.const 21))))"
        )
    if expect_loads is not None:
        checks.append(
            f"(if (i32.ne (i32.load (i32.const {loads_cnt:#x})) (i32.const {int(expect_loads)})) (then (return (i32.const 22))))"  # type: ignore[arg-type]
        )
    if expect_stores is not None:
        checks.append(
            f"(if (i32.ne (i32.load (i32.const {stores_cnt:#x})) (i32.const {int(expect_stores)})) (then (return (i32.const 23))))"  # type: ignore[arg-type]
        )
    if expect_smc:
        checks.append(
            f"(if (i32.eq (i32.load (i32.const {ctx_base + 36:#x})) (i32.const 0)) (then (return (i32.const 24))))"
        )
    for idx, (_rname, roff, rsz) in enumerate(case["check_regs"]):  # type: ignore[arg-type]
        if rsz > 8 or roff + rsz > len(exp_regs):
            continue
        for b in range(rsz):
            o = roff + b
            checks.append(
                f"(if (i32.ne (i32.load8_u (i32.const {regs_base + o})) (i32.load8_u (i32.const {exp_regs_base + o}))) (then (return (i32.const {100 + idx}))))"
            )
    mem_loop = f"""(local.set $i (i32.const 0))
    (block $done
      (loop $cmp
        (br_if $done (i32.ge_u (local.get $i) (i32.const {len(exp_mem)})))
        (if (i32.ne (i32.load8_u (i32.add (i32.const {guest_host_base:#x}) (local.get $i)))
                    (i32.load8_u (i32.add (i32.const {exp_mem_base:#x}) (local.get $i))))
          (then (return (i32.add (i32.const 300) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $cmp)))"""
    tlb_ptr = tlb_base if use_tlb else 0
    drv_wat = f"""(module
  (import "env" "memory" (memory 8))
  (import "jit" "run" (func $jit_run (param i32 i32) (result i32)))
  (func (export "check") (result i32)
    (local $rc i32) (local $i i32)
    (i64.store (i32.const {ctx_base:#x}) (i64.const {entry_pc}))
    (i64.store (i32.const {ctx_base + 8:#x}) (i64.const 0))
    (i64.store (i32.const {ctx_base + 16:#x}) (i64.const {budget}))
    (i32.store (i32.const {ctx_base + 24:#x}) (i32.const {uniq_base:#x}))
    (i32.store (i32.const {ctx_base + 28:#x}) (i32.const 0))
    (i32.store (i32.const {ctx_base + 32:#x}) (i32.const {ctx_w0}))
    (i32.store (i32.const {ctx_base + 36:#x}) (i32.const 0))
    (i32.store (i32.const {ctx_base + 40:#x}) (i32.const {tlb_ptr:#x}))
    (i32.store (i32.const {loads_cnt:#x}) (i32.const 0))
    (i32.store (i32.const {stores_cnt:#x}) (i32.const 0))
    (local.set $rc (call $jit_run (i32.const {regs_base:#x}) (i32.const {ctx_base:#x})))
    (if (i32.ne (local.get $rc) (i32.const {expect_rc})) (then (return (i32.add (i32.const 10) (local.get $rc)))))
    (if (i64.ne (i64.load (i32.const {ctx_base:#x})) (i64.const {exp_npc})) (then (return (i32.const 20))))
    {"".join(checks)}
    {mem_loop}
    (i32.const 0)))
"""
    return env_wat, drv_wat


def resolve_sleigh_dir(_repo: Path, explicit: Path | None) -> Path:
    if explicit:
        return explicit.resolve()
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        env_dir = os.environ.get(key)
        if env_dir:
            return Path(env_dir).resolve()
    raise SystemExit("[wasm_e2e] error: set --sleigh-dir or GONDELI_SLEIGH_DIR / GONDELI_GHIDRA_SLA_DIR")


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Live Wasm-in-Wasm JIT parity test (Node.js V8 + Wasmtime).")
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--isa-cache-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    node_bin = shutil.which("node")
    wasmtime_bin = shutil.which("wasmtime")
    if not node_bin and not wasmtime_bin:
        print("[wasm_e2e] error: neither `node` nor `wasmtime` found in PATH", file=sys.stderr)
        return 2
    sleigh_dir = resolve_sleigh_dir(repo, args.sleigh_dir)

    with tempfile.TemporaryDirectory(prefix="gndli-wasm-e2e-") as td:
        tdp = Path(td)
        crate_dir = tdp / "exporter"
        (crate_dir / "src").mkdir(parents=True)
        cargo_toml = f"""[package]
name = "gndli-wasm-e2e-exporter"
version = "0.1.0"
edition = "2024"

[workspace]

[dependencies]
gndli-core = {{ path = "{(repo / 'crates/gndli-core').as_posix()}" }}
gndli-sleigh = {{ path = "{(repo / 'crates/gndli-sleigh').as_posix()}" }}
gndli-lift = {{ path = "{(repo / 'crates/gndli-lift').as_posix()}" }}
gndli-emu = {{ path = "{(repo / 'crates/gndli-emu').as_posix()}" }}
gndli-jit = {{ path = "{(repo / 'crates/gndli-jit').as_posix()}", default-features = false, features = ["cit-runtime"] }}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"

[patch.crates-io]
wazabin-sleigh = {{ path = "{(repo / 'third_party/wazabin-sleigh').as_posix()}" }}
"""
        (crate_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
        (crate_dir / "src" / "main.rs").write_text(RUST_EXPORTER, encoding="utf-8")
        if (repo / "Cargo.lock").is_file():
            shutil.copy2(repo / "Cargo.lock", crate_dir / "Cargo.lock")
        target_dir = args.target_dir or (
            Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else tdp / "target"
        )
        cache_dir = args.isa_cache_dir or (tdp / "isa_cache")
        out_dir = tdp / "out"
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target_dir)
        subprocess.run(
            [
                "cargo", "run", "--release", "--offline", "--quiet",
                "--manifest-path", str(crate_dir / "Cargo.toml"),
                "--", str(sleigh_dir), str(cache_dir), str(out_dir),
            ],
            env=env, check=True,
        )
        manifest_path = out_dir / "manifest.json"
        cases = json.loads(manifest_path.read_text(encoding="utf-8"))

        results: list[dict[str, object]] = []
        ok = True
        if node_bin:
            js_path = tdp / "run.js"
            js_path.write_text(NODE_RUNNER, encoding="utf-8")
            proc = subprocess.run([node_bin, str(js_path), str(manifest_path)], capture_output=True, text=True, check=True)
            res = json.loads(proc.stdout)
            results.append(res)
            ok = ok and (res["fail"] == 0)
            print(f"[wasm_e2e] node-v8 ({res['version']}): {res['pass']}/{res['pass'] + res['fail']} PASS")
            for f in res["failures"]:
                print(f"  FAIL {f['name']}: {f['err']}")

        if wasmtime_bin:
            ver = subprocess.check_output([wasmtime_bin, "--version"], text=True).strip()
            wp = wf = 0
            wfails = []
            for c in cases:
                if not c["deterministic"]:
                    wf += 1
                    wfails.append({"name": c["name"], "err": "non-deterministic bytes"})
                    continue
                if c.get("expect_self_loop") is not None and c.get("has_self_loop") != c.get("expect_self_loop"):
                    wf += 1
                    wfails.append({"name": c["name"], "err": f"has_self_loop={c.get('has_self_loop')}"})
                    continue
                if int(c.get("block_count", 1)) < int(c.get("expect_min_blocks", 1)):
                    wf += 1
                    wfails.append({
                        "name": c["name"],
                        "err": f"blocks want>={c.get('expect_min_blocks')} got={c.get('block_count')}",
                    })
                    continue
                env_wat, drv_wat = build_wasmtime_wat(c)
                ep, dp = tdp / "env.wat", tdp / "drv.wat"
                ep.write_text(env_wat, encoding="utf-8")
                dp.write_text(drv_wat, encoding="utf-8")
                proc = subprocess.run(
                    [wasmtime_bin, "--preload", f"env={ep}", "--preload", f"jit={out_dir / c['wasm_file']}", "--invoke", "check", str(dp)],
                    capture_output=True, text=True, check=False, timeout=15,
                )
                nums = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().lstrip("-").isdigit()]
                if proc.returncode == 0 and nums and nums[-1] == "0":
                    wp += 1
                else:
                    wf += 1
                    stderr_tail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ""
                    code = nums[-1] if nums else f"rc={proc.returncode}"
                    wfails.append({"name": c["name"], "code": f"{code} {stderr_tail}".strip()})
            wres = {"runtime": "wasmtime", "version": ver, "pass": wp, "fail": wf, "failures": wfails}
            results.append(wres)
            ok = ok and (wf == 0)
            print(f"[wasm_e2e] wasmtime ({ver}): {wp}/{wp + wf} PASS")
            for f in wfails:
                print(f"  FAIL {f['name']}: code={f.get('code', f.get('err'))}")

        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps({"cases": len(cases), "results": results}, indent=2) + "\n", encoding="utf-8")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
