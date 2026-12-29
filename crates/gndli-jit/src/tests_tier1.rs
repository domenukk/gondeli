//! Native `x86_64` Tier-1 baseline & `JitCodeCache` unit tests.

#![cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]

use core::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};

use cit::{FunctionKind, SlabPoolClass};
use gndli_lift::BasicBlock;
use gndli_sleigh::{ContextState, IsaInfo, PcodeInst, PcodeOp, UserOpId};

use crate::tests_core::*;
use crate::tier1_x86::{compile_tier1_x86, finalize_tier1_relocs};
use crate::{
    BlockKey, ChainExit, InsertBlockSpec, JitCodeCache, JitContext, JitExitReason, JitHelpers,
    JitStats, NativeTlbEntry, STORE_STATUS_ABORT, STORE_STATUS_OK, STORE_STATUS_SMC,
    ShadowJitFrame,
};
use crate::{ExecTier, JitConfig, check_no_rwx, eval_const_alu};

struct MockMem {
    data: Vec<u8>,
    base: u64,
    fault_addr: Option<u64>,
    smc_addr: Option<u64>,
    load_calls: u64,
    store_calls: u64,
}

static BP_HITS: AtomicU64 = AtomicU64::new(0);

/// # Safety
/// `ctx` must point to a valid `JitContext` with `emu_ptr` pointing to `MockMem`.
unsafe extern "C" fn mock_load(ctx: *mut JitContext, addr: u64, size: u32) -> u64 {
    catch_unwind(AssertUnwindSafe(|| -> u64 {
        // SAFETY: test harness passes valid pinned pointers.
        let c = unsafe { &mut *ctx };
        // SAFETY: test harness sets `emu_ptr` to `&mut MockMem`.
        let m = unsafe { &mut *c.emu_ptr.cast::<MockMem>() };
        m.load_calls += 1;
        if m.fault_addr == Some(addr) {
            c.exit_reason = JitExitReason::Fault as u32;
            return 0;
        }
        let sz = size as usize;
        let Some(rel) = addr.checked_sub(m.base).map(|v| v as usize) else {
            c.exit_reason = JitExitReason::Fault as u32;
            return 0;
        };
        if rel.saturating_add(sz) > m.data.len() {
            c.exit_reason = JitExitReason::Fault as u32;
            return 0;
        }
        let mut buf = [0u8; 8];
        buf[..sz].copy_from_slice(&m.data[rel..rel + sz]);
        u64::from_le_bytes(buf)
    }))
    .unwrap_or_default()
}

/// # Safety
/// Same as `mock_load`.
unsafe extern "C" fn mock_store(ctx: *mut JitContext, addr: u64, val: u64, size: u32) -> u32 {
    catch_unwind(AssertUnwindSafe(|| -> u32 {
        // SAFETY: test harness passes valid pinned pointers.
        let c = unsafe { &mut *ctx };
        // SAFETY: test harness sets `emu_ptr` to `&mut MockMem`.
        let m = unsafe { &mut *c.emu_ptr.cast::<MockMem>() };
        m.store_calls += 1;
        if m.fault_addr == Some(addr) {
            c.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        }
        let sz = size as usize;
        let Some(rel) = addr.checked_sub(m.base).map(|v| v as usize) else {
            c.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        };
        if rel.saturating_add(sz) > m.data.len() {
            c.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        }
        let bytes = val.to_le_bytes();
        m.data[rel..rel + sz].copy_from_slice(&bytes[..sz]);
        if m.smc_addr == Some(addr) {
            STORE_STATUS_SMC
        } else {
            STORE_STATUS_OK
        }
    }))
    .unwrap_or(STORE_STATUS_ABORT)
}

/// # Safety
/// Same as `mock_load`.
unsafe extern "C" fn mock_space_load(
    ctx: *mut JitContext,
    _space: u32,
    addr: u64,
    size: u32,
) -> u64 {
    // SAFETY: forwards to `mock_load`.
    unsafe { mock_load(ctx, addr, size) }
}

/// # Safety
/// Same as `mock_load`.
unsafe extern "C" fn mock_space_store(
    ctx: *mut JitContext,
    _space: u32,
    addr: u64,
    val: u64,
    size: u32,
) -> u32 {
    // SAFETY: forwards to `mock_store`.
    unsafe { mock_store(ctx, addr, val, size) }
}

/// # Safety
/// Same as `mock_load`.
unsafe extern "C" fn mock_bail(_ctx: *mut JitContext, _a: u32, _pc: u64) -> u32 {
    JitExitReason::BailoutToInterp as u32
}

/// # Safety
/// Same as `mock_load`.
unsafe extern "C" fn mock_bail2(_ctx: *mut JitContext, _pc: u64) -> u32 {
    JitExitReason::BailoutToInterp as u32
}

/// # Safety
/// Same as `mock_load`.
unsafe extern "C" fn mock_bp(ctx: *mut JitContext) -> u32 {
    BP_HITS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: test harness passes valid pointer.
    unsafe {
        (*ctx).exit_reason = JitExitReason::Breakpoint as u32;
    }
    JitExitReason::Breakpoint as u32
}

static MOCK_HELPERS: JitHelpers = JitHelpers {
    mem_load: mock_load,
    mem_store: mock_store,
    space_load: mock_space_load,
    space_store: mock_space_store,
    call_other: mock_bail,
    bailout: mock_bail2,
    float_op: mock_bail,
    breakpoint_hook: mock_bp,
};

fn test_cache(wx_strict: bool) -> JitCodeCache {
    let cfg = JitConfig {
        wx_strict,
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        enable_chaining: true,
        enable_host_pc_map: true,
        ..JitConfig::default()
    };
    JitCodeCache::new(&cfg, Some((mock_bp as *const ()).addr())).expect("cache")
}

fn install_t1(
    cache: &mut JitCodeCache,
    blk: &BasicBlock,
    isa: &IsaInfo,
    stats: &mut JitStats,
) -> BlockKey {
    let art = compile_tier1_x86(blk, isa).expect("compile t1");
    let (slot, resolved) = cache
        .alloc_slot(
            art.code.len(),
            ExecTier::Tier1,
            SlabPoolClass::Cold,
            stats,
            |dst, rx| finalize_tier1_relocs(dst, rx, &art),
        )
        .expect("alloc");
    let key = BlockKey::new(blk.range.start, ContextState::ZERO, &[0u8; 32]);
    let spec = InsertBlockSpec {
        key,
        tier: ExecTier::Tier1,
        byte_len: blk.range.end - blk.range.start,
        insn_count: art.opt.insts.len() as u16,
        pcode_ops: art.opt.opt_op_count,
        min_regs_bytes: art.opt.min_regs_bytes,
        min_unique_bytes: art.opt.min_unique_bytes,
        slot,
        trap_sites: art.trap_sites,
        hook_site: Some(art.hook_site),
        chain_exits: resolved
            .into_iter()
            .map(|e| ChainExit {
                target_pc: e.target_pc,
                patch_offset: e.patch_offset,
                kind: e.kind,
                fallback_offset: e.fallback_offset,
                linked_target: None,
            })
            .collect(),
        extra_ranges: Vec::new(),
    };
    let _p = cache.insert_block(spec, stats).expect("insert");
    key
}

struct RunEnv<'a> {
    regs: &'a mut [u8],
    uniq: &'a mut [u8],
    mem: &'a mut MockMem,
    tlb_r: &'a [NativeTlbEntry],
    tlb_w: &'a [NativeTlbEntry],
}

fn run_key(
    cache: &JitCodeCache,
    key: BlockKey,
    env: &mut RunEnv<'_>,
    budget: u64,
) -> (JitExitReason, u64, u64) {
    let blk = cache.get(&key).expect("present");
    let f = cache.resolve_entry(blk).expect("entry");
    let mask = if env.tlb_r.is_empty() {
        0
    } else {
        (env.tlb_r.len() - 1) as u64
    };
    let mut frame = ShadowJitFrame::new(JitContext {
        regs_ptr: env.regs.as_mut_ptr(),
        regs_len: env.regs.len(),
        unique_ptr: env.uniq.as_mut_ptr(),
        unique_len: env.uniq.len(),
        emu_ptr: (&raw mut *env.mem).cast::<c_void>(),
        next_pc: key.pc,
        next_ctx_w0: 0,
        exit_reason: 0,
        insns_executed: 0,
        icount_budget: budget,
        helper_table: &raw const MOCK_HELPERS,
        tlb_read: if env.tlb_r.is_empty() {
            core::ptr::null()
        } else {
            env.tlb_r.as_ptr()
        },
        tlb_write: if env.tlb_w.is_empty() {
            core::ptr::null()
        } else {
            env.tlb_w.as_ptr()
        },
        tlb_mask: mask,
        shadow_nonzero_mask: 0,
        tlb_rw: core::ptr::null(),
    });
    // SAFETY: `f` came from `resolve_entry`, `frame` is a live `ShadowJitFrame` with `ctx` at
    // offset 0 and full-frame provenance via `as_ctx_ptr`, buffers live across the call, and
    // helpers catch unwinds.
    let raw = unsafe { f(frame.as_ctx_ptr()) };
    (
        JitExitReason::from_u32(raw),
        frame.ctx.next_pc,
        frame.ctx.insns_executed,
    )
}

#[test]
fn tier1_alu_carry_shifts_match_oracle_and_no_rwx() {
    let isa = synthetic_isa();
    let mut cache = test_cache(false);
    let mut stats = JitStats::default();
    let mut regs = vec![0u8; 256];
    let mut uniq = vec![0u8; 256];
    let mut mem = MockMem {
        data: vec![0u8; 8192],
        base: 0x10000,
        fault_addr: None,
        smc_addr: None,
        load_calls: 0,
        store_calls: 0,
    };

    let edge_vals: &[u64] = &[
        0,
        1,
        2,
        0x7F,
        0x80,
        0xFF,
        0x7FFF,
        0x8000,
        0xFFFF,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        u64::MAX,
    ];
    let bin_ops = [
        PcodeOp::IntAdd,
        PcodeOp::IntSub,
        PcodeOp::IntAnd,
        PcodeOp::IntOr,
        PcodeOp::IntXor,
        PcodeOp::IntMult,
        PcodeOp::IntEqual,
        PcodeOp::IntNotEqual,
        PcodeOp::IntLess,
        PcodeOp::IntLessEqual,
        PcodeOp::IntSLess,
        PcodeOp::IntSLessEqual,
        PcodeOp::IntCarry,
        PcodeOp::IntSCarry,
        PcodeOp::IntSBorrow,
    ];
    let mut pc = 0x1000u64;
    for &sz in &[1u32, 2, 4, 8] {
        for &op in &bin_ops {
            let dsz = if matches!(
                op,
                PcodeOp::IntAdd
                    | PcodeOp::IntSub
                    | PcodeOp::IntAnd
                    | PcodeOp::IntOr
                    | PcodeOp::IntXor
                    | PcodeOp::IntMult
            ) {
                sz
            } else {
                1
            };
            let blk = make_block(vec![make_inst(
                pc,
                4,
                vec![p_op(
                    op,
                    Some(r_vn(16, dsz)),
                    vec![r_vn(0, sz), r_vn(8, sz)],
                )],
            )]);
            let key = install_t1(&mut cache, &blk, &isa, &mut stats);
            for &a in edge_vals {
                for &b in edge_vals {
                    regs[0..8].copy_from_slice(&a.to_le_bytes());
                    regs[8..16].copy_from_slice(&b.to_le_bytes());
                    regs[16..24].fill(0xAA);
                    let mut env = RunEnv {
                        regs: &mut regs,
                        uniq: &mut uniq,
                        mem: &mut mem,
                        tlb_r: &[],
                        tlb_w: &[],
                    };
                    let (reason, npc, insns) = run_key(&cache, key, &mut env, 10);
                    assert_eq!(reason, JitExitReason::NextBlock);
                    assert_eq!(npc, pc + 4);
                    assert_eq!(insns, 1);
                    let mut got_buf = [0u8; 8];
                    got_buf[..dsz as usize].copy_from_slice(&regs[16..16 + dsz as usize]);
                    let got = u64::from_le_bytes(got_buf);
                    let want = eval_const_alu(op, dsz as u8, a, sz as u8, Some((b, sz as u8)))
                        .expect("oracle");
                    assert_eq!(got, want, "op={op:?} sz={sz} a={a:#x} b={b:#x}");
                }
            }
            pc += 8;
        }
    }

    // Shifts 0..=255 (including >= width for 1/2/4/8 B and negative IntSRight).
    for &sz in &[1u32, 2, 4, 8] {
        for &op in &[PcodeOp::IntLeft, PcodeOp::IntRight, PcodeOp::IntSRight] {
            let blk = make_block(vec![make_inst(
                pc,
                4,
                vec![p_op(op, Some(r_vn(16, sz)), vec![r_vn(0, sz), r_vn(8, 1)])],
            )]);
            let key = install_t1(&mut cache, &blk, &isa, &mut stats);
            for &a in &[
                0u64,
                1,
                0x80,
                0x8000,
                0x8000_0000,
                0x8000_0000_0000_0000,
                u64::MAX,
            ] {
                for s in 0u8..=130 {
                    regs[0..8].copy_from_slice(&a.to_le_bytes());
                    regs[8] = s;
                    let mut env = RunEnv {
                        regs: &mut regs,
                        uniq: &mut uniq,
                        mem: &mut mem,
                        tlb_r: &[],
                        tlb_w: &[],
                    };
                    let (reason, _, _) = run_key(&cache, key, &mut env, 10);
                    assert_eq!(reason, JitExitReason::NextBlock);
                    let mut got_buf = [0u8; 8];
                    got_buf[..sz as usize].copy_from_slice(&regs[16..16 + sz as usize]);
                    let got = u64::from_le_bytes(got_buf);
                    let want = eval_const_alu(op, sz as u8, a, sz as u8, Some((u64::from(s), 1)))
                        .expect("oracle");
                    assert_eq!(got, want, "op={op:?} sz={sz} a={a:#x} s={s}");
                }
            }
            pc += 8;
        }
    }

    assert!(check_no_rwx().is_empty(), "RWX mapping detected!");
}

#[test]
fn tier1_div_fault_rollback_smc_bailout_and_tlb() {
    let isa = synthetic_isa();
    let mut cache = test_cache(true); // exercise StrictSeal too!
    let mut stats = JitStats::default();
    let mut regs = vec![0u8; 256];
    let mut uniq = vec![0u8; 256];
    let mut mem = MockMem {
        data: vec![0u8; 8192],
        base: 0x10000,
        fault_addr: Some(0x10008),
        smc_addr: Some(0x10010),
        load_calls: 0,
        store_calls: 0,
    };

    // Div by 0 and INT_MIN / -1 bail out without modifying R1 (pre-written undo slot).
    let div_blk = make_block(vec![make_inst(
        0x5000,
        4,
        vec![
            p_op(
                PcodeOp::IntAdd,
                Some(r_vn(24, 8)),
                vec![r_vn(24, 8), c_vn(1, 8)],
            ),
            p_op(
                PcodeOp::IntSDiv,
                Some(r_vn(16, 8)),
                vec![r_vn(0, 8), r_vn(8, 8)],
            ),
        ],
    )]);
    let div_key = install_t1(&mut cache, &div_blk, &isa, &mut stats);
    regs[0..8].copy_from_slice(&100u64.to_le_bytes());
    regs[8..16].copy_from_slice(&0u64.to_le_bytes());
    regs[24..32].copy_from_slice(&77u64.to_le_bytes());
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, div_key, &mut env, 5);
    assert_eq!((r, npc, insns), (JitExitReason::BailoutToInterp, 0x5000, 0));
    assert_eq!(u64::from_le_bytes(regs[24..32].try_into().expect("8")), 77);

    // INT_MIN / -1
    regs[0..8].copy_from_slice(&i64::MIN.to_le_bytes());
    regs[8..16].copy_from_slice(&(-1i64).to_le_bytes());
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, div_key, &mut env, 5);
    assert_eq!((r, npc, insns), (JitExitReason::BailoutToInterp, 0x5000, 0));
    assert_eq!(u64::from_le_bytes(regs[24..32].try_into().expect("8")), 77);

    // Push-like store fault rolls back R1 (SP).
    let push_blk = make_block(vec![make_inst(
        0x5100,
        1,
        vec![
            p_op(
                PcodeOp::IntSub,
                Some(r_vn(8, 8)),
                vec![r_vn(8, 8), c_vn(8, 8)],
            ),
            PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![c_vn(1, 4), r_vn(8, 8), r_vn(0, 8)],
                target_space: Some(RAM_SP),
                user_op: None,
            },
        ],
    )]);
    let push_key = install_t1(&mut cache, &push_blk, &isa, &mut stats);
    regs[8..16].copy_from_slice(&0x10010u64.to_le_bytes()); // SP - 8 = 0x10008 (fault_addr!)
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, push_key, &mut env, 5);
    assert_eq!((r, npc, insns), (JitExitReason::Fault, 0x5100, 0));
    assert_eq!(
        u64::from_le_bytes(regs[8..16].try_into().expect("8")),
        0x10010
    );

    // SMC store finishes instruction and exits with Smc.
    regs[0..8].copy_from_slice(&0xCAFE_BABEu64.to_le_bytes());
    regs[8..16].copy_from_slice(&0x10018u64.to_le_bytes()); // SP - 8 = 0x10010 (smc_addr!)
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, push_key, &mut env, 5);
    assert_eq!((r, npc, insns), (JitExitReason::Smc, 0x5101, 1));
    assert_eq!(
        u64::from_le_bytes(regs[8..16].try_into().expect("8")),
        0x10010
    );

    // Inline TLB fast load/store hit bypasses helpers completely.
    let mem_base = mem.data.as_ptr().addr();
    let tlb_entry = NativeTlbEntry {
        tag: 0x10000,
        addend: mem_base.wrapping_sub(0x10000),
    };
    let mut tlb_r = vec![NativeTlbEntry::INVALID; 16];
    let mut tlb_w = vec![NativeTlbEntry::INVALID; 16];
    tlb_r[(0x10000 >> 12) & 15] = tlb_entry;
    tlb_w[(0x10000 >> 12) & 15] = tlb_entry;
    mem.data[0..8].copy_from_slice(&0x1234_5678_9ABC_DEF0u64.to_le_bytes());
    let ld_st = make_block(vec![make_inst(
        0x5200,
        4,
        vec![
            PcodeInst {
                op: PcodeOp::Load,
                output: Some(r_vn(0, 8)),
                inputs: vec![c_vn(1, 4), c_vn(0x10000, 8)],
                target_space: Some(RAM_SP),
                user_op: None,
            },
            PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![c_vn(1, 4), c_vn(0x10020, 8), r_vn(0, 8)],
                target_space: Some(RAM_SP),
                user_op: None,
            },
        ],
    )]);
    let ld_key = install_t1(&mut cache, &ld_st, &isa, &mut stats);
    let lc0 = mem.load_calls;
    let sc0 = mem.store_calls;
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &tlb_r,
        tlb_w: &tlb_w,
    };
    let (r, _, insns) = run_key(&cache, ld_key, &mut env, 5);
    assert_eq!((r, insns), (JitExitReason::NextBlock, 1));
    assert_eq!(
        (mem.load_calls, mem.store_calls),
        (lc0, sc0),
        "TLB hit must bypass helpers"
    );
    assert_eq!(
        u64::from_le_bytes(mem.data[0x20..0x28].try_into().expect("8")),
        0x1234_5678_9ABC_DEF0
    );

    // Trailing CallOther bails out cleanly after executing first instruction.
    let co_blk = make_block(vec![
        make_inst(
            0x5300,
            2,
            vec![p_op(PcodeOp::Copy, Some(r_vn(0, 8)), vec![c_vn(99, 8)])],
        ),
        make_inst(
            0x5302,
            2,
            vec![PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![c_vn(0, 4)],
                target_space: None,
                user_op: Some(UserOpId(0)),
            }],
        ),
    ]);
    let co_key = install_t1(&mut cache, &co_blk, &isa, &mut stats);
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, co_key, &mut env, 5);
    assert_eq!((r, npc, insns), (JitExitReason::BailoutToInterp, 0x5302, 1));
    assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 99);

    assert!(check_no_rwx().is_empty());
}

#[test]
fn tier1_chaining_breakpoints_cpt64_pcmap_smc_and_flush() {
    let isa = synthetic_isa();
    let mut cache = test_cache(false);
    let mut stats = JitStats::default();
    let mut regs = vec![0u8; 128];
    let mut uniq = vec![0u8; 128];
    let mut mem = MockMem {
        data: vec![0u8; 4096],
        base: 0x10000,
        fault_addr: None,
        smc_addr: None,
        load_calls: 0,
        store_calls: 0,
    };

    // Infinite self-loop incrementing R0: terminates cleanly at BudgetExhausted!
    let loop_blk = make_block(vec![
        make_inst(
            0x6000,
            4,
            vec![p_op(
                PcodeOp::IntAdd,
                Some(r_vn(0, 8)),
                vec![r_vn(0, 8), c_vn(1, 8)],
            )],
        ),
        make_inst(
            0x6004,
            4,
            vec![p_op(PcodeOp::Branch, None, vec![ram_vn(0x6000)])],
        ),
    ]);
    let loop_key = install_t1(&mut cache, &loop_blk, &isa, &mut stats);
    let old_handle = cache.get(&loop_key).expect("blk").cpt_handle;
    let rx_addr = cache.get(&loop_key).expect("blk").rx_addr();

    // HostPcMap lookup.
    let trap = cache.lookup_host_pc(rx_addr).expect("trap site");
    assert_eq!(trap.guest_pc, 0x6000);

    // Link self-loop and run: chained targets execute 50 iterations in ONE call; single-VA targets
    // without live patching execute one unchained iteration cleanly and return `NextBlock`.
    cache.link_outgoing(loop_key, &mut stats);
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, loop_key, &mut env, 100);
    if JitCodeCache::supports_live_patching() {
        assert_eq!(stats.chain_links, 1);
        assert_eq!(
            (r, npc, insns),
            (JitExitReason::BudgetExhausted, 0x6000, 100)
        );
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 50);

        // Live breakpoint hook site toggles without recompiling!
        BP_HITS.store(0, Ordering::Relaxed);
        assert_eq!(cache.enable_breakpoint(0x6000, &mut stats).expect("arm"), 1);
        let mut env = RunEnv {
            regs: &mut regs,
            uniq: &mut uniq,
            mem: &mut mem,
            tlb_r: &[],
            tlb_w: &[],
        };
        let (r, npc, insns) = run_key(&cache, loop_key, &mut env, 100);
        assert_eq!((r, npc, insns), (JitExitReason::Breakpoint, 0x6000, 0));
        assert_eq!(BP_HITS.load(Ordering::Relaxed), 1);
        assert_eq!(cache.disable_breakpoint(0x6000).expect("disarm"), 1);
        let mut env = RunEnv {
            regs: &mut regs,
            uniq: &mut uniq,
            mem: &mut mem,
            tlb_r: &[],
            tlb_w: &[],
        };
        let (r, _, insns) = run_key(&cache, loop_key, &mut env, 20);
        assert_eq!((r, insns), (JitExitReason::BudgetExhausted, 20));
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 60);

        // SMC invalidation revokes CPT64 handle and removes HostPcMap entry.
        assert_eq!(
            cache.invalidate_range(0x6002, 1, &mut stats).expect("inv"),
            1
        );
    } else {
        assert_eq!(stats.chain_links, 0);
        assert_eq!((r, npc, insns), (JitExitReason::NextBlock, 0x6000, 2));
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 1);

        // Without live hook-site patching, `enable_breakpoint` invalidates the block cleanly.
        assert_eq!(cache.enable_breakpoint(0x6000, &mut stats).expect("arm"), 0);
        assert!(cache.get(&loop_key).is_none());
        assert_eq!(cache.disable_breakpoint(0x6000).expect("disarm"), 0);
    }
    assert!(
        cache
            .cpt()
            .get_code_ptr_typed(old_handle, FunctionKind::User0)
            .is_none()
    );
    assert!(cache.lookup_host_pc(rx_addr).is_none());
    if !JitCodeCache::supports_live_patching() {
        let k_smc = install_t1(&mut cache, &loop_blk, &isa, &mut stats);
        let smc_handle = cache.get(&k_smc).expect("blk").cpt_handle;
        let smc_rx = cache.get(&k_smc).expect("blk").rx_addr();
        assert_eq!(
            cache.invalidate_range(0x6002, 1, &mut stats).expect("inv"),
            1
        );
        assert!(
            cache
                .cpt()
                .get_code_ptr_typed(smc_handle, FunctionKind::User0)
                .is_none()
        );
        assert!(cache.lookup_host_pc(smc_rx).is_none());
    }

    // Trigger code_cache_flush_chained via small arena + flush_high_water_bps.
    let _k2 = install_t1(&mut cache, &loop_blk, &isa, &mut stats);
    let flushed = cache.flush_all(&mut stats).expect("flush");
    assert_eq!(flushed, 1);
    assert!(stats.flushes >= 1);
    assert!(cache.is_empty());
    assert!(check_no_rwx().is_empty());
}

#[test]
fn tier1_unary_bool_piece_intra_branch_cross_page_and_two_block_chain() {
    let isa = synthetic_isa();
    let mut cache = test_cache(false);
    let mut stats = JitStats::default();
    let mut regs = vec![0u8; 256];
    let mut uniq = vec![0u8; 256];
    let mut mem = MockMem {
        data: vec![0u8; 8192],
        base: 0x10000,
        fault_addr: None,
        smc_addr: None,
        load_calls: 0,
        store_calls: 0,
    };

    // Unary ops across 1, 2, 4, 8 B.
    let un_ops = [
        PcodeOp::Int2Comp,
        PcodeOp::IntNegate,
        PcodeOp::BoolNegate,
        PcodeOp::PopCount,
        PcodeOp::LzCount,
    ];
    let mut pc = 0x7000u64;
    for &sz in &[1u32, 2, 4, 8] {
        for &op in &un_ops {
            let dsz = if op == PcodeOp::BoolNegate { 1 } else { sz };
            let blk = make_block(vec![make_inst(
                pc,
                4,
                vec![p_op(op, Some(r_vn(16, dsz)), vec![r_vn(0, sz)])],
            )]);
            let key = install_t1(&mut cache, &blk, &isa, &mut stats);
            for &a in &[0u64, 1, 0x7F, 0x80, 0x55AA_1234, u64::MAX] {
                regs[0..8].copy_from_slice(&a.to_le_bytes());
                let mut env = RunEnv {
                    regs: &mut regs,
                    uniq: &mut uniq,
                    mem: &mut mem,
                    tlb_r: &[],
                    tlb_w: &[],
                };
                let (r, _, _) = run_key(&cache, key, &mut env, 5);
                assert_eq!(r, JitExitReason::NextBlock);
                let mut gb = [0u8; 8];
                gb[..dsz as usize].copy_from_slice(&regs[16..16 + dsz as usize]);
                let got = u64::from_le_bytes(gb);
                let want = eval_const_alu(op, dsz as u8, a, sz as u8, None).expect("oracle");
                assert_eq!(got, want, "op={op:?} sz={sz} a={a:#x}");
            }
            pc += 8;
        }
    }

    // BoolAnd/Or/Xor + SubPiece + Piece + IntSExt + IntZExt + forward intra-op CBranch (cmov).
    let cmov_blk = make_block(vec![make_inst(
        0x7800,
        4,
        vec![
            // If R0 == 0, skip copy (delta +2 -> op 3 = end of inst).
            p_op(
                PcodeOp::IntEqual,
                Some(u_vn(0, 1)),
                vec![r_vn(0, 8), c_vn(0, 8)],
            ),
            p_op(PcodeOp::CBranch, None, vec![c_vn(2, 4), u_vn(0, 1)]),
            p_op(PcodeOp::Copy, Some(r_vn(16, 8)), vec![r_vn(8, 8)]),
        ],
    )]);
    let cmov_key = install_t1(&mut cache, &cmov_blk, &isa, &mut stats);
    regs[0..8].copy_from_slice(&0u64.to_le_bytes());
    regs[8..16].copy_from_slice(&42u64.to_le_bytes());
    regs[16..24].copy_from_slice(&7u64.to_le_bytes());
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    assert_eq!(
        run_key(&cache, cmov_key, &mut env, 5).0,
        JitExitReason::NextBlock
    );
    assert_eq!(u64::from_le_bytes(regs[16..24].try_into().expect("8")), 7);
    regs[0..8].copy_from_slice(&1u64.to_le_bytes());
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    assert_eq!(
        run_key(&cache, cmov_key, &mut env, 5).0,
        JitExitReason::NextBlock
    );
    assert_eq!(u64::from_le_bytes(regs[16..24].try_into().expect("8")), 42);

    // Cross-page 8-byte load (0x10FFC..0x11004) MUST take slow path even when TLB entry is valid!
    mem.data[0xFFC..0x1004].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let tlb_r = vec![NativeTlbEntry {
        tag: 0x10000,
        addend: mem.data.as_ptr().addr().wrapping_sub(0x10000),
    }];
    let xpage = make_block(vec![make_inst(
        0x7900,
        4,
        vec![PcodeInst {
            op: PcodeOp::Load,
            output: Some(r_vn(0, 8)),
            inputs: vec![c_vn(1, 4), c_vn(0x10FFC, 8)],
            target_space: Some(RAM_SP),
            user_op: None,
        }],
    )]);
    let xp_key = install_t1(&mut cache, &xpage, &isa, &mut stats);
    let lc0 = mem.load_calls;
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &tlb_r,
        tlb_w: &[],
    };
    assert_eq!(
        run_key(&cache, xp_key, &mut env, 5).0,
        JitExitReason::NextBlock
    );
    assert_eq!(
        mem.load_calls,
        lc0 + 1,
        "cross-page load must invoke slow path"
    );
    assert_eq!(
        u64::from_le_bytes(regs[0..8].try_into().expect("8")),
        0x1122_3344_5566_7788
    );

    // 2-block direct chain: A (0x8000, R0 += 3, branch 0x8010) -> B (0x8010, R0 *= 2, branch 0x8000).
    let blk_a = make_block(vec![make_inst(
        0x8000,
        4,
        vec![
            p_op(
                PcodeOp::IntAdd,
                Some(r_vn(0, 8)),
                vec![r_vn(0, 8), c_vn(3, 8)],
            ),
            p_op(PcodeOp::Branch, None, vec![ram_vn(0x8010)]),
        ],
    )]);
    let blk_b = make_block(vec![make_inst(
        0x8010,
        4,
        vec![
            p_op(
                PcodeOp::IntMult,
                Some(r_vn(0, 8)),
                vec![r_vn(0, 8), c_vn(2, 8)],
            ),
            p_op(PcodeOp::Branch, None, vec![ram_vn(0x8000)]),
        ],
    )]);
    let ka = install_t1(&mut cache, &blk_a, &isa, &mut stats);
    let kb = install_t1(&mut cache, &blk_b, &isa, &mut stats);
    cache.link_outgoing(ka, &mut stats);
    cache.link_outgoing(kb, &mut stats);
    regs[0..8].copy_from_slice(&1u64.to_le_bytes());
    // 4 insns: A(1->4), B(4->8), A(8->11), B(11->22).
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, ka, &mut env, 4);
    if JitCodeCache::supports_live_patching() {
        assert_eq!((r, npc, insns), (JitExitReason::BudgetExhausted, 0x8000, 4));
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 22);
    } else {
        assert_eq!((r, npc, insns), (JitExitReason::NextBlock, 0x8010, 1));
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 4);
        let mut env_b = RunEnv {
            regs: &mut regs,
            uniq: &mut uniq,
            mem: &mut mem,
            tlb_r: &[],
            tlb_w: &[],
        };
        assert_eq!(
            run_key(&cache, kb, &mut env_b, 3),
            (JitExitReason::NextBlock, 0x8000, 1)
        );
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 8);
    }

    // Replacement of B (simulating T1->T2 promotion): R0 += 10 instead of *= 2.
    let blk_b2 = make_block(vec![make_inst(
        0x8010,
        4,
        vec![
            p_op(
                PcodeOp::IntAdd,
                Some(r_vn(0, 8)),
                vec![r_vn(0, 8), c_vn(10, 8)],
            ),
            p_op(PcodeOp::Branch, None, vec![ram_vn(0x8000)]),
        ],
    )]);
    let art_b2 = compile_tier1_x86(&blk_b2, &isa).expect("b2");
    let (slot_b2, res_b2) = cache
        .alloc_slot(
            art_b2.code.len(),
            ExecTier::Tier2,
            SlabPoolClass::Hot,
            &mut stats,
            |dst, rx| finalize_tier1_relocs(dst, rx, &art_b2),
        )
        .expect("alloc b2");
    let promoted = cache
        .insert_block(
            InsertBlockSpec {
                key: kb,
                tier: ExecTier::Tier2,
                byte_len: 4,
                insn_count: 1,
                pcode_ops: art_b2.opt.opt_op_count,
                min_regs_bytes: art_b2.opt.min_regs_bytes,
                min_unique_bytes: art_b2.opt.min_unique_bytes,
                slot: slot_b2,
                trap_sites: art_b2.trap_sites,
                hook_site: Some(art_b2.hook_site),
                chain_exits: res_b2
                    .into_iter()
                    .map(|e| ChainExit {
                        target_pc: e.target_pc,
                        patch_offset: e.patch_offset,
                        kind: e.kind,
                        fallback_offset: e.fallback_offset,
                        linked_target: None,
                    })
                    .collect(),
                extra_ranges: Vec::new(),
            },
            &mut stats,
        )
        .expect("promote");
    assert!(promoted);
    assert_eq!(stats.promotions, 1);
    // A's chained jump MUST now land in B2 directly (without re-linking A)!
    regs[0..8].copy_from_slice(&1u64.to_le_bytes());
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, ka, &mut env, 2);
    if JitCodeCache::supports_live_patching() {
        assert_eq!((r, npc, insns), (JitExitReason::BudgetExhausted, 0x8000, 2));
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 14);
    } else {
        assert_eq!((r, npc, insns), (JitExitReason::NextBlock, 0x8010, 1));
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 4);
        let mut env_b2 = RunEnv {
            regs: &mut regs,
            uniq: &mut uniq,
            mem: &mut mem,
            tlb_r: &[],
            tlb_w: &[],
        };
        assert_eq!(
            run_key(&cache, kb, &mut env_b2, 1),
            (JitExitReason::BudgetExhausted, 0x8000, 1)
        );
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("8")), 14);
    }
}

#[test]
fn small_arena_triggers_automatic_chained_flush() {
    let isa = synthetic_isa();
    // Reserve 512 KiB window with 64 KiB slabs (stride 128 KiB -> 4 slabs total).
    let cfg = JitConfig {
        arena_bytes: 512 * 1024,
        slab_bytes: 64 * 1024,
        enable_chaining: true,
        enable_host_pc_map: true,
        ..JitConfig::default()
    };
    let mut cache = JitCodeCache::new(&cfg, None).expect("small cache");
    let mut stats = JitStats::default();
    // Insert enough compact Tier-1 blocks to cross the 512 KiB arena's 90% high-water mark.
    for i in 0u64..2_400 {
        let pc = 0x10000 + i * 8;
        let blk = make_block(vec![make_inst(
            pc,
            4,
            vec![
                p_op(
                    PcodeOp::IntAdd,
                    Some(r_vn(0, 8)),
                    vec![r_vn(0, 8), c_vn(i, 8)],
                ),
                p_op(
                    PcodeOp::IntXor,
                    Some(r_vn(8, 8)),
                    vec![r_vn(0, 8), c_vn(0x55, 8)],
                ),
            ],
        )]);
        let _k = install_t1(&mut cache, &blk, &isa, &mut stats);
    }
    assert!(
        stats.flushes >= 1,
        "expected automatic flush on small arena"
    );
    assert!(check_no_rwx().is_empty());
}

#[test]
fn tier1_bool_ext_piece_subpiece_branch_ind_and_space_ops() {
    let isa = synthetic_isa();
    let mut cache = test_cache(false);
    let mut stats = JitStats::default();
    let mut regs = vec![0u8; 256];
    let mut uniq = vec![0u8; 256];
    let mut mem = MockMem {
        data: vec![0u8; 4096],
        base: 0x10000,
        fault_addr: None,
        smc_addr: None,
        load_calls: 0,
        store_calls: 0,
    };
    let i0 = make_inst(
        0x9000,
        4,
        vec![
            p_op(PcodeOp::IntSExt, Some(r_vn(16, 8)), vec![r_vn(0, 1)]),
            p_op(PcodeOp::IntZExt, Some(r_vn(24, 8)), vec![r_vn(0, 1)]),
            p_op(
                PcodeOp::SubPiece,
                Some(r_vn(32, 2)),
                vec![r_vn(8, 8), c_vn(2, 4)],
            ),
            p_op(
                PcodeOp::Piece,
                Some(r_vn(40, 4)),
                vec![r_vn(32, 2), r_vn(0, 2)],
            ),
            p_op(
                PcodeOp::BoolAnd,
                Some(r_vn(64, 1)),
                vec![r_vn(0, 1), c_vn(5, 1)],
            ),
            p_op(
                PcodeOp::BoolOr,
                Some(r_vn(65, 1)),
                vec![c_vn(0, 1), r_vn(0, 1)],
            ),
            p_op(
                PcodeOp::BoolXor,
                Some(r_vn(66, 1)),
                vec![c_vn(2, 1), r_vn(0, 1)],
            ),
            PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![c_vn(4, 4), c_vn(0x10040, 8), r_vn(40, 4)],
                target_space: Some(CSR_SP),
                user_op: None,
            },
        ],
    );
    let i1 = make_inst(
        0x9004,
        4,
        vec![
            PcodeInst {
                op: PcodeOp::Load,
                output: Some(r_vn(48, 4)),
                inputs: vec![c_vn(4, 4), c_vn(0x10040, 8)],
                target_space: Some(CSR_SP),
                user_op: None,
            },
            p_op(PcodeOp::BranchInd, None, vec![c_vn(0xBEEF, 8)]),
        ],
    );
    let key = install_t1(&mut cache, &make_block(vec![i0, i1]), &isa, &mut stats);
    regs[0..2].copy_from_slice(&0x0080u16.to_le_bytes());
    regs[8..16].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let mut env = RunEnv {
        regs: &mut regs,
        uniq: &mut uniq,
        mem: &mut mem,
        tlb_r: &[],
        tlb_w: &[],
    };
    let (r, npc, insns) = run_key(&cache, key, &mut env, 5);
    assert_eq!((r, npc, insns), (JitExitReason::NextBlock, 0xBEEF, 2));
    assert_eq!(
        i64::from_le_bytes(regs[16..24].try_into().expect("8")),
        -128
    );
    assert_eq!(
        u64::from_le_bytes(regs[24..32].try_into().expect("8")),
        0x80
    );
    assert_eq!(
        u16::from_le_bytes(regs[32..34].try_into().expect("2")),
        0x5566
    );
    assert_eq!(
        u32::from_le_bytes(regs[40..44].try_into().expect("4")),
        0x5566_0080
    );
    assert_eq!(
        u32::from_le_bytes(regs[48..52].try_into().expect("4")),
        0x5566_0080
    );
    assert_eq!(&regs[64..67], &[1, 1, 0]);
}
