//! Offline unit and adversarial integration tests for `gndli-lift`.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::{
    CONST, MockDecoder, RAM, addr, db_with_code, mem_with_code, op, op_callother, prov, push_u16,
    vn_const, vn_ram, vn_reg,
};
use gndli_core::{
    AddrRange, ArchId, BlockId, CallFixupRef, ContextPaint, FuncId, Function, IndirectEdge, Symbol,
    SymbolId, SymbolKind,
};
use gndli_lift::{
    BasicBlock, CRATE_NAME, CfgEdge, CfgEdgeKind, DIRECT_DEPS, LAYER, LiftCache, LiftConfig,
    LiftDiagnosticKind, LiftError, LiftedFunction, LiftedInst, Lifter, LruLiftCache, NullLiftCache,
    apply_callotherfixups, compute_function_sig, crate_version, lift_program_functions,
};
use gndli_loader::{FidEntry, FidIndex, FidMatchKind, MaskRule};
use gndli_sleigh::{
    CallFixup, CallOtherFixup, CompileConfig, CompiledIsa, ContextState, DecodedInst, Decoder,
    ExecutionFidelity, OverlayEntry, PcodeOp, SystemOverlaySpec,
};

#[test]
fn crate_metadata_preserved() {
    assert_eq!(CRATE_NAME, "gndli-lift");
    assert_eq!(LAYER, 1);
    assert_eq!(DIRECT_DEPS, &["gndli-core", "gndli-loader", "gndli-sleigh"]);
    assert!(!crate_version().is_empty());
}

#[test]
fn smc_cache_invalidation_all_modes() {
    let dec = Arc::new(MockDecoder::new(ArchId::X86_64, 0x11));
    let cache = Arc::new(LruLiftCache::new(64));
    let lifter = Lifter::from_arcs(Arc::clone(&dec), Arc::clone(&cache));

    let mut code = vec![0x0fu8; 15];
    code[14] = 0xaa;
    let mut mem = mem_with_code(0x1000, &code);

    // Cold lift of 15-byte instruction.
    let i1 = lifter
        .lift_insn(&mem, addr(0x1000), ContextState::ZERO)
        .expect("cold");
    assert_eq!(i1.decoded.len, 15);
    assert_eq!(dec.calls(), 1);
    assert_eq!(cache.stats().cache_hits, 0);
    assert_eq!(cache.stats().cache_misses, 1);

    // Warm hit.
    let i2 = lifter
        .lift_insn(&mem, addr(0x1000), ContextState::ZERO)
        .expect("warm");
    assert_eq!(i1, i2);
    assert_eq!(dec.calls(), 1);
    assert_eq!(cache.stats().cache_hits, 1);

    // Modify 15th byte -> automatic SMC miss & re-decode!
    mem.patch_bytes(addr(0x100e), &[0xbb]).expect("patch 15th");
    let i3 = lifter
        .lift_insn(&mem, addr(0x1000), ContextState::ZERO)
        .expect("redecode 15th");
    assert_eq!(i3.decoded.ops[0].inputs[0].offset, 0xbb);
    assert_ne!(i3.key.bytes_hash, i1.key.bytes_hash);
    assert_eq!(dec.calls(), 2);

    // Shrink instruction length: 4-byte MOV32 -> 1-byte RET.
    mem.patch_bytes(addr(0x1000), &[0x03, 1, 2, 3])
        .expect("patch 4B");
    let s4 = lifter
        .lift_insn(&mem, addr(0x1000), ContextState::ZERO)
        .expect("4B");
    assert_eq!(s4.decoded.len, 4);
    mem.patch_bytes(addr(0x1000), &[0x01]).expect("shrink 1B");
    let s1 = lifter
        .lift_insn(&mem, addr(0x1000), ContextState::ZERO)
        .expect("1B");
    assert_eq!(s1.decoded.len, 1);
    assert_eq!(s1.decoded.mnemonic, "RET");

    // Grow instruction length: 1-byte RET -> 4-byte MOV32.
    mem.patch_bytes(addr(0x1000), &[0x03, 4, 5, 6])
        .expect("grow 4B");
    let g4 = lifter
        .lift_insn(&mem, addr(0x1000), ContextState::ZERO)
        .expect("grow");
    assert_eq!(g4.decoded.len, 4);
    assert_eq!(g4.decoded.mnemonic, "MOV32");

    // Patching byte 3 (not byte 0) of a 4-byte instruction also triggers SMC miss.
    let before_calls = dec.calls();
    mem.patch_bytes(addr(0x1003), &[0x09]).expect("patch b3");
    let g4b = lifter
        .lift_insn(&mem, addr(0x1000), ContextState::ZERO)
        .expect("b3");
    assert_eq!(dec.calls(), before_calls + 1);
    assert_ne!(g4b.key.bytes_hash, g4.key.bytes_hash);

    // Spec digest upgrade invalidates automatically.
    let dec_v2 = Arc::new(MockDecoder::new(ArchId::X86_64, 0x22));
    let lifter_v2 = Lifter::from_arcs(Arc::clone(&dec_v2), Arc::clone(&cache));
    let v2 = lifter_v2
        .lift_insn(&mem, addr(0x1000), ContextState::ZERO)
        .expect("v2");
    assert_eq!(dec_v2.calls(), 1);
    assert_eq!(v2.key.spec_digest, [0x22; 32]);

    // `invalidate_range` removes an instruction straddling `range.start`.
    cache.invalidate_range(AddrRange::new(RAM, 0x1002, 0x1003).expect("range"));
    assert_eq!(cache.len(), 0);
}

#[test]
fn lru_eviction_and_null_cache_determinism() {
    let mem = mem_with_code(0x2000, &[0x00, 0x00, 0x00, 0x00]);
    let run = || {
        let dec = MockDecoder::new(ArchId::X86_64, 0x01);
        let cache = LruLiftCache::new(2);
        let lifter = Lifter::new(dec, cache);
        for off in [0x2000u64, 0x2001] {
            let _inst = lifter
                .lift_insn(&mem, addr(off), ContextState::ZERO)
                .expect("lift");
        }
        // Touch 0x2000 so 0x2001 becomes LRU.
        let _hit = lifter
            .lift_insn(&mem, addr(0x2000), ContextState::ZERO)
            .expect("touch");
        // Insert 0x2002 -> evicts 0x2001.
        let _inst = lifter
            .lift_insn(&mem, addr(0x2002), ContextState::ZERO)
            .expect("evict");
        // Verify deterministically that 0x2000 and 0x2002 are retained while 0x2001 was evicted.
        let mut retained = Vec::new();
        for off in [0x2000u64, 0x2001, 0x2002] {
            let hit = lifter.cache().get_verified(
                lifter.decoder().spec_digest(),
                addr(off),
                ContextState::ZERO,
                &mut |peek_addr, peek_len| {
                    let bytes = mem.read_available(peek_addr, peek_len);
                    (bytes.len() == peek_len).then_some(bytes)
                },
            );
            if hit.is_some() {
                retained.push(off);
            }
        }
        retained
    };
    let r1 = run();
    let r2 = run();
    assert_eq!(r1, vec![0x2000, 0x2002]);
    assert_eq!(r1, r2);

    // Zero-capacity cache & NullLiftCache never store entries.
    let zero = LruLiftCache::new(0);
    let null = NullLiftCache::new();
    let lz = Lifter::new(MockDecoder::new(ArchId::X86_64, 1), zero);
    let ln = Lifter::new(MockDecoder::new(ArchId::X86_64, 1), null);
    for _ in 0..2 {
        let _a = lz
            .lift_insn(&mem, addr(0x2000), ContextState::ZERO)
            .expect("z");
        let _b = ln
            .lift_insn(&mem, addr(0x2000), ContextState::ZERO)
            .expect("n");
    }
    assert_eq!(lz.cache_stats().cache_hits, 0);
    assert_eq!(lz.cache_stats().cache_misses, 2);
    assert_eq!(ln.cache_stats().cache_hits, 0);
    assert_eq!(ln.cache_stats().cache_misses, 2);
    assert_eq!(ln.cache_stats().decoded_insns, 2);
}

#[test]
fn mid_block_splitting_multiple_times_and_self_loop() {
    // 0x1000: JCC 0x1006  (len 3) -> splits later
    // 0x1003: JCC 0x1007  (len 3) -> splits again
    // 0x1006: NOP         (len 1)
    // 0x1007: NOP         (len 1)
    // 0x1008: RET         (len 1)
    // Actually decode linear block first, then branch back into 0x1002 and 0x1001!
    // 0x1000: NOP (1)
    // 0x1001: NOP (1)
    // 0x1002: NOP (1)
    // 0x1003: JCC 0x1001 (3) -> taken splits at 0x1001, fallthrough 0x1006
    // 0x1006: JCC 0x1002 (3) -> taken splits at 0x1002, fallthrough 0x1009
    // 0x1009: RET (1)
    let mut code = vec![0x00, 0x00, 0x00, 0x05];
    push_u16(&mut code, 0x1001);
    code.push(0x05);
    push_u16(&mut code, 0x1002);
    code.push(0x01);

    let db = db_with_code(ArchId::X86_64, 0x1000, &code);
    let view = db.view();
    let lifter = Lifter::new(MockDecoder::new(ArchId::X86_64, 1), LruLiftCache::new(64));
    let func = lifter
        .lift_function(&view, addr(0x1000), None)
        .expect("lift");
    func.validate().expect("valid cfg");
    func.validate_with_isa(lifter.decoder().isa_info())
        .expect("valid with isa");

    let starts: Vec<u64> = func.blocks.keys().map(|(a, _)| a.offset).collect();
    assert_eq!(starts, vec![0x1000, 0x1001, 0x1002, 0x1006, 0x1009]);

    let b0 = &func.blocks[&(addr(0x1000), ContextState::ZERO)];
    assert_eq!(b0.edges.len(), 1);
    assert_eq!(b0.edges[0].kind, CfgEdgeKind::Fallthrough);
    assert_eq!(b0.edges[0].target, Some(addr(0x1001)));

    let b1 = &func.blocks[&(addr(0x1001), ContextState::ZERO)];
    assert_eq!(b1.edges.len(), 1);
    assert_eq!(b1.edges[0].kind, CfgEdgeKind::Fallthrough);
    assert_eq!(b1.edges[0].target, Some(addr(0x1002)));
}

#[test]
fn overlapping_instruction_and_dual_context_arm_thumb() {
    // 0x1000: JCC 0x1004 (len 3) -> jumps into immediate byte of MOV at 0x1003!
    // 0x1003: MOV 0x01   (len 2; byte at 0x1004 is 0x01 = RET!)
    // 0x1005: RET        (len 1)
    let mut code = vec![0x05];
    push_u16(&mut code, 0x1004);
    code.extend_from_slice(&[0x02, 0x01, 0x01]);

    let db = db_with_code(ArchId::X86_64, 0x1000, &code);
    let view = db.view();
    let lifter = Lifter::new(MockDecoder::new(ArchId::X86_64, 2), LruLiftCache::new(64));
    let func = lifter
        .lift_function(&view, addr(0x1000), None)
        .expect("lift overlap");
    func.validate().expect("overlap valid");
    assert!(
        func.diagnostics
            .iter()
            .any(|d| d.kind == LiftDiagnosticKind::OverlappingInstruction)
    );
    let b_outer = &func.blocks[&(addr(0x1003), ContextState::ZERO)];
    assert_eq!(b_outer.insts[0].decoded.mnemonic, "MOV");
    let b_inner = &func.blocks[&(addr(0x1004), ContextState::ZERO)];
    assert_eq!(b_inner.insts[0].decoded.mnemonic, "RET");

    // Dual-context ARM (TMode=0) vs Thumb (TMode=1) at the exact same address 0x2000:
    // 0x2000: 0x00, 0x00, 0x01, 0x01
    // 0x2004: BLX_THUMB 0x2000 (len 3) -> calls 0x2000 with TMode=1
    // 0x2007: CALL 0x2000      (len 3) -> calls 0x2000 with TMode=0
    // 0x200a: JMP 0x2001       (len 3) -> odd target LSB=1 -> normalizes to 0x2000 TMode=1!
    let mut arm_code = vec![0x00, 0x00, 0x01, 0x01, 0x12];
    push_u16(&mut arm_code, 0x2000);
    arm_code.push(0x06);
    push_u16(&mut arm_code, 0x2000);
    arm_code.push(0x04);
    push_u16(&mut arm_code, 0x2001);

    let db_arm = db_with_code(ArchId::Arm, 0x2000, &arm_code);
    let view_arm = db_arm.view();
    let cfg = LiftConfig {
        follow_calls: true,
        ..LiftConfig::default()
    };
    let lifter_arm =
        Lifter::new(MockDecoder::new(ArchId::Arm, 3), LruLiftCache::new(64)).with_config(cfg);
    let arm_func = lifter_arm
        .lift_function(&view_arm, addr(0x2004), Some(ContextState::ZERO))
        .expect("lift arm");
    arm_func.validate().expect("arm valid");

    let thumb_ctx = ContextState::from_words([1, 0, 0, 0]);
    assert!(
        arm_func
            .blocks
            .contains_key(&(addr(0x2000), ContextState::ZERO))
    );
    assert!(arm_func.blocks.contains_key(&(addr(0x2000), thumb_ctx)));
    assert_eq!(
        arm_func.blocks[&(addr(0x2000), ContextState::ZERO)].insts[0]
            .decoded
            .mnemonic,
        "NOP"
    );
    assert_eq!(
        arm_func.blocks[&(addr(0x2000), thumb_ctx)].insts[0]
            .decoded
            .mnemonic,
        "THUMB_NOP"
    );

    // Check `ContextConflict` when paint says ARM ($a) but `BLX_THUMB` commits TMode=1.
    let mut db_conflict = db_with_code(ArchId::Arm, 0x2000, &arm_code);
    let mut tx = db_conflict.begin();
    tx.put_context_paint(ContextPaint {
        range: AddrRange::new(RAM, 0x2000, 0x2004).expect("r"),
        mask: [1, 0, 0, 0],
        value: [0, 0, 0, 0],
        provenance: prov(),
    })
    .expect("paint");
    let _rev = tx.commit().expect("commit");
    let v_conf = db_conflict.view();
    let conf_func = lifter_arm
        .lift_function(&v_conf, addr(0x2004), Some(ContextState::ZERO))
        .expect("conflict lift");
    assert!(
        conf_func
            .diagnostics
            .iter()
            .any(|d| d.kind == LiftDiagnosticKind::ContextConflict)
    );
}

#[test]
fn intra_insn_cbranch_and_predicated_flow() {
    // 0x1000: REP_MOVSB (1) - must NOT split
    // 0x1001: CMOV (1)      - must NOT split
    // 0x1002: JNEVER 0x10ff (3) - const 0 cond, must NOT split
    // 0x1005: IT_START (1)  - sets next_context condit=1
    // 0x1006: NOP (1)       - decoded under condit=1
    // 0x1007: JMP_PRED 0x100b (3) - intra-insn CBranch skipping Branch -> CondTrue + CondFalse
    // 0x100a: SPIN (1)      - Branch(const 0) -> self-branch terminator
    // 0x100b: JALWAYS 0x100e (3) - const 1 cond -> unconditional Branch (no CondFalse)
    // 0x100e: RET (1)
    let mut code = vec![0x09, 0x0a, 0x0c];
    push_u16(&mut code, 0x10ff);
    code.extend_from_slice(&[0x13, 0x00, 0x0b]);
    push_u16(&mut code, 0x100b);
    code.push(0x0e);
    code.push(0x0d);
    push_u16(&mut code, 0x100e);
    code.push(0x01);

    let db = db_with_code(ArchId::X86_64, 0x1000, &code);
    let view = db.view();
    let lifter = Lifter::new(MockDecoder::new(ArchId::X86_64, 4), NullLiftCache::new());
    let func = lifter
        .lift_function(&view, addr(0x1000), None)
        .expect("lift");
    func.validate().expect("valid");

    // REP_MOVSB and CMOV stay in the same block; JNEVER (const 0 cond) closes the block with a
    // single Fallthrough edge without emitting a dead CondTrue to 0x10ff.
    let entry = &func.blocks[&(addr(0x1000), ContextState::ZERO)];
    assert_eq!(entry.insts.len(), 3);
    assert_eq!(entry.insts[0].decoded.mnemonic, "REP_MOVSB");
    assert_eq!(entry.insts[1].decoded.mnemonic, "CMOV");
    assert_eq!(entry.insts[2].decoded.mnemonic, "JNEVER");
    assert_eq!(entry.edges.len(), 1);
    assert_eq!(entry.edges[0].kind, CfgEdgeKind::Fallthrough);
    assert_eq!(entry.edges[0].target, Some(addr(0x1005)));

    let it_block = &func.blocks[&(addr(0x1005), ContextState::ZERO)];
    assert_eq!(it_block.insts.len(), 3);
    assert_eq!(it_block.insts[1].key.context.words[0], 1 << 5);
    assert_eq!(it_block.insts[2].key.context.words[0], 0);
    assert_eq!(it_block.edges.len(), 2);
    assert_eq!(it_block.edges[0].kind, CfgEdgeKind::CondTrue);
    assert_eq!(it_block.edges[0].target, Some(addr(0x100b)));
    assert_eq!(it_block.edges[1].kind, CfgEdgeKind::CondFalse);
    assert_eq!(it_block.edges[1].target, Some(addr(0x100a)));

    let spin = &func.blocks[&(addr(0x100a), ContextState::ZERO)];
    assert_eq!(spin.edges.len(), 1);
    assert_eq!(spin.edges[0].kind, CfgEdgeKind::Branch);
    assert_eq!(spin.edges[0].target, Some(addr(0x100a)));

    let jalways = &func.blocks[&(addr(0x100b), ContextState::ZERO)];
    assert_eq!(jalways.edges.len(), 1);
    assert_eq!(jalways.edges[0].kind, CfgEdgeKind::Branch);
    assert_eq!(jalways.edges[0].target, Some(addr(0x100e)));
}

#[test]
fn calls_noreturn_indirect_and_callother_and_delay_slots() {
    // 0x1000: CALL 0x1020 (normal)
    // 0x1003: CALLIND
    // 0x1004: USEROP 0 (unmodeled)
    // 0x1006: USEROP 1 (stubbed)
    // 0x1008: CALL 0x1024 (noreturn) -> NO CallFallthrough!
    // 0x100b: RET (unreachable)
    let mut code = vec![0x06];
    push_u16(&mut code, 0x1020);
    code.extend_from_slice(&[0x08, 0x10, 0x00, 0x10, 0x01, 0x06]);
    push_u16(&mut code, 0x1024);
    code.push(0x01);

    let mut db = db_with_code(ArchId::X86_64, 0x1000, &code);
    let mut tx = db.begin();
    tx.put_function(Function::new(FuncId(1), addr(0x1020), "helper", prov()))
        .expect("fn1");
    tx.put_function(Function::new(FuncId(2), addr(0x1024), "abort", prov()).with_noreturn(true))
        .expect("fn2");
    let _rev = tx.commit().expect("commit");
    let view = db.view();

    let mut overlay = SystemOverlaySpec::new("test", 1);
    overlay.insert(OverlayEntry {
        id: "t.stub".to_string(),
        name: "stubbed_op".to_string(),
        fidelity: ExecutionFidelity::Stubbed,
        description: "stub".to_string(),
        fixup_pcode: None,
    });
    let lifter = Lifter::new(MockDecoder::new(ArchId::X86_64, 5), LruLiftCache::new(64))
        .with_overlay(overlay);

    let func = lifter
        .lift_function(&view, addr(0x1000), None)
        .expect("lift");
    func.validate().expect("valid");
    assert_eq!(func.blocks.len(), 3);
    assert!(
        !func
            .blocks
            .contains_key(&(addr(0x100b), ContextState::ZERO))
    );
    assert_eq!(
        func.blocks[&(addr(0x1004), ContextState::ZERO)].edges.len(),
        1
    );
    assert_eq!(
        func.blocks[&(addr(0x1004), ContextState::ZERO)].edges[0].kind,
        CfgEdgeKind::Call
    );
    assert_eq!(
        func.diagnostics
            .iter()
            .filter(|d| d.kind == LiftDiagnosticKind::UnmodeledUserOp)
            .count(),
        1
    );
    assert_eq!(
        func.diagnostics
            .iter()
            .filter(|d| d.kind == LiftDiagnosticKind::IndirectFlow)
            .count(),
        1
    );

    // Resolved indirect branch + trap userop.
    let mut code2 = vec![0x07, 0x10, 0x02, 0x01]; // 0x2000: JMPIND, 0x2001: USEROP trap, 0x2003: RET
    let mut db2 = db_with_code(ArchId::X86_64, 0x2000, &code2);
    let mut tx2 = db2.begin();
    tx2.put_indirect_edge(IndirectEdge {
        from: addr(0x2000),
        to: addr(0x2001),
        provenance: prov(),
    })
    .expect("ind");
    let _rev = tx2.commit().expect("commit");
    let view2 = db2.view();
    let f2 = lifter
        .lift_function(&view2, addr(0x2000), None)
        .expect("lift2");
    f2.validate().expect("valid2");
    assert_eq!(
        f2.blocks[&(addr(0x2000), ContextState::ZERO)].edges[0].target,
        Some(addr(0x2001))
    );
    assert_eq!(
        f2.blocks[&(addr(0x2001), ContextState::ZERO)].edges[0].kind,
        CfgEdgeKind::Trap
    );

    // Delay slot (mapped): JCC_DS target=0x3008 ds=4 at 0x3000 -> fallthrough 0x3008.
    code2.clear();
    code2.push(0x14);
    push_u16(&mut code2, 0x3009);
    code2.push(4);
    code2.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x01, 0x01]);
    let db_ds = db_with_code(ArchId::Mips32, 0x3000, &code2);
    let lifter_ds = Lifter::new(MockDecoder::new(ArchId::Mips32, 6), NullLiftCache::new());
    let f_ds = lifter_ds
        .lift_function(&db_ds.view(), addr(0x3000), None)
        .expect("ds");
    f_ds.validate().expect("ds valid");
    let b_ds = &f_ds.blocks[&(addr(0x3000), ContextState::ZERO)];
    assert_eq!(b_ds.range, AddrRange::new(RAM, 0x3000, 0x3008).expect("r"));
    assert_eq!(b_ds.edges[1].target, Some(addr(0x3008)));

    // Truncated delay slot: only 2 bytes mapped after 4-byte JCC_DS claiming ds=4.
    let db_trunc = db_with_code(ArchId::Mips32, 0x3000, &code2[..6]);
    let f_trunc = lifter_ds
        .lift_function(&db_trunc.view(), addr(0x3000), None)
        .expect("trunc ds");
    assert!(
        f_trunc
            .diagnostics
            .iter()
            .any(|d| d.kind == LiftDiagnosticKind::TruncatedDelaySlot)
    );
}

#[test]
fn bounds_and_validate_negative_cases() {
    let code = vec![0x00u8; 32];
    let db = db_with_code(ArchId::X86_64, 0x1000, &code);
    let view = db.view();

    let lifter = Lifter::new(MockDecoder::new(ArchId::X86_64, 7), NullLiftCache::new())
        .with_config(LiftConfig {
            max_blocks: 3,
            max_insns_per_block: 2,
            max_total_insns: 100,
            follow_calls: false,
            apply_fixups: false,
        });
    let f = lifter
        .lift_function(&view, addr(0x1000), None)
        .expect("bounded");
    f.validate().expect("bounded valid");
    assert_eq!(f.blocks.len(), 3);
    assert!(
        f.diagnostics
            .iter()
            .any(|d| d.kind == LiftDiagnosticKind::MaxBlocksReached)
    );

    let lifter_zero = Lifter::new(MockDecoder::new(ArchId::X86_64, 7), NullLiftCache::new())
        .with_config(LiftConfig {
            max_blocks: 0,
            ..LiftConfig::default()
        });
    let f0 = lifter_zero
        .lift_function(&view, addr(0x1000), None)
        .expect("zero");
    assert!(f0.blocks.is_empty());
    assert!(
        f0.diagnostics
            .iter()
            .any(|d| d.kind == LiftDiagnosticKind::MaxBlocksReached)
    );

    let lifter_insns = Lifter::new(MockDecoder::new(ArchId::X86_64, 7), NullLiftCache::new())
        .with_config(LiftConfig {
            max_blocks: 100,
            max_insns_per_block: 100,
            max_total_insns: 5,
            ..LiftConfig::default()
        });
    let fi = lifter_insns
        .lift_function(&view, addr(0x1000), None)
        .expect("max insns");
    fi.validate().expect("max insns valid");
    let total: usize = fi.blocks.values().map(|b| b.insts.len()).sum();
    assert_eq!(total, 5);
    assert!(
        fi.diagnostics
            .iter()
            .any(|d| d.kind == LiftDiagnosticKind::MaxInsnsReached)
    );

    // Negative validate(): empty block.
    let mut bad_blocks = BTreeMap::new();
    let _p = bad_blocks.insert(
        (addr(0x1000), ContextState::ZERO),
        BasicBlock {
            id: BlockId(1),
            range: AddrRange::new(RAM, 0x1000, 0x1000).expect("r"),
            insts: Vec::new(),
            edges: Vec::new(),
        },
    );
    let bad = LiftedFunction {
        entry: addr(0x1000),
        entry_context: ContextState::ZERO,
        blocks: bad_blocks,
        diagnostics: Vec::new(),
    };
    assert!(matches!(bad.validate(), Err(LiftError::InvalidCfg { .. })));

    // Negative validate(): non-final external branch.
    let jmp = LiftedInst::from_decoded(
        [0; 32],
        ContextState::ZERO,
        &[0x04, 0, 0],
        DecodedInst {
            addr: addr(0x1000),
            len: 3,
            mnemonic: "JMP".to_string(),
            operands_text: String::new(),
            ops: vec![op(PcodeOp::Branch, None, vec![vn_ram(0x1010, 8)])],
            delay_slot_bytes: 0,
            next_context: ContextState::ZERO,
            context_commits: Vec::new(),
        },
    )
    .expect("inst");
    let ret = LiftedInst::from_decoded(
        [0; 32],
        ContextState::ZERO,
        &[0x01],
        DecodedInst {
            addr: addr(0x1003),
            len: 1,
            mnemonic: "RET".to_string(),
            operands_text: String::new(),
            ops: vec![op(PcodeOp::Return, None, vec![vn_reg(0, 8)])],
            delay_slot_bytes: 0,
            next_context: ContextState::ZERO,
            context_commits: Vec::new(),
        },
    )
    .expect("inst");
    let mut bad_nf = BTreeMap::new();
    let _p = bad_nf.insert(
        (addr(0x1000), ContextState::ZERO),
        BasicBlock {
            id: BlockId(1),
            range: AddrRange::new(RAM, 0x1000, 0x1004).expect("r"),
            insts: vec![jmp, ret],
            edges: vec![CfgEdge {
                kind: CfgEdgeKind::Return,
                target: None,
                target_context: None,
            }],
        },
    );
    let bad2 = LiftedFunction {
        entry: addr(0x1000),
        entry_context: ContextState::ZERO,
        blocks: bad_nf,
        diagnostics: Vec::new(),
    };
    assert!(matches!(bad2.validate(), Err(LiftError::InvalidCfg { .. })));
}

#[test]
fn fixups_splicing_segment_end_and_fid() {
    // 0x1000: CALL 0x1020 (fixup via CallFixupRef -> 2 Copy ops)
    // 0x1003: CALL 0x1030 (fixup via symbol name -> 0 ops / NOP)
    // 0x1006: USEROP 0    (fixup via CallOtherFixup -> 1 Copy op)
    // 0x1008: RET
    let mut code = vec![0x06];
    push_u16(&mut code, 0x1020);
    code.push(0x06);
    push_u16(&mut code, 0x1030);
    code.extend_from_slice(&[0x10, 0x00, 0x01]);

    let mut db = db_with_code(ArchId::X86_64, 0x1000, &code);
    let mut tx = db.begin();
    tx.put_function(Function::new(FuncId(1), addr(0x1000), "f", prov()))
        .expect("f");
    tx.put_call_fixup(CallFixupRef {
        target: addr(0x1020),
        fixup_name: "get_pc".to_string(),
        provenance: prov(),
    })
    .expect("cf");
    tx.put_symbol(Symbol {
        id: SymbolId(1),
        name: "__stack_chk_nop".to_string(),
        addr: addr(0x1030),
        size: 0,
        kind: SymbolKind::Import,
        ty: None,
        provenance: prov(),
    })
    .expect("sym");
    let _rev = tx.commit().expect("commit");
    let view = db.view();

    let lifter = Lifter::new(MockDecoder::new(ArchId::X86_64, 8), LruLiftCache::new(32))
        .with_call_fixups(vec![
            CallFixup {
                name: "get_pc".to_string(),
                targets: Vec::new(),
                pcode_body: String::new(),
                compiled_ops: Some(vec![
                    op(PcodeOp::Copy, Some(vn_reg(0, 8)), vec![vn_const(1, 8)]),
                    op(PcodeOp::Copy, Some(vn_reg(8, 8)), vec![vn_const(2, 8)]),
                ]),
            },
            CallFixup {
                name: "chk".to_string(),
                targets: vec!["__stack_chk_nop".to_string()],
                pcode_body: String::new(),
                compiled_ops: Some(Vec::new()),
            },
        ])
        .with_call_other_fixups(vec![CallOtherFixup {
            target_op: "unmodeled_op".to_string(),
            inputs: Vec::new(),
            output: None,
            pcode_body: String::new(),
            compiled_ops: Some(vec![op(
                PcodeOp::Copy,
                Some(vn_reg(16, 8)),
                vec![vn_const(9, 8)],
            )]),
        }]);

    let all = lift_program_functions(&lifter, &view).expect("lift all");
    assert_eq!(all.len(), 1);
    let func = &all[&FuncId(1)];
    func.validate().expect("valid");
    // Because both CALLs were spliced out into non-branch ops, the entire function is 1 block!
    assert_eq!(func.blocks.len(), 1);
    assert_eq!(
        func.blocks[&(addr(0x1000), ContextState::ZERO)].insts.len(),
        4
    );

    // JSON + postcard roundtrip on LiftedFunction.
    let json = serde_json::to_vec(func).expect("json");
    let from_json: LiftedFunction = serde_json::from_slice(&json).expect("from json");
    assert_eq!(&from_json, func);
    let pc = postcard::to_allocvec(func).expect("postcard");
    let from_pc: LiftedFunction = postcard::from_bytes(&pc).expect("from postcard");
    assert_eq!(&from_pc, func);

    // FID signature roundtrip.
    let sig = compute_function_sig(func, &view, &[] as &[MaskRule]);
    assert_eq!(sig.structural_len, 4);
    assert_eq!(sig.byte_len, code.len() as u32);
    let mut index = FidIndex::new();
    index.insert(FidEntry {
        name: "f".to_string(),
        library: None,
        arch: Some("mock".to_string()),
        sig: sig.clone(),
    });
    let hits = index.lookup(&sig);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].kind, FidMatchKind::Exact);

    // 1-byte RET right at `u64::MAX - 1` (highest possible valid segment byte).
    let high_mem = mem_with_code(u64::MAX - 1, &[0x01]);
    let hi = lifter
        .lift_insn(&high_mem, addr(u64::MAX - 1), ContextState::ZERO)
        .expect("high ret");
    assert_eq!(hi.decoded.len, 1);
}

#[test]
fn synthetic_sleigh_spec_end_to_end() {
    let spec = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0 size=4 [ R0 R1 ];
define token opbyte (8)
    opc = (0,7)
;
:NOP is opc=0x00 { }
:RET is opc=0x01 { return [R0]; }
"#;
    let isa = Arc::new(
        CompiledIsa::from_slaspec_str(
            "tiny.slaspec",
            spec,
            CompileConfig {
                arch: Some(ArchId::Custom(99)),
                ..CompileConfig::default()
            },
        )
        .expect("compile tiny spec"),
    );
    let db = db_with_code(ArchId::Custom(99), 0x100, &[0x00, 0x00, 0x01]);
    let lifter = Lifter::from_compiled_isa(isa, LruLiftCache::new(16));
    let f = lifter
        .lift_function(&db.view(), addr(0x100), None)
        .expect("lift tiny");
    f.validate().expect("valid tiny");
    assert_eq!(f.blocks.len(), 1);
    assert_eq!(f.blocks[&(addr(0x100), ContextState::ZERO)].insts.len(), 3);
}

#[test]
fn fixup_splice_adjusts_relative_const_branch_deltas() {
    let dec = MockDecoder::new(ArchId::X86_64, 9);
    let isa = dec.isa_info();
    // 0: CBranch(const +2, r0) -> targets op 2 (Copy)
    // 1: CallOther(unmodeled_op) -> replaced with 3 Copy ops!
    // 2: Copy r0, 7
    let mut inst = DecodedInst {
        addr: addr(0x4000),
        len: 2,
        mnemonic: "X".to_string(),
        operands_text: String::new(),
        ops: vec![
            op(PcodeOp::CBranch, None, vec![vn_const(2, 4), vn_reg(0, 1)]),
            op_callother(0),
            op(PcodeOp::Copy, Some(vn_reg(0, 1)), vec![vn_const(7, 1)]),
        ],
        delay_slot_bytes: 0,
        next_context: ContextState::ZERO,
        context_commits: Vec::new(),
    };
    let mut overlay = SystemOverlaySpec::new("ovl", 1);
    overlay.insert(OverlayEntry {
        id: "o.1".to_string(),
        name: "unmodeled_op".to_string(),
        fidelity: ExecutionFidelity::Behavioral,
        description: "expand".to_string(),
        fixup_pcode: Some(vec![
            op(PcodeOp::Copy, Some(vn_reg(1, 1)), vec![vn_const(1, 1)]),
            op(PcodeOp::Copy, Some(vn_reg(2, 1)), vec![vn_const(2, 1)]),
            op(PcodeOp::Copy, Some(vn_reg(3, 1)), vec![vn_const(3, 1)]),
        ]),
    });
    let applied = apply_callotherfixups(&mut inst, isa, Some(&overlay), &[]);
    assert_eq!(applied, 1);
    assert_eq!(inst.ops.len(), 5);
    assert_eq!(inst.ops[0].inputs[0].space, CONST);
    assert_eq!(inst.ops[0].inputs[0].offset, 4);
    assert_eq!(inst.ops[4].inputs[0].offset, 7);
}

#[test]
fn adversarial_regressions_splice_widening_and_delay_slot_smc() {
    let dec = MockDecoder::new(ArchId::X86_64, 9);
    let isa = dec.isa_info();

    // #69.2: 1-byte signed relative delta (+2) must widen to 4 bytes when a 200-op fixup is
    // spliced in (new delta = 201 > i8::MAX = 127), and also for negative back-edge (-201 < -128).
    let mut fwd = DecodedInst {
        addr: addr(0x5000),
        len: 3,
        mnemonic: "CALL_WRAP".to_string(),
        operands_text: String::new(),
        ops: vec![
            op(PcodeOp::CBranch, None, vec![vn_const(2, 1), vn_reg(0, 1)]),
            op(PcodeOp::Call, None, vec![vn_ram(0x6000, 8)]),
        ],
        delay_slot_bytes: 0,
        next_context: ContextState::ZERO,
        context_commits: Vec::new(),
    };
    let big_ops: Vec<_> = (0..200u64)
        .map(|i| op(PcodeOp::Copy, Some(vn_reg(1, 1)), vec![vn_const(i, 1)]))
        .collect();
    let mut db = db_with_code(ArchId::X86_64, 0x5000, &[0x06, 0x00, 0x60]);
    let mut tx = db.begin();
    tx.put_function(Function::new(FuncId(1), addr(0x6000), "big", prov()))
        .expect("fn");
    let _rev = tx.commit().expect("commit");
    let fixups = vec![CallFixup {
        name: "big_fix".to_string(),
        targets: vec!["big".to_string()],
        pcode_body: String::new(),
        compiled_ops: Some(big_ops.clone()),
    }];
    let applied = gndli_lift::apply_callfixups(&mut fwd, &db.view(), isa, &fixups);
    assert_eq!(applied, 1);
    assert_eq!(fwd.ops.len(), 201);
    assert_eq!(fwd.ops[0].inputs[0].size, 4);
    assert_eq!(fwd.ops[0].inputs[0].offset, 201);

    // Negative back-edge: 0: Call(big), 1: Branch(const:1 delta = -1 -> 0).
    let mut bwd = DecodedInst {
        addr: addr(0x5010),
        len: 3,
        mnemonic: "LOOP_CALL".to_string(),
        operands_text: String::new(),
        ops: vec![
            op(PcodeOp::Call, None, vec![vn_ram(0x6000, 8)]),
            op(PcodeOp::Branch, None, vec![vn_const(0xff, 1)]),
        ],
        delay_slot_bytes: 0,
        next_context: ContextState::ZERO,
        context_commits: Vec::new(),
    };
    let applied_b = gndli_lift::apply_callfixups(&mut bwd, &db.view(), isa, &fixups);
    assert_eq!(applied_b, 1);
    assert_eq!(bwd.ops.len(), 201);
    let back_vn = bwd.ops[200].inputs[0];
    assert_eq!(back_vn.size, 4);
    assert_eq!(back_vn.offset as u32 as i32, -200);

    // #69.3: Delay-slot SMC (len=4, delay_slot_bytes=4) must invalidate on patching byte 4.
    let mut ds_code = vec![0x11];
    push_u16(&mut ds_code, 0x3010);
    ds_code.push(4);
    ds_code.extend_from_slice(&[0xaa, 0x00, 0x00, 0x00]);
    let mut mem = mem_with_code(0x3000, &ds_code);
    let ds_dec = Arc::new(MockDecoder::new(ArchId::Mips32, 0x55));
    let ds_cache = Arc::new(LruLiftCache::new(16));
    let lifter = Lifter::from_arcs(Arc::clone(&ds_dec), Arc::clone(&ds_cache));

    let first = lifter
        .lift_insn(&mem, addr(0x3000), ContextState::ZERO)
        .expect("cold ds");
    assert_eq!(first.key.bytes_len, 8);
    assert_eq!(first.decoded.ops[0].inputs[0].offset, 0xaa);
    assert_eq!(ds_dec.calls(), 1);

    // Patch delay-slot byte 4 (`0xaa -> 0xbb`) without touching branch opcode bytes 0..4.
    mem.patch_bytes(addr(0x3004), &[0xbb])
        .expect("patch delay slot");
    let second = lifter
        .lift_insn(&mem, addr(0x3000), ContextState::ZERO)
        .expect("smc ds");
    assert_eq!(ds_dec.calls(), 2);
    assert_eq!(second.decoded.ops[0].inputs[0].offset, 0xbb);
    assert_ne!(second.key.bytes_hash, first.key.bytes_hash);

    // `invalidate_range` touching only the delay-slot tail also evicts the branch entry.
    ds_cache.invalidate_range(AddrRange::new(RAM, 0x3007, 0x3008).expect("range"));
    assert_eq!(ds_cache.len(), 0);
}

#[test]
fn lift_function_with_stop_avoids_relifting_shared_tail() {
    use std::collections::BTreeSet;
    // Two 4-byte MOV32s followed by 1-byte RET: stop at second instruction (`0x1004`).
    let code = [0x03, 1, 2, 3, 0x03, 4, 5, 6, 0x01];
    let db = db_with_code(ArchId::X86_64, 0x1000, &code);
    let view = db.view();
    let dec = Arc::new(MockDecoder::new(ArchId::X86_64, 0x77));
    let lifter = Lifter::from_arcs(Arc::clone(&dec), Arc::new(NullLiftCache::default()));
    let mut stop = BTreeSet::new();
    stop.insert((addr(0x1004), ContextState::ZERO));
    let lifted = gndli_lift::lift_function_with_stop(&lifter, &view, addr(0x1000), None, &stop)
        .expect("lift with stop");
    assert_eq!(lifted.blocks.len(), 1);
    let bb = &lifted.blocks[&(addr(0x1000), ContextState::ZERO)];
    assert_eq!(bb.insts.len(), 1);
    assert_eq!(dec.calls(), 1);
    assert!(bb.edges.iter().any(|e| e.target == Some(addr(0x1004))));
}
