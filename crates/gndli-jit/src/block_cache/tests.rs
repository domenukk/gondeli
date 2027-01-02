// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for [`crate::block_cache::PersistentBlockCache`] (split into its own file so
//! `block_cache/mod.rs` remains strictly under `1,200` LOC).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::Ordering;

use gndli_sleigh::{ContextState, PcodeOp};

use super::imp::{NUM_SHARDS, TMP_SEQ, compute_loc_key, shard_path};
use super::*;
use crate::pcode_opt::{BranchTarget, OptDest, OptInst, OptInstKind, OptOp, OptOperand, UndoSlot};
use crate::pcode_types::RvvOpKind;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_blk_cache_test_{tag}_{}_{seq}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clean prior test temp dir");
    }
    fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

fn sample_opt_block(entry_pc: u64, byte_len: u64) -> OptBlock {
    OptBlock {
        entry_pc,
        fallthrough_pc: entry_pc + byte_len,
        entry_ctx: ContextState::default(),
        fallthrough_ctx_w0: 0,
        byte_len,
        min_regs_bytes: 256,
        min_unique_bytes: 64,
        addr_mask: u64::MAX,
        raw_op_count: 2,
        opt_op_count: 1,
        insts: vec![OptInst {
            pc: entry_pc,
            fallthrough_pc: entry_pc + byte_len,
            insn_index: 0,
            next_ctx_w0: 0,
            kind: OptInstKind::Ops {
                ops: vec![OptOp::Alu {
                    op: PcodeOp::IntAdd,
                    dst: OptDest::Reg { offset: 8, size: 8 },
                    lhs: OptOperand::Reg { offset: 8, size: 8 },
                    rhs: Some(OptOperand::Const { value: 1, size: 8 }),
                }],
                undo_slots: vec![UndoSlot {
                    reg_offset: 8,
                    size: 8,
                }],
                has_store: false,
                may_fault: false,
            },
        }],
        direct_targets: vec![entry_pc + byte_len],
        has_compilable_prefix: true,
    }
}

fn sample_key(spec_byte: u8, entry_pc: u64, arch_flags: u64) -> BlockLookupKey {
    BlockLookupKey {
        spec_digest: [spec_byte; 32],
        entry_pc,
        entry_ctx: ContextState::default(),
        arch_flags,
    }
}

#[test]
fn persistence_roundtrip_and_code_byte_invalidation() {
    let dir = unique_temp_dir("roundtrip");
    let key = sample_key(0x11, 0x4000_0000, 0x0042_0003);
    let code = [0x00, 0x04, 0x00, 0x91];
    let opt = sample_opt_block(0x4000_0000, 4);

    {
        let mut cache = PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default())
            .expect("open writer");
        assert!(
            cache
                .lookup_with_fetcher(&key, |buf| {
                    buf.copy_from_slice(&code);
                    true
                })
                .is_none()
        );
        cache.insert(&key, &code, &opt);
        assert_eq!(cache.flush().expect("flush"), 1);
        assert_eq!(cache.stats().inserts, 1);
        assert_eq!(cache.stats().shards_flushed, 1);
    }

    // Reopen fresh instance from disk: exact bytes hit, mutated bytes (SMC) miss.
    {
        let mut cache = PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default())
            .expect("open reader");
        let hit = cache
            .lookup_with_fetcher(&key, |buf| {
                buf.copy_from_slice(&code);
                true
            })
            .expect("expected warm hit");
        assert_eq!(hit, opt);
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().shards_loaded, 1);

        let mutated = [0x1F, 0x20, 0x03, 0xD5];
        assert!(
            cache
                .lookup_with_fetcher(&key, |buf| {
                    buf.copy_from_slice(&mutated);
                    true
                })
                .is_none()
        );
        assert_eq!(cache.stats().misses, 1);
    }
    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn spec_hash_and_arch_flags_invalidation() {
    let dir = unique_temp_dir("spec_inv");
    let code = [0x13, 0x05, 0x15, 0x00];
    let opt = sample_opt_block(0x8000_1000, 4);
    let k1 = sample_key(0xAA, 0x8000_1000, 1);
    let k_other_spec = sample_key(0xBB, 0x8000_1000, 1);
    let k_other_flags = sample_key(0xAA, 0x8000_1000, 2);

    let mut w =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open");
    w.insert(&k1, &code, &opt);
    w.flush().expect("flush");

    let mut r =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("reopen");
    assert!(
        r.lookup_with_fetcher(&k_other_spec, |b| {
            b.copy_from_slice(&code);
            true
        })
        .is_none()
    );
    assert!(
        r.lookup_with_fetcher(&k_other_flags, |b| {
            b.copy_from_slice(&code);
            true
        })
        .is_none()
    );
    assert_eq!(
        r.lookup_with_fetcher(&k1, |b| {
            b.copy_from_slice(&code);
            true
        }),
        Some(opt)
    );
    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn corrupt_and_version_mismatched_shards_recover_gracefully() {
    let dir = unique_temp_dir("corrupt");
    let key = sample_key(0x55, 0x1000, 7);
    let code = [0x90, 0x90, 0x90, 0xC3];
    let opt = sample_opt_block(0x1000, 4);

    let mut w =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open");
    w.insert(&key, &code, &opt);
    w.flush().expect("flush");

    let loc = compute_loc_key(&key);
    let shard_idx = loc[0] & ((NUM_SHARDS as u8) - 1);
    let path = shard_path(&dir, key.spec_digest, shard_idx);

    // 1. Flip a byte in the payload -> BLAKE3 mismatch recovers cleanly.
    let mut raw = fs::read(&path).expect("read shard");
    let last = raw.len() - 1;
    raw[last] ^= 0xFF;
    fs::write(&path, &raw).expect("corrupt payload");

    let mut r1 =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open r1");
    assert!(
        r1.lookup_with_fetcher(&key, |b| {
            b.copy_from_slice(&code);
            true
        })
        .is_none()
    );
    assert_eq!(r1.stats().corrupt_recoveries, 1);

    // 2. Bump format version -> version mismatch recovers cleanly.
    raw[last] ^= 0xFF;
    raw[8..12].copy_from_slice(&999u32.to_le_bytes());
    fs::write(&path, &raw).expect("bad version");

    let mut r2 =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open r2");
    assert!(
        r2.lookup_with_fetcher(&key, |b| {
            b.copy_from_slice(&code);
            true
        })
        .is_none()
    );
    assert_eq!(r2.stats().corrupt_recoveries, 1);

    // 3. Re-inserting and flushing overwrites the corrupt file cleanly.
    r2.insert(&key, &code, &opt);
    r2.flush().expect("heal shard");

    let mut r3 =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open r3");
    assert_eq!(
        r3.lookup_with_fetcher(&key, |b| {
            b.copy_from_slice(&code);
            true
        }),
        Some(opt)
    );
    assert_eq!(r3.stats().corrupt_recoveries, 0);
    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn bounded_entry_cap_evicts_oldest() {
    let dir = unique_temp_dir("bounds");
    let cfg = PersistentBlockCacheConfig {
        max_entries: 4,
        max_bytes: 1024 * 1024,
    };
    let mut cache = PersistentBlockCache::open(&dir, cfg).expect("open");
    let code = [0x90, 0x90, 0x90, 0x90];
    for i in 0..8u64 {
        let pc = 0x2000 + i * 4;
        let key = sample_key(0x33, pc, 1);
        cache.insert(&key, &code, &sample_opt_block(pc, 4));
    }
    assert_eq!(cache.stats().entries_in_memory, 4);
    assert_eq!(cache.stats().evictions, 4);
    // Oldest entry (0x2000) evicted; newest entry (0x201c) retained.
    assert!(
        cache
            .lookup_with_fetcher(&sample_key(0x33, 0x2000, 1), |b| {
                b.copy_from_slice(&code);
                true
            })
            .is_none()
    );
    assert!(
        cache
            .lookup_with_fetcher(&sample_key(0x33, 0x201c, 1), |b| {
                b.copy_from_slice(&code);
                true
            })
            .is_some()
    );
    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn crafted_oob_reg_offset_rejected_even_with_valid_blake3() {
    let dir = unique_temp_dir("oob_reg");
    let key = sample_key(0x77, 0x3000, 9);
    let code = [0x90, 0x90, 0x90, 0xC3];
    // Construct an OptBlock whose ALU destination exceeds `min_regs_bytes` (`64`).
    let mut bad_opt = sample_opt_block(0x3000, 4);
    bad_opt.min_regs_bytes = 64;
    if let OptInstKind::Ops { ops, .. } = &mut bad_opt.insts[0].kind {
        ops[0] = OptOp::Alu {
            op: PcodeOp::IntAdd,
            dst: OptDest::Reg {
                offset: 512,
                size: 8,
            },
            lhs: OptOperand::Reg { offset: 8, size: 8 },
            rhs: Some(OptOperand::Const { value: 1, size: 8 }),
        };
    }
    let mut cache =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open");
    // `insert` itself refuses invalid OptBlocks failing register/unique bounds checks.
    cache.insert(&key, &code, &bad_opt);
    assert_eq!(cache.stats().inserts, 0);
    assert!(
        cache
            .lookup_with_fetcher(&key, |b| {
                b.copy_from_slice(&code);
                true
            })
            .is_none()
    );
    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn crafted_avx_gather_geometry_overflow_rejected() {
    let dir = unique_temp_dir("avx_gather_bounds");
    let code = [0xC4, 0xE2, 0xED, 0x92];
    let mut cache =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open");

    let cases = [
        // `dst_write_bytes = 64 > full_vec_bytes = 16` would overflow `regs` in `emit_avx_gather`.
        OptOp::AvxGather {
            dst_reg: 0,
            mask_reg: 16,
            idx_reg: 32,
            base_addr: OptOperand::Reg { offset: 0, size: 8 },
            scale_shift: 3,
            idx_bytes: 4,
            data_bytes: 8,
            lanes: 2,
            dst_write_bytes: 64,
            full_vec_bytes: 16,
        },
        // `lanes * data_bytes = 64 > 32` would index OOB into `[Option<Value>; 2]`.
        OptOp::AvxGather {
            dst_reg: 0,
            mask_reg: 64,
            idx_reg: 128,
            base_addr: OptOperand::Reg { offset: 0, size: 8 },
            scale_shift: 2,
            idx_bytes: 4,
            data_bytes: 8,
            lanes: 8,
            dst_write_bytes: 64,
            full_vec_bytes: 64,
        },
        // `lanes * idx_bytes = 64 > 32` would index OOB into `idx_vecs: [Option<Value>; 2]`.
        OptOp::AvxGather {
            dst_reg: 0,
            mask_reg: 64,
            idx_reg: 128,
            base_addr: OptOperand::Reg { offset: 0, size: 8 },
            scale_shift: 2,
            idx_bytes: 8,
            data_bytes: 4,
            lanes: 8,
            dst_write_bytes: 32,
            full_vec_bytes: 64,
        },
        // `lanes * idx_bytes = 32 > full_vec_bytes = 16` would read past `idx_reg + full_vec_bytes`.
        OptOp::AvxGather {
            dst_reg: 0,
            mask_reg: 16,
            idx_reg: 32,
            base_addr: OptOperand::Reg { offset: 0, size: 8 },
            scale_shift: 2,
            idx_bytes: 8,
            data_bytes: 4,
            lanes: 4,
            dst_write_bytes: 16,
            full_vec_bytes: 16,
        },
    ];

    for (idx, bad_gather) in cases.into_iter().enumerate() {
        let pc = 0x5000 + (idx as u64) * 16;
        let key = sample_key(0x88, pc, 3);
        let mut bad_opt = sample_opt_block(pc, 4);
        bad_opt.min_regs_bytes = 256;
        if let OptInstKind::Ops { ops, .. } = &mut bad_opt.insts[0].kind {
            ops[0] = bad_gather;
        }
        cache.insert(&key, &code, &bad_opt);
        assert_eq!(cache.stats().inserts, 0, "case {idx} must be rejected");
    }

    // Valid 256-bit `vgatherdpd` (`lanes=4, idx_bytes=4, data_bytes=8, 32/32`) succeeds.
    let ok_key = sample_key(0x88, 0x6000, 3);
    let mut ok_opt = sample_opt_block(0x6000, 4);
    ok_opt.min_regs_bytes = 256;
    if let OptInstKind::Ops { ops, .. } = &mut ok_opt.insts[0].kind {
        ops[0] = OptOp::AvxGather {
            dst_reg: 0,
            mask_reg: 32,
            idx_reg: 64,
            base_addr: OptOperand::Reg { offset: 0, size: 8 },
            scale_shift: 3,
            idx_bytes: 4,
            data_bytes: 8,
            lanes: 4,
            dst_write_bytes: 32,
            full_vec_bytes: 32,
        };
    }
    cache.insert(&ok_key, &code, &ok_opt);
    assert_eq!(cache.stats().inserts, 1);
    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn crafted_rvv_zero_eew_rejected() {
    let dir = unique_temp_dir("rvv_eew_bounds");
    let code = [0x07, 0x70, 0x05, 0x02];
    let mut cache =
        PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open");

    for (idx, bad_kind) in [
        RvvOpKind::Vle { eew: 0 },
        RvvOpKind::Vse { eew: 0 },
        RvvOpKind::Vle { eew: 3 },
        RvvOpKind::Vse { eew: 16 },
    ]
    .into_iter()
    .enumerate()
    {
        let pc = 0x7000 + (idx as u64) * 4;
        let key = sample_key(0x99, pc, 5);
        let mut bad_opt = sample_opt_block(pc, 4);
        if let OptInstKind::Ops { ops, .. } = &mut bad_opt.insts[0].kind {
            ops[0] = OptOp::RvvOp {
                kind: bad_kind,
                vd: 1,
                vs2: 0,
                vs1_or_imm: 0,
                scalar: Some(OptOperand::Reg { offset: 8, size: 8 }),
            };
        }
        cache.insert(&key, &code, &bad_opt);
        assert_eq!(cache.stats().inserts, 0, "RVV case {idx} must be rejected");
    }

    // Valid `Vle { eew: 8 }` round-trips cleanly.
    let ok_key = sample_key(0x99, 0x7100, 5);
    let mut ok_opt = sample_opt_block(0x7100, 4);
    if let OptInstKind::Ops { ops, .. } = &mut ok_opt.insts[0].kind {
        ops[0] = OptOp::RvvOp {
            kind: RvvOpKind::Vle { eew: 8 },
            vd: 1,
            vs2: 0,
            vs1_or_imm: 0,
            scalar: Some(OptOperand::Reg { offset: 8, size: 8 }),
        };
    }
    cache.insert(&ok_key, &code, &ok_opt);
    assert_eq!(cache.stats().inserts, 1);
    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}

#[test]
fn intra_op_end_branch_target_roundtrips() {
    let dir = unique_temp_dir("intra_op_end");
    let key = sample_key(0x44, 0x8000, 11);
    let code = [0x48, 0x0F, 0x44, 0xC3];
    let mut opt = sample_opt_block(0x8000, 4);
    if let OptInstKind::Ops { ops, .. } = &mut opt.insts[0].kind {
        // `CBranch` targeting `IntraOp(ops.len())` (predicated instruction end, e.g. x86 `cmovcc`).
        ops.insert(
            0,
            OptOp::CBranch {
                cond: OptOperand::Reg { offset: 0, size: 1 },
                target: BranchTarget::IntraOp(2),
            },
        );
    }

    {
        let mut w =
            PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default()).expect("open");
        w.insert(&key, &code, &opt);
        assert_eq!(w.stats().inserts, 1);
        assert_eq!(w.flush().expect("flush"), 1);
    }

    {
        let mut r = PersistentBlockCache::open(&dir, PersistentBlockCacheConfig::default())
            .expect("reopen");
        let hit = r
            .lookup_with_fetcher(&key, |b| {
                b.copy_from_slice(&code);
                true
            })
            .expect("expected warm hit for IntraOp(ops.len())");
        assert_eq!(hit, opt);
        assert_eq!(r.stats().corrupt_recoveries, 0);
    }
    fs::remove_dir_all(&dir).expect("cleanup temp dir");
}
