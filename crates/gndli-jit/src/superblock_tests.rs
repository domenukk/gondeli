// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for Tier-2 superblock construction and pruning split from `superblock.rs` to keep
//! every source module strictly under `1,200` LOC.

use gndli_core::new_fast_set;
use gndli_sleigh::{ContextState, PcodeOp};

use crate::pcode_opt::{BranchTarget, OptBlock, OptInstKind, OptOp, can_fallthrough_inst};

use crate::pcode_opt::{OptDest, OptInst, OptOperand};
use crate::superblock::*;

const ENTRY_PC: u64 = 0x1000;
const LOOP_PC: u64 = 0x1010;
const EXIT_PC: u64 = 0x1020;
const EARLY_EXIT_PC: u64 = 0x1030;
const UNREACH_PC: u64 = 0x1040;
const BLOCK_LEN: u64 = 4;
const REG_RSP: u32 = 0x20;
const REG_RIP: u32 = 0x288;
const REG_COND: u32 = 0x0;
const REG_WIDTH: u8 = 8;
const MIN_REGS: usize = 0x300;

fn make_block(pc: u64, ops: Vec<OptOp>, direct_targets: Vec<u64>) -> (OptBlock, u64) {
    let opt_op_count = ops.len();
    let may_fault = ops.iter().any(|op| {
        matches!(
            op,
            OptOp::LoadRam { .. }
                | OptOp::LoadRamPair { .. }
                | OptOp::StoreRam { .. }
                | OptOp::LoadSpace { .. }
                | OptOp::StoreSpace { .. }
                | OptOp::StoreRamPair { .. }
                | OptOp::StoreRamQuad { .. }
                | OptOp::StoreRamSpan { .. }
                | OptOp::ZeroCacheLine { .. }
        )
    });
    let block = OptBlock {
        entry_pc: pc,
        fallthrough_pc: pc + BLOCK_LEN,
        entry_ctx: ContextState::default(),
        fallthrough_ctx_w0: 0,
        byte_len: BLOCK_LEN,
        min_regs_bytes: MIN_REGS,
        min_unique_bytes: 0,
        addr_mask: u64::MAX,
        raw_op_count: opt_op_count,
        opt_op_count,
        insts: vec![OptInst {
            pc,
            fallthrough_pc: pc + BLOCK_LEN,
            insn_index: 0,
            next_ctx_w0: 0,
            kind: OptInstKind::Ops {
                ops,
                undo_slots: Vec::new(),
                has_store: false,
                may_fault,
            },
        }],
        direct_targets,
        has_compilable_prefix: true,
    };
    (block, BLOCK_LEN)
}

fn mem_ret_block(pc: u64) -> (OptBlock, u64) {
    let ops = vec![
        OptOp::LoadRam {
            dst: OptDest::Reg {
                offset: REG_RIP,
                size: REG_WIDTH,
            },
            addr: OptOperand::Reg {
                offset: REG_RSP,
                size: REG_WIDTH,
            },
        },
        OptOp::BranchInd {
            target: OptOperand::Reg {
                offset: REG_RIP,
                size: REG_WIDTH,
            },
        },
    ];
    make_block(pc, ops, Vec::new())
}

fn reg_ret_block(pc: u64) -> (OptBlock, u64) {
    let ops = vec![OptOp::BranchInd {
        target: OptOperand::Reg {
            offset: REG_RIP,
            size: REG_WIDTH,
        },
    }];
    make_block(pc, ops, Vec::new())
}

fn cond_operand() -> OptOperand {
    OptOperand::Reg {
        offset: REG_COND,
        size: 1,
    }
}

fn cbranch_block(pc: u64, target_pc: u64, ft_pc: u64) -> (OptBlock, u64) {
    let (mut blk, len) = make_block(
        pc,
        vec![OptOp::CBranch {
            target: BranchTarget::ExternalPc(target_pc),
            cond: cond_operand(),
        }],
        vec![target_pc],
    );
    blk.fallthrough_pc = ft_pc;
    blk.insts[0].fallthrough_pc = ft_pc;
    (blk, len)
}

#[test]
fn prunes_post_loop_mem_return_exit_only() {
    // Looping superblock ending in a memory-popping `ret` drops the `ret` node.
    let sb = finalize_superblock(
        vec![
            cbranch_block(LOOP_PC, LOOP_PC, EXIT_PC),
            mem_ret_block(EXIT_PC),
        ],
        new_fast_set(),
    );
    assert_eq!(sb.nodes.len(), 1);
    assert_eq!(sb.nodes[0].opt.entry_pc, LOOP_PC);
    assert!(!sb.has_load_ram);
    assert_eq!(sb.covered_ranges, vec![(LOOP_PC, BLOCK_LEN)]);

    // Straight-line superblock keeps its memory-popping `ret` node inline.
    let straight = finalize_superblock(
        vec![
            cbranch_block(ENTRY_PC, EXIT_PC, EXIT_PC),
            mem_ret_block(EXIT_PC),
        ],
        new_fast_set(),
    );
    assert_eq!(straight.nodes.len(), 2);
    assert!(straight.has_load_ram);

    // Looping superblock ending in a register-only indirect return keeps it inline.
    let reg_ret = finalize_superblock(
        vec![
            cbranch_block(LOOP_PC, LOOP_PC, EXIT_PC),
            reg_ret_block(EXIT_PC),
        ],
        new_fast_set(),
    );
    assert_eq!(reg_ret.nodes.len(), 2);
    assert!(!reg_ret.has_load_ram);

    // Standalone entry `ret` block is never pruned.
    let entry_only = finalize_superblock(vec![mem_ret_block(EXIT_PC)], new_fast_set());
    assert_eq!(entry_only.nodes.len(), 1);
    assert!(entry_only.has_load_ram);
}

#[test]
fn prunes_early_and_late_mem_returns_and_unreachable_tail() {
    let sb = finalize_superblock(
        vec![
            cbranch_block(ENTRY_PC, EARLY_EXIT_PC, LOOP_PC),
            cbranch_block(LOOP_PC, LOOP_PC, EXIT_PC),
            mem_ret_block(EARLY_EXIT_PC),
            mem_ret_block(EXIT_PC),
            reg_ret_block(UNREACH_PC),
        ],
        new_fast_set(),
    );
    let pcs: Vec<u64> = sb.nodes.iter().map(|node| node.opt.entry_pc).collect();
    assert_eq!(pcs, vec![ENTRY_PC, LOOP_PC]);
    assert!(!sb.has_load_ram);
    assert_eq!(sb.rpo.len(), 2);
}

#[test]
fn can_fallthrough_tracks_intra_op_branch_to_end() {
    let blcond_ops = vec![
        OptOp::CBranch {
            target: BranchTarget::IntraOp(2),
            cond: cond_operand(),
        },
        OptOp::Branch {
            target: BranchTarget::ExternalPc(0x2000),
        },
    ];
    assert!(can_fallthrough_inst(&blcond_ops));
    let (mut bl_blk, bl_len) = make_block(LOOP_PC, blcond_ops, vec![0x2000]);
    bl_blk.fallthrough_pc = EXIT_PC;
    bl_blk.insts[0].fallthrough_pc = EXIT_PC;
    let sb = finalize_superblock(
        vec![
            cbranch_block(ENTRY_PC, LOOP_PC, EARLY_EXIT_PC),
            (bl_blk, bl_len),
            cbranch_block(EARLY_EXIT_PC, EXIT_PC, EXIT_PC),
            reg_ret_block(EXIT_PC),
        ],
        new_fast_set(),
    );
    let merge = sb
        .nodes
        .iter()
        .find(|node| node.opt.entry_pc == EXIT_PC)
        .expect("merge node");
    assert!(
        !merge.is_single_pred(),
        "merge must count conditional-call fallthrough edge"
    );
}

#[test]
fn pin_plan_excludes_multi_lane_subword_written_buckets() {
    use crate::tier2_emit::compute_pin_plan_superblock;

    let copy_reg = |dst_off: u32, src_off: u32, size: u8| OptOp::Alu {
        op: PcodeOp::Copy,
        dst: OptDest::Reg {
            offset: dst_off,
            size,
        },
        lhs: OptOperand::Reg {
            offset: src_off,
            size,
        },
        rhs: None,
    };
    // Bucket 0x10 (0x80): 8 distinct 1-byte lane writes (e.g. SIMD `paddb`/`mla.16b`).
    // Bucket 0x11 (0x88): 4 distinct 2-byte lane writes (e.g. `punpcklwd`/`paddw`).
    // Bucket 0x12 (0x90): 2 distinct 1-byte lane writes (`AL`/`AH`) + overlapping `AX`.
    // Bucket 0x13 (0x98): 2 distinct 4-byte lane writes (`paddd`).
    // Bucket 0x14 (0xa0): 8 distinct 1-byte lane reads only (no RMW packing chain).
    // Bucket 0x15 (0xa8): 4 flag-byte writes + 1 full-qword read.
    let mut ops = Vec::new();
    for lane in 0..8u32 {
        ops.push(copy_reg(0x80 + lane, 0xa0 + lane, 1));
    }
    for lane in (0..8u32).step_by(2) {
        ops.push(copy_reg(0x88 + lane, 0xa0 + lane, 2));
    }
    ops.push(copy_reg(0x90, 0xa0, 1));
    ops.push(copy_reg(0x91, 0xa1, 1));
    ops.push(copy_reg(0x90, 0xa0, 2));
    ops.push(copy_reg(0x98, 0xa0, 4));
    ops.push(copy_reg(0x9c, 0xa4, 4));
    for lane in 0..4u32 {
        ops.push(copy_reg(0xa8 + lane, 0xa0 + lane, 1));
    }
    ops.push(copy_reg(0x90, 0xa8, 8));

    let mut flags = new_fast_set();
    for lane in 0..4u32 {
        flags.insert(0xa8 + lane);
    }
    let sb = finalize_superblock(vec![make_block(ENTRY_PC, ops, Vec::new())], flags);
    let pinned: Vec<u32> = compute_pin_plan_superblock(&sb)
        .buckets
        .into_iter()
        .map(|(q, _)| q)
        .collect();
    assert!(
        !pinned.contains(&(0x80 >> 3)),
        "8-byte-lane bucket must skip pin"
    );
    assert!(
        !pinned.contains(&(0x88 >> 3)),
        "4-word-lane bucket must skip pin"
    );
    assert!(
        pinned.contains(&(0x90 >> 3)),
        "AL/AH/AX bucket stays pinned"
    );
    assert!(
        pinned.contains(&(0x98 >> 3)),
        "2-dword-lane bucket stays pinned"
    );
    assert!(
        pinned.contains(&(0xa0 >> 3)),
        "read-only byte-lane bucket stays pinned"
    );
    assert!(
        pinned.contains(&(0xa8 >> 3)),
        "flag-byte bucket stays eligible"
    );

    // 32-bit ISA (`pin_shift == 2`, 4-byte buckets): 3+ byte-lane writes excluded, 2 kept.
    let ops32 = vec![
        copy_reg(0x40, 0x48, 1),
        copy_reg(0x41, 0x49, 1),
        copy_reg(0x42, 0x4a, 1),
        copy_reg(0x44, 0x48, 1),
        copy_reg(0x45, 0x49, 1),
    ];
    let (mut blk32, len32) = make_block(ENTRY_PC, ops32, Vec::new());
    blk32.addr_mask = u64::from(u32::MAX);
    let sb32 = finalize_superblock(vec![(blk32, len32)], new_fast_set());
    let pinned32: Vec<u32> = compute_pin_plan_superblock(&sb32)
        .buckets
        .into_iter()
        .map(|(q, _)| q)
        .collect();
    assert!(!pinned32.contains(&(0x40 >> 2)));
    assert!(pinned32.contains(&(0x44 >> 2)));
    assert!(pinned32.contains(&(0x48 >> 2)));
}
