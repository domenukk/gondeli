//! Unit tests for scalar direct `ram[const]` expansion and adjacent RAM pair coalescing.

use gndli_core::{AddressSpaceId, AddressSpaceKind, Endianness, Varnode};
use gndli_sleigh::{ContextState, IsaInfo, PcodeInst, PcodeOp, RegisterMap, SpaceDef};

use super::{coalesce_adjacent_ram_pairs, expand_direct_ram_ops};
use crate::pcode_opt::{OptDest, OptOp, OptOperand};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn test_isa() -> IsaInfo {
    IsaInfo {
        language_id: "test".into(),
        arch: gndli_core::ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: CONST,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: REG,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers: RegisterMap::new(REG, Vec::new()),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: None,
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 15,
        unique_base: 0x1000,
        unique_mask: 0,
    }
}

fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

fn op(code: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op: code,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

#[test]
fn cse_and_store_forwarding_collapse_rmw_to_one_load_one_store() {
    let isa = test_isa();
    let mem = vn(RAM, 0x2000, 8);
    let rax = vn(REG, 0, 8);
    let cf = vn(REG, 8, 1);
    let sf = vn(REG, 9, 1);
    let ops = vec![
        op(PcodeOp::IntCarry, Some(cf), vec![mem, rax]),
        op(PcodeOp::IntAdd, Some(mem), vec![mem, rax]),
        op(PcodeOp::IntSLess, Some(sf), vec![mem, vn(CONST, 0, 8)]),
    ];
    let expanded = expand_direct_ram_ops(&ops, &isa, u64::MAX, &[])
        .expect("expand")
        .expect("some");
    let loads = expanded.iter().filter(|o| o.op == PcodeOp::Load).count();
    let stores = expanded.iter().filter(|o| o.op == PcodeOp::Store).count();
    assert_eq!(loads, 1);
    assert_eq!(stores, 1);
    let load_pos = expanded.iter().position(|o| o.op == PcodeOp::Load).unwrap();
    let store_pos = expanded
        .iter()
        .position(|o| o.op == PcodeOp::Store)
        .unwrap();
    assert!(load_pos < store_pos);
}

#[test]
fn cbranch_merge_unknown_store_and_partial_overlap_invalidate_cache() {
    let isa = test_isa();
    let mem = vn(RAM, 0x2000, 8);
    let mem_hi = vn(RAM, 0x2004, 4);
    let r0 = vn(REG, 0, 8);
    let r1 = vn(REG, 8, 8);
    let cond = vn(REG, 16, 1);

    // CBranch skips first load; merge point must reload instead of reusing skipped temp.
    let ops_branch = vec![
        op(PcodeOp::CBranch, None, vec![vn(CONST, 2, 4), cond]),
        op(PcodeOp::IntAdd, Some(r0), vec![mem, r0]),
        op(PcodeOp::IntAdd, Some(r1), vec![mem, r1]),
    ];
    let exp_b = expand_direct_ram_ops(&ops_branch, &isa, u64::MAX, &[])
        .expect("expand")
        .expect("some");
    assert_eq!(exp_b.iter().filter(|o| o.op == PcodeOp::Load).count(), 2);
    // CBranch target should point to the second load (after skipping Load + IntAdd = delta 3).
    assert_eq!(exp_b[0].inputs[0].offset, 3);

    // Unknown Store and partial overlap both invalidate the cached 8-byte load.
    let mut unk_store = op(
        PcodeOp::Store,
        None,
        vec![vn(CONST, u64::from(RAM.0), 8), r0, r1],
    );
    unk_store.target_space = Some(RAM);
    let ops_inv = vec![
        op(PcodeOp::Copy, Some(r0), vec![mem]),
        unk_store,
        op(PcodeOp::IntAdd, Some(r1), vec![mem, r1]),
        op(PcodeOp::Copy, Some(mem_hi), vec![vn(CONST, 1, 4)]),
        op(PcodeOp::IntAdd, Some(r1), vec![mem, r1]),
    ];
    let exp_i = expand_direct_ram_ops(&ops_inv, &isa, u64::MAX, &[])
        .expect("expand")
        .expect("some");
    assert_eq!(exp_i.iter().filter(|o| o.op == PcodeOp::Load).count(), 3);
}

#[test]
fn ram_to_ram_copy_and_reg_overwrite_invalidation() {
    let isa = test_isa();
    let src = vn(RAM, 0x2000, 8);
    let dst = vn(RAM, 0x2008, 8);
    let r0 = vn(REG, 0, 8);
    let ops = vec![
        op(PcodeOp::Copy, Some(dst), vec![src]),
        op(PcodeOp::Copy, Some(r0), vec![dst]),
        op(PcodeOp::Copy, Some(r0), vec![vn(CONST, 7, 8)]),
    ];
    let exp = expand_direct_ram_ops(&ops, &isa, u64::MAX, &[])
        .expect("expand")
        .expect("some");
    assert_eq!(exp.iter().filter(|o| o.op == PcodeOp::Load).count(), 1);
    assert_eq!(exp.iter().filter(|o| o.op == PcodeOp::Store).count(), 1);
    // Copy from dst reused the synthetic unique temp loaded from src, not r0.
    assert_eq!(exp[2].op, PcodeOp::Copy);
    assert_eq!(exp[2].inputs[0].space, UNIQUE);
}

#[test]
fn coalesce_adjacent_store_and_load_pairs() {
    // Model AArch64 `stp w3, w4, [x1]` -> 1 Piece + 1 8-byte StoreRam.
    let mut store_ops = vec![
        OptOp::Alu {
            op: PcodeOp::Copy,
            dst: OptDest::Unique { offset: 0, size: 4 },
            lhs: OptOperand::Reg {
                offset: 24,
                size: 4,
            },
            rhs: None,
        },
        OptOp::Alu {
            op: PcodeOp::Copy,
            dst: OptDest::Unique { offset: 8, size: 4 },
            lhs: OptOperand::Reg {
                offset: 32,
                size: 4,
            },
            rhs: None,
        },
        OptOp::Alu {
            op: PcodeOp::Copy,
            dst: OptDest::Unique {
                offset: 16,
                size: 8,
            },
            lhs: OptOperand::Reg { offset: 8, size: 8 },
            rhs: None,
        },
        OptOp::StoreRam {
            addr: OptOperand::Unique {
                offset: 16,
                size: 8,
            },
            val: OptOperand::Unique { offset: 0, size: 4 },
        },
        OptOp::Alu {
            op: PcodeOp::IntAdd,
            dst: OptDest::Unique {
                offset: 24,
                size: 8,
            },
            lhs: OptOperand::Unique {
                offset: 16,
                size: 8,
            },
            rhs: Some(OptOperand::Const { value: 4, size: 8 }),
        },
        OptOp::StoreRam {
            addr: OptOperand::Unique {
                offset: 24,
                size: 8,
            },
            val: OptOperand::Unique { offset: 8, size: 4 },
        },
    ];
    let mut uniq_end = 32usize;
    assert!(coalesce_adjacent_ram_pairs(
        &mut store_ops,
        u64::MAX,
        false,
        &mut uniq_end
    ));
    assert_eq!(
        store_ops
            .iter()
            .filter(|op| matches!(op, OptOp::StoreRam { .. }))
            .count(),
        1
    );
    assert!(matches!(
        store_ops.last(),
        Some(OptOp::StoreRam {
            addr: OptOperand::Unique {
                offset: 16,
                size: 8
            },
            val: OptOperand::Unique {
                offset: 32,
                size: 8
            },
        })
    ));
    assert_eq!(uniq_end, 40);

    // Model AArch64 `ldp w4, w3, [x1]` -> 1 8-byte LoadRam + 2 SubPieces.
    let mut load_ops = vec![
        OptOp::Alu {
            op: PcodeOp::Copy,
            dst: OptDest::Unique { offset: 0, size: 8 },
            lhs: OptOperand::Reg { offset: 8, size: 8 },
            rhs: None,
        },
        OptOp::LoadRam {
            dst: OptDest::Unique { offset: 8, size: 4 },
            addr: OptOperand::Unique { offset: 0, size: 8 },
        },
        OptOp::Alu {
            op: PcodeOp::IntZExt,
            dst: OptDest::Unique {
                offset: 16,
                size: 8,
            },
            lhs: OptOperand::Unique { offset: 8, size: 4 },
            rhs: None,
        },
        OptOp::Alu {
            op: PcodeOp::IntAdd,
            dst: OptDest::Unique {
                offset: 24,
                size: 8,
            },
            lhs: OptOperand::Unique { offset: 0, size: 8 },
            rhs: Some(OptOperand::Const { value: 4, size: 8 }),
        },
        OptOp::LoadRam {
            dst: OptDest::Unique {
                offset: 32,
                size: 4,
            },
            addr: OptOperand::Unique {
                offset: 24,
                size: 8,
            },
        },
    ];
    let mut load_uniq_end = 40usize;
    assert!(coalesce_adjacent_ram_pairs(
        &mut load_ops,
        u64::MAX,
        false,
        &mut load_uniq_end
    ));
    assert_eq!(
        load_ops
            .iter()
            .filter(|op| matches!(op, OptOp::LoadRam { .. }))
            .count(),
        1
    );
    assert_eq!(
        load_ops
            .iter()
            .filter(|op| matches!(op, OptOp::SubPiece { .. }))
            .count(),
        2
    );
    assert_eq!(load_uniq_end, 48);

    // 32-bit addr_mask or clobbered store address must NOT coalesce.
    let mut ops32 = store_ops;
    let mut u32_end = 48usize;
    assert!(!coalesce_adjacent_ram_pairs(
        &mut ops32,
        0xFFFF_FFFF,
        false,
        &mut u32_end
    ));
    let mut clobbered = vec![
        OptOp::StoreRam {
            addr: OptOperand::Reg { offset: 8, size: 8 },
            val: OptOperand::Reg { offset: 0, size: 4 },
        },
        OptOp::Alu {
            op: PcodeOp::IntAdd,
            dst: OptDest::Reg { offset: 8, size: 8 },
            lhs: OptOperand::Reg { offset: 8, size: 8 },
            rhs: Some(OptOperand::Const { value: 4, size: 8 }),
        },
        OptOp::StoreRam {
            addr: OptOperand::Reg { offset: 8, size: 8 },
            val: OptOperand::Reg {
                offset: 16,
                size: 4,
            },
        },
    ];
    let mut clob_end = 0usize;
    assert!(!coalesce_adjacent_ram_pairs(
        &mut clobbered,
        u64::MAX,
        false,
        &mut clob_end
    ));
}
