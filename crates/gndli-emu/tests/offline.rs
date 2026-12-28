//! Offline unit and integration tests for `gndli-emu` (zero external Ghidra specs required).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Perms, ProgramDb,
    Provenance, ProvenanceKind, Segment, Varnode,
};
use gndli_emu::{
    AsanLite, CpuState, DEFAULT_TLB_ENTRIES, EmuError, EmuExit, Emulator, EmulatorConfig, FpConfig,
    FpFlags, LinuxUserEnv, MemAccessFault, MemFaultKind, MsanLite, NondetSource, PagePerm,
    RoundingMode, SanitizerConfig, SanitizerKind, SoftMmu, SyscallHandler, SyscallKind,
    TraceCollector, TtdCursor, TtdLog, TtdSession, Value, eval_float_op,
};
use gndli_sleigh::{
    ContextFieldDef, ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, PcodeInst,
    PcodeOp, RegisterDef, RegisterMap, SleighError, SpaceDef, UserOpId,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);
const CSREG: AddressSpaceId = AddressSpaceId(4);

fn mock_isa_info(arch: ArchId, endian: Endianness) -> IsaInfo {
    let regs = vec![
        RegisterDef {
            name: "R0".into(),
            offset: 0,
            size: 8,
        },
        RegisterDef {
            name: "R1".into(),
            offset: 8,
            size: 8,
        },
        RegisterDef {
            name: "R2".into(),
            offset: 16,
            size: 8,
        },
        RegisterDef {
            name: "R3".into(),
            offset: 24,
            size: 8,
        },
        RegisterDef {
            name: "SP".into(),
            offset: 32,
            size: 8,
        },
        RegisterDef {
            name: "PC".into(),
            offset: 40,
            size: 8,
        },
        RegisterDef {
            name: "F".into(),
            offset: 48,
            size: 1,
        },
        RegisterDef {
            name: "R0_LO".into(),
            offset: 0,
            size: 4,
        },
        RegisterDef {
            name: "Z0".into(),
            offset: 64,
            size: 64,
        },
        RegisterDef {
            name: "RAX".into(),
            offset: 0,
            size: 8,
        },
        RegisterDef {
            name: "RDI".into(),
            offset: 8,
            size: 8,
        },
        RegisterDef {
            name: "RSI".into(),
            offset: 16,
            size: 8,
        },
        RegisterDef {
            name: "RDX".into(),
            offset: 24,
            size: 8,
        },
        RegisterDef {
            name: "R10".into(),
            offset: 128,
            size: 8,
        },
        RegisterDef {
            name: "R8".into(),
            offset: 136,
            size: 8,
        },
        RegisterDef {
            name: "R9".into(),
            offset: 144,
            size: 8,
        },
        RegisterDef {
            name: "RSP".into(),
            offset: 32,
            size: 8,
        },
        RegisterDef {
            name: "FS_OFFSET".into(),
            offset: 152,
            size: 8,
        },
        RegisterDef {
            name: "zero".into(),
            offset: 160,
            size: 8,
        },
    ];
    let big = endian == Endianness::Big;
    IsaInfo {
        language_id: format!("mock:{arch}:{endian}"),
        arch,
        endian,
        addr_bits: if matches!(arch, ArchId::Arm | ArchId::Thumb) {
            32
        } else {
            64
        },
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: big,
            },
            SpaceDef {
                id: CONST,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: big,
            },
            SpaceDef {
                id: REG,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: big,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: big,
            },
            SpaceDef {
                id: CSREG,
                name: "csreg".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 2,
                wordsize: 8,
                is_default: false,
                big_endian: big,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers: RegisterMap::new(REG, regs),
        context_fields: vec![ContextFieldDef {
            name: "TMode".into(),
            low_bit: 0,
            high_bit: 0,
            noflow: false,
            default_value: 0,
        }],
        user_ops: vec![
            "unmodeled_magic".into(),
            "syscall".into(),
            "rdtsc".into(),
            "ExclusiveAccess".into(),
            "hasExclusiveAccess".into(),
            "ClearExclusiveLocal".into(),
            "ExclusiveMonitorPass".into(),
            "ExclusiveMonitorsStatus".into(),
            "LOCK".into(),
            "UNLOCK".into(),
            "fence.i".into(),
            "setISAMode".into(),
            "CountLeadingZeros".into(),
            "CountLeadingSignBits".into(),
            "BitCount".into(),
            "BitReverse".into(),
            "rdrand".into(),
            "software_hlt".into(),
            "ebreak".into(),
        ],
        program_counter: Some("PC".into()),
        stack_pointer: Some("SP".into()),
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 16,
        unique_base: 0,
        unique_mask: 0,
    }
}

struct TableDecoder {
    info: IsaInfo,
    program: BTreeMap<u8, (u8, Vec<PcodeInst>)>,
}

impl TableDecoder {
    fn new(info: IsaInfo) -> Self {
        Self {
            info,
            program: BTreeMap::new(),
        }
    }

    fn insert(&mut self, opcode: u8, ops: Vec<PcodeInst>) {
        self.program.insert(opcode, (1, ops));
    }
}

impl Decoder for TableDecoder {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let &op = bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let Some((len, ops)) = self.program.get(&op) else {
            return Err(SleighError::NoMatch {
                addr,
                available: bytes.len(),
            });
        };
        Ok(DecodedInst {
            addr,
            len: *len,
            mnemonic: format!("op_{op:02x}"),
            operands_text: String::new(),
            ops: ops.clone(),
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x42u8; 32]
    }

    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
}

fn r(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG,
        offset,
        size,
    }
}
fn u(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQUE,
        offset,
        size,
    }
}
fn c(val: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset: val,
        size,
    }
}
fn inst(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}
fn load_inst(space: AddressSpaceId, out: Varnode, ptr: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Load,
        output: Some(out),
        inputs: vec![c(u64::from(space.0), 4), ptr],
        target_space: Some(space),
        user_op: None,
    }
}
fn store_inst(space: AddressSpaceId, ptr: Varnode, val: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Store,
        output: None,
        inputs: vec![c(u64::from(space.0), 4), ptr, val],
        target_space: Some(space),
        user_op: None,
    }
}
fn callother(uid: u32, output: Option<Varnode>, mut args: Vec<Varnode>) -> PcodeInst {
    args.insert(0, c(u64::from(uid), 4));
    PcodeInst {
        op: PcodeOp::CallOther,
        output,
        inputs: args,
        target_space: None,
        user_op: Some(UserOpId(uid)),
    }
}

fn setup_emu(dec: TableDecoder, code: &[u8]) -> Emulator {
    let mut emu = Emulator::new(Arc::new(dec), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x4000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), code, true)
        .expect("write code");
    emu.set_pc(Address::new(RAM, 0x1000));
    emu
}

#[test]
fn value_alu_across_edge_widths() {
    for width in [1u8, 2, 4, 8, 16, 64] {
        let bits = u32::from(width) * 8;
        let zero = Value::zero(width);
        let one = Value::from_u64(1, width);
        let max = zero.bitnot();
        let mut int_min = Value::zero(width);
        int_min.set_bit(bits - 1, true);
        let int_max = int_min.bitnot();

        // Carry & add
        let (sum, carry) = max.add_with_carry(&one);
        assert_eq!(sum, zero);
        assert!(carry);
        assert!(!max.scarry(&one));
        assert!(int_max.scarry(&one));
        assert!(int_min.scarry(&int_min));
        assert!(!int_max.scarry(&zero));

        // Borrow & sub
        let (diff, borrow) = zero.sub_with_borrow(&one);
        assert_eq!(diff, max);
        assert!(borrow);
        assert!(int_min.sborrow(&one));
        assert!(int_max.sborrow(&max));
        assert!(!zero.sborrow(&one));

        // Shifts at edge amounts: 0, 1, bits-1, bits, bits+1
        assert_eq!(one.shl(&Value::from_u64(0, 4)), one);
        assert_eq!(one.shl(&Value::from_u64(u64::from(bits - 1), 4)), int_min);
        assert_eq!(one.shl(&Value::from_u64(u64::from(bits), 4)), zero);
        assert_eq!(one.shl(&Value::from_u64(u64::from(bits + 7), 4)), zero);
        assert_eq!(int_min.lshr(&Value::from_u64(u64::from(bits - 1), 4)), one);
        assert_eq!(int_min.lshr(&Value::from_u64(u64::from(bits), 4)), zero);
        assert_eq!(int_min.ashr(&Value::from_u64(u64::from(bits - 1), 4)), max);
        assert_eq!(int_min.ashr(&Value::from_u64(u64::from(bits), 4)), max);
        assert_eq!(int_max.ashr(&Value::from_u64(u64::from(bits), 4)), zero);

        // Division / remainder edge cases
        assert!(one.udiv_rem(&zero).is_none());
        assert!(one.sdiv_rem(&zero).is_none());
        assert!(int_min.sdiv_rem(&max).is_none()); // INT_MIN / -1
        let (uq, ur) = max.udiv_rem(&Value::from_u64(3, width)).expect("udiv");
        assert_eq!(
            uq.wrapping_mul(&Value::from_u64(3, width))
                .wrapping_add(&ur),
            max
        );

        let neg7 = Value::from_u64(7, width).wrapping_neg();
        let (sq, sr) = neg7.sdiv_rem(&Value::from_u64(3, width)).expect("sdiv");
        assert_eq!(sq, Value::from_u64(2, width).wrapping_neg());
        assert_eq!(sr, max);

        // Comparisons
        assert!(int_min.cmp_signed(&int_max).is_lt());
        assert!(int_min.cmp_unsigned(&int_max).is_gt());

        // PopCount & LzCount
        assert_eq!(max.popcount(4).as_u64(), u64::from(bits));
        assert_eq!(zero.popcount(4).as_u64(), 0);
        assert_eq!(zero.lzcount(4).as_u64(), u64::from(bits));
        assert_eq!(int_min.lzcount(4).as_u64(), 0);
        assert_eq!(one.lzcount(4).as_u64(), u64::from(bits - 1));

        // ZExt / SExt from 1 byte
        let byte_neg = Value::from_u64(0x80, 1);
        assert_eq!(byte_neg.zext(width), Value::from_u64(0x80, width));
        let sext_expected = Value::from_i128(-128, width);
        assert_eq!(byte_neg.sext(width), sext_expected);
    }

    // 64-byte multiply & big-endian roundtrip
    let a = Value::from_u128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210, 64);
    let b = Value::from_u64(0x1_0000_0001, 64);
    let prod = a.wrapping_mul(&b);
    let (q, rem) = prod.udiv_rem(&b).expect("64B div");
    assert_eq!(q, a);
    assert!(rem.is_zero());

    let mut be = [0u8; 4];
    Value::from_u64(0x1234_5678, 4).write_guest_bytes(&mut be, Endianness::Big);
    assert_eq!(be, [0x12, 0x34, 0x56, 0x78]);
    let back = Value::from_guest_bytes(&be, Endianness::Big).expect("be");
    assert_eq!(back.as_u64(), 0x1234_5678);

    // Piece / SubPiece / Insert / ZPull / SPull
    let hi = Value::from_u64(0xaa, 1);
    let lo = Value::from_u64(0xbb, 1);
    let cat = Value::piece(&hi, &lo, 2);
    assert_eq!(cat.as_u64(), 0xaabb);
    assert_eq!(cat.subpiece(1, 1).as_u64(), 0xaa);
    assert_eq!(cat.zpull_bits(4, 8, 2).as_u64(), 0x00ab);
    assert_eq!(cat.spull_bits(4, 8, 2).as_u64(), 0xffab);
    assert_eq!(
        cat.insert_bits(&Value::from_u64(0x55, 1), 4, 8).as_u64(),
        0xa55b
    );
}

#[test]
fn float_ops_strict_and_fast() {
    let mut cfg = FpConfig::default();

    // f64 add, sub, mul, div, sqrt, comparisons
    let two = Value::from_u64(2.0f64.to_bits(), 8);
    let three = Value::from_u64(3.0f64.to_bits(), 8);
    let res = eval_float_op(PcodeOp::FloatAdd, &[two, three], 8, &mut cfg).expect("add");
    assert_eq!(res.fidelity, ExecutionFidelity::Architectural);
    assert_eq!(f64::from_bits(res.value.as_u64()), 5.0);

    let nine = Value::from_u64(9.0f64.to_bits(), 8);
    let sq = eval_float_op(PcodeOp::FloatSqrt, &[nine], 8, &mut cfg).expect("sqrt");
    assert_eq!(f64::from_bits(sq.value.as_u64()), 3.0);

    let sq2 = eval_float_op(PcodeOp::FloatSqrt, &[two], 8, &mut cfg).expect("sqrt2");
    assert_eq!(sq2.value.as_u64(), 2.0f64.sqrt().to_bits());

    // f32 rounding modes (1.0 + 1e-10 rounds up under TowardPositive)
    let mut cfg_up = FpConfig {
        rounding_mode: RoundingMode::TowardPositive,
        ..FpConfig::default()
    };
    let one32 = Value::from_u64(u64::from(1.0f32.to_bits()), 4);
    let tiny32 = Value::from_u64(1, 4); // smallest subnormal
    let sum_up = eval_float_op(PcodeOp::FloatAdd, &[one32, tiny32], 4, &mut cfg_up).expect("up");
    assert_eq!(sum_up.value.as_u64(), u64::from(1.0f32.next_up().to_bits()));
    assert!(cfg_up.flags.contains(FpFlags::INEXACT));

    // f16 (0x3c00 = 1.0, 0x4000 = 2.0 -> 0x4200 = 3.0)
    let h1 = Value::from_u64(0x3c00, 2);
    let h2 = Value::from_u64(0x4000, 2);
    let h3 = eval_float_op(PcodeOp::FloatAdd, &[h1, h2], 2, &mut cfg).expect("f16");
    assert_eq!(h3.value.as_u64(), 0x4200);
    let h3_as_f64 =
        eval_float_op(PcodeOp::FloatFloat2Float, &[h3.value], 8, &mut cfg).expect("conv");
    assert_eq!(f64::from_bits(h3_as_f64.value.as_u64()), 3.0);

    // f80 (x87 80-bit extended): convert 2.0 -> f80 -> sqrt -> f64 (preserves >53-bit precision)
    let x80_2 = eval_float_op(PcodeOp::FloatFloat2Float, &[two], 10, &mut cfg).expect("f80");
    let x80_sq = eval_float_op(PcodeOp::FloatSqrt, &[x80_2.value], 10, &mut cfg).expect("f80 sqrt");
    let back64 =
        eval_float_op(PcodeOp::FloatFloat2Float, &[x80_sq.value], 8, &mut cfg).expect("back");
    assert_eq!(back64.value.as_u64(), 2.0f64.sqrt().to_bits());

    // Signed Int2Float & FloatTrunc & Ceil/Floor/Round & NaN
    let neg5 = Value::from_i128(-5, 4);
    let fneg5 = eval_float_op(PcodeOp::FloatInt2Float, &[neg5], 8, &mut cfg).expect("i2f");
    assert_eq!(f64::from_bits(fneg5.value.as_u64()), -5.0);

    let frac = Value::from_u64(2.75f64.to_bits(), 8);
    let tr = eval_float_op(PcodeOp::FloatTrunc, &[frac], 8, &mut cfg).expect("trunc");
    assert_eq!(tr.value.as_i64_signed(), 2);
    let cl = eval_float_op(PcodeOp::FloatCeil, &[frac], 8, &mut cfg).expect("ceil");
    assert_eq!(f64::from_bits(cl.value.as_u64()), 3.0);
    let fl = eval_float_op(PcodeOp::FloatFloor, &[frac], 8, &mut cfg).expect("floor");
    assert_eq!(f64::from_bits(fl.value.as_u64()), 2.0);
    let half = Value::from_u64(2.5f64.to_bits(), 8);
    let rne = eval_float_op(PcodeOp::FloatRound, &[half], 8, &mut cfg).expect("rne");
    assert_eq!(f64::from_bits(rne.value.as_u64()), 2.0);
    let mut cfg_away = FpConfig {
        rounding_mode: RoundingMode::NearestTiesToAway,
        ..FpConfig::default()
    };
    let rmm = eval_float_op(PcodeOp::FloatRound, &[half], 8, &mut cfg_away).expect("rmm");
    assert_eq!(f64::from_bits(rmm.value.as_u64()), 3.0);

    let nan = Value::from_u64(f64::NAN.to_bits(), 8);
    let is_nan = eval_float_op(PcodeOp::FloatNaN, &[nan], 1, &mut cfg).expect("nan");
    assert_eq!(is_nan.value.as_u64(), 1);
    let eq_nan = eval_float_op(PcodeOp::FloatEqual, &[nan, nan], 1, &mut cfg).expect("eq nan");
    assert_eq!(eq_nan.value.as_u64(), 0);
    let ne_nan = eval_float_op(PcodeOp::FloatNotEqual, &[nan, nan], 1, &mut cfg).expect("ne nan");
    assert_eq!(ne_nan.value.as_u64(), 1);

    // Fast behavioral path
    let mut fast_cfg = FpConfig {
        strict_softfloat: false,
        ..FpConfig::default()
    };
    let fast = eval_float_op(PcodeOp::FloatMult, &[two, three], 8, &mut fast_cfg).expect("fast");
    assert_eq!(fast.fidelity, ExecutionFidelity::Behavioral);
    assert_eq!(f64::from_bits(fast.value.as_u64()), 6.0);
}

#[test]
fn softmmu_cow_snapshots_smc_and_wordsize() {
    let mut mmu = SoftMmu::new();
    assert_eq!(mmu.tlb_entries(), DEFAULT_TLB_ENTRIES);

    // Map 128 MiB via shared zero-page deduplication (tiny RSS, fast).
    mmu.map_range(
        Address::new(RAM, 0x1000_0000),
        128 * 1024 * 1024,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map 128M");
    let snap = mmu.snapshot();
    let epoch_after_snap = mmu.tlb_epoch();

    // Dirty 16 scattered pages.
    for i in 0..16u64 {
        let addr = Address::new(RAM, 0x1000_0000 + i * 0x40_0000 + 17);
        mmu.write_bytes(addr, &[0xde, 0xad]).expect("write");
    }
    let mut buf = [0u8; 2];
    mmu.read_bytes(Address::new(RAM, 0x1000_0011), &mut buf)
        .expect("read");
    assert_eq!(buf, [0xde, 0xad]);

    mmu.restore(&snap);
    assert!(mmu.tlb_epoch() > epoch_after_snap);
    mmu.read_bytes(Address::new(RAM, 0x1000_0011), &mut buf)
        .expect("read after restore");
    assert_eq!(buf, [0, 0]);

    // DirtyLog O(dirty_pages) restore.
    mmu.begin_dirty_log();
    for i in 0..8u64 {
        mmu.write_int(
            Address::new(RAM, 0x1000_0000 + i * 0x1000),
            0x55aa,
            2,
            Endianness::Little,
        )
        .expect("dirty write");
    }
    assert_eq!(mmu.dirty_log().len(), 8);
    let restored = mmu.restore_dirty(false);
    assert_eq!(restored, 8);
    assert_eq!(
        mmu.read_int(Address::new(RAM, 0x1000_0000), 2, Endianness::Little)
            .expect("r"),
        0
    );

    // SMC: idempotent write MUST NOT trigger; mutating write MUST trigger.
    let code_addr = Address::new(RAM, 0x1000_0000);
    mmu.write_bytes(code_addr, &[0x90, 0x90, 0x90, 0x90])
        .expect("w");
    mmu.mark_code_range(code_addr, 4).expect("mark");
    mmu.write_bytes(code_addr, &[0x90, 0x90])
        .expect("idempotent");
    assert!(!mmu.has_smc_events());
    mmu.write_bytes(Address::new(RAM, 0x1000_0001), &[0xcc])
        .expect("mutate");
    let events = mmu.drain_smc_events();
    assert_eq!(
        events,
        vec![AddrRange {
            space: RAM,
            start: 0x1000_0001,
            end: 0x1000_0002
        }]
    );

    // Strict W^X
    mmu.set_strict_wx(true);
    let wx = mmu.map_range(Address::new(RAM, 0x2000_0000), 0x1000, PagePerm::RWX);
    assert_eq!(
        wx,
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, 0x2000_0000),
            kind: MemFaultKind::WxViolation
        })
    );
    mmu.set_strict_wx(false);

    // Word-addressed space (wordsize = 8, like RISC-V csreg).
    mmu.map_range(
        Address::new(CSREG, 0),
        0x8000,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map csreg");
    mmu.write_space_bytes(CSREG, 0x300, 8, &0x1234_5678u64.to_le_bytes())
        .expect("write csr");
    let mut csr_raw = [0u8; 8];
    mmu.read_bytes(Address::new(CSREG, 0x300 * 8), &mut csr_raw)
        .expect("raw csr");
    assert_eq!(u64::from_le_bytes(csr_raw), 0x1234_5678);

    // fast_page_read / fast_page_write
    assert!(mmu.fast_page_read(RAM, 0x1000_0000 >> 12).is_some());
    // Page 0x1000_0000 has IN_CODE_CACHE, so fast_page_write must return None.
    assert!(mmu.fast_page_write(RAM, 0x1000_0000 >> 12).is_none());
    // Page 0x1000_1000 is clean RW -> fast_page_write returns Some.
    assert!(mmu.fast_page_write(RAM, 0x1000_1000 >> 12).is_some());

    // Host snapshot file save/load roundtrip (using a compact 16 KiB SoftMmu).
    #[cfg(not(target_arch = "wasm32"))]
    {
        let tmp = std::env::temp_dir().join("gndli_emu_snap_test.bin");
        let mut small = SoftMmu::new();
        small
            .map_range(
                Address::new(RAM, 0x1000),
                0x4000,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map small");
        small
            .write_bytes(Address::new(RAM, 0x1000), b"hello")
            .expect("w2");
        let s2 = small.snapshot();
        SoftMmu::save_snapshot_file(&s2, &tmp).expect("save");
        let loaded = SoftMmu::load_snapshot_file(&tmp).expect("load");
        let mut mmu2 = SoftMmu::new();
        mmu2.restore(&loaded);
        let mut hbuf = [0u8; 5];
        mmu2.read_bytes(Address::new(RAM, 0x1000), &mut hbuf)
            .expect("r2");
        assert_eq!(&hbuf, b"hello");
        let _rm = std::fs::remove_file(&tmp);
    }
}

#[test]
fn atomic_fault_rollback_and_rep_budget() {
    let mut dec = TableDecoder::new(mock_isa_info(ArchId::X86_64, Endianness::Little));
    // Opcode 0x01: mutate R0, write valid memory [0x2000], then fault storing [0x9999_0000].
    dec.insert(
        0x01,
        vec![
            inst(PcodeOp::Copy, Some(r(0, 8)), vec![c(0xdead, 8)]),
            store_inst(RAM, c(0x2000, 8), c(0xbeef, 8)),
            store_inst(RAM, c(0x9999_0000, 8), c(0x1111, 8)),
        ],
    );
    // Opcode 0x02: signed INT_MIN / -1 after mutating R0.
    dec.insert(
        0x02,
        vec![
            inst(PcodeOp::Copy, Some(r(0, 8)), vec![c(0x7777, 8)]),
            inst(
                PcodeOp::IntSDiv,
                Some(r(8, 8)),
                vec![c(1u64 << 63, 8), c(u64::MAX, 8)],
            ),
        ],
    );
    // Opcode 0x03: unmodeled userop 0 after mutating R0.
    dec.insert(
        0x03,
        vec![
            inst(PcodeOp::Copy, Some(r(0, 8)), vec![c(0x8888, 8)]),
            callother(0, None, vec![]),
        ],
    );
    // Opcode 0x04: REP-style loop: if R0 == 0 goto inst_next; R0 -= 1; store byte; goto inst_start.
    dec.insert(
        0x04,
        vec![
            inst(PcodeOp::IntEqual, Some(u(0, 1)), vec![r(0, 8), c(0, 8)]),
            inst(PcodeOp::CBranch, None, vec![c(6, 4), u(0, 1)]), // delta +6 -> idx 7 (op_count)
            inst(PcodeOp::Copy, Some(u(8, 8)), vec![r(8, 8)]),
            inst(PcodeOp::IntSub, Some(r(0, 8)), vec![r(0, 8), c(1, 8)]),
            inst(PcodeOp::IntAdd, Some(r(8, 8)), vec![r(8, 8), c(1, 8)]),
            store_inst(RAM, u(8, 8), c(0xaa, 1)),
            inst(PcodeOp::Branch, None, vec![c((-6i64) as u64, 4)]), // back to idx 0
        ],
    );
    // Opcode 0x05: write to zero reg ignored (when arch is Riscv64).
    let mut emu = setup_emu(dec, &[0x01, 0x02, 0x03, 0x04]);
    emu.set_reg("R0", 0x1234).expect("set");
    emu.mmu_mut()
        .write_int(Address::new(RAM, 0x2000), 0xaaaa, 8, Endianness::Little)
        .expect("init");

    // 1. Mid-instruction store fault rolls back R0, [0x2000], and PC.
    let exit = emu.step_insn();
    assert_eq!(
        exit,
        EmuExit::MemFault {
            addr: Address::new(RAM, 0x9999_0000),
            kind: MemFaultKind::Unmapped
        }
    );
    assert_eq!(emu.get_reg("R0").expect("r0"), 0x1234);
    assert_eq!(
        emu.mmu_mut()
            .read_int(Address::new(RAM, 0x2000), 8, Endianness::Little)
            .expect("mem"),
        0xaaaa
    );
    assert_eq!(emu.pc(), Address::new(RAM, 0x1000));

    // 2. INT_MIN / -1 rolls back R0.
    emu.set_pc(Address::new(RAM, 0x1001));
    assert_eq!(
        emu.step_insn(),
        EmuExit::DivideByZero {
            addr: Address::new(RAM, 0x1001)
        }
    );
    assert_eq!(emu.get_reg("R0").expect("r0"), 0x1234);

    // 3. Unmodeled userop rolls back R0.
    emu.set_pc(Address::new(RAM, 0x1002));
    assert_eq!(
        emu.step_insn(),
        EmuExit::UnmodeledOp {
            user_op: UserOpId(0),
            name: "unmodeled_magic".into(),
            addr: Address::new(RAM, 0x1002)
        }
    );
    assert_eq!(emu.get_reg("R0").expect("r0"), 0x1234);

    // 4. REP with huge RCX stops at StepLimit without hanging; REP crossing unmapped page rolls back failing iteration.
    emu.set_pc(Address::new(RAM, 0x1003));
    emu.set_reg("R0", u128::from(u64::MAX)).expect("r0");
    emu.set_reg("R1", 0x2000).expect("r1");
    assert_eq!(emu.run(5), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("r0"), u128::from(u64::MAX - 5));
    assert_eq!(emu.get_reg("R1").expect("r1"), 0x2005);
    assert_eq!(emu.pc(), Address::new(RAM, 0x1003));

    // Mapped [0x1000, 0x5000); start at 0x4ffe with count 10 -> 2 succeed, 3rd faults at 0x5000!
    emu.set_reg("R0", 10).expect("r0");
    emu.set_reg("R1", 0x4ffe).expect("r1");
    let rep_exit = emu.run(100);
    assert_eq!(
        rep_exit,
        EmuExit::MemFault {
            addr: Address::new(RAM, 0x5000),
            kind: MemFaultKind::Unmapped
        }
    );
    assert_eq!(emu.get_reg("R0").expect("r0"), 8);
    assert_eq!(emu.get_reg("R1").expect("r1"), 0x5000);
}

#[test]
fn exclusive_monitor_and_zero_reg() {
    let mut dec = TableDecoder::new(mock_isa_info(ArchId::Riscv64, Endianness::Little));
    dec.insert(0x01, vec![callother(3, None, vec![c(0x2000, 8)])]); // ExclusiveAccess
    dec.insert(0x02, vec![callother(4, Some(r(0, 8)), vec![c(0x2000, 8)])]); // hasExclusiveAccess
    dec.insert(0x03, vec![store_inst(RAM, c(0x2008, 8), c(1, 1))]); // store inside 64B granule
    dec.insert(
        0x04,
        vec![
            inst(PcodeOp::Copy, Some(r(160, 8)), vec![c(0x1234, 8)]), // write to RV zero reg
            inst(PcodeOp::Copy, Some(r(0, 8)), vec![r(160, 8)]),
        ],
    );
    let mut emu = setup_emu(dec, &[0x01, 0x02, 0x01, 0x03, 0x02, 0x04]);
    assert_eq!(emu.run(2), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("r0"), 1); // succeeded
    assert_eq!(emu.run(3), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("r0"), 0); // invalidated by intervening store
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("R0").expect("r0"), 0); // hardwired zero
}

#[test]
fn sanitizers_msan_asan_and_shadow_stack() {
    // MSan-lite
    let mut dec = TableDecoder::new(mock_isa_info(ArchId::X86_64, Endianness::Little));
    dec.insert(0x01, vec![load_inst(RAM, r(0, 8), c(0x6000, 8))]);
    let cfg = EmulatorConfig {
        sanitizers: SanitizerConfig {
            msan_uninit: true,
            asan_heap: true,
            shadow_call_stack: true,
            ..SanitizerConfig::default()
        },
        ..EmulatorConfig::default()
    };
    let mut emu = Emulator::new(Arc::new(dec), cfg);
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("code");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x01], true)
        .expect("w");
    emu.mmu_mut()
        .map_range(Address::new(RAM, 0x6000), 0x1000, PagePerm::RW)
        .expect("uninit");
    MsanLite::set_enabled(emu.mmu_mut(), true);
    emu.set_pc(Address::new(RAM, 0x1000));
    assert!(matches!(
        emu.step_insn(),
        EmuExit::SanitizerTrap {
            kind: SanitizerKind::MsanUninit,
            ..
        }
    ));

    // ASan-lite OOB + UAF + double-free
    let mut asan = AsanLite::new(RAM, 0x3000_0000, 0x10_0000, 16, 4);
    let ptr = asan.alloc(emu.mmu_mut(), 32, 16).expect("alloc");
    let oob = asan.classify_fault(Address::new(RAM, ptr + 32));
    assert!(matches!(oob, Some((SanitizerKind::AsanOutOfBounds, _))));
    asan.free(emu.mmu_mut(), ptr, Address::new(RAM, 0x1000))
        .expect("free");
    let uaf = asan.classify_fault(Address::new(RAM, ptr + 4));
    assert!(matches!(uaf, Some((SanitizerKind::AsanUseAfterFree, _))));
    let dbl = asan.free(emu.mmu_mut(), ptr, Address::new(RAM, 0x1000));
    assert!(matches!(
        dbl,
        Err(EmuExit::SanitizerTrap {
            kind: SanitizerKind::AsanDoubleFree,
            ..
        })
    ));

    // Shadow call stack mismatch
    let mut dec2 = TableDecoder::new(mock_isa_info(ArchId::X86_64, Endianness::Little));
    dec2.insert(
        0x10,
        vec![inst(
            PcodeOp::Call,
            None,
            vec![Varnode {
                space: RAM,
                offset: 0x1002,
                size: 8,
            }],
        )],
    );
    dec2.insert(0x11, vec![inst(PcodeOp::Return, None, vec![c(0xdead, 8)])]);
    let mut emu2 = Emulator::new(Arc::new(dec2), cfg);
    emu2.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu2.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x10, 0x00, 0x11], true)
        .expect("w");
    emu2.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(emu2.step_insn(), EmuExit::StepLimit); // call -> 0x1002, pushed 0x1001
    assert!(matches!(
        emu2.step_insn(),
        EmuExit::SanitizerTrap {
            kind: SanitizerKind::ShadowStackMismatch,
            ..
        }
    ));
}

#[test]
fn ttd_record_seek_reverse_and_tamper_reject() {
    struct SeqNondet(u64);
    impl NondetSource for SeqNondet {
        fn next_rdtsc(&mut self, _icount: u64) -> Result<u64, String> {
            self.0 += 17;
            Ok(self.0)
        }
        fn next_random(&mut self, _icount: u64, buf: &mut [u8]) -> Result<(), String> {
            for b in buf {
                self.0 = self.0.wrapping_add(31);
                *b = self.0 as u8;
            }
            Ok(())
        }
        fn next_mmio_read(
            &mut self,
            _icount: u64,
            _space: AddressSpaceId,
            _addr: u64,
            buf: &mut [u8],
        ) -> Result<(), String> {
            buf.fill(0x5a);
            Ok(())
        }
    }

    let mut dec = TableDecoder::new(mock_isa_info(ArchId::X86_64, Endianness::Little));
    // 0x01: R0 = rdtsc(); R1 += R0;
    dec.insert(
        0x01,
        vec![
            callother(2, Some(r(0, 8)), vec![]),
            inst(PcodeOp::IntAdd, Some(r(8, 8)), vec![r(8, 8), r(0, 8)]),
        ],
    );
    // 0x02: store R1 to [0x2000]
    dec.insert(0x02, vec![store_inst(RAM, c(0x2000, 8), r(8, 8))]);
    let code = [0x01, 0x01, 0x02, 0x01, 0x01, 0x02, 0x01, 0x01];
    let mut emu = setup_emu(dec, &code);
    emu.swap_nondet_source(Some(Box::new(SeqNondet(100))));

    // Capture golden digests by running via TtdSession (checkpoint every 3 insns).
    let init = emu.snapshot();
    let mut ttd = TtdSession::new(init, 3);
    assert_eq!(ttd.record_run(&mut emu, 8), EmuExit::StepLimit);
    assert_eq!(ttd.cursor().icount, 8);
    assert!(ttd.checkpoint_count() >= 3);
    assert_eq!(ttd.log().len(), 6);

    // Log serialization + 1-byte tamper detection.
    let mut wire = ttd.log().to_bytes().expect("encode");
    assert_eq!(TtdLog::from_bytes(&wire).expect("decode"), *ttd.log());
    let last = wire.len() - 1;
    wire[last] ^= 0x01;
    assert!(matches!(
        TtdLog::from_bytes(&wire),
        Err(EmuError::TtdCorrupt(_))
    ));

    // Record exact digests at icount 0..=8 via seek.
    let mut digests = Vec::new();
    for i in 0..=8u64 {
        ttd.seek(&mut emu, TtdCursor::at_icount(i)).expect("seek");
        digests.push((emu.pc(), emu.get_reg("R1").expect("r1"), emu.state_digest()));
    }
    // Seek backward/forward in scrambled order -> 100% bit-exact match.
    for i in [7u64, 2, 5, 0, 8, 3, 1, 6, 4] {
        ttd.seek(&mut emu, TtdCursor::at_icount(i)).expect("seek");
        assert_eq!(emu.pc(), digests[i as usize].0);
        assert_eq!(emu.get_reg("R1").expect("r1"), digests[i as usize].1);
        assert_eq!(emu.state_digest(), digests[i as usize].2);
    }

    // reverse_step
    ttd.seek(&mut emu, TtdCursor::at_icount(6)).expect("seek 6");
    ttd.reverse_step(&mut emu, 2).expect("rstep");
    assert_eq!(emu.icount(), 4);
    assert_eq!(emu.state_digest(), digests[4].2);

    // reverse_continue to breakpoint at 0x1002
    let mut bps = BTreeSet::new();
    bps.insert(Address::new(RAM, 0x1002));
    ttd.seek(&mut emu, TtdCursor::at_icount(7)).expect("seek 7");
    let hit = ttd.reverse_continue(&mut emu, &bps).expect("rcont");
    assert_eq!(hit, Some(TtdCursor::at_icount(2)));

    // reverse_watchpoint on [0x2000] write (writes happen at icount 2 and icount 5).
    ttd.seek(&mut emu, TtdCursor::at_icount(8)).expect("seek 8");
    let wp1 = ttd
        .reverse_watchpoint(&mut emu, Address::new(RAM, 0x2000), 8, true)
        .expect("rwp1");
    assert_eq!(wp1, Some(TtdCursor::at_icount(5)));
    let wp2 = ttd
        .reverse_watchpoint(&mut emu, Address::new(RAM, 0x2000), 8, true)
        .expect("rwp2");
    assert_eq!(wp2, Some(TtdCursor::at_icount(2)));
}

#[test]
fn symbiosis_trace_commit_and_linux_user_write_exit() {
    // 1. TraceCollector -> ProgramDb
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    {
        let mut tx = db.begin();
        let seg = Segment::initialized(
            AddrRange::from_len(RAM, 0x1000, 0x100).expect("range"),
            Perms::RWX,
            ".text",
            None,
            vec![0x00u8; 0x100],
            Provenance::certain(ProvenanceKind::Loader, "test"),
        )
        .expect("seg");
        tx.add_segment(seg).expect("add");
        tx.commit().expect("commit");
    }

    let mut dec = TableDecoder::new(mock_isa_info(ArchId::X86_64, Endianness::Little));
    // 0x01: overwrite [0x1002] with 0x02 (decrypted), then indirect jump to 0x1002.
    dec.insert(
        0x01,
        vec![
            store_inst(RAM, c(0x1002, 8), c(0x02, 1)),
            inst(PcodeOp::BranchInd, None, vec![c(0x1002, 8)]),
        ],
    );
    dec.insert(0x02, vec![callother(17, None, vec![])]); // software_hlt
    let mut emu = Emulator::new(Arc::new(dec), EmulatorConfig::default());
    let view = db.view();
    emu.mmu_mut().load_from_program_view(&view).expect("load");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), &[0x01, 0x00, 0xff], true)
        .expect("w");
    emu.mmu_mut()
        .mark_code_range(Address::new(RAM, 0x1000), 4)
        .expect("mark");
    emu.set_pc(Address::new(RAM, 0x1000));

    let mut trace = TraceCollector::new();
    assert_eq!(emu.run_with_trace(10, &mut trace), EmuExit::Halted);
    let rev = trace.commit_to_program_db(&mut db).expect("commit trace");
    assert_eq!(rev.seq, 2);
    let v2 = db.view();
    assert_eq!(v2.read_u8(Address::new(RAM, 0x1002)).expect("byte"), 0x02);
    let edges = v2.indirect_edges_from(Address::new(RAM, 0x1000));
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].to, Address::new(RAM, 0x1002));
    assert_eq!(edges[0].provenance.kind, ProvenanceKind::DynamicTrace);

    // 2. LinuxUserEnv write + exit_group + arch_prctl + brk + mmap
    struct Wrap(Arc<Mutex<LinuxUserEnv>>);
    impl SyscallHandler for Wrap {
        fn handle_syscall(
            &mut self,
            cpu: &mut CpuState,
            mmu: &mut SoftMmu,
            isa: &IsaInfo,
            addr: Address,
            kind: SyscallKind,
            nondet: Option<&mut dyn NondetSource>,
        ) -> Result<Option<i32>, EmuExit> {
            self.0
                .lock()
                .expect("lock")
                .handle_syscall(cpu, mmu, isa, addr, kind, nondet)
        }
    }
    let mut dec2 = TableDecoder::new(mock_isa_info(ArchId::X86_64, Endianness::Little));
    dec2.insert(0x01, vec![callother(1, None, vec![])]); // syscall
    let mut emu2 = setup_emu(dec2, &[0x01, 0x01, 0x01]);
    emu2.mmu_mut()
        .write_bytes(Address::new(RAM, 0x2000), b"hi!\n")
        .expect("msg");
    let shared = Arc::new(Mutex::new(LinuxUserEnv::new()));
    emu2.set_syscall_handler(Some(Box::new(Wrap(Arc::clone(&shared)))));

    // write(1, 0x2000, 4)
    emu2.set_reg("RAX", 1).expect("rax");
    emu2.set_reg("RDI", 1).expect("rdi");
    emu2.set_reg("RSI", 0x2000).expect("rsi");
    emu2.set_reg("RDX", 4).expect("rdx");
    assert_eq!(emu2.step_insn(), EmuExit::StepLimit);
    assert_eq!(emu2.get_reg("RAX").expect("ret"), 4);

    // arch_prctl(ARCH_SET_FS, 0x7000)
    emu2.set_reg("RAX", 158).expect("rax");
    emu2.set_reg("RDI", 0x1002).expect("rdi");
    emu2.set_reg("RSI", 0x7000).expect("rsi");
    assert_eq!(emu2.step_insn(), EmuExit::StepLimit);
    assert_eq!(emu2.cpu().seg_bases.fs_base, 0x7000);
    assert_eq!(emu2.get_reg("FS_OFFSET").expect("fs"), 0x7000);

    // exit_group(42)
    emu2.set_reg("RAX", 231).expect("rax");
    emu2.set_reg("RDI", 42).expect("rdi");
    assert_eq!(emu2.step_insn(), EmuExit::SyscallExit(42));
    assert_eq!(shared.lock().expect("lock").stdout(), b"hi!\n");
}
