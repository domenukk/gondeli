// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-6B JIT soundness, partitioning, MRU TLB, inline taint, SIMD `CALLOTHER`, and x86
//! `DIV`/`IDIV` regression tests.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::Arc;

use cit::{BranchPatchKind, SlabPoolClass};
use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, MmuMode, ShadowTagMode, Varnode,
};
use gndli_emu::{
    EmuExit, Emulator, EmulatorConfig, MemFaultKind, PagePerm, PhysReadCallback, PhysWriteCallback,
    VaAccess, VaTranslation, VaTranslator,
};
use gndli_jit::{
    BlockKey, ChainExit, ExecTier, INTERCEPT_CALLOTHER, InsertBlockSpec, JitCodeCache, JitConfig,
    JitEngine, JitStats, TierPolicy,
};
use gndli_sleigh::{
    ContextFieldDef, ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef,
    RegisterMap, SleighError, SpaceDef, UserOpId,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);
const AUX_SP: AddressSpaceId = AddressSpaceId(4);

const R_A: u64 = 0;
const R_B: u64 = 16;
const R_C: u64 = 32;
const R_D: u64 = 48;
const R_PC: u64 = 64;

const CODE_BASE: u64 = 0x0001_0000;
const DATA_BASE: u64 = 0x0002_0000;
const RO_BASE: u64 = 0x0003_0000;

const fn r(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset,
        size,
    }
}
const fn c(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset,
        size,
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
fn pi_load(dst: Varnode, addr: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Load,
        output: Some(dst),
        inputs: vec![c(u64::from(RAM_SP.0), 8), addr],
        target_space: Some(RAM_SP),
        user_op: None,
    }
}
fn pi_store(space: AddressSpaceId, addr: Varnode, val: Varnode) -> PcodeInst {
    PcodeInst {
        op: PcodeOp::Store,
        output: None,
        inputs: vec![c(u64::from(space.0), 8), addr, val],
        target_space: Some(space),
        user_op: None,
    }
}
fn pi_callother(uid: u32, output: Option<Varnode>, mut args: Vec<Varnode>) -> PcodeInst {
    let mut inputs = vec![c(u64::from(uid), 4)];
    inputs.append(&mut args);
    PcodeInst {
        op: PcodeOp::CallOther,
        output,
        inputs,
        target_space: None,
        user_op: Some(UserOpId(uid)),
    }
}

struct TableDecoder {
    info: Arc<IsaInfo>,
    insts: BTreeMap<u64, DecodedInst>,
    digest: [u8; 32],
}

impl Decoder for TableDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }
    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let mut d = self
            .insts
            .get(&addr.offset)
            .cloned()
            .ok_or_else(|| SleighError::Compile(format!("missing inst at {addr}")))?;
        if bytes.first() == Some(&0xEE) {
            d.ops = vec![pi(PcodeOp::Copy, Some(r(R_A, 8)), vec![c(0xCAFE, 8)])];
        }
        d.addr = addr;
        d.next_context = ctx;
        Ok(d)
    }
}

fn make_info(arch: ArchId, userops: &[&str]) -> Arc<IsaInfo> {
    let spaces = vec![
        SpaceDef {
            id: CONST_SP,
            name: "const".to_string(),
            kind: AddressSpaceKind::Constant,
            addr_bytes: 8,
            wordsize: 1,
            is_default: false,
            big_endian: false,
        },
        SpaceDef {
            id: RAM_SP,
            name: "ram".to_string(),
            kind: AddressSpaceKind::Ram,
            addr_bytes: 8,
            wordsize: 1,
            is_default: true,
            big_endian: false,
        },
        SpaceDef {
            id: REG_SP,
            name: "register".to_string(),
            kind: AddressSpaceKind::Register,
            addr_bytes: 4,
            wordsize: 1,
            is_default: false,
            big_endian: false,
        },
        SpaceDef {
            id: UNIQ_SP,
            name: "unique".to_string(),
            kind: AddressSpaceKind::Unique,
            addr_bytes: 4,
            wordsize: 1,
            is_default: false,
            big_endian: false,
        },
        SpaceDef {
            id: AUX_SP,
            name: "aux".to_string(),
            kind: AddressSpaceKind::Ram,
            addr_bytes: 8,
            wordsize: 1,
            is_default: false,
            big_endian: false,
        },
    ];
    let regs = RegisterMap::new(
        REG_SP,
        vec![
            RegisterDef {
                name: "A".to_string(),
                offset: R_A,
                size: 8,
            },
            RegisterDef {
                name: "A_HI".to_string(),
                offset: R_A + 8,
                size: 8,
            },
            RegisterDef {
                name: "B".to_string(),
                offset: R_B,
                size: 8,
            },
            RegisterDef {
                name: "B_HI".to_string(),
                offset: R_B + 8,
                size: 8,
            },
            RegisterDef {
                name: "C".to_string(),
                offset: R_C,
                size: 8,
            },
            RegisterDef {
                name: "C_HI".to_string(),
                offset: R_C + 8,
                size: 8,
            },
            RegisterDef {
                name: "D".to_string(),
                offset: R_D,
                size: 8,
            },
            RegisterDef {
                name: "D_HI".to_string(),
                offset: R_D + 8,
                size: 8,
            },
            RegisterDef {
                name: "PC".to_string(),
                offset: R_PC,
                size: 8,
            },
        ],
    );
    Arc::new(IsaInfo {
        language_id: "w6b:LE:64:default".to_string(),
        arch,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces,
        default_space: RAM_SP,
        const_space: CONST_SP,
        unique_space: UNIQ_SP,
        register_space: REG_SP,
        registers: regs,
        user_ops: userops.iter().map(|s| (*s).to_string()).collect(),
        context_fields: Vec::<ContextFieldDef>::new(),
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        program_counter: Some("PC".to_string()),
        stack_pointer: None,
        max_inst_len: 15,
        unique_base: 0x100,
        unique_mask: 0,
    })
}

fn inst(pc: u64, mnem: &str, ops: Vec<PcodeInst>) -> DecodedInst {
    DecodedInst {
        addr: Address::new(RAM_SP, pc),
        len: 4,
        mnemonic: mnem.to_string(),
        operands_text: String::new(),
        ops,
        delay_slot_bytes: 0,
        next_context: ContextState::ZERO,
        context_commits: Vec::new(),
    }
}

fn eager_t2_cfg() -> JitConfig {
    JitConfig {
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 1,
        },
        enable_t1: false,
        enable_t2: true,
        enable_chaining: true,
        ..JitConfig::default()
    }
}

#[test]
fn enable_host_pc_map_defaults_false_and_opts_in() {
    let def = JitConfig::default();
    assert!(!def.enable_host_pc_map);
    assert!(def.single_vcpu);
    let c_off = JitCodeCache::new(&def, None).expect("cache off");
    assert!(c_off.pc_map().is_none());
    assert!(!c_off.has_host_pc_map());
    let c_on = JitCodeCache::new(
        &JitConfig {
            enable_host_pc_map: true,
            ..def
        },
        None,
    )
    .expect("cache on");
    assert!(c_on.has_host_pc_map());
    if c_on.arena().window_info().is_some_and(|w| w.base_addr != 0) {
        assert!(c_on.pc_map().is_some());
    }
}

#[test]
fn cross_thread_code_cache_mutations_and_cross_ctx_promotion_unchain() {
    let cfg = JitConfig {
        arena_bytes: 8 * 1024 * 1024,
        slab_bytes: 64 * 1024,
        enable_chaining: true,
        enable_single_executor_opt: true,
        enable_host_pc_map: false,
        ..JitConfig::default()
    };
    let cache = JitCodeCache::new(&cfg, None).expect("cache");
    let cache = std::thread::spawn(move || {
        let mut cache = cache;
        let mut stats = JitStats::default();
        let digest = [0x11u8; 32];
        let ctx0 = ContextState::ZERO;
        let mut ctx1 = ContextState::ZERO;
        ctx1.words[0] = 1;

        let alloc_nop = |c: &mut JitCodeCache, s: &mut JitStats, tier: ExecTier| {
            c.alloc_slot(32, tier, SlabPoolClass::Cold, s, |dst, _| {
                // `mov eax, 0; ret` plus patchable jmp rel32 at offset 16.
                dst.fill(0x90);
                dst[0..5].copy_from_slice(&[0xB8, 0, 0, 0, 0]);
                dst[5] = 0xC3;
                dst[15] = 0xE9;
                Ok(())
            })
            .expect("alloc")
            .0
        };
        let patch_kind = if cfg!(target_arch = "aarch64") {
            BranchPatchKind::Aarch64Branch26
        } else {
            BranchPatchKind::X86Rel32
        };

        let k_target = BlockKey::new(0x2000, ctx1, &digest);
        let s_target_t1 = alloc_nop(&mut cache, &mut stats, ExecTier::Tier1);
        cache
            .insert_block(
                InsertBlockSpec {
                    key: k_target,
                    tier: ExecTier::Tier1,
                    byte_len: 4,
                    insn_count: 1,
                    pcode_ops: 1,
                    min_regs_bytes: 0,
                    min_unique_bytes: 0,
                    slot: s_target_t1,
                    trap_sites: Vec::new(),
                    hook_site: None,
                    chain_exits: Vec::new(),
                    extra_ranges: Vec::new(),
                },
                &mut stats,
            )
            .expect("insert target t1");

        let k_cross = BlockKey::new(0x1000, ctx0, &digest);
        let s_cross = alloc_nop(&mut cache, &mut stats, ExecTier::Tier1);
        cache
            .insert_block(
                InsertBlockSpec {
                    key: k_cross,
                    tier: ExecTier::Tier1,
                    byte_len: 4,
                    insn_count: 1,
                    pcode_ops: 1,
                    min_regs_bytes: 0,
                    min_unique_bytes: 0,
                    slot: s_cross,
                    trap_sites: Vec::new(),
                    hook_site: None,
                    chain_exits: vec![ChainExit {
                        target_pc: 0x2000,
                        patch_offset: 16,
                        kind: patch_kind,
                        fallback_offset: 0,
                        linked_target: None,
                    }],
                    extra_ranges: Vec::new(),
                },
                &mut stats,
            )
            .expect("insert cross");
        cache.register_exit_ctx_delta(k_cross, 0, 1);
        cache.link_outgoing(k_cross, &mut stats);

        let k_same = BlockKey::new(0x1500, ctx1, &digest);
        let s_same = alloc_nop(&mut cache, &mut stats, ExecTier::Tier1);
        cache
            .insert_block(
                InsertBlockSpec {
                    key: k_same,
                    tier: ExecTier::Tier1,
                    byte_len: 4,
                    insn_count: 1,
                    pcode_ops: 1,
                    min_regs_bytes: 0,
                    min_unique_bytes: 0,
                    slot: s_same,
                    trap_sites: Vec::new(),
                    hook_site: None,
                    chain_exits: vec![ChainExit {
                        target_pc: 0x2000,
                        patch_offset: 16,
                        kind: patch_kind,
                        fallback_offset: 0,
                        linked_target: None,
                    }],
                    extra_ranges: Vec::new(),
                },
                &mut stats,
            )
            .expect("insert same");
        cache.link_outgoing(k_same, &mut stats);

        let expected_linked = JitCodeCache::supports_live_patching().then_some(k_target);
        assert_eq!(
            cache.get(&k_cross).expect("cross").chain_exits[0].linked_target,
            expected_linked
        );
        assert_eq!(
            cache.get(&k_same).expect("same").chain_exits[0].linked_target,
            expected_linked
        );

        // Promote target T1 -> T2: cross-ctx caller MUST be unchained; same-ctx caller relinks
        // when both live patching and mixed-tier ABI chaining are supported on the host.
        let s_target_t2 = alloc_nop(&mut cache, &mut stats, ExecTier::Tier2);
        let promoted = cache
            .insert_block(
                InsertBlockSpec {
                    key: k_target,
                    tier: ExecTier::Tier2,
                    byte_len: 4,
                    insn_count: 1,
                    pcode_ops: 1,
                    min_regs_bytes: 0,
                    min_unique_bytes: 0,
                    slot: s_target_t2,
                    trap_sites: Vec::new(),
                    hook_site: None,
                    chain_exits: Vec::new(),
                    extra_ranges: Vec::new(),
                },
                &mut stats,
            )
            .expect("promote target t2");
        assert!(promoted);
        assert_eq!(
            cache.get(&k_cross).expect("cross").chain_exits[0].linked_target,
            None,
            "cross-ctx T1 -> T2 edge must not be retargeted"
        );
        let expected_relinked = (JitCodeCache::supports_live_patching()
            && JitCodeCache::allows_mixed_tier_chaining())
        .then_some(k_target);
        assert_eq!(
            cache.get(&k_same).expect("same").chain_exits[0].linked_target,
            expected_relinked,
            "same-ctx T1 -> T2 edge must match host live-patching and mixed-tier ABI support"
        );

        let _bp = cache.enable_breakpoint(0x2000, &mut stats).expect("bp on");
        let _bp_off = cache.disable_breakpoint(0x2000).expect("bp off");
        let _inv = cache.invalidate_range(0x1500, 4, &mut stats).expect("inv");
        let _fl = cache.flush_all(&mut stats).expect("flush");
        cache
    })
    .join()
    .expect("worker thread B");
    // Drop on a third thread C to verify `Drop::drop` rebinds cleanly.
    std::thread::spawn(move || drop(cache))
        .join()
        .expect("worker thread C");
}

#[test]
fn single_vcpu_and_intercept_mask_gate_callother_inlining() {
    let info = make_info(ArchId::X86_64, &["LOCK", "pause"]);
    let mut map = BTreeMap::new();
    map.insert(
        CODE_BASE,
        inst(
            CODE_BASE,
            "LOCK_ADD",
            vec![
                pi_callother(0, None, Vec::new()),
                pi(PcodeOp::IntAdd, Some(r(R_A, 8)), vec![r(R_A, 8), c(1, 8)]),
            ],
        ),
    );
    map.insert(
        CODE_BASE + 4,
        inst(
            CODE_BASE + 4,
            "PAUSE",
            vec![
                pi_callother(1, None, Vec::new()),
                pi(PcodeOp::IntAdd, Some(r(R_B, 8)), vec![r(R_B, 8), c(3, 8)]),
            ],
        ),
    );
    let dec: Arc<dyn Decoder> = Arc::new(TableDecoder {
        info,
        insts: map,
        digest: [0x22u8; 32],
    });
    let mk = || {
        let mut e = Emulator::new(Arc::clone(&dec), EmulatorConfig::default());
        e.mmu_mut()
            .map_range(
                Address::new(RAM_SP, CODE_BASE),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
        e.set_pc(Address::new(RAM_SP, CODE_BASE));
        e
    };

    // single_vcpu = true compiles and executes LOCK inline.
    let mut e1 = mk();
    let mut j1 = JitEngine::new(eager_t2_cfg()).expect("j1");
    let _ex = j1.run(&mut e1, 2).expect("run1");
    assert_eq!(j1.stats().tier2_compiles, 1);
    assert_eq!(e1.get_reg("A").expect("A"), 1);

    // single_vcpu = false refuses to elide LOCK (still compiles PAUSE as a separate block).
    let mut e2 = mk();
    let mut j2 = JitEngine::new(JitConfig {
        single_vcpu: false,
        ..eager_t2_cfg()
    })
    .expect("j2");
    let _ex = j2.run(&mut e2, 1).expect("run2");
    assert_eq!(j2.stats().tier2_insns, 0);
    assert_eq!(e2.get_reg("A").expect("A"), 1);

    // Setting INTERCEPT_CALLOTHER + bumping epoch disables pause inlining; clearing
    // INTERCEPT_CALLOTHER restores it even with callother_epoch > 0.
    j2.set_intercept_mask(INTERCEPT_CALLOTHER);
    let ep = j2.bump_callother_epoch();
    assert!(ep >= 1);
    e2.set_pc(Address::new(RAM_SP, CODE_BASE + 4));
    let _ex = j2.run(&mut e2, 1).expect("run intercepted");
    assert_eq!(j2.stats().tier2_insns, 0);

    j2.set_intercept_mask(0);
    e2.set_pc(Address::new(RAM_SP, CODE_BASE + 4));
    let _ex = j2.run(&mut e2, 1).expect("run restored");
    assert_eq!(j2.stats().tier2_insns, 1);
}

#[test]
fn mru_tlb_rodata_and_rw_and_store_space_soundness() {
    let info = make_info(ArchId::X86_64, &[]);
    let mut map = BTreeMap::new();
    // Load [RO_BASE] into B, load [RO_BASE+8] into C (hits read cache), store [DATA_BASE] = B,
    // predicated StoreSpace into AUX_SP (must SSA-invalidate tlb_cache), then reload [RO_BASE].
    map.insert(
        CODE_BASE,
        inst(CODE_BASE, "LD_RO0", vec![pi_load(r(R_B, 8), r(R_A, 8))]),
    );
    map.insert(
        CODE_BASE + 4,
        inst(
            CODE_BASE + 4,
            "LD_RO1",
            vec![
                pi(PcodeOp::IntAdd, Some(r(R_D, 8)), vec![r(R_A, 8), c(8, 8)]),
                pi_load(r(R_C, 8), r(R_D, 8)),
            ],
        ),
    );
    map.insert(
        CODE_BASE + 8,
        inst(
            CODE_BASE + 8,
            "ST_RW",
            vec![pi_store(RAM_SP, c(DATA_BASE, 8), r(R_B, 8))],
        ),
    );
    map.insert(
        CODE_BASE + 12,
        inst(
            CODE_BASE + 12,
            "PRED_ST_AUX",
            vec![
                pi(PcodeOp::CBranch, None, vec![c(2, 8), c(0, 1)]),
                pi_store(AUX_SP, c(0, 8), r(R_C, 8)),
            ],
        ),
    );
    map.insert(
        CODE_BASE + 16,
        inst(
            CODE_BASE + 16,
            "LD_RO2",
            vec![pi_load(r(R_D, 8), r(R_A, 8))],
        ),
    );
    // Attempted store to read-only address [A] after load from [A]: must fault cleanly.
    map.insert(
        CODE_BASE + 0x100,
        inst(
            CODE_BASE + 0x100,
            "RO_WRITE",
            vec![
                pi_load(r(R_B, 8), r(R_A, 8)),
                pi_store(RAM_SP, r(R_A, 8), c(0xDEAD, 8)),
            ],
        ),
    );
    let dec: Arc<dyn Decoder> = Arc::new(TableDecoder {
        info,
        insts: map,
        digest: [0x33u8; 32],
    });
    let mk = || {
        let mut e = Emulator::new(Arc::clone(&dec), EmulatorConfig::default());
        e.mmu_mut()
            .map_range(
                Address::new(RAM_SP, CODE_BASE),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("code");
        e.mmu_mut()
            .map_range(
                Address::new(RAM_SP, DATA_BASE),
                0x1000,
                PagePerm::READ | PagePerm::WRITE | PagePerm::INIT,
            )
            .expect("data");
        e.mmu_mut()
            .map_range(
                Address::new(RAM_SP, RO_BASE),
                0x1000,
                PagePerm::READ | PagePerm::WRITE | PagePerm::INIT,
            )
            .expect("ro");
        e.mmu_mut()
            .write_bytes(Address::new(RAM_SP, RO_BASE), &0x1122_3344u64.to_le_bytes())
            .expect("w1");
        e.mmu_mut()
            .write_bytes(
                Address::new(RAM_SP, RO_BASE + 8),
                &0x5566_7788u64.to_le_bytes(),
            )
            .expect("w2");
        e.mmu_mut()
            .protect_range(
                Address::new(RAM_SP, RO_BASE),
                0x1000,
                PagePerm::READ | PagePerm::INIT,
            )
            .expect("protect ro");
        e.mmu_mut()
            .map_range(
                Address::new(AUX_SP, 0),
                0x1000,
                PagePerm::READ | PagePerm::WRITE | PagePerm::INIT,
            )
            .expect("aux");
        e.set_reg("A", u128::from(RO_BASE)).expect("A");
        e
    };
    let mut e0 = mk();
    let mut e2 = mk();
    e0.set_pc(Address::new(RAM_SP, CODE_BASE));
    e2.set_pc(Address::new(RAM_SP, CODE_BASE));
    let mut jit = JitEngine::new(eager_t2_cfg()).expect("jit");
    assert_eq!(e0.run(5), EmuExit::StepLimit);
    assert_eq!(jit.run(&mut e2, 5).expect("run"), EmuExit::StepLimit);
    assert_eq!(e0.cpu().arch_digest(), e2.cpu().arch_digest());
    assert_eq!(jit.stats().tier2_insns, 5);

    e2.set_pc(Address::new(RAM_SP, CODE_BASE + 0x100));
    let ex = jit.run(&mut e2, 1).expect("ro write");
    assert!(matches!(ex, EmuExit::MemFault { .. }), "got {ex:?}");
}

struct ThreePageTranslator;

impl VaTranslator for ThreePageTranslator {
    fn is_enabled(&self) -> bool {
        true
    }
    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        _access: VaAccess,
        _phys_read: PhysReadCallback<'_>,
        _phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        let pa = match vaddr & !0xFFF {
            0x0001_0000 | 0x0001_1000 => 0x0001_0000, // aliased pair -> PA 0x10000
            0x0001_2000 => 0x0001_2000,               // independent page -> PA 0x12000
            _ => return Err(MemFaultKind::Unmapped),
        };
        Ok(VaTranslation {
            paddr: pa | (vaddr & 0xFFF),
            page_size: 4096,
            writable: true,
            executable: true,
        })
    }
}

#[test]
fn selective_paging_smc_preserves_unrelated_page_and_invalidates_alias() {
    let info = make_info(ArchId::X86_64, &[]);
    let mut map = BTreeMap::new();
    for pc in [0x0001_0000u64, 0x0001_1000, 0x0001_2000] {
        map.insert(
            pc,
            inst(
                pc,
                "INC",
                vec![pi(
                    PcodeOp::IntAdd,
                    Some(r(R_A, 8)),
                    vec![r(R_A, 8), c(1, 8)],
                )],
            ),
        );
    }
    let dec: Arc<dyn Decoder> = Arc::new(TableDecoder {
        info,
        insts: map,
        digest: [0x44u8; 32],
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    for pa in [0x0001_0000u64, 0x0001_2000] {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, pa),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
    }
    emu.mmu_mut()
        .set_translator(Some(Arc::new(ThreePageTranslator)));
    let mut jit = JitEngine::new(eager_t2_cfg()).expect("jit");
    for (mode, pc) in [
        (MmuMode::USER, 0x0001_0000),
        (MmuMode::KERNEL, 0x0001_1000),
        (MmuMode::USER, 0x0001_2000),
    ] {
        emu.set_mmu_mode(mode);
        emu.set_pc(Address::new(RAM_SP, pc));
        let _ex = jit.run(&mut emu, 1).expect("compile");
    }
    assert_eq!(jit.stats().active_slots, 3);
    let flushes_before = jit.stats().flushes;

    // Modify PA 0x10000 via VA 0x10000: invalidates both 0x10000 and alias 0x11000, keeps 0x12000.
    emu.set_mmu_mode(MmuMode::USER);
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x0001_0000), &[0xEE])
        .expect("smc write");
    emu.set_pc(Address::new(RAM_SP, 0x0001_2000));
    let _ex = jit.run(&mut emu, 1).expect("run unrelated");
    assert_eq!(jit.stats().flushes, flushes_before);
    assert_eq!(jit.stats().active_slots, 1);

    // Alias VA 0x11000 must recompile and execute the patched `0xCAFE` instruction.
    emu.set_mmu_mode(MmuMode::KERNEL);
    emu.set_pc(Address::new(RAM_SP, 0x0001_1000));
    let _ex = jit.run(&mut emu, 1).expect("run alias");
    assert_eq!(emu.get_reg("A").expect("A"), 0xCAFE);
}

#[test]
fn inline_shadow_dead_load_and_uniform_parity() {
    let info = make_info(ArchId::X86_64, &[]);
    let mut map = BTreeMap::new();
    // Loop: B = [DATA_BASE + C]; A = A ^ B; C = C + 1; if C < 16 goto CODE_BASE
    map.insert(
        CODE_BASE,
        inst(
            CODE_BASE,
            "LOAD",
            vec![
                pi(
                    PcodeOp::IntAdd,
                    Some(r(R_D, 8)),
                    vec![c(DATA_BASE, 8), r(R_C, 8)],
                ),
                pi_load(r(R_B, 8), r(R_D, 8)),
            ],
        ),
    );
    map.insert(
        CODE_BASE + 4,
        inst(
            CODE_BASE + 4,
            "XOR",
            vec![pi(
                PcodeOp::IntXor,
                Some(r(R_A, 8)),
                vec![r(R_A, 8), r(R_B, 8)],
            )],
        ),
    );
    map.insert(
        CODE_BASE + 8,
        inst(
            CODE_BASE + 8,
            "STEP",
            vec![
                pi(PcodeOp::IntAdd, Some(r(R_C, 8)), vec![r(R_C, 8), c(8, 8)]),
                pi(
                    PcodeOp::IntLess,
                    Some(r(R_D, 1)),
                    vec![r(R_C, 8), c(128, 8)],
                ),
                pi(
                    PcodeOp::CBranch,
                    None,
                    vec![
                        Varnode {
                            space: RAM_SP,
                            offset: CODE_BASE,
                            size: 8,
                        },
                        r(R_D, 1),
                    ],
                ),
            ],
        ),
    );
    let dec: Arc<dyn Decoder> = Arc::new(TableDecoder {
        info,
        insts: map,
        digest: [0x55u8; 32],
    });
    let mk = || {
        let mut e = Emulator::new(Arc::clone(&dec), EmulatorConfig::default());
        e.mmu_mut()
            .map_range(
                Address::new(RAM_SP, CODE_BASE),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("code");
        e.mmu_mut()
            .map_range(
                Address::new(RAM_SP, DATA_BASE),
                0x1000,
                PagePerm::READ | PagePerm::WRITE | PagePerm::INIT,
            )
            .expect("data");
        e.set_shadow_mode(ShadowTagMode::BitExact);
        e.shadow_mut().set_reg_range(0, 8, 1);
        e.shadow().set_mem_range(DATA_BASE + 16, 4, 1);
        e.set_pc(Address::new(RAM_SP, CODE_BASE));
        e
    };
    let mut e0 = mk();
    let mut e2 = mk();
    let mut jit = JitEngine::new(eager_t2_cfg()).expect("jit");
    let _x0 = e0.run(48);
    let _x2 = jit.run(&mut e2, 48).expect("jit shadow");
    assert_eq!(e0.cpu().arch_digest(), e2.cpu().arch_digest());
    for off in 0..64usize {
        assert_eq!(
            e0.shadow().get_reg_byte(off),
            e2.shadow().get_reg_byte(off),
            "reg shadow mismatch at byte {off}"
        );
    }
    assert!(jit.stats().tier2_insns > 0);
}
