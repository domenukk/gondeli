//! Gate-R regression tests for SMC churn cooldown (10k-iter torture + `rep movsb`), inline
//! `BitExact` shadow propagation (Kleene cancellation, partial-byte taint, uniform4/8, and
//! zero-extra-byte `Off` mode), and `sla_v4` `VarList` / `pspec` hex decoding.

#![cfg(all(
    feature = "cit-runtime",
    feature = "cranelift",
    not(target_family = "wasm")
))]

use std::sync::Arc;

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, ShadowTagMode, Varnode,
};
use gndli_emu::{EmuExit, Emulator, EmulatorConfig, PagePerm};
use gndli_jit::{CompactBlockKey, JitConfig, JitEngine, TierPolicy};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const REG: AddressSpaceId = AddressSpaceId(1);
const CONST: AddressSpaceId = AddressSpaceId(2);
const UNIQ: AddressSpaceId = AddressSpaceId(3);

const R_RAX: u64 = 0;
const R_RBX: u64 = 8;
const R_RCX: u64 = 16;
const R_RDX: u64 = 24;
const R_RIP: u64 = 64;
const R_CF: u64 = 0x200;
const R_OF_HIGH: u64 = 0x4000;

const fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

fn op(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

fn op_mem(op: PcodeOp, output: Option<Varnode>, ptr: Varnode, val: Option<Varnode>) -> PcodeInst {
    let mut inputs = vec![vn(CONST, u64::from(RAM.0), 8), ptr];
    if let Some(v) = val {
        inputs.push(v);
    }
    PcodeInst {
        op,
        output,
        inputs,
        target_space: Some(RAM),
        user_op: None,
    }
}

struct TinyIsa(IsaInfo);

impl TinyIsa {
    fn new() -> Self {
        let regs = RegisterMap::new(
            REG,
            [
                ("RAX", R_RAX),
                ("RBX", R_RBX),
                ("RCX", R_RCX),
                ("RDX", R_RDX),
                ("RIP", R_RIP),
            ]
            .into_iter()
            .map(|(name, offset)| RegisterDef {
                name: name.to_string(),
                offset,
                size: 8,
            })
            .chain([
                RegisterDef {
                    name: "CF".to_string(),
                    offset: R_CF,
                    size: 1,
                },
                RegisterDef {
                    name: "OF".to_string(),
                    offset: R_OF_HIGH,
                    size: 1,
                },
            ])
            .collect(),
        );
        let info = IsaInfo {
            language_id: "tiny-gate-r:LE:64:default".to_string(),
            arch: ArchId::X86_64,
            endian: Endianness::Little,
            addr_bits: 64,
            max_inst_len: 4,
            default_space: RAM,
            register_space: REG,
            const_space: CONST,
            unique_space: UNIQ,
            unique_base: 0x100,
            unique_mask: 0xFFFF_FFFF,
            spaces: vec![
                SpaceDef {
                    id: RAM,
                    name: "ram".to_string(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: true,
                },
                SpaceDef {
                    id: REG,
                    name: "register".to_string(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
                SpaceDef {
                    id: CONST,
                    name: "const".to_string(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
                SpaceDef {
                    id: UNIQ,
                    name: "unique".to_string(),
                    kind: AddressSpaceKind::Unique,
                    addr_bytes: 4,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
            ],
            registers: regs,
            program_counter: Some("RIP".to_string()),
            stack_pointer: None,
            context_fields: Vec::new(),
            default_context: ContextState::ZERO,
            noflow_mask: ContextState::ZERO,
            user_ops: Vec::new(),
        };
        Self(info)
    }
}

impl Decoder for TinyIsa {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x5a; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let b0 = *bytes
            .first()
            .ok_or(SleighError::NoMatch { addr, available: 0 })?;
        let (len, ops, mnem) = match b0 {
            // 0x01 <u8 imm>: RAX += imm
            0x01 => (
                2u8,
                vec![op(
                    PcodeOp::IntAdd,
                    Some(vn(REG, R_RAX, 8)),
                    vec![vn(REG, R_RAX, 8), vn(CONST, u64::from(bytes[1]), 8)],
                )],
                "addi",
            ),
            // 0x02: *[u8]RBX = CL (patch target immediate byte)
            0x02 => (
                1,
                vec![op_mem(
                    PcodeOp::Store,
                    None,
                    vn(REG, R_RBX, 8),
                    Some(vn(REG, R_RCX, 1)),
                )],
                "stb",
            ),
            // 0x03: RCX -= 1; if RCX != 0 goto 0x1000
            0x03 => (
                1,
                vec![
                    op(
                        PcodeOp::IntSub,
                        Some(vn(REG, R_RCX, 8)),
                        vec![vn(REG, R_RCX, 8), vn(CONST, 1, 8)],
                    ),
                    op(
                        PcodeOp::IntNotEqual,
                        Some(vn(UNIQ, 0x100, 1)),
                        vec![vn(REG, R_RCX, 8), vn(CONST, 0, 8)],
                    ),
                    op(
                        PcodeOp::CBranch,
                        None,
                        vec![vn(RAM, 0x1000, 8), vn(UNIQ, 0x100, 1)],
                    ),
                ],
                "loop",
            ),
            // 0x04: RAX = RAX ^ RAX (Kleene cancellation)
            0x04 => (
                1,
                vec![op(
                    PcodeOp::IntXor,
                    Some(vn(REG, R_RAX, 8)),
                    vec![vn(REG, R_RAX, 8), vn(REG, R_RAX, 8)],
                )],
                "xorz",
            ),
            // 0x05: RAX = RAX & 0 (Kleene cancellation)
            0x05 => (
                1,
                vec![op(
                    PcodeOp::IntAnd,
                    Some(vn(REG, R_RAX, 8)),
                    vec![vn(REG, R_RAX, 8), vn(CONST, 0, 8)],
                )],
                "andz",
            ),
            // 0x06: RDX = RAX + RBX
            0x06 => (
                1,
                vec![op(
                    PcodeOp::IntAdd,
                    Some(vn(REG, R_RDX, 8)),
                    vec![vn(REG, R_RAX, 8), vn(REG, R_RBX, 8)],
                )],
                "add",
            ),
            // 0x07: *[u64]RBX = RDX
            0x07 => (
                1,
                vec![op_mem(
                    PcodeOp::Store,
                    None,
                    vn(REG, R_RBX, 8),
                    Some(vn(REG, R_RDX, 8)),
                )],
                "stq",
            ),
            // 0x08: RDX = *[u64]RBX
            0x08 => (
                1,
                vec![op_mem(
                    PcodeOp::Load,
                    Some(vn(REG, R_RDX, 8)),
                    vn(REG, R_RBX, 8),
                    None,
                )],
                "ldq",
            ),
            // 0x09: self-branch terminator
            0x09 => (
                1,
                vec![op(PcodeOp::Branch, None, vec![vn(RAM, addr.offset, 8)])],
                "jmp",
            ),
            // 0x0a: u0:8 = *[ram]RBX; CF:1 = (RAX < u0) (faulting load + post-load deferred flag)
            0x0a => (
                1,
                vec![
                    op_mem(
                        PcodeOp::Load,
                        Some(vn(UNIQ, 0x100, 8)),
                        vn(REG, R_RBX, 8),
                        None,
                    ),
                    op(
                        PcodeOp::IntLess,
                        Some(vn(REG, R_CF, 1)),
                        vec![vn(REG, R_RAX, 8), vn(UNIQ, 0x100, 8)],
                    ),
                ],
                "cmpm",
            ),
            // 0x0b: u0:8 = RAX + 0 (uniform); u0:8 = *[ram]RBX (may be partial-byte); RDX = u0 + 0
            0x0b => (
                1,
                vec![
                    op(
                        PcodeOp::IntAdd,
                        Some(vn(UNIQ, 0x100, 8)),
                        vec![vn(REG, R_RAX, 8), vn(CONST, 0, 8)],
                    ),
                    op_mem(
                        PcodeOp::Load,
                        Some(vn(UNIQ, 0x100, 8)),
                        vn(REG, R_RBX, 8),
                        None,
                    ),
                    op(
                        PcodeOp::IntAdd,
                        Some(vn(REG, R_RDX, 8)),
                        vec![vn(UNIQ, 0x100, 8), vn(CONST, 0, 8)],
                    ),
                ],
                "reuseldu",
            ),
            _ => (1, vec![], "nop"),
        };
        Ok(DecodedInst {
            addr,
            len,
            delay_slot_bytes: 0,
            mnemonic: mnem.to_string(),
            operands_text: String::new(),
            ops,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn make_emu(code: &[u8]) -> Emulator {
    let dec: Arc<dyn Decoder> = Arc::new(TinyIsa::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x1000), code, true)
        .expect("write");
    emu.set_pc(Address::new(RAM, 0x1000));
    emu
}

fn t2_eager_cfg() -> JitConfig {
    JitConfig {
        enable_t1: false,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 0,
        },
        ..JitConfig::default()
    }
}

#[test]
fn smc_10k_iter_torture_parity_and_bounded_compiles() {
    // 0x1000: stb [rbx], cl (patches 0x1002!)
    // 0x1001: addi rax, <imm>
    // 0x1003: loop 0x1000
    let code = [0x02u8, 0x01, 0x00, 0x03];
    let n: u64 = 10_000;
    let mut ref_emu = make_emu(&code);
    ref_emu.set_reg("RBX", 0x1002).expect("rbx");
    ref_emu.set_reg("RCX", u128::from(n)).expect("rcx");
    assert_eq!(ref_emu.run(n * 3), EmuExit::StepLimit);

    let mut jit_emu = make_emu(&code);
    jit_emu.set_reg("RBX", 0x1002).expect("rbx");
    jit_emu.set_reg("RCX", u128::from(n)).expect("rcx");
    let mut jit = JitEngine::new(t2_eager_cfg()).expect("jit");
    assert_eq!(
        jit.run(&mut jit_emu, n * 3).expect("run"),
        EmuExit::StepLimit
    );

    assert_eq!(
        jit_emu.get_reg("RAX").expect("rax"),
        ref_emu.get_reg("RAX").expect("rax")
    );
    assert_eq!(jit_emu.icount(), ref_emu.icount());
    // Exponential cooldown keeps compiles strictly logarithmic (<< 10,000).
    assert!(
        jit.stats().tier2_compiles < 64,
        "expected bounded T2 compiles, got {}",
        jit.stats().tier2_compiles
    );
    assert!(jit.check_no_rwx().is_empty());
}

#[test]
fn inline_bitexact_kleene_partial_byte_and_off_zero_extra_bytes() {
    // Verify `Off` explicit emits exact same slot length as default `Off`.
    let code_off = [0x06u8, 0x04, 0x06];
    let mut e0 = make_emu(&code_off);
    let mut e1 = make_emu(&code_off);
    e1.set_shadow_mode(ShadowTagMode::Off);
    let mut j0 = JitEngine::new(t2_eager_cfg()).expect("j0");
    let mut j1 = JitEngine::new(t2_eager_cfg()).expect("j1");
    j1.set_shadow_mode(ShadowTagMode::Off);
    assert_eq!(j0.run(&mut e0, 3).expect("r0"), EmuExit::StepLimit);
    assert_eq!(j1.run(&mut e1, 3).expect("r1"), EmuExit::StepLimit);
    let k = CompactBlockKey::new(0x1000, ContextState::ZERO, &[0x5a; 32]);
    let s0 = j0.code_cache().expect("c0").get(&k).expect("b0").slot.len();
    let s1 = j1.code_cache().expect("c1").get(&k).expect("b1").slot.len();
    assert_eq!(s0, s1);

    // Partial-byte taint (only byte 0 of RAX) + add smears to all 8 bytes of RDX, then `xorz`
    // clears RAX (Kleene cancellation), then store+load preserves memory taint.
    let code = [0x06u8, 0x07, 0x04, 0x06, 0x08, 0x09];
    let mut ref_emu = make_emu(&code);
    ref_emu.set_reg("RAX", 0x1122).expect("rax");
    ref_emu.set_reg("RBX", 0x2000).expect("rbx");
    ref_emu.set_shadow_mode(ShadowTagMode::BitExact);
    ref_emu.shadow_mut().set_reg_byte(R_RAX as usize, 1);

    let snap = ref_emu.snapshot();
    let mut jit_emu = make_emu(&code);
    jit_emu.restore(&snap);

    assert_eq!(ref_emu.run(6), EmuExit::StepLimit);
    let mut jit = JitEngine::new(t2_eager_cfg()).expect("jit");
    assert_eq!(jit.run(&mut jit_emu, 6).expect("run"), EmuExit::StepLimit);
    assert_eq!(jit.stats().tier2_insns, 6);
    assert_eq!(jit.stats().tier0_insns, 0);
    assert_eq!(
        jit_emu.reg_shadow_nonzero_mask(),
        ref_emu.reg_shadow_nonzero_mask()
    );
    assert_eq!(jit_emu.shadow_mut().get_reg_range(R_RAX as usize, 8), 0);
    assert_eq!(jit_emu.shadow_mut().get_reg_range(R_RDX as usize, 8), 1);
    assert_eq!(jit_emu.shadow_mut().get_mem_range(0x2000, 8), 1);
}

#[test]
fn inline_bitexact_high_offset_untouched_flag_and_faulting_load_rollback() {
    // 1) Block accesses only low GPRs while `OF` sits untouched at offset 0x4000 (no heap OOB).
    // 2) Second instruction `0x0a` executes a faulting `LoadRam` followed by `CF = IntLess(RAX, u0)`.
    //    Must compile cleanly (no non-dominating SSA use of post-load shadow in `fault_blk`) and
    //    preserve pre-fault `CF` shadow == 1 upon `MemFault`.
    let code = [0x06u8, 0x0a, 0x09];
    let mut emu = make_emu(&code);
    emu.set_reg("RAX", 1).expect("rax");
    emu.set_reg("RBX", 0xdead_0000).expect("rbx"); // unmapped -> fault
    emu.set_shadow_mode(ShadowTagMode::BitExact);
    emu.shadow_mut().set_reg_byte(R_CF as usize, 1);

    let mut jit = JitEngine::new(t2_eager_cfg()).expect("jit");
    let ex = jit.run(&mut emu, 3).expect("run");
    assert!(
        matches!(ex, EmuExit::MemFault { .. }),
        "expected fault, got {ex:?}"
    );
    assert_eq!(emu.shadow().get_reg_byte(R_CF as usize), 1);
    assert_eq!(emu.shadow().get_reg_byte(R_OF_HIGH as usize), 0);
}

#[test]
fn inline_bitexact_reused_unique_smear_and_plane_clear_generation_sync() {
    // 0x0b overwrites a uniform 8-byte unique with a `LoadRam` holding a single tainted byte at
    // 0x2000 (0x01), then smears via `IntAdd` into `RDX` -> all 8 bytes of `RDX` must be tainted.
    let code = [0x0bu8, 0x09];
    let mut emu = make_emu(&code);
    emu.set_reg("RAX", 0).expect("rax");
    emu.set_reg("RBX", 0x2000).expect("rbx");
    emu.set_shadow_mode(ShadowTagMode::BitExact);
    emu.shadow().set_mem_range(0x2000, 1, 1); // partial-byte taint (byte 0 only)

    let mut jit = JitEngine::new(t2_eager_cfg()).expect("jit");
    assert_eq!(jit.run(&mut emu, 2).expect("run1"), EmuExit::StepLimit);
    assert_eq!(jit.stats().tier2_insns, 2);
    for b in 0..8usize {
        assert_eq!(
            emu.shadow().get_reg_byte(R_RDX as usize + b),
            1,
            "byte {b} of RDX must be smeared to 1"
        );
    }

    // `NativeShadowTlb` intentionally holds no duplicate `Arc` clone so `Arc::get_mut` can
    // atomically reject both external strong and `Weak` handles without a two-load TOCTOU.
    // Acquiring an external `bitexact_page_arc` (or downgrading it to `Weak`) between `jit.run()`
    // calls must keep `strong_count == 2` (plane + ext) and force atomic helper fallback.
    let ext = emu
        .shadow()
        .plane
        .bitexact_page_arc(0x2000 >> 12)
        .expect("cached page");
    assert_eq!(Arc::strong_count(&ext), 2, "plane + ext (no duplicate pin)");
    emu.shadow_mut().set_reg_range(R_RDX as usize, 8, 0);
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(jit.run(&mut emu, 2).expect("run_ext"), EmuExit::StepLimit);
    assert_eq!(Arc::strong_count(&ext), 2, "plane + ext");
    assert_eq!(emu.shadow_mut().get_reg_range(R_RDX as usize, 8), 1);
    let ext_weak = Arc::downgrade(&ext);
    drop(ext);
    emu.shadow_mut().set_reg_range(R_RDX as usize, 8, 0);
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(jit.run(&mut emu, 2).expect("run_weak"), EmuExit::StepLimit);
    assert_eq!(emu.shadow_mut().get_reg_range(R_RDX as usize, 8), 1);
    drop(ext_weak);

    // Clear the plane in-place via `Arc::make_mut` and allocate a DIFFERENT page (keeping
    // `allocated_pages() == 1` and the same `Arc` pointer!). `NativeShadowTlb` must notice the
    // bumped generation and observe byte 0x2000 as clean (`0`).
    {
        let plane = Arc::get_mut(&mut emu.shadow_mut().plane).expect("unique");
        plane.clear();
        plane.store(0x2000, 0);
        plane.store(0x9000, 1);
    }
    assert_eq!(emu.shadow().plane.allocated_pages(), 1);
    emu.shadow_mut().set_reg_range(R_RDX as usize, 8, 0);
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(jit.run(&mut emu, 2).expect("run2"), EmuExit::StepLimit);
    assert_eq!(emu.shadow_mut().get_reg_range(R_RDX as usize, 8), 0);

    // Also verify external `bitexact_page_arc` prevents stale non-atomic writes/caching.
    let pinned = emu
        .shadow()
        .plane
        .bitexact_page_arc(0x9000 >> 12)
        .expect("page");
    assert_eq!(Arc::strong_count(&pinned), 2);
}

#[test]
fn specialized_bitexact_entry_guard_bails_and_falls_back_on_mask_change() {
    // Compile `0x06` (`RDX = RAX + RBX`) specialized for `RAX` clean (0x00), then re-enter
    // with `RAX` tainted (0xFF) -> entry guard must trip and fall back to general inline
    // BitExact so `RDX` becomes tainted (`1`), then re-enter clean -> `0`.
    let code = [0x06u8, 0x09];
    let mut emu = make_emu(&code);
    emu.set_reg("RAX", 1).expect("rax");
    emu.set_reg("RBX", 2).expect("rbx");
    emu.set_shadow_mode(ShadowTagMode::BitExact);
    emu.shadow().set_mem_range(0x3000, 1, 1); // keep `emu_shadow_mem == true`

    // Seed `RCX` tainted so `emu_shadow_mask != 0` engages `0x84` specialization at `0x1000`
    // while `RAX` and `RBX` stay clean (0x00).
    emu.shadow_mut().set_reg_range(R_RCX as usize, 8, 1);

    let mut jit = JitEngine::new(t2_eager_cfg()).expect("jit");
    // 4 warm-up entries run `0x83` with zero Tier-0 insns; 5th compiles specialized `0x84`.
    for i in 0..5 {
        let before = jit.stats().tier2_compiles;
        emu.set_pc(Address::new(RAM, 0x1000));
        assert_eq!(jit.run(&mut emu, 2).expect("run_clean"), EmuExit::StepLimit);
        assert_eq!(emu.shadow_mut().get_reg_range(R_RDX as usize, 8), 0);
        if i == 4 {
            assert!(
                jit.stats().tier2_compiles > before,
                "5th entry must compile 0x84"
            );
        }
    }
    assert_eq!(jit.stats().tier0_insns, 0);

    // Flip `RAX` from clean (0x00) to tainted (0xFF) on the exact same PC -> `0x84` guard bails
    // and falls back cleanly to `0x83`.
    emu.shadow_mut().set_reg_range(R_RAX as usize, 8, 1);
    emu.shadow_mut().set_reg_range(R_RDX as usize, 8, 0);
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(
        jit.run(&mut emu, 2).expect("run_tainted"),
        EmuExit::StepLimit
    );
    for b in 0..8usize {
        assert_eq!(emu.shadow().get_reg_byte(R_RDX as usize + b), 1);
    }

    // Flip `RAX` to partial-byte taint (byte 0 only) -> smeared add must taint all 8 bytes.
    emu.shadow_mut().set_reg_range(R_RAX as usize, 8, 0);
    emu.shadow_mut().set_reg_byte(R_RAX as usize, 1);
    emu.shadow_mut().set_reg_range(R_RDX as usize, 8, 0);
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(
        jit.run(&mut emu, 2).expect("run_partial"),
        EmuExit::StepLimit
    );
    for b in 0..8usize {
        assert_eq!(emu.shadow().get_reg_byte(R_RDX as usize + b), 1);
    }

    // Flip `RAX` back to clean -> must still yield `0` on the general inline path.
    emu.shadow_mut().set_reg_range(R_RAX as usize, 8, 0);
    emu.shadow_mut().set_reg_range(R_RDX as usize, 8, 0);
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(
        jit.run(&mut emu, 2).expect("run_clean2"),
        EmuExit::StepLimit
    );
    assert_eq!(emu.shadow_mut().get_reg_range(R_RDX as usize, 8), 0);
}

#[test]
fn review_479_alloc_hook_router_under_jit_budget_and_continuation() {
    // Load real x86_64 SLA if available, or test self-returning + continuing hook under JitEngine.
    let Some(sla) = std::env::var_os("GONDELI_GHIDRA_SLA_DIR")
        .or_else(|| std::env::var_os("GONDELI_SLEIGH_DIR"))
    else {
        return;
    };
    let mut reg = gndli_sleigh::LanguageRegistry::new();
    reg.scan_processors_dir(std::path::Path::new(&sla))
        .expect("scan");
    let x64 = Arc::new(
        reg.load_language_with_config("x86:LE:64:default", Some("gcc"), false)
            .expect("load x64"),
    );
    let sp = x64.info().default_space;
    let rw = PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::INIT;
    let mut emu = Emulator::from_compiled_isa(x64);
    emu.mmu_mut()
        .map_range(Address::new(sp, 0x1000), 0x2000, rw | PagePerm::EXEC)
        .expect("map code");
    emu.mmu_mut()
        .map_range(Address::new(sp, 0x70000), 0x1000, rw)
        .expect("map stack");
    // 0x1000: `nop; call 0x2000` (5 bytes); 0x1006: `nop; hlt`
    // rel32 = 0x2000 - 0x1006 = 0x0ffa
    let code = [0x90u8, 0xe8, 0xfa, 0x0f, 0x00, 0x00, 0x90, 0xf4];
    emu.mmu_mut()
        .write_bytes(Address::new(sp, 0x1000), &code)
        .expect("w code");
    emu.mmu_mut()
        .write_bytes(Address::new(sp, 0x2000), &[0xc3])
        .expect("w stub");
    emu.set_reg("RSP", 0x70800).expect("rsp");
    emu.set_reg("RDI", 32).expect("rdi");
    emu.set_pc(Address::new(sp, 0x1000));

    let mut router =
        gndli_emu::AllocHookRouter::new(gndli_emu::AllocWireConfig::default()).expect("router");
    router.register_hook(
        0x2000,
        gndli_emu::HookTarget::Alloc(gndli_emu::AllocKind::Malloc),
    );
    emu.install_alloc_router(router);

    let mut jit = JitEngine::new(JitConfig {
        enable_t1: true,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 2,
        },
        ..JitConfig::default()
    })
    .expect("jit");
    // Must dispatch hooked `malloc` at 0x2000 AND continue running through 0x1006 `nop; hlt`.
    assert_eq!(jit.run(&mut emu, 32).expect("run"), EmuExit::Halted);
    let ptr = emu.get_reg("RAX").expect("rax") as u64;
    assert!(ptr >= 0x5000_0000);
    assert_eq!(emu.get_reg("RSP").expect("rsp"), 0x70800);

    // Self-returning hook chain must respect `max_insns` budget (no infinite loop in `jit.run`).
    emu.cpu_mut().halted = false;
    for i in 0..8u64 {
        emu.mmu_mut()
            .write_bytes(Address::new(sp, 0x70700 + i * 8), &0x2000u64.to_le_bytes())
            .expect("w ret");
    }
    emu.set_reg("RSP", 0x70700).expect("rsp");
    emu.set_reg("RDI", 8).expect("rdi");
    emu.set_pc(Address::new(sp, 0x2000));
    assert_eq!(jit.run(&mut emu, 3).expect("budget"), EmuExit::StepLimit);
}

struct WriteOnlyPageTranslator;

impl gndli_emu::VaTranslator for WriteOnlyPageTranslator {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        access: gndli_emu::VaAccess,
        _phys_read: gndli_emu::PhysReadCallback<'_>,
        _phys_write: gndli_emu::PhysWriteCallback<'_>,
    ) -> Result<gndli_emu::VaTranslation, gndli_emu::MemFaultKind> {
        // Deny reads to VA page 0x2000 (mirrors AArch64 Stage-2 `S2AP=0b10` write-only).
        if (vaddr >> 12) == 2 && matches!(access, gndli_emu::VaAccess::Read) {
            return Err(gndli_emu::MemFaultKind::NoRead);
        }
        Ok(gndli_emu::VaTranslation {
            paddr: vaddr,
            page_size: 0x1000,
            writable: true,
            executable: (vaddr >> 12) == 1,
        })
    }
}

#[test]
fn review_667_write_only_va_translator_not_promoted_to_read_tlb() {
    // 0x1000: stq [RBX], RDX (populates write TLB via `fill_write_tlb`)
    // 0x1001: ldq RDX, [RBX] (must fault NoRead, never hit `tlb_read`/`tlb_rw`)
    let code = [0x07u8, 0x08, 0x09];
    for (enable_t1, enable_t2) in [(true, false), (false, true)] {
        let mut emu = make_emu(&code);
        emu.set_reg("RBX", 0x2000).expect("rbx");
        emu.set_reg("RDX", 0x1122_3344_5566_7788).expect("rdx");
        emu.mmu_mut()
            .set_translator(Some(Arc::new(WriteOnlyPageTranslator)));
        let (_page, also_readable) = emu
            .mmu_mut()
            .fast_page_write_rw(RAM, 2)
            .expect("write-only page writable");
        assert!(
            !also_readable,
            "write-only VA page must not report also_readable=true"
        );
        let mut jit = JitEngine::new(JitConfig {
            enable_t1,
            enable_t2,
            policy: TierPolicy::Deterministic {
                t1_threshold: if enable_t1 { 0 } else { u64::MAX },
                t2_threshold: if enable_t2 { 0 } else { u64::MAX },
            },
            ..JitConfig::default()
        })
        .expect("jit");
        let exit = jit.run(&mut emu, 4).expect("run");
        assert!(
            matches!(
                exit,
                EmuExit::MemFault {
                    kind: gndli_emu::MemFaultKind::NoRead,
                    ..
                }
            ),
            "t1={enable_t1} t2={enable_t2}: expected NoRead fault on write-only page, got {exit:?}"
        );
        assert_eq!(emu.pc().offset, 0x1001);
        assert_eq!(emu.get_reg("RDX").expect("rdx"), 0x1122_3344_5566_7788);
    }
}
