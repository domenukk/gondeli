//! Integration tests for Gondeli v2-Apex `gndli-jit` features:
//! - `P0-5`: `CompactBlockKey <= 32 B`, zero-flush `MmuMode` / `intercept_mask` / `callother_epoch`
//!   / `shadow_mode` switching, and cross-domain chaining isolation.
//! - `cit` reuse: `DynamicL1Cache` front-cache hit/miss & epoch invalidation, `perf_map` opt-in
//!   registration, and `simd_tier` reporting in `JitStats`.
//! - `P1-1`: whole-block untainted shadow fast path (`shadow_nonzero_mask == 0` runs native Tier-2;
//!   non-zero bails out cleanly to Tier-0 both in `JitEngine` and in the inline Tier-2 entry guard).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use core::ffi::c_void;
use core::mem::size_of;
use std::sync::Arc;

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, MmuMode, ShadowTagMode, Varnode,
};
use gndli_emu::{
    EmuExit, Emulator, EmulatorConfig, MemFaultKind, PagePerm, PhysReadCallback, PhysWriteCallback,
    VaAccess, VaTranslation, VaTranslator,
};
use gndli_jit::{
    BlockKey, CompactBlockKey, JitCodeCache, JitConfig, JitContext, JitEngine, JitExitReason,
    JitHelpers, STORE_STATUS_ABORT, ShadowJitFrame, TierPolicy, host_simd_tier_name,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef,
};

const CONST_SP: AddressSpaceId = AddressSpaceId(0);
const RAM_SP: AddressSpaceId = AddressSpaceId(1);
const REG_SP: AddressSpaceId = AddressSpaceId(2);
const UNIQ_SP: AddressSpaceId = AddressSpaceId(3);

const R_RAX: u64 = 0;
const R_RBX: u64 = 8;
const R_RCX: u64 = 16;
const R_RIP: u64 = 64;

fn r(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: REG_SP,
        offset,
        size,
    }
}

fn c(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST_SP,
        offset,
        size,
    }
}

fn u(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: UNIQ_SP,
        offset,
        size,
    }
}

fn ram(offset: u64) -> Varnode {
    Varnode {
        space: RAM_SP,
        offset,
        size: 8,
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

fn make_isa() -> IsaInfo {
    IsaInfo {
        language_id: "apex-jit-synth:LE:64:default".to_string(),
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces: vec![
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
        ],
        default_space: RAM_SP,
        const_space: CONST_SP,
        register_space: REG_SP,
        unique_space: UNIQ_SP,
        registers: RegisterMap::new(
            REG_SP,
            vec![
                RegisterDef {
                    name: "RAX".to_string(),
                    offset: R_RAX,
                    size: 8,
                },
                RegisterDef {
                    name: "RBX".to_string(),
                    offset: R_RBX,
                    size: 8,
                },
                RegisterDef {
                    name: "RCX".to_string(),
                    offset: R_RCX,
                    size: 8,
                },
                RegisterDef {
                    name: "RIP".to_string(),
                    offset: R_RIP,
                    size: 8,
                },
            ],
        ),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("RIP".to_string()),
        stack_pointer: None,
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        max_inst_len: 16,
        unique_base: 0,
        unique_mask: 0,
    }
}

/// Minimal 3-instruction bytecode decoder:
/// - `0x01` (1 B): `RAX = RAX + RBX`
/// - `0x02` (1 B): `RCX = RCX - 1`
/// - `0x03 rel8` (2 B): `if RCX != 0 { goto pc + 2 + sext(rel8) }`
/// - `0x04` (1 B): `BranchInd(RAX)` (or call-like block boundary)
/// - `0x05` (1 B): `RAX = *[ram]RBX` (8-byte load)
/// - `0x06` (1 B): `*[ram]RBX = RAX` (8-byte store)
/// - `0x07` (1 B): `halt`
struct TinyDecoder {
    isa: IsaInfo,
    digest: [u8; 32],
}

impl TinyDecoder {
    fn new() -> Self {
        Self {
            isa: make_isa(),
            digest: [0x5A; 32],
        }
    }
}

impl Decoder for TinyDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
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
        let Some(&opc) = bytes.first() else {
            return Err(SleighError::NoMatch { addr, available: 0 });
        };
        let (len, mnem, ops) = match opc {
            0x01 => (
                1,
                "add",
                vec![op(
                    PcodeOp::IntAdd,
                    Some(r(R_RAX, 8)),
                    vec![r(R_RAX, 8), r(R_RBX, 8)],
                )],
            ),
            0x02 => (
                1,
                "dec",
                vec![op(
                    PcodeOp::IntSub,
                    Some(r(R_RCX, 8)),
                    vec![r(R_RCX, 8), c(1, 8)],
                )],
            ),
            0x03 => {
                if bytes.len() < 2 {
                    return Err(SleighError::NoMatch {
                        addr,
                        available: bytes.len(),
                    });
                }
                let rel = i64::from(bytes[1] as i8);
                let target = addr.offset.wrapping_add(2).wrapping_add(rel as u64);
                (
                    2,
                    "jnz",
                    vec![
                        op(
                            PcodeOp::IntNotEqual,
                            Some(u(0, 1)),
                            vec![r(R_RCX, 8), c(0, 8)],
                        ),
                        op(PcodeOp::CBranch, None, vec![ram(target), u(0, 1)]),
                    ],
                )
            }
            0x04 => (
                1,
                "ret_ind",
                vec![op(PcodeOp::Return, None, vec![r(R_RAX, 8)])],
            ),
            0x05 => (
                1,
                "load",
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r(R_RAX, 8)),
                    inputs: vec![c(u64::from(RAM_SP.0), 4), r(R_RBX, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            0x06 => (
                1,
                "store",
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![c(u64::from(RAM_SP.0), 4), r(R_RBX, 8), r(R_RAX, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            0x08 => (
                1,
                "call_1004",
                vec![op(PcodeOp::Call, None, vec![ram(0x1004)])],
            ),
            0x09 => (
                1,
                "load32",
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r(R_RAX, 4)),
                    inputs: vec![c(u64::from(RAM_SP.0), 4), r(R_RBX, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            0x0A => (
                1,
                "store32",
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![c(u64::from(RAM_SP.0), 4), r(R_RBX, 8), r(R_RAX, 4)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            0x0B => (
                1,
                "load_rcx",
                vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(r(R_RCX, 8)),
                    inputs: vec![c(u64::from(RAM_SP.0), 4), r(R_RBX, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            0x0C => (
                1,
                "store_rcx_0x02",
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![c(u64::from(RAM_SP.0), 4), r(R_RCX, 8), c(0x02, 1)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            0x0D => (
                1,
                "store_rcx_0x9999",
                vec![PcodeInst {
                    op: PcodeOp::Store,
                    output: None,
                    inputs: vec![c(u64::from(RAM_SP.0), 4), r(R_RCX, 8), c(0x9999, 8)],
                    target_space: Some(RAM_SP),
                    user_op: None,
                }],
            ),
            _ => {
                return Err(SleighError::NoMatch {
                    addr,
                    available: bytes.len(),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len,
            mnemonic: mnem.to_string(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn new_emu(code: &[u8]) -> Emulator {
    let dec: Arc<dyn Decoder> = Arc::new(TinyDecoder::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x1000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1000), code)
        .expect("write code");
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    emu
}

fn cfg_t2_eager() -> JitConfig {
    JitConfig {
        enable_t1: false,
        enable_t2: true,
        enable_chaining: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: u64::MAX,
            t2_threshold: 0,
        },
        ..JitConfig::default()
    }
}

#[test]
fn compact_block_key_size_and_domain_fields() {
    assert!(size_of::<CompactBlockKey>() <= 32);
    assert_eq!(size_of::<BlockKey>(), size_of::<CompactBlockKey>());

    let d1 = [0x11u8; 32];
    let d2 = [0x22u8; 32];
    let base = CompactBlockKey::with_mode(0x1000, ContextState::ZERO, &d1, 0, 0, 0, 0);

    // Every domain field differentiates keys and fails `same_execution_domain`.
    let diff_pc = base.with_pc(0x2000);
    assert_ne!(base, diff_pc);
    assert!(base.same_execution_domain(diff_pc));

    let diff_ctx_hi = CompactBlockKey::with_mode(
        0x1000,
        ContextState::from_words([0, 0, 1, 0]),
        &d1,
        0,
        0,
        0,
        0,
    );
    assert_ne!(base, diff_ctx_hi);
    assert!(!base.same_execution_domain(diff_ctx_hi));

    // Rotating upper context words prevents `[x, 0, x, 0]` cancellation with zero.
    let self_xor = CompactBlockKey::with_mode(
        0x1000,
        ContextState::from_words([0x1234, 0, 0x1234, 0]),
        &d1,
        0,
        0,
        0,
        0,
    );
    assert_ne!(base.ctx_lo, self_xor.ctx_lo);

    let variants = [
        CompactBlockKey::with_mode(0x1000, ContextState::ZERO, &d2, 0, 0, 0, 0),
        CompactBlockKey::with_mode(0x1000, ContextState::ZERO, &d1, 1, 0, 0, 0),
        CompactBlockKey::with_mode(0x1000, ContextState::ZERO, &d1, 0, 1, 0, 0),
        CompactBlockKey::with_mode(0x1000, ContextState::ZERO, &d1, 0, 0, 1, 0),
        CompactBlockKey::with_mode(0x1000, ContextState::ZERO, &d1, 0, 0, 0, 1),
    ];
    for v in variants {
        assert_ne!(base, v);
        assert!(!base.same_execution_domain(v));
    }
}

#[test]
fn mode_switching_zero_flush_and_l1_cache_coherence() {
    // 2-insn block: add; dec; jnz -4 (loops while RCX != 0)
    let code = [0x01u8, 0x02, 0x03, (-4i8) as u8];
    let mut emu = new_emu(&code);
    emu.set_reg("RAX", 0).expect("rax");
    emu.set_reg("RBX", 2).expect("rbx");
    emu.set_reg("RCX", 100).expect("rcx");

    let mut cfg = cfg_t2_eager();
    cfg.enable_chaining = false;
    let mut jit = JitEngine::new(cfg).expect("jit");

    let run_once = |jit: &mut JitEngine, emu: &mut Emulator| {
        let ex = jit.run(emu, 3).expect("run");
        assert_eq!(ex, EmuExit::StepLimit);
    };

    // USER mode compiles slot 1; second run hits L1.
    run_once(&mut jit, &mut emu);
    assert_eq!(jit.stats().active_slots, 1);
    assert_eq!(jit.stats().flushes, 0);
    let l1_before = jit.stats().l1_hits;
    run_once(&mut jit, &mut emu);
    assert_eq!(jit.stats().active_slots, 1);
    assert!(jit.stats().l1_hits > l1_before, "expected L1 hit on repeat");

    // KERNEL mode compiles distinct slot 2 without flushing USER slot.
    jit.set_mmu_mode(MmuMode::KERNEL);
    assert_eq!(jit.mmu_mode(), MmuMode::KERNEL);
    run_once(&mut jit, &mut emu);
    assert_eq!(jit.stats().active_slots, 2);
    assert_eq!(jit.stats().flushes, 0);

    // Intercept mask switch compiles slot 3 without flushing.
    jit.set_intercept_mask(0x0004);
    assert_eq!(jit.intercept_mask(), 0x0004);
    run_once(&mut jit, &mut emu);
    assert_eq!(jit.stats().active_slots, 3);
    assert_eq!(jit.stats().flushes, 0);

    // CALLOTHER epoch bump compiles slot 4 without flushing.
    let ep = jit.bump_callother_epoch();
    assert_eq!(ep, 1);
    assert_eq!(jit.callother_epoch(), 1);
    run_once(&mut jit, &mut emu);
    assert_eq!(jit.stats().active_slots, 4);
    assert_eq!(jit.stats().flushes, 0);

    // Shadow mode switch compiles slot 5 without flushing.
    jit.set_shadow_mode(ShadowTagMode::BitExact);
    assert_eq!(jit.shadow_mode(), ShadowTagMode::BitExact);
    run_once(&mut jit, &mut emu);
    assert_eq!(jit.stats().active_slots, 5);
    assert_eq!(jit.stats().flushes, 0);

    // Switching back to KERNEL / mask 0 / epoch 0 / shadow Off: note epoch is monotonic,
    // so check switching back to the exact active `(KERNEL, 0x0004, 1, BitExact)` vs `USER` in
    // epoch 1; switching `shadow_mode` back to `Off` hits slot 4 with zero extra compiles.
    let compiles_before = jit.stats().tier2_compiles;
    jit.set_shadow_mode(ShadowTagMode::Off);
    let l1_hits_before = jit.stats().l1_hits;
    run_once(&mut jit, &mut emu);
    assert_eq!(jit.stats().tier2_compiles, compiles_before);
    assert_eq!(jit.stats().active_slots, 5);
    assert!(jit.stats().l1_hits > l1_hits_before);

    // Invalidation clears/bumps epoch so L1 does not serve stale code.
    let inv = jit.invalidate_range(0x1000, 4).expect("inv");
    assert_eq!(inv, 5);
    let misses_before = jit.stats().l1_misses;
    run_once(&mut jit, &mut emu);
    assert!(jit.stats().l1_misses > misses_before);
    assert_eq!(jit.stats().active_slots, 1);
    assert!(jit.check_no_rwx().is_empty());
}

#[test]
fn simd_tier_and_opt_in_perf_map() {
    assert!(!JitConfig::default().enable_perf_map);
    let tier = host_simd_tier_name();
    assert!(
        matches!(tier, "scalar" | "simd128" | "avx2" | "avx512"),
        "unexpected simd tier: {tier}"
    );

    let code = [0x01u8, 0x02, 0x03, (-4i8) as u8];
    let mut emu = new_emu(&code);
    emu.set_reg("RAX", 0).expect("rax");
    emu.set_reg("RBX", 1).expect("rbx");
    emu.set_reg("RCX", 4).expect("rcx");

    let mut cfg = cfg_t2_eager();
    cfg.enable_perf_map = true;
    let mut jit = JitEngine::new(cfg).expect("jit");
    assert_eq!(jit.stats().host_simd_tier, tier);
    let _ex = jit.run(&mut emu, 9).expect("run");
    assert!(
        jit.stats().perf_map_symbols >= 1 || jit.stats().perf_map_errors >= 1,
        "perf_map registration must record success or error"
    );
    #[cfg(target_os = "linux")]
    if jit.stats().perf_map_symbols >= 1 {
        let path = format!("/tmp/perf-{}.map", std::process::id());
        let contents = std::fs::read_to_string(&path).expect("read perf map");
        assert!(
            contents.contains("gndli_t2_0x1000_"),
            "missing symbol in {path}"
        );
    }
}

/// # Safety
/// Unused stub helper for direct inline entry-guard verification.
unsafe extern "C" fn stub_load(_ctx: *mut JitContext, _addr: u64, _size: u32) -> u64 {
    0
}

/// # Safety
/// Unused stub helper for direct inline entry-guard verification.
unsafe extern "C" fn stub_store(_ctx: *mut JitContext, _addr: u64, _val: u64, _size: u32) -> u32 {
    STORE_STATUS_ABORT
}

/// # Safety
/// Unused stub helper for direct inline entry-guard verification.
unsafe extern "C" fn stub_space_load(
    _ctx: *mut JitContext,
    _sp: u32,
    _addr: u64,
    _size: u32,
) -> u64 {
    0
}

/// # Safety
/// Unused stub helper for direct inline entry-guard verification.
unsafe extern "C" fn stub_space_store(
    _ctx: *mut JitContext,
    _sp: u32,
    _addr: u64,
    _val: u64,
    _size: u32,
) -> u32 {
    STORE_STATUS_ABORT
}

/// # Safety
/// Unused stub helper for direct inline entry-guard verification.
unsafe extern "C" fn stub_uop(_ctx: *mut JitContext, _id: u32, _pc: u64) -> u32 {
    JitExitReason::BailoutToInterp as u32
}

/// # Safety
/// Unused stub helper for direct inline entry-guard verification.
unsafe extern "C" fn stub_bail(_ctx: *mut JitContext, _pc: u64) -> u32 {
    JitExitReason::BailoutToInterp as u32
}

/// # Safety
/// Unused stub helper for direct inline entry-guard verification.
unsafe extern "C" fn stub_bp(_ctx: *mut JitContext) -> u32 {
    JitExitReason::Breakpoint as u32
}

static STUB_HELPERS: JitHelpers = JitHelpers {
    mem_load: stub_load,
    mem_store: stub_store,
    space_load: stub_space_load,
    space_store: stub_space_store,
    call_other: stub_uop,
    bailout: stub_bail,
    float_op: stub_uop,
    breakpoint_hook: stub_bp,
};

#[test]
fn shadow_untainted_fast_path_and_tainted_bailout() {
    let code = [0x01u8, 0x02, 0x03, (-4i8) as u8];
    let mut emu = new_emu(&code);
    emu.set_reg("RAX", 0).expect("rax");
    emu.set_reg("RBX", 5).expect("rbx");
    emu.set_reg("RCX", 50).expect("rcx");

    let mut jit = JitEngine::new(cfg_t2_eager()).expect("jit");
    jit.set_shadow_mode(ShadowTagMode::LabelU32);
    jit.set_shadow_nonzero_mask(0);

    // Clean mask: runs natively in Tier-2.
    assert_eq!(
        jit.run(&mut emu, 30).expect("run clean"),
        EmuExit::StepLimit
    );
    assert_eq!(emu.get_reg("RAX").expect("rax"), 50);
    assert_eq!(jit.stats().tier2_insns, 30);
    assert_eq!(jit.stats().tier0_insns, 0);

    // Non-zero mask: bails out cleanly to Tier-0 without retiring any Tier-2 instructions.
    jit.set_shadow_nonzero_mask(0b100);
    assert_eq!(jit.shadow_nonzero_mask(), 0b100);
    let t2_before = jit.stats().tier2_insns;
    let bail_before = jit.stats().bailouts;
    assert_eq!(
        jit.run(&mut emu, 6).expect("run tainted"),
        EmuExit::StepLimit
    );
    assert_eq!(emu.get_reg("RAX").expect("rax"), 60);
    assert_eq!(jit.stats().tier2_insns, t2_before);
    assert_eq!(jit.stats().tier0_insns, 6);
    assert!(jit.stats().bailouts > bail_before);

    // Clearing via `set_shadow_active(false)` resumes native Tier-2.
    jit.set_shadow_active(true);
    assert_ne!(jit.shadow_nonzero_mask(), 0);
    jit.set_shadow_active(false);
    assert_eq!(jit.shadow_nonzero_mask(), 0);
    assert_eq!(
        jit.run(&mut emu, 9).expect("run clean2"),
        EmuExit::StepLimit
    );
    assert_eq!(emu.get_reg("RAX").expect("rax"), 75);
    assert_eq!(jit.stats().tier2_insns, t2_before + 9);

    // Verify the compiled Tier-2 machine code itself enforces `shadow_nonzero_mask != 0` on entry.
    let key = CompactBlockKey::with_mode(
        0x1000,
        ContextState::ZERO,
        &emu.spec_digest(),
        0,
        0,
        MmuMode::USER.raw(),
        ShadowTagMode::LabelU32.as_u8(),
    );
    let cache = jit.code_cache().expect("cache");
    let blk = cache.get(&key).expect("compiled shadow block");
    let entry = cache.resolve_entry(blk).expect("entry fn");
    let mut regs = [0u8; 128];
    let mut uniq = [0u8; 64];
    regs[8..16].copy_from_slice(&7u64.to_le_bytes());
    regs[16..24].copy_from_slice(&3u64.to_le_bytes());
    let mut frame = ShadowJitFrame::new(JitContext {
        regs_ptr: regs.as_mut_ptr(),
        regs_len: regs.len(),
        unique_ptr: uniq.as_mut_ptr(),
        unique_len: uniq.len(),
        emu_ptr: core::ptr::null_mut::<c_void>(),
        next_pc: 0,
        next_ctx_w0: 0,
        exit_reason: 0,
        insns_executed: 0,
        icount_budget: 9,
        helper_table: &raw const STUB_HELPERS,
        tlb_read: core::ptr::null(),
        tlb_write: core::ptr::null(),
        tlb_mask: 0,
        shadow_nonzero_mask: 0x10,
        tlb_rw: core::ptr::null(),
    });
    #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
    {
        // SAFETY: `entry` is a live `CallConv::Tail` Tier-2 block matching SystemV on x86_64 Unix;
        // `frame` is a live `ShadowJitFrame` with `ctx` at offset 0 and full-frame provenance via
        // `as_ctx_ptr`; buffers cover `min_regs_bytes`/`min_unique_bytes` and no memory ops run.
        let raw = unsafe { entry(frame.as_ctx_ptr()) };
        assert_eq!(JitExitReason::from_u32(raw), JitExitReason::BailoutToInterp);
        assert_eq!(frame.ctx.insns_executed, 0);
        assert_eq!(frame.ctx.next_pc, 0x1000);
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("rax")), 0);

        frame.ctx.shadow_nonzero_mask = 0;
        frame.ctx.exit_reason = 0;
        // SAFETY: same live `entry`, `ShadowJitFrame`, and pinned buffers; `shadow_nonzero_mask` cleared.
        let raw2 = unsafe { entry(frame.as_ctx_ptr()) };
        assert_ne!(
            JitExitReason::from_u32(raw2),
            JitExitReason::BailoutToInterp
        );
        assert_eq!(frame.ctx.insns_executed, 9);
        assert_eq!(u64::from_le_bytes(regs[0..8].try_into().expect("rax")), 21);
    }
}

#[test]
fn cross_domain_chaining_is_refused() {
    // 0x1000: call 0x1004 (1 B); 0x1001..0x1003: pad; 0x1004: add; dec; jnz -4
    let code = [0x08u8, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, (-4i8) as u8];
    let mut emu = new_emu(&code);
    emu.set_reg("RAX", 0).expect("rax");
    emu.set_reg("RBX", 1).expect("rbx");
    emu.set_reg("RCX", 50).expect("rcx");

    let mut jit = JitEngine::new(cfg_t2_eager()).expect("jit");
    // Compile 0x1004 under KERNEL.
    jit.set_mmu_mode(MmuMode::KERNEL);
    emu.set_pc(Address::new(RAM_SP, 0x1004));
    assert_eq!(
        jit.run(&mut emu, 3).expect("run kernel"),
        EmuExit::StepLimit
    );

    // Compile 0x1000 under USER with budget=1 (only the `call 0x1004` executes).
    jit.set_mmu_mode(MmuMode::USER);
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    let links_before = jit.stats().chain_links;
    assert_eq!(
        jit.run(&mut emu, 1).expect("run user call"),
        EmuExit::StepLimit
    );
    assert_eq!(emu.pc().offset, 0x1004);
    assert_eq!(
        jit.stats().chain_links,
        links_before,
        "USER caller must not chain to KERNEL callee"
    );

    let key_caller = CompactBlockKey::with_mode(
        0x1000,
        ContextState::ZERO,
        &emu.spec_digest(),
        0,
        0,
        MmuMode::USER.raw(),
        ShadowTagMode::Off.as_u8(),
    );
    let key_callee_user = key_caller.with_pc(0x1004);
    let caller = jit
        .code_cache()
        .expect("cache")
        .get(&key_caller)
        .expect("caller");
    assert!(caller.chain_exits.iter().all(|e| e.linked_target.is_none()));

    // Now compile 0x1004 under USER: the pending edge from 0x1000@USER must link strictly to USER.
    assert_eq!(
        jit.run(&mut emu, 3).expect("run user callee"),
        EmuExit::StepLimit
    );
    let caller_after = jit
        .code_cache()
        .expect("cache")
        .get(&key_caller)
        .expect("caller");
    if !caller_after.chain_exits.is_empty() {
        let expected = JitCodeCache::supports_live_patching().then_some(key_callee_user);
        assert_eq!(caller_after.chain_exits[0].linked_target, expected);
    }
}

#[test]
fn emulator_shadow_and_mmu_mode_sync() {
    let code = [0x01u8, 0x02, 0x03, (-4i8) as u8];
    let mut emu = new_emu(&code);
    emu.set_reg("RAX", 0).expect("rax");
    emu.set_reg("RBX", 3).expect("rbx");
    emu.set_reg("RCX", 40).expect("rcx");
    emu.set_shadow_mode(ShadowTagMode::BitExact);

    let mut jit = JitEngine::new(cfg_t2_eager()).expect("jit");
    // Clean `Emulator` shadow mask runs natively in Tier-2.
    assert_eq!(jit.run(&mut emu, 12).expect("clean"), EmuExit::StepLimit);
    assert_eq!(jit.stats().tier2_insns, 12);
    assert_eq!(jit.stats().tier0_insns, 0);

    // Tainting a register directly on `Emulator` runs inline `BitExact` Tier-2 with zero flush.
    emu.shadow_mut().set_reg_range(R_RAX as usize, 8, 1);
    assert_ne!(emu.reg_shadow_nonzero_mask(), 0);
    let snap = emu.snapshot();
    let mut ref_emu = new_emu(&code);
    ref_emu.restore(&snap);
    assert_eq!(ref_emu.run(3), EmuExit::StepLimit);
    assert_eq!(jit.run(&mut emu, 3).expect("tainted"), EmuExit::StepLimit);
    assert_eq!(jit.stats().tier2_insns, 15);
    assert_eq!(jit.stats().tier0_insns, 0);
    assert_eq!(
        emu.reg_shadow_nonzero_mask(),
        ref_emu.reg_shadow_nonzero_mask()
    );
    assert_eq!(
        emu.get_reg("RAX").expect("rax"),
        ref_emu.get_reg("RAX").expect("rax")
    );
    assert_eq!(jit.stats().flushes, 0);

    // Clearing the register shadow returns to the clean Tier-2 fast path without flushing.
    emu.shadow_mut().set_reg_range(R_RAX as usize, 8, 0);
    assert_eq!(emu.reg_shadow_nonzero_mask(), 0);
    assert_eq!(jit.run(&mut emu, 6).expect("clean2"), EmuExit::StepLimit);
    assert_eq!(jit.stats().tier2_insns, 21);
    assert_eq!(jit.stats().flushes, 0);

    // Switching `Emulator::set_mmu_mode` creates a second slot without flushing.
    let slots_before = jit.stats().active_slots;
    emu.set_mmu_mode(MmuMode::KERNEL);
    assert_eq!(jit.run(&mut emu, 3).expect("kernel"), EmuExit::StepLimit);
    assert_eq!(jit.mmu_mode(), MmuMode::KERNEL);
    assert_eq!(jit.stats().active_slots, slots_before + 1);
    assert_eq!(jit.stats().flushes, 0);
}

#[test]
fn mru_rw_tlb_soundness_perms_cow_unaligned_and_wrap() {
    // 0x1000: load32 [rbx]; store32 [rbx]; add; dec; jnz -5 (exercises both LoadRam & StoreRam)
    // 0x1010: load32 [rbx]
    // 0x1020: store32 [rbx]
    let mut code = vec![0u8; 0x30];
    code[0..6].copy_from_slice(&[0x09, 0x0A, 0x01, 0x02, 0x03, (-5i8) as u8]);
    code[0x10] = 0x09;
    code[0x20] = 0x0A;

    let mut emu = new_emu(&code);
    // Data pages at 0x2000 (RW), 0x3000 (RW, contiguous for cross-page), 0x4000 (RO), 0x5000 (WO).
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x3000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map 0x3000");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x4000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map 0x4000");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x4000), &0x1122_3344u32.to_le_bytes())
        .expect("seed 0x4000");
    emu.mmu_mut()
        .protect_range(
            Address::new(RAM_SP, 0x4000),
            0x1000,
            PagePerm::READ | PagePerm::MAP | PagePerm::INIT,
        )
        .expect("protect RO");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM_SP, 0x5000),
            0x1000,
            PagePerm::MAP | PagePerm::WRITE | PagePerm::INIT,
        )
        .expect("map WO");
    // Seed pattern across 0x2FFC..0x3004 for unaligned and cross-page accesses.
    let pat = [0x10u8, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80];
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x2FFC), &pat)
        .expect("seed cross");

    let mut jit = JitEngine::new(cfg_t2_eager()).expect("jit");

    // 1. Prime MRU RW on 0x2000 (aligned).
    emu.set_reg("RBX", 0x2000).expect("rbx");
    emu.set_reg("RAX", 0xDEAD_BEEF).expect("rax");
    emu.set_pc(Address::new(RAM_SP, 0x1020));
    assert_eq!(jit.run(&mut emu, 1).expect("w"), EmuExit::StepLimit);

    // 2. CoW snapshot before write; overwrite via Tier-2; restore snapshot must revert.
    let snap = emu.mmu_mut().snapshot();
    emu.set_reg("RBX", 0x2000).expect("rbx");
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    emu.set_reg("RCX", 1).expect("rcx");
    assert_eq!(jit.run(&mut emu, 2).expect("rw cow"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("RAX").expect("rax") as u32, 0xDEAD_BEEF);
    emu.set_reg("RAX", 0xCAFE_BABE).expect("rax");
    emu.set_pc(Address::new(RAM_SP, 0x1020));
    assert_eq!(jit.run(&mut emu, 1).expect("w cow"), EmuExit::StepLimit);
    let mut got = [0u8; 4];
    emu.mmu()
        .read_bytes_ro(Address::new(RAM_SP, 0x2000), &mut got)
        .expect("rd");
    assert_eq!(u32::from_le_bytes(got), 0xCAFE_BABE);
    emu.mmu_mut().restore(&snap);
    emu.set_pc(Address::new(RAM_SP, 0x1010));
    assert_eq!(jit.run(&mut emu, 1).expect("r snap"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("RAX").expect("rax") as u32, 0xDEAD_BEEF);

    // 3. Unaligned (0x2FFD) and cross-page (0x2FFE) 4-byte reads.
    for (addr, expected) in [(0x2FFDu64, 0x5040_3020u32), (0x2FFEu64, 0x6050_4030u32)] {
        emu.set_reg("RBX", u128::from(addr)).expect("rbx");
        emu.set_pc(Address::new(RAM_SP, 0x1010));
        assert_eq!(jit.run(&mut emu, 1).expect("unaligned"), EmuExit::StepLimit);
        assert_eq!(emu.get_reg("RAX").expect("rax") as u32, expected);
    }

    // 4. RO page read succeeds; RO page write faults.
    emu.set_reg("RBX", 0x4000).expect("rbx");
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    let ex_ro = jit.run(&mut emu, 2).expect("ro rw");
    assert!(matches!(ex_ro, EmuExit::MemFault { .. }), "got {ex_ro:?}");
    assert_eq!(emu.get_reg("RAX").expect("rax") as u32, 0x1122_3344);

    // 5. WO page write succeeds; WO page read faults.
    emu.set_reg("RBX", 0x5000).expect("rbx");
    emu.set_reg("RAX", 0x5566_7788).expect("rax");
    emu.set_pc(Address::new(RAM_SP, 0x1020));
    assert_eq!(jit.run(&mut emu, 1).expect("wo w"), EmuExit::StepLimit);
    emu.set_pc(Address::new(RAM_SP, 0x1010));
    let ex_wo = jit.run(&mut emu, 1).expect("wo r");
    assert!(matches!(ex_wo, EmuExit::MemFault { .. }), "got {ex_wo:?}");

    // 6. Top-of-space wrapping address must never false-hit `TLB_INVALID_TAG` (`u64::MAX`).
    emu.set_reg("RBX", u128::from(u64::MAX - 2)).expect("rbx");
    emu.set_pc(Address::new(RAM_SP, 0x1010));
    let ex_wrap = jit.run(&mut emu, 1).expect("wrap r");
    assert!(
        matches!(ex_wrap, EmuExit::MemFault { .. }),
        "got {ex_wrap:?}"
    );
}

#[test]
fn shadow_tainted_memory_bails_to_tier0_on_load_and_store() {
    let cfg = JitConfig {
        enable_t1: true,
        enable_t2: true,
        policy: TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 2,
        },
        ..JitConfig::default()
    };

    // BitExact tainted RAM load with clean regs must bail to Tier-0 and taint RAX.
    let mut emu = new_emu(&[0x05u8, 0x03, (-3i8) as u8]);
    emu.mmu_mut()
        .write_bytes(
            Address::new(RAM_SP, 0x2000),
            &0x1122_3344_5566_7788u64.to_le_bytes(),
        )
        .expect("seed");
    emu.set_reg("RBX", 0x2000).expect("rbx");
    emu.set_reg("RCX", 1).expect("rcx");
    emu.set_shadow_mode(ShadowTagMode::BitExact);
    emu.shadow().set_mem_range(0x2000, 8, 1);
    assert_eq!(emu.reg_shadow_nonzero_mask(), 0);
    assert_ne!(emu.shadow().plane.allocated_pages(), 0);

    let mut jit = JitEngine::new(cfg).expect("jit");
    assert_eq!(jit.run(&mut emu, 10).expect("run"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("RAX").expect("rax"), 0x1122_3344_5566_7788);
    assert_ne!(emu.reg_shadow_nonzero_mask(), 0);
    assert_eq!(emu.shadow_mut().get_reg_range(R_RAX as usize, 8), 1);
    assert!(jit.stats().tier2_insns > 0);
    assert_eq!(jit.stats().tier0_insns, 0);

    // LabelU32 clean store over tainted RAM must bail to Tier-0 and clear shadow tag.
    let mut emu2 = new_emu(&[0x06u8, 0x03, (-3i8) as u8]);
    emu2.set_reg("RAX", 0xdead_beef).expect("rax");
    emu2.set_reg("RBX", 0x2000).expect("rbx");
    emu2.set_reg("RCX", 1).expect("rcx");
    emu2.set_shadow_mode(ShadowTagMode::LabelU32);
    emu2.shadow().set_mem_range(0x2000, 8, 7);
    assert_eq!(emu2.reg_shadow_nonzero_mask(), 0);

    let mut jit2 = JitEngine::new(cfg).expect("jit2");
    assert_eq!(jit2.run(&mut emu2, 10).expect("run2"), EmuExit::StepLimit);
    assert_eq!(emu2.shadow_mut().get_mem_range(0x2000, 8), 0);
    assert_eq!(jit2.stats().tier2_insns, 0);
}

struct AliasTranslator;

impl VaTranslator for AliasTranslator {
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
        let pa_page = match vaddr & !0xFFF {
            0x1000 | 0x4000 => 0x1000,
            0x2000 | 0x3000 => 0x2_0000,
            _ => return Err(MemFaultKind::Unmapped),
        };
        Ok(VaTranslation {
            paddr: pa_page | (vaddr & 0xFFF),
            page_size: 4096,
            writable: true,
            executable: true,
        })
    }
}

#[test]
fn aliased_va_cow_break_and_smc_under_live_paging() {
    let dec: Arc<dyn Decoder> = Arc::new(TinyDecoder::new());
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    for pa in [0x1000u64, 0x2_0000] {
        emu.mmu_mut()
            .map_range(
                Address::new(RAM_SP, pa),
                0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map pa");
    }
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1000), &[0x05, 0x0D, 0x0B])
        .expect("code");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1020), &[0x01])
        .expect("code2");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x1030), &[0x0C])
        .expect("code3");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM_SP, 0x2_0000), &0x1111u64.to_le_bytes())
        .expect("seed pa");
    emu.mmu_mut()
        .set_translator(Some(Arc::new(AliasTranslator)));

    // 1. CoW-share PA 0x2_0000, load VA 0x2000, store VA 0x3000, reload VA 0x2000 in one block.
    let _snap = emu.snapshot();
    emu.set_reg("RBX", 0x2000).expect("rbx");
    emu.set_reg("RCX", 0x3000).expect("rcx");
    emu.set_pc(Address::new(RAM_SP, 0x1000));
    let mut jit = JitEngine::new(cfg_t2_eager()).expect("jit");
    assert_eq!(jit.run(&mut emu, 3).expect("cow alias"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("RAX").expect("rax"), 0x1111);
    assert_eq!(emu.get_reg("RCX").expect("rcx"), 0x9999);
    assert_eq!(jit.stats().tier2_insns, 3);

    // 2. Patch PA 0x1020 via alias VA 0x4020 (`add` -> `dec`); VA 0x1020 must see new opcode.
    emu.set_reg("RAX", 0).expect("rax");
    emu.set_reg("RBX", 5).expect("rbx");
    emu.set_reg("RCX", 0x4020).expect("rcx");
    emu.set_pc(Address::new(RAM_SP, 0x1020));
    assert_eq!(jit.run(&mut emu, 1).expect("add"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("RAX").expect("rax"), 5);
    let flushes_before = jit.stats().flushes;
    let inv_before = jit.stats().smc_invalidations;
    emu.set_pc(Address::new(RAM_SP, 0x1030));
    assert_eq!(jit.run(&mut emu, 1).expect("smc alias"), EmuExit::StepLimit);
    assert_eq!(jit.stats().flushes, flushes_before);
    assert!(jit.stats().smc_invalidations > inv_before);
    emu.set_reg("RCX", 10).expect("rcx");
    emu.set_pc(Address::new(RAM_SP, 0x1020));
    assert_eq!(jit.run(&mut emu, 1).expect("dec"), EmuExit::StepLimit);
    assert_eq!(emu.get_reg("RAX").expect("rax"), 5);
    assert_eq!(emu.get_reg("RCX").expect("rcx"), 9);
}

#[test]
#[should_panic(expected = "invalid MmuMode")]
fn set_mmu_mode_rejects_out_of_range() {
    let mut jit = JitEngine::new(JitConfig::interpreter_only()).expect("jit");
    jit.set_mmu_mode(MmuMode(16));
}
