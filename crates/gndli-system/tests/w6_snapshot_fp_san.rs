// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for:
//! 1. Unconditional AArch64 FP/SIMD trap flag refresh on `FastCoreSnapshot`, `ChipSnapshot`,
//!    and `SnapshotV4` restore (including into a fresh `Chip::new` or an `FPEN=3` guest).
//! 2. `MSR HCR_EL2` interception updating `HCR_EL2.E2H` FP/SIMD trap decoding.
//! 3. `PendingSysOp::A64FpCheck` exit propagation and non-doubled `icount` when `VBAR_ELx == 0`.
//! 4. Fast dirty-page restore (`Emulator::restore_dirty_from`) resetting `AsanLite`,
//!    `ShadowState`, `EmuExtras`, and `FidelityTracker` across `FuzzDriver` and `Chip`.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, ShadowTagMode, Varnode,
};
use gndli_emu::{
    AsanLite, DefaultUserOpHandler, EmuExit, Emulator, EmulatorConfig, PagePerm, UserOpContext,
    UserOpHandler, UserOpOutcome, Value, VmiBus,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp,
    RegisterDef, RegisterMap, SleighError, SpaceDef, UserOpId,
};
use gndli_system::{
    ChipId, ExceptionLevel, FuzzDriver, FuzzOutcome, InputTarget, Machine, MmioStubPolicy,
    PrivGuard, SnapshotV4, SysExit, aarch64_virt_map, aarch64_virt_with_ram,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

const CODE_VA: u64 = aarch64_virt_map::RAM_BASE;
const DATA_VA: u64 = aarch64_virt_map::RAM_BASE + 0x1000;
const VBAR_EL1_VA: u64 = aarch64_virt_map::RAM_BASE + 0x2000;
const VBAR_EL2_VA: u64 = aarch64_virt_map::RAM_BASE + 0x4000;
const UNMAPPED_VA: u64 = 0xdead_0000;
const SYNC_SPX_OFFSET: u64 = 0x200;
const EC_FP_SIMD: u64 = 0x07;
const FPEN_ALLOW_ALL: u64 = 3 << 20;
const CPTR_TFP_BIT: u64 = 1 << 10;
const HCR_E2H_BIT: u64 = 1 << 34;

const INSN_MSR_CPACR_X0: u32 = 0xd518_1040;
const INSN_MSR_HCR_X0: u32 = 0xd51c_1100;
const INSN_MSR_HCR_XZR: u32 = 0xd51c_111f;
const INSN_FADD_S0: u32 = 0x1e20_2800;
const INSN_LDR_D0_X0: u32 = 0xfd40_0000;
const INSN_NOP: u32 = 0xd503_201f;
const INSN_ALLOC_AND_TAINT: u32 = 0x0000_0001;

struct A64MiniDec {
    isa: IsaInfo,
}

impl A64MiniDec {
    fn new() -> Arc<Self> {
        let names = [
            "x0",
            "x1",
            "d0",
            "pc",
            "sp",
            "sp_el0",
            "sp_el1",
            "sp_el2",
            "spsel",
            "daif",
            "currentel",
            "vbar_el1",
            "vbar_el2",
            "elr_el1",
            "elr_el2",
            "spsr_el1",
            "spsr_el2",
            "esr_el1",
            "esr_el2",
            "far_el1",
            "far_el2",
            "cpacr_el1",
            "cptr_el2",
            "hcr_el2",
        ];
        let regs: Vec<RegisterDef> = names
            .iter()
            .enumerate()
            .map(|(idx, &name)| RegisterDef {
                name: name.into(),
                offset: (idx as u64) * 8,
                size: 8,
            })
            .collect();
        Arc::new(Self {
            isa: IsaInfo {
                language_id: "w6:a64:mini".to_string(),
                arch: ArchId::Aarch64,
                endian: Endianness::Little,
                addr_bits: 64,
                spaces: vec![
                    SpaceDef {
                        id: RAM,
                        name: "ram".into(),
                        kind: AddressSpaceKind::Ram,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: false,
                        is_default: true,
                    },
                    SpaceDef {
                        id: CONST,
                        name: "const".into(),
                        kind: AddressSpaceKind::Constant,
                        addr_bytes: 8,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                    SpaceDef {
                        id: REG,
                        name: "register".into(),
                        kind: AddressSpaceKind::Register,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                    SpaceDef {
                        id: UNIQUE,
                        name: "unique".into(),
                        kind: AddressSpaceKind::Unique,
                        addr_bytes: 4,
                        wordsize: 1,
                        big_endian: false,
                        is_default: false,
                    },
                ],
                default_space: RAM,
                const_space: CONST,
                register_space: REG,
                unique_space: UNIQUE,
                registers: RegisterMap::new(REG, regs),
                context_fields: Vec::new(),
                user_ops: vec!["alloc_probe".to_string()],
                program_counter: Some("pc".to_string()),
                stack_pointer: Some("sp".to_string()),
                default_context: ContextState::default(),
                noflow_mask: ContextState::default(),
                max_inst_len: 4,
                unique_base: 0,
                unique_mask: 0,
            },
        })
    }

    fn vn(&self, name: &str) -> Varnode {
        self.isa.registers.varnode_by_name(name).expect("reg")
    }
}

fn cval(offset: u64, size: u32) -> Varnode {
    Varnode {
        space: CONST,
        offset,
        size,
    }
}

fn copy_inst(addr: Address, dst: Varnode, src: Varnode, ctx: ContextState) -> DecodedInst {
    DecodedInst {
        addr,
        len: 4,
        mnemonic: "msr".to_string(),
        operands_text: String::new(),
        ops: vec![PcodeInst {
            op: PcodeOp::Copy,
            output: Some(dst),
            inputs: vec![src],
            target_space: None,
            user_op: None,
        }],
        delay_slot_bytes: 0,
        next_context: ctx,
        context_commits: Vec::new(),
    }
}

impl Decoder for A64MiniDec {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x6c; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        if bytes.len() < 4 {
            return Err(SleighError::Decode {
                addr,
                detail: "short".to_string(),
            });
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        match word {
            INSN_MSR_CPACR_X0 => Ok(copy_inst(addr, self.vn("cpacr_el1"), self.vn("x0"), ctx)),
            INSN_MSR_HCR_X0 => Ok(copy_inst(addr, self.vn("hcr_el2"), self.vn("x0"), ctx)),
            INSN_MSR_HCR_XZR => Ok(copy_inst(addr, self.vn("hcr_el2"), cval(0, 8), ctx)),
            INSN_FADD_S0 | INSN_NOP => Ok(DecodedInst {
                addr,
                len: 4,
                mnemonic: if word == INSN_FADD_S0 { "fadd" } else { "nop" }.to_string(),
                operands_text: String::new(),
                ops: Vec::new(),
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            }),
            INSN_LDR_D0_X0 => Ok(DecodedInst {
                addr,
                len: 4,
                mnemonic: "ldr".to_string(),
                operands_text: "d0, [x0]".to_string(),
                ops: vec![PcodeInst {
                    op: PcodeOp::Load,
                    output: Some(self.vn("d0")),
                    inputs: vec![cval(0, 4), self.vn("x0")],
                    target_space: Some(RAM),
                    user_op: None,
                }],
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            }),
            INSN_ALLOC_AND_TAINT => Ok(DecodedInst {
                addr,
                len: 4,
                mnemonic: "alloc_probe".to_string(),
                operands_text: String::new(),
                ops: vec![PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![cval(0, 4)],
                    target_space: None,
                    user_op: Some(UserOpId(0)),
                }],
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            }),
            _ => Err(SleighError::Decode {
                addr,
                detail: format!("unknown {word:#010x}"),
            }),
        }
    }
}

fn new_a64_machine() -> Machine {
    aarch64_virt_with_ram(A64MiniDec::new(), 0x10_000).expect("aarch64_virt_with_ram")
}

fn write_words(m: &mut Machine, base: u64, words: &[u32]) {
    let mut raw = Vec::with_capacity(words.len() * 4);
    for &w in words {
        raw.extend_from_slice(&w.to_le_bytes());
    }
    m.chip_mut(ChipId(0))
        .expect("chip")
        .load_bytes(base, &raw)
        .expect("load_bytes");
}

fn set_r(emu: &mut Emulator, name: &str, val: u64) {
    emu.set_reg(name, u128::from(val)).expect(name);
}

fn get_r(emu: &Emulator, name: &str) -> u64 {
    emu.get_reg(name).expect(name) as u64
}

fn alloc_and_free(emu: &mut Emulator, size: u64) -> u64 {
    let mut mmu = std::mem::take(emu.mmu_mut());
    let asan = emu.asan_mut().expect("asan");
    let ptr = asan.alloc(&mut mmu, size, 16).expect("alloc");
    mmu.write_bytes(Address::new(RAM, ptr), &[0x5a])
        .expect("write");
    asan.free(&mut mmu, ptr, Address::new(RAM, CODE_VA))
        .expect("free");
    *emu.mmu_mut() = mmu;
    ptr
}

#[test]
fn a64_fp_trap_restores_across_all_snapshot_types_and_tracks_hcr_el2() {
    let mut m = new_a64_machine();
    write_words(&mut m, CODE_VA, &[INSN_FADD_S0, INSN_NOP]);
    write_words(&mut m, CODE_VA + 0x100, &[INSN_MSR_CPACR_X0, INSN_FADD_S0]);
    write_words(
        &mut m,
        CODE_VA + 0x200,
        &[
            INSN_MSR_HCR_X0,
            INSN_FADD_S0,
            INSN_MSR_HCR_XZR,
            INSN_FADD_S0,
        ],
    );
    write_words(&mut m, VBAR_EL1_VA + SYNC_SPX_OFFSET, &[INSN_NOP]);
    write_words(&mut m, VBAR_EL2_VA + SYNC_SPX_OFFSET, &[INSN_NOP]);

    let chip = m.chip_mut(ChipId(0)).expect("chip");
    chip.set_auto_sync_paging(true);
    chip.set_priv_guard(PrivGuard::disabled());
    chip.el3_mut().expect("el3").current_el = ExceptionLevel::El1;
    set_r(chip.emu_mut(), "spsel", 1);
    set_r(chip.emu_mut(), "vbar_el1", VBAR_EL1_VA);
    set_r(chip.emu_mut(), "vbar_el2", VBAR_EL2_VA);
    set_r(chip.emu_mut(), "cpacr_el1", 0);
    set_r(chip.emu_mut(), "cptr_el2", 0);
    set_r(chip.emu_mut(), "hcr_el2", 0);
    set_r(chip.emu_mut(), "esr_el1", 0);
    chip.emu_mut().set_pc(Address::new(RAM, CODE_VA));
    chip.sync_a64_fp_trap();

    let chip_snap = chip.snapshot().expect("chip snapshot");
    let fast_snap = chip
        .capture_fast_core_snapshot(false)
        .expect("fast snapshot");
    let v4_snap = SnapshotV4::capture(&mut m).expect("v4 snapshot");

    let enable_fp_via_guest = |m: &mut Machine| {
        let c = m.chip_mut(ChipId(0)).expect("chip");
        set_r(c.emu_mut(), "x0", FPEN_ALLOW_ALL);
        set_r(c.emu_mut(), "esr_el1", 0);
        c.emu_mut().set_pc(Address::new(RAM, CODE_VA + 0x100));
        let _ex = c.run_instructions(2).expect("msr + fadd");
        assert_eq!(c.emu().pc().offset, CODE_VA + 0x108);
        assert_eq!(get_r(c.emu(), "esr_el1"), 0);
    };
    let assert_el1_fp_traps = |m: &mut Machine, label: &str| {
        let c = m.chip_mut(ChipId(0)).expect("chip");
        set_r(c.emu_mut(), "esr_el1", 0);
        let _ex = c.run_instructions(1).expect(label);
        assert_eq!(
            c.emu().pc().offset,
            VBAR_EL1_VA + SYNC_SPX_OFFSET,
            "{label}: expected trap to VBAR_EL1+0x200"
        );
        assert_eq!(
            get_r(c.emu(), "esr_el1") >> 26,
            EC_FP_SIMD,
            "{label}: expected EC=0x07"
        );
    };

    // FastCoreSnapshot restore after guest enabled FP (FPEN=3).
    enable_fp_via_guest(&mut m);
    let _rep = m
        .chip_mut(ChipId(0))
        .expect("chip")
        .restore_fast_core_snapshot_report(&fast_snap)
        .expect("restore fast");
    assert_el1_fp_traps(&mut m, "FastCoreSnapshot");

    // ChipSnapshot restore after guest enabled FP (FPEN=3).
    enable_fp_via_guest(&mut m);
    m.chip_mut(ChipId(0))
        .expect("chip")
        .restore(&chip_snap)
        .expect("restore chip");
    assert_el1_fp_traps(&mut m, "ChipSnapshot");

    // SnapshotV4 restore into both the FPEN=3 chip and a brand-new Chip::new.
    enable_fp_via_guest(&mut m);
    v4_snap.apply_to(&mut m).expect("apply v4 to existing");
    assert_el1_fp_traps(&mut m, "SnapshotV4 existing");

    let mut fresh = new_a64_machine();
    v4_snap.apply_to(&mut fresh).expect("apply v4 to fresh");
    assert_el1_fp_traps(&mut fresh, "SnapshotV4 fresh Chip::new");

    // CPTR_EL2.TFP=1 restored into an FPEN=3, TFP=0 chip must also trap to EL2.
    {
        let c = fresh.chip_mut(ChipId(0)).expect("chip");
        c.el3_mut().expect("el3").current_el = ExceptionLevel::El2;
        set_r(c.emu_mut(), "cpacr_el1", FPEN_ALLOW_ALL);
        set_r(c.emu_mut(), "cptr_el2", CPTR_TFP_BIT);
        set_r(c.emu_mut(), "hcr_el2", 0);
        set_r(c.emu_mut(), "esr_el2", 0);
        c.emu_mut().set_pc(Address::new(RAM, CODE_VA));
        c.sync_a64_fp_trap();
    }
    let tfp_snap = fresh
        .chip_mut(ChipId(0))
        .expect("chip")
        .snapshot()
        .expect("tfp snap");
    set_r(
        fresh.chip_mut(ChipId(0)).expect("chip").emu_mut(),
        "cptr_el2",
        0,
    );
    fresh.chip_mut(ChipId(0)).expect("chip").sync_a64_fp_trap();
    enable_fp_via_guest(&mut fresh);
    fresh
        .chip_mut(ChipId(0))
        .expect("chip")
        .restore(&tfp_snap)
        .expect("restore tfp");
    let _ex = fresh
        .chip_mut(ChipId(0))
        .expect("chip")
        .run_instructions(1)
        .expect("tfp trap");
    assert_eq!(
        get_r(fresh.chip(ChipId(0)).expect("chip").emu(), "esr_el2") >> 26,
        EC_FP_SIMD
    );

    // MSR HCR_EL2 toggling E2H updates CPTR_EL2 layout (TFP=0, FPEN=0 -> traps only when E2H=1).
    let c = m.chip_mut(ChipId(0)).expect("chip");
    c.el3_mut().expect("el3").current_el = ExceptionLevel::El2;
    set_r(c.emu_mut(), "cpacr_el1", FPEN_ALLOW_ALL);
    set_r(c.emu_mut(), "cptr_el2", 0);
    set_r(c.emu_mut(), "hcr_el2", 0);
    set_r(c.emu_mut(), "esr_el2", 0);
    c.sync_a64_fp_trap();
    set_r(c.emu_mut(), "x0", HCR_E2H_BIT);
    c.emu_mut().set_pc(Address::new(RAM, CODE_VA + 0x200));
    let _ex_e2h_on = c.run_instructions(2).expect("msr hcr_el2=E2H + fadd");
    assert_eq!(c.emu().pc().offset, VBAR_EL2_VA + SYNC_SPX_OFFSET);
    assert_eq!(get_r(c.emu(), "esr_el2") >> 26, EC_FP_SIMD);

    // Clearing E2H via MSR HCR_EL2, xzr disables the trap again without manual sync_a64_fp_trap.
    set_r(c.emu_mut(), "esr_el2", 0);
    c.emu_mut().set_pc(Address::new(RAM, CODE_VA + 0x208));
    let _ex_e2h_off = c.run_instructions(2).expect("msr hcr_el2=0 + fadd");
    assert_eq!(c.emu().pc().offset, CODE_VA + 0x210);
    assert_eq!(get_r(c.emu(), "esr_el2"), 0);
}

#[test]
fn a64_fp_check_vbar_zero_propagates_exit_and_counts_icount_once() {
    let mut m = new_a64_machine();
    write_words(&mut m, CODE_VA, &[INSN_FADD_S0, INSN_LDR_D0_X0, INSN_NOP]);
    let c = m.chip_mut(ChipId(0)).expect("chip");
    c.set_auto_sync_paging(true);
    c.set_priv_guard(PrivGuard::disabled());
    c.set_mmio_stub_policy(MmioStubPolicy::TrapAsUnmodeled);
    c.el3_mut().expect("el3").current_el = ExceptionLevel::El1;
    set_r(c.emu_mut(), "cpacr_el1", 0);
    set_r(c.emu_mut(), "vbar_el1", 0);
    set_r(c.emu_mut(), "vbar_el2", 0);
    c.sync_a64_fp_trap();

    // 1. Succeeding FP instruction counts exactly +1 icount and +1 cycle (not double-counted).
    c.emu_mut().set_pc(Address::new(RAM, CODE_VA));
    let ic_before = c.emu().icount();
    let cy_before = c.cycles();
    let ex_ok = c.run_instructions(1).expect("fadd");
    assert!(matches!(ex_ok, SysExit::QuantumLimit), "got {ex_ok:?}");
    assert_eq!(c.emu().pc().offset, CODE_VA + 4);
    assert_eq!(c.emu().icount(), ic_before + 1);
    assert_eq!(c.cycles(), cy_before + 1);

    // 2. Faulting FP load propagates unmapped access / bus fault instead of QuantumLimit.
    set_r(c.emu_mut(), "x0", UNMAPPED_VA);
    let ic_fault = c.emu().icount();
    let ex_fault = c.run_instructions(100).expect("ldr fault");
    assert!(
        matches!(
            ex_fault,
            SysExit::BusFault {
                addr: UNMAPPED_VA,
                ..
            } | SysExit::UnmodeledAccess {
                addr: UNMAPPED_VA,
                ..
            }
        ),
        "expected fault exit at {UNMAPPED_VA:#x}, got {ex_fault:?}"
    );
    assert_eq!(c.emu().pc().offset, CODE_VA + 4);
    assert_eq!(c.emu().icount(), ic_fault);

    // 3. FP load hitting a user read watchpoint propagates EmuExit::Watchpoint.
    c.add_watchpoint(DATA_VA, 8, true, false)
        .expect("watchpoint");
    set_r(c.emu_mut(), "x0", DATA_VA);
    let ex_wp = c.run_instructions(100).expect("ldr wp");
    assert!(
        matches!(
            ex_wp,
            SysExit::EmuExit {
                exit: EmuExit::Watchpoint {
                    addr,
                    is_write: false
                },
                ..
            } if addr.offset == DATA_VA
        ),
        "expected Watchpoint at {DATA_VA:#x}, got {ex_wp:?}"
    );

    // 4. FP load reading a mapped MMIO peripheral (PL031 RTC) completes in 1 step.
    c.remove_watchpoint(DATA_VA).expect("rm wp");
    set_r(c.emu_mut(), "x0", aarch64_virt_map::RTC_BASE);
    let ic_mmio = c.emu().icount();
    let ex_mmio = c.run_instructions(1).expect("ldr mmio");
    assert!(matches!(ex_mmio, SysExit::QuantumLimit), "got {ex_mmio:?}");
    assert_eq!(c.emu().pc().offset, CODE_VA + 8);
    assert_eq!(c.emu().icount(), ic_mmio + 1);

    // 5. Resuming past a software breakpoint on an FP instruction (and on an FP MMIO load)
    //    must execute the instruction instead of livelocking on SysExit::Breakpoint, and keep
    //    the breakpoint installed for subsequent hits.
    let bp_fadd = Address::new(RAM, CODE_VA);
    c.emu_mut().add_breakpoint(bp_fadd);
    c.emu_mut().set_pc(bp_fadd);
    let ic_bp = c.emu().icount();
    let ex_bp_hit = c.run_instructions(2).expect("bp hit");
    assert!(
        matches!(ex_bp_hit, SysExit::Breakpoint { addr, .. } if addr == bp_fadd),
        "expected Breakpoint at {CODE_VA:#x}, got {ex_bp_hit:?}"
    );
    assert_eq!(c.emu().pc().offset, CODE_VA);
    assert_eq!(c.emu().icount(), ic_bp);

    let ex_bp_resume = c.run_instructions(1).expect("bp resume");
    assert!(
        matches!(ex_bp_resume, SysExit::QuantumLimit),
        "resuming past FP breakpoint livelocked: {ex_bp_resume:?}"
    );
    assert_eq!(c.emu().pc().offset, CODE_VA + 4);
    assert_eq!(c.emu().icount(), ic_bp + 1);
    assert!(c.emu().has_breakpoint(bp_fadd));

    c.emu_mut().set_pc(bp_fadd);
    let ex_bp_rehit = c.run_instructions(1).expect("bp rehit");
    assert!(
        matches!(ex_bp_rehit, SysExit::Breakpoint { addr, .. } if addr == bp_fadd),
        "expected restored Breakpoint at {CODE_VA:#x}, got {ex_bp_rehit:?}"
    );

    let bp_mmio = Address::new(RAM, CODE_VA + 4);
    c.emu_mut().add_breakpoint(bp_mmio);
    set_r(c.emu_mut(), "x0", aarch64_virt_map::RTC_BASE);
    c.emu_mut().set_pc(bp_mmio);
    let ex_mbp_hit = c.run_instructions(1).expect("mmio bp hit");
    assert!(
        matches!(ex_mbp_hit, SysExit::Breakpoint { addr, .. } if addr == bp_mmio),
        "expected Breakpoint at {:#x}, got {ex_mbp_hit:?}",
        CODE_VA + 4
    );
    let ic_mbp = c.emu().icount();
    let ex_mbp_resume = c.run_instructions(1).expect("mmio bp resume");
    assert!(
        matches!(ex_mbp_resume, SysExit::QuantumLimit),
        "resuming past FP MMIO breakpoint livelocked: {ex_mbp_resume:?}"
    );
    assert_eq!(c.emu().pc().offset, CODE_VA + 8);
    assert_eq!(c.emu().icount(), ic_mbp + 1);
    assert!(c.emu().has_breakpoint(bp_mmio));
}

struct FidelityProbeHandler;

impl UserOpHandler for FidelityProbeHandler {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        if name == "alloc_probe" {
            ctx.fidelity
                .record("alloc_probe", ExecutionFidelity::Behavioral);
            return Ok(UserOpOutcome::Continue(None));
        }
        DefaultUserOpHandler.handle(user_op, name, args, out_size, ctx)
    }
}

#[test]
fn fast_dirty_restore_resets_asan_shadow_extras_and_fidelity() {
    const ASAN_BASE: u64 = 0x7000_0000;
    const ASAN_SIZE: u64 = 0x1000;
    const INPUT_VA: u64 = 0x5000_0000;
    const ITERS: usize = 32;

    let mut emu = Emulator::new(A64MiniDec::new(), EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, CODE_VA),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, DATA_VA),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, INPUT_VA),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map input");
    emu.mmu_mut()
        .write_bytes(
            Address::new(RAM, CODE_VA),
            &INSN_ALLOC_AND_TAINT.to_le_bytes(),
        )
        .expect("write probe");
    emu.set_pc(Address::new(RAM, CODE_VA));
    emu.set_asan(Some(AsanLite::new(RAM, ASAN_BASE, ASAN_SIZE, 16, 4)));
    emu.set_shadow_mode(ShadowTagMode::BitExact);
    let x1_vn = emu.isa_info().registers.varnode_by_name("x1").expect("x1");
    let x0_vn = emu.isa_info().registers.varnode_by_name("x0").expect("x0");
    // Baseline taint on x1 must survive; per-iteration taint on x0 and DATA_VA must clear.
    emu.shadow_mut()
        .set_reg_range(x1_vn.offset as usize, x1_vn.size as usize, 1);
    emu.set_user_op_handler(Box::new(FidelityProbeHandler));

    let mut drv = FuzzDriver::from_emulator(
        &mut emu,
        InputTarget::Memory {
            addr: INPUT_VA,
            max_len: 16,
            len_reg: None,
            zero_terminate: false,
        },
        1,
        1024,
        0,
    );

    let mut first_ptr = None;
    for iter in 0..ITERS {
        let ptr = alloc_and_free(&mut emu, 1024);
        match first_ptr {
            None => first_ptr = Some(ptr),
            Some(expected) => assert_eq!(ptr, expected, "iter {iter}: ASan cursor drifted"),
        }
        emu.shadow_mut()
            .set_reg_range(x0_vn.offset as usize, x0_vn.size as usize, 0xff);
        emu.shadow().set_mem_range(DATA_VA, 4, 0x0f);
        emu.extras_mut().vmi = Some(VmiBus::new());
        let res = drv.run_one(&mut emu, &[iter as u8]).expect("run_one");
        assert!(
            matches!(res.outcome, FuzzOutcome::Ok | FuzzOutcome::Timeout),
            "iter {iter}: unexpected outcome {:?}",
            res.outcome
        );
        let asan = emu.asan_mut().expect("asan");
        assert_eq!(asan.live_count(), 0);
        assert_eq!(asan.quarantine_count(), 0);
        assert_eq!(
            emu.shadow_mut()
                .get_reg_range(x0_vn.offset as usize, x0_vn.size as usize),
            0
        );
        assert_eq!(emu.shadow_mut().get_mem_range(DATA_VA, 4), 0);
        assert_eq!(
            emu.shadow_mut()
                .get_reg_range(x1_vn.offset as usize, x1_vn.size as usize),
            1
        );
        assert!(emu.fidelity().counts().is_empty());
        // Live VmiBus handle is preserved while snapshot-owned extras fields remain clear.
        assert!(emu.extras().and_then(|e| e.vmi.as_ref()).is_some());
    }

    // Also verify Chip::restore_fast_core_snapshot_report restores AsanLite + ShadowState.
    let mut m = new_a64_machine();
    let chip = m.chip_mut(ChipId(0)).expect("chip");
    chip.emu_mut()
        .set_asan(Some(AsanLite::new(RAM, ASAN_BASE, ASAN_SIZE, 16, 4)));
    chip.emu_mut().set_shadow_mode(ShadowTagMode::BitExact);
    let snap = chip.capture_fast_core_snapshot(false).expect("fast snap");
    for _ in 0..ITERS {
        let ptr = alloc_and_free(chip.emu_mut(), 1024);
        assert_eq!(Some(ptr), first_ptr);
        chip.emu_mut().shadow().set_mem_range(DATA_VA, 4, 0x33);
        let _rep = chip
            .restore_fast_core_snapshot_report(&snap)
            .expect("restore");
        assert_eq!(chip.emu_mut().asan_mut().expect("asan").live_count(), 0);
        assert_eq!(chip.emu_mut().shadow_mut().get_mem_range(DATA_VA, 4), 0);
    }

    // Verify clean fast path does not bump icount and restores dirty RAM.
    let mut clean = Emulator::new(A64MiniDec::new(), EmulatorConfig::default());
    clean
        .mmu_mut()
        .map_range(
            Address::new(RAM, DATA_VA),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map");
    clean
        .mmu_mut()
        .write_bytes(Address::new(RAM, DATA_VA), &[0x11])
        .expect("init");
    let clean_snap = clean.snapshot();
    clean.mmu_mut().begin_dirty_log();
    let ic0 = clean.icount();
    clean
        .mmu_mut()
        .write_bytes(Address::new(RAM, DATA_VA), &[0x22])
        .expect("mutate");
    let rep = clean.restore_dirty_from(&clean_snap, true);
    assert_eq!(rep.pages_restored, 1);
    assert_eq!(clean.icount(), ic0);
    let mut out = [0u8; 1];
    clean
        .mmu_mut()
        .read_bytes(Address::new(RAM, DATA_VA), &mut out)
        .expect("read");
    assert_eq!(out[0], 0x11);
}
