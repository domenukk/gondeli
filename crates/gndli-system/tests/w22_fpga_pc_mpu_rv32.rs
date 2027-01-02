//! Wave 22 tests: PC-MPU / alignment / width bus firewall enforcement, `RV32IMC + Zicsr`
//! `hot_isa` parity (Tier-0 and JIT), bare-metal M-mode traps, `W^X`, custom CSR handler,
//! sub-word MMIO rejection, and NMI injection.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, DEFAULT_RAM_SPACE};
use gndli_emu::{EmuExit, PagePerm};
use gndli_sleigh::{CompiledIsa, ExecutionFidelity, LanguageRegistry};
use gndli_system::chip::RiscvCsrHandler;
use gndli_system::{
    AccessKind, AccessPerms, BusError, BusFirewall, BusRouter, BusTxn, Chip, ChipConfig, ChipId,
    FirewallAction, FirewallPolicy, FirewallRule, Peripheral, SecurityState, SharedFabricFirewall,
    SysExit,
};

const CODE_BASE: u64 = 0x1000;
const CODE_SIZE: u64 = 0x3000;
const RAM_BASE: u64 = 0x2000_0000;
const RAM_SIZE: u64 = 0x2000;
const MMIO_BASE: u64 = 0x4000_5000;
const MMIO_SIZE: u64 = 0x1000;
const PC_ALLOW_LO: u64 = 0x1800;
const PC_ALLOW_HI: u64 = 0x2000;
const PC_DENY_SITE: u64 = 0x2800;
const MTVEC_ADDR: u64 = 0x1000;
const CUSTOM_CSR: u16 = 0x802;
const WORD_ONLY_MASK: u8 = 1 << 3;

const CSR_MSTATUS: u64 = 0x300;
const CSR_MTVEC: u64 = 0x305;
const CSR_MEPC: u64 = 0x341;
const CSR_MCAUSE: u64 = 0x342;
const CSR_MTVAL: u64 = 0x343;

fn load_rv32_isa(enable_hot: bool) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    let count = reg.scan_processors_dir(&dir).expect("scan gndli-specs");
    assert!(count > 0);
    let isa = reg
        .load_language_with_config("RISCV:LE:32:default", Some("gcc"), true)
        .expect("load RISCV:LE:32:default");
    let isa = if enable_hot {
        let hot = isa.with_hot_isa(true);
        assert!(hot.hot_isa_enabled(), "RV32 hot_isa must be enabled");
        hot
    } else {
        isa
    };
    Arc::new(isa)
}

#[derive(Default, Clone, Debug)]
struct MmioState {
    regs: BTreeMap<u64, u32>,
    write_count: u64,
    read_count: u64,
    last_write_pc: Option<u64>,
    last_read_pc: Option<u64>,
}

struct TestMmio {
    state: Arc<Mutex<MmioState>>,
}

impl Peripheral for TestMmio {
    fn name(&self) -> &str {
        "test-mmio"
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn size(&self) -> u64 {
        MMIO_SIZE
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let mut g = self.state.lock().expect("mmio lock");
        g.read_count += 1;
        g.last_read_pc = txn.initiator_pc;
        let val = g
            .regs
            .get(&(offset & !3))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = val[i % 4];
        }
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        let mut g = self.state.lock().expect("mmio lock");
        g.write_count += 1;
        g.last_write_pc = txn.initiator_pc;
        let mut bytes = g
            .regs
            .get(&(offset & !3))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        for (i, &b) in data.iter().enumerate() {
            if i < 4 {
                bytes[i] = b;
            }
        }
        let _prev = g.regs.insert(offset & !3, u32::from_le_bytes(bytes));
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        let mut g = self.state.lock().expect("mmio lock");
        *g = MmioState::default();
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let g = self.state.lock().expect("mmio lock");
        let val = g.regs.get(&0).copied().unwrap_or(0);
        Ok(val.to_le_bytes().to_vec())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        if data.len() != 4 {
            return Err(BusError::SnapshotCorrupt {
                component: "test-mmio".to_string(),
                msg: "bad length".to_string(),
            });
        }
        let val = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let mut g = self.state.lock().expect("mmio lock");
        let _prev = g.regs.insert(0, val);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[derive(Default, Clone, Debug)]
struct CsrLog {
    value: u64,
    reads: Vec<(u16, u64)>,
    writes: Vec<(u16, u64, u64)>,
}

struct TestCsrHandler {
    log: Arc<Mutex<CsrLog>>,
}

impl RiscvCsrHandler for TestCsrHandler {
    fn read_csr(&mut self, csr: u16, pc: u64) -> Option<u64> {
        let mut g = self.log.lock().expect("csr lock");
        g.reads.push((csr, pc));
        Some(g.value)
    }

    fn write_csr(&mut self, csr: u16, val: u64, pc: u64) -> bool {
        let mut g = self.log.lock().expect("csr lock");
        g.writes.push((csr, val, pc));
        g.value = val;
        true
    }

    fn snapshot(&self) -> Result<Vec<u8>, String> {
        let g = self.log.lock().expect("csr lock");
        Ok(g.value.to_le_bytes().to_vec())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let arr: [u8; 8] = data
            .try_into()
            .map_err(|_| "expected 8 bytes".to_string())?;
        self.log.lock().expect("csr lock").value = u64::from_le_bytes(arr);
        Ok(())
    }
}

fn csr_space(chip: &Chip) -> (AddressSpaceId, u64) {
    let sp = chip
        .emu()
        .isa_info()
        .spaces
        .iter()
        .find(|s| s.name == "csreg")
        .expect("csreg space");
    (sp.id, u64::from(sp.wordsize))
}

fn read_csr32(chip: &Chip, csr: u64) -> u32 {
    let (sp, stride) = csr_space(chip);
    assert_eq!(stride, 4, "RV32 csreg wordsize must be 4");
    let mut b = [0u8; 4];
    chip.emu()
        .mmu()
        .read_phys_raw(Address::new(sp, csr * stride), &mut b)
        .expect("read csr");
    u32::from_le_bytes(b)
}

fn write_csr32(chip: &mut Chip, csr: u64, val: u32) {
    let (sp, stride) = csr_space(chip);
    chip.emu_mut()
        .mmu_mut()
        .write_phys_raw(Address::new(sp, csr * stride), &val.to_le_bytes())
        .expect("write csr");
}

fn write_insns(chip: &mut Chip, base: u64, words: &[u32]) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    chip.load_phys(base, &bytes).expect("load insns");
}

const fn enc_lui(rd: u32, imm20: u32) -> u32 {
    (imm20 << 12) | (rd << 7) | 0x37
}

const fn enc_addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13
}

const fn enc_r(f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32) -> u32 {
    (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33
}

const fn enc_load(f3: u32, rs1: u32, rd: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x03
}

const fn enc_store(f3: u32, rs1: u32, rs2: u32, imm: i32) -> u32 {
    let u = (imm as u32) & 0xfff;
    ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 0x1f) << 7) | 0x23
}

const fn enc_bne(rs1: u32, rs2: u32, off: i32) -> u32 {
    let u = off as u32;
    let b12 = (u >> 12) & 1;
    let b10_5 = (u >> 5) & 0x3f;
    let b4_1 = (u >> 1) & 0x0f;
    let b11 = (u >> 11) & 1;
    (b12 << 31)
        | (b10_5 << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (1 << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0x63
}

const fn enc_jal(rd: u32, off: i32) -> u32 {
    let u = off as u32;
    let b20 = (u >> 20) & 1;
    let b10_1 = (u >> 1) & 0x3ff;
    let b11 = (u >> 11) & 1;
    let b19_12 = (u >> 12) & 0xff;
    (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | 0x6f
}

const fn enc_jalr(rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x67
}

const fn enc_csr(csr: u16, rs1: u32, f3: u32, rd: u32) -> u32 {
    ((csr as u32) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x73
}

const INSN_EBREAK: u32 = 0x0010_0073;
const INSN_MRET: u32 = 0x3020_0073;
const INSN_WFI: u32 = 0x1050_0073;

#[test]
fn bus_firewall_pc_mpu_align_width_and_fail_closed() {
    let mut plain = BusFirewall::new(FirewallPolicy::DefaultAllow);
    plain.add_rule(FirewallRule::new(
        "plain",
        MMIO_BASE,
        MMIO_SIZE,
        AccessPerms::RW,
        FirewallAction::Allow,
    ));
    assert!(!plain.has_pc_or_width_rules());

    let mut fw = BusFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(
        FirewallRule::new(
            "pc-mmio",
            MMIO_BASE,
            MMIO_SIZE,
            AccessPerms::RW,
            FirewallAction::Allow,
        )
        .with_pc_range(PC_ALLOW_LO, PC_ALLOW_HI)
        .with_min_align(4)
        .with_allowed_sizes_mask(WORD_ONLY_MASK),
    );
    assert!(fw.has_pc_or_width_rules());

    // BusRouter reports true for both local and shared fabric firewalls.
    let mut router = BusRouter::new();
    assert!(!router.has_pc_or_width_firewall_rules());
    router.set_firewall(Some(fw.clone()));
    assert!(router.has_pc_or_width_firewall_rules());
    router.set_firewall(None);
    let shared = SharedFabricFirewall::from_firewall(fw.clone());
    router.set_fabric_firewall(Some(shared));
    assert!(router.has_pc_or_width_firewall_rules());

    // Check both indexed path and unindexed path (deserialized JSON skips interval index).
    let json = serde_json::to_string(&fw).expect("serialize");
    let unindexed: BusFirewall = serde_json::from_str(&json).expect("deserialize");
    let mut restored = BusFirewall::default();
    restored
        .restore_bytes(&fw.snapshot_bytes().expect("snap"))
        .expect("restore");

    for variant in [&fw, &unindexed, &restored] {
        // Missing initiator_pc fails closed.
        let no_pc = BusTxn::cpu(
            ChipId(0),
            MMIO_BASE,
            4,
            AccessKind::Write,
            SecurityState::NonSecure,
            3,
        );
        assert!(variant.check_ro(&no_pc).is_err());

        // Inside [0x1800, 0x2000), aligned, 4-byte -> allowed.
        assert!(variant.check_ro(&no_pc.with_initiator_pc(0x1800)).is_ok());
        assert!(variant.check_ro(&no_pc.with_initiator_pc(0x1ffc)).is_ok());

        // Boundary / outside PC -> denied.
        assert!(variant.check_ro(&no_pc.with_initiator_pc(0x17fc)).is_err());
        assert!(variant.check_ro(&no_pc.with_initiator_pc(0x2000)).is_err());

        // Misaligned -> denied.
        let unaligned = BusTxn::cpu(
            ChipId(0),
            MMIO_BASE + 2,
            4,
            AccessKind::Write,
            SecurityState::NonSecure,
            3,
        )
        .with_initiator_pc(0x1800);
        assert!(variant.check_ro(&unaligned).is_err());

        // Wrong access widths (1, 2, 8) -> denied.
        for bad_sz in [1u32, 2, 8] {
            let bad = BusTxn::cpu(
                ChipId(0),
                MMIO_BASE,
                bad_sz,
                AccessKind::Write,
                SecurityState::NonSecure,
                3,
            )
            .with_initiator_pc(0x1800);
            assert!(variant.check_ro(&bad).is_err(), "size {bad_sz} must fail");
        }
    }
}

fn run_rv32_program(enable_hot: bool, use_jit: bool) -> (Vec<u32>, [u8; 8]) {
    let isa = load_rv32_isa(enable_hot);
    let mut cfg = ChipConfig::new(ChipId(0), "rv32");
    cfg.use_jit = use_jit;
    let mut chip = Chip::new(cfg, isa).expect("chip");
    chip.map_ram(CODE_BASE, CODE_SIZE, PagePerm::RX | PagePerm::INIT)
        .expect("map code");
    chip.map_ram(RAM_BASE, RAM_SIZE, PagePerm::RW | PagePerm::INIT)
        .expect("map ram");

    // Program exercising RV32I, RV32M (incl. div/0 and INT_MIN/-1), RV32C, x0 writes, jalr bit0.
    let mut prog: Vec<u8> = Vec::new();
    let push32 = |buf: &mut Vec<u8>, w: u32| buf.extend_from_slice(&w.to_le_bytes());
    let push16 = |buf: &mut Vec<u8>, h: u16| buf.extend_from_slice(&h.to_le_bytes());

    // sp (x2) = 0x2000_1000
    push32(&mut prog, enc_lui(2, 0x2_0001));
    // a0 (x10) = 0x8000_0000 (INT_MIN), a1 (x11) = -1, a2 (x12) = 0
    push32(&mut prog, enc_lui(10, 0x8_0000));
    push32(&mut prog, enc_addi(11, 0, -1));
    push32(&mut prog, enc_addi(12, 0, 0));
    // s0 (x8) = div(INT_MIN, -1) -> INT_MIN; s1 (x9) = rem(INT_MIN, -1) -> 0
    push32(&mut prog, enc_r(1, 11, 10, 4, 8));
    push32(&mut prog, enc_r(1, 11, 10, 6, 9));
    // a3 (x13) = div(INT_MIN, 0) -> -1; a4 (x14) = rem(INT_MIN, 0) -> INT_MIN
    push32(&mut prog, enc_r(1, 12, 10, 4, 13));
    push32(&mut prog, enc_r(1, 12, 10, 6, 14));
    // a5 (x15) = mulh(-1, 2) -> -1, a6 (x16) = mulhu(-1, 2) -> 1, a7 (x17) = mulhsu(-1, 2) -> -1
    push32(&mut prog, enc_addi(5, 0, 2)); // t0 = 2
    push32(&mut prog, enc_r(1, 5, 11, 1, 15));
    push32(&mut prog, enc_r(1, 5, 11, 3, 16));
    push32(&mut prog, enc_r(1, 5, 11, 2, 17));
    // t1 (x6) = 33 (shift mask check: 1 << (33 & 31) == 2)
    push32(&mut prog, enc_addi(6, 0, 33));
    push32(&mut prog, enc_addi(7, 0, 1)); // t2 = 1
    push32(&mut prog, enc_r(0, 6, 7, 1, 7)); // sll t2, t2, t1 -> 2
    // Attempt write to x0 (must remain 0)
    push32(&mut prog, enc_addi(0, 11, 99));
    // Compressed RV32C sequence:
    // c.addi16sp sp, -16 (0x717d)
    push16(&mut prog, 0x717d);
    // c.swsp t2, 0(sp) -> rs2=7, imm=0: 110_000000_00111_10 = 0xc01e
    push16(&mut prog, 0xc01e);
    // c.lwsp t3 (x28), 0(sp) -> rd=28, imm=0: 010_0_11100_00000_10 = 0x4e02
    push16(&mut prog, 0x4e02);
    // c.addi t3, 5 -> 000_0_11100_00101_01 = 0x0e15 (t3 = 7)
    push16(&mut prog, 0x0e15);
    // c.slli t3, 2 -> 000_0_11100_00010_10 = 0x0e0a (t3 = 28)
    push16(&mut prog, 0x0e0a);
    // c.li t4 (x29), -3 -> 010_1_11101_11101_01 = 0x5ef5
    push16(&mut prog, 0x5ef5);
    // c.add t3, t4 -> 100_1_11100_11101_10 = 0x9e76 (t3 = 25)
    push16(&mut prog, 0x9e76);
    // c.nop
    push16(&mut prog, 0x0001);
    // c.jal +4 (skip 2-byte c.j to epilogue -> helper is right after)
    // offset = +4: bit[2]=1 -> h[11]=1? No: CJ off[3:1] is h[5:3]=0b010 -> h = 0x2011
    push16(&mut prog, 0x2011);
    // c.j +6 -> off=+6 (h[5:3]=0b011) -> 0xa019
    push16(&mut prog, 0xa019);
    // helper (4 bytes): c.addi t3, 10 (0x0e29); c.jr ra / ret (0x8082)
    push16(&mut prog, 0x0e29);
    push16(&mut prog, 0x8082);
    // epilogue: c.addi16sp sp, +16 (0x6141), store t3 at RAM_BASE + 0x0f00
    push16(&mut prog, 0x6141);
    push32(&mut prog, enc_store(2, 2, 28, -0x100)); // sw t3, -0x100(sp) -> 0x2000_0f00
    // c.ebreak
    push16(&mut prog, 0x9002);

    // Small helper at CODE_BASE + 0x200 for odd jalr test? Already ran c.jal/ret; verify here.
    chip.load_phys(CODE_BASE, &prog).expect("load prog");
    chip.emu_mut()
        .set_pc(Address::new(DEFAULT_RAM_SPACE, CODE_BASE));

    let exit = chip.run_instructions(2_000).expect("run");
    assert!(
        matches!(
            exit,
            SysExit::Breakpoint { .. }
                | SysExit::EmuExit {
                    exit: EmuExit::Breakpoint(_),
                    ..
                }
        ),
        "unexpected exit (hot={enable_hot}, jit={use_jit}): {exit:?}"
    );
    let names = [
        "zero", "ra", "sp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6",
        "a7", "t3", "t4",
    ];
    let regs: Vec<u32> = names
        .iter()
        .map(|n| chip.emu().get_reg(n).expect("reg") as u32)
        .collect();
    let mut mem = [0u8; 8];
    chip.read_phys(RAM_BASE + 0x0f00, &mut mem)
        .expect("read ram");
    (regs, mem)
}

#[test]
fn rv32imc_exec_parity_tier0_and_jit() {
    let ref_t0 = run_rv32_program(false, false);
    let hot_t0 = run_rv32_program(true, false);
    let hot_jit = run_rv32_program(true, true);
    assert_eq!(
        hot_t0, ref_t0,
        "RV32 hot_isa Tier-0 must match SLEIGH Tier-0"
    );
    assert_eq!(hot_jit, ref_t0, "RV32 hot_isa JIT must match SLEIGH Tier-0");

    let regs = &hot_t0.0;
    assert_eq!(regs[0], 0, "x0 must stay 0");
    assert_eq!(regs[5], 2, "sll shift mask");
    assert_eq!(regs[6], 0x8000_0000, "div(INT_MIN, -1)");
    assert_eq!(regs[7], 0, "rem(INT_MIN, -1)");
    assert_eq!(regs[11], u32::MAX, "div(INT_MIN, 0)");
    assert_eq!(regs[12], 0x8000_0000, "rem(INT_MIN, 0)");
    assert_eq!(regs[13], u32::MAX, "mulh(-1, 2)");
    assert_eq!(regs[14], 1, "mulhu(-1, 2)");
    assert_eq!(regs[15], u32::MAX, "mulhsu(-1, 2)");
    assert_eq!(regs[16], 35, "t3 after RVC + c.jal helper");
    assert_eq!(regs[17], (-3i32) as u32, "c.li negative");
    assert_eq!(u32::from_le_bytes(hot_t0.1[..4].try_into().unwrap()), 35);

    // RO-CSR write guard on hot_isa.
    let hot = load_rv32_isa(true);
    assert!(
        hot.decode_hot_only(
            Address::new(DEFAULT_RAM_SPACE, CODE_BASE),
            &enc_csr(0xc00, 10, 1, 10).to_le_bytes(),
            hot.default_context(),
        )
        .is_none(),
        "RO-CSR write must return None in decode_hot_only"
    );
}

#[test]
fn rv32imc_baremetal_wx_pc_mpu_custom_csr_subword_and_nmi() {
    for use_jit in [false, true] {
        let isa = load_rv32_isa(true);
        let mut cfg = ChipConfig::new(ChipId(0), "rv32-fpga");
        cfg.use_jit = use_jit;
        let mut chip = Chip::new(cfg, isa).expect("chip");

        chip.map_ram(CODE_BASE, CODE_SIZE, PagePerm::RX | PagePerm::INIT)
            .expect("map CODE_RO");
        chip.map_ram(RAM_BASE, RAM_SIZE, PagePerm::RW | PagePerm::INIT)
            .expect("map RAM");

        let mmio_state = Arc::new(Mutex::new(MmioState::default()));
        chip.map_peripheral(
            MMIO_BASE,
            Box::new(TestMmio {
                state: Arc::clone(&mmio_state),
            }),
        )
        .expect("map mmio");

        let mut fw = BusFirewall::new(FirewallPolicy::DefaultAllow);
        fw.add_rule(
            FirewallRule::new(
                "mmio-pc-mpu",
                MMIO_BASE,
                MMIO_SIZE,
                AccessPerms::RW,
                FirewallAction::Allow,
            )
            .with_pc_range(PC_ALLOW_LO, PC_ALLOW_HI)
            .with_min_align(4)
            .with_allowed_sizes_mask(WORD_ONLY_MASK),
        );
        chip.bus_mut().set_firewall(Some(fw));
        assert!(chip.bus().has_pc_or_width_firewall_rules());

        // Ensure auto_sync_paging is false (bare-metal soft-core).
        assert!(!chip.auto_sync_paging());
        chip.set_riscv_mmode_traps(true);

        let csr_log = Arc::new(Mutex::new(CsrLog {
            value: 0x1234_5678,
            ..CsrLog::default()
        }));
        chip.set_riscv_csr_handler(
            Box::new(TestCsrHandler {
                log: Arc::clone(&csr_log),
            }),
            &[CUSTOM_CSR],
        );

        // Install mtvec = 0x1000 trap handler:
        //   0x1000: csrr s2 (x18), mcause
        //   0x1004: csrr s3 (x19), mtval
        //   0x1008: csrr s4 (x20), mepc
        //   0x100c: ebreak
        write_insns(
            &mut chip,
            MTVEC_ADDR,
            &[
                enc_csr(CSR_MCAUSE as u16, 0, 2, 18),
                enc_csr(CSR_MTVAL as u16, 0, 2, 19),
                enc_csr(CSR_MEPC as u16, 0, 2, 20),
                INSN_EBREAK,
            ],
        );
        write_csr32(&mut chip, CSR_MTVEC, MTVEC_ADDR as u32);
        // Enable MSTATUS.MIE (bit 3) so we can verify mstatus save/restore.
        write_csr32(&mut chip, CSR_MSTATUS, 1 << 3);

        let run_to_break = |c: &mut Chip, pc: u64| {
            c.emu_mut().set_pc(Address::new(DEFAULT_RAM_SPACE, pc));
            let ex = c.run_instructions(2_000).expect("run");
            assert!(
                matches!(
                    ex,
                    SysExit::Breakpoint { .. }
                        | SysExit::EmuExit {
                            exit: EmuExit::Breakpoint(_),
                            ..
                        }
                ),
                "jit={use_jit} pc={pc:#x}: expected breakpoint, got {ex:?}"
            );
        };

        // (a1) W^X: write to CODE_RO at 0x1900 from 0x1400 -> mcause=7, mtval=0x1900
        write_insns(
            &mut chip,
            0x1400,
            &[
                enc_addi(10, 0, 0x190),
                // slli a0, a0, 4 -> 0x1900
                (4u32 << 20) | (10 << 15) | (1 << 12) | (10 << 7) | 0x13,
                enc_addi(11, 0, 0x42),
                enc_store(2, 10, 11, 0), // 0x140c: sw a1, 0(a0)
                INSN_EBREAK,
            ],
        );
        run_to_break(&mut chip, 0x1400);
        assert_eq!(
            chip.emu().get_reg("s2").unwrap() as u32,
            7,
            "jit={use_jit} RO write mcause"
        );
        assert_eq!(
            chip.emu().get_reg("s3").unwrap() as u32,
            0x1900,
            "jit={use_jit} RO write mtval"
        );
        assert_eq!(
            chip.emu().get_reg("s4").unwrap() as u32,
            0x140c,
            "jit={use_jit} RO write mepc"
        );
        // MIE cleared, MPIE set (1 << 7).
        assert_eq!(
            read_csr32(&chip, CSR_MSTATUS) & ((1 << 3) | (1 << 7)),
            1 << 7
        );

        // Verify mret returns to mepc + 4 (0x1410, ebreak) and restores MIE=1.
        write_insns(&mut chip, 0x1020, &[INSN_MRET]);
        write_csr32(&mut chip, CSR_MEPC, 0x1410);
        run_to_break(&mut chip, 0x1020);
        assert_eq!(chip.emu().pc().offset, 0x1410, "jit={use_jit} mret target");
        assert_eq!(
            read_csr32(&chip, CSR_MSTATUS) & (1 << 3),
            1 << 3,
            "jit={use_jit} mret restores MIE"
        );

        // (a2) W^X: execute from RAM (NX) at 0x2000_0000 -> mcause=1, mtval=0x2000_0000
        write_insns(&mut chip, RAM_BASE, &[0x0000_0013]);
        write_insns(
            &mut chip,
            0x1420,
            &[enc_lui(10, 0x2_0000), enc_jalr(0, 10, 0)],
        );
        run_to_break(&mut chip, 0x1420);
        assert_eq!(
            chip.emu().get_reg("s2").unwrap() as u32,
            1,
            "jit={use_jit} NX fetch mcause"
        );
        assert_eq!(
            chip.emu().get_reg("s3").unwrap() as u32,
            RAM_BASE as u32,
            "jit={use_jit} NX fetch mtval"
        );

        // (b1) PC-MPU allowed: sw to 0x4000_5000 from 0x1800 (inside [0x1800, 0x2000))
        chip.emu_mut().set_reg("a0", u128::from(MMIO_BASE)).unwrap();
        chip.emu_mut().set_reg("a1", 0xCAFE_BABE).unwrap();
        write_insns(
            &mut chip,
            PC_ALLOW_LO,
            &[
                enc_store(2, 10, 11, 0), // 0x1800: sw a1, 0(a0)
                INSN_EBREAK,
            ],
        );
        run_to_break(&mut chip, PC_ALLOW_LO);
        assert_eq!(
            chip.emu().pc().offset,
            PC_ALLOW_LO + 4,
            "jit={use_jit} allowed MMIO did not trap"
        );
        {
            let g = mmio_state.lock().unwrap();
            assert_eq!(g.regs.get(&0).copied(), Some(0xCAFE_BABE));
            assert_eq!(g.write_count, 1);
            assert_eq!(g.last_write_pc, Some(PC_ALLOW_LO));
        }

        // (b2) PC-MPU denied: sw to 0x4000_5000 from 0x2800 (outside [0x1800, 0x2000)),
        // also verifying ChipFastMmio cannot bypass PC-MPU when JIT is enabled!
        chip.emu_mut().set_reg("a0", u128::from(MMIO_BASE)).unwrap();
        chip.emu_mut().set_reg("a1", 0xDEAD_0001).unwrap();
        write_insns(
            &mut chip,
            PC_DENY_SITE,
            &[
                enc_store(2, 10, 11, 0), // 0x2800: sw a1, 0(a0)
                INSN_EBREAK,
            ],
        );
        // Repeat enough iterations to ensure JIT compilation never bypasses it.
        for _ in 0..8 {
            run_to_break(&mut chip, PC_DENY_SITE);
            assert_eq!(chip.emu().pc().offset, MTVEC_ADDR + 0x0c);
            assert_eq!(
                chip.emu().get_reg("s2").unwrap() as u32,
                7,
                "jit={use_jit} PC-MPU deny mcause"
            );
            assert_eq!(chip.emu().get_reg("s3").unwrap() as u32, MMIO_BASE as u32);
            assert_eq!(
                chip.emu().get_reg("s4").unwrap() as u32,
                PC_DENY_SITE as u32
            );
        }
        {
            let g = mmio_state.lock().unwrap();
            assert_eq!(
                g.regs.get(&0).copied(),
                Some(0xCAFE_BABE),
                "denied write mutated MMIO"
            );
            assert_eq!(g.write_count, 1);
        }

        // (c) Custom CSR 0x802 read/write/swap via RiscvCsrHandler (with auto_sync_paging == false)
        chip.emu_mut().set_reg("a1", 0x55AA_33CC).unwrap();
        write_insns(
            &mut chip,
            0x1500,
            &[
                enc_csr(CUSTOM_CSR, 0, 2, 10),  // 0x1500: csrr a0, 0x802 -> 0x1234_5678
                enc_csr(CUSTOM_CSR, 11, 1, 12), // 0x1504: csrrw a2, 0x802, a1 -> a2=0x1234_5678, csr=0x55AA_33CC
                enc_csr(CUSTOM_CSR, 0, 2, 13),  // 0x1508: csrr a3, 0x802 -> 0x55AA_33CC
                INSN_EBREAK,
            ],
        );
        run_to_break(&mut chip, 0x1500);
        assert_eq!(
            chip.emu().get_reg("a0").unwrap() as u32,
            0x1234_5678,
            "jit={use_jit}"
        );
        assert_eq!(
            chip.emu().get_reg("a2").unwrap() as u32,
            0x1234_5678,
            "jit={use_jit}"
        );
        assert_eq!(
            chip.emu().get_reg("a3").unwrap() as u32,
            0x55AA_33CC,
            "jit={use_jit}"
        );
        {
            let g = csr_log.lock().unwrap();
            assert_eq!(
                g.reads,
                vec![
                    (CUSTOM_CSR, 0x1500),
                    (CUSTOM_CSR, 0x1504),
                    (CUSTOM_CSR, 0x1508)
                ]
            );
            assert_eq!(g.writes, vec![(CUSTOM_CSR, 0x55AA_33CC, 0x1504)]);
        }

        // (d) Sub-word MMIO `sb` from allowed PC 0x1810 rejected by allowed_sizes_mask = 1 << 3
        chip.emu_mut().set_reg("a0", u128::from(MMIO_BASE)).unwrap();
        chip.emu_mut().set_reg("a1", 0x99).unwrap();
        write_insns(
            &mut chip,
            0x1810,
            &[
                enc_store(0, 10, 11, 0), // sb a1, 0(a0)
                INSN_EBREAK,
            ],
        );
        run_to_break(&mut chip, 0x1810);
        assert_eq!(chip.emu().pc().offset, MTVEC_ADDR + 0x0c);
        assert_eq!(
            chip.emu().get_reg("s2").unwrap() as u32,
            7,
            "jit={use_jit} sub-word sb mcause"
        );
        assert_eq!(chip.emu().get_reg("s3").unwrap() as u32, MMIO_BASE as u32);
        assert_eq!(mmio_state.lock().unwrap().write_count, 1);

        // Misaligned `sw` to 0x4000_5002 from allowed PC 0x1820 rejected by min_align = 4
        chip.emu_mut()
            .set_reg("a0", u128::from(MMIO_BASE + 2))
            .unwrap();
        write_insns(
            &mut chip,
            0x1820,
            &[
                enc_store(2, 10, 11, 0), // sw a1, 0(a0)
                INSN_EBREAK,
            ],
        );
        run_to_break(&mut chip, 0x1820);
        assert_eq!(chip.emu().pc().offset, MTVEC_ADDR + 0x0c);
        assert_eq!(chip.emu().get_reg("s2").unwrap() as u32, 7);
        assert_eq!(mmio_state.lock().unwrap().write_count, 1);

        // (e) inject_riscv_nmi jumps to mtvec even with MIE == 0 and wakes WFI
        write_insns(&mut chip, 0x1600, &[INSN_WFI, enc_jal(0, 0)]);
        write_csr32(&mut chip, CSR_MSTATUS, 0); // MIE = 0
        chip.emu_mut()
            .set_pc(Address::new(DEFAULT_RAM_SPACE, 0x1600));
        let wfi_exit = chip.run_instructions(10).expect("wfi");
        assert_eq!(wfi_exit, SysExit::QuantumLimit);
        assert!(chip.is_waiting_for_irq());
        let saved_pc = chip.emu().pc().offset;
        let irqs_before = chip.irq_count();
        assert!(chip.inject_riscv_nmi(0x8000_0010, 0xDEAD_BEEF));
        assert!(!chip.is_waiting_for_irq());
        assert_eq!(chip.emu().pc().offset, MTVEC_ADDR);
        assert_eq!(read_csr32(&chip, CSR_MCAUSE), 0x8000_0010);
        assert_eq!(read_csr32(&chip, CSR_MTVAL), 0xDEAD_BEEF);
        assert_eq!(read_csr32(&chip, CSR_MEPC), saved_pc as u32);
        assert_eq!(chip.irq_count(), irqs_before + 1);
        // Injecting again while already at mtvec returns false (no self-loop).
        assert!(!chip.inject_riscv_nmi(0x8000_0010, 0));
    }
}

#[cfg(feature = "jit")]
#[test]
fn jit_fast_mmio_enforces_pc_mpu_without_bailout_or_double_audit() {
    let isa = load_rv32_isa(true);
    let mmio_state = Arc::new(Mutex::new(MmioState::default()));

    let mut cfg = ChipConfig::new(ChipId(0), "rv32-jit-fast-pc-mpu");
    cfg.use_jit = true;
    let mut chip = Chip::new(cfg, isa).expect("chip");
    chip.map_ram(CODE_BASE, CODE_SIZE, PagePerm::RX | PagePerm::INIT)
        .expect("map code");
    chip.map_ram(RAM_BASE, RAM_SIZE, PagePerm::RW | PagePerm::INIT)
        .expect("map ram");
    chip.map_peripheral(
        MMIO_BASE,
        Box::new(TestMmio {
            state: Arc::clone(&mmio_state),
        }),
    )
    .expect("map mmio");

    let mut fw = BusFirewall::new(FirewallPolicy::DefaultAllow);
    fw.add_rule(
        FirewallRule::new(
            "door-pc-mpu",
            MMIO_BASE,
            MMIO_SIZE,
            AccessPerms::RW,
            FirewallAction::Allow,
        )
        .with_pc_range(PC_ALLOW_LO, PC_ALLOW_HI)
        .with_min_align(4)
        .with_allowed_sizes_mask(WORD_ONLY_MASK),
    );
    chip.bus_mut().set_firewall(Some(fw));
    chip.set_priv_level(Some(3));
    chip.set_riscv_mmode_traps(true);

    // Trap handler at MTVEC_ADDR saves mcause (s2), mtval (s3), mepc (s4), then breaks.
    write_insns(
        &mut chip,
        MTVEC_ADDR,
        &[
            enc_csr(CSR_MCAUSE as u16, 0, 2, 18),
            enc_csr(CSR_MTVAL as u16, 0, 2, 19),
            enc_csr(CSR_MEPC as u16, 0, 2, 20),
            INSN_EBREAK,
        ],
    );
    write_csr32(&mut chip, CSR_MTVEC, MTVEC_ADDR as u32);

    // Tight MMIO read+write loop inside [PC_ALLOW_LO, PC_ALLOW_HI):
    //   0x1800: sw   a1, 0(a0)
    //   0x1804: lw   a2, 0(a0)
    //   0x1808: addi a1, a1, 1
    //   0x180c: add  a3, a3, a2
    //   0x1810: bne  a1, a4, -16 (0x1800)
    //   0x1814: ebreak
    const ITERS: u64 = 2_000;
    write_insns(
        &mut chip,
        PC_ALLOW_LO,
        &[
            enc_store(2, 10, 11, 0),
            enc_load(2, 10, 12, 0),
            enc_addi(11, 11, 1),
            enc_r(0, 12, 13, 0, 13),
            enc_bne(11, 14, -16),
            INSN_EBREAK,
        ],
    );
    chip.emu_mut().set_reg("a0", u128::from(MMIO_BASE)).unwrap();
    chip.emu_mut().set_reg("a1", 0).unwrap();
    chip.emu_mut().set_reg("a3", 0).unwrap();
    chip.emu_mut().set_reg("a4", u128::from(ITERS)).unwrap();
    chip.emu_mut()
        .set_pc(Address::new(DEFAULT_RAM_SPACE, PC_ALLOW_LO));
    let exit = chip.run_instructions(50_000).expect("run allowed loop");
    assert!(
        matches!(
            exit,
            SysExit::Breakpoint { .. }
                | SysExit::EmuExit {
                    exit: EmuExit::Breakpoint(_),
                    ..
                }
        ),
        "expected breakpoint after loop, got {exit:?}"
    );
    assert_eq!(chip.emu().pc().offset, PC_ALLOW_LO + 0x14);
    let expected_sum = (ITERS * (ITERS - 1)) / 2;
    assert_eq!(chip.emu().get_reg("a3").unwrap() as u64, expected_sum);
    {
        let g = mmio_state.lock().unwrap();
        assert_eq!(g.write_count, ITERS);
        assert_eq!(g.read_count, ITERS);
        assert_eq!(g.last_write_pc, Some(PC_ALLOW_LO));
        assert_eq!(g.last_read_pc, Some(PC_ALLOW_LO + 4));
    }
    let stats = *chip.jit_mut().expect("jit").stats();
    assert!(
        stats.tier1_insns + stats.tier2_insns >= ITERS * 4,
        "PC-MPU MMIO loop must stay in JIT via ChipFastMmio, got {stats:?}"
    );
    assert!(
        stats.tier0_insns < 200,
        "PC-MPU allowed MMIO must not bail out to Tier-0 per access, got {stats:?}"
    );
    assert_eq!(chip.bus().firewall().unwrap().audit_log().len(), 0);

    // Denied store outside [PC_ALLOW_LO, PC_ALLOW_HI): exact trap + exactly 1 audit entry.
    write_insns(
        &mut chip,
        PC_DENY_SITE,
        &[enc_store(2, 10, 11, 0), INSN_EBREAK],
    );
    chip.emu_mut()
        .set_pc(Address::new(DEFAULT_RAM_SPACE, PC_DENY_SITE));
    let _exit = chip.run_instructions(1_000).expect("run deny store");
    assert_eq!(chip.emu().get_reg("s2").unwrap() as u32, 7);
    assert_eq!(
        chip.emu().get_reg("s4").unwrap() as u32,
        PC_DENY_SITE as u32
    );
    assert_eq!(
        chip.bus().firewall().unwrap().audit_log().len(),
        1,
        "denied JIT MMIO store must record exactly one firewall audit entry"
    );

    // Denied sub-word store inside [PC_ALLOW_LO, PC_ALLOW_HI): exact trap + exactly 1 new entry.
    write_insns(
        &mut chip,
        PC_ALLOW_LO + 0x40,
        &[enc_store(0, 10, 11, 0), INSN_EBREAK],
    );
    chip.emu_mut()
        .set_pc(Address::new(DEFAULT_RAM_SPACE, PC_ALLOW_LO + 0x40));
    let _exit = chip.run_instructions(1_000).expect("run subword deny");
    assert_eq!(chip.emu().get_reg("s2").unwrap() as u32, 7);
    assert_eq!(
        chip.bus().firewall().unwrap().audit_log().len(),
        2,
        "denied sub-word JIT MMIO store must record exactly one firewall audit entry"
    );

    // Denied load outside [PC_ALLOW_LO, PC_ALLOW_HI): mcause=5 + exactly 1 new entry.
    write_insns(
        &mut chip,
        PC_DENY_SITE + 0x10,
        &[enc_load(2, 10, 12, 0), INSN_EBREAK],
    );
    chip.emu_mut()
        .set_pc(Address::new(DEFAULT_RAM_SPACE, PC_DENY_SITE + 0x10));
    let _exit = chip.run_instructions(1_000).expect("run deny load");
    assert_eq!(chip.emu().get_reg("s2").unwrap() as u32, 5);
    assert_eq!(
        chip.bus().firewall().unwrap().audit_log().len(),
        3,
        "denied JIT MMIO load must record exactly one firewall audit entry"
    );
    assert_eq!(mmio_state.lock().unwrap().write_count, ITERS);
    assert_eq!(mmio_state.lock().unwrap().read_count, ITERS);
}
