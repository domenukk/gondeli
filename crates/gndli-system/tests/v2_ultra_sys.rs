//! Integration tests for Gondeli v2-Ultra `gndli-system` features:
//! - Live `VaTranslator` bare-metal paging (`x86_64`, `aarch64`, `riscv64` + PMP)
//! - `TcpGdbServer` loopback transport, `Ctrl-C`, shutdown, and `GdbCompat` `target.xml`
//! - TTD over MMIO via `GdbServer` + `Chip::run_instructions_traced` + `ChipReplayBridge`
//! - Multi-chip `MachineTtdSession` on `dual_chip_soc`
//! - `x86_64_pc` board preset

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::env;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
use gndli_emu::{MemAccessFault, MemFaultKind, PagePerm};
use gndli_sleigh::{
    CompiledIsa, ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, LanguageRegistry,
    RegisterDef, RegisterMap, SleighError, SpaceDef,
};
use gndli_system::boards::{
    aarch64_virt_map, dual_chip_map, dual_chip_soc, riscv64_virt_map, x86_64_pc, x86_64_pc_map,
};
use gndli_system::bus::{BusError, Peripheral};
use gndli_system::error::SysExit;
use gndli_system::gdb::{GdbServer, frame_packet};
use gndli_system::gdb_tcp::TcpGdbServer;
use gndli_system::gdb_xml::{
    GdbXmlMode, gdb_register_list_with_mode, synthesize_target_xml_with_mode,
};
use gndli_system::machine::{Chip, ChipConfig, Machine};
use gndli_system::machine_ttd::MachineTtdSession;
use gndli_system::mmu::riscv_sv::{PMP_R, PMP_W, PMP_X};
use gndli_system::mmu::x86_paging::{PTE_A, PTE_D, PTE_P, PTE_W};
use gndli_system::mmu::{
    Aarch64Vmsa, ChipTranslator, Granule, PmpMatch, RiscvSv, SvMode, X86Paging,
};
use gndli_system::time::ChipId;

static COMPILE_GUARD: Mutex<()> = Mutex::new(());
static REGISTRY: OnceLock<Option<LanguageRegistry>> = OnceLock::new();
static X86_ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();
static A64_ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();
static RV64_ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();

fn load_isa(lang_id: &str, compiler_id: Option<&str>) -> Option<Arc<CompiledIsa>> {
    let reg = REGISTRY
        .get_or_init(|| {
            let dir = env::var_os("GONDELI_SLEIGH_DIR")?;
            let path = PathBuf::from(dir);
            if !path.is_dir() {
                panic!("GONDELI_SLEIGH_DIR={} does not exist", path.display());
            }
            let mut r = LanguageRegistry::new();
            let count = r.scan_processors_dir(&path).expect("scan SLEIGH dir");
            assert!(count > 0);
            Some(r)
        })
        .as_ref()?;
    let _guard = COMPILE_GUARD.lock().expect("mutex");
    let isa = reg
        .load_language(lang_id, compiler_id)
        .unwrap_or_else(|e| panic!("failed to load {lang_id}: {e}"));
    Some(Arc::new(isa))
}

fn x86_isa() -> Option<Arc<CompiledIsa>> {
    X86_ISA
        .get_or_init(|| load_isa("x86:LE:64:default", Some("gcc")))
        .clone()
}

fn aarch64_isa() -> Option<Arc<CompiledIsa>> {
    A64_ISA
        .get_or_init(|| load_isa("AARCH64:LE:64:v8A", Some("default")))
        .clone()
}

fn riscv64_isa() -> Option<Arc<CompiledIsa>> {
    RV64_ISA
        .get_or_init(|| load_isa("RISCV:LE:64:default", Some("gcc")))
        .clone()
}

struct MiniDecoder(IsaInfo);

impl Decoder for MiniDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }
    fn spec_digest(&self) -> [u8; 32] {
        [0x11; 32]
    }
    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: "NOP".into(),
            operands_text: String::new(),
            ops: Vec::new(),
            next_context: ctx,
            context_commits: Vec::new(),
            delay_slot_bytes: 0,
        })
    }
}

fn mock_x86_info() -> IsaInfo {
    let mut defs = Vec::new();
    for (i, name) in [
        "RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP", "R8", "R9", "R10", "R11", "R12",
        "R13", "R14", "R15", "RIP", "rflags",
    ]
    .iter()
    .enumerate()
    {
        defs.push(RegisterDef {
            name: (*name).into(),
            offset: (i as u64) * 8,
            size: 8,
        });
    }
    for (i, name) in ["CF", "PF", "AF", "ZF", "SF", "TF", "IF", "DF", "OF"]
        .iter()
        .enumerate()
    {
        defs.push(RegisterDef {
            name: (*name).into(),
            offset: 200 + i as u64,
            size: 1,
        });
    }
    for (i, name) in ["CS", "SS", "DS", "ES", "FS", "GS"].iter().enumerate() {
        defs.push(RegisterDef {
            name: (*name).into(),
            offset: 220 + (i as u64) * 2,
            size: 2,
        });
    }
    IsaInfo {
        language_id: "mock:x86_64".into(),
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        spaces: vec![
            SpaceDef {
                id: AddressSpaceId(0),
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: AddressSpaceId(1),
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: AddressSpaceId(2),
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: AddressSpaceId(3),
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
        ],
        default_space: AddressSpaceId(0),
        const_space: AddressSpaceId(1),
        register_space: AddressSpaceId(2),
        unique_space: AddressSpaceId(3),
        registers: RegisterMap::new(AddressSpaceId(2), defs),
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("RIP".into()),
        stack_pointer: Some("RSP".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    }
}

#[test]
fn gdb_tcp_loopback_ctrl_c_shutdown_and_compat_xml() {
    let info = mock_x86_info();
    let xml = synthesize_target_xml_with_mode(&info, GdbXmlMode::GdbCompat);
    roxmltree::Document::parse(&xml).expect("valid compat xml");
    assert!(xml.contains("name=\"eflags\" bitsize=\"32\""));
    assert!(xml.contains("name=\"st0\" bitsize=\"80\""));
    assert!(xml.contains("name=\"fctrl\" bitsize=\"32\""));
    let regs = gdb_register_list_with_mode(&info, GdbXmlMode::GdbCompat);
    assert_eq!(regs.len(), 40);

    let mut machine = x86_64_pc(Arc::new(MiniDecoder(info))).unwrap();
    let chip = machine.chip_mut(ChipId(0)).unwrap();
    assert!(chip.translator().is_some());
    assert!(chip.smm().is_some());
    assert!(!chip.emu().mmu().paging_enabled());
    chip.emu_mut().set_reg("ZF", 1).unwrap();
    chip.emu_mut().set_reg("CF", 1).unwrap();
    chip.emu_mut().set_reg("CS", 0x33).unwrap();

    // Test packed eflags & zero-extended CS via GdbServer in GdbCompat mode.
    let mut srv = GdbServer::new(&mut machine);
    srv.set_xml_mode(GdbXmlMode::GdbCompat);
    // regnum 17 (0x11) = eflags: bit 1 (0x2) | CF (0x1) | ZF (0x40) = 0x43.
    assert_eq!(srv.handle_packet(b"p11"), b"43000000");
    // regnum 18 (0x12) = cs: 0x33 zero-extended to 32-bit.
    assert_eq!(srv.handle_packet(b"p12"), b"33000000");
    // Write OF (bit 11 = 0x800) via P11=02080000.
    assert_eq!(srv.handle_packet(b"P11=02080000"), b"OK");
    drop(srv);
    assert_eq!(
        machine
            .chip(ChipId(0))
            .unwrap()
            .emu()
            .get_reg("OF")
            .unwrap(),
        1
    );
    assert_eq!(
        machine
            .chip(ChipId(0))
            .unwrap()
            .emu()
            .get_reg("ZF")
            .unwrap(),
        0
    );

    // TCP loopback: connect, send qSupported + Ctrl-C (0x03) + D (detach).
    let tcp = TcpGdbServer::bind_loopback(0).unwrap();
    let addr = tcp.bound_addr();
    let handle = std::thread::spawn(move || {
        let mut s = GdbServer::new(&mut machine);
        tcp.serve_one(&mut s).unwrap()
    });
    let mut client = TcpStream::connect(addr).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    client.write_all(&frame_packet(b"qSupported")).unwrap();
    client.write_all(&[0x03]).unwrap();
    client.write_all(&frame_packet(b"D")).unwrap();
    let mut resp = Vec::new();
    let mut buf = [0u8; 512];
    for _ in 0..10 {
        match client.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                resp.extend_from_slice(&buf[..n]);
                if resp.windows(6).any(|w| w == b"$OK#9a") {
                    break;
                }
            }
            Err(_err) => break,
        }
    }
    let text = String::from_utf8_lossy(&resp);
    assert!(text.contains("qXfer:features:read+"), "resp={text:?}");
    assert!(
        text.contains("S02"),
        "expected Ctrl-C SIGINT S02 in {text:?}"
    );
    assert!(text.contains("$OK#9a"), "resp={text:?}");
    assert!(handle.join().unwrap());
    assert_eq!(x86_64_pc_map::RAM_BASE, 0x0010_0000);

    // Immediate shutdown before any client connects.
    let tcp2 = TcpGdbServer::bind_loopback(0).unwrap();
    let sd = tcp2.shutdown_handle();
    sd.store(true, Ordering::SeqCst);
    assert!(tcp2.accept_one().unwrap().is_none());
}

// x86_64: mov edi, 0x10001000; mov eax, [rdi]; add eax, 0x01010101; mov [rdi], eax; hlt
const X86_PAGE_CODE: &[u8] = &[
    0xbf, 0x00, 0x10, 0x00, 0x10, 0x8b, 0x07, 0x05, 0x01, 0x01, 0x01, 0x01, 0x89, 0x07, 0xf4,
];

// aarch64: movz/movk x1=0x10001000; ldr w0,[x1]; add w0,w0,0x01010101; str w0,[x1]; brk #0
const A64_PAGE_CODE: &[u8] = &[
    0x01, 0x00, 0xa2, 0xd2, 0x01, 0x00, 0x82, 0xf2, 0x20, 0x00, 0x40, 0xb9, 0x22, 0x20, 0x80, 0x52,
    0x22, 0x20, 0xa0, 0x72, 0x00, 0x00, 0x02, 0x0b, 0x20, 0x00, 0x00, 0xb9, 0x00, 0x00, 0x20, 0xd4,
];

// riscv64: lui a1, 0x10001; c.lw a0,0(a1); addw a0,a0,0x01010101; c.sw a0,0(a1); c.ebreak
const RV64_PAGE_CODE: &[u8] = &[
    0xb7, 0x15, 0x00, 0x10, 0x88, 0x41, 0x37, 0x06, 0x01, 0x01, 0x13, 0x06, 0x16, 0x10, 0x31, 0x9d,
    0x88, 0xc1, 0x02, 0x90,
];

#[test]
fn real_live_paging_x86_64() {
    let Some(isa) = x86_isa() else { return };
    let mut cfg = ChipConfig::new(ChipId(0), "x86");
    cfg.use_jit = true;
    let mut chip = Chip::new(cfg, isa).unwrap();
    let ram = 0x0010_0000u64;
    chip.map_ram(ram, 0x0010_0000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let (pml4, pdpt, pd, pt) = (ram + 0x1000, ram + 0x2000, ram + 0x3000, ram + 0x4000);
    let (code_pa, data_pa) = (ram + 0x10000, ram + 0x11000);
    chip.load_phys(code_pa, X86_PAGE_CODE).unwrap();
    chip.load_phys(data_pa, &0x1122_3344u32.to_le_bytes())
        .unwrap();
    // VA 0x1000_0000 -> pml4[0], pdpt[0], pd[128], pt[0]=code_pa, pt[1]=data_pa (RO!)
    chip.load_phys(pml4, &(pdpt | PTE_P | PTE_W).to_le_bytes())
        .unwrap();
    chip.load_phys(pdpt, &(pd | PTE_P | PTE_W).to_le_bytes())
        .unwrap();
    chip.load_phys(pd + 128 * 8, &(pt | PTE_P | PTE_W).to_le_bytes())
        .unwrap();
    chip.load_phys(pt, &(code_pa | PTE_P | PTE_A).to_le_bytes())
        .unwrap();
    chip.load_phys(pt + 8, &(data_pa | PTE_P | PTE_A).to_le_bytes())
        .unwrap();

    let paging = Arc::new(Mutex::new(X86Paging::new(pml4)));
    chip.set_translator(Some(ChipTranslator::from_x86(Arc::clone(&paging))));
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, 0x1000_0000));

    let exit = chip.run_instructions(100).unwrap();
    assert!(
        matches!(exit, SysExit::BusFault { addr: 0x1000_1000, ref reason, .. } if reason.contains("permission_denied")),
        "expected RO permission_denied fault, got {exit:?}"
    );
    assert_eq!(
        chip.emu_mut()
            .mmu_mut()
            .write_int(Address::new(sp, 0x1000_1000), 0, 4, Endianness::Little),
        Err(MemAccessFault::Fault {
            addr: Address::new(sp, 0x1000_1000),
            kind: MemFaultKind::PermissionDenied,
        })
    );

    let snap_ro = chip.snapshot().unwrap();
    // Update PTE to writable + flush_all_tlbs().
    chip.load_phys(
        pt + 8,
        &(data_pa | PTE_P | PTE_W | PTE_A | PTE_D).to_le_bytes(),
    )
    .unwrap();
    chip.flush_all_tlbs().unwrap();
    let exit2 = chip.run_instructions(100).unwrap();
    assert_eq!(exit2, SysExit::Halted);
    let mut out = [0u8; 4];
    chip.read_phys(data_pa, &mut out).unwrap();
    assert_eq!(u32::from_le_bytes(out), 0x1223_3445);

    // Snapshot/restore restores translator state (cr3 & TLB) and RO data page.
    paging.lock().unwrap().reload_cr3(ram + 0x9000, true);
    chip.sync_translator().unwrap();
    chip.restore(&snap_ro).unwrap();
    assert_eq!(paging.lock().unwrap().cr3, pml4);
    chip.read_phys(data_pa, &mut out).unwrap();
    assert_eq!(u32::from_le_bytes(out), 0x1122_3344);
}

#[test]
fn real_live_paging_aarch64() {
    let Some(isa) = aarch64_isa() else { return };
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "a64"), isa).unwrap();
    let ram = aarch64_virt_map::RAM_BASE;
    chip.map_ram(ram, 0x0010_0000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let (l0, l1, l2, l3) = (ram + 0x1000, ram + 0x2000, ram + 0x3000, ram + 0x4000);
    let (code_pa, data_pa) = (ram + 0x10000, ram + 0x11000);
    chip.load_phys(code_pa, A64_PAGE_CODE).unwrap();
    chip.load_phys(data_pa, &0x1122_3344u32.to_le_bytes())
        .unwrap();
    let tbl = 0b11u64;
    let af = 1u64 << 10;
    let ap_ro = 0b10u64 << 6; // EL1 RO
    chip.load_phys(l0, &(l1 | tbl).to_le_bytes()).unwrap();
    chip.load_phys(l1, &(l2 | tbl).to_le_bytes()).unwrap();
    chip.load_phys(l2 + 128 * 8, &(l3 | tbl).to_le_bytes())
        .unwrap();
    chip.load_phys(l3, &(code_pa | tbl | af).to_le_bytes())
        .unwrap();
    chip.load_phys(l3 + 8, &(data_pa | tbl | af | ap_ro).to_le_bytes())
        .unwrap();

    let mut vmsa = Aarch64Vmsa::new();
    vmsa.configure_stage1(l0, 16, Granule::Kb4);
    let vmsa_arc = Arc::new(Mutex::new(vmsa));
    chip.set_translator(Some(ChipTranslator::from_aarch64(Arc::clone(&vmsa_arc))));
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, 0x1000_0000));

    let exit = chip.run_instructions(100).unwrap();
    assert!(
        matches!(exit, SysExit::BusFault { addr: 0x1000_1000, ref reason, .. } if reason.contains("permission_denied")),
        "expected RO fault, got {exit:?}"
    );
    let snap = chip.snapshot().unwrap();
    chip.load_phys(l3 + 8, &(data_pa | tbl | af).to_le_bytes())
        .unwrap();
    chip.flush_all_tlbs().unwrap();
    assert!(matches!(
        chip.run_instructions(100).unwrap(),
        SysExit::Breakpoint { .. }
    ));
    let mut out = [0u8; 4];
    chip.read_phys(data_pa, &mut out).unwrap();
    assert_eq!(u32::from_le_bytes(out), 0x1223_3445);

    vmsa_arc.lock().unwrap().s1_enabled = false;
    chip.restore(&snap).unwrap();
    assert!(vmsa_arc.lock().unwrap().s1_enabled);
}

#[test]
fn real_live_paging_riscv64_with_pmp() {
    let Some(isa) = riscv64_isa() else { return };
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "rv64"), isa).unwrap();
    let ram = riscv64_virt_map::RAM_BASE;
    chip.map_ram(ram, 0x0010_0000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let (l2, l1, l0) = (ram + 0x1000, ram + 0x2000, ram + 0x3000);
    let (code_pa, data_pa) = (ram + 0x10000, ram + 0x11000);
    chip.load_phys(code_pa, RV64_PAGE_CODE).unwrap();
    chip.load_phys(data_pa, &0x1122_3344u32.to_le_bytes())
        .unwrap();
    let pte = |pa: u64, flags: u64| ((pa >> 12) << 10) | flags;
    let (v, r, w, x, a, d) = (1, 2, 4, 8, 1 << 6, 1 << 7);
    chip.load_phys(l2, &pte(l1, v).to_le_bytes()).unwrap();
    chip.load_phys(l1 + 128 * 8, &pte(l0, v).to_le_bytes())
        .unwrap();
    chip.load_phys(l0, &pte(code_pa, v | r | x | a).to_le_bytes())
        .unwrap();
    chip.load_phys(l0 + 8, &pte(data_pa, v | r | a).to_le_bytes())
        .unwrap(); // RO!

    let mut sv = RiscvSv::new(RiscvSv::encode_satp(SvMode::Sv39, 3, l2 >> 12));
    // Enable PMP allowing full 1 MiB RAM region (NAPOT: size = 0x10_0000 -> mask 0x1ffff).
    sv.enforce_pmp = true;
    assert!(sv.pmp.write_addr(0, (ram >> 2) | ((0x10_0000 >> 3) - 1)));
    assert!(
        sv.pmp
            .write_cfg(0, PMP_R | PMP_W | PMP_X | PmpMatch::Napot.to_cfg_bits())
    );
    let sv_arc = Arc::new(Mutex::new(sv));
    chip.set_translator(Some(ChipTranslator::from_riscv(Arc::clone(&sv_arc))));
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, 0x1000_0000));

    let exit = chip.run_instructions(100).unwrap();
    assert!(
        matches!(exit, SysExit::BusFault { addr: 0x1000_1000, ref reason, .. } if reason.contains("permission_denied")),
        "expected RO fault, got {exit:?}"
    );
    let snap = chip.snapshot().unwrap();
    chip.load_phys(l0 + 8, &pte(data_pa, v | r | w | a | d).to_le_bytes())
        .unwrap();
    chip.flush_all_tlbs().unwrap();
    assert!(matches!(
        chip.run_instructions(100).unwrap(),
        SysExit::Breakpoint { .. }
    ));
    let mut out = [0u8; 4];
    chip.read_phys(data_pa, &mut out).unwrap();
    assert_eq!(u32::from_le_bytes(out), 0x1223_3445);

    sv_arc.lock().unwrap().satp = 0;
    chip.restore(&snap).unwrap();
    assert_eq!(sv_arc.lock().unwrap().mode(), Some(SvMode::Sv39));
}

struct VolatileCounter {
    reads: Arc<AtomicU64>,
    val: u32,
}

impl Peripheral for VolatileCounter {
    fn name(&self) -> &str {
        "volatile-counter"
    }
    fn size(&self) -> u64 {
        0x1000
    }
    fn reset(&mut self) -> Result<(), BusError> {
        self.val = 0;
        Ok(())
    }
    fn read(
        &mut self,
        offset: u64,
        _txn: &gndli_system::BusTxn,
        buf: &mut [u8],
    ) -> Result<(), BusError> {
        if offset != 0 {
            return Err(BusError::DeviceFault {
                component: self.name().into(),
                msg: format!("bad offset {offset:#x}"),
            });
        }
        self.val = self.val.wrapping_add(1);
        let _prev = self.reads.fetch_add(1, Ordering::SeqCst);
        let raw = self.val.to_le_bytes();
        let n = buf.len().min(4);
        buf[..n].copy_from_slice(&raw[..n]);
        Ok(())
    }
    fn write(
        &mut self,
        _offset: u64,
        _txn: &gndli_system::BusTxn,
        _data: &[u8],
    ) -> Result<(), BusError> {
        Ok(())
    }
    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }
    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        Ok(self.val.to_le_bytes().to_vec())
    }
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        if data.len() != 4 {
            return Err(BusError::DeviceFault {
                component: self.name().into(),
                msg: "bad counter snap".into(),
            });
        }
        self.val = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        Ok(())
    }
    fn as_any(&self) -> &(dyn std::any::Any + 'static) {
        self
    }
    fn as_any_mut(&mut self) -> &mut (dyn std::any::Any + 'static) {
        self
    }
}

// x86_64: mov edi, 0x50000000; mov eax,[rdi]; mov ebx,[rdi]; mov ecx,[rdi]; hlt
const MMIO_X86_CODE: &[u8] = &[
    0xbf, 0x00, 0x00, 0x00, 0x50, 0x8b, 0x07, 0x8b, 0x1f, 0x8b, 0x0f, 0xf4,
];

#[test]
fn real_gdb_ttd_over_volatile_mmio() {
    let Some(isa) = x86_isa() else { return };
    let mut machine = Machine::new();
    let mut cfg = ChipConfig::new(ChipId(0), "cpu0");
    cfg.use_jit = true; // Verify JIT is bypassed cleanly while TTD is active!
    let mut chip = Chip::new(cfg, isa).unwrap();
    chip.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.load_bytes(0x1000, MMIO_X86_CODE).unwrap();
    let reads = Arc::new(AtomicU64::new(0));
    chip.map_peripheral(
        0x5000_0000,
        Box::new(VolatileCounter {
            reads: Arc::clone(&reads),
            val: 0,
        }),
    )
    .unwrap();
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, 0x1000));
    machine.add_chip(chip).unwrap();

    let mut srv = GdbServer::new(&mut machine);
    srv.enable_ttd(ChipId(0), 2).unwrap();
    // Step 4 instructions: mov edi; mov eax,[rdi] (=1); mov ebx,[rdi] (=2); mov ecx,[rdi] (=3).
    for _ in 0..4 {
        let rep = srv.handle_packet(b"s");
        assert!(rep.starts_with(b"S05"), "rep={rep:?}");
    }
    assert_eq!(reads.load(Ordering::SeqCst), 3);
    // Reverse-step once (back before `mov ecx, [rdi]`): EAX=1, EBX=2, ECX=0, live reads STILL 3!
    assert_eq!(srv.handle_packet(b"bs"), b"S05");
    assert_eq!(reads.load(Ordering::SeqCst), 3);
    // Reverse-step once more (back before `mov ebx, [rdi]`): EAX=1, EBX=0, ECX=0, reads STILL 3!
    assert_eq!(srv.handle_packet(b"bs"), b"S05");
    assert_eq!(reads.load(Ordering::SeqCst), 3);
    drop(srv);
    let emu = machine.chip(ChipId(0)).unwrap().emu();
    assert_eq!(emu.get_reg("RAX").unwrap(), 1);
    assert_eq!(emu.get_reg("RBX").unwrap(), 0);
    assert_eq!(emu.get_reg("RCX").unwrap(), 0);
}

// Dual-chip snippets matching bare_metal_sys.rs.
const DUAL_A64: &[u8] = &[
    0x01, 0x00, 0xa1, 0xd2, 0x00, 0x20, 0x80, 0x52, 0x20, 0x04, 0x01, 0xb9, 0x02, 0x00, 0xaa, 0xd2,
    0xe0, 0xc8, 0x89, 0x52, 0x80, 0x88, 0xa9, 0x72, 0x40, 0x00, 0x00, 0xb9, 0x03, 0x22, 0xa1, 0xd2,
    0x20, 0x00, 0x80, 0x52, 0x60, 0x0c, 0x00, 0xb9, 0x60, 0x10, 0x40, 0xb9, 0x60, 0x00, 0x00, 0x35,
    0x7f, 0x20, 0x03, 0xd5, 0xfd, 0xff, 0xff, 0x17, 0x60, 0x10, 0x00, 0xb9, 0x04, 0x20, 0xa1, 0xd2,
    0x40, 0x40, 0x40, 0x39, 0x80, 0x00, 0x00, 0xb9, 0x40, 0x44, 0x40, 0x39, 0x80, 0x00, 0x00, 0xb9,
    0x40, 0x48, 0x40, 0x39, 0x80, 0x00, 0x00, 0xb9, 0x40, 0x4c, 0x40, 0x39, 0x80, 0x00, 0x00, 0xb9,
    0x00, 0x00, 0x20, 0xd4, 0x00, 0x00, 0x00, 0x14,
];
const DUAL_RV64: &[u8] = &[
    0xb7, 0x02, 0x10, 0x10, 0x37, 0x03, 0x00, 0x50, 0x83, 0xa3, 0x02, 0x01, 0x63, 0x96, 0x03, 0x00,
    0x73, 0x00, 0x50, 0x10, 0x6f, 0xf0, 0x5f, 0xff, 0x23, 0xa8, 0x72, 0x00, 0x03, 0x4e, 0x03, 0x00,
    0x13, 0x4e, 0x0e, 0x02, 0x23, 0x08, 0xc3, 0x01, 0x03, 0x4e, 0x13, 0x00, 0x13, 0x4e, 0x0e, 0x02,
    0xa3, 0x08, 0xc3, 0x01, 0x03, 0x4e, 0x23, 0x00, 0x13, 0x4e, 0x0e, 0x02, 0x23, 0x09, 0xc3, 0x01,
    0x03, 0x4e, 0x33, 0x00, 0x13, 0x4e, 0x0e, 0x02, 0xa3, 0x09, 0xc3, 0x01, 0x93, 0x0e, 0x10, 0x00,
    0x23, 0xa6, 0xd2, 0x01, 0x73, 0x00, 0x10, 0x00, 0x6f, 0xf0, 0xdf, 0xff,
];

#[test]
fn real_machine_ttd_session_dual_chip_soc() {
    let (Some(a64), Some(rv64)) = (aarch64_isa(), riscv64_isa()) else {
        return;
    };
    let mut m = dual_chip_soc(a64, rv64).unwrap();
    // 20 ns = 2 insns/quantum @ 100 MHz so we step across many quanta including IPC/mailbox/IRQ.
    m.time_mut().set_quantum_ps(20_000).unwrap();
    m.chip_mut(dual_chip_map::AP_CHIP)
        .unwrap()
        .load_bytes(aarch64_virt_map::RAM_BASE, DUAL_A64)
        .unwrap();
    m.chip_mut(dual_chip_map::COPROC_CHIP)
        .unwrap()
        .load_bytes(riscv64_virt_map::RAM_BASE, DUAL_RV64)
        .unwrap();

    let mut ttd = MachineTtdSession::new(&mut m, 2).unwrap();
    let mut trace = Vec::new();
    for _ in 0..12 {
        let rep = ttd.record_quanta(&mut m, 1).unwrap();
        if !matches!(rep.exit, SysExit::QuantumLimit) {
            break;
        }
        trace.push((rep.sim_time, rep.state_digest));
    }
    assert!(
        trace.len() >= 5,
        "expected at least 5 full quanta, got {}",
        trace.len()
    );
    assert!(ttd.checkpoint_count() >= 3);
    assert_ne!(trace[0].1, trace[trace.len() - 1].1);
    // Seek backward via reverse_quantum and seek_time and verify exact state digests.
    let mid = trace.len() / 2;
    let back_steps = (trace.len() - 1 - mid) as u64;
    let rep_back = ttd.reverse_quantum(&mut m, back_steps).unwrap();
    assert_eq!((rep_back.sim_time, rep_back.state_digest), trace[mid]);

    let rep_zero = ttd.seek_time(&mut m, trace[0].0).unwrap();
    assert_eq!((rep_zero.sim_time, rep_zero.state_digest), trace[0]);

    let rep_end = ttd.seek_time(&mut m, trace[trace.len() - 1].0).unwrap();
    assert_eq!(
        (rep_end.sim_time, rep_end.state_digest),
        trace[trace.len() - 1]
    );
}

#[test]
fn real_x86_64_hugepage_flush_after_tlb_clear_and_iretq_guards() {
    let Some(isa) = x86_isa() else { return };
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "x86-r574"), isa).unwrap();
    chip.set_priv_guard(gndli_system::PrivGuard::disabled());
    let jcfg = gndli_jit::JitConfig {
        policy: gndli_jit::TierPolicy::Deterministic {
            t1_threshold: 1,
            t2_threshold: 65_536,
        },
        ..gndli_jit::JitConfig::default()
    };
    chip.set_use_jit_with_config(jcfg).unwrap();

    // Page tables at 0x0010_0000; three 2 MiB hugepage backing frames at 0x20/0x40/0x60_0000.
    chip.map_ram(0x0010_0000, 0x0001_0000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.map_ram(0x0020_0000, 0x0060_0000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let (pml4, pdpt, pd) = (0x0010_1000u64, 0x0010_2000u64, 0x0010_3000u64);
    let flags_tbl = PTE_P | PTE_W | gndli_system::mmu::x86_paging::PTE_U;
    let flags_2m = PTE_P
        | PTE_W
        | gndli_system::mmu::x86_paging::PTE_PS
        | PTE_A
        | PTE_D
        | gndli_system::mmu::x86_paging::PTE_U;
    chip.load_phys(pml4, &(pdpt | flags_tbl).to_le_bytes())
        .unwrap();
    chip.load_phys(pdpt, &(pd | flags_tbl).to_le_bytes())
        .unwrap();
    // VA 0x0020_0000..0x0040_0000 -> PA 0x0020_0000 (initially).
    chip.load_phys(pd + 8, &(0x0020_0000u64 | flags_2m).to_le_bytes())
        .unwrap();
    // VA 0x0060_0000..0x0080_0000 -> PA 0x0060_0000 (helper page, never remapped).
    chip.load_phys(pd + 24, &(0x0060_0000u64 | flags_2m).to_le_bytes())
        .unwrap();

    // PA 0x0020_0000: mov eax, 0x11111111; hlt
    chip.load_phys(0x0020_0000, &[0xb8, 0x11, 0x11, 0x11, 0x11, 0xf4])
        .unwrap();
    // PA 0x0020_1000 (sibling): mov eax, 0x22222222; hlt
    chip.load_phys(0x0020_1000, &[0xb8, 0x22, 0x22, 0x22, 0x22, 0xf4])
        .unwrap();
    // PA 0x0040_1000 (remapped sibling): mov eax, 0x99999999; hlt
    chip.load_phys(0x0040_1000, &[0xb8, 0x99, 0x99, 0x99, 0x99, 0xf4])
        .unwrap();
    // VA 0x0060_0000: mov rdi, 0x0020_0000; invlpg [rdi]; hlt
    chip.load_phys(
        0x0060_0000,
        &[
            0x48, 0xbf, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x01, 0x3f, 0xf4,
        ],
    )
    .unwrap();

    let paging = Arc::new(Mutex::new(X86Paging::new(pml4)));
    chip.set_translator(Some(ChipTranslator::from_x86(Arc::clone(&paging))));
    let iop = Arc::new(Mutex::new(gndli_system::IoPortRouter::new()));
    chip.set_io_ports(Some(Arc::clone(&iop)));
    let _w0 = chip
        .emu_mut()
        .set_reg("CR0", u128::from(gndli_system::mmu::x86_paging::CR0_PG));
    let _w3 = chip.emu_mut().set_reg("CR3", u128::from(pml4));
    let _w4 = chip
        .emu_mut()
        .set_reg("CR4", u128::from(gndli_system::mmu::x86_paging::CR4_PAE));
    chip.set_auto_sync_paging(true);
    let sp = chip.default_space();

    // Compile & execute both 0x0020_0000 and sibling 0x0020_1000 in JIT.
    for &(va, expected) in &[(0x0020_0000u64, 0x1111_1111u64), (0x0020_1000, 0x2222_2222)] {
        for _ in 0..2 {
            chip.set_halted(false);
            chip.emu_mut().set_pc(Address::new(sp, va));
            assert_eq!(chip.run_instructions(16).unwrap(), SysExit::Halted);
            assert_eq!(chip.emu().get_reg("RAX").unwrap() as u64, expected);
        }
    }
    assert!(chip.jit().unwrap().stats().tier1_compiles >= 1);

    // Global data-only TLB flush keeps JIT blocks alive while clearing TLBs; switch/clear the
    // architectural TLB (`tr.tlb`) as occurs during cross-mode `flush_data_tlbs` so the later
    // single-VA `INVLPG` hits the `invalidate_va_span == None` path.
    chip.flush_all_tlbs().unwrap();
    gndli_system::AddressTranslator::invalidate_all(&mut *paging.lock().unwrap());
    assert_eq!(paging.lock().unwrap().tlb_len(), 0);

    // Remap the 2 MiB hugepage to PA 0x0040_0000, then issue single-VA INVLPG 0x0020_0000 from
    // the separate helper page so `tr.invalidate_va_span(0x0020_0000)` returns `None`.
    chip.load_phys(pd + 8, &(0x0040_0000u64 | flags_2m).to_le_bytes())
        .unwrap();
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, 0x0060_0000));
    assert_eq!(chip.run_instructions(16).unwrap(), SysExit::Halted);

    // Executing sibling 0x0020_1000 must observe the remapped PA 0x0040_1000 block (0x99999999).
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, 0x0020_1000));
    assert_eq!(chip.run_instructions(16).unwrap(), SysExit::Halted);
    assert_eq!(chip.emu().get_reg("RAX").unwrap() as u64, 0x9999_9999);

    // MAJOR 2: `IRETQ` breakpoint interception must verify CPL0 and live `IRETQ` opcode bytes.
    let iret_va = 0x0060_1003u64;
    // Place `serialize; iretq` at 0x0060_1000 and register 0x0060_1003 via `serialize`.
    chip.load_phys(0x0060_1000, &[0x0f, 0x01, 0xe8, 0x48, 0xcf])
        .unwrap();
    // Put a valid 5-qword CPL0 frame at 0x0060_2000 pointing to a `hlt` at 0x0060_1010.
    chip.load_phys(0x0060_1010, &[0xf4]).unwrap();
    let mut frame = [0u8; 40];
    frame[0..8].copy_from_slice(&0x0060_1010u64.to_le_bytes());
    frame[8..16].copy_from_slice(&0x10u64.to_le_bytes());
    frame[16..24].copy_from_slice(&0x2u64.to_le_bytes());
    frame[24..32].copy_from_slice(&0x0060_2000u64.to_le_bytes());
    frame[32..40].copy_from_slice(&0x18u64.to_le_bytes());
    chip.load_phys(0x0060_2000, &frame).unwrap();
    let _ws = chip.emu_mut().set_reg("RSP", 0x0060_2000);
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, 0x0060_1000));
    assert_eq!(chip.run_instructions(16).unwrap(), SysExit::Halted);
    assert!(iop.lock().unwrap().x86_iret_pcs.contains(&iret_va));

    // (a) From CPL3, hitting the recorded `IRETQ` VA must NOT execute `exec_x86_iretq` or elevate.
    let _wc = chip.emu_mut().set_reg("CS", 0x33);
    let _ws2 = chip.emu_mut().set_reg("RSP", 0x0060_2000);
    chip.set_priv_level(Some(0));
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, iret_va));
    assert!(matches!(
        chip.run_instructions(16).unwrap(),
        SysExit::Breakpoint { .. }
    ));
    assert_eq!(chip.emu().get_reg("CS").unwrap() as u64, 0x33);

    // (b) If `IRETQ` bytes at `iret_va` are overwritten with `mov eax, 0x55555555; hlt` in CPL0,
    //     entering via a preceding `nop` triggers the breakpoint, removes the stale entry from
    //     `x86_iret_pcs`, and executes the replacement instruction cleanly.
    chip.set_priv_level(Some(1));
    chip.load_phys(iret_va - 1, &[0x90, 0xb8, 0x55, 0x55, 0x55, 0x55, 0xf4])
        .unwrap();
    let _fl = chip.jit_mut().unwrap().flush().unwrap();
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, iret_va - 1));
    assert_eq!(chip.run_instructions(16).unwrap(), SysExit::Halted);
    assert_eq!(chip.emu().get_reg("RAX").unwrap() as u64, 0x5555_5555);
    assert!(!iop.lock().unwrap().x86_iret_pcs.contains(&iret_va));
}

fn write_x86_idt_gate(chip: &mut Chip, idtr_base: u64, vector: u8, handler: u64, attr: u8) {
    let mut desc = [0u8; 16];
    desc[0..2].copy_from_slice(&(handler as u16).to_le_bytes());
    desc[2..4].copy_from_slice(&0x10u16.to_le_bytes());
    desc[4] = 0;
    desc[5] = attr;
    desc[6..8].copy_from_slice(&((handler >> 16) as u16).to_le_bytes());
    desc[8..12].copy_from_slice(&((handler >> 32) as u32).to_le_bytes());
    let off = idtr_base + u64::from(vector) * 16;
    chip.load_phys(off, &desc).unwrap();
}

#[test]
fn real_x86_64_cpl3_int_dpl_iret_watch_and_sysret_guards() {
    let Some(isa) = x86_isa() else { return };
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "x86-cpl3"), isa).unwrap();
    // Keep default PrivGuard::new() for the INT imm8 DPL test.
    chip.map_ram(0x0010_0000, 0x0002_0000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    let iop = Arc::new(Mutex::new(gndli_system::IoPortRouter::new()));
    let idtr_base = 0x0010_0000u64;
    let gp_va = 0x0010_2000u64;
    let pf_va = 0x0010_2010u64;
    let int80_va = 0x0010_2020u64;
    let int03_va = 0x0010_2030u64;
    let forged_va = 0x0010_2040u64;
    for va in [gp_va, pf_va, int80_va, int03_va, forged_va] {
        chip.load_phys(va, &[0xf4]).unwrap(); // hlt
    }
    write_x86_idt_gate(&mut chip, idtr_base, 0x0d, gp_va, 0x8e); // #GP DPL=0
    write_x86_idt_gate(&mut chip, idtr_base, 0x0e, pf_va, 0x8e); // #PF DPL=0
    write_x86_idt_gate(&mut chip, idtr_base, 0x80, int80_va, 0xee); // INT 0x80 DPL=3
    write_x86_idt_gate(&mut chip, idtr_base, 0x03, int03_va, 0xee); // INT 3 DPL=3
    {
        let mut g = iop.lock().unwrap();
        g.idtr_base = idtr_base;
        g.idtr_limit = 0x0fff;
    }
    chip.set_io_ports(Some(Arc::clone(&iop)));
    chip.set_auto_sync_paging(true);
    let sp = chip.default_space();

    // 1. CPL3 INT 0x0e (DPL=0 gate) must raise #GP(0x0e * 8 + 2 = 0x72) with RIP = int_va.
    let int0e_va = 0x0010_3000u64;
    chip.load_phys(int0e_va, &[0xcd, 0x0e, 0xf4]).unwrap();
    let _wc = chip.emu_mut().set_reg("CS", 0x33);
    let _ws = chip.emu_mut().set_reg("RSP", 0x0010_8000);
    chip.set_priv_level(Some(0));
    chip.emu_mut().set_pc(Address::new(sp, int0e_va));
    assert_eq!(chip.run_instructions(8).unwrap(), SysExit::Halted);
    assert_eq!(chip.emu().pc().offset, gp_va);
    let new_rsp = chip.emu().get_reg("RSP").unwrap() as u64;
    let mut err_and_rip = [0u8; 16];
    chip.emu_mut()
        .mmu_mut()
        .read_bytes(Address::new(sp, new_rsp), &mut err_and_rip)
        .unwrap();
    assert_eq!(
        u64::from_le_bytes(err_and_rip[0..8].try_into().unwrap()),
        0x72
    );
    assert_eq!(
        u64::from_le_bytes(err_and_rip[8..16].try_into().unwrap()),
        int0e_va
    );

    // 2. CPL3 INT 0x80 and INT 3 (DPL=3 gates) still deliver with RIP = next_addr.
    for (vec, target, code_va) in [
        (0x80u8, int80_va, 0x0010_3010u64),
        (0x03u8, int03_va, 0x0010_3020u64),
    ] {
        chip.load_phys(code_va, &[0xcd, vec, 0xf4]).unwrap();
        let _wc = chip.emu_mut().set_reg("CS", 0x33);
        let _ws = chip.emu_mut().set_reg("RSP", 0x0010_8000);
        chip.set_priv_level(Some(0));
        chip.set_halted(false);
        chip.emu_mut().set_pc(Address::new(sp, code_va));
        assert_eq!(chip.run_instructions(8).unwrap(), SysExit::Halted);
        assert_eq!(chip.emu().pc().offset, target);
        assert_eq!(chip.emu().get_reg("CS").unwrap() as u64, 0x10);
    }

    // 3. Under PrivGuard::disabled(), CPL3 SYSRET raises #GP(0) instead of jumping to RCX.
    chip.set_priv_guard(gndli_system::PrivGuard::disabled());
    let sysret_va = 0x0010_3030u64;
    chip.load_phys(sysret_va, &[0x48, 0x0f, 0x07, 0xf4])
        .unwrap();
    let _wc = chip.emu_mut().set_reg("CS", 0x33);
    let _ws = chip.emu_mut().set_reg("RSP", 0x0010_8000);
    let _wr = chip.emu_mut().set_reg("RCX", u128::from(forged_va));
    let _wf = chip.emu_mut().set_reg("R11", 0x0000_3202); // IOPL=3, IF=1
    chip.set_priv_level(Some(0));
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, sysret_va));
    assert_eq!(chip.run_instructions(8).unwrap(), SysExit::Halted);
    assert_eq!(chip.emu().pc().offset, gp_va);
    let sr_rsp = chip.emu().get_reg("RSP").unwrap() as u64;
    let mut sr_err = [0u8; 8];
    chip.emu_mut()
        .mmu_mut()
        .read_bytes(Address::new(sp, sr_rsp), &mut sr_err)
        .unwrap();
    assert_eq!(u64::from_le_bytes(sr_err), 0);

    // 4. Under PrivGuard::disabled(), CPL3 on a watched IRETQ frame raises #GP(0) and cannot
    //    pop a forged CS=0x10 frame to jump to `forged_va` or propagate the watch on `push`.
    let swapgs_va = 0x0010_3040u64;
    let push_va = 0x0010_3050u64;
    let iretq_va = 0x0010_3060u64;
    let frame_va = 0x0010_9000u64;
    chip.load_phys(swapgs_va, &[0x0f, 0x01, 0xf8, 0xf4])
        .unwrap(); // swapgs; hlt
    chip.load_phys(push_va, &[0xff, 0x30, 0xf4]).unwrap(); // push qword ptr [rax]; hlt
    chip.load_phys(iretq_va, &[0x48, 0xcf, 0xf4]).unwrap(); // iretq; hlt
    let mut uframe = [0u8; 40];
    uframe[8..16].copy_from_slice(&0x33u64.to_le_bytes());
    uframe[16..24].copy_from_slice(&0x202u64.to_le_bytes());
    chip.load_phys(frame_va, &uframe).unwrap();
    chip.set_priv_level(Some(1));
    let _ws = chip.emu_mut().set_reg("RSP", u128::from(frame_va));
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, swapgs_va));
    assert_eq!(chip.run_instructions(8).unwrap(), SysExit::Halted);

    // Replace CS with forged 0x10 and RIP with forged_va; verify CPL3 push does not propagate.
    let mut kframe = [0u8; 40];
    kframe[0..8].copy_from_slice(&forged_va.to_le_bytes());
    kframe[8..16].copy_from_slice(&0x10u64.to_le_bytes());
    kframe[16..24].copy_from_slice(&0x2u64.to_le_bytes());
    kframe[24..32].copy_from_slice(&0x0010_a000u64.to_le_bytes());
    kframe[32..40].copy_from_slice(&0x18u64.to_le_bytes());
    chip.load_phys(frame_va, &kframe).unwrap();
    chip.set_priv_level(Some(0));
    let _wc = chip.emu_mut().set_reg("CS", 0x33);
    let _wa = chip.emu_mut().set_reg("RAX", u128::from(frame_va + 16));
    let _ws = chip.emu_mut().set_reg("RSP", 0x0010_b000);
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, push_va));
    assert_eq!(chip.run_instructions(8).unwrap(), SysExit::Halted);
    assert_eq!(chip.emu().get_reg("RSP").unwrap() as u64, 0x0010_aff8);

    // Executing IRETQ from CPL3 on the watched frame must deliver #GP(0), not enter forged_va.
    let _ws = chip.emu_mut().set_reg("RSP", u128::from(frame_va));
    chip.set_halted(false);
    chip.emu_mut().set_pc(Address::new(sp, iretq_va));
    assert_eq!(chip.run_instructions(8).unwrap(), SysExit::Halted);
    assert_eq!(chip.emu().pc().offset, gp_va);
}

#[test]
fn real_arm32_thumb2_coprocessor_move_and_tls_delegation() {
    let Some(dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&PathBuf::from(dir)).unwrap() > 0);
    let isa = Arc::new(reg.load_language("ARM:LE:32:v8", Some("default")).unwrap());
    let dec: Arc<dyn Decoder> = Arc::clone(&isa) as Arc<dyn Decoder>;
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "arm-cp15"), dec).unwrap();
    chip.set_priv_guard(gndli_system::PrivGuard::disabled());
    let base = 0x1000u64;
    chip.map_ram(base, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    // Thumb-2 MCR/MRC (TPIDRURW, TPIDRURO, TTBR0, VBAR, MIDR, SCTLR) + MCRR/MRRC + bkpt #0.
    const CODE: [u8; 58] = [
        0x0d, 0xee, 0x50, 0x0f, 0x1d, 0xee, 0x50, 0x1f, 0x0d, 0xee, 0x70, 0x2f, 0x1d, 0xee, 0x70,
        0x3f, 0x02, 0xee, 0x10, 0x4f, 0x12, 0xee, 0x10, 0x5f, 0x0c, 0xee, 0x10, 0x6f, 0x1c, 0xee,
        0x10, 0x7f, 0x10, 0xee, 0x10, 0x8f, 0x11, 0xee, 0x10, 0x9f, 0x01, 0xee, 0x10, 0xaf, 0x11,
        0xee, 0x10, 0xbf, 0x42, 0xec, 0x0e, 0x0f, 0x53, 0xec, 0x0e, 0x1f, 0x00, 0xbe,
    ];
    chip.load_bytes(base, &CODE).unwrap();
    let mut ctx = isa.info().default_context;
    isa.info().set_context_field(&mut ctx, "TMode", 1).unwrap();
    chip.emu_mut().set_context(ctx);
    let _w0 = chip.emu_mut().set_reg("r0", 0x1234_5678);
    let _w2 = chip.emu_mut().set_reg("r2", 0xdead_beef);
    let _w4 = chip.emu_mut().set_reg("r4", 0x4000_4000);
    let _w6 = chip.emu_mut().set_reg("r6", 0xc010_0000);
    let _w10 = chip.emu_mut().set_reg("r10", 0x00c5_187d);
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, base));
    let exit = chip.run_instructions(32).unwrap();
    assert!(
        matches!(exit, SysExit::UnmodeledAccess { ref component, .. } if component == "software_bkpt"),
        "unexpected exit: {exit:?}, pc={:#x}",
        chip.emu().pc().offset
    );
    assert_eq!(chip.emu().pc().offset, base + 56);
    assert_eq!(chip.emu().cpu().seg_bases.tpidrurw, 0x1234_5678);
    assert_eq!(chip.emu().cpu().seg_bases.tpidruro, 0xdead_beef);
    assert_eq!(chip.emu().get_reg("r5").unwrap() as u64, 0x4000_4000);
    assert_eq!(chip.emu().get_reg("r7").unwrap() as u64, 0xc010_0000);
    assert_eq!(chip.emu().get_reg("r8").unwrap() as u64, 0x412f_c0f1);
    assert_eq!(chip.emu().get_reg("r9").unwrap() as u64, 0x00c5_0078);
    assert_eq!(chip.emu().get_reg("r11").unwrap() as u64, 0x00c5_187d);
    assert_eq!(chip.emu().get_reg("r1").unwrap() as u64, 0x1234_5678);
    assert_eq!(chip.emu().get_reg("r3").unwrap() as u64, 0xdead_beef);
}
