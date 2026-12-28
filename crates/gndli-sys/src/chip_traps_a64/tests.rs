#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
use gndli_emu::MemFaultKind;
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, RegisterDef, RegisterMap, SleighError, SpaceDef,
};

use crate::chip::{Chip, ChipConfig};
use crate::mmu::{Aarch64El3, ExceptionLevel};
use crate::time::ChipId;
use crate::trust::SecurityState;

struct A64BankDec(IsaInfo);

impl A64BankDec {
    fn new() -> Arc<Self> {
        let ram = AddressSpaceId(0);
        let cst = AddressSpaceId(1);
        let reg = AddressSpaceId(2);
        let names = [
            "pc",
            "sp",
            "sp_el0",
            "sp_el1",
            "sp_el2",
            "spsel",
            "daif",
            "currentel",
            "vbar_el1",
            "elr_el1",
            "spsr_el1",
            "esr_el1",
            "far_el1",
            "NG",
            "ZR",
            "CY",
            "OV",
        ];
        let regs: Vec<RegisterDef> = names
            .iter()
            .enumerate()
            .map(|(i, &name)| RegisterDef {
                name: name.into(),
                offset: (i as u64) * 8,
                size: 8,
            })
            .collect();
        Arc::new(Self(IsaInfo {
            language_id: "test:a64bank".into(),
            arch: ArchId::Aarch64,
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![
                SpaceDef {
                    id: ram,
                    name: "ram".into(),
                    kind: AddressSpaceKind::Ram,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: true,
                },
                SpaceDef {
                    id: cst,
                    name: "const".into(),
                    kind: AddressSpaceKind::Constant,
                    addr_bytes: 8,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
                SpaceDef {
                    id: reg,
                    name: "register".into(),
                    kind: AddressSpaceKind::Register,
                    addr_bytes: 4,
                    wordsize: 1,
                    big_endian: false,
                    is_default: false,
                },
            ],
            default_space: ram,
            const_space: cst,
            register_space: reg,
            unique_space: reg,
            registers: RegisterMap::new(reg, regs),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: Some("pc".into()),
            stack_pointer: Some("sp".into()),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 4,
            unique_base: 0,
            unique_mask: 0,
        }))
    }
}

impl Decoder for A64BankDec {
    fn isa_info(&self) -> &IsaInfo {
        &self.0
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0xa6; 32]
    }

    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        Ok(DecodedInst {
            addr,
            len: 4,
            mnemonic: "nop".into(),
            operands_text: String::new(),
            ops: Vec::new(),
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

#[test]
fn sp_bank_swap_handles_same_el_spsel_and_el2_msr_sp_el1() {
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "a64"), A64BankDec::new()).unwrap();
    chip.set_auto_sync_paging(true);
    chip.set_el3(Some(Aarch64El3::new(
        ExceptionLevel::El1,
        SecurityState::NonSecure,
    )));

    // Start in EL1t (spsel = 0): active sp belongs to SP_EL0, SP_EL1 stays untouched.
    chip.set_a64_reg_opt("spsel", 0);
    chip.set_a64_reg_opt("sp", 0x1000_0000);
    chip.set_a64_reg_opt("sp_el1", 0x1111_0000);
    chip.set_a64_reg_opt("sp_el2", 0x2222_0000);

    // EL1t -> EL1h (same EL, SPSel 0 -> 1): saves 0x1000_0000 into sp_el0, loads sp_el1.
    chip.swap_a64_sp_on_el_change(ExceptionLevel::El1, ExceptionLevel::El1, 1);
    chip.set_a64_reg_opt("spsel", 1);
    assert_eq!(chip.read_reg_u64_opt("sp_el0"), 0x1000_0000);
    assert_eq!(chip.read_reg_u64_opt("sp"), 0x1111_0000);

    // EL1h -> EL2h: saves 0x1111_0000 into sp_el1, loads sp_el2.
    chip.swap_a64_sp_on_el_change(ExceptionLevel::El1, ExceptionLevel::El2, 1);
    chip.set_a64_reg_opt("spsel", 1);
    assert_eq!(chip.read_reg_u64_opt("sp_el1"), 0x1111_0000);
    assert_eq!(chip.read_reg_u64_opt("sp"), 0x2222_0000);

    // EL2 updates architectural sp_el1 via `msr sp_el1, new_sp` before ERET.
    chip.set_a64_reg_opt("sp_el1", 0x9999_0000);
    chip.swap_a64_sp_on_el_change(ExceptionLevel::El2, ExceptionLevel::El1, 1);
    chip.set_a64_reg_opt("spsel", 1);
    assert_eq!(chip.read_reg_u64_opt("sp"), 0x9999_0000);

    // EL1h -> EL1t: saves 0x9999_0000 into sp_el1, restores sp_el0.
    chip.swap_a64_sp_on_el_change(ExceptionLevel::El1, ExceptionLevel::El1, 0);
    chip.set_a64_reg_opt("spsel", 0);
    assert_eq!(chip.read_reg_u64_opt("sp_el1"), 0x9999_0000);
    assert_eq!(chip.read_reg_u64_opt("sp"), 0x1000_0000);

    // NoRead at fault_addr == pc must deliver Data Abort (EC=0x25), not Instruction Abort.
    chip.set_a64_reg_opt("vbar_el1", 0x8000_0000);
    chip.emu_mut()
        .set_pc(Address::new(AddressSpaceId(0), 0x4000));
    assert!(chip.try_deliver_a64_abort(
        Address::new(AddressSpaceId(0), 0x4000),
        MemFaultKind::NoRead
    ));
    assert_eq!(chip.read_reg_u64_opt("esr_el1") >> 26, 0x25);

    // Unmapped physical fetch while AArch64 VMSA paging is enabled (no recorded translation
    // fault) reports Synchronous External Abort (FSC = 0x10) at EC = 0x21.
    let vmsa = Arc::new(std::sync::Mutex::new(crate::mmu::Aarch64Vmsa::new()));
    vmsa.lock().expect("vmsa").s1_enabled = true;
    let tr = crate::mmu::ChipTranslator::from_aarch64(Arc::clone(&vmsa));
    if let crate::mmu::ChipTranslator::Aarch64(ref live) = tr {
        live.ctx
            .set_last_a64_fault(crate::mmu::live::A64FaultRecord {
                fsc: 0x04,
                stage2: false,
                s1ptw: false,
                fipa: None,
                access: None,
            });
        live.ctx.clear_last_a64_fault();
    }
    chip.set_translator(Some(tr));
    chip.emu_mut()
        .set_pc(Address::new(AddressSpaceId(0), 0x9000));
    assert!(chip.try_deliver_a64_abort(
        Address::new(AddressSpaceId(0), 0x9000),
        MemFaultKind::Unmapped
    ));
    let esr = chip.read_reg_u64_opt("esr_el1");
    assert_eq!(esr >> 26, 0x21);
    assert_eq!(esr & 0x3f, 0x10);
}
