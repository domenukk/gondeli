// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for `W-FW5b` (FDT & ELF64 `ac_config` firewall policy-table loaders) and
//! `W-FW6b` (`genter`/`gexit` instruction trap wiring into `Aarch64GuardedExt`).

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
use gndli_emu::{EmuExit, PagePerm};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, RegisterDef, RegisterMap, SleighError, SpaceDef,
};
use gndli_system::{
    A64_INSN_GENTER, A64_INSN_GEXIT, Aarch64El3, Aarch64GuardedExt, AccessKind, AccessPerms,
    BusTxn, Chip, ChipConfig, ChipId, ExceptionLevel, FdtBuilder, FirewallLoaderError,
    FirewallPolicy, GuardedLevel, Machine, SecurityState, SharedFabricFirewall, SnapshotV4,
    SysExit, load_elf64_ac_config_into, load_fdt_firewall_into, parse_elf64_ac_config_rules,
    parse_fdt_firewall_rules,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

const A64_INSN_NOP: u32 = 0xd503_201f;
const A64_INSN_UNDEF: u32 = 0x0000_0000;

const CODE_BASE: u64 = 0x1000;
const GL2_VBAR: u64 = 0x2000;
const GL1_VBAR: u64 = 0x2400;
const EL1_VBAR: u64 = 0x3000;
const EL1_LOWER_SYNC: u64 = EL1_VBAR + 0x400;
const MEM_SIZE: u64 = 0x4000;

struct GuardedTestDecoder {
    info: IsaInfo,
}

impl GuardedTestDecoder {
    fn new() -> Arc<Self> {
        let mut regs = Vec::new();
        for (idx, name) in [
            "PC",
            "sp",
            "sp_el0",
            "sp_el1",
            "elr_el1",
            "spsr_el1",
            "esr_el1",
            "vbar_el1",
            "vbar_el2",
            "spsel",
            "daif",
            "cpsr",
            "currentel",
            "hcr_el2",
            "pan",
            "NG",
            "ZR",
            "CY",
            "OV",
        ]
        .iter()
        .enumerate()
        {
            regs.push(RegisterDef {
                name: (*name).into(),
                offset: (idx as u64) * 8,
                size: 8,
            });
        }
        let info = IsaInfo {
            language_id: "w14:guarded:a64".into(),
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
            user_ops: Vec::new(),
            program_counter: Some("PC".into()),
            stack_pointer: Some("sp".into()),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 4,
            unique_base: 0,
            unique_mask: 0,
        };
        Arc::new(Self { info })
    }
}

impl Decoder for GuardedTestDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x77; 32]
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
                detail: "short insn".into(),
            });
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if word != A64_INSN_NOP {
            return Err(SleighError::Decode {
                addr,
                detail: format!("unallocated {word:#010x}"),
            });
        }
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

fn write_word(chip: &mut Chip, addr: u64, word: u32) {
    chip.load_phys(addr, &word.to_le_bytes())
        .expect("write word");
}

fn make_chip_with_guarded(vbar_gl1: u64, vbar_gl2: u64, enabled: bool) -> Chip {
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "ap0"), GuardedTestDecoder::new())
        .expect("create chip");
    chip.map_ram(CODE_BASE, MEM_SIZE, PagePerm::RWX | PagePerm::INIT)
        .expect("map ram");
    let mut ext = Aarch64GuardedExt::new();
    ext.vbar_gl1 = vbar_gl1;
    ext.vbar_gl2 = vbar_gl2;
    ext.set_enabled(enabled).expect("set enabled");
    chip.set_guarded_ext(Some(ext));
    chip.emu_mut().set_pc(Address::new(RAM, CODE_BASE));
    chip
}

fn build_test_elf64_ac(start: u64, end: u64, flags: u32, stream_id: u32) -> Vec<u8> {
    let mut elf = vec![0u8; 0x200];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let ph = 64usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 8..ph + 16].copy_from_slice(&0x100u64.to_le_bytes());
    elf[ph + 16..ph + 24].copy_from_slice(&0xd800_0000u64.to_le_bytes());
    elf[ph + 24..ph + 32].copy_from_slice(&0xd800_0000u64.to_le_bytes());
    elf[ph + 32..ph + 40].copy_from_slice(&64u64.to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&0x1000u64.to_le_bytes());
    // Header @ 0x100: tag=1, version=1, num_entries=1, pad=0, entries_va=0xd800_0018
    elf[0x100..0x104].copy_from_slice(&1u32.to_le_bytes());
    elf[0x104..0x108].copy_from_slice(&1u32.to_le_bytes());
    elf[0x108..0x10c].copy_from_slice(&1u32.to_le_bytes());
    elf[0x110..0x118].copy_from_slice(&0xd800_0018u64.to_le_bytes());
    // Entry @ 0x118
    elf[0x118..0x120].copy_from_slice(&start.to_le_bytes());
    elf[0x120..0x128].copy_from_slice(&end.to_le_bytes());
    elf[0x128..0x12c].copy_from_slice(&flags.to_le_bytes());
    elf[0x12c..0x130].copy_from_slice(&stream_id.to_le_bytes());
    elf
}

#[test]
fn fdt_firewall_loader_parses_carveouts_and_roundtrips_snapshot() {
    let mut b = FdtBuilder::new();
    b.begin_node("");
    b.begin_node("reserved-memory");
    b.begin_node("tz_carveout@a0000000");
    b.property_empty("no-map");
    b.property_empty("locked");
    b.property_u64_list("reg", &[0xa000_0000, 0x10_0000]);
    b.property_u32_list("stream-ids", &[0x8100]);
    b.end_node();
    b.begin_node("shared_buf@a1000000");
    b.property_empty("allow-ns-el1");
    b.property_u64_list("reg", &[0xa100_0000, 0x4000]);
    b.end_node();
    b.begin_node("el2_buf@a2000000");
    b.property_empty("allow-el2");
    b.property_u64_list("reg", &[0xa200_0000, 0x4000]);
    b.end_node();
    b.end_node();
    b.begin_node("mem_co_node");
    // 12-byte (hi_be32, lo_be32, size_be32) encoding a > 4 GiB base: 0x8_0300_0000 + 0x10_0000.
    b.property_u32_list("opaque_mem_co", &[0x8, 0x0300_0000, 0x10_0000]);
    b.end_node();
    b.end_node();
    let dtb = b.finish().expect("finish fdt");

    let rules = parse_fdt_firewall_rules(&dtb, "gc").expect("parse fdt");
    // tz_carveout: sec+dma (2), shared_buf: sec+ns (2), el2_buf: sec+ns (2), mem_co_node: sec (1).
    assert_eq!(rules.len(), 7);
    assert!(rules.iter().any(|r| r.name == "gc:/mem_co_node:sec"
        && r.start == 0x8_0300_0000
        && r.size == 0x10_0000));

    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    assert_eq!(load_fdt_firewall_into(&fw, &dtb, "gc").expect("load"), 7);

    // 1. tz_carveout (locked, stream 0x8100): real CPU (stream_id = None) & real DMA (priv = 0).
    let tz = 0xa000_0100;
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            tz,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            0
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            tz,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            tz,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            2
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            tz,
            4,
            AccessKind::Read,
            SecurityState::Secure,
            0
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            tz,
            4,
            AccessKind::Read,
            SecurityState::Secure,
            1
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            tz,
            4,
            AccessKind::Read,
            SecurityState::Root,
            3
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x8100,
            tz,
            4,
            true,
            SecurityState::NonSecure
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x8100,
            tz,
            4,
            false,
            SecurityState::Secure
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x9999,
            tz,
            4,
            true,
            SecurityState::NonSecure
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x9999,
            tz,
            4,
            true,
            SecurityState::Secure
        ))
        .is_err()
    );

    // 2. shared_buf (allow-ns-el1): permits NS-EL1+ and S-EL1+, denies NS-EL0 and DMA.
    let sh = 0xa100_0100;
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            sh,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            0
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            sh,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            sh,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            2
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            sh,
            4,
            AccessKind::Read,
            SecurityState::Secure,
            1
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x8100,
            sh,
            4,
            false,
            SecurityState::NonSecure
        ))
        .is_err()
    );

    // 3. el2_buf (allow-el2): permits NS-EL2 and S-EL1+, denies NS-EL0 and NS-EL1.
    let el2 = 0xa200_0100;
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            el2,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            0
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            el2,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            el2,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            2
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            el2,
            4,
            AccessKind::Read,
            SecurityState::Secure,
            1
        ))
        .is_ok()
    );

    // 4. > 4 GiB opaque_mem_co protects 0x8_0300_0000, NOT truncated low 0x0300_0000.
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0x8_0300_0100,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0x8_0300_0100,
            4,
            AccessKind::Read,
            SecurityState::Secure,
            1
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0x0300_0100,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_ok()
    );

    let bytes = fw.snapshot_bytes().expect("snap");
    let fw2 = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    fw2.restore_bytes(&bytes).expect("restore");
    assert!(
        fw2.check(&BusTxn::cpu(
            ChipId(0),
            tz,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_err()
    );
    assert!(
        fw2.check(&BusTxn::cpu(
            ChipId(0),
            tz,
            4,
            AccessKind::Read,
            SecurityState::Secure,
            1
        ))
        .is_ok()
    );
    assert!(
        fw2.check(&BusTxn::dma(
            ChipId(1),
            0x8100,
            tz,
            4,
            true,
            SecurityState::NonSecure
        ))
        .is_ok()
    );

    assert!(matches!(
        parse_fdt_firewall_rules(&[0u8; 16], "bad"),
        Err(FirewallLoaderError::MalformedContainer(_))
    ));
}

#[test]
fn elf64_ac_config_loader_validates_bounds_multi_table_and_atomicity() {
    let xbl = build_test_elf64_ac(0xd801_0000, 0xd802_0000, 0x83, 0x010b);
    let hyp = build_test_elf64_ac(0xd803_0000, 0xd804_0000, 0x13, 0x0200);
    let tz = build_test_elf64_ac(0xd805_0000, 0xd806_0000, 0x8b, 0x0300);

    let rules = parse_elf64_ac_config_rules(&xbl, "xbl_ac").expect("parse xbl");
    assert_eq!(rules.len(), 2);
    assert!(rules.iter().all(|r| r.locked && r.perms == AccessPerms::RW));

    // Loading multiple tables into one firewall assigns unique non-colliding IDs with no overwrite.
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    assert_eq!(
        load_elf64_ac_config_into(&fw, &xbl, "xbl_ac").expect("xbl"),
        2
    );
    assert_eq!(
        load_elf64_ac_config_into(&fw, &hyp, "hyp_ac").expect("hyp"),
        3
    );
    assert_eq!(load_elf64_ac_config_into(&fw, &tz, "tz_ac").expect("tz"), 3);
    let unique_ids: std::collections::BTreeSet<u32> =
        fw.with_mut(|inner| inner.rules().iter().map(|r| r.rule_id).collect());
    assert_eq!(unique_ids.len(), 8);
    assert!(!unique_ids.contains(&0));

    // Real CPU & DMA checks on loaded ELF64 rules (no fake CPU stream_id).
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd801_0010,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd801_0010,
            4,
            AccessKind::Read,
            SecurityState::Secure,
            1
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x010b,
            0xd801_0010,
            4,
            true,
            SecurityState::NonSecure
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x010c,
            0xd801_0010,
            4,
            true,
            SecurityState::NonSecure
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd803_0010,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd803_0010,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            2
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd803_0010,
            4,
            AccessKind::Read,
            SecurityState::Secure,
            1
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x0200,
            0xd803_0010,
            4,
            false,
            SecurityState::NonSecure
        ))
        .is_ok()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd805_0010,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            0
        ))
        .is_err()
    );
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd805_0010,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_ok()
    );

    // Reloading unlocked hyp_ac updates in place without growing rule count.
    let hyp_v2 = build_test_elf64_ac(0xd807_0000, 0xd808_0000, 0x13, 0x0200);
    assert_eq!(
        load_elf64_ac_config_into(&fw, &hyp_v2, "hyp_ac").expect("hyp v2"),
        3
    );
    assert_eq!(fw.with_mut(|inner| inner.rules().len()), 8);
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd807_0010,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_err()
    );

    // Atomic batch rejection: new rule + locked xbl_ac collision applies NEITHER rule.
    let mut mixed = parse_elf64_ac_config_rules(
        &build_test_elf64_ac(0xd809_0000, 0xd80a_0000, 0x03, 0x0400),
        "new_tbl",
    )
    .expect("new_tbl");
    mixed.extend(rules);
    assert!(matches!(
        gndli_system::load_rules_into_firewall(&fw, mixed),
        Err(FirewallLoaderError::ApplyFailed(_))
    ));
    assert_eq!(fw.with_mut(|inner| inner.rules().len()), 8);
    assert!(
        fw.check(&BusTxn::cpu(
            ChipId(0),
            0xd809_0010,
            4,
            AccessKind::Read,
            SecurityState::NonSecure,
            1
        ))
        .is_ok()
    );

    let bad = build_test_elf64_ac(0xd802_0000, 0xd801_0000, 0x3, 1);
    assert!(matches!(
        parse_elf64_ac_config_rules(&bad, "bad"),
        Err(FirewallLoaderError::InvalidRegionBounds { .. })
    ));
}

#[test]
fn single_container_duplicate_fdt_leaf_names_and_multi_table_elf_stay_distinct() {
    // FDT with identical leaf names under distinct parents AND duplicate siblings, all locked.
    let mut b = FdtBuilder::new();
    b.begin_node("");
    for (parent, base) in [("sswrp_a", 0xc000_0000u64), ("sswrp_b", 0xc001_0000u64)] {
        b.begin_node(parent);
        b.begin_node("firewall_region");
        b.property_empty("locked");
        b.property_u64_list("reg", &[base, 0x1000]);
        b.end_node();
        b.end_node();
    }
    b.begin_node("sswrp_c");
    for base in [0xc002_0000u64, 0xc003_0000u64] {
        b.begin_node("firewall_region");
        b.property_empty("locked");
        b.property_u64_list("reg", &[base, 0x1000]);
        b.end_node();
    }
    b.end_node();
    b.end_node();
    let dtb = b.finish().expect("finish fdt");

    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    assert_eq!(
        load_fdt_firewall_into(&fw, &dtb, "gc").expect("load fdt"),
        4
    );
    let fdt_names: std::collections::BTreeSet<String> =
        fw.with_mut(|inner| inner.rules().iter().map(|r| r.name.clone()).collect());
    assert_eq!(fdt_names.len(), 4);
    assert!(fdt_names.contains("gc:/sswrp_a/firewall_region:sec"));
    assert!(fdt_names.contains("gc:/sswrp_b/firewall_region:sec"));

    // Single ELF64 container holding two separate AC tables, both locked.
    let mut elf = vec![0u8; 0x300];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let ph = 64usize;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 8..ph + 16].copy_from_slice(&0x100u64.to_le_bytes());
    elf[ph + 16..ph + 24].copy_from_slice(&0xd900_0000u64.to_le_bytes());
    elf[ph + 24..ph + 32].copy_from_slice(&0xd900_0000u64.to_le_bytes());
    elf[ph + 32..ph + 40].copy_from_slice(&0x180u64.to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&0x1000u64.to_le_bytes());
    for (hdr_off, ent_off, ent_va, start, sid) in [
        (
            0x100usize,
            0x118usize,
            0xd900_0018u64,
            0xd910_0000u64,
            0x10u32,
        ),
        (
            0x140usize,
            0x158usize,
            0xd900_0058u64,
            0xd920_0000u64,
            0x20u32,
        ),
    ] {
        elf[hdr_off..hdr_off + 4].copy_from_slice(&1u32.to_le_bytes());
        elf[hdr_off + 4..hdr_off + 8].copy_from_slice(&1u32.to_le_bytes());
        elf[hdr_off + 8..hdr_off + 12].copy_from_slice(&1u32.to_le_bytes());
        elf[hdr_off + 16..hdr_off + 24].copy_from_slice(&ent_va.to_le_bytes());
        elf[ent_off..ent_off + 8].copy_from_slice(&start.to_le_bytes());
        elf[ent_off + 8..ent_off + 16].copy_from_slice(&(start + 0x1000).to_le_bytes());
        elf[ent_off + 16..ent_off + 20].copy_from_slice(&0x83u32.to_le_bytes());
        elf[ent_off + 20..ent_off + 24].copy_from_slice(&sid.to_le_bytes());
    }
    assert_eq!(
        load_elf64_ac_config_into(&fw, &elf, "multi").expect("load multi"),
        4
    );
    let all_names: std::collections::BTreeSet<String> =
        fw.with_mut(|inner| inner.rules().iter().map(|r| r.name.clone()).collect());
    assert_eq!(all_names.len(), 8);
    assert!(all_names.contains("multi:t0:ac#0:sec"));
    assert!(all_names.contains("multi:t1:ac#0:sec"));
    // Both tables' carveouts remain enforced simultaneously.
    for addr in [
        0xc000_0000u64,
        0xc001_0000,
        0xc002_0000,
        0xc003_0000,
        0xd910_0000,
        0xd920_0000,
    ] {
        assert!(
            fw.check(&BusTxn::cpu(
                ChipId(0),
                addr,
                4,
                AccessKind::Read,
                SecurityState::NonSecure,
                1
            ))
            .is_err()
        );
    }
}

#[test]
fn dma_only_blocks_forged_cpu_stream_id_and_interval_index_matches_linear_scan() {
    use gndli_system::{BusFirewall, FirewallAction, FirewallRule};
    use std::collections::BTreeSet;

    let mut b = FdtBuilder::new();
    b.begin_node("");
    b.begin_node("reserved-memory");
    b.begin_node("tz_only@a0000000");
    b.property_empty("no-map");
    b.property_u64_list("reg", &[0xa000_0000, 0x1000]);
    b.property_u32_list("stream-ids", &[0x8100]);
    b.end_node();
    b.end_node();
    b.end_node();
    let dtb = b.finish().expect("finish fdt");
    let fw = SharedFabricFirewall::new(FirewallPolicy::DefaultAllow);
    assert_eq!(load_fdt_firewall_into(&fw, &dtb, "gc").expect("load"), 2);

    // Forged EL0 CPU transaction carrying the allowlisted stream ID must NOT match `:dma`.
    let forged = BusTxn::cpu(
        ChipId(0),
        0xa000_0010,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        0,
    )
    .with_stream_id(0x8100);
    assert!(fw.check(&forged).is_err());
    // Genuine DMA on the same stream ID is permitted.
    assert!(
        fw.check(&BusTxn::dma(
            ChipId(1),
            0x8100,
            0xa000_0010,
            4,
            false,
            SecurityState::NonSecure,
        ))
        .is_ok()
    );

    // Interval index parity against linear fallback across 320 rules + overlapping Deny/Allow.
    let mut indexed = BusFirewall::new(FirewallPolicy::DefaultAllow);
    for i in 0..300u64 {
        let base = 0x1000_0000 + i * 0x2000;
        indexed.add_rule(FirewallRule {
            name: format!("r{i}"),
            start: base,
            size: 0x1000,
            allowed_states: BTreeSet::from([SecurityState::Secure]),
            perms: AccessPerms::RW,
            action: FirewallAction::Allow,
            rule_id: (i as u32) + 1,
            ..Default::default()
        });
    }
    indexed.add_rule(FirewallRule {
        name: "allow_wide".into(),
        start: 0x1001_0000,
        size: 0x4000,
        allowed_states: BTreeSet::from([SecurityState::NonSecure]),
        perms: AccessPerms::RW,
        action: FirewallAction::Allow,
        min_priv_level: 1,
        rule_id: 500,
        ..Default::default()
    });
    indexed.add_rule(FirewallRule {
        name: "deny_first".into(),
        start: 0x1001_1000,
        size: 0x100,
        perms: AccessPerms::WRITE,
        action: FirewallAction::Deny,
        rule_id: 501,
        ..Default::default()
    });
    indexed.add_rule(FirewallRule {
        name: "deny_second".into(),
        start: 0x1001_1000,
        size: 0x100,
        perms: AccessPerms::WRITE,
        action: FirewallAction::Deny,
        rule_id: 502,
        ..Default::default()
    });

    // Direct JSON round-trip leaves `index_valid == false` (linear scan) yet compares equal.
    let json = serde_json::to_string(&indexed).expect("serialize");
    let linear: BusFirewall = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(indexed, linear);

    for (addr, kind, sec) in [
        (0x1000_0000u64, AccessKind::Read, SecurityState::NonSecure),
        (0x1000_1800, AccessKind::Read, SecurityState::NonSecure),
        (0x1001_0010, AccessKind::Read, SecurityState::NonSecure),
        (0x1001_1000, AccessKind::Write, SecurityState::NonSecure),
        (0x1001_1000, AccessKind::Read, SecurityState::NonSecure),
        (0x1001_1000, AccessKind::Write, SecurityState::Secure),
        (0x1025_6000, AccessKind::Read, SecurityState::NonSecure),
    ] {
        let txn = BusTxn::cpu(ChipId(0), addr, 4, kind, sec, 1);
        assert_eq!(
            indexed.check_ro(&txn),
            linear.check_ro(&txn),
            "addr={addr:#x}"
        );
    }
    let deny = indexed
        .check_ro(&BusTxn::cpu(
            ChipId(0),
            0x1001_1000,
            4,
            AccessKind::Write,
            SecurityState::NonSecure,
            1,
        ))
        .expect_err("must deny");
    assert_eq!(deny.rule_name.as_deref(), Some("deny_first"));
}

#[test]
fn genter_gexit_rejects_el0_and_roundtrips_snapshot_v4() {
    // 1. Disabled extension falls through to DecodeError.
    let mut disabled = make_chip_with_guarded(GL1_VBAR, GL2_VBAR, false);
    disabled.set_priv_level(Some(1));
    write_word(&mut disabled, CODE_BASE, A64_INSN_GENTER);
    assert!(matches!(
        disabled.run_instructions(1).expect("run"),
        SysExit::EmuExit {
            exit: EmuExit::DecodeError { .. },
            ..
        }
    ));

    // 2. EL0 genter delivers UND (EC=0x00) to VBAR_EL1 + 0x400 when auto_sync_paging is on.
    let mut el0 = make_chip_with_guarded(GL1_VBAR, GL2_VBAR, true);
    el0.set_auto_sync_paging(true);
    el0.set_el3(Some(Aarch64El3::new(
        ExceptionLevel::El0,
        SecurityState::NonSecure,
    )));
    el0.emu_mut()
        .set_reg("vbar_el1", u128::from(EL1_VBAR))
        .expect("vbar");
    write_word(&mut el0, CODE_BASE, A64_INSN_GENTER);
    write_word(&mut el0, EL1_LOWER_SYNC, A64_INSN_NOP);
    assert_eq!(
        el0.run_instructions(1).expect("run el0"),
        SysExit::QuantumLimit
    );
    assert_eq!(el0.emu().pc().offset, EL1_LOWER_SYNC + 4);
    assert_eq!(el0.guarded_ext().expect("ext").level(), GuardedLevel::None);

    // 3. EL1 genter -> GL2, SnapshotV4 round-trip mid-call, gexit -> CODE_BASE + 4.
    let mut chip = make_chip_with_guarded(GL1_VBAR, GL2_VBAR, true);
    chip.set_priv_level(Some(1));
    write_word(&mut chip, CODE_BASE, A64_INSN_GENTER);
    write_word(&mut chip, CODE_BASE + 4, A64_INSN_NOP);
    write_word(&mut chip, GL2_VBAR, A64_INSN_NOP);
    write_word(&mut chip, GL2_VBAR + 4, A64_INSN_GEXIT);
    // Unguarded unknown opcode still traps.
    write_word(&mut chip, CODE_BASE + 8, A64_INSN_UNDEF);

    let mut machine = Machine::new();
    machine.add_chip(chip).expect("add chip");
    assert_eq!(
        machine.step_chip(ChipId(0), 1).expect("enter gl2"),
        SysExit::QuantumLimit
    );
    {
        let c = machine.chip(ChipId(0)).expect("chip");
        assert_eq!(c.guarded_ext().expect("ext").level(), GuardedLevel::Gl2);
        assert_eq!(c.guarded_ext().expect("ext").elr_gl2, CODE_BASE + 4);
        assert_eq!(c.emu().pc().offset, GL2_VBAR + 4);
    }

    let snap = SnapshotV4::capture(&mut machine).expect("capture v4");
    let wire = snap.to_bytes().expect("to bytes");
    let decoded = SnapshotV4::from_bytes(&wire).expect("from bytes");

    let mut fresh_chip = make_chip_with_guarded(0, 0, false);
    fresh_chip.set_priv_level(Some(1));
    let mut fresh = Machine::new();
    fresh.add_chip(fresh_chip).expect("add fresh");
    decoded.apply_to(&mut fresh).expect("apply v4");
    assert_eq!(
        fresh
            .chip(ChipId(0))
            .expect("c")
            .guarded_ext()
            .expect("ext")
            .level(),
        GuardedLevel::Gl2
    );

    assert_eq!(
        fresh.step_chip(ChipId(0), 1).expect("exit gl2"),
        SysExit::QuantumLimit
    );
    let c = fresh.chip(ChipId(0)).expect("c");
    assert_eq!(c.guarded_ext().expect("ext").level(), GuardedLevel::None);
    assert_eq!(c.emu().pc().offset, CODE_BASE + 8);

    // 4. Unguarded gexit and GL1 fallback when vbar_gl2 == 0.
    let mut gl1 = make_chip_with_guarded(GL1_VBAR, 0, true);
    gl1.set_priv_level(Some(1));
    write_word(&mut gl1, CODE_BASE, A64_INSN_GENTER);
    write_word(&mut gl1, GL1_VBAR, A64_INSN_NOP);
    assert_eq!(
        gl1.run_instructions(1).expect("enter gl1"),
        SysExit::QuantumLimit
    );
    assert_eq!(gl1.guarded_ext().expect("ext").level(), GuardedLevel::Gl1);

    let mut bad_exit = make_chip_with_guarded(GL1_VBAR, GL2_VBAR, true);
    bad_exit.set_priv_level(Some(1));
    write_word(&mut bad_exit, CODE_BASE, A64_INSN_GEXIT);
    assert!(matches!(
        bad_exit.run_instructions(1).expect("run bad exit"),
        SysExit::EmuExit {
            exit: EmuExit::DecodeError { .. },
            ..
        }
    ));
}
