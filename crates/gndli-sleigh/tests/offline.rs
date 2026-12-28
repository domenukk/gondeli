//! Offline unit/integration tests for `gndli-sleigh` using clean-room synthetic specs.

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_sleigh::{
    CompileConfig, CompiledIsa, ContextFieldDef, ContextState, Decoder, ExecutionFidelity,
    LanguageRegistry, OverlayEntry, PcodeOp, RegisterDef, RegisterMap, SleighError,
    SpecAttachVariables, SpecConstructor, SpecContext, SpecContextField, SpecModel,
    SpecRegisterGroup, SpecSpace, SpecToken, SpecTokenField, SystemOverlaySpec, UserOpId,
    default_context_from_fields, noflow_mask, parse_cspec, parse_ldefs, parse_pspec,
};

const SYNTH_SLASPEC: &str = r#"
define endian=little;
define alignment=1;

define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define space csr type=ram_space size=2 wordsize=4;

define register offset=0x00 size=4 [ r0 r1 r2 r3 sp pc ];
define register offset=0x40 size=4 [ contextreg ];

define context contextreg
    mode=(0,0)
    wide=(1,2)
    sticky=(3,3) noflow
;

define token op8(8)
    op=(0,7)
;
define token arg16(16)
    imm16=(0,15)
;

define pcodeop trap_unmodeled;
define pcodeop hint_stub;

:nop is op=0x00 { }

:inc r0 is op=0x01 {
    r0 = r0 + 1;
}

:add_mode is op=0x02 & mode=0 {
    r0 = r0 + r1;
}

:add_mode_alt is op=0x02 & mode=1 {
    r0 = r0 - r1;
}

:ld_ram imm16 is op=0x10; imm16 {
    local ptr:4 = imm16;
    r0 = *[ram]:4 ptr;
}

:st_csr imm16 is op=0x11; imm16 {
    local ptr:2 = imm16;
    *[csr]:4 ptr = r0;
}

:ld_csr imm16 is op=0x12; imm16 {
    local ptr:2 = imm16;
    r0 = *[csr]:4 ptr;
}

:rep_dec is op=0x20 {
<again>
    if (r1 == 0) goto <done>;
    r0 = r0 + 1;
    r1 = r1 - 1;
    goto <again>;
<done>
}

:skip_if_zero is op=0x21 {
    if (r0 == 0) goto <exit>;
    r0 = r0 + 1;
<exit>
}

:set_next_sticky is op=0x30 [ sticky=1; globalset(inst_next, sticky); ] {
    r2 = 1;
}

:check_sticky is op=0x31 & sticky=1 {
    r2 = 2;
}

:check_sticky_off is op=0x31 & sticky=0 {
    r2 = 0;
}

:set_far_mode imm16 is op=0x32; imm16 [ mode=1; globalset(imm16, mode); ] {
    local dst:4 = zext(imm16:2);
    goto [dst];
}

:do_trap is op=0x40 {
    trap_unmodeled(r0);
}

:do_hint is op=0x41 {
    hint_stub();
}
"#;

fn compile_synth() -> CompiledIsa {
    CompiledIsa::from_slaspec_str(
        "synth.slaspec",
        SYNTH_SLASPEC,
        CompileConfig {
            language_id: "synth:LE:32:default".to_string(),
            arch: Some(ArchId::Custom(42)),
            ..CompileConfig::default()
        },
    )
    .expect("synthetic slaspec compiles")
}

#[test]
fn compiled_isa_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CompiledIsa>();
    let isa = compile_synth();
    let dyn_dec: &dyn Decoder = &isa;
    assert_eq!(dyn_dec.spec_digest(), isa.spec_digest());
    assert_eq!(
        dyn_dec.isa_info().default_space,
        gndli_core::DEFAULT_RAM_SPACE
    );
}

#[test]
fn spaces_wordsize_and_load_store_target_space() {
    let isa = compile_synth();
    let info = isa.info();
    assert_eq!(info.endian, Endianness::Little);
    assert_eq!(info.addr_bits, 32);

    let const_sp = info.space(info.const_space).expect("const space");
    assert_eq!(const_sp.kind, AddressSpaceKind::Constant);
    let ram = info.space_by_name("ram").expect("ram space");
    assert_eq!(ram.kind, AddressSpaceKind::Ram);
    assert_eq!(ram.wordsize, 1);
    assert!(ram.is_default);
    let reg = info.space_by_name("register").expect("register space");
    assert_eq!(reg.kind, AddressSpaceKind::Register);
    let uniq = info.space_by_name("unique").expect("unique space");
    assert_eq!(uniq.kind, AddressSpaceKind::Unique);
    let csr = info.space_by_name("csr").expect("csr space");
    assert_eq!(csr.kind, AddressSpaceKind::Ram);
    assert_eq!(csr.wordsize, 4);
    assert!(!csr.is_default);

    let addr = Address {
        space: ram.id,
        offset: 0x1000,
    };
    let ld_ram = isa
        .decode(addr, &[0x10, 0x34, 0x12], isa.default_context())
        .expect("ld_ram");
    assert_eq!(ld_ram.len, 3);
    assert_eq!(ld_ram.mnemonic, "ld_ram");
    let load_op = ld_ram
        .ops
        .iter()
        .find(|o| o.op == PcodeOp::Load)
        .expect("Load op");
    assert_eq!(load_op.target_space, Some(ram.id));

    let st_csr = isa
        .decode(addr, &[0x11, 0x04, 0x00], isa.default_context())
        .expect("st_csr");
    let store_op = st_csr
        .ops
        .iter()
        .find(|o| o.op == PcodeOp::Store)
        .expect("Store op");
    assert_eq!(store_op.target_space, Some(csr.id));

    let ld_csr = isa
        .decode(addr, &[0x12, 0x04, 0x00], isa.default_context())
        .expect("ld_csr");
    let load_csr = ld_csr
        .ops
        .iter()
        .find(|o| o.op == PcodeOp::Load)
        .expect("Load csr op");
    assert_eq!(load_csr.target_space, Some(csr.id));
}

#[test]
fn context_noflow_clearing_and_globalset() {
    let isa = compile_synth();
    let ram = isa.info().default_space;
    let addr = Address {
        space: ram,
        offset: 0x1000,
    };
    let base_ctx = isa.default_context();
    let sticky_field = isa.info().context_field("sticky").expect("sticky field");
    assert!(sticky_field.noflow);

    let mode_field = isa.info().context_field("mode").expect("mode field");
    assert!(!mode_field.noflow);

    // `set_next_sticky` emits `globalset(inst_next, sticky)` -> reflected in `next_context`,
    // NOT in `context_commits`.
    let set_insn = isa
        .decode(addr, &[0x30], base_ctx)
        .expect("set_next_sticky");
    assert_eq!(set_insn.len, 1);
    assert!(set_insn.context_commits.is_empty());
    assert_eq!(set_insn.next_context.get(sticky_field).expect("get"), 1);

    // Next instruction sees sticky=1, and because sticky is noflow, clears it on its own next_context.
    let next_addr = set_insn.fallthrough_addr();
    let check_on = isa
        .decode(next_addr, &[0x31], set_insn.next_context)
        .expect("check_sticky");
    assert_eq!(check_on.mnemonic, "check_sticky");
    assert_eq!(check_on.next_context.get(sticky_field).expect("get"), 0);

    // Subsequent instruction sees sticky=0.
    let check_off = isa
        .decode(check_on.fallthrough_addr(), &[0x31], check_on.next_context)
        .expect("check_sticky_off");
    assert_eq!(check_off.mnemonic, "check_sticky_off");

    // Non-fall-through globalset lands in `context_commits` and does NOT alter `next_context.mode`.
    let far = isa
        .decode(addr, &[0x32, 0x00, 0x20], base_ctx)
        .expect("set_far_mode");
    assert_eq!(far.next_context.get(mode_field).expect("get"), 0);
    assert_eq!(far.context_commits.len(), 1);
    let (target, mask, value) = far.context_commits[0];
    assert_eq!(
        target,
        Address {
            space: ram,
            offset: 0x2000,
        }
    );
    let applied = base_ctx.apply_commit(mask, value);
    assert_eq!(applied.get(mode_field).expect("get"), 1);

    let alt = isa.decode(target, &[0x02], applied).expect("add_mode_alt");
    assert_eq!(alt.mnemonic, "add_mode_alt");
    assert_eq!(
        alt.next_context.get(mode_field).expect("flowing preserved"),
        1
    );
}

#[test]
fn context_state_big_endian_bit_numbering_and_masks() {
    let addrsize = ContextFieldDef {
        name: "addrsize".to_string(),
        low_bit: 4,
        high_bit: 5,
        noflow: false,
        default_value: 2,
    };
    let bit64 = ContextFieldDef {
        name: "bit64".to_string(),
        low_bit: 4,
        high_bit: 4,
        noflow: false,
        default_value: 0,
    };
    let high_field = ContextFieldDef {
        name: "high_field".to_string(),
        low_bit: 100,
        high_bit: 103,
        noflow: true,
        default_value: 0,
    };

    let mut ctx = ContextState::ZERO;
    ctx.set(&addrsize, 2).expect("set addrsize=2");
    // SLEIGH big-endian bit numbering: low_bit (4) is MSB -> bit 4 = 1, bit 5 = 0.
    assert!(ctx.bit(4));
    assert!(!ctx.bit(5));
    assert_eq!(ctx.get(&addrsize).expect("get addrsize"), 2);
    assert_eq!(ctx.get(&bit64).expect("get bit64"), 1);

    ctx.set(&high_field, 0b1011).expect("set high_field");
    assert_eq!(ctx.get(&high_field).expect("get high_field"), 0b1011);
    let roundtrip = ContextState::from_bytes(&ctx.to_bytes()).expect("roundtrip");
    assert_eq!(roundtrip, ctx);

    let mask = noflow_mask(&[addrsize.clone(), high_field.clone()]).expect("noflow mask");
    let defaults =
        default_context_from_fields(&[addrsize.clone(), high_field.clone()]).expect("defaults");
    let cleared = ctx.apply_noflow_clear(mask, defaults);
    assert_eq!(cleared.get(&addrsize).expect("preserved"), 2);
    assert_eq!(cleared.get(&high_field).expect("cleared"), 0);

    // Overflow value is rejected.
    assert!(matches!(
        ctx.set(&addrsize, 4),
        Err(SleighError::InvalidContextField { .. })
    ));
}

#[test]
fn relative_intra_instruction_branches_forward_back_and_exit() {
    let isa = compile_synth();
    let addr = Address {
        space: isa.info().default_space,
        offset: 0x1000,
    };
    let const_space = isa.info().const_space;

    let rep = isa
        .decode(addr, &[0x20], isa.default_context())
        .expect("rep_dec");
    let mut saw_positive_exit = false;
    let mut saw_negative_back = false;
    for (idx, op) in rep.ops.iter().enumerate() {
        if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch) && op.inputs[0].space == const_space
        {
            let delta = op.inputs[0].offset as i64;
            let resolved = (idx as i64) + delta;
            assert!((0..=(rep.ops.len() as i64)).contains(&resolved));
            if resolved == rep.ops.len() as i64 && delta > 0 {
                saw_positive_exit = true;
            }
            if delta < 0 {
                saw_negative_back = true;
            }
        }
    }
    assert!(
        saw_positive_exit,
        "expected forward exit CBranch to ops.len()"
    );
    assert!(saw_negative_back, "expected negative back-edge Branch");

    let skip = isa
        .decode(addr, &[0x21], isa.default_context())
        .expect("skip_if_zero");
    assert!(skip.ops.iter().any(|o| o.op == PcodeOp::CBranch));
}

#[test]
fn callother_unregistered_defaults_to_unmodeled_and_overlay_changes_digest() {
    let isa = compile_synth();
    let addr = Address {
        space: isa.info().default_space,
        offset: 0x1000,
    };
    let trap = isa
        .decode(addr, &[0x40], isa.default_context())
        .expect("do_trap");
    let co = trap
        .ops
        .iter()
        .find(|o| o.op == PcodeOp::CallOther)
        .expect("CallOther");
    let uid = co.user_op.expect("resolved user_op");
    assert_eq!(isa.info().user_op_name(uid), Some("trap_unmodeled"));
    assert_eq!(isa.user_op_fidelity(uid), ExecutionFidelity::Unmodeled);
    assert_eq!(
        isa.user_op_fidelity(UserOpId(9999)),
        ExecutionFidelity::Unmodeled
    );

    let mut overlay = SystemOverlaySpec::new("synth-overlay", 1);
    overlay.insert(OverlayEntry {
        id: "ovl.synth.hint".to_string(),
        name: "hint_stub".to_string(),
        fidelity: ExecutionFidelity::Stubbed,
        description: "Deterministic hint no-op".to_string(),
        fixup_pcode: None,
    });
    let isa_with_ovl = isa.with_overlay(overlay).expect("with_overlay");
    assert_ne!(isa.spec_digest(), isa_with_ovl.spec_digest());
    assert_eq!(
        isa_with_ovl.overlay().fidelity_of("hint_stub"),
        ExecutionFidelity::Stubbed
    );
    assert_eq!(
        isa_with_ovl.overlay().fidelity_of("trap_unmodeled"),
        ExecutionFidelity::Unmodeled
    );
}

#[test]
fn spec_model_render_compile_decode_roundtrip() {
    let model = SpecModel {
        name: "tiny-model".to_string(),
        version: 1,
        endian: Endianness::Little,
        alignment: 2,
        spaces: vec![
            SpecSpace {
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                size: 4,
                wordsize: 1,
                is_default: true,
            },
            SpecSpace {
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                size: 4,
                wordsize: 1,
                is_default: false,
            },
        ],
        register_groups: vec![
            SpecRegisterGroup {
                offset: 0,
                size: 4,
                names: vec![
                    "r0".to_string(),
                    "r1".to_string(),
                    "r2".to_string(),
                    "r3".to_string(),
                ],
            },
            SpecRegisterGroup {
                offset: 0x20,
                size: 4,
                names: vec!["ctx".to_string()],
            },
        ],
        context: Some(SpecContext {
            register: "ctx".to_string(),
            fields: vec![SpecContextField {
                name: "flag".to_string(),
                low_bit: 0,
                high_bit: 0,
                signed: false,
                noflow: true,
            }],
        }),
        tokens: vec![SpecToken {
            name: "ins".to_string(),
            bits: 16,
            endian: None,
            fields: vec![
                SpecTokenField {
                    name: "opc".to_string(),
                    low_bit: 0,
                    high_bit: 3,
                    signed: false,
                    hex: true,
                },
                SpecTokenField {
                    name: "rd".to_string(),
                    low_bit: 4,
                    high_bit: 5,
                    signed: false,
                    hex: false,
                },
                SpecTokenField {
                    name: "imm".to_string(),
                    low_bit: 8,
                    high_bit: 15,
                    signed: false,
                    hex: true,
                },
            ],
        }],
        attach_variables: vec![SpecAttachVariables {
            fields: vec!["rd".to_string()],
            registers: vec![
                "r0".to_string(),
                "r1".to_string(),
                "r2".to_string(),
                "r3".to_string(),
            ],
        }],
        attach_values: Vec::new(),
        attach_names: Vec::new(),
        user_ops: Vec::new(),
        constructors: vec![SpecConstructor {
            table: None,
            display: "movi rd, imm".to_string(),
            pattern: "opc=0x1 & rd & imm".to_string(),
            actions: None,
            body: "rd = zext(imm:1);".to_string(),
        }],
        extra_lines: Vec::new(),
    };

    let rendered = model.render();
    let isa =
        CompiledIsa::from_slaspec_str("tiny_model.slaspec", &rendered, CompileConfig::default())
            .expect("rendered SpecModel compiles");
    let addr = Address {
        space: isa.info().default_space,
        offset: 0x0,
    };
    // opc=1, rd=2 (bits 4..5 = 2 -> 0x20 | 0x01 = 0x21), imm=0x7f
    let decoded = isa
        .decode(addr, &[0x21, 0x7f], isa.default_context())
        .expect("decode movi");
    assert_eq!(decoded.len, 2);
    assert_eq!(decoded.mnemonic, "movi");
    assert!(decoded.operands_text.contains("r2"));
}

#[test]
fn cache_roundtrip_and_corruption_rejection() {
    let isa = compile_synth();
    let blob = isa.to_bytes().expect("serialize");
    let restored = CompiledIsa::from_bytes(&blob).expect("deserialize");
    assert_eq!(isa.spec_digest(), restored.spec_digest());

    let addr = Address {
        space: isa.info().default_space,
        offset: 0x4000,
    };
    let a = isa
        .decode(addr, &[0x20], isa.default_context())
        .expect("orig decode");
    let b = restored
        .decode(addr, &[0x20], restored.default_context())
        .expect("restored decode");
    assert_eq!(a, b);

    // Truncation rejected.
    assert!(CompiledIsa::from_bytes(&blob[..10]).is_err());
    assert!(CompiledIsa::from_bytes(&blob[..blob.len() - 1]).is_err());

    // Bad magic rejected.
    let mut bad_magic = blob.clone();
    bad_magic[0] ^= 0xff;
    assert!(CompiledIsa::from_bytes(&bad_magic).is_err());

    // Bad version rejected.
    let mut bad_ver = blob.clone();
    bad_ver[4] = 99;
    assert!(CompiledIsa::from_bytes(&bad_ver).is_err());

    // Flipped bit in payload rejected by BLAKE3 checksum.
    let mut flipped = blob.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x01;
    assert!(CompiledIsa::from_bytes(&flipped).is_err());

    // Trailing byte and huge claimed payload length rejected without OOM.
    let mut trailing = blob.clone();
    trailing.push(0xaa);
    assert!(CompiledIsa::from_bytes(&trailing).is_err());

    let mut huge = blob.clone();
    huge[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(CompiledIsa::from_bytes(&huge).is_err());

    // Out-of-range raw context bit access never panics.
    let mut c = ContextState::ZERO;
    c.set_bit(200, true);
    assert!(!c.bit(200));
    assert!(c.is_zero());
}

#[test]
fn truncated_and_invalid_bytes_never_panic() {
    let isa = compile_synth();
    let addr = Address {
        space: isa.info().default_space,
        offset: 0x100,
    };
    let ctx = isa.default_context();
    assert!(matches!(
        isa.decode(addr, &[], ctx),
        Err(SleighError::NoMatch { available: 0, .. })
    ));
    // Truncated 3-byte instruction.
    assert!(isa.decode(addr, &[0x10], ctx).is_err());
    assert!(isa.decode(addr, &[0x10, 0x01], ctx).is_err());

    // Deterministic xorshift64 sweep over lengths 0..=16.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut buf = [0u8; 16];
    for len in 0..=16 {
        for _ in 0..256 {
            for b in &mut buf[..len] {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *b = state as u8;
            }
            match isa.decode(addr, &buf[..len], ctx) {
                Ok(inst) => {
                    assert!(inst.len >= 1);
                    assert!(usize::from(inst.len) <= len);
                }
                Err(SleighError::InvariantViolation { detail, .. }) => {
                    panic!("unexpected invariant violation: {detail}");
                }
                Err(_expected_decode_err) => {}
            }
        }
    }
}

#[test]
fn register_map_aliases_and_overlaps() {
    let reg_space = AddressSpaceId(2);
    let mut map = RegisterMap::new(
        reg_space,
        vec![
            RegisterDef {
                name: "AL".to_string(),
                offset: 0,
                size: 1,
            },
            RegisterDef {
                name: "AH".to_string(),
                offset: 1,
                size: 1,
            },
            RegisterDef {
                name: "AX".to_string(),
                offset: 0,
                size: 2,
            },
            RegisterDef {
                name: "EAX".to_string(),
                offset: 0,
                size: 4,
            },
            RegisterDef {
                name: "RAX".to_string(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "RBX".to_string(),
                offset: 8,
                size: 8,
            },
        ],
    );
    assert!(map.add_alias("ACC", "RAX"));
    assert_eq!(map.by_name("ACC").expect("alias").name, "RAX");

    // Sorted by (offset, Reverse(size), name).
    let names: Vec<&str> = map.all().iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec!["RAX", "EAX", "AX", "AL", "AH", "RBX"]);

    let ah = Varnode {
        space: reg_space,
        offset: 1,
        size: 1,
    };
    assert_eq!(map.exact(ah).expect("exact AH").name, "AH");
    assert_eq!(map.enclosing(ah).expect("enclosing AH").name, "RAX");
    let overlap_names: Vec<&str> = map
        .overlapping(ah)
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    assert_eq!(overlap_names, vec!["RAX", "EAX", "AX", "AH"]);

    let eax = Varnode {
        space: reg_space,
        offset: 0,
        size: 4,
    };
    let (parent, children) = map.parent_and_children(eax);
    assert_eq!(parent.expect("parent").name, "RAX");
    let child_names: Vec<&str> = children.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(child_names, vec!["AX", "AL", "AH"]);

    // Wrong space returns None/empty.
    let ram_vn = Varnode {
        space: AddressSpaceId(1),
        offset: 0,
        size: 8,
    };
    assert!(map.exact(ram_vn).is_none());
    assert!(map.overlapping(ram_vn).is_empty());
}

#[test]
fn xml_metadata_parsers_ldefs_pspec_cspec() {
    let ldefs = r#"<?xml version="1.0" encoding="UTF-8"?>
<language_definitions>
  <language processor="synth" endian="little" size="64" variant="default" version="1.0"
            slafile="synth.sla" processorspec="synth.pspec" id="synth:LE:64:default">
    <description>Synthetic 64-bit</description>
    <compiler name="gcc" spec="synth-gcc.cspec" id="gcc"/>
    <external_name tool="gnu" name="synth64"/>
  </language>
</language_definitions>"#;
    let langs = parse_ldefs(ldefs).expect("parse ldefs");
    assert_eq!(langs.len(), 1);
    assert_eq!(langs[0].id, "synth:LE:64:default");
    assert_eq!(langs[0].slaspec_file(), "synth.slaspec");
    assert_eq!(langs[0].compilers.len(), 1);

    let mut reg = LanguageRegistry::new();
    assert_eq!(reg.register_ldefs_xml(ldefs).expect("register"), 1);
    assert_eq!(reg.get("synth:LE:64:default").expect("get").size, 64);

    let pspec = r#"<?xml version="1.0" encoding="UTF-8"?>
<processor_spec>
  <programcounter register="pc"/>
  <context_data>
    <context_set space="ram">
      <set name="mode" val="1"/>
    </context_set>
    <tracked_set space="ram">
      <set name="df" val="0"/>
    </tracked_set>
  </context_data>
  <register_data>
    <register name="TB" alias="ISAModeSwitch"/>
  </register_data>
  <default_memory_blocks>
    <memory_block name="csr" start_address="csr:0x0" length="0x100" initialized="false"/>
  </default_memory_blocks>
  <default_symbols>
    <symbol name="Reset" address="ram:0x0" entry="true"/>
    <symbol name="csr0" address="csr:0x10" size="8"/>
    <symbol name="csr1" address="next" size="8"/>
  </default_symbols>
</processor_spec>"#;
    let ps = parse_pspec(pspec).expect("parse pspec");
    assert_eq!(ps.program_counter.as_deref(), Some("pc"));
    assert_eq!(ps.context_set.len(), 1);
    assert_eq!(ps.tracked_set.len(), 1);
    assert_eq!(
        ps.register_aliases.get("ISAModeSwitch").map(String::as_str),
        Some("TB")
    );
    assert_eq!(ps.default_memory_blocks.len(), 1);
    assert_eq!(ps.default_symbols.len(), 3);
    assert!(ps.default_symbols[2].is_next);
    assert_eq!(ps.default_symbols[2].space.as_deref(), Some("csr"));

    let cspec = r#"<?xml version="1.0" encoding="UTF-8"?>
<compiler_spec>
  <stackpointer register="sp" space="ram"/>
  <returnaddress><register name="lr"/></returnaddress>
  <default_proto>
    <prototype name="default" extrapop="0" stackshift="0">
      <input>
        <pentry minsize="1" maxsize="8"><register name="r0"/></pentry>
        <pentry minsize="1" maxsize="500" align="8"><addr offset="0" space="stack"/></pentry>
      </input>
      <output>
        <pentry minsize="1" maxsize="8"><register name="r0"/></pentry>
      </output>
      <killedbycall><register name="r1"/></killedbycall>
      <unaffected><register name="r4"/><register name="sp"/></unaffected>
    </prototype>
  </default_proto>
  <callfixup name="thunk">
    <target name="__thunk"/>
    <pcode><body><![CDATA[ call [r0]; ]]></body></pcode>
  </callfixup>
  <callotherfixup targetop="hint_stub">
    <pcode><input name="x"/><body><![CDATA[ r0 = r0; ]]></body></pcode>
  </callotherfixup>
</compiler_spec>"#;
    let cs = parse_cspec(cspec).expect("parse cspec");
    let def = cs.default_proto.expect("default_proto");
    assert_eq!(def.name, "default");
    assert_eq!(def.extrapop, Some(0));
    assert_eq!(def.stack_align, Some(8));
    assert_eq!(def.params.len(), 2);
    assert_eq!(def.returns.len(), 1);
    assert_eq!(def.killed_by_call.len(), 1);
    assert_eq!(def.unaffected.len(), 2);
    assert_eq!(cs.call_fixups.len(), 1);
    assert_eq!(cs.call_other_fixups.len(), 1);
}

#[test]
fn in_memory_include_resolution() {
    let mut files = BTreeMap::new();
    files.insert(
        "regs.sinc".to_string(),
        "define register offset=0 size=4 [ r0 ];".to_string(),
    );
    files.insert(
        "root.slaspec".to_string(),
        "define endian=little;\n\
         define space ram type=ram_space size=4 default;\n\
         define space register type=register_space size=4;\n\
         @include \"regs.sinc\"\n\
         define token t(8) op=(0,7);\n\
         :nop is op=0 { }\n"
            .to_string(),
    );
    let isa = CompiledIsa::from_sources("root.slaspec", &files, CompileConfig::default())
        .expect("compile with include");
    assert!(isa.registers().by_name("r0").is_some());
}

#[test]
fn patched_wazabin_macro_literal_call_and_action_local_shadowing() {
    let src = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0 size=4 [ r0 flag ];
define token wide32(32) lsb=(0,4);
define token op8(8) op=(0,3) lo=(4,7);
define pcodeop notify;
macro SetFlag(v) {
    flag = v;
    notify(flag);
}
val_sub: lsb is lo [ lsb = lo + 1; ] { t:4 = lsb; export t; }
:set_one is op=1 { SetFlag(1); }
:use_sub val_sub is op=2 & val_sub { r0 = val_sub; }
"#;
    let isa = CompiledIsa::from_slaspec_str("patch_regress.slaspec", src, CompileConfig::default())
        .expect("compile");
    let addr = Address {
        space: isa.info().default_space,
        offset: 0x100,
    };
    let s = isa
        .decode(addr, &[0x01], isa.default_context())
        .expect("set_one");
    assert!(s.ops.iter().any(|o| o.op == PcodeOp::CallOther));

    // Only 1 byte available; `lsb` in `val_sub` must be a scoped action local, not `wide32`'s `lsb`.
    let u = isa
        .decode(addr, &[0x32], isa.default_context())
        .expect("use_sub");
    assert_eq!(u.len, 1);
    assert_eq!(u.operands_text, "4");
}

#[test]
fn pspec_scoped_addresses_always_parse_hex() {
    let xml = r#"<processor_spec>
  <programcounter register="PC"/>
  <default_symbols>
    <symbol name="S_0128" address="RAM:0128" size="2"/>
    <symbol name="S_012A" address="RAM:012A" size="2"/>
    <symbol name="S_0X0130" address="RAM:0x0130" size="2"/>
    <symbol name="S_DEC_UNSCOPED" address="0x200" size="2"/>
    <symbol name="NMI" address="FFFA" size="2"/>
    <symbol name="S_HEX_A" address="A" size="1"/>
  </default_symbols>
</processor_spec>"#;
    let pspec = gndli_sleigh::parse_pspec(xml).expect("parse pspec");
    let find = |name: &str| {
        pspec
            .default_symbols
            .iter()
            .find(|s| s.name == name)
            .expect(name)
            .offset
    };
    assert_eq!(
        find("S_0128"),
        Some(0x0128),
        "RAM:0128 must be hex, not decimal"
    );
    assert_eq!(find("S_012A"), Some(0x012A));
    assert_eq!(find("S_0X0130"), Some(0x0130));
    assert_eq!(find("S_DEC_UNSCOPED"), Some(0x200));
    assert_eq!(find("NMI"), Some(0xFFFA));
    assert_eq!(find("S_HEX_A"), Some(0xA));
}
