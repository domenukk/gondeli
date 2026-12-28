//! Regression tests covering Round 1 adversarial audit findings (#149).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, BlockId, DEFAULT_RAM_SPACE,
    Endianness, Perms, ProgramDb, Provenance, ProvenanceKind, Segment, SymbolKind,
};
use gndli_ir::{
    BinaryOp, EffectId, EffectOp, ExprId, MemVer, MidBlock, MidFunc, PureExpr, Terminator, ValueId,
    ValueInfo, ValueOrigin,
};
use gndli_loader::LoadOptions;
use gndli_sleigh::{
    CompileConfig, SpecConstructor, SpecModel, SpecRegisterGroup, SpecSpace, SpecToken,
    SpecTokenField,
};
use serde_json::{Value, json};

use gndli_agent::{
    MAX_LINE_BYTES, McpServer, ProjectSession, SpecProbeVector, SpecSynthAgent, SpecSynthProbe,
    truncate_json_value,
};

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let raw = srv.handle_request_str(&req.to_string()).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let is_err = v["result"]["isError"].as_bool().unwrap_or(false);
    let text = v["result"]["content"][0]["text"].as_str().unwrap();
    (serde_json::from_str(text).unwrap(), is_err)
}

fn make_mid(entry: Address, name: &str, deref: bool, global_deref: Option<Address>) -> MidFunc {
    let mut mf = MidFunc {
        name: name.to_string(),
        entry_addr: entry,
        addr_bits: 64,
        big_endian: false,
        entry: BlockId(0),
        entry_mem: MemVer(0),
        mem_versions: 1,
        values: vec![ValueInfo::new(64, ValueOrigin::Param(0))],
        exprs: Vec::new(),
        effects: Vec::new(),
        origin_addrs: Vec::new(),
        slots: Vec::new(),
        load_guards: Vec::new(),
        high_vars: Vec::new(),
        blocks: BTreeMap::new(),
        params: vec![ValueId(0)],
        returns: Vec::new(),
        diagnostics: Vec::new(),
        sp_reg: None,
        fp_reg: None,
        extrapop: 8,
        stack_growth_positive: false,
        default_space: DEFAULT_RAM_SPACE,
        register_space: AddressSpaceId(1),
        unique_space: AddressSpaceId(2),
        const_space: AddressSpaceId(3),
    };
    let mut effects = Vec::new();
    if deref {
        mf.exprs.push(PureExpr::Value(ValueId(0)));
        mf.exprs.push(PureExpr::Const { bits: 64, value: 8 });
        mf.exprs.push(PureExpr::Binary {
            op: BinaryOp::Add,
            bits: 64,
            lhs: ExprId(0),
            rhs: ExprId(1),
        });
        mf.values
            .push(ValueInfo::new(32, ValueOrigin::Effect(EffectId(0))));
        mf.effects.push(EffectOp::Load {
            dst: ValueId(1),
            space: DEFAULT_RAM_SPACE,
            addr: ExprId(2),
            size: 4,
            mem: MemVer(0),
            volatile: false,
        });
        mf.origin_addrs.push(Some(entry));
        effects.push(EffectId(0));
    }
    if let Some(gaddr) = global_deref {
        let e = ExprId(mf.exprs.len() as u32);
        mf.exprs.push(PureExpr::GlobalAddr {
            bits: 64,
            addr: gaddr,
        });
        let dst = ValueId(mf.values.len() as u32);
        let eid = EffectId(mf.effects.len() as u32);
        mf.values.push(ValueInfo::new(32, ValueOrigin::Effect(eid)));
        mf.effects.push(EffectOp::Load {
            dst,
            space: DEFAULT_RAM_SPACE,
            addr: e,
            size: 4,
            mem: MemVer(0),
            volatile: false,
        });
        mf.origin_addrs.push(Some(entry));
        effects.push(eid);
    }
    let _prev = mf.blocks.insert(
        BlockId(0),
        MidBlock {
            id: BlockId(0),
            phis: Vec::new(),
            mem_phi: None,
            effects,
            term: Terminator::Return(Vec::new()),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, entry.offset, 16).unwrap(),
            is_internal: false,
        },
    );
    mf
}

#[test]
fn void_ptr_bypass_via_rename_and_type_id_and_bounds() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let g_addr = Address::new(DEFAULT_RAM_SPACE, 0x402000);
    let (fid_deref, fid_opaque, fid_unliftable) = {
        let mut tx = db.begin();
        tx.add_segment(
            Segment::initialized(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x401000, 0x1000).unwrap(),
                Perms::RX,
                ".text",
                Some(0),
                {
                    let mut code = vec![0x90u8; 0x1000];
                    // deref_fn at +0x00: mov eax, [rdi+8]; ret
                    code[0..4].copy_from_slice(&[0x8b, 0x47, 0x08, 0xc3]);
                    // opaque_fn at +0x20: xor eax, eax; ret
                    code[0x20..0x23].copy_from_slice(&[0x31, 0xc0, 0xc3]);
                    code
                },
                prov.clone(),
            )
            .unwrap(),
        )
        .unwrap();
        let f1 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x401000),
                "deref_fn",
                Some(16),
                None,
                prov.clone(),
            )
            .unwrap();
        let f2 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x401020),
                "opaque_fn",
                Some(16),
                None,
                prov.clone(),
            )
            .unwrap();
        let f3 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x409000), // unmapped -> unliftable
                "unmapped_fn",
                Some(4),
                None,
                prov.clone(),
            )
            .unwrap();
        let _s = tx
            .add_symbol("g_ptr", g_addr, 8, SymbolKind::Data, None, prov.clone())
            .unwrap();
        let _r = tx.commit().unwrap();
        (f1, f2, f3)
    };

    let sess = Arc::new(ProjectSession::new());
    let _r = sess.load_db(db, None).unwrap();
    sess.cache_mid_func(
        fid_deref,
        make_mid(
            Address::new(DEFAULT_RAM_SPACE, 0x401000),
            "deref_fn",
            true,
            Some(g_addr),
        ),
    )
    .unwrap();
    sess.cache_mid_func(
        fid_opaque,
        make_mid(
            Address::new(DEFAULT_RAM_SPACE, 0x401020),
            "opaque_fn",
            false,
            None,
        ),
    )
    .unwrap();
    let _keep = fid_unliftable;

    let mut srv = McpServer::with_session(Arc::clone(&sess));
    let rev0 = sess.revision().unwrap();

    // MAJOR #1: rename inside batch_mutate + set_prototype on new name must still reject!
    let (r1, e1) = call_tool(
        &mut srv,
        1,
        "batch_mutate",
        json!({
            "ops": [
                {"op": "set_symbol", "addr": "0x401000", "name": "renamed_tmp"},
                {"op": "set_prototype", "func": "renamed_tmp", "ret": "int", "params": ["void *"]}
            ]
        }),
    );
    assert!(e1, "rename bypass must be rejected, got {r1}");
    assert_eq!(sess.revision().unwrap(), rev0);
    assert!(
        sess.view()
            .unwrap()
            .symbols_by_name("renamed_tmp")
            .is_empty()
    );

    // MAJOR #2: attach existing FuncProto `type_id` (from opaque_fn) to deref_fn via set_type!
    let (op_res, op_err) = call_tool(
        &mut srv,
        2,
        "set_prototype",
        json!({
            "func": "opaque_fn",
            "ret": "int",
            "params": ["void *"]
        }),
    );
    assert!(!op_err, "opaque_fn void* should succeed: {op_res}");
    let proto_tid = op_res["summary"]["type_id"].as_u64().unwrap();
    let rev1 = sess.revision().unwrap();
    // Re-seed synthetic MidFunc at rev1 (previous commit pruned rev0 cache in offline mode).
    sess.cache_mid_func(
        fid_deref,
        make_mid(
            Address::new(DEFAULT_RAM_SPACE, 0x401000),
            "deref_fn",
            true,
            Some(g_addr),
        ),
    )
    .unwrap();

    let (r2, e2) = call_tool(
        &mut srv,
        3,
        "set_type",
        json!({
            "func": "deref_fn",
            "type": {"kind": "type_id", "id": proto_tid}
        }),
    );
    assert!(
        e2,
        "FuncProto type_id reuse bypass must be rejected, got {r2}"
    );
    assert_eq!(r2["code"], "synthetic_void_ptr_deref");
    assert_eq!(sess.revision().unwrap(), rev1);

    // Non-FuncProto type attached directly to a function without param_index/slot_index rejected.
    let (r2b, e2b) = call_tool(
        &mut srv,
        4,
        "set_type",
        json!({
            "func": "opaque_fn",
            "type": "int"
        }),
    );
    assert!(e2b, "non-FuncProto on function must be rejected, got {r2b}");
    assert_eq!(r2b["code"], "invalid_type_spec");

    // MAJOR #3: huge `param_index` and huge `slot_index` rejected without allocating.
    let (r3, e3) = call_tool(
        &mut srv,
        5,
        "set_type",
        json!({
            "func": "opaque_fn",
            "param_index": 100_000_000,
            "type": "int"
        }),
    );
    assert!(e3, "huge param_index must be rejected, got {r3}");
    assert_eq!(r3["code"], "invalid_argument");

    let (r3b, e3b) = call_tool(
        &mut srv,
        6,
        "set_type",
        json!({
            "func": "opaque_fn",
            "slot_index": 1_000_000,
            "type": "int"
        }),
    );
    assert!(e3b, "huge slot_index must be rejected, got {r3b}");
    assert_eq!(r3b["code"], "invalid_argument");

    // Global `void *` deref check on `g_ptr`.
    let (rg, eg) = call_tool(
        &mut srv,
        7,
        "set_type",
        json!({
            "symbol": "g_ptr",
            "type": "void *"
        }),
    );
    assert!(eg, "global void* deref must be rejected, got {rg}");
    assert_eq!(rg["code"], "synthetic_void_ptr_deref");
}

#[test]
fn non_regular_file_and_self_loop_spec_and_budget_cursor() {
    // MAJOR #5: `/dev/zero` rejected cleanly without OOM/hang (on Unix).
    if Path::new("/dev/zero").exists() {
        let sess = ProjectSession::new();
        let err = sess.load_binary_file(Path::new("/dev/zero"), &LoadOptions::default(), false);
        assert!(err.is_err(), "/dev/zero must be rejected");
        let mut srv = McpServer::new();
        let (r, is_err) = call_tool(&mut srv, 1, "load_binary", json!({"path": "/dev/zero"}));
        assert!(is_err, "MCP /dev/zero must be rejected, got {r}");
    }

    // MAJOR #4: self-looping SpecModel with `max_insns = u64::MAX` terminates promptly.
    let loop_model = SpecModel {
        name: "spin".to_string(),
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
        register_groups: vec![SpecRegisterGroup {
            offset: 0,
            size: 4,
            names: vec!["r0".to_string(), "pc".to_string()],
        }],
        context: None,
        tokens: vec![SpecToken {
            name: "t".to_string(),
            bits: 16,
            endian: None,
            fields: vec![SpecTokenField {
                name: "op".to_string(),
                low_bit: 0,
                high_bit: 15,
                signed: false,
                hex: true,
            }],
        }],
        attach_variables: Vec::new(),
        attach_values: Vec::new(),
        attach_names: Vec::new(),
        user_ops: Vec::new(),
        constructors: vec![SpecConstructor {
            table: None,
            display: "spin".to_string(),
            pattern: "op=0x0001".to_string(),
            actions: None,
            body: "r0 = r0 + 1; goto inst_start;".to_string(),
        }],
        extra_lines: Vec::new(),
    };
    let mut exp = BTreeMap::new();
    let _p = exp.insert("r0".to_string(), 100_000);
    let probe = SpecSynthProbe {
        language_id: None,
        external_oracle: None,
        frozen_base: None,
        oracle_tiers: None,
        vectors: vec![SpecProbeVector {
            name: "spin".to_string(),
            addr: 0x1000,
            bytes: vec![0x01, 0x00],
            expected_mnemonic: Some("spin".to_string()),
            expected_len: Some(2),
            initial_regs: BTreeMap::new(),
            expected_regs: exp,
            max_insns: u64::MAX,
        }],
    };
    let rep = SpecSynthAgent::validate_spec_model(&loop_model, &probe);
    assert!(rep.passed, "clamped spin should complete at 100k: {rep:#?}");

    // Fail-closed when ISA is loaded and function cannot be lifted.
    let sess = Arc::new(ProjectSession::new());
    let _isa = sess
        .load_isa_slaspec_str(
            "spin.slaspec",
            &loop_model.render(),
            CompileConfig {
                language_id: "spin:LE:32:test".to_string(),
                arch: Some(ArchId::Custom(0)),
                endian_override: Some(Endianness::Little),
                ..CompileConfig::default()
            },
        )
        .unwrap();
    let mut db = ProgramDb::new(ArchId::Custom(0), Endianness::Little);
    {
        let mut tx = db.begin();
        let _f = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x999900),
                "unmapped_fn",
                Some(4),
                None,
                Provenance::certain(ProvenanceKind::Loader, "test"),
            )
            .unwrap();
        let _r = tx.commit().unwrap();
    }
    // Load db without clearing ISA (re-attach ISA after load_db).
    let _r = sess.load_db(db, None).unwrap();
    let _isa2 = sess
        .load_isa_slaspec_str(
            "spin.slaspec",
            &loop_model.render(),
            CompileConfig {
                language_id: "spin:LE:32:test".to_string(),
                arch: Some(ArchId::Custom(0)),
                endian_override: Some(Endianness::Little),
                ..CompileConfig::default()
            },
        )
        .unwrap();
    let mut srv = McpServer::with_session(sess);
    let (rf, ef) = call_tool(
        &mut srv,
        1,
        "set_prototype",
        json!({"func": "unmapped_fn", "ret": "void", "params": ["void *"]}),
    );
    assert!(
        ef,
        "unliftable function with ISA loaded must fail closed: {rf}"
    );

    // MINOR #2: pagination `next_cursor` updated when `items` is trimmed under `max_bytes`.
    let page = json!({
        "items": (0..20).map(|i| json!({"name": format!("fn_{i:02}")})).collect::<Vec<_>>(),
        "total": 50,
        "next_cursor": "20",
        "truncated": true
    });
    let shrunk = truncate_json_value(page, 180);
    let ser = serde_json::to_string(&shrunk).unwrap();
    assert!(ser.len() <= 180);
    let kept = shrunk["items"].as_array().unwrap().len();
    assert!(kept < 20);
    assert_eq!(
        shrunk["next_cursor"].as_str(),
        Some(kept.to_string().as_str())
    );

    // MINOR #1: multi-chunk oversized line (> 2 * MAX_LINE_BYTES) handled cleanly without OOM.
    let mut srv2 = McpServer::new();
    let mut huge = vec![b'x'; MAX_LINE_BYTES + 1024 * 64];
    huge.push(b'\n');
    huge.extend_from_slice(br#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#);
    huge.push(b'\n');
    let mut out = Vec::new();
    srv2.serve_stdio(Cursor::new(huge), &mut out).unwrap();
    let lines: Vec<&str> = std::str::from_utf8(&out).unwrap().lines().collect();
    assert_eq!(lines.len(), 2);
}
