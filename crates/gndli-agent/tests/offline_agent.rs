//! Comprehensive offline integration tests for `gndli-agent`.
//!
//! Runs with zero external SLEIGH directories or binaries on disk.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::sync::Arc;

use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, Annotation, ArchId, BlockId,
    DEFAULT_RAM_SPACE, Endianness, FuncId, Perms, ProgramDb, Provenance, ProvenanceKind, Segment,
    SymbolKind,
};
use gndli_decomp::{SourceMap, SourceSpan, TrivialKind};
use gndli_ir::{
    BinaryOp, EffectId, EffectOp, ExprId, MemVer, MidBlock, MidFunc, PureExpr, SlotId, SlotInfo,
    Terminator, ValueId, ValueInfo, ValueOrigin,
};
use gndli_query::{Finding, FindingFidelity, Severity};
use gndli_sleigh::{
    CompileConfig, SpecConstructor, SpecModel, SpecRegisterGroup, SpecSpace, SpecToken,
    SpecTokenField,
};
use serde_json::{Value, json};

use gndli_agent::{
    AgentWorkspace, LoaderAgent, MAX_LINE_BYTES, McpServer, ProjectSession, ResponseBudget,
    SourceOverlay, SpecProbeVector, SpecSynthAgent, SpecSynthProbe, WavefrontConfig, WavefrontItem,
    WavefrontScheduler, decode_base64, decode_hex, encode_base64, encode_hex, paginate,
    parse_address, tool_definitions, truncate_json_value,
};

fn parse_tool_payload(resp_str: &str) -> (Value, bool) {
    let v: Value = serde_json::from_str(resp_str).expect("valid JSON-RPC response");
    assert_eq!(v["jsonrpc"], "2.0");
    let res = &v["result"];
    let is_err = res["isError"].as_bool().unwrap_or(false);
    let text = res["content"][0]["text"]
        .as_str()
        .expect("MCP content[0].text string");
    let inner: Value = serde_json::from_str(text).expect("tool payload JSON");
    (inner, is_err)
}

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool, String) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": args
        }
    });
    let raw = srv
        .handle_request_str(&req.to_string())
        .expect("request with id must yield response");
    let (inner, is_err) = parse_tool_payload(&raw);
    (inner, is_err, raw)
}

fn make_toy_spec_model() -> SpecModel {
    SpecModel {
        name: "toy8".to_string(),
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
            names: vec!["r0".to_string(), "r1".to_string(), "pc".to_string()],
        }],
        context: None,
        tokens: vec![SpecToken {
            name: "instr".to_string(),
            bits: 16,
            endian: None,
            fields: vec![
                SpecTokenField {
                    name: "op".to_string(),
                    low_bit: 0,
                    high_bit: 7,
                    signed: false,
                    hex: true,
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
        attach_variables: Vec::new(),
        attach_values: Vec::new(),
        attach_names: Vec::new(),
        user_ops: Vec::new(),
        constructors: vec![
            SpecConstructor {
                table: None,
                display: "nop".to_string(),
                pattern: "op=0x00".to_string(),
                actions: None,
                body: String::new(),
            },
            SpecConstructor {
                table: None,
                display: "movi r0, imm".to_string(),
                pattern: "op=0x01 & imm".to_string(),
                actions: None,
                body: "r0 = imm;".to_string(),
            },
            SpecConstructor {
                table: None,
                display: "addi r0, imm".to_string(),
                pattern: "op=0x02 & imm".to_string(),
                actions: None,
                body: "r0 = r0 + imm;".to_string(),
            },
            SpecConstructor {
                table: None,
                display: "add r1, r0".to_string(),
                pattern: "op=0x03".to_string(),
                actions: None,
                body: "r1 = r1 + r0;".to_string(),
            },
        ],
        extra_lines: Vec::new(),
    }
}

fn make_mid_func_with_deref(
    entry: Address,
    name: &str,
    deref_offset: Option<i64>,
    via_slot: bool,
) -> MidFunc {
    let mut mf = MidFunc {
        name: name.to_string(),
        entry_addr: entry,
        addr_bits: 64,
        big_endian: false,
        entry: BlockId(0),
        entry_mem: MemVer(0),
        mem_versions: 1,
        values: Vec::new(),
        exprs: Vec::new(),
        effects: Vec::new(),
        origin_addrs: Vec::new(),
        slots: Vec::new(),
        load_guards: Vec::new(),
        high_vars: Vec::new(),
        blocks: BTreeMap::new(),
        params: Vec::new(),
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
    let mut p0 = ValueInfo::new(64, ValueOrigin::Param(0));
    p0.name_hint = Some("param_0".to_string());
    mf.values.push(p0);
    let v0 = ValueId(0);
    mf.params.push(v0);

    let mut effects = Vec::new();
    let base_val = if via_slot {
        let slot = SlotInfo {
            id: SlotId(0),
            stack_offset: -8,
            size: 8,
            escaped: false,
            ty: gndli_ir::InferredType::Unknown(64),
            type_lock: gndli_ir::TypeLock::Soft,
            name_hint: Some("local_ptr".to_string()),
            high_var: None,
        };
        mf.slots.push(slot);
        let e_p0 = ExprId(mf.exprs.len() as u32);
        mf.exprs.push(PureExpr::Value(v0));
        let eff_st = EffectId(mf.effects.len() as u32);
        mf.effects.push(EffectOp::StoreSlot {
            slot: SlotId(0),
            offset: 0,
            size: 8,
            val: e_p0,
        });
        mf.origin_addrs.push(Some(entry));
        effects.push(eff_st);

        let v1 = ValueId(mf.values.len() as u32);
        mf.values
            .push(ValueInfo::new(64, ValueOrigin::Effect(EffectId(1))));
        let eff_ld = EffectId(mf.effects.len() as u32);
        mf.effects.push(EffectOp::LoadSlot {
            dst: v1,
            slot: SlotId(0),
            offset: 0,
            size: 8,
        });
        mf.origin_addrs.push(Some(entry));
        effects.push(eff_ld);
        v1
    } else {
        v0
    };

    if let Some(off) = deref_offset {
        let e_base = ExprId(mf.exprs.len() as u32);
        mf.exprs.push(PureExpr::Value(base_val));
        let addr_expr = if off == 0 {
            e_base
        } else {
            let e_off = ExprId(mf.exprs.len() as u32);
            mf.exprs.push(PureExpr::Const {
                bits: 64,
                value: off as u64 as u128,
            });
            let e_add = ExprId(mf.exprs.len() as u32);
            mf.exprs.push(PureExpr::Binary {
                op: BinaryOp::Add,
                bits: 64,
                lhs: e_base,
                rhs: e_off,
            });
            e_add
        };
        let dst = ValueId(mf.values.len() as u32);
        let eff_id = EffectId(mf.effects.len() as u32);
        mf.values
            .push(ValueInfo::new(32, ValueOrigin::Effect(eff_id)));
        mf.effects.push(EffectOp::Load {
            dst,
            space: DEFAULT_RAM_SPACE,
            addr: addr_expr,
            size: 4,
            mem: MemVer(0),
            volatile: false,
        });
        mf.origin_addrs
            .push(Some(Address::new(DEFAULT_RAM_SPACE, entry.offset + 4)));
        effects.push(eff_id);
        let e_ret = ExprId(mf.exprs.len() as u32);
        mf.exprs.push(PureExpr::Value(dst));
        mf.returns.push(dst);
        let blk = MidBlock {
            id: BlockId(0),
            phis: Vec::new(),
            mem_phi: None,
            effects,
            term: Terminator::Return(vec![e_ret]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, entry.offset, 16).unwrap(),
            is_internal: false,
        };
        let _prev = mf.blocks.insert(BlockId(0), blk);
    } else {
        // Opaque handle: simply return it untouched (zero derefs).
        let e_ret = ExprId(mf.exprs.len() as u32);
        mf.exprs.push(PureExpr::Value(base_val));
        let blk = MidBlock {
            id: BlockId(0),
            phis: Vec::new(),
            mem_phi: None,
            effects,
            term: Terminator::Return(vec![e_ret]),
            origin_range: AddrRange::from_len(DEFAULT_RAM_SPACE, entry.offset, 8).unwrap(),
            is_internal: false,
        };
        let _prev = mf.blocks.insert(BlockId(0), blk);
    }
    mf
}

fn make_session_with_functions() -> (Arc<ProjectSession>, FuncId, FuncId, FuncId) {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let prov = Provenance::certain(ProvenanceKind::Loader, "test");
    let (fid_deref, fid_slot, fid_opaque) = {
        let mut tx = db.begin();
        let seg = Segment::initialized(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x401000, 0x1000).unwrap(),
            Perms::RX,
            ".text",
            Some(0),
            vec![0x90u8; 0x1000],
            prov.clone(),
        )
        .unwrap();
        tx.add_segment(seg).unwrap();
        let ro = Segment::initialized(
            AddrRange::from_len(DEFAULT_RAM_SPACE, 0x402000, 0x100).unwrap(),
            Perms::READ,
            ".rodata",
            Some(0x1000),
            {
                let mut b = vec![0u8; 0x100];
                b[..12].copy_from_slice(b"hello_world\0");
                b[0x20..0x2c].copy_from_slice(b"gondeli_str\0");
                b
            },
            prov.clone(),
        )
        .unwrap();
        tx.add_segment(ro).unwrap();

        let f1 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x401000),
                "read_field",
                Some(16),
                None,
                prov.clone(),
            )
            .unwrap();
        let f2 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x401020),
                "read_via_slot",
                Some(16),
                None,
                prov.clone(),
            )
            .unwrap();
        let f3 = tx
            .add_function(
                Address::new(DEFAULT_RAM_SPACE, 0x401040),
                "opaque_id",
                Some(8),
                None,
                prov.clone(),
            )
            .unwrap();
        let _s1 = tx
            .add_symbol(
                "read_field",
                Address::new(DEFAULT_RAM_SPACE, 0x401000),
                16,
                SymbolKind::Function,
                None,
                prov.clone(),
            )
            .unwrap();
        let _rev = tx.commit().unwrap();
        (f1, f2, f3)
    };

    let sess = Arc::new(ProjectSession::new());
    let _rev = sess.load_db(db, None).unwrap();
    sess.cache_mid_func(
        fid_deref,
        make_mid_func_with_deref(
            Address::new(DEFAULT_RAM_SPACE, 0x401000),
            "read_field",
            Some(8),
            false,
        ),
    )
    .unwrap();
    sess.cache_mid_func(
        fid_slot,
        make_mid_func_with_deref(
            Address::new(DEFAULT_RAM_SPACE, 0x401020),
            "read_via_slot",
            Some(4),
            true,
        ),
    )
    .unwrap();
    sess.cache_mid_func(
        fid_opaque,
        make_mid_func_with_deref(
            Address::new(DEFAULT_RAM_SPACE, 0x401040),
            "opaque_id",
            None,
            true,
        ),
    )
    .unwrap();
    (sess, fid_deref, fid_slot, fid_opaque)
}

#[test]
fn mcp_protocol_and_no_c_write_tool() {
    let mut srv = McpServer::new();

    // initialize
    let init_raw = srv
        .handle_request_str(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
        .unwrap();
    let init: Value = serde_json::from_str(&init_raw).unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "gndli-agent");

    // notification returns None
    assert!(
        srv.handle_request_str(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}"#
        )
        .is_none()
    );

    // ping
    let ping_raw = srv
        .handle_request_str(r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#)
        .unwrap();
    let ping: Value = serde_json::from_str(&ping_raw).unwrap();
    assert_eq!(ping["result"], json!({}));

    // tools/list and anti-gaming check (zero file-write C export tools)
    let list_raw = srv
        .handle_request_str(r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#)
        .unwrap();
    let list: Value = serde_json::from_str(&list_raw).unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 31);
    assert_eq!(tool_definitions().as_array().unwrap().len(), 31);
    let mut names = BTreeSet::new();
    for t in tools {
        let n = t["name"].as_str().unwrap();
        assert!(names.insert(n.to_string()), "duplicate tool {n}");
        let lower = n.to_ascii_lowercase();
        assert!(!lower.contains("write_c"), "forbidden tool {n}");
        assert!(!lower.contains("write_rs"), "forbidden tool {n}");
        assert!(!lower.contains("write_file"), "forbidden tool {n}");
        assert!(!lower.contains("save_c"), "forbidden tool {n}");
        assert!(!lower.contains("save_rs"), "forbidden tool {n}");
        assert!(!lower.contains("patch_c"), "forbidden tool {n}");
        if n == "export_c" || n == "export_rs" {
            let props = t["inputSchema"]["properties"].as_object().unwrap();
            assert!(!props.contains_key("path"));
            assert!(!props.contains_key("out"));
            assert!(!props.contains_key("output"));
        }
    }

    // resources/list & read
    let rl_raw = srv
        .handle_request_str(r#"{"jsonrpc":"2.0","id":4,"method":"resources/list"}"#)
        .unwrap();
    let rl: Value = serde_json::from_str(&rl_raw).unwrap();
    assert_eq!(rl["result"]["resources"].as_array().unwrap().len(), 3);

    let rr_raw = srv
        .handle_request_str(
            r#"{"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"gondeli://project/info"}}"#,
        )
        .unwrap();
    let rr: Value = serde_json::from_str(&rr_raw).unwrap();
    assert!(rr["result"]["contents"][0]["text"].is_string());

    // Error codes: -32700, -32600, -32601, -32602
    let parse_err: Value =
        serde_json::from_str(&srv.handle_request_str("{not valid json").unwrap()).unwrap();
    assert_eq!(parse_err["error"]["code"], -32700);

    let bad_req: Value = serde_json::from_str(
        &srv.handle_request_str(r#"{"jsonrpc":"1.0","id":6,"method":"ping"}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(bad_req["error"]["code"], -32600);

    let unk_method: Value = serde_json::from_str(
        &srv.handle_request_str(r#"{"jsonrpc":"2.0","id":7,"method":"nope"}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(unk_method["error"]["code"], -32601);

    let bad_params: Value = serde_json::from_str(
        &srv.handle_request_str(r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{}}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(bad_params["error"]["code"], -32602);
}

#[test]
fn serve_stdio_and_oversized_line_rejected() {
    let mut srv = McpServer::new();
    let input = concat!(
        r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        "\n",
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        "\n"
    );
    let mut out = Vec::new();
    srv.serve_stdio(Cursor::new(input.as_bytes()), &mut out)
        .unwrap();
    let lines: Vec<&str> = std::str::from_utf8(&out).unwrap().lines().collect();
    assert_eq!(lines.len(), 2);

    // Oversized line (> 8 MiB) rejected cleanly without OOM or aborting subsequent request.
    let mut huge = vec![b' '; MAX_LINE_BYTES + 16];
    huge.push(b'\n');
    huge.extend_from_slice(br#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#);
    huge.push(b'\n');
    let mut out2 = Vec::new();
    srv.serve_stdio(Cursor::new(huge), &mut out2).unwrap();
    let lines2: Vec<&str> = std::str::from_utf8(&out2).unwrap().lines().collect();
    assert_eq!(lines2.len(), 2);
    let e0: Value = serde_json::from_str(lines2[0]).unwrap();
    assert_eq!(e0["error"]["code"], -32600);
    let r1: Value = serde_json::from_str(lines2[1]).unwrap();
    assert_eq!(r1["id"], 9);
}

#[test]
fn budget_truncation_and_pagination_determinism() {
    let big = json!({
        "items": (0..500).map(|i| json!({"name": format!("symbol_{i:04}"), "addr": format!("0x{:x}", 0x1000 + i * 8)})).collect::<Vec<_>>(),
        "code": "int x = 1;\n".repeat(400),
        "total": 500,
        "truncated": false
    });
    for cap in [1usize, 2, 17, 18, 64, 128, 256, 512, 1024, 4096] {
        let shrunk = truncate_json_value(big.clone(), cap);
        let ser = serde_json::to_string(&shrunk).unwrap();
        assert!(
            ser.len() <= cap,
            "cap={cap} exceeded: got {} bytes ({ser})",
            ser.len()
        );
        if cap >= 18 {
            assert_eq!(shrunk["truncated"], Value::Bool(true));
        }
    }

    let rb = ResponseBudget::default();
    assert_eq!(rb.resolve(None), 16_384);
    assert_eq!(rb.resolve(Some(1_000_000)), 262_144);
    assert_eq!(rb.resolve(Some(0)), 1);

    let data: Vec<u32> = (0..10).collect();
    let p1 = paginate(&data, None, Some(4), 10, 50).unwrap();
    assert_eq!(p1.items, vec![0, 1, 2, 3]);
    assert_eq!(p1.total, 10);
    assert_eq!(p1.next_cursor.as_deref(), Some("4"));
    assert!(p1.truncated);

    let p2 = paginate(&data, p1.next_cursor.as_deref(), Some(4), 10, 50).unwrap();
    assert_eq!(p2.items, vec![4, 5, 6, 7]);
    assert_eq!(p2.next_cursor.as_deref(), Some("8"));
    assert!(p2.truncated);

    let p3 = paginate(&data, p2.next_cursor.as_deref(), Some(4), 10, 50).unwrap();
    assert_eq!(p3.items, vec![8, 9]);
    assert_eq!(p3.next_cursor, None);
    assert!(!p3.truncated);

    assert!(paginate(&data, Some("bad"), Some(4), 10, 50).is_err());

    // MCP end-to-end envelope budget check.
    let (sess, _, _, _) = make_session_with_functions();
    let mut srv = McpServer::with_session(sess);
    for cap in [256usize, 512, 1024] {
        let (_, is_err, raw) = call_tool(&mut srv, 1, "list_functions", json!({"max_bytes": cap}));
        assert!(!is_err);
        assert!(
            raw.len() <= cap,
            "MCP envelope exceeded cap={cap}: got {}",
            raw.len()
        );
    }
}

#[test]
fn batch_mutate_rollback_and_void_ptr_deref_rejection() {
    let (sess, _, _, _) = make_session_with_functions();
    let mut srv = McpServer::with_session(Arc::clone(&sess));

    let rev0 = sess.revision().unwrap();

    // 1. Atomic rollback: op #1 valid set_symbol, op #2 invalid address -> revision unchanged & op #1 not applied!
    let (res, is_err, _) = call_tool(
        &mut srv,
        10,
        "batch_mutate",
        json!({
            "ops": [
                {"op": "set_symbol", "addr": "0x401000", "name": "should_rollback"},
                {"op": "set_comment", "addr": "not_an_addr", "text": "boom"}
            ]
        }),
    );
    assert!(is_err);
    assert_eq!(res["code"], "batch_rollback");
    assert_eq!(sess.revision().unwrap(), rev0);
    assert!(
        sess.view()
            .unwrap()
            .symbols_by_name("should_rollback")
            .is_empty()
    );

    // 2. Reject `void *` on `read_field` param 0 (dereferenced at offset +8).
    let (res_v1, is_err_v1, _) = call_tool(
        &mut srv,
        11,
        "set_prototype",
        json!({
            "func": "read_field",
            "ret": "int",
            "params": [{"name": "ctx", "type": "void *"}]
        }),
    );
    assert!(is_err_v1, "expected void* deref rejection, got {res_v1}");
    assert_eq!(res_v1["code"], "synthetic_void_ptr_deref");
    assert_eq!(sess.revision().unwrap(), rev0);

    // 3. Reject `void *` via `set_type` on `param_index` and via `slot_index` on `read_via_slot`.
    let (res_v2, is_err_v2, _) = call_tool(
        &mut srv,
        12,
        "set_type",
        json!({
            "func": "read_via_slot",
            "param_index": 0,
            "type": "void *"
        }),
    );
    assert!(
        is_err_v2,
        "expected void* deref rejection via slot, got {res_v2}"
    );
    assert_eq!(res_v2["code"], "synthetic_void_ptr_deref");

    let (res_v3, is_err_v3, _) = call_tool(
        &mut srv,
        13,
        "set_type",
        json!({
            "func": "read_via_slot",
            "slot_index": 0,
            "type": "const void *"
        }),
    );
    assert!(
        is_err_v3,
        "expected void* slot deref rejection, got {res_v3}"
    );
    assert_eq!(res_v3["code"], "synthetic_void_ptr_deref");

    // 4. Reject `void *` hidden behind a `typedef` inside `batch_mutate` — and roll back op #0!
    let (res_v4, is_err_v4, _) = call_tool(
        &mut srv,
        14,
        "batch_mutate",
        json!({
            "ops": [
                {"op": "set_comment", "addr": "0x401000", "text": "must_not_persist"},
                {"op": "set_type", "type": {"kind": "typedef", "name": "sneaky_ptr", "target": "void *"}},
                {"op": "set_prototype", "func": "read_field", "ret": "int", "params": ["sneaky_ptr"]}
            ]
        }),
    );
    assert!(is_err_v4, "expected typedef void* rejection, got {res_v4}");
    assert_eq!(sess.revision().unwrap(), rev0);
    assert!(
        sess.view()
            .unwrap()
            .annotation(Address::new(DEFAULT_RAM_SPACE, 0x401000), "comment")
            .is_none()
    );

    // 5. Allow `void *` on genuinely opaque handle (`opaque_id` has zero derefs).
    let (res_ok, is_err_ok, _) = call_tool(
        &mut srv,
        15,
        "set_prototype",
        json!({
            "func": "opaque_id",
            "ret": "void *",
            "params": [{"name": "handle", "type": "void *"}]
        }),
    );
    assert!(!is_err_ok, "opaque handle should be allowed, got {res_ok}");
    assert_eq!(res_ok["revision"], rev0.seq + 1);

    // 6. Define a concrete struct + self-referential pointer and attach to `read_field`.
    let (res_s, is_err_s, _) = call_tool(
        &mut srv,
        16,
        "batch_mutate",
        json!({
            "ops": [
                {
                    "op": "set_type",
                    "type": {
                        "kind": "struct",
                        "name": "Node",
                        "fields": [
                            {"name": "next", "offset": 0, "type": "struct Node *"},
                            {"name": "val", "offset": 8, "type": "int"}
                        ]
                    }
                },
                {
                    "op": "set_prototype",
                    "func": "read_field",
                    "ret": "int",
                    "params": [{"name": "n", "type": "struct Node *"}]
                }
            ]
        }),
    );
    assert!(!is_err_s, "concrete struct should succeed, got {res_s}");
    assert_eq!(res_s["applied"], 2);
}

#[test]
fn loader_agent_cortex_m_ranking() {
    // Minimal synthetic Cortex-M vector table at flash 0x0800_0000:
    // SP = 0x2002_0000 (SRAM), Reset_Handler = 0x0800_0101 (Thumb bit set).
    let mut fw = vec![0u8; 512];
    let vectors: [u32; 8] = [
        0x2002_0000,
        0x0800_0101,
        0x0800_0121,
        0x0800_0121,
        0x0800_0121,
        0x0800_0121,
        0x0800_0121,
        0,
    ];
    for (i, w) in vectors.iter().enumerate() {
        fw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let cands = LoaderAgent::analyze_load_candidates(&fw);
    assert!(!cands.is_empty(), "expected Cortex-M raw hints");
    let top = &cands[0];
    assert!(
        matches!(top.recipe.options.arch, Some(ArchId::Thumb | ArchId::Arm)),
        "expected Thumb/Arm top candidate, got {:?}",
        top.recipe.options.arch
    );
    assert!(top.confidence_bps < 10_000);
    assert_eq!(top.recipe.options.base_addr, Some(0x0800_0000));
    assert_eq!(top.recipe.options.entry_points, vec![0x0800_0100]);
}

#[test]
fn spec_synth_agent_six_rungs_pass_and_fail() {
    let model = make_toy_spec_model();
    let mut init_regs = BTreeMap::new();
    let _p = init_regs.insert("r0".to_string(), 10);
    let _p2 = init_regs.insert("r1".to_string(), 5);
    let mut exp_add = BTreeMap::new();
    let _e1 = exp_add.insert("r0".to_string(), 17);
    let _e2 = exp_add.insert("r1".to_string(), 5);

    let probe = SpecSynthProbe {
        language_id: Some("toy8:LE:32:test".to_string()),
        external_oracle: None,
        frozen_base: None,
        oracle_tiers: None,
        vectors: vec![
            SpecProbeVector {
                name: "nop".to_string(),
                addr: 0x1000,
                bytes: vec![0x00, 0x00],
                expected_mnemonic: Some("nop".to_string()),
                expected_len: Some(2),
                initial_regs: BTreeMap::new(),
                expected_regs: BTreeMap::new(),
                max_insns: 1,
            },
            SpecProbeVector {
                name: "addi".to_string(),
                addr: 0x1002,
                bytes: vec![0x02, 0x07],
                expected_mnemonic: Some("addi".to_string()),
                expected_len: Some(2),
                initial_regs: init_regs.clone(),
                expected_regs: exp_add,
                max_insns: 1,
            },
        ],
    };
    let ok_rep = SpecSynthAgent::validate_spec_model(&model, &probe);
    assert!(ok_rep.passed, "expected 6-rung pass, got {ok_rep:#?}");
    assert_eq!(ok_rep.rungs.len(), 6);
    assert!(ok_rep.spec_digest_hex.is_some());
    assert!(!ok_rep.independent_oracle_verified);

    // Deliberate Rung 4 failure (wrong expected mnemonic).
    let mut bad_mnem = probe.clone();
    bad_mnem.vectors[0].expected_mnemonic = Some("halt".to_string());
    let r4 = SpecSynthAgent::validate_spec_model(&model, &bad_mnem);
    assert!(!r4.passed);
    assert_eq!(r4.failed_rung, Some(4));

    // Deliberate Rung 6 failure (wrong expected register value).
    let mut bad_sem = probe.clone();
    let _prev = bad_sem.vectors[1]
        .expected_regs
        .insert("r0".to_string(), 999);
    let r6 = SpecSynthAgent::validate_spec_model(&model, &bad_sem);
    assert!(!r6.passed);
    assert_eq!(r6.failed_rung, Some(6));

    // Deliberate Rung 3 failure (duplicate constructor pattern).
    let mut dup_model = model.clone();
    dup_model.constructors.push(model.constructors[0].clone());
    let r3 = SpecSynthAgent::validate_spec_model(&dup_model, &probe);
    assert!(!r3.passed);
    assert_eq!(r3.failed_rung, Some(3));

    // Deliberate Rung 2 failure (syntax error in body).
    let mut bad_syntax = model.clone();
    bad_syntax.constructors[0].body = "r0 = ;;;".to_string();
    let r2 = SpecSynthAgent::validate_spec_model(&bad_syntax, &probe);
    assert!(!r2.passed);
    assert_eq!(r2.failed_rung, Some(2));

    // Deliberate Rung 1 failure (`@include` directive blocked).
    let mut inc_model = model.clone();
    inc_model
        .extra_lines
        .push("@include \"/etc/passwd\"".to_string());
    let r1 = SpecSynthAgent::validate_spec_model(&inc_model, &probe);
    assert!(!r1.passed);
    assert_eq!(r1.failed_rung, Some(1));
}

#[test]
fn wavefront_scc_bottom_up_and_raii_claim_guard() {
    let a = Address::new(DEFAULT_RAM_SPACE, 0x1000); // root calls b
    let b = Address::new(DEFAULT_RAM_SPACE, 0x2000); // calls c & d (SCC)
    let c = Address::new(DEFAULT_RAM_SPACE, 0x3000); // mutual rec with d
    let d = Address::new(DEFAULT_RAM_SPACE, 0x4000); // mutual rec with c
    let e = Address::new(DEFAULT_RAM_SPACE, 0x5000); // trivial nop

    let items = vec![
        WavefrontItem {
            func_id: FuncId(1),
            entry: a,
            name: "root".to_string(),
            estimated_bytes: 100,
            trivial_kind: Some(TrivialKind::Normal),
            scc_index: 0,
        },
        WavefrontItem {
            func_id: FuncId(2),
            entry: b,
            name: "mid".to_string(),
            estimated_bytes: 100,
            trivial_kind: None,
            scc_index: 0,
        },
        WavefrontItem {
            func_id: FuncId(3),
            entry: c,
            name: "leaf_c".to_string(),
            estimated_bytes: 100,
            trivial_kind: None,
            scc_index: 0,
        },
        WavefrontItem {
            func_id: FuncId(4),
            entry: d,
            name: "leaf_d".to_string(),
            estimated_bytes: 100,
            trivial_kind: None,
            scc_index: 0,
        },
        WavefrontItem {
            func_id: FuncId(5),
            entry: e,
            name: "stub_nop".to_string(),
            estimated_bytes: 64,
            trivial_kind: Some(TrivialKind::Nop),
            scc_index: 0,
        },
    ];
    let mut cg = BTreeMap::new();
    let _p1 = cg.insert(a, BTreeSet::from([b]));
    let _p2 = cg.insert(b, BTreeSet::from([c, e]));
    let _p3 = cg.insert(c, BTreeSet::from([d]));
    let _p4 = cg.insert(d, BTreeSet::from([c]));
    let _p5 = cg.insert(e, BTreeSet::new());

    let sched = WavefrontScheduler::from_call_graph(items, &cg, WavefrontConfig::default());
    assert_eq!(sched.trivial_items().unwrap().len(), 1);
    assert_eq!(sched.stats().unwrap(), (4, 0, 1, 1));

    // First batch must be the leaf SCC {c, d} (NOT b or a).
    let g1 = sched.claim_next().unwrap().expect("leaf SCC batch");
    let first_addrs: BTreeSet<Address> = g1.batch().items.iter().map(|i| i.entry).collect();
    assert_eq!(first_addrs, BTreeSet::from([c, d]));
    assert_eq!(g1.batch().trivial_skipped, 1);

    // While {c, d} is still leased, `b` and `a` are NOT ready.
    assert!(sched.claim_next().unwrap().is_none());

    // Dropping `g1` without completing MUST auto-release {c, d} back to pending!
    drop(g1);
    assert_eq!(sched.stats().unwrap(), (4, 0, 1, 1));

    // Re-claim and complete {c, d}.
    let g1b = sched.claim_next().unwrap().expect("re-claimed leaf SCC");
    assert_eq!(g1b.complete().unwrap(), 2);

    // Next must be `b`.
    let g2 = sched.claim_next().unwrap().expect("mid batch");
    assert_eq!(g2.batch().items.len(), 1);
    assert_eq!(g2.batch().items[0].entry, b);
    assert_eq!(g2.complete().unwrap(), 1);

    // Finally `a`.
    let g3 = sched.claim_next().unwrap().expect("root batch");
    assert_eq!(g3.batch().items[0].entry, a);
    assert_eq!(g3.complete().unwrap(), 1);

    assert!(sched.claim_next().unwrap().is_none());
    assert_eq!(sched.stats().unwrap(), (0, 0, 5, 1));
}

#[test]
fn source_overlay_roundtrip_enrichment() {
    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let a1 = Address::new(DEFAULT_RAM_SPACE, 0x401000);
    let a2 = Address::new(DEFAULT_RAM_SPACE, 0x401004);
    {
        let mut tx = db.begin();
        tx.put_annotation(Annotation {
            addr: a2,
            key: "comment".to_string(),
            text: "dangerous sink".to_string(),
            provenance: Provenance::certain(ProvenanceKind::Agent, "test"),
        })
        .unwrap();
        let _r = tx.commit().unwrap();
    }
    let view = db.view();
    let code = "int f(int x) {\n    return x + 1;\n}\n";
    let smap = SourceMap {
        spans: vec![
            SourceSpan {
                line: 1,
                col_start: 1,
                col_end: 14,
                byte_start: 0,
                byte_end: 13,
                addr: a1,
            },
            SourceSpan {
                line: 2,
                col_start: 5,
                col_end: 18,
                byte_start: 19,
                byte_end: 32,
                addr: a2,
            },
        ],
    };
    let mut hits = BTreeMap::new();
    let _p = hits.insert(a2, 42);
    let finding = Finding {
        id: "CWE-134-deadbeef".to_string(),
        rule_id: "CWE-134".to_string(),
        cwe: Some("CWE-134".to_string()),
        title: "Format string".to_string(),
        severity: Severity::High,
        fidelity: FindingFidelity::F1,
        func_addr: a1,
        site_addr: a2,
        message: "non-const format".to_string(),
        evidence: vec!["arg0".to_string()],
    };
    let overlay = SourceOverlay::build(a1, "f", code, &smap, &view, &hits, &[finding]);
    assert_eq!(overlay.addrs_for_line(2), &[a2]);
    assert_eq!(overlay.lines_for_addr(a2), &[2]);
    let l2 = overlay.line_info(2).unwrap();
    assert_eq!(l2.ttd_hits, 42);
    assert_eq!(l2.findings.len(), 1);
    assert_eq!(l2.comments.len(), 1);
    assert_eq!(l2.comments[0].text, "dangerous sink");
}

#[test]
fn emu_snapshot_ttd_and_workspace_offline() {
    let model = make_toy_spec_model();
    let src = model.render();
    let mut ws = AgentWorkspace::new();
    assert_eq!(ws.list_sessions(), vec!["default"]);
    let s2 = ws.create_session("alt").unwrap();
    ws.set_active("alt").unwrap();
    assert_eq!(ws.active_id(), "alt");
    assert!(ws.remove_session("alt").is_err());

    let _isa = s2
        .load_isa_slaspec_str(
            "toy8.slaspec",
            &src,
            CompileConfig {
                language_id: "toy8:LE:32:test".to_string(),
                arch: Some(ArchId::Custom(0)),
                endian_override: Some(Endianness::Little),
                ..CompileConfig::default()
            },
        )
        .unwrap();

    let mut srv = McpServer::with_workspace(ws);
    // Program: movi r0, 3; addi r0, 4; add r1, r0; nop
    let (r1, e1, _) = call_tool(
        &mut srv,
        1,
        "emu_run",
        json!({
            "hex": "0103 0204 0300 0000",
            "base": "0x1000",
            "max_insns": 2,
            "record_ttd": true
        }),
    );
    assert!(!e1, "emu_run failed: {r1}");
    assert_eq!(r1["icount"], 2);
    assert_eq!(r1["regs"]["r0"], "0x7");

    let (_, es1, _) = call_tool(
        &mut srv,
        2,
        "emu_snapshot",
        json!({"action": "create", "name": "cp2"}),
    );
    assert!(!es1);

    let (r2, e2, _) = call_tool(
        &mut srv,
        3,
        "emu_run",
        json!({"max_insns": 1, "record_ttd": true}),
    );
    assert!(!e2, "emu_run cont failed: {r2}");
    assert_eq!(r2["icount"], 3);
    assert_eq!(r2["regs"]["r1"], "0x7");

    let (t1, et1, _) = call_tool(
        &mut srv,
        4,
        "ttd_seek",
        json!({"action": "reverse_step", "count": 2}),
    );
    assert!(!et1, "ttd_seek failed: {t1}");
    assert_eq!(t1["icount"], 1);

    let (rs, ers, _) = call_tool(
        &mut srv,
        5,
        "emu_snapshot",
        json!({"action": "restore", "name": "cp2"}),
    );
    assert!(!ers);
    assert_eq!(rs["icount"], 2);

    // Codec roundtrip sanity.
    assert_eq!(
        parse_address("0xdead_beef".replace('_', "").as_str()).unwrap(),
        0xdeadbeef
    );
    assert_eq!(parse_address("s0:0x10").unwrap(), 0x10);
    assert_eq!(
        decode_hex(&encode_hex(b"\xde\xad\xbe\xef")).unwrap(),
        b"\xde\xad\xbe\xef"
    );
    assert_eq!(
        decode_base64(&encode_base64(b"gondeli")).unwrap(),
        b"gondeli"
    );
    assert_eq!(
        gndli_agent::parse_qualified_address("s2:0x20", DEFAULT_RAM_SPACE).unwrap(),
        Address::new(AddressSpaceId(2), 0x20)
    );
}
