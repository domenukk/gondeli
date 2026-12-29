//! Integration tests for `gndli-agent` Wave-1 features:
//! - Monotonic `--no-decompile` policy & `ToolGroup::Decomp` split
//! - Mid-IR / P-Code formatting (`Raw`, `Opt`, `Pcode`) under `--no-decompile`
//! - Autonomous `RehostAgent` MMIO discovery, polling-loop refinement, honest fidelity,
//!   JSON/TOML profile roundtrip, and fresh-machine replay reaching `"BOOT_OK"`
//! - `StewardBarrier` & fixup queue (decode problem -> rebase -> clean lift/decode,
//!   selective cache invalidation, checkpoint rollback on rejection, MCP `agents` actions)
//! - MCP `diff` `BSim` cascade + `migrate` action (`dry_run` & apply)
//! - Snapshot-seeded concolic symbolic execution (`symbex_from_snapshot` & MCP `query`)

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_agent::{
    AgentWorkspace, AnalysisPolicy, DecompilePolicy, IrFormatOptions, IrOutputMode, LiveSeedState,
    LiveSymbexConfig, McpProfile, McpServer, MmioModel, ProjectSession, RehostAgent, RehostConfig,
    RehostOutcome, RehostProfile, RehostRegisterModel, ToolGroup,
};
use gndli_core::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, Confidence, DEFAULT_RAM_SPACE,
    DecodeProblemKind, DecodeProblemReport, Endianness, FixupId, FixupStatus, LoaderFixupKind,
    LoaderFixupRequest, Perms, ProgramDb, Provenance, ProvenanceKind, Segment, SpecFixupKind,
    SpecFixupRequest, SymbolKind, Varnode,
};
use gndli_emu::PagePerm;
use gndli_loader::{BinaryFormat, LoadOptions};
use gndli_query::LiveMemSlice;
use gndli_sleigh::{
    CompileConfig, ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef,
    RegisterMap, SleighError, SpaceDef, UserOpId,
};
use gndli_system::{Chip, ChipConfig, ChipId, Machine, Pl011Uart, read_pl011_tx};
use serde_json::{Value, json};

const TINY_SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0x00 size=4 [ r0 r1 sp pc ];
define register offset=0x20 size=4 [ contextreg ];
define token op8(8) op=(0,7);
define token imm8(8) val=(0,7);
:nop is op=0x00 { }
:inc_r0 is op=0x01 { r0 = r0 + 1; }
:ret is op=0x03 { local dst:4 = *[ram]:4 sp; sp = sp + 4; return [dst]; }
:jmp_2002 is op=0x04 { goto 0x2002; }
:cmp_42_jmp is op=0x05; val {
    local eq:1 = (r0 == 0x42);
    if (eq) goto 0x1004;
}
"#;

fn mcp_req(srv: &mut McpServer, id: u64, method: &str, params: Value) -> Value {
    let line = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params
    })
    .to_string();
    let raw = srv.handle_request_str(&line).expect("jsonrpc response");
    serde_json::from_str(&raw).expect("valid json")
}

fn mcp_call(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool, Option<Value>) {
    let resp = mcp_req(
        srv,
        id,
        "tools/call",
        json!({ "name": name, "arguments": args }),
    );
    if let Some(err) = resp.get("error").cloned() {
        return (Value::Null, true, Some(err));
    }
    let result = &resp["result"];
    let is_err = result["isError"].as_bool().unwrap_or(false);
    let text = result["content"][0]["text"].as_str().unwrap_or("{}");
    let parsed: Value = serde_json::from_str(text).unwrap_or_else(|_| json!({ "raw": text }));
    (parsed, is_err, None)
}

fn make_toy_session(base: u64, code: &[u8]) -> Arc<ProjectSession> {
    let sess = Arc::new(ProjectSession::new());
    let opts = LoadOptions {
        base_addr: Some(base),
        arch: Some(ArchId::Custom(0)),
        endian: Some(Endianness::Little),
        entry_points: vec![base],
        raw_perms: Perms::RWX,
        format_override: Some(BinaryFormat::Raw),
        ..LoadOptions::default()
    };
    let (_rep, _, _) = sess
        .load_binary_bytes(code, &opts, false)
        .expect("load raw");
    let _isa = sess
        .load_isa_slaspec_str("toy", TINY_SLASPEC, CompileConfig::default())
        .expect("compile tiny slaspec");
    sess
}

#[test]
fn no_decompile_policy_and_tool_group_split_enforced() {
    let sess = make_toy_session(0x1000, &[0x01, 0x01, 0x03]);
    let func_id = sess.view().unwrap().functions().next().unwrap().id;

    // 1. DecompilePolicy monotonic merge.
    assert_eq!(
        DecompilePolicy::Allowed
            .merge(DecompilePolicy::Forbidden)
            .unwrap(),
        DecompilePolicy::Forbidden
    );
    assert!(
        DecompilePolicy::Forbidden
            .merge(DecompilePolicy::Allowed)
            .is_err()
    );

    // 2. Under AnalysisPolicy::no_decompile(), decompile/export/source_overlay fail while IR/disasm work.
    sess.set_analysis_policy(AnalysisPolicy::no_decompile())
        .unwrap();
    // Monotonicity: cannot downgrade session, workspace-inserted session, or McpServer.
    assert!(sess.set_analysis_policy(AnalysisPolicy::default()).is_err());
    assert!(sess.set_decompile_policy(DecompilePolicy::Allowed).is_err());
    let mut perm_ws = AgentWorkspace::new();
    perm_ws
        .insert_session("restricted", Arc::clone(&sess))
        .unwrap();
    assert!(!sess.analysis_policy().unwrap().allow_decompile());
    let downgraded_srv = McpServer::new()
        .with_analysis_policy(AnalysisPolicy::no_decompile())
        .with_analysis_policy(AnalysisPolicy::default())
        .with_decompile_policy(DecompilePolicy::Allowed);
    assert!(!downgraded_srv.analysis_policy().allow_decompile());
    assert_eq!(
        sess.decompile_function(func_id).unwrap_err().code(),
        "policy_denied"
    );
    assert_eq!(sess.export_c(None).unwrap_err().code(), "policy_denied");
    assert_eq!(
        sess.export_rs(None, None).unwrap_err().code(),
        "policy_denied"
    );
    assert_eq!(
        sess.source_overlay(func_id).unwrap_err().code(),
        "policy_denied"
    );

    let dis = sess.disasm(Some("0x1000"), None, 8).unwrap();
    assert!(!dis.is_empty());

    let opts = IrFormatOptions::default();
    for mode in [IrOutputMode::Raw, IrOutputMode::Opt, IrOutputMode::Pcode] {
        let ir = sess.format_function_ir("0x1000", mode, &opts).unwrap();
        assert_eq!(ir.mode, mode.as_str());
        assert!(!ir.text.is_empty(), "empty IR text for {mode:?}");
    }

    // 3. MCP v2 server with `--no-decompile` hides `decomp`, narrows `export`/`source`, rejects decomp calls.
    let mut srv = McpServer::with_session(Arc::clone(&sess)).with_profile(McpProfile::V2Compact);
    assert!(!srv.analysis_policy().allow_decompile());
    let list = mcp_req(&mut srv, 1, "tools/list", json!({}));
    let tools = list["result"]["tools"].as_array().unwrap();
    let names: BTreeSet<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert!(!names.contains("decomp"));
    assert!(names.contains("disasm"));
    assert!(names.contains("export"));
    assert!(names.contains("source"));

    let export_tool = tools.iter().find(|t| t["name"] == "export").unwrap();
    assert_eq!(
        export_tool["inputSchema"]["properties"]["action"]["enum"],
        json!(["sarif"])
    );
    let source_tool = tools.iter().find(|t| t["name"] == "source").unwrap();
    let src_actions: Vec<&str> = source_tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(!src_actions.contains(&"overlay"));
    assert!(src_actions.contains(&"mount"));

    for (tool, args) in [
        ("decomp", json!({ "func": "0x1000" })),
        ("decompile", json!({ "func": "0x1000" })),
        ("export_c", json!({})),
        ("export_rs", json!({})),
        ("source_overlay", json!({ "func": "0x1000" })),
        ("export", json!({})),
        ("export", json!({ "action": "c" })),
        ("export", json!({ "action": "rs" })),
        ("source", json!({})),
        ("source", json!({ "action": "overlay", "func": "0x1000" })),
    ] {
        let (val, is_err, rpc_err) = mcp_call(&mut srv, 2, tool, args);
        assert!(rpc_err.is_none(), "expected tool error for {tool}");
        assert!(is_err, "expected policy_denied for {tool}");
        assert_eq!(val["code"], "policy_denied", "tool={tool} val={val}");
    }

    // Allowed under `--no-decompile`: disasm, disasm.ir, disasm.pcode, source.list, export.sarif.
    let (ir_val, ir_err, _) = mcp_call(
        &mut srv,
        3,
        "disasm",
        json!({ "action": "ir", "func": "0x1000", "mode": "opt" }),
    );
    assert!(!ir_err, "ir_val={ir_val}");
    assert_eq!(ir_val["mode"], "opt");
    let (pc_val, pc_err, _) = mcp_call(
        &mut srv,
        4,
        "disasm",
        json!({ "action": "pcode", "addr": "0x1000", "count": 4 }),
    );
    assert!(!pc_err, "pc_val={pc_val}");
    assert_eq!(pc_val["mode"], "pcode");
    let (_, sl_err, _) = mcp_call(&mut srv, 5, "source", json!({ "action": "list" }));
    assert!(!sl_err);
    let (_, ex_err, _) = mcp_call(&mut srv, 6, "export", json!({ "action": "sarif" }));
    assert!(!ex_err);

    // 4. Full profile also hides decompile/export_c/export_rs/source_overlay.
    let mut full_srv = McpServer::with_session(Arc::clone(&sess)).with_profile(McpProfile::Full);
    let flist = mcp_req(&mut full_srv, 7, "tools/list", json!({}));
    let fnames: BTreeSet<&str> = flist["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for hidden in ["decompile", "export_c", "export_rs", "source_overlay"] {
        assert!(!fnames.contains(hidden), "{hidden} should be hidden");
    }

    // 5. `ToolGroup::Static` without `ToolGroup::Decomp` allows `disasm`/`ir` without `decomp`.
    let perm_sess = make_toy_session(0x1000, &[0x01, 0x03]);
    let mut static_only = BTreeSet::new();
    let _ins = static_only.insert(ToolGroup::Static);
    let mut g_srv = McpServer::with_session(perm_sess)
        .with_profile(McpProfile::V2Compact)
        .with_tool_groups(Some(static_only));
    let glist = mcp_req(&mut g_srv, 8, "tools/list", json!({}));
    let gnames: BTreeSet<&str> = glist["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(gnames.contains("disasm"));
    assert!(!gnames.contains("decomp"));
    let (_, _, rpc_err) = mcp_call(&mut g_srv, 9, "decomp", json!({ "func": "0x1000" }));
    assert!(rpc_err.is_some());
    let (exp_val, exp_err, _) = mcp_call(&mut g_srv, 10, "export", json!({ "action": "c" }));
    assert!(exp_err && exp_val["code"] == "policy_denied");
    let (_, sarif_err, _) = mcp_call(&mut g_srv, 11, "export", json!({ "action": "sarif" }));
    assert!(!sarif_err);
}

// --- Minimal clean-room decoder for autonomous RehostAgent end-to-end test ---

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

fn pop(
    opcode: PcodeOp,
    output: Option<Varnode>,
    inputs: Vec<Varnode>,
    target_space: Option<AddressSpaceId>,
    user_op: Option<UserOpId>,
) -> PcodeInst {
    PcodeInst {
        op: opcode,
        output,
        inputs,
        target_space,
        user_op,
    }
}

struct MiniRehostDecoder {
    info: IsaInfo,
}

impl MiniRehostDecoder {
    fn new() -> Self {
        let registers = RegisterMap::new(
            REG,
            vec![
                RegisterDef {
                    name: "r0".into(),
                    offset: 0,
                    size: 8,
                },
                RegisterDef {
                    name: "r1".into(),
                    offset: 8,
                    size: 8,
                },
                RegisterDef {
                    name: "pc".into(),
                    offset: 16,
                    size: 8,
                },
            ],
        );
        let info = IsaInfo {
            language_id: "rehost-mini:LE:64:default".into(),
            arch: ArchId::Custom(0x5248),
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
            registers,
            context_fields: Vec::new(),
            user_ops: vec!["halt".into()],
            program_counter: Some("pc".into()),
            stack_pointer: None,
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            max_inst_len: 9,
            unique_base: 0,
            unique_mask: 0,
        };
        Self { info }
    }
}

/// Tiny 1..9 byte ISA:
/// - `0x01 <u32_le addr>`: `r0 = *(u32 *)addr` (zero-extended to u64)
/// - `0x02 <u8 bitmask>`: `r0 = r0 & bitmask`
/// - `0x03 <i8 rel>`: if `r0 == 0` goto `pc + 2 + rel`
/// - `0x04 <u8 imm>`: `r0 = (r0 == imm)`
/// - `0x05 <u32_le addr> <u8 ch>`: `*(u8 *)addr = ch`
/// - `0x06`: `halt`
impl Decoder for MiniRehostDecoder {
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
        let r0 = vn(REG, 0, 8);
        let t_ptr = vn(UNIQUE, 0, 8);
        let t_val4 = vn(UNIQUE, 8, 4);
        let t_cond = vn(UNIQUE, 16, 1);
        let (len, mnem, ops) = match bytes {
            [0x01, b0, b1, b2, b3, ..] => {
                let a = u32::from_le_bytes([*b0, *b1, *b2, *b3]) as u64;
                (
                    5u8,
                    "LD32",
                    vec![
                        pop(
                            PcodeOp::Copy,
                            Some(t_ptr),
                            vec![vn(CONST, a, 8)],
                            None,
                            None,
                        ),
                        pop(
                            PcodeOp::Load,
                            Some(t_val4),
                            vec![vn(CONST, 0, 4), t_ptr],
                            Some(RAM),
                            None,
                        ),
                        pop(PcodeOp::IntZExt, Some(r0), vec![t_val4], None, None),
                    ],
                )
            }
            [0x02, mask, ..] => (
                2u8,
                "ANDI",
                vec![pop(
                    PcodeOp::IntAnd,
                    Some(r0),
                    vec![r0, vn(CONST, *mask as u64, 8)],
                    None,
                    None,
                )],
            ),
            [0x03, rel, ..] => {
                let target = addr
                    .offset
                    .wrapping_add(2)
                    .wrapping_add((*rel as i8) as u64);
                (
                    2u8,
                    "BZ",
                    vec![
                        pop(
                            PcodeOp::IntEqual,
                            Some(t_cond),
                            vec![r0, vn(CONST, 0, 8)],
                            None,
                            None,
                        ),
                        pop(
                            PcodeOp::CBranch,
                            None,
                            vec![vn(RAM, target, 8), t_cond],
                            None,
                            None,
                        ),
                    ],
                )
            }
            [0x04, imm, ..] => (
                2u8,
                "CMPI",
                vec![
                    pop(
                        PcodeOp::IntEqual,
                        Some(t_cond),
                        vec![r0, vn(CONST, *imm as u64, 8)],
                        None,
                        None,
                    ),
                    pop(PcodeOp::IntZExt, Some(r0), vec![t_cond], None, None),
                ],
            ),
            [0x05, b0, b1, b2, b3, ch, ..] => {
                let a = u32::from_le_bytes([*b0, *b1, *b2, *b3]) as u64;
                (
                    6u8,
                    "STB",
                    vec![
                        pop(
                            PcodeOp::Copy,
                            Some(t_ptr),
                            vec![vn(CONST, a, 8)],
                            None,
                            None,
                        ),
                        pop(
                            PcodeOp::Store,
                            None,
                            vec![vn(CONST, 0, 4), t_ptr, vn(CONST, *ch as u64, 1)],
                            Some(RAM),
                            None,
                        ),
                    ],
                )
            }
            [0x06, ..] => (
                1u8,
                "HALT",
                vec![pop(
                    PcodeOp::CallOther,
                    None,
                    vec![vn(CONST, 0, 4)],
                    None,
                    Some(UserOpId(0)),
                )],
            ),
            _ => {
                return Err(SleighError::Decode {
                    addr,
                    detail: "unknown mini-rehost opcode".into(),
                });
            }
        };
        Ok(DecodedInst {
            addr,
            len,
            mnemonic: mnem.into(),
            operands_text: String::new(),
            ops,
            delay_slot_bytes: 0,
            next_context: ctx,
            context_commits: Vec::new(),
        })
    }
}

fn build_rehost_firmware(
    status_addr: u32,
    data_addr: u32,
    uart_addr: u32,
    expected_cmd: Option<u8>,
) -> Vec<u8> {
    let mut fw = Vec::new();
    // loop: (offset 0)
    //   r0 = *status_addr (5 bytes)
    fw.push(0x01);
    fw.extend_from_slice(&status_addr.to_le_bytes());
    //   r0 &= 1 (2 bytes)
    fw.extend_from_slice(&[0x02, 0x01]);
    //   if r0 == 0 goto loop (2 bytes, rel = -9)
    fw.extend_from_slice(&[0x03, (-9i8) as u8]);
    // r0 = *data_addr (5 bytes)
    fw.push(0x01);
    fw.extend_from_slice(&data_addr.to_le_bytes());
    if let Some(cmd) = expected_cmd {
        // r0 = (r0 == cmd) (2 bytes)
        fw.extend_from_slice(&[0x04, cmd]);
    }
    // if r0 == 0 goto halt (2 bytes; skip 7 * 6 = 42 bytes of STB "BOOT_OK")
    fw.extend_from_slice(&[0x03, (7 * 6) as u8]);
    for &ch in b"BOOT_OK" {
        fw.push(0x05);
        fw.extend_from_slice(&uart_addr.to_le_bytes());
        fw.push(ch);
    }
    // halt:
    fw.push(0x06);
    fw
}

fn make_rehost_machine(fw: &[u8], code_base: u64, uart_base: u64) -> Machine {
    let dec = Arc::new(MiniRehostDecoder::new());
    let mut chip = Chip::new(ChipConfig::new(ChipId(0), "mcu0"), dec).unwrap();
    chip.map_ram(code_base, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    chip.load_bytes(code_base, fw).unwrap();
    chip.map_peripheral(uart_base, Box::new(Pl011Uart::new("pl011", None)))
        .unwrap();
    let sp = chip.default_space();
    chip.emu_mut().set_pc(Address::new(sp, code_base));
    let mut m = Machine::new();
    m.add_chip(chip).unwrap();
    m
}

#[test]
fn rehost_agent_discovers_unknown_mmio_and_reaches_boot_ok() {
    let code_base = 0x1000_0000u64;
    let uart_base = 0x0900_0000u64;
    let status_addr = 0x5000_1230u32;
    let data_addr = 0x5000_1234u32;

    for expected_cmd in [None, Some(0x55u8)] {
        let fw = build_rehost_firmware(status_addr, data_addr, uart_base as u32, expected_cmd);
        let mut machine = make_rehost_machine(&fw, code_base, uart_base);
        let cfg = RehostConfig {
            max_rounds: 16,
            steps_per_round: 512,
            poll_threshold: 8,
            uart_base: Some(uart_base),
            target_output: Some("BOOT_OK".to_string()),
            ..RehostConfig::default()
        };
        let report = RehostAgent::run(&mut machine, code_base, &cfg).expect("rehost run");
        assert_eq!(
            report.outcome,
            RehostOutcome::TargetReached,
            "cmd={expected_cmd:?}"
        );
        assert!(report.reached_target);
        assert_eq!(report.uart, "BOOT_OK");
        assert!(report.profile.registers.contains_key(&(status_addr as u64)));
        assert!(report.profile.registers.contains_key(&(data_addr as u64)));

        // Honest fidelity report: strictly NOT valid for memory-corruption PoC when stubbed.
        assert!(!report.fidelity.valid_for_memory_corruption_poc);
        assert_eq!(report.fidelity.stubbed_count, 2);
        let stub_addrs: BTreeSet<&str> = report
            .fidelity
            .stubbed_registers
            .iter()
            .map(|r| r.addr.as_str())
            .collect();
        assert!(stub_addrs.contains("0x50001230"));
        assert!(stub_addrs.contains("0x50001234"));
        assert!(!report.fuzz_config.fuzz_mmio_addrs.is_empty());

        // JSON & TOML roundtrip.
        let json_str = report.profile.to_json_pretty().unwrap();
        assert_eq!(RehostProfile::from_json(&json_str).unwrap(), report.profile);
        let toml_str = report.profile.to_toml();
        assert_eq!(RehostProfile::from_toml(&toml_str).unwrap(), report.profile);

        // Replay exported profile on a brand-new Machine -> prints "BOOT_OK" immediately.
        let mut fresh = make_rehost_machine(&fw, code_base, uart_base);
        report
            .profile
            .apply_to_machine(&mut fresh, ChipId(0))
            .unwrap();
        let _exit = fresh.step_chip(ChipId(0), 256).unwrap();
        assert_eq!(
            read_pl011_tx(&fresh, ChipId(0), uart_base).as_deref(),
            Some("BOOT_OK")
        );
    }

    // Verify all 7 MmioModel variants roundtrip through TOML.
    let mut regs = BTreeMap::new();
    let all_models = [
        MmioModel::Zero,
        MmioModel::Constant(0xdead_beef),
        MmioModel::Toggle {
            initial: 1,
            mask: 3,
        },
        MmioModel::Counter {
            initial: 10,
            step: 2,
        },
        MmioModel::StatusReady {
            mask: 0x80,
            delay_reads: 3,
        },
        MmioModel::Fifo {
            items: vec![1, 2, 0xaa],
            repeat: true,
        },
        MmioModel::FuzzFed {
            data: vec![0x47, 0x21, 0x00, 0xff],
        },
    ];
    for (i, model) in all_models.into_iter().enumerate() {
        let base = 0x6000_0000 + (i as u64) * 4;
        let _p = regs.insert(
            base,
            RehostRegisterModel {
                base,
                size: 4,
                name: format!("mmio_{i}"),
                model,
                first_pc: 0x1000,
                first_was_write: false,
                reads: 1,
                writes: 0,
                rationale: "roundtrip \"test\"\nok".into(),
            },
        );
    }
    let prof = RehostProfile {
        version: 1,
        board: Some("custom".into()),
        arch: "aarch64".into(),
        endian: "little".into(),
        entry: 0x1000,
        load_addr: 0x1000,
        uart_base: Some(0x0900_0000),
        registers: regs,
    };
    assert_eq!(RehostProfile::from_toml(&prof.to_toml()).unwrap(), prof);

    // Reject overflowing version / delay_reads, size == 0, and duplicate base.
    assert!(RehostProfile::from_toml("version = 0x100000001\narch = \"a\"\nendian = \"little\"\nentry = \"0x0\"\nload_addr = \"0x0\"\n").is_err());
    assert!(RehostProfile::from_toml("version = 1\narch = \"a\"\nendian = \"little\"\nentry = \"0x0\"\nload_addr = \"0x0\"\n[[register]]\nbase = \"0x10\"\nsize = 0\nname = \"x\"\nmodel = \"zero\"\n").is_err());
    assert!(RehostProfile::from_toml("version = 1\narch = \"a\"\nendian = \"little\"\nentry = \"0x0\"\nload_addr = \"0x0\"\n[[register]]\nbase = \"0x10\"\nsize = 4\nname = \"x\"\nmodel = \"status_ready\"\nmask = \"0x1\"\ndelay_reads = 0x100000001\n").is_err());
    assert!(RehostProfile::from_toml("version = 1\narch = \"a\"\nendian = \"little\"\nentry = \"0x0\"\nload_addr = \"0x0\"\n[[register]]\nbase = \"0x10\"\nsize = 4\nname = \"x\"\nmodel = \"zero\"\n[[register]]\nbase = \"0x10\"\nsize = 4\nname = \"y\"\nmodel = \"zero\"\n").is_err());
}

#[test]
fn steward_barrier_rebase_selective_invalidation_and_rollback() {
    // Bytes: 0x04 (jmp 0x2002), 0x00 (nop), 0x03 (ret).
    // Loaded at WRONG base 0x1000 -> `jmp 0x2002` points outside mapped segment!
    let sess = make_toy_session(0x1000, &[0x04, 0x00, 0x03]);
    let mut srv = McpServer::with_session(Arc::clone(&sess)).with_profile(McpProfile::V2Compact);

    // Inner agent reports decode/base problem via MCP.
    let prob = DecodeProblemReport {
        id: FixupId(0),
        target_id: None,
        addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
        func_id: None,
        raw_bytes: vec![0x04],
        kind: DecodeProblemKind::BadBaseAddress,
        detail: "jump target 0x2002 is outside mapped .raw segment".into(),
        suggested_loader_fixup: Some(LoaderFixupKind::Rebase {
            space: DEFAULT_RAM_SPACE,
            new_base: 0x2000,
        }),
        suggested_spec_fixup: None,
        reported_by: "inner-1".into(),
    };
    let (pv, perr, _) = mcp_call(
        &mut srv,
        1,
        "agents",
        json!({ "action": "report_decode_problem", "report": prob }),
    );
    assert!(!perr, "pv={pv}");
    let (lv, lerr, _) = mcp_call(&mut srv, 2, "agents", json!({ "action": "list_fixups" }));
    assert!(!lerr && lv["problem_count"] == 1);
    assert_eq!(lv["blocked_addrs"], json!(["0x1000"]));

    // Submit rebase loader fixup via MCP.
    let req = LoaderFixupRequest {
        id: FixupId(0),
        target_id: None,
        kind: LoaderFixupKind::Rebase {
            space: DEFAULT_RAM_SPACE,
            new_base: 0x2000,
        },
        reason: "rebase to match jump target 0x2002".into(),
        evidence_addrs: vec![Address::new(DEFAULT_RAM_SPACE, 0x1000)],
        requested_by: "inner-1".into(),
        confidence: Confidence::new_clamped(9_000),
        provenance: None,
    };
    let (sv, serr, _) = mcp_call(
        &mut srv,
        3,
        "agents",
        json!({ "action": "submit_loader_fixup", "request": req }),
    );
    assert!(!serr, "sv={sv}");
    let fid = sv["id"].as_u64().unwrap();

    // Apply via StewardBarrier.
    let (av, aerr, _) = mcp_call(
        &mut srv,
        4,
        "agents",
        json!({ "action": "apply_fixup_and_reload", "id": fid }),
    );
    assert!(!aerr, "av={av}");
    assert_eq!(av["status"], "applied");
    assert!(!sess.is_fixup_barrier_paused().unwrap());

    // BlockedBySpec cleared & function lifts cleanly at 0x2000 (including target 0x2002!).
    let (lv2, _, _) = mcp_call(&mut srv, 5, "agents", json!({ "action": "list_fixups" }));
    assert!(lv2["blocked_addrs"].as_array().is_none_or(Vec::is_empty));
    let lines = sess.disasm(Some("0x2000"), None, 16).unwrap();
    assert!(lines.iter().any(|l| l.addr == "0x2000"));
    assert!(lines.iter().any(|l| l.addr == "0x2002"));

    // Invalid fixup (unmapped entry point) -> Rejected, revision unchanged, barrier resumed.
    let rev_before = sess.revision().unwrap();
    let bad_req = LoaderFixupRequest {
        id: FixupId(0),
        target_id: None,
        kind: LoaderFixupKind::AddEntryPoint {
            addr: Address::new(DEFAULT_RAM_SPACE, 0xdead_0000),
            name: Some("bogus".into()),
        },
        reason: "test rejection".into(),
        evidence_addrs: Vec::new(),
        requested_by: "inner-1".into(),
        confidence: Confidence::new_clamped(5_000),
        provenance: None,
    };
    let rec = sess.submit_loader_fixup(bad_req).unwrap();
    let res = sess.apply_fixup_and_reload(rec.id, None, None).unwrap();
    assert_eq!(res.status, FixupStatus::Rejected);
    assert_eq!(sess.revision().unwrap(), rev_before);
    assert!(!sess.is_fixup_barrier_paused().unwrap());

    // Selective cache invalidation on `SpecFixupKind::OverrideContext`.
    let add_seg = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::AddSegment {
                name: ".extra".into(),
                range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x3000, 3).unwrap(),
                perms: Perms::RWX,
                file_offset: None,
                bytes: vec![0x01, 0x01, 0x03],
                zero_fill: false,
            },
            reason: "add second segment".into(),
            evidence_addrs: Vec::new(),
            requested_by: "inner-1".into(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .unwrap();
    assert_eq!(
        sess.apply_fixup_and_reload(add_seg.id, None, None)
            .unwrap()
            .status,
        FixupStatus::Applied
    );
    let add_ep = sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::AddEntryPoint {
                addr: Address::new(DEFAULT_RAM_SPACE, 0x3000),
                name: Some("helper".into()),
            },
            reason: "add helper".into(),
            evidence_addrs: Vec::new(),
            requested_by: "inner-1".into(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .unwrap();
    assert_eq!(
        sess.apply_fixup_and_reload(add_ep.id, None, None)
            .unwrap()
            .status,
        FixupStatus::Applied
    );

    let f_2000 = sess.resolve_function("0x2000").unwrap().id;
    let f_3000 = sess.resolve_function("0x3000").unwrap().id;
    let _m1 = sess.build_mid_for_func(f_2000).unwrap();
    let _m2 = sess.build_mid_for_func(f_3000).unwrap();
    assert!(sess.is_mid_cached(f_2000).unwrap());
    assert!(sess.is_mid_cached(f_3000).unwrap());

    let ctx_rec = sess
        .submit_spec_fixup(SpecFixupRequest {
            id: FixupId(0),
            target_id: None,
            language_id: None,
            kind: SpecFixupKind::OverrideContext {
                range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2000, 0x10).unwrap(),
                mask: [1, 0, 0, 0],
                value: [1, 0, 0, 0],
            },
            reason: "paint context at 0x2000 only".into(),
            sample_addr: Some(Address::new(DEFAULT_RAM_SPACE, 0x2000)),
            sample_bytes: Vec::new(),
            requested_by: "inner-1".into(),
            confidence: Confidence::new_clamped(8_000),
        })
        .unwrap();
    let ctx_res = sess.apply_fixup_and_reload(ctx_rec.id, None, None).unwrap();
    assert_eq!(ctx_res.status, FixupStatus::Applied);
    assert!(ctx_res.invalidated_funcs.contains(&f_2000));
    assert!(!ctx_res.invalidated_funcs.contains(&f_3000));
    assert!(!sess.is_mid_cached(f_2000).unwrap());
    assert!(
        !sess
            .is_lifted_cached(Address::new(DEFAULT_RAM_SPACE, 0x2000))
            .unwrap()
    );
    assert!(sess.is_mid_cached(f_3000).unwrap());

    // Interior `OverrideContext` at `0x2002` (inside `size == None` func at `0x2000`) also evicts
    // BOTH `lifted_cache` and `mid_cache` for `0x2000` while keeping `0x3000` cached.
    let _m1b = sess.build_mid_for_func(f_2000).unwrap();
    assert!(
        sess.is_lifted_cached(Address::new(DEFAULT_RAM_SPACE, 0x2000))
            .unwrap()
    );
    let inner_ctx = sess
        .submit_spec_fixup(SpecFixupRequest {
            id: FixupId(0),
            target_id: None,
            language_id: None,
            kind: SpecFixupKind::OverrideContext {
                range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x2002, 1).unwrap(),
                mask: [1, 0, 0, 0],
                value: [0, 0, 0, 0],
            },
            reason: "interior context at 0x2002".into(),
            sample_addr: Some(Address::new(DEFAULT_RAM_SPACE, 0x2002)),
            sample_bytes: Vec::new(),
            requested_by: "inner-1".into(),
            confidence: Confidence::new_clamped(8_000),
        })
        .unwrap();
    let inner_res = sess
        .apply_fixup_and_reload(inner_ctx.id, None, None)
        .unwrap();
    assert_eq!(inner_res.status, FixupStatus::Applied);
    assert!(
        !sess
            .is_lifted_cached(Address::new(DEFAULT_RAM_SPACE, 0x2000))
            .unwrap()
    );
    assert!(!sess.is_mid_cached(f_2000).unwrap());
    assert!(sess.is_mid_cached(f_3000).unwrap());

    // Non-blocking `DecodeProblemKind::Other` does NOT block the address in `list_fixups`
    // or in an already-initialized `WavefrontScheduler`.
    let mut initial_tokens = Vec::new();
    while let Some(b) = sess.wavefront_next(Default::default(), false).unwrap() {
        initial_tokens.push(b.token);
    }
    for tok in initial_tokens {
        let _rel = sess.wavefront_complete(&tok, true).unwrap();
    }
    let _other = sess
        .report_decode_problem(DecodeProblemReport {
            id: FixupId(0),
            target_id: None,
            addr: Address::new(DEFAULT_RAM_SPACE, 0x3000),
            func_id: Some(f_3000),
            raw_bytes: Vec::new(),
            kind: DecodeProblemKind::Other,
            detail: "informational note".into(),
            suggested_loader_fixup: None,
            suggested_spec_fixup: None,
            reported_by: "inner-1".into(),
        })
        .unwrap();
    let lf = sess.list_fixups(None).unwrap();
    assert!(lf["blocked_addrs"].as_array().unwrap().is_empty());
    let next_batch = sess.wavefront_next(Default::default(), false).unwrap();
    assert!(
        next_batch.is_some(),
        "non-blocking Other must not stall wavefront"
    );

    // `ApplyTransform` yielding an ELF clears & persists `format_override = None` across a subsequent `Rebase`.
    let mut elf = [0u8; 64 + 56 + 4];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN (PIE)
    elf[18..20].copy_from_slice(&62u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    elf[64..68].copy_from_slice(&1u32.to_le_bytes());
    elf[68..72].copy_from_slice(&5u32.to_le_bytes());
    let elf_len = elf.len() as u64;
    elf[96..104].copy_from_slice(&elf_len.to_le_bytes());
    elf[104..112].copy_from_slice(&elf_len.to_le_bytes());
    elf[112..120].copy_from_slice(&0x1000u64.to_le_bytes());
    let xored: Vec<u8> = elf.iter().map(|b| b ^ 0x5a).collect();
    let xf_sess = make_toy_session(0x0, &xored);
    let xf_rec = xf_sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::ApplyTransform {
                transform: "xor".into(),
                key: vec![0x5a],
                params: BTreeMap::new(),
            },
            reason: "de-xor embedded ELF".into(),
            evidence_addrs: Vec::new(),
            requested_by: "inner-1".into(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .unwrap();
    assert_eq!(
        xf_sess
            .apply_fixup_and_reload(xf_rec.id, None, None)
            .unwrap()
            .status,
        FixupStatus::Applied
    );
    assert_eq!(xf_sess.project_info().unwrap()["format"], "ELF");
    let rb_rec = xf_sess
        .submit_loader_fixup(LoaderFixupRequest {
            id: FixupId(0),
            target_id: None,
            kind: LoaderFixupKind::Rebase {
                space: DEFAULT_RAM_SPACE,
                new_base: 0x0040_0000,
            },
            reason: "rebase unpacked ELF".into(),
            evidence_addrs: Vec::new(),
            requested_by: "inner-1".into(),
            confidence: Confidence::new_clamped(9_000),
            provenance: None,
        })
        .unwrap();
    assert_eq!(
        xf_sess
            .apply_fixup_and_reload(rb_rec.id, None, None)
            .unwrap()
            .status,
        FixupStatus::Applied
    );
    assert_eq!(xf_sess.project_info().unwrap()["format"], "ELF");
}

#[test]
fn mcp_diff_bsim_and_migrate_plus_symbex_snapshot() {
    let mut ws = AgentWorkspace::new();
    let s1 = ws.create_session("v1").unwrap();
    let s2 = ws.create_session("v2").unwrap();
    let user_prov = Provenance::certain(ProvenanceKind::User, "analyst");
    let loader_prov = Provenance::new(
        ProvenanceKind::Loader,
        Confidence::new_clamped(5_000),
        0,
        "auto",
    )
    .unwrap();
    let build_db = |fn_name: &str, with_comment: bool, prov: &Provenance| {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        {
            let mut tx = db.begin();
            let seg = Segment::initialized(
                AddrRange::from_len(DEFAULT_RAM_SPACE, 0x401000, 4).unwrap(),
                Perms::RX,
                ".text",
                Some(0),
                vec![0x55, 0x48, 0x89, 0xe5],
                prov.clone(),
            )
            .unwrap();
            tx.add_segment(seg).unwrap();
            let _fid = tx
                .add_function(
                    Address::new(DEFAULT_RAM_SPACE, 0x401000),
                    fn_name,
                    Some(4),
                    None,
                    prov.clone(),
                )
                .unwrap();
            let _sid = tx
                .add_symbol(
                    fn_name,
                    Address::new(DEFAULT_RAM_SPACE, 0x401000),
                    4,
                    SymbolKind::Function,
                    None,
                    prov.clone(),
                )
                .unwrap();
            if with_comment {
                tx.put_annotation(gndli_core::Annotation {
                    addr: Address::new(DEFAULT_RAM_SPACE, 0x401000),
                    key: "comment".into(),
                    text: "parse_header entry".into(),
                    provenance: prov.clone(),
                })
                .unwrap();
            }
            tx.commit().unwrap();
        }
        db
    };
    let _r1 = s1
        .load_db(build_db("parse_header", true, &user_prov), None)
        .unwrap();
    let _r2 = s2
        .load_db(build_db("sub_401000", false, &loader_prov), None)
        .unwrap();

    let mut srv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);
    let (dv, derr, _) = mcp_call(
        &mut srv,
        1,
        "diff",
        json!({ "target_a": "v1", "target_b": "v2", "mode": "bsim" }),
    );
    assert!(!derr, "dv={dv}");
    assert_eq!(dv["mode"], "bsim");
    assert_eq!(dv["matched_count"], 1);

    // Dry-run migrate does not mutate v2.
    let (dry, dry_err, _) = mcp_call(
        &mut srv,
        2,
        "diff",
        json!({ "action": "migrate", "target_a": "v1", "target_b": "v2", "dry_run": true }),
    );
    assert!(!dry_err, "dry={dry}");
    assert_eq!(
        s2.view().unwrap().functions().next().unwrap().name,
        "sub_401000"
    );

    // Real migrate renames v2 function and copies comment.
    let (mv, merr, _) = mcp_call(
        &mut srv,
        3,
        "diff",
        json!({ "action": "migrate", "target_a": "v1", "target_b": "v2", "dry_run": false }),
    );
    assert!(!merr, "mv={mv}");
    assert_eq!(mv["applied"]["functions_renamed"], 1);
    assert_eq!(
        s2.view().unwrap().functions().next().unwrap().name,
        "parse_header"
    );

    // Snapshot-seeded symbex on `TINY_SLASPEC` (`0x1000`: cmp_42_jmp -> 0x1004, `0x1002`: nop, `0x1003`: ret, `0x1004`: ret).
    let sym_sess = make_toy_session(0x1000, &[0x05, 0x00, 0x00, 0x03, 0x03]);
    let mut seed = LiveSeedState::new(ArchId::Custom(0), Address::new(DEFAULT_RAM_SPACE, 0x1000));
    seed.mem_slices.push(LiveMemSlice {
        addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
        bytes: vec![0x05, 0x00, 0x00, 0x03, 0x03],
    });
    let _sp = seed.regs.insert("sp".into(), 0x2000);
    let _r0 = seed.regs.insert("r0".into(), 0);
    let _sr = seed.symbolic_regs.insert("r0".into());
    let cfg = LiveSymbexConfig {
        verify_replay: true,
        ..LiveSymbexConfig::default()
    };
    let rep = sym_sess
        .symbex_from_snapshot(&seed, None, Some("0x1004"), false, &cfg)
        .expect("symbex_from_snapshot");
    assert!(
        !rep.witnesses.is_empty(),
        "expected witness reaching 0x1004"
    );
    assert_eq!(rep.witnesses[0].reg_assignments.get("r0"), Some(&0x42));
}
