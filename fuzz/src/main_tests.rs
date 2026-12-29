// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit and live `StdFuzzer` integration tests for `gndli-fuzz`.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm};
use gndli_fuzz::{
    ChannelId, FuzzStrategyConfig, NautilusGrammar, StatefulHarness, load_emu_snapshot, run_fuzzer,
    save_emu_snapshot, trace_from_messages,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};
use gndli_system::fuzz::InputTarget;

use crate::cli::{parse_cli, resolve_processors_dir_from, validate_cli};

pub(super) const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) fn unique_test_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("gndli-main-{tag}-{}-{seq}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Real `x86_64` machine code checking `mem[rdi..rdi+2] == "G!"`:
/// - `0x1000`: `80 3f 47`       `cmp byte ptr [rdi], 0x47` ('G')
/// - `0x1003`: `75 0d`          `jne 0x1012`
/// - `0x1005`: `80 7f 01 21`    `cmp byte ptr [rdi+1], 0x21` ('!')
/// - `0x1009`: `75 07`          `jne 0x1012`
/// - `0x100b`: `b8 00 00 ad de` `mov eax, 0xdead0000`
/// - `0x1010`: `88 00`          `mov byte ptr [rax], al` (unmapped crash)
/// - `0x1012`: `f4`             `hlt`
const X86_MAGIC_CRASH: &[u8] = &[
    0x80, 0x3f, 0x47, 0x75, 0x0d, 0x80, 0x7f, 0x01, 0x21, 0x75, 0x07, 0xb8, 0x00, 0x00, 0xad, 0xde,
    0x88, 0x00, 0xf4,
];

fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

fn op(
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

pub(super) fn x86_mini_info() -> IsaInfo {
    let registers = RegisterMap::new(
        REG,
        vec![
            RegisterDef {
                name: "RAX".into(),
                offset: 0,
                size: 8,
            },
            RegisterDef {
                name: "RDI".into(),
                offset: 8,
                size: 8,
            },
            RegisterDef {
                name: "ZF".into(),
                offset: 16,
                size: 1,
            },
            RegisterDef {
                name: "RIP".into(),
                offset: 24,
                size: 8,
            },
            RegisterDef {
                name: "RSP".into(),
                offset: 32,
                size: 8,
            },
            RegisterDef {
                name: "RSI".into(),
                offset: 40,
                size: 8,
            },
            RegisterDef {
                name: "RDX".into(),
                offset: 48,
                size: 8,
            },
            RegisterDef {
                name: "R10".into(),
                offset: 56,
                size: 8,
            },
            RegisterDef {
                name: "R8".into(),
                offset: 64,
                size: 8,
            },
            RegisterDef {
                name: "R9".into(),
                offset: 72,
                size: 8,
            },
        ],
    );
    IsaInfo {
        language_id: "x86:LE:64:default".to_string(),
        arch: ArchId::X86_64,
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
        user_ops: vec!["halt".to_string(), "syscall".to_string()],
        program_counter: Some("RIP".to_string()),
        stack_pointer: Some("RSP".to_string()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 15,
        unique_base: 0,
        unique_mask: 0,
    }
}

/// Clean-room minimal `x86_64` decoder for the exact opcodes in `X86_MAGIC_CRASH`,
/// enabling fast offline verification without requiring external `.slaspec` files.
pub(super) struct MiniX86Decoder {
    pub(super) info: IsaInfo,
}

impl Decoder for MiniX86Decoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x64; 32]
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let rax = vn(REG, 0, 8);
        let rdi = vn(REG, 8, 8);
        let zf = vn(REG, 16, 1);
        let t0 = vn(UNIQUE, 0, 8);
        let b0 = vn(UNIQUE, 8, 1);
        let cond = vn(UNIQUE, 16, 1);
        let (len, mnem, ops) = match bytes {
            [0x80, 0x3f, imm, ..] => (
                3u8,
                "CMP",
                vec![
                    op(
                        PcodeOp::Load,
                        Some(b0),
                        vec![vn(CONST, 0, 4), rdi],
                        Some(RAM),
                        None,
                    ),
                    op(
                        PcodeOp::IntEqual,
                        Some(zf),
                        vec![b0, vn(CONST, u64::from(*imm), 1)],
                        None,
                        None,
                    ),
                ],
            ),
            [0x80, 0x7f, disp, imm, ..] => (
                4u8,
                "CMP",
                vec![
                    op(
                        PcodeOp::IntAdd,
                        Some(t0),
                        vec![rdi, vn(CONST, u64::from(*disp), 8)],
                        None,
                        None,
                    ),
                    op(
                        PcodeOp::Load,
                        Some(b0),
                        vec![vn(CONST, 0, 4), t0],
                        Some(RAM),
                        None,
                    ),
                    op(
                        PcodeOp::IntEqual,
                        Some(zf),
                        vec![b0, vn(CONST, u64::from(*imm), 1)],
                        None,
                        None,
                    ),
                ],
            ),
            [0x75, rel, ..] => {
                let target = addr
                    .offset
                    .wrapping_add(2)
                    .wrapping_add((*rel as i8) as u64);
                (
                    2u8,
                    "JNZ",
                    vec![
                        op(PcodeOp::BoolNegate, Some(cond), vec![zf], None, None),
                        op(
                            PcodeOp::CBranch,
                            None,
                            vec![vn(RAM, target, 8), cond],
                            None,
                            None,
                        ),
                    ],
                )
            }
            [
                op_byte @ (0xb8 | 0xbf | 0xbe | 0xba),
                b0v,
                b1v,
                b2v,
                b3v,
                ..,
            ] => {
                let imm = u64::from(u32::from_le_bytes([*b0v, *b1v, *b2v, *b3v]));
                let reg_off = match *op_byte {
                    0xb8 => 0,
                    0xbf => 8,
                    0xbe => 40,
                    _ => 48,
                };
                (
                    5u8,
                    "MOV",
                    vec![op(
                        PcodeOp::Copy,
                        Some(vn(REG, reg_off, 8)),
                        vec![vn(CONST, imm, 8)],
                        None,
                        None,
                    )],
                )
            }
            [0x88, op_byte @ (0x00 | 0x07), ..] => (
                2u8,
                "MOV",
                vec![op(
                    PcodeOp::Store,
                    None,
                    vec![
                        vn(CONST, 0, 4),
                        if *op_byte == 0x00 { rax } else { rdi },
                        vn(REG, 0, 1),
                    ],
                    Some(RAM),
                    None,
                )],
            ),
            [0x0f, 0x05, ..] => (
                2u8,
                "SYSCALL",
                vec![op(
                    PcodeOp::CallOther,
                    None,
                    vec![vn(CONST, 1, 4)],
                    None,
                    Some(UserOpId(1)),
                )],
            ),
            [0xf4, ..] => (
                1u8,
                "HLT",
                vec![op(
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
                    detail: "unsupported mini x86 opcode".to_string(),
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

fn setup_mini_emu() -> Emulator {
    let dec = Arc::new(MiniX86Decoder {
        info: x86_mini_info(),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map input");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM, 0x1000), X86_MAGIC_CRASH)
        .expect("write code");
    emu.set_pc(Address::new(RAM, 0x1000));
    emu.set_reg("RDI", 0x2000).expect("set rdi");
    emu
}

fn default_target(max_len: usize) -> InputTarget {
    InputTarget::Memory {
        addr: 0x2000,
        max_len,
        len_reg: None,
        zero_terminate: false,
    }
}

fn argv(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn stdfuzzer_finds_magic_crash_under_two_seconds() {
    let mut emu = setup_mini_emu();
    let cfg = FuzzStrategyConfig {
        enable_calibration: true,
        enable_cmplog: true,
        enable_colorization: false,
        enable_tokens: true,
        enable_splice: true,
        enable_jit: false,
        seed: 0x1234_5678,
        max_iters: 20_000,
        max_insns: 64,
        map_size: 4_096,
        cmplog_capacity: 64,
        input_max_len: 8,
        stop_on_first_crash: true,
        ..FuzzStrategyConfig::default()
    };

    let report = run_fuzzer(&mut emu, default_target(8), &[b"AA".to_vec()], &cfg).expect("fuzz");

    assert!(
        report.crashes >= 1,
        "expected StdFuzzer to find crash, got {report:?}"
    );
    assert!(
        report.crashing_inputs.iter().any(|b| b.starts_with(b"G!")),
        "expected crashing input starting with \"G!\", got {:?}",
        report.crashing_inputs
    );
    assert!(
        report.elapsed_ms < 2_000,
        "expected crash in < 2000ms, took {}ms ({} execs)",
        report.elapsed_ms,
        report.executions
    );
}

#[test]
fn stateful_snapshot_tree_skips_cached_prefix_and_finds_crash() {
    let mut emu = setup_mini_emu();
    let mut harness = StatefulHarness::new(&mut emu, 4, 64, 1);

    let deliver = |e: &mut Emulator, ch: &ChannelId, data: &[u8]| {
        e.set_pc(Address::new(RAM, 0x1000));
        let off = match ch {
            ChannelId::Socket(0) => 0x2000,
            _ => 0x2001,
        };
        if let Some(&byte) = data.first() {
            e.mmu_mut()
                .write_bytes(Address::new(RAM, off), &[byte])
                .map_err(|f| gndli_fuzz::FuzzError::Stateful(f.to_string()))?;
        }
        Ok(())
    };

    let trace_ok = trace_from_messages([
        (ChannelId::Socket(0), vec![b'G']),
        (ChannelId::Socket(1), vec![b'X']),
    ]);
    let r1 = harness.replay(&mut emu, &trace_ok, deliver).expect("r1");
    assert_eq!(r1.prefix_skipped, 0);
    assert_eq!(r1.messages_executed, 2);
    assert_eq!(r1.crashed_at_step, None);

    let trace_crash = trace_from_messages([
        (ChannelId::Socket(0), vec![b'G']),
        (ChannelId::Socket(1), vec![b'!']),
    ]);
    let r2 = harness.replay(&mut emu, &trace_crash, deliver).expect("r2");
    assert_eq!(
        r2.prefix_skipped, 1,
        "expected cached prefix 'G' to be skipped"
    );
    assert_eq!(r2.messages_executed, 1, "r2={r2:?}");
    assert_eq!(r2.crashed_at_step, Some(1), "r1={r1:?} r2={r2:?}");
    assert!(harness.tree().hits() >= 1);
}

#[test]
fn snapshot_save_load_and_tamper_detection() {
    let mut emu = setup_mini_emu();
    let dir = unique_test_dir("snap-rt");
    let tmp = dir.join("gndli_fuzz_snap_test.gndlsnp");
    save_emu_snapshot(
        &tmp,
        &mut emu,
        &[(RAM, 0x1000, X86_MAGIC_CRASH.len(), PagePerm::RX)],
    )
    .expect("save rx");

    let dec = Arc::new(MiniX86Decoder {
        info: x86_mini_info(),
    });
    let mut fresh = Emulator::new(dec, EmulatorConfig::default());
    load_emu_snapshot(&tmp, &mut fresh).expect("load rx snapshot without write fault");
    assert_eq!(fresh.get_reg("RDI").expect("rdi"), 0x2000);
    let mut check_bytes = vec![0u8; X86_MAGIC_CRASH.len()];
    fresh
        .mmu_mut()
        .read_bytes(Address::new(RAM, 0x1000), &mut check_bytes)
        .expect("read rx");
    assert_eq!(check_bytes, X86_MAGIC_CRASH);
    assert!(
        fresh
            .mmu_mut()
            .write_bytes(Address::new(RAM, 0x1000), &[0x90])
            .is_err(),
        "RX snapshot region must stay non-writable after load"
    );

    let valid = fs::read(&tmp).expect("read");
    let mut corrupt = valid.clone();
    corrupt[16] ^= 0xff;
    fs::write(&tmp, &corrupt).expect("write corrupt");
    assert!(load_emu_snapshot(&tmp, &mut fresh).is_err());

    let mut trailing = valid[..valid.len() - 32].to_vec();
    trailing.push(0x99);
    let tag = blake3::hash(&trailing);
    trailing.extend_from_slice(tag.as_bytes());
    fs::write(&tmp, &trailing).expect("write trailing");
    assert!(load_emu_snapshot(&tmp, &mut fresh).is_err());

    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn stdfuzzer_finds_real_sleigh_x86_64_magic_crash_when_specs_present() {
    let Some(sleigh_dir) = crate::cli::resolve_processors_dir() else {
        return;
    };
    let mut reg = gndli_sleigh::LanguageRegistry::new();
    let _ = reg.scan_processors_dir(&sleigh_dir).expect("scan sleigh"); // HYGIENE: discovered language count unused in test
    let isa = Arc::new(
        reg.load_language("x86:LE:64:default", Some("gcc"))
            .expect("load x86_64"),
    );
    let mut emu = Emulator::from_compiled_isa(isa);
    let sp = emu.isa_info().default_space;
    emu.mmu_mut()
        .map_range(
            Address::new(sp, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .map_range(
            Address::new(sp, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map input");
    emu.mmu_mut()
        .write_bytes(Address::new(sp, 0x1000), X86_MAGIC_CRASH)
        .expect("write code");
    emu.set_pc(Address::new(sp, 0x1000));
    emu.set_reg("RDI", 0x2000).expect("set rdi");

    let cfg = FuzzStrategyConfig {
        seed: 0x9988_7766,
        max_iters: 20_000,
        max_insns: 64,
        map_size: 4_096,
        cmplog_capacity: 64,
        input_max_len: 8,
        stop_on_first_crash: true,
        ..FuzzStrategyConfig::default()
    };
    let report =
        run_fuzzer(&mut emu, default_target(8), &[b"AA".to_vec()], &cfg).expect("sleigh fuzz");
    assert!(report.crashes >= 1, "expected crash, got {report:?}");
    assert!(
        report.crashing_inputs.iter().any(|b| b.starts_with(b"G!")),
        "expected \"G!\", got {:?}",
        report.crashing_inputs
    );
    assert!(
        report.elapsed_ms < 2_000,
        "fuzzing took {}ms (execs={})",
        report.elapsed_ms,
        report.executions
    );
}

#[test]
fn cached_corpus_sancov_8bit_cmin_tmin_and_cold_start_replay() {
    let mut emu = setup_mini_emu();
    let root_snap = emu.snapshot();
    let target = default_target(16);

    let cdir = unique_test_dir("cached");
    let cfg = FuzzStrategyConfig {
        corpus_dir: Some(cdir.clone()),
        use_cached_corpus: true,
        cached_corpus_size: 16,
        max_iters: 32,
        max_insns: 64,
        map_size: 1_024,
        input_max_len: 16,
        ..FuzzStrategyConfig::default()
    };
    let rep = run_fuzzer(&mut emu, target.clone(), &[b"AA".to_vec()], &cfg).expect("cached");
    assert!(rep.executions >= 1);
    assert_eq!(rep.sancov_8bit_edges, None);
    let _rm = fs::remove_dir_all(&cdir);

    let obs = gndli_fuzz::build_sancov_8bit_observer("sancov", vec![vec![0u8; 64], vec![0u8; 64]]);
    assert_eq!(libafl_bolts::HasLen::len(&obs), 128);

    emu.restore(&root_snap);
    let cmin = gndli_fuzz::cmin_on_emulator(
        &mut emu,
        target.clone(),
        64,
        &[b"AAAAAAAA".to_vec(), b"AA".to_vec(), b"G!".to_vec()],
    )
    .expect("cmin");
    assert!(cmin.kept_count <= 2);

    emu.restore(&root_snap);
    let tmin =
        gndli_fuzz::tmin_crash_on_emulator(&mut emu, target, 64, b"G!zzzzzzzz", 256).expect("tmin");
    assert_eq!(tmin.minimized, b"G!");

    let trace_crash = trace_from_messages([
        (ChannelId::Socket(0), vec![b'G']),
        (ChannelId::Socket(1), vec![b'!']),
    ]);
    let cold = gndli_fuzz::cold_start_replay_trace(
        &root_snap,
        &mut emu,
        &trace_crash,
        64,
        |e, ch, data| {
            e.set_pc(Address::new(RAM, 0x1000));
            let off = match ch {
                ChannelId::Socket(0) => 0x2000,
                _ => 0x2001,
            };
            if let Some(&b) = data.first() {
                e.mmu_mut()
                    .write_bytes(Address::new(RAM, off), &[b])
                    .map_err(|f| gndli_fuzz::FuzzError::Stateful(f.to_string()))?;
            }
            Ok(())
        },
    )
    .expect("cold replay");
    assert!(cold.reproduced);
    assert_eq!(cold.messages_executed, 2);
    assert_eq!(cold.crashed_at_step, Some(1));
}

#[test]
fn parse_cli_nautilus_grammar_and_lua_flags() {
    let parsed = parse_cli(argv(&[
        "gndli-fuzz",
        "--raw-hex",
        "90",
        "--input-at",
        "0x2000",
        "--grammar",
        "expr.json",
        "--grammar-depth",
        "12",
        "--grammar-seeds",
        "24",
    ]))
    .expect("parse nautilus flags");
    assert!(parsed.cfg.enable_nautilus);
    assert_eq!(
        parsed.cfg.grammar_file.as_deref(),
        Some(Path::new("expr.json"))
    );
    assert_eq!(parsed.cfg.grammar_depth, 12);
    assert_eq!(parsed.cfg.grammar_seeds, 24);
    assert!(validate_cli(&parsed).is_ok());

    let inline = parse_cli(argv(&[
        "gndli-fuzz",
        "--nautilus",
        "inline.json",
        "--raw-hex",
        "90",
    ]))
    .expect("parse inline nautilus path");
    assert!(inline.cfg.enable_nautilus);
    assert_eq!(
        inline.cfg.grammar_file.as_deref(),
        Some(Path::new("inline.json"))
    );
    assert!(validate_cli(&inline).is_ok());

    let only_flag =
        parse_cli(argv(&["gndli-fuzz", "--nautilus", "--grammar-depth", "0"])).expect("parse");
    assert!(only_flag.cfg.enable_nautilus);
    assert!(only_flag.cfg.grammar_file.is_none());
    assert!(validate_cli(&only_flag).is_err());

    let lua_args = parse_cli(argv(&[
        "gndli-fuzz",
        "--lua-mutator",
        "mut.lua",
        "--lua-max-fuel",
        "50000",
    ]))
    .expect("parse lua flags");
    assert_eq!(
        lua_args.cfg.lua_mutator.as_deref(),
        Some(Path::new("mut.lua"))
    );
    assert_eq!(lua_args.cfg.lua_max_fuel, 50_000);
    #[cfg(feature = "lua")]
    assert!(validate_cli(&lua_args).is_ok());
    #[cfg(not(feature = "lua"))]
    assert!(validate_cli(&lua_args).is_err());
}

#[test]
fn unsupported_flags_fail_closed_in_cli_validation() {
    for case in [
        &["gndli-fuzz", "--fuzztruction-net"][..],
        &["gndli-fuzz", "--fault-rate-bps", "0"][..],
        &["gndli-fuzz", "--fault-rate-bps", "500"][..],
        &["gndli-fuzz", "--launcher", "--cores", "0,0"][..],
        &["gndli-fuzz", "--launcher", "--broker-port", "0"][..],
        &["gndli-fuzz", "--secure", "--jit"][..],
        &["gndli-fuzz", "--secure", "--lua-mutator", "m.lua"][..],
        &["gndli-fuzz", "--secure", "--launcher"][..],
        &["gndli-fuzz", "--secure", "--cores", "0"][..],
        &["gndli-fuzz", "--secure", "--broker-port", "1400"][..],
    ] {
        let parsed = parse_cli(argv(case)).expect("parse flag");
        assert!(
            validate_cli(&parsed).is_err(),
            "expected fail-closed validation for {case:?}"
        );
    }

    // Strict monotonic --secure boolean parsing.
    assert!(parse_cli(argv(&["gndli-fuzz", "--secure=1"])).is_err());
    assert!(parse_cli(argv(&["gndli-fuzz", "--secure=yes"])).is_err());
    assert!(parse_cli(argv(&["gndli-fuzz", "--secure", "--secure=false"])).is_err());
    let sec_false = parse_cli(argv(&["gndli-fuzz", "--secure=false"])).expect("secure=false");
    assert!(!sec_false.cfg.secure);
    let sec_true = parse_cli(argv(&["gndli-fuzz", "--secure=true"])).expect("secure=true");
    assert!(sec_true.cfg.secure);
    assert!(validate_cli(&sec_true).is_ok());

    // Wired flags validate cleanly in CLI.
    for ok_case in [
        &["gndli-fuzz", "--sancov-8bit"][..],
        &["gndli-fuzz", "--secure", "--sancov-8bit"][..],
        &["gndli-fuzz", "--launcher"][..],
        &["gndli-fuzz", "--launcher", "--cores", "0"][..],
        &[
            "gndli-fuzz",
            "--launcher",
            "--cores",
            "0-1",
            "--broker-port",
            "1444",
        ][..],
        &["gndli-fuzz", "--cores", "0"][..],
        &["gndli-fuzz", "--broker-port", "1445"][..],
    ] {
        let parsed = parse_cli(argv(ok_case)).expect("parse ok flag");
        assert!(
            validate_cli(&parsed).is_ok(),
            "expected valid CLI config for {ok_case:?}"
        );
    }
}

#[test]
fn sancov_8bit_live_multimap_observer_finds_magic_crash() {
    let mut emu = setup_mini_emu();
    let cfg = FuzzStrategyConfig {
        enable_calibration: true,
        enable_cmplog: true,
        enable_colorization: false,
        enable_tokens: true,
        enable_splice: true,
        enable_jit: false,
        enable_sancov_8bit: true,
        secure: true,
        seed: 0x1234_5678,
        max_iters: 20_000,
        max_insns: 64,
        map_size: 4_096,
        cmplog_capacity: 64,
        input_max_len: 8,
        stop_on_first_crash: true,
        ..FuzzStrategyConfig::default()
    };

    let report =
        run_fuzzer(&mut emu, default_target(8), &[b"AA".to_vec()], &cfg).expect("sancov fuzz");
    assert!(
        report.crashes >= 1,
        "expected sancov-8bit run to find crash, got {report:?}"
    );
    assert!(
        report.crashing_inputs.iter().any(|b| b.starts_with(b"G!")),
        "expected crashing input starting with \"G!\", got {:?}",
        report.crashing_inputs
    );
    assert_eq!(
        report.sancov_8bit_edges,
        Some(report.unique_edges),
        "expected sancov_8bit_edges to report observed 8-bit edges"
    );
    assert!(report.unique_edges > 0);
}

#[test]
fn resolve_processors_dir_falls_back_to_ghidra_sla_dir() {
    assert_eq!(resolve_processors_dir_from(None, None), None);
    assert_eq!(
        resolve_processors_dir_from(Some(OsString::new()), Some(OsString::new())),
        None
    );
    assert_eq!(
        resolve_processors_dir_from(None, Some(OsString::from("/opt/ghidra/Processors"))),
        Some(PathBuf::from("/opt/ghidra/Processors"))
    );
    assert_eq!(
        resolve_processors_dir_from(
            Some(OsString::new()),
            Some(OsString::from("/opt/ghidra/Processors"))
        ),
        Some(PathBuf::from("/opt/ghidra/Processors"))
    );
    assert_eq!(
        resolve_processors_dir_from(
            Some(OsString::from("/opt/sleigh")),
            Some(OsString::from("/opt/ghidra/Processors"))
        ),
        Some(PathBuf::from("/opt/sleigh"))
    );
}

#[test]
fn nautilus_live_stage_runs_during_fuzz_loop() {
    let dir = unique_test_dir("nautilus-live");
    let gram_path = dir.join("magic.json");
    let gram_json = r#"[
        ["S", "G{T}"],
        ["T", "a"],
        ["T", "b"],
        ["T", "c"],
        ["T", "d"],
        ["T", "e"],
        ["T", "f"],
        ["T", "g"],
        ["T", "!"]
    ]"#;
    fs::write(&gram_path, gram_json).expect("write grammar");
    let grammar = NautilusGrammar::from_json_file(4, &gram_path).expect("load grammar");

    // Pick a deterministic seed whose single initial generated tree is NOT "G!",
    // proving the live `NautilusBytesMutator` stage (not pre-run seeding) hits "G!".
    let seed = (1u64..1_000)
        .find(|&s| {
            let trees = grammar.generate_inputs(1, s).expect("gen");
            trees.iter().all(|t| grammar.unparse(t) != b"G!")
        })
        .expect("seed producing non-crash initial grammar tree");

    let mut emu = setup_mini_emu();
    let cfg = FuzzStrategyConfig {
        enable_calibration: false,
        enable_cmplog: false,
        enable_colorization: false,
        enable_tokens: false,
        enable_splice: false,
        enable_nautilus: true,
        grammar_file: Some(gram_path),
        grammar_depth: 4,
        grammar_seeds: 1,
        seed,
        max_iters: 128,
        max_insns: 64,
        map_size: 1_024,
        input_max_len: 8,
        stop_on_first_crash: true,
        ..FuzzStrategyConfig::default()
    };
    let report =
        run_fuzzer(&mut emu, default_target(8), &[b"AA".to_vec()], &cfg).expect("nautilus run");
    assert!(
        report.crashes >= 1 && report.crashing_inputs.iter().any(|b| b == b"G!"),
        "expected live Nautilus stage to mutate into \"G!\", got {report:?}"
    );
    let _rm = fs::remove_dir_all(&dir);
}

#[cfg(feature = "lua")]
#[test]
fn lua_mutator_live_stage_runs_and_rejects_symlink() {
    let dir = unique_test_dir("lua-live");
    let script = dir.join("magic.lua");
    fs::write(
        &script,
        r#"
        return function(buf, max_size)
            if max_size >= 2 then
                return "G!"
            end
            return buf
        end
        "#,
    )
    .expect("write lua");

    let mut emu = setup_mini_emu();
    let cfg = FuzzStrategyConfig {
        enable_calibration: false,
        enable_cmplog: false,
        enable_colorization: false,
        enable_tokens: false,
        enable_splice: false,
        lua_mutator: Some(script.clone()),
        seed: 7,
        max_iters: 16,
        max_insns: 64,
        map_size: 1_024,
        input_max_len: 8,
        stop_on_first_crash: true,
        ..FuzzStrategyConfig::default()
    };
    let report = run_fuzzer(&mut emu, default_target(8), &[b"AA".to_vec()], &cfg).expect("lua run");
    assert!(
        report.crashes >= 1 && report.crashing_inputs.iter().any(|b| b == b"G!"),
        "expected live CitLuaMutator stage to emit \"G!\", got {report:?}"
    );

    #[cfg(unix)]
    {
        let link = dir.join("link.lua");
        std::os::unix::fs::symlink(&script, &link).expect("symlink");
        let mut sym_cfg = cfg;
        sym_cfg.lua_mutator = Some(link);
        assert!(run_fuzzer(&mut emu, default_target(8), &[b"AA".to_vec()], &sym_cfg).is_err());
    }
    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn empty_tokens_skips_token_stage_deterministically() {
    let mut base = FuzzStrategyConfig {
        enable_calibration: false,
        enable_cmplog: false,
        enable_colorization: false,
        enable_tokens: false,
        enable_splice: false,
        seed: 0x55aa,
        max_iters: 25,
        max_insns: 64,
        map_size: 1_024,
        input_max_len: 8,
        ..FuzzStrategyConfig::default()
    };
    let mut emu_off = setup_mini_emu();
    let rep_off =
        run_fuzzer(&mut emu_off, default_target(8), &[b"AA".to_vec()], &base).expect("off");

    base.enable_tokens = true;
    base.tokens = vec![Vec::new()];
    let mut emu_empty = setup_mini_emu();
    let rep_empty =
        run_fuzzer(&mut emu_empty, default_target(8), &[b"AA".to_vec()], &base).expect("empty");

    assert_eq!(rep_off.executions, rep_empty.executions);
    assert_eq!(rep_off.corpus_size, rep_empty.corpus_size);
    assert_eq!(rep_off.unique_edges, rep_empty.unique_edges);
    assert_eq!(rep_off.crashes, rep_empty.crashes);
}
