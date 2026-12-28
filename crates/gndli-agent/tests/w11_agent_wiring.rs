// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-11 integration tests for `gndli-agent` MCP `patch`, `source` `path_remap`,
//! `MiniAssembler::assemble_verified`, `EmuRunRequest` `argv`/`envp`, and `TypeSpec`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use gndli_agent::{
    EmuRunRequest, McpProfile, McpServer, ProjectSession, SandboxMode, TypeSpec, encode_hex,
};
use gndli_core::ArchId;
use gndli_loader::pe_checksum;
use serde_json::{Value, json};

fn call_tool(srv: &mut McpServer, id: u64, name: &str, args: Value) -> (Value, bool) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let raw = srv
        .handle_request_str(&req.to_string())
        .expect("json-rpc response");
    let resp: Value = serde_json::from_str(&raw).expect("valid json");
    let is_err = resp["result"]["isError"].as_bool().unwrap_or(false);
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("{}");
    let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()));
    (parsed, is_err)
}

fn minimal_elf64_x86_64(code: &[u8]) -> Vec<u8> {
    let hdr_len = 64 + 56;
    let mut elf = vec![0u8; hdr_len + code.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&62u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&0x0040_0078u64.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    elf[64..68].copy_from_slice(&1u32.to_le_bytes());
    elf[68..72].copy_from_slice(&5u32.to_le_bytes());
    elf[80..88].copy_from_slice(&0x0040_0000u64.to_le_bytes());
    elf[88..96].copy_from_slice(&0x0040_0000u64.to_le_bytes());
    let len = elf.len() as u64;
    elf[96..104].copy_from_slice(&len.to_le_bytes());
    elf[104..112].copy_from_slice(&len.to_le_bytes());
    elf[112..120].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[hdr_len..].copy_from_slice(code);
    elf
}

fn minimal_pe32_plus() -> Vec<u8> {
    let mut pe = vec![0u8; 0x400];
    pe[0..2].copy_from_slice(b"MZ");
    let pe_off = 0x80usize;
    pe[0x3c..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
    pe[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
    // COFF header: Machine=AMD64, NumberOfSections=1, SizeOfOptionalHeader=0xf0
    pe[pe_off + 4..pe_off + 6].copy_from_slice(&0x8664u16.to_le_bytes());
    pe[pe_off + 6..pe_off + 8].copy_from_slice(&1u16.to_le_bytes());
    pe[pe_off + 20..pe_off + 22].copy_from_slice(&0xf0u16.to_le_bytes());
    let opt = pe_off + 24;
    pe[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes()); // PE32+
    pe[opt + 24..opt + 32].copy_from_slice(&0x0001_4000_0000u64.to_le_bytes()); // ImageBase
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    pe[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
    // Fake SECURITY data directory (index 4 at opt + 112 + 32) to verify Authenticode stripping.
    let sec_dir = opt + 112 + 4 * 8;
    pe[sec_dir..sec_dir + 4].copy_from_slice(&0x300u32.to_le_bytes());
    pe[sec_dir + 4..sec_dir + 8].copy_from_slice(&0x20u32.to_le_bytes());
    // Section header `.text` at opt + 0xf0
    let sh = opt + 0xf0;
    pe[sh..sh + 5].copy_from_slice(b".text");
    pe[sh + 8..sh + 12].copy_from_slice(&0x100u32.to_le_bytes()); // VirtualSize
    pe[sh + 12..sh + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
    pe[sh + 16..sh + 20].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfRawData
    pe[sh + 20..sh + 24].copy_from_slice(&0x200u32.to_le_bytes()); // PointerToRawData
    pe[sh + 36..sh + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // RX code
    pe
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gndli_w11_agent_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

#[test]
fn mcp_patch_preview_pe_fixup_apply_inject_detour_nop_and_strict_va() {
    let mut srv = McpServer::new().with_profile(McpProfile::V2Compact);

    // PE preview updates checksum and strips Authenticode SECURITY directory.
    let pe = minimal_pe32_plus();
    let cksum_off = 0x80 + 24 + 64;
    let (prev, err) = call_tool(
        &mut srv,
        1,
        "patch",
        json!({
            "action": "preview",
            "orig_hex": encode_hex(&pe),
            "patch_hex": "90c3",
            "va": "0x140001000",
            "include_ips": true,
            "expected_blake3": blake3::hash(&pe).to_hex().to_string(),
            "compact": false,
        }),
    );
    assert!(!err, "pe preview failed: {prev}");
    assert_eq!(prev["pe_checksum_updated"], true);
    assert_eq!(prev["offset"], 0x200);
    let patched_pe = gndli_agent::decode_hex(prev["hex"].as_str().unwrap()).unwrap();
    let stored_cksum = u32::from_le_bytes(patched_pe[cksum_off..cksum_off + 4].try_into().unwrap());
    assert_eq!(stored_cksum, pe_checksum(&patched_pe, cksum_off));
    let sec_dir = 0x80 + 24 + 112 + 4 * 8;
    assert_eq!(&patched_pe[sec_dir..sec_dir + 8], &[0u8; 8]);
    assert!(!prev["warnings"].as_array().unwrap().is_empty());

    // Round-trip both BPS and IPS via `patch.apply`.
    for (field, fmt) in [("bps_hex", "bps"), ("ips_hex", "ips")] {
        let (app, err) = call_tool(
            &mut srv,
            2,
            "patch",
            json!({
                "action": "apply",
                "orig_hex": encode_hex(&pe),
                "delta_hex": prev[field],
            }),
        );
        assert!(!err, "apply {fmt} failed: {app}");
        assert_eq!(app["delta_format"], fmt);
        assert_eq!(app["blake3"], prev["blake3"]);
    }

    // Strict VA rejects unmapped ELF VA `< len` (no silent fallback to file offset).
    let elf = minimal_elf64_x86_64(&[0x90; 16]);
    let (_bad, err) = call_tool(
        &mut srv,
        3,
        "patch",
        json!({
            "action": "preview",
            "orig_hex": encode_hex(&elf),
            "patch_hex": "cc",
            "va": "0x10",
        }),
    );
    assert!(err, "unmapped ELF VA 0x10 must be rejected");

    // `expected_blake3` mismatch fails closed.
    let (_bad_b3, err) = call_tool(
        &mut srv,
        4,
        "patch",
        json!({
            "action": "preview",
            "orig_hex": "001122",
            "patch_hex": "aa",
            "offset": 1,
            "expected_blake3": "0".repeat(64),
        }),
    );
    assert!(err);

    // `patch.inject` appends a segment to ELF.
    let (inj, err) = call_tool(
        &mut srv,
        5,
        "patch",
        json!({
            "action": "inject",
            "orig_hex": encode_hex(&elf),
            "section_name": ".gndli",
            "payload_hex": "9090c3",
            "perms": "rx",
        }),
    );
    assert!(!err, "inject failed: {inj}");
    assert_eq!(inj["payload_len"], 3);
    assert!(inj["total_len"].as_u64().unwrap() > elf.len() as u64);

    // `patch.detour` and `patch.nop`.
    let (det, err) = call_tool(
        &mut srv,
        6,
        "patch",
        json!({
            "action": "detour",
            "arch": "x86_64",
            "from_va": "0x401000",
            "to_va": "0x401010",
        }),
    );
    assert!(!err, "detour failed: {det}");
    assert_eq!(det["hex"], "e90b000000");

    let (nop, err) = call_tool(
        &mut srv,
        7,
        "patch",
        json!({
            "action": "nop",
            "arch": "aarch64",
            "nop_len": 8,
        }),
    );
    assert!(!err, "nop failed: {nop}");
    assert_eq!(nop["hex"], "1f2003d51f2003d5");

    // Strict allowlist rejects all host-path and unknown keys (M9).
    for key in [
        "out",
        "output",
        "out_path",
        "path",
        "bps_out",
        "ips_out",
        "backup",
        "payload_file",
        "file",
        "patch_file",
        "sleigh_dir",
        "cache_dir",
        "dest",
        "unknown_extra",
    ] {
        let mut args = serde_json::Map::new();
        args.insert("action".into(), json!("nop"));
        args.insert("arch".into(), json!("x86_64"));
        args.insert("nop_len".into(), json!(1));
        args.insert(key.into(), json!("/tmp/forbidden"));
        let (_r, err) = call_tool(&mut srv, 8, "patch", Value::Object(args));
        assert!(err, "key `{key}` must be rejected on MCP patch");
    }

    // M4: MCP amplification bombs rejected before allocation.
    let (_bomb_grow, err) = call_tool(
        &mut srv,
        9,
        "patch",
        json!({
            "action": "preview",
            "orig_hex": "00",
            "patch_hex": "01",
            "offset": 268_435_455u64,
            "patch_mode": "grow-segment",
        }),
    );
    assert!(err, "grow-segment bomb must be rejected");
    let ips_bomb = b"PATCH\xff\xff\xff\x00\x00\xff\xff\x00EOF";
    let (_bomb_ips, err) = call_tool(
        &mut srv,
        10,
        "patch",
        json!({"action": "apply", "orig_hex": "", "delta_hex": encode_hex(ips_bomb)}),
    );
    assert!(err, "IPS bomb must be rejected");
    let mut bps_bomb = b"BPS1\x80".to_vec();
    let mut n = 268_435_456u64;
    loop {
        let x = (n & 0x7f) as u8;
        n >>= 7;
        if n == 0 {
            bps_bomb.push(0x80 | x);
            break;
        }
        bps_bomb.push(x);
        n -= 1;
    }
    bps_bomb.extend_from_slice(&[0u8; 12]);
    let (bomb_bps, err) = call_tool(
        &mut srv,
        11,
        "patch",
        json!({"action": "apply", "orig_hex": "", "delta_hex": encode_hex(&bps_bomb)}),
    );
    assert!(
        err && bomb_bps.to_string().contains("exceeds limit"),
        "{bomb_bps}"
    );

    // M8 + m12 + m14: strict JSON typing, non-string `expected_blake3`, and strict 64-hex digest.
    for bad_b3 in [
        json!(12345),
        json!(true),
        json!([]),
        json!(format!("0x{}", "0".repeat(64))),
        json!(format!("{} {}", "0".repeat(32), "0".repeat(32))),
    ] {
        let (_r, err) = call_tool(
            &mut srv,
            12,
            "patch",
            json!({"action": "preview", "orig_hex": "0011", "patch_hex": "aa", "offset": 0, "expected_blake3": bad_b3}),
        );
        assert!(err, "bad expected_blake3 {bad_b3} must fail closed");
    }
    let (_r, err) = call_tool(&mut srv, 13, "patch", json!({"action": 123}));
    assert!(err, "non-string action must fail");
    let (_r, err) = call_tool(
        &mut srv,
        14,
        "patch",
        json!({"action": "nop", "arch": "x86_64", "nop_len": -1}),
    );
    assert!(err);
    let (_r, err) = call_tool(
        &mut srv,
        15,
        "patch",
        json!({"action": "nop", "arch": "x86_64", "nop_len": 65_537}),
    );
    assert!(err);
    let (_r, err) = call_tool(
        &mut srv,
        16,
        "patch",
        json!({"action": "preview", "orig_hex": "00", "patch_hex": "01", "offset": 0, "va": "0x0"}),
    );
    assert!(err, "va + offset conflict must fail");
    let (_r, err) = call_tool(
        &mut srv,
        17,
        "patch",
        json!({"action": "preview", "orig_hex": "00", "patch_hex": "01", "patch_mode": 99}),
    );
    assert!(err, "non-string patch_mode must fail");

    // M11: `patch.apply` rejects `fat_slice`.
    let (_r, err) = call_tool(
        &mut srv,
        18,
        "patch",
        json!({"action": "apply", "orig_hex": encode_hex(&pe), "delta_hex": prev["ips_hex"], "fat_slice": 0}),
    );
    assert!(err, "patch.apply must reject fat_slice");

    // m13: truncated 68-B PE without optional header checksum field reports `pe_checksum_updated: false`.
    let mut tiny_pe = vec![0u8; 68];
    tiny_pe[0..2].copy_from_slice(b"MZ");
    tiny_pe[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    tiny_pe[0x40..0x44].copy_from_slice(b"PE\0\0");
    let (tp, err) = call_tool(
        &mut srv,
        19,
        "patch",
        json!({"action": "preview", "orig_hex": encode_hex(&tiny_pe), "patch_hex": "01", "offset": 2, "compact": false}),
    );
    assert!(!err, "{tp}");
    assert_eq!(tp["pe_checksum_updated"], false);

    // m15: `patch.inject` on PE with SECURITY dir surfaces `warnings`.
    let (pe_inj, err) = call_tool(
        &mut srv,
        20,
        "patch",
        json!({
            "action": "inject",
            "orig_hex": encode_hex(&pe),
            "section_name": ".gndli",
            "payload_hex": "90c3",
            "perms": "rx",
            "compact": false,
        }),
    );
    assert!(!err, "pe inject failed: {pe_inj}");
    assert!(pe_inj["warnings"].is_array(), "{pe_inj}");

    // M7: `resolve_patch_offset_strict` allows `end > slice.size` under `GrowSegment` only.
    let mut thin = vec![0u8; 0x1000];
    thin[0..4].copy_from_slice(&0xfeed_facfu32.to_le_bytes()); // MH_MAGIC_64
    thin[4..8].copy_from_slice(&0x0100_0007u32.to_le_bytes()); // CPU_TYPE_X86_64
    thin[8..12].copy_from_slice(&3u32.to_le_bytes());
    thin[12..16].copy_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    let mut thin_arm = thin.clone();
    thin_arm[4..8].copy_from_slice(&0x0100_000cu32.to_le_bytes()); // CPU_TYPE_ARM64
    thin_arm[8..12].copy_from_slice(&0u32.to_le_bytes());
    let fat = gndli_loader::repack_macho_fat(
        &[
            (
                gndli_loader::MachoFatSlice {
                    cputype: 0x0100_0007,
                    cpusubtype: 3,
                    offset: 0,
                    size: thin.len() as u64,
                    align_log2: 12,
                    reserved: 0,
                },
                thin.as_slice(),
            ),
            (
                gndli_loader::MachoFatSlice {
                    cputype: 0x0100_000c,
                    cpusubtype: 0,
                    offset: 0,
                    size: thin_arm.len() as u64,
                    align_log2: 12,
                    reserved: 0,
                },
                thin_arm.as_slice(),
            ),
        ],
        false,
    )
    .expect("repack fat");
    assert!(
        gndli_agent::resolve_patch_offset_strict(
            &fat,
            0x1000,
            2,
            true,
            Some(0),
            gndli_loader::PatchMode::InPlace,
        )
        .is_err()
    );
    let grow_off = gndli_agent::resolve_patch_offset_strict(
        &fat,
        0x1000,
        2,
        true,
        Some(0),
        gndli_loader::PatchMode::GrowSegment,
    )
    .expect("grow-segment fat_slice offset");
    assert_eq!(grow_off, 0x2000);

    // M9: MCP `patch.asm` `verify: true` with missing SLEIGH dir fails closed and redacts host path.
    let secret_dir = PathBuf::from("/tmp/gndli_secret_nonexistent_sla_9999");
    let ws = gndli_agent::AgentWorkspace::with_paths(Some(secret_dir), None);
    let mut bad_srv = McpServer::with_workspace(ws).with_profile(McpProfile::V2Compact);
    let (asm_err, err) = call_tool(
        &mut bad_srv,
        21,
        "patch",
        json!({"action": "asm", "arch": "x86_64", "insn": "nop", "verify": true}),
    );
    assert!(err);
    assert!(
        !asm_err
            .to_string()
            .contains("gndli_secret_nonexistent_sla_9999"),
        "host path leaked: {asm_err}"
    );
}

#[test]
fn mcp_source_mount_parses_and_validates_path_remap_and_exclude_roles() {
    let dir = temp_dir("src");
    let src_root = dir.join("tree");
    fs::create_dir_all(src_root.join("sub")).unwrap();
    fs::write(src_root.join("sub/a.c"), "int f(void) { return 0; }\n").unwrap();

    let mut srv = McpServer::new().with_profile(McpProfile::V2Compact);
    let elf = minimal_elf64_x86_64(&[0xc3]);
    let (_l, err) = call_tool(
        &mut srv,
        1,
        "project",
        json!({"action": "load", "hex": encode_hex(&elf), "auto_isa": false}),
    );
    assert!(!err);

    let (mounted, err) = call_tool(
        &mut srv,
        2,
        "source",
        json!({
            "action": "mount",
            "id": "m1",
            "root": src_root.to_str().unwrap(),
            "role": "first_party",
            "path_remap": [
                ["/build/src", "sub"],
                {"from": "/ci/root", "to": "."}
            ],
            "compact": false,
        }),
    );
    assert!(!err, "mount failed: {mounted}");
    let remaps = mounted["mounted"]["path_remap"].as_array().unwrap();
    assert_eq!(remaps.len(), 2);

    // Traversal in `path_remap` is rejected by `SourceMountRegistry::mount`.
    let (_bad, err) = call_tool(
        &mut srv,
        3,
        "source",
        json!({
            "action": "mount",
            "id": "m_bad",
            "root": src_root.to_str().unwrap(),
            "path_remap": [["/build", "../escape"]],
        }),
    );
    assert!(err, "traversal remap must fail");

    // Unknown object key in `path_remap` is rejected.
    let (_bad2, err) = call_tool(
        &mut srv,
        4,
        "source",
        json!({
            "action": "mount",
            "id": "m_bad2",
            "root": src_root.to_str().unwrap(),
            "path_remap": [{"from": "/a", "to": ".", "extra": 1}],
        }),
    );
    assert!(err);

    // `source.audit` also validates `path_remap` (no longer hardcoded `Vec::new()`).
    let (_bad_audit, err) = call_tool(
        &mut srv,
        5,
        "source",
        json!({
            "action": "audit",
            "root": src_root.to_str().unwrap(),
            "path_remap": [["/build", "../escape"]],
        }),
    );
    assert!(err);

    // `source.audit` also validates `path_remap` even when `role` is excluded (m10).
    let (_bad_audit_excl, err) = call_tool(
        &mut srv,
        7,
        "source",
        json!({
            "action": "audit",
            "root": src_root.to_str().unwrap(),
            "role": "first_party",
            "exclude_roles": ["first_party"],
            "path_remap": [["/build", "../escape"]],
        }),
    );
    assert!(err, "excluded-role audit must still validate path_remap");

    // Duplicate `from` prefix and non-string `exclude_role` are rejected.
    let (_dup, err) = call_tool(
        &mut srv,
        8,
        "source",
        json!({
            "action": "mount",
            "id": "m_dup",
            "root": src_root.to_str().unwrap(),
            "path_remap": [["/b", "sub"], ["/b", "."]],
        }),
    );
    assert!(err, "duplicate from prefix must fail");
    let (_bad_role, err) = call_tool(
        &mut srv,
        9,
        "source",
        json!({"action": "list", "exclude_role": 42}),
    );
    assert!(err);

    // `exclude_roles` array filters `source.list`.
    let (listed, err) = call_tool(
        &mut srv,
        6,
        "source",
        json!({"action": "list", "exclude_roles": ["first_party"], "compact": false}),
    );
    assert!(!err);
    assert_eq!(listed["count"], 0);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn types_parse_rejects_removed_pointer_alias() {
    let ok: TypeSpec =
        serde_json::from_value(json!({"kind": "ptr", "pointee": "int"})).expect("ptr accepted");
    assert!(matches!(ok, TypeSpec::Object(_)));
    let bad = serde_json::from_value::<TypeSpec>(json!({"kind": "pointer", "pointee": "int"}));
    assert!(bad.is_err(), "duplicate `pointer` alias should be removed");
}

#[test]
fn assemble_verified_and_emu_argv_envp_with_sleigh() {
    let sla = std::env::var_os("GONDELI_SLEIGH_DIR")
        .or_else(|| std::env::var_os("GONDELI_GHIDRA_SLA_DIR"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let Some(sla_dir) = sla.filter(|p| p.is_dir()) else {
        return;
    };
    let dir = temp_dir("sla");
    let sess = ProjectSession::with_paths(Some(sla_dir), Some(dir.clone()));

    // Without loaded ISA and `verify = None`, returns `verified = false`.
    let unv = sess
        .assemble_insn_with_session(
            ArchId::X86_64,
            0x1000,
            "nop; ret",
            None,
            false,
            SandboxMode::Standard,
        )
        .unwrap();
    assert_eq!(unv.bytes, vec![0x90, 0xc3]);
    assert!(!unv.verified);

    // M9: With `verify = Some(true)` and `allow_cache_write = false`, verifies WITHOUT writing `.gisa`.
    let ver = sess
        .assemble_insn_with_session(
            ArchId::X86_64,
            0x1000,
            "nop; ret",
            Some(true),
            false,
            SandboxMode::Standard,
        )
        .unwrap();
    assert_eq!(ver.bytes, vec![0x90, 0xc3]);
    assert!(ver.verified);
    assert_eq!(
        fs::read_dir(&dir).unwrap().count(),
        0,
        "allow_cache_write=false must not write .gisa files"
    );

    // Now that the ISA is cached, `verify = None` verifies automatically; `Some(false)` opts out.
    let auto_ver = sess
        .assemble_insn_with_session(
            ArchId::X86_64,
            0x1000,
            "nop",
            None,
            false,
            SandboxMode::Standard,
        )
        .unwrap();
    assert!(auto_ver.verified);
    let opt_out = sess
        .assemble_insn_with_session(
            ArchId::X86_64,
            0x1000,
            "nop",
            Some(false),
            false,
            SandboxMode::Standard,
        )
        .unwrap();
    assert!(!opt_out.verified);

    // `EmuRunRequest` passes `argc` on initial stack (`mov rdi, [rsp]; mov eax, 60; syscall`).
    let code = [
        0x48, 0x8b, 0x3c, 0x24, // mov rdi, [rsp]  (argc)
        0xb8, 0x3c, 0x00, 0x00, 0x00, // mov eax, 60 (SYS_exit)
        0x0f, 0x05, // syscall
    ];
    let elf = minimal_elf64_x86_64(&code);
    sess.load_binary_bytes(&elf, &gndli_loader::LoadOptions::default(), true)
        .unwrap();
    let summary = sess
        .emu_run(EmuRunRequest {
            max_insns: 100,
            reset: true,
            argv: vec!["prog".into(), "one".into(), "two".into()],
            envp: vec!["FOO=bar".into()],
            ..EmuRunRequest::default()
        })
        .unwrap();
    assert_eq!(
        summary.exit_code,
        Some(3),
        "expected argc=3, got {summary:?}"
    );

    // Malformed envp without `=` is rejected.
    let bad_env = sess.emu_run(EmuRunRequest {
        max_insns: 10,
        reset: true,
        envp: vec!["NO_EQUALS".into()],
        ..EmuRunRequest::default()
    });
    assert!(bad_env.is_err());

    // M3: MCP `emu_run` accepts empty and whitespace-only `argv` / trailing-space `envp`.
    let mut mcp =
        McpServer::with_session(std::sync::Arc::new(sess)).with_profile(McpProfile::V2Compact);
    let (er, err) = call_tool(
        &mut mcp,
        1,
        "emu",
        json!({
            "action": "run",
            "reset": true,
            "max_insns": 100,
            "argv": ["prog", "", "  "],
            "envp": ["FOO=bar "],
        }),
    );
    assert!(!err, "MCP emu argv with empty/ws failed: {er}");
    assert_eq!(er["exit_code"], 3);
    let (bad_arr, err) = call_tool(
        &mut mcp,
        2,
        "emu",
        json!({"action": "run", "argv": "not-an-array"}),
    );
    assert!(
        err && !bad_arr.to_string().contains("register name"),
        "{bad_arr}"
    );

    fs::remove_dir_all(&dir).unwrap();
}
