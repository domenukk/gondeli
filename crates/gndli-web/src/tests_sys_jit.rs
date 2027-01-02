//! Unit and integration tests for Wave 7 `gndli-web` features:
//! `hot_isa`, `probe_binary`, `decompile_batch`, `list_functions_page`, `sys_*` full-system
//! emulation, raw binary ABI helpers, and the Wasm-in-Wasm `jit_bridge`.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{Address, ArchId};
use gndli_emu::PagePerm;
use gndli_jit::{JitExitReason, STORE_STATUS_ABORT, STORE_STATUS_OK, STORE_STATUS_SMC};
use gndli_sleigh::{CompileConfig, CompiledIsa, LanguageRegistry};
use gndli_system::{ChipId, aarch64_virt_map, cortex_m33_map};
use serde_json::{Value, json};

use crate::abi;
use crate::emu::{MAX_WEB_EMU_INSNS, WEB_EMU_STACK_SIZE};
use crate::format::{decode_hex, encode_hex};
use crate::jit_bridge::{
    JIT_TARGET_EMU, JIT_TARGET_SYS, SYNC_IN_FALLBACK_TIER0, SYNC_IN_NO_TARGET, SYNC_IN_OK,
    SYNC_IN_UNAVAILABLE,
};
use crate::tests::{ABI_TEST_LOCK, TINY_SLASPEC, call};
use crate::{MAX_WASM_ALLOC, Workbench};

const TINY_MEM_SLASPEC: &str = r#"
define endian=little;
define alignment=1;

define space ram type=ram_space size=4 default;
define space register type=register_space size=4;

define register offset=0x00 size=4 [ r0 r1 r2 sp pc ];
define register offset=0x20 size=4 [ contextreg ];

define token op8(8)
    op=(0,7)
;

:nop is op=0x00 { }

:inc_r0 is op=0x01 {
    r0 = r0 + 1;
}

:add_r0_r1 is op=0x02 {
    r0 = r0 + r1;
}

:store_r0_to_r1 is op=0x04 {
    *[ram]:4 r1 = r0;
}

:load_r2_from_r1 is op=0x05 {
    r2 = *[ram]:4 r1;
}

:jmp_r1 is op=0x06 {
    goto [r1];
}
"#;

fn call_bin(wb: &mut Workbench, op: &str, params: Value, bin: &[u8]) -> Value {
    let req = json!({ "op": op, "params": params }).to_string();
    let resp = wb.dispatch_json_with_bin(&req, Some(bin));
    serde_json::from_str(&resp).expect("dispatcher must always emit valid JSON")
}

#[test]
fn emu_constants_and_hot_isa_flags() {
    assert_eq!(WEB_EMU_STACK_SIZE, 2 * 1024 * 1024);
    assert_eq!(MAX_WEB_EMU_INSNS, 100_000_000);
    assert_eq!(MAX_WASM_ALLOC, 128 * 1024 * 1024);

    let isa = CompiledIsa::from_slaspec_str(
        "tiny.slaspec",
        TINY_SLASPEC,
        CompileConfig {
            language_id: "tiny:LE:32:default".to_string(),
            arch: Some(ArchId::Custom(7)),
            ..CompileConfig::default()
        },
    )
    .expect("compile tiny");
    let gisa = isa.to_bytes().expect("serialize gisa");

    let mut wb = Workbench::new();
    let loaded = wb.load_isa_gisa(&gisa).expect("load gisa");
    assert!(!loaded.exec_only);
    assert_eq!(loaded.addr_bits, 32);

    // `exec_only: true` via raw binary RPC.
    let loaded_exec = call_bin(
        &mut wb,
        "load_isa",
        json!({ "exec_only": true, "hot_isa": false }),
        &gisa,
    );
    assert_eq!(loaded_exec["ok"], true, "{loaded_exec}");
    assert_eq!(loaded_exec["data"]["exec_only"], true);
    assert_eq!(loaded_exec["data"]["hot_isa"], false);

    let info = call(&mut wb, "info", json!({}));
    assert_eq!(info["data"]["isa_exec_only"], true);
    assert_eq!(info["data"]["isa_hot_isa"], false);
    assert_eq!(info["data"]["isa_addr_bits"], 32);
    assert_eq!(info["data"]["sys_active"], false);
}

#[test]
fn probe_binary_formats_without_isa() {
    let wb = Workbench::new();

    // Empty input rejected.
    assert!(wb.probe_binary(&[]).is_err());

    // WebAssembly module.
    let wasm = wb.probe_binary(b"\0asm\x01\x00\x00\x00").expect("wasm");
    assert_eq!(wasm.format, "wasm");
    assert_eq!(wasm.arch, "wasm32");
    assert_eq!(wasm.bits, 32);
    assert_eq!(wasm.wasm_version, Some(1));

    // ELF64 LE x86_64.
    let mut elf_x64 = vec![0u8; 64];
    elf_x64[0..4].copy_from_slice(b"\x7fELF");
    elf_x64[4] = 2; // 64-bit
    elf_x64[5] = 1; // LE
    elf_x64[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf_x64[24..32].copy_from_slice(&0x401000u64.to_le_bytes());
    let p_x64 = wb.probe_binary(&elf_x64).expect("elf x64");
    assert_eq!(p_x64.format, "elf");
    assert_eq!(p_x64.arch, "x86_64");
    assert_eq!(p_x64.endian, "little");
    assert_eq!(p_x64.bits, 64);
    assert_eq!(p_x64.language_id.as_deref(), Some("x86:LE:64:default"));
    assert_eq!(p_x64.entry.as_deref(), Some("0x401000"));

    // ELF64 LE AArch64.
    let mut elf_a64 = vec![0u8; 64];
    elf_a64[0..4].copy_from_slice(b"\x7fELF");
    elf_a64[4] = 2;
    elf_a64[5] = 1;
    elf_a64[18..20].copy_from_slice(&183u16.to_le_bytes());
    elf_a64[24..32].copy_from_slice(&0x4008_0000u64.to_le_bytes());
    let p_a64 = wb.probe_binary(&elf_a64).expect("elf a64");
    assert_eq!(p_a64.language_id.as_deref(), Some("AARCH64:LE:64:v8A"));
    assert_eq!(p_a64.recommended_board, Some("aarch64_virt"));

    // ELF32 BE MIPS.
    let mut elf_mips = vec![0u8; 52];
    elf_mips[0..4].copy_from_slice(b"\x7fELF");
    elf_mips[4] = 1;
    elf_mips[5] = 2;
    elf_mips[18..20].copy_from_slice(&8u16.to_be_bytes());
    elf_mips[24..28].copy_from_slice(&0x0040_0100u32.to_be_bytes());
    let p_mips = wb.probe_binary(&elf_mips).expect("elf mips");
    assert_eq!(p_mips.arch, "mips32");
    assert_eq!(p_mips.endian, "big");
    assert_eq!(p_mips.bits, 32);
    assert_eq!(p_mips.language_id.as_deref(), Some("MIPS:BE:32:default"));

    // PE32+ x86_64.
    let mut pe = vec![0u8; 0x100];
    pe[0..2].copy_from_slice(b"MZ");
    pe[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    pe[0x40..0x44].copy_from_slice(b"PE\0\0");
    pe[0x44..0x46].copy_from_slice(&0x8664u16.to_le_bytes());
    pe[0x54..0x56].copy_from_slice(&0x40u16.to_le_bytes());
    pe[0x58..0x5a].copy_from_slice(&0x20bu16.to_le_bytes());
    pe[0x68..0x6c].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[0x70..0x78].copy_from_slice(&0x0001_4000_0000u64.to_le_bytes());
    let p_pe = wb.probe_binary(&pe).expect("pe");
    assert_eq!(p_pe.format, "pe");
    assert_eq!(p_pe.arch, "x86_64");
    assert_eq!(p_pe.compiler_id, Some("windows"));
    assert_eq!(p_pe.entry.as_deref(), Some("0x140001000"));

    // Mach-O 64 LE arm64 with LC_MAIN.
    let mut macho = vec![0u8; 64];
    macho[0..4].copy_from_slice(&0xcffa_edfeu32.to_be_bytes());
    macho[4..8].copy_from_slice(&0x0100_000cu32.to_le_bytes());
    macho[16..20].copy_from_slice(&1u32.to_le_bytes());
    macho[32..36].copy_from_slice(&0x8000_0028u32.to_le_bytes());
    macho[36..40].copy_from_slice(&24u32.to_le_bytes());
    macho[40..48].copy_from_slice(&0x3f00u64.to_le_bytes());
    let p_macho = wb.probe_binary(&macho).expect("macho");
    assert_eq!(p_macho.format, "macho");
    assert_eq!(p_macho.arch, "aarch64");
    assert_eq!(p_macho.language_id.as_deref(), Some("AARCH64:LE:64:v8A"));
    assert_eq!(p_macho.entry.as_deref(), Some("0x3f00"));

    // Linux ARM64 Image header.
    let mut arm64_img = vec![0u8; 0x80];
    arm64_img[0x38..0x3c].copy_from_slice(&0x644d_5241u32.to_le_bytes());
    let p_img = wb.probe_binary(&arm64_img).expect("arm64 img");
    assert_eq!(p_img.format, "linux_arm64");
    assert_eq!(p_img.recommended_board, Some("aarch64_virt"));
    assert_eq!(p_img.entry.as_deref(), Some("0x40080000"));

    // Via `dispatch_json_with_bin` and hex RPC.
    let mut wb_mut = Workbench::new();
    let rpc = call_bin(&mut wb_mut, "probe_binary", json!({}), &elf_x64);
    assert_eq!(rpc["ok"], true);
    assert_eq!(rpc["data"]["arch"], "x86_64");
    let rpc_hex = call(
        &mut wb_mut,
        "probe_binary",
        json!({ "bytes_hex": encode_hex(&elf_a64) }),
    );
    assert_eq!(rpc_hex["ok"], true);
    assert_eq!(rpc_hex["data"]["arch"], "aarch64");
}

#[test]
fn list_functions_page_and_decompile_batch() {
    let mut wb = Workbench::new();
    wb.load_isa_slaspec_named("tiny.slaspec", TINY_SLASPEC, Some(ArchId::Custom(7)), None)
        .expect("load isa");
    let code = [0x01u8, 0x03, 0x02, 0x03, 0x00, 0x03];
    let load = call_bin(
        &mut wb,
        "load_binary",
        json!({ "arch": "custom(7)", "endian": "little", "base": "0x1000", "format": "raw" }),
        &code,
    );
    assert_eq!(load["ok"], true, "{load}");
    for (addr, name) in [("0x1000", "fn_a"), ("0x1002", "fn_b"), ("0x1004", "fn_c")] {
        let s = call(
            &mut wb,
            "set_symbol",
            json!({ "addr": addr, "name": name, "kind": "function" }),
        );
        assert_eq!(s["ok"], true, "{s}");
    }

    let page1 = call(
        &mut wb,
        "list_functions_page",
        json!({ "offset": 0, "limit": 2 }),
    );
    assert_eq!(page1["ok"], true);
    assert_eq!(page1["data"]["total"], 3);
    assert_eq!(page1["data"]["items"].as_array().map(Vec::len), Some(2));
    assert_eq!(page1["data"]["next_offset"], 2);
    assert_eq!(page1["data"]["truncated"], true);

    let batch = call(
        &mut wb,
        "decompile_batch",
        json!({ "offset": 0, "limit": 2, "format": "rs" }),
    );
    assert_eq!(batch["ok"], true, "{batch}");
    assert_eq!(batch["data"]["total"], 3);
    assert_eq!(batch["data"]["succeeded"], 2);
    assert_eq!(batch["data"]["failed"], 0);
    assert_eq!(batch["data"]["next_offset"], 2);
    assert_eq!(batch["data"]["format"], "rs");

    // Policy check blocks `decompile_batch`.
    assert_eq!(
        call(&mut wb, "set_policy", json!({ "no_decompile": true }))["ok"],
        true
    );
    let denied = call(&mut wb, "decompile_batch", json!({}));
    assert_eq!(denied["ok"], false);
}

#[test]
fn sys_boot_run_simplefb_serial_input_and_snapshot() {
    let mut wb = Workbench::new();
    // Errors before boot.
    assert_eq!(call(&mut wb, "sys_run", json!({}))["ok"], false);
    assert_eq!(call(&mut wb, "sys_regs", json!({}))["ok"], false);
    assert!(wb.take_sys_frame_gdfb().is_none());

    wb.load_isa_slaspec_named(
        "tiny_mem.slaspec",
        TINY_MEM_SLASPEC,
        Some(ArchId::Aarch64),
        Some("AARCH64:LE:64:v8A"),
    )
    .expect("load isa");

    // RAM bounds validation.
    assert_eq!(
        call(
            &mut wb,
            "sys_boot",
            json!({ "board": "aarch64_virt", "ram_mb": 0, "is_raw_bin": true })
        )["ok"],
        false
    );
    assert_eq!(
        call(
            &mut wb,
            "sys_boot",
            json!({ "board": "aarch64_virt", "ram_mb": 256, "is_raw_bin": true })
        )["ok"],
        false
    );
    assert_eq!(
        call(
            &mut wb,
            "sys_boot",
            json!({ "board": "no_such_board", "is_raw_bin": true })
        )["ok"],
        false
    );

    // Stage raw 4-byte program: 4x inc_r0.
    let prog = [0x01u8, 0x01, 0x01, 0x01];
    let up = call_bin(&mut wb, "sys_upload_kernel", json!({}), &prog);
    assert_eq!(up["ok"], true, "{up}");
    assert_eq!(up["data"]["bytes"], 4);

    let fb_base = aarch64_virt_map::RAM_BASE + 0x0010_0000;
    let boot = call(
        &mut wb,
        "sys_boot",
        json!({
            "board": "aarch64_virt",
            "ram_mb": 4,
            "width": 4,
            "height": 2,
            "enable_gpu": true,
            "enable_input": true,
            "enable_simplefb": true,
            "simplefb_base": format!("0x{fb_base:x}"),
            "simplefb_format": "rgba8888",
            "is_raw_bin": true,
        }),
    );
    assert_eq!(boot["ok"], true, "{boot}");
    assert_eq!(boot["data"]["board"], "aarch64_virt");
    assert_eq!(boot["data"]["fast_priv"], true);
    assert_eq!(boot["data"]["width"], 4);
    assert_eq!(boot["data"]["height"], 2);
    assert!(boot["data"]["gpu_base"].is_string());
    assert!(boot["data"]["kbd_base"].is_string());
    assert!(boot["data"]["ptr_base"].is_string());

    // Paint a non-zero pixel into SimpleFb RAM.
    {
        let machine = wb.sys_state.machine.as_mut().expect("machine");
        let chip = machine.chip_mut(ChipId(0)).expect("chip 0");
        chip.load_phys(fb_base, &[0x11, 0x22, 0x33, 0xff])
            .expect("write pixel");
    }

    // Step 2 instructions via `max_insns`.
    let run1 = call(&mut wb, "sys_run", json!({ "max_insns": 2 }));
    assert_eq!(run1["ok"], true, "{run1}");
    assert_eq!(run1["data"]["insns"], 2);
    assert_eq!(run1["data"]["total_insns"], 2);
    assert_eq!(run1["data"]["frame_ready"], true);
    assert_eq!(run1["data"]["frame_seq"], 1);

    // Fetch raw GDFB frame (12-byte header + 4*2*4 = 32 bytes RGBA).
    let gdfb = wb.take_sys_frame_gdfb().expect("gdfb frame");
    assert_eq!(gdfb.len(), 12 + 32);
    assert_eq!(&gdfb[0..4], b"GDFB");
    assert_eq!(u32::from_le_bytes([gdfb[4], gdfb[5], gdfb[6], gdfb[7]]), 4);
    assert_eq!(
        u32::from_le_bytes([gdfb[8], gdfb[9], gdfb[10], gdfb[11]]),
        2
    );
    assert_eq!(&gdfb[12..16], &[0x11, 0x22, 0x33, 0xff]);

    // Serial RX write & VirtIO input events.
    let ser = call(&mut wb, "sys_serial_write", json!({ "text": "ls\n" }));
    assert_eq!(ser["ok"], true, "{ser}");
    assert!(ser["data"]["written"].as_u64().unwrap_or(0) >= 3);

    let key = call(
        &mut wb,
        "sys_input_key",
        json!({ "code": 30, "pressed": true }),
    );
    assert_eq!(key["ok"], true, "{key}");

    let ptr_abs = call(
        &mut wb,
        "sys_input_pointer",
        json!({ "kind": "abs", "x": 16384, "y": 8192 }),
    );
    assert_eq!(ptr_abs["ok"], true, "{ptr_abs}");
    let ptr_btn = call(
        &mut wb,
        "sys_input_pointer",
        json!({ "kind": "button", "button": 0, "pressed": true }),
    );
    assert_eq!(ptr_btn["ok"], true, "{ptr_btn}");
    let ptr_rel = call(
        &mut wb,
        "sys_input_pointer",
        json!({ "kind": 0, "dx": 5, "dy": -3, "wheel": 1 }),
    );
    assert_eq!(ptr_rel["ok"], true, "{ptr_rel}");

    // Snapshot -> take_pending_blob -> step 1 -> restore -> PC back to +2.
    let snap = call(&mut wb, "sys_snapshot", json!({}));
    assert_eq!(snap["ok"], true, "{snap}");
    assert_eq!(snap["data"]["blob_ready"], true);
    let blob = wb.take_pending_blob().expect("snapshot blob");
    assert_eq!(
        blob.len() as u64,
        snap["data"]["bytes"].as_u64().unwrap_or(0)
    );
    assert!(wb.take_pending_blob().is_none());

    let run2 = call(&mut wb, "sys_run", json!({ "max_insns": 1 }));
    assert_eq!(run2["ok"], true);
    assert_eq!(run2["data"]["frame_ready"], false);

    let regs_mid = call(&mut wb, "sys_regs", json!({}));
    assert_eq!(regs_mid["ok"], true);
    assert_eq!(
        regs_mid["data"]["pc_offset"],
        aarch64_virt_map::RAM_BASE + 3
    );

    let rest = call_bin(&mut wb, "sys_restore", json!({}), &blob);
    assert_eq!(rest["ok"], true, "{rest}");
    let regs_after = call(&mut wb, "sys_regs", json!({}));
    assert_eq!(
        regs_after["data"]["pc_offset"],
        aarch64_virt_map::RAM_BASE + 2
    );

    // Reset and stop.
    let rst = call(&mut wb, "sys_reset", json!({}));
    assert_eq!(rst["ok"], true, "{rst}");
    let stop = call(&mut wb, "sys_stop", json!({}));
    assert_eq!(stop["ok"], true, "{stop}");
    assert!(wb.sys_state.machine.is_none());
    // Staged kernel retained unless `clear_staged: true`.
    assert!(wb.sys_state.staged_kernel.is_some());
    let stop_clear = call(&mut wb, "sys_stop", json!({ "clear_staged": true }));
    assert_eq!(stop_clear["data"]["cleared_staged"], true);
    assert!(wb.sys_state.staged_kernel.is_none());
}

#[test]
fn jit_bridge_sync_compile_bailout_and_smc() {
    let mut wb = Workbench::new();
    // No emulator active -> SYNC_IN_NO_TARGET.
    assert_eq!(
        wb.jit_state
            .sync_in(JIT_TARGET_EMU, 100, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_NO_TARGET
    );
    assert_eq!(
        wb.jit_state
            .sync_in(JIT_TARGET_SYS, 100, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_NO_TARGET
    );
    assert_eq!(
        wb.jit_state
            .sync_in(99, 100, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_NO_TARGET
    );

    // sync_out without sync_in fails cleanly.
    let err_out = wb.jit_state.sync_out(&mut wb.emu_state, &mut wb.sys_state);
    assert!(err_out.is_err());

    wb.load_isa_slaspec_named(
        "tiny_mem.slaspec",
        TINY_MEM_SLASPEC,
        Some(ArchId::Custom(9)),
        None,
    )
    .expect("load isa");

    // Initialize with TTD active -> SYNC_IN_FALLBACK_TIER0.
    let init_ttd = call(
        &mut wb,
        "emu_run",
        json!({ "hex": "01010101", "base": "0x1000", "reset": true, "max_insns": 0, "record_ttd": true }),
    );
    assert_eq!(init_ttd["ok"], true, "{init_ttd}");
    assert_eq!(
        wb.jit_state
            .sync_in(JIT_TARGET_EMU, 100, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_FALLBACK_TIER0
    );

    // Re-init without TTD.
    let init = call(
        &mut wb,
        "emu_run",
        json!({ "hex": "01010101", "base": "0x1000", "reset": true, "max_insns": 0, "regs": { "r0": 10 } }),
    );
    assert_eq!(init["ok"], true, "{init}");
    let epoch0 = wb.jit_state.smc_epoch();

    assert_eq!(
        wb.jit_state
            .sync_in(JIT_TARGET_EMU, 50, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_OK
    );
    let info = wb.jit_state.info_snapshot();
    assert_eq!(info.pc_lo, 0x1000);
    assert_eq!(info.pc_hi, 0);
    assert!(info.regs_len >= 64 * 1024);

    // Compile block at 0x1000 -> produces a valid Wasm module starting with `\0asm`.
    let compiled = wb
        .jit_state
        .compile(0x1000, 0, info.ctx_w0, &mut wb.emu_state, &mut wb.sys_state)
        .expect("compile tiny block");
    assert!(compiled.starts_with(b"\0asm"), "expected wasm magic");

    // Simulate slow-path store to unmapped data page -> STORE_STATUS_ABORT, then map & write.
    let ctx_ptr = info.ctx_ptr;
    let bad_st = wb.jit_state.mem_store(
        ctx_ptr,
        0x2_0000,
        0x1234,
        4,
        &mut wb.emu_state,
        &mut wb.sys_state,
    );
    assert_eq!(bad_st, STORE_STATUS_ABORT as i32);

    // Map a RW scratch page at 0x20000 and verify store/load roundtrip.
    {
        let emu = wb.emu_state.emu.as_mut().expect("emu");
        let sp = emu.isa_info().default_space;
        emu.mmu_mut()
            .map_range(
                Address::new(sp, 0x2_0000),
                0x1000,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map data");
    }
    let ok_st = wb.jit_state.mem_store(
        ctx_ptr,
        0x2_0000,
        0x1234_5678,
        4,
        &mut wb.emu_state,
        &mut wb.sys_state,
    );
    assert_eq!(ok_st, STORE_STATUS_OK as i32);
    let ok_ld = wb
        .jit_state
        .mem_load(ctx_ptr, 0x2_0000, 4, &mut wb.emu_state, &mut wb.sys_state);
    assert_eq!(ok_ld, 0x1234_5678);

    // Writing a different byte into the compiled code page triggers SMC and bumps smc_epoch.
    let smc_st = wb.jit_state.mem_store(
        ctx_ptr,
        0x1000,
        0x00,
        1,
        &mut wb.emu_state,
        &mut wb.sys_state,
    );
    assert_eq!(smc_st, STORE_STATUS_SMC as i32);
    assert_ne!(wb.jit_state.smc_epoch(), epoch0);
    let epoch_after_smc = wb.jit_state.smc_epoch();

    // Sync out after SMC.
    wb.jit_state.ctx_mut().exit_reason = JitExitReason::Smc as u32;
    let out_smc = wb
        .jit_state
        .sync_out(&mut wb.emu_state, &mut wb.sys_state)
        .expect("smc sync_out");
    assert_eq!(out_smc.exit, "smc");
    assert!(!out_smc.done);
    assert_eq!(out_smc.smc_epoch, epoch_after_smc);

    // Cold bailout at 0x1001 (`inc_r0`): sync_out steps 1 Tier-0 insn, decrements budget.
    assert_eq!(
        wb.jit_state
            .sync_in(JIT_TARGET_EMU, 10, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_OK
    );
    let bail_rc = wb.jit_state.bailout(ctx_ptr, 0x1001);
    assert_eq!(bail_rc, JitExitReason::BailoutToInterp as i32);
    let out_bail = wb
        .jit_state
        .sync_out(&mut wb.emu_state, &mut wb.sys_state)
        .expect("bailout sync_out");
    assert!(out_bail.stepped);
    assert_eq!(out_bail.insns, 1);
    assert_eq!(out_bail.budget_remaining, 9);
    assert_eq!(out_bail.pc, "0x1002");

    let regs = call(&mut wb, "emu_regs", json!({}));
    assert_eq!(regs["data"]["regs"]["r0"], "0xb");

    // Reset bumps smc_epoch.
    wb.jit_state.reset(&mut wb.emu_state, &mut wb.sys_state);
    assert!(wb.jit_state.smc_epoch() != epoch_after_smc);

    // Halt state returns SYNC_IN_UNAVAILABLE.
    wb.emu_state.emu.as_mut().expect("emu").cpu_mut().halted = true;
    assert_eq!(
        wb.jit_state
            .sync_in(JIT_TARGET_EMU, 10, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_UNAVAILABLE
    );
}

#[test]
fn abi_call_bin_and_jit_raw_helpers() {
    let _guard = ABI_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(abi::init_workbench(), 1);
    let probe: Value =
        serde_json::from_str(&abi::probe_binary_raw(b"\0asm\x01\x00\x00\x00")).expect("json");
    assert_eq!(probe["ok"], true);
    assert_eq!(probe["data"]["format"], "wasm");

    let bin_resp: Value = serde_json::from_str(&abi::dispatch_utf8_bytes_with_bin(
        br#"{"op":"sys_upload_kernel"}"#,
        Some(&[1, 2, 3, 4]),
    ))
    .expect("json");
    assert_eq!(bin_resp["ok"], true);
    assert_eq!(bin_resp["data"]["bytes"], 4);

    assert_eq!(abi::jit_sync_in_raw(JIT_TARGET_EMU, 10), SYNC_IN_NO_TARGET);
    let _ptr = abi::jit_info_ptr_raw();
    assert!(abi::jit_compile_raw(0, 0, 0).is_none());
    let _ld = abi::jit_mem_load_raw(0, 0, 4);
    assert_eq!(
        abi::jit_mem_store_raw(0, 0, 0, 4),
        STORE_STATUS_ABORT as i32
    );
    assert_eq!(abi::jit_bailout_raw(0, 0), JitExitReason::Fault as i32);
    let out: Value = serde_json::from_str(&abi::jit_sync_out_raw()).expect("json");
    assert_eq!(out["ok"], false);
    abi::jit_reset_raw();
}

#[test]
fn real_hot_isa_and_riscv64_sys_when_sleigh_dir_set() {
    let Some(sleigh_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR")
        .or_else(|| env::var_os("GONDELI_SLEIGH_DIR"))
        .map(PathBuf::from)
    else {
        return;
    };
    struct ScopedTempDir(PathBuf);
    impl Drop for ScopedTempDir {
        fn drop(&mut self) {
            let _rm = fs::remove_dir_all(&self.0);
        }
    }
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = ScopedTempDir(
        env::temp_dir().join(format!("gndli_web_w8_rv64_{}_{seq}", std::process::id())),
    );
    fs::create_dir_all(&tmp_dir.0).expect("create temp dir");
    let cache_path = tmp_dir.0.join("rv64.gisa");
    let isa = match LanguageRegistry::load_or_refresh_cached_at(
        &sleigh_dir,
        &cache_path,
        "RISCV:LE:64:default",
        Some("gcc"),
    ) {
        Ok(i) => i,
        Err(_err) => return,
    };
    let gisa = isa.to_bytes().expect("serialize rv64 gisa");
    let mut wb = Workbench::new();
    let loaded = wb.load_isa_gisa(&gisa).expect("load rv64 gisa");
    assert!(loaded.hot_isa, "expected hot_isa active: {loaded:?}");

    // Minimal RISC-V64 image printing "HI\n" to UART16550 (0x1000_0000), then EBREAK.
    let hello_hex = concat!(
        "b7020010", // lui t0, 0x10000
        "13038004", // li t1, 'H'
        "23806200", // sb t1, 0(t0)
        "13039004", // li t1, 'I'
        "23806200", // sb t1, 0(t0)
        "1303a000", // li t1, '\n'
        "23806200", // sb t1, 0(t0)
        "73001000", // ebreak
    );
    let img = decode_hex(hello_hex, 1024).expect("decode hex");
    assert_eq!(
        call_bin(&mut wb, "sys_upload_kernel", json!({}), &img)["ok"],
        true
    );
    let boot = call(
        &mut wb,
        "sys_boot",
        json!({ "board": "riscv64_virt", "ram_mb": 4, "is_raw_bin": true }),
    );
    assert_eq!(boot["ok"], true, "{boot}");
    let run = call(&mut wb, "sys_run", json!({ "quanta": 10 }));
    assert_eq!(run["ok"], true, "{run}");
    let tx_hex = run["data"]["serial_tx_hex"].as_str().unwrap_or("");
    let tx = decode_hex(tx_hex, 1024).expect("tx hex");
    assert_eq!(tx, b"HI\n");
}

#[test]
fn jit_bridge_sys_target_mmio_bailout() {
    let mut wb = Workbench::new();
    wb.load_isa_slaspec_named(
        "tiny_mem.slaspec",
        TINY_MEM_SLASPEC,
        Some(ArchId::Aarch64),
        Some("AARCH64:LE:64:v8A"),
    )
    .expect("load isa");
    assert_eq!(
        call_bin(&mut wb, "sys_upload_kernel", json!({}), &[0x01, 0x01, 0x01])["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "sys_boot",
            json!({ "board": "aarch64_virt", "ram_mb": 2, "is_raw_bin": true })
        )["ok"],
        true
    );
    assert_eq!(
        wb.jit_state
            .sync_in(JIT_TARGET_SYS, 10, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_OK
    );
    let info = wb.jit_state.info_snapshot();
    // Unmapped MMIO read in sys mode must request BailoutToInterp (not Fault).
    let _v = wb.jit_state.mem_load(
        info.ctx_ptr,
        aarch64_virt_map::UART_BASE as i64,
        4,
        &mut wb.emu_state,
        &mut wb.sys_state,
    );
    assert_eq!(
        wb.jit_state.ctx_mut().exit_reason,
        JitExitReason::BailoutToInterp as u32
    );
    let out = wb
        .jit_state
        .sync_out(&mut wb.emu_state, &mut wb.sys_state)
        .expect("sys mmio sync_out");
    assert!(out.stepped);
    assert_eq!(out.budget_remaining, 9);
}

#[test]
fn jit_bridge_bailout_respects_zero_budget() {
    let mut wb = Workbench::new();
    wb.load_isa_slaspec_named(
        "tiny_mem.slaspec",
        TINY_MEM_SLASPEC,
        Some(ArchId::Aarch64),
        Some("AARCH64:LE:64:v8A"),
    )
    .expect("load isa");
    assert_eq!(
        call_bin(&mut wb, "sys_upload_kernel", json!({}), &[0x01, 0x01])["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "sys_boot",
            json!({ "board": "aarch64_virt", "ram_mb": 2, "is_raw_bin": true })
        )["ok"],
        true
    );
    let icount_before = wb
        .sys_state
        .machine
        .as_ref()
        .and_then(|m| m.chip(ChipId(0)))
        .map_or(0, |c| c.emu().icount());
    assert_eq!(
        wb.jit_state
            .sync_in(JIT_TARGET_SYS, 0, &mut wb.emu_state, &mut wb.sys_state),
        SYNC_IN_OK
    );
    wb.jit_state.ctx_mut().exit_reason = JitExitReason::BailoutToInterp as u32;
    let out = wb
        .jit_state
        .sync_out(&mut wb.emu_state, &mut wb.sys_state)
        .expect("zero-budget sync_out");
    assert!(!out.stepped);
    assert_eq!(out.stepped_insns, 0);
    assert_eq!(out.budget_remaining, 0);
    let icount_after = wb
        .sys_state
        .machine
        .as_ref()
        .and_then(|m| m.chip(ChipId(0)))
        .map_or(0, |c| c.emu().icount());
    assert_eq!(icount_after, icount_before);
}

#[test]
fn cortex_m33_tz_simplefb_headroom_and_dtb_in_sram() {
    let mut wb = Workbench::new();
    wb.load_isa_slaspec_named(
        "tiny_mem.slaspec",
        TINY_MEM_SLASPEC,
        Some(ArchId::Arm),
        Some("ARM:LE:32:Cortex"),
    )
    .expect("load isa");
    let dtb_magic = b"\xd0\x0d\xfe\xedDTB!";
    assert_eq!(
        call_bin(&mut wb, "sys_upload_dtb", json!({}), dtb_magic)["ok"],
        true
    );
    // 64x64x4 = 16 KiB fits comfortably inside 256 KiB SRAM with 16 KiB headroom.
    let boot = call(
        &mut wb,
        "sys_boot",
        json!({
            "board": "cortex_m33_tz",
            "width": 64,
            "height": 64,
            "enable_simplefb": true,
            "is_raw_bin": true,
        }),
    );
    assert_eq!(boot["ok"], true, "{boot}");
    assert_eq!(
        boot["data"]["simplefb_base"],
        format!(
            "0x{:x}",
            cortex_m33_map::SRAM_BASE + cortex_m33_map::SRAM_SIZE - 16 * 1024
        )
    );
    let dtb_addr = cortex_m33_map::SRAM_BASE + cortex_m33_map::SRAM_SIZE - 16 * 1024 - 4096;
    let machine = wb.sys_state.machine.as_mut().expect("machine");
    let mut readback = [0u8; 8];
    let chip = machine.chip_mut(ChipId(0)).expect("chip 0");
    let space = chip.default_space();
    chip.emu_mut()
        .mmu_mut()
        .read_bytes(Address::new(space, dtb_addr), &mut readback)
        .expect("read dtb in sram");
    assert_eq!(&readback, dtb_magic);

    // Oversized SimpleFb (640x480) is rejected cleanly.
    let too_big = call(
        &mut wb,
        "sys_boot",
        json!({
            "board": "cortex_m33_tz",
            "width": 640,
            "height": 480,
            "enable_simplefb": true,
            "is_raw_bin": true,
        }),
    );
    assert_eq!(too_big["ok"], false, "{too_big}");
}

#[test]
fn install_isa_clears_active_sys_machine_and_preserves_staged_blobs() {
    let mut wb = Workbench::new();
    wb.load_isa_slaspec_named(
        "tiny_mem.slaspec",
        TINY_MEM_SLASPEC,
        Some(ArchId::Aarch64),
        Some("AARCH64:LE:64:v8A"),
    )
    .expect("load isa");
    assert_eq!(
        call_bin(&mut wb, "sys_upload_kernel", json!({}), &[0x01, 0x01])["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "sys_boot",
            json!({ "board": "aarch64_virt", "ram_mb": 2, "is_raw_bin": true })
        )["ok"],
        true
    );
    assert!(wb.sys_state.machine.is_some());
    assert_eq!(call(&mut wb, "info", json!({}))["data"]["sys_active"], true);

    // Reloading a new ISA must drop the stale full-system Machine while preserving staged blobs.
    wb.load_isa_slaspec(TINY_SLASPEC).expect("reload isa");
    assert!(wb.sys_state.machine.is_none());
    assert!(wb.sys_state.staged_kernel.is_some());
    assert_eq!(
        call(&mut wb, "info", json!({}))["data"]["sys_active"],
        false
    );
    assert_eq!(call(&mut wb, "sys_run", json!({}))["ok"], false);
}

#[test]
fn ttd_reverse_step_and_reverse_continue_breakpoints() {
    let mut wb = Workbench::new();
    wb.load_isa_slaspec_named(
        "tiny_mem.slaspec",
        TINY_MEM_SLASPEC,
        Some(ArchId::Custom(9)),
        None,
    )
    .expect("load isa");

    // 5x inc_r0 at 0x1000..0x1004; record with TTD enabled.
    let run = call(
        &mut wb,
        "emu_run",
        json!({
            "hex": "0101010101",
            "base": "0x1000",
            "reset": true,
            "record_ttd": true,
            "max_insns": 5,
            "regs": { "r0": 0 }
        }),
    );
    assert_eq!(run["ok"], true, "{run}");
    assert_eq!(run["data"]["icount"], 5);
    assert_eq!(run["data"]["regs"]["r0"], "0x5");

    // `bs` (reverse_step) by 1 instruction moves icount 5 -> 4, r0 -> 4.
    let bs = call(&mut wb, "ttd_seek", json!({ "action": "bs", "count": 1 }));
    assert_eq!(bs["ok"], true, "{bs}");
    assert_eq!(bs["data"]["icount"], 4);
    assert_eq!(bs["data"]["pc"], "0x1004");
    assert_eq!(bs["data"]["regs"]["r0"], "0x4");

    // `bc` (reverse_continue) with breakpoint at 0x1002 stops cleanly at icount 2 (r0 == 2).
    let bc = call(
        &mut wb,
        "ttd_seek",
        json!({ "action": "bc", "breakpoints": ["0x1002"] }),
    );
    assert_eq!(bc["ok"], true, "{bc}");
    assert_eq!(bc["data"]["exit"], "reverse_breakpoint");
    assert_eq!(bc["data"]["icount"], 2);
    assert_eq!(bc["data"]["pc"], "0x1002");
    assert_eq!(bc["data"]["regs"]["r0"], "0x2");

    // `reverse_continue` with no earlier breakpoint rewinds cleanly to trace start (icount 0).
    let bc_start = call(
        &mut wb,
        "ttd_seek",
        json!({ "action": "reverse_continue", "breakpoints": ["0x9999"] }),
    );
    assert_eq!(bc_start["ok"], true, "{bc_start}");
    assert_eq!(bc_start["data"]["exit"], "reverse_start");
    assert_eq!(bc_start["data"]["icount"], 0);
    assert_eq!(bc_start["data"]["pc"], "0x1000");
    assert_eq!(bc_start["data"]["regs"]["r0"], "0x0");
}
