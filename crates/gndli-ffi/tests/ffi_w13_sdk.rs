// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 integration tests for Capstone/Keystone C11 SDK (`gndli_disasm_*`, `gndli_asm_*`),
//! pattern scanning (`gndli_pattern_scan_*`), Linux kernel boot, chip introspection, kmemleak,
//! world reverse-quantum, and C9 stateless MMIO fidelity warnings.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

use gndli_ffi::{
    GndliStatus, INVALID_HANDLE, gndli_asm_assemble, gndli_asm_free, gndli_asm_new,
    gndli_asm_new_gisa, gndli_disasm_bytes_json, gndli_disasm_free, gndli_disasm_new,
    gndli_disasm_new_gisa, gndli_disasm_set_mode, gndli_last_error, gndli_load_bytes,
    gndli_machine_add_chip, gndli_machine_boot_linux, gndli_machine_chip_add_mmio,
    gndli_machine_chip_info_json, gndli_machine_chip_introspect_json, gndli_machine_chip_map_ram,
    gndli_machine_chip_reg_write, gndli_machine_chip_scan_kmemleak_json,
    gndli_machine_chip_write_ram, gndli_machine_free, gndli_machine_new, gndli_machine_new_board,
    gndli_pattern_scan_bytes_json, gndli_pattern_scan_json, gndli_session_free, gndli_session_new,
    gndli_string_free, gndli_world_free, gndli_world_from_spec_json,
    gndli_world_reverse_quantum_json, gndli_world_run_quanta,
};
use serde_json::Value;

const MODE_THUMB: u32 = 1 << 1;

fn take_json(ptr: *mut c_char) -> Value {
    assert!(!ptr.is_null(), "expected non-null JSON pointer");
    // SAFETY: `ptr` was returned by `gndli-ffi` and is freed right after reading.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("utf8")
        .to_owned();
    // SAFETY: `ptr` is tracked by `gndli-ffi`.
    unsafe { gndli_string_free(ptr) };
    serde_json::from_str(&s).expect("valid json")
}

fn last_err() -> String {
    // SAFETY: `gndli_last_error` always returns a valid NUL-terminated TLS string or literal.
    unsafe { CStr::from_ptr(gndli_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn find_sleigh_dir() -> Option<String> {
    for key in ["GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"] {
        if let Ok(val) = std::env::var(key)
            && !val.trim().is_empty()
            && std::path::Path::new(&val).is_dir()
        {
            return Some(val);
        }
    }
    None
}

#[test]
fn pattern_scan_session_and_raw_bytes_with_guards() {
    let haystack = [
        0x90u8, 0x48, 0x89, 0xe5, 0x41, 0xc3, 0x48, 0x89, 0xd8, 0x4f, 0xc3,
    ];
    let mut out: *mut c_char = ptr::null_mut();

    // Raw bytes scan with full-byte and nibble wildcards.
    // SAFETY: Valid disjoint buffers and C strings.
    let rc = unsafe {
        gndli_pattern_scan_bytes_json(
            haystack.as_ptr(),
            haystack.len(),
            0x40_1000,
            c"48 89 ?? 4? c3".as_ptr(),
            ptr::null(),
            &mut out,
        )
    };
    assert_eq!(rc, GndliStatus::Ok.as_i32(), "err={}", last_err());
    let rep = take_json(out);
    assert_eq!(rep["count"], 2);
    assert_eq!(rep["pattern_len"], 5);
    assert_eq!(rep["matches"][0]["offset"], 1);
    assert_eq!(rep["matches"][0]["addr_u64"], 0x40_1001);
    assert_eq!(rep["matches"][1]["offset"], 6);
    assert_eq!(rep["matches"][1]["addr_u64"], 0x40_1006);

    // Alignment and max_matches options work.
    // SAFETY: Valid disjoint buffers and C strings.
    let rc_opt = unsafe {
        gndli_pattern_scan_bytes_json(
            haystack.as_ptr(),
            haystack.len(),
            0x40_1000,
            c"48 89 ?? 4? c3".as_ptr(),
            c"{\"align\":2,\"max_matches\":1}".as_ptr(),
            &mut out,
        )
    };
    assert_eq!(rc_opt, GndliStatus::Ok.as_i32(), "err={}", last_err());
    let rep_opt = take_json(out);
    assert_eq!(rep_opt["count"], 1);
    assert_eq!(rep_opt["matches"][0]["addr_u64"], 0x40_1006);

    // Invalid pattern errors: all-wildcard -> InvalidArg, odd nibble -> ParseError.
    // SAFETY: Valid pointers.
    let rc_wc = unsafe {
        gndli_pattern_scan_bytes_json(
            haystack.as_ptr(),
            haystack.len(),
            0,
            c"?? ??".as_ptr(),
            ptr::null(),
            &mut out,
        )
    };
    assert_eq!(rc_wc, GndliStatus::InvalidArg.as_i32());
    assert!(out.is_null());
    // SAFETY: Valid pointers.
    let rc_odd = unsafe {
        gndli_pattern_scan_bytes_json(
            haystack.as_ptr(),
            haystack.len(),
            0,
            c"48 8".as_ptr(),
            ptr::null(),
            &mut out,
        )
    };
    assert_eq!(rc_odd, GndliStatus::ParseError.as_i32());
    assert!(out.is_null());

    // Session scan over loaded raw segment.
    let mut sess = INVALID_HANDLE;
    // SAFETY: `sess` is aligned and writable.
    assert_eq!(unsafe { gndli_session_new(&mut sess) }, 0);
    // SAFETY: Valid buffers and options.
    let rc_ld = unsafe {
        gndli_load_bytes(
            sess,
            haystack.as_ptr(),
            haystack.len(),
            c"{\"arch\":\"x86_64\",\"endian\":\"little\",\"base\":4096,\"auto_isa\":false}"
                .as_ptr(),
            &mut out,
        )
    };
    assert_eq!(rc_ld, 0, "err={}", last_err());
    let _ld = take_json(out);

    // SAFETY: Valid C strings and writable out pointer.
    let rc_sess = unsafe {
        gndli_pattern_scan_json(
            sess,
            c"48 89 ?? 4? c3".as_ptr(),
            c"{\"executable_only\":true}".as_ptr(),
            &mut out,
        )
    };
    assert_eq!(rc_sess, 0, "err={}", last_err());
    let sess_rep = take_json(out);
    assert_eq!(sess_rep["count"], 2);
    assert_eq!(sess_rep["matches"][0]["addr_u64"], 0x1001);
    assert_eq!(gndli_session_free(sess), 0);
}

#[test]
fn asm_tier1_labels_probe_copy_and_guards() {
    let mut ah = INVALID_HANDLE;
    // Tier-1 zero-`.sla` assembler (sleigh_dir == NULL).
    // SAFETY: Valid strings and aligned writable out pointer.
    let rc = unsafe { gndli_asm_new(ptr::null(), ptr::null(), c"x86_64".as_ptr(), 0, &mut ah) };
    assert_eq!(rc, GndliStatus::Ok.as_i32(), "err={}", last_err());
    assert_ne!(ah, INVALID_HANDLE);

    // Wrong-kind handle rejected by disasm_free.
    assert_eq!(gndli_disasm_free(ah), GndliStatus::InvalidHandle.as_i32());

    // Probe required size & statement count with labels + directives.
    let src = c"start: nop; ret; .byte 0xcc";
    let mut out_len = 0usize;
    let mut out_count = 0usize;
    // SAFETY: Probe mode (`NULL`, 0) with disjoint out pointers.
    let rc_probe = unsafe {
        gndli_asm_assemble(
            ah,
            0x1000,
            src.as_ptr(),
            ptr::null_mut(),
            0,
            &mut out_len,
            &mut out_count,
        )
    };
    assert_eq!(rc_probe, 0, "err={}", last_err());
    assert_eq!(out_len, 3);
    assert_eq!(out_count, 3);

    // Short buffer returns InvalidArg while preserving required length.
    let mut tiny = [0xeeu8; 1];
    // SAFETY: Valid disjoint buffers.
    let rc_short = unsafe {
        gndli_asm_assemble(
            ah,
            0x1000,
            src.as_ptr(),
            tiny.as_mut_ptr(),
            tiny.len(),
            &mut out_len,
            ptr::null_mut(),
        )
    };
    assert_eq!(rc_short, GndliStatus::InvalidArg.as_i32());
    assert_eq!(out_len, 3);
    assert_eq!(tiny, [0xee]);

    let mut buf = [0u8; 16];
    // SAFETY: Valid disjoint buffers.
    let rc_copy = unsafe {
        gndli_asm_assemble(
            ah,
            0x1000,
            src.as_ptr(),
            buf.as_mut_ptr(),
            buf.len(),
            &mut out_len,
            &mut out_count,
        )
    };
    assert_eq!(rc_copy, 0, "err={}", last_err());
    assert_eq!(&buf[..out_len], &[0x90, 0xc3, 0xcc]);
    assert_eq!(out_count, 3);

    // Invalid mode bitmask rejected; bad `.gisa` returns ParseError.
    let mut bad_h = INVALID_HANDLE;
    // SAFETY: Valid pointers.
    let rc_bad_mode = unsafe {
        gndli_asm_new(
            ptr::null(),
            ptr::null(),
            c"x86_64".as_ptr(),
            0x8000,
            &mut bad_h,
        )
    };
    assert_eq!(rc_bad_mode, GndliStatus::InvalidArg.as_i32());
    // SAFETY: Valid pointers.
    let rc_bad_agisa = unsafe { gndli_asm_new_gisa(b"badgisa".as_ptr(), 7, 0, &mut bad_h) };
    assert_eq!(rc_bad_agisa, GndliStatus::ParseError.as_i32());
    // SAFETY: Valid pointers.
    let rc_bad_dgisa = unsafe { gndli_disasm_new_gisa(b"badgisa".as_ptr(), 7, 0, &mut bad_h) };
    assert_eq!(rc_bad_dgisa, GndliStatus::ParseError.as_i32());

    assert_eq!(gndli_asm_free(ah), 0);
    assert_eq!(gndli_asm_free(ah), GndliStatus::InvalidHandle.as_i32());
}

unsafe extern "C" fn dummy_mmio_cb(
    _offset: u64,
    _size: u32,
    _is_write: i32,
    value: *mut u64,
    _user_data: *mut c_void,
) -> i32 {
    if !value.is_null() {
        // SAFETY: `value` points to stack-local `u64` in `CmmioPeripheral`.
        unsafe { *value = 0x1234 };
    }
    0
}

#[test]
fn disasm_asm_sleigh_boot_introspect_kmemleak_and_world_reverse() {
    let Some(sleigh_dir) = find_sleigh_dir() else {
        return;
    };
    let sd = CString::new(sleigh_dir).expect("sleigh_dir cstr");

    // 1. Standalone Disassembler (detail, pcode, AT&T, skip_data, Thumb mode switch).
    let mut dh = INVALID_HANDLE;
    // SAFETY: Valid pointers and C strings.
    let rc_d =
        unsafe { gndli_disasm_new(sd.as_ptr(), ptr::null(), c"x86_64".as_ptr(), 0, &mut dh) };
    assert_eq!(rc_d, 0, "err={}", last_err());
    let mut out: *mut c_char = ptr::null_mut();
    let x64_code = [0x55u8, 0x48, 0x89, 0xe5, 0xc3];
    // SAFETY: Valid pointers and C strings.
    let rc_dis = unsafe {
        gndli_disasm_bytes_json(
            dh,
            0x1000,
            x64_code.as_ptr(),
            x64_code.len(),
            c"{\"detail\":true,\"include_pcode\":true,\"syntax\":\"att\"}".as_ptr(),
            &mut out,
        )
    };
    assert_eq!(rc_dis, 0, "err={}", last_err());
    let dis_rep = take_json(out);
    assert_eq!(dis_rep["count"], 3);
    assert!(dis_rep["instructions"][0]["detail"].is_object());
    assert!(dis_rep["instructions"][0]["pcode"].is_array());
    assert_eq!(gndli_disasm_free(dh), 0);

    // ARM -> Thumb mode switch via `gndli_disasm_set_mode`.
    let mut dh_arm = INVALID_HANDLE;
    // SAFETY: Valid pointers and C strings.
    let rc_arm =
        unsafe { gndli_disasm_new(sd.as_ptr(), ptr::null(), c"arm".as_ptr(), 0, &mut dh_arm) };
    assert_eq!(rc_arm, 0);
    assert_eq!(gndli_disasm_set_mode(dh_arm, MODE_THUMB), 0);
    let thumb_nop = [0x00u8, 0xbf];
    // SAFETY: Valid pointers.
    let rc_th = unsafe {
        gndli_disasm_bytes_json(
            dh_arm,
            0x2000,
            thumb_nop.as_ptr(),
            thumb_nop.len(),
            ptr::null(),
            &mut out,
        )
    };
    assert_eq!(rc_th, 0);
    let thumb_rep = take_json(out);
    assert_eq!(thumb_rep["count"], 1);
    assert_eq!(thumb_rep["instructions"][0]["size"], 2);
    assert_eq!(gndli_disasm_free(dh_arm), 0);

    // 2. ISA-backed Assembler (with SLEIGH verification).
    let mut ah = INVALID_HANDLE;
    // SAFETY: Valid pointers.
    let rc_a64 =
        unsafe { gndli_asm_new(sd.as_ptr(), ptr::null(), c"aarch64".as_ptr(), 0, &mut ah) };
    assert_eq!(rc_a64, 0, "err={}", last_err());
    let mut asm_buf = [0u8; 16];
    let mut asm_len = 0usize;
    let mut asm_cnt = 0usize;
    // SAFETY: Valid disjoint buffers.
    let rc_asm = unsafe {
        gndli_asm_assemble(
            ah,
            0x4000,
            c"nop; ret".as_ptr(),
            asm_buf.as_mut_ptr(),
            asm_buf.len(),
            &mut asm_len,
            &mut asm_cnt,
        )
    };
    assert_eq!(rc_asm, 0, "err={}", last_err());
    assert_eq!(asm_len, 8);
    assert_eq!(asm_cnt, 2);
    assert_eq!(gndli_asm_free(ah), 0);

    // 3. Machine Linux boot (AArch64 Image + initrd + SMP num_cpus=2), introspect, kmemleak, C9 warning.
    let mut mh = INVALID_HANDLE;
    // SAFETY: Valid pointers.
    let rc_bd = unsafe {
        gndli_machine_new_board(
            c"aarch64_virt".as_ptr(),
            sd.as_ptr(),
            ptr::null(),
            0,
            &mut mh,
        )
    };
    assert_eq!(rc_bd, 0, "err={}", last_err());
    let mut fake_img = [0u8; 0x80];
    // ARM64 Image magic "ARM\x64" at 0x38, text_offset=0x80000 at 0x08, image_size=0x1000 at 0x10.
    fake_img[0x08..0x10].copy_from_slice(&0x0008_0000u64.to_le_bytes());
    fake_img[0x10..0x18].copy_from_slice(&0x1000u64.to_le_bytes());
    fake_img[0x38..0x3c].copy_from_slice(&0x644d_5241u32.to_le_bytes());
    let fake_rd = b"fake-initrd-payload";
    // SAFETY: Valid disjoint buffers and C strings.
    let rc_boot = unsafe {
        gndli_machine_boot_linux(
            mh,
            fake_img.as_ptr(),
            fake_img.len(),
            fake_rd.as_ptr(),
            fake_rd.len(),
            c"{\"cmdline\":\"console=ttyAMA0\",\"num_cpus\":2}".as_ptr(),
            &mut out,
        )
    };
    assert_eq!(rc_boot, 0, "err={}", last_err());
    let boot_rep = take_json(out);
    assert_eq!(boot_rep["arch"], "aarch64");
    assert_eq!(boot_rep["num_cpus"], 2);
    assert!(boot_rep["boot_param_addr"].is_u64());
    assert!(boot_rep["initrd_range"].is_array());

    // Introspect chip 0.
    // SAFETY: Valid pointers.
    let rc_intr = unsafe {
        gndli_machine_chip_introspect_json(mh, 0, c"{\"regs\":[\"x0\"]}".as_ptr(), &mut out)
    };
    assert_eq!(rc_intr, 0, "err={}", last_err());
    let intr = take_json(out);
    assert_eq!(intr["name"], "ap0");
    assert!(intr["registers"]["x0"].is_u64());
    assert_eq!(gndli_machine_free(mh), 0);

    // Kmemleak + C9 stateless MMIO warning on custom x86_64 machine.
    let mut km = INVALID_HANDLE;
    // SAFETY: Valid pointers.
    let rc_km = unsafe { gndli_machine_new(1000, &mut km) };
    assert_eq!(rc_km, 0);
    // SAFETY: Valid strings.
    let rc_kchip = unsafe {
        gndli_machine_add_chip(
            km,
            0,
            c"k0".as_ptr(),
            sd.as_ptr(),
            c"x86_64".as_ptr(),
            ptr::null(),
        )
    };
    assert_eq!(rc_kchip, 0);
    assert_eq!(gndli_machine_chip_map_ram(km, 0, 0x1_0000, 0x4000, 7), 0);
    // Write pointer to alloc1 (0x1_2000) into root at 0x1_0000; leave alloc2 (0x1_3000) leaked.
    let ptr_bytes = 0x1_2000u64.to_le_bytes();
    // SAFETY: Valid buffer.
    let rc_wr = unsafe {
        gndli_machine_chip_write_ram(km, 0, 0x1_0000, ptr_bytes.as_ptr(), ptr_bytes.len())
    };
    assert_eq!(rc_wr, 0);
    // SAFETY: Valid strings.
    let rc_reg = unsafe { gndli_machine_chip_reg_write(km, 0, c"RAX".as_ptr(), 0x42, 0) };
    assert_eq!(rc_reg, 0);
    let kmem_opts = c"{\"allocs\":[{\"addr\":73728,\"size\":64,\"alloc_pc\":4096},{\"addr\":77824,\"size\":64,\"alloc_pc\":4112}],\"roots\":[{\"start\":65536,\"len\":64}]}";
    // SAFETY: Valid pointers.
    let rc_kmem =
        unsafe { gndli_machine_chip_scan_kmemleak_json(km, 0, kmem_opts.as_ptr(), &mut out) };
    assert_eq!(rc_kmem, 0, "err={}", last_err());
    let krep = take_json(out);
    assert_eq!(krep["live_count"], 2);
    assert_eq!(krep["reachable_count"], 1);
    assert_eq!(krep["leaks"].as_array().expect("leaks").len(), 1);
    assert_eq!(krep["leaks"][0]["addr"], 0x1_3000);

    // C9 warning omitted before custom MMIO, present after `gndli_machine_chip_add_mmio`.
    // SAFETY: Valid pointers.
    let rc_ib = unsafe { gndli_machine_chip_info_json(km, 0, &mut out) };
    assert_eq!(rc_ib, 0);
    let info_before = take_json(out);
    assert!(info_before.get("stateless_mmio_warning").is_none());
    // SAFETY: Valid callback and C string.
    let rc_mmio = unsafe {
        gndli_machine_chip_add_mmio(
            km,
            0,
            0x5000_0000,
            0x1000,
            c"mmio0".as_ptr(),
            Some(dummy_mmio_cb),
            ptr::null_mut(),
        )
    };
    assert_eq!(rc_mmio, 0);
    // SAFETY: Valid pointers.
    let rc_ia = unsafe { gndli_machine_chip_info_json(km, 0, &mut out) };
    assert_eq!(rc_ia, 0);
    let info_after = take_json(out);
    assert!(info_after["stateless_mmio_warning"].is_string());
    assert_eq!(gndli_machine_free(km), 0);

    // 4. World reverse_quantum_json restores exact prior state digest across distinct quanta.
    let spec = c"{\"quantum_ps\":1000,\"machines\":[{\"name\":\"m0\",\"chips\":[{\"id\":0,\"name\":\"c0\",\"isa\":\"x86:LE:64:default\",\"clock_hz\":1000000000,\"ram\":[{\"base\":0,\"size\":16384}],\"pc\":256}]}]}";
    let mut wh = INVALID_HANDLE;
    // SAFETY: Valid pointers.
    let rc_w =
        unsafe { gndli_world_from_spec_json(spec.as_ptr(), sd.as_ptr(), ptr::null(), &mut wh) };
    assert_eq!(rc_w, 0, "err={}", last_err());
    // Reversing before recording fails cleanly.
    // SAFETY: Valid pointers.
    let rc_rev0 = unsafe { gndli_world_reverse_quantum_json(wh, 1, &mut out) };
    assert_eq!(rc_rev0, GndliStatus::InvalidArg.as_i32());
    // SAFETY: Valid pointers.
    let rc_rq1 = unsafe { gndli_world_run_quanta(wh, 2, &mut out) };
    assert_eq!(rc_rq1, 0);
    let q2 = take_json(out);
    assert_eq!(q2["quanta_executed"], 2);
    // SAFETY: Valid pointers.
    let rc_rq2 = unsafe { gndli_world_run_quanta(wh, 2, &mut out) };
    assert_eq!(rc_rq2, 0);
    let q4 = take_json(out);
    assert_eq!(q4["quanta_executed"], 2);
    assert_ne!(q4["state_digest"], q2["state_digest"]);
    // SAFETY: Valid pointers.
    let rc_rev = unsafe { gndli_world_reverse_quantum_json(wh, 2, &mut out) };
    assert_eq!(rc_rev, 0, "err={}", last_err());
    let rev = take_json(out);
    assert_eq!(rev["current_quantum"], 2);
    assert_eq!(rev["max_quantum"], 4);
    assert_eq!(rev["state_digest"], q2["state_digest"]);
    assert_eq!(gndli_world_free(wh), 0);
}
