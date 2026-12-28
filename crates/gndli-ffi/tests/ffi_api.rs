//! Integration tests exercising the exported `gndli-ffi` C ABI surface.

use std::ffi::{CStr, CString, c_char};
use std::ptr;
use std::thread;

use gndli_ffi::{
    ABI_VERSION, GndliStatus, INVALID_HANDLE, KIND_SHIFT, MAX_FFI_BYTES, crate_version,
    gndli_abi_version, gndli_cwe_scan_json, gndli_decompile_json, gndli_disasm_json,
    gndli_emu_run_json, gndli_last_error, gndli_list_functions_json, gndli_load_bytes,
    gndli_load_isa_gisa, gndli_mcp_dispatch_json, gndli_project_info_json, gndli_run_gndql_json,
    gndli_session_free, gndli_session_new, gndli_session_set_cache_dir,
    gndli_session_set_sleigh_dir, gndli_set_symbol, gndli_string_free, gndli_version,
};
use serde_json::Value;

/// Copy a NUL-terminated UTF-8 FFI output string into an owned `String` and free it.
fn take_ffi_string(ptr: *mut c_char) -> String {
    assert!(!ptr.is_null(), "expected non-null output string");
    // SAFETY: `ptr` was returned by `gndli-ffi` as a NUL-terminated UTF-8 C string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("FFI JSON string must be valid UTF-8")
        .to_owned();
    // SAFETY: `ptr` is owned by this test and freed exactly once here.
    unsafe { gndli_string_free(ptr) };
    s
}

/// Read the calling thread's current `gndli_last_error()`.
fn last_err_str() -> String {
    let ptr = gndli_last_error();
    assert!(!ptr.is_null());
    // SAFETY: `gndli_last_error` always returns a valid NUL-terminated UTF-8 pointer.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("last error must be valid UTF-8")
        .to_owned()
}

/// Build a minimal valid ELF64 little-endian x86_64 executable containing `payload`.
fn build_minimal_elf64(vaddr: u64, payload: &[u8]) -> Vec<u8> {
    let hdr_len = 64usize;
    let ph_len = 56usize;
    let p_offset = (hdr_len + ph_len) as u64;
    let p_size = payload.len() as u64;
    let mut buf = vec![0u8; hdr_len + ph_len];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    buf[24..32].copy_from_slice(&vaddr.to_le_bytes()); // e_entry
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    let ph = &mut buf[hdr_len..hdr_len + ph_len];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    ph[4..8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    ph[8..16].copy_from_slice(&p_offset.to_le_bytes());
    ph[16..24].copy_from_slice(&vaddr.to_le_bytes());
    ph[24..32].copy_from_slice(&vaddr.to_le_bytes());
    ph[32..40].copy_from_slice(&p_size.to_le_bytes());
    ph[40..48].copy_from_slice(&p_size.to_le_bytes());
    ph[48..56].copy_from_slice(&0x1000u64.to_le_bytes());

    buf.extend_from_slice(payload);
    buf
}

fn new_session() -> u64 {
    let mut handle = 0x1234_5678u64;
    // SAFETY: `handle` is a valid, aligned, writable stack `u64`.
    let rc = unsafe { gndli_session_new(&mut handle) };
    assert_eq!(rc, GndliStatus::Ok.as_i32());
    assert_ne!(handle, INVALID_HANDLE);
    handle
}

#[test]
fn version_and_abi_match_metadata() {
    assert_eq!(gndli_abi_version(), ABI_VERSION);
    let ver_ptr = gndli_version();
    assert!(!ver_ptr.is_null());
    // SAFETY: `gndli_version` returns a static NUL-terminated UTF-8 string.
    let ver = unsafe { CStr::from_ptr(ver_ptr) }
        .to_str()
        .expect("version utf8");
    assert_eq!(ver, crate_version());
}

#[test]
fn session_lifecycle_double_free_and_forged_handles() {
    let h = new_session();
    assert_eq!(gndli_session_free(h), GndliStatus::Ok.as_i32());
    // Double-free rejected with InvalidHandle.
    assert_eq!(gndli_session_free(h), GndliStatus::InvalidHandle.as_i32());
    assert!(!last_err_str().is_empty());

    // Zero, u64::MAX, wrong kind tag, and stale handle after slot reuse.
    assert_eq!(
        gndli_session_free(INVALID_HANDLE),
        GndliStatus::InvalidHandle.as_i32()
    );
    assert_eq!(
        gndli_session_free(u64::MAX),
        GndliStatus::InvalidHandle.as_i32()
    );
    let forged_kind = (h & ((1u64 << KIND_SHIFT) - 1)) | (5u64 << KIND_SHIFT);
    assert_eq!(
        gndli_session_free(forged_kind),
        GndliStatus::InvalidHandle.as_i32()
    );

    let mut out: *mut c_char = ptr::null_mut();
    // SAFETY: `out` is writable; stale handle must be rejected without UAF.
    let rc_stale = unsafe { gndli_project_info_json(h, &mut out) };
    assert_eq!(rc_stale, GndliStatus::InvalidHandle.as_i32());
    assert!(out.is_null());
}

#[test]
fn null_pointers_invalid_utf8_and_oversized_lengths() {
    let h = new_session();
    let mut out: *mut c_char = ptr::null_mut();
    let mut rev: u64 = 99;
    let dummy_byte = 0x90u8;
    let bad_utf8: [u8; 2] = [0xff, 0x00];
    let bad_ptr = bad_utf8.as_ptr().cast::<c_char>();
    let ok_cstr = c"main".as_ptr();

    // SAFETY: All pointers are either NULL or valid NUL-terminated / stack storage.
    unsafe {
        assert_eq!(
            gndli_session_new(ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_session_set_sleigh_dir(h, ptr::null()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_session_set_cache_dir(h, ptr::null()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_session_set_sleigh_dir(h, bad_ptr),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_session_set_cache_dir(h, bad_ptr),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_session_set_sleigh_dir(h, c"".as_ptr()),
            GndliStatus::InvalidArg.as_i32()
        );
        assert_eq!(
            gndli_session_set_cache_dir(h, c"".as_ptr()),
            GndliStatus::InvalidArg.as_i32()
        );

        assert_eq!(
            gndli_load_bytes(h, ptr::null(), 0, ptr::null(), &mut out),
            GndliStatus::NullPointer.as_i32()
        );
        assert!(out.is_null());
        assert_eq!(
            gndli_load_bytes(h, &dummy_byte, 1, ptr::null(), ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_load_bytes(h, &dummy_byte, usize::MAX, ptr::null(), &mut out),
            GndliStatus::TooLarge.as_i32()
        );
        assert_eq!(
            gndli_load_bytes(h, &dummy_byte, MAX_FFI_BYTES + 1, ptr::null(), &mut out),
            GndliStatus::TooLarge.as_i32()
        );
        assert_eq!(
            gndli_load_bytes(h, &dummy_byte, 1, bad_ptr, &mut out),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert!(out.is_null());

        assert_eq!(
            gndli_load_isa_gisa(h, ptr::null(), 0),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_load_isa_gisa(h, &dummy_byte, usize::MAX),
            GndliStatus::TooLarge.as_i32()
        );

        assert_eq!(
            gndli_project_info_json(h, ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_list_functions_json(h, 0, 10, ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_disasm_json(h, ptr::null(), 10, &mut out),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_disasm_json(h, ok_cstr, 10, ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_disasm_json(h, bad_ptr, 10, &mut out),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_decompile_json(h, ptr::null(), ptr::null(), &mut out),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_decompile_json(h, ok_cstr, ptr::null(), ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_decompile_json(h, bad_ptr, ptr::null(), &mut out),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_decompile_json(h, ok_cstr, bad_ptr, &mut out),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_decompile_json(h, ok_cstr, c"python".as_ptr(), &mut out),
            GndliStatus::InvalidArg.as_i32()
        );
        assert_eq!(
            gndli_cwe_scan_json(h, ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_run_gndql_json(h, ptr::null(), &mut out),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_run_gndql_json(h, ok_cstr, ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_run_gndql_json(h, bad_ptr, &mut out),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_set_symbol(h, 0x1000, ptr::null(), &mut rev),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(rev, 0);
        assert_eq!(
            gndli_set_symbol(h, 0x1000, ok_cstr, ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_set_symbol(h, 0x1000, bad_ptr, &mut rev),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_emu_run_json(h, ptr::null(), ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_emu_run_json(h, bad_ptr, &mut out),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_mcp_dispatch_json(h, ptr::null(), &mut out),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_mcp_dispatch_json(h, ok_cstr, ptr::null_mut()),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_mcp_dispatch_json(h, bad_ptr, &mut out),
            GndliStatus::InvalidUtf8.as_i32()
        );
    }

    // Overlapping `out_json` and `data` must be rejected cleanly with InvalidArg.
    let mut aliased: *mut c_char = ptr::null_mut();
    let aliased_as_bytes = ptr::from_mut(&mut aliased).cast::<u8>();
    // SAFETY: `aliased` is valid for `size_of::<*mut c_char>()` bytes; call must reject overlap.
    let overlap_rc = unsafe {
        gndli_load_bytes(
            h,
            aliased_as_bytes,
            std::mem::size_of::<*mut c_char>(),
            ptr::null(),
            &mut aliased,
        )
    };
    assert_eq!(overlap_rc, GndliStatus::InvalidArg.as_i32());

    assert_eq!(gndli_session_free(h), GndliStatus::Ok.as_i32());
}

#[test]
fn string_free_double_free_and_forged_pointers() {
    let h = new_session();
    let mut out: *mut c_char = ptr::null_mut();
    // SAFETY: `out` is writable.
    let rc = unsafe { gndli_project_info_json(h, &mut out) };
    assert_eq!(rc, GndliStatus::Ok.as_i32());
    assert!(!out.is_null());

    // SAFETY: `gndli_string_free` guards against null, double-free, and foreign pointers.
    unsafe {
        gndli_string_free(ptr::null_mut());
        gndli_string_free(out);
        // Double-free must be a harmless no-op and record an error.
        gndli_string_free(out);
        assert!(!last_err_str().is_empty());

        let mut stack_buf: c_char = 0;
        gndli_string_free(&mut stack_buf);
        assert!(!last_err_str().is_empty());

        let forged: *mut c_char = ptr::without_provenance_mut(0xdead_beef);
        gndli_string_free(forged);
        assert!(!last_err_str().is_empty());
    }

    assert_eq!(gndli_session_free(h), GndliStatus::Ok.as_i32());
}

#[test]
fn load_synthetic_elf_raw_opts_symbols_and_mcp() {
    let h = new_session();
    let elf = build_minimal_elf64(0x40_1000, &[0x31, 0xc0, 0xc3]); // xor eax, eax; ret
    let opts = c"{\"auto_isa\":false}".as_ptr();
    let mut out: *mut c_char = ptr::null_mut();

    // SAFETY: `elf` slice, `opts`, and `out` are valid and non-overlapping.
    let rc = unsafe { gndli_load_bytes(h, elf.as_ptr(), elf.len(), opts, &mut out) };
    assert_eq!(rc, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
    let report: Value = serde_json::from_str(&take_ffi_string(out)).expect("parse load report");
    assert_eq!(report["format"], "ELF");
    assert_eq!(report["revision"], 1);
    assert_eq!(report["segments"], 1);
    assert_eq!(report["isa_loaded"], false);

    // Project info reflects loaded binary.
    // SAFETY: `out` is writable.
    let rc_info = unsafe { gndli_project_info_json(h, &mut out) };
    assert_eq!(rc_info, GndliStatus::Ok.as_i32());
    let info: Value = serde_json::from_str(&take_ffi_string(out)).expect("parse info");
    assert_eq!(info["loaded"], true);
    assert_eq!(info["revision"], 1);

    // List functions (including limit=0 and large limit).
    // SAFETY: `out` is writable.
    let rc_fns = unsafe { gndli_list_functions_json(h, 0, 100, &mut out) };
    assert_eq!(rc_fns, GndliStatus::Ok.as_i32());
    let fns: Value = serde_json::from_str(&take_ffi_string(out)).expect("parse fns");
    assert!(fns["items"].is_array());
    // SAFETY: `out` is writable.
    let rc_fns0 = unsafe { gndli_list_functions_json(h, 0, 0, &mut out) };
    assert_eq!(rc_fns0, GndliStatus::Ok.as_i32());
    let fns_zero: Value = serde_json::from_str(&take_ffi_string(out)).expect("parse fns zero");
    assert_eq!(fns_zero["items"].as_array().expect("arr").len(), 0);

    // Transactionally set a symbol and observe revision bump.
    let mut rev = 0u64;
    // SAFETY: `name` and `rev` are valid and non-overlapping.
    let rc_sym = unsafe { gndli_set_symbol(h, 0x40_1000, c"my_entry".as_ptr(), &mut rev) };
    assert_eq!(rc_sym, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
    assert_eq!(rev, 2);

    // Garbage `.gisa` returns ParseError cleanly.
    let garbage = b"not-a-gisa";
    // SAFETY: `garbage` is readable.
    let rc_gisa = unsafe { gndli_load_isa_gisa(h, garbage.as_ptr(), garbage.len()) };
    assert_eq!(rc_gisa, GndliStatus::ParseError.as_i32());

    // Malformed opts_json returns ParseError.
    // SAFETY: `elf` and `opts` are valid and non-overlapping.
    let rc_bad_opts =
        unsafe { gndli_load_bytes(h, elf.as_ptr(), elf.len(), c"{bad".as_ptr(), &mut out) };
    assert_eq!(rc_bad_opts, GndliStatus::ParseError.as_i32());
    assert!(out.is_null());

    // MCP dispatch: initialize, notification (empty string), malformed JSON (-32700), project_info.
    let init_req = c"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}";
    // SAFETY: valid C string and writable `out`.
    let rc_init = unsafe { gndli_mcp_dispatch_json(h, init_req.as_ptr(), &mut out) };
    assert_eq!(rc_init, GndliStatus::Ok.as_i32());
    let init_resp: Value = serde_json::from_str(&take_ffi_string(out)).expect("parse init");
    assert_eq!(init_resp["id"], 1);
    assert!(init_resp["result"]["protocolVersion"].is_string());

    let notif = c"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}";
    // SAFETY: valid C string and writable `out`.
    let rc_notif = unsafe { gndli_mcp_dispatch_json(h, notif.as_ptr(), &mut out) };
    assert_eq!(rc_notif, GndliStatus::Ok.as_i32());
    assert_eq!(take_ffi_string(out), "");

    // SAFETY: valid C string and writable `out`.
    let rc_broken = unsafe { gndli_mcp_dispatch_json(h, c"{broken".as_ptr(), &mut out) };
    assert_eq!(rc_broken, GndliStatus::Ok.as_i32());
    let err_resp: Value = serde_json::from_str(&take_ffi_string(out)).expect("parse jsonrpc err");
    assert_eq!(err_resp["error"]["code"], -32_700);

    // Raw blob load exercising `base`/`arch`/`endian` option patching.
    let raw_opts =
        CString::new(r#"{"base":"0x2000","arch":"x86_64","endian":"little","auto_isa":false}"#)
            .expect("cstr");
    let raw_code = [0x90u8, 0xc3];
    // SAFETY: valid slice, C string, and writable `out`.
    let rc_raw = unsafe {
        gndli_load_bytes(
            h,
            raw_code.as_ptr(),
            raw_code.len(),
            raw_opts.as_ptr(),
            &mut out,
        )
    };
    assert_eq!(rc_raw, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
    let raw_rep: Value = serde_json::from_str(&take_ffi_string(out)).expect("parse raw rep");
    assert_eq!(raw_rep["format"], "raw");
    assert_eq!(raw_rep["base_addr"], "0x2000");

    assert_eq!(gndli_session_free(h), GndliStatus::Ok.as_i32());
}

#[test]
fn multithreaded_concurrent_sessions_and_thread_local_errors() {
    let mut handles = Vec::new();
    for tid in 0..8usize {
        handles.push(thread::spawn(move || {
            let elf = build_minimal_elf64(0x40_1000, &[0x90, 0xc3]);
            let opts = c"{\"auto_isa\":false}".as_ptr();
            let ping = c"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}".as_ptr();
            for iter in 0..50usize {
                let h = new_session();
                let mut out: *mut c_char = ptr::null_mut();
                // SAFETY: all buffers are thread-local and valid.
                let rc = unsafe { gndli_load_bytes(h, elf.as_ptr(), elf.len(), opts, &mut out) };
                assert_eq!(rc, GndliStatus::Ok.as_i32());
                let rep: Value = serde_json::from_str(&take_ffi_string(out)).expect("json");
                assert_eq!(rep["revision"], 1);

                let sym = CString::new(format!("fn_t{tid}_i{iter}")).expect("sym");
                let mut rev = 0u64;
                // SAFETY: valid C string and stack `u64`.
                let s_rc = unsafe { gndli_set_symbol(h, 0x40_1000, sym.as_ptr(), &mut rev) };
                assert_eq!(s_rc, GndliStatus::Ok.as_i32());
                assert_eq!(rev, 2);

                // SAFETY: valid C string and stack `out`.
                let m_rc = unsafe { gndli_mcp_dispatch_json(h, ping, &mut out) };
                assert_eq!(m_rc, GndliStatus::Ok.as_i32());
                let p_resp: Value = serde_json::from_str(&take_ffi_string(out)).expect("ping json");
                assert_eq!(p_resp["id"], 7);

                // Trigger a thread-local error and confirm it stays isolated to this thread.
                assert_eq!(
                    gndli_session_free(INVALID_HANDLE),
                    GndliStatus::InvalidHandle.as_i32()
                );
                assert!(!last_err_str().is_empty());

                assert_eq!(gndli_session_free(h), GndliStatus::Ok.as_i32());
                assert_eq!(last_err_str(), "");
            }
        }));
    }
    for jh in handles {
        jh.join().expect("worker thread must not panic");
    }
}

#[test]
fn empty_session_returns_not_found_and_sleigh_e2e_when_configured() {
    let h = new_session();
    let mut out: *mut c_char = ptr::null_mut();
    let mut rev = 0u64;

    // SAFETY: valid C strings and stack output pointers.
    unsafe {
        assert_eq!(
            gndli_project_info_json(h, &mut out),
            GndliStatus::Ok.as_i32()
        );
        let empty_info: Value = serde_json::from_str(&take_ffi_string(out)).expect("json");
        assert_eq!(empty_info["loaded"], false);

        assert_eq!(
            gndli_list_functions_json(h, 0, 10, &mut out),
            GndliStatus::NotFound.as_i32()
        );
        assert!(out.is_null());
        assert_eq!(
            gndli_disasm_json(h, c"main".as_ptr(), 10, &mut out),
            GndliStatus::NotFound.as_i32()
        );
        assert_eq!(
            gndli_decompile_json(h, c"main".as_ptr(), ptr::null(), &mut out),
            GndliStatus::NotFound.as_i32()
        );
        assert_eq!(
            gndli_cwe_scan_json(h, &mut out),
            GndliStatus::NotFound.as_i32()
        );
        assert_eq!(
            gndli_run_gndql_json(h, c"?- func(F, A, N).".as_ptr(), &mut out),
            GndliStatus::NotFound.as_i32()
        );
        assert_eq!(
            gndli_run_gndql_json(h, c"   ".as_ptr(), &mut out),
            GndliStatus::InvalidArg.as_i32()
        );
        assert_eq!(
            gndli_set_symbol(h, 0x1000, c"sym".as_ptr(), &mut rev),
            GndliStatus::NotFound.as_i32()
        );
        assert_eq!(
            gndli_emu_run_json(h, c"{bad".as_ptr(), &mut out),
            GndliStatus::ParseError.as_i32()
        );
    }

    if let Ok(sleigh_dir) = std::env::var("GONDELI_SLEIGH_DIR")
        && !sleigh_dir.is_empty()
    {
        let sd_c = CString::new(sleigh_dir).expect("cstr");
        // SAFETY: valid C string.
        let rc_sd = unsafe { gndli_session_set_sleigh_dir(h, sd_c.as_ptr()) };
        assert_eq!(rc_sd, GndliStatus::Ok.as_i32());
        if let Ok(cache_dir) = std::env::var("GONDELI_TEST_CACHE_DIR")
            && !cache_dir.is_empty()
        {
            let cd_c = CString::new(cache_dir).expect("cstr");
            // SAFETY: valid C string.
            let rc_cd = unsafe { gndli_session_set_cache_dir(h, cd_c.as_ptr()) };
            assert_eq!(rc_cd, GndliStatus::Ok.as_i32());
        }
        // `mov eax, 42; ret`
        let elf = build_minimal_elf64(0x40_1000, &[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3]);
        // SAFETY: valid slice and writable `out`.
        let rc_ld = unsafe { gndli_load_bytes(h, elf.as_ptr(), elf.len(), ptr::null(), &mut out) };
        assert_eq!(rc_ld, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
        let rep: Value = serde_json::from_str(&take_ffi_string(out)).expect("rep");
        assert_eq!(rep["isa_loaded"], true);

        // SAFETY: valid C string and writable `out`.
        let rc_dis = unsafe { gndli_disasm_json(h, c"0x401000".as_ptr(), 4, &mut out) };
        assert_eq!(rc_dis, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
        let dis: Value = serde_json::from_str(&take_ffi_string(out)).expect("dis");
        assert!(dis["count"].as_u64().expect("count") >= 2);

        // SAFETY: valid C string and writable `out`.
        let rc_dec =
            unsafe { gndli_decompile_json(h, c"0x401000".as_ptr(), c"c".as_ptr(), &mut out) };
        assert_eq!(rc_dec, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
        let dec: Value = serde_json::from_str(&take_ffi_string(out)).expect("dec");
        assert!(dec["code"].as_str().expect("code").contains("42"));

        // SAFETY: valid C string and writable `out`.
        let rc_cwe = unsafe { gndli_cwe_scan_json(h, &mut out) };
        assert_eq!(rc_cwe, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
        let cwe: Value = serde_json::from_str(&take_ffi_string(out)).expect("cwe");
        assert!(cwe["items"].is_array());

        // SAFETY: valid C string and writable `out`.
        let rc_q = unsafe { gndli_run_gndql_json(h, c"?- func(F, A, N).".as_ptr(), &mut out) };
        assert_eq!(rc_q, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
        let q: Value = serde_json::from_str(&take_ffi_string(out)).expect("gndql");
        assert!(q["results"].is_array());

        // Invalid GNDQL syntax maps to ParseError (-7).
        // SAFETY: valid C string and writable `out`.
        let rc_q_bad = unsafe { gndli_run_gndql_json(h, c"select from !!!".as_ptr(), &mut out) };
        assert_eq!(rc_q_bad, GndliStatus::ParseError.as_i32());
        assert!(out.is_null());

        let emu_opts = c"{\"entry\":\"0x401000\",\"max_insns\":10,\"linux_user\":false}";
        // SAFETY: valid C string and writable `out`.
        let rc_emu = unsafe { gndli_emu_run_json(h, emu_opts.as_ptr(), &mut out) };
        assert_eq!(rc_emu, GndliStatus::Ok.as_i32(), "err={}", last_err_str());
        let emu: Value = serde_json::from_str(&take_ffi_string(out)).expect("emu");
        assert!(emu["icount"].as_u64().expect("icount") >= 1);
    }

    assert_eq!(gndli_session_free(h), GndliStatus::Ok.as_i32());
}
