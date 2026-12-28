// SPDX-License-Identifier: MIT OR Apache-2.0
//! Isolated-process integration test for the global monotonic sandbox latch
//! (`gndli_set_global_sandbox_mode` / `gndli_get_global_sandbox_mode`).
//!
//! Kept in its own integration test binary so latching `GNDLI_SANDBOX_SECURE`
//! never interferes with JIT tests in sibling test binaries.

use std::ffi::{CStr, CString, c_char};
use std::ptr;

use gndli_ffi::{
    GndliStatus, INVALID_HANDLE, gndli_asm_free, gndli_asm_new, gndli_diff_bsim_json,
    gndli_disasm_free, gndli_disasm_new, gndli_emu_free, gndli_emu_new, gndli_emu_run,
    gndli_emu_set_jit, gndli_get_global_sandbox_mode, gndli_load_bytes, gndli_machine_add_chip,
    gndli_machine_chip_set_jit, gndli_machine_free, gndli_machine_new, gndli_machine_new_board,
    gndli_machine_run_quanta, gndli_mcp_dispatch_json, gndli_session_free, gndli_session_new,
    gndli_session_set_sandbox_mode, gndli_set_global_sandbox_mode, gndli_string_free,
    gndli_world_free, gndli_world_from_spec_json, gndli_world_run_quanta,
};

const SANDBOX_STANDARD: u32 = 0;
const SANDBOX_SECURE: u32 = 1;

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
fn global_sandbox_latch_is_monotonic_and_blocks_jit_across_all_handles() {
    // Starts Standard; invalid values rejected; Standard -> Standard is idempotent.
    assert_eq!(gndli_get_global_sandbox_mode(), SANDBOX_STANDARD);
    assert_eq!(
        gndli_set_global_sandbox_mode(2),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(
        gndli_set_global_sandbox_mode(u32::MAX),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(
        gndli_set_global_sandbox_mode(SANDBOX_STANDARD),
        GndliStatus::Ok.as_i32()
    );
    assert_eq!(gndli_get_global_sandbox_mode(), SANDBOX_STANDARD);

    let sleigh_dir = find_sleigh_dir();
    let sd_c = sleigh_dir
        .as_deref()
        .map(|s| CString::new(s).expect("sleigh_dir cstr"));

    // Create handles BEFORE latching Secure (including pre-enabled JIT and a pre-existing
    // FfiSession!) to verify pre-existing handles obey the global latch once tightened.
    let mut pre_sess = INVALID_HANDLE;
    // SAFETY: `pre_sess` is aligned and writable.
    let rc_ps = unsafe { gndli_session_new(&mut pre_sess) };
    assert_eq!(rc_ps, GndliStatus::Ok.as_i32());
    assert_eq!(
        gndli_session_set_sandbox_mode(pre_sess, SANDBOX_STANDARD),
        GndliStatus::Ok.as_i32()
    );
    let mut pre_out: *mut c_char = ptr::null_mut();
    // SAFETY: Valid buffers and aligned out pointer.
    let rc_pre_ld = unsafe {
        gndli_load_bytes(
            pre_sess,
            [0xc3u8].as_ptr(),
            1,
            c"{\"arch\":\"x86_64\",\"endian\":\"little\",\"base\":4096,\"auto_isa\":false}"
                .as_ptr(),
            &mut pre_out,
        )
    };
    assert_eq!(rc_pre_ld, GndliStatus::Ok.as_i32());
    // SAFETY: Tracked pointer from `gndli_load_bytes`.
    unsafe { gndli_string_free(pre_out) };

    let mut pre_emu = INVALID_HANDLE;
    let mut pre_machine = INVALID_HANDLE;
    let mut pre_world = INVALID_HANDLE;
    if let Some(ref sd) = sd_c {
        // SAFETY: Valid pointers and NUL-terminated strings.
        let rc_emu = unsafe {
            gndli_emu_new(
                sd.as_ptr(),
                ptr::null(),
                c"x86_64".as_ptr(),
                ptr::null(),
                &mut pre_emu,
            )
        };
        assert_eq!(rc_emu, GndliStatus::Ok.as_i32());
        assert_eq!(gndli_emu_set_jit(pre_emu, 1), GndliStatus::Ok.as_i32());

        // SAFETY: `pre_machine` is aligned and writable.
        let rc_m = unsafe { gndli_machine_new(1000, &mut pre_machine) };
        assert_eq!(rc_m, GndliStatus::Ok.as_i32());
        // SAFETY: Valid NUL-terminated strings.
        let rc_c = unsafe {
            gndli_machine_add_chip(
                pre_machine,
                0,
                c"pre0".as_ptr(),
                sd.as_ptr(),
                c"x86_64".as_ptr(),
                c"{\"use_jit\":true}".as_ptr(),
            )
        };
        assert_eq!(rc_c, GndliStatus::Ok.as_i32());

        let pre_spec = c"{\"quantum_ps\":1000,\"machines\":[{\"name\":\"m0\",\"chips\":[{\"id\":0,\"name\":\"c0\",\"isa\":\"x86:LE:64:default\",\"use_jit\":true}]}]}";
        // SAFETY: Valid pointers and C strings.
        let rc_pw = unsafe {
            gndli_world_from_spec_json(pre_spec.as_ptr(), sd.as_ptr(), ptr::null(), &mut pre_world)
        };
        assert_eq!(rc_pw, GndliStatus::Ok.as_i32());
    }

    // Latch Secure monotonically; Secure -> Secure is idempotent; Secure -> Standard rejected.
    assert_eq!(
        gndli_set_global_sandbox_mode(SANDBOX_SECURE),
        GndliStatus::Ok.as_i32()
    );
    assert_eq!(gndli_get_global_sandbox_mode(), SANDBOX_SECURE);
    assert_eq!(
        gndli_set_global_sandbox_mode(SANDBOX_SECURE),
        GndliStatus::Ok.as_i32()
    );
    assert_eq!(
        gndli_set_global_sandbox_mode(SANDBOX_STANDARD),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(gndli_get_global_sandbox_mode(), SANDBOX_SECURE);

    // Fresh sessions inherit Secure and reject Standard downgrade.
    let mut sess = INVALID_HANDLE;
    // SAFETY: `sess` is aligned and writable.
    let rc_sess = unsafe { gndli_session_new(&mut sess) };
    assert_eq!(rc_sess, GndliStatus::Ok.as_i32());
    assert_eq!(
        gndli_session_set_sandbox_mode(sess, SANDBOX_STANDARD),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(
        gndli_session_set_sandbox_mode(sess, SANDBOX_SECURE),
        GndliStatus::Ok.as_i32()
    );

    // Pre-existing `FfiSession` syncs to `Secure` on next use: blocks downgrade, enforces Secure
    // in MCP dispatch (rejecting JIT), and diffs cleanly against post-latch sessions.
    assert_eq!(
        gndli_session_set_sandbox_mode(pre_sess, SANDBOX_STANDARD),
        GndliStatus::InvalidArg.as_i32()
    );
    let mcp_jit_req = c"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"emu\",\"arguments\":{\"action\":\"run\",\"use_jit\":true}}}";
    let mut mcp_out: *mut c_char = ptr::null_mut();
    // SAFETY: Valid C string and aligned writable out pointer.
    let rc_mcp = unsafe { gndli_mcp_dispatch_json(pre_sess, mcp_jit_req.as_ptr(), &mut mcp_out) };
    assert_eq!(rc_mcp, GndliStatus::Ok.as_i32());
    assert!(!mcp_out.is_null());
    // SAFETY: `mcp_out` is a tracked UTF-8 C string from `gndli_mcp_dispatch_json`.
    let mcp_resp = unsafe { CStr::from_ptr(mcp_out) }
        .to_str()
        .expect("utf8")
        .to_owned();
    // SAFETY: `mcp_out` is owned and freed once.
    unsafe { gndli_string_free(mcp_out) };
    assert!(
        mcp_resp.contains("\"isError\":true") && mcp_resp.to_ascii_lowercase().contains("secure"),
        "expected pre-existing session MCP call to enforce Secure mode, got: {mcp_resp}"
    );

    // Diff between pre-latch session and post-latch session succeeds (both synced to Secure).
    let mut post_out: *mut c_char = ptr::null_mut();
    // SAFETY: Valid buffers and aligned out pointer.
    let rc_post_ld = unsafe {
        gndli_load_bytes(
            sess,
            [0xc3u8].as_ptr(),
            1,
            c"{\"arch\":\"x86_64\",\"endian\":\"little\",\"base\":4096,\"auto_isa\":false}"
                .as_ptr(),
            &mut post_out,
        )
    };
    assert_eq!(rc_post_ld, GndliStatus::Ok.as_i32());
    // SAFETY: Tracked pointer from `gndli_load_bytes`.
    unsafe { gndli_string_free(post_out) };
    let mut diff_out: *mut c_char = ptr::null_mut();
    // SAFETY: Valid handles and aligned writable out pointer.
    let rc_diff = unsafe { gndli_diff_bsim_json(pre_sess, sess, ptr::null(), &mut diff_out) };
    assert_eq!(rc_diff, GndliStatus::Ok.as_i32());
    // SAFETY: Tracked pointer from `gndli_diff_bsim_json`.
    unsafe { gndli_string_free(diff_out) };

    assert_eq!(gndli_session_free(pre_sess), GndliStatus::Ok.as_i32());
    assert_eq!(gndli_session_free(sess), GndliStatus::Ok.as_i32());

    // WorldSpec with chip `use_jit: true` is denied BEFORE even needing SLEIGH files.
    let jit_world_spec = c"{\"machines\":[{\"name\":\"m0\",\"chips\":[{\"id\":0,\"name\":\"c0\",\"isa\":\"x86:LE:64:default\",\"use_jit\":true}]}]}";
    let mut wh = INVALID_HANDLE;
    // SAFETY: Valid C string and aligned writable out pointer.
    let rc_w_jit = unsafe {
        gndli_world_from_spec_json(jit_world_spec.as_ptr(), ptr::null(), ptr::null(), &mut wh)
    };
    assert_eq!(rc_w_jit, GndliStatus::PolicyDenied.as_i32());
    assert_eq!(wh, INVALID_HANDLE);

    // Non-JIT empty world spec still succeeds under Secure.
    let safe_world_spec = c"{\"quantum_ps\":1000,\"stopped\":true}";
    // SAFETY: Valid C string and aligned writable out pointer.
    let rc_w_ok = unsafe {
        gndli_world_from_spec_json(safe_world_spec.as_ptr(), ptr::null(), ptr::null(), &mut wh)
    };
    assert_eq!(rc_w_ok, GndliStatus::Ok.as_i32());
    assert_eq!(gndli_world_free(wh), GndliStatus::Ok.as_i32());

    // Board creation with `use_jit = 1` is denied immediately (even before SLEIGH load).
    let mut mh_jit = INVALID_HANDLE;
    // SAFETY: Valid C strings and aligned writable out pointer.
    let rc_board_jit = unsafe {
        gndli_machine_new_board(
            c"aarch64_virt".as_ptr(),
            c"/nonexistent".as_ptr(),
            ptr::null(),
            1,
            &mut mh_jit,
        )
    };
    assert_eq!(rc_board_jit, GndliStatus::PolicyDenied.as_i32());
    assert_eq!(mh_jit, INVALID_HANDLE);

    // Pre-existing and fresh standalone emu/machine/world handles deny JIT while allowing non-JIT.
    if let Some(ref sd) = sd_c {
        let mut out: *mut c_char = ptr::null_mut();
        // Pre-existing handles that enabled JIT before the latch cannot run until JIT is disabled.
        // SAFETY: `out` is aligned and writable.
        let rc_pre_emu_run = unsafe { gndli_emu_run(pre_emu, 1, &mut out) };
        assert_eq!(rc_pre_emu_run, GndliStatus::PolicyDenied.as_i32());
        assert!(out.is_null());
        // SAFETY: `out` is aligned and writable.
        let rc_pre_m_run = unsafe { gndli_machine_run_quanta(pre_machine, 1, &mut out) };
        assert_eq!(rc_pre_m_run, GndliStatus::PolicyDenied.as_i32());
        assert!(out.is_null());
        // SAFETY: `out` is aligned and writable.
        let rc_pre_w_run = unsafe { gndli_world_run_quanta(pre_world, 1, &mut out) };
        assert_eq!(rc_pre_w_run, GndliStatus::PolicyDenied.as_i32());
        assert!(out.is_null());
        assert_eq!(gndli_world_free(pre_world), GndliStatus::Ok.as_i32());

        assert_eq!(
            gndli_emu_set_jit(pre_emu, 1),
            GndliStatus::PolicyDenied.as_i32()
        );
        assert_eq!(gndli_emu_set_jit(pre_emu, 0), GndliStatus::Ok.as_i32());
        assert_eq!(gndli_emu_free(pre_emu), GndliStatus::Ok.as_i32());

        assert_eq!(
            gndli_machine_chip_set_jit(pre_machine, 0, 1),
            GndliStatus::PolicyDenied.as_i32()
        );
        assert_eq!(
            gndli_machine_chip_set_jit(pre_machine, 0, 0),
            GndliStatus::Ok.as_i32()
        );
        // `add_chip` with `use_jit: true` denied.
        // SAFETY: Valid NUL-terminated strings.
        let rc_add_jit = unsafe {
            gndli_machine_add_chip(
                pre_machine,
                1,
                c"jit1".as_ptr(),
                sd.as_ptr(),
                c"x86_64".as_ptr(),
                c"{\"use_jit\":true}".as_ptr(),
            )
        };
        assert_eq!(rc_add_jit, GndliStatus::PolicyDenied.as_i32());
        assert_eq!(gndli_machine_free(pre_machine), GndliStatus::Ok.as_i32());

        // Fresh board with `use_jit = 0` succeeds, then `chip_set_jit(1)` is denied.
        let mut mh_ok = INVALID_HANDLE;
        // SAFETY: Valid pointers and NUL-terminated strings.
        let rc_board_ok = unsafe {
            gndli_machine_new_board(
                c"aarch64_virt".as_ptr(),
                sd.as_ptr(),
                ptr::null(),
                0,
                &mut mh_ok,
            )
        };
        assert_eq!(rc_board_ok, GndliStatus::Ok.as_i32());
        assert_eq!(
            gndli_machine_chip_set_jit(mh_ok, 0, 1),
            GndliStatus::PolicyDenied.as_i32()
        );
        assert_eq!(gndli_machine_free(mh_ok), GndliStatus::Ok.as_i32());

        // Under Secure, passing `cache_dir` to `emu_new`/`disasm_new`/`asm_new` must NEVER create
        // or write `.gisa` cache files on host disk.
        let pid = std::process::id();
        let no_write_cache = std::env::temp_dir().join(format!("gndli-secure-no-cache-{pid}"));
        if no_write_cache.exists() {
            std::fs::remove_dir_all(&no_write_cache).expect("cleanup stale temp cache dir");
        }
        let cd_c = CString::new(no_write_cache.to_string_lossy().as_ref()).expect("cache cstr");
        let mut dh = INVALID_HANDLE;
        // SAFETY: Valid C strings and aligned writable out pointer.
        let rc_d =
            unsafe { gndli_disasm_new(sd.as_ptr(), cd_c.as_ptr(), c"x86_64".as_ptr(), 0, &mut dh) };
        assert_eq!(rc_d, GndliStatus::Ok.as_i32());
        assert_eq!(gndli_disasm_free(dh), GndliStatus::Ok.as_i32());

        let mut ah = INVALID_HANDLE;
        // SAFETY: Valid C strings and aligned writable out pointer.
        let rc_a =
            unsafe { gndli_asm_new(sd.as_ptr(), cd_c.as_ptr(), c"x86_64".as_ptr(), 0, &mut ah) };
        assert_eq!(rc_a, GndliStatus::Ok.as_i32());
        assert_eq!(gndli_asm_free(ah), GndliStatus::Ok.as_i32());

        let mut eh = INVALID_HANDLE;
        // SAFETY: Valid C strings and aligned writable out pointer.
        let rc_e = unsafe {
            gndli_emu_new(
                sd.as_ptr(),
                cd_c.as_ptr(),
                c"x86_64".as_ptr(),
                ptr::null(),
                &mut eh,
            )
        };
        assert_eq!(rc_e, GndliStatus::Ok.as_i32());
        assert_eq!(gndli_emu_free(eh), GndliStatus::Ok.as_i32());
        assert!(
            !no_write_cache.exists(),
            "Secure mode must not create or write cache_dir `{}`",
            no_write_cache.display()
        );

        #[cfg(unix)]
        {
            let link_dir = std::env::temp_dir().join(format!("gndli-secure-sleigh-link-{pid}"));
            if link_dir.symlink_metadata().is_ok() {
                std::fs::remove_file(&link_dir).expect("remove stale symlink");
            }
            std::os::unix::fs::symlink(sleigh_dir.as_deref().expect("sd"), &link_dir)
                .expect("create symlink");
            let link_c = CString::new(link_dir.to_string_lossy().as_ref()).expect("link cstr");
            let mut sym_h = INVALID_HANDLE;
            // SAFETY: Valid C strings and aligned writable out pointer.
            let rc_sym_d = unsafe {
                gndli_disasm_new(
                    link_c.as_ptr(),
                    ptr::null(),
                    c"x86_64".as_ptr(),
                    0,
                    &mut sym_h,
                )
            };
            assert_eq!(rc_sym_d, GndliStatus::PolicyDenied.as_i32());
            // SAFETY: Valid C strings and aligned writable out pointer.
            let rc_sym_e = unsafe {
                gndli_emu_new(
                    link_c.as_ptr(),
                    ptr::null(),
                    c"x86_64".as_ptr(),
                    ptr::null(),
                    &mut sym_h,
                )
            };
            assert_eq!(rc_sym_e, GndliStatus::PolicyDenied.as_i32());
            std::fs::remove_file(&link_dir).expect("remove symlink");
        }
    }
}
