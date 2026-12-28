//! Integration tests for the 5 new Wave-2/3 `gndli-ffi` exports (`24/24` parity):
//! `gndli_session_set_no_decompile`, `gndli_format_ir_json`, `gndli_diff_bsim_json`,
//! `gndli_apply_migration_json`, and `gndli_for_each_function`.

use std::ffi::{CStr, CString, c_char, c_void};

use gndli_ffi::{
    GndliStatus, INVALID_HANDLE, gndli_apply_migration_json, gndli_decompile_json,
    gndli_diff_bsim_json, gndli_for_each_function, gndli_format_ir_json, gndli_last_error,
    gndli_load_bytes, gndli_project_info_json, gndli_session_free, gndli_session_new,
    gndli_session_set_no_decompile, gndli_session_set_sandbox_mode, gndli_set_symbol,
    gndli_string_free,
};
use serde_json::Value;

fn take_json(ptr: *mut c_char) -> Value {
    assert!(!ptr.is_null(), "expected non-null JSON pointer");
    // SAFETY: `ptr` was returned by `gndli-ffi` and is freed right after reading.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("utf8")
        .to_owned();
    // SAFETY: `ptr` is owned by this call and tracked in `gndli-ffi`.
    unsafe { gndli_string_free(ptr) };
    serde_json::from_str(&s).expect("valid json")
}

fn last_err() -> String {
    // SAFETY: `gndli_last_error` returns a valid NUL-terminated TLS string or static literal.
    unsafe { CStr::from_ptr(gndli_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn new_session() -> u64 {
    let mut h = 0u64;
    // SAFETY: `h` is aligned and writable.
    let rc = unsafe { gndli_session_new(&mut h) };
    assert_eq!(rc, GndliStatus::Ok.as_i32());
    h
}

fn load_raw_x64(h: u64, base: u64, code: &[u8]) {
    let opts = CString::new(format!(
        r#"{{"arch":"x86_64","endian":"little","base":{base}}}"#
    ))
    .expect("cstr");
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: Valid buffers, non-overlapping.
    let rc = unsafe { gndli_load_bytes(h, code.as_ptr(), code.len(), opts.as_ptr(), &mut out) };
    assert_eq!(rc, GndliStatus::Ok.as_i32());
    let _rep = take_json(out);
}

#[test]
fn no_decompile_policy_is_monotonic_and_allows_ir() {
    let h = new_session();
    // Invalid forbid values rejected.
    assert_eq!(
        gndli_session_set_no_decompile(h, 2),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(
        gndli_session_set_no_decompile(h, -1),
        GndliStatus::InvalidArg.as_i32()
    );
    // Allowed -> Allowed is a no-op.
    assert_eq!(
        gndli_session_set_no_decompile(h, 0),
        GndliStatus::Ok.as_i32()
    );
    // Allowed -> Forbidden succeeds; Forbidden -> Forbidden is idempotent; Forbidden -> Allowed fails.
    assert_eq!(
        gndli_session_set_no_decompile(h, 1),
        GndliStatus::Ok.as_i32()
    );
    assert_eq!(
        gndli_session_set_no_decompile(h, 1),
        GndliStatus::Ok.as_i32()
    );
    assert_eq!(
        gndli_session_set_no_decompile(h, 0),
        GndliStatus::InvalidArg.as_i32()
    );

    // Decompile fails immediately with PolicyDenied (-9) even with no binary loaded.
    let target = c"main";
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: Valid args.
    let rc = unsafe { gndli_decompile_json(h, target.as_ptr(), std::ptr::null(), &mut out) };
    assert_eq!(rc, GndliStatus::PolicyDenied.as_i32());
    assert!(out.is_null());

    // `gndli_format_ir_json` is NOT blocked by policy (returns NotFound on empty session).
    // SAFETY: Valid args.
    let rc_ir = unsafe { gndli_format_ir_json(h, target.as_ptr(), c"opt".as_ptr(), &mut out) };
    assert_eq!(rc_ir, GndliStatus::NotFound.as_i32());
    assert!(out.is_null());

    // Invalid IR mode rejected.
    // SAFETY: Valid args.
    let rc_bad_mode =
        unsafe { gndli_format_ir_json(h, target.as_ptr(), c"bogus".as_ptr(), &mut out) };
    assert_eq!(rc_bad_mode, GndliStatus::InvalidArg.as_i32());

    assert_eq!(gndli_session_free(h), GndliStatus::Ok.as_i32());
}

#[test]
fn diff_bsim_and_migrate_handles_without_leaking_policy() {
    let ha = new_session();
    let hb = new_session();
    let code = [
        0x55u8, 0x48, 0x89, 0xe5, 0xb8, 0x2a, 0x00, 0x00, 0x00, 0x5d, 0xc3,
    ];
    load_raw_x64(ha, 0x1000, &code);
    load_raw_x64(hb, 0x1000, &code);

    // Mark session A no-decompile; diffing against B must NOT tighten session B!
    assert_eq!(
        gndli_session_set_no_decompile(ha, 1),
        GndliStatus::Ok.as_i32()
    );

    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: Valid args.
    let rc = unsafe { gndli_diff_bsim_json(ha, hb, std::ptr::null(), &mut out) };
    assert_eq!(rc, GndliStatus::Ok.as_i32(), "err={}", last_err());
    let diff = take_json(out);
    assert_eq!(diff["mode"], "bsim");

    // Session B can still accept `forbid=0` (was not mutated by diffing against A).
    assert_eq!(
        gndli_session_set_no_decompile(hb, 0),
        GndliStatus::Ok.as_i32()
    );

    // Fast mode also accepted; unknown option rejected.
    // SAFETY: Valid args.
    let rc_fast =
        unsafe { gndli_diff_bsim_json(ha, hb, c"{\"mode\":\"fast\"}".as_ptr(), &mut out) };
    assert_eq!(rc_fast, GndliStatus::Ok.as_i32());
    let fast = take_json(out);
    assert_eq!(fast["mode"], "fast");

    // SAFETY: Valid args.
    let rc_bad = unsafe { gndli_diff_bsim_json(ha, hb, c"{\"bogus\":1}".as_ptr(), &mut out) };
    assert_eq!(rc_bad, GndliStatus::InvalidArg.as_i32());

    // Self-migration rejected.
    // SAFETY: Valid args.
    let rc_self = unsafe { gndli_apply_migration_json(ha, ha, std::ptr::null(), &mut out) };
    assert_eq!(rc_self, GndliStatus::InvalidArg.as_i32());

    // Migration dry_run and apply succeed.
    let mut rev = 0u64;
    // SAFETY: Valid args.
    let rc_sym = unsafe { gndli_set_symbol(ha, 0x1000, c"answer".as_ptr(), &mut rev) };
    assert_eq!(rc_sym, GndliStatus::Ok.as_i32());
    // SAFETY: Valid args.
    let rc_mig =
        unsafe { gndli_apply_migration_json(ha, hb, c"{\"dry_run\":true}".as_ptr(), &mut out) };
    assert_eq!(rc_mig, GndliStatus::Ok.as_i32(), "err={}", last_err());
    let mig = take_json(out);
    assert_eq!(mig["action"], "migrate");
    assert_eq!(mig["dry_run"], true);

    // Partial nested `MigrationOptions` succeeds; unknown nested field is rejected.
    // SAFETY: Valid args.
    let rc_partial = unsafe {
        gndli_apply_migration_json(
            ha,
            hb,
            c"{\"dry_run\":true,\"options\":{\"copy_comments\":false}}".as_ptr(),
            &mut out,
        )
    };
    assert_eq!(rc_partial, GndliStatus::Ok.as_i32(), "err={}", last_err());
    let _p = take_json(out);
    // SAFETY: Valid args.
    let rc_nested_bad = unsafe {
        gndli_apply_migration_json(
            ha,
            hb,
            c"{\"dry_run\":true,\"options\":{\"bogus_nested\":true}}".as_ptr(),
            &mut out,
        )
    };
    assert_ne!(rc_nested_bad, GndliStatus::Ok.as_i32());

    assert_eq!(gndli_session_free(ha), GndliStatus::Ok.as_i32());
    assert_eq!(gndli_session_free(hb), GndliStatus::Ok.as_i32());
}

struct CbCtx {
    handle: u64,
    seen: Vec<(u64, String)>,
    stop_after: usize,
    stop_rc: i32,
}

unsafe extern "C" fn visit_cb(
    _fid: u64,
    entry: u64,
    _size: u64,
    name: *const c_char,
    user_data: *mut c_void,
) -> i32 {
    // SAFETY: `user_data` points to `CbCtx` for the duration of `gndli_for_each_function`.
    let ctx = unsafe { &mut *user_data.cast::<CbCtx>() };
    // SAFETY: `name` is valid for the duration of this callback invocation.
    let s = unsafe { CStr::from_ptr(name) }
        .to_str()
        .unwrap_or("")
        .to_owned();
    ctx.seen.push((entry, s));

    // Re-entrant read-only call on the same handle must NOT deadlock!
    let mut info_ptr: *mut c_char = std::ptr::null_mut();
    // SAFETY: Valid aligned out pointer.
    let rc_info = unsafe { gndli_project_info_json(ctx.handle, &mut info_ptr) };
    assert_eq!(rc_info, GndliStatus::Ok.as_i32());
    // SAFETY: Tracked pointer from `gndli_project_info_json`.
    unsafe { gndli_string_free(info_ptr) };

    if ctx.seen.len() >= ctx.stop_after {
        ctx.stop_rc
    } else {
        0
    }
}

fn build_elf64_with_three_funcs() -> Vec<u8> {
    // Minimal ELF64 LE with 1 PT_LOAD (.text at 0x401000, file 0x1000) + .shstrtab + .strtab + .symtab.
    let mut buf = vec![0u8; 0x1400];
    let shstrtab: &[u8] = b"\0.text\0.shstrtab\0.strtab\0.symtab\0";
    let strtab: &[u8] = b"\0fn_b\0fn_a\0fn_c\0";
    let text_off = 0x1000usize;
    let shstr_off = 0x1040usize;
    let str_off = 0x1080usize;
    let sym_off = 0x1100usize;
    let shdr_off = 0x1200usize;

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELF64
    buf[5] = 1; // LE
    buf[6] = 1;
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&0x40_1000u64.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[40..48].copy_from_slice(&(shdr_off as u64).to_le_bytes()); // e_shoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes());
    buf[54..56].copy_from_slice(&56u16.to_le_bytes());
    buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    buf[60..62].copy_from_slice(&5u16.to_le_bytes()); // e_shnum
    buf[62..64].copy_from_slice(&2u16.to_le_bytes()); // e_shstrndx = 2

    // PT_LOAD
    buf[64..68].copy_from_slice(&1u32.to_le_bytes());
    buf[68..72].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    buf[72..80].copy_from_slice(&(text_off as u64).to_le_bytes());
    buf[80..88].copy_from_slice(&0x40_1000u64.to_le_bytes());
    buf[88..96].copy_from_slice(&0x40_1000u64.to_le_bytes());
    buf[96..104].copy_from_slice(&0x40u64.to_le_bytes());
    buf[104..112].copy_from_slice(&0x40u64.to_le_bytes());
    buf[112..120].copy_from_slice(&0x1000u64.to_le_bytes());

    buf[text_off..text_off + 0x40].fill(0xc3);
    buf[shstr_off..shstr_off + shstrtab.len()].copy_from_slice(shstrtab);
    buf[str_off..str_off + strtab.len()].copy_from_slice(strtab);

    // .symtab: null + 3 STB_GLOBAL STT_FUNC symbols (deliberately unsorted by address).
    let syms: [(u32, u64, u64); 3] = [
        (1, 0x40_1008, 8),  // fn_b
        (6, 0x40_1000, 8),  // fn_a
        (11, 0x40_1010, 8), // fn_c
    ];
    for (i, (name_off, val, sz)) in syms.into_iter().enumerate() {
        let base = sym_off + (i + 1) * 24;
        buf[base..base + 4].copy_from_slice(&name_off.to_le_bytes());
        buf[base + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
        buf[base + 6..base + 8].copy_from_slice(&1u16.to_le_bytes()); // shndx = .text
        buf[base + 8..base + 16].copy_from_slice(&val.to_le_bytes());
        buf[base + 16..base + 24].copy_from_slice(&sz.to_le_bytes());
    }

    let wr_sh = |b: &mut [u8],
                 idx: usize,
                 name: u32,
                 ty: u32,
                 flags: u64,
                 addr: u64,
                 off: usize,
                 sz: usize,
                 link: u32,
                 info: u32,
                 entsz: u64| {
        let s = shdr_off + idx * 64;
        b[s..s + 4].copy_from_slice(&name.to_le_bytes());
        b[s + 4..s + 8].copy_from_slice(&ty.to_le_bytes());
        b[s + 8..s + 16].copy_from_slice(&flags.to_le_bytes());
        b[s + 16..s + 24].copy_from_slice(&addr.to_le_bytes());
        b[s + 24..s + 32].copy_from_slice(&(off as u64).to_le_bytes());
        b[s + 32..s + 40].copy_from_slice(&(sz as u64).to_le_bytes());
        b[s + 40..s + 44].copy_from_slice(&link.to_le_bytes());
        b[s + 44..s + 48].copy_from_slice(&info.to_le_bytes());
        b[s + 48..s + 56].copy_from_slice(&1u64.to_le_bytes());
        b[s + 56..s + 64].copy_from_slice(&entsz.to_le_bytes());
    };
    wr_sh(&mut buf, 1, 1, 1, 6, 0x40_1000, text_off, 0x40, 0, 0, 0); // .text
    wr_sh(&mut buf, 2, 7, 3, 0, 0, shstr_off, shstrtab.len(), 0, 0, 0); // .shstrtab
    wr_sh(&mut buf, 3, 17, 3, 0, 0, str_off, strtab.len(), 0, 0, 0); // .strtab
    wr_sh(&mut buf, 4, 25, 2, 0, 0, sym_off, 4 * 24, 3, 1, 24); // .symtab
    buf
}

#[test]
fn for_each_function_propagates_callback_rc_and_is_reentrant() {
    let h = new_session();
    // Null callback rejected.
    let mut visited = 99usize;
    // SAFETY: Valid out_visited pointer.
    let rc_null_cb =
        unsafe { gndli_for_each_function(h, None, std::ptr::null_mut(), &mut visited) };
    assert_eq!(rc_null_cb, GndliStatus::NullPointer.as_i32());
    assert_eq!(visited, 0);

    let elf = build_elf64_with_three_funcs();
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: Valid non-overlapping buffers.
    let rc_load = unsafe {
        gndli_load_bytes(
            h,
            elf.as_ptr(),
            elf.len(),
            c"{\"auto_isa\":false}".as_ptr(),
            &mut out,
        )
    };
    assert_eq!(rc_load, GndliStatus::Ok.as_i32(), "err={}", last_err());
    let _rep = take_json(out);

    // Early stop with positive custom code `42` after 2 items.
    let mut ctx = CbCtx {
        handle: h,
        seen: Vec::new(),
        stop_after: 2,
        stop_rc: 42,
    };
    // SAFETY: `ctx` outlives call; `visit_cb` matches signature.
    let rc = unsafe {
        gndli_for_each_function(
            h,
            Some(visit_cb),
            (&raw mut ctx).cast::<c_void>(),
            &mut visited,
        )
    };
    assert_eq!(rc, 42);
    assert_eq!(visited, 2);
    assert_eq!(ctx.seen.len(), 2);
    assert!(ctx.seen[0].0 <= ctx.seen[1].0);

    // Negative custom abort code `-123` propagated verbatim.
    let mut ctx_neg = CbCtx {
        handle: h,
        seen: Vec::new(),
        stop_after: 1,
        stop_rc: -123,
    };
    // SAFETY: Valid pointers.
    let rc_neg = unsafe {
        gndli_for_each_function(
            h,
            Some(visit_cb),
            (&raw mut ctx_neg).cast::<c_void>(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc_neg, -123);
    assert_eq!(ctx_neg.seen.len(), 1);

    assert_eq!(gndli_session_free(h), GndliStatus::Ok.as_i32());
}

#[test]
fn sandbox_mode_is_monotonic_and_blocks_cross_mode_diff() {
    assert_eq!(
        gndli_session_set_sandbox_mode(INVALID_HANDLE, 0),
        GndliStatus::InvalidHandle.as_i32()
    );
    let ha = new_session();
    let hb = new_session();
    assert_eq!(
        gndli_session_set_sandbox_mode(ha, 2),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(
        gndli_session_set_sandbox_mode(ha, u32::MAX),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(
        gndli_session_set_sandbox_mode(ha, 0),
        GndliStatus::Ok.as_i32()
    );
    assert_eq!(
        gndli_session_set_sandbox_mode(ha, 1),
        GndliStatus::Ok.as_i32()
    );
    assert_eq!(
        gndli_session_set_sandbox_mode(ha, 1),
        GndliStatus::Ok.as_i32()
    );
    assert_eq!(
        gndli_session_set_sandbox_mode(ha, 0),
        GndliStatus::InvalidArg.as_i32()
    );

    let code = [0xc3u8];
    load_raw_x64(ha, 0x1000, &code);
    load_raw_x64(hb, 0x1000, &code);
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: `out` is aligned and writable.
    let rc_mismatch = unsafe { gndli_diff_bsim_json(ha, hb, std::ptr::null(), &mut out) };
    assert_eq!(rc_mismatch, GndliStatus::InvalidArg.as_i32());
    assert!(out.is_null());

    // Tightening `hb` to `Secure` allows diffing again.
    assert_eq!(
        gndli_session_set_sandbox_mode(hb, 1),
        GndliStatus::Ok.as_i32()
    );
    // SAFETY: `out` is aligned and writable.
    let rc_ok = unsafe { gndli_diff_bsim_json(ha, hb, std::ptr::null(), &mut out) };
    assert_eq!(rc_ok, GndliStatus::Ok.as_i32(), "err={}", last_err());
    let _diff = take_json(out);

    assert_eq!(gndli_session_free(ha), GndliStatus::Ok.as_i32());
    assert_eq!(gndli_session_free(hb), GndliStatus::Ok.as_i32());
}
