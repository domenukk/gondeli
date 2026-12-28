// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for additive `gndli_emu_*` and `gndli_machine_*` C11 ABI pointer guards,
//! cross-kind handle rejection, and lifecycle safety.

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

use gndli_ffi::{
    GndliStatus, INVALID_HANDLE, MAX_FFI_BYTES, MAX_FFI_MEM_MAP_BYTES, MAX_FFI_TAINT_BYTES,
    gndli_check_no_rwx, gndli_emu_begin_dirty_log, gndli_emu_free, gndli_emu_get_mem_taint,
    gndli_emu_get_pc, gndli_emu_get_reg_taint, gndli_emu_load_elf, gndli_emu_mem_map,
    gndli_emu_mem_protect, gndli_emu_mem_read, gndli_emu_mem_unmap, gndli_emu_mem_write,
    gndli_emu_new, gndli_emu_new_gisa, gndli_emu_reg_read, gndli_emu_restore,
    gndli_emu_restore_dirty, gndli_emu_run, gndli_emu_set_code_hook, gndli_emu_set_jit,
    gndli_emu_set_pc, gndli_emu_set_sanitizers_json, gndli_emu_set_taint_mode, gndli_emu_snapshot,
    gndli_emu_snapshot_free, gndli_emu_taint_mem, gndli_emu_taint_reg, gndli_last_error,
    gndli_machine_add_chip, gndli_machine_chip_add_mmio, gndli_machine_chip_get_pc,
    gndli_machine_chip_info_json, gndli_machine_chip_map_ram, gndli_machine_chip_reg_write,
    gndli_machine_chip_reset_ex, gndli_machine_chip_set_pc, gndli_machine_chip_write_ram,
    gndli_machine_free, gndli_machine_new, gndli_machine_new_board, gndli_machine_restore,
    gndli_machine_run_quanta, gndli_machine_snapshot, gndli_machine_snapshot_free,
    gndli_machine_ttd_free, gndli_machine_ttd_info_json, gndli_machine_ttd_record,
    gndli_machine_ttd_seek, gndli_machine_ttd_start, gndli_session_free, gndli_session_new,
    gndli_string_free,
};

fn last_err() -> String {
    // SAFETY: `gndli_last_error` always returns a valid NUL-terminated TLS string or literal.
    unsafe { CStr::from_ptr(gndli_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn take_str(ptr: *mut c_char) -> String {
    assert!(!ptr.is_null());
    // SAFETY: `ptr` was allocated by `gndli-ffi` and is freed immediately below.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("utf8")
        .to_owned();
    // SAFETY: `ptr` is tracked by `gndli-ffi`.
    unsafe { gndli_string_free(ptr) };
    s
}

#[test]
fn emu_pointer_validation_and_size_bounds() {
    let mut rwx_count = usize::MAX;
    // SAFETY: `rwx_count` is aligned and writable.
    let rc_rwx = unsafe { gndli_check_no_rwx(&mut rwx_count) };
    assert_eq!(rc_rwx, 0);
    assert_eq!(rwx_count, 0);

    // SAFETY: Null pointer must fail cleanly without dereference.
    let rc_null_rwx = unsafe { gndli_check_no_rwx(std::ptr::null_mut()) };
    assert_eq!(rc_null_rwx, GndliStatus::NullPointer.as_i32());

    let mut out_h = 0xdead_beefu64;
    // SAFETY: Null `sleigh_dir` rejected without dereferencing; `out_handle` is valid.
    let rc_null_sd = unsafe {
        gndli_emu_new(
            std::ptr::null(),
            std::ptr::null(),
            c"x86_64".as_ptr(),
            std::ptr::null(),
            &mut out_h,
        )
    };
    assert_eq!(rc_null_sd, GndliStatus::NullPointer.as_i32());

    let unaligned: *mut u64 = std::ptr::without_provenance_mut(3);
    // SAFETY: Rejected on alignment check before dereference.
    let rc_align = unsafe { gndli_emu_new_gisa(c"x".as_ptr().cast::<u8>(), 1, unaligned) };
    assert_eq!(rc_align, GndliStatus::InvalidArg.as_i32());

    let mut slot = 0u64;
    let raw_ptr = (&raw const slot).cast::<u8>();
    // SAFETY: Same 8-byte object passed as input and output; overlap rejected before write.
    let rc_ov = unsafe { gndli_emu_new_gisa(raw_ptr, 8, &mut slot) };
    assert_eq!(rc_ov, GndliStatus::InvalidArg.as_i32());

    let dummy = 0u8;
    // SAFETY: Rejected because `len > MAX_FFI_BYTES`.
    let rc_big_gisa = unsafe { gndli_emu_new_gisa(&dummy, MAX_FFI_BYTES + 1, &mut out_h) };
    assert_eq!(rc_big_gisa, GndliStatus::TooLarge.as_i32());

    // SAFETY: Rejected because `len > MAX_FFI_BYTES`.
    let rc_big_rd = unsafe {
        gndli_emu_mem_read(
            INVALID_HANDLE,
            0,
            (&raw mut out_h).cast::<u8>(),
            MAX_FFI_BYTES + 1,
        )
    };
    assert_eq!(rc_big_rd, GndliStatus::TooLarge.as_i32());

    // SAFETY: Rejected because `len > MAX_FFI_BYTES`.
    let rc_big_wr = unsafe { gndli_emu_mem_write(INVALID_HANDLE, 0, &dummy, MAX_FFI_BYTES + 1) };
    assert_eq!(rc_big_wr, GndliStatus::TooLarge.as_i32());

    assert_eq!(
        gndli_emu_free(INVALID_HANDLE),
        GndliStatus::InvalidHandle.as_i32()
    );
    assert_eq!(
        gndli_emu_snapshot_free(INVALID_HANDLE),
        GndliStatus::InvalidHandle.as_i32()
    );
    assert_eq!(
        gndli_emu_mem_map(INVALID_HANDLE, 0, 0x1000, 7),
        GndliStatus::InvalidHandle.as_i32()
    );
    assert_eq!(
        gndli_emu_set_jit(INVALID_HANDLE, 2),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(
        gndli_emu_begin_dirty_log(INVALID_HANDLE),
        GndliStatus::InvalidHandle.as_i32()
    );

    // SAFETY: Null `out_pages` is allowed; invalid `keep_active` fails before touching it.
    let rc_dirty = unsafe { gndli_emu_restore_dirty(INVALID_HANDLE, 9, std::ptr::null_mut()) };
    assert_eq!(rc_dirty, GndliStatus::InvalidArg.as_i32());

    assert_eq!(
        gndli_emu_set_taint_mode(INVALID_HANDLE, 99),
        GndliStatus::InvalidHandle.as_i32()
    );

    // SAFETY: Valid `out_pc`; invalid handle rejected before write.
    let rc_pc = unsafe { gndli_emu_get_pc(INVALID_HANDLE, &mut out_h) };
    assert_eq!(rc_pc, GndliStatus::InvalidHandle.as_i32());

    let out_lo = &raw mut out_h;
    // SAFETY: Overlapping `out_lo` and `out_hi` rejected before write.
    let rc_reg_ov = unsafe { gndli_emu_reg_read(INVALID_HANDLE, c"RAX".as_ptr(), out_lo, out_lo) };
    assert_eq!(rc_reg_ov, GndliStatus::InvalidArg.as_i32());

    // SAFETY: Valid `out_snap`; invalid handle rejected.
    let rc_snap = unsafe { gndli_emu_snapshot(INVALID_HANDLE, &mut out_h) };
    assert_eq!(rc_snap, GndliStatus::InvalidHandle.as_i32());
    assert_eq!(
        gndli_emu_restore(INVALID_HANDLE, INVALID_HANDLE),
        GndliStatus::InvalidHandle.as_i32()
    );

    let mut out_elf: *mut c_char = std::ptr::without_provenance_mut(0x5555);
    let self_bytes = (&raw const out_elf).cast::<u8>();
    // SAFETY: Overlapping `data` and `out_json` with `len > MAX_FFI_BYTES` returns `TooLarge`
    // without overwriting `out_json`.
    let rc_elf_big_ov = unsafe {
        gndli_emu_load_elf(
            INVALID_HANDLE,
            self_bytes,
            MAX_FFI_BYTES + 1,
            std::ptr::null(),
            &mut out_elf,
        )
    };
    assert_eq!(rc_elf_big_ov, GndliStatus::TooLarge.as_i32());
    assert!(!out_elf.is_null());

    // SAFETY: Null `data` clears validated non-overlapping `out_json` to NULL.
    let rc_elf_null = unsafe {
        gndli_emu_load_elf(
            INVALID_HANDLE,
            std::ptr::null(),
            4,
            std::ptr::null(),
            &mut out_elf,
        )
    };
    assert_eq!(rc_elf_null, GndliStatus::NullPointer.as_i32());
    assert!(out_elf.is_null());
}

unsafe extern "C" fn dummy_mmio(
    _off: u64,
    _sz: u32,
    _is_write: i32,
    _val: *mut u64,
    _ud: *mut c_void,
) -> i32 {
    0
}

#[test]
fn machine_empty_lifecycle_ttd_and_cross_kind_handles() {
    let mut sh = 0u64;
    // SAFETY: `sh` is aligned and writable.
    let rc_sh = unsafe { gndli_session_new(&mut sh) };
    assert_eq!(rc_sh, 0);
    assert_eq!(gndli_emu_free(sh), GndliStatus::InvalidHandle.as_i32());
    assert_eq!(gndli_machine_free(sh), GndliStatus::InvalidHandle.as_i32());

    let mut mh = 0u64;
    // SAFETY: `mh` is aligned and writable.
    let rc_mh = unsafe { gndli_machine_new(1000, &mut mh) };
    assert_eq!(rc_mh, 0, "{}", last_err());
    assert_eq!(gndli_session_free(mh), GndliStatus::InvalidHandle.as_i32());
    assert_eq!(gndli_emu_free(mh), GndliStatus::InvalidHandle.as_i32());

    let mut bh = 0u64;
    // SAFETY: Valid C strings and non-overlapping `bh`.
    let rc_bd = unsafe {
        gndli_machine_new_board(
            c"bogus_board".as_ptr(),
            c"/tmp".as_ptr(),
            std::ptr::null(),
            0,
            &mut bh,
        )
    };
    assert_eq!(rc_bd, GndliStatus::InvalidArg.as_i32());
    assert_eq!(bh, INVALID_HANDLE);

    // SAFETY: Valid string; `cb` is None.
    let rc_null_cb = unsafe {
        gndli_machine_chip_add_mmio(
            mh,
            0,
            0x1000,
            0x100,
            c"dev".as_ptr(),
            None,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc_null_cb, GndliStatus::NullPointer.as_i32());

    // SAFETY: Valid string and callback; zero size rejected.
    let rc_zero_sz = unsafe {
        gndli_machine_chip_add_mmio(
            mh,
            0,
            0x1000,
            0,
            c"dev".as_ptr(),
            Some(dummy_mmio),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc_zero_sz, GndliStatus::InvalidArg.as_i32());

    let mut out_ptr: *mut c_char = std::ptr::without_provenance_mut(0x1234);
    // SAFETY: `out_ptr` is aligned and writable.
    let rc_missing = unsafe { gndli_machine_chip_info_json(mh, 77, &mut out_ptr) };
    assert_eq!(rc_missing, GndliStatus::NotFound.as_i32());
    assert!(out_ptr.is_null());

    // SAFETY: Valid C strings; empty name rejected.
    let rc_empty = unsafe {
        gndli_machine_add_chip(
            mh,
            0,
            c"  ".as_ptr(),
            c"/tmp".as_ptr(),
            c"x86_64".as_ptr(),
            std::ptr::null(),
        )
    };
    assert_eq!(rc_empty, GndliStatus::InvalidArg.as_i32());

    let mut snap = 0u64;
    // SAFETY: `snap` is aligned and writable.
    let rc_snap = unsafe { gndli_machine_snapshot(mh, &mut snap) };
    assert_eq!(rc_snap, 0, "{}", last_err());
    assert_eq!(gndli_machine_restore(mh, snap), 0, "{}", last_err());
    assert_eq!(gndli_machine_snapshot_free(snap), 0);
    assert_eq!(
        gndli_machine_snapshot_free(snap),
        GndliStatus::InvalidHandle.as_i32()
    );

    let mut ttd = 0u64;
    // SAFETY: `ttd` is aligned and writable.
    let rc_ttd = unsafe { gndli_machine_ttd_start(mh, 1, &mut ttd) };
    assert_eq!(rc_ttd, 0, "{}", last_err());
    let mut j: *mut c_char = std::ptr::null_mut();
    // SAFETY: `j` is aligned and writable.
    let rc_rec = unsafe { gndli_machine_ttd_record(ttd, mh, 2, &mut j) };
    assert_eq!(rc_rec, 0, "{}", last_err());
    let _rec = take_str(j);
    // SAFETY: `j` is aligned and writable.
    let rc_info = unsafe { gndli_machine_ttd_info_json(ttd, &mut j) };
    assert_eq!(rc_info, 0, "{}", last_err());
    let info = take_str(j);
    assert!(info.contains("max_time_ps"));
    // SAFETY: `j` is aligned and writable.
    let rc_seek = unsafe { gndli_machine_ttd_seek(ttd, mh, 1000, &mut j) };
    assert_eq!(rc_seek, 0, "{}", last_err());
    let _sk = take_str(j);
    assert_eq!(gndli_machine_ttd_free(ttd), 0);
    assert_eq!(
        gndli_machine_ttd_free(ttd),
        GndliStatus::InvalidHandle.as_i32()
    );

    assert_eq!(gndli_machine_free(mh), 0);
    assert_eq!(gndli_machine_free(mh), GndliStatus::InvalidHandle.as_i32());
    assert_eq!(gndli_session_free(sh), 0);
}

#[test]
fn machine_chip_reset_ex_validation_and_missing_chip() {
    let mut mh = 0u64;
    // SAFETY: `mh` is aligned and writable.
    let rc_new = unsafe { gndli_machine_new(1000, &mut mh) };
    assert_eq!(rc_new, 0);

    // Missing chip returns NotFound even with NULL options.
    // SAFETY: `opts_json` may be NULL.
    let rc_missing = unsafe { gndli_machine_chip_reset_ex(mh, 9, std::ptr::null()) };
    assert_eq!(rc_missing, GndliStatus::NotFound.as_i32());
    // Invalid handle rejected.
    // SAFETY: `opts_json` may be NULL.
    let rc_bad_h = unsafe { gndli_machine_chip_reset_ex(INVALID_HANDLE, 0, std::ptr::null()) };
    assert_eq!(rc_bad_h, GndliStatus::InvalidHandle.as_i32());
    // Invalid UTF-8 rejected.
    let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
    // SAFETY: `bad_utf8` is NUL-terminated.
    let rc_utf8 = unsafe { gndli_machine_chip_reset_ex(mh, 0, bad_utf8.as_ptr().cast::<c_char>()) };
    assert_eq!(rc_utf8, GndliStatus::InvalidUtf8.as_i32());
    assert_eq!(gndli_machine_free(mh), 0);
}

#[test]
fn mem_map_and_taint_caps_reject_oversized_and_overflow() {
    let invalid = GndliStatus::InvalidArg.as_i32();
    let too_large = GndliStatus::TooLarge.as_i32();
    let mut mh = 0u64;
    // SAFETY: `mh` is aligned and writable.
    assert_eq!(unsafe { gndli_machine_new(1000, &mut mh) }, 0);

    for bad_size in [0u64, MAX_FFI_MEM_MAP_BYTES + 1, 1u64 << 50] {
        assert_eq!(gndli_emu_mem_map(INVALID_HANDLE, 0, bad_size, 7), invalid);
        assert_eq!(gndli_emu_mem_unmap(INVALID_HANDLE, 0, bad_size), invalid);
        assert_eq!(
            gndli_emu_mem_protect(INVALID_HANDLE, 0, bad_size, 7),
            invalid
        );
        assert_eq!(gndli_machine_chip_map_ram(mh, 0, 0, bad_size, 7), invalid);
    }
    let wrap_addr = u64::MAX - 0x0fff;
    assert_eq!(
        gndli_emu_mem_map(INVALID_HANDLE, wrap_addr, 0x2000, 7),
        invalid
    );
    assert_eq!(
        gndli_emu_mem_unmap(INVALID_HANDLE, wrap_addr, 0x2000),
        invalid
    );
    assert_eq!(
        gndli_emu_mem_protect(INVALID_HANDLE, wrap_addr, 0x2000, 7),
        invalid
    );
    assert_eq!(
        gndli_machine_chip_map_ram(mh, 0, wrap_addr, 0x2000, 7),
        invalid
    );

    assert_eq!(
        gndli_emu_taint_mem(INVALID_HANDLE, 0, MAX_FFI_TAINT_BYTES + 1, 1),
        too_large
    );
    assert_eq!(
        gndli_emu_taint_mem(INVALID_HANDLE, u64::MAX - 4, 8, 1),
        too_large
    );
    let mut tag = 0u32;
    // SAFETY: `tag` is aligned and writable.
    let rc_taint_big =
        unsafe { gndli_emu_get_mem_taint(INVALID_HANDLE, 0, MAX_FFI_TAINT_BYTES + 1, &mut tag) };
    assert_eq!(rc_taint_big, too_large);
    // SAFETY: `tag` is aligned and writable.
    let rc_taint_wrap =
        unsafe { gndli_emu_get_mem_taint(INVALID_HANDLE, u64::MAX - 4, 8, &mut tag) };
    assert_eq!(rc_taint_wrap, too_large);
    assert_eq!(gndli_machine_free(mh), 0);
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
fn machine_snapshot_and_ttd_reject_mismatched_identity() {
    let mut m1 = 0u64;
    let mut m2 = 0u64;
    // SAFETY: Aligned, writable handles.
    assert_eq!(unsafe { gndli_machine_new(1000, &mut m1) }, 0);
    // SAFETY: Aligned, writable handles.
    assert_eq!(unsafe { gndli_machine_new(2000, &mut m2) }, 0);

    let mut snap1 = 0u64;
    // SAFETY: `snap1` is aligned and writable.
    assert_eq!(unsafe { gndli_machine_snapshot(m1, &mut snap1) }, 0);
    assert_eq!(
        gndli_machine_restore(m2, snap1),
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(gndli_machine_restore(m1, snap1), 0);

    let mut ttd1 = 0u64;
    // SAFETY: `ttd1` is aligned and writable.
    assert_eq!(unsafe { gndli_machine_ttd_start(m1, 1, &mut ttd1) }, 0);
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: `out` is aligned and writable.
    let rc_rec_mis = unsafe { gndli_machine_ttd_record(ttd1, m2, 1, &mut out) };
    assert_eq!(rc_rec_mis, GndliStatus::InvalidArg.as_i32());
    assert!(out.is_null());
    // SAFETY: `out` is aligned and writable.
    let rc_seek_mis = unsafe { gndli_machine_ttd_seek(ttd1, m2, 0, &mut out) };
    assert_eq!(rc_seek_mis, GndliStatus::InvalidArg.as_i32());
    assert!(out.is_null());
    // `m2` must remain unpoisoned after rejecting the mismatched snapshot/TTD.
    // SAFETY: `out` is aligned and writable.
    assert_eq!(unsafe { gndli_machine_run_quanta(m2, 1, &mut out) }, 0);
    let _rep = take_str(out);

    assert_eq!(gndli_machine_ttd_free(ttd1), 0);
    assert_eq!(gndli_machine_snapshot_free(snap1), 0);

    if let Some(sd) = find_sleigh_dir() {
        let sd_c = CString::new(sd).expect("sleigh_dir cstr");
        let mut ma = 0u64;
        let mut mb = 0u64;
        // SAFETY: Aligned, writable handles.
        assert_eq!(unsafe { gndli_machine_new(1000, &mut ma) }, 0);
        // SAFETY: Aligned, writable handles.
        assert_eq!(unsafe { gndli_machine_new(1000, &mut mb) }, 0);
        // SAFETY: Valid C strings.
        let rc_add_a = unsafe {
            gndli_machine_add_chip(
                ma,
                0,
                c"cpu0".as_ptr(),
                sd_c.as_ptr(),
                c"x86_64".as_ptr(),
                std::ptr::null(),
            )
        };
        assert_eq!(rc_add_a, 0, "{}", last_err());
        // SAFETY: Valid C strings.
        let rc_add_b = unsafe {
            gndli_machine_add_chip(
                mb,
                0,
                c"cpu0".as_ptr(),
                sd_c.as_ptr(),
                c"aarch64".as_ptr(),
                std::ptr::null(),
            )
        };
        assert_eq!(rc_add_b, 0, "{}", last_err());
        let mut sa = 0u64;
        let mut ta = 0u64;
        // SAFETY: Aligned, writable handles.
        assert_eq!(unsafe { gndli_machine_snapshot(ma, &mut sa) }, 0);
        // SAFETY: Aligned, writable handles.
        assert_eq!(unsafe { gndli_machine_ttd_start(ma, 1, &mut ta) }, 0);
        assert_eq!(
            gndli_machine_restore(mb, sa),
            GndliStatus::InvalidArg.as_i32()
        );
        // SAFETY: `out` is aligned and writable.
        let rc_rec_isa = unsafe { gndli_machine_ttd_record(ta, mb, 1, &mut out) };
        assert_eq!(rc_rec_isa, GndliStatus::InvalidArg.as_i32());
        // Adding a second chip invalidates earlier snapshot/TTD against `ma` itself.
        // SAFETY: Valid C strings.
        let rc_add_a2 = unsafe {
            gndli_machine_add_chip(
                ma,
                1,
                c"cpu1".as_ptr(),
                sd_c.as_ptr(),
                c"x86_64".as_ptr(),
                std::ptr::null(),
            )
        };
        assert_eq!(rc_add_a2, 0);
        assert_eq!(
            gndli_machine_restore(ma, sa),
            GndliStatus::InvalidArg.as_i32()
        );
        // SAFETY: `out` is aligned and writable.
        let rc_seek_a2 = unsafe { gndli_machine_ttd_seek(ta, ma, 0, &mut out) };
        assert_eq!(rc_seek_a2, GndliStatus::InvalidArg.as_i32());
        assert_eq!(gndli_machine_ttd_free(ta), 0);
        assert_eq!(gndli_machine_snapshot_free(sa), 0);
        assert_eq!(gndli_machine_free(ma), 0);
        assert_eq!(gndli_machine_free(mb), 0);
    }

    assert_eq!(gndli_machine_free(m1), 0);
    assert_eq!(gndli_machine_free(m2), 0);
}

struct DrainCtx {
    magic: u64,
    entered: Arc<Barrier>,
    release: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
}

unsafe extern "C" fn blocking_code_cb(_addr: u64, _size: u32, ud: *mut c_void) -> i32 {
    // SAFETY: Caller waits for hook clear/free to drain before dropping `Box<DrainCtx>`.
    let ctx = unsafe { &*ud.cast::<DrainCtx>() };
    assert_eq!(ctx.magic, 0x55aa_1234_9876_cdef);
    let _wr = ctx.entered.wait();
    while !ctx.release.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    assert!(!ctx.done.load(Ordering::Acquire));
    assert_eq!(ctx.magic, 0x55aa_1234_9876_cdef);
    1
}

struct SelfHookCtx {
    handle: u64,
    free_rc: i32,
    clear_rc: i32,
}

unsafe extern "C" fn self_free_and_clear_cb(_addr: u64, _size: u32, ud: *mut c_void) -> i32 {
    // SAFETY: `SelfHookCtx` lives on the stack of the caller of `gndli_emu_run`.
    let ctx = unsafe { &mut *ud.cast::<SelfHookCtx>() };
    ctx.free_rc = gndli_emu_free(ctx.handle);
    // SAFETY: Clearing the hook from inside the callback on the same thread must not deadlock.
    ctx.clear_rc = unsafe { gndli_emu_set_code_hook(ctx.handle, None, std::ptr::null_mut()) };
    0
}

#[test]
fn concurrent_hook_drain_and_reentrant_free() {
    let Some(sd) = find_sleigh_dir() else {
        return;
    };
    let sd_c = CString::new(sd).expect("sleigh_dir cstr");
    let make_emu = || {
        let mut h = 0u64;
        // SAFETY: Valid C strings and aligned writable `h`.
        let rc = unsafe {
            gndli_emu_new(
                sd_c.as_ptr(),
                std::ptr::null(),
                c"x86_64".as_ptr(),
                std::ptr::null(),
                &mut h,
            )
        };
        assert_eq!(rc, 0, "{}", last_err());
        assert_eq!(gndli_emu_mem_map(h, 0x1000, 0x1000, 7), 0);
        // nop; nop; hlt
        let code = [0x90u8, 0x90, 0xf4];
        // SAFETY: Valid buffer.
        let rc_wr = unsafe { gndli_emu_mem_write(h, 0x1000, code.as_ptr(), code.len()) };
        assert_eq!(rc_wr, 0);
        assert_eq!(gndli_emu_set_pc(h, 0x1000), 0);
        h
    };

    // 1. Same-thread re-entrant free rejected; same-thread self-clear succeeds without deadlock.
    let h_self = make_emu();
    let mut sctx = SelfHookCtx {
        handle: h_self,
        free_rc: 0,
        clear_rc: -1,
    };
    // SAFETY: `sctx` outlives `gndli_emu_run`.
    let rc_set_self = unsafe {
        gndli_emu_set_code_hook(
            h_self,
            Some(self_free_and_clear_cb),
            (&raw mut sctx).cast::<c_void>(),
        )
    };
    assert_eq!(rc_set_self, 0);
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: `out` is aligned and writable.
    assert_eq!(unsafe { gndli_emu_run(h_self, 10, &mut out) }, 0);
    let _rep = take_str(out);
    assert_eq!(sctx.free_rc, GndliStatus::RuntimeError.as_i32());
    assert_eq!(sctx.clear_rc, 0);
    assert_eq!(gndli_emu_free(h_self), 0);

    // 2. Concurrent `set_code_hook(NULL)` blocks until in-flight callback exits.
    let h_clr = make_emu();
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let ctx_ptr = Box::into_raw(Box::new(DrainCtx {
        magic: 0x55aa_1234_9876_cdef,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
        done: Arc::clone(&done),
    }));
    // SAFETY: `ctx_ptr` stays alive until `set_code_hook(NULL)` returns.
    let rc_set_clr =
        unsafe { gndli_emu_set_code_hook(h_clr, Some(blocking_code_cb), ctx_ptr.cast::<c_void>()) };
    assert_eq!(rc_set_clr, 0);
    let runner = std::thread::spawn(move || {
        let mut r_out: *mut c_char = std::ptr::null_mut();
        // SAFETY: `r_out` is aligned and writable.
        let rc = unsafe { gndli_emu_run(h_clr, 10, &mut r_out) };
        if !r_out.is_null() {
            let _s = take_str(r_out);
        }
        rc
    });
    let _wr = entered.wait();
    let done_c = Arc::clone(&done);
    let clearer = std::thread::spawn(move || {
        // SAFETY: Clearing hook on another thread must drain the in-flight callback.
        let rc = unsafe { gndli_emu_set_code_hook(h_clr, None, std::ptr::null_mut()) };
        done_c.store(true, Ordering::Release);
        rc
    });
    std::thread::sleep(Duration::from_millis(20));
    assert!(!done.load(Ordering::Acquire));
    release.store(true, Ordering::Release);
    assert_eq!(clearer.join().expect("clearer"), 0);
    assert_eq!(runner.join().expect("runner"), 0);
    // SAFETY: `set_code_hook(NULL)` returned, so no callback holds `ctx_ptr`.
    drop(unsafe { Box::from_raw(ctx_ptr) });
    assert_eq!(gndli_emu_free(h_clr), 0);

    // 3. Concurrent `gndli_emu_free` blocks until in-flight callback exits.
    let h_free = make_emu();
    let entered_f = Arc::new(Barrier::new(2));
    let release_f = Arc::new(AtomicBool::new(false));
    let done_f = Arc::new(AtomicBool::new(false));
    let ctx_f = Box::into_raw(Box::new(DrainCtx {
        magic: 0x55aa_1234_9876_cdef,
        entered: Arc::clone(&entered_f),
        release: Arc::clone(&release_f),
        done: Arc::clone(&done_f),
    }));
    // SAFETY: `ctx_f` stays alive until `gndli_emu_free` returns.
    let rc_set_free =
        unsafe { gndli_emu_set_code_hook(h_free, Some(blocking_code_cb), ctx_f.cast::<c_void>()) };
    assert_eq!(rc_set_free, 0);
    let runner_f = std::thread::spawn(move || {
        let mut r_out: *mut c_char = std::ptr::null_mut();
        // SAFETY: `r_out` is aligned and writable.
        let rc = unsafe { gndli_emu_run(h_free, 10, &mut r_out) };
        if !r_out.is_null() {
            let _s = take_str(r_out);
        }
        rc
    });
    let _wr = entered_f.wait();
    let done_fc = Arc::clone(&done_f);
    let freer = std::thread::spawn(move || {
        let rc = gndli_emu_free(h_free);
        done_fc.store(true, Ordering::Release);
        rc
    });
    // Wait until `gndli_emu_free` has removed the handle from `EMU_TABLE` and is draining.
    let mut pc_probe = 0u64;
    // SAFETY: `pc_probe` is aligned and writable.
    while unsafe { gndli_emu_get_pc(h_free, &mut pc_probe) } != GndliStatus::InvalidHandle.as_i32()
    {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(20));
    assert!(!done_f.load(Ordering::Acquire));
    release_f.store(true, Ordering::Release);
    assert_eq!(freer.join().expect("freer"), 0);
    let run_rc = runner_f.join().expect("runner_f");
    assert_eq!(run_rc, GndliStatus::InvalidHandle.as_i32());
    // SAFETY: `gndli_emu_free` returned, so no callback holds `ctx_f`.
    drop(unsafe { Box::from_raw(ctx_f) });
}

#[test]
fn ffi_restore_dirty_resets_taint_and_keeps_baseline() {
    let Some(sd) = find_sleigh_dir() else {
        return;
    };
    let sd_c = CString::new(sd).expect("sleigh_dir cstr");
    let mut h = 0u64;
    // SAFETY: Valid C strings and aligned writable `h`.
    let rc = unsafe {
        gndli_emu_new(
            sd_c.as_ptr(),
            std::ptr::null(),
            c"x86_64".as_ptr(),
            std::ptr::null(),
            &mut h,
        )
    };
    assert_eq!(rc, 0, "{}", last_err());
    assert_eq!(gndli_emu_mem_map(h, 0x2000, 0x1000, 7), 0);
    // SAFETY: Valid NUL-terminated JSON string.
    let rc_san = unsafe { gndli_emu_set_sanitizers_json(h, c"{\"asan_heap\":true}".as_ptr()) };
    assert_eq!(rc_san, 0);
    assert_eq!(gndli_emu_set_taint_mode(h, 1), 0);
    assert_eq!(gndli_emu_taint_mem(h, 0x2000, 4, 1), 0);
    // SAFETY: Valid register name C string.
    assert_eq!(unsafe { gndli_emu_taint_reg(h, c"RBX".as_ptr(), 1) }, 0);
    assert_eq!(gndli_emu_begin_dirty_log(h), 0);

    for iter in 0..8u32 {
        assert_eq!(gndli_emu_taint_mem(h, 0x2008, 4, 0xff), 0);
        // SAFETY: Valid register name C string.
        assert_eq!(unsafe { gndli_emu_taint_reg(h, c"RAX".as_ptr(), 0xcc) }, 0);
        let keep = i32::from(iter < 7);
        let mut pages = 0usize;
        // SAFETY: `pages` is aligned and writable.
        assert_eq!(unsafe { gndli_emu_restore_dirty(h, keep, &mut pages) }, 0);

        let mut base_mem = 0u32;
        let mut dirty_mem = 0u32;
        let mut base_reg = 0u32;
        let mut dirty_reg = 0u32;
        // SAFETY: Output pointers are aligned and writable; register names are NUL-terminated.
        unsafe {
            assert_eq!(gndli_emu_get_mem_taint(h, 0x2000, 4, &mut base_mem), 0);
            assert_eq!(gndli_emu_get_mem_taint(h, 0x2008, 4, &mut dirty_mem), 0);
            assert_eq!(
                gndli_emu_get_reg_taint(h, c"RBX".as_ptr(), &mut base_reg),
                0
            );
            assert_eq!(
                gndli_emu_get_reg_taint(h, c"RAX".as_ptr(), &mut dirty_reg),
                0
            );
        }
        assert_eq!(base_mem, 1, "iter {iter}: baseline mem taint lost");
        assert_eq!(dirty_mem, 0, "iter {iter}: dirty mem taint leaked");
        assert_eq!(base_reg, 1, "iter {iter}: baseline reg taint lost");
        assert_eq!(dirty_reg, 0, "iter {iter}: dirty reg taint leaked");
    }
    assert_eq!(gndli_emu_free(h), 0);
}

struct SelfMmioCtx {
    handle: u64,
    free_rc: i32,
}

unsafe extern "C" fn self_free_mmio_cb(
    _offset: u64,
    _size: u32,
    _is_write: i32,
    value: *mut u64,
    ud: *mut c_void,
) -> i32 {
    // SAFETY: `SelfMmioCtx` lives on the caller's stack for the duration of `run_quanta`.
    let ctx = unsafe { &mut *ud.cast::<SelfMmioCtx>() };
    ctx.free_rc = gndli_machine_free(ctx.handle);
    // SAFETY: `value` is aligned and writable for this MMIO read callback.
    unsafe {
        *value = 0x1122_3344;
    }
    0
}

unsafe extern "C" fn blocking_mmio_cb(
    offset: u64,
    size: u32,
    is_write: i32,
    value: *mut u64,
    ud: *mut c_void,
) -> i32 {
    assert_eq!(offset, 0);
    assert_eq!(size, 4);
    assert_eq!(is_write, 0);
    // SAFETY: Caller waits for `gndli_machine_free` to drain before dropping `Box<DrainCtx>`.
    let ctx = unsafe { &*ud.cast::<DrainCtx>() };
    assert_eq!(ctx.magic, 0x55aa_1234_9876_cdef);
    let _wr = ctx.entered.wait();
    while !ctx.release.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    assert!(!ctx.done.load(Ordering::Acquire));
    assert_eq!(ctx.magic, 0x55aa_1234_9876_cdef);
    // SAFETY: `value` is aligned and writable for this MMIO read callback.
    unsafe {
        *value = 0x1234_5678;
    }
    0
}

#[test]
fn concurrent_mmio_drain_and_reentrant_machine_free() {
    const CODE_VA: u64 = 0x1000;
    const MMIO_VA: u64 = 0x2000_0000;
    const MAGIC: u64 = 0x55aa_1234_9876_cdef;
    let Some(sd) = find_sleigh_dir() else {
        return;
    };
    let sd_c = CString::new(sd).expect("sleigh_dir cstr");
    let make_machine = || {
        let mut mh = 0u64;
        // SAFETY: `mh` is aligned and writable.
        assert_eq!(unsafe { gndli_machine_new(1000, &mut mh) }, 0);
        // SAFETY: Valid C strings; `opts_json` is NULL.
        let rc_add = unsafe {
            gndli_machine_add_chip(
                mh,
                0,
                c"cpu0".as_ptr(),
                sd_c.as_ptr(),
                c"x86_64".as_ptr(),
                std::ptr::null(),
            )
        };
        assert_eq!(rc_add, 0, "{}", last_err());
        assert_eq!(gndli_machine_chip_map_ram(mh, 0, CODE_VA, 0x1000, 7), 0);
        // mov eax, dword ptr [rdi]; hlt
        let code = [0x8bu8, 0x07, 0xf4];
        // SAFETY: `code` is valid for `code.len()` bytes.
        let rc_wr =
            unsafe { gndli_machine_chip_write_ram(mh, 0, CODE_VA, code.as_ptr(), code.len()) };
        assert_eq!(rc_wr, 0);
        // SAFETY: Valid register name C string.
        let rc_reg = unsafe { gndli_machine_chip_reg_write(mh, 0, c"RDI".as_ptr(), MMIO_VA, 0) };
        assert_eq!(rc_reg, 0);
        assert_eq!(gndli_machine_chip_set_pc(mh, 0, CODE_VA), 0);
        mh
    };

    // 1. Same-thread re-entrant `gndli_machine_free` fails with RuntimeError without removing handle.
    let m_self = make_machine();
    let mut sctx = SelfMmioCtx {
        handle: m_self,
        free_rc: 0,
    };
    // SAFETY: `sctx` outlives `gndli_machine_run_quanta` and callback is valid.
    let rc_mmio = unsafe {
        gndli_machine_chip_add_mmio(
            m_self,
            0,
            MMIO_VA,
            0x1000,
            c"mmio_self".as_ptr(),
            Some(self_free_mmio_cb),
            (&raw mut sctx).cast::<c_void>(),
        )
    };
    assert_eq!(rc_mmio, 0, "{}", last_err());
    let mut out_self: *mut c_char = std::ptr::null_mut();
    // SAFETY: `out_self` is aligned and writable.
    let rc_run_self = unsafe { gndli_machine_run_quanta(m_self, 4, &mut out_self) };
    assert_eq!(rc_run_self, 0, "{}", last_err());
    let _s = take_str(out_self);
    assert_eq!(sctx.free_rc, GndliStatus::RuntimeError.as_i32());
    let mut pc_self = 0u64;
    // SAFETY: `pc_self` is aligned and writable.
    let rc_pc_self = unsafe { gndli_machine_chip_get_pc(m_self, 0, &mut pc_self) };
    assert_eq!(rc_pc_self, 0);
    assert_eq!(gndli_machine_free(m_self), 0);

    // 2. Concurrent `gndli_machine_free` blocks until the in-flight MMIO callback exits.
    let m_free = make_machine();
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let ctx_ptr = Box::into_raw(Box::new(DrainCtx {
        magic: MAGIC,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
        done: Arc::clone(&done),
    }));
    // SAFETY: `ctx_ptr` stays alive until `gndli_machine_free` returns.
    let rc_mmio_f = unsafe {
        gndli_machine_chip_add_mmio(
            m_free,
            0,
            MMIO_VA,
            0x1000,
            c"mmio_blk".as_ptr(),
            Some(blocking_mmio_cb),
            ctx_ptr.cast::<c_void>(),
        )
    };
    assert_eq!(rc_mmio_f, 0, "{}", last_err());
    let runner = std::thread::spawn(move || {
        let mut r_out: *mut c_char = std::ptr::null_mut();
        // SAFETY: `r_out` is aligned and writable.
        let rc = unsafe { gndli_machine_run_quanta(m_free, 4, &mut r_out) };
        if !r_out.is_null() {
            let _s = take_str(r_out);
        }
        rc
    });
    let _wr = entered.wait();
    let started_free = Arc::new(Barrier::new(2));
    let started_free_c = Arc::clone(&started_free);
    let done_c = Arc::clone(&done);
    let freer = std::thread::spawn(move || {
        let _ws = started_free_c.wait();
        let rc = gndli_machine_free(m_free);
        done_c.store(true, Ordering::Release);
        rc
    });
    // Wait until `freer` enters `gndli_machine_free` (cannot poll `gndli_machine_chip_get_pc`
    // here because `runner` holds `Mutex<FfiMachine>` while blocked inside `blocking_mmio_cb`).
    let _ws = started_free.wait();
    std::thread::sleep(Duration::from_millis(50));
    assert!(!done.load(Ordering::Acquire));
    release.store(true, Ordering::Release);
    assert_eq!(freer.join().expect("freer"), 0);
    assert_eq!(runner.join().expect("runner"), 0);
    let mut pc_after = 0u64;
    // SAFETY: `pc_after` is aligned and writable.
    let rc_after = unsafe { gndli_machine_chip_get_pc(m_free, 0, &mut pc_after) };
    assert_eq!(rc_after, GndliStatus::InvalidHandle.as_i32());
    // SAFETY: `gndli_machine_free` returned, so no MMIO callback holds `ctx_ptr`.
    drop(unsafe { Box::from_raw(ctx_ptr) });
}
