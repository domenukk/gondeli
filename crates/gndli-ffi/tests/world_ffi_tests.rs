// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for additive `gndli_world_*` C11 ABI exports (33 symbols; 129 total).

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::sync::{Arc, Barrier};

use gndli_ffi::{
    GndliStatus, INVALID_HANDLE, MAX_FFI_BYTES, gndli_machine_free, gndli_machine_new,
    gndli_string_free, gndli_world_free, gndli_world_from_spec_json, gndli_world_is_stopped,
    gndli_world_new, gndli_world_pause_chip, gndli_world_pause_cluster, gndli_world_pause_machine,
    gndli_world_reset, gndli_world_restore, gndli_world_restore_chip, gndli_world_restore_cluster,
    gndli_world_restore_machine, gndli_world_resume_chip, gndli_world_resume_cluster,
    gndli_world_resume_machine, gndli_world_run_quanta, gndli_world_serial_drain,
    gndli_world_serial_write, gndli_world_set_link_profile_json, gndli_world_snapshot,
    gndli_world_snapshot_chip, gndli_world_snapshot_cluster, gndli_world_snapshot_free,
    gndli_world_snapshot_from_bytes, gndli_world_snapshot_machine, gndli_world_snapshot_to_bytes,
    gndli_world_start, gndli_world_status_json, gndli_world_step_chip, gndli_world_step_machine,
    gndli_world_step_world, gndli_world_stop, gndli_world_sub_snapshot_free,
};
use serde_json::Value;

fn last_err() -> String {
    // SAFETY: `gndli_last_error` returns a valid NUL-terminated TLS string or static literal.
    unsafe { CStr::from_ptr(gndli_ffi::gndli_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn take_json(ptr: *mut c_char) -> Value {
    assert!(!ptr.is_null(), "expected non-null JSON pointer");
    // SAFETY: `ptr` was allocated by `gndli-ffi` and is freed immediately below.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("utf8")
        .to_owned();
    // SAFETY: `ptr` is tracked by `gndli-ffi`.
    unsafe { gndli_string_free(ptr) };
    serde_json::from_str(&s).expect("valid json")
}

fn find_sleigh_dir() -> Option<String> {
    for key in ["GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"] {
        if let Ok(val) = std::env::var(key)
            && Path::new(&val).is_dir()
        {
            return Some(val);
        }
    }
    None
}

fn new_world(quantum_ps: u64) -> u64 {
    let mut h = 0u64;
    // SAFETY: `h` is aligned and writable.
    let rc = unsafe { gndli_world_new(quantum_ps, &mut h) };
    assert_eq!(rc, GndliStatus::Ok.as_i32(), "{}", last_err());
    assert_ne!(h, INVALID_HANDLE);
    h
}

#[test]
fn empty_world_lifecycle_and_from_spec_boardless() {
    let w = new_world(0);
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: `out` is aligned and writable.
    assert_eq!(unsafe { gndli_world_status_json(w, &mut out) }, 0);
    let status = take_json(out);
    assert!(status["quantum_ps"].is_number() || status["quantum_ps"].is_string());
    assert!(status["machines"].is_array());

    assert_eq!(gndli_world_stop(w), 0);
    let mut stopped = -1i32;
    // SAFETY: `stopped` is aligned and writable.
    assert_eq!(unsafe { gndli_world_is_stopped(w, &mut stopped) }, 0);
    assert_eq!(stopped, 1);

    // `run_quanta` while stopped reports stopped/halted; `step_world` preserves stopped flag.
    // SAFETY: `out` is aligned and writable.
    assert_eq!(unsafe { gndli_world_run_quanta(w, 2, &mut out) }, 0);
    let _rep = take_json(out);
    // SAFETY: `out` is aligned and writable.
    assert_eq!(unsafe { gndli_world_step_world(w, 1, &mut out) }, 0);
    let _step = take_json(out);
    // SAFETY: `stopped` is aligned and writable.
    assert_eq!(unsafe { gndli_world_is_stopped(w, &mut stopped) }, 0);
    assert_eq!(stopped, 1);

    assert_eq!(gndli_world_start(w), 0);
    // SAFETY: `stopped` is aligned and writable.
    assert_eq!(unsafe { gndli_world_is_stopped(w, &mut stopped) }, 0);
    assert_eq!(stopped, 0);
    assert_eq!(gndli_world_reset(w), 0);
    assert_eq!(gndli_world_free(w), 0);

    // Empty JSON and TOML specs work offline with `sleigh_dir == NULL`.
    let mut w_json = 0u64;
    // SAFETY: Valid C string; optional dirs are NULL; `w_json` is aligned and writable.
    let rc_json = unsafe {
        gndli_world_from_spec_json(
            c"{\"quantum_ps\":2500,\"stopped\":true}".as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            &mut w_json,
        )
    };
    assert_eq!(rc_json, 0, "{}", last_err());
    // SAFETY: `stopped` is aligned and writable.
    assert_eq!(unsafe { gndli_world_is_stopped(w_json, &mut stopped) }, 0);
    assert_eq!(stopped, 1);
    assert_eq!(gndli_world_free(w_json), 0);

    let mut w_toml = 0u64;
    // SAFETY: Valid C string; optional dirs are NULL; `w_toml` is aligned and writable.
    let rc_toml = unsafe {
        gndli_world_from_spec_json(
            c"quantum_ps = 4000\nstopped = false\n".as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            &mut w_toml,
        )
    };
    assert_eq!(rc_toml, 0, "{}", last_err());
    assert_eq!(gndli_world_free(w_toml), 0);

    // Tier-1 board spec with `sleigh_dir == NULL` or `""` uses the bundled `gndli-specs`.
    for sd_ptr in [std::ptr::null(), c"".as_ptr()] {
        let mut w_bundled = 0u64;
        // SAFETY: Valid C string; `sleigh_dir` is NULL or empty.
        let rc_bundled = unsafe {
            gndli_world_from_spec_json(
                c"{\"machines\":[{\"name\":\"m0\",\"board\":\"aarch64_virt\"}]}".as_ptr(),
                sd_ptr,
                std::ptr::null(),
                &mut w_bundled,
            )
        };
        assert_eq!(rc_bundled, 0, "{}", last_err());
        assert_ne!(w_bundled, INVALID_HANDLE);
        assert_eq!(gndli_world_free(w_bundled), 0);
    }

    // Non-Tier-1 ISA spec with `sleigh_dir == NULL` fails cleanly without leaking a handle.
    let mut w_missing = 0xdead_beefu64;
    // SAFETY: Valid C string; `sleigh_dir` is NULL.
    let rc_no_sd = unsafe {
        gndli_world_from_spec_json(
            c"{\"machines\":[{\"name\":\"m0\",\"chips\":[{\"id\":0,\"name\":\"c0\",\"isa\":\"Toy:LE:32:default\",\"clock_hz\":1000}]}]}".as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            &mut w_missing,
        )
    };
    assert_ne!(rc_no_sd, 0);
    assert_eq!(w_missing, INVALID_HANDLE);
}

#[test]
fn world_handle_safety_and_pointer_guards() {
    let w = new_world(1000);
    let mut m = 0u64;
    // SAFETY: `m` is aligned and writable.
    assert_eq!(unsafe { gndli_machine_new(1000, &mut m) }, 0);

    // Cross-kind handle rejection.
    assert_eq!(gndli_world_free(m), GndliStatus::InvalidHandle.as_i32());
    assert_eq!(gndli_machine_free(w), GndliStatus::InvalidHandle.as_i32());
    assert_eq!(
        gndli_world_snapshot_free(w),
        GndliStatus::InvalidHandle.as_i32()
    );
    assert_eq!(
        gndli_world_sub_snapshot_free(w),
        GndliStatus::InvalidHandle.as_i32()
    );
    assert_eq!(
        gndli_world_sub_snapshot_free(INVALID_HANDLE),
        GndliStatus::InvalidHandle.as_i32()
    );

    // Null/overlap/oversize checks.
    assert_eq!(
        // SAFETY: Null rejected before dereference.
        unsafe { gndli_world_new(0, std::ptr::null_mut()) },
        GndliStatus::NullPointer.as_i32()
    );
    let mut out_len = 0usize;
    let mut snap_slot = 0u64;
    let mut buf = [0u8; 8];
    assert_eq!(
        // SAFETY: Null `out_buf` with non-zero `buf_cap` rejected.
        unsafe {
            gndli_world_snapshot_to_bytes(INVALID_HANDLE, std::ptr::null_mut(), 4, &mut out_len)
        },
        GndliStatus::NullPointer.as_i32()
    );
    assert_eq!(
        // SAFETY: Oversized `buf_cap` rejected.
        unsafe {
            gndli_world_serial_drain(
                w,
                c"m0".as_ptr(),
                0,
                buf.as_mut_ptr(),
                MAX_FFI_BYTES + 1,
                &mut out_len,
            )
        },
        GndliStatus::TooLarge.as_i32()
    );
    assert_eq!(
        // SAFETY: Null `out_len` rejected.
        unsafe {
            gndli_world_serial_drain(
                w,
                c"m0".as_ptr(),
                0,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            )
        },
        GndliStatus::NullPointer.as_i32()
    );
    let raw_slot = (&raw const snap_slot).cast::<u8>();
    assert_eq!(
        // SAFETY: Overlapping `data` and `out_snap` rejected.
        unsafe { gndli_world_snapshot_from_bytes(raw_slot, 8, &mut snap_slot) },
        GndliStatus::InvalidArg.as_i32()
    );
    assert_eq!(
        // SAFETY: Unknown machine / switch / bad JSON errors.
        unsafe { gndli_world_pause_machine(w, c"missing".as_ptr()) },
        GndliStatus::NotFound.as_i32()
    );
    let bad_utf8: [u8; 2] = [0xff, 0x00];
    assert_eq!(
        // SAFETY: Invalid UTF-8 rejected.
        unsafe { gndli_world_resume_machine(w, bad_utf8.as_ptr().cast::<c_char>()) },
        GndliStatus::InvalidUtf8.as_i32()
    );
    assert_eq!(
        // SAFETY: Invalid JSON link profile rejected.
        unsafe { gndli_world_set_link_profile_json(w, c"sw0".as_ptr(), 0, c"{bad".as_ptr()) },
        GndliStatus::ParseError.as_i32()
    );
    let mut written = 0usize;
    assert_ne!(
        // SAFETY: Valid pointers; unknown endpoint fails cleanly.
        unsafe {
            gndli_world_serial_write(w, c"missing".as_ptr(), 0, b"hi".as_ptr(), 2, &mut written)
        },
        0
    );

    // Double-free and stale handle rejection.
    assert_eq!(gndli_world_free(w), 0);
    assert_eq!(gndli_world_free(w), GndliStatus::InvalidHandle.as_i32());
    assert_eq!(gndli_world_start(w), GndliStatus::InvalidHandle.as_i32());
    assert_eq!(gndli_machine_free(m), 0);
}

#[test]
fn world_snapshot_bytes_roundtrip_and_probe() {
    let w1 = new_world(1000);
    let mut snap = 0u64;
    assert_eq!(
        // SAFETY: `snap` is aligned and writable.
        unsafe { gndli_world_snapshot(w1, &mut snap) },
        0,
        "{}",
        last_err()
    );
    assert_ne!(snap, INVALID_HANDLE);
    // Full-world snapshot must not be accepted by `gndli_world_sub_snapshot_free`.
    assert_eq!(
        gndli_world_sub_snapshot_free(snap),
        GndliStatus::InvalidHandle.as_i32()
    );

    // Two-call probe pattern.
    let mut need = 0usize;
    assert_eq!(
        // SAFETY: `out_buf == NULL && buf_cap == 0` probes required size.
        unsafe { gndli_world_snapshot_to_bytes(snap, std::ptr::null_mut(), 0, &mut need) },
        0,
        "{}",
        last_err()
    );
    assert!(need > 0);

    // Too-small buffer returns `InvalidArg` while leaving `*out_len == need`.
    let mut tiny = [0u8; 1];
    let mut reported = 0usize;
    // SAFETY: `tiny` has 1 writable byte and is disjoint from `reported`.
    let rc_small = unsafe {
        gndli_world_snapshot_to_bytes(snap, tiny.as_mut_ptr(), tiny.len(), &mut reported)
    };
    assert_eq!(rc_small, GndliStatus::InvalidArg.as_i32());
    assert_eq!(reported, need);

    // Exact buffer succeeds.
    let mut encoded = vec![0u8; need];
    let mut copied = 0usize;
    assert_eq!(
        // SAFETY: `encoded` has `need` writable bytes.
        unsafe {
            gndli_world_snapshot_to_bytes(snap, encoded.as_mut_ptr(), encoded.len(), &mut copied)
        },
        0,
        "{}",
        last_err()
    );
    assert_eq!(copied, need);

    // Corrupt byte fails authentication/parse.
    let mut corrupt = encoded.clone();
    corrupt[0] ^= 0xff;
    let mut bad_snap = 0u64;
    // SAFETY: `corrupt` is readable for `corrupt.len()` bytes.
    let rc_bad =
        unsafe { gndli_world_snapshot_from_bytes(corrupt.as_ptr(), corrupt.len(), &mut bad_snap) };
    assert_ne!(rc_bad, 0);
    assert_eq!(bad_snap, INVALID_HANDLE);

    // Round-trip into a second identical empty world.
    let mut snap2 = 0u64;
    assert_eq!(
        // SAFETY: `encoded` is readable for `encoded.len()` bytes.
        unsafe { gndli_world_snapshot_from_bytes(encoded.as_ptr(), encoded.len(), &mut snap2) },
        0,
        "{}",
        last_err()
    );
    let w2 = new_world(1000);
    assert_eq!(gndli_world_restore(w2, snap2), 0, "{}", last_err());

    assert_eq!(gndli_world_snapshot_free(snap), 0);
    assert_eq!(
        gndli_world_snapshot_free(snap),
        GndliStatus::InvalidHandle.as_i32()
    );
    assert_eq!(gndli_world_snapshot_free(snap2), 0);
    assert_eq!(gndli_world_free(w1), 0);
    assert_eq!(gndli_world_free(w2), 0);
}

#[test]
fn world_concurrent_step_and_free_never_panics() {
    let w = new_world(1000);
    let barrier = Arc::new(Barrier::new(3));
    let mut workers = Vec::new();
    for _idx in 0..2 {
        let b = Arc::clone(&barrier);
        workers.push(std::thread::spawn(move || {
            let _wg = b.wait();
            for _iter in 0..50 {
                let mut out: *mut c_char = std::ptr::null_mut();
                // SAFETY: `out` is aligned and writable.
                let rc = unsafe { gndli_world_step_world(w, 1, &mut out) };
                if !out.is_null() {
                    let _j = take_json(out);
                }
                assert!(
                    rc == GndliStatus::Ok.as_i32() || rc == GndliStatus::InvalidHandle.as_i32(),
                    "unexpected rc={rc}"
                );
                if rc == GndliStatus::InvalidHandle.as_i32() {
                    break;
                }
            }
        }));
    }
    let _wg = barrier.wait();
    assert_eq!(gndli_world_free(w), 0);
    for th in workers {
        th.join().expect("worker joined");
    }
    assert_eq!(gndli_world_free(w), GndliStatus::InvalidHandle.as_i32());
}

#[test]
fn world_sub_snapshots_and_cross_world_rejection() {
    let Some(sd) = find_sleigh_dir() else {
        return;
    };
    let sd_c = CString::new(sd).expect("sleigh_dir");
    let spec = c"{\"quantum_ps\":1000,\"machines\":[{\"name\":\"m0\",\"board\":\"aarch64_virt\",\"clusters\":[{\"name\":\"c0\",\"kind\":\"homogeneous_smp\",\"chips\":[0]}]}]}";
    let mut w1 = 0u64;
    let mut w2 = 0u64;
    assert_eq!(
        // SAFETY: Valid C strings; `cache_dir` is NULL.
        unsafe {
            gndli_world_from_spec_json(spec.as_ptr(), sd_c.as_ptr(), std::ptr::null(), &mut w1)
        },
        0,
        "{}",
        last_err()
    );
    assert_eq!(
        // SAFETY: Valid C strings; `cache_dir` is NULL.
        unsafe {
            gndli_world_from_spec_json(spec.as_ptr(), sd_c.as_ptr(), std::ptr::null(), &mut w2)
        },
        0,
        "{}",
        last_err()
    );

    // Pause/resume machine, cluster, chip.
    // SAFETY: Valid C strings.
    unsafe {
        assert_eq!(gndli_world_pause_machine(w1, c"m0".as_ptr()), 0);
        assert_eq!(gndli_world_resume_machine(w1, c"m0".as_ptr()), 0);
        assert_eq!(
            gndli_world_pause_cluster(w1, c"m0".as_ptr(), c"c0".as_ptr()),
            0
        );
        assert_eq!(
            gndli_world_resume_cluster(w1, c"m0".as_ptr(), c"c0".as_ptr()),
            0
        );
        assert_eq!(gndli_world_pause_chip(w1, c"m0".as_ptr(), 0), 0);
        assert_eq!(gndli_world_resume_chip(w1, c"m0".as_ptr(), 0), 0);
    }

    let mut ms = 0u64;
    let mut cls = 0u64;
    let mut cs = 0u64;
    // SAFETY: Valid C strings and aligned out pointers.
    unsafe {
        assert_eq!(
            gndli_world_snapshot_machine(w1, c"m0".as_ptr(), &mut ms),
            0,
            "{}",
            last_err()
        );
        assert_eq!(
            gndli_world_snapshot_cluster(w1, c"m0".as_ptr(), c"c0".as_ptr(), &mut cls),
            0,
            "{}",
            last_err()
        );
        assert_eq!(
            gndli_world_snapshot_chip(w1, c"m0".as_ptr(), 0, &mut cs),
            0,
            "{}",
            last_err()
        );
    }

    // Step chip and machine in isolation, then restore.
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: Valid pointers.
    unsafe {
        assert_eq!(
            gndli_world_step_chip(w1, c"m0".as_ptr(), 0, 1, &mut out),
            0,
            "{}",
            last_err()
        );
        let _sc = take_json(out);
        assert_eq!(
            gndli_world_step_machine(w1, c"m0".as_ptr(), 1, &mut out),
            0,
            "{}",
            last_err()
        );
        let _sm = take_json(out);
    }

    // Cross-kind and cross-world rejection.
    // SAFETY: Valid C strings.
    unsafe {
        assert_eq!(
            gndli_world_restore_machine(w1, c"m0".as_ptr(), cs),
            GndliStatus::InvalidHandle.as_i32()
        );
        assert_eq!(
            gndli_world_restore_machine(w2, c"m0".as_ptr(), ms),
            GndliStatus::InvalidArg.as_i32()
        );
        assert_eq!(
            gndli_world_restore_cluster(w2, c"m0".as_ptr(), c"c0".as_ptr(), cls),
            GndliStatus::InvalidArg.as_i32()
        );
        assert_eq!(
            gndli_world_restore_chip(w2, c"m0".as_ptr(), 0, cs),
            GndliStatus::InvalidArg.as_i32()
        );

        // Same-world restore succeeds.
        assert_eq!(
            gndli_world_restore_chip(w1, c"m0".as_ptr(), 0, cs),
            0,
            "{}",
            last_err()
        );
        assert_eq!(
            gndli_world_restore_cluster(w1, c"m0".as_ptr(), c"c0".as_ptr(), cls),
            0,
            "{}",
            last_err()
        );
        assert_eq!(
            gndli_world_restore_machine(w1, c"m0".as_ptr(), ms),
            0,
            "{}",
            last_err()
        );
    }

    // `gndli_world_snapshot_free` rejects sub-snapshots; `gndli_world_sub_snapshot_free` frees all 3.
    assert_eq!(
        gndli_world_snapshot_free(ms),
        GndliStatus::InvalidHandle.as_i32()
    );
    assert_eq!(gndli_world_sub_snapshot_free(ms), 0);
    assert_eq!(gndli_world_sub_snapshot_free(cls), 0);
    assert_eq!(gndli_world_sub_snapshot_free(cs), 0);
    assert_eq!(
        gndli_world_sub_snapshot_free(ms),
        GndliStatus::InvalidHandle.as_i32()
    );

    assert_eq!(gndli_world_free(w1), 0);
    assert_eq!(gndli_world_free(w2), 0);
}

#[test]
fn header_and_python_export_parity_is_147() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let header = std::fs::read_to_string(manifest_dir.join("include/gondeli.h")).expect("header");
    let py_ffi =
        std::fs::read_to_string(manifest_dir.join("../../python/gndli/_ffi.py")).expect("_ffi.py");

    let mut header_syms = BTreeSet::new();
    for line in header.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("typedef ")
            || trimmed.starts_with('#')
            || trimmed.starts_with('*')
            || trimmed.starts_with("/*")
        {
            continue;
        }
        if let Some(pos) = trimmed.find("gndli_") {
            let rest = &trimmed[pos..];
            if let Some(end) = rest.find('(') {
                let name = &rest[..end];
                if name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    let _ins = header_syms.insert(name.to_owned());
                }
            }
        }
    }

    let mut py_syms = BTreeSet::new();
    for line in py_ffi.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("_bind(lib, \"")
            && let Some(end) = rest.find('"')
        {
            let _ins = py_syms.insert(rest[..end].to_owned());
        }
    }

    assert_eq!(header_syms.len(), 147, "expected 147 C11 header exports");
    assert_eq!(
        header_syms, py_syms,
        "gondeli.h and _ffi.py symbol mismatch"
    );
}
