// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for `gndli_assemble` and 4-way source-level C11 ABI export parity (`146`).

use std::collections::BTreeSet;
use std::ffi::c_char;
use std::path::Path;
use std::ptr;

use gndli_ffi::{GndliStatus, MAX_FFI_BYTES, gndli_assemble};

#[test]
fn assemble_probe_copy_short_buf_and_multi_arch() {
    let mut out_len = 99usize;
    // SAFETY: valid NUL-terminated C strings, probe mode (`NULL`, 0), valid `out_len`.
    let rc = unsafe {
        gndli_assemble(
            c"x86_64".as_ptr(),
            0x1000,
            c"nop; ret".as_ptr(),
            ptr::null_mut(),
            0,
            &mut out_len,
        )
    };
    assert_eq!(rc, GndliStatus::Ok.as_i32());
    assert_eq!(out_len, 2);

    // Short buffer returns INVALID_ARG while preserving required `*out_len`.
    let mut tiny = [0xaa_u8; 1];
    out_len = 0;
    // SAFETY: valid disjoint buffers and NUL-terminated strings.
    let rc = unsafe {
        gndli_assemble(
            c"x86_64".as_ptr(),
            0x1000,
            c"nop; ret".as_ptr(),
            tiny.as_mut_ptr(),
            tiny.len(),
            &mut out_len,
        )
    };
    assert_eq!(rc, GndliStatus::InvalidArg.as_i32());
    assert_eq!(out_len, 2);
    assert_eq!(tiny, [0xaa]);

    let mut buf = [0u8; 16];
    // SAFETY: valid disjoint buffers and NUL-terminated strings.
    let rc = unsafe {
        gndli_assemble(
            c"x86_64".as_ptr(),
            0x1000,
            c"nop; ret".as_ptr(),
            buf.as_mut_ptr(),
            buf.len(),
            &mut out_len,
        )
    };
    assert_eq!(rc, GndliStatus::Ok.as_i32());
    assert_eq!(out_len, 2);
    assert_eq!(&buf[..2], &[0x90, 0xc3]);

    // AArch64, ARM, Thumb, RISC-V 64.
    let cases: [(&std::ffi::CStr, &[u8]); 4] = [
        (c"aarch64", &[0x1f, 0x20, 0x03, 0xd5]),
        (c"arm", &[0x00, 0xf0, 0x20, 0xe3]),
        (c"thumb", &[0x00, 0xbf]),
        (c"riscv64", &[0x13, 0x00, 0x00, 0x00]),
    ];
    for (arch, expected) in cases {
        // SAFETY: valid disjoint buffers and NUL-terminated strings.
        let rc = unsafe {
            gndli_assemble(
                arch.as_ptr(),
                0x4000,
                c"nop".as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len,
            )
        };
        assert_eq!(rc, GndliStatus::Ok.as_i32(), "arch={arch:?}");
        assert_eq!(&buf[..out_len], expected, "arch={arch:?}");
    }
}

#[test]
fn assemble_rejects_null_utf8_overlap_and_bad_inputs() {
    let mut buf = [0u8; 16];
    let mut out_len = 0usize;
    let bad_utf8: [u8; 2] = [0xff, 0x00];
    let bad_ptr = bad_utf8.as_ptr().cast::<c_char>();

    // SAFETY: exercising null-pointer checks with otherwise valid pointers.
    unsafe {
        assert_eq!(
            gndli_assemble(
                ptr::null(),
                0,
                c"nop".as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len
            ),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_assemble(
                c"x86_64".as_ptr(),
                0,
                ptr::null(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len
            ),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_assemble(
                c"x86_64".as_ptr(),
                0,
                c"nop".as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
                ptr::null_mut()
            ),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_assemble(
                c"x86_64".as_ptr(),
                0,
                c"nop".as_ptr(),
                ptr::null_mut(),
                4,
                &mut out_len
            ),
            GndliStatus::NullPointer.as_i32()
        );
        assert_eq!(
            gndli_assemble(
                c"x86_64".as_ptr(),
                0,
                c"nop".as_ptr(),
                buf.as_mut_ptr(),
                MAX_FFI_BYTES + 1,
                &mut out_len
            ),
            GndliStatus::TooLarge.as_i32()
        );
        assert_eq!(
            gndli_assemble(
                bad_ptr,
                0,
                c"nop".as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len
            ),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_assemble(
                c"x86_64".as_ptr(),
                0,
                bad_ptr,
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len
            ),
            GndliStatus::InvalidUtf8.as_i32()
        );
        assert_eq!(
            gndli_assemble(
                c"bogus".as_ptr(),
                0,
                c"nop".as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len
            ),
            GndliStatus::InvalidArg.as_i32()
        );
        assert_eq!(
            gndli_assemble(
                c"x86_64".as_ptr(),
                0,
                c"bogus_insn".as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len
            ),
            GndliStatus::ParseError.as_i32()
        );
    }

    // Overlapping `out_buf` and `insn` is rejected without writing.
    let mut shared = *b"nop\0\0\0\0\0";
    let insn_ptr = shared.as_ptr().cast::<c_char>();
    let out_ptr = shared.as_mut_ptr();
    // SAFETY: `gndli_assemble` validates non-overlap before mutating `out_buf`.
    let rc = unsafe {
        gndli_assemble(
            c"x86_64".as_ptr(),
            0,
            insn_ptr,
            out_ptr,
            shared.len(),
            &mut out_len,
        )
    };
    assert_eq!(rc, GndliStatus::InvalidArg.as_i32());
    assert_eq!(&shared[..4], b"nop\0");
}

#[test]
fn four_way_source_export_parity_is_146() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut no_mangle_syms = BTreeSet::new();
    for entry in std::fs::read_dir(manifest.join("src")).expect("src dir") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read rs");
        let mut saw_no_mangle = false;
        for line in text.lines() {
            let t = line.trim();
            if t == "#[unsafe(no_mangle)]" {
                saw_no_mangle = true;
                continue;
            }
            if saw_no_mangle && let Some(pos) = t.find("fn gndli_") {
                let rest = &t[pos + 3..];
                if let Some(end) = rest.find('(') {
                    let _ins = no_mangle_syms.insert(rest[..end].to_owned());
                }
                saw_no_mangle = false;
            }
        }
    }

    let lib_rs = std::fs::read_to_string(manifest.join("src/lib.rs")).expect("lib.rs");
    let mut lib_reexports = BTreeSet::new();
    let mut in_pub_use = false;
    for line in lib_rs.lines() {
        let t = line.trim();
        let body = if (t.starts_with("pub use ") && t.contains("_api::{"))
            || t.starts_with("pub use api::{")
        {
            let after_brace = t.split_once('{').map_or("", |(_, rest)| rest);
            if let Some(before_close) = after_brace.strip_suffix("};") {
                before_close
            } else {
                in_pub_use = true;
                after_brace
            }
        } else if in_pub_use {
            if let Some(before_close) = t.strip_suffix("};") {
                in_pub_use = false;
                before_close
            } else {
                t
            }
        } else {
            continue;
        };
        for tok in body.split(',').map(str::trim) {
            if tok.starts_with("gndli_") {
                let _ins = lib_reexports.insert(tok.to_owned());
            }
        }
    }

    assert_eq!(no_mangle_syms.len(), 146);
    assert_eq!(no_mangle_syms, lib_reexports);
}
