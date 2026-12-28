// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strip non-functional debug and symbol-name custom sections from uninstrumented release
//! `wasm32` `cdylib` artifacts, preserving all exported WebAssembly functions and keeping
//! debug and profiling (`DEBUG != false`) builds intact.

#![forbid(unsafe_code)]

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let is_wasm = env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32");
    let is_release = env::var("PROFILE").as_deref() == Ok("release");
    let no_debug = env::var("DEBUG").as_deref() == Ok("false");
    if is_wasm && is_release && no_debug {
        println!("cargo:rustc-cdylib-link-arg=--strip-all");
    }
}
