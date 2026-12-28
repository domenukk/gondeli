// SPDX-License-Identifier: MIT OR Apache-2.0
//! `gndli-sandbox-launch` binary entry point.

#![forbid(unsafe_code)]

fn main() {
    let code = gndli_sandbox_launch::run(std::env::args_os().skip(1));
    std::process::exit(code);
}
