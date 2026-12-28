// SPDX-License-Identifier: MIT OR Apache-2.0
//! `gndli-plat-cli` binary entry point.

#![forbid(unsafe_code)]

use std::fmt;

struct ErrorReport {
    message: String,
}

impl fmt::Debug for ErrorReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

fn main() -> Result<(), ErrorReport> {
    gndli_plat_cli::run_args(std::env::args().skip(1)).map_err(|err| ErrorReport {
        message: err.to_string(),
    })
}
