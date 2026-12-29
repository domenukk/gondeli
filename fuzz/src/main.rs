// SPDX-License-Identifier: MIT OR Apache-2.0
//! `gndli-fuzz` CLI entrypoint.

#![forbid(unsafe_code)]

mod cli;
mod loader;
#[cfg(test)]
mod loader_tests;
#[cfg(test)]
mod main_tests;

use std::env;
use std::io::Write;
use std::sync::Arc;

use gndli_core::Address;
use gndli_emu::{Emulator, PagePerm};
use gndli_fuzz::{
    FuzzError, FuzzReport, compare_ablation_reports, run_fuzzer, run_fuzzer_multicore,
    run_fuzzer_multicore_with_reset, run_fuzzer_with_reset,
};
use gndli_system::fuzz::InputTarget;

use crate::cli::{USAGE, parse_cli, validate_cli};
use crate::loader::{load_ablation_series, load_isa, load_target_into_emulator};

fn print_report(report: &FuzzReport, json: bool) -> Result<(), FuzzError> {
    if json {
        let text = serde_json::to_string_pretty(report)
            .map_err(|e| FuzzError::Config(format!("format report: {e}")))?;
        println!("{text}");
    } else if let Some(sc_edges) = report.sancov_8bit_edges {
        println!(
            "[gndli-fuzz] execs={} corpus={} crashes={} timeouts={} edges={} \
             sancov_8bit_edges={} elapsed_ms={} med_restore_ns={}",
            report.executions,
            report.corpus_size,
            report.crashes,
            report.timeouts,
            report.unique_edges,
            sc_edges,
            report.elapsed_ms,
            report.median_restore_ns
        );
    } else {
        println!(
            "[gndli-fuzz] execs={} corpus={} crashes={} timeouts={} edges={} \
             elapsed_ms={} med_restore_ns={}",
            report.executions,
            report.corpus_size,
            report.crashes,
            report.timeouts,
            report.unique_edges,
            report.elapsed_ms,
            report.median_restore_ns
        );
    }
    Ok(())
}

fn run_cli() -> Result<(), FuzzError> {
    let args = parse_cli(env::args())?;
    if args.help {
        println!("{USAGE}");
        return Ok(());
    }
    if let (Some(base_p), Some(var_p)) = (&args.compare_baseline, &args.compare_variant) {
        validate_cli(&args)?;
        let base = load_ablation_series(base_p, "baseline", args.cfg.secure)?;
        let var = load_ablation_series(var_p, "variant", args.cfg.secure)?;
        let rows = compare_ablation_reports(&base.name, &base.reports, &var.name, &var.reports)?;
        if args.json {
            let text = serde_json::to_string_pretty(&rows)
                .map_err(|e| FuzzError::Config(format!("format comparison: {e}")))?;
            println!("{text}");
        } else {
            println!(
                "metric              med_a      med_b      U          p_value    A12    effect"
            );
            for r in &rows {
                println!(
                    "{:<18}  {:>9.2}  {:>9.2}  {:>9.1}  {:>9.4}  {:>5.3}  {}",
                    r.metric,
                    r.summary_a.median,
                    r.summary_b.median,
                    r.u_stat,
                    r.p_value,
                    r.a12,
                    r.magnitude.as_str()
                );
            }
        }
        return Ok(());
    }
    if args.compare_baseline.is_some() || args.compare_variant.is_some() {
        return Err(FuzzError::Config(
            "specify both --compare-baseline and --compare-variant".to_string(),
        ));
    }

    validate_cli(&args)?;

    let isa = load_isa(&args)?;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    let mut linux_env = load_target_into_emulator(&mut emu, &args)?;
    let space = emu.isa_info().default_space;

    let input_addr = args
        .cfg
        .input_at
        .ok_or_else(|| FuzzError::Config("--input-at <addr> is required".to_string()))?;
    let buf_len = (args.cfg.input_max_len as u64)
        .max(4096)
        .next_multiple_of(4096);
    emu.mmu_mut()
        .map_range(
            Address::new(space, input_addr),
            buf_len,
            PagePerm::RW | PagePerm::INIT,
        )
        .map_err(|f| FuzzError::Config(format!("map input buffer: {f}")))?;
    let target = InputTarget::Memory {
        addr: input_addr,
        max_len: args.cfg.input_max_len,
        len_reg: args.cfg.input_len_reg.clone(),
        zero_terminate: false,
    };

    if args.cfg.enable_launcher {
        let maybe_report = match linux_env.as_mut() {
            Some(env) => {
                run_fuzzer_multicore_with_reset(&mut emu, target, &args.seeds, &args.cfg, env)?
            }
            None => run_fuzzer_multicore(&mut emu, target, &args.seeds, &args.cfg)?,
        };
        if let Some(report) = maybe_report {
            print_report(&report, args.json)?;
        }
        return Ok(());
    }

    let report = match linux_env.as_mut() {
        Some(env) => run_fuzzer_with_reset(&mut emu, target, &args.seeds, &args.cfg, env)?,
        None => run_fuzzer(&mut emu, target, &args.seeds, &args.cfg)?,
    };
    print_report(&report, args.json)?;
    Ok(())
}

fn main() {
    if let Err(err) = run_cli() {
        let mut stderr = std::io::stderr().lock();
        let msg = format!("[gndli-fuzz] error: {err}\n");
        let _written = stderr.write_all(msg.as_bytes());
        std::process::exit(1);
    }
}
