// SPDX-License-Identifier: MIT OR Apache-2.0
//! Focused CLI binary `gndli-fuzz-min` for deterministic corpus (`cmin`) and testcase (`tmin`)
//! minimization and multi-seed ablation statistics comparison.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

use gndli_fuzz::{
    AblationSeries, FuzzError, FuzzReport, cmin_corpus, compare_ablation_reports, tmin_input,
};

fn usage() -> &'static str {
    "Usage: gndli-fuzz-min <cmin|tmin|compare> [OPTIONS]\n\
     \n\
     Subcommands:\n\
       cmin     Minimize a corpus directory using deterministic greedy set-cover\n\
       tmin     Minimize a single input file preserving a hex/ASCII needle (--contains-hex)\n\
       compare  Compare two ablation FuzzReport JSON files via Mann-Whitney U + Vargha-Delaney A12\n\
     \n\
     Options:\n\
       --in-dir DIR          Input corpus directory (cmin)\n\
       --out-dir DIR         Output minimized corpus directory (cmin)\n\
       --input PATH          Input file (tmin)\n\
       --out PATH            Output file (tmin)\n\
       --contains-hex HEX    Required byte subsequence preserved by tmin\n\
       --max-iters N         Max minimization trials (default 1024)\n\
       --baseline PATH       Baseline FuzzReport/AblationSeries JSON (compare)\n\
       --variant PATH        Variant FuzzReport/AblationSeries JSON (compare)\n\
       --json                Emit JSON summary\n\
       -h, --help            Show this help\n"
}

fn next_val(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, FuzzError> {
    it.next()
        .ok_or_else(|| FuzzError::Config(format!("missing value for `{flag}`")))
}

fn decode_hex(raw: &str) -> Result<Vec<u8>, FuzzError> {
    let clean: String = raw
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .collect();
    if !clean.len().is_multiple_of(2) {
        return Err(FuzzError::Config("hex must have even length".to_string()));
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    let (pairs, _) = clean.as_bytes().as_chunks::<2>();
    for pair in pairs {
        let s = core::str::from_utf8(pair)
            .map_err(|_| FuzzError::Config("non-UTF8 hex".to_string()))?;
        let b = u8::from_str_radix(s, 16)
            .map_err(|e| FuzzError::Config(format!("bad hex `{s}`: {e}")))?;
        out.push(b);
    }
    Ok(out)
}

fn load_series(path: &std::path::Path, fallback: &str) -> Result<AblationSeries, FuzzError> {
    let raw = fs::read_to_string(path)?;
    if let Ok(series) = serde_json::from_str::<AblationSeries>(&raw) {
        return Ok(series);
    }
    let reports: Vec<FuzzReport> = serde_json::from_str(&raw)
        .map_err(|e| FuzzError::Config(format!("parse `{}`: {e}", path.display())))?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
        .to_string();
    Ok(AblationSeries { name, reports })
}

fn run() -> Result<(), FuzzError> {
    let mut it = std::env::args().skip(1);
    let Some(cmd) = it.next() else {
        print!("{}", usage());
        return Ok(());
    };
    if cmd == "-h" || cmd == "--help" {
        print!("{}", usage());
        return Ok(());
    }
    let mut in_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut contains_hex: Option<String> = None;
    let mut baseline: Option<PathBuf> = None;
    let mut variant: Option<PathBuf> = None;
    let mut max_iters: usize = 1_024;
    let mut json = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{}", usage());
                return Ok(());
            }
            "--in-dir" => in_dir = Some(PathBuf::from(next_val(&mut it, "--in-dir")?)),
            "--out-dir" => out_dir = Some(PathBuf::from(next_val(&mut it, "--out-dir")?)),
            "--input" => input = Some(PathBuf::from(next_val(&mut it, "--input")?)),
            "--out" => out = Some(PathBuf::from(next_val(&mut it, "--out")?)),
            "--contains-hex" => contains_hex = Some(next_val(&mut it, "--contains-hex")?),
            "--baseline" => baseline = Some(PathBuf::from(next_val(&mut it, "--baseline")?)),
            "--variant" => variant = Some(PathBuf::from(next_val(&mut it, "--variant")?)),
            "--max-iters" => {
                max_iters = next_val(&mut it, "--max-iters")?
                    .parse()
                    .map_err(|e| FuzzError::Config(format!("bad --max-iters: {e}")))?;
            }
            "--json" => json = true,
            other => return Err(FuzzError::Config(format!("unknown flag `{other}`"))),
        }
    }

    match cmd.as_str() {
        "cmin" => {
            let dir = in_dir
                .ok_or_else(|| FuzzError::Config("cmin requires --in-dir DIR".to_string()))?;
            let mut entries: Vec<PathBuf> = fs::read_dir(&dir)?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .collect();
            entries.sort();
            let mut inputs = Vec::with_capacity(entries.len());
            for p in &entries {
                inputs.push(fs::read(p)?);
            }
            // Offline structural 2-gram feature set when no live target emulator is attached.
            let rep = cmin_corpus(&inputs, |data| {
                let mut set = BTreeSet::new();
                for win in data.windows(2) {
                    let key = (usize::from(win[0]) << 8) | usize::from(win[1]);
                    let _i = set.insert((key, 1));
                }
                if set.is_empty()
                    && let Some(&b) = data.first()
                {
                    let _i = set.insert((usize::from(b), 1));
                }
                Ok(set)
            })?;
            if let Some(ref dest) = out_dir {
                fs::create_dir_all(dest)?;
                for (i, data) in rep.kept_inputs.iter().enumerate() {
                    let hash = blake3::hash(data).to_hex();
                    fs::write(dest.join(format!("seed_{i:04}_{}.bin", &hash[..12])), data)?;
                }
            }
            if json {
                let text = serde_json::to_string_pretty(&rep)
                    .map_err(|e| FuzzError::Config(format!("encode report: {e}")))?;
                println!("{text}");
            } else {
                println!(
                    "cmin: {} -> {} inputs (tuples={}/{})",
                    rep.input_count, rep.kept_count, rep.covered_tuples, rep.total_tuples
                );
            }
        }
        "tmin" => {
            let inp_path =
                input.ok_or_else(|| FuzzError::Config("tmin requires --input PATH".to_string()))?;
            let needle_hex = contains_hex
                .ok_or_else(|| FuzzError::Config("tmin requires --contains-hex HEX".to_string()))?;
            let needle = decode_hex(&needle_hex)?;
            if needle.is_empty() {
                return Err(FuzzError::Config(
                    "--contains-hex must be non-empty".to_string(),
                ));
            }
            let data = fs::read(&inp_path)?;
            let rep = tmin_input(&data, max_iters, |cand| {
                Ok(cand.windows(needle.len()).any(|w| w == needle.as_slice()))
            })?;
            if let Some(ref dest) = out {
                fs::write(dest, &rep.minimized)?;
            }
            if json {
                let text = serde_json::to_string_pretty(&rep)
                    .map_err(|e| FuzzError::Config(format!("encode report: {e}")))?;
                println!("{text}");
            } else {
                println!(
                    "tmin: {} -> {} bytes (trials={}, zeroed={})",
                    rep.original_len, rep.minimized_len, rep.trials, rep.bytes_zeroed
                );
            }
        }
        "compare" => {
            let bp = baseline
                .ok_or_else(|| FuzzError::Config("compare requires --baseline PATH".to_string()))?;
            let vp = variant
                .ok_or_else(|| FuzzError::Config("compare requires --variant PATH".to_string()))?;
            let base = load_series(&bp, "baseline")?;
            let var = load_series(&vp, "variant")?;
            let rows =
                compare_ablation_reports(&base.name, &base.reports, &var.name, &var.reports)?;
            if json {
                let text = serde_json::to_string_pretty(&rows)
                    .map_err(|e| FuzzError::Config(format!("encode comparison: {e}")))?;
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
        }
        other => {
            return Err(FuzzError::Config(format!(
                "unknown subcommand `{other}` (expected cmin|tmin|compare)"
            )));
        }
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        let mut stderr = std::io::stderr().lock();
        let msg = format!("[gndli-fuzz-min] error: {err}\n");
        let _written = stderr.write_all(msg.as_bytes());
        std::process::exit(1);
    }
}
