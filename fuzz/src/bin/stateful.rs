// SPDX-License-Identifier: MIT OR Apache-2.0
//! Focused CLI binary `gndli-fuzz-stateful` for `FitM` N-peer trace generation and
//! optional `Fuzztruction-Net` deterministic fault injection.

#![forbid(unsafe_code)]

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use gndli_fuzz::{
    FaultInjectionConfig, FitmConfig, FitmEngine, FuzzError, PeerKind, PeerSpec, TraceFrame,
    apply_fuzztruction_faults, trace_from_messages,
};
use libafl::inputs::HasTargetBytes;

fn usage() -> &'static str {
    "Usage: gndli-fuzz-stateful <generate|inject-faults> [OPTIONS]\n\
     \n\
     Subcommands:\n\
       generate       Build an interleaved N-peer FitM trace JSON from --config <cfg.json> or --peer <id:kind:hex>\n\
       inject-faults  Apply opt-in deterministic Fuzztruction-Net faults to --trace <frames.json>\n\
     \n\
     Options:\n\
       --config PATH          FitmConfig JSON file\n\
       --peer ID:KIND:HEX     Add a peer (kind = socket:<port>|ipc:<id>|coproc:<id>|hv:<name>|mmio:<hex>)\n\
       --trace PATH           Input TraceFrame JSON array\n\
       --rate-bps N           Fault probability in basis points (0..=10000; default 0)\n\
       --max-faults N         Max faults per trace (default 4)\n\
       --seed N               Deterministic PRNG seed\n\
       --out PATH             Write resulting TraceFrame JSON array to file\n\
       -h, --help             Show this help\n"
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

fn parse_peer_spec(raw: &str) -> Result<PeerSpec, FuzzError> {
    let parts: Vec<&str> = raw.splitn(4, ':').collect();
    if parts.len() != 4 {
        return Err(FuzzError::Config(format!(
            "invalid --peer `{raw}` (expected id:kind:arg:hex)"
        )));
    }
    let id = parts[0].to_string();
    let kind = match parts[1] {
        "socket" => PeerKind::Socket(
            parts[2]
                .parse()
                .map_err(|e| FuzzError::Config(format!("bad socket port: {e}")))?,
        ),
        "ipc" => PeerKind::Ipc(
            parts[2]
                .parse()
                .map_err(|e| FuzzError::Config(format!("bad ipc id: {e}")))?,
        ),
        "coproc" => PeerKind::Coproc(
            parts[2]
                .parse()
                .map_err(|e| FuzzError::Config(format!("bad coproc id: {e}")))?,
        ),
        "hv" => PeerKind::Hypervisor(parts[2].to_string()),
        "mmio" => {
            let trimmed = parts[2].trim_start_matches("0x");
            PeerKind::Mmio(
                u64::from_str_radix(trimmed, 16)
                    .map_err(|e| FuzzError::Config(format!("bad mmio addr: {e}")))?,
            )
        }
        other => {
            return Err(FuzzError::Config(format!(
                "unknown peer kind `{other}` (expected socket|ipc|coproc|hv|mmio)"
            )));
        }
    };
    let msg = decode_hex(parts[3])?;
    Ok(PeerSpec {
        id,
        kind,
        initial_messages: vec![msg],
    })
}

fn next_val(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, FuzzError> {
    it.next()
        .ok_or_else(|| FuzzError::Config(format!("missing value for `{flag}`")))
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
    let mut config_path: Option<PathBuf> = None;
    let mut trace_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut peers: Vec<PeerSpec> = Vec::new();
    let mut fault_cfg = FaultInjectionConfig::default();

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{}", usage());
                return Ok(());
            }
            "--config" => config_path = Some(PathBuf::from(next_val(&mut it, "--config")?)),
            "--trace" => trace_path = Some(PathBuf::from(next_val(&mut it, "--trace")?)),
            "--out" => out_path = Some(PathBuf::from(next_val(&mut it, "--out")?)),
            "--peer" => peers.push(parse_peer_spec(&next_val(&mut it, "--peer")?)?),
            "--rate-bps" => {
                let v: u16 = next_val(&mut it, "--rate-bps")?
                    .parse()
                    .map_err(|e| FuzzError::Config(format!("bad --rate-bps: {e}")))?;
                if v > 10_000 {
                    return Err(FuzzError::Config(format!(
                        "--rate-bps must be <= 10000 (got {v})"
                    )));
                }
                fault_cfg.rate_bps = v;
                fault_cfg.enabled = v > 0;
            }
            "--max-faults" => {
                fault_cfg.max_faults_per_trace = next_val(&mut it, "--max-faults")?
                    .parse()
                    .map_err(|e| FuzzError::Config(format!("bad --max-faults: {e}")))?;
            }
            "--seed" => {
                fault_cfg.seed = next_val(&mut it, "--seed")?
                    .parse()
                    .map_err(|e| FuzzError::Config(format!("bad --seed: {e}")))?;
            }
            other => return Err(FuzzError::Config(format!("unknown flag `{other}`"))),
        }
    }

    let frames: Vec<TraceFrame> = match cmd.as_str() {
        "generate" => {
            let mut cfg = if let Some(ref p) = config_path {
                let raw = fs::read_to_string(p)?;
                serde_json::from_str(&raw)
                    .map_err(|e| FuzzError::Config(format!("parse config: {e}")))?
            } else {
                FitmConfig::default()
            };
            cfg.peers.extend(peers);
            let eng = FitmEngine::new(cfg)?;
            eng.interleaved_trace()
                .parts()
                .iter()
                .map(|(ch, inp)| {
                    let bytes = inp.target_bytes();
                    let raw: &[u8] = bytes.as_ref();
                    TraceFrame {
                        channel: ch.clone(),
                        bytes: raw.to_vec(),
                    }
                })
                .collect()
        }
        "inject-faults" => {
            let p = trace_path.ok_or_else(|| {
                FuzzError::Config("inject-faults requires --trace <frames.json>".to_string())
            })?;
            let raw = fs::read_to_string(p)?;
            let in_frames: Vec<TraceFrame> = serde_json::from_str(&raw)
                .map_err(|e| FuzzError::Config(format!("parse trace: {e}")))?;
            let trace = trace_from_messages(in_frames.into_iter().map(|f| (f.channel, f.bytes)));
            let (mutated, _faults) = apply_fuzztruction_faults(&trace, &fault_cfg);
            mutated
                .parts()
                .iter()
                .map(|(ch, inp)| {
                    let bytes = inp.target_bytes();
                    let raw: &[u8] = bytes.as_ref();
                    TraceFrame {
                        channel: ch.clone(),
                        bytes: raw.to_vec(),
                    }
                })
                .collect()
        }
        other => {
            return Err(FuzzError::Config(format!(
                "unknown subcommand `{other}` (expected generate|inject-faults)"
            )));
        }
    };

    let json = serde_json::to_string_pretty(&frames)
        .map_err(|e| FuzzError::Config(format!("encode frames: {e}")))?;
    if let Some(out) = out_path {
        fs::write(out, json)?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        let mut stderr = std::io::stderr().lock();
        let msg = format!("[gndli-fuzz-stateful] error: {err}\n");
        let _written = stderr.write_all(msg.as_bytes());
        std::process::exit(1);
    }
}
