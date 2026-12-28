//! Minimal CLI example for decoding instructions via `gndli-sleigh`.
//!
//! Intended for differential testing against external disassemblers (e.g. `objdump`).
//! Supports `--cache <path>` to avoid recompiling large Ghidra `.slaspec` files and
//! `--batch-stdin` for high-throughput line-oriented decoding (`addr hex [KEY=VAL ...]`).

#[cfg(target_arch = "wasm32")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("disasm example is only supported on host targets".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::fs;
    use std::io::{self, BufRead, Write};
    use std::path::PathBuf;

    use gndli_core::Address;
    use gndli_sleigh::{CompiledIsa, LanguageRegistry};
    use serde::Serialize;

    #[derive(Serialize)]
    struct BatchLine {
        ok: bool,
        addr: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        len: Option<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        delay_slot: Option<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mnemonic: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        operands: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        ops: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        next_ctx: Option<[u32; 4]>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    }

    let mut processors_dir: Option<PathBuf> = env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from);
    let mut lang: Option<String> = None;
    let mut cache_path: Option<PathBuf> = None;
    let mut addr_str: String = "0x1000".to_string();
    let mut bytes_hex: Option<String> = None;
    let mut ctx_overrides: Vec<(String, u64)> = Vec::new();
    let mut batch_stdin = false;
    let mut follow_ctx = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--processors-dir" => {
                processors_dir = Some(PathBuf::from(
                    args.next().ok_or("missing --processors-dir")?,
                ));
            }
            "--lang" => {
                lang = Some(args.next().ok_or("missing --lang")?);
            }
            "--cache" => {
                cache_path = Some(PathBuf::from(args.next().ok_or("missing --cache")?));
            }
            "--addr" => {
                addr_str = args.next().ok_or("missing --addr")?;
            }
            "--bytes" => {
                bytes_hex = Some(args.next().ok_or("missing --bytes")?);
            }
            "--ctx" => {
                let raw = args.next().ok_or("missing --ctx")?;
                ctx_overrides.push(parse_kv(&raw)?);
            }
            "--batch-stdin" => {
                batch_stdin = true;
            }
            "--follow-ctx" => {
                follow_ctx = true;
            }
            other => {
                return Err(format!("unknown argument `{other}`").into());
            }
        }
    }

    let isa = match (&cache_path, &processors_dir, &lang) {
        (Some(cp), Some(dir), Some(lang_id)) => {
            LanguageRegistry::load_or_refresh_cached_at(dir, cp, lang_id, None)?
        }
        (Some(cp), _, _) if cp.is_file() => CompiledIsa::from_bytes(&fs::read(cp)?)?,
        _ => {
            let dir = processors_dir.ok_or("set --processors-dir or GONDELI_SLEIGH_DIR")?;
            let lang_id = lang.ok_or("missing --lang (e.g. x86:LE:64:default)")?;
            let mut reg = LanguageRegistry::new();
            let _count = reg.scan_processors_dir(&dir)?;
            let compiled = reg.load_language(&lang_id, None)?;
            if let Some(ref cp) = cache_path {
                fs::write(cp, compiled.to_bytes()?)?;
            }
            compiled
        }
    };

    let mut base_ctx = isa.default_context();
    for (k, v) in &ctx_overrides {
        isa.info().set_context_field(&mut base_ctx, k, *v)?;
    }

    if batch_stdin {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut out = io::BufWriter::new(stdout.lock());
        let mut running_ctx = base_ctx;
        for line_res in stdin.lock().lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() < 2 {
                return Err(format!("expected `addr hex [K=V...]`, got `{trimmed}`").into());
            }
            let offset = parse_u64(parts[0])?;
            let bytes = parse_hex(parts[1])?;
            let mut ctx = if follow_ctx { running_ctx } else { base_ctx };
            for extra in &parts[2..] {
                let (k, v) = parse_kv(extra)?;
                isa.info().set_context_field(&mut ctx, &k, v)?;
            }
            let addr = Address {
                space: isa.info().default_space,
                offset,
            };
            let record = match isa.decode(addr, &bytes, ctx) {
                Ok(inst) => {
                    running_ctx = inst.next_context;
                    BatchLine {
                        ok: true,
                        addr: offset,
                        len: Some(inst.len),
                        delay_slot: Some(inst.delay_slot_bytes),
                        mnemonic: Some(inst.mnemonic),
                        operands: Some(inst.operands_text),
                        ops: Some(inst.ops.len()),
                        next_ctx: Some(inst.next_context.words),
                        error: None,
                    }
                }
                Err(err) => {
                    running_ctx = base_ctx;
                    BatchLine {
                        ok: false,
                        addr: offset,
                        len: None,
                        delay_slot: None,
                        mnemonic: None,
                        operands: None,
                        ops: None,
                        next_ctx: None,
                        error: Some(err.to_string()),
                    }
                }
            };
            serde_json::to_writer(&mut out, &record)?;
            out.write_all(b"\n")?;
        }
        out.flush()?;
        return Ok(());
    }

    let hex = bytes_hex.ok_or("provide --bytes <hex> or --batch-stdin")?;
    let bytes = parse_hex(&hex)?;
    let offset = parse_u64(&addr_str)?;
    let addr = Address {
        space: isa.info().default_space,
        offset,
    };
    let inst = isa.decode(addr, &bytes, base_ctx)?;
    println!(
        "{:#x}: len={} delay={} {} ({} pcode ops)",
        offset,
        inst.len,
        inst.delay_slot_bytes,
        inst.display_text(),
        inst.ops.len()
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_u64(raw: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Ok(u64::from_str_radix(hex, 16)?)
    } else {
        Ok(s.parse::<u64>()?)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_kv(raw: &str) -> Result<(String, u64), Box<dyn std::error::Error>> {
    let (k, v) = raw
        .split_once('=')
        .ok_or_else(|| format!("expected KEY=VALUE, got `{raw}`"))?;
    Ok((k.trim().to_string(), parse_u64(v)?))
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_hex(raw: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let clean: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if !clean.len().is_multiple_of(2) {
        return Err(format!("odd-length hex string `{raw}`").into());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for idx in (0..clean.len()).step_by(2) {
        out.push(u8::from_str_radix(&clean[idx..idx + 2], 16)?);
    }
    Ok(out)
}
